// 3D Volumetric Raymarcher & `webgpu-water` Free-Surface Wave/Caustics Renderer.
//
// Prepended alongside `common.wgsl` and `render.wgsl` when compiling the fullscreen render shader.
//
// Coordinate Mapping in 3D Volumetric Mode:
// - The 3D camera orbits the world-space cube `[-0.48, 0.48]^3` centered at `(0, 0, 0)`, with `+Y` UP.
// - In vertical vessel presets (`MilkCoffee` mug, `Guinness` pint glass, `Sandbox` tank):
//   `world_to_uvw(p)` maps `(p.x + 0.5, 0.5 - p.y, p.z + 0.5)` to `uvw in [0, 1]^3`.
// - In the horizontal `RiverRocks` pool (`scenario_mode == 1`):
//   The river channel flows horizontally across `(X, Z)` (`sim_uv = (uvw.x, uvw.z)`) while `p.y`
//   is the vertical water depth beneath the free-surface wave heightfield `eval_water_surface_height(u, w)`.

// Ray-box intersection against an axis-aligned bounding box `[box_min, box_max]`.
// Returns `vec2<f32>(t_near, t_far)`. Hit occurs when `t_near < t_far && t_far > 0.0`.
fn intersect_aabb(ro: vec3<f32>, rd: vec3<f32>, box_min: vec3<f32>, box_max: vec3<f32>) -> vec2<f32> {
    let inv_rd = 1.0 / select(rd, vec3<f32>(1e-6), abs(rd) < vec3<f32>(1e-6));
    let t0 = (box_min - ro) * inv_rd;
    let t1 = (box_max - ro) * inv_rd;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let t_near = max(max(tmin.x, tmin.y), tmin.z);
    let t_far  = min(min(tmax.x, tmax.y), tmax.z);
    return vec2<f32>(t_near, t_far);
}

// Analytical ray-cylinder intersection against $x^2 + z^2 \le R^2$ so rays outside the
// 3D Coffee Mug or 3D Guinness Pint Glass skip volumetric raymarching in O(1) (0 steps!).
fn intersect_cylinder_xz(ro: vec3<f32>, rd: vec3<f32>, radius: f32) -> vec2<f32> {
    let a = rd.x * rd.x + rd.z * rd.z;
    let b = 2.0 * (ro.x * rd.x + ro.z * rd.z);
    let c = ro.x * ro.x + ro.z * ro.z - radius * radius;
    if a < 1e-6 {
        return select(vec2<f32>(1e5, -1e5), vec2<f32>(-1e5, 1e5), c <= 0.0);
    }
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return vec2<f32>(1e5, -1e5);
    }
    let sqrt_d = sqrt(disc);
    let inv_2a = 0.5 / a;
    return vec2<f32>((-b - sqrt_d) * inv_2a, (-b + sqrt_d) * inv_2a);
}

// Converts a 3D world-space point `p` inside `[-0.5, 0.5]^3` (where `+Y` is UP)
// to normalized 3D texture coordinates `uvw in [0, 1]^3` (where `v = 0` is TOP, `v = 1` is BOTTOM).
fn world_to_uvw(p: vec3<f32>) -> vec3<f32> {
    return clamp(vec3<f32>(p.x + 0.5, 0.5 - p.y, p.z + 0.5), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Procedural studio / sky environment map for dielectric reflections and refractions.
fn sample_env_sky(rd: vec3<f32>) -> vec3<f32> {
    let sun_dir = normalize(vec3<f32>(-0.45, 0.72, 0.52));
    let sun = pow(max(dot(rd, sun_dir), 0.0), 64.0) * 1.4;
    if params.scenario_mode == 1u {
        let sky = mix(vec3<f32>(0.55, 0.72, 0.88), vec3<f32>(0.18, 0.38, 0.68), clamp(rd.y * 0.8 + 0.2, 0.0, 1.0));
        return sky + vec3<f32>(1.0, 0.95, 0.85) * sun;
    }
    let zenith = vec3<f32>(0.16, 0.14, 0.18);
    let horizon = vec3<f32>(0.07, 0.06, 0.08);
    let studio_strip = smoothstep(0.75, 0.92, dot(rd, normalize(vec3<f32>(-0.6, 0.55, 0.58)))) * 0.65;
    return mix(horizon, zenith, clamp(rd.y * 0.5 + 0.5, 0.0, 1.0)) + vec3<f32>(0.98, 0.92, 0.82) * (sun * 0.4 + studio_strip);
}

// Evaluates the physical free-surface water elevation at horizontal `(u, w)` in `[0, 1]^2`.
//
// Zero fake sine/cosine waves! Surface elevation is driven 100% by the actual Navier-Stokes
// simulation fields:
// 1. **Stagnation Bow Waves & Wake Troughs ($\Delta h_p \propto p_{\text{local}} - \bar{p}(u)$)**:
//    Subtracting the background linear channel pressure gradient $\bar{p}(u)$ isolates the local
//    hydrodynamic pressure perturbation: water piles up into a physical bow wave (`p_pert > 0`)
//    where flow stagnates against the front of a boulder, and dips into a depression trough
//    (`p_pert < 0`) in the low-pressure separation wake behind the boulder and inside vortex cores!
// 2. **Vorticity / Turbulence Surface Dimples ($\Delta h_\omega \propto -|\boldsymbol{\omega}|^2$)**:
//    In real rivers, shedding von Kármán eddies and turbulent shear layers create localized
//    centrifugal pressure drops that dimple and ripple the free surface along the vortex street.
// Shallow river vertical constants (1/4 of the previous `0.64` depth = `0.16` depth):
// - Riverbed floor at `y = -0.24`
// - Mean water surface at `y = -0.08` (water column thickness = `0.16`)
// - Boulders rise from `-0.24` up to `+0.04`, protruding cleanly above the shallow stream!
const RIVER_BED_Y: f32 = -0.24;
const RIVER_SURFACE_Y: f32 = -0.08;
const RIVER_DEPTH: f32 = 0.16;

fn eval_water_surface_height(u: f32, w: f32) -> f32 {
    let s_dims = sim_dims();
    let sample_uvw = vec3<f32>(u, w, 0.5);
    let p = trilerp(pressure_tex, sample_uvw, s_dims).x;

    // Subtract the background linear channel pressure ramp $P_{\text{head}}(1 - u)$ and taper
    // at the left/right open boundaries so only interior boulders & eddies deform the surface.
    let drag = max(1.0 - params.velocity_dissipation, 0.002);
    let p_head = drag * params.inflow_velocity * params.sim_size.x;
    let p_background = p_head * (1.0 - u);
    let boundary_taper = smoothstep(0.03, 0.12, u) * (1.0 - smoothstep(0.88, 0.97, u));
    let p_pert = (p - p_background) * boundary_taper;

    // Sample local vorticity $\boldsymbol{\omega} = \nabla \times \mathbf{u}$:
    let curl_vec = trilerp(curl_tex, sample_uvw, s_dims).xyz;
    let vort_mag = length(curl_vec) * boundary_taper;

    let bow_and_wake_h = clamp(p_pert * 0.00035, -0.025, 0.032);
    let vortex_dimple = -clamp(vort_mag * 0.0022, 0.0, 0.018);
    return RIVER_SURFACE_Y + bow_and_wake_h + vortex_dimple;
}

// Evaluates clean, subtle 3D boundary markers (Source = soft emerald tint, Drain = soft amber tint)
// without any procedural sine waves.
fn eval_3d_surface_markers(sim_uv: vec2<f32>, base_col: vec3<f32>) -> vec3<f32> {
    if !show_boundary_markers() {
        return base_col;
    }

    var col = base_col;
    let obs = trilerp(obs_tex, vec3<f32>(sim_uv, 0.5), sim_dims());

    if obs.x < 0.25 && obs.y > 0.10 {
        let strength = smoothstep(0.10, 0.65, obs.y);
        let edge_rim = smoothstep(0.10, 0.45, obs.y) * (1.0 - smoothstep(0.55, 0.92, obs.y));
        let source_col = vec3<f32>(0.12, 0.90, 0.68) * 0.55 + vec3<f32>(0.45, 1.0, 0.85) * edge_rim;
        col = mix(col, source_col, strength * 0.25);
    }

    if obs.x < 0.25 && obs.y < -0.10 {
        let strength = smoothstep(0.10, 0.65, -obs.y);
        let edge_rim = smoothstep(0.10, 0.45, -obs.y) * (1.0 - smoothstep(0.55, 0.92, -obs.y));
        let drain_col = vec3<f32>(0.92, 0.38, 0.20) * (0.45 + edge_rim * 0.65);
        col = mix(col, drain_col, strength * 0.25);
    }

    return col;
}

// Renders the 3D `webgpu-water` Pool / River with Rocks scene:
// - Refracted & reflected dynamic free-surface water waves with Fresnel equations
// - Underwater riverbed pebbles & tile mosaic illuminated by refracted directional sunlight caustics
// - Wet 3D protruding river boulders (`obs_dome_height(obs)`) with whitewater surface bubbles/foam (`dye.a`)
// - Volumetric colored dye ribbons carried through the 3D water column
fn render_3d_water_pool(ro: vec3<f32>, rd: vec3<f32>, t_bounds: vec2<f32>) -> vec3<f32> {
    let s_dims = sim_dims();
    let d_dims = dye_dims();
    let light_dir = normalize(vec3<f32>(-0.35, 0.82, 0.45));

    // Clip the ray against the shallow river slab `y in [RIVER_BED_Y, 0.08]` (`-0.24..0.08`, 1/4 of box height)
    // so all 56 raymarch steps concentrate inside the shallow stream and protruding boulders!
    let slab_hit = intersect_aabb(
        ro,
        rd,
        vec3<f32>(-0.48, RIVER_BED_Y, -0.48),
        vec3<f32>(0.48, 0.08, 0.48),
    );
    if slab_hit.x >= slab_hit.y || slab_hit.y <= 0.0 {
        return sample_env_sky(rd) * 0.45;
    }

    let t_start = max(slab_hit.x, max(t_bounds.x, 0.0));
    let t_end = min(slab_hit.y, t_bounds.y);
    let num_steps = 16;
    let dt_step = (t_end - t_start) / f32(num_steps);

    var accum_col = vec3<f32>(0.0);
    var transmittance = 1.0;
    var hit_surface = false;
    var surface_spec = vec3<f32>(0.0);
    var surface_sim_uv = vec2<f32>(-1.0);
    var cached_water_h = RIVER_SURFACE_Y;

    for (var i = 0; i < num_steps; i = i + 1) {
        let t = t_start + (f32(i) + 0.5) * dt_step;
        let pos = ro + rd * t;
        let uvw = world_to_uvw(pos);

        // 1. Check 3D Boulder / Obstacle intersection rising from `RIVER_BED_Y` (`-0.24`) up to `+0.04`
        let obs = trilerp(obs_tex, vec3<f32>(uvw.x, uvw.z, 0.5), s_dims);
        let boulder_top = RIVER_BED_Y + obs_dome_height(obs) * 0.28 * smoothstep(0.15, 0.50, obs_wall_coverage(obs));
        if params.enable_obstacles != 0u && obs_wall_coverage(obs) > 0.22 && pos.y <= boulder_top {
            let eps = 0.015;
            let h_x1 = obs_dome_height(trilerp(obs_tex, vec3<f32>(clamp(uvw.x + eps, 0.0, 1.0), uvw.z, 0.5), s_dims));
            let h_x0 = obs_dome_height(trilerp(obs_tex, vec3<f32>(clamp(uvw.x - eps, 0.0, 1.0), uvw.z, 0.5), s_dims));
            let h_z1 = obs_dome_height(trilerp(obs_tex, vec3<f32>(uvw.x, clamp(uvw.z + eps, 0.0, 1.0), 0.5), s_dims));
            let h_z0 = obs_dome_height(trilerp(obs_tex, vec3<f32>(uvw.x, clamp(uvw.z - eps, 0.0, 1.0), 0.5), s_dims));
            let n_rock = normalize(vec3<f32>(-(h_x1 - h_x0) * 8.0, 1.0, -(h_z1 - h_z0) * 8.0));
            let diff = max(dot(n_rock, light_dir), 0.15);
            let half_v = normalize(light_dir - rd);
            let spec = pow(max(dot(n_rock, half_v), 0.0), 36.0);
            let wet_darkening = select(1.0, 0.68, pos.y < RIVER_SURFACE_Y + 0.015);
            let rock_col = (vec3<f32>(0.34, 0.37, 0.41) * diff + vec3<f32>(0.45) * spec) * wet_darkening;
            accum_col += transmittance * rock_col;
            transmittance = 0.0;
            break;
        }

        // 2. Check air-water free surface wave intersection (`pos.y <= water_h`).
        //    Only evaluate `eval_water_surface_height` when near/entering the surface (`!hit_surface`),
        //    avoiding 15 redundant pressure/curl lookups per pixel!
        if !hit_surface && pos.y <= RIVER_SURFACE_Y + 0.035 {
            cached_water_h = eval_water_surface_height(uvw.x, uvw.z);
        }
        if hit_surface || pos.y <= cached_water_h {
            if !hit_surface {
                hit_surface = true;
                surface_sim_uv = vec2<f32>(uvw.x, uvw.z);
                let eps = 0.014;
                let hx1 = eval_water_surface_height(clamp(uvw.x + eps, 0.0, 1.0), uvw.z);
                let hx0 = eval_water_surface_height(clamp(uvw.x - eps, 0.0, 1.0), uvw.z);
                let hz1 = eval_water_surface_height(uvw.x, clamp(uvw.z + eps, 0.0, 1.0));
                let hz0 = eval_water_surface_height(uvw.x, clamp(uvw.z - eps, 0.0, 1.0));
                let n_surf = normalize(vec3<f32>(-(hx1 - hx0) / (2.0 * eps), 1.0, -(hz1 - hz0) / (2.0 * eps)));

                let cos_i = max(dot(-rd, n_surf), 0.0);
                let fresnel = 0.02 + 0.98 * pow(1.0 - cos_i, 5.0);
                let refl_dir = reflect(rd, n_surf);
                let sky_refl = sample_env_sky(refl_dir);
                let half_v = normalize(light_dir - rd);
                let sun_glint = pow(max(dot(n_surf, half_v), 0.0), 96.0) * 1.6;
                surface_spec = sky_refl * (fresnel * 0.65) + vec3<f32>(1.0, 0.97, 0.90) * sun_glint;
            }

            // Sample 3D/2.5D dye & whitewater surface foam (`dye.a`) inside the shallow water column
            let sample_uvw = vec3<f32>(uvw.x, uvw.z, clamp((cached_water_h - pos.y) / RIVER_DEPTH, 0.0, 1.0));
            let dye = trilerp(dye_tex, sample_uvw, d_dims);

            if cached_water_h - pos.y < 0.035 && dye.a > 0.02 {
                let foam_density = dye.a * smoothstep(0.035, 0.0, cached_water_h - pos.y) * 28.0;
                let a_step = 1.0 - exp(-foam_density * dt_step);
                accum_col += transmittance * a_step * vec3<f32>(0.95, 0.98, 1.0);
                transmittance *= 1.0 - a_step;
            }

            let dye_conc = max(dye.r, max(dye.g, dye.b));
            let water_tint = vec3<f32>(0.06, 0.32, 0.46);
            let sample_col = mix(water_tint, clamp(dye.rgb, vec3<f32>(0.0), vec3<f32>(1.5)), clamp(dye_conc * 1.2, 0.0, 1.0));
            let density = 3.2 + dye_conc * 14.0;
            let a_step = 1.0 - exp(-density * dt_step);
            accum_col += transmittance * a_step * sample_col;
            transmittance *= 1.0 - a_step;
        }
    }

    // 3. Shallow Open-Channel Riverbed (`y = RIVER_BED_Y = -0.24`) & Sky Backdrop (No vertical walls!):
    if transmittance > 0.01 {
        let exit_pos = ro + rd * t_end;
        if exit_pos.y <= RIVER_BED_Y + 0.005 && rd.y < -1e-4 {
            let t_floor = (RIVER_BED_Y - ro.y) / rd.y;
            let floor_pos = ro + rd * t_floor;
            let floor_uv = clamp(vec2<f32>(floor_pos.x + 0.5, floor_pos.z + 0.5), vec2<f32>(0.0), vec2<f32>(1.0));

            let eps = 0.016;
            let hc  = eval_water_surface_height(floor_uv.x, floor_uv.y);
            let hx1 = eval_water_surface_height(clamp(floor_uv.x + eps, 0.0, 1.0), floor_uv.y);
            let hx0 = eval_water_surface_height(clamp(floor_uv.x - eps, 0.0, 1.0), floor_uv.y);
            let hz1 = eval_water_surface_height(floor_uv.x, clamp(floor_uv.y + eps, 0.0, 1.0));
            let hz0 = eval_water_surface_height(floor_uv.x, clamp(floor_uv.y - eps, 0.0, 1.0));
            let laplacian_h = (hx1 + hx0 + hz1 + hz0 - 4.0 * hc) / (eps * eps);
            let caustic = clamp(1.0 - laplacian_h * 0.035, 0.55, 2.1);

            let base_bed = vec3<f32>(0.10, 0.28, 0.36);
            let floor_col = base_bed * caustic * 0.85;
            accum_col += transmittance * floor_col;
        } else {
            let bg_col = select(sample_env_sky(rd) * 0.45, vec3<f32>(0.06, 0.26, 0.38), hit_surface);
            accum_col += transmittance * bg_col;
        }
    }

    var out_col = accum_col + surface_spec;
    if surface_sim_uv.x >= 0.0 {
        out_col = eval_3d_surface_markers(surface_sim_uv, out_col);
    }
    return out_col;
}

// Renders a 3D Cylindrical Container (Preset 0: Milk in Coffee Mug, Preset 2: Guinness Pint Glass)
// or 3D Volumetric Tank by raymarching through `dye_tex` (`texture_3d<f32>`) and `obs_tex`.
fn render_3d_volume(uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);

    let yaw = params.camera_yaw;
    let pitch = params.camera_pitch;
    let dist = max(params.camera_distance, 0.8);

    let cam_dir = vec3<f32>(
        cos(pitch) * sin(yaw),
        sin(pitch),
        cos(pitch) * cos(yaw),
    );
    let ro = cam_dir * dist;
    let forward = normalize(-ro);
    let right = normalize(cross(forward, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, forward);
    let fov_scale = 1.75;
    let rd = normalize(forward * fov_scale + right * ndc.x + up * ndc.y);

    let bg = sample_env_sky(rd) * 0.45;
    let box_min = vec3<f32>(-0.48, -0.48, -0.48);
    let box_max = vec3<f32>(0.48, 0.48, 0.48);
    var t_hit = intersect_aabb(ro, rd, box_min, box_max);

    if t_hit.x >= t_hit.y || t_hit.y <= 0.0 {
        return bg;
    }

    if params.scenario_mode == 1u && params.display_mode == 0u {
        return render_3d_water_pool(ro, rd, t_hit);
    }

    // For cylindrical vessels (`MilkCoffee` mug `r = 0.42`, `Guinness` pint `r = 0.31`),
    // intersect the bounding cylinder first so exterior rays exit in O(1) (0 raymarch steps!)
    // and interior rays only march across the cylinder chord in 28 steps!
    if params.scenario_mode == 0u || params.scenario_mode == 2u {
        let cyl_r = select(0.42, 0.31, params.scenario_mode == 2u);
        let cyl_hit = intersect_cylinder_xz(ro, rd, cyl_r);
        let y_box = intersect_aabb(ro, rd, vec3<f32>(-cyl_r, -0.44, -cyl_r), vec3<f32>(cyl_r, 0.44, cyl_r));
        t_hit = vec2<f32>(max(cyl_hit.x, y_box.x), min(cyl_hit.y, y_box.y));
        if t_hit.x >= t_hit.y || t_hit.y <= 0.0 {
            return bg;
        }
    }

    let s_dims = sim_dims();
    let d_dims = dye_dims();
    let t_start = max(t_hit.x, 0.0);
    let t_end = t_hit.y;
    let num_steps = 28;
    let dt_step = (t_end - t_start) / f32(num_steps);

    var accum_col = vec3<f32>(0.0);
    var transmittance = 1.0;
    var glass_spec = vec3<f32>(0.0);
    var entered_vessel = false;
    var entry_sim_uv = vec2<f32>(-1.0);

    for (var i = 0; i < num_steps; i = i + 1) {
        let t = t_start + (f32(i) + 0.5) * dt_step;
        let pos = ro + rd * t;
        let uvw = world_to_uvw(pos);

        let obs = trilerp(obs_tex, uvw, s_dims);
        let is_solid = params.enable_obstacles != 0u && obs_wall_coverage(obs) > 0.42;

        if !entered_vessel && !is_solid {
            entered_vessel = true;
            entry_sim_uv = uvw.xy;
            let r_norm = normalize(vec3<f32>(pos.x, 0.0, pos.z));
            let cos_theta = abs(dot(rd, r_norm));
            let fresnel = 0.04 + 0.96 * pow(1.0 - cos_theta, 5.0);
            glass_spec = sample_env_sky(reflect(rd, r_norm)) * (fresnel * 0.55);
        }

        if is_solid {
            continue;
        }

        let dye = trilerp(dye_tex, uvw, d_dims);
        var sample_col = vec3<f32>(0.0);
        var density = 0.0;

        if params.display_mode == 1u {
            let v = trilerp(vel_tex, uvw, s_dims).xyz;
            let speed = length(v);
            let angle = atan2(v.y, v.x) / (2.0 * 3.14159265) + 0.5;
            sample_col = hsv_to_rgb(angle, 0.85, 1.0);
            density = clamp(speed * 0.04, 0.0, 6.0);
        } else if params.display_mode == 2u {
            let p = trilerp(pressure_tex, uvw, s_dims).x;
            sample_col = signed_heatmap(p * 0.02);
            density = clamp(abs(p) * 0.05, 0.2, 5.0);
        } else if params.display_mode == 4u {
            let w = length(trilerp(curl_tex, uvw, s_dims).xyz);
            sample_col = signed_heatmap(w * 0.08);
            density = clamp(w * 0.25, 0.0, 6.0);
        } else if params.scenario_mode == 2u || params.display_mode == 7u {
            let phi = clamp(dye.a, 0.0, 1.0);
            let foam_dry = clamp(dye.r, 0.0, 1.0);
            let stout_ruby = vec3<f32>(0.36, 0.04, 0.01);
            let cascade_tan = vec3<f32>(0.88, 0.68, 0.42);
            let creamy_head = vec3<f32>(0.97, 0.93, 0.84);
            let is_foam = smoothstep(0.50, 0.72, max(phi, foam_dry));
            sample_col = mix(mix(stout_ruby, cascade_tan, clamp(phi * 2.2, 0.0, 1.0)), creamy_head, is_foam);
            density = 2.6 + phi * 5.5 + foam_dry * 8.0;
        } else {
            let m = max(dye.r, max(dye.g, dye.b));
            let espresso = vec3<f32>(0.07, 0.035, 0.02);
            let caramel = vec3<f32>(0.62, 0.34, 0.14);
            let cream = clamp(dye.rgb, vec3<f32>(0.0), vec3<f32>(1.2));
            sample_col = mix(espresso, mix(caramel, cream, smoothstep(0.15, 0.75, m)), smoothstep(0.01, 0.35, m));
            density = 1.35 + m * 6.5;
        }

        let a_step = 1.0 - exp(-density * dt_step);
        accum_col += transmittance * a_step * sample_col;
        transmittance *= 1.0 - a_step;
        if transmittance < 0.01 {
            break;
        }
    }

    var final_col = accum_col + bg * transmittance + glass_spec;
    if entry_sim_uv.x >= 0.0 {
        final_col = eval_3d_surface_markers(entry_sim_uv, final_col);
    }
    return final_col;
}
