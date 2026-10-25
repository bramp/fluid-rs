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
// Shallow river vertical constants:
// - Riverbed floor at `y = -0.22`
// - Mean water surface at `y = -0.08` (shallow water column thickness = `0.14`)
// - Cylindrical rocks rise from `y = -0.22` to flat top caps at `y = +0.02`, protruding above the water!
const RIVER_BED_Y: f32 = -0.22;
const RIVER_SURFACE_Y: f32 = -0.08;
const RIVER_DEPTH: f32 = 0.14;
const ROCK_TOP_Y: f32 = 0.02;

// Samples the 2D horizontal river obstacle field `(coverage, source_drain, dir_x, dome)` at `(u, w)` in `[0, 1]^2`.
fn sample_river_obs(u: f32, w: f32) -> vec4<f32> {
    return trilerp(obs_tex, vec3<f32>(clamp(u, 0.0, 1.0), clamp(w, 0.0, 1.0), 0.5), sim_dims());
}

// Computes the outward horizontal normal of a 3D cylindrical rock / wall at `(u, w)`.
fn eval_cylinder_side_normal(u: f32, w: f32) -> vec3<f32> {
    let eps = max(params.inv_sim_size.x * 2.0, 0.008);
    let o_x1 = sample_river_obs(u + eps, w);
    let o_x0 = sample_river_obs(u - eps, w);
    let o_z1 = sample_river_obs(u, w + eps);
    let o_z0 = sample_river_obs(u, w - eps);
    let gx = (o_x1.x + o_x1.w * 0.5) - (o_x0.x + o_x0.w * 0.5);
    let gz = (o_z1.x + o_z1.w * 0.5) - (o_z0.x + o_z0.w * 0.5);
    let n_horiz = vec3<f32>(-gx, 0.0, -gz);
    let len = length(n_horiz);
    if len > 1e-5 {
        return n_horiz / len;
    }
    return vec3<f32>(0.0, 1.0, 0.0);
}

// Shades a 3D cylindrical rock / wall at world position `pos` with surface normal `n_rock`.
fn shade_3d_cylinder_rock(pos: vec3<f32>, rd: vec3<f32>, n_rock: vec3<f32>, light_dir: vec3<f32>) -> vec3<f32> {
    let diff = max(dot(n_rock, light_dir), 0.18);
    let half_v = normalize(light_dir - rd);
    let spec = pow(max(dot(n_rock, half_v), 0.0), 32.0);
    // Subtle wet water-line darkening where the cylinder meets the river surface:
    let wet_band = smoothstep(RIVER_SURFACE_Y + 0.015, RIVER_SURFACE_Y - 0.01, pos.y);
    let base_stone = mix(vec3<f32>(0.44, 0.47, 0.51), vec3<f32>(0.25, 0.28, 0.32), wet_band);
    let ambient = vec3<f32>(0.10, 0.12, 0.15);
    return ambient + base_stone * diff + vec3<f32>(0.35, 0.38, 0.42) * spec * (0.4 + 0.6 * wet_band);
}

// Raycasts against all 3D vertical cylindrical obstacles (`obs.x >= 0.45`, `y in [RIVER_BED_Y, ROCK_TOP_Y]`).
// Uses analytical top-cap intersection (`y = ROCK_TOP_Y`) plus ray-march + 5-step binary search (bisection)
// for the vertical cylinder side walls, eliminating all discrete slice/pancake artifacts!
// Returns `vec4<f32>(t_hit, normal.xyz)`, or `t_hit = 1e5` if no cylinder is hit before `t_max`.
fn intersect_river_cylinders(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> vec4<f32> {
    if params.enable_obstacles == 0u {
        return vec4<f32>(1e5, 0.0, 1.0, 0.0);
    }

    // Clip `[t_min, t_max]` to the vertical slab `y in [RIVER_BED_Y, ROCK_TOP_Y]`:
    let cyl_slab = intersect_aabb(
        ro,
        rd,
        vec3<f32>(-0.48, RIVER_BED_Y, -0.48),
        vec3<f32>(0.48, ROCK_TOP_Y, 0.48),
    );
    let t0 = max(t_min, max(cyl_slab.x, 0.0));
    let t1 = min(t_max, cyl_slab.y);
    if t0 >= t1 {
        return vec4<f32>(1e5, 0.0, 1.0, 0.0);
    }

    // 1. Check if the ray enters through the flat horizontal top cap at `y = ROCK_TOP_Y`:
    let p_entry = ro + rd * t0;
    let uvw_entry = world_to_uvw(p_entry);
    let obs_entry = sample_river_obs(uvw_entry.x, uvw_entry.z);
    if obs_wall_coverage(obs_entry) >= 0.45 {
        let side_n = eval_cylinder_side_normal(uvw_entry.x, uvw_entry.z);
        let rim_bevel = 1.0 - smoothstep(0.45, 0.65, obs_wall_coverage(obs_entry));
        let n_cap = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), side_n, rim_bevel * 0.45));
        return vec4<f32>(t0, n_cap);
    }

    // 2. March along `[t0, t1]` to detect entry into a vertical cylinder side wall, then refine with 5-step bisection:
    let num_steps = 36;
    let dt = (t1 - t0) / f32(num_steps);
    var t_prev = t0;
    for (var i = 1; i <= num_steps; i = i + 1) {
        let t_curr = t0 + f32(i) * dt;
        let p_curr = ro + rd * t_curr;
        let uvw_c = world_to_uvw(p_curr);
        if obs_wall_coverage(sample_river_obs(uvw_c.x, uvw_c.z)) >= 0.45 {
            var a = t_prev;
            var b = t_curr;
            for (var b_iter = 0; b_iter < 5; b_iter = b_iter + 1) {
                let mid = 0.5 * (a + b);
                let uvw_m = world_to_uvw(ro + rd * mid);
                if obs_wall_coverage(sample_river_obs(uvw_m.x, uvw_m.z)) >= 0.45 {
                    b = mid;
                } else {
                    a = mid;
                }
            }
            let t_exact = 0.5 * (a + b);
            let uvw_hit = world_to_uvw(ro + rd * t_exact);
            let n_side = eval_cylinder_side_normal(uvw_hit.x, uvw_hit.z);
            return vec4<f32>(t_exact, n_side);
        }
        t_prev = t_curr;
    }

    return vec4<f32>(1e5, 0.0, 1.0, 0.0);
}

// Evaluates the physical free-surface water elevation at horizontal `(u, w)` in `[0, 1]^2`.
fn eval_water_surface_height(u: f32, w: f32) -> f32 {
    let s_dims = sim_dims();
    let eps = max(params.inv_sim_size.x * 1.5, 0.008);
    let c0 = vec3<f32>(clamp(u, 0.0, 1.0), clamp(w, 0.0, 1.0), 0.5);
    let cx1 = vec3<f32>(clamp(u + eps, 0.0, 1.0), clamp(w, 0.0, 1.0), 0.5);
    let cx0 = vec3<f32>(clamp(u - eps, 0.0, 1.0), clamp(w, 0.0, 1.0), 0.5);
    let cz1 = vec3<f32>(clamp(u, 0.0, 1.0), clamp(w + eps, 0.0, 1.0), 0.5);
    let cz0 = vec3<f32>(clamp(u, 0.0, 1.0), clamp(w - eps, 0.0, 1.0), 0.5);

    let p = 0.4 * trilerp(pressure_tex, c0, s_dims).x + 0.15 * (
        trilerp(pressure_tex, cx1, s_dims).x +
        trilerp(pressure_tex, cx0, s_dims).x +
        trilerp(pressure_tex, cz1, s_dims).x +
        trilerp(pressure_tex, cz0, s_dims).x
    );

    let drag = max(1.0 - params.velocity_dissipation, 0.002);
    let p_head = drag * params.inflow_velocity * params.sim_size.x;
    let p_background = p_head * (1.0 - u);
    let boundary_taper = smoothstep(0.04, 0.14, u) * (1.0 - smoothstep(0.86, 0.96, u))
        * smoothstep(0.02, 0.08, w) * (1.0 - smoothstep(0.92, 0.98, w));
    let p_pert = (p - p_background) * boundary_taper;

    let vort_mag = length(trilerp(curl_tex, c0, s_dims).xyz) * boundary_taper;

    let bow_and_wake_h = clamp(p_pert * 0.00018, -0.012, 0.016);
    let vortex_dimple = -clamp(vort_mag * 0.0008, 0.0, 0.009);
    return RIVER_SURFACE_Y + bow_and_wake_h + vortex_dimple;
}

// Evaluates clean, subtle 3D boundary markers (Source = soft emerald tint, Drain = soft amber tint)
// without any procedural sine waves.
fn eval_3d_surface_markers(sim_uv: vec2<f32>, base_col: vec3<f32>) -> vec3<f32> {
    if !show_boundary_markers() {
        return base_col;
    }

    var col = base_col;
    let obs = sample_river_obs(sim_uv.x, sim_uv.y);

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
    let d_dims = dye_dims();
    let light_dir = normalize(vec3<f32>(-0.35, 0.82, 0.45));
    let sky_bg = sample_env_sky(rd) * 0.45;

    // First check if the ray hits any 3D cylindrical rock in `[t_bounds.x, t_bounds.y]`:
    let cyl_hit = intersect_river_cylinders(ro, rd, max(t_bounds.x, 0.0), t_bounds.y);

    // Intersect the ray with the bounding box of the river slab `[-0.48, 0.48] x [RIVER_BED_Y, RIVER_SURFACE_Y + 0.03] x [-0.48, 0.48]`:
    let water_box = intersect_aabb(
        ro,
        rd,
        vec3<f32>(-0.48, RIVER_BED_Y, -0.48),
        vec3<f32>(0.48, RIVER_SURFACE_Y + 0.03, 0.48),
    );

    if water_box.x >= water_box.y || water_box.y <= 0.0 {
        if cyl_hit.x < 1e4 {
            return shade_3d_cylinder_rock(ro + rd * cyl_hit.x, rd, cyl_hit.yzw, light_dir);
        }
        return sky_bg;
    }

    let t_box_in = max(water_box.x, 0.0);
    let p_box_in = ro + rd * t_box_in;
    let uvw_box_in = world_to_uvw(p_box_in);
    let h_at_box_in = eval_water_surface_height(uvw_box_in.x, uvw_box_in.z);

    var hit_water = false;
    var entered_side_wall = false;
    var t_water_in = t_box_in;
    var p_surf = p_box_in;
    var uvw_surf = uvw_box_in;
    var water_h = h_at_box_in;
    var n_entry = vec3<f32>(0.0, 1.0, 0.0);

    // Case A: Ray hits the vertical cut-away side face of the 3D water slab (`RIVER_BED_Y <= p_box_in.y <= h_at_box_in`)!
    if p_box_in.y <= h_at_box_in && p_box_in.y >= RIVER_BED_Y {
        hit_water = true;
        entered_side_wall = true;
        if abs(p_box_in.x) > abs(p_box_in.z) {
            n_entry = vec3<f32>(sign(p_box_in.x), 0.0, 0.0);
        } else {
            n_entry = vec3<f32>(0.0, 0.0, sign(p_box_in.z));
        }
    } else if rd.y < -1e-4 {
        // Case B: Ray enters from above the water surface (`p_box_in.y > h_at_box_in`) and travels downward:
        let t_plane = (RIVER_SURFACE_Y - ro.y) / rd.y;
        if t_plane >= t_box_in && t_plane <= water_box.y {
            let p_approx = ro + rd * t_plane;
            let uvw_approx = world_to_uvw(p_approx);
            let h1 = eval_water_surface_height(uvw_approx.x, uvw_approx.z);
            let t_refined = clamp((h1 - ro.y) / rd.y, t_box_in, water_box.y);
            let p_ref = ro + rd * t_refined;
            if abs(p_ref.x) <= 0.4805 && abs(p_ref.z) <= 0.4805 && p_ref.y >= RIVER_BED_Y {
                hit_water = true;
                t_water_in = t_refined;
                p_surf = p_ref;
                uvw_surf = world_to_uvw(p_surf);
                water_h = eval_water_surface_height(uvw_surf.x, uvw_surf.z);
            }
        }
    }

    if !hit_water {
        if cyl_hit.x < 1e4 {
            return shade_3d_cylinder_rock(ro + rd * cyl_hit.x, rd, cyl_hit.yzw, light_dir);
        }
        return sky_bg;
    }

    // If a 3D cylindrical rock is hit BEFORE the water surface/side entry (`cyl_hit.x <= t_water_in`),
    // shade the dry protruding part of the cylinder directly:
    if cyl_hit.x <= t_water_in {
        return shade_3d_cylinder_rock(ro + rd * cyl_hit.x, rd, cyl_hit.yzw, light_dir);
    }

    // Compute wave surface normal and wave curvature at `(uvw_surf.x, uvw_surf.z)`:
    let surface_sim_uv = vec2<f32>(uvw_surf.x, uvw_surf.z);
    let eps = 0.015;
    let hx1 = eval_water_surface_height(clamp(surface_sim_uv.x + eps, 0.0, 1.0), surface_sim_uv.y);
    let hx0 = eval_water_surface_height(clamp(surface_sim_uv.x - eps, 0.0, 1.0), surface_sim_uv.y);
    let hz1 = eval_water_surface_height(surface_sim_uv.x, clamp(surface_sim_uv.y + eps, 0.0, 1.0));
    let hz0 = eval_water_surface_height(surface_sim_uv.x, clamp(surface_sim_uv.y - eps, 0.0, 1.0));
    let n_wave = normalize(vec3<f32>(-(hx1 - hx0) / (2.0 * eps), 1.0, -(hz1 - hz0) / (2.0 * eps)));

    if !entered_side_wall {
        n_entry = n_wave;
    }

    // Dielectric Fresnel reflection & sun glint on the water surface / cut-away glass wall:
    let cos_i = max(dot(-rd, n_entry), 0.0);
    let fresnel = 0.02 + 0.98 * pow(1.0 - cos_i, 5.0);
    let sky_refl = sample_env_sky(reflect(rd, n_entry));
    let half_v = normalize(light_dir - rd);
    let sun_glint = pow(max(dot(n_entry, half_v), 0.0), 96.0) * select(1.4, 0.35, entered_side_wall);
    let surface_spec = sky_refl * (fresnel * select(0.55, 0.28, entered_side_wall))
        + vec3<f32>(1.0, 0.97, 0.90) * sun_glint;

    // Refract the ray into the 3D water slab (`n_air / n_water = 1.0 / 1.333`) for true depth parallax!
    let rd_water = normalize(refract(rd, n_entry, 1.0 / 1.333));
    let inner_box = intersect_aabb(
        p_surf,
        rd_water,
        vec3<f32>(-0.48, RIVER_BED_Y, -0.48),
        vec3<f32>(0.48, ROCK_TOP_Y, 0.48),
    );
    let t_sub_max = max(inner_box.y, 0.01);

    // Check if the refracted underwater ray hits a submerged 3D cylinder wall:
    let sub_cyl = intersect_river_cylinders(p_surf, rd_water, 0.002, t_sub_max);
    let hit_sub_cyl = sub_cyl.x < t_sub_max;
    let water_path_len = min(sub_cyl.x, t_sub_max);
    let p_exit = p_surf + rd_water * water_path_len;

    // Shade the underwater background (submerged cylinder wall, pebbled riverbed floor, or far water wall):
    var bottom_col = vec3<f32>(0.08, 0.26, 0.35);
    if hit_sub_cyl {
        bottom_col = shade_3d_cylinder_rock(p_exit, rd_water, sub_cyl.yzw, light_dir) * 0.76;
    } else if p_exit.y <= RIVER_BED_Y + 0.006 {
        let floor_uv = clamp(vec2<f32>(p_exit.x + 0.5, p_exit.z + 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
        // Subtle procedural riverbed stone mosaic so your eye perceives 3D depth parallax through the water:
        let pebble_cell = fract(floor_uv * 18.0) - 0.5;
        let pebble_shade = 0.90 + 0.10 * smoothstep(0.45, 0.15, length(pebble_cell));

        // Sunlight caustics from wave curvature + soft underwater shadow around cylinders:
        let f_hx1 = eval_water_surface_height(clamp(floor_uv.x + eps, 0.0, 1.0), floor_uv.y);
        let f_hx0 = eval_water_surface_height(clamp(floor_uv.x - eps, 0.0, 1.0), floor_uv.y);
        let f_hz1 = eval_water_surface_height(floor_uv.x, clamp(floor_uv.y + eps, 0.0, 1.0));
        let f_hz0 = eval_water_surface_height(floor_uv.x, clamp(floor_uv.y - eps, 0.0, 1.0));
        let f_hc  = eval_water_surface_height(floor_uv.x, floor_uv.y);
        let laplacian_h = (f_hx1 + f_hx0 + f_hz1 + f_hz0 - 4.0 * f_hc) / (eps * eps);
        let caustic = clamp(1.0 - laplacian_h * 0.032, 0.68, 1.75);

        let bed_obs = sample_river_obs(floor_uv.x - 0.02, floor_uv.y).x;
        let rock_shadow = 1.0 - 0.35 * smoothstep(0.10, 0.50, bed_obs);
        bottom_col = vec3<f32>(0.11, 0.30, 0.38) * pebble_shade * caustic * rock_shadow;
    }

    // Sample the dye stream at entry and midpoint along the refracted underwater ray:
    let p_mid = p_surf + rd_water * (0.45 * water_path_len);
    let uvw_mid = world_to_uvw(p_mid);
    let dye_surf = trilerp(dye_tex, vec3<f32>(surface_sim_uv, 0.5), d_dims);
    let dye_mid  = trilerp(dye_tex, vec3<f32>(uvw_mid.x, uvw_mid.z, 0.5), d_dims);
    let dye = select(0.55 * dye_surf + 0.45 * dye_mid, dye_surf, entered_side_wall);

    let dye_conc = max(dye.r, max(dye.g, dye.b));
    let water_tint = vec3<f32>(0.05, 0.30, 0.44);
    let stream_col = mix(water_tint, clamp(dye.rgb, vec3<f32>(0.0), vec3<f32>(1.35)), clamp(dye_conc * 1.15, 0.0, 1.0));
    let extinction = 2.6 + dye_conc * 9.5;
    let transmittance = exp(-extinction * water_path_len);

    var water_col = mix(stream_col, bottom_col, transmittance) + surface_spec;

    // Highlight the meniscus line where the top water surface meets the cut-away side wall:
    if entered_side_wall {
        let meniscus_dist = abs(p_surf.y - water_h);
        let meniscus_line = exp(-pow(meniscus_dist / 0.004, 2.0));
        water_col = water_col * 0.88 + vec3<f32>(0.45, 0.72, 0.85) * meniscus_line * 0.45;
    } else if dye_surf.a > 0.015 {
        let foam_alpha = clamp(dye_surf.a * 1.35, 0.0, 0.92);
        water_col = mix(water_col, vec3<f32>(0.95, 0.98, 1.0), foam_alpha);
    }

    return eval_3d_surface_markers(surface_sim_uv, water_col);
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
