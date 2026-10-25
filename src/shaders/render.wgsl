// Fullscreen visualization shader.
//
// Draws a single oversized triangle covering the entire viewport (`vertex_index` 0, 1, 2)
// and samples the simulation textures according to `params.display_mode`.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var dye_tex: texture_3d<f32>;
@group(0) @binding(2) var vel_tex: texture_3d<f32>;
@group(0) @binding(3) var pressure_tex: texture_3d<f32>;
@group(0) @binding(4) var div_tex: texture_3d<f32>;
@group(0) @binding(5) var curl_tex: texture_3d<f32>;
@group(0) @binding(6) var obs_tex: texture_3d<f32>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let x = f32(i32(vertex_index & 1u) << 2u) - 1.0;
    let y = f32(i32(vertex_index & 2u) << 1u) - 1.0;

    var out: VertexOutput;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    return out;
}

fn hsv_to_rgb(h: f32, s: f32, v: f32) -> vec3<f32> {
    let k = vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0);
    let p = abs(fract(vec3<f32>(h) + k) * 6.0 - 3.0);
    return v * mix(vec3<f32>(1.0), clamp(p - 1.0, vec3<f32>(0.0), vec3<f32>(1.0)), s);
}

fn signed_heatmap(val: f32) -> vec3<f32> {
    let t = clamp(val, -1.0, 1.0);
    let pos = max(t, 0.0);
    let neg = max(-t, 0.0);
    let base = vec3<f32>(0.05, 0.05, 0.07);
    let warm = vec3<f32>(0.95, 0.30, 0.12) * pos + vec3<f32>(0.3, 0.5, 0.0) * (pos * pos);
    let cool = vec3<f32>(0.10, 0.45, 0.95) * neg + vec3<f32>(0.0, 0.3, 0.3) * (neg * neg);
    return base + warm + cool;
}

fn sample_dye_2d(uv: vec2<f32>) -> vec4<f32> {
    return trilerp(dye_tex, vec3<f32>(uv, 0.5), dye_dims());
}

fn sample_obs_2d(uv: vec2<f32>) -> vec4<f32> {
    return trilerp(obs_tex, vec3<f32>(uv, 0.5), sim_dims());
}

fn shade_milk_in_coffee(uv: vec2<f32>, dye: vec4<f32>) -> vec3<f32> {
    let m = max(dye.r, max(dye.g, dye.b));

    let espresso_dark = vec3<f32>(0.045, 0.022, 0.012);
    let caramel_mid   = vec3<f32>(0.56, 0.29, 0.11);
    let cream_white   = vec3<f32>(0.97, 0.93, 0.85);

    let t_caramel = 1.0 - exp(-m * 2.4);
    let t_cream   = 1.0 - exp(-max(m - 0.14, 0.0) * 1.65);

    var color = mix(espresso_dark, caramel_mid, t_caramel);
    color = mix(color, cream_white, t_cream * t_cream);

    let dx = vec2<f32>(params.inv_dye_size.x * 2.0, 0.0);
    let dy = vec2<f32>(0.0, params.inv_dye_size.y * 2.0);
    let d_right = sample_dye_2d(uv + dx);
    let d_left  = sample_dye_2d(uv - dx);
    let d_top   = sample_dye_2d(uv + dy);
    let d_bot   = sample_dye_2d(uv - dy);

    let m_right = max(d_right.r, max(d_right.g, d_right.b));
    let m_left  = max(d_left.r, max(d_left.g, d_left.b));
    let m_top   = max(d_top.r, max(d_top.g, d_top.b));
    let m_bot   = max(d_bot.r, max(d_bot.g, d_bot.b));

    let grad_m = 0.5 * vec2<f32>(m_right - m_left, m_top - m_bot);
    let normal = normalize(vec3<f32>(-grad_m * 1.5, 1.0));
    let light_dir = normalize(vec3<f32>(-0.45, -0.6, 0.75));
    let rim_spec = pow(max(dot(normal, light_dir), 0.0), 16.0) * clamp(length(grad_m) * 1.5, 0.0, 1.0);

    // In 2D RiverRocks mode, also blend whitewater surface bubbles (`dye.a`) over the stream!
    if params.scenario_mode == 1u && dye.a > 0.01 {
        let foam_alpha = clamp(dye.a * 1.4, 0.0, 0.92);
        color = mix(color, vec3<f32>(0.94, 0.97, 1.0), foam_alpha);
    }

    return color + vec3<f32>(0.10, 0.08, 0.05) * rim_spec;
}

fn shade_river_rock(uv: vec2<f32>, obs: vec4<f32>) -> vec3<f32> {
    let inv_mask = 1.0 / max(obs.x, 1e-3);
    let dome = clamp(obs.w * inv_mask, 0.0, 1.0);

    let step_x = vec2<f32>(params.inv_sim_size.x * 1.5, 0.0);
    let step_y = vec2<f32>(0.0, params.inv_sim_size.y * 1.5);
    let h_r = sample_obs_2d(uv + step_x).w;
    let h_l = sample_obs_2d(uv - step_x).w;
    let h_t = sample_obs_2d(uv + step_y).w;
    let h_b = sample_obs_2d(uv - step_y).w;

    let grad_h = vec2<f32>(h_r - h_l, h_t - h_b) * 2.2;
    let normal = normalize(vec3<f32>(-grad_h, 1.0));
    let light_dir = normalize(vec3<f32>(-0.5, -0.55, 0.67));
    let view_dir = vec3<f32>(0.0, 0.0, 1.0);
    let half_vec = normalize(light_dir + view_dir);

    let diff = max(dot(normal, light_dir), 0.0);
    let spec = pow(max(dot(normal, half_vec), 0.0), 28.0);

    let rock_dark = vec3<f32>(0.22, 0.25, 0.29);
    let rock_lit  = vec3<f32>(0.50, 0.53, 0.57);
    let rim_moss  = vec3<f32>(0.26, 0.38, 0.34) * (1.0 - dome);
    return mix(rock_dark, rock_lit, diff) + rim_moss * 0.4 + vec3<f32>(0.30, 0.34, 0.38) * spec;
}

fn shade_guinness_pour(uv: vec2<f32>, dye: vec4<f32>, obs: vec4<f32>) -> vec3<f32> {
    let bg_pub = vec3<f32>(0.035, 0.030, 0.038);

    if params.enable_obstacles != 0u && obs.x > 0.15 {
        let glass_rim = exp(-pow((obs.x - 0.48) * 7.0, 2.0));
        let base_foot = smoothstep(0.90, 0.94, uv.y) * smoothstep(0.24, 0.18, abs(uv.x - 0.5));
        let glass_col = vec3<f32>(0.38, 0.40, 0.44) * glass_rim + vec3<f32>(0.16, 0.17, 0.20) * base_foot;
        if obs.x > 0.65 {
            return bg_pub + glass_col;
        }
    }

    let phi = clamp(dye.a, 0.0, 1.0);
    let foam_dryness = clamp(dye.r, 0.0, 1.0);

    let s1 = params.inv_dye_size * 2.0;
    let s2 = params.inv_dye_size * 7.5;
    let phi_near = 0.25 * (
        sample_dye_2d(uv + vec2<f32>(s1.x, 0.0)).a +
        sample_dye_2d(uv - vec2<f32>(s1.x, 0.0)).a +
        sample_dye_2d(uv + vec2<f32>(0.0, s1.y)).a +
        sample_dye_2d(uv - vec2<f32>(0.0, s1.y)).a
    );
    let phi_wide = 0.25 * (
        sample_dye_2d(uv + vec2<f32>(s2.x, 0.0)).a +
        sample_dye_2d(uv - vec2<f32>(s2.x, 0.0)).a +
        sample_dye_2d(uv + vec2<f32>(0.0, s2.y)).a +
        sample_dye_2d(uv - vec2<f32>(0.0, s2.y)).a
    );
    let phi_sss = 0.50 * phi + 0.30 * phi_near + 0.20 * phi_wide;

    let r_cyl = clamp(abs(uv.x - 0.5) / 0.28, 0.0, 1.0);
    let chord_depth = sqrt(max(1.0 - r_cyl * r_cyl * 0.72, 0.15)) * mix(1.25, 0.62, smoothstep(0.35, 0.90, uv.y));
    let sigma_a = vec3<f32>(2.15, 13.5, 34.0);
    let backlit_light = vec3<f32>(0.52, 0.38, 0.28);
    let stout_body = vec3<f32>(0.025, 0.006, 0.003) + backlit_light * exp(-sigma_a * chord_depth);

    let caramel_sss = vec3<f32>(0.62, 0.36, 0.15);
    let tan_cascade = vec3<f32>(0.86, 0.67, 0.42);
    let t_sss  = 1.0 - exp(-phi_sss * 3.8);
    let t_wave = 1.0 - exp(-max(phi - 0.08, 0.0) * 4.2);
    var liquid_col = mix(stout_body, caramel_sss, t_sss);
    liquid_col = mix(liquid_col, tan_cascade, t_wave);

    let wet_crema  = vec3<f32>(0.85, 0.74, 0.56);
    let dry_ivory  = vec3<f32>(0.97, 0.93, 0.84);
    let foam_fraction = smoothstep(0.52, 0.72, max(phi_sss, foam_dryness * 0.85));
    let foam_col = mix(wet_crema, dry_ivory, smoothstep(0.58, 0.85, max(phi, foam_dryness)));
    liquid_col = mix(liquid_col, foam_col, foam_fraction);

    let cos_theta = sqrt(max(1.0 - r_cyl * r_cyl * 0.88, 0.05));
    let f0_glass = 0.042;
    let fresnel = f0_glass + (1.0 - f0_glass) * pow(1.0 - cos_theta, 5.0);
    let spec_band_l = exp(-pow((uv.x - 0.26) * 20.0, 2.0)) * 0.08;
    let spec_band_r = exp(-pow((uv.x - 0.74) * 24.0, 2.0)) * 0.05;
    liquid_col += vec3<f32>(0.96, 0.92, 0.86) * (fresnel * 0.35 + spec_band_l + spec_band_r);

    if params.enable_obstacles != 0u && obs.x > 0.05 {
        let rim_highlight = exp(-pow((obs.x - 0.45) * 7.0, 2.0));
        let alpha = smoothstep(0.28, 0.62, obs.x);
        liquid_col = mix(liquid_col, bg_pub, alpha) + vec3<f32>(0.35, 0.37, 0.42) * rim_highlight;
    }

    return liquid_col;
}

fn overlay_boundary_and_cursor_markers(uv: vec2<f32>, base_color: vec3<f32>, obs: vec4<f32>) -> vec3<f32> {
    if (params.use_f32_bilerp & 2u) == 0u {
        return base_color;
    }

    var color = base_color;

    // 1. Liquid Source (Inlet) visual indicator (`obs.y > 0.1`):
    //    Draws a subtle emerald-cyan glowing rim & gentle flow chevrons pointing along `obs.zw`.
    if obs.x < 0.25 && obs.y > 0.10 {
        let strength = smoothstep(0.10, 0.65, obs.y);
        let dir = select(vec2<f32>(1.0, 0.0), normalize(obs.zw), length(obs.zw) > 0.1);
        let perp = vec2<f32>(-dir.y, dir.x);
        let t = f32(params.frame_counter) * 0.08;
        let along = dot(uv * 24.0, dir) - t;
        let across = abs(fract(dot(uv * 10.0, perp)) - 0.5);
        let chevron = 0.5 + 0.5 * sin(along * 6.28318 - across * 4.5);
        let edge_rim = smoothstep(0.10, 0.45, obs.y) * (1.0 - smoothstep(0.55, 0.92, obs.y));
        let source_col = vec3<f32>(0.10, 0.92, 0.68) * (0.35 + 0.65 * chevron) + vec3<f32>(0.4, 1.0, 0.85) * edge_rim;
        color = mix(color, source_col, strength * 0.30);
    }

    // 2. Liquid Drain (Outlet / Sink) visual indicator (`obs.y < -0.1`):
    //    Draws a subtle warm amber/coral sink rim showing where liquid exits.
    if obs.x < 0.25 && obs.y < -0.10 {
        let strength = smoothstep(0.10, 0.65, -obs.y);
        let grate = 0.5 + 0.5 * sin((uv.x + uv.y) * 90.0) * sin((uv.x - uv.y) * 90.0);
        let edge_rim = smoothstep(0.10, 0.45, -obs.y) * (1.0 - smoothstep(0.55, 0.92, -obs.y));
        let drain_col = mix(vec3<f32>(0.02, 0.01, 0.02), vec3<f32>(0.95, 0.38, 0.20), grate * 0.45 + edge_rim * 0.8);
        color = mix(color, drain_col, strength * 0.35);
    }

    let aspect = params.sim_size.x * params.inv_sim_size.y;
    let diff = vec2<f32>((uv.x - params.splat_pos.x) * aspect, uv.y - params.splat_pos.y);
    let dist = length(diff);
    let target_r = select(params.splat_radius, params.splat_radius * 1.5, params.obstacle_brush_mode != 0u);
    let ring_thickness = params.inv_sim_size.y * 1.4;
    let ring = exp(-pow((dist - target_r) / max(ring_thickness, 1e-4), 2.0));

    if ring > 0.02 {
        var ring_col = vec3<f32>(0.95, 0.92, 0.85);
        if params.obstacle_brush_mode == 1u {
            ring_col = vec3<f32>(0.65, 0.72, 0.80);
        } else if params.obstacle_brush_mode == 2u {
            ring_col = vec3<f32>(1.0, 0.30, 0.30);
        } else if params.obstacle_brush_mode == 3u {
            ring_col = vec3<f32>(0.15, 0.98, 0.70);
        } else if params.obstacle_brush_mode == 4u {
            ring_col = vec3<f32>(0.98, 0.45, 0.20);
        }
        color = mix(color, ring_col, ring * 0.65);
    }

    return color;
}

fn composite_obstacle(uv: vec2<f32>, color: vec3<f32>, obs: vec4<f32>, shaded_rock: bool) -> vec3<f32> {
    var out_col = color;
    if params.enable_obstacles != 0u && obs.x > 0.15 {
        if params.scenario_mode == 2u && shaded_rock {
            out_col = shade_guinness_pour(uv, sample_dye_2d(uv), obs);
        } else {
            let alpha = smoothstep(0.18, 0.52, obs.x);
            let rock_col = select(vec3<f32>(0.22, 0.24, 0.28), shade_river_rock(uv, obs), shaded_rock);
            out_col = mix(out_col, rock_col, alpha);
        }
    }
    return overlay_boundary_and_cursor_markers(uv, out_col, obs);
}

// ============================================================================
// Milestone 13: 3D Volumetric Raymarcher & `webgpu-water` Free-Surface Renderer
// ============================================================================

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
        // Outdoor river canyon sky
        let sky = mix(vec3<f32>(0.55, 0.72, 0.88), vec3<f32>(0.18, 0.38, 0.68), clamp(rd.y * 0.8 + 0.2, 0.0, 1.0));
        return sky + vec3<f32>(1.0, 0.95, 0.85) * sun;
    }
    // Warm indoor café / pub studio lighting
    let zenith = vec3<f32>(0.16, 0.14, 0.18);
    let horizon = vec3<f32>(0.07, 0.06, 0.08);
    let studio_strip = smoothstep(0.75, 0.92, dot(rd, normalize(vec3<f32>(-0.6, 0.55, 0.58)))) * 0.65;
    return mix(horizon, zenith, clamp(rd.y * 0.5 + 0.5, 0.0, 1.0)) + vec3<f32>(0.98, 0.92, 0.82) * (sun * 0.4 + studio_strip);
}

// Evaluates the `webgpu-water`-style dynamic free-surface wave height at horizontal `(u, w)` in `[0, 1]^2`.
// Couples the pressure field $p$, velocity curl/speed, and capillary ripples into a physical water surface!
fn eval_water_surface_height(u: f32, w: f32) -> f32 {
    let s_dims = sim_dims();
    let sample_uvw = vec3<f32>(u, 0.35, w);
    let p = trilerp(pressure_tex, sample_uvw, s_dims).x;
    let vel = trilerp(vel_tex, sample_uvw, s_dims).xyz;
    let t = f32(params.frame_counter) * 0.045;

    // Combine hydrodynamic pressure elevation ($p / (\rho g)$), Kelvin wake waves, and capillary ripples:
    let capillary = 0.0045 * sin(u * 28.0 - t * 2.4 + w * 9.0) * cos(w * 24.0 + t * 1.7)
        + 0.0025 * sin((u + w) * 44.0 - t * 3.8);
    let pressure_wave = clamp(p * 0.00018, -0.045, 0.055);
    let wake_wave = clamp((vel.y * -0.00025) + length(vel.xz) * 0.00012 * sin(u * 36.0 - t * 3.1), -0.03, 0.03);
    return 0.16 + pressure_wave + wake_wave + capillary;
}

// Evaluates subtle 3D boundary markers (Source = emerald glow, Drain = amber glow, Cursor = 3D ring)
// on the water surface or pool floor at horizontal simulation coordinates `sim_uv` in `[0, 1]^2`.
fn eval_3d_surface_markers(sim_uv: vec2<f32>, base_col: vec3<f32>) -> vec3<f32> {
    if (params.use_f32_bilerp & 2u) == 0u {
        return base_col;
    }

    var col = base_col;
    let obs = trilerp(obs_tex, vec3<f32>(sim_uv, 0.5), sim_dims());

    // 1. Subtle 3D Source indicator on the water/floor (`obs.y > 0.1`):
    if obs.x < 0.25 && obs.y > 0.10 {
        let strength = smoothstep(0.10, 0.65, obs.y);
        let dir = select(vec2<f32>(1.0, 0.0), normalize(obs.zw), length(obs.zw) > 0.1);
        let perp = vec2<f32>(-dir.y, dir.x);
        let t = f32(params.frame_counter) * 0.08;
        let along = dot(sim_uv * 24.0, dir) - t;
        let across = abs(fract(dot(sim_uv * 10.0, perp)) - 0.5);
        let chevron = smoothstep(0.15, 0.65, 0.5 + 0.5 * sin(along * 6.28318 - across * 5.0));
        let source_col = vec3<f32>(0.12, 0.95, 0.72) * (0.4 + 0.6 * chevron);
        col = mix(col, source_col, strength * 0.35);
    }

    // 2. Subtle 3D Drain indicator on the water/floor (`obs.y < -0.1`):
    if obs.x < 0.25 && obs.y < -0.10 {
        let strength = smoothstep(0.10, 0.65, -obs.y);
        let grate = 0.5 + 0.5 * sin((sim_uv.x + sim_uv.y) * 90.0) * sin((sim_uv.x - sim_uv.y) * 90.0);
        let drain_col = mix(vec3<f32>(0.05, 0.02, 0.02), vec3<f32>(0.98, 0.42, 0.20), grate * 0.65);
        col = mix(col, drain_col, strength * 0.38);
    }

    // 3. 3D Brush Reticle projected directly onto the water/vessel surface around `params.splat_pos`:
    let dist = length(sim_uv - params.splat_pos);
    let target_r = select(params.splat_radius, params.splat_radius * 1.5, params.obstacle_brush_mode != 0u);
    let ring = exp(-pow((dist - target_r) / 0.0055, 2.0));
    if ring > 0.02 {
        var ring_col = vec3<f32>(0.96, 0.93, 0.86);
        if params.obstacle_brush_mode == 1u {
            ring_col = vec3<f32>(0.65, 0.72, 0.80);
        } else if params.obstacle_brush_mode == 2u {
            ring_col = vec3<f32>(1.0, 0.30, 0.30);
        } else if params.obstacle_brush_mode == 3u {
            ring_col = vec3<f32>(0.15, 0.98, 0.70);
        } else if params.obstacle_brush_mode == 4u {
            ring_col = vec3<f32>(0.98, 0.45, 0.20);
        }
        col = mix(col, ring_col, ring * 0.75);
    }

    return col;
}

// Renders the 3D `webgpu-water` Pool / River with Rocks scene:
// - Refracted & reflected dynamic free-surface water waves with Fresnel equations
// - Underwater riverbed pebbles & tile mosaic illuminated by refracted directional sunlight caustics
// - Wet 3D protruding river boulders (`obs.w`) with whitewater surface bubbles/foam (`dye.a`) in wakes
// - Volumetric colored dye ribbons carried through the 3D water column
fn render_3d_water_pool(ro: vec3<f32>, rd: vec3<f32>, t_bounds: vec2<f32>) -> vec3<f32> {
    let s_dims = sim_dims();
    let d_dims = dye_dims();
    let light_dir = normalize(vec3<f32>(-0.35, 0.82, 0.45));

    let t_start = max(t_bounds.x, 0.0);
    let t_end = t_bounds.y;
    let num_steps = 56;
    let dt_step = (t_end - t_start) / f32(num_steps);

    var accum_col = vec3<f32>(0.0);
    var transmittance = 1.0;
    var hit_surface = false;
    var surface_spec = vec3<f32>(0.0);
    var surface_sim_uv = vec2<f32>(-1.0);
    var refracted_rd = rd;

    for (var i = 0; i < num_steps; i = i + 1) {
        let t = t_start + (f32(i) + 0.5) * dt_step;
        let pos = ro + rd * t;
        let uvw = world_to_uvw(pos);

        // 1. Check 3D Boulder / Obstacle intersection (`pos.y < -0.5 + obs_height`)
        let obs = trilerp(obs_tex, vec3<f32>(uvw.x, uvw.z, 0.5), s_dims);
        let boulder_top = -0.48 + obs.w * 0.72 * smoothstep(0.15, 0.50, obs.x);
        if params.enable_obstacles != 0u && obs.x > 0.22 && pos.y <= boulder_top {
            let eps = 0.015;
            let h_x1 = trilerp(obs_tex, vec3<f32>(clamp(uvw.x + eps, 0.0, 1.0), uvw.z, 0.5), s_dims).w;
            let h_x0 = trilerp(obs_tex, vec3<f32>(clamp(uvw.x - eps, 0.0, 1.0), uvw.z, 0.5), s_dims).w;
            let h_z1 = trilerp(obs_tex, vec3<f32>(uvw.x, clamp(uvw.z + eps, 0.0, 1.0), 0.5), s_dims).w;
            let h_z0 = trilerp(obs_tex, vec3<f32>(uvw.x, clamp(uvw.z - eps, 0.0, 1.0), 0.5), s_dims).w;
            let n_rock = normalize(vec3<f32>(-(h_x1 - h_x0) * 8.0, 1.0, -(h_z1 - h_z0) * 8.0));
            let diff = max(dot(n_rock, light_dir), 0.15);
            let half_v = normalize(light_dir - rd);
            let spec = pow(max(dot(n_rock, half_v), 0.0), 36.0);
            let wet_darkening = select(1.0, 0.68, pos.y < 0.18);
            let rock_col = (vec3<f32>(0.34, 0.37, 0.41) * diff + vec3<f32>(0.45) * spec) * wet_darkening;
            accum_col += transmittance * rock_col;
            transmittance = 0.0;
            break;
        }

        // 2. Check air-water free surface wave intersection (`pos.y <= water_h`)
        let water_h = eval_water_surface_height(uvw.x, uvw.z);
        if pos.y <= water_h {
            if !hit_surface {
                hit_surface = true;
                surface_sim_uv = vec2<f32>(uvw.x, uvw.z);
                let eps = 0.012;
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
                refracted_rd = refract(rd, n_surf, 1.0 / 1.333);
            }

            // Sample 3D dye & whitewater surface foam (`dye.a`) inside the water column
            let sample_uvw = vec3<f32>(uvw.x, uvw.z, clamp((water_h - pos.y) / 0.65, 0.0, 1.0));
            let dye = trilerp(dye_tex, sample_uvw, d_dims);

            // Surface whitewater bubbles/foam near the top of the water (`water_h - pos.y < 0.08`)
            if water_h - pos.y < 0.08 && dye.a > 0.02 {
                let foam_density = dye.a * smoothstep(0.08, 0.0, water_h - pos.y) * 14.0;
                let a_step = 1.0 - exp(-foam_density * dt_step);
                accum_col += transmittance * a_step * vec3<f32>(0.95, 0.98, 1.0);
                transmittance *= 1.0 - a_step;
            }

            // Volumetric dye absorption & scattering in water
            let dye_conc = max(dye.r, max(dye.g, dye.b));
            let water_tint = vec3<f32>(0.06, 0.32, 0.46);
            let sample_col = mix(water_tint, clamp(dye.rgb, vec3<f32>(0.0), vec3<f32>(1.5)), clamp(dye_conc * 1.2, 0.0, 1.0));
            let density = 1.15 + dye_conc * 4.5;
            let a_step = 1.0 - exp(-density * dt_step);
            accum_col += transmittance * a_step * sample_col;
            transmittance *= 1.0 - a_step;
        }
    }

    // 3. Refracted Pool Floor / Riverbed with `webgpu-water` Sunlight Caustics!
    if transmittance > 0.01 {
        let floor_pos = ro + rd * t_end;
        let floor_uv = vec2<f32>(floor_pos.x + 0.5, floor_pos.z + 0.5);

        // Compute caustic convergence from the curvature (Laplacian) of the water wave heightfield!
        let eps = 0.014;
        let hc  = eval_water_surface_height(floor_uv.x, floor_uv.y);
        let hx1 = eval_water_surface_height(clamp(floor_uv.x + eps, 0.0, 1.0), floor_uv.y);
        let hx0 = eval_water_surface_height(clamp(floor_uv.x - eps, 0.0, 1.0), floor_uv.y);
        let hz1 = eval_water_surface_height(floor_uv.x, clamp(floor_uv.y + eps, 0.0, 1.0));
        let hz0 = eval_water_surface_height(floor_uv.x, clamp(floor_uv.y - eps, 0.0, 1.0));
        let laplacian_h = (hx1 + hx0 + hz1 + hz0 - 4.0 * hc) / (eps * eps);
        let caustic = clamp(1.0 - laplacian_h * 0.045, 0.25, 2.6);
        let caustic_glow = pow(caustic, 1.8);

        let tile_grid = abs(fract(floor_uv * 12.0) - 0.5);
        let grout = smoothstep(0.44, 0.49, max(tile_grid.x, tile_grid.y));
        let base_tile = mix(vec3<f32>(0.16, 0.46, 0.58), vec3<f32>(0.08, 0.24, 0.34), grout);
        let floor_col = base_tile * caustic_glow * 0.85;
        accum_col += transmittance * floor_col;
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
    let t_hit = intersect_aabb(ro, rd, box_min, box_max);

    if t_hit.x >= t_hit.y || t_hit.y <= 0.0 {
        return bg;
    }

    if params.scenario_mode == 1u && params.display_mode == 0u {
        return render_3d_water_pool(ro, rd, t_hit);
    }

    let s_dims = sim_dims();
    let d_dims = dye_dims();
    let t_start = max(t_hit.x, 0.0);
    let t_end = t_hit.y;
    let num_steps = 56;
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
        let is_solid = params.enable_obstacles != 0u && obs.x > 0.42;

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

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    if is_3d_mode() {
        return vec4<f32>(render_3d_volume(in.uv), 1.0);
    }

    let dye = sample_dye_2d(in.uv);
    let vel = trilerp(vel_tex, vec3<f32>(in.uv, 0.5), sim_dims()).xy;
    let pressure = trilerp(pressure_tex, vec3<f32>(in.uv, 0.5), sim_dims()).x;
    let div = trilerp(div_tex, vec3<f32>(in.uv, 0.5), sim_dims()).x;
    let curl = trilerp(curl_tex, vec3<f32>(in.uv, 0.5), sim_dims()).x;
    let obs = sample_obs_2d(in.uv);

    var color = vec3<f32>(0.0);

    switch params.display_mode {
        case 0u, default: {
            if params.scenario_mode == 2u {
                color = shade_guinness_pour(in.uv, dye, obs);
            } else {
                color = composite_obstacle(in.uv, shade_milk_in_coffee(in.uv, dye), obs, true);
            }
        }
        case 1u: {
            let speed = length(vel);
            let angle = atan2(vel.y, vel.x) / (2.0 * 3.14159265) + 0.5;
            let mag = clamp(speed * 0.004, 0.0, 1.0);
            color = composite_obstacle(in.uv, hsv_to_rgb(angle, 0.85, mag), obs, false);
        }
        case 2u: {
            color = composite_obstacle(in.uv, signed_heatmap(pressure * 0.015), obs, false);
        }
        case 3u: {
            color = composite_obstacle(in.uv, signed_heatmap(div * 0.08), obs, false);
        }
        case 4u: {
            color = composite_obstacle(in.uv, signed_heatmap(curl * 0.06), obs, false);
        }
        case 5u: {
            let bg = select(vec3<f32>(0.04, 0.035, 0.045), vec3<f32>(0.02, 0.055, 0.085), params.scenario_mode == 1u);
            let mapped_dye = vec3<f32>(1.0) - exp(-dye.rgb * 1.4);
            color = composite_obstacle(in.uv, bg + mapped_dye, obs, true);
        }
        case 6u: {
            if obs.x > 0.05 {
                let step_x = vec2<f32>(params.inv_sim_size.x * 1.5, 0.0);
                let step_y = vec2<f32>(0.0, params.inv_sim_size.y * 1.5);
                let gx = sample_obs_2d(in.uv + step_x).w - sample_obs_2d(in.uv - step_x).w;
                let gy = sample_obs_2d(in.uv + step_y).w - sample_obs_2d(in.uv - step_y).w;
                let n_col = vec3<f32>(-gx * 1.5 + 0.5, -gy * 1.5 + 0.5, obs.w);
                color = n_col * smoothstep(0.05, 0.5, obs.x);
            } else if obs.y > 0.1 {
                color = vec3<f32>(0.10, 0.88, 0.62) * obs.y;
            } else if obs.y < -0.1 {
                color = vec3<f32>(0.92, 0.35, 0.20) * (-obs.y);
            } else {
                color = vec3<f32>(0.04, 0.04, 0.06);
            }
            color = overlay_boundary_and_cursor_markers(in.uv, color, obs);
        }
        case 7u: {
            color = overlay_boundary_and_cursor_markers(in.uv, shade_guinness_pour(in.uv, dye, obs), obs);
        }
    }

    return vec4<f32>(color, 1.0);
}
