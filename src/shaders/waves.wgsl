// 2D Shallow-Water Free-Surface Wave PDE (`waves.wgsl`).
//
// Evolves a physical free-surface wave heightfield $h(x, z, t)$ coupled to the underlying
// Eulerian Navier-Stokes velocity $\mathbf{u}$, pressure $p$, vorticity $\boldsymbol{\omega}$,
// and solid cylindrical obstacles (`obs_in`).
//
// ### Governing Equations (Advected 2D Shallow-Water Wave PDE)
// In a moving fluid with horizontal velocity $\mathbf{u} = (u_x, u_z)$, surface gravity-capillary
// waves are both **advected** by the current ($\frac{D}{Dt} = \frac{\partial}{\partial t} + \mathbf{u} \cdot \nabla$)
// and **propagate** isotropically at wave speed $c = \sqrt{g H}$:
//
// $$\frac{D v_h}{D t} = c^2 \nabla^2 h - \gamma v_h - \kappa h + S_{\text{bow}}(\mathbf{u}, \text{obs}) + S_{\text{vortex}}(\boldsymbol{\omega}) + S_{\text{splash}}$$
// $$\frac{D h}{D t} = v_h$$
//
// ### Channel Layout of `waves` (`Rgba32Float`, `sim_width × sim_height × 1`):
// - `.x`: Free-surface vertical displacement $h \in [-0.04, 0.04]$ around `RIVER_SURFACE_Y`.
// - `.y`: Vertical surface velocity $v_h = \frac{D h}{D t}$.
// - `.z`: Central-difference surface slope $\frac{\partial h}{\partial x}$ (for $O(1)$ normal & caustic lookup).
// - `.w`: Central-difference surface slope $\frac{\partial h}{\partial z}$.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var wave_in: texture_3d<f32>;
@group(0) @binding(2) var vel_in: texture_3d<f32>;
@group(0) @binding(3) var wave_out: texture_storage_3d<rgba32float, write>;
@group(0) @binding(4) var curl_in: texture_3d<f32>;
@group(0) @binding(5) var obs_in: texture_3d<f32>;

// Samples the wave state `(h, vh)` at normalized `uv` in `[0, 1]^2`, reflecting across solid obstacles.
fn sample_wave_uv(uv: vec2<f32>, center_wave: vec2<f32>) -> vec2<f32> {
    let clamped_uv = clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998));
    let obs = trilerp(obs_in, vec3<f32>(clamped_uv, 0.5), sim_dims());
    if is_obstacle_solid(obs) {
        return center_wave;
    }
    return trilerp(wave_in, vec3<f32>(clamped_uv, 0.5), vec3<f32>(params.sim_size, 1.0)).xy;
}

@compute @workgroup_size(8, 8, 1)
fn step_waves(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec2<i32>(params.sim_size);
    let coords = vec2<i32>(id.xy);
    if coords.x >= dims.x || coords.y >= dims.y || id.z >= 1u {
        return;
    }

    let z_mid = clamp(i32(params.sim_depth * 0.5), 0, max(i32(params.sim_depth) - 1, 0));
    let c_sim = vec3<i32>(coords, z_mid);
    let c_wave = vec3<i32>(coords, 0);
    let obs_here = textureLoad(obs_in, c_sim, 0);
    if is_obstacle_solid(obs_here) {
        textureStore(wave_out, c_wave, vec4<f32>(0.0));
        return;
    }

    let uv = texel_to_uv(coords, params.inv_sim_size);
    let vel = textureLoad(vel_in, c_sim, 0).xy;

    // 1. Evaluate wave state and its 4 neighbors in the SAME gently-advected frame around `prev_uv`
    //    using a 2-texel stencil radius (`dx, dy = 2.0 * inv_sim_size`).
    //    Evaluating both `(h, vh)` and `laplacian` in the same frame with a 2-texel span + viscous
    //    smoothing eliminates all 1-pixel Nyquist checkerboard oscillations!
    let prev_uv = clamp(uv - 0.25 * params.dt * vel * params.inv_sim_size, vec2<f32>(0.002), vec2<f32>(0.998));
    let w_c = trilerp(wave_in, vec3<f32>(prev_uv, 0.5), vec3<f32>(params.sim_size, 1.0)).xy;

    let dx = vec2<f32>(params.inv_sim_size.x * 2.0, 0.0);
    let dy = vec2<f32>(0.0, params.inv_sim_size.y * 2.0);
    let w_l = sample_wave_uv(prev_uv - dx, w_c);
    let w_r = sample_wave_uv(prev_uv + dx, w_c);
    let w_b = sample_wave_uv(prev_uv - dy, w_c);
    let w_t = sample_wave_uv(prev_uv + dy, w_c);

    let w_avg = 0.25 * (w_l + w_r + w_b + w_t);
    let laplacian_h = (w_l.x + w_r.x + w_b.x + w_t.x) - 4.0 * w_c.x;

    // Viscous surface-tension smoothing (`mix` toward 4-neighbor average) damps high-frequency pixel noise:
    var h = mix(w_c.x, w_avg.x, 0.22);
    var vh = mix(w_c.y, w_avg.y, 0.18);

    // 2. Smooth Physical Wave Forcing Terms:
    // (a) Bow-wave pileup ahead of cylindrical rocks and wake trough behind them:
    //     Use a wide 6-texel halo (`step_o = 6.0 * inv_sim_size`) around obstacles so the approaching
    //     high-speed current (`vel`) strongly overlaps `grad_obs` outside the no-slip boundary layer!
    let step_o = params.inv_sim_size * 6.0;
    let obs_r = trilerp(obs_in, vec3<f32>(uv.x + step_o.x, uv.y, 0.5), sim_dims()).x;
    let obs_l = trilerp(obs_in, vec3<f32>(uv.x - step_o.x, uv.y, 0.5), sim_dims()).x;
    let obs_t = trilerp(obs_in, vec3<f32>(uv.x, uv.y + step_o.y, 0.5), sim_dims()).x;
    let obs_b = trilerp(obs_in, vec3<f32>(uv.x, uv.y - step_o.y, 0.5), sim_dims()).x;
    let grad_obs = vec2<f32>(obs_r - obs_l, obs_t - obs_b);
    let bow_force = clamp(dot(vel, grad_obs) * 0.0022, -0.12, 0.16);

    // (b) Smooth vortex-wake ripple forcing from shedding von Kármán eddies:
    let curl_c = textureLoad(curl_in, c_sim, 0).x;
    let curl_r = textureLoad(curl_in, vec3<i32>(min(coords.x + 2, dims.x - 1), coords.y, z_mid), 0).x;
    let curl_l = textureLoad(curl_in, vec3<i32>(max(coords.x - 2, 0), coords.y, z_mid), 0).x;
    let curl_smooth = 0.5 * curl_c + 0.25 * (curl_r + curl_l);
    let wake_force = clamp(curl_smooth * 0.0055, -0.09, 0.09) * smoothstep(20.0, 80.0, length(vel));

    // (c) Interactive Mouse Splash Impulse:
    var splash_force = 0.0;
    if params.splat_active != 0u && params.obstacle_brush_mode == 0u {
        let diff = uv - params.splat_pos;
        let r = max(params.splat_radius * 0.85, 0.025);
        let r2 = dot(diff, diff) / (r * r);
        if r2 < 6.0 {
            let mouse_speed = clamp(length(params.splat_vel) * 0.004, 0.50, 2.0);
            splash_force = -0.35 * mouse_speed * (1.0 - r2) * exp(-0.5 * r2);
        }
    }

    // 3. Strictly CFL-stable Symplectic Euler time integration:
    let dt_clamped = min(params.dt, 0.02);
    vh += dt_clamped * (110.0 * laplacian_h - 3.0 * h + bow_force + wake_force + splash_force);

    // Non-reflecting sponge layer near the open left/right/top/bottom boundaries:
    let edge_sponge = smoothstep(0.02, 0.10, uv.x) * (1.0 - smoothstep(0.90, 0.98, uv.x))
        * smoothstep(0.02, 0.08, uv.y) * (1.0 - smoothstep(0.92, 0.98, uv.y));
    vh *= 0.985 * mix(0.80, 1.0, edge_sponge);
    h = clamp((h + dt_clamped * vh) * mix(0.85, 0.995, edge_sponge), -0.028, 0.032);

    // Pre-filtered surface slope `(dh_dx, dh_dz)` scaled so wave crests catch crisp sky/sun reflections:
    let dh_dx = clamp((w_r.x - w_l.x) * 32.0, -0.38, 0.38);
    let dh_dz = clamp((w_t.x - w_b.x) * 32.0, -0.38, 0.38);
    textureStore(wave_out, c_wave, vec4<f32>(h, vh, dh_dx, dh_dz));
}
