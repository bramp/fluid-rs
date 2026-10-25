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

// Samples wave height $h$ (`wave_in.x`) at integer texel `c`, enforcing homogeneous Neumann
// reflection ($\frac{\partial h}{\partial \mathbf{n}} = 0$, returning `h_center`) against solid
// cylindrical rocks and walls so radiating ripples physically bounce off obstacles!
fn sample_wave_h_reflective(c: vec2<i32>, dims: vec2<i32>, h_center: f32) -> f32 {
    let clamped = clamp(c, vec2<i32>(0), dims - vec2<i32>(1));
    let obs = textureLoad(obs_in, vec3<i32>(clamped, 0), 0);
    if is_obstacle_solid(obs) {
        return h_center;
    }
    return textureLoad(wave_in, vec3<i32>(clamped, 0), 0).x;
}

@compute @workgroup_size(8, 8, 1)
fn step_waves(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec2<i32>(params.sim_size);
    let coords = vec2<i32>(id.xy);
    if coords.x >= dims.x || coords.y >= dims.y || id.z >= 1u {
        return;
    }

    let c3 = vec3<i32>(coords, 0);
    let obs_here = textureLoad(obs_in, c3, 0);
    if is_obstacle_solid(obs_here) {
        textureStore(wave_out, c3, vec4<f32>(0.0));
        return;
    }

    let uv = texel_to_uv(coords, params.inv_sim_size);
    let vel = textureLoad(vel_in, c3, 0).xy;

    // 1. Semi-Lagrangian advection of $(h, v_h)$ along the river current (scaled by `0.35` so
    //    upstream ripples can propagate against moderate currents and form stationary Kelvin bow wakes):
    let prev_uv = clamp(uv - 0.35 * params.dt * vel * params.inv_sim_size, vec2<f32>(0.0), vec2<f32>(1.0));
    let wave_adv = trilerp(wave_in, vec3<f32>(prev_uv, 0.5), vec3<f32>(params.sim_size, 1.0));
    var h = wave_adv.x;
    var vh = wave_adv.y;

    // 2. 5-point discrete Laplacian $\nabla^2 h$ with reflective Neumann boundaries at solid rocks:
    let h_c = textureLoad(wave_in, c3, 0).x;
    let h_l = sample_wave_h_reflective(coords - vec2<i32>(1, 0), dims, h_c);
    let h_r = sample_wave_h_reflective(coords + vec2<i32>(1, 0), dims, h_c);
    let h_b = sample_wave_h_reflective(coords - vec2<i32>(0, 1), dims, h_c);
    let h_t = sample_wave_h_reflective(coords + vec2<i32>(0, 1), dims, h_c);
    let laplacian = (h_l + h_r + h_b + h_t) - 4.0 * h_c;

    // 3. Physical Wave Forcing Terms:
    // (a) Bow-wave pileup where current stagnates against the upstream face of a cylindrical rock
    //     ($\mathbf{u} \cdot \nabla(\text{obs.x}) > 0$) and wake trough behind the rock ($\mathbf{u} \cdot \nabla(\text{obs.x}) < 0$):
    let obs_r = textureLoad(obs_in, vec3<i32>(min(coords.x + 2, dims.x - 1), coords.y, 0), 0).x;
    let obs_l = textureLoad(obs_in, vec3<i32>(max(coords.x - 2, 0), coords.y, 0), 0).x;
    let obs_t = textureLoad(obs_in, vec3<i32>(coords.x, min(coords.y + 2, dims.y - 1), 0), 0).x;
    let obs_b = textureLoad(obs_in, vec3<i32>(coords.x, max(coords.y - 2, 0), 0), 0).x;
    let grad_obs = vec2<f32>(obs_r - obs_l, obs_t - obs_b);
    let impact = dot(vel, grad_obs);
    let bow_force = clamp(impact * 0.0018, -0.14, 0.20);

    // (b) Turbulent vortex-street dimples & radiating eddy ripples:
    //     Shedding von Kármán vortices (`curl_in.x`) depress the surface at vortex cores and excite waves.
    let curl = textureLoad(curl_in, c3, 0).x;
    let speed = length(vel);
    let vortex_force = -clamp((abs(curl) - 0.35) * 0.0045, 0.0, 0.09) * smoothstep(20.0, 90.0, speed);

    // (c) Interactive Mouse Splash Impulse:
    //     Clicking or dragging with the Pour & Stir tool (`splat_active != 0 && obstacle_brush_mode == 0`)
    //     pushes a localized depression/impulse into the water surface that radiates outward as concentric ripples!
    var splash_force = 0.0;
    if params.splat_active != 0u && params.obstacle_brush_mode == 0u {
        let diff = uv - params.splat_pos;
        let r = max(params.splat_radius * 0.65, 0.012);
        let r2 = dot(diff, diff) / (r * r);
        if r2 < 6.0 {
            // Mexican-hat (Ricker wavelet) splash impulse $(1 - r^2) e^{-r^2/2}$ conserves total water volume!
            let mouse_speed = clamp(length(params.splat_vel) * 0.004, 0.35, 1.8);
            splash_force = -0.32 * mouse_speed * (1.0 - r2) * exp(-0.5 * r2);
        }
    }

    // 4. Symplectic Euler time integration of $(v_h, h)$:
    //    Wave speed squared `c_sq = 18.0` (CFL-stable for `dt = 1/60`), plus gentle gravity restoring force `-3.5 * h`.
    let c_sq = 18.0;
    vh += params.dt * (c_sq * laplacian * 60.0 - 3.5 * h + bow_force + vortex_force + splash_force);

    // Non-reflecting sponge layer near the open left/right river boundaries so outgoing ripples don't bounce back:
    let edge_sponge = smoothstep(0.01, 0.08, uv.x) * (1.0 - smoothstep(0.92, 0.99, uv.x))
        * smoothstep(0.01, 0.05, uv.y) * (1.0 - smoothstep(0.95, 0.99, uv.y));
    vh *= 0.985 * mix(0.82, 1.0, edge_sponge);
    h = clamp((h + params.dt * vh) * mix(0.85, 0.996, edge_sponge), -0.032, 0.035);

    // Store $(h, v_h, \partial_x h, \partial_z h)$ so the 3D renderer can fetch height & slope in 1 sample!
    let dh_dx = (h_r - h_l) * 0.5 * params.sim_size.x;
    let dh_dz = (h_t - h_b) * 0.5 * params.sim_size.y;
    textureStore(wave_out, c3, vec4<f32>(h, vh, dh_dx, dh_dz));
}
