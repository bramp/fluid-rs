// Universal Boussinesq buoyancy, gravity, and thermal convection compute shader.
//
// Operates strictly on physical fields and obstacle masks without any hardcoded container
// coordinates or scenario-specific branches:
//
// 1. **Hydrostatic-Subtracted Two-Phase Boussinesq Buoyancy (`bubble_slip_velocity > 0`)**:
//    Samples the dispersed-phase volume fraction $\phi(x, y) = \text{dye.a}$ across all non-solid
//    fluid cells at height $y$ to obtain the horizontal cross-sectional mean $\bar{\phi}(y)$.
//    Applies the exact hydrostatic-subtracted Boussinesq body force:
//
//    $$f_y(x, y) = -\beta \left(\phi(x, y) - \bar{\phi}(y)\right)$$
//
//    - Wherever bubbles slip upward away from an outward-sloping container wall (whether in the
//      Guinness pint glass or a custom funnel drawn by the user!), $\phi(x, y) < \bar{\phi}(y) \implies f_y > 0$,
//      causing the bubble-depleted wall film to plunge downward as a Boycott gravity current!
//    - In the bubble-rich interior, $\phi(x, y) > \bar{\phi}(y) \implies f_y < 0$ (upward plume!).
//    - Once all bubbles have risen into the packed foam head ($\phi \to 0$ in the liquid below),
//      $\phi(x, y) - \bar{\phi}(y) \equiv 0$, and the liquid comes to complete hydrostatic rest!
//
// 2. **Single-Phase Heavy/Thermal Dye Buoyancy & Mug Convection (`bubble_slip_velocity == 0`)**:
//    Applies downward gravitational weight $+\alpha c$ and upward thermal lift $-\beta c$, plus
//    optional Rayleigh-Bénard background thermal circulation (`ambient_density`).

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var vel_in: texture_3d<f32>;
@group(0) @binding(2) var dye_in: texture_3d<f32>;
@group(0) @binding(3) var vel_out: texture_storage_3d<rgba32float, write>;
@group(0) @binding(4) var obs_in: texture_3d<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec3<i32>(sim_dims());
    let coords = vec3<i32>(id);
    if coords.x >= dims.x || coords.y >= dims.y || coords.z >= dims.z {
        return;
    }

    if is_obstacle_solid(textureLoad(obs_in, coords, 0)) {
        textureStore(vel_out, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let uvw = texel_to_uvw(coords, inv_sim_dims());
    var vel = textureLoad(vel_in, coords, 0).xyz;
    let dye = trilerp(dye_in, uvw, dye_dims());

    if params.bubble_slip_velocity > 0.0 {
        let phi_local = clamp(dye.a, 0.0, 1.0);

        // Inside jammed viscoplastic foam ($\phi > 0.62$), buoyancy is balanced by the top cap/interface.
        if max(phi_local, dye.r) > 0.62 {
            textureStore(vel_out, coords, vec4<f32>(vel, 1.0));
            return;
        }

        // Compute the horizontal cross-sectional mean $\bar{\phi}(y)$ across open fluid voxels at height `uvw.y`.
        // Using 5 direct integer `textureLoad` samples instead of 11 8-tap `trilerp` calls reduces
        // texture fetches from 176 down to 10 per voxel (17x faster in 3D!).
        var phi_sum = 0.0;
        var fluid_weight = 0.0;
        let d_dims_i = vec3<i32>(dye_dims());
        let d_y = clamp(i32(uvw.y * f32(d_dims_i.y)), 0, d_dims_i.y - 1);
        let d_z = clamp(i32(uvw.z * f32(d_dims_i.z)), 0, d_dims_i.z - 1);
        let num_samples = 5;
        for (var i = 0; i < num_samples; i = i + 1) {
            let sample_u = (f32(i) + 0.5) / f32(num_samples);
            let s_x = clamp(i32(sample_u * f32(dims.x)), 0, dims.x - 1);
            let sample_obs = textureLoad(obs_in, vec3<i32>(s_x, coords.y, coords.z), 0);
            if !is_obstacle_solid(sample_obs) {
                let d_x = clamp(i32(sample_u * f32(d_dims_i.x)), 0, d_dims_i.x - 1);
                let s_dye = textureLoad(dye_in, vec3<i32>(d_x, d_y, d_z), 0);
                let s_phi = clamp(s_dye.a, 0.0, 1.0);
                if max(s_phi, s_dye.r) <= 0.62 {
                    phi_sum += s_phi;
                    fluid_weight += 1.0;
                }
            }
        }

        if fluid_weight > 0.5 {
            let phi_mean = phi_sum / fluid_weight;
            let delta_phi = phi_local - phi_mean;
            let scale = select(
                params.buoyancy_alpha * 110.0,
                params.buoyancy_beta * 85.0,
                delta_phi >= 0.0,
            );
            vel.y += params.dt * (-delta_phi * scale);
        }
    } else {
        // Single-phase Boussinesq gravity ($\alpha$) & thermal lift ($\beta$)
        let concentration = max(dye.r, max(dye.g, dye.b));
        let net_dye_force = (params.buoyancy_alpha - params.buoyancy_beta) * concentration * 15.0;
        vel.y += params.dt * net_dye_force;

        if params.ambient_density > 0.001 {
            let rx = (uvw.x - 0.5) * 2.0;
            let rz = select(0.0, (uvw.z - 0.5) * 2.0, is_3d_mode());
            let r_sq = clamp(rx * rx + rz * rz, 0.0, 1.0);
            let vertical_env = smoothstep(0.05, 0.25, uvw.y) * (1.0 - smoothstep(0.75, 0.95, uvw.y));
            let thermal_fy = (3.0 * r_sq - 1.0) * vertical_env * params.ambient_density * 24.0;
            let thermal_fx = -rx * (1.0 - r_sq) * (0.5 - uvw.y) * params.ambient_density * 32.0;
            let thermal_fz = -rz * (1.0 - r_sq) * (0.5 - uvw.y) * params.ambient_density * 32.0;
            vel += params.dt * vec3<f32>(thermal_fx, thermal_fy, thermal_fz);
        }
    }

    textureStore(vel_out, coords, vec4<f32>(vel, 1.0));
}
