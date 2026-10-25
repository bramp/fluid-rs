// Semi-Lagrangian and MacCormack (BFECC) advection compute shader.
//
// Advection transports a quantity $\phi$ (such as velocity $\mathbf{u}$ itself or dye pigment)
// along the fluid velocity field according to the material derivative:
//
// $$\frac{\partial \phi}{\partial t} + (\mathbf{u} \cdot \nabla) \phi = 0$$
//
// 1. **Semi-Lagrangian Advection (Stam 1999 — 1st-Order Accurate)**:
//    Traces each grid cell center *backward* in time along the velocity vector:
//
//    $$\mathbf{x}_{\text{prev}} = \mathbf{x} - \Delta t \, \mathbf{u}(\mathbf{x})$$
//
//    and bilinearly interpolates $\hat{\phi}^{n+1}(\mathbf{x}) = \phi^n(\mathbf{x}_{\text{prev}})$.
//    Because bilinear interpolation is a convex combination of 4 neighbors, it is unconditionally
//    stable, but introduces first-order numerical diffusion (blurring sharp dye edges over time).
//
// 2. **MacCormack Advection (Selle et al. 2008 — 2nd-Order Accurate)**:
//    Uses the forward-advected field $\hat{\phi}^{n+1}$ and traces it *forward* in time back to
//    estimate the round-trip truncation error:
//
//    $$\hat{\phi}^n(\mathbf{x}) = \hat{\phi}^{n+1}(\mathbf{x} + \Delta t \, \mathbf{u}(\mathbf{x}))$$
//
//    Then subtracts half that error to cancel out first-order numerical blur:
//
//    $$\phi^{n+1}(\mathbf{x}) = \hat{\phi}^{n+1}(\mathbf{x}) + \frac{1}{2}\left(\phi^n(\mathbf{x}) - \hat{\phi}^n(\mathbf{x})\right)$$
//
//    Finally, $\phi^{n+1}(\mathbf{x})$ is clamped to the `[min, max]` of the 4 texels of $\phi^n$
//    surrounding $\mathbf{x}_{\text{prev}}$ so steep gradients never ring or overshoot!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var vel_in: texture_3d<f32>;
@group(0) @binding(2) var source_in: texture_3d<f32>;
@group(0) @binding(3) var field_out: texture_storage_3d<rgba32float, write>;
@group(0) @binding(4) var phi_hat_in: texture_3d<f32>;
@group(0) @binding(5) var obs_in: texture_3d<f32>;

// Clamps a MacCormack-corrected value `val` to the component-wise `[min, max]` of the texels
// of `tex` ($\phi^n$) surrounding the backward departure point `uvw`.
fn clamp_to_local_extrema(tex: texture_3d<f32>, uvw: vec3<f32>, size: vec3<f32>, val: vec4<f32>) -> vec4<f32> {
    let pos = clamp(uvw * size - 0.5, vec3<f32>(0.0), size - 1.0001);
    let base = vec3<i32>(floor(pos));

    let c000 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(0, 0, 0), size), 0);
    let c100 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(1, 0, 0), size), 0);
    let c010 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(0, 1, 0), size), 0);
    let c110 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(1, 1, 0), size), 0);

    var min_val = min(min(c000, c100), min(c010, c110));
    var max_val = max(max(c000, c100), max(c010, c110));

    if size.z > 1.5 {
        let c001 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(0, 0, 1), size), 0);
        let c101 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(1, 0, 1), size), 0);
        let c011 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(0, 1, 1), size), 0);
        let c111 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(1, 1, 1), size), 0);
        min_val = min(min_val, min(min(c001, c101), min(c011, c111)));
        max_val = max(max_val, max(max(c001, c101), max(c011, c111)));
    }
    return clamp(val, min_val, max_val);
}

// Pushes any UVW coordinate that touches or enters a solid obstacle (`obs.x > 0.05`) outward
// along the negative gradient $-\nabla(\text{obs.x})$ into the pure fluid region (`obs.x == 0`).
fn push_uvw_outside_obstacle(uvw: vec3<f32>) -> vec3<f32> {
    if params.enable_obstacles == 0u {
        return uvw;
    }
    let s_dims = sim_dims();
    let obs = trilerp(obs_in, uvw, s_dims);
    if obs.x <= 0.05 {
        return uvw;
    }
    let inv_s = inv_sim_dims();
    let dx = vec3<f32>(inv_s.x * 1.5, 0.0, 0.0);
    let dy = vec3<f32>(0.0, inv_s.y * 1.5, 0.0);
    let gz = select(
        0.0,
        trilerp(obs_in, uvw + vec3<f32>(0.0, 0.0, inv_s.z * 1.5), s_dims).x
            - trilerp(obs_in, uvw - vec3<f32>(0.0, 0.0, inv_s.z * 1.5), s_dims).x,
        is_3d_mode(),
    );
    let grad_obs = vec3<f32>(
        trilerp(obs_in, uvw + dx, s_dims).x - trilerp(obs_in, uvw - dx, s_dims).x,
        trilerp(obs_in, uvw + dy, s_dims).x - trilerp(obs_in, uvw - dy, s_dims).x,
        gz,
    );
    let n_len = length(grad_obs);
    if n_len > 1e-4 {
        let outward_n = -grad_obs / n_len;
        return clamp(uvw + outward_n * inv_s * 2.2, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return uvw;
}

fn obstacle_boundary_dye(tex: texture_3d<f32>, uvw: vec3<f32>, coords: vec3<i32>) -> vec4<f32> {
    let fluid_uvw = push_uvw_outside_obstacle(uvw);
    let d_dims = dye_dims();
    if any(fluid_uvw != uvw) {
        return trilerp(tex, fluid_uvw, d_dims);
    }
    let l = textureLoad(tex, clamp_coords_3d(coords - vec3<i32>(1, 0, 0), d_dims), 0);
    let r = textureLoad(tex, clamp_coords_3d(coords + vec3<i32>(1, 0, 0), d_dims), 0);
    let b = textureLoad(tex, clamp_coords_3d(coords - vec3<i32>(0, 1, 0), d_dims), 0);
    let t = textureLoad(tex, clamp_coords_3d(coords + vec3<i32>(0, 1, 0), d_dims), 0);
    return 0.25 * (l + r + b + t);
}

fn trace_dye_streamline(uvw: vec3<f32>, dt_signed: f32) -> vec3<f32> {
    let s_dims = sim_dims();
    let inv_s = inv_sim_dims();
    let d_dims = dye_dims();
    let dye_here = trilerp(source_in, uvw, d_dims);
    let phi = max(dye_here.a, dye_here.r);
    var foam_mobility = 1.0;
    var slip_vel = vec3<f32>(0.0);

    if params.bubble_slip_velocity > 0.0 {
        foam_mobility = 1.0 - smoothstep(0.38, 0.62, phi);
        let hindered = pow(max(1.0 - clamp(dye_here.a, 0.0, 1.0), 0.0), max(params.hindered_settling_exp, 1.0));
        slip_vel = vec3<f32>(0.0, -params.bubble_slip_velocity * (s_dims.y * 0.43) * hindered * foam_mobility, 0.0);
    }

    var v1 = trilerp(vel_in, uvw, s_dims).xyz * foam_mobility + slip_vel;
    if params.bubble_slip_velocity > 0.0 && phi > 0.38 {
        v1.y = min(v1.y, 0.0);
    }

    if params.enable_rk2 != 0u {
        let mid_uvw = uvw + 0.5 * dt_signed * v1 * inv_s;
        var v_mid = trilerp(vel_in, mid_uvw, s_dims).xyz * foam_mobility + slip_vel;
        if params.bubble_slip_velocity > 0.0 && phi > 0.38 {
            v_mid.y = min(v_mid.y, 0.0);
        }
        return uvw + dt_signed * v_mid * inv_s;
    }
    return uvw + dt_signed * v1 * inv_s;
}

// --- Velocity Self-Advection + Navier-Stokes Kinematic & Bingham Yield-Stress Viscosity ---

@compute @workgroup_size(8, 8, 1)
fn advect_velocity(@builtin(global_invocation_id) id: vec3<u32>) {
    let s_dims = sim_dims();
    let dims = vec3<u32>(s_dims);
    if id.x >= dims.x || id.y >= dims.y || id.z >= dims.z {
        return;
    }

    let coords = vec3<i32>(id);
    if is_obstacle_solid(textureLoad(obs_in, coords, 0)) {
        textureStore(field_out, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let inv_s = inv_sim_dims();
    let uvw = texel_to_uvw(coords, inv_s);
    let v1 = trilerp(vel_in, uvw, s_dims).xyz;
    var prev_uvw = uvw - params.dt * v1 * inv_s;
    if params.enable_rk2 != 0u {
        let mid_uvw = uvw - 0.5 * params.dt * v1 * inv_s;
        let v_mid = trilerp(vel_in, mid_uvw, s_dims).xyz;
        prev_uvw = uvw - params.dt * v_mid * inv_s;
    }
    let advected = trilerp(source_in, prev_uvw, s_dims).xyz;

    let c_l = clamp_coords_3d(coords - vec3<i32>(1, 0, 0), s_dims);
    let c_r = clamp_coords_3d(coords + vec3<i32>(1, 0, 0), s_dims);
    let c_b = clamp_coords_3d(coords - vec3<i32>(0, 1, 0), s_dims);
    let c_t = clamp_coords_3d(coords + vec3<i32>(0, 1, 0), s_dims);

    let v_l = select(textureLoad(source_in, c_l, 0).xyz, vec3<f32>(0.0), is_obstacle_solid(textureLoad(obs_in, c_l, 0)));
    let v_r = select(textureLoad(source_in, c_r, 0).xyz, vec3<f32>(0.0), is_obstacle_solid(textureLoad(obs_in, c_r, 0)));
    let v_b = select(textureLoad(source_in, c_b, 0).xyz, vec3<f32>(0.0), is_obstacle_solid(textureLoad(obs_in, c_b, 0)));
    let v_t = select(textureLoad(source_in, c_t, 0).xyz, vec3<f32>(0.0), is_obstacle_solid(textureLoad(obs_in, c_t, 0)));

    var v_avg = 0.25 * (v_l + v_r + v_b + v_t);
    if is_3d_mode() {
        let c_k0 = clamp_coords_3d(coords - vec3<i32>(0, 0, 1), s_dims);
        let c_k1 = clamp_coords_3d(coords + vec3<i32>(0, 0, 1), s_dims);
        let v_k0 = select(textureLoad(source_in, c_k0, 0).xyz, vec3<f32>(0.0), is_obstacle_solid(textureLoad(obs_in, c_k0, 0)));
        let v_k1 = select(textureLoad(source_in, c_k1, 0).xyz, vec3<f32>(0.0), is_obstacle_solid(textureLoad(obs_in, c_k1, 0)));
        v_avg = (v_l + v_r + v_b + v_t + v_k0 + v_k1) / 6.0;
    }

    let dye_sample = trilerp(phi_hat_in, uvw, dye_dims());
    let phi = max(dye_sample.a, dye_sample.r);

    let shear_rate = 0.5 * sqrt(dot(v_r - v_l, v_r - v_l) + dot(v_t - v_b, v_t - v_b));
    let packing_factor = smoothstep(0.55, 0.82, phi);
    let yield_visc = params.foam_yield_viscosity * packing_factor / (1.0 + 0.08 * shear_rate);
    let eff_visc = clamp(params.kinematic_viscosity + yield_visc, 0.0, 0.92);

    let viscous_vel = mix(advected, v_avg, eff_visc);
    let yield_damping = clamp(params.foam_yield_viscosity * packing_factor * 0.28, 0.0, 0.35);
    let damped = viscous_vel * (params.velocity_dissipation * (1.0 - yield_damping));

    textureStore(field_out, coords, vec4<f32>(damped, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn advect_dye_predictor(@builtin(global_invocation_id) id: vec3<u32>) {
    let d_dims = dye_dims();
    let dims = vec3<u32>(d_dims);
    if id.x >= dims.x || id.y >= dims.y || id.z >= dims.z {
        return;
    }

    let coords = vec3<i32>(id);
    let uvw = texel_to_uvw(coords, inv_dye_dims());
    let s_dims = sim_dims();
    if is_obstacle_solid(trilerp(obs_in, uvw, s_dims)) {
        let val = select(
            obstacle_boundary_dye(source_in, uvw, coords),
            vec4<f32>(0.0),
            params.bubble_slip_velocity > 0.0,
        );
        textureStore(field_out, coords, val);
        return;
    }

    let raw_prev_uvw = trace_dye_streamline(uvw, -params.dt);
    if params.bubble_slip_velocity > 0.0 {
        let obs_origin = trilerp(obs_in, raw_prev_uvw, s_dims).x;
        let wall_mask = 1.0 - smoothstep(0.25, 0.55, obs_origin);
        let current_here = textureLoad(source_in, coords, 0);
        var advected = trilerp(source_in, raw_prev_uvw, d_dims);
        advected.a *= wall_mask;
        advected.r = max(advected.r, current_here.r * 0.998);
        advected.a = max(advected.a, current_here.r * 0.85);
        textureStore(field_out, coords, advected);
        return;
    }

    let prev_uvw = push_uvw_outside_obstacle(raw_prev_uvw);
    let advected = trilerp(source_in, prev_uvw, d_dims);
    textureStore(field_out, coords, advected);
}

@compute @workgroup_size(8, 8, 1)
fn advect_dye(@builtin(global_invocation_id) id: vec3<u32>) {
    let d_dims = dye_dims();
    let dims = vec3<u32>(d_dims);
    if id.x >= dims.x || id.y >= dims.y || id.z >= dims.z {
        return;
    }

    let coords = vec3<i32>(id);
    let inv_d = inv_dye_dims();
    let uvw = texel_to_uvw(coords, inv_d);
    let s_dims = sim_dims();
    if is_obstacle_solid(trilerp(obs_in, uvw, s_dims)) {
        let val = select(
            obstacle_boundary_dye(source_in, uvw, coords),
            vec4<f32>(0.0),
            params.bubble_slip_velocity > 0.0,
        );
        textureStore(field_out, coords, val);
        return;
    }

    let raw_prev_uvw = trace_dye_streamline(uvw, -params.dt);
    let prev_uvw = select(
        push_uvw_outside_obstacle(raw_prev_uvw),
        raw_prev_uvw,
        params.bubble_slip_velocity > 0.0,
    );
    var advected = trilerp(source_in, prev_uvw, d_dims);
    if params.bubble_slip_velocity > 0.0 {
        let obs_origin = trilerp(obs_in, raw_prev_uvw, s_dims).x;
        advected.a *= 1.0 - smoothstep(0.25, 0.55, obs_origin);
    }

    let dx = vec3<f32>(inv_d.x, 0.0, 0.0);
    let dy = vec3<f32>(0.0, inv_d.y, 0.0);
    let neighbor_avg = 0.25 * (
        trilerp(source_in, prev_uvw - dx, d_dims) +
        trilerp(source_in, prev_uvw + dx, d_dims) +
        trilerp(source_in, prev_uvw - dy, d_dims) +
        trilerp(source_in, prev_uvw + dy, d_dims)
    );
    let kappa = clamp(params.dye_diffusion, 0.0, 0.5);
    var diffused = mix(advected, neighbor_avg, kappa) * params.dye_dissipation;
    if params.bubble_slip_velocity > 0.0 {
        let current_here = textureLoad(source_in, coords, 0);
        diffused.r = max(diffused.r, current_here.r * 0.998);
        diffused.a = max(diffused.a, current_here.r * 0.85);
    }

    textureStore(field_out, coords, diffused);
}

@compute @workgroup_size(8, 8, 1)
fn maccormack_dye(@builtin(global_invocation_id) id: vec3<u32>) {
    let d_dims = dye_dims();
    let dims = vec3<u32>(d_dims);
    if id.x >= dims.x || id.y >= dims.y || id.z >= dims.z {
        return;
    }

    let coords = vec3<i32>(id);
    let uvw = texel_to_uvw(coords, inv_dye_dims());
    let s_dims = sim_dims();
    if is_obstacle_solid(trilerp(obs_in, uvw, s_dims)) {
        let val = select(
            obstacle_boundary_dye(phi_hat_in, uvw, coords),
            vec4<f32>(0.0),
            params.bubble_slip_velocity > 0.0,
        );
        textureStore(field_out, coords, val);
        return;
    }

    let raw_prev_uvw = trace_dye_streamline(uvw, -params.dt);
    let raw_next_uvw = trace_dye_streamline(uvw, params.dt);
    let prev_uvw = select(
        push_uvw_outside_obstacle(raw_prev_uvw),
        raw_prev_uvw,
        params.bubble_slip_velocity > 0.0,
    );
    let next_uvw = select(
        push_uvw_outside_obstacle(raw_next_uvw),
        raw_next_uvw,
        params.bubble_slip_velocity > 0.0,
    );

    let phi_n = textureLoad(source_in, coords, 0);
    let phi_hat_n1 = textureLoad(phi_hat_in, coords, 0);
    let phi_hat_n = trilerp(phi_hat_in, next_uvw, d_dims);

    let corrected = phi_hat_n1 + 0.45 * (phi_n - phi_hat_n);
    var clamped = clamp_to_local_extrema(source_in, prev_uvw, d_dims, corrected);
    if params.bubble_slip_velocity > 0.0 {
        let obs_origin = trilerp(obs_in, raw_prev_uvw, s_dims).x;
        clamped.a *= 1.0 - smoothstep(0.25, 0.55, obs_origin);
    }

    let l = textureLoad(phi_hat_in, clamp_coords_3d(coords - vec3<i32>(1, 0, 0), d_dims), 0);
    let r = textureLoad(phi_hat_in, clamp_coords_3d(coords + vec3<i32>(1, 0, 0), d_dims), 0);
    let b = textureLoad(phi_hat_in, clamp_coords_3d(coords - vec3<i32>(0, 1, 0), d_dims), 0);
    let t = textureLoad(phi_hat_in, clamp_coords_3d(coords + vec3<i32>(0, 1, 0), d_dims), 0);
    let neighbor_avg = 0.25 * (l + r + b + t);

    let kappa = clamp(params.dye_diffusion, 0.0, 0.5);
    var diffused = mix(clamped, neighbor_avg, kappa) * params.dye_dissipation;
    if params.bubble_slip_velocity > 0.0 {
        diffused.r = max(diffused.r, phi_n.r * 0.998);
        diffused.a = max(diffused.a, phi_n.r * 0.85);
    }

    textureStore(field_out, coords, diffused);
}

// --- Universal Conservative Finite-Volume Drift-Flux & Capillary Drainage Pass (2D & 3D) ---
@compute @workgroup_size(8, 8, 1)
fn drift_flux_dye(@builtin(global_invocation_id) id: vec3<u32>) {
    let d_dims = dye_dims();
    let dims = vec3<i32>(d_dims);
    let coords = vec3<i32>(id);
    if coords.x >= dims.x || coords.y >= dims.y || coords.z >= dims.z {
        return;
    }

    let inv_d = inv_dye_dims();
    let s_dims = sim_dims();
    let uvw = texel_to_uvw(coords, inv_d);
    if is_obstacle_solid(trilerp(obs_in, uvw, s_dims)) {
        textureStore(field_out, coords, vec4<f32>(0.0));
        return;
    }

    var center_dye = textureLoad(source_in, coords, 0);
    let phi_c = clamp(center_dye.a, 0.0, 1.0);
    let n_exp = max(params.hindered_settling_exp, 1.0);
    let ratio_y = max(i32(round(d_dims.y / s_dims.y)), 1);

    let cfl = clamp(params.dt * params.bubble_slip_velocity * d_dims.y * 0.5, 0.0, 0.35);

    var flux_out_top = 0.0;
    if coords.y > 0 {
        let c_up = coords - vec3<i32>(0, 1, 0);
        let c_up_ceil = clamp_coords_3d(coords - vec3<i32>(0, ratio_y + 1, 0), d_dims);
        let uvw_up_ceil = texel_to_uvw(c_up_ceil, inv_d);
        let obs_ceil = trilerp(obs_in, uvw_up_ceil, s_dims).x;
        let ceil_open = 1.0 - smoothstep(0.15, 0.48, obs_ceil);

        let up_tex = textureLoad(source_in, c_up, 0);
        let phi_up = clamp(max(up_tex.a, up_tex.r), 0.0, 1.0);
        flux_out_top = cfl * phi_c * pow(max(1.0 - phi_up, 0.0), n_exp) * ceil_open;
    }

    var flux_in_bot = 0.0;
    if coords.y < dims.y - 1 {
        let c_dn = coords + vec3<i32>(0, 1, 0);
        let uvw_dn = texel_to_uvw(c_dn, inv_d);
        let obs_dn = trilerp(obs_in, uvw_dn, s_dims).x;
        let floor_open = 1.0 - smoothstep(0.15, 0.48, obs_dn);

        let phi_dn = clamp(textureLoad(source_in, c_dn, 0).a, 0.0, 1.0);
        flux_in_bot = cfl * phi_dn * pow(max(1.0 - max(phi_c, center_dye.r), 0.0), n_exp) * floor_open;
    }

    let c_up2 = clamp_coords_3d(coords - vec3<i32>(0, ratio_y, 0), d_dims);
    let c_up4 = clamp_coords_3d(coords - vec3<i32>(0, ratio_y * 2, 0), d_dims);
    let c_dn8 = clamp_coords_3d(coords + vec3<i32>(0, ratio_y * 4, 0), d_dims);
    let obs_above = trilerp(obs_in, texel_to_uvw(c_up4, inv_d), s_dims).x;
    let foam_above = max(textureLoad(source_in, c_up2, 0).r, smoothstep(0.18, 0.48, obs_above));
    let plume_below = textureLoad(source_in, c_dn8, 0).a;

    var horiz_flux_net = 0.0;
    var foam_horiz_avg = center_dye.r;
    if coords.x > 0 && coords.x < dims.x - 1 {
        let c_l = clamp_coords_3d(coords - vec3<i32>(ratio_y, 0, 0), d_dims);
        let c_r = clamp_coords_3d(coords + vec3<i32>(ratio_y, 0, 0), d_dims);
        let d_l = textureLoad(source_in, c_l, 0);
        let d_r = textureLoad(source_in, c_r, 0);
        let obs_l = trilerp(obs_in, texel_to_uvw(c_l, inv_d), s_dims).x;
        let obs_r = trilerp(obs_in, texel_to_uvw(c_r, inv_d), s_dims).x;

        let r_l = select(d_l.r, center_dye.r, obs_l > 0.35);
        let r_r = select(d_r.r, center_dye.r, obs_r > 0.35);
        foam_horiz_avg = 0.5 * (r_l + r_r);

        let mob = smoothstep(0.42, 0.72, max(center_dye.r, phi_c));
        let phi_l = select(d_l.a, phi_c, obs_l > 0.35);
        let phi_r = select(d_r.a, phi_c, obs_r > 0.35);
        horiz_flux_net = 0.22 * mob * (0.5 * (phi_l + phi_r) - phi_c);
    }

    var phi_new = clamp(phi_c + (flux_in_bot - flux_out_top) + horiz_flux_net, 0.0, 1.0);

    var foam_dryness = center_dye.r;
    if foam_above > 0.50 && (phi_new > 0.04 || plume_below > 0.04) {
        let shock_rate = cfl * 0.16 * smoothstep(0.48, 0.78, foam_above) * max(phi_new, plume_below);
        foam_dryness = clamp(foam_dryness + shock_rate, 0.0, 1.0);
        phi_new = max(phi_new - shock_rate * 0.5, foam_dryness * 0.85);
    }
    foam_dryness = max(foam_dryness, smoothstep(0.58, 0.82, phi_new));
    foam_dryness = mix(foam_dryness, max(foam_dryness, foam_horiz_avg), 0.25);

    textureStore(field_out, coords, vec4<f32>(foam_dryness, center_dye.g, center_dye.b, phi_new));
}
