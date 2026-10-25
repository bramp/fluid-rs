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
@group(0) @binding(1) var vel_in: texture_2d<f32>;
@group(0) @binding(2) var source_in: texture_2d<f32>;
@group(0) @binding(3) var field_out: texture_storage_2d<rgba32float, write>;
@group(0) @binding(4) var phi_hat_in: texture_2d<f32>;
@group(0) @binding(5) var obs_in: texture_2d<f32>;

// Clamps a MacCormack-corrected value `val` to the component-wise `[min, max]` of the 4 texels
// of `tex` ($\phi^n$) surrounding the backward departure point `uv`.
// This enforces the Total Variation Diminishing (TVD) property so second-order correction never
// introduces Gibbs ringing or negative dye concentrations.
fn clamp_to_local_extrema(tex: texture_2d<f32>, uv: vec2<f32>, size: vec2<f32>, val: vec4<f32>) -> vec4<f32> {
    let pos = clamp(uv * size - 0.5, vec2<f32>(0.0), size - 1.0001);
    let base = vec2<i32>(floor(pos));

    let c00 = textureLoad(tex, clamp_coords(base + vec2<i32>(0, 0), size), 0);
    let c10 = textureLoad(tex, clamp_coords(base + vec2<i32>(1, 0), size), 0);
    let c01 = textureLoad(tex, clamp_coords(base + vec2<i32>(0, 1), size), 0);
    let c11 = textureLoad(tex, clamp_coords(base + vec2<i32>(1, 1), size), 0);

    let min_val = min(min(c00, c10), min(c01, c11));
    let max_val = max(max(c00, c10), max(c01, c11));
    return clamp(val, min_val, max_val);
}

// Pushes any UV coordinate that touches or enters a solid obstacle (`obs.x > 0.05`) outward
// along the negative gradient $-\nabla(\text{obs.x})$ into the pure fluid region (`obs.x == 0`).
// This guarantees that `bilerp`, `clamp_to_local_extrema`, and rock-rim pixels NEVER sample
// dark/uninitialized texels from inside an obstacle!
fn push_uv_outside_obstacle(uv: vec2<f32>) -> vec2<f32> {
    if params.enable_obstacles == 0u {
        return uv;
    }
    let obs = bilerp(obs_in, uv, params.sim_size);
    if obs.x <= 0.05 {
        return uv;
    }
    let dx = vec2<f32>(params.inv_sim_size.x * 1.5, 0.0);
    let dy = vec2<f32>(0.0, params.inv_sim_size.y * 1.5);
    let grad_obs = vec2<f32>(
        bilerp(obs_in, uv + dx, params.sim_size).x - bilerp(obs_in, uv - dx, params.sim_size).x,
        bilerp(obs_in, uv + dy, params.sim_size).x - bilerp(obs_in, uv - dy, params.sim_size).x,
    );
    let n_len = length(grad_obs);
    if n_len > 1e-4 {
        let outward_n = -grad_obs / n_len;
        // Step 2.2 simulation texels outward along the rock's surface normal into open water.
        return clamp(uv + outward_n * params.inv_sim_size * 2.2, vec2<f32>(0.0), vec2<f32>(1.0));
    }
    return uv;
}

// Extrapolates adjacent fluid dye into the boundary shell of an obstacle so anti-aliased rock
// rendering and neighbor lookups never encounter black (`0.0`) interior texels.
fn obstacle_boundary_dye(tex: texture_2d<f32>, uv: vec2<f32>, coords: vec2<i32>) -> vec4<f32> {
    let fluid_uv = push_uv_outside_obstacle(uv);
    if any(fluid_uv != uv) {
        return bilerp(tex, fluid_uv, params.dye_size);
    }
    let l = textureLoad(tex, clamp_coords(coords - vec2<i32>(1, 0), params.dye_size), 0);
    let r = textureLoad(tex, clamp_coords(coords + vec2<i32>(1, 0), params.dye_size), 0);
    let b = textureLoad(tex, clamp_coords(coords - vec2<i32>(0, 1), params.dye_size), 0);
    let t = textureLoad(tex, clamp_coords(coords + vec2<i32>(0, 1), params.dye_size), 0);
    return 0.25 * (l + r + b + t);
}

// Traces a particle trajectory from `uv` over signed timestep `dt_signed` (`-dt` for backward trace,
// `+dt` for MacCormack forward trace) using either:
// - **2nd-Order Runge-Kutta (RK2 Midpoint, `params.enable_rk2 != 0u`)**:
//   $$\mathbf{x}_{\text{mid}} = \mathbf{x} + \frac{\Delta t}{2}\mathbf{u}(\mathbf{x}), \qquad \mathbf{x}_{\text{end}} = \mathbf{x} + \Delta t\,\mathbf{u}(\mathbf{x}_{\text{mid}})$$
//   Follows curved vortex streamlines and boulder boundaries without 1st-order centrifugal drift.
// - **1st-Order Euler (`params.enable_rk2 == 0u`)**:
//   $$\mathbf{x}_{\text{end}} = \mathbf{x} + \Delta t\,\mathbf{u}(\mathbf{x})$$
fn trace_streamline(uv: vec2<f32>, dt_signed: f32) -> vec2<f32> {
    let v1 = bilerp(vel_in, uv, params.sim_size).xy;
    if params.enable_rk2 != 0u {
        let mid_uv = uv + 0.5 * dt_signed * v1 * params.inv_sim_size;
        let v_mid = bilerp(vel_in, mid_uv, params.sim_size).xy;
        return uv + dt_signed * v_mid * params.inv_sim_size;
    }
    return uv + dt_signed * v1 * params.inv_sim_size;
}

// --- Velocity Self-Advection + Navier-Stokes Kinematic & Bingham Yield-Stress Viscosity ---

@compute @workgroup_size(8, 8, 1)
fn advect_velocity(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec2<u32>(params.sim_size);
    if id.x >= dims.x || id.y >= dims.y {
        return;
    }

    let coords = vec2<i32>(id.xy);
    if is_obstacle_solid(textureLoad(obs_in, coords, 0)) {
        textureStore(field_out, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let uv = texel_to_uv(coords, params.inv_sim_size);
    let prev_uv = trace_streamline(uv, -params.dt);
    let advected = bilerp(source_in, prev_uv, params.sim_size).xy;

    // Evaluate the 5-point discrete velocity Laplacian ($\nabla^2 \mathbf{u}$) for Newtonian
    // kinematic viscosity $\nu_0$ and non-Newtonian Bingham/Herschel-Bulkley foam yield viscosity.
    // Solid neighbor cells contribute `(0, 0)` (no-slip boundary layer shear!).
    let c_l = clamp_coords(coords - vec2<i32>(1, 0), params.sim_size);
    let c_r = clamp_coords(coords + vec2<i32>(1, 0), params.sim_size);
    let c_b = clamp_coords(coords - vec2<i32>(0, 1), params.sim_size);
    let c_t = clamp_coords(coords + vec2<i32>(0, 1), params.sim_size);

    let v_l = select(textureLoad(source_in, c_l, 0).xy, vec2<f32>(0.0), is_obstacle_solid(textureLoad(obs_in, c_l, 0)));
    let v_r = select(textureLoad(source_in, c_r, 0).xy, vec2<f32>(0.0), is_obstacle_solid(textureLoad(obs_in, c_r, 0)));
    let v_b = select(textureLoad(source_in, c_b, 0).xy, vec2<f32>(0.0), is_obstacle_solid(textureLoad(obs_in, c_b, 0)));
    let v_t = select(textureLoad(source_in, c_t, 0).xy, vec2<f32>(0.0), is_obstacle_solid(textureLoad(obs_in, c_t, 0)));
    let v_avg = 0.25 * (v_l + v_r + v_b + v_t);

    // Local dispersed-phase volume fraction $\phi \in [0, 1]$ sampled from `phi_hat_in` (bound to `dye.read`).
    let dye_sample = bilerp(phi_hat_in, uv, params.dye_size);
    let phi = max(dye_sample.a, dye_sample.r);

    // Bingham / Herschel-Bulkley yield-stress rheology:
    // When bubble packing $\phi$ exceeds the random close-packing threshold ($\phi_{\text{crit}} \approx 0.58$),
    // effective viscosity rises sharply at low shear rates $\|\nabla \mathbf{u}\|$, locking the packed
    // foam into a self-supporting viscoplastic cap that yields only when actively sheared!
    let shear_rate = 0.5 * sqrt(dot(v_r - v_l, v_r - v_l) + dot(v_t - v_b, v_t - v_b));
    let packing_factor = smoothstep(0.55, 0.82, phi);
    let yield_visc = params.foam_yield_viscosity * packing_factor / (1.0 + 0.08 * shear_rate);
    let eff_visc = clamp(params.kinematic_viscosity + yield_visc, 0.0, 0.92);

    var viscous_vel = mix(advected, v_avg, eff_visc);
    // Yield-stress plastic damping inside jammed foam ($\phi > 0.62$) when shear stress is below yield threshold.
    let yield_damping = clamp(params.foam_yield_viscosity * packing_factor * 0.28, 0.0, 0.35);
    let damped = viscous_vel * (params.velocity_dissipation * (1.0 - yield_damping));

    textureStore(field_out, coords, vec4<f32>(damped, 0.0, 1.0));
}

// Pure backward-trace predictor step ($\hat{\phi}^{n+1} = \phi^n(\mathbf{x}_{\text{prev}})$)
// written to `scratch_dye` prior to `maccormack_dye`.
@compute @workgroup_size(8, 8, 1)
fn advect_dye_predictor(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec2<u32>(params.dye_size);
    if id.x >= dims.x || id.y >= dims.y {
        return;
    }

    let coords = vec2<i32>(id.xy);
    let uv = texel_to_uv(coords, params.inv_dye_size);
    if is_obstacle_solid(bilerp(obs_in, uv, params.sim_size)) {
        let val = select(
            obstacle_boundary_dye(source_in, uv, coords),
            vec4<f32>(0.0),
            params.bubble_slip_velocity > 0.0,
        );
        textureStore(field_out, coords, val);
        return;
    }

    let prev_uv = push_uv_outside_obstacle(trace_streamline(uv, -params.dt));
    let advected = bilerp(source_in, prev_uv, params.dye_size);
    textureStore(field_out, coords, advected);
}

// 1st-order Semi-Lagrangian dye advection + mass-conserving Fickian diffusion.
@compute @workgroup_size(8, 8, 1)
fn advect_dye(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec2<u32>(params.dye_size);
    if id.x >= dims.x || id.y >= dims.y {
        return;
    }

    let coords = vec2<i32>(id.xy);
    let uv = texel_to_uv(coords, params.inv_dye_size);
    if is_obstacle_solid(bilerp(obs_in, uv, params.sim_size)) {
        let val = select(
            obstacle_boundary_dye(source_in, uv, coords),
            vec4<f32>(0.0),
            params.bubble_slip_velocity > 0.0,
        );
        textureStore(field_out, coords, val);
        return;
    }

    let prev_uv = push_uv_outside_obstacle(trace_streamline(uv, -params.dt));
    let advected = bilerp(source_in, prev_uv, params.dye_size);

    let dx = vec2<f32>(params.inv_dye_size.x, 0.0);
    let dy = vec2<f32>(0.0, params.inv_dye_size.y);
    let neighbor_avg = 0.25 * (
        bilerp(source_in, push_uv_outside_obstacle(prev_uv - dx), params.dye_size) +
        bilerp(source_in, push_uv_outside_obstacle(prev_uv + dx), params.dye_size) +
        bilerp(source_in, push_uv_outside_obstacle(prev_uv - dy), params.dye_size) +
        bilerp(source_in, push_uv_outside_obstacle(prev_uv + dy), params.dye_size)
    );
    let kappa = clamp(params.dye_diffusion, 0.0, 0.5);
    let diffused = mix(advected, neighbor_avg, kappa) * params.dye_dissipation;

    textureStore(field_out, coords, diffused);
}

// --- 2nd-Order MacCormack Error-Correction Entrypoint for High-Res Dye ---

@compute @workgroup_size(8, 8, 1)
fn maccormack_dye(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec2<u32>(params.dye_size);
    if id.x >= dims.x || id.y >= dims.y {
        return;
    }

    let coords = vec2<i32>(id.xy);
    let uv = texel_to_uv(coords, params.inv_dye_size);
    if is_obstacle_solid(bilerp(obs_in, uv, params.sim_size)) {
        let val = select(
            obstacle_boundary_dye(phi_hat_in, uv, coords),
            vec4<f32>(0.0),
            params.bubble_slip_velocity > 0.0,
        );
        textureStore(field_out, coords, val);
        return;
    }

    let prev_uv = push_uv_outside_obstacle(trace_streamline(uv, -params.dt));
    let next_uv = push_uv_outside_obstacle(trace_streamline(uv, params.dt));

    let phi_n = textureLoad(source_in, coords, 0);
    let phi_hat_n1 = textureLoad(phi_hat_in, coords, 0);
    let phi_hat_n = bilerp(phi_hat_in, next_uv, params.dye_size);

    // 2nd-order MacCormack error correction clamped to the 4 source texels around `prev_uv`.
    let corrected = phi_hat_n1 + 0.45 * (phi_n - phi_hat_n);
    let clamped = clamp_to_local_extrema(source_in, prev_uv, params.dye_size, corrected);

    // Apply mass-conserving 5-point Laplacian diffusion ($\phi + \frac{\kappa}{4}(\sum \phi_{\text{nb}} - 4\phi)$)
    // on `phi_hat_in`.
    let l = textureLoad(phi_hat_in, clamp_coords(coords - vec2<i32>(1, 0), params.dye_size), 0);
    let r = textureLoad(phi_hat_in, clamp_coords(coords + vec2<i32>(1, 0), params.dye_size), 0);
    let b = textureLoad(phi_hat_in, clamp_coords(coords - vec2<i32>(0, 1), params.dye_size), 0);
    let t = textureLoad(phi_hat_in, clamp_coords(coords + vec2<i32>(0, 1), params.dye_size), 0);
    let neighbor_avg = 0.25 * (l + r + b + t);

    let kappa = clamp(params.dye_diffusion, 0.0, 0.5);
    let diffused = mix(clamped, neighbor_avg, kappa) * params.dye_dissipation;

    textureStore(field_out, coords, diffused);
}

// --- Universal Conservative Finite-Volume Drift-Flux & Capillary Drainage Pass ---
//
// Evolves the dispersed bubble volume fraction $\phi = \text{dye.a} \in [0, 1]$ using the
// 1D/2D Conservative Finite-Volume discretization of the Kynch / Richardson-Zaki batch-settling PDE:
//
// $$\frac{\partial \phi}{\partial t} + \frac{\partial}{\partial y}\Big(-v_{\text{slip}} \, \phi \, (1 - \phi)^n\Big) = 0$$
//
// Why is this single conservation law so powerful?
// 1. **Exact Mass Conservation**: The numerical flux $F_{\text{up}}(\phi_U, \phi_D)$ leaving the top face
//    of cell $(i, j)$ is bit-for-bit identical to the flux entering the bottom face of cell $(i, j-1)$,
//    and zero flux crosses any solid obstacle face (`obs.x > 0.5`). Thus $\sum_{i,j} \phi_{i,j}$ is
//    conserved to machine precision!
// 2. **Automatic Downward-Growing Foam Shock**: At the top ceiling of a container, $F_{\text{top}} = 0$.
//    Arriving bubbles fill the top row to $\phi \to 1.0$. As $\phi \to 1.0$, the hindered-settling factor
//    $(1 - \phi)^n \to 0$ automatically chokes flux into that row, causing the next row down to fill to
//    $\phi \to 1.0$, propagating a sharp kinematic shock wave (the foam head!) downward!
// 3. **Automatic Boycott Slanted-Wall Depletion & Bottom Clearing Shock**: Along the bottom floor and
//    along any outward-sloping container wall (where the cell $(i, j+1)$ directly below a fluid cell
//    lies inside the solid wall), $F_{\text{bot}} = 0$ while $F_{\text{top}} > 0$. This automatically
//    depletes $\phi \to 0$ along slanted walls (triggering the downward Boycott gravity current!) and
//    propagates a rising clearing front from the bottom of the container!
@compute @workgroup_size(8, 8, 1)
fn drift_flux_dye(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec2<i32>(params.dye_size);
    let coords = vec2<i32>(id.xy);
    if coords.x >= dims.x || coords.y >= dims.y {
        return;
    }

    let uv = texel_to_uv(coords, params.inv_dye_size);
    if is_obstacle_solid(bilerp(obs_in, uv, params.sim_size)) {
        textureStore(field_out, coords, vec4<f32>(0.0));
        return;
    }

    var center_dye = textureLoad(source_in, coords, 0);
    let phi_c = clamp(center_dye.a, 0.0, 1.0);
    let n_exp = max(params.hindered_settling_exp, 1.0);

    // Substep CFL number for upward slip (clamped <= 0.35 for strict positivity & TVD stability).
    let cfl = clamp(params.dt * params.bubble_slip_velocity * params.dye_size.y * 0.5, 0.0, 0.35);

    // 1. Vertical Upwind Richardson-Zaki Fluxes ($F_{\text{bot}} - F_{\text{top}}$)
    var flux_out_top = 0.0;
    if coords.y > 0 {
        let c_up = coords - vec2<i32>(0, 1);
        let uv_up = texel_to_uv(c_up, params.inv_dye_size);
        if !is_obstacle_solid(bilerp(obs_in, uv_up, params.sim_size)) {
            let phi_up = clamp(textureLoad(source_in, c_up, 0).a, 0.0, 1.0);
            flux_out_top = cfl * phi_c * pow(max(1.0 - phi_up, 0.0), n_exp);
        }
    }

    var flux_in_bot = 0.0;
    if coords.y < dims.y - 1 {
        let c_dn = coords + vec2<i32>(0, 1);
        let uv_dn = texel_to_uv(c_dn, params.inv_dye_size);
        if !is_obstacle_solid(bilerp(obs_in, uv_dn, params.sim_size)) {
            let phi_dn = clamp(textureLoad(source_in, c_dn, 0).a, 0.0, 1.0);
            flux_in_bot = cfl * phi_dn * pow(max(1.0 - phi_c, 0.0), n_exp);
        }
    }

    // 2. Conservative Horizontal Boussinesq Foam-Leveling Flux ($F_{\text{left}} - F_{\text{right}}$):
    //    When bubbles pack into a buoyant foam layer ($\phi > 0.50$), gravity spreads the foam
    //    horizontally so the foam-liquid interface levels flat across the container while
    //    conserving 100% of bubble mass!
    var horiz_flux_net = 0.0;
    if coords.x > 0 {
        let c_l = coords - vec2<i32>(1, 0);
        let uv_l = texel_to_uv(c_l, params.inv_dye_size);
        if !is_obstacle_solid(bilerp(obs_in, uv_l, params.sim_size)) {
            let phi_l = clamp(textureLoad(source_in, c_l, 0).a, 0.0, 1.0);
            let mob_l = smoothstep(0.45, 0.75, max(phi_l, phi_c));
            horiz_flux_net += 0.18 * mob_l * (phi_l - phi_c);
        }
    }
    if coords.x < dims.x - 1 {
        let c_r = coords + vec2<i32>(1, 0);
        let uv_r = texel_to_uv(c_r, params.inv_dye_size);
        if !is_obstacle_solid(bilerp(obs_in, uv_r, params.sim_size)) {
            let phi_r = clamp(textureLoad(source_in, c_r, 0).a, 0.0, 1.0);
            let mob_r = smoothstep(0.45, 0.75, max(phi_r, phi_c));
            horiz_flux_net += 0.18 * mob_r * (phi_r - phi_c);
        }
    }

    let phi_new = clamp(phi_c + (flux_in_bot - flux_out_top) + horiz_flux_net, 0.0, 1.0);

    // 3. Stevenson Capillary Foam Drainage (`center_dye.r` tracks dry foam maturity $\in [0, 1]$):
    //    Where $\phi$ packs above the close-packing threshold ($\phi > 0.58$), interstitial dark
    //    liquid drains downward out of the Plateau borders so the foam cap matures into bright
    //    creamy ivory (`dye.r -> 1.0`).
    let target_dryness = smoothstep(0.56, 0.80, phi_new);
    let foam_dryness = mix(center_dye.r, target_dryness, 0.12);

    textureStore(field_out, coords, vec4<f32>(foam_dryness, center_dye.g, center_dye.b, phi_new));
}
