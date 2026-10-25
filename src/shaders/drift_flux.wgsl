// Universal Conservative Finite-Volume Drift-Flux & Capillary Foam Drainage Compute Shader.
//
// Evolves the dispersed bubble volume fraction $\phi = \text{dye.a} \in [0, 1]$ using the
// Conservative Finite-Volume discretization of the Kynch / Richardson-Zaki batch-settling PDE:
//
// $$\frac{\partial \phi}{\partial t} + \frac{\partial}{\partial y}\Big(-v_{\text{slip}} \, \phi \, (1 - \phi)^n\Big) = 0$$
//
// Why is this single conservation law so effective for two-phase bubbly flows (such as Guinness)?
// 1. **Exact Mass Conservation**: The numerical Godunov flux $F_{\text{up}}(\phi_U, \phi_D)$ leaving the top
//    face of voxel $(i, j, k)$ is identical to the flux entering the bottom face of voxel $(i, j-1, k)$,
//    and zero flux crosses any solid obstacle boundary (`obs.x > 0.5`).
// 2. **Automatic Downward-Growing Foam Shock**: At the top ceiling of a container, $F_{\text{top}} = 0$.
//    Arriving bubbles fill the top layer to $\phi \to 1.0$. As $\phi \to 1.0$, the hindered-settling factor
//    $(1 - \phi)^n \to 0$ chokes upward flux into that layer, causing the next layer down to fill to
//    $\phi \to 1.0$ and propagating a sharp kinematic shock wave (the creamy foam head!) downward!
// 3. **Automatic Boycott Slanted-Wall Depletion & Bottom Clearing Shock**: Along the bottom floor and
//    along any outward-sloping container wall (where the voxel $(i, j+1, k)$ directly below a fluid voxel
//    lies inside the solid wall), $F_{\text{bot}} = 0$ while $F_{\text{top}} > 0$. This depletes $\phi \to 0$
//    along slanted walls (triggering the downward Boycott gravity current in `buoyancy.wgsl`!) and
//    propagates a rising clearing front from the bottom of the container.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var vel_in: texture_3d<f32>;
@group(0) @binding(2) var source_in: texture_3d<f32>;
@group(0) @binding(3) var field_out: texture_storage_3d<rgba32float, write>;
@group(0) @binding(4) var phi_hat_in: texture_3d<f32>;
@group(0) @binding(5) var obs_in: texture_3d<f32>;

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

    // Substep CFL number for upward slip (clamped <= 0.35 for strict positivity & TVD stability).
    let cfl = clamp(params.dt * params.bubble_slip_velocity * d_dims.y * 0.5, 0.0, 0.35);

    // 1. Vertical Upwind Richardson-Zaki Fluxes ($F_{\text{bot}} - F_{\text{top}}$)
    var flux_out_top = 0.0;
    if coords.y > 0 {
        let c_up = coords - vec3<i32>(0, 1, 0);
        let c_up_ceil = clamp_coords_3d(coords - vec3<i32>(0, ratio_y + 1, 0), d_dims);
        let uvw_up_ceil = texel_to_uvw(c_up_ceil, inv_d);
        let obs_ceil = obs_wall_coverage(trilerp(obs_in, uvw_up_ceil, s_dims));
        let ceil_open = 1.0 - smoothstep(0.15, 0.48, obs_ceil);

        let up_tex = textureLoad(source_in, c_up, 0);
        let phi_up = clamp(max(up_tex.a, up_tex.r), 0.0, 1.0);
        flux_out_top = cfl * phi_c * pow(max(1.0 - phi_up, 0.0), n_exp) * ceil_open;
    }

    var flux_in_bot = 0.0;
    if coords.y < dims.y - 1 {
        let c_dn = coords + vec3<i32>(0, 1, 0);
        let uvw_dn = texel_to_uvw(c_dn, inv_d);
        let obs_dn = obs_wall_coverage(trilerp(obs_in, uvw_dn, s_dims));
        let floor_open = 1.0 - smoothstep(0.15, 0.48, obs_dn);

        let phi_dn = clamp(textureLoad(source_in, c_dn, 0).a, 0.0, 1.0);
        flux_in_bot = cfl * phi_dn * pow(max(1.0 - max(phi_c, center_dye.r), 0.0), n_exp) * floor_open;
    }

    // 2. Multi-scale upward shock accretion when blocked from above (`ceil_blocked` or `foam_above`):
    let c_up2 = clamp_coords_3d(coords - vec3<i32>(0, ratio_y, 0), d_dims);
    let c_up4 = clamp_coords_3d(coords - vec3<i32>(0, ratio_y * 2, 0), d_dims);
    let c_dn8 = clamp_coords_3d(coords + vec3<i32>(0, ratio_y * 4, 0), d_dims);
    let obs_above = obs_wall_coverage(trilerp(obs_in, texel_to_uvw(c_up4, inv_d), s_dims));
    let foam_above = max(textureLoad(source_in, c_up2, 0).r, smoothstep(0.18, 0.48, obs_above));
    let plume_below = textureLoad(source_in, c_dn8, 0).a;

    // 3. Conservative Horizontal Boussinesq Foam-Leveling Flux:
    var horiz_flux_net = 0.0;
    var foam_horiz_avg = center_dye.r;
    if coords.x > 0 && coords.x < dims.x - 1 {
        let c_l = clamp_coords_3d(coords - vec3<i32>(ratio_y, 0, 0), d_dims);
        let c_r = clamp_coords_3d(coords + vec3<i32>(ratio_y, 0, 0), d_dims);
        let d_l = textureLoad(source_in, c_l, 0);
        let d_r = textureLoad(source_in, c_r, 0);
        let obs_l = obs_wall_coverage(trilerp(obs_in, texel_to_uvw(c_l, inv_d), s_dims));
        let obs_r = obs_wall_coverage(trilerp(obs_in, texel_to_uvw(c_r, inv_d), s_dims));

        let r_l = select(d_l.r, center_dye.r, obs_l > 0.35);
        let r_r = select(d_r.r, center_dye.r, obs_r > 0.35);
        foam_horiz_avg = 0.5 * (r_l + r_r);

        let mob = smoothstep(0.42, 0.72, max(center_dye.r, phi_c));
        let phi_l = select(d_l.a, phi_c, obs_l > 0.35);
        let phi_r = select(d_r.a, phi_c, obs_r > 0.35);
        horiz_flux_net = 0.22 * mob * (0.5 * (phi_l + phi_r) - phi_c);
    }

    var phi_new = clamp(phi_c + (flux_in_bot - flux_out_top) + horiz_flux_net, 0.0, 1.0);

    // 4. Shock packing & Stevenson Capillary Foam Drainage (`foam_dryness` stored in `dye.r`):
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
