// Vorticity calculation ($\omega = \nabla \times \mathbf{u}$) and Vorticity Confinement force injection.
//
// Why do Eulerian fluid simulators need Vorticity Confinement?
// Even with second-order MacCormack advection, finite grid resolution (`512x512`) and bilinear
// interpolation inevitably smooth out high-frequency rotational energy (numerical dissipation).
// Over time, small eddies decay instead of rolling up into fine fractal curls.
//
// Fedkiw, Stam & Jensen (2001) introduced **Vorticity Confinement** for smoke and fluids:
// 1. Measure the local 2D scalar curl (vorticity) at every cell:
//
//    $$\omega = \nabla \times \mathbf{u} = \frac{\partial u_y}{\partial x} - \frac{\partial u_x}{\partial y}$$
//
// 2. Find the spatial gradient of the curl magnitude, which points from the outer edge of a vortex
//    directly toward its spinning core:
//
//    $$\boldsymbol{\eta} = \nabla |\omega| = \left( \frac{\partial |\omega|}{\partial x}, \frac{\partial |\omega|}{\partial y} \right)$$
//
// 3. Normalize $\boldsymbol{\eta}$ to a unit vector $\mathbf{N} = \frac{\boldsymbol{\eta}}{\|\boldsymbol{\eta}\| + \epsilon}$
//    and apply a tangential booster force $\mathbf{f}_{\text{vort}} = \varepsilon (\mathbf{N} \times \boldsymbol{\omega})$:
//
//    $$\mathbf{f}_{\text{vort}} = \text{vorticity\_strength} \cdot (N_y \, \omega, -N_x \, \omega)$$
//
// This injects rotational energy strictly tangent to existing vortex cores, restoring crisp
// Kolmogorov-like turbulent curls without inventing vortices where none exist!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var vel_in: texture_3d<f32>;
@group(0) @binding(2) var curl_in: texture_3d<f32>;
@group(0) @binding(3) var out_tex: texture_storage_3d<rgba32float, write>;
@group(0) @binding(4) var obs_in: texture_3d<f32>;

@compute @workgroup_size(8, 8, 1)
fn compute_curl(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec3<u32>(sim_dims());
    if id.x >= dims.x || id.y >= dims.y || id.z >= dims.z {
        return;
    }

    let coords = vec3<i32>(id);
    if is_obstacle_solid(textureLoad(obs_in, coords, 0)) {
        textureStore(out_tex, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let s_dims = sim_dims();
    let v_xr = textureLoad(vel_in, clamp_coords_3d(coords + vec3<i32>(1, 0, 0), s_dims), 0).xyz;
    let v_xl = textureLoad(vel_in, clamp_coords_3d(coords - vec3<i32>(1, 0, 0), s_dims), 0).xyz;
    let v_yt = textureLoad(vel_in, clamp_coords_3d(coords + vec3<i32>(0, 1, 0), s_dims), 0).xyz;
    let v_yb = textureLoad(vel_in, clamp_coords_3d(coords - vec3<i32>(0, 1, 0), s_dims), 0).xyz;

    let curl_z = 0.5 * ((v_xr.y - v_xl.y) - (v_yt.x - v_yb.x));
    if dims.z <= 1u {
        textureStore(out_tex, coords, vec4<f32>(curl_z, 0.0, 0.0, 1.0));
        return;
    }

    let v_zf = textureLoad(vel_in, clamp_coords_3d(coords + vec3<i32>(0, 0, 1), s_dims), 0).xyz;
    let v_zb = textureLoad(vel_in, clamp_coords_3d(coords - vec3<i32>(0, 0, 1), s_dims), 0).xyz;
    let curl_x = 0.5 * ((v_yt.z - v_yb.z) - (v_zf.y - v_zb.y));
    let curl_y = 0.5 * ((v_zf.x - v_zb.x) - (v_xr.z - v_xl.z));
    // Store 3D curl vector `(curl_z, curl_x, curl_y)` so `.x` is always the primary XY-plane curl.
    textureStore(out_tex, coords, vec4<f32>(curl_z, curl_x, curl_y, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn apply_vorticity(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec3<i32>(sim_dims());
    let coords = vec3<i32>(id);
    if coords.x >= dims.x || coords.y >= dims.y || coords.z >= dims.z {
        return;
    }

    if is_obstacle_solid(textureLoad(obs_in, coords, 0)) {
        textureStore(out_tex, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    if coords.x <= 1
        || coords.x >= dims.x - 2
        || coords.y <= 1
        || coords.y >= dims.y - 2
        || is_obstacle_solid(textureLoad(obs_in, coords + vec3<i32>(1, 0, 0), 0))
        || is_obstacle_solid(textureLoad(obs_in, coords - vec3<i32>(1, 0, 0), 0))
        || is_obstacle_solid(textureLoad(obs_in, coords + vec3<i32>(0, 1, 0), 0))
        || is_obstacle_solid(textureLoad(obs_in, coords - vec3<i32>(0, 1, 0), 0))
    {
        let boundary_vel = textureLoad(vel_in, coords, 0);
        textureStore(out_tex, coords, boundary_vel);
        return;
    }

    let c_right = length(textureLoad(curl_in, coords + vec3<i32>(1, 0, 0), 0).xyz);
    let c_left  = length(textureLoad(curl_in, coords - vec3<i32>(1, 0, 0), 0).xyz);
    let c_top   = length(textureLoad(curl_in, coords + vec3<i32>(0, 1, 0), 0).xyz);
    let c_bot   = length(textureLoad(curl_in, coords - vec3<i32>(0, 1, 0), 0).xyz);

    let eta = 0.5 * vec2<f32>(c_right - c_left, c_top - c_bot);
    let eta_len = length(eta);
    let norm_eta = eta / (eta_len + 1e-4);

    let omega_z = textureLoad(curl_in, coords, 0).x;
    let vel_center = textureLoad(vel_in, coords, 0).xyz;
    let speed = length(vel_center);

    let active_mask = smoothstep(0.5, 6.0, speed) * smoothstep(0.05, 0.4, eta_len);
    let force_xy = params.vorticity_strength * active_mask * vec2<f32>(norm_eta.y * omega_z, -norm_eta.x * omega_z);

    let vel = vec3<f32>(vel_center.xy + params.dt * force_xy, vel_center.z);
    textureStore(out_tex, coords, vec4<f32>(vel, 1.0));
}
