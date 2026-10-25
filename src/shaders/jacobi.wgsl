// Iterative Jacobi Poisson pressure solver ($\nabla^2 p = \nabla \cdot \mathbf{u}^*$).
//
// By the Helmholtz-Hodge Decomposition, any vector field $\mathbf{u}^*$ can be decomposed into
// a divergence-free component $\mathbf{u}$ plus the gradient of a scalar pressure field $p$:
//
// $$\mathbf{u}^* = \mathbf{u} + \nabla p \quad \Longrightarrow \quad \nabla^2 p = \nabla \cdot \mathbf{u}^*$$
//
// Discretizing the 2D Laplacian $\nabla^2 p$ on a uniform grid ($\Delta x = \Delta y = 1$ texel) yields:
//
// $$p(i-1, j) + p(i+1, j) + p(i, j-1) + p(i, j+1) - 4 p(i, j) = \text{div}(i, j)$$
//
// Each Jacobi iteration relaxes every cell in parallel toward the average of its 4 neighbors
// minus the local divergence:
//
// $$p^{(k+1)}(i, j) = \frac{p^{(k)}(i-1, j) + p^{(k)}(i+1, j) + p^{(k)}(i, j-1) + p^{(k)}(i, j+1) - \text{div}(i, j)}{4}$$
//
// Why $\Delta x = 1$ (grid-cell units) instead of $\Delta x = 1 / 512$?
// Because our textures use 16-bit half-precision floats (`Rgba16Float`), multiplying divergence
// by $\Delta x^2 = (1/512)^2 \approx 3.8 \times 10^{-6}$ would underflow `f16` (whose minimum
// normal value is $6.1 \times 10^{-5}$). Keeping velocity, divergence, and pressure in grid-texel
// units keeps all intermediate values well within `O(0.1 .. 100.0)`, preserving full `f16` precision!
//
// Boundary Conditions:
// Clamping out-of-bounds neighbor coordinates to `coords` substitutes the center cell's pressure
// $p(i, j)$, which enforces the homogeneous Neumann boundary condition $\frac{\partial p}{\partial \mathbf{n}} = 0$
// at the domain walls.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var pressure_in: texture_3d<f32>;
@group(0) @binding(2) var div_in: texture_3d<f32>;
@group(0) @binding(3) var pressure_out: texture_storage_3d<rgba32float, write>;
@group(0) @binding(4) var obs_in: texture_3d<f32>;

fn sample_pressure_boundary(neighbor_coords: vec3<i32>, p_center: f32) -> f32 {
    let dims = vec3<i32>(sim_dims());
    if params.scenario_mode == 1u {
        if neighbor_coords.x < 0 {
            let drag = max(1.0 - params.velocity_dissipation, 0.002);
            return drag * params.inflow_velocity * params.sim_size.x;
        }
        if neighbor_coords.x >= dims.x {
            return 0.0;
        }
    }
    let clamped = clamp_coords_3d(neighbor_coords, sim_dims());
    if is_obstacle_solid(textureLoad(obs_in, clamped, 0)) {
        return p_center;
    }
    return textureLoad(pressure_in, clamped, 0).x;
}

fn compute_jacobi_relaxation(coords: vec3<i32>) -> f32 {
    let p_center = textureLoad(pressure_in, coords, 0).x;
    let p_left   = sample_pressure_boundary(coords - vec3<i32>(1, 0, 0), p_center);
    let p_right  = sample_pressure_boundary(coords + vec3<i32>(1, 0, 0), p_center);
    let p_bottom = sample_pressure_boundary(coords - vec3<i32>(0, 1, 0), p_center);
    let p_top    = sample_pressure_boundary(coords + vec3<i32>(0, 1, 0), p_center);
    let div      = textureLoad(div_in, coords, 0).x;

    if is_3d_mode() {
        let p_back  = sample_pressure_boundary(coords - vec3<i32>(0, 0, 1), p_center);
        let p_front = sample_pressure_boundary(coords + vec3<i32>(0, 0, 1), p_center);
        return (p_left + p_right + p_bottom + p_top + p_back + p_front - div) / 6.0;
    }
    return 0.25 * (p_left + p_right + p_bottom + p_top - div);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec3<i32>(sim_dims());
    let coords = vec3<i32>(id);
    if coords.x >= dims.x || coords.y >= dims.y || coords.z >= dims.z {
        return;
    }

    let obs_here = textureLoad(obs_in, coords, 0);
    if is_obstacle_solid(obs_here) {
        textureStore(pressure_out, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    if is_drain_cell(obs_here) && params.scenario_mode != 1u {
        textureStore(pressure_out, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let p_new = compute_jacobi_relaxation(coords);
    textureStore(pressure_out, coords, vec4<f32>(p_new, 0.0, 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn sor_red_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec3<i32>(sim_dims());
    let coords = vec3<i32>(id);
    if coords.x >= dims.x || coords.y >= dims.y || coords.z >= dims.z {
        return;
    }

    let obs_here = textureLoad(obs_in, coords, 0);
    if is_obstacle_solid(obs_here) {
        textureStore(pressure_out, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    if is_drain_cell(obs_here) && params.scenario_mode != 1u {
        textureStore(pressure_out, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let p_center = textureLoad(pressure_in, coords, 0).x;
    if ((coords.x + coords.y + coords.z) & 1) == 0 {
        let p_jacobi = compute_jacobi_relaxation(coords);
        let p_sor = mix(p_center, p_jacobi, params.sor_omega);
        textureStore(pressure_out, coords, vec4<f32>(p_sor, 0.0, 0.0, 1.0));
    } else {
        textureStore(pressure_out, coords, vec4<f32>(p_center, 0.0, 0.0, 1.0));
    }
}

@compute @workgroup_size(8, 8, 1)
fn sor_black_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec3<i32>(sim_dims());
    let coords = vec3<i32>(id);
    if coords.x >= dims.x || coords.y >= dims.y || coords.z >= dims.z {
        return;
    }

    let obs_here = textureLoad(obs_in, coords, 0);
    if is_obstacle_solid(obs_here) {
        textureStore(pressure_out, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }
    if is_drain_cell(obs_here) && params.scenario_mode != 1u {
        textureStore(pressure_out, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let p_center = textureLoad(pressure_in, coords, 0).x;
    if ((coords.x + coords.y + coords.z) & 1) == 1 {
        let p_jacobi = compute_jacobi_relaxation(coords);
        let p_sor = mix(p_center, p_jacobi, params.sor_omega);
        textureStore(pressure_out, coords, vec4<f32>(p_sor, 0.0, 0.0, 1.0));
    } else {
        textureStore(pressure_out, coords, vec4<f32>(p_center, 0.0, 0.0, 1.0));
    }
}
