// Velocity divergence compute shader ($\nabla \cdot \mathbf{u}$).
//
// In an incompressible fluid, mass conservation requires the velocity field to be divergence-free:
//
// $$\nabla \cdot \mathbf{u} = \frac{\partial u_x}{\partial x} + \frac{\partial u_y}{\partial y} = 0$$
//
// After non-linear self-advection and user force splatting, the intermediate velocity field $\mathbf{u}^*$
// has non-zero divergence (regions where fluid is Locally compressing or expanding).
// This shader measures that divergence at every grid cell $(i, j)$ using second-order central
// finite differences in grid-cell units ($\Delta x = \Delta y = 1$):
//
// $$\text{div}(i, j) = \frac{u_x(i+1, j) - u_x(i-1, j)}{2} + \frac{u_y(i, j+1) - u_y(i, j-1)}{2}$$
//
// Boundary Conditions:
// If a neighbor $(i \pm 1, j \pm 1)$ lies outside the domain walls $[0, W-1] \times [0, H-1]$,
// we substitute $0.0$ for that neighbor's velocity (enforcing a solid no-slip/no-penetration box).

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var vel_in: texture_3d<f32>;
@group(0) @binding(2) var div_out: texture_storage_3d<rgba32float, write>;
@group(0) @binding(3) var obs_in: texture_3d<f32>;

fn sample_vel_no_slip_3d(coords: vec3<i32>, size: vec3<i32>) -> vec3<f32> {
    if coords.y < 0 || coords.y >= size.y || coords.z < 0 || coords.z >= size.z {
        return vec3<f32>(0.0);
    }
    if coords.x < 0 {
        if params.scenario_mode == 1u {
            return textureLoad(vel_in, vec3<i32>(0, coords.y, coords.z), 0).xyz;
        }
        return vec3<f32>(0.0);
    }
    if coords.x >= size.x {
        if params.scenario_mode == 1u {
            return textureLoad(vel_in, vec3<i32>(size.x - 1, coords.y, coords.z), 0).xyz;
        }
        return vec3<f32>(0.0);
    }
    if is_obstacle_solid(textureLoad(obs_in, coords, 0)) {
        return vec3<f32>(0.0);
    }
    return textureLoad(vel_in, coords, 0).xyz;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec3<i32>(sim_dims());
    let coords = vec3<i32>(id);
    if coords.x >= dims.x || coords.y >= dims.y || coords.z >= dims.z {
        return;
    }

    if is_obstacle_solid(textureLoad(obs_in, coords, 0)) {
        textureStore(div_out, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let v_left   = sample_vel_no_slip_3d(coords - vec3<i32>(1, 0, 0), dims).x;
    let v_right  = sample_vel_no_slip_3d(coords + vec3<i32>(1, 0, 0), dims).x;
    let v_bottom = sample_vel_no_slip_3d(coords - vec3<i32>(0, 1, 0), dims).y;
    let v_top    = sample_vel_no_slip_3d(coords + vec3<i32>(0, 1, 0), dims).y;

    var divergence = 0.5 * ((v_right - v_left) + (v_top - v_bottom));
    if dims.z > 1 {
        let v_back  = sample_vel_no_slip_3d(coords - vec3<i32>(0, 0, 1), dims).z;
        let v_front = sample_vel_no_slip_3d(coords + vec3<i32>(0, 0, 1), dims).z;
        divergence += 0.5 * (v_front - v_back);
    }

    textureStore(div_out, coords, vec4<f32>(divergence, 0.0, 0.0, 1.0));
}
