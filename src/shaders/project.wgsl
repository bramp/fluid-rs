// Pressure gradient subtraction (projection) compute shader ($\mathbf{u}^{n+1} = \mathbf{u}^* - \nabla p$).
//
// Once the Jacobi solver has converged on the pressure field $p$ satisfying $\nabla^2 p = \nabla \cdot \mathbf{u}^*$,
// subtracting the spatial gradient of $p$ from the intermediate velocity $\mathbf{u}^*$ projects the
// velocity field onto the space of divergence-free (incompressible) vector fields:
//
// $$\nabla \cdot \mathbf{u}^{n+1} = \nabla \cdot (\mathbf{u}^* - \nabla p) = \nabla \cdot \mathbf{u}^* - \nabla^2 p = 0$$
//
// Physically, high pressure builds up wherever fluid tries to compress (such as in front of a moving
// mouse stroke), and $-\nabla p$ accelerates surrounding fluid away from high-pressure regions and
// toward low-pressure regions, curling a linear stroke into a pair of counter-rotating vortices!

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var vel_in: texture_3d<f32>;
@group(0) @binding(2) var pressure_in: texture_3d<f32>;
@group(0) @binding(3) var vel_out: texture_storage_3d<rgba32float, write>;
@group(0) @binding(4) var obs_in: texture_3d<f32>;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    let dims = vec3<i32>(sim_dims());
    let coords = vec3<i32>(id);
    if coords.x >= dims.x || coords.y >= dims.y || coords.z >= dims.z {
        return;
    }

    if is_obstacle_solid(textureLoad(obs_in, coords, 0))
        || coords.y == 0
        || coords.y == dims.y - 1
        || (dims.z > 1 && (coords.z == 0 || coords.z == dims.z - 1))
    {
        textureStore(vel_out, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    if params.scenario_mode != 1u && (coords.x == 0 || coords.x == dims.x - 1) {
        textureStore(vel_out, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let s_dims = sim_dims();
    let c_left   = clamp_coords_3d(coords - vec3<i32>(1, 0, 0), s_dims);
    let c_right  = clamp_coords_3d(coords + vec3<i32>(1, 0, 0), s_dims);
    let c_bottom = clamp_coords_3d(coords - vec3<i32>(0, 1, 0), s_dims);
    let c_top    = clamp_coords_3d(coords + vec3<i32>(0, 1, 0), s_dims);
    let c_back   = clamp_coords_3d(coords - vec3<i32>(0, 0, 1), s_dims);
    let c_front  = clamp_coords_3d(coords + vec3<i32>(0, 0, 1), s_dims);

    let obs_l = is_obstacle_solid(textureLoad(obs_in, c_left, 0));
    let obs_r = is_obstacle_solid(textureLoad(obs_in, c_right, 0));
    let obs_b = is_obstacle_solid(textureLoad(obs_in, c_bottom, 0));
    let obs_t = is_obstacle_solid(textureLoad(obs_in, c_top, 0));
    let obs_k0 = is_obstacle_solid(textureLoad(obs_in, c_back, 0));
    let obs_k1 = is_obstacle_solid(textureLoad(obs_in, c_front, 0));

    let p_center = textureLoad(pressure_in, coords, 0).x;
    var p_left   = select(textureLoad(pressure_in, c_left, 0).x, p_center, obs_l);
    var p_right  = select(textureLoad(pressure_in, c_right, 0).x, p_center, obs_r);
    let p_bottom = select(textureLoad(pressure_in, c_bottom, 0).x, p_center, obs_b);
    let p_top    = select(textureLoad(pressure_in, c_top, 0).x, p_center, obs_t);
    let p_back   = select(textureLoad(pressure_in, c_back, 0).x, p_center, obs_k0);
    let p_front  = select(textureLoad(pressure_in, c_front, 0).x, p_center, obs_k1);

    if params.scenario_mode == 1u {
        if coords.x == 0 {
            let drag = max(1.0 - params.velocity_dissipation, 0.002);
            p_left = drag * params.inflow_velocity * params.sim_size.x;
        }
        if coords.x == dims.x - 1 {
            p_right = 0.0;
        }
    }

    let grad_pz = select(0.0, 0.5 * (p_front - p_back), dims.z > 1);
    let grad_p = vec3<f32>(0.5 * (p_right - p_left), 0.5 * (p_top - p_bottom), grad_pz);
    var vel = textureLoad(vel_in, coords, 0).xyz - grad_p;

    let nx = f32(obs_l) - f32(obs_r);
    let ny = f32(obs_b) - f32(obs_t);
    let nz = select(0.0, f32(obs_k0) - f32(obs_k1), dims.z > 1);
    let n_len = length(vec3<f32>(nx, ny, nz));
    if n_len > 0.0 {
        let wall_n = vec3<f32>(nx, ny, nz) / n_len;
        let into_wall = min(dot(vel, wall_n), 0.0);
        vel -= into_wall * wall_n;
    }
    if obs_l && obs_r {
        vel.x = 0.0;
    }
    if obs_b && obs_t {
        vel.y = 0.0;
    }
    if dims.z > 1 && obs_k0 && obs_k1 {
        vel.z = 0.0;
    }

    textureStore(vel_out, coords, vec4<f32>(vel, 1.0));
}
