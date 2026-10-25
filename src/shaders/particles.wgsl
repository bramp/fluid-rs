// Hybrid Eulerian-Lagrangian sub-grid GPU tracer particle compute and render shaders.
//
// Why combine an Eulerian grid with Lagrangian tracer particles?
// Even a 2048×2048 Eulerian texture represents a continuous cell-averaged scalar field.
// In real multiphase flows—such as 50-micron nitrogen micro-bubbles cascading down the sloped
// glass wall of a pint of Guinness, or fine sediment/crema droplets in a vortex street—the human
// eye perceives crisp, discrete sub-pixel particles carried by the continuum velocity field.
//
// Each particle is stored as a `vec4<f32>`:
// - `.xy`: Normalized canvas UV position `(u, v)` in `[0.0, 1.0]`.
// - `.z`:  Per-particle random phase / size factor in `[0.0, 1.0]`.
// - `.w`:  Local visibility / opacity derived from the surrounding dispersed-phase concentration.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var vel_tex: texture_3d<f32>;
@group(0) @binding(2) var dye_tex: texture_3d<f32>;
@group(0) @binding(3) var obs_tex: texture_3d<f32>;
@group(0) @binding(4) var<storage, read_write> particles: array<vec4<f32>>;

fn pcg_hash(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand01(seed: u32) -> f32 {
    return f32(pcg_hash(seed)) / 4294967295.0;
}

// Evaluates the combined 3D liquid + hindered-settling drift velocity (in UVW/sec) at `uvw`.
fn sample_particle_velocity_uvw(uvw: vec3<f32>) -> vec3<f32> {
    let v_liquid = trilerp(vel_tex, uvw, sim_dims()).xyz * inv_sim_dims();
    if params.bubble_slip_velocity > 0.0 {
        let phi = clamp(trilerp(dye_tex, uvw, dye_dims()).a, 0.0, 1.0);
        let hindered = pow(max(1.0 - phi, 0.0), max(params.hindered_settling_exp, 1.0));
        let slip_uv_y = -params.bubble_slip_velocity * hindered;
        return v_liquid + vec3<f32>(0.0, slip_uv_y, 0.0);
    }
    return v_liquid;
}

@compute @workgroup_size(256, 1, 1)
fn step_particles(@builtin(global_invocation_id) id: vec3<u32>) {
    let idx = id.x;
    if idx >= params.particle_count {
        return;
    }

    var p = particles[idx];
    var pos = p.xyz;
    let seed_base = idx * 1973u + params.frame_counter * 9277u + 1013904223u;

    if p.z == 0.0 && p.x == 0.0 && p.y == 0.0 {
        pos = vec3<f32>(rand01(seed_base), rand01(seed_base + 17u), 0.1 + 0.8 * rand01(seed_base + 31u));
    }

    let v1 = sample_particle_velocity_uvw(pos);
    let mid_pos = pos + 0.5 * params.dt * v1;
    let v_mid = sample_particle_velocity_uvw(mid_pos);
    pos += params.dt * v_mid;
    if !is_3d_mode() {
        pos.z = 0.5;
    }

    let s_dims = sim_dims();
    let d_dims = dye_dims();
    let obs = trilerp(obs_tex, pos, s_dims);
    let out_of_bounds = pos.x <= 0.005 || pos.x >= 0.995
        || pos.y <= 0.005 || pos.y >= 0.995
        || (is_3d_mode() && (pos.z <= 0.01 || pos.z >= 0.99));
    let in_solid = is_obstacle_solid(obs) || is_drain_cell(obs);

    if out_of_bounds || in_solid || rand01(seed_base + 53u) < 0.004 {
        let rx = rand01(seed_base + 71u);
        let ry = rand01(seed_base + 113u);
        let rz = rand01(seed_base + 151u);
        pos = vec3<f32>(0.05 + 0.90 * rx, 0.08 + 0.82 * ry, select(0.5, 0.08 + 0.84 * rz, is_3d_mode()));
    }

    let dye = trilerp(dye_tex, pos, d_dims);
    let obs_new = trilerp(obs_tex, pos, s_dims);
    let valid_fluid = select(1.0, 0.0, is_obstacle_solid(obs_new));

    var alpha = 0.0;
    if params.bubble_slip_velocity > 0.0 {
        let phi = clamp(dye.a, 0.0, 1.0);
        let speed = length(v_mid * s_dims);
        let in_liquid_cloud = smoothstep(0.015, 0.12, phi) * (1.0 - smoothstep(0.65, 0.85, phi));
        let motion_boost = 0.35 + 0.65 * clamp(speed * 0.025, 0.0, 1.0);
        alpha = in_liquid_cloud * motion_boost * valid_fluid * 0.55;
    } else {
        let conc = clamp(max(dye.r, max(dye.g, dye.b)), 0.0, 1.0);
        alpha = smoothstep(0.05, 0.35, conc) * valid_fluid * 0.38;
    }

    particles[idx] = vec4<f32>(pos, alpha);
}

// --- Particle Point-Splatting Render Pipeline (2D Classic & 3D Orbit Camera Projection!) ---

struct ParticleVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_particle(
    @location(0) particle: vec4<f32>,
) -> ParticleVertexOutput {
    var out: ParticleVertexOutput;
    let tint = mix(vec3<f32>(0.84, 0.64, 0.40), vec3<f32>(0.98, 0.95, 0.88), fract(particle.x * 17.3 + particle.y * 31.7));

    if !is_3d_view() {
        let ndc_x = particle.x * 2.0 - 1.0;
        let ndc_y = 1.0 - particle.y * 2.0;
        out.position = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
        out.color = vec4<f32>(tint, particle.w);
        return out;
    }

    // 3D Orbit Camera Projection:
    // - In 3D River mode (`scenario_mode == 1`), horizontal `(u, v)` maps to `(X, Z)` on the shallow water surface (`y = -0.08`).
    // - In 3D Vessel modes (`MilkCoffee`, `Guinness`, `Sandbox`), `UVW` maps to `(x - 0.5, 0.5 - y, z - 0.5)`.
    let world_pos = select(
        vec3<f32>(particle.x - 0.5, 0.5 - particle.y, particle.z - 0.5),
        vec3<f32>(particle.x - 0.5, -0.08, particle.y - 0.5),
        params.scenario_mode == 1u,
    );
    let yaw = params.camera_yaw;
    let pitch = params.camera_pitch;
    let dist = max(params.camera_distance, 0.8);

    let cam_dir = vec3<f32>(
        cos(pitch) * sin(yaw),
        sin(pitch),
        cos(pitch) * cos(yaw),
    );
    let cam_pos = cam_dir * dist;
    let forward = normalize(-cam_pos);
    let right = normalize(cross(forward, vec3<f32>(0.0, 1.0, 0.0)));
    let up = cross(right, forward);

    let rel = world_pos - cam_pos;
    let view_x = dot(rel, right);
    let view_y = dot(rel, up);
    let view_z = dot(rel, forward);

    let aspect = params.sim_size.x * params.inv_sim_size.y;
    let fov_scale = 1.75; // ~59 deg vertical FOV
    if view_z <= 0.1 {
        out.position = vec4<f32>(0.0, 0.0, -2.0, 1.0);
        out.color = vec4<f32>(0.0);
        return out;
    }

    let clip_x = (view_x * fov_scale / aspect) / view_z;
    let clip_y = (view_y * fov_scale) / view_z;
    out.position = vec4<f32>(clip_x, clip_y, 0.5, 1.0);
    out.color = vec4<f32>(tint, particle.w * 0.75);
    return out;
}

@fragment
fn fs_particle(in: ParticleVertexOutput) -> @location(0) vec4<f32> {
    if in.color.a <= 0.01 {
        discard;
    }
    return in.color;
}
