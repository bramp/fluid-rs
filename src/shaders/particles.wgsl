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
@group(0) @binding(1) var vel_tex: texture_2d<f32>;
@group(0) @binding(2) var dye_tex: texture_2d<f32>;
@group(0) @binding(3) var obs_tex: texture_2d<f32>;
@group(0) @binding(4) var<storage, read_write> particles: array<vec4<f32>>;

// Fast stateless PCG-style 32-bit integer hash for stochastic particle respawning.
fn pcg_hash(input: u32) -> u32 {
    let state = input * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Returns a pseudo-random float in `[0.0, 1.0]` from a seed.
fn rand01(seed: u32) -> f32 {
    return f32(pcg_hash(seed)) / 4294967295.0;
}

// Evaluates the combined liquid + hindered-settling drift velocity (in UV/sec) at `uv`.
fn sample_particle_velocity_uv(uv: vec2<f32>) -> vec2<f32> {
    let v_liquid = bilerp(vel_tex, uv, params.sim_size).xy * params.inv_sim_size;
    if params.bubble_slip_velocity > 0.0 {
        let phi = clamp(bilerp(dye_tex, uv, params.dye_size).a, 0.0, 1.0);
        let hindered = pow(max(1.0 - phi, 0.0), max(params.hindered_settling_exp, 1.0));
        let slip_uv_y = -params.bubble_slip_velocity * hindered;
        return v_liquid + vec2<f32>(0.0, slip_uv_y);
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
    var pos = p.xy;
    let seed_base = idx * 1973u + params.frame_counter * 9277u + 1013904223u;

    // Initialize unseeded particles on the first frame.
    if p.z == 0.0 {
        pos = vec2<f32>(rand01(seed_base), rand01(seed_base + 17u));
        p.z = 0.25 + 0.75 * rand01(seed_base + 31u);
    }

    // Advect particle position forward in time using 2nd-order Runge-Kutta (RK2 Midpoint).
    let v1 = sample_particle_velocity_uv(pos);
    let mid_pos = pos + 0.5 * params.dt * v1;
    let v_mid = sample_particle_velocity_uv(mid_pos);
    pos += params.dt * v_mid;

    let obs = bilerp(obs_tex, pos, params.sim_size);
    let out_of_bounds = pos.x <= 0.005 || pos.x >= 0.995 || pos.y <= 0.005 || pos.y >= 0.995;
    let in_solid = is_obstacle_solid(obs) || is_drain_cell(obs);

    // Respawn particles that hit solid walls, exit the domain, or undergo stochastic turnover.
    if out_of_bounds || in_solid || rand01(seed_base + 53u) < 0.004 {
        let rx = rand01(seed_base + 71u);
        let ry = rand01(seed_base + 113u);
        pos = vec2<f32>(0.05 + 0.90 * rx, 0.08 + 0.82 * ry);
    }

    let dye = bilerp(dye_tex, pos, params.dye_size);
    let obs_new = bilerp(obs_tex, pos, params.sim_size);
    let valid_fluid = select(1.0, 0.0, is_obstacle_solid(obs_new));

    var alpha = 0.0;
    if params.bubble_slip_velocity > 0.0 {
        // In two-phase bubble mode (Guinness), highlight suspended micro-bubbles (`0.02 < phi < 0.72`),
        // especially in fast-moving shear layers near the glass walls!
        let phi = clamp(dye.a, 0.0, 1.0);
        let speed = length(v_mid * params.sim_size);
        let in_liquid_cloud = smoothstep(0.015, 0.12, phi) * (1.0 - smoothstep(0.65, 0.85, phi));
        let motion_boost = 0.35 + 0.65 * clamp(speed * 0.025, 0.0, 1.0);
        alpha = in_liquid_cloud * motion_boost * valid_fluid * 0.55;
    } else {
        // In single-phase mode, highlight tracer particles inside active dye streams.
        let conc = clamp(max(dye.r, max(dye.g, dye.b)), 0.0, 1.0);
        alpha = smoothstep(0.05, 0.35, conc) * valid_fluid * 0.38;
    }

    particles[idx] = vec4<f32>(pos, p.z, alpha);
}

// --- Particle Point-Splatting Render Pipeline ---

struct ParticleVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_particle(
    @location(0) particle: vec4<f32>,
) -> ParticleVertexOutput {
    var out: ParticleVertexOutput;
    // Map normalized UV [0, 1] (top-left origin) to NDC clip space [-1, 1].
    let ndc_x = particle.x * 2.0 - 1.0;
    let ndc_y = 1.0 - particle.y * 2.0;
    out.position = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);

    // Warm golden-ivory micro-bubble tint.
    let tint = mix(vec3<f32>(0.82, 0.62, 0.38), vec3<f32>(0.98, 0.94, 0.86), particle.z);
    out.color = vec4<f32>(tint, particle.w);
    return out;
}

@fragment
fn fs_particle(in: ParticleVertexOutput) -> @location(0) vec4<f32> {
    if in.color.a <= 0.01 {
        discard;
    }
    return in.color;
}
