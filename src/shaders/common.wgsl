// Shared uniform buffer and coordinate helpers prepended to all compute and render shaders.
//
// Must match the exact field order, types, and 16-byte alignment of `SimParams` in `src/uniforms.rs`.

struct SimParams {
    sim_size: vec2<f32>,
    inv_sim_size: vec2<f32>,
    dye_size: vec2<f32>,
    inv_dye_size: vec2<f32>,

    dt: f32,
    vorticity_strength: f32,
    velocity_dissipation: f32,
    dye_dissipation: f32,

    buoyancy_alpha: f32,
    buoyancy_beta: f32,
    ambient_density: f32,
    display_mode: u32,

    splat_pos: vec2<f32>,
    splat_vel: vec2<f32>,
    splat_color: vec4<f32>,
    splat_radius: f32,
    splat_active: u32,
    scenario_mode: u32,
    use_f32_bilerp: u32,

    dye_diffusion: f32,
    inflow_velocity: f32,
    obstacle_brush_mode: u32,
    enable_obstacles: u32,

    kinematic_viscosity: f32,
    foam_yield_viscosity: f32,
    bubble_slip_velocity: f32,
    hindered_settling_exp: f32,

    sor_omega: f32,
    enable_rk2: u32,
    particle_count: u32,
    frame_counter: u32,
};

// Returns `true` if `obs` texel represents a solid obstacle and obstacle boundaries are enabled.
fn is_obstacle_solid(obs: vec4<f32>) -> bool {
    return params.enable_obstacles != 0u && obs.x > 0.5;
}

// Returns `true` if `obs` texel represents an active liquid/dye source (inlet).
fn is_source_cell(obs: vec4<f32>) -> bool {
    return obs.x < 0.25 && obs.y > 0.25;
}

// Returns `true` if `obs` texel represents a liquid/dye drain (outlet sink).
fn is_drain_cell(obs: vec4<f32>) -> bool {
    return obs.x < 0.25 && obs.y < -0.25;
}

// Converts integer texel coordinates `(i, j)` to normalized cell-center UV coordinates in `[0.0, 1.0]`.
// Adding `0.5` samples the exact geometric center of the grid cell rather than its top-left corner.
fn texel_to_uv(coords: vec2<i32>, inv_size: vec2<f32>) -> vec2<f32> {
    return (vec2<f32>(coords) + 0.5) * inv_size;
}

// Clamps integer texel coordinates to valid grid bounds `[0, size - 1]` for safe `textureLoad` neighbor reads.
fn clamp_coords(coords: vec2<i32>, size: vec2<f32>) -> vec2<i32> {
    return clamp(coords, vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
}

// Performs bilinear interpolation of `tex` at normalized `uv` in `[0.0, 1.0]` using `textureLoad`.
//
// Bit 0 of `params.use_f32_bilerp` (`& 1u`) toggles full 32-bit float (`f32`) interpolation vs.
// 8-bit fixed-point (`1/256` steps) sub-texel quantization.
fn bilerp(tex: texture_2d<f32>, uv: vec2<f32>, size: vec2<f32>) -> vec4<f32> {
    // Map normalized UV [0, 1] to continuous texel-center coordinates where texel (i, j) is at (i, j).
    let pos = clamp(uv * size - 0.5, vec2<f32>(0.0), size - 1.0001);
    let base = vec2<i32>(floor(pos));
    var frac = pos - vec2<f32>(base);
    if (params.use_f32_bilerp & 1u) == 0u {
        frac = floor(frac * 256.0) / 256.0;
    }

    let c00 = textureLoad(tex, clamp_coords(base + vec2<i32>(0, 0), size), 0);
    let c10 = textureLoad(tex, clamp_coords(base + vec2<i32>(1, 0), size), 0);
    let c01 = textureLoad(tex, clamp_coords(base + vec2<i32>(0, 1), size), 0);
    let c11 = textureLoad(tex, clamp_coords(base + vec2<i32>(1, 1), size), 0);

    let top = mix(c00, c10, frac.x);
    let bottom = mix(c01, c11, frac.x);
    return mix(top, bottom, frac.y);
}
