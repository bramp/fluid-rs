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

    sim_depth: f32,
    inv_sim_depth: f32,
    dye_depth: f32,
    inv_dye_depth: f32,

    camera_yaw: f32,
    camera_pitch: f32,
    camera_distance: f32,
    splat_pos_z: f32,
};

// Returns `true` if the physics grid has multiple Z slices (`sim_depth > 1`).
fn is_3d_mode() -> bool {
    return params.sim_depth > 1.5;
}

// Returns `true` if the 3D Orbit Camera & 3D Volumetric/Surface Renderer are active.
// Note: In 3D `RiverRocks` mode, the shallow river runs fast 2.5D horizontal physics (`sim_depth == 1`)
// while rendering in 3D (`is_3d_view() == true`)!
fn is_3d_view() -> bool {
    return (params.use_f32_bilerp & 4u) != 0u || params.sim_depth > 1.5;
}

fn sim_dims() -> vec3<f32> {
    return vec3<f32>(params.sim_size.x, params.sim_size.y, params.sim_depth);
}

fn inv_sim_dims() -> vec3<f32> {
    return vec3<f32>(params.inv_sim_size.x, params.inv_sim_size.y, params.inv_sim_depth);
}

fn dye_dims() -> vec3<f32> {
    return vec3<f32>(params.dye_size.x, params.dye_size.y, params.dye_depth);
}

fn inv_dye_dims() -> vec3<f32> {
    return vec3<f32>(params.inv_dye_size.x, params.inv_dye_size.y, params.inv_dye_depth);
}

// Returns `true` if on-screen Source and Drain visual overlays are enabled (Bit 1 of `use_f32_bilerp`).
fn show_boundary_markers() -> bool {
    return (params.use_f32_bilerp & 2u) != 0u;
}

// ============================================================================
// Obstacle & Boundary Voxel Channel Accessors (`obs: vec4<f32>`)
// ============================================================================
// Each voxel in `obstacles` (`Rgba32Float`) encodes solid boundaries, sources, and drains:
// - `obs.x`: Solid wall / boulder coverage in `[0.0, 1.0]` (`> 0.5` is solid no-slip).
// - `obs.y`: Boundary emitter type (`> 0.25` = Liquid/Dye Source, `< -0.25` = Liquid Drain, `0.0` = Wall/Open).
// - `obs.zw`: For Sources (`obs.y > 0.25`), the 2D unit spray direction `(dir_x, dir_y)`.
// - `obs.w`: For Solid Walls/Rocks (`obs.x > 0.0`), the normalized 3D dome heightfield in `[0.0, 1.0]`.

// Returns solid wall coverage in `[0.0, 1.0]`.
fn obs_wall_coverage(obs: vec4<f32>) -> f32 {
    return obs.x;
}

// Returns the 3D boulder / wall dome height in `[0.0, 1.0]`.
fn obs_dome_height(obs: vec4<f32>) -> f32 {
    return obs.w;
}

// Returns the 2D unit spray direction `(dir_x, dir_y)` of a painted Liquid Source.
fn obs_source_dir(obs: vec4<f32>) -> vec2<f32> {
    return select(vec2<f32>(1.0, 0.0), normalize(obs.zw), length(obs.zw) > 0.1);
}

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
fn texel_to_uv(coords: vec2<i32>, inv_size: vec2<f32>) -> vec2<f32> {
    return (vec2<f32>(coords) + 0.5) * inv_size;
}

// Converts 3D integer voxel coordinates `(i, j, k)` to normalized voxel-center UVW in `[0.0, 1.0]^3`.
fn texel_to_uvw(coords: vec3<i32>, inv_size: vec3<f32>) -> vec3<f32> {
    return (vec3<f32>(coords) + 0.5) * inv_size;
}

// Clamps 2D integer texel coordinates to valid grid bounds `[0, size - 1]`.
fn clamp_coords(coords: vec2<i32>, size: vec2<f32>) -> vec2<i32> {
    return clamp(coords, vec2<i32>(0), vec2<i32>(size) - vec2<i32>(1));
}

// Clamps 3D integer voxel coordinates to valid grid bounds `[0, size - 1]`.
fn clamp_coords_3d(coords: vec3<i32>, size: vec3<f32>) -> vec3<i32> {
    return clamp(coords, vec3<i32>(0), max(vec3<i32>(size) - vec3<i32>(1), vec3<i32>(0)));
}

// Performs trilinear (or 2D bilinear when `size.z <= 1.5`) interpolation of `tex` at normalized
// `uvw` in `[0.0, 1.0]^3` using `textureLoad`.
fn trilerp(tex: texture_3d<f32>, uvw: vec3<f32>, size: vec3<f32>) -> vec4<f32> {
    let pos = clamp(uvw * size - 0.5, vec3<f32>(0.0), max(size - 1.0001, vec3<f32>(0.0)));
    let base = vec3<i32>(floor(pos));
    var frac = pos - vec3<f32>(base);
    if (params.use_f32_bilerp & 1u) == 0u {
        frac = floor(frac * 256.0) / 256.0;
    }

    if size.z <= 1.5 {
        let c00 = textureLoad(tex, clamp_coords_3d(vec3<i32>(base.x + 0, base.y + 0, 0), size), 0);
        let c10 = textureLoad(tex, clamp_coords_3d(vec3<i32>(base.x + 1, base.y + 0, 0), size), 0);
        let c01 = textureLoad(tex, clamp_coords_3d(vec3<i32>(base.x + 0, base.y + 1, 0), size), 0);
        let c11 = textureLoad(tex, clamp_coords_3d(vec3<i32>(base.x + 1, base.y + 1, 0), size), 0);
        return mix(mix(c00, c10, frac.x), mix(c01, c11, frac.x), frac.y);
    }

    let c000 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(0, 0, 0), size), 0);
    let c100 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(1, 0, 0), size), 0);
    let c010 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(0, 1, 0), size), 0);
    let c110 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(1, 1, 0), size), 0);

    let c001 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(0, 0, 1), size), 0);
    let c101 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(1, 0, 1), size), 0);
    let c011 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(0, 1, 1), size), 0);
    let c111 = textureLoad(tex, clamp_coords_3d(base + vec3<i32>(1, 1, 1), size), 0);

    let slice0 = mix(mix(c000, c100, frac.x), mix(c010, c110, frac.x), frac.y);
    let slice1 = mix(mix(c001, c101, frac.x), mix(c011, c111, frac.x), frac.y);
    return mix(slice0, slice1, frac.z);
}

// 2D convenience wrapper that samples slice `z = 0.5` of a `texture_3d<f32>`.
fn bilerp(tex: texture_3d<f32>, uv: vec2<f32>, size: vec2<f32>) -> vec4<f32> {
    let z_dim = select(params.sim_depth, params.dye_depth, abs(size.x - params.dye_size.x) < 0.5);
    return trilerp(tex, vec3<f32>(uv, 0.5), vec3<f32>(size, z_dim));
}
