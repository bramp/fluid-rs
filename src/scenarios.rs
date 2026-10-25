//! Scenario presets and procedural obstacle generators (`MilkCoffee`, `RiverRocks`).
//!
//! Each scenario configures default physical constants (`SimParams`), visual display mode,
//! and initial solid obstacle masks uploaded to the GPU.

use crate::ping_pong::PingPongTexture;
use crate::uniforms::{DisplayMode, FLAG_3D_VIEW, SimParams};

/// Available simulation presets matching the visual targets in `DESIGN.md`, plus a blank
/// sandbox mode for building custom scenes with walls, sources, and drains.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ScenarioMode {
    /// High-resolution cream ribbons swirling and diffusing in dark espresso.
    MilkCoffee = 0,
    /// Laminar river inflow parting around solid boulders to shed a von Kármán vortex street.
    RiverRocks = 1,
    /// Two-phase Boussinesq buoyancy inside a slanted pint glass (the Boycott effect).
    Guinness = 2,
    /// Blank canvas for drawing custom walls, liquid sources (inlets), and drains (outlets).
    Sandbox = 3,
}

impl ScenarioMode {
    /// All scenario presets currently available in the UI dropdown.
    pub const ALL: [Self; 4] = [
        Self::MilkCoffee,
        Self::RiverRocks,
        Self::Guinness,
        Self::Sandbox,
    ];

    /// Human-readable label for the `egui` scenario selector.
    pub fn label(self) -> &'static str {
        match self {
            Self::MilkCoffee => "☕ 1. Milk in Coffee",
            Self::RiverRocks => "🪨 2. River with Rocks",
            Self::Guinness => "🍺 3. The Guinness Pour",
            Self::Sandbox => "🛠️ 4. Custom Sandbox (Build Your Own)",
        }
    }

    /// Short description shown right below the preset selector in the UI.
    pub fn summary(self) -> &'static str {
        match self {
            Self::MilkCoffee => {
                "Drag on the cup to pour & swirl steamed milk into dark espresso, or draw a continuous milk spout with the Source tool."
            }
            Self::RiverRocks => {
                "Water flows from the Left Source (green chevrons) past 3 boulders to the Right Drain (amber grate). Draw new rocks, dams, or extra sources!"
            }
            Self::Guinness => {
                "Nitrogen micro-bubbles rise away from the outward-sloping pint glass walls, triggering a downward wall cascade while the creamy head grows downward."
            }
            Self::Sandbox => {
                "Blank canvas: use 'Draw Wall', 'Draw Liquid Source', and 'Draw Drain' to build your own channels, fountains, or vortex chambers!"
            }
        }
    }

    /// Detailed educational tooltip explaining the physics of this scenario.
    pub fn tooltip(self) -> &'static str {
        match self {
            Self::MilkCoffee => {
                "Simulates pouring steamed milk into dark espresso: high-res MacCormack advection, vorticity confinement, mass-conserving Fickian diffusion, gentle thermal mug convection, and Beer-Lambert caramel/cream absorption."
            }
            Self::RiverRocks => {
                "Drives a river channel from a Left Inlet Source to a Right Outlet Drain past solid boulders. Boundary layer separation behind each rock sheds alternating eddies (a von Kármán vortex street)."
            }
            Self::Guinness => {
                "Coupled two-phase Boussinesq buoyancy inside a slanted tulip pint glass. Rising nitrogen micro-bubbles create a bubble-depleted dense layer along the outward-sloping walls that cascades downward while the core surges upward (the Boycott effect)."
            }
            Self::Sandbox => {
                "Starts with an empty tank so you can draw custom solid boundaries, directional liquid inlets, and outlets anywhere on the screen."
            }
        }
    }
}

/// Definition of a circular solid obstacle in normalized `[0.0, 1.0]` UV space.
struct CircularRock {
    center: [f32; 2],
    radius: f32,
}

/// Applies the selected `scenario` to `params`, clears `velocity`/`dye`/`pressure`, and uploads
/// the scenario's initial obstacle mask and seed state into the GPU textures.
pub fn apply_scenario(
    scenario: ScenarioMode,
    params: &mut SimParams,
    velocity: &PingPongTexture,
    dye: &PingPongTexture,
    pressure: &PingPongTexture,
    obstacles: &PingPongTexture,
    queue: &wgpu::Queue,
) -> DisplayMode {
    params.scenario_mode = scenario as u32;

    match scenario {
        ScenarioMode::MilkCoffee => {
            params.vorticity_strength = 22.0;
            params.velocity_dissipation = 0.996;
            params.dye_dissipation = 1.0;
            params.dye_diffusion = 0.04;
            params.inflow_velocity = 0.0;
            params.buoyancy_alpha = 0.0;
            params.buoyancy_beta = 0.0;
            params.ambient_density = 0.12;
            params.kinematic_viscosity = 0.02;
            params.foam_yield_viscosity = 0.0;
            params.bubble_slip_velocity = 0.0;
            params.hindered_settling_exp = 2.0;
            params.particle_count = 0;
            if obstacles.depth > 1 {
                upload_3d_coffee_mug(obstacles, queue);
            } else {
                obstacles.clear(queue, 16);
            }
            DisplayMode::Dye
        }
        ScenarioMode::RiverRocks => {
            params.vorticity_strength = 18.0;
            params.velocity_dissipation = 0.995;
            params.dye_dissipation = 0.9995;
            params.dye_diffusion = 0.008;
            params.inflow_velocity = 135.0;
            params.buoyancy_alpha = 0.0;
            params.buoyancy_beta = 0.0;
            params.ambient_density = 0.0;
            params.kinematic_viscosity = 0.015;
            params.foam_yield_viscosity = 0.0;
            params.bubble_slip_velocity = 0.0;
            params.hindered_settling_exp = 2.0;
            params.particle_count = 0;

            let rocks = [
                CircularRock {
                    center: [0.24, 0.50],
                    radius: 0.065,
                },
                CircularRock {
                    center: [0.58, 0.33],
                    radius: 0.052,
                },
                CircularRock {
                    center: [0.62, 0.68],
                    radius: 0.058,
                },
            ];
            let drag = (1.0 - params.velocity_dissipation).max(0.002);
            let p_head = drag * params.inflow_velocity * params.sim_size[0];
            upload_rocks_and_initial_river_state(
                velocity,
                pressure,
                obstacles,
                queue,
                &rocks,
                params.inflow_velocity,
                p_head,
            );
            if obstacles.depth > 1 || (params.use_f32_bilerp & FLAG_3D_VIEW) != 0 {
                DisplayMode::Dye
            } else {
                DisplayMode::RawDye
            }
        }
        ScenarioMode::Guinness => {
            params.vorticity_strength = 14.0;
            params.velocity_dissipation = 0.992;
            // 1.0 = 100% of bubble mass is conserved by the Finite-Volume Richardson-Zaki flux!
            params.dye_dissipation = 1.0;
            params.dye_diffusion = 0.006;
            params.inflow_velocity = 0.0;
            params.buoyancy_alpha = 1.75;
            params.buoyancy_beta = 2.60;
            params.ambient_density = 0.0;
            params.kinematic_viscosity = 0.03;
            params.foam_yield_viscosity = 0.85;
            params.bubble_slip_velocity = 0.085;
            params.hindered_settling_exp = 2.2;
            params.particle_count = 32_768;

            upload_guinness_pint_glass_and_initial_state(velocity, dye, obstacles, queue);
            DisplayMode::Guinness
        }
        ScenarioMode::Sandbox => {
            params.vorticity_strength = 18.0;
            params.velocity_dissipation = 0.996;
            params.dye_dissipation = 0.9995;
            params.dye_diffusion = 0.010;
            params.inflow_velocity = 135.0;
            params.buoyancy_alpha = 0.0;
            params.buoyancy_beta = 0.0;
            params.ambient_density = 0.0;
            params.kinematic_viscosity = 0.02;
            params.foam_yield_viscosity = 0.0;
            params.bubble_slip_velocity = 0.0;
            params.hindered_settling_exp = 2.0;
            params.particle_count = 0;
            obstacles.clear(queue, 16);
            DisplayMode::RawDye
        }
    }
}

/// Generates a 3D cylindrical coffee mug (`r <= 0.42`, `v in [0.08, 0.92]`) when `MilkCoffee` runs in 3D mode.
fn upload_3d_coffee_mug(obstacles: &PingPongTexture, queue: &wgpu::Queue) {
    let w = obstacles.width;
    let h = obstacles.height;
    let d = obstacles.depth;
    let aa = 1.8 / h.max(1) as f32;
    let mut obs_pixels = vec![[0.0f32; 4]; (w * h * d) as usize];

    for z in 0..d {
        let wz = (z as f32 + 0.5) / d as f32 - 0.5;
        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let ux = (x as f32 + 0.5) / w as f32 - 0.5;
                let radial_r = (ux * ux + wz * wz).sqrt();
                let dist_side = radial_r - 0.41;
                let dist_top = 0.06 - v;
                let dist_bot = v - 0.93;
                let signed_outside = dist_side.max(dist_top).max(dist_bot);
                if signed_outside > -aa {
                    let coverage = smoothstep(-aa, aa, signed_outside);
                    let dome = (1.0 - (signed_outside / 0.04).clamp(0.0, 1.0)).max(0.2);
                    obs_pixels[((z * h + y) * w + x) as usize] = [coverage, 0.0, 0.0, dome];
                }
            }
        }
    }

    let data: &[u8] = bytemuck::cast_slice(&obs_pixels);
    for tex in [&obstacles.read.texture, &obstacles.write.texture] {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 16),
                rows_per_image: Some(h),
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: d,
            },
        );
    }
}

/// Rasterizes circular boulders into `obstacles` and initializes `velocity` and `pressure`
/// to the steady-state pressure-driven channel flow ($p(x) = P_{\text{head}}(1 - x/W)$).
fn upload_rocks_and_initial_river_state(
    velocity: &PingPongTexture,
    pressure: &PingPongTexture,
    obstacles: &PingPongTexture,
    queue: &wgpu::Queue,
    rocks: &[CircularRock],
    inflow_velocity: f32,
    p_head: f32,
) {
    let w = obstacles.width;
    let h = obstacles.height;
    let d = obstacles.depth;
    let aspect = w as f32 / h.max(1) as f32;
    let total = (w * h * d) as usize;
    let mut obs_pixels = vec![[0.0f32; 4]; total];
    let mut vel_pixels = vec![[0.0f32; 4]; total];
    let mut p_pixels = vec![[0.0f32; 4]; total];

    let inlet_cols = (w / 32).max(2);
    let drain_cols = (w / 40).max(2);

    for z in 0..d {
        for y in 0..h {
            let v = (y as f32 + 0.5) / h as f32;
            let wall_taper = smoothstep(0.02, 0.10, v) * (1.0 - smoothstep(0.90, 0.98, v));
            for x in 0..w {
                let u = (x as f32 + 0.5) / w as f32;
                let idx = ((z * h + y) * w + x) as usize;

                let mut inside_rock = false;
                let aa_width = 1.5 / h.max(1) as f32;
                for rock in rocks {
                    let dx = (u - rock.center[0]) * aspect;
                    let dy = v - rock.center[1];
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist <= rock.radius + aa_width {
                        let coverage =
                            smoothstep(rock.radius + aa_width, rock.radius - aa_width, dist);
                        let norm_r = (dist / rock.radius.max(1e-5)).clamp(0.0, 1.0);
                        let dome_height = (1.0 - norm_r * norm_r).max(0.0).sqrt();
                        obs_pixels[idx] = [coverage, 0.0, 0.0, dome_height];
                        inside_rock = coverage > 0.5;
                        break;
                    }
                }

                if !inside_rock {
                    if x < inlet_cols && v > 0.06 && v < 0.94 {
                        obs_pixels[idx] = [0.0, 1.0, 1.0, 0.0];
                    } else if x >= w.saturating_sub(drain_cols) && v > 0.06 && v < 0.94 {
                        obs_pixels[idx] = [0.0, -1.0, 0.0, 0.0];
                    }

                    vel_pixels[idx] = [inflow_velocity * wall_taper, 0.0, 0.0, 1.0];
                    let p_linear =
                        p_head * (1.0 - (x as f32 / (w.saturating_sub(1).max(1) as f32)));
                    p_pixels[idx] = [p_linear, 0.0, 0.0, 1.0];
                }
            }
        }
    }

    for (ping_pong, data) in [
        (obstacles, bytemuck::cast_slice::<[f32; 4], u8>(&obs_pixels)),
        (velocity, bytemuck::cast_slice::<[f32; 4], u8>(&vel_pixels)),
        (pressure, bytemuck::cast_slice::<[f32; 4], u8>(&p_pixels)),
    ] {
        for tex in [&ping_pong.read.texture, &ping_pong.write.texture] {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(w * 16),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: d,
                },
            );
        }
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn pint_glass_half_width(v: f32) -> f32 {
    let t = ((0.92 - v) / 0.84).clamp(0.0, 1.0);
    let taper = 0.185 + (0.305 - 0.185) * smoothstep(0.0, 0.82, t);
    let tulip_lip = -0.012 * smoothstep(0.78, 1.0, t);
    taper + tulip_lip
}

/// Generates the curved tulip pint glass obstacle mask (2D slice or 3D volume of revolution)
/// and seeds the initial nitrogen bubble cloud for `ScenarioMode::Guinness`.
fn upload_guinness_pint_glass_and_initial_state(
    velocity: &PingPongTexture,
    dye: &PingPongTexture,
    obstacles: &PingPongTexture,
    queue: &wgpu::Queue,
) {
    let sim_w = obstacles.width;
    let sim_h = obstacles.height;
    let sim_d = obstacles.depth;
    let aa = 1.8 / sim_h.max(1) as f32;

    let sim_total = (sim_w * sim_h * sim_d) as usize;
    let mut obs_pixels = vec![[0.0f32; 4]; sim_total];
    let mut vel_pixels = vec![[0.0f32; 4]; sim_total];

    for z in 0..sim_d {
        let w_coord = if sim_d > 1 {
            (z as f32 + 0.5) / sim_d as f32 - 0.5
        } else {
            0.0
        };
        for y in 0..sim_h {
            let v = (y as f32 + 0.5) / sim_h as f32;
            let half_w = pint_glass_half_width(v);
            for x in 0..sim_w {
                let u = (x as f32 + 0.5) / sim_w as f32;
                let idx = ((z * sim_h + y) * sim_w + x) as usize;
                let dx = u - 0.5;
                let radial_r = (dx * dx + w_coord * w_coord).sqrt();

                let dist_side = radial_r - half_w;
                let dist_top = 0.065 - v;
                let dist_bot = v - 0.92;
                let signed_outside = dist_side.max(dist_top).max(dist_bot);

                if signed_outside > -aa {
                    let coverage = smoothstep(-aa, aa, signed_outside);
                    let dome = (1.0 - (signed_outside / 0.04).clamp(0.0, 1.0)).max(0.2);
                    obs_pixels[idx] = [coverage, 0.0, 0.0, dome];
                } else {
                    vel_pixels[idx] = [0.0, 0.0, 0.0, 1.0];
                }
            }
        }
    }

    for (ping_pong, data) in [
        (obstacles, bytemuck::cast_slice::<[f32; 4], u8>(&obs_pixels)),
        (velocity, bytemuck::cast_slice::<[f32; 4], u8>(&vel_pixels)),
    ] {
        for tex in [&ping_pong.read.texture, &ping_pong.write.texture] {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(sim_w * 16),
                    rows_per_image: Some(sim_h),
                },
                wgpu::Extent3d {
                    width: sim_w,
                    height: sim_h,
                    depth_or_array_layers: sim_d,
                },
            );
        }
    }

    let dye_w = dye.width;
    let dye_h = dye.height;
    let dye_d = dye.depth;
    let mut dye_pixels = vec![[0.0f32; 4]; (dye_w * dye_h * dye_d) as usize];

    for z in 0..dye_d {
        let w_coord = if dye_d > 1 {
            (z as f32 + 0.5) / dye_d as f32 - 0.5
        } else {
            0.0
        };
        for y in 0..dye_h {
            let v = (y as f32 + 0.5) / dye_h as f32;
            let half_w = pint_glass_half_width(v);
            for x in 0..dye_w {
                let u = (x as f32 + 0.5) / dye_w as f32;
                let dx = u - 0.5;
                let radial_r = (dx * dx + w_coord * w_coord).sqrt();
                if (0.065..=0.92).contains(&v) && radial_r <= half_w {
                    let r_norm = radial_r / half_w.max(1e-4);
                    let pour_turbulence = 0.42
                        + 0.08
                            * (u * 37.0 + v * 29.0 + w_coord * 23.0).sin()
                            * (v * 53.0 - r_norm * 19.0).cos();
                    let initial_phi = pour_turbulence * smoothstep(0.92, 0.88, v);
                    dye_pixels[((z * dye_h + y) * dye_w + x) as usize] =
                        [0.0, 0.0, 0.0, initial_phi];
                }
            }
        }
    }

    let dye_bytes: &[u8] = bytemuck::cast_slice(&dye_pixels);
    for tex in [&dye.read.texture, &dye.write.texture] {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            dye_bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(dye_w * 16),
                rows_per_image: Some(dye_h),
            },
            wgpu::Extent3d {
                width: dye_w,
                height: dye_h,
                depth_or_array_layers: dye_d,
            },
        );
    }
}
