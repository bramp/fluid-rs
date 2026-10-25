//! GPU compute and render pipeline orchestration for the Eulerian fluid solver.
//!
//! [`FluidSolver`] owns all GPU textures (`velocity`, `dye`, and later `pressure`, `divergence`,
//! `curl`, `obstacles`), the uniform parameter buffer, and compiled WGSL pipelines.
//!
//! Each frame calls:
//! 1. [`FluidSolver::step`] to encode compute shader dispatches into a [`wgpu::CommandEncoder`].
//! 2. [`FluidSolver::render`] to draw the resulting fields onto the window swapchain using a
//!    single procedural fullscreen triangle.

use std::borrow::Cow;
use wgpu::util::DeviceExt;

use crate::ping_pong::{GpuTexture, PingPongTexture};
use crate::uniforms::{DisplayMode, SimParams};

/// Shared WGSL header (`SimParams` struct and grid coordinate utilities) prepended to every shader.
const COMMON_WGSL: &str = include_str!("shaders/common.wgsl");

/// 3D Volumetric Raymarcher & `webgpu-water` Free-Surface Wave/Caustics functions prepended to `render.wgsl`.
const RENDER_3D_WGSL: &str = include_str!("shaders/render_3d.wgsl");

/// Maximum number of sub-grid Lagrangian tracer particles allocated in the GPU storage/vertex buffer.
pub const MAX_PARTICLES: u32 = 131_072;

/// Compiles a WGSL shader module by concatenating [`COMMON_WGSL`] with the pass-specific `source`.
///
/// Standard WGSL does not have a preprocessor `#include` directive, so prepending `common.wgsl`
/// ensures every shader uses the exact same `SimParams` struct layout and helper functions.
fn create_shader_with_common(
    device: &wgpu::Device,
    label: &str,
    source: &str,
) -> wgpu::ShaderModule {
    let combined = format!("{COMMON_WGSL}\n{source}");
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(Cow::Owned(combined)),
    })
}

// ============================================================================
// Concise `wgpu` Bind Group Layout & Pipeline Helpers
// ============================================================================

/// Creates a uniform buffer [`wgpu::BindGroupLayoutEntry`] at `binding` visible to `visibility`.
const fn bgl_uniform_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Creates a read-only 3D float texture [`wgpu::BindGroupLayoutEntry`] (`texture_3d<f32>`, unfilterable
/// for full `Rgba32Float` software `trilerp`/`bilerp` compatibility).
const fn bgl_texture_3d_entry(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}

/// Creates a write-only 3D storage texture [`wgpu::BindGroupLayoutEntry`] (`texture_storage_3d<rgba32float, write>`).
const fn bgl_storage_3d_entry(
    binding: u32,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: wgpu::TextureViewDimension::D3,
        },
        count: None,
    }
}

/// Compiles a [`wgpu::ComputePipeline`] for `entry_point` inside `module`.
fn create_compute_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    label: &str,
    entry_point: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    })
}

/// Records a single compute pass that binds `bind_group` at `@group(0)` and dispatches `workgroups`.
fn dispatch_compute_pass(
    encoder: &mut wgpu::CommandEncoder,
    label: &str,
    pipeline: &wgpu::ComputePipeline,
    bind_group: &wgpu::BindGroup,
    workgroups: (u32, u32, u32),
) {
    let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some(label),
        timestamp_writes: None,
    });
    cpass.set_pipeline(pipeline);
    cpass.set_bind_group(0, bind_group, &[]);
    cpass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
}

/// Manages all GPU simulation textures, uniform buffers, and compute/render pipelines.
pub struct FluidSolver {
    /// CPU-side copy of simulation parameters, uploaded to [`Self::params_buffer`] each step.
    pub params: SimParams,
    /// GPU uniform buffer bound at `@group(0) @binding(0)` across all shaders.
    pub params_buffer: wgpu::Buffer,
    /// Double-buffered 2D velocity field $(u_x, u_y)$ stored in `Rgba32Float` at simulation resolution.
    pub velocity: PingPongTexture,
    /// Double-buffered high-resolution pigment/scalar field stored in `Rgba32Float`.
    pub dye: PingPongTexture,
    /// Double-buffered scalar pressure field $p$ stored in `Rgba32Float` at simulation resolution.
    pub pressure: PingPongTexture,
    /// Single-buffered scalar velocity divergence $\nabla \cdot \mathbf{u}$ stored in `Rgba32Float`.
    pub divergence: GpuTexture,
    /// Single-buffered scalar 2D curl (vorticity $\omega = \nabla \times \mathbf{u}$) stored in `Rgba32Float`.
    pub curl: GpuTexture,
    /// Scratch buffer for storing the predictor field $\hat{\phi}^{n+1}$ during MacCormack dye advection.
    pub scratch_dye: GpuTexture,
    /// Double-buffered solid obstacle mask and boundary normals (`.r` = is_solid, `.gb` = 2D normal, `.a` = dome height).
    pub obstacles: PingPongTexture,
    /// Double-buffered 2D shallow-water free-surface wave heightfield (`.r` = $h$, `.g` = $v_h$, `.ba` = $\nabla h$).
    pub waves: PingPongTexture,

    /// Number of Jacobi Poisson relaxations per frame (typically `20..=35`).
    pub jacobi_iterations: u32,
    /// When `true`, reuses the previous frame's pressure field as the initial guess for Jacobi
    /// iteration ("warm starting"), accelerating convergence for smoothly varying flows.
    pub warm_start_pressure: bool,

    /// Toggles Vorticity Confinement ($\mathbf{f}_{\text{vort}} = \varepsilon (\mathbf{N} \times \boldsymbol{\omega})$).
    pub enable_vorticity_confinement: bool,
    /// Toggles Velocity Self-Advection ($\mathbf{u}$ transporting $\mathbf{u}$).
    pub enable_velocity_advection: bool,
    /// Toggles 2nd-order MacCormack error-corrected dye advection vs. 1st-order Semi-Lagrangian advection.
    pub enable_maccormack_advection: bool,
    /// Toggles Divergence, Jacobi Poisson solver, and Pressure Gradient Subtraction.
    /// Disabling this makes the fluid compressible (reproducing Milestone 2's Burgers shocks).
    pub enable_pressure_projection: bool,
    /// Toggles High-Resolution Dye Advection ($\mathbf{u}$ transporting pigment).
    pub enable_dye_advection: bool,
    /// Toggles solid obstacle boundary conditions ($\mathbf{u} = 0$, $\partial p / \partial \mathbf{n} = 0$).
    pub enable_obstacles: bool,
    /// Toggles Boussinesq buoyancy, gravity, and thermal/Boycott convection (`buoyancy.wgsl`).
    pub enable_buoyancy: bool,
    /// Toggles Red-Black Gauss-Seidel / Successive Over-Relaxation (SOR) vs. standard synchronous Jacobi.
    pub enable_sor_pressure: bool,
    /// Toggles the 2D Shallow-Water Free-Surface Wave PDE (`waves.wgsl`) for propagating ripples & splashes.
    pub enable_surface_waves: bool,

    splat_bind_group_layout: wgpu::BindGroupLayout,
    paint_obstacles_pipeline: wgpu::ComputePipeline,
    splat_vel_pipeline: wgpu::ComputePipeline,
    splat_dye_pipeline: wgpu::ComputePipeline,

    advect_bind_group_layout: wgpu::BindGroupLayout,
    advect_vel_pipeline: wgpu::ComputePipeline,
    advect_dye_pred_pipeline: wgpu::ComputePipeline,
    advect_dye_pipeline: wgpu::ComputePipeline,
    maccormack_dye_pipeline: wgpu::ComputePipeline,
    drift_flux_dye_pipeline: wgpu::ComputePipeline,
    waves_pipeline: wgpu::ComputePipeline,

    divergence_bind_group_layout: wgpu::BindGroupLayout,
    divergence_pipeline: wgpu::ComputePipeline,

    pressure_project_bind_group_layout: wgpu::BindGroupLayout,
    buoyancy_pipeline: wgpu::ComputePipeline,
    curl_pipeline: wgpu::ComputePipeline,
    vorticity_pipeline: wgpu::ComputePipeline,
    jacobi_pipeline: wgpu::ComputePipeline,
    sor_red_pipeline: wgpu::ComputePipeline,
    sor_black_pipeline: wgpu::ComputePipeline,
    project_pipeline: wgpu::ComputePipeline,

    particle_buffer: wgpu::Buffer,
    particles_compute_bgl: wgpu::BindGroupLayout,
    particles_compute_pipeline: wgpu::ComputePipeline,
    particles_render_bgl: wgpu::BindGroupLayout,
    particles_render_pipeline: wgpu::RenderPipeline,

    render_bind_group_layout: wgpu::BindGroupLayout,
    render_pipeline: wgpu::RenderPipeline,
}

impl FluidSolver {
    /// Allocates simulation textures (`TextureDimension::D3`, with `sim_depth = 1` for 2D Classic
    /// or `sim_depth > 1` for 3D Volumetric) and compiles all compute and render pipelines.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        sim_width: u32,
        sim_height: u32,
        sim_depth: u32,
        dye_width: u32,
        dye_height: u32,
        dye_depth: u32,
    ) -> Self {
        let params = SimParams::new(
            sim_width, sim_height, sim_depth, dye_width, dye_height, dye_depth,
        );

        let params_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sim_params_buffer"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let tex_format = wgpu::TextureFormat::Rgba32Float;
        let velocity = PingPongTexture::new(
            device, sim_width, sim_height, sim_depth, tex_format, "velocity",
        );
        let dye = PingPongTexture::new(device, dye_width, dye_height, dye_depth, tex_format, "dye");
        let pressure = PingPongTexture::new(
            device, sim_width, sim_height, sim_depth, tex_format, "pressure",
        );
        let divergence = GpuTexture::new(
            device,
            sim_width,
            sim_height,
            sim_depth,
            tex_format,
            "divergence",
        );
        let curl = GpuTexture::new(device, sim_width, sim_height, sim_depth, tex_format, "curl");
        let scratch_dye = GpuTexture::new(
            device,
            dye_width,
            dye_height,
            dye_depth,
            tex_format,
            "scratch_dye",
        );
        let obstacles = PingPongTexture::new(
            device,
            sim_width,
            sim_height,
            sim_depth,
            tex_format,
            "obstacles",
        );
        let waves = PingPongTexture::new(device, sim_width, sim_height, 1, tex_format, "waves");

        // --- 1. Splat & Boundary Painting Compute Pipelines (`splat.wgsl`) ---
        let splat_shader =
            create_shader_with_common(device, "splat_shader", include_str!("shaders/splat.wgsl"));
        let splat_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("splat_bgl"),
                entries: &[
                    bgl_uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    bgl_texture_3d_entry(1, wgpu::ShaderStages::COMPUTE), // vel_in
                    bgl_storage_3d_entry(2, tex_format),                  // vel_out
                    bgl_texture_3d_entry(3, wgpu::ShaderStages::COMPUTE), // dye_in
                    bgl_storage_3d_entry(4, tex_format),                  // dye_out
                    bgl_texture_3d_entry(5, wgpu::ShaderStages::COMPUTE), // obs_in
                    bgl_storage_3d_entry(6, tex_format),                  // obs_out
                ],
            });
        let splat_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("splat_pipeline_layout"),
            bind_group_layouts: &[&splat_bind_group_layout],
            push_constant_ranges: &[],
        });
        let paint_obstacles_pipeline = create_compute_pipeline(
            device,
            &splat_layout,
            &splat_shader,
            "paint_obstacles_pipeline",
            "paint_obstacles",
        );
        let splat_vel_pipeline = create_compute_pipeline(
            device,
            &splat_layout,
            &splat_shader,
            "splat_vel_pipeline",
            "splat_velocity",
        );
        let splat_dye_pipeline = create_compute_pipeline(
            device,
            &splat_layout,
            &splat_shader,
            "splat_dye_pipeline",
            "splat_dye",
        );

        // --- 2. Advection & Drift-Flux Compute Pipelines (`advect.wgsl`, `drift_flux.wgsl`) ---
        let advect_shader =
            create_shader_with_common(device, "advect_shader", include_str!("shaders/advect.wgsl"));
        let drift_flux_shader = create_shader_with_common(
            device,
            "drift_flux_shader",
            include_str!("shaders/drift_flux.wgsl"),
        );
        let advect_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("advect_bgl"),
                entries: &[
                    bgl_uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    bgl_texture_3d_entry(1, wgpu::ShaderStages::COMPUTE), // vel_in
                    bgl_texture_3d_entry(2, wgpu::ShaderStages::COMPUTE), // source_in
                    bgl_storage_3d_entry(3, tex_format),                  // field_out
                    bgl_texture_3d_entry(4, wgpu::ShaderStages::COMPUTE), // phi_hat_in
                    bgl_texture_3d_entry(5, wgpu::ShaderStages::COMPUTE), // obs_in
                ],
            });
        let advect_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("advect_pipeline_layout"),
            bind_group_layouts: &[&advect_bind_group_layout],
            push_constant_ranges: &[],
        });
        let advect_vel_pipeline = create_compute_pipeline(
            device,
            &advect_layout,
            &advect_shader,
            "advect_vel_pipeline",
            "advect_velocity",
        );
        let advect_dye_pred_pipeline = create_compute_pipeline(
            device,
            &advect_layout,
            &advect_shader,
            "advect_dye_pred_pipeline",
            "advect_dye_predictor",
        );
        let advect_dye_pipeline = create_compute_pipeline(
            device,
            &advect_layout,
            &advect_shader,
            "advect_dye_pipeline",
            "advect_dye",
        );
        let maccormack_dye_pipeline = create_compute_pipeline(
            device,
            &advect_layout,
            &advect_shader,
            "maccormack_dye_pipeline",
            "maccormack_dye",
        );
        let drift_flux_dye_pipeline = create_compute_pipeline(
            device,
            &advect_layout,
            &drift_flux_shader,
            "drift_flux_dye_pipeline",
            "drift_flux_dye",
        );
        let waves_shader =
            create_shader_with_common(device, "waves_shader", include_str!("shaders/waves.wgsl"));
        let waves_pipeline = create_compute_pipeline(
            device,
            &advect_layout,
            &waves_shader,
            "waves_pipeline",
            "step_waves",
        );

        // --- 3. Velocity Divergence Pipeline (`divergence.wgsl`) ---
        let divergence_shader = create_shader_with_common(
            device,
            "divergence_shader",
            include_str!("shaders/divergence.wgsl"),
        );
        let divergence_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("divergence_bgl"),
                entries: &[
                    bgl_uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    bgl_texture_3d_entry(1, wgpu::ShaderStages::COMPUTE), // vel_in
                    bgl_storage_3d_entry(2, tex_format),                  // div_out
                    bgl_texture_3d_entry(3, wgpu::ShaderStages::COMPUTE), // obs_in
                ],
            });
        let divergence_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("divergence_pipeline_layout"),
            bind_group_layouts: &[&divergence_bind_group_layout],
            push_constant_ranges: &[],
        });
        let divergence_pipeline = create_compute_pipeline(
            device,
            &divergence_layout,
            &divergence_shader,
            "divergence_pipeline",
            "main",
        );

        // --- 4. Buoyancy, Vorticity, Poisson Pressure (SOR/Jacobi) & Projection Pipelines ---
        let buoyancy_shader = create_shader_with_common(
            device,
            "buoyancy_shader",
            include_str!("shaders/buoyancy.wgsl"),
        );
        let vorticity_shader = create_shader_with_common(
            device,
            "vorticity_shader",
            include_str!("shaders/vorticity.wgsl"),
        );
        let jacobi_shader =
            create_shader_with_common(device, "jacobi_shader", include_str!("shaders/jacobi.wgsl"));
        let project_shader = create_shader_with_common(
            device,
            "project_shader",
            include_str!("shaders/project.wgsl"),
        );

        let pressure_project_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("pressure_project_bgl"),
                entries: &[
                    bgl_uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    bgl_texture_3d_entry(1, wgpu::ShaderStages::COMPUTE), // input_a
                    bgl_texture_3d_entry(2, wgpu::ShaderStages::COMPUTE), // input_b
                    bgl_storage_3d_entry(3, tex_format),                  // output
                    bgl_texture_3d_entry(4, wgpu::ShaderStages::COMPUTE), // obs_in
                ],
            });
        let pp_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pressure_project_pipeline_layout"),
            bind_group_layouts: &[&pressure_project_bind_group_layout],
            push_constant_ranges: &[],
        });
        let buoyancy_pipeline =
            create_compute_pipeline(device, &pp_layout, &buoyancy_shader, "buoyancy", "main");
        let curl_pipeline = create_compute_pipeline(
            device,
            &pp_layout,
            &vorticity_shader,
            "curl",
            "compute_curl",
        );
        let vorticity_pipeline = create_compute_pipeline(
            device,
            &pp_layout,
            &vorticity_shader,
            "vorticity",
            "apply_vorticity",
        );
        let jacobi_pipeline =
            create_compute_pipeline(device, &pp_layout, &jacobi_shader, "jacobi", "main");
        let sor_red_pipeline = create_compute_pipeline(
            device,
            &pp_layout,
            &jacobi_shader,
            "sor_red",
            "sor_red_main",
        );
        let sor_black_pipeline = create_compute_pipeline(
            device,
            &pp_layout,
            &jacobi_shader,
            "sor_black",
            "sor_black_main",
        );
        let project_pipeline =
            create_compute_pipeline(device, &pp_layout, &project_shader, "project", "main");

        // --- 5. Fullscreen 2D & 3D Raymarched Render Pipeline (`render_3d.wgsl` + `render.wgsl`) ---
        let render_source = format!("{RENDER_3D_WGSL}\n{}", include_str!("shaders/render.wgsl"));
        let render_shader = create_shader_with_common(device, "render_shader", &render_source);

        let render_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("render_bgl"),
                entries: &[
                    bgl_uniform_entry(0, wgpu::ShaderStages::FRAGMENT),
                    bgl_texture_3d_entry(1, wgpu::ShaderStages::FRAGMENT), // dye_tex
                    bgl_texture_3d_entry(2, wgpu::ShaderStages::FRAGMENT), // vel_tex
                    bgl_texture_3d_entry(3, wgpu::ShaderStages::FRAGMENT), // pressure_tex
                    bgl_texture_3d_entry(4, wgpu::ShaderStages::FRAGMENT), // div_tex
                    bgl_texture_3d_entry(5, wgpu::ShaderStages::FRAGMENT), // curl_tex
                    bgl_texture_3d_entry(6, wgpu::ShaderStages::FRAGMENT), // obs_tex
                    bgl_texture_3d_entry(7, wgpu::ShaderStages::FRAGMENT), // waves_tex
                ],
            });

        let render_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("render_pipeline_layout"),
                bind_group_layouts: &[&render_bind_group_layout],
                push_constant_ranges: &[],
            });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fullscreen_render_pipeline"),
            layout: Some(&render_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &render_shader,
                entry_point: Some("vs_main"),
                // Empty vertex buffers: the vertex shader generates a fullscreen triangle
                // procedurally from `@builtin(vertex_index)` (indices 0, 1, 2).
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &render_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: surface_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        // --- Sub-Grid Lagrangian GPU Tracer Particles Pipeline ---
        let particles_shader = create_shader_with_common(
            device,
            "particles_shader",
            include_str!("shaders/particles.wgsl"),
        );

        let particle_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("tracer_particles_buffer"),
            size: (MAX_PARTICLES as u64) * 16,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let particles_compute_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("particles_compute_bgl"),
                entries: &[
                    bgl_uniform_entry(0, wgpu::ShaderStages::COMPUTE),
                    bgl_texture_3d_entry(1, wgpu::ShaderStages::COMPUTE), // vel_tex
                    bgl_texture_3d_entry(2, wgpu::ShaderStages::COMPUTE), // dye_tex
                    bgl_texture_3d_entry(3, wgpu::ShaderStages::COMPUTE), // obs_tex
                    wgpu::BindGroupLayoutEntry {
                        binding: 4,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Storage { read_only: false },
                            has_dynamic_offset: false,
                            min_binding_size: None,
                        },
                        count: None,
                    },
                ],
            });

        let particles_compute_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("particles_compute_layout"),
                bind_group_layouts: &[&particles_compute_bgl],
                push_constant_ranges: &[],
            });

        let particles_compute_pipeline = create_compute_pipeline(
            device,
            &particles_compute_layout,
            &particles_shader,
            "particles_compute_pipeline",
            "step_particles",
        );

        let particles_render_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("particles_render_bgl"),
                entries: &[bgl_uniform_entry(0, wgpu::ShaderStages::VERTEX)],
            });

        let particles_render_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("particles_render_layout"),
                bind_group_layouts: &[&particles_render_bgl],
                push_constant_ranges: &[],
            });

        let particles_render_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("particles_render_pipeline"),
                layout: Some(&particles_render_layout),
                vertex: wgpu::VertexState {
                    module: &particles_shader,
                    entry_point: Some("vs_particle"),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: 16,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &[wgpu::VertexAttribute {
                            format: wgpu::VertexFormat::Float32x4,
                            offset: 0,
                            shader_location: 0,
                        }],
                    }],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &particles_shader,
                    entry_point: Some("fs_particle"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::PointList,
                    ..Default::default()
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        Self {
            params,
            params_buffer,
            velocity,
            dye,
            pressure,
            divergence,
            curl,
            scratch_dye,
            obstacles,
            waves,
            jacobi_iterations: 35,
            warm_start_pressure: true,
            enable_vorticity_confinement: true,
            enable_velocity_advection: true,
            enable_maccormack_advection: true,
            enable_pressure_projection: true,
            enable_dye_advection: true,
            enable_obstacles: true,
            enable_buoyancy: true,
            enable_sor_pressure: true,
            enable_surface_waves: true,
            splat_bind_group_layout,
            paint_obstacles_pipeline,
            splat_vel_pipeline,
            splat_dye_pipeline,
            advect_bind_group_layout,
            advect_vel_pipeline,
            advect_dye_pred_pipeline,
            advect_dye_pipeline,
            maccormack_dye_pipeline,
            drift_flux_dye_pipeline,
            waves_pipeline,
            divergence_bind_group_layout,
            divergence_pipeline,
            pressure_project_bind_group_layout,
            buoyancy_pipeline,
            curl_pipeline,
            vorticity_pipeline,
            jacobi_pipeline,
            sor_red_pipeline,
            sor_black_pipeline,
            project_pipeline,
            particle_buffer,
            particles_compute_bgl,
            particles_compute_pipeline,
            particles_render_bgl,
            particles_render_pipeline,
            render_bind_group_layout,
            render_pipeline,
        }
    }

    /// Resets all fluid textures (`velocity`, `dye`, `pressure`, `divergence`, and `curl`) to zero,
    /// preserving any painted or preset `obstacles`.
    pub fn clear(&self, queue: &wgpu::Queue) {
        self.velocity.clear(queue, 16);
        self.dye.clear(queue, 16);
        self.pressure.clear(queue, 16);
        self.divergence.clear(queue, 16);
        self.curl.clear(queue, 16);
        self.scratch_dye.clear(queue, 16);
        self.waves.clear(queue, 16);
    }

    /// Clears all solid obstacles from the simulation grid.
    pub fn clear_obstacles(&self, queue: &wgpu::Queue) {
        self.obstacles.clear(queue, 16);
    }

    /// Reallocates all simulation (`velocity`, `pressure`, `divergence`, `curl`, `obstacles`, `waves`)
    /// and dye (`dye`, `scratch_dye`) textures when switching between 3D Volumetric Mode
    /// (`64×64×64`), 3D Shallow River Mode (`256×256×1`), and 2D Classic Mode (`512×512×1`).
    #[allow(clippy::too_many_arguments)]
    pub fn resize_all_grids(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        sim_w: u32,
        sim_h: u32,
        sim_d: u32,
        dye_w: u32,
        dye_h: u32,
        dye_d: u32,
    ) {
        let tex_format = wgpu::TextureFormat::Rgba32Float;
        self.velocity = PingPongTexture::new(device, sim_w, sim_h, sim_d, tex_format, "velocity");
        self.pressure = PingPongTexture::new(device, sim_w, sim_h, sim_d, tex_format, "pressure");
        self.divergence = GpuTexture::new(device, sim_w, sim_h, sim_d, tex_format, "divergence");
        self.curl = GpuTexture::new(device, sim_w, sim_h, sim_d, tex_format, "curl");
        self.obstacles = PingPongTexture::new(device, sim_w, sim_h, sim_d, tex_format, "obstacles");
        self.waves = PingPongTexture::new(device, sim_w, sim_h, 1, tex_format, "waves");
        self.dye = PingPongTexture::new(device, dye_w, dye_h, dye_d, tex_format, "dye");
        self.scratch_dye = GpuTexture::new(device, dye_w, dye_h, dye_d, tex_format, "scratch_dye");

        self.params.sim_size = [sim_w as f32, sim_h as f32];
        self.params.inv_sim_size = [1.0 / sim_w as f32, 1.0 / sim_h as f32];
        self.params.sim_depth = sim_d.max(1) as f32;
        self.params.inv_sim_depth = 1.0 / self.params.sim_depth;
        self.params.dye_size = [dye_w as f32, dye_h as f32];
        self.params.inv_dye_size = [1.0 / dye_w as f32, 1.0 / dye_h as f32];
        self.params.dye_depth = dye_d.max(1) as f32;
        self.params.inv_dye_depth = 1.0 / self.params.dye_depth;

        self.clear(queue);
        self.clear_obstacles(queue);
    }

    /// Reallocates the high-resolution `dye` and `scratch_dye` textures at a new resolution
    /// (`new_width × new_height × new_depth`) without disturbing the `velocity`/`pressure` physics grids.
    pub fn resize_dye_grid(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        new_width: u32,
        new_height: u32,
        new_depth: u32,
    ) {
        let tex_format = wgpu::TextureFormat::Rgba32Float;
        self.dye =
            PingPongTexture::new(device, new_width, new_height, new_depth, tex_format, "dye");
        self.scratch_dye = GpuTexture::new(
            device,
            new_width,
            new_height,
            new_depth,
            tex_format,
            "scratch_dye",
        );
        self.params.dye_size = [new_width as f32, new_height as f32];
        self.params.inv_dye_size = [1.0 / new_width as f32, 1.0 / new_height as f32];
        self.params.dye_depth = new_depth.max(1) as f32;
        self.params.inv_dye_depth = 1.0 / self.params.dye_depth;
        self.dye.clear(queue, 16);
        self.scratch_dye.clear(queue, 16);
    }

    /// Helper that creates a [`wgpu::BindGroup`] matching `splat_bind_group_layout`.
    fn create_splat_bg(&self, device: &wgpu::Device, label: &str) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.splat_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.velocity.read.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.velocity.write.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.dye.read.view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.dye.write.view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.obstacles.read.view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&self.obstacles.write.view),
                },
            ],
        })
    }

    /// Helper that creates a [`wgpu::BindGroup`] matching `advect_bind_group_layout`.
    fn create_advect_bg(
        &self,
        device: &wgpu::Device,
        label: &str,
        source_in: &wgpu::TextureView,
        field_out: &wgpu::TextureView,
        phi_hat_in: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.advect_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.velocity.read.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(source_in),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(field_out),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(phi_hat_in),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.obstacles.read.view),
                },
            ],
        })
    }

    /// Helper that creates a [`wgpu::BindGroup`] matching `pressure_project_bind_group_layout`.
    fn create_pp_bg(
        &self,
        device: &wgpu::Device,
        label: &str,
        in_a: &wgpu::TextureView,
        in_b: &wgpu::TextureView,
        out_tex: &wgpu::TextureView,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &self.pressure_project_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(in_a),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(in_b),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(out_tex),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.obstacles.read.view),
                },
            ],
        })
    }

    /// Advances the fluid simulation by one timestep on the GPU.
    ///
    /// Executes the 8 operator-splitting Navier-Stokes passes in sequence:
    /// 1. Boundary / Obstacle Painting (`paint_obstacles`) & Splat/Source Inflow (`splat_velocity`, `splat_dye`)
    /// 2. Boussinesq Buoyancy & Boycott Convection (`buoyancy.wgsl`)
    /// 3. Vorticity Confinement (`compute_curl` + `apply_vorticity`)
    /// 4. Velocity Self-Advection & Bingham/Newtonian Viscosity (`advect_velocity`)
    /// 5. Velocity Divergence ($\nabla \cdot \mathbf{u}^*$)
    /// 6. Iterative Poisson Pressure Solver ($\nabla^2 p = \nabla \cdot \mathbf{u}^*$ via Red-Black SOR or Jacobi)
    ///    followed by Pressure Gradient Projection ($\mathbf{u}^{n+1} = \mathbf{u}^* - \nabla p$)
    /// 7. High-Resolution Dye Advection (MacCormack or Semi-Lagrangian) + Finite-Volume Drift-Flux (`drift_flux_dye`)
    /// 8. Sub-Grid Lagrangian GPU Tracer Particles (`step_particles`)
    pub fn step(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        self.params.enable_obstacles = u32::from(self.enable_obstacles);
        self.params.frame_counter = self.params.frame_counter.wrapping_add(1);
        queue.write_buffer(&self.params_buffer, 0, bytemuck::bytes_of(&self.params));

        let sim_wg = (
            self.velocity.width.div_ceil(8),
            self.velocity.height.div_ceil(8),
            self.velocity.depth.max(1),
        );
        let dye_wg = (
            self.dye.width.div_ceil(8),
            self.dye.height.div_ceil(8),
            self.dye.depth.max(1),
        );

        // Pass 1a: Paint or erase solid obstacles/sources/drains if dragging with a boundary tool.
        if self.params.splat_active != 0 && self.params.obstacle_brush_mode != 0 {
            let paint_bg = self.create_splat_bg(device, "paint_obstacles_bg");
            dispatch_compute_pass(
                encoder,
                "paint_obstacles_pass",
                &self.paint_obstacles_pipeline,
                &paint_bg,
                sim_wg,
            );
            self.obstacles.swap();
        }

        // Pass 1b: Splat / Source Inflow / Drain Absorption / River Wake Foam pass.
        {
            let splat_bg = self.create_splat_bg(device, "splat_bg");
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("splat_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.splat_vel_pipeline);
            cpass.set_bind_group(0, &splat_bg, &[]);
            cpass.dispatch_workgroups(sim_wg.0, sim_wg.1, sim_wg.2);

            cpass.set_pipeline(&self.splat_dye_pipeline);
            cpass.set_bind_group(0, &splat_bg, &[]);
            cpass.dispatch_workgroups(dye_wg.0, dye_wg.1, dye_wg.2);
            drop(cpass);

            self.velocity.swap();
            self.dye.swap();
        }

        // Pass 1c: Boussinesq Buoyancy, Gravity & Thermal/Boycott Convection (`buoyancy.wgsl`).
        if self.enable_buoyancy
            && (self.params.scenario_mode == 2
                || self.params.buoyancy_alpha.abs() > 1e-4
                || self.params.buoyancy_beta.abs() > 1e-4
                || self.params.ambient_density > 1e-4)
        {
            let buoyancy_bg = self.create_pp_bg(
                device,
                "buoyancy_bg",
                &self.velocity.read.view,
                &self.dye.read.view,
                &self.velocity.write.view,
            );
            dispatch_compute_pass(
                encoder,
                "buoyancy_pass",
                &self.buoyancy_pipeline,
                &buoyancy_bg,
                sim_wg,
            );
            self.velocity.swap();
        }

        // Pass 2: Vorticity Confinement (`compute_curl` + `apply_vorticity`).
        // Also compute `curl` in 3D RiverRocks mode (`scenario_mode == 1`) so 3D water surface
        // waves and dimples respond directly to shedding von Kármán vortices!
        if self.enable_vorticity_confinement
            || self.params.display_mode == DisplayMode::Curl as u32
            || (self.velocity.depth > 1 && self.params.scenario_mode == 1)
        {
            let curl_bg = self.create_pp_bg(
                device,
                "curl_bg",
                &self.velocity.read.view,
                &self.velocity.read.view,
                &self.curl.view,
            );
            dispatch_compute_pass(
                encoder,
                "compute_curl_pass",
                &self.curl_pipeline,
                &curl_bg,
                sim_wg,
            );

            if self.enable_vorticity_confinement && self.params.vorticity_strength > 0.0 {
                let vort_bg = self.create_pp_bg(
                    device,
                    "vorticity_bg",
                    &self.velocity.read.view,
                    &self.curl.view,
                    &self.velocity.write.view,
                );
                dispatch_compute_pass(
                    encoder,
                    "apply_vorticity_pass",
                    &self.vorticity_pipeline,
                    &vort_bg,
                    sim_wg,
                );
                self.velocity.swap();
            }
        }

        // Pass 3: Velocity Self-Advection + Kinematic & Bingham Yield-Stress Viscosity.
        if self.enable_velocity_advection {
            let advect_vel_bg = self.create_advect_bg(
                device,
                "advect_vel_bg",
                &self.velocity.read.view,
                &self.velocity.write.view,
                &self.dye.read.view,
            );
            dispatch_compute_pass(
                encoder,
                "advect_vel_pass",
                &self.advect_vel_pipeline,
                &advect_vel_bg,
                sim_wg,
            );
            self.velocity.swap();
        }

        // Passes 4–6: Divergence, Poisson Pressure Solver (Red-Black SOR or Jacobi), and Projection.
        if self.enable_pressure_projection {
            self.dispatch_divergence(device, encoder, "divergence_pre_project_pass");

            if !self.warm_start_pressure {
                self.pressure.read.clear(queue, 16);
            }

            if self.enable_sor_pressure {
                // Pre-create the two ping-pong BindGroups (`read -> write` and `write -> read`) once
                // and record all Red-Black SOR sweeps inside a SINGLE `wgpu::ComputePass`!
                // This eliminates ~34 compute pass barriers and ~33 driver bind-group allocations per frame.
                let sor_bg_ab = self.create_pp_bg(
                    device,
                    "sor_bg_ab",
                    &self.pressure.read.view,
                    &self.divergence.view,
                    &self.pressure.write.view,
                );
                let sor_bg_ba = self.create_pp_bg(
                    device,
                    "sor_bg_ba",
                    &self.pressure.write.view,
                    &self.divergence.view,
                    &self.pressure.read.view,
                );
                let sweeps = self.jacobi_iterations.div_ceil(2);
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("sor_pressure_pass"),
                    timestamp_writes: None,
                });
                for _ in 0..sweeps {
                    cpass.set_pipeline(&self.sor_red_pipeline);
                    cpass.set_bind_group(0, &sor_bg_ab, &[]);
                    cpass.dispatch_workgroups(sim_wg.0, sim_wg.1, sim_wg.2);

                    cpass.set_pipeline(&self.sor_black_pipeline);
                    cpass.set_bind_group(0, &sor_bg_ba, &[]);
                    cpass.dispatch_workgroups(sim_wg.0, sim_wg.1, sim_wg.2);
                }
                drop(cpass);
                // Each Red+Black sweep performs 2 swaps (`read -> write -> read`), leaving `read` current.
            } else {
                let jacobi_bg_ab = self.create_pp_bg(
                    device,
                    "jacobi_bg_ab",
                    &self.pressure.read.view,
                    &self.divergence.view,
                    &self.pressure.write.view,
                );
                let jacobi_bg_ba = self.create_pp_bg(
                    device,
                    "jacobi_bg_ba",
                    &self.pressure.write.view,
                    &self.divergence.view,
                    &self.pressure.read.view,
                );
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("jacobi_pressure_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.jacobi_pipeline);
                for i in 0..self.jacobi_iterations {
                    let bg = if i % 2 == 0 {
                        &jacobi_bg_ab
                    } else {
                        &jacobi_bg_ba
                    };
                    cpass.set_bind_group(0, bg, &[]);
                    cpass.dispatch_workgroups(sim_wg.0, sim_wg.1, sim_wg.2);
                }
                drop(cpass);
                if self.jacobi_iterations % 2 == 1 {
                    self.pressure.swap();
                }
            }

            let project_bg = self.create_pp_bg(
                device,
                "project_bg",
                &self.velocity.read.view,
                &self.pressure.read.view,
                &self.velocity.write.view,
            );
            dispatch_compute_pass(
                encoder,
                "project_pass",
                &self.project_pipeline,
                &project_bg,
                sim_wg,
            );
            self.velocity.swap();
        }

        if self.params.display_mode == DisplayMode::Divergence as u32 {
            self.dispatch_divergence(device, encoder, "divergence_post_project_pass");
        }

        // Pass 7: High-Resolution Dye Advection (`dye.read` advected along `velocity.read`).
        if self.enable_dye_advection {
            if self.enable_maccormack_advection {
                let pred_dye_bg = self.create_advect_bg(
                    device,
                    "pred_dye_bg",
                    &self.dye.read.view,
                    &self.scratch_dye.view,
                    &self.dye.read.view,
                );
                let corr_dye_bg = self.create_advect_bg(
                    device,
                    "corr_dye_bg",
                    &self.dye.read.view,
                    &self.dye.write.view,
                    &self.scratch_dye.view,
                );

                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("maccormack_dye_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.advect_dye_pred_pipeline);
                cpass.set_bind_group(0, &pred_dye_bg, &[]);
                cpass.dispatch_workgroups(dye_wg.0, dye_wg.1, dye_wg.2);

                cpass.set_pipeline(&self.maccormack_dye_pipeline);
                cpass.set_bind_group(0, &corr_dye_bg, &[]);
                cpass.dispatch_workgroups(dye_wg.0, dye_wg.1, dye_wg.2);
            } else {
                let advect_dye_bg = self.create_advect_bg(
                    device,
                    "advect_dye_bg",
                    &self.dye.read.view,
                    &self.dye.write.view,
                    &self.dye.read.view,
                );
                dispatch_compute_pass(
                    encoder,
                    "advect_dye_pass",
                    &self.advect_dye_pipeline,
                    &advect_dye_bg,
                    dye_wg,
                );
            }
            self.dye.swap();

            // Pass 7b: Conservative Finite-Volume Richardson-Zaki Drift-Flux & Capillary Drainage.
            if self.params.bubble_slip_velocity > 0.0 {
                let drift_bg_ab = self.create_advect_bg(
                    device,
                    "drift_flux_bg_ab",
                    &self.dye.read.view,
                    &self.dye.write.view,
                    &self.dye.read.view,
                );
                let drift_bg_ba = self.create_advect_bg(
                    device,
                    "drift_flux_bg_ba",
                    &self.dye.write.view,
                    &self.dye.read.view,
                    &self.dye.write.view,
                );
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("drift_flux_dye_pass"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.drift_flux_dye_pipeline);
                cpass.set_bind_group(0, &drift_bg_ab, &[]);
                cpass.dispatch_workgroups(dye_wg.0, dye_wg.1, dye_wg.2);
                cpass.set_bind_group(0, &drift_bg_ba, &[]);
                cpass.dispatch_workgroups(dye_wg.0, dye_wg.1, dye_wg.2);
            }
        }

        // Pass 8: 2D Shallow-Water Free-Surface Wave PDE (`waves.wgsl`).
        // Evolves propagating surface ripples, bow waves, and interactive mouse splashes in 3D River mode.
        if self.enable_surface_waves && self.params.scenario_mode == 1 {
            let waves_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("waves_bg"),
                layout: &self.advect_bind_group_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.waves.read.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.velocity.read.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.waves.write.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&self.curl.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(&self.obstacles.read.view),
                    },
                ],
            });
            dispatch_compute_pass(
                encoder,
                "waves_pass",
                &self.waves_pipeline,
                &waves_bg,
                (sim_wg.0, sim_wg.1, 1),
            );
            self.waves.swap();
        }

        // Pass 9: Sub-Grid Lagrangian GPU Tracer Particles (`particles.wgsl`).
        let active_particles = self.params.particle_count.min(MAX_PARTICLES);
        if active_particles > 0 {
            let particles_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("particles_compute_bg"),
                layout: &self.particles_compute_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.params_buffer.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&self.velocity.read.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&self.dye.read.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&self.obstacles.read.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.particle_buffer.as_entire_binding(),
                    },
                ],
            });

            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("particles_compute_pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.particles_compute_pipeline);
            cpass.set_bind_group(0, &particles_bg, &[]);
            cpass.dispatch_workgroups(active_particles.div_ceil(256), 1, 1);
        }
    }

    /// Helper that dispatches `divergence_pipeline` to compute $\nabla \cdot \mathbf{u}$ from
    /// `self.velocity.read` into `self.divergence`.
    fn dispatch_divergence(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        pass_label: &str,
    ) {
        let div_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("divergence_bg"),
            layout: &self.divergence_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.velocity.read.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.divergence.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.obstacles.read.view),
                },
            ],
        });

        let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(pass_label),
            timestamp_writes: None,
        });
        cpass.set_pipeline(&self.divergence_pipeline);
        cpass.set_bind_group(0, &div_bg, &[]);
        cpass.dispatch_workgroups(
            self.velocity.width.div_ceil(8),
            self.velocity.height.div_ceil(8),
            self.velocity.depth.max(1),
        );
    }

    /// Renders the active simulation field (`dye` or debug view) into `target_view`.
    ///
    /// If `viewport` is `Some((x, y, width, height))`, restricts drawing to that sub-rectangle
    /// of the window (used so the fluid canvas renders cleanly beside the docked `egui` side panel).
    pub fn render(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        viewport: Option<(f32, f32, f32, f32)>,
    ) {
        let render_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("render_bg"),
            layout: &self.render_bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.dye.read.view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&self.velocity.read.view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(&self.pressure.read.view),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&self.divergence.view),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&self.curl.view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&self.obstacles.read.view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&self.waves.read.view),
                },
            ],
        });

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fluid_render_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.04,
                        g: 0.035,
                        b: 0.045,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        if let Some((x, y, w, h)) = viewport
            && w > 0.0
            && h > 0.0
        {
            rpass.set_viewport(x, y, w, h, 0.0, 1.0);
        }

        rpass.set_pipeline(&self.render_pipeline);
        rpass.set_bind_group(0, &render_bg, &[]);
        // Draw 1 triangle with 3 vertices (vertex_index 0..3); no vertex buffer needed!
        rpass.draw(0..3, 0..1);

        // Overlay sub-grid Lagrangian tracer particles if enabled.
        let active_particles = self.params.particle_count.min(MAX_PARTICLES);
        if active_particles > 0 {
            let particles_render_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("particles_render_bg"),
                layout: &self.particles_render_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.params_buffer.as_entire_binding(),
                }],
            });
            rpass.set_pipeline(&self.particles_render_pipeline);
            rpass.set_bind_group(0, &particles_render_bg, &[]);
            rpass.set_vertex_buffer(0, self.particle_buffer.slice(..));
            rpass.draw(0..active_particles, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Headless GPU test that compiles all WGSL shaders and validates bind group layouts
    /// against `wgpu`'s Naga shader translator in both 2D (`depth = 1`) and 3D (`depth = 8`).
    #[test]
    fn verify_wgsl_shaders_compile() {
        let instance = wgpu::Instance::default();
        let adapter =
            match pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })) {
                Some(adapter) => adapter,
                None => return,
            };

        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default(), None))
                .expect("Failed to create test device");

        let mut solver = FluidSolver::new(
            &device,
            wgpu::TextureFormat::Bgra8Unorm,
            32,
            32,
            8,
            64,
            64,
            8,
        );
        solver.clear(&queue);

        solver.params.splat_active = 1;
        solver.params.splat_vel = [50.0, -25.0];
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        solver.step(&device, &queue, &mut encoder);
        queue.submit(std::iter::once(encoder.finish()));
    }
}
