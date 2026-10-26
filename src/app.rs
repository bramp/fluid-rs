//! Window lifecycle, input handling, and `egui` immediate-mode UI integration.
//!
//! This module connects three subsystems every frame:
//! 1. [`winit`]: Delivers OS/browser window events (mouse drags, resizes, redraw requests).
//! 2. [`egui`]: Builds the left-hand control panel and computes the remaining canvas rectangle.
//! 3. [`FluidSolver`]: Steps the GPU compute simulation and renders the fluid into the canvas viewport.

use glam::Vec2;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::ActiveEventLoop;
use winit::window::{Window, WindowId};

use crate::camera::screen_uv_to_volume_uvw;
use crate::gpu_context::GpuContext;
use crate::scenarios::{ScenarioMode, apply_scenario};
use crate::solver::FluidSolver;
use crate::uniforms::{BrushTool, DisplayMode, FLAG_3D_VIEW, FLAG_F32_INTERP, FLAG_SHOW_MARKERS};

/// Default resolution (`512x512x1`) for the 2D physics grids.
const SIM_RES_2D: u32 = 512;

/// Default resolution (`1024x1024x1`) for the 2D visual dye grid.
const DYE_RES_2D: u32 = 1024;

/// Default resolution (`64x64x64`) for the 3D volumetric physics grids (`262,144` voxels).
const SIM_RES_3D: u32 = 64;

/// Default resolution (`64x64x64`) for the 3D volumetric dye grid (`262,144` voxels, 8x faster than 128³;
/// user can switch between `64³`, `96³`, and `128³` in the sidebar).
const DYE_RES_3D: u32 = 64;

/// Horizontal resolution (`256x256x1`) for the 3D Shallow River (`RiverRocks` in 3D mode).
const SIM_RES_RIVER_3D: u32 = 256;

/// Horizontal dye resolution (`512x512x1`) for the 3D Shallow River (`RiverRocks` in 3D mode).
const DYE_RES_RIVER_3D: u32 = 512;

/// Holds the initialized GPU context, fluid solver, `egui` renderer, and interactive UI/mouse state.
pub struct AppState {
    pub gpu: GpuContext,
    pub solver: FluidSolver,
    pub egui_ctx: egui::Context,
    pub egui_state: egui_winit::State,
    pub egui_renderer: egui_wgpu::Renderer,

    /// Whether the simulation is running in 3D Volumetric Mode (`true`, default) or 2D Classic Mode (`false`).
    pub is_3d_mode: bool,
    /// Smoothed frame duration in milliseconds for the live FPS / frame-time indicator.
    pub frame_time_ms: f32,
    /// Currently selected scenario preset (`MilkCoffee`, `RiverRocks`, `Guinness`, `Sandbox`).
    pub scenario_mode: ScenarioMode,
    /// Currently selected visualization mode in the UI.
    pub display_mode: DisplayMode,
    /// Currently selected left-mouse brush tool (`FluidAndDye`, `PaintObstacle`, `PaintSource`, `PaintDrain`, `EraseObstacle`).
    pub brush_tool: BrushTool,
    /// Whether the simulation is currently paused (only advances when clicking "Step").
    pub paused: bool,
    /// Toggles 32-bit float software bilinear/trilinear interpolation vs. 8-bit GPU hardware sampler in `advect.wgsl`.
    pub use_f32_bilerp: bool,
    /// Toggles on-screen visual overlays for Liquid Sources (green chevrons), Drains (amber grates), and the brush reticle.
    pub show_boundary_markers: bool,
    /// RGB color injected when dragging the mouse or emitted by custom sources.
    pub splat_color: [f32; 3],
    /// Brush radius in normalized UV space `[0.005, 0.08]`.
    pub splat_radius: f32,
    /// Multiplier converting mouse UV delta per frame into fluid velocity impulse.
    pub splat_force: f32,

    /// Whether the left mouse button is currently pressed inside the fluid canvas.
    pub(crate) mouse_down: bool,
    /// Whether the right mouse button is currently pressed (3D camera orbit in 3D mode, rock painting shortcut in 2D mode).
    pub(crate) right_mouse_down: bool,
    /// Latest cursor position in physical window pixels.
    last_cursor_pos: Option<winit::dpi::PhysicalPosition<f64>>,
    /// Previous cursor position in normalized canvas UV coordinates `[0.0, 1.0]`, used to compute velocity delta.
    last_mouse_uv: Option<Vec2>,
    /// Physical pixel rectangle of the window occupied by the fluid canvas (excluding the `egui` sidebar).
    pub(crate) canvas_rect_px: egui::Rect,
}

impl AppState {
    /// Initializes the GPU context, fluid solver (in 3D Volumetric Mode by default), and `egui` integration for `window`.
    ///
    /// # Errors
    ///
    /// Returns an error if [`GpuContext::new`] fails to initialize a compatible GPU device/surface.
    pub async fn new(window: Arc<Window>) -> anyhow::Result<Self> {
        let gpu = GpuContext::new(window.clone()).await?;
        let mut solver = FluidSolver::new(
            &gpu.device,
            gpu.config.format,
            SIM_RES_3D,
            SIM_RES_3D,
            SIM_RES_3D,
            DYE_RES_3D,
            DYE_RES_3D,
            DYE_RES_3D,
        );
        solver.jacobi_iterations = 20;
        solver.params.particle_count = 16_384;
        solver.params.use_f32_bilerp |= FLAG_3D_VIEW;
        solver.clear(&gpu.queue);
        let display_mode = apply_scenario(
            ScenarioMode::MilkCoffee,
            &mut solver.params,
            &solver.velocity,
            &solver.dye,
            &solver.pressure,
            &solver.obstacles,
            &gpu.queue,
        );

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer =
            egui_wgpu::Renderer::new(&gpu.device, gpu.config.format, None, 1, false);

        let size = window.inner_size();
        let canvas_rect_px = egui::Rect::from_min_max(
            egui::pos2(0.0, 0.0),
            egui::pos2(size.width.max(1) as f32, size.height.max(1) as f32),
        );

        Ok(Self {
            gpu,
            solver,
            egui_ctx,
            egui_state,
            egui_renderer,
            is_3d_mode: true,
            frame_time_ms: 16.6,
            scenario_mode: ScenarioMode::MilkCoffee,
            display_mode,
            brush_tool: BrushTool::FluidAndDye,
            paused: false,
            use_f32_bilerp: true,
            show_boundary_markers: true,
            splat_color: [0.95, 0.72, 0.38],
            splat_radius: 0.045,
            splat_force: 18.0,
            mouse_down: false,
            right_mouse_down: false,
            last_cursor_pos: None,
            last_mouse_uv: None,
            canvas_rect_px,
        })
    }

    /// Reconfigures the GPU swapchain when the window's physical pixel size changes.
    pub fn resize(&mut self, new_size: PhysicalSize<u32>) {
        self.gpu.resize(new_size.width, new_size.height);
    }

    /// Converts a physical window cursor position into normalized `[0.0, 1.0]` UV coordinates
    /// relative to the fluid canvas rectangle (ignoring clicks inside the `egui` sidebar).
    fn cursor_to_canvas_uv(&self, position: winit::dpi::PhysicalPosition<f64>) -> Option<Vec2> {
        let x = position.x as f32;
        let y = position.y as f32;
        if !self.canvas_rect_px.contains(egui::pos2(x, y)) {
            return None;
        }
        let u = (x - self.canvas_rect_px.min.x) / self.canvas_rect_px.width().max(1.0);
        let v = (y - self.canvas_rect_px.min.y) / self.canvas_rect_px.height().max(1.0);
        Some(Vec2::new(u.clamp(0.0, 1.0), v.clamp(0.0, 1.0)))
    }

    /// Projects a 2D viewport `uv` through the 3D orbit camera into normalized `[0, 1]^3` UVW volume coordinates.
    fn screen_uv_to_volume_uvw(&self, uv: Vec2) -> glam::Vec3 {
        screen_uv_to_volume_uvw(uv, self.is_3d_mode, self.scenario_mode, &self.solver.params)
    }

    /// Processes a single [`WindowEvent`] from `winit`.
    ///
    /// Events are first offered to `egui` (`on_window_event`); if `egui` consumes the event
    /// (for example, dragging a UI slider), we skip fluid canvas mouse interaction.
    pub fn handle_window_event(&mut self, event_loop: &ActiveEventLoop, event: WindowEvent) {
        let egui_response = self.egui_state.on_window_event(&self.gpu.window, &event);

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }
            WindowEvent::Resized(new_size) => {
                self.resize(new_size);
            }
            WindowEvent::MouseInput { state, button, .. } => match button {
                MouseButton::Left => {
                    if state == ElementState::Pressed && !egui_response.consumed {
                        self.mouse_down = true;
                        if let Some(pos) = self.last_cursor_pos
                            && let Some(uv) = self.cursor_to_canvas_uv(pos)
                        {
                            let uvw = self.screen_uv_to_volume_uvw(uv);
                            let sim_uv = Vec2::new(uvw.x, uvw.y);
                            self.last_mouse_uv = Some(sim_uv);
                            self.solver.params.splat_pos = [sim_uv.x, sim_uv.y];
                            self.solver.params.splat_pos_z = uvw.z;
                            self.solver.params.splat_vel =
                                if self.brush_tool == BrushTool::FluidAndDye {
                                    [0.0, 0.0]
                                } else {
                                    [sim_uv.x, sim_uv.y]
                                };
                            self.solver.params.splat_active = 1;
                            self.gpu.window.request_redraw();
                        }
                    } else if state == ElementState::Released {
                        self.mouse_down = false;
                        self.last_mouse_uv = None;
                    }
                    self.render_frame_immediately_on_web();
                }
                MouseButton::Right => {
                    if state == ElementState::Pressed && !egui_response.consumed {
                        self.right_mouse_down = true;
                        if let Some(pos) = self.last_cursor_pos
                            && let Some(uv) = self.cursor_to_canvas_uv(pos)
                        {
                            self.last_mouse_uv = Some(uv);
                            if !self.is_3d_mode {
                                self.solver.params.splat_pos = [uv.x, uv.y];
                                self.solver.params.splat_vel = [uv.x, uv.y];
                                self.solver.params.splat_active = 1;
                            }
                        }
                    } else if state == ElementState::Released {
                        self.right_mouse_down = false;
                        self.last_mouse_uv = None;
                        if !self.mouse_down {
                            self.solver.params.splat_active = 0;
                        }
                    }
                    self.render_frame_immediately_on_web();
                }
                _ => {
                    if egui_response.consumed {
                        self.render_frame_immediately_on_web();
                    }
                }
            },
            WindowEvent::MouseWheel { delta, .. } => {
                if !egui_response.consumed && self.is_3d_mode {
                    let scroll_y = match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => (p.y as f32) * 0.01,
                    };
                    self.solver.params.camera_distance =
                        (self.solver.params.camera_distance - scroll_y * 0.12).clamp(0.85, 3.2);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.last_cursor_pos = Some(position);
                if self.right_mouse_down && self.is_3d_mode && !egui_response.consumed {
                    if let Some(uv) = self.cursor_to_canvas_uv(position) {
                        let prev = self.last_mouse_uv.unwrap_or(uv);
                        let delta = uv - prev;
                        self.last_mouse_uv = Some(uv);
                        self.solver.params.camera_yaw -= delta.x * 3.5;
                        self.solver.params.camera_pitch =
                            (self.solver.params.camera_pitch + delta.y * 2.8).clamp(-1.35, 1.35);
                    }
                } else if (self.mouse_down || (self.right_mouse_down && !self.is_3d_mode))
                    && !egui_response.consumed
                {
                    if let Some(uv) = self.cursor_to_canvas_uv(position) {
                        let uvw = self.screen_uv_to_volume_uvw(uv);
                        let sim_uv = Vec2::new(uvw.x, uvw.y);
                        self.solver.params.splat_pos_z = uvw.z;
                        let prev = self.last_mouse_uv.unwrap_or(sim_uv);
                        let is_obstacle_mode = (!self.is_3d_mode && self.right_mouse_down)
                            || self.brush_tool != BrushTool::FluidAndDye;

                        if is_obstacle_mode {
                            let smoothed = prev.lerp(sim_uv, 0.38);
                            self.last_mouse_uv = Some(smoothed);
                            self.solver.params.splat_vel = [prev.x, prev.y];
                            self.solver.params.splat_pos = [smoothed.x, smoothed.y];
                        } else {
                            let sim_scale = self.solver.params.sim_size[0];
                            let delta = (sim_uv - prev) * sim_scale * self.splat_force;
                            self.last_mouse_uv = Some(sim_uv);
                            self.solver.params.splat_pos = [sim_uv.x, sim_uv.y];
                            // Accumulate velocity across all CursorMoved events within the same frame!
                            self.solver.params.splat_vel[0] += delta.x;
                            self.solver.params.splat_vel[1] += delta.y;
                        }
                        self.solver.params.splat_active = 1;
                        self.gpu.window.request_redraw();
                        self.render_frame_immediately_on_web();
                    } else {
                        self.solver.params.splat_active = 0;
                    }
                } else if let Some(uv) = self.cursor_to_canvas_uv(position) {
                    let uvw = self.screen_uv_to_volume_uvw(uv);
                    self.solver.params.splat_pos = [uvw.x, uvw.y];
                    self.solver.params.splat_pos_z = uvw.z;
                }
            }
            WindowEvent::RedrawRequested => {
                self.render_frame();
                // Request the next frame continuously for real-time simulation.
                self.gpu.window.request_redraw();
            }
            _ => {}
        }
    }

    /// Ensures the GPU grid dimensions match `(self.is_3d_mode, self.scenario_mode)`.
    ///
    /// - **3D `RiverRocks`**: Uses a fast 2.5D Shallow-Water grid (`256×256×1` physics / `512×512×1` dye)
    ///   rendered in 3D via `FLAG_3D_VIEW` (giving 4x higher horizontal resolution and 16x faster physics).
    /// - **3D Volumetric Vessels (`MilkCoffee`, `Guinness`, `Sandbox`)**: Uses a `64×64×64` 3D voxel grid.
    /// - **2D Classic Mode**: Uses a `512×512×1` physics grid and `1024×1024×1` dye grid.
    fn sync_grid_for_mode_and_scenario(&mut self) {
        let (target_sim, target_sim_d, target_dye, target_dye_d, target_sor_iters) =
            if !self.is_3d_mode {
                (SIM_RES_2D, 1, DYE_RES_2D, 1, 35)
            } else if self.scenario_mode == ScenarioMode::RiverRocks {
                (SIM_RES_RIVER_3D, 1, DYE_RES_RIVER_3D, 1, 24)
            } else {
                (SIM_RES_3D, SIM_RES_3D, DYE_RES_3D, DYE_RES_3D, 20)
            };

        self.solver.jacobi_iterations = target_sor_iters;
        if self.solver.velocity.width != target_sim || self.solver.velocity.depth != target_sim_d {
            self.solver.resize_all_grids(
                &self.gpu.device,
                &self.gpu.queue,
                target_sim,
                target_sim,
                target_sim_d,
                target_dye,
                target_dye,
                target_dye_d,
            );
        }
    }

    /// No-op on native desktop, where `winit` delivers `WindowEvent::RedrawRequested` unthrottled.
    #[cfg(not(target_arch = "wasm32"))]
    fn render_frame_immediately_on_web(&mut self) {}

    /// Immediately renders a frame on WebAssembly so interactive mouse input and UI clicks
    /// update the simulation and canvas even when the browser throttles `requestAnimationFrame`
    /// in backgrounded tabs.
    #[cfg(target_arch = "wasm32")]
    fn render_frame_immediately_on_web(&mut self) {
        self.render_frame();
    }

    /// Executes one full frame: builds the `egui` UI, dispatches fluid compute passes,
    /// renders the fluid viewport, composites the `egui` panel, and presents the swapchain frame.
    fn render_frame(&mut self) {
        // Acquire the next swapchain texture from the window surface.
        let output = match self.gpu.surface.get_current_texture() {
            Ok(tex) => tex,
            // If the swapchain was lost or outdated (e.g. display scale change), reconfigure and skip 1 frame.
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.gpu
                    .resize(self.gpu.config.width, self.gpu.config.height);
                return;
            }
            Err(e) => {
                log::warn!("Surface error: {e:?}");
                return;
            }
        };

        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        let mut actions = crate::ui::UiActions::default();
        let raw_input = self.egui_state.take_egui_input(&self.gpu.window);
        let egui_ctx = self.egui_ctx.clone();
        let full_output = egui_ctx.run(raw_input, |ctx| {
            actions = self.build_ui(ctx);
        });

        self.egui_state
            .handle_platform_output(&self.gpu.window, full_output.platform_output);

        if let Some(enable_3d) = actions.requested_dimension_toggle {
            self.is_3d_mode = enable_3d;
            self.splat_radius = if enable_3d { 0.045 } else { 0.025 };
            actions.requested_scenario = Some(self.scenario_mode);
        }

        if let Some(new_res) = actions.requested_dye_res {
            let depth = if self.solver.velocity.depth > 1 {
                new_res
            } else {
                1
            };
            self.solver
                .resize_dye_grid(&self.gpu.device, &self.gpu.queue, new_res, new_res, depth);
            if self.scenario_mode == ScenarioMode::Guinness {
                self.solver.params.use_f32_bilerp =
                    (if self.use_f32_bilerp {
                        FLAG_F32_INTERP
                    } else {
                        0
                    }) | (if self.show_boundary_markers {
                        FLAG_SHOW_MARKERS
                    } else {
                        0
                    }) | (if self.is_3d_mode { FLAG_3D_VIEW } else { 0 });
                apply_scenario(
                    self.scenario_mode,
                    &mut self.solver.params,
                    &self.solver.velocity,
                    &self.solver.dye,
                    &self.solver.pressure,
                    &self.solver.obstacles,
                    &self.gpu.queue,
                );
            }
        }

        if let Some(scen) = actions.requested_scenario {
            self.sync_grid_for_mode_and_scenario();
            self.solver.clear(&self.gpu.queue);
            self.solver.params.use_f32_bilerp =
                (if self.use_f32_bilerp {
                    FLAG_F32_INTERP
                } else {
                    0
                }) | (if self.show_boundary_markers {
                    FLAG_SHOW_MARKERS
                } else {
                    0
                }) | (if self.is_3d_mode { FLAG_3D_VIEW } else { 0 });
            self.display_mode = apply_scenario(
                scen,
                &mut self.solver.params,
                &self.solver.velocity,
                &self.solver.dye,
                &self.solver.pressure,
                &self.solver.obstacles,
                &self.gpu.queue,
            );
        }

        if actions.clear_liquid {
            self.solver.clear(&self.gpu.queue);
        }

        if actions.clear_obstacles {
            self.solver.clear_obstacles(&self.gpu.queue);
        }

        // Sync UI parameters into SimParams before uploading to the GPU uniform buffer.
        self.solver.params.display_mode = self.display_mode as u32;
        self.solver.params.use_f32_bilerp = (if self.use_f32_bilerp {
            FLAG_F32_INTERP
        } else {
            0
        }) | (if self.show_boundary_markers {
            FLAG_SHOW_MARKERS
        } else {
            0
        }) | (if self.is_3d_mode { FLAG_3D_VIEW } else { 0 });
        self.solver.params.obstacle_brush_mode = if !self.is_3d_mode && self.right_mouse_down {
            BrushTool::PaintObstacle as u32
        } else {
            self.brush_tool as u32
        };
        self.solver.params.splat_radius = self.splat_radius;
        self.solver.params.splat_color = [
            self.splat_color[0],
            self.splat_color[1],
            self.splat_color[2],
            1.0,
        ];

        // A CommandEncoder records all GPU compute and render commands for this frame into
        // a single batch that is submitted to the GPU queue at the end of `render_frame`.
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("frame_command_encoder"),
            });

        // 1. Run GPU fluid compute passes (unless paused, or if the user clicked "Step 1 Frame"
        // or is actively painting with the mouse).
        if !self.paused || actions.step_once || self.solver.params.splat_active != 0 {
            self.solver
                .step(&self.gpu.device, &self.gpu.queue, &mut encoder);
        } else {
            // Even while paused, upload `params_buffer` so switching `DisplayMode` updates immediately.
            self.gpu.queue.write_buffer(
                &self.solver.params_buffer,
                0,
                bytemuck::bytes_of(&self.solver.params),
            );
        }

        // After `solver.step` has consumed this frame's splat impulse:
        // - If the mouse button was already released, clear `splat_active = 0`.
        // - If the mouse button is still held down without moving, zero the velocity delta in fluid mode
        //   or collapse the capsule segment `[a, b]` to `[pos, pos]` in obstacle mode.
        if !self.mouse_down && (!self.right_mouse_down || self.is_3d_mode) {
            self.solver.params.splat_active = 0;
            self.solver.params.splat_vel = [0.0, 0.0];
        } else if self.solver.params.obstacle_brush_mode != 0 {
            self.solver.params.splat_vel = self.solver.params.splat_pos;
        } else {
            self.solver.params.splat_vel = [0.0, 0.0];
        }

        // 2. Render the fluid simulation into the viewport region to the right of the side panel.
        let viewport = (
            self.canvas_rect_px.min.x.max(0.0),
            self.canvas_rect_px.min.y.max(0.0),
            self.canvas_rect_px
                .width()
                .min(self.gpu.config.width as f32 - self.canvas_rect_px.min.x.max(0.0)),
            self.canvas_rect_px
                .height()
                .min(self.gpu.config.height as f32 - self.canvas_rect_px.min.y.max(0.0)),
        );
        self.solver
            .render(&self.gpu.device, &mut encoder, &view, Some(viewport));

        // 3. Tessellate and render the `egui` sidebar overlay on top of the swapchain texture.
        let screen_descriptor = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [self.gpu.config.width, self.gpu.config.height],
            pixels_per_point: self.gpu.window.scale_factor() as f32,
        };

        let tris = self
            .egui_ctx
            .tessellate(full_output.shapes, full_output.pixels_per_point);

        for (id, image_delta) in &full_output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.gpu.device, &self.gpu.queue, *id, image_delta);
        }

        self.egui_renderer.update_buffers(
            &self.gpu.device,
            &self.gpu.queue,
            &mut encoder,
            &tris,
            &screen_descriptor,
        );

        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui_render_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        // LoadOp::Load preserves the fluid image we just drew in pass 2.
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.egui_renderer
                .render(&mut rpass.forget_lifetime(), &tris, &screen_descriptor);
        }

        for id in &full_output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }

        // Submit the recorded command buffer to the GPU and present the rendered swapchain frame.
        self.gpu.queue.submit(std::iter::once(encoder.finish()));
        output.present();
    }
}

/// Returns the default [`winit::window::WindowAttributes`] shared by native and web targets.
fn base_window_attributes() -> winit::window::WindowAttributes {
    Window::default_attributes()
        .with_title("fluid-rs — 2D Eulerian Fluid Simulator")
        .with_inner_size(winit::dpi::LogicalSize::new(1180.0, 860.0))
}

// ============================================================================
// Native Desktop ApplicationHandler (macOS / Linux / Windows)
// ============================================================================

/// Top-level [`winit::application::ApplicationHandler`] for native desktop platforms.
///
/// Because `winit` forbids creating an OS [`Window`] before the event loop emits `resumed()`,
/// `state` starts as `None` and is initialized synchronously via `pollster::block_on` once
/// `resumed()` fires.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub struct FluidApp {
    state: Option<AppState>,
}

#[cfg(not(target_arch = "wasm32"))]
impl ApplicationHandler for FluidApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }

        let window = Arc::new(
            event_loop
                .create_window(base_window_attributes())
                .expect("Failed to create OS window"),
        );

        let state = pollster::block_on(AppState::new(window))
            .expect("Failed to initialize GPU application state");
        self.state = Some(state);
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let Some(state) = &mut self.state {
            state.handle_window_event(event_loop, event);
        }
    }
}

// ============================================================================
// WebAssembly (Browser WebGPU) ApplicationHandler
// ============================================================================

/// Top-level [`winit::application::ApplicationHandler`] for WebAssembly (`wasm32`).
///
/// Unlike native desktop, browser WebGPU adapter/device requests return JavaScript `Promise`s
/// and cannot block the main thread. `resumed()` spawns the async initialization task onto the
/// browser microtask queue and delivers the ready [`AppState`] over `init_receiver`.
#[cfg(target_arch = "wasm32")]
#[derive(Default)]
pub struct FluidApp {
    state: Option<AppState>,
    init_receiver: Option<std::sync::mpsc::Receiver<AppState>>,
}

#[cfg(target_arch = "wasm32")]
impl ApplicationHandler for FluidApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        use wasm_bindgen::JsCast;
        use winit::platform::web::WindowAttributesExtWebSys;

        if self.state.is_some() {
            return;
        }

        // Locate `<canvas id="fluid-canvas">` in index.html and attach our winit window to it.
        let win = web_sys::window();
        let canvas = win
            .as_ref()
            .and_then(|w| w.document())
            .and_then(|d| d.get_element_by_id("fluid-canvas"))
            .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok());

        let mut window_attrs = base_window_attributes().with_canvas(canvas);
        if let Some(w) = &win
            && let (Ok(width), Ok(height)) = (w.inner_width(), w.inner_height())
            && let (Some(w_f), Some(h_f)) = (width.as_f64(), height.as_f64())
        {
            window_attrs = window_attrs
                .with_inner_size(winit::dpi::LogicalSize::new(w_f.max(320.0), h_f.max(240.0)));
        }
        let window = Arc::new(
            event_loop
                .create_window(window_attrs)
                .expect("Failed to create canvas window"),
        );

        let (tx, rx) = std::sync::mpsc::channel();
        self.init_receiver = Some(rx);
        wasm_bindgen_futures::spawn_local(async move {
            match AppState::new(window.clone()).await {
                Ok(mut state) => {
                    state.render_frame_immediately_on_web();
                    let _ = tx.send(state);
                    window.request_redraw();
                }
                Err(e) => log::error!("WASM initialization failed: {e:?}"),
            }
        });
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if self.state.is_none()
            && let Some(rx) = &self.init_receiver
            && let Ok(state) = rx.try_recv()
        {
            self.state = Some(state);
            self.init_receiver = None;
        }

        if let Some(state) = &mut self.state {
            state.handle_window_event(event_loop, event);
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if self.state.is_none()
            && let Some(rx) = &self.init_receiver
            && let Ok(state) = rx.try_recv()
        {
            self.state = Some(state);
            self.init_receiver = None;
        }
        if let Some(state) = &mut self.state {
            state.gpu.window.request_redraw();
        }
    }
}
