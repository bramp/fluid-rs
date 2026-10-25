//! Immediate-mode `egui` control panel and 2D screen-space canvas overlays.
//!
//! Separating the UI layout into its own module keeps [`crate::app`] focused on the
//! `winit` event loop and `wgpu` swapchain lifecycle.
//!
//! The sidebar is organized into four progressive disclosure sections:
//! 1. **Scene Preset & View Layer** (`MilkCoffee`, `RiverRocks`, `Guinness`, `Sandbox`, plus 3D/2D mode).
//! 2. **Canvas Tool** (`Pour & Stir`, `Draw Wall / Rock`, `Draw Source`, `Draw Drain`, `Eraser`).
//! 3. **Context-Sensitive Scene Physics** (shows only the sliders relevant to the active preset).
//! 4. **Solver Stages & Advanced CFD** (collapsible drawer for toggling individual Navier-Stokes passes).

use crate::app::AppState;
use crate::scenarios::ScenarioMode;
use crate::solver::MAX_PARTICLES;
use crate::uniforms::{BrushTool, DisplayMode};

/// Width in logical points of the docked `egui` control sidebar.
pub const SIDE_PANEL_WIDTH: f32 = 300.0;

/// One-shot user commands collected during an `egui` frame pass to be executed on GPU resources.
#[derive(Default)]
pub struct UiActions {
    /// Clear velocity, dye, and pressure textures while keeping obstacles/sources/drains.
    pub clear_liquid: bool,
    /// Erase all solid walls, boulders, sources, and drains from `obstacles`.
    pub clear_obstacles: bool,
    /// Advance the simulation by a single frame while paused.
    pub step_once: bool,
    /// Resize the 2D dye texture to a new resolution (`512`, `1024`, or `2048`).
    pub requested_dye_res: Option<u32>,
    /// Switch to or reset a scenario preset.
    pub requested_scenario: Option<ScenarioMode>,
    /// Switch between 3D Volumetric Mode (`Some(true)`) and 2D Classic Mode (`Some(false)`).
    pub requested_dimension_toggle: Option<bool>,
}

impl AppState {
    /// Builds the left-hand `egui` control sidebar, updates `self.canvas_rect_px` from the
    /// remaining window space, and draws the 2D screen-space brush cursor ring.
    pub fn build_ui(&mut self, ctx: &egui::Context) -> UiActions {
        let mut actions = UiActions::default();
        let dt_ms = ctx.input(|i| i.unstable_dt) * 1000.0;
        if dt_ms > 0.1 && dt_ms < 500.0 {
            self.frame_time_ms = self.frame_time_ms * 0.90 + dt_ms * 0.10;
        }

        egui::SidePanel::left("controls_panel")
            .default_width(SIDE_PANEL_WIDTH)
            .resizable(false)
            .show(ctx, |ui| {
                egui::ScrollArea::vertical().show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.heading("fluid-rs");
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let fps = (1000.0 / self.frame_time_ms.max(0.1)).min(999.0);
                            ui.small(format!("{fps:.0} FPS ({:.1} ms)", self.frame_time_ms))
                                .on_hover_text(
                                    "Exponentially smoothed frame rate and frame time (milliseconds per frame).",
                                );
                        });
                    });
                    ui.small("Interactive 3D & 2D Eulerian Fluid Simulator");

                    ui.horizontal(|ui| {
                        if ui
                            .selectable_label(self.is_3d_mode, "🧊 3D Volumetric")
                            .on_hover_text(
                                "Full 3D Navier-Stokes & Drift-Flux solver (64³ physics / 128³ dye) with 3D volumetric raymarching, webgpu-water free-surface waves & caustics, and Right-Click camera orbit.",
                            )
                            .clicked()
                            && !self.is_3d_mode
                        {
                            actions.requested_dimension_toggle = Some(true);
                        }
                        if ui
                            .selectable_label(!self.is_3d_mode, "🖼️ 2D Classic")
                            .on_hover_text(
                                "High-resolution 2D Eulerian solver (512² physics / 1024²–2048² dye) for ultra-crisp 2D cross-section experiments.",
                            )
                            .clicked()
                            && self.is_3d_mode
                        {
                            actions.requested_dimension_toggle = Some(false);
                        }
                    });
                    if self.is_3d_mode {
                        ui.small("🖱️ Left-Drag: Pour/Draw | Right-Drag: Orbit 3D | Scroll: Zoom");
                    }
                    ui.separator();

                    // ====================================================
                    // 1. Scene Preset & View Layer
                    // ====================================================
                    ui.label(egui::RichText::new("1. Scene Preset & View").strong())
                        .on_hover_text("Select a preset scenario or start from a blank sandbox.");

                    let prev_scenario = self.scenario_mode;
                    egui::ComboBox::from_id_salt("scenario_mode_combo")
                        .width(SIDE_PANEL_WIDTH - 28.0)
                        .selected_text(self.scenario_mode.label())
                        .show_ui(ui, |ui| {
                            for scen in ScenarioMode::ALL {
                                ui.selectable_value(&mut self.scenario_mode, scen, scen.label())
                                    .on_hover_text(scen.tooltip());
                            }
                        })
                        .response
                        .on_hover_text(self.scenario_mode.tooltip());
                    if self.scenario_mode != prev_scenario {
                        actions.requested_scenario = Some(self.scenario_mode);
                    }

                    ui.small(self.scenario_mode.summary());

                    ui.horizontal(|ui| {
                        let reset_label = match self.scenario_mode {
                            ScenarioMode::Guinness => "🍺 Re-Pour Fresh Pint",
                            _ => "🔄 Reset Preset",
                        };
                        if ui
                            .button(reset_label)
                            .on_hover_text(
                                "Restore this preset's initial fluid, dye/bubbles, and boundary layout.",
                            )
                            .clicked()
                        {
                            actions.requested_scenario = Some(self.scenario_mode);
                        }
                        let pause_label = if self.paused { "▶ Resume" } else { "⏸ Pause" };
                        if ui
                            .button(pause_label)
                            .on_hover_text("Pause or resume the simulation loop.")
                            .clicked()
                        {
                            self.paused = !self.paused;
                        }
                        if self.paused
                            && ui
                                .button("⏭ Step")
                                .on_hover_text("Advance by exactly one frame while paused.")
                                .clicked()
                        {
                            actions.step_once = true;
                        }
                    });

                    ui.add_space(4.0);
                    ui.label("View Layer")
                        .on_hover_text(
                            "Switch between artistic rendering and live physical debug heatmaps.",
                        );
                    egui::ComboBox::from_id_salt("display_mode_combo")
                        .width(SIDE_PANEL_WIDTH - 28.0)
                        .selected_text(self.display_mode.label())
                        .show_ui(ui, |ui| {
                            for mode in DisplayMode::ALL {
                                ui.selectable_value(&mut self.display_mode, mode, mode.label())
                                    .on_hover_text(mode.tooltip());
                            }
                        })
                        .response
                        .on_hover_text(self.display_mode.tooltip());

                    ui.checkbox(
                        &mut self.show_boundary_markers,
                        "Show Source, Drain & Brush Markers",
                    )
                    .on_hover_text(
                        "Highlights Liquid Sources (green directional chevrons), Drains (amber grates), and your active 2D brush circle on the canvas.",
                    );

                    // ====================================================
                    // 2. Canvas Drawing & Pouring Tools
                    // ====================================================
                    ui.separator();
                    ui.label(egui::RichText::new("2. Canvas Tool (Draw on Screen)").strong())
                        .on_hover_text(
                            "You can build or modify any scene by drawing walls, directional liquid sources, and drains directly on the canvas!",
                        );

                    ui.horizontal_wrapped(|ui| {
                        for tool in BrushTool::ALL {
                            if ui
                                .selectable_label(self.brush_tool == tool, tool.short_label())
                                .on_hover_text(tool.tooltip())
                                .clicked()
                            {
                                self.brush_tool = tool;
                            }
                        }
                    });
                    ui.small(self.brush_tool.tooltip());

                    ui.add(
                        egui::Slider::new(&mut self.splat_radius, 0.005..=0.08).text("Brush Size"),
                    )
                    .on_hover_text(
                        "Radius of the active pouring, wall, source, drain, or eraser brush.",
                    );

                    match self.brush_tool {
                        BrushTool::FluidAndDye => {
                            ui.add(
                                egui::Slider::new(&mut self.splat_force, 1.0..=50.0)
                                    .text("Stirring Force"),
                            )
                            .on_hover_text("How strongly dragging the mouse pushes the fluid.");
                        }
                        BrushTool::PaintSource => {
                            ui.add(
                                egui::Slider::new(
                                    &mut self.solver.params.inflow_velocity,
                                    15.0..=260.0,
                                )
                                .text("Source Jet Speed"),
                            )
                            .on_hover_text(
                                "Outflow speed of painted liquid sources (drag direction when painting sets the spray angle).",
                            );
                        }
                        _ => {}
                    }

                    if self.display_mode == DisplayMode::RawDye
                        || self.scenario_mode == ScenarioMode::Sandbox
                        || self.scenario_mode == ScenarioMode::RiverRocks
                    {
                        ui.horizontal(|ui| {
                            ui.label("Pour / Source Color");
                            ui.color_edit_button_rgb(&mut self.splat_color).on_hover_text(
                                "Pigment color injected by 'Pour & Stir' and custom 'Liquid Sources'.",
                            );
                        });
                    }

                    ui.horizontal(|ui| {
                        if ui
                            .button("Clear Liquid")
                            .on_hover_text(
                                "Empty all velocity, dye, and pressure while keeping walls, sources, and drains intact.",
                            )
                            .clicked()
                        {
                            actions.clear_liquid = true;
                        }
                        if ui
                            .button("Clear All Walls/Sources")
                            .on_hover_text(
                                "Erase all solid rocks, walls, liquid sources, and drains from the canvas.",
                            )
                            .clicked()
                        {
                            actions.clear_obstacles = true;
                        }
                    });

                    // ====================================================
                    // 3. Context-Sensitive Scene Physics
                    // ====================================================
                    ui.separator();
                    self.build_scenario_physics_ui(ui);

                    // ====================================================
                    // 4. Collapsible Solver Stages & Advanced CFD
                    // ====================================================
                    ui.separator();
                    self.build_advanced_cfd_ui(ui, &mut actions);

                    ui.separator();
                    ui.small(format!(
                        "Physics: {}×{}×{} | Dye: {}×{}×{}",
                        self.solver.velocity.width,
                        self.solver.velocity.height,
                        self.solver.velocity.depth,
                        self.solver.dye.width,
                        self.solver.dye.height,
                        self.solver.dye.depth,
                    ));
                });
            });

        // `available_rect()` is the logical area left over after docking the left SidePanel.
        // Multiply by `pixels_per_point` (HiDPI / Retina scale factor) to get physical pixels.
        let available = ctx.available_rect();
        let ppp = ctx.pixels_per_point();
        self.canvas_rect_px = egui::Rect::from_min_max(
            egui::pos2(available.min.x * ppp, available.min.y * ppp),
            egui::pos2(available.max.x * ppp, available.max.y * ppp),
        );

        self.draw_2d_cursor_ring(ctx, available);
        actions
    }

    /// Renders the context-sensitive Section 3 sliders for the active [`ScenarioMode`].
    fn build_scenario_physics_ui(&mut self, ui: &mut egui::Ui) {
        match self.scenario_mode {
            ScenarioMode::MilkCoffee => {
                ui.label(egui::RichText::new("3. Coffee & Milk Physics").strong());
                ui.add(
                    egui::Slider::new(&mut self.solver.params.dye_diffusion, 0.0..=0.25)
                        .text("Milk Blending (Diffusion)"),
                )
                .on_hover_text(
                    "Fickian molecular diffusion rate (κ): spreads milk into neighboring espresso cells while conserving 100% of milk mass.",
                );
                ui.add_enabled(
                    self.solver.enable_buoyancy,
                    egui::Slider::new(&mut self.solver.params.ambient_density, 0.0..=0.8)
                        .text("Mug Thermal Circulation"),
                )
                .on_hover_text(
                    "Gentle hot-mug convection (warm espresso rising in the center, cooler espresso sinking at the walls) that continues folding milk at rest.",
                );
                ui.add_enabled(
                    self.solver.enable_buoyancy,
                    egui::Slider::new(&mut self.solver.params.buoyancy_alpha, 0.0..=3.0)
                        .text("Milk Weight (Gravity)"),
                )
                .on_hover_text("Downward gravitational pull on dense poured milk.");
                ui.add_enabled(
                    self.solver.enable_vorticity_confinement,
                    egui::Slider::new(&mut self.solver.params.vorticity_strength, 0.0..=50.0)
                        .text("Swirl Crispness (Vorticity)"),
                )
                .on_hover_text(
                    "Amplifies fine rotational eddies so cream ribbons roll up into fractal curls.",
                );
                ui.add(
                    egui::Slider::new(&mut self.solver.params.velocity_dissipation, 0.95..=1.0)
                        .text("Momentum Coasting"),
                )
                .on_hover_text(
                    "How long the coffee keeps swirling after you release the mouse (1.0 = no friction).",
                );
            }
            ScenarioMode::RiverRocks => {
                ui.label(egui::RichText::new("3. River & Vortex Street Physics").strong());
                ui.add(
                    egui::Slider::new(&mut self.solver.params.inflow_velocity, 10.0..=260.0)
                        .text("River Current Speed"),
                )
                .on_hover_text(
                    "Upstream hydrostatic pressure head driving the river from the Left Source (green) to the Right Drain (amber).",
                );
                ui.add_enabled(
                    self.solver.enable_vorticity_confinement,
                    egui::Slider::new(&mut self.solver.params.vorticity_strength, 0.0..=50.0)
                        .text("Eddy Shedding (Vorticity)"),
                )
                .on_hover_text(
                    "Controls the strength of alternating von Kármán vortices shedding behind boulders.",
                );
                ui.add(
                    egui::Slider::new(&mut self.solver.params.dye_diffusion, 0.0..=0.15)
                        .text("Stream Mixing (Diffusion)"),
                )
                .on_hover_text(
                    "How quickly the 7 colored river ribbons blend into each other downstream.",
                );
                ui.add(
                    egui::Slider::new(&mut self.solver.params.velocity_dissipation, 0.95..=1.0)
                        .text("Channel Drag (Coasting)"),
                )
                .on_hover_text("Per-frame momentum retention along the river bed.");
                if ui
                    .checkbox(
                        &mut self.solver.enable_surface_waves,
                        "Propagating Surface Waves & Splashes",
                    )
                    .on_hover_text(
                        "Solves the 2D Shallow-Water Wave PDE (D²h/Dt² = c²∇²h) so bow waves ahead of rocks, vortex-street ripples, and mouse click splashes radiate across the water and reflect off cylinders!",
                    )
                    .changed()
                    && !self.solver.enable_surface_waves
                {
                    self.solver.waves.clear(&self.gpu.queue, 16);
                }
            }
            ScenarioMode::Guinness => {
                ui.label(egui::RichText::new("3. Guinness Settling Physics").strong());
                ui.add(
                    egui::Slider::new(&mut self.solver.params.bubble_slip_velocity, 0.0..=0.25)
                        .text("Bubble Slip Speed (v₀)"),
                )
                .on_hover_text(
                    "Unhindered upward terminal slip speed v₀ in the Conservative Finite-Volume Richardson-Zaki drift-flux equation J(φ) = -v₀ φ (1 - φ)^n.",
                );
                ui.add(
                    egui::Slider::new(&mut self.solver.params.foam_yield_viscosity, 0.0..=1.0)
                        .text("Foam Yield Stress (τ_y)"),
                )
                .on_hover_text(
                    "Bingham / Herschel-Bulkley yield viscosity when bubble packing φ exceeds close-packing (φ > 0.58), locking the foam head into a self-supporting cap.",
                );
                ui.add_enabled(
                    self.solver.enable_buoyancy,
                    egui::Slider::new(&mut self.solver.params.buoyancy_beta, 0.0..=4.5)
                        .text("Bubble Buoyancy Lift (β)"),
                )
                .on_hover_text(
                    "Upward Boussinesq lift where bubble density exceeds the horizontal slice mean.",
                );
                ui.add_enabled(
                    self.solver.enable_buoyancy,
                    egui::Slider::new(&mut self.solver.params.buoyancy_alpha, 0.0..=3.5)
                        .text("Wall Cascade Sink (α)"),
                )
                .on_hover_text(
                    "Downward Boycott gravity-current strength in the bubble-depleted film along the outward-sloping pint glass walls.",
                );
                ui.add_enabled(
                    self.solver.enable_vorticity_confinement,
                    egui::Slider::new(&mut self.solver.params.vorticity_strength, 0.0..=40.0)
                        .text("Wave Roll Instability (ε)"),
                )
                .on_hover_text(
                    "Vorticity confinement along the shear layer between the descending wall film and rising core.",
                );
                ui.add(
                    egui::Slider::new(&mut self.solver.params.particle_count, 0..=MAX_PARTICLES)
                        .text("Micro-Bubble Particles"),
                )
                .on_hover_text(
                    "Number of sub-grid Lagrangian GPU tracer particles advected alongside the Eulerian field.",
                );
            }
            ScenarioMode::Sandbox => {
                ui.label(egui::RichText::new("3. Sandbox Fluid Physics").strong());
                ui.add(
                    egui::Slider::new(&mut self.solver.params.inflow_velocity, 10.0..=260.0)
                        .text("Source Inflow Speed"),
                )
                .on_hover_text(
                    "Flow speed of any Liquid Sources (green chevrons) you draw on the canvas.",
                );
                ui.add_enabled(
                    self.solver.enable_vorticity_confinement,
                    egui::Slider::new(&mut self.solver.params.vorticity_strength, 0.0..=50.0)
                        .text("Swirl & Eddies (Vorticity)"),
                )
                .on_hover_text("Rotational booster force around vortex cores.");
                ui.add(
                    egui::Slider::new(&mut self.solver.params.kinematic_viscosity, 0.0..=0.25)
                        .text("Kinematic Viscosity (ν)"),
                )
                .on_hover_text(
                    "Navier-Stokes Newtonian momentum diffusion (ν∇²u) creating physical boundary layers.",
                );
                ui.add(
                    egui::Slider::new(&mut self.solver.params.bubble_slip_velocity, 0.0..=0.25)
                        .text("Drift-Flux Slip (v₀)"),
                )
                .on_hover_text(
                    "Enable > 0 to activate Conservative Richardson-Zaki hindered settling and Boycott cascades in your custom container!",
                );
                ui.add(
                    egui::Slider::new(&mut self.solver.params.dye_diffusion, 0.0..=0.25)
                        .text("Dye Mixing (Diffusion)"),
                )
                .on_hover_text("Mass-conserving Laplacian diffusion rate.");
                ui.add(
                    egui::Slider::new(&mut self.solver.params.dye_dissipation, 0.98..=1.0)
                        .text("Dye Retention"),
                )
                .on_hover_text("1.0 = dye never fades; < 1.0 = dye slowly fades out.");
                ui.add_enabled(
                    self.solver.enable_buoyancy,
                    egui::Slider::new(&mut self.solver.params.buoyancy_alpha, 0.0..=3.5)
                        .text("Downward Gravity (α)"),
                )
                .on_hover_text("Pulls dense dye downward (+Y).");
                ui.add_enabled(
                    self.solver.enable_buoyancy,
                    egui::Slider::new(&mut self.solver.params.buoyancy_beta, 0.0..=4.5)
                        .text("Upward Thermal Lift (β)"),
                )
                .on_hover_text("Lifts buoyant dye upward (-Y).");
            }
        }
    }

    /// Renders Section 4 (collapsible Navier-Stokes operator-splitting toggles and numerical controls).
    fn build_advanced_cfd_ui(&mut self, ui: &mut egui::Ui, actions: &mut UiActions) {
        egui::CollapsingHeader::new(
            egui::RichText::new("4. Solver Stages & Advanced CFD").strong(),
        )
        .default_open(false)
        .show(ui, |ui| {
            ui.small(
                "Toggle individual Navier-Stokes operator-splitting passes to see how each mathematical term works:",
            );
            ui.checkbox(
                &mut self.solver.enable_vorticity_confinement,
                "Vorticity Confinement (Swirl Boost)",
            )
            .on_hover_text(
                "Computes curl ω = ∇ × u and injects a tangential booster force f_vort = ε(N × ω) to restore fine turbulent swirls.",
            );
            ui.checkbox(
                &mut self.solver.enable_velocity_advection,
                "Velocity Self-Advection (Momentum)",
            )
            .on_hover_text(
                "Solves ∂u/∂t + (u · ∇)u = 0 so momentum carries itself across the grid.",
            );
            ui.checkbox(
                &mut self.solver.enable_pressure_projection,
                "Incompressibility (∇·u = 0 Projection)",
            )
            .on_hover_text(
                "Solves ∇²p = ∇·u* and subtracts ∇p. Uncheck to see Milestone 2's compressible Burgers shockwaves!",
            );
            ui.checkbox(
                &mut self.solver.enable_dye_advection,
                "Dye & Bubble Transport",
            )
            .on_hover_text("Advects the high-resolution dye/bubble texture along the velocity field.");
            ui.checkbox(
                &mut self.solver.enable_obstacles,
                "Solid Wall & Rock Collisions",
            )
            .on_hover_text(
                "Enforces u = 0 inside solid walls/rocks and ∂p/∂n = 0 pressure mirroring. Uncheck to let fluid pass ghost-like through walls!",
            );
            ui.checkbox(
                &mut self.solver.enable_buoyancy,
                "Buoyancy & Gravity Forces",
            )
            .on_hover_text("Enables Boussinesq gravity, thermal lift, and Boycott convection.");
            if ui
                .checkbox(
                    &mut self.solver.enable_surface_waves,
                    "2D Shallow-Water Wave PDE (waves.wgsl)",
                )
                .on_hover_text(
                    "Evolves free-surface height h and vertical velocity vh via Dvh/Dt = c²∇²h - γvh + S_flow + S_splash with Neumann wave reflection at solid obstacles.",
                )
                .changed()
                && !self.solver.enable_surface_waves
            {
                self.solver.waves.clear(&self.gpu.queue, 16);
            }

            ui.separator();
            ui.label("Numerical Schemes & Rheology");
            let mut rk2_bool = self.solver.params.enable_rk2 != 0;
            if ui
                .checkbox(&mut rk2_bool, "RK2 Midpoint Streamline Trace")
                .on_hover_text(
                    "Uses 2nd-order Runge-Kutta midpoint velocity evaluation (x_mid = x - 0.5*dt*u) to follow curved streamlines around vortices and boulders without centrifugal drift.",
                )
                .changed()
            {
                self.solver.params.enable_rk2 = u32::from(rk2_bool);
            }
            ui.checkbox(
                &mut self.solver.enable_maccormack_advection,
                "2nd-Order MacCormack Advection",
            )
            .on_hover_text(
                "Reverses first-order numerical blur via forward-backward error correction clamped to local extrema.",
            );
            ui.checkbox(&mut self.use_f32_bilerp, "32-Bit Smooth Interpolation")
                .on_hover_text(
                    "Uncheck to simulate 8-bit hardware texture sampler weight quantization (1/256 texel steps).",
                );
            ui.checkbox(
                &mut self.solver.enable_sor_pressure,
                "Red-Black SOR Pressure Solver",
            )
            .on_hover_text(
                "Uses Red-Black checkerboard Gauss-Seidel with Successive Over-Relaxation (ω) for 5x-10x faster global pressure convergence than standard Jacobi.",
            );
            ui.add_enabled(
                self.solver.enable_pressure_projection && self.solver.enable_sor_pressure,
                egui::Slider::new(&mut self.solver.params.sor_omega, 1.0..=1.85)
                    .text("SOR Omega (ω)"),
            )
            .on_hover_text(
                "Over-relaxation factor ω (1.0 = Gauss-Seidel, ~1.65 = rapid SOR convergence).",
            );
            ui.add_enabled(
                self.solver.enable_pressure_projection,
                egui::Checkbox::new(
                    &mut self.solver.warm_start_pressure,
                    "Warm-Start Pressure Guess",
                ),
            )
            .on_hover_text("Reuses the previous frame's pressure solution to accelerate convergence.");
            ui.add_enabled(
                self.solver.enable_pressure_projection,
                egui::Slider::new(&mut self.solver.jacobi_iterations, 0..=80)
                    .text("Pressure Solver Steps"),
            )
            .on_hover_text("Number of Poisson relaxation passes per frame.");
            ui.add(
                egui::Slider::new(&mut self.solver.params.kinematic_viscosity, 0.0..=0.25)
                    .text("Kinematic Viscosity (ν)"),
            )
            .on_hover_text(
                "Newtonian momentum diffusion (ν∇²u) that conserves interior momentum while creating Prandtl boundary layers along solid walls.",
            );
            ui.add(
                egui::Slider::new(&mut self.solver.params.hindered_settling_exp, 1.0..=4.0)
                    .text("Richardson-Zaki Exp (n)"),
            )
            .on_hover_text("Exponent n in hindered settling flux J(φ) = -v₀ φ (1 - φ)^n.");
            ui.add(
                egui::Slider::new(&mut self.solver.params.particle_count, 0..=MAX_PARTICLES)
                    .text("Tracer Particles"),
            )
            .on_hover_text("Number of sub-grid Lagrangian GPU tracer particles (0 to disable).");
            ui.add(
                egui::Slider::new(&mut self.solver.params.dt, 0.001..=0.05).text("Timestep (dt)"),
            )
            .on_hover_text("Simulation timestep Δt in seconds per frame.");

            if self.solver.velocity.depth > 1 {
                ui.horizontal(|ui| {
                    ui.label("3D Dye Grid:")
                        .on_hover_text(
                            "Resolution of the 3D volumetric dye/bubble texture (64³ = 262k voxels for 60+ FPS; 128³ = 2.1M voxels for ultra detail).",
                        );
                    let current_dye = self.solver.dye.width;
                    for res in [64u32, 96, 128] {
                        if ui
                            .selectable_label(current_dye == res, format!("{res}³"))
                            .on_hover_text(format!(
                                "Switch 3D dye volume resolution to {res}×{res}×{res}."
                            ))
                            .clicked()
                            && current_dye != res
                        {
                            actions.requested_dye_res = Some(res);
                        }
                    }
                });
            } else {
                ui.horizontal(|ui| {
                    ui.label("Dye Grid:")
                        .on_hover_text(
                            "Decoupled resolution of the 2D/2.5D visual dye texture.",
                        );
                    let current_dye = self.solver.dye.width;
                    for res in [512u32, 1024, 2048] {
                        if ui
                            .selectable_label(current_dye == res, format!("{res}²"))
                            .on_hover_text(format!(
                                "Switch dye texture resolution to {res}×{res}."
                            ))
                            .clicked()
                            && current_dye != res
                        {
                            actions.requested_dye_res = Some(res);
                        }
                    }
                });
            }
        });
    }

    /// Draws an anti-aliased 2D brush cursor circle directly over the canvas at the mouse pointer.
    fn draw_2d_cursor_ring(&self, ctx: &egui::Context, available: egui::Rect) {
        if self.show_boundary_markers
            && let Some(pointer_pos) = ctx.input(|i| i.pointer.hover_pos())
            && available.contains(pointer_pos)
        {
            let active_tool = if !self.is_3d_mode && self.right_mouse_down {
                BrushTool::PaintObstacle
            } else {
                self.brush_tool
            };
            let scale_mult = if active_tool == BrushTool::FluidAndDye {
                1.0
            } else {
                1.5
            };
            let radius_pts = (self.splat_radius * scale_mult * available.height()).max(4.0);
            let ring_color = match active_tool {
                BrushTool::FluidAndDye => egui::Color32::from_rgba_unmultiplied(242, 235, 217, 175),
                BrushTool::PaintObstacle => {
                    egui::Color32::from_rgba_unmultiplied(166, 184, 204, 195)
                }
                BrushTool::EraseObstacle => egui::Color32::from_rgba_unmultiplied(255, 77, 77, 195),
                BrushTool::PaintSource => egui::Color32::from_rgba_unmultiplied(38, 250, 179, 195),
                BrushTool::PaintDrain => egui::Color32::from_rgba_unmultiplied(250, 115, 51, 195),
            };
            ctx.layer_painter(egui::LayerId::new(
                egui::Order::Background,
                egui::Id::new("cursor_ring_overlay"),
            ))
            .with_clip_rect(available)
            .circle_stroke(
                pointer_pos,
                radius_pts,
                egui::Stroke::new(1.5_f32, ring_color),
            );
        }
    }
}
