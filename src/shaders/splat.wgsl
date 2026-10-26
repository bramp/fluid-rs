// Splat compute shader: injects radial Gaussian impulses of velocity and dye pigment
// at the cursor position when the user drags the mouse.

@group(0) @binding(0) var<uniform> params: SimParams;
@group(0) @binding(1) var vel_in: texture_3d<f32>;
@group(0) @binding(2) var vel_out: texture_storage_3d<rgba32float, write>;
@group(0) @binding(3) var dye_in: texture_3d<f32>;
@group(0) @binding(4) var dye_out: texture_storage_3d<rgba32float, write>;
@group(0) @binding(5) var obs_in: texture_3d<f32>;
@group(0) @binding(6) var obs_out: texture_storage_3d<rgba32float, write>;

// Evaluates an isotropic 2D/3D Gaussian falloff $\exp(-\|\mathbf{x} - \mathbf{c}\|^2 / r^2)$.
// In 3D mode, stretches the Z falloff (`diff.z *= 0.35`) so pouring/stirring reaches deep into the 3D mug!
fn gaussian_splat_3d(uvw: vec3<f32>, center: vec3<f32>, radius: f32, aspect: f32) -> f32 {
    var diff = uvw - center;
    diff.x *= aspect;
    if !is_3d_mode() {
        diff.z = 0.0;
    } else {
        diff.z *= 0.35;
    }
    let dist_sq = dot(diff, diff);
    return exp(-dist_sq / max(radius * radius, 1e-6));
}

// Computes the shortest aspect-corrected vector from point `p` to the line segment `[a, b]`.
fn vector_to_segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, aspect: f32) -> vec2<f32> {
    let pa = vec2<f32>((p.x - a.x) * aspect, p.y - a.y);
    let ba = vec2<f32>((b.x - a.x) * aspect, b.y - a.y);
    let len_sq = dot(ba, ba);
    if len_sq < 1e-8 {
        return pa;
    }
    let h = clamp(dot(pa, ba) / len_sq, 0.0, 1.0);
    return pa - ba * h;
}

@compute @workgroup_size(8, 8, 1)
fn paint_obstacles(@builtin(global_invocation_id) id: vec3<u32>) {
    let s_dims = vec3<u32>(sim_dims());
    if id.x >= s_dims.x || id.y >= s_dims.y || id.z >= s_dims.z {
        return;
    }

    let coords = vec3<i32>(id);
    var obs = textureLoad(obs_in, coords, 0);

    if params.splat_active != 0u && params.obstacle_brush_mode != 0u {
        let uvw = texel_to_uvw(coords, inv_sim_dims());
        let aspect = params.sim_size.x * params.inv_sim_size.y;
        let seg_vec = vector_to_segment(uvw.xy, params.splat_vel, params.splat_pos, aspect);
        let dz = select(0.0, (uvw.z - params.splat_pos_z) * 0.45, is_3d_mode());
        let dist = sqrt(dot(seg_vec, seg_vec) + dz * dz);
        let brush_r = params.splat_radius * 1.5;
        let aa_width = params.inv_sim_size.y * 1.5;

        if dist <= brush_r + aa_width {
            if params.obstacle_brush_mode == 1u {
                let coverage = smoothstep(brush_r + aa_width, brush_r - aa_width, dist);
                let norm_r = clamp(dist / max(brush_r, 1e-5), 0.0, 1.0);
                let n = select(vec2<f32>(0.0), seg_vec / max(length(seg_vec), 1e-5), length(seg_vec) > 1e-5);
                let dome = sqrt(max(1.0 - norm_r * norm_r, 0.0));
                if coverage > obs.x || dome > obs.w || obs.y != 0.0 {
                    obs = vec4<f32>(max(obs.x, coverage), 0.0, n.x, max(obs.w, dome));
                }
            } else if params.obstacle_brush_mode == 2u {
                obs = vec4<f32>(0.0);
            } else if params.obstacle_brush_mode == 3u && dist <= brush_r {
                let drag = params.splat_pos - params.splat_vel;
                let drag_len = length(drag);
                var dir = vec2<f32>(1.0, 0.0);
                if drag_len > 1e-4 {
                    dir = drag / drag_len;
                } else if abs(obs.z) + abs(obs.w) > 0.1 {
                    dir = normalize(obs.zw);
                } else if params.scenario_mode == 2u {
                    dir = vec2<f32>(0.0, -1.0);
                }
                obs = vec4<f32>(0.0, 1.0, dir.x, dir.y);
            } else if params.obstacle_brush_mode == 4u && dist <= brush_r {
                obs = vec4<f32>(0.0, -1.0, 0.0, 0.0);
            }
        }
    }

    textureStore(obs_out, coords, obs);
}

@compute @workgroup_size(8, 8, 1)
fn splat_velocity(@builtin(global_invocation_id) id: vec3<u32>) {
    let s_dims = vec3<u32>(sim_dims());
    if id.x >= s_dims.x || id.y >= s_dims.y || id.z >= s_dims.z {
        return;
    }

    let coords = vec3<i32>(id);
    let obs = textureLoad(obs_in, coords, 0);
    if is_obstacle_solid(obs) {
        textureStore(vel_out, coords, vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    var vel = textureLoad(vel_in, coords, 0);
    let uvw = texel_to_uvw(coords, inv_sim_dims());

    if is_source_cell(obs) && params.scenario_mode != 1u {
        let spray_dir = obs.zw;
        let target_vel = spray_dir * max(params.inflow_velocity, 90.0);
        vel = vec4<f32>(mix(vel.xy, target_vel, 0.15), vel.z * 0.85, 1.0);
    }

    if params.splat_active != 0u && params.obstacle_brush_mode == 0u {
        let aspect = params.sim_size.x * params.inv_sim_size.y;
        let center = vec3<f32>(params.splat_pos, params.splat_pos_z);
        let weight = gaussian_splat_3d(uvw, center, params.splat_radius, aspect);
        // In 3D mode, also impart a subtle 3D radial/axial swirl component so mouse strokes
        // excite full 3D vortex rings!
        let vz_impulse = select(0.0, (uvw.z - params.splat_pos_z) * length(params.splat_vel) * 0.35, is_3d_mode());
        vel = vec4<f32>(vel.xy + params.splat_vel * weight, vel.z + vz_impulse * weight, 1.0);
    }

    textureStore(vel_out, coords, vel);
}

@compute @workgroup_size(8, 8, 1)
fn splat_dye(@builtin(global_invocation_id) id: vec3<u32>) {
    let d_dims = vec3<u32>(dye_dims());
    if id.x >= d_dims.x || id.y >= d_dims.y || id.z >= d_dims.z {
        return;
    }

    let coords = vec3<i32>(id);
    let uvw = texel_to_uvw(coords, inv_dye_dims());
    var dye = textureLoad(dye_in, coords, 0);
    let obs_here = trilerp(obs_in, uvw, sim_dims());

    // Only absorb dye at user-painted drains outside the River's open right outflow edge (`uvw.x < 0.96`).
    // In `RiverRocks` mode, dye at the right edge already flows smoothly out of the open boundary!
    if is_drain_cell(obs_here) && (params.scenario_mode != 1u || uvw.x < 0.95) {
        dye *= 0.65;
    }

    // Milestone 13: River Surface Bubbles, Whitewater Foam & Wake Air Entrainment!
    // In `RiverRocks` mode (`scenario_mode == 1`), air bubbles (`dye.a`) are entrained:
    // 1. In the splashing bow-wave collar & separation shoulder around each cylinder (`obs_collar`), and
    // 2. In high-shear wake eddies immediately downstream of boulders (`obs_upstream > 0.1`).
    if params.scenario_mode == 1u && !is_obstacle_solid(obs_here) {
        let local_vel = trilerp(vel_in, uvw, sim_dims()).xyz;
        let speed = length(local_vel);
        let s_dims = sim_dims();

        // Check if there is a boulder 2..6 simulation texels upstream (`-X`) or beside (`±Y`) this point:
        let obs_up1 = trilerp(obs_in, uvw - vec3<f32>(params.inv_sim_size.x * 3.0, 0.0, 0.0), s_dims).x;
        let obs_up2 = trilerp(obs_in, uvw - vec3<f32>(params.inv_sim_size.x * 7.0, 0.0, 0.0), s_dims).x;
        let obs_yp  = trilerp(obs_in, uvw + vec3<f32>(0.0, params.inv_sim_size.y * 3.5, 0.0), s_dims).x;
        let obs_yn  = trilerp(obs_in, uvw - vec3<f32>(0.0, params.inv_sim_size.y * 3.5, 0.0), s_dims).x;
        let near_rock = max(max(obs_up1, obs_up2 * 0.8), max(obs_yp, obs_yn));

        if near_rock > 0.08 && speed > 20.0 {
            // Sub-grid cellular bubble texture so whitewater looks like aerated foam clusters rather than flat paint:
            let p_grid = uvw.xy * params.dye_size * 0.35;
            let bubble_tex = 0.55 + 0.45 * sin(p_grid.x * 3.7 + p_grid.y * 2.3) * cos(p_grid.x * 2.1 - p_grid.y * 4.1);
            let wake_foam = clamp((speed - 20.0) * 0.0045, 0.0, 0.35) * smoothstep(0.08, 0.40, near_rock) * bubble_tex;
            dye.a = clamp(dye.a + wake_foam, 0.0, 1.0);
        }
        // Whitewater surface bubbles persist long enough to trail down the von Kármán vortex street (`0.9965`).
        dye.a *= 0.9965;
    }

    let is_river_left_inlet = params.scenario_mode == 1u && uvw.x < 0.04 && uvw.y > 0.06 && uvw.y < 0.94;
    if is_source_cell(obs_here) || is_river_left_inlet {
        let local_vel = trilerp(vel_in, uvw, sim_dims()).xy;
        let spray_dir = select(vec2<f32>(1.0, 0.0), normalize(obs_here.zw), length(obs_here.zw) > 0.1);
        let forward_speed = dot(local_vel, spray_dir);
        let flow_gate = clamp(forward_speed / max(params.inflow_velocity * 0.4, 15.0), 0.0, 1.0);

        if is_river_left_inlet {
            if flow_gate > 0.01 {
                let band_coord = uvw.y * 9.0;
                let band_idx = i32(floor(band_coord));
                let band_frac = fract(band_coord);
                let profile = smoothstep(0.18, 0.32, band_frac) * (1.0 - smoothstep(0.68, 0.82, band_frac));

                var target_dye = vec4<f32>(0.0);
                if band_idx >= 1 && band_idx <= 7 {
                    var stream_col = vec3<f32>(0.15, 0.78, 0.92);
                    if (band_idx & 1) == 0 {
                        stream_col = vec3<f32>(0.96, 0.62, 0.22);
                    }
                    if band_idx == 4 {
                        stream_col = vec3<f32>(0.25, 0.92, 0.62);
                    }
                    target_dye = vec4<f32>(stream_col * profile * 1.15, 0.0);
                }
                // Continuous left-edge Dirichlet boundary condition for the 7 river ribbons (`mix = 1.0` at `x = 0`)
                // so advection never leaves dark/aliased gaps between frames!
                let edge_blend = clamp(smoothstep(0.04, 0.01, uvw.x) * flow_gate, 0.0, 1.0);
                dye = mix(dye, target_dye, edge_blend);
            }
        } else if params.bubble_slip_velocity > 0.0 {
            dye.a = mix(dye.a, 1.0, 0.25);
        } else {
            dye = mix(dye, params.splat_color, max(flow_gate, 0.25) * 0.30);
        }
    }

    if params.splat_active != 0u && params.obstacle_brush_mode == 0u {
        let aspect = params.dye_size.x * params.inv_dye_size.y;
        let center = vec3<f32>(params.splat_pos, params.splat_pos_z);
        let weight = gaussian_splat_3d(uvw, center, params.splat_radius, aspect);
        if params.bubble_slip_velocity > 0.0 {
            dye.a = clamp(dye.a + weight * 0.45, 0.0, 1.0);
        } else {
            // In `RiverRocks` mode (`scenario_mode == 1`), mouse splashes also entrain a burst
            // of whitewater surface bubbles (`dye.a`) at the splash impact!
            let splash_foam = select(0.0, weight * 0.35, params.scenario_mode == 1u);
            let added = vec4<f32>(params.splat_color.rgb * weight, splash_foam);
            dye = clamp(dye + added, vec4<f32>(0.0), vec4<f32>(4.0, 4.0, 4.0, 1.0));
        }
    }

    textureStore(dye_out, coords, dye);
}
