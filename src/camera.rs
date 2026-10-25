//! 3D Orbit Camera and ray-volume intersection math for interactive 3D fluid manipulation.
//!
//! When `fluid-rs` runs in **3D Volumetric Mode**, the fluid volume occupies the world-space
//! cube `[-0.48, 0.48]^3` centered at the origin `(0, 0, 0)`, with `+Y` pointing upward.
//!
//! This module provides [`screen_uv_to_volume_uvw`], which casts a perspective ray from the
//! user's 2D mouse cursor (`uv` in `[0, 1]^2`) through the 3D orbit camera (`yaw`, `pitch`,
//! `distance`) and intersects the active container geometry:
//! - **River with Rocks (`ScenarioMode::RiverRocks`)**: Intersects the horizontal water surface plane (`y = 0.16`).
//! - **Milk in Coffee (`ScenarioMode::MilkCoffee`) & Guinness (`ScenarioMode::Guinness`)**:
//!   Intersects the front wall of the cylindrical vessel ($x^2 + z^2 = R^2$) or top meniscus ($y = 0.43$).
//! - **Custom Sandbox (`ScenarioMode::Sandbox`)**: Intersects the front face of the `[-0.48, 0.48]^3` bounding box.

use glam::{Vec2, Vec3};

use crate::scenarios::ScenarioMode;
use crate::uniforms::SimParams;

/// Vertical field-of-view scale factor ($\cot(\text{FOV}_y / 2) \approx 1.75$, corresponding to $\sim 59^\circ$ FOV).
///
/// Must match `const fov_scale = 1.75;` in `src/shaders/render_3d.wgsl` and `src/shaders/particles.wgsl`.
pub const CAMERA_FOV_SCALE: f32 = 1.75;

/// Projects a 2D canvas cursor coordinate `uv` (`[0.0, 1.0]^2`, top-left origin) into normalized
/// 3D texture coordinates `uvw` (`[0.0, 1.0]^3`) inside the simulation volume.
///
/// In **2D Classic Mode** (`!is_3d_mode`), this simply returns `(uv.x, uv.y, 0.5)`.
pub fn screen_uv_to_volume_uvw(
    uv: Vec2,
    is_3d_mode: bool,
    scenario: ScenarioMode,
    params: &SimParams,
) -> Vec3 {
    if !is_3d_mode {
        return Vec3::new(uv.x, uv.y, 0.5);
    }

    let yaw = params.camera_yaw;
    let pitch = params.camera_pitch;
    let dist = params.camera_distance.max(0.8);

    // Spherical-to-Cartesian camera position on the orbit sphere around `(0, 0, 0)`.
    let cam_dir = Vec3::new(
        pitch.cos() * yaw.sin(),
        pitch.sin(),
        pitch.cos() * yaw.cos(),
    );
    let ro = cam_dir * dist;
    let forward = (-ro).normalize_or_zero();
    let right = forward.cross(Vec3::Y).normalize_or_zero();
    let up = right.cross(forward);

    let ndc = Vec2::new(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let rd = (forward * CAMERA_FOV_SCALE + right * ndc.x + up * ndc.y).normalize_or_zero();

    // 1. In `RiverRocks` mode (`ScenarioMode::RiverRocks`), intersect the shallow horizontal water surface plane `y = -0.08`:
    if scenario == ScenarioMode::RiverRocks && rd.y.abs() > 1e-3 {
        let t_water = ((-0.08 - ro.y) / rd.y).max(0.1);
        let hit_p = ro + rd * t_water;
        return Vec3::new(
            (hit_p.x + 0.5).clamp(0.02, 0.98),
            (hit_p.z + 0.5).clamp(0.02, 0.98),
            0.5,
        );
    }

    // 2. Intersect the `[-0.48, 0.48]^3` bounding cube (slab method) as our baseline 3D target:
    let inv_rd = Vec3::new(
        1.0 / if rd.x.abs() < 1e-6 { 1e-6 } else { rd.x },
        1.0 / if rd.y.abs() < 1e-6 { 1e-6 } else { rd.y },
        1.0 / if rd.z.abs() < 1e-6 { 1e-6 } else { rd.z },
    );
    let t0 = (Vec3::splat(-0.48) - ro) * inv_rd;
    let t1 = (Vec3::splat(0.48) - ro) * inv_rd;
    let tmin = t0.min(t1);
    let tmax = t0.max(t1);
    let t_near = tmin.x.max(tmin.y).max(tmin.z).max(0.0);
    let t_far = tmax.x.min(tmax.y).min(tmax.z);

    let mut hit_p = if t_near < t_far {
        ro + rd * (t_near + 0.12 * (t_far - t_near))
    } else {
        let denom = rd.dot(forward).max(0.1);
        ro + rd * (-ro.dot(forward) / denom)
    };

    // 3. For cylindrical vessels (MilkCoffee mug `R = 0.40`, Guinness pint `R = 0.28`),
    //    solve the quadratic ray-cylinder intersection $x(t)^2 + z(t)^2 = R^2$:
    if scenario == ScenarioMode::MilkCoffee || scenario == ScenarioMode::Guinness {
        let r_cyl = if scenario == ScenarioMode::Guinness {
            0.28
        } else {
            0.40
        };
        let a = rd.x * rd.x + rd.z * rd.z;
        let b = 2.0 * (ro.x * rd.x + ro.z * rd.z);
        let c = ro.x * ro.x + ro.z * ro.z - r_cyl * r_cyl;
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 && a > 1e-5 {
            let t_cyl = (-b - disc.sqrt()) / (2.0 * a);
            if t_cyl > 0.0 {
                let p_cyl = ro + rd * (t_cyl + 0.04);
                if (-0.43..=0.43).contains(&p_cyl.y) {
                    hit_p = p_cyl;
                } else if rd.y < -1e-3 {
                    let t_top = (0.43 - ro.y) / rd.y;
                    if t_top > 0.0 {
                        hit_p = ro + rd * t_top;
                    }
                }
            }
        }
    }

    Vec3::new(
        (hit_p.x + 0.5).clamp(0.02, 0.98),
        (0.5 - hit_p.y).clamp(0.02, 0.98),
        (hit_p.z + 0.5).clamp(0.05, 0.95),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn center_ray_hits_center_of_volume() {
        let params = SimParams::new(64, 64, 64, 128, 128, 128);
        let uvw_2d = screen_uv_to_volume_uvw(
            Vec2::new(0.5, 0.5),
            false,
            ScenarioMode::MilkCoffee,
            &params,
        );
        assert!((uvw_2d - Vec3::new(0.5, 0.5, 0.5)).length() < 1e-5);

        let uvw_3d =
            screen_uv_to_volume_uvw(Vec2::new(0.5, 0.5), true, ScenarioMode::MilkCoffee, &params);
        assert!(uvw_3d.x > 0.25 && uvw_3d.x < 0.75);
        assert!(uvw_3d.y > 0.25 && uvw_3d.y < 0.75);
    }
}
