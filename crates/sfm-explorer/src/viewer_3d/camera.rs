// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Viewport camera for 3D navigation.
//!
//! [`ViewportCamera`] wraps a [`Camera`] with viewport-specific settings
//! (FOV, clip planes) and provides navigation methods (orbit, pan, zoom, fly).

use eframe::egui::{Pos2, Rect};
use nalgebra::{Matrix4, Point3, UnitQuaternion, Vector3, Vector4};
use sfmtool_core::{numeric, Camera};

/// Camera for 3D viewport navigation.
///
/// Wraps a [`Camera`] with viewport-specific settings (FOV, clip planes) and
/// provides navigation methods (orbit, pan, zoom).
pub(crate) struct ViewportCamera {
    /// The underlying camera with position and orientation.
    pub(crate) camera: Camera,
    /// World up direction for navigation (typically Z-up).
    pub(crate) world_up: Vector3<f64>,
    /// Field of view of the shorter viewport dimension, in radians.
    ///
    /// In landscape windows, this is the vertical FOV. In portrait windows,
    /// this is the horizontal FOV and the vertical FOV is derived as
    /// `fov / aspect`. This keeps the perceived "how much you can see"
    /// consistent regardless of window shape.
    pub(crate) fov: f64,
    /// Near clip plane distance.
    ///
    /// With reversed-Z infinite far projection, this is the only clip plane.
    /// Objects closer than `near` are clipped; there is no far-plane clipping.
    pub(crate) near: f64,
}

impl Default for ViewportCamera {
    fn default() -> Self {
        let position = Point3::new(0.0, -5.0, 2.0);
        let target = Point3::origin();
        let world_up = Vector3::z();

        Self {
            camera: Camera::look_at(position, target, world_up),
            world_up,
            fov: std::f64::consts::FRAC_PI_4,
            near: 0.1,
        }
    }
}

impl ViewportCamera {
    /// Returns the vertical FOV for the given aspect ratio: [`vertical_fov`]
    /// of `self.fov`, the FOV of the shorter viewport dimension.
    pub(crate) fn vertical_fov(&self, aspect: f64) -> f64 {
        vertical_fov(self.fov, aspect)
    }

    /// Returns the camera position in world space.
    pub(crate) fn position(&self) -> Point3<f64> {
        self.camera.position
    }

    /// Returns the target point the camera is looking at.
    pub(crate) fn target(&self) -> Point3<f64> {
        self.camera.target()
    }

    /// Orbit the camera around the target point.
    ///
    /// The orbit pivot is the point `target_distance` in front of the camera.
    /// Uses spherical coordinates relative to `world_up`: horizontal drag
    /// rotates around the up axis, vertical drag tilts toward/away from it.
    pub(crate) fn orbit(&mut self, delta_x: f64, delta_y: f64) {
        self.orbit_by(
            -delta_x * RADIANS_PER_DRAG_PX,
            delta_y * RADIANS_PER_DRAG_PX,
        );
    }

    /// Orbit the camera around the target point by two angles, in radians.
    ///
    /// `yaw` swings the camera about the `world_up` axis through the target,
    /// counter-clockwise seen from the `world_up` side, which carries the
    /// camera to its own right and turns the view to the left. A positive
    /// `pitch` raises the camera toward `world_up`, so it looks down on the
    /// target more steeply. The angle from `world_up` stops 0.01 rad short of
    /// either pole, and the target and the target distance do not change.
    /// [`Self::orbit`] is this with a drag's pixels read at the drag
    /// sensitivity.
    pub(crate) fn orbit_by(&mut self, yaw: f64, pitch: f64) {
        let pivot = self.camera.target();
        let radius = self.camera.target_distance;
        let dir = (self.camera.position - pivot).normalize();
        let new_dir = Spherical::of(dir, self.world_up).turned(yaw, -pitch);
        self.camera.position = pivot + new_dir * radius;
        let forward = (pivot - self.camera.position).normalize();
        self.set_orientation_from_forward(forward);
    }

    /// Pan the camera parallel to the view plane.
    pub(crate) fn pan(
        &mut self,
        delta_x: f64,
        delta_y: f64,
        viewport_width: f64,
        viewport_height: f64,
    ) {
        let right = self.camera.right();
        let up = self.camera.up();

        // Scale so objects at target_distance track 1:1 with input pixels
        let aspect = viewport_width / viewport_height;
        let vfov = self.vertical_fov(aspect);
        let speed = 2.0 * self.camera.target_distance * (vfov / 2.0).tan() / viewport_height;
        let pan = right * delta_x * speed + up * delta_y * speed;
        self.camera.position += pan;
    }

    /// Zoom the camera (move closer/further from target).
    pub(crate) fn zoom(&mut self, delta: f64) {
        let new_distance = (self.camera.target_distance * (1.0 - delta * 0.1)).max(0.1);
        // Move camera along forward direction to maintain the same target point
        let target = self.camera.target();
        self.camera.target_distance = new_distance;
        self.camera.position = target - self.camera.forward() * new_distance;
    }

    /// Zoom the FOV (narrow/widen field of view without moving the camera).
    ///
    /// Positive delta zooms in (narrows FOV), negative zooms out (widens FOV).
    /// Clamps to 5°–160° range.
    pub(crate) fn zoom_fov(&mut self, delta: f64) {
        let min_fov: f64 = 5.0_f64.to_radians();
        let max_fov: f64 = 160.0_f64.to_radians();
        self.fov = (self.fov * (1.0 - delta * 0.1)).clamp(min_fov, max_fov);
    }

    /// Nodal pan: camera stays in place, view direction changes.
    ///
    /// The target slides to the new look-at point at the current distance.
    /// This is the dual of [`Self::orbit`]: orbit moves the camera around a
    /// fixed target, while nodal pan moves the target around a fixed camera.
    pub(crate) fn nodal_pan(&mut self, delta_x: f64, delta_y: f64) {
        self.nodal_pan_by(
            -delta_x * RADIANS_PER_DRAG_PX,
            -delta_y * RADIANS_PER_DRAG_PX,
        );
    }

    /// Nodal pan by two angles, in radians: turn the camera in place.
    ///
    /// `yaw` turns the view direction about `world_up`, counter-clockwise seen
    /// from the `world_up` side, so a positive one turns the camera to the
    /// left. A positive `pitch` tilts the view direction toward `world_up`, so
    /// the camera looks up. The angle from `world_up` stops 0.01 rad short of
    /// either pole, and the position and the target distance do not change.
    /// [`Self::nodal_pan`] is this with a drag's pixels read at the drag
    /// sensitivity.
    pub(crate) fn nodal_pan_by(&mut self, yaw: f64, pitch: f64) {
        let forward = self.camera.forward();
        let new_forward = Spherical::of(forward, self.world_up).turned(yaw, -pitch);
        self.set_orientation_from_forward(new_forward);
    }

    /// Push/pull the target point closer or further from the camera.
    ///
    /// Camera position and orientation remain unchanged; only target_distance is adjusted.
    pub(crate) fn target_push_pull(&mut self, delta: f64) {
        self.camera.target_distance = (self.camera.target_distance * (1.0 + delta * 0.1)).max(0.1);
    }

    /// Move the camera and its target along the level axes of the world.
    ///
    /// `forward` is along the view direction with its Z component taken out
    /// (the way the camera faces, laid flat on the XY plane), `right` is along
    /// `forward × +Z`, and `up` is along +Z. So a camera looking down at the
    /// ground moves forward over it rather than into it, and up is +Z whatever
    /// the view's roll. Looking straight up or down, where the view direction
    /// has no level part, `right` is the camera's own right laid flat and
    /// `forward` is `+Z × right`. The orientation and the target distance do
    /// not change.
    ///
    /// The level counterpart of [`Self::fly_move`], whose axes are the
    /// camera's own; this is the move `set_view`'s `move` makes.
    #[cfg(feature = "mcp")]
    pub(crate) fn move_level(&mut self, forward: f64, right: f64, up: f64) {
        let z = Vector3::z();
        let level_right = self.camera.forward().cross(&z);
        let level_right = if level_right.norm() > 1e-10 {
            level_right.normalize()
        } else {
            let right = self.camera.right();
            (right - z * right.dot(&z)).normalize()
        };
        let level_forward = z.cross(&level_right);
        self.camera.position += level_forward * forward + level_right * right + z * up;
    }

    /// Move the camera in first-person fly mode.
    ///
    /// `forward` moves along the camera's view direction, `right` strafes along
    /// `world_up × forward`, and `up` moves along the camera's visual up (the
    /// component of `world_up` perpendicular to forward). The target point moves
    /// with the camera (target_distance preserved).
    pub(crate) fn fly_move(&mut self, forward: f64, right: f64, up: f64) {
        // Use camera's actual forward and derive right/up perpendicular to it.
        // This makes R/F move up/down relative to the camera view rather than
        // along the world up axis.
        let cam_forward = self.camera.forward();
        let cam_right = cam_forward.cross(&self.world_up);
        let cam_right = if cam_right.norm() > 1e-10 {
            cam_right.normalize()
        } else {
            // Looking straight up/down — use camera's right vector
            self.camera.right()
        };
        let cam_up = cam_right.cross(&cam_forward).normalize();

        let offset = cam_forward * forward + cam_right * right + cam_up * up;
        self.camera.position += offset;
    }

    /// Tilt (roll) the camera by rotating `world_up` around the view axis.
    ///
    /// This tilts the horizon — subsequent orbit and pan operations will use
    /// the new up direction. Use Home key to level the horizon.
    pub(crate) fn tilt(&mut self, angle: f64) {
        let forward = self.camera.forward();
        let rotation = UnitQuaternion::from_scaled_axis(forward * angle);
        self.world_up = (rotation * self.world_up).normalize();
        self.set_orientation_from_forward(forward);
    }

    /// Computes the end state for zoom-to-fit without applying it.
    ///
    /// Returns `(position, target_distance)`, or `None` when no point of
    /// `points` is finite or the camera's axes are not.
    ///
    /// A point with a non-finite coordinate is left out rather than framed: it
    /// has no place to frame. The box framed runs from the 20th to the 80th
    /// percentile of the points on each axis, taken by
    /// [`numeric::quantile_in_place`].
    pub(crate) fn compute_zoom_to_fit(
        &self,
        points: &[Point3<f64>],
        aspect: f64,
    ) -> Option<(Point3<f64>, f64)> {
        let finite = |p: &&Point3<f64>| p.coords.iter().all(|c| c.is_finite());
        let origin = *points.iter().find(finite)?;

        // Read the points on the camera's axes (right, up, forward), measured
        // from one of the points rather than from the camera. The fit's answer
        // does not depend on where the camera is, only on how it is turned,
        // and measuring from a camera far from the points (one left framing a
        // node drawn at a scale of 1e20) loses every digit that tells the
        // points apart: the fit then lands on a rounded place with no
        // distance to its target.
        let right = self.camera.right();
        let up = self.camera.up();
        let forward = self.camera.forward();
        let axes_finite = [right, up, forward]
            .iter()
            .all(|axis| axis.iter().all(|c| c.is_finite()));
        if !axes_finite {
            return None;
        }

        let mut view_xs: Vec<f64> = Vec::with_capacity(points.len());
        let mut view_ys: Vec<f64> = Vec::with_capacity(points.len());
        let mut view_zs: Vec<f64> = Vec::with_capacity(points.len());
        for p in points.iter().filter(finite) {
            let d = p - origin;
            view_xs.push(d.dot(&right));
            view_ys.push(d.dot(&up));
            view_zs.push(d.dot(&forward)); // positive = in front
        }

        // The 20th and 80th percentiles on each axis.
        let bounds = |values: &mut Vec<f64>| {
            let lo = numeric::quantile_in_place(values, 0.2);
            (lo, numeric::quantile_of_sorted(values, 0.8))
        };
        let (x_lo, x_hi) = bounds(&mut view_xs);
        let (y_lo, y_hi) = bounds(&mut view_ys);
        let (z_lo, z_hi) = bounds(&mut view_zs);

        // Percentile bounding box center in camera space
        let cx = (x_lo + x_hi) * 0.5;
        let cy = (y_lo + y_hi) * 0.5;
        let cz = (z_lo + z_hi) * 0.5;

        // Size of the bounding box in the view plane (right/up extents)
        let sx = x_hi - x_lo;
        let sy = y_hi - y_lo;

        // Required distance to frame the bounding box with margin.
        // Check both axes and take the larger required distance.
        let margin = 1.2;
        let vfov = self.vertical_fov(aspect);
        let tan_half_vfov = (vfov / 2.0).tan();
        let tan_half_hfov = tan_half_vfov * aspect;
        let dist_for_height = (sy * margin) / tan_half_vfov;
        let dist_for_width = (sx * margin) / tan_half_hfov;
        let camera_distance = dist_for_height.max(dist_for_width);

        // World-space center of the percentile bounding box
        let world_center = origin + right * cx + up * cy + forward * cz;

        Some((world_center - forward * camera_distance, camera_distance))
    }

    /// Update the near clip plane based on scene bounds and camera position.
    ///
    /// With reversed-Z infinite far projection there is no far plane to adjust.
    /// The near plane is set to a fraction of the camera-to-scene distance so
    /// that close-up inspection still works. Uses time-based exponential decay
    /// so the transition speed is independent of frame rate.
    pub(crate) fn update_clip_planes(
        &mut self,
        scene_center: Point3<f64>,
        scene_radius: f64,
        dt: f64,
    ) {
        let d = (self.position() - scene_center).norm();
        // Near = 1/1000th of distance to the far edge of the scene, floor at 0.0001
        let target_near = ((d + scene_radius) / 1000.0).max(0.0001);

        // Time-based exponential decay (~120ms settling at any frame rate)
        let alpha = (1.0 - (-dt * 8.0).exp()).clamp(0.0, 1.0);
        self.near += (target_near - self.near) * alpha;
    }

    /// Sets the camera orientation from a forward direction, preserving target_distance.
    pub(crate) fn set_orientation_from_forward(&mut self, forward: Vector3<f64>) {
        self.camera.orientation = Camera::orientation_from_forward(forward, self.world_up);
    }

    /// Returns the view matrix (world to camera transform).
    pub(crate) fn view_matrix(&self) -> Matrix4<f64> {
        self.camera.view_matrix()
    }

    /// Returns the projection matrix for the given aspect ratio.
    ///
    /// Uses **reversed-Z with an infinite far plane**: near maps to depth 1.0,
    /// infinity maps to depth 0.0. This eliminates far-plane clipping entirely
    /// and gives optimal depth precision across all distances when used with a
    /// `Depth32Float` buffer and `CompareFunction::Greater`.
    pub(crate) fn projection_matrix(&self, aspect: f64) -> Matrix4<f64> {
        let vfov = self.vertical_fov(aspect);
        let f = 1.0 / (vfov / 2.0).tan();

        // Reversed-Z infinite far plane projection matrix.
        // Maps z_view = -near to ndc_z = 1, z_view = -∞ to ndc_z = 0.
        Matrix4::new(
            f / aspect,
            0.0,
            0.0,
            0.0,
            0.0,
            f,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            self.near,
            0.0,
            0.0,
            -1.0,
            0.0,
        )
    }

    /// Transforms a point from world space to view (camera) space.
    pub(crate) fn world_to_view(&self, point: &Point3<f64>) -> Point3<f64> {
        self.camera.world_to_camera(point)
    }

    /// Projects a line segment to screen coordinates, clipping against the near plane.
    ///
    /// Returns None if the entire line is behind the camera.
    /// If one endpoint is behind the near plane, the line is clipped to the near plane.
    pub(crate) fn project_line_clipped(
        &self,
        p1: &Point3<f64>,
        p2: &Point3<f64>,
        rect: Rect,
    ) -> Option<(Pos2, Pos2)> {
        // Transform to view space (camera looks down -Z, so near plane is at z = -near)
        let v1 = self.camera.world_to_camera(p1);
        let v2 = self.camera.world_to_camera(p2);

        // In view space, camera looks down -Z, so points in front have z < 0
        // Near plane is at z = -near
        let near_z = -self.near;

        let in_front_1 = v1.z < near_z;
        let in_front_2 = v2.z < near_z;

        // Both behind - no line to draw
        if !in_front_1 && !in_front_2 {
            return None;
        }

        // Clip against near plane if needed
        let (clipped_p1, clipped_p2) = if in_front_1 && in_front_2 {
            // Both in front - no clipping needed
            (*p1, *p2)
        } else {
            // One point behind - find intersection with near plane
            let t = (near_z - v1.z) / (v2.z - v1.z);
            let intersection = Point3::new(
                p1.x + t * (p2.x - p1.x),
                p1.y + t * (p2.y - p1.y),
                p1.z + t * (p2.z - p1.z),
            );

            if in_front_1 {
                (*p1, intersection)
            } else {
                (intersection, *p2)
            }
        };

        // Project the clipped endpoints
        let aspect = rect.width() as f64 / rect.height() as f64;
        let s1 = self.project_to_screen_unchecked(&clipped_p1, rect, aspect)?;
        let s2 = self.project_to_screen_unchecked(&clipped_p2, rect, aspect)?;

        Some((s1, s2))
    }

    /// Projects a point to screen coordinates without the behind-camera check.
    /// Used after manual near-plane clipping.
    fn project_to_screen_unchecked(
        &self,
        point: &Point3<f64>,
        rect: Rect,
        aspect: f64,
    ) -> Option<Pos2> {
        let view = self.view_matrix();
        let proj = self.projection_matrix(aspect);
        let mvp = proj * view;

        let p = Vector4::new(point.x, point.y, point.z, 1.0);
        let clip = mvp * p;

        if clip.w <= 0.0 {
            return None;
        }

        let ndc_x = clip.x / clip.w;
        let ndc_y = clip.y / clip.w;

        let screen_x = rect.center().x + (ndc_x as f32) * rect.width() * 0.5;
        let screen_y = rect.center().y - (ndc_y as f32) * rect.height() * 0.5;

        Some(Pos2::new(screen_x, screen_y))
    }

    /// Where a homogeneous world point lands in `rect`, or `None` when it is
    /// behind the eye.
    ///
    /// `w` is `1.0` for a place and `0.0` for a direction, and it decides the
    /// projection: a direction is projected **rotation-only**, with the camera's
    /// translation left out, so it has no parallax and keeps its place on the
    /// sky as the viewer moves. That is how the point cloud draws a point at
    /// infinity and how the bench figure's pass draws a track at infinity, so a
    /// hit test run on the CPU has to read them the same way.
    ///
    /// It is the same matrices the rest of the viewport projects through, and
    /// the rotation-only reading needs nothing added to them: the view matrix's
    /// translation lives in its fourth column, which a `w` of zero multiplies
    /// away.
    pub(crate) fn project_homogeneous(
        &self,
        xyz: Vector3<f64>,
        w: f64,
        rect: Rect,
    ) -> Option<Pos2> {
        let aspect = rect.width() as f64 / rect.height() as f64;
        let mvp = self.projection_matrix(aspect) * self.view_matrix();
        let clip = mvp * Vector4::new(xyz.x, xyz.y, xyz.z, w);
        // The camera looks down its own -Z, so `clip.w`, which is `-z_view`, is
        // positive only in front of it.
        if clip.w.is_nan() || clip.w <= 0.0 {
            return None;
        }
        Some(Pos2::new(
            rect.center().x + (clip.x / clip.w) as f32 * rect.width() * 0.5,
            rect.center().y - (clip.y / clip.w) as f32 * rect.height() * 0.5,
        ))
    }

    /// The ray the pointer casts from the eye through `pos`, as `(origin,
    /// direction)` in world coordinates.
    ///
    /// The direction is not normalized: what reads it meets it with a plane or a
    /// sphere, and both of those divide it out.
    pub(crate) fn ray_through(&self, pos: Pos2, rect: Rect) -> (Point3<f64>, Vector3<f64>) {
        let origin = self.position();
        (origin, self.unproject(pos.x, pos.y, 1.0, rect) - origin)
    }

    /// Unprojects a screen pixel position and linear depth to world space.
    ///
    /// Given a screen pixel `(sx, sy)` within `rect` and a positive linear
    /// view-space depth `d`, returns the corresponding world-space point.
    pub(crate) fn unproject(&self, sx: f32, sy: f32, depth: f64, rect: Rect) -> Point3<f64> {
        let aspect = rect.width() as f64 / rect.height() as f64;
        let vfov = self.vertical_fov(aspect);
        let half_vfov_tan = (vfov / 2.0).tan();

        // Screen to NDC (Y negated: screen Y down, NDC Y up)
        let ndc_x = (sx - rect.center().x) as f64 / (rect.width() as f64 * 0.5);
        let ndc_y = -((sy - rect.center().y) as f64 / (rect.height() as f64 * 0.5));

        // NDC to view space
        let view_x = ndc_x * depth * aspect * half_vfov_tan;
        let view_y = ndc_y * depth * half_vfov_tan;
        let view_z = -depth; // camera looks down -Z in view space

        // View space to world space
        self.camera
            .camera_to_world(&Point3::new(view_x, view_y, view_z))
    }
}

/// How far an orbit or a nodal pan turns per pixel of drag, in radians.
const RADIANS_PER_DRAG_PX: f64 = 0.01;

/// The closest an orbit or a nodal pan comes to either pole of `world_up`, in
/// radians, so the view direction never becomes parallel to it and the roll
/// stays defined.
const POLE_MARGIN: f64 = 0.01;

/// A unit direction in spherical coordinates about an up axis: `theta` the angle
/// from the axis, `phi` the angle about it, counter-clockwise seen from the
/// axis's side, measured in the plane `basis_x`, `basis_y`.
///
/// The one decomposition orbit and nodal pan share, since they are the same
/// turn of a direction with the camera and the target in swapped roles.
struct Spherical {
    up: Vector3<f64>,
    theta: f64,
    phi: f64,
    basis_x: Vector3<f64>,
    basis_y: Vector3<f64>,
}

impl Spherical {
    /// `dir` about `up`, both unit vectors.
    fn of(dir: Vector3<f64>, up: Vector3<f64>) -> Self {
        let cos_theta = dir.dot(&up);
        let theta = cos_theta.acos();
        let dir_flat = dir - up * cos_theta;
        let flat_norm = dir_flat.norm();
        let (basis_x, basis_y) = if flat_norm > 1e-10 {
            let bx = dir_flat / flat_norm;
            let by = up.cross(&bx);
            (bx, by)
        } else {
            // The direction is at a pole: any pair of perpendicular axes serves.
            let arbitrary = if up.x.abs() < 0.9 {
                Vector3::x()
            } else {
                Vector3::y()
            };
            let bx = up.cross(&arbitrary).normalize();
            let by = up.cross(&bx);
            (bx, by)
        };
        let phi = dir_flat.dot(&basis_y).atan2(dir_flat.dot(&basis_x));
        Self {
            up,
            theta,
            phi,
            basis_x,
            basis_y,
        }
    }

    /// The direction with `d_phi` added to its angle about the axis and
    /// `d_theta` to its angle from it, the latter held [`POLE_MARGIN`] away
    /// from either pole. A unit vector.
    fn turned(&self, d_phi: f64, d_theta: f64) -> Vector3<f64> {
        let phi = self.phi + d_phi;
        let theta = (self.theta + d_theta).clamp(POLE_MARGIN, std::f64::consts::PI - POLE_MARGIN);
        (self.up * theta.cos()
            + (self.basis_x * phi.cos() + self.basis_y * phi.sin()) * theta.sin())
        .normalize()
    }
}

/// The vertical field of view that a `fov` in the min-dimension convention of
/// [`ViewportCamera`] gives a viewport of `aspect`.
///
/// `fov` is the field of view of the shorter viewport dimension. In landscape
/// (aspect >= 1) that's vertical, so it is returned directly. In portrait
/// (aspect < 1) it is horizontal, and the vertical field of view is wider:
/// `atan(tan(fov/2) / aspect) * 2`. A function of the value rather than a
/// method, so a camera view's field of view can be read before the viewport
/// takes it.
pub(crate) fn vertical_fov(fov: f64, aspect: f64) -> f64 {
    if aspect >= 1.0 {
        fov
    } else {
        ((fov / 2.0).tan() / aspect).atan() * 2.0
    }
}

/// Compute the best-fit `fov` value for a camera's intrinsic FOVs in the given viewport.
///
/// Fits the camera's field of view into the viewport so the image is as
/// large as possible without cropping. Returns the `fov` value in the
/// min-dimension convention used by [`ViewportCamera`].
///
/// `vfov_cam` and `hfov_cam` are the camera's intrinsic vertical and horizontal
/// fields of view in radians.
pub(crate) fn best_fit_fov(vfov_cam: f64, hfov_cam: f64, viewport_aspect: f64) -> f64 {
    // Try fitting by vertical FOV: check if horizontal FOV fits
    let hfov_at_vfov = ((vfov_cam / 2.0).tan() * viewport_aspect).atan() * 2.0;
    let vfov = if hfov_at_vfov >= hfov_cam {
        // Image fits horizontally at vfov_cam — use it
        vfov_cam
    } else {
        // Image is wider than viewport can show — fit by horizontal FOV
        ((hfov_cam / 2.0).tan() / viewport_aspect).atan() * 2.0
    };
    // Convert vertical FOV to min-dimension convention
    if viewport_aspect >= 1.0 {
        // Landscape: min dimension is vertical, so fov = vfov
        vfov
    } else {
        // Portrait: min dimension is horizontal, derive from vfov
        ((vfov / 2.0).tan() * viewport_aspect).atan() * 2.0
    }
}
