// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Keypoint affine shape derived from a reconstruction's patch frames.
//!
//! Projection algebra rather than field access: an observation's patch frame
//! `(u, v)` is projected into the observing camera to recover the local affine
//! shape the `.sift` frame carries for a `sift_files` reconstruction, and the
//! per-point feature size reduces over it. See
//! `specs/formats/sfmr-file-format.md` ("Deriving keypoint shape, scale, and
//! orientation").

use nalgebra::Vector3;

use super::{ImageSet, Point3D, SfmrImage, SfmrReconstruction};
use crate::camera::CameraIntrinsics;

/// The projected affine shape of one patch frame in one image.
///
/// The whole of [`SfmrReconstruction::observation_affine_shape`] below the
/// column lookups, taken as arguments rather than read off a reconstruction so
/// that a caller holding the point through an overlay
/// ([`crate::EditedReconstruction`]) reaches the same algebra. `u` and `v` are
/// the patch's in-plane half-*vectors*, not unit axes.
///
/// Returns `None` when the frame is degenerate, the image index names no image,
/// or the projection falls behind the camera. The frame is projected through
/// the image's intrinsics ([`ImageSet::image_intrinsics`]).
pub fn patch_affine_shape(
    point: &Point3D,
    u: Vector3<f64>,
    v: Vector3<f64>,
    image_set: &ImageSet,
    image_index: usize,
    keypoint_xy: [f32; 2],
) -> Option<[[f32; 2]; 2]> {
    let image = image_set.images.get(image_index)?;
    image_set.cameras.get(image.camera_index as usize)?;
    affine_shape_through(
        point,
        u,
        v,
        image,
        &image_set.image_intrinsics(image_index),
        keypoint_xy,
    )
}

/// [`patch_affine_shape`] in `image` through `camera`, the image's intrinsics.
fn affine_shape_through(
    point: &Point3D,
    u: Vector3<f64>,
    v: Vector3<f64>,
    image: &SfmrImage,
    camera: &CameraIntrinsics,
    keypoint_xy: [f32; 2],
) -> Option<[[f32; 2]; 2]> {
    if u.norm_squared() == 0.0 || v.norm_squared() == 0.0 {
        return None; // no patch for this point
    }
    let r = image.quaternion_wxyz.to_rotation_matrix();

    // Where to evaluate the frame. For a point at infinity the patch is
    // tangent to the direction sphere: the anchor is the stored direction
    // and corners are directions (projected with `w = 0`). For a finite
    // point the anchor is the centre of the patch slid onto the keypoint's
    // ray: where that ray meets the plane through the point facing the camera
    // (`OrientedPatch::anchored_at_keypoint`), falling back to the point
    // itself for a ray at or past a right angle to the line of sight.
    let anchor = if point.is_at_infinity() {
        point.position.coords
    } else {
        if u.cross(&v).norm() == 0.0 {
            return None;
        }
        let center = image.camera_center();
        let sight = point.position.coords - center.coords;
        // A keypoint the lens maps no ray to has no ray to slide along, and
        // the frame is read at the point itself.
        camera
            .pixel_to_ray(keypoint_xy[0] as f64, keypoint_xy[1] as f64)
            .and_then(|ray_cam| {
                let ray_world = r.transpose() * Vector3::new(ray_cam[0], ray_cam[1], ray_cam[2]);
                let along = ray_world.dot(&sight);
                (along.is_finite() && along > 0.0)
                    .then(|| center.coords + ray_world * (sight.norm_squared() / along))
            })
            .unwrap_or(point.position.coords)
    };

    // Project the anchor and the two half-axis tips. `w` folds out the
    // translation for a point at infinity, so its corners project as
    // directions.
    let w = point.w;
    let project = |world: Vector3<f64>| -> Option<[f64; 2]> {
        let p_cam = r * world + w * image.translation_xyz;
        let (x, y) = camera.ray_to_pixel([p_cam.x, p_cam.y, p_cam.z])?;
        Some([x, y])
    };
    let k = project(anchor)?;
    let du = camera.pixel_offset(k, project(anchor + u)?);
    let dv = camera.pixel_offset(k, project(anchor + v)?);

    // Columns are the projected half-axes: u -> column 0, v -> column 1.
    Some([[du[0] as f32, dv[0] as f32], [du[1] as f32, dv[1] as f32]])
}

impl SfmrReconstruction {
    /// Derive the local **affine shape** of an observation's keypoint — the
    /// counterpart of the `.sift` affine frame carried by `sift_files` — by
    /// projecting the point's patch frame `(u, v)` into the observing camera.
    /// The returned 2×2 matrix has the projected patch half-axes as its columns,
    /// so (like a `.sift` shape) it maps the unit circle to the keypoint's image
    /// footprint: an overlay recovers scale from the column norms, orientation
    /// from their angle, and anisotropy from their ratio.
    ///
    /// `keypoint_xy` anchors the frame on the patch slid onto its ray (the
    /// point of the plane facing the camera that projects to it); a ray at or
    /// past a right angle to the line of sight falls back to the point
    /// centre. A point
    /// at infinity is handled too: its patch is tangent to the direction sphere,
    /// so the frame is evaluated at the stored direction and its corners project
    /// as directions (the camera translation folds out), giving a roughly
    /// circular shape. Returns `None` when the reconstruction carries no patch
    /// frame, this point has no patch (zero frame), or the projection is
    /// degenerate or behind the camera. See `specs/formats/sfmr-file-format.md`
    /// ("Deriving keypoint shape, scale, and orientation").
    pub fn observation_affine_shape(
        &self,
        point_idx: usize,
        image_index: usize,
        keypoint_xy: [f32; 2],
    ) -> Option<[[f32; 2]; 2]> {
        let (point, u, v) = self.patch_frame_of(point_idx)?;
        patch_affine_shape(point, u, v, &self.image_set, image_index, keypoint_xy)
    }

    /// Point `point_idx` and its patch frame's half-vectors, or `None` when the
    /// value carries no patch frames or the index is past the points.
    fn patch_frame_of(&self, point_idx: usize) -> Option<(&Point3D, Vector3<f64>, Vector3<f64>)> {
        let u_arr = self.point_set.patch_u_halfvec_xyz.as_ref()?;
        let v_arr = self.point_set.patch_v_halfvec_xyz.as_ref()?;
        let point = self.point_set.points.get(point_idx)?;
        let u = Vector3::new(
            u_arr[[point_idx, 0]] as f64,
            u_arr[[point_idx, 1]] as f64,
            u_arr[[point_idx, 2]] as f64,
        );
        let v = Vector3::new(
            v_arr[[point_idx, 0]] as f64,
            v_arr[[point_idx, 1]] as f64,
            v_arr[[point_idx, 2]] as f64,
        );
        Some((point, u, v))
    }

    /// Per-point maximum keypoint feature size (px) for an `embedded_patches`
    /// reconstruction, derived from each observation's projected patch frame.
    ///
    /// For every observation the point's patch frame is projected into the
    /// observing camera (`observation_affine_shape`) and its size taken as the
    /// mean of the two projected half-axis column norms — the same size measure
    /// the Track View reports and that `.sift` affine shapes yield for a
    /// `sift_files` reconstruction. The per-point value is the maximum over its
    /// observations. Returns `None` for a `sift_files` source (no inline
    /// keypoints); a point with no patch, or whose every observation projects
    /// degenerately, gets `0.0`.
    pub fn max_embedded_feature_size_per_point(&self) -> Option<Vec<f32>> {
        let keypoints_xy = self.keypoints_xy()?;
        let mut out = vec![0.0f32; self.point_count()];
        // Every image's intrinsics, built once rather than per observation.
        let intrinsics = self.image_set.all_image_intrinsics();
        for (point_idx, slot) in out.iter_mut().enumerate() {
            let Some((point, u, v)) = self.patch_frame_of(point_idx) else {
                continue;
            };
            let start = self.point_set.observation_offsets[point_idx];
            let mut max_size = 0.0f32;
            let observations = self
                .observations_for_point(point_idx)
                .expect("point_idx runs over the point set");
            for (k, obs) in observations.iter().enumerate() {
                let obs_global = start + k;
                let xy = [keypoints_xy[[obs_global, 0]], keypoints_xy[[obs_global, 1]]];
                let i = obs.image_index as usize;
                let Some(image) = self.image_set.images.get(i) else {
                    continue;
                };
                if let Some(a) = affine_shape_through(point, u, v, image, &intrinsics[i], xy) {
                    let col0 = (a[0][0] * a[0][0] + a[1][0] * a[1][0]).sqrt();
                    let col1 = (a[0][1] * a[0][1] + a[1][1] * a[1][1]).sqrt();
                    max_size = max_size.max(0.5 * (col0 + col1));
                }
            }
            *slot = max_size;
        }
        Some(out)
    }
}
