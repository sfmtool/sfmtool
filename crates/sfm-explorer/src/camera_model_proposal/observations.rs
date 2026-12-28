// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The observations a proposal compares its two cameras over: the keypoints of
//! the camera's images, read once when the proposal opens.
//!
//! The Camera Intrinsics panel's rug draws one tick per observation at its
//! incidence angle under the current camera, and the Image Detail
//! observation layer draws, for each observation of the image shown, the
//! keypoint and its reprojection under the current and the proposed camera.
//! Both read the keypoints from here, so they describe one set. The same pass
//! over the images' `.sift` files gives the outermost keypoint extent the
//! proposal strip shows beside the spline domain, so each file is read once.
//!
//! The proposal refits the shared camera, and each image keeps its intrinsic
//! adjustment on top of whichever camera it ends up with, as the switch
//! itself does. So every reading here is through an image's own intrinsics:
//! the current camera with the image's adjustment applied, and the proposed
//! camera with what the proposal's drops leave of the same adjustment.

use sfmtool_core::camera::report::off_axis_angle_deg;
use sfmtool_core::reconstruction::outermost_keypoint::KeypointReach;
use sfmtool_core::reconstruction::ImageSet;
use sfmtool_core::{CameraIntrinsics, SfmrReconstruction};

use super::{CameraModelProposal, KeypointExtent};

/// One observation of the proposal's camera whose keypoint could be read.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ObservedKeypoint {
    /// The image, by image index.
    pub(crate) image: usize,
    /// The point it observes, by index in the value the proposal fits.
    pub(crate) point: usize,
    /// The keypoint, in pixels.
    pub(crate) xy: [f64; 2],
}

/// One observation as the Image Detail observation layer draws it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ObservationReprojection {
    /// The keypoint, in pixels.
    pub(crate) keypoint: [f64; 2],
    /// Where the current camera puts the observed point, or `None` where it
    /// cannot project it.
    pub(crate) current: Option<[f64; 2]>,
    /// Where the proposed camera puts it, or `None` where it cannot project
    /// it or the fit was refused.
    pub(crate) proposed: Option<[f64; 2]>,
}

/// The outermost keypoint extent of `camera` over `base`, and the observations
/// of `camera`'s images in `value` whose keypoint can be read, in ascending
/// image order, from **one** read of each image's `.sift` file.
///
/// `base` is the version's base, which the extent is measured over as the
/// switch reports it (`outermost_keypoints` with its `.sift` files read), and
/// `value` the value the fits read: the base itself, or its materialisation.
/// The extent is the one `outermost_keypoints` gives: the outermost observation
/// and the outermost detected feature, by radius from the principal point,
/// each measured through its own image's intrinsics. An
/// observation's keypoint is the value's inline one where it carries the
/// column, and otherwise the feature the image's `.sift` file holds. An
/// observation whose keypoint is not finite, or is in a file that cannot be read
/// or is not the one the reconstruction was built from, is left out.
pub(crate) fn read_camera_keypoints(
    base: &SfmrReconstruction,
    value: &SfmrReconstruction,
    camera: usize,
) -> (KeypointExtent, Vec<ObservedKeypoint>) {
    read_camera_keypoints_with(base, value, camera, |image| {
        base.read_sift_positions(image, usize::MAX).ok()
    })
}

/// [`read_camera_keypoints`] with the read of an image's `.sift` file given, so
/// a test can count the reads.
pub(super) fn read_camera_keypoints_with(
    base: &SfmrReconstruction,
    value: &SfmrReconstruction,
    camera: usize,
    mut read: impl FnMut(usize) -> Option<Vec<[f32; 2]>>,
) -> (KeypointExtent, Vec<ObservedKeypoint>) {
    let mut extent = KeypointExtent::default();
    let mut out = Vec::new();
    let image_set = &base.image_set;
    if image_set.cameras.get(camera).is_none() {
        return (extent, out);
    }
    let base_rows = rows_by_image(base, camera);
    let value_rows = rows_by_image(value, camera);
    for (image, row) in image_set.images.iter().enumerate() {
        // Which images the shared camera took.
        if row.camera_index as usize != camera {
            continue;
        }
        let lens = image_set.image_intrinsics(image);
        let lens: &CameraIntrinsics = &lens;
        let positions = read(image);
        let feature = |positions: &Option<Vec<[f32; 2]>>, index: u32| {
            positions
                .as_ref()
                .and_then(|p| p.get(index as usize))
                .map(|p| [f64::from(p[0]), f64::from(p[1])])
        };
        if let Some(positions) = &positions {
            for p in positions {
                keep_outer(
                    &mut extent.detected,
                    lens,
                    image,
                    [f64::from(p[0]), f64::from(p[1])],
                );
            }
        }
        let keypoint = |recon: &SfmrReconstruction, row: usize| match (
            recon.keypoints_xy(),
            recon.feature_indexes(),
        ) {
            (Some(xy), _) => Some([f64::from(xy[[row, 0]]), f64::from(xy[[row, 1]])]),
            (None, Some(features)) => feature(&positions, features[row]),
            _ => None,
        };
        for &r in base_rows.get(image).into_iter().flatten() {
            if let Some(xy) = keypoint(base, r) {
                keep_outer(&mut extent.observed, lens, image, xy);
            }
        }
        for &r in value_rows.get(image).into_iter().flatten() {
            if let Some(xy) = keypoint(value, r).filter(|xy| xy[0].is_finite() && xy[1].is_finite())
            {
                out.push(ObservedKeypoint {
                    image,
                    point: value.point_set.tracks[r].point_index as usize,
                    xy,
                });
            }
        }
    }
    (extent, out)
}

/// The observation rows of each image of `camera` in `recon`, by image: the
/// images the shared camera took.
fn rows_by_image(recon: &SfmrReconstruction, camera: usize) -> Vec<Vec<usize>> {
    let image_set = &recon.image_set;
    let mut rows_of: Vec<Vec<usize>> = vec![Vec::new(); image_set.images.len()];
    for (row, observation) in recon.point_set.tracks.iter().enumerate() {
        let image = observation.image_index as usize;
        if image_set
            .images
            .get(image)
            .is_some_and(|row| row.camera_index as usize == camera)
        {
            rows_of[image].push(row);
        }
    }
    rows_of
}

/// Replace `best` with the keypoint at `xy` when it lies further out, by the
/// rule `outermost_keypoints` keeps: finite keypoints only, and a strictly
/// larger radius from the principal point.
fn keep_outer(
    best: &mut Option<KeypointReach>,
    camera: &CameraIntrinsics,
    image: usize,
    xy: [f64; 2],
) {
    if !(xy[0].is_finite() && xy[1].is_finite()) {
        return;
    }
    let (cx, cy) = camera.principal_point();
    let radius = (xy[0] - cx).hypot(xy[1] - cy);
    if best.is_none_or(|b| radius > b.radius_px) {
        *best = Some(KeypointReach {
            radius_px: radius,
            theta_deg: off_axis_angle_deg(camera, xy[0], xy[1]),
            image,
            xy,
        });
    }
}

impl CameraModelProposal {
    /// The rug: the incidence angle of each observation under the current
    /// camera, through its image's intrinsics, ascending, one per observation.
    pub(crate) fn rug(&self) -> &[f64] {
        &self.rug
    }

    /// Each observation of `image`, with the keypoint and the observed
    /// point's reprojection under the current and the proposed camera, each
    /// with the image's intrinsic adjustment applied (the proposed one with
    /// what the drops leave of it), through the image's stored pose. A point
    /// at infinity is reprojected as the direction it is.
    /// Empty for an image the proposal's camera did not take.
    pub(crate) fn image_reprojections(&self, image: usize) -> Vec<ObservationReprojection> {
        let Some(row) = self.value.image_set.images.get(image) else {
            return Vec::new();
        };
        // Which images the shared camera took.
        if row.camera_index as usize != self.camera {
            return Vec::new();
        }
        let pose = crate::scene::cam_from_world(row);
        let adjustment = &row.intrinsic_adjustment;
        let scanlines = self
            .value
            .image_set
            .camera_per_image_adjustments(self.camera)
            .rolling_shutter_scanlines;
        // The source is the value's own camera, which every image of the
        // value can be read through; a refused one has nothing to reproject.
        let Some(current) = crate::scene::adjusted_intrinsics(&self.source, adjustment, scanlines)
        else {
            return Vec::new();
        };
        // The proposed camera takes what the drops leave of the image's
        // adjustment. One that cannot take it gives no proposed reprojection
        // rather than one without the correction.
        let proposed_adjustment = self
            .dropped
            .1
            .image_set
            .images
            .get(image)
            .map_or(adjustment, |row| &row.intrinsic_adjustment);
        let proposed = self.fit.as_ref().ok().and_then(|refit| {
            crate::scene::adjusted_intrinsics(&refit.camera, proposed_adjustment, scanlines)
        });
        let start = self.observations.partition_point(|o| o.image < image);
        self.observations[start..]
            .iter()
            .take_while(|o| o.image == image)
            .filter_map(|o| {
                let point = self.value.point_set.points.get(o.point)?;
                let project = |camera: &CameraIntrinsics| {
                    camera.project_homogeneous(&pose, point.position.coords, point.w)
                };
                Some(ObservationReprojection {
                    keypoint: o.xy,
                    current: project(&current),
                    proposed: proposed.as_deref().and_then(project),
                })
            })
            .collect()
    }
}

/// The rug of `observations` of `image_set`'s images: their incidence angles,
/// each through its image's intrinsics, ascending. The intrinsics are built
/// once per image, not once per observation.
pub(crate) fn rug_angles(image_set: &ImageSet, observations: &[ObservedKeypoint]) -> Vec<f64> {
    let intrinsics = image_set.all_image_intrinsics();
    let mut angles: Vec<f64> = observations
        .iter()
        .filter_map(|o| {
            Some(off_axis_angle_deg(
                intrinsics.get(o.image)?,
                o.xy[0],
                o.xy[1],
            ))
        })
        .filter(|theta| theta.is_finite())
        .collect();
    angles.sort_by(f64::total_cmp);
    angles
}
