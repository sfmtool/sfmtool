// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Resection of one image's pose from 2D-3D correspondences the caller
//! supplies: estimated, refined and scored in one call ([`resect_pose`]). See
//! `specs/core/geometry/absolute-pose.md` § "Resect a pose".

use nalgebra::{UnitQuaternion, Vector3};

use crate::geometry::reconstruction_growth::{resect_one, P3P_MIN_CONSENSUS_GROW};
use crate::CameraIntrinsics;

/// Options for [`resect_pose`].
#[derive(Clone, Debug)]
pub struct ResectPoseOptions {
    /// A RANSAC consensus of fewer correspondences than this is not used: the
    /// call goes on to the initial poses, or returns no pose when there are
    /// none. The estimator's own floor of 6
    /// ([`AbsolutePoseOptions::min_inliers`](crate::geometry::absolute_pose::AbsolutePoseOptions::min_inliers))
    /// still applies, so a value below 6 acts as 6.
    pub min_consensus: usize,
    /// Seed of the RANSAC sampler; the same inputs and seed give identical
    /// output.
    pub seed: u64,
    /// Refine the RANSAC pose on the consensus correspondences alone (`true`),
    /// or on every supplied correspondence (`false`). The inlier fraction is
    /// over every supplied correspondence either way.
    pub refine_on_consensus: bool,
}

impl Default for ResectPoseOptions {
    fn default() -> Self {
        Self {
            min_consensus: P3P_MIN_CONSENSUS_GROW,
            seed: 0,
            refine_on_consensus: true,
        }
    }
}

/// The pose [`resect_pose`] found.
#[derive(Clone, Debug)]
pub struct PoseResection {
    /// World-to-camera rotation (canonical convention).
    pub rotation: UnitQuaternion<f64>,
    /// World-to-camera translation.
    pub translation: Vector3<f64>,
    /// Fraction of all the supplied correspondences that reproject within
    /// 3 px of their observation under the pose.
    pub inlier_fraction: f64,
    /// Ascending indexes, into the supplied correspondences, of the RANSAC
    /// consensus the pose came from; `None` when the pose came from an
    /// initial pose instead.
    pub consensus: Option<Vec<usize>>,
}

/// Input [`resect_pose`] rejects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResectPoseError {
    /// `uv` and `points` differ in length.
    Length {
        /// Length of `uv`.
        uv: usize,
        /// Length of `points`.
        points: usize,
    },
    /// `uv[index]` has a non-finite coordinate.
    NonFiniteObservation {
        /// The first such row.
        index: usize,
    },
    /// `points[index]` has a non-finite coordinate.
    NonFinitePoint {
        /// The first such row.
        index: usize,
    },
    /// `init_poses[index]` has a non-finite rotation or translation.
    NonFiniteInitPose {
        /// The first such pose.
        index: usize,
    },
}

impl std::fmt::Display for ResectPoseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Length { uv, points } => {
                write!(f, "uv has {uv} entries but points has {points}")
            }
            Self::NonFiniteObservation { index } => {
                write!(f, "uv[{index}] is not finite")
            }
            Self::NonFinitePoint { index } => {
                write!(f, "points[{index}] is not finite")
            }
            Self::NonFiniteInitPose { index } => {
                write!(f, "initial pose {index} is not finite")
            }
        }
    }
}

impl std::error::Error for ResectPoseError {}

/// Estimate one image's world-to-camera pose from 2D-3D correspondences,
/// refine it, and score it against every correspondence.
///
/// - `uv`: observed pixels (full image coordinates), one per correspondence.
/// - `points`: world points (canonical frame), one per correspondence.
/// - `init_poses`: world-to-camera poses to refine from when RANSAC gives no
///   usable consensus, in the order to try them; empty for none.
///
/// The steps, with the constants reconstruction growth uses:
///
/// 1. [`estimate_absolute_pose`](crate::geometry::absolute_pose::estimate_absolute_pose) on the
///    pixels' bearings, with the angular threshold `atan(4 px / f)` for `f`
///    the mean of the camera's two focal lengths, `options.seed`, and the
///    estimator's other defaults.
/// 2. When the consensus has at least `options.min_consensus`
///    correspondences,
///    [`refine_absolute_pose`](crate::geometry::refine_absolute_pose) from the
///    RANSAC pose with 5 trim rounds keeping 0.6 and a 3 px inlier bound, on
///    the consensus correspondences (or on all of them, when
///    `options.refine_on_consensus` is `false`). The result carries that pose
///    and the consensus.
/// 3. Otherwise the same refinement on all the correspondences from each of
///    `init_poses` in turn, stopping after the first whose inlier fraction is
///    above 0.4; the result carries the pose with the highest inlier fraction
///    and no consensus.
///
/// The inlier fraction is the share of all the supplied correspondences
/// within 3 px. A correspondence behind the camera or outside the camera
/// model's domain is not an inlier.
///
/// `Ok(None)` when there is no pose: fewer than three correspondences or no
/// consensus of `options.min_consensus`, and no initial pose. A caller gates
/// the returned inlier fraction itself; this function applies no acceptance
/// bar.
///
/// # Errors
///
/// A [`ResectPoseError`], before anything is computed, when `uv` and
/// `points` differ in length, or a pixel, a point or an initial pose has a
/// non-finite component.
pub fn resect_pose(
    camera: &CameraIntrinsics,
    uv: &[[f64; 2]],
    points: &[[f64; 3]],
    init_poses: &[(UnitQuaternion<f64>, Vector3<f64>)],
    options: &ResectPoseOptions,
) -> Result<Option<PoseResection>, ResectPoseError> {
    if uv.len() != points.len() {
        return Err(ResectPoseError::Length {
            uv: uv.len(),
            points: points.len(),
        });
    }
    if let Some(index) = uv.iter().position(|p| p.iter().any(|c| !c.is_finite())) {
        return Err(ResectPoseError::NonFiniteObservation { index });
    }
    if let Some(index) = points.iter().position(|x| x.iter().any(|c| !c.is_finite())) {
        return Err(ResectPoseError::NonFinitePoint { index });
    }
    if let Some(index) = init_poses.iter().position(|(r, t)| {
        r.coords.iter().any(|c| !c.is_finite()) || t.iter().any(|c| !c.is_finite())
    }) {
        return Err(ResectPoseError::NonFiniteInitPose { index });
    }
    // A keypoint the lens maps no ray to has a `NaN` bearing, which the
    // resection never counts as an inlier.
    let bearings: Vec<Vector3<f64>> = camera
        .pixel_to_ray_batch(uv)
        .into_iter()
        .map(|r| Vector3::from(r.unwrap_or([f64::NAN; 3])))
        .collect();
    Ok(resect_one(
        camera, uv, points, &bearings, init_poses, options,
    ))
}

#[cfg(test)]
mod tests;
