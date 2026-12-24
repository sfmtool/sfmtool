// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Per-point triangulation inspection.
//!
//! Re-derives a 3D point's observation rays by un-projecting its observed
//! pixels (the inline keypoints, or the workspace `.sift` files), runs the
//! triangulation and its observability diagnostics (condition number,
//! inverse-depth z, resolvable distance) over them, and reports them beside the
//! verdict of the point-or-bearing test that reclassification, discovery and the
//! bench decide with. Backs `sfm inspect pt3d_*`.

use nalgebra::{Point3, Vector3};

use crate::analysis::infinity::camera_extents;
use crate::analysis::point_or_bearing::PointOrBearingError;
use crate::progress::Progress;
use crate::reconstruction::triangulation::{
    depth_uncertainty_batch, is_finite, triangulate_batch, BearingScore, PointBearingFit,
    PointBearingFitOptions, DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD,
};
use crate::reconstruction::{ReconstructionError, SfmrReconstruction};

/// The shares of [`SfmrReconstruction::inspect_point`]'s progress range given
/// to reading the `.sift` files of the point's own images, where there is no
/// inline column, and to the point-or-bearing test, which measures the noise
/// of the whole reconstruction.
const READ_AND_TEST: [f32; 2] = [0.1, 0.9];

/// One observation in a point's track, with where it lands in its image.
pub struct ObservationInspection {
    pub image_index: usize,
    pub image_name: String,
    /// The `.sift` feature the observation is, for a `sift_files`
    /// reconstruction; `None` for an `embedded_patches` one, which keeps the
    /// keypoint itself.
    pub feature_index: Option<u32>,
    /// Angle of the un-projected ray off the camera optical axis (degrees).
    /// Large values (→ 90°) sit near the fisheye edge, where the un-projection
    /// is least reliable.
    pub incidence_deg: f64,
}

/// Full triangulation analysis of one 3D point.
pub struct PointInspection {
    /// Stored homogeneous kind: `1.0` finite, `0.0` at infinity.
    pub w: f64,
    /// Stored Euclidean position (finite) or unit direction (at infinity).
    pub position: Point3<f64>,
    pub error: f32,
    pub color: [u8; 3],
    pub observations: Vec<ObservationInspection>,
    /// The point-or-bearing test on the point, at the reconstruction's
    /// measured noise level; `None` when no level can be measured or fewer
    /// than two of its observations give a usable ray.
    pub point_or_bearing: Option<PointOrBearingVerdict>,
    /// Least-squares point from the re-derived rays.
    pub triangulated_point: Point3<f64>,
    pub eigenvalues: [f64; 3],
    pub condition_number: f64,
    pub in_front: bool,
    pub depth: f64,
    pub sigma: f64,
    pub inverse_depth_z: f64,
    pub resolvable_distance: f64,
    /// Camera extents — the `finite_horizon` the resolvable distance is read
    /// against.
    pub finite_horizon: f64,
    /// Bounding-box diagonal of the *observing* camera centers.
    pub baseline_span: f64,
    /// Largest angle (degrees) of any observation ray from the mean viewing
    /// direction. Not the largest angle between two rays, which is
    /// `max_ray_angle_deg` elsewhere in core.
    pub max_angle_from_mean_deg: f64,
}

/// The point-or-bearing test's reading of one point.
pub struct PointOrBearingVerdict {
    /// The per-axis pixel noise the rays were weighted by: the
    /// reconstruction's measured reprojection noise.
    pub sigma_px: f64,
    /// The bearing, its cost, the depth score and the midpoint bound.
    pub score: BearingScore,
    /// The plain least-squares point fit, with `Λ`, warm-started from the
    /// stored position of a finite point.
    pub fit: Option<PointBearingFit>,
    /// The verdict at `DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD`.
    pub finite: bool,
}

/// Why [`SfmrReconstruction::inspect_point`] could not run.
#[derive(Debug)]
pub enum InspectPointError {
    /// The point index is past the reconstruction's points.
    PointIndexOutOfRange {
        /// The index asked for.
        index: usize,
        /// How many points the reconstruction has.
        point_count: usize,
    },
    /// The reconstruction's columns disagree with each other, so the point's
    /// rays cannot be read from them. The message names the first
    /// disagreement.
    Inconsistent(String),
    /// Reading the observations' pixels failed, or the caller's `progress`
    /// was cancelled ([`ReconstructionError::Cancelled`]).
    Reconstruction(ReconstructionError),
}

impl std::fmt::Display for InspectPointError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PointIndexOutOfRange { index, point_count } => write!(
                f,
                "point index {index} is past the reconstruction's {point_count} points"
            ),
            Self::Inconsistent(why) => write!(f, "the reconstruction is inconsistent: {why}"),
            Self::Reconstruction(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for InspectPointError {}

impl From<ReconstructionError> for InspectPointError {
    fn from(e: ReconstructionError) -> Self {
        Self::Reconstruction(e)
    }
}

impl SfmrReconstruction {
    /// Inspect a single 3D point's triangulation.
    ///
    /// Observation coordinates come from the reconstruction's inline
    /// `keypoints_xy` when it carries one (every `embedded_patches`
    /// reconstruction, and a `sift_files` one that carries it);
    /// otherwise they are read from the observing images' `.sift` files, which
    /// must then be present in the workspace. An observation whose pixel cannot
    /// be read (a feature index past the end of its file) is listed with a
    /// `NaN` incidence and casts no ray.
    ///
    /// The noise level behind the verdict is measured over every observation
    /// of the reconstruction, so the call is linear in them and reports
    /// through `progress`: a `read the point's pixels` phase, with a count of
    /// the `images` whose `.sift` file is read, and then the phases of
    /// [`Self::point_or_bearing_scores`]. The cancel flag is read where that
    /// call reads it and before each `.sift` read.
    ///
    /// # Errors
    ///
    /// [`InspectPointError::PointIndexOutOfRange`] when `point_idx` is not
    /// below the point count, [`InspectPointError::Inconsistent`] when the
    /// reconstruction's columns disagree (observation counts that do not give
    /// each point its own observations, an observation of an image or point
    /// that is not there, an image whose camera is not there), and
    /// [`InspectPointError::Reconstruction`] when a `.sift` file the pixels
    /// come from cannot be read or `progress` was cancelled.
    pub fn inspect_point(
        &self,
        point_idx: usize,
        noise_floor_px: f64,
        progress: &Progress<'_>,
    ) -> Result<PointInspection, InspectPointError> {
        let point_count = self.point_set.points.len();
        let Some(pt) = self.point_set.points.get(point_idx) else {
            return Err(InspectPointError::PointIndexOutOfRange {
                index: point_idx,
                point_count,
            });
        };
        self.check_inspectable()
            .map_err(InspectPointError::Inconsistent)?;
        let offsets = &self.point_set.observation_offsets;
        let start = offsets[point_idx];
        let observations = &self.point_set.tracks[start..offsets[point_idx + 1]];
        let noise = (pt.rms_reprojection_error as f64).max(noise_floor_px);
        let feature_indexes = self.feature_indexes();
        let mut wanted = vec![false; self.image_set.images.len()];
        for obs in observations {
            wanted[obs.image_index as usize] = true;
        }
        progress.check_cancel().map_err(ReconstructionError::from)?;
        let [read, test] = READ_AND_TEST;
        let [p_read, p_test] = progress.split(if self.keypoints_xy().is_some() {
            [0.0, test]
        } else {
            [read, test]
        });
        let pixels = {
            let phase = p_read.phase("read the point's pixels");
            self.observation_pixels(&wanted, &phase)?
        };

        let mut dirs: Vec<Vector3<f64>> = Vec::with_capacity(observations.len());
        let mut centers: Vec<Point3<f64>> = Vec::with_capacity(observations.len());
        let mut sigma_rad: Vec<f64> = Vec::with_capacity(observations.len());
        let mut obs_out: Vec<ObservationInspection> = Vec::with_capacity(observations.len());

        for (k, obs) in observations.iter().enumerate() {
            let feature_index = feature_indexes.map(|f| f[start + k]);
            let img_idx = obs.image_index as usize;
            let image = &self.image_set.images[img_idx];
            let camera = self.image_intrinsics(img_idx);
            let (fx, fy) = camera.focal_lengths();
            let (u, v) = (pixels[[start + k, 0]] as f64, pixels[[start + k, 1]] as f64);
            let mut inspection = ObservationInspection {
                image_index: img_idx,
                image_name: image.name.clone(),
                feature_index,
                incidence_deg: f64::NAN,
            };
            // A keypoint the lens maps no ray to has no incidence and casts
            // no ray.
            let Some(ray_cam) = (u.is_finite() && v.is_finite())
                .then(|| camera.pixel_to_ray(u, v))
                .flatten()
            else {
                obs_out.push(inspection);
                continue;
            };
            let ray_cam = Vector3::new(ray_cam[0], ray_cam[1], ray_cam[2]);
            let rc_norm = ray_cam.norm();
            // Angle off the optical axis, which is −Z in the canonical frame.
            inspection.incidence_deg = if rc_norm > 0.0 {
                (-ray_cam.z / rc_norm).clamp(-1.0, 1.0).acos().to_degrees()
            } else {
                0.0
            };

            let world = image.quaternion_wxyz.inverse() * ray_cam;
            let wn = world.norm();
            dirs.push(if wn > 0.0 { world / wn } else { world });
            centers.push(image.camera_center());
            sigma_rad.push(noise / fx.max(fy));
            obs_out.push(inspection);
        }

        let centers_all: Vec<Point3<f64>> = self
            .image_set
            .images
            .iter()
            .map(|im| im.camera_center())
            .collect();
        let finite_horizon = camera_extents(&centers_all);

        let offsets = [0usize, dirs.len()];
        let tri = triangulate_batch(&dirs, &centers, &offsets)
            .expect("a direction, a centre and a noise pushed together per observation")[0];
        let du = depth_uncertainty_batch(&[tri], &dirs, &centers, &offsets, &sigma_rad)
            .expect("a direction, a centre and a noise pushed together per observation")[0];
        // The test reads the observations' own pixels and the measured noise,
        // as reclassification does; a point without either is reported without
        // a verdict rather than refused, since the diagnostics above stand.
        let plain = PointBearingFitOptions {
            soft_l1_scale: None,
            ..PointBearingFitOptions::default()
        };
        let scored =
            match self.point_or_bearing_scores(Some(&[point_idx]), None, Some(&plain), &p_test) {
                Err(PointOrBearingError::Reconstruction(ReconstructionError::Cancelled)) => {
                    return Err(ReconstructionError::Cancelled.into());
                }
                scored => scored.ok(),
            };
        progress.set_fraction(1.0);
        let point_or_bearing = scored.and_then(|scored| {
            let score = scored.scores[0]?;
            Some(PointOrBearingVerdict {
                sigma_px: scored.sigma_px,
                score,
                fit: scored.fits.and_then(|fits| fits[0]),
                finite: is_finite(&score, DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD),
            })
        });

        // Largest angle of any ray to the mean viewing direction.
        let mut mean = Vector3::zeros();
        for d in &dirs {
            mean += d;
        }
        let max_angle_from_mean_deg = if mean.norm() > 0.0 {
            let m = mean.normalize();
            dirs.iter()
                .map(|d| d.dot(&m).clamp(-1.0, 1.0).acos().to_degrees())
                .fold(0.0_f64, f64::max)
        } else {
            0.0
        };

        Ok(PointInspection {
            w: pt.w,
            position: pt.position,
            error: pt.rms_reprojection_error,
            color: pt.color,
            observations: obs_out,
            point_or_bearing,
            triangulated_point: tri.point,
            eigenvalues: tri.eigenvalues,
            condition_number: tri.condition_number,
            in_front: tri.in_front_of_all_cameras,
            depth: du.depth,
            sigma: du.sigma,
            inverse_depth_z: du.inverse_depth_z,
            resolvable_distance: du.resolvable_distance,
            finite_horizon,
            baseline_span: camera_extents(&centers),
            max_angle_from_mean_deg,
        })
    }

    /// Check what [`Self::inspect_point`] and the noise measurement behind its
    /// verdict index by: every observation names an image of the
    /// reconstruction and the point whose run of `observation_counts` it is
    /// in, the pixel columns are parallel to the observations, and every image
    /// can be read through its camera. The noise is measured over all
    /// observations, so this covers more than the inspected point's.
    fn check_inspectable(&self) -> Result<(), String> {
        self.validate_observation_columns()?;
        self.image_set.check_image_intrinsics()?;
        let set = &self.point_set;
        set.validate_observation_offsets()?;
        let point_count = set.points.len();
        if set.observation_counts.len() < point_count {
            return Err(format!(
                "observation_counts has {} entries for {point_count} points",
                set.observation_counts.len()
            ));
        }
        for (p, run) in set.observation_offsets.windows(2).enumerate() {
            for row in run[0]..run[1] {
                let named = set.tracks[row].point_index as usize;
                if named >= point_count {
                    return Err(format!(
                        "track row {row}: point index {named} out of range for {point_count} points"
                    ));
                }
                if named != p {
                    return Err(format!(
                        "track row {row} is an observation of point {named}, but \
                         observation_counts gives it to point {p}"
                    ));
                }
            }
        }
        // Without inline keypoints, the `.sift` reads are sized by this column.
        let image_count = self.image_set.images.len();
        if set.keypoints_xy.is_none() && set.max_track_feature_index.len() != image_count {
            return Err(format!(
                "max_track_feature_index has {} entries for {image_count} images",
                set.max_track_feature_index.len()
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
