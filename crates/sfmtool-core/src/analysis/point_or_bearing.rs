// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The point-or-bearing test over a reconstruction: rays and noise weights
//! built from observations at the reconstruction's own poses and lenses, and
//! the test over its stored points.
//!
//! [`observation_ray`] and [`track_rays`] build a ray, its camera centre and its
//! 2×3 noise weight from an `(image, pixel)` observation, through
//! [`observed_ray`]. They take any observation, stored or not, so every caller
//! that holds a reconstruction weights a track's rays alike: the stored-point
//! convenience [`SfmrReconstruction::point_or_bearing_scores`] here, and the
//! tracks that discovery assembles from `.sift` keypoints and the bench from
//! its uncommitted sightings. [`is_usable_point`] and [`fit_usable_point`] are
//! the consumer rule a caller that stores a finite verdict places it by, shared
//! by reclassification and the bench. See
//! `specs/core/reconstruction/batch-triangulation-api.md` § "Over a
//! reconstruction" and § "Fitting".

use std::borrow::Cow;

use nalgebra::{Matrix2x3, Point3, Vector3};
use ndarray::Array2;
use rayon::prelude::*;

use crate::analysis::infinity::InfinityInputError;
use crate::progress::Progress;
use crate::readable::Readable;
use crate::reconstruction::triangulation::point_or_bearing::{
    bearing_score_batch, check_batch_offsets, check_options, fit_point_and_bearing,
    fit_point_and_bearing_batch, observed_ray, BearingScore, PointBearingFit,
    PointBearingFitOptions, PointBearingInputError,
};
use crate::reconstruction::{ImageSet, ReconstructionError, SfmrReconstruction};
use crate::CameraIntrinsics;

/// One observation as the point-or-bearing test reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ObservationRay {
    /// The unit world-frame ray through the pixel.
    pub dir: Vector3<f64>,
    /// The observing image's camera centre.
    pub center: Point3<f64>,
    /// The ray's 2×3 world-frame noise weight, `(1/σ_px)·J·R`.
    pub weight: Matrix2x3<f64>,
}

/// A batch of tracks of rays, in the CSR layout the batch functions take (not
/// the bench's one-track `bench::classify::TrackRays`): track `t` owns
/// `dirs[offsets[t]..offsets[t+1]]` and the matching `centers` and `weights`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RayBatch {
    /// Unit world-frame rays.
    pub dirs: Vec<Vector3<f64>>,
    /// The camera centre of each ray.
    pub centers: Vec<Point3<f64>>,
    /// The 2×3 noise weight of each ray.
    pub weights: Vec<Matrix2x3<f64>>,
    /// `M + 1` track boundaries.
    pub offsets: Vec<usize>,
}

/// The ray, camera centre and noise weight of `pixel` in image `image_index`
/// of `image_set`, at per-axis pixel noise `sigma_px`, cast through the image's
/// intrinsics ([`ImageSet::image_intrinsics`]).
///
/// `None` when the index is past the image set, the pixel is not finite, or
/// [`observed_ray`] declines it (a `sigma_px` that is not finite and positive,
/// or a pixel outside the camera model's domain).
pub fn observation_ray(
    image_set: &ImageSet,
    image_index: usize,
    pixel: [f64; 2],
    sigma_px: f64,
) -> Option<ObservationRay> {
    let image = image_set.images.get(image_index)?;
    image_set.cameras.get(image.camera_index as usize)?;
    observation_ray_through(
        image_set,
        &image_set.image_intrinsics(image_index),
        image_index,
        pixel,
        sigma_px,
    )
}

/// [`observation_ray`] through `intrinsics`, the intrinsics of image
/// `image_index` that a caller looping over many observations has already
/// built, so that an adjusted camera is not built again for each one.
pub(crate) fn observation_ray_through(
    image_set: &ImageSet,
    intrinsics: &CameraIntrinsics,
    image_index: usize,
    pixel: [f64; 2],
    sigma_px: f64,
) -> Option<ObservationRay> {
    if !(pixel[0].is_finite() && pixel[1].is_finite()) {
        return None;
    }
    let image = image_set.images.get(image_index)?;
    let ray = observed_ray(intrinsics, &image.quaternion_wxyz, pixel, sigma_px)?;
    Some(ObservationRay {
        dir: ray.dir,
        center: image.camera_center(),
        weight: ray.weight,
    })
}

/// [`observation_ray`] over tracks of `(image_index, pixel)` observations,
/// CSR-style: track `t` owns `observations[offsets[t]..offsets[t+1]]`. The
/// result has one track per input track, in order, holding the rays of the
/// observations that give one; a track whose observations give fewer than two
/// is still there, and the batch functions return `None` for it.
///
/// # Errors
///
/// [`PointBearingInputError::OffsetsDecreasing`] or
/// [`PointBearingInputError::OffsetsPastRays`] when `offsets` decreases or
/// ends past `observations`, each observation counting as a ray. Empty
/// `offsets` is no tracks.
///
/// # Example
///
/// ```no_run
/// use sfmtool_core::analysis::point_or_bearing::track_rays;
/// use sfmtool_core::reconstruction::triangulation::bearing_score_batch;
/// # fn run(
/// #     recon: &sfmtool_core::SfmrReconstruction,
/// #     sigma_px: f64,
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// // Two candidate tracks, each a run of (image, pixel) sightings.
/// let observations = [
///     (0, [412.0, 230.5]),
///     (3, [398.2, 241.0]),
///     (1, [10.0, 20.0]),
///     (2, [12.5, 19.0]),
/// ];
/// let rays = track_rays(&recon.image_set, &observations, &[0, 2, 4], sigma_px)?;
/// let scores = bearing_score_batch(&rays.dirs, &rays.centers, &rays.offsets, &rays.weights)?;
/// # Ok(())
/// # }
/// ```
pub fn track_rays(
    image_set: &ImageSet,
    observations: &[(usize, [f64; 2])],
    offsets: &[usize],
    sigma_px: f64,
) -> Result<RayBatch, PointBearingInputError> {
    check_batch_offsets(offsets, observations.len())?;
    let m = offsets.len().saturating_sub(1);
    let intrinsics = image_set.all_image_intrinsics();
    let per_track: Vec<Vec<ObservationRay>> = (0..m)
        .into_par_iter()
        .map(|t| {
            observations[offsets[t]..offsets[t + 1]]
                .iter()
                .filter_map(|&(image, pixel)| {
                    let through = intrinsics.get(image)?;
                    observation_ray_through(image_set, through, image, pixel, sigma_px)
                })
                .collect()
        })
        .collect();
    let total: usize = per_track.iter().map(Vec::len).sum();
    let mut rays = RayBatch {
        dirs: Vec::with_capacity(total),
        centers: Vec::with_capacity(total),
        weights: Vec::with_capacity(total),
        offsets: Vec::with_capacity(m + 1),
    };
    rays.offsets.push(0);
    for track in per_track {
        for r in track {
            rays.dirs.push(r.dir);
            rays.centers.push(r.center);
            rays.weights.push(r.weight);
        }
        rays.offsets.push(rays.dirs.len());
    }
    Ok(rays)
}

/// Whether `x` is a position a consumer of the test stores for a track with
/// rays `dirs` cast from `centers`: finite, in front of every observing camera
/// along the ray its pixel gives (`(x − cᵢ) · dᵢ > 0`), and no nearer any of
/// their centres than `min_depth`.
///
/// The consumer rule of `specs/core/reconstruction/batch-triangulation-api.md`
/// § "Fitting": a point fit can end with no point, behind a camera, or almost
/// on a camera's centre, and none of those is a depth to store.
pub fn is_usable_point(
    x: &Point3<f64>,
    dirs: &[Vector3<f64>],
    centers: &[Point3<f64>],
    min_depth: f64,
) -> bool {
    x.coords.iter().all(|c| c.is_finite())
        && dirs
            .iter()
            .zip(centers)
            .all(|(d, c)| (x - c).dot(d) > 0.0 && (x - c).norm() >= min_depth)
}

/// The plain least-squares point fit of one track and the usable point it
/// gives, if any.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UsablePointFit {
    /// The fit, `None` when [`fit_point_and_bearing`] declined the track.
    pub fit: Option<PointBearingFit>,
    /// The fit's point when it is usable: in front of every camera, with a
    /// likelihood ratio `Λ` that reaches the threshold asked for, and
    /// [`is_usable_point`] at the minimum depth asked for.
    pub point: Option<Point3<f64>>,
}

/// Place a track with the plain least-squares point fit, started from `start`
/// when given, and keep the point when it is one to store.
///
/// The fit's own `Λ` has to reach `threshold`: the score that gave a finite
/// verdict is a prediction at `ρ = 0`, and where the geometry is degenerate it
/// can exceed the `Λ` the fit finds. A caller that places a point on another
/// ground than a finite verdict passes a `threshold` of 0, which every `Λ`
/// reaches. Reclassification and the bench both place points through this, so
/// they cannot come to disagree about which positions are usable.
///
/// # Errors
///
/// What [`fit_point_and_bearing`] refuses: `centers` or `weights` that do not
/// hold one entry per ray.
///
/// # Example
///
/// ```no_run
/// use sfmtool_core::analysis::point_or_bearing::fit_usable_point;
/// use sfmtool_core::reconstruction::triangulation::DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD;
/// # fn run(
/// #     rays: &sfmtool_core::analysis::point_or_bearing::RayBatch,
/// #     min_depth: f64,
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// let placed = fit_usable_point(
///     &rays.dirs,
///     &rays.centers,
///     &rays.weights,
///     None,
///     min_depth,
///     DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD,
/// )?;
/// if let Some(point) = placed.point {
///     println!("store the track finite at {point}");
/// }
/// # Ok(())
/// # }
/// ```
pub fn fit_usable_point(
    dirs: &[Vector3<f64>],
    centers: &[Point3<f64>],
    weights: &[Matrix2x3<f64>],
    start: Option<Point3<f64>>,
    min_depth: f64,
    threshold: f64,
) -> Result<UsablePointFit, PointBearingInputError> {
    let plain = PointBearingFitOptions {
        soft_l1_scale: None,
        ..PointBearingFitOptions::default()
    };
    let fit = fit_point_and_bearing(dirs, centers, weights, start, None, &plain)?;
    let point = fit
        .filter(|f| f.in_front_of_all_cameras && f.depth_likelihood_ratio >= threshold)
        .and_then(|f| f.point)
        .filter(|x| is_usable_point(x, dirs, centers, min_depth));
    Ok(UsablePointFit { fit, point })
}

/// The point-or-bearing test over a set of a reconstruction's points.
#[derive(Debug, Clone, PartialEq)]
pub struct PointOrBearingScores {
    /// The per-axis pixel noise the rays were weighted by: the caller's, or
    /// the reconstruction's [`reprojection_noise_px`](SfmrReconstruction::reprojection_noise_px).
    pub sigma_px: f64,
    /// The points scored, in the order of `scores`: the caller's indexes, or
    /// every point in order.
    pub point_indexes: Vec<usize>,
    /// One entry per entry of `point_indexes`; `None` where fewer than two of
    /// the point's observations give a usable ray.
    pub scores: Vec<Option<BearingScore>>,
    /// The fits, when asked for, aligned as `scores` and `None` in the same
    /// places.
    pub fits: Option<Vec<Option<PointBearingFit>>>,
}

/// Why [`SfmrReconstruction::point_or_bearing_scores`] could not run.
#[derive(Debug)]
pub enum PointOrBearingError {
    /// No `sigma_px` was given and the reconstruction has no observation of a
    /// finite point to measure one from.
    NoNoiseLevel,
    /// The given `sigma_px` is not finite and positive.
    InvalidNoiseLevel(f64),
    /// A point index is past the reconstruction's points.
    PointIndexOutOfRange {
        /// The index asked for.
        index: usize,
        /// How many points the reconstruction has.
        point_count: usize,
    },
    /// Reading the observations' pixels failed.
    Reconstruction(ReconstructionError),
    /// The fit options were refused: a `soft_l1_scale` that is not finite and
    /// positive.
    Fit(PointBearingInputError),
    /// The search options of
    /// [`find_points_at_infinity`](SfmrReconstruction::find_points_at_infinity)
    /// were refused.
    Discovery(InfinityInputError),
}

impl std::fmt::Display for PointOrBearingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoNoiseLevel => write!(
                f,
                "no sigma_px was given, and the reconstruction has no observation of a finite \
                 point to measure the reprojection noise from"
            ),
            Self::InvalidNoiseLevel(s) => {
                write!(
                    f,
                    "sigma_px must be finite and positive, got {}",
                    Readable(*s)
                )
            }
            Self::PointIndexOutOfRange { index, point_count } => write!(
                f,
                "point index {index} is past the reconstruction's {point_count} points"
            ),
            Self::Reconstruction(e) => write!(f, "{e}"),
            Self::Fit(e) => write!(f, "{e}"),
            Self::Discovery(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for PointOrBearingError {}

impl From<ReconstructionError> for PointOrBearingError {
    fn from(e: ReconstructionError) -> Self {
        Self::Reconstruction(e)
    }
}

impl From<PointBearingInputError> for PointOrBearingError {
    fn from(e: PointBearingInputError) -> Self {
        Self::Fit(e)
    }
}

impl From<InfinityInputError> for PointOrBearingError {
    fn from(e: InfinityInputError) -> Self {
        Self::Discovery(e)
    }
}

impl SfmrReconstruction {
    /// Run the point-or-bearing test on points of this reconstruction.
    ///
    /// For each point in `point_indexes` (every point when `None`), each
    /// observation becomes a ray and its noise weight through [`track_rays`],
    /// from the observation's pixel (the inline keypoint, or the `.sift`
    /// position for a `sift_files` reconstruction without the inline column)
    /// at the per-axis pixel noise `sigma_px`. An observation whose pixel is
    /// not finite, or that [`observed_ray`] declines, gives no ray. The rays
    /// are scored with [`bearing_score_batch`]. Points at infinity are scored
    /// like finite points, since they are the ones a finite verdict would
    /// promote.
    ///
    /// `sigma_px` defaults to [`Self::reprojection_noise_px`], and a `.sift`
    /// file is then read once for both. With `fit` given, the same rays are
    /// also fitted with [`fit_point_and_bearing_batch`] under those options,
    /// each finite point warm-started from its stored position. A report that
    /// sets `Λ` beside `depth_score` fits with `soft_l1_scale: None`, the plain
    /// least squares the score approximates. A `soft_l1_scale` in `fit` that
    /// is not finite and positive is refused with [`PointOrBearingError::Fit`],
    /// before any pixel is read.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use sfmtool_core::reconstruction::triangulation::{
    ///     is_finite, DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD,
    /// };
    /// use sfmtool_core::SfmrReconstruction;
    /// # fn run(recon: &SfmrReconstruction) -> Result<(), Box<dyn std::error::Error>> {
    /// let result = recon.point_or_bearing_scores(None, None, None)?;
    /// for (&point, score) in result.point_indexes.iter().zip(&result.scores) {
    ///     let finite = score
    ///         .as_ref()
    ///         .is_some_and(|s| is_finite(s, DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD));
    ///     println!("point {point}: finite {finite}");
    /// }
    /// # Ok(())
    /// # }
    /// ```
    pub fn point_or_bearing_scores(
        &self,
        point_indexes: Option<&[usize]>,
        sigma_px: Option<f64>,
        fit: Option<&PointBearingFitOptions>,
    ) -> Result<PointOrBearingScores, PointOrBearingError> {
        let point_count = self.point_set.points.len();
        let point_indexes: Vec<usize> = match point_indexes {
            Some(idx) => {
                if let Some(&index) = idx.iter().find(|&&i| i >= point_count) {
                    return Err(PointOrBearingError::PointIndexOutOfRange { index, point_count });
                }
                idx.to_vec()
            }
            None => (0..point_count).collect(),
        };
        if let Some(s) = sigma_px {
            if !(s.is_finite() && s > 0.0) {
                return Err(PointOrBearingError::InvalidNoiseLevel(s));
            }
        }
        if let Some(options) = fit {
            check_options(options)?;
        }

        // The images whose pixels are read: those of the points asked for and,
        // when the noise level is to be measured, those that observe a finite
        // point, so that a `.sift` file is read once for both.
        let mut wanted = match sigma_px {
            Some(_) => vec![false; self.image_set.images.len()],
            None => self.finite_observing_images(),
        };
        for &p in &point_indexes {
            let observations = self
                .observations_for_point(p)
                .expect("point_indexes were checked against the point count above");
            for obs in observations {
                wanted[obs.image_index as usize] = true;
            }
        }
        let pixels: Cow<'_, Array2<f32>> = self.observation_pixels(&wanted, &Progress::none())?;
        let sigma_px = match sigma_px {
            Some(s) => s,
            None => self
                .reprojection_noise_from_pixels(&pixels, &Progress::none())?
                .sigma_px
                .ok_or(PointOrBearingError::NoNoiseLevel)?,
        };

        let mut observations = Vec::new();
        let mut offsets = Vec::with_capacity(point_indexes.len() + 1);
        offsets.push(0);
        for &p in &point_indexes {
            let start = self.point_set.observation_offsets[p];
            let track = self
                .observations_for_point(p)
                .expect("point_indexes were checked against the point count above");
            for (k, obs) in track.iter().enumerate() {
                let row = start + k;
                observations.push((
                    obs.image_index as usize,
                    [pixels[[row, 0]] as f64, pixels[[row, 1]] as f64],
                ));
            }
            offsets.push(observations.len());
        }
        let rays = track_rays(&self.image_set, &observations, &offsets, sigma_px)?;

        let scores = bearing_score_batch(&rays.dirs, &rays.centers, &rays.offsets, &rays.weights)?;
        let fits = fit
            .map(|options| {
                let starts: Vec<Point3<f64>> = point_indexes
                    .iter()
                    .map(|&p| {
                        let point = &self.point_set.points[p];
                        if point.is_at_infinity() {
                            Point3::new(f64::NAN, f64::NAN, f64::NAN)
                        } else {
                            point.position
                        }
                    })
                    .collect();
                fit_point_and_bearing_batch(
                    &rays.dirs,
                    &rays.centers,
                    &rays.offsets,
                    &rays.weights,
                    Some(&starts),
                    None,
                    options,
                )
            })
            .transpose()?;
        Ok(PointOrBearingScores {
            sigma_px,
            point_indexes,
            scores,
            fits,
        })
    }
}

#[cfg(test)]
mod tests;
