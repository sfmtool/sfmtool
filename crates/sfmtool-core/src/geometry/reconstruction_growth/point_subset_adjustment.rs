// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The adjustment step of a growth loop ([`bundle_adjust_point_subset`]):
//! choose a bundle adjustment's observations as a point subset, adjust the
//! poses, the points and the released camera parameters over them, and count
//! the adjusted observations that end as inliers. See
//! `specs/core/geometry/reconstruction-growth.md` § "The adjustment step".
//!
//! The observations, points and poses are in the form the other growth steps
//! read (the [module](super::steps) beside this one states it): parallel
//! observation arrays, one `points` row per point that is unplaced, a position
//! or a direction, and one world-to-camera pose per image.

use nalgebra::{UnitQuaternion, Vector3};

use crate::geometry::bundle_adjust::{
    bundle_adjust, focal_is_releasable, BaCameras, BaInputError, BaSchedule, CameraRelease,
    FreePointDecision, FreePointPolicy, DEFAULT_PROTECTED_LOSS_SCALE, DEFAULT_SCHEDULE,
};
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::bundle_adjust::{check_schedule, distortion_is_releasable};
use crate::reconstruction::point_subset::{
    select_point_subset_of_tracks, PointOrder, PointSubsetError, PointSubsetOptions,
    PointSubsetTracks,
};
use crate::CameraIntrinsics;

/// How [`bundle_adjust_point_subset`] adjusts and scores, apart from which
/// observations it adjusts over (its `order` and `subset` arguments).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PointSubsetAdjustmentOptions<'a> {
    /// What the adjustment may move of the camera, besides the poses and the
    /// points. A release the camera's model cannot take is refused, and so is
    /// a per-image release, since a growth loop holds no per-image
    /// adjustments.
    pub release: CameraRelease,
    /// Whether a free point may change between a position and a direction
    /// (the kernel's storage decision).
    pub free_points: FreePointPolicy,
    /// The trim rounds: at least one, each with a trim that is a positive
    /// number of pixels or infinity and a positive finite loss scale.
    pub schedule: &'a [BaSchedule],
    /// The Levenberg-Marquardt iteration budget of each round.
    pub max_iters: usize,
    /// The trim survivors a point needs to stay in a round.
    pub min_track: usize,
    /// Below this many trim survivors a round exits degenerate: the state
    /// passes through and every residual norm is `+∞`.
    pub min_obs: usize,
    /// The inlier bound in pixels, positive: an adjusted observation whose
    /// residual norm is strictly below it is an inlier.
    pub inlier_px: f64,
}

impl Default for PointSubsetAdjustmentOptions<'_> {
    /// The camera held, the kernel's default free-point policy and schedule,
    /// 60 iterations a round, a minimum track of 2, a degenerate floor of 12
    /// observations, and the 3 px inlier bound a resection is scored at.
    fn default() -> Self {
        Self {
            release: CameraRelease::HELD,
            free_points: FreePointPolicy::default(),
            schedule: &DEFAULT_SCHEDULE,
            max_iters: 60,
            min_track: 2,
            min_obs: 12,
            inlier_px: 3.0,
        }
    }
}

/// The result of [`bundle_adjust_point_subset`]. The poses and the points are
/// adjusted in place; this carries what has no in-place home.
#[derive(Clone, Debug)]
pub struct PointSubsetAdjustment {
    /// The camera after the adjustment: the input camera with its released
    /// parameters replaced by the solved ones.
    pub camera: CameraIntrinsics,
    /// One flag per point: whether its `points` row is a unit direction after
    /// the adjustment. `false` for a row the adjustment left unplaced.
    pub point_at_infinity: Vec<bool>,
    /// One flag per observation: whether the adjustment was given it.
    pub observation_in_adjustment: Vec<bool>,
    /// One value per observation: the reprojection residual norm in pixels at
    /// the adjusted state, and `+∞` for an observation the adjustment was not
    /// given, one whose point is unplaced, behind the camera or outside the
    /// camera model's domain, and every observation when a round exited
    /// degenerate.
    pub residual_norms: Vec<f64>,
    /// How many residual norms are strictly below
    /// [`PointSubsetAdjustmentOptions::inlier_px`].
    pub inlier_count: usize,
    /// The denominator of [`Self::inlier_fraction`]: how many observations the
    /// reference selection keeps. The reference selection is the point subset
    /// of every candidate observation, whether or not its point is placed,
    /// under the caller's order and options with a minimum track length of 1.
    /// It reads no point and no pose, so it is the same number for every
    /// adjustment of the same observations, images, order and caps.
    pub inlier_denominator: usize,
    /// `inlier_count / max(inlier_denominator, 1)`.
    pub inlier_fraction: f64,
    /// The kernel's end-of-solve storage decision; `None` under
    /// [`FreePointPolicy::NO_CROSS`] and when a round exited degenerate.
    pub free_point_decision: Option<FreePointDecision>,
}

/// Why [`bundle_adjust_point_subset`] returned no adjustment: input it
/// refused, or a cancellation.
#[derive(Debug)]
pub enum PointSubsetAdjustmentError {
    /// An array's length differs from that of `reference`, the array it is
    /// parallel to.
    Length {
        /// The array whose length is wrong.
        array: &'static str,
        /// Its length.
        len: usize,
        /// The array it is parallel to.
        reference: &'static str,
        /// That array's length.
        expected: usize,
    },
    /// The schedule is not one the adjustment runs, with the reason
    /// (`reconstruction::bundle_adjust::check_schedule`'s).
    Schedule(String),
    /// [`PointSubsetAdjustmentOptions::inlier_px`] is NaN, zero or negative.
    InlierBound {
        /// The bound given.
        inlier_px: f64,
    },
    /// The focal is released on a camera whose model the kernel's focal
    /// column is not exact for.
    FocalNotReleasable {
        /// The camera model's name.
        camera_model: &'static str,
    },
    /// The distortion is released on a camera that has none the kernel can
    /// release.
    DistortionNotReleasable {
        /// The camera model's name.
        camera_model: &'static str,
    },
    /// The release asks for a per-image parameter.
    PerImageRelease,
    /// The selection refused the observation arrays, the order or the subset
    /// options. A row it names is an index into the caller's arrays.
    Selection(PointSubsetError),
    /// The kernel refused its input: a camera whose rolling shutter the
    /// projection cannot apply.
    Adjustment(BaInputError),
    /// The caller cancelled the `Progress`.
    Cancelled,
}

impl std::fmt::Display for PointSubsetAdjustmentError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Length {
                array,
                len,
                reference,
                expected,
            } => write!(
                f,
                "{array} has {len} entries but {reference} has {expected}"
            ),
            Self::Schedule(reason) => write!(f, "{reason}"),
            Self::InlierBound { inlier_px } => write!(
                f,
                "the inlier bound is {inlier_px} px, and it must be a positive number of pixels"
            ),
            Self::FocalNotReleasable { camera_model } => {
                write!(f, "the focal cannot be released on a {camera_model} camera")
            }
            Self::DistortionNotReleasable { camera_model } => write!(
                f,
                "the {camera_model} camera has no distortion the adjustment can release"
            ),
            Self::PerImageRelease => write!(
                f,
                "a per-image release is not taken: the adjustment holds no per-image adjustments"
            ),
            Self::Selection(e) => e.fmt(f),
            Self::Adjustment(e) => e.fmt(f),
            Self::Cancelled => write!(f, "the adjustment was cancelled"),
        }
    }
}

impl std::error::Error for PointSubsetAdjustmentError {}

impl From<Cancelled> for PointSubsetAdjustmentError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

/// `Err` unless `len` is `expected`.
pub(super) fn check_length(
    array: &'static str,
    len: usize,
    reference: &'static str,
    expected: usize,
) -> Result<(), PointSubsetAdjustmentError> {
    if len == expected {
        Ok(())
    } else {
        Err(PointSubsetAdjustmentError::Length {
            array,
            len,
            reference,
            expected,
        })
    }
}

/// `Err` unless `options` are ones the adjustment runs on `camera`: a usable
/// schedule, a positive inlier bound, and a release the camera's model takes.
pub(super) fn check_options(
    camera: &CameraIntrinsics,
    options: &PointSubsetAdjustmentOptions<'_>,
) -> Result<(), PointSubsetAdjustmentError> {
    check_schedule(options.schedule)
        .map_err(|e| PointSubsetAdjustmentError::Schedule(e.to_string()))?;
    if options.inlier_px.is_nan() || options.inlier_px <= 0.0 {
        return Err(PointSubsetAdjustmentError::InlierBound {
            inlier_px: options.inlier_px,
        });
    }
    let release = options.release;
    if release.image_focal
        || release.image_principal_point
        || release.image_radial_bspline
        || release.image_rolling_shutter
    {
        return Err(PointSubsetAdjustmentError::PerImageRelease);
    }
    if release.focal && !focal_is_releasable(&camera.model) {
        return Err(PointSubsetAdjustmentError::FocalNotReleasable {
            camera_model: camera.model_name(),
        });
    }
    if release.distortion && !distortion_is_releasable(camera) {
        return Err(PointSubsetAdjustmentError::DistortionNotReleasable {
            camera_model: camera.model_name(),
        });
    }
    Ok(())
}

/// The point subset of the observations `rows` names, as the indexes of the
/// observations it keeps, ascending. `rows` is ascending.
#[allow(clippy::too_many_arguments)]
pub(super) fn select_rows(
    rows: &[usize],
    point_indexes: &[u32],
    image_indexes: &[u32],
    point_count: usize,
    image_count: usize,
    order: &PointOrder,
    subset: &PointSubsetOptions,
    progress: &Progress<'_>,
) -> Result<Vec<usize>, PointSubsetAdjustmentError> {
    let points: Vec<u32> = rows.iter().map(|&k| point_indexes[k]).collect();
    let images: Vec<u32> = rows.iter().map(|&k| image_indexes[k]).collect();
    let tracks = PointSubsetTracks {
        point_indexes: &points,
        image_indexes: &images,
        point_count,
        image_count,
        // No positions: an unplaced point has none, and the rank and random
        // orders read none. The spread order is refused for lack of them.
        positions_xyzw: None,
    };
    let selection =
        select_point_subset_of_tracks(&tracks, order, subset, progress).map_err(|e| match e {
            PointSubsetError::Cancelled => PointSubsetAdjustmentError::Cancelled,
            // The selection numbers the rows it was given; name the caller's.
            PointSubsetError::IndexOutOfRange {
                array,
                row,
                index,
                count,
            } => PointSubsetAdjustmentError::Selection(PointSubsetError::IndexOutOfRange {
                array,
                row: rows[row],
                index,
                count,
            }),
            PointSubsetError::TracksNotSorted { row } => {
                PointSubsetAdjustmentError::Selection(PointSubsetError::TracksNotSorted {
                    row: rows[row],
                })
            }
            other => PointSubsetAdjustmentError::Selection(other),
        })?;
    Ok(rows
        .iter()
        .zip(&selection.keep_observation)
        .filter_map(|(&k, &keep)| keep.then_some(k))
        .collect())
}

/// Choose a bundle adjustment's observations as a point subset, adjust over
/// them, and count the inliers.
///
/// The observations are the parallel arrays `point_indexes` (nondecreasing
/// over the candidates), `image_indexes` and `uv`; `candidates` marks the ones
/// the adjustment may be given, and `None` marks all of them. The observations
/// the adjustment is given are the point subset
/// ([`select_point_subset_of_tracks`]) of the candidates whose point is placed
/// (the first coordinate of its `points` row is finite), taken in `order`
/// under `subset`, whose [`PointSubsetOptions::images`] names the images to
/// adjust: pass the posed ones. The kernel ([`bundle_adjust`]) then refines,
/// in place, the poses of the images and the rows of the points those
/// observations name. Every other pose is left as it is. Every other point row
/// comes back as the kernel leaves a point it was given no observation of:
/// unplaced once a second round has run, and as it went in after a one-round
/// schedule or a first round that exits degenerate. A loop refills the unplaced
/// rows with
/// [`triangulate_unplaced_points`](super::triangulate_unplaced_points).
///
/// `point_at_infinity` marks the rows that are unit directions, and `None` is
/// no row; the representation each point ends with is
/// [`PointSubsetAdjustment::point_at_infinity`].
///
/// The result carries the residual norm of every observation at the adjusted
/// state, how many are below [`PointSubsetAdjustmentOptions::inlier_px`], and
/// that count as a fraction of
/// [`PointSubsetAdjustment::inlier_denominator`], a count that does not depend
/// on the points or the poses, so that the fractions of adjustments at
/// different focals or from different triangulations of the same observations
/// compare.
///
/// `progress` reports three phases, `Select reference observations`,
/// `Select observations` and `Adjust poses and points`, the selection's and
/// the kernel's own phases under them, and is how the call is asked to stop.
///
/// # Example
///
/// ```no_run
/// use nalgebra::{UnitQuaternion, Vector3};
/// use sfmtool_core::geometry::{
///     bundle_adjust_point_subset, CameraRelease, PointSubsetAdjustmentOptions,
/// };
/// use sfmtool_core::progress::Progress;
/// use sfmtool_core::reconstruction::point_subset::{PointOrder, PointSubsetOptions};
/// use sfmtool_core::CameraIntrinsics;
/// # #[allow(clippy::too_many_arguments)]
/// # fn run(
/// #     camera: &CameraIntrinsics,
/// #     point_indexes: &[u32],
/// #     image_indexes: &[u32],
/// #     uv: &[[f64; 2]],
/// #     quaternions: &mut [UnitQuaternion<f64>],
/// #     translations: &mut [Vector3<f64>],
/// #     points: &mut [[f64; 3]],
/// #     rank: Vec<f64>,
/// #     posed: Vec<bool>,
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// let adjusted = bundle_adjust_point_subset(
///     camera,
///     point_indexes,
///     image_indexes,
///     uv,
///     None,
///     quaternions,
///     translations,
///     points,
///     None,
///     &PointOrder::Rank(rank),
///     &PointSubsetOptions {
///         max_points: Some(3000),
///         max_observations_per_image: Some(250),
///         min_observations_per_image: 0,
///         images: Some(posed),
///         ..PointSubsetOptions::default()
///     },
///     &PointSubsetAdjustmentOptions {
///         release: CameraRelease::FOCAL,
///         inlier_px: 2.0,
///         ..PointSubsetAdjustmentOptions::default()
///     },
///     &Progress::none(),
/// )?;
/// println!(
///     "focal {}, {} of {} inliers",
///     adjusted.camera.focal_lengths().0,
///     adjusted.inlier_count,
///     adjusted.inlier_denominator
/// );
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// A [`PointSubsetAdjustmentError`], with nothing moved, when an array's
/// length does not match what it is parallel to (`image_indexes`, `uv` and
/// `candidates` to `point_indexes`; `translations` to `quaternions`;
/// `point_at_infinity` to `points`), the schedule is empty or holds a round
/// with a trim or loss scale that is not usable, the inlier bound is not a
/// positive number, the release names a parameter the camera's model cannot
/// release or a per-image one, the selection refuses the candidates, the
/// order or the subset options (an index not below its count, point indexes
/// that decrease, a rank of the wrong length or holding a NaN, image flags of
/// the wrong length, a cap of zero, a minimum track length of zero, a
/// per-image floor above the per-image cap, the spread order), or the camera
/// carries a rolling shutter the projection cannot apply.
/// [`PointSubsetAdjustmentError::Cancelled`] when `progress` was cancelled;
/// the poses and points are then the ones the stopped solve reached.
#[allow(clippy::too_many_arguments)]
pub fn bundle_adjust_point_subset(
    camera: &CameraIntrinsics,
    point_indexes: &[u32],
    image_indexes: &[u32],
    uv: &[[f64; 2]],
    candidates: Option<&[bool]>,
    quaternions: &mut [UnitQuaternion<f64>],
    translations: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    point_at_infinity: Option<&[bool]>,
    order: &PointOrder,
    subset: &PointSubsetOptions,
    options: &PointSubsetAdjustmentOptions<'_>,
    progress: &Progress<'_>,
) -> Result<PointSubsetAdjustment, PointSubsetAdjustmentError> {
    let n_obs = point_indexes.len();
    let n_img = quaternions.len();
    let n_pt = points.len();
    check_length("image_indexes", image_indexes.len(), "point_indexes", n_obs)?;
    check_length("uv", uv.len(), "point_indexes", n_obs)?;
    if let Some(mask) = candidates {
        check_length("candidates", mask.len(), "point_indexes", n_obs)?;
    }
    check_length("translations", translations.len(), "quaternions", n_img)?;
    if let Some(mask) = point_at_infinity {
        check_length("point_at_infinity", mask.len(), "points", n_pt)?;
    }
    check_options(camera, options)?;
    let release = options.release;
    progress.check_cancel()?;

    let [select_progress, adjust_progress] = progress.split([0.05, 0.95]);
    let candidate_rows: Vec<usize> = match candidates {
        Some(mask) => (0..n_obs).filter(|&k| mask[k]).collect(),
        None => (0..n_obs).collect(),
    };
    // The reference selection comes first: it checks every candidate's
    // indexes, so the rows of `points` read below exist.
    let inlier_denominator = {
        let phase = select_progress.phase("Select reference observations");
        let reference = PointSubsetOptions {
            min_track_length: 1,
            ..subset.clone()
        };
        select_rows(
            &candidate_rows,
            point_indexes,
            image_indexes,
            n_pt,
            n_img,
            order,
            &reference,
            &phase,
        )?
        .len()
    };
    let adjusted_rows: Vec<usize> = {
        let phase = select_progress.phase("Select observations");
        let placed_rows: Vec<usize> = candidate_rows
            .iter()
            .copied()
            .filter(|&k| points[point_indexes[k] as usize][0].is_finite())
            .collect();
        select_rows(
            &placed_rows,
            point_indexes,
            image_indexes,
            n_pt,
            n_img,
            order,
            subset,
            &phase,
        )?
    };

    let obs_img: Vec<u32> = adjusted_rows.iter().map(|&k| image_indexes[k]).collect();
    let obs_pt: Vec<u32> = adjusted_rows.iter().map(|&k| point_indexes[k]).collect();
    let obs_uv: Vec<[f64; 2]> = adjusted_rows.iter().map(|&k| uv[k]).collect();
    let ba = {
        let phase = adjust_progress.phase("Adjust poses and points");
        // The distortion is `k1` on one model and the spline on two others,
        // and the kernel decides each flag by the camera's model.
        bundle_adjust(
            &BaCameras::shared(camera, n_img),
            quaternions,
            translations,
            points,
            &obs_uv,
            &obs_img,
            &obs_pt,
            point_at_infinity,
            None,
            options.free_points,
            None,
            DEFAULT_PROTECTED_LOSS_SCALE,
            release.focal,
            release.distortion,
            release.distortion,
            release.principal_point,
            false,
            false,
            false,
            false,
            None,
            options.schedule,
            options.max_iters,
            options.min_track,
            options.min_obs,
            &phase,
        )
        .map_err(PointSubsetAdjustmentError::Adjustment)?
    };
    progress.check_cancel()?;

    let mut observation_in_adjustment = vec![false; n_obs];
    let mut residual_norms = vec![f64::INFINITY; n_obs];
    for (&k, &norm) in adjusted_rows.iter().zip(&ba.residual_norms) {
        observation_in_adjustment[k] = true;
        residual_norms[k] = norm;
    }
    let inlier_count = ba
        .residual_norms
        .iter()
        .filter(|&&norm| norm < options.inlier_px)
        .count();
    // A row the adjustment left unplaced is no direction, whatever the
    // kernel's flag for it says.
    let point_at_infinity: Vec<bool> = ba
        .point_at_infinity
        .iter()
        .zip(points.iter())
        .map(|(&at_infinity, row)| at_infinity && row[0].is_finite())
        .collect();
    let camera = ba
        .cameras
        .into_iter()
        .next()
        .expect("the kernel returns one camera per input camera");
    Ok(PointSubsetAdjustment {
        camera,
        point_at_infinity,
        observation_in_adjustment,
        residual_norms,
        inlier_count,
        inlier_denominator,
        inlier_fraction: inlier_count as f64 / inlier_denominator.max(1) as f64,
        free_point_decision: ba.free_point_decision,
    })
}

#[cfg(test)]
mod tests;
