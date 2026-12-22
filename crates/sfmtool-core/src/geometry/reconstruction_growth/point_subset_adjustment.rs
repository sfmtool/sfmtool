// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The adjustment step of a growth loop ([`bundle_adjust_point_subset`]):
//! choose a bundle adjustment's observations as a point subset, adjust the
//! poses, the points and the released camera parameters over them in passes
//! ([`bundle_adjust_in_passes`]), and count the adjusted observations that
//! end as inliers. See `specs/core/geometry/point-subset-adjustment.md`.
//!
//! The observations, points and poses are in the form the other growth steps
//! read (the [module](super::steps) beside this one states it): parallel
//! observation arrays, one `points` row per point that is unplaced, a position
//! or a direction, and one world-to-camera pose per image.

use nalgebra::{UnitQuaternion, Vector3};

use crate::analysis::reprojection_noise::camera_keypoint_resolution_px;
use crate::geometry::bundle_adjust::{
    bundle_adjust, bundle_adjust_in_passes, focal_is_releasable, median_noise,
    AdjustmentPassesError, AdjustmentPassesOptions, BaCameras, BaInputError, BaSchedule,
    CameraRelease, ConsensusStart, FreePointDecision, FreePointPolicy, ImageClass, Inclusion,
    ObservationInclusion, PassReport, PassesEnd, PointInclusion, DEFAULT_PROTECTED_LOSS_SCALE,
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
#[derive(Clone, Debug)]
pub struct PointSubsetAdjustmentOptions<'a> {
    /// What the adjustment may move of the camera, besides the poses and the
    /// points. A release the camera's model cannot take is refused, and so is
    /// a per-image release, since a growth loop holds no per-image
    /// adjustments.
    pub release: CameraRelease,
    /// Whether a free point may change between a position and a direction
    /// (the storage decision).
    pub free_points: FreePointPolicy,
    /// `None`, the default: the adjustment in passes, under [`Self::passes`].
    /// `Some`: the staged kernel under this trim schedule, as every
    /// adjustment step ran before the passes; it stays while the schedule's
    /// types do, and goes with them. At least one round,
    /// each with a trim that is a positive number of pixels or infinity and a
    /// positive finite loss scale.
    pub schedule: Option<&'a [BaSchedule]>,
    /// The settings of the passes, read where [`Self::schedule`] is `None`:
    /// each solve's loss scale, guard, iteration budget and degenerate exit,
    /// the decision steps' settings, and when the passes stop. The inlier
    /// count reads their inlier test, `passes.classes.inlier_sigmas`.
    pub passes: AdjustmentPassesOptions,
    /// The observations each solve's guard spares, parallel to
    /// `point_indexes`, read where [`Self::schedule`] is `None`
    /// ([`bundle_adjust_in_passes`]'s `guard_spared`): one the adjustment is
    /// given passes the guard however far off its start puts it, and every
    /// step tests it as any other. `None`, the default, spares none.
    pub guard_spared: Option<&'a [bool]>,
    /// The Levenberg-Marquardt iteration budget of each round of
    /// [`Self::schedule`]; the passes take theirs from
    /// [`AdjustmentPassesOptions::max_iters`].
    pub max_iters: usize,
    /// The trim survivors a point needs to stay in a round of
    /// [`Self::schedule`]. The passes' track test has its own,
    /// [`AdjustmentPassesOptions::tracks`].
    pub min_track: usize,
    /// Below this many trim survivors a round of [`Self::schedule`] exits
    /// degenerate: the state passes through and every residual norm is `+∞`.
    /// The passes take theirs from [`AdjustmentPassesOptions::min_obs`].
    pub min_obs: usize,
    /// The inlier bound in pixels under [`Self::schedule`], positive: an
    /// adjusted observation whose residual norm is strictly below it is an
    /// inlier. The passes count in units of the noise level instead.
    pub inlier_px: f64,
}

impl Default for PointSubsetAdjustmentOptions<'_> {
    /// The camera held, the default free-point policy, and the adjustment in
    /// passes at the passes' own defaults. The schedule's settings, read only
    /// under an explicit schedule, are 60 iterations a round, a minimum track
    /// of 2, a degenerate floor of 12 observations and the 3 px inlier bound
    /// a resection is scored at.
    fn default() -> Self {
        Self {
            release: CameraRelease::HELD,
            free_points: FreePointPolicy::default(),
            schedule: None,
            passes: AdjustmentPassesOptions::default(),
            guard_spared: None,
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
    /// camera model's domain, and every observation when a solve exited
    /// degenerate.
    pub residual_norms: Vec<f64>,
    /// The bound the inliers are counted under, px:
    /// [`PointSubsetAdjustmentOptions::inlier_px`] under a schedule, and
    /// under the passes their inlier test, `passes.classes.inlier_sigmas`
    /// times [`PointSubsetPasses::sigma_px`]. `None` where the passes
    /// measured no noise level, and no observation is then an inlier.
    pub inlier_bound_px: Option<f64>,
    /// How many observations are inliers: under a schedule, the adjusted
    /// ones whose residual norm is strictly below the bound; under the
    /// passes, the adjusted ones still in the solve when the passes end,
    /// neither set aside nor of a point set aside, whose residual norm is
    /// strictly below the bound.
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
    /// The storage decision at the end of the last solve: the kernel's under
    /// a schedule, and under the passes the last pass's, with `to_finite`
    /// and `to_direction` counting the points still in the solve that the
    /// rows returned hold in the other representation from the input's, over
    /// the whole adjustment. `None` under [`FreePointPolicy::NO_CROSS`] and
    /// when a solve exited degenerate.
    pub free_point_decision: Option<FreePointDecision>,
    /// What the passes did and decided; `None` under an explicit
    /// [`PointSubsetAdjustmentOptions::schedule`].
    pub passes: Option<PointSubsetPasses>,
}

/// What the passes of [`bundle_adjust_point_subset`] did and decided. An
/// observation is its row in the caller's arrays, a point its row of
/// `points` and an image its pose's index.
#[derive(Clone, Debug, PartialEq)]
pub struct PointSubsetPasses {
    /// The capture's noise level at the adjusted state, px: the median
    /// estimate ([`median_noise`]) over the observations still in the solve
    /// when the passes end, at their residuals there. `None` where nothing
    /// was measured.
    pub sigma_px: Option<f64>,
    /// How the passes ended: [`PassesEnd::Settled`],
    /// [`PassesEnd::PassLimit`] or [`PassesEnd::Degenerate`]; a cancelled
    /// call returns [`PointSubsetAdjustmentError::Cancelled`] instead.
    pub end: PassesEnd,
    /// What the consensus start did before the first pass, its observations
    /// in the caller's rows; `None` where it did not run.
    pub consensus_start: Option<ConsensusStart>,
    /// One report per pass, its observations in the caller's rows.
    pub passes: Vec<PassReport>,
    /// The observations still set aside as mismatches when the passes
    /// ended. They are not inliers, and their residual norms are reported.
    pub set_aside: Vec<usize>,
    /// The points still set aside when the passes ended. Each comes back
    /// unplaced, for a loop to triangulate again.
    pub points_set_aside: Vec<usize>,
    /// The images classed stuck when the passes ended.
    pub stuck: Vec<usize>,
    /// The images classed unconstrained when the passes ended: among them
    /// every image the adjustment was given no observation of.
    pub unconstrained: Vec<usize>,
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
    /// A setting of [`PointSubsetAdjustmentOptions::passes`] is out of its
    /// range ([`AdjustmentPassesOptions::check`]).
    Passes(AdjustmentPassesError),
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
            Self::Passes(e) => write!(f, "the passes' settings: {e}"),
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

/// `Err` unless `options` are ones the adjustment runs on `camera`: under a
/// schedule a usable schedule and a positive inlier bound, under the passes
/// settings in their ranges, and a release the camera's model takes.
pub(super) fn check_options(
    camera: &CameraIntrinsics,
    options: &PointSubsetAdjustmentOptions<'_>,
) -> Result<(), PointSubsetAdjustmentError> {
    match options.schedule {
        Some(schedule) => {
            check_schedule(schedule)
                .map_err(|e| PointSubsetAdjustmentError::Schedule(e.to_string()))?;
            if options.inlier_px.is_nan() || options.inlier_px <= 0.0 {
                return Err(PointSubsetAdjustmentError::InlierBound {
                    inlier_px: options.inlier_px,
                });
            }
        }
        None => options
            .passes
            .check()
            .map_err(PointSubsetAdjustmentError::Passes)?,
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
/// adjust: pass the posed ones.
///
/// By default the adjustment in passes ([`bundle_adjust_in_passes`]) then
/// refines, in place, the poses of the images and the rows of the points
/// those observations name, deciding between its solves which observations
/// and points to set aside. Every other pose is left as it is. Every other
/// point row comes back unplaced, and so does every point still set aside
/// when the passes end: its row was estimated at poses the adjustment moved,
/// or fewer than the track test's minimum of its observations agreed with it.
/// An observation still set aside as a mismatch stays given, with its
/// residual norm, and is not an inlier. Under an explicit
/// [`PointSubsetAdjustmentOptions::schedule`] the kernel ([`bundle_adjust`])
/// adjusts instead, and every point row it was given no observation of comes
/// back as the kernel leaves it: unplaced once a second round has run, and as
/// it went in after a one-round schedule or a first round that exits
/// degenerate. A loop refills the unplaced rows with
/// [`triangulate_unplaced_points`](super::triangulate_unplaced_points).
///
/// `point_at_infinity` marks the rows that are unit directions, and `None` is
/// no row; the representation each point ends with is
/// [`PointSubsetAdjustment::point_at_infinity`].
///
/// The result carries the residual norm of every observation at the adjusted
/// state, how many are inliers, and that count as a fraction of
/// [`PointSubsetAdjustment::inlier_denominator`], a count that does not depend
/// on the points or the poses. Under the passes an inlier is within their
/// inlier test, `passes.classes.inlier_sigmas` times the noise level the
/// adjusted state measures ([`PointSubsetPasses::sigma_px`]), so the bound
/// means the same on every capture; under a schedule it is within
/// [`PointSubsetAdjustmentOptions::inlier_px`]. Fractions counted under one
/// bound compare between adjustments at different focals or from different
/// triangulations of the same observations;
/// [`PointSubsetAdjustment::inlier_bound_px`] is the bound, and a caller
/// comparing adjustments whose noise levels differ counts their
/// `residual_norms` under one.
///
/// `progress` reports three phases, `Select reference observations`,
/// `Select observations` and `Adjust poses and points`, the selection's
/// phases and the passes' (or the kernel's rounds) under them, and is how the
/// call is asked to stop.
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
///         ..PointSubsetAdjustmentOptions::default()
///     },
///     &Progress::none(),
/// )?;
/// println!(
///     "focal {}, {} of {} inliers within {:?} px",
///     adjusted.camera.focal_lengths().0,
///     adjusted.inlier_count,
///     adjusted.inlier_denominator,
///     adjusted.inlier_bound_px
/// );
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// A [`PointSubsetAdjustmentError`], with nothing moved, when an array's
/// length does not match what it is parallel to (`image_indexes`, `uv`,
/// `candidates` and `options.guard_spared` to `point_indexes`; `translations` to `quaternions`;
/// `point_at_infinity` to `points`), a setting of the passes is out of its
/// range, an explicit schedule is empty or holds a round with a trim or loss
/// scale that is not usable or comes with an inlier bound that is not a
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
    if let Some(mask) = options.guard_spared {
        check_length("guard_spared", mask.len(), "point_indexes", n_obs)?;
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
    let cameras = BaCameras::shared(camera, n_img);
    let phase = adjust_progress.phase("Adjust poses and points");
    let adjusted = match options.schedule {
        Some(schedule) => {
            // The distortion is `k1` on one model and the spline on two
            // others, and the kernel decides each flag by the camera's model.
            let ba = bundle_adjust(
                &cameras,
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
                schedule,
                options.max_iters,
                options.min_track,
                options.min_obs,
                &phase,
            )
            .map_err(PointSubsetAdjustmentError::Adjustment)?;
            progress.check_cancel()?;
            Adjusted {
                camera: first_camera(ba.cameras),
                point_at_infinity: ba.point_at_infinity,
                residual_norms: ba.residual_norms,
                inlier_bound_px: Some(options.inlier_px),
                free_point_decision: ba.free_point_decision,
                passes: None,
            }
        }
        None => adjust_in_passes(
            &cameras,
            quaternions,
            translations,
            points,
            &obs_uv,
            &obs_img,
            &obs_pt,
            &adjusted_rows,
            point_at_infinity,
            options,
            progress,
            &phase,
        )?,
    };
    drop(phase);

    let mut observation_in_adjustment = vec![false; n_obs];
    let mut residual_norms = vec![f64::INFINITY; n_obs];
    for (&k, &norm) in adjusted_rows.iter().zip(&adjusted.residual_norms) {
        observation_in_adjustment[k] = true;
        residual_norms[k] = norm;
    }
    // A row the adjustment left unplaced is no direction, whatever the
    // solve's flag for it says.
    let point_at_infinity: Vec<bool> = adjusted
        .point_at_infinity
        .iter()
        .zip(points.iter())
        .map(|(&at_infinity, row)| at_infinity && row[0].is_finite())
        .collect();
    let mut out = PointSubsetAdjustment {
        camera: adjusted.camera,
        point_at_infinity,
        observation_in_adjustment,
        residual_norms,
        inlier_bound_px: None,
        inlier_count: 0,
        inlier_denominator,
        inlier_fraction: 0.0,
        free_point_decision: adjusted.free_point_decision,
        passes: adjusted.passes,
    };
    count_inliers(&mut out, adjusted.inlier_bound_px);
    Ok(out)
}

/// Count `adjustment`'s inliers under `bound` and write the bound, the count
/// and the fraction: the observations it was given, but those the passes
/// left set aside as mismatches, whose residual norm is strictly below the
/// bound. A set-aside point's observations have a norm of `+∞`. With no bound
/// no observation is an inlier.
pub(super) fn count_inliers(adjustment: &mut PointSubsetAdjustment, bound: Option<f64>) {
    let mut counted = adjustment.observation_in_adjustment.clone();
    if let Some(passes) = &adjustment.passes {
        for &k in &passes.set_aside {
            counted[k] = false;
        }
    }
    let count = bound.map_or(0, |bound| {
        counted
            .iter()
            .zip(&adjustment.residual_norms)
            .filter(|&(&counted, &norm)| counted && norm < bound)
            .count()
    });
    adjustment.inlier_bound_px = bound;
    adjustment.inlier_count = count;
    adjustment.inlier_fraction = count as f64 / adjustment.inlier_denominator.max(1) as f64;
}

/// What one adjustment of the chosen observations returns, over them: the
/// residual norms are parallel to the adjusted rows.
struct Adjusted {
    camera: CameraIntrinsics,
    point_at_infinity: Vec<bool>,
    residual_norms: Vec<f64>,
    inlier_bound_px: Option<f64>,
    free_point_decision: Option<FreePointDecision>,
    passes: Option<PointSubsetPasses>,
}

/// The one camera of a shared-camera solve.
fn first_camera(cameras: Vec<CameraIntrinsics>) -> CameraIntrinsics {
    cameras
        .into_iter()
        .next()
        .expect("a solve returns one camera per input camera")
}

/// The adjustment in passes over the chosen observations `obs_*`, the rows
/// `rows` of the caller's arrays, and what it decided, in those rows.
///
/// A point the observations do not name is excluded from the passes, so no
/// step tests it, and comes back unplaced with every point still set aside.
#[allow(clippy::too_many_arguments)]
fn adjust_in_passes(
    cameras: &BaCameras<'_>,
    quaternions: &mut [UnitQuaternion<f64>],
    translations: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    obs_uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    rows: &[usize],
    point_at_infinity: Option<&[bool]>,
    options: &PointSubsetAdjustmentOptions<'_>,
    progress: &Progress<'_>,
    phase: &Progress<'_>,
) -> Result<Adjusted, PointSubsetAdjustmentError> {
    let (n_img, n_pt, n_given) = (quaternions.len(), points.len(), obs_img.len());
    let release = options.release;
    let mut inclusion = Inclusion::everything(n_given, n_pt, n_img);
    let guard_spared: Option<Vec<bool>> = options
        .guard_spared
        .map(|mask| rows.iter().map(|&k| mask[k]).collect());
    let mut named = vec![false; n_pt];
    for &p in obs_pt {
        named[p as usize] = true;
    }
    for (entry, &named) in inclusion.points.iter_mut().zip(&named) {
        if !named {
            *entry = PointInclusion::Excluded;
        }
    }
    let run = bundle_adjust_in_passes(
        cameras,
        quaternions,
        translations,
        points,
        obs_uv,
        obs_img,
        obs_pt,
        point_at_infinity,
        None,
        options.free_points,
        None,
        DEFAULT_PROTECTED_LOSS_SCALE,
        guard_spared.as_deref(),
        release.focal,
        release.distortion,
        release.distortion,
        release.principal_point,
        false,
        false,
        false,
        false,
        None,
        inclusion,
        &options.passes,
        phase,
    )
    .map_err(|e| match e {
        // The camera's refusals are the kernel's, as under a schedule.
        AdjustmentPassesError::Solve(e) => PointSubsetAdjustmentError::Adjustment(e),
        other => PointSubsetAdjustmentError::Passes(other),
    })?;
    progress.check_cancel()?;

    let (camera, mut is_dir, mut norms, free_point_decision) = match run.solve {
        Some(solve) => (
            first_camera(solve.cameras),
            solve.point_at_infinity,
            solve
                .residual_norms
                .iter()
                .map(|&r| if r.is_nan() { f64::INFINITY } else { r })
                .collect(),
            solve.free_point_decision,
        ),
        // No solve ran: the start had no residual to measure the noise over.
        None => (
            cameras.cameras[0].clone(),
            point_at_infinity.map_or_else(|| vec![false; n_pt], <[bool]>::to_vec),
            vec![f64::INFINITY; n_given],
            None,
        ),
    };
    // A point out of the solve comes back unplaced: one the observations do
    // not name was estimated at poses the passes moved, and one still set
    // aside is not supported by its observations.
    for (p, entry) in run.inclusion.points.iter().enumerate() {
        if *entry != PointInclusion::Included {
            points[p] = [f64::NAN; 3];
            is_dir[p] = false;
        }
    }
    for (norm, &p) in norms.iter_mut().zip(obs_pt) {
        if run.inclusion.points[p as usize] != PointInclusion::Included {
            *norm = f64::INFINITY;
        }
    }
    // The last solve's decision with the whole adjustment's counts: the
    // points the rows returned hold in the other representation from the
    // input's, so that a point that crossed in one pass and back in a later
    // one is in neither, as the rows show it unchanged.
    let free_point_decision = free_point_decision.map(|decision| {
        let was_direction = |p: usize| point_at_infinity.is_some_and(|mask| mask[p]);
        let (mut to_finite, mut to_direction) = (0, 0);
        for (p, (&now_direction, entry)) in is_dir.iter().zip(&run.inclusion.points).enumerate() {
            if *entry == PointInclusion::Included {
                to_finite += usize::from(was_direction(p) && !now_direction);
                to_direction += usize::from(!was_direction(p) && now_direction);
            }
        }
        FreePointDecision {
            to_finite,
            to_direction,
            ..decision
        }
    });
    let resolution = camera_keypoint_resolution_px(&camera).max(f64::from(f32::EPSILON));
    let sigma_px = median_noise(
        &norms,
        obs_img,
        obs_pt,
        &run.inclusion,
        resolution,
        &options.passes.noise,
    )
    .expect("the passes' inclusion describes the observations")
    .sigma_px;
    let inlier_bound_px = sigma_px.map(|s| options.passes.classes.inlier_sigmas * s);

    let to_rows = |list: &[usize]| list.iter().map(|&o| rows[o]).collect::<Vec<usize>>();
    let passes = PointSubsetPasses {
        sigma_px,
        end: run.end,
        consensus_start: run.consensus_start.as_ref().map(|c| ConsensusStart {
            set_aside: to_rows(&c.set_aside),
            ..c.clone()
        }),
        passes: run
            .passes
            .iter()
            .map(|pass| PassReport {
                set_aside: to_rows(&pass.set_aside),
                readmitted: to_rows(&pass.readmitted),
                ..pass.clone()
            })
            .collect(),
        set_aside: (0..n_given)
            .filter(|&o| run.inclusion.observations[o] == ObservationInclusion::Mismatch)
            .map(|o| rows[o])
            .collect(),
        points_set_aside: (0..n_pt)
            .filter(|&p| run.inclusion.points[p] == PointInclusion::Inconsistent)
            .collect(),
        stuck: (0..n_img)
            .filter(|&i| run.inclusion.images[i] == ImageClass::Stuck)
            .collect(),
        unconstrained: (0..n_img)
            .filter(|&i| run.inclusion.images[i] == ImageClass::Unconstrained)
            .collect(),
    };
    Ok(Adjusted {
        camera,
        point_at_infinity: is_dir,
        residual_norms: norms,
        inlier_bound_px,
        free_point_decision,
        passes: Some(passes),
    })
}

#[cfg(test)]
mod tests;
