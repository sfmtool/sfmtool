// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Bundle-adjust a whole reconstruction.
//!
//! `specs/core/reconstruction/bundle-adjust.md` is the design. The function
//! here is pure: an [`SfmrReconstruction`] goes in, a new one and a report come
//! out, and the input is left exactly as it was. It is the reconstruction-level
//! caller of the adjustment in passes,
//! [`crate::geometry::bundle_adjust_in_passes`]: it gathers the poses, the
//! points and the observation pixels the passes take, runs them (and, for each
//! camera whose rolling-shutter scanlines are not known, a plain solve with
//! each setting after them), and writes the answer back into a value of the
//! same shape. An explicit schedule runs the staged kernel
//! [`crate::geometry::bundle_adjust()`] instead, until the callers that name
//! one have moved to the passes.

use nalgebra::{Point3, UnitQuaternion, Vector3};

use super::data::{ImageSet, PerImageAdjustments, SfmrReconstruction};

use super::image_adjustment_statistics::ComponentStatistics;
use super::outermost_keypoint::{outermost_keypoints, KeypointReach};
use crate::analysis::reprojection_noise::{
    camera_keypoint_resolution_px, gated_reprojection_noise, ObservationResidual, OUTLIER_GATE,
};
use crate::camera::distortion::bspline::MIN_BSPLINE_COEFFS;
use crate::camera::{CameraIntrinsics, CameraModel, IntrinsicAdjustment, RollingShutterScanlines};
use crate::geometry::bundle_adjust::{
    bundle_adjust_in_passes, bundle_adjust_solve, median_noise, rho, rounds_run, AdjustmentPasses,
    AdjustmentPassesError, AdjustmentPassesOptions, BaCameras, BaSchedule, BundleAdjustment,
    BundleSolveOptions, ConsensusStart, DistanceReference, FreePointDecision, FreePointPolicy,
    ImageClass, Inclusion, ObservationInclusion, PassReport, PassesEnd, PointConstraint,
    PointConstraints, PointConstraintsError, PointInclusion, RoundReport, SplineTrendOptions,
    DEFAULT_PROTECTED_LOSS_SCALE, INVALID_RESIDUAL,
};
pub use crate::geometry::bundle_adjust::{
    CameraRelease, ImagePrior, ImagePriorOptions, ImagePriorWidths,
};
use crate::numeric::median_in_place;
use crate::progress::Progress;
use crate::progress_info;
use sfmtool_sfmr_format::{NO_REFERENCE_IMAGE, POINT_CONSTRAINT_HELD, POINT_CONSTRAINT_RANGED};

/// LM iteration budget per round of a schedule, the kernel's own default.
const DEFAULT_MAX_ITERS: usize = 60;
/// Trim survivors a point needs to stay in a schedule's round, the kernel's
/// own default.
const DEFAULT_MIN_TRACK: usize = 2;
/// Trim survivors below which a schedule's round exits degenerate, the
/// kernel's own default.
const DEFAULT_MIN_OBS: usize = 12;

/// What the adjustment is allowed to move, and how hard it tries.
///
/// The defaults hold every camera and run the adjustment in passes at the
/// passes' own defaults ([`AdjustmentPassesOptions::default`]), the
/// adjustment the rest of the toolkit is moving to.
#[derive(Debug, Clone)]
pub struct BundleAdjustOptions {
    /// What each camera may release, one entry per camera in the
    /// reconstruction's image set, in camera index order; an entry for a
    /// camera no posed image uses is ignored. An empty list, the default,
    /// holds every camera, and any other length than the camera count is
    /// refused ([`BundleAdjustError::ReleaseCount`]). A release a camera's
    /// model cannot take is refused naming the camera. Which model takes which
    /// release, and why, is in `specs/core/reconstruction/bundle-adjust.md`
    /// § "Why it is shaped this way".
    pub releases: Vec<CameraRelease>,
    /// `None`, the default: the adjustment in passes, under [`Self::passes`].
    /// `Some`: the staged kernel under this trim schedule, `(trim_px,
    /// loss_scale)` per round, as every adjustment ran before the passes; it
    /// stays while the binding `EditedReconstruction.bundle_adjust` takes a
    /// schedule, and goes with the schedule's types. Each round's `trim_px` is a positive
    /// number of pixels or `f64::INFINITY`, which trims nothing on the
    /// residual, and its `loss_scale` a positive finite number of pixels;
    /// [`check_schedule`] says which round breaks that.
    pub schedule: Option<Vec<BaSchedule>>,
    /// The settings of the passes, read where [`Self::schedule`] is `None`:
    /// each solve's loss scale, guard, iteration budget and degenerate exit,
    /// the decision steps' settings, and when the passes stop. Their defaults
    /// are measured.
    pub passes: AdjustmentPassesOptions,
    /// LM iteration budget per round of [`Self::schedule`]; the passes take
    /// theirs from [`AdjustmentPassesOptions::max_iters`].
    pub max_iters: usize,
    /// Trim survivors a point needs to stay in a round of [`Self::schedule`].
    /// A point that falls below it is dropped from the result. The passes'
    /// track test has its own, [`AdjustmentPassesOptions::tracks`].
    pub min_track: usize,
    /// Trim survivors below which a round of [`Self::schedule`] exits
    /// degenerate, which this call refuses; the passes take theirs from
    /// [`AdjustmentPassesOptions::min_obs`].
    pub min_obs: usize,
    /// Whether free points cross between a position and a direction. The
    /// default, [`FreePointPolicy::CROSS`], solves every free point in inverse
    /// depth and stores it as the storage decision at the end of the solve
    /// says; [`FreePointPolicy::NO_CROSS`] keeps each point in the representation
    /// it has in the value. Ranged and held points keep theirs either way.
    pub free_points: FreePointPolicy,
    /// The widths of the prior on a per-image release: derived for each
    /// camera from the solve by default, or fixed.
    pub image_prior: ImagePriorOptions,
    /// The scanlines each camera that releases its images' rolling-shutter
    /// rates is solved on, one entry per camera in camera index order, or
    /// empty for every camera's default; any other length is refused
    /// ([`BundleAdjustError::ScanlinesCount`]). An entry of `None` is the
    /// camera's stored `rolling_shutter_scanlines`, or
    /// [`RollingShutterScanlinesChoice::Unknown`] where it has none: an absent
    /// setting means the scanlines are not known, and none is assumed. The
    /// entry of a camera that does not release its rates is ignored, and its
    /// images' held rates are read on its stored setting.
    pub rolling_shutter_scanlines: Vec<Option<RollingShutterScanlinesChoice>>,
    /// How the trailing solve of a race under
    /// [`RollingShutterScanlinesChoice::Unknown`] is stopped early: on by
    /// default, the two solves run on two threads in lockstep and the one that
    /// cannot plausibly catch up is stopped; off, both run to the end, one
    /// after the other.
    pub scanlines_early_stop: ScanlinesEarlyStopOptions,
    /// The kernel's trend regularization of every released spline
    /// ([`BaCameras::bspline_trend`]): [`SplineTrendOptions::default`] by
    /// default, or `None` for the second-difference penalty alone.
    pub bspline_trend: Option<SplineTrendOptions>,
}

/// How the scanlines of a camera that releases its images' rolling-shutter
/// rates are chosen: [`Self::Rows`] or [`Self::Columns`] runs one solve on that
/// setting, and [`Self::Unknown`] runs one with each and keeps the one with the
/// lower cost, stopping the trailing one early where
/// [`BundleAdjustOptions::scanlines_early_stop`] says. The adjustment writes
/// the setting the rates were solved on into the camera, so `Unknown` is a
/// value of this option only, never stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RollingShutterScanlinesChoice {
    /// One row at a time.
    Rows,
    /// One column at a time.
    Columns,
    /// Not known: solve with each, keep the lower cost.
    Unknown,
}

impl RollingShutterScanlinesChoice {
    /// The choice's name on every surface: `"ROWS"`, `"COLUMNS"` or
    /// `"UNKNOWN"`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Rows => "ROWS",
            Self::Columns => "COLUMNS",
            Self::Unknown => "UNKNOWN",
        }
    }

    /// The choice a name states, or a message saying that it states none.
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "ROWS" => Ok(Self::Rows),
            "COLUMNS" => Ok(Self::Columns),
            "UNKNOWN" => Ok(Self::Unknown),
            other => Err(format!(
                "rolling_shutter_scanlines is {other:?}, not \"ROWS\", \"COLUMNS\" or \"UNKNOWN\""
            )),
        }
    }

    /// The stored setting this choice is, `None` for [`Self::Unknown`].
    pub fn setting(self) -> Option<RollingShutterScanlines> {
        match self {
            Self::Rows => Some(RollingShutterScanlines::Rows),
            Self::Columns => Some(RollingShutterScanlines::Columns),
            Self::Unknown => None,
        }
    }
}

impl From<RollingShutterScanlines> for RollingShutterScanlinesChoice {
    fn from(setting: RollingShutterScanlines) -> Self {
        match setting {
            RollingShutterScanlines::Rows => Self::Rows,
            RollingShutterScanlines::Columns => Self::Columns,
        }
    }
}

impl Default for BundleAdjustOptions {
    fn default() -> Self {
        Self {
            releases: Vec::new(),
            rolling_shutter_scanlines: Vec::new(),
            schedule: None,
            passes: AdjustmentPassesOptions::default(),
            max_iters: DEFAULT_MAX_ITERS,
            min_track: DEFAULT_MIN_TRACK,
            min_obs: DEFAULT_MIN_OBS,
            free_points: FreePointPolicy::default(),
            image_prior: ImagePriorOptions::default(),
            scanlines_early_stop: ScanlinesEarlyStopOptions::default(),
            bspline_trend: Some(SplineTrendOptions::default()),
        }
    }
}

impl BundleAdjustOptions {
    /// The defaults with `release` for each of `camera_count` cameras: the
    /// uniform case, where every camera of an image set is released alike. Pass the
    /// camera count, `recon.image_set.cameras.len()`.
    pub fn uniform(camera_count: usize, release: CameraRelease) -> Self {
        Self {
            releases: vec![release; camera_count],
            ..Self::default()
        }
    }
}

/// Whether `schedule` is one [`bundle_adjust`] runs: at least one round, each
/// with a trim that is a positive number of pixels or `f64::INFINITY` and a
/// loss scale that is a positive finite number of pixels.
///
/// The adjustment asks it first, and a caller that takes a schedule as input
/// asks it before starting one, so both refuse the same schedules in the
/// same words. A NaN in either field is
/// refused: it compares false against everything, so a NaN trim would trim
/// every observation and a NaN loss scale would make every cost NaN.
pub fn check_schedule(schedule: &[BaSchedule]) -> Result<(), BundleAdjustError> {
    if schedule.is_empty() {
        return Err(BundleAdjustError::EmptySchedule);
    }
    for (i, stage) in schedule.iter().enumerate() {
        if stage.trim_px.is_nan() || stage.trim_px <= 0.0 {
            return Err(BundleAdjustError::ScheduleTrim {
                round: i + 1,
                trim_px: stage.trim_px,
            });
        }
        if !stage.loss_scale.is_finite() || stage.loss_scale <= 0.0 {
            return Err(BundleAdjustError::ScheduleLossScale {
                round: i + 1,
                loss_scale: stage.loss_scale,
            });
        }
    }
    Ok(())
}

/// Why an adjustment produced nothing. Every variant names what did not hold,
/// because the caller is a menu entry that has to say so in one sentence.
#[derive(Debug, Clone, PartialEq)]
pub enum BundleAdjustError {
    /// The observations carry no pixel: a `sift_files` value without the
    /// inline keypoint column, one read from a version 16 file whose `.sift` files cannot be read.
    NoKeypoints,
    /// The release list's length is neither zero nor the camera count.
    ReleaseCount {
        /// The entries given.
        releases: usize,
        /// The cameras the image set holds.
        cameras: usize,
    },
    /// A camera in the solve was asked to release its focal, and its model is
    /// one the kernel's focal column is not exact for.
    FocalNotReleasable {
        /// The camera's index among the reconstruction's cameras.
        camera: usize,
        /// Its model's name.
        camera_model: &'static str,
    },
    /// A camera in the solve was asked to release each image's focal scale,
    /// and its model is one the kernel's focal column is not exact for.
    ImageFocalNotReleasable {
        /// The camera's index among the reconstruction's cameras.
        camera: usize,
        /// Its model's name.
        camera_model: &'static str,
    },
    /// A camera in the solve was asked to release each image's radial
    /// correction, and it is not an `SFMTOOL_PINHOLE` whose spline domain end
    /// is positive and finite.
    ImageRadialBsplineNotReleasable {
        /// The camera's index among the reconstruction's cameras.
        camera: usize,
        /// Its model's name.
        camera_model: &'static str,
    },
    /// A camera in the solve was asked to release each image's
    /// rolling-shutter rates, and it is not an `SFMTOOL_PINHOLE`.
    ImageRollingShutterNotReleasable {
        /// The camera's index among the reconstruction's cameras.
        camera: usize,
        /// Its model's name.
        camera_model: &'static str,
    },
    /// The scanlines list's length is neither zero nor the camera count.
    ScanlinesCount {
        /// The entries given.
        choices: usize,
        /// The cameras the image set holds.
        cameras: usize,
    },
    /// A camera in the solve was asked to release its distortion without its
    /// focal.
    DistortionWithoutFocal {
        /// The camera's index among the reconstruction's cameras.
        camera: usize,
    },
    /// A camera in the solve was asked to release its distortion, and its
    /// model has none the adjustment can release.
    DistortionNotReleasable {
        /// The camera's index among the reconstruction's cameras.
        camera: usize,
        /// Its model's name.
        camera_model: &'static str,
    },
    /// No image of the reconstruction carries a usable pose.
    NoPosedImages,
    /// No observation of a live point falls in a posed image.
    NoObservations,
    /// The schedule has no rounds, so there is nothing to run.
    EmptySchedule,
    /// A setting of [`BundleAdjustOptions::passes`] is out of its range.
    Passes(AdjustmentPassesError),
    /// [`BundleAdjustOptions::bspline_trend`]'s support weight is not
    /// positive and finite.
    SplineTrendWeight {
        /// The weight given.
        support_weight: f64,
    },
    /// A round's trim is not a positive number of pixels or `f64::INFINITY`.
    ScheduleTrim {
        /// The round, counted from 1.
        round: usize,
        /// Its trim.
        trim_px: f64,
    },
    /// A round's loss scale is not a positive finite number of pixels.
    ScheduleLossScale {
        /// The round, counted from 1.
        round: usize,
        /// Its loss scale.
        loss_scale: f64,
    },
    /// The value's constraint columns state something the adjustment cannot
    /// honour.
    Constraints(PointConstraintsError),
    /// The caller asked the adjustment to stop, and it did, so there is no
    /// solved state to write back.
    Cancelled,
    /// A solve exited degenerate: fewer than `min_obs` observations were left
    /// to solve over, after a round's trim or the passes' decisions, or the
    /// passes found no residual to measure the noise over, and nothing was
    /// solved.
    Degenerate {
        /// How many observations went in.
        observations: usize,
        /// The floor they had to keep: [`BundleAdjustOptions::min_obs`] under
        /// a schedule, [`AdjustmentPassesOptions::min_obs`] under the passes.
        min_obs: usize,
    },
}

impl std::fmt::Display for BundleAdjustError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BundleAdjustError::NoKeypoints => write!(
                f,
                "the adjustment needs a pixel per observation, and this reconstruction's \
                 observations are .sift feature indexes with no inline keypoints"
            ),
            BundleAdjustError::ReleaseCount { releases, cameras } => write!(
                f,
                "the release list has {releases} entries and the reconstruction has \
                 {cameras} camera(s); give one entry per camera, or none to hold them all"
            ),
            BundleAdjustError::FocalNotReleasable {
                camera,
                camera_model,
            } => write!(
                f,
                "the focal cannot be released on camera {camera}, a {camera_model}; the \
                 adjustment's focal column is exact for SIMPLE_PINHOLE, \
                 EQUIDISTANT_FISHEYE, SIMPLE_RADIAL_FISHEYE, SFMTOOL_FISHEYE and \
                 SFMTOOL_PINHOLE"
            ),
            BundleAdjustError::ImageFocalNotReleasable {
                camera,
                camera_model,
            } => write!(
                f,
                "the focal cannot be released per image on camera {camera}, a {camera_model}; \
                 the adjustment's focal-scale column is exact for SIMPLE_PINHOLE, \
                 EQUIDISTANT_FISHEYE, SIMPLE_RADIAL_FISHEYE, SFMTOOL_FISHEYE and \
                 SFMTOOL_PINHOLE"
            ),
            BundleAdjustError::ImageRadialBsplineNotReleasable {
                camera,
                camera_model,
            } => write!(
                f,
                "the radial correction cannot be released per image on camera {camera}, a \
                 {camera_model}; it is released on an SFMTOOL_PINHOLE with a positive, finite \
                 bspline_rho_max and a spline that is empty or has at least two coefficients"
            ),
            BundleAdjustError::ImageRollingShutterNotReleasable {
                camera,
                camera_model,
            } => write!(
                f,
                "the rolling shutter cannot be released per image on camera {camera}, a \
                 {camera_model}; it is released on SFMTOOL_PINHOLE alone"
            ),
            BundleAdjustError::ScanlinesCount { choices, cameras } => write!(
                f,
                "the rolling-shutter scanlines list has {choices} entries and the \
                 reconstruction has {cameras} camera(s); give one entry per camera, or none \
                 for every camera's stored setting"
            ),
            BundleAdjustError::DistortionWithoutFocal { camera } => write!(
                f,
                "the lens distortion of camera {camera} is released only together with its \
                 focal length, shared or per image, because neither k1 nor the spline can \
                 change the scale at the centre of the image"
            ),
            BundleAdjustError::DistortionNotReleasable {
                camera,
                camera_model,
            } => write!(
                f,
                "camera {camera}, a {camera_model}, has no lens distortion the adjustment can \
                 release; it releases k1 on SIMPLE_RADIAL_FISHEYE and the spline on \
                 SFMTOOL_FISHEYE and SFMTOOL_PINHOLE"
            ),
            BundleAdjustError::NoPosedImages => {
                write!(f, "no image of this reconstruction carries a pose")
            }
            BundleAdjustError::NoObservations => write!(
                f,
                "no observation of this reconstruction falls in a posed image"
            ),
            BundleAdjustError::EmptySchedule => {
                write!(f, "the schedule has no rounds to run")
            }
            BundleAdjustError::Passes(e) => write!(f, "the passes' settings: {e}"),
            BundleAdjustError::SplineTrendWeight { support_weight } => write!(
                f,
                "the spline trend's support weight {support_weight} is not positive and finite"
            ),
            BundleAdjustError::ScheduleTrim { round, trim_px } => write!(
                f,
                "round {round} of the schedule has trim {trim_px}; a trim is a positive \
                 number of pixels, or inf for an unbounded trim"
            ),
            BundleAdjustError::ScheduleLossScale { round, loss_scale } => write!(
                f,
                "round {round} of the schedule has loss scale {loss_scale}; a loss scale is \
                 a positive finite number of pixels"
            ),
            BundleAdjustError::Cancelled => write!(
                f,
                "the adjustment was asked to stop before it had an answer, so nothing \
                 was written back"
            ),
            BundleAdjustError::Constraints(e) => write!(f, "{e}"),
            BundleAdjustError::Degenerate {
                observations,
                min_obs,
            } => write!(
                f,
                "the adjustment exited degenerate: of {observations} observations fewer \
                 than {min_obs} were left to solve over, so nothing was solved"
            ),
        }
    }
}

impl std::error::Error for BundleAdjustError {}

impl From<PointConstraintsError> for BundleAdjustError {
    fn from(e: PointConstraintsError) -> Self {
        BundleAdjustError::Constraints(e)
    }
}

/// What one adjustment did.
#[derive(Debug, Clone, PartialEq)]
pub struct BundleAdjustReport {
    /// Posed images the solve moved.
    pub images: usize,
    /// Points that went into the solve.
    pub points: usize,
    /// Observations that went into the solve.
    pub observations: usize,
    /// Points the solve left unsupported, which the result does not hold.
    pub points_deleted: usize,
    /// Median unweighted reprojection residual before the solve, in pixels,
    /// over the finite residuals of the observations of the points that
    /// survived: where points were deleted, fewer observations than went into
    /// the solve.
    pub median_residual_before: f64,
    /// The same median after it, over the same observations, which are the
    /// population the value that comes back describes.
    pub median_residual_after: f64,
    /// One entry per camera in the solve, in camera index order.
    pub cameras: Vec<CameraAdjustment>,
    /// The storage decision of the free points: the noise level the last
    /// solve decided them at, whether its final round converged and
    /// `unscored`, from that solve. Under the passes, `to_finite` and
    /// `to_direction` count the points the returned value holds in the other
    /// representation from the input's, over the whole adjustment (every
    /// pass's solve, the passes' re-triangulation and a race), so that a
    /// point that crossed in one pass and back in a later one counts in
    /// neither. Under an explicit [`BundleAdjustOptions::schedule`] they are
    /// the kernel's last solve's, as it reported them. `None` under
    /// [`FreePointPolicy::NO_CROSS`].
    pub free_point_decision: Option<FreePointDecision>,
    /// Each round of the solve whose result is written back
    /// ([`BundleAdjustment::rounds`]): the observations it kept, the noise
    /// level it weighed its per-image prior at, its cost at its start and at
    /// its end, and how it ended. That solve is the last scanlines race's
    /// winner where a race ran, and otherwise the last pass's under the
    /// passes, whose first round's `start_cost` and last round's `cost` are
    /// then the last [`PassReport::start_cost`] and [`PassReport::cost`], or
    /// the one solve of an explicit [`BundleAdjustOptions::schedule`]. Each
    /// round's costs are over its own kept observations at its own loss
    /// scale, so the first round's `start_cost` and the last round's `cost`
    /// compare as one cost only where the solve ran one round.
    pub rounds: Vec<RoundReport>,
    /// What the passes did and decided; `None` under an explicit
    /// [`BundleAdjustOptions::schedule`].
    pub passes: Option<BundleAdjustPasses>,
}

/// What the adjustment in passes did and decided, in the reconstruction's own
/// indexes: an image is its index in the image set, a point its index in the
/// input's point set, and an observation its row in the input's tracks. A
/// caller follows a point through the deletions by `RowMap::by_scan` over the
/// input and the output.
#[derive(Debug, Clone, PartialEq)]
pub struct BundleAdjustPasses {
    /// The capture's noise level at the state written back, px: the median
    /// estimate ([`median_noise`]) over the observations [`Self::inclusion`]
    /// gives, at their residuals there. `None` where nothing was measured.
    pub sigma_px: Option<f64>,
    /// How the passes ended: [`PassesEnd::Settled`] or
    /// [`PassesEnd::PassLimit`]; a cancelled or degenerate run is refused.
    pub end: PassesEnd,
    /// What the consensus start did before the first pass, its observations
    /// in track rows; `None` where it did not run.
    pub consensus_start: Option<ConsensusStart>,
    /// One report per pass, its images, observations and points in the
    /// reconstruction's indexes.
    pub passes: Vec<PassReport>,
    /// The decisions as the passes left them, over the solve's own arrays:
    /// `observations` and `images` are parallel to [`Self::observations`]
    /// and [`Self::images`], and `points` to the input's points, `Excluded`
    /// for a point no posed image observes.
    pub inclusion: Inclusion,
    /// The posed images, in the order of `inclusion.images`.
    pub images: Vec<usize>,
    /// The track rows of the observations in posed images, in the order of
    /// `inclusion.observations`.
    pub observations: Vec<usize>,
    /// The track rows of the observations still set aside as mismatches.
    /// They stay in their tracks.
    pub set_aside: Vec<usize>,
    /// The points still set aside when the passes ended, which the output
    /// does not hold: each is among [`BundleAdjustReport::points_deleted`].
    /// A held or ranged point is never among them.
    pub points_set_aside: Vec<usize>,
    /// The images classed stuck when the passes ended.
    pub stuck: Vec<usize>,
    /// The images classed unconstrained when the passes ended.
    pub unconstrained: Vec<usize>,
}

/// What one adjustment did to one camera.
#[derive(Debug, Clone, PartialEq)]
pub struct CameraAdjustment {
    /// The camera's index among the reconstruction's cameras.
    pub camera: usize,
    /// Posed images taken through it that were in the solve.
    pub images: usize,
    /// Its focal before the solve, the model's first where it carries two.
    pub focal_before: f64,
    /// Its focal after the solve, which is the one before it unless the focal
    /// was released, shared or per image.
    pub focal_after: f64,
    /// Whether its focal was released: shared, or per image, which moves the
    /// shared focal to the images' mean.
    pub focal_released: bool,
    /// Whether its lens distortion was released: `k1` on a
    /// `SIMPLE_RADIAL_FISHEYE`, the spline on a spline model.
    pub distortion_released: bool,
    /// Whether its principal point was released: shared, or per image, which
    /// moves the shared principal point to the images' mean.
    pub principal_point_released: bool,
    /// Whether each image's focal scale was released.
    pub image_focal_released: bool,
    /// Whether each image's principal-point offset was released.
    pub image_principal_point_released: bool,
    /// Whether each image's radial correction was released.
    pub image_radial_bspline_released: bool,
    /// Whether each image's rolling-shutter rates were released.
    pub image_rolling_shutter_released: bool,
    /// The scanlines the rates were solved on, which the camera now stores;
    /// `None` when they were not released.
    pub rolling_shutter_scanlines: Option<RollingShutterScanlines>,
    /// The comparison that chose [`Self::rolling_shutter_scanlines`] under
    /// [`RollingShutterScanlinesChoice::Unknown`]; `None` for a camera whose
    /// scanlines were given or stored.
    pub scanlines_race: Option<ScanlinesRace>,
    /// Its principal point before the solve, `[cx, cy]` in pixels.
    pub principal_point_before: [f64; 2],
    /// Its principal point after the solve, which is the one before it unless
    /// the principal point was released. The report states the shift rather
    /// than how well the data determine it: a principal point that moved far is
    /// one a person should look at.
    pub principal_point_after: [f64; 2],
    /// The outermost of the observations of its images, measured under the
    /// camera the solve returned. Only the observations: the adjustment reads
    /// nothing off disk, so the features detected in the images' `.sift` files
    /// are [`outermost_keypoints`]'s to report.
    pub outermost_observed: Option<KeypointReach>,
    /// What the per-image release did to the camera's images; `None` when the
    /// camera released no per-image parameter.
    pub image_adjustments: Option<ImageAdjustmentSpread>,
}

/// The two solves that chose one camera's scanlines under
/// [`RollingShutterScanlinesChoice::Unknown`], one with each setting, and the
/// costs the race was decided on. The lower cost won; a tie goes to rows.
///
/// The costs are the robust cost the kernel's damping ladder compares (the
/// data, the per-image prior with its mean holds, and the spline penalty), in
/// units of a noise level squared. Where both solves ran to the end
/// ([`Self::stop`] `None`), they are their final costs: each solve's final
/// round trims from its own state, so the data are summed over the
/// observations both final rounds kept, each at its own final state, and both
/// costs are divided by one noise level `σ_n` measured over the two solves'
/// residuals there. Where the early stop fired, they are the two solves' costs
/// at the pair of iterations it fired at, as their damping ladders compared
/// them: over the observations their rounds kept, the same count for both, in
/// units of the mean of their two round-start noise levels squared, so that
/// their difference is the gap [`ScanlinesStop::gap`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScanlinesRace {
    /// The cost of the solve with rows.
    pub rows_cost: f64,
    /// The cost of the solve with columns.
    pub columns_cost: f64,
    /// The observations the two costs were summed over.
    pub observations: usize,
    /// The noise level the costs are in units of, px: the pooled `σ_n`, or at
    /// a stop the root of the mean of the two round-start noise levels squared.
    pub sigma_px: f64,
    /// Whether the trailing solve was stopped before the end of its schedule:
    /// [`Self::stop`] is `Some`.
    pub stopped_early: bool,
    /// Where the trailing solve was stopped, and the winner's cost at the end;
    /// `None` when both solves ran their whole schedule.
    pub stop: Option<ScanlinesStop>,
}

/// Where the early stop of a scanlines race stopped the trailing solve
/// ([`ScanlinesEarlyStopOptions`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScanlinesStop {
    /// The setting of the solve that was stopped, the one not chosen.
    pub stopped: RollingShutterScanlines,
    /// The round it was stopped in, counted from 1, as the kernel runs the
    /// solve: a round of the schedule, or under the passes 1 or, the second
    /// run of a derived prior, 2 (a one-round schedule with a derived prior
    /// runs as two).
    pub round: usize,
    /// The iterations each solve had run in that round at the pair the rule
    /// fired at, counted from 1; a solve that had finished the round sooner
    /// had run fewer.
    pub iteration: usize,
    /// The gap `D` there, the trailing cost less the leading one, in units of
    /// [`ScanlinesRace::sigma_px`] squared.
    pub gap: f64,
    /// The winner's cost at the end of its schedule, measured as the race
    /// measures one solve's cost when the other has none: over the
    /// observations its final round kept, each at its final state, in units
    /// of the `σ_n²` of its own residuals there. It compares with neither cost
    /// of the race, which are at the stop.
    pub winner_cost: f64,
}

/// How a camera's images' intrinsic adjustments ended after a per-image
/// release, and the prior they were solved under.
///
/// The statistics are over the camera's posed images. After the re-centring
/// the mean is zero to rounding, so the standard deviations say how far the
/// camera's lens moved between photographs as the solve found it.
///
/// The focal's statistics are of the log focal scale `t = ln(1 + s)`, the
/// parameter the solve held and re-centred, in the prior's units: for small
/// values `t` reads as a fraction of the focal, as `s` does.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageAdjustmentSpread {
    /// The camera's posed images.
    pub images: usize,
    /// The mean of their log focal scales `ln(1 + s)`, read as a fraction.
    pub focal_mean: f64,
    /// The standard deviation of their log focal scales `ln(1 + s)`, read as
    /// a fraction.
    pub focal_std: f64,
    /// The mean of their principal-point offsets, `[x, y]` in pixels.
    pub principal_point_mean: [f64; 2],
    /// The standard deviation of their principal-point offsets, `[x, y]` in
    /// pixels.
    pub principal_point_std: [f64; 2],
    /// The mean of their radial corrections `[e_0, e_1]`, in units of `ρ`;
    /// zero to rounding once the mean has moved into the camera's spline.
    pub radial_bspline_mean: [f64; 2],
    /// The standard deviation of their radial corrections, per coefficient.
    pub radial_bspline_std: [f64; 2],
    /// The mean of their rolling-shutter rates `[ωx, ωy, ωz]`, in radians per
    /// short side of readout: held at its start through the solve.
    pub rolling_shutter_mean: [f64; 3],
    /// The standard deviation of their rolling-shutter rates, per component.
    pub rolling_shutter_std: [f64; 3],
    /// The widths the final round ran under: the focal scale's as a fraction,
    /// the principal point's in the short-side unit, the radial correction's
    /// in units of `ρ` and the rates' in radians per short side. `NaN` for a
    /// parameter not released per image.
    pub prior: ImagePriorWidths,
    /// Whether the widths were derived from the solve, rather than fixed.
    pub prior_derived: bool,
    /// The last derivation's spread before it was clamped, in the widths'
    /// units: a width at the floor or the loose width with a spread beyond it
    /// says the clamp decided it. `NaN` where nothing was derived.
    pub spread: ImagePriorWidths,
    /// The images whose adjustment ended more than two prior widths from the
    /// camera's mean, the ones a person should look at.
    pub near_prior: Vec<NearPrior>,
}

/// One image whose adjustment ended more than two prior widths from its
/// camera's mean.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearPrior {
    /// The image's index in the reconstruction.
    pub image: usize,
    /// Which of its adjustments.
    pub parameter: ImageAdjustmentParameter,
    /// How far from the mean, in prior widths: `|t − t̄|/σ` for the focal
    /// scale, with `t = ln(1 + s)`, `‖a − ā‖/σ` for the principal-point
    /// offset, `‖e − ē‖/σ` for the radial correction and `‖ω − ω̄‖/σ` for the
    /// rolling-shutter rates.
    pub widths: f64,
}

/// One of the parameters an intrinsic adjustment holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageAdjustmentParameter {
    /// The focal scale.
    Focal,
    /// The principal-point offset.
    PrincipalPoint,
    /// The radial correction.
    RadialBspline,
    /// The rolling-shutter rates.
    RollingShutter,
}

impl ImageAdjustmentParameter {
    /// Every parameter, in the order a camera's `per_image_adjustments` lists
    /// them.
    pub const ALL: [ImageAdjustmentParameter; 4] = [
        ImageAdjustmentParameter::Focal,
        ImageAdjustmentParameter::PrincipalPoint,
        ImageAdjustmentParameter::RadialBspline,
        ImageAdjustmentParameter::RollingShutter,
    ];

    /// The parameter [`Self::name`] calls `name`, or `None` for any other
    /// word.
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|p| p.name() == name)
    }

    /// The parameter's name on every surface: `"focal"`,
    /// `"principal_point"`, `"radial_bspline"` or `"rolling_shutter"`, the
    /// words a camera's `per_image_adjustments` list.
    pub fn name(self) -> &'static str {
        match self {
            ImageAdjustmentParameter::Focal => "focal",
            ImageAdjustmentParameter::PrincipalPoint => "principal_point",
            ImageAdjustmentParameter::RadialBspline => "radial_bspline",
            ImageAdjustmentParameter::RollingShutter => "rolling_shutter",
        }
    }
}

/// Bundle-adjust `recon`, returning the adjusted value and a report.
///
/// Every posed image's pose, every live point's position and, as
/// [`BundleAdjustOptions::releases`] states camera by camera, each camera's
/// focal, its `k1` or radial spline, its principal point and each of its posed
/// images' intrinsic adjustment are refined together
/// against the observations that carry a pixel, by the adjustment in passes,
/// [`crate::geometry::bundle_adjust_in_passes`], which decides between its
/// solves which observations and points take part and which images are stuck
/// ([`BundleAdjustReport::passes`]); an explicit
/// [`BundleAdjustOptions::schedule`] runs the staged robust solve in
/// [`crate::geometry::bundle_adjust()`] instead. A camera that releases its
/// images' rolling-shutter rates solves them on the scanlines
/// [`BundleAdjustOptions::rolling_shutter_scanlines`] chooses; where they are
/// [`RollingShutterScanlinesChoice::Unknown`], the passes run with its rates
/// held at zero, and then one plain solve over the passes' final inclusion
/// runs with rows and one with columns, side by side, stopping the one that
/// cannot plausibly catch up ([`BundleAdjustOptions::scanlines_early_stop`]),
/// and the lower cost is kept, one camera at a time in camera index order,
/// each race starting from the previous winner's state; the setting kept is
/// written into the camera ([`CameraAdjustment::scanlines_race`]). Under a
/// schedule each solve of a race is the kernel over the schedule. The posed images may be taken through
/// any number of the image set's cameras; each keeps its own lens in the solve, and a
/// camera no posed image uses is not in it and comes back as it went in. A free
/// point goes in as the position or the direction it is and, under the default
/// [`BundleAdjustOptions::free_points`], comes back as whichever the
/// point-or-bearing test reads at the end of the solve, so a point can cross
/// between a bearing and a position here; [`FreePointPolicy::NO_CROSS`] honours
/// the value's representation for the whole solve instead.
/// [`BundleAdjustReport::free_point_decision`] says what the decision did. A
/// point's constraint -- free, ranged or held -- is the one its
/// [`PointConstraintColumns`](super::data::PointConstraintColumns) state, so a
/// held point comes back exactly as it went in.
///
/// A point the solve leaves unsupported -- its position non-finite, or every one
/// of its observations invalid at the final state -- is **deleted** from the
/// result, because a point no observation can still be reconciled with is a
/// claim about the scene with nothing behind it. So is a point the passes
/// still set aside when they end ([`BundleAdjustPasses::points_set_aside`]),
/// which is never a held or ranged point: the track test does not set one
/// aside, though its observations may be set aside one by one,
/// and, under a schedule, a track the trim wears below
/// [`BundleAdjustOptions::min_track`]. An observation the passes set aside
/// stays in its track.
///
/// The patch frame of a point that moved is **rescaled** by the ratio of its
/// placement distances, so the patch keeps the angular size it had; the bitmap,
/// the normal, the colour and the constraint are the point's own and are kept.
/// The stored per-point error becomes the RMS of that point's own residuals at
/// the state that came back, because the column would otherwise describe a
/// geometry the value no longer holds.
///
/// `progress` is where this call names its four stages (gathering the kernel's
/// arrays, the residuals it starts from, the solve, writing the answer back),
/// says how big the problem is, and passes on the passes, rounds and
/// iterations reported underneath, with a line saying how the passes ended; a race runs its two solves in two phases,
/// `solve with rows` and `solve with columns`, the second's events passed on
/// after the first closes, and says the two costs and where the trailing solve
/// was stopped. It is also how the call is asked to stop: a
/// cancelled adjustment returns [`BundleAdjustError::Cancelled`] and writes
/// nothing, because a half-converged state is not an answer anybody asked for.
/// Pass `&Progress::none()` to report nothing and never stop, which is one
/// branch per report and no behaviour change at all.
///
/// # Example
///
/// ```no_run
/// use sfmtool_core::progress::Progress;
/// use sfmtool_core::reconstruction::bundle_adjust::{bundle_adjust, BundleAdjustOptions};
/// # fn run(recon: &sfmtool_core::SfmrReconstruction)
/// # -> Result<(), Box<dyn std::error::Error>> {
/// let (next, report) =
///     bundle_adjust(recon, &BundleAdjustOptions::default(), &Progress::none())?;
/// println!(
///     "{} px -> {} px over {} observations",
///     report.median_residual_before, report.median_residual_after, report.observations
/// );
/// # Ok(())
/// # }
/// ```
pub fn bundle_adjust(
    recon: &SfmrReconstruction,
    options: &BundleAdjustOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, BundleAdjustReport), BundleAdjustError> {
    match &options.schedule {
        Some(schedule) => check_schedule(schedule)?,
        None => options.passes.check().map_err(BundleAdjustError::Passes)?,
    }
    if let Some(trend) = options.bspline_trend {
        if !(trend.support_weight.is_finite() && trend.support_weight > 0.0) {
            return Err(BundleAdjustError::SplineTrendWeight {
                support_weight: trend.support_weight,
            });
        }
    }
    // Every observation states a pixel, or there is nothing to reproject
    // against. The inline column answers for `sift_files` too.
    let keypoints = recon
        .point_set
        .keypoints_xy()
        .ok_or(BundleAdjustError::NoKeypoints)?;

    let image_set = &recon.image_set;
    // The solve's image list, and the map from the image set's indexes onto it. An
    // unposed image is not a camera the residuals can be written against, so it
    // sits the solve out and its observations do not enter.
    let mut old_to_new: Vec<Option<u32>> = vec![None; image_set.images.len()];
    let mut posed: Vec<usize> = Vec::with_capacity(image_set.images.len());
    for (i, image) in image_set.images.iter().enumerate() {
        if image.is_posed() {
            old_to_new[i] = Some(posed.len() as u32);
            posed.push(i);
        }
    }
    if posed.is_empty() {
        return Err(BundleAdjustError::NoPosedImages);
    }

    // The cameras of the solve: the image set's shared cameras the posed images
    // use, in camera index order, and each posed image's index into that list.
    // A camera only unposed images use sits the solve out with them. Each posed
    // image's intrinsic adjustment goes in beside them, held, so the solve reads
    // every image through its own intrinsics while it releases the shared lens.
    let mut used: Vec<u32> = posed
        .iter()
        .map(|&i| image_set.images[i].camera_index)
        .collect();
    used.sort_unstable();
    used.dedup();
    let source_cameras: Vec<CameraIntrinsics> = used
        .iter()
        .map(|&c| image_set.cameras[c as usize].clone())
        .collect();
    let image_camera: Vec<u32> = posed
        .iter()
        .map(|&i| {
            used.binary_search(&image_set.images[i].camera_index)
                .expect("every posed image's camera is in the list") as u32
        })
        .collect();
    // Each camera of the solve's release, from the caller's list in camera
    // order. The release refuses rather than degrades: the kernel would hold a
    // parameter its model cannot release and move the rest, and a report
    // saying it was released would then be false of that camera.
    let camera_count = image_set.cameras.len();
    if !options.releases.is_empty() && options.releases.len() != camera_count {
        return Err(BundleAdjustError::ReleaseCount {
            releases: options.releases.len(),
            cameras: camera_count,
        });
    }
    if !options.rolling_shutter_scanlines.is_empty()
        && options.rolling_shutter_scanlines.len() != camera_count
    {
        return Err(BundleAdjustError::ScanlinesCount {
            choices: options.rolling_shutter_scanlines.len(),
            cameras: camera_count,
        });
    }
    let releases: Vec<CameraRelease> = used
        .iter()
        .map(|&c| {
            options
                .releases
                .get(c as usize)
                .copied()
                .unwrap_or(CameraRelease::HELD)
        })
        .collect();
    for ((&c, camera), release) in used.iter().zip(&source_cameras).zip(&releases) {
        let camera_index = c as usize;
        if release.distortion && !release.focal && !release.image_focal {
            return Err(BundleAdjustError::DistortionWithoutFocal {
                camera: camera_index,
            });
        }
        if release.focal && !focal_is_releasable(camera) {
            return Err(BundleAdjustError::FocalNotReleasable {
                camera: camera_index,
                camera_model: camera.model_name(),
            });
        }
        if release.image_focal && !focal_is_releasable(camera) {
            return Err(BundleAdjustError::ImageFocalNotReleasable {
                camera: camera_index,
                camera_model: camera.model_name(),
            });
        }
        if release.distortion && !distortion_is_releasable(camera) {
            return Err(BundleAdjustError::DistortionNotReleasable {
                camera: camera_index,
                camera_model: camera.model_name(),
            });
        }
        if release.image_radial_bspline && !image_radial_bspline_is_releasable(camera) {
            return Err(BundleAdjustError::ImageRadialBsplineNotReleasable {
                camera: camera_index,
                camera_model: camera.model_name(),
            });
        }
        if release.image_rolling_shutter && !image_rolling_shutter_is_releasable(camera) {
            return Err(BundleAdjustError::ImageRollingShutterNotReleasable {
                camera: camera_index,
                camera_model: camera.model_name(),
            });
        }
    }

    // Each solved camera's stored scanlines setting, which its images' held
    // rolling-shutter rates are read on, and, for a camera that releases its
    // rates, the choice of the scanlines they are solved on: the caller's, or
    // the stored setting, or `Unknown` where there is none.
    let stored_scanlines: Vec<Option<RollingShutterScanlines>> = used
        .iter()
        .map(|&c| {
            image_set
                .camera_per_image_adjustments(c as usize)
                .rolling_shutter_scanlines
        })
        .collect();
    let choices: Vec<Option<RollingShutterScanlinesChoice>> = used
        .iter()
        .zip(&releases)
        .zip(&stored_scanlines)
        .map(|((&c, release), stored)| {
            release.image_rolling_shutter.then(|| {
                options
                    .rolling_shutter_scanlines
                    .get(c as usize)
                    .copied()
                    .flatten()
                    .unwrap_or_else(|| {
                        stored.map_or(RollingShutterScanlinesChoice::Unknown, Into::into)
                    })
            })
        })
        .collect();
    // The setting each camera's rates are read on before any race: the chosen
    // one, none for a camera whose choice is `Unknown` (its rates are held at
    // zero until its race), and the stored one for a camera that does not
    // release its rates.
    let mut scanlines: Vec<Option<RollingShutterScanlines>> = choices
        .iter()
        .zip(&stored_scanlines)
        .map(|(choice, &stored)| choice.map_or(stored, RollingShutterScanlinesChoice::setting))
        .collect();
    // The cameras whose scanlines a race decides, in camera index order.
    let races: Vec<usize> = (0..used.len())
        .filter(|&j| choices[j] == Some(RollingShutterScanlinesChoice::Unknown))
        .collect();
    // A camera whose rates are solved on another setting than they were stored
    // on starts them at zero: a rate read on rows means something else on
    // columns. A raced camera starts at zero too, since both of its solves
    // start from one state.
    let fresh_rates: Vec<bool> = (0..used.len())
        .map(|j| choices[j].is_some() && scanlines[j] != stored_scanlines[j])
        .collect();
    // Each posed image's intrinsic adjustment goes in beside the cameras.
    let mut image_adjustments: Vec<IntrinsicAdjustment> = posed
        .iter()
        .map(|&i| image_set.images[i].intrinsic_adjustment)
        .collect();
    for (slot, adjustment) in image_adjustments.iter_mut().enumerate() {
        if fresh_rates[image_camera[slot] as usize] {
            adjustment.rolling_shutter = [0.0; 3];
        }
    }

    // The solve is all of the time; the other three walk arrays the size of the
    // reconstruction once. An estimate, as every set of weights is.
    let [p_gather, p_before, p_solve, p_write] = progress.split([0.04, 0.04, 0.90, 0.02]);

    let gather = p_gather.phase("gather arrays");
    // ── The arrays the kernel takes ────────────────────────────────────────
    let n_pt = recon.point_set.points.len();
    let start = SolveState {
        quats: posed
            .iter()
            .map(|&i| image_set.images[i].quaternion_wxyz)
            .collect(),
        trans: posed
            .iter()
            .map(|&i| image_set.images[i].translation_xyz)
            .collect(),
        points: recon
            .point_set
            .points
            .iter()
            .map(|p| [p.position.x, p.position.y, p.position.z])
            .collect(),
        is_dir: recon
            .point_set
            .points
            .iter()
            .map(|p| p.is_at_infinity())
            .collect(),
        cameras: source_cameras.clone(),
        adjustments: image_adjustments,
    };

    let mut uv: Vec<[f64; 2]> = Vec::with_capacity(recon.point_set.tracks.len());
    let mut obs_img: Vec<u32> = Vec::with_capacity(recon.point_set.tracks.len());
    let mut obs_pt: Vec<u32> = Vec::with_capacity(recon.point_set.tracks.len());
    // Each observation's row in the tracks, for the report's lists.
    let mut obs_row: Vec<usize> = Vec::with_capacity(recon.point_set.tracks.len());
    let mut in_solve = vec![false; n_pt];
    for (row, observation) in recon.point_set.tracks.iter().enumerate() {
        let Some(image) = old_to_new[observation.image_index as usize] else {
            continue;
        };
        obs_row.push(row);
        uv.push([
            f64::from(keypoints[[row, 0]]),
            f64::from(keypoints[[row, 1]]),
        ]);
        obs_img.push(image);
        obs_pt.push(observation.point_index);
        in_solve[observation.point_index as usize] = true;
    }
    if uv.is_empty() {
        return Err(BundleAdjustError::NoObservations);
    }
    let points_in_solve = in_solve.iter().filter(|&&s| s).count();

    // A constraint describes its own point, and the reference it measures from
    // is an image: the same re-indexing the observations went through applies,
    // and a point whose reference is not in the solve comes back free rather
    // than carrying a distance from a camera the solve does not hold.
    let constraints = match &recon.point_set.point_constraints {
        Some(columns) => {
            let mut columns = columns.clone();
            columns.remap_images(&old_to_new);
            let held: Vec<bool> = columns
                .point_constraints
                .iter()
                .map(|&k| k == POINT_CONSTRAINT_HELD)
                .collect();
            let distance: Vec<f64> = columns
                .point_constraints
                .iter()
                .zip(&columns.constraint_distances)
                .map(|(&k, &r)| {
                    if k == POINT_CONSTRAINT_RANGED {
                        r
                    } else {
                        f64::NAN
                    }
                })
                .collect();
            let reference: Vec<Option<DistanceReference>> = columns
                .constraint_reference_images
                .iter()
                .map(|&k| (k != NO_REFERENCE_IMAGE).then_some(DistanceReference::Image(k)))
                .collect();
            PointConstraints::from_arrays(
                Some(&held),
                Some(&distance),
                &reference,
                n_pt,
                posed.len(),
            )?
        }
        None => None,
    };
    let problem = Problem {
        image_camera: &image_camera,
        uv: &uv,
        obs_img: &obs_img,
        obs_pt: &obs_pt,
        constraints: constraints.as_ref(),
        options,
    };

    drop(gather);
    progress_info!(
        progress,
        "{} images, {} points, {} observations",
        posed.len(),
        points_in_solve,
        uv.len()
    );

    // ── The solves ────────────────────────────────────────────────────────
    //
    // The first is the kernel over an **empty** schedule, which runs no round
    // and reports the residuals at the state it was handed: the "before" median
    // is then measured by the same projection the "after" one is, rather than by
    // a second spelling of it here. It reads every image as the value holds it.
    let residuals = p_before.phase("residuals before");
    let original_adjustments: Vec<IntrinsicAdjustment> = posed
        .iter()
        .map(|&i| image_set.images[i].intrinsic_adjustment)
        .collect();
    let (_, before) = problem.run(
        &SolveState {
            adjustments: original_adjustments,
            ..start.clone()
        },
        &releases,
        &stored_scanlines,
        false,
        &residuals,
    );
    let (median_before, measured) = median_finite(&before.residual_norms);
    progress_info!(
        residuals,
        "median {median_before:.3} px over {measured} observations"
    );
    drop(residuals);

    let solve = p_solve.phase("solve");
    // The radial correction each camera's re-centring moved into its spline,
    // summed over the solves the answer descends from.
    let mut moved_radial = vec![[0.0f64; 2]; used.len()];
    let mut scanlines_races: Vec<Option<ScanlinesRace>> = vec![None; used.len()];
    // Under the passes the floor of each solve is the passes' own.
    let min_obs = match options.schedule {
        Some(_) => options.min_obs,
        None => options.passes.min_obs,
    };
    let degenerate = BundleAdjustError::Degenerate {
        observations: uv.len(),
        min_obs,
    };
    // The passes take most of the solve's share, and the races after them the
    // rest; under a schedule the races, or the one solve, take all of it.
    let weights = match (&options.schedule, races.is_empty()) {
        (None, false) => [0.75, 0.25],
        (None, true) => [1.0, 0.0],
        (Some(_), _) => [0.0, 1.0],
    };
    let [p_passes, p_races] = solve.split(weights);
    let mut state = start;
    // Under the passes: the passes first, over every observation in a posed
    // image, with the rates of each camera a race decides held at zero, as a
    // race holds those of the cameras not yet raced. A point no posed image
    // observes is excluded, so that no step decides on it.
    let mut passes_run: Option<(AdjustmentPasses, BundleAdjustment)> = None;
    if options.schedule.is_none() {
        let held: Vec<CameraRelease> = releases
            .iter()
            .enumerate()
            .map(|(k, release)| CameraRelease {
                image_rolling_shutter: release.image_rolling_shutter && !races.contains(&k),
                ..*release
            })
            .collect();
        let inclusion = Inclusion {
            observations: vec![ObservationInclusion::Included; uv.len()],
            points: in_solve
                .iter()
                .map(|&s| {
                    if s {
                        PointInclusion::Included
                    } else {
                        PointInclusion::Excluded
                    }
                })
                .collect(),
            images: vec![ImageClass::Fitting; posed.len()],
        };
        let (next, passes) = problem.run_passes(&state, &held, &scanlines, inclusion, &p_passes);
        // Passes that settle before their limit leave the rest of their share
        // unreported; the bar moves to its end.
        p_passes.set_fraction(1.0);
        if progress.is_cancelled() || passes.end == PassesEnd::Stopped {
            return Err(BundleAdjustError::Cancelled);
        }
        let last = match (&passes.solve, passes.end) {
            (Some(last), PassesEnd::Settled | PassesEnd::PassLimit) => last.clone(),
            _ => return Err(degenerate),
        };
        for (total, m) in moved_radial.iter_mut().zip(&passes.moved_radial_bspline) {
            total[0] += m[0];
            total[1] += m[1];
        }
        state = next;
        passes_run = Some((passes, last));
    }
    let (state, solved) = if races.is_empty() {
        match passes_run.as_ref() {
            Some((_, last)) => (state, last.clone()),
            None => problem.run(&state, &releases, &scanlines, true, &p_races),
        }
    } else {
        // One race per camera whose scanlines are unknown, in camera index
        // order: two solves from one state, each with the raced camera's rates
        // on one setting, the cameras not yet raced holding theirs at zero.
        // The winner's state is where the next race starts, and the last
        // winner is the answer. Under the passes each solve is the plain solve
        // over the passes' final inclusion, at the noise level their last
        // decisions read and at the loss scale and guard the next pass would
        // run, so both solves of a race run over one set from one state; under
        // a schedule it is the kernel over the schedule.
        // One share per race: under the early stop the race's two solves run
        // at once and report over the same share.
        let parts: Vec<Progress<'_>> = p_races.split_evenly(races.len()).collect();
        let early_stop = options.scanlines_early_stop;
        // The rounds each solve runs, for the early stop's budget: a race
        // releases its camera's rates per image, so the prior is derived unless
        // it is fixed.
        let derived = options.image_prior.fixed.is_none();
        let (race_max_iters, rounds) = match &options.schedule {
            Some(schedule) => (options.max_iters, rounds_run(schedule.len(), derived)),
            None => (options.passes.max_iters, rounds_run(1, derived)),
        };
        let over = match &passes_run {
            Some((passes, _)) => {
                let sigma = passes
                    .passes
                    .last()
                    .and_then(|pass| pass.sigma_px)
                    .ok_or(degenerate.clone())?;
                let included = passes
                    .inclusion
                    .included_observations(&obs_pt)
                    .expect("the passes' inclusion describes the observations");
                Some((
                    included,
                    sigma,
                    options.passes.solve_options(passes.passes.len()),
                ))
            }
            None => None,
        };
        let mut last: Option<BundleAdjustment> = None;
        for (r, &j) in races.iter().enumerate() {
            let narrowed: Vec<CameraRelease> = releases
                .iter()
                .enumerate()
                .map(|(k, release)| CameraRelease {
                    image_rolling_shutter: release.image_rolling_shutter
                        && !races[r + 1..].contains(&k),
                    ..*release
                })
                .collect();
            let run_one = |setting: RollingShutterScanlines, p: &Progress<'_>| {
                let mut settings = scanlines.clone();
                settings[j] = Some(setting);
                match &over {
                    Some((included, sigma, solve_options)) => problem.solve_over(
                        &state,
                        &narrowed,
                        &settings,
                        included,
                        *sigma,
                        solve_options,
                        p,
                    ),
                    None => problem.run(&state, &narrowed, &settings, true, p),
                }
            };
            let ([mut rows, mut columns], stop) = if early_stop.enabled {
                race::race(&parts[r], early_stop, race_max_iters, rounds, run_one)
            } else {
                // Two full solves, one after the other; a cancellation stops
                // the first, and the second never starts.
                let mut halves = parts[r].split_evenly(2);
                let mut alone = |s: usize| {
                    let half = halves.next().expect("two halves");
                    let phase = half.phase(race::SOLVE_PHASES[s]);
                    run_one(race::SETTINGS[s], &phase)
                };
                let rows = alone(0);
                if progress.is_cancelled() {
                    return Err(BundleAdjustError::Cancelled);
                }
                ([rows, alone(1)], None)
            };
            if progress.is_cancelled() {
                return Err(BundleAdjustError::Cancelled);
            }
            // A winner that went on to exit degenerate would leave the race
            // with no answer that two full solves would have had, so the
            // stopped solve then runs to the end alone and the final costs
            // decide.
            let stop = match stop {
                Some(stop) if [&rows, &columns][1 - stop.stopped].1.final_round.is_none() => {
                    let phase = parts[r].phase(race::SOLVE_PHASES[stop.stopped]);
                    let again = run_one(race::SETTINGS[stop.stopped], &phase);
                    drop(phase);
                    if progress.is_cancelled() {
                        return Err(BundleAdjustError::Cancelled);
                    }
                    *[&mut rows, &mut columns][stop.stopped] = again;
                    None
                }
                other => other,
            };
            let compare = |rows: Option<&BundleAdjustment>, columns: Option<&BundleAdjustment>| {
                compare_scanlines(
                    rows,
                    columns,
                    &image_camera,
                    &obs_img,
                    &obs_pt,
                    &state.cameras,
                )
            };
            let (race, winner) = match stop {
                None => {
                    let race =
                        compare(Some(&rows.1), Some(&columns.1)).ok_or(degenerate.clone())?;
                    let winner = usize::from(race.columns_cost < race.rows_cost);
                    (race, winner)
                }
                Some(stop) => {
                    let winner = 1 - stop.stopped;
                    let solves = [&rows.1, &columns.1];
                    let alone = if winner == 0 {
                        compare(Some(solves[0]), None)
                    } else {
                        compare(None, Some(solves[1]))
                    }
                    .expect("the winner ran its final round");
                    let race = ScanlinesRace {
                        rows_cost: stop.costs[0],
                        columns_cost: stop.costs[1],
                        observations: stop.kept,
                        sigma_px: stop.sigma2.sqrt(),
                        stopped_early: true,
                        stop: Some(ScanlinesStop {
                            stopped: race::SETTINGS[stop.stopped],
                            round: stop.round + 1,
                            iteration: stop.iteration,
                            gap: stop.gap,
                            winner_cost: alone.rows_cost.min(alone.columns_cost),
                        }),
                    };
                    (race, winner)
                }
            };
            let setting = race::SETTINGS[winner];
            let (next, adjustment) = if winner == 0 { rows } else { columns };
            match race.stop {
                None => progress_info!(
                    solve,
                    "camera {}: cost {:.1} with rows and {:.1} with columns over {} observations; \
                     solved on {}",
                    used[j],
                    race.rows_cost,
                    race.columns_cost,
                    race.observations,
                    setting.as_str()
                ),
                Some(stop) => progress_info!(
                    solve,
                    "camera {}: {} stopped at round {}, iteration {}, {:.1} behind (cost {:.1} \
                     with rows and {:.1} with columns there over {} observations); {} ended at \
                     cost {:.1}; solved on {}",
                    used[j],
                    scanlines_word(stop.stopped),
                    stop.round,
                    stop.iteration,
                    stop.gap,
                    race.rows_cost,
                    race.columns_cost,
                    race.observations,
                    scanlines_word(setting),
                    stop.winner_cost,
                    setting.as_str()
                ),
            }
            scanlines[j] = Some(setting);
            scanlines_races[j] = Some(race);
            if r + 1 < races.len() {
                for (total, m) in moved_radial
                    .iter_mut()
                    .zip(&adjustment.moved_radial_bspline)
                {
                    total[0] += m[0];
                    total[1] += m[1];
                }
            }
            state = next;
            last = Some(adjustment);
        }
        (state, last.expect("at least one race"))
    };
    // The passes' last solve is already counted in their total; a race's
    // winner, or the one solve of a schedule, is not.
    if passes_run.is_none() || !races.is_empty() {
        for (total, m) in moved_radial.iter_mut().zip(&solved.moved_radial_bspline) {
            total[0] += m[0];
            total[1] += m[1];
        }
    }
    let SolveState {
        quats,
        trans,
        mut points,
        cameras: state_cameras,
        ..
    } = state;
    let (median_after, measured) = median_finite(&solved.residual_norms);
    progress_info!(
        solve,
        "median {median_after:.3} px over {measured} observations"
    );
    drop(solve);
    // A stopped solve broke off between rounds, so what it holds is the state
    // of whichever round last finished: a refusal rather than an answer, and
    // nothing is written back, because the caller would otherwise keep a value
    // built from a solve that never converged.
    if progress.is_cancelled() {
        return Err(BundleAdjustError::Cancelled);
    }
    // Every residual infinite is the kernel's degenerate exit, which passes the
    // state through: read as a per-point verdict it would delete the whole
    // point set, so it is the call's refusal instead.
    if solved.residual_norms.iter().all(|r| !r.is_finite()) {
        return Err(degenerate);
    }
    // What the passes decided, in the reconstruction's indexes, with the
    // noise level at the state written back over the set they ended with.
    let passes_report = passes_run.map(|(passes, _)| {
        let resolution = state_cameras
            .iter()
            .map(camera_keypoint_resolution_px)
            .fold(f64::from(f32::EPSILON), f64::max);
        let norms: Vec<f64> = solved
            .residual_norms
            .iter()
            .map(|&r| if r.is_nan() { f64::INFINITY } else { r })
            .collect();
        let sigma_px = median_noise(
            &norms,
            &obs_img,
            &obs_pt,
            &passes.inclusion,
            resolution,
            &options.passes.noise,
        )
        .expect("the passes' inclusion describes the observations")
        .sigma_px;
        passes_in_reconstruction(passes, sigma_px, &posed, &obs_row)
    });
    if let Some(passes) = &passes_report {
        progress_info!(
            progress,
            "the passes ended {} after {} passes at a noise level of {}; {} observations \
             and {} points set aside, {} images stuck, {} unconstrained",
            match passes.end {
                PassesEnd::Settled => "settled",
                _ => "at the pass limit",
            },
            passes.passes.len(),
            passes
                .sigma_px
                .map_or_else(|| "none".to_string(), |s| format!("{s:.3} px")),
            passes.set_aside.len(),
            passes.points_set_aside.len(),
            passes.stuck.len(),
            passes.unconstrained.len(),
        );
    }

    // Under the passes, a ranged point at a finite distance that took no part
    // in the final solve, every observation of it set aside, was left where an
    // earlier state put it while its reference cameras moved. It is rebuilt
    // from the final poses as the kernel reads a ranged point at the start of
    // a round: its row snapped onto the sphere of its distance about its
    // reference origin, `X = O + r·(X − O)/‖X − O‖`. A held point owns no
    // parameters and is returned exactly as it went in.
    if passes_report.is_some() {
        if let (Some(cons), Some(last)) = (constraints.as_ref(), solved.final_round.as_ref()) {
            rebuild_ranged_out_of_solve(cons, &last.kept, &obs_pt, &quats, &trans, &mut points);
        }
    }
    let _write_back = p_write.phase("write back");
    // ── Writing the answer back ───────────────────────────────────────────
    let mut out = recon.clone_for_edit();
    for (slot, &i) in posed.iter().enumerate() {
        out.image_set.images[i].quaternion_wxyz = quats[slot];
        out.image_set.images[i].translation_xyz = trans[slot];
    }
    // Each camera in the solve takes the one the kernel returned, which is
    // itself at its solved focal where its focal was released, with its solved
    // `k1` or spline where its distortion was, at its solved principal point
    // where that was, and itself unchanged otherwise: nothing else about any
    // lens moves.
    for (&c, solved_camera) in used.iter().zip(&solved.cameras) {
        out.image_set.cameras[c as usize] = solved_camera.clone();
    }
    // A camera with a per-image release: each posed image takes its solved
    // adjustment, each unposed image of the camera the shift its shared values
    // took, so that its intrinsics are as they were, and the camera records the
    // released parameters as varying per image, and the scanlines its rates
    // were solved on.
    if releases.iter().any(releases_per_image) {
        write_back_image_adjustments(
            &mut out.image_set,
            &posed,
            &used,
            &releases,
            &source_cameras,
            &solved.cameras,
            &solved.image_adjustments,
            &moved_radial,
            &scanlines,
            &stored_scanlines,
        );
    }
    // The outermost observation of each camera's images, under the camera the
    // solve returned; the value carries inline keypoints, so nothing is read.
    let used_indexes: Vec<usize> = used.iter().map(|&c| c as usize).collect();
    let outermost = outermost_keypoints(&out, &used_indexes, false);
    let camera_reports: Vec<CameraAdjustment> = used
        .iter()
        .enumerate()
        .map(|(j, &c)| CameraAdjustment {
            camera: c as usize,
            images: image_camera.iter().filter(|&&k| k as usize == j).count(),
            focal_before: source_cameras[j].focal_lengths().0,
            focal_after: solved.cameras[j].focal_lengths().0,
            focal_released: releases[j].focal || releases[j].image_focal,
            distortion_released: releases[j].distortion,
            principal_point_released: releases[j].principal_point
                || releases[j].image_principal_point,
            image_focal_released: releases[j].image_focal,
            image_principal_point_released: releases[j].image_principal_point,
            image_radial_bspline_released: releases[j].image_radial_bspline,
            image_rolling_shutter_released: releases[j].image_rolling_shutter,
            rolling_shutter_scanlines: if releases[j].image_rolling_shutter {
                scanlines[j]
            } else {
                None
            },
            scanlines_race: scanlines_races[j],
            principal_point_before: source_cameras[j].principal_point().into(),
            principal_point_after: solved.cameras[j].principal_point().into(),
            outermost_observed: outermost[j].observed,
            image_adjustments: solved.image_priors[j].map(|prior| {
                image_adjustment_spread(&out.image_set, c as usize, &posed, &releases[j], prior)
            }),
        })
        .collect();

    // Each point's own residuals, for the stored error column and for the
    // verdict on whether anything still sees it.
    let mut squares = vec![0.0f64; n_pt];
    let mut counts = vec![0usize; n_pt];
    for (k, &r) in solved.residual_norms.iter().enumerate() {
        if r.is_finite() {
            let p = obs_pt[k] as usize;
            squares[p] += r * r;
            counts[p] += 1;
        }
    }

    let mut keep = vec![true; n_pt];
    let mut points_deleted = 0usize;
    // The frame rescale measures "before" against the input's poses and
    // "after" against the output's; each centroid is taken once, not per point.
    let centroid_before = recon.image_set.camera_centroid();
    let centroid_after = out.image_set.camera_centroid();
    let set_aside_points: &[usize] = passes_report
        .as_ref()
        .map_or(&[], |passes| &passes.points_set_aside);
    // A held or ranged point is the caller's: the track test never sets one
    // aside, and were one listed it would still not be deleted here.
    let constrained = |p: usize| {
        constraints
            .as_ref()
            .is_some_and(|c| c.constraint[p] != PointConstraint::Free)
    };
    for &p in set_aside_points {
        if constrained(p) {
            continue;
        }
        keep[p] = false;
        points_deleted += 1;
    }
    // The points whose representation the value returned holds differs from
    // the input's, each way: the crossings over the whole adjustment, every
    // pass's solve, re-triangulation and race included.
    let (mut to_finite, mut to_direction) = (0usize, 0usize);
    for p in 0..n_pt {
        if !in_solve[p] || !keep[p] {
            continue;
        }
        let row = points[p];
        if !row.iter().all(|c| c.is_finite()) || counts[p] == 0 {
            keep[p] = false;
            points_deleted += 1;
            continue;
        }
        let was_at_infinity = recon.point_set.points[p].is_at_infinity();
        let now_at_infinity = solved.point_at_infinity[p];
        to_finite += usize::from(was_at_infinity && !now_at_infinity);
        to_direction += usize::from(!was_at_infinity && now_at_infinity);
        let before_position = recon.point_set.points[p].position;
        let after_position = Point3::new(row[0], row[1], row[2]);
        rescale_patch_frame(
            &mut out,
            p,
            &centroid_after,
            (!was_at_infinity)
                .then(|| ImageSet::placement_scale_from(&centroid_before, &before_position)),
            (!now_at_infinity).then_some(&after_position),
        );
        let point = &mut out.point_set.points[p];
        point.position = after_position;
        point.w = if now_at_infinity { 0.0 } else { 1.0 };
        point.rms_reprojection_error = (squares[p] / counts[p] as f64).sqrt() as f32;
    }

    // A moved point's patch is carried by the rule (kept, resampled into its
    // new frame or left unmeasured); a point the solve left where it was keeps
    // its rows. Before the filter, which moves the rows of the points it
    // keeps.
    out.point_set
        .carry_patch_surface_in_place(
            &recon.point_set,
            crate::reconstruction::PatchFrameEdit::Compared,
            &p_write,
        )
        .map_err(|_| BundleAdjustError::Cancelled)?;
    let mut out = if points_deleted > 0 {
        out.filter_points_by_mask(&keep)
    } else {
        out
    };
    out.rebuild_derived_fields();
    // A point that crossed changed the count of points at infinity, which the
    // metadata states as well as the point set.
    out.metadata.infinity_point_count = out.point_set.infinity_point_count as u32;

    let report = BundleAdjustReport {
        images: posed.len(),
        points: points_in_solve,
        observations: uv.len(),
        points_deleted,
        median_residual_before: median_residual(&before.residual_norms, &obs_pt, &keep),
        median_residual_after: median_residual(&solved.residual_norms, &obs_pt, &keep),
        cameras: camera_reports,
        // Under the passes, the last solve's decision with the whole
        // adjustment's counts: a point that crossed in one pass and back in a
        // later one is in neither, as the value shows it unchanged. Under a
        // schedule, the kernel's last solve's decision as it reported it.
        free_point_decision: if passes_report.is_some() {
            solved
                .free_point_decision
                .map(|decision| FreePointDecision {
                    to_finite,
                    to_direction,
                    ..decision
                })
        } else {
            solved.free_point_decision
        },
        rounds: solved.rounds.clone(),
        passes: passes_report,
    };
    Ok((out, report))
}

/// The passes' result in the reconstruction's indexes: `posed` maps the
/// solve's images and `obs_row` its observations to the reconstruction's; its
/// points are the reconstruction's already. `sigma_px` is the noise level at
/// the state written back.
fn passes_in_reconstruction(
    passes: AdjustmentPasses,
    sigma_px: Option<f64>,
    posed: &[usize],
    obs_row: &[usize],
) -> BundleAdjustPasses {
    let images = |list: &mut Vec<usize>| list.iter_mut().for_each(|i| *i = posed[*i]);
    let rows = |list: &mut Vec<usize>| list.iter_mut().for_each(|o| *o = obs_row[*o]);
    let consensus_start = passes.consensus_start.map(|mut start| {
        rows(&mut start.set_aside);
        start
    });
    let reports: Vec<PassReport> = passes
        .passes
        .into_iter()
        .map(|mut pass| {
            for resection in &mut pass.resected {
                resection.image = posed[resection.image];
            }
            images(&mut pass.not_resected_again);
            images(&mut pass.classes_changed);
            images(&mut pass.stuck);
            images(&mut pass.unconstrained);
            rows(&mut pass.set_aside);
            rows(&mut pass.readmitted);
            pass
        })
        .collect();
    let inclusion = passes.inclusion;
    let of_class = |class: ImageClass| -> Vec<usize> {
        (0..inclusion.images.len())
            .filter(|&k| inclusion.images[k] == class)
            .map(|k| posed[k])
            .collect()
    };
    BundleAdjustPasses {
        sigma_px,
        end: passes.end,
        consensus_start,
        passes: reports,
        images: posed.to_vec(),
        observations: obs_row.to_vec(),
        set_aside: (0..inclusion.observations.len())
            .filter(|&o| inclusion.observations[o] == ObservationInclusion::Mismatch)
            .map(|o| obs_row[o])
            .collect(),
        points_set_aside: (0..inclusion.points.len())
            .filter(|&p| inclusion.points[p] == PointInclusion::Inconsistent)
            .collect(),
        stuck: of_class(ImageClass::Stuck),
        unconstrained: of_class(ImageClass::Unconstrained),
        inclusion,
    }
}

/// Rebuild each ranged point at a finite distance that has no observation in
/// `kept` (the final solve's kept set, observation indexes into `obs_pt`) at
/// the poses `quats` and `trans`: its row snapped onto the sphere of its
/// distance about its reference origin, the mean of its reference cameras'
/// centres, each counted once, as the kernel reads a ranged point's incoming
/// position. A row
/// that sits at the origin has no direction and is left as it is.
fn rebuild_ranged_out_of_solve(
    cons: &PointConstraints,
    kept: &[usize],
    obs_pt: &[u32],
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &mut [[f64; 3]],
) {
    let mut solved = vec![false; points.len()];
    for &k in kept {
        solved[obs_pt[k] as usize] = true;
    }
    for (p, row) in points.iter_mut().enumerate() {
        let distance = cons.distance[p];
        if solved[p] || cons.constraint[p] != PointConstraint::Ranged || !distance.is_finite() {
            continue;
        }
        let Some(reference) = cons.reference[p].as_ref() else {
            continue;
        };
        // Each reference image once, as the kernel averages them.
        let mut images: Vec<usize> = Vec::new();
        for &k in reference.images() {
            if !images.contains(&(k as usize)) {
                images.push(k as usize);
            }
        }
        let mut origin = Vector3::zeros();
        for &k in &images {
            origin += -(quats[k].inverse() * trans[k]);
        }
        origin /= images.len().max(1) as f64;
        let offset = Vector3::new(row[0], row[1], row[2]) - origin;
        let norm = offset.norm();
        if !(norm.is_finite() && norm > 0.0) {
            continue;
        }
        let rebuilt = origin + offset * (distance / norm);
        *row = [rebuilt.x, rebuilt.y, rebuilt.z];
    }
}

/// A scanlines setting in prose: `rows` or `columns`.
fn scanlines_word(setting: RollingShutterScanlines) -> &'static str {
    match setting {
        RollingShutterScanlines::Rows => "rows",
        RollingShutterScanlines::Columns => "columns",
    }
}

/// Whether `release` releases any per-image parameter.
fn releases_per_image(release: &CameraRelease) -> bool {
    release.image_focal
        || release.image_principal_point
        || release.image_radial_bspline
        || release.image_rolling_shutter
}

/// The state one solve starts from and the next one starts from after it: the
/// posed images' poses, the points and their representations, the solved
/// cameras and the posed images' intrinsic adjustments, each in the kernel's
/// order.
#[derive(Clone)]
struct SolveState {
    quats: Vec<UnitQuaternion<f64>>,
    trans: Vec<Vector3<f64>>,
    points: Vec<[f64; 3]>,
    is_dir: Vec<bool>,
    cameras: Vec<CameraIntrinsics>,
    adjustments: Vec<IntrinsicAdjustment>,
}

/// What every solve of one adjustment shares: the observations, the image to
/// camera column, the point constraints and the caller's options.
struct Problem<'a> {
    image_camera: &'a [u32],
    uv: &'a [[f64; 2]],
    obs_img: &'a [u32],
    obs_pt: &'a [u32],
    constraints: Option<&'a PointConstraints>,
    options: &'a BundleAdjustOptions,
}

impl Problem<'_> {
    /// The cameras of a solve from `state`, with each camera's `releases` and
    /// the `scanlines` its images' rates are read on.
    fn cameras<'s>(
        &'s self,
        state: &'s SolveState,
        releases: &'s [CameraRelease],
        scanlines: &'s [Option<RollingShutterScanlines>],
    ) -> BaCameras<'s> {
        BaCameras {
            cameras: &state.cameras,
            image_camera: self.image_camera.into(),
            releases: Some(releases),
            image_adjustments: (releases.iter().any(releases_per_image)
                || state.adjustments.iter().any(|a| !a.is_zero()))
            .then(|| state.adjustments.as_slice().into()),
            rolling_shutter_scanlines: scanlines.iter().any(Option::is_some).then_some(scanlines),
            bspline_trend: self.options.bspline_trend,
        }
    }

    /// Run the passes from `state` with each camera's `releases` and the
    /// `scanlines` its images' rates are read on, from `inclusion`, and return
    /// the state their last solve ended at with what they did. Every kernel
    /// flag is on, each camera's own release narrowing them, as in
    /// [`Self::run`].
    fn run_passes(
        &self,
        state: &SolveState,
        releases: &[CameraRelease],
        scanlines: &[Option<RollingShutterScanlines>],
        inclusion: Inclusion,
        progress: &Progress<'_>,
    ) -> (SolveState, AdjustmentPasses) {
        let options = self.options;
        let mut next = state.clone();
        let passes = bundle_adjust_in_passes(
            &self.cameras(state, releases, scanlines),
            &mut next.quats,
            &mut next.trans,
            &mut next.points,
            self.uv,
            self.obs_img,
            self.obs_pt,
            Some(&state.is_dir),
            self.constraints,
            options.free_points,
            None,
            DEFAULT_PROTECTED_LOSS_SCALE,
            None,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            Some(&options.image_prior),
            inclusion,
            &options.passes,
            progress,
        )
        // The arrays are the kernel's, consistent as in `run`; the inclusion
        // is built over them, and `bundle_adjust` checked the passes'
        // settings before gathering anything.
        .expect("the gathered input of the passes is consistent");
        if let Some(last) = &passes.solve {
            next.is_dir.clone_from(&last.point_at_infinity);
            next.cameras.clone_from(&last.cameras);
            next.adjustments.clone_from(&last.image_adjustments);
        }
        (next, passes)
    }

    /// One plain solve from `state` over the observations `included` marks,
    /// at the noise level `sigma_px` and the loss scale and guard of
    /// `solve_options`, with each camera's `releases` and `scanlines`; the
    /// solve of a race under the passes.
    #[allow(clippy::too_many_arguments)]
    fn solve_over(
        &self,
        state: &SolveState,
        releases: &[CameraRelease],
        scanlines: &[Option<RollingShutterScanlines>],
        included: &[bool],
        sigma_px: f64,
        solve_options: &BundleSolveOptions,
        progress: &Progress<'_>,
    ) -> (SolveState, BundleAdjustment) {
        let options = self.options;
        let mut next = state.clone();
        let result = bundle_adjust_solve(
            &self.cameras(state, releases, scanlines),
            &mut next.quats,
            &mut next.trans,
            &mut next.points,
            self.uv,
            self.obs_img,
            self.obs_pt,
            Some(&state.is_dir),
            included,
            sigma_px,
            self.constraints,
            options.free_points,
            None,
            DEFAULT_PROTECTED_LOSS_SCALE,
            None,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            true,
            Some(&options.image_prior),
            solve_options,
            progress,
        )
        // As in `run_passes`: the noise level is one the passes measured, and
        // the solve's settings theirs.
        .expect("the gathered input of the solve is consistent");
        next.is_dir.clone_from(&result.point_at_infinity);
        next.cameras.clone_from(&result.cameras);
        next.adjustments.clone_from(&result.image_adjustments);
        (next, result)
    }

    /// Run the kernel from `state` with each camera's `releases` and the
    /// `scanlines` its images' rates are read on, under the options'
    /// schedule, and return the state it ended at with its result. With
    /// `solve` off it runs an empty schedule with every release flag off and
    /// the crossing off, which only measures the residuals at `state`.
    fn run(
        &self,
        state: &SolveState,
        releases: &[CameraRelease],
        scanlines: &[Option<RollingShutterScanlines>],
        solve: bool,
        progress: &Progress<'_>,
    ) -> (SolveState, BundleAdjustment) {
        let options = self.options;
        let ba_cameras = self.cameras(state, releases, scanlines);
        let mut next = state.clone();
        let result = crate::geometry::bundle_adjust::bundle_adjust(
            &ba_cameras,
            &mut next.quats,
            &mut next.trans,
            &mut next.points,
            self.uv,
            self.obs_img,
            self.obs_pt,
            Some(&state.is_dir),
            self.constraints,
            // An empty schedule runs no round and decides nothing; the policy
            // is stated off so that the measuring run only measures.
            if solve {
                options.free_points
            } else {
                FreePointPolicy::NO_CROSS
            },
            None,
            DEFAULT_PROTECTED_LOSS_SCALE,
            // Every kernel flag on, and each camera's own release narrowing
            // them: the checks in `bundle_adjust` leave only releases its
            // model admits, so the kernel frees exactly what the report says
            // it did. `k1` and the spline live on different models, and the
            // kernel decides each per camera.
            solve,
            solve,
            solve,
            solve,
            solve,
            solve,
            solve,
            solve,
            solve.then_some(&options.image_prior),
            match (&options.schedule, solve) {
                (Some(schedule), true) => schedule,
                _ => &[],
            },
            options.max_iters,
            options.min_track,
            options.min_obs,
            progress,
        )
        // Every array here is gathered from one reconstruction, whose image
        // set holds only adjustments its cameras can take, and the checks in
        // `bundle_adjust` above leave only releases each camera's model
        // admits, with a scanlines setting for every camera releasing its
        // rates. So the kernel has nothing to refuse.
        .expect("the gathered kernel input is consistent");
        next.is_dir.clone_from(&result.point_at_infinity);
        next.cameras.clone_from(&result.cameras);
        next.adjustments.clone_from(&result.image_adjustments);
        (next, result)
    }
}

/// The comparison of the solve with rows and the solve with columns of one
/// race, from their final rounds: the cost the damping ladder compares (the
/// robust data cost, the prior with its mean holds and the spline penalty), in
/// units of one pooled `σ_n²`, the data summed over the observations both
/// final rounds kept, each at its own final state. `σ_n` is the gated RMS of
/// both solves' residuals of finite points there, as the kernel measures a
/// round's noise. A solve that is `None`, ran no round or exited degenerate costs `+∞`,
/// and the other is measured over its own kept observations alone; `None` when
/// both did.
fn compare_scanlines(
    rows: Option<&BundleAdjustment>,
    columns: Option<&BundleAdjustment>,
    image_camera: &[u32],
    obs_img: &[u32],
    obs_pt: &[u32],
    cameras: &[CameraIntrinsics],
) -> Option<ScanlinesRace> {
    let solves = [rows, columns];
    let finals = solves.map(|s| s.and_then(|s| s.final_round.as_ref()));
    let live: Vec<usize> = (0..2).filter(|&s| finals[s].is_some()).collect();
    if live.is_empty() {
        return None;
    }
    // Each observation's place among each solve's kept observations.
    let n_obs = obs_img.len();
    let mut place = [vec![usize::MAX; n_obs], vec![usize::MAX; n_obs]];
    for (s, f) in finals.iter().enumerate() {
        if let Some(f) = f {
            for (q, &k) in f.kept.iter().enumerate() {
                place[s][k] = q;
            }
        }
    }
    let common: Vec<usize> = (0..n_obs)
        .filter(|&k| live.iter().all(|&s| place[s][k] != usize::MAX))
        .collect();
    let mut pooled = Vec::with_capacity(2 * common.len());
    for &k in &common {
        for &s in &live {
            if solves[s].expect("a live solve").point_at_infinity[obs_pt[k] as usize] {
                continue;
            }
            let f = finals[s].expect("a live solve");
            if let Some(residual) = f.residuals[place[s][k]] {
                pooled.push(ObservationResidual {
                    camera: image_camera[obs_img[k] as usize] as usize,
                    residual,
                });
            }
        }
    }
    let resolution = cameras
        .iter()
        .map(camera_keypoint_resolution_px)
        .fold(f64::from(f32::EPSILON), f64::max);
    let loss_scale = finals[live[0]].expect("a live solve").loss_scale;
    let sigma = gated_reprojection_noise(&pooled, cameras.len(), OUTLIER_GATE)
        .sigma_px
        .unwrap_or(loss_scale)
        .max(resolution);
    let s2n = sigma * sigma;
    let cost = |s: usize| -> f64 {
        let Some(f) = finals[s] else {
            return f64::INFINITY;
        };
        let s2 = f.loss_scale * f.loss_scale;
        let data: f64 = common
            .iter()
            .map(|&k| match f.residuals[place[s][k]] {
                Some([dx, dy]) => s2 * (rho(dx * dx / s2) + rho(dy * dy / s2)),
                None => s2 * rho(INVALID_RESIDUAL * INVALID_RESIDUAL / s2),
            })
            .sum();
        (data + f.spline_penalty) / s2n + f.prior
    };
    Some(ScanlinesRace {
        rows_cost: cost(0),
        columns_cost: cost(1),
        observations: common.len(),
        sigma_px: sigma,
        stopped_early: false,
        stop: None,
    })
}

/// Write a per-image release's answer into `image_set`, which already holds the
/// solved cameras: each posed image of a camera that released a per-image
/// parameter takes its solved adjustment of the released kinds from `solved`
/// (one per posed image, in `posed` order); each unposed image of such a camera
/// takes the shift the re-centring gave its camera's shared values, so that
/// its intrinsics are the ones it had; and the camera's `per_image_adjustments`
/// gains the released parameters and, where its rates were released, the
/// scanlines they were solved on. `used`, `releases`, `before`, `after`,
/// `moved_radial` (the radial correction moved into each camera's spline),
/// `scanlines` (each camera's setting in the solve) and `stored` (each one's
/// stored setting) are per camera of the solve.
#[allow(clippy::too_many_arguments)]
fn write_back_image_adjustments(
    image_set: &mut ImageSet,
    posed: &[usize],
    used: &[u32],
    releases: &[CameraRelease],
    before: &[CameraIntrinsics],
    after: &[CameraIntrinsics],
    solved: &[IntrinsicAdjustment],
    moved_radial: &[[f64; 2]],
    scanlines: &[Option<RollingShutterScanlines>],
    stored: &[Option<RollingShutterScanlines>],
) {
    let camera_count = image_set.cameras.len();
    if image_set.per_image_adjustments.len() < camera_count {
        image_set
            .per_image_adjustments
            .resize(camera_count, PerImageAdjustments::default());
    }
    let mut is_posed = vec![false; image_set.images.len()];
    for (slot, &i) in posed.iter().enumerate() {
        is_posed[i] = true;
        let c = image_set.images[i].camera_index;
        let j = used
            .binary_search(&c)
            .expect("a posed image's camera is in the solve");
        let release = releases[j];
        let adjustment = &mut image_set.images[i].intrinsic_adjustment;
        if release.image_focal {
            adjustment.focal = solved[slot].focal;
        }
        if release.image_principal_point {
            adjustment.principal_point = solved[slot].principal_point;
        }
        if release.image_radial_bspline {
            adjustment.radial_bspline = solved[slot].radial_bspline;
        }
        if release.image_rolling_shutter {
            adjustment.rolling_shutter = solved[slot].rolling_shutter;
        }
    }
    for (j, (&c, release)) in used.iter().zip(releases).enumerate() {
        if !releases_per_image(release) {
            continue;
        }
        let flags = &mut image_set.per_image_adjustments[c as usize];
        flags.focal |= release.image_focal;
        flags.principal_point |= release.image_principal_point;
        flags.radial_bspline |= release.image_radial_bspline;
        flags.rolling_shutter |= release.image_rolling_shutter;
        // An unposed image's rates were read on the stored setting, and mean
        // something else on another one.
        let rates_reread = release.image_rolling_shutter && scanlines[j] != stored[j];
        if release.image_rolling_shutter {
            flags.rolling_shutter_scanlines = scanlines[j];
        }
        let m = f64::from(before[j].width.min(before[j].height));
        let (f_before, f_after) = (before[j].focal_lengths().0, after[j].focal_lengths().0);
        let (pp_before, pp_after) = (before[j].principal_point(), after[j].principal_point());
        for (i, image) in image_set.images.iter_mut().enumerate() {
            if is_posed[i] || image.camera_index != c {
                continue;
            }
            let adjustment = &mut image.intrinsic_adjustment;
            if release.image_focal {
                adjustment.focal = (1.0 + adjustment.focal) * f_before / f_after - 1.0;
            }
            if release.image_principal_point {
                adjustment.principal_point[0] -= (pp_after.0 - pp_before.0) / m;
                adjustment.principal_point[1] -= (pp_after.1 - pp_before.1) / m;
            }
            if release.image_radial_bspline {
                adjustment.radial_bspline[0] -= moved_radial[j][0];
                adjustment.radial_bspline[1] -= moved_radial[j][1];
            }
            if rates_reread {
                adjustment.rolling_shutter = [0.0; 3];
            }
        }
    }
}

/// The report of camera `camera`'s per-image release over its posed images in
/// `image_set`, which holds the written-back adjustments, under the prior the
/// kernel reports.
fn image_adjustment_spread(
    image_set: &ImageSet,
    camera: usize,
    posed: &[usize],
    release: &CameraRelease,
    prior: ImagePrior,
) -> ImageAdjustmentSpread {
    let m = {
        let cam = &image_set.cameras[camera];
        f64::from(cam.width.min(cam.height))
    };
    let images: Vec<usize> = posed
        .iter()
        .copied()
        .filter(|&i| image_set.images[i].camera_index as usize == camera)
        .collect();
    let adjustments: Vec<IntrinsicAdjustment> = images
        .iter()
        .map(|&i| image_set.images[i].intrinsic_adjustment)
        .collect();
    // The statistics `image_adjustment_statistics` states of a camera's
    // per-image values, and zero for a camera with no posed image.
    let mean_std = |value: &dyn Fn(&IntrinsicAdjustment) -> f64| {
        let values: Vec<f64> = adjustments.iter().map(value).collect();
        ComponentStatistics::of(&values).map_or((0.0, 0.0), |s| (s.mean, s.std))
    };
    let (focal_mean, focal_std) = mean_std(&|a| a.focal.ln_1p());
    let (x_mean, x_std) = mean_std(&|a| a.principal_point[0]);
    let (y_mean, y_std) = mean_std(&|a| a.principal_point[1]);
    let radial: [(f64, f64); 2] = std::array::from_fn(|k| mean_std(&|a| a.radial_bspline[k]));
    let rates: [(f64, f64); 3] = std::array::from_fn(|k| mean_std(&|a| a.rolling_shutter[k]));
    let mut near_prior = Vec::new();
    for (&i, a) in images.iter().zip(&adjustments) {
        let mut push =
            |on: bool, parameter: ImageAdjustmentParameter, distance: f64, width: f64| {
                let widths = distance / width;
                if on && widths > 2.0 {
                    near_prior.push(NearPrior {
                        image: i,
                        parameter,
                        widths,
                    });
                }
            };
        push(
            release.image_focal,
            ImageAdjustmentParameter::Focal,
            (a.focal.ln_1p() - focal_mean).abs(),
            prior.widths.focal,
        );
        push(
            release.image_principal_point,
            ImageAdjustmentParameter::PrincipalPoint,
            (a.principal_point[0] - x_mean).hypot(a.principal_point[1] - y_mean),
            prior.widths.principal_point,
        );
        push(
            release.image_radial_bspline,
            ImageAdjustmentParameter::RadialBspline,
            (a.radial_bspline[0] - radial[0].0).hypot(a.radial_bspline[1] - radial[1].0),
            prior.widths.radial_bspline,
        );
        push(
            release.image_rolling_shutter,
            ImageAdjustmentParameter::RollingShutter,
            (0..3)
                .map(|k| (a.rolling_shutter[k] - rates[k].0).powi(2))
                .sum::<f64>()
                .sqrt(),
            prior.widths.rolling_shutter,
        );
    }
    ImageAdjustmentSpread {
        images: images.len(),
        focal_mean,
        focal_std,
        principal_point_mean: [x_mean * m, y_mean * m],
        principal_point_std: [x_std * m, y_std * m],
        radial_bspline_mean: radial.map(|(mean, _)| mean),
        radial_bspline_std: radial.map(|(_, std)| std),
        rolling_shutter_mean: rates.map(|(mean, _)| mean),
        rolling_shutter_std: rates.map(|(_, std)| std),
        prior: prior.widths,
        prior_derived: prior.derived,
        spread: prior.spread,
        near_prior,
    }
}

/// Whether the kernel's analytic focal column is exact for this camera, which is
/// what decides whether the focal can be released at all. The kernel degrades a
/// model it is not exact for to a fixed-focal solve;
/// [`bundle_adjust`] refuses instead, and a caller offering the release as a
/// choice asks this first so it can grey the choice rather than take it and
/// refuse. The answer depends on the model alone, and the list of models is
/// kept with the kernel in `geometry::bundle_adjust`, since it describes that
/// kernel's focal column rather than the camera.
pub fn focal_is_releasable(camera: &CameraIntrinsics) -> bool {
    crate::geometry::bundle_adjust::focal_is_releasable(&camera.model)
}

/// Whether this camera has lens distortion the adjustment can release: a
/// `SIMPLE_RADIAL_FISHEYE`, whose `k1` the kernel frees, or an
/// `SFMTOOL_FISHEYE` or `SFMTOOL_PINHOLE` whose spline is defined, at least two
/// coefficients on a positive finite domain end. A shorter spline evaluates as
/// the identity and has nothing to release. The kernel's releases are exact on
/// these models alone, so every other model's distortion stays where it is. A
/// caller offering the release as a choice asks this first, as it asks
/// [`focal_is_releasable`].
pub fn distortion_is_releasable(camera: &CameraIntrinsics) -> bool {
    if matches!(camera.model, CameraModel::SimpleRadialFisheye { .. }) {
        return true;
    }
    camera
        .model
        .radial_spline()
        .is_some_and(|(bspline, d_max, _)| {
            bspline.len() >= MIN_BSPLINE_COEFFS && d_max.is_finite() && d_max > 0.0
        })
}

/// Whether each image's radial correction can be released on this camera: an
/// `SFMTOOL_PINHOLE` whose spline domain end is positive and finite and whose
/// spline is empty or has at least two coefficients, the camera the
/// two-coefficient correction is defined on. A caller offering the release as
/// a choice asks this first, as it asks [`focal_is_releasable`].
pub fn image_radial_bspline_is_releasable(camera: &CameraIntrinsics) -> bool {
    crate::geometry::bundle_adjust::image_radial_bspline_is_releasable(&camera.model)
}

/// Whether each image's rolling-shutter rates can be released on this camera:
/// an `SFMTOOL_PINHOLE`, the one model whose image plane the rolling-shutter
/// step is defined on.
pub fn image_rolling_shutter_is_releasable(camera: &CameraIntrinsics) -> bool {
    crate::geometry::bundle_adjust::image_rolling_shutter_is_releasable(&camera.model)
}

/// Resize point `p`'s patch frame so it keeps the angular size it had.
///
/// The stored half-vectors are world-space extents on a finite point and
/// angular ones tangent to the direction sphere on a bearing, and the distance
/// that converts between them is the placement distance
/// ([`ImageSet::placement_scale`](super::data::ImageSet::placement_scale)).
/// `before` is that distance where the point had one and `None` where it was a
/// bearing; `after` is the point's new position where it has one and `None`
/// where it is now a bearing, measured from `centroid`, the camera centroid of
/// the image set the point now stands in
/// ([`ImageSet::camera_centroid`]),
/// which the caller takes once for every point it writes. So one call covers a
/// point that merely moved, a point that changed representation, and a point
/// that did neither.
///
/// A degenerate distance leaves the frame alone: a patch at the camera-cloud
/// centroid has no angular size to preserve, and scaling by zero would destroy
/// the frame rather than resize it.
///
/// Crate-visible because every edit that moves a point has to keep its patch
/// the size it looked: this solve, and the re-triangulation
/// [`move_camera`](super::move_camera::move_camera) runs.
///
/// An edit that holds the frame as a loose [`PointRecord`](super::PointRecord)
/// rather than as rows of a value reads the same number out of
/// [`patch_frame_factor`] and applies it itself.
pub(crate) fn rescale_patch_frame(
    out: &mut SfmrReconstruction,
    p: usize,
    centroid: &Point3<f64>,
    before: Option<f64>,
    after: Option<&Point3<f64>>,
) {
    let Some(factor) = patch_frame_factor(centroid, before, after) else {
        return;
    };
    for column in [
        &mut out.point_set.patch_u_halfvec_xyz,
        &mut out.point_set.patch_v_halfvec_xyz,
    ] {
        if let Some(array) = column.as_mut() {
            for c in 0..3 {
                array[[p, c]] *= factor;
            }
        }
    }
}

/// How much a patch frame has to grow for its point to keep the angular size it
/// had, or `None` when the frame is to be left exactly as it is.
///
/// `before` is the point's placement distance where it had one and `None`
/// where it was a bearing; `after` is its new position where it has one and
/// `None` where it is now a bearing, measured from `centroid`, the camera
/// centroid of the image set the point now stands in
/// ([`ImageSet::camera_centroid`]).
/// A caller writing many points takes the centroid once and measures each
/// `before` with
/// [`ImageSet::placement_scale_from`],
/// so the whole write costs one pass over the images.
///
/// The arithmetic every edit that moves a point applies to its frame (the
/// adjustment's and the camera move's write-back, and the retriangulation's),
/// held apart from the rows it applies it to, because an overlay edit carries
/// the frame in a [`PointRecord`](super::PointRecord) rather than in a column of
/// a value, and a caller drawing a point between two positions reads the size
/// the edit will write from it as well. Two spellings of one ratio could only
/// disagree. `None` covers the two cases that leave a frame alone: a degenerate
/// placement distance on either side, and a ratio of exactly one.
///
/// # Example
///
/// ```
/// use nalgebra::Point3;
/// use sfmtool_core::reconstruction::bundle_adjust::patch_frame_factor;
/// use sfmtool_core::reconstruction::ImageSet;
///
/// let centroid = Point3::origin();
/// let before = ImageSet::placement_scale_from(&centroid, &Point3::new(0.0, 0.0, 4.0));
/// // A point that halves its distance from the centroid halves its frame.
/// let factor = patch_frame_factor(&centroid, Some(before), Some(&Point3::new(0.0, 2.0, 0.0)));
/// assert_eq!(factor, Some(0.5));
/// // A point that becomes a bearing keeps the angular size it had.
/// assert_eq!(patch_frame_factor(&centroid, Some(before), None), Some(0.25));
/// ```
pub fn patch_frame_factor(
    centroid: &Point3<f64>,
    before: Option<f64>,
    after: Option<&Point3<f64>>,
) -> Option<f32> {
    let usable = |d: f64| (d.is_finite() && d > 0.0).then_some(d);
    let before = match before {
        Some(d) => usable(d)?,
        None => 1.0,
    };
    let after = match after {
        Some(position) => usable(ImageSet::placement_scale_from(centroid, position))?,
        None => 1.0,
    };
    let factor = (after / before) as f32;
    (factor.is_finite() && factor != 1.0).then_some(factor)
}

/// The median of the finite residuals of the points `keep` marks.
///
/// Over the survivors rather than over every row, because the deleted points'
/// observations describe geometry the value that comes back does not hold, and
/// a median that counted them would be reporting on a different reconstruction
/// from the one the caller now has.
fn median_residual(residuals: &[f64], obs_pt: &[u32], keep: &[bool]) -> f64 {
    let mut kept: Vec<f64> = residuals
        .iter()
        .zip(obs_pt)
        .filter(|(r, &p)| r.is_finite() && keep[p as usize])
        .map(|(&r, _)| r)
        .collect();
    if kept.is_empty() {
        return f64::NAN;
    }
    median_in_place(&mut kept)
}

/// The median of the residuals that projected, and how many did.
///
/// Deliberately not [`median_residual`], which is the report's figure and is
/// restricted to the points the solve kept: that population is not known until
/// the solve has finished, so a "before" measured over it could not be reported
/// while the stage that measured it was still open. This is over everything
/// that projected, which is what makes the before and after lines an operation
/// reports comparable with each other. Both say what they counted, so a reader
/// can see when they and the report are answering over different populations.
fn median_finite(residuals: &[f64]) -> (f64, usize) {
    let mut finite: Vec<f64> = residuals
        .iter()
        .copied()
        .filter(|r| r.is_finite())
        .collect();
    let measured = finite.len();
    if finite.is_empty() {
        return (f64::NAN, 0);
    }
    (median_in_place(&mut finite), measured)
}

mod race;
pub use race::ScanlinesEarlyStopOptions;

#[cfg(test)]
mod tests;
