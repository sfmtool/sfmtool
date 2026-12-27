// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Deciding what takes part in a bundle adjustment between solves rather than
//! inside one. The plain solve is one robust Levenberg–Marquardt solve over
//! the observations its caller gives it; the decision steps
//! read its residuals and choose what the next solve is given: the noise
//! estimate, the image classes, the mismatch test and the track test. The
//! resection of stuck images, in [`resection`], moves the poses those steps
//! find stuck, and the passes, in [`passes`], compose the solve and the steps
//! into one adjustment. `specs/core/geometry/bundle-adjustment.md` § "The
//! plain solve" and § "Deciding inclusion between solves" are their design,
//! and `specs/drafts/bundle-adjustment-inclusion.md` the plan they belong to.

use nalgebra::{UnitQuaternion, Vector3};

use super::{
    check_inputs, check_length, solve_rounds, BaCameras, BaInputError, BundleAdjustment,
    FreePointPolicy, ImagePriorOptions, PointConstraints,
};
use crate::numeric::median_in_place;
use crate::progress::Progress;

mod passes;
mod resection;
pub(crate) use passes::retriangulate_points_at;
pub use passes::{
    bundle_adjust_in_passes, AdjustmentPasses, AdjustmentPassesError, AdjustmentPassesOptions,
    ConsensusStart, PassReport, PassesEnd, CONSENSUS_START_MAX_ROUNDS, CONSENSUS_START_QUANTILE,
    DEFAULT_PASS_LOSS_SCALE_SIGMAS,
};
pub use resection::{
    resect_stuck_images, SetAsidePoseReport, StuckResection, StuckResectionEnd,
    StuckResectionOptions,
};

#[cfg(test)]
mod tests;

/// The settings of [`bundle_adjust_solve`]. The loss scale and the guard are
/// in units of the noise level `sigma_px` the call is given, so one setting
/// means the same on every capture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BundleSolveOptions {
    /// The soft-L1 loss scale, in units of `sigma_px`: the solve runs at
    /// `loss_scale_sigmas · sigma_px` pixels. Positive and finite.
    pub loss_scale_sigmas: f64,
    /// An included observation whose residual norm is at or over
    /// `guard_sigmas · sigma_px` at the start is set aside for the solve.
    /// Positive; `f64::INFINITY`, the default, is no guard.
    pub guard_sigmas: f64,
    /// The Levenberg–Marquardt iteration budget, 60 by default, as in the
    /// reconstruction-level adjustment.
    pub max_iters: usize,
    /// The degenerate exit: with fewer observations than this left to solve
    /// over, the solve returns the state it was given with every residual
    /// norm `+∞`. 12 by default, as in the reconstruction-level adjustment.
    pub min_obs: usize,
}

impl BundleSolveOptions {
    /// A solve at a loss scale of `loss_scale_sigmas` noise levels, with no
    /// guard, 60 iterations and a degenerate exit under 12 observations. The
    /// loss scale has no default: none has been measured in units of the noise
    /// level yet.
    pub fn new(loss_scale_sigmas: f64) -> Self {
        Self {
            loss_scale_sigmas,
            guard_sigmas: f64::INFINITY,
            max_iters: 60,
            min_obs: 12,
        }
    }
}

/// One robust Levenberg–Marquardt solve over the observations `included`
/// marks, at a soft-L1 loss scale of `options.loss_scale_sigmas · sigma_px`,
/// over images taken through one or more cameras.
///
/// `cameras` holds the camera list and, per image, the index of the camera
/// that took it; [`BaCameras::shared`] is the single-camera case. Every
/// observation is projected and differentiated through the camera of its own
/// image, and each camera keeps its own lens block in the reduced system, so
/// two cameras' lens parameters couple only through the poses and points they
/// both observe. Where [`BaCameras::image_adjustments`] gives an image an
/// intrinsic adjustment, its observations are read through its camera with
/// that adjustment applied, and the adjustment is held unless a per-image
/// release below moves it. Poses and points are refined in place.
///
/// No point is dropped for a short track and no point is re-triangulated.
/// The one inclusion decision the solve makes is the guard, read once from the
/// residuals at the start: an included
/// observation at or over `options.guard_sigmas · sigma_px` is set aside, and
/// with the default `f64::INFINITY` none is. An observation with no valid
/// residual at the start, whose point is not finite, does not project or is
/// not in front of its camera, cannot take part and is left out. A protected
/// observation passes the guard and the validity tests, but only where it is
/// included. An observation `guard_spared` marks passes the guard alone: it is
/// still left out where it cannot take part, and it is solved at the loss
/// scale every other observation is, so `guard_spared` keeps an included
/// observation in a solve whose start puts it far off without weighting it
/// otherwise. `None`, or a mask with no `true`, spares none.
///
/// The result's [`FinalRound::kept`](super::FinalRound::kept) is the set the
/// solve ran over, the given set less the guard's and the invalid residuals,
/// and [`BundleAdjustment::residual_norms`] covers every supplied observation,
/// included or not, at the state the solve returned: `+∞` where invalid, and
/// everywhere, with the state passed through, when fewer than
/// `options.min_obs` observations, finite and direction alike, are left to
/// solve over. Under a per-image release whose prior widths are derived, the
/// solve runs twice over that set, the second time under widths derived from
/// the first ([`BundleAdjustment::rounds`] has an entry for each); the second
/// run reads the guard no more and leaves out only what is no longer valid.
///
/// `point_at_infinity` optionally marks per-point directions: a marked row of
/// `points` is a world-frame direction (normalized on input and output) whose
/// observations depend on rotation and camera model only — see "Points at
/// infinity" in `specs/core/geometry/bundle-adjustment.md`. An absent mask is an
/// all-`false` mask, which reduces the solve to the finite-only one.
///
/// `constraints` optionally states a constraint per point (free, ranged or
/// held) and what the ranged ones are held at; an absent one is every point
/// free. `free_points` says whether a free point is solved in inverse depth and
/// its representation decided at the end of the solve, on the point-or-bearing
/// test at the noise level the final round's residuals measure. See "Point
/// constraints" in
/// `specs/core/geometry/bundle-adjustment.md`. The default policy crosses;
/// under [`FreePointPolicy::NO_CROSS`] every free point keeps the representation
/// it is handed in. Absent constraints and all-free ones are the same solve to
/// the bit.
///
/// `protected` optionally marks per-observation protection (parallel to the
/// observation arrays): an included protected observation passes the guard
/// whatever its residual and is solved at the wider loss scale
/// `protected_loss_scale · loss_scale` (bounded pull, never set aside nor
/// dominating). See "Protected observations" in
/// `specs/core/geometry/bundle-adjustment.md`. An absent or all-`false` mask
/// reproduces the unprotected behavior bit for bit.
///
/// `opt_f` releases each camera's focal (SIMPLE_PINHOLE, SIMPLE_FISHEYE,
/// SIMPLE_RADIAL_FISHEYE, SFMTOOL_FISHEYE and SFMTOOL_PINHOLE — the models
/// this kernel's analytic focal column `(u − cx)/f` is exact for), `opt_k1`
/// each camera's radial coefficient (SIMPLE_RADIAL_FISHEYE only, the one model
/// carrying it), and `opt_bspline` each camera's radial spline coefficients
/// (SFMTOOL_FISHEYE and SFMTOOL_PINHOLE, the two carrying a spline). Each is a
/// request to every camera, decided per camera: a camera whose model the
/// release is not exact for keeps that parameter fixed, never a half-modeled
/// DOF, while the others release theirs. The binding rejects such a model
/// loudly instead. `opt_pp` releases each camera's principal point, on every
/// model: every model projects as `u = fx·x_d + cx`, `v = fy·y_d + cy` with a
/// distorted coordinate that does not read the principal point, so its columns
/// are the identity, exact everywhere, and it needs no focal release beside it.
/// A candidate step whose principal point is not finite or leaves the image
/// (`cx` outside `[0, width]`, `cy` outside `[0, height]`) is rejected whole
/// and re-damped. [`BaCameras::releases`] narrows the four flags camera by
/// camera, so a solve can release one camera's lens and hold another's.
/// `opt_k1` and `opt_bspline` are exclusive on any one camera
/// (no model carries both parameters). Callers stage the releases — fixed →
/// `opt_f` → `opt_f` plus the model's distortion release — so the distortion
/// is released on a focal that has already settled.
///
/// `opt_image_f` and `opt_image_pp` release each image's intrinsic adjustment:
/// its focal scale (on the models `opt_f` admits) and its principal-point
/// offset (on every model), narrowed per camera by
/// [`super::CameraRelease::image_focal`] and [`super::CameraRelease::image_principal_point`].
/// A camera that releases a per-image parameter holds its shared value of the
/// same kind during the solve, so asking for both is the per-image release
/// alone. Each image is held toward the mean adjustment of its camera's images
/// in the round by a Gaussian prior whose widths `image_prior` chooses (`None`
/// for [`ImagePriorOptions::default`], which derives them from the solve), and
/// after every round the camera takes that mean while each image keeps its
/// difference from it, which leaves every image's intrinsics as they were. The
/// focal scale `s` is solved, held and re-centred as its logarithm
/// `t = ln(1 + s)`, since a focal scale is multiplicative: the mean it is held
/// toward and re-centred by is the mean of `t`, the geometric mean of `1 + s`.
/// It is stored and returned as `s`.
/// The solved adjustments come back in [`BundleAdjustment::image_adjustments`]
/// and each camera's widths in [`BundleAdjustment::image_priors`]. No released
/// adjustment leaves the interval [`ImagePriorOptions::bound`] gives it about
/// its camera's shared value, whatever its observations ask for, and
/// [`BundleAdjustment::images_at_bound`] lists those that end at an end of it.
/// With
/// neither flag on, or no camera releasing either, the solve is the one before
/// these flags existed, bit for bit. See "The per-image release" in
/// `specs/core/geometry/bundle-adjustment.md`.
///
/// `opt_image_radial_bspline` and `opt_image_rolling_shutter` release each
/// image's radial correction and rolling-shutter rates, on an
/// `SFMTOOL_PINHOLE` camera (the radial correction only where its spline domain
/// end is positive and finite), narrowed per camera by
/// [`super::CameraRelease::image_radial_bspline`] and
/// [`super::CameraRelease::image_rolling_shutter`]. A camera that releases its rates
/// needs its entry of [`BaCameras::rolling_shutter_scanlines`], which the solve
/// reads them on, and the solve refuses one without. Each image's correction
/// and rates are held toward their camera's mean by the same prior, with their
/// own widths, and that mean is held, per component, at its value at the start
/// of each round by a stiff prior: the camera's spline and the mean radial
/// correction move the images' splines alike, and the mean rate is nearly
/// indistinguishable from a stretch of the scene. After each round the mean
/// radial correction is moved into the camera's spline, which changes no
/// image's intrinsics. With neither flag on, or no camera releasing either, the
/// solve is the one before these flags existed, bit for bit. See "The
/// per-image corrections" in `specs/core/geometry/bundle-adjustment.md`.
///
/// `progress` is where the rounds and the LM iterations inside them are
/// reported: a first message naming the count of given observations, the loss
/// scale and a finite guard, then one phase per round with an iteration count
/// under it. Each round also reports, as [`Progress::value`]s, the
/// observations it kept ([`super::KEPT_VALUE`]), its noise level where a
/// per-image release weighs a prior at one ([`super::NOISE_VALUE`]), and the
/// cost its damping ladder compares before its first iteration and after each
/// ([`super::COST_VALUE`]), for a caller comparing two solves as they run. It
/// is also how this call is asked to stop, which it is between rounds, between
/// iterations and inside each rung of an iteration's damping ladder, before
/// the rung writes any state; a stopped solve returns the state it had reached
/// rather than an error, and the caller asks `Progress::is_cancelled` again to
/// find out. Pass `&Progress::none()` to report nothing and never stop: every
/// method on it is a branch on a null sink, so the solve runs exactly as it
/// does with a sink.
///
/// # Errors
///
/// A [`BaInputError`], before anything is moved, when an array's length does
/// not match what it is parallel to (`trans`, [`BaCameras::image_camera`] and
/// [`BaCameras::image_adjustments`] to `quats`; `obs_pt`, `uv`, `included`,
/// `protected` and `guard_spared` to `obs_img`; `point_at_infinity` and each
/// array of `constraints` to `points`; [`BaCameras::releases`] and
/// [`BaCameras::rolling_shutter_scanlines`] to [`BaCameras::cameras`]), when
/// an index is out of range (an `image_camera` entry, an `obs_img` or `obs_pt`
/// entry, an image a constraint's reference names), when the camera list is
/// empty, a camera or image adjustment is one the projection cannot apply, a
/// camera releases its rates with no scanlines setting, a ranged point's
/// distance is not strictly positive or its finite distance names no image to
/// measure from, or the trend's support weight is not positive and finite;
/// and [`BaInputError::SolveSetting`] when `sigma_px`,
/// `options.loss_scale_sigmas` or their product is not positive and finite,
/// [`BaInputError::GuardSigmas`] when `options.guard_sigmas` is not
/// positive, and [`BaInputError::ImageBound`] when a bound of `image_prior` is
/// not.
#[allow(clippy::too_many_arguments)]
pub fn bundle_adjust_solve(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>,
    included: &[bool],
    sigma_px: f64,
    constraints: Option<&PointConstraints>,
    free_points: FreePointPolicy,
    protected: Option<&[bool]>,
    protected_loss_scale: f64,
    guard_spared: Option<&[bool]>,
    opt_f: bool,
    opt_k1: bool,
    opt_bspline: bool,
    opt_pp: bool,
    opt_image_f: bool,
    opt_image_pp: bool,
    opt_image_radial_bspline: bool,
    opt_image_rolling_shutter: bool,
    image_prior: Option<&ImagePriorOptions>,
    options: &BundleSolveOptions,
    progress: &Progress<'_>,
) -> Result<BundleAdjustment, BaInputError> {
    let (cons, mut is_dir_state) = check_inputs(
        cameras,
        quats.len(),
        trans.len(),
        points.len(),
        uv,
        obs_img,
        obs_pt,
        point_at_infinity,
        constraints,
        protected,
        opt_image_rolling_shutter,
    )?;
    check_length("included", included.len(), "obs_img", obs_img.len())?;
    if let Some(mask) = guard_spared {
        check_length("guard_spared", mask.len(), "obs_img", obs_img.len())?;
    }
    let positive_finite = |setting: &'static str, value: f64| {
        if value > 0.0 && value.is_finite() {
            Ok(())
        } else {
            Err(BaInputError::SolveSetting { setting, value })
        }
    };
    positive_finite("sigma_px", sigma_px)?;
    positive_finite("loss_scale_sigmas", options.loss_scale_sigmas)?;
    let loss_scale = options.loss_scale_sigmas * sigma_px;
    positive_finite("loss scale", loss_scale)?;
    if options.guard_sigmas.is_nan() || options.guard_sigmas <= 0.0 {
        return Err(BaInputError::GuardSigmas {
            guard_sigmas: options.guard_sigmas,
        });
    }
    let image_prior = image_prior.copied().unwrap_or_default();
    image_prior.check()?;
    // An all-`false` protection mask is exactly no mask, as in the kernel.
    let protected = protected.filter(|m| m.iter().any(|&b| b));
    let guard_spared = guard_spared.filter(|m| m.iter().any(|&b| b));
    Ok(solve_rounds(
        cameras.cameras,
        &cameras.image_camera,
        cameras.image_adjustments.as_deref(),
        cameras.rolling_shutter_scanlines.unwrap_or_default(),
        cameras.releases,
        cameras.bspline_trend,
        quats,
        trans,
        points,
        uv,
        obs_img,
        obs_pt,
        &mut is_dir_state,
        &cons,
        free_points,
        protected,
        protected_loss_scale,
        opt_f,
        opt_k1,
        opt_bspline,
        opt_pp,
        opt_image_f,
        opt_image_pp,
        opt_image_radial_bspline,
        opt_image_rolling_shutter,
        &image_prior,
        included,
        guard_spared,
        // The guard in pixels. The rounds cap it at the invalid residual, so
        // an infinite guard, or one whose product overflows, leaves out only
        // the residuals that are not valid.
        options.guard_sigmas * sigma_px,
        loss_scale,
        options.max_iters,
        options.min_obs,
        progress,
    ))
}

// ---------------------------------------------------------------------------
// The decision steps
// ---------------------------------------------------------------------------

/// The median norm of a two-dimensional Gaussian residual of unit per-axis
/// spread, `√(2 ln 2)`: a median residual norm divided by it is the per-axis σ.
pub(super) const MEDIAN_NORM_PER_SIGMA: f64 = 1.177_410_022_515_474_7;

/// How an image's observations fit the points it sees, as
/// [`classify_images`] last found it. An image is never set aside, only
/// classified: its observations stay in the solve in every class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageClass {
    /// Enough observations of finite points in the data, and enough of the
    /// included ones within the inlier test: the image agrees with the points
    /// it sees.
    Fitting,
    /// Enough observations of finite points in the data, too few of the
    /// included ones within the inlier test at the capture's σ: its
    /// observations agree with the points poorly as a whole, which says the
    /// pose is wrong rather than the observations.
    Stuck,
    /// Too few observations of finite points in the data, set aside or not,
    /// to place the image: nothing in the data corroborates its pose.
    /// Reported for a person to add observations to it or remove it.
    Unconstrained,
}

/// Whether an observation is given to the next solve, and if not, why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservationInclusion {
    /// Given to the solve, where its point is too.
    Included,
    /// Set aside by [`decide_mismatches`]: its residual was over the mismatch
    /// bound while its image was fitting and its point in the solve. Tested
    /// again on every call, and re-admitted once it fits.
    Mismatch,
    /// Left out by the caller. No step tests it or re-admits it.
    Excluded,
}

/// Whether a point is given to the next solve, and if not, why. A point that
/// is not included takes its observations out of the solve with it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointInclusion {
    /// Given to the solve, with its included observations.
    Included,
    /// Set aside by [`decide_tracks`]: fewer than `min_track` of its
    /// observations were consistent with it. Tested again on every call, and
    /// re-admitted once enough are.
    Inconsistent,
    /// Left out by the caller. No step tests it or re-admits it.
    Excluded,
}

/// Which observations, points and images the next solve takes: the state the
/// decision steps share. A caller holds it between solves, so it can run any
/// step alone, run them in another order, or edit the entries by hand between
/// two solves; each step reads the decisions the last ones left here.
#[derive(Clone, Debug, PartialEq)]
pub struct Inclusion {
    /// One entry per observation, parallel to `obs_img`.
    pub observations: Vec<ObservationInclusion>,
    /// One entry per point.
    pub points: Vec<PointInclusion>,
    /// One entry per image: its class as [`classify_images`] last found it.
    pub images: Vec<ImageClass>,
}

impl Inclusion {
    /// Every observation and every point included, every image fitting: the
    /// first pass's start. The solve itself leaves out a residual that is not
    /// valid.
    pub fn everything(n_obs: usize, n_pt: usize, n_img: usize) -> Self {
        Self {
            observations: vec![ObservationInclusion::Included; n_obs],
            points: vec![PointInclusion::Included; n_pt],
            images: vec![ImageClass::Fitting; n_img],
        }
    }

    /// The `included` mask [`bundle_adjust_solve`] takes: `true` where an
    /// observation and its point are both included.
    ///
    /// # Errors
    ///
    /// [`InclusionInputError::Length`] when `obs_pt` is not as long as
    /// `self.observations`, and [`InclusionInputError::PointIndex`] when it
    /// names a point past `self.points`.
    pub fn included_observations(&self, obs_pt: &[u32]) -> Result<Vec<bool>, InclusionInputError> {
        check_len(
            "obs_pt",
            obs_pt.len(),
            "inclusion.observations",
            self.observations.len(),
        )?;
        obs_pt
            .iter()
            .enumerate()
            .map(|(o, &p)| {
                let point = self
                    .points
                    .get(p as usize)
                    .ok_or(InclusionInputError::PointIndex {
                        observation: o,
                        point: p,
                        num_points: self.points.len(),
                    })?;
                Ok(self.observations[o] == ObservationInclusion::Included
                    && *point == PointInclusion::Included)
            })
            .collect()
    }

    /// Whether observation `o`, of point `p`, is given to the solve. Both are
    /// in range: the callers check them first.
    fn solves(&self, o: usize, p: usize) -> bool {
        self.observations[o] == ObservationInclusion::Included
            && self.points[p] == PointInclusion::Included
    }

    /// Whether observation `o`, of point `p`, is part of the data: neither it
    /// nor its point was excluded by the caller. An observation or a point
    /// the steps set aside still is, so the counts that say whether the data
    /// can place an image do not shrink with the steps' own decisions. Both
    /// are in range: the callers check them first.
    fn in_data(&self, o: usize, p: usize) -> bool {
        self.observations[o] != ObservationInclusion::Excluded
            && self.points[p] != PointInclusion::Excluded
    }
}

/// The one error of the decision steps: an array not as long as what it is
/// parallel to, an index out of range, a residual norm that is not one, a
/// noise level that is not positive and finite, a setting out of its range,
/// or cameras that do not describe the images. Each step checks its whole
/// input before it changes anything.
#[derive(Clone, Debug, PartialEq)]
pub enum InclusionInputError {
    /// `array` has `len` entries where `reference` has `expected`.
    Length {
        array: &'static str,
        len: usize,
        reference: &'static str,
        expected: usize,
    },
    /// `obs_img[observation]` names an image past the `num_images` that
    /// `inclusion.images` holds.
    ImageIndex {
        observation: usize,
        image: u32,
        num_images: usize,
    },
    /// `obs_pt[observation]` names a point past the `num_points` that
    /// `inclusion.points` holds.
    PointIndex {
        observation: usize,
        point: u32,
        num_points: usize,
    },
    /// `residual_norms[observation]` is negative or `NaN`. An observation
    /// with no valid residual has the norm `+∞`.
    ResidualNorm { observation: usize, value: f64 },
    /// A noise level in the [`MedianNoise`] given is not positive and finite:
    /// the capture's where `image` is `None`, else that image's.
    NoiseLevel { image: Option<usize>, value: f64 },
    /// A setting outside its range, which `requirement` states.
    Setting {
        setting: &'static str,
        value: f64,
        requirement: &'static str,
    },
    /// The [`BaCameras`] given to [`resect_stuck_images`] do not describe the
    /// images as [`bundle_adjust_solve`] would read them: the solve's own
    /// refusal of them, such as a camera index out of range or an image
    /// adjustment its camera cannot take.
    Cameras(BaInputError),
}

impl std::fmt::Display for InclusionInputError {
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
            Self::ImageIndex {
                observation,
                image,
                num_images,
            } => write!(
                f,
                "obs_img[{observation}] names image {image}, past the {num_images} images"
            ),
            Self::PointIndex {
                observation,
                point,
                num_points,
            } => write!(
                f,
                "obs_pt[{observation}] names point {point}, past the {num_points} points"
            ),
            Self::ResidualNorm { observation, value } => write!(
                f,
                "residual_norms[{observation}] is {value}; a residual norm is at least 0, \
                 and +inf where the residual is not valid"
            ),
            Self::NoiseLevel { image: None, value } => write!(
                f,
                "the noise level sigma_px is {value}; it must be positive and finite"
            ),
            Self::NoiseLevel {
                image: Some(image),
                value,
            } => write!(
                f,
                "the noise level image_sigma_px[{image}] is {value}; it must be positive \
                 and finite"
            ),
            Self::Setting {
                setting,
                value,
                requirement,
            } => write!(f, "{setting} is {value}; it must be {requirement}"),
            Self::Cameras(e) => write!(f, "the cameras: {e}"),
        }
    }
}

impl std::error::Error for InclusionInputError {}

fn check_len(
    array: &'static str,
    len: usize,
    reference: &'static str,
    expected: usize,
) -> Result<(), InclusionInputError> {
    if len == expected {
        Ok(())
    } else {
        Err(InclusionInputError::Length {
            array,
            len,
            reference,
            expected,
        })
    }
}

/// The checks every step makes on the observation arrays and the
/// [`Inclusion`]: lengths, indexes and residual norms.
fn check_observations(
    residual_norms: &[f64],
    obs_img: &[u32],
    obs_pt: &[u32],
    inclusion: &Inclusion,
) -> Result<(), InclusionInputError> {
    let n_obs = obs_img.len();
    check_len("obs_pt", obs_pt.len(), "obs_img", n_obs)?;
    check_len("residual_norms", residual_norms.len(), "obs_img", n_obs)?;
    check_indexes(obs_img, obs_pt, inclusion)?;
    for (o, &r) in residual_norms.iter().enumerate() {
        if r.is_nan() || r < 0.0 {
            return Err(InclusionInputError::ResidualNorm {
                observation: o,
                value: r,
            });
        }
    }
    Ok(())
}

/// The checks of the observation arrays that read no residual: `obs_pt` and
/// `inclusion.observations` as long as `obs_img`, and every image and point
/// index in range of the [`Inclusion`].
fn check_indexes(
    obs_img: &[u32],
    obs_pt: &[u32],
    inclusion: &Inclusion,
) -> Result<(), InclusionInputError> {
    let n_obs = obs_img.len();
    check_len("obs_pt", obs_pt.len(), "obs_img", n_obs)?;
    check_len(
        "inclusion.observations",
        inclusion.observations.len(),
        "obs_img",
        n_obs,
    )?;
    let (n_img, n_pt) = (inclusion.images.len(), inclusion.points.len());
    for (o, (&i, &p)) in obs_img.iter().zip(obs_pt).enumerate() {
        if i as usize >= n_img {
            return Err(InclusionInputError::ImageIndex {
                observation: o,
                image: i,
                num_images: n_img,
            });
        }
        if p as usize >= n_pt {
            return Err(InclusionInputError::PointIndex {
                observation: o,
                point: p,
                num_points: n_pt,
            });
        }
    }
    Ok(())
}

/// Checks an optional mask's length.
fn check_mask(
    array: &'static str,
    mask: Option<&[bool]>,
    reference: &'static str,
    expected: usize,
) -> Result<(), InclusionInputError> {
    mask.map_or(Ok(()), |m| check_len(array, m.len(), reference, expected))
}

/// Checks a [`MedianNoise`] given to a step: one entry per image, and every
/// noise level positive and finite.
fn check_noise(noise: &MedianNoise, n_img: usize) -> Result<(), InclusionInputError> {
    check_len(
        "noise.image_sigma_px",
        noise.image_sigma_px.len(),
        "inclusion.images",
        n_img,
    )?;
    let bad = |v: f64| !(v > 0.0 && v.is_finite());
    if let Some(v) = noise.sigma_px.filter(|&v| bad(v)) {
        return Err(InclusionInputError::NoiseLevel {
            image: None,
            value: v,
        });
    }
    for (i, s) in noise.image_sigma_px.iter().enumerate() {
        if let Some(v) = s.filter(|&v| bad(v)) {
            return Err(InclusionInputError::NoiseLevel {
                image: Some(i),
                value: v,
            });
        }
    }
    Ok(())
}

/// A bound in units of σ: positive, `+∞` allowed (the test is off).
fn check_bound(setting: &'static str, value: f64) -> Result<(), InclusionInputError> {
    if value > 0.0 {
        Ok(())
    } else {
        Err(InclusionInputError::Setting {
            setting,
            value,
            requirement: "positive (+inf turns the test off)",
        })
    }
}

/// A re-admission bound: positive and at most the bound that sets aside, so
/// that what is re-admitted would not be set aside again at once.
fn check_readmit(setting: &'static str, value: f64, bound: f64) -> Result<(), InclusionInputError> {
    if value > 0.0 && value <= bound {
        Ok(())
    } else {
        Err(InclusionInputError::Setting {
            setting,
            value,
            requirement: "positive and at most the bound that sets aside",
        })
    }
}

/// `mask[i]`, `false` where there is no mask.
fn flag(mask: Option<&[bool]>, i: usize) -> bool {
    mask.is_some_and(|m| m[i])
}

/// The settings of [`median_noise`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MedianNoiseOptions {
    /// An image with fewer observations in the data than this reads the
    /// capture's σ rather than its own. The count is of every observation
    /// the caller has not excluded, of a point the caller has not excluded,
    /// set aside by the steps or not and whatever its residual, so that it
    /// says what the data holds rather than what the steps decided. 10 by
    /// default, measured: 5 to 50 gave the same answers.
    pub min_image_observations: usize,
}

impl Default for MedianNoiseOptions {
    fn default() -> Self {
        Self {
            min_image_observations: 10,
        }
    }
}

/// The noise the residuals measure, as [`median_noise`] estimates it.
#[derive(Clone, Debug, PartialEq)]
pub struct MedianNoise {
    /// The capture's per-axis σ, in pixels: the median residual norm over the
    /// included observations, with a valid residual, of fitting images and of
    /// points in the solve, divided by `√(2 ln 2)` and never under the
    /// keypoint resolution. `None` when there is no such observation. The
    /// image classes read it.
    pub sigma_px: Option<f64>,
    /// Per image, the σ the mismatch test and the track test read:
    /// `max(σ_image, σ)`, the same median over the image's own included
    /// observations floored at the capture's, or the capture's where the
    /// image has fewer than `min_image_observations` observations in the data
    /// or no included one with a valid residual. `None` exactly where
    /// `sigma_px` is.
    pub image_sigma_px: Vec<Option<f64>>,
    /// Per image, the included observations with a valid residual its own
    /// median was read over, whatever its class.
    pub image_observations: Vec<usize>,
    /// The observations `sigma_px` was measured over.
    pub observations: usize,
}

/// Estimates the noise the residuals measure: the capture's per-axis σ and
/// each image's.
///
/// The capture's σ is the median residual norm over the included observations
/// of fitting images and of points in the solve, as `inclusion` holds them,
/// divided by `√(2 ln 2)` ≈ 1.1774, the median norm of a two-dimensional
/// Gaussian residual of unit per-axis spread, and never under
/// `keypoint_resolution_px`. An observation with no valid residual (`+∞`) is
/// not noise and is not counted. The images and points the last pass left out
/// do not count, so a stuck image's residuals, a set-aside mismatch's and a
/// set-aside point's do not raise it. Observations of points at infinity count
/// as any other: their residuals are pixels.
///
/// An image's σ is the same median over its own included observations, of any
/// class, floored at the capture's. With fewer than
/// `options.min_image_observations` observations in the data, every
/// observation the caller has not excluded of a point the caller has not
/// excluded, set aside or not, or with no included observation that has a
/// valid residual, it is the capture's. The image classes
/// read the capture's σ, never an image's own: a median norm is 1.1774 times
/// the per-axis σ, so at least half of any image's residuals lie within about
/// 1.18 of its own σ, and a misplaced image, whose residuals are all large,
/// raises its own σ with them.
///
/// The medians come from [`crate::numeric`]. The call is linear in the
/// observations and takes no `Progress`.
///
/// # Errors
///
/// [`InclusionInputError`] for an array not as long as `obs_img`, an index
/// out of range, a residual norm that is negative or `NaN`, and a
/// `keypoint_resolution_px` that is not positive and finite.
pub fn median_noise(
    residual_norms: &[f64],
    obs_img: &[u32],
    obs_pt: &[u32],
    inclusion: &Inclusion,
    keypoint_resolution_px: f64,
    options: &MedianNoiseOptions,
) -> Result<MedianNoise, InclusionInputError> {
    check_observations(residual_norms, obs_img, obs_pt, inclusion)?;
    if !(keypoint_resolution_px > 0.0 && keypoint_resolution_px.is_finite()) {
        return Err(InclusionInputError::Setting {
            setting: "keypoint_resolution_px",
            value: keypoint_resolution_px,
            requirement: "positive and finite",
        });
    }
    let n_img = inclusion.images.len();
    // The observations a median reads: included, of a point in the solve,
    // with a valid residual.
    let counted =
        |o: usize| residual_norms[o].is_finite() && inclusion.solves(o, obs_pt[o] as usize);

    // Per image, the observations in the data, set aside or not, which
    // `min_image_observations` is compared with.
    let mut in_data = vec![0usize; n_img];
    for (o, (&i, &p)) in obs_img.iter().zip(obs_pt).enumerate() {
        if inclusion.in_data(o, p as usize) {
            in_data[i as usize] += 1;
        }
    }

    let mut capture = Vec::new();
    let mut image_observations = vec![0usize; n_img];
    for o in (0..obs_img.len()).filter(|&o| counted(o)) {
        let img = obs_img[o] as usize;
        image_observations[img] += 1;
        if inclusion.images[img] == ImageClass::Fitting {
            capture.push(residual_norms[o]);
        }
    }
    let observations = capture.len();
    let sigma_px = (!capture.is_empty()).then(|| {
        (median_in_place(&mut capture) / MEDIAN_NORM_PER_SIGMA).max(keypoint_resolution_px)
    });

    // Each image's residuals, gathered into one buffer by image so that each
    // image's median reads a slice of it.
    let mut starts = Vec::with_capacity(n_img + 1);
    starts.push(0usize);
    for &c in &image_observations {
        starts.push(starts[starts.len() - 1] + c);
    }
    let mut by_image = vec![0.0f64; starts[n_img]];
    let mut next = starts.clone();
    for o in (0..obs_img.len()).filter(|&o| counted(o)) {
        let img = obs_img[o] as usize;
        by_image[next[img]] = residual_norms[o];
        next[img] += 1;
    }
    let image_sigma_px = (0..n_img)
        .map(|i| {
            sigma_px.map(|sigma| {
                if image_observations[i] == 0 || in_data[i] < options.min_image_observations {
                    sigma
                } else {
                    let own = median_in_place(&mut by_image[starts[i]..starts[i + 1]])
                        / MEDIAN_NORM_PER_SIGMA;
                    own.max(sigma)
                }
            })
        })
        .collect();

    Ok(MedianNoise {
        sigma_px,
        image_sigma_px,
        image_observations,
        observations,
    })
}

/// The settings of [`classify_images`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ImageClassOptions {
    /// The inlier test, in units of the capture's σ: an observation whose
    /// residual norm is within `inlier_sigmas · σ` agrees with its point. 5
    /// by default, measured. Positive; `+∞` counts every valid residual as
    /// within.
    pub inlier_sigmas: f64,
    /// An image with enough observations whose share within the inlier test
    /// is under this is stuck. 0.5 by default, provisional: measured where an
    /// image was displaced, not where a camera model fails over part of the
    /// image. In `[0, leave_stuck_fraction]`.
    pub stuck_fraction: f64,
    /// A stuck image is fitting again only at or over this share, so that an
    /// image near `stuck_fraction` does not change class back and forth as a
    /// solve moves it a little. 0.6 by default, provisional: no capture
    /// measured left an image near the bound. In `[stuck_fraction, 1]`.
    pub leave_stuck_fraction: f64,
    /// An image with fewer observations of finite points in the data than
    /// this is unconstrained: every observation the caller has not excluded,
    /// of a point the caller has not excluded, set aside by the steps or not.
    /// 6 by default, provisional: twice the three observations that fix a
    /// pose exactly, so that a pose is over-determined. At least 1.
    pub min_observations: usize,
}

impl Default for ImageClassOptions {
    fn default() -> Self {
        Self {
            inlier_sigmas: 5.0,
            stuck_fraction: 0.5,
            leave_stuck_fraction: 0.6,
            min_observations: 6,
        }
    }
}

impl ImageClassOptions {
    /// The refusals of [`classify_images`]'s settings: an `inlier_sigmas` that
    /// is not positive, fractions outside
    /// `0 ≤ stuck_fraction ≤ leave_stuck_fraction ≤ 1`, and a
    /// `min_observations` of 0.
    fn check(&self) -> Result<(), InclusionInputError> {
        check_bound("inlier_sigmas", self.inlier_sigmas)?;
        let fraction = |setting, value: f64, low: f64, requirement| {
            if value >= low && value <= 1.0 {
                Ok(())
            } else {
                Err(InclusionInputError::Setting {
                    setting,
                    value,
                    requirement,
                })
            }
        };
        fraction("stuck_fraction", self.stuck_fraction, 0.0, "in [0, 1]")?;
        fraction(
            "leave_stuck_fraction",
            self.leave_stuck_fraction,
            self.stuck_fraction,
            "in [stuck_fraction, 1]",
        )?;
        if self.min_observations == 0 {
            return Err(InclusionInputError::Setting {
                setting: "min_observations",
                value: 0.0,
                requirement: "at least 1",
            });
        }
        Ok(())
    }
}

/// What [`classify_images`] found. The classes themselves are written to
/// [`Inclusion::images`].
#[derive(Clone, Debug, PartialEq)]
pub struct ImageClassification {
    /// Per image, its observations of finite points in the data, set aside
    /// or not: the count `min_observations` is compared with.
    pub observations_of_finite_points: Vec<usize>,
    /// Per image, the share of its included observations, of finite points
    /// and of points at infinity, whose residual is within
    /// `inlier_sigmas · σ` at the capture's σ. `NaN` where the image has no
    /// included observation or there is no capture σ.
    pub inlier_fraction: Vec<f64>,
    /// The images whose class this call changed, in index order.
    pub changed: Vec<usize>,
}

/// Classifies each image as fitting, stuck or unconstrained, and writes the
/// classes to `inclusion.images`.
///
/// An image is unconstrained when it has fewer than
/// `options.min_observations` observations of finite points in the data:
/// every observation the caller has not excluded, of a point the caller has
/// not excluded, whether the steps set it aside or not and whatever its
/// residual. No adjustment can place such an image, and an observation of a
/// point at infinity constrains its rotation but not its centre. It is not
/// stuck and is never resected by these steps. The count does not shrink with
/// the steps' own decisions, so an image that loses observations to the
/// mismatch or track test keeps its class by its data and its set-aside
/// observations can come back.
///
/// An image with enough is stuck when the share of its included observations
/// within `options.inlier_sigmas · σ`, at the capture's σ `noise.sigma_px`,
/// is under `options.stuck_fraction`; one the last call classed stuck stays
/// stuck until the share reaches `options.leave_stuck_fraction`. An image
/// whose observations in the data are all set aside has a share of 0 for the
/// test. Every other image is fitting. The share counts observations of
/// points at infinity as any other, and an observation with no valid residual
/// as outside the test, so an image turned until its points are behind it is
/// stuck rather than unconstrained.
///
/// The test reads the capture's σ, not the image's own, because an image's
/// own median cannot judge the image: a misplaced image raises its own σ with
/// its residuals and would never test as stuck. With no capture σ
/// (`noise.sigma_px` is `None`), no image is stuck: every image with enough
/// observations is fitting, and its share is `NaN`.
///
/// The call is linear in the observations and takes no `Progress`.
///
/// # Errors
///
/// [`InclusionInputError`] for an array not as long as what it is parallel
/// to (`point_at_infinity` to `inclusion.points`, `noise.image_sigma_px` to
/// `inclusion.images`), an index out of range, a residual norm that is
/// negative or `NaN`, a noise level that is not positive and finite, an
/// `inlier_sigmas` that is not positive, fractions outside
/// `0 ≤ stuck_fraction ≤ leave_stuck_fraction ≤ 1`, and a `min_observations`
/// of 0. Nothing is written on an error.
pub fn classify_images(
    residual_norms: &[f64],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>,
    noise: &MedianNoise,
    inclusion: &mut Inclusion,
    options: &ImageClassOptions,
) -> Result<ImageClassification, InclusionInputError> {
    check_observations(residual_norms, obs_img, obs_pt, inclusion)?;
    let (n_img, n_pt) = (inclusion.images.len(), inclusion.points.len());
    check_mask(
        "point_at_infinity",
        point_at_infinity,
        "inclusion.points",
        n_pt,
    )?;
    check_noise(noise, n_img)?;
    options.check()?;

    let bound = noise.sigma_px.map(|sigma| options.inlier_sigmas * sigma);
    let mut finite = vec![0usize; n_img];
    let mut total = vec![0usize; n_img];
    let mut within = vec![0usize; n_img];
    for (o, (&i, &p)) in obs_img.iter().zip(obs_pt).enumerate() {
        let (img, pt) = (i as usize, p as usize);
        if inclusion.in_data(o, pt) && !flag(point_at_infinity, pt) {
            finite[img] += 1;
        }
        if !inclusion.solves(o, pt) {
            continue;
        }
        total[img] += 1;
        let r = residual_norms[o];
        if bound.is_some_and(|b| r.is_finite() && r <= b) {
            within[img] += 1;
        }
    }

    let mut inlier_fraction = vec![f64::NAN; n_img];
    let mut changed = Vec::new();
    for img in 0..n_img {
        if bound.is_some() && total[img] > 0 {
            inlier_fraction[img] = within[img] as f64 / total[img] as f64;
        }
        let previous = inclusion.images[img];
        let class = if finite[img] < options.min_observations {
            ImageClass::Unconstrained
        } else if bound.is_none() {
            ImageClass::Fitting
        } else {
            let bar = if previous == ImageClass::Stuck {
                options.leave_stuck_fraction
            } else {
                options.stuck_fraction
            };
            // An image with observations in the data but none included, all
            // of them set aside, has nothing within the test: a share of 0.
            let share = if total[img] == 0 {
                0.0
            } else {
                inlier_fraction[img]
            };
            if share < bar {
                ImageClass::Stuck
            } else {
                ImageClass::Fitting
            }
        };
        if class != previous {
            changed.push(img);
            inclusion.images[img] = class;
        }
    }
    Ok(ImageClassification {
        observations_of_finite_points: finite,
        inlier_fraction,
        changed,
    })
}

/// The settings of [`decide_mismatches`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MismatchOptions {
    /// An included observation whose residual norm is over
    /// `set_aside_sigmas · max(σ_image, σ)` is set aside. 5 by default,
    /// measured. Positive; `+∞` sets nothing aside.
    pub set_aside_sigmas: f64,
    /// A set-aside observation whose residual norm is under
    /// `readmit_sigmas · max(σ_image, σ)` is re-admitted. The margin below
    /// `set_aside_sigmas` keeps an observation near the bound from changing
    /// side as a solve moves it a fraction of σ. 4 by default, measured: 3 to
    /// 5 gave the same answers. Positive and at most `set_aside_sigmas`.
    pub readmit_sigmas: f64,
}

impl Default for MismatchOptions {
    fn default() -> Self {
        Self {
            set_aside_sigmas: 5.0,
            readmit_sigmas: 4.0,
        }
    }
}

impl MismatchOptions {
    /// The refusals of [`decide_mismatches`]'s settings: a `set_aside_sigmas`
    /// that is not positive, and a `readmit_sigmas` that is not positive or is
    /// over it.
    fn check(&self) -> Result<(), InclusionInputError> {
        check_bound("set_aside_sigmas", self.set_aside_sigmas)?;
        check_readmit("readmit_sigmas", self.readmit_sigmas, self.set_aside_sigmas)
    }
}

/// What [`decide_mismatches`] changed, as observation indexes in index order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MismatchReport {
    /// The observations this call set aside.
    pub set_aside: Vec<usize>,
    /// The observations this call re-admitted.
    pub readmitted: Vec<usize>,
}

/// Sets aside the observations that do not fit an image and a point that
/// otherwise fit, and re-admits those that fit again.
///
/// An included observation is tested for setting aside only where its image
/// is fitting and its point is included, in `inclusion`: the image and the
/// point agree with their other observations, so an observation over
/// `options.set_aside_sigmas · max(σ_image, σ)` (`noise.image_sigma_px`) is
/// the odd one out, and is set aside as an [`ObservationInclusion::Mismatch`].
/// An observation with no valid residual is over every finite bound. An
/// included observation of a stuck or unconstrained image, or of a point that
/// is not included, stays included: a misplaced image keeps the observations
/// that would pull it back. Every set-aside observation is tested again on
/// every call, whatever its image's class and its point's state, at the
/// residual its point and image have then, and re-admitted under
/// `options.readmit_sigmas · max(σ_image, σ)`, so no class or state an image
/// or point passes through keeps an observation set aside once it fits. An
/// observation the caller excluded is never tested. A protected
/// observation is never set aside, and one found set aside as a mismatch is
/// re-admitted. Observations of points at infinity are tested as any other:
/// their residuals are pixels. With no capture σ, as after a solve's
/// degenerate exit, nothing is tested, and only the protected observations'
/// rule applies.
///
/// The call is linear in the observations and takes no `Progress`.
///
/// # Errors
///
/// [`InclusionInputError`] for an array not as long as what it is parallel
/// to, an index out of range, a residual norm that is negative or `NaN`, a
/// noise level that is not positive and finite, a `set_aside_sigmas` that is
/// not positive, and a `readmit_sigmas` that is not positive or is over
/// `set_aside_sigmas`. Nothing is written on an error.
pub fn decide_mismatches(
    residual_norms: &[f64],
    obs_img: &[u32],
    obs_pt: &[u32],
    protected: Option<&[bool]>,
    noise: &MedianNoise,
    inclusion: &mut Inclusion,
    options: &MismatchOptions,
) -> Result<MismatchReport, InclusionInputError> {
    check_observations(residual_norms, obs_img, obs_pt, inclusion)?;
    check_mask("protected", protected, "obs_img", obs_img.len())?;
    check_noise(noise, inclusion.images.len())?;
    options.check()?;

    let mut report = MismatchReport::default();
    for (o, (&i, &p)) in obs_img.iter().zip(obs_pt).enumerate() {
        let (img, pt) = (i as usize, p as usize);
        let state = inclusion.observations[o];
        if flag(protected, o) {
            if state == ObservationInclusion::Mismatch {
                inclusion.observations[o] = ObservationInclusion::Included;
                report.readmitted.push(o);
            }
            continue;
        }
        let Some(sigma) = noise.image_sigma_px[img] else {
            continue;
        };
        // Setting aside reads only fitting images and points in the solve;
        // re-admission reads every set-aside observation.
        let may_set_aside = inclusion.images[img] == ImageClass::Fitting
            && inclusion.points[pt] == PointInclusion::Included;
        let r = residual_norms[o];
        match state {
            ObservationInclusion::Included
                if may_set_aside && r > options.set_aside_sigmas * sigma =>
            {
                inclusion.observations[o] = ObservationInclusion::Mismatch;
                report.set_aside.push(o);
            }
            ObservationInclusion::Mismatch if r < options.readmit_sigmas * sigma => {
                inclusion.observations[o] = ObservationInclusion::Included;
                report.readmitted.push(o);
            }
            _ => {}
        }
    }
    Ok(report)
}

/// The settings of [`decide_tracks`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrackOptions {
    /// An included point with fewer consistent observations than this is set
    /// aside, and a set-aside point is re-admitted with this many. 2 by
    /// default, measured: one observation cannot corroborate a point.
    pub min_track: usize,
    /// An observation of a fitting image is consistent with its point within
    /// `inlier_sigmas · max(σ_image, σ)`. 5 by default, the image classes'
    /// inlier test, measured. Positive; `+∞` counts every valid residual.
    pub inlier_sigmas: f64,
    /// A set-aside point counts toward re-admission only the observations of
    /// fitting images under `readmit_sigmas · max(σ_image, σ)`, the margin of
    /// [`MismatchOptions::readmit_sigmas`]. 4 by default, measured with it.
    /// Positive and at most `inlier_sigmas`.
    pub readmit_sigmas: f64,
}

impl Default for TrackOptions {
    fn default() -> Self {
        Self {
            min_track: 2,
            inlier_sigmas: 5.0,
            readmit_sigmas: 4.0,
        }
    }
}

impl TrackOptions {
    /// The refusals of [`decide_tracks`]'s settings: an `inlier_sigmas` that is
    /// not positive, and a `readmit_sigmas` that is not positive or is over it.
    fn check(&self) -> Result<(), InclusionInputError> {
        check_bound("inlier_sigmas", self.inlier_sigmas)?;
        check_readmit("readmit_sigmas", self.readmit_sigmas, self.inlier_sigmas)
    }
}

/// What [`decide_tracks`] changed, as point indexes in index order.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackReport {
    /// The points this call set aside.
    pub set_aside: Vec<usize>,
    /// The points this call re-admitted.
    pub readmitted: Vec<usize>,
}

/// Sets aside the points too few of whose observations are consistent with
/// them, and re-admits those with enough again.
///
/// A point's consistent observations are its included ones with a valid
/// residual that are within `options.inlier_sigmas · max(σ_image, σ)`
/// (`noise.image_sigma_px`) where the image is fitting. An observation of a
/// stuck or unconstrained image is not judged and counts as consistent, as
/// the mismatch test leaves it in: its residual says the pose is wrong, not
/// the point. An included point with fewer than `options.min_track`
/// consistent observations is set aside as a
/// [`PointInclusion::Inconsistent`], with its observations. A set-aside point
/// is tested again on every call, whatever its images' classes, at the
/// residuals it has then, and re-admitted when `options.min_track` of its
/// observations are consistent under the narrower
/// `options.readmit_sigmas · max(σ_image, σ)`. A point the
/// caller excluded is never tested. A protected observation, where it is
/// included, counts as consistent whatever its residual, and its point is
/// never set aside, since setting the point aside would set the protected
/// observation aside with it; a point that holds one and was set aside is
/// re-admitted. A point `constrained` marks, one whose position or distance
/// the caller owns (a held or ranged point of the solve's
/// [`PointConstraints`]), is never set aside either,
/// and one that was set aside is re-admitted: the caller placed it, so its
/// track's fit is not the test's to judge, while its observations are still
/// tested one by one by the mismatch test. Points at infinity are tested as
/// any other: their residuals are pixels. With no capture σ, as after a
/// solve's degenerate exit, whose residuals are all `+∞`, nothing is tested:
/// only a set-aside point holding an included protected observation, or
/// constrained, is re-admitted.
///
/// The call is linear in the observations and takes no `Progress`.
///
/// # Errors
///
/// [`InclusionInputError`] for an array not as long as what it is parallel
/// to, an index out of range, a residual norm that is negative or `NaN`, a
/// noise level that is not positive and finite, an `inlier_sigmas` that is
/// not positive, and a `readmit_sigmas` that is not positive or is over
/// `inlier_sigmas`, and a `protected` or `constrained` mask not as long as the
/// observations or the points. Nothing is written on an error.
#[allow(clippy::too_many_arguments)]
pub fn decide_tracks(
    residual_norms: &[f64],
    obs_img: &[u32],
    obs_pt: &[u32],
    protected: Option<&[bool]>,
    constrained: Option<&[bool]>,
    noise: &MedianNoise,
    inclusion: &mut Inclusion,
    options: &TrackOptions,
) -> Result<TrackReport, InclusionInputError> {
    check_observations(residual_norms, obs_img, obs_pt, inclusion)?;
    check_mask("protected", protected, "obs_img", obs_img.len())?;
    check_mask("constrained", constrained, "points", inclusion.points.len())?;
    check_noise(noise, inclusion.images.len())?;
    options.check()?;

    let n_pt = inclusion.points.len();
    // Per point: consistent observations at the inlier bound, at the
    // re-admission bound, and whether an included one is protected.
    let mut within = vec![0usize; n_pt];
    let mut within_readmit = vec![0usize; n_pt];
    let mut has_protected = vec![false; n_pt];
    for (o, (&i, &p)) in obs_img.iter().zip(obs_pt).enumerate() {
        let (img, pt) = (i as usize, p as usize);
        if inclusion.observations[o] != ObservationInclusion::Included {
            continue;
        }
        if flag(protected, o) {
            has_protected[pt] = true;
            within[pt] += 1;
            within_readmit[pt] += 1;
            continue;
        }
        let r = residual_norms[o];
        if !r.is_finite() {
            continue;
        }
        let judged = if inclusion.images[img] == ImageClass::Fitting {
            noise.image_sigma_px[img]
        } else {
            None
        };
        match judged {
            None => {
                within[pt] += 1;
                within_readmit[pt] += 1;
            }
            Some(sigma) => {
                if r <= options.inlier_sigmas * sigma {
                    within[pt] += 1;
                }
                if r < options.readmit_sigmas * sigma {
                    within_readmit[pt] += 1;
                }
            }
        }
    }

    // With no capture σ nothing is judged, and only the protected
    // observations' rule applies.
    let tested = noise.sigma_px.is_some();
    let mut report = TrackReport::default();
    for pt in 0..n_pt {
        // A constrained point is exempt as a point holding a protected
        // observation is.
        if flag(constrained, pt) {
            has_protected[pt] = true;
        }
        match inclusion.points[pt] {
            PointInclusion::Included
                if tested && !has_protected[pt] && within[pt] < options.min_track =>
            {
                inclusion.points[pt] = PointInclusion::Inconsistent;
                report.set_aside.push(pt);
            }
            PointInclusion::Inconsistent
                if has_protected[pt] || (tested && within_readmit[pt] >= options.min_track) =>
            {
                inclusion.points[pt] = PointInclusion::Included;
                report.readmitted.push(pt);
            }
            _ => {}
        }
    }
    Ok(report)
}
