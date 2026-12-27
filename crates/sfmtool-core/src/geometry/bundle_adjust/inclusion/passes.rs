// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The adjustment in passes: the plain solve and the decision steps run in
//! turn until the decisions settle. Each pass resects the images the last one
//! found stuck, re-triangulates the points it set aside, solves over the
//! observations the inclusion gives, then measures the noise at the solve's
//! residuals, classifies the images and tests the mismatches and the tracks.
//! The passes settle once a pass that read the last loss scale changes little
//! and σ has stopped falling. The design is
//! `specs/core/geometry/bundle-adjustment.md` § "The passes".

use std::borrow::Cow;

use nalgebra::{UnitQuaternion, Vector3};

use super::super::{
    camera_centre, check_inputs, check_length, reestimate_points, residual_norms_depths, BaCameras,
    BaInputError, BundleAdjustment, Constraints, FreePointPolicy, ImagePriorOptions,
    PointConstraint, PointConstraints, RoundEnd, INVALID_RESIDUAL,
};
use super::resection::{fit_set_aside_poses, resect_stuck_images_except, SetAsidePoseReport};
use super::{
    bundle_adjust_solve, check_len, classify_images, decide_mismatches, decide_tracks,
    median_noise, BundleSolveOptions, ImageClass, ImageClassOptions, Inclusion,
    InclusionInputError, MedianNoise, MedianNoiseOptions, MismatchOptions, ObservationInclusion,
    PointInclusion, StuckResection, StuckResectionOptions, TrackOptions,
};
use crate::analysis::reprojection_noise::camera_keypoint_resolution_px;
use crate::camera::intrinsics::{ImageIntrinsicsList, IntrinsicAdjustment};
use crate::numeric::quantile_in_place;
use crate::progress::Progress;
use crate::progress_info;
use crate::reconstruction::triangulation::points::{
    triangulate_points_through_cameras, ConsensusOptions, FewObservations, ObservationSet,
    PointDistance, PointFit, PointRules, PointVerdict,
};
use crate::CameraIntrinsics;

#[cfg(test)]
mod tests;

/// The default loss scales of the passes' solves, in units of the noise level:
/// the first pass's, the second's, and every later pass's: 5, 2 and 1 px at a
/// noise level of 1/8 px, the loss scales the adjustment ran at before the
/// passes. Measured: no other sequence tried moved the worst rotation error
/// by more than about 0.05° (`specs/core/geometry/bundle-adjustment-measurements.md` § "The passes'
/// defaults").
pub const DEFAULT_PASS_LOSS_SCALE_SIGMAS: [f64; 3] = [40.0, 16.0, 8.0];

/// The most rounds the consensus start runs, each at a bound read in the σ
/// the round before it left. Measured: from starts at σ 8 to 210 px the
/// second or third round read σ within a few times the noise, and the fourth
/// was sometimes still falling, which the passes' own solves then finished
/// (`specs/core/geometry/bundle-adjustment-measurements.md` § "The consensus
/// start on the passes").
pub const CONSENSUS_START_MAX_ROUNDS: usize = 4;

/// The share of the residual norms below the one the consensus start reads
/// its second noise level at: the lower quartile. Each round's bound is read
/// in the lower of the median's σ and this quartile's, so a start where more
/// than half the residuals come from mismatches, and the median reads them,
/// still has a bound set by the residuals that are noise. Measured against
/// the median alone and the lowest tenth
/// (`specs/core/geometry/bundle-adjustment-measurements.md` § "The consensus
/// start's bound from the lower quartile").
pub const CONSENSUS_START_QUANTILE: f64 = 0.25;

/// The settings of [`bundle_adjust_in_passes`]: each pass's solve, the
/// decision steps' own settings, and when the passes stop.
#[derive(Clone, Debug)]
pub struct AdjustmentPassesOptions {
    /// The soft-L1 loss scale of each pass's solve, in units of the noise
    /// level the solve is read in ([`BundleSolveOptions::loss_scale_sigmas`]):
    /// the first pass reads the first entry, and each pass after the last
    /// entry reads the last. [`DEFAULT_PASS_LOSS_SCALE_SIGMAS`] by default,
    /// measured. At least one entry, each positive and finite.
    pub loss_scale_sigmas: Vec<f64>,
    /// Each solve's guard ([`BundleSolveOptions::guard_sigmas`]): an included
    /// observation whose residual at the solve's start is at or over this
    /// many noise levels is left out of that solve. 20 by default, measured.
    /// Positive; `f64::INFINITY` is no guard.
    pub guard_sigmas: f64,
    /// Each solve's iteration budget, 60 by default.
    pub max_iters: usize,
    /// Each solve's degenerate exit, 12 by default.
    pub min_obs: usize,
    /// The noise estimate's settings.
    pub noise: MedianNoiseOptions,
    /// The image classes' settings.
    pub classes: ImageClassOptions,
    /// The resection of stuck images' settings.
    pub resection: StuckResectionOptions,
    /// The mismatch test's settings.
    pub mismatch: MismatchOptions,
    /// The least the mismatch test's and the track test's bounds may be in an
    /// image, as a share of the larger dimension of the image's camera: an
    /// observation is set aside only over the larger of this many pixels and
    /// `mismatch.set_aside_sigmas · max(σ_image, σ)`, and counts as consistent
    /// with its point within the larger of it and `tracks.inlier_sigmas`
    /// times the same σ. The re-admission bounds rise in the same proportion.
    /// 0 by default, no floor. For a caller whose reconstruction is still
    /// partial, whose σ, read over the images that already fit, understates
    /// how far the good observations of the others are off. It is a share of
    /// the image rather than a count of pixels so that the decisions do not
    /// depend on the resolution of the capture, and each image's own, so a
    /// solve may mix sizes. The consensus start does not read it. In
    /// `[0, 1]`.
    pub set_aside_floor_fraction: f64,
    /// The track test's settings. Its `min_track` is also the count of
    /// observations under the mismatch bound a set-aside point's
    /// re-triangulation needs to change its representation.
    pub tracks: TrackOptions,
    /// The most passes that run. 8 by default, measured: passes that settle
    /// take at most 5 on the captures measured. At least 1.
    pub max_passes: usize,
    /// A pass whose decisions change no more than this share of the
    /// observations in the data, as members of the next solve's set, and that
    /// resected no image and classed no image newly stuck, settles the
    /// passes, if it also read the last entry of `loss_scale_sigmas` and σ
    /// fell by no more than `settled_sigma_fall` in it. 0.003 by default,
    /// measured: it settles one or two passes sooner than 0.001 with the same
    /// poses, where a share of 0 does not settle on some captures before the
    /// pass limit. In `[0, 1]`; 0 settles only when nothing changed.
    pub settled_fraction: f64,
    /// A pass over whose solve σ fell by more than this share of the σ the
    /// solve was read in does not settle the passes: a solve that ends with
    /// σ still falling has not yet reached the noise, however few decisions
    /// it changed. 0.1 by default, measured. In `[0, 1]`; 1 lets σ fall by
    /// any amount. The consensus start reads it too: a round over which σ
    /// fell by more than this share is followed by another.
    pub settled_sigma_fall: f64,
    /// Whether the passes begin with the consensus start
    /// ([`ConsensusStart`]): every free point in the solve is placed again by
    /// the consensus fit at a bound of `mismatch.set_aside_sigmas` times the
    /// lower of σ and the σ the residuals' lower quartile reads, and the
    /// observations it names as disagreeing and the points it finds no
    /// consensus for are set aside before the first solve, where that lowers
    /// σ. On by default, measured.
    pub consensus_start: bool,
    /// Whether the passes end by fitting a pose to each fitting image's
    /// set-aside observations and reporting it
    /// ([`AdjustmentPasses::set_aside_poses`]). It moves nothing. On by
    /// default; a caller that does not read the report can turn it off to
    /// save its resections.
    pub set_aside_poses: bool,
}

impl Default for AdjustmentPassesOptions {
    fn default() -> Self {
        Self {
            loss_scale_sigmas: DEFAULT_PASS_LOSS_SCALE_SIGMAS.to_vec(),
            guard_sigmas: 20.0,
            max_iters: 60,
            min_obs: 12,
            noise: MedianNoiseOptions::default(),
            classes: ImageClassOptions::default(),
            resection: StuckResectionOptions::default(),
            mismatch: MismatchOptions::default(),
            set_aside_floor_fraction: 0.0,
            tracks: TrackOptions::default(),
            max_passes: 8,
            settled_fraction: 0.003,
            settled_sigma_fall: 0.1,
            consensus_start: true,
            set_aside_poses: true,
        }
    }
}

impl AdjustmentPassesOptions {
    /// The plain solve's settings for pass `pass`, counted from 0: its entry
    /// of `loss_scale_sigmas`, or the last, with the guard, the iteration
    /// budget and the degenerate exit.
    pub fn solve_options(&self, pass: usize) -> BundleSolveOptions {
        let loss = self
            .loss_scale_sigmas
            .get(pass)
            .or(self.loss_scale_sigmas.last())
            .copied()
            .unwrap_or(f64::NAN);
        BundleSolveOptions {
            loss_scale_sigmas: loss,
            guard_sigmas: self.guard_sigmas,
            max_iters: self.max_iters,
            min_obs: self.min_obs,
        }
    }

    /// Every refusal of the settings, the ones [`bundle_adjust_in_passes`]
    /// makes before anything moves, for a caller that checks them before it
    /// starts the work that leads up to the passes.
    pub fn check(&self) -> Result<(), AdjustmentPassesError> {
        if self.loss_scale_sigmas.is_empty() {
            return Err(AdjustmentPassesError::Setting {
                setting: "loss_scale_sigmas",
                value: 0.0,
                requirement: "at least one entry",
            });
        }
        for &value in &self.loss_scale_sigmas {
            if !(value > 0.0 && value.is_finite()) {
                return Err(BaInputError::SolveSetting {
                    setting: "loss_scale_sigmas",
                    value,
                }
                .into());
            }
        }
        if self.guard_sigmas.is_nan() || self.guard_sigmas <= 0.0 {
            return Err(BaInputError::GuardSigmas {
                guard_sigmas: self.guard_sigmas,
            }
            .into());
        }
        if self.max_passes == 0 {
            return Err(AdjustmentPassesError::Setting {
                setting: "max_passes",
                value: 0.0,
                requirement: "at least 1",
            });
        }
        if !(0.0..=1.0).contains(&self.set_aside_floor_fraction) {
            return Err(AdjustmentPassesError::Setting {
                setting: "set_aside_floor_fraction",
                value: self.set_aside_floor_fraction,
                requirement: "in [0, 1]",
            });
        }
        if !(0.0..=1.0).contains(&self.settled_fraction) {
            return Err(AdjustmentPassesError::Setting {
                setting: "settled_fraction",
                value: self.settled_fraction,
                requirement: "in [0, 1]",
            });
        }
        if !(0.0..=1.0).contains(&self.settled_sigma_fall) {
            return Err(AdjustmentPassesError::Setting {
                setting: "settled_sigma_fall",
                value: self.settled_sigma_fall,
                requirement: "in [0, 1]",
            });
        }
        self.classes.check()?;
        self.resection.check()?;
        self.mismatch.check()?;
        self.tracks.check()?;
        Ok(())
    }
}

/// How the passes ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassesEnd {
    /// A pass that read the last entry of `loss_scale_sigmas` resected no
    /// image, classed no image newly stuck, changed no more than
    /// `settled_fraction` of the observations in the data, and saw σ fall by
    /// no more than `settled_sigma_fall`.
    Settled,
    /// `max_passes` passes ran without settling.
    PassLimit,
    /// Cancelled through the `Progress`.
    Stopped,
    /// A solve took its degenerate exit, or a pass found no residual to
    /// measure the noise of its solve's set over, so no further pass could
    /// decide anything.
    Degenerate,
}

/// What one pass did, in the order it did it. The lists are what a person
/// editing a solve reads: the observations and points set aside and
/// re-admitted, and the images stuck and unconstrained, by index.
#[derive(Clone, Debug, PartialEq)]
pub struct PassReport {
    /// The resection of the images the inclusion classed stuck when the pass
    /// began, one entry per such image but those in `not_resected_again`.
    pub resected: Vec<StuckResection>,
    /// The images classed stuck when the pass began that it did not resect:
    /// an earlier pass kept a new pose for each, and the solve that followed
    /// left it stuck.
    pub not_resected_again: Vec<usize>,
    /// The set-aside points the pass re-triangulated before its solve whose
    /// row or representation changed.
    pub retriangulated: Vec<usize>,
    /// The capture's σ the solve's loss scale and guard were read in, px:
    /// measured at the pass's start over the observations the solve was
    /// given.
    pub solve_sigma_px: f64,
    /// The solve's loss scale, in units of `solve_sigma_px`.
    pub loss_scale_sigmas: f64,
    /// The observations given to the solve: included, of an included point.
    pub observations: usize,
    /// The observations the solve ran over: those given, less the guard's
    /// and those with no valid residual. 0 where it ran no round.
    pub solved_over: usize,
    /// The cost the solve's damping ladder compared before its first
    /// iteration and at its end, px², at the solve's own loss scale (the
    /// kernel's `COST_VALUE`): its first round's
    /// [`RoundReport::start_cost`](crate::geometry::RoundReport::start_cost)
    /// and its last round's
    /// [`RoundReport::cost`](crate::geometry::RoundReport::cost). `None` where
    /// it ran no round.
    pub start_cost: Option<f64>,
    /// See `start_cost`.
    pub cost: Option<f64>,
    /// How the solve's last round ended; `None` where it ran no round.
    pub round_end: Option<RoundEnd>,
    /// The largest change of an image's rotation over the pass, the
    /// resection's included, in degrees.
    pub largest_rotation_deg: f64,
    /// The capture's σ the decision steps read, px, at the solve's residuals.
    /// `None` where the steps did not run, after a cancelled solve or a
    /// degenerate one, and the lists below are then empty.
    pub sigma_px: Option<f64>,
    /// The images whose class the pass changed.
    pub classes_changed: Vec<usize>,
    /// The images classed stuck when the pass ended.
    pub stuck: Vec<usize>,
    /// The images classed unconstrained when the pass ended.
    pub unconstrained: Vec<usize>,
    /// The observations the mismatch test set aside.
    pub set_aside: Vec<usize>,
    /// The observations the mismatch test re-admitted.
    pub readmitted: Vec<usize>,
    /// The points the track test set aside.
    pub points_set_aside: Vec<usize>,
    /// The points the track test re-admitted.
    pub points_readmitted: Vec<usize>,
    /// The share of the observations in the data whose membership of the
    /// solve's set the pass's decisions changed.
    pub changed_fraction: f64,
}

/// What the consensus start did before the first pass
/// ([`AdjustmentPassesOptions::consensus_start`]).
///
/// Each round places every free point in the solve again by the consensus fit
/// at a bound of `mismatch.set_aside_sigmas` times the σ the round before it
/// left, the first at the start's σ, or times the σ read at the lower
/// quartile of the same residuals ([`CONSENSUS_START_QUANTILE`]) where that is
/// lower, and sets aside what the fit names. A round is kept where it lowers
/// σ, and is followed by another while σ falls by more than
/// `settled_sigma_fall`; a round that does not lower σ is dropped and ends
/// the start, so a start none lowers is left as it was.
#[derive(Clone, Debug, PartialEq)]
pub struct ConsensusStart {
    /// The capture's σ at the caller's start, px, over the caller's
    /// inclusion: the σ the first round's bound was read in, or the lower
    /// quartile's σ where that was lower.
    pub start_sigma_px: f64,
    /// Each round's bound, px, in the order they ran; the last may be a round
    /// that was dropped.
    pub bounds_px: Vec<f64>,
    /// The capture's σ at the state the last kept round left, px; `None`
    /// where no round was kept and nothing changed.
    pub sigma_px: Option<f64>,
    /// The points the kept round placed again, whose row or representation
    /// changed.
    pub placed: Vec<usize>,
    /// The observations the kept round set aside as disagreeing with their
    /// point's consensus, as [`ObservationInclusion::Mismatch`].
    pub set_aside: Vec<usize>,
    /// The points the kept round found no consensus for, set aside as
    /// [`PointInclusion::Inconsistent`].
    pub points_set_aside: Vec<usize>,
}

/// What [`bundle_adjust_in_passes`] returns besides the state it moves in
/// place.
#[derive(Clone, Debug)]
pub struct AdjustmentPasses {
    /// What the consensus start did; `None` where it was off, the start had
    /// no σ, `mismatch.set_aside_sigmas` was infinite, or the call was
    /// cancelled before it.
    pub consensus_start: Option<ConsensusStart>,
    /// The last pass's solve, whose residual norms, cameras, image
    /// adjustments and point representations are those of the state
    /// returned, its residual norms all `+∞` after a degenerate exit, as the
    /// solve reports them there. `None` where no solve ran: the call was
    /// cancelled before the first, or the start had no residual to measure the
    /// first solve's noise level over.
    pub solve: Option<BundleAdjustment>,
    /// The decisions as the last pass left them.
    pub inclusion: Inclusion,
    /// One report per pass that ran.
    pub passes: Vec<PassReport>,
    /// How the passes ended.
    pub end: PassesEnd,
    /// The radial correction moved into each camera's spline, summed over
    /// every pass's solve ([`BundleAdjustment::moved_radial_bspline`] of
    /// each), one entry per camera, `[0, 0]` for a camera none moved. An image
    /// of the camera that was not in the passes keeps its spline by taking
    /// this off its own correction.
    pub moved_radial_bspline: Vec<[f64; 2]>,
    /// For each image classed fitting when the passes ended with an
    /// observation set aside as a mismatch, the pose its set-aside
    /// observations agree on, in image order. A misplaced camera shows here:
    /// the passes read σ from the observations that fit, so where an image
    /// is misplaced against the established points they set aside the
    /// observations that show it, and those agree on the image's other pose,
    /// where mismatches scattered over the frame agree on none. Empty where
    /// `set_aside_poses` is off, the passes ended stopped or degenerate, or
    /// the last pass had no σ.
    pub set_aside_poses: Vec<SetAsidePoseReport>,
}

/// Why [`bundle_adjust_in_passes`] refused its input.
#[derive(Clone, Debug, PartialEq)]
pub enum AdjustmentPassesError {
    /// The plain solve's refusal: an array, index or camera it cannot read, or
    /// a loss scale or guard out of range.
    Solve(BaInputError),
    /// A decision step's refusal: an [`Inclusion`] that does not describe the
    /// observations, points and images, or a step's setting out of range.
    Inclusion(InclusionInputError),
    /// A setting of the passes themselves out of the range `requirement`
    /// states.
    Setting {
        setting: &'static str,
        value: f64,
        requirement: &'static str,
    },
}

impl std::fmt::Display for AdjustmentPassesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Solve(e) => e.fmt(f),
            Self::Inclusion(e) => e.fmt(f),
            Self::Setting {
                setting,
                value,
                requirement,
            } => write!(f, "{setting} is {value}; it must be {requirement}"),
        }
    }
}

impl std::error::Error for AdjustmentPassesError {}

impl From<BaInputError> for AdjustmentPassesError {
    fn from(e: BaInputError) -> Self {
        Self::Solve(e)
    }
}

impl From<InclusionInputError> for AdjustmentPassesError {
    fn from(e: InclusionInputError) -> Self {
        Self::Inclusion(e)
    }
}

/// A bundle adjustment in passes: the plain solve, and between solves the
/// decision steps, until the decisions settle.
///
/// With `options.consensus_start` on, the default, the passes begin with the
/// consensus start ([`ConsensusStart`]): every point in the solve but a held
/// one is placed again by the consensus fit at the mismatch bound, read in
/// rounds from the start's σ down, or from its lower quartile's where that is
/// lower, and the observations it names as disagreeing and the free points it
/// finds no consensus for are set aside, where that lowers σ. A ranged point
/// keeps its distance, an image most of whose observations disagree keeps
/// them, and a point holding an included protected observation is not read.
///
/// Each pass, counted from 0 as `k`:
///
/// 1. measures σ ([`median_noise`]) at the residuals the state has, the
///    start's on the first pass and the last solve's after it, over the
///    observations the solve is about to be given;
/// 2. resects ([`resect_stuck_images`](super::resect_stuck_images)) the
///    images `inclusion` classes stuck, at that σ, but not one for which an
///    earlier pass kept a pose that the solve after it did not free;
/// 3. re-triangulates each point set aside as
///    [`PointInclusion::Inconsistent`] from its observations in the data in
///    fitting images, the set-aside ones among them, at the current poses,
///    keeping the new row only where it is finite. No point in the solve is
///    moved;
/// 4. solves ([`bundle_adjust_solve`]) over the observations `inclusion`
///    gives, at a loss scale of `options.loss_scale_sigmas[k] · σ` (the last
///    entry past the end) and a guard of `options.guard_sigmas · σ`, which
///    the observations `guard_spared` marks pass;
/// 5. measures σ again at the solve's residuals, classifies the images
///    ([`classify_images`]), and tests the mismatches ([`decide_mismatches`])
///    and the tracks ([`decide_tracks`]), which never sets aside a held or
///    ranged point of `constraints`.
///
/// The decisions of step 5 move nothing; the resection and the
/// re-triangulation, which do, come before the solve, so the state returned
/// is always the last solve's. The passes settle after a pass that read the
/// last entry of `options.loss_scale_sigmas`, over whose solve σ fell by no
/// more than `options.settled_sigma_fall` of the σ it was read in, that
/// resected no image, classed no image newly stuck, which the next pass would
/// resect, and changed no more than `options.settled_fraction` of the
/// observations in the data as members of the solve's set; they stop at
/// `options.max_passes` otherwise. An image whose kept pose the next solve
/// left stuck is not resected again until a pass classes it fitting or
/// unconstrained: a second pose found from the same points would be fitted
/// to the same observations. A solve's degenerate exit, or a pass that
/// finds no residual to measure σ over, ends them as
/// [`PassesEnd::Degenerate`].
///
/// With `options.set_aside_poses` on, the default, settled passes and passes
/// that reached the limit end by fitting a pose to each fitting image's
/// set-aside observations ([`AdjustmentPasses::set_aside_poses`]), which
/// moves nothing; a cancel during that fit ends the call
/// [`PassesEnd::Stopped`].
///
/// The arguments are the plain solve's, which every pass passes on, with the
/// cameras, image adjustments and point representations each solve returns
/// carried to the next. `guard_spared` is read by each solve's guard alone:
/// no step reads it, so a spared observation is tested, set aside and
/// re-admitted as any other. A residual norm that is `NaN`, as a `NaN` pixel
/// gives, is read as `+∞` by the steps. Points at infinity take part in every
/// step.
///
/// `progress` carries one phase per pass, "pass", over an even share of the
/// range per pass up to `max_passes`, with the resection's phase, a
/// "re-triangulate set-aside points" phase, the solve's round and a "decide
/// inclusion" phase inside it, a count of the passes run and a message per
/// pass. A cancel is read before each pass, by the resection before each
/// image, before the re-triangulation, and by the solve where it polls; a
/// cancelled pass still calls its solve, which returns at once with the
/// residuals of the state reached, and skips its decisions. The call then
/// returns that state with [`PassesEnd::Stopped`].
///
/// # Errors
///
/// [`AdjustmentPassesError::Solve`] for the plain solve's refusals, a
/// `guard_spared` not as long as the observations, and a loss scale, a guard
/// or a bound of `image_prior` out of range,
/// [`AdjustmentPassesError::Inclusion`] for an `inclusion` not as long as the
/// observations, points and images and for a step's setting out of range, and [`AdjustmentPassesError::Setting`] for an
/// empty `loss_scale_sigmas`, a `max_passes` of 0, and a `settled_fraction`
/// or `settled_sigma_fall` outside `[0, 1]`. All are found before anything
/// moves. A step's refusal
/// later, which those checks rule out, would be returned the same way with
/// the state where the passes reached.
#[allow(clippy::too_many_arguments)]
pub fn bundle_adjust_in_passes(
    cameras: &BaCameras<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    points: &mut [[f64; 3]],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>,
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
    inclusion: Inclusion,
    options: &AdjustmentPassesOptions,
    progress: &Progress<'_>,
) -> Result<AdjustmentPasses, AdjustmentPassesError> {
    let (n_img, n_pt, n_obs) = (quats.len(), points.len(), obs_img.len());
    let (cons, mut is_dir) = check_inputs(
        cameras,
        n_img,
        trans.len(),
        n_pt,
        uv,
        obs_img,
        obs_pt,
        point_at_infinity,
        constraints,
        protected,
        opt_image_rolling_shutter,
    )?;
    if let Some(mask) = guard_spared {
        check_length("guard_spared", mask.len(), "obs_img", n_obs)?;
    }
    check_len(
        "inclusion.observations",
        inclusion.observations.len(),
        "obs_img",
        n_obs,
    )?;
    check_len("inclusion.points", inclusion.points.len(), "points", n_pt)?;
    check_len("inclusion.images", inclusion.images.len(), "quats", n_img)?;
    options.check()?;
    if let Some(prior) = image_prior {
        prior.check()?;
    }
    // An all-`false` protection mask is exactly no mask, as in the solve.
    let protected = protected.filter(|m| m.iter().any(|&b| b));
    // The points whose position or distance the caller owns, held or ranged:
    // the track test never sets one aside.
    let constrained: Option<Vec<bool>> = (cons.any_held || cons.any_ranged).then(|| {
        cons.constraint
            .iter()
            .map(|&c| c != PointConstraint::Free)
            .collect()
    });
    let resolution = cameras
        .cameras
        .iter()
        .map(camera_keypoint_resolution_px)
        .fold(f64::from(f32::EPSILON), f64::max);
    let image_camera: &[u32] = &cameras.image_camera;
    let scanlines = cameras.rolling_shutter_scanlines.unwrap_or_default();
    // The set-aside floor of each image, px.
    let set_aside_floor_px: Vec<f64> = image_camera
        .iter()
        .map(|&c| {
            let camera = &cameras.cameras[c as usize];
            options.set_aside_floor_fraction * f64::from(camera.width.max(camera.height))
        })
        .collect();

    let mut inclusion = inclusion;
    // The observations in the data, which no step changes: the denominator of
    // a pass's changed share.
    let in_data = (0..n_obs)
        .filter(|&o| inclusion.in_data(o, obs_pt[o] as usize))
        .count();
    // The state each pass carries to the next besides the poses and points:
    // the cameras and image adjustments the last solve returned, and the
    // representation of every point.
    let mut cams_now: Vec<CameraIntrinsics> = cameras.cameras.to_vec();
    let mut adj_now: Option<Vec<IntrinsicAdjustment>> =
        cameras.image_adjustments.as_deref().map(<[_]>::to_vec);
    let mut residuals = residuals_at(
        &cams_now,
        image_camera,
        adj_now.as_deref(),
        scanlines,
        quats,
        trans,
        points,
        &is_dir,
        uv,
        obs_img,
        obs_pt,
    );

    // The consensus start, before the first pass, and the fit of the poses
    // set-aside observations agree on, after the last, each over a share of
    // the range only where it runs.
    let consensus_share = if options.consensus_start { 0.05 } else { 0.0 };
    let poses_share = if options.set_aside_poses { 0.02 } else { 0.0 };
    let [p_consensus, p_passes, p_poses] = progress.split([
        consensus_share,
        1.0 - consensus_share - poses_share,
        poses_share,
    ]);
    let consensus_start = if options.consensus_start && !progress.is_cancelled() {
        let intrinsics = ImageIntrinsicsList::new(
            &cams_now,
            image_camera,
            adj_now.as_deref().unwrap_or_default(),
            scanlines,
        );
        let start = run_consensus_start(
            &intrinsics,
            quats,
            trans,
            points,
            &mut is_dir,
            uv,
            obs_img,
            obs_pt,
            &cons,
            protected,
            free_points.cross,
            &mut inclusion,
            &mut residuals,
            resolution,
            options,
            &p_consensus,
        )?;
        if let Some(c) = &start {
            progress_info!(
                progress,
                "consensus start: noise {:.3} px at the start, {} after {} rounds; {} points \
                 placed again, {} observations and {} points set aside",
                c.start_sigma_px,
                c.sigma_px
                    .map_or_else(|| "unchanged".to_string(), |s| format!("{s:.3} px")),
                c.bounds_px.len(),
                c.placed.len(),
                c.set_aside.len(),
                c.points_set_aside.len(),
            );
        }
        start
    } else {
        None
    };

    // Per image, whether a pose the resection kept for it was followed by a
    // solve that left it stuck: it is not resected again while it stays so.
    let mut not_freed = vec![false; n_img];
    let mut last: Option<BundleAdjustment> = None;
    let mut moved_radial = vec![[0.0f64; 2]; cameras.cameras.len()];
    let mut reports: Vec<PassReport> = Vec::new();
    let mut end = PassesEnd::PassLimit;
    for (k, piece) in p_passes.split_evenly(options.max_passes).enumerate() {
        if progress.is_cancelled() {
            end = PassesEnd::Stopped;
            break;
        }
        let pass = piece.phase("pass");
        let [p_start, p_solve, p_decide] = pass.split([0.05, 0.85, 0.10]);

        // 1. The noise level of the set the solve is about to be given.
        let start_noise = median_noise(
            &residuals,
            obs_img,
            obs_pt,
            &inclusion,
            resolution,
            &options.noise,
        )?;
        let Some(solve_sigma) = start_noise.sigma_px else {
            end = PassesEnd::Degenerate;
            break;
        };
        let quats_start = quats.to_vec();

        // 2. The images the last pass found stuck, but those a kept pose did
        //    not free.
        let not_resected_again: Vec<usize> = (0..n_img)
            .filter(|&i| not_freed[i] && inclusion.images[i] == ImageClass::Stuck)
            .collect();
        let resected = resect_stuck_images_except(
            &pass_cameras(cameras, &cams_now, adj_now.as_deref()),
            quats,
            trans,
            points,
            Some(&is_dir),
            uv,
            obs_img,
            obs_pt,
            &inclusion,
            &start_noise,
            &options.resection,
            Some(&not_freed),
            &p_start,
        )?;

        // 3. The points the last pass set aside, at the poses the solve
        //    starts from.
        let any_set_aside = inclusion.points.contains(&PointInclusion::Inconsistent);
        let retriangulated = if p_start.is_cancelled() || !any_set_aside {
            Vec::new()
        } else {
            let intrinsics = ImageIntrinsicsList::new(
                &cams_now,
                image_camera,
                adj_now.as_deref().unwrap_or_default(),
                scanlines,
            );
            retriangulate_set_aside(
                &intrinsics,
                quats,
                trans,
                points,
                &mut is_dir,
                uv,
                obs_img,
                obs_pt,
                &cons,
                &inclusion,
                &set_aside_points(&inclusion),
                free_points.cross.then(|| {
                    (options.mismatch.set_aside_sigmas * solve_sigma).min(INVALID_RESIDUAL)
                }),
                options.tracks.min_track,
                &p_start,
            )
        };

        // 4. The solve.
        let solve_set = inclusion.included_observations(obs_pt)?;
        let solve_options = options.solve_options(k);
        let out = bundle_adjust_solve(
            &pass_cameras(cameras, &cams_now, adj_now.as_deref()),
            quats,
            trans,
            points,
            uv,
            obs_img,
            obs_pt,
            Some(&is_dir),
            &solve_set,
            solve_sigma,
            constraints,
            free_points,
            protected,
            protected_loss_scale,
            guard_spared,
            opt_f,
            opt_k1,
            opt_bspline,
            opt_pp,
            opt_image_f,
            opt_image_pp,
            opt_image_radial_bspline,
            opt_image_rolling_shutter,
            image_prior,
            &solve_options,
            &p_solve,
        )?;
        for (total, m) in moved_radial.iter_mut().zip(&out.moved_radial_bspline) {
            total[0] += m[0];
            total[1] += m[1];
        }
        cams_now.clone_from(&out.cameras);
        if adj_now.is_some() || out.image_adjustments.iter().any(|a| !a.is_zero()) {
            adj_now = Some(out.image_adjustments.clone());
        }
        is_dir.clone_from(&out.point_at_infinity);
        residuals = out
            .residual_norms
            .iter()
            .map(|&r| if r.is_nan() { f64::INFINITY } else { r })
            .collect();
        let largest_rotation_deg = quats
            .iter()
            .zip(&quats_start)
            .map(|(q, q0)| (q * q0.inverse()).angle().to_degrees())
            .fold(0.0, f64::max);
        let mut report = PassReport {
            resected,
            not_resected_again,
            retriangulated,
            solve_sigma_px: solve_sigma,
            loss_scale_sigmas: solve_options.loss_scale_sigmas,
            observations: solve_set.iter().filter(|&&s| s).count(),
            solved_over: out.final_round.as_ref().map_or(0, |f| f.kept.len()),
            start_cost: out.rounds.first().map(|r| r.start_cost),
            cost: out.rounds.last().map(|r| r.cost),
            round_end: out.rounds.last().map(|r| r.end),
            largest_rotation_deg,
            sigma_px: None,
            classes_changed: Vec::new(),
            stuck: Vec::new(),
            unconstrained: Vec::new(),
            set_aside: Vec::new(),
            readmitted: Vec::new(),
            points_set_aside: Vec::new(),
            points_readmitted: Vec::new(),
            changed_fraction: 0.0,
        };
        let cancelled = progress.is_cancelled();
        let degenerate = out.final_round.is_none() && !cancelled;
        last = Some(out);
        if cancelled || degenerate {
            end = if cancelled {
                PassesEnd::Stopped
            } else {
                PassesEnd::Degenerate
            };
            list_classes(&inclusion, &mut report);
            reports.push(report);
            break;
        }

        // 5. The decisions at the solve's residuals.
        let decide = p_decide.phase("decide inclusion");
        let noise = median_noise(
            &residuals,
            obs_img,
            obs_pt,
            &inclusion,
            resolution,
            &options.noise,
        )?;
        let classes = classify_images(
            &residuals,
            obs_img,
            obs_pt,
            Some(&is_dir),
            &noise,
            &mut inclusion,
            &options.classes,
        )?;
        let mismatches = decide_mismatches(
            &residuals,
            obs_img,
            obs_pt,
            protected,
            &noise_with_floor(
                &noise,
                options.mismatch.set_aside_sigmas,
                &set_aside_floor_px,
            ),
            &mut inclusion,
            &options.mismatch,
        )?;
        let tracks = decide_tracks(
            &residuals,
            obs_img,
            obs_pt,
            protected,
            constrained.as_deref(),
            &noise_with_floor(&noise, options.tracks.inlier_sigmas, &set_aside_floor_px),
            &mut inclusion,
            &options.tracks,
        )?;
        drop(decide);
        let next_set = inclusion.included_observations(obs_pt)?;
        let changed = solve_set
            .iter()
            .zip(&next_set)
            .filter(|(a, b)| a != b)
            .count();
        report.changed_fraction = if in_data == 0 {
            0.0
        } else {
            changed as f64 / in_data as f64
        };
        let newly_stuck = classes
            .changed
            .iter()
            .any(|&i| inclusion.images[i] == ImageClass::Stuck);
        let resected_any = report.resected.iter().any(StuckResection::kept);
        for r in report.resected.iter().filter(|r| r.kept()) {
            not_freed[r.image] = inclusion.images[r.image] == ImageClass::Stuck;
        }
        for (barred, class) in not_freed.iter_mut().zip(&inclusion.images) {
            *barred &= *class == ImageClass::Stuck;
        }
        // How far σ fell over the solve, as a share of the σ it was read in;
        // 0 where the solve's residuals give no σ.
        let sigma_fall = noise
            .sigma_px
            .map_or(0.0, |after| (solve_sigma - after) / solve_sigma);
        let last_loss_scale = k + 1 >= options.loss_scale_sigmas.len();
        report.sigma_px = noise.sigma_px;
        report.classes_changed = classes.changed;
        report.set_aside = mismatches.set_aside;
        report.readmitted = mismatches.readmitted;
        report.points_set_aside = tracks.set_aside;
        report.points_readmitted = tracks.readmitted;
        list_classes(&inclusion, &mut report);
        progress_info!(
            progress,
            "pass {}: noise {:.3} px, loss scale {} noise levels, {} observations solved \
             over; {} set aside, {} re-admitted, {} points set aside, {} re-admitted; \
             {} images resected, {} stuck, {} unconstrained",
            k + 1,
            solve_sigma,
            report.loss_scale_sigmas,
            report.solved_over,
            report.set_aside.len(),
            report.readmitted.len(),
            report.points_set_aside.len(),
            report.points_readmitted.len(),
            report.resected.iter().filter(|r| r.kept()).count(),
            report.stuck.len(),
            report.unconstrained.len(),
        );
        let settled = last_loss_scale
            && sigma_fall <= options.settled_sigma_fall
            && !resected_any
            && !newly_stuck
            && report.changed_fraction <= options.settled_fraction;
        reports.push(report);
        drop(pass);
        p_passes.count(k as u64 + 1, Some(options.max_passes as u64), "pass");
        if settled {
            end = PassesEnd::Settled;
            break;
        }
    }
    // The poses the set-aside observations agree on, at the state returned
    // and the σ the last decisions read.
    let last_sigma = reports.last().and_then(|r| r.sigma_px);
    let mut set_aside_poses = Vec::new();
    if let (PassesEnd::Settled | PassesEnd::PassLimit, Some(sigma)) = (end, last_sigma) {
        if options.set_aside_poses {
            set_aside_poses = fit_set_aside_poses(
                &pass_cameras(cameras, &cams_now, adj_now.as_deref()),
                quats,
                trans,
                points,
                Some(&is_dir),
                uv,
                obs_img,
                obs_pt,
                &inclusion,
                sigma,
                &options.classes,
                &options.resection.resect,
                &p_poses,
            );
            // A cancel during the fit leaves images out of it: the call is
            // a cancelled one, and reports none.
            if progress.is_cancelled() {
                end = PassesEnd::Stopped;
                set_aside_poses.clear();
            }
        }
    }
    progress_info!(
        progress,
        "the passes ended {} after {} passes",
        match end {
            PassesEnd::Settled => "settled",
            PassesEnd::PassLimit => "at the pass limit",
            PassesEnd::Stopped => "stopped",
            PassesEnd::Degenerate => "degenerate",
        },
        reports.len()
    );
    Ok(AdjustmentPasses {
        consensus_start,
        solve: last,
        inclusion,
        passes: reports,
        end,
        moved_radial_bspline: moved_radial,
        set_aside_poses,
    })
}

/// The caller's cameras with the lens and image adjustments a pass carries:
/// the camera list and adjustments the last solve returned.
fn pass_cameras<'a>(
    cameras: &'a BaCameras<'_>,
    cams_now: &'a [CameraIntrinsics],
    adj_now: Option<&'a [IntrinsicAdjustment]>,
) -> BaCameras<'a> {
    BaCameras {
        cameras: cams_now,
        image_camera: Cow::Borrowed(cameras.image_camera.as_ref()),
        releases: cameras.releases,
        image_adjustments: adj_now.map(Cow::Borrowed),
        rolling_shutter_scanlines: cameras.rolling_shutter_scanlines,
        bspline_trend: cameras.bspline_trend,
    }
}

/// `noise` with each image's σ raised where a bound of `sigmas` times it would
/// be under the image's entry of `floor_px`, so that the bound is the floor
/// and a bound at fewer σ keeps its proportion to it. The capture's σ is as it
/// was.
fn noise_with_floor(noise: &MedianNoise, sigmas: f64, floor_px: &[f64]) -> MedianNoise {
    let mut floored = noise.clone();
    for (sigma, floor) in floored.image_sigma_px.iter_mut().zip(floor_px) {
        *sigma = sigma.map(|s| s.max(floor / sigmas));
    }
    floored
}

/// The images classed stuck and unconstrained, written to the report.
fn list_classes(inclusion: &Inclusion, report: &mut PassReport) {
    let of = |class| {
        (0..inclusion.images.len())
            .filter(|&i| inclusion.images[i] == class)
            .collect()
    };
    report.stuck = of(ImageClass::Stuck);
    report.unconstrained = of(ImageClass::Unconstrained);
}

/// Every observation's residual norm at the state given, as the solve reports
/// it: `+∞` where the residual is not valid or is `NaN`.
#[allow(clippy::too_many_arguments)]
fn residuals_at(
    cams: &[CameraIntrinsics],
    image_camera: &[u32],
    adjustments: Option<&[IntrinsicAdjustment]>,
    scanlines: &[Option<crate::camera::intrinsics::RollingShutterScanlines>],
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &[[f64; 3]],
    is_dir: &[bool],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
) -> Vec<f64> {
    let intrinsics = ImageIntrinsicsList::new(
        cams,
        image_camera,
        adjustments.unwrap_or_default(),
        scanlines,
    );
    residuals_through(
        &intrinsics,
        quats,
        trans,
        points,
        is_dir,
        uv,
        obs_img,
        obs_pt,
    )
}

/// [`residuals_at`] through each image's intrinsics as a list holds them.
#[allow(clippy::too_many_arguments)]
fn residuals_through(
    intrinsics: &ImageIntrinsicsList<'_>,
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &[[f64; 3]],
    is_dir: &[bool],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
) -> Vec<f64> {
    let (norms, _) = residual_norms_depths(
        &intrinsics.intrinsics,
        &intrinsics.image_entry,
        quats,
        trans,
        points,
        is_dir,
        uv,
        obs_img,
        obs_pt,
    );
    norms
        .into_iter()
        .map(|r| {
            if r.is_nan() || r >= INVALID_RESIDUAL {
                f64::INFINITY
            } else {
                r
            }
        })
        .collect()
}

/// Per point, whether `inclusion` sets it aside as
/// [`PointInclusion::Inconsistent`].
fn set_aside_points(inclusion: &Inclusion) -> Vec<bool> {
    inclusion
        .points
        .iter()
        .map(|&p| p == PointInclusion::Inconsistent)
        .collect()
}

/// Re-triangulates the points `targets` marks at the state given, as the
/// passes re-triangulate the points they set aside: from each one's
/// observations in fitting images of `inclusion`, writing only their rows and
/// representations. A point with fewer than two such observations keeps the
/// row it had.
///
/// With `cross` on, a free point takes whichever of its row, the place its
/// rays come closest and its mean ray has the lowest squared residual, an
/// observation that does not project costing `INVALID_RESIDUAL`; the passes
/// cap that cost at their mismatch bound, which would tie every place of a
/// point that fits nowhere. With it off, a point keeps its representation.
/// The reconstruction-level adjustment places the points the passes left set
/// aside with it, at the poses it ended at.
///
/// # Errors
///
/// The [`BaInputError`] [`bundle_adjust_solve`] returns for the same arrays,
/// and [`InclusionInputError`] for an `inclusion` or `targets` not as long as
/// what it is parallel to.
#[allow(clippy::too_many_arguments)]
pub(crate) fn retriangulate_points_at(
    cameras: &BaCameras<'_>,
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &mut [[f64; 3]],
    is_dir: &mut Vec<bool>,
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    constraints: Option<&PointConstraints>,
    inclusion: &Inclusion,
    targets: &[bool],
    cross: bool,
    min_track: usize,
    progress: &Progress<'_>,
) -> Result<(), AdjustmentPassesError> {
    let (n_img, n_pt) = (quats.len(), points.len());
    let (cons, dirs) = check_inputs(
        cameras,
        n_img,
        trans.len(),
        n_pt,
        uv,
        obs_img,
        obs_pt,
        Some(is_dir),
        constraints,
        None,
        false,
    )?;
    check_len(
        "inclusion.observations",
        inclusion.observations.len(),
        "obs_img",
        obs_img.len(),
    )?;
    check_len("inclusion.images", inclusion.images.len(), "quats", n_img)?;
    check_len("targets", targets.len(), "points", n_pt)?;
    *is_dir = dirs;
    let intrinsics = ImageIntrinsicsList::new(
        cameras.cameras,
        &*cameras.image_camera,
        cameras.image_adjustments.as_deref().unwrap_or_default(),
        cameras.rolling_shutter_scanlines.unwrap_or_default(),
    );
    retriangulate_set_aside(
        &intrinsics,
        quats,
        trans,
        points,
        is_dir,
        uv,
        obs_img,
        obs_pt,
        &cons,
        inclusion,
        targets,
        cross.then_some(INVALID_RESIDUAL),
        min_track,
        progress,
    );
    Ok(())
}

/// Re-triangulates each point `set_aside` marks from its observations in the
/// data in fitting images, by the kernel's re-estimation
/// (`reestimate_points`), and returns the points whose row or representation
/// changed.
///
/// The observations read are those the caller has not excluded, the set-aside
/// mismatches among them, of an image classed fitting: a stuck or
/// unconstrained image's pose is not one to place a point by. A point whose
/// new row is not finite, as with fewer than two such observations, keeps the
/// row it had. Only the marked points are written: the operation runs on a
/// copy of the rows, so no point in the solve moves. `cross_trim` and
/// `min_track` are the operation's own: the bound a free point's change of
/// representation is costed at, `None` with the crossing off, and the count
/// of observations under it such a change needs.
#[allow(clippy::too_many_arguments)]
fn retriangulate_set_aside(
    intrinsics: &ImageIntrinsicsList<'_>,
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &mut [[f64; 3]],
    is_dir: &mut [bool],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    cons: &Constraints,
    inclusion: &Inclusion,
    set_aside: &[bool],
    cross_trim: Option<f64>,
    min_track: usize,
    progress: &Progress<'_>,
) -> Vec<usize> {
    let targets: Vec<usize> = (0..points.len()).filter(|&p| set_aside[p]).collect();
    if targets.is_empty() {
        return Vec::new();
    }
    let _phase = progress.phase("re-triangulate set-aside points");
    let read: Vec<usize> = (0..obs_img.len())
        .filter(|&o| {
            set_aside[obs_pt[o] as usize]
                && inclusion.observations[o] != ObservationInclusion::Excluded
                && inclusion.images[obs_img[o] as usize] == ImageClass::Fitting
        })
        .collect();
    let sub_uv: Vec<[f64; 2]> = read.iter().map(|&o| uv[o]).collect();
    let sub_img: Vec<u32> = read.iter().map(|&o| obs_img[o]).collect();
    let sub_pt: Vec<u32> = read.iter().map(|&o| obs_pt[o]).collect();
    let mut rows = points.to_vec();
    let mut dirs = is_dir.to_vec();
    reestimate_points(
        &intrinsics.intrinsics,
        &intrinsics.image_entry,
        quats,
        trans,
        &mut rows,
        &mut dirs,
        &sub_uv,
        &sub_img,
        &sub_pt,
        cons,
        cross_trim,
        min_track,
    );
    let mut moved = Vec::new();
    for p in targets {
        let row = rows[p];
        if !row.iter().all(|c| c.is_finite()) {
            continue;
        }
        let same = row
            .iter()
            .zip(&points[p])
            .all(|(a, b)| a.to_bits() == b.to_bits())
            && dirs[p] == is_dir[p];
        if !same {
            points[p] = row;
            is_dir[p] = dirs[p];
            moved.push(p);
        }
    }
    moved
}

/// One round of the consensus start, not yet applied: the rows and
/// representations of the points it placed, the observations and points it
/// sets aside, and the σ the state would read, at the median and at the
/// lower quartile.
struct ConsensusRound {
    rows: Vec<(usize, [f64; 3], bool)>,
    set_aside: Vec<usize>,
    points_set_aside: Vec<usize>,
    residuals: Vec<f64>,
    sigma_px: Option<f64>,
    quartile_sigma_px: Option<f64>,
}

/// The capture's σ read at the [`CONSENSUS_START_QUANTILE`] quantile of the
/// residual norms [`median_noise`] reads for its own σ, rather than at their
/// median: that quantile divided by a Rayleigh's at the same share,
/// `√(−2 ln(1 − q))`, and never under the keypoint resolution. Over residuals
/// that are noise alone it estimates the σ the median does; where more than
/// half of them come from mismatches, which the median then reads, it reads
/// near the noise while more than a quarter of them are noise. `None` where
/// there is no such residual.
fn quartile_noise(
    residuals: &[f64],
    obs_img: &[u32],
    obs_pt: &[u32],
    inclusion: &Inclusion,
    resolution: f64,
) -> Option<f64> {
    let mut norms: Vec<f64> = (0..obs_img.len())
        .filter(|&o| {
            residuals[o].is_finite()
                && inclusion.solves(o, obs_pt[o] as usize)
                && inclusion.images[obs_img[o] as usize] == ImageClass::Fitting
        })
        .map(|o| residuals[o])
        .collect();
    if norms.is_empty() {
        return None;
    }
    let q = CONSENSUS_START_QUANTILE;
    let per_sigma = (-2.0 * (1.0 - q).ln()).sqrt();
    Some((quantile_in_place(&mut norms, q) / per_sigma).max(resolution))
}

/// The noise level a round of the consensus start reads its bound in: the
/// lower of the median's σ and the lower quartile's. The two agree over
/// residuals that are noise, and the quartile's is the lower where the median
/// reads mismatches.
fn consensus_bound_sigma(sigma: f64, quartile_sigma: Option<f64>) -> f64 {
    quartile_sigma.map_or(sigma, |q| sigma.min(q))
}

/// The consensus start ([`ConsensusStart`]): rounds of the consensus fit over
/// the free and ranged points in the solve, each at a bound of
/// `options.mismatch.set_aside_sigmas` times the σ the last kept round, or the
/// caller's start, reads, or the lower quartile's σ there where that is lower
/// ([`consensus_bound_sigma`]), applied to `points`, `is_dir`, `inclusion` and
/// `residuals` where they lower σ. `None` where the start has no σ or the
/// bound is not finite, and nothing is written.
///
/// A point is read where it is not held, is included, and holds no included
/// protected observation: a held point's coordinate is the caller's, and a
/// protected observation is never set aside, so its point's track is not the
/// fit's to judge, as the track test never sets such a point aside. A ranged
/// point is placed at its distance, only its direction read, and one with no
/// consensus keeps its row and stays in the solve, since the track test never
/// sets it aside either. Its
/// observations read are those included in images classed fitting, as the
/// re-triangulation of set-aside points reads: a stuck or unconstrained
/// image's pose is not one to place a point by. The fit runs under the rules
/// the passes re-triangulate set-aside points with, so under the crossing a
/// point the fit puts behind a camera becomes a direction, and without it
/// every point keeps its representation. A point with fewer than two such
/// observations is not placed and keeps its state.
#[allow(clippy::too_many_arguments)]
fn run_consensus_start(
    intrinsics: &ImageIntrinsicsList<'_>,
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &mut [[f64; 3]],
    is_dir: &mut [bool],
    uv: &[[f64; 2]],
    obs_img: &[u32],
    obs_pt: &[u32],
    cons: &Constraints,
    protected: Option<&[bool]>,
    cross: bool,
    inclusion: &mut Inclusion,
    residuals: &mut Vec<f64>,
    resolution: f64,
    options: &AdjustmentPassesOptions,
    progress: &Progress<'_>,
) -> Result<Option<ConsensusStart>, AdjustmentPassesError> {
    let start = median_noise(
        residuals,
        obs_img,
        obs_pt,
        inclusion,
        resolution,
        &options.noise,
    )?;
    let Some(start_sigma) = start.sigma_px else {
        return Ok(None);
    };
    if !(options.mismatch.set_aside_sigmas * start_sigma).is_finite() {
        return Ok(None);
    }
    let _phase = progress.phase("consensus start");
    let n_pt = points.len();
    // The points read: free or ranged, included, and holding no included
    // protected observation.
    let mut read_point: Vec<bool> = (0..n_pt)
        .map(|p| {
            cons.constraint[p] != PointConstraint::Held
                && inclusion.points[p] == PointInclusion::Included
        })
        .collect();
    if let Some(mask) = protected {
        for (o, &p) in obs_pt.iter().enumerate() {
            if mask[o] && inclusion.observations[o] == ObservationInclusion::Included {
                read_point[p as usize] = false;
            }
        }
    }
    let read: Vec<usize> = (0..obs_img.len())
        .filter(|&o| {
            read_point[obs_pt[o] as usize]
                && inclusion.observations[o] == ObservationInclusion::Included
                && inclusion.images[obs_img[o] as usize] == ImageClass::Fitting
        })
        .collect();
    let sub_uv: Vec<f64> = read.iter().flat_map(|&o| uv[o]).collect();
    let sub_img: Vec<u32> = read.iter().map(|&o| obs_img[o]).collect();
    let sub_pt: Vec<u32> = read.iter().map(|&o| obs_pt[o]).collect();
    let mut quats_wxyz = Vec::with_capacity(quats.len() * 4);
    for q in quats {
        quats_wxyz.extend_from_slice(&[q.w, q.i, q.j, q.k]);
    }
    let translations: Vec<f64> = trans.iter().flat_map(|t| [t.x, t.y, t.z]).collect();
    // A ranged point is placed at its distance from its reference origin, the
    // mean of its reference cameras' centres at the start's poses, as the
    // re-triangulation of set-aside points places it.
    let distances: Option<Vec<PointDistance>> = cons.any_ranged.then(|| {
        (0..n_pt)
            .map(|p| {
                if cons.constraint[p] != PointConstraint::Ranged {
                    return PointDistance::NONE;
                }
                let mut o = Vector3::zeros();
                for &k in &cons.refs[p] {
                    o += camera_centre(&quats[k], &trans[k]);
                }
                let n = cons.refs[p].len().max(1) as f64;
                PointDistance {
                    distance: cons.distance[p],
                    origin: [o.x / n, o.y / n, o.z / n],
                }
            })
            .collect()
    });

    let round = |bound_px: f64| -> Result<ConsensusRound, AdjustmentPassesError> {
        let fit = ConsensusOptions::new(bound_px)
            .expect("the bound is checked finite and positive before each round");
        let out = triangulate_points_through_cameras(
            &intrinsics.intrinsics,
            &intrinsics.image_entry,
            ObservationSet {
                uv: &sub_uv,
                obs_image: &sub_img,
                obs_point: &sub_pt,
                quats_wxyz: &quats_wxyz,
                translations: &translations,
                n_tracks: n_pt,
            },
            Some(is_dir),
            PointRules {
                distance: distances.as_deref(),
                cheirality: cross,
                few: FewObservations::Absent,
                fit: PointFit::Consensus(fit),
                ..Default::default()
            },
        );
        let mut rows = Vec::new();
        let mut points_set_aside = Vec::new();
        let mut trial_points = points.to_vec();
        let mut trial_dirs = is_dir.to_vec();
        let mut trial = inclusion.clone();
        for p in 0..n_pt {
            if !read_point[p] {
                continue;
            }
            if out.verdicts[p] == PointVerdict::NoConsensus {
                // A ranged point is the caller's and is never set aside: it
                // keeps its row.
                if cons.constraint[p] == PointConstraint::Ranged {
                    continue;
                }
                trial.points[p] = PointInclusion::Inconsistent;
                points_set_aside.push(p);
                continue;
            }
            let e = out.xyzw[p];
            if !e.iter().all(|c| c.is_finite()) {
                continue;
            }
            let (row, dir) = ([e[0], e[1], e[2]], e[3] == 0.0);
            let same = row
                .iter()
                .zip(&points[p])
                .all(|(a, b)| a.to_bits() == b.to_bits())
                && dir == is_dir[p];
            if !same {
                trial_points[p] = row;
                trial_dirs[p] = dir;
                rows.push((p, row, dir));
            }
        }
        // Per image, the observations read of points given a consensus and
        // how many of them disagree. An image most of whose observations
        // disagree has a wrong pose rather than wrong observations, and keeps
        // them, as the mismatch test sets aside only a fitting image's: they
        // are what a solve, or the resection of a stuck image, places it by.
        let mut of_consensus = vec![0usize; quats.len()];
        let mut disagreeing = vec![0usize; quats.len()];
        for (k, &o) in read.iter().enumerate() {
            if out.verdicts[obs_pt[o] as usize] != PointVerdict::NoConsensus {
                let img = obs_img[o] as usize;
                of_consensus[img] += 1;
                disagreeing[img] += usize::from(out.disagreeing[k]);
            }
        }
        let misplaced: Vec<bool> = of_consensus
            .iter()
            .zip(&disagreeing)
            .map(|(&n, &d)| n > 0 && ((n - d) as f64) < options.classes.stuck_fraction * n as f64)
            .collect();
        let mut set_aside = Vec::new();
        for (k, &o) in read.iter().enumerate() {
            if out.disagreeing[k] && !misplaced[obs_img[o] as usize] {
                trial.observations[o] = ObservationInclusion::Mismatch;
                set_aside.push(o);
            }
        }
        let trial_residuals = residuals_through(
            intrinsics,
            quats,
            trans,
            &trial_points,
            &trial_dirs,
            uv,
            obs_img,
            obs_pt,
        );
        let noise = median_noise(
            &trial_residuals,
            obs_img,
            obs_pt,
            &trial,
            resolution,
            &options.noise,
        )?;
        let quartile_sigma_px =
            quartile_noise(&trial_residuals, obs_img, obs_pt, &trial, resolution);
        Ok(ConsensusRound {
            rows,
            set_aside,
            points_set_aside,
            residuals: trial_residuals,
            sigma_px: noise.sigma_px,
            quartile_sigma_px,
        })
    };

    let mut report = ConsensusStart {
        start_sigma_px: start_sigma,
        bounds_px: Vec::new(),
        sigma_px: None,
        placed: Vec::new(),
        set_aside: Vec::new(),
        points_set_aside: Vec::new(),
    };
    let mut sigma = start_sigma;
    let mut quartile_sigma = quartile_noise(residuals, obs_img, obs_pt, inclusion, resolution);
    let mut kept: Option<ConsensusRound> = None;
    for _ in 0..CONSENSUS_START_MAX_ROUNDS {
        let bound_px =
            options.mismatch.set_aside_sigmas * consensus_bound_sigma(sigma, quartile_sigma);
        if progress.is_cancelled() || !(bound_px.is_finite() && bound_px > 0.0) {
            break;
        }
        let trial = round(bound_px)?;
        report.bounds_px.push(bound_px);
        // A round that leaves nothing to read σ over, or does not lower it,
        // is dropped and ends the start.
        let Some(after) = trial.sigma_px.filter(|&s| s < sigma) else {
            break;
        };
        let falling = after < (1.0 - options.settled_sigma_fall) * sigma;
        sigma = after;
        quartile_sigma = trial.quartile_sigma_px;
        kept = Some(trial);
        if !falling {
            break;
        }
    }
    if let Some(kept) = kept {
        // Each round starts from the caller's inclusion and rows, so the kept
        // round's decisions are written over them whole.
        for &(p, row, dir) in &kept.rows {
            points[p] = row;
            is_dir[p] = dir;
        }
        for &o in &kept.set_aside {
            inclusion.observations[o] = ObservationInclusion::Mismatch;
        }
        for &p in &kept.points_set_aside {
            inclusion.points[p] = PointInclusion::Inconsistent;
        }
        *residuals = kept.residuals;
        report.sigma_px = kept.sigma_px;
        report.placed = kept.rows.iter().map(|&(p, _, _)| p).collect();
        report.set_aside = kept.set_aside;
        report.points_set_aside = kept.points_set_aside;
    }
    Ok(Some(report))
}
