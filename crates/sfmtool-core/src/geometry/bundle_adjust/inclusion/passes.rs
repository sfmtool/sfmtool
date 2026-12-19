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
use std::sync::Mutex;

use nalgebra::{UnitQuaternion, Vector3};

use super::super::{
    check_inputs, residual_norms_depths, retriangulate_round, BaCameras, BaInputError,
    BundleAdjustment, Constraints, FreePointPolicy, ImagePriorOptions, PointConstraint,
    PointConstraints, RoundEnd, COST_VALUE, INVALID_RESIDUAL,
};
use super::resection::resect_stuck_images_except;
use super::{
    bundle_adjust_solve, check_len, classify_images, decide_mismatches, decide_tracks,
    median_noise, BundleSolveOptions, ImageClass, ImageClassOptions, Inclusion,
    InclusionInputError, MedianNoiseOptions, MismatchOptions, ObservationInclusion, PointInclusion,
    StuckResection, StuckResectionOptions, TrackOptions,
};
use crate::analysis::reprojection_noise::camera_keypoint_resolution_px;
use crate::camera::intrinsics::{ImageIntrinsicsList, IntrinsicAdjustment};
use crate::progress::{Event, Progress};
use crate::progress_info;
use crate::CameraIntrinsics;

#[cfg(test)]
mod tests;

/// The default loss scales of the passes' solves, in units of the noise level:
/// the first pass's, the second's, and every later pass's. They are the
/// default schedule's 5, 2 and 1 px at a noise level of 1/8 px. Measured: no
/// other schedule tried moved the worst rotation error by more than about
/// 0.05° (`specs/core/geometry/bundle-adjustment-measurements.md` § "The passes'
/// defaults").
pub const DEFAULT_PASS_LOSS_SCALE_SIGMAS: [f64; 3] = [40.0, 16.0, 8.0];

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
    /// any amount.
    pub settled_sigma_fall: f64,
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
            tracks: TrackOptions::default(),
            max_passes: 8,
            settled_fraction: 0.003,
            settled_sigma_fall: 0.1,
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
    /// kernel's `COST_VALUE`); `None` where it ran no round.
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

/// What [`bundle_adjust_in_passes`] returns besides the state it moves in
/// place.
#[derive(Clone, Debug)]
pub struct AdjustmentPasses {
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
///    entry past the end) and a guard of `options.guard_sigmas · σ`;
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
/// The arguments are the plain solve's, which every pass passes on, with the
/// cameras, image adjustments and point representations each solve returns
/// carried to the next. A residual norm that is `NaN`, as a `NaN` pixel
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
/// [`AdjustmentPassesError::Solve`] for the plain solve's refusals and a loss
/// scale or guard out of range, [`AdjustmentPassesError::Inclusion`] for an
/// `inclusion` not as long as the observations, points and images and for a
/// step's setting out of range, and [`AdjustmentPassesError::Setting`] for an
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
    check_len(
        "inclusion.observations",
        inclusion.observations.len(),
        "obs_img",
        n_obs,
    )?;
    check_len("inclusion.points", inclusion.points.len(), "points", n_pt)?;
    check_len("inclusion.images", inclusion.images.len(), "quats", n_img)?;
    options.check()?;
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

    // Per image, whether a pose the resection kept for it was followed by a
    // solve that left it stuck: it is not resected again while it stays so.
    let mut not_freed = vec![false; n_img];
    let mut last: Option<BundleAdjustment> = None;
    let mut moved_radial = vec![[0.0f64; 2]; cameras.cameras.len()];
    let mut reports: Vec<PassReport> = Vec::new();
    let mut end = PassesEnd::PassLimit;
    for (k, piece) in progress.split_evenly(options.max_passes).enumerate() {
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
                free_points.cross.then(|| {
                    (options.mismatch.set_aside_sigmas * solve_sigma).min(INVALID_RESIDUAL)
                }),
                options.tracks.min_track,
                &p_start,
            )
        };

        // 4. The solve, its costs read off its progress on the way through.
        let solve_set = inclusion.included_observations(obs_pt)?;
        let solve_options = options.solve_options(k);
        let costs: Mutex<Vec<f64>> = Mutex::new(Vec::new());
        let tap = |event: Event<'_>| {
            if let Event::Value { name, value } = event {
                if name == COST_VALUE {
                    costs.lock().unwrap_or_else(|e| e.into_inner()).push(value);
                }
            }
            p_solve.forward(event);
        };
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
            &p_solve.tapped(&tap),
        )?;
        let costs = costs.into_inner().unwrap_or_else(|e| e.into_inner());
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
            start_cost: costs.first().copied(),
            cost: costs.last().copied(),
            round_end: out.round_ends.last().copied(),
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
            &noise,
            &mut inclusion,
            &options.mismatch,
        )?;
        let tracks = decide_tracks(
            &residuals,
            obs_img,
            obs_pt,
            protected,
            constrained.as_deref(),
            &noise,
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
        progress.count(k as u64 + 1, Some(options.max_passes as u64), "pass");
        if settled {
            end = PassesEnd::Settled;
            break;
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
        solve: last,
        inclusion,
        passes: reports,
        end,
        moved_radial_bspline: moved_radial,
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

/// Re-triangulates each point `inclusion` sets aside as
/// [`PointInclusion::Inconsistent`] from its observations in the data in
/// fitting images, by the operation the staged loop's rounds re-triangulate
/// with, and returns the points whose row or representation changed.
///
/// The observations read are those the caller has not excluded, the set-aside
/// mismatches among them, of an image classed fitting: a stuck or
/// unconstrained image's pose is not one to place a point by. A point whose
/// new row is not finite, as with fewer than two such observations, keeps the
/// row it had. Only the set-aside points are written: the operation runs on a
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
    cross_trim: Option<f64>,
    min_track: usize,
    progress: &Progress<'_>,
) -> Vec<usize> {
    let targets: Vec<usize> = (0..points.len())
        .filter(|&p| inclusion.points[p] == PointInclusion::Inconsistent)
        .collect();
    if targets.is_empty() {
        return Vec::new();
    }
    let _phase = progress.phase("re-triangulate set-aside points");
    let read: Vec<usize> = (0..obs_img.len())
        .filter(|&o| {
            inclusion.points[obs_pt[o] as usize] == PointInclusion::Inconsistent
                && inclusion.observations[o] != ObservationInclusion::Excluded
                && inclusion.images[obs_img[o] as usize] == ImageClass::Fitting
        })
        .collect();
    let sub_uv: Vec<[f64; 2]> = read.iter().map(|&o| uv[o]).collect();
    let sub_img: Vec<u32> = read.iter().map(|&o| obs_img[o]).collect();
    let sub_pt: Vec<u32> = read.iter().map(|&o| obs_pt[o]).collect();
    let mut rows = points.to_vec();
    let mut dirs = is_dir.to_vec();
    retriangulate_round(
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
