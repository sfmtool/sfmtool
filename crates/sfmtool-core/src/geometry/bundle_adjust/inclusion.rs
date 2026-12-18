// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The plain solve: one robust Levenberg–Marquardt solve over the
//! observations its caller gives it, with no schedule. It is the first step of
//! deciding what takes part in a bundle adjustment between solves rather than
//! inside one; `specs/core/geometry/bundle-adjustment.md` § "The plain solve"
//! is its design, and `specs/drafts/bundle-adjustment-inclusion.md` the plan
//! it belongs to.

use nalgebra::{UnitQuaternion, Vector3};

use super::{
    bundle_adjust_staged, check_inputs, check_length, BaCameras, BaInputError, BaSchedule,
    BundleAdjustment, FreePointPolicy, ImagePriorOptions, PointConstraints,
};
use crate::progress::Progress;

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
/// marks, at a soft-L1 loss scale of `options.loss_scale_sigmas · sigma_px`.
///
/// It runs no schedule: nothing is trimmed between rounds, no point is dropped
/// for a short track and no point is re-triangulated. The one inclusion
/// decision it makes is the guard, read once from the residuals at the start:
/// an included observation at or over `options.guard_sigmas · sigma_px` is set
/// aside, and with the default `f64::INFINITY` none is. An observation with no
/// valid residual at the start, whose point is not finite, does not project or
/// is not in front of its camera, cannot take part and is left out as
/// [`bundle_adjust`](super::bundle_adjust)'s trim leaves it out. A protected
/// observation passes the guard and the validity tests as it passes the
/// kernel's trim, but only where it is included. Points at infinity take part
/// as they do in the kernel.
///
/// Every other argument is the kernel's and means what it means there.
/// The result is the kernel's: [`super::FinalRound::kept`] is the set the solve
/// ran over, the given set less the guard's and the invalid residuals, and
/// [`BundleAdjustment::residual_norms`] covers every supplied observation,
/// included or not, at the state the solve returned. Under a per-image release
/// whose prior widths are derived, the solve runs twice over that set, the
/// second time under widths derived from the first, as the kernel runs a
/// one-round schedule; the second run reads the guard no more and leaves out
/// only what is no longer valid.
///
/// With every observation included and no guard, the call is the kernel's
/// one-round schedule `(∞, loss_scale_sigmas · sigma_px)` at a `min_track` of
/// at most one, bit for bit, wherever the prior widths are not derived. Over
/// the observations such a round kept at any `min_track`, it is that round,
/// bit for bit.
///
/// `progress` is the kernel's: one round's phase, values and iteration count,
/// polled for cancellation where the kernel polls it. A stopped solve returns
/// the state it reached.
///
/// # Errors
///
/// The kernel's [`BaInputError`] for each of its own checks, and, before
/// anything moves, [`BaInputError::Length`] when `included` is not as long as
/// `obs_img`, [`BaInputError::SolveSetting`] when `sigma_px`,
/// `options.loss_scale_sigmas` or their product is not positive and finite,
/// and [`BaInputError::GuardSigmas`] when `options.guard_sigmas` is not
/// positive.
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
    // An all-`false` protection mask is exactly no mask, as in the kernel.
    let protected = protected.filter(|m| m.iter().any(|&b| b));
    // One round whose trim is the guard. The staged loop caps a trim at the
    // invalid residual, so an infinite guard, or one whose product overflows,
    // leaves out only the residuals that are not valid.
    let round = [BaSchedule {
        trim_px: options.guard_sigmas * sigma_px,
        loss_scale,
    }];
    Ok(bundle_adjust_staged(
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
        &image_prior.copied().unwrap_or_default(),
        &round,
        Some(included),
        options.max_iters,
        // No track is dropped: with no survivor count to meet, every kept
        // observation stays.
        0,
        options.min_obs,
        progress,
    ))
}
