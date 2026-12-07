// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Fitting one reconstruction's similarity transform onto another's frame.
//!
//! Where [`estimate_alignment`] fits *point sets*, this module fits
//! *reconstructions*: it decides which of the source's geometry corresponds to
//! which of the target's, fits a transform to that, and reports how well it
//! went. The SfM Explorer's Scene Graph panel drives it from
//! `Align to ▸ <node>` (see `specs/gui/scene-graph.md`), `sfm align
//! --method points` and `sfm xform --align-to` reach [`align_by_points`]
//! through its binding, and it is the shared implementation any other caller
//! aligning two loaded `SfmrReconstruction`s should reach for.
//!
//! Both modes start from the same image pairs: [`pair_reconstruction_images`]
//! pairs the two reconstructions' images by the hash of the image file first,
//! and then by name (see [`super::image_pairing`]).
//! [`AlignFit::images`] carries that pairing.
//!
//! ## The two modes
//!
//! - **Cameras** (default): the paired images' camera *centres* feed a
//!   trimmed least-squares fit.
//! - **Points**: each reconstruction's tracks are triangulated again through
//!   the other's cameras ([`super::cross_triangulation`]), and a robust,
//!   uncertainty-weighted similarity with a symmetric scale is fitted to the
//!   correspondences ([`super::robust_similarity`]), so the fit of the target
//!   onto the source is the inverse of the fit of the source onto the target.
//!   The fit is reported with warnings when the two reconstructions do not
//!   look like one scene up to a similarity ([`AlignWarning`]).
//!
//! The fitted transform maps the **source's native coordinates into the
//! target's native coordinates**. A caller that displays either reconstruction
//! somewhere other than its own frame composes that in itself — for the
//! explorer, `AppState::align_node`.

use crate::analysis::alignment::cross_triangulation::{
    cross_triangulate, CarriedTracks, CrossTriangulation, CrossTriangulationError,
};
use crate::analysis::alignment::image_pairing::{pair_reconstruction_images, ImagePairing};
use crate::analysis::alignment::robust_similarity::{
    fit_robust_similarity, WeightedCorrespondence,
};
use crate::analysis::alignment::{estimate_alignment, AlignmentParams};
use crate::progress::Progress;
use crate::{Se3Transform, SfmrReconstruction};

/// Refit iterations for the trimmed least-squares fit. One initial fit over
/// everything, then two refits on the best-fitting fraction.
const TRIM_ROUNDS: usize = 3;

/// Fraction of correspondences kept by each refit round.
const KEEP_FRACTION: f64 = 0.8;

/// Fewest camera correspondences a similarity fit is allowed to run on. Two
/// points leave the rotation about the line joining them unconstrained, so three
/// is the first count that pins an orientation down at all.
const MIN_CAMERA_CORRESPONDENCES: usize = 3;

/// The [`AlignWarning::ResidualRatio`] bar. Two reconstructions that agree
/// up to a similarity triangulate each other's tracks about as tightly as
/// their own, a ratio near 1 (0.83 to 1.65 on the healthy pairs this was set
/// on); a reconstruction with a broken part reads far above it (20.9 on the
/// one broken pair measured). The bar is a judgement between the two, and
/// rests on that one broken pair.
pub const RESIDUAL_RATIO_WARNING: f64 = 5.0;

/// The [`AlignWarning::TriangulatedShare`] bar: 96 % to 100 % of the tracks
/// triangulated in front of the other's cameras on the healthy pairs, 76 % on
/// the broken one. A judgement between the two, like
/// [`RESIDUAL_RATIO_WARNING`].
pub const TRIANGULATED_SHARE_WARNING: f64 = 0.9;

/// The [`AlignWarning::InlierShare`] bar: 0.97 to 1.00 on the healthy pairs,
/// 0.79 on the broken one. A judgement between the two, like
/// [`RESIDUAL_RATIO_WARNING`].
pub const INLIER_SHARE_WARNING: f64 = 0.85;

/// Where the correspondences behind a fit come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlignSource {
    /// Camera centres of paired images.
    #[default]
    Cameras,
    /// Each reconstruction's tracks triangulated through the other's cameras.
    Points,
}

impl AlignSource {
    /// What one correspondence of this kind is called, for reporting: `cameras`
    /// or `points`.
    pub fn noun(self) -> &'static str {
        match self {
            AlignSource::Cameras => "cameras",
            AlignSource::Points => "points",
        }
    }
}

/// What to fit and what to fit it on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AlignOptions {
    /// Which correspondences to gather.
    pub source: AlignSource,
    /// Fit a similarity (scale + rotation + translation) when `true`, a rigid
    /// transform when `false`. Similarity by default: two solves of the same
    /// shoot agree only up to scale unless something fixed it.
    pub estimate_scale: bool,
}

impl Default for AlignOptions {
    fn default() -> Self {
        Self {
            source: AlignSource::Cameras,
            estimate_scale: true,
        }
    }
}

/// A successful fit and the numbers describing how well it went.
#[derive(Debug, Clone)]
pub struct AlignFit {
    /// Maps the source's native coordinates onto the target's native
    /// coordinates.
    pub transform: Se3Transform,
    /// How many correspondences were gathered.
    pub correspondences: usize,
    /// How many of them the final fit counts as inliers: for the camera mode
    /// the trimmed refit's kept share, for the point mode those within
    /// [`INLIER_SPREADS`](super::robust_similarity::INLIER_SPREADS) spreads.
    pub inliers: usize,
    /// RMS residual over the inliers, in the target's units. For the point
    /// mode each residual is weighted by its correspondence's precision,
    /// `1 / (s²·σ_s² + σ_t²)`, as the fit weights it
    /// ([`PointsAlignment::rms`]).
    pub rms: f64,
    /// Which mode produced them.
    pub source: AlignSource,
    /// What the point mode's correspondences were and the warnings on them;
    /// `None` for the camera mode.
    pub points: Option<PointsReport>,
    /// How the two reconstructions' images were paired.
    pub images: ImagePairing,
}

/// A sign that the two reconstructions do not agree up to a similarity, as
/// when part of one is placed wrongly or its poses have not converged, so that
/// a point fit, though it succeeded, may describe only part of them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AlignWarning {
    /// The tracks triangulated through the other reconstruction's cameras miss
    /// their rays by `ratio` times what the reconstructions' own tracks do
    /// ([`CrossTriangulation::residual_ratio`]), above
    /// [`RESIDUAL_RATIO_WARNING`].
    ResidualRatio { ratio: f64 },
    /// Only `share` of the tracks seen in two or more shared images
    /// triangulated in front of the other reconstruction's cameras
    /// ([`CrossTriangulation::triangulated_share`]), below
    /// [`TRIANGULATED_SHARE_WARNING`].
    TriangulatedShare { share: f64 },
    /// Only `share` of the correspondences are inliers of the fit, below
    /// [`INLIER_SHARE_WARNING`].
    InlierShare { share: f64 },
}

impl std::fmt::Display for AlignWarning {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ResidualRatio { ratio } => write!(
                f,
                "tracks triangulated through the other reconstruction's cameras miss their \
                 rays by {ratio:.1} times what each reconstruction's own tracks do \
                 (warning above {RESIDUAL_RATIO_WARNING}), so the two may differ by more \
                 than a similarity"
            ),
            Self::TriangulatedShare { share } => write!(
                f,
                "only {:.0}% of the tracks triangulated in front of the other \
                 reconstruction's cameras (warning below {:.0}%), so the two may differ \
                 by more than a similarity",
                share * 100.0,
                TRIANGULATED_SHARE_WARNING * 100.0
            ),
            Self::InlierShare { share } => write!(
                f,
                "only {:.0}% of the point correspondences fit the transform (warning \
                 below {:.0}%): part of one reconstruction may be placed wrongly or its \
                 poses may not have converged, and the transform may describe only the rest",
                share * 100.0,
                INLIER_SHARE_WARNING * 100.0
            ),
        }
    }
}

/// What one target's correspondences were, in a point fit.
#[derive(Debug, Clone, PartialEq)]
pub struct TargetCorrespondences {
    /// How many correspondences the target gave.
    pub correspondences: usize,
    /// The image pairs used, and those skipped because their two images differ
    /// in size.
    pub pairs_used: usize,
    pub pairs_of_different_size: usize,
    /// The source's tracks carried into the target.
    pub source_tracks: CarriedTracks,
    /// The target's tracks carried into the source.
    pub target_tracks: CarriedTracks,
    /// [`CrossTriangulation::residual_ratio`].
    pub residual_ratio: Option<f64>,
    /// [`CrossTriangulation::triangulated_share`].
    pub triangulated_share: Option<f64>,
}

impl TargetCorrespondences {
    fn of(c: &CrossTriangulation) -> Self {
        Self {
            correspondences: c.correspondences.len(),
            pairs_used: c.pairs_used,
            pairs_of_different_size: c.pairs_of_different_size,
            source_tracks: c.source_tracks.clone(),
            target_tracks: c.target_tracks.clone(),
            residual_ratio: c.residual_ratio(),
            triangulated_share: c.triangulated_share(),
        }
    }

    /// Why the target gave no correspondence, for a target that gave none.
    pub fn none_reason(&self) -> String {
        if self.pairs_used == 0 {
            return if self.pairs_of_different_size > 0 {
                format!(
                    "the {} shared image(s) differ in size between the two reconstructions",
                    self.pairs_of_different_size
                )
            } else {
                "the two reconstructions share no posed images".to_string()
            };
        }
        let without_frames = [&self.source_tracks, &self.target_tracks]
            .iter()
            .any(|t| t.one_image_without_patch_frames);
        format!(
            "no track of either reconstruction triangulated through the other's cameras in \
             the {} shared image(s){}",
            self.pairs_used,
            if without_frames {
                ", and tracks seen in one shared image need patch frames to be placed"
            } else {
                ""
            }
        )
    }
}

/// The point mode's account of its correspondences, beside the fit.
#[derive(Debug, Clone, PartialEq)]
pub struct PointsReport {
    /// One entry per target, in the order given.
    pub targets: Vec<TargetCorrespondences>,
    /// The share of the correspondences that are inliers.
    pub inlier_share: f64,
    /// The RMS over the inliers of each residual divided by its expected
    /// spread at one pixel of noise per ray, `sqrt(s²·σ_s² + σ_t²)`: what the
    /// fit minimises, in units of that spread. Two reconstructions that agree
    /// up to a similarity and whose keypoints are good to a pixel read about 1
    /// or less. Only the inliers count, so a broken part shows in
    /// [`Self::inlier_share`] and the warnings, not here.
    pub normalised_rms: f64,
    /// The signs that the reconstructions differ by more than a similarity.
    pub warnings: Vec<AlignWarning>,
}

/// A point fit: what [`align_by_points`] returns.
#[derive(Debug, Clone)]
pub struct PointsAlignment {
    /// Maps the source's native coordinates onto the targets' frame.
    pub transform: Se3Transform,
    /// How many correspondences all the targets gave together.
    pub correspondences: usize,
    /// How many of them are inliers of the fit.
    pub inliers: usize,
    /// RMS residual over the inliers, in the targets' units, each residual
    /// weighted by its correspondence's precision, `1 / (s²·σ_s² + σ_t²)`, as
    /// the fit weights it. A far place triangulated loosely, which the fit
    /// hardly counts, hardly counts here either, so this reads how closely the
    /// structure that sets the fit agrees, not how far the far background
    /// lies from the other reconstruction's.
    pub rms: f64,
    pub report: PointsReport,
}

/// Fit the similarity taking `source` onto `target`.
///
/// Returns the reason as an `Err` string on every failure the spec names — no
/// shared images, too few correspondences, a degenerate configuration — so
/// the caller can leave the source where it was and report it.
///
/// Pairing the images reads a `sift_files` reconstruction's `.sift` metadata,
/// one file per image, through `progress`, which can cancel it; a cancelled
/// call returns an `Err` saying so.
pub fn align_reconstructions(
    source: &SfmrReconstruction,
    target: &SfmrReconstruction,
    options: AlignOptions,
    progress: &Progress,
) -> Result<AlignFit, String> {
    let [pairing, fitting] = progress.split([0.5, 0.5]);
    let images = pair_reconstruction_images(source, target, &pairing).map_err(|e| e.to_string())?;
    match options.source {
        AlignSource::Cameras => fit_by_cameras(source, target, images, options.estimate_scale),
        AlignSource::Points => {
            if images.pairs.is_empty() {
                return Err(no_shared_images(&images));
            }
            let fit = align_by_points(
                source,
                &[(target, images.pairs.as_slice())],
                options.estimate_scale,
                &fitting,
            )?;
            Ok(AlignFit {
                transform: fit.transform,
                correspondences: fit.correspondences,
                inliers: fit.inliers,
                rms: fit.rms,
                source: AlignSource::Points,
                points: Some(fit.report),
                images,
            })
        }
    }
}

/// Fit the similarity taking `source` onto the frame its `targets` share,
/// by points.
///
/// Each entry of `targets` is a target reconstruction and its image pairs with
/// the source, `(source image, target image)`; every target is in the same
/// frame. Each target's correspondences are built by
/// [`cross_triangulate`], the source's tracks through the target's cameras
/// and the target's tracks through the source's, and those of every target
/// are fitted together by [`fit_robust_similarity`]. A target that gives no
/// correspondence adds none. The fit carries a warning for each sign that the
/// reconstructions differ by more than a similarity, read on the worst target.
///
/// With one target, the fit of the target onto the source is the inverse of
/// this one.
///
/// # Errors
/// The reason as a string a caller can show as it is: no target gave a
/// correspondence (each target's reason, joined), the correspondences are too
/// few or lie on one line, a reconstruction's keypoints cannot be read, or
/// `progress` was cancelled.
pub fn align_by_points(
    source: &SfmrReconstruction,
    targets: &[(&SfmrReconstruction, &[(u32, u32)])],
    estimate_scale: bool,
    progress: &Progress,
) -> Result<PointsAlignment, String> {
    let mut steps = progress
        .split_weights(&vec![1.0; targets.len().max(1)])
        .into_iter();
    let mut correspondences: Vec<WeightedCorrespondence> = Vec::new();
    let mut reports = Vec::with_capacity(targets.len());
    for (target, pairs) in targets {
        let step = steps.next().unwrap_or(*progress);
        let built = cross_triangulate(source, target, pairs, &step).map_err(|e| match e {
            CrossTriangulationError::Cancelled => "the alignment was cancelled".to_string(),
            other => other.to_string(),
        })?;
        correspondences.extend(built.correspondences.iter().map(|c| c.places));
        reports.push(TargetCorrespondences::of(&built));
    }
    if correspondences.is_empty() {
        let reasons: Vec<String> = reports
            .iter()
            .map(TargetCorrespondences::none_reason)
            .collect();
        return Err(format!(
            "no point correspondences: {}",
            if reasons.is_empty() {
                "no target was given".to_string()
            } else {
                reasons.join("; ")
            }
        ));
    }
    let fit = fit_robust_similarity(&correspondences, estimate_scale).map_err(|e| e.to_string())?;
    let n = correspondences.len();
    let inliers = fit.inliers.iter().filter(|&&i| i).count();
    let (rms, normalised_rms) = residual_summary(&correspondences, &fit.inliers, &fit.transform);
    let inlier_share = inliers as f64 / n as f64;
    let warnings = warnings(&reports, inlier_share);
    Ok(PointsAlignment {
        transform: fit.transform,
        correspondences: n,
        inliers,
        rms,
        report: PointsReport {
            targets: reports,
            inlier_share,
            normalised_rms,
            warnings,
        },
    })
}

/// Over the inliers: the RMS residual in the target's units with each
/// residual weighted by `1 / (s²·σ_s² + σ_t²)`, and the RMS of the residuals
/// divided by `sqrt(s²·σ_s² + σ_t²)`. Both are 0 with no inlier.
fn residual_summary(
    correspondences: &[WeightedCorrespondence],
    inliers: &[bool],
    transform: &Se3Transform,
) -> (f64, f64) {
    let (mut weighted, mut weight, mut normalised, mut count) = (0.0, 0.0, 0.0, 0usize);
    for (c, _) in correspondences.iter().zip(inliers).filter(|(_, &i)| i) {
        let r2 = (transform.apply_to_point(&c.source) - c.target).norm_squared();
        let spread2 = (transform.scale * c.source_sigma).powi(2) + c.target_sigma.powi(2);
        weighted += r2 / spread2;
        weight += 1.0 / spread2;
        normalised += r2 / spread2;
        count += 1;
    }
    if count == 0 {
        return (0.0, 0.0);
    }
    (
        (weighted / weight).sqrt(),
        (normalised / count as f64).sqrt(),
    )
}

/// The warnings on a point fit: each signal read on the worst target and
/// held to its bar.
fn warnings(targets: &[TargetCorrespondences], inlier_share: f64) -> Vec<AlignWarning> {
    let mut warnings = Vec::new();
    if let Some(ratio) = targets
        .iter()
        .filter_map(|r| r.residual_ratio)
        .reduce(f64::max)
        .filter(|&r| r > RESIDUAL_RATIO_WARNING)
    {
        warnings.push(AlignWarning::ResidualRatio { ratio });
    }
    if let Some(share) = targets
        .iter()
        .filter_map(|r| r.triangulated_share)
        .reduce(f64::min)
        .filter(|&s| s < TRIANGULATED_SHARE_WARNING)
    {
        warnings.push(AlignWarning::TriangulatedShare { share });
    }
    if inlier_share < INLIER_SHARE_WARNING {
        warnings.push(AlignWarning::InlierShare {
            share: inlier_share,
        });
    }
    warnings
}

/// The reason given when no image pairs, ending with the pairing's summary.
fn no_shared_images(images: &ImagePairing) -> String {
    format!(
        "the two reconstructions share no images ({})",
        images.summary()
    )
}

// ── Correspondence gathering ────────────────────────────────────────────

/// A flat `[x0, y0, z0, x1, …]` source/target pair, the layout the point-set
/// estimators take.
struct Correspondences {
    source: Vec<f64>,
    target: Vec<f64>,
}

impl Correspondences {
    fn len(&self) -> usize {
        self.source.len() / 3
    }

    fn push(&mut self, source: &nalgebra::Point3<f64>, target: &nalgebra::Point3<f64>) {
        self.source
            .extend_from_slice(&[source.x, source.y, source.z]);
        self.target
            .extend_from_slice(&[target.x, target.y, target.z]);
    }
}

/// Camera centres of the paired images, source against target.
fn camera_correspondences(
    source: &SfmrReconstruction,
    target: &SfmrReconstruction,
    shared: &[(u32, u32)],
) -> Correspondences {
    let mut out = Correspondences {
        source: Vec::new(),
        target: Vec::new(),
    };
    for &(i, j) in shared {
        out.push(
            &source.image_set.images[i as usize].camera_center(),
            &target.image_set.images[j as usize].camera_center(),
        );
    }
    out
}

// ── Fits ────────────────────────────────────────────────────────────────

fn params(estimate_scale: bool) -> AlignmentParams {
    AlignmentParams {
        rounds: TRIM_ROUNDS,
        keep_fraction: KEEP_FRACTION,
        estimate_scale,
    }
}

/// Per-correspondence residual `‖s·R·src + t − tgt‖` under `transform`.
fn residuals(c: &Correspondences, transform: &Se3Transform) -> Vec<f64> {
    let rot = transform.rotation.to_rotation_matrix();
    (0..c.len())
        .map(|i| {
            let s =
                nalgebra::Vector3::new(c.source[i * 3], c.source[i * 3 + 1], c.source[i * 3 + 2]);
            let t =
                nalgebra::Vector3::new(c.target[i * 3], c.target[i * 3 + 1], c.target[i * 3 + 2]);
            (transform.scale * (rot * s) + transform.translation - t).norm()
        })
        .collect()
}

/// Indices of the `keep` smallest residuals — the correspondences the trimmed
/// refit converged on, recovered under the *final* transform so the reported
/// inlier count and RMS describe the fit that was actually kept.
fn trimmed_indices(residuals: &[f64], keep: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..residuals.len()).collect();
    order.sort_by(|&a, &b| residuals[a].total_cmp(&residuals[b]));
    order.truncate(keep.max(1).min(residuals.len()));
    order
}

fn rms(residuals: &[f64], keep: &[usize]) -> f64 {
    if keep.is_empty() {
        return 0.0;
    }
    let sum: f64 = keep.iter().map(|&i| residuals[i] * residuals[i]).sum();
    (sum / keep.len() as f64).sqrt()
}

/// How many correspondences the trimmed refit ends up fitting on.
fn kept_count(n: usize) -> usize {
    let keep = (KEEP_FRACTION * n as f64).round() as usize;
    keep.clamp(1, n)
}

fn fit_by_cameras(
    source: &SfmrReconstruction,
    target: &SfmrReconstruction,
    images: ImagePairing,
    estimate_scale: bool,
) -> Result<AlignFit, String> {
    let c = camera_correspondences(source, target, &images.pairs);
    let n = c.len();
    if n < MIN_CAMERA_CORRESPONDENCES {
        return Err(match n {
            0 => no_shared_images(&images),
            _ => format!(
                "only {n} shared image(s); a similarity needs at least \
                 {MIN_CAMERA_CORRESPONDENCES} camera correspondences ({})",
                images.summary()
            ),
        });
    }
    // No RANSAC: a few hundred camera centres are too few for a consensus
    // sample to beat fitting them all and trimming the worst away.
    let transform = estimate_alignment(&c.source, &c.target, n, params(estimate_scale))
        .map_err(|e| e.to_string())?;
    let resid = residuals(&c, &transform);
    let keep = trimmed_indices(&resid, kept_count(n));
    Ok(AlignFit {
        rms: rms(&resid, &keep),
        inliers: keep.len(),
        correspondences: n,
        transform,
        source: AlignSource::Cameras,
        points: None,
        images,
    })
}

#[cfg(test)]
mod tests;
