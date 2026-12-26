// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Photometric patch-view selection.
//!
//! See `specs/core/patch/patch-view-selection.md`. Given one 3D point with its
//! oriented patch and the track views that already observe it,
//! [`select_patch_views`] returns the patch's views `G`: the track views plus
//! every other image that *photometrically* sees the patch.
//!
//! The pipeline is the same render → z-normalize → robust-consensus machinery
//! as [normal refinement](super::normal_refine): the track views' renders are
//! fused into a robust (IRLS) **reference** appearance, then each
//! geometrically-visible **candidate** is admitted when its windowed ZNCC to
//! the reference clears `min_relative_zncc ×` the track's own self-agreement
//! (the mean ZNCC of the track views to the reference). Track views are always
//! admitted. When the track's self-agreement is below `min_self_agreement` (no
//! trustworthy reference) the track is admitted verbatim with no expansion.
//!
//! **Affine candidate scoring.** The gate score exists only to admit/reject —
//! nothing downstream reuses the candidate render — so scoring a view does not
//! need the full per-pixel projective warp. Under every sampler a candidate is
//! scored through an **affine** patch→image map fit on its four
//! exactly-projected patch corners (`affine_core_map`), sampling only the
//! reference-support pixels. Under [`Sampler::BilinearMip`] that map is first
//! composed with the pyramid level the map's own compression selects, so the
//! samples come from the same level the per-pixel path would read. Under
//! [`Sampler::Anisotropic`] the map's Jacobian is constant, so its footprint is
//! too: one SVD gives the level from `σ_minor` and the samples along one fixed
//! major axis, and each support pixel takes the anisotropic sample of the
//! per-pixel path at its affine position (`sample_support_affine_aniso`). The
//! exact warp remains the fallback whenever the 4th-corner residual shows the
//! affine fit is poor (wide-angle / heavy distortion), a corner fails to
//! project, or the patch comes close to the frame border (where the exact path
//! owns the out-of-frame rejection semantics). See
//! `specs/core/patch/patch-view-selection.md` for the accepted admission-flip
//! loss and the measured numbers. A view rendered through a patch surface
//! whose heights are not all `0` is always scored by the exact warp, since an
//! affine map of the square cannot follow the heights.
//!
//! Every pixel is read through the render entry points
//! (`specs/core/camera/view-region-pyramids.md`), with the region pool the
//! caller made for the call: the affine fast path through
//! [`render_source_affine`] and the exact warp through
//! [`render_source_tile`](crate::camera::sampler::render_source_tile), each
//! view of a patch through one [`ViewRegions`].

use crate::camera::remap::mip_level_for_sigma;
use crate::camera::sampler::{render_phase, render_source_affine, RegionPool, ViewRegions};
use crate::camera::warp_map::surface_normal_step;
use crate::camera::{CameraIntrinsics, PhotographReadError};
use crate::patch::cloud::{OrientedPatch, PatchCloud};
use crate::patch::normal_refine::{
    build_level_context, irls_view_weights, normalized_source_stack, view_render_patch,
    weighted_moments_pub, window_weights, znormalize_into_kept, ConsensusScratch, LevelContext,
    PatchWindow, ProjectedImage, Sampler, SamplerChoice, TileRender, ViewSamplers,
    FLAT_NORM_SQ_EPS,
};
use crate::patch::stored_bitmap::BitmapSurface;
use crate::patch::{PatchCounter, PatchInputError, PatchKernelError};
use crate::progress::Progress;
use crate::reconstruction::PatchSurfaceHeights;
use rayon::prelude::*;

mod placement;
pub mod prof;

pub use placement::{CandidatePlace, CandidatePlacement, MAX_PLACEMENT_REACH_PX};
pub(crate) use placement::{Placed, Placer};

/// Tunables for [`select_patch_views`].
///
/// The render, window and validity knobs (`resolution`, `window`, `sampler`,
/// `min_valid_fraction`) take the same defaults as
/// [`MemberCoherenceParams`](super::member_coherence::MemberCoherenceParams),
/// whose matrix renders a track's members over the same shared support.
#[derive(Debug, Clone)]
pub struct ViewSelectParams {
    /// Admit a candidate whose windowed ZNCC to the reference clears this
    /// fraction of the track's own self-agreement (the track views' mean ZNCC to
    /// the reference). Track views are always admitted regardless.
    pub min_relative_zncc: f64,
    /// The `R×R` patch grid the reference and candidate ZNCC are scored on.
    pub resolution: u32,
    /// Per-pixel scoring weight / support.
    pub window: PatchWindow,
    /// Which sampler renders each view's tile: the sampler rule by default
    /// ([`SamplerChoice::per_view`]). Under the rule each view's sampler is
    /// chosen once, from the patch re-anchored on the view's keypoint at the
    /// patch resolution ([`SamplerChoice::for_observation`]): a track view's
    /// stored keypoint where one is given, the place found for a candidate
    /// that was placed ([`CandidatePlacement`]), and the projection for one
    /// that was not.
    pub sampler: SamplerChoice,
    /// Per-view floor on the window-weighted valid-pixel fraction; a candidate
    /// (or track view) below it does not cover enough of the patch to be scored.
    pub min_valid_fraction: f64,
    /// Minimum number of *valid* track views (those passing the per-view validity
    /// gate over the common support) needed to build a reference. A point whose
    /// valid track-view count falls below this admits its track views verbatim
    /// with no candidate vetting (not enough cross-view evidence to vet against).
    pub min_track_views: u32,
    /// IRLS reweighting passes for the robust reference consensus (down-weights
    /// occluded / wrong-surface track views).
    pub robust_iters: u32,
    /// Trust gate on the track's self-agreement: when the track views' mean ZNCC
    /// to the reference is below this, there is no trustworthy reference appearance
    /// to vet against, so the track is admitted verbatim and **no** candidates are
    /// added. When self-agreement meets the gate, the admission bar for a candidate
    /// is `min_relative_zncc × self_agreement`.
    pub min_self_agreement: f64,
}

impl Default for ViewSelectParams {
    fn default() -> Self {
        Self {
            min_relative_zncc: 0.7,
            resolution: 24,
            window: PatchWindow::GaussianDisk { sigma: 0.6 },
            sampler: SamplerChoice::per_view(),
            min_valid_fraction: 0.6,
            min_track_views: 2,
            robust_iters: 3,
            min_self_agreement: 0.3,
        }
    }
}

/// The patch's views `G` selected for one point.
#[derive(Debug, Clone, Default)]
pub struct ViewSelection {
    /// Admitted image indices (into the `views` slice): the track views plus the
    /// photometrically-vetted candidates. Track views come first (in their input
    /// order), then the admitted extra views in ascending index order.
    pub admitted: Vec<u32>,
    /// Windowed ZNCC of each admitted view to the reference, parallel to
    /// [`admitted`](Self::admitted). `NaN` for a view that could not be scored
    /// against the reference (e.g. a track view admitted unconditionally whose
    /// render did not cover the reference support).
    pub scores: Vec<f64>,
    /// The track's self-agreement: the mean ZNCC of the track views to the
    /// reference. `NaN` when no reference could be built (track too small / no
    /// common support), in which case the track views are admitted verbatim. When
    /// finite but below `min_self_agreement`, the reference is not trusted: the
    /// track is still admitted verbatim (no candidate expansion) and the measured
    /// value is reported here.
    pub self_agreement: f64,
    /// How many leading [`admitted`](Self::admitted) entries are the point's
    /// **track** views (the deduped track, always admitted first); the rest are
    /// the photometrically-vetted expansion candidates. Lets a consumer split
    /// the patch's views by provenance without re-deriving the track.
    pub track_view_count: usize,
    /// Where each admitted candidate was found, parallel to the entries of
    /// [`admitted`](Self::admitted) past the track views: its projection,
    /// moved by `0`, where the track views gave the search nothing to align
    /// to. Empty for a selection given no [`CandidatePlacement`].
    pub places: Vec<CandidatePlace>,
    /// The candidate images whose best match was on the edge of the search
    /// or past its reach, ascending: the true place may be outside the search,
    /// so none is scored or admitted. Empty for a selection that places no
    /// candidate.
    pub refused_at_edge: Vec<u32>,
}

/// The robust reference appearance built from a point's track views: the
/// per-channel, per-pixel IRLS-weighted consensus over the frozen common
/// support, re-normalized to unit windowed-norm per channel so a plain dot
/// product against another z-normalized render is a windowed ZNCC.
struct Reference {
    /// The frozen scoring support (kept track views + common masked pixels).
    ctx: LevelContext,
    /// Unit-norm reference per kept channel, flat `[c * n + pixel]` (the `√w`
    /// window weighting is folded into the z-normalized space the candidates are
    /// scored in, so this is directly dot-able). Length `channels * n`, indexed by
    /// the *compacted* channel order; [`kept_channels`](Self::kept_channels) maps
    /// each slot back to its original source channel.
    template: Vec<f32>,
    /// The *original* source-channel index of each compacted template channel
    /// (length `channels`). A candidate is scored on exactly these original
    /// channels, so the reference's channel A is never correlated against a
    /// candidate's channel B even when the two drop different flat channels.
    kept_channels: Vec<usize>,
    /// Channel count of the consensus space (`kept_channels.len()`).
    channels: usize,
    /// Number of support pixels (`ctx.pixels.len()`).
    n: usize,
}

/// Build the robust reference from the track views and report the track's
/// self-agreement. `track_views` indexes into `views`, and `track_regions`,
/// parallel to it, reads each track view. `track_surfaces`, parallel to it
/// too, holds the surface each track view is rendered through, `None` for the
/// flat square: the support then holds only the samples every kept view sees
/// on its surface. `Ok(None)` when no reference could be built (fewer than
/// `min_track_views` track views survive the validity gates, or there is no
/// common support / textured channel).
#[allow(clippy::too_many_arguments)]
fn build_reference(
    patch: &OrientedPatch,
    views: &[ProjectedImage<'_>],
    track_views: &[u32],
    track_regions: &mut [ViewRegions<'_>],
    track_keypoints: Option<&[Option<[f64; 2]>]>,
    track_surfaces: &[Option<&BitmapSurface>],
    w_full: &[f64],
    render: TileRender,
    params: &ViewSelectParams,
    renders: &Progress<'_>,
) -> Result<Option<(Reference, f64)>, PhotographReadError> {
    // Restrict to the track views, preserving order; build the frozen common
    // support of the patch over them.
    let track_proj: Vec<ProjectedImage<'_>> =
        track_views.iter().map(|&i| views[i as usize]).collect();

    let Some(ctx) = prof::REF_SUPPORT.time(|| {
        build_level_context(
            patch,
            &track_proj,
            params.resolution,
            w_full,
            render,
            params.min_valid_fraction,
            track_keypoints,
            Some(track_surfaces),
        )
    }) else {
        return Ok(None);
    };
    if ctx.kept.len() < params.min_track_views.max(2) as usize {
        return Ok(None);
    }

    // Render + z-normalize the kept track views over the frozen support.
    let Some((raw, channels)) = prof::REF_RENDER.time(|| {
        normalized_source_stack(
            patch,
            &ctx,
            &track_proj,
            track_regions,
            params.resolution,
            ViewSamplers::Each(params.sampler),
            track_keypoints,
            Some(track_surfaces),
            renders,
        )
    })?
    else {
        return Ok(None);
    };
    let n = ctx.pixels.len();
    let total_weight: f64 = ctx.weights.iter().sum();
    if total_weight <= 0.0 {
        return Ok(None);
    }
    let sqrt_weights: Vec<f32> = ctx.weights.iter().map(|&w| w.sqrt() as f32).collect();
    Ok(prof::REF_CONSENSUS.time(|| {
        let mut xs = Vec::new();
        let (kept, keep_mask) = znormalize_into_kept(
            &raw,
            ctx.kept.len(),
            channels,
            n,
            &ctx.weights,
            total_weight,
            &sqrt_weights,
            &mut xs,
        )?;
        // The *original* source-channel index of each compacted reference channel, so
        // a candidate is scored on the reference's channel identity (not its own
        // post-compaction channel order).
        let kept_channels: Vec<usize> = keep_mask
            .iter()
            .enumerate()
            .filter_map(|(c, &k)| k.then_some(c))
            .collect();
        let views_kept = ctx.kept.len();

        // Robust per-view weights for the reference consensus (same IRLS as Φ).
        let mut sc = ConsensusScratch::default();
        irls_view_weights(&xs, views_kept, kept, n, params.robust_iters, &mut sc);
        let weights = &sc.w;

        // Weighted consensus template per channel, then unit-normalize per channel so
        // a dot product against another z-normalized render is a ZNCC. The stack `xs`
        // already carries the √w window weighting, so the template lives in the same
        // windowed space and no further weighting is needed.
        let mut template = vec![0f32; kept * n];
        for (v, &w) in weights.iter().enumerate().take(views_kept) {
            let wv = w as f32;
            for c in 0..kept {
                let src = &xs[(v * kept + c) * n..][..n];
                let dst = &mut template[c * n..][..n];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d += wv * s;
                }
            }
        }
        for c in 0..kept {
            let col = &mut template[c * n..][..n];
            let norm = (col.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>()).sqrt();
            if norm > 1e-12 {
                let inv = (1.0 / norm) as f32;
                for x in col.iter_mut() {
                    *x *= inv;
                }
            }
        }

        let reference = Reference {
            ctx,
            template,
            kept_channels,
            channels: kept,
            n,
        };

        // Self-agreement: the mean ZNCC of the kept track views to the reference. The
        // template is unit-norm per channel and each view's z-normalized column is
        // unit-norm too, so the per-channel dot is a correlation; average over
        // channels, then over views. `views_kept >= 2` (gated above), so the mean is
        // always well-defined.
        let mut agree_sum = 0.0;
        for v in 0..views_kept {
            let mut s = 0.0;
            for c in 0..kept {
                let row = &xs[(v * kept + c) * n..][..n];
                let tmpl = &reference.template[c * n..][..n];
                s += row
                    .iter()
                    .zip(tmpl)
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum::<f64>();
            }
            agree_sum += s / kept as f64;
        }
        let self_agreement = agree_sum / views_kept as f64;

        Some((reference, self_agreement))
    }))
}

/// Maximum 4th-corner residual (source px) below which a candidate's
/// patch→image map is scored by the **affine** fast path instead of the exact
/// per-pixel projective warp. The residual measures the **asymmetric**
/// component of the projective + lens-distortion curvature over the patch
/// (three corners fit the affine exactly; the fourth is where an asymmetric
/// deviation shows). It does NOT bound curvature that is symmetric about the
/// patch centre — e.g. radial distortion around a patch near the principal
/// point displaces all four corners symmetrically, cancelling in the residual
/// while edge-midpoint error persists — so interior position error is bounded
/// only for the asymmetric class; the symmetric remainder folds into the
/// accepted admission-flip loss.
///
/// **How much of the curvature is symmetric is a property of the camera
/// model**, so this is an approximation whose quality is model-conditional.
/// Under the perspective family the residual's blind spot is a lens-distortion
/// effect that is largest near the principal point and small in absolute terms.
/// Under the equidistant map (`θ = r/f`) the projection's own radial
/// compression `θ/sin θ` is symmetric about the patch centre at EVERY image
/// radius and is the dominant curvature term — so on a fisheye view the
/// residual is measuring the smaller half of the deviation. What keeps the
/// approximation honest there is the asymmetric part scaling with the same
/// radius: a peripheral patch large enough for the symmetric term to matter
/// also fails the 0.5 px asymmetric bound and falls back to the exact warp.
/// This is a quality knob, not a correctness one — the fast path never decides
/// rejection on its own (see [`affine_core_map`]'s contract), so its cost is
/// admission flips among near-tied candidates.
///
/// 0.5 px keeps the value
/// error inside the sampler's own bilinear blur (measured on dino: mean
/// per-point admitted-set Jaccard vs the exact warp stays ≥ 0.994) while
/// letting the large-patch candidates — whose projective curvature over a
/// 100+ px quad exceeds a tighter bound — still take the fast path; wide-angle
/// / heavily distorted views exceed it and fall back to the exact warp.
const AFFINE_MAX_RESIDUAL_PX: f64 = 0.5;

/// Frame-border margin, in the pixels of the level actually sampled: the
/// affine fast path requires the mapped patch quad to stay this far inside the
/// sampled level's frame, so (a) every interior sample is safely in-bounds
/// despite the ≤ [`AFFINE_MAX_RESIDUAL_PX`] position error (which is ≤ half
/// that in level-`ℓ` pixels, since the level's pixels are `2^ℓ` source px
/// wide), and (b) the exact path keeps sole authority over the
/// out-of-frame-support rejection semantics near the border. Applying the
/// margin in level pixels makes the mip fast path strictly more conservative
/// at the border than the level-0 one — the region it declines is `2^ℓ` source
/// px wide — which is the safe direction: the exact warp owns those views.
const AFFINE_BORDER_MARGIN_PX: f64 = 1.0 + AFFINE_MAX_RESIDUAL_PX;

/// Larger singular value of an affine map's linear part
/// `J = [[a, b], [c, d]] = ∂(source px)/∂(grid px)` — the local compression
/// footprint [`mip_level_for_sigma`] selects a pyramid level from. Closed form
/// `σ_major = q + r` with `q = ½‖(a + d, c − b)‖` and `r = ½‖(a − d, c + b)‖`,
/// algebraically the same quantity `warp_map::svd_2x2` computes per pixel for
/// the slow path (the two can still land on opposite sides of a level boundary
/// when `σ` sits within rounding distance of `2^(ℓ+0.5)`, which is the
/// documented approximation, not a defect). The general `f64` form of both
/// singular values is [`crate::camera::warp_map::singular_values_2x2`]; this
/// keeps its own arithmetic so the level it selects does not move by a
/// rounding.
fn affine_sigma_major(a: f64, b: f64, c: f64, d: f64) -> f32 {
    let q = (0.5 * (a + d)).hypot(0.5 * (c - b));
    let r = (0.5 * (a - d)).hypot(0.5 * (c + b));
    (q + r) as f32
}

/// The affine patch-grid → source-pixel map of the candidate fast path:
/// `x = a[0]·col + a[1]·row + a[2]`, `y = a[3]·col + a[4]·row + a[5]` (grid
/// pixel indices, matching `WarpMap::from_patch`'s pixel-center raster).
///
/// Shared with [`cluster_refine`](crate::patch::cluster_refine), which builds
/// the map from an explicit SIFT-shape affine ([`AffineCoreMap::from_coeffs`])
/// instead of projected patch corners; the coefficient convention (grid index
/// → continuous source pixel, pixel centers at `+0.5`) is identical.
pub(in crate::patch) struct AffineCoreMap {
    pub(in crate::patch) a: [f64; 6],
}

impl AffineCoreMap {
    /// Build the map from explicit coefficients (`x = a0·col + a1·row + a2`,
    /// `y = a3·col + a4·row + a5`).
    pub(in crate::patch) fn from_coeffs(a: [f64; 6]) -> Self {
        Self { a }
    }
}

/// Fit the candidate's patch→image map from three **exactly projected** grid
/// corners, pick the pyramid level to sample it from, and vet the result:
/// `None` (→ exact warp) when a corner fails to project, the corners lie on both
/// sides of a panorama's seam, the 4th-corner
/// residual exceeds [`AFFINE_MAX_RESIDUAL_PX`], or the mapped quad comes
/// within [`AFFINE_BORDER_MARGIN_PX`] of the sampled level's frame border.
/// Uses the same affine camera-frame ray basis as `WarpMap::from_patch`
/// (`w = 0` folds into the origin identically), so the corner projections are
/// exactly the warp's own corner samples.
///
/// Returns the map **already expressed in the returned level's pixels**: under
/// [`Sampler::BilinearMip`] the level is [`mip_level_for_sigma`] of the map's
/// own `σ_major` — the same rule `remap_bilinear_mip` applies per pixel — and
/// every coefficient is divided by `2^ℓ`, which is exactly the level
/// coordinate convention `x_ℓ = x_0 / 2^ℓ` the pyramid's 2×2 box downsample
/// defines (pixel centres at `+0.5` on every level, so no half-pixel term
/// appears). The residual gate stays in **source** px: it bounds the warp's
/// curvature, and a source-px bound is the conservative one to apply when the
/// samples are read from a coarser level.
///
/// Any other sampler resolves to level 0: [`Sampler::Bilinear`] reads it, and
/// [`Sampler::Anisotropic`] takes its levels from the map's own footprint per
/// sample (the anisotropic read of [`render_source_affine`]), so its map
/// stays in level-0 px.
/// Its walk along the major axis can read up to `σ_major / 2` source px past
/// the quad; those taps are clamped at the frame edge exactly as the per-pixel
/// path clamps them, so the border gate needs no wider margin for it.
fn affine_core_map(
    patch: &OrientedPatch,
    view: &ProjectedImage<'_>,
    resolution: u32,
    sampler: Sampler,
) -> Option<(AffineCoreMap, usize)> {
    let rot = view.cam_from_world.rotation.to_rotation_matrix();
    let q0 = rot * patch.center.coords + view.cam_from_world.translation * patch.w;
    let qu = (rot * patch.u_axis) * patch.half_extent[0];
    let qv = (rot * patch.v_axis) * (-patch.half_extent[1]);
    let step = 2.0 / resolution as f64;
    let s0 = 0.5 * step - 1.0;
    let origin = q0 + (qu + qv) * s0;
    let cs = qu * step;
    let rs = qv * step;
    let r1 = (resolution.max(2) - 1) as f64;
    let project_corner = |c: f64, r: f64| -> Option<(f64, f64)> {
        let ray = origin + cs * c + rs * r;
        view.camera.ray_to_pixel([ray.x, ray.y, ray.z])
    };
    let p00 = project_corner(0.0, 0.0)?;
    let p10 = project_corner(r1, 0.0)?;
    let p01 = project_corner(0.0, r1)?;
    let p11 = project_corner(r1, r1)?;

    // A square across a panorama's seam has corners at both edges of the image.
    // Their differences cancel in the residual below, so it is refused here.
    if let Some(period) = view.camera.x_period() {
        let xs = [p00.0, p10.0, p01.0, p11.0];
        let low = xs.into_iter().fold(f64::INFINITY, f64::min);
        let high = xs.into_iter().fold(f64::NEG_INFINITY, f64::max);
        if high - low > 0.5 * period {
            return None;
        }
    }

    // 4th-corner residual: how far the true (projective + distorted) map
    // deviates from the 3-corner affine over the patch.
    let p11_pred = (p10.0 + p01.0 - p00.0, p10.1 + p01.1 - p00.1);
    let resid = (p11.0 - p11_pred.0).hypot(p11.1 - p11_pred.1);
    if resid > AFFINE_MAX_RESIDUAL_PX {
        return None;
    }

    // Level-0 affine coefficients (grid index -> continuous source pixel).
    let a = [
        (p10.0 - p00.0) / r1,
        (p01.0 - p00.0) / r1,
        p00.0,
        (p10.1 - p00.1) / r1,
        (p01.1 - p00.1) / r1,
        p00.1,
    ];

    // Mip level from the map's own compression, by the slow path's rule. The
    // affine linear part is constant over the patch, so one level covers the
    // whole quad where the per-pixel path may straddle a boundary — inside the
    // accepted approximation, and level 0 (`scale = 1`) leaves the bilinear
    // path bit-identical to before.
    let layout = view.source.layout();
    let level = match sampler {
        Sampler::BilinearMip => {
            mip_level_for_sigma(affine_sigma_major(a[0], a[1], a[3], a[4]), layout.levels())
        }
        _ => 0,
    };
    let inv_scale = 1.0 / (1u64 << level) as f64;

    // Border gate, in the sampled level's pixels: the affine image of the grid
    // square is the parallelogram {p00, p10, p01, p11_pred} (true p11 included
    // for the residual slack); its bounding box inside the margin keeps every
    // interior sample in-frame.
    let (w, h) = layout.level_size(level);
    let (w, h) = (f64::from(w), f64::from(h));
    let xs = [p00.0, p10.0, p01.0, p11.0, p11_pred.0];
    let ys = [p00.1, p10.1, p01.1, p11.1, p11_pred.1];
    let m = AFFINE_BORDER_MARGIN_PX;
    let inside = xs.iter().all(|&x| {
        let x = x * inv_scale;
        x >= m && x <= w - 1.0 - m
    }) && ys.iter().all(|&y| {
        let y = y * inv_scale;
        y >= m && y <= h - 1.0 - m
    });
    if !inside {
        return None;
    }

    Some((
        AffineCoreMap {
            a: a.map(|c| c * inv_scale),
        },
        level,
    ))
}

/// [`sample_support_affine`](crate::camera::sampler::sample_support_affine)
/// of a whole image, as the tests call it.
#[cfg(test)]
fn sample_support_affine(
    img: &crate::camera::image::ImageU8,
    map: &AffineCoreMap,
    pixels: &[usize],
    resolution: usize,
    out: &mut [f32],
) {
    crate::camera::sampler::sample_support_affine(
        &crate::camera::remap::HeldLevel::whole(img),
        &map.a,
        pixels,
        resolution,
        out,
    );
}

/// [`sample_support_affine_aniso`](crate::camera::sampler::sample_support_affine_aniso)
/// of a whole pyramid, as the tests call it.
#[cfg(test)]
fn sample_support_affine_aniso(
    pyramid: &crate::camera::image::ImageU8Pyramid,
    map: &AffineCoreMap,
    pixels: &[usize],
    resolution: usize,
    out: &mut [f32],
) {
    crate::camera::sampler::sample_support_affine_aniso(pyramid, &map.a, pixels, resolution, out);
}

/// Whether `camera` can see `patch`'s centre from `cam_from_world`.
///
/// **Perspective family** — camera-frame depth `−z > 0` (the canonical camera
/// looks down −Z). [`OrientedPatch::is_front_facing`] only tests the normal vs.
/// the camera centre and does **not** guarantee positive depth; a distorted
/// perspective projection can fold behind-camera points back in-frame, so
/// scoring needs this explicit cheirality gate.
///
/// **Ray-path models** (fisheye / equirectangular) — `z < 0` is not cheirality
/// there, it is a 90°-half-FOV gate: a >180° capture images θ > 90° at `z ≥ 0`,
/// and that peripheral annulus is exactly the content such a camera exists to
/// carry. The model's own domain — whatever [`CameraIntrinsics::ray_to_pixel`]
/// accepts — is the only oracle, and the caller's frame test does the rest.
///
/// For a point at infinity (`w = 0`) the test is on the ray direction `R·d`.
///
/// [`CameraIntrinsics::ray_to_pixel`]: crate::camera::CameraIntrinsics::ray_to_pixel
fn is_in_front(
    patch: &OrientedPatch,
    camera: &CameraIntrinsics,
    cam_from_world: &crate::geometry::RigidTransform,
) -> bool {
    let p = cam_from_world.transform_point_homogeneous(patch.center.coords, patch.w);
    if camera.model.needs_ray_path() {
        camera.ray_to_pixel([p.x, p.y, p.z]).is_some()
    } else {
        p.z < 0.0
    }
}

/// Samples per side of the grid [`view_could_see_patch`] projects over the
/// patch to find its footprint.
const FOOTPRINT_SAMPLES: usize = 9;

/// Whether `camera` at `cam_from_world` could see `patch` at all: the patch
/// faces it, its centre is in front of it, and the patch's projected footprint
/// overlaps the image. Reads no pixels.
///
/// This is the pixel-free part of [`select_patch_views`]'s candidate test, and
/// the selection calls it for every candidate before sampling that view. A
/// caller that fetches photographs can therefore call it first and fetch only
/// the views that pass: a view it rejects is never sampled, so a placeholder
/// in its slot changes nothing.
///
/// `surface` is the height field the view's render follows, where it follows
/// one ([`WarpMap::from_patch_surface`](crate::camera::WarpMap::from_patch_surface)),
/// so a caller that culls before a selection passes the field the selection
/// renders the view through. `None`, a flat field, or a point at infinity
/// (whose heights move no sample) tests the flat square.
///
/// The footprint test is conservative. It projects a 9 × 9 grid of points
/// spanning the patch (the same `[-1, 1]` extent a render covers,
/// in the camera frame the render uses, so a point at infinity is handled
/// through its homogeneous weight), widens their pixel bounding box by the
/// largest step between neighbouring samples plus one pixel, and rejects only
/// when that box lies entirely outside `[0, width) × [0, height)`. Through a
/// surface the grid is projected twice, displaced along the patch normal to
/// the field's lowest and to its highest included height, so the box holds
/// every place a height between them can move a sample to, and a sample's
/// step to its twin in the other grid counts among the neighbouring steps.
/// If any sample fails to project, the view is kept. A render whose every
/// sample misses the frame fails the selection's coverage test anyway, so the
/// cull never rejects a view the selection would have admitted.
pub fn view_could_see_patch(
    patch: &OrientedPatch,
    surface: Option<&PatchSurfaceHeights>,
    camera: &CameraIntrinsics,
    cam_from_world: &crate::geometry::RigidTransform,
) -> bool {
    if !patch.is_front_facing(cam_from_world) || !is_in_front(patch, camera, cam_from_world) {
        return false;
    }
    let rot = cam_from_world.rotation.to_rotation_matrix();
    let q0 = rot * patch.center.coords + cam_from_world.translation * patch.w;
    let qu = (rot * patch.u_axis) * patch.half_extent[0];
    let qv = (rot * patch.v_axis) * patch.half_extent[1];
    // The displacements of the grids projected: none for the flat square,
    // else the camera-frame normal step to the lowest and to the highest
    // included height.
    let layers: Option<[nalgebra::Vector3<f64>; 2]> = surface
        .filter(|s| !s.is_flat())
        .and_then(|s| s.height_range())
        .and_then(|(low, high)| {
            surface_normal_step(patch, cam_from_world).map(|n| [n * low, n * high])
        });
    let layer_count = if layers.is_some() { 2 } else { 1 };
    let n = FOOTPRINT_SAMPLES;
    let mut pixels = [[0.0f64; 2]; 2 * FOOTPRINT_SAMPLES * FOOTPRINT_SAMPLES];
    for layer in 0..layer_count {
        for r in 0..n {
            let t = -1.0 + 2.0 * r as f64 / (n - 1) as f64;
            for c in 0..n {
                let s = -1.0 + 2.0 * c as f64 / (n - 1) as f64;
                let ray = q0 + qu * s + qv * t;
                let ray = match &layers {
                    Some(offsets) => ray + offsets[layer],
                    None => ray,
                };
                let Some((x, y)) = camera
                    .ray_to_pixel([ray.x, ray.y, ray.z])
                    .filter(|(x, y)| x.is_finite() && y.is_finite())
                else {
                    return true;
                };
                pixels[(layer * n + r) * n + c] = [x, y];
            }
        }
    }
    let pixels = &pixels[..layer_count * n * n];
    // The largest step between neighbouring samples bounds how far the
    // footprint can bulge past the sampled points between them.
    let mut step = 0.0f64;
    let mut widen = |p: [f64; 2], q: [f64; 2]| step = step.max((q[0] - p[0]).hypot(q[1] - p[1]));
    for layer in 0..layer_count {
        for r in 0..n {
            for c in 0..n {
                let k = (layer * n + r) * n + c;
                let p = pixels[k];
                if c + 1 < n {
                    widen(p, pixels[k + 1]);
                }
                if r + 1 < n {
                    widen(p, pixels[k + n]);
                }
                if layer + 1 < layer_count {
                    widen(p, pixels[k + n * n]);
                }
            }
        }
    }
    let pad = step + 1.0;
    let (mut x0, mut y0) = (f64::INFINITY, f64::INFINITY);
    let (mut x1, mut y1) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    for p in pixels {
        x0 = x0.min(p[0]);
        x1 = x1.max(p[0]);
        y0 = y0.min(p[1]);
        y1 = y1.max(p[1]);
    }
    let (w, h) = (camera.width as f64, camera.height as f64);
    x1 + pad >= 0.0 && x0 - pad < w && y1 + pad >= 0.0 && y0 - pad < h
}

/// Windowed ZNCC of `patch` rendered in `view` against the reference template,
/// over the reference's frozen support, read through `regions`, the view's
/// regions. `Ok(None)` when the render does not cover the reference support
/// (a masked pixel falls out of frame) — the candidate is then not scoreable
/// and is rejected.
///
/// With a `surface` whose field is not flat the view is rendered through it
/// by the exact warp
/// ([`WarpMap::from_patch_surface`](crate::camera::WarpMap::from_patch_surface)):
/// an affine map of the square cannot follow the heights. A flat field moves
/// no sample off the square's map, so it takes the affine fast path as the
/// flat square does; either way the samples scored are the reference's
/// support.
///
/// `single_ctx` is the reference's frozen support re-expressed as a one-view
/// context (`kept = [0]`, the reference's `pixels` / `weights`); it is built once
/// by the caller and shared across candidates, so scoring a candidate clones no
/// per-call support. `sqrt_weights` is `√weight` per support pixel (also caller-built).
///
/// **Channel alignment (A1).** The candidate is rendered into the *full* original
/// channel stack and scored only on the reference's surviving *original* channels
/// ([`Reference::kept_channels`]). Each such channel is z-normalized in place and
/// correlated against the matching reference template column; a channel that is
/// flat in the candidate (windowed norm² below [`FLAT_NORM_SQ_EPS`]) contributes
/// `0` rather than a misaligned dot. This anchors the score to the reference's
/// channel identity, so the reference's channel A is never correlated against a
/// candidate's channel B.
#[allow(clippy::too_many_arguments)]
fn candidate_zncc(
    patch: &OrientedPatch,
    view: &ProjectedImage<'_>,
    regions: &mut ViewRegions<'_>,
    reference: &Reference,
    single_ctx: &LevelContext,
    sqrt_weights: &[f32],
    params: &ViewSelectParams,
    raw_scratch: &mut Vec<f32>,
    sampler: Sampler,
    surface: Option<&BitmapSurface>,
    renders: &Progress<'_>,
) -> Result<Option<f64>, PhotographReadError> {
    // Affine fast path: project the four patch corners exactly, fit the
    // affine patch→image map, and sample the reference support through it —
    // skipping the per-pixel camera projection + distortion of the full warp
    // and, for the samplers that read the Jacobian, its per-pixel SVD. The
    // bilinear samplers compose the map with the pyramid level its own
    // compression selects (level 0 for `Bilinear`); the anisotropic sampler
    // walks the map's constant footprint. A view the fit declines (corner
    // fails to project, residual over the curvature bound, or too close to the
    // sampled level's frame border) is scored by the exact warp below, so the
    // fast path never decides rejection on its own. A view rendered through
    // a surface whose heights are not all 0 skips it: the heights move the
    // samples off the square's affine image.
    // The candidate is rendered through its surface where it has one (the
    // affine fast path renders a flat field's samples where the surface
    // puts them), on the flat square otherwise, and read with the
    // reference's weights.
    single_ctx
        .render
        .debug_assert_weights(TileRender::through(surface.is_some()));
    let follows_heights = surface.is_some_and(|s| !s.heights.is_flat());
    let fit = if follows_heights {
        None
    } else {
        prof::AFFINE_MAP.time(|| affine_core_map(patch, view, params.resolution, sampler))
    };
    if let Some((map, level)) = fit {
        let _phase = render_phase(renders, sampler, 1);
        prof::count(&prof::N_AFFINE, 1);
        if level > 0 {
            prof::count(&prof::N_AFFINE_MIP, 1);
        }
        let channels = view.source.channels() as usize;
        let n = reference.n;
        raw_scratch.clear();
        raw_scratch.resize(channels * n, 0.0);
        let resolution = params.resolution as usize;
        if sampler == Sampler::Anisotropic {
            prof::count(&prof::N_AFFINE_ANISO, 1);
        }
        // Under `Anisotropic` the map stays in level-0 pixels and `level` is
        // 0, as the anisotropic affine read takes it.
        prof::AFFINE_SAMPLE.time(|| {
            render_source_affine(
                regions,
                &map.a,
                level,
                &single_ctx.pixels,
                resolution,
                sampler,
                raw_scratch,
                renders,
            )
        })?;
        return Ok(score_raw_against_reference(
            raw_scratch,
            channels,
            reference,
            single_ctx,
            sqrt_weights,
        ));
    }
    if follows_heights {
        prof::count(&prof::N_SURFACE, 1);
    } else {
        prof::count(&prof::N_AFFINE_FALLBACK, 1);
    }

    let single = [*view];
    let single_surface = [surface];
    // Render over the reference's frozen support. `normalized_source_stack`
    // returns the *raw* (un-compacted) per-original-channel pixel stack and
    // rejects (returns `None`) if any support pixel is out of frame in this
    // view. The first slot of its tuple is `[(0*channels + c)*n + pixel]` for
    // the single view.
    let Some((raw, channels)) = prof::ZNCC_RENDER.time(|| {
        normalized_source_stack(
            patch,
            single_ctx,
            &single,
            std::slice::from_mut(regions),
            params.resolution,
            ViewSamplers::Frozen(&[sampler]),
            None,
            Some(&single_surface),
            renders,
        )
    })?
    else {
        return Ok(None);
    };
    Ok(score_raw_against_reference(
        &raw,
        channels,
        reference,
        single_ctx,
        sqrt_weights,
    ))
}

/// Score a raw support stack (`[channel · n + pixel]`, the scored view's
/// original channels) against the reference template — the shared back half of
/// [`candidate_zncc`] (affine and exact paths).
///
/// For each of the reference's surviving original channels, z-normalize the
/// candidate's matching channel directly and dot it against the reference
/// template column (which already carries the `√w` window weighting and is
/// unit-norm). A flat candidate channel contributes 0 (no misaligned dot).
fn score_raw_against_reference(
    raw: &[f32],
    channels: usize,
    reference: &Reference,
    single_ctx: &LevelContext,
    sqrt_weights: &[f32],
) -> Option<f64> {
    let n = reference.n;
    let total_weight: f64 = single_ctx.weights.iter().sum();
    if total_weight <= 0.0 {
        return None;
    }
    prof::ZNCC_DOT.time(|| {
        let mut s = 0.0;
        let mut scratch = vec![0f32; n];
        for (tc, &orig_c) in reference.kept_channels.iter().enumerate() {
            if orig_c >= channels {
                // The candidate image has fewer channels than the reference space; that
                // channel is undefined here — no contribution.
                continue;
            }
            let col = &raw[orig_c * n..][..n];
            let (s1, s2) = weighted_moments_pub(col, &single_ctx.weights);
            let mean = (s1 / total_weight) as f32;
            let norm_sq = s2 - s1 * (mean as f64);
            if norm_sq < FLAT_NORM_SQ_EPS {
                continue; // Flat in the candidate -> 0 contribution, not a bad dot.
            }
            let inv_norm = (1.0 / norm_sq.sqrt()) as f32;
            for (out, (&x, &sw)) in scratch.iter_mut().zip(col.iter().zip(sqrt_weights)) {
                *out = sw * (x - mean) * inv_norm;
            }
            let tmpl = &reference.template[tc * n..][..n];
            s += scratch
                .iter()
                .zip(tmpl)
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum::<f64>();
        }
        // Average over the reference's channel count, mirroring the self-agreement
        // convention (channels absent / flat in the candidate score 0 in the mean).
        Some(s / reference.channels as f64)
    })
}

/// Select the patch's views `G` for one oriented patch.
///
/// `views` is one [`ProjectedImage`] per reconstruction image (indexed by image
/// index); `track_views` lists the image indices that already observe the point
/// (its track). Returns the admitted view indices and their ZNCC scores; see
/// [`ViewSelection`] and `specs/core/patch/patch-view-selection.md`. Every
/// pixel is read through the render entry points with `pool`, the region pool
/// the caller made for the call, each view through one [`ViewRegions`] that
/// the track views keep from the reference's renders to their own scores.
///
/// The candidate set is the track views plus every other image that
/// geometrically sees the surfel: [`view_could_see_patch`] holds (front-facing
/// patch, point in front of the camera, footprint overlapping the image), and
/// the render covers the reference support. That predicate is tested before
/// any pixel of a candidate is read, so a caller may pass a placeholder
/// pyramid for every non-track view it rejects. A reference appearance is
/// fused from the track views; a candidate is admitted when its windowed ZNCC to
/// the reference clears `min_relative_zncc ×` the track's self-agreement. Track
/// views are always admitted. When no reference can be built (track too small or
/// degenerate) **or** the track's self-agreement is below `min_self_agreement`
/// (no trustworthy reference to vet against), the track views are admitted
/// verbatim and no extra candidates are added.
///
/// # Track-view anchoring
///
/// `track_keypoints`, when given, is parallel to the **input** `track_views`
/// slice (deduplicated alongside it) and carries each track view's stored
/// keypoint. The reference is then fused from the track views **anchored at those
/// keypoints** — the appearance the matcher actually matched — and each track
/// view's own diagnostic score is taken through the same anchored render, so a
/// track view's reprojection residual neither smears the reference nor deflates
/// the score a caller might evict it on.
///
/// Passing `None` (for the slice, or for one entry inside it) restores
/// projection anchoring, which is what every caller with no keypoints gets; the
/// admission rule, the gates and the returned fields are otherwise unchanged.
///
/// # Placing a candidate
///
/// A candidate is by definition a view with no observation and therefore no
/// keypoint. With `placement` at `None` it is scored at the patch's projection.
/// With a [`CandidatePlacement`], each candidate is first placed by the keypoint
/// search a new view is placed by
/// ([`TrackReferences`](crate::patch::keypoint_localize::TrackReferences)):
/// the track views are rendered once more as that search's references, and the
/// view is searched from the patch's projection as far as
/// [`CandidatePlacement::reach`]. It is then scored at the place found, by the
/// same score against the same reference, and [`ViewSelection::places`] gives
/// the place of each view admitted. A candidate whose best match is on the edge
/// of the search is not admitted ([`ViewSelection::refused_at_edge`]), one found
/// further than half the reach from its projection has the stricter bar of
/// [`CandidatePlacement::min_relative_zncc_long_move`] to clear as well, and one
/// no shift of which can be scored, or whose projection is off its photograph,
/// is not admitted.
///
/// Where the track views give the search nothing to align to, as where fewer
/// than two of them hold the whole patch in frame, no candidate is searched.
/// Each is scored at its projection against the one bar, exactly as with
/// `placement` at `None`, and an admitted one's place is its projection.
///
/// # Through a patch surface
///
/// `view_surface` gives, by image index, the surface the patch's render in
/// that view follows ([`BitmapSurface`]: the patch's height field and the
/// view's visibility bits), or `None` for the flat square. A caller whose
/// point is measured passes each track view its own bits and each candidate,
/// which has no bits of its own, the default row, every included texel seen
/// ([`BitmapSurface::of_new_observation`]). The reference's support then holds
/// only the samples every kept track view sees on the surface, each view is
/// rendered through the surface with the sampler the rule picks from that
/// warp's Jacobian, by the exact warp wherever the heights are not all `0`
/// (an affine map of the square cannot follow them), and the geometric cull
/// spans the surface's heights
/// ([`view_could_see_patch`]). A caller with no surfaces passes `|_| None`,
/// and the selection is the same, bit for bit, as one that reads only the
/// flat square.
///
/// # Progress
///
/// `progress` reports two phases, `build reference` and `score views`, counts
/// the views scored, and is polled for cancellation before and after reference
/// construction and between views — which is where a selection over a capture's
/// worth of images spends its time. A cancelled call returns
/// [`PhotographReadError::Cancelled`] rather than a partial list of views, so
/// a caller never installs half a selection. A batch caller with no one
/// watching passes [`Progress::none`], which reports nothing and never
/// cancels.
///
/// # Errors
///
/// [`PatchKernelError::Photograph`] with [`PhotographReadError::Cancelled`]
/// when `progress` was cancelled, and otherwise with the error of the first
/// read of a photograph that failed. Before reading anything,
/// [`PatchKernelError::Input`] when an image of `track_views` is past `views`,
/// `track_keypoints` is given and is not parallel to `track_views`, or
/// [`CandidatePlacement::reference`] is past `track_views`.
#[allow(clippy::too_many_arguments)]
pub fn select_patch_views(
    patch: &OrientedPatch,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    track_views: &[u32],
    track_keypoints: Option<&[Option<[f64; 2]>]>,
    view_surface: impl Fn(u32) -> Option<BitmapSurface>,
    placement: Option<&CandidatePlacement>,
    params: &ViewSelectParams,
    progress: &Progress<'_>,
) -> Result<ViewSelection, PatchKernelError> {
    super::check_patch_views(
        views.len(),
        track_views,
        track_keypoints.map(<[_]>::len),
        "track_views",
        "track_keypoints",
        None,
    )?;
    if let Some(position) = placement.and_then(|p| p.reference) {
        if position >= track_views.len() {
            return Err(PatchInputError::PositionOutOfRange {
                argument: "placement.reference".into(),
                position,
                of: "track_views".into(),
                len: track_views.len(),
            }
            .into());
        }
    }
    Ok(prof::TOTAL.time(|| {
        select_patch_views_impl(
            patch,
            views,
            pool,
            track_views,
            track_keypoints,
            &view_surface,
            placement,
            params,
            progress,
            progress,
        )
    })?)
}

/// Project a patch's centre and half-frame into one view.
///
/// The pixel is the projection of the patch anchor. The returned matrix has
/// the projected `u` and `v` half-vectors as its columns, in the patch-frame
/// convention used by `reconstruction::data::patch_affine_shape`.
/// Translation is suppressed for a point at infinity through the patch's
/// homogeneous weight. `None` means the centre or either half-axis tip lies
/// outside the camera model's projectable domain.
///
/// This is public for consumers of a [`ViewSelection`] that need to turn an
/// admitted view into a seed without reimplementing the projection convention.
pub fn projected_patch_frame(
    patch: &OrientedPatch,
    view: &ProjectedImage<'_>,
) -> Option<([f64; 2], [[f64; 2]; 2])> {
    let project = |xyz| {
        let camera_point = view
            .cam_from_world
            .transform_point_homogeneous(xyz, patch.w);
        view.camera
            .ray_to_pixel([camera_point.x, camera_point.y, camera_point.z])
            .map(|(x, y)| [x, y])
    };
    let center = project(patch.center.coords)?;
    let u = project(patch.center.coords + patch.u_axis * patch.half_extent[0])?;
    let v = project(patch.center.coords + patch.v_axis * patch.half_extent[1])?;
    let du = view.camera.pixel_offset(center, u);
    let dv = view.camera.pixel_offset(center, v);
    Some((center, [[du[0], dv[0]], [du[1], dv[1]]]))
}

/// Untimed body of [`select_patch_views`] (split so the enclosing
/// [`prof::TOTAL`] phase is a single wrap).
///
/// `progress` takes the phases, the view count and the cancellation;
/// `renders` takes the detail phases that time the renders under each
/// sampler, and is the `Progress` the renders' reads poll for cancellation,
/// since it is the caller's own in both cases. A single selection passes one
/// `Progress` as both, and the batch passes its own only as `renders`, since
/// many patches counting views into one bar would overwrite each other.
///
/// Both callers have checked, before calling, that every image of
/// `track_views` is an index into `views` and that `track_keypoints`, where
/// given, is parallel to `track_views`.
#[allow(clippy::too_many_arguments)]
fn select_patch_views_impl(
    patch: &OrientedPatch,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    track_views: &[u32],
    track_keypoints: Option<&[Option<[f64; 2]>]>,
    view_surface: &dyn Fn(u32) -> Option<BitmapSurface>,
    placement: Option<&CandidatePlacement>,
    params: &ViewSelectParams,
    progress: &Progress<'_>,
    renders: &Progress<'_>,
) -> Result<ViewSelection, PhotographReadError> {
    progress.check_cancel()?;
    let resolution = params.resolution.max(2);
    let params = ViewSelectParams {
        resolution,
        ..params.clone()
    };

    // Dedup the track order-preserving (first-seen wins): a point can carry two
    // observations in the same image (rigs / retriangulation), which would admit
    // that view twice and double-weight it in the reference. The keypoints ride
    // along so a survivor keeps its own.
    let mut seen = std::collections::HashSet::new();
    let keep: Vec<usize> = (0..track_views.len())
        .filter(|&i| seen.insert(track_views[i]))
        .collect();
    // The reference keeps its place among the survivors; one dropped for an
    // earlier observation of its image leaves the choice to the rule.
    let placement = placement.map(|p| CandidatePlacement {
        reference: p.reference.and_then(|r| keep.iter().position(|&i| i == r)),
        ..p.clone()
    });
    let track_views: Vec<u32> = keep.iter().map(|&i| track_views[i]).collect();
    let track_kps: Option<Vec<Option<[f64; 2]>>> =
        track_keypoints.map(|kps| keep.iter().map(|&i| kps[i]).collect());
    let is_track = seen; // the dedup set doubles as the membership test
    let track_surfaces: Vec<Option<BitmapSurface>> =
        track_views.iter().map(|&i| view_surface(i)).collect();
    let track_surface_refs: Vec<Option<&BitmapSurface>> =
        track_surfaces.iter().map(Option::as_ref).collect();
    // The window follows the render. The reference and every candidate are
    // read under one set of weights, so the mask replaces the window only
    // where each of them is rendered through the surface: every track view,
    // and every image a candidate can be.
    let render = TileRender::all(
        track_surfaces
            .iter()
            .map(|s| TileRender::through(s.is_some())),
    );
    let render = if render == TileRender::ThroughSurface
        && (0..views.len() as u32)
            .filter(|i| !is_track.contains(i))
            .any(|i| view_surface(i).is_none())
    {
        TileRender::FlatSquare
    } else {
        render
    };
    let w_full = window_weights(params.window.for_render(render), resolution);

    // One view's regions per track view, which its reference render and its
    // own score share.
    let mut track_regions: Vec<ViewRegions<'_>> = track_views
        .iter()
        .map(|&i| ViewRegions::new(views[i as usize].source, pool))
        .collect();

    // Build the robust reference from the track views.
    let reference = {
        let _phase = progress.phase("build reference");
        prof::REFERENCE.time(|| {
            build_reference(
                patch,
                views,
                &track_views,
                &mut track_regions,
                track_kps.as_deref(),
                &track_surface_refs,
                &w_full,
                render,
                &params,
                renders,
            )
        })?
    };
    progress.check_cancel()?;

    let admit_verbatim = || ViewSelection {
        admitted: track_views.clone(),
        scores: vec![f64::NAN; track_views.len()],
        self_agreement: f64::NAN,
        track_view_count: track_views.len(),
        ..Default::default()
    };

    let Some((reference, self_agreement)) = reference else {
        // No reference: admit the track views verbatim, no candidate vetting.
        prof::count(&prof::N_VERBATIM, 1);
        return Ok(admit_verbatim());
    };

    // The reference's frozen support re-expressed as a one-view context, built
    // once and shared across every scored view (the candidate fills view slot 0).
    let single_ctx = LevelContext {
        kept: vec![0],
        pixels: reference.ctx.pixels.clone(),
        weights: reference.ctx.weights.clone(),
        render: reference.ctx.render,
    };
    let sqrt_weights: Vec<f32> = single_ctx
        .weights
        .iter()
        .map(|&w| w.sqrt() as f32)
        .collect();

    // Reused raw-sample buffer for the affine fast path (one allocation per
    // point, shared across every scored view).
    let mut raw_scratch: Vec<f32> = Vec::new();

    // Track views: always admitted; score them against the reference for the
    // returned diagnostics (NaN when they can't be scored, e.g. dropped by the
    // per-view validity gate).
    let mut admitted: Vec<u32> = Vec::with_capacity(track_views.len());
    let mut scores: Vec<f64> = Vec::with_capacity(track_views.len());
    let score_progress = progress.phase("score views");
    let total_views = views.len() as u64;
    let mut scored_views = 0u64;
    for (t, &ti) in track_views.iter().enumerate() {
        score_progress.check_cancel()?;
        admitted.push(ti);
        // Anchored at this track view's own keypoint where one was supplied: the
        // recentred patch is what `normalized_source_stack` would render under
        // `view_keypoints`, and feeding it to `candidate_zncc` anchors the affine
        // fast path (which projects the patch's own corners) identically.
        let view = &views[ti as usize];
        let kp = track_kps.as_ref().and_then(|k| k[t]);
        let rpatch = view_render_patch(patch, view, kp);
        // The sampler the rule picks for this observation, as every other
        // kernel rendering it picks it: from the map it is rendered through.
        let surface = track_surface_refs[t];
        let sampler = params.sampler.for_observation_on_surface(
            patch,
            surface.map(|s| &s.heights),
            view.camera,
            view.cam_from_world,
            kp,
            params.resolution,
        );
        let regions = &mut track_regions[t];
        scores.push(
            prof::TRACK_SCORE
                .time(|| {
                    candidate_zncc(
                        &rpatch,
                        view,
                        regions,
                        &reference,
                        &single_ctx,
                        &sqrt_weights,
                        &params,
                        &mut raw_scratch,
                        sampler,
                        surface,
                        renders,
                    )
                })?
                .unwrap_or(f64::NAN),
        );
        scored_views += 1;
        score_progress.count(scored_views, Some(total_views), "view");
    }

    // Trust gate: only vet candidates when the track agrees with itself well
    // enough to trust the reference. Below the floor there is no trustworthy
    // reference, so the track is admitted verbatim with no expansion (but we still
    // report the measured self-agreement).
    if self_agreement < params.min_self_agreement {
        prof::count(&prof::N_VERBATIM, 1);
        return Ok(ViewSelection {
            admitted,
            scores,
            self_agreement,
            track_view_count: track_views.len(),
            ..Default::default()
        });
    }

    // The references every candidate is placed against, rendered once. `None`
    // with a placement asked for is a track that gives nothing to align to:
    // the consensus reference above needs only part of the patch in frame,
    // and the search's references the whole of it.
    let placer = match &placement {
        None => None,
        Some(p) => prof::PLACE_REFERENCE.time(|| {
            Placer::build(
                p,
                patch,
                views,
                &track_views,
                &mut track_regions,
                track_kps.as_deref(),
                &track_surface_refs,
                &params,
                renders,
            )
        })?,
    };

    // Candidates: every non-track view that geometrically sees the surfel
    // (front-facing, in front of the camera, projects in-frame with enough
    // coverage), admitted when its ZNCC clears the bar. The candidate loop is
    // sequential (plain iterator): the batch entry already parallelizes over
    // patches, so a nested rayon here would oversubscribe.
    let mut extra: Vec<(u32, f64, Option<CandidatePlace>)> = Vec::new();
    let mut refused_at_edge: Vec<u32> = Vec::new();
    for i in 0..views.len() as u32 {
        if is_track.contains(&i) {
            continue;
        }
        score_progress.check_cancel()?;
        let view = &views[i as usize];
        // The surface this candidate is rendered through: the patch's heights
        // with the default visibility row, a candidate having no bits.
        let surface = view_surface(i);
        let heights = surface.as_ref().map(|s| &s.heights);
        // Geometric visibility, before any pixel of this view is read: the
        // patch must face this camera, its centre must be in front of it, and
        // its footprint must overlap the image. A caller that culled views by
        // the same predicate may have left a placeholder in this slot.
        if !view_could_see_patch(patch, heights, view.camera, view.cam_from_world) {
            scored_views += 1;
            score_progress.count(scored_views, Some(total_views), "view");
            continue;
        }
        // Photometric vetting (also enforces in-frame coverage: a candidate
        // whose render misses the reference support is unscoreable -> rejected).
        prof::count(&prof::N_CANDIDATES, 1);
        let mut regions = ViewRegions::new(view.source, pool);
        // Where the view is scored: the keypoint the search finds, or, with
        // no search, the patch's projection (`None`).
        let found = match &placer {
            None => None,
            Some(placer) => {
                let placed = prof::PLACE.time(|| {
                    placer.place(patch, view, &mut regions, surface.as_ref(), None, renders)
                })?;
                match placed {
                    Placed::At { keypoint, moved_px } => CandidatePlace::at_projection(patch, view)
                        .map(|at| CandidatePlace {
                            keypoint,
                            moved_px,
                            ..at
                        }),
                    refused @ (Placed::AtEdge | Placed::Nowhere) => {
                        if matches!(refused, Placed::AtEdge) {
                            refused_at_edge.push(i);
                        }
                        scored_views += 1;
                        score_progress.count(scored_views, Some(total_views), "view");
                        continue;
                    }
                }
            }
        };
        let keypoint = found.map(|p| p.keypoint);
        let rpatch = view_render_patch(patch, view, keypoint);
        let sampler = params.sampler.for_observation_on_surface(
            patch,
            heights,
            view.camera,
            view.cam_from_world,
            keypoint,
            params.resolution,
        );
        let zncc = prof::CAND_SCORE.time(|| {
            candidate_zncc(
                &rpatch,
                view,
                &mut regions,
                &reference,
                &single_ctx,
                &sqrt_weights,
                &params,
                &mut raw_scratch,
                sampler,
                surface.as_ref(),
                renders,
            )
        })?;
        scored_views += 1;
        score_progress.count(scored_views, Some(total_views), "view");
        let Some(zncc) = zncc else { continue };
        let relative_bar = match (&placement, found) {
            (Some(p), Some(place)) => p.relative_bar(place.moved_px, params.min_relative_zncc),
            _ => params.min_relative_zncc,
        };
        if zncc >= relative_bar * self_agreement {
            let place = match (&placement, found) {
                (Some(_), None) => {
                    let Some(place) = CandidatePlace::at_projection(patch, view) else {
                        continue;
                    };
                    Some(place)
                }
                _ => found,
            };
            prof::count(&prof::N_ADMITTED, 1);
            extra.push((i, zncc, place));
        }
    }
    extra.sort_by_key(|&(i, _, _)| i);

    let mut places = Vec::new();
    for (i, zncc, place) in extra {
        admitted.push(i);
        scores.push(zncc);
        places.extend(place);
    }

    Ok(ViewSelection {
        admitted,
        scores,
        self_agreement,
        track_view_count: track_views.len(),
        places,
        refused_at_edge,
    })
}

/// Batch [`select_patch_views`] over a [`PatchCloud`], parallel across patches
/// (rayon). `track_views[i]` lists, for patch `i`, the track image indices of its
/// source point (see
/// [`track_views_from_reconstruction`](super::track_views_from_reconstruction)).
/// Results are returned in cloud order.
///
/// `track_keypoints`, when given, is parallel to `track_views` in both
/// dimensions and anchors the track views' renders — see [`select_patch_views`].
/// Every patch is read on its flat square: a [`PatchCloud`] carries no patch
/// surface.
///
/// `progress` receives a `patches` count about every
/// hundredth of the way through, is polled for cancellation before each patch,
/// and, when detailed, times the renders of each sampler in its own detail
/// phase. Every patch reads through `pool`, the region pool the caller made
/// for the call.
///
/// # Errors
///
/// [`PatchKernelError::Photograph`] with [`PhotographReadError::Cancelled`]
/// when `progress` was cancelled before every patch was scored, and otherwise
/// with the error of a read of a photograph that failed. Before reading
/// anything, [`PatchKernelError::Input`] when `track_views`, or
/// `track_keypoints` where given, is not parallel to the cloud, a patch's
/// `track_keypoints` entry is not parallel to its `track_views` entry, or an
/// image of `track_views` is past `views`.
#[allow(clippy::too_many_arguments)]
pub fn select_patch_cloud_views(
    cloud: &PatchCloud,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    track_views: &[Vec<u32>],
    track_keypoints: Option<&[Vec<Option<[f64; 2]>>]>,
    params: &ViewSelectParams,
    progress: &Progress<'_>,
) -> Result<Vec<ViewSelection>, PatchKernelError> {
    let cloud_len = || "the cloud's patches".to_string();
    PatchInputError::check_length(
        track_views.len(),
        cloud.len(),
        || "track_views".into(),
        cloud_len,
    )?;
    if let Some(kps) = track_keypoints {
        PatchInputError::check_length(
            kps.len(),
            cloud.len(),
            || "track_keypoints".into(),
            cloud_len,
        )?;
    }
    for (i, tv) in track_views.iter().enumerate() {
        super::check_patch_views(
            views.len(),
            tv,
            track_keypoints.map(|k| k[i].len()),
            "track_views",
            "track_keypoints",
            Some(i),
        )?;
    }
    if prof::enabled() {
        prof::reset();
    }
    let wall_start = std::time::Instant::now();
    let counter = PatchCounter::new(cloud.len(), "patches", progress);
    let out: Vec<Option<Result<ViewSelection, PhotographReadError>>> = cloud
        .patches
        .par_iter()
        .enumerate()
        .zip(track_views.par_iter())
        .map(|((i, patch), tv)| {
            if progress.is_cancelled() {
                return None;
            }
            let kps = track_keypoints.map(|k| k[i].as_slice());
            // The batch's own reporting is the counter below, one tick per
            // patch: the per-patch phases and view counts would be dozens of
            // threads writing over each other, so the selector reports them to
            // nothing and only its render detail phases reach `progress`.
            let out = prof::TOTAL.time(|| {
                select_patch_views_impl(
                    patch,
                    views,
                    pool,
                    tv,
                    kps,
                    &|_| None,
                    // A batch scores each candidate at its projection.
                    None,
                    params,
                    &Progress::none(),
                    progress,
                )
            });
            counter.finished();
            Some(out)
        })
        .collect();
    if prof::enabled() {
        prof::report(cloud.len(), wall_start.elapsed().as_secs_f64());
    }
    progress.check_cancel()?;
    // `Progress::none` never cancels, so a patch's error is a read that
    // failed.
    Ok(out
        .into_iter()
        .map(|o| o.expect("every patch ran when nothing was cancelled"))
        .collect::<Result<_, _>>()?)
}

#[cfg(test)]
mod tests;
