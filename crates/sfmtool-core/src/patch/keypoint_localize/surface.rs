// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The localizer's sub-pixel step through a measured patch surface.
//!
//! The integer search reads the flat square's context tile. For a view of a
//! measured point, the quadratic that places the keypoint between grid px is
//! fitted to scores read through the surface instead: the integer peak and
//! its eight neighbours are each rendered directly from the photograph
//! through the surface carried by the view's frame slid to that cell, over the
//! texels both the view and the reference show, and scored against the
//! reference's render through its own surface, z-normalized again over those
//! texels. See `specs/core/patch/patch-keypoint-localization.md` § "Through a
//! measured patch surface".

use super::align::Template;
use super::{prof, subpixel_peak, template_zncc, znorm_core, LocalizeError, MIN_WINDOW_COVERAGE};
use crate::camera::sampler::ViewRegions;
use crate::patch::cloud::OrientedPatch;
use crate::patch::keypoint_subpixel::{core_inside_photograph, render_core_on_surface};
use crate::patch::normal_refine::{
    PatchWindow, ProjectedImage, Sampler, Support, TileRender, MIN_MASK_PIXELS,
};
use crate::patch::stored_bitmap::BitmapSurface;
use crate::progress::Progress;

/// The reference's raw core at its own keypoint, over the window's texels its
/// render shows: every texel where the reference has no surface, the texels
/// its surface shows (included and seen) where it has one.
pub(super) struct SurfaceTemplate {
    /// The texels the reference's render shows, with the weights of its own
    /// render: the round window on the flat square, every texel `1` through
    /// its surface ([`Support::render`]).
    pub(super) support: Support,
    /// The raw core over [`Self::support`], `channels` planar `[c · n + k]`.
    pub(super) raw: Vec<f32>,
    /// The reference photograph's channel count.
    pub(super) channels: usize,
    /// The window of renders on the flat square, which a view rendered on
    /// the flat square is scored with against a reference through its
    /// surface ([`Support::paired_with`]).
    pub(super) window: PatchWindow,
}

/// Where one view's sub-pixel step may read a cell, and what it reads.
pub(super) struct SurfaceView<'a, 'r> {
    /// The photograph the view is read from.
    pub(super) view: &'a ProjectedImage<'r>,
    /// What every read of the view goes through.
    pub(super) regions: &'a mut ViewRegions<'r>,
    /// The view's frame, the patch slid onto its start (or onto the keypoint
    /// a search made again found).
    pub(super) patch_frame: &'a OrientedPatch,
    /// The view's own surface, or `None` for the flat square.
    pub(super) surface: Option<&'a BitmapSurface>,
    /// The sampler the view's renders through `surface` use.
    pub(super) sampler: Sampler,
}

/// The sub-pixel offset of `view`'s peak through the surface: `[u, v]` in grid
/// px on the view's frame, and the score at the integer peak `peak`
/// (`[col, row]` grid px on that frame), or `None` where that score cannot be
/// read: fewer than [`MIN_MASK_PIXELS`] texels are shown by both the view and
/// the reference, no channel carries texture over them, or the render at the
/// peak leaves the photograph or the surface over more than the texels below
/// admit.
///
/// Where the render at the peak leaves the photograph or the surface, the
/// texels both show are cut to those at least one grid px inside it there
/// ([`core_inside_photograph`]), so each neighbour's render still lands, and
/// the nine cells are scored over those alone, as the search scores a shift
/// partly out of frame; with fewer than [`MIN_MASK_PIXELS`] of them, or under
/// [`MIN_WINDOW_COVERAGE`] of the shown texels' weight, there is no score.
///
/// The peak and each neighbour `allowed` accepts are rendered through the
/// view's surface carried by its frame slid to that cell
/// ([`render_core_on_surface`]) and scored, by the per-channel windowed ZNCC
/// the search reads, against the template over the texels both show. The
/// offset is the vertex of the quadratic through those scores
/// ([`subpixel_peak`]): a neighbour not accepted, or whose render leaves the
/// photograph or the surface, is missing, as a cell outside the search window
/// or out of frame is to the flat search.
///
/// The weights follow the two renders ([`TileRender::pair`]): every texel
/// weighs `1` where the reference and the view are both rendered through
/// their surfaces, and the round window applies where either is on the flat
/// square.
#[allow(clippy::too_many_arguments)]
pub(super) fn surface_subpixel(
    template: &SurfaceTemplate,
    target: SurfaceView<'_, '_>,
    peak: [i64; 2],
    allowed: impl Fn(i64, i64) -> bool,
    wpp_u: f64,
    wpp_v: f64,
    resolution: u32,
    progress: &Progress<'_>,
) -> Result<Option<([f64; 2], f64)>, LocalizeError> {
    let scores = surface_scores(
        template, target, peak, allowed, wpp_u, wpp_v, resolution, progress,
    )?;
    Ok(scores.map(|scores| {
        let at_peak = scores[1][1].expect("the peak is scored");
        let (sy, sx) = subpixel_peak(at_peak, 0, 0, |dy, dx| cell(&scores, dy, dx));
        ([peak[0] as f64 + sx, peak[1] as f64 + sy], at_peak)
    }))
}

/// The scores of the cells about a start, `scores[dy + 1][dx + 1]` for the
/// cell `(dx, dy)` grid px from it, `None` where a cell was not scored.
pub(super) type CellScores = [[Option<f64>; 3]; 3];

/// The score of the cell `(dx, dy)` of `scores`, `None` outside the 3×3 or
/// where it was not scored.
fn cell(scores: &CellScores, dy: i64, dx: i64) -> Option<f64> {
    (dy.abs() <= 1 && dx.abs() <= 1)
        .then(|| scores[(dy + 1) as usize][(dx + 1) as usize])
        .flatten()
}

/// Where the step through the surface, run alone about a view's start,
/// places the view, from the scores of the start and its eight neighbours
/// ([`surface_scores`] about the cell `(0, 0)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct SurfaceStep {
    /// The offset from the start, `[u, v]` grid px, each within
    /// `±`[`SURFACE_STEP_REACH`].
    pub(super) offset: [f64; 2],
    /// The score of the cell the offset was read from: the start's where the
    /// offset is a sub-pixel position about it, the best cell's where the
    /// view moved to it.
    pub(super) score: f64,
    /// Whether the offset is held at the step's reach: the step's answer
    /// lies at or past one grid px from the start on some axis.
    pub(super) at_reach: bool,
}

/// How far, in grid px on each axis, the step through the surface may move
/// a view from where it starts when it is the view's only step: the cells it
/// scores are the start and its eight neighbours.
pub(super) const SURFACE_STEP_REACH: f64 = 1.0;

/// The step through the surface alone, read from the scores of the start and
/// its eight neighbours; `None` where the start itself is not scored.
///
/// - Where a scored neighbour scores higher than the start, the start is not
///   the maximum of the cells read and the peak lies toward or past that
///   neighbour: the view moves to the best-scoring cell, which is at the
///   step's reach on each axis it differs on.
/// - Otherwise the start is the maximum, and the offset is the vertex of the
///   quadratic through the scores ([`subpixel_peak`]): the 3×3 fit where it is
///   a peak to second order, else a parabola per axis, which about a maximum
///   is concave or flat; an axis with no curvature or a missing neighbour
///   stays at the start. A vertex at or past [`SURFACE_STEP_REACH`] on an axis
///   is held at the reach on that axis.
///
/// Either way a held offset is [`SurfaceStep::at_reach`], and only a fit
/// about the maximum whose vertex lies inside the reach gives a sub-pixel
/// position.
pub(super) fn step_from_scores(scores: &CellScores) -> Option<SurfaceStep> {
    let start = scores[1][1]?;
    let mut best = (0i64, 0i64, start);
    for dy in -1i64..=1 {
        for dx in -1i64..=1 {
            if let Some(s) = cell(scores, dy, dx) {
                if s > best.2 {
                    best = (dx, dy, s);
                }
            }
        }
    }
    if (best.0, best.1) != (0, 0) {
        return Some(SurfaceStep {
            offset: [best.0 as f64, best.1 as f64],
            score: best.2,
            at_reach: true,
        });
    }
    let (sy, sx) = subpixel_peak(start, 0, 0, |dy, dx| cell(scores, dy, dx));
    let hold = |o: f64| o.clamp(-SURFACE_STEP_REACH, SURFACE_STEP_REACH);
    let at_reach = sx.abs() >= SURFACE_STEP_REACH || sy.abs() >= SURFACE_STEP_REACH;
    Some(SurfaceStep {
        offset: [hold(sx), hold(sy)],
        score: start,
        at_reach,
    })
}

/// The scores [`surface_subpixel`] fits its quadratic to: the cell `peak`
/// and each neighbour `allowed` accepts, read through the surface as there,
/// with the cut to the texels inside the photograph and the surface where
/// the peak's render leaves them. `None` where the peak cannot be scored.
#[allow(clippy::too_many_arguments)]
pub(super) fn surface_scores(
    template: &SurfaceTemplate,
    target: SurfaceView<'_, '_>,
    peak: [i64; 2],
    allowed: impl Fn(i64, i64) -> bool,
    wpp_u: f64,
    wpp_v: f64,
    resolution: u32,
    progress: &Progress<'_>,
) -> Result<Option<CellScores>, LocalizeError> {
    let r = resolution as usize;
    let (paired, paired_positions) = template.support.paired_with(
        TileRender::through(target.surface.is_some()),
        template.window,
        resolution,
    );
    let (support, kept) = paired.subset(|p| target.surface.is_none_or(|s| s.shows_sample(p, r)));
    let positions: Vec<usize> = kept.iter().map(|&k| paired_positions[k]).collect();
    if support.pixels.len() < MIN_MASK_PIXELS {
        return Ok(None);
    }
    let mut target = target;
    if let Some(found) = score_cells(
        template,
        &support,
        &positions,
        &mut target,
        peak,
        &allowed,
        wpp_u,
        wpp_v,
        resolution,
        progress,
    )? {
        return Ok(Some(found));
    }
    // The peak's render leaves the photograph or the surface: score the cells
    // over the shown texels that stay on both about it.
    let inside = core_inside_photograph(
        target.patch_frame,
        target.surface.map(|s| &s.heights),
        target.view,
        peak[0] as f64,
        peak[1] as f64,
        wpp_u,
        wpp_v,
        resolution,
        1,
    );
    let (part, kept) = support.subset(|p| inside[p]);
    if part.pixels.len() < MIN_MASK_PIXELS
        || part.total_weight < MIN_WINDOW_COVERAGE * support.total_weight
        || part.pixels.len() == support.pixels.len()
    {
        return Ok(None);
    }
    let part_positions: Vec<usize> = kept.iter().map(|&k| positions[k]).collect();
    score_cells(
        template,
        &part,
        &part_positions,
        &mut target,
        peak,
        &allowed,
        wpp_u,
        wpp_v,
        resolution,
        progress,
    )
}

/// [`surface_scores`] over `support`, the texels at `positions` of the
/// template's support: the peak and its allowed neighbours rendered and
/// scored over them. `None` where no channel carries texture over them or
/// the peak's render leaves the photograph or the surface.
#[allow(clippy::too_many_arguments)]
fn score_cells(
    template: &SurfaceTemplate,
    support: &Support,
    positions: &[usize],
    target: &mut SurfaceView<'_, '_>,
    peak: [i64; 2],
    allowed: &impl Fn(i64, i64) -> bool,
    wpp_u: f64,
    wpp_v: f64,
    resolution: u32,
    progress: &Progress<'_>,
) -> Result<Option<CellScores>, LocalizeError> {
    if target.surface.is_none() {
        support.debug_assert_scores_flat();
    }
    let m = support.pixels.len();
    // The template over the texels both show, z-normalized again over them.
    let tc = template.channels;
    let nr = template.support.pixels.len();
    let mut sub = vec![0f32; tc * m];
    for c in 0..tc {
        for (k, &q) in positions.iter().enumerate() {
            sub[c * m + k] = template.raw[c * nr + q];
        }
    }
    let Some(tmpl) = Template::from_raw(&sub, tc, support) else {
        return Ok(None);
    };
    // A view narrower than the reference keeps the template's leading
    // channels, as the search does.
    let channels = target.view.source.channels() as usize;
    let mask = &tmpl.mask[..tmpl.mask.len().min(channels)];
    let kept = mask.iter().filter(|&&k| k).count();
    if kept == 0 {
        return Ok(None);
    }
    let values = &tmpl.values[..kept * m];
    let heights = target.surface.map(|s| &s.heights);
    let mut raw = vec![0f32; channels * m];
    let mut core = vec![0f32; kept * m];
    let mut scores = [[None::<f64>; 3]; 3];
    for dy in -1i64..=1 {
        for dx in -1i64..=1 {
            let (col, row) = (peak[0] + dx, peak[1] + dy);
            if (dx, dy) != (0, 0) && !allowed(col, row) {
                continue;
            }
            prof::count(&prof::N_RENDER, 1);
            let rendered = prof::RENDER.time(|| {
                render_core_on_surface(
                    target.patch_frame,
                    heights,
                    target.view,
                    target.regions,
                    col as f64,
                    row as f64,
                    wpp_u,
                    wpp_v,
                    resolution,
                    target.sampler,
                    support,
                    channels,
                    &mut raw,
                    progress,
                )
            })?;
            if rendered {
                znorm_core(&raw, support, mask, &mut core);
                scores[(dy + 1) as usize][(dx + 1) as usize] =
                    Some(template_zncc(&core, values, kept, m));
            }
        }
    }
    Ok(scores[1][1].is_some().then_some(scores))
}
