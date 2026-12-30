// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Which texels of the measured surface are included, decided by whether
//! the views agree there: `specs/core/bench/masked-plane-normal.md`
//! § "Which texels are the surface".
//!
//! The texels the cell surface measured give a **candidate surface**: the
//! measured component that holds the centre at its heights, the rest of the
//! patch square at the heights the cells measured there where they did, and
//! filled from those elsewhere. Every view is rendered through it at the
//! texel agreement reading's render, and a texel is a member where the views
//! share structure there past what they share with their renders scrambled
//! against each other, or where they differ no more than they do at the
//! texels where they share it. At a point read by colour the views are read
//! by the colour test instead, and a texel is a member where it flags fewer
//! than half of them. The largest piece of the members is then
//! kept, with links one texel wide cut and small enclosed holes filled.
//! Where that piece does not hold the centre it must surround it, and the
//! measured centre texels are kept beside it as an island; where it lies to
//! one side of the centre the point has no measured surface.
//!
//! The window sums are `f32`, as the texel agreement reading's are; the
//! heights and the fill are `f64`, as the rest of the surface's are.

use std::collections::VecDeque;

use sfmtool_sfmr_format::{
    centre_texels, decode_patch_height, encode_patch_height, PATCH_HEIGHT_EXCLUDED,
};

use super::super::cells::components;
use super::{CellSurface, MeasuredRows, NoSurface, SurfaceCells, SurfaceHeights};
use crate::bench::normal::masked_plane::FlaggedViewPolicy;
use crate::bench::normal::NormalError;
use crate::camera::sampler::RegionPool;
use crate::numeric::quantile;
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::texel_agreement::{
    render_view, RenderError, TexelAgreementOptions, TexelAgreementView, ViewRender,
};
use crate::progress::Progress;
use crate::reconstruction::data::texel_world;
use crate::reconstruction::inconsistent_colour::{ColourTest, SurfaceFlags};
use nalgebra::Vector3;

/// The quantile of the scrambled views' agreement a texel's agreement must
/// reach for the views to share structure there, and the quantile of the
/// residuals at the texels where they do that a texel's residual may reach
/// and still count as no disagreement: the coverage of three σ in one
/// dimension, as `CENTRE_SLOPE_SIGNIFICANCE` takes it. The conventional 3σ,
/// not tuned.
pub(crate) const AGREEMENT_QUANTILE: f64 = 0.9973;

/// The most scrambles of the views' renders the agreement bar is read over
/// ([`scramble_slots`]): each puts the views in other places on the lattice
/// of shifts, so that the views' shifts relative to one another differ from
/// every other scramble's. With four, the bar is about the 6th largest of
/// 2,304 values at `R = 24` rather than the 2nd of 576. Two views have only
/// three such placings, so they get three.
pub(crate) const NULL_DRAWS: usize = 4;

/// The placings [`scramble_slots`] tries for each scramble before it gives
/// the scramble up as one that would repeat an earlier one.
const SCRAMBLE_TRIES: u64 = 64;

/// The largest enclosed hole, in texels at `R = 24`, that is filled whatever
/// the views say; it scales with `R²`, so it is the same share of the patch
/// at every resolution. Below it a hole's per-view split is the residual's
/// own noise over one window.
pub(crate) const SMALL_HOLE_TEXELS_AT_24: f64 = 4.0;

/// The patch side over the side of the square the neck cut opens with: a
/// link narrower than `R / 12` texels (2 at `R = 24`, so a link one texel
/// wide) is cut. At least 2 texels.
pub(crate) const NECK_SQUARE_FRACTION: f64 = 12.0;

/// One image of the point's observations the rows are written for.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ObservedImage {
    /// The image.
    pub(crate) image: u32,
    /// Whether it is the image of the stored bitmap's reference observation.
    pub(crate) reference: bool,
    /// Where its photograph shows the patch centre, source-image px.
    pub(crate) keypoint: Option<[f64; 2]>,
}

/// The 4-neighbours of texel `i` of an `r × r` grid.
fn neighbours(i: usize, r: usize) -> impl Iterator<Item = usize> {
    let (y, x) = (i / r, i % r);
    [
        (y > 0).then(|| i - r),
        (y + 1 < r).then(|| i + r),
        (x > 0).then(|| i - 1),
        (x + 1 < r).then(|| i + 1),
    ]
    .into_iter()
    .flatten()
}

/// A membrane (harmonic) fill: every texel of `domain` that is not `fixed`
/// takes the mean of its neighbours in `domain`, solved by successive
/// over-relaxation with the `fixed` texels holding their heights. A texel of
/// `domain` that no fixed texel reaches through `domain` is left `NaN`.
fn membrane_fill(heights: &mut [f64], fixed: &[bool], domain: &[bool], r: usize) {
    let n = r * r;
    let mut reached: Vec<bool> = (0..n).map(|i| domain[i] && fixed[i]).collect();
    let mut stack: Vec<usize> = (0..n).filter(|&i| reached[i]).collect();
    while let Some(i) = stack.pop() {
        for q in neighbours(i, r) {
            if domain[q] && !reached[q] {
                reached[q] = true;
                stack.push(q);
            }
        }
    }
    for i in 0..n {
        if domain[i] && !fixed[i] {
            heights[i] = f64::NAN;
        }
    }
    let free: Vec<usize> = (0..n)
        .filter(|&i| domain[i] && !fixed[i] && reached[i])
        .collect();
    if free.is_empty() {
        return;
    }
    // Start from the mean of the fixed texels, then relax at the factor that
    // is optimal for Laplace's equation on a square of `r` a side.
    let (sum, count) = (0..n)
        .filter(|&i| domain[i] && fixed[i])
        .fold((0.0, 0usize), |(s, c), i| (s + heights[i], c + 1));
    let start = if count > 0 { sum / count as f64 } else { 0.0 };
    for &i in &free {
        heights[i] = start;
    }
    let omega = 2.0 / (1.0 + (std::f64::consts::PI / r as f64).sin());
    for _ in 0..(50 * r) {
        let mut change: f64 = 0.0;
        for &i in &free {
            let (sum, count) = neighbours(i, r)
                .filter(|&q| domain[q])
                .fold((0.0, 0usize), |(s, c), q| (s + heights[q], c + 1));
            let next = heights[i] + omega * (sum / count as f64 - heights[i]);
            change = change.max((next - heights[i]).abs());
            heights[i] = next;
        }
        if change < 1e-9 {
            break;
        }
    }
}

/// At each texel, from the views' normalised renders: the residual (the
/// views' variance about their mean, pooled over the texel's `3 × 3`
/// window), the between-sample mean square of the views' means over the
/// window, and how many views see the texel itself. `NaN` where fewer than
/// two views see the texel.
fn window_statistics(renders: &[&ViewRender], r: usize) -> (Vec<f32>, Vec<f32>, Vec<u32>) {
    let texels = r * r;
    let mut mean = vec![0.0f32; texels];
    let mut squares = vec![0.0f32; texels];
    let mut count = vec![0u32; texels];
    for i in 0..texels {
        let (mut k, mut sum) = (0u32, 0.0f32);
        for v in renders.iter().filter(|v| v.seen[i]) {
            k += 1;
            sum += v.z[i];
        }
        count[i] = k;
        if k == 0 {
            continue;
        }
        let m = sum / k as f32;
        mean[i] = m;
        squares[i] = renders
            .iter()
            .filter(|v| v.seen[i])
            .map(|v| (v.z[i] - m) * (v.z[i] - m))
            .sum();
    }
    let mut within = vec![f32::NAN; texels];
    let mut between = vec![f32::NAN; texels];
    for c in 0..texels {
        if count[c] < 2 {
            continue;
        }
        let (x, y) = (c % r, c / r);
        let ys = y.saturating_sub(1)..=(y + 1).min(r - 1);
        let xs = x.saturating_sub(1)..=(x + 1).min(r - 1);
        let window: Vec<usize> = ys
            .flat_map(|yy| xs.clone().map(move |xx| yy * r + xx))
            .filter(|&i| count[i] >= 2)
            .collect();
        let (mut ss, mut dof, mut weight, mut weighted) = (0.0f32, 0u32, 0.0f32, 0.0f32);
        for &i in &window {
            ss += squares[i];
            dof += count[i] - 1;
            weight += count[i] as f32;
            weighted += count[i] as f32 * mean[i];
        }
        within[c] = ss / dof as f32;
        if window.len() >= 2 {
            let grand = weighted / weight;
            let spread: f32 = window
                .iter()
                .map(|&i| count[i] as f32 * (mean[i] - grand) * (mean[i] - grand))
                .sum();
            between[c] = spread / (window.len() - 1) as f32;
        }
    }
    (within, between, count)
}

/// A 64-bit mix of `x` (SplitMix64's finaliser), to order the lattice's
/// slots for a scramble.
fn mix(x: u64) -> u64 {
    let x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// The lattice the scrambles shift the views on: `g = ⌈√views⌉` slots a
/// side.
fn lattice_side(views: usize) -> usize {
    (views as f64).sqrt().ceil().max(1.0) as usize
}

/// For each scramble, the slot of the `g × g` lattice ([`lattice_side`])
/// each of `views` views is shifted to. The first scramble puts view `k` in
/// slot `k`; each later one puts the views in slots ordered by a fixed mix,
/// trying [`SCRAMBLE_TRIES`] orders for one whose slots relative to view
/// `0`'s differ from every earlier scramble's, so that no scramble is a
/// translation of another, and is left out where none does. At most
/// [`NULL_DRAWS`] scrambles.
fn scramble_slots(views: usize) -> Vec<Vec<usize>> {
    let g = lattice_side(views);
    let n = g * g;
    let mut out: Vec<Vec<usize>> = Vec::new();
    let mut seen: Vec<Vec<(usize, usize)>> = Vec::new();
    for draw in 0..NULL_DRAWS as u64 {
        for attempt in 0..SCRAMBLE_TRIES {
            let mut order: Vec<usize> = (0..n).collect();
            if draw > 0 || attempt > 0 {
                let seed = (draw * SCRAMBLE_TRIES + attempt).wrapping_mul(1_000_003);
                order.sort_by_key(|&s| mix(seed.wrapping_add(s as u64)));
            }
            let slots: Vec<usize> = order.into_iter().take(views).collect();
            let relative: Vec<(usize, usize)> = slots
                .iter()
                .map(|&s| {
                    (
                        (s % g + g - slots[0] % g) % g,
                        (s / g + g - slots[0] / g) % g,
                    )
                })
                .collect();
            if !seen.contains(&relative) {
                seen.push(relative);
                out.push(slots);
                break;
            }
        }
    }
    out
}

/// A view's render shifted cyclically to `slot` of a `g × g` lattice of the
/// grid: by `round(slot_x · R / g)` texels along `x` and as many along `y`
/// for `slot_y`. Shifted to different slots, two views show at every texel
/// parts of their renders at least `⌊R / g⌋ − 1` texels apart along one axis
/// (`R / g` less the rounding to whole texels), and keep their own texture
/// and spatial correlation. The slot `(0, 0)` leaves a render as it is: what
/// matters is that no two views are shifted alike, as a turn or flip of the
/// square would leave its centre lines in place in every view.
fn scrambled(v: &ViewRender, slot: usize, g: usize, r: usize) -> ViewRender {
    let texels = r * r;
    let step = r as f64 / g as f64;
    let shift = |at: usize| ((at as f64 * step).round() as usize) % r;
    let (sx, sy) = (shift(slot % g), shift(slot / g));
    let from = |i: usize| ((i / r + sy) % r) * r + (i % r + sx) % r;
    ViewRender {
        z: (0..texels).map(|i| v.z[from(i)]).collect(),
        seen: (0..texels).map(|i| v.seen[from(i)]).collect(),
    }
}

/// The share structure statistic `between / within` at each texel, `NaN`
/// where it is not read.
fn shared_structure(renders: &[&ViewRender], r: usize) -> (Vec<f64>, Vec<f64>, Vec<u32>) {
    let (within, between, count) = window_statistics(renders, r);
    let f = within
        .iter()
        .zip(&between)
        .map(|(&w, &b)| f64::from(b / w))
        .map(|f| if f.is_finite() { f } else { f64::NAN })
        .collect();
    (f, within.into_iter().map(f64::from).collect(), count)
}

/// Each texel's membership from the views' renders at the candidate surface:
/// a texel at least two views see is a member where its shared-structure
/// statistic reaches the [`AGREEMENT_QUANTILE`] of the same statistic over
/// the patch with the renders scrambled against each other (the views
/// agree), or where its residual is at most that quantile of the residuals
/// at the texels where the views agree (no view differs from the others
/// more than they do where they agree, as on a texel with no texture). Where
/// no texel is read, or the views agree at none, the reading says nothing,
/// and the measured texels are the members.
fn members(renders: &[&ViewRender], r: usize, measured: &[bool]) -> Vec<bool> {
    let texels = r * r;
    let (f, within, count) = shared_structure(renders, r);
    let g = lattice_side(renders.len());
    let mut null_f: Vec<f64> = Vec::with_capacity(NULL_DRAWS * texels);
    for slots in scramble_slots(renders.len()) {
        let nulls: Vec<ViewRender> = renders
            .iter()
            .zip(&slots)
            .map(|(v, &slot)| scrambled(v, slot, g, r))
            .collect();
        let null_refs: Vec<&ViewRender> = nulls.iter().collect();
        let (f, _, _) = shared_structure(&null_refs, r);
        null_f.extend(f.into_iter().filter(|f| f.is_finite()));
    }
    let readable = |c: usize| count[c] >= 2;
    if null_f.is_empty() {
        return measured.to_vec();
    }
    let f_bar = quantile(&null_f, AGREEMENT_QUANTILE);
    let agree: Vec<bool> = (0..texels)
        .map(|c| readable(c) && f[c].is_finite() && f[c] >= f_bar)
        .collect();
    let agreeing: Vec<f64> = (0..texels)
        .filter(|&c| agree[c] && within[c].is_finite())
        .map(|c| within[c])
        .collect();
    if agreeing.is_empty() {
        return measured.to_vec();
    }
    let w_bar = quantile(&agreeing, AGREEMENT_QUANTILE);
    (0..texels)
        .map(|c| readable(c) && (agree[c] || within[c] <= w_bar))
        .collect()
}

/// How the colour test takes part in a point's rows ([`SurfaceCells::rows`]).
#[derive(Clone, Copy)]
pub(crate) struct RowsColour<'a> {
    /// The colour test of the reconstruction, where it has one: a view it
    /// judges has its bits decided by it.
    pub(crate) test: Option<&'a ColourTest>,
    /// Whether the point has a view-direction term in the reconstruction,
    /// which the test then compares its views through where it reads terms.
    pub(crate) has_term: bool,
    /// What the run does with a view the test flags over the limit, under
    /// the colour reading; `None` without it, when no view is taken out for
    /// being over the limit and the test decides the bits of every view it
    /// judges.
    pub(crate) policy: Option<FlaggedViewPolicy>,
    /// Whether the texels' membership is decided by the test too: the point
    /// is read by colour.
    pub(crate) membership: bool,
    /// The images whose views were left out of the fit, flagged over the
    /// limit on the surface an earlier pass measured: they are left out of
    /// the membership and of the other views' consensus, and their bits are
    /// the geometry's.
    pub(crate) left_out: &'a [u32],
}

/// Each texel's membership from the colour test's flags of the views
/// rendered through the candidate surface: a texel at least two views were
/// compared on is a member where the test flags fewer than half of them
/// there. Where most of the views that read a texel differ from the others
/// in colour, they have no colour in common and do not show one surface.
/// Where no view was compared at any texel the reading says nothing, and the
/// measured texels are the members.
fn members_by_colour(flags: &[Option<SurfaceFlags>], r: usize, measured: &[bool]) -> Vec<bool> {
    let judged: Vec<&SurfaceFlags> = flags.iter().flatten().collect();
    if !judged.iter().any(|view| view.compared.iter().any(|&c| c)) {
        return measured.to_vec();
    }
    (0..r * r)
        .map(|c| {
            let compared = judged.iter().filter(|view| view.compared[c]).count();
            let flagged = judged.iter().filter(|view| view.flag[c]).count();
            compared >= 2 && 2 * flagged < compared
        })
        .collect()
}

/// Whether the bits of the view of `o` are the geometry's alone, with no
/// third rule: the view is the stored bitmap's reference, the colour test
/// flags it over the limit (`over_limit`), or it was left out of the fit
/// (`left_out`).
fn geometry_alone(o: &ObservedImage, over_limit: &[u32], left_out: &[u32]) -> bool {
    o.reference || over_limit.contains(&o.image) || left_out.contains(&o.image)
}

impl FlaggedViewPolicy {
    /// The images of `observations` whose views the colour test's `flags`
    /// (one entry per observation, `None` for a view not judged) put over
    /// the limit, of a view read through a measured surface where `measured`
    /// and of one read on a flat square otherwise.
    pub(crate) fn over_limit_images(
        &self,
        observations: &[ObservedImage],
        flags: &[Option<SurfaceFlags>],
        measured: bool,
    ) -> Vec<u32> {
        let count = |texels: &[bool]| texels.iter().filter(|&&t| t).count();
        (observations.iter().zip(flags))
            .filter(|(_, flags)| {
                (flags.as_ref()).is_some_and(|flags| {
                    self.over_limit(count(&flags.flag), count(&flags.compared), measured)
                })
            })
            .map(|(o, _)| o.image)
            .collect()
    }
}

impl SurfaceCells {
    /// The point's rows: the texels of `heights` (the cell surface's texels)
    /// and `extended` (the texels of every cell with a measured height)
    /// decided by agreement (see the module's documentation), and each
    /// image's visibility bits on the surface that leaves; with the images
    /// of the views the colour test flags on that surface over the limit of
    /// `colour`'s policy, under the colour reading.
    ///
    /// A view the colour test of `colour` judges has its bits cleared where
    /// that test flags it, and any other view where its cell shift is
    /// strongly against the surface. Under the colour reading, a view flagged
    /// over the limit, and a view left out of the fit, has the bits the
    /// geometry gives it: the step does not clear the bits of a view it does
    /// not take as a view of the surface, and retires none.
    ///
    /// The inner `Err` is [`NoSurface::CentreNotSurrounded`]: the main piece
    /// of the members lies to one side of the patch centre ([`keep`]).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rows(
        &self,
        surface: &CellSurface,
        heights: SurfaceHeights,
        extended: Option<SurfaceHeights>,
        observations: &[ObservedImage],
        views: &[ProjectedImage<'_>],
        colour: RowsColour<'_>,
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<Result<(MeasuredRows, Vec<u32>), NoSurface>, NormalError> {
        let r = heights.r;
        let texels = r * r;
        let patch_frame = heights.patch_frame.clone();
        let decode = |codes: &[i8]| -> Vec<f64> {
            codes
                .iter()
                .map(|&c| decode_patch_height(c).map_or(f64::NAN, f64::from))
                .collect()
        };
        let measured_h = decode(&heights.codes);
        let measured: Vec<bool> = measured_h.iter().map(|h| h.is_finite()).collect();
        let reach_h = extended
            .as_ref()
            .map_or_else(|| vec![f64::NAN; texels], |e| decode(&e.codes));
        let centre: Vec<usize> = centre_texels(r)
            .into_iter()
            .map(|(y, x)| y * r + x)
            .collect();
        let label = components(&measured, r);
        let centre_labels: Vec<usize> = centre
            .iter()
            .filter(|&&i| measured[i])
            .map(|&i| label[i])
            .collect();
        let anchor: Vec<bool> = (0..texels)
            .map(|i| label[i] != 0 && centre_labels.contains(&label[i]))
            .collect();

        // The candidate surface.
        let renders_phase = progress.detail_phase("agreement renders");
        let mut candidate: Vec<f64> = (0..texels)
            .map(|i| if anchor[i] { measured_h[i] } else { reach_h[i] })
            .collect();
        let held: Vec<bool> = (0..texels).map(|i| candidate[i].is_finite()).collect();
        membrane_fill(&mut candidate, &held, &vec![true; texels], r);

        // Every view rendered through it where it sees it.
        let world = texel_world(&patch_frame, r, &candidate);
        let by_colour = colour.test.filter(|_| colour.membership);
        let (member, membership) = if let Some(test) = by_colour {
            // By colour: the colour test's flags of the views through the
            // candidate surface.
            let through = SurfaceHeights {
                patch_frame: patch_frame.clone(),
                r,
                codes: (candidate.iter())
                    .map(|&h| encode_patch_height(h).unwrap_or(PATCH_HEIGHT_EXCLUDED))
                    .collect(),
                world,
                cell: heights.cell.clone(),
            };
            let flags = Self::colour_flags(
                test,
                colour.has_term,
                &through,
                observations,
                views,
                colour.left_out,
                pool,
                &renders_phase,
            )?;
            drop(renders_phase);
            let membership = progress.detail_phase("membership");
            (members_by_colour(&flags, r, &measured), membership)
        } else {
            let renders = self.structure_renders(
                &patch_frame,
                &candidate,
                &world,
                observations,
                views,
                colour.left_out,
                pool,
                &renders_phase,
            )?;
            drop(renders_phase);
            let membership = progress.detail_phase("membership");
            let rendered: Vec<&ViewRender> = renders.iter().collect();
            (members(&rendered, r, &measured), membership)
        };
        let Some(kept) = keep(&member, &measured, &label, &centre_labels, &centre, r) else {
            return Ok(Err(NoSurface::CentreNotSurrounded));
        };

        // The heights: a measured texel kept keeps its own; another takes
        // the cells' height where they measured one, and is filled from its
        // kept neighbours elsewhere.
        let own: Vec<bool> = (0..texels).map(|i| kept[i] && measured[i]).collect();
        let from_cells: Vec<bool> = (0..texels)
            .map(|i| kept[i] && !measured[i] && reach_h[i].is_finite())
            .collect();
        let held: Vec<f64> = (0..texels)
            .map(|i| {
                if own[i] {
                    measured_h[i]
                } else if from_cells[i] {
                    reach_h[i]
                } else {
                    f64::NAN
                }
            })
            .collect();
        let filled = fill_kept(held, &kept, &candidate, r);
        let codes: Vec<i8> = (0..texels)
            .map(|i| {
                if own[i] {
                    heights.codes[i]
                } else if let (true, Some(e)) = (from_cells[i], &extended) {
                    e.codes[i]
                } else if kept[i] {
                    // A fill is a mean of codable heights, so it is codable.
                    encode_patch_height(filled[i]).unwrap_or(PATCH_HEIGHT_EXCLUDED)
                } else {
                    PATCH_HEIGHT_EXCLUDED
                }
            })
            .collect();
        let world = texel_world(&patch_frame, r, &decode(&codes));
        let cell: Vec<usize> = (0..texels)
            .map(|i| {
                if measured[i] {
                    heights.cell[i]
                } else {
                    let g = self.plane.grid(world[i]);
                    self.nearest_cell(g[0], g[1]).unwrap_or(heights.cell[i])
                }
            })
            .collect();
        let finished = SurfaceHeights {
            patch_frame,
            r,
            codes,
            world,
            cell,
        };
        drop(membership);
        let phase = progress.detail_phase("visibility bits");
        let flags = match colour.test {
            Some(test) => Self::colour_flags(
                test,
                colour.has_term,
                &finished,
                observations,
                views,
                colour.left_out,
                pool,
                &phase,
            )?,
            None => Vec::new(),
        };
        // A view flagged over the limit is not one this step takes as a
        // view of the surface: its bits are the geometry's, as are those of
        // a view left out of the fit.
        let over_limit = colour.policy.map_or_else(Vec::new, |policy| {
            policy.over_limit_images(observations, &flags, true)
        });
        let images: Vec<(u32, bool)> = observations
            .iter()
            .map(|o| (o.image, geometry_alone(o, &over_limit, colour.left_out)))
            .collect();
        let flags: Vec<Option<Vec<bool>>> = (flags.into_iter())
            .map(|flags| flags.map(|flags| flags.flag))
            .collect();
        Ok(Ok((
            self.bits(surface, finished, &images, views, &flags),
            over_limit,
        )))
    }

    /// The renders [`members`] reads: every view of `observations` but those
    /// of the images `left_out`, rendered through the candidate surface of
    /// heights `candidate`, whose texels lie at `world`, where it sees it.
    #[allow(clippy::too_many_arguments)]
    fn structure_renders(
        &self,
        patch_frame: &OrientedPatch,
        candidate: &[f64],
        world: &[Vector3<f64>],
        observations: &[ObservedImage],
        views: &[ProjectedImage<'_>],
        left_out: &[u32],
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<Vec<ViewRender>, NormalError> {
        let r = (candidate.len() as f64).sqrt().round() as usize;
        let options = TexelAgreementOptions::default();
        let mut renders = Vec::with_capacity(observations.len());
        for o in observations {
            if left_out.contains(&o.image) {
                continue;
            }
            let Some(view) = views.get(o.image as usize) else {
                continue;
            };
            let agreement_view = TexelAgreementView {
                view: *view,
                keypoint: o.keypoint,
                visible: Self::seen_row(patch_frame, r, candidate, world, view),
            };
            let render = render_view(
                patch_frame,
                candidate,
                &agreement_view,
                &[0.0],
                pool,
                &options,
                progress,
            )
            .map_err(|e| match e {
                RenderError::Cancelled => NormalError::Cancelled,
                RenderError::Photograph(e) => NormalError::from(e),
                // A frame with no normal is no patch frame to measure on.
                RenderError::NoNormal => NormalError::NoPatchFrame,
            })?;
            renders.extend(render);
        }
        Ok(renders)
    }
}

/// The heights of the `kept` texels: `held` where it states one, and
/// elsewhere the membrane fill from those within the kept texels. A piece of
/// the kept texels that holds no held height keeps the `candidate` surface's,
/// which the views were compared at.
fn fill_kept(held: Vec<f64>, kept: &[bool], candidate: &[f64], r: usize) -> Vec<f64> {
    let fixed: Vec<bool> = held.iter().map(|h| h.is_finite()).collect();
    let mut filled = held;
    membrane_fill(&mut filled, &fixed, kept, r);
    for (i, h) in filled.iter_mut().enumerate() {
        if kept[i] && !h.is_finite() {
            *h = candidate[i];
        }
    }
    filled
}

/// The texels kept of `member`, or `None` where they give no surface, in
/// order:
///
/// 1. **Anchoring.** A member is kept where its nearest measured member,
///    through members, lies in the measured component that holds the
///    centre; the measured centre texels are always members, and a centre
///    texel that was not measured never is.
/// 2. **The main piece** ([`main_piece`]): the largest 4-component of the
///    anchored members.
/// 3. **Necks** ([`cut_necks`]).
/// 4. **The centre.** A main piece that holds no centre texel must surround
///    the patch centre after the cut ([`surrounds_centre`]), or there is no
///    surface. Every measured centre texel is kept, with such a piece as an
///    island.
/// 5. **Small holes.** An excluded region that touches no edge of the square
///    and holds no centre texel is included where it holds at most
///    [`SMALL_HOLE_TEXELS_AT_24`] texels at `R = 24`, scaled by `R²`. The
///    hole an island stands in holds its centre texels, so it stays open
///    whatever its size.
fn keep(
    member: &[bool],
    measured: &[bool],
    label: &[usize],
    centre_labels: &[usize],
    centre: &[usize],
    r: usize,
) -> Option<Vec<bool>> {
    let texels = r * r;
    let mut m = member.to_vec();
    for &i in centre {
        m[i] = measured[i];
    }
    let mut source = vec![0usize; texels];
    let mut queue = VecDeque::new();
    for i in 0..texels {
        if m[i] && measured[i] {
            source[i] = label[i];
            queue.push_back(i);
        }
    }
    while let Some(i) = queue.pop_front() {
        for q in neighbours(i, r) {
            if m[q] && source[q] == 0 {
                source[q] = source[i];
                queue.push_back(q);
            }
        }
    }
    let anchored: Vec<bool> = (0..texels)
        .map(|i| m[i] && source[i] != 0 && centre_labels.contains(&source[i]))
        .collect();
    let main = main_piece(&anchored, centre, r);
    let mut kept = cut_necks(&main, centre, r);
    let island = !centre.iter().any(|&i| main[i]);
    if island && !surrounds_centre(&kept, r) {
        return None;
    }
    // Every measured centre texel is kept, also where it meets the rest only
    // at a corner or by a link one texel wide: the stored surface's centre
    // texels must keep the heights whose mean is `0`. An island is put in
    // after the holes are filled, so that the hole around it still holds the
    // centre and is not filled.
    let keep_centre = |kept: &mut [bool]| {
        for &i in centre {
            kept[i] |= measured[i];
        }
    };
    if !island {
        keep_centre(&mut kept);
    }

    let side = r as f64 / 24.0;
    let largest = (SMALL_HOLE_TEXELS_AT_24 * side * side).round() as usize;
    let outside: Vec<bool> = kept.iter().map(|k| !k).collect();
    let holes = components(&outside, r);
    let mut regions: Vec<Vec<usize>> = Vec::new();
    for (i, &l) in holes.iter().enumerate() {
        if l == 0 {
            continue;
        }
        if regions.len() < l {
            regions.resize_with(l, Vec::new);
        }
        regions[l - 1].push(i);
    }
    for region in regions {
        let on_edge = region.iter().any(|&i| {
            let (y, x) = (i / r, i % r);
            y == 0 || x == 0 || y + 1 == r || x + 1 == r
        });
        let holds_centre = region.iter().any(|i| centre.contains(i));
        if !on_edge && !holds_centre && region.len() <= largest {
            for i in region {
                kept[i] = true;
            }
        }
    }
    keep_centre(&mut kept);
    Some(kept)
}

/// The largest 4-component of `mask`: of those of equal size one that holds a
/// centre texel, and otherwise the first in texel order. Nothing where `mask`
/// holds nothing.
fn main_piece(mask: &[bool], centre: &[usize], r: usize) -> Vec<bool> {
    let label = components(mask, r);
    let mut size = vec![0usize; label.iter().max().map_or(0, |&l| l + 1)];
    for &l in label.iter().filter(|&&l| l != 0) {
        size[l] += 1;
    }
    let main = (1..size.len()).max_by_key(|&l| {
        let holds_centre = centre.iter().any(|&i| label[i] == l);
        (size[l], holds_centre, std::cmp::Reverse(l))
    });
    label.iter().map(|&l| Some(l) == main).collect()
}

/// Whether the texels of `piece`, which holds no centre texel, surround the
/// patch centre: the directions from it to their centres leave no gap of half
/// a turn or more. That is so where each texel has another less than half a
/// turn on from it counterclockwise, which the sign of a cross product of
/// whole numbers says exactly.
fn surrounds_centre(piece: &[bool], r: usize) -> bool {
    let doubled = |v: usize| 2 * v as i64 + 1 - r as i64;
    let at: Vec<[i64; 2]> = (0..r * r)
        .filter(|&i| piece[i])
        .map(|i| [doubled(i % r), doubled(i / r)])
        .collect();
    !at.is_empty()
        && at
            .iter()
            .all(|a| at.iter().any(|b| a[0] * b[1] - a[1] * b[0] > 0))
}

/// The 4-component of `mask` that holds a centre texel.
fn component_of(mask: &[bool], centre: &[usize], r: usize) -> Vec<bool> {
    let label = components(mask, r);
    let labels: Vec<usize> = centre
        .iter()
        .filter(|&&i| mask[i])
        .map(|&i| label[i])
        .collect();
    label
        .iter()
        .map(|l| *l != 0 && labels.contains(l))
        .collect()
}

/// Opening by reconstruction: the union of the `s × s` squares that lie
/// inside `mask` (`s` the patch side over [`NECK_SQUARE_FRACTION`], at least
/// 2), its piece that holds a centre texel, and every texel of `mask` within
/// `⌊s / 2⌋` steps of that piece through `mask`, so the rim and corners stay
/// and a link narrower than `s` texels is cut. Where `mask` holds no centre
/// texel, the largest piece of the union ([`main_piece`]) stands in for the
/// one that does. Where there is no such piece, `mask` as it is.
fn cut_necks(mask: &[bool], centre: &[usize], r: usize) -> Vec<bool> {
    let s = ((r as f64 / NECK_SQUARE_FRACTION).round() as usize).max(2);
    if s > r {
        return mask.to_vec();
    }
    let texels = r * r;
    let mut opened = vec![false; texels];
    for y0 in 0..=(r - s) {
        for x0 in 0..=(r - s) {
            if (y0..y0 + s).all(|y| (x0..x0 + s).all(|x| mask[y * r + x])) {
                for y in y0..y0 + s {
                    for x in x0..x0 + s {
                        opened[y * r + x] = true;
                    }
                }
            }
        }
    }
    let core = if centre.iter().any(|&i| mask[i]) {
        component_of(&opened, centre, r)
    } else {
        main_piece(&opened, centre, r)
    };
    if !core.iter().any(|&b| b) {
        return mask.to_vec();
    }
    let reach = s / 2;
    let mut dist = vec![usize::MAX; texels];
    let mut queue = VecDeque::new();
    for i in 0..texels {
        if core[i] {
            dist[i] = 0;
            queue.push_back(i);
        }
    }
    while let Some(i) = queue.pop_front() {
        if dist[i] >= reach {
            continue;
        }
        for q in neighbours(i, r) {
            if mask[q] && dist[q] == usize::MAX {
                dist[q] = dist[i] + 1;
                queue.push_back(q);
            }
        }
    }
    dist.iter().map(|&d| d != usize::MAX).collect()
}

#[cfg(test)]
mod tests;
