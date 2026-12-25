// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The region rule of clearing inconsistent colour: which texels of a view
//! are flagged given the bar on `q` and the minimum region, and how the two
//! are read from a reconstruction's own near-identical view pairs.
//!
//! `specs/core/reconstruction/clear-inconsistent-colour.md` § "The region
//! rule" is the design.

use crate::numeric::{quantile, quantile_in_place};

use super::statistic::{compare, Compared, ErrorModel, View};
use super::ClearInconsistentColourOptions;

/// The cap on a texel's `q` in the strength of a flagged region, by which
/// the views of a point are ordered: one extreme texel does not outrank a
/// large region.
const STRENGTH_CAP: f32 = 50.0;

/// A view is flagged in the same pass as the strongest where its region is
/// at least this share as strong.
const FLAG_TOGETHER_SHARE: f32 = 0.5;

/// The fewest texels a null view is compared on, at a resolution of 24,
/// scaled with the texel count.
const MIN_NULL_TEXELS_AT_24: usize = 100;

/// The fewest compared texels of a null view at the resolution `r`.
pub(super) fn min_null_texels(r: usize) -> usize {
    (MIN_NULL_TEXELS_AT_24 * r * r).div_ceil(24 * 24)
}

/// The 4-connected regions of `mask` on the `r × r` grid, as a label per
/// texel (`usize::MAX` off the mask) and each region's size.
fn regions(mask: &[bool], r: usize) -> (Vec<usize>, Vec<usize>) {
    let mut label = vec![usize::MAX; mask.len()];
    let mut sizes = Vec::new();
    let mut stack = Vec::new();
    for start in 0..mask.len() {
        if !mask[start] || label[start] != usize::MAX {
            continue;
        }
        let id = sizes.len();
        let mut size = 0;
        label[start] = id;
        stack.push(start);
        while let Some(t) = stack.pop() {
            size += 1;
            let (y, x) = (t / r, t % r);
            let mut visit = |n: usize| {
                if mask[n] && label[n] == usize::MAX {
                    label[n] = id;
                    stack.push(n);
                }
            };
            if x > 0 {
                visit(t - 1);
            }
            if x + 1 < r {
                visit(t + 1);
            }
            if y > 0 {
                visit(t - r);
            }
            if y + 1 < r {
                visit(t + r);
            }
        }
        sizes.push(size);
    }
    (label, sizes)
}

/// The size of the largest 4-connected region of `mask`.
pub(super) fn largest_region(mask: &[bool], r: usize) -> usize {
    regions(mask, r).1.into_iter().max().unwrap_or(0)
}

/// The union of the 4-connected regions of `mask` that hold at least
/// `min_region` texels.
pub(super) fn regions_at_least(mask: &[bool], r: usize, min_region: usize) -> Vec<bool> {
    let (label, sizes) = regions(mask, r);
    label
        .iter()
        .map(|&id| id != usize::MAX && sizes[id] >= min_region)
        .collect()
}

/// What the rule finds of one point's views.
#[derive(Debug, Clone)]
pub(super) struct Flagged {
    /// Per view and texel: whether it is flagged.
    pub flag: Vec<Vec<bool>>,
    /// The last pass's reading of each view, against the consensus of the
    /// texels that are not flagged.
    pub compared: Vec<Compared>,
}

/// The texels of `compared` over the bar that lie in regions of at least
/// `min_region` texels.
fn over_bar(compared: &Compared, r: usize, bar: f32, min_region: usize) -> Vec<bool> {
    let over: Vec<bool> = (compared.ok.iter().zip(&compared.q))
        .map(|(&ok, &q)| ok && q > bar)
        .collect();
    if over.iter().filter(|&&o| o).count() < min_region {
        return vec![false; over.len()];
    }
    regions_at_least(&over, r, min_region)
}

/// Per texel, whether `view` can be in the consensus of its point's other
/// views there: it is read there, and is not left out.
fn consensus_texels(view: &View) -> Vec<bool> {
    if view.left_out {
        vec![false; view.read.len()]
    } else {
        view.read.clone()
    }
}

/// Apply the rule to the views of one point.
///
/// Views are flagged a few at a time, the strongest first: each pass reads
/// every view against the consensus of the texels not yet flagged, takes
/// the view whose new region is strongest (the sum of `q`, capped per texel,
/// over it) with every view at least half as strong, never more than a
/// third of the views, and takes their regions out of the consensus. Then
/// every view is read twice more against the consensus of the texels that
/// are not flagged, and its flags are those of the last reading alone. With
/// few views this keeps one view's difference from being charged to the
/// others.
///
/// A view that is left out ([`View::left_out`]) is in no consensus, and is
/// not among the views flagged a few at a time or counted in the third. Its
/// flags are those of the last reading, as every view's are, so the flags of
/// the other views are the ones they have without it.
pub(super) fn flag_point(
    views: &[&View],
    r: usize,
    model: &ErrorModel,
    bar: f32,
    min_region: usize,
) -> Flagged {
    let n = views.len();
    let read: Vec<&[bool]> = views.iter().map(|view| view.read.as_slice()).collect();
    let left_out: Vec<bool> = views.iter().map(|view| view.left_out).collect();
    let kept: Vec<usize> = (0..n).filter(|&j| !left_out[j]).collect();
    let mut flag: Vec<Vec<bool>> = vec![vec![false; r * r]; n];
    let mut members: Vec<Vec<bool>> = views.iter().map(|view| consensus_texels(view)).collect();
    for _ in 0..kept.len() {
        let compared = {
            let refs: Vec<&[bool]> = members.iter().map(Vec::as_slice).collect();
            compare(views, &read, &refs, &left_out, r, model)
        };
        let mut candidates: Vec<(f32, usize, Vec<bool>)> = Vec::new();
        for &j in &kept {
            let new = Compared {
                q: compared[j].q.clone(),
                level: Vec::new(),
                ok: (compared[j].ok.iter().zip(&flag[j]))
                    .map(|(&ok, &flagged)| ok && !flagged)
                    .collect(),
            };
            let region = over_bar(&new, r, bar, min_region);
            if region.iter().any(|&f| f) {
                let strength: f32 = (region.iter().zip(&compared[j].q))
                    .filter(|(&f, _)| f)
                    .map(|(_, &q)| q.min(STRENGTH_CAP))
                    .sum();
                candidates.push((strength, j, region));
            }
        }
        if candidates.is_empty() {
            break;
        }
        let top = candidates.iter().map(|c| c.0).fold(0.0_f32, f32::max);
        candidates.retain(|c| c.0 >= FLAG_TOGETHER_SHARE * top);
        candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        candidates.truncate((kept.len() / 3).max(1));
        for (_, j, region) in candidates {
            for t in 0..r * r {
                if region[t] {
                    flag[j][t] = true;
                    members[j][t] = false;
                }
            }
        }
    }
    let mut compared = Vec::new();
    for _ in 0..2 {
        compared = {
            let refs: Vec<&[bool]> = members.iter().map(Vec::as_slice).collect();
            compare(views, &read, &refs, &left_out, r, model)
        };
        flag = compared
            .iter()
            .map(|view| over_bar(view, r, bar, min_region))
            .collect();
        members = (views.iter().zip(&flag))
            .map(|(view, flag)| {
                (consensus_texels(view).iter().zip(flag))
                    .map(|(&member, &flagged)| member && !flagged)
                    .collect()
            })
            .collect();
    }
    Flagged { flag, compared }
}

/// [`flag_point`] with the rule of a two-view point: with two views nothing
/// says which one differs, so every texel the rule flags in either goes to
/// the view that is not `reference` (an index into `views`), and to that one
/// alone, which leaves the stored bitmap whole. With more views, or where
/// neither of two views is the reference, each view keeps the flags the rule
/// gives it. Views that are left out are not counted and keep theirs.
pub(super) fn flag_views(
    views: &[&View],
    reference: Option<usize>,
    r: usize,
    model: &ErrorModel,
    bar: f32,
    min_region: usize,
) -> Flagged {
    let mut flagged = flag_point(views, r, model, bar, min_region);
    let kept: Vec<usize> = (0..views.len()).filter(|&k| !views[k].left_out).collect();
    let pair = match (kept.as_slice(), reference) {
        (&[a, b], Some(reference)) if reference == a => Some((a, b)),
        (&[a, b], Some(reference)) if reference == b => Some((b, a)),
        _ => None,
    };
    if let Some((reference, other)) = pair {
        for t in 0..r * r {
            if flagged.flag[reference][t] {
                flagged.flag[reference][t] = false;
                flagged.flag[other][t] = true;
                if !flagged.compared[other].ok[t] {
                    // The other view was not compared here in the last
                    // pass, the reference's texel being out of its
                    // consensus: its difference is the reference's,
                    // reversed.
                    flagged.compared[other].ok[t] = true;
                    flagged.compared[other].level[t] = -flagged.compared[reference].level[t];
                }
            }
        }
    }
    flagged
}

/// One view of the null: its `q` and where it was compared.
#[derive(Debug, Clone)]
pub(super) struct NullView {
    pub q: Vec<f32>,
    pub ok: Vec<bool>,
}

/// The near-identical pairs among `views`: each view with the view nearest
/// it in viewing direction, where the two directions are within
/// `pair_max_angle_deg` and the two scales within `pair_max_scale_ratio`, a
/// pair that is each other's nearest once.
pub(super) fn near_identical_pairs(
    views: &[&View],
    options: &ClearInconsistentColourOptions,
) -> Vec<(usize, usize)> {
    let n = views.len();
    let cos_max = options.pair_max_angle_deg.to_radians().cos();
    let scale = |j: usize| {
        let s = f64::from(views[j].scale);
        if s.is_finite() {
            s
        } else {
            1.0
        }
    };
    let nearest = |a: usize| -> Option<(usize, f64)> {
        let mut best: Option<(usize, f64)> = None;
        for b in (0..n).filter(|&b| b != a) {
            let (sa, sb) = (scale(a), scale(b));
            if sa.max(sb) / sa.min(sb).max(1e-6) > options.pair_max_scale_ratio {
                continue;
            }
            let (da, db) = (views[a].direction, views[b].direction);
            let cos = da[0] * db[0] + da[1] * db[1] + da[2] * db[2];
            if best.is_none_or(|(_, c)| cos > c) {
                best = Some((b, cos));
            }
        }
        best
    };
    let mut pairs = Vec::new();
    for a in 0..n {
        let Some((b, cos)) = nearest(a) else {
            continue;
        };
        if cos < cos_max || (b < a && nearest(b).is_some_and(|(back, _)| back == a)) {
            continue;
        }
        pairs.push((a, b));
    }
    pairs
}

/// The null views of one point from its near-identical pairs: the first view
/// of each pair read against the second, exactly as a view with one other
/// view is read, whether or not either is left out: the pairs and what is read
/// of them do not turn on which views are, but for the view-direction terms
/// they are compared through.
pub(super) fn pair_null_views(
    views: &[&View],
    r: usize,
    model: &ErrorModel,
    options: &ClearInconsistentColourOptions,
) -> Vec<NullView> {
    near_identical_pairs(views, options)
        .into_iter()
        .filter_map(|(a, b)| {
            let pair = [views[a], views[b]];
            let read = [views[a].read.as_slice(), views[b].read.as_slice()];
            let first = compare(&pair, &read, &read, &[false; 2], r, model).swap_remove(0);
            null_view(first, r)
        })
        .collect()
}

/// The null views of one point where the reconstruction has too few
/// near-identical pairs: every view, a left-out one too, read against the
/// consensus of all the others that are not left out.
pub(super) fn all_null_views(views: &[&View], r: usize, model: &ErrorModel) -> Vec<NullView> {
    let read: Vec<&[bool]> = views.iter().map(|view| view.read.as_slice()).collect();
    let members: Vec<Vec<bool>> = views.iter().map(|view| consensus_texels(view)).collect();
    let members: Vec<&[bool]> = members.iter().map(Vec::as_slice).collect();
    let left_out: Vec<bool> = views.iter().map(|view| view.left_out).collect();
    compare(views, &read, &members, &left_out, r, model)
        .into_iter()
        .filter_map(|view| null_view(view, r))
        .collect()
}

fn null_view(compared: Compared, r: usize) -> Option<NullView> {
    (compared.ok.iter().filter(|&&ok| ok).count() >= min_null_texels(r)).then_some(NullView {
        q: compared.q,
        ok: compared.ok,
    })
}

/// The bar on `q` and the minimum region from the null views: the
/// `texel_quantile` quantile of `q` over their compared texels, and one
/// texel more than the `view_quantile` quantile, over the null views, of the
/// largest 4-connected region of texels over the bar. With no null view
/// nothing can be flagged: the bar is infinite.
pub(super) fn bars(
    null: &[NullView],
    r: usize,
    options: &ClearInconsistentColourOptions,
) -> (f32, usize) {
    let mut q: Vec<f32> = null
        .iter()
        .flat_map(|view| {
            (view.q.iter().zip(&view.ok))
                .filter(|(_, &ok)| ok)
                .map(|(&q, _)| q)
        })
        .collect();
    if q.is_empty() {
        return (f32::INFINITY, r * r + 1);
    }
    let bar = quantile_in_place(&mut q, options.texel_quantile);
    let largest: Vec<f64> = null
        .iter()
        .map(|view| {
            let over: Vec<bool> = (view.q.iter().zip(&view.ok))
                .map(|(&q, &ok)| ok && q > bar)
                .collect();
            largest_region(&over, r) as f64
        })
        .collect();
    let min_region = quantile(&largest, options.view_quantile).floor() as usize + 1;
    (bar, min_region)
}
