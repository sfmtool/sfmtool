// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The rules over a patch's texels: how many of them agree, which of them
//! are kept, whether a larger square holds up, and which a photograph shows.
//! Each map has one entry per texel, row by row, a score being `NaN` where the
//! photograph does not judge the texel.

use crate::bench::normal::components;

use super::RESOLUTION;

/// The texels of a patch.
pub(super) const TEXELS: usize = RESOLUTION * RESOLUTION;
/// The fewest judged texels a share is taken over.
const MIN_JUDGED: usize = 20;
/// The share of the photographs judging a texel that must agree for it to be
/// kept.
const AGREEING_JUDGES: f64 = 0.6;
/// The photographs that must judge a texel, or all of them where there are
/// fewer.
const JUDGES: usize = 3;
/// How much smaller than the smaller square's share of agreeing texels the
/// larger one's may be on the same area.
const MAX_SHARE_FALL: f64 = 0.1;
/// How much smaller than the smaller square's share of agreeing texels the
/// larger one's may be outside the smaller square.
const MAX_RING_FALL: f64 = 0.2;

/// The share of the judged texels that score over `bar`, `NaN` with fewer
/// than [`MIN_JUDGED`].
pub(super) fn agreeing_share(scores: impl Iterator<Item = f32>, bar: f32) -> f64 {
    let (mut judged, mut agree) = (0usize, 0usize);
    for z in scores.filter(|z| !z.is_nan()) {
        judged += 1;
        agree += usize::from(z > bar);
    }
    if judged < MIN_JUDGED {
        return f64::NAN;
    }
    agree as f64 / judged as f64
}

/// Whether the larger square, `large` with the texel scores of each judging
/// photograph, holds up against the smaller one, `small`, `ratio` times
/// smaller about the same centre: on the smaller square's area its share of
/// agreeing texels is no more than [`MAX_SHARE_FALL`] smaller, and outside it
/// no more than [`MAX_RING_FALL`] smaller than the whole smaller square's.
/// `pairs` holds each photograph's scores on both.
pub(super) fn holds_up(pairs: &[(&[f32], &[f32])], ratio: f64, bar: f32) -> bool {
    let centre = |k: usize| (k as f64 + 0.5) / (RESOLUTION as f64 / 2.0) - 1.0;
    let inner: Vec<usize> = (0..RESOLUTION)
        .filter(|&k| centre(k).abs() < 1.0 / ratio)
        .collect();
    let halved = (ratio - 2.0).abs() < 0.01;
    // The smaller square's texels under each texel of the larger one: the four
    // it covers at twice the size, and the one under its centre otherwise.
    let under = |k: usize| -> [usize; 2] {
        if halved {
            let first = 2 * (k - inner[0]);
            [first, first + 1]
        } else {
            let at = ((centre(k) * ratio + 1.0) * RESOLUTION as f64 / 2.0) as usize;
            [at.min(RESOLUTION - 1); 2]
        }
    };
    let (mut on_both, mut on_small, mut ring) = (Vec::new(), Vec::new(), Vec::new());
    for (small, large) in pairs {
        for row in 0..RESOLUTION {
            for col in 0..RESOLUTION {
                let z = large[row * RESOLUTION + col];
                if !(inner.contains(&row) && inner.contains(&col)) {
                    ring.push(z);
                    continue;
                }
                let (mut sum, mut n) = (0.0, 0);
                for r in under(row) {
                    for c in under(col) {
                        let small = small[r * RESOLUTION + c];
                        if !small.is_nan() {
                            sum += small;
                            n += 1;
                        }
                    }
                }
                if n > 0 && !z.is_nan() {
                    on_both.push(z);
                    on_small.push(sum / n as f32);
                }
            }
        }
    }
    let whole_small = agreeing_share(pairs.iter().flat_map(|(s, _)| s.iter().copied()), bar);
    let share = |scores: Vec<f32>| agreeing_share(scores.into_iter(), bar);
    share(on_both) >= share(on_small) - MAX_SHARE_FALL && share(ring) >= whole_small - MAX_RING_FALL
}

/// How many of the texels within `reach` of `k` `set` marks, and how many
/// there are on the patch.
fn around(k: usize, reach: usize, set: impl Fn(usize) -> bool) -> (usize, usize) {
    let (row, col) = (k / RESOLUTION, k % RESOLUTION);
    let span = |at: usize| at.saturating_sub(reach)..(at + reach + 1).min(RESOLUTION);
    let (mut marked, mut all) = (0, 0);
    for r in span(row) {
        for c in span(col) {
            all += 1;
            marked += usize::from(set(r * RESOLUTION + c));
        }
    }
    (marked, all)
}

/// The texels of `mask` that lie in a 3 × 3 square of it: a morphological
/// opening.
fn opened(mask: &[bool]) -> Vec<bool> {
    let core: Vec<bool> = (0..TEXELS)
        .map(|k| around(k, 1, |j| mask[j]).0 == 9)
        .collect();
    (0..TEXELS)
        .map(|k| around(k, 1, |j| core[j]).0 > 0)
        .collect()
}

/// The kept part of a patch: the connected texels about its centre on which
/// the judging photographs agree and which the measured surface `included`
/// includes.
///
/// A texel is kept where enough of them judge it and [`AGREEING_JUDGES`] of
/// those agree. One that too few judge is kept where more than half of the 3 ×
/// 3 about it is. Parts narrower than three texels are dropped, and the holes
/// inside the rest filled but for texels the photographs disagree on.
pub(super) fn kept_part(judges: &[&[f32]], included: &[bool], bar: f32) -> Vec<bool> {
    let needed = JUDGES.min(judges.len());
    let mut agreed = vec![false; TEXELS];
    let mut refused = vec![false; TEXELS];
    for k in 0..TEXELS {
        let judged = judges.iter().filter(|z| !z[k].is_nan()).count();
        let agree = judges.iter().filter(|z| z[k] > bar).count();
        if !included[k] {
            refused[k] = true;
        } else if judged >= needed && judged > 0 {
            agreed[k] = agree as f64 >= AGREEING_JUDGES * judged as f64;
            refused[k] = !agreed[k];
        }
    }
    let open = opened(
        &(0..TEXELS)
            .map(|k| agreed[k] || (!refused[k] && 2 * around(k, 1, |j| agreed[j]).0 > 9))
            .collect::<Vec<_>>(),
    );
    let label = components(&open, RESOLUTION);
    // The part with the most of the 16 texels about the centre.
    let middle = RESOLUTION / 2 - 2..RESOLUTION / 2 + 2;
    let mut votes: Vec<usize> = middle
        .clone()
        .flat_map(|row| middle.clone().map(move |col| row * RESOLUTION + col))
        .map(|k| label[k])
        .filter(|&l| l > 0)
        .collect();
    votes.sort_unstable();
    let Some(part) = votes
        .chunk_by(|a, b| a == b)
        .max_by(|a, b| a.len().cmp(&b.len()).then(b[0].cmp(&a[0])))
        .map(|same| same[0])
    else {
        return vec![false; TEXELS];
    };
    // A hole is what no way through the rest of the square joins to its edge.
    let outside: Vec<bool> = label.iter().map(|&l| l != part).collect();
    let outside = components(&outside, RESOLUTION);
    let at_edge: Vec<usize> = (0..TEXELS)
        .filter(|k| {
            let (row, col) = (k / RESOLUTION, k % RESOLUTION);
            row == 0 || col == 0 || row == RESOLUTION - 1 || col == RESOLUTION - 1
        })
        .map(|k| outside[k])
        .filter(|&l| l > 0)
        .collect();
    (0..TEXELS)
        .map(|k| {
            included[k] && (label[k] == part || (!refused[k] && !at_edge.contains(&outside[k])))
        })
        .collect()
}

/// The kept texels a photograph shows: those that agree in it, and those with
/// no texture among them, without single texels and without the ones `hidden`
/// says a nearer point covers. `scores` are its texels' scores.
pub(super) fn shown_part(kept: &[bool], scores: &[f32], hidden: &[bool], bar: f32) -> Vec<bool> {
    /// The share of the judged texels about one that must agree.
    const AGREEING_NEIGHBOURS: f64 = 0.6;
    /// And for one that does not agree itself.
    const AGREEING_NEIGHBOURS_OF_ONE_THAT_DOES_NOT: f64 = 0.8;
    let judged = |k: usize| kept[k] && !scores[k].is_nan();
    let agree = |k: usize| judged(k) && scores[k] > bar;
    let shown: Vec<bool> = (0..TEXELS)
        .map(|k| {
            let share = around(k, 2, agree).0 as f64 / around(k, 2, judged).0.max(1) as f64;
            kept[k]
                && !hidden[k]
                && share >= AGREEING_NEIGHBOURS
                && (!judged(k) || agree(k) || share >= AGREEING_NEIGHBOURS_OF_ONE_THAT_DOES_NOT)
        })
        .collect();
    let open = opened(&shown);
    (0..TEXELS).map(|k| open[k] && kept[k]).collect()
}

/// `marked` with the texels beside each marked one.
pub(super) fn widened(marked: &[bool]) -> Vec<bool> {
    (0..TEXELS)
        .map(|k| around(k, 1, |j| marked[j]).0 > 0)
        .collect()
}

/// The share of texels `mask` marks.
pub(super) fn share_of(mask: &[bool]) -> f64 {
    mask.iter().filter(|m| **m).count() as f64 / mask.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    const BAR: f32 = 0.6;

    /// Scores of `high` where `part` says and `low` elsewhere.
    fn scores(part: impl Fn(usize, usize) -> bool, high: f32, low: f32) -> Vec<f32> {
        (0..TEXELS)
            .map(|k| {
                if part(k / RESOLUTION, k % RESOLUTION) {
                    high
                } else {
                    low
                }
            })
            .collect()
    }

    #[test]
    fn the_kept_part_is_the_agreeing_one_about_the_centre() {
        let everywhere = vec![true; TEXELS];
        // The left 16 columns agree; so does a part at the right edge that
        // nothing joins to the centre; one texel in the middle has no score,
        // and one is refused.
        let hole = (12, 12);
        let refused = (5, 5);
        let mut a = scores(|_, c| !(16..=20).contains(&c), 0.9, 0.1);
        a[hole.0 * RESOLUTION + hole.1] = f32::NAN;
        a[refused.0 * RESOLUTION + refused.1] = 0.1;
        let kept = kept_part(&[&a, &a, &a], &everywhere, BAR);
        for (k, kept) in kept.iter().enumerate() {
            let at = (k / RESOLUTION, k % RESOLUTION);
            if at == refused || at.1 >= 16 {
                assert!(!kept, "{at:?}");
            }
        }
        assert!(kept[hole.0 * RESOLUTION + hole.1]);
        assert!(kept[20 * RESOLUTION + 3]);
        // Two of three photographs agree: kept. One of three: not.
        let none = scores(|_, _| false, 0.9, 0.1);
        let all = scores(|_, _| true, 0.9, 0.1);
        assert_eq!(
            share_of(&kept_part(&[&all, &all, &none], &everywhere, BAR)),
            1.0
        );
        assert_eq!(
            share_of(&kept_part(&[&all, &none, &none], &everywhere, BAR)),
            0.0
        );
        // Never a texel the surface leaves out.
        let half: Vec<bool> = (0..TEXELS).map(|k| k % RESOLUTION < 14).collect();
        let kept = kept_part(&[&all, &all, &all], &half, BAR);
        assert_eq!(kept, half);
    }

    #[test]
    fn a_larger_square_holds_up_while_its_scores_do() {
        let all = scores(|_, _| true, 0.9, 0.1);
        let middle = scores(
            |r, c| (6..18).contains(&r) && (6..18).contains(&c),
            0.9,
            0.1,
        );
        let outside = scores(
            |r, c| !((6..18).contains(&r) && (6..18).contains(&c)),
            0.9,
            0.1,
        );
        assert!(holds_up(&[(&all, &all)], 2.0, BAR));
        // Agreement in the middle alone fails outside it, and the other way
        // round.
        assert!(!holds_up(&[(&all, &middle)], 2.0, BAR));
        assert!(!holds_up(&[(&all, &outside)], 2.0, BAR));
        assert!(holds_up(&[(&all, &all)], 2f64.sqrt(), BAR));
        assert!(!holds_up(&[(&all, &middle)], 2f64.sqrt(), BAR));
        // With nothing judged there is nothing that holds up.
        let none = vec![f32::NAN; TEXELS];
        assert!(!holds_up(&[(&all, &none)], 2.0, BAR));
    }

    #[test]
    fn a_photograph_shows_what_agrees_and_is_not_hidden() {
        let kept = vec![true; TEXELS];
        let mut z = scores(|r, _| r < 12, 0.9, 0.1);
        // Inside the agreeing part, a texel with no texture is shown.
        z[5 * RESOLUTION + 5] = f32::NAN;
        let clear = vec![false; TEXELS];
        let shown = shown_part(&kept, &z, &clear, BAR);
        assert!(shown[5 * RESOLUTION + 5] && shown[2 * RESOLUTION + 20]);
        assert!(!shown[18 * RESOLUTION + 5]);
        let hidden: Vec<bool> = (0..TEXELS).map(|k| k % RESOLUTION < 8).collect();
        let shown = shown_part(&kept, &z, &hidden, BAR);
        assert!(!shown[5 * RESOLUTION + 5] && shown[2 * RESOLUTION + 20]);
    }
}
