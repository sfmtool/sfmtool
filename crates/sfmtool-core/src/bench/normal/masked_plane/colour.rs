// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! One view's reading of every cell against the reference by colour: what
//! [`cells`](super::cells) reads by ZNCC, read through the reconstruction's
//! colour model for a point whose every view the colour test judges
//! (`specs/core/bench/masked-plane-normal.md` § "The colour reading").
//!
//! The two crops are taken into the common colour space and compared as they
//! are, with no mean or contrast taken out of either. The **misfit** of a
//! window of the reference against a window of the view is the mean, over
//! the samples both read and the three planes of the level-and-chroma basis,
//! of the squared difference over its expected variance
//! ([`ColourTest::pair`]): `1` is a difference as large as the colour test
//! expects of two views of one surface. A view's offset and each cell's
//! shift are the displacements of least misfit, where the ZNCC reading takes
//! those of greatest ZNCC. A cell's shift is measured where the colour
//! test's bar does not say the view shows something else there, and its
//! information is the reference's structure tensor in the same units over
//! the misfit left at the best shift.

use nalgebra::Vector3;

use crate::progress::Progress;
use crate::reconstruction::inconsistent_colour::{
    ColourCrop, ColourPair, ColourTest, MAX_FLAGGED_SHARE_FLAT, MAX_FLAGGED_SHARE_SURFACE,
};

use super::super::pairwise_flow::crops::Crop;
use super::super::pairwise_flow::model::CommonPlane;
use super::super::pairwise_flow::texture::{eigen, floored, significant, Sym2};
use super::cells::{
    parabola, parallax_of, quad, rank, CellGrid, ViewCells, GRADIENT_NOISE_GAIN, RANK_EPS,
};
use super::MaskedPlaneNormalOptions;

/// What the step does with what the colour test flags: the bar a sample or a
/// texel is flagged over, and the flagged share over which a view is not
/// taken as a view of the surface. Every such decision of a run reads the
/// one policy the run carries: a cell's shift in a view is not measured
/// where the view is over the limit within the cell, and a view over the
/// limit on the measured surface keeps the bits the geometry gives it and
/// is left out of the fit.
///
/// [`Self::STRICT`] is the only policy: the test's own bar, and the limits
/// clearing inconsistent colour retires a view at.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FlaggedViewPolicy {
    /// The flagged share over which a view read through a measured surface,
    /// or within a cell of the plane, is over the limit.
    max_flagged_share_surface: f32,
    /// The flagged share over which a view read on a flat square is over
    /// the limit.
    max_flagged_share_flat: f32,
}

impl FlaggedViewPolicy {
    /// The test's bar as it is, [`MAX_FLAGGED_SHARE_SURFACE`] and
    /// [`MAX_FLAGGED_SHARE_FLAT`].
    pub(crate) const STRICT: Self = Self {
        max_flagged_share_surface: MAX_FLAGGED_SHARE_SURFACE,
        max_flagged_share_flat: MAX_FLAGGED_SHARE_FLAT,
    };

    /// The bar on `q` a sample is flagged over, given the reconstruction's
    /// colour test.
    pub(crate) fn bar(&self, test: &ColourTest) -> f32 {
        test.bar()
    }

    /// Whether a view flagged at `flagged` of the `compared` places it was
    /// compared at is over the limit: that of a view read through a
    /// measured surface where `measured`, and of one read on a flat square
    /// otherwise.
    pub(crate) fn over_limit(&self, flagged: usize, compared: usize, measured: bool) -> bool {
        let limit = if measured {
            self.max_flagged_share_surface
        } else {
            self.max_flagged_share_flat
        };
        flagged as f32 > limit * compared as f32
    }
}

/// The least share of a window's samples that the reference and the view
/// must both read for the window's misfit to be read: a majority. A sample
/// is not read off the photograph.
const MIN_READ_SHARE: f64 = 0.5;

/// The share of the expected variance's noise that is the reference's own:
/// the noise of a difference of two views is the sum of the two, and the two
/// are taken as equal.
const REFERENCE_NOISE_SHARE: f64 = 0.5;

/// A cell's texture counts as none, and its match at the plane is not read,
/// where the reference's variance over it, in expected-error units, is at or
/// under this.
const MIN_CONTRAST: f64 = 1e-9;

/// The crop `crop` of a view of image `image` in the common colour space,
/// to stand as the reading's reference where `as_reference`; `None` where
/// it was rendered without its stored samples or `test` does not judge the
/// image.
pub(super) fn colour_crop(
    test: &ColourTest,
    image: u32,
    crop: &Crop,
    as_reference: bool,
) -> Option<ColourCrop> {
    let stored = crop.stored.as_ref()?;
    test.crop(
        image,
        crop.image.width() as usize,
        &stored.rgb,
        &stored.positions,
        &stored.clipped,
        stored.scale,
        as_reference,
    )
}

/// The reference of a pair as the search sums it: each sample's three planes
/// and their weights in four lanes, the fourth zero, so that a sample's
/// weighted squared difference is one operation on four values.
struct Lanes {
    side: usize,
    reference: Vec<[f32; 4]>,
    weight: Vec<[f32; 4]>,
}

/// `value` in four lanes, the fourth zero.
fn lanes(value: [f32; 3]) -> [f32; 4] {
    [value[0], value[1], value[2], 0.0]
}

impl Lanes {
    fn of(pair: &ColourPair) -> Lanes {
        Lanes {
            side: pair.side,
            reference: pair.reference.iter().map(|&r| lanes(r)).collect(),
            weight: pair.weight.iter().map(|&w| lanes(w)).collect(),
        }
    }
}

/// The misfit of the reference's window at `origin` (its top-left sample)
/// of `size` against the window of `view` (`view_side` samples a side, read
/// where `view_read`) at `view_origin`: the mean over the samples both read
/// and the three planes of the squared difference over its expected
/// variance. `NaN` where fewer than [`MIN_READ_SHARE`] of the samples are
/// read by both.
///
/// `all_read` says that both windows are read at every sample, which a
/// caller knows from a [`ReadCounts`] of each.
///
/// A search for the least misfit passes the least it has found as
/// `abandon_over`: the sum is given up, and infinity returned, once it
/// shows the misfit to be over that whatever the rows left hold. Infinity
/// never abandons.
#[allow(clippy::too_many_arguments)]
fn window_misfit(
    pair: &Lanes,
    origin: [usize; 2],
    size: [usize; 2],
    view: &[[f32; 4]],
    view_read: &[bool],
    view_side: usize,
    view_origin: [usize; 2],
    all_read: bool,
    abandon_over: f64,
) -> f64 {
    // The sum the whole window's misfit would be over `abandon_over` at,
    // were every sample read.
    let give_up = (abandon_over * (3 * size[0] * size[1]) as f64) as f32;
    let (mut sum, mut count) = (0.0_f32, 0usize);
    for y in 0..size[1] {
        let a = (origin[1] + y) * pair.side + origin[0];
        let b = (view_origin[1] + y) * view_side + view_origin[0];
        let weights = &pair.weight[a..a + size[0]];
        let reference = &pair.reference[a..a + size[0]];
        let seen = &view[b..b + size[0]];
        let mut row = [0.0_f32; 4];
        if all_read {
            // Every sample of both windows is read: no test per sample.
            for ((w, r), v) in weights.iter().zip(reference).zip(seen) {
                for lane in 0..4 {
                    let d = v[lane] - r[lane];
                    row[lane] += w[lane] * d * d;
                }
            }
        } else {
            let read = &view_read[b..b + size[0]];
            for (((w, r), v), &read) in weights.iter().zip(reference).zip(seen).zip(read) {
                // A reference sample that is not read has no weight.
                if !read || w[0] == 0.0 {
                    continue;
                }
                for lane in 0..4 {
                    let d = v[lane] - r[lane];
                    row[lane] += w[lane] * d * d;
                }
                count += 1;
            }
        }
        sum += (row[0] + row[1]) + (row[2] + row[3]);
        if sum > give_up {
            return f64::INFINITY;
        }
    }
    if all_read {
        return f64::from(sum) / (3 * size[0] * size[1]) as f64;
    }
    let enough = (MIN_READ_SHARE * (size[0] * size[1]) as f64)
        .ceil()
        .max(1.0) as usize;
    if count >= enough {
        f64::from(sum) / (3 * count) as f64
    } else {
        f64::NAN
    }
}

/// How many samples of a square grid are read in any window of it: a
/// summed-area table of the grid's read flags.
struct ReadCounts {
    side: usize,
    sums: Vec<u32>,
}

impl ReadCounts {
    fn new(read: &[bool], side: usize) -> ReadCounts {
        let stride = side + 1;
        let mut sums = vec![0u32; stride * stride];
        for y in 0..side {
            let mut row = 0u32;
            for x in 0..side {
                row += u32::from(read[y * side + x]);
                sums[(y + 1) * stride + x + 1] = sums[y * stride + x + 1] + row;
            }
        }
        ReadCounts { side, sums }
    }

    /// Whether every sample of the window at `origin` of `size` is read.
    fn all(&self, origin: [usize; 2], size: [usize; 2]) -> bool {
        let stride = self.side + 1;
        let at = |x: usize, y: usize| self.sums[y * stride + x];
        let (x0, y0, x1, y1) = (
            origin[0],
            origin[1],
            origin[0] + size[0],
            origin[1] + size[1],
        );
        (at(x1, y1) + at(x0, y0)) - (at(x1, y0) + at(x0, y1)) == (size[0] * size[1]) as u32
    }
}

/// The misfit at every whole shift within `reach` of zero, row-major: `NaN`
/// where it is not read, and infinity where the search gave the shift up as
/// worse than one it had read.
struct Misfits {
    reach: i64,
    values: Vec<f64>,
    /// The whole shift of least misfit and its misfit, the shift nearest
    /// zero on a tie; `None` where no shift is read.
    best: Option<([i64; 2], f64)>,
}

impl Misfits {
    /// The whole shifts within `reach` of zero, from zero outward: the order
    /// [`Self::search`] reads them in, so that a low misfit is found early.
    fn order(reach: i64) -> Vec<[i64; 2]> {
        let w = 2 * reach + 1;
        let mut order: Vec<[i64; 2]> = (0..w * w).map(|k| [k % w - reach, k / w - reach]).collect();
        order.sort_by_key(|&[dx, dy]| (dx * dx + dy * dy, dy, dx));
        order
    }

    /// Every whole shift of `order` ([`Self::order`] of `reach`) read by
    /// `misfit(shift, least)`, `least` the least misfit read so far, which
    /// the reading may give a worse shift up at.
    fn search(reach: i64, order: &[[i64; 2]], misfit: impl Fn([i64; 2], f64) -> f64) -> Misfits {
        let w = 2 * reach + 1;
        let mut values = vec![f64::NAN; (w * w) as usize];
        let mut least = f64::INFINITY;
        let mut best = None;
        for &shift in order {
            let m = misfit(shift, least);
            // The order runs from zero outward, so the first shift at the
            // least misfit is the nearest zero: a texture that does not
            // change along a direction ties along it, and the tie is no
            // evidence of a shift.
            if m < least {
                least = m;
                best = Some((shift, m));
            }
            values[((shift[1] + reach) * w + shift[0] + reach) as usize] = m;
        }
        Misfits {
            reach,
            values,
            best,
        }
    }

    fn at(&self, [dx, dy]: [i64; 2]) -> f64 {
        let w = 2 * self.reach + 1;
        self.values[((dy + self.reach) * w + dx + self.reach) as usize]
    }
}

/// The whole shift `whole` refined along each axis on its own by a parabola
/// through its misfit and those of its two neighbours on that axis, as the
/// ZNCC reading refines a shift through its ZNCC.
fn refine(whole: [i64; 2], misfit: impl Fn([i64; 2]) -> f64) -> [f64; 2] {
    let [x, y] = whole;
    let best = -misfit(whole);
    [
        x as f64 + parabola(-misfit([x - 1, y]), best, -misfit([x + 1, y])),
        y as f64 + parabola(-misfit([x, y - 1]), best, -misfit([x, y + 1])),
    ]
}

/// `view` matched to the reference, and its offset against it: the central
/// third of the reference's patch square searched for in the view's crop
/// within `grid.offset_reach`, by least misfit, refined along each axis by
/// a parabola; zero where no shift could be read. A cancel is looked for at
/// every shift, and leaves the offset meaning nothing.
pub(super) fn offset_of(
    test: &ColourTest,
    reference: &ColourCrop,
    view: &ColourCrop,
    grid: &CellGrid,
    progress: &Progress<'_>,
) -> (ColourPair, [f64; 2]) {
    let pair = test.pair(reference, view);
    let a0 = grid.side / 3;
    let w = grid.side - 2 * a0;
    let origin = [a0 + grid.margin, a0 + grid.margin];
    let reach = grid.offset_reach as i64;
    let reference_counts = ReadCounts::new(&pair.reference_read, pair.side);
    let view_counts = ReadCounts::new(&pair.view_read, pair.side);
    let reference_all = reference_counts.all(origin, [w, w]);
    let summed = Lanes::of(&pair);
    let view_lanes: Vec<[f32; 4]> = pair.view.iter().map(|&v| lanes(v)).collect();
    // The margin is wider than the reach by one sample, so the neighbours
    // of a shift on the bound are inside the crop.
    let misfit = |[dx, dy]: [i64; 2], abandon_over: f64| {
        if progress.is_cancelled() {
            return f64::NAN;
        }
        let at = [
            (origin[0] as i64 + dx) as usize,
            (origin[1] as i64 + dy) as usize,
        ];
        window_misfit(
            &summed,
            origin,
            [w, w],
            &view_lanes,
            &pair.view_read,
            pair.side,
            at,
            reference_all && view_counts.all(at, [w, w]),
            abandon_over,
        )
    };
    let searched = Misfits::search(reach, &Misfits::order(reach), misfit);
    let offset = match searched.best {
        // The parabola reads the best shift's neighbours whole.
        Some((whole, _)) => refine(whole, |at| misfit(at, f64::INFINITY)),
        None => [0.0; 2],
    };
    (pair, offset)
}

/// The view's planes of `pair` at fractional sample index `at`, bilinear,
/// with whether the view's photograph is clipped under a corner; `None`
/// where a corner is off the crop or not read.
fn bilinear(pair: &ColourPair, at: [f64; 2]) -> Option<([f32; 3], bool)> {
    let side = pair.side;
    let (x0, y0) = (at[0].floor(), at[1].floor());
    if x0 < 0.0 || y0 < 0.0 || x0 + 1.0 >= side as f64 || y0 + 1.0 >= side as f64 {
        return None;
    }
    let (xi, yi) = (x0 as usize, y0 as usize);
    let corners = [
        yi * side + xi,
        yi * side + xi + 1,
        (yi + 1) * side + xi,
        (yi + 1) * side + xi + 1,
    ];
    if !corners.iter().all(|&k| pair.view_read[k]) {
        return None;
    }
    let (fx, fy) = ((at[0] - x0) as f32, (at[1] - y0) as f32);
    let v = |k: usize| pair.view[corners[k]];
    let value = [0, 1, 2].map(|p| {
        let top = v(0)[p] * (1.0 - fx) + v(1)[p] * fx;
        let bottom = v(2)[p] * (1.0 - fx) + v(3)[p] * fx;
        top * (1.0 - fy) + bottom * fy
    });
    Some((value, corners.iter().any(|&k| pair.view_clipped[k])))
}

/// What the reference's texture over one cell gives a view's reading: its
/// structure tensor in expected-error units, whole and with the noise's
/// share taken out, its variance in those units, the least misfit the noise
/// leaves, and what a colour error the cell's samples share does to its
/// shift.
struct CellTexture {
    /// The structure tensor with the noise's share taken out.
    tensor: Sym2,
    /// The structure tensor as summed.
    whole: Sym2,
    /// `Σ_p s_p² G_p G_pᵀ`: per plane, the weighted sum of the reference's
    /// gradients over the cell, `G_p`, by the variance `s_p²` of the part of
    /// the expected error the cell's samples share. A colour error `b`
    /// common to the cell moves the least misfit by `whole⁻¹ · Σ_p b_p G_p`,
    /// so this is the covariance of that sum.
    shared: Sym2,
    contrast: f64,
    noise_floor: f64,
}

/// The information `information` of a shift with the variance a shared
/// colour error adds taken in: the inverse of
/// `information⁻¹ + whole⁺ · shared · whole⁺`, along the directions
/// `information` informs, `whole` being the cell's whole structure tensor
/// and `shared` its [`CellTexture::shared`]. The calibration's leftover and the record error
/// are one colour error over a whole cell. It carries no position, and it
/// moves an as-is match wherever the texture's gradients do not sum to zero
/// over the cell, so a cell of unbalanced texture is weighted by the shift
/// that error is expected to cause, and one of balanced texture keeps its
/// information.
pub(super) fn with_shared_error(information: Sym2, whole: Sym2, shared: Sym2) -> Sym2 {
    let ([i1, i2], [a, b]) = eigen(information);
    if i1 <= RANK_EPS {
        return [0.0; 3];
    }
    // The pseudo-inverse of the whole tensor, a direction under 10⁻¹² of
    // its larger eigenvalue counting as none.
    let ([w1, w2], [c, d]) = eigen(whole);
    let inverse = |l: f64| {
        if l > 1e-12 * w1 && l > 0.0 {
            1.0 / l
        } else {
            0.0
        }
    };
    let (m1, m2) = (inverse(w1), inverse(w2));
    let pinv = [
        m2 + (m1 - m2) * c * c,
        (m1 - m2) * c * d,
        m2 + (m1 - m2) * d * d,
    ];
    // `pinv · shared · pinv`, symmetric.
    let s = shared;
    let ps = [
        [
            pinv[0] * s[0] + pinv[1] * s[1],
            pinv[0] * s[1] + pinv[1] * s[2],
        ],
        [
            pinv[1] * s[0] + pinv[2] * s[1],
            pinv[1] * s[1] + pinv[2] * s[2],
        ],
    ];
    let moved: Sym2 = [
        ps[0][0] * pinv[0] + ps[0][1] * pinv[1],
        ps[0][0] * pinv[1] + ps[0][1] * pinv[2],
        ps[1][0] * pinv[1] + ps[1][1] * pinv[2],
    ];
    // The covariance in the information's own axes, `e₁ = (a, b)` and
    // `e₂ = (−b, a)`.
    let (e1, e2) = ([a, b], [-b, a]);
    let c11 = 1.0 / i1 + quad(e1, moved, e1);
    if i2 <= RANK_EPS {
        let l = 1.0 / c11;
        return [l * a * a, l * a * b, l * b * b];
    }
    let c12 = quad(e1, moved, e2);
    let c22 = 1.0 / i2 + quad(e2, moved, e2);
    let det = c11 * c22 - c12 * c12;
    if !(det.is_finite() && det > 0.0) {
        return [0.0; 3];
    }
    // The inverse, turned back from those axes.
    let (j11, j12, j22) = (c22 / det, -c12 / det, c11 / det);
    [
        j11 * a * a - 2.0 * j12 * a * b + j22 * b * b,
        j11 * a * b + j12 * (a * a - b * b) - j22 * a * b,
        j11 * b * b + 2.0 * j12 * a * b + j22 * a * a,
    ]
}

/// The texture of the reference of `pair` over the cell whose top-left
/// sample in the crop is `origin`.
fn cell_texture(pair: &ColourPair, origin: [usize; 2], cell: usize) -> CellTexture {
    let side = pair.side;
    let read = |x: usize, y: usize| pair.reference_read[y * side + x];
    let mut tensor = [0.0_f64; 3];
    // The weighted mean of each plane, then the weighted variance about it.
    let (mut sw, mut swr) = ([0.0_f64; 3], [0.0_f64; 3]);
    let (mut noise, mut count) = (0.0_f64, 0usize);
    // Per plane, the weighted sum of the gradients and the summed variance
    // of the shared part of the expected error.
    let (mut gradient, mut shared_variance) = ([[0.0_f64; 2]; 3], [0.0_f64; 3]);
    for y in origin[1]..origin[1] + cell {
        for x in origin[0]..origin[0] + cell {
            let k = y * side + x;
            if !pair.reference_read[k] {
                continue;
            }
            count += 1;
            let (w, r, share) = (pair.weight[k], pair.reference[k], pair.noise_share[k]);
            for p in 0..3 {
                sw[p] += f64::from(w[p]);
                swr[p] += f64::from(w[p] * r[p]);
                noise += f64::from(share[p]);
                shared_variance[p] += f64::from((1.0 - share[p]) / w[p].max(1e-30));
            }
            // The central difference, zero where a neighbour is off the
            // crop or not read, as the grey reading's tensor takes it.
            let gx = x > 0 && x + 1 < side && read(x - 1, y) && read(x + 1, y);
            let gy = y > 0 && y + 1 < side && read(x, y - 1) && read(x, y + 1);
            for p in 0..3 {
                let dx = if gx {
                    0.5 * f64::from(pair.reference[k + 1][p] - pair.reference[k - 1][p])
                } else {
                    0.0
                };
                let dy = if gy {
                    0.5 * f64::from(pair.reference[k + side][p] - pair.reference[k - side][p])
                } else {
                    0.0
                };
                let w = f64::from(w[p]);
                tensor[0] += w * dx * dx;
                tensor[1] += w * dx * dy;
                tensor[2] += w * dy * dy;
                gradient[p][0] += w * dx;
                gradient[p][1] += w * dy;
            }
        }
    }
    if count == 0 {
        return CellTexture {
            tensor: [0.0; 3],
            whole: [0.0; 3],
            shared: [0.0; 3],
            contrast: 0.0,
            noise_floor: 1.0,
        };
    }
    let mut spread = 0.0_f64;
    for y in origin[1]..origin[1] + cell {
        for x in origin[0]..origin[0] + cell {
            let k = y * side + x;
            if !pair.reference_read[k] {
                continue;
            }
            for p in 0..3 {
                let mean = swr[p] / sw[p];
                spread +=
                    f64::from(pair.weight[k][p]) * (f64::from(pair.reference[k][p]) - mean).powi(2);
            }
        }
    }
    // The noise the reference's own samples put into the tensor's diagonal:
    // each sample and plane its share of the expected variance, of which
    // the reference's is `REFERENCE_NOISE_SHARE`, through the central
    // difference's gain.
    let threshold = GRADIENT_NOISE_GAIN * REFERENCE_NOISE_SHARE * noise;
    let mut shared = [0.0_f64; 3];
    for p in 0..3 {
        let (s2, g) = (shared_variance[p] / count as f64, gradient[p]);
        shared[0] += s2 * g[0] * g[0];
        shared[1] += s2 * g[0] * g[1];
        shared[2] += s2 * g[1] * g[1];
    }
    CellTexture {
        tensor: significant(tensor, threshold),
        whole: tensor,
        shared,
        contrast: spread / (3 * count) as f64,
        noise_floor: noise / (3 * count) as f64,
    }
}

/// Read one view against the reference's cells on the round's plane, for the
/// pair and offset [`offset_of`] gave: each cell's shift searched for by
/// least misfit in the view's crop moved by the offset. The cells a cancel
/// leaves unread are not `ok`.
#[allow(clippy::too_many_arguments)]
pub(super) fn read_view_at(
    test: &ColourTest,
    policy: FlaggedViewPolicy,
    reference_centre: Vector3<f64>,
    crop: &Crop,
    pair: &ColourPair,
    offset: [f64; 2],
    plane: &CommonPlane,
    grid: &CellGrid,
    options: &MaskedPlaneNormalOptions,
    progress: &Progress<'_>,
) -> ViewCells {
    // The view's crop moved by its offset, `reach` samples wider than the
    // read square on every side: sample `[x, y]` of it is the crop at
    // `[x − reach + margin + o_x, y − reach + margin + o_y]`.
    let (reach, m) = (grid.reach, grid.margin);
    let side = grid.side + 2 * reach;
    let mut moved = vec![[0.0_f32; 4]; side * side];
    let mut moved_read = vec![false; side * side];
    let mut moved_clipped = vec![false; side * side];
    for y in 0..side {
        for x in 0..side {
            let at = [
                x as f64 + (m - reach) as f64 + offset[0],
                y as f64 + (m - reach) as f64 + offset[1],
            ];
            if let Some((value, clipped)) = bilinear(pair, at) {
                moved[y * side + x] = lanes(value);
                moved_read[y * side + x] = true;
                moved_clipped[y * side + x] = clipped;
            }
        }
    }
    let cells = grid.cells();
    let mut view = ViewCells {
        ok: vec![false; cells],
        shift: vec![[0.0; 2]; cells],
        match_at_plane: vec![f64::NAN; cells],
        information: vec![[0.0; 3]; cells],
        parallax: vec![[0.0; 2]; cells],
    };
    let bar = policy.bar(test);
    let reference_counts = ReadCounts::new(&pair.reference_read, pair.side);
    let moved_counts = ReadCounts::new(&moved_read, side);
    let summed = Lanes::of(pair);
    let order = Misfits::order(reach as i64);
    let size = [grid.cell, grid.cell];
    for k in 0..cells {
        if progress.is_cancelled() {
            break;
        }
        let (x0, y0) = grid.origin(k);
        let origin = [x0 + m, y0 + m];
        view.parallax[k] = parallax_of(crop.centre, reference_centre, plane, grid, k);
        let reference_all = reference_counts.all(origin, size);
        let misfit = |[dx, dy]: [i64; 2], abandon_over: f64| {
            if dx.abs() > reach as i64 || dy.abs() > reach as i64 {
                return f64::NAN;
            }
            let at = [
                ((x0 + reach) as i64 + dx) as usize,
                ((y0 + reach) as i64 + dy) as usize,
            ];
            window_misfit(
                &summed,
                origin,
                size,
                &moved,
                &moved_read,
                side,
                at,
                reference_all && moved_counts.all(at, size),
                abandon_over,
            )
        };
        let misfits = Misfits::search(reach as i64, &order, misfit);
        let texture = cell_texture(pair, origin, grid.cell);
        // The match at the plane: one less the misfit at zero shift over
        // twice the reference's variance over the cell, which is what ZNCC
        // is of two windows that differ by that misfit. The difference is
        // the colours' as they are; the reference's variance only scales
        // it.
        // Zero is the first shift searched, so it is read whole.
        let at_plane = misfits.at([0, 0]);
        if at_plane.is_finite() && texture.contrast > MIN_CONTRAST {
            view.match_at_plane[k] = (1.0 - at_plane / (2.0 * texture.contrast)).clamp(-1.0, 1.0);
        }
        // A shift on the search bound is not read: its neighbour past the
        // bound was not scored.
        let Some((whole, best)) = misfits.best else {
            continue;
        };
        if whole[0].abs() >= reach as i64 || whole[1].abs() >= reach as i64 {
            continue;
        }
        // The view shows something else over the cell where, at the best
        // whole shift, more of its samples than the limit lie over the
        // colour test's bar, each read with the test's position tolerance.
        let (mut compared, mut over) = (0usize, 0usize);
        for y in 0..grid.cell {
            for x in 0..grid.cell {
                let at = (origin[1] + y) * pair.side + origin[0] + x;
                let moved_at = ((y0 + reach + y) as i64 + whole[1]) as usize * side
                    + ((x0 + reach + x) as i64 + whole[0]) as usize;
                // A sample clipped in either photograph is not counted, as
                // the colour test reads no clipped texel.
                if !moved_read[moved_at] || moved_clipped[moved_at] {
                    continue;
                }
                let [level, c1, c2, _] = moved[moved_at];
                if let Some(q) = pair.tolerant_q(at, [level, c1, c2]) {
                    compared += 1;
                    over += usize::from(q > bar);
                }
            }
        }
        if policy.over_limit(over, compared, true) {
            continue;
        }
        // The misfit left at the best shift sets how much misfit a sample's
        // shift costs. The part of it the expected error gives to the
        // calibration's leftover and the record error is taken out first:
        // neighbouring samples share that part, so it moves the least
        // misfit's place and does not blur it. What is left is at least what
        // the photographs' noise alone leaves.
        let left = (best - (1.0 - texture.noise_floor)).max(texture.noise_floor);
        let w = texture.tensor.map(|v| v / left);
        let information = with_shared_error(
            floored(w, options.shift_floor_samples, 1.0),
            texture.whole,
            texture.shared,
        );
        // A cell whose texture locks no direction has no shift to read: its
        // best shift is the noise's.
        if rank(information) == 0 {
            continue;
        }
        view.ok[k] = true;
        // The parabola reads the best shift's neighbours whole.
        view.shift[k] = refine(whole, |at| misfit(at, f64::INFINITY));
        view.information[k] = information;
    }
    view
}
