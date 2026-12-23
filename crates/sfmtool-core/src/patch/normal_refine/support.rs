// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Patch window kernel, the frozen `R×R` scoring [`Support`] and its ZNCC
//! readings, the keypoint-anchored render patch ([`view_render_patch`]), and
//! which sampler each view of a multi-view render uses ([`ViewSamplers`]).

use crate::patch::cloud::OrientedPatch;
use crate::reconstruction::PatchSurfaceHeights;

use super::params::{
    PatchWindow, ProjectedImage, Sampler, SamplerChoice, TileRender, FLAT_NORM_SQ_EPS,
};

/// Per-pixel window weight over the `R×R` patch grid, in row-major order.
pub(in crate::patch) fn window_weights(window: PatchWindow, resolution: u32) -> Vec<f64> {
    let r = resolution as usize;
    let step = 2.0 / r as f64;
    let mut w = Vec::with_capacity(r * r);
    for row in 0..r {
        let t = (row as f64 + 0.5) * step - 1.0;
        for col in 0..r {
            let s = (col as f64 + 0.5) * step - 1.0;
            let r2 = s * s + t * t;
            let weight = match window {
                PatchWindow::Uniform => 1.0,
                PatchWindow::Gaussian { sigma } => (-r2 / (2.0 * sigma * sigma)).exp(),
                PatchWindow::GaussianDisk { sigma } => {
                    if r2 > 1.0 {
                        0.0
                    } else {
                        (-r2 / (2.0 * sigma * sigma)).exp()
                    }
                }
            };
            w.push(weight);
        }
    }
    w
}

/// The frozen window support over the `R×R` core: the linear `row * R + col`
/// indices of the positive-weight pixels, their window weights, `√weight` per
/// pixel (folded into the z-normalized space so a plain dot product realizes the
/// windowed inner product), and the total weight (the windowed mean's
/// denominator). Shared by the per-point patch operations (keypoint localize,
/// keypoint subpixel refine) that score on a fixed `R×R` core.
///
/// `render` is the render the weights are for ([`PatchWindow::for_render`]):
/// a reader of a render on the flat square checks that it is not
/// [`TileRender::ThroughSurface`], so a flat render is never scored with a
/// measured surface's weights.
pub(in crate::patch) struct Support {
    pub pixels: Vec<usize>,
    pub weights: Vec<f64>,
    pub sqrt_weights: Vec<f32>,
    pub total_weight: f64,
    pub render: TileRender,
}

/// Build the frozen [`Support`] for the `R×R` core from the window kernel — keep
/// only pixels whose window weight is positive, in row-major order — for
/// renders on the flat square.
pub(in crate::patch) fn build_support(window: PatchWindow, resolution: u32) -> Support {
    build_render_support(window, TileRender::FlatSquare, resolution)
}

/// [`build_support`] for renders made as `render`: the weights of
/// `window.for_render(render)`.
pub(in crate::patch) fn build_render_support(
    window: PatchWindow,
    render: TileRender,
    resolution: u32,
) -> Support {
    let w_full = window_weights(window.for_render(render), resolution);
    let mut pixels = Vec::new();
    let mut weights = Vec::new();
    for (p, &w) in w_full.iter().enumerate() {
        if w > 0.0 {
            pixels.push(p);
            weights.push(w);
        }
    }
    let total_weight: f64 = weights.iter().sum();
    let sqrt_weights: Vec<f32> = weights.iter().map(|&w| w.sqrt() as f32).collect();
    Support {
        pixels,
        weights,
        sqrt_weights,
        total_weight,
        render,
    }
}

/// The middle of an `R×R` patch grid: the rows, and the columns, `R/4 .. R -
/// R/4`. That is the centred square half the grid's width, the middle `12×12`
/// of a `24×24` grid. It stays symmetric about the grid's centre, so an odd `R`
/// gets the odd side `R - 2·⌊R/4⌋`.
pub(in crate::patch) fn middle_span(resolution: u32) -> std::ops::Range<usize> {
    let r = resolution as usize;
    r / 4..r - r / 4
}

impl Support {
    /// The part of this support whose pixels `keep` accepts (`keep` takes a
    /// linear `row * R + col` index), with the position in `pixels` of each
    /// pixel it keeps, in order. Its weights are the kept pixels' own, and its
    /// total weight is their sum.
    pub(in crate::patch) fn subset(&self, keep: impl Fn(usize) -> bool) -> (Support, Vec<usize>) {
        let positions: Vec<usize> = (0..self.pixels.len())
            .filter(|&k| keep(self.pixels[k]))
            .collect();
        let weights: Vec<f64> = positions.iter().map(|&k| self.weights[k]).collect();
        let support = Support {
            pixels: positions.iter().map(|&k| self.pixels[k]).collect(),
            sqrt_weights: positions.iter().map(|&k| self.sqrt_weights[k]).collect(),
            total_weight: weights.iter().sum(),
            weights,
            render: self.render,
        };
        (support, positions)
    }

    /// Check, in a debug build, that this support may weight a render on the
    /// flat square: it is not built for renders through a measured surface.
    /// Every reader that scores a flat render with a support calls it, so a
    /// flat render scored with a measured surface's weights fails there.
    #[track_caller]
    pub(in crate::patch) fn debug_assert_scores_flat(&self) {
        self.render.debug_assert_weights(TileRender::FlatSquare);
    }

    /// This support for a score that pairs its render with a render made as
    /// `other` ([`TileRender::pair`]): the support itself where the pair is
    /// its own render, and otherwise its pixels weighted by
    /// `window.for_render(pair)` on the `resolution` grid, those that weight
    /// leaves positive, with the position in `pixels` of each. `window` is
    /// the window of renders on the flat square.
    pub(in crate::patch) fn paired_with(
        &self,
        other: TileRender,
        window: PatchWindow,
        resolution: u32,
    ) -> (Support, Vec<usize>) {
        let render = self.render.pair(other);
        if render == self.render {
            return self.subset(|_| true);
        }
        let w_full = window_weights(window.for_render(render), resolution);
        let positions: Vec<usize> = (0..self.pixels.len())
            .filter(|&k| w_full[self.pixels[k]] > 0.0)
            .collect();
        let weights: Vec<f64> = positions.iter().map(|&k| w_full[self.pixels[k]]).collect();
        let support = Support {
            pixels: positions.iter().map(|&k| self.pixels[k]).collect(),
            sqrt_weights: weights.iter().map(|&w| w.sqrt() as f32).collect(),
            total_weight: weights.iter().sum(),
            weights,
            render,
        };
        (support, positions)
    }

    /// The positions in `pixels` that fall inside the grid's [`middle_span`]
    /// square, in order: the subset a middle ZNCC is read over.
    pub(in crate::patch) fn middle(&self, resolution: u32) -> Vec<usize> {
        let r = resolution as usize;
        let span = middle_span(resolution);
        self.pixels
            .iter()
            .enumerate()
            .filter(|&(_, &p)| span.contains(&(p / r)) && span.contains(&(p % r)))
            .map(|(k, _)| k)
            .collect()
    }

    /// The positions in `pixels` that fall in each cell of the grid's
    /// [`grid_bounds`] three-by-three split, row-major from the top-left cell.
    /// Over a support that does not cover the square, a corner cell holds only
    /// the part of its square the support covers; [`square_cells`] is the
    /// split of the whole square.
    pub(in crate::patch) fn grid_cells(&self, resolution: u32) -> [[Vec<usize>; 3]; 3] {
        let r = resolution as usize;
        let bounds = grid_bounds(resolution);
        let third = |i: usize| (0..3).find(|&t| i < bounds[t + 1]).unwrap_or(2);
        let mut cells: [[Vec<usize>; 3]; 3] = Default::default();
        for (k, &p) in self.pixels.iter().enumerate() {
            cells[third(p / r)][third(p % r)].push(k);
        }
        cells
    }
}

/// Where an `R×R` patch grid's rows, and its columns, split into the thirds a
/// ZNCC grid is read over: `[0, R/3, R - R/3, R]`. Symmetric about the grid's
/// centre, so when `R` is not a multiple of three the middle third takes the
/// remainder, and a `24×24` grid splits into `8×8` cells.
pub(in crate::patch) fn grid_bounds(resolution: u32) -> [usize; 4] {
    let r = resolution as usize;
    [0, r / 3, r - r / 3, r]
}

/// The centres of the [`grid_bounds`] cells in grid coordinates centred on the
/// grid, `[x, y]`, `centres[row][col]` from the top-left cell: the mean of the
/// integer positions the cell spans, minus the grid's centre `(R − 1) / 2`.
/// The piecewise refinement measures its cells about these centres and the
/// cell plane normals cast their rays through them.
pub(in crate::patch) fn grid_cell_centres(resolution: u32) -> [[[f64; 2]; 3]; 3] {
    let bounds = grid_bounds(resolution);
    let mid = (resolution as f64 - 1.0) / 2.0;
    let span = |t: usize| (bounds[t] + bounds[t + 1] - 1) as f64 / 2.0 - mid;
    std::array::from_fn(|row| std::array::from_fn(|col| [span(col), span(row)]))
}

/// The cells of the [`grid_bounds`] split over the **whole** `R×R` square, as
/// grid positions `row · R + col`, `cells[row][col]` from the top-left cell.
/// Every cell is a full rectangle: the window's disk plays no part.
pub(in crate::patch) fn square_cells(resolution: u32) -> [[Vec<usize>; 3]; 3] {
    build_support(PatchWindow::Uniform, resolution).grid_cells(resolution)
}

/// The **ZNCC grid** of two sample sets: one ZNCC per cell of `cells`,
/// `grid[row][col]` from the top-left cell.
///
/// Each cell is read the way [`windowed_zncc_at`] reads a subset, with the
/// same channel and flat conventions, but with every pixel weighted equally.
/// `NaN` in a cell where no channel of `reference` carries texture, and in a
/// cell holding a non-finite value in either set, which is how a caller marks
/// a pixel it could not sample.
pub(in crate::patch) fn zncc_grid(
    sample: &[f32],
    reference: &[f32],
    channels: usize,
    n: usize,
    cells: &[[Vec<usize>; 3]; 3],
) -> [[f32; 3]; 3] {
    let sampled = |at: &[usize]| {
        (0..channels).all(|c| {
            at.iter()
                .all(|&k| sample[c * n + k].is_finite() && reference[c * n + k].is_finite())
        })
    };
    cells.each_ref().map(|row| {
        row.each_ref().map(|at| {
            if sampled(at) {
                zncc_over(sample, reference, channels, n, |_| 1.0, at)
            } else {
                f32::NAN
            }
        })
    })
}

/// The parts of a patch that the readings beside a whole-patch ZNCC are taken
/// over: the middle square, as positions of a [`Support`], and the nine cells
/// of the ZNCC grid, as positions of the whole `R×R` square.
pub(in crate::patch) struct Parts {
    /// [`Support::middle`].
    pub middle: Vec<usize>,
    /// [`square_cells`].
    pub cells: [[Vec<usize>; 3]; 3],
    /// `R²`, the length of one channel of a sample set over the square.
    pub square: usize,
}

/// The readings of one sample set against a reference over the [`Parts`] of
/// the grid: the middle ZNCC and the ZNCC grid.
#[derive(Debug, Clone, Copy)]
pub(in crate::patch) struct PartZncc {
    /// The windowed ZNCC over the middle square ([`windowed_zncc_at`]).
    pub middle: f32,
    /// The unweighted ZNCC of each cell of the whole square ([`zncc_grid`]).
    pub grid: [[f32; 3]; 3],
}

impl PartZncc {
    /// No reading: every value `NaN`.
    pub const NAN: PartZncc = PartZncc {
        middle: f32::NAN,
        grid: [[f32::NAN; 3]; 3],
    };
}

impl Parts {
    pub(in crate::patch) fn new(support: &Support, resolution: u32) -> Parts {
        Parts {
            middle: support.middle(resolution),
            cells: square_cells(resolution),
            square: (resolution as usize).pow(2),
        }
    }

    /// Read a sample set against a reference over each part. `on_support` is
    /// the pair over the support's pixels, planar `[c · n + k]` with `n` the
    /// length of `weights`, the support's window weights; `on_square` is the
    /// pair over the whole square, planar `[c · R² + p]`, with a non-finite
    /// value wherever a pixel could not be sampled.
    pub(in crate::patch) fn read(
        &self,
        on_support: (&[f32], &[f32]),
        on_square: (&[f32], &[f32]),
        channels: usize,
        weights: &[f64],
    ) -> PartZncc {
        let n = weights.len();
        PartZncc {
            middle: windowed_zncc_at(
                on_support.0,
                on_support.1,
                channels,
                n,
                weights,
                &self.middle,
            ),
            grid: zncc_grid(on_square.0, on_square.1, channels, self.square, &self.cells),
        }
    }
}

/// The channel-averaged windowed ZNCC of two sample sets over a subset `at` of
/// their support positions.
///
/// `sample` and `reference` are planar `[c · n + k]` over the same `n` support
/// pixels and `channels` channels, and `weights` are the support's window
/// weights. Each channel is mean-removed and normalized over `at` alone, so the
/// answer is the ZNCC the two would give had the patch been only that subset.
/// A per-channel affine rescaling of either input leaves it unchanged, so a
/// caller may pass a z-normalized template divided back by `√w`.
///
/// The conventions are the whole-patch ones. A channel flat in `sample`
/// (windowed norm² below [`FLAT_NORM_SQ_EPS`]) contributes `0`, and a channel
/// flat in `reference` is left out of the average. `NaN` when no channel of
/// `reference` carries texture over `at`, or `at` is empty.
pub(in crate::patch) fn windowed_zncc_at(
    sample: &[f32],
    reference: &[f32],
    channels: usize,
    n: usize,
    weights: &[f64],
    at: &[usize],
) -> f32 {
    zncc_over(sample, reference, channels, n, |k| weights[k] as f32, at)
}

/// [`windowed_zncc_at`] with the weight of support position `k` given by
/// `weight(k)`.
///
/// The arithmetic is `f32`, as the samples are. The moments are two-pass: each
/// channel's mean is removed before its deviations are squared and multiplied,
/// so no sum cancels against another, and a running `f32` sum of a part's `n`
/// terms (at most `R²`, 625 at the cluster refinement's `R = 25`) is off by
/// at most about `n · 2^-24` of its terms' magnitudes. Against the same
/// reading in `f64`, on tiles 5 to 64 samples a side whose contrast runs from
/// under a hundredth to a third of their mean, the reading moved by at most
/// `5 · 10^-6`. The readings are kept as `f32` ([`PartZncc`]) and compared
/// with ZNCC bars set in tenths and hundredths, such as the bench's `0.5` and
/// `0.7`, so `f64` would add no digit their use can see.
fn zncc_over(
    sample: &[f32],
    reference: &[f32],
    channels: usize,
    n: usize,
    weight: impl Fn(usize) -> f32,
    at: &[usize],
) -> f32 {
    let total: f32 = at.iter().map(|&k| weight(k)).sum();
    if at.is_empty() || total <= 0.0 {
        return f32::NAN;
    }
    let moments = |col: &[f32]| {
        let mean = at.iter().map(|&k| weight(k) * col[k]).sum::<f32>() / total;
        let norm_sq = at
            .iter()
            .map(|&k| weight(k) * (col[k] - mean).powi(2))
            .sum::<f32>();
        (mean, norm_sq)
    };
    let (mut sum, mut scored) = (0.0f32, 0usize);
    for c in 0..channels {
        let a = &sample[c * n..][..n];
        let b = &reference[c * n..][..n];
        let (mean_b, norm_b) = moments(b);
        if f64::from(norm_b) < FLAT_NORM_SQ_EPS {
            continue;
        }
        scored += 1;
        let (mean_a, norm_a) = moments(a);
        if f64::from(norm_a) < FLAT_NORM_SQ_EPS {
            continue;
        }
        let cross: f32 = at
            .iter()
            .map(|&k| weight(k) * (a[k] - mean_a) * (b[k] - mean_b))
            .sum();
        sum += cross / (norm_a * norm_b).sqrt();
    }
    if scored == 0 {
        f32::NAN
    } else {
        sum / scored as f32
    }
}

/// The patch to render into `view`: when `keypoint` is given, `patch` slid
/// onto the keypoint's ray ([`OrientedPatch::keypoint_slide_offset`]), falling
/// back to `patch` where the slide refuses it; otherwise `patch` unchanged.
///
/// Borrows `patch` in the no-keypoint hot path (and on a refused slide), so a
/// render without keypoints allocates nothing extra. The slid centre is where
/// the keypoint's ray meets the plane through the centre facing the camera,
/// which does not depend on the patch's normal.
pub(in crate::patch) fn view_render_patch<'a>(
    patch: &'a OrientedPatch,
    view: &ProjectedImage<'_>,
    keypoint: Option<[f64; 2]>,
) -> std::borrow::Cow<'a, OrientedPatch> {
    use std::borrow::Cow;
    let Some(kp) = keypoint else {
        return Cow::Borrowed(patch);
    };
    let Some(offset) = patch.keypoint_slide_offset(view.camera, view.cam_from_world, kp) else {
        return Cow::Borrowed(patch);
    };
    let mut shifted = OrientedPatch::from_center_normal(
        patch.center + offset,
        patch.normal(),
        patch.v_axis,
        patch.half_extent,
    );
    shifted.w = patch.w;
    Cow::Owned(shifted)
}

/// Which sampler each view of a multi-view render uses.
///
/// A render that applies the caller's [`SamplerChoice`] to each observation
/// ([`SamplerChoice::for_observation`]), as a member gate's matrix and view
/// selection's reference do, passes [`ViewSamplers::Each`]; a render whose
/// caller has already chosen each view's sampler, as view selection's exact
/// candidate render does, passes [`ViewSamplers::Frozen`].
#[derive(Debug, Clone, Copy)]
pub(in crate::patch) enum ViewSamplers<'a> {
    /// Apply the choice to each observation: the render's patch re-anchored on
    /// the view's keypoint.
    Each(SamplerChoice),
    /// One sampler per view, parallel to the render's `views` slice.
    Frozen(&'a [Sampler]),
}

impl ViewSamplers<'_> {
    /// The sampler for view `index` of the render's `views`, which sees
    /// `patch` at `keypoint` (or at its projection, for `None`), at the patch
    /// resolution `resolution`, rendered through `surface` where it is given
    /// ([`SamplerChoice::for_observation_on_surface`]).
    pub(in crate::patch) fn get(
        &self,
        index: usize,
        patch: &OrientedPatch,
        surface: Option<&PatchSurfaceHeights>,
        view: &ProjectedImage<'_>,
        keypoint: Option<[f64; 2]>,
        resolution: u32,
    ) -> Sampler {
        match self {
            ViewSamplers::Each(choice) => choice.for_observation_on_surface(
                patch,
                surface,
                view.camera,
                view.cam_from_world,
                keypoint,
                resolution,
            ),
            ViewSamplers::Frozen(samplers) => samplers[index],
        }
    }
}
