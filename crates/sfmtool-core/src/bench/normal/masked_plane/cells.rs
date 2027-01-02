// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! One round's reading of the plane: every chosen view's render cut into
//! cells, each cell's shift and its information in each view, one height per
//! cell across the views, the cells' classes and the mask.
//!
//! The renders are the round's crops ([`CropGrid`](super::crops::CropGrid),
//! [`render_crops`](super::crops::render_crops)); the cell search is the cell
//! registration's ([`score_shifts`], [`search_window`] and
//! [`window_zncc_at`] on a [`WorkingPatch`]); a cell's information is the
//! structure tensor of its texture ([`structure_tensors`]) kept where it is
//! significant against the noise ([`significant`]) and floored ([`floored`]).
//! This module adds the per-cell height along the views' parallax directions,
//! the classes and the mask. [`read_views`] reads a point's views by ZNCC, as
//! this module does, or by colour, as [`colour`] does; the heights, the
//! classes and the mask are the same for either.
//!
//! Grid coordinates are `[x, y]` samples from the read square's centre, `x`
//! along the grid's columns (the plane's `x_axis`) and `y` along its rows
//! (`y_axis`), as [`CommonPlane::world`] reads them. Grey values are `f32` in
//! `[0, 1]`, as the crops hold them, and so is the moved render's bilinear
//! interpolation. Every per-cell quantity (a shift, its information, a
//! height and its χ²) is `f64`: there are a few hundred cells per view, so
//! the precision costs nothing measurable, and the per-cell height and the
//! tilt fit solve normal equations whose conditioning falls with the
//! baseline, where `f32` would keep too few digits.

use nalgebra::Vector3;
use rayon::prelude::*;

use crate::features::optical_flow::GrayImage;
use crate::numeric::median_in_place;
use crate::patch::cell_registration::{
    score_shifts, search_window, window_zncc_at, CellGateOptions, CellTemplate, WorkingPatch,
};
use crate::progress::Progress;
use crate::reconstruction::inconsistent_colour::{ColourCrop, ColourPair, ColourTest};

use super::colour::{self, FlaggedViewPolicy};
use super::common_plane::CommonPlane;
use super::crops::Crop;
use super::report::MaskedPlaneCellClass;
use super::texture::{eigen, floored, immerkaer_sigma, significant, structure_tensors, Sym2};
use super::{
    MaskedPlaneNormalOptions, CELL_REACH, HEIGHT_SIGMAS, HYSTERESIS_SIGMAS, MAX_CHI2,
    MAX_HEIGHT_SIGMA, MIN_CELL_COVERAGE, MIN_VIEW_ZNCC, OFF_PARALLAX_PX, SHIFT_FLOOR_SAMPLES,
};

/// The gradient energy one sample of white noise of unit variance puts into
/// the structure tensor's diagonal: the central difference
/// `(I[k+1] − I[k−1]) / 2` has variance `2 · (1/2)² = 1/2` per axis.
pub(super) const GRADIENT_NOISE_GAIN: f64 = 0.5;

/// The noise taken where a render has too few samples to estimate it, grey
/// levels of 255.
const FALLBACK_NOISE_LEVELS: f64 = 2.0;

/// An eigenvalue of a cell's information at or under this counts as no
/// information along its direction.
pub(super) const RANK_EPS: f64 = 1e-9;

/// The fixed layout of one call's read square and its cells.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CellGrid {
    /// Samples along one side of the read square, even.
    pub(super) side: usize,
    /// A cell's side, samples.
    pub(super) cell: usize,
    /// The step between neighbouring cells, samples: half a cell.
    pub(super) stride: usize,
    /// Cells along one side.
    pub(super) per_side: usize,
    /// The cell search's whole-shift reach, samples.
    pub(super) reach: usize,
    /// How far beyond the read square every view is rendered, samples: room
    /// for the view's own offset search and the cells' search.
    pub(super) margin: usize,
    /// The reach of the search for a view's own offset, samples: how far
    /// the view's keypoint may put the reference's content from where the
    /// reference's keypoint puts it.
    pub(super) offset_reach: usize,
    /// Scene units per sample.
    pub(super) spacing: f64,
    /// The patch's half-extent, scene units.
    pub(super) half_extent: f64,
    /// Photograph px of the finest view per sample.
    pub(super) px_per_sample: f64,
}

/// The step between neighbouring cells of `cell_side` samples, in samples:
/// half a cell, at least one.
pub(super) fn cell_stride(cell_side: u32) -> usize {
    (cell_side as usize / 2).max(1)
}

/// The centre of cell `k`, row-major, of a read square of `side` samples cut
/// into cells of `cell` samples, `per_side` a side: `[x, y]` in samples from
/// the square's centre. The grid and the state a fit leaves
/// (`MaskedPlaneState::cell_centre_half_extents`) both read it here.
pub(super) fn cell_centre_samples(side: usize, cell: usize, per_side: usize, k: usize) -> [f64; 2] {
    let stride = cell_stride(cell as u32);
    let (row, col) = (k / per_side, k % per_side);
    let at = |i: usize| (i * stride + cell / 2) as f64 - side as f64 / 2.0;
    [at(col), at(row)]
}

impl CellGrid {
    /// The layout for a read square of `side` samples (even, at least one
    /// cell) of `spacing` scene units each.
    pub(super) fn new(
        side: usize,
        spacing: f64,
        half_extent: f64,
        px_per_sample: f64,
        options: &MaskedPlaneNormalOptions,
    ) -> CellGrid {
        let cell = options.cell_side as usize;
        let stride = cell_stride(options.cell_side);
        let per_side = (side - cell) / stride + 1;
        let reach = CELL_REACH as usize;
        let offset_reach = (side / 12).max(3);
        CellGrid {
            side,
            cell,
            stride,
            per_side,
            reach,
            margin: offset_reach.max(reach) + 1,
            offset_reach,
            spacing,
            half_extent,
            px_per_sample,
        }
    }

    /// How many cells the grid holds.
    pub(super) fn cells(&self) -> usize {
        self.per_side * self.per_side
    }

    /// The first sample of cell `i` along one axis.
    fn start(&self, i: usize) -> usize {
        i * self.stride
    }

    /// The first sample of cell `k` in the read square, `(x, y)`.
    pub(super) fn origin(&self, k: usize) -> (usize, usize) {
        (self.start(k % self.per_side), self.start(k / self.per_side))
    }

    /// Cell `k`'s centre in grid coordinates, samples from the square's
    /// centre.
    pub(super) fn centre(&self, k: usize) -> [f64; 2] {
        cell_centre_samples(self.side, self.cell, self.per_side, k)
    }

    /// Cell `k`'s centre in patch half-extents.
    pub(super) fn centre_half_extents(&self, k: usize) -> [f64; 2] {
        let [x, y] = self.centre(k);
        let to = self.spacing / self.half_extent;
        [x * to, y * to]
    }
}

/// The reference's cells at one round: their templates, the structure of its
/// texture there and its noise.
pub(super) struct ReferenceCells {
    templates: Vec<CellTemplate>,
    /// Each cell's grey variance in the reference, grey units squared.
    variance: Vec<f64>,
    /// Each cell's structure tensor with the noise's share taken out.
    tensor: Vec<Sym2>,
    /// Each cell's share of reference samples on the photograph.
    coverage: Vec<f64>,
    /// The reference render's noise, grey units.
    noise: f64,
    /// The template of the patch's own square's central third, which each
    /// view's offset is searched for.
    offset_template: CellTemplate,
}

/// The inner `side × side` square of a crop rendered `margin` samples wider
/// on every side, as grey samples `NaN` off the photograph, with its valid
/// mask.
fn inner(crop: &Crop, grid: &CellGrid) -> (Vec<f32>, Vec<bool>) {
    let outer = crop.image.width() as usize;
    let (m, side) = (grid.margin, grid.side);
    let mut grey = Vec::with_capacity(side * side);
    let mut valid = Vec::with_capacity(side * side);
    for y in 0..side {
        for x in 0..side {
            let k = (y + m) * outer + x + m;
            let ok = crop.valid[k];
            valid.push(ok);
            grey.push(if ok { crop.image.data()[k] } else { f32::NAN });
        }
    }
    (grey, valid)
}

/// The noise of a crop, grey units, Immerkaer's estimate or a fallback.
fn noise_of(crop: &Crop) -> f64 {
    immerkaer_sigma(&crop.image, &crop.valid).unwrap_or(FALLBACK_NOISE_LEVELS / 255.0)
}

impl ReferenceCells {
    /// The reference's cells from its crop, rendered `grid.margin` samples
    /// wider than the read square on every side.
    pub(super) fn new(crop: &Crop, grid: &CellGrid) -> ReferenceCells {
        let side = grid.side;
        let (grey, valid) = inner(crop, grid);
        let noise = noise_of(crop);
        // The tensors read zero gradient where a neighbour is off the
        // photograph, so the grey there is never read.
        let filled: Vec<f32> = grey
            .iter()
            .map(|&g| if g.is_finite() { g } else { 0.0 })
            .collect();
        let tensors = structure_tensors(
            &GrayImage::from_parts(side as u32, side as u32, filled),
            &valid,
            grid.cell,
        );
        let n = (grid.cell * grid.cell) as f64;
        let threshold = n * GRADIENT_NOISE_GAIN * noise * noise;
        let half = grid.cell / 2;
        let mut templates = Vec::with_capacity(grid.cells());
        let mut variance = Vec::with_capacity(grid.cells());
        let mut tensor = Vec::with_capacity(grid.cells());
        let mut coverage = Vec::with_capacity(grid.cells());
        for k in 0..grid.cells() {
            let (x0, y0) = (grid.start(k % grid.per_side), grid.start(k / grid.per_side));
            let template =
                CellTemplate::from_window(&grey, side, x0..x0 + grid.cell, y0..y0 + grid.cell);
            variance.push(match &template.channels[0] {
                Some((_, norm_sq)) => norm_sq / n,
                None => 0.0,
            });
            templates.push(template);
            let t = tensors[(y0 + half) * side + x0 + half].map(f64::from);
            tensor.push(significant(t, threshold));
            let on = (y0..y0 + grid.cell)
                .flat_map(|y| (x0..x0 + grid.cell).map(move |x| (x, y)))
                .filter(|&(x, y)| valid[y * side + x])
                .count();
            coverage.push(on as f64 / n);
        }
        let a0 = side / 3;
        let offset_template = CellTemplate::from_window(&grey, side, a0..side - a0, a0..side - a0);
        ReferenceCells {
            templates,
            variance,
            tensor,
            coverage,
            noise,
            offset_template,
        }
    }
}

#[cfg(test)]
impl ReferenceCells {
    /// Reference cells that cover the photograph as `coverage` says, for a
    /// test of [`summarise`], which reads nothing else of them.
    pub(super) fn covering(coverage: Vec<f64>) -> ReferenceCells {
        ReferenceCells {
            templates: Vec::new(),
            variance: Vec::new(),
            tensor: Vec::new(),
            coverage,
            noise: 0.0,
            offset_template: CellTemplate {
                channels: Vec::new(),
                missing: true,
            },
        }
    }

    /// Each cell's structure tensor with the noise's share taken out.
    pub(super) fn tensors(&self) -> &[Sym2] {
        &self.tensor
    }
}

/// One view's reading of every cell against the reference.
pub(super) struct ViewCells {
    /// The view's offset against the reference ([`view_offset`]), `[x, y]`
    /// samples: the cells were searched for in the view's render moved by
    /// it, so the reference's content at grid coordinates `q` is in the
    /// view's render at `q` plus this plus the cell's shift.
    pub(super) offset: [f64; 2],
    /// Whether each cell's shift was measured: the search found a peak inside
    /// its reach with a ZNCC of at least the floor.
    pub(super) ok: Vec<bool>,
    /// Each cell's shift beyond the view's offset, `[x, y]` samples; zero
    /// where not `ok`.
    pub(super) shift: Vec<[f64; 2]>,
    /// How well each cell matches the reference at the plane, at zero shift
    /// beyond the offset, at most 1: its ZNCC there, or by colour one less
    /// its misfit there over twice the reference's variance over the cell.
    /// `NaN` where it is not read.
    pub(super) match_at_plane: Vec<f64>,
    /// Each cell's information about its shift, per sample squared.
    pub(super) information: Vec<Sym2>,
    /// How each cell's content moves in this view's render per scene unit
    /// of height above the plane, relative to the reference, `[x, y]`
    /// samples.
    pub(super) parallax: Vec<[f64; 2]>,
}

/// The unit direction from `p` to `centre`, its in-plane part over its part
/// along `normal`: the in-plane distance a point one unit above the plane
/// moves from where the camera sees it on the plane, negated.
fn slope(centre: Vector3<f64>, p: Vector3<f64>, normal: Vector3<f64>) -> Vector3<f64> {
    let r = (centre - p).normalize();
    let along = r.dot(&normal);
    (r - normal * along) / along
}

/// How cell `k`'s content moves in the render of the view whose camera
/// centre is `centre`, relative to the reference's (camera centre
/// `reference_centre`), per scene unit of height above `plane`, `[x, y]`
/// samples. Each centre is where its camera stands against the grid
/// ([`Crop::centre`]), so each view's ray slope is taken where that view
/// reads the cell, on its square slid onto its keypoint.
pub(super) fn parallax_of(
    centre: Vector3<f64>,
    reference_centre: Vector3<f64>,
    plane: &CommonPlane,
    grid: &CellGrid,
    k: usize,
) -> [f64; 2] {
    let p = plane.world(grid.centre(k));
    let t = slope(centre, p, plane.normal) - slope(reference_centre, p, plane.normal);
    [
        -t.dot(&plane.x_axis) / plane.spacing,
        -t.dot(&plane.y_axis) / plane.spacing,
    ]
}

/// The grey of a view's padded render at fractional sample index `[x, y]`,
/// bilinear; `NaN` where a corner is off the render or the photograph.
fn bilinear(grey: &[f32], valid: &[bool], side: usize, at: [f64; 2]) -> f32 {
    let (x0, y0) = (at[0].floor(), at[1].floor());
    if x0 < 0.0 || y0 < 0.0 || x0 + 1.0 >= side as f64 || y0 + 1.0 >= side as f64 {
        return f32::NAN;
    }
    let (xi, yi) = (x0 as usize, y0 as usize);
    let corners = [
        yi * side + xi,
        yi * side + xi + 1,
        (yi + 1) * side + xi,
        (yi + 1) * side + xi + 1,
    ];
    if !corners.iter().all(|&k| valid[k]) {
        return f32::NAN;
    }
    let (fx, fy) = ((at[0] - x0) as f32, (at[1] - y0) as f32);
    let top = grey[corners[0]] * (1.0 - fx) + grey[corners[1]] * fx;
    let bottom = grey[corners[2]] * (1.0 - fx) + grey[corners[3]] * fx;
    top * (1.0 - fy) + bottom * fy
}

/// The view's offset against the reference: the central third of the
/// reference's patch square searched for in the view's render within
/// `grid.offset_reach`, refined along each axis by a parabola; zero where
/// the search could not read. Both renders are at their views' keypoints,
/// so the offset is what the two keypoints leave between them.
fn view_offset(
    reference: &ReferenceCells,
    patch: &WorkingPatch,
    grid: &CellGrid,
    progress: &Progress<'_>,
) -> [f64; 2] {
    let a0 = grid.side / 3;
    let w = grid.side - 2 * a0;
    let gates = CellGateOptions {
        min_cell_zncc: f32::NEG_INFINITY,
        min_cell_curvature: 0.0,
    };
    let origin = [a0 + grid.margin, a0 + grid.margin];
    let reading = search_window(
        &reference.offset_template,
        &[0],
        patch,
        origin,
        [w, w],
        grid.offset_reach,
        &gates,
        progress,
    );
    let Some(whole) = reading.whole_shift else {
        return [0.0; 2];
    };
    // As each cell's shift: along each axis on its own. The margin is wider
    // than the reach by one sample, so the neighbours of a shift on the
    // bound are inside the render. The search did not score those, so each
    // ZNCC is read from its window.
    let template = &reference.offset_template;
    let zncc = |[dx, dy]: [i64; 2]| {
        let at = [
            (origin[0] as i64 + dx) as usize,
            (origin[1] as i64 + dy) as usize,
        ];
        window_zncc_at(template, &[0], patch, at, [w, w]).unwrap_or(f64::NAN)
    };
    refine_whole_shift(whole, zncc)
}

/// The whole shift `whole` refined along each axis on its own by a parabola
/// through its ZNCC and those of its two neighbours on that axis, `zncc`
/// giving the ZNCC at a whole shift. A peak elongated along an edge has an
/// ill-conditioned joint quadratic whose clamped solution leaves the edge;
/// the parabola across the edge stays on it.
fn refine_whole_shift(whole: [i64; 2], zncc: impl Fn([i64; 2]) -> f64) -> [f64; 2] {
    let [x, y] = whole;
    let best = zncc(whole);
    [
        x as f64 + parabola(zncc([x - 1, y]), best, zncc([x + 1, y])),
        y as f64 + parabola(zncc([x, y - 1]), best, zncc([x, y + 1])),
    ]
}

/// A view's crop as grey samples, `NaN` off the photograph, and its offset
/// against the reference ([`view_offset`]).
fn offset_of(
    reference: &ReferenceCells,
    crop: &Crop,
    grid: &CellGrid,
    progress: &Progress<'_>,
) -> (Vec<f32>, [f64; 2]) {
    let outer = crop.image.width() as usize;
    let padded: Vec<f32> = crop
        .image
        .data()
        .iter()
        .zip(&crop.valid)
        .map(|(&g, &ok)| if ok { g } else { f32::NAN })
        .collect();
    let patch = WorkingPatch::new(outer, 1, &padded);
    let offset = view_offset(reference, &patch, grid, progress);
    (padded, offset)
}

/// Read one view's crop against the reference's cells on the round's plane.
fn read_view(
    reference: &ReferenceCells,
    reference_centre: Vector3<f64>,
    crop: &Crop,
    plane: &CommonPlane,
    grid: &CellGrid,
    progress: &Progress<'_>,
) -> ViewCells {
    let (padded, offset) = offset_of(reference, crop, grid, progress);
    read_view_at(
        reference,
        reference_centre,
        crop,
        &padded,
        offset,
        plane,
        grid,
        progress,
    )
}

/// [`read_view`] for a view whose padded grey samples and offset
/// [`offset_of`] gave: each cell's shift searched for in the render moved by
/// the offset. The cells a cancel leaves unread are not `ok`.
#[allow(clippy::too_many_arguments)]
fn read_view_at(
    reference: &ReferenceCells,
    reference_centre: Vector3<f64>,
    crop: &Crop,
    padded: &[f32],
    offset: [f64; 2],
    plane: &CommonPlane,
    grid: &CellGrid,
    progress: &Progress<'_>,
) -> ViewCells {
    let outer = crop.image.width() as usize;
    // The view's render moved by its offset, `reach` samples wider than the
    // read square on every side: sample `[x, y]` of it is the padded render
    // at `[x − reach + margin + o_x, y − reach + margin + o_y]`.
    let (reach, m) = (grid.reach, grid.margin);
    let side = grid.side + 2 * reach;
    let mut moved = Vec::with_capacity(side * side);
    for y in 0..side {
        for x in 0..side {
            let at = [
                x as f64 + (m - reach) as f64 + offset[0],
                y as f64 + (m - reach) as f64 + offset[1],
            ];
            moved.push(bilinear(padded, &crop.valid, outer, at));
        }
    }
    let patch = WorkingPatch::new(side, 1, &moved);
    let noise2 = reference.noise.powi(2) + noise_of(crop).powi(2);
    let cells = grid.cells();
    let mut view = ViewCells {
        offset,
        ok: vec![false; cells],
        shift: vec![[0.0; 2]; cells],
        match_at_plane: vec![f64::NAN; cells],
        information: vec![[0.0; 3]; cells],
        parallax: vec![[0.0; 2]; cells],
    };
    for k in 0..cells {
        if progress.is_cancelled() {
            break;
        }
        let (x0, y0) = (grid.start(k % grid.per_side), grid.start(k / grid.per_side));
        let origin = [x0 + reach, y0 + reach];
        let size = [grid.cell, grid.cell];
        let template = &reference.templates[k];
        // Every whole shift's ZNCC, where the search reads them all: a cell
        // of the reference with a sample missing or no texture, or a shift
        // whose window holds a missing sample, has no search.
        let scores = score_shifts(template, &[0], &patch, origin, size, reach, progress).ok();
        view.match_at_plane[k] = match &scores {
            Some(scores) => scores.at([0, 0]),
            None => window_zncc_at(template, &[0], &patch, origin, size)
                .filter(|_| !template.missing && template.channels[0].is_some())
                .unwrap_or(f64::NAN),
        };
        view.parallax[k] = parallax_of(crop.centre, reference_centre, plane, grid, k);
        // The search's best whole shift, refined along each axis on its own;
        // the information takes no account of the direction along an edge.
        // A shift on the search bound is not read: its neighbour past the
        // bound was not scored.
        let Some(scores) = scores else {
            continue;
        };
        let (whole, best) = scores.best();
        if scores.on_bound(whole) {
            continue;
        }
        let shift = refine_whole_shift(whole, |at| scores.at(at));
        // The ZNCC floor is on the best whole shift's score, not on the
        // sub-sample peak's. A missing score (NaN) does not pass.
        let passes = best >= MIN_VIEW_ZNCC;
        if !passes {
            continue;
        }
        view.ok[k] = true;
        view.shift[k] = shift;
        // The residual variance of the match, at least the two renders'
        // noise, sets how many grey units of misfit a sample's shift costs.
        let zb = best.clamp(-1.0, 1.0);
        let s2 = (2.0 * (1.0 - zb) * reference.variance[k]).max(noise2);
        let w = reference.tensor[k].map(|v| v / s2);
        view.information[k] = floored(w, SHIFT_FLOOR_SAMPLES);
    }
    view
}

/// The offset of a parabola's peak through `before`, `at` and `after` at
/// −1, 0 and 1, within half a sample; zero where it opens upward or a value
/// is missing.
pub(super) fn parabola(before: f64, at: f64, after: f64) -> f64 {
    let curve = before - 2.0 * at + after;
    let offset = 0.5 * (before - after) / curve;
    if curve < 0.0 && offset.is_finite() {
        offset.clamp(-0.5, 0.5)
    } else {
        0.0
    }
}

/// The crops of one reading in the common colour space, for a reading by
/// colour ([`read_views`]).
pub(super) struct ColourCrops<'a> {
    /// The colour test of the reconstruction.
    pub(super) test: &'a ColourTest,
    /// What the reading does with a view the test flags.
    pub(super) policy: FlaggedViewPolicy,
    /// The reference's crop.
    pub(super) reference: &'a ColourCrop,
    /// Each other view's crop, in the order of the crops read.
    pub(super) views: &'a [&'a ColourCrop],
}

/// Read every view against the reference, in parallel; each view's reading
/// depends on its own crop alone. With `colour`, every view is read by
/// colour ([`colour`]), and by ZNCC otherwise.
///
/// Where `progress` is detailed, every view's offset is searched for first
/// and then every view's cells, each pass in parallel and in its own
/// [`Progress::detail_phase`] (`view offsets`, `cell shifts`), so that the two
/// searches are timed apart; otherwise each view's offset and cells are read
/// in one task. Each view's reading is the same either way.
///
/// A cancel is looked for at every cell and at every row of a search. The
/// readings it leaves mean nothing, so the caller looks for it before it uses
/// them.
#[allow(clippy::too_many_arguments)]
pub(super) fn read_views(
    reference: &ReferenceCells,
    reference_centre: Vector3<f64>,
    crops: &[&Crop],
    plane: &CommonPlane,
    grid: &CellGrid,
    colour: Option<&ColourCrops<'_>>,
    progress: &Progress<'_>,
) -> Vec<ViewCells> {
    if let Some(colour) = colour {
        let read = |crop: &Crop, pair: &ColourPair, offset: [f64; 2]| {
            colour::read_view_at(
                colour.test,
                colour.policy,
                reference_centre,
                crop,
                pair,
                offset,
                plane,
                grid,
                progress,
            )
        };
        let offset = |view: &&ColourCrop| {
            colour::offset_of(colour.test, colour.reference, view, grid, progress)
        };
        if !progress.is_detailed() {
            return (crops.par_iter().zip(colour.views))
                .map(|(crop, view)| {
                    let (pair, offset) = offset(view);
                    read(crop, &pair, offset)
                })
                .collect();
        }
        let offsets: Vec<(ColourPair, [f64; 2])> = {
            let _phase = progress.detail_phase("view offsets");
            colour.views.par_iter().map(offset).collect()
        };
        let _phase = progress.detail_phase("cell shifts");
        return (crops.par_iter().zip(&offsets))
            .map(|(crop, (pair, offset))| read(crop, pair, *offset))
            .collect();
    }
    if !progress.is_detailed() {
        return crops
            .par_iter()
            .map(|crop| read_view(reference, reference_centre, crop, plane, grid, progress))
            .collect();
    }
    let offsets: Vec<(Vec<f32>, [f64; 2])> = {
        let _phase = progress.detail_phase("view offsets");
        crops
            .par_iter()
            .map(|crop| offset_of(reference, crop, grid, progress))
            .collect()
    };
    let _phase = progress.detail_phase("cell shifts");
    crops
        .par_iter()
        .zip(&offsets)
        .map(|(crop, (padded, offset))| {
            read_view_at(
                reference,
                reference_centre,
                crop,
                padded,
                *offset,
                plane,
                grid,
                progress,
            )
        })
        .collect()
}

/// How many directions `w` carries information along.
pub(super) fn rank(w: Sym2) -> usize {
    let ([l1, l2], _) = eigen(w);
    usize::from(l1 > RANK_EPS) + usize::from(l2 > RANK_EPS)
}

/// `aᵀ W b` for the symmetric `w`.
pub(super) fn quad(a: [f64; 2], w: Sym2, b: [f64; 2]) -> f64 {
    a[0] * (w[0] * b[0] + w[1] * b[1]) + a[1] * (w[1] * b[0] + w[2] * b[1])
}

/// One round's reading of every cell across the views, with each cell's
/// class and the mask.
pub(super) struct Analysis {
    /// Per view, whether each cell's shift was measured.
    pub(super) ok: Vec<Vec<bool>>,
    /// Per view, each cell's shift less the median over the patch's own
    /// measured cells, `[x, y]` samples: what the plane leaves unexplained.
    pub(super) residual: Vec<Vec<[f64; 2]>>,
    /// Per view, each cell's information.
    pub(super) information: Vec<Vec<Sym2>>,
    /// Per view, each cell's parallax per scene unit of height.
    pub(super) parallax: Vec<Vec<[f64; 2]>>,
    /// The factor the heights' σ are inflated by: the square root of the
    /// patch's central cells' median χ² per degree of freedom, at least 1.
    pub(super) scale: f64,
    /// Each cell's height above the plane, half-extents; `NaN` with no view.
    pub(super) height: Vec<f64>,
    /// Each cell's height σ, half-extents, inflated by the noise scale;
    /// infinite with no information.
    pub(super) sigma: Vec<f64>,
    /// Each cell's class.
    pub(super) classes: Vec<MaskedPlaneCellClass>,
    /// The mask: the member cells connected to the centre and the unknown
    /// cells they enclose.
    pub(super) mask: Vec<bool>,
    /// Whether each cell's centre lies in the patch's own square.
    pub(super) in_patch: Vec<bool>,
    /// Each cell's median match at the plane ([`ViewCells::match_at_plane`])
    /// over the views that read it; `NaN` where none did.
    pub(super) match_at_plane: Vec<f64>,
}

/// The thresholds a cell's class is tested against, moved by its class at
/// the reading before (hysteresis): a member stays a member until its
/// height clears the bar by `hysteresis` σ, a cell off the plane stays off
/// until it falls that far under it, and a cell with no consistent height
/// keeps that class until its χ² falls by the same factor.
fn limits(before: Option<MaskedPlaneCellClass>) -> (f64, f64) {
    let (k, hyst, chi) = (HEIGHT_SIGMAS, HYSTERESIS_SIGMAS, MAX_CHI2);
    let Some(before) = before else {
        return (k, chi);
    };
    let factor = (k + hyst) / k;
    let k_lim = match before {
        MaskedPlaneCellClass::Member => k + hyst,
        MaskedPlaneCellClass::Off => k - hyst,
        _ => k,
    };
    let chi_lim = if before == MaskedPlaneCellClass::NoHeight {
        chi / factor
    } else {
        chi * factor
    };
    (k_lim, chi_lim)
}

/// Every cell's height, class and the mask from the views' readings.
/// `before` is each cell's class at the reading before, for the
/// hysteresis; `None` at a first reading.
pub(super) fn summarise(
    reference: &ReferenceCells,
    views: &[ViewCells],
    grid: &CellGrid,
    before: Option<&[MaskedPlaneCellClass]>,
) -> Analysis {
    let cells = grid.cells();
    let positions: Vec<[f64; 2]> = (0..cells).map(|k| grid.centre_half_extents(k)).collect();
    let in_patch: Vec<bool> = positions
        .iter()
        .map(|p| p[0].abs() <= 1.0 && p[1].abs() <= 1.0)
        .collect();
    let central: Vec<bool> = positions
        .iter()
        .map(|p| p[0].abs() <= 0.5 && p[1].abs() <= 0.5)
        .collect();

    // Each view's shifts recentred on the median over the patch's own cells:
    // the plane predicts the same shift everywhere on it.
    let residual: Vec<Vec<[f64; 2]>> = views
        .iter()
        .map(|v| {
            let sel: Vec<usize> = (0..cells).filter(|&k| v.ok[k] && in_patch[k]).collect();
            let median = if sel.len() >= 3 {
                let axis = |a: usize| {
                    let mut xs: Vec<f64> = sel.iter().map(|&k| v.shift[k][a]).collect();
                    median_in_place(&mut xs)
                };
                [axis(0), axis(1)]
            } else {
                [0.0; 2]
            };
            v.shift
                .iter()
                .map(|s| [s[0] - median[0], s[1] - median[1]])
                .collect()
        })
        .collect();

    // One height per cell along the views' parallax directions.
    let mut height = vec![f64::NAN; cells];
    let mut sigma = vec![f64::INFINITY; cells];
    let mut chi2 = vec![f64::NAN; cells];
    let mut counted = vec![0usize; cells];
    let mut match_at_plane = vec![f64::NAN; cells];
    for k in 0..cells {
        let (mut bwb, mut bwe, mut ewe, mut dofs) = (0.0, 0.0, 0.0, 0usize);
        for (v, e) in views.iter().zip(&residual) {
            if !v.ok[k] {
                continue;
            }
            let (w, b, e) = (v.information[k], v.parallax[k], e[k]);
            let r = rank(w);
            if r > 0 {
                counted[k] += 1;
            }
            dofs += r;
            bwb += quad(b, w, b);
            bwe += quad(b, w, e);
            ewe += quad(e, w, e);
        }
        if bwb > 0.0 {
            height[k] = bwe / bwb;
            sigma[k] = 1.0 / bwb.sqrt();
            let chi = ewe - bwe * bwe / bwb;
            if dofs > 1 {
                chi2[k] = chi / (dofs - 1) as f64;
            }
        }
        let mut z: Vec<f64> = views
            .iter()
            .map(|v| v.match_at_plane[k])
            .filter(|z| z.is_finite())
            .collect();
        if !z.is_empty() {
            match_at_plane[k] = median_in_place(&mut z);
        }
    }

    // The patch's own central cells set the noise level.
    let mut central_chi2: Vec<f64> = (0..cells)
        .filter(|&k| central[k] && counted[k] >= 1 && chi2[k].is_finite())
        .map(|k| chi2[k])
        .collect();
    let scale = if central_chi2.len() >= 2 {
        median_in_place(&mut central_chi2).max(1.0).sqrt()
    } else {
        1.0
    };

    let h = grid.half_extent;
    let mut classes = vec![MaskedPlaneCellClass::NoHeight; cells];
    for k in 0..cells {
        let sig = sigma[k] * scale;
        let chi = chi2[k] / (scale * scale);
        let hgt = if height[k].is_finite() {
            height[k]
        } else {
            0.0
        };
        let z = hgt.abs() / sig;
        let widest = views
            .iter()
            .filter(|v| v.ok[k])
            .map(|v| v.parallax[k][0].hypot(v.parallax[k][1]))
            .fold(0.0, f64::max);
        let parallax_px = hgt.abs() * widest * grid.px_per_sample;
        let sig_he = sig / h;
        let known = counted[k] >= 1 && sig_he.is_finite() && sig_he <= MAX_HEIGHT_SIGMA;
        let (k_lim, chi_lim) = limits(before.map(|b| b[k]));
        let consistent = counted[k] >= 1 && (if chi.is_nan() { 0.0 } else { chi }) <= chi_lim;
        let off = z > k_lim && parallax_px > OFF_PARALLAX_PX;
        classes[k] = if reference.coverage[k] < MIN_CELL_COVERAGE {
            MaskedPlaneCellClass::Unseen
        } else if !known {
            MaskedPlaneCellClass::Unknown
        } else if !consistent {
            MaskedPlaneCellClass::NoHeight
        } else if off {
            MaskedPlaneCellClass::Off
        } else {
            MaskedPlaneCellClass::Member
        };
    }
    let mask = mask_of(&classes, grid);
    Analysis {
        ok: views.iter().map(|v| v.ok.clone()).collect(),
        residual,
        information: views.iter().map(|v| v.information.clone()).collect(),
        parallax: views.iter().map(|v| v.parallax.clone()).collect(),
        scale,
        height: height.iter().map(|x| x / h).collect(),
        sigma: sigma.iter().map(|s| s * scale / h).collect(),
        classes,
        mask,
        in_patch,
        match_at_plane,
    }
}

/// The 4-connected components of the cells `passable` says, as one label per
/// cell (`0` for a cell not passable, components from 1).
pub(in crate::bench) fn components(passable: &[bool], per_side: usize) -> Vec<usize> {
    let mut label = vec![0usize; passable.len()];
    let mut next = 0;
    let mut stack = Vec::new();
    for start in 0..passable.len() {
        if !passable[start] || label[start] != 0 {
            continue;
        }
        next += 1;
        label[start] = next;
        stack.push(start);
        while let Some(k) = stack.pop() {
            let (r, c) = (k / per_side, k % per_side);
            let mut visit = |q: usize| {
                if passable[q] && label[q] == 0 {
                    label[q] = next;
                    stack.push(q);
                }
            };
            if r > 0 {
                visit(k - per_side);
            }
            if r + 1 < per_side {
                visit(k + per_side);
            }
            if c > 0 {
                visit(k - 1);
            }
            if c + 1 < per_side {
                visit(k + 1);
            }
        }
    }
    label
}

/// The cells of `passable` connected to the patch's centre: the components
/// holding a passable cell in the central half of the patch's square, or
/// where there is none, the component of the passable cell nearest the
/// centre when it lies within one half-extent of it.
pub(super) fn connected_from_centre(passable: &[bool], grid: &CellGrid) -> Vec<bool> {
    let label = components(passable, grid.per_side);
    let positions: Vec<[f64; 2]> = (0..passable.len())
        .map(|k| grid.centre_half_extents(k))
        .collect();
    let mut keep: Vec<usize> = (0..passable.len())
        .filter(|&k| passable[k] && positions[k][0].abs() <= 0.5 && positions[k][1].abs() <= 0.5)
        .map(|k| label[k])
        .collect();
    if keep.is_empty() {
        let nearest = (0..passable.len())
            .filter(|&k| passable[k])
            .map(|k| (k, positions[k][0].powi(2) + positions[k][1].powi(2)))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((k, _)) = nearest.filter(|&(_, d)| d <= 1.0) {
            keep.push(label[k]);
        }
    }
    label.iter().map(|l| *l != 0 && keep.contains(l)).collect()
}

/// The mask: the member cells connected to the centre, and the unknown cells
/// they enclose (in a hole of that region that touches no edge of the read
/// square).
pub(super) fn mask_of(classes: &[MaskedPlaneCellClass], grid: &CellGrid) -> Vec<bool> {
    let member: Vec<bool> = classes
        .iter()
        .map(|c| *c == MaskedPlaneCellClass::Member)
        .collect();
    let region = connected_from_centre(&member, grid);
    let outside: Vec<bool> = region.iter().map(|r| !r).collect();
    let label = components(&outside, grid.per_side);
    let g = grid.per_side;
    let mut border = std::collections::BTreeSet::new();
    for i in 0..g {
        for k in [i, (g - 1) * g + i, i * g, i * g + g - 1] {
            border.insert(label[k]);
        }
    }
    (0..classes.len())
        .map(|k| {
            region[k]
                || (label[k] != 0
                    && !border.contains(&label[k])
                    && classes[k] == MaskedPlaneCellClass::Unknown)
        })
        .collect()
}
