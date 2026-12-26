// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Reading a masked-plane fit's cell positions at a place between cells:
//! [`MaskedPlaneCellPositions`], which a translation of the patch places the
//! moved patch's keypoints from.
//!
//! A place is named by a pixel of one view's photograph, and the answer is
//! where each other view's photograph shows the same place of the surface.
//! Nothing here reads a camera, a pose or the plane the cells were laid on:
//! a row of positions is a map from the cells' grid to one photograph, the
//! place is found on the grid through the row of the view that names it,
//! and every other row is read there. `specs/core/bench/masked-plane-normal.md`
//! § "Reading the positions at a place" states the rule and why each
//! threshold is what it is.
//!
//! The arithmetic is `f64` over the stored `f32` positions: a fit is of at
//! most 25 cells, and the differences of positions it solves from are
//! thousandths of a pixel in coordinates of thousands, which `f32` sums
//! would round away.

use nalgebra::{Matrix3, Vector3};

use super::super::super::track::EditableTrack;
use super::cells::offset_reach;
use super::{MaskedPlaneFit, CELL_REACH};

/// How far from a place a cell is read for it, in cell steps along each of
/// the grid's axes: the cells of the five by five block about the place.
const WINDOW_STEPS: f64 = 2.0;
/// The fewest cells a place's estimate is taken from. Eight cells of a five
/// by five block cannot lie on one line, so they give a slope along both
/// axes, and their sixteen equations over the fit's six numbers leave ten to
/// find a wrong match by.
const MIN_CELLS: usize = 8;
/// A cell is left out of the estimate where its position is further from
/// the fit than this many times the median distance of the cells in it.
const REJECT_MEDIANS: f64 = 3.0;
/// The least distance a cell is left out at, in samples of the read square:
/// about what a matched shift is measured to. It keeps positions that fit
/// to rounding from leaving one another out.
const REJECT_FLOOR_SAMPLES: f64 = 0.1;
/// How many times the fit and the leaving-out are repeated.
const REJECT_PASSES: usize = 3;
/// The furthest the mean place of the cells an estimate is taken from may
/// be from the place, in cell steps. Past it the cells lie to one side and
/// the estimate would be an extrapolation.
const MAX_MEAN_STEPS: f64 = 1.0;
/// The most steps taken to find a pixel's place on the grid.
const LOCATE_ITERATIONS: usize = 8;
/// A place is found once a step moves it by less than this, in cell steps.
const LOCATED_STEPS: f64 = 1e-3;
/// How far the reference's keypoint may be from where the reference's row
/// puts the grid's centre, in samples, for the positions to be of a track.
const SAME_KEYPOINT_SAMPLES: f64 = 0.1;
/// What is allowed beyond the two searches' reaches between another view's
/// keypoint and where its row puts the grid's centre, in samples: the
/// sub-sample part of each search and the estimate's own error.
const REACH_SLACK_SAMPLES: f64 = 2.0;

/// The cell positions of one masked-plane fit, with what says which track
/// and which grid they are of: what a translation of the patch places the
/// moved patch's keypoints from
/// ([`translate_patch`](crate::bench::translate_patch)).
/// [`MaskedPlaneFit::cell_positions_view`] borrows it from a fit that
/// reported positions.
///
/// It is a type of its own, and not the whole [`MaskedPlaneFit`], so that a
/// caller that holds a fit's fields in another form, as the Python binding
/// holds the report's dict, can state these without stating the rest.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaskedPlaneCellPositions<'a> {
    /// The observation [`Self::rows`]' first row is of
    /// ([`MaskedPlaneFit::reference`]).
    pub reference: usize,
    /// The observations the rows after it are of, in their order
    /// ([`MaskedPlaneFit::views`]).
    pub views: &'a [usize],
    /// Samples along one side of the read square ([`MaskedPlaneFit::side`]).
    pub side: u32,
    /// Samples along one side of a cell (`MaskedPlaneReading::cell_side` of
    /// the fit's state); the cells are half of it apart.
    pub cell_side: u32,
    /// Cells along one side ([`MaskedPlaneFit::cells_per_side`]).
    pub cells_per_side: u32,
    /// One row per view, each one `[x, y]` per cell, row-major
    /// ([`MaskedPlaneFit::cell_positions`]).
    pub rows: &'a [Vec<[f32; 2]>],
}

impl MaskedPlaneFit {
    /// The fit's cell positions with what places them, for
    /// [`translate_patch`](crate::bench::translate_patch) and
    /// [`translate_patch_to_pixel`](crate::bench::translate_patch_to_pixel);
    /// `None` for a fit that reported none
    /// ([`MaskedPlaneNormalOptions::report_cell_positions`](super::MaskedPlaneNormalOptions::report_cell_positions)).
    pub fn cell_positions_view(&self) -> Option<MaskedPlaneCellPositions<'_>> {
        let state = self.state.as_ref()?;
        Some(MaskedPlaneCellPositions {
            reference: self.reference?,
            views: &self.views,
            side: self.side,
            cell_side: state.reading.cell_side,
            cells_per_side: self.cells_per_side,
            rows: self.cell_positions.as_deref()?,
        })
    }
}

/// One row's estimate at a place of the grid.
struct Local {
    /// The photograph position at the place, px.
    at: [f64; 2],
    /// The position's change per cell step along the grid's columns and
    /// along its rows, px.
    per_step: [[f64; 2]; 2],
}

impl Local {
    /// The move on the grid, in cell steps, that moves the position by
    /// `by` px; `None` where the row's positions span no area there.
    fn steps_for(&self, by: [f64; 2]) -> Option<[f64; 2]> {
        let [[ax, ay], [bx, by_]] = self.per_step;
        let det = ax * by_ - bx * ay;
        let steps = [
            (by[0] * by_ - bx * by[1]) / det,
            (ax * by[1] - by[0] * ay) / det,
        ];
        steps.iter().all(|s| s.is_finite()).then_some(steps)
    }

    /// Photograph px per cell step at the place: the square root of the
    /// area one step along each axis spans.
    fn px_per_step(&self) -> f64 {
        let [[ax, ay], [bx, by]] = self.per_step;
        (ax * by - bx * ay).abs().sqrt()
    }
}

impl MaskedPlaneCellPositions<'_> {
    /// The row of `observation`: `0` for the reference, `1 + i` for
    /// `views[i]`; `None` for an observation that is not a view of the fit.
    pub fn row_of(&self, observation: usize) -> Option<usize> {
        if observation == self.reference {
            return Some(0);
        }
        Some(1 + self.views.iter().position(|&view| view == observation)?)
    }

    /// The observation row `row` is of; `None` past the last view.
    pub fn observation_of(&self, row: usize) -> Option<usize> {
        match row.checked_sub(1) {
            None => Some(self.reference),
            Some(view) => self.views.get(view).copied(),
        }
    }

    /// Where each view's photograph shows the place of the surface that
    /// row `row`'s photograph shows at `pixel`: one entry per row, in
    /// photograph pixels as a keypoint is.
    ///
    /// The place is found on the cells' grid through row `row`: from the
    /// matched cell whose position in that row is nearest `pixel`, or the
    /// cell one in from the grid's edge beside it, the grid place is
    /// stepped until that row's estimate there is `pixel`. Every
    /// other row is then read at that place. A row's estimate at a place is
    /// a straight-line fit, position against grid place, to the cells that
    /// row matched within two cell steps of the place along each axis, with
    /// the cells that lie far from the fit left out and the fit repeated.
    /// Row `row`'s own entry is `pixel`.
    ///
    /// An entry is `None` where its row has no estimate at the place: fewer
    /// than eight of those cells are matched and kept, or their mean place
    /// is over one cell step from the place. The whole answer is `None`
    /// where row `row` has none at the place it names, which is so for a
    /// pixel outside the read square as that photograph shows it, and for a
    /// `row` past the last, a `pixel` that is not finite, and rows that are
    /// not one per view of `cells_per_side` squared cells.
    pub fn at_pixel(&self, row: usize, pixel: [f64; 2]) -> Option<Vec<Option<[f64; 2]>>> {
        let grid = self.grid()?;
        let per_side = grid.per_side;
        let source = self.rows.get(row)?;
        if !pixel.iter().all(|c| c.is_finite()) {
            return None;
        }
        let distance =
            |cell: &[f32; 2]| (f64::from(cell[0]) - pixel[0]).hypot(f64::from(cell[1]) - pixel[1]);
        let nearest = (source.iter().enumerate())
            .filter(|(_, cell)| distance(cell).is_finite())
            .min_by(|a, b| distance(a.1).total_cmp(&distance(b.1)))?
            .0;
        // One cell in from the grid's edge: the cells about an edge cell lie
        // to one side of it, so a corner cell has no estimate, while places
        // short of it do.
        let inward = |cell: usize| cell.clamp(1, (per_side - 2).max(1)) as f64;
        let mut place = [inward(nearest % per_side), inward(nearest / per_side)];
        let mut located = false;
        for _ in 0..LOCATE_ITERATIONS {
            let local = estimate(source, grid, place)?;
            let miss = [pixel[0] - local.at[0], pixel[1] - local.at[1]];
            let step = local.steps_for(miss)?;
            place = [place[0] + step[0], place[1] + step[1]];
            if step[0].hypot(step[1]) <= LOCATED_STEPS {
                located = true;
                break;
            }
        }
        // The last step was taken from a place with an estimate, and is too
        // short to leave it.
        if !located {
            return None;
        }
        let read = |(r, cells): (usize, &Vec<[f32; 2]>)| {
            if r == row {
                Some(pixel)
            } else {
                estimate(cells, grid, place).map(|local| local.at)
            }
        };
        Some(self.rows.iter().enumerate().map(read).collect())
    }

    /// Why these positions are not of `track` as it stands, or `Ok` where
    /// nothing checked says so.
    ///
    /// Checked: that there is one row of every cell per view; that the
    /// reference and the views are observations of the track, each named
    /// once; that the reference observation's keypoint is where the
    /// reference's row puts the grid's centre, to a tenth of a sample; and
    /// that each other view's keypoint is within the fit's two searches'
    /// reaches of where its row puts the centre. The patch's frame is not
    /// checked: a position is a place in a photograph, which a turn or a
    /// resize of the patch about its centre does not move. The positions
    /// record no image, so a track whose observations name other images at
    /// the same keypoints is not told apart; a caller that keeps a fit
    /// keeps that rule.
    pub(in crate::bench) fn of_track(&self, track: &EditableTrack) -> Result<(), &'static str> {
        let Some(grid) = self.grid() else {
            return Err("its cell positions are not one row of every cell for each view");
        };
        let named = || std::iter::once(self.reference).chain(self.views.iter().copied());
        let count = track.observations.len();
        let once = |o: usize| named().filter(|&other| other == o).count() == 1;
        if !named().all(|o| o < count && once(o)) {
            return Err("its views are not observations of this track, each named once");
        }
        // The grid's centre, in cell steps from the first cell: a cell's
        // centre is half a cell into it, and the read square's is half its
        // side in.
        let step = grid.step_samples;
        let centre = (f64::from(self.side) - f64::from(self.cell_side)) / (2.0 * step);
        let reach = (offset_reach(self.side as usize) + CELL_REACH as usize) as f64;
        // How far `observation`'s keypoint is from where `row` puts the
        // grid's centre, in samples; `None` where either is missing.
        let off_samples = |row: usize, observation: usize| {
            let keypoint = track.observations[observation].track.as_ref()?.keypoint?;
            let keypoint = keypoint.map(f64::from);
            let local = estimate(self.rows.get(row)?, grid, [centre, centre])?;
            let miss = [keypoint[0] - local.at[0], keypoint[1] - local.at[1]];
            let steps = local.steps_for(miss)?;
            Some(steps[0].hypot(steps[1]) * step)
        };
        match off_samples(0, self.reference) {
            Some(off) if off <= SAME_KEYPOINT_SAMPLES => {}
            Some(_) => return Err("its reference was read at another keypoint"),
            None => return Err("its reference has no keypoint or no cells at the centre"),
        }
        for (i, &view) in self.views.iter().enumerate() {
            // A view with no keypoint, or with no cells matched at the
            // centre, has nothing to be checked by.
            if off_samples(1 + i, view).is_some_and(|off| off > reach + REACH_SLACK_SAMPLES) {
                return Err("a view's keypoint is not where the fit read that view");
            }
        }
        Ok(())
    }

    /// The cells' grid, where the rows are one per view of `cells_per_side`
    /// squared cells each and there are at least two cells a side.
    fn grid(&self) -> Option<Grid> {
        let per_side = self.cells_per_side as usize;
        let cells = per_side.checked_mul(per_side)?;
        let whole = per_side >= 2
            && self.rows.len() == 1 + self.views.len()
            && self.rows.iter().all(|row| row.len() == cells);
        whole.then_some(Grid {
            per_side,
            step_samples: f64::from((self.cell_side / 2).max(1)),
        })
    }
}

/// The layout of the cells a row holds.
#[derive(Clone, Copy)]
struct Grid {
    /// Cells along one side.
    per_side: usize,
    /// Samples of the read square from one cell to the next: half a cell.
    step_samples: f64,
}

/// `row`'s estimate at `place`, in cell steps from the first cell along the
/// grid's columns and rows; `None` where the row has too few matched cells
/// about the place (see [`MaskedPlaneCellPositions::at_pixel`]).
fn estimate(row: &[[f32; 2]], grid: Grid, place: [f64; 2]) -> Option<Local> {
    let per_side = grid.per_side;
    if !place.iter().all(|c| c.is_finite()) {
        return None;
    }
    // The cells within the window along one axis; empty past either end.
    let last = (per_side - 1) as f64;
    let span = |c: f64| {
        let (low, high) = ((c - WINDOW_STEPS).ceil(), (c + WINDOW_STEPS).floor());
        (low.max(0.0) as usize)..(high.min(last) + 1.0).max(0.0) as usize
    };
    // Each matched cell: its place from `place`, in steps, and its position.
    let mut cells: Vec<([f64; 2], [f64; 2])> = Vec::with_capacity(25);
    for j in span(place[1]) {
        for i in span(place[0]) {
            let at = row.get(j * per_side + i)?.map(f64::from);
            if at.iter().all(|c| c.is_finite()) {
                cells.push(([i as f64 - place[0], j as f64 - place[1]], at));
            }
        }
    }
    let mut kept = vec![true; cells.len()];
    let mut local = fit(&cells, &kept)?;
    for _ in 0..REJECT_PASSES {
        let distance = |(d, at): &([f64; 2], [f64; 2])| {
            let [[ax, ay], [bx, by]] = local.per_step;
            let x = local.at[0] + ax * d[0] + bx * d[1] - at[0];
            let y = local.at[1] + ay * d[0] + by * d[1] - at[1];
            x.hypot(y)
        };
        let of_kept: Vec<f64> = (cells.iter().zip(&kept))
            .filter(|(_, &k)| k)
            .map(|(cell, _)| distance(cell))
            .collect();
        let floor = REJECT_FLOOR_SAMPLES * local.px_per_step() / grid.step_samples;
        let bar = (REJECT_MEDIANS * crate::numeric::median(&of_kept)).max(floor);
        let next: Vec<bool> = cells.iter().map(|cell| distance(cell) <= bar).collect();
        if next == kept {
            break;
        }
        kept = next;
        local = fit(&cells, &kept)?;
    }
    Some(local)
}

/// The straight-line fit of position against place to the cells `kept`
/// marks; `None` with fewer than [`MIN_CELLS`] of them, where their mean
/// place is over [`MAX_MEAN_STEPS`] from the place, and where the fit has
/// no finite answer.
fn fit(cells: &[([f64; 2], [f64; 2])], kept: &[bool]) -> Option<Local> {
    let used = || cells.iter().zip(kept).filter(|(_, &k)| k).map(|(c, _)| c);
    let n = used().count();
    if n < MIN_CELLS {
        return None;
    }
    let mut normal = Matrix3::<f64>::zeros();
    let mut rhs = [Vector3::<f64>::zeros(); 2];
    for (d, at) in used() {
        let row = Vector3::new(1.0, d[0], d[1]);
        normal += row * row.transpose();
        rhs[0] += row * at[0];
        rhs[1] += row * at[1];
    }
    let mean = [normal[(0, 1)] / n as f64, normal[(0, 2)] / n as f64];
    if mean[0].hypot(mean[1]) > MAX_MEAN_STEPS {
        return None;
    }
    let inverse = normal.try_inverse()?;
    let (x, y) = (inverse * rhs[0], inverse * rhs[1]);
    let finite = x.iter().chain(y.iter()).all(|c| c.is_finite());
    finite.then_some(Local {
        at: [x[0], y[0]],
        per_step: [[x[1], y[1]], [x[2], y[2]]],
    })
}
