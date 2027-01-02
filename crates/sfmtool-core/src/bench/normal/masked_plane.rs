// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The masked-plane normal, [`masked_plane_normal`]: Grown Plane Normal
//! first, then a fit of the plane to only the part of a wider square that
//! lies on it.
//!
//! `specs/core/bench/masked-plane-normal.md` is the design. After Grown
//! Plane Normal has run, each round of the masked fit renders every chosen
//! view onto the current plane over a square of three half-extents a side-half, at
//! about one photograph pixel of the finest view per sample up to twice the
//! patch resolution, and cuts it into overlapping cells. Each view is read
//! at its keypoint, where its photograph sees the patch's centre: its render
//! is of the read square slid onto that keypoint
//! (`OrientedPatch::seen_at_keypoint`), as the Grown Plane stage and the
//! surface's texel renders read it, so a view is read where its photograph
//! shows the point whatever its pose projects, and its parallax is taken at
//! that place. In each view each
//! cell's shift from the reference is
//! searched for, with its information from the reference's texture along the
//! directions the texture locks; one height per cell is fitted across the
//! views along their parallax directions, and each cell is classed as on the
//! plane, off it, fitting no one height, or unknown. The mask is the member
//! cells connected to the patch's centre and the unknown cells they enclose.
//! The plane's tilt is fitted to the mask's member cells with a free offset
//! per view, a damped and capped step is taken, and the next round reads the
//! new plane; a step that lowers the fitted cells' match at the plane is
//! halved, and the rounds stop when the fitted tilt is small, when a step
//! turns back within its σ, or when no shorter step is accepted.
//!
//! With [`MaskedPlaneNormalOptions::colour_reading`], a point whose every
//! view the value's colour test judges is read by colour: its crops are
//! taken into the common colour space and compared as they are, a shift
//! being the displacement of least misfit where the ZNCC reading takes that
//! of greatest ZNCC, and a view the colour test flags over its limit on the
//! measured surface is left out of the fit. Every other point, and every
//! point without that setting, is read by ZNCC.
//!
//! - `crops`: every view rendered on the round's plane, on one grid;
//! - `common_plane`: that plane and its grid;
//! - `texture`: a render's structure tensor, its significance against noise
//!   and the noise estimate;
//! - `cells`: the renders cut into cells, each view's reading of them, the
//!   heights, the classes and the mask;
//! - `colour`: a view's reading of the cells by colour, and the policy for
//!   a view the colour test flags;
//! - `fit`: the tilt fitted to the selected cells;
//! - `positions`: the reported cell positions read at a place between
//!   cells, for a step that lays a patch beside this one;
//! - `report`: the report's public types;
//! - `surface`: the patch surface measured from the last plane's cells, in
//!   a value that holds patch surfaces.

use std::sync::{Arc, Mutex};

use nalgebra::{Point3, Vector3};

use crate::camera::sampler::{RegionPool, ViewRegions};
use crate::camera::warp_map::patch_grid_jacobian;
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Progress;
use crate::reconstruction::edited::{BaseColourTest, BaseColourTestError, EditedReconstruction};
use crate::reconstruction::inconsistent_colour::{ColourCrop, ColourTest};
use sfmtool_sfmr_format::{pack_visibility_bits, PatchSurfaceStatus};

use super::super::evaluate::{
    check_observation_views, check_views, evaluate_rendering_bitmap, seed_of, EvaluateError,
};
use super::super::patch_surface::{stored_frame, TrackPatchSurface};
use super::super::steps::tilt_patch;
use super::super::track::{EditableTrack, Stage};
use super::grown_plane::solve::angle_deg;
use super::grown_plane::{grown_plane_turning, Tuning};
use super::working_memory::{closing_bytes, grid_bytes, WorkingCause, WorkingMemory, WorkingSizes};
use super::{
    check_ranges, closing_options, in_views_once, mean_view_direction, normal_preconditions,
    patch_frame_of, turn_and_read, view_directions, NormalError, NormalEstimate, NormalReport,
    TurnSurface, DEFAULT_RESOLUTION,
};

mod cells;
mod colour;
mod common_plane;
mod crops;
mod fit;
mod positions;
mod report;
pub(crate) mod surface;
mod texture;

#[cfg(test)]
mod tests;

pub use positions::MaskedPlaneCellPositions;
pub use report::{
    MaskedPlaneCellClass, MaskedPlaneColourTest, MaskedPlaneFit, MaskedPlaneOutcome,
    MaskedPlaneReading, MaskedPlaneShares, MaskedPlaneSkipReason, MaskedPlaneStart,
    MaskedPlaneState, MaskedPlaneSurface, MaskedPlaneWarmStart,
};

pub(in crate::bench) use cells::components;
use cells::{read_views, summarise, Analysis, CellGrid, ColourCrops, ReferenceCells, ViewCells};
use colour::colour_crop;
pub(crate) use colour::FlaggedViewPolicy;
use common_plane::CommonPlane;
use crops::{render_crops, Crop, CropGrid};
use fit::{fit_tilt, sigma_along_deg, sigmas_deg, TiltFit};

/// The step's name, as Track View's entry shows it. One constant, so the
/// name can change in one place.
pub const MASKED_PLANE_NORMAL: &str = "Masked Plane Normal";

/// How many read samples the step allows per patch sample along the read
/// square: a patch is read at no more than twice its own resolution.
const READ_SAMPLES_PER_PATCH_SAMPLE: f64 = 2.0;
/// The fewest samples along one side of the read square: two of the widest
/// cells [`MaskedPlaneNormalOptions::cell_side`] allows, and six of the
/// default's.
const MIN_READ_SAMPLES: u32 = 48;
/// The most samples along one side of the read square at any settings, which
/// bounds the memory of the views' crops.
const MAX_READ_SAMPLES: u32 = 1024;
/// The most cells' sides the read square may be, 7 times the defaults' 18.
/// Cells overlap by half, so it bounds them at 255 a side: what a view's
/// reading holds, and the time the surface takes, grow with their number.
const MAX_CELL_SIDES_READ: u32 = 128;
/// The most views read, the reference among them: the view nearest the mean
/// viewing direction, then each time the view farthest in angle from those
/// already chosen.
const MAX_VIEWS: usize = 8;
/// A view more than this from a round's plane normal is not read in that
/// round, degrees.
const MAX_VIEW_ANGLE_DEG: f64 = 85.0;
/// How far a cell's shift is searched for, in samples: half a cell of the
/// default side.
const CELL_REACH: u32 = 4;
/// A cell's shift in a view is measured only where its ZNCC at the peak
/// reaches this.
const MIN_VIEW_ZNCC: f64 = 0.5;
/// A floor on the precision of one cell's shift, in samples.
const SHIFT_FLOOR_SAMPLES: f64 = 0.05;
/// A cell is unseen when less than this share of the reference's render over
/// it is on the photograph.
const MIN_CELL_COVERAGE: f64 = 0.95;
/// A height more than this many `σ` off the plane, and past
/// [`OFF_PARALLAX_PX`], is off it.
const HEIGHT_SIGMAS: f64 = 3.0;
/// A cell whose χ² per degree of freedom is over this fits no one height.
const MAX_CHI2: f64 = 4.0;
/// A cell whose height's `σ` is over this many half-extents is unknown.
const MAX_HEIGHT_SIGMA: f64 = 0.5;
/// A height is off the plane only where it moves the widest view by more
/// than this, in photograph pixels.
const OFF_PARALLAX_PX: f64 = 1.0;
/// A cell changes class only when it clears a bar by this many `σ`.
const HYSTERESIS_SIGMAS: f64 = 1.0;
/// The cells' information is divided by this, because neighbouring cells
/// share samples.
const OVERLAP: f64 = 4.0;
/// Huber's constant on a cell's whitened residual in the tilt fit.
const HUBER: f64 = 2.0;
/// The tilt fit's reweighting iterations.
const FIT_ITERATIONS: u32 = 5;
/// The most rounds.
const MAX_ROUNDS: u32 = 25;
/// The step taken is this share of the fitted tilt.
const DAMPING: f64 = 0.6;
/// A step longer than this is shortened to it, degrees.
const MAX_STEP_DEG: f64 = 8.0;
/// A round whose fitted tilt is under this ends the fit, and the full fitted
/// tilt is taken, degrees.
const CONVERGED_DEG: f64 = 0.15;
/// A step that turns back against the one before and is under this many times
/// its `σ` ends the fit at the middle of the swing.
const REVERSAL_SIGMAS: f64 = 2.0;
/// A step after which the fitted cells' mean ZNCC at the plane falls by more
/// than this is halved.
const READ_BACK_DROP: f64 = 0.01;
/// How many times a step is halved before the plane before it is kept.
const MAX_STEP_HALVINGS: u32 = 3;

/// Where [`masked_plane_normal`] starts, what it reads and at what size.
///
/// Everything else the step reads, classes and fits with is a constant of
/// this module; `specs/core/bench/masked-plane-normal.md` § "Constants" gives
/// each value and what it is set against.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Params)]
pub struct MaskedPlaneNormalOptions {
    /// Where the masked fit starts.
    pub start: MaskedPlaneStart,
    /// The read square's half side, in patch half-extents.
    #[param(range = 1.0..)]
    pub read_half_extents: f64,
    /// A cell's side, in samples, an even number; neighbouring cells are half
    /// a cell apart.
    #[param(range = 2..=24)]
    pub cell_side: u32,
    /// Whether the masked fit, and the choice of which texels are part of the
    /// patch's surface, read a point by colour where the reconstruction's
    /// colour test judges every view the step reads of it, and leave out of
    /// the fit a view the test flags over the limit. Off, every point is read
    /// by ZNCC and the colour test decides only the visibility bits of the
    /// views of calibrated images.
    // See `specs/core/bench/masked-plane-normal.md` § "The colour reading".
    pub colour_reading: bool,
    /// Samples along one side of the patch where the reconstruction stores no
    /// patch bitmaps; one that stores them is rendered and read back at their
    /// resolution. The read square is read at one photograph pixel of the
    /// finest view per sample, and at no more than twice this resolution over
    /// it: 144 samples a side at the defaults. The Grown Plane stage runs at
    /// this resolution too.
    ///
    /// The memory a step holds and the time it takes grow with its square.
    #[param(range = 2..=1024)]
    pub resolution: u32,
    /// A state a call on the same patch left, to start from: the classes
    /// continue the hysteresis and the selected cells are the first round's.
    /// A state the step can use also skips the Grown Plane stage under
    /// [`MaskedPlaneStart::GrownPlaneFirst`]: the state belongs to the
    /// placement it was left at, which is a masked fit's answer. The caller
    /// passes a state only for the placement it was left at, with the
    /// keypoints its cells were read at. `None`.
    ///
    /// A state read with other settings than these is not used: one whose
    /// [`MaskedPlaneState::reading`] is not [`Self::reading`].
    #[param(skip)]
    pub warm_start: Option<MaskedPlaneState>,
    /// Whether the report gives, for each view of the fit, where its
    /// photograph shows each cell of the read square
    /// ([`MaskedPlaneFit::cell_positions`]). `false`: the positions are two
    /// numbers per cell and view, 78 KB at the defaults with eight views and
    /// six times the per-cell state, which a caller that runs the step over
    /// every point of a reconstruction would hold for each. They are for a
    /// caller that places something beside the patch from what the views
    /// matched. The setting changes nothing else the step does or reports.
    #[param(skip)]
    pub report_cell_positions: bool,
}

impl Default for MaskedPlaneNormalOptions {
    fn default() -> Self {
        Self {
            start: MaskedPlaneStart::GrownPlaneFirst,
            read_half_extents: 3.0,
            cell_side: 8,
            colour_reading: false,
            resolution: DEFAULT_RESOLUTION,
            warm_start: None,
            report_cell_positions: false,
        }
    }
}

impl MaskedPlaneNormalOptions {
    /// The settings the cells are read and classed with, which a per-cell
    /// state carries so that a call with others does not continue from it.
    /// `start` does not enter a cell's class, so a call that changes only it
    /// continues.
    pub fn reading(&self) -> MaskedPlaneReading {
        // Every field is named, so a new setting is sorted into one side or
        // the other here before this compiles.
        let Self {
            read_half_extents,
            cell_side,
            colour_reading,
            resolution,
            start: _,
            warm_start: _,
            report_cell_positions: _,
        } = *self;
        MaskedPlaneReading {
            read_half_extents,
            cell_side,
            colour_reading,
            resolution,
        }
    }

    /// Whether the settings are ones the step takes, naming the first that
    /// fails as [`NormalError::BadMaskedPlaneOption`] by its key path: every
    /// setting within the range its schema states, and an even cell.
    pub fn check(&self) -> Result<(), NormalError> {
        check_ranges(self).map_err(NormalError::BadMaskedPlaneOption)?;
        if !self.cell_side.is_multiple_of(2) {
            return Err(NormalError::BadMaskedPlaneOption("cell_side".to_owned()));
        }
        Ok(())
    }

    /// The most samples along one side of the read square, an even number:
    /// [`READ_SAMPLES_PER_PATCH_SAMPLE`] times the patch resolution over the
    /// square's width, held to [`MIN_READ_SAMPLES`] from below and to
    /// [`MAX_READ_SAMPLES`] and [`MAX_CELL_SIDES_READ`] cells' sides from
    /// above.
    fn max_read_samples(&self) -> u32 {
        let most = MAX_READ_SAMPLES.min(MAX_CELL_SIDES_READ * self.cell_side);
        let samples =
            READ_SAMPLES_PER_PATCH_SAMPLE * f64::from(self.resolution) * self.read_half_extents;
        // A float past `u32` is its largest value, so the clamp holds it.
        (samples.round() as u32)
            .clamp(MIN_READ_SAMPLES, most)
            .next_multiple_of(2)
    }

    /// An upper bound on what the masked fit and the surface's reading hold,
    /// after the Grown Plane stage.
    pub(super) fn reading_memory(&self, sizes: WorkingSizes) -> WorkingMemory {
        // The largest grid `CellGrid::new` lays, and its crops' side.
        let side = self.max_read_samples();
        let grid = CellGrid::new(side as usize, 1.0, 1.0, 1.0, self);
        let crop = side + 2 * grid.margin as u32;
        let cells = grid.cells() as u64;
        let per_cell = |bytes: u64| cells.saturating_mul(bytes);
        // Per view and sample of its crop: the crop and its padded copy, or by
        // colour the crop with its stored samples, its copy in the common
        // colour space and its pair with the reference.
        let held = grid_bytes(crop, if self.colour_reading { 92 } else { 10 });
        // Per view and cell: the reading, 65 bytes, and the analyses, 57 each:
        // the fit holds the last round's beside its own, and the surface's
        // reading its own alone.
        let fitted = sizes.views.min(MAX_VIEWS) as u64;
        // The cells' positions, where they are reported: 8 bytes, the last
        // fitted round's beside the round's own.
        let positions = if self.report_cell_positions { 16 } else { 0 };
        // A value that holds surfaces has every view read once more.
        let (views, view_cells) = match sizes.surface_resolution {
            Some(_) => {
                let all = sizes.views as u64;
                (all, (all * 128).max(fitted * (184 + positions)))
            }
            None => (fitted, fitted * (184 + positions)),
        };
        // The crops, and the tilt fit's square matrices, two unknowns a view.
        let crops = held
            .saturating_mul(views)
            .saturating_add(grid_bytes(side, 128))
            .saturating_add(grid_bytes(2 + 2 * fitted as u32, 40));
        // The read square's side follows both settings: a refusal names the
        // one that is further above its default.
        let defaults = Self::default();
        let wide = self.read_half_extents / defaults.read_half_extents
            > f64::from(self.resolution) / f64::from(defaults.resolution);
        let square = if wide {
            "read_half_extents"
        } else {
            "resolution"
        };
        let cell_samples = u64::from(self.cell_side).pow(2);
        let read_cells = per_cell(view_cells + 8 * cell_samples + 320);
        // The surface's texels and each view's bits and colours at them.
        let texels = sizes
            .surface_resolution
            .into_iter()
            .chain(sizes.stored_resolution)
            .max()
            .unwrap_or(0);
        let texel_bytes = grid_bytes(texels, 160 + 96 * sizes.views as u64);
        WorkingMemory::of(
            (crops, WorkingCause::setting(square)),
            [
                (read_cells, WorkingCause::setting("cell_side")),
                (
                    texel_bytes,
                    WorkingCause::StoredBitmaps { resolution: texels },
                ),
                closing_bytes(self.resolution, sizes),
            ],
            // Each thread renders a view's crop, or searches one: the moved
            // copy and its summed-area tables.
            (views as usize, grid_bytes(crop, 72)),
        )
    }
}

/// Turn the track's patch to the plane fitted to the part of a square three
/// patch widths across that lies on it, after Grown Plane Normal.
///
/// Under [`MaskedPlaneStart::GrownPlaneFirst`] (the default) the track is
/// first given [`grown_plane_normal`](super::grown_plane_normal) at
/// [`MaskedPlaneNormalOptions::resolution`], and the masked fit starts from
/// the normal it leaves the patch at, unless
/// [`MaskedPlaneNormalOptions::warm_start`] holds a state the step can use,
/// or the track carries a measured patch surface stated in its own frame,
/// when the Grown Plane stage is skipped; under [`MaskedPlaneStart::Given`],
/// with that state or with that surface, it starts from the patch's own
/// normal. The masked fit
/// reads up to eight `in` views, one per
/// image: the one nearest the mean viewing direction is the reference, and
/// each next the farthest in angle from those chosen. Each round renders them on the
/// current plane over the read square, each view through the square slid
/// onto its keypoint (`OrientedPatch::seen_at_keypoint`: the place its
/// photograph sees the patch's centre, and the centre's projection for a view
/// with no keypoint), finds the offset each view's keypoint leaves, and
/// cuts the square into cells; per cell and view, the shift beyond the
/// offset is searched for, by colour under
/// [`MaskedPlaneNormalOptions::colour_reading`] where the value's colour
/// test judges every view the step reads of the point and by ZNCC otherwise,
/// and its
/// information taken from the reference's texture, only along the
/// directions it locks against the noise. Per cell one height is fitted across the views along their
/// parallax, and the cell is classed member, off the plane, fitting no one
/// height, unknown (too little texture or baseline) or unseen, each class
/// held until a bar is cleared by one σ. The mask is the member
/// cells connected to the patch's centre and the unknown cells they enclose;
/// the plane's tilt is fitted to the mask's member cells with a free offset
/// per view.
///
/// The step taken is 0.6 of the fitted tilt, at most 8°. The next round
/// reads the new plane, and where the cells the step was fitted to match
/// worse there (their mean match at the plane, a ZNCC, falls by more than
/// 0.01) the step is halved, up to three times, before the plane
/// before it is kept ([`MaskedPlaneOutcome::ConvergedReadBack`]). The fit
/// ends converged when a round's fitted tilt is under 0.15° (that full tilt
/// is taken), or at the middle of a swing when a step turns back within two
/// of its σ; it ends without settling after 25 rounds, and keeps where
/// it was when a round has fewer than four member cells to fit or the
/// reference does not see the plane. On a track of two views the one pair
/// is read as any other.
///
/// The patch is turned from the normal it was given to the answer with
/// [`tilt_patch`] and read back, its bitmap
/// rendered. The keypoints are read, as where each view is rendered; none is
/// written and the centre does not move.
///
/// **In a value that holds patch surfaces it also measures the patch's
/// surface** (`specs/core/bench/masked-plane-normal.md` § "The measured patch
/// surface"), at the resolution of the value's surface: the plane read once
/// more against every `in` view, its cells made into a surface, the patch
/// turned to the surface's normal at the centre rather than to the masked
/// fit's answer where the surface's slope there is significant against its
/// noise (the slope taken out of the surface where it is not), and the
/// surface's rows, in the frame the turned track holds, put on the turned
/// track as its [`TrackPatchSurface`], measured, with the visibility bits of
/// each image of its `in` observations. A view's bit at an included texel is
/// set where the texel projects inside its photograph, the surface does not
/// hide it, and the view's photograph does not disagree with the surface
/// there: by colour for a view of an image the value's colour model
/// calibrates, where the point has two such views, and by the view's cell
/// shift otherwise. Under [`MaskedPlaneNormalOptions::colour_reading`], a
/// view the colour test flags over the limit of clearing inconsistent colour
/// keeps the bits the geometry gives it and is left out of the fit, which is
/// run again without it ([`MaskedPlaneFit::left_out`]).
/// The colour test is the one clearing inconsistent colour applies
/// ([`clear_inconsistent_colour`](crate::reconstruction::inconsistent_colour::clear_inconsistent_colour)),
/// against the noise floors, the bar and the minimum region that step reads
/// from a reconstruction at its default options. They are read from
/// `edited`'s base on the first call over it that measures a surface, or
/// under the colour reading on the first call over it, which
/// renders every view of the base's points and reports the phases `read
/// noise floors` and `read null views`, and kept by the base for every later
/// call. The view the cells are cut from and the observation the track's
/// bitmap is rendered from keep every bit the geometry gives them. Where it
/// measures none (the surface
/// has no included centre texel, the largest piece of it lies to one side of
/// the centre, the masked fit ended with too few member cells, or there are no
/// cells to read), the patch is turned to the masked fit's answer and its
/// track's surface is unmeasured. [`MaskedPlaneFit::surface`] says which. In a
/// value that holds no patch surface it measures none and leaves the track's
/// surface as it was.
///
/// The report carries the Grown Plane stage's report, the masked fit's
/// outcome, rounds, σ, member cells, the class shares over the patch's
/// square and the read square, and the per-cell state the next call can
/// start from through [`MaskedPlaneNormalOptions::warm_start`]. Under
/// [`MaskedPlaneNormalOptions::report_cell_positions`] it also carries where
/// each view of the fit shows each cell in its photograph
/// ([`MaskedPlaneFit::cell_positions`]).
///
/// Refused, as every normal step refuses them, for a track at the cluster
/// stage, one with no patch, one at infinity, one with fewer than two `in`
/// observations, too few views, and settings
/// [`MaskedPlaneNormalOptions::check`] refuses. Cancelled through
/// `progress` between rounds and views, as [`NormalError::Cancelled`].
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{masked_plane_normal, MaskedPlaneNormalOptions};
/// # use sfmtool_core::progress::Progress;
/// # fn run(
/// #     track: &sfmtool_core::bench::EditableTrack,
/// #     edited: &sfmtool_core::EditedReconstruction,
/// #     images: &[sfmtool_core::patch::normal_refine::ProjectedImage<'_>],
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// let (turned, report) = masked_plane_normal(
///     track,
///     edited,
///     images,
///     &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
///     &MaskedPlaneNormalOptions::default(),
///     &Progress::none(),
/// )?;
/// println!("{report}"); // "Grown Plane turned 4.9°, then masked fit converged after 8 rounds; …"
/// # let _ = turned;
/// # Ok(())
/// # }
/// ```
pub fn masked_plane_normal(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &MaskedPlaneNormalOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, NormalReport), NormalError> {
    // Patch surfaces are a mode of the value: measured only where it holds
    // them, at their resolution.
    let resolution = edited
        .base
        .point_set
        .patch_surface()
        .map(|surface| surface.resolution);
    check_views(edited, images)?;
    normal_preconditions(track)?;
    check_observation_views(track, images)?;
    options.check()?;
    let step = progress.phase("masked plane normal");
    let progress: &Progress<'_> = &step;
    let (mut turned, mut report, rows, colour_test) =
        masked_plane(track, edited, images, pool, options, resolution, progress)?;
    if let (Some(rows), Some(resolution)) = (rows, resolution) {
        let write = progress.detail_phase("surface write");
        let measured = match &rows {
            Ok(rows) => MaskedPlaneSurface::Measured {
                included_texels: rows.included() as u32,
            },
            Err(surface::NoSurface::CentreExcluded) => MaskedPlaneSurface::NoCentreTexel,
            Err(surface::NoSurface::NothingIncluded) => MaskedPlaneSurface::NoIncludedTexel,
            Err(surface::NoSurface::CentreNotSurrounded) => MaskedPlaneSurface::CentreNotSurrounded,
            Err(surface::NoSurface::CellsNotRead) => MaskedPlaneSurface::NoCellReading,
            Err(surface::NoSurface::TooFewCells) => MaskedPlaneSurface::TooFewCells,
        };
        if let NormalEstimate::MaskedPlane(fit) = &mut report.estimate {
            fit.surface = Some(measured);
            fit.colour_test = colour_test;
        }
        let mut surface_moved = false;
        if let Stage::Track(payload) = &mut turned.stage {
            let surface = stored_frame(payload).map(|frame| {
                Box::new(match rows {
                    Ok(rows) => TrackPatchSurface::measured(
                        frame,
                        resolution,
                        rows.codes,
                        rows.bits
                            .iter()
                            .map(|(image, bits)| (*image, pack_visibility_bits(bits)))
                            .collect(),
                    ),
                    Err(_) => TrackPatchSurface::unmeasured(frame, resolution),
                })
            });
            // The bitmap and the readings were taken through the surface the
            // track carried before; a new one makes the bitmap stale.
            let before = payload.patch_surface_in_frame();
            payload.patch_surface = surface;
            payload.patch_file_rows = None;
            surface_moved = payload.patch_surface_in_frame() != before;
            if surface_moved {
                payload.drop_stale_bitmap();
            }
        }
        drop(write);
        // Read the track again through the surface it now carries, with its
        // bitmap rendered again through it, so the bitmap and the readings a
        // commit writes are those of the surface it writes.
        if surface_moved {
            let again = progress.detail_phase("read again");
            let closing = closing_options(options.resolution);
            let (read, evaluate) = evaluate_rendering_bitmap(
                &turned,
                edited,
                images,
                pool,
                &closing.evaluate,
                &closing,
                &again,
            )?;
            turned = read;
            report.evaluate = evaluate;
        }
    }
    Ok((turned, report))
}

/// What one pass of the masked fit gives: the track turned and read, its
/// report, the surface's rows where the value holds surfaces, and the images
/// the colour test flags over the limit on that surface.
struct Pass {
    turned: EditableTrack,
    report: NormalReport,
    rows: Option<Result<surface::MeasuredRows, surface::NoSurface>>,
    /// The images of the views the colour test flags over the policy's limit
    /// ([`FlaggedViewPolicy::over_limit`]) on the surface this pass
    /// measured, under the colour reading; empty without it.
    over_limit: Vec<u32>,
    /// How many views the pass's fit could read: the `in` views with a
    /// direction that were not left out.
    fit_views: usize,
}

/// The masked-plane normal, measuring its surface at `surface_resolution`
/// texels a side where that is given, for a track and settings
/// [`masked_plane_normal`] has checked, inside its phase.
///
/// The masked fit and the surface are run in passes. Under
/// [`MaskedPlaneNormalOptions::colour_reading`], a view the colour test
/// flags over the limit on the surface a pass measured is left out of the
/// next pass's fit, which starts again from the same plane, until a pass
/// flags no further view over the limit or fewer than two views would be
/// left to fit. Without it there is one pass.
#[allow(clippy::type_complexity)]
fn masked_plane(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &MaskedPlaneNormalOptions,
    surface_resolution: Option<usize>,
    progress: &Progress<'_>,
) -> Result<
    (
        EditableTrack,
        NormalReport,
        Option<Result<surface::MeasuredRows, surface::NoSurface>>,
        Option<MaskedPlaneColourTest>,
    ),
    NormalError,
> {
    let given = patch_frame_of(track).normal();
    // A per-cell state this step can use belongs to the placement it was
    // left at, so the given normal already is a masked fit's answer; and a
    // measured patch surface stated in the patch's own frame says the frame
    // is the one to continue from, whatever measured or turned it. The
    // Grown Plane stage, which is there to bring a far start within the
    // masked fit's reach, would only move it away.
    let grown_plane_skipped = match options.start {
        MaskedPlaneStart::Given => None,
        MaskedPlaneStart::GrownPlaneFirst
            if options.warm_start.as_ref().is_some_and(|state| {
                warm_start_fits(state, patch_frame_of(track).half_extent[0], options)
                    == MaskedPlaneWarmStart::Used
            }) =>
        {
            Some(MaskedPlaneSkipReason::PerCellState)
        }
        MaskedPlaneStart::GrownPlaneFirst if measured_in_own_frame(track) => {
            Some(MaskedPlaneSkipReason::MeasuredSurface)
        }
        MaskedPlaneStart::GrownPlaneFirst => None,
    };
    // The colour test of the value the step runs on, which decides the
    // surface's bits. Under the colour reading it is read here, before the
    // fit, which reads by colour with it; otherwise where a pass decides a
    // measured surface's bits.
    let mut value_test = ValueColourTest::new(edited, images, pool);
    let fit_colour = if options.colour_reading {
        value_test.read(progress)?
    } else {
        None
    };
    let (mut grown_plane, from) = match options.start {
        MaskedPlaneStart::GrownPlaneFirst if grown_plane_skipped.is_some() => (None, track.clone()),
        MaskedPlaneStart::GrownPlaneFirst => {
            // The stage keeps the surface the track carries, as this step's
            // own turn does: the surface this step states replaces it.
            let (turned, report) = grown_plane_turning(
                track,
                edited,
                images,
                pool,
                options.resolution,
                &Tuning::DEFAULT,
                TurnSurface::Carried,
                progress,
            )?;
            let NormalEstimate::GrownPlane(sequence) = report.estimate else {
                unreachable!("grown_plane_normal reports a grown-plane estimate")
            };
            (Some(sequence), turned)
        }
        MaskedPlaneStart::Given => (None, track.clone()),
    };
    // What the run does with a view the colour test flags is decided here,
    // once, and carried to every reading that asks. Without the colour
    // reading there is no policy: no view is left out for being over the
    // limit, and the test decides the bits of every view it judges.
    let policy = options.colour_reading.then_some(FlaggedViewPolicy::STRICT);
    let mut left_out: Vec<u32> = Vec::new();
    loop {
        let mut pass = masked_pass(
            track,
            &from,
            given,
            grown_plane_skipped,
            edited,
            images,
            pool,
            options,
            surface_resolution,
            fit_colour.as_deref(),
            &mut value_test,
            policy,
            &left_out,
            progress,
        )?;
        let new: Vec<u32> = (pass.over_limit.iter().copied())
            .filter(|image| !left_out.contains(image))
            .collect();
        // A fit needs two views: where leaving the flagged views out would
        // leave fewer, none is left out.
        if !new.is_empty() && pass.fit_views >= new.len() + 2 {
            left_out.extend(new);
            continue;
        }
        if let NormalEstimate::MaskedPlane(fit) = &mut pass.report.estimate {
            fit.grown_plane = grown_plane.take();
        }
        let colour_test = pass
            .rows
            .as_ref()
            .and_then(|rows| rows.as_ref().ok())
            .and_then(|_| value_test.used());
        return Ok((pass.turned, pass.report, pass.rows, colour_test));
    }
}

/// The colour test of the value the step runs on, read on the first reading
/// of a call that asks for it and kept for the call's later ones.
struct ValueColourTest<'a, 'v> {
    edited: &'a EditedReconstruction,
    images: &'a [ProjectedImage<'v>],
    pool: &'a RegionPool,
    /// The test where the value has one to hand, and how the report names
    /// the answer; `None` until it is read.
    answer: Option<(Option<Arc<ColourTest>>, MaskedPlaneColourTest)>,
}

impl<'a, 'v> ValueColourTest<'a, 'v> {
    fn new(
        edited: &'a EditedReconstruction,
        images: &'a [ProjectedImage<'v>],
        pool: &'a RegionPool,
    ) -> Self {
        Self {
            edited,
            images,
            pool,
            answer: None,
        }
    }

    /// The test, where the value has one to hand: the base's, which is read
    /// on the first call over the base that has the photograph of every
    /// image a point observes, where the base's colour model does not store
    /// it.
    fn read(&mut self, progress: &Progress<'_>) -> Result<Option<Arc<ColourTest>>, NormalError> {
        if let Some((test, _)) = &self.answer {
            return Ok(test.clone());
        }
        let answer = match self
            .edited
            .base_colour_test(self.images, self.pool, progress)
        {
            Ok(answer) => answer,
            Err(BaseColourTestError::Cancelled) => return Err(NormalError::Cancelled),
            Err(BaseColourTestError::Photograph(e)) => return Err(NormalError::from(e)),
            Err(BaseColourTestError::ViewsMissing { got, expected }) => {
                return Err(NormalError::Evaluate(EvaluateError::ViewsMissing {
                    got,
                    expected,
                }))
            }
        };
        let used = MaskedPlaneColourTest::of_answer(&answer);
        let test = match answer {
            BaseColourTest::Read(test) => Some(test),
            BaseColourTest::NotAvailable | BaseColourTest::PhotographsMissing => None,
        };
        self.answer = Some((test.clone(), used));
        Ok(test)
    }

    /// How the report names the answer, where the test was read.
    fn used(&self) -> Option<MaskedPlaneColourTest> {
        self.answer.as_ref().map(|&(_, used)| used)
    }
}

/// One pass of the masked fit from `from`, the track the Grown Plane stage
/// left (or `track` where it did not run), without the views of the images
/// `left_out`, and of the surface it measures. `fit_colour` is the colour
/// test of the value under the colour reading, where it has one; `value_test`
/// gives it for the surface's bits; and `policy` is what the run does with a
/// view the test flags over the limit, under the colour reading.
#[allow(clippy::too_many_arguments)]
fn masked_pass(
    track: &EditableTrack,
    from: &EditableTrack,
    given: Vector3<f64>,
    grown_plane_skipped: Option<MaskedPlaneSkipReason>,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &MaskedPlaneNormalOptions,
    surface_resolution: Option<usize>,
    fit_colour: Option<&ColourTest>,
    value_test: &mut ValueColourTest<'_, '_>,
    policy: Option<FlaggedViewPolicy>,
    left_out: &[u32],
    progress: &Progress<'_>,
) -> Result<Pass, NormalError> {
    let setup = progress.detail_phase("setup");
    let patch = patch_frame_of(from);
    let start = patch.normal();

    let every = in_views_once(from);
    let attempted: Vec<(usize, u32)> = (every.iter().copied())
        .filter(|(_, image)| !left_out.contains(image))
        .collect();
    let point = patch.center;
    let in_views: Vec<ProjectedImage<'_>> = attempted
        .iter()
        .map(|&(_, image)| images[image as usize])
        .collect();
    let directions = view_directions(point, &in_views);
    let mean_view = mean_view_direction(&directions, start);
    let chosen = reference_view(&directions, mean_view).map_or_else(Vec::new, |first| {
        choose_views(&directions, first, MAX_VIEWS)
    });
    let views: Vec<ProjectedImage<'_>> = chosen
        .iter()
        .map(|&k| images[attempted[k].1 as usize])
        .collect();
    let up = views.first().map_or(Vector3::zeros(), |view| {
        view.cam_from_world.to_rotation_matrix().transpose() * -Vector3::y()
    });
    // The point is read by colour where the colour test judges every view
    // the step reads of it: one view it does not judge, and every reading
    // of the point is by ZNCC.
    let colour_fit = fit_colour.zip(policy).filter(|(test, _)| {
        attempted.len() >= 2 && attempted.iter().all(|&(_, image)| test.judges_image(image))
    });
    // Where each view's photograph sees the patch's centre: the place the
    // view is read at. The turn before this pass moved no keypoint.
    let keypoint_of = |k: usize| seed_of(&from.observations[attempted[k].0]);
    let reader = Reader {
        up,
        point,
        axes: [patch.u_axis, patch.v_axis],
        half_extent: patch.half_extent[0],
        finest_half_px: (0..attempted.len())
            .filter(|&k| directions[k].is_some())
            .filter_map(|k| half_px(&patch, &images[attempted[k].1 as usize], keypoint_of(k)))
            .fold(f64::NAN, f64::max),
        views: &views,
        keypoints: chosen.iter().map(|&k| keypoint_of(k)).collect(),
        regions: views
            .iter()
            .map(|view| Mutex::new(ViewRegions::new(view.source, pool)))
            .collect(),
        colour: colour_fit.map(|(test, policy)| ColourViews {
            test,
            policy,
            images: chosen.iter().map(|&k| attempted[k].1).collect(),
        }),
        mean_view,
        cell_positions: options.report_cell_positions,
        options,
    };
    drop(setup);
    let fitted = reader.run(start, progress)?;
    let answer = if fitted.normal.dot(&given) < 0.0 {
        -fitted.normal
    } else {
        fitted.normal
    };
    // The surface's reading: the answer's plane read once more, against
    // every `in` view with a direction, the masked fit's reference first,
    // and the patch turned to the surface's normal at the centre where its
    // slope there is significant.
    let too_few_cells = fitted.outcome == MaskedPlaneOutcome::TooFewCells;
    // The surface's stages, opened only in a value that holds surfaces.
    let surface_phase = |name| surface_resolution.map(|_| progress.detail_phase(name));
    let surface_cells = surface_phase("surface cells");
    let cells = match (&fitted.state, fitted.grid, chosen.first()) {
        // A fit that ended with too few member cells has no plane its cells
        // support, and is not read.
        (Some(state), Some(grid), Some(&reference))
            if surface_resolution.is_some() && !too_few_cells =>
        {
            let mut order = vec![reference];
            order.extend(
                (0..attempted.len()).filter(|&k| k != reference && directions[k].is_some()),
            );
            let all_views: Vec<ProjectedImage<'_>> = order
                .iter()
                .map(|&k| images[attempted[k].1 as usize])
                .collect();
            let all = Reader {
                views: &all_views,
                keypoints: order.iter().map(|&k| keypoint_of(k)).collect(),
                regions: all_views
                    .iter()
                    .map(|view| Mutex::new(ViewRegions::new(view.source, pool)))
                    .collect(),
                colour: colour_fit.map(|(test, policy)| ColourViews {
                    test,
                    policy,
                    images: order.iter().map(|&k| attempted[k].1).collect(),
                }),
                // The report's positions are the masked fit's.
                cell_positions: false,
                ..reader
            };
            let facing = if fitted.normal.dot(&mean_view) < 0.0 {
                -fitted.normal
            } else {
                fitted.normal
            };
            let mut cost = (0u32, 0u64);
            let at = surface_cells.as_deref().unwrap_or(progress);
            all.read(facing, &grid, Some(&state.classes), &mut cost, at)?
                .map(|reading| surface::SurfaceCells {
                    grid,
                    plane: reading.plane,
                    max_angle_deg: reading.max_angle_deg,
                    reference_image: attempted[reference].1,
                    slot_images: reading
                        .slots
                        .iter()
                        .map(|&j| attempted[order[j]].1)
                        .collect(),
                    analysis: reading.analysis,
                })
        }
        _ => None,
    };
    drop(surface_cells);
    let cell_surface = surface_phase("cell surface");
    let mut measuring = cells.map(|cells| {
        let surface = cells.cell_surface(progress);
        let extended = cells.extended(&surface);
        (cells, surface, extended)
    });
    progress.check_cancel()?;
    let centre = measuring
        .as_ref()
        .and_then(|(cells, surface, _)| cells.centre_plane(surface));
    // The surface's normal at the centre where its slope there is
    // significant; otherwise the answer, the slope taken out of the surface.
    let turn_to = measuring
        .as_mut()
        .and_then(|(cells, surface, extended)| {
            cells.centre_normal(extended, centre);
            cells.centre_normal(surface, centre)
        })
        .map_or(answer, |normal| {
            if normal.dot(&given) < 0.0 {
                -normal
            } else {
                normal
            }
        });
    drop(cell_surface);
    let observation_of = |image: u32| every.iter().find(|&&(_, i)| i == image).map(|&(k, _)| k);
    let cell_position_images =
        (fitted.cell_positions.is_some()).then(|| chosen.iter().map(|&k| attempted[k].1).collect());
    let report = MaskedPlaneFit {
        start: options.start,
        grown_plane: None,
        grown_plane_skipped,
        start_normal: start.into(),
        reference: chosen.first().map(|&k| attempted[k].0),
        views: chosen.iter().skip(1).map(|&k| attempted[k].0).collect(),
        side: fitted.grid.map_or(0, |g| g.side as u32),
        spacing: fitted.grid.map(|g| g.spacing),
        cells_per_side: fitted.grid.map_or(0, |g| g.per_side as u32),
        outcome: fitted.outcome,
        rounds: fitted.steps.len() as u32,
        steps_deg: fitted.steps,
        normal: answer.into(),
        masked_turn_deg: angle_deg(start, answer),
        sigma_weak_deg: crate::bench::normal::measured(fitted.sigmas[0]),
        sigma_strong_deg: crate::bench::normal::measured(fitted.sigmas[1]),
        chi2_per_dof: fitted
            .last
            .and_then(|f| crate::bench::normal::measured(f.chi2_per_dof)),
        noise_scale: crate::bench::normal::measured(fitted.noise_scale),
        fit_views: fitted.last.map_or(0, |f| f.views),
        member_cells: fitted.member_cells,
        patch: fitted.patch,
        read: fitted.read,
        renders: fitted.renders,
        samples: fitted.samples,
        warm_start: fitted.warm_start,
        state: fitted.state,
        cell_positions: fitted.cell_positions,
        cell_position_images,
        surface: None,
        colour_test: None,
        read_by_colour: colour_fit.is_some(),
        left_out: left_out
            .iter()
            .filter_map(|&image| observation_of(image))
            .collect(),
        over_colour_limit: Vec::new(),
    };
    // The surface's heights in the frame the turn to its normal gives. A
    // surface with no included centre texel there leaves the patch
    // unmeasured, turned to the masked fit's answer.
    let heights_phase = surface_phase("heights");
    let heights = match (surface_resolution, &measuring) {
        (None, _) => None,
        (Some(_), None) if too_few_cells => Some(Err(surface::NoSurface::TooFewCells)),
        (Some(_), None) => Some(Err(surface::NoSurface::CellsNotRead)),
        (Some(resolution), Some((cells, cell_surface, extended))) => {
            let (tilted, _) = tilt_patch(track, edited, turn_to)?;
            let frame = patch_frame_of(&tilted);
            // The extended cells' texels give the heights the cells measured
            // outside the included cells.
            let reach = cells.heights(extended, centre, &frame, resolution).ok();
            Some(
                cells
                    .heights(cell_surface, centre, &frame, resolution)
                    .map(|heights| (cells, cell_surface, heights, reach)),
            )
        }
    };
    drop(heights_phase);
    let turn_to = match heights {
        Some(Err(_)) => answer,
        _ => turn_to,
    };
    let turn = progress.detail_phase("turn");
    let (mut turned, mut report) = turn_and_read(
        track,
        edited,
        images,
        pool,
        turn_to,
        NormalEstimate::MaskedPlane(Box::new(report)),
        options.resolution,
        TurnSurface::Carried,
        &turn,
    )?;
    drop(turn);
    let mut over_limit = Vec::new();
    let has_term = (track.track()).is_some_and(|payload| payload.has_view_direction_term);
    // The texels decided by the views' agreement and the bits, in that frame,
    // which the turned track holds, for the reference observation its render
    // holds.
    let rows = match heights {
        None => None,
        Some(Err(e)) => Some(Err(e)),
        Some(Ok((cells, cell_surface, heights, reach))) => {
            let test = value_test.read(progress)?;
            let texels = progress.detail_phase("texels");
            let rows = cells.rows(
                cell_surface,
                heights,
                reach,
                &observed_images(&turned),
                images,
                surface::RowsColour {
                    test: test.as_deref(),
                    has_term,
                    policy,
                    membership: colour_fit.is_some(),
                    left_out,
                },
                pool,
                &texels,
            )?;
            drop(texels);
            match rows {
                Ok((rows, over)) => {
                    over_limit = over;
                    Some(Ok(rows))
                }
                // The texels give no surface, so its normal at the centre is
                // not one to turn to: the patch is turned to the masked
                // fit's answer, as wherever none is measured.
                Err(e) => {
                    if turn_to != answer {
                        let turn = progress.detail_phase("turn");
                        (turned, report) = turn_and_read(
                            track,
                            edited,
                            images,
                            pool,
                            answer,
                            report.estimate,
                            options.resolution,
                            TurnSurface::Carried,
                            &turn,
                        )?;
                    }
                    Some(Err(e))
                }
            }
        }
    };
    // A pass that measured no surface reads the colour test on the flat
    // square of the frame it turned the patch to, so that a view that shows
    // something else is left out of the next pass also where it kept this
    // one from measuring a surface, and in a value that holds no surface.
    // Under the colour reading alone: without it no view is left out.
    if let (Some(test), Some(policy), false) = (fit_colour, policy, matches!(rows, Some(Ok(_)))) {
        let phase = progress.detail_phase("colour test");
        over_limit = surface::SurfaceCells::over_limit_on_flat(
            test,
            has_term,
            policy,
            &patch_frame_of(&turned),
            &observed_images(&turned),
            images,
            left_out,
            pool,
            &phase,
        )?;
    }
    if let NormalEstimate::MaskedPlane(fit) = &mut report.estimate {
        fit.over_colour_limit = (over_limit.iter())
            .filter_map(|&image| observation_of(image))
            .collect();
    }
    Ok(Pass {
        turned,
        report,
        rows,
        over_limit,
        fit_views: (directions.iter()).filter(|d| d.is_some()).count(),
    })
}

/// The most a measured patch surface's frame and the patch may differ in
/// their normals, radians, and still be one normal: the stored frame's
/// half-vectors are `f32`, whose rounding turns the normal by well under
/// `1e-6`, while a step that turns the patch turns it by far more.
const SAME_NORMAL_RAD: f64 = 1e-5;

/// Whether `track` carries a measured patch surface stated in the patch's
/// own frame: a frame of the patch's normal (within [`SAME_NORMAL_RAD`])
/// whose centre lies within the patch's own square of the patch's centre,
/// along each of its in-plane axes. Where the surface came from does not
/// matter: a masked fit, a hand turn that was committed, or a carry through
/// another edit all leave the surface in the point's frame, and the masked
/// fit then continues from that frame. On the bench, a step that turns the
/// patch, or slides it out of its square, leaves the surface stated against
/// the frame before it until a commit carries it into the new one, so until
/// then the patch runs the Grown Plane stage. A Fit, which keeps the axes
/// and moves the centre a little, keeps it in its own frame.
fn measured_in_own_frame(track: &EditableTrack) -> bool {
    let Some(surface) = track
        .track()
        .and_then(|payload| payload.patch_surface.as_deref())
        .filter(|surface| surface.status == PatchSurfaceStatus::Measured && surface.frame.w != 0.0)
    else {
        return false;
    };
    let frame = &surface.frame;
    let axis = |a: [f32; 3]| Vector3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
    let Some(normal) = axis(frame.u).cross(&axis(frame.v)).try_normalize(0.0) else {
        return false;
    };
    let patch = patch_frame_of(track);
    let moved = patch.center - Point3::from(frame.position);
    normal.cross(&patch.normal()).norm() <= SAME_NORMAL_RAD.sin()
        && moved.dot(&patch.u_axis).abs() <= patch.half_extent[0]
        && moved.dot(&patch.v_axis).abs() <= patch.half_extent[1]
}

/// The images of `track`'s `in` observations, each once, with whether it is
/// the image of the observation the track's bitmap is the render of and the
/// keypoint of its first `in` observation.
fn observed_images(track: &EditableTrack) -> Vec<surface::ObservedImage> {
    let reference = track
        .track()
        .and_then(|payload| payload.reference)
        .and_then(|k| track.observations.get(k))
        .map(|o| o.image);
    let mut images: Vec<surface::ObservedImage> = Vec::new();
    for &k in &track.in_observations() {
        let o = &track.observations[k];
        if images.iter().any(|seen| seen.image == o.image) {
            continue;
        }
        images.push(surface::ObservedImage {
            image: o.image,
            reference: Some(o.image) == reference,
            keypoint: seed_of(o),
        });
    }
    images.sort_unstable_by_key(|seen| seen.image);
    images
}

/// Whether `state` is one this step can start from on a patch of
/// `half_extent`: laid for that half-extent, read with the settings of
/// `options` that read the cells, on a grid the step lays with them, where
/// the Grown Plane stage did not have to run first
/// ([`MaskedPlaneWarmStart::Used`]), or the reason it is not.
fn warm_start_fits(
    state: &MaskedPlaneState,
    half_extent: f64,
    options: &MaskedPlaneNormalOptions,
) -> MaskedPlaneWarmStart {
    let same = (state.half_extent - half_extent).abs() <= 1e-9 * half_extent.abs().max(1e-300);
    let cells = state.cells_per_side as usize;
    let fits = state.side >= MIN_READ_SAMPLES
        && state.side <= options.max_read_samples()
        && state.side.is_multiple_of(2)
        && state.spacing.is_finite()
        && state.spacing > 0.0
        && state.classes.len() == cells * cells
        && state.selected.len() == cells * cells
        && CellGrid::new(
            state.side as usize,
            state.spacing,
            half_extent,
            1.0,
            options,
        )
        .per_side
            == cells;
    if !same {
        MaskedPlaneWarmStart::Ignored("it was laid for another half-extent")
    } else if state.reading != options.reading() {
        MaskedPlaneWarmStart::Ignored("its cells were read with other settings")
    } else if !fits {
        MaskedPlaneWarmStart::Ignored("its grid is not one this step lays")
    } else {
        MaskedPlaneWarmStart::Used
    }
}

/// The patch's half-size in `view`'s photograph px where that view reads
/// it, on a square of its half-extent facing the view through the centre of
/// the patch slid onto `keypoint` ([`OrientedPatch::seen_at_keypoint`], the
/// patch's own centre with no keypoint): the square root of the area its
/// half-vectors span there. `None` where the camera's centre is at that
/// place or the camera model does not see it.
fn half_px(
    patch: &OrientedPatch,
    view: &ProjectedImage<'_>,
    keypoint: Option<[f64; 2]>,
) -> Option<f64> {
    const PROBE: usize = 200;
    let center = patch
        .seen_at_keypoint(view.camera, view.cam_from_world, keypoint)
        .center;
    let direction = &view_directions(center, std::slice::from_ref(view))[0]?;
    let hint = if direction.z.abs() < 0.9 {
        Vector3::z()
    } else {
        Vector3::x()
    };
    let v = (hint - direction * direction.dot(&hint)).try_normalize(1e-12)?;
    let u = v.cross(direction);
    let h = patch.half_extent[0];
    let facing = OrientedPatch::new(center, u, v, [h, h]);
    let j = patch_grid_jacobian(&facing, view.camera, view.cam_from_world, PROBE)?;
    let area = (j[0][0] * j[1][1] - j[0][1] * j[1][0]).abs();
    let step = 2.0 * h / PROBE as f64;
    let px = area.sqrt() / step * h;
    (px.is_finite() && px > 0.0).then_some(px)
}

/// The read square's samples a side where the finest view's half-size of the
/// patch is the finite `finest` photograph px: one sample per photograph pixel,
/// `2 · read_half_extents · finest`, made even and kept within
/// [`MIN_READ_SAMPLES`] to [`MaskedPlaneNormalOptions::max_read_samples`].
fn read_side(finest: f64, options: &MaskedPlaneNormalOptions) -> usize {
    let side = (2.0 * options.read_half_extents * finest).round().max(0.0) as usize;
    // Held to the bounds, which are even, before it is made even: a float past
    // `usize` is its largest value, to which nothing can be added.
    side.clamp(
        MIN_READ_SAMPLES as usize,
        options.max_read_samples() as usize,
    )
    .next_multiple_of(2)
}

/// The view the masked fit takes for its reference, of the views whose unit
/// directions from the point are `directions` (`None` for a view with none):
/// the one nearest `mean_view`, ties to the earlier view. `None` where no
/// view has a direction.
fn reference_view(directions: &[Option<Vector3<f64>>], mean_view: Vector3<f64>) -> Option<usize> {
    let angle = |k: usize| directions[k].map(|d| angle_deg(d, mean_view));
    (0..directions.len())
        .filter_map(|k| Some((k, angle(k)?)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(k, _)| k)
}

/// The masked fit's choice of its reference, made among views a caller
/// names by their unit `directions` from the patch's centre (`None` for a
/// view with none): the mean viewing direction is that of these views,
/// `fallback` where they cancel, and the view nearest it is chosen, ties to
/// the earlier view. `None` where no view has a direction.
///
/// A translation of the patch chooses by it the view that names the place
/// its cell positions are read at, where the fit's reference cannot
/// (`translate_patch`), so that choice and the fit's are one rule.
pub(in crate::bench) fn reference_among(
    directions: &[Option<Vector3<f64>>],
    fallback: Vector3<f64>,
) -> Option<usize> {
    reference_view(directions, mean_view_direction(directions, fallback))
}

/// Up to `count` of the views whose unit directions from the point are
/// `directions` (`None` for a view with none): `first`, and then each the one
/// farthest in angle from those chosen, ties to the earlier view. None where
/// `first` has no direction.
///
/// The masked fit's first is its reference ([`reference_view`]). A patch
/// cover chooses the views it hands the step by the same rule, from the
/// photograph its matches are made against.
pub(in crate::bench) fn choose_views(
    directions: &[Option<Vector3<f64>>],
    first: usize,
    count: usize,
) -> Vec<usize> {
    if directions[first].is_none() {
        return Vec::new();
    }
    let candidates: Vec<usize> = (0..directions.len())
        .filter(|&k| directions[k].is_some())
        .collect();
    let dir = |k: usize| directions[k].expect("a candidate has a direction");
    let mut chosen = vec![first];
    while chosen.len() < count.min(candidates.len()) {
        let next = candidates
            .iter()
            .filter(|k| !chosen.contains(k))
            .map(|&k| {
                let nearest = chosen
                    .iter()
                    .map(|&j| angle_deg(dir(k), dir(j)))
                    .fold(f64::INFINITY, f64::min);
                (k, nearest)
            })
            .fold(None, |best: Option<(usize, f64)>, (k, d)| match best {
                Some((_, bd)) if bd >= d => best,
                _ => Some((k, d)),
            });
        match next {
            Some((k, _)) => chosen.push(k),
            None => break,
        }
    }
    chosen
}

/// What every round of one masked fit shares.
struct Reader<'a, 'v> {
    point: Point3<f64>,
    /// The reference camera's up direction in the world, which sets the
    /// read square's axes on every plane: its rows run down it.
    up: Vector3<f64>,
    /// The patch's in-plane axes, the read square's where `up` is along the
    /// plane's normal.
    axes: [Vector3<f64>; 2],
    half_extent: f64,
    /// The largest half-size of the patch in photograph px over every `in`
    /// view, each measured on a square facing that view where the view
    /// reads the patch, at its keypoint; `NaN` with none.
    finest_half_px: f64,
    /// The chosen views, the reference first.
    views: &'a [ProjectedImage<'v>],
    /// Each view's keypoint, where its photograph sees the patch's centre,
    /// in the views' order; `None` for a view with none. A view is read at
    /// the patch slid onto it.
    keypoints: Vec<Option<[f64; 2]>>,
    regions: Vec<Mutex<ViewRegions<'a>>>,
    /// The colour test and each view's image, where the point is read by
    /// colour; `None` where it is read by ZNCC.
    colour: Option<ColourViews<'a>>,
    mean_view: Vector3<f64>,
    /// Whether each reading gives where each view's photograph shows each
    /// cell ([`Reading::cell_positions`]).
    cell_positions: bool,
    options: &'a MaskedPlaneNormalOptions,
}

/// What a reader that reads by colour reads with.
struct ColourViews<'a> {
    /// The colour test of the value the step runs on.
    test: &'a ColourTest,
    /// What the run does with a view the test flags.
    policy: FlaggedViewPolicy,
    /// The image of each of the reader's views, in their order.
    images: Vec<u32>,
}

/// One round's reading of a plane.
struct Reading {
    analysis: Analysis,
    /// The plane read, facing the views, and its in-plane axes.
    normal: Vector3<f64>,
    x_axis: Vector3<f64>,
    y_axis: Vector3<f64>,
    /// The plane read, whole.
    plane: CommonPlane,
    /// The view each of the analysis's per-view entries is, an index into
    /// the reader's views (the reference, `0`, has none).
    slots: Vec<usize>,
    /// The largest angle between the plane's normal and a rendered view's
    /// line of sight, degrees.
    max_angle_deg: f64,
    /// Where each of the reader's views' photographs shows each cell, as
    /// [`MaskedPlaneFit::cell_positions`] gives it, where the reader was
    /// asked for it.
    cell_positions: Option<Vec<Vec<[f32; 2]>>>,
}

/// The round before, as the read-back and the next round need it.
struct Previous {
    /// The cells it fitted.
    selected: Vec<bool>,
    /// Their mean match at its plane.
    matched: f64,
    /// Its plane and axes.
    normal: Vector3<f64>,
    x_axis: Vector3<f64>,
    y_axis: Vector3<f64>,
    /// The step it took.
    g: [f64; 2],
}

/// What a masked fit ends with.
struct Fitted {
    normal: Vector3<f64>,
    outcome: MaskedPlaneOutcome,
    steps: Vec<f64>,
    sigmas: [f64; 2],
    last: Option<TiltFit>,
    member_cells: usize,
    noise_scale: f64,
    patch: Option<MaskedPlaneShares>,
    read: Option<MaskedPlaneShares>,
    grid: Option<CellGrid>,
    renders: u32,
    samples: u64,
    warm_start: MaskedPlaneWarmStart,
    state: Option<MaskedPlaneState>,
    /// The last fitted round's [`Reading::cell_positions`].
    cell_positions: Option<Vec<Vec<[f32; 2]>>>,
}

/// `n` tilted by the height gradient `g` along `x` and `y`.
fn tilted(n: Vector3<f64>, x: Vector3<f64>, y: Vector3<f64>, g: [f64; 2]) -> Vector3<f64> {
    (n - x * g[0] - y * g[1]).normalize()
}

/// The mean of `values` where `selected` and finite; `NaN` with none.
fn mean_over(values: &[f64], selected: &[bool]) -> f64 {
    let (sum, n) = values
        .iter()
        .zip(selected)
        .filter(|(v, &s)| s && v.is_finite())
        .fold((0.0, 0usize), |(s, n), (v, _)| (s + v, n + 1));
    if n == 0 {
        f64::NAN
    } else {
        sum / n as f64
    }
}

/// The shares of each class over the cells `within` holds that the
/// reference sees; `None` where it sees none of them.
fn shares(analysis: &Analysis, within: &[bool]) -> Option<MaskedPlaneShares> {
    let seen: Vec<usize> = (0..within.len())
        .filter(|&k| within[k] && analysis.classes[k] != MaskedPlaneCellClass::Unseen)
        .collect();
    if seen.is_empty() {
        return None;
    }
    let n = seen.len() as f64;
    let share = |f: &dyn Fn(usize) -> bool| seen.iter().filter(|&&k| f(k)).count() as f64 / n;
    let class = |c: MaskedPlaneCellClass| share(&|k| analysis.classes[k] == c);
    Some(MaskedPlaneShares {
        member: class(MaskedPlaneCellClass::Member),
        off: class(MaskedPlaneCellClass::Off),
        no_height: class(MaskedPlaneCellClass::NoHeight),
        unknown: class(MaskedPlaneCellClass::Unknown),
        mask: share(&|k| analysis.mask[k]),
    })
}

impl Reader<'_, '_> {
    /// The read square's axes on the plane of unit `normal`: `v` the
    /// reference camera's up projected onto the plane and `u = v × normal`,
    /// so the square keeps one orientation in the plane whatever turn the
    /// start had; the patch's axes where `up` is along the normal.
    fn axes(&self, normal: Vector3<f64>) -> [Vector3<f64>; 2] {
        let v = self.up - normal * normal.dot(&self.up);
        match v.try_normalize(1e-6) {
            Some(v) => [v.cross(&normal), v],
            None => self.axes,
        }
    }

    /// The read square's grid, laid on the plane of `normal` at the start:
    /// from a warm start's grid where it was laid for this patch, else by the
    /// views' pixels on the plane. `None` where no view sees the plane.
    fn lay_grid(&self) -> (Option<CellGrid>, MaskedPlaneWarmStart) {
        let options = self.options;
        let finest = self.finest_half_px;
        let warm = match &options.warm_start {
            None => MaskedPlaneWarmStart::NotGiven,
            Some(state) => warm_start_fits(state, self.half_extent, options),
        };
        // Photograph px of the finest view per sample of a square of `side`.
        let px = |side: usize| {
            if finest.is_finite() {
                2.0 * options.read_half_extents * finest / side as f64
            } else {
                1.0
            }
        };
        let laid = match (&warm, &options.warm_start) {
            (MaskedPlaneWarmStart::Used, Some(state)) => {
                let side = state.side as usize;
                let grid = CellGrid::new(side, state.spacing, self.half_extent, px(side), options);
                (grid.per_side == state.cells_per_side as usize).then_some(grid)
            }
            _ => None,
        };
        let warm = match (&warm, laid) {
            (MaskedPlaneWarmStart::Used, None) => {
                MaskedPlaneWarmStart::Ignored("its grid is not one this step lays")
            }
            _ => warm,
        };
        let grid = laid.or_else(|| {
            finest.is_finite().then(|| {
                let side = read_side(finest, options);
                let spacing = 2.0 * options.read_half_extents * self.half_extent / side as f64;
                CellGrid::new(side, spacing, self.half_extent, px(side), options)
            })
        });
        (grid, warm)
    }

    /// Read the plane of `normal` (facing the views): render every view,
    /// read each against the reference, and class the cells. `None` where
    /// the reference does not see the plane.
    fn read(
        &self,
        normal: Vector3<f64>,
        grid: &CellGrid,
        before: Option<&[MaskedPlaneCellClass]>,
        cost: &mut (u32, u64),
        progress: &Progress<'_>,
    ) -> Result<Option<Reading>, NormalError> {
        let crops_phase = progress.detail_phase("crops");
        let (crop_grid, angles) = CropGrid::new(
            self.point,
            normal,
            self.axes(normal),
            self.half_extent,
            grid.spacing,
            (grid.side / 2 + grid.margin) as u32,
            self.views,
            &self.keypoints,
            MAX_VIEW_ANGLE_DEG,
        );
        let Some(crop_grid) = crop_grid else {
            return Ok(None);
        };
        let crops = render_crops(
            &crop_grid,
            self.views,
            &self.keypoints,
            &self.regions,
            &angles,
            self.colour.is_some(),
            &crops_phase,
        )?;
        // Each rendered view's crop in the common colour space, for a
        // reading by colour.
        let in_colour: Option<Vec<Option<ColourCrop>>> = self.colour.as_ref().map(|colour| {
            (crops.iter().zip(&colour.images))
                .enumerate()
                .map(|(j, (crop, &image))| {
                    // A cancel is answered below, before a crop is read.
                    let crop = crop.as_ref().filter(|_| !progress.is_cancelled())?;
                    colour_crop(colour.test, image, crop, j == 0)
                })
                .collect()
        });
        drop(crops_phase);
        let side = u64::from(crop_grid.side());
        let rendered = crops.iter().flatten().count() as u32;
        cost.0 += rendered;
        cost.1 += u64::from(rendered) * side * side;
        progress.check_cancel()?;
        let Some(reference) = crops.first().and_then(Option::as_ref) else {
            return Ok(None);
        };
        let cells = {
            let _phase = progress.detail_phase("reference cells");
            ReferenceCells::new(reference, grid)
        };
        let readable = |j: usize| {
            crops[j].is_some() && in_colour.as_ref().is_none_or(|list| list[j].is_some())
        };
        if !readable(0) {
            return Ok(None);
        }
        let slots: Vec<usize> = (1..crops.len()).filter(|&j| readable(j)).collect();
        let max_angle_deg = crops
            .iter()
            .flatten()
            .map(|c| c.angle_deg)
            .fold(0.0, f64::max);
        let others: Vec<&Crop> = slots.iter().filter_map(|&j| crops[j].as_ref()).collect();
        let colour_views: Vec<&ColourCrop> = in_colour.as_ref().map_or_else(Vec::new, |list| {
            slots.iter().filter_map(|&j| list[j].as_ref()).collect()
        });
        let colour = match (&self.colour, &in_colour) {
            (Some(colour), Some(list)) => list[0].as_ref().map(|reference| ColourCrops {
                test: colour.test,
                policy: colour.policy,
                reference,
                views: &colour_views,
            }),
            _ => None,
        };
        let plane = crop_grid.plane;
        let read = read_views(
            &cells,
            reference.centre,
            &others,
            &plane,
            grid,
            colour.as_ref(),
            progress,
        );
        progress.check_cancel()?;
        let analysis = {
            let _phase = progress.detail_phase("classes");
            summarise(&cells, &read, grid, before)
        };
        let cell_positions = self
            .cell_positions
            .then(|| self.cell_positions(&crop_grid, grid, &slots, &read));
        Ok(Some(Reading {
            analysis,
            normal: plane.normal,
            x_axis: plane.x_axis,
            y_axis: plane.y_axis,
            plane,
            slots,
            max_angle_deg,
            cell_positions,
        }))
    }

    /// Where each of the reader's views' photographs shows each cell of
    /// `grid`, one row per view in the views' order, as
    /// [`MaskedPlaneFit::cell_positions`] states it: the reference's cells
    /// at their centres, and a cell that `read` measured in the view at
    /// `slots`' index of it at its centre moved by the view's offset and the
    /// cell's shift, each on the view's crop of `crop_grid`
    /// ([`CropGrid::photograph_positions`]). `[NaN, NaN]` for a cell a view
    /// did not measure, and for every cell of a view that is not in `slots`.
    fn cell_positions(
        &self,
        crop_grid: &CropGrid,
        grid: &CellGrid,
        slots: &[usize],
        read: &[ViewCells],
    ) -> Vec<Vec<[f32; 2]>> {
        let cells = grid.cells();
        let mut rows = vec![vec![[f32::NAN; 2]; cells]; self.views.len()];
        let place = |j: usize, at: &dyn Fn(usize) -> Option<[f64; 2]>| {
            crop_grid.photograph_positions(&self.views[j], self.keypoints[j], (0..cells).map(at))
        };
        if let Some(row) = rows.first_mut() {
            *row = place(0, &|k| Some(grid.centre(k)));
        }
        for (&j, view) in slots.iter().zip(read) {
            rows[j] = place(j, &|k| {
                let [x, y] = grid.centre(k);
                let (o, s) = (view.offset, view.shift[k]);
                view.ok[k].then_some([x + o[0] + s[0], y + o[1] + s[1]])
            });
        }
        rows
    }

    /// The masked fit's rounds from `start`.
    fn run(&self, start: Vector3<f64>, progress: &Progress<'_>) -> Result<Fitted, NormalError> {
        let facing = |n: Vector3<f64>| if n.dot(&self.mean_view) < 0.0 { -n } else { n };
        let normal = facing(start);
        let (grid, warm_start) = self.lay_grid();
        let Some(grid) = grid else {
            let mut fitted = Fitted::at(normal, None, warm_start);
            fitted.outcome = MaskedPlaneOutcome::NoReference;
            return Ok(fitted);
        };
        let mut cost = (0u32, 0u64);
        let phase = progress.phase("rounds");
        let mut fitted = rounds(
            normal,
            &grid,
            warm_start,
            self.options,
            &phase,
            |n, before, round| {
                phase.check_cancel()?;
                let reading = self.read(n, &grid, before, &mut cost, &phase)?;
                let total = u64::from(MAX_ROUNDS) + 1;
                phase.count(u64::from(round) + 1, Some(total), "round");
                Ok(reading)
            },
        )?;
        drop(phase);
        fitted.renders = cost.0;
        fitted.samples = cost.1;
        Ok(fitted)
    }
}

impl Fitted {
    /// A fit that has not run: at `normal`, with no round.
    fn at(normal: Vector3<f64>, grid: Option<CellGrid>, warm_start: MaskedPlaneWarmStart) -> Self {
        Fitted {
            normal,
            outcome: MaskedPlaneOutcome::MaxRounds,
            steps: Vec::new(),
            sigmas: [f64::NAN; 2],
            last: None,
            member_cells: 0,
            noise_scale: f64::NAN,
            patch: None,
            read: None,
            grid,
            renders: 0,
            samples: 0,
            warm_start,
            state: None,
            cell_positions: None,
        }
    }
}

/// The masked fit's rounds on `grid` from `normal` (facing the views), each
/// reading its plane through `read(normal, classes before, round)`, which
/// gives `None` where the reference does not see the plane. `warm_start`
/// says whether [`MaskedPlaneNormalOptions::warm_start`] is used. Each tilt
/// fit is a `tilt fit` detail phase of `progress`.
fn rounds<F>(
    mut normal: Vector3<f64>,
    grid: &CellGrid,
    warm_start: MaskedPlaneWarmStart,
    options: &MaskedPlaneNormalOptions,
    progress: &Progress<'_>,
    mut read: F,
) -> Result<Fitted, NormalError>
where
    F: FnMut(
        Vector3<f64>,
        Option<&[MaskedPlaneCellClass]>,
        u32,
    ) -> Result<Option<Reading>, NormalError>,
{
    let warm = match (&warm_start, &options.warm_start) {
        (MaskedPlaneWarmStart::Used, Some(state)) => Some(state),
        _ => None,
    };
    let mut fitted = Fitted::at(normal, Some(*grid), warm_start.clone());
    {
        // The classes the hysteresis continues from, and the analysis the
        // report's shares and state are read from: the last round fitted.
        let mut before: Option<Vec<MaskedPlaneCellClass>> = warm.map(|s| s.classes.clone());
        let mut last_analysis: Option<Analysis> = None;
        // The same round's cell positions, where the reader gives them.
        let mut last_positions: Option<Vec<Vec<[f32; 2]>>> = None;
        let mut previous: Option<Previous> = None;
        let mut last_turn: Option<Vector3<f64>> = None;
        let mut halvings = 0u32;
        for round in 0..=MAX_ROUNDS {
            let Some(mut reading) = read(normal, before.as_deref(), round)? else {
                fitted.outcome = MaskedPlaneOutcome::NoReference;
                break;
            };
            let analysis = reading.analysis;
            if let Some(prev) = &previous {
                let now = mean_over(&analysis.match_at_plane, &prev.selected);
                // A reading that is not a number does not hold.
                let holds = now >= prev.matched - READ_BACK_DROP;
                if !holds {
                    if halvings < MAX_STEP_HALVINGS && round < MAX_ROUNDS {
                        halvings += 1;
                        let shrink = 0.5f64.powi(halvings as i32);
                        let g = [prev.g[0] * shrink, prev.g[1] * shrink];
                        normal = tilted(prev.normal, prev.x_axis, prev.y_axis, g);
                        continue;
                    }
                    normal = prev.normal;
                    fitted.outcome = MaskedPlaneOutcome::ConvergedReadBack;
                    break;
                }
                halvings = 0;
            }
            if round == MAX_ROUNDS {
                fitted.outcome = MaskedPlaneOutcome::MaxRounds;
                break;
            }
            let selected: Vec<bool> = match warm.filter(|_| round == 0) {
                Some(state) => state
                    .selected
                    .iter()
                    .zip(&analysis.classes)
                    .map(|(&s, &c)| s && c != MaskedPlaneCellClass::Unseen)
                    .collect(),
                None => analysis
                    .mask
                    .iter()
                    .zip(&analysis.classes)
                    .map(|(&m, &c)| m && c == MaskedPlaneCellClass::Member)
                    .collect(),
            };
            let count = selected.iter().filter(|&&s| s).count();
            let fit = {
                let phase = progress.detail_phase("tilt fit");
                fit_tilt(&analysis, &selected, grid, &phase)
            };
            progress.check_cancel()?;
            let Some(fit) = fit.filter(|_| count >= 4) else {
                fitted.outcome = MaskedPlaneOutcome::TooFewCells;
                break;
            };
            fitted.last = Some(fit);
            fitted.member_cells = count;
            let length = fit.g[0].hypot(fit.g[1]);
            let mut g = fit.g.map(|v| v * DAMPING);
            let mut step = g[0].hypot(g[1]).atan().to_degrees();
            if step > MAX_STEP_DEG {
                let to = MAX_STEP_DEG.to_radians().tan() / g[0].hypot(g[1]);
                g = g.map(|v| v * to);
                step = MAX_STEP_DEG;
            }
            let next = tilted(reading.normal, reading.x_axis, reading.y_axis, g);
            let sigma_along = if length > 0.0 {
                sigma_along_deg(&fit.covariance, [fit.g[0] / length, fit.g[1] / length])
            } else {
                f64::INFINITY
            };
            fitted.steps.push(step);
            previous = Some(Previous {
                matched: mean_over(&analysis.match_at_plane, &selected),
                selected,
                normal: reading.normal,
                x_axis: reading.x_axis,
                y_axis: reading.y_axis,
                g,
            });
            before = Some(analysis.classes.clone());
            last_analysis = Some(analysis);
            last_positions = reading.cell_positions.take();
            let turn = next - reading.normal;
            if last_turn.is_some_and(|t| turn.dot(&t) < 0.0) && step < REVERSAL_SIGMAS * sigma_along
            {
                normal = (reading.normal + next).normalize();
                fitted.outcome = MaskedPlaneOutcome::ConvergedReversal;
                break;
            }
            last_turn = Some(turn);
            normal = next;
            if length.atan().to_degrees() < CONVERGED_DEG {
                normal = tilted(reading.normal, reading.x_axis, reading.y_axis, fit.g);
                fitted.outcome = MaskedPlaneOutcome::Converged;
                break;
            }
        }
        fitted.normal = normal;
        if let Some(fit) = &fitted.last {
            fitted.sigmas = sigmas_deg(&fit.covariance);
        }
        if let Some(analysis) = &last_analysis {
            fitted.noise_scale = analysis.scale;
            fitted.patch = shares(analysis, &analysis.in_patch);
            fitted.read = shares(analysis, &vec![true; analysis.classes.len()]);
            fitted.state = Some(MaskedPlaneState {
                reading: options.reading(),
                half_extent: grid.half_extent,
                spacing: grid.spacing,
                side: grid.side as u32,
                cells_per_side: grid.per_side as u32,
                classes: analysis.classes.clone(),
                heights: analysis.height.clone(),
                selected: previous
                    .as_ref()
                    .map_or_else(|| vec![false; grid.cells()], |p| p.selected.clone()),
            });
            fitted.cell_positions = last_positions;
        }
    }
    Ok(fitted)
}
