// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The masked-plane normal's report: how the masked fit ended, what the Grown
//! Plane stage before it did, the mask's readings, and the per-cell state a
//! later call can start from.

use super::super::grown_plane::GrownPlaneSequence;
use crate::reconstruction::edited::BaseColourTest;

/// Where [`masked_plane_normal`](super::masked_plane_normal)'s masked fit
/// starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, sfmtool_params::Params)]
pub enum MaskedPlaneStart {
    /// Grown Plane Normal runs first, at the `grown_plane` settings, and the
    /// masked fit starts from the normal it leaves the patch at. The masked
    /// fit refines from its start, usually within about 10° of it, and Grown
    /// Plane Normal brings a far start within that. The Grown Plane stage is
    /// skipped where the patch carries a measured patch surface in its own
    /// frame, or a state left by an earlier fit is given.
    // The skip is reported by `MaskedPlaneFit::grown_plane_skipped`.
    #[default]
    #[param(rename = "grown_plane")]
    GrownPlaneFirst,
    /// The masked fit runs alone, from the normal the patch is given.
    Given,
}

/// Why the Grown Plane stage was skipped under
/// [`MaskedPlaneStart::GrownPlaneFirst`]: the masked fit continues from the
/// patch's own frame, and the stage, which brings a far start within the
/// masked fit's reach, would only move it away.
#[derive(Debug, Clone, Copy, PartialEq, Eq, sfmtool_params::Values)]
pub enum MaskedPlaneSkipReason {
    /// A per-cell state the step could use was given
    /// ([`MaskedPlaneWarmStart::Used`]).
    PerCellState,
    /// The patch carries a measured patch surface stated in its own frame
    /// (the patch's normal, its centre within the patch's own square),
    /// whatever produced it: the masked fit continues from that frame.
    MeasuredSurface,
}

/// What one cell of the read square says about the patch's plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskedPlaneCellClass {
    /// One height fits the views, and it is on the plane: within the height
    /// bar's σ of it, or less than the parallax bar in the widest view.
    Member,
    /// One height fits the views, and it is off the plane: another surface,
    /// or the plane curving away.
    Off,
    /// No one height fits the views: the cell's χ² per degree of freedom is
    /// over the bar.
    NoHeight,
    /// Too little texture or baseline to measure a height: neither evidence
    /// for the plane nor against it.
    Unknown,
    /// The reference's render leaves the photograph over the cell.
    Unseen,
}

impl MaskedPlaneCellClass {
    /// The word the bindings and the viewer use for it.
    pub fn name(self) -> &'static str {
        match self {
            MaskedPlaneCellClass::Member => "member",
            MaskedPlaneCellClass::Off => "off",
            MaskedPlaneCellClass::NoHeight => "no_height",
            MaskedPlaneCellClass::Unknown => "unknown",
            MaskedPlaneCellClass::Unseen => "unseen",
        }
    }

    /// The class [`Self::name`] names.
    pub fn from_name(name: &str) -> Option<Self> {
        [
            MaskedPlaneCellClass::Member,
            MaskedPlaneCellClass::Off,
            MaskedPlaneCellClass::NoHeight,
            MaskedPlaneCellClass::Unknown,
            MaskedPlaneCellClass::Unseen,
        ]
        .into_iter()
        .find(|c| c.name() == name)
    }
}

/// How the masked fit ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, sfmtool_params::Values)]
pub enum MaskedPlaneOutcome {
    /// A round's fitted tilt was under 0.15°; that full tilt was taken.
    Converged,
    /// A step turned back against the one before by less than two of its σ:
    /// the answer is the middle of that swing.
    ConvergedReversal,
    /// Every shorter step the read-back allowed was refused: no step within
    /// reach raises the fitted cells' ZNCC at the plane, and the plane before
    /// the step is kept.
    ConvergedReadBack,
    /// 25 rounds ran without settling; the answer is where the last round
    /// left it.
    MaxRounds,
    /// Fewer than four member cells in the mask to fit a tilt to: the start
    /// of the round is kept.
    TooFewCells,
    /// The reference view sees the round's plane at more than the view angle
    /// bar, or no reference was found: the start of the round is kept.
    NoReference,
}

impl MaskedPlaneOutcome {
    /// The word the bindings and the viewer use for it.
    pub fn name(self) -> &'static str {
        match self {
            MaskedPlaneOutcome::Converged => "converged",
            MaskedPlaneOutcome::ConvergedReversal => "converged_reversal",
            MaskedPlaneOutcome::ConvergedReadBack => "converged_read_back",
            MaskedPlaneOutcome::MaxRounds => "max_rounds",
            MaskedPlaneOutcome::TooFewCells => "too_few_cells",
            MaskedPlaneOutcome::NoReference => "no_reference",
        }
    }

    /// Whether the fit settled: one of the three converged endings.
    pub fn converged(self) -> bool {
        matches!(
            self,
            MaskedPlaneOutcome::Converged
                | MaskedPlaneOutcome::ConvergedReversal
                | MaskedPlaneOutcome::ConvergedReadBack
        )
    }

    /// A sentence saying why the fit ended where it did.
    fn reason(self) -> &'static str {
        match self {
            MaskedPlaneOutcome::Converged => "converged",
            MaskedPlaneOutcome::ConvergedReversal => "converged at a reversal",
            MaskedPlaneOutcome::ConvergedReadBack => {
                "converged: no shorter step raised the read-back"
            }
            MaskedPlaneOutcome::MaxRounds => "did not settle in the round limit",
            MaskedPlaneOutcome::TooFewCells => "found too few member cells to fit a tilt",
            MaskedPlaneOutcome::NoReference => "stopped as the reference does not see the plane",
        }
    }
}

/// The settings a masked fit's cells were read and classed with, from
/// [`MaskedPlaneNormalOptions::reading`](super::MaskedPlaneNormalOptions::reading);
/// each field is the option of its name.
#[derive(Debug, Clone, Copy, PartialEq, sfmtool_params::Params)]
pub struct MaskedPlaneReading {
    pub read_half_extents: f64,
    pub cell_side: u32,
    pub colour_reading: bool,
    pub resolution: u32,
}

/// The reading of the default options.
impl Default for MaskedPlaneReading {
    fn default() -> Self {
        super::MaskedPlaneNormalOptions::default().reading()
    }
}

/// The per-cell state a masked fit leaves, for a later call on the same
/// patch to start from ([`MaskedPlaneNormalOptions`](super::MaskedPlaneNormalOptions)
/// is not enough: the classes carry the hysteresis, and the mask is what the
/// first round fits). Held in memory only.
#[derive(Debug, Clone, PartialEq)]
pub struct MaskedPlaneState {
    /// The settings the cells were read and classed with. A state read with
    /// others than the call's is not used.
    pub reading: MaskedPlaneReading,
    /// The patch's half-extent the grid was laid for, scene units. A state
    /// laid for another half-extent is not used.
    pub half_extent: f64,
    /// Scene units per sample of the read square.
    pub spacing: f64,
    /// Samples along one side of the read square.
    pub side: u32,
    /// Cells along one side.
    pub cells_per_side: u32,
    /// Each cell's class, row-major from the read square's first row.
    pub classes: Vec<MaskedPlaneCellClass>,
    /// Each cell's height above the plane it was read at, patch
    /// half-extents, row-major; `NaN` where no view measured it. Reported,
    /// not read back: a later call reads its own heights.
    pub heights: Vec<f64>,
    /// The cells the last round fitted, row-major.
    pub selected: Vec<bool>,
}

impl MaskedPlaneState {
    /// The distance from one cell's centre to the next along a side of the
    /// read square, in patch half-extents: half a cell. `None` where
    /// [`Self::half_extent`] or [`Self::spacing`] is not a positive finite
    /// number.
    pub fn cell_step_half_extents(&self) -> Option<f64> {
        let per_sample = self.spacing / self.half_extent;
        (per_sample.is_finite() && per_sample > 0.0)
            .then(|| super::cells::cell_stride(self.reading.cell_side) as f64 * per_sample)
    }

    /// The centre of cell `k`, row-major as [`Self::classes`] is, on the
    /// read square, in patch half-extents from the square's centre along its
    /// two axes: the patch's own square is `-1 ..= 1` along each. `None` for
    /// a `k` past the last cell, and where [`Self::cell_step_half_extents`]
    /// is.
    pub fn cell_centre_half_extents(&self, k: usize) -> Option<[f64; 2]> {
        let per_side = self.cells_per_side as usize;
        if k >= per_side.checked_mul(per_side)? {
            return None;
        }
        self.cell_step_half_extents()?;
        let per_sample = self.spacing / self.half_extent;
        let centre = super::cells::cell_centre_samples(
            self.side as usize,
            self.reading.cell_side as usize,
            per_side,
            k,
        );
        Some(centre.map(|c| c * per_sample))
    }
}

/// What became of a state given to start from.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Values)]
pub enum MaskedPlaneWarmStart {
    /// None was given.
    NotGiven,
    /// The given state's grid was used, its classes continued the hysteresis
    /// and its selected cells were the first round's.
    Used,
    /// The given state was not used, for the reason given.
    Ignored(&'static str),
}

/// How much of a square the cells of each class cover: shares of the
/// square's cells the reference sees. A report holds none where the
/// reference sees no cell of the square.
#[derive(Debug, Clone, Copy, PartialEq, sfmtool_params::Values)]
pub struct MaskedPlaneShares {
    pub member: f64,
    pub off: f64,
    pub no_height: f64,
    pub unknown: f64,
    /// The share in the mask.
    pub mask: f64,
}

/// What the masked-plane normal measured of the patch surface of the patch it
/// turned, in a value that holds patch surfaces. A measured surface is the
/// patch's measured patch surface; every other patch it turned is
/// unmeasured, with the default rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, sfmtool_params::Values)]
pub enum MaskedPlaneSurface {
    /// The patch holds a measured patch surface.
    Measured {
        /// Its included texels.
        included_texels: u32,
    },
    /// The masked fit fitted no round, or its reference does not see the
    /// plane it ends on, so there are no cells to measure a surface from.
    NoCellReading,
    /// The surface has included texels and no included centre texel, which
    /// the format refuses.
    NoCentreTexel,
    /// The surface has no included texel.
    NoIncludedTexel,
    /// The largest piece of the texels the views agree on, once its thin
    /// links are cut, lies to one side of the patch centre: it neither holds a
    /// centre texel nor surrounds the centre, so it says nothing of the surface
    /// at the point.
    CentreNotSurrounded,
    /// The masked fit ended with too few member cells
    /// ([`MaskedPlaneOutcome::TooFewCells`]), so its plane was not fitted to
    /// the cells a surface would be read from; the patch is turned to the
    /// masked-plane normal's answer.
    TooFewCells,
}

impl MaskedPlaneSurface {
    /// The word for it: `measured`, `no_cell_reading`, `no_centre_texel`,
    /// `no_included_texel`, `centre_not_surrounded` or `too_few_cells`.
    pub fn name(&self) -> &'static str {
        match self {
            MaskedPlaneSurface::Measured { .. } => "measured",
            MaskedPlaneSurface::NoCellReading => "no_cell_reading",
            MaskedPlaneSurface::NoCentreTexel => "no_centre_texel",
            MaskedPlaneSurface::NoIncludedTexel => "no_included_texel",
            MaskedPlaneSurface::CentreNotSurrounded => "centre_not_surrounded",
            MaskedPlaneSurface::TooFewCells => "too_few_cells",
        }
    }

    /// Why no surface was measured, as the report's sentence says it; `None`
    /// for a measured one.
    fn reason(&self) -> Option<&'static str> {
        match self {
            MaskedPlaneSurface::Measured { .. } => None,
            MaskedPlaneSurface::NoCellReading => Some("no cells were read"),
            MaskedPlaneSurface::NoCentreTexel => Some("no centre texel is included"),
            MaskedPlaneSurface::NoIncludedTexel => Some("no texel is included"),
            MaskedPlaneSurface::CentreNotSurrounded => {
                Some("the surface's largest piece lies to one side of the centre")
            }
            MaskedPlaneSurface::TooFewCells => Some("the masked fit found too few member cells"),
        }
    }
}

/// What [`masked_plane_normal`](super::masked_plane_normal) did, carried by
/// [`NormalEstimate::MaskedPlane`](super::super::NormalEstimate::MaskedPlane).
#[derive(Debug, Clone, PartialEq, sfmtool_params::Values)]
pub struct MaskedPlaneFit {
    /// Where the masked fit started.
    pub start: MaskedPlaneStart,
    /// The Grown Plane stage's report under
    /// [`MaskedPlaneStart::GrownPlaneFirst`]; `None` under
    /// [`MaskedPlaneStart::Given`] and where the stage was skipped.
    pub grown_plane: Option<Box<GrownPlaneSequence>>,
    /// Why the Grown Plane stage was skipped under
    /// [`MaskedPlaneStart::GrownPlaneFirst`], the masked fit then starting
    /// from the given normal; `None` where it ran, and under
    /// [`MaskedPlaneStart::Given`].
    pub grown_plane_skipped: Option<MaskedPlaneSkipReason>,
    /// The normal the masked fit started from: the one Grown Plane left the
    /// patch at, or the given one.
    pub start_normal: [f64; 3],
    /// The reference observation the cells are cut from; `None` when no
    /// view saw the plane.
    pub reference: Option<usize>,
    /// The other observations read against it.
    pub views: Vec<usize>,
    /// Samples along one side of the read square, and scene units per
    /// sample; `0` and `None` where no view saw the plane.
    pub side: u32,
    pub spacing: Option<f64>,
    /// Cells along one side.
    pub cells_per_side: u32,
    pub outcome: MaskedPlaneOutcome,
    /// Rounds that fitted a tilt.
    pub rounds: u32,
    /// The angle each fitting round stepped, degrees.
    pub steps_deg: Vec<f64>,
    /// The masked fit's answer, the outward normal the patch is turned to.
    pub normal: [f64; 3],
    /// The angle from the masked fit's start to its answer, degrees.
    pub masked_turn_deg: f64,
    /// `σ` of the last fitted tilt along its weakest and strongest
    /// directions, degrees: the tilt's covariance from the fit inflated by
    /// its χ² per degree of freedom where that is over 1; infinite where the
    /// covariance is not finite. `None` with no fit.
    pub sigma_weak_deg: Option<f64>,
    pub sigma_strong_deg: Option<f64>,
    /// The last fit's χ² per degree of freedom; `None` with no fit.
    pub chi2_per_dof: Option<f64>,
    /// The factor the last fitted round inflated its cells' height σ by: the
    /// square root of the patch's central cells' median χ² per degree of
    /// freedom, at least 1. `None` with no fit.
    pub noise_scale: Option<f64>,
    /// How many views the last fit read.
    pub fit_views: usize,
    /// The member cells of the mask the last fit read.
    pub member_cells: usize,
    /// The classes' shares over the patch's own square: a mask share well
    /// under 1 says the patch holds more than one plane ("too large"), and a
    /// large `off` share says it holds several surfaces or curves. `None`
    /// where the reference sees no cell of the patch's square, as with no
    /// fit.
    pub patch: Option<MaskedPlaneShares>,
    /// The same over the whole read square.
    pub read: Option<MaskedPlaneShares>,
    /// How many views were rendered, and how many samples, over the call.
    pub renders: u32,
    pub samples: u64,
    /// What became of a state given to start from.
    pub warm_start: MaskedPlaneWarmStart,
    /// The state this call leaves, for the next to start from; `None` where
    /// no round read the plane. Not a value: a per-cell array that only a
    /// next call of the step reads back, as its warm start.
    #[value(skip)]
    pub state: Option<MaskedPlaneState>,
    /// Where each view of the fit shows each cell of the read square in its
    /// photograph, under
    /// [`MaskedPlaneNormalOptions::report_cell_positions`](super::MaskedPlaneNormalOptions::report_cell_positions);
    /// `None` without that setting, and where [`Self::state`] is `None`.
    ///
    /// One row per view, [`Self::reference`]'s first and then
    /// [`Self::views`]' in their order, each holding one `[x, y]` per cell,
    /// row-major as [`MaskedPlaneState::classes`] is, in photograph pixels
    /// as the track's keypoints are. They are read in the round the state's
    /// classes and heights are read in, the last that fitted a tilt, on that
    /// round's plane.
    ///
    /// The reference's position of a cell is where the cell's centre on the
    /// read square, slid onto the reference's keypoint, projects through the
    /// reference's camera; it is given whether or not that is on the
    /// photograph. Another view's position of a cell is where its
    /// photograph holds what the reference's holds there: the cell's centre
    /// moved by the view's offset and the cell's shift in that view, on the
    /// read square slid onto the view's keypoint (the square as it stands
    /// for a view with no keypoint), projected through the view's camera,
    /// which is the pixel the view's render read there. So a cell's
    /// positions in the views that matched it are one place of the surface
    /// as each photograph shows it, whatever height the cell has and
    /// wherever the poses project that place.
    ///
    /// `[NaN, NaN]` marks a cell with no match in a view: its shift was not
    /// measured there in that round, or the view was not rendered in it, or
    /// the place does not project into the camera's model. `f32`, which
    /// keeps a coordinate of a photograph up to 16,384 px wide to 0.001 px,
    /// where a shift is measured to some hundredths of a sample.
    ///
    /// Not a value: a per-cell array, as [`Self::state`] is.
    #[value(skip)]
    pub cell_positions: Option<Vec<Vec<[f32; 2]>>>,
    /// The image each row of [`Self::cell_positions`] is of: the image of
    /// [`Self::reference`] and then those of [`Self::views`], as the track
    /// held them when the step read it. `None` where the positions are.
    ///
    /// A reader of the positions matches a row to an observation by this
    /// and not by the observation's index, which stops naming the same
    /// photograph once the track's observations are removed or reordered.
    ///
    /// Not a value: it belongs to the positions.
    #[value(skip)]
    pub cell_position_images: Option<Vec<u32>>,
    /// What the step measured of the patch surface, in a value that holds
    /// patch surfaces; `None` in one that holds none, where it measures no
    /// surface.
    pub surface: Option<MaskedPlaneSurface>,
    /// Whether the colour test decided the visibility bits of the surface
    /// the step measured; `None` where it measured none.
    pub colour_test: Option<MaskedPlaneColourTest>,
    /// Whether the masked fit read the views by colour: every view it reads
    /// of the point is of an image the value's colour test judges. `false`
    /// where it read them by ZNCC.
    pub read_by_colour: bool,
    /// The observations whose views were left out of the masked fit, the
    /// surface's membership and the other views' consensus: the colour test
    /// flagged each over the limit of clearing inconsistent colour on the
    /// surface an earlier pass of the step measured.
    pub left_out: Vec<usize>,
    /// The observations whose views the colour test flags over that limit
    /// on the surface the step measured. Their visibility bits are the
    /// geometry's: the step clears none of them by colour.
    pub over_colour_limit: Vec<usize>,
}

/// Whether the masked-plane normal decided a measured surface's visibility
/// bits by the colour test of the value it ran on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, sfmtool_params::Values)]
pub enum MaskedPlaneColourTest {
    /// The value's colour test was applied: a view it judges has its bits
    /// decided by colour, and every other view by its cell shift.
    Applied,
    /// No colour test can be read from the value (its colour model
    /// calibrates no image, or it has no inline keypoints), so every view's
    /// bits were decided by its cell shift.
    NotAvailable,
    /// The value has a colour model to test by, but its colour test was not
    /// read yet and the views given lack the photograph of an image some
    /// point of the value observes, so it could not be read and every view's
    /// bits were decided by its cell shift.
    PhotographsMissing,
}

impl MaskedPlaneColourTest {
    /// What a run's sentence adds at its end about its colour test: nothing
    /// where the test was applied or the value has none, and why every
    /// visibility bit was decided by cell shift where it could not be read.
    pub fn sentence_clause(self) -> &'static str {
        match self {
            Self::PhotographsMissing => {
                ", visibility bits decided by cell shift, as the colour test was not read and \
                 needs the photograph of every image a point observes"
            }
            Self::Applied | Self::NotAvailable => "",
        }
    }

    /// What a step that was given `answer` for its value's colour test did.
    pub(crate) fn of_answer(answer: &BaseColourTest) -> Self {
        match answer {
            BaseColourTest::Read(_) => Self::Applied,
            BaseColourTest::NotAvailable => Self::NotAvailable,
            BaseColourTest::PhotographsMissing => Self::PhotographsMissing,
        }
    }

    /// The state's name, in snake case.
    pub fn name(self) -> &'static str {
        match self {
            Self::Applied => "applied",
            Self::NotAvailable => "not_available",
            Self::PhotographsMissing => "photographs_missing",
        }
    }
}

impl std::fmt::Display for MaskedPlaneFit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.grown_plane_skipped {
            None => {}
            Some(MaskedPlaneSkipReason::PerCellState) => {
                write!(f, "Grown Plane skipped for the per-cell state given, then ")?
            }
            Some(MaskedPlaneSkipReason::MeasuredSurface) => write!(
                f,
                "Grown Plane skipped for the measured patch surface, then "
            )?,
        }
        if let Some(grown) = &self.grown_plane {
            write!(
                f,
                "Grown Plane {}",
                if grown.turned() {
                    "turned"
                } else {
                    "kept the start"
                }
            )?;
            if let Some(turn) = grown.turn_deg.filter(|_| grown.turned()) {
                write!(f, " {turn:.1}\u{b0}")?;
            }
            write!(f, ", then ")?;
        }
        write!(
            f,
            "masked fit {}{} after {} rounds",
            if self.read_by_colour {
                "by colour "
            } else {
                ""
            },
            self.outcome.reason(),
            self.rounds
        )?;
        if !self.left_out.is_empty() {
            let n = self.left_out.len();
            write!(
                f,
                " without {n} view{} the colour test flagged over its limit",
                if n == 1 { "" } else { "s" }
            )?;
        }
        match &self.warm_start {
            MaskedPlaneWarmStart::NotGiven => {}
            MaskedPlaneWarmStart::Used => write!(f, " from the per-cell state given")?,
            MaskedPlaneWarmStart::Ignored(why) => {
                write!(f, ", the per-cell state given not used as {why}")?
            }
        }
        if let (Some(weak), Some(strong)) = (self.sigma_weak_deg, self.sigma_strong_deg) {
            if weak.is_finite() {
                write!(
                    f,
                    "; \u{3c3} {weak:.2}\u{b0} weakest, {strong:.2}\u{b0} strongest"
                )?;
            }
        }
        write!(f, "; {} member cells", self.member_cells)?;
        if let Some(patch) = &self.patch {
            write!(
                f,
                ", mask {:.0}% of the patch, {:.0}% of it off the plane",
                100.0 * patch.mask,
                100.0 * patch.off
            )?;
        }
        write!(f, ", masked turn {:.1}\u{b0}", self.masked_turn_deg)?;
        match self.surface {
            None => Ok(()),
            Some(MaskedPlaneSurface::Measured { included_texels }) => {
                write!(
                    f,
                    "; with a measured patch surface of {included_texels} texels"
                )?;
                if self.colour_test == Some(MaskedPlaneColourTest::PhotographsMissing) {
                    write!(
                        f,
                        ", its visibility bits decided by cell shift, as the colour test was \
                         not read and needs the photograph of every image a point observes"
                    )?;
                }
                Ok(())
            }
            Some(other) => write!(
                f,
                "; with no measured patch surface, as {}",
                other.reason().unwrap_or_default()
            ),
        }
    }
}
