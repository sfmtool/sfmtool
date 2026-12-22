// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The four steps that estimate which way a track's patch faces and tilt it
//! there: [`finite_difference_normal`], from where smaller pieces of the patch fit,
//! [`grid_plane_normal`], from the plane through the patch's nine cells,
//! each registered in every view, [`grown_plane_normal`], from one plane
//! fitted directly to the photographs, view by view, and
//! [`pairwise_flow_normal`], from the dense optical flow between pairs of the
//! views rendered on a common plane, and [`masked_plane_normal`], from the
//! cells of a wider square that lie on one plane, after Grown Plane.
//!
//! `specs/core/bench/editable-track.md` § "Estimating the normal" is the
//! design. A [`fit`] moves the patch's centre and leaves its
//! normal as it was; these do the opposite. Each estimates a normal, turns
//! the patch to it with [`tilt_patch`] -- so the turn
//! stops where that step's cap stops it, and no keypoint moves -- and ends as
//! a fit does, by reading the result back and rendering the patch bitmap over
//! the turned square. The centre does not move.

use nalgebra::{Point3, SymmetricEigen, Vector3};
use sfmtool_params::Params;

use crate::camera::sampler::RegionPool;
use crate::camera::PhotographReadError;
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::edited::EditedReconstruction;

use super::evaluate::{
    check_observation_views, check_views, evaluate_rendering_bitmap, EvaluateError, EvaluateReport,
};
use super::fit::{fit, FitError, FitOptions};
use super::patch_surface::{stored_frame, TrackPatchSurface};
use super::steps::{resize_patch, tilt_patch, translate_patch, TiltReport, TrackEditError};
use super::track::{EditableTrack, Stage, StageKind};
use sfmtool_sfmr_format::PatchSurfaceStatus;
use working_memory::{fit_bytes, grid_bytes};

use crate::features::optical_flow::OpticalFlowError;

mod grid_plane;
mod grown_plane;
mod masked_plane;
mod pairwise_flow;
pub(in crate::bench) mod working_memory;

pub use working_memory::{WorkingCause, WorkingMemory, WorkingSizes, MAX_POINT_WORKING_BYTES};

pub use grid_plane::{
    grid_plane_normal, GridPlaneAcceptance, GridPlaneCell, GridPlaneCells, GridPlaneDetail,
    GridPlaneFitModel, GridPlaneIteration, GridPlaneLayout, GridPlaneNormalOptions,
    GridPlaneOutcome, GridPlanePatchFrame, GridPlanePlane, GridPlaneRay, GridPlaneRender,
    GridPlaneTile, GridPlaneView, GridPlaneViewCell, GridPlaneViewFit, BENCH_MIN_CELL_ZNCC,
};
pub use grown_plane::{
    grown_plane_normal, GrownPlaneAttempt, GrownPlaneGridRound, GrownPlaneNormalOptions,
    GrownPlaneOutcome, GrownPlanePair, GrownPlanePartner, GrownPlanePick, GrownPlanePrecision,
    GrownPlaneRefusal, GrownPlaneSequence, GrownPlaneTiltStart, GrownPlaneTry,
    GrownPlaneTryOutcome, GrownPlaneView,
};
pub use masked_plane::{
    masked_plane_normal, MaskedPlaneCellClass, MaskedPlaneColourTest, MaskedPlaneFit,
    MaskedPlaneNormalOptions, MaskedPlaneOutcome, MaskedPlaneReading, MaskedPlaneShares,
    MaskedPlaneSkipReason, MaskedPlaneStart, MaskedPlaneState, MaskedPlaneSurface,
    MaskedPlaneWarmStart, MASKED_PLANE_NORMAL,
};
pub use pairwise_flow::{
    pairwise_flow_normal, PairwiseFlowCrop, PairwiseFlowFit, PairwiseFlowNormalOptions,
    PairwiseFlowOutcome, PairwiseFlowPair, PairwiseFlowRadius, PairwiseFlowRound,
    PairwiseFlowRounds,
};

/// The smallest number of pieces [`FiniteDifferenceOptions::pieces`] takes: two
/// fitted centres are the fewest that fix a line.
pub const MIN_PIECES: usize = 2;

/// The largest number of pieces [`FiniteDifferenceOptions::pieces`] takes.
///
/// Each piece is one fit, and the pieces along an axis shrink as their count
/// grows, so past this a piece holds too little of the patch to localize.
pub const MAX_PIECES: usize = 8;

/// The largest overlap [`FiniteDifferenceOptions::overlap_fraction`] takes. At 1 every
/// piece would be the same piece.
pub const MAX_OVERLAP: f64 = 0.9;

/// The sine of the smallest angle two lines through the pieces' centres may
/// make and still be read as two directions. Below it the lines are one line,
/// which fixes only the tilt about its perpendicular.
const MIN_LINE_SINE: f64 = 0.17; // about 10 degrees

/// How [`finite_difference_normal`] cuts the patch into pieces.
#[derive(Debug, Clone, PartialEq, Params)]
pub struct FiniteDifferenceOptions {
    /// How the pieces are laid out on the patch.
    pub layout: PieceLayout,
    /// How many pieces the patch is cut into along each of its two in-plane
    /// axes, from [`MIN_PIECES`] to [`MAX_PIECES`]: `pieces` in a row along
    /// each axis for [`PieceLayout::Cross`], `pieces × pieces` for
    /// [`PieceLayout::Grid`].
    #[param(range = 2..=8, label = "Pieces per axis")]
    pub pieces: usize,
    /// How much two neighbouring pieces overlap, as a fraction of a piece's
    /// side, from 0 to [`MAX_OVERLAP`].
    #[param(range = 0.0..=0.9)]
    pub overlap_fraction: f64,
    /// The fit each piece is given, and the reading the step ends with.
    #[param(advanced)]
    pub fit: FitOptions,
}

impl Default for FiniteDifferenceOptions {
    fn default() -> Self {
        Self {
            layout: PieceLayout::Cross,
            pieces: 2,
            overlap_fraction: 0.0,
            fit: FitOptions::default(),
        }
    }
}

/// Where [`finite_difference_normal`] places its pieces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Params)]
pub enum PieceLayout {
    /// A row of pieces through the centre along each in-plane axis, each row
    /// giving a line in the surface; the normal is the cross product of the
    /// two lines.
    Cross,
    /// A grid of pieces tiling the whole patch; the normal is that of the
    /// least-squares plane through every fitted centre.
    Grid,
}

impl FiniteDifferenceOptions {
    /// Whether the settings are ones the step takes: the piece count and the
    /// overlap, every setting within the range its schema states, and a
    /// [`Self::fit`] whose sizes the kernels can hold together.
    ///
    /// Published so a caller can refuse settings before it decodes the
    /// photographs; [`finite_difference_normal`] asks the same question.
    pub fn check(&self) -> Result<(), NormalError> {
        if !(MIN_PIECES..=MAX_PIECES).contains(&self.pieces) {
            return Err(NormalError::BadPieces(self.pieces));
        }
        if !(0.0..=MAX_OVERLAP).contains(&self.overlap_fraction) {
            return Err(NormalError::BadOverlap(self.overlap_fraction));
        }
        check_ranges(self).map_err(NormalError::BadFiniteDifferenceOption)?;
        self.fit
            .check_together()
            .map_err(|key| NormalError::BadFiniteDifferenceOption(under("fit", key)))
    }
}

/// The most elements a list setting of a normal step takes, such as
/// [`GrownPlaneNormalOptions::window_fractions`]: each one is a fit.
const MAX_LIST_LEN: usize = 64;

/// Whether every number of `options`, those of its nested settings included,
/// is within the range its schema states, and finite where it must be; the
/// error is the key path of the first that is not. The schema holds the one
/// statement of each limit, so a caller that builds the options in Rust is
/// refused at the same values as one that sends JSON.
fn check_ranges<P: Params>(options: &P) -> Result<(), String> {
    Params::check(options).map_err(|e| e.path().to_string())
}

/// The key path of `key` in the nested settings `group`.
fn under(group: &str, key: &str) -> String {
    format!("{group}.{key}")
}

/// Why a normal step was refused. Every variant names what did not hold, in
/// a sentence a button can show.
#[derive(Debug, Clone, PartialEq)]
pub enum NormalError {
    /// The track is at the cluster stage, which has no patch in the world to
    /// turn.
    ClusterStage,
    /// The track carries no patch.
    NoPatchFrame,
    /// The track is at infinity, where the patch's normal is its own bearing.
    AtInfinity,
    /// Fewer than two observations are `in`, so there is no consensus to read
    /// a normal from.
    TooFewObservations(usize),
    /// [`FiniteDifferenceOptions::pieces`] is outside
    /// [`MIN_PIECES`]..=[`MAX_PIECES`].
    BadPieces(usize),
    /// [`FiniteDifferenceOptions::overlap_fraction`] is outside 0..=[`MAX_OVERLAP`].
    BadOverlap(f64),
    /// Another [`FiniteDifferenceOptions`] setting, named by its key path, is
    /// outside what the step takes ([`FiniteDifferenceOptions::check`]).
    BadFiniteDifferenceOption(String),
    /// Fewer than two pieces fitted along either axis, so no line through
    /// their centres exists.
    TooFewPieces {
        /// How many pieces fitted along the patch's `u` axis.
        u: usize,
        /// How many along its `v` axis.
        v: usize,
    },
    /// Fewer than two pieces of the grid fitted, so no line or plane through
    /// their centres exists.
    TooFewGridPieces {
        /// How many pieces fitted.
        fitted: usize,
        /// How many the grid holds.
        of: usize,
    },
    /// A [`GridPlaneNormalOptions`] setting, named by its key path, is outside what the step
    /// takes ([`GridPlaneNormalOptions::check`]).
    BadGridPlaneOption(String),
    /// A run over many points was given a setting that only a single point's
    /// step reads.
    NotReadInARun {
        /// The setting's key.
        setting: &'static str,
        /// Why the run does not read it.
        reason: &'static str,
    },
    /// A [`GrownPlaneNormalOptions`] setting, named by its key path, is outside what the step
    /// takes ([`GrownPlaneNormalOptions::check`]).
    BadGrownPlaneOption(String),
    /// A [`PairwiseFlowNormalOptions`] setting, named by its key path, is outside what the
    /// pairwise-flow normal takes ([`PairwiseFlowNormalOptions::check`]).
    BadPairwiseFlowOption(String),
    /// A [`MaskedPlaneNormalOptions`] setting, named by its key path, is outside what the
    /// step takes ([`MaskedPlaneNormalOptions::check`]).
    BadMaskedPlaneOption(String),
    /// The optical flow refused its settings: those of
    /// [`PairwiseFlowNormalOptions::flow`], which no pair of crops could be
    /// read with.
    Flow(OpticalFlowError),
    /// The turn to the estimated normal was refused.
    Tilt(TrackEditError),
    /// The views were refused before the step read any
    /// ([`EvaluateError::ViewsMissing`], or [`EvaluateError::NoView`] for an
    /// observation naming an image the views do not hold), or the reading the
    /// step ends with failed.
    Evaluate(EvaluateError),
    /// A photograph could not be read.
    Photograph(PhotographReadError),
    /// The caller asked the step to stop.
    Cancelled,
}

impl std::fmt::Display for NormalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NormalError::ClusterStage => write!(
                f,
                "the track is at the cluster stage, which has no patch to turn; upgrade it \
                 to the track stage first"
            ),
            NormalError::NoPatchFrame => write!(f, "the track carries no patch to turn"),
            NormalError::AtInfinity => write!(
                f,
                "the track is at infinity, where the patch faces along its own bearing"
            ),
            NormalError::TooFewObservations(n) => {
                write!(f, "{n} observations are in, and a normal needs two or more")
            }
            NormalError::BadPieces(n) => write!(
                f,
                "{n} pieces per axis were asked for, and the patch is cut into \
                 {MIN_PIECES} to {MAX_PIECES} per axis"
            ),
            NormalError::BadOverlap(o) => write!(
                f,
                "an overlap of {:.0}% was asked for, and it runs from 0% to {:.0}%",
                o * 100.0,
                MAX_OVERLAP * 100.0
            ),
            NormalError::BadFiniteDifferenceOption(name) => {
                write!(
                    f,
                    "the finite difference normal's {name} is outside what it takes"
                )
            }
            NormalError::TooFewPieces { u, v } => write!(
                f,
                "{u} pieces fitted along u and {v} along v, and a line needs two along one \
                 axis"
            ),
            NormalError::TooFewGridPieces { fitted, of } => write!(
                f,
                "{fitted} of the grid's {of} pieces fitted, and a plane needs more"
            ),
            NormalError::BadGridPlaneOption(name) => {
                write!(f, "the grid plane normal's {name} is outside what it takes")
            }
            NormalError::NotReadInARun { setting, reason } => {
                write!(f, "`{setting}`: not read: {reason}")
            }
            NormalError::BadGrownPlaneOption(name) => {
                write!(
                    f,
                    "the grown plane normal's {name} is outside what it takes"
                )
            }
            NormalError::BadPairwiseFlowOption(name) => {
                write!(
                    f,
                    "the pairwise flow normal's {name} is outside what it takes"
                )
            }
            NormalError::BadMaskedPlaneOption(name) => {
                write!(
                    f,
                    "the masked plane normal's {name} is outside what it takes"
                )
            }
            NormalError::Flow(e) => write!(
                f,
                "the optical flow refused its settings, those under flow: {e}"
            ),
            NormalError::Tilt(e) => write!(f, "{e}"),
            NormalError::Evaluate(e) => write!(f, "{e}"),
            NormalError::Photograph(e) => write!(f, "a photograph could not be read: {e}"),
            NormalError::Cancelled => write!(f, "the step was cancelled"),
        }
    }
}

impl std::error::Error for NormalError {}

/// As a value, a refusal is its sentence: the reason a point was not
/// refined, as a report of many points carries it.
impl sfmtool_params::ValueField for NormalError {
    fn field_type() -> sfmtool_params::FieldType {
        sfmtool_params::FieldType::String
    }

    fn to_field_value(&self) -> sfmtool_params::serde_json::Value {
        sfmtool_params::serde_json::Value::String(self.to_string())
    }
}

impl From<Cancelled> for NormalError {
    fn from(_: Cancelled) -> Self {
        NormalError::Cancelled
    }
}

impl From<EvaluateError> for NormalError {
    fn from(e: EvaluateError) -> Self {
        match e {
            EvaluateError::Cancelled => NormalError::Cancelled,
            EvaluateError::Photograph(e) => NormalError::Photograph(e),
            e => NormalError::Evaluate(e),
        }
    }
}

/// A cancelled read is the step's own [`NormalError::Cancelled`].
impl From<PhotographReadError> for NormalError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => NormalError::Cancelled,
            e => NormalError::Photograph(e),
        }
    }
}

impl From<TrackEditError> for NormalError {
    fn from(e: TrackEditError) -> Self {
        match e {
            TrackEditError::AtInfinity => NormalError::AtInfinity,
            e => NormalError::Tilt(e),
        }
    }
}

/// Where the normal a step turned the patch to came from.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Values)]
pub enum NormalEstimate {
    /// [`finite_difference_normal`]'s pieces, in a [`PieceLayout::Cross`].
    FiniteDifference {
        /// How many pieces were cut along each axis.
        pieces: usize,
        /// How many pieces fitted along the patch's `u` axis.
        u: usize,
        /// How many along its `v` axis.
        v: usize,
        /// Whether the two lines through them fixed the whole normal. `false`
        /// when only one line was usable, which fixes the tilt about its
        /// perpendicular and leaves the tilt about the line as it was.
        both_axes: bool,
    },
    /// [`finite_difference_normal`]'s pieces, in a [`PieceLayout::Grid`].
    FiniteDifferenceGrid {
        /// How many pieces were cut along each axis, `pieces × pieces` in all.
        pieces: usize,
        /// How many of them fitted.
        fitted: usize,
        /// Whether the fitted centres spread in two directions and so fixed
        /// the whole normal. `false` when they lay along a line, which fixes
        /// only the turn about its perpendicular.
        both_axes: bool,
        /// The rms distance of the fitted centres from their plane, in the
        /// patch's half-lengths: how flat the surface under the patch is.
        /// `None` when the centres fixed no plane.
        off_plane: Option<f64>,
    },
    /// [`grid_plane_normal`]'s cells.
    GridPlaneCells(Box<GridPlaneCells>),
    /// [`grown_plane_normal`]'s sequence of views.
    GrownPlane(Box<GrownPlaneSequence>),
    /// [`pairwise_flow_normal`]'s rounds.
    PairwiseFlow(Box<PairwiseFlowRounds>),
    /// [`masked_plane_normal`]'s Grown Plane stage and masked fit.
    MaskedPlane(Box<MaskedPlaneFit>),
}

/// What one normal step did.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Values)]
pub struct NormalReport {
    /// Where the normal came from.
    pub estimate: NormalEstimate,
    /// The turn: the normal asked for, the one reached, and the observation
    /// whose cap stopped it short, if one did.
    pub tilt: TiltReport,
    /// The reading of the turned track.
    pub evaluate: EvaluateReport,
    /// Whether the track carried a measured patch surface that the step
    /// discarded: every step but [`masked_plane_normal`] measures no
    /// surface, so where it answers it leaves the patch its flat square in
    /// the frame it answers with, the point unmeasured. `false` for the
    /// masked-plane normal, which states the surface it measured
    /// ([`MaskedPlaneFit::surface`]), and for a track that carried none or
    /// an unmeasured one.
    pub surface_discarded: bool,
}

impl std::fmt::Display for NormalReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.estimate {
            &NormalEstimate::FiniteDifference {
                pieces,
                u,
                v,
                both_axes,
            } => {
                write!(
                    f,
                    "{pieces} pieces along each axis, {u} fitted along u and {v} along v"
                )?;
                if !both_axes {
                    write!(f, ", one axis fixed")?;
                }
            }
            &NormalEstimate::FiniteDifferenceGrid {
                pieces,
                fitted,
                both_axes,
                off_plane,
            } => {
                write!(
                    f,
                    "{pieces}x{pieces} pieces, {fitted} of {} fitted",
                    pieces * pieces
                )?;
                if !both_axes {
                    write!(f, ", one axis fixed")?;
                } else if let Some(off_plane) = off_plane {
                    write!(f, ", rms {off_plane:.3} half-lengths off their plane")?;
                }
            }
            NormalEstimate::GridPlaneCells(cells) => write!(f, "{cells}")?,
            NormalEstimate::GrownPlane(sequence) => write!(f, "{sequence}")?,
            NormalEstimate::PairwiseFlow(rounds) => write!(f, "{rounds}")?,
            NormalEstimate::MaskedPlane(fit) => write!(f, "{fit}")?,
        }
        write!(f, ", turned {:.1}\u{b0}", self.tilt.degrees)?;
        if let Some(stop) = self.tilt.stopped {
            write!(f, " (stopped by image {})", stop.image)?;
        }
        write!(f, ", {}", self.evaluate)?;
        if self.surface_discarded {
            write!(
                f,
                "; measured patch surface discarded, the patch is its flat square"
            )?;
        }
        Ok(())
    }
}

/// A configured normal step: one of the bench's normal steps together with
/// its settings, called through one object-safe interface.
///
/// Each step's `*Options` struct implements it, so a caller that holds a
/// `&dyn TrackNormal` runs whichever step it was given with the settings it
/// was given. [`refine_normals_by`](super::refine_normals_by) takes one, and
/// the `sfmtool-ops` crate builds one from an op choice of its
/// `track_normal` family. The trait lives here rather than in that crate
/// because the loop that calls it, Refine All Normals, is core's.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{GrownPlaneNormalOptions, TrackNormal};
/// # use sfmtool_core::progress::Progress;
/// # fn run(
/// #     track: &sfmtool_core::bench::EditableTrack,
/// #     edited: &sfmtool_core::EditedReconstruction,
/// #     images: &[sfmtool_core::patch::normal_refine::ProjectedImage<'_>],
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// let step: Box<dyn TrackNormal> = Box::new(GrownPlaneNormalOptions::default());
/// step.check()?;
/// let pool = sfmtool_core::camera::sampler::RegionPool::for_kernel_call();
/// let (turned, report) = step.run(track, edited, images, &pool, &Progress::none())?;
/// # let _ = (turned, report);
/// # Ok(())
/// # }
/// ```
pub trait TrackNormal: std::fmt::Debug + Send + Sync {
    /// Turn `track`'s patch to the step's normal, as the step's own function
    /// does ([`grown_plane_normal`] and the others) with these settings.
    fn run(
        &self,
        track: &EditableTrack,
        edited: &EditedReconstruction,
        images: &[ProjectedImage<'_>],
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<(EditableTrack, NormalReport), NormalError>;

    /// Whether the step takes these settings, by the step's own check, which
    /// reads no photograph.
    fn check(&self) -> Result<(), NormalError>;

    /// Whether the settings are ones a run over many points takes: those
    /// [`Self::check`] accepts, less a setting only a single point's step
    /// reads, which is refused as [`NormalError::NotReadInARun`] rather than
    /// ignored.
    fn check_for_run(&self) -> Result<(), NormalError> {
        self.check()
    }

    /// The fit the step renders and reads the turned track with.
    fn fit(&self) -> &FitOptions;

    /// An upper bound on the memory [`Self::run`] holds for a point at these
    /// settings, on a value and photographs of `sizes`. A run over many points works on as many
    /// at once as its budget holds ([`WorkingMemory::points_at_once`]).
    fn working_memory(&self, sizes: WorkingSizes) -> WorkingMemory;

    /// Whether the step measures a patch surface in a value that holds patch
    /// surfaces: only the masked-plane normal does.
    fn measures_patch_surfaces(&self) -> bool {
        false
    }

    /// Whether the step reads a point by colour where the value's colour
    /// test judges its views: the masked-plane normal's
    /// [`MaskedPlaneNormalOptions::colour_reading`].
    fn colour_reading(&self) -> bool {
        false
    }
}

/// The largest side a step's working grid can take, and the setting it
/// follows: `working` where it is given, and otherwise twice the patch
/// resolution, `stored` or the fit's own `resolution`
/// ([`working_side`](grid_plane::working_side)). Where that is the stored one,
/// the stored bitmaps are the cause and `working_resolution` sets a side in
/// their place.
fn working_side_at_most(
    working: Option<u32>,
    stored: Option<u32>,
    resolution: u32,
) -> (u32, WorkingCause) {
    let (side, cause) = match (working, stored) {
        (Some(side), _) => (side, WorkingCause::setting("working_resolution")),
        (None, Some(resolution)) => (
            resolution.saturating_mul(2),
            WorkingCause::StoredBitmaps {
                resolution,
                instead: Some("working_resolution".to_owned()),
            },
        ),
        (None, None) => (
            resolution.saturating_mul(2),
            WorkingCause::setting("fit.refine.resolution"),
        ),
    };
    (side.max(2 * grid_plane::MIN_WORKING_RESOLUTION), cause)
}

impl TrackNormal for FiniteDifferenceOptions {
    fn run(
        &self,
        track: &EditableTrack,
        edited: &EditedReconstruction,
        images: &[ProjectedImage<'_>],
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<(EditableTrack, NormalReport), NormalError> {
        finite_difference_normal(track, edited, images, pool, self, progress)
    }

    fn check(&self) -> Result<(), NormalError> {
        FiniteDifferenceOptions::check(self)
    }

    fn working_memory(&self, sizes: WorkingSizes) -> WorkingMemory {
        // The fits of its pieces run one after another, and the last fit is
        // no larger than they are.
        WorkingMemory::of(fit_bytes(&self.fit, sizes), [], (0, 0))
    }

    fn fit(&self) -> &FitOptions {
        &self.fit
    }
}

impl TrackNormal for GridPlaneNormalOptions {
    fn run(
        &self,
        track: &EditableTrack,
        edited: &EditedReconstruction,
        images: &[ProjectedImage<'_>],
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<(EditableTrack, NormalReport), NormalError> {
        grid_plane_normal(track, edited, images, pool, self, progress)
    }

    fn check(&self) -> Result<(), NormalError> {
        GridPlaneNormalOptions::check(self)
    }

    fn check_for_run(&self) -> Result<(), NormalError> {
        GridPlaneNormalOptions::check(self)?;
        if self.record_detail {
            return Err(NormalError::NotReadInARun {
                setting: "record_detail",
                reason: "a run over many points keeps no point's detail",
            });
        }
        Ok(())
    }

    fn working_memory(&self, sizes: WorkingSizes) -> WorkingMemory {
        let (side, cause) = working_side_at_most(
            self.working_resolution,
            sizes.stored_resolution,
            self.fit.refine.resolution,
        );
        // Each view is rendered with the search bound as a margin, one view at
        // a time: its render, samples and summed-area tables, with the
        // reference's samples and templates.
        let margin = self.cell_shift_bound_px.ceil().max(0.0) as u32;
        let rendered = side.saturating_add(2 * margin);
        let channels = sizes.channels as u64;
        let grid = grid_bytes(rendered, 64 + 48 * channels);
        let detail = if self.record_detail {
            // Every view's tile of every render.
            grid_bytes(rendered, 4 * channels)
                .saturating_mul(sizes.views as u64)
                .saturating_mul(u64::from(self.max_iterations.max(1)))
        } else {
            0
        };
        WorkingMemory::of(
            (grid, cause),
            [
                (detail, WorkingCause::setting("record_detail")),
                fit_bytes(&self.fit, sizes),
            ],
            (0, 0),
        )
    }

    fn fit(&self) -> &FitOptions {
        &self.fit
    }
}

impl TrackNormal for GrownPlaneNormalOptions {
    fn run(
        &self,
        track: &EditableTrack,
        edited: &EditedReconstruction,
        images: &[ProjectedImage<'_>],
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<(EditableTrack, NormalReport), NormalError> {
        grown_plane_normal(track, edited, images, pool, self, progress)
    }

    fn check(&self) -> Result<(), NormalError> {
        GrownPlaneNormalOptions::check(self)
    }

    fn working_memory(&self, sizes: WorkingSizes) -> WorkingMemory {
        let (side, cause) = working_side_at_most(
            self.working_resolution,
            sizes.stored_resolution,
            self.fit.refine.resolution,
        );
        let (side, cause) = if self.spot_window > side {
            (self.spot_window, WorkingCause::setting("spot_window"))
        } else {
            (side, cause)
        };
        let grid = grid_bytes(side, 500 + 300 * sizes.channels as u64);
        // What the report and the estimates keep of each view: up to four
        // copies of its two growths, each an entry per window stage and per
        // whole-grid round.
        let growth = 24 * self.window_fractions.len() as u64 + 40 * u64::from(self.max_grid_rounds);
        let records = (sizes.views as u64).saturating_mul(4096 + 8 * growth);
        // Every pair of kept views, listed before the widest are taken.
        let kept = sizes.views.min(self.max_selected_views) as u64;
        let pairs = kept.saturating_mul(kept).saturating_mul(24);
        WorkingMemory::of(
            (grid, cause),
            [
                (records, WorkingCause::setting("max_grid_rounds")),
                (pairs, WorkingCause::setting("max_selected_views")),
                fit_bytes(&self.fit, sizes),
            ],
            (0, 0),
        )
    }

    fn fit(&self) -> &FitOptions {
        &self.fit
    }
}

impl TrackNormal for PairwiseFlowNormalOptions {
    fn run(
        &self,
        track: &EditableTrack,
        edited: &EditedReconstruction,
        images: &[ProjectedImage<'_>],
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<(EditableTrack, NormalReport), NormalError> {
        pairwise_flow_normal(track, edited, images, pool, self, progress)
    }

    fn check(&self) -> Result<(), NormalError> {
        PairwiseFlowNormalOptions::check(self)
    }

    fn working_memory(&self, sizes: WorkingSizes) -> WorkingMemory {
        // Every view of the chosen pairs has a crop and its pyramid.
        let views = sizes.views.min(self.max_pairs.saturating_mul(2)) as u64;
        let crops = grid_bytes(self.max_crop_samples, 16).saturating_mul(views);
        WorkingMemory::of(
            (crops, WorkingCause::setting("max_crop_samples")),
            [fit_bytes(&self.fit, sizes)],
            (self.max_pairs.min(self.pairs_at_once()), self.pair_bytes()),
        )
    }

    fn fit(&self) -> &FitOptions {
        &self.fit
    }
}

/// Runs with no per-cell state: [`MaskedPlaneNormalOptions::warm_start`] is
/// not read, since a state belongs to one patch and a caller of the trait,
/// such as Refine All Normals, runs the step on patches it was not left at.
/// Track View, which passes a state for the patch it was left at, calls
/// [`masked_plane_normal`] directly.
impl TrackNormal for MaskedPlaneNormalOptions {
    fn run(
        &self,
        track: &EditableTrack,
        edited: &EditedReconstruction,
        images: &[ProjectedImage<'_>],
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<(EditableTrack, NormalReport), NormalError> {
        if self.warm_start.is_some() {
            let cold = MaskedPlaneNormalOptions {
                warm_start: None,
                ..self.clone()
            };
            masked_plane_normal(track, edited, images, pool, &cold, progress)
        } else {
            masked_plane_normal(track, edited, images, pool, self, progress)
        }
    }

    fn check(&self) -> Result<(), NormalError> {
        MaskedPlaneNormalOptions::check(self)
    }

    fn working_memory(&self, sizes: WorkingSizes) -> WorkingMemory {
        let read = self.reading_memory(sizes);
        if self.start == MaskedPlaneStart::Given {
            return read;
        }
        // The two stages run one after the other.
        let grown = self.grown_plane.working_memory(sizes);
        if grown.per_point <= read.per_point {
            return read;
        }
        WorkingMemory {
            per_point: grown.per_point,
            per_part: read.per_part.max(grown.per_part),
            parts: read.parts.max(grown.parts),
            cause: grown.cause.under("grown_plane"),
        }
    }

    fn fit(&self) -> &FitOptions {
        &self.fit
    }

    fn measures_patch_surfaces(&self) -> bool {
        true
    }

    fn colour_reading(&self) -> bool {
        self.colour_reading
    }
}

/// Whether a normal step can run on `track`, judged on the track alone.
///
/// The half of the normal steps' validation
/// that reads no photograph, for a caller that would decode the photographs
/// first to refuse in front of that work.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{normal_preconditions, EditableTrack};
/// # fn run(track: &EditableTrack) -> Result<(), Box<dyn std::error::Error>> {
/// normal_preconditions(track)?;   // refuse here, before a photograph is read
/// # Ok(())
/// # }
/// ```
pub fn normal_preconditions(track: &EditableTrack) -> Result<(), NormalError> {
    let Stage::Track(payload) = &track.stage else {
        return Err(NormalError::ClusterStage);
    };
    let Some(patch_frame) = &payload.patch_frame else {
        return Err(NormalError::NoPatchFrame);
    };
    if payload.at_infinity || patch_frame.w == 0.0 {
        return Err(NormalError::AtInfinity);
    }
    let ins = track.in_observations().len();
    if ins < 2 {
        return Err(NormalError::TooFewObservations(ins));
    }
    Ok(())
}

/// Turn the track's patch to the plane its pieces fit on.
///
/// The patch is cut, along each of its two in-plane axes, into
/// [`FiniteDifferenceOptions::pieces`] square pieces that together span its
/// side, neighbours overlapping by [`FiniteDifferenceOptions::overlap_fraction`] of a
/// piece's side. Each piece is a copy of the track resized and slid along the
/// plane, and is given a [`fit`], which moves it along the sightings' rays to
/// where the photographs put it. The fitted centres along one axis lie on the
/// surface, so the line through them (the direction they spread in most) lies
/// in it; the two lines fix the normal. A piece whose fit fails, or which the
/// fit puts at infinity, is left out.
///
/// Where only one axis has two fitted pieces, or the two lines are nearly
/// parallel, the one line fixes the turn about its perpendicular, and the tilt
/// about the line itself is left as the patch had it.
///
/// A finite difference of the surface's depth across the patch, taken from
/// where the photographs place each piece, rather than from how well one plane
/// matches them all.
///
/// A track with an observation naming an image `images` holds no view for is
/// refused as [`EvaluateError::NoView`] before any piece is fitted.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{finite_difference_normal, FiniteDifferenceOptions};
/// # use sfmtool_core::progress::Progress;
/// # fn run(
/// #     track: &sfmtool_core::bench::EditableTrack,
/// #     edited: &sfmtool_core::EditedReconstruction,
/// #     images: &[sfmtool_core::patch::normal_refine::ProjectedImage<'_>],
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// let options = FiniteDifferenceOptions { pieces: 3, overlap_fraction: 0.25, ..Default::default() };
/// let (turned, report) = finite_difference_normal(
///     track,
///     edited,
///     images,
///     &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
///     &options,
///     &Progress::none(),
/// )?;
/// println!("{report}");   // "3 pieces fitted along u, 3 along v, turned 8.0°, …"
/// # let _ = turned;
/// # Ok(())
/// # }
/// ```
pub fn finite_difference_normal(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &FiniteDifferenceOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, NormalReport), NormalError> {
    check_views(edited, images)?;
    normal_preconditions(track)?;
    check_observation_views(track, images)?;
    options.check()?;
    let patch_frame = patch_frame_of(track);
    let was = patch_frame.normal();
    let (piece_half, offsets) = piece_layout(
        patch_frame.half_extent[0],
        options.pieces,
        options.overlap_fraction,
    );
    let pieces = Pieces {
        track,
        edited,
        images,
        pool,
        options,
        progress,
        was,
        half: piece_half,
        offsets: &offsets,
    };
    let (normal, estimate) = match options.layout {
        PieceLayout::Cross => cross_normal(&pieces)?,
        PieceLayout::Grid => grid_normal(&pieces, patch_frame.half_extent[0])?,
    };
    // A line or a plane has no sign: keep the face the patch showed.
    let normal = if normal.dot(&was) < 0.0 {
        -normal
    } else {
        normal
    };
    turn_and_read(
        track,
        edited,
        images,
        pool,
        normal,
        estimate,
        &options.fit,
        TurnSurface::Flat,
        progress,
    )
}

/// What every piece of one [`finite_difference_normal`] shares.
struct Pieces<'a, 'v> {
    track: &'a EditableTrack,
    edited: &'a EditedReconstruction,
    images: &'a [ProjectedImage<'v>],
    pool: &'a RegionPool,
    options: &'a FiniteDifferenceOptions,
    progress: &'a Progress<'a>,
    /// The normal the patch had.
    was: Vector3<f64>,
    /// A piece's half-length.
    half: f64,
    /// Each piece's offset from the centre along one axis.
    offsets: &'a [f64],
}

impl Pieces<'_, '_> {
    /// Fit the piece slid by `by` on the patch's own axes, and give back its
    /// centre, or `None` where it did not fit.
    fn fit(&self, by: Vector3<f64>) -> Result<Option<Point3<f64>>, NormalError> {
        self.progress.check_cancel()?;
        fit_piece(
            self.track,
            self.edited,
            self.images,
            self.pool,
            self.half,
            by,
            self.options,
            self.progress,
        )
    }
}

/// [`PieceLayout::Cross`]: a row of pieces along each axis, a line through
/// each row's fitted centres, and the normal across the two lines.
fn cross_normal(pieces: &Pieces<'_, '_>) -> Result<(Vector3<f64>, NormalEstimate), NormalError> {
    let was = pieces.was;
    let mut lines: Vec<Vector3<f64>> = Vec::with_capacity(2);
    let mut fitted = [0usize; 2];
    for (axis, slot) in fitted.iter_mut().enumerate() {
        let mut centres: Vec<Point3<f64>> = Vec::with_capacity(pieces.offsets.len());
        for &offset in pieces.offsets {
            let mut by = Vector3::zeros();
            by[axis] = offset;
            if let Some(centre) = pieces.fit(by)? {
                centres.push(centre);
            }
        }
        *slot = centres.len();
        if let Some(line) = principal_direction(&centres) {
            lines.push(line);
        }
    }

    let (normal, both_axes) = match lines.as_slice() {
        [a, b] if a.cross(b).norm() >= MIN_LINE_SINE => (a.cross(b).normalize(), true),
        [a, ..] => (perpendicular_part(was, *a).unwrap_or(was), false),
        [] => {
            return Err(NormalError::TooFewPieces {
                u: fitted[0],
                v: fitted[1],
            })
        }
    };
    Ok((
        normal,
        NormalEstimate::FiniteDifference {
            pieces: pieces.options.pieces,
            u: fitted[0],
            v: fitted[1],
            both_axes,
        },
    ))
}

/// [`PieceLayout::Grid`]: a grid of pieces tiling the patch, and the normal of
/// the least-squares plane through their fitted centres. `half` is the whole
/// patch's half-length, which the report's flatness is stated in.
///
/// The plane's normal is the direction the centres spread in least. Where the
/// middle spread is under [`MIN_LINE_SINE`] of the largest, the centres lie
/// along a line, which fixes only the turn about its perpendicular, as a
/// single row of the cross does.
fn grid_normal(
    pieces: &Pieces<'_, '_>,
    half: f64,
) -> Result<(Vector3<f64>, NormalEstimate), NormalError> {
    let offsets = pieces.offsets;
    let mut centres: Vec<Point3<f64>> = Vec::with_capacity(offsets.len() * offsets.len());
    for &along_v in offsets {
        for &along_u in offsets {
            if let Some(centre) = pieces.fit(Vector3::new(along_u, along_v, 0.0))? {
                centres.push(centre);
            }
        }
    }
    let too_few = NormalError::TooFewGridPieces {
        fitted: centres.len(),
        of: offsets.len() * offsets.len(),
    };
    let Some(spread) = spread_of(&centres) else {
        return Err(too_few);
    };
    let [least, middle, most] = spread.values;
    if most <= 0.0 {
        return Err(too_few);
    }
    // The spreads are variances, so the angle test reads their square roots.
    let both_axes = (middle / most).max(0.0).sqrt() >= MIN_LINE_SINE;
    let (normal, off_plane) = if both_axes {
        let off = (half > 0.0).then(|| least.max(0.0).sqrt() / half);
        (spread.directions[0], off)
    } else {
        let line = spread.directions[2];
        (
            perpendicular_part(pieces.was, line).unwrap_or(pieces.was),
            None,
        )
    };
    Ok((
        normal,
        NormalEstimate::FiniteDifferenceGrid {
            pieces: pieces.options.pieces,
            fitted: centres.len(),
            both_axes,
            off_plane,
        },
    ))
}

/// The square patch the track carries, which [`normal_preconditions`] has
/// checked is there.
fn patch_frame_of(track: &EditableTrack) -> OrientedPatch {
    track
        .track()
        .and_then(|payload| payload.patch_frame.as_ref())
        .expect("normal_preconditions checked the patch is there")
        .squared()
}

/// The track's `in` observations, the first of each image: `(observation,
/// image)`, in the track's order. The views the pairwise-flow and the
/// masked-plane normals read.
fn in_views_once(track: &EditableTrack) -> Vec<(usize, u32)> {
    let mut images_seen = std::collections::HashSet::new();
    track
        .observations
        .iter()
        .enumerate()
        .filter(|(_, o)| o.verdict == super::track::Verdict::In && images_seen.insert(o.image))
        .map(|(k, o)| (k, o.image))
        .collect()
}

/// The unit direction from `point` to each view's camera centre, `None`
/// where it has none (the camera at the point, or a centre that is not
/// finite).
fn view_directions(point: Point3<f64>, views: &[ProjectedImage<'_>]) -> Vec<Option<Vector3<f64>>> {
    views
        .iter()
        .map(|view| {
            let d = view.cam_from_world.inverse_translation_origin().coords - point.coords;
            (d.norm().is_finite() && d.norm() > 0.0).then(|| d.normalize())
        })
        .collect()
}

/// The mean of the unit `directions`, normalised: the mean viewing
/// direction. Views on opposite sides cancel, and `fallback` then stands in.
fn mean_view_direction(
    directions: &[Option<Vector3<f64>>],
    fallback: Vector3<f64>,
) -> Vector3<f64> {
    let sum = directions
        .iter()
        .flatten()
        .fold(Vector3::zeros(), |sum, d| sum + d);
    if sum.norm() > 1e-9 {
        sum.normalize()
    } else {
        fallback
    }
}

/// A piece's half-length, and the offset of each piece's centre from the
/// patch's along one axis, for `pieces` pieces overlapping by `overlap` of a
/// side and together spanning the patch's side `2 half`.
///
/// With side `s`, the pieces start `s (1 - overlap)` apart, so `n` of them span
/// `s + (n - 1) s (1 - overlap)`, which is `2 half` when
/// `s = 2 half / (n - (n - 1) overlap)`. Two pieces with no overlap are the
/// halves of the patch, a half-length `half / 2` each at `±half / 2`.
fn piece_layout(half: f64, pieces: usize, overlap: f64) -> (f64, Vec<f64>) {
    let n = pieces as f64;
    let side = 2.0 * half / (n - (n - 1.0) * overlap);
    let step = side * (1.0 - overlap);
    let first = -half + side / 2.0;
    let offsets = (0..pieces).map(|k| first + k as f64 * step).collect();
    (side / 2.0, offsets)
}

/// Fit one piece: the track resized to `half` about its centre, slid by `by` on
/// its own axes, and fitted. Its centre, or `None` where the fit refused it or
/// put it at infinity.
#[allow(clippy::too_many_arguments)]
fn fit_piece(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    half: f64,
    by: Vector3<f64>,
    options: &FiniteDifferenceOptions,
    progress: &Progress<'_>,
) -> Result<Option<Point3<f64>>, NormalError> {
    let Ok((piece, _)) = resize_patch(track, edited, half, None) else {
        return Ok(None);
    };
    let Ok((piece, _)) = translate_patch(&piece, edited, by) else {
        return Ok(None);
    };
    match fit(&piece, edited, images, pool, &options.fit, progress) {
        Err(FitError::Cancelled) => Err(NormalError::Cancelled),
        Err(FitError::Photograph(e)) => Err(NormalError::Photograph(e)),
        Err(_) => Ok(None),
        Ok((_, report)) => Ok(report
            .classification
            .filter(|call| !call.at_infinity)
            .and(report.position)
            .filter(|p| p.coords.iter().all(|c| c.is_finite()))),
    }
}

/// How a set of points spreads about its mean: the variance along each
/// principal direction, least first, with the unit directions in the same
/// order.
struct Spread {
    values: [f64; 3],
    directions: [Vector3<f64>; 3],
}

/// The spread of `points`, or `None` for fewer than two points or a result
/// that is not finite.
fn spread_of(points: &[Point3<f64>]) -> Option<Spread> {
    if points.len() < 2 {
        return None;
    }
    let n = points.len() as f64;
    let mean = points
        .iter()
        .fold(Vector3::zeros(), |sum, p| sum + p.coords)
        / n;
    let scatter = points.iter().fold(nalgebra::Matrix3::zeros(), |sum, p| {
        let d = p.coords - mean;
        sum + d * d.transpose()
    }) / n;
    let eigen = SymmetricEigen::new(scatter);
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
    let values = order.map(|k| eigen.eigenvalues[k]);
    let directions = order.map(|k| eigen.eigenvectors.column(k).into_owned());
    let finite = values.iter().all(|v| v.is_finite())
        && directions
            .iter()
            .flat_map(|d| d.iter())
            .all(|c| c.is_finite());
    finite.then(|| Spread {
        values,
        directions: directions.map(|d| d.normalize()),
    })
}

/// The direction `points` spread in most, or `None` for fewer than two points
/// or points that do not spread.
fn principal_direction(points: &[Point3<f64>]) -> Option<Vector3<f64>> {
    let spread = spread_of(points)?;
    (spread.values[2] > 0.0).then_some(spread.directions[2])
}

/// `value` as a report states it: `None` where the step left it unmeasured,
/// which the step's own arithmetic marks with `NaN`. A report never carries
/// `NaN` for "not measured", so that Python reads `None` and a JSON writer
/// `null`.
pub(crate) fn measured(value: f64) -> Option<f64> {
    (!value.is_nan()).then_some(value)
}

/// [`measured`] for a vector of `N` numbers measured together: `None` where
/// any of them is `NaN`.
pub(crate) fn measured_all<const N: usize>(values: [f64; N]) -> Option<[f64; N]> {
    values.iter().all(|v| !v.is_nan()).then_some(values)
}

/// `normal` with its component along the unit `line` removed, normalized: the
/// normal nearest it that is perpendicular to the line. `None` where the two
/// are parallel.
fn perpendicular_part(normal: Vector3<f64>, line: Vector3<f64>) -> Option<Vector3<f64>> {
    let across = normal - line * normal.dot(&line);
    (across.norm() > 1e-9).then(|| across.normalize())
}

/// What [`turn_and_read`] does with the patch surface the track carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TurnSurface {
    /// Give the turned track the flat square of its frame
    /// ([`flatten_patch_surface`]): the end of every step that measures no
    /// surface.
    Flat,
    /// Keep the surface the track carries, read in the turned frame by the
    /// carry rule: the masked-plane normal's, which then states the surface
    /// it measured.
    Carried,
}

/// Give `track` the flat square of its own patch frame in place of a
/// measured patch surface it carries: the unmeasured surface, the default
/// rows, with the bitmap dropped as stale where the surface read in the
/// track's frame changes, so the next render is the flat square's. A track
/// that carries no surface, or an unmeasured one, is left as it is. Returns
/// whether the track carried a measured surface.
///
/// What a normal step that measures no surface does to the track it turned:
/// the heights were stated against the plane the step replaced, so the
/// point's patch is its flat square in the frame the step answers with.
fn flatten_patch_surface(track: &mut EditableTrack) -> bool {
    let Stage::Track(payload) = &mut track.stage else {
        return false;
    };
    let Some(resolution) = payload
        .patch_surface
        .as_deref()
        .filter(|surface| surface.status == PatchSurfaceStatus::Measured)
        .map(|surface| surface.resolution)
    else {
        return false;
    };
    let Some(frame) = stored_frame(payload) else {
        return false;
    };
    let before = payload.patch_surface_in_frame();
    payload.patch_surface = Some(Box::new(TrackPatchSurface::unmeasured(frame, resolution)));
    payload.patch_file_rows = None;
    if payload.patch_surface_in_frame() != before {
        payload.drop_stale_bitmap();
    }
    true
}

/// Turn the track to `normal` with [`tilt_patch`], read the result back and
/// render its bitmap, as a fit ends, with every row scored against that
/// bitmap ([`evaluate_rendering_bitmap`]). With [`TurnSurface::Flat`], a
/// measured patch surface the track carries is replaced by the flat square
/// of the turned frame before the reading, so the bitmap and the readings
/// are the flat square's; this holds also where `normal` is the one the
/// patch already shows.
#[allow(clippy::too_many_arguments)]
fn turn_and_read(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    normal: Vector3<f64>,
    estimate: NormalEstimate,
    options: &FitOptions,
    surface: TurnSurface,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, NormalReport), NormalError> {
    progress.check_cancel()?;
    let (mut turned, tilt) = tilt_patch(track, edited, normal)?;
    let surface_discarded = match surface {
        TurnSurface::Flat => flatten_patch_surface(&mut turned),
        TurnSurface::Carried => false,
    };
    let (rendered, evaluate) = evaluate_rendering_bitmap(
        &turned,
        edited,
        images,
        pool,
        &options.evaluate,
        options,
        progress,
    )?;
    debug_assert_eq!(rendered.stage_kind(), StageKind::Track);
    Ok((
        rendered,
        NormalReport {
            estimate,
            tilt,
            evaluate,
            surface_discarded,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_pieces_with_no_overlap_are_the_halves() {
        let (half, offsets) = piece_layout(2.0, 2, 0.0);
        assert!((half - 1.0).abs() < 1e-12);
        assert_eq!(offsets.len(), 2);
        assert!((offsets[0] + 1.0).abs() < 1e-12);
        assert!((offsets[1] - 1.0).abs() < 1e-12);
    }

    #[test]
    fn overlapping_pieces_span_the_patch() {
        for pieces in MIN_PIECES..=MAX_PIECES {
            for overlap in [0.0, 0.25, 0.5, MAX_OVERLAP] {
                let (half, offsets) = piece_layout(3.0, pieces, overlap);
                let first = offsets[0] - half;
                let last = offsets[pieces - 1] + half;
                assert!((first + 3.0).abs() < 1e-9, "{pieces} {overlap}: {first}");
                assert!((last - 3.0).abs() < 1e-9, "{pieces} {overlap}: {last}");
                if pieces > 1 {
                    let gap = offsets[1] - offsets[0];
                    assert!((gap - 2.0 * half * (1.0 - overlap)).abs() < 1e-9);
                }
            }
        }
    }

    #[test]
    fn a_line_through_points_is_their_spread() {
        let points = [
            Point3::new(0.0, 0.0, 0.0),
            Point3::new(1.0, 0.0, 0.1),
            Point3::new(2.0, 0.0, 0.2),
        ];
        let line = principal_direction(&points).expect("the points spread");
        let expected = Vector3::new(1.0, 0.0, 0.1).normalize();
        assert!(line.dot(&expected).abs() > 1.0 - 1e-9);
        assert!(principal_direction(&points[..1]).is_none());
        assert!(principal_direction(&[points[0], points[0]]).is_none());
    }

    #[test]
    fn one_line_keeps_the_tilt_about_itself() {
        let was = Vector3::new(0.0, 0.3, 1.0).normalize();
        let line = Vector3::new(1.0, 0.0, 0.5).normalize();
        let n = perpendicular_part(was, line).expect("not parallel");
        assert!(n.dot(&line).abs() < 1e-12);
        // Nothing turned about the line: the part of the old normal across it
        // is where the new one points.
        assert!(n.dot(&was) > 0.9);
    }
}
