// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The three steps that estimate which way a track's patch faces and tilt it
//! there: [`grown_plane_normal`], from one plane fitted directly to the
//! photographs, view by view, [`pairwise_flow_normal`], from the dense optical
//! flow between pairs of the views rendered on a common plane, and
//! [`masked_plane_normal`], from the cells of a wider square that lie on one
//! plane, after Grown Plane.
//!
//! `specs/core/bench/editable-track.md` § "Estimating the normal" is the
//! design. A [`fit`](super::fit::fit) moves the patch's centre and leaves its
//! normal as it was; these do the opposite. Each estimates a normal, turns
//! the patch to it with [`tilt_patch`] -- so the turn
//! stops where that step's cap stops it, and no keypoint moves -- and ends as
//! a fit does, by reading the result back and rendering the patch bitmap over
//! the turned square. The centre does not move.

use nalgebra::{Point3, Vector3};
use sfmtool_params::Params;

use crate::camera::sampler::RegionPool;
use crate::camera::PhotographReadError;
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::edited::EditedReconstruction;

use super::evaluate::{
    check_observation_images, evaluate_rendering_bitmap, EvaluateError, EvaluateReport,
};
use super::fit::FitOptions;
use super::patch_surface::{stored_frame, TrackPatchSurface};
use super::steps::{tilt_patch, TiltReport, TrackEditError};
use super::track::{EditableTrack, Stage, StageKind};
use sfmtool_sfmr_format::PatchSurfaceStatus;
use working_memory::{closing_bytes, grid_bytes};

use crate::features::optical_flow::OpticalFlowError;

mod grown_plane;
mod masked_plane;
mod pairwise_flow;
pub(in crate::bench) mod working_memory;

pub use working_memory::{WorkingCause, WorkingMemory, WorkingSizes, MAX_POINT_WORKING_BYTES};

pub use grown_plane::{
    grown_plane_normal, GrownPlaneAttempt, GrownPlaneGridRound, GrownPlaneNormalOptions,
    GrownPlaneOutcome, GrownPlanePair, GrownPlanePartner, GrownPlanePick, GrownPlanePrecision,
    GrownPlaneRefusal, GrownPlaneSequence, GrownPlaneTiltStart, GrownPlaneTry,
    GrownPlaneTryOutcome, GrownPlaneView,
};
#[cfg(test)]
pub(in crate::bench) use grown_plane::{grown_plane_turning, Tuning as GrownPlaneTuning};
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

/// The default patch resolution of the normal steps, samples a side: that of
/// the bench's fit and of the reading it ends with.
const DEFAULT_RESOLUTION: u32 = 24;

/// Whether every number of `options` is within the range its schema states, and
/// finite where it must be; the error is the key of the first that is not. The schema holds the one
/// statement of each limit, so a caller that builds the options in Rust is
/// refused at the same values as one that sends JSON.
fn check_ranges<P: Params>(options: &P) -> Result<(), String> {
    Params::check(options).map_err(|e| e.path().to_string())
}

/// How a step renders the bitmap of the track it turned and reads the track
/// back: as a fit at its default options does, at the patch resolution
/// `resolution` where the value stores no bitmaps.
fn closing_options(resolution: u32) -> FitOptions {
    FitOptions::default().at_resolution(resolution)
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
    /// A [`GrownPlaneNormalOptions`] setting, named by its key path, is outside what the step
    /// takes ([`GrownPlaneNormalOptions::check`]).
    BadGrownPlaneOption(String),
    /// A [`PairwiseFlowNormalOptions`] setting, named by its key path, is outside what the
    /// pairwise-flow normal takes ([`PairwiseFlowNormalOptions::check`]).
    BadPairwiseFlowOption(String),
    /// A [`MaskedPlaneNormalOptions`] setting, named by its key path, is outside what the
    /// step takes ([`MaskedPlaneNormalOptions::check`]).
    BadMaskedPlaneOption(String),
    /// The optical flow refused a pair of the pairwise-flow normal's crops.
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
            NormalError::Flow(e) => write!(f, "the optical flow refused a pair of crops: {e}"),
            NormalError::Tilt(e) => write!(f, "{e}"),
            NormalError::Evaluate(e) => write!(f, "{e}"),
            NormalError::Photograph(e) => write!(f, "a photograph could not be read: {e}"),
            NormalError::Cancelled => write!(f, "the step was cancelled"),
        }
    }
}

impl std::error::Error for NormalError {}

impl NormalError {
    /// The refusal's name, the same for every point refused for one reason, so
    /// a caller can count the refusals of one kind.
    pub fn name(&self) -> &'static str {
        match self {
            NormalError::ClusterStage => "cluster_stage",
            NormalError::NoPatchFrame => "no_patch_frame",
            NormalError::AtInfinity => "at_infinity",
            NormalError::TooFewObservations(_) => "too_few_observations",
            NormalError::BadGrownPlaneOption(_) => "bad_grown_plane_option",
            NormalError::BadPairwiseFlowOption(_) => "bad_pairwise_flow_option",
            NormalError::BadMaskedPlaneOption(_) => "bad_masked_plane_option",
            NormalError::Flow(_) => "flow",
            NormalError::Tilt(_) => "tilt",
            NormalError::Evaluate(_) => "evaluate",
            NormalError::Photograph(_) => "photograph",
            NormalError::Cancelled => "cancelled",
        }
    }
}

/// A [`NormalError`] as a value: why a point was not refined, as a report of
/// many points carries it.
#[derive(sfmtool_params::Values)]
struct NormalErrorValue {
    /// The refusal's name.
    error: String,
    /// The refusal's sentence.
    reason: String,
}

impl sfmtool_params::ValueField for NormalError {
    const IS_STRUCT: bool = <NormalErrorValue as sfmtool_params::ValueField>::IS_STRUCT;

    fn field_type() -> sfmtool_params::FieldType {
        <NormalErrorValue as sfmtool_params::ValueField>::field_type()
    }

    fn to_field_value(&self) -> sfmtool_params::serde_json::Value {
        let value = NormalErrorValue {
            error: self.name().to_owned(),
            reason: self.to_string(),
        };
        sfmtool_params::ValueField::to_field_value(&value)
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
        let (closing, cause) = closing_bytes(self.resolution, sizes);
        let base = sizes.stored_resolution.unwrap_or(self.resolution);
        let side = grown_plane::working_side_at_most(base);
        let grid = grid_bytes(side, 500 + 300 * sizes.channels as u64);
        // What the report and the estimates keep of each view: up to four
        // copies of its two growths, each an entry per window stage and per
        // whole-grid round.
        let records = (sizes.views as u64).saturating_mul(4096 + 8 * grown_plane::GROWTH_BYTES);
        WorkingMemory {
            per_point: grid.saturating_add(records).saturating_add(closing),
            per_part: 0,
            parts: 0,
            cause,
        }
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
        let views = sizes.views.min(2 * pairwise_flow::MAX_PAIRS) as u64;
        let crops = grid_bytes(pairwise_flow::MAX_CROP_SAMPLES, 16).saturating_mul(views);
        let (closing, cause) = closing_bytes(self.resolution, sizes);
        WorkingMemory {
            per_point: crops.saturating_add(closing),
            per_part: pairwise_flow::PAIR_BYTES,
            parts: pairwise_flow::MAX_PAIRS,
            cause,
        }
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
        let grown = GrownPlaneNormalOptions {
            resolution: self.resolution,
        }
        .working_memory(sizes);
        if grown.per_point <= read.per_point {
            return read;
        }
        WorkingMemory {
            per_point: grown.per_point,
            per_part: read.per_part.max(grown.per_part),
            parts: read.parts.max(grown.parts),
            cause: grown.cause,
        }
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

/// [`normal_preconditions`], and that every observation of `track` names an
/// image of `edited`, the reconstruction it was put on the bench from: all
/// that a normal step refuses of its two inputs without reading a photograph.
///
/// # Errors
///
/// The [`NormalError`] the step would return.
pub fn track_normal_preconditions(
    track: &EditableTrack,
    edited: &EditedReconstruction,
) -> Result<(), NormalError> {
    normal_preconditions(track)?;
    Ok(check_observation_images(track, edited.image_count())?)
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

/// `value` as a report states it: `None` where the step left it unmeasured,
/// which the step's own arithmetic marks with `NaN`. A report never carries
/// `NaN` for "not measured", so that Python reads `None` and a JSON writer
/// `null`.
pub(crate) fn measured(value: f64) -> Option<f64> {
    (!value.is_nan()).then_some(value)
}

/// What [`turn_and_read`] does with the patch surface the track carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::bench) enum TurnSurface {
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
/// render its bitmap, as a fit ends ([`closing_options`] at `resolution`),
/// with every row scored against that bitmap
/// ([`evaluate_rendering_bitmap`]). With [`TurnSurface::Flat`], a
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
    resolution: u32,
    surface: TurnSurface,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, NormalReport), NormalError> {
    progress.check_cancel()?;
    let (mut turned, tilt) = tilt_patch(track, edited, normal)?;
    let surface_discarded = match surface {
        TurnSurface::Flat => flatten_patch_surface(&mut turned),
        TurnSurface::Carried => false,
    };
    let closing = closing_options(resolution);
    let (rendered, evaluate) = evaluate_rendering_bitmap(
        &turned,
        edited,
        images,
        pool,
        &closing.evaluate,
        &closing,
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
