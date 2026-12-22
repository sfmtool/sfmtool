// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Refine every finite point's normal, or those of a list of points: for each
//! point, what Track View's *Masked Plane Normal* and *Commit* do to a track
//! put on the bench from it, with every verdict `in` and pinned, written back
//! as one new value. The grown-plane normal or the pairwise-flow normal can
//! be chosen as the step instead.
//!
//! `specs/core/bench/refine-normals.md` is the design. A point's refinement is
//! three bench steps: [`track_of_point`] builds its track, the normal step
//! ([`masked_plane_normal`](super::masked_plane_normal()), or
//! [`grown_plane_normal`] or [`pairwise_flow_normal`] where
//! [`RefineNormalsOptions::step`] asks for it) turns its patch about its
//! centre, keeping every keypoint, and renders the bitmap again, and
//! `point_record` builds the record a commit would write. What this module adds
//! is the loop, the skip of points at infinity, the rule for a point the step
//! leaves unchanged or refuses, the write, which is
//! [`refit_points`](super::refit_points())'s, and, in a value that holds
//! patch surfaces, the surface the masked-plane normal measures, or the flat
//! square the other steps leave in place of a measured surface.

use std::sync::Arc;

use crate::camera::sampler::RegionPool;
use crate::camera::PhotographReadError;
use crate::numeric::median_in_place;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::PatchCounter;
use crate::progress::{Cancelled, Event, Progress};
use crate::reconstruction::bulk_point_order::BulkPointOrder;
use crate::reconstruction::data::{PointSet, SfmrReconstruction};
use crate::reconstruction::edited::{BaseColourTestError, EditedReconstruction, PointRecord};
use crate::{progress_info, progress_note};

use super::commit::{point_record, CommitError};
use super::evaluate::stored_patch_resolution;
use super::normal::working_memory::map_at_most;
#[cfg(doc)]
use super::normal::{grown_plane_normal, pairwise_flow_normal};
use super::normal::{
    GridPlaneOutcome, GrownPlaneNormalOptions, GrownPlaneOutcome, MaskedPlaneColourTest,
    MaskedPlaneFit, MaskedPlaneNormalOptions, MaskedPlaneOutcome, MaskedPlaneSurface, NormalError,
    NormalEstimate, NormalReport, PairwiseFlowNormalOptions, PairwiseFlowOutcome, TrackNormal,
};
use super::normal::{WorkingCause, WorkingSizes, MAX_POINT_WORKING_BYTES};
use super::patch_surface::TrackPatchSurface;
use super::read_failure::ReadFailure;
use super::refit_points::{
    check_preconditions, stored_in_record_order, write_in_place, RefitPointsError,
};
use super::steps::track_of_point;

mod stage_totals;
use stage_totals::{PointStages, StageTotals};

/// How a whole-reconstruction normal refinement runs.
#[derive(Debug, Clone, Default)]
pub struct RefineNormalsOptions {
    /// The step each point gets, with its options. The default is the
    /// masked-plane normal at `MaskedPlaneNormalOptions::default()`, which
    /// Track View's *Masked Plane Normal* runs with no per-cell state.
    pub step: RefineNormalsStep,
    /// The points to refine, by index. `None`, the default, refines every
    /// finite point. A point not listed keeps every column it had and is
    /// reported as [`RefineNormalsOutcome::NotAsked`]; a point listed twice is
    /// refined once; an index past the last point refuses the run
    /// ([`RefineNormalsError::PointOutOfRange`]).
    pub point_indexes: Option<Vec<u32>>,
}

/// Which bench normal step each point of a refinement gets, with that step's
/// options.
#[derive(Debug, Clone)]
pub enum RefineNormalsStep {
    /// The grown plane normal ([`grown_plane_normal`]): the one plane the
    /// views agree on, fitted to the photographs view by view.
    GrownPlane(GrownPlaneNormalOptions),
    /// The pairwise-flow normal ([`pairwise_flow_normal`]): the plane on
    /// which the optical flow between pairs of the views agrees, at the
    /// largest support where it agrees. It computes a dense flow per pair
    /// per round, so it costs far more per point than the grown plane.
    PairwiseFlow(PairwiseFlowNormalOptions),
    /// The masked-plane normal
    /// ([`masked_plane_normal`](super::masked_plane_normal())): the grown
    /// plane normal, then the plane fitted to only the cells of a square three
    /// patch widths across that lie on it. It renders every chosen view once
    /// per round, so it costs several times the grown plane per point. Every
    /// point starts with no per-cell state
    /// ([`MaskedPlaneNormalOptions::warm_start`] is not read here): a state
    /// belongs to one patch, and no two points share one. In a value that
    /// holds a patch surface, each point it turns also gets the patch surface
    /// it measures: the plane read once more against every view, the patch
    /// turned to the surface's normal at its centre where the surface's slope
    /// there is significant against its noise, and the surface stored as
    /// the point's measured patch surface, or the point left unmeasured where
    /// it measures none ([`MaskedPlaneSurface`]). In a value that holds none,
    /// no surface is measured or stored. The default, at
    /// `MaskedPlaneNormalOptions::default()`.
    /// Boxed, being twice the size of the other steps' options.
    MaskedPlane(Box<MaskedPlaneNormalOptions>),
}

impl Default for RefineNormalsStep {
    fn default() -> Self {
        RefineNormalsStep::MaskedPlane(Box::default())
    }
}

impl RefineNormalsStep {
    /// The step with its options as a configured normal step, the form
    /// [`refine_normals_by`] takes.
    pub fn as_track_normal(&self) -> &dyn TrackNormal {
        match self {
            RefineNormalsStep::GrownPlane(options) => options,
            RefineNormalsStep::PairwiseFlow(options) => options,
            RefineNormalsStep::MaskedPlane(options) => &**options,
        }
    }

    /// Whether the step takes its settings, by the step's own check.
    ///
    /// # Errors
    ///
    /// The [`NormalError`] that check returns, naming the setting.
    pub fn check(&self) -> Result<(), NormalError> {
        self.as_track_normal().check()
    }
}

/// What the step that turned a point found, in that step's terms.
#[derive(Debug, Clone, Copy, PartialEq, sfmtool_params::Values)]
pub enum NormalTurned {
    /// The grown plane normal turned the patch to its plane.
    GrownPlane {
        /// How many views joined the plane.
        joined: usize,
        /// The plane's weakest `σ`, with each view counted once, is over
        /// [`GrownPlaneNormalOptions::low_confidence_sigma_deg`].
        low_confidence: bool,
        /// How well the views agree at the plane the step found
        /// ([`GrownPlaneSequence::agreement`](super::GrownPlaneSequence::agreement)):
        /// the mean robust grid ZNCC of the views that joined it or had their
        /// shift fitted at it, the reference not counted; `None` when none has
        /// a score.
        agreement: Option<f64>,
    },
    /// The pairwise-flow normal turned the patch
    /// ([`PairwiseFlowOutcome::Turned`] or [`PairwiseFlowOutcome::SinglePair`]).
    PairwiseFlow {
        /// The point has one pair, read with no agreement to test
        /// ([`PairwiseFlowOutcome::SinglePair`]).
        single_pair: bool,
        /// The radius the answer was read at, in patch half-extents; `None`
        /// where the step reported none.
        chosen_radius: Option<f64>,
        /// The answer's `σ` along its largest axis, degrees; `None` where the
        /// step reported none.
        sigma_deg: Option<f64>,
    },
    /// The masked-plane normal turned the patch: by its Grown Plane stage, its
    /// masked fit, or both.
    MaskedPlane {
        /// The Grown Plane stage turned the patch before the masked fit.
        grown_plane_turned: bool,
        /// How the masked fit ended.
        outcome: MaskedPlaneOutcome,
        /// The masked fit's rounds that fitted a tilt and stepped
        /// ([`MaskedPlaneFit::rounds`](super::MaskedPlaneFit::rounds)). With
        /// none, the answer is the Grown Plane stage's; a fit that stepped
        /// and then stopped with too few member cells or no reference view
        /// keeps where its steps left the plane.
        masked_rounds: u32,
        /// The member cells the last fitted round read; 0 with no fit.
        member_cells: usize,
        /// The masked fit's `σ` along its weakest direction, degrees; `None`
        /// with no fit.
        sigma_deg: Option<f64>,
        /// The patch surface it measured, in a value that holds patch
        /// surfaces; `None` in one that holds none, where no surface is
        /// measured.
        surface: Option<MaskedPlaneSurface>,
        /// The masked fit read the point by colour
        /// ([`MaskedPlaneFit::read_by_colour`](super::MaskedPlaneFit::read_by_colour)),
        /// which it does only under
        /// [`MaskedPlaneNormalOptions::colour_reading`](super::MaskedPlaneNormalOptions::colour_reading).
        read_by_colour: bool,
    },
    /// The grid-plane normal turned the patch to the plane through its
    /// cells ([`GridPlaneOutcome::Turned`]).
    GridPlane {
        /// Renders the loop made.
        iterations: u8,
        /// The windowed ZNCC of the plane it turned to; `None` where no
        /// render scored it.
        score_after: Option<f64>,
        /// The plane's predicted precision, degrees; `None` where the cells
        /// fixed no plane to predict it for.
        normal_precision_deg: Option<f64>,
    },
    /// The finite-difference normal turned the patch to the plane its
    /// pieces fit on.
    FiniteDifference {
        /// The fitted pieces fixed the whole normal; `false` where they fixed
        /// only the turn about one line.
        both_axes: bool,
        /// In a grid layout, the rms distance of the fitted centres from
        /// their plane, in the patch's half-lengths; `None` in a cross layout
        /// or where the centres fixed no plane.
        off_plane: Option<f64>,
    },
}

/// Why the step ran on a point and left its normal as it was.
#[derive(Debug, Clone, Copy, PartialEq, sfmtool_params::Values)]
pub enum NormalLeftUnchanged {
    /// No view joined the plane, or the reference-view rule found no
    /// reference ([`GrownPlaneOutcome::NoneJoined`]).
    NoneJoined,
    /// A view joined, but the turn is a large one on weak evidence
    /// ([`GrownPlaneOutcome::WeakTurn`]).
    WeakTurn {
        /// The turn the step would have made, degrees; `None` where the step
        /// reported none.
        turn_deg: Option<f64>,
        /// The joined views' mean robust grid ZNCC at the plane found and not
        /// turned to
        /// ([`GrownPlaneSequence::agreement`](super::GrownPlaneSequence::agreement)):
        /// how well they agree on that plane, not on the normal the point
        /// keeps; `None` when no view has a score.
        agreement: Option<f64>,
    },
    /// The pairwise-flow or grid-plane normal found too little evidence
    /// about the tilt ([`PairwiseFlowOutcome::Undetermined`],
    /// [`GridPlaneOutcome::Undetermined`]).
    Undetermined,
    /// The pairwise-flow normal's pairs are precise but disagree at every
    /// radius, or its answer is too far from the mean viewing direction
    /// ([`PairwiseFlowOutcome::Unstable`]); or the grid-plane normal's plane
    /// did not hold from one render to the next
    /// ([`GridPlaneOutcome::Unstable`]).
    Unstable,
    /// The masked-plane normal found no plane: its Grown Plane stage left the
    /// normal as it was, and its masked fit stopped before its first step,
    /// with too few member cells or no reference view
    /// ([`MaskedPlaneOutcome::TooFewCells`],
    /// [`MaskedPlaneOutcome::NoReference`]).
    NoMaskedFit,
}

/// What a refinement did to one point.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Values)]
pub enum RefineNormalsOutcome {
    /// The step turned the patch, and its record is the answer.
    Turned {
        /// The turn the patch was given, degrees: the tilt the step reached,
        /// which a view's tilt cap can stop short of the normal it found.
        turn_deg: f64,
        /// Whether the record agrees with the stored one column for column
        /// ([`PointRecord::agrees_with`]) and the stored reference is not a
        /// pick only the display render made, so the point was not rewritten.
        unchanged: bool,
        /// What the step found, in that step's terms.
        by: NormalTurned,
    },
    /// The step ran and left the normal as it was, so the point keeps every
    /// column it had, unless it held a measured patch surface that the step
    /// discarded ([`RefinedNormal::surface_discarded`]): it is then written
    /// unmeasured, in the patch frame it had, with the bitmap and readings of
    /// its flat square. Where no view joined there is no plane and no
    /// agreement; a large turn on weak evidence carries the agreement at the
    /// plane it found; the pairwise-flow and grid-plane normals' undetermined
    /// and unstable outcomes carry nothing.
    LeftUnchanged(NormalLeftUnchanged),
    /// The step refused the point, and it keeps every column it had.
    NotRefined(NormalError),
    /// The step turned the patch but rendered no bitmap, in a value that
    /// stores one per point, so there is no record to write and the point
    /// keeps every column it had.
    NoBitmap,
    /// The point is at infinity (`w = 0`), whose patch faces along its own
    /// bearing: it was skipped, and keeps every column it had.
    AtInfinity,
    /// The point is not in [`RefineNormalsOptions::point_indexes`]: the run
    /// did not look at it, and it keeps every column it had.
    NotAsked,
}

/// One point's status: its index, which the input and the returned value
/// share, and what the refinement did to it.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Values)]
pub struct RefinedNormal {
    /// The point's index in the reconstruction the run returned, which is also
    /// its index in the one [`refine_normals`] was handed.
    pub index: u32,
    /// What happened to it.
    pub outcome: RefineNormalsOutcome,
    /// Whether the run discarded a measured patch surface the point held: a
    /// step other than the masked-plane normal answered for it, turning its
    /// normal or leaving it as it was
    /// ([`NormalReport::surface_discarded`]), and the point was written
    /// unmeasured, its patch the flat square of its frame. `false` for every
    /// point the step refused, rendered no bitmap for, skipped or was not
    /// asked about, which keeps its surface with every other column.
    pub surface_discarded: bool,
}

/// What one refinement did, point by point.
///
/// [`Self::points`] is the record, and every count is read off it.
#[derive(Debug, Clone, PartialEq, Default, sfmtool_params::Values)]
pub struct RefineNormalsReport {
    /// One status per point of the value, in index order.
    pub points: Vec<RefinedNormal>,
    /// Whether the value's colour test decided the visibility bits of the
    /// surfaces the run measured: `None` for a run that measures none (a
    /// step other than the masked-plane normal, or a value that holds no
    /// patch surface). [`MaskedPlaneColourTest::PhotographsMissing`] says
    /// every point's bits were decided by cell shift because the views
    /// lacked the photograph of an image some point observes.
    pub colour_test: Option<MaskedPlaneColourTest>,
}

impl RefineNormalsReport {
    /// The status of the point at `index`, or `None` past the last point.
    pub fn point(&self, index: u32) -> Option<&RefinedNormal> {
        self.points.get(index as usize)
    }

    /// Points the step ran on or tried to: every status but
    /// [`RefineNormalsOutcome::AtInfinity`] and
    /// [`RefineNormalsOutcome::NotAsked`].
    pub fn read(&self) -> usize {
        self.count(|o| {
            !matches!(
                o,
                RefineNormalsOutcome::AtInfinity | RefineNormalsOutcome::NotAsked
            )
        })
    }

    /// Points turned: [`RefineNormalsOutcome::Turned`], unchanged ones
    /// included.
    pub fn turned(&self) -> usize {
        self.count(|o| matches!(o, RefineNormalsOutcome::Turned { .. }))
    }

    /// Of the turned points, the ones whose record agrees with the stored
    /// one, which were not rewritten.
    pub fn unchanged(&self) -> usize {
        self.count(|o| {
            matches!(
                o,
                RefineNormalsOutcome::Turned {
                    unchanged: true,
                    ..
                }
            )
        })
    }

    /// Of the turned points, the ones whose plane the grown plane normal
    /// found with low confidence.
    pub fn low_confidence(&self) -> usize {
        self.count(|o| {
            matches!(
                o,
                RefineNormalsOutcome::Turned {
                    by: NormalTurned::GrownPlane {
                        low_confidence: true,
                        ..
                    },
                    ..
                }
            )
        })
    }

    /// Of the turned points, the ones the pairwise-flow normal read as a
    /// single pair.
    pub fn single_pair(&self) -> usize {
        self.count(|o| {
            matches!(
                o,
                RefineNormalsOutcome::Turned {
                    by: NormalTurned::PairwiseFlow {
                        single_pair: true,
                        ..
                    },
                    ..
                }
            )
        })
    }

    /// Of the turned points, the ones the masked-plane normal's masked fit
    /// took no step on, so that the answer is its Grown Plane stage's.
    pub fn grown_plane_only(&self) -> usize {
        self.count(|o| {
            matches!(
                o,
                RefineNormalsOutcome::Turned {
                    by: NormalTurned::MaskedPlane {
                        masked_rounds: 0,
                        ..
                    },
                    ..
                }
            )
        })
    }

    /// Points the step left as they were because no view joined.
    pub fn none_joined(&self) -> usize {
        self.count(|o| {
            matches!(
                o,
                RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::NoneJoined)
            )
        })
    }

    /// Points the step left as they were because the turn was a large one on
    /// weak evidence.
    pub fn weak_turn(&self) -> usize {
        self.count(|o| {
            matches!(
                o,
                RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::WeakTurn { .. })
            )
        })
    }

    /// Points the pairwise-flow or grid-plane normal left as they were
    /// because the photographs carry too little evidence about the tilt.
    pub fn undetermined(&self) -> usize {
        self.count(|o| {
            matches!(
                o,
                RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::Undetermined)
            )
        })
    }

    /// Points the pairwise-flow normal left as they were because its pairs
    /// disagree at every radius or its answer is too far from the mean
    /// viewing direction, or the grid-plane normal because its plane did not
    /// hold from one render to the next.
    pub fn unstable(&self) -> usize {
        self.count(|o| {
            matches!(
                o,
                RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::Unstable)
            )
        })
    }

    /// Of the turned points, the ones the masked-plane normal gave a measured
    /// patch surface.
    pub fn measured_surfaces(&self) -> usize {
        self.count(|o| {
            matches!(
                o,
                RefineNormalsOutcome::Turned {
                    by: NormalTurned::MaskedPlane {
                        surface: Some(MaskedPlaneSurface::Measured { .. }),
                        ..
                    },
                    ..
                }
            )
        })
    }

    /// Points whose measured patch surface the run discarded
    /// ([`RefinedNormal::surface_discarded`]), turned or left unchanged.
    pub fn discarded_surfaces(&self) -> usize {
        self.points.iter().filter(|p| p.surface_discarded).count()
    }

    /// Points the masked-plane normal left as they were because neither its
    /// Grown Plane stage nor its masked fit found a plane.
    pub fn no_masked_fit(&self) -> usize {
        self.count(|o| {
            matches!(
                o,
                RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::NoMaskedFit)
            )
        })
    }

    /// Points kept as they were because the step refused them
    /// ([`RefineNormalsOutcome::NotRefined`]) or rendered them no bitmap
    /// ([`RefineNormalsOutcome::NoBitmap`]).
    pub fn kept(&self) -> usize {
        self.count(|o| {
            matches!(
                o,
                RefineNormalsOutcome::NotRefined(_) | RefineNormalsOutcome::NoBitmap
            )
        })
    }

    /// Points at infinity, which the run skipped.
    pub fn at_infinity(&self) -> usize {
        self.count(|o| matches!(o, RefineNormalsOutcome::AtInfinity))
    }

    /// Points left out of [`RefineNormalsOptions::point_indexes`], which the
    /// run did not look at.
    pub fn not_asked(&self) -> usize {
        self.count(|o| matches!(o, RefineNormalsOutcome::NotAsked))
    }

    /// Points the step refused with an error `is` accepts, such as
    /// `|e| matches!(e, NormalError::TooFewObservations(_))`.
    pub fn with_error(&self, is: impl Fn(&NormalError) -> bool) -> usize {
        self.count(|o| matches!(o, RefineNormalsOutcome::NotRefined(e) if is(e)))
    }

    /// The median turn of the turned points, degrees; `None` where none was
    /// turned.
    pub fn median_turn_deg(&self) -> Option<f64> {
        let mut turns: Vec<f64> = self
            .points
            .iter()
            .filter_map(|p| match p.outcome {
                RefineNormalsOutcome::Turned { turn_deg, .. } => Some(turn_deg),
                _ => None,
            })
            .collect();
        (!turns.is_empty()).then(|| median_in_place(&mut turns))
    }

    /// The mean agreement of the points the grown plane normal turned, a
    /// point with no agreement left out; `None` where no turned point has one. A point
    /// left unchanged on a large turn on weak evidence does not count: its
    /// agreement is at a plane the run did not write. The pairwise-flow
    /// normal scores no agreement, so a run of it has none.
    pub fn mean_agreement(&self) -> Option<f64> {
        let (sum, n) = self
            .points
            .iter()
            .filter_map(|p| match p.outcome {
                RefineNormalsOutcome::Turned {
                    by: NormalTurned::GrownPlane { agreement, .. },
                    ..
                } => agreement,
                _ => None,
            })
            .fold((0.0, 0usize), |(sum, n), z| (sum + z, n + 1));
        (n > 0).then(|| sum / n as f64)
    }

    /// How many statuses `keep` accepts.
    fn count(&self, keep: impl Fn(&RefineNormalsOutcome) -> bool) -> usize {
        self.points.iter().filter(|p| keep(&p.outcome)).count()
    }
}

/// Why a refinement produced nothing. Each refusal is read before the copy is
/// taken, so the run writes nothing.
#[derive(Debug, Clone, PartialEq)]
pub enum RefineNormalsError {
    /// The value's observations are `.sift` feature indexes (a `sift_files`
    /// value), and a written keypoint is not a feature, so a refinement, like
    /// a commit ([`CommitError::NotEmbeddedPatches`]), needs an
    /// `embedded_patches` value.
    NoKeypoints,
    /// The points carry no patch frame for the step to turn.
    NoPatchFrames,
    /// No image of the value carries a pose.
    NoPosedImage,
    /// Fewer decoded views were supplied than the value has images.
    ViewsMissing {
        /// How many were supplied.
        got: usize,
        /// How many the value holds.
        expected: usize,
    },
    /// An observation names an image the value does not hold, which only
    /// Rust code that writes `point_set.tracks` directly can hand in
    /// ([`RefitPointsError::ImageOutOfRange`]).
    ImageOutOfRange {
        /// The point whose track names it.
        point: u32,
        /// The index named.
        image: u32,
        /// How many images the value holds.
        image_count: usize,
    },
    /// A setting of the step is outside what the step takes: the refusal of
    /// the step's own check ([`TrackNormal::check`]), such as
    /// [`NormalError::BadGrownPlaneOption`].
    BadOption(NormalError),
    /// One point's step would hold more memory than a run may give it
    /// ([`MAX_POINT_WORKING_BYTES`]) at the step's settings and the value's
    /// patch resolution, so the run is refused before any memory is asked for.
    TooLarge {
        /// What most of the bytes follow: the setting to make smaller, or the
        /// value's stored patch bitmaps.
        cause: WorkingCause,
        /// The bytes one point's step may need.
        bytes: u64,
        /// The bytes it may hold.
        budget: u64,
    },
    /// [`RefineNormalsOptions::point_indexes`] names a point the value does
    /// not hold.
    PointOutOfRange {
        /// The index named.
        point: u32,
        /// How many points the value holds.
        point_count: usize,
    },
    /// A photograph could not be read, so nothing was written.
    Photograph(PhotographReadError),
    /// The caller asked the run to stop, so nothing was written.
    Cancelled,
}

impl std::fmt::Display for RefineNormalsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RefineNormalsError::NoKeypoints => write!(
                f,
                "refining the normals needs an embedded_patches reconstruction; this one's \
                 observations are .sift features, so convert it to embedded patches first"
            ),
            RefineNormalsError::NoPatchFrames => {
                write!(f, "the points carry no patch frame for the step to turn")
            }
            RefineNormalsError::NoPosedImage => {
                write!(f, "no image of this reconstruction carries a pose")
            }
            RefineNormalsError::ViewsMissing { got, expected } => write!(
                f,
                "{got} decoded views were supplied and the reconstruction has {expected} images"
            ),
            RefineNormalsError::ImageOutOfRange {
                point,
                image,
                image_count,
            } => write!(
                f,
                "point {point}'s track names image {image}, and the reconstruction has \
                 {image_count} images"
            ),
            RefineNormalsError::BadOption(e) => write!(f, "{e}"),
            RefineNormalsError::TooLarge {
                cause,
                bytes,
                budget,
            } => {
                let gib = |bytes: u64| bytes as f64 / f64::from(1 << 30);
                match cause {
                    WorkingCause::Setting(key) => write!(f, "`{key}` is too large")?,
                    WorkingCause::StoredBitmaps { resolution, .. } => write!(
                        f,
                        "the reconstruction's stored patch bitmaps, {resolution} samples a \
                         side, are too large for this step"
                    )?,
                }
                write!(
                    f,
                    ": one point's step could hold {:.1} GiB of memory, and may hold {:.1} GiB",
                    gib(*bytes),
                    gib(*budget)
                )?;
                match cause {
                    WorkingCause::StoredBitmaps {
                        instead: Some(key), ..
                    } => write!(f, "; `{key}` sets a smaller grid in place of theirs"),
                    _ => Ok(()),
                }
            }
            RefineNormalsError::PointOutOfRange { point, point_count } => write!(
                f,
                "point {point} was asked for, and the reconstruction has {point_count} points"
            ),
            RefineNormalsError::Photograph(e) => write!(
                f,
                "a photograph could not be read, so nothing was written: {e}"
            ),
            RefineNormalsError::Cancelled => write!(
                f,
                "the refinement was asked to stop before it had an answer, so nothing was \
                 written"
            ),
        }
    }
}

impl std::error::Error for RefineNormalsError {}

impl From<Cancelled> for RefineNormalsError {
    fn from(_: Cancelled) -> Self {
        RefineNormalsError::Cancelled
    }
}

/// A cancelled read is the run's own [`RefineNormalsError::Cancelled`].
impl From<PhotographReadError> for RefineNormalsError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => RefineNormalsError::Cancelled,
            e => RefineNormalsError::Photograph(e),
        }
    }
}

/// The whole-run refusals both runs share, from the refit's check, in this
/// run's own type.
impl From<RefitPointsError> for RefineNormalsError {
    fn from(e: RefitPointsError) -> Self {
        match e {
            RefitPointsError::NoKeypoints => RefineNormalsError::NoKeypoints,
            RefitPointsError::NoPatchFrames => RefineNormalsError::NoPatchFrames,
            RefitPointsError::NoPosedImage => RefineNormalsError::NoPosedImage,
            RefitPointsError::ViewsMissing { got, expected } => {
                RefineNormalsError::ViewsMissing { got, expected }
            }
            RefitPointsError::ImageOutOfRange {
                point,
                image,
                image_count,
            } => RefineNormalsError::ImageOutOfRange {
                point,
                image,
                image_count,
            },
            RefitPointsError::Photograph(e) => RefineNormalsError::Photograph(e),
            RefitPointsError::Cancelled => RefineNormalsError::Cancelled,
            // The refit's check reads no noise level.
            RefitPointsError::NoNoiseLevel(why) => {
                unreachable!("the precondition check measures no noise level: {why}")
            }
        }
    }
}

/// Turn every finite point of `recon`, or every finite point of
/// [`RefineNormalsOptions::point_indexes`], to its masked-plane normal, or to
/// its grown-plane or pairwise-flow normal where
/// [`RefineNormalsOptions::step`] asks for it, and hand back a copy of `recon` that holds the answers.
///
/// For each point this runs the steps the bench runs when a person puts the
/// point on the bench, presses *Masked Plane Normal* and presses *Commit*, with
/// every observation `in` and pinned: [`track_of_point`], the step of
/// [`RefineNormalsOptions::step`]
/// ([`masked_plane_normal`](super::masked_plane_normal()) by default, which
/// runs the grown-plane normal, then fits the plane to only the cells of a
/// wider square that lie on it, turns the patch to it, renders the bitmap
/// again and reads the track back, or [`grown_plane_normal`] or
/// [`pairwise_flow_normal`]), and the
/// record a commit would build from the turned track. The point's centre
/// does not move. No index moves: the returned value has the input's points
/// at the input's indexes, each track keeps its images and its length, and
/// [`RefineNormalsReport::points`] holds one status per point.
///
/// `images` is one [`ProjectedImage`] per image of `recon`, indexed by image
/// index, as [`grown_plane_normal`] takes them. Reading the photographs is
/// the caller's.
///
/// **No keypoint moves.** The step turns each patch about its centre and
/// keeps every keypoint it was given, so the run changes a point's patch
/// frame and what follows from it (its bitmap, the bitmap's reference
/// observation and colour, its observations' readings and blur-matched
/// scores), and a second run starts from the same keypoints as the first. A
/// caller who wants the keypoints
/// relocalized against the turned patches runs
/// [`refit_points`](super::refit_points()) afterwards.
///
/// **Every finite point asked for is refined, held and ranged ones
/// included**, and keeps its constraint: the step moves no centre, so a held
/// coordinate and a ranged distance still describe the point written.
///
/// **A point not asked for is not looked at**
/// ([`RefineNormalsOutcome::NotAsked`]) and keeps every column it had. A
/// point asked for gets the answer a run over every point gives it, since no
/// point's step reads another point's answer.
///
/// **A point at infinity is skipped** ([`RefineNormalsOutcome::AtInfinity`]):
/// its patch faces along its own bearing, and the step refuses it. Nothing
/// here divides by `w`.
///
/// **In a value that holds patch surfaces, the masked-plane normal measures
/// each turned point's patch surface.** A point it turns holds the surface it
/// measured, as a measured patch surface in the frame it was turned to, or,
/// where it measured none ([`MaskedPlaneSurface`]), is unmeasured with the
/// default rows, whatever it held before. In a value that holds no patch
/// surface it measures none and gives the value none: the patch is turned to
/// the masked-plane normal's answer, as the bench's step turns it. The other
/// steps measure no surface, so wherever they answer, a measured point is
/// written unmeasured, its patch the flat square of the frame they answer
/// with, and its bitmap and readings are rendered and read again on that
/// square ([`RefinedNormal::surface_discarded`]). This holds also where the
/// answer leaves the normal as it was. An unmeasured point stays unmeasured.
///
/// **A point the step leaves unchanged or refuses keeps every column it had**
/// ([`RefineNormalsOutcome::LeftUnchanged`], [`RefineNormalsOutcome::NotRefined`]),
/// the grown plane normal leaving it where no view joined or the turn is
/// large on weak evidence, the pairwise-flow normal where the normal is
/// undetermined or unstable, and the masked-plane normal where neither of its
/// stages found a plane, and so does a point the step renders no bitmap
/// for in a value that stores one per point
/// ([`RefineNormalsOutcome::NoBitmap`]). The one exception is a measured
/// point the grown-plane or pairwise-flow normal leaves unchanged, whose
/// surface is discarded as above. A point whose record
/// agrees with the stored one is not rewritten, unless its stored reference
/// is a pick only the display render made.
///
/// **The answer is the same for any thread count.** Every point is refined
/// against the value the run was handed, in parallel over the rayon pool in
/// the bulk kernels' point order (`BulkPointOrder`: by reference image, then
/// by the reference keypoint's row and column), and the records are written
/// at the end, at their points' indexes. Each step is called with a
/// [`Progress`] that carries the run's cancel flag and reports nothing; where
/// `progress` is detailed, the steps' phases are instead summed by stage over
/// the points and sent under `refine normals` after the loop, as wall times
/// summed over the worker threads, and the phases of the renders that write
/// the points back are summed the same way and sent under `write back`.
///
/// `progress` names the stages (`refine normals`, which counts the points
/// about every hundredth of the way, the counts never decreasing whichever
/// worker reaches a step first, and `write back`) and is how the run is asked
/// to stop. The flag is read in
/// front of each stage and of each point's step, and by the step itself; a
/// cancelled run returns [`RefineNormalsError::Cancelled`] and writes
/// nothing.
///
/// # Example
///
/// ```no_run
/// use sfmtool_core::bench::{refine_normals, RefineNormalsOptions};
/// use sfmtool_core::progress::Progress;
/// # fn run(
/// #     recon: &sfmtool_core::SfmrReconstruction,
/// #     views: &[sfmtool_core::patch::normal_refine::ProjectedImage<'_>],
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// let (next, report) = refine_normals(
///     recon,
///     views,
///     &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
///     &RefineNormalsOptions::default(),
///     &Progress::none(),
/// )?;
/// println!(
///     "{} of {} finite points turned, {} at infinity skipped",
///     report.turned(),
///     report.read(),
///     report.at_infinity(),
/// );
/// # let _ = next;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// [`RefineNormalsError`] states which precondition of the whole run did not
/// hold, that a point asked for is not in it, or that the run was cancelled.
pub fn refine_normals(
    recon: &SfmrReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &RefineNormalsOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, RefineNormalsReport), RefineNormalsError> {
    refine_normals_by(
        recon,
        images,
        pool,
        options.step.as_track_normal(),
        options.point_indexes.as_deref(),
        progress,
    )
}

/// [`refine_normals`] with any configured normal step: `step` is the step
/// each point gets, with its settings, one of the five bench normal steps,
/// and `point_indexes` the points to refine, as
/// [`RefineNormalsOptions::point_indexes`] lists them (`None` for every
/// finite point). [`refine_normals`] is this call with its options' step.
///
/// A step that measures patch surfaces
/// ([`TrackNormal::measures_patch_surfaces`], the masked-plane normal)
/// measures them as [`refine_normals`] says; every other step leaves a
/// measured point unmeasured wherever it answers. The grid-plane normal
/// leaves a point as it was where it ends undetermined or unstable
/// ([`NormalLeftUnchanged::Undetermined`],
/// [`NormalLeftUnchanged::Unstable`]), and the finite-difference normal
/// either turns a point or refuses it.
///
/// # Example
///
/// ```no_run
/// use sfmtool_core::bench::{refine_normals_by, GridPlaneNormalOptions};
/// use sfmtool_core::progress::Progress;
/// # fn run(
/// #     recon: &sfmtool_core::SfmrReconstruction,
/// #     views: &[sfmtool_core::patch::normal_refine::ProjectedImage<'_>],
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// let (next, report) = refine_normals_by(
///     recon,
///     views,
///     &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
///     &GridPlaneNormalOptions::default(),
///     Some(&[0, 5, 9]),
///     &Progress::none(),
/// )?;
/// # let _ = (next, report);
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// As [`refine_normals`].
pub fn refine_normals_by(
    recon: &SfmrReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    step: &dyn TrackNormal,
    point_indexes: Option<&[u32]>,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, RefineNormalsReport), RefineNormalsError> {
    let order = BulkPointOrder::of_all_points(&recon.point_set);
    run_in(recon, images, pool, step, point_indexes, &order, progress)
}

/// [`refine_normals`] taking the points in `order`, whose positions are point
/// indexes; a test passes the order of the indexes, which is the order the
/// run took before it took the bulk kernels'.
#[cfg(test)]
pub(super) fn refine_normals_in(
    recon: &SfmrReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &RefineNormalsOptions,
    order: &BulkPointOrder,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, RefineNormalsReport), RefineNormalsError> {
    run_in(
        recon,
        images,
        pool,
        options.step.as_track_normal(),
        options.point_indexes.as_deref(),
        order,
        progress,
    )
}

/// [`refine_normals_by`] taking the points in `order`.
fn run_in(
    recon: &SfmrReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    step: &dyn TrackNormal,
    point_indexes: Option<&[u32]>,
    order: &BulkPointOrder,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, RefineNormalsReport), RefineNormalsError> {
    progress.check_cancel()?;
    check_preconditions(recon, images)?;
    step.check_for_run()
        .map_err(RefineNormalsError::BadOption)?;
    let point_count = recon.point_count();
    let asked = asked_points(point_indexes, point_count)?;
    // How many points the run works on at once, from what one of them holds.
    let offsets = &recon.point_set.observation_offsets;
    let memory = step.working_memory(WorkingSizes {
        stored_resolution: stored_patch_resolution(recon),
        surface_resolution: (recon.point_set.patch_surface())
            .map(|s| u32::try_from(s.resolution).unwrap_or(u32::MAX)),
        channels: (images.iter().map(|i| i.source.channels() as usize))
            .max()
            .unwrap_or(0),
        views: (offsets.windows(2).map(|w| w[1] - w[0])).max().unwrap_or(0),
    });
    if !memory.fits() {
        return Err(RefineNormalsError::TooLarge {
            bytes: memory.one_point(),
            cause: memory.cause,
            budget: MAX_POINT_WORKING_BYTES,
        });
    }
    let at_once = memory.points_at_once(rayon::current_num_threads());
    // The copy the write needs, wrapped once for every point's steps.
    let edited = EditedReconstruction::new(Arc::new(recon.clone_for_edit()));
    // The masked-plane normal judges a calibrated image's views by colour
    // where it measures surfaces, and under its colour reading reads a point
    // by colour where the colour test judges its views. The colour test is
    // the value's, read here once before the points, which then all find it
    // read. The report says how the bits were decided, so it holds the
    // answer only where surfaces are measured.
    let measures_surfaces =
        step.measures_patch_surfaces() && recon.point_set.patch_surface().is_some();
    let colour_reading = step.colour_reading();
    let (colour_test, p_refine, p_write) = if measures_surfaces || colour_reading {
        // The stage is opened only where the call reads the photographs.
        let (p_colour, p_refine, p_write) = if edited.base_colour_test_is_unread() {
            let [p_colour, p_refine, p_write] = progress.split([0.03, 0.92, 0.05]);
            (Some(p_colour), p_refine, p_write)
        } else {
            let [p_refine, p_write] = progress.split([0.95, 0.05]);
            (None, p_refine, p_write)
        };
        let phase = p_colour.as_ref().map(|p| p.phase("colour test"));
        let answer = edited.base_colour_test(images, pool, phase.as_deref().unwrap_or(progress));
        drop(phase);
        let colour_test = match answer {
            Ok(answer) => MaskedPlaneColourTest::of_answer(&answer),
            Err(BaseColourTestError::Cancelled) => return Err(RefineNormalsError::Cancelled),
            Err(BaseColourTestError::Photograph(e)) => return Err(e.into()),
            Err(BaseColourTestError::ViewsMissing { got, expected }) => {
                return Err(RefineNormalsError::ViewsMissing { got, expected })
            }
        };
        (measures_surfaces.then_some(colour_test), p_refine, p_write)
    } else {
        let [p_refine, p_write] = progress.split([0.95, 0.05]);
        (None, p_refine, p_write)
    };
    let total = asked
        .as_ref()
        .map_or(point_count, |a| a.iter().filter(|&&x| x).count());
    // Each point's step reads the run's cancel flag, and what it reports is
    // dropped: per-point phases from a parallel loop are not reported. A
    // detailed run sums them by stage instead, and reports the sums.
    let step_progress = p_refine.silenced();
    let totals = progress.is_detailed().then(StageTotals::default);
    let failure = ReadFailure::default();
    // Patch surfaces are a mode of the value: measured only where it holds
    // them, at their resolution.
    let resolution = recon.point_set.patch_surface().map(|s| s.resolution);
    let refined: Option<Vec<(RefinedNormal, Option<Write>)>> = {
        let mut phase = p_refine.phase("refine normals");
        let counter = PatchCounter::new(total, "points", &phase);
        let refined: Option<Vec<_>> = map_at_most(at_once, order.positions(), |&p| {
            if asked.as_ref().is_some_and(|a| !a[p]) {
                let status = RefinedNormal {
                    index: p as u32,
                    outcome: RefineNormalsOutcome::NotAsked,
                    surface_discarded: false,
                };
                return Some((status, None));
            }
            if phase.is_cancelled() {
                return None;
            }
            let run = |step_progress: &Progress<'_>| {
                refine_one(
                    &edited,
                    images,
                    pool,
                    &failure,
                    p as u32,
                    step,
                    step_progress,
                )
            };
            let answer = match &totals {
                None => run(&step_progress),
                Some(totals) => {
                    let stages = PointStages::default();
                    let tap = |event: Event<'_>| stages.record(event);
                    let answer = run(&phase.tapped(&tap));
                    totals.add(stages);
                    answer
                }
            }?;
            counter.finished();
            Some(answer)
        });
        if at_once < rayon::current_num_threads() {
            progress_note!(
                phase,
                "{total} points, at most {at_once} at once, since each may hold {} MiB",
                memory.per_point >> 20
            );
        } else {
            progress_note!(phase, "{total} points");
        }
        if let Some(totals) = totals {
            totals.report(&phase);
        }
        refined.map(|in_order| order.restore(in_order))
    };
    // A point whose reads failed stops the run as a cancel does, and the
    // failure is the run's answer.
    failure.check()?;
    let refined = refined.ok_or(RefineNormalsError::Cancelled)?;
    progress.check_cancel()?;

    let base = Arc::clone(&edited.base);
    drop(edited);
    let mut out = Arc::unwrap_or_clone(base);
    let mut points = Vec::with_capacity(refined.len());
    {
        let phase = p_write.phase("write back");
        // The calls below render and read each written point's views in
        // parallel loops, a detail phase for each render. A detailed run
        // sums those by stage, as it does the points' steps', and reports the
        // sums under `write back`; every other event goes on as it is.
        let stages = phase.is_detailed().then(PointStages::default);
        let tap = |event: Event<'_>| match (&stages, event) {
            (Some(stages), Event::Enter { .. } | Event::Leave { .. }) => stages.record(event),
            _ => phase.forward(event),
        };
        let write_progress = phase.tapped(&tap);
        let progress = &write_progress;
        let mut writes = Vec::new();
        let mut surfaces = Vec::new();
        let mut flattened = Vec::new();
        for (status, write) in refined {
            if let Some(Write { record, surface }) = write {
                writes.push((status.index as usize, record));
                if let Some(surface) = surface {
                    surfaces.push((status.index as usize, surface));
                }
                if status.surface_discarded {
                    flattened.push(status.index);
                }
            }
            points.push(status);
        }
        let written: Vec<usize> = writes.iter().map(|(p, _)| *p).collect();
        write_in_place(&mut out, writes);
        // A turned point's measured surface is read again from its new frame,
        // or the patch left unmeasured where too little of it is left; a point
        // the run left as it was keeps its rows.
        out.point_set.carry_patch_surface_in_place(
            &recon.point_set,
            crate::reconstruction::PatchFrameEdit::Compared,
            progress,
        )?;
        // A point the step measured holds the surface it measured, or none.
        write_surfaces(&mut out.point_set, surfaces);
        // The step rendered and read each point through the surface its
        // turned track carried, which is the surface the carry or the step's
        // surface leaves. Rendered and read again here, a written point left
        // measured gets the same bitmap, and its readings as every other
        // writer reads them: the whole tile's ellipse from the whole tile's
        // sums, where the evaluation adds its nine cells' sums.
        crate::patch::observation_reading::follow_measured_surfaces(
            &mut out,
            &written,
            images,
            pool,
            step.fit().refine.sampler,
            progress,
        )?;
        // A point whose measured surface the step discarded was read on its
        // flat square by the step's evaluation; rendered and read again here,
        // its bitmap and readings are those every writer gives an unmeasured
        // point.
        crate::patch::observation_reading::render_and_read_again(
            &mut out,
            flattened,
            images,
            pool,
            step.fit().refine.sampler,
            progress,
        )?;
        if let Some(stages) = stages {
            let totals = StageTotals::default();
            totals.add(stages);
            totals.report_as(
                &phase,
                format_args!("the wall times of writing the points back, summed"),
            );
        }
    }
    let report = RefineNormalsReport {
        points,
        colour_test,
    };
    // Only a run that measures surfaces says how many it measured, and only
    // one that discarded surfaces says how many it discarded.
    let measured = match (step.measures_patch_surfaces(), resolution) {
        (true, Some(_)) => format!(
            ", {} with a measured patch surface",
            report.measured_surfaces()
        ),
        _ => String::new(),
    };
    let discarded = match report.discarded_surfaces() {
        0 => String::new(),
        1 => ", 1 measured patch surface discarded".to_string(),
        n => format!(", {n} measured patch surfaces discarded"),
    };
    progress_info!(
        progress,
        "{} of {} finite points turned{measured}{discarded}, {} unchanged, {} left as they \
         were, {} at infinity",
        report.turned(),
        report.read(),
        report.none_joined()
            + report.weak_turn()
            + report.undetermined()
            + report.unstable()
            + report.no_masked_fit(),
        report.kept(),
        report.at_infinity()
    );
    Ok((out, report))
}

/// Which points the run refines, one flag per point; `None` for every point.
/// A point listed twice is flagged once.
fn asked_points(
    point_indexes: Option<&[u32]>,
    point_count: usize,
) -> Result<Option<Vec<bool>>, RefineNormalsError> {
    let Some(indexes) = point_indexes else {
        return Ok(None);
    };
    let mut asked = vec![false; point_count];
    for &point in indexes {
        let flag = asked
            .get_mut(point as usize)
            .ok_or(RefineNormalsError::PointOutOfRange { point, point_count })?;
        *flag = true;
    }
    Ok(Some(asked))
}

/// What the masked-plane normal's report says it did to a point: a turn,
/// by its Grown Plane stage, its masked fit or both, or
/// [`NormalLeftUnchanged::NoMaskedFit`] where neither moved the plane.
///
/// The masked fit stops with too few member cells or no reference view in
/// any round, after steps that have already turned the plane as well as
/// before the first, so whether it fitted is read from the rounds that
/// stepped, not from how it stopped.
pub(super) fn masked_plane_turned(
    fit: &MaskedPlaneFit,
    surface: Option<MaskedPlaneSurface>,
) -> Result<NormalTurned, NormalLeftUnchanged> {
    let grown_plane_turned = fit.grown_plane.as_ref().is_some_and(|g| g.turned());
    if !grown_plane_turned && fit.rounds == 0 {
        return Err(NormalLeftUnchanged::NoMaskedFit);
    }
    Ok(NormalTurned::MaskedPlane {
        grown_plane_turned,
        outcome: fit.outcome,
        masked_rounds: fit.rounds,
        member_cells: fit.member_cells,
        sigma_deg: fit.sigma_weak_deg,
        surface,
        read_by_colour: fit.read_by_colour,
    })
}

/// What a turned point writes: its record and, for the masked-plane normal
/// in a value that holds patch surfaces, the patch surface its turned track
/// carries, measured or unmeasured. `None` leaves the point's surface to the
/// rule every edit follows.
struct Write {
    record: PointRecord,
    surface: Option<TrackPatchSurface>,
}

/// Store in `set`, whose points and frames are final, the patch surface each
/// point of `surfaces` was given: its rows carried into the point's stored
/// frame ([`TrackPatchSurface::in_frame`]), with their status, and each
/// observation's bits ([`TrackPatchSurface::visibility_row`]). A set with no
/// patch surface, or one at another resolution, is left as it was.
pub(super) fn write_surfaces(set: &mut PointSet, surfaces: Vec<(usize, TrackPatchSurface)>) {
    let rows: Vec<(usize, TrackPatchSurface)> = surfaces
        .into_iter()
        .filter_map(|(p, surface)| Some((p, surface.in_frame(&set.stored_patch_frame(p)?))))
        .collect();
    let Some(columns) = set.patch_surface.as_mut() else {
        return;
    };
    let columns = Arc::make_mut(columns);
    let r = columns.resolution;
    for (p, rows) in rows {
        if rows.resolution != r {
            continue;
        }
        columns.status[p] = rows.status.code();
        for (i, &code) in rows.height_codes_y_x.iter().enumerate() {
            columns.height_codes_y_x[[p, i / r, i % r]] = code;
        }
        for k in set.observation_offsets[p]..set.observation_offsets[p + 1] {
            let row = rows.visibility_row(set.tracks[k].image_index);
            columns
                .visibility_y_x_bits
                .row_mut(k)
                .assign(&ndarray::ArrayView1::from(&row[..]));
        }
    }
}

/// One point's refinement: its status, and what to write where it changed;
/// `None` where the run was cancelled during the point's step, or where the
/// step could not read a photograph, which it keeps in `failure`. The
/// masked-plane normal measures the patch surface in a value that holds
/// patch surfaces.
fn refine_one(
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    failure: &ReadFailure,
    index: u32,
    step: &dyn TrackNormal,
    progress: &Progress<'_>,
) -> Option<(RefinedNormal, Option<Write>)> {
    let status = |outcome| RefinedNormal {
        index,
        outcome,
        surface_discarded: false,
    };
    let stored = stored_in_record_order(
        edited
            .point(index)
            .expect("every row of a value with no overlay is a live point")
            .to_record(),
    );
    if stored.point.is_at_infinity() {
        return Some((status(RefineNormalsOutcome::AtInfinity), None));
    }
    let track =
        track_of_point(edited, index, None).expect("every row of the value is a live point");
    // The masked-plane normal's `run` starts every point with no per-cell
    // state, which belongs to one patch.
    let answer: Result<(_, NormalReport), NormalError> =
        step.run(&track, edited, images, pool, progress);
    let (turned, report) = match answer {
        Ok(answer) => answer,
        Err(NormalError::Cancelled) => return None,
        Err(NormalError::Photograph(e)) => {
            failure.keep(e);
            return None;
        }
        Err(e) => return Some((status(RefineNormalsOutcome::NotRefined(e)), None)),
    };
    let by: Result<NormalTurned, NormalLeftUnchanged> = match &report.estimate {
        NormalEstimate::GrownPlane(sequence) => match sequence.outcome {
            GrownPlaneOutcome::NoneJoined => Err(NormalLeftUnchanged::NoneJoined),
            GrownPlaneOutcome::WeakTurn => Err(NormalLeftUnchanged::WeakTurn {
                turn_deg: sequence.turn_deg,
                agreement: sequence.agreement(),
            }),
            GrownPlaneOutcome::Turned => Ok(NormalTurned::GrownPlane {
                joined: sequence.joined(),
                low_confidence: sequence.precision.is_some_and(|p| p.low_confidence),
                agreement: sequence.agreement(),
            }),
        },
        NormalEstimate::PairwiseFlow(rounds) => match rounds.outcome {
            PairwiseFlowOutcome::Undetermined => Err(NormalLeftUnchanged::Undetermined),
            PairwiseFlowOutcome::Unstable => Err(NormalLeftUnchanged::Unstable),
            PairwiseFlowOutcome::Turned | PairwiseFlowOutcome::SinglePair => {
                Ok(NormalTurned::PairwiseFlow {
                    single_pair: rounds.outcome == PairwiseFlowOutcome::SinglePair,
                    chosen_radius: rounds.chosen_radius,
                    sigma_deg: rounds.sigma_deg,
                })
            }
        },
        NormalEstimate::MaskedPlane(fit) => masked_plane_turned(fit, fit.surface),
        NormalEstimate::GridPlaneCells(cells) => match cells.outcome {
            GridPlaneOutcome::Undetermined => Err(NormalLeftUnchanged::Undetermined),
            GridPlaneOutcome::Unstable => Err(NormalLeftUnchanged::Unstable),
            GridPlaneOutcome::Turned => Ok(NormalTurned::GridPlane {
                iterations: cells.iterations,
                score_after: cells.score_after,
                normal_precision_deg: cells.normal_precision_deg,
            }),
        },
        &NormalEstimate::FiniteDifference { both_axes, .. } => Ok(NormalTurned::FiniteDifference {
            both_axes,
            off_plane: None,
        }),
        &NormalEstimate::FiniteDifferenceGrid {
            both_axes,
            off_plane,
            ..
        } => Ok(NormalTurned::FiniteDifference {
            both_axes,
            off_plane,
        }),
    };
    // A step that measures no surface answered, so a measured surface the
    // point held is discarded even where the normal stays as it was: the
    // point is written unmeasured, with its flat square's bitmap and
    // readings. Otherwise a normal left unchanged leaves the point as it was.
    let surface_discarded = report.surface_discarded;
    if let Err(why) = by {
        if !surface_discarded {
            return Some((status(RefineNormalsOutcome::LeftUnchanged(why)), None));
        }
    }

    let mut record = match point_record(edited, &turned) {
        Ok(record) => record,
        Err(CommitError::NoBitmap) => return Some((status(RefineNormalsOutcome::NoBitmap), None)),
        // The run refused a `sift_files` value, and a turned track is at the
        // track stage with its stored position, its patch frame, two or more
        // `in` rows (the step refuses fewer) and a keypoint on every one of
        // them, each in an image of the value; the record is built, never
        // applied, so no edit refuses it.
        Err(e) => unreachable!("a turned track's record is refused only for its bitmap: {e}"),
    };
    // The commit writes every point free; the centre has not moved, so the
    // point's own constraint still describes it.
    record.constraint = stored.constraint;
    // The surface the masked-plane normal measured, or left unmeasured, or
    // the flat square another step left in place of a measured one, on the
    // turned track, which the record states (`point_record`), so that
    // whether the point changed is decided with it.
    let surface = match &report.estimate {
        NormalEstimate::MaskedPlane(fit) if fit.surface.is_some() => turned
            .track()
            .and_then(|payload| payload.patch_surface.as_deref().cloned()),
        _ if surface_discarded => turned
            .track()
            .and_then(|payload| payload.patch_surface.as_deref().cloned()),
        _ => None,
    };
    let unchanged = stored.agrees_with(&record) && !stored.display_only_reference;
    let outcome = match by {
        Ok(by) => RefineNormalsOutcome::Turned {
            turn_deg: report.tilt.degrees,
            unchanged,
            by,
        },
        Err(why) => RefineNormalsOutcome::LeftUnchanged(why),
    };
    Some((
        RefinedNormal {
            surface_discarded,
            ..status(outcome)
        },
        (!unchanged).then_some(Write { record, surface }),
    ))
}
