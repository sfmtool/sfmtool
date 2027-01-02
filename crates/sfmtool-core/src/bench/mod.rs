// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The bench: a place beside a reconstruction where things are put to be worked
//! on, and the three kinds of thing put there, the [`EditableTrack`], the
//! [`EditableMeasurement`] and the [`EditableAnnotation`].
//!
//! `specs/core/bench/bench.md`, `specs/core/bench/editable-track.md`,
//! `specs/core/bench/editable-measurement.md`,
//! `specs/core/bench/editable-annotation.md` and
//! `specs/core/bench/patch-file.md` are the design. A [`Bench`] is an
//! ordered list of labelled items and nothing else; which item a caller works
//! on is the caller's to hold. An item is not part of the reconstruction, so
//! nothing here writes one except [`commit`](commit::commit) for a track,
//! [`commit_measurement`] for a measurement and [`commit_annotation`] for an
//! annotation, which are the steps that do.
//!
//! Everything in this module is a plain value or a pure function over one. No
//! step takes `&mut`: each returns the next value and a report, so a caller
//! that keeps both can undo by pointing at the one it had, and a refusal leaves
//! nothing half-applied.
//!
//! Two modules read and write files of their own rather than the
//! reconstruction or a photograph: [`search_descriptors`] asks a SIFT
//! index which other photographs hold the patch around one observation and
//! adds each as a candidate, and [`patch_file`] saves one track or point as a
//! `.sfmr-patch.json` file and reads one back as an editable track.
//!
//! [`search_geometry`] asks the same question of the reconstruction instead:
//! it projects a track-stage patch into every supplied view and adds each
//! photometrically admitted photograph as a candidate. It reads photographs,
//! but it is not one of the three below: it publishes no separate precondition
//! half, because everything it needs of a track it checks as it starts.
//!
//! The three steps that read photographs are [`evaluate`](evaluate::evaluate),
//! which fills a track's measurement slots at whichever stage it is in and
//! moves nothing; [`fit`](fit::fit), which localizes, re-triangulates and
//! writes the geometry, and then evaluates its own result; and
//! [`set_stage`](stage::set_stage()), which moves a track between the two
//! stages. All three take the decoded views as a named input, one per image, so
//! decoding and caching stay the caller's. Each also publishes the half of its
//! validation that reads no photograph -- [`evaluate_preconditions`],
//! [`fit_preconditions`] and [`set_stage_preconditions`] -- so a caller that
//! would decode a dozen images first can refuse in front of that work instead
//! of behind it. The step itself calls its own, so the two answers cannot
//! drift.
//!
//! [`read_colour_residuals`] reads the photographs too, for one more reading
//! of a track's rows that no bar judges, after the evaluation that clears it.
//!
//! Three functions run bench steps over a whole reconstruction rather than one
//! track: [`refit_points`](refit_points::refit_points()), which fits every
//! point as a track put on the bench from it and writes each answer a commit
//! would write into a copy of the value, at the point's own row; and
//! [`refine_normals`](refine_normals::refine_normals()), which does the same
//! with a normal step (the masked-plane normal by default) in place of the
//! fit, for every finite point; and
//! [`expand_track_views`](expand_track_views::expand_track_views()), which
//! runs the geometry search, the descriptor search and the evaluation on
//! every point's track and writes each grown track as a commit would, at the
//! point's own index.
//!
//! One function adds points with bench steps:
//! [`fill_surface_gaps`](fill_surface_gaps::fill_surface_gaps()), which finds
//! the pairs of neighbouring measured patches that look like one surface and
//! overlap little, measures a new patch between each pair from the
//! photographs, and appends the ones it accepts.
//!
//! One function builds a reconstruction of new points alone:
//! [`build_patch_cover`](patch_cover::build_patch_cover()), which grows a few
//! patches from the points of another, each as large as the photographs agree
//! on one surface, until they cover what they can of the photographs.

pub mod annotation;
pub mod classify;
pub mod cluster_patches;
pub mod colour_residuals;
pub mod commit;
pub mod evaluate;
pub mod expand_track_views;
pub mod fill_surface_gaps;
pub mod fit;
pub mod geometry_search;
pub mod measurement;
pub mod nearby;
pub mod normal;
pub mod patch_cover;
pub mod patch_file;
pub mod patch_surface;
mod read_failure;
pub mod refine_normals;
pub mod refit_points;
pub mod search;
pub mod sift_index;
pub mod stage;
pub mod steps;
pub mod track;
pub mod track_at_pixel;
pub(crate) mod value_forms;

#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

pub use annotation::{
    add_edge_vertex, annotation_title, commit_annotation, commit_annotation_preconditions,
    default_edge_label, delete_annotation, offer_edge_vertex_tangent, put_annotation,
    remove_edge_vertex, reverse_edge, set_annotation_label, set_edge_sides, set_edge_vertex,
    set_edge_vertex_image, set_edge_vertex_sides, set_edge_vertex_tangent, start_edge,
    AnnotationCommit, AnnotationCommitRefusal, AnnotationImageDeletion, AnnotationKind,
    AnnotationOrigin, EdgeSides, EdgeStepRefusal, EdgeTangentOffer, EdgeTangentSource,
    EditableAnnotation, EditableAnnotationBody, EditableEdge, EditableEdgeVertex, NoSuchAnnotation,
    EDGE_DOUBLE_BACK_TURN_DEG,
};
pub use classify::{classify_track_rays, ClassificationReason, TrackClassification, TrackRays};
pub(crate) use cluster_patches::make_and_write_cluster_patches;
pub use cluster_patches::{
    build_cluster_patches, BuildClusterPatchesError, BuiltClusterPatches, ClusterPatchesKey,
    FoundClusterPatches, CLUSTER_PATCHES_DIR_NAME, CLUSTER_PATCHES_KEY_OPTION,
};
pub use colour_residuals::read_colour_residuals;
pub use commit::{commit, committed_view_direction_term, CommitError, CommitReport};
pub use evaluate::{
    bitmap_target, evaluate, evaluate_preconditions, evaluate_rendering_bitmap, open_localizer,
    score_bitmap, stored_patch_resolution, EvaluateError, EvaluateOptions, EvaluateReport,
    DEFAULT_MAX_CACHE_BYTES, DEFAULT_MAX_SEED_OFFSET_PX,
};
pub use expand_track_views::{
    expand_track_views, expand_track_views_preconditions, ExpandTrackViewsError,
    ExpandTrackViewsOptions, ExpandTrackViewsOutcome, ExpandTrackViewsReport, ExpandTrackViewsSkip,
    ExpandTrackViewsSkipCounts, ExpandedTrack, GeometryViewSourceOptions, SiftIndexAbsent,
    SiftIndexViewSourceOptions,
};
pub use fill_surface_gaps::{
    fill_surface_gaps, fill_surface_gaps_preconditions, FillIn, FillInDrop, FillInDropCounts,
    FillOutcome, FillSite, FillSurfaceGapsError, FillSurfaceGapsOptions, FillSurfaceGapsReport,
    SiteRefusals, SurfaceAgreement,
};
pub use fit::{fit, fit_preconditions, render_bitmap_in_place, FitError, FitOptions, FitReport};
pub use geometry_search::{
    search_geometry, GeometryMatch, GeometrySearchError, GeometrySearchOptions,
    GeometrySearchReport,
};
pub use measurement::{
    commit_measurement, commit_measurement_preconditions, default_measurement_label,
    delete_measurement, measurement_title, parse_stated_distance, put_measurement,
    set_measurement_endpoint, set_measurement_label, set_stated_distance, start_measurement,
    EditableDistance, EditableMeasurement, EditableMeasurementBody, EndpointPlacementRefusal,
    MeasurementCommit, MeasurementCommitRefusal, MeasurementEndpoint, MeasurementImageDeletion,
    MeasurementKind, MeasurementOrigin, NoSuchMeasurement, StatedDistanceRefusal,
};
pub use nearby::{
    camera_spread, classify_range, constellation_seeds, depth_layers, distance_range,
    far_field_sweep, find_nearby_tracks, guided_matches, nearby_cluster_tracks, nearby_group_label,
    nearby_points, nearby_track_label, read_patch_along_ray, read_sift_files,
    triangulate_sightings, BenchTrackOptions, ClusterMembers, ClusterTracksOptions,
    ConstellationAt, ConstellationSeedOptions, DepthLayer, DepthLayerError, DepthLayerOptions,
    DepthLayers, DescriptorRowsError, DistanceRangeError, FarFieldError, FarFieldGrouping,
    FarFieldMetrics, FarFieldOptions, FarFieldReading, FarFieldRun, FarFieldSweep, FarFieldTrigger,
    FarFieldWhen, GreyImage, GreyImageError, GuidedOptions, GuidedSource, ImageDescriptors,
    KeypointRays, LayerCandidate, LayerEvidence, LayerRankBy, LayerRanking, NearbyCandidate,
    NearbyFinding, NearbySource, NearbySourceError, NearbyTrack, NearbyTrackOptions,
    NearbyTrackSources, NearbyTracks, NearbyTracksError, NearbyTracksReport, PatchRead,
    PatchReadError, PatchSamples, PointsOptions, RangeClass, RangeOptions, RayMeeting, RayPatch,
    ReadSiftFilesError, Refit, SourceReport, StopRule, WideAmong, PATCH_GRID,
};
pub use normal::{
    grown_plane_normal, masked_plane_normal, normal_preconditions, track_normal_preconditions,
    GrownPlaneAttempt, GrownPlaneGridRound, GrownPlaneNormalOptions, GrownPlaneOutcome,
    GrownPlanePair, GrownPlanePartner, GrownPlanePick, GrownPlanePrecision, GrownPlaneRefusal,
    GrownPlaneSequence, GrownPlaneTiltStart, GrownPlaneTry, GrownPlaneTryOutcome, GrownPlaneView,
    MaskedPlaneCellClass, MaskedPlaneCellPositions, MaskedPlaneColourTest, MaskedPlaneFit,
    MaskedPlaneNormalOptions, MaskedPlaneOutcome, MaskedPlaneReading, MaskedPlaneShares,
    MaskedPlaneSkipReason, MaskedPlaneStart, MaskedPlaneState, MaskedPlaneSurface,
    MaskedPlaneWarmStart, NormalError, NormalEstimate, NormalReport, TrackNormal, WorkingCause,
    WorkingMemory, WorkingSizes, MASKED_PLANE_NORMAL, MAX_POINT_WORKING_BYTES,
};
pub use patch_cover::{
    build_patch_cover, build_patch_cover_preconditions, CoverStart, PatchCoverError,
    PatchCoverOptions, PatchCoverReport, PatchCoverStop, SizeOutcome, SizeTried, StartOutcome,
    StartOutcomeCounts,
};
pub use patch_file::{
    load_patch, load_patch_on_bench, patch_file_data, save_patch, save_point_patch,
    track_from_patch, LoadPatchOptions, LoadPatchReport, LoadedBitmap, LoadedObservation,
    LoadedSurface, PatchFileError, SavePatchReport, CAMERA_CENTER_TOLERANCE_SHARE,
    MIN_REPROJECTION_TOLERANCE_PX,
};
pub use patch_surface::{RenderSurface, TrackPatchSurface};
pub use refine_normals::{
    refine_normals, refine_normals_by, refine_normals_preconditions, NormalLeftUnchanged,
    NormalTurned, RefineNormalsError, RefineNormalsOptions, RefineNormalsOutcome,
    RefineNormalsReport, RefineNormalsStep, RefinedNormal,
};
pub use refit_points::{
    refit_points, RefitOutcome, RefitPoint, RefitPointsError, RefitPointsOptions,
    RefitPointsReport, RefitRange,
};
pub use search::{
    place_search_candidates, search_descriptors, search_placement_images, Found, SearchError,
    SearchMatch, SearchOptions, SearchPlacement, SearchReport, SearchStart, DEFAULT_RADIUS_PX,
};
pub use sift_index::{
    build_sift_index, find_sift_index, read_sift_index_keypoints, BuildSiftIndexError,
    BuiltSiftIndex, FoundSiftIndex, SiftIndexKey, SiftIndexRows, SIFT_INDEX_DIR_NAME,
};
pub(crate) use sift_index::{build_sift_index_with, read_sift_content_hash};
pub use stage::{set_stage, set_stage_preconditions, StageError, StageReport};
pub use steps::{
    add_observation, apply_thresholds, bar_checks, clamp_to_photograph, create_cluster,
    create_track, duplicate, half_width_px, pin_verdicts, resize_patch, resize_patch_to_pixel,
    set_reference, set_verdict, shape_observation, sight_observation, spin_patch, split,
    tilt_patch, track_of_point, translate_patch, translate_patch_to_pixel, unpin_verdicts,
    verdicts_if_unpinned, AddObservationReport, Axis, BarCheck, BarChecks, CellPositionsUse,
    ClusterSeed, CreateClusterError, CreateReport, CreateTrackError, CreateTrackOptions,
    DuplicateError, DuplicateReport, Edge, NamingObservation, ObservationSeed, PinReport,
    ReferenceReport, ResizeReport, ShapeReport, SightReport, SpinReport, SplitError, SplitReport,
    ThresholdReport, TiltReport, TiltStop, TrackEditError, TranslateReport, TranslateToPixelReport,
    UnpinReport, VerdictReport, Viewpoint, CLAMP_INSET_PX, MAX_TILT_DEG,
};
pub use track::{
    ClusterMeasurement, ClusterPayload, ClusterTemplate, EditableTrack, Observation, Origin,
    PatchFileRows, Provenance, RepaintMark, Stage, StageKind, Thresholds, TrackMeasurement,
    TrackPayload, TrackSource, Unmeasured, Verdict, BENCH_CLUSTER_MIN_ZNCC,
    BENCH_CLUSTER_MIN_ZNCC_MIDDLE, BENCH_GEOMETRY_SEARCH_MIN_RELATIVE_ZNCC_LONG_MOVE,
    BENCH_MAX_PROJECTION_ERROR_PX, BENCH_MAX_SHIFT_PX, BENCH_MAX_ZNCC_SELF_SIMILARITY_RADIUS,
    BENCH_MIN_ZNCC, BENCH_MIN_ZNCC_MIDDLE,
};
pub use track_at_pixel::{
    build_track_at_pixel, CandidateKind, CandidateRecord, CascadeMember, ClusterMember,
    ClustersOptions, ConstellationOptions, FinishOptions, HypothesisRecord, LateralRecord,
    LocalPriorRecord, MatchesClusters, MatchesClustersError, MemberRefusal, NearbyCluster,
    NearbyObservation, RefusalStage, SiftIndexSource, StageRecord, SweepOptions, TiltRecord,
    TrackAtPixelError, TrackAtPixelOptions, TrackAtPixelReport, TrackAtPixelSources,
    TransferOptions,
};

/// One thing on the bench.
///
/// The list and the labels belong to the [`Bench`] and not to the value being
/// worked on, so each kind of item is a variant rather than a widening of
/// another kind.
#[derive(Debug, Clone, PartialEq)]
pub enum BenchItem {
    /// A track being worked on.
    Track(Arc<EditableTrack>),
    /// A measurement being worked on.
    Measurement(Arc<EditableMeasurement>),
    /// An annotation being worked on.
    Annotation(Arc<EditableAnnotation>),
}

/// Which kind of item something is, without its value.
///
/// Each kind is edited in a panel of its own, and a step's report names the
/// kind of item it put on or took off.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ItemKind {
    /// [`BenchItem::Track`].
    Track,
    /// [`BenchItem::Measurement`].
    Measurement,
    /// [`BenchItem::Annotation`].
    Annotation,
}

impl std::fmt::Display for ItemKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ItemKind::Track => write!(f, "track"),
            ItemKind::Measurement => write!(f, "measurement"),
            ItemKind::Annotation => write!(f, "annotation"),
        }
    }
}

impl BenchItem {
    /// Which kind of item this is.
    pub fn kind(&self) -> ItemKind {
        match self {
            BenchItem::Track(_) => ItemKind::Track,
            BenchItem::Measurement(_) => ItemKind::Measurement,
            BenchItem::Annotation(_) => ItemKind::Annotation,
        }
    }

    /// The track, when this item is one.
    pub fn as_track(&self) -> Option<&Arc<EditableTrack>> {
        match self {
            BenchItem::Track(track) => Some(track),
            BenchItem::Measurement(_) | BenchItem::Annotation(_) => None,
        }
    }

    /// The measurement, when this item is one.
    pub fn as_measurement(&self) -> Option<&Arc<EditableMeasurement>> {
        match self {
            BenchItem::Measurement(measurement) => Some(measurement),
            BenchItem::Track(_) | BenchItem::Annotation(_) => None,
        }
    }

    /// The annotation, when this item is one.
    pub fn as_annotation(&self) -> Option<&Arc<EditableAnnotation>> {
        match self {
            BenchItem::Annotation(annotation) => Some(annotation),
            BenchItem::Track(_) | BenchItem::Measurement(_) => None,
        }
    }

    /// Whether this item and `other` are the same value: the same `Arc`, which
    /// is how a step that did not touch an item leaves it.
    pub fn same_value(&self, other: &BenchItem) -> bool {
        match (self, other) {
            (BenchItem::Track(a), BenchItem::Track(b)) => Arc::ptr_eq(a, b),
            (BenchItem::Measurement(a), BenchItem::Measurement(b)) => Arc::ptr_eq(a, b),
            (BenchItem::Annotation(a), BenchItem::Annotation(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }
}

/// The identity of one item on a bench, which stays the same while its label
/// changes.
///
/// A label changes on [`Bench::rename`], and an undo across a rename changes it
/// back, so a caller that holds on to an item between frames (a selection, a
/// list of recent items, a cached evaluation) holds its `ItemId` and asks the
/// bench for the current label with [`Bench::label_of`]. The label stays what a
/// log row, a tab and a wire call name the item by.
///
/// [`Bench::put`] mints each ID from one counter shared by the whole process,
/// so an ID is never given out twice, not even on another bench. A caller that
/// keeps benches as versions can undo past a put, drop the redo versions with
/// a new put, and still never see the new item take the ID of the one it
/// replaced in history. [`Bench::replace`] and [`Bench::rename`] keep the ID;
/// [`Bench::discard`] takes it off with the item.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ItemId(u64);

/// The next [`ItemId`] to give out. It starts at 1, so no ID is 0.
static NEXT_ITEM_ID: AtomicU64 = AtomicU64::new(1);

impl ItemId {
    /// An ID no item in this process has had before.
    fn mint() -> Self {
        ItemId(NEXT_ITEM_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// The number the ID is.
    pub fn get(self) -> u64 {
        self.0
    }
}

impl std::fmt::Display for ItemId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "#{}", self.0)
    }
}

/// An item on the bench, with the label it is named by everywhere.
///
/// The label lives here rather than inside the item because uniqueness is a
/// property of the bench: two benches may hold items minted from the same
/// origin, and neither knows about the other.
#[derive(Debug, Clone, PartialEq)]
pub struct BenchEntry {
    /// Minted by [`Bench::put`] and kept by every step that installs a new
    /// value under the same entry, so it names the item across a rename.
    pub id: ItemId,
    /// Unique on this bench, and how the item is named in a log row, on a tab
    /// and on the wire.
    pub label: String,
    /// The value being worked on.
    pub item: BenchItem,
}

/// Why a bench operation was refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BenchError {
    /// No item on the bench carries that label.
    NoSuchItem(String),
    /// A rename was asked for a label another item already holds.
    LabelTaken(String),
    /// A label was asked for that is not one: empty, or all whitespace.
    EmptyLabel,
    /// A label was asked for that holds a control character, such as a
    /// newline, a tab or a NUL ([`char::is_control`]). The character is
    /// carried so the message can name it.
    ControlCharacter(char),
}

impl std::fmt::Display for BenchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BenchError::NoSuchItem(label) => {
                write!(f, "nothing on the bench is called `{label}`")
            }
            BenchError::LabelTaken(label) => {
                write!(f, "something on the bench is already called `{label}`")
            }
            BenchError::EmptyLabel => write!(f, "an item needs a label with something in it"),
            BenchError::ControlCharacter(c) => write!(
                f,
                "a label cannot hold a control character, and this one holds {:?}",
                c
            ),
        }
    }
}

impl std::error::Error for BenchError {}

/// Whether `label` may name an item on a bench: refused when it is empty or
/// all whitespace ([`BenchError::EmptyLabel`]), or when it holds a control
/// character ([`BenchError::ControlCharacter`]).
///
/// A label is a handle a person reads in the Scene tree and an agent types
/// on the wire, and it is carried into the Action Log and version labels. A
/// newline would draw one item on two rows, and a NUL or tab cannot be typed
/// back. Every step that takes a label from its caller checks it here:
/// [`Bench::rename`], [`create_track`], [`create_cluster`] and
/// [`find_nearby_tracks`]. [`Bench::put`] checks nothing: a label a step
/// mints itself, from an image stem or a portable id, is not a caller's, and
/// the suffixes it appends hold no control character.
///
/// ```
/// use sfmtool_core::bench::{check_label, BenchError};
/// assert_eq!(check_label("bull-nose"), Ok(()));
/// assert_eq!(check_label("  "), Err(BenchError::EmptyLabel));
/// assert_eq!(check_label("a\nb"), Err(BenchError::ControlCharacter('\n')));
/// ```
pub fn check_label(label: &str) -> Result<(), BenchError> {
    if label.trim().is_empty() {
        return Err(BenchError::EmptyLabel);
    }
    match label.chars().find(|c| c.is_control()) {
        Some(c) => Err(BenchError::ControlCharacter(c)),
        None => Ok(()),
    }
}

/// The stem of image `image`'s name in `edited`, which a label minted from a
/// pixel of that image starts with ([`steps::ClusterSeed::label`]).
pub(crate) fn image_stem(
    edited: &crate::reconstruction::edited::EditedReconstruction,
    image: u32,
) -> String {
    let name = &edited.base.image_set.images[image as usize].name;
    std::path::Path::new(name)
        .file_stem()
        .map_or_else(|| name.clone(), |s| s.to_string_lossy().into_owned())
}

/// The things being worked on beside one reconstruction, in the order they were
/// put there.
///
/// The bench is only its list: two benches are equal when their items are.
/// Which item a caller is working on is the caller's to hold, and a step that
/// puts an item on gives back the label it minted for that.
///
/// A plain value: `Clone`, no interior mutability. Every operation returns the
/// next bench rather than changing this one, and every item that the operation
/// did not touch is the same `Arc` in both, so a step on one track costs the
/// size of that track.
///
/// Nothing here is part of the reconstruction: a save does not write an item,
/// the point count does not include one, and only [`commit`](commit::commit)
/// crosses from an item to a point.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Bench {
    /// The items, oldest first.
    entries: Vec<BenchEntry>,
}

impl Bench {
    /// A bench with nothing on it.
    pub fn new() -> Self {
        Self::default()
    }

    /// How many items are on the bench.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether nothing is on the bench.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The items, oldest first.
    pub fn entries(&self) -> &[BenchEntry] {
        &self.entries
    }

    /// Every label, in the order the items were put on.
    pub fn labels(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|e| e.label.as_str())
    }

    /// Where `label` sits in the list, or `None` when nothing is called that.
    pub fn position(&self, label: &str) -> Option<usize> {
        self.entries.iter().position(|e| e.label == label)
    }

    /// The item called `label`, or `None` when nothing is.
    pub fn get(&self, label: &str) -> Option<&BenchItem> {
        self.position(label).map(|i| &self.entries[i].item)
    }

    /// The track called `label`, or `None` when nothing is or the item is of
    /// another kind.
    pub fn track(&self, label: &str) -> Option<&Arc<EditableTrack>> {
        self.get(label)?.as_track()
    }

    /// The measurement called `label`, or `None` when nothing is or the item
    /// is of another kind.
    pub fn measurement(&self, label: &str) -> Option<&Arc<EditableMeasurement>> {
        self.get(label)?.as_measurement()
    }

    /// The annotation called `label`, or `None` when nothing is or the item
    /// is of another kind.
    pub fn annotation(&self, label: &str) -> Option<&Arc<EditableAnnotation>> {
        self.get(label)?.as_annotation()
    }

    /// The ID of the item called `label`, or `None` when nothing is.
    pub fn id(&self, label: &str) -> Option<ItemId> {
        self.position(label).map(|i| self.entries[i].id)
    }

    /// The label the item with ID `id` carries on this bench, or `None` when
    /// no item on it has that ID.
    pub fn label_of(&self, id: ItemId) -> Option<&str> {
        self.entries
            .iter()
            .find(|e| e.id == id)
            .map(|e| e.label.as_str())
    }

    /// `base`, or the first free `"base (n)"` when `base` is already taken.
    ///
    /// The same disambiguation a scene node's label takes, so a reader who
    /// knows one knows the other. A discarded item frees its label, because a
    /// label that names nothing is available to be minted again.
    pub fn mint_label(&self, base: &str) -> String {
        if self.position(base).is_none() {
            return base.to_string();
        }
        (2..)
            .map(|n| format!("{base} ({n})"))
            .find(|candidate| self.position(candidate).is_none())
            .expect("the candidate sequence is infinite")
    }

    /// Put `item` at the end of the bench under a label minted from `base`, and
    /// give back the bench and the label it took.
    ///
    /// The item gets a new [`ItemId`], one no other item in the process has
    /// had.
    pub fn put(&self, base: &str, item: BenchItem) -> (Bench, String) {
        let label = self.mint_label(base);
        let mut next = self.clone();
        next.entries.push(BenchEntry {
            id: ItemId::mint(),
            label: label.clone(),
            item,
        });
        (next, label)
    }

    /// Put the value called `label` back with `item` in its place, leaving the
    /// order, the label and the [`ItemId`] as they were.
    ///
    /// What a step on one item is installed with: the item is a new `Arc` and
    /// every other is the old one.
    pub fn replace(&self, label: &str, item: BenchItem) -> Result<Bench, BenchError> {
        let at = self
            .position(label)
            .ok_or_else(|| BenchError::NoSuchItem(label.to_string()))?;
        let mut next = self.clone();
        next.entries[at].item = item;
        Ok(next)
    }

    /// Take the item called `label` off the bench, every other item keeping its
    /// place.
    ///
    /// Its label is free to be minted again, because it names nothing now.
    pub fn discard(&self, label: &str) -> Result<Bench, BenchError> {
        let at = self
            .position(label)
            .ok_or_else(|| BenchError::NoSuchItem(label.to_string()))?;
        let mut next = self.clone();
        next.entries.remove(at);
        Ok(next)
    }

    /// Rename the item called `label` to `to`.
    ///
    /// The item keeps its [`ItemId`]. The old label then names nothing, and is
    /// free to be minted again. `to` is refused when [`check_label`] refuses it.
    pub fn rename(&self, label: &str, to: &str) -> Result<Bench, BenchError> {
        let at = self
            .position(label)
            .ok_or_else(|| BenchError::NoSuchItem(label.to_string()))?;
        check_label(to)?;
        if let Some(other) = self.position(to) {
            if other != at {
                return Err(BenchError::LabelTaken(to.to_string()));
            }
        }
        let mut next = self.clone();
        next.entries[at].label = to.to_string();
        Ok(next)
    }

    /// The bench as it reads after image `image` is deleted from `edited`, the
    /// reconstruction it is beside as it was before the delete, which moves
    /// every later image down by one.
    ///
    /// Each track is put through [`EditableTrack::delete_image`]: its
    /// observations in `image` are dropped and those in later images are
    /// renumbered, so every observation still names the photograph it was
    /// sighted in. **A track left with no observation, because every one it
    /// had was in `image`, is discarded**: nothing it was made of is left in
    /// the reconstruction, and a track with no observations cannot be
    /// evaluated, fitted or committed. A track that had no observations to
    /// begin with is left alone, as is every track that observes no image at
    /// or past `image`; those keep the same `Arc`.
    ///
    /// Each measurement is put through [`EditableMeasurement::delete_image`]
    /// the same way: an endpoint in `image` moves to another image that reads the
    /// same place, or is cleared where there is none, one in a later image
    /// moves down by one, and **a measurement left with neither endpoint is
    /// discarded**. One with no endpoint placed to begin with, or none at or
    /// past `image`, keeps the same `Arc`.
    ///
    /// Each annotation is put through [`EditableAnnotation::delete_image`]: a
    /// vertex in `image` moves to another image that sees the same place, or is
    /// removed where there is none, one in a later image moves down by
    /// one, and **an annotation left with no vertex is discarded**. One with
    /// no vertex at or past `image` keeps the same `Arc`.
    ///
    /// The report says what changed, so a caller can follow its own indexes
    /// into the observation lists and say in a sentence what the delete did
    /// to the bench.
    pub fn delete_image(
        &self,
        edited: &crate::reconstruction::EditedReconstruction,
        image: u32,
    ) -> (Bench, ImageDeletion) {
        let mut next = Bench::new();
        let mut report = ImageDeletion::default();
        for entry in &self.entries {
            let track = match &entry.item {
                BenchItem::Track(track) => track,
                BenchItem::Measurement(measurement) => {
                    let Some(deletion) = measurement.delete_image(edited, image) else {
                        next.entries.push(entry.clone());
                        continue;
                    };
                    report.endpoints_moved += deletion.endpoints_moved;
                    report.endpoints_cleared += deletion.endpoints_cleared;
                    let measurement = deletion.measurement;
                    if measurement.placed_endpoints() == 0 {
                        report.discarded.push(entry.label.clone());
                        continue;
                    }
                    report.moved_measurements.push(entry.id);
                    next.entries.push(BenchEntry {
                        id: entry.id,
                        label: entry.label.clone(),
                        item: BenchItem::Measurement(Arc::new(measurement)),
                    });
                    continue;
                }
                BenchItem::Annotation(annotation) => {
                    let Some(deletion) = annotation.delete_image(edited, image) else {
                        next.entries.push(entry.clone());
                        continue;
                    };
                    report.vertices_moved += deletion.vertices_moved;
                    report.vertices_dropped += deletion.vertices_removed();
                    let annotation = deletion.annotation;
                    if annotation.vertex_count() == 0 {
                        report.discarded.push(entry.label.clone());
                        continue;
                    }
                    report.moved_annotations.push((entry.id, deletion.places));
                    next.entries.push(BenchEntry {
                        id: entry.id,
                        label: entry.label.clone(),
                        item: BenchItem::Annotation(Arc::new(annotation)),
                    });
                    continue;
                }
            };
            let Some((track, map)) = track.delete_image(image) else {
                next.entries.push(entry.clone());
                continue;
            };
            report.dropped += map.iter().filter(|m| m.is_none()).count();
            if track.observations.is_empty() {
                report.discarded.push(entry.label.clone());
                continue;
            }
            report.renumbered.push((entry.id, map));
            next.entries.push(BenchEntry {
                id: entry.id,
                label: entry.label.clone(),
                item: BenchItem::Track(Arc::new(track)),
            });
        }
        (next, report)
    }

    /// The bench as it reads after its reconstruction's images are put in
    /// another order, `new_indexes[i]` being the index image `i` takes, as
    /// [`crate::reconstruction::sort_images::sort_images_by_name`] reports it.
    ///
    /// Each track is put through [`EditableTrack::renumber_images`], each
    /// measurement through [`EditableMeasurement::renumber_images`] and each
    /// annotation through [`EditableAnnotation::renumber_images`], so every
    /// observation, endpoint and vertex still names the photograph it was
    /// placed in.
    /// Nothing is dropped and no observation changes its place in its list,
    /// so an index into an item's observations means what it meant. An item
    /// that names no image whose index changes keeps the same `Arc`.
    ///
    /// Returns the bench and whether any item changed.
    pub fn renumber_images(&self, new_indexes: &[u32]) -> (Bench, bool) {
        let mut changed = false;
        let entries = self
            .entries
            .iter()
            .map(|entry| {
                let item = match &entry.item {
                    BenchItem::Track(track) => track
                        .renumber_images(new_indexes)
                        .map(|track| BenchItem::Track(Arc::new(track))),
                    BenchItem::Measurement(measurement) => measurement
                        .renumber_images(new_indexes)
                        .map(|measurement| BenchItem::Measurement(Arc::new(measurement))),
                    BenchItem::Annotation(annotation) => annotation
                        .renumber_images(new_indexes)
                        .map(|annotation| BenchItem::Annotation(Arc::new(annotation))),
                };
                match item {
                    Some(item) => {
                        changed = true;
                        BenchEntry {
                            id: entry.id,
                            label: entry.label.clone(),
                            item,
                        }
                    }
                    None => entry.clone(),
                }
            })
            .collect();
        (Bench { entries }, changed)
    }
}

/// What [`Bench::delete_image`] did to a bench.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct ImageDeletion {
    /// Each item still on the bench whose observations changed, with where
    /// each of its observations went: entry `i` is the new index of
    /// observation `i`, or `None` for one in the deleted image.
    pub renumbered: Vec<(ItemId, Vec<Option<usize>>)>,
    /// How many observations were in the deleted image, over the tracks kept
    /// and the tracks discarded.
    pub dropped: usize,
    /// Each measurement still on the bench whose endpoints changed: one was
    /// cleared, moved to another image, or moved down with its image.
    pub moved_measurements: Vec<ItemId>,
    /// How many measurement endpoints in the deleted image moved to another one
    /// that reads the same place.
    pub endpoints_moved: usize,
    /// How many measurement endpoints in the deleted image were cleared, over the
    /// measurements kept and the measurements discarded.
    pub endpoints_cleared: usize,
    /// Each annotation still on the bench whose vertices changed, one of them
    /// removed, moved to another image or moved down with its image, and where
    /// each of its vertices is now: `None` for one removed.
    pub moved_annotations: Vec<(ItemId, Vec<Option<usize>>)>,
    /// How many annotation vertices in the deleted image moved to another one
    /// that sees the same place.
    pub vertices_moved: usize,
    /// How many annotation vertices in the deleted image were removed, over the
    /// annotations kept and the annotations discarded.
    pub vertices_dropped: usize,
    /// The labels of the items discarded because every observation, endpoint
    /// or vertex they had was in the deleted image and no endpoint or vertex
    /// moved to another, in bench order.
    pub discarded: Vec<String>,
}

impl ImageDeletion {
    /// Whether the delete changed anything on the bench.
    pub fn changed(&self) -> bool {
        !self.renumbered.is_empty()
            || !self.moved_measurements.is_empty()
            || !self.moved_annotations.is_empty()
            || !self.discarded.is_empty()
    }

    /// Where the delete moved the observations of item `id`: `None` when it
    /// moved none of them, which is also the answer for an item it discarded.
    pub fn observation_map(&self, id: ItemId) -> Option<&[Option<usize>]> {
        self.renumbered
            .iter()
            .find(|(item, _)| *item == id)
            .map(|(_, map)| map.as_slice())
    }

    /// Where the delete left the vertices of annotation `id`, as
    /// [`Self::moved_annotations`] says: `None` when it changed none of them,
    /// which is also the answer for an item it discarded.
    pub fn vertex_map(&self, id: ItemId) -> Option<&[Option<usize>]> {
        self.moved_annotations
            .iter()
            .find(|(item, _)| *item == id)
            .map(|(_, map)| map.as_slice())
    }
}
