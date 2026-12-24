// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Finding the tracks near a pixel: the matching sources in order with the
//! stopping rule, each candidate's distance range and class, the far-field
//! sweep when the sources leave the pixel's distance open, the depth layers,
//! the tracks the bench takes and the labels they go on it under.
//!
//! `specs/core/bench/nearby-tracks.md` is the design.

use std::time::Instant;

use rayon::prelude::*;

use crate::bench::read_failure::ReadFailure;
use crate::bench::steps::ClusterSeed;
use crate::bench::track::{EditableTrack, Thresholds, Verdict};
use crate::bench::track_at_pixel::{
    seed_cluster_with, upgrade_sightings, MatchesClusters, SiftIndexSource, ViewCamera,
};
use crate::bench::{check_label, image_stem, BenchError};
use crate::camera::sampler::RegionPool;
use crate::camera::PhotographReadError;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Progress;
use crate::reconstruction::edited::EditedReconstruction;

use super::candidate::{
    ray_distance, same_sightings, NearbyCandidate, NearbySource, NearbySourceError,
};
use super::clusters::{nearby_cluster_tracks, ClusterTracksOptions};
use super::constellation::{constellation_seeds, ConstellationSeedOptions};
use super::far_field::{far_field_sweep, FarFieldError, FarFieldOptions, FarFieldReading};
use super::guided::{guided_matches, GuidedOptions, GuidedSource};
use super::layers::{
    depth_layers, DepthLayer, DepthLayerError, DepthLayerOptions, LayerCandidate, AT_PIXEL_PX,
};
use super::points::{nearby_points, PointsOptions};
use super::range::{
    camera_spread, classify_range, distance_range, DistanceRangeError, RangeClass, RangeOptions,
};

/// When the matching sources stop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StopRule {
    /// After the first source that leaves [`NearbyTrackOptions::enough_count`]
    /// usable candidates within [`NearbyTrackOptions::enough_px`] of the pixel.
    #[default]
    Enough,
    /// Never: every source in [`NearbyTrackOptions::sources`] runs.
    Never,
}

impl StopRule {
    /// The rule's name, as the harness spells it (`stop`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Enough => "enough",
            Self::Never => "never",
        }
    }
}

impl std::str::FromStr for StopRule {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "enough" => Ok(Self::Enough),
            "never" => Ok(Self::Never),
            other => Err(format!(
                "unknown stop rule {other:?} (expected enough|never)"
            )),
        }
    }
}

/// When the far-field sweep runs, after the matching sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FarFieldWhen {
    /// When the sources leave the pixel's distance open: they found no usable
    /// candidate, candidates in more than one depth layer, or none usable
    /// within a pixel of the pixel.
    #[default]
    Needed,
    /// Always.
    Always,
    /// Never.
    Never,
}

impl FarFieldWhen {
    /// The name, as the harness spells it (`infinity`).
    pub fn name(self) -> &'static str {
        match self {
            Self::Needed => "needed",
            Self::Always => "always",
            Self::Never => "never",
        }
    }
}

impl std::str::FromStr for FarFieldWhen {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "needed" => Ok(Self::Needed),
            "always" => Ok(Self::Always),
            "never" => Ok(Self::Never),
            other => Err(format!(
                "unknown far-field rule {other:?} (expected needed|always|never)"
            )),
        }
    }
}

/// Whether and how the tracks for the bench are built.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BenchTrackOptions {
    /// Build a track-stage [`EditableTrack`] for every usable candidate that
    /// is not an existing point. Off, the result carries the candidates, their
    /// layers and their labels, and no tracks.
    pub build: bool,
    /// The half-width of the patch each built track starts with, in px of the
    /// queried image.
    pub radius_px: f64,
}

impl Default for BenchTrackOptions {
    fn default() -> Self {
        Self {
            build: true,
            radius_px: 8.0,
        }
    }
}

/// What finding the nearby tracks runs with. The defaults are the harness's.
#[derive(Debug, Clone, PartialEq)]
pub struct NearbyTrackOptions {
    /// The matching sources, in the order they run (harness `sources`). Never
    /// [`NearbySource::FarField`], which [`Self::far_field_when`] runs.
    pub sources: Vec<NearbySource>,
    /// When the sources stop (harness `stop`).
    pub stop: StopRule,
    /// How many usable candidates within [`Self::enough_px`] are enough to stop
    /// (harness `min_anchors`).
    pub enough_count: usize,
    /// How near the pixel, in px, a candidate counts toward
    /// [`Self::enough_count`] (harness `enough_px`).
    pub enough_px: f64,
    /// When the far-field sweep runs (harness `infinity`).
    pub far_field_when: FarFieldWhen,
    /// The points source's options.
    pub points: PointsOptions,
    /// The clusters source's options.
    pub clusters: ClusterTracksOptions,
    /// Guided matching's options.
    pub guided: GuidedOptions,
    /// The constellation source's options.
    pub constellation: ConstellationSeedOptions,
    /// The ranges' tolerance and the classes' thresholds (harness `range_px`,
    /// `max_span`, `far_spread`).
    pub range: RangeOptions,
    /// The far-field sweep's options.
    pub far_field: FarFieldOptions,
    /// The depth layers' options.
    pub layers: DepthLayerOptions,
    /// The tracks for the bench.
    pub tracks: BenchTrackOptions,
    /// The group label the tracks' labels start with, in place of
    /// [`nearby_group_label`]'s `<stem>@<x>,<y>`.
    pub label: Option<String>,
}

impl Default for NearbyTrackOptions {
    fn default() -> Self {
        Self {
            sources: vec![
                NearbySource::Points,
                NearbySource::Clusters,
                NearbySource::Guided,
                NearbySource::Constellation,
            ],
            stop: StopRule::Enough,
            enough_count: 2,
            enough_px: 20.0,
            far_field_when: FarFieldWhen::Needed,
            points: PointsOptions::default(),
            clusters: ClusterTracksOptions::default(),
            guided: GuidedOptions::default(),
            constellation: ConstellationSeedOptions::default(),
            range: RangeOptions::default(),
            far_field: FarFieldOptions::default(),
            layers: DepthLayerOptions::default(),
            tracks: BenchTrackOptions::default(),
            label: None,
        }
    }
}

/// The optional inputs of the matching sources, each enabling the source that
/// reads it. Built once per capture and shared by every query.
#[derive(Clone, Copy, Default)]
pub struct NearbyTrackSources<'a> {
    /// The cluster-patches clusters, which the clusters source reads.
    pub clusters: Option<&'a MatchesClusters>,
    /// The keypoints, descriptors and keypoint rays guided matching reads.
    pub guided: Option<GuidedSource<'a>>,
    /// The SIFT index and keypoints the constellation source queries.
    pub sift_index: Option<SiftIndexSource<'a>>,
}

impl NearbyTrackSources<'_> {
    /// The input `source` reads that is missing, or `None` when it has what it
    /// needs. The points source reads only the reconstruction.
    pub fn missing(&self, source: NearbySource) -> Option<&'static str> {
        match source {
            NearbySource::Points | NearbySource::FarField => None,
            NearbySource::Clusters => self.clusters.is_none().then_some("clusters"),
            NearbySource::Guided => self.guided.is_none().then_some("descriptors"),
            NearbySource::Constellation => self.sift_index.is_none().then_some("SIFT index"),
        }
    }
}

/// What found a nearby track: a matching source's candidate or a far-field
/// reading.
#[derive(Debug, Clone, PartialEq)]
pub enum NearbyFinding {
    /// A matching source's candidate.
    Candidate(NearbyCandidate),
    /// A far-field sweep's reading, boxed: it carries the sweep's profiles
    /// and grouping, several times a candidate's size.
    FarField(Box<FarFieldReading>),
}

/// One track found near the pixel: what found it, its distance range and
/// class, its depth layer and label when it is usable, and what the bench
/// takes for it.
#[derive(Debug, Clone, PartialEq)]
pub struct NearbyTrack {
    /// What found it, with its sightings and metrics.
    pub finding: NearbyFinding,
    /// Its distance along its pixel's ray from the queried camera's centre,
    /// infinite for a bearing.
    pub distance: f64,
    /// The distances along its pixel's ray its sightings allow, `[near, far]`.
    pub range: [f64; 2],
    /// Whether [`Self::range`] is bounded or far; usable when either.
    pub class: RangeClass,
    /// How many other usable tracks support it ([`super::DepthLayers::support`]).
    pub support: usize,
    /// Its depth layer, an index into [`NearbyTracks::layers`], when usable.
    pub layer: Option<usize>,
    /// Its place in its layer, 0 first, when usable and not a duplicate: by
    /// distance from the pixel, nearest first, the duplicates left out.
    pub order: Option<usize>,
    /// Its label on the bench, when usable and not a duplicate
    /// ([`nearby_track_label`]).
    pub label: Option<String>,
    /// The reconstruction's point it is, for [`NearbySource::Points`]: the
    /// bench takes that point's own track rather than a new one.
    pub point: Option<u32>,
    /// The track built from its sightings, when usable, not an existing point
    /// and [`BenchTrackOptions::build`] is on; the reason when building failed.
    pub track: Option<Result<EditableTrack, String>>,
    /// The track, an index into [`NearbyTracks::tracks`], that its built
    /// track repeats: an existing point whose observations its `in`
    /// sightings are, or a track earlier in label order whose built track has
    /// the same `in` sightings, image for image within a pixel. A duplicate
    /// keeps its layer but has no order or label and does not go on the bench
    /// ([`NearbyTracks::bench_order`]).
    pub duplicate_of: Option<usize>,
}

impl NearbyTrack {
    /// What found it.
    pub fn source(&self) -> NearbySource {
        match &self.finding {
            NearbyFinding::Candidate(c) => c.source,
            NearbyFinding::FarField(_) => NearbySource::FarField,
        }
    }

    /// Its sightings, `(image, pixel)`, the queried image's first.
    pub fn sightings(&self) -> &[(u32, [f64; 2])] {
        match &self.finding {
            NearbyFinding::Candidate(c) => &c.sightings,
            NearbyFinding::FarField(r) => &r.views,
        }
    }

    /// Where it sits in the queried image.
    pub fn query_pixel(&self) -> [f64; 2] {
        match &self.finding {
            NearbyFinding::Candidate(c) => c.query_pixel,
            NearbyFinding::FarField(r) => r.query_pixel,
        }
    }

    /// How far [`Self::query_pixel`] is from the pixel asked about, in px.
    pub fn distance_px(&self) -> f64 {
        match &self.finding {
            NearbyFinding::Candidate(c) => c.distance_px,
            NearbyFinding::FarField(r) => r.distance_px,
        }
    }

    /// How many images see it.
    pub fn n_views(&self) -> usize {
        self.sightings().len()
    }

    /// Whether the depth layers use it: its range is bounded or far.
    pub fn usable(&self) -> bool {
        self.class.usable()
    }

    fn layer_candidate(&self) -> LayerCandidate<'_> {
        match &self.finding {
            NearbyFinding::Candidate(c) => {
                LayerCandidate::from_candidate(c, self.range, self.class)
            }
            NearbyFinding::FarField(r) => LayerCandidate::from_far_field(r, self.range, self.class),
        }
    }
}

/// What one matching source, or the far-field sweep, did.
#[derive(Debug, Clone, PartialEq)]
pub struct SourceReport {
    /// The source.
    pub source: NearbySource,
    /// How many candidates it found.
    pub found: usize,
    /// The input it needed and did not have, when it was skipped.
    pub skipped: Option<&'static str>,
    /// How long it took, its candidates' ranges included, in seconds.
    pub seconds: f64,
    /// How much of [`Self::seconds`] went to the ranges.
    pub range_seconds: f64,
}

/// Why the far-field sweep ran.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FarFieldTrigger {
    /// [`FarFieldWhen::Always`].
    Always,
    /// The sources found no usable candidate.
    NoLayer,
    /// The sources' usable candidates fell in more than one depth layer.
    SeveralLayers,
    /// No usable candidate lies within a pixel of the pixel.
    NoneAtPixel,
}

/// The far-field sweep's run.
#[derive(Debug, Clone, PartialEq)]
pub struct FarFieldRun {
    /// Why it ran.
    pub trigger: FarFieldTrigger,
    /// What it found and how long it took.
    pub report: SourceReport,
    /// How many readings its refit dropped.
    pub dropped: usize,
}

/// What a query did, step by step.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NearbyTracksReport {
    /// The matching sources that ran or were skipped, in order. A source the
    /// stopping rule left out is not listed.
    pub sources: Vec<SourceReport>,
    /// The source after which the stopping rule stopped, when it did.
    pub stopped_after: Option<NearbySource>,
    /// The far-field sweep, when it ran.
    pub far_field: Option<FarFieldRun>,
    /// How long the depth layers took, support and evidence included, in
    /// seconds.
    pub layers_seconds: f64,
    /// How long building the tracks for the bench took, in seconds.
    pub tracks_seconds: f64,
    /// How many built tracks repeat another track
    /// ([`NearbyTrack::duplicate_of`]).
    pub duplicates: usize,
}

/// The tracks near a pixel, their depth layers, and what the query did.
#[derive(Debug, Clone, PartialEq)]
pub struct NearbyTracks {
    /// The label every track's label starts with: [`nearby_group_label`], or
    /// the caller's [`NearbyTrackOptions::label`].
    pub group_label: String,
    /// Every track found, usable or not, in the order found: the sources in
    /// order, each in its own order, then the far-field readings.
    pub tracks: Vec<NearbyTrack>,
    /// The depth layers, nearest first; their members index into
    /// [`Self::tracks`].
    pub layers: Vec<DepthLayer>,
    /// What the query did.
    pub report: NearbyTracksReport,
}

impl NearbyTracks {
    /// The usable tracks that are not duplicates, in the order their labels
    /// run: by their layer's rank (by the layer's place, nearest first, when
    /// the layers are not ranked), then by their order in the layer.
    pub fn bench_order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.tracks.len())
            .filter(|&k| self.tracks[k].layer.is_some() && self.tracks[k].duplicate_of.is_none())
            .collect();
        order.sort_by_key(|&k| {
            let t = &self.tracks[k];
            let layer = t.layer.expect("filtered to tracks in a layer");
            (layer_rank(&self.layers, layer), t.order)
        });
        order
    }

    /// The rank-1 layer, when the layers are ranked and there is one.
    pub fn first_layer(&self) -> Option<&DepthLayer> {
        self.layers
            .iter()
            .find(|l| l.ranking.as_ref().is_some_and(|r| r.rank == 1))
    }
}

/// A layer's rank, or its place (1 for the nearest) when it is not ranked.
fn layer_rank(layers: &[DepthLayer], layer: usize) -> usize {
    layers[layer].ranking.as_ref().map_or(layer + 1, |r| r.rank)
}

/// Why no nearby tracks could be looked for.
#[derive(Debug, Clone, PartialEq)]
pub enum NearbyTracksError {
    /// The queried image is not one of the reconstruction's.
    NoSuchImage {
        /// The image asked about.
        image: u32,
        /// How many images the reconstruction holds.
        image_count: usize,
    },
    /// The pixel is not a place on the photograph.
    PixelOffImage {
        /// The pixel asked about.
        pixel: [f64; 2],
        /// The photograph's width, in px.
        width: u32,
        /// The photograph's height, in px.
        height: u32,
    },
    /// The queried image's lens maps no ray to the pixel: it is past the
    /// reach of the lens's map ([`DistanceRangeError::NoRay`]).
    NoRay {
        /// The queried image.
        image: u32,
        /// The pixel asked about.
        pixel: [f64; 2],
    },
    /// An input does not have one entry per image of the reconstruction.
    InputMismatch {
        /// Which input.
        input: &'static str,
        /// How many entries it has.
        got: usize,
        /// How many images the reconstruction holds.
        image_count: usize,
    },
    /// An image's descriptors are not row for row with its keypoints.
    RowMismatch {
        /// The image.
        image: u32,
        /// How many keypoints it has.
        keypoints: usize,
        /// How many descriptors it has.
        descriptors: usize,
    },
    /// The constellation query could not be made
    /// ([`NearbySourceError::ConstellationQuery`]).
    ConstellationQuery(String),
    /// [`NearbyTrackOptions::sources`] names the far-field sweep, which is not
    /// a matching source.
    NotAMatchingSource(NearbySource),
    /// [`NearbyTrackOptions::label`] is not one
    /// [`check_label`] accepts.
    Label(BenchError),
    /// The depth layers refused a candidate the finders gave
    /// ([`DepthLayerError::BadDistance`] or [`DepthLayerError::NanRange`]).
    Layers(DepthLayerError),
    /// A photograph could not be read.
    Photograph(PhotographReadError),
    /// The progress handle was cancelled.
    Cancelled,
}

impl std::fmt::Display for NearbyTracksError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSuchImage { image, image_count } => write!(
                f,
                "image {image} is not one of the reconstruction's {image_count} images"
            ),
            Self::PixelOffImage {
                pixel,
                width,
                height,
            } => write!(
                f,
                "the pixel ({:.1}, {:.1}) is not on the {width}x{height} photograph",
                pixel[0], pixel[1]
            ),
            Self::NoRay { image, pixel } => write!(
                f,
                "image {image}'s lens maps no ray to the pixel ({:.1}, {:.1})",
                pixel[0], pixel[1]
            ),
            Self::InputMismatch {
                input,
                got,
                image_count,
            } => write!(
                f,
                "{input} has {got} entries, but the reconstruction has {image_count} images"
            ),
            Self::RowMismatch {
                image,
                keypoints,
                descriptors,
            } => write!(
                f,
                "image {image} has {keypoints} keypoints but {descriptors} descriptors"
            ),
            Self::ConstellationQuery(message) => {
                write!(f, "the constellation query could not be made: {message}")
            }
            Self::NotAMatchingSource(source) => write!(
                f,
                "{source} is not a matching source; the far-field sweep runs after them"
            ),
            Self::Label(e) => e.fmt(f),
            Self::Layers(e) => e.fmt(f),
            Self::Photograph(e) => write!(f, "a photograph could not be read: {e}"),
            Self::Cancelled => write!(f, "finding the nearby tracks was cancelled"),
        }
    }
}

impl std::error::Error for NearbyTracksError {}

/// A cancelled read is the search's own [`NearbyTracksError::Cancelled`].
impl From<PhotographReadError> for NearbyTracksError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => Self::Cancelled,
            e => Self::Photograph(e),
        }
    }
}

impl From<NearbySourceError> for NearbyTracksError {
    fn from(e: NearbySourceError) -> Self {
        match e {
            NearbySourceError::NoSuchImage { image, image_count } => {
                Self::NoSuchImage { image, image_count }
            }
            NearbySourceError::PixelOffImage {
                pixel,
                width,
                height,
            } => Self::PixelOffImage {
                pixel,
                width,
                height,
            },
            NearbySourceError::InputMismatch {
                input,
                got,
                image_count,
            } => Self::InputMismatch {
                input,
                got,
                image_count,
            },
            NearbySourceError::RowMismatch {
                image,
                keypoints,
                descriptors,
            } => Self::RowMismatch {
                image,
                keypoints,
                descriptors,
            },
            NearbySourceError::ConstellationQuery(message) => Self::ConstellationQuery(message),
            NearbySourceError::Cancelled => Self::Cancelled,
        }
    }
}

impl From<FarFieldError> for NearbyTracksError {
    fn from(e: FarFieldError) -> Self {
        match e {
            FarFieldError::NoSuchImage { image, image_count } => {
                Self::NoSuchImage { image, image_count }
            }
            FarFieldError::PixelOffImage {
                pixel,
                width,
                height,
            } => Self::PixelOffImage {
                pixel,
                width,
                height,
            },
            FarFieldError::InputMismatch {
                input,
                got,
                image_count,
            } => Self::InputMismatch {
                input,
                got,
                image_count,
            },
            FarFieldError::Photograph(e) => Self::Photograph(e),
            FarFieldError::Cancelled => Self::Cancelled,
        }
    }
}

impl From<DepthLayerError> for NearbyTracksError {
    fn from(e: DepthLayerError) -> Self {
        match e {
            DepthLayerError::NoSuchImage { image, image_count } => {
                Self::NoSuchImage { image, image_count }
            }
            DepthLayerError::Photograph(e) => e.into(),
            DepthLayerError::BadDistance { .. } | DepthLayerError::NanRange { .. } => {
                Self::Layers(e)
            }
        }
    }
}

impl From<DistanceRangeError> for NearbyTracksError {
    fn from(e: DistanceRangeError) -> Self {
        match e {
            DistanceRangeError::NoSuchImage { image, image_count } => {
                Self::NoSuchImage { image, image_count }
            }
            DistanceRangeError::NoRay { image, pixel } => Self::NoRay { image, pixel },
        }
    }
}

/// The label a query's tracks share: the queried image's stem and the pixel,
/// rounded, `<stem>@<x>,<y>`, the form a cluster seeded at the pixel is
/// labelled with ([`ClusterSeed::label`]).
pub fn nearby_group_label(image_stem: &str, pixel: [f64; 2]) -> String {
    ClusterSeed::from_pixel(0, image_stem, pixel, 1.0).label()
}

/// One track's label: the group label, then the layer's rank and a letter for
/// the track's order in the layer (`a` first, `z` then `aa`), then for an
/// existing point ` pt <index>`: `frame_13@412,230 1a`,
/// `frame_13@412,230 2b pt 812`.
pub fn nearby_track_label(group: &str, rank: usize, order: usize, point: Option<u32>) -> String {
    let mut letters = Vec::new();
    let mut n = order + 1;
    while n > 0 {
        n -= 1;
        letters.push(b'a' + (n % 26) as u8);
        n /= 26;
    }
    letters.reverse();
    let letters = String::from_utf8(letters).expect("ASCII letters");
    match point {
        Some(point) => format!("{group} {rank}{letters} pt {point}"),
        None => format!("{group} {rank}{letters}"),
    }
}

/// What a source, or the far-field sweep, weighs when a find divides its bar.
///
/// The stages' weights are each one's share, in percent, of the time of a
/// query that runs every source, averaged over the four `test-data` ground
/// truths (`specs/core/bench/nearby-tracks-measurements.md` § "How a query's
/// time divides"). Guided matching's is for a query that finds no keypoint
/// rays cached, which is every query of the viewer: building them for every
/// image is most of its time. A query that finds them passes its share
/// quickly.
fn source_weight(source: NearbySource) -> f32 {
    match source {
        NearbySource::Points | NearbySource::Clusters => 0.5,
        NearbySource::Guided => 40.0,
        NearbySource::Constellation => 16.0,
        NearbySource::FarField => 7.0,
    }
}

/// What the depth layers weigh beside [`source_weight`].
const LAYERS_WEIGHT: f32 = 19.0;

/// What building the bench tracks weighs beside [`source_weight`], when there
/// are tracks to build.
const TRACKS_WEIGHT: f32 = 17.0;

/// Find the tracks near `pixel` in `image`: 3D points that several of the
/// photographs agree on, grouped into depth layers and ranked by how well the
/// pixel's own patch reads at each, each ready for the bench.
///
/// The matching sources run in [`NearbyTrackOptions::sources`]' order, a
/// source whose input `sources` lacks skipped and named in the report, until
/// the [`StopRule`] says there are enough. Every candidate gets its distance
/// range along its pixel's ray and its class; the far-field sweep then runs
/// when [`NearbyTrackOptions::far_field_when`] says so, each reading keeping
/// the range the sweep gave it (or its sightings' range once the refit moved
/// it). The usable tracks are grouped into depth layers and ranked; each gets
/// its layer and, when [`BenchTrackOptions::build`] is on and it is not an
/// existing point, a track-stage track built from its sightings. A built track
/// that repeats an existing point or a track before it in label order is
/// marked a duplicate ([`NearbyTrack::duplicate_of`]); every other usable
/// track gets its order in the layer and its label.
///
/// `views` holds one entry per image of `edited`, in its order, and every
/// photograph is read through `pool`. Nothing is committed.
///
/// Each stage reports to `progress` over a share of the bar of its own, which
/// it takes from what the stages before it left: a source with no input takes
/// none, and what a stage that turns out not to run would have had goes to the
/// stages after it. So the bar only moves forward, and is full when the call
/// returns its answer.
// The arguments are `build_track_at_pixel`'s.
#[allow(clippy::too_many_arguments)]
pub fn find_nearby_tracks(
    edited: &EditedReconstruction,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    sources: &NearbyTrackSources<'_>,
    image: u32,
    pixel: [f64; 2],
    options: &NearbyTrackOptions,
    progress: &Progress<'_>,
) -> Result<NearbyTracks, NearbyTracksError> {
    if let Some(label) = &options.label {
        check_label(label).map_err(NearbyTracksError::Label)?;
    }
    let image_count = edited.image_count();
    for (input, got) in [
        ("views", Some(views.len())),
        (
            "clusters",
            sources.clusters.map(MatchesClusters::image_count),
        ),
        ("keypoints", sources.guided.map(|g| g.keypoints.len())),
        ("descriptors", sources.guided.map(|g| g.descriptors.len())),
        ("keypoint rays", sources.guided.map(|g| g.rays.len())),
        ("keypoints", sources.sift_index.map(|s| s.keypoints.len())),
        (
            "forest",
            sources
                .sift_index
                .map(|s| s.forest.image_count().unwrap_or(0)),
        ),
    ] {
        if let Some(got) = got.filter(|&got| got != image_count) {
            return Err(NearbyTracksError::InputMismatch {
                input,
                got,
                image_count,
            });
        }
    }
    let Some(view) = views.get(image as usize) else {
        return Err(NearbyTracksError::NoSuchImage { image, image_count });
    };
    let (width, height) = (view.camera.width, view.camera.height);
    let on_photo = pixel.iter().all(|c| c.is_finite())
        && pixel[0] >= 0.0
        && pixel[1] >= 0.0
        && pixel[0] < f64::from(width)
        && pixel[1] < f64::from(height);
    if !on_photo {
        return Err(NearbyTracksError::PixelOffImage {
            pixel,
            width,
            height,
        });
    }
    if let Some(&source) = options
        .sources
        .iter()
        .find(|&&s| s == NearbySource::FarField)
    {
        return Err(NearbyTracksError::NotAMatchingSource(source));
    }
    let cancelled = |_| NearbyTracksError::Cancelled;

    let spread = camera_spread(views);
    let cq = ViewCamera::new(view);
    let classify = |range: [f64; 2]| classify_range(range, spread, &options.range);
    let mut tracks: Vec<NearbyTrack> = Vec::new();
    let mut report = NearbyTracksReport::default();

    // Which stages run is learned on the way: the stopping rule can end the
    // sources early, and the sweep waits on what they found. So each stage
    // splits what is left of the bar between itself and the stages that may
    // still follow it, rather than all of them splitting it up front, and a
    // stage that does not run leaves no gap.
    let mut left = *progress;
    let weight = |source| match sources.missing(source) {
        Some(_) => 0.0,
        None => source_weight(source),
    };
    let build_weight = if options.tracks.build {
        TRACKS_WEIGHT
    } else {
        0.0
    };
    let sweep_weight = match options.far_field_when {
        FarFieldWhen::Never => 0.0,
        FarFieldWhen::Needed | FarFieldWhen::Always => source_weight(NearbySource::FarField),
    };

    for (n, &source) in options.sources.iter().enumerate() {
        progress.check_cancel().map_err(cancelled)?;
        let later: f32 = options.sources[n + 1..].iter().map(|&s| weight(s)).sum();
        let [share, after] = left.split([
            weight(source),
            later + sweep_weight + LAYERS_WEIGHT + build_weight,
        ]);
        left = after;
        let phase = share.phase(source.name());
        let start = Instant::now();
        if let Some(missing) = sources.missing(source) {
            report.sources.push(SourceReport {
                source,
                found: 0,
                skipped: Some(missing),
                seconds: start.elapsed().as_secs_f64(),
                range_seconds: 0.0,
            });
        } else {
            let found = run_source(
                edited, views, sources, source, image, pixel, options, &phase,
            )?;
            let ranged = Instant::now();
            let n = found.len();
            for c in found {
                let range = c.range(views, options.range.tolerance_px)?;
                tracks.push(unplaced(
                    c.ray_distance(views)?,
                    range,
                    classify(range),
                    c.point,
                    NearbyFinding::Candidate(c),
                ));
            }
            report.sources.push(SourceReport {
                source,
                found: n,
                skipped: None,
                seconds: start.elapsed().as_secs_f64(),
                range_seconds: ranged.elapsed().as_secs_f64(),
            });
        }
        share.set_fraction(1.0);
        let close = tracks
            .iter()
            .filter(|t| t.usable() && t.distance_px() <= options.enough_px)
            .count();
        if options.stop == StopRule::Enough && close >= options.enough_count {
            report.stopped_after = Some(source);
            break;
        }
    }

    let trigger = match options.far_field_when {
        FarFieldWhen::Never => None,
        FarFieldWhen::Always => Some(FarFieldTrigger::Always),
        FarFieldWhen::Needed => {
            let grouped = group_count(views, pool, image, pixel, &tracks, &left)?;
            if grouped == 0 {
                Some(FarFieldTrigger::NoLayer)
            } else if grouped > 1 {
                Some(FarFieldTrigger::SeveralLayers)
            } else if !tracks
                .iter()
                .any(|t| t.usable() && t.distance_px() <= AT_PIXEL_PX)
            {
                Some(FarFieldTrigger::NoneAtPixel)
            } else {
                None
            }
        }
    };
    if let Some(trigger) = trigger {
        progress.check_cancel().map_err(cancelled)?;
        let [share, after] = left.split([sweep_weight, LAYERS_WEIGHT + build_weight]);
        left = after;
        let start = Instant::now();
        let sweep = far_field_sweep(
            edited,
            views,
            pool,
            image,
            pixel,
            &options.far_field,
            &share,
        )?;
        let ranged = Instant::now();
        let n = sweep.readings.len();
        for r in sweep.readings {
            let distance = ray_distance(&cq, r.query_pixel, &r.position, r.at_infinity);
            let range = match r.range {
                Some(range) => range,
                None => distance_range(
                    views,
                    image,
                    r.query_pixel,
                    &r.views,
                    distance,
                    options.range.tolerance_px,
                )?,
            };
            tracks.push(unplaced(
                distance,
                range,
                classify(range),
                None,
                NearbyFinding::FarField(Box::new(r)),
            ));
        }
        report.far_field = Some(FarFieldRun {
            trigger,
            report: SourceReport {
                source: NearbySource::FarField,
                found: n,
                skipped: None,
                seconds: start.elapsed().as_secs_f64(),
                range_seconds: ranged.elapsed().as_secs_f64(),
            },
            dropped: sweep.dropped.len(),
        });
        share.set_fraction(1.0);
    }

    progress.check_cancel().map_err(cancelled)?;
    // Only a usable track that is not an existing point is built.
    let any_to_build = tracks.iter().any(|t| t.usable() && t.point.is_none());
    let build_weight = if any_to_build { build_weight } else { 0.0 };
    let [layers_share, tracks_share] = left.split([LAYERS_WEIGHT, build_weight]);
    let start = Instant::now();
    let found = {
        let phase = layers_share.phase("depth layers");
        let candidates: Vec<LayerCandidate<'_>> =
            tracks.iter().map(NearbyTrack::layer_candidate).collect();
        depth_layers(
            views,
            pool,
            image,
            pixel,
            &candidates,
            &options.layers,
            &phase,
        )?
    };
    report.layers_seconds = start.elapsed().as_secs_f64();
    layers_share.set_fraction(1.0);
    for (t, support) in tracks.iter_mut().zip(found.support) {
        t.support = support;
    }
    let layers = found.layers;

    // Each layer's members by distance from the pixel, nearest first; a
    // stable sort, so members at one distance keep the layer's order.
    let placed: Vec<Vec<usize>> = layers
        .iter()
        .map(|layer| {
            let mut members = layer.members.clone();
            members.sort_by(|&a, &b| tracks[a].distance_px().total_cmp(&tracks[b].distance_px()));
            members
        })
        .collect();
    for (n, members) in placed.iter().enumerate() {
        for &k in members {
            tracks[k].layer = Some(n);
        }
    }

    let start = Instant::now();
    if options.tracks.build {
        let failure = ReadFailure::default();
        let phase = tracks_share.phase("bench tracks");
        let stem = image_stem(edited, image);
        let todo: Vec<usize> = (0..tracks.len())
            .filter(|&k| tracks[k].layer.is_some() && tracks[k].point.is_none())
            .collect();
        // Each track is built on its own, so they are built side by side; the
        // steps inside a build are small enough that this is where the
        // parallelism pays.
        let built: Vec<Result<EditableTrack, String>> = todo
            .par_iter()
            .map(|&k| {
                if progress.is_cancelled() {
                    return Err("cancelled".to_string());
                }
                bench_track(
                    edited,
                    views,
                    pool,
                    &failure,
                    &stem,
                    tracks[k].sightings(),
                    options.tracks.radius_px,
                    &phase,
                )
            })
            .collect();
        progress.check_cancel().map_err(cancelled)?;
        // A build whose reads failed counts as a refused track, so the
        // failure is the search's answer.
        failure.check()?;
        for (k, track) in todo.into_iter().zip(built) {
            tracks[k].track = Some(track);
        }
        // Every track in a layer, in the order the labels run.
        let mut by_rank: Vec<usize> = (0..layers.len()).collect();
        by_rank.sort_by_key(|&n| layer_rank(&layers, n));
        let in_label_order: Vec<usize> = by_rank
            .into_iter()
            .flat_map(|n| placed[n].iter().copied())
            .collect();
        report.duplicates = mark_duplicates(views, &mut tracks, &in_label_order);
    }
    report.tracks_seconds = start.elapsed().as_secs_f64();

    let group_label = options
        .label
        .clone()
        .unwrap_or_else(|| nearby_group_label(&image_stem(edited, image), pixel));
    for (n, members) in placed.iter().enumerate() {
        let rank = layer_rank(&layers, n);
        let kept: Vec<usize> = members
            .iter()
            .copied()
            .filter(|&k| tracks[k].duplicate_of.is_none())
            .collect();
        for (order, k) in kept.into_iter().enumerate() {
            let t = &mut tracks[k];
            t.order = Some(order);
            t.label = Some(nearby_track_label(&group_label, rank, order, t.point));
        }
    }

    progress.set_fraction(1.0);
    Ok(NearbyTracks {
        group_label,
        tracks,
        layers,
        report,
    })
}

/// A track found, before it is placed in a layer.
fn unplaced(
    distance: f64,
    range: [f64; 2],
    class: RangeClass,
    point: Option<u32>,
    finding: NearbyFinding,
) -> NearbyTrack {
    NearbyTrack {
        finding,
        distance,
        range,
        class,
        support: 0,
        layer: None,
        order: None,
        label: None,
        point,
        track: None,
        duplicate_of: None,
    }
}

/// Sightings, `(image, pixel)`.
type Sightings = Vec<(u32, [f64; 2])>;

/// Mark each built track that repeats another as a duplicate of it, walking
/// `in_label_order` (every track in a layer, in the order the labels run),
/// and return how many were marked.
///
/// A built track repeats an existing point when its `in` sightings are that
/// point's observations ([`same_sightings`]), wherever the point sits in the
/// order, since the reconstruction already has the point; otherwise it repeats
/// the first track before it whose built track has the same `in` sightings. A
/// track whose build failed is compared with nothing.
fn mark_duplicates(
    views: &[ProjectedImage<'_>],
    tracks: &mut [NearbyTrack],
    in_label_order: &[usize],
) -> usize {
    let points: Vec<usize> = in_label_order
        .iter()
        .copied()
        .filter(|&k| tracks[k].point.is_some())
        .collect();
    // Each built track kept so far, with its `in` sightings.
    let mut kept: Vec<(usize, Sightings)> = Vec::new();
    let mut marked = 0;
    for &k in in_label_order {
        let Some(Ok(built)) = &tracks[k].track else {
            continue;
        };
        let Some(sightings) = in_sightings(built) else {
            continue;
        };
        let repeats = points
            .iter()
            .copied()
            .find(|&p| same_sightings(views, tracks[p].sightings(), &sightings))
            .or_else(|| {
                kept.iter()
                    .find(|(_, s)| same_sightings(views, s, &sightings))
                    .map(|&(j, _)| j)
            });
        match repeats {
            Some(j) => {
                tracks[k].duplicate_of = Some(j);
                marked += 1;
            }
            None => kept.push((k, sightings)),
        }
    }
    marked
}

/// A built track's `in` sightings, `(image, keypoint)`: the pixels a commit
/// writes. `None` when an `in` observation has no keypoint.
fn in_sightings(track: &EditableTrack) -> Option<Sightings> {
    track
        .observations
        .iter()
        .filter(|o| o.verdict == Verdict::In)
        .map(|o| {
            let kp = o.track.as_ref()?.keypoint?;
            Some((o.image, [f64::from(kp[0]), f64::from(kp[1])]))
        })
        .collect()
}

/// Run the matching source `source`, whose inputs are all present, under
/// `progress`, the phase the caller opened for it.
#[allow(clippy::too_many_arguments)]
fn run_source(
    edited: &EditedReconstruction,
    views: &[ProjectedImage<'_>],
    sources: &NearbyTrackSources<'_>,
    source: NearbySource,
    image: u32,
    pixel: [f64; 2],
    options: &NearbyTrackOptions,
    progress: &Progress<'_>,
) -> Result<Vec<NearbyCandidate>, NearbySourceError> {
    match source {
        NearbySource::Points => {
            nearby_points(edited, views, image, pixel, &options.points, progress)
        }
        NearbySource::Clusters => nearby_cluster_tracks(
            views,
            sources.clusters.expect("checked by `missing`"),
            image,
            pixel,
            &options.clusters,
            progress,
        ),
        NearbySource::Guided => guided_matches(
            views,
            &sources.guided.expect("checked by `missing`"),
            image,
            pixel,
            &options.guided,
            progress,
        ),
        NearbySource::Constellation => constellation_seeds(
            edited,
            views,
            &sources.sift_index.expect("checked by `missing`"),
            image,
            pixel,
            &options.constellation,
            progress,
        ),
        NearbySource::FarField => unreachable!("refused before the sources run"),
    }
}

/// How many depth layers the usable tracks so far fall into: the grouping
/// alone, which reads no photograph.
fn group_count(
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    image: u32,
    pixel: [f64; 2],
    tracks: &[NearbyTrack],
    progress: &Progress<'_>,
) -> Result<usize, DepthLayerError> {
    let candidates: Vec<LayerCandidate<'_>> =
        tracks.iter().map(NearbyTrack::layer_candidate).collect();
    let grouping = DepthLayerOptions {
        evidence: false,
        ..DepthLayerOptions::default()
    };
    Ok(
        depth_layers(views, pool, image, pixel, &candidates, &grouping, progress)?
            .layers
            .len(),
    )
}

/// A track-stage track at `sightings`, the queried image's first: a cluster
/// seeded at its pixel there, with every other sighting added `in` by hand,
/// upgraded to the track stage, which triangulates and fits it.
#[allow(clippy::too_many_arguments)]
fn bench_track(
    edited: &EditedReconstruction,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    failure: &ReadFailure,
    stem: &str,
    sightings: &[(u32, [f64; 2])],
    radius_px: f64,
    progress: &Progress<'_>,
) -> Result<EditableTrack, String> {
    let (image, pixel) = sightings[0];
    let seed = ClusterSeed::from_pixel(image, stem, pixel, radius_px);
    let track = seed_cluster_with(&seed, &Thresholds::default())?;
    upgrade_sightings(
        edited,
        views,
        pool,
        failure,
        track,
        &sightings[1..],
        progress,
    )
}
