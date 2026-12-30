// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Expand the views of every track of a reconstruction: for each point, what
//! Track View's *Geometry Search* and its descriptor search, the evaluation
//! that follows them and *Commit* do to a track put on the bench from it,
//! with every observation it has kept, written back as one new value.
//!
//! `specs/core/bench/expand-track-views.md` is the design. A point's
//! expansion is five bench steps: [`track_of_point`] builds its track,
//! [`search_geometry`] adds each image the geometry admits as an
//! observation, [`search_descriptors`] adds each image the SIFT index finds
//! the patch in, looked for around the place its warp gives as
//! [`place_search_candidates`](super::search::place_search_candidates) does,
//! [`evaluate_rendering_bitmap`] scores the added observations
//! and turns in the ones that clear the track's thresholds, and
//! `point_record` builds the record a commit would write. What this module
//! adds is the loop, the rule for a point a step refuses, the count of what
//! each source of views added, and the write, which replaces each grown
//! point at its own index.

use std::sync::Arc;

use rayon::prelude::*;

use sfmtool_params::{Params, PerPoint};

use crate::camera::sampler::RegionPool;
use crate::camera::PhotographReadError;
use crate::features::kdforest::radius_for_feature_count;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::view_selection::ViewSelectParams;
use crate::patch::PatchCounter;
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::bulk_point_order::BulkPointOrder;
use crate::reconstruction::data::SfmrReconstruction;
use crate::reconstruction::edited::{EditedReconstruction, PointRecord};
use crate::{progress_info, progress_note};

use super::commit::{point_record, CommitError};
use super::evaluate::{evaluate_rendering_bitmap, EvaluateError};
use super::fit::FitOptions;
use super::geometry_search::{
    moved_text, placement_text, search_geometry, GeometryMatch, GeometrySearchError,
    GeometrySearchOptions, MOVED_PX,
};
use super::read_failure::ReadFailure;
use super::refit_points::{
    check_edited_value, check_preconditions, stored_in_record_order, RefitPointsError,
};
use super::search::place::{move_candidate, place_warped, SearchPlacement, SearchStart};
use super::search::{search_descriptors, Found, SearchError, SearchOptions};
use super::steps::{add_observation, track_of_point, ObservationSeed};
use super::track::{
    EditableTrack, Provenance, Stage, Verdict, BENCH_GEOMETRY_SEARCH_MIN_RELATIVE_ZNCC_LONG_MOVE,
};
use super::track_at_pixel::SiftIndexSource;

/// How many times a point's track is evaluated again while an evaluation's
/// repaint has moved a verdict
/// ([`EditableTrack::repainted`]). An evaluation of a track that carries the
/// repaint's mark does not repaint unless its bitmap moves, so one further
/// reading settles nearly every track; the bound stops a track whose bitmap
/// keeps moving.
const MAX_EVALUATIONS: usize = 4;

/// The geometry as a source of views: for each track, the images the
/// reconstruction's cameras say see its patch and whose photographs agree
/// with it. What [`search_geometry`] asks for one track.
#[derive(Debug, Clone, PartialEq, Params)]
pub struct GeometryViewSourceOptions {
    /// Ask the geometry for views: project each patch into every image, look
    /// for it in the photograph around that place, and take each image that
    /// sees the patch from its front and whose photograph agrees with the
    /// track's own views.
    pub enabled: bool,
    /// The fraction of a track's own self-agreement that an image's ZNCC to
    /// the track's reference appearance has to reach for the geometry to
    /// admit it. Geometry Search's bar, at its default.
    #[param(show_if = "enabled", range = 0.0..=1.0)]
    pub min_relative_zncc: f64,
    /// The fraction of a track's own self-agreement an image has to reach as
    /// well where the patch was found further from its projection than half
    /// the distance the search looks. Geometry Search's bar for a long move,
    /// at its default.
    #[param(show_if = "enabled", range = 0.0..=1.0)]
    pub min_relative_zncc_long_move: f64,
}

impl Default for GeometryViewSourceOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            // The default of the bar a track on the bench carries
            // (`Thresholds::geometry_search_min_relative_zncc`), read from
            // the same place.
            min_relative_zncc: ViewSelectParams::default().min_relative_zncc,
            min_relative_zncc_long_move: BENCH_GEOMETRY_SEARCH_MIN_RELATIVE_ZNCC_LONG_MOVE,
        }
    }
}

/// The workspace's SIFT index as a source of views: for each track, the
/// images in which the index finds the keypoints around the track's reference
/// observation under one affine warp. What [`search_descriptors`] asks for
/// one track.
#[derive(Debug, Clone, PartialEq, Params)]
pub struct SiftIndexViewSourceOptions {
    /// Ask the SIFT index for views: query it with the keypoints around
    /// each track's reference observation, and take each image whose matches
    /// agree on one affine warp, at the place around the pixel the warp
    /// carries the observation to where the photograph shows the patch. A run
    /// with no index to read skips this source and says so.
    pub enabled: bool,
    /// How many of the image's keypoints the query is made with: the
    /// constellation is taken from the radius around the observation that
    /// holds about this many of them.
    #[param(show_if = "enabled", range = 1..=100000)]
    pub constellation_target: usize,
    /// The fewest of those keypoints whose matches in an image have to agree
    /// on one affine warp for the index to propose the image.
    #[param(show_if = "enabled", range = 3..=100000)]
    pub min_inliers: usize,
}

/// The default [`SiftIndexViewSourceOptions::constellation_target`], the
/// constellation size the descriptor search's radius rule is stated at
/// ([`radius_for_feature_count`]).
const DEFAULT_CONSTELLATION_TARGET: usize = 50;

impl Default for SiftIndexViewSourceOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            constellation_target: DEFAULT_CONSTELLATION_TARGET,
            // The descriptor search's own default.
            min_inliers: SearchOptions::default().min_inliers,
        }
    }
}

/// How a whole-reconstruction view expansion runs: one group of settings per
/// source of views, each with its own switch.
#[derive(Debug, Clone, PartialEq, Default, Params)]
pub struct ExpandTrackViewsOptions {
    /// The geometry as a source of views, on by default.
    pub geometry: GeometryViewSourceOptions,
    /// The workspace's SIFT index as a source of views, on by default.
    #[param(label = "SIFT index")]
    pub sift_index: SiftIndexViewSourceOptions,
}

/// Why a run has no SIFT index to read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, sfmtool_params::Values)]
pub enum SiftIndexAbsent {
    /// The workspace has no index of the features the reconstruction's images
    /// have now, and the run does not build one.
    NotBuilt,
    /// No image of the reconstruction has a `.sift` file, or none of the files
    /// holds a feature, and the run extracts none, so there is nothing to
    /// index.
    NoFeatures,
    /// The `.sift` files or the index cannot be written, as in a read-only
    /// workspace.
    NotWritable,
}

impl ExpandTrackViewsOptions {
    /// Whether the options name a source of views and each source's settings
    /// are ones it takes.
    ///
    /// # Errors
    ///
    /// [`ExpandTrackViewsError::NoSource`] where every source is off,
    /// [`ExpandTrackViewsError::BadMinRelativeZncc`] where the geometry's bar
    /// is not a number in `0 ..= 1`,
    /// [`ExpandTrackViewsError::BadMinRelativeZnccLongMove`] where its bar for
    /// a long move is not,
    /// [`ExpandTrackViewsError::BadConstellationTarget`] where the SIFT
    /// index's constellation target is zero, and
    /// [`ExpandTrackViewsError::BadMinInliers`] where its fewest inliers are
    /// under the three matches an affine warp is fitted to.
    pub fn check(&self) -> Result<(), ExpandTrackViewsError> {
        if !self.geometry.enabled && !self.sift_index.enabled {
            return Err(ExpandTrackViewsError::NoSource);
        }
        let bar = self.geometry.min_relative_zncc;
        if !(0.0..=1.0).contains(&bar) {
            return Err(ExpandTrackViewsError::BadMinRelativeZncc(bar));
        }
        let bar = self.geometry.min_relative_zncc_long_move;
        if !(0.0..=1.0).contains(&bar) {
            return Err(ExpandTrackViewsError::BadMinRelativeZnccLongMove(bar));
        }
        if self.sift_index.constellation_target == 0 {
            return Err(ExpandTrackViewsError::BadConstellationTarget(0));
        }
        if self.sift_index.min_inliers < MIN_INLIERS_FLOOR {
            return Err(ExpandTrackViewsError::BadMinInliers(
                self.sift_index.min_inliers,
            ));
        }
        Ok(())
    }
}

/// The fewest [`SiftIndexViewSourceOptions::min_inliers`] a run takes: the
/// three matches an affine warp is fitted to.
const MIN_INLIERS_FLOOR: usize = 3;

/// Why a point was left as it was.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Values)]
pub enum ExpandTrackViewsSkip {
    /// The point has no observation, so there is no appearance to search
    /// with.
    NoObservations,
    /// The point carries no patch frame to project into the images.
    NoPatchFrame,
    /// A source's search refused the point for another reason, such as an
    /// observation with no keypoint for the geometry, or a SIFT index that
    /// cannot be read; the sentence is the search's.
    SearchRefused(String),
    /// The evaluation refused the grown track, such as one whose views would
    /// take more memory than an evaluation may hold; the sentence is the
    /// evaluation's.
    EvaluationRefused(String),
    /// The evaluation turned out an observation the point already had,
    /// which it does to one it finds off its photograph. A run removes no
    /// observation, so the point keeps every column it had.
    ObservationTurnedOut,
    /// The grown track has no bitmap to commit, in a value that stores one
    /// per point.
    NoBitmap,
    /// The record of the grown track was refused; the sentence is the
    /// commit's.
    CommitRefused(String),
}

/// What an expansion did to one point.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Values)]
pub enum ExpandTrackViewsOutcome {
    /// The sources were asked about the point.
    Searched {
        /// How many images the sources admitted that the track did not
        /// observe: the candidate images the evaluation judged. An image
        /// both sources proposed is one of them, with a candidate
        /// observation at each source's place.
        candidates: usize,
        /// How many of them the evaluation turned in, which the run wrote
        /// as observations of the point.
        added: usize,
        /// The images of the added observations, ascending.
        added_images: Vec<u32>,
        /// How many of the added observations are in an image that the
        /// geometry proposed and the SIFT index did not, or in an image
        /// that both proposed at places they disagree on, where the one
        /// place an observation is added at is the geometry's.
        added_by_geometry: usize,
        /// How many are in an image that the SIFT index proposed and the
        /// geometry did not. An image that both proposed at places they
        /// disagree on adds none: the index's place in it is further from
        /// the patch centre's projection than the largest reprojection
        /// error the evaluation takes in, so the evaluation leaves it out.
        added_by_sift_index: usize,
        /// How many are in an image that both proposed, at places they agree
        /// on.
        added_by_both: usize,
        /// How many images both sources proposed at places they disagree on:
        /// the place the index puts the patch at is further from the patch
        /// centre's projection, where the geometry's search starts, than the
        /// largest reprojection error the track's thresholds take in, by the
        /// distance a reprojection error is, which on an `EQUIRECTANGULAR`
        /// camera goes the shorter way round the panorama. They are counted
        /// whether or not the evaluation took the candidate in.
        source_disagreements: usize,
        /// How many of the added observations stand where the geometry found
        /// the patch half a texel or more from the patch centre's projection.
        added_moved: usize,
        /// The furthest an added observation of the geometry's stands from
        /// the patch centre's projection, in patch-grid px; `0` with none.
        largest_move_px: f64,
        /// How many images the geometry refused because the best match was on
        /// the edge of the distance it looks, where the true place may be
        /// outside it. None of them is one of `candidates` unless the SIFT
        /// index proposed it.
        refused_at_edge: usize,
        /// How many of the added observations stand where the patch was found
        /// half a texel or more from the pixel the index's warp gives.
        added_sift_index_moved: usize,
        /// The furthest an added observation of the index's stands from the
        /// pixel its warp gives, in patch-grid px; `0` with none.
        largest_sift_index_move_px: f64,
    },
    /// The point was left as it was, and keeps every column it had.
    Skipped {
        /// Why.
        why: ExpandTrackViewsSkip,
    },
}

/// One point's status: what the expansion did to it.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Values)]
pub struct ExpandedTrack {
    /// What happened to it.
    pub outcome: ExpandTrackViewsOutcome,
}

/// How many points a run skipped, by why ([`ExpandTrackViewsSkip`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, sfmtool_params::Values)]
pub struct ExpandTrackViewsSkipCounts {
    /// Points with no observation.
    pub no_observations: usize,
    /// Points with no patch frame.
    pub no_patch_frame: usize,
    /// Points the geometry search refused for another reason.
    pub search_refused: usize,
    /// Points whose grown track the evaluation refused.
    pub evaluation_refused: usize,
    /// Points an observation of which the evaluation turned out.
    pub observation_turned_out: usize,
    /// Points whose grown track had no bitmap to commit.
    pub no_bitmap: usize,
    /// Points whose record was refused.
    pub commit_refused: usize,
}

impl ExpandTrackViewsSkipCounts {
    /// The points skipped for any reason.
    pub fn total(&self) -> usize {
        self.no_observations
            + self.no_patch_frame
            + self.search_refused
            + self.evaluation_refused
            + self.observation_turned_out
            + self.no_bitmap
            + self.commit_refused
    }

    /// Count one point skipped for `why`.
    fn add(&mut self, why: &ExpandTrackViewsSkip) {
        let count = match why {
            ExpandTrackViewsSkip::NoObservations => &mut self.no_observations,
            ExpandTrackViewsSkip::NoPatchFrame => &mut self.no_patch_frame,
            ExpandTrackViewsSkip::SearchRefused(_) => &mut self.search_refused,
            ExpandTrackViewsSkip::EvaluationRefused(_) => &mut self.evaluation_refused,
            ExpandTrackViewsSkip::ObservationTurnedOut => &mut self.observation_turned_out,
            ExpandTrackViewsSkip::NoBitmap => &mut self.no_bitmap,
            ExpandTrackViewsSkip::CommitRefused(_) => &mut self.commit_refused,
        };
        *count += 1;
    }
}

/// What one expansion did, point by point, with the totals over the points.
///
/// [`Self::points`] is the record. Every other field is a sum over it, or a
/// maximum for [`Self::largest_move_px`] and
/// [`Self::largest_sift_index_move_px`], as [`Self::of_points`] reads them.
#[derive(Debug, Clone, PartialEq, Default, sfmtool_params::Values)]
pub struct ExpandTrackViewsReport {
    /// One status per point of the reconstruction the run returned.
    pub points: PerPoint<ExpandedTrack>,
    /// Points the sources were asked about: every point not skipped.
    pub searched: usize,
    /// Points that gained an observation.
    pub expanded: usize,
    /// Candidate images the sources admitted, over every point.
    pub candidates: usize,
    /// Observations added, over every point.
    pub added: usize,
    /// Of them, those in images only the geometry proposed or the two
    /// sources proposed at places they disagree on, over every point.
    pub added_by_geometry: usize,
    /// Of them, those only the SIFT index proposed, over every point.
    pub added_by_sift_index: usize,
    /// Of them, those both sources proposed at places they agree on, over
    /// every point.
    pub added_by_both: usize,
    /// Images both sources proposed at places they disagree on, over every
    /// point.
    pub source_disagreements: usize,
    /// Of the observations added, those that stand where the geometry found
    /// the patch half a texel or more from its projection, over every point.
    pub added_moved: usize,
    /// The furthest any of the geometry's stands from the projection, in
    /// patch-grid px.
    pub largest_move_px: f64,
    /// Images the geometry refused at the edge of its search, over every
    /// point.
    pub refused_at_edge: usize,
    /// Of the observations added, those that stand where the patch was found
    /// half a texel or more from the pixel the index's warp gives, over every
    /// point.
    pub added_sift_index_moved: usize,
    /// The furthest any of the index's stands from that pixel, in patch-grid
    /// px.
    pub largest_sift_index_move_px: f64,
    /// Why the SIFT index was not asked although its source is switched on;
    /// `None` where it was asked, and where its source is switched off.
    pub sift_index_skipped: Option<SiftIndexAbsent>,
    /// Points skipped, by why.
    pub skipped: ExpandTrackViewsSkipCounts,
}

impl ExpandTrackViewsReport {
    /// The report of `points`, one status per point in index order, with its
    /// totals read off them and no SIFT index skipped.
    pub fn of_points(points: Vec<ExpandedTrack>) -> Self {
        let mut report = ExpandTrackViewsReport::default();
        for point in &points {
            match &point.outcome {
                ExpandTrackViewsOutcome::Searched {
                    candidates,
                    added,
                    added_images: _,
                    added_by_geometry,
                    added_by_sift_index,
                    added_by_both,
                    source_disagreements,
                    added_moved,
                    largest_move_px,
                    refused_at_edge,
                    added_sift_index_moved,
                    largest_sift_index_move_px,
                } => {
                    report.searched += 1;
                    report.expanded += usize::from(*added > 0);
                    report.candidates += candidates;
                    report.added += added;
                    report.added_by_geometry += added_by_geometry;
                    report.added_by_sift_index += added_by_sift_index;
                    report.added_by_both += added_by_both;
                    report.source_disagreements += source_disagreements;
                    report.added_moved += added_moved;
                    report.largest_move_px = report.largest_move_px.max(*largest_move_px);
                    report.refused_at_edge += refused_at_edge;
                    report.added_sift_index_moved += added_sift_index_moved;
                    report.largest_sift_index_move_px = report
                        .largest_sift_index_move_px
                        .max(*largest_sift_index_move_px);
                }
                ExpandTrackViewsOutcome::Skipped { why } => report.skipped.add(why),
            }
        }
        report.points = PerPoint::of_every_element(points);
        report
    }

    /// What the geometry's placement of the candidates did, in the words of a
    /// geometry search's own sentence, as `2 moved up to 3.0 texels, 1 refused
    /// at the edge of the search`. `None` where no added observation moved and
    /// no image was refused.
    pub fn placement_text(&self) -> Option<String> {
        placement_text(self.added_moved, self.largest_move_px, self.refused_at_edge)
    }

    /// How many of the index's added observations moved from the pixels its
    /// warps give and how far, in the words of a descriptor search's own
    /// sentence, as `2 moved up to 4.1 texels`. `None` where none did.
    pub fn sift_index_placement_text(&self) -> Option<String> {
        moved_text(self.added_sift_index_moved, self.largest_sift_index_move_px)
    }

    /// The status of the point at `index`, or `None` where no point is.
    pub fn point(&self, index: u32) -> Option<&ExpandedTrack> {
        self.points.get(index)
    }
}

/// Why an expansion produced nothing. Each refusal is read before the copy
/// is taken, so the run writes nothing.
#[derive(Debug, Clone, PartialEq)]
pub enum ExpandTrackViewsError {
    /// Every source of views is switched off
    /// ([`GeometryViewSourceOptions::enabled`],
    /// [`SiftIndexViewSourceOptions::enabled`]), so there is nothing to ask.
    NoSource,
    /// [`GeometryViewSourceOptions::min_relative_zncc`] is not a number in
    /// `0 ..= 1`.
    BadMinRelativeZncc(f64),
    /// [`GeometryViewSourceOptions::min_relative_zncc_long_move`] is not a
    /// number in `0 ..= 1`.
    BadMinRelativeZnccLongMove(f64),
    /// [`SiftIndexViewSourceOptions::constellation_target`] is zero.
    BadConstellationTarget(usize),
    /// [`SiftIndexViewSourceOptions::min_inliers`] is under three.
    BadMinInliers(usize),
    /// The SIFT index handed in is not one of the value's images: it holds
    /// keypoints for another count of images, its rows are matched to another
    /// count, or none of its rows is one of the images.
    SiftIndexImages {
        /// How many images the index's keypoints are of.
        keypoints: usize,
        /// How many images the index's rows are matched to
        /// ([`SiftIndexRows`](super::SiftIndexRows)), `0` where no row is one
        /// of them.
        forest: usize,
        /// How many the value holds.
        expected: usize,
    },
    /// The value's observations are `.sift` feature indexes (a `sift_files`
    /// value), and an added observation is a keypoint and not a feature, so
    /// an expansion, like a commit ([`CommitError::NotEmbeddedPatches`]),
    /// needs an `embedded_patches` value.
    NoKeypoints,
    /// The points carry no patch frame to project into the images.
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
    /// A photograph could not be read, so nothing was written.
    Photograph(PhotographReadError),
    /// The caller asked the run to stop, so nothing was written.
    Cancelled,
}

impl std::fmt::Display for ExpandTrackViewsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ExpandTrackViewsError::NoSource => write!(
                f,
                "no source of views is switched on, so there is nothing to ask for views"
            ),
            ExpandTrackViewsError::BadMinRelativeZncc(bar) => write!(
                f,
                "the geometry's minimum relative ZNCC is {bar}, and it takes a number from 0 \
                 to 1"
            ),
            ExpandTrackViewsError::BadMinRelativeZnccLongMove(bar) => write!(
                f,
                "the geometry's minimum relative ZNCC for a long move is {bar}, and it takes a \
                 number from 0 to 1"
            ),
            ExpandTrackViewsError::BadConstellationTarget(target) => write!(
                f,
                "the SIFT index's constellation target is {target}, and it takes a count of \
                 keypoints from 1"
            ),
            ExpandTrackViewsError::BadMinInliers(count) => write!(
                f,
                "the SIFT index's minimum inliers is {count}, and it takes a count from \
                 {MIN_INLIERS_FLOOR}, the matches an affine warp is fitted to"
            ),
            ExpandTrackViewsError::SiftIndexImages {
                keypoints,
                forest,
                expected,
            } => write!(
                f,
                "the SIFT index has keypoints for {keypoints} images and indexes {forest}, and \
                 the reconstruction has {expected} images"
            ),
            ExpandTrackViewsError::NoKeypoints => write!(
                f,
                "expanding the track views needs an embedded_patches reconstruction; this \
                 one's observations are .sift features, so convert it to embedded patches first"
            ),
            ExpandTrackViewsError::NoPatchFrames => write!(
                f,
                "the points carry no patch frame to project into the images"
            ),
            ExpandTrackViewsError::NoPosedImage => {
                write!(f, "no image of this reconstruction carries a pose")
            }
            ExpandTrackViewsError::ViewsMissing { got, expected } => write!(
                f,
                "{got} decoded views were supplied and the reconstruction has {expected} images"
            ),
            ExpandTrackViewsError::ImageOutOfRange {
                point,
                image,
                image_count,
            } => write!(
                f,
                "point {point}'s track names image {image}, and the reconstruction has \
                 {image_count} images"
            ),
            ExpandTrackViewsError::Photograph(e) => write!(
                f,
                "a photograph could not be read, so nothing was written: {e}"
            ),
            ExpandTrackViewsError::Cancelled => write!(
                f,
                "the expansion was asked to stop before it had an answer, so nothing was \
                 written"
            ),
        }
    }
}

impl std::error::Error for ExpandTrackViewsError {}

impl From<Cancelled> for ExpandTrackViewsError {
    fn from(_: Cancelled) -> Self {
        ExpandTrackViewsError::Cancelled
    }
}

/// A cancelled read is the run's own [`ExpandTrackViewsError::Cancelled`].
impl From<PhotographReadError> for ExpandTrackViewsError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => ExpandTrackViewsError::Cancelled,
            e => ExpandTrackViewsError::Photograph(e),
        }
    }
}

/// The whole-run refusals this run shares with the refit, from the refit's
/// check, in this run's own type.
impl From<RefitPointsError> for ExpandTrackViewsError {
    fn from(e: RefitPointsError) -> Self {
        match e {
            RefitPointsError::NoKeypoints => ExpandTrackViewsError::NoKeypoints,
            RefitPointsError::NoPatchFrames => ExpandTrackViewsError::NoPatchFrames,
            RefitPointsError::NoPosedImage => ExpandTrackViewsError::NoPosedImage,
            RefitPointsError::ViewsMissing { got, expected } => {
                ExpandTrackViewsError::ViewsMissing { got, expected }
            }
            RefitPointsError::ImageOutOfRange {
                point,
                image,
                image_count,
            } => ExpandTrackViewsError::ImageOutOfRange {
                point,
                image,
                image_count,
            },
            RefitPointsError::Photograph(e) => ExpandTrackViewsError::Photograph(e),
            RefitPointsError::Cancelled => ExpandTrackViewsError::Cancelled,
            // The refit's check reads no noise level.
            RefitPointsError::NoNoiseLevel(why) => {
                unreachable!("the precondition check measures no noise level: {why}")
            }
        }
    }
}

/// Expand the views of every track of `recon` and hand back a copy of
/// `recon` that holds the grown tracks.
///
/// For each point this runs the steps the bench runs when a person puts the
/// point on the bench, runs *Geometry Search* and the descriptor search from
/// its reference observation, lets the evaluation judge what the searches
/// added and presses *Commit*, with every observation the point has `in` and
/// pinned: [`track_of_point`]; where the geometry is switched on,
/// [`search_geometry`] at [`GeometryViewSourceOptions::min_relative_zncc`]
/// and [`GeometryViewSourceOptions::min_relative_zncc_long_move`], which adds
/// each image the geometry admits and the track does not observe as a
/// candidate observation at the place it found the patch; where the
/// SIFT index is switched on and there is one, [`search_descriptors`], which
/// adds each image the index finds the patch in and the track does not yet
/// name, with the search of
/// [`place_search_candidates`](super::search::place_search_candidates) for the
/// patch around the pixel the image's warp carries the reference observation
/// to; [`evaluate_rendering_bitmap`], which scores every observation against the
/// point's stored bitmap and turns a candidate in where it clears the
/// track's thresholds ([`Thresholds::default`](super::track::Thresholds),
/// the bars a track put on the bench starts with); and the record a commit
/// would build from the grown track. Each search starts from the point's
/// reference observation, or from its first observation with a keypoint
/// where it names none. A candidate of either source is judged by the same
/// evaluation, so no observation is added on a descriptor match alone.
///
/// **The SIFT index** is `sift_index`: the open index with every image's
/// keypoints, or why the run has none, which is read only where
/// [`SiftIndexViewSourceOptions::enabled`] is set. With no index, the run
/// asks the geometry alone where that is switched on and asks nothing where
/// it is not, and [`ExpandTrackViewsReport::sift_index_skipped`] says why.
/// The query from an observation takes the keypoints of its image within
/// the radius that holds about
/// [`SiftIndexViewSourceOptions::constellation_target`] of them
/// ([`radius_for_feature_count`]). An observation with no indexed keypoint
/// within that radius, as in an image with no `.sift` file, gives no
/// candidate. The index's rows are matched to the value's images by name
/// ([`SiftIndexSource::rows`]): what it finds in a row that is no image of the
/// value is left out, and an observation in an image with no row gives no
/// candidate, as one in an image with no `.sift` file does.
///
/// **An image both sources propose** has two candidate observations, one
/// at the geometry's place, where its search found the patch, and one at the
/// index's. The evaluation judges both and takes in at most one, the
/// better scored of those that clear the bars, so an image is added where
/// either place holds. Where the index's search found the patch from the
/// projection, it is the geometry's own search and place, and the image has
/// the geometry's candidate alone. The two sources agree on the image
/// where the index's place is within the track's largest reprojection error
/// (`Thresholds::max_projection_error_px`) of the projection, and disagree
/// where it is further, which
/// [`ExpandTrackViewsReport::source_disagreements`] counts. The distance is
/// measured as the evaluation measures a reprojection error, by the image's
/// camera
/// ([`CameraIntrinsics::pixel_offset`](crate::camera::CameraIntrinsics::pixel_offset)):
/// the pixel distance, taken the shorter way round the panorama on an
/// `EQUIRECTANGULAR` camera, so two places a few pixels apart across the
/// seam agree.
/// [`ExpandTrackViewsOutcome::Searched`]'s `candidates` counts such an image
/// once.
///
/// **No observation is removed or moved.** Every observation the point has
/// is pinned, so the evaluation leaves its verdict alone, and nothing here
/// writes a keypoint: the grown track holds the point's observations at
/// their keypoints and, after them in image order, the added ones. The
/// point's centre and patch frame do not move, and it keeps its constraint.
/// A point's stored bitmap is kept where it names its reference
/// observation; one that names none is rendered from the reference the
/// reference-view rule picks, as every evaluation that renders the bitmap
/// does. The readings of every observation of a grown point are the
/// evaluation's, as a commit writes them.
///
/// **A point at infinity is searched like any other**, as *Geometry Search*
/// searches a direction patch (`w = 0`): its patch is projected as a
/// direction, and its record is written as the bearing it is. The descriptor
/// search's query reads the observation's pixel and the index, and nothing of
/// the point, so it asks the same of a bearing as of a finite point, and its
/// candidates are placed as the geometry's are. Nothing here divides by `w`.
///
/// **A point a step refuses keeps every column it had**, and its status
/// says why ([`ExpandTrackViewsSkip`]): a point with no observation or no
/// patch frame, one the search or the evaluation refuses, one whose
/// evaluation turned out an observation it already had, and one whose grown
/// track cannot be committed.
///
/// **No index moves.** The returned value has the input's points at the
/// input's indexes, and [`ExpandTrackViewsReport::points`] holds one status
/// per point. A point that gained no observation is not rewritten.
///
/// **The answer is the same for any thread count.** Every point is expanded
/// against the value the run was handed, in parallel over the rayon pool in
/// the bulk kernels' point order, and the records are written at the end,
/// so no point's search reads another point's added observations.
///
/// `images` is one [`ProjectedImage`] per image of `recon`, indexed by image
/// index. Reading the photographs is the caller's.
///
/// `progress` names the stages (`expand track views`, which counts the
/// points, and `write back`) and is how the run is asked to stop. The flag
/// is read in front of each stage and of each point's steps, and by the
/// steps themselves; a cancelled run returns
/// [`ExpandTrackViewsError::Cancelled`] and writes nothing.
///
/// # Example
///
/// ```no_run
/// use sfmtool_core::bench::{expand_track_views, ExpandTrackViewsOptions};
/// use sfmtool_core::progress::Progress;
/// # fn run(
/// #     recon: &sfmtool_core::SfmrReconstruction,
/// #     views: &[sfmtool_core::patch::normal_refine::ProjectedImage<'_>],
/// # ) -> Result<(), Box<dyn std::error::Error>> {
/// let (next, report) = expand_track_views(
///     recon,
///     views,
///     &sfmtool_core::camera::sampler::RegionPool::for_kernel_call(),
///     // No index: the geometry alone is asked.
///     Err(sfmtool_core::bench::SiftIndexAbsent::NotBuilt),
///     &ExpandTrackViewsOptions::default(),
///     &Progress::none(),
/// )?;
/// println!(
///     "{} observations added to {} of {} points, {} points skipped",
///     report.added,
///     report.expanded,
///     report.searched,
///     report.skipped.total(),
/// );
/// # let _ = next;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// [`ExpandTrackViewsError`] states which setting or which precondition of
/// the whole run did not hold, or that the run was cancelled.
pub fn expand_track_views(
    recon: &SfmrReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    sift_index: Result<SiftIndexSource<'_>, SiftIndexAbsent>,
    options: &ExpandTrackViewsOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, ExpandTrackViewsReport), ExpandTrackViewsError> {
    progress.check_cancel()?;
    options.check()?;
    check_preconditions(recon, images)?;
    // The index the run asks, and why it asks none although the source is on.
    let (sift_index, sift_index_skipped) = match (options.sift_index.enabled, sift_index) {
        (false, _) => (None, None),
        (true, Ok(index)) => (Some(index), None),
        (true, Err(why)) => (None, Some(why)),
    };
    if let Some(index) = &sift_index {
        let forest = index.rows.image_count();
        if index.keypoints.len() != images.len() || forest != images.len() {
            return Err(ExpandTrackViewsError::SiftIndexImages {
                keypoints: index.keypoints.len(),
                forest,
                expected: images.len(),
            });
        }
    }
    let [p_expand, p_write] = progress.split([0.95, 0.05]);

    // The evaluation each grown track gets, at the value's patch resolution.
    let fit = FitOptions::default().at_patch_resolution(recon);
    let order = BulkPointOrder::of_all_points(&recon.point_set);
    let edited = EditedReconstruction::new(Arc::new(recon.clone_for_edit()));
    let total = recon.point_count();
    let failure = ReadFailure::default();
    let expanded: Option<Vec<(ExpandedTrack, Option<PointRecord>)>> = {
        let mut phase = p_expand.phase("expand track views");
        let counter = PatchCounter::new(total, "points", &phase);
        // Each point's steps read the run's cancel flag, and what they
        // report is dropped: per-point phases from a parallel loop are not
        // reported.
        let step_progress = phase.silenced();
        let expanded: Option<Vec<_>> = order
            .positions()
            .par_iter()
            .map(|&p| {
                if phase.is_cancelled() {
                    return None;
                }
                let answer = expand_one(
                    &edited,
                    images,
                    pool,
                    &failure,
                    sift_index.as_ref(),
                    p as u32,
                    options,
                    &fit,
                    &step_progress,
                )?;
                counter.finished();
                Some(answer)
            })
            .collect();
        progress_note!(phase, "{total} points");
        expanded.map(|in_order| order.restore(in_order))
    };
    // A point whose reads failed stops the run as a cancel does, and the
    // failure is the run's answer.
    failure.check()?;
    let expanded = expanded.ok_or(ExpandTrackViewsError::Cancelled)?;
    progress.check_cancel()?;

    // ---- The write: each grown point replaced at its own index ----
    let mut points = Vec::with_capacity(expanded.len());
    let out = {
        let _phase = p_write.phase("write back");
        let mut next = edited;
        let mut written = Vec::new();
        // In the order of the points' indexes, one per point.
        for (index, (mut status, record)) in expanded.into_iter().enumerate() {
            if let Some(record) = record {
                match next.replace_point(index as u32, record) {
                    Ok(_) => written.push(index),
                    Err(e) => {
                        status.outcome = ExpandTrackViewsOutcome::Skipped {
                            why: ExpandTrackViewsSkip::CommitRefused(e.to_string()),
                        };
                    }
                }
            }
            points.push(status);
        }
        if written.is_empty() {
            Arc::unwrap_or_clone(next.base)
        } else {
            // A replaced point goes back to the index it had, and nothing
            // was deleted or added, so no index moves.
            let (mut out, _) = next.materialize();
            debug_assert_eq!(out.point_count(), total);
            // A grown point that holds a measured patch surface gets its
            // readings as every other writer reads them, through the
            // surface, the added observations' with the rest.
            crate::patch::observation_reading::follow_measured_surfaces(
                &mut out,
                &written,
                images,
                pool,
                fit.refine.sampler,
                progress,
            )?;
            out
        }
    };
    let report = ExpandTrackViewsReport {
        sift_index_skipped,
        ..ExpandTrackViewsReport::of_points(points)
    };
    progress_info!(
        progress,
        "{} observations added to {} of {} points searched, {} points skipped",
        report.added,
        report.expanded,
        report.searched,
        report.skipped.total()
    );
    Ok((out, report))
}

/// Whether [`expand_track_views`] can run on `edited`, its pending point edits
/// included, judged on the value alone: the refusals that need no photograph,
/// for a caller that would decode the photographs first to refuse in front of
/// that work. The settings have a check of their own
/// ([`ExpandTrackViewsOptions::check`]).
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::expand_track_views_preconditions;
/// # fn run(edited: &sfmtool_core::EditedReconstruction) -> Result<(), Box<dyn std::error::Error>> {
/// expand_track_views_preconditions(edited)?;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// The [`ExpandTrackViewsError`] the run would return, a point named by its
/// index in `edited`.
pub fn expand_track_views_preconditions(
    edited: &EditedReconstruction,
) -> Result<(), ExpandTrackViewsError> {
    Ok(check_edited_value(edited)?)
}

/// One point's expansion: its status, and the record to write where it
/// gained an observation; `None` where the run was cancelled during the
/// point's steps, or where a step could not read a photograph, which it
/// keeps in `failure`.
#[allow(clippy::too_many_arguments)]
fn expand_one(
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    failure: &ReadFailure,
    sift_index: Option<&SiftIndexSource<'_>>,
    index: u32,
    options: &ExpandTrackViewsOptions,
    fit: &FitOptions,
    progress: &Progress<'_>,
) -> Option<(ExpandedTrack, Option<PointRecord>)> {
    let status = |outcome| ExpandedTrack { outcome };
    let skipped = |why| Some((status(ExpandTrackViewsOutcome::Skipped { why }), None));
    let stored = stored_in_record_order(
        edited
            .point(index)
            .expect("every row of a value with no overlay is a live point")
            .to_record(),
    );
    let mut track =
        track_of_point(edited, index, None).expect("every row of the value is a live point");
    track.thresholds.geometry_search_min_relative_zncc = options.geometry.min_relative_zncc;
    track.thresholds.geometry_search_min_relative_zncc_long_move =
        options.geometry.min_relative_zncc_long_move;
    let held = track.observations.len();

    // What every source needs: an observation to search from and a patch
    // for the evaluation to read.
    if track.observations.is_empty() {
        return skipped(ExpandTrackViewsSkip::NoObservations);
    }
    if !matches!(&track.stage, Stage::Track(payload) if payload.patch_frame.is_some()) {
        return skipped(ExpandTrackViewsSkip::NoPatchFrame);
    }
    let from = track
        .held_reference()
        .or_else(|| track.observations.iter().position(|o| o.site().is_some()))
        .unwrap_or(0);

    // ---- The geometry search, from the reference observation ----
    let mut grown = track;
    // The images it admitted, with where each was found, and how many it
    // refused at the edge of its search. Both are of images the track does not
    // observe but for the matches already in the track, which no lookup below
    // asks for.
    let mut placed: Vec<GeometryMatch> = Vec::new();
    let mut refused_at_edge = 0;
    if options.geometry.enabled {
        grown = match search_geometry(
            &grown,
            from,
            edited,
            images,
            pool,
            &GeometrySearchOptions::default(),
            progress,
        ) {
            Ok((grown, report)) => {
                placed = report.matches;
                refused_at_edge = report.refused_at_edge;
                grown
            }
            Err(GeometrySearchError::Cancelled) => return None,
            Err(GeometrySearchError::Photograph(e)) => {
                failure.keep(e);
                return None;
            }
            Err(GeometrySearchError::NoSuchObservation { .. }) => {
                return skipped(ExpandTrackViewsSkip::NoObservations)
            }
            Err(GeometrySearchError::NoPatchFrame) => {
                return skipped(ExpandTrackViewsSkip::NoPatchFrame)
            }
            Err(e) => return skipped(ExpandTrackViewsSkip::SearchRefused(e.to_string())),
        };
    }
    // The observations past `held` and before this are the geometry's
    // candidates, and the ones from here on the index's alone.
    let geometry_end = grown.observations.len();

    // ---- The descriptor search, from the same observation ----
    // The images both sources proposed at places they agree on, and how many
    // they proposed at places they disagree on.
    let mut agreed: Vec<u32> = Vec::new();
    let mut source_disagreements = 0;
    // How far each of the index's candidates moved from its warp's pixel.
    let mut index_moves: Vec<(u32, f64)> = Vec::new();
    if let Some(sift_index) = sift_index {
        let image = grown.observations[from].image as usize;
        let keypoints = &sift_index.keypoints[image];
        let camera = images[image].camera;
        let search = SearchOptions {
            radius_px: radius_for_feature_count(
                camera.width,
                camera.height,
                keypoints.len(),
                options.sift_index.constellation_target,
            ),
            min_inliers: options.sift_index.min_inliers,
            ..SearchOptions::default()
        };
        match search_descriptors(
            &grown,
            from,
            keypoints,
            sift_index.forest,
            sift_index.rows,
            &search,
            progress,
        ) {
            Ok((with_index, report)) => {
                let bar = grown.thresholds.max_projection_error_px;
                grown = with_index;
                // The images the index proposes that the point does not
                // observe, whether or not the geometry proposed them too,
                // each looked for around the pixel its warp gives.
                let proposed: Vec<_> = report
                    .matches
                    .iter()
                    .filter_map(|m| match m.found {
                        Found::Added { observation } => Some((m, observation)),
                        Found::AlreadyInTrack { observation } if observation >= held => {
                            Some((m, observation))
                        }
                        _ => None,
                    })
                    .collect();
                let sites: Vec<(u32, [f64; 2])> =
                    proposed.iter().map(|(m, _)| (m.image, m.pixel)).collect();
                let placements =
                    match place_warped(&grown, from, &sites, edited, images, pool, progress) {
                        Ok(placements) => placements,
                        Err(SearchError::Cancelled) => return None,
                        Err(SearchError::Photograph(e)) => {
                            failure.keep(e);
                            return None;
                        }
                        Err(e) => {
                            return skipped(ExpandTrackViewsSkip::SearchRefused(e.to_string()))
                        }
                    };
                for ((found, observation), placement) in proposed.into_iter().zip(placements) {
                    let (pixel, moved_px, from_projection) = match placement {
                        Some(SearchPlacement::Found {
                            start,
                            pixel,
                            moved_px,
                        }) => (pixel, moved_px, start == SearchStart::Projection),
                        Some(SearchPlacement::NotFound) | None => (found.pixel, 0.0, false),
                    };
                    index_moves.push((found.image, moved_px));
                    if matches!(found.found, Found::Added { .. }) {
                        if placement.is_some() {
                            move_candidate(&mut grown.observations[observation], pixel);
                        }
                        continue;
                    }
                    let Some(geometry) = placed.iter().find(|m| m.image == found.image) else {
                        continue;
                    };
                    // The distance the evaluation's reprojection error is:
                    // the camera's offset from the index's place to the
                    // projection, which on a panorama goes the shorter way
                    // round. It is not the distance to the place the geometry
                    // found, which the evaluation does not judge. The geometry
                    // proposed the image, so it is one of `images`.
                    let [du, dv] = images[found.image as usize]
                        .camera
                        .pixel_offset(pixel, geometry.projection);
                    if du.hypot(dv) <= bar {
                        agreed.push(found.image);
                    } else {
                        source_disagreements += 1;
                    }
                    // Found from the projection, the place is the one the
                    // geometry's candidate stands at.
                    if from_projection {
                        continue;
                    }
                    // The descriptor search adds nothing in an image the
                    // track names, so the index's place in an image the
                    // geometry proposed is added here, as a second candidate
                    // of that image. The evaluation judges both and takes in
                    // at most one.
                    let seed = ObservationSeed {
                        image: found.image,
                        pixel,
                        shape: grown.observations[observation].shape(),
                        provenance: Provenance::Search {
                            inliers: found.inliers as u32,
                        },
                    };
                    if let Ok((with_place, _)) = add_observation(&grown, &seed) {
                        grown = with_place;
                    }
                }
            }
            Err(SearchError::Cancelled) => return None,
            // No keypoint the index knows around the observation, or no
            // pixel to take them around: the index proposes nothing.
            Err(SearchError::NoConstellation { .. } | SearchError::NoPlace { .. }) => {}
            Err(SearchError::NoSuchObservation { .. }) => {
                return skipped(ExpandTrackViewsSkip::NoObservations)
            }
            Err(
                e @ (SearchError::Index(_)
                | SearchError::NoSuchImage { .. }
                | SearchError::Photograph(_)),
            ) => return skipped(ExpandTrackViewsSkip::SearchRefused(e.to_string())),
        }
    }
    // An image both sources proposed has two candidate observations and is
    // one candidate image.
    let candidates = grown.observations[held..]
        .iter()
        .map(|row| row.image)
        .collect::<std::collections::BTreeSet<u32>>()
        .len();
    let searched = |evaluated: Option<&EditableTrack>| {
        let mut added_images = Vec::new();
        let (mut added_by_geometry, mut added_by_sift_index, mut added_by_both) = (0, 0, 0);
        let (mut added_moved, mut largest_move_px) = (0, 0.0_f64);
        let (mut added_sift_index_moved, mut largest_sift_index_move_px) = (0, 0.0_f64);
        if let Some(evaluated) = evaluated {
            for (k, row) in evaluated.observations.iter().enumerate().skip(held) {
                if row.verdict != Verdict::In {
                    continue;
                }
                added_images.push(row.image);
                if k < geometry_end {
                    if let Some(at) = placed.iter().find(|m| m.image == row.image) {
                        added_moved += usize::from(at.moved_px >= MOVED_PX);
                        largest_move_px = largest_move_px.max(at.moved_px);
                    }
                } else if let Some(&(_, moved_px)) =
                    index_moves.iter().find(|(image, _)| *image == row.image)
                {
                    added_sift_index_moved += usize::from(moved_px >= MOVED_PX);
                    largest_sift_index_move_px = largest_sift_index_move_px.max(moved_px);
                }
                if agreed.contains(&row.image) {
                    added_by_both += 1;
                } else if k >= geometry_end {
                    added_by_sift_index += 1;
                } else {
                    added_by_geometry += 1;
                }
            }
            added_images.sort_unstable();
        }
        status(ExpandTrackViewsOutcome::Searched {
            candidates,
            added: added_images.len(),
            added_images,
            added_by_geometry,
            added_by_sift_index,
            added_by_both,
            source_disagreements,
            added_moved,
            largest_move_px,
            refused_at_edge,
            added_sift_index_moved,
            largest_sift_index_move_px,
        })
    };
    if candidates == 0 {
        return Some((searched(None), None));
    }

    // ---- The evaluation, which turns in the candidates that clear the bars ----
    let mut evaluated = grown;
    for _ in 0..MAX_EVALUATIONS {
        evaluated = match evaluate_rendering_bitmap(
            &evaluated,
            edited,
            images,
            pool,
            &fit.evaluate,
            fit,
            progress,
        ) {
            Ok((read, _)) => read,
            Err(EvaluateError::Cancelled) => return None,
            Err(EvaluateError::Photograph(e)) => {
                failure.keep(e);
                return None;
            }
            Err(e) => return skipped(ExpandTrackViewsSkip::EvaluationRefused(e.to_string())),
        };
        if !evaluated.repainted() {
            break;
        }
    }
    if evaluated.observations[..held]
        .iter()
        .any(|o| o.verdict != Verdict::In)
    {
        return skipped(ExpandTrackViewsSkip::ObservationTurnedOut);
    }
    let grown_status = searched(Some(&evaluated));
    if !evaluated.observations[held..]
        .iter()
        .any(|o| o.verdict == Verdict::In)
    {
        return Some((grown_status, None));
    }

    // ---- The record a commit would write ----
    let mut record = match point_record(edited, &evaluated) {
        Ok(record) => record,
        Err(CommitError::NoBitmap) => return skipped(ExpandTrackViewsSkip::NoBitmap),
        Err(e) => return skipped(ExpandTrackViewsSkip::CommitRefused(e.to_string())),
    };
    // The commit writes every point free; the centre has not moved, so the
    // point's own constraint still describes it.
    record.constraint = stored.constraint;
    Some((grown_status, Some(record)))
}
