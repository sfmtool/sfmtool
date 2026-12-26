// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Geometry-guided candidate search for a track-stage bench item.
//!
//! This is the single-point form of the view expansion used by
//! `sfm embed-patches`: project the track's patch into every camera that can
//! see it, find the patch in each photograph with the keypoint search from
//! that projection, vet what the photograph shows at the place found against a
//! reference fused from the selected observation and the track's accepted
//! observations, and append the admitted new images as candidates. Existing
//! observations are reports, never mutation targets.

use std::collections::BTreeSet;

use crate::camera::sampler::RegionPool;
use crate::camera::PhotographReadError;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::view_selection::{
    projected_patch_frame, select_patch_views, CandidatePlacement, ViewSelectParams,
};
use crate::progress::{Cancelled, Progress};
use crate::reconstruction::edited::EditedReconstruction;

use super::patch_surface::RenderSurface;
use super::search::Found;
use super::steps::{add_observation, ObservationSeed};
use super::track::{
    ClusterPayload, EditableTrack, Provenance, Stage, StageKind, TrackPayload, Verdict,
};

/// Tunables for [`search_geometry`].
#[derive(Debug, Clone, Default)]
pub struct GeometrySearchOptions {
    /// The patch-view selector's photometric and rendering tunables.
    ///
    /// `min_relative_zncc` is replaced by the editable track's
    /// `geometry_search_min_relative_zncc` when the search runs. That bar
    /// belongs to the track, where the panel and threshold step expose it,
    /// rather than to one invocation, as do the bar on a long move and the
    /// reach of the search (`geometry_search_min_relative_zncc_long_move`,
    /// `max_shift_px`).
    pub selection: ViewSelectParams,
}

impl GeometrySearchOptions {
    /// The surface a geometry search with these options renders `track`
    /// through in `edited`: the one the bench renders its tiles through
    /// ([`RenderSurface::of_track`]) at the selection's resolution, or `None`
    /// where the search reads the flat square. A caller that culls views
    /// before the search, as SfM Explorer does to read fewer photographs,
    /// passes its height field to
    /// [`view_could_see_patch`](crate::patch::view_selection::view_could_see_patch),
    /// so the cull and the search test the same footprint.
    pub fn render_surface(
        &self,
        track: &EditableTrack,
        edited: &EditedReconstruction,
    ) -> Option<RenderSurface> {
        RenderSurface::of_track(
            track,
            &edited.base,
            self.selection.resolution.max(2) as usize,
        )
    }
}

/// Why a geometry search was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum GeometrySearchError {
    /// The observation index is past the end of the track.
    NoSuchObservation {
        /// The index named.
        observation: usize,
        /// How many observations the track holds.
        observation_count: usize,
    },
    /// Geometry search is a track-stage operation.
    WrongStage {
        /// The stage the track is in.
        is: StageKind,
    },
    /// The track stage carries no patch to project.
    NoPatchFrame,
    /// The searched observation has no pixel at which to anchor its reference
    /// appearance.
    NoPlace {
        /// The observation named.
        observation: usize,
    },
    /// One of the reference observations names a view the caller did not
    /// supply.
    NoSuchImage {
        /// The image index named.
        image: u32,
        /// How many views were supplied.
        view_count: usize,
    },
    /// A photograph could not be read.
    Photograph(PhotographReadError),
    /// The caller asked the search to stop.
    Cancelled,
}

impl std::fmt::Display for GeometrySearchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoSuchObservation {
                observation,
                observation_count,
            } => write!(
                f,
                "observation {observation} is past the {observation_count} observations of this track"
            ),
            Self::WrongStage { is } => write!(
                f,
                "geometry search needs the track stage, and this track is a {is}"
            ),
            Self::NoPatchFrame => write!(f, "this track has no patch yet; fit it first"),
            Self::NoPlace { observation } => write!(
                f,
                "nothing says where observation {observation} sits in its photograph, so there is no reference appearance"
            ),
            Self::NoSuchImage { image, view_count } => write!(
                f,
                "image {image} is past the {view_count} decoded views supplied to the geometry search"
            ),
            Self::Photograph(e) => write!(f, "a photograph could not be read: {e}"),
            Self::Cancelled => write!(f, "the geometry search was cancelled"),
        }
    }
}

impl std::error::Error for GeometrySearchError {}

impl From<Cancelled> for GeometrySearchError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

/// A cancelled read is the search's own [`GeometrySearchError::Cancelled`].
impl From<PhotographReadError> for GeometrySearchError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => Self::Cancelled,
            e => Self::Photograph(e),
        }
    }
}

/// One image admitted by the geometric and photometric search.
#[derive(Debug, Clone, PartialEq)]
pub struct GeometryMatch {
    /// The image, as an index into the caller's view table.
    pub image: u32,
    /// Windowed ZNCC to the reference appearance, at [`Self::pixel`].
    pub zncc: f64,
    /// Where the search found the patch's centre in the image.
    pub pixel: [f64; 2],
    /// Where the patch's centre projects in the image, which the search
    /// started from.
    pub projection: [f64; 2],
    /// How far [`Self::pixel`] is from [`Self::projection`], in patch-grid px.
    pub moved_px: f64,
    /// What the search did about it.
    pub found: Found,
}

/// What one geometry search did.
#[derive(Debug, Clone, PartialEq)]
pub struct GeometrySearchReport {
    /// The observation whose appearance was explicitly selected as a reference.
    pub observation: usize,
    /// How many observations the track held when the search ran.
    pub observation_count: usize,
    /// The selected observation's image.
    pub image: u32,
    /// How many distinct selected/`in` images formed the reference basis.
    pub reference_views: usize,
    /// The reference basis's self-agreement; `NaN` when it could not be built.
    pub self_agreement: f64,
    /// Admitted non-reference images, in ascending image order.
    pub matches: Vec<GeometryMatch>,
    /// How many images the track does not name were refused because their best
    /// match was on the edge of the search or past its reach, where the true
    /// place may be outside it.
    pub refused_at_edge: usize,
}

/// The move, in patch-grid px, from which a candidate counts as moved: the
/// patch is then nearer another texel than the one it projects to. A smaller
/// one is the search's sub-texel step, which nearly every candidate takes.
pub(super) const MOVED_PX: f64 = 0.5;

/// How many candidates moved ([`MOVED_PX`]) and the furthest move, for a
/// report's sentence; `None` where none did.
pub(super) fn moved_text(moved: usize, largest_move_px: f64) -> Option<String> {
    match moved {
        0 => None,
        1 => Some(format!("1 moved {largest_move_px:.1} texels")),
        _ => Some(format!("{moved} moved up to {largest_move_px:.1} texels")),
    }
}

/// What the placement of candidates did, for a report's sentence: how many
/// moved ([`MOVED_PX`]) and the furthest move, then how many images were
/// refused at the edge of the search, each left out where it is none. `None`
/// where both are.
pub(super) fn placement_text(
    moved: usize,
    largest_move_px: f64,
    refused_at_edge: usize,
) -> Option<String> {
    let mut parts: Vec<String> = moved_text(moved, largest_move_px).into_iter().collect();
    if refused_at_edge > 0 {
        parts.push(format!(
            "{refused_at_edge} refused at the edge of the search"
        ));
    }
    (!parts.is_empty()).then(|| parts.join(", "))
}

impl GeometrySearchReport {
    /// How many candidate observations were appended.
    pub fn added(&self) -> usize {
        self.matches
            .iter()
            .filter(|m| matches!(m.found, Found::Added { .. }))
            .count()
    }

    /// How many admitted images the track already named.
    pub fn already_in_track(&self) -> usize {
        self.matches
            .iter()
            .filter(|m| matches!(m.found, Found::AlreadyInTrack { .. }))
            .count()
    }

    /// How many of the added candidates were found half a texel or more from
    /// the patch's projection.
    pub fn moved(&self) -> usize {
        self.added_moves().filter(|&m| m >= MOVED_PX).count()
    }

    /// The furthest an added candidate was found from the patch's projection,
    /// in patch-grid px; `0` with none added.
    pub fn largest_move_px(&self) -> f64 {
        self.added_moves().fold(0.0, f64::max)
    }

    fn added_moves(&self) -> impl Iterator<Item = f64> + '_ {
        self.matches
            .iter()
            .filter(|m| matches!(m.found, Found::Added { .. }))
            .map(|m| m.moved_px)
    }
}

impl std::fmt::Display for GeometrySearchReport {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Geometry search from observation {} of {}: ",
            self.observation, self.observation_count
        )?;
        if self.matches.is_empty() {
            write!(f, "no new image passed the geometric and photometric gates")?;
        } else {
            super::search::write_found(
                f,
                self.matches.len(),
                self.added(),
                self.already_in_track(),
            )?;
        }
        match placement_text(self.moved(), self.largest_move_px(), self.refused_at_edge) {
            Some(text) => write!(f, ", {text}"),
            None => Ok(()),
        }
    }
}

/// Project a track-stage patch through all supplied views, find it in each
/// photograph, and append admitted images as candidate observations.
///
/// `observation` chooses the source appearance: its image is first in the
/// reference basis even when its verdict is `candidate` or `out`. The other
/// basis images are the track's `in` observations, in observation order. Each
/// basis render is anchored at its observation's own pixel. This makes the row
/// gesture meaningful while retaining the robust multi-view reference used by
/// patch-view selection. Duplicate basis images are removed first-seen, so the
/// selected observation wins.
///
/// Finite patches and direction patches (`w == 0`) use
/// [`select_patch_views`]'s existing projection, front-facing,
/// cheirality, support, self-agreement and relative-ZNCC gates.
///
/// **Each image is placed before it is scored**
/// ([`CandidatePlacement`]). The keypoint search that places a new view for Add
/// Image to Tracks looks for the patch in the photograph from the projection of
/// its centre, as far as the track's `max_shift_px`, aligned to the track's
/// reference observation (the reference-view rule's pick where it names none
/// among the basis). An image whose pose is a few texels wrong is so scored
/// where it shows the patch. One whose best match is on the edge of the search
/// is refused and counted ([`GeometrySearchReport::refused_at_edge`]), and one
/// found further than half the reach from the projection has to clear
/// `geometry_search_min_relative_zncc_long_move` as well. Where the track gives
/// the search nothing to align to, as where fewer than two of the basis hold
/// the whole patch in frame, each image is scored at its projection and added
/// there, and counts as neither moved nor refused at the edge.
///
/// A track that carries a measured patch surface, in an `edited` whose
/// reconstruction holds patch surfaces at the selection's resolution, is
/// searched through its surface: the surface the bench renders its tiles
/// through ([`GeometrySearchOptions::render_surface`]). Each image is
/// rendered with the visibility bits the track holds for it, and an image it
/// holds none for, such as one the track does not name, with the default
/// row, every included texel seen ([`RenderSurface::of_image`]). Any other
/// track is searched on the flat square.
///
/// Every admitted view not already named by the track is appended at the
/// place found, which is its keypoint, with the patch frame projected at the
/// patch's centre, converted to the cluster seed convention. Existing observations,
/// verdicts and measurements are never moved or overwritten.
///
/// Progress reports `build reference`, `score views`, and `add candidates`,
/// and cancellation returns no partially-grown track. The view selection
/// reads every photograph through `pool`, the region pool the caller made for
/// the call, and a read that fails returns
/// [`GeometrySearchError::Photograph`].
pub fn search_geometry(
    track: &EditableTrack,
    observation: usize,
    edited: &EditedReconstruction,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &GeometrySearchOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, GeometrySearchReport), GeometrySearchError> {
    let selected =
        track
            .observations
            .get(observation)
            .ok_or(GeometrySearchError::NoSuchObservation {
                observation,
                observation_count: track.observations.len(),
            })?;
    let payload = match &track.stage {
        Stage::Track(payload) => payload,
        Stage::Cluster(_) => {
            return Err(GeometrySearchError::WrongStage {
                is: StageKind::Cluster,
            })
        }
    };
    let patch = payload
        .patch_frame
        .as_ref()
        .ok_or(GeometrySearchError::NoPatchFrame)?;
    selected
        .site()
        .ok_or(GeometrySearchError::NoPlace { observation })?;

    let reference_rows = reference_rows(track, observation);

    let mut reference_views = Vec::with_capacity(reference_rows.len());
    let mut reference_pixels = Vec::with_capacity(reference_rows.len());
    for &row_index in &reference_rows {
        let row = &track.observations[row_index];
        if row.image as usize >= views.len() {
            return Err(GeometrySearchError::NoSuchImage {
                image: row.image,
                view_count: views.len(),
            });
        }
        let pixel = row.site().ok_or(GeometrySearchError::NoPlace {
            observation: row_index,
        })?;
        reference_views.push(row.image);
        reference_pixels.push(Some(pixel));
    }

    let [select_progress, add_progress] = progress.split([0.95, 0.05]);
    let params = ViewSelectParams {
        min_relative_zncc: track.thresholds.geometry_search_min_relative_zncc,
        ..options.selection.clone()
    };
    let placement = candidate_placement(track, payload, &reference_rows);
    let surface = options.render_surface(track, edited);
    let selection = select_patch_views(
        patch,
        views,
        pool,
        &reference_views,
        Some(&reference_pixels),
        |image| surface.as_ref().map(|s| s.of_image(image)),
        Some(&placement),
        &params,
        &select_progress,
    )
    .map_err(|e| {
        e.expect_photograph(
            "every reference view is checked against the views above, with a pixel for each",
        )
    })?;

    // All images already present are protected, regardless of verdict. The
    // selector may admit one that was not part of the reference basis; it is
    // reported and left byte-for-byte alone.
    let held: BTreeSet<u32> = track.observations.iter().map(|row| row.image).collect();
    let mut next = track.clone();
    let mut matches = Vec::new();
    {
        let candidate_progress = add_progress.phase("add candidates");
        let extras = selection.admitted.len() - selection.track_view_count;
        for (done, ((&image, &zncc), place)) in selection.admitted[selection.track_view_count..]
            .iter()
            .zip(&selection.scores[selection.track_view_count..])
            .zip(&selection.places)
            .enumerate()
        {
            candidate_progress.check_cancel()?;
            let Some((_, patch_shape)) = projected_patch_frame(patch, &views[image as usize])
            else {
                continue;
            };
            let found = if held.contains(&image) {
                Found::AlreadyInTrack {
                    observation: next
                        .observations
                        .iter()
                        .position(|row| row.image == image)
                        .expect("the held image has an observation"),
                }
            } else {
                let radius = ClusterPayload::default().radius;
                // Patch-frame v points image-up, while a cluster/SIFT frame is
                // positive-chirality. Divide the projected half-vectors by the
                // cluster radius because a seed maps one keypoint-frame unit,
                // not the whole [-r, r] patch.
                let shape = [
                    [patch_shape[0][0] / radius, -patch_shape[0][1] / radius],
                    [patch_shape[1][0] / radius, -patch_shape[1][1] / radius],
                ];
                let seed = ObservationSeed {
                    image,
                    pixel: place.keypoint,
                    shape: Some(shape),
                    provenance: Provenance::Sweep,
                };
                // The pixel came back from a projection, so the only refusal
                // `add_observation` has left is one this cannot reach; an
                // image that somehow projected to a non-finite pixel is
                // skipped with the rest of its row rather than failing the
                // whole search, as the descriptor search skips its own.
                match add_observation(&next, &seed) {
                    Ok((grown, report)) => {
                        next = grown;
                        Found::Added {
                            observation: report.observation,
                        }
                    }
                    Err(_) => continue,
                }
            };
            matches.push(GeometryMatch {
                image,
                zncc,
                pixel: place.keypoint,
                projection: place.projection,
                moved_px: place.moved_px,
                found,
            });
            candidate_progress.count((done + 1) as u64, Some(extras as u64), "candidate");
        }
    }

    Ok((
        next,
        GeometrySearchReport {
            observation,
            observation_count: track.observations.len(),
            image: selected.image,
            reference_views: reference_views.len(),
            self_agreement: selection.self_agreement,
            matches,
            refused_at_edge: selection
                .refused_at_edge
                .iter()
                .filter(|image| !held.contains(image))
                .count(),
        },
    ))
}

/// The observations a search from `observation` takes its reference
/// appearance from: the selected row, then the track's `in` observations in
/// their order. First-seen wins for two observations in one image, as in view
/// selection's own deduplication.
pub(super) fn reference_rows(track: &EditableTrack, observation: usize) -> Vec<usize> {
    let mut rows = vec![observation];
    rows.extend(
        track
            .observations
            .iter()
            .enumerate()
            .filter_map(|(i, row)| (row.verdict == Verdict::In && i != observation).then_some(i)),
    );
    let mut seen = BTreeSet::new();
    rows.retain(|&i| seen.insert(track.observations[i].image));
    rows
}

/// How a search of `track` places its candidates against the observations
/// `rows`: aligned to the observation the track's bitmap is rendered from,
/// where they hold it, and looked for as far as the track's shift bar.
pub(super) fn candidate_placement(
    track: &EditableTrack,
    payload: &TrackPayload,
    rows: &[usize],
) -> CandidatePlacement {
    CandidatePlacement {
        reference: payload
            .reference
            .and_then(|r| rows.iter().position(|&row| row == r)),
        reach: track.thresholds.max_shift_px,
        min_relative_zncc_long_move: track.thresholds.geometry_search_min_relative_zncc_long_move,
    }
}
