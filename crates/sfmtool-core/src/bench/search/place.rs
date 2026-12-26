// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Placing the candidates of a descriptor search where their photographs show
//! the patch.
//!
//! The warp a constellation agrees on is a fit to matched keypoints, and the
//! pixel it gives can be a few texels beside the place that shows the patch.
//! On a track that holds a patch frame, each candidate is looked for with the
//! search a geometry search places its candidates by
//! ([`Placer`]): the same references, the same reach, one search per start.
//! Nothing about the search is written here; this module holds the two starts,
//! their order, and what a candidate found from neither keeps.
//! `specs/core/bench/editable-track.md` § "Placing a searched candidate" is the
//! design.

use std::collections::BTreeSet;

use crate::camera::sampler::{RegionPool, ViewRegions};
use crate::camera::PhotographReadError;
use crate::patch::keypoint_localize::project_unclipped;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::stored_bitmap::BitmapSurface;
use crate::patch::view_selection::{Placed, Placer};
use crate::progress::Progress;
use crate::reconstruction::edited::EditedReconstruction;

use super::{Found, SearchError, SearchReport};
use crate::bench::geometry_search::{candidate_placement, reference_rows, GeometrySearchOptions};
use crate::bench::patch_surface::tile_surface;
use crate::bench::track::{
    ClusterMeasurement, EditableTrack, Observation, Stage, TrackMeasurement, TrackPayload,
};

/// Which place the search that found a candidate started from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchStart {
    /// The projection of the patch's centre.
    Projection,
    /// The place the image's warp gives.
    Warp,
}

impl SearchStart {
    /// `projection` or `warp`.
    pub fn name(self) -> &'static str {
        match self {
            SearchStart::Projection => "projection",
            SearchStart::Warp => "warp",
        }
    }
}

/// What looking for the patch in one candidate's photograph came to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SearchPlacement {
    /// The patch was found, and the candidate stands there.
    Found {
        /// Where the search that found it started.
        start: SearchStart,
        /// Where it was found, source px: the candidate's keypoint.
        pixel: [f64; 2],
        /// How far that is from the place the warp gives, in patch-grid px.
        moved_px: f64,
    },
    /// No search found the patch inside its reach, and the candidate stands
    /// where the warp puts it.
    NotFound,
}

/// The images whose photographs [`place_search_candidates`] reads for `report`,
/// a search's report over `track`, ascending: those of the observations the
/// candidates are aligned to, and those of the candidates. Empty where nothing
/// is placed: no candidate was added, or the track holds no patch frame, as at
/// the cluster stage.
///
/// A caller that decodes photographs for the call decodes these alone.
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{search_placement_images, EditableTrack, SearchReport};
/// # fn run(grown: &EditableTrack, report: &SearchReport) {
/// println!("{} photographs to decode", search_placement_images(grown, report).len());
/// # }
/// ```
pub fn search_placement_images(track: &EditableTrack, report: &SearchReport) -> Vec<u32> {
    let has_frame = matches!(&track.stage, Stage::Track(payload) if payload.patch_frame.is_some());
    if !has_frame || report.added() == 0 || report.observation >= track.observations.len() {
        return Vec::new();
    }
    let added = report
        .matches
        .iter()
        .filter(|m| matches!(m.found, Found::Added { .. }))
        .map(|m| m.image);
    let images: BTreeSet<u32> = reference_rows(track, report.observation)
        .into_iter()
        .map(|row| track.observations[row].image)
        .chain(added)
        .collect();
    images.into_iter().collect()
}

/// Move each candidate a descriptor search added to the place its photograph
/// shows the patch, and say in the report what was found.
///
/// `track` and `report` are what [`search_descriptors`](super::search_descriptors)
/// returned. It is a second call because the first one reads no photograph and
/// says which images this one reads ([`search_placement_images`]), so a caller
/// that decodes photographs decodes a few and not the capture's.
///
/// Each candidate is looked for with the keypoint search that
/// [`search_geometry`](crate::bench::search_geometry) places its own by,
/// against the same references: the observation searched from, then the track's
/// `in` observations. It looks as far as the track's `max_shift_px`, from up to
/// two starts:
///
/// 1. **the projection** of the patch's centre, where the warp's place is
///    within the reach of it, so that the matches and the camera's pose name
///    one place;
/// 2. **the warp's place**, where it is not, where the centre does not project
///    into the photograph, and where the first search found nothing. The
///    descriptor search is what finds a photograph whose pose is too wrong for
///    the geometry search, and there the projection says nothing.
///
/// A match on the edge of a search or past its reach is not a find, since the
/// true place may be outside it. A candidate found from neither start keeps the
/// warp's place ([`SearchPlacement::NotFound`]): the descriptor match is its
/// evidence, no score is asked of it here, and the evaluation judges it like
/// any other. One whose camera cannot project the patch's centre, or which the
/// patch faces away from, keeps it too, since the patch cannot be rendered as
/// that photograph shows it. The sizes and shapes of the candidates, their
/// verdicts, and every other observation are left as they are.
///
/// Nothing is placed, and [`SearchMatch::placement`](super::SearchMatch::placement)
/// stays `None`, on a track that holds no patch frame, as at the cluster stage,
/// and on one that gives the search nothing to align to, as where fewer than
/// two of its observations hold the whole patch in frame. A direction patch
/// (`w == 0`) is placed as a finite one is, and a measured patch is searched
/// through its surface as `edited` holds it.
///
/// `views` is one [`ProjectedImage`] per image of the reconstruction, by image
/// index; one that [`search_placement_images`] does not name may be a
/// placeholder. `progress` names one phase, `place candidates`, which counts
/// them, and a cancel returns [`SearchError::Cancelled`].
///
/// # Example
///
/// ```no_run
/// # use sfmtool_core::bench::{place_search_candidates, EditableTrack, SearchError, SearchReport};
/// # use sfmtool_core::camera::sampler::RegionPool;
/// # use sfmtool_core::patch::normal_refine::ProjectedImage;
/// # use sfmtool_core::progress::Progress;
/// # fn run(
/// #     grown: &EditableTrack,
/// #     report: &SearchReport,
/// #     edited: &sfmtool_core::EditedReconstruction,
/// #     views: &[ProjectedImage<'_>],
/// # ) -> Result<(), SearchError> {
/// let pool = RegionPool::for_kernel_call();
/// let (placed, report) =
///     place_search_candidates(grown, report, edited, views, &pool, &Progress::none())?;
/// println!("{report}");   // "…, 7 candidates added, 3 moved up to 4.2 texels"
/// # let _ = placed;
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// [`SearchError::NoSuchObservation`] where `report` names an observation the
/// track does not hold, [`SearchError::NoSuchImage`] where an image to read is
/// past `views`, [`SearchError::Photograph`] where a photograph cannot be read,
/// and [`SearchError::Cancelled`].
pub fn place_search_candidates(
    track: &EditableTrack,
    report: &SearchReport,
    edited: &EditedReconstruction,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, SearchReport), SearchError> {
    let count = track.observations.len();
    let mut added = Vec::new();
    for (k, found) in report.matches.iter().enumerate() {
        if let Found::Added { observation } = found.found {
            let row =
                track
                    .observations
                    .get(observation)
                    .ok_or(SearchError::NoSuchObservation {
                        observation,
                        observation_count: count,
                    })?;
            added.push((k, observation, row.image));
        }
    }
    let sites: Vec<(u32, [f64; 2])> = added
        .iter()
        .map(|&(k, _, image)| (image, report.matches[k].pixel))
        .collect();
    let placements = place_warped(
        track,
        report.observation,
        &sites,
        edited,
        views,
        pool,
        progress,
    )?;
    let mut next = track.clone();
    let mut report = report.clone();
    for (&(k, observation, _), placement) in added.iter().zip(placements) {
        if let Some(SearchPlacement::Found { pixel, .. }) = placement {
            move_candidate(&mut next.observations[observation], pixel);
        }
        report.matches[k].placement = placement;
    }
    Ok((next, report))
}

/// Look for `track`'s patch in the image of each of `sites`, an image and the
/// place its warp gives, aligned to the references of a search from
/// `observation`: one answer per site, each `None` where nothing is placed (see
/// [`place_search_candidates`]).
pub(in crate::bench) fn place_warped(
    track: &EditableTrack,
    observation: usize,
    sites: &[(u32, [f64; 2])],
    edited: &EditedReconstruction,
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    progress: &Progress<'_>,
) -> Result<Vec<Option<SearchPlacement>>, SearchError> {
    let unplaced = vec![None; sites.len()];
    let Stage::Track(payload) = &track.stage else {
        return Ok(unplaced);
    };
    let Some(patch) = payload.patch_frame.as_ref().filter(|_| !sites.is_empty()) else {
        return Ok(unplaced);
    };
    if observation >= track.observations.len() {
        return Err(SearchError::NoSuchObservation {
            observation,
            observation_count: track.observations.len(),
        });
    }
    progress.check_cancel()?;
    let phase = progress.phase("place candidates");
    let options = GeometrySearchOptions::default();
    let surface = options.render_surface(track, edited);
    let Some(placer) = references(
        track,
        payload,
        observation,
        sites,
        views,
        pool,
        &options,
        |image| tile_surface(surface.as_ref(), image),
        &phase,
    )?
    else {
        return Ok(unplaced);
    };
    let mut placements = Vec::with_capacity(sites.len());
    for (done, &(image, warp)) in sites.iter().enumerate() {
        phase.check_cancel()?;
        let view = &views[image as usize];
        let surface = tile_surface(surface.as_ref(), image);
        let mut regions = ViewRegions::new(view.source, pool);
        let warp_offset = placer.offset(patch, view, warp);
        let near = warp_offset.is_some_and(|[u, v]| u.hypot(v) <= placer.reach());
        // Rendered from behind, the patch is its own mirror image, and moved
        // onto the ray of a camera that cannot project its centre, as one
        // with the centre behind it, it is a patch that camera does not see.
        // A match of either says nothing of where the photograph shows it. A
        // centre that projects outside the photograph is searched.
        let sees = patch.is_front_facing(view.cam_from_world)
            && project_unclipped(view, &patch.center, patch.w).is_some();
        let starts: &[SearchStart] = if !sees {
            &[]
        } else if near {
            &[SearchStart::Projection, SearchStart::Warp]
        } else {
            &[SearchStart::Warp]
        };
        let mut placement = SearchPlacement::NotFound;
        for &start in starts {
            let from = match start {
                SearchStart::Projection => None,
                SearchStart::Warp => Some(warp),
            };
            let placed = placer.place(patch, view, &mut regions, surface.as_ref(), from, &phase)?;
            let Placed::At { keypoint, .. } = placed else {
                continue;
            };
            let (Some(warp), Some(at)) = (warp_offset, placer.offset(patch, view, keypoint)) else {
                continue;
            };
            placement = SearchPlacement::Found {
                start,
                pixel: keypoint,
                moved_px: (at[0] - warp[0]).hypot(at[1] - warp[1]),
            };
            break;
        }
        placements.push(Some(placement));
        phase.count((done + 1) as u64, Some(sites.len() as u64), "candidate");
    }
    Ok(placements)
}

/// The placer over the references a search from `observation` aligns its
/// candidates to. A reference with no place in its photograph is left out.
#[allow(clippy::too_many_arguments)]
fn references(
    track: &EditableTrack,
    payload: &TrackPayload,
    observation: usize,
    sites: &[(u32, [f64; 2])],
    views: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &GeometrySearchOptions,
    surface_of: impl Fn(u32) -> Option<BitmapSurface>,
    progress: &Progress<'_>,
) -> Result<Option<Placer>, SearchError> {
    let Some(patch) = payload.patch_frame.as_ref() else {
        return Ok(None);
    };
    let (rows, keypoints): (Vec<usize>, Vec<_>) = reference_rows(track, observation)
        .into_iter()
        .filter_map(|row| Some((row, Some(track.observations[row].site()?))))
        .unzip();
    let images: Vec<u32> = rows.iter().map(|&r| track.observations[r].image).collect();
    if let Some(image) = images
        .iter()
        .copied()
        .chain(sites.iter().map(|&(image, _)| image))
        .find(|&image| image as usize >= views.len())
    {
        return Err(SearchError::NoSuchImage {
            image,
            view_count: views.len(),
        });
    }
    let surfaces: Vec<Option<BitmapSurface>> = images.iter().map(|&i| surface_of(i)).collect();
    let surface_refs: Vec<Option<&BitmapSurface>> = surfaces.iter().map(Option::as_ref).collect();
    let mut regions: Vec<ViewRegions<'_>> = images
        .iter()
        .map(|&i| ViewRegions::new(views[i as usize].source, pool))
        .collect();
    Ok(Placer::build(
        &candidate_placement(track, payload, &rows),
        patch,
        views,
        &images,
        &mut regions,
        Some(&keypoints),
        &surface_refs,
        &options.selection,
        progress,
    )?)
}

/// Put a candidate nothing has measured at `pixel`: its keypoint and its seed,
/// with the seed's shape kept.
pub(in crate::bench) fn move_candidate(row: &mut Observation, pixel: [f64; 2]) {
    if let Some(shape) = row.shape() {
        row.cluster = Some(ClusterMeasurement::from_seed(pixel, shape));
    }
    row.track = Some(TrackMeasurement {
        keypoint: Some([pixel[0] as f32, pixel[1] as f32]),
        ..TrackMeasurement::default()
    });
}

/// A cancelled read is the search's own [`SearchError::Cancelled`].
impl From<PhotographReadError> for SearchError {
    fn from(e: PhotographReadError) -> Self {
        match e {
            PhotographReadError::Cancelled => SearchError::Cancelled,
            e => SearchError::Photograph(e),
        }
    }
}
