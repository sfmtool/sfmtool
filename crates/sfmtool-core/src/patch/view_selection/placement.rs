// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Placing a candidate view before it is scored.
//!
//! A photograph's pose can be a few texels wrong, and the patch's projection
//! is then beside the place that shows the patch. Placement finds that place
//! with the keypoint search that Add Image to Tracks places a new view by
//! ([`TrackReferences`]): one set of references per patch, one search per
//! candidate from its projection, or from a place the caller has for it.
//! Nothing about the search is written here;
//! this module holds the settings, the refusal at the edge of the search and
//! the distance moved. See `specs/core/patch/patch-view-selection.md` §
//! "Placing a candidate before scoring it".

use crate::camera::sampler::ViewRegions;
use crate::camera::PhotographReadError;
use crate::patch::cloud::OrientedPatch;
use crate::patch::keypoint_localize::{
    keypoint_grid_offset, project_unclipped, KeypointLocalizeParams, LocalizeError, TrackReferences,
};
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::stored_bitmap::BitmapSurface;
use crate::progress::Progress;

use super::ViewSelectParams;

/// The furthest [`CandidatePlacement::reach`] that is searched, in patch-grid
/// px. The cost and the memory of a search grow as the square of its reach.
/// The bench reads no observation placed further than this from its
/// projection either
/// ([`EvaluateOptions::max_seed_offset_px`](crate::bench::EvaluateOptions::max_seed_offset_px)).
pub const MAX_PLACEMENT_REACH_PX: f64 = 64.0;

/// How [`select_patch_views`](super::select_patch_views) places a candidate
/// before it scores it.
#[derive(Debug, Clone, PartialEq)]
pub struct CandidatePlacement {
    /// The position in `track_views` of the track view whose render every
    /// candidate is aligned to: the point's reference observation. `None`
    /// leaves the choice to the reference-view rule.
    pub reference: Option<usize>,
    /// How far from the patch's projection a candidate is looked for, in
    /// patch-grid px. A reach past [`MAX_PLACEMENT_REACH_PX`] is searched to
    /// that distance, and one below `0` or not a number is `0`, inside which
    /// only a match exactly at the projection is.
    pub reach: f64,
    /// The fraction of the track's self-agreement a candidate found further
    /// than half the reach from its projection has to clear, beside
    /// [`ViewSelectParams::min_relative_zncc`].
    pub min_relative_zncc_long_move: f64,
}

impl CandidatePlacement {
    /// The reach searched: [`Self::reach`] within `0 ..=`
    /// [`MAX_PLACEMENT_REACH_PX`], `0` for one that is not a number.
    fn searched_reach(&self) -> f64 {
        if self.reach.is_nan() {
            return 0.0;
        }
        self.reach.clamp(0.0, MAX_PLACEMENT_REACH_PX)
    }

    /// The fraction of the track's self-agreement a candidate moved by
    /// `moved_px` has to clear: `min_relative_zncc`, and past half the reach
    /// the stricter of it and [`Self::min_relative_zncc_long_move`].
    pub(super) fn relative_bar(&self, moved_px: f64, min_relative_zncc: f64) -> f64 {
        if moved_px > 0.5 * self.searched_reach() {
            min_relative_zncc.max(self.min_relative_zncc_long_move)
        } else {
            min_relative_zncc
        }
    }
}

/// Where a candidate was found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CandidatePlace {
    /// The patch centre's projection into the view, source px.
    pub projection: [f64; 2],
    /// Where the search found the patch, source px: the view's keypoint. The
    /// projection where the track gave the search nothing to align to.
    pub keypoint: [f64; 2],
    /// The distance between the two, in patch-grid px
    /// ([`keypoint_grid_offset`]).
    pub moved_px: f64,
}

impl CandidatePlace {
    /// The place of a candidate that was scored at its projection because its
    /// track gives the search nothing to align to: the projection itself.
    /// `None` where the patch centre does not project into the view's camera.
    pub(super) fn at_projection(patch: &OrientedPatch, view: &ProjectedImage<'_>) -> Option<Self> {
        let (x, y) = project_unclipped(view, &patch.center, patch.w)?;
        Some(Self {
            projection: [x, y],
            keypoint: [x, y],
            moved_px: 0.0,
        })
    }
}

/// What the search of one candidate came to.
pub(crate) enum Placed {
    /// Found inside the reach.
    At {
        /// Where, source px.
        keypoint: [f64; 2],
        /// Its distance from the start of the search, in patch-grid px.
        moved_px: f64,
    },
    /// The best match is on the edge of the search or past its reach, so the
    /// true place may be outside it.
    AtEdge,
    /// No shift of the search could be scored.
    Nowhere,
}

/// The references of one patch, and the search each candidate is placed by.
pub(crate) struct Placer {
    references: TrackReferences,
    params: KeypointLocalizeParams,
    reach: f64,
}

impl Placer {
    /// Render the track views once, each at its keypoint (at its projection
    /// where it has none), and settle the template the candidates are aligned
    /// to. `Ok(None)` where none can be settled, for either reason of
    /// [`NoTemplate`](crate::patch::keypoint_localize::NoTemplate): fewer than
    /// two track views hold the whole patch in frame or the reference's render
    /// is flat, or the reference-view rule has no view to pick. A photograph
    /// that cannot be read, or a cancelled run, is the error.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        placement: &CandidatePlacement,
        patch: &OrientedPatch,
        views: &[ProjectedImage<'_>],
        track_views: &[u32],
        track_regions: &mut [ViewRegions<'_>],
        track_keypoints: Option<&[Option<[f64; 2]>]>,
        track_surfaces: &[Option<&BitmapSurface>],
        select: &ViewSelectParams,
        progress: &Progress<'_>,
    ) -> Result<Option<Self>, PhotographReadError> {
        let reach = placement.searched_reach();
        let params = KeypointLocalizeParams {
            search: reach,
            resolution: select.resolution,
            window: select.window,
            sampler: select.sampler,
            ..Default::default()
        };
        let mut slots = Vec::with_capacity(track_views.len());
        let mut references = Vec::with_capacity(track_views.len());
        let mut keypoints = Vec::with_capacity(track_views.len());
        for (t, (&image, regions)) in track_views.iter().zip(track_regions).enumerate() {
            let keypoint = track_keypoints.and_then(|k| k[t]).or_else(|| {
                project_unclipped(&views[image as usize], &patch.center, patch.w)
                    .map(|(x, y)| [x, y])
            });
            if let Some(keypoint) = keypoint {
                slots.push(t);
                references.push((image, regions));
                keypoints.push(keypoint);
            }
        }
        let reference = placement
            .reference
            .and_then(|r| slots.iter().position(|&t| t == r));
        let built = TrackReferences::build(
            patch,
            views,
            &mut references,
            &keypoints,
            reference,
            None,
            |k| track_surfaces[slots[k]],
            &params,
            progress,
        )
        .map_err(|e| e.expect_photograph("each track view was checked and has a keypoint here"))?;
        Ok(built.ok().map(|references| Self {
            references,
            params,
            reach,
        }))
    }

    /// How far from its start a search looks, in patch-grid px.
    pub(crate) fn reach(&self) -> f64 {
        self.reach
    }

    /// Where `keypoint` is from the patch's projection into `view`, on the
    /// grid the reach is stated in ([`keypoint_grid_offset`]).
    pub(crate) fn offset(
        &self,
        patch: &OrientedPatch,
        view: &ProjectedImage<'_>,
        keypoint: [f64; 2],
    ) -> Option<[f64; 2]> {
        keypoint_grid_offset(patch, view, keypoint, &self.params)
    }

    /// Search `view` for the patch, from `start` (source px), or with `None`
    /// from the patch's projection.
    pub(crate) fn place<'r>(
        &self,
        patch: &OrientedPatch,
        view: &ProjectedImage<'r>,
        regions: &mut ViewRegions<'r>,
        surface: Option<&BitmapSurface>,
        start: Option<[f64; 2]>,
        progress: &Progress<'_>,
    ) -> Result<Placed, PhotographReadError> {
        let started_at = match start {
            None => [0.0; 2],
            Some(start) => match self.offset(patch, view, start) {
                Some(offset) => offset,
                None => return Ok(Placed::Nowhere),
            },
        };
        let found = match self.references.search(
            patch,
            view,
            regions,
            surface,
            start,
            false,
            &self.params,
            progress,
        ) {
            Ok(found) => found,
            Err(LocalizeError::Photograph(e)) => return Err(e),
            Err(LocalizeError::Cancelled) => return Err(PhotographReadError::Cancelled),
            // A tile too large to allocate finds nothing, as it leaves a
            // reference out.
            Err(LocalizeError::OutOfMemory { .. }) => return Ok(Placed::Nowhere),
            Err(LocalizeError::Input(e)) => {
                unreachable!("a search takes no index or list to refuse: {e}")
            }
        };
        let Some(keypoint) = found.keypoint else {
            return Ok(Placed::Nowhere);
        };
        let Some([u, v]) = self.offset(patch, view, keypoint) else {
            return Ok(Placed::Nowhere);
        };
        let moved_px = (u - started_at[0]).hypot(v - started_at[1]);
        // The search covers a square and the reach is a distance, so a place
        // in the square's corners is past it.
        if found.at_edge || moved_px > self.reach {
            return Ok(Placed::AtEdge);
        }
        Ok(Placed::At { keypoint, moved_px })
    }
}
