// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour residuals of an editable track's observations, read for the
//! track as it stands.
//!
//! `specs/core/reconstruction/colour-residual.md` defines the residual, and
//! `specs/core/bench/editable-track.md` § "The colour residuals" says what
//! this step reads it from.

use super::commit::committed_view_direction_term;
use super::patch_surface::RenderSurface;
use super::track::{EditableTrack, Stage, Verdict};
use crate::camera::sampler::RegionPool;
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Progress;
use crate::reconstruction::inconsistent_colour::{
    ColourResidualError, ColourResidualReader, ColourResidualView, NoColourResidualReason,
};
use crate::reconstruction::EditedReconstruction;

/// `track` with the colour residual of every observation, or why it has none,
/// written into its track-stage slot
/// ([`TrackMeasurement::colour_residual`](super::track::TrackMeasurement::colour_residual)),
/// and nothing else changed.
///
/// `images` holds one entry per image of `edited`, as
/// [`evaluate`](super::evaluate::evaluate) takes them; an image past it has no
/// photograph to hand. The track is read as it stands: through its patch
/// frame as a commit stores it, along its measured patch surface where it
/// carries one, at each observation's own site
/// ([`Observation::site`](super::track::Observation::site)), and against the
/// view-direction term a commit would write
/// ([`committed_view_direction_term`]). The medians and the level are taken
/// over the `in` observations, and an `out` one is compared with those.
///
/// A cluster and an observation with no track-stage slot come back unchanged.
/// Where `edited`'s colour model has no calibrated image, every observation
/// has [`NoColourResidualReason::ImageNotCalibrated`].
///
/// [`evaluate`](super::evaluate::evaluate) clears the residuals, since it
/// reads the track afresh, and does not read them: a caller that shows them
/// calls this after it.
///
/// ```no_run
/// # use sfmtool_core::bench::{read_colour_residuals, EditableTrack};
/// # use sfmtool_core::camera::sampler::RegionPool;
/// # use sfmtool_core::EditedReconstruction;
/// # use sfmtool_core::patch::normal_refine::ProjectedImage;
/// # use sfmtool_core::progress::Progress;
/// # fn run(track: &EditableTrack, edited: &EditedReconstruction, images: &[ProjectedImage<'_>])
/// # -> Result<(), Box<dyn std::error::Error>> {
/// let pool = RegionPool::for_kernel_call();
/// let read = read_colour_residuals(track, edited, images, &pool, &Progress::none())?;
/// for observation in &read.observations {
///     if let Some(Ok(r)) = observation.track.as_ref().and_then(|m| m.colour_residual) {
///         println!("image {}: {:+.2} stops", observation.image, r.level_stops);
///     }
/// }
/// # Ok(())
/// # }
/// ```
///
/// # Errors
///
/// [`ColourResidualError::Cancelled`] when `progress` was cancelled, and
/// [`ColourResidualError::Photograph`] and [`ColourResidualError::Model`]
/// where a photograph could not be read or an image's colour record cannot be
/// applied.
pub fn read_colour_residuals(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    progress: &Progress<'_>,
) -> Result<EditableTrack, ColourResidualError> {
    let mut next = track.clone();
    // A clone drops the repaint mark; no verdict depends on a residual.
    next.repaint = track.repaint.carried();
    let Stage::Track(payload) = &track.stage else {
        return Ok(next);
    };
    let phase = progress.phase("read colour residuals");
    phase.check_cancel()?;
    let all = |reason| vec![Err(reason); track.observations.len()];
    let residuals = match (
        payload.patch_frame.as_ref(),
        ColourResidualReader::new(&edited.base),
    ) {
        (None, _) => all(NoColourResidualReason::NoPatch),
        (_, Err(ColourResidualError::NotCalibrated)) => {
            all(NoColourResidualReason::ImageNotCalibrated)
        }
        (_, Err(e)) => return Err(e),
        (Some(patch), Ok(reader)) => {
            let surface = RenderSurface::of_track(track, &edited.base, reader.resolution());
            let views: Vec<ColourResidualView<'_>> = (track.observations.iter())
                .map(|observation| ColourResidualView {
                    image: observation.image,
                    view: images.get(observation.image as usize).copied(),
                    keypoint: observation.site(),
                    is_in: observation.verdict == Verdict::In,
                })
                .collect();
            reader.read(
                &OrientedPatch::at_stored_precision(patch),
                surface.as_ref().map(RenderSurface::heights),
                committed_view_direction_term(edited, track),
                &views,
                pool,
                &phase,
            )?
        }
    };
    for (observation, residual) in next.observations.iter_mut().zip(residuals) {
        if let Some(measurement) = &mut observation.track {
            measurement.colour_residual = Some(residual);
        }
    }
    Ok(next)
}
