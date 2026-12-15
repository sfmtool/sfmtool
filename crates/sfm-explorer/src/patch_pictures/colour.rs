// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour model as the pictures read it: an image's colour record, and
//! whether a reconstruction has any calibrated image at all.
//!
//! Shared by the two *Colour Correction* boxes, Track View's
//! (`specs/gui/track-view.md` § "Colour Correction") and the 3D view's HUD
//! (`specs/gui/patch-rendering.md` § "Colour Correction"), so the two read the
//! one rule for which images have colour information.

use sfmtool_core::reconstruction::colour_model::PhotographColourRecord;
use sfmtool_core::SfmrReconstruction;

/// The colour record of the photograph of `recon`'s image `image`, or `None`
/// where the image is not calibrated in `recon`'s colour model: such an
/// image has no colour information, so its pictures are drawn as rendered.
/// The record is made for the photograph's size, its camera's width and
/// height, the size a calibration reads it at.
pub(crate) fn colour_record(
    recon: &SfmrReconstruction,
    image: u32,
) -> Option<PhotographColourRecord> {
    let image = image as usize;
    let model = recon.colour_model().model();
    if !model.images().get(image)?.calibrated {
        return None;
    }
    let camera_index = recon.image_set.images.get(image)?.camera_index as usize;
    let camera = recon.image_set.cameras.get(camera_index)?;
    model
        .photograph_record(image, camera_index, camera.width, camera.height)
        .ok()
}

/// Whether any image of `recon` is calibrated in its colour model: without
/// one a *Colour Correction* box has nothing to draw.
pub(crate) fn any_image_calibrated(recon: &SfmrReconstruction) -> bool {
    (recon.colour_model().model().images().iter()).any(|record| record.calibrated)
}
