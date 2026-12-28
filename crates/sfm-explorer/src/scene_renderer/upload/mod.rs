// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Data upload logic — transfers point cloud, frustum, thumbnail, patch,
//! background image, and track ray data to the GPU.
//!
//! One submodule per GPU resource, each contributing its own
//! `impl SceneRenderer` block. This mirrors the per-resource layout of the
//! sibling [`super::pipelines`] and [`super::render`] modules: the uploads
//! share no state with each other, only the renderer they write into.

mod additions;
mod atlas;
mod bg_image;
pub(crate) use bg_image::{BgMeshKey, LoadedBgLevel};
mod frustums;
mod overlay;
pub(crate) use overlay::PointMarks;
/// The mask words, for the test that checks them against `common.wgsl`.
#[cfg(test)]
pub(super) use overlay::{
    MASK_ALIVE, MASK_DELETED, MASK_HAS_SURFEL, MASK_HIGHLIGHTED, MASK_PAINTED, MASK_REJECTED,
    MASK_UNDER_BRUSH,
};
mod patch_colour;
mod patch_view_direction;
pub(super) use patch_colour::ColouredThrough;
mod patches;
pub(crate) use patches::marched_codes;
mod points;
mod preview;
mod thumbnails;
pub(crate) use thumbnails::UploadedThumbnails;
mod track_rays;

#[cfg(test)]
mod tests;

/// What an upload did, for the note beside its phase's time in an Action Log
/// entry.
///
/// An upload that kept what the GPU already held and one that rewrote it in
/// under a millisecond both read `<1 ms`, and nothing in the timing tells them
/// apart. Each upload below already decides whether what it holds is still the
/// right thing; this is that decision handed back to the caller, which is the
/// only place the frame's phases are opened and so the only place that can say
/// it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Uploaded {
    /// What the GPU held was still right, and nothing was written.
    Reused,
    /// Written, over this many items, in whichever unit the upload counts:
    /// points, atlas tiles, images.
    Built(usize),
}
