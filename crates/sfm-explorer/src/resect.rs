// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The image menu's *Resect Image*: the op of that name started on one image.
//!
//! The run is [`sfmtool_ops::ResectImage`], which takes the cluster patches from the
//! workspace's cache, building what is missing, and estimates the pose; how it is
//! queued, installed and logged is every op's ([`AppState::start_op`]). See
//! `specs/gui/edits/resect-image.md`.

use sfmtool_ops::{Op, ResectImage};
use sfmtool_params::serde_json::json;

use crate::scene::ImageRef;
use crate::state::edits::ConfiguredOp;
use crate::state::AppState;

/// The last component of a workspace-relative image name, as labels and status
/// lines write an image.
pub(crate) fn basename(name: &str) -> &str {
    name.rsplit(['/', '\\']).next().unwrap_or(name)
}

impl AppState {
    /// Start *Resect Image* on `image`, at the op's defaults, on a worker thread,
    /// and answer with the task's id.
    ///
    /// # Errors
    ///
    /// The refusal, which is logged: [`Self::start_op`]'s, whose reason is the one
    /// that greys the entry.
    pub(crate) fn start_resect_image(&mut self, image: ImageRef) -> Result<u64, String> {
        let params = json!({ "image_index": image.index() });
        let op = ConfiguredOp::new(&ResectImage, params)
            .map_err(|error| format!("{} refused: {error}", ResectImage::meta().title))?;
        self.start_op(image.recon, &op)
    }
}

#[cfg(test)]
pub(crate) mod tests;
