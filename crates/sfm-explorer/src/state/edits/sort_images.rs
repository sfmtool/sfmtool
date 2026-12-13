// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Sort Images by Name: a node's image table put in the image name order, as
//! one version, every per-image value and every image index following its
//! image.
//!
//! See `specs/gui/edits/sort-images.md`. The mechanism is
//! [`sort_images_by_name`]; what the viewer adds is the gate the menu entry,
//! the wire and the edit share ([`sort_images_refusal`]), the bench renumbered
//! beside the value, the image selection carried to the photograph's new
//! index, and the Action Log's sentence. It runs on the GUI thread: the
//! reorder is a copy of the value's columns, which takes milliseconds.

use std::sync::Arc;
use std::time::Instant;

use sfmtool_core::reconstruction::sort_images::{
    images_in_name_order, sort_images_by_name, SortImagesError,
};
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};

use crate::action_log::{version_step_text, Kind};
use crate::document::PointMap;
use crate::measurement_scale_prompt::sentence;
use crate::progress::Collector;
use crate::scene::ReconId;
use crate::state::{AppState, NOT_LOADED};

use super::version_before;

#[cfg(test)]
pub(crate) mod tests;

/// What the entry is called, in the menu and in the tests that aim at it.
pub(crate) const SORT_IMAGES_BY_NAME: &str = "Sort Images by Name";

/// The version's label in the Edit History panel.
pub(crate) const VERSION_LABEL: &str = "Sorted images by name";

/// Why the images of `recon` cannot be sorted, or `None` when they can: a
/// reconstruction with rig frames, in the core edit's words, then images in
/// the image name order already, which leave nothing to do.
///
/// Asks no more than one comparison per image, so the menu can ask it every
/// frame it is open.
pub(crate) fn node_refusal(recon: &SfmrReconstruction) -> Option<String> {
    if recon.image_set.rig_frame_data.is_some() {
        return Some(sentence(SortImagesError::Rig));
    }
    images_in_name_order(&recon.image_set)
        .then(|| "The images are already in the image name order.".to_string())
}

/// Why `Sort Images by Name` is greyed on `node`, or `None` when it can run:
/// `busy`, the node's busy or camera model proposal sentence where it has one,
/// then [`node_refusal`].
///
/// The one gate the menu entry, the wire and the edit ask, so the greyed
/// entry and a call that asks anyway give one answer.
pub(crate) fn sort_images_refusal(
    node: &crate::scene::SceneNode,
    busy: Option<&str>,
) -> Option<String> {
    busy.map(str::to_string)
        .or_else(|| node_refusal(node.recon()))
}

/// `Sorted the 17 images of bull by name: 9 moved`: what one run did, as the
/// Action Log says it.
pub(crate) fn outcome_text(label: &str, images: usize, moved: usize) -> String {
    format!("Sorted the {images} images of {label} by name: {moved} moved")
}

impl AppState {
    /// Put `id`'s images in the image name order, as its next version, and
    /// return how many took a new index.
    ///
    /// A **bulk edit** through [`sort_images_by_name`]: the overlay is folded
    /// in first when there is one, and the sorted value is the next version's
    /// base. No point moves, so the version's point map is the identity. The
    /// bench is renumbered in the same version
    /// ([`sfmtool_core::bench::Bench::renumber_images`]), each observation and
    /// endpoint following its photograph, and the image selection is carried
    /// to the photograph's new index, as a cursor move carries it; an undo
    /// puts back the old order, the old bench and, by the same rule, the
    /// selection. The caller drops its panel-local caches for the node and
    /// moves camera view to the photograph's new index
    /// (`camera_lock::follow_camera_view_image`), the viewport being the
    /// caller's.
    ///
    /// Refused, in [`sort_images_refusal`]'s words, on a busy node, under a
    /// camera model proposal, on a rig and on images in order already.
    /// Records its own outcome as an `Edit` from the instant below.
    pub(crate) fn sort_images_by_name(&mut self, id: ReconId) -> Result<usize, String> {
        let started = Instant::now();
        let collector = Collector::new(self.action_log.detailed_timing());
        match self.sort_images_inner(id, &collector) {
            Ok((text, moved)) => {
                self.action_log
                    .record_done(Kind::Edit, started, text, collector.take());
                Ok(moved)
            }
            Err(why) => {
                self.action_log.fail(Kind::Edit, why.clone());
                Err(why)
            }
        }
    }

    /// The edit itself: `Ok` carries the Action Log's sentence and the count
    /// of images moved, `Err` the refusal's sentence.
    fn sort_images_inner(
        &mut self,
        id: ReconId,
        collector: &Collector,
    ) -> Result<(String, usize), String> {
        let index = self.node_index(id).map_err(|_| NOT_LOADED.to_string())?;
        let busy = self.edit_refusal(id);
        if let Some(why) = sort_images_refusal(&self.scene[index], busy.as_deref()) {
            return Err(why);
        }
        let node = &self.scene[index];
        let edited = node.history.current();
        // Materialise only when there is an overlay to fold in; an empty one
        // materialises to its own base, which the sort can read directly.
        let (materialised, mat_map) = if !edited.has_edits() {
            (None, None)
        } else {
            let _phase = collector.phase("materialise");
            let (value, map) = edited.materialize();
            (Some(value), Some(PointMap::Rows(map)))
        };
        let source: &SfmrReconstruction = materialised.as_ref().unwrap_or(&edited.base);
        let sorted = {
            let _phase = collector.phase("sort");
            sort_images_by_name(source).map_err(sentence)?
        };
        let (bench, bench_changed) = node
            .history
            .current_bench()
            .renumber_images(&sorted.new_indexes);
        let bench = if bench_changed {
            Arc::new(bench)
        } else {
            Arc::clone(node.history.current_bench())
        };
        let moved = sorted.moved();
        let text = outcome_text(&node.label, sorted.new_indexes.len(), moved);
        // Every point keeps its index: the identity, stated.
        let identity = PointMap::Removed(Vec::new());
        let map = match mat_map {
            Some(folded) => PointMap::Chain(vec![folded, identity]),
            None => identity,
        };
        // Read before the new base is installed, so the photograph on screen
        // is found again at its new index.
        let carried = self.selected_image_name(id);
        let node = &mut self.scene[index];
        let serial = {
            let _phase = collector.phase("push version");
            node.history.push_pair(
                Some(EditedReconstruction::new(Arc::new(sorted.reconstruction))),
                bench,
                None,
                map,
                VERSION_LABEL,
                None,
            )
        };
        let parent = version_before(node, serial);
        self.follow_selection_forward(id);
        // What is cached by image index now names another photograph.
        self.forget_images_of(id);
        self.follow_image_selection(id, carried.as_deref());
        Ok((version_step_text(&text, parent, serial), moved))
    }
}
