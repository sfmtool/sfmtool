// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `Convert to Patch Surfaces` and `Drop Patch Surfaces`: the two edits that
//! put a node's reconstruction into the patch surface mode and take it out.
//!
//! Both are bulk edits through `SfmrReconstruction::to_patch_surfaces` and
//! `drop_patch_surfaces`, run on the GUI thread, since neither reads a file or
//! a photograph: the conversion fills three columns and the drop discards
//! them. Every point keeps its index, so the row map is the identity, and the
//! bench is carried along. See `specs/gui/scene-graph.md` and
//! `specs/core/reconstruction/patch-surface.md`.

use std::sync::Arc;
use std::time::Instant;

use sfmtool_core::PatchSurfaceStatus;
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};

use crate::action_log::{version_step_text, Kind};
use crate::document::PointMap;
use crate::progress::Collector;
use crate::scene::{ReconId, SceneNode};

use super::{version_before, AppState, NOT_LOADED};

#[cfg(test)]
mod tests;

/// Why `node` cannot be converted to patch surfaces, or `None` when it can.
///
/// A free function over the node and the edit sentence for the reason
/// [`super::convert_refusal`] is one: the Scene tree's menu holds the node and
/// not the state. `edit` is `AppState::edit_refusal`'s answer for the node, a
/// busy node or an open camera model proposal, and it comes first.
pub(crate) fn to_patch_surfaces_refusal(node: &SceneNode, edit: Option<&str>) -> Option<String> {
    if let Some(why) = edit {
        return Some(why.to_string());
    }
    let value = node.edited();
    if value.has_patch_surface() {
        Some(format!("{} already holds patch surfaces.", node.label))
    } else if !value.has_patch_frames() {
        Some(format!(
            "{} has no patch frames for a patch surface to be stated against. Convert it \
             with Convert to Embedded Patches first.",
            node.label
        ))
    } else {
        None
    }
}

/// Why `node`'s patch surfaces cannot be dropped, or `None` when they can:
/// [`to_patch_surfaces_refusal`]'s counterpart.
pub(crate) fn drop_patch_surfaces_refusal(node: &SceneNode, edit: Option<&str>) -> Option<String> {
    if let Some(why) = edit {
        return Some(why.to_string());
    }
    (!node.edited().has_patch_surface()).then(|| format!("{} holds no patch surfaces.", node.label))
}

impl AppState {
    /// Why converting `id` to patch surfaces is refused right now, or `None`.
    pub(crate) fn convert_to_patch_surfaces_refusal(&self, id: ReconId) -> Option<String> {
        let Some(node) = self.node(id) else {
            return Some(NOT_LOADED.to_string());
        };
        to_patch_surfaces_refusal(node, self.edit_refusal(id).as_deref())
    }

    /// Why dropping `id`'s patch surfaces is refused right now, or `None`.
    pub(crate) fn drop_patch_surfaces_refusal(&self, id: ReconId) -> Option<String> {
        let Some(node) = self.node(id) else {
            return Some(NOT_LOADED.to_string());
        };
        drop_patch_surfaces_refusal(node, self.edit_refusal(id).as_deref())
    }

    /// Give every point of `id` an unmeasured patch surface, as the node's
    /// next version: `Convert to Patch Surfaces`. Records its own outcome,
    /// refusals included, as an `Edit`.
    pub(crate) fn convert_to_patch_surfaces(&mut self, id: ReconId) -> Result<(), String> {
        self.patch_surface_edit(id, PatchSurfaceEdit::Convert)
    }

    /// Discard every patch surface of `id`, measured ones included, as the
    /// node's next version: `Drop Patch Surfaces`. Records its own outcome,
    /// refusals included, as an `Edit`.
    pub(crate) fn drop_patch_surfaces(&mut self, id: ReconId) -> Result<(), String> {
        self.patch_surface_edit(id, PatchSurfaceEdit::Drop)
    }

    /// The two edits' shared body: refuse, materialise any overlay, run the
    /// conversion, push the version and log it.
    fn patch_surface_edit(&mut self, id: ReconId, edit: PatchSurfaceEdit) -> Result<(), String> {
        let started = Instant::now();
        let collector = Collector::new(self.action_log.detailed_timing());
        match self.patch_surface_edit_inner(id, edit, &collector) {
            Ok(text) => {
                self.action_log
                    .record_done(Kind::Edit, started, text, collector.take());
                Ok(())
            }
            Err(why) => {
                self.action_log.fail(Kind::Edit, why.clone());
                Err(why)
            }
        }
    }

    /// The edit itself: `Ok` carries the Action Log's sentence, `Err` the
    /// refusal's.
    fn patch_surface_edit_inner(
        &mut self,
        id: ReconId,
        edit: PatchSurfaceEdit,
        collector: &Collector,
    ) -> Result<String, String> {
        let refusal = match edit {
            PatchSurfaceEdit::Convert => self.convert_to_patch_surfaces_refusal(id),
            PatchSurfaceEdit::Drop => self.drop_patch_surfaces_refusal(id),
        };
        let index = self.scene.iter().position(|n| n.id == id);
        let label = index.map(|i| self.scene[i].label.clone());
        if let Some(why) = refusal {
            return Err(match label {
                Some(label) => format!("{} of {label} refused: {why}", edit.name()),
                None => why,
            });
        }
        let (index, label) = (index.expect("refused above"), label.expect("refused above"));
        let node = &self.scene[index];

        // Materialise only when there is an overlay to fold in; an empty one
        // materialises to its own base, which the edit can read directly.
        let edited = node.history.current();
        let (materialised, mat_map) = if !edited.has_edits() {
            (None, None)
        } else {
            let _phase = collector.phase("materialise");
            let (value, map) = edited.materialize();
            (Some(value), Some(PointMap::Rows(map)))
        };
        let source: &SfmrReconstruction = materialised.as_ref().unwrap_or(&edited.base);
        let result = {
            let _phase = collector.phase(edit.phase());
            match edit {
                PatchSurfaceEdit::Convert => source.to_patch_surfaces(),
                PatchSurfaceEdit::Drop => source.drop_patch_surfaces(),
            }
        };
        let value = result.map_err(|e| format!("{} of {label} refused: {e}", edit.name()))?;
        let text = match edit {
            PatchSurfaceEdit::Convert => {
                let r = value
                    .point_set
                    .patch_surface()
                    .map_or(0, |surface| surface.resolution);
                format!(
                    "Converted {label} to patch surfaces: {} points unmeasured, {r}x{r} texels",
                    value.point_count()
                )
            }
            PatchSurfaceEdit::Drop => {
                let measured = source.point_set.patch_surface().map_or(0, |surface| {
                    (0..surface.status.len())
                        .filter(|&p| surface.status_of(p) == Some(PatchSurfaceStatus::Measured))
                        .count()
                });
                format!(
                    "Dropped the patch surfaces of {label}: {measured} of {} measured surfaces \
                     discarded",
                    value.point_count()
                )
            }
        };

        // Every point keeps its index: the identity after any fold.
        let identity = PointMap::Removed(Vec::new());
        let map = match mat_map {
            Some(folded) => PointMap::Chain(vec![folded, identity]),
            None => identity,
        };
        let node = &mut self.scene[index];
        let serial = {
            let _phase = collector.phase("push version");
            node.history.push(
                EditedReconstruction::new(Arc::new(value)),
                map,
                text.clone(),
            )
        };
        let parent = version_before(node, serial);
        self.follow_selection_forward(id);
        Ok(version_step_text(&text, parent, serial))
    }
}

/// Which of the two edits [`AppState::patch_surface_edit`] runs.
#[derive(Debug, Clone, Copy)]
enum PatchSurfaceEdit {
    /// `Convert to Patch Surfaces`.
    Convert,
    /// `Drop Patch Surfaces`.
    Drop,
}

impl PatchSurfaceEdit {
    /// The edit's name at the head of a refusal.
    fn name(self) -> &'static str {
        match self {
            PatchSurfaceEdit::Convert => "Convert to patch surfaces",
            PatchSurfaceEdit::Drop => "Drop patch surfaces",
        }
    }

    /// The phase the Action Log's timing names the core call by.
    fn phase(self) -> &'static str {
        match self {
            PatchSurfaceEdit::Convert => "to patch surfaces",
            PatchSurfaceEdit::Drop => "drop patch surfaces",
        }
    }
}
