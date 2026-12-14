// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `Convert to Patch Surfaces` and `Drop Patch Surfaces`: the two edits that
//! put a node's reconstruction into the patch surface mode and take it out.
//!
//! Both are bulk edits through `SfmrReconstruction::to_patch_surfaces` and
//! `drop_patch_surfaces`, run on a worker as Convert to Embedded Patches is,
//! since each is a pass over every point and the drop renders and reads the
//! points whose measured surfaces it discards again on their flat squares.
//! Every point keeps its index, so the row map is the identity, and the bench
//! is carried along. See `specs/gui/scene-graph.md` and
//! `specs/core/reconstruction/patch-surface.md`.

use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::reconstruction::{DroppedSurfaces, ReconstructionError};
use sfmtool_core::{PatchSurfaceStatus, SfmrReconstruction};

use crate::background::{Finished, Job, Operation};
use crate::document::PointMap;
use crate::scene::{ReconId, SceneNode};

use super::{AppState, NOT_LOADED};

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

/// The Action Log's sentence for a drop of `points` points' patch surfaces
/// from `label`, `measured` of them measured, done `how`.
pub(crate) fn dropped_text(
    label: &str,
    points: usize,
    measured: usize,
    how: DroppedSurfaces,
) -> String {
    let head = format!(
        "Dropped the patch surfaces of {points} points of {label}, discarding {measured} \
         measured surfaces"
    );
    match how {
        DroppedSurfaces::NothingElse => head,
        DroppedSurfaces::RenderedAgain => format!(
            "{head}; those points' bitmaps and readings were rendered again on the flat square"
        ),
        DroppedSurfaces::Cleared => format!(
            "{head}; with no photographs to render from, the patch bitmaps were dropped and \
             those points' readings cleared"
        ),
    }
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

    /// Start giving every point of `id` an unmeasured patch surface, as the
    /// node's next version, on a worker: `Convert to Patch Surfaces`.
    ///
    /// Returns as soon as the worker is running, and the outcome's entry is
    /// written when it lands, as for Convert to Embedded Patches. An `Err` is
    /// a refusal to begin, logged here.
    pub(crate) fn start_convert_to_patch_surfaces(
        &mut self,
        id: ReconId,
    ) -> Result<Option<u64>, String> {
        let outcome = self
            .convert_to_patch_surfaces_job(id)
            .and_then(|job| self.start_background_task(Operation::TO_PATCH_SURFACES, id, job))
            .map(Some);
        if let Err(message) = &outcome {
            self.action_log
                .fail(crate::action_log::Kind::Edit, message.clone());
        }
        outcome
    }

    /// Start discarding every patch surface of `id`, measured ones included,
    /// as the node's next version, on a worker: `Drop Patch Surfaces`. As
    /// [`Self::start_convert_to_patch_surfaces`].
    pub(crate) fn start_drop_patch_surfaces(&mut self, id: ReconId) -> Result<Option<u64>, String> {
        let outcome = self
            .drop_patch_surfaces_job(id)
            .and_then(|job| self.start_background_task(Operation::DROP_PATCH_SURFACES, id, job))
            .map(Some);
        if let Err(message) = &outcome {
            self.action_log
                .fail(crate::action_log::Kind::Edit, message.clone());
        }
        outcome
    }

    /// The conversion, as a function of the
    /// [`Progress`](sfmtool_core::progress::Progress) it reports through.
    pub(crate) fn convert_to_patch_surfaces_job(&self, id: ReconId) -> Result<Job, String> {
        let label = self
            .node(id)
            .map(|node| node.label.clone())
            .ok_or_else(|| NOT_LOADED.to_string())?;
        if let Some(why) = self.convert_to_patch_surfaces_refusal(id) {
            return Err(format!(
                "Convert to patch surfaces of {label} refused: {why}"
            ));
        }
        let edited = self
            .node(id)
            .expect("just resolved")
            .history
            .current()
            .clone();
        Ok(Box::new(move |progress| {
            let refuse =
                |why: String| format!("Convert to patch surfaces of {label} refused: {why}");
            let (materialised, mat_map) = if !edited.has_edits() {
                (None, None)
            } else {
                let _phase = progress.phase("materialise");
                let (value, map) = edited.materialize();
                (Some(value), Some(PointMap::Rows(map)))
            };
            let source: &SfmrReconstruction = materialised.as_ref().unwrap_or(&edited.base);
            let value = match source.to_patch_surfaces(progress) {
                Ok(value) => value,
                Err(ReconstructionError::Cancelled) => return Finished::Cancelled,
                Err(e) => return Finished::Failed(refuse(e.to_string())),
            };
            let r = value
                .point_set
                .patch_surface()
                .map_or(0, |surface| surface.resolution);
            let version_label = format!("Converted {label} to patch surfaces");
            let text = format!(
                "{version_label}: {} points unmeasured, {r}x{r} texels",
                value.point_count()
            );
            Finished::Produced {
                value,
                map: identity_after(mat_map),
                version_label,
                text,
            }
        }))
    }

    /// The drop, as a function of the
    /// [`Progress`](sfmtool_core::progress::Progress) it reports through.
    ///
    /// Where the value stores bitmaps or readings, the photographs of the
    /// images its points observe cross to the worker as
    /// [`ViewSources`](super::ViewSources), and the measured points are
    /// rendered and read again on their flat squares from them. Where one of
    /// them cannot be read, the drop runs without photographs, dropping the
    /// bitmap column and clearing those points' readings, as the conversion to
    /// embedded patches keeps no bitmaps where it can read no photograph.
    pub(crate) fn drop_patch_surfaces_job(&self, id: ReconId) -> Result<Job, String> {
        let label = self
            .node(id)
            .map(|node| node.label.clone())
            .ok_or_else(|| NOT_LOADED.to_string())?;
        if let Some(why) = self.drop_patch_surfaces_refusal(id) {
            return Err(format!("Drop patch surfaces of {label} refused: {why}"));
        }
        let edited = self
            .node(id)
            .expect("just resolved")
            .history
            .current()
            .clone();
        let set = &edited.base.point_set;
        let renders = set.patch_bitmaps_y_x_rgba.is_some() || set.observation_readings.is_some();
        let sources = if renders {
            Some(self.view_sources_for(id, &super::refit_all_points::observed_images(&edited))?)
        } else {
            None
        };
        Ok(Box::new(move |progress| {
            let refuse = |why: String| format!("Drop patch surfaces of {label} refused: {why}");
            let [p_decode, p_drop] = progress.split([1.0, 4.0]);
            // A photograph that cannot be read leaves the drop without
            // photographs, which it answers by clearing rather than refusing.
            let decoded = match sources.map(|sources| sources.decode(&p_decode)) {
                Some(Ok(decoded)) => Some(decoded),
                _ if progress.is_cancelled() => return Finished::Cancelled,
                _ => None,
            };
            let (materialised, mat_map) = if !edited.has_edits() {
                (None, None)
            } else {
                let _phase = p_drop.phase("materialise");
                let (value, map) = edited.materialize();
                (Some(value), Some(PointMap::Rows(map)))
            };
            let source: &SfmrReconstruction = materialised.as_ref().unwrap_or(&edited.base);
            let measured = source.point_set.patch_surface().map_or(0, |surface| {
                (0..surface.status.len())
                    .filter(|&p| surface.status_of(p) == Some(PatchSurfaceStatus::Measured))
                    .count()
            });
            let views = decoded.as_ref().map(|decoded| decoded.views());
            let pool = RegionPool::for_kernel_call();
            let dropped = source.drop_patch_surfaces(views.as_deref(), &pool, &p_drop);
            super::note_region_reads(&p_drop, &pool);
            let (value, how) = match dropped {
                Ok(dropped) => dropped,
                Err(ReconstructionError::Cancelled) => return Finished::Cancelled,
                Err(e) => return Finished::Failed(refuse(e.to_string())),
            };
            let version_label = format!("Dropped the patch surfaces of {label}");
            let text = dropped_text(&label, value.point_count(), measured, how);
            Finished::Produced {
                value,
                map: identity_after(mat_map),
                version_label,
                text,
            }
        }))
    }
}

/// The identity, stated, after the fold of a pending overlay where there was
/// one: both edits keep every point at its index.
pub(super) fn identity_after(folded: Option<PointMap>) -> PointMap {
    let mut steps = Vec::new();
    steps.extend(folded);
    steps.push(PointMap::Removed(Vec::new()));
    PointMap::Chain(steps)
}
