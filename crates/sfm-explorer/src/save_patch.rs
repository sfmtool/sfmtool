// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! *Save Patch...*: write one point of a reconstruction as a patch file, a
//! `.sfmr-patch.json` file
//! ([`SfmrReconstruction::save_patch`](sfmtool_core::SfmrReconstruction::save_patch)).
//!
//! The entry is in the 3D view's point menu and in Image Detail's menu, where
//! it reports `PointGesture::SavePatch`; `AppState::apply_point_gesture`
//! selects the point and leaves the request here, and the app asks for a path
//! through the native save dialog once the dock has laid out its panels
//! (`app/save.rs`). The `save_point_patch` MCP tool calls
//! [`AppState::save_point_patch`] with a path of its own. See
//! `specs/gui/saving.md` § "Save Patch".

use std::path::{Path, PathBuf};
use std::time::Instant;

use sfmtool_core::EditedReconstruction;

use crate::action_log::Kind;
use crate::scene::{PointRef, SceneNode};
use crate::state::AppState;

/// The menu entry, in the 3D view's point menu and Image Detail's menu.
pub(crate) const SAVE_PATCH_LABEL: &str = "Save Patch...";

/// The hover text of the live entry.
pub(crate) const SAVE_PATCH_HINT: &str =
    "Write this point, its patch and the photographs that see it to a patch file \
     (.sfmr-patch.json).";

/// The hover text of File ▸ *Save Patch...*, which acts on the selection
/// rather than on a point the pointer names.
pub(crate) const SAVE_SELECTED_PATCH_HINT: &str =
    "Write the selected point, its patch and the photographs that see it to a patch file \
     (.sfmr-patch.json).";

/// The end of a patch file's name.
pub(crate) const PATCH_FILE_SUFFIX: &str = ".sfmr-patch.json";

/// Why File ▸ *Save Patch...* is greyed with no point selected.
pub(crate) const NO_SELECTED_POINT: &str = "Select a point to save its patch.";

/// Why Image Detail's entry is greyed where there is no feature.
pub(crate) const NO_FEATURE: &str = "There is no feature here, so there is no point to save.";

/// Why Image Detail's entry is greyed over a feature the solve matched to no
/// point.
pub(crate) const UNMATCHED_FEATURE: &str =
    "That feature belongs to no 3D point, so there is no patch to save.";

/// What the viewer keeps between a *Save Patch...* and the next.
#[derive(Debug, Default)]
pub(crate) struct SavePatchState {
    /// The point a menu entry asked to save, waiting for the app to put up
    /// the save dialog once the dock has laid out its panels.
    pub(crate) request: Option<PointRef>,
    /// The directory the dialog last saved a patch file into, this session,
    /// where the next dialog opens.
    pub(crate) directory: Option<PathBuf>,
}

/// Why point `point` of `edited` has no patch to save, or `None` when the
/// entry is live.
///
/// What can be told without doing the work: the point is in this version,
/// the reconstruction holds the inline keypoints the file's observations are
/// taken from, and the point has a patch frame. What only the save finds out,
/// such as an observation in an image with no pose, is the save's own
/// refusal, reported when it is made.
pub(crate) fn save_patch_refusal(edited: &EditedReconstruction, point: u32) -> Option<String> {
    let Some(view) = edited.point(point) else {
        return Some(format!(
            "Point {point} is not in this version, so there is no patch to save."
        ));
    };
    if !edited.has_patch_frames() {
        return Some(
            "This reconstruction holds no patch frames, so its points have no patch to save."
                .to_string(),
        );
    }
    if view.patch_frame().is_none() {
        return Some(format!(
            "Point {point} has no patch: its patch frame is zero."
        ));
    }
    if !edited.has_keypoints() {
        return Some(
            "This reconstruction holds no keypoints, so a patch file would have no \
             observations to save."
                .to_string(),
        );
    }
    None
}

/// The file name the dialog offers for point `point` of `node`:
/// `<stem>-point<index>.sfmr-patch.json`, the stem the node's file's, or its
/// label where it came from no file.
pub(crate) fn patch_file_name(node: &SceneNode, point: u32) -> String {
    let stem = node
        .path
        .as_deref()
        .and_then(Path::file_stem)
        .and_then(|stem| stem.to_str())
        .unwrap_or(&node.label);
    format!("{stem}-point{point}{PATCH_FILE_SUFFIX}")
}

impl AppState {
    /// Ask the app to put up the save dialog for `point` after this frame.
    pub(crate) fn request_save_patch(&mut self, point: PointRef) {
        self.save_patch.request = Some(point);
    }

    /// The selected point, when File ▸ *Save Patch...* can save it, or why the
    /// entry is greyed: no point is selected, or the selected point has no
    /// patch to save ([`save_patch_refusal`]).
    pub(crate) fn selected_point_to_save(&self) -> Result<PointRef, String> {
        let point = self
            .selected_point
            .ok_or_else(|| NO_SELECTED_POINT.to_string())?;
        let node = self
            .node(point.recon)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
        match save_patch_refusal(node.edited(), point.point) {
            Some(why) => Err(why),
            None => Ok(point),
        }
    }

    /// Take the point a menu entry asked to save, if any.
    pub(crate) fn take_save_patch_request(&mut self) -> Option<PointRef> {
        self.save_patch.request.take()
    }

    /// Where the save dialog for `point` opens and the name it offers: the
    /// directory a patch file was last saved into this session, else the
    /// node's file's directory; and [`patch_file_name`]. `None` when the node
    /// is not loaded.
    pub(crate) fn patch_file_suggestion(
        &self,
        point: PointRef,
    ) -> Option<(Option<PathBuf>, String)> {
        let node = self.node(point.recon)?;
        let directory = self.save_patch.directory.clone().or_else(|| {
            node.path
                .as_deref()
                .and_then(Path::parent)
                .filter(|parent| !parent.as_os_str().is_empty())
                .map(Path::to_path_buf)
        });
        Some((directory, patch_file_name(node, point.point)))
    }

    /// Write `point` as a patch file at `path`, from the version at its
    /// node's cursor: the committed reconstruction the 3D view draws, not a
    /// track on the bench.
    ///
    /// A point the version has not edited is saved from the version's base,
    /// so the file names the base's content hash and the point's index in it.
    /// A point an edit added or rewrote is saved from the version
    /// materialised, which is what a save of the node would write, so the
    /// file's index is the one that save would give the point and the file
    /// names no content hash; the Action Log row then names both indexes. The
    /// node is left as it was.
    ///
    /// On success the Action Log, and with it the status line, says what was
    /// written where. A refusal is returned rather than recorded, because the
    /// menu entry and the MCP tool each record it their own way.
    pub(crate) fn save_point_patch(&mut self, point: PointRef, path: &Path) -> Result<(), String> {
        let started = Instant::now();
        let node = self
            .node(point.recon)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
        let label = node.label.clone();
        let serial = node.history.current_version().serial;
        let edited = node.history.current();
        let index = point.point;
        if let Some(why) = save_patch_refusal(edited, index) {
            return Err(format!("Cannot save point {index} of {label}: {why}"));
        }
        // The index the file records, which is the overlay's own for a base
        // row and the materialised value's for a point an edit made.
        let (written, in_file) = if (index as usize) < edited.base_point_count() {
            // Live and below the base's count, so the base's own row.
            (edited.base.save_patch(index as usize, path), index)
        } else {
            let (value, map) = edited.materialize();
            let materialised = map
                .forward(index)
                .expect("a live point is in the materialised value");
            (value.save_patch(materialised as usize, path), materialised)
        };
        written.map_err(|e| {
            format!(
                "Cannot save point {index} of {label} to {}: {e}",
                path.display()
            )
        })?;
        self.action_log.record_done(
            Kind::File,
            started,
            if in_file == index {
                format!(
                    "Saved point {index} of {label} at {serial} as a patch file to {}",
                    path.display()
                )
            } else {
                format!(
                    "Saved point {index} of {label} at {serial} as a patch file, as point \
                     {in_file} of the version materialised, to {}",
                    path.display()
                )
            },
            Vec::new(),
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests;
