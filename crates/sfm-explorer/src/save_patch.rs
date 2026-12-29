// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Patch files in the viewer: *Save Patch...* writes one point or one bench
//! track as a `.sfmr-patch.json` file, and *Load Patch...* reads one onto the
//! selected reconstruction's bench as an editable track.
//!
//! The save entry is in the 3D view's point menu, in Image Detail's menu and
//! in Track View. A point menu reports `PointGesture::SavePatch`;
//! `AppState::apply_point_gesture` selects the point and leaves the request
//! here, and the app asks for a path through the native save dialog once the
//! dock has laid out its panels (`app/save.rs`). Track View leaves the request
//! with the point or the bench track it is showing. The `save_point_patch` MCP
//! tool calls [`AppState::save_point_patch`] with a path of its own. See
//! `specs/gui/saving.md` § "Save Patch" and "Load Patch".

use std::path::{Path, PathBuf};
use std::time::Instant;

use sfmtool_core::bench::{
    save_patch as save_track_patch_file, save_point_patch as save_patch_file, EditableTrack,
    PatchFileError, Stage,
};
use sfmtool_core::EditedReconstruction;

use crate::action_log::Kind;
use crate::scene::{PointRef, ReconId, SceneNode};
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

/// The hover text of Track View's *Save Patch...* in Edited mode, which writes
/// the focused bench track without committing it.
pub(crate) const SAVE_TRACK_PATCH_HINT: &str =
    "Write the track shown here, with its current edits, to a patch file \
     (.sfmr-patch.json), without committing it.";

/// The Track View entry that reads a patch file onto the bench.
pub(crate) const LOAD_PATCH_LABEL: &str = "Load Patch...";

/// The hover text of Track View's *Load Patch...*.
pub(crate) const LOAD_PATCH_HINT: &str =
    "Read a patch file (.sfmr-patch.json) onto this reconstruction's bench and edit it here; \
     the reconstruction is unchanged until Commit.";

/// Why *Load Patch...* is greyed for a target whose observations are named by
/// `.sift` features rather than pixels.
pub(crate) fn load_patch_view_only_reason(label: &str) -> String {
    format!(
        "Loading a patch needs a reconstruction whose observations are pixels, and {label} \
         identifies them by .sift features. Convert it with Convert to Embedded Patches, then \
         load the patch again."
    )
}

/// `lead` and the path of the patch file, for a message that ends with `e`;
/// empty where `e` names the file, so that the message names it once.
pub(crate) fn path_unless_named(lead: &str, path: &Path, e: &PatchFileError) -> String {
    if e.names_file() {
        String::new()
    } else {
        format!("{lead}{}", path.display())
    }
}

/// The end of a patch file's name.
pub(crate) const PATCH_FILE_SUFFIX: &str = ".sfmr-patch.json";

/// What a *Save Patch...* request saves: the committed point a point menu,
/// the File menu or Track View's Viewed mode named, or the bench track Track
/// View's Edited mode is showing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SavePatchRequest {
    /// The point, from the version at its node's cursor.
    Point(PointRef),
    /// The bench track called `label` on `recon`, with its current edits.
    Track { recon: ReconId, label: String },
}

/// Why File ▸ *Save Patch...* is greyed with no point selected.
pub(crate) const NO_SELECTED_POINT: &str = "Select a point to save its patch.";

/// Why Image Detail's entry is greyed where there is no feature.
pub(crate) const NO_FEATURE: &str = "There is no feature here, so there is no point to save.";

/// Why Image Detail's entry is greyed over a feature the solve matched to no
/// point.
pub(crate) const UNMATCHED_FEATURE: &str =
    "That feature belongs to no 3D point, so there is no patch to save.";

/// What the viewer keeps between a patch file action and the next.
#[derive(Debug, Default)]
pub(crate) struct SavePatchState {
    /// The point or track a menu or Track View entry asked to save, waiting
    /// for the app to put up the save dialog once the dock has laid out its
    /// panels.
    pub(crate) request: Option<SavePatchRequest>,
    /// The reconstruction Track View asked to load a patch into, waiting for
    /// the app's open dialog.
    pub(crate) load_request: Option<ReconId>,
    /// The directory a patch file was last saved into or loaded from through
    /// the dialogs this session, where the next save or load dialog opens.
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

/// Why the bench track `track` has no patch to save, or `None` when the
/// entry is live.
///
/// These are the checks that need neither the file system nor the whole
/// patch-file build: the track stage, a position and a patch frame, and the
/// target's inline keypoints. What only the save finds out, such as an
/// observation with no keypoint or in an image with no pose, is reported when
/// it is made, as it is for a point.
pub(crate) fn track_patch_refusal(
    edited: &EditedReconstruction,
    track: &EditableTrack,
) -> Option<String> {
    let payload = match &track.stage {
        Stage::Cluster(_) => {
            return Some(
                "This item is a cluster, so it has no patch to save; set its stage to track \
                 first."
                    .to_string(),
            );
        }
        Stage::Track(payload) => payload,
    };
    if payload.position.is_none() {
        return Some("The track has no position; fit or triangulate it before saving.".into());
    }
    if payload.patch_frame.is_none() {
        return Some("The track has no patch frame, so it has no patch to save.".into());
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
        self.save_patch.request = Some(SavePatchRequest::Point(point));
    }

    /// Ask the app to put up the save dialog for the bench track `label` on
    /// `recon` after this frame.
    pub(crate) fn request_save_track_patch(&mut self, recon: ReconId, label: &str) {
        self.save_patch.request = Some(SavePatchRequest::Track {
            recon,
            label: label.to_string(),
        });
    }

    /// Ask the app to put up the open dialog for a patch to load into `recon`.
    pub(crate) fn request_load_patch(&mut self, recon: ReconId) {
        self.save_patch.load_request = Some(recon);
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

    /// Take the point or track a save entry asked to save, if any.
    pub(crate) fn take_save_patch_request(&mut self) -> Option<SavePatchRequest> {
        self.save_patch.request.take()
    }

    /// Take the reconstruction a load entry asked to load into, if any.
    pub(crate) fn take_load_patch_request(&mut self) -> Option<ReconId> {
        self.save_patch.load_request.take()
    }

    /// Why *Load Patch...* cannot load into `recon`, or `None`: no such
    /// reconstruction, a task holding it, or a `sift_files` target whose
    /// observations are named by features rather than pixels.
    pub(crate) fn load_patch_refusal(&self, recon: ReconId) -> Option<String> {
        let Some(node) = self.node(recon) else {
            return Some(crate::state::NOT_LOADED.to_string());
        };
        if let Some(why) = self.busy_refusal(recon) {
            return Some(why);
        }
        node.edited()
            .has_feature_indexes()
            .then(|| load_patch_view_only_reason(&node.label))
    }

    /// The directory a patch dialog for `node` opens in: the one
    /// [`SavePatchState::directory`] holds, else the node's file's.
    fn patch_dialog_directory(&self, node: &SceneNode) -> Option<PathBuf> {
        self.save_patch
            .directory
            .clone()
            .or_else(|| node.file_directory())
    }

    /// Where the load dialog for `recon` opens: the directory a patch file was
    /// last saved into or loaded from this session, else the node's file's
    /// directory. `None` when neither is known or the node is not loaded.
    pub(crate) fn patch_load_directory(&self, recon: ReconId) -> Option<PathBuf> {
        self.node(recon)
            .and_then(|node| self.patch_dialog_directory(node))
    }

    /// Where the save dialog for `point` opens and the name it offers: the
    /// directory a patch file was last saved into or loaded from this session,
    /// else the node's file's directory; and [`patch_file_name`]. `None` when the node
    /// is not loaded.
    pub(crate) fn patch_file_suggestion(
        &self,
        point: PointRef,
    ) -> Option<(Option<PathBuf>, String)> {
        let node = self.node(point.recon)?;
        Some((
            self.patch_dialog_directory(node),
            patch_file_name(node, point.point),
        ))
    }

    /// Where the save dialog for `request` opens and the name it offers.
    ///
    /// A bench track is offered the point name of its source, or of its
    /// origin where it has no source, and otherwise a plain patch name. The
    /// directory is the one every patch save shares.
    pub(crate) fn patch_suggestion_for(
        &self,
        request: &SavePatchRequest,
    ) -> Option<(Option<PathBuf>, String)> {
        match request {
            SavePatchRequest::Point(point) => self.patch_file_suggestion(*point),
            SavePatchRequest::Track { recon, label } => {
                let node = self.node(*recon)?;
                let track = node.history.current_bench().track(label)?;
                let index = track
                    .source
                    .as_ref()
                    .and_then(|source| source.point_index)
                    .or_else(|| track.origin.map(|origin| u64::from(origin.point)));
                let stem = node
                    .path
                    .as_deref()
                    .and_then(Path::file_stem)
                    .and_then(|stem| stem.to_str())
                    .unwrap_or(&node.label);
                let name = match index {
                    Some(index) => format!("{stem}-point{index}{PATCH_FILE_SUFFIX}"),
                    None => format!("{stem}-patch{PATCH_FILE_SUFFIX}"),
                };
                Some((self.patch_dialog_directory(node), name))
            }
        }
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
        let report = save_patch_file(edited, index, path).map_err(|e| {
            format!(
                "Cannot save point {index} of {label}{}: {e}",
                path_unless_named(" to ", path, &e)
            )
        })?;
        let in_file = u32::try_from(report.point_index).unwrap_or(index);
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

    /// Write the bench track `label` on `recon` as a patch file at `path`,
    /// with the edits it holds now and without committing it.
    ///
    /// The track is read against the version at the node's cursor, which
    /// supplies the image names, cameras and columns, through the same
    /// [`sfmtool_core::bench::save_patch`] the bindings expose. The node is
    /// left as it was: no version, no dirty mark, and the track stays on the
    /// bench. On success the Action Log, and with it the status line, says
    /// what was written where. A refusal is returned for the caller to record.
    pub(crate) fn save_bench_track_patch(
        &mut self,
        recon: ReconId,
        label: &str,
        path: &Path,
    ) -> Result<(), String> {
        let started = Instant::now();
        // The save borrows the node, and the row is recorded once it is done.
        let text = {
            let node = self
                .node(recon)
                .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
            let node_label = &node.label;
            let edited = node.edited();
            let track = node
                .history
                .current_bench()
                .track(label)
                .ok_or_else(|| format!("Nothing on the bench is called {label}."))?;
            if let Some(why) = track_patch_refusal(edited, track) {
                return Err(format!("Cannot save {label} of {node_label}: {why}"));
            }
            save_track_patch_file(edited, track, path).map_err(|e| {
                format!(
                    "Cannot save {label} of {node_label}{}: {e}",
                    path_unless_named(" to ", path, &e)
                )
            })?;
            format!(
                "Saved {label} of {node_label} at {} as a patch file to {}",
                node.history.current_version().serial,
                path.display()
            )
        };
        self.action_log
            .record_done(Kind::File, started, text, Vec::new());
        Ok(())
    }
}

#[cfg(test)]
mod tests;
