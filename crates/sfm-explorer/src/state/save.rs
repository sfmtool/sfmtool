// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Writing a node back out: Save, Save As, and what the two of them owe the
//! history; and the minimal copy, which owes it nothing.
//!
//! See `specs/gui/saving.md`. Save writes the value at the node's cursor over
//! the node's own path; Save As writes it to a chosen path and re-points the
//! node at it. Both go through [`AppState::write_node`], because everything
//! interesting is the same in the two of them:
//!
//! - **A save with an overlay materialises first**, and the materialisation is a
//!   version like any other, pushed onto the node's history with its row map. So
//!   the value that reached the disk is a version the cursor is sitting on, not
//!   a thing assembled on the way out and forgotten -- which is what lets
//!   [`crate::document::History::set_disk_serial`] name it and the dirty marker
//!   mean something. A Save As that changes the recorded workspace path, the
//!   one a caller states or the one measured from where the file lands,
//!   materialises for the same reason, whether or not there is an overlay: the
//!   path is metadata, and the hash covers the metadata. So does a save of a value
//!   that lacks some image's readings, such as one a solve or an import
//!   built: the readings are gathered, through the save's
//!   progress, into the materialised value before it becomes a version, so
//!   the version's content hash is the hash of the file written.
//! - **Provenance is stamped before the hash is taken.** The metadata is inside
//!   `content_xxh128`, so stamping an operation onto a value after hashing it
//!   would hand the session a hash the file does not have and break every id
//!   minted against it. The stamp therefore goes on the materialised value
//!   before it becomes a version, and a value that needs no materialisation is
//!   written exactly as it stands, provenance and all.
//! - **A save records no ancestry.** The file carries its own rows and its own
//!   hash; where an earlier content's rows landed in it is not written down.
//!   What keeps an id taken before the save naming the same point afterwards is
//!   the session's version graph, which holds the map of every step including
//!   the materialisation ([`crate::point_ids::resolve`] walks it).
//!
//! Save As Minimal is the third command and the odd one out:
//! [`AppState::save_minimal_copy`] writes a copy with the heavy columns and the
//! incidental metadata left out, and leaves the node, its history and its disk
//! mark exactly as they were. A plain save writes the columns the file had:
//! display thumbnails never reach a value, and patch bitmaps the open rendered
//! for display are left out by the writer.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use sfmtool_core::progress::Progress;
use sfmtool_core::progress_note;
use sfmtool_core::reconstruction::minimal::SaveStamp;
use sfmtool_core::{EditedReconstruction, SiftKeypointFill};

use crate::action_log::Kind;
use crate::document::PointMap;
use crate::progress::Collector;
use crate::scene::{ReconId, SceneNode};

use super::AppState;

#[cfg(test)]
mod tests;

/// What the viewer records as the operation behind a file it writes.
const SAVE_OPERATION: &str = "edit";

/// What the viewer records as the tool behind a file it writes.
const SAVE_TOOL: &str = "sfm-explorer";

/// What the viewer records as the operation behind a minimal copy it writes.
const MINIMAL_OPERATION: &str = "minimal";

impl AppState {
    /// Whether `id`'s cursor is somewhere other than the version its file holds.
    ///
    /// The one question the dirty marker and the close prompt ask. A node that
    /// came from no file is dirty from the moment it is made: there is no file
    /// holding it, so leaving it loses it.
    pub(crate) fn is_dirty(&self, id: ReconId) -> bool {
        self.node(id).is_some_and(SceneNode::is_dirty)
    }

    /// Whether any loaded node is dirty, which is what closing the window asks.
    pub(crate) fn any_dirty(&self) -> bool {
        self.scene.iter().any(SceneNode::is_dirty)
    }

    /// The labels of the dirty nodes, for the close prompt's sentence: it names
    /// what is at stake rather than saying that something is.
    pub(crate) fn dirty_labels(&self) -> Vec<String> {
        self.scene
            .iter()
            .filter(|node| node.is_dirty())
            .map(|node| node.label.clone())
            .collect()
    }

    /// Quit, or ask first: what File ▸ Quit and a close request from the window
    /// system (its close button, Alt+F4, Cmd+Q on macOS) both do.
    ///
    /// `true` when no node is dirty, and the caller ends the viewer. Otherwise
    /// the close prompt is put up on a quit and the answer is `false`; the
    /// prompt's Save or Don't Save ends the viewer on a later frame, and its
    /// Cancel leaves it running. A prompt that is already up keeps the question
    /// it is asking ([`crate::close_prompt::ClosePrompt::ask`]), so a second
    /// request while it is up neither stacks a prompt nor quits.
    pub(crate) fn request_quit(&mut self) -> bool {
        if !self.any_dirty() {
            return true;
        }
        self.close_prompt
            .ask(crate::close_prompt::PendingClose::Quit);
        false
    }

    /// The ids of the dirty nodes, for the close prompt's Save.
    pub(crate) fn dirty_ids(&self) -> Vec<ReconId> {
        self.scene
            .iter()
            .filter(|node| node.is_dirty())
            .map(|node| node.id)
            .collect()
    }

    /// Write `id` over its own path.
    ///
    /// `Err` when the node came from no file -- which is Save As's case, not
    /// this one -- or when the write itself failed.
    pub(crate) fn save_node(&mut self, id: ReconId) -> Result<(), String> {
        let path = self
            .node(id)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?
            .path
            .clone()
            .ok_or_else(|| {
                format!(
                    "{} came from no file — use Save As to choose one.",
                    self.node(id).map_or("That node", |n| n.label.as_str())
                )
            })?;
        self.write_node(id, &path, false, None)
    }

    /// Write `id` to `path` and re-point the node at it.
    ///
    /// `workspace_path` states the `workspace.relative_path` the file records,
    /// in place of the one the value already carries. `None` measures it from
    /// `path`'s directory to the workspace, which is right for the dialog's
    /// save: nobody typed a workspace path into it, and the value's own path
    /// was measured from the file it was read from. Either is a change to the
    /// metadata whenever it differs from the value's, and the metadata sits
    /// inside the content hash, so the value carrying it is folded into a
    /// version of its own exactly as a value with point edits is (see
    /// [`Self::save_minimal_copy`] for the copy that states it without touching
    /// the node). A measured path equal to the value's changes nothing, and the
    /// value is written as it stands.
    pub(crate) fn save_node_as(
        &mut self,
        id: ReconId,
        path: &Path,
        workspace_path: Option<&str>,
    ) -> Result<(), String> {
        self.write_node(id, path, true, workspace_path)
    }

    /// Write a minimal copy of `id`'s value at the cursor to `path`: the file
    /// `sfm xform --minimal` writes, with the viewer as its tool.
    ///
    /// No thumbnails, no patch bitmaps (the file's own or ones the open
    /// rendered for display), an empty `workspace.absolute_path`,
    /// `workspace.relative_path` from `path`'s directory unless `workspace_path`
    /// states one, and `operation`
    /// `minimal` by `sfm-explorer` with empty `tool_options`
    /// ([`SfmrReconstruction::to_minimal`](sfmtool_core::SfmrReconstruction::to_minimal),
    /// the one definition the binding's `save(minimal=True)` shares). A value
    /// with point edits on it is materialised for the copy and nothing else.
    ///
    /// **The node is left exactly as it was.** A minimal copy is an export: the
    /// node keeps its path, its label, its history and its disk mark, so it is
    /// no cleaner and no dirtier than before, and the Action Log row says where
    /// the copy went. For the same reason the copy is refused over the node's
    /// own file, which would leave the node claiming a file that no longer
    /// holds what it shows. A running operation does not refuse it, since
    /// nothing about the node changes.
    ///
    /// The refusals are [`Self::minimal_copy_refusal`], which the File menu asks
    /// first so that its workspace-path prompt does not stand in front of a save
    /// that cannot happen.
    pub(crate) fn save_minimal_copy(
        &mut self,
        id: ReconId,
        path: &Path,
        workspace_path: Option<&str>,
    ) -> Result<(), String> {
        let started = Instant::now();
        let collector = Collector::new(self.action_log.detailed_timing());
        let message = {
            let save = collector.phase("save minimal");
            if let Some(why) = self.minimal_copy_refusal(id, path) {
                return Err(why);
            }
            let node = self
                .node(id)
                .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
            let version = node.history.current_version();
            let edited = node.history.current();
            let materialised;
            let base = if !edited.has_edits() {
                &*edited.base
            } else {
                let _phase = save.phase("materialise");
                materialised = edited.materialize().0;
                &materialised
            };
            let minimal = {
                let _phase = save.phase("minimal");
                base.to_minimal(
                    path,
                    &SaveStamp {
                        operation: MINIMAL_OPERATION,
                        tool: SAVE_TOOL,
                        tool_version: env!("CARGO_PKG_VERSION"),
                        workspace_path,
                    },
                    Default::default(),
                )
            };
            {
                let write = save.phase("write");
                minimal
                    .save(path, &write)
                    .map_err(|e| format!("Cannot write {}: {e}", path.display()))?;
            }
            format!(
                "Saved a minimal copy of {} at {} to {}",
                node.label,
                version.serial,
                path.display()
            )
        };
        self.action_log
            .record_done(Kind::File, started, message, collector.take());
        Ok(())
    }

    /// Why a minimal copy of `id` cannot be written to `path`, or `None` when it
    /// can.
    ///
    /// The refusals that hold before any of the work is done: the node is not
    /// loaded, `path` is the file the node came from, or the version at the
    /// cursor was released to keep the node inside the history budget.
    /// [`Self::save_minimal_copy`] asks this itself, and the File menu asks it as
    /// soon as the save dialog names a path, so a user is not made to fill in a
    /// workspace path for a save that is going to be refused.
    pub(crate) fn minimal_copy_refusal(&self, id: ReconId, path: &Path) -> Option<String> {
        let Some(node) = self.node(id) else {
            return Some(crate::state::NOT_LOADED.to_string());
        };
        if node.path.as_deref().is_some_and(|own| same_file(own, path)) {
            return Some(format!(
                "A minimal copy of {} cannot replace the file it came from; choose \
                 another path.",
                node.label
            ));
        }
        if node.history.current_version().value.is_none() {
            return Some(format!(
                "{}'s current version was released to keep it inside the history \
                 budget; there is nothing to write.",
                node.label
            ));
        }
        None
    }

    /// The directory the `Save As...` and `Save As Minimal...` dialogs for `id`
    /// open in: the directory of the node's own file, the one it was opened
    /// from or last saved to with Save As.
    ///
    /// `None`, leaving the platform's dialog where it last was, for a node
    /// with no path or one that is not loaded. The viewer makes no node
    /// without a path, so that is a test's node, and a workspace directory
    /// put there instead would be a rule no user reaches.
    pub(crate) fn save_dialog_directory(&self, id: ReconId) -> Option<PathBuf> {
        self.node(id).and_then(SceneNode::file_directory)
    }

    /// The file name the `Save As...` dialog for `id` suggests: the next
    /// version of the node's own file name ([`next_version_file_name`]),
    /// skipping the versions already in its directory, so accepting it writes
    /// a new file beside the old one rather than over it.
    ///
    /// Built from the file's stem, never from the node's label, which carries
    /// the ` (2)` the scene adds to a second node of the same name.
    /// `reconstruction.sfmr` for a node with no path.
    pub(crate) fn save_as_suggestion(&self, id: ReconId) -> String {
        let Some((stem, directory)) = self.node(id).and_then(file_stem_and_directory) else {
            return "reconstruction.sfmr".to_string();
        };
        let existing: Vec<String> = directory
            .and_then(|directory| std::fs::read_dir(directory).ok())
            .into_iter()
            .flatten()
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        next_version_file_name(&stem, existing.iter().map(String::as_str))
    }

    /// The file name the `Save As Minimal...` dialog for `id` suggests: the
    /// stem of the node's file with `-minimal`, so the dialog does not open on
    /// the node's own file, which a minimal copy never replaces.
    /// `reconstruction-minimal.sfmr` for a node with no path.
    pub(crate) fn save_minimal_suggestion(&self, id: ReconId) -> String {
        let stem = self
            .node(id)
            .and_then(file_stem_and_directory)
            .map_or_else(|| "reconstruction".to_string(), |(stem, _)| stem);
        format!("{stem}-minimal.sfmr")
    }

    /// The workspace path the `Save As Minimal...` prompt offers for a copy of
    /// `id` written to `path`.
    ///
    /// The measurement the save would make on its own
    /// ([`SfmrReconstruction::measured_workspace_path`](sfmtool_core::SfmrReconstruction::measured_workspace_path)),
    /// so a user who accepts it unread gets the save the viewer made before the
    /// prompt existed. Where there is nothing to measure, because the value
    /// carries no workspace directory or the two paths share no root, the path
    /// the value already records, which is what the file it came from said; and
    /// where that is empty too, empty, since an empty value is the format's "none
    /// recorded" and a path invented here would claim a workspace nobody named.
    pub(crate) fn minimal_copy_workspace_path(&self, id: ReconId, path: &Path) -> String {
        let Some(node) = self.node(id) else {
            return String::new();
        };
        if node.history.current_version().value.is_none() {
            return String::new();
        }
        let base = &node.history.current().base;
        base.measured_workspace_path(path)
            .unwrap_or_else(|| base.metadata.workspace.relative_path.clone())
    }

    /// The body of both: materialise if there is an overlay, write, and mark the
    /// version that reached the disk.
    ///
    /// The entry carries what the save reported, recorded with
    /// [`crate::action_log::ActionLog::record_done`] from the instant below so
    /// that the row says how long writing the file took rather than how long
    /// writing the row took. A refusal is returned rather than logged, because
    /// the menu item and the MCP tool each phrase it their own way.
    fn write_node(
        &mut self,
        id: ReconId,
        path: &Path,
        repoint: bool,
        workspace_path: Option<&str>,
    ) -> Result<(), String> {
        // A save of a busy node would write the version before the one the
        // operation is about to install, and mark that as what reached the
        // disk. Refused with the same sentence every other change to the node
        // is refused with.
        if let Some(why) = self.busy_refusal(id) {
            return Err(why);
        }
        let started = Instant::now();
        // The level the Action Log toolbar's checkbox last left, read as the
        // operation starts so that a change to it takes effect on the next one.
        let collector = Collector::new(self.action_log.detailed_timing());
        let message = self.write_node_inner(id, path, repoint, workspace_path, &collector)?;
        self.action_log
            .record_done(Kind::File, started, message, collector.take());
        Ok(())
    }

    /// The save itself: `Ok` carries the Action Log's sentence, `Err` the
    /// refusal's.
    fn write_node_inner(
        &mut self,
        id: ReconId,
        path: &Path,
        repoint: bool,
        workspace_path: Option<&str>,
        collector: &Collector,
    ) -> Result<String, String> {
        let save = collector.phase("save");
        let index = self
            .scene
            .iter()
            .position(|n| n.id == id)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;

        // A released value is not a value: there is nothing at the cursor to
        // write, and the budget only ever releases what the cursor is not on, so
        // this is the "the version I want is gone" case rather than a bug.
        if self.scene[index].history.current_version().value.is_none() {
            return Err(format!(
                "{}'s current version was released to keep it inside the history budget; \
                 there is nothing to write.",
                self.scene[index].label
            ));
        }

        // A Save As that states no workspace path records the one measured
        // from where the file lands: the value's own was measured from the file
        // it was read from, and is wrong from anywhere else.
        let measured;
        let workspace_path = match workspace_path {
            None if repoint => {
                measured = remeasured_workspace_path(&self.scene[index], path);
                measured.as_deref()
            }
            stated => stated,
        };
        self.materialize_for_save(index, path, workspace_path, &save)?;

        let node = &self.scene[index];
        let value = node.history.current();
        {
            // One phase for the whole write: serialising the columns,
            // compressing them and hashing the sections are stages of
            // `SfmrReconstruction::save` rather than of this call.
            let write = save.phase("write");
            value
                .base
                .save(path, &write)
                .map_err(|e| format!("Cannot write {}: {e}", path.display()))?;
        }

        let serial = node.history.current_version().serial;
        let label = node.label.clone();
        let node = &mut self.scene[index];
        node.history.set_disk_serial(serial);
        if repoint {
            node.path = Some(crate::sift_index::normalized(path));
            node.label = crate::scene::label_for_path(path);
        }
        let label = if repoint { node.label.clone() } else { label };
        // `save` closes as this returns, which is before the caller empties the
        // collector into the entry.
        Ok(format!("Saved {label} at {serial} to {}", path.display()))
    }

    /// Fold `index`'s overlay into a base of its own and push it as a version,
    /// when there is an overlay to fold, a workspace path to state, image
    /// readings to gather, or a `sift_files` value's inline keypoints to read
    /// from its `.sift` files.
    ///
    /// The pushed value carries the provenance the file will, so its hash, which
    /// is what every id minted afterwards is built on, is the hash of the file
    /// about to be written. A stated `workspace_path` goes on here for that
    /// reason: it is metadata inside the content hash, so writing it without a
    /// version to carry it would hand the session a hash the file does not have.
    /// An empty overlay materialises to the same points and the identity map, so
    /// the only thing that version says is what the metadata now reads.
    ///
    /// `save` is the phase the save's stages sit under. The `materialise` row
    /// is recorded whichever branch is taken: a save with nothing to fold is a
    /// save that skipped a stage, and its note is what says so.
    fn materialize_for_save(
        &mut self,
        index: usize,
        path: &Path,
        workspace_path: Option<&str>,
        save: &Progress<'_>,
    ) -> Result<(), String> {
        let mut phase = save.phase("materialise");
        let node = &self.scene[index];
        let edited = node.history.current();
        let (deleted, added) = (edited.deleted_points.len(), edited.added.points.len());
        // A base without every image's readings (one a solve or an import
        // built) is not what the save writes, since the save gathers
        // them; it is folded like an edit, so the version pushed holds them
        // and its content hash is the written file's.
        let has_readings = edited.base.image_set.has_image_readings();
        // So is a `sift_files` base without its inline keypoints (one read
        // from a version 16 file whose `.sift` files were missing then), whose
        // save reads them from the `.sift` files.
        let has_keypoints = edited.base.keypoints_xy().is_some();
        if !edited.has_edits() && workspace_path.is_none() && has_readings && has_keypoints {
            progress_note!(phase, "nothing to fold");
            return Ok(());
        }
        progress_note!(phase, "{deleted} deleted, {added} added");

        let (mut base, row_map) = edited.materialize();
        base.metadata.operation = SAVE_OPERATION.to_string();
        base.metadata.tool = SAVE_TOOL.to_string();
        base.metadata.tool_version = env!("CARGO_PKG_VERSION").to_string();
        if let Some(stated) = workspace_path {
            base.set_workspace_relative_path(stated);
        }
        if !base.image_set.has_image_readings() {
            let readings = phase.phase("image readings");
            base.fill_image_readings(&readings)
                .map_err(|e| format!("Cannot write {}: {e}", path.display()))?;
        }
        if base.keypoints_xy().is_none() {
            let keypoints = phase.phase("keypoints");
            match base.fill_keypoints_from_sift(&keypoints) {
                SiftKeypointFill::Unavailable { reason, .. } => {
                    return Err(format!(
                        "Cannot write {}: a .sfmr file stores every observation's pixel, and \
                         this reconstruction's .sift files could not supply them: {reason}. \
                         Restore the .sift files this reconstruction was made with, then save \
                         it again",
                        path.display()
                    ));
                }
                SiftKeypointFill::Cancelled => {
                    return Err(format!("Cannot write {}: cancelled", path.display()));
                }
                SiftKeypointFill::Filled
                | SiftKeypointFill::AlreadyPresent
                | SiftKeypointFill::NotSiftFiles => {}
            }
        }

        let label = format!(
            "Saved {} to {}",
            node.label,
            path.file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_else(|| path.display().to_string())
        );
        {
            let _phase = phase.phase("push version");
            let node = &mut self.scene[index];
            node.history.push(
                EditedReconstruction::new(Arc::new(base)),
                PointMap::Rows(row_map),
                label,
            );
        }
        // The materialisation renumbers, so whatever the selection named has
        // moved with it. One index through one map, which is not a stage.
        let id = self.scene[index].id;
        self.follow_selection_forward(id);
        Ok(())
    }
}

/// The `workspace.relative_path` a Save As of `node` to `path` records in place
/// of the one its value carries, or `None` when that one stands.
///
/// The path from `path`'s directory to the workspace, as
/// [`SfmrReconstruction::measured_workspace_path`](sfmtool_core::SfmrReconstruction::measured_workspace_path)
/// measures it for every other save. `None` when it equals the recorded path,
/// so a Save As that leaves the path as it was writes the value as it stands
/// and mints no version, and when there is nothing to measure (a value with no
/// workspace directory, such as `SfmrReconstruction::demo`'s sphere, or two
/// paths with no common root), where the recorded path is all there is.
fn remeasured_workspace_path(node: &SceneNode, path: &Path) -> Option<String> {
    let base = &node.history.current().base;
    base.measured_workspace_path(path)
        .filter(|measured| *measured != base.metadata.workspace.relative_path)
}

/// The stem of `node`'s file and the directory it is in, or `None` for a node
/// with no path or a path with no stem.
fn file_stem_and_directory(node: &SceneNode) -> Option<(String, Option<PathBuf>)> {
    let stem = node.path.as_deref()?.file_stem()?;
    Some((stem.to_string_lossy().into_owned(), node.file_directory()))
}

/// The next version of the `.sfmr` file named `stem`, given the names of the
/// files beside it (`specs/gui/saving.md` § "The suggested name").
///
/// The version is a `v` or `V` and the digits after it at the end of the stem,
/// following a `_` or a `-` (`bull_v03`, `bull-V7`). It goes up by one,
/// keeping its number of digits (`bull_v03` → `bull_v04`, `bull_v99` →
/// `bull_v100`). A stem with no such ending gets `_v01`, so other digits at the
/// end, such as the image range of a solve's name (`solve_10-17`), are never
/// read as a version. The number is one more than the highest among the
/// stem's own and those of the `existing` `.sfmr` names that differ from the
/// result only in that number, compared without regard to ASCII case, so the
/// name returned is never one of them.
pub(crate) fn next_version_file_name<'a>(
    stem: &str,
    existing: impl IntoIterator<Item = &'a str>,
) -> String {
    // A run of digits too long for a u64 is not read as a version either.
    let (prefix, number, width) = split_version(stem)
        .and_then(|(prefix, digits)| {
            Some((
                prefix.to_string(),
                digits.parse::<u64>().ok()?,
                digits.len(),
            ))
        })
        .unwrap_or_else(|| (format!("{stem}_v"), 0, 2));
    let lowered_prefix = prefix.to_ascii_lowercase();
    let highest = existing
        .into_iter()
        .filter_map(|name| {
            let lowered = name.to_ascii_lowercase();
            let digits = lowered
                .strip_suffix(".sfmr")?
                .strip_prefix(lowered_prefix.as_str())?;
            if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
                return None;
            }
            digits.parse::<u64>().ok()
        })
        .fold(number, u64::max);
    let next = highest.saturating_add(1);
    format!("{prefix}{next:0width$}.sfmr")
}

/// `stem` split before the digits of a version ending (`_v03`, `-V7`), the
/// prefix keeping the `_v`; `None` when the stem has no such ending.
fn split_version(stem: &str) -> Option<(&str, &str)> {
    let digits_start = stem.trim_end_matches(|c: char| c.is_ascii_digit()).len();
    if digits_start == stem.len() {
        return None;
    }
    let (prefix, digits) = stem.split_at(digits_start);
    let before_v = prefix.strip_suffix(['v', 'V'])?;
    if before_v.ends_with(['_', '-']) {
        Some((prefix, digits))
    } else {
        None
    }
}

/// Whether `a` and `b` name one file: compared canonically where both exist,
/// and as written otherwise.
fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}
