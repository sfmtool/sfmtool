// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The feature tool a reconstruction records for its `.sift` files: the switch
//! of that record to `sfmtool`, and what a node without `.sift` files is told.
//!
//! See `specs/gui/index-files.md` § "Switching the SIFT extraction". The steps
//! that read `.sift` files extract the ones that are missing themselves
//! ([`crate::index_files`]), with the feature options the node records in its
//! `.sfmr` workspace definition and only where that names the `sfmtool` feature
//! tool. No step switches the tool. *Switch SIFT Extraction to sfmtool* is the
//! edit that does: it changes a definition that names another tool, in the
//! viewer's memory only and as one version, and extracts nothing.

use std::sync::Arc;
use std::time::Instant;

use sfmtool_core::features::sift::{
    BuildSiftFilesOptions, SFMTOOL_FEATURE_TOOL, SFMTOOL_FEATURE_TYPE,
};
pub(crate) use sfmtool_core::workspace::cache::SWITCH_SIFT_EXTRACTION;
use sfmtool_core::workspace::{has_image_to_gray, WORKSPACE_LAST_RELEASE_READING_VERSION_1};
use sfmtool_core::{EditedReconstruction, ObservationSource, PointMap, SfmrReconstruction};

use crate::action_log::{version_step_text, Kind};
use crate::progress::Collector;
use crate::scene::{ReconId, SceneNode};
use crate::state::{AppState, NOT_LOADED};

#[cfg(test)]
pub(crate) mod tests;

/// The version's label in the Edit History panel.
pub(crate) const VERSION_LABEL: &str = "Switched the SIFT extraction to sfmtool";

/// Whether `recon`'s workspace definition extracts with the `sfmtool` tool, the
/// one tool the viewer can extract with.
pub(crate) fn extracts_with_sfmtool(recon: &SfmrReconstruction) -> bool {
    let tool = &recon.metadata.workspace.contents.feature_tool;
    tool.eq_ignore_ascii_case(SFMTOOL_FEATURE_TOOL)
}

/// Whether `recon`'s observations are feature indexes into its `.sift` files.
fn names_features(recon: &SfmrReconstruction) -> bool {
    matches!(
        recon.point_set.observations,
        ObservationSource::SiftFiles { .. }
    )
}

/// The feature tool `recon` records, as a sentence names it.
fn recorded_tool(recon: &SfmrReconstruction) -> String {
    match recon.metadata.workspace.contents.feature_tool.as_str() {
        "" => "no tool".to_string(),
        tool => format!("'{tool}'"),
    }
}

/// Why the SIFT extraction of `node` cannot be switched to `sfmtool`, or `None`
/// when it can: `busy`, the node's busy or camera model proposal sentence where
/// it has one, then a record that names `sfmtool` already, then observations
/// that are feature indexes, which name features of the files the reconstruction
/// was made from.
///
/// The one gate the menu entry, the wire and the edit ask.
pub(crate) fn switch_sift_extraction_refusal(
    node: &SceneNode,
    busy: Option<&str>,
) -> Option<String> {
    if let Some(busy) = busy {
        return Some(busy.to_string());
    }
    let (recon, label) = (node.recon(), &node.label);
    if extracts_with_sfmtool(recon) {
        return Some(format!(
            "{label} records sfmtool as its SIFT extraction already."
        ));
    }
    names_features(recon).then(|| {
        format!(
            "The observations of {label} are feature indexes into the .sift files of {}, so \
             its SIFT extraction cannot switch to sfmtool: the new files would hold other \
             features. Convert it to embedded patches first.",
            recorded_tool(recon)
        )
    })
}

/// What the entry's hover says of `recon`.
pub(crate) fn switch_sift_extraction_hover(recon: &SfmrReconstruction) -> String {
    format!(
        "This reconstruction records {} as its SIFT extraction, and SfM Explorer extracts \
         features with the sfmtool tool only. Switch the record to sfmtool with its default \
         options, as one version. No feature is extracted now: the first step that needs the \
         .sift files makes them. The workspace's .sfm-workspace.json is not changed. Undo \
         (Ctrl+Z) puts the old record back, and a save writes the new one into the .sfmr.",
        recorded_tool(recon)
    )
}

impl AppState {
    /// Why no run can extract `id`'s `.sift` files as the node stands, or `None`
    /// where one can or where the node records another feature tool, which the
    /// workspace's cache says itself
    /// ([`WorkspaceCacheError::FeaturesOfAnotherTool`](sfmtool_core::workspace::cache::WorkspaceCacheError::FeaturesOfAnotherTool)).
    pub(crate) fn sift_files_remedy(&self, id: ReconId) -> Option<String> {
        let node = self.node(id)?;
        let (recon, label) = (node.recon(), &node.label);
        if recon.image_set.images.is_empty() {
            return Some(format!(
                "{label} has no images, so there are no .sift files to make."
            ));
        }
        if !recon.workspace_dir.is_dir() {
            return Some(format!(
                "The workspace directory '{}' of {label} is not there, so its photographs \
                 cannot be read.",
                recon.workspace_dir.display()
            ));
        }
        let options = &recon.metadata.workspace.contents.feature_options;
        (extracts_with_sfmtool(recon) && !has_image_to_gray(options)).then(|| {
            format!(
                "{label} records version 1 sfmtool settings, with no image_to_gray, and no \
                 .sift file is written from version 1 settings. sfmtool \
                 {WORKSPACE_LAST_RELEASE_READING_VERSION_1} is the last release that converts \
                 them: install it and run `sfm ws upgrade` on the workspace."
            )
        })
    }

    /// Whether any image of `id` has a `.sift` file where the node looks for
    /// it, `true` when it is not loaded.
    ///
    /// **Stats `.sift` paths** until it finds one, so a capture with features
    /// costs a single stat and one without costs one per image.
    pub(crate) fn has_sift_sources(&self, id: ReconId) -> bool {
        let Some(node) = self.node(id) else {
            return true;
        };
        let recon = node.recon();
        (recon.image_set.images.iter())
            .any(|image| recon.sift_path_for_image_name(&image.name).is_file())
    }

    /// Switch `id`'s workspace definition to the `sfmtool` feature tool with its
    /// default options and the folder `sfm ws init` names for them, as its next
    /// version. No feature is extracted and no file is written.
    ///
    /// No point moves and no image is renumbered. The `.sift` files are looked
    /// for in another folder afterwards, so what was cached of them is dropped
    /// here, and the caller drops its panels' caches for the node.
    ///
    /// Refused in [`switch_sift_extraction_refusal`]'s words. Records its own
    /// outcome as an `Edit`.
    pub(crate) fn switch_sift_extraction(&mut self, id: ReconId) -> Result<(), String> {
        let started = Instant::now();
        let collector = Collector::new(self.action_log.detailed_timing());
        match self.switch_sift_extraction_inner(id, &collector) {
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

    /// The edit itself: `Ok` carries the Action Log's sentence.
    fn switch_sift_extraction_inner(
        &mut self,
        id: ReconId,
        collector: &Collector,
    ) -> Result<String, String> {
        let index = self.node_index(id).map_err(|_| NOT_LOADED.to_string())?;
        let busy = self.edit_refusal(id);
        let node = &self.scene[index];
        if let Some(why) = switch_sift_extraction_refusal(node, busy.as_deref()) {
            return Err(why);
        }
        // The definition is the base's, so a value with point edits over its base
        // is materialised first, as every whole-value edit does.
        let edited = node.history.current();
        let (mut value, map) = if edited.has_edits() {
            let _phase = collector.phase("materialise");
            let (value, map) = edited.materialize();
            (value, PointMap::Rows(map))
        } else {
            (edited.base.clone_for_edit(), PointMap::Removed(Vec::new()))
        };
        let from = recorded_tool(&value);
        let options = BuildSiftFilesOptions::sfmtool_defaults();
        let folder = options.feature_prefix_dir.to_string_lossy().into_owned();
        // The paths of the definition are left alone.
        let contents = &mut value.metadata.workspace.contents;
        contents.feature_tool = SFMTOOL_FEATURE_TOOL.to_string();
        contents.feature_type = SFMTOOL_FEATURE_TYPE.to_string();
        contents.feature_options = options.feature_options;
        let old_folder = std::mem::replace(&mut contents.feature_prefix_dir, folder.clone());
        let text = format!(
            "Switched the SIFT extraction of {} from {from} to sfmtool: its .sift files go in \
             {folder}, moved from {old_folder}",
            node.label
        );
        let node = &mut self.scene[index];
        let serial = {
            let _phase = collector.phase("push version");
            (node.history).push(
                EditedReconstruction::new(Arc::new(value)),
                map,
                VERSION_LABEL,
            )
        };
        let parent = crate::state::edits::version_before(node, serial);
        self.follow_selection_forward(id);
        self.sift_cache.retain(|image, _| image.recon != id);
        Ok(version_step_text(&text, parent, serial))
    }
}
