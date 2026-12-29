// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The switch of the recorded SIFT extraction to `sfmtool`: when it is refused,
//! what it changes and leaves alone, and that a run extracts features for the
//! node afterwards and only then.
//!
//! The fixture is an `embedded_patches` node saved as `demo.sfmr` in a
//! temporary directory that is also its workspace, with one of seoul_bull's
//! photographs at the path of each of its eight images and no `.sift` file.

use std::path::Path;

use sfmtool_core::features::sift::WORKSPACE_CONFIG_FILE;

use super::*;
use crate::index_files::IndexFileState;
use crate::state::edits::tests::projected_embedded_demo;
use crate::state::edits::ConfiguredOp;

const SEOUL_BULL: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../test-data/images/seoul_bull_sculpture"
);

/// The prefix directory the fixture's `colmap` definition names.
const COLMAP_PREFIX: &str = "features/sift-colmap-test";

/// The prefix directory the fixture's own `sfmtool` definition names, which is
/// not the default one, so a test can tell the node's options from the defaults.
const OWN_PREFIX: &str = "features/sift-sfmtool-own";

/// A state holding the fixture node, whose workspace definition names
/// `feature_tool`, with a photograph at each image's path in `dir`.
fn state_in(dir: &Path, feature_tool: &str) -> (AppState, ReconId) {
    let mut recon = projected_embedded_demo(12);
    recon.workspace_dir = dir.to_path_buf();
    recon.metadata.workspace.absolute_path = dir.display().to_string();
    recon.metadata.workspace.relative_path = ".".into();
    let contents = &mut recon.metadata.workspace.contents;
    contents.feature_tool = feature_tool.into();
    if feature_tool == SFMTOOL_FEATURE_TOOL {
        contents.feature_type = "sift-sfmtool".into();
        contents.feature_options = BuildSiftFilesOptions::sfmtool_defaults().feature_options;
        contents.feature_prefix_dir = OWN_PREFIX.into();
    } else {
        contents.feature_type = "sift-colmap".into();
        contents.feature_options = serde_json::json!({ "max_num_features": 8192 });
        contents.feature_prefix_dir = COLMAP_PREFIX.into();
    }
    for (i, image) in recon.image_set.images.iter().enumerate() {
        let from = Path::new(SEOUL_BULL).join(format!("seoul_bull_sculpture_{:02}.jpg", i + 1));
        std::fs::copy(from, dir.join(&image.name)).expect("the photograph is copied");
    }
    let mut node = SceneNode::demo(recon);
    node.path = Some(dir.join("demo.sfmr"));
    let mut state = AppState::new();
    state.append_node(node);
    let id = state.selected_recon.expect("a selected reconstruction");
    (state, id)
}

/// The fixture with a `colmap` definition, for which no run extracts features.
pub(crate) fn state_with_photographs(dir: &Path) -> (AppState, ReconId) {
    state_in(dir, "colmap")
}

/// Whether every image of `id` has a `.sift` file where the node looks for it.
fn every_sift_file_is_there(state: &AppState, id: ReconId) -> bool {
    let recon = state.node(id).expect("loaded").recon();
    (0..recon.image_set.images.len())
        .all(|image| recon.sift_path_for_image(image).unwrap().is_file())
}

/// Start a step on `id` that reads the SIFT index and run it to its end: what
/// it ended with, and the nodes the frame drops its panels' caches of.
///
/// The photographs are not the size of the fixture's cameras, so the run fails
/// once it has the index, which is all these tests ask of it.
fn run_a_step_that_reads_the_index(state: &mut AppState, id: ReconId) -> (String, Vec<ReconId>) {
    let expand = ConfiguredOp::at_defaults(&sfmtool_ops::ExpandAllTrackViews);
    state.start_op(id, &expand).expect("it starts");
    let polled = state.finish_background_tasks();
    let entry = state.action_log.entries().next_back().expect("an entry");
    assert!(entry.failed, "{}", entry.text);
    (entry.text.clone(), polled.installed)
}

/// The switch is refused on a node that records `sfmtool` already, on one whose
/// observations are feature indexes, since the new files would hold other
/// features, and on a busy one. The step logs the refusal and pushes nothing.
#[test]
fn the_switch_is_refused_where_there_is_nothing_to_switch_or_it_would_break_feature_indexes() {
    let refused = |state: &mut AppState, id: ReconId| {
        let versions = state.node(id).unwrap().history.versions().len();
        let why = state.switch_sift_extraction(id).expect_err("refused");
        let busy = state.edit_refusal(id);
        let node = state.node(id).unwrap();
        let asked = switch_sift_extraction_refusal(node, busy.as_deref());
        assert_eq!(asked.as_ref(), Some(&why));
        assert_eq!(node.history.versions().len(), versions);
        let entry = state.action_log.entries().next_back().expect("an entry");
        assert!(entry.failed && entry.text == why, "{}", entry.text);
        why
    };
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path(), "sfmtool");
    let why = refused(&mut state, id);
    assert!(why.contains("records sfmtool"), "{why}");

    let mut state = AppState::new();
    let id = state.append_node(SceneNode::demo(SfmrReconstruction::demo(12)));
    let why = refused(&mut state, id);
    assert!(why.contains("feature indexes"), "{why}");
    assert!(why.contains("'none'"), "{why}");

    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path(), "colmap");
    let expand = ConfiguredOp::at_defaults(&sfmtool_ops::ExpandAllTrackViews);
    state.start_op(id, &expand).expect("it starts");
    let why = refused(&mut state, id);
    assert!(why.contains("is busy"), "{why}");
    state.cancel_background_tasks();
    state.finish_background_tasks();
}

/// The switch names `sfmtool`, its default options and their folder in the
/// definition the node holds, as one version, and writes no file: no `.sift`
/// file, and not the workspace's `.sfm-workspace.json`. Undo puts the old
/// definition back.
#[test]
fn the_switch_changes_the_node_s_definition_only_and_is_undone_as_one_version() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path(), "colmap");
    let on_disk =
        r#"{"feature_tool": "colmap", "feature_prefix_dir": "features/sift-colmap-test"}"#;
    std::fs::write(dir.path().join(WORKSPACE_CONFIG_FILE), on_disk).unwrap();
    let versions = state.node(id).unwrap().history.versions().len();
    let points = state.node(id).unwrap().edited().point_count();

    state.switch_sift_extraction(id).expect("it switches");
    let defaults = BuildSiftFilesOptions::sfmtool_defaults();
    let folder = defaults.feature_prefix_dir.display();
    let entry = state.action_log.entries().next_back().expect("an entry");
    assert!(!entry.failed, "{}", entry.text);
    assert_eq!(entry.kind, Kind::Edit);
    let said = format!(
        "Switched the SIFT extraction of demo from 'colmap' to sfmtool: its .sift files go in \
         {folder}, moved from {COLMAP_PREFIX}"
    );
    assert!(entry.text.starts_with(&said), "{}", entry.text);

    let node = state.node(id).unwrap();
    assert_eq!(node.history.versions().len(), versions + 1);
    assert_eq!(node.history.current_version().label, VERSION_LABEL);
    assert_eq!(node.edited().point_count(), points);
    let contents = &node.recon().metadata.workspace.contents;
    assert_eq!(contents.feature_tool, "sfmtool");
    assert_eq!(contents.feature_type, "sift-sfmtool");
    assert_eq!(contents.feature_options, defaults.feature_options);
    assert_eq!(
        Path::new(&contents.feature_prefix_dir),
        defaults.feature_prefix_dir
    );
    assert!(!dir.path().join("features").exists());
    assert_eq!(
        std::fs::read_to_string(dir.path().join(WORKSPACE_CONFIG_FILE)).unwrap(),
        on_disk
    );

    state.undo(id).expect("the switch is undone");
    let contents = &state.node(id).unwrap().recon().metadata.workspace.contents;
    assert_eq!(contents.feature_tool, "colmap");
    assert_eq!(contents.feature_prefix_dir, COLMAP_PREFIX);
}

/// A pending point edit is folded into the switched version, which keeps the
/// points that were left.
#[test]
fn the_switch_folds_in_a_pending_point_edit() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path(), "colmap");
    let points = state.node(id).unwrap().edited().point_count();
    state
        .delete_point(crate::scene::PointRef::new(id, 2))
        .expect("a live point");
    assert!(state.node(id).unwrap().edited().has_edits(), "test setup");

    state.switch_sift_extraction(id).expect("it switches");
    let node = state.node(id).unwrap();
    assert!(!node.edited().has_edits());
    assert_eq!(node.edited().point_count(), points - 1);
    assert!(extracts_with_sfmtool(node.recon()));
}

/// A run extracts no feature for a node that records `colmap`. After the switch
/// the same run extracts every image's and builds the index, in the folder the
/// node then names. Undoing the switch leaves the node without an index, on the
/// next frame, and the redo finds the one that was built.
#[test]
fn a_run_extracts_features_after_the_switch_and_undo_looks_for_the_index_again() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path(), "colmap");
    run_a_step_that_reads_the_index(&mut state, id);
    assert!(!dir.path().join("features").exists());
    assert_eq!(state.sift_index_state(id), IndexFileState::None);

    state.switch_sift_extraction(id).expect("it switches");
    run_a_step_that_reads_the_index(&mut state, id);
    assert!(every_sift_file_is_there(&state, id));
    assert!(!dir.path().join(COLMAP_PREFIX).exists());
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);

    state.undo(id).expect("the switch is undone");
    state.refresh_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::None);

    state.redo(id).expect("the switch is redone");
    state.refresh_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
}

/// A run of an op that reads the SIFT index extracts the `.sift` files that are
/// not there, with the node's own options and folder, and builds the index, and
/// the node's row has it when the run is over, also when the run then failed. The
/// panels read the node's files again.
///
/// A photograph written again afterwards does not have its features extracted
/// again: the `.sift` file older than it stays as it is, and so does the index.
#[test]
fn a_run_that_reads_the_index_builds_what_is_missing_and_keeps_an_older_sift_file() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path(), "sfmtool");
    state.refresh_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::None);

    let (ended, installed) = run_a_step_that_reads_the_index(&mut state, id);
    assert!(ended.contains("its camera is"), "{ended}");
    assert!(every_sift_file_is_there(&state, id));
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(installed, [id]);
    let recon = state.node(id).unwrap().recon();
    let sift = recon.sift_path_for_image(0).unwrap();
    assert!(sift.starts_with(dir.path().join(OWN_PREFIX)));

    let photograph = dir.path().join(&recon.image_set.images[0].name);
    let other = Path::new(SEOUL_BULL).join("seoul_bull_sculpture_17.jpg");
    std::fs::write(&photograph, std::fs::read(other).unwrap()).unwrap();
    let written = |path: &Path| std::fs::metadata(path).unwrap().modified().unwrap();
    // Set, so that the test waits for no clock.
    let later = written(&sift) + std::time::Duration::from_secs(60);
    let file = std::fs::File::options().write(true).open(&photograph);
    file.unwrap().set_modified(later).unwrap();
    let before = std::fs::read(&sift).unwrap();
    let index = state.sift_index(id).unwrap().path.clone();
    run_a_step_that_reads_the_index(&mut state, id);
    assert!(std::fs::read(&sift).unwrap() == before, "extracted again");
    assert_eq!(state.sift_index(id).unwrap().path, index);
}
