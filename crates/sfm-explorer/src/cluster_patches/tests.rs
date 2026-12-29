// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The cluster patches of a node: how it finds them and when it looks again.
//! Core's own tests (`bench::cluster_patches`, `workspace::cache`) assert the
//! key, what a build writes and the read of the clusters.
//!
//! Over the SIFT index's workspace fixture ([`crate::sift_index::tests`]), which
//! writes a `.sift` file and a photograph per image and builds both files.

use std::path::{Path, PathBuf};

use sfmtool_core::bench::CLUSTER_PATCHES_DIR_NAME;

use crate::action_log::{Actor, Kind};
use crate::index_files::IndexFileState;
use crate::scene::ImageRef;
use crate::sift_index::tests::{index_of, searchable, state_in, with_sift_files};
use crate::state::AppState;

/// The cluster-patches files in the workspace at `dir`.
pub(crate) fn cluster_patches_in(dir: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(dir.join(CLUSTER_PATCHES_DIR_NAME));
    let mut paths: Vec<PathBuf> = (entries.into_iter().flatten())
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "matches"))
        .collect();
    paths.sort();
    paths
}

/// The one cluster-patches file in the workspace at `dir`.
pub(crate) fn patches_of(dir: &Path) -> PathBuf {
    let paths = cluster_patches_in(dir);
    let [path] = &paths[..] else {
        panic!("not one file: {paths:?}");
    };
    path.clone()
}

/// The row that says the cluster patches `held` were found.
fn found_row(held: &super::ClusterPatches) -> (Actor, String) {
    let row = format!(
        "Found the cluster patches of demo: {} with {} clusters",
        held.path.display(),
        held.clusters
    );
    (Actor::Viewer, row)
}

/// The rows that say cluster patches were found.
fn found_rows(state: &AppState) -> Vec<(Actor, String)> {
    let rows = state.action_log.entries();
    rows.filter(|row| row.text.starts_with("Found the cluster patches"))
        .map(|row| (row.actor, row.text.clone()))
        .collect()
}

/// A node holds what its workspace has at the path the key names, and what the
/// file says of itself.
#[test]
fn a_built_file_is_held_with_what_it_says() {
    let dir = tempfile::tempdir().unwrap();
    let (state, id, _) = searchable(dir.path());
    let held = state.cluster_patches(id).expect("built");
    assert_eq!(held.path, patches_of(dir.path()));
    let data = sfmtool_matches_format::read_matches(&held.path).expect("a readable file");
    assert_eq!(data.image_names.len(), held.images);
    assert_eq!(data.metadata.cluster_count, Some(held.clusters as u32));
    assert_eq!(
        data.metadata.cluster_member_count,
        Some(held.members as u32)
    );
    assert!(held.clusters > 0, "the planted patch clusters");
    assert_eq!(found_rows(&state), [found_row(held)]);
}

/// Another image set has no cluster patches, and undoing it finds the first
/// file again; a version that moves no image keeps the file, with no row.
#[test]
fn removing_an_image_lets_go_of_the_file_and_undo_finds_it_again() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, label) = searchable(dir.path());
    let built = state.cluster_patches(id).expect("built").clone();
    state
        .set_bench_verdict(id, &label, 0, sfmtool_core::bench::Verdict::Out)
        .expect("a verdict is a version");
    state.refresh_index_files(id);
    assert_eq!(state.cluster_patches(id), Some(&built));

    state
        .delete_image(ImageRef::new(id, 5))
        .expect("an image the node can lose");
    state.refresh_index_files(id);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);
    assert_eq!(found_rows(&state), [found_row(&built)]);

    state.undo(id).expect("the removal is undone");
    state.refresh_index_files(id);
    assert_eq!(state.cluster_patches(id), Some(&built));
    assert_eq!(found_rows(&state), [found_row(&built), found_row(&built)]);
}

/// Features extracted again have no cluster patches, and the file of the ones
/// before stays where it is.
#[test]
fn features_extracted_again_have_no_cluster_patches() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let built = patches_of(dir.path());
    let recon = state.node(id).expect("loaded").recon();
    crate::sift_index::tests::write_sift(
        &recon.sift_path_for_image(2).unwrap(),
        &recon.image_set.images[2].name,
        &vec![vec![7u8; 128]; 2],
        &[[10.0, 20.0], [30.0, 40.0]],
    );
    state.look_for_index_files(id);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);
    assert_eq!(patches_of(dir.path()), built);
}

/// The next frame sees that the file is gone and that it is back, with no step
/// in between. The index being gone does not matter to it.
#[test]
fn a_frame_sees_the_file_go_and_appear() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let built = state.cluster_patches(id).expect("built").clone();
    let bytes = std::fs::read(&built.path).unwrap();
    std::fs::remove_file(index_of(dir.path())).unwrap();
    state.refresh_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::None);
    assert_eq!(state.cluster_patches(id), Some(&built));

    std::fs::remove_file(&built.path).unwrap();
    state.refresh_index_files(id);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);

    std::fs::write(&built.path, &bytes).unwrap();
    state.refresh_index_files(id);
    assert_eq!(state.cluster_patches(id), Some(&built));
}

/// A file that does not read is told of once, by the viewer, and is no file to
/// read from.
#[test]
fn a_damaged_file_is_told_of_once() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let path = state.cluster_patches(id).expect("built").path.clone();
    std::fs::write(&path, b"no archive").unwrap();
    for _ in 0..2 {
        state.look_for_index_files(id);
    }
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);
    let why = state.cluster_patches_look_error(id).expect("it says why");
    assert!(why.contains(&path.display().to_string()), "{why}");
    let failed: Vec<_> = (state.action_log.entries())
        .filter(|row| row.failed)
        .map(|row| (row.actor, row.text.as_str()))
        .collect();
    assert_eq!(failed, [(Actor::Viewer, why.as_str())]);
}

/// A file beside the `.sfmr`, where the viewer once wrote them, is not looked at
/// and not touched, and nothing is said of it: the node has no cluster patches.
#[test]
fn a_file_beside_the_sfmr_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let (_built, _, _) = searchable(dir.path());
    let beside = dir.path().join("demo-cluster-patches.matches");
    std::fs::rename(patches_of(dir.path()), &beside).unwrap();
    let bytes = std::fs::read(&beside).unwrap();

    let (mut state, id) = state_in(dir.path());
    state.refresh_index_files(id);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);
    assert_eq!(state.cluster_patches_look_error(id), None);
    let said = (state.action_log.entries()).any(|row| row.text.contains("cluster patches"));
    assert!(!said, "there is nothing to say of it");
    assert_eq!(std::fs::read(&beside).unwrap(), bytes);
}

/// A file that is not there is the ordinary state, not a refusal, and the look
/// is remembered.
#[test]
fn looking_for_a_file_that_is_not_there_is_silent_and_remembered() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    with_sift_files(&state, id, [900.0, 500.0]);
    state.refresh_index_files(id);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);
    let said = state
        .action_log
        .entries()
        .any(|row| row.kind == Kind::Bench);
    assert!(!said, "a file that is not there is the ordinary state");
    assert!(state.cluster_patches.contains_key(&id));
}

/// A second session finds the file the first one built, with a row of the
/// viewer's own.
#[test]
fn a_later_session_finds_the_file_on_sight() {
    let dir = tempfile::tempdir().unwrap();
    let (_built, _, _) = searchable(dir.path());
    let (mut state, id) = state_in(dir.path());
    state.refresh_index_files(id);
    let held = state.cluster_patches(id).expect("it is there");
    assert_eq!(held.path, patches_of(dir.path()));
    let rows = found_rows(&state);
    assert!(matches!(&rows[..], [(Actor::Viewer, _)]), "{rows:?}");
}
