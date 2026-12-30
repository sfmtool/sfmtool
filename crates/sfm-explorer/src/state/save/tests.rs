// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Save and Save As end to end: what reaches the disk, what the history holds
//! afterwards, and what the dirty marker says on either side of it.

use std::path::PathBuf;

use sfmtool_core::SfmrReconstruction;

use crate::scene::{PointRef, ReconId, SceneNode};
use crate::state::AppState;
use crate::test_support::{assert_timed_from_the_work, phase_note, phase_rows};

/// A state holding one demo node that came from `dir/recon.sfmr`, selected.
///
/// Built with [`SceneNode::from_path`] rather than by reading a file back:
/// loading resolves a workspace directory, which a temp dir holding one `.sfmr`
/// and nothing else has none of, and none of these tests is about that. What
/// matters here is the state a loaded node is in -- a path, and a cursor at the
/// version the disk serial names, which is to say clean.
fn state_from_file(dir: &std::path::Path) -> (AppState, ReconId, PathBuf) {
    let path = dir.join("recon.sfmr");
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::from_path(&path, SfmrReconstruction::demo(64)));
    (state, id, path)
}

/// The Action Log's texts, oldest first.
fn texts(state: &AppState) -> Vec<String> {
    state
        .action_log
        .entries()
        .map(|entry| entry.text.clone())
        .collect()
}

#[test]
fn a_loaded_node_starts_clean_and_an_edit_makes_it_dirty() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (mut state, id, _) = state_from_file(&dir);
    assert!(!state.is_dirty(id));
    assert!(!state.any_dirty());

    state
        .delete_point(PointRef::new(id, 3))
        .expect("a live point");

    assert!(state.is_dirty(id));
    assert_eq!(state.dirty_labels(), vec!["recon".to_string()]);
}

#[test]
fn a_node_that_came_from_no_file_has_only_save_as() {
    // Untouched demo data is not unsaved work, so it carries no marker; what it
    // has no way of doing is writing over a file it never had.
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::demo(SfmrReconstruction::demo(16)));

    assert!(!state.is_dirty(id));
    let error = state.save_node(id).expect_err("no file to write over");
    assert!(error.contains("came from no file"), "{error}");
}

#[test]
fn a_save_with_an_overlay_materialises_into_a_version_the_cursor_sits_on() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (mut state, id, path) = state_from_file(&dir);
    let versions_before = state.scene[0].history.versions().len();

    state
        .delete_point(PointRef::new(id, 3))
        .expect("a live point");
    state.save_node(id).expect("a writable path");

    let node = &state.scene[0];
    // The deletion, then the materialisation: two more versions.
    assert_eq!(node.history.versions().len(), versions_before + 2);
    let current = node.history.current();
    assert!(current.deleted_points.is_empty());
    assert!(current.added.points.is_empty());
    // The disk mark is on the version the cursor is on, so nothing is dirty.
    assert_eq!(
        node.history.disk_serial(),
        node.history.current_version().serial
    );
    assert!(!node.is_dirty());

    // And the hash the session holds for that base is the file's own.
    let stored = sfmtool_sfmr_format::read_sfmr_content_hash(&path).expect("a written file");
    assert_eq!(
        current
            .base_content_hash()
            .expect("hashable")
            .content_xxh128,
        stored.content_xxh128
    );
}

#[test]
fn a_save_stamps_the_provenance_it_hashed() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (mut state, id, path) = state_from_file(&dir);

    state
        .delete_point(PointRef::new(id, 3))
        .expect("a live point");
    state.save_node(id).expect("a writable path");

    let metadata = sfmtool_sfmr_format::read_sfmr_metadata(&path).expect("a written file");
    assert_eq!(metadata.operation, "edit");
    assert_eq!(metadata.tool, "sfm-explorer");
    assert_eq!(metadata.version, sfmtool_sfmr_format::SFMR_FORMAT_VERSION);
}

#[test]
fn an_id_from_before_a_save_still_resolves_after_it() {
    // The property a save keeps without writing anything down. The id a point is
    // *shown* under moves onto the file just written, since that is the file a
    // reader now has; the id taken before the save keeps landing on the same
    // point, because the version the save materialised from is still a version
    // of this session's graph and the materialisation's row map is one more step
    // along it.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (mut state, id, _) = state_from_file(&dir);
    let before = crate::scene::point_id(&state.scene[0], 40);

    state
        .delete_point(PointRef::new(id, 3))
        .expect("a live point");
    state.save_node(id).expect("a writable path");

    let node = &state.scene[0];
    // Row 40 shifted down to 39 in the written file, and the id follows it there.
    let after = crate::scene::point_id(node, 39);
    assert_ne!(after, before);
    assert!(after.ends_with("_39"), "{after}");
    let hash = before.split('_').nth(1).expect("pt3d_<hash>_<index>");
    assert_eq!(crate::point_ids::resolve(node, hash, 40), Ok(39));
}

#[test]
fn a_save_with_no_overlay_writes_the_value_and_mints_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (mut state, id, _) = state_from_file(&dir);
    let versions_before = state.scene[0].history.versions().len();
    let hash_before = state.scene[0]
        .edited()
        .base_content_hash()
        .expect("hashable")
        .content_xxh128
        .clone();

    state.save_node(id).expect("a writable path");

    let node = &state.scene[0];
    assert_eq!(node.history.versions().len(), versions_before);
    assert_eq!(
        node.edited()
            .base_content_hash()
            .expect("hashable")
            .content_xxh128,
        hash_before
    );
    assert!(!node.is_dirty());
}

/// A node whose value holds no image readings, as one a solve or an import
/// builds, and a save gathers them, here from each image's `.sift` file. The
/// save folds them into a version of its own before it writes, so the version
/// the session holds is the content of the file on disk and its hash is the
/// file's.
#[test]
fn a_save_of_a_value_without_readings_records_the_hash_of_the_file_written() {
    use sfmtool_core::features::sift::ImageToGray;
    use sfmtool_sift_format::*;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let mut recon = SfmrReconstruction::demo(32);
    recon.workspace_dir = dir.clone();
    recon.image_set.image_to_gray = None;
    let conversion = ImageToGray::default().to_json();
    for i in 0..recon.image_set.images.len() {
        recon.image_set.images[i].readings = None;
        let data = SiftData {
            feature_tool_metadata: FeatureToolMetadata {
                feature_tool: "sfmtool".into(),
                feature_type: "sift".into(),
                feature_options: serde_json::json!({ "image_to_gray": conversion }),
            },
            metadata: SiftMetadata {
                version: 2,
                image_name: recon.image_set.images[i].name.clone(),
                image_file_xxh128: "00000000000000000000000000000000".into(),
                image_file_size: 1,
                image_width: 1920,
                image_height: 1080,
                feature_count: 0,
                sharpness: 0.25 * (i + 1) as f64,
                gradient_structure_tensor_xx_yy_xy: [0.5, 0.25, 0.0],
            },
            content_hash: SiftContentHash::default(),
            positions_xy: ndarray::Array2::zeros((0, 2)),
            affine_shapes: ndarray::Array3::zeros((0, 2, 2)),
            descriptors: ndarray::Array2::zeros((0, 128)),
            thumbnail_y_x_rgb: ndarray::Array3::zeros((THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3)),
        };
        let sift = recon.sift_path_for_image(i).unwrap();
        write_sift(&sift, &data, 3, &sfmtool_core::progress::Progress::none())
            .expect("a writable temp dir");
        let (_, _, hash) = read_sift_metadata(&sift).expect("just written");
        if let sfmtool_core::ObservationSource::SiftFiles {
            sift_content_hashes,
            ..
        } = &mut recon.point_set.observations
        {
            sift_content_hashes[i] =
                sfmtool_archive_io::parse_hash_bytes(&hash.content_xxh128).unwrap();
        }
    }
    let path = dir.join("recon.sfmr");
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::from_path(&path, recon));
    let versions_before = state.scene[0].history.versions().len();

    state
        .save_node(id)
        .expect("the readings are in the .sift files");

    let written = sfmtool_sfmr_format::read_sfmr(&path).expect("a readable file");
    let readings = written.image_readings.expect("a file holds its readings");
    assert_eq!(readings.sharpness[3], 1.0);
    let node = &state.scene[0];
    assert_eq!(node.history.versions().len(), versions_before + 1);
    assert!(node.edited().base.image_set.has_image_readings());
    assert_eq!(
        node.edited()
            .base_content_hash()
            .expect("hashable")
            .content_xxh128,
        written.content_hash.content_xxh128
    );
    assert!(!node.is_dirty());
}

/// A `sift_files` node whose value holds no inline keypoints, as one read
/// from a version 16 file whose `.sift` files were missing when it was opened,
/// and a save reads them from the `.sift` files now there. The save folds them
/// into a version of its own before it writes, so the version the session
/// holds is the content of the file on disk and its hash is the file's.
#[test]
fn a_save_of_a_value_without_keypoints_records_the_hash_of_the_file_written() {
    use sfmtool_sift_format::*;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let mut recon = SfmrReconstruction::demo(32);
    recon.workspace_dir = dir.clone();
    let keypoints = recon
        .keypoints_xy()
        .expect("the demo states its pixels")
        .clone();
    let features = recon.feature_indexes().unwrap().to_vec();
    for i in 0..recon.image_set.images.len() {
        let count = recon.point_set.max_track_feature_index[i] as usize + 1;
        let mut positions = ndarray::Array2::<f32>::zeros((count, 2));
        for (row, obs) in recon.point_set.tracks.iter().enumerate() {
            if obs.image_index as usize == i {
                positions[[features[row] as usize, 0]] = keypoints[[row, 0]];
                positions[[features[row] as usize, 1]] = keypoints[[row, 1]];
            }
        }
        let data = SiftData {
            feature_tool_metadata: FeatureToolMetadata {
                feature_tool: "sfmtool".into(),
                feature_type: "sift".into(),
                feature_options: serde_json::json!({ "image_to_gray": {"formula": "G"} }),
            },
            metadata: SiftMetadata {
                version: 2,
                image_name: recon.image_set.images[i].name.clone(),
                image_file_xxh128: "00000000000000000000000000000000".into(),
                image_file_size: 1,
                image_width: 1920,
                image_height: 1080,
                feature_count: count as u32,
                sharpness: 0.0,
                gradient_structure_tensor_xx_yy_xy: [0.0; 3],
            },
            content_hash: SiftContentHash::default(),
            positions_xy: positions,
            affine_shapes: ndarray::Array3::zeros((count, 2, 2)),
            descriptors: ndarray::Array2::zeros((count, 128)),
            thumbnail_y_x_rgb: ndarray::Array3::zeros((THUMBNAIL_SIZE, THUMBNAIL_SIZE, 3)),
        };
        let sift = recon.sift_path_for_image(i).unwrap();
        write_sift(&sift, &data, 3, &sfmtool_core::progress::Progress::none())
            .expect("a writable temp dir");
        let (_, _, hash) = read_sift_metadata(&sift).expect("just written");
        if let sfmtool_core::ObservationSource::SiftFiles {
            sift_content_hashes,
            ..
        } = &mut recon.point_set.observations
        {
            sift_content_hashes[i] =
                sfmtool_archive_io::parse_hash_bytes(&hash.content_xxh128).unwrap();
        }
    }
    let recon = crate::test_support::without_inline_keypoints(recon);
    let path = dir.join("recon.sfmr");
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::from_path(&path, recon));
    let versions_before = state.scene[0].history.versions().len();

    state
        .save_node(id)
        .expect("the keypoints are in the .sift files");

    let written = sfmtool_sfmr_format::read_sfmr(&path).expect("a readable file");
    assert_eq!(written.keypoints_xy.as_ref(), Some(&keypoints));
    let node = &state.scene[0];
    assert_eq!(node.history.versions().len(), versions_before + 1);
    assert_eq!(node.edited().base.keypoints_xy(), Some(&keypoints));
    assert_eq!(
        node.edited()
            .base_content_hash()
            .expect("hashable")
            .content_xxh128,
        written.content_hash.content_xxh128
    );
    assert!(!node.is_dirty());
    let entry = state
        .action_log
        .entries()
        .next_back()
        .expect("the save's entry");
    assert!(
        phase_rows(&entry.detail)
            .iter()
            .any(|(name, _, _)| *name == "keypoints"),
        "{:?}",
        entry.detail
    );
}

/// A `sift_files` node whose value holds no inline keypoints, with no `.sift`
/// files to read them from: the save is refused before anything is pushed or
/// written, naming the `.sift` file it could not read and saying to restore
/// the files, and the node keeps its unsaved edit.
#[test]
fn a_save_of_a_value_without_keypoints_or_sift_files_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let mut recon = SfmrReconstruction::demo(32);
    recon.workspace_dir = dir.clone();
    let missing = recon.sift_path_for_image(0).unwrap();
    let recon = crate::test_support::without_inline_keypoints(recon);
    let path = dir.join("recon.sfmr");
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::from_path(&path, recon));
    state
        .delete_point(PointRef::new(id, 3))
        .expect("a live point");
    assert!(state.is_dirty(id));
    let versions_before = state.scene[0].history.versions().len();

    let why = state
        .save_node(id)
        .expect_err("no .sift file can supply the keypoints");

    assert!(
        why.contains(&format!("{}: no such file", missing.display())),
        "{why}"
    );
    assert!(why.contains("Restore the .sift files"), "{why}");
    assert_eq!(state.scene[0].history.versions().len(), versions_before);
    assert!(!path.exists(), "a refused save wrote {}", path.display());
    assert!(state.is_dirty(id));
}

#[test]
fn save_as_writes_elsewhere_and_re_points_the_node() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::demo(SfmrReconstruction::demo(16)));
    let path = dir.join("chosen.sfmr");

    state
        .save_node_as(id, &path, None)
        .expect("a writable path");

    let node = &state.scene[0];
    assert_eq!(node.path.as_deref(), Some(path.as_path()));
    assert_eq!(node.label, "chosen");
    assert!(!node.is_dirty());
    assert!(path.exists());
}

/// A Save As re-points the node at the path spelled the platform's way, as an
/// open does, however the caller spelled it.
#[test]
fn save_as_keeps_the_new_path_spelled_the_platform_s_way() {
    let tmp = tempfile::tempdir().unwrap();
    let plain = tmp.path().join("chosen.sfmr");
    let spelled = PathBuf::from(format!("{}/./chosen.sfmr", tmp.path().display()));
    assert_ne!(spelled.as_os_str(), plain.as_os_str());
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::demo(SfmrReconstruction::demo(16)));

    state
        .save_node_as(id, &spelled, None)
        .expect("a writable path");

    assert_eq!(
        state.scene[0]
            .path
            .as_deref()
            .map(std::path::Path::as_os_str),
        Some(plain.as_os_str())
    );
    assert!(plain.exists());
}

/// A Save As that states a workspace path records it, and the value the session
/// holds is the value that reached the disk: the metadata is inside the content
/// hash, so the stated path is folded into a version of its own even though
/// there was no overlay to fold.
#[test]
fn save_as_states_the_workspace_path_and_keeps_the_hash_honest() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::demo(SfmrReconstruction::demo(16)));
    let path = dir.join("stated.sfmr");
    let versions_before = state.scene[0].history.versions().len();

    state
        .save_node_as(id, &path, Some(r"..\shared\ws"))
        .expect("a writable path");

    let written = sfmtool_sfmr_format::read_sfmr(&path).expect("a readable file");
    assert_eq!(written.metadata.workspace.relative_path, "../shared/ws");
    let node = &state.scene[0];
    assert_eq!(node.history.versions().len(), versions_before + 1);
    assert_eq!(
        node.edited()
            .base_content_hash()
            .expect("hashable")
            .content_xxh128,
        written.content_hash.content_xxh128
    );
    assert!(!node.is_dirty());
}

/// A state holding one node read from `root/ws/a/recon.sfmr`, over a workspace
/// at `root/ws` that holds its marker: the value records `..`, the path from
/// that file to its workspace, and the workspace's absolute path.
fn state_in_workspace(root: &std::path::Path) -> (AppState, ReconId, PathBuf) {
    let workspace = root.join("ws");
    std::fs::create_dir_all(workspace.join("a")).expect("a writable temp dir");
    std::fs::write(workspace.join(".sfm-workspace.json"), "{}").expect("a writable temp dir");
    let workspace = std::fs::canonicalize(&workspace).expect("an existing workspace");
    let mut recon = SfmrReconstruction::demo(16);
    recon.workspace_dir = workspace.clone();
    recon.metadata.workspace.relative_path = "..".into();
    recon.metadata.workspace.absolute_path = workspace.to_string_lossy().into_owned();
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::from_path(
        &workspace.join("a").join("recon.sfmr"),
        recon,
    ));
    (state, id, workspace)
}

/// A Save As to another directory records the workspace path measured from
/// where the file lands, not the one the value was read with, and folds it into
/// a version so the session's hash is the file's. The proof that the path is
/// right is a reader's: once the whole tree is moved, the absolute path names
/// nothing, and the file finds its workspace through the relative path alone.
#[test]
fn save_as_elsewhere_records_the_workspace_path_from_the_new_file() {
    // The tree is moved inside a temporary directory of the test's own, so the
    // move needs no name outside it and the directory removes both on drop.
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().join("tree");
    std::fs::create_dir(&root).expect("a writable temp dir");
    let (mut state, id, _) = state_in_workspace(&root);
    let versions_before = state.scene[0].history.versions().len();
    let path = root.join("elsewhere").join("deep").join("moved.sfmr");
    std::fs::create_dir_all(path.parent().unwrap()).expect("a writable temp dir");

    state
        .save_node_as(id, &path, None)
        .expect("a writable path");

    let written = sfmtool_sfmr_format::read_sfmr(&path).expect("a readable file");
    assert_eq!(written.metadata.workspace.relative_path, "../../ws");
    let node = &state.scene[0];
    assert_eq!(node.history.versions().len(), versions_before + 1);
    assert_eq!(
        node.edited()
            .base_content_hash()
            .expect("hashable")
            .content_xxh128,
        written.content_hash.content_xxh128
    );
    assert!(!node.is_dirty());

    let moved = tmp.path().join("moved");
    std::fs::rename(&root, &moved).expect("a movable temp dir");
    let read = sfmtool_sfmr_format::read_sfmr(&moved.join("elsewhere/deep/moved.sfmr"))
        .expect("a readable file");
    assert_eq!(
        read.workspace_dir
            .map(|dir| std::fs::canonicalize(dir).unwrap()),
        Some(std::fs::canonicalize(moved.join("ws")).unwrap())
    );
}

/// A Save As into the directory the value's workspace path was measured from
/// measures the same path, so the value is written as it stands and mints no
/// version.
#[test]
fn save_as_beside_the_file_keeps_the_value_as_it_stands() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().to_path_buf();
    let (mut state, id, workspace) = state_in_workspace(&root);
    let versions_before = state.scene[0].history.versions().len();
    let path = workspace.join("a").join("renamed.sfmr");

    state
        .save_node_as(id, &path, None)
        .expect("a writable path");

    let written = sfmtool_sfmr_format::read_sfmr(&path).expect("a readable file");
    assert_eq!(written.metadata.workspace.relative_path, "..");
    assert_eq!(state.scene[0].history.versions().len(), versions_before);
}

/// A workspace path the caller states is recorded in place of the one the
/// Save As would measure.
#[test]
fn a_stated_workspace_path_wins_over_the_measured_one() {
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path().to_path_buf();
    let (mut state, id, _) = state_in_workspace(&root);
    let path = root.join("elsewhere").join("stated.sfmr");
    std::fs::create_dir_all(path.parent().unwrap()).expect("a writable temp dir");

    state
        .save_node_as(id, &path, Some("."))
        .expect("a writable path");

    let written = sfmtool_sfmr_format::read_sfmr(&path).expect("a readable file");
    assert_eq!(written.metadata.workspace.relative_path, ".");
}

#[test]
fn a_save_writes_one_log_entry_naming_the_path_and_the_version() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (mut state, id, path) = state_from_file(&dir);

    state.save_node(id).expect("a writable path");

    let saved: Vec<String> = texts(&state)
        .into_iter()
        .filter(|text| text.starts_with("Saved "))
        .collect();
    assert_eq!(saved.len(), 1, "{saved:?}");
    assert!(saved[0].contains(&path.display().to_string()), "{saved:?}");
    assert!(
        saved[0].contains(&state.scene[0].history.current_version().serial.to_string()),
        "{saved:?}"
    );
}

/// What a save is made of when there is an overlay: the fold, the version it
/// pushes inside that, and the write.
#[test]
fn a_save_names_the_fold_and_the_write() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (mut state, id, _) = state_from_file(&dir);
    state
        .delete_point(PointRef::new(id, 3))
        .expect("a live point");

    state.save_node(id).expect("a writable path");

    let entry = state
        .action_log
        .entries()
        .next_back()
        .expect("the save's entry");
    assert_eq!(
        phase_rows(&entry.detail),
        [
            ("save", 0, 1),
            ("materialise", 1, 1),
            ("push version", 2, 1),
            ("write", 1, 1),
        ],
        "{:?}",
        entry.detail,
    );
    assert_eq!(
        phase_note(&entry.detail, "materialise"),
        Some("1 deleted, 0 added".to_string()),
    );
    assert_timed_from_the_work(&mut state.action_log);
}

/// A save of a value with no overlay skips the fold, and the note is what says
/// so: without it a stage that did nothing and one that was merely fast read
/// the same.
#[test]
fn a_save_with_nothing_to_fold_says_so_and_still_writes() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (mut state, id, _) = state_from_file(&dir);

    state.save_node(id).expect("a writable path");

    let entry = state
        .action_log
        .entries()
        .next_back()
        .expect("the save's entry");
    assert_eq!(
        phase_rows(&entry.detail),
        [("save", 0, 1), ("materialise", 1, 1), ("write", 1, 1)],
        "{:?}",
        entry.detail,
    );
    assert_eq!(
        phase_note(&entry.detail, "materialise"),
        Some("nothing to fold".to_string()),
    );
}

#[test]
fn a_write_that_fails_is_refused_with_a_reason_and_changes_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (mut state, id, _) = state_from_file(&dir);
    // A directory is not a path a file can be written to.
    let blocked = dir.join("a-directory.sfmr");
    std::fs::create_dir_all(&blocked).expect("a writable temp dir");

    let error = state
        .save_node_as(id, &blocked, None)
        .expect_err("a directory");

    assert!(error.contains("Cannot write"), "{error}");
    assert_eq!(
        state.scene[0].path.as_deref(),
        Some(dir.join("recon.sfmr").as_path())
    );
}

#[test]
fn the_window_title_marks_the_first_node_while_it_is_dirty() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (mut state, id, _) = state_from_file(&dir);
    assert_eq!(state.window_title(), "SfM Explorer - recon.sfmr");

    state
        .delete_point(PointRef::new(id, 3))
        .expect("a live point");
    assert_eq!(state.window_title(), "SfM Explorer - *recon.sfmr");

    state.save_node(id).expect("a writable path");
    assert_eq!(state.window_title(), "SfM Explorer - recon.sfmr");
}

#[test]
fn a_created_point_survives_the_save_and_keeps_its_id() {
    // A point of no base, so its id is minted against the hash of the edit that
    // wrote it rather than against any content. The save folds it into rows of
    // the file; the hash the id carries is held on the version that created it,
    // which is where the id keeps resolving from.
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("recon.sfmr");
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::from_path(
        &path,
        crate::state::edits::tests::embedded_demo(16),
    ));

    // The shape a point-creating edit pushes: the same base, an overlay one
    // point bigger, and the created index named on the version under the hash
    // of the record it wrote.
    let mut record = state.scene[0]
        .edited()
        .point(5)
        .expect("a live point")
        .to_record();
    // A bearing, which is what a point made from one sighting is, so the save
    // is asserted over a `w = 0` row as well as over an added one.
    record.point.w = 0.0;
    record.observations.truncate(1);
    let node = &mut state.scene[0];
    let mut next = node.history.current().clone();
    let edit_hash = next
        .point_edit_hash(std::slice::from_ref(&record))
        .expect("a hashable base");
    let created = next.add_point(record).expect("a well-formed record");
    node.history.push_creating(
        next,
        crate::document::PointMap::Removed(Vec::new()),
        "Created a point",
        Some(crate::document::CreatedPoints {
            hash: edit_hash.clone(),
            indexes: vec![created],
        }),
    );
    state.select_point(crate::scene::PointRef::new(id, created as usize));
    let minted = crate::point_ids::mint(&state.scene[0], created).expect("an id");

    state.save_node(id).expect("a writable path");

    // The overlay is folded in, so the point is a row of the file's own base.
    let node = &state.scene[0];
    let value = node.edited();
    assert!(value.added.points.is_empty(), "the save materialised");
    assert_eq!(value.point_count(), 17);
    let row = state.selected_point.expect("the selection followed").point;
    assert_eq!(
        value.point(row).expect("the created point").point().w,
        0.0,
        "the created point is still a bearing"
    );

    // The id minted before the save still names it, through the creating edit's
    // hash on the version graph and the maps from there to the cursor.
    let rest = minted.strip_prefix("pt3d_").expect("the id's one form");
    let (hash, _) = rest.split_once('_').expect("hash and index");
    assert_eq!(crate::point_ids::resolve(node, hash, 0), Ok(row));
}

/// A save writes the measurements a version holds of its own: a deleted
/// measurement is gone from the file and a committed one is in it, and the
/// version the save leaves at the cursor holds them in its base.
#[test]
fn a_save_writes_the_value_s_own_measurements() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("measured.sfmr");
    let mut state = AppState::new();
    // The fixture's images carry no readings, which a save must write; the
    // demo's are taken for each, since they are not what is tested here.
    let mut recon = crate::annotations::distance::fixture::measured_reconstruction(Some("m"));
    let demo = SfmrReconstruction::demo(1);
    recon.image_set.image_to_gray = demo.image_set.image_to_gray.clone();
    for image in &mut recon.image_set.images {
        image.readings = demo.image_set.images[0].readings;
    }
    let id = state.append_node(SceneNode::from_path(&path, recon));
    let first = crate::annotations::distance::DistanceRef::new(id, 0);
    let put = state.put_measurement_on_bench(first).expect("a stored row");
    state.delete_measurement(first).expect("a stored row");
    let committed = state
        .commit_bench_measurement(id, &put.label)
        .expect("a whole item");
    assert!(committed.changed && !committed.replaced);
    state.save_node(id).expect("a writable path");

    let written = sfmtool_sfmr_format::read_sfmr(&path).expect("a written file");
    let m = written
        .measurements
        .distance
        .as_ref()
        .expect("distance rows");
    // Rows 1..5 moved down, and row 0 came back last.
    assert_eq!(
        m.labels,
        [
            "nose to tail",
            "bare pixel",
            "to the sky",
            "paw width",
            "ear to ear"
        ]
    );
    assert_eq!(written.metadata.distance_measurement_count, Some(5));
    let node = &state.scene[0];
    assert!(!node.edited().has_edits());
    assert_eq!(
        node.recon()
            .image_set
            .measurements
            .distance_measurement_count(),
        5
    );
}

/// The Save As dialogs open beside the file the node was opened from.
#[test]
fn the_save_dialog_opens_in_the_directory_of_the_node_s_file() {
    let tmp = tempfile::tempdir().unwrap();
    let (state, id, _) = state_from_file(tmp.path());

    assert_eq!(state.save_dialog_directory(id).as_deref(), Some(tmp.path()));
}

/// After a Save As to another directory, the next Save As dialog opens there,
/// since the node now names the file it wrote.
#[test]
fn the_save_dialog_follows_the_node_after_a_save_as_elsewhere() {
    let tmp = tempfile::tempdir().unwrap();
    let (mut state, id, _) = state_from_file(tmp.path());
    let elsewhere = tmp.path().join("elsewhere");
    std::fs::create_dir(&elsewhere).unwrap();

    state
        .save_node_as(id, &elsewhere.join("moved.sfmr"), None)
        .expect("a writable path");

    assert_eq!(state.save_dialog_directory(id), Some(elsewhere));
}

/// A node opened by a bare or relative path, as the command line gives one,
/// names the absolute directory that path is in, which the native dialog can
/// open.
#[test]
fn the_save_dialog_of_a_node_from_a_relative_path_names_an_absolute_directory() {
    let cwd = std::env::current_dir().unwrap();
    let mut state = AppState::new();
    let bare = state.append_node(SceneNode::from_path(
        std::path::Path::new("recon.sfmr"),
        SfmrReconstruction::demo(16),
    ));
    let nested = state.append_node(SceneNode::from_path(
        std::path::Path::new("sub/recon.sfmr"),
        SfmrReconstruction::demo(16),
    ));

    assert_eq!(state.save_dialog_directory(bare), Some(cwd.clone()));
    assert_eq!(state.save_dialog_directory(nested), Some(cwd.join("sub")));
}

/// A node that came from no file names no directory, so the platform's dialog
/// opens where it last was.
#[test]
fn the_save_dialog_of_a_node_from_no_file_names_no_directory() {
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::demo(SfmrReconstruction::demo(16)));

    assert_eq!(state.save_dialog_directory(id), None);
}

/// The next version of a stem, with no files beside it.
fn next(stem: &str) -> String {
    super::next_version_file_name(stem, [])
}

/// A `_v` or `-v` version at the end of the stem goes up by one and keeps its
/// number of digits, growing only when it must.
#[test]
fn the_next_version_raises_a_version_ending_and_keeps_its_width() {
    assert_eq!(next("bull_v03"), "bull_v04.sfmr");
    assert_eq!(next("bull-v7"), "bull-v8.sfmr");
    assert_eq!(next("bull_V009"), "bull_V010.sfmr");
    assert_eq!(next("bull_v99"), "bull_v100.sfmr");
    // Digits elsewhere in the name are not read.
    assert_eq!(next("bull_2024_v03"), "bull_2024_v04.sfmr");
}

/// A stem with no version ending gets `_v01`, so the image range of a solve's
/// name and other trailing digits are left as they are.
#[test]
fn the_next_version_of_a_stem_with_no_version_ending_appends_v01() {
    assert_eq!(next("bull"), "bull_v01.sfmr");
    assert_eq!(
        next("20261212-00-solve-seoul_10-17"),
        "20261212-00-solve-seoul_10-17_v01.sfmr"
    );
    assert_eq!(next("bull-003"), "bull-003_v01.sfmr");
    assert_eq!(next("scan9"), "scan9_v01.sfmr");
    // A `v` not after `_` or `-` is part of the name.
    assert_eq!(next("bullv03"), "bullv03_v01.sfmr");
    assert_eq!(next("bull_v"), "bull_v_v01.sfmr");
    // Too many digits to read is no version either.
    let long = format!("bull_v{}", "9".repeat(30));
    assert_eq!(next(&long), format!("{long}_v01.sfmr"));
}

/// The number skips past every version already beside the file, whatever its
/// case or width, and ignores names that differ in more than the number.
#[test]
fn the_next_version_skips_the_versions_that_exist() {
    let existing = [
        "bull_v03.sfmr",
        "BULL_V05.SFMR",
        "bull_v9.sfmr.bak",
        "bull_v12a.sfmr",
        "bull_v.sfmr",
        "other_v40.sfmr",
        "bull_v08.matches",
    ];
    assert_eq!(
        super::next_version_file_name("bull_v03", existing),
        "bull_v06.sfmr"
    );
    assert_eq!(
        super::next_version_file_name("bull", ["bull.sfmr", "bull_v01.sfmr", "bull_v2.sfmr"]),
        "bull_v03.sfmr"
    );
    // A file newer than the existing ones keeps its own number as the floor.
    assert_eq!(
        super::next_version_file_name("bull_v07", ["bull_v03.sfmr"]),
        "bull_v08.sfmr"
    );
}

/// Save As suggests the next version of the node's file, skipping the files
/// in its directory, and never the file it would write over.
#[test]
fn save_as_suggests_the_next_version_of_the_node_s_file() {
    let tmp = tempfile::tempdir().unwrap();
    let (mut state, id, path) = state_from_file(tmp.path());
    std::fs::write(&path, b"").unwrap();
    assert_eq!(state.save_as_suggestion(id), "recon_v01.sfmr");

    std::fs::write(tmp.path().join("recon_v01.sfmr"), b"").unwrap();
    assert_eq!(state.save_as_suggestion(id), "recon_v02.sfmr");

    state
        .save_node_as(id, &tmp.path().join("recon_v02.sfmr"), None)
        .expect("a writable path");
    assert_eq!(state.save_as_suggestion(id), "recon_v03.sfmr");
}

/// A file opened twice is labelled `recon (2)` the second time, and neither
/// dialog's suggestion carries that suffix.
#[test]
fn the_save_suggestions_of_a_file_opened_twice_carry_no_label_suffix() {
    let tmp = tempfile::tempdir().unwrap();
    let (mut state, _, path) = state_from_file(tmp.path());
    let second = state.append_node(SceneNode::from_path(&path, SfmrReconstruction::demo(16)));
    assert_eq!(state.node(second).unwrap().label, "recon (2)");

    assert_eq!(state.save_as_suggestion(second), "recon_v01.sfmr");
    assert_eq!(state.save_minimal_suggestion(second), "recon-minimal.sfmr");
}

/// A node with no file has nothing to version and suggests a plain name.
#[test]
fn the_save_suggestions_of_a_node_from_no_file_are_plain_names() {
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::demo(SfmrReconstruction::demo(16)));

    assert_eq!(state.save_as_suggestion(id), "reconstruction.sfmr");
    assert_eq!(
        state.save_minimal_suggestion(id),
        "reconstruction-minimal.sfmr"
    );
}
