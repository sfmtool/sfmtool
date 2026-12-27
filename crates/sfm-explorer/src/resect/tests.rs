// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `Resect Image`'s need of the workspace's cluster patches: the sentence that
//! says there are none, or why they do not read, and the step that refuses with
//! it. Also the fixture the other resection tests give a node its file with.

use std::cell::RefCell;
use std::path::{Path, PathBuf};

use sfmtool_core::bench::{ClusterPatchesKey, SiftIndexKey, CLUSTER_PATCHES_KEY_OPTION};
use sfmtool_core::progress::Progress;
use sfmtool_core::SfmrReconstruction;
use sfmtool_matches_format::{
    ClusterMemberStatus, ClusterPatchData, ClustersData, MatchesContentHash, MatchesData,
    MatchesMetadata, WorkspaceContents, WorkspaceMetadata,
};

use crate::scene::{ImageRef, ReconId};
use crate::state::AppState;

/// A cluster-patches file over `recon` with one cluster per point, its kept
/// members at the point's observations: clusters that say what the tracks say.
///
/// A value with no inline keypoints gets a file with no cluster. It records
/// `key_of`, what its key is of.
fn write_cluster_patches_like_tracks(
    recon: &SfmrReconstruction,
    path: &Path,
    key_of: serde_json::Value,
) {
    let keypoints = recon.keypoints_xy();
    let n = recon.image_set.images.len();
    let mut starts = vec![0u32];
    let mut member_images = Vec::new();
    let mut member_features = Vec::new();
    let mut positions = Vec::new();
    let mut status = Vec::new();
    let mut per_image = vec![0u32; n];
    for p in 0..recon.point_set.points.len() {
        let Some(keypoints) = &keypoints else {
            break;
        };
        // A fixture cut down to fewer images keeps its tracks, and a cluster has
        // two members or more.
        let rows: Vec<usize> = (recon.point_set.observation_offsets[p]
            ..recon.point_set.observation_offsets[p + 1])
            .filter(|&row| (recon.point_set.tracks[row].image_index as usize) < n)
            .collect();
        if rows.len() < 2 {
            continue;
        }
        for (k, row) in rows.into_iter().enumerate() {
            let image = recon.point_set.tracks[row].image_index as usize;
            member_images.push(image as u32);
            member_features.push(per_image[image]);
            per_image[image] += 1;
            positions.extend([keypoints[[row, 0]], keypoints[[row, 1]]]);
            status.push(if k == 0 {
                ClusterMemberStatus::Reference
            } else {
                ClusterMemberStatus::Kept
            } as u8);
        }
        starts.push(member_images.len() as u32);
    }
    let m = member_images.len();
    let clusters = starts.len() - 1;
    let mut shapes = ndarray::Array3::<f32>::zeros((m, 2, 2));
    for k in 0..m {
        shapes[[k, 0, 0]] = 1.0;
        shapes[[k, 1, 1]] = 1.0;
    }
    let data = MatchesData {
        metadata: MatchesMetadata {
            version: sfmtool_matches_format::MATCHES_FORMAT_VERSION,
            matching_method: "cluster".into(),
            matching_tool: "test".into(),
            matching_tool_version: "0".into(),
            matching_options: [(CLUSTER_PATCHES_KEY_OPTION.to_string(), key_of)].into(),
            workspace: WorkspaceMetadata {
                absolute_path: String::new(),
                relative_path: ".".into(),
                contents: WorkspaceContents {
                    feature_tool: "none".into(),
                    feature_type: "sift".into(),
                    feature_options: serde_json::json!({}),
                    feature_prefix_dir: String::new(),
                },
            },
            timestamp: String::new(),
            image_count: n as u32,
            image_pair_count: None,
            match_count: None,
            cluster_count: Some(clusters as u32),
            cluster_member_count: Some(m as u32),
            has_two_view_geometries: false,
            has_clusters: true,
            has_cluster_patches: true,
        },
        content_hash: MatchesContentHash {
            metadata_xxh128: String::new(),
            images_xxh128: String::new(),
            image_pairs_xxh128: None,
            clusters_xxh128: None,
            cluster_patches_xxh128: None,
            two_view_geometries_xxh128: None,
            content_xxh128: String::new(),
        },
        image_names: recon
            .image_set
            .images
            .iter()
            .map(|image| image.name.clone())
            .collect(),
        feature_tool_hashes: vec![[0u8; 16]; n],
        sift_content_hashes: vec![[0u8; 16]; n],
        feature_counts: per_image.iter().copied().collect(),
        image_dims: ndarray::Array2::from_shape_vec(
            (n, 2),
            recon
                .image_set
                .images
                .iter()
                .flat_map(|image| {
                    let camera = &recon.image_set.cameras[image.camera_index as usize];
                    [camera.width, camera.height]
                })
                .collect(),
        )
        .expect("two per image"),
        image_pairs: None,
        clusters: Some(ClustersData {
            cluster_starts: starts.iter().copied().collect(),
            member_images: member_images.into_iter().collect(),
            member_features: member_features.into_iter().collect(),
            member_positions: Some(
                ndarray::Array2::from_shape_vec((m, 2), positions).expect("two per member"),
            ),
            member_affine_shapes: Some(shapes),
            matcher_options: serde_json::json!({}),
        }),
        cluster_patches: Some(ClusterPatchData {
            reference_members: starts[..clusters].iter().copied().collect(),
            member_status: status.into_iter().collect(),
            member_zncc: ndarray::Array1::from_elem(m, 1.0),
            member_shift_px: ndarray::Array1::zeros(m),
            member_consistency_residual: ndarray::Array1::zeros(m),
            member_cells: None,
            refine_options: serde_json::json!({}),
        }),
        two_view_geometries: None,
    };
    sfmtool_matches_format::write_matches(path, &data, 3).expect("the fixture writes");
}

thread_local! {
    /// The workspaces [`give_cluster_patches`] made for this thread's test.
    static WORKSPACES: RefCell<Vec<tempfile::TempDir>> = const { RefCell::new(Vec::new()) };
}

/// Give node `id`'s workspace the cluster patches of its images as they stand,
/// at the path their key names, with clusters that say what its tracks say, and
/// look for them.
///
/// A node whose workspace is not on disk is given one, which is deleted when the
/// test's thread ends, and which needs a node that has not been edited. A node none
/// of whose images has a `.sift` file is given one for each, since the key is of
/// those.
pub(crate) fn give_cluster_patches(state: &mut AppState, id: ReconId) -> PathBuf {
    let index = state.scene.iter().position(|node| node.id == id);
    let node = &mut state.scene[index.expect("loaded")];
    if !node.recon().workspace_dir.is_dir() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        node.recon_mut().workspace_dir = dir.path().to_path_buf();
        WORKSPACES.with_borrow_mut(|made| made.push(dir));
    }
    let recon = node.recon();
    let sift: Vec<PathBuf> = (0..recon.image_set.images.len())
        .map(|image| recon.sift_path_for_image(image))
        .collect();
    if !sift.iter().any(|path| path.is_file()) {
        for (image, path) in recon.image_set.images.iter().zip(&sift) {
            std::fs::create_dir_all(path.parent().expect("a directory")).unwrap();
            let descriptor = vec![7u8; 128];
            crate::sift_index::tests::write_sift(path, &image.name, &[descriptor], &[[1.0, 1.0]]);
        }
    }
    let none = Progress::none();
    let index = SiftIndexKey::of(recon, &none).expect("every .sift file reads");
    let index = index.expect("an image has a .sift file");
    let path = ClusterPatchesKey::of(index, None).file_path(&recon.workspace_dir);
    std::fs::create_dir_all(path.parent().expect("a directory")).unwrap();
    write_cluster_patches_like_tracks(recon, &path, ClusterPatchesKey::record(index, None));
    state.look_for_index_files(id);
    let found = state
        .cluster_patches(id)
        .expect("the file at the key's path");
    assert_eq!(found.path, path);
    path
}

/// Delete the cluster patches of node `id` at `path`, and look for them.
pub(crate) fn take_cluster_patches(state: &mut AppState, id: ReconId, path: &Path) {
    std::fs::remove_file(path).expect("the file is there");
    state.look_for_index_files(id);
    assert_eq!(state.cluster_patches(id), None);
}

/// How the refusal of a node with no cluster patches starts.
const NONE: &str = "Resect Image reads the cluster patches, and the workspace has none of the \
                    images of run_a. ";

/// A resectable node, image 1 moved off its pose, whose workspace has no cluster
/// patches.
fn resectable() -> (AppState, ReconId) {
    let mut state = AppState::new();
    state.append_node(crate::scene_graph::tests::resectable_node(
        "/runs/run_a.sfmr",
    ));
    let id = state.scene[0].id;
    state.scene[0].recon_mut().image_set.images[1].translation_xyz +=
        nalgebra::Vector3::new(0.30, -0.20, 0.15);
    (state, id)
}

#[test]
fn with_no_file_the_step_refuses_saying_so_and_naming_the_build() {
    let (mut state, id) = resectable();
    let refusal = state
        .resect_image_refusal(ImageRef::new(id, 1))
        .expect("there is no file");
    assert!(refusal.starts_with(NONE), "{refusal}");
    // What the remedy says on each kind of node is
    // `index_files::tests::the_remedy_names_the_first_missing_step`'s.
    assert!(
        refusal.ends_with(&state.index_files_remedy(id, "them")),
        "{refusal}"
    );

    let why = state.resect_image(id, 1).expect_err("the file is missing");
    assert!(why.ends_with(&refusal), "{why}");
    assert!(
        why.starts_with("Resect image_001.jpg in run_a refused: "),
        "{why}"
    );
    assert_eq!(state.scene[0].history.versions().len(), 1);
    let last = state.action_log.entries().last().expect("a row");
    assert!(last.failed);
    assert_eq!(last.text, why);
}

/// The step looks for itself: a file deleted since the last look, and features
/// extracted again since the build, leave it with none to read, and a file that
/// is damaged is refused naming it. None pushes a version.
#[test]
fn the_step_goes_by_the_files_as_they_are_when_it_runs() {
    let (mut state, id) = resectable();
    let path = give_cluster_patches(&mut state, id);
    let refused = |state: &mut AppState, want: &str| {
        let live = state.resect_image_refusal(ImageRef::new(id, 1));
        assert_eq!(live, None, "the menu goes by the last look");
        let why = state.resect_image(id, 1).expect_err("nothing to read");
        assert!(why.contains(want), "{why}");
        assert_eq!(state.scene[0].history.versions().len(), 1);
    };

    std::fs::remove_file(&path).unwrap();
    refused(&mut state, NONE);

    give_cluster_patches(&mut state, id);
    let recon = state.scene[0].recon();
    let (sift, name) = (
        recon.sift_path_for_image(3),
        &recon.image_set.images[3].name,
    );
    crate::sift_index::tests::write_sift(&sift, name, &[vec![9u8; 128]], &[[5.0, 5.0]]);
    refused(&mut state, NONE);

    let path = give_cluster_patches(&mut state, id);
    std::fs::write(&path, b"no archive").unwrap();
    let file = path.display().to_string();
    refused(&mut state, &file);
    let why = state.resect_cluster_patches_refusal(id).expect("damaged");
    assert!(
        why.starts_with("Cannot look for the cluster patches of run_a: "),
        "{why}"
    );
}

#[test]
fn the_image_s_own_reasons_come_before_the_file_s() {
    // With no file, an image short of three other posed images is told
    // that first; an unposed image counts none of its own.
    let (mut state, id) = resectable();
    let images = state.scene[0].image_count();
    for image in 3..images {
        state.scene[0].recon_mut().image_set.images[image].translation_xyz =
            nalgebra::Vector3::new(f64::NAN, 0.0, 0.0);
    }
    // Images 0, 1 and 2 are posed: each has two others.
    assert_eq!(
        state.resect_image_refusal(ImageRef::new(id, 0)).as_deref(),
        Some(crate::image_menu::TOO_FEW_POSED_HINT)
    );
    // An unposed image has all three.
    let refusal = state
        .resect_image_refusal(ImageRef::new(id, 3))
        .expect("there is no file");
    assert!(refusal.starts_with(NONE), "{refusal}");
}

#[test]
fn with_the_file_at_the_key_s_path_the_log_line_splits_the_correspondences_by_source() {
    let (mut state, id) = resectable();
    give_cluster_patches(&mut state, id);
    assert_eq!(state.resect_image_refusal(ImageRef::new(id, 1)), None);

    state
        .resect_image(id, 1)
        .expect("the ring corroborates image 1");
    let last = state.action_log.entries().last().expect("a row");
    assert!(!last.failed, "{}", last.text);
    assert!(
        last.text
            .starts_with("Resected image_001.jpg (run_a): 240 pts (120 finite tracks, 0 tracks at infinity, 120 clusters), "),
        "{}",
        last.text
    );
    assert!(
        last.text.contains(
            "; clusters 120 considered, 0 skipped, 0 untracked, 0 failed to triangulate, 0 inconsistent"
        ),
        "{}",
        last.text
    );
    // The file is still the node's after the version: a resection moves no image.
    assert_eq!(state.resect_image_refusal(ImageRef::new(id, 1)), None);
}

/// A report of an accepted resection of a posed image that moved it by
/// `translation` in the reconstruction's own units, with `translation_scene`
/// as given.
fn moved_report(translation_scene: Option<f64>) -> super::ResectImageReport {
    super::ResectImageReport {
        image_index: 1,
        image_name: "image_001.jpg".into(),
        source: "test",
        rotation_only: translation_scene.is_none(),
        correspondences: 10,
        track_correspondences: 6,
        bearing_correspondences: 2,
        cluster_correspondences: 4,
        inliers: 9,
        track_inliers: 5,
        bearing_inliers: 2,
        cluster_inliers: 4,
        clusters_considered: 7,
        clusters_skipped: 1,
        clusters_untracked: 1,
        clusters_failed: 0,
        clusters_inconsistent: 1,
        inlier_fraction: 0.9,
        accepted: true,
        registered: false,
        refusal: None,
        rotation_deg: 1.5,
        translation: 0.25,
        translation_scene,
        scene_scale: translation_scene.map(|s| 0.25 / s),
        held_out_points: 6,
        retriangulated: 3,
        removed_points: 0,
    }
}

#[test]
fn the_summary_gives_the_move_in_scene_scale_units_or_in_the_reconstruction_s_own() {
    let rest = "re-triangulated; clusters 7 considered, 1 skipped, 1 untracked, 0 failed to \
                triangulate, 1 inconsistent";
    assert_eq!(
        super::outcome_summary(&moved_report(Some(0.125))),
        format!(
            "10 pts (4 finite tracks, 2 tracks at infinity, 4 clusters), inliers 9/10 (0.90; 3 \
             finite tracks, 2 tracks at infinity, 4 clusters), rotation 1.50°, translation \
             0.125 (scene-scale), 3 {rest}"
        )
    );
    // With no camera-to-structure distance to divide by, the translation is in
    // the reconstruction's own units and says no scale.
    let own = super::outcome_summary(&moved_report(None));
    assert!(
        own.contains("), rotation 1.50°, translation 0.250, 3 re-triangulated;"),
        "{own}"
    );
}
