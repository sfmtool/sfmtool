// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! *Resect Image* started from the viewer: its refusals, the queue a run is given,
//! what a run builds, and its Action Log row. Also the fixture the other resection
//! tests give a node its cluster patches with, and the workspace that has nothing
//! but photographs ([`unbuilt`]). What the op does is tested with it
//! (`crates/sfmtool-ops/tests/resect_ops.rs`).

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};

use sfmtool_core::bench::{ClusterPatchesKey, SiftIndexKey, CLUSTER_PATCHES_KEY_OPTION};
use sfmtool_core::progress::Progress;
use sfmtool_core::workspace::cache::{WorkspaceCache, WorkspaceCacheOptions};
use sfmtool_core::SfmrReconstruction;
use sfmtool_matches_format::{
    ClusterMemberStatus, ClusterPatchData, ClustersData, MatchesContentHash, MatchesData,
    MatchesMetadata, WorkspaceContents, WorkspaceMetadata,
};

use crate::background::{Finished, Operation, Queue, TaskState};
use crate::scene::{ImageRef, ReconId, SceneNode};
use crate::state::AppState;
use crate::test_support::phase_rows;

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
    /// The workspaces [`give_workspace`] made for this thread's test.
    static WORKSPACES: RefCell<Vec<tempfile::TempDir>> = const { RefCell::new(Vec::new()) };
}

/// Give node `id`'s workspace the cluster patches of its images as they stand,
/// at the path their key names, with clusters that say what its tracks say, and
/// look for them. The node is given what [`give_workspace`] gives, since the key
/// is of the `.sift` files.
pub(crate) fn give_cluster_patches(state: &mut AppState, id: ReconId) -> PathBuf {
    give_workspace(state, id, 1);
    let recon = state.node(id).expect("loaded").recon();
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

/// Give node `id` a workspace on disk where it has none, which is deleted when the
/// test's thread ends and which needs a node that has not been edited, and a
/// `.sift` file for each image where no image has one: `features` of them in the
/// photograph's corner, the same in every image.
pub(crate) fn give_workspace(state: &mut AppState, id: ReconId, features: u8) {
    let index = state.scene.iter().position(|node| node.id == id);
    let node = &mut state.scene[index.expect("loaded")];
    if !node.recon().workspace_dir.is_dir() {
        let dir = tempfile::tempdir().expect("a temporary directory");
        node.recon_mut().workspace_dir = dir.path().to_path_buf();
        WORKSPACES.with_borrow_mut(|made| made.push(dir));
    }
    let recon = node.recon();
    let sift: Vec<PathBuf> = (0..recon.image_set.images.len())
        .map(|image| recon.sift_path_for_image(image).unwrap())
        .collect();
    if !sift.iter().any(|path| path.is_file()) {
        for (image, path) in recon.image_set.images.iter().zip(&sift) {
            std::fs::create_dir_all(path.parent().expect("a directory")).unwrap();
            let descriptors: Vec<_> = (0..features).map(|k| vec![7 + 11 * k; 128]).collect();
            let corner = vec![[1.0, 1.0]; descriptors.len()];
            crate::sift_index::tests::write_sift(path, &image.name, &descriptors, &corner);
        }
    }
}

/// Delete the cluster patches of node `id` at `path`, and look for them.
pub(crate) fn take_cluster_patches(state: &mut AppState, id: ReconId, path: &Path) {
    std::fs::remove_file(path).expect("the file is there");
    state.look_for_index_files(id);
    assert_eq!(state.cluster_patches(id), None);
}

/// Resect image `image` of node `id` through [`AppState::start_resect_image`], and
/// wait for the run to land: the refusal to begin or the failure, or nothing.
pub(crate) fn resect(state: &mut AppState, id: ReconId, image: usize) -> Result<(), String> {
    let task = state.start_resect_image(ImageRef::new(id, image))?;
    state.finish_background_task(task);
    let finished = state.finished_task(task).expect("it is over");
    finished.outcome.clone().map(|_| ())
}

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

/// The step refuses to begin in the words that grey the entry, which are the op's
/// own, and logs that as one failed row. An unposed image needs three others as any
/// does, and is not one of them.
#[test]
fn too_few_posed_images_refuse_the_step_in_the_entry_s_words() {
    let (mut state, id) = resectable();
    for image in &mut state.scene[0].recon_mut().image_set.images[3..] {
        image.translation_xyz.x = f64::NAN;
    }
    // Images 0, 1 and 2 are posed: each has two others.
    let refusal = state.resect_image_refusal(ImageRef::new(id, 0));
    assert_eq!(
        refusal.as_deref(),
        Some(crate::image_menu::TOO_FEW_POSED_HINT)
    );
    let rows = state.action_log.entries().len();
    let why = resect(&mut state, id, 0).expect_err("two others are posed");
    assert_eq!(
        why,
        format!("Resect image of run_a refused: {}", refusal.unwrap())
    );
    assert_eq!(state.scene[0].history.versions().len(), 1);
    assert_eq!(state.action_log.entries().len(), rows + 1);
    let last = state.action_log.entries().last().expect("a row");
    assert!(last.failed);
    assert_eq!(last.text, why);

    // An unposed image has all three.
    assert_eq!(state.resect_image_refusal(ImageRef::new(id, 3)), None);
}

#[test]
fn with_the_file_at_the_key_s_path_the_log_line_splits_the_correspondences_by_source() {
    let (mut state, id) = resectable();
    give_cluster_patches(&mut state, id);
    assert_eq!(state.resect_image_refusal(ImageRef::new(id, 1)), None);

    resect(&mut state, id, 1).expect("the ring corroborates image 1");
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

/// seoul_bull's checked-in solve file, cut to its first images, in a workspace of
/// its own that holds their photographs and nothing else, and another node to hold
/// a queue with.
pub(crate) struct Unbuilt {
    _dir: tempfile::TempDir,
    pub(crate) state: AppState,
    pub(crate) id: ReconId,
    other: ReconId,
}

/// Enough images for a resection and for the clusters to corroborate it.
const IMAGES: usize = 6;

pub(crate) fn unbuilt() -> Unbuilt {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../test-data/images/seoul_bull_sculpture/\
         seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr",
    );
    let recon = SfmrReconstruction::load(&path, &Progress::none()).expect("it loads");
    let kept: Vec<u32> = (0..IMAGES as u32).collect();
    let mut recon = recon
        .subset_by_image_indices(&kept, true)
        .expect("a subset");
    let dir = tempfile::tempdir().expect("a temporary directory");
    let source = path.parent().expect("a directory");
    for image in &recon.image_set.images {
        let to = dir.path().join(&image.name);
        std::fs::create_dir_all(to.parent().expect("a directory")).unwrap();
        std::fs::copy(source.join(&image.name), to).unwrap();
    }
    recon.workspace_dir = dir.path().to_path_buf();
    let mut state = AppState::new();
    let load = Path::new("/runs/run_a.sfmr");
    state.append_node(SceneNode::from_path(load, recon));
    state.append_node(SceneNode::demo(SfmrReconstruction::demo(16)));
    let (id, other) = (state.scene[0].id, state.scene[1].id);
    Unbuilt {
        _dir: dir,
        state,
        id,
        other,
    }
}

impl Unbuilt {
    /// Delete the cluster patches, as another program might: with no look.
    fn delete_cluster_patches(&self) {
        let patches = self.state.cluster_patches(self.id).expect("they are there");
        std::fs::remove_file(&patches.path).unwrap();
    }

    fn versions(&self) -> usize {
        self.state.node(self.id).unwrap().history.versions().len()
    }

    /// Start the resection of image 2, and return the task and its queue.
    fn start(&mut self) -> (u64, Queue) {
        let image = ImageRef::new(self.id, 2);
        let task = self.state.start_resect_image(image).expect("it starts");
        (task, self.queue_of(task))
    }

    /// The queue of `task`, which is running or waiting.
    pub(crate) fn queue_of(&self, task: u64) -> Queue {
        match self.state.task(task) {
            Some(TaskState::Running(task)) => task.queue,
            Some(TaskState::Waiting(task)) => task.queue,
            _ => panic!("it is running or waiting"),
        }
    }

    /// Hold the queue of `operation` with a task on the other node, until the
    /// sender is dropped.
    pub(crate) fn hold(&mut self, operation: Operation) -> mpsc::Sender<()> {
        let (open, held) = mpsc::channel::<()>();
        let job = move |_: &Progress<'_>| {
            let _ = held.recv();
            Finished::Cancelled
        };
        let started = self
            .state
            .start_background_task(operation, self.other, Box::new(job));
        started.expect("the queue is idle");
        open
    }

    /// Wait for `task`, and return its queue and the phases at its top.
    pub(crate) fn finish(&mut self, task: u64) -> (Queue, Vec<String>) {
        self.state.finish_background_task(task);
        let finished = self.state.finished_task(task).expect("it is over");
        let phases = phase_rows(&finished.detail).into_iter();
        let top = phases.filter(|(_, depth, _)| *depth == 0);
        (
            finished.queue,
            top.map(|(name, ..)| name.to_owned()).collect(),
        )
    }
}

/// A run in a workspace that has only the photographs builds all three kinds of
/// file from the slow queue, and the node's rows have them. The queue is chosen as
/// the run is started and kept: with the files there it is the fast queue, where a
/// run whose file has gone by the time it starts builds that, and a run that a
/// missing file put in the slow queue builds nothing when the file has come back.
/// A cancelled run pushes no version.
#[test]
fn a_run_that_builds_is_given_the_slow_queue_and_any_other_the_fast_one() {
    let mut unbuilt = unbuilt();
    let find = "find the cluster patches";
    let build = "build cluster patches";
    let resection = ["resect", "row map", "push version"];

    let (task, queue) = unbuilt.start();
    assert_eq!(queue, Queue::Slow);
    let (queue, phases) = unbuilt.finish(task);
    assert_eq!(queue, Queue::Slow);
    let builds = [find, "build SIFT features", "build SIFT index", build];
    assert_eq!(phases, [&builds[..], &resection].concat());
    assert_eq!(unbuilt.versions(), 2);
    let (state, id) = (&unbuilt.state, unbuilt.id);
    assert!(state.sift_index(id).is_some() && state.cluster_patches(id).is_some());

    let (task, queue) = unbuilt.start();
    assert_eq!(queue, Queue::Fast);
    let (_, phases) = unbuilt.finish(task);
    assert_eq!(phases, [&[find][..], &resection].concat());
    assert_eq!(unbuilt.versions(), 3);

    // Behind a task of the fast queue when the file goes. The rows see it go, and
    // see what the run builds as it ends.
    let open = unbuilt.hold(Operation::BENCH_FIT);
    let (task, queue) = unbuilt.start();
    assert_eq!(queue, Queue::Fast);
    unbuilt.delete_cluster_patches();
    unbuilt.state.look_for_index_files(id);
    assert_eq!(unbuilt.state.cluster_patches(id), None);
    drop(open);
    let (queue, phases) = unbuilt.finish(task);
    assert_eq!(queue, Queue::Fast);
    assert!(unbuilt.state.cluster_patches(id).is_some());
    assert_eq!(phases, [&[find, build][..], &resection].concat());
    assert_eq!(unbuilt.versions(), 4);

    // Behind a task of the slow queue when the file comes back.
    let path = unbuilt.state.cluster_patches(id).unwrap().path.clone();
    let kept = std::fs::read(&path).unwrap();
    unbuilt.delete_cluster_patches();
    let open = unbuilt.hold(Operation::BUNDLE_ADJUST);
    let (task, queue) = unbuilt.start();
    assert_eq!(queue, Queue::Slow);
    std::fs::write(&path, kept).unwrap();
    drop(open);
    let (queue, phases) = unbuilt.finish(task);
    assert_eq!(queue, Queue::Slow);
    assert_eq!(phases, [&[find][..], &resection].concat());
    assert_eq!(unbuilt.versions(), 5);

    unbuilt.delete_cluster_patches();
    let (task, _) = unbuilt.start();
    unbuilt.state.cancel_background_task(task);
    unbuilt.finish(task);
    assert!(unbuilt.state.finished_task(task).unwrap().cancelled);
    assert_eq!(unbuilt.versions(), 5);
    let text = &unbuilt.state.action_log.entries().last().unwrap().text;
    assert_eq!(text, "Resect image of run_a cancelled");
}

/// Where the viewer may not build, a run without cluster patches fails with that
/// reason and pushes no version.
#[test]
fn a_run_that_may_not_build_fails_saying_so() {
    let (mut state, id) = resectable();
    let path = give_cluster_patches(&mut state, id);
    take_cluster_patches(&mut state, id, &path);
    let directory = state.scene[0].recon().workspace_dir.clone();
    let options = WorkspaceCacheOptions {
        build_missing: false,
        ..Default::default()
    };
    let photographs = Arc::clone(&state.photographs);
    let caches = state.workspace_caches.get_mut();
    caches.clear();
    caches.push(WorkspaceCache::new(&directory, photographs, options));

    let why = resect(&mut state, id, 1).expect_err("there are none");
    assert_eq!(
        why,
        "Resect image of run_a refused: The workspace has no cluster patches of these images: \
         they are not built, and this run may not build them."
    );
    assert_eq!(state.scene[0].history.versions().len(), 1);
    assert_eq!(state.last_finished_task().unwrap().queue, Queue::Fast);
}

/// On a node of another feature tool with no `.sift` file, a run fails, naming the
/// tool and what a person can do, pushes no version and builds nothing.
#[test]
fn a_node_of_another_tool_without_features_fails_the_run() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let (mut state, id) = resectable();
    state.scene[0].recon_mut().workspace_dir = dir.path().to_path_buf();
    let why = resect(&mut state, id, 1).expect_err("there are no features");
    assert_eq!(
        why,
        "Resect image of run_a refused: no image has a .sift file of the feature tool 'none', \
         which the reconstruction records, and only sfmtool's features are extracted here. \
         Use Switch SIFT Extraction to sfmtool in SfM Explorer"
    );
    assert_eq!(state.scene[0].history.versions().len(), 1);
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}
