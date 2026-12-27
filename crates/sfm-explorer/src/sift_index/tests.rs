// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The SIFT index of a node: where it goes, how the node finds it and when it
//! looks again, and what a build makes. Core's own tests
//! (`bench::sift_index`) assert the key and the build itself.
//!
//! The fixture is a node saved as `demo.sfmr` in a temporary directory that is
//! also its workspace, with a real `.sift` file per image and one patch planted
//! in three of them under warps the tests state. That is what lets the search
//! test beside it ([`crate::bench::tests`]) assert where a candidate landed
//! rather than only that one appeared.

use std::sync::atomic::AtomicBool;

use ndarray::{Array2, Array3};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use sfmtool_core::bench::{find_sift_index, SiftIndexAbsent, SiftIndexKey};
use sfmtool_core::features::kdforest::{
    FeatureOrigin, KdForestParams, KdForestU8, KdfSiftSources, KdfWriteOptions,
};
use sfmtool_core::progress::{Event, Progress};
use sfmtool_core::SfmrReconstruction;

use super::*;
use crate::action_log::{Actor, Kind};
use crate::background::Finished;
use crate::scene::{ImageRef, PointRef};
use crate::state::edits::tests::projected_embedded_demo;

/// Descriptor width, which is SIFT's.
const DIM: usize = 128;
/// The feature directory the fixture's workspace uses.
const PREFIX: &str = "features/sift-test";
/// Features of the planted patch, and so the inlier count a found image
/// reaches.
pub(crate) const PLANTED: usize = 24;
/// Features an unrelated image holds: too few to reach the inlier bar however
/// their positions fall.
const UNRELATED: usize = 6;
/// The point the bench tests put on the bench. It is observed in images 0, 1
/// and 2, so image 1 is an image a search finds and the track already holds,
/// and image 3 is one it finds and the track does not.
pub(crate) const POINT: u32 = 2;
/// The image a search runs from: the one observation 0 of [`POINT`] is in.
pub(crate) const QUERY_IMAGE: u32 = 0;
/// The image the track already holds that the patch is also planted in.
pub(crate) const HELD_IMAGE: u32 = 1;
/// The image the patch is planted in that the track does not hold.
pub(crate) const FOUND_IMAGE: u32 = 3;
/// The image left without a `.sift` file, so an index has no row for it.
pub(crate) const UNINDEXED_IMAGE: u32 = 7;

/// The warp planted between the query image and [`HELD_IMAGE`].
pub(crate) fn warp_to_held(p: [f64; 2]) -> [f64; 2] {
    [
        0.9 * p[0] - 0.1 * p[1] + 60.0,
        0.1 * p[0] + 0.9 * p[1] - 30.0,
    ]
}

/// The warp planted between the query image and [`FOUND_IMAGE`].
pub(crate) fn warp_to_found(p: [f64; 2]) -> [f64; 2] {
    [
        1.1 * p[0] + 0.05 * p[1] - 90.0,
        -0.05 * p[0] + 1.1 * p[1] + 40.0,
    ]
}

/// The 2x2 linear part of a planted warp, differenced off the warp itself so
/// the expected shape comes from the same function the positions do.
pub(crate) fn linear_of(warp: fn([f64; 2]) -> [f64; 2]) -> [[f64; 2]; 2] {
    let origin = warp([0.0, 0.0]);
    let x = warp([1.0, 0.0]);
    let y = warp([0.0, 1.0]);
    [
        [x[0] - origin[0], y[0] - origin[0]],
        [x[1] - origin[1], y[1] - origin[1]],
    ]
}

/// The `.sfmr` the fixture's node is saved as.
const SFMR_NAME: &str = "demo.sfmr";

/// A state holding one `embedded_patches` node saved in `dir`, which is also
/// its workspace.
///
/// No `.sift` file is written: this is the node a refusal is asserted against,
/// and [`with_sift_files`] is what gives it features.
pub(crate) fn state_in(dir: &Path) -> (AppState, ReconId) {
    let mut recon = projected_embedded_demo(12);
    recon.workspace_dir = dir.to_path_buf();
    recon.metadata.workspace.absolute_path = dir.display().to_string();
    recon.metadata.workspace.relative_path = ".".into();
    recon.metadata.workspace.contents.feature_prefix_dir = PREFIX.into();
    let mut node = SceneNode::demo(recon);
    node.path = Some(dir.join(SFMR_NAME));
    let mut state = AppState::new();
    state.append_node(node);
    let id = state.selected_recon.expect("a selected reconstruction");
    (state, id)
}

/// The same node, never saved: the one a build has nowhere to write for.
fn unsaved_state() -> (AppState, ReconId) {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(projected_embedded_demo(12)));
    let id = state.selected_recon.expect("a selected reconstruction");
    (state, id)
}

/// The SIFT indexes in the workspace at `dir`.
pub(crate) fn indexes_in(dir: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(dir.join(SIFT_INDEX_DIR_NAME));
    let mut paths: Vec<PathBuf> = entries
        .into_iter()
        .flatten()
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.extension().is_some_and(|e| e == "kdf"))
        .collect();
    paths.sort();
    paths
}

/// The one SIFT index in the workspace at `dir`.
pub(crate) fn index_of(dir: &Path) -> PathBuf {
    let paths = indexes_in(dir);
    let [path] = &paths[..] else {
        panic!("not one index: {paths:?}");
    };
    path.clone()
}

/// Write a photograph for every image of the node, beside the `.sfmr` where the
/// workspace puts them, the size of its camera.
///
/// The cluster-patches half of a build decodes every photograph, so a fixture
/// that builds index files needs them there. The texture is a smooth pattern
/// that differs per image, which is enough for the refinement to have
/// something to score; nothing here asserts what it scores.
pub(crate) fn with_photographs(state: &AppState, id: ReconId) {
    let recon = state.node(id).expect("loaded").recon();
    for (index, image) in recon.image_set.images.iter().enumerate() {
        let camera = &recon.image_set.cameras[image.camera_index as usize];
        let phase = index as f32;
        let picture = image::RgbImage::from_fn(camera.width, camera.height, |x, y| {
            let (x, y) = (x as f32, y as f32);
            let a = ((x * 0.031 + phase).sin() * (y * 0.023 - phase).cos() * 0.5 + 0.5) * 255.0;
            let b = ((x * 0.017 - y * 0.011 + phase).sin() * 0.5 + 0.5) * 255.0;
            image::Rgb([a as u8, b as u8, ((a + b) * 0.5) as u8])
        });
        let path = recon.workspace_dir.join(&image.name);
        std::fs::create_dir_all(path.parent().expect("a directory")).unwrap();
        picture.save(&path).expect("the photograph is written");
    }
}

/// Write a `.sift` file for every image but [`UNINDEXED_IMAGE`], with one patch
/// planted around `center` in the query image and carried into the two images
/// the warps name, and a photograph for every image ([`with_photographs`]).
pub(crate) fn with_sift_files(state: &AppState, id: ReconId, center: [f64; 2]) {
    with_photographs(state, id);
    let node = state.node(id).expect("loaded");
    let recon = node.recon();
    let mut rng = StdRng::seed_from_u64(19);
    let patch: Vec<Vec<u8>> = (0..PLANTED)
        .map(|_| (0..DIM).map(|_| rng.random_range(0..=u8::MAX)).collect())
        .collect();
    // Inside a box that stays on a 1920 x 1080 sensor wherever the centre is,
    // so a warp of it does not run off the frame either.
    let at: Vec<[f64; 2]> = (0..PLANTED)
        .map(|_| {
            [
                center[0] + f64::from(rng.random_range(-200.0..200.0_f32)),
                center[1] + f64::from(rng.random_range(-200.0..200.0_f32)),
            ]
        })
        .collect();

    for image in 0..recon.image_set.images.len() as u32 {
        if image == UNINDEXED_IMAGE {
            continue;
        }
        let (descriptors, positions) = match image {
            QUERY_IMAGE => (patch.clone(), at.clone()),
            HELD_IMAGE => (patch.clone(), at.iter().map(|&p| warp_to_held(p)).collect()),
            FOUND_IMAGE => (
                patch.clone(),
                at.iter().map(|&p| warp_to_found(p)).collect(),
            ),
            _ => (
                (0..UNRELATED)
                    .map(|_| (0..DIM).map(|_| rng.random_range(0..=u8::MAX)).collect())
                    .collect(),
                (0..UNRELATED)
                    .map(|_| {
                        [
                            f64::from(rng.random_range(0.0..1920.0_f32)),
                            f64::from(rng.random_range(0.0..1080.0_f32)),
                        ]
                    })
                    .collect(),
            ),
        };
        let path = recon.sift_path_for_image(image as usize);
        std::fs::create_dir_all(path.parent().expect("a feature directory")).unwrap();
        write_sift(
            &path,
            &recon.image_set.images[image as usize].name,
            &descriptors,
            &positions,
        );
    }
}

/// One `.sift` file with the given descriptors and keypoint positions, all at
/// the same isotropic shape.
///
/// Shared with the conversion fixture in `state::edits::tests`, which wants
/// the companions rather than the descriptors in them: what a `.sift` file has
/// to carry to be read at all is the same question either way.
pub(crate) fn write_sift(
    path: &Path,
    image_name: &str,
    descriptors: &[Vec<u8>],
    positions: &[[f64; 2]],
) {
    let count = descriptors.len();
    let mut positions_xy = Array2::<f32>::zeros((count, 2));
    let mut affine = Array3::<f32>::zeros((count, 2, 2));
    let mut rows = Array2::<u8>::zeros((count, DIM));
    for row in 0..count {
        positions_xy[[row, 0]] = positions[row][0] as f32;
        positions_xy[[row, 1]] = positions[row][1] as f32;
        affine[[row, 0, 0]] = 2.0;
        affine[[row, 1, 1]] = 2.0;
        for column in 0..DIM {
            rows[[row, column]] = descriptors[row][column];
        }
    }
    let data = sfmtool_sift_format::SiftData {
        feature_tool_metadata: sfmtool_sift_format::FeatureToolMetadata {
            feature_tool: "test".into(),
            feature_type: "sift".into(),
            feature_options: serde_json::json!({"image_to_gray": {"formula": "G"}}),
        },
        metadata: sfmtool_sift_format::SiftMetadata {
            version: sfmtool_sift_format::SIFT_FORMAT_VERSION,
            image_name: image_name.to_string(),
            image_file_xxh128: "0".repeat(32),
            image_file_size: 1,
            image_width: 1920,
            image_height: 1080,
            feature_count: count as u32,
            sharpness: 0.0,
            gradient_structure_tensor_xx_yy_xy: [0.0; 3],
        },
        content_hash: sfmtool_sift_format::SiftContentHash::default(),
        positions_xy,
        affine_shapes: affine,
        descriptors: rows,
        thumbnail_y_x_rgb: Array3::<u8>::zeros((128, 128, 3)),
    };
    sfmtool_sift_format::write_sift(path, &data, 3, &sfmtool_core::progress::Progress::none())
        .unwrap();
}

/// A state whose node has `.sift` files and built index files, with
/// [`POINT`] on the bench under the label it took.
///
/// The centre the patch is planted around is observation 0's own keypoint, read
/// off the track after it is put on, so a search from that observation looks at
/// the patch this planted.
pub(crate) fn searchable(dir: &Path) -> (AppState, ReconId, String) {
    searchable_with(dir, |_, _| {})
}

/// [`searchable`], with `photographs` run once the fixture's photographs are
/// written and before the index files are built, to write others in their
/// place.
pub(crate) fn searchable_with(
    dir: &Path,
    photographs: impl FnOnce(&AppState, ReconId),
) -> (AppState, ReconId, String) {
    let (mut state, id) = state_in(dir);
    let label = state
        .put_point_on_bench(PointRef::new(id, POINT as usize), None)
        .expect("a live point");
    let center = {
        let track = state.bench_track(id, &label).expect("just put on");
        let keypoint = track.observations[0]
            .track
            .as_ref()
            .and_then(|m| m.keypoint)
            .expect("a committed track carries its keypoints");
        assert_eq!(track.observations[0].image, QUERY_IMAGE);
        [f64::from(keypoint[0]), f64::from(keypoint[1])]
    };
    with_sift_files(&state, id, center);
    photographs(&state, id);
    state
        .start_build_index_files(id)
        .expect("a node with .sift files can be indexed");
    state.finish_background_tasks();
    (state, id, label)
}

/// An index of the node's `.sift` files whose rows are the node's images
/// `row_images`, in that order, written at `path`: rows no build writes, since
/// a build's are in the image name order. An image with no `.sift` file has a
/// row with no feature.
pub(crate) fn index_with_rows(
    state: &AppState,
    id: ReconId,
    path: &Path,
    row_images: &[u32],
) -> LazyKdForestU8 {
    let recon = state.node(id).expect("loaded").recon();
    let hash = |hex: &str| sfmtool_archive_io::parse_hash_bytes(hex).expect("a hash");
    let mut descriptors: Vec<u8> = Vec::new();
    let mut sources = KdfSiftSources {
        workspace: held(state, id).forest.workspace().unwrap().clone(),
        image_names: Vec::new(),
        feature_tool_hashes: Vec::new(),
        sift_content_hashes: Vec::new(),
        origins: Vec::new(),
        geometry: Vec::new(),
    };
    for (row, &image) in (0..).zip(row_images) {
        let name = &recon.image_set.images[image as usize].name;
        sources.image_names.push(name.clone());
        let sift = recon.sift_path_for_image(image as usize);
        if !sift.is_file() {
            sources.feature_tool_hashes.push([0; 16]);
            sources.sift_content_hashes.push([0; 16]);
            continue;
        }
        let data = sfmtool_sift_format::read_sift_features(&sift, &Progress::none()).unwrap();
        let hashes = &data.content_hash;
        sources
            .feature_tool_hashes
            .push(hash(&hashes.feature_tool_xxh128));
        sources
            .sift_content_hashes
            .push(hash(&hashes.content_xxh128));
        descriptors.extend(&data.descriptors);
        let features = data.positions_xy.iter().zip(&data.affine_shapes);
        for (feature, (at, shape)) in (0..).zip(features) {
            sources.origins.push(FeatureOrigin {
                image_index: row,
                image_feature_index: feature,
            });
            sources.geometry.push([*at, shape[0], shape[1]]);
        }
    }
    let (count, params) = (sources.origins.len(), KdForestParams::default());
    KdForestU8::build(&descriptors, count, DIM, params, &Progress::none())
        .expect("a forest")
        .write_kdf(
            path,
            Some(&sources),
            &KdfWriteOptions::default(),
            &Progress::none(),
        )
        .expect("the index is written");
    LazyKdForestU8::open(path, Default::default()).expect("it opens")
}

/// The index the node holds.
fn held(state: &AppState, id: ReconId) -> &SiftIndex {
    state.sift_index(id).expect("there is an index")
}

fn held_mut(state: &mut AppState, id: ReconId) -> &mut SiftIndex {
    match state.sift_indexes.get_mut(&id) {
        Some(SiftIndexSlot {
            found: Ok(Ok(index)),
            ..
        }) => index,
        _ => panic!("there is no index"),
    }
}

/// The node's images in reverse, without the one that has no `.sift` file: the
/// rows of an index that is over the node's features and not in its order.
pub(crate) fn reversed_rows(state: &AppState, id: ReconId) -> Vec<u32> {
    let images = state.node(id).expect("loaded").image_count() as u32;
    (0..images)
        .rev()
        .filter(|&image| image != UNINDEXED_IMAGE)
        .collect()
}

/// Put [`reversed_rows`]' index, written in `dir`, in the place of the one the
/// node holds, matched to the node by name as a look matches it.
pub(crate) fn hold_reversed_index(state: &mut AppState, id: ReconId, dir: &Path) {
    let row_images = reversed_rows(state, id);
    let forest = index_with_rows(state, id, &dir.join("reversed.kdf"), &row_images);
    let rows = index_rows(&forest, state.node(id).expect("loaded").recon());
    let held = held_mut(state, id);
    held.forest = Arc::new(forest);
    held.rows = rows;
}

/// Have the index the node holds take each row for the image of its number.
pub(crate) fn hold_rows_in_order(state: &mut AppState, id: ReconId) {
    let held = held_mut(state, id);
    held.rows = Arc::new(SiftIndexRows::in_order(&held.forest));
}

// ── Where the file goes ─────────────────────────────────────────────────

/// The directory is the workspace's, spelled in one convention whatever the
/// session was handed.
///
/// A path can arrive spelled either way, and a name joined onto it reads in a
/// hover text, a reply and a log row as two conventions arguing.
#[test]
fn the_index_directory_is_the_workspace_s_spelled_with_one_kind_of_separator() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    let directory = |state: &AppState| index_directory(state.node(id).expect("loaded"));
    assert_eq!(directory(&state), dir.path().join(".sfm-sift-indexes"));

    // A path with the separator this platform does not use in it, which is what
    // a workspace recorded elsewhere and opened here can look like.
    let node = state.scene.first_mut().expect("one node");
    let recon = Arc::make_mut(&mut node.history.current_mut().base);
    recon.workspace_dir = PathBuf::from(format!("{}/ws", dir.path().display()));
    let shown = directory(&state).display().to_string();
    // Written as its code point so the test carries no escape of its own.
    let backslash = char::from(0x5c_u8);
    let foreign = match std::path::MAIN_SEPARATOR {
        '/' => backslash,
        _ => '/',
    };
    assert!(
        !shown.contains(foreign),
        "one convention, this platform's: {shown}"
    );
}

/// A node that has never been saved has nowhere to put its cluster patches, and
/// is told which thing to do about it.
#[test]
fn a_node_with_no_path_on_disk_cannot_have_an_index_built() {
    let (mut state, id) = unsaved_state();
    let why = state
        .build_index_files_refusal(id)
        .expect("nowhere to write it");
    assert_eq!(
        why,
        "Save demo first: the cluster patches are written beside the .sfmr file."
    );
    let refused = state
        .start_build_index_files(id)
        .expect_err("the step asks the same question the menu does");
    assert_eq!(refused, why);
}

#[test]
fn a_node_with_no_sift_files_cannot_have_an_index_built() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    let why = state
        .build_index_files_refusal(id)
        .expect("nothing to index");
    assert!(why.contains("No .sift file"), "{why}");
    let refused = state
        .start_build_index_files(id)
        .expect_err("the step asks the same question the menu does");
    assert_eq!(refused, why);
    assert!(
        state
            .action_log
            .entries()
            .any(|entry| entry.kind == Kind::Bench && entry.text.contains("No .sift file")),
        "the refusal is a row of its own"
    );
    assert!(state.sift_index(id).is_none());
}

// ── What a build makes ──────────────────────────────────────────────────

#[test]
fn a_build_indexes_every_sift_file_and_opens_what_it_wrote() {
    let dir = tempfile::tempdir().unwrap();
    let (state, id, _) = searchable(dir.path());
    let index = state.sift_index(id).expect("the build opened it");
    let recon = state.node(id).expect("loaded").recon();
    let key = SiftIndexKey::of(recon, &Progress::none()).unwrap().unwrap();
    assert_eq!(index.path, key.index_path(dir.path()));
    assert_eq!(indexes_in(dir.path()), std::slice::from_ref(&index.path));
    // Every image but the one with no `.sift` file contributed: the two planted
    // copies and the query image, plus the unrelated ones.
    let unrelated = 8 - 3 - 1;
    assert_eq!(index.feature_count(), 3 * PLANTED + unrelated * UNRELATED);
    // A row for every image that has features, and none for the other.
    let table = index.forest.image_table().expect("the build wrote one");
    let mut expected: Vec<&str> = image_names(recon);
    expected.remove(UNINDEXED_IMAGE as usize);
    assert_eq!(table.names, expected);
    assert_eq!(index.images, expected.len());
    assert!(
        state
            .action_log
            .entries()
            .any(|entry| entry.text.starts_with("Built the index files of")
                && entry.text.contains("the SIFT index")),
        "the build writes one row saying what it made"
    );
}

/// What the build is for: an index it has just written, over the node it read,
/// is current, and a search runs.
#[test]
fn a_built_index_is_current_over_an_embedded_patches_node() {
    let dir = tempfile::tempdir().unwrap();
    let (state, id, _) = searchable(dir.path());
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(state.sift_index_search_refusal(id), None);
}

/// The same over a `sift_files` node, whose observations name features in the
/// very files the index was built from.
#[test]
fn a_built_index_is_current_over_a_sift_files_node() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = crate::state::edits::tests::convertible_state(dir.path());
    state
        .start_build_index_files(id)
        .expect("the fixture has a .sift file per image");
    state.finish_background_tasks();
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(held(&state, id).path, index_of(dir.path()));
}

/// What the viewer builds is what a run of an op from Python or `sfm xform`
/// finds: those load the `.sfmr` file and ask core for its index, as this does.
#[test]
fn the_index_the_viewer_builds_is_the_one_a_loaded_sfmr_finds() {
    let dir = tempfile::tempdir().unwrap();
    let (state, id, _) = searchable(dir.path());
    std::fs::write(dir.path().join(".sfm-workspace.json"), "{}").unwrap();
    let saved = dir.path().join("saved_elsewhere.sfmr");
    let recon = state.node(id).expect("loaded").recon();
    recon.save(&saved, &Progress::none()).expect("it saves");

    let loaded = SfmrReconstruction::load(&saved, &Progress::none()).expect("it loads");
    let found = find_sift_index(&loaded, &Progress::none()).expect("every file reads");
    let found = found.expect("the workspace has it");
    let held = held(&state, id);
    // The two name one file. The viewer spells the workspace as the test gave
    // it and the loaded file as the system resolves it, which differ where the
    // temporary directory is reached through a link or a short name.
    assert_eq!(
        std::fs::canonicalize(&found.path).unwrap(),
        std::fs::canonicalize(&held.path).unwrap()
    );
    let hash = held.forest.content_xxh128();
    assert_eq!(found.forest.content_xxh128(), hash);
}

// ── Which index is the node's ───────────────────────────────────────────

/// Removing an image gives the node another key, which has no index, and undoing
/// it finds the first index again, with no build.
#[test]
fn removing_an_image_lets_go_of_the_index_and_undo_finds_it_again() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let path = held(&state, id).path.clone();

    state
        .delete_image(ImageRef::new(id, 5))
        .expect("an image the node can lose");
    state.refresh_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::None);
    assert!(state.sift_index_search_refusal(id).is_some());
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Stale);

    state.undo(id).expect("the removal is undone");
    let rows = state.action_log.entries().count();
    state.refresh_index_files(id);
    assert_eq!(held(&state, id).path, path);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Current);
    // The row is the viewer's, not the step's it was written in.
    let row = state
        .action_log
        .entries()
        .nth(rows)
        .expect("the look is a row");
    assert!(
        row.text.starts_with("Found the SIFT index of demo"),
        "{row:?}"
    );
    assert_eq!(row.actor, Actor::Viewer);
}

/// Features extracted again, a `.sift` file that has appeared and one that has
/// gone each give the node another key, so the next look finds none.
#[test]
fn sift_files_that_changed_on_disk_have_another_index() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let recon = Arc::clone(&state.node(id).expect("loaded").history.current().base);
    let sift = |image: u32| recon.sift_path_for_image(image as usize);
    let name = |image: u32| &recon.image_set.images[image as usize].name;
    let write = |image: u32| {
        let positions = [[10.0, 20.0], [30.0, 40.0]];
        write_sift(
            &sift(image),
            name(image),
            &vec![vec![7; DIM]; 2],
            &positions,
        );
    };
    let looked = |state: &mut AppState| {
        state.look_for_sift_index(id);
        state.sift_index_state(id)
    };
    assert_eq!(looked(&mut state), IndexFileState::Current);

    let kept = std::fs::read(sift(2)).unwrap();
    write(2);
    assert_eq!(looked(&mut state), IndexFileState::None, "extracted again");
    std::fs::write(sift(2), &kept).unwrap();
    assert_eq!(looked(&mut state), IndexFileState::Current);

    write(UNINDEXED_IMAGE);
    assert_eq!(looked(&mut state), IndexFileState::None, "appeared");
    std::fs::remove_file(sift(UNINDEXED_IMAGE)).unwrap();
    assert_eq!(looked(&mut state), IndexFileState::Current);

    std::fs::remove_file(sift(0)).unwrap();
    assert_eq!(looked(&mut state), IndexFileState::None, "gone");
}

/// The node is asked again when a version moves its image set, and left alone
/// when one does not -- which is what keeps the `.sift` reads off every edit.
#[test]
fn a_version_asks_for_the_index_again_only_when_it_moves_the_image_set() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, label) = searchable(dir.path());

    // A `.sift` file rewritten underneath: a look finds no index for it, so
    // what the node holds after a version that leaves the image set alone says
    // whether there was one.
    let recon = Arc::clone(&state.node(id).expect("loaded").history.current().base);
    write_sift(
        &recon.sift_path_for_image(2),
        &recon.image_set.images[2].name,
        &vec![vec![9u8; DIM]; 3],
        &[[11.0, 21.0], [31.0, 41.0], [51.0, 61.0]],
    );
    state
        .set_bench_verdict(id, &label, 0, sfmtool_core::bench::Verdict::Out)
        .expect("a verdict is a version");
    state.refresh_sift_index(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);

    // The images in another order are the same images: the forest is kept,
    // and its rows are matched to them again.
    let forest = Arc::clone(&held(&state, id).forest);
    let row_of_0 = |state: &AppState| held(state, id).rows.image(0);
    assert_eq!(row_of_0(&state), Some(0));
    let node = state.scene.first_mut().expect("one node");
    let mut reversed = (*recon).clone();
    reversed.image_set.images.reverse();
    let edited = sfmtool_core::EditedReconstruction::new(Arc::new(reversed));
    let points = crate::document::PointMap::Removed(Vec::new());
    node.history.push(edited, points, "reversed");
    state.refresh_sift_index(id);
    assert!(Arc::ptr_eq(&held(&state, id).forest, &forest));
    assert_eq!(row_of_0(&state), Some(7));

    // One that does move the image set asks, and finds none.
    state
        .delete_image(ImageRef::new(id, 5))
        .expect("an image the node can lose");
    state.refresh_sift_index(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::None);
}

/// A second node of the workspace finds the index that was built for the first:
/// one saved under another name, and one never saved.
#[test]
fn nodes_with_the_same_images_share_an_index() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    with_sift_files(&state, id, [900.0, 500.0]);
    let recon = state.node(id).expect("loaded").recon().clone();
    let unsaved = state.append_node(SceneNode::demo(recon));
    state.refresh_index_files(unsaved);
    assert_eq!(state.sift_index_state(unsaved), IndexFileState::None);

    state
        .start_build_index_files(id)
        .expect("it can be indexed");
    state.finish_background_tasks();
    // The look that found none is not remembered past the build.
    state.refresh_index_files(unsaved);
    assert_eq!(held(&state, unsaved).path, held(&state, id).path);
    assert_eq!(state.cluster_patches_state(unsaved), IndexFileState::None);
    assert_eq!(state.sift_index_search_refusal(unsaved), None);
}

/// The index file a release before the workspace's directory wrote, beside the
/// `.sfmr`, is not opened, changed or moved.
#[test]
fn an_index_file_beside_the_sfmr_is_ignored() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let beside = dir.path().join("demo-sift-index.kdf");
    let path = held(&state, id).path.clone();
    std::fs::rename(&path, &beside).unwrap();
    let bytes = std::fs::read(&beside).unwrap();

    state.refresh_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::None);
    state
        .start_build_index_files(id)
        .expect("it can be indexed");
    state.finish_background_tasks();
    assert_eq!(held(&state, id).path, path);
    assert_eq!(std::fs::read(&beside).unwrap(), bytes);
}

/// A look says what it met that a person has to know of: an index under
/// another's name, and a `.sift` file that does not read, which it says once
/// for as long as that is so and in place of there being no index.
#[test]
fn a_look_logs_what_is_wrong_with_the_files() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let path = held(&state, id).path.clone();
    let spare = dir.path().join("spare.kdf");
    index_with_rows(&state, id, &spare, &[0, 1]);
    std::fs::copy(&spare, &path).unwrap();

    let failed = |state: &mut AppState| {
        let rows = state.action_log.entries().count();
        state.look_for_sift_index(id);
        assert_eq!(state.sift_index_state(id), IndexFileState::None);
        let row = state.action_log.entries().nth(rows).expect("a row says so");
        assert_eq!(row.actor, Actor::Viewer);
        row.text.clone()
    };
    let text = failed(&mut state);
    let expected = format!("{} is not the SIFT index its name says", path.display());
    assert!(text.starts_with(&expected), "{text}");

    let sift = state.node(id).unwrap().recon().sift_path_for_image(2);
    std::fs::write(&sift, b"not a .sift file").unwrap();
    let text = failed(&mut state);
    assert!(
        text.starts_with("Cannot look for the SIFT index of demo: "),
        "{text}"
    );
    assert!(text.contains(&sift.display().to_string()), "{text}");
    assert_eq!(state.sift_index_search_refusal(id), Some(text));

    let rows = state.action_log.entries().count();
    state.look_for_sift_index(id);
    assert_eq!(state.action_log.entries().count(), rows);
}

// ── When it is looked for again ────────────────────────────────────

#[test]
fn looking_for_an_index_that_is_not_there_is_silent_and_remembered() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    state.refresh_sift_index(id);
    assert!(state.sift_index(id).is_none());
    assert_eq!(state.sift_index_state(id), IndexFileState::None);
    assert!(
        !state
            .action_log
            .entries()
            .any(|entry| entry.kind == Kind::Bench),
        "an index that is not there is the ordinary state, not a refusal"
    );
    // Remembered, so the tree's next frame does not stat the same absent file.
    assert!(state.sift_indexes.contains_key(&id));
    let recon = state.node(id).expect("loaded").recon();
    let found = find_sift_index(recon, &Progress::none()).expect("nothing to read");
    assert_eq!(found.err(), Some(SiftIndexAbsent::NoFeatures));
}

/// The next frame sees that the index file is gone, that it is back, and that
/// one written by something else has appeared, with no step in between.
#[test]
fn a_frame_sees_the_index_file_go_and_appear() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let path = held(&state, id).path.clone();
    let bytes = std::fs::read(&path).unwrap();

    std::fs::remove_file(&path).unwrap();
    state.refresh_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::None);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Stale);
    let why = state.sift_index_search_refusal(id).expect("none is there");
    assert!(
        why.starts_with("The workspace has no SIFT index of the images of demo. Rebuild Index"),
        "{why}"
    );

    std::fs::write(&path, &bytes).unwrap();
    state.refresh_index_files(id);
    assert_eq!(held(&state, id).path, path);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Current);

    // A workspace with no index directory yet, and the index then built there
    // by a program other than this one.
    let other = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(other.path());
    with_sift_files(&state, id, [900.0, 500.0]);
    state.refresh_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::None);
    let recon = state.node(id).expect("loaded").recon();
    sfmtool_core::bench::build_sift_index(recon, &Progress::none()).expect("it builds");
    state.refresh_index_files(id);
    assert_eq!(held(&state, id).path, index_of(other.path()));
}

/// A look reads nothing again that has not changed: the forest is the one that
/// was held, also after a `.sift` file is written again with what it had, and
/// the log gains no row.
#[test]
fn a_look_that_finds_the_same_index_keeps_the_forest() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let forest = Arc::clone(&held(&state, id).forest);
    let rows = state.action_log.entries().count();
    let recon = Arc::clone(&state.node(id).expect("loaded").history.current().base);

    state.look_for_sift_index(id);
    assert!(Arc::ptr_eq(&held(&state, id).forest, &forest));

    let sift = recon.sift_path_for_image(2);
    let before = sift_files_digest(&recon);
    let bytes = std::fs::read(&sift).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(20));
    std::fs::write(&sift, bytes).unwrap();
    assert_ne!(sift_files_digest(&recon), before, "test setup");
    state.look_for_sift_index(id);
    assert!(Arc::ptr_eq(&held(&state, id).forest, &forest));
    assert_eq!(state.action_log.entries().count(), rows);
}

/// A search asks about the `.sift` files as they are when it starts, with no
/// frame and no look before it.
#[test]
fn a_search_looks_at_the_sift_files_as_they_are() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, label) = searchable(dir.path());
    let sift = state.node(id).unwrap().recon().sift_path_for_image(4);
    std::fs::remove_file(&sift).unwrap();
    assert_eq!(state.sift_index_search_refusal(id), None, "test setup");
    let why = state
        .start_bench_descriptor_search(id, &label, 0, None, None)
        .expect_err("there is no index of the files that are left");
    assert!(why.contains("The workspace has no SIFT index"), "{why}");
}

/// A look does not wait for the global rayon pool, which a long run of an op
/// keeps busy: it finishes while every thread of the pool is taken, both when
/// it computes the key and when it finds nothing changed.
#[test]
fn a_look_finishes_while_the_global_pool_is_busy() {
    static GATE: std::sync::RwLock<()> = std::sync::RwLock::new(());
    let wait = std::time::Duration::from_secs(60);
    let dir = tempfile::tempdir().unwrap();
    let (state, id, _) = searchable(dir.path());
    let recon = state.node(id).unwrap().recon().clone();

    let shut = GATE.write().unwrap();
    let (taken, threads) = std::sync::mpsc::channel();
    rayon::spawn_broadcast(move |_| {
        let _ = taken.send(());
        // Until the test is over, or has failed and poisoned the lock.
        drop(GATE.read());
    });
    for _ in 0..rayon::current_num_threads() {
        threads
            .recv_timeout(wait)
            .expect("the pool's threads come free");
    }
    let (done, looked) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let first = look(&recon, None, &Progress::none());
        let again = look(&recon, Some(&first), &Progress::none());
        let _ = done.send((first.index().is_some(), again.index().is_some()));
    });
    let looked = looked.recv_timeout(std::time::Duration::from_secs(10));
    drop(shut);
    assert_eq!(looked.expect("the looks waited for the pool"), (true, true));
}

// ── What the build reports, and what a cancel leaves ────────────────────

/// Every fraction `job` reported, and what it came back with.
pub(crate) fn fractions_of(
    job: crate::background::Job,
    cancel: Option<&AtomicBool>,
) -> (Vec<f32>, Finished) {
    let seen = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Fraction { of_whole } = event {
            seen.lock().unwrap().push(of_whole);
        }
    };
    let progress = Progress::to(&sink);
    let progress = match cancel {
        Some(flag) => progress.cancelled_by(flag),
        None => progress,
    };
    let finished = job(&progress);
    (seen.into_inner().unwrap(), finished)
}

/// A cancelled rebuild leaves the files that are there exactly as they were,
/// and leaves nothing of its own beside them.
#[test]
fn a_cancelled_rebuild_leaves_the_index_that_is_there() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let path = index_of(dir.path());
    let before = std::fs::read(&path).expect("the first build wrote it");

    let job = state
        .build_index_files_job(id)
        .expect("a node with .sift files can be indexed");
    let flag = AtomicBool::new(true);
    let (_, finished) = fractions_of(job, Some(&flag));
    assert!(
        matches!(finished, Finished::Cancelled),
        "the build did not stop"
    );
    assert_eq!(
        std::fs::read(&path).expect("still there"),
        before,
        "a cancelled rebuild replaced the index it was rebuilding"
    );
    // And nothing half-written beside it: the write's temporary sibling is
    // removed on every exit that is not the rename.
    let leftovers: Vec<PathBuf> = std::fs::read_dir(path.parent().expect("a directory"))
        .expect("the directory")
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|entry| {
            entry
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| name.contains(".tmp"))
        })
        .collect();
    assert!(leftovers.is_empty(), "{leftovers:?}");

    // The node still has its index, and it is still the good one.
    state.refresh_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
}
