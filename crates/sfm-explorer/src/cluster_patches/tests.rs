// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The cluster-patches file of a node: where it goes, what a build writes into
//! it, and what says it is out of date.
//!
//! Over the SIFT index's workspace fixture ([`crate::sift_index::tests`]), which
//! writes a `.sift` file and a photograph per image and builds both search
//! files. The test that matters most re-derives the file the way the two CLI
//! steps make one, from the same index and the same photographs, and compares
//! every array.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use ndarray::{Array2, Array3, ArrayView2, ArrayView3};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions, TiledPhotograph};
use sfmtool_core::features::cluster_match::{
    background_floor_clusters_from_neighbors, BackgroundFloorParams, NeighborTable,
};
use sfmtool_core::features::kdforest::{KdForestParams, KdfOpenOptions, LazyKdForestU8};
use sfmtool_core::patch::cluster_refine::{
    refine_cluster_patches, warp_consistency_residuals, ClusterRefineParams, FeatureGeometry,
    MemberStatus, DEFAULT_MAX_CAPPED_CELLS, DEFAULT_REGATE_AT_REFINED_SHAPE,
    DEFAULT_ROTATION_STARTS,
};
use sfmtool_core::patch::normal_refine::PatchWindow;
use sfmtool_core::progress::Progress;

use super::{cluster_patches_path, CLUSTER_PATCHES_FILE_SUFFIX, INDEX_HASH_OPTION};
use crate::index_files::IndexFileState;
use crate::scene::ImageRef;
use crate::scene::ReconId;
use crate::sift_index::tests::{searchable, searchable_with, state_in};
use crate::state::AppState;

/// Where the fixture's cluster-patches file goes.
fn patches_of(dir: &Path) -> PathBuf {
    dir.join(format!("demo{CLUSTER_PATCHES_FILE_SUFFIX}"))
}

/// The sentence the node's cluster patches are stale with.
fn stale_reason(state: &AppState, id: crate::scene::ReconId) -> String {
    state
        .cluster_patches(id)
        .expect("open")
        .stale_reason()
        .expect("stale")
        .to_string()
}

// ── Where the file goes ─────────────────────────────────────────────────

/// The file takes its name from the `.sfmr`'s stem and sits beside it and
/// beside the index, spelled in one convention.
#[test]
fn the_cluster_patches_path_is_the_sfmr_s_stem_beside_the_sfmr() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    assert_eq!(
        cluster_patches_path(state.node(id).expect("loaded")),
        Some(patches_of(dir.path()))
    );
    assert_eq!(state.cluster_patches_path(id), Some(patches_of(dir.path())));
    {
        let node = state.scene.first_mut().expect("one node");
        node.path = Some(PathBuf::from(format!(
            "{}/runs/demo.sfmr",
            dir.path().display()
        )));
    }
    let shown = state
        .cluster_patches_path(id)
        .expect("a saved node has a path")
        .display()
        .to_string();
    let backslash = char::from(0x5c_u8);
    let foreign = if std::path::MAIN_SEPARATOR == '/' {
        backslash
    } else {
        '/'
    };
    assert!(!shown.contains(foreign), "{shown}");
    assert!(shown.ends_with(CLUSTER_PATCHES_FILE_SUFFIX), "{shown}");
}

/// A node with no path on disk has nowhere to put one.
#[test]
fn an_unsaved_node_has_no_cluster_patches_path() {
    let mut state = AppState::new();
    state.append_node(crate::scene::SceneNode::demo(
        crate::state::edits::tests::projected_embedded_demo(12),
    ));
    let id = state.scene[0].id;
    assert_eq!(state.cluster_patches_path(id), None);
    state.refresh_index_files(id);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);
}

// ── What a build makes ──────────────────────────────────────────────────

/// A build writes the file beside the `.sfmr`, opens it, and it reads current:
/// the clusters and the cluster-patches sections, the node's images in its
/// order, and the content hash of the index it was made from.
#[test]
fn a_build_writes_cluster_patches_that_read_current() {
    let dir = tempfile::tempdir().unwrap();
    let (state, id, _) = searchable(dir.path());
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Current);
    let file = state.cluster_patches(id).expect("the build opened it");
    assert_eq!(file.path, patches_of(dir.path()));
    assert!(file.clusters > 0, "the planted patch clusters");

    let data = sfmtool_matches_format::read_matches(&file.path).expect("a readable file");
    assert!(data.metadata.has_clusters && data.metadata.has_cluster_patches);
    assert!(data.clusters.is_some() && data.cluster_patches.is_some());
    let recon = state.node(id).expect("loaded").recon();
    let names: Vec<String> = recon
        .image_set
        .images
        .iter()
        .map(|image| image.name.clone())
        .collect();
    assert_eq!(data.image_names, names);
    let index = state.sift_index(id).expect("built");
    assert_eq!(
        data.metadata.matching_options[INDEX_HASH_OPTION],
        serde_json::json!(index.forest.content_xxh128())
    );
    assert_eq!(data.metadata.cluster_count, Some(file.clusters as u32));
}

/// Write a photograph for every image of the node in place of the fixture's
/// smooth ones, the size of its camera: a texture whose small patches pin a
/// position, so the refinement measures the members rather than refusing
/// them as unlocalizable, and its values depend on every level it reads.
fn with_detailed_photographs(state: &AppState, id: ReconId) {
    let recon = state.node(id).expect("loaded").recon();
    for (index, image) in recon.image_set.images.iter().enumerate() {
        let camera = &recon.image_set.cameras[image.camera_index as usize];
        let phase = index as f32;
        let picture = image::RgbImage::from_fn(camera.width, camera.height, |x, y| {
            let (x, y) = (x as f32 + 0.5, y as f32 + 0.5);
            let v = 127.0
                + 45.0 * (0.11 * x + 0.06 * y + phase).sin()
                + 20.0 * (0.17 * x + 0.13 * y + 2.9).sin()
                + 15.0 * (0.83 * x + 0.47 * y + 0.2).sin()
                + 12.0 * (-0.52 * x + 0.88 * y + 1.1).sin()
                + 10.0 * (0.61 * x - 0.71 * y + 2.3).sin();
            let v = v.clamp(0.0, 255.0) as u8;
            image::Rgb([v, v / 2 + 64, 255 - v])
        });
        picture
            .save(recon.workspace_dir.join(&image.name))
            .expect("the photograph is written");
    }
}

/// The file the build writes holds what `sfm match --cluster` over the index
/// and then `sfm cluster-patches` write, array for array, with the
/// photographs in core.
#[test]
fn the_file_holds_what_the_two_cli_steps_make_from_the_same_index() {
    let dir = tempfile::tempdir().unwrap();
    assert_the_file_holds_what_the_two_cli_steps_make(dir.path());
}

/// The same, with every photograph out of core: the build and
/// `sfm cluster-patches` read the same stored levels, so they refine the same
/// members to the same values.
#[test]
fn the_file_holds_what_the_two_cli_steps_make_with_the_photographs_out_of_core() {
    let dir = tempfile::tempdir().unwrap();
    // In a workspace, the demo's 1920 x 1080 photographs are out of core:
    // a side is over 1536 px.
    std::fs::write(
        dir.path()
            .join(sfmtool_core::workspace::WORKSPACE_FILE_NAME),
        r#"{"version": 2}"#,
    )
    .unwrap();
    assert_the_file_holds_what_the_two_cli_steps_make(dir.path());
    let mipmaps = dir
        .path()
        .join(sfmtool_core::camera::mipmap::MIPMAP_DIR_NAME);
    assert!(
        std::fs::read_dir(&mipmaps).is_ok_and(|mut files| files.next().is_some()),
        "the photographs were read out of core, from their mipmaps"
    );
}

/// The build reads the index's rows as the node's images of the same names:
/// from an index of the same features with its rows in another order, and none
/// for the image with no `.sift` file, it makes the same clusters, of the same
/// features at the same places, in some order of the clusters. From an index
/// that lacks the features of an image it makes nothing.
#[test]
fn the_build_reads_the_index_s_rows_by_image_name() {
    use crate::sift_index::tests::{index_with_rows, reversed_rows};

    let dir = tempfile::tempdir().unwrap();
    let (state, id, _) = searchable(dir.path());
    let written = state.cluster_patches(id).expect("built").path.clone();
    // Each cluster as its members' images, features, places and statuses.
    let clusters_in = |path: &Path| {
        let data = sfmtool_matches_format::read_matches(path).expect("a readable file");
        let clusters = data.clusters.expect("clusters");
        let positions = clusters.member_positions.expect("positions");
        let status = data.cluster_patches.expect("patches").member_status;
        let starts = clusters.cluster_starts.to_vec();
        let mut each: Vec<Vec<_>> = starts
            .windows(2)
            .map(|w| {
                (w[0] as usize..w[1] as usize)
                    .map(|k| {
                        (
                            clusters.member_images[k],
                            clusters.member_features[k],
                            [positions[[k, 0]], positions[[k, 1]]].map(f32::to_bits),
                            status[k],
                        )
                    })
                    .collect()
            })
            .collect();
        each.sort();
        (each, data.image_names, data.feature_counts.to_vec())
    };
    let want = clusters_in(&written);
    assert!(!want.0.is_empty(), "the planted patch clusters");

    let build = |row_images: &[u32], name: &str| {
        let path = dir.path().join(name);
        let index = index_with_rows(&state, id, &path, row_images);
        let node = state.node(id).expect("loaded");
        let cache = Arc::new(PhotographCache::new(PhotographCacheOptions::default()));
        let plan = super::ClusterPlan {
            path: dir.path().join(format!("{name}.matches")),
            ..super::ClusterPlan::of(node, &cache).expect("a saved node")
        };
        super::build(plan, &index, &path, &Progress::none())
    };
    let mut rows = reversed_rows(&state, id);
    let built = build(&rows, "reversed.kdf").ok().expect("it builds");
    assert_eq!(clusters_in(&built.path), want);

    rows.retain(|&image| image != crate::sift_index::tests::FOUND_IMAGE);
    match build(&rows, "short.kdf") {
        Err(crate::index_files::Stopped::Failed(why)) => {
            assert!(
                why.contains("it is not an index of these features"),
                "{why}"
            )
        }
        _ => panic!("an index without an image's features was clustered"),
    }
}

/// Build the node's index files in `dir`, and compare the cluster-patches file
/// with what the two CLI steps make.
///
/// The expectation is derived here the way the two CLI steps derive it, not by
/// calling the build's own functions: the self-join and the clustering as the
/// `background_floor_clusters_kdf` binding ran them, the members' detections
/// read from the `.sift` files as `sfm match --cluster` reads them, the
/// photographs read through a photograph cache of their own from the paths the
/// file names, as `ImagePyramidSet.read` reads them for `sfm cluster-patches`,
/// and the whole refinement in one call with the options `sfm cluster-patches`
/// passes, rather than in batches.
///
/// The photographs are read through the same core cache the build reads them
/// through, so this test cannot catch a difference in decoding or channel
/// order between the viewer and the command line. That `read_image_rgb`, the
/// decode of an in-core photograph, returns RGB is tested on the Python side,
/// in `tests/rust_bindings/fileio/test_read_image_rust_bindings.py`
/// (`test_rgba_keeps_a_png_alpha` and
/// `test_the_contents_not_the_extension_choose_the_decoder`, which compare
/// every pixel of a PNG with known colours), and that `ImagePyramidSet.read`
/// gives the kernel the pixels of `read_image_rgb` in
/// `tests/rust_bindings/patches/test_image_pyramid_set_read_rust_bindings.py`.
fn assert_the_file_holds_what_the_two_cli_steps_make(dir: &Path) {
    let (state, id, _) = searchable_with(dir, with_detailed_photographs);
    let file = state.cluster_patches(id).expect("built").path.clone();
    let built = sfmtool_matches_format::read_matches(&file).expect("a readable file");
    let recon = state.node(id).expect("loaded").recon();
    let images = recon.image_set.images.len();

    // `sfm match --cluster`, over the index: per-image counts off the `.sift`
    // metadata, a self-join at the binding's budget, the clustering.
    let sift: Vec<Option<PathBuf>> = (0..images)
        .map(|image| Some(recon.sift_path_for_image(image)).filter(|p| p.is_file()))
        .collect();
    let counts: Vec<u32> = sift
        .iter()
        .map(|path| match path {
            None => 0,
            Some(path) => {
                sfmtool_sift_format::read_sift_metadata(path)
                    .expect("readable")
                    .1
                    .feature_count
            }
        })
        .collect();
    let mut starts = vec![0u32];
    for count in &counts {
        starts.push(starts.last().unwrap() + count);
    }
    let index_path = state.sift_index(id).expect("built").path.clone();
    let forest = LazyKdForestU8::open(&index_path, KdfOpenOptions::default()).unwrap();
    let (indexes, distances_sq) = forest
        .self_join_with_distances(11, 128, None, &Progress::none())
        .unwrap();
    let params = BackgroundFloorParams {
        d: 10,
        alpha: 0.8,
        min_size: 2,
        forest: KdForestParams {
            max_leaf_checks: 128,
            ..KdForestParams::accurate()
        },
    };
    let clusters = background_floor_clusters_from_neighbors(
        forest.len(),
        &starts,
        &params,
        &NeighborTable {
            indexes,
            distances_sq,
            width: 11,
        },
        &Progress::none(),
    )
    .unwrap();
    let members = clusters.member_images.len();
    let mut detected_positions = Array2::<f32>::zeros((members, 2));
    let mut detected_shapes = Array3::<f32>::zeros((members, 2, 2));
    for (k, (&image, &feature)) in clusters
        .member_images
        .iter()
        .zip(clusters.member_features.iter())
        .enumerate()
    {
        let path = sift[image as usize]
            .as_ref()
            .expect("a member has features");
        let data = sfmtool_sift_format::read_sift_partial(
            path,
            feature as usize + 1,
            &sfmtool_core::progress::Progress::none(),
        )
        .unwrap();
        let row = feature as usize;
        detected_positions[[k, 0]] = data.positions_xy[[row, 0]];
        detected_positions[[k, 1]] = data.positions_xy[[row, 1]];
        for r in 0..2 {
            for c in 0..2 {
                detected_shapes[[k, r, c]] = data.affine_shapes[[row, r, c]];
            }
        }
    }
    let got = built.clusters.as_ref().expect("clusters");
    assert_eq!(got.cluster_starts, clusters.cluster_starts);
    assert_eq!(got.member_images, clusters.member_images);
    assert_eq!(got.member_features, clusters.member_features);
    assert_eq!(built.feature_counts.to_vec(), counts);

    // `sfm cluster-patches`: the photographs through a cache of its own, the
    // detections scattered to their rows, one refinement call.
    let paths: Vec<PathBuf> = recon
        .image_set
        .images
        .iter()
        .map(|image| recon.workspace_dir.join(&image.name))
        .collect();
    let paths: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let (found, _) = PhotographCache::new(PhotographCacheOptions::default())
        .get_many(&paths, &Progress::none())
        .unwrap();
    let photographs: Vec<TiledPhotograph> = found
        .into_iter()
        .map(|photograph| Arc::unwrap_or_clone(photograph.expect("readable")))
        .collect();
    let mut positions: Vec<Array2<f32>> = counts
        .iter()
        .map(|&n| Array2::zeros((n as usize, 2)))
        .collect();
    let mut shapes: Vec<Array3<f32>> = counts
        .iter()
        .map(|&n| Array3::zeros((n as usize, 2, 2)))
        .collect();
    for k in 0..members {
        let (image, row) = (
            clusters.member_images[k] as usize,
            clusters.member_features[k] as usize,
        );
        positions[image][[row, 0]] = detected_positions[[k, 0]];
        positions[image][[row, 1]] = detected_positions[[k, 1]];
        for r in 0..2 {
            for c in 0..2 {
                shapes[image][[row, r, c]] = detected_shapes[[k, r, c]];
            }
        }
    }
    let features: Vec<FeatureGeometry<'_>> = positions
        .iter()
        .zip(&shapes)
        .map(|(p, a)| FeatureGeometry {
            positions_xy: ArrayView2::from(p),
            affine_shapes: ArrayView3::from(a),
        })
        .collect();
    let refine_params = ClusterRefineParams {
        radius: 12.0 / 2.0,
        resolution: 25,
        window: PatchWindow::GaussianDisk { sigma: 0.5 },
        min_zncc: 0.85,
        max_shift_scales: 2.0,
        max_member_zncc_self_similarity_radius: 2.5,
        max_iters: 120,
        ..ClusterRefineParams::default()
    };
    let result = refine_cluster_patches(
        &photographs,
        &RegionPool::for_kernel_call(),
        &features,
        clusters.cluster_starts.as_slice().unwrap(),
        clusters.member_images.as_slice().unwrap(),
        clusters.member_features.as_slice().unwrap(),
        &refine_params,
        &Progress::none(),
    )
    .expect("photographs in memory read");
    let consistency = warp_consistency_residuals(
        clusters.cluster_starts.as_slice().unwrap(),
        clusters.member_images.as_slice().unwrap(),
        &result.member_status,
        &result.reference_members,
        result.member_affine_shapes.view(),
        images,
    );

    let patches = built.cluster_patches.as_ref().expect("cluster patches");
    // The comparison reads pixels: some member was measured against its
    // reference.
    assert!(
        result.member_zncc.iter().any(|zncc| zncc.is_finite()),
        "a member measured, among {:?}",
        result.member_status
    );
    assert_eq!(patches.reference_members.to_vec(), result.reference_members);
    let status: Vec<u8> = result.member_status.iter().map(|&s| s as u8).collect();
    assert_eq!(patches.member_status.to_vec(), status);
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&patches.member_zncc.to_vec()),
        bits(&result.member_zncc)
    );
    assert_eq!(
        bits(&patches.member_shift_px.to_vec()),
        bits(&result.member_shift_px)
    );
    assert_eq!(
        bits(&patches.member_consistency_residual.to_vec()),
        bits(&consistency)
    );
    // The backbone's geometry is the refinement's where the cascade measured
    // the member, and the detection everywhere else.
    for k in 0..members {
        let measured = matches!(
            result.member_status[k],
            MemberStatus::Reference
                | MemberStatus::Kept
                | MemberStatus::RejectedLowZncc
                | MemberStatus::RejectedShift
                | MemberStatus::RejectedUnlocalizableRefined
                | MemberStatus::RejectedUnlocalizableCells
        );
        let positions = got.member_positions.as_ref().expect("positions");
        let shapes = got.member_affine_shapes.as_ref().expect("shapes");
        for r in 0..2 {
            let want = match measured {
                true => result.member_positions[[k, r]] as f32,
                false => detected_positions[[k, r]],
            };
            assert_eq!(positions[[k, r]].to_bits(), want.to_bits(), "member {k}");
            for c in 0..2 {
                let want = match measured {
                    true => result.member_affine_shapes[[k, r, c]] as f32,
                    false => detected_shapes[[k, r, c]],
                };
                assert_eq!(shapes[[k, r, c]].to_bits(), want.to_bits(), "member {k}");
            }
        }
    }
    assert_eq!(
        patches.refine_options,
        serde_json::json!({
            "patch_size": 12.0,
            "resolution": 25,
            "min_zncc": 0.85,
            "max_shift_scales": 2.0,
            "max_member_zncc_self_similarity_radius": 2.5,
            "regate_at_refined_shape": DEFAULT_REGATE_AT_REFINED_SHAPE,
            "max_capped_cells": DEFAULT_MAX_CAPPED_CELLS,
            "rotation_starts": DEFAULT_ROTATION_STARTS,
        })
    );
}

// ── Current or stale ────────────────────────────────────────────────────

/// Features extracted again have an index of their own, and a cluster-patches
/// file made from the index of the ones before is stale: with none built, for
/// want of an index, and once one is, for being made from another.
#[test]
fn cluster_patches_of_features_extracted_again_are_stale() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    {
        let recon = state.node(id).expect("loaded").recon();
        crate::sift_index::tests::write_sift(
            &recon.sift_path_for_image(2),
            &recon.image_set.images[2].name,
            &vec![vec![7u8; 128]; 4],
            &[[10.0, 20.0], [30.0, 40.0], [50.0, 60.0], [70.0, 80.0]],
        );
    }
    state.open_index_files(id, None, None).expect("it opens");
    assert_eq!(state.sift_index_state(id), IndexFileState::None);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Stale);
    let why = stale_reason(&state, id);
    assert!(why.contains("No SIFT index is open"), "{why}");

    let recon = state.node(id).expect("loaded").recon();
    sfmtool_core::bench::build_sift_index(recon, &Progress::none()).expect("it builds");
    state.open_index_files(id, None, None).expect("both open");
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    let why = stale_reason(&state, id);
    assert!(why.contains("other than"), "{why}");
}

/// A file made from an index other than the one open beside the node is stale,
/// even when that index is current.
#[test]
fn cluster_patches_from_another_index_are_stale() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    // The image the fixture left without features gets some, and the index is
    // built again over them: a current index, and not the one the cluster
    // patches were made from.
    {
        let recon = state.node(id).expect("loaded").recon();
        let image = crate::sift_index::tests::UNINDEXED_IMAGE as usize;
        let sift = recon.sift_path_for_image(image);
        std::fs::create_dir_all(sift.parent().expect("a feature directory")).unwrap();
        crate::sift_index::tests::write_sift(
            &sift,
            &recon.image_set.images[image].name,
            &vec![vec![3u8; 128]; 2],
            &[[1.0, 2.0], [3.0, 4.0]],
        );
    }
    let recon = state.node(id).expect("loaded").recon();
    let built = sfmtool_core::bench::build_sift_index(recon, &Progress::none());
    let index = built.expect("the index is built again").path;
    state
        .open_index_files(id, Some(index.clone()), None)
        .expect("the new index opens");
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Stale);
    let why = stale_reason(&state, id);
    assert!(why.contains("other than"), "{why}");
    assert!(why.contains(&index.display().to_string()), "{why}");
}

/// With no index open there is nothing to say the file was made from the
/// node's features.
#[test]
fn cluster_patches_with_no_index_open_are_stale() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    std::fs::remove_file(crate::sift_index::tests::index_of(dir.path())).unwrap();
    state.close_index_files(id).expect("both are open");
    state
        .open_index_files(id, None, None)
        .expect("the cluster patches are still there");
    assert_eq!(state.sift_index_state(id), IndexFileState::None);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Stale);
    let why = stale_reason(&state, id);
    assert!(why.contains("No SIFT index is open"), "{why}");
}

/// A version that moves the image set re-derives the verdict, and one that
/// does not leaves it alone.
#[test]
fn a_version_that_moves_the_image_set_makes_the_file_stale() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, label) = searchable(dir.path());
    state
        .set_bench_verdict(id, &label, 0, sfmtool_core::bench::Verdict::Out)
        .expect("a verdict is a version");
    state.refresh_index_files(id);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Current);

    state
        .delete_image(ImageRef::new(id, 5))
        .expect("an image the node can lose");
    state.refresh_index_files(id);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Stale);
    let why = stale_reason(&state, id);
    assert!(why.contains("covers 8 images"), "{why}");
}

/// A file over other images opens all the same and says which image it first
/// disagrees on.
#[test]
fn cluster_patches_over_other_images_are_stale_naming_the_first() {
    let dir = tempfile::tempdir().unwrap();
    let (state, id, _) = searchable(dir.path());
    let path = state.cluster_patches(id).expect("built").path.clone();

    let other = tempfile::tempdir().unwrap();
    let (mut renamed, other_id) = state_in(other.path());
    {
        let node = renamed.scene.first_mut().expect("one node");
        let recon = Arc::make_mut(&mut node.history.current_mut().base);
        recon.image_set.images[0].name = "somewhere_else.jpg".into();
    }
    renamed
        .open_index_files(other_id, None, Some(path.clone()))
        .expect("a file that opens is adopted whether or not it fits");
    assert_eq!(
        renamed.cluster_patches_state(other_id),
        IndexFileState::Stale
    );
    let why = stale_reason(&renamed, other_id);
    assert!(why.contains("somewhere_else.jpg"), "{why}");
    assert_eq!(
        renamed.cluster_patches(other_id).expect("open").path,
        path,
        "a stale file stays named"
    );
}

/// A `.matches` with clusters and no cluster-patches section holds clusters
/// that were never refined, and is stale for that.
#[test]
fn a_clusters_file_with_no_patches_section_is_stale() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let path = state.cluster_patches(id).expect("built").path.clone();
    let mut data = sfmtool_matches_format::read_matches(&path).unwrap();
    data.cluster_patches = None;
    data.metadata.has_cluster_patches = false;
    let clusters_only = dir.path().join("clusters.matches");
    sfmtool_matches_format::write_matches(&clusters_only, &data, 3).unwrap();

    state
        .open_index_files(id, None, Some(clusters_only))
        .expect("it opens");
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Stale);
    let why = stale_reason(&state, id);
    assert!(why.contains("no cluster patches section"), "{why}");
}

// ── Opening on sight ────────────────────────────────────────────────────

/// A file that is not there is the ordinary state, not a refusal, and the look
/// is remembered.
#[test]
fn looking_for_a_file_that_is_not_there_is_silent_and_remembered() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    state.refresh_index_files(id);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);
    assert!(
        !state
            .action_log
            .entries()
            .any(|entry| entry.kind == crate::action_log::Kind::Bench),
        "a file that is not there is the ordinary state"
    );
    assert!(state.cluster_patches.contains_key(&id));
}

/// A second session finds the files the first one built, and opens both on
/// sight with rows of the viewer's own.
#[test]
fn a_later_session_opens_both_files_on_sight() {
    let dir = tempfile::tempdir().unwrap();
    let (_built, _, _) = searchable(dir.path());
    let (mut state, id) = state_in(dir.path());
    state.refresh_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Current);
    let opened = state
        .action_log
        .entries()
        .find(|entry| entry.text.starts_with("Opened the cluster patches"))
        .expect("the open wrote a row");
    assert_eq!(opened.actor, crate::action_log::Actor::Viewer);
}
