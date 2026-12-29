// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! How the cluster patches of a workspace are named, built and found, over a
//! workspace of small synthetic photographs with extracted features. The test
//! that matters most makes the arrays the way the two CLI steps make them, from
//! the same index and the same photographs, and compares every one.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use ndarray::{Array2, Array3, ArrayView2, ArrayView3};
use tempfile::TempDir;
use xxhash_rust::xxh3::xxh3_128;

use super::build::{index_read_error, INDEX_HASH_OPTION};
use super::*;
use crate::bench::{build_sift_index, find_sift_index, FoundSiftIndex, SiftIndexKey};
use crate::camera::image::Gamma;
use crate::camera::mipmap::{MipmapOptions, MIPMAP_DIR_NAME};
use crate::camera::sampler::RegionPool;
use crate::camera::{GetError, PhotographCache, PhotographCacheOptions, TiledPhotograph};
use crate::features::cluster_match::{
    background_floor_clusters_from_neighbors, BackgroundFloorParams, NeighborTable,
};
use crate::features::kdforest::{KdForestParams, KdfError};
use crate::features::sift::{build_sift_files, BuildSiftFilesOptions, SFMTOOL_FEATURE_TOOL};
use crate::patch::cluster_refine::{
    refine_cluster_patches, warp_consistency_residuals, ClusterRefineParams, FeatureGeometry,
    MemberStatus,
};
use crate::progress::{Event, Progress};
use crate::workspace::{NEW_WORKSPACE_MIPMAP_OPTIONS, WORKSPACE_FILE_NAME};
use crate::SfmrReconstruction;

/// The size of the fixture's photographs in core: small, so that a test takes
/// hundredths of a second to extract the features of one.
const SIZE: (u32, u32) = (120, 90);

/// The images of [`scene`], in the reconstruction's order, which is not the
/// image name order. The last has no `.sift` file.
const NAMES: [&str; 4] = ["frame_10.png", "frame_9.png", "cover.png", "no_sift.png"];

/// A reconstruction of the images [`NAMES`], in a workspace directory of its
/// own, with its photographs and the `.sift` files of all but the last. The
/// photographs show one texture, each a few pixels further along, so their
/// features match.
pub(crate) fn scene(size: (u32, u32)) -> (TempDir, SfmrReconstruction) {
    let dir = tempfile::tempdir().unwrap();
    let mut recon = SfmrReconstruction::demo(8);
    recon.workspace_dir = dir.path().to_path_buf();
    recon.image_set.images.truncate(NAMES.len());
    let options = BuildSiftFilesOptions::sfmtool_defaults();
    let contents = &mut recon.metadata.workspace.contents;
    contents.feature_tool = SFMTOOL_FEATURE_TOOL.into();
    contents.feature_options = options.feature_options.clone();
    contents.feature_prefix_dir = options.feature_prefix_dir.to_string_lossy().into_owned();
    for (i, (image, name)) in (recon.image_set.images.iter_mut().zip(NAMES)).enumerate() {
        image.name = name.into();
        let path = dir.path().join(name);
        textured(size, 3 * i as u32).save(&path).unwrap();
        if i + 1 < NAMES.len() {
            build_sift_files(&[path], &options, &Progress::none()).unwrap();
        }
    }
    (dir, recon)
}

/// A photograph of blurred blocks of random grey, `shift` pixels along.
fn textured((width, height): (u32, u32), shift: u32) -> image::RgbImage {
    use rand::{RngExt, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(7);
    const COLUMNS: u32 = 400;
    let blocks: Vec<f32> = (0..COLUMNS * 60)
        .map(|_| rng.random_range(20.0..235.0))
        .collect();
    let block = |x: u32, y: u32| blocks[((y % 60) * COLUMNS + x % COLUMNS) as usize];
    image::RgbImage::from_fn(width, height, |x, y| {
        let (x, y) = ((x + shift) as f32 / 7.0, y as f32 / 7.0);
        let (u, v) = (x.fract(), y.fract());
        let (x, y) = (x as u32, y as u32);
        let top = block(x, y) * (1.0 - u) + block(x + 1, y) * u;
        let bottom = block(x, y + 1) * (1.0 - u) + block(x + 1, y + 1) * u;
        let grey = (top * (1.0 - v) + bottom * v) as u8;
        // A colour, so that a wrong channel order changes the arithmetic.
        image::Rgb([grey, grey / 2 + 40, 255 - grey])
    })
}

fn photographs() -> PhotographCache {
    PhotographCache::new(PhotographCacheOptions::default())
}

/// The index of `recon`'s images, built.
pub(crate) fn index_of(recon: &SfmrReconstruction) -> FoundSiftIndex {
    build_sift_index(recon, &Progress::none()).expect("the index is built");
    match find_sift_index(recon, &Progress::none()) {
        Ok(Ok(index)) => index,
        _ => panic!("the index is found"),
    }
}

fn build(recon: &SfmrReconstruction, index: &FoundSiftIndex) -> BuiltClusterPatches {
    build_cluster_patches(recon, index, &photographs(), &Progress::none())
        .unwrap_or_else(|e| panic!("{e}"))
}

/// The names in the workspace's directory of cluster patches, `None` where
/// there is no directory.
fn files_in(dir: &Path) -> Option<Vec<String>> {
    let entries = std::fs::read_dir(dir.join(CLUSTER_PATCHES_DIR_NAME)).ok()?;
    let mut names: Vec<String> = entries
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    Some(names)
}

/// Any index key: that of a workspace with no index.
fn some_index_key(recon: &SfmrReconstruction) -> SiftIndexKey {
    SiftIndexKey::of(recon, &Progress::none())
        .expect("every .sift file reads")
        .expect("some image has one")
}

/// The key is the hash of the record its documentation gives, with every
/// setting of the refinement, and names the file.
#[test]
fn the_key_is_the_hash_of_the_index_key_and_the_settings() {
    let (dir, recon) = scene(SIZE);
    let index = some_index_key(&recon);
    let record = format!(
        concat!(
            r#"{{"clustering":{{"alpha":0.8,"d":10,"max_leaf_checks":128,"min_size":2}},"#,
            r#""matches_version":10,"#,
            r#""mipmap_options":{{"full_resolution_jpeg_quality":95,"gamma":"sRGB","jpeg_quality":95}},"#,
            r#""refinement":{{"convergence":0.00001,"intermediate_convergence":0.0001,"#,
            r#""max_capped_cells":8,"max_iters":120,"max_member_zncc_self_similarity_radius":2.5,"#,
            r#""max_shift_scales":2.0,"min_zncc":0.85,"piecewise":null,"radius":6.0,"#,
            r#""regate_at_refined_shape":true,"resolution":25,"rotation_starts":12,"#,
            r#""stall_iters":20,"stall_tol":0.0001,"window":{{"kind":"gaussian_disk","sigma":0.5}}}},"#,
            r#""sift_index":"{}"}}"#
        ),
        index
    );
    let key = ClusterPatchesKey::of(index, Some(&NEW_WORKSPACE_MIPMAP_OPTIONS));
    let stated = ClusterPatchesKey::record(index, Some(&NEW_WORKSPACE_MIPMAP_OPTIONS));
    let stated = sfmtool_archive_io::canonical_json_bytes(&stated).unwrap();
    assert_eq!(String::from_utf8(stated).unwrap(), record);
    assert_eq!(
        key.to_string(),
        format!("{:032x}", xxh3_128(record.as_bytes()))
    );
    assert_eq!(
        key.file_path(dir.path()),
        dir.path()
            .join(".sfm-cluster-patches")
            .join(format!("{key}.matches"))
    );
}

/// Another index or other `mipmap_options` give another key, as does a change of
/// any one value of the record: a setting of the clustering or the refinement,
/// or the format version.
#[test]
fn every_part_of_the_record_changes_the_key() {
    let (_dir, recon) = scene(SIZE);
    let index = some_index_key(&recon);
    let options = NEW_WORKSPACE_MIPMAP_OPTIONS;
    let mut keys = vec![
        ClusterPatchesKey::of(index, Some(&options)),
        ClusterPatchesKey::of(index, None),
    ];
    let mut other = |options: MipmapOptions| {
        keys.push(ClusterPatchesKey::of(index, Some(&options)));
    };
    other(MipmapOptions {
        jpeg_quality: 80,
        ..options
    });
    other(MipmapOptions {
        full_resolution_jpeg_quality: 80,
        ..options
    });
    other(MipmapOptions {
        gamma: Gamma::power(2.2).unwrap(),
        ..options
    });

    std::fs::remove_file(recon.sift_path_for_image(0).unwrap()).unwrap();
    keys.push(ClusterPatchesKey::of(
        some_index_key(&recon),
        Some(&options),
    ));

    let record = ClusterPatchesKey::record(index, Some(&options));
    let mut changed = 0;
    for pointer in ["/clustering", "/refinement", ""] {
        let names: Vec<String> = (record.pointer(pointer).unwrap().as_object().unwrap())
            .iter()
            .filter(|(_, value)| !value.is_object() || pointer == "/refinement")
            .map(|(name, _)| name.clone())
            .collect();
        for name in names {
            let mut record = record.clone();
            *record.pointer_mut(&format!("{pointer}/{name}")).unwrap() = "another".into();
            keys.push(ClusterPatchesKey::of_record(&record));
            changed += 1;
        }
    }
    assert_eq!(changed, 4 + 15 + 2);
    let each: std::collections::HashSet<_> = keys.iter().collect();
    assert_eq!(each.len(), keys.len(), "two of the keys are the same");
}

/// A build writes one file at its key's path, in a tagged cache directory, over
/// the index's images in the index's order, and says what it was made from. The
/// key finds it with its counts.
#[test]
fn a_build_writes_the_file_at_its_keys_path_over_the_index_s_images() {
    let (dir, recon) = scene(SIZE);
    let index = index_of(&recon);
    let built = build(&recon, &index).file;
    assert!(built.clusters > 0 && built.members >= 2 * built.clusters);
    assert_eq!(built.key, ClusterPatchesKey::of(index.key, None));
    let mut files = [format!("{}.matches", built.key), "CACHEDIR.TAG".to_string()];
    files.sort();
    assert_eq!(files_in(dir.path()).unwrap(), files);

    let data = sfmtool_matches_format::read_matches(&built.path).expect("a readable file");
    assert_eq!(
        data.image_names,
        ["cover.png", "frame_9.png", "frame_10.png"]
    );
    assert_eq!(data.metadata.workspace.relative_path, "..");
    let options = &data.metadata.matching_options;
    assert_eq!(options[INDEX_HASH_OPTION], index.forest.content_xxh128());
    assert_eq!(
        options[CLUSTER_PATCHES_KEY_OPTION],
        ClusterPatchesKey::record(index.key, None)
    );
    for (row, image) in [2, 1, 0].into_iter().enumerate() {
        let sift = recon.sift_path_for_image(image).unwrap();
        let (_, metadata, hashes) = sfmtool_sift_format::read_sift_metadata(&sift).unwrap();
        assert_eq!(data.feature_counts[row], metadata.feature_count);
        assert_eq!(data.image_dims.row(row).to_vec(), [SIZE.0, SIZE.1]);
        assert_eq!(
            Ok(data.sift_content_hashes[row]),
            sfmtool_archive_io::parse_hash_bytes(&hashes.content_xxh128)
        );
    }
    assert_eq!(data.metadata.cluster_count, Some(built.clusters as u32));

    let found = built.key.open_file(dir.path(), &Progress::none()).unwrap();
    assert_eq!(found, Some(built));
}

/// A renamed file, and one that states no record, are not what their name says:
/// each is taken as missing, with a warning that names it. A file that is no
/// archive is an error.
#[test]
fn a_file_that_is_not_what_its_name_says_is_not_used() {
    let (dir, recon) = scene(SIZE);
    let index = index_of(&recon);
    let built = build(&recon, &index).file;
    let other = ClusterPatchesKey::of(index.key, Some(&NEW_WORKSPACE_MIPMAP_OPTIONS));
    let path = other.file_path(dir.path());
    let warned_and_missing = || {
        let warnings = std::sync::Mutex::new(Vec::new());
        let sink = |event: Event<'_>| {
            if let Event::Message { text, .. } = event {
                warnings.lock().unwrap().push(text.to_string());
            }
        };
        assert_eq!(
            other.open_file(dir.path(), &Progress::to(&sink)).unwrap(),
            None
        );
        let warnings = warnings.into_inner().unwrap();
        assert_eq!(warnings.len(), 1);
        assert!(
            warnings[0].contains(&path.display().to_string()),
            "{warnings:?}"
        );
    };
    assert_eq!(
        other.open_file(dir.path(), &Progress::none()).unwrap(),
        None
    );
    std::fs::copy(&built.path, &path).unwrap();
    warned_and_missing();

    let mut data = sfmtool_matches_format::read_matches(&built.path).unwrap();
    let options = &mut data.metadata.matching_options;
    options.remove(CLUSTER_PATCHES_KEY_OPTION);
    sfmtool_matches_format::write_matches(&path, &data, 1).unwrap();
    warned_and_missing();

    // The record alone is not enough: the file holds no cluster patches.
    let record = ClusterPatchesKey::record(index.key, Some(&NEW_WORKSPACE_MIPMAP_OPTIONS));
    (data.metadata.matching_options).insert(CLUSTER_PATCHES_KEY_OPTION.into(), record);
    sfmtool_matches_format::write_matches(&path, &data, 1).unwrap();
    assert!(other
        .open_file(dir.path(), &Progress::none())
        .unwrap()
        .is_some());
    data.cluster_patches = None;
    data.metadata.has_cluster_patches = false;
    sfmtool_matches_format::write_matches(&path, &data, 1).unwrap();
    warned_and_missing();

    std::fs::write(&path, b"not an archive").unwrap();
    assert!(other.open_file(dir.path(), &Progress::none()).is_err());
}

/// The file holds what `sfm match --cluster` over the index and then `sfm
/// cluster-patches` write, array for array, with the photographs in core.
#[test]
fn the_file_holds_what_the_two_cli_steps_make_from_the_same_index() {
    let (_dir, recon) = scene(SIZE);
    assert_the_file_holds_what_the_two_cli_steps_make(&recon);
}

/// The same, with every photograph out of core: the build and `sfm
/// cluster-patches` read the same stored levels.
#[test]
fn the_file_holds_what_the_two_cli_steps_make_with_the_photographs_out_of_core() {
    // A side over 1536 px, in a workspace.
    let (dir, recon) = scene((1600, 90));
    std::fs::write(dir.path().join(WORKSPACE_FILE_NAME), r#"{"version": 2}"#).unwrap();
    assert_the_file_holds_what_the_two_cli_steps_make(&recon);
    let mut mipmaps = std::fs::read_dir(dir.path().join(MIPMAP_DIR_NAME)).unwrap();
    assert!(
        mipmaps.next().is_some(),
        "the photographs were read out of core"
    );
}

/// Build `recon`'s cluster patches and compare the file with what the two CLI
/// steps make.
///
/// The expectation is derived the way the two CLI steps derive it, not by
/// calling the build's own functions: the self-join and the clustering as the
/// `background_floor_clusters_kdf` binding ran them, the members' detections
/// read from the `.sift` files as `sfm match --cluster` reads them, the
/// photographs read through a photograph cache of their own from the paths the
/// file names, as `ImagePyramidSet.read` reads them for `sfm cluster-patches`,
/// and the refinement with the options `sfm cluster-patches` passes.
///
/// The photographs are read through the same kind of cache the build reads them
/// through, so this test cannot catch a difference in decoding or channel
/// order between the build and the command line. That `read_image_rgb`, the
/// decode of an in-core photograph, returns RGB is tested on the Python side,
/// in `tests/rust_bindings/fileio/test_read_image_rust_bindings.py`, and that
/// `ImagePyramidSet.read` gives the kernel the pixels of `read_image_rgb` in
/// `tests/rust_bindings/patches/test_image_pyramid_set_read_rust_bindings.py`.
fn assert_the_file_holds_what_the_two_cli_steps_make(recon: &SfmrReconstruction) {
    let index = index_of(recon);
    let built = build(recon, &index);
    let file = sfmtool_matches_format::read_matches(&built.file.path).expect("a readable file");

    // `sfm match --cluster`, over the index.
    let sift: Vec<_> = (file.image_names.iter())
        .map(|name| {
            let images = &recon.image_set.images;
            let image = images.iter().position(|image| image.name == *name).unwrap();
            let path = recon.sift_path_for_image(image).unwrap();
            let count = sfmtool_sift_format::read_sift_metadata(&path).unwrap().1;
            let count = count.feature_count as usize;
            sfmtool_sift_format::read_sift_partial(&path, count, &Progress::none()).unwrap()
        })
        .collect();
    let counts: Vec<u32> = sift
        .iter()
        .map(|data| data.metadata.feature_count)
        .collect();
    let mut starts = vec![0u32];
    for count in &counts {
        starts.push(starts.last().unwrap() + count);
    }
    let (indexes, distances_sq) = (index.forest)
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
    let neighbors = NeighborTable {
        indexes,
        distances_sq,
        width: 11,
    };
    let clusters = background_floor_clusters_from_neighbors(
        index.forest.len(),
        &starts,
        &params,
        &neighbors,
        &Progress::none(),
    )
    .unwrap();
    let members = clusters.member_images.len();
    let mut detected_positions = Array2::<f32>::zeros((members, 2));
    let mut detected_shapes = Array3::<f32>::zeros((members, 2, 2));
    let member_rows = clusters.member_images.iter().zip(&clusters.member_features);
    for (k, (&image, &feature)) in member_rows.enumerate() {
        let (data, row) = (&sift[image as usize], feature as usize);
        for r in 0..2 {
            detected_positions[[k, r]] = data.positions_xy[[row, r]];
            for c in 0..2 {
                detected_shapes[[k, r, c]] = data.affine_shapes[[row, r, c]];
            }
        }
    }
    let got = file.clusters.as_ref().expect("clusters");
    assert!(members > 0, "test setup");
    assert_eq!(got.cluster_starts, clusters.cluster_starts);
    assert_eq!(got.member_images, clusters.member_images);
    assert_eq!(got.member_features, clusters.member_features);
    assert_eq!(file.feature_counts.to_vec(), counts);

    // `sfm cluster-patches`: the photographs through a cache of its own, the
    // detections at their rows, one refinement call.
    let paths: Vec<_> = (file.image_names.iter())
        .map(|name| recon.workspace_dir.join(name))
        .collect();
    let paths: Vec<&Path> = paths.iter().map(|path| path.as_path()).collect();
    let (found, _) = photographs().get_many(&paths, &Progress::none()).unwrap();
    let pictures: Vec<TiledPhotograph> = found
        .into_iter()
        .map(|photograph| Arc::unwrap_or_clone(photograph.expect("readable")))
        .collect();
    let features: Vec<FeatureGeometry<'_>> = (sift.iter())
        .map(|data| FeatureGeometry {
            positions_xy: ArrayView2::from(&data.positions_xy),
            affine_shapes: ArrayView3::from(&data.affine_shapes),
        })
        .collect();
    let result = refine_cluster_patches(
        &pictures,
        &RegionPool::for_kernel_call(),
        &features,
        clusters.cluster_starts.as_slice().unwrap(),
        clusters.member_images.as_slice().unwrap(),
        clusters.member_features.as_slice().unwrap(),
        &ClusterRefineParams {
            radius: 12.0 / 2.0,
            ..ClusterRefineParams::default()
        },
        &Progress::none(),
    )
    .expect("photographs in memory read");
    let consistency = warp_consistency_residuals(
        clusters.cluster_starts.as_slice().unwrap(),
        clusters.member_images.as_slice().unwrap(),
        &result.member_status,
        &result.reference_members,
        result.member_affine_shapes.view(),
        sift.len(),
    );

    // The comparison reads pixels: some member was fitted to its reference.
    assert!(
        result.member_status.contains(&MemberStatus::Kept),
        "no member was kept: {:?}",
        result.member_status
    );
    let not_evaluated = |status: &&MemberStatus| **status == MemberStatus::NotEvaluated;
    let not_evaluated = result.member_status.iter().filter(not_evaluated).count();
    assert_eq!(built.not_evaluated, not_evaluated);
    assert_eq!(built.elongated, result.elongated_members);
    let patches = file.cluster_patches.as_ref().expect("cluster patches");
    assert_eq!(patches.reference_members.to_vec(), result.reference_members);
    let status: Vec<u8> = result.member_status.iter().map(|&s| s as u8).collect();
    assert_eq!(patches.member_status.to_vec(), status);
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for (stored, wanted) in [
        (&patches.member_zncc, &result.member_zncc),
        (&patches.member_shift_px, &result.member_shift_px),
        (&patches.member_consistency_residual, &consistency),
    ] {
        assert_eq!(bits(&stored.to_vec()), bits(wanted));
    }
    // The clusters' geometry is the refinement's where the cascade measured
    // the member, and the detection everywhere else.
    let positions = got.member_positions.as_ref().expect("positions");
    let shapes = got.member_affine_shapes.as_ref().expect("shapes");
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
    let defaults = ClusterRefineParams::default();
    assert_eq!(
        patches.refine_options,
        serde_json::json!({
            "patch_size": 12.0,
            "resolution": 25,
            "min_zncc": 0.85,
            "max_shift_scales": 2.0,
            "max_member_zncc_self_similarity_radius": 2.5,
            "regate_at_refined_shape": defaults.regate_at_refined_shape,
            "max_capped_cells": defaults.max_capped_cells,
            "rotation_starts": defaults.rotation_starts,
        })
    );
}

/// The error of a build that fails, which wrote no file.
#[track_caller]
fn failure(recon: &SfmrReconstruction, index: &FoundSiftIndex) -> BuildClusterPatchesError {
    let error = build_cluster_patches(recon, index, &photographs(), &Progress::none())
        .expect_err("the build fails");
    let files = files_in(&recon.workspace_dir).unwrap_or_default();
    assert!(files.iter().all(|name| name == "CACHEDIR.TAG"), "{files:?}");
    error
}

/// A failed read of the index, whose own message names the file, is an error
/// that names it once and says what is wrong.
#[test]
fn a_failed_read_of_the_index_names_it_once() {
    let (_dir, recon) = scene(SIZE);
    let index = index_of(&recon);
    let named = index.path.display().to_string();
    let damaged = || KdfError::Integrity("a block is damaged".into());
    let missing = || KdfError::Io(std::io::Error::other("a block is damaged"));
    for error in [
        damaged(),
        damaged().in_file(&index.path),
        missing().in_file(&index.path),
    ] {
        let text = index_read_error(&index, error).to_string();
        assert_eq!(text.matches(&named).count(), 1, "{text}");
        assert!(text.contains("a block is damaged"), "{text}");
    }
}

/// An index of features that the `.sift` files no longer hold, or of an image
/// the reconstruction does not have, is refused by name.
#[test]
fn an_index_of_other_features_is_refused() {
    let (_dir, recon) = scene(SIZE);
    let index = index_of(&recon);
    let problem = |recon: &SfmrReconstruction| match failure(recon, &index) {
        BuildClusterPatchesError::Index { path, problem } => {
            assert_eq!(path, index.path);
            problem
        }
        other => panic!("{other}"),
    };
    let mut fewer = recon.clone();
    fewer.image_set.images.remove(2);
    assert!(problem(&fewer).contains("an image that the reconstruction does not have"));

    // The features of another photograph, in this image's file.
    std::fs::copy(
        recon.sift_path_for_image(1).unwrap(),
        recon.sift_path_for_image(0).unwrap(),
    )
    .unwrap();
    assert!(problem(&recon).contains("frame_10.png.sift"));
}

#[test]
fn what_cannot_be_read_or_written_is_an_error_that_names_it() {
    let (dir, recon) = scene(SIZE);
    let index = index_of(&recon);

    let photograph = dir.path().join("cover.png");
    let bytes = std::fs::read(&photograph).unwrap();
    std::fs::remove_file(&photograph).unwrap();
    let missing = BuildClusterPatchesError::Photograph(GetError::NotFound(photograph.clone()));
    assert_eq!(failure(&recon, &index), missing);
    std::fs::write(&photograph, bytes).unwrap();

    let workspace_file = dir.path().join(WORKSPACE_FILE_NAME);
    std::fs::write(&workspace_file, r#"{"version": 2, "mipmap_options": 3}"#).unwrap();
    assert!(matches!(
        failure(&recon, &index),
        BuildClusterPatchesError::MipmapOptions(_)
    ));
    std::fs::remove_file(&workspace_file).unwrap();

    let sift = recon.sift_path_for_image(0).unwrap();
    let bytes = std::fs::read(&sift).unwrap();
    std::fs::write(&sift, b"not a .sift file").unwrap();
    let text = failure(&recon, &index).to_string();
    assert_eq!(text.matches(&*sift.to_string_lossy()).count(), 1, "{text}");
    std::fs::write(&sift, bytes).unwrap();

    // A file where the directory has to go stands for a workspace that cannot
    // be written, since a test cannot count on permissions.
    let in_the_way = dir.path().join(CLUSTER_PATCHES_DIR_NAME);
    std::fs::write(&in_the_way, b"").unwrap();
    match failure(&recon, &index) {
        BuildClusterPatchesError::Write { path, .. } => assert_eq!(path, in_the_way),
        other => panic!("{other}"),
    }
}

/// Cancelled as each phase starts, a build leaves the file that was there and
/// nothing beside it. With none there it leaves none.
#[test]
fn a_cancelled_build_leaves_no_partial_file_and_keeps_the_file() {
    let (dir, recon) = scene(SIZE);
    let index = index_of(&recon);
    let cancelled_in = |phase_name: &str| {
        let flag = AtomicBool::new(false);
        let sink = |event: Event<'_>| {
            if matches!(event, Event::Enter { phase, .. } if phase == phase_name) {
                flag.store(true, Ordering::SeqCst);
            }
        };
        let progress = Progress::to(&sink).cancelled_by(&flag);
        let error = build_cluster_patches(&recon, &index, &photographs(), &progress)
            .expect_err("the build is cancelled");
        assert_eq!(error, BuildClusterPatchesError::Cancelled, "{phase_name}");
    };
    let phases = [
        "count features",
        "cluster features",
        "read photographs",
        "refine patches",
    ];
    phases.iter().for_each(|phase| cancelled_in(phase));
    assert_eq!(files_in(dir.path()), None);

    let built = build(&recon, &index).file;
    let (files, bytes) = (files_in(dir.path()), std::fs::read(&built.path).unwrap());
    phases.iter().for_each(|phase| cancelled_in(phase));
    assert_eq!(files_in(dir.path()), files);
    assert_eq!(std::fs::read(&built.path).unwrap(), bytes);
}
