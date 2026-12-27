// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The cluster patches a workspace cache finds, loads and builds: which
//! reconstructions and which changes of the workspace find a file, and what is
//! read again.

use std::path::Path;
use std::sync::Mutex;

use super::super::{WorkspaceCacheOptions, WorkspaceCacheStats};
use super::*;
use crate::bench::cluster_patches::tests::{index_of, scene};
use crate::camera::image::{Gamma, ImageU8};
use crate::camera::{PhotographCache, PhotographCacheOptions, TiledPhotograph};
use crate::progress::Event;
use crate::workspace::WORKSPACE_FILE_NAME;

const SIZE: (u32, u32) = (120, 90);

fn cache_of(recon: &SfmrReconstruction) -> WorkspaceCache {
    let photographs = Arc::new(PhotographCache::new(PhotographCacheOptions::default()));
    WorkspaceCache::new(
        &recon.workspace_dir,
        photographs,
        WorkspaceCacheOptions::default(),
    )
}

type Found = Result<FoundClusterPatches, SiftIndexAbsent>;

#[track_caller]
fn look(cache: &WorkspaceCache, recon: &SfmrReconstruction) -> Found {
    let look = cache.look_for_cluster_patches(recon, &Progress::none());
    look.found.unwrap_or_else(|e| panic!("{e}"))
}

#[track_caller]
fn load(cache: &WorkspaceCache, recon: &SfmrReconstruction) -> Arc<MatchesData> {
    match cache.cluster_patches(recon, &Progress::none()) {
        Ok(Ok(data)) => data,
        Ok(Err(absent)) => panic!("no cluster patches: {absent:?}"),
        Err(error) => panic!("{error}"),
    }
}

#[track_caller]
fn build(cache: &WorkspaceCache, recon: &SfmrReconstruction) -> FoundClusterPatches {
    let index = cache.build_sift_index(recon, &Progress::none()).unwrap();
    let built = cache.build_cluster_patches(recon, &index, &Progress::none());
    built.unwrap_or_else(|e| panic!("{e}")).file
}

/// A built file is found by every state of the reconstruction with the same
/// features, a restarted session's cache included, and also where the index it
/// was made from is gone. A file beside a `.sfmr` is no cluster patches of the
/// workspace.
#[test]
fn the_file_is_found_by_the_features_and_by_nothing_else_of_the_reconstruction() {
    let (dir, recon) = scene(SIZE);
    let cache = cache_of(&recon);
    let beside = dir.path().join("scene-cluster-patches.matches");
    std::fs::write(&beside, b"an old file").unwrap();
    assert_eq!(look(&cache, &recon), Err(SiftIndexAbsent::NotBuilt));

    let built = build(&cache, &recon);
    let found = |recon: &SfmrReconstruction| look(&cache, recon);
    assert_eq!(found(&recon).as_ref(), Ok(&built));
    let mut edited = recon.clone();
    edited.image_set.images.reverse();
    edited.image_set.images[0].translation_xyz.x += 1.0;
    edited.metadata.workspace.absolute_path = "/moved".into();
    assert_eq!(found(&edited).as_ref(), Ok(&built));
    for entry in std::fs::read_dir(dir.path().join(".sfm-sift-indexes")).unwrap() {
        std::fs::remove_file(entry.unwrap().path()).unwrap();
    }
    assert_eq!(look(&cache_of(&recon), &recon).as_ref(), Ok(&built));
    assert_eq!(std::fs::read(&beside).unwrap(), b"an old file");

    // An image less, or the same images with one that has features now.
    let mut fewer = recon.clone();
    fewer.image_set.images.remove(0);
    assert_eq!(found(&fewer), Err(SiftIndexAbsent::NotBuilt));
    let sift = recon.sift_path_for_image(3);
    std::fs::copy(recon.sift_path_for_image(0), &sift).unwrap();
    assert_eq!(found(&recon), Err(SiftIndexAbsent::NotBuilt));
    std::fs::remove_file(sift).unwrap();
    assert_eq!(found(&recon).as_ref(), Ok(&built));

    // Other `mipmap_options`, which the refinement's levels depend on.
    let workspace_file = dir.path().join(WORKSPACE_FILE_NAME);
    std::fs::write(&workspace_file, r#"{"version": 2}"#).unwrap();
    assert_eq!(found(&recon), Err(SiftIndexAbsent::NotBuilt));
    std::fs::write(&workspace_file, r#"{"version": 2, "mipmap_options": 3}"#).unwrap();
    let error = cache.look_for_cluster_patches(&recon, &Progress::none());
    assert!(matches!(
        error.found,
        Err(WorkspaceCacheError::MipmapOptions(_))
    ));
    std::fs::remove_file(workspace_file).unwrap();
    assert_eq!(found(&recon), Ok(built));

    for image in 0..3 {
        std::fs::remove_file(recon.sift_path_for_image(image)).unwrap();
    }
    assert_eq!(found(&recon), Err(SiftIndexAbsent::NoFeatures));
}

/// A loaded file is shared until it is written again, and one that is gone is
/// not answered from memory. The cache keeps as many as its options say.
#[test]
fn a_loaded_file_is_shared_until_the_file_changes() {
    let (_dir, recon) = scene(SIZE);
    let cache = cache_of(&recon);
    let look = cache.look_for_cluster_patches(&recon, &Progress::none());
    assert!(!look.file_moved());
    let built = build(&cache, &recon);
    assert!(look.file_moved());

    let first = load(&cache, &recon);
    assert_eq!(first.metadata.cluster_count, Some(built.clusters as u32));
    assert!(first.cluster_patches.is_some());
    assert!(Arc::ptr_eq(&first, &load(&cache, &recon)));
    let loaded = |cache: &WorkspaceCache| {
        let WorkspaceCacheStats {
            loaded_cluster_patches,
            ..
        } = cache.stats();
        loaded_cluster_patches
    };
    assert_eq!(loaded(&cache), 1);

    // Another set of images takes its place.
    let mut fewer = recon.clone();
    fewer.image_set.images.remove(0);
    build(&cache, &fewer);
    assert_eq!(load(&cache, &fewer).image_names.len(), 2);
    assert_eq!(loaded(&cache), 1);
    let again = load(&cache, &recon);
    assert!(!Arc::ptr_eq(&first, &again), "it was read again");

    // Written again, at a time of its own.
    let look = cache.look_for_cluster_patches(&recon, &Progress::none());
    assert!(!look.file_moved());
    let file = std::fs::File::options()
        .write(true)
        .open(&built.path)
        .unwrap();
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(60);
    file.set_modified(later).unwrap();
    drop(file);
    assert!(look.file_moved());
    assert!(!Arc::ptr_eq(&again, &load(&cache, &recon)));

    std::fs::write(&built.path, b"not an archive").unwrap();
    match cache.cluster_patches(&recon, &Progress::none()) {
        Err(WorkspaceCacheError::ClusterPatches { path, .. }) => assert_eq!(path, built.path),
        _ => panic!("a damaged file is an error"),
    }
    std::fs::remove_file(&built.path).unwrap();
    let gone = cache.cluster_patches(&recon, &Progress::none()).unwrap();
    assert_eq!(gone.err(), Some(SiftIndexAbsent::NotBuilt));
}

/// A request builds nothing where the file is missing, though the cache builds
/// a missing index.
#[test]
fn a_request_for_missing_cluster_patches_writes_nothing() {
    let (dir, recon) = scene(SIZE);
    let cache = cache_of(&recon);
    index_of(&recon);
    let answer = cache.cluster_patches(&recon, &Progress::none()).unwrap();
    assert_eq!(answer.err(), Some(SiftIndexAbsent::NotBuilt));
    assert!(!dir.path().join(CLUSTER_PATCHES_DIR_NAME).exists());
}

/// A file with a name that is not its own is warned of by the first look, and
/// not by the next until it changes.
#[test]
fn a_misnamed_file_is_warned_of_once() {
    let (dir, recon) = scene(SIZE);
    let cache = cache_of(&recon);
    let built = build(&cache, &recon);
    let mut fewer = recon.clone();
    fewer.image_set.images.remove(0);
    let other = build(&cache, &fewer);
    std::fs::copy(&other.path, &built.path).unwrap();
    let warnings = Mutex::new(0);
    let sink = |event: Event<'_>| {
        if matches!(event, Event::Message { .. }) {
            *lock(&warnings) += 1;
        }
    };
    for _ in 0..2 {
        let look = cache.look_for_cluster_patches(&recon, &Progress::to(&sink));
        assert_eq!(look.found, Ok(Err(SiftIndexAbsent::NotBuilt)));
    }
    assert_eq!(*lock(&warnings), 1);
    let names = |path: &Path| std::fs::read_dir(path).unwrap().count();
    assert_eq!(names(&dir.path().join(CLUSTER_PATCHES_DIR_NAME)), 3);
}

/// A cache that was given its photographs finds the file and builds none.
#[test]
fn a_cache_of_supplied_photographs_finds_the_file_and_builds_none() {
    let (_dir, recon) = scene(SIZE);
    let built = build(&cache_of(&recon), &recon);
    let photographs = (recon.image_set.images.iter())
        .map(|_| {
            let image = ImageU8::new(1, 1, 3, vec![0; 3]).unwrap();
            TiledPhotograph::from_image(image, Gamma::SRGB)
        })
        .collect();
    let cache = WorkspaceCache::with_photographs(&recon.workspace_dir, photographs);
    assert_eq!(look(&cache, &recon).as_ref(), Ok(&built));
    let refused = cache.build_cluster_patches(&recon, &index_of(&recon), &Progress::none());
    assert_eq!(refused, Err(WorkspaceCacheError::BuildsNothing));

    let mut elsewhere = recon.clone();
    let other = tempfile::tempdir().unwrap();
    elsewhere.workspace_dir = other.path().to_path_buf();
    let look = cache.look_for_cluster_patches(&elsewhere, &Progress::none());
    assert!(matches!(
        look.found,
        Err(WorkspaceCacheError::OtherWorkspace { .. })
    ));
}
