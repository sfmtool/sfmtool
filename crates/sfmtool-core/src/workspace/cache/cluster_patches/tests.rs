// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The cluster patches a workspace cache finds, loads and builds: which
//! reconstructions and which changes of the workspace find a file, what is read
//! again, and what a request builds and leaves.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use super::super::{
    WorkspaceCacheOptions, WorkspaceCacheStats, BUILD_SIFT_FEATURES_PHASE, BUILD_SIFT_INDEX_PHASE,
};
use super::*;
use crate::bench::cluster_patches::tests::{index_of, scene};
use crate::bench::{build_cluster_patches, SIFT_INDEX_DIR_NAME};
use crate::camera::image::{Gamma, ImageU8};
use crate::camera::{PhotographCache, PhotographCacheOptions, TiledPhotograph};
use crate::progress::{Event, Level};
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
    match cache.read_cluster_patches(recon, &Progress::none()) {
        Ok(Ok(data)) => data,
        Ok(Err(absent)) => panic!("no cluster patches: {absent:?}"),
        Err(error) => panic!("{error}"),
    }
}

#[track_caller]
fn build(cache: &WorkspaceCache, recon: &SfmrReconstruction) -> FoundClusterPatches {
    let index = index_of(recon);
    let built = build_cluster_patches(recon, &index, cache.photographs(), &Progress::none());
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
    let sift = recon.sift_path_for_image(3).unwrap();
    std::fs::copy(recon.sift_path_for_image(0).unwrap(), &sift).unwrap();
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
        std::fs::remove_file(recon.sift_path_for_image(image).unwrap()).unwrap();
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
    match cache.read_cluster_patches(&recon, &Progress::none()) {
        Err(error @ WorkspaceCacheError::ClusterPatches { .. }) => {
            let text = error.to_string();
            let named = built.path.display().to_string();
            assert_eq!(text.matches(&named).count(), 1, "{text}");
        }
        _ => panic!("a damaged file is an error"),
    }
    std::fs::remove_file(&built.path).unwrap();
    let gone = cache
        .read_cluster_patches(&recon, &Progress::none())
        .unwrap();
    assert_eq!(gone.err(), Some(SiftIndexAbsent::NotBuilt));
}

/// A read builds nothing where the file is missing, though the cache builds what
/// its requests miss.
#[test]
fn a_read_of_missing_cluster_patches_writes_nothing() {
    let (dir, recon) = scene(SIZE);
    let cache = cache_of(&recon);
    index_of(&recon);
    let answer = cache.read_cluster_patches(&recon, &Progress::none());
    assert_eq!(answer.unwrap().err(), Some(SiftIndexAbsent::NotBuilt));
    assert!(!dir.path().join(CLUSTER_PATCHES_DIR_NAME).exists());
}

/// What a request reported: the phases at its top, the statuses and the warnings.
#[derive(Debug, Default)]
struct Reported {
    phases: Vec<String>,
    statuses: Vec<String>,
    warnings: Vec<String>,
}

type Answer = Result<Result<Arc<MatchesData>, SiftIndexAbsent>, WorkspaceCacheError>;

/// Ask for the cluster patches, cancelling as the phase `cancel_at` opens, at any
/// depth.
fn request_cancelled_at(
    cache: &WorkspaceCache,
    recon: &SfmrReconstruction,
    cancel_at: Option<&str>,
) -> (Answer, Reported) {
    let (reported, flag) = (Mutex::new(Reported::default()), AtomicBool::new(false));
    let sink = |event: Event<'_>| {
        let mut reported = lock(&reported);
        match event {
            Event::Enter { phase, depth } => {
                if Some(phase) == cancel_at {
                    flag.store(true, Ordering::SeqCst);
                }
                if depth == 0 {
                    reported.phases.push(phase.to_owned());
                }
            }
            Event::Status { text } => reported.statuses.push(text.to_owned()),
            Event::Message {
                level: Level::Warn,
                text,
                ..
            } => reported.warnings.push(text.to_owned()),
            _ => {}
        }
    };
    let answer = cache.cluster_patches(recon, &Progress::to(&sink).cancelled_by(&flag));
    (answer, reported.into_inner().unwrap())
}

fn request(cache: &WorkspaceCache, recon: &SfmrReconstruction) -> (Answer, Reported) {
    request_cancelled_at(cache, recon, None)
}

/// The files of the workspace that a cache builds, each with its state: the
/// `.sift` files, the indexes and the cluster patches.
fn cached_files(recon: &SfmrReconstruction) -> [Vec<Stamp>; 3] {
    let in_directory = |name: &str, extension: &str| {
        let entries = std::fs::read_dir(recon.workspace_dir.join(name));
        (entries.into_iter().flatten())
            .map(|entry| entry.unwrap().path())
            .filter(|path| path.extension().is_some_and(|e| e == extension))
            .map(|path| stamp(&path))
            .collect()
    };
    let sift = (0..recon.image_set.images.len())
        .map(|image| stamp(&recon.sift_path_for_image(image).unwrap()))
        .filter(Option::is_some);
    [
        sift.collect(),
        in_directory(SIFT_INDEX_DIR_NAME, "kdf"),
        in_directory(CLUSTER_PATCHES_DIR_NAME, "matches"),
    ]
}

fn remove_files(recon: &SfmrReconstruction, directory: &str) {
    std::fs::remove_dir_all(recon.workspace_dir.join(directory)).unwrap();
}

/// A request builds the features, the index and the cluster patches that are
/// missing, in that order, and nothing that is there. Where the cluster patches are
/// there, a missing index is not built.
#[test]
fn a_request_builds_what_is_missing_and_nothing_else() {
    let (_dir, recon) = scene(SIZE);
    let cache = cache_of(&recon);
    let would = |expected: bool| {
        let builds = cache.would_build_cluster_patches(&recon, &Progress::none());
        assert_eq!(builds, expected);
    };
    let counts = || cached_files(&recon).map(|files| files.len());

    // The fixture has the features of three of its four images.
    assert_eq!(counts(), [3, 0, 0]);
    would(true);
    let (answer, reported) = request(&cache, &recon);
    let data = answer.unwrap().expect("built");
    assert_eq!(data.image_names.len(), 4);
    let find = FIND_CLUSTER_PATCHES_PHASE;
    let (index, patches) = (BUILD_SIFT_INDEX_PHASE, BUILD_CLUSTER_PATCHES_PHASE);
    assert_eq!(
        reported.phases,
        [find, BUILD_SIFT_FEATURES_PHASE, index, patches]
    );
    let building = "Building the cluster patches of 4 images".to_owned();
    assert!(reported.statuses.contains(&building), "{reported:?}");
    assert_eq!(reported.statuses.last().unwrap(), "");
    assert_eq!(reported.warnings, [""; 0]);
    assert_eq!(counts(), [4, 1, 1]);

    would(false);
    let before = cached_files(&recon);
    let (answer, reported) = request(&cache, &recon);
    assert!(Arc::ptr_eq(&data, &answer.unwrap().unwrap()));
    assert_eq!(reported.phases, [find]);
    assert_eq!(reported.statuses, [""; 0]);
    assert_eq!(cached_files(&recon), before);

    remove_files(&recon, SIFT_INDEX_DIR_NAME);
    would(false);
    let (answer, reported) = request(&cache, &recon);
    assert!(Arc::ptr_eq(&data, &answer.unwrap().unwrap()));
    assert_eq!((reported.phases, counts()), (vec![find.into()], [4, 0, 1]));

    remove_files(&recon, CLUSTER_PATCHES_DIR_NAME);
    would(true);
    let (answer, reported) = request(&cache, &recon);
    answer.unwrap().expect("built");
    assert_eq!(reported.phases, [find, index, patches]);

    remove_files(&recon, CLUSTER_PATCHES_DIR_NAME);
    let (answer, reported) = request(&cache, &recon);
    answer.unwrap().expect("built");
    assert_eq!(reported.phases, [find, patches]);
    assert_eq!(counts(), [4, 1, 1]);

    // With no features there is no key to look by, and features to extract.
    for image in 0..recon.image_set.images.len() {
        std::fs::remove_file(recon.sift_path_for_image(image).unwrap()).unwrap();
    }
    would(true);
}

/// A cache that may not build writes nothing, says why, and would not build.
#[test]
fn a_request_of_a_cache_that_may_not_build_writes_nothing() {
    let (_dir, recon) = scene(SIZE);
    let options = WorkspaceCacheOptions {
        build_missing: false,
        ..WorkspaceCacheOptions::default()
    };
    let photographs = Arc::new(PhotographCache::new(PhotographCacheOptions::default()));
    let cache = WorkspaceCache::new(&recon.workspace_dir, photographs, options);
    let (answer, reported) = request(&cache, &recon);
    assert_eq!(answer.unwrap().err(), Some(SiftIndexAbsent::NotBuilt));
    assert_eq!(reported.phases, [FIND_CLUSTER_PATCHES_PHASE]);
    assert!(!cache.would_build_cluster_patches(&recon, &Progress::none()));
    assert_eq!(cached_files(&recon).map(|files| files.len()), [3, 0, 0]);
}

/// A cancelled request keeps the files that were finished and leaves no partial
/// one, and the next builds the rest alone.
#[test]
fn a_cancelled_request_keeps_the_files_it_finished() {
    let (_dir, recon) = scene(SIZE);
    let cache = cache_of(&recon);
    let every_file = |directory: &str| {
        let entries = std::fs::read_dir(recon.workspace_dir.join(directory));
        entries.map_or(0, Iterator::count)
    };
    for (cancel_at, kept) in [
        (BUILD_SIFT_FEATURES_PHASE, [3, 0, 0]),
        ("build forest", [4, 0, 0]),
        ("cluster features", [4, 1, 0]),
        ("refine patches", [4, 1, 0]),
    ] {
        let (answer, _) = request_cancelled_at(&cache, &recon, Some(cancel_at));
        let error = answer.expect_err(cancel_at);
        assert_eq!(error, WorkspaceCacheError::Cancelled, "{cancel_at}");
        let files = cached_files(&recon).map(|files| files.len());
        assert_eq!(files, kept, "{cancel_at}");
        assert_eq!(every_file(CLUSTER_PATCHES_DIR_NAME), 0, "{cancel_at}");
    }
    let (answer, reported) = request(&cache, &recon);
    answer.unwrap().expect("built");
    let phases = [FIND_CLUSTER_PATCHES_PHASE, BUILD_CLUSTER_PATCHES_PHASE];
    assert_eq!(reported.phases, phases);
}

/// Where only the file of the cluster patches cannot be written, a request answers
/// those it made; where the index cannot be, there are none. Each is warned of. A
/// file in the place of a directory stands for a workspace that cannot be written.
#[test]
fn a_request_in_a_workspace_that_cannot_be_written_warns() {
    let (dir, recon) = scene(SIZE);
    let cache = cache_of(&recon);
    let in_the_way = |name: &str| std::fs::write(dir.path().join(name), b"").unwrap();
    let one_warning = |reported: &Reported, says: &str| {
        let [warning] = &reported.warnings[..] else {
            panic!("{reported:?}");
        };
        assert!(warning.contains(says), "{warning}");
    };
    in_the_way(SIFT_INDEX_DIR_NAME);
    let (answer, reported) = request(&cache, &recon);
    assert_eq!(answer.unwrap().err(), Some(SiftIndexAbsent::NotWritable));
    one_warning(&reported, SIFT_INDEX_DIR_NAME);

    std::fs::remove_file(dir.path().join(SIFT_INDEX_DIR_NAME)).unwrap();
    in_the_way(CLUSTER_PATCHES_DIR_NAME);
    let (answer, reported) = request(&cache, &recon);
    let made = answer.unwrap().expect("made");
    one_warning(&reported, CLUSTER_PATCHES_DIR_NAME);
    assert_eq!(cache.stats().loaded_cluster_patches, 0);

    std::fs::remove_file(dir.path().join(CLUSTER_PATCHES_DIR_NAME)).unwrap();
    let read = request(&cache, &recon).0.unwrap().expect("built");
    let status = |data: &MatchesData| data.cluster_patches.as_ref().unwrap().member_status.clone();
    let positions = |data: &MatchesData| data.clusters.as_ref().unwrap().member_positions.clone();
    assert!(!status(&made).is_empty());
    assert_eq!(status(&made), status(&read));
    assert_eq!(positions(&made), positions(&read));
}

/// The range a caller is left with, and that a bar that reaches its end is whole,
/// whichever builds the request makes.
#[test]
fn a_build_of_cluster_patches_takes_most_of_the_bar_and_a_find_none() {
    let (_dir, recon) = scene(SIZE);
    let cache = cache_of(&recon);
    let left_at = || {
        let fraction = Mutex::new(0.0);
        let sink = |event: Event<'_>| {
            if let Event::Fraction { of_whole } = event {
                *lock(&fraction) = of_whole;
            }
        };
        let progress = Progress::to(&sink);
        let answer = cache.cluster_patches_and_rest(&recon, &progress);
        let (answer, rest) = answer.unwrap();
        assert!(answer.is_ok());
        let built_to = *lock(&fraction);
        rest.set_fraction(0.0);
        let start = *lock(&fraction);
        rest.set_fraction(1.0);
        assert_eq!(*lock(&fraction), 1.0);
        (built_to, start)
    };
    assert_eq!(left_at(), (BUILD_SHARE, BUILD_SHARE));
    assert_eq!(left_at(), (0.0, 0.0));
    remove_files(&recon, CLUSTER_PATCHES_DIR_NAME);
    assert_eq!(left_at(), (BUILD_SHARE, BUILD_SHARE));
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

    let mut elsewhere = recon.clone();
    let other = tempfile::tempdir().unwrap();
    elsewhere.workspace_dir = other.path().to_path_buf();
    let look = cache.look_for_cluster_patches(&elsewhere, &Progress::none());
    assert!(matches!(
        look.found,
        Err(WorkspaceCacheError::OtherWorkspace { .. })
    ));
}
