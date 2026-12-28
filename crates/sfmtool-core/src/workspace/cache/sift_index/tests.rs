// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The SIFT index a workspace cache answers: what a request builds and what it
//! leaves, how two requests share one build, and what is kept open.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Barrier};

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use tempfile::TempDir;

use super::super::{WorkspaceCacheOptions, SWITCH_SIFT_EXTRACTION};
use super::*;
use crate::camera::image::{Gamma, ImageU8};
use crate::camera::{GetError, PhotographCache, PhotographCacheOptions, TiledPhotograph};
use crate::progress::{Event, Level};

/// The size of the fixture's photographs: small, so that a test that extracts
/// features takes hundredths of a second for each.
const SIZE: (u32, u32) = (96, 72);

/// How long a test whose requests wait for each other may take before it is
/// taken to hang, far above the second it needs.
const HANG: Duration = Duration::from_secs(120);

/// Run `test`, which waits for another request or for a cancel, on a thread of
/// its own, so that a wait that never ends is a failure.
fn ends(test: impl FnOnce() + Send + 'static) {
    let (done, ended) = mpsc::channel();
    let running = std::thread::spawn(move || {
        test();
        let _ = done.send(());
    });
    if ended.recv_timeout(HANG) == Err(mpsc::RecvTimeoutError::Timeout) {
        panic!("a request still waits after {HANG:?}");
    }
    if let Err(panicked) = running.join() {
        std::panic::resume_unwind(panicked);
    }
}

/// A reconstruction of `count` images that records the `sfmtool` feature tool,
/// its photographs written in a directory of its own, which is its workspace.
/// Each photograph is noise of its own, so it has features of its own.
fn scene(count: usize) -> (TempDir, SfmrReconstruction) {
    let dir = tempfile::tempdir().unwrap();
    let mut recon = SfmrReconstruction::demo(8);
    recon.workspace_dir = dir.path().to_path_buf();
    recon.image_set.images.truncate(count);
    let defaults = BuildSiftFilesOptions::sfmtool_defaults();
    let contents = &mut recon.metadata.workspace.contents;
    contents.feature_tool = SFMTOOL_FEATURE_TOOL.into();
    contents.feature_options = defaults.feature_options;
    contents.feature_prefix_dir = "features/sift-sfmtool-test".into();
    for (i, image) in recon.image_set.images.iter_mut().enumerate() {
        image.name = format!("image_{i}.png");
        let mut rng = StdRng::seed_from_u64(i as u64);
        // Blocks of 6 pixels, which the detector finds blobs in.
        let blocks: Vec<u8> = (0..16 * 12).map(|_| rng.random_range(0..=255)).collect();
        image::RgbImage::from_fn(SIZE.0, SIZE.1, |x, y| {
            image::Rgb([blocks[(y / 6 * 16 + x / 6) as usize]; 3])
        })
        .save(dir.path().join(&image.name))
        .unwrap();
    }
    (dir, recon)
}

fn cache_with(recon: &SfmrReconstruction, options: WorkspaceCacheOptions) -> WorkspaceCache {
    let photographs = Arc::new(PhotographCache::new(PhotographCacheOptions::default()));
    WorkspaceCache::new(&recon.workspace_dir, photographs, options)
}

fn cache_of(recon: &SfmrReconstruction) -> WorkspaceCache {
    cache_with(recon, WorkspaceCacheOptions::default())
}

/// Every file of the workspace but the photographs, by its path from the root,
/// and its state.
fn written(recon: &SfmrReconstruction) -> Vec<(String, Stamp)> {
    fn walk(root: &Path, dir: &Path, files: &mut Vec<(String, Stamp)>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, files);
            } else if path.extension().is_none_or(|e| e != "png") {
                let name = path.strip_prefix(root).unwrap().to_string_lossy();
                files.push((name.replace('\\', "/"), stamp(&path)));
            }
        }
    }
    let mut files = Vec::new();
    walk(&recon.workspace_dir, &recon.workspace_dir, &mut files);
    files.sort();
    files
}

/// The names of the `.sift` files in the workspace, and how many indexes.
fn features_and_indexes(recon: &SfmrReconstruction) -> (Vec<String>, usize) {
    let files = written(recon);
    let of_kind = |ending: &str| -> Vec<String> {
        (files.iter())
            .filter(|(name, _)| name.ends_with(ending))
            .map(|(name, _)| name.rsplit('/').next().unwrap().to_owned())
            .collect()
    };
    (of_kind(".sift"), of_kind(".kdf").len())
}

/// What a request reported: the phases at its top, the statuses and the
/// warnings.
#[derive(Default)]
struct Reported {
    phases: Vec<String>,
    statuses: Vec<String>,
    warnings: Vec<String>,
}

impl Reported {
    fn record(reported: &Mutex<Self>, event: Event<'_>) {
        let mut reported = lock(reported);
        match event {
            Event::Enter { phase, depth: 0 } => reported.phases.push(phase.to_owned()),
            Event::Status { text } => reported.statuses.push(text.to_owned()),
            Event::Message {
                level: Level::Warn,
                text,
                ..
            } => reported.warnings.push(text.to_owned()),
            _ => {}
        }
    }
}

type Answer = Result<Result<OpenSiftIndex, SiftIndexAbsent>, WorkspaceCacheError>;

fn request(cache: &WorkspaceCache, recon: &SfmrReconstruction) -> (Answer, Reported) {
    let reported = Mutex::new(Reported::default());
    let sink = |event: Event<'_>| Reported::record(&reported, event);
    let answer = cache.sift_index(recon, &Progress::to(&sink));
    (answer, reported.into_inner().unwrap())
}

#[track_caller]
fn present(answer: Answer) -> OpenSiftIndex {
    match answer {
        Ok(Ok(index)) => index,
        Ok(Err(absent)) => panic!("no index: {absent:?}"),
        Err(error) => panic!("{error}"),
    }
}

#[track_caller]
fn absent(answer: Answer) -> SiftIndexAbsent {
    match answer {
        Ok(Err(absent)) => absent,
        Ok(Ok(index)) => panic!("found {}", index.index().path.display()),
        Err(error) => panic!("{error}"),
    }
}

#[track_caller]
fn failure(answer: Answer) -> WorkspaceCacheError {
    answer.err().expect("the request fails")
}

/// The photograph of `recon`'s first image is written again, so its `.sift`
/// file is older; that file stays, and only a missing one is written.
#[test]
fn a_request_builds_what_is_missing_and_nothing_else() {
    let (_dir, recon) = scene(3);
    let cache = cache_of(&recon);
    let names = ["image_0.png.sift", "image_1.png.sift", "image_2.png.sift"];
    let would = |expected: bool| {
        let builds = cache.would_build_sift_index(&recon, &Progress::none());
        assert_eq!(builds, expected);
    };

    would(true);
    let (answer, reported) = request(&cache, &recon);
    let first = present(answer);
    assert_eq!(
        reported.phases,
        [
            "find the SIFT index",
            BUILD_SIFT_FEATURES_PHASE,
            BUILD_SIFT_INDEX_PHASE
        ]
    );
    assert!(reported.warnings.is_empty(), "{:?}", reported.warnings);
    let building = "Building the SIFT index of 3 images".to_owned();
    assert!(reported.statuses.contains(&building));
    assert_eq!(reported.statuses.last().unwrap(), "");
    assert_eq!(
        features_and_indexes(&recon),
        (names.map(String::from).to_vec(), 1)
    );
    let source = first.source();
    let features: usize = source.keypoints.iter().map(ImageKeypoints::len).sum();
    assert_eq!((source.keypoints.len(), source.forest.len()), (3, features));
    assert!(features > 0, "test setup");

    // Everything is there: nothing is written, opened or read again.
    would(false);
    let before = written(&recon);
    let (answer, reported) = request(&cache, &recon);
    let second = present(answer);
    assert_eq!(reported.phases, ["find the SIFT index"]);
    assert!(reported.statuses.is_empty(), "{:?}", reported.statuses);
    assert_eq!(written(&recon), before);
    assert!(Arc::ptr_eq(&first.index().forest, &second.index().forest));
    assert!(Arc::ptr_eq(&first.keypoints, &second.keypoints));
    assert_eq!(cache.stats().open_sift_indexes, 1);

    // One file is missing, and another is older than its photograph.
    let sift = |image| recon.sift_path_for_image(image).unwrap();
    std::fs::remove_file(sift(1)).unwrap();
    would(true);
    let old = stamp(&sift(0));
    let photograph = std::fs::File::options()
        .write(true)
        .open(recon.workspace_dir.join("image_0.png"))
        .unwrap();
    photograph
        .set_modified(SystemTime::now() + Duration::from_secs(60))
        .unwrap();
    let (answer, reported) = request(&cache, &recon);
    present(answer);
    assert_eq!(stamp(&sift(0)), old, "an old .sift file was written again");
    let extracted: Vec<_> = (reported.statuses.iter())
        .filter(|status| status.starts_with("Extracting"))
        .collect();
    assert_eq!(extracted, ["Extracting SIFT features from image_1.png"]);

    std::fs::remove_dir_all(recon.workspace_dir.join(SIFT_INDEX_DIR_NAME)).unwrap();
    would(true);
}

/// The range a caller is left with: the last quarter after a build, and all of
/// it where there was nothing to build.
#[test]
fn a_build_takes_most_of_the_bar_and_a_find_none() {
    let (_dir, recon) = scene(2);
    let cache = cache_of(&recon);
    let left_at = || {
        let fraction = Mutex::new(0.0);
        let sink = |event: Event<'_>| {
            if let Event::Fraction { of_whole } = event {
                *lock(&fraction) = of_whole;
            }
        };
        let progress = Progress::to(&sink);
        let (answer, rest) = cache.sift_index_and_rest(&recon, &progress).unwrap();
        assert!(answer.is_ok());
        rest.set_fraction(0.0);
        let start = *lock(&fraction);
        rest.set_fraction(1.0);
        assert_eq!(*lock(&fraction), 1.0);
        start
    };
    assert_eq!(left_at(), BUILD_SHARE);
    assert_eq!(left_at(), 0.0);
}

#[test]
fn a_cache_that_may_not_build_writes_nothing_and_says_why() {
    let (_dir, recon) = scene(2);
    let options = WorkspaceCacheOptions {
        build_missing: false,
        ..WorkspaceCacheOptions::default()
    };
    let cache = cache_with(&recon, options);
    let (answer, reported) = request(&cache, &recon);
    assert_eq!(absent(answer), SiftIndexAbsent::NoFeatures);
    assert_eq!(reported.phases, ["find the SIFT index"]);
    assert!(written(&recon).is_empty());

    // With features there is something to index, and still nothing is written.
    let builder = cache_of(&recon);
    let path = present(request(&builder, &recon).0).index().path.clone();
    drop(builder);
    std::fs::remove_file(path).unwrap();
    let before = written(&recon);
    assert_eq!(absent(request(&cache, &recon).0), SiftIndexAbsent::NotBuilt);
    assert_eq!(written(&recon), before);
}

/// The first photograph's features are written, and a cancel arrives before
/// another's are: that file stays, there is no index, and the next request
/// extracts the rest alone.
#[test]
fn a_request_cancelled_while_it_extracts_is_taken_up_by_the_next() {
    ends(|| {
        let (_dir, recon) = scene(3);
        let cache = cache_of(&recon);
        let (flag, started) = (AtomicBool::new(false), AtomicBool::new(false));
        let sink = |event: Event<'_>| match event {
            // Every photograph but the first to start waits here for the cancel.
            Event::Status { text } if text.starts_with("Extracting") => {
                if started.swap(true, Ordering::SeqCst) {
                    while !flag.load(Ordering::SeqCst) {
                        std::thread::yield_now();
                    }
                }
            }
            Event::Count {
                done: 1,
                unit: "image",
                ..
            } => {
                flag.store(started.load(Ordering::SeqCst), Ordering::SeqCst);
            }
            _ => {}
        };
        let answer = cache.sift_index(&recon, &Progress::to(&sink).cancelled_by(&flag));
        assert_eq!(failure(answer), WorkspaceCacheError::Cancelled);
        let (features, indexes) = features_and_indexes(&recon);
        assert_eq!((features.len(), indexes), (1, 0));
        assert_eq!(written(&recon).len(), 1, "a partial file is left");

        let (answer, reported) = request(&cache, &recon);
        assert_eq!(present(answer).source().keypoints.len(), 3);
        let extracted = |status: &&String| status.starts_with("Extracting");
        assert_eq!(reported.statuses.iter().filter(extracted).count(), 2);
    });
}

#[test]
fn a_request_cancelled_while_it_builds_the_index_leaves_no_index() {
    let (_dir, recon) = scene(2);
    let cache = cache_of(&recon);
    let flag = AtomicBool::new(false);
    let sink = |event: Event<'_>| {
        if matches!(event, Event::Enter { phase, .. } if phase == "write index") {
            flag.store(true, Ordering::SeqCst);
        }
    };
    let answer = cache.sift_index(&recon, &Progress::to(&sink).cancelled_by(&flag));
    assert_eq!(failure(answer), WorkspaceCacheError::Cancelled);
    let left: Vec<String> = written(&recon).into_iter().map(|(name, _)| name).collect();
    assert!(
        left.iter()
            .all(|name| name.ends_with(".sift") || name.ends_with("CACHEDIR.TAG")),
        "{left:?}"
    );

    let (answer, reported) = request(&cache, &recon);
    present(answer);
    let phases = ["find the SIFT index", BUILD_SIFT_INDEX_PHASE];
    assert_eq!(reported.phases, phases);
}

/// Run a request that holds the build until another request waits for it, and
/// that other one, whose sink sends on the channel once it waits. `cancel` says
/// whether the first is cancelled then.
fn two_requests(
    cache: &WorkspaceCache,
    recon: &SfmrReconstruction,
    cancel: bool,
) -> [(Answer, Reported); 2] {
    let (waits, waiting) = mpsc::channel();
    let (waits, waiting) = (Mutex::new(waits), Mutex::new(waiting));
    let flag = AtomicBool::new(false);
    let building = Barrier::new(2);
    std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            let reported = Mutex::new(Reported::default());
            let sink = |event: Event<'_>| {
                if matches!(event, Event::Enter { phase, .. } if phase == BUILD_SIFT_FEATURES_PHASE)
                {
                    building.wait();
                    lock(&waiting)
                        .recv_timeout(Duration::from_secs(60))
                        .expect("the second request waits");
                    flag.store(cancel, Ordering::SeqCst);
                }
                Reported::record(&reported, event);
            };
            let answer = cache.sift_index(recon, &Progress::to(&sink).cancelled_by(&flag));
            (answer, reported.into_inner().unwrap())
        });
        let second = scope.spawn(|| {
            building.wait();
            let reported = Mutex::new(Reported::default());
            let sink = |event: Event<'_>| {
                if matches!(event, Event::Status { text } if text.starts_with("Waiting")) {
                    let _ = lock(&waits).send(());
                }
                Reported::record(&reported, event);
            };
            let answer = cache.sift_index(recon, &Progress::to(&sink));
            (answer, reported.into_inner().unwrap())
        });
        [first.join().unwrap(), second.join().unwrap()]
    })
}

#[test]
fn two_requests_for_one_missing_index_build_it_once() {
    ends(|| {
        let (_dir, recon) = scene(2);
        let cache = cache_of(&recon);
        let [(first, _), (second, waited)] = two_requests(&cache, &recon, false);
        assert_eq!(waited.phases, ["find the SIFT index"]);
        assert_eq!(waited.statuses.last().unwrap(), "");
        let (first, second) = (present(first), present(second));
        assert!(Arc::ptr_eq(&first.index().forest, &second.index().forest));
    });
}

#[test]
fn a_waiting_request_builds_when_the_first_is_cancelled() {
    ends(|| {
        let (_dir, recon) = scene(2);
        let cache = cache_of(&recon);
        let [(first, _), (second, waited)] = two_requests(&cache, &recon, true);
        assert_eq!(failure(first), WorkspaceCacheError::Cancelled);
        present(second);
        assert_eq!(waited.phases.last().unwrap(), BUILD_SIFT_INDEX_PHASE);
    });
}

/// A request that waits stops when its own caller cancels it, and a look does
/// not wait.
#[test]
fn a_request_that_waits_can_be_cancelled_and_a_look_does_not_wait() {
    ends(|| {
        let (_dir, recon) = scene(1);
        let cache = cache_of(&recon);
        let _building = (cache.shared.sift_indexes)
            .start_building(&Progress::none())
            .unwrap();
        let look = cache.look_for_sift_index(&recon, &Progress::none());
        assert_eq!(look.found.unwrap().err(), Some(SiftIndexAbsent::NoFeatures));

        let flag = AtomicBool::new(false);
        let sink = |event: Event<'_>| {
            if matches!(event, Event::Status { text } if text.starts_with("Waiting")) {
                flag.store(true, Ordering::SeqCst);
            }
        };
        let answer = cache.sift_index(&recon, &Progress::to(&sink).cancelled_by(&flag));
        assert_eq!(failure(answer), WorkspaceCacheError::Cancelled);
        assert!(written(&recon).is_empty());
    });
}

/// A reconstruction whose features this library cannot extract gets the index of
/// the `.sift` files it has, and a warning says what was left out and why. With no
/// file at all, one that records another tool fails both requests, naming the tool
/// and what a person can do, unless the cache builds nothing.
#[test]
fn features_of_another_tool_or_of_old_settings_are_not_extracted() {
    let (_dir, sfmtool) = scene(2);
    let with = |tool: &str, options: serde_json::Value| {
        let mut recon = sfmtool.clone();
        let contents = &mut recon.metadata.workspace.contents;
        contents.feature_tool = tool.into();
        contents.feature_options = options;
        recon
    };
    let sift_options = sfmtool.metadata.workspace.contents.feature_options.clone();
    let colmap = with("colmap", serde_json::json!({}));
    let old = with("sfmtool", serde_json::json!({}));
    let mut wrong = sift_options.clone();
    wrong["octave_layers"] = "three".into();
    let wrong = with("sfmtool", wrong);
    let undistort = with("sfmtool-undistort", sift_options);
    let error = |tool: &str, observations_index_them| WorkspaceCacheError::FeaturesOfAnotherTool {
        tool: tool.into(),
        observations_index_them,
    };
    // The switch is refused where the observations are feature indexes, so the
    // sentence names it only where they are not. Only the tools `sfm sift
    // --extract` runs are extracted with it.
    let extract = ". Extract them with that tool, as `sfm sift --extract` does in a workspace \
                   that names it";
    let undistort_again = ". Run `sfm undistort` again to write them";
    for (tool, remake, or_use) in [
        ("colmap", extract, ", or use"),
        ("opencv", extract, ", or use"),
        ("sfmtool-undistort", undistort_again, ", or use"),
        ("none", "", ". Use"),
    ] {
        let start = format!(
            "no image has a .sift file of the feature tool '{tool}', which the reconstruction \
             records, and only sfmtool's features are extracted here{remake}"
        );
        assert_eq!(error(tool, true).to_string(), start);
        let with_switch = format!("{start}{or_use} {SWITCH_SIFT_EXTRACTION} in SfM Explorer");
        assert_eq!(error(tool, false).to_string(), with_switch);
    }
    // The observations of these are feature indexes.
    for (recon, tool) in [(&colmap, "colmap"), (&undistort, "sfmtool-undistort")] {
        let error = error(tool, true);
        let (cache, none) = (cache_of(recon), Progress::none());
        assert_eq!(failure(cache.sift_index(recon, &none)), error);
        assert_eq!(cache.cluster_patches(recon, &none).err(), Some(error));
        assert!(!cache.would_build_sift_index(recon, &none));
        assert!(!cache.would_build_cluster_patches(recon, &none));
        assert!(written(recon).is_empty());
    }
    for (recon, says) in [(&old, "version 1 settings"), (&wrong, "octave_layers")] {
        let (answer, reported) = request(&cache_of(recon), recon);
        assert_eq!(absent(answer), SiftIndexAbsent::NoFeatures);
        let [warning] = &reported.warnings[..] else {
            panic!("{:?}", reported.warnings);
        };
        assert!(warning.contains("the 2 of 2 images"), "{warning}");
        assert!(warning.contains(says), "{warning}");
        assert!(written(recon).is_empty());
        // With nothing to extract or index, neither request would build.
        let (cache, none) = (cache_of(recon), Progress::none());
        assert!(!cache.would_build_sift_index(recon, &none));
        assert!(!cache.would_build_cluster_patches(recon, &none));
    }

    // The file of one image is there: the index is of that one.
    present(request(&cache_of(&sfmtool), &sfmtool).0);
    std::fs::remove_file(colmap.sift_path_for_image(0).unwrap()).unwrap();
    let (answer, reported) = request(&cache_of(&colmap), &colmap);
    let index = present(answer);
    let source = index.source();
    assert_eq!((source.rows.row(0), source.rows.row(1)), (None, Some(0)));
    assert!(source.keypoints[0].is_empty() && !source.keypoints[1].is_empty());
    assert!(reported.warnings[0].contains("the 1 of 2 images"));
    assert!(reported.warnings[0].contains("`sfm sift --extract`"));
    assert!(!colmap.sift_path_for_image(0).unwrap().exists());
}

#[test]
fn a_missing_photograph_fails_the_request_before_anything_is_extracted() {
    let (dir, recon) = scene(2);
    let gone = dir.path().join("image_1.png");
    std::fs::remove_file(&gone).unwrap();
    let error = failure(request(&cache_of(&recon), &recon).0);
    let missing = WorkspaceCacheError::Photograph {
        image: "image_1.png".into(),
        error: GetError::NotFound(gone),
    };
    assert_eq!(error, missing);
    assert!(written(&recon).is_empty());
}

/// A file where a folder has to go stands for a workspace that cannot be
/// written, since a test cannot count on permissions.
#[test]
fn a_workspace_that_cannot_be_written_is_an_answer_with_a_warning() {
    let (dir, recon) = scene(2);
    let cache = cache_of(&recon);
    let in_the_way = |name: &str| {
        let path = dir.path().join(name);
        std::fs::write(&path, b"").unwrap();
        path
    };
    let features = in_the_way("features");
    let (answer, reported) = request(&cache, &recon);
    assert_eq!(absent(answer), SiftIndexAbsent::NotWritable);
    let [warning] = &reported.warnings[..] else {
        panic!("{:?}", reported.warnings);
    };
    assert!(warning.contains("sift-sfmtool-test"), "{warning}");

    std::fs::remove_file(features).unwrap();
    let directory = in_the_way(SIFT_INDEX_DIR_NAME);
    let (answer, reported) = request(&cache, &recon);
    assert_eq!(absent(answer), SiftIndexAbsent::NotWritable);
    let [warning] = &reported.warnings[..] else {
        panic!("{:?}", reported.warnings);
    };
    assert!(warning.contains(SIFT_INDEX_DIR_NAME), "{warning}");

    // It can be written again: the next request builds.
    std::fs::remove_file(directory).unwrap();
    present(request(&cache, &recon).0);
}

/// The same images in another order share the open index, and each
/// reconstruction reads its own images by it.
#[test]
fn a_reordered_reconstruction_shares_the_open_index() {
    let (_dir, recon) = scene(3);
    let cache = cache_of(&recon);
    let one = present(request(&cache, &recon).0);
    let mut reversed = recon.clone();
    reversed.image_set.images.reverse();
    let other = present(request(&cache, &reversed).0);
    assert!(Arc::ptr_eq(&one.index().forest, &other.index().forest));
    let (one, other) = (one.source(), other.source());
    for image in 0..3 {
        assert_eq!(one.rows.row(image), other.rows.row(2 - image));
        let (here, there) = (image as usize, 2 - image as usize);
        assert_eq!(
            one.keypoints[here].positions,
            other.keypoints[there].positions
        );
    }
    assert_ne!(one.keypoints[0].positions, one.keypoints[2].positions);
}

/// A look opens an index once and answers the same forest while the file stays
/// as it is, and another after the index is built again or its features change.
#[test]
fn a_look_follows_the_files_and_opens_each_index_once() {
    let (_dir, recon) = scene(2);
    let cache = cache_of(&recon);
    let look = || cache.look_for_sift_index(&recon, &Progress::none());
    let forest = |look: SiftIndexLook| look.found.unwrap().expect("an index").forest;

    let none = look();
    assert!(matches!(none.found, Ok(Err(SiftIndexAbsent::NoFeatures))));
    assert!(written(&recon).is_empty(), "a look wrote something");
    assert!(!none.index_moved());
    let built = present(request(&cache, &recon).0).index().forest.clone();
    assert!(none.index_moved());

    let found = look();
    assert!(!found.index_moved());
    let first = forest(found.clone());
    assert!(Arc::ptr_eq(&built, &first));

    crate::bench::build_sift_index(&recon, &Progress::none()).unwrap();
    assert!(found.index_moved());
    let second = forest(look());
    assert!(!Arc::ptr_eq(&first, &second));
    assert!(Arc::ptr_eq(&second, &forest(look())));

    // Other features in one file: there is no index of them yet.
    let (from, to) = (
        recon.sift_path_for_image(0).unwrap(),
        recon.sift_path_for_image(1).unwrap(),
    );
    std::fs::copy(from, to).unwrap();
    assert!(matches!(look().found, Ok(Err(SiftIndexAbsent::NotBuilt))));

    // A damaged one fails the look and a request, by name.
    std::fs::write(recon.sift_path_for_image(1).unwrap(), b"not a .sift file").unwrap();
    let error = look().found.err().expect("the key cannot be computed");
    assert!(matches!(error, WorkspaceCacheError::SiftIndex(_)));
    assert!(error.to_string().contains("image_1.png.sift"), "{error}");
    assert_eq!(failure(request(&cache, &recon).0), error);
}

/// The cache lets go of the index asked for longest ago, and does not open a
/// second time one that somebody else still holds.
#[test]
fn the_cache_keeps_as_many_open_indexes_as_it_is_told() {
    let (_dir, both) = scene(2);
    let mut one = both.clone();
    one.image_set.images.truncate(1);
    let options = WorkspaceCacheOptions {
        open_sift_indexes: 1,
        ..WorkspaceCacheOptions::default()
    };
    let cache = cache_with(&both, options);
    let held = present(request(&cache, &both).0);
    let other = present(request(&cache, &one).0);
    assert_eq!(cache.stats().open_sift_indexes, 1);
    let let_go = Arc::downgrade(&other.index().forest);
    drop(other);
    assert!(let_go.upgrade().is_some(), "the newest is kept");

    let again = present(request(&cache, &both).0);
    assert!(Arc::ptr_eq(&held.index().forest, &again.index().forest));
    assert_eq!(cache.stats().open_sift_indexes, 1);
    assert!(let_go.upgrade().is_none(), "the oldest is let go");
}

/// A file with the name of another index is reported once and not used, and a
/// request puts the right one in its place.
#[test]
fn a_misnamed_index_is_warned_of_once_and_replaced() {
    let (_dir, both) = scene(2);
    let mut one = both.clone();
    one.image_set.images.truncate(1);
    let path_of = |recon| {
        present(request(&cache_of(recon), recon).0)
            .index()
            .path
            .clone()
    };
    let (of_both, of_one) = (path_of(&both), path_of(&one));
    std::fs::copy(of_one, &of_both).unwrap();

    let cache = cache_of(&both);
    let looked = || {
        let reported = Mutex::new(Reported::default());
        let sink = |event: Event<'_>| Reported::record(&reported, event);
        let look = cache.look_for_sift_index(&both, &Progress::to(&sink));
        assert!(matches!(look.found, Ok(Err(SiftIndexAbsent::NotBuilt))));
        reported.into_inner().unwrap().warnings.len()
    };
    assert_eq!((looked(), looked()), (1, 0));
    let index = present(request(&cache, &both).0);
    assert_eq!(index.index().path, of_both);
    assert_eq!(index.source().forest.image_count(), Some(2));
}

/// A cache of supplied photographs builds nothing, whichever request asks and
/// also where the files are there to build from, and finds an index that the
/// workspace has.
#[test]
fn a_cache_of_supplied_photographs_builds_nothing_and_finds_what_is_there() {
    let (_dir, recon) = scene(2);
    let supplied = || {
        let one_pixel = || {
            let image = ImageU8::new(1, 1, 3, vec![0; 3]).unwrap();
            TiledPhotograph::from_image(image, Gamma::SRGB)
        };
        WorkspaceCache::with_photographs(&recon.workspace_dir, vec![one_pixel(), one_pixel()])
    };
    let (answer, reported) = request(&supplied(), &recon);
    assert_eq!(answer.unwrap().err(), Some(SiftIndexAbsent::NoFeatures));
    assert_eq!(reported.phases, [FIND_SIFT_INDEX_PHASE]);
    assert_eq!(written(&recon), []);

    assert!(request(&cache_of(&recon), &recon).0.unwrap().is_ok());
    let built = written(&recon);
    let (answer, _) = request(&supplied(), &recon);
    assert!(answer.unwrap().is_ok(), "the index that is there is found");
    assert_eq!(written(&recon), built);
}
