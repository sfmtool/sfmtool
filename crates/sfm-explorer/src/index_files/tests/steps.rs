// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The bench steps that read the index files, over a workspace that lacks some of
//! them: the queue a run is given, what it builds first, what a cancel leaves and
//! what a run does where nothing can be built. What a step then finds is tested
//! with it.

use std::path::Path;

use crate::background::{Finished, Job, Operation, Queue};
use crate::bench::track_at_pixel::tests::run_reported;
use crate::resect::tests::{unbuilt, Unbuilt};
use crate::scene::{ImageRef, PointRef, ReconId};
use crate::sift_index::tests::{searchable, state_in, with_sift_files, POINT};
use crate::state::AppState;

/// One of the three steps.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    Search,
    Create,
    Find,
}

const STEPS: [Step; 3] = [Step::Search, Step::Create, Step::Find];

const FIND_INDEX: &str = "find the SIFT index";
const FIND_PATCHES: &str = "find the cluster patches";
const FEATURES: &str = "build SIFT features";
const INDEX: &str = "build SIFT index";
const PATCHES: &str = "build cluster patches";

/// The phases in front of a step's own that ask for files or build them.
fn file_phases(phases: &[String]) -> Vec<&str> {
    let of_files = [FIND_INDEX, FIND_PATCHES, FEATURES, INDEX, PATCHES];
    let phases = phases.iter().map(String::as_str);
    phases.filter(|name| of_files.contains(name)).collect()
}

impl Step {
    fn start(self, state: &mut AppState, id: ReconId, track: &str, pixel: [f64; 2]) -> u64 {
        let image = ImageRef::new(id, 0);
        let started = match self {
            Step::Search => state.start_bench_descriptor_search(id, track, 0, None, None),
            Step::Create => state.start_create_track_at_pixel(image, pixel, None),
            Step::Find => state.start_find_nearby_tracks(image, pixel, true, None),
        };
        started.expect("it starts").expect("a task")
    }

    fn job(self, state: &mut AppState, id: ReconId, track: &str, pixel: [f64; 2]) -> Job {
        let image = ImageRef::new(id, 0);
        let job = match self {
            Step::Search => state.bench_search_job(id, track, 0, None, None),
            Step::Create => state.create_track_at_pixel_job(image, pixel, None),
            Step::Find => state.find_nearby_tracks_job(image, pixel, true, None),
        };
        job.expect("it starts")
    }
}

/// A pixel in image 0 of the capture.
const PIXEL: [f64; 2] = [135.0, 240.0];

/// [`unbuilt`] with one of its points on the bench, and that item's label.
fn with_a_track() -> (Unbuilt, String) {
    let mut unbuilt = unbuilt();
    // Few features an image, since the builds of the cluster patches, which a run
    // asks for whatever they hold, are most of a test's time.
    let contents = &mut unbuilt.state.scene[0]
        .recon_mut()
        .metadata
        .workspace
        .contents;
    contents.feature_options["max_num_features"] = 300.into();
    let recon = unbuilt.state.node(unbuilt.id).expect("loaded").recon();
    // A point seen in image 0, so that every step starts from that image.
    let mut tracks = recon.point_set.tracks.iter();
    let point = tracks.find(|o| o.image_index == 0).expect("one is");
    let point = PointRef::new(unbuilt.id, point.point_index as usize);
    let label = unbuilt.state.put_point_on_bench(point, None);
    (unbuilt, label.expect("a live point"))
}

/// The search builds the features and the index and asks for no cluster patches,
/// and the other two build all three kinds of file. Each is in the slow queue to do
/// so, and in the fast one once what it reads is there. The queue is the one it was
/// given when it was started, also where the file goes or comes back while it
/// waits.
#[test]
fn a_step_that_builds_is_given_the_slow_queue_and_any_other_the_fast_one() {
    let (mut unbuilt, track) = with_a_track();
    let id = unbuilt.id;
    let start = |unbuilt: &mut Unbuilt, step: Step| {
        let task = step.start(&mut unbuilt.state, id, &track, PIXEL);
        (task, unbuilt.queue_of(task))
    };
    let run = |unbuilt: &mut Unbuilt, step: Step| {
        let (task, given) = start(unbuilt, step);
        let (queue, phases) = unbuilt.finish(task);
        assert_eq!(queue, given, "{step:?}");
        (queue, phases)
    };
    let both = [FIND_PATCHES, FIND_INDEX];

    let (queue, phases) = run(&mut unbuilt, Step::Search);
    assert_eq!(queue, Queue::Slow);
    assert_eq!(file_phases(&phases), [FIND_INDEX, FEATURES, INDEX]);
    assert!(
        phases.iter().any(|name| name == "query index"),
        "{phases:?}"
    );
    // The node's row has the index with no look of a panel's.
    let index = unbuilt.state.sift_index(id).expect("built").path.clone();
    assert_eq!(unbuilt.state.cluster_patches(id), None);
    let (queue, phases) = run(&mut unbuilt, Step::Search);
    assert_eq!(
        (queue, file_phases(&phases)),
        (Queue::Fast, vec![FIND_INDEX])
    );

    let (queue, phases) = run(&mut unbuilt, Step::Create);
    assert_eq!(queue, Queue::Slow);
    assert_eq!(file_phases(&phases), [FIND_PATCHES, PATCHES, FIND_INDEX]);
    assert!(unbuilt.state.cluster_patches(id).is_some());
    let (queue, phases) = run(&mut unbuilt, Step::Create);
    assert_eq!((queue, file_phases(&phases)), (Queue::Fast, both.to_vec()));

    // With the cluster patches there a missing index is a build of its own.
    std::fs::remove_file(&index).unwrap();
    let (queue, phases) = run(&mut unbuilt, Step::Find);
    assert_eq!(queue, Queue::Slow);
    assert_eq!(file_phases(&phases), [FIND_PATCHES, FIND_INDEX, INDEX]);
    let (queue, phases) = run(&mut unbuilt, Step::Find);
    assert_eq!((queue, file_phases(&phases)), (Queue::Fast, both.to_vec()));

    // Behind a task of the slow queue when the file comes back, and behind one of
    // the fast queue when it goes.
    let kept = std::fs::read(&index).unwrap();
    for step in STEPS {
        let finds: &[&str] = if step == Step::Search {
            &both[1..]
        } else {
            &both
        };
        std::fs::remove_file(&index).unwrap();
        let open = unbuilt.hold(Operation::BUNDLE_ADJUST);
        let (task, queue) = start(&mut unbuilt, step);
        assert_eq!(queue, Queue::Slow, "{step:?}");
        std::fs::write(&index, &kept).unwrap();
        drop(open);
        let (queue, phases) = unbuilt.finish(task);
        assert_eq!((queue, file_phases(&phases)), (Queue::Slow, finds.to_vec()));

        let open = unbuilt.hold(Operation::BENCH_FIT);
        let (task, queue) = start(&mut unbuilt, step);
        assert_eq!(queue, Queue::Fast, "{step:?}");
        std::fs::remove_file(&index).unwrap();
        drop(open);
        let (queue, phases) = unbuilt.finish(task);
        let built = [finds, &[INDEX]].concat();
        assert_eq!((queue, file_phases(&phases)), (Queue::Fast, built));
    }

    // One image without its `.sift` file.
    let sift = unbuilt
        .state
        .node(id)
        .unwrap()
        .recon()
        .sift_path_for_image(4);
    for step in STEPS {
        std::fs::remove_file(&sift).unwrap();
        let (queue, phases) = run(&mut unbuilt, step);
        assert_eq!(queue, Queue::Slow, "{step:?}");
        assert!(phases.iter().any(|name| name == FEATURES), "{phases:?}");
        assert!(sift.is_file());
    }
}

/// A step cancelled while it extracts features stops there, with no answer and no
/// index file.
#[test]
fn a_step_stops_in_the_build_when_it_is_cancelled() {
    let (mut unbuilt, track) = with_a_track();
    for step in STEPS {
        let job = step.job(&mut unbuilt.state, unbuilt.id, &track, PIXEL);
        let (finished, reported) = run_reported(job, |phase, _| phase == "build_sift_files");
        assert!(matches!(finished, Finished::Cancelled), "{step:?}");
        assert!(!reported.counts_in("build_sift_files").is_empty());
        let files = &unbuilt.state;
        assert!(!file_directory(files, unbuilt.id, ".sfm-sift-indexes").exists());
        assert!(!file_directory(files, unbuilt.id, ".sfm-cluster-patches").exists());
    }
}

fn file_directory(state: &AppState, id: ReconId, name: &str) -> std::path::PathBuf {
    let recon = state.node(id).expect("loaded").recon();
    recon.workspace_dir.join(name)
}

/// The search over a workspace whose index cannot be written fails naming that.
/// The other two run without the index files, say why in what they answer, and warn
/// once naming the file. A file in the place of the directory stands for a
/// workspace that cannot be written.
#[test]
fn a_step_in_a_workspace_that_cannot_be_written_says_so() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    let point = PointRef::new(id, POINT as usize);
    let track = state.put_point_on_bench(point, None).expect("a live point");
    with_sift_files(&state, id, [900.0, 500.0]);
    std::fs::write(dir.path().join(".sfm-sift-indexes"), b"").unwrap();
    let why = "the workspace cannot be written";
    for step in STEPS {
        let job = step.job(&mut state, id, &track, [960.0, 540.0]);
        let (finished, reported) = run_reported(job, |_, _| false);
        let note = match finished {
            Finished::Failed(text) => Some(text),
            Finished::TrackAtPixel(run) => run.index_note,
            Finished::NearbyTracks(run) => run.index_note,
            _ => panic!("{step:?} has no answer"),
        };
        let expected = match step {
            Step::Search => format!(
                "Cannot search {track}: the workspace has no SIFT index of these images: {why}."
            ),
            Step::Create => format!(
                "The constellation member had no SIFT index: {why}. The clusters member had no \
                 cluster patches: {why}."
            ),
            Step::Find => {
                format!("There was no SIFT index: {why}. There were no cluster patches: {why}.")
            }
        };
        assert_eq!(note, Some(expected));
        let names_it = |m: &&String| m.contains(".sfm-sift-indexes");
        let warned = reported.messages.iter().filter(names_it).count();
        assert_eq!(warned, 1, "{step:?}: {:?}", reported.messages);
    }
}

/// A step in a workspace that has both files leaves the two and their directories'
/// tags as they were.
#[test]
fn a_step_writes_nothing_where_its_files_are_there() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, track) = searchable(dir.path());
    let files = || {
        let mut files = Vec::new();
        for name in [".sfm-sift-indexes", ".sfm-cluster-patches"] {
            files.extend(written_in(&dir.path().join(name)));
        }
        files
    };
    let before = files();
    assert_eq!(before.len(), 4);
    for step in STEPS {
        step.start(&mut state, id, &track, [960.0, 540.0]);
        state.finish_background_tasks();
        assert_eq!(files(), before, "{step:?}");
    }
}

/// The files of `directory` and when each was written.
fn written_in(directory: &Path) -> Vec<(std::path::PathBuf, std::time::SystemTime)> {
    let entries = std::fs::read_dir(directory).unwrap();
    let mut files: Vec<_> = entries
        .map(|entry| entry.unwrap())
        .map(|entry| (entry.path(), entry.metadata().unwrap().modified().unwrap()))
        .collect();
    files.sort();
    files
}
