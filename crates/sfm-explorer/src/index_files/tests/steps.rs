// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The bench steps that read the index files, over a workspace that lacks some of
//! them: the queue a run is given, what it builds first, what a cancel leaves and
//! what a run fails with where it cannot have a file. What a step then finds is tested
//! with it.

use std::path::Path;

use crate::background::{Finished, Job, Operation, Queue};
use crate::bench::track_at_pixel::tests::run_reported;
use crate::resect::tests::{unbuilt, Unbuilt};
use crate::scene::{ImageRef, PointRef, ReconId};
use crate::sift_index::tests::{searchable, state_in, with_sift_files, POINT};
use crate::state::AppState;
use crate::test_support::phase_rows;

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
        .sift_path_for_image(4)
        .unwrap();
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

/// What `step` fails with, started on the node `id` with `track` on its bench. It
/// writes one failed row with that sentence and pushes no version.
fn failure_of(step: Step, state: &mut AppState, id: ReconId, track: &str) -> String {
    let versions = |state: &AppState| state.node(id).expect("loaded").history.versions().len();
    let before = versions(state);
    let task = step.start(state, id, track, [960.0, 540.0]);
    state.finish_background_task(task);
    let finished = state.finished_task(task).expect("it is over");
    let why = finished.outcome.clone().expect_err("it cannot have a file");
    assert_eq!(versions(state), before, "{step:?}");
    let rows = state.action_log.entries();
    let rows = rows.filter(|row| row.failed && row.text == why).count();
    assert_eq!(rows, 1, "{step:?}: {why}");
    why
}

impl Step {
    /// What the step's failures begin with.
    fn lead(self, track: &str) -> String {
        match self {
            Step::Search => format!("Cannot search {track}: "),
            Step::Create => "Cannot create a track in image_000.jpg: ".to_string(),
            Step::Find => "Cannot find nearby tracks in image_000.jpg: ".to_string(),
        }
    }
}

/// On a node of another feature tool with no `.sift` file each step fails in the
/// fast queue, saying which file the workspace lacks and what a person can do. It
/// asks for no photograph and writes no file.
#[test]
fn a_step_that_can_have_no_features_fails_before_it_reads_a_photograph() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    let point = PointRef::new(id, POINT as usize);
    let track = state.put_point_on_bench(point, None).expect("a live point");
    for step in STEPS {
        assert_eq!(
            failure_of(step, &mut state, id, &track),
            format!(
                "{}the workspace has no SIFT index of these images: no image has SIFT features \
                 to index. No image has a .sift file of the feature tool 'none', which the \
                 reconstruction records, and only sfmtool's features are extracted here. Use \
                 Switch SIFT Extraction to sfmtool in SfM Explorer.",
                step.lead(&track)
            )
        );
        let finished = state.last_finished_task().unwrap();
        assert_eq!(finished.queue, Queue::Fast);
        // A decode is a phase of its own.
        let phases = phase_rows(&finished.detail);
        let phases: Vec<_> = phases.into_iter().map(|(name, ..)| name).collect();
        let asked = match step {
            Step::Search => FIND_INDEX,
            Step::Create | Step::Find => FIND_PATCHES,
        };
        assert_eq!(phases, [asked], "{step:?}");
    }
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
}

/// Cluster patches, an index or a `.sift` file that is there and does not read
/// fails each step that reads it, naming the file.
#[test]
fn a_step_fails_over_a_file_that_does_not_read() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, track) = searchable(dir.path());
    let patches = crate::cluster_patches::tests::patches_of(dir.path());
    let index = crate::sift_index::tests::index_of(dir.path());
    let recon = state.node(id).expect("loaded").recon();
    let features = recon.sift_path_for_image(3).unwrap();
    let all = &STEPS[..];
    for (path, steps) in [(patches, &STEPS[1..]), (index, all), (features, all)] {
        let kept = std::fs::read(&path).unwrap();
        std::fs::write(&path, b"no archive").unwrap();
        for &step in steps {
            let why = failure_of(step, &mut state, id, &track);
            let named = why.contains(&path.display().to_string());
            assert!(why.starts_with(&step.lead(&track)) && named, "{why}");
        }
        std::fs::write(&path, kept).unwrap();
    }
}

/// Each step fails, naming the file that is missing, in a workspace whose index
/// cannot be written, and the two that read the cluster patches in one where only
/// those cannot. The run warns once with the path. A file in the place of a
/// directory stands for a workspace that cannot be written.
#[test]
fn a_step_in_a_workspace_that_cannot_be_written_says_so() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    let point = PointRef::new(id, POINT as usize);
    let track = state.put_point_on_bench(point, None).expect("a live point");
    with_sift_files(&state, id, [900.0, 500.0]);
    for (directory, steps, missing) in [
        (".sfm-sift-indexes", &STEPS[..], "SIFT index"),
        (".sfm-cluster-patches", &STEPS[1..], "cluster patches"),
    ] {
        let in_the_way = dir.path().join(directory);
        std::fs::write(&in_the_way, b"").unwrap();
        for &step in steps {
            let job = step.job(&mut state, id, &track, [960.0, 540.0]);
            let (finished, reported) = run_reported(job, |_, _| false);
            let Finished::Failed(why) = finished else {
                panic!("{step:?} did not fail");
            };
            assert_eq!(
                why,
                format!(
                    "{}the workspace has no {missing} of these images: the workspace cannot be \
                     written.",
                    step.lead(&track)
                )
            );
            let names_it = |m: &&String| m.contains(directory);
            let warned = reported.messages.iter().filter(names_it).count();
            assert_eq!(warned, 1, "{step:?}: {:?}", reported.messages);
        }
        std::fs::remove_file(&in_the_way).unwrap();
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
