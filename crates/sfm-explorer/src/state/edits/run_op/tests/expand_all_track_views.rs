// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Expand All Track Views through [`AppState::start_op`]: one version per run,
//! that of a run that adds nothing holding the reconstruction it was given,
//! Undo back out of it,
//! the overlay folded in with the selection following it, the phases of a run and
//! that it gives what core gives on what is loaded beforehand, a cancel inside
//! the op, the failed entry of an unreadable photograph, and the refusals in
//! the menu's words and by the setting's path. The version's label and the
//! Action Log's sentence are the op's, and are tested with it
//! (`crates/sfmtool-ops/tests/run_contract.rs`); here the entry's counts are
//! checked against the value the run installed.
//!
//! The run on each point is core's, and is tested there
//! (`crates/sfmtool-core/src/bench/tests/expand_track_views.rs`). The fixture
//! is the op's tests' (`crates/sfmtool-ops/tests/expand_ops.rs`): six points
//! of the seoul_bull ground truth with one observation taken out of three of
//! the tracks, read in place with its photographs and never written: its
//! workspace's cache builds nothing. The tests of a node with a SIFT index use the
//! SIFT index's fixture (`crate::sift_index::tests`), which is written in a
//! temporary directory. Its features are of no tool that the viewer extracts, so a
//! run there builds the index and no `.sift` file; the test of a run that extracts
//! them is beside the `.sift` build's (`crate::sift_files::tests`).

use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use sfmtool_core::bench::{expand_track_views, SiftIndexAbsent};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::progress::Progress;
use sfmtool_core::workspace::cache::{WorkspaceCache, WorkspaceCacheOptions};
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};
use sfmtool_ops::{ExpandAllTrackViews, Op};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::ElementType;

use super::{newest, versions, ConfiguredOp};
use crate::background::Finished;
use crate::progress::Collector;
use crate::scene::{PointRef, ReconId, SceneNode};
use crate::sift_index::tests::{
    hold_reversed_index, index_of, indexes_in, searchable, state_in, with_sift_files, write_sift,
};
use crate::state::AppState;
use crate::test_support::{phase_note, phase_rows};

/// How many points the fixture keeps.
const POINTS: usize = 6;

/// How many of them have an observation taken out, the first ones.
const SHORTENED: usize = 3;

/// Six points of the seoul_bull ground truth, the first three with one
/// observation taken out of their tracks, and the image each of those was
/// taken out of. Its workspace is the checked-in directory, so its
/// photographs are read from there.
fn shortened() -> &'static (SfmrReconstruction, Vec<u32>) {
    static ONCE: OnceLock<(SfmrReconstruction, Vec<u32>)> = OnceLock::new();
    ONCE.get_or_init(|| {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
            "../../test-data/images/seoul_bull_sculpture/\
             seoul_bull_sculpture_ground_truth_v01.sfmr",
        );
        let truth =
            SfmrReconstruction::load(&path, &Progress::none()).expect("the ground truth loads");
        // The first six points with at least eight observations, and no
        // other point.
        let offsets = &truth.point_set.observation_offsets;
        let kept: Vec<u32> = (0..truth.point_count())
            .filter(|&p| offsets[p + 1] - offsets[p] >= 8)
            .take(POINTS)
            .map(|p| p as u32)
            .collect();
        assert_eq!(kept.len(), POINTS);
        let dropped: Vec<u32> = (0..truth.point_count() as u32)
            .filter(|p| !kept.contains(p))
            .collect();
        let mut edited = EditedReconstruction::new(Arc::new(truth));
        edited.delete_points(&dropped).expect("live points");
        // Out of each of the first three, the last observation that is not
        // the point's reference observation.
        let mut removed = Vec::new();
        for &point in &kept[..SHORTENED] {
            let mut record = edited.point(point).expect("a kept point").to_record();
            let reference = record.reference_observation.unwrap_or(-1);
            let last = record.observations.len() as i32 - 1;
            let take = if reference == last { last - 1 } else { last };
            removed.push(record.observations.remove(take as usize).image_index);
            if reference > take {
                record.reference_observation = Some(reference - 1);
            }
            edited
                .replace_point(point, record)
                .expect("a shorter track");
        }
        let (recon, _) = edited.materialize();
        assert_eq!(recon.point_count(), POINTS);
        (recon, removed)
    })
}

/// A state holding one node, `demo`, of [`shortened`]'s reconstruction, and
/// the image taken out of each of its first three tracks.
pub(crate) fn expand_state() -> (AppState, ReconId, &'static [u32]) {
    let (recon, removed) = shortened();
    let (state, id) = state_of(recon.clone());
    (state, id, removed)
}

/// A state holding one node of `recon`, whose workspace is the checked-in one,
/// so its cache is one that builds nothing there.
fn state_of(recon: SfmrReconstruction) -> (AppState, ReconId) {
    let mut state = AppState::new();
    let options = WorkspaceCacheOptions {
        build_missing: false,
        ..Default::default()
    };
    let photographs = Arc::clone(&state.photographs);
    let cache = WorkspaceCache::new(&recon.workspace_dir, photographs, options);
    state.workspace_caches.get_mut().push(cache);
    state.append_node(SceneNode::demo(recon));
    let id = state.selected_recon.expect("a selected reconstruction");
    (state, id)
}

/// The images point `p` of `recon` is observed in.
fn images_of(recon: &SfmrReconstruction, p: usize) -> Vec<u32> {
    let set = &recon.point_set;
    (set.observation_offsets[p]..set.observation_offsets[p + 1])
        .map(|row| set.tracks[row].image_index)
        .collect()
}

/// The count the sentence `text` gives in front of `words`.
#[track_caller]
fn count_before(text: &str, words: &str) -> usize {
    let (head, _) = text
        .split_once(words)
        .unwrap_or_else(|| panic!("no {words:?} in {text:?}"));
    let number = head.rsplit([' ', ':', '(']).next().expect("a word");
    number
        .parse()
        .unwrap_or_else(|_| panic!("no count before {words:?} in {text:?}"))
}

/// The op at the settings `params` gives.
fn expand(params: Value) -> ConfiguredOp {
    ConfiguredOp::new(&ExpandAllTrackViews, params).expect("the op takes the settings")
}

/// A run that adds observations pushes one version with a new base, whose
/// tracks hold every observation they had and the ones the entry counts,
/// among them an image taken out of a shortened track; a second run, which
/// finds nothing to add, pushes a version of the same reconstruction and says
/// so; and an Undo of each restores the value from before.
#[test]
fn an_expansion_pushes_one_version_and_a_run_that_adds_nothing_one_of_the_same_value() {
    let (mut state, id, removed) = expand_state();
    let before = Arc::clone(&state.scene[0].edited().base);
    state.selected_point = Some(PointRef::new(id, 5));

    state
        .start_op(id, &expand(json!({})))
        .expect("the fixture carries keypoints, frames and poses");
    state.finish_background_tasks();

    assert_eq!(versions(&state), 2);
    let node = &state.scene[0];
    let after = Arc::clone(&node.edited().base);
    assert!(
        !Arc::ptr_eq(&before, &after),
        "a bulk edit reused its input's base"
    );
    assert!(node.edited().deleted_points.is_empty() && node.edited().added.points.is_empty());
    assert_eq!(
        node.point_count(),
        POINTS,
        "no point was deleted or created"
    );
    assert_eq!(
        node.history.current_version().label,
        "Expanded the track views of demo"
    );
    // No index moved, so the selection is where it was.
    assert_eq!(state.selected_point, Some(PointRef::new(id, 5)));
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert!(
        entry.text.starts_with("Expanded the track views of demo: "),
        "{}",
        entry.text
    );
    // The node has no `.sift` file, so the run was given that reason and asked
    // the geometry alone.
    assert!(
        entry.text.contains(
            ", all from the geometry; the SIFT index was not asked: no image has a .sift file"
        ),
        "{}",
        entry.text
    );
    // The entry's counts are the value's: every observation the input had
    // is there, and as many more as the entry says were added.
    let added = after.observation_count() - before.observation_count();
    assert!(added > 0, "{}", entry.text);
    let said = count_before(&entry.text, " observation");
    assert_eq!(said, added, "{}", entry.text);
    let mut gained = 0;
    let mut given_back = 0;
    for p in 0..POINTS {
        let (had, has) = (images_of(&before, p), images_of(&after, p));
        assert!(had.iter().all(|image| has.contains(image)), "point {p}");
        gained += usize::from(has.len() > had.len());
        given_back += usize::from(removed.get(p).is_some_and(|image| has.contains(image)));
    }
    assert_eq!(
        count_before(&entry.text, &format!(" of {POINTS} points (")),
        gained,
        "{}",
        entry.text
    );
    assert!(given_back > 0, "no shortened track gained back its image");

    // A second run finds no image the tracks do not observe already that
    // their thresholds take in.
    state
        .start_op(id, &expand(json!({})))
        .expect("the expanded value can be expanded again");
    state.finish_background_tasks();
    assert_eq!(versions(&state), 3);
    assert!(Arc::ptr_eq(&after, &state.scene[0].edited().base));
    // The history's budget counts the statuses that the run kept: the empty
    // overlay alone is a few bytes.
    let version = state.scene[0].history.current_version();
    let kept = version.op_run.as_ref().expect("a run made it").bytes();
    assert!(kept > 100, "{kept}");
    assert!(version.unshared_bytes >= kept, "{}", version.unshared_bytes);
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert!(
        entry.text.starts_with(&format!(
            "Expanded the track views of demo: added 0 observations to 0 of {POINTS} points ("
        )),
        "{}",
        entry.text
    );

    state.undo(id).expect("the second run to take back");
    assert!(Arc::ptr_eq(&after, &state.scene[0].edited().base));
    state.undo(id).expect("the first run to take back");
    assert!(
        Arc::ptr_eq(&before, &state.scene[0].edited().base),
        "Undo did not return to the value before the expansion"
    );
}

/// The geometry's bar reaches the run: at a bar of zero the geometry admits
/// more candidates than at a bar of one.
#[test]
fn the_setting_reaches_the_run() {
    let candidates = |min_relative_zncc: f64| {
        let (mut state, id, _) = expand_state();
        state
            .start_op(
                id,
                &expand(json!({ "geometry": { "min_relative_zncc": min_relative_zncc } })),
            )
            .expect("a bar in range is taken");
        state.finish_background_tasks();
        let entry = newest(&state);
        assert!(!entry.failed, "{}", entry.text);
        count_before(&entry.text, " candidate")
    };
    let (strict, loose) = (candidates(1.0), candidates(0.0));
    assert!(strict < loose, "{strict} at a bar of 1, {loose} at 0");
}

/// A node with a SIFT index gives the run that index. The fixture is
/// the SIFT index's own: a node in a temporary directory with a `.sift` file
/// per image, one patch planted in three of them, and built index
/// files. With the index the one source switched on, the run has candidates,
/// which it can have only from the workspace's index and the `.sift` keypoints
/// the worker reads. Once a `.sift` file is extracted again there is no index
/// of the node's images, so the run builds it, and the node's row has it with no
/// step in between. With no `.sift` file left the run fails, since the node records
/// another feature tool than `sfmtool`, and pushes no version. A node that records
/// `sfmtool` settings of version 1 has nothing to build an index of either: the run
/// is given that reason, asks no source and changes nothing.
#[test]
fn the_node_s_sift_index_reaches_the_run_and_its_absence_is_reported() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let (mut state, id, _) = searchable(dir.path());
    let index_alone = expand(json!({ "geometry": { "enabled": false } }));
    state
        .start_op(id, &index_alone)
        .expect("the fixture carries keypoints, frames and poses");
    state.finish_background_tasks();
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert!(
        entry.text.contains(", all from the SIFT index"),
        "{}",
        entry.text
    );
    assert!(
        count_before(&entry.text, " candidate") > 0,
        "{}",
        entry.text
    );

    let first = index_of(dir.path());

    // Image 2's features extracted again, with no look before the run.
    {
        let recon = state.node(id).expect("loaded").recon();
        write_sift(
            &recon.sift_path_for_image(2).unwrap(),
            &recon.image_set.images[2].name,
            &vec![vec![7u8; 128]; 4],
            &[[10.0, 20.0], [30.0, 40.0], [50.0, 60.0], [70.0, 80.0]],
        );
    }
    state.start_op(id, &index_alone).expect("it can run");
    state.finish_background_tasks();
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    let asked = ", all from the SIFT index";
    assert!(entry.text.contains(asked), "{}", entry.text);
    let second = state.sift_index(id).expect("the row has it").path.clone();
    assert_ne!(second, first);
    assert_eq!(indexes_in(dir.path()).len(), 2);

    std::fs::remove_dir_all(dir.path().join("features")).expect("the .sift files are there");
    let before = versions(&state);
    state.start_op(id, &index_alone).expect("it can be asked");
    state.finish_background_tasks();
    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    for said in [
        "no image has a .sift file of the feature tool 'none'",
        crate::sift_files::SWITCH_SIFT_EXTRACTION,
    ] {
        assert!(entry.text.contains(said), "{}", entry.text);
    }
    // No command extracts for `none`.
    assert!(!entry.text.contains("sfm sift"), "{}", entry.text);
    assert_eq!(versions(&state), before);

    let mut recon = state.node(id).expect("loaded").recon().clone();
    let contents = &mut recon.metadata.workspace.contents;
    contents.feature_tool = "sfmtool".into();
    contents.feature_options = json!({});
    let id = state.append_node(SceneNode::demo(recon));
    let base = Arc::clone(&state.scene[1].edited().base);
    state
        .start_op(id, &index_alone)
        .expect("no index is not a refusal");
    state.finish_background_tasks();
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert!(
        entry.text.contains(
            "(0 candidates); no source was asked: the geometry is switched off, and the SIFT \
             index was not asked: no image has a .sift file"
        ),
        "{}",
        entry.text
    );
    assert_eq!(state.scene[1].history.versions().len(), 2);
    assert!(
        Arc::ptr_eq(&base, &state.scene[1].edited().base),
        "a run that asked nothing made another reconstruction"
    );
    assert!(
        state.sift_index(id).is_none(),
        "the row names an index the run did not find"
    );
}

/// A run finds the index that is in the workspace when it runs, with no step in
/// between that opens it: one that waited behind a run that built the index for
/// another node with the same images asks it, both nodes holding the one open
/// forest, and once the file is deleted a run builds it again.
#[test]
fn a_run_finds_the_index_that_is_there_when_it_runs() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let (mut state, built) = state_in(dir.path());
    with_sift_files(&state, built, [900.0, 500.0]);
    let recon = state.node(built).expect("loaded").recon().clone();
    let id = state.append_node(SceneNode::demo(recon));
    let index_alone = expand(json!({ "geometry": { "enabled": false } }));
    let asked = ", all from the SIFT index";
    let run = |state: &mut AppState| {
        state.start_op(id, &index_alone).expect("it can run");
        state.finish_background_tasks();
        let entry = newest(state);
        assert!(!entry.failed, "{}", entry.text);
        entry.text.clone()
    };

    state.start_op(built, &index_alone).expect("it can run");
    let text = run(&mut state);
    assert!(text.contains(asked), "{text}");
    let forest = |id| &state.sift_index(id).expect("there is one").forest;
    assert!(Arc::ptr_eq(forest(id), forest(built)));

    let path = index_of(dir.path());
    std::fs::remove_file(&path).expect("the build wrote it");
    state.refresh_index_files(id);
    assert!(state.sift_index(id).is_none(), "test setup");
    let text = run(&mut state);
    assert!(text.contains(asked), "{text}");
    assert_eq!(index_of(dir.path()), path);
    assert_eq!(state.sift_index(id).expect("the row has it").path, path);
}

/// A run reads the index's rows as the node's images of the same names. The
/// index the build writes has the fixture's images in their order, and the
/// report over it, with what it says of each point, is also the report over an
/// index with its rows in another order. The fixture's
/// evaluation takes in none of the candidates, so the reconstruction is not
/// compared here: core's test of the run compares it
/// (`crates/sfmtool-core/src/bench/tests/expand_track_views.rs`).
#[test]
fn a_run_reads_the_index_s_rows_by_image_name() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let (mut state, id, _) = searchable(dir.path());
    let index_alone = expand(json!({ "geometry": { "enabled": false } }));
    let report = |state: &mut AppState| {
        state
            .start_op(id, &index_alone)
            .expect("the fixture carries keypoints, frames and poses");
        state.finish_background_tasks();
        let version = state.scene[0].history.current_version();
        let run = version.op_run.as_ref().expect("an op run made it");
        let points = state.scene[0].recon().point_count() as u32;
        let records: Vec<_> = (0..points)
            .map(|p| run.records_of(ElementType::Point, p).expect("held"))
            .collect();
        let report = (run.summary().clone(), records);
        state.undo(id).expect("the run is a version");
        report
    };
    let by_name = report(&mut state);
    assert!(by_name.0["candidates"].as_u64().expect("a count") > 0);

    let row_names = |state: &AppState| {
        let forest = &state.sift_index(id).expect("open").forest;
        forest.image_table().expect("it has one").names.clone()
    };
    let mut names = row_names(&state);
    hold_reversed_index(&mut state, id);
    names.reverse();
    assert_eq!(row_names(&state), names);
    assert_eq!(report(&mut state), by_name);
}

/// Only a run whose settings switch the SIFT index on reads anything of it.
/// With a `.sift` file that cannot be read, under an index the node still
/// holds, such a run fails and names the file, and a run with the
/// source switched off finishes on the geometry. The index is asked for before the
/// photographs, so a cancel that arrives as the look starts is answered with none
/// of them decoded.
#[test]
fn only_a_run_that_asks_the_sift_index_reads_the_keypoints() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use sfmtool_core::progress::Event;

    let dir = tempfile::tempdir().expect("a temporary directory");
    let (state, id, _) = searchable(dir.path());
    let broken = state.scene[0].recon().sift_path_for_image(2).unwrap();
    std::fs::write(&broken, b"not a .sift file").expect("written");
    assert!(state.sift_index(id).is_some());
    let job = |params: Value| {
        let (_, job) = state
            .op_job(id, &expand(params))
            .expect("the fixture carries keypoints, frames and poses");
        job
    };

    let Finished::Failed(why) = job(json!({}))(&Progress::none()) else {
        panic!("a .sift file that cannot be read did not fail the run");
    };
    assert!(
        why.starts_with("Expand all track views of demo refused: "),
        "{why}"
    );
    let name = broken.file_name().expect("a file name").to_string_lossy();
    assert!(why.contains(&*name), "{why}");

    let Finished::RanOp(ran) =
        job(json!({ "sift_index": { "enabled": false } }))(&Progress::none())
    else {
        panic!("a run that does not ask the index read it");
    };
    assert!(
        ran.text.contains(", all from the geometry") && !ran.text.contains("SIFT index"),
        "{}",
        ran.text
    );

    let flag = AtomicBool::new(false);
    let cancel = |event: Event<'_>| {
        if let Event::Enter { phase, .. } = event {
            assert_ne!(phase, "decode images");
            flag.fetch_or(phase == "find the SIFT index", Ordering::Relaxed);
        }
    };
    let finished = job(json!({}))(&Progress::to(&cancel).cancelled_by(&flag));
    assert!(flag.load(Ordering::Relaxed), "no index was looked for");
    assert!(
        matches!(finished, Finished::Cancelled),
        "the look read on after the cancel"
    );
}

/// The answer of the job of a run on `id` at the settings `params`, the names of
/// the phases at its top and the note of its `decode images`.
fn phases_of_a_run(
    state: &AppState,
    id: ReconId,
    params: Value,
) -> (Finished, Vec<String>, String) {
    let (_, job) = state
        .op_job(id, &expand(params))
        .expect("the gate reads no file");
    let collector = Collector::new(false);
    let finished = job(&collector.progress());
    let detail = collector.take();
    let phases = (phase_rows(&detail).iter())
        .filter(|(_, depth, _)| *depth == 0)
        .map(|(name, _, _)| name.to_string())
        .collect();
    let note = phase_note(&detail, "decode images").expect("a note");
    (finished, phases, note.to_string())
}

/// The job asks for the index and then for the photographs inside the op's run,
/// after which come the merge of the pending edits, core's two stages and what the
/// reads cost. What it gives is what core's expansion gives on the merged value
/// with the photographs decoded beforehand. A build is a phase at the top too,
/// which the queue's line names.
#[test]
fn an_expansion_loads_what_it_reads_and_gives_what_core_gives_on_what_is_loaded() {
    let (mut state, id, _) = expand_state();
    state
        .delete_point(PointRef::new(id, 4))
        .expect("a live point");
    let (merged, _) = state.scene[0].edited().materialize();
    let every: Vec<usize> = (0..merged.image_count()).collect();
    let decoded = (state.view_sources_for(id, &every))
        .and_then(|sources| sources.decode(&Progress::none()))
        .expect("every photograph is checked in");
    let (expected, report) = expand_track_views(
        &merged,
        &decoded.views(),
        &RegionPool::for_kernel_call(),
        Err(SiftIndexAbsent::NoFeatures),
        &Default::default(),
        &Progress::none(),
    )
    .expect("the fixture carries keypoints, frames and poses");

    let (finished, phases, note) = phases_of_a_run(&state, id, json!({}));
    let Finished::RanOp(ran) = finished else {
        panic!("the run finished");
    };
    assert_eq!(
        phases,
        [
            "find the SIFT index",
            "decode images",
            "materialise",
            "expand track views",
            "write back",
            "read regions"
        ]
    );
    let found = format!(
        "0 read from disk, {} reused from the cache, cache ",
        every.len()
    );
    assert!(note.starts_with(&found), "{note}");
    let (next, _) = ran.next.expect("an observation was added");
    let content = |recon: &SfmrReconstruction| recon.content_xxh128().unwrap().content_xxh128;
    assert_eq!(content(&next), content(&expected));
    let said = ExpandAllTrackViews::text(&Default::default(), &report).outcome;
    assert!(ran.text.ends_with(&said), "{} / {said}", ran.text);

    let dir = tempfile::tempdir().expect("a temporary directory");
    let (state, id, _) = searchable(dir.path());
    std::fs::remove_file(index_of(dir.path())).expect("the build wrote it");
    let (_, phases, _) = phases_of_a_run(&state, id, json!({}));
    assert_eq!(
        phases[..3],
        ["find the SIFT index", "build SIFT index", "decode images"]
    );
}

#[test]
fn a_pending_point_edit_is_folded_in_and_the_selection_follows_it() {
    let (mut state, id, _) = expand_state();
    // A point whose track was not shortened, so the shortened ones are
    // still there to gain an observation.
    state
        .delete_point(PointRef::new(id, 4))
        .expect("a live point");
    state.selected_point = Some(PointRef::new(id, 5));

    state
        .start_op(id, &expand(json!({})))
        .expect("the fixture carries keypoints, frames and poses");
    state.finish_background_tasks();

    let node = &state.scene[0];
    assert!(!newest(&state).failed, "{}", newest(&state).text);
    assert_eq!(versions(&state), 3);
    assert!(
        node.edited().deleted_points.is_empty(),
        "the overlay was kept"
    );
    assert_eq!(node.edited().base.point_count(), POINTS - 1);
    assert_eq!(state.selected_point, Some(PointRef::new(id, 4)));
}

/// A cancel that arrives while the op runs ends the job as cancelled, not
/// as a failure: the flag is set as the run enters `expand track views`,
/// after its load, so it is core's cancel that the op turns into the
/// `OpError::Cancelled` the job answers.
#[test]
fn a_cancel_inside_the_op_ends_the_job_as_cancelled() {
    use std::sync::atomic::{AtomicBool, Ordering};

    use sfmtool_core::progress::Event;

    let (state, id, _) = expand_state();
    let (_, job) = state
        .op_job(id, &expand(json!({})))
        .expect("the fixture carries keypoints, frames and poses");
    let flag = AtomicBool::new(false);
    let cancel = |event: Event<'_>| {
        if matches!(event, Event::Enter { phase, .. } if phase == "expand track views") {
            flag.store(true, Ordering::Relaxed);
        }
    };
    let finished = job(&Progress::to(&cancel).cancelled_by(&flag));
    assert!(flag.load(Ordering::Relaxed), "the run never entered the op");
    assert!(
        matches!(finished, Finished::Cancelled),
        "a cancel inside the op did not end the job as cancelled"
    );
}

#[test]
fn a_photograph_that_cannot_be_read_fails_the_run_and_names_the_image() {
    let mut recon = shortened().0.clone();
    // An image no track of the fixture need observe: the run reads every
    // image, since a point's search renders its patch in each that could
    // see it.
    let name = "no_such_photograph.jpg".to_string();
    recon.image_set.images[1].name = name.clone();
    let (mut state, id) = state_of(recon);
    state
        .start_op(id, &expand(json!({})))
        .expect("the gate reads no photograph");
    state.finish_background_tasks();

    assert_eq!(versions(&state), 1);
    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    assert!(
        entry
            .text
            .starts_with("Expand all track views of demo refused: "),
        "{}",
        entry.text
    );
    assert!(
        entry.text.contains(&format!("Cannot read {name}.")),
        "{}",
        entry.text
    );
}

#[test]
fn a_reconstruction_with_no_keypoints_is_refused_in_the_menu_s_own_words() {
    let (mut state, id) = state_of(crate::test_support::without_inline_keypoints(
        SfmrReconstruction::demo(16),
    ));
    let why = super::op_refusal(&state.scene[0], None, &expand(json!({})))
        .expect("the value carries no keypoints");
    assert!(why.contains("convert it to embedded patches"), "{why}");
    assert!(why.starts_with("Expanding the track views"), "{why}");
    let refused = state
        .start_op(id, &expand(json!({})))
        .expect_err("with no keypoints there is no observation to add");
    assert!(
        refused.starts_with("Expand all track views of demo refused: "),
        "{refused}"
    );
    assert!(refused.contains(&why), "{refused}");
    assert_eq!(versions(&state), 1);
    assert!(newest(&state).failed);
}

/// The version keeps what the run reported: the totals in the summary, the
/// count in the place of the statuses, and the status of each point, which for
/// the shortened ones names the image given back. A point the run has no
/// status for has a null.
#[test]
fn a_run_s_values_are_kept_with_the_version_it_made() {
    let (mut state, id, removed) = expand_state();
    state.start_op(id, &expand(json!({}))).expect("it can run");
    state.finish_background_tasks();

    let versions = state.scene[0].history.versions();
    assert!(versions[0].op_run.is_none());
    let run = versions[1].op_run.as_ref().expect("an op run made it");
    assert_eq!(run.op.id(), "expand_all_track_views");
    let summary = run.summary();
    assert_eq!(summary["points"], json!({ "count": POINTS }));
    let outcome = |p: usize| {
        let records = run.records_of(ElementType::Point, p as u32).expect("held");
        assert_eq!(records.keys().collect::<Vec<_>>(), ["points"]);
        records["points"]["outcome"].clone()
    };
    let added: u64 = (0..POINTS)
        .filter_map(|p| outcome(p)["added"].as_u64())
        .sum();
    assert!(added > 0);
    assert_eq!(summary["added"], added);
    let given_back = (removed.iter().enumerate())
        .filter(|&(p, image)| {
            let images = outcome(p)["added_images"].clone();
            images
                .as_array()
                .is_some_and(|images| images.contains(&json!(image)))
        })
        .count();
    assert!(given_back > 0, "no status names the image given back");
    assert_eq!(
        run.records_of(ElementType::Point, POINTS as u32)
            .expect("held")["points"],
        Value::Null
    );
}
