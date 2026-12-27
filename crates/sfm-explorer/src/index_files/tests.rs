// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The index-files build as one operation: what it builds when, what it
//! reports, and what a stop or a failure in its second half leaves.
//!
//! Over the SIFT index's workspace fixture ([`crate::sift_index::tests`]).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
use sfmtool_core::progress::{Event, Progress};

use super::{IndexFileState, BUILD_INDEX_FILES, REBUILD_INDEX_FILES};
use crate::background::{Finished, IndexFilesEnd};
use crate::sift_index::tests::{index_of, searchable, state_in, with_sift_files};

/// A node with `.sift` files and photographs and neither index file yet.
fn unbuilt(dir: &std::path::Path) -> (crate::state::AppState, crate::scene::ReconId) {
    let (state, id) = state_in(dir);
    with_sift_files(&state, id, [900.0, 500.0]);
    (state, id)
}

/// The entry reads *Build* on a node with neither file and *Rebuild* once
/// either is there. The rebuild of two current files writes both again, each in
/// its place, over the index that is open.
#[test]
fn the_build_entry_reads_build_then_rebuild() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = unbuilt(dir.path());
    state.refresh_index_files(id);
    assert_eq!(state.index_files_build_label(id), BUILD_INDEX_FILES);
    state.start_build_index_files(id).expect("it starts");
    state.finish_background_tasks();
    assert_eq!(state.index_files_build_label(id), REBUILD_INDEX_FILES);

    let first = state.sift_index(id).expect("built").clone();
    state.start_build_index_files(id).expect("it starts");
    state.finish_background_tasks();
    let again = state.sift_index(id).expect("rebuilt");
    assert!(
        !Arc::ptr_eq(&again.forest, &first.forest),
        "the open index was kept"
    );
    assert_eq!(again.path, first.path);
    assert_eq!(index_of(dir.path()), first.path);
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Current);
}

/// One build makes both files, opens both, and both read current.
#[test]
fn one_build_makes_both_files_and_both_read_current() {
    let dir = tempfile::tempdir().unwrap();
    let (state, id, _) = searchable(dir.path());
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Current);
    assert!(index_of(dir.path()).is_file());
    assert!(dir.path().join("demo-cluster-patches.matches").is_file());
    assert!(
        state.action_log.entries().any(|entry| entry
            .text
            .starts_with("Built the index files of demo")
            && entry.text.contains(" not evaluated (")
            && entry
                .text
                .contains(" of them with an affine shape elongated past 16)")),
        "the build writes one row naming both files, and how many members were not \
         evaluated and how many of those for their elongation"
    );
}

/// With a current index and no cluster patches, the build keeps the index and
/// makes only the cluster patches, from the index that is open.
#[test]
fn a_build_with_a_current_index_keeps_it_and_makes_the_cluster_patches() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let patches = state.cluster_patches(id).expect("built").path.clone();
    let before = std::fs::read(index_of(dir.path())).unwrap();
    std::fs::remove_file(&patches).unwrap();
    state.close_index_files(id).expect("both are open");
    state
        .open_index_files(id, None, None)
        .expect("the index is there");
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);

    let job = state.build_index_files_job(id).expect("it can build");
    let finished = job(&Progress::none());
    let Finished::IndexFiles {
        index,
        cluster_patches,
        end: IndexFilesEnd::Built(text),
    } = finished
    else {
        panic!("the build did not finish");
    };
    assert!(index.is_none(), "a current index was built again");
    assert_eq!(cluster_patches.as_deref(), Some(patches.as_path()));
    assert!(text.contains("already there"), "{text}");
    assert_eq!(std::fs::read(index_of(dir.path())).unwrap(), before);
    state.install_index_files(id, index, cluster_patches);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Current);
}

/// With features extracted again since the build, the build makes the index of
/// the features as they are now, beside the one that is there, and the cluster
/// patches from it.
#[test]
fn a_build_after_the_features_changed_makes_both() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let first = index_of(dir.path());
    {
        let recon = state.node(id).expect("loaded").recon();
        crate::sift_index::tests::write_sift(
            &recon.sift_path_for_image(2),
            &recon.image_set.images[2].name,
            &vec![vec![5u8; 128]; 30],
            &(0..30)
                .map(|i| [100.0 + 10.0 * f64::from(i), 300.0])
                .collect::<Vec<_>>(),
        );
    }
    state
        .open_index_files(id, None, None)
        .expect("the cluster patches open again");
    assert_eq!(state.sift_index_state(id), IndexFileState::None);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Stale);

    state.start_build_index_files(id).expect("it starts");
    state.finish_background_tasks();
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Current);
    let indexes = crate::sift_index::tests::indexes_in(dir.path());
    assert_eq!(indexes.len(), 2);
    assert!(indexes.contains(&first));
    assert_ne!(state.sift_index(id).expect("open").path, first);
}

/// The bar moves through both halves: fractions inside the index's eighth and
/// inside the cluster patches' seven eighths, under the phases of each, and
/// the build ends at its end.
#[test]
fn the_build_reports_through_both_halves() {
    let dir = tempfile::tempdir().unwrap();
    let (state, id) = unbuilt(dir.path());
    let job = state.build_index_files_job(id).expect("it can build");
    let fractions = Mutex::new(Vec::new());
    let phases = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| match event {
        Event::Fraction { of_whole } => fractions.lock().unwrap().push(of_whole),
        Event::Enter { phase, .. } => phases.lock().unwrap().push(phase.to_string()),
        _ => {}
    };
    let finished = job(&Progress::to(&sink));
    assert!(
        matches!(
            finished,
            Finished::IndexFiles {
                end: IndexFilesEnd::Built(_),
                ..
            }
        ),
        "the build did not finish"
    );
    let fractions = fractions.into_inner().unwrap();
    let phases = phases.into_inner().unwrap();
    assert!(
        fractions.iter().any(|f| *f > 0.0 && *f < 0.125),
        "the index reported nothing: {fractions:?}"
    );
    assert!(
        fractions.iter().any(|f| *f > 0.125 && *f < 1.0),
        "the cluster patches reported nothing: {fractions:?}"
    );
    assert_eq!(fractions.last().copied(), Some(1.0), "{fractions:?}");
    for phase in [
        "read descriptors",
        "build forest",
        "write index",
        "count features",
        "cluster features",
        "neighbour search",
        "clustering",
        "read photographs",
        "refine patches",
        "write cluster patches",
    ] {
        assert!(
            phases.iter().any(|p| p == phase),
            "{phase} was not reported: {phases:?}"
        );
    }
}

/// A cancel in the cluster half, as it starts to cluster the features or in
/// the clustering after its search, stops it, writes no cluster patches, and
/// hands back the index the first half wrote, so the node opens the file now
/// on disk.
#[test]
fn a_cancel_in_the_cluster_half_keeps_the_index_it_wrote() {
    for phase in ["cluster features", "clustering"] {
        a_cancel_as_a_phase_opens_keeps_the_index(phase);
    }
}

fn a_cancel_as_a_phase_opens_keeps_the_index(cancelled_in: &str) {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = unbuilt(dir.path());
    let job = state.build_index_files_job(id).expect("it can build");
    let flag = AtomicBool::new(false);
    let sink = |event: Event<'_>| {
        if matches!(event, Event::Enter { phase, .. } if phase == cancelled_in) {
            flag.store(true, Ordering::Relaxed);
        }
    };
    let finished = job(&Progress::to(&sink).cancelled_by(&flag));
    let Finished::IndexFiles {
        index,
        cluster_patches,
        end: IndexFilesEnd::Cancelled,
    } = finished
    else {
        panic!("the build did not stop in its cluster half");
    };
    assert!(index.is_some(), "the index it wrote was not handed back");
    assert!(cluster_patches.is_none());
    assert!(index_of(dir.path()).is_file());
    assert!(!dir.path().join("demo-cluster-patches.matches").exists());
    state.install_index_files(id, index, cluster_patches);
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);
}

/// A photograph that cannot be read fails the cluster half naming it, and the
/// index the build wrote is still handed back.
#[test]
fn a_missing_photograph_fails_the_cluster_half_naming_it() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = unbuilt(dir.path());
    let missing = {
        let recon = state.node(id).expect("loaded").recon();
        recon.workspace_dir.join(&recon.image_set.images[4].name)
    };
    std::fs::remove_file(&missing).unwrap();
    state.start_build_index_files(id).expect("it starts");
    state.finish_background_tasks();
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);
    let failed = state
        .action_log
        .entries()
        .find(|entry| entry.text.contains("could not build the cluster patches"))
        .expect("the failure is a row");
    assert!(
        failed.text.contains(&missing.display().to_string()),
        "{}",
        failed.text
    );
}

/// Run `state`'s build job to its end and hand back the `read photographs`
/// phase's note and how the build ended.
fn build_with_note(
    state: &crate::state::AppState,
    id: crate::scene::ReconId,
) -> (String, Finished) {
    let job = state.build_index_files_job(id).expect("it can build");
    let note = Mutex::new(None);
    let sink = |event: Event<'_>| {
        if let Event::Leave {
            phase: "read photographs",
            note: Some(text),
            ..
        } = event
        {
            *note.lock().unwrap() = Some(text.to_string());
        }
    };
    let finished = job(&Progress::to(&sink));
    let note = note.into_inner().unwrap().expect("the phase wrote a note");
    (note, finished)
}

/// The cluster half reads its photographs through the viewer's cache: the
/// first build decodes each once and leaves it there, and a second build
/// decodes none of them again, which its note and the cache's count of
/// decodes both say.
#[test]
fn the_cluster_half_reads_its_photographs_through_the_cache() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = unbuilt(dir.path());
    // A budget of its own, so the test does not depend on the environment's.
    state.photographs = std::sync::Arc::new(PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    }));
    let paths: Vec<std::path::PathBuf> = {
        let recon = state.node(id).expect("loaded").recon();
        recon
            .image_set
            .images
            .iter()
            .map(|image| recon.workspace_dir.join(&image.name))
            .collect()
    };
    let n = paths.len();

    let (note, finished) = build_with_note(&state, id);
    assert!(
        matches!(
            finished,
            Finished::IndexFiles {
                end: IndexFilesEnd::Built(_),
                ..
            }
        ),
        "the first build did not finish"
    );
    assert!(
        note.starts_with(&format!(
            "{n} read from disk, 0 reused from the cache, cache "
        )),
        "{note}"
    );
    for path in &paths {
        assert!(
            state.photographs.peek(path).is_some(),
            "{} was not left in the cache",
            path.display()
        );
    }
    let decodes = state.photographs.stats().misses;
    assert_eq!(decodes, n as u64, "each photograph is decoded once");

    let (note, finished) = build_with_note(&state, id);
    assert!(
        matches!(
            finished,
            Finished::IndexFiles {
                end: IndexFilesEnd::Built(_),
                ..
            }
        ),
        "the second build did not finish"
    );
    assert!(
        note.starts_with(&format!(
            "0 read from disk, {n} reused from the cache, cache "
        )),
        "{note}"
    );
    assert_eq!(
        state.photographs.stats().misses,
        decodes,
        "the second build decoded a photograph again"
    );
}

/// The sentence a build of `state`'s node fails its cluster half with.
fn cluster_failure(state: &crate::state::AppState, id: crate::scene::ReconId) -> String {
    let (_, finished) = build_with_note(state, id);
    let Finished::IndexFiles {
        end: IndexFilesEnd::Failed(why),
        cluster_patches,
        ..
    } = finished
    else {
        panic!("the build did not fail");
    };
    assert!(cluster_patches.is_none());
    why
}

/// A photograph the cache refuses from its header, for a side over 65535 px,
/// fails the cluster half with the cache's sentence naming it.
#[test]
fn a_photograph_too_large_for_the_cache_fails_the_cluster_half() {
    let dir = tempfile::tempdir().unwrap();
    let (state, id) = unbuilt(dir.path());
    let large = {
        let recon = state.node(id).expect("loaded").recon();
        recon.workspace_dir.join(&recon.image_set.images[4].name)
    };
    // A PNG whatever the extension: the cache reads the format off the file.
    image::save_buffer_with_format(
        &large,
        &vec![0u8; 65_536 * 3],
        65_536,
        1,
        image::ExtendedColorType::Rgb8,
        image::ImageFormat::Png,
    )
    .unwrap();
    let why = cluster_failure(&state, id);
    let expected = format!("Built the SIFT index {}", index_of(dir.path()).display());
    assert!(why.starts_with(&expected), "{why}");
    assert!(
        why.ends_with(&format!(
            "could not build the cluster patches: Cannot read a photograph: {} is 65536 x 1, \
             and a photograph with a side over 65535 px cannot be read",
            large.display()
        )),
        "{why}"
    );
}

/// A photograph the cache cannot decode fails the cluster half naming it, with
/// the decoder's reason the cache remembered.
#[test]
fn an_undecodable_photograph_fails_the_cluster_half_naming_it() {
    let dir = tempfile::tempdir().unwrap();
    let (state, id) = unbuilt(dir.path());
    let broken = {
        let recon = state.node(id).expect("loaded").recon();
        recon.workspace_dir.join(&recon.image_set.images[7].name)
    };
    std::fs::write(&broken, b"not a photograph").unwrap();
    let why = cluster_failure(&state, id);
    let prefix = format!(
        "could not build the cluster patches: Cannot read a photograph: {}: ",
        broken.display()
    );
    let at = why.find(&prefix).unwrap_or_else(|| panic!("{why}"));
    assert!(
        why.len() > at + prefix.len(),
        "the decoder's reason is missing: {why}"
    );
}

/// Opening names a file that has to open, and closing has to have something
/// to close.
#[test]
fn open_and_close_refuse_when_there_is_nothing_to_do() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    let why = state
        .open_index_files(id, None, None)
        .expect_err("neither file is there");
    assert!(why.contains("No index file of demo"), "{why}");
    let why = state
        .open_index_files(id, Some(dir.path().join("missing.kdf")), None)
        .expect_err("a named file has to open");
    assert!(why.starts_with("Cannot open"), "{why}");
    let why = state.close_index_files(id).expect_err("nothing is open");
    assert!(why.contains("No index file is open"), "{why}");
}

/// A file opened by a path spelled another way is kept spelled as the build
/// spells it, so the tree, the wire and the Action Log say one path for one
/// file whichever way it was opened.
///
/// The path is written with `/` and a `.` component: on Windows that mixes
/// the separators, as a native dialog's or a wire caller's path can, and on
/// every platform the `.` is a spelling the build never produces.
#[test]
fn a_file_opened_by_another_spelling_is_kept_as_the_build_spells_it() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let built_index = state.sift_index(id).expect("built").path.clone();
    let built_patches = state.cluster_patches(id).expect("built").path.clone();
    state.close_index_files(id).expect("both are open");

    let spelled = |path: &std::path::Path| {
        std::path::PathBuf::from(format!(
            "{}/./{}",
            path.parent().expect("a directory").display(),
            path.file_name().expect("a file").to_string_lossy()
        ))
    };
    let index = spelled(&built_index);
    let patches = spelled(&built_patches);
    assert_ne!(index.as_os_str(), built_index.as_os_str());
    assert_ne!(patches.as_os_str(), built_patches.as_os_str());
    state
        .open_index_files(id, Some(index), Some(patches))
        .expect("both open");
    assert_eq!(
        state.sift_index(id).expect("open").path.as_os_str(),
        built_index.as_os_str()
    );
    assert_eq!(
        state.cluster_patches(id).expect("open").path.as_os_str(),
        built_patches.as_os_str()
    );
    let rows: Vec<&str> = state
        .action_log
        .entries()
        .rev()
        .take(2)
        .map(|entry| entry.text.as_str())
        .collect();
    let named = |path: &std::path::Path| format!("of demo: {}", path.display());
    assert!(rows[1].contains(&named(&built_index)), "{rows:?}");
    assert!(rows[0].contains(&named(&built_patches)), "{rows:?}");
}

/// Every refusal that names the build as its remedy names the first step
/// missing, through one sentence: *Build SIFT Files* before the build on a
/// node none of whose images has a `.sift` file, why those cannot be built
/// when they cannot, and the build alone, under its present name, once there
/// is a `.sift` file to index.
#[test]
fn the_remedy_names_the_first_missing_step() {
    use crate::sift_files::{BUILD_SIFT_FILES, SWITCH_AND_BUILD_SIFT_FILES};
    let row = "(the Index Files row in the Scene tree)";

    // No `.sift` file, and the fixture's `none` tool switches and builds them.
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    let sift = SWITCH_AND_BUILD_SIFT_FILES;
    assert_eq!(state.sift_files_build_label(id), sift);
    let chain = format!(
        "No .sift file of demo could be found to index: {sift} and then {BUILD_INDEX_FILES} \
         {row} make it."
    );
    assert_eq!(state.index_files_remedy(id, "it"), chain);
    let resect = state.resect_cluster_patches_refusal(id).expect("none open");
    assert!(resect.ends_with(&chain), "{resect}");
    // The build's own greyed entry names the step before it.
    let build = state
        .build_index_files_refusal(id)
        .expect("nothing to index");
    assert!(
        build.ends_with(&format!("{sift} {row} makes them.")),
        "{build}"
    );
    for refusal in [
        state.sift_index_search_refusal(id).expect("no index"),
        state.index_files_note(id).expect("neither file"),
    ] {
        let at = |text: &str| refusal.find(text).unwrap_or_else(|| panic!("{refusal}"));
        assert!(at(sift) < at(BUILD_INDEX_FILES), "{refusal}");
    }

    // Version 1 `sfmtool` settings: no `.sift` file can be built, which is
    // the step to tell, and neither build is named.
    let contents = &mut state.scene[0].recon_mut().metadata.workspace.contents;
    contents.feature_tool = "sfmtool".into();
    contents.feature_options = serde_json::json!({});
    let remedy = state.index_files_remedy(id, "it");
    assert!(remedy.contains("version 1 sfmtool settings"), "{remedy}");
    assert!(!remedy.contains(BUILD_SIFT_FILES), "{remedy}");
    assert!(!remedy.contains(BUILD_INDEX_FILES), "{remedy}");
    let build = state
        .build_index_files_refusal(id)
        .expect("nothing to index");
    assert!(build.contains("version 1 sfmtool settings"), "{build}");

    // One `.sift` file is enough to index, and the build alone is named, as
    // *Rebuild* once a cluster-patches file is open. Over the resection
    // fixture, whose tracks make a file of clusters.
    let dir = tempfile::tempdir().unwrap();
    let mut state = crate::state::AppState::new();
    let mut node = crate::scene_graph::tests::resectable_node("/runs/run_a.sfmr");
    node.path = Some(dir.path().join("run_a.sfmr"));
    node.recon_mut().workspace_dir = dir.path().to_path_buf();
    state.append_node(node);
    let id = state.scene[0].id;
    let path = state.node(id).unwrap().recon().sift_path_for_image(0);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(&path, b"").unwrap();
    let plain = format!("{BUILD_INDEX_FILES} {row} makes it.");
    assert_eq!(state.index_files_remedy(id, "it"), plain);
    let resect = state.resect_cluster_patches_refusal(id).expect("none open");
    assert!(resect.ends_with(&plain), "{resect}");
    assert_eq!(state.build_index_files_refusal(id), None);
    let patches = dir.path().join("run_a-cluster-patches.matches");
    crate::resect::tests::write_cluster_patches_like_tracks(
        state.node(id).unwrap().recon(),
        &patches,
    );
    state.adopt_current_cluster_patches(id, patches);
    state.mark_cluster_patches_stale(id, "It covers other images.");
    let resect = state.resect_cluster_patches_refusal(id).expect("stale");
    assert!(
        resect.ends_with(&format!("{REBUILD_INDEX_FILES} {row} makes it.")),
        "{resect}"
    );
}

/// Each row's *Open...* dialog opens in the directory of the file of its kind
/// the node holds open. With none open, the SIFT Index row's opens in the
/// workspace's index directory once there is one, and beside the node's
/// `.sfmr` before that, where the Cluster Patches row's does; a node from no
/// file names no directory.
#[test]
fn the_open_dialogs_start_where_the_files_are() {
    let dir = tempfile::tempdir().unwrap();
    let (state, id) = state_in(dir.path());
    let beside = Some(dir.path().to_path_buf());
    assert_eq!(state.sift_index_dialog_directory(id), beside);
    assert_eq!(state.cluster_patches_dialog_directory(id), beside);

    // Each file opened by hand from another directory moves its own row's
    // dialog there and leaves the other's.
    let (mut state, id, _) = searchable(dir.path());
    let indexes = Some(dir.path().join(".sfm-sift-indexes"));
    let elsewhere = dir.path().join("elsewhere");
    std::fs::create_dir(&elsewhere).unwrap();
    let index = elsewhere.join("other.kdf");
    std::fs::copy(&state.sift_index(id).expect("built").path, &index).unwrap();
    let patches = elsewhere.join("other.matches");
    std::fs::copy(&state.cluster_patches(id).expect("built").path, &patches).unwrap();
    let directories = |state: &crate::state::AppState| {
        [
            state.sift_index_dialog_directory(id),
            state.cluster_patches_dialog_directory(id),
        ]
    };
    let elsewhere = Some(elsewhere);
    state
        .open_index_files(id, Some(index), None)
        .expect("the copy opens");
    assert_eq!(directories(&state), [elsewhere.clone(), beside.clone()]);
    state
        .open_index_files(id, None, Some(patches))
        .expect("the copy opens");
    assert_eq!(directories(&state), [indexes.clone(), elsewhere]);
    state.close_index_files(id).expect("both are open");
    assert_eq!(directories(&state), [indexes, beside]);

    let mut bare = crate::state::AppState::new();
    let demo = bare.append_node(crate::scene::SceneNode::demo(
        sfmtool_core::SfmrReconstruction::demo(16),
    ));
    assert_eq!(bare.sift_index_dialog_directory(demo), None);
    assert_eq!(bare.cluster_patches_dialog_directory(demo), None);
}
