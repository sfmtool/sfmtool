// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The request for both index files: what it builds, what it reports, what a
//! stop or a failure in the cluster patches leaves, and what a run is told that
//! could build nothing.
//!
//! Over the SIFT index's workspace fixture ([`crate::sift_index::tests`]).

mod steps;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
use sfmtool_core::progress::{Event, Progress};

use super::*;
use crate::cluster_patches::tests::{cluster_patches_in, patches_of};
use crate::resect::tests::take_cluster_patches;
use crate::sift_index::tests::{index_of, searchable, state_in, with_sift_files};

/// Have the workspace's cache build what is missing of `id`'s index files, as
/// the run of a step that reads both does, and look for them.
pub(crate) fn build_index_files(state: &mut AppState, id: ReconId) {
    let files = files_of(state, id, &Progress::none());
    let Ok(files) = files else {
        panic!("a request that nothing cancels ends");
    };
    files.sift_index.expect("there are features to index");
    files.clusters.expect("there are features to cluster");
    state.look_for_index_files(id);
}

/// Have the workspace's cache build the SIFT index of `id` alone, for a node with no
/// photographs to make cluster patches from, and look for it.
pub(crate) fn build_sift_index(state: &mut AppState, id: ReconId) {
    let request = state.index_files_request(id).expect("loaded");
    let built = request.sift_index_and_rest(&Progress::none());
    assert!(built.is_ok(), "there are features to index");
    state.look_for_index_files(id);
}

/// What the request for both files of `id` comes to.
fn files_of(
    state: &AppState,
    id: ReconId,
    progress: &Progress<'_>,
) -> Result<IndexFiles, Box<Finished>> {
    let request = state.index_files_request(id).expect("loaded");
    request.both_and_rest(progress).map(|(files, _)| files)
}

/// A node with `.sift` files and photographs and neither index file yet.
fn unbuilt(dir: &std::path::Path) -> (AppState, ReconId) {
    let (state, id) = state_in(dir);
    with_sift_files(&state, id, [900.0, 500.0]);
    (state, id)
}

/// One request makes both files, and the node's rows then read current.
#[test]
fn one_request_makes_both_files_and_both_read_current() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = unbuilt(dir.path());
    state.refresh_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::None);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);

    build_index_files(&mut state, id);
    assert!(index_of(dir.path()).is_file());
    assert!(patches_of(dir.path()).is_file());
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Current);
}

/// With an index there and no cluster patches, the request keeps the index and
/// makes only the cluster patches, from the index that is there.
#[test]
fn a_request_with_an_index_there_keeps_it_and_makes_the_cluster_patches() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = searchable(dir.path());
    let patches = state.cluster_patches(id).expect("built").path.clone();
    let index = index_of(dir.path());
    let state_of = |path: &std::path::Path| {
        let written = std::fs::metadata(path).unwrap().modified().unwrap();
        (std::fs::read(path).unwrap(), written)
    };
    let before = state_of(&index);
    take_cluster_patches(&mut state, id, &patches);

    build_index_files(&mut state, id);
    assert!(patches.is_file());
    assert!(state_of(&index) == before, "the index was built again");
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Current);
}

/// With features extracted again since the build, the request makes the index of
/// the features as they are now, beside the one that is there, and the cluster
/// patches from it.
#[test]
fn a_request_after_the_features_changed_makes_both() {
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
    state.look_for_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::None);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);

    build_index_files(&mut state, id);
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Current);
    let indexes = crate::sift_index::tests::indexes_in(dir.path());
    assert_eq!(indexes.len(), 2);
    assert!(indexes.contains(&first));
    assert_ne!(state.sift_index(id).expect("open").path, first);
}

/// The bar moves through both builds: fractions inside the index's eighth and
/// inside the cluster patches' seven eighths of the three quarters that a build
/// is given, under the phases of each, and the build ends at its end.
#[test]
fn the_request_reports_through_both_builds() {
    let dir = tempfile::tempdir().unwrap();
    let (state, id) = unbuilt(dir.path());
    let fractions = Mutex::new(Vec::new());
    let phases = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| match event {
        Event::Fraction { of_whole } => fractions.lock().unwrap().push(of_whole),
        Event::Enter { phase, .. } => phases.lock().unwrap().push(phase.to_string()),
        _ => {}
    };
    assert!(files_of(&state, id, &Progress::to(&sink)).is_ok());
    let fractions = fractions.into_inner().unwrap();
    let phases = phases.into_inner().unwrap();
    let index_end = 0.75 * 0.125;
    assert!(
        fractions.iter().any(|f| *f > 0.0 && *f < index_end),
        "the index reported nothing: {fractions:?}"
    );
    assert!(
        fractions.iter().any(|f| *f > index_end && *f < 0.75),
        "the cluster patches reported nothing: {fractions:?}"
    );
    assert_eq!(fractions.last().copied(), Some(0.75), "{fractions:?}");
    for phase in [
        "build SIFT index",
        "read descriptors",
        "build forest",
        "write index",
        "build cluster patches",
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

/// A cancel in the build of the cluster patches, as it starts to cluster the
/// features or in the clustering after its search, stops the run and writes no
/// cluster patches. The index that was built before it stays, and the node finds
/// it.
#[test]
fn a_cancel_in_the_cluster_patches_keeps_the_index_it_wrote() {
    for phase in ["cluster features", "clustering"] {
        a_cancel_as_a_phase_opens_keeps_the_index(phase);
    }
}

fn a_cancel_as_a_phase_opens_keeps_the_index(cancelled_in: &str) {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = unbuilt(dir.path());
    let flag = AtomicBool::new(false);
    let sink = |event: Event<'_>| {
        if matches!(event, Event::Enter { phase, .. } if phase == cancelled_in) {
            flag.store(true, Ordering::Relaxed);
        }
    };
    let end = files_of(&state, id, &Progress::to(&sink).cancelled_by(&flag)).err();
    assert!(
        matches!(end.as_deref(), Some(Finished::Cancelled)),
        "the run did not stop in {cancelled_in}"
    );
    assert!(index_of(dir.path()).is_file());
    assert_eq!(cluster_patches_in(dir.path()), Vec::<PathBuf>::new());
    state.look_for_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);
}

/// Run the request for both files of `id` and hand back the `read photographs`
/// phase's note and what it came to.
fn files_with_note(state: &AppState, id: ReconId) -> (String, IndexFiles) {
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
    let Ok(files) = files_of(state, id, &Progress::to(&sink)) else {
        panic!("nothing cancels it");
    };
    let note = note.into_inner().unwrap().expect("the phase wrote a note");
    (note, files)
}

/// The build of the cluster patches reads its photographs through the viewer's
/// cache: the first build decodes each once and leaves it there, and a second
/// one, with the file gone, decodes none of them again, which its note and the
/// cache's count of decodes both say.
#[test]
fn the_cluster_patches_read_their_photographs_through_the_cache() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = unbuilt(dir.path());
    // A budget of its own, so the test does not depend on the environment's.
    state.photographs = Arc::new(PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    }));
    // The photographs of the images in the index: the one image with no `.sift`
    // file is in no cluster, and its photograph is not read.
    let (indexed, left_out): (Vec<usize>, Vec<usize>) = {
        let recon = state.node(id).expect("loaded").recon();
        (0..recon.image_set.images.len())
            .partition(|&image| recon.sift_path_for_image(image).is_file())
    };
    let path_of = |image: usize| {
        let recon = state.node(id).expect("loaded").recon();
        (recon.workspace_dir).join(&recon.image_set.images[image].name)
    };
    let paths: Vec<PathBuf> = indexed.into_iter().map(path_of).collect();
    let left_out: Vec<PathBuf> = left_out.into_iter().map(path_of).collect();
    assert_eq!(left_out.len(), 1);
    let n = paths.len();

    let (note, files) = files_with_note(&state, id);
    assert!(files.clusters.is_ok(), "the first build did not finish");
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
    assert!(state.photographs.peek(&left_out[0]).is_none());
    let decodes = state.photographs.stats().misses;
    assert_eq!(decodes, n as u64, "each photograph is decoded once");

    std::fs::remove_file(patches_of(dir.path())).unwrap();
    let (note, files) = files_with_note(&state, id);
    assert!(files.clusters.is_ok(), "the second build did not finish");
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

/// Why a run over a node whose image 4 has the photograph that `spoil` leaves at
/// its path goes without the cluster patches, and that path. The index is built
/// and the run has it.
fn why_no_clusters(spoil: impl FnOnce(&std::path::Path)) -> (String, PathBuf) {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = unbuilt(dir.path());
    let photograph = {
        let recon = state.node(id).expect("loaded").recon();
        recon.workspace_dir.join(&recon.image_set.images[4].name)
    };
    spoil(&photograph);
    let Ok(files) = files_of(&state, id, &Progress::none()) else {
        panic!("nothing cancels it");
    };
    assert!(files.sift_index.is_ok());
    state.look_for_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::None);
    (files.clusters.expect_err("no file is built"), photograph)
}

/// A photograph that is not there leaves a run without the cluster patches,
/// naming it, and with the index.
#[test]
fn a_missing_photograph_leaves_no_cluster_patches_and_is_named() {
    let (why, missing) = why_no_clusters(|path| std::fs::remove_file(path).unwrap());
    assert!(why.contains(&missing.display().to_string()), "{why}");
}

/// A photograph the cache refuses from its header, for a side over 65535 px,
/// does the same with the cache's sentence.
#[test]
fn a_photograph_too_large_for_the_cache_is_named() {
    let (why, large) = why_no_clusters(|path| {
        // A PNG whatever the extension: the cache reads the format off the file.
        image::save_buffer_with_format(
            path,
            &vec![0u8; 65_536 * 3],
            65_536,
            1,
            image::ExtendedColorType::Rgb8,
            image::ImageFormat::Png,
        )
        .unwrap();
    });
    assert_eq!(
        why,
        format!(
            "Cannot read a photograph: {} is 65536 x 1, and a photograph with a side over \
             65535 px cannot be read",
            large.display()
        )
    );
}

/// A photograph the cache cannot decode does the same, with the decoder's reason
/// the cache remembered.
#[test]
fn an_undecodable_photograph_is_named_with_the_decoder_s_reason() {
    let (why, broken) = why_no_clusters(|path| std::fs::write(path, b"not a photograph").unwrap());
    let prefix = format!("Cannot read a photograph: {}: ", broken.display());
    assert!(why.starts_with(&prefix), "{why}");
    assert!(why.len() > prefix.len(), "the reason is missing: {why}");
}

/// What the failure of a run that found no features ends on: for a node that
/// records another feature tool, that tool and the two ways on, one of them where
/// its observations keep that tool's files; for a node with no images or no
/// workspace, that; and for version 1 `sfmtool` settings, that nothing is
/// extracted from them.
#[test]
fn a_run_without_features_says_what_a_person_can_do() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    let why = |state: &AppState| {
        let request = state.index_files_request(id).expect("loaded");
        let failed = request.sift_index_and_rest(&Progress::none()).err();
        let Some(Finished::Failed(alone)) = failed.map(|finished| *finished) else {
            panic!("there is nothing to index");
        };
        // A run that can do without the files says the same.
        let Ok(files) = files_of(state, id, &Progress::none()) else {
            panic!("nothing cancels it");
        };
        let remedy = files.remedy.clone().expect("no features");
        assert!(alone.ends_with(&remedy), "{alone} / {remedy}");
        let note = files.note("No index", "No patches").expect("a note");
        assert_eq!(
            note,
            format!(
                "No index: no image has SIFT features to index. No patches: no image has SIFT \
                 features to make them from. {remedy}"
            )
        );
        remedy
    };
    let with_colmap = "No image has a .sift file of the feature tool 'colmap', which the \
                       reconstruction records, and only sfmtool's features are extracted here. \
                       Extract them with that tool, as `sfm sift --extract` does in a workspace \
                       that names it";
    let contents = |state: &mut AppState, tool: &str| {
        let contents = &mut state.scene[0].recon_mut().metadata.workspace.contents;
        contents.feature_tool = tool.into();
        contents.feature_options = serde_json::json!({});
    };
    contents(&mut state, "colmap");
    let switch = "Switch SIFT Extraction to sfmtool in SfM Explorer.";
    assert_eq!(why(&state), format!("{with_colmap}, or use {switch}"));
    let indexes = sfmtool_core::SfmrReconstruction::demo(12).point_set;
    let embedded = std::mem::replace(&mut state.scene[0].recon_mut().point_set, indexes);
    assert_eq!(why(&state), format!("{with_colmap}."));
    state.scene[0].recon_mut().point_set = embedded;

    contents(&mut state, "sfmtool");
    let of_version_1 = why(&state);
    assert!(
        of_version_1.contains("records version 1 sfmtool settings")
            && of_version_1.contains("sfmtool 0.4.1 is the last release that converts them"),
        "{of_version_1}"
    );

    contents(&mut state, "colmap");
    let missing = dir.path().join("not_there");
    state.scene[0].recon_mut().workspace_dir = missing.clone();
    let no_workspace = why(&state);
    assert!(
        no_workspace.contains(&missing.display().to_string()),
        "{no_workspace}"
    );
}
