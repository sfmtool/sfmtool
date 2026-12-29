// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! *Save Patch...* and *Load Patch...* end to end below the dialogs: which
//! points a save refuses and why, what it writes for a point the version has not
//! edited, for one an edit rewrote and for a bench track, what the dialogs are
//! offered, what a load puts on the bench, and what the Action Log says.

use std::path::Path;

use sfmtool_core::SfmrReconstruction;
use sfmtool_sfmr_patch_format::read_sfmr_patch;

use super::{patch_file_name, save_patch_refusal, PATCH_FILE_SUFFIX};
use crate::action_log::Kind;
use crate::scene::{PointRef, ReconId, SceneNode};
use crate::state::edits::PointGesture;
use crate::state::AppState;
use crate::test_support::{framed, FRAMELESS_POINT};

/// A state holding [`framed`] as a node read from `dir/bull.sfmr`, selected,
/// carrying the content hash that file would state, as a loaded node does.
fn state_in(dir: &Path) -> (AppState, ReconId) {
    let mut recon = framed(16);
    recon.content_hash = recon.content_xxh128().expect("a hashable demo");
    let mut state = AppState::new();
    let id = state.append_node(SceneNode::from_path(&dir.join("bull.sfmr"), recon));
    (state, id)
}

fn newest_text(state: &AppState) -> String {
    state
        .action_log
        .entries()
        .next_back()
        .map(|entry| entry.text.clone())
        .unwrap_or_default()
}

/// A point with a patch frame can be saved; the point without one, a point an
/// edit deleted, a reconstruction with no patch frames and one with no inline
/// keypoints each say why not.
#[test]
fn the_refusal_names_what_the_point_lacks() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    let edited = state.node(id).unwrap().edited();
    assert_eq!(save_patch_refusal(edited, 3), None);
    let why = save_patch_refusal(edited, FRAMELESS_POINT as u32).expect("no frame");
    assert!(why.contains("has no patch"), "{why}");

    state.delete_point(PointRef::new(id, 3)).unwrap();
    let why = save_patch_refusal(state.node(id).unwrap().edited(), 3).expect("deleted");
    assert!(why.contains("not in this version"), "{why}");

    let bare = SceneNode::demo(SfmrReconstruction::demo(16));
    let why = save_patch_refusal(bare.edited(), 3).expect("no frames at all");
    assert!(why.contains("no patch frames"), "{why}");

    let keypointless = SceneNode::demo(crate::test_support::without_inline_keypoints(framed(16)));
    let why = save_patch_refusal(keypointless.edited(), 3).expect("no keypoints");
    assert!(why.contains("no keypoints"), "{why}");
}

/// A point the version has not edited is written from the base: the file
/// names the point's index and its position, and its observations are the
/// point's track, image by image. The Action Log, and so the status line,
/// says where it went; the node is left as it was.
#[test]
fn an_unedited_point_is_written_from_the_base() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    let path = dir.path().join("bull-point5.sfmr-patch.json");
    let versions = state.node(id).unwrap().history.versions().len();

    state.save_point_patch(PointRef::new(id, 5), &path).unwrap();

    let data = read_sfmr_patch(&path).unwrap();
    let base = &state.node(id).unwrap().edited().base;
    assert_eq!(data.source.point_index, 5);
    assert_eq!(
        data.source.content_xxh128.as_deref(),
        Some(base.content_hash.content_xxh128.as_str())
    );
    let p = &base.point_set.points[5];
    assert_eq!(
        data.position_xyzw,
        [p.position.x, p.position.y, p.position.z, p.w]
    );
    let names: Vec<&str> = data
        .observations
        .iter()
        .map(|o| o.image_name.as_str())
        .collect();
    let track: Vec<&str> = base
        .track_image_indices(5)
        .unwrap()
        .into_iter()
        .map(|i| base.image_set.images[i].name.as_str())
        .collect();
    assert_eq!(names, track);

    let text = newest_text(&state);
    let serial = state.node(id).unwrap().history.current_version().serial;
    assert!(
        text.starts_with(&format!(
            "Saved point 5 of bull at {serial} as a patch file to "
        )) && text.ends_with("bull-point5.sfmr-patch.json"),
        "{text}"
    );
    let newest = state.action_log.entries().next_back().unwrap();
    assert_eq!((newest.kind, newest.failed), (Kind::File, false));
    assert_eq!(state.status_message().as_deref(), Some(text.as_str()));
    assert_eq!(state.node(id).unwrap().history.versions().len(), versions);
    assert!(!state.is_dirty(id));
}

/// A point an edit rewrote lives only in the version's overlay, so it is
/// written from the version materialised: the file's index is the one a save
/// would give it, below the slot the deleted point closed up, its position is
/// the rewritten one, and it names no content hash.
#[test]
fn a_rewritten_point_is_written_from_the_materialised_version() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    state.delete_point(PointRef::new(id, 0)).unwrap();
    state
        .retriangulate_point(
            PointRef::new(id, 6),
            crate::state::edits::RetriangulateFit::AllObservations,
        )
        .unwrap();
    let edited = state.node(id).unwrap().edited();
    let rewritten = edited.index_bound() - 1;
    assert!(rewritten as usize >= edited.base_point_count());
    let position = edited.point(rewritten).unwrap().point().position;
    let path = dir.path().join("rewritten.sfmr-patch.json");

    state
        .save_point_patch(PointRef::new(id, rewritten as usize), &path)
        .unwrap();

    let data = read_sfmr_patch(&path).unwrap();
    // Point 6 goes back to its base slot, and point 0's slot closes up.
    assert_eq!(data.source.point_index, 5);
    let text = newest_text(&state);
    assert!(
        text.contains(&format!(
            "Saved point {rewritten} of bull at {} as a patch file, as point 5 of the \
             version materialised, to ",
            state.node(id).unwrap().history.current_version().serial
        )),
        "{text}"
    );
    assert_eq!(data.source.content_xxh128, None);
    assert_eq!(
        &data.position_xyzw[..3],
        &[position.x, position.y, position.z]
    );
}

/// A refusal and a failed write are returned, not recorded, and write
/// nothing: the menu entry and the MCP tool each record them their own way.
#[test]
fn a_refused_or_failed_save_writes_nothing_and_records_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    let entries = state.action_log.len();

    let path = dir.path().join("frameless.sfmr-patch.json");
    let why = state
        .save_point_patch(PointRef::new(id, FRAMELESS_POINT), &path)
        .unwrap_err();
    assert!(
        why.starts_with("Cannot save point 2 of bull: Point 2 has no patch"),
        "{why}"
    );
    assert!(!path.exists());

    let nowhere = dir.path().join("missing").join("p.sfmr-patch.json");
    let why = state
        .save_point_patch(PointRef::new(id, 5), &nowhere)
        .unwrap_err();
    assert!(
        why.starts_with("Cannot save point 5 of bull: Failed to write file '"),
        "{why}"
    );
    assert_eq!(why.matches(&nowhere.display().to_string()).count(), 1);
    assert!(!nowhere.exists());

    assert_eq!(state.action_log.len(), entries);
}

/// The dialog is offered `<stem>-point<index>.sfmr-patch.json` beside the
/// node's file, or in the directory a patch file last went into; a node from
/// no file offers its label and no directory.
#[test]
fn the_dialog_is_offered_the_stem_and_the_last_directory() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    assert_eq!(
        state.patch_file_suggestion(PointRef::new(id, 7)),
        Some((
            Some(dir.path().to_path_buf()),
            "bull-point7.sfmr-patch.json".to_string()
        ))
    );
    let elsewhere = dir.path().join("patches");
    state.save_patch.directory = Some(elsewhere.clone());
    assert_eq!(
        state.patch_file_suggestion(PointRef::new(id, 7)),
        Some((Some(elsewhere), "bull-point7.sfmr-patch.json".to_string()))
    );

    let demo = SceneNode::demo(framed(16));
    assert_eq!(
        patch_file_name(&demo, 12),
        format!("{}-point12{PATCH_FILE_SUFFIX}", demo.label)
    );
    let mut fresh = AppState::new();
    let demo_id = fresh.append_node(demo);
    assert_eq!(
        fresh.patch_file_suggestion(PointRef::new(demo_id, 12)),
        Some((None, patch_file_name(fresh.node(demo_id).unwrap(), 12)))
    );
}

/// The menu entries' gesture selects the point, as every point gesture does,
/// and leaves one request for the app's dialog.
#[test]
fn the_gesture_selects_the_point_and_asks_for_the_dialog_once() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    let point = PointRef::new(id, 4);
    state.apply_point_gesture(PointGesture::SavePatch(point), crate::dock::Tab::Viewer3D);
    assert_eq!(state.selected_point, Some(point));
    assert_eq!(
        state.take_save_patch_request(),
        Some(super::SavePatchRequest::Point(point))
    );
    assert_eq!(state.take_save_patch_request(), None);
}

/// After Delete Image the base is a new reconstruction, not the file the node
/// was read from: a point it left unedited is written from it, under its index
/// there, with the deleted image's observation gone and no content hash, since
/// that base was read from no file. Naming the file's hash would point a reader
/// at a file whose point at that index is another point, or the same point
/// seen by one more photograph.
#[test]
fn after_delete_image_the_file_names_no_hash() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    let deleted = state.node(id).unwrap().edited().base.image_set.images[0]
        .name
        .clone();
    state
        .delete_image(crate::scene::ImageRef::new(id, 0))
        .unwrap();
    let edited = state.node(id).unwrap().edited();
    assert!(!edited.has_edits(), "Delete Image builds a new base");
    let point = (0..edited.base_point_count() as u32)
        .find(|&p| {
            save_patch_refusal(edited, p).is_none() && edited.track_image_indices(p).len() >= 2
        })
        .expect("a point left with a patch and two views");
    let path = dir.path().join("after-delete.sfmr-patch.json");

    state
        .save_point_patch(PointRef::new(id, point as usize), &path)
        .unwrap();

    let data = read_sfmr_patch(&path).unwrap();
    assert_eq!(data.source.content_xxh128, None);
    assert_eq!(data.source.point_index, u64::from(point));
    assert!(data.observations.iter().all(|o| o.image_name != deleted));
}

/// File ▸ *Save Patch...* acts on the selected point: greyed with a sentence
/// when none is selected or the selected one has no patch, and otherwise the
/// point, which it hands to the same request the point menus leave.
#[test]
fn the_file_menu_entry_saves_the_selected_point() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    assert_eq!(
        state.selected_point_to_save(),
        Err(super::NO_SELECTED_POINT.to_string())
    );

    state.select_point(PointRef::new(id, FRAMELESS_POINT));
    let why = state.selected_point_to_save().expect_err("no patch frame");
    assert!(why.contains("has no patch"), "{why}");

    let point = PointRef::new(id, 6);
    state.select_point(point);
    assert_eq!(state.selected_point_to_save(), Ok(point));
}

/// Track View's two save modes write the same file for the same point: the
/// viewed point goes through `save_point_patch`, and the track it becomes on
/// the bench goes through the bench `save_patch` without being committed.
#[test]
fn a_viewed_point_and_its_bench_track_write_the_same_file() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = state_in(dir.path());
    let point = PointRef::new(id, 5);
    let viewed = dir.path().join("viewed.sfmr-patch.json");
    let benched = dir.path().join("benched.sfmr-patch.json");

    state.save_point_patch(point, &viewed).unwrap();
    let label = state.put_point_on_bench(point, None).unwrap();
    let versions = state.node(id).unwrap().history.versions().len();
    state
        .save_bench_track_patch(id, &label, &benched)
        .expect("the benched track saves");

    assert_eq!(
        std::fs::read(&benched).unwrap(),
        std::fs::read(&viewed).unwrap(),
        "the bench save differs from the point save"
    );
    assert_eq!(state.node(id).unwrap().history.versions().len(), versions);
    assert!(state.bench_track(id, &label).is_some(), "it was committed");

    // A write that fails names the file once.
    let nowhere = dir.path().join("missing").join("p.sfmr-patch.json");
    let why = state
        .save_bench_track_patch(id, &label, &nowhere)
        .unwrap_err();
    assert!(why.contains(" of bull: Failed to write file '"), "{why}");
    assert_eq!(
        why.matches(&nowhere.display().to_string()).count(),
        1,
        "{why}"
    );
}

/// Saving an edited bench track writes the edits it holds now, not the
/// committed point it came from, and leaves it on the bench.
#[test]
fn saving_a_bench_track_writes_its_current_edits_without_committing() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = crate::bench::tests::state();
    let point = PointRef::new(id, 2);
    let label = state.put_point_on_bench(point, None).unwrap();
    let before_points = state.node(id).unwrap().edited().point_count();
    let before_versions = state.node(id).unwrap().history.versions().len();
    let committed = std::fs::read({
        let path = dir.path().join("committed.sfmr-patch.json");
        state.save_point_patch(point, &path).unwrap();
        path
    })
    .unwrap();

    state
        .set_bench_verdict(id, &label, 0, sfmtool_core::bench::Verdict::Out)
        .unwrap();
    let expected = state
        .bench_track(id, &label)
        .unwrap()
        .in_observations()
        .len();
    let path = dir.path().join("edited.sfmr-patch.json");
    state.save_bench_track_patch(id, &label, &path).unwrap();

    let data = read_sfmr_patch(&path).unwrap();
    assert_eq!(data.observations.len(), expected);
    assert_ne!(std::fs::read(&path).unwrap(), committed);
    assert_eq!(
        state.node(id).unwrap().edited().point_count(),
        before_points
    );
    assert_eq!(
        state.node(id).unwrap().history.versions().len(),
        before_versions + 1,
        "the verdict is one version, the save none"
    );
    assert!(state.bench_track(id, &label).is_some());
    assert!(state
        .node(id)
        .unwrap()
        .edited()
        .point(point.point)
        .is_some());
}

/// Loading a patch puts one track on the bench and changes no reconstruction
/// point: one bench version over the same document half, the loaded track
/// focused, no origin, and no point selected.
#[test]
fn loading_puts_a_track_on_the_bench_and_changes_no_point() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = crate::bench::tests::state();
    let path = dir.path().join("source.sfmr-patch.json");
    state.save_point_patch(PointRef::new(id, 2), &path).unwrap();
    let node = state.node(id).unwrap();
    let points = node.edited().point_count();
    let document = node.history.current_version().document_serial;
    let bench_len = node.history.current_bench().len();
    let versions = node.history.versions().len();

    let report = state.load_patch_on_bench(id, &path).unwrap();

    assert!(report.warnings.is_empty(), "{:?}", report.warnings);
    let node = state.node(id).unwrap();
    assert_eq!(node.edited().point_count(), points);
    assert_eq!(node.history.current_version().document_serial, document);
    assert_eq!(node.history.versions().len(), versions + 1);
    assert_eq!(node.history.current_bench().len(), bench_len + 1);
    assert!(!state.is_dirty(id));
    let label = state
        .focused_item_label(id)
        .expect("the loaded track is focused")
        .to_string();
    assert!(label.starts_with("patch_2"), "{label}");
    let track = state.bench_track(id, &label).unwrap();
    assert_eq!(track.origin, None);
    assert_eq!(
        track.source.as_ref().and_then(|source| source.point_index),
        Some(2)
    );
    assert_eq!(
        state.selected_point, None,
        "focusing a track with no origin"
    );
}

/// A load's warnings reach the Action Log, and a load with too few matching
/// images is a failed row that changes nothing.
#[test]
fn load_warnings_and_refusals_are_surfaced_and_change_nothing_on_failure() {
    use sfmtool_core::bench::LoadPatchReport;

    let dir = tempfile::tempdir().unwrap();
    let (mut source, source_id) = crate::bench::tests::state();
    let path = dir.path().join("source.sfmr-patch.json");
    source
        .save_point_patch(PointRef::new(source_id, 2), &path)
        .unwrap();

    // The same reconstruction with its cameras moved: the file's camera
    // centres and the target's disagree, and the load warns rather than
    // refuses.
    let mut moved = crate::state::edits::tests::projected_embedded_demo(12);
    for image in &mut moved.image_set.images {
        image.translation_xyz.x += 0.5;
    }
    let (mut target, target_id) = crate::bench::tests::state_of(moved);
    let report: LoadPatchReport = target.load_patch_on_bench(target_id, &path).unwrap();
    assert!(
        report
            .warnings
            .iter()
            .any(|warning| warning.contains("camera centres")),
        "{:?}",
        report.warnings
    );
    let entry = target.action_log.entries().next_back().unwrap();
    assert!(!entry.failed);
    assert!(entry.text.contains("warning"), "{}", entry.text);
    for warning in &report.warnings {
        assert!(
            entry.detail.iter().any(|detail| matches!(
                detail,
                crate::progress::Detail::Message { text, .. } if text == warning
            )),
            "the log dropped {warning:?}: {:?}",
            entry.detail
        );
    }

    // Only one of the point's three images keeps its name, so the load is
    // refused, logged, and leaves the bench and history alone.
    let mut renamed = crate::state::edits::tests::projected_embedded_demo(12);
    renamed.image_set.images[0].name = "another_000.jpg".to_string();
    renamed.image_set.images[1].name = "another_001.jpg".to_string();
    let (mut refused, refused_id) = crate::bench::tests::state_of(renamed);
    let node = refused.node(refused_id).unwrap();
    let versions = node.history.versions().len();
    let bench_len = node.history.current_bench().len();
    let error = refused
        .load_patch_on_bench(refused_id, &path)
        .expect_err("one matching image is too few");
    assert!(error.contains("image"), "{error}");
    let node = refused.node(refused_id).unwrap();
    assert_eq!(node.history.versions().len(), versions);
    assert_eq!(node.history.current_bench().len(), bench_len);
    let entry = refused.action_log.entries().next_back().unwrap();
    assert_eq!((entry.kind, entry.failed), (Kind::Bench, true));
    assert!(entry.text.contains("Cannot load patch"), "{}", entry.text);
    assert_eq!(error.matches(&path.display().to_string()).count(), 1);

    // A file that does not read is named once too.
    std::fs::write(&path, "{bad").unwrap();
    let error = refused.load_patch_on_bench(refused_id, &path).unwrap_err();
    assert_eq!(
        error.matches(&path.display().to_string()).count(),
        1,
        "{error}"
    );
    assert!(error.contains("JSON error"), "{error}");
}

/// *Load Patch...* is greyed, with a reason, when there is no target
/// reconstruction or the target's observations are `.sift` features, which a
/// patch file's pixel observations cannot be read into.
#[test]
fn load_refuses_a_missing_or_view_only_target_with_a_reason() {
    let mut state = AppState::new();
    assert_eq!(
        state.load_patch_refusal(ReconId::from_raw(999)),
        Some(crate::state::NOT_LOADED.to_string())
    );

    let id = state.append_node(SceneNode::demo(SfmrReconstruction::demo(8)));
    let why = state.load_patch_refusal(id).expect("a sift_files target");
    assert!(why.contains("identifies them by .sift features"), "{why}");
    assert!(why.contains("Convert to Embedded Patches"), "{why}");
}

/// A bench track's save dialog is offered the point name of the track's
/// source, and `<stem>-patch.sfmr-patch.json` for a cluster that has neither a
/// source nor an origin; the save and load dialogs open in the directory a
/// patch file last went into or came from.
#[test]
fn a_bench_track_is_offered_its_source_points_name() {
    use super::SavePatchRequest;

    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = crate::bench::tests::state();
    let stem = state.node(id).unwrap().label.clone();
    let track = |label: &str| SavePatchRequest::Track {
        recon: id,
        label: label.to_string(),
    };

    let put = state
        .put_point_on_bench(PointRef::new(id, 2), None)
        .unwrap();
    assert_eq!(
        state.patch_suggestion_for(&track(&put)),
        Some((None, format!("{stem}-point2{PATCH_FILE_SUFFIX}")))
    );
    assert_eq!(state.patch_load_directory(id), None);

    let path = dir.path().join("source.sfmr-patch.json");
    state.save_point_patch(PointRef::new(id, 7), &path).unwrap();
    state.load_patch_on_bench(id, &path).unwrap();
    let loaded = state.focused_item_label(id).unwrap().to_string();
    assert_eq!(
        state.patch_suggestion_for(&track(&loaded)),
        Some((None, format!("{stem}-point7{PATCH_FILE_SUFFIX}")))
    );

    let cluster = state
        .start_bench_cluster(
            crate::scene::ImageRef::new(id, 0),
            &crate::bench::Seed::Pixel {
                pixel: [120.0, 90.0],
                radius_px: Some(6.0),
            },
            None,
        )
        .expect("a pixel on the sensor")
        .label;
    let elsewhere = dir.path().join("patches");
    state.save_patch.directory = Some(elsewhere.clone());
    assert_eq!(
        state.patch_suggestion_for(&track(&cluster)),
        Some((
            Some(elsewhere.clone()),
            format!("{stem}-patch{PATCH_FILE_SUFFIX}")
        ))
    );
    assert_eq!(state.patch_load_directory(id), Some(elsewhere));
}

/// *Load Patch...* is greyed, and a load refused, while a task holds the
/// node, since a load pushes a bench version; the refusal is a failed row and
/// leaves the history alone.
#[test]
fn load_refuses_a_node_a_task_holds() {
    use crate::background::{Finished, Operation};

    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = crate::bench::tests::state();
    let path = dir.path().join("source.sfmr-patch.json");
    state.save_point_patch(PointRef::new(id, 2), &path).unwrap();
    assert_eq!(state.load_patch_refusal(id), None);

    let (open, gate) = std::sync::mpsc::channel::<()>();
    let task = state
        .start_background_task(
            Operation::RETRIANGULATE_ALL_POINTS,
            id,
            Box::new(move |_| {
                let _ = gate.recv();
                Finished::NoChange("Nothing to do".to_string())
            }),
        )
        .expect("nothing else is running");
    let why = state.load_patch_refusal(id).expect("the node is busy");
    assert!(why.contains("is busy"), "{why}");
    let versions = state.node(id).unwrap().history.versions().len();
    let error = state
        .load_patch_on_bench(id, &path)
        .expect_err("a busy node is refused");
    assert!(error.contains("is busy"), "{error}");
    assert_eq!(state.node(id).unwrap().history.versions().len(), versions);
    let entry = state.action_log.entries().next_back().unwrap();
    assert_eq!((entry.kind, entry.failed), (Kind::Bench, true));

    open.send(()).expect("the task is waiting");
    state.finish_background_task(task);
    assert_eq!(state.load_patch_refusal(id), None);
}
