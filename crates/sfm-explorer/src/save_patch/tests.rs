// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! *Save Patch...* end to end below the dialog: which points it refuses and
//! why, what it writes for a point the version has not edited and for one an
//! edit rewrote, what the dialog is offered, and what the Action Log says.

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
    state.retriangulate_point(PointRef::new(id, 6)).unwrap();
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
    assert!(why.starts_with("Cannot save point 5 of bull to "), "{why}");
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
    assert_eq!(state.take_save_patch_request(), Some(point));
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
