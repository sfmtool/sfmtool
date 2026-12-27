// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `Sort Images by Name` in the viewer: the greyed entry and its reasons, the
//! one version it pushes with the bench, the image selection and camera view
//! following their photographs, undo putting the old order back, the menu
//! entry's place, and what becomes of the index files.
//!
//! The fixture is the projected embedded demo with its eight images, named
//! `image_000.jpg` to `image_007.jpg`, in the reverse of the image name order.

use std::sync::Arc;

use eframe::egui;
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};

use super::*;
use crate::background::{Finished, Operation};
use crate::scene::{ImageRef, PointRef, SceneNode};
use crate::state::edits::tests::projected_embedded_demo;

/// `recon` with its images in the reverse order.
fn reversed(recon: &SfmrReconstruction) -> SfmrReconstruction {
    let order: Vec<u32> = (0..recon.image_count() as u32).rev().collect();
    recon.subset_by_image_indices(&order, false).unwrap()
}

/// A state holding the fixture, selected.
fn out_of_order() -> (AppState, ReconId) {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(reversed(&projected_embedded_demo(12))));
    let id = state.scene[0].id;
    state.select_recon(id);
    (state, id)
}

fn names(state: &AppState, id: ReconId) -> Vec<String> {
    state
        .node(id)
        .unwrap()
        .recon()
        .image_set
        .images
        .iter()
        .map(|image| image.name.clone())
        .collect()
}

/// The names of the images a bench track's observations are in, in its
/// list's order.
fn bench_image_names(state: &AppState, id: ReconId, label: &str) -> Vec<String> {
    let all = names(state, id);
    state
        .bench_track(id, label)
        .unwrap()
        .observations
        .iter()
        .map(|o| all[o.image as usize].clone())
        .collect()
}

/// The reasons the entry is greyed: a busy node in the busy sentence, a rig
/// in the core edit's words, and images already in order.
#[test]
fn the_entry_is_refused_on_a_busy_node_a_rig_and_images_in_order() {
    let (mut state, id) = out_of_order();
    let node = state.node(id).unwrap();
    assert_eq!(sort_images_refusal(node, None), None);

    let rig = crate::intrinsics_detail::tests::rig_node();
    let why = sort_images_refusal(&rig, None).expect("a rig");
    assert!(why.contains("rig frames"), "{why}");

    let in_order = SceneNode::demo(projected_embedded_demo(12));
    let why = sort_images_refusal(&in_order, None).expect("in order");
    assert_eq!(why, "The images are already in the image name order.");

    let (open, held) = std::sync::mpsc::channel::<()>();
    state
        .start_background_task(
            Operation::ADD_IMAGES,
            id,
            Box::new(move |_progress| {
                let _ = held.recv();
                Finished::Failed("nothing".to_string())
            }),
        )
        .expect("nothing else is running");
    let busy = state.edit_refusal(id).expect("busy");
    let node = state.node(id).unwrap();
    assert_eq!(sort_images_refusal(node, Some(&busy)), Some(busy.clone()));
    let versions = node.history.versions().len();
    let why = state.sort_images_by_name(id).expect_err("busy");
    assert_eq!(why, busy);
    assert_eq!(state.node(id).unwrap().history.versions().len(), versions);
    assert!(state.action_log.entries().next_back().unwrap().failed);
    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
}

/// One version, labelled and logged, puts the images in order; the bench,
/// the selected image and camera view follow their photographs, the selected
/// point keeps its index, and undo puts every one of them back.
#[test]
fn the_sort_is_one_version_that_everything_follows_and_undo_puts_back() {
    let (mut state, id) = out_of_order();
    let before = names(&state, id);
    // A point whose observations are in images that move.
    let point = 2;
    let label = state
        .put_point_on_bench(PointRef::new(id, point), None)
        .expect("a live point");
    let bench_before = bench_image_names(&state, id, &label);
    // Putting the point on the bench is a version of its own.
    let versions = state.node(id).unwrap().history.versions().len();
    let images_before: Vec<u32> = state
        .bench_track(id, &label)
        .unwrap()
        .observations
        .iter()
        .map(|o| o.image)
        .collect();
    state.select_point(PointRef::new(id, point));
    // `image_002.jpg`, at index 5 of the reversed eight.
    let image = ImageRef::new(id, 5);
    assert_eq!(before[5], "image_002.jpg");
    state.select_image(Some(image));
    let mut viewer = crate::viewer_3d::Viewer3D::new();
    viewer.panel_size = [640, 480];
    viewer
        .jump_to_camera_view(image, state.node(id).unwrap())
        .expect("the image is posed");
    assert_eq!(viewer.camera_view.as_ref().map(|v| v.image), Some(image));

    let moved = state.sort_images_by_name(id).expect("out of order");
    crate::camera_lock::follow_camera_view_image(&mut viewer, &state);
    assert_eq!(moved, 8);

    let node = state.node(id).unwrap();
    assert_eq!(node.history.versions().len(), versions + 1, "one version");
    assert_eq!(node.history.current_version().label, VERSION_LABEL);
    let mut sorted = before.clone();
    sorted.reverse();
    assert_eq!(names(&state, id), sorted);
    let entry = state.action_log.entries().next_back().unwrap();
    assert!(!entry.failed, "{}", entry.text);
    assert!(
        entry
            .text
            .starts_with("Sorted the 8 images of demo by name: 8 moved"),
        "{}",
        entry.text
    );
    // The bench observes the same photographs, under their new indexes.
    assert_eq!(bench_image_names(&state, id, &label), bench_before);
    let images_after: Vec<u32> = state
        .bench_track(id, &label)
        .unwrap()
        .observations
        .iter()
        .map(|o| o.image)
        .collect();
    assert_ne!(images_after, images_before);
    // The image on screen is the same photograph at its new index.
    assert_eq!(state.selected_image, Some(ImageRef::new(id, 2)));
    assert_eq!(
        viewer.camera_view.as_ref().map(|v| v.image),
        Some(ImageRef::new(id, 2))
    );
    assert_eq!(state.selected_point, Some(PointRef::new(id, point)));
    // In order now, so the entry is greyed.
    assert!(sort_images_refusal(state.node(id).unwrap(), None).is_some());

    state.undo(id).expect("a version to undo");
    crate::camera_lock::resnap_camera_view(&mut viewer, &state);
    assert_eq!(names(&state, id), before);
    assert_eq!(state.selected_image, Some(image));
    assert_eq!(viewer.camera_view.as_ref().map(|v| v.image), Some(image));
    let images_undone: Vec<u32> = state
        .bench_track(id, &label)
        .unwrap()
        .observations
        .iter()
        .map(|o| o.image)
        .collect();
    assert_eq!(images_undone, images_before);
}

/// A pending point edit is folded in first, and the sorted value keeps the
/// deletion.
#[test]
fn a_pending_point_edit_is_folded_in_first() {
    let (mut state, id) = out_of_order();
    let points = state.node(id).unwrap().edited().point_count();
    state.select_point(PointRef::new(id, 0));
    state.delete_selected_point().expect("a live point");
    assert!(state.node(id).unwrap().history.current().has_edits());
    state.sort_images_by_name(id).expect("out of order");
    let node = state.node(id).unwrap();
    assert!(!node.history.current().has_edits());
    assert_eq!(node.recon().point_count(), points - 1);
}

// ── The menu entry ──────────────────────────────────────────────────────

/// Two frames of the Scene panel, so its widgets have rects to aim at.
fn settled(state: &mut AppState) -> (crate::scene_graph::SceneGraphPanel, egui::Context) {
    let mut panel = crate::scene_graph::SceneGraphPanel::new();
    let ctx = egui::Context::default();
    for _ in 0..2 {
        crate::scene_graph::tests::run_frame(&mut panel, &ctx, state, Vec::new());
    }
    (panel, ctx)
}

/// `Sort Images by Name` sits directly under `Add Images...` and reports the
/// node its menu was opened on; on a node in order it is drawn and dead.
#[test]
fn the_entry_sits_under_add_images_and_is_dead_on_images_in_order() {
    use crate::scene_graph::row_id;
    use crate::scene_graph::tests::{click, open_context_menu};

    let (mut state, id) = out_of_order();
    state.append_node(SceneNode::demo(projected_embedded_demo(12)));
    let other = state.scene[1].id;
    state.select_recon(other);
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let entry = panel
        .hit_rect(row_id(id, "sort_images_by_name"))
        .expect("the reconstruction row's menu offers Sort Images by Name");
    let above = panel
        .hit_rect(row_id(id, "add_images"))
        .expect("the Add Images entry");
    assert!(
        entry.top() >= above.bottom() - 1.0 && entry.top() - above.bottom() < entry.height(),
        "{above:?} {entry:?}"
    );
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(id, "sort_images_by_name"),
    );
    assert_eq!(response.sort_images_by_name, Some(id));

    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(other, "node_label"));
    assert!(panel
        .hit_rect(row_id(other, "sort_images_by_name"))
        .is_some());
    let response = click(
        &mut panel,
        &ctx,
        &mut state,
        row_id(other, "sort_images_by_name"),
    );
    assert_eq!(
        response.sort_images_by_name, None,
        "the entry was live on images in order"
    );
}

// ── The index files ─────────────────────────────────────────────────────

/// Sorting the images leaves the node with its SIFT index, whose rows are
/// matched to them by name. The cluster patches, which name an image by its
/// row, are stale once the images are sorted, and current again once an undo
/// puts the order back.
#[test]
fn sorting_keeps_the_index_and_makes_the_cluster_patches_stale() {
    use crate::index_files::IndexFileState;

    let dir = tempfile::tempdir().unwrap();
    let (mut state, id, _) = crate::sift_index::tests::searchable(dir.path());
    // The images out of order, as adding a frame from the middle of a
    // sequence leaves them, and the index files built over that order.
    let recon = reversed(state.node(id).unwrap().recon());
    state.scene[0].history.push(
        EditedReconstruction::new(Arc::new(recon)),
        crate::document::PointMap::Removed(Vec::new()),
        "reversed",
    );
    state
        .start_build_index_files(id)
        .expect("a node with .sift files can be indexed");
    state.finish_background_tasks();
    state.refresh_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Current);

    let held = |state: &AppState| state.sift_index(id).expect("open").clone();
    let built = held(&state);
    assert_eq!(built.rows.image(0), Some(7), "the rows are in name order");

    state.sort_images_by_name(id).expect("out of order");
    state.refresh_index_files(id);
    assert_eq!(held(&state).path, built.path);
    assert_eq!(held(&state).rows.image(0), Some(0));
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Stale);

    state.undo(id).expect("a version to undo");
    state.refresh_index_files(id);
    assert_eq!(state.sift_index_state(id), IndexFileState::Current);
    assert_eq!(state.cluster_patches_state(id), IndexFileState::Current);
}
