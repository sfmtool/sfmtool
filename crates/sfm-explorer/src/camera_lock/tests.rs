// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Move Camera lock, headlessly: the snap that enters it, the pose the
//! viewport reads back as, what each navigation input does to that pose, and
//! the four ways the lock ends.
//!
//! The demo reconstruction is `sift_files` with no inline keypoints, which is
//! the `n/a` residual case; [`with_projected_keypoints`] gives it the inline
//! column, with every keypoint the exact projection, for the tests that measure
//! one.

use std::sync::Arc;

use nalgebra::{Point3, Vector3};
use ndarray::Array2;
use sfmtool_core::{ObservationSource, RotQuaternion, Se3Transform, SfmrReconstruction};

use crate::scene::{ImageRef, PointRef, ReconId, SceneNode};
use crate::state::AppState;
use crate::viewer_3d::Viewer3D;

use super::*;

/// The image every test takes in hand.
const IMAGE: usize = 3;

/// Every observation's stored pixel is the exact projection of its point at the
/// stored poses, so the residual under the stored pose is zero and any move
/// away from it is measurable.
fn with_projected_keypoints(mut recon: SfmrReconstruction) -> SfmrReconstruction {
    let mut keypoints = Array2::<f32>::zeros((recon.point_set.tracks.len(), 2));
    for (row, observation) in recon.point_set.tracks.iter().enumerate() {
        let image = &recon.image_set.images[observation.image_index as usize];
        let point = &recon.point_set.points[observation.point_index as usize];
        let camera = recon
            .image_set
            .image_intrinsics(observation.image_index as usize);
        let cam = image.quaternion_wxyz * point.position.coords + image.translation_xyz;
        if let Some((u, v)) = camera.ray_to_pixel([cam.x, cam.y, cam.z]) {
            keypoints[[row, 0]] = u as f32;
            keypoints[[row, 1]] = v as f32;
        }
    }
    recon.point_set.keypoints_xy = Some(keypoints);
    recon.point_set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; recon.image_set.images.len()],
    };
    recon.metadata.feature_source =
        sfmtool_sfmr_format::FEATURE_SOURCE_EMBEDDED_PATCHES.to_string();
    recon.rebuild_derived_fields();
    recon
}

/// A state holding one demo node, selected, and a viewport looking through
/// [`IMAGE`].
fn looking_through(recon: SfmrReconstruction) -> (AppState, Viewer3D, ReconId) {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(recon));
    let id = state.selected_recon.expect("a selected reconstruction");
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [800, 600];
    let image = ImageRef::new(id, IMAGE);
    state.select_image(Some(image));
    viewer
        .jump_to_camera_view(image, &state.scene[0])
        .expect("a posed image is looked through");
    (state, viewer, id)
}

/// The plain fixture: no inline keypoints, so no residual.
fn plain() -> (AppState, Viewer3D, ReconId) {
    looking_through(SfmrReconstruction::demo(64))
}

/// The fixture whose observations carry their exact projections.
fn measured() -> (AppState, Viewer3D, ReconId) {
    looking_through(with_projected_keypoints(SfmrReconstruction::demo(64)))
}

/// Give the node a display transform: a quarter turn about `z`, a shift and a
/// scale, which is what an `Align to…` leaves behind.
fn align(state: &mut AppState) {
    *state.scene[0].history.transform_mut() = Se3Transform::new(
        RotQuaternion::from_axis_angle(Vector3::z(), std::f64::consts::FRAC_PI_2)
            .expect("a non-zero axis"),
        Vector3::new(2.0, -1.0, 0.5),
        1.7,
    );
}

/// The node's stored pose for [`IMAGE`], in its own frame.
fn stored_pose(state: &AppState) -> Se3Transform {
    sfmtool_core::reconstruction::move_camera::pose_of(
        &state.scene[0].recon().image_set.images[IMAGE],
    )
}

/// The Action Log's texts, oldest first.
fn texts(state: &AppState) -> Vec<String> {
    state
        .action_log
        .entries()
        .map(|entry| entry.text.clone())
        .collect()
}

/// How far two poses stand apart: `(degrees, distance)`.
fn apart(a: &Se3Transform, b: &Se3Transform) -> (f64, f64) {
    (
        a.rotation
            .as_nalgebra()
            .rotation_to(b.rotation.as_nalgebra())
            .angle()
            .to_degrees(),
        (a.translation - b.translation).norm(),
    )
}

// ── Entering ────────────────────────────────────────────────────────────

#[test]
fn entering_snaps_to_the_stored_pose_and_keeps_the_field_of_view() {
    let (mut state, mut viewer, _id) = plain();
    // A free-look offset the reviewer happened to be holding, and a zoom.
    viewer.camera.nodal_pan(60.0, -25.0);
    viewer.camera.zoom_fov(3.0);
    let fov = viewer.camera.fov;

    enter(&mut viewer, &mut state).expect("camera view of a posed image");

    let lock = viewer.camera_lock.as_ref().expect("a held lock");
    let pending = pending_pose(&viewer, &state.scene[0]);
    let (degrees, distance) = apart(&pending, &lock.stored);
    assert!(degrees < 1e-9, "the snap left {degrees} deg of free-look");
    assert!(distance < 1e-9, "the snap left {distance} of offset");
    assert_eq!(viewer.camera.fov, fov, "the snap moved the lens");
    assert!(viewer.camera_view.is_some(), "the snap left camera view");
}

#[test]
fn entering_an_aligned_node_snaps_through_its_transform() {
    let (mut state, mut viewer, _id) = plain();
    align(&mut state);
    let image = ImageRef::new(state.scene[0].id, IMAGE);
    viewer
        .jump_to_camera_view(image, &state.scene[0])
        .expect("a posed image is looked through");

    enter(&mut viewer, &mut state).expect("camera view of a posed image");

    // The viewport is where the *drawn* camera is, and reading it back divides
    // the transform out again.
    let stored = stored_pose(&state);
    let pending = pending_pose(&viewer, &state.scene[0]);
    let (degrees, distance) = apart(&pending, &stored);
    assert!(
        degrees < 1e-9 && distance < 1e-9,
        "{degrees} deg, {distance}"
    );
    let drawn = state.scene[0]
        .transform()
        .apply_to_point(&Point3::from(stored.translation));
    assert!(
        (viewer.camera.camera.position - drawn).norm() < 1e-9,
        "the viewport is not at the transformed centre"
    );
}

#[test]
fn the_gate_refuses_outside_camera_view_and_while_a_lock_is_held() {
    let (state, mut viewer, _id) = plain();
    viewer.camera_view = None;
    assert!(refusal(&state, &viewer)
        .expect("no camera view")
        .contains("Look through a camera"));

    let (mut state, mut viewer, _id) = plain();
    assert_eq!(refusal(&state, &viewer), None);
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    assert!(refusal(&state, &viewer)
        .expect("a held lock")
        .contains("already being moved"));
}

/// Camera view never enters an image with no pose, so the lock meets one only
/// when the image looked through has lost its pose since; the gate still
/// refuses it.
#[test]
fn the_gate_refuses_an_image_with_no_pose() {
    let (mut state, viewer, _id) = plain();
    state.scene[0].recon_mut().image_set.images[IMAGE].translation_xyz =
        Vector3::new(f64::NAN, 0.0, 0.0);
    assert!(refusal(&state, &viewer)
        .expect("an unposed image")
        .contains("no pose"));
}

// ── The pending pose, and what moves it ─────────────────────────────────

/// One row of the table in `specs/gui/edits/move-camera.md`: what the input is
/// called, what it does to the viewport, and whether the pose is meant to move.
type NavigationCase = (&'static str, fn(&mut Viewer3D), bool);

/// Every navigation input, and whether the spec's table says it moves the pose.
/// The two that do not are the ones that move the *lens* and the *orbit
/// target*, neither of which is part of a pose.
#[test]
fn every_navigation_input_moves_the_pending_pose_except_the_lens_and_the_target() {
    let moves: Vec<NavigationCase> = vec![
        ("nodal pan", |v| v.camera.nodal_pan(30.0, 10.0), true),
        ("orbit", |v| v.camera.orbit(30.0, 10.0), true),
        ("pan", |v| v.camera.pan(30.0, 10.0, 800.0, 600.0), true),
        ("fly", |v| v.camera.fly_move(0.5, 0.25, -0.1), true),
        ("tilt", |v| v.camera.tilt(0.2), true),
        ("zoom fov", |v| v.camera.zoom_fov(2.0), false),
        ("target push", |v| v.camera.target_push_pull(1.5), false),
    ];
    for (what, apply, expected) in moves {
        let (mut state, mut viewer, _id) = plain();
        enter(&mut viewer, &mut state).expect("camera view of a posed image");
        let before = pending_pose(&viewer, &state.scene[0]);
        apply(&mut viewer);
        let after = pending_pose(&viewer, &state.scene[0]);
        let (degrees, distance) = apart(&before, &after);
        let moved = degrees > 1e-9 || distance > 1e-9;
        assert_eq!(moved, expected, "{what}: {degrees} deg, {distance}");
        assert!(viewer.camera_view.is_some(), "{what} left camera view");
    }
}

#[test]
fn a_held_lock_keeps_camera_view_through_every_navigation_path() {
    let (mut state, mut viewer, _id) = plain();
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.leave_camera_view();
    assert!(
        viewer.camera_view.is_some(),
        "a navigation path dropped camera view while a camera was in hand"
    );
    // Every path in the viewport's input handling goes through that one funnel,
    // which is what makes the assertion above cover all of them rather than the
    // one it calls.
    let input = include_str!("../viewer_3d/input.rs");
    assert!(
        !input.contains("camera_view = None"),
        "a navigation path in input.rs clears camera_view directly, behind the lock's back"
    );
}

// ── The residual readout ────────────────────────────────────────────────

#[test]
fn the_readout_equals_a_direct_computation_and_rises_as_the_camera_moves() {
    let (mut state, mut viewer, _id) = measured();
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    let lock = viewer.camera_lock.as_ref().expect("a held lock");
    let stored = residuals(lock, &stored_pose(&state)).1.expect("keypoints");
    assert!(stored[0] < 1e-3, "the stored pose disagrees with itself");

    viewer.camera.nodal_pan(40.0, 0.0);
    let pending = pending_pose(&viewer, &state.scene[0]);
    let lock = viewer.camera_lock.as_ref().expect("a held lock");
    let (now, _) = residuals(lock, &pending);
    let now = now.expect("keypoints");
    assert!(now[0] > 1.0, "a 40 px nodal pan moved nothing: {now:?}");
    assert!(now[1] >= now[0], "p90 below the median");

    // The same numbers the core computes for that pose over the same value.
    let direct = sfmtool_core::reconstruction::move_camera::residual_quantiles_px(
        &state.scene[0].recon().image_set.image_intrinsics(IMAGE),
        &pending,
        &sfmtool_core::reconstruction::move_camera::edited_image_reprojection_samples(
            state.scene[0].edited(),
            IMAGE,
        ),
    )
    .expect("keypoints");
    assert_eq!(direct, now);
}

#[test]
fn a_value_with_no_keypoints_reads_n_a() {
    let (mut state, mut viewer, _id) = looking_through(
        crate::test_support::without_inline_keypoints(SfmrReconstruction::demo(64)),
    );
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    let lock = viewer.camera_lock.as_ref().expect("a held lock");
    let (now, stored) = residuals(lock, &stored_pose(&state));
    assert_eq!((now, stored), (None, None));
    let lines = banner_lines("image_003.jpg", "demo", now, stored);
    assert_eq!(lines[0], "Moving image_003.jpg (demo)");
    assert_eq!(lines[1], "residual n/a, stored n/a");
    assert_eq!(lines[2], "M or Enter commits, Esc cancels");
}

#[test]
fn the_banner_prints_both_pairs_when_there_are_keypoints() {
    let lines = banner_lines("a.jpg", "run", Some([4.125, 6.5]), Some([1.0, 2.25]));
    assert_eq!(lines[1], "residual 4.12 / 6.50 px, stored 1.00 / 2.25 px");
}

// ── Ending the lock ─────────────────────────────────────────────────────

#[test]
fn committing_pushes_one_version_whose_pose_is_the_viewport_s() {
    let (mut state, mut viewer, id) = measured();
    state.selected_point = Some(PointRef::new(id, 5));
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.camera.nodal_pan(40.0, 15.0);
    let pending = pending_pose(&viewer, &state.scene[0]);

    let moved = commit(&mut viewer, &mut state).expect("a movable camera");

    assert_eq!(moved, Some(id));
    assert!(viewer.camera_lock.is_none(), "the lock outlived its commit");
    assert_eq!(state.scene[0].history.versions().len(), 2);
    let landed = stored_pose(&state);
    let (degrees, distance) = apart(&landed, &pending);
    assert!(
        degrees < 1e-9 && distance < 1e-9,
        "{degrees} deg, {distance}"
    );
    // The move deletes and creates no points, so the selection stays where it
    // was and the value still holds it.
    assert_eq!(state.selected_point, Some(PointRef::new(id, 5)));
    let label = &state.scene[0].history.current_version().label;
    assert!(
        label.starts_with("Moved camera image_003.jpg (demo): "),
        "{label}"
    );
    assert!(label.contains(" deg, "), "{label}");
    let last = texts(&state).pop().expect("a log entry");
    assert!(last.contains("Moved camera image_003.jpg (demo)"), "{last}");
    assert!(last.contains("residual"), "{last}");
}

#[test]
fn the_committed_pose_crosses_an_aligned_node_s_transform() {
    let (mut state, mut viewer, _id) = measured();
    align(&mut state);
    let image = ImageRef::new(state.scene[0].id, IMAGE);
    viewer
        .jump_to_camera_view(image, &state.scene[0])
        .expect("a posed image is looked through");
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.camera.pan(35.0, -20.0, 800.0, 600.0);
    let drawn_centre = viewer.camera.camera.position;

    commit(&mut viewer, &mut state).expect("a movable camera");

    // What the value holds is the *node's* pose; where it is drawn is where the
    // reviewer put it.
    let landed = stored_pose(&state);
    let redrawn = state.scene[0]
        .transform()
        .apply_to_point(&Point3::from(landed.translation));
    assert!(
        (redrawn - drawn_centre).norm() < 1e-9,
        "the transform was not divided out: {redrawn:?} vs {drawn_centre:?}"
    );
}

#[test]
fn cancelling_pushes_nothing_and_puts_the_viewport_back() {
    let (mut state, mut viewer, _id) = plain();
    let before_position = viewer.camera.camera.position;
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.camera.fly_move(1.0, 0.5, 0.25);

    cancel(&mut viewer, &mut state);

    assert!(viewer.camera_lock.is_none());
    assert_eq!(state.scene[0].history.versions().len(), 1);
    assert!((viewer.camera.camera.position - before_position).norm() < 1e-9);
    let last = texts(&state).pop().expect("a log entry");
    assert!(last.contains("Cancelled the camera move"), "{last}");
}

#[test]
fn a_commit_inside_the_dead_band_pushes_nothing_and_says_so() {
    let (mut state, mut viewer, _id) = plain();
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    // A rotation well under a hundredth of a degree.
    viewer.camera.tilt(1e-7);

    let moved = commit(&mut viewer, &mut state).expect("a movable camera");

    assert_eq!(moved, None);
    assert_eq!(state.scene[0].history.versions().len(), 1);
    let last = texts(&state).pop().expect("a log entry");
    assert!(last.contains("was not moved"), "{last}");
}

#[test]
fn an_implicit_exit_commits_a_move_and_drops_a_dead_band() {
    let (mut state, mut viewer, id) = plain();
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    assert_eq!(exit_implicitly(&mut viewer, &mut state), None);
    assert_eq!(state.scene[0].history.versions().len(), 1);

    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.camera.nodal_pan(50.0, 0.0);
    assert_eq!(exit_implicitly(&mut viewer, &mut state), Some(id));
    assert_eq!(state.scene[0].history.versions().len(), 2);
    // Nothing held afterwards, either way.
    assert!(viewer.camera_lock.is_none());
    assert_eq!(exit_implicitly(&mut viewer, &mut state), None);
}

#[test]
fn undo_of_a_move_puts_the_viewport_back_on_the_restored_pose() {
    let (mut state, mut viewer, id) = plain();
    let before = stored_pose(&state);
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.camera.nodal_pan(60.0, 20.0);
    commit(&mut viewer, &mut state).expect("a movable camera");
    let after_commit = pending_pose(&viewer, &state.scene[0]);
    assert!(
        apart(&after_commit, &before).0 > 1.0,
        "the commit moved nothing, so the re-snap has nothing to undo"
    );

    state.undo(id).expect("one edit to undo");
    resnap_camera_view(&mut viewer, &state);

    let restored = stored_pose(&state);
    let (degrees, distance) = apart(&restored, &before);
    assert!(
        degrees < 1e-9 && distance < 1e-9,
        "the undo left the pose moved"
    );
    let pending = pending_pose(&viewer, &state.scene[0]);
    let (degrees, distance) = apart(&pending, &before);
    assert!(
        degrees < 1e-9 && distance < 1e-9,
        "the viewport stayed where the hand left it: {degrees} deg, {distance}"
    );
}

/// An undo of an earlier Move Camera of the held image, under a held lock,
/// has the lock measure against the version the cursor lands on: the stored
/// pose `Escape` puts back and the dead band measures from, and the
/// observations and intrinsics the banner's residuals project. The viewport
/// stays where the hand holds it.
#[test]
fn a_held_camera_measures_against_the_version_an_undo_lands_on() {
    let (mut state, mut viewer, id) = measured();
    let before = stored_pose(&state);
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.camera.nodal_pan(60.0, 20.0);
    commit(&mut viewer, &mut state).expect("a movable camera");
    let moved = stored_pose(&state);
    assert!(apart(&moved, &before).0 > 1.0, "the commit moved nothing");
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    let held = pending_pose(&viewer, &state.scene[0]);

    state.undo(id).expect("the move to undo");
    resnap_camera_view(&mut viewer, &state);

    let lock = viewer.camera_lock.as_ref().expect("a held lock");
    let (degrees, distance) = apart(&lock.stored, &before);
    assert!(
        degrees < 1e-9 && distance < 1e-9,
        "the lock kept the pose the undo took away: {degrees} deg, {distance}"
    );
    let pending = pending_pose(&viewer, &state.scene[0]);
    let (degrees, distance) = apart(&pending, &held);
    assert!(
        degrees < 1e-9 && distance < 1e-9,
        "the held camera was snapped: {degrees} deg, {distance}"
    );
    // The residuals, computed directly from the version at the cursor.
    let node = &state.scene[0];
    let samples = edited_image_reprojection_samples(node.edited(), IMAGE);
    let camera = node.recon().image_set.image_intrinsics(IMAGE);
    let expected_now = residual_quantiles_px(&camera, &pending, &samples);
    let expected_stored = residual_quantiles_px(&camera, &before, &samples);
    assert!(
        expected_stored.is_some(),
        "the fixture measures no residual"
    );
    assert_eq!(residuals(lock, &pending), (expected_now, expected_stored));
    assert!(
        !in_dead_band(lock, &pending),
        "a hand left at the moved pose reads as unmoved"
    );

    cancel(&mut viewer, &mut state);
    let (degrees, distance) = apart(&pending_pose(&viewer, &state.scene[0]), &before);
    assert!(
        degrees < 1e-9 && distance < 1e-9,
        "Escape put back a pose the value no longer holds: {degrees} deg, {distance}"
    );
}

// ── The keys ────────────────────────────────────────────────────────────

/// Run one headless frame that presses `key`, and report what the lock's key
/// handler did with it.
fn press(viewer: &mut Viewer3D, state: &mut AppState, key: eframe::egui::Key) -> Option<ReconId> {
    let ctx = eframe::egui::Context::default();
    let input = eframe::egui::RawInput {
        events: vec![eframe::egui::Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: eframe::egui::Modifiers::NONE,
        }],
        ..Default::default()
    };
    let mut moved = None;
    crate::test_support::run_frame_headless(&ctx, input, |ui| {
        moved = handle_keys(ui, viewer, state);
    });
    moved
}

#[test]
fn m_takes_the_camera_in_hand_and_m_again_commits_it() {
    let (mut state, mut viewer, id) = plain();
    press(&mut viewer, &mut state, eframe::egui::Key::M);
    assert!(viewer.camera_lock.is_some(), "M did not enter the lock");

    viewer.camera.nodal_pan(45.0, 10.0);
    assert_eq!(
        press(&mut viewer, &mut state, eframe::egui::Key::M),
        Some(id)
    );
    assert!(viewer.camera_lock.is_none());
    assert_eq!(state.scene[0].history.versions().len(), 2);
}

#[test]
fn enter_commits_and_escape_cancels() {
    let (mut state, mut viewer, id) = plain();
    press(&mut viewer, &mut state, eframe::egui::Key::M);
    viewer.camera.nodal_pan(45.0, 10.0);
    assert_eq!(
        press(&mut viewer, &mut state, eframe::egui::Key::Enter),
        Some(id)
    );
    assert_eq!(state.scene[0].history.versions().len(), 2);

    press(&mut viewer, &mut state, eframe::egui::Key::M);
    viewer.camera.nodal_pan(45.0, 10.0);
    press(&mut viewer, &mut state, eframe::egui::Key::Escape);
    assert!(viewer.camera_lock.is_none());
    assert_eq!(
        state.scene[0].history.versions().len(),
        2,
        "a cancel pushed a version"
    );
}

/// The step is handled at the app level, so the lock's answer to it is too --
/// and it has to come before the step, while the viewport still holds the pose
/// the hand put there.
#[test]
fn stepping_to_the_next_image_commits_first() {
    let (mut state, mut viewer, id) = plain();
    press(&mut viewer, &mut state, eframe::egui::Key::M);
    viewer.camera.nodal_pan(45.0, 10.0);

    let ctx = eframe::egui::Context::default();
    let input = eframe::egui::RawInput {
        events: vec![eframe::egui::Event::Key {
            key: eframe::egui::Key::Period,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: eframe::egui::Modifiers::NONE,
        }],
        ..Default::default()
    };
    let mut moved = None;
    crate::test_support::run_frame_headless(&ctx, input, |ui| {
        moved = exit_implicitly_on_image_step(ui, &mut viewer, &mut state);
        viewer.handle_image_step(ui, &mut state);
    });
    assert_eq!(moved, Some(id));
    assert!(viewer.camera_lock.is_none());
    assert_eq!(state.scene[0].history.versions().len(), 2);
}

/// `Z` with another image of the node selected looks through it, which is a
/// step away from the camera in hand, as double-clicking its frustum is: the
/// lock is committed first. `Z` with the held image selected is left to the
/// viewport, which refuses it.
#[test]
fn z_on_another_image_commits_the_held_camera_first() {
    let press_z = |viewer: &mut Viewer3D, state: &mut AppState| {
        let ctx = eframe::egui::Context::default();
        let input = eframe::egui::RawInput {
            events: vec![eframe::egui::Event::Key {
                key: eframe::egui::Key::Z,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: eframe::egui::Modifiers::NONE,
            }],
            ..Default::default()
        };
        let mut moved = None;
        crate::test_support::run_frame_headless(&ctx, input, |ui| {
            moved = exit_implicitly_on_look_through_key(ui, viewer, state);
        });
        moved
    };
    let (mut state, mut viewer, id) = plain();
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.camera.nodal_pan(45.0, 10.0);

    assert_eq!(press_z(&mut viewer, &mut state), None);
    assert!(
        viewer.camera_lock.is_some(),
        "Z on the held image let the camera go"
    );

    state.select_image(Some(ImageRef::new(id, IMAGE + 1)));
    assert_eq!(press_z(&mut viewer, &mut state), Some(id));
    assert!(viewer.camera_lock.is_none());
    assert_eq!(state.scene[0].history.versions().len(), 2);
}

// ── Selecting another node ──────────────────────────────────────────────

/// Two nodes: [`plain`]'s, looking through [`IMAGE`], and a second one after
/// it, with the record of the selections the setup made already taken, as
/// the frame before would have taken it.
fn two_nodes() -> (AppState, Viewer3D, ReconId, ReconId) {
    let (mut state, mut viewer, a) = plain();
    let b = state.append_node(SceneNode::demo(SfmrReconstruction::demo(64)));
    state.select_image(Some(ImageRef::new(a, IMAGE)));
    assert_eq!(exit_implicitly_on_selection(&mut viewer, &mut state), None);
    (state, viewer, a, b)
}

/// Selecting anything in another node than the held camera's commits the
/// move, whichever setter the selection went through: an image (a Scene tree
/// image row, a frustum), a camera (a camera row) or a point (a dot in the 3D
/// view).
#[test]
fn selecting_in_another_node_commits_the_held_camera() {
    type Select = fn(&mut AppState, ReconId);
    let selections: [(&str, Select); 3] = [
        ("an image", |state, b| {
            state.click_image(ImageRef::new(b, 0), None, crate::click::Click::Select)
        }),
        ("a camera", |state, b| {
            state.click_camera(
                crate::scene::CameraRef::new(b, 0),
                crate::click::Click::Select,
            )
        }),
        ("a point", |state, b| {
            state.click_point(PointRef::new(b, 0), crate::click::Click::Select)
        }),
    ];
    for (what, select) in selections {
        let (mut state, mut viewer, a, b) = two_nodes();
        enter(&mut viewer, &mut state).expect("camera view of a posed image");
        viewer.camera.nodal_pan(45.0, 10.0);

        select(&mut state, b);
        assert_eq!(
            exit_implicitly_on_selection(&mut viewer, &mut state),
            Some(a),
            "selecting {what} in another node did not commit the move"
        );
        assert!(viewer.camera_lock.is_none(), "{what}: the lock is held");
        assert_eq!(state.scene[0].history.versions().len(), 2, "{what}");
        assert_eq!(state.scene[1].history.versions().len(), 1, "{what}");
    }
}

/// A selection in the held camera's own node keeps the lock, and so does a
/// selection made before the lock was entered: the rule is about stepping
/// away, not about where the selection already stood.
#[test]
fn a_selection_in_the_held_node_or_before_the_lock_keeps_it() {
    let (mut state, mut viewer, a, b) = two_nodes();
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.camera.nodal_pan(45.0, 10.0);
    state.click_image(
        ImageRef::new(a, IMAGE + 1),
        None,
        crate::click::Click::Select,
    );
    assert_eq!(exit_implicitly_on_selection(&mut viewer, &mut state), None);
    assert!(
        viewer.camera_lock.is_some(),
        "a same-node selection ended it"
    );

    // The other node selected while the viewport still looks through this
    // one, and that frame's record taken before the lock is entered.
    cancel(&mut viewer, &mut state);
    state.select_recon(b);
    assert_eq!(exit_implicitly_on_selection(&mut viewer, &mut state), None);
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    assert_eq!(exit_implicitly_on_selection(&mut viewer, &mut state), None);
    assert!(
        viewer.camera_lock.is_some(),
        "a selection made before the lock ended it"
    );
}

// ── The highlight, and the photograph ───────────────────────────────────

#[test]
fn the_lock_highlights_exactly_the_points_this_image_observes() {
    let (mut state, mut viewer, _id) = plain();
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    let lock = viewer.camera_lock.as_ref().expect("a held lock");
    let expected: std::collections::HashSet<u32> = state.scene[0]
        .recon()
        .point_set
        .tracks
        .iter()
        .filter(|row| row.image_index as usize == IMAGE)
        .map(|row| row.point_index)
        .collect();
    assert!(!expected.is_empty());
    assert_eq!(lock.highlighted, expected);
}

#[test]
fn the_photograph_turns_with_the_camera_and_starts_at_the_node_s_own_transform() {
    let (mut state, mut viewer, _id) = plain();
    align(&mut state);
    let image = ImageRef::new(state.scene[0].id, IMAGE);
    viewer
        .jump_to_camera_view(image, &state.scene[0])
        .expect("a posed image is looked through");
    enter(&mut viewer, &mut state).expect("camera view of a posed image");

    // At the snap the background is drawn exactly as it is with no lock at all.
    let at_entry = background_transform(&viewer, &state.scene[0]).expect("a held lock");
    let (degrees, _) = apart(&at_entry, state.scene[0].transform());
    assert!(
        degrees < 1e-9,
        "the entry turned the photograph by {degrees}"
    );

    viewer.camera.nodal_pan(80.0, 0.0);
    let turned = background_transform(&viewer, &state.scene[0]).expect("a held lock");
    let (degrees, _) = apart(&turned, state.scene[0].transform());
    assert!(degrees > 1.0, "the photograph stayed behind: {degrees} deg");
}

#[test]
fn the_lock_is_viewport_state_and_leaves_the_value_alone() {
    let (mut state, mut viewer, _id) = plain();
    let before = Arc::clone(&state.scene[0].edited().base);
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.camera.nodal_pan(50.0, 20.0);
    assert!(
        Arc::ptr_eq(&before, &state.scene[0].edited().base),
        "holding the lock changed the value"
    );
    assert_eq!(state.scene[0].history.versions().len(), 1);
}

#[test]
fn a_lock_whose_node_is_closed_under_it_is_dropped_rather_than_left_held() {
    let (mut state, mut viewer, id) = plain();
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.camera.nodal_pan(50.0, 0.0);

    state.close_node(id).expect("nothing is running");

    // Nothing to commit the pose to, so the lock goes and the next `M` is free
    // to take another camera in hand.
    assert_eq!(exit_implicitly(&mut viewer, &mut state), None);
    assert!(viewer.camera_lock.is_none());
}

/// The readout measures through the image's own intrinsics: with keypoints
/// made through an adjusted image's intrinsics, the stored pose still agrees
/// with itself, where the shared camera would leave a residual of pixels.
#[test]
fn the_readout_measures_through_the_image_s_own_intrinsics() {
    let adjusted = crate::test_support::with_adjustment(
        SfmrReconstruction::demo(64),
        IMAGE,
        crate::test_support::ADJUSTMENT,
    );
    let (mut state, mut viewer, _id) = looking_through(with_projected_keypoints(adjusted));
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    let lock = viewer.camera_lock.as_ref().expect("a held lock");
    let stored = residuals(lock, &stored_pose(&state)).1.expect("keypoints");
    assert!(
        stored[0] < 1e-3,
        "the stored pose disagrees with itself: {stored:?}"
    );

    let shared = sfmtool_core::reconstruction::move_camera::residual_quantiles_px(
        &state.scene[0].recon().image_set.cameras[0],
        &stored_pose(&state),
        &sfmtool_core::reconstruction::move_camera::edited_image_reprojection_samples(
            state.scene[0].edited(),
            IMAGE,
        ),
    )
    .expect("keypoints");
    assert!(shared[0] > 1.0, "the adjustment moved nothing: {shared:?}");
}

/// The readout measures through the image's radial correction and rolling
/// shutter: with keypoints made through a corrected image's intrinsics, the
/// stored pose still agrees with itself, with rows and with columns, where the
/// camera alone would leave a residual of pixels.
#[test]
fn the_readout_measures_through_the_image_s_lens_corrections() {
    use sfmtool_core::camera::RollingShutterScanlines;
    for scanlines in [
        RollingShutterScanlines::Rows,
        RollingShutterScanlines::Columns,
    ] {
        let corrected = crate::test_support::with_lens_corrections(
            crate::test_support::as_sfmtool_pinhole(SfmrReconstruction::demo(64)),
            IMAGE,
            crate::test_support::LENS_CORRECTIONS,
            scanlines,
        );
        let (mut state, mut viewer, _id) = looking_through(with_projected_keypoints(corrected));
        enter(&mut viewer, &mut state).expect("camera view of a posed image");
        let lock = viewer.camera_lock.as_ref().expect("a held lock");
        let stored = residuals(lock, &stored_pose(&state)).1.expect("keypoints");
        assert!(
            stored[0] < 1e-3,
            "the stored pose disagrees with itself: {stored:?}"
        );

        let shared = sfmtool_core::reconstruction::move_camera::residual_quantiles_px(
            &state.scene[0].recon().image_set.cameras[0],
            &stored_pose(&state),
            &sfmtool_core::reconstruction::move_camera::edited_image_reprojection_samples(
                state.scene[0].edited(),
                IMAGE,
            ),
        )
        .expect("keypoints");
        assert!(shared[0] > 1.0, "the corrections moved nothing: {shared:?}");
    }
}

/// Framing a measurement's endpoints moves nothing while a camera is held for
/// Move Camera (rule G4): every viewport motion would move the held camera,
/// and a double-click on a Measurements row is not a request to move it.
#[test]
fn framing_keeping_orientation_moves_nothing_while_a_camera_is_held() {
    let (mut state, mut viewer, _id) = plain();
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    let position = viewer.camera.camera.position;
    let orientation = viewer.camera.camera.orientation;
    let points = [Point3::new(1.0, 0.0, 0.0), Point3::new(-1.0, 2.0, 0.5)];

    assert!(!viewer.frame_keeping_orientation(&points, 0.0));
    assert!(
        viewer.transition_end().is_none(),
        "a transition was started"
    );
    assert_eq!(viewer.camera.camera.position, position);
    assert_eq!(viewer.camera.camera.orientation, orientation);
    assert!(viewer.camera_lock.is_some(), "the held camera was let go");
}

/// Zoom to Fit moves nothing while a camera is held for Move Camera (rule
/// G4): a double-click on a reconstruction or camera row, the row menu's
/// `Zoom to Fit` and `Z` all frame through `zoom_to_fit_points`, and a fit
/// would carry the held camera off to wherever the framing puts it.
#[test]
fn zoom_to_fit_moves_nothing_while_a_camera_is_held() {
    let (mut state, mut viewer, _id) = plain();
    let points = crate::scene::FitPoints::of(&state.scene[0]);
    assert!(!points.is_empty(), "the demo node has points to frame");
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    let position = viewer.camera.camera.position;
    let orientation = viewer.camera.camera.orientation;

    assert!(!viewer.zoom_to_fit_points(&points, 4.0 / 3.0, 0.0));
    assert!(
        viewer.transition_end().is_none(),
        "a transition was started"
    );
    assert!(viewer.camera_view.is_some(), "the fit left camera view");
    assert_eq!(viewer.camera.camera.position, position);
    assert_eq!(viewer.camera.camera.orientation, orientation);
    assert!(viewer.camera_lock.is_some(), "the held camera was let go");

    // The same fit, with the lock let go, does move the viewport, so the
    // refusal above is the lock's and not an empty or degenerate fit.
    cancel(&mut viewer, &mut state);
    assert!(viewer.zoom_to_fit_points(&points, 4.0 / 3.0, 0.0));
    assert!(
        viewer.transition_end().is_some(),
        "no transition was started"
    );
}

// ── Following the photograph across a renumbering ───────────────────────

/// The `.sfmr` name of image `index` of the node.
fn image_name(state: &AppState, index: usize) -> String {
    state.scene[0].recon().image_set.images[index].name.clone()
}

/// An undo that gives the held photograph another index moves the lock and
/// camera view to that index, keeps the pending pose, and a commit then moves
/// the photograph that was taken in hand and no other.
#[test]
fn a_held_camera_follows_its_photograph_across_an_undo_that_renumbers_it() {
    let (mut state, mut viewer, id) = plain();
    let name = image_name(&state, IMAGE);
    // Deleting an image before it moves the photograph down one index.
    state.delete_image(ImageRef::new(id, 1)).expect("an image");
    follow_camera_view_image(&mut viewer, &state);
    let moved_down = ImageRef::new(id, IMAGE - 1);
    assert_eq!(image_name(&state, IMAGE - 1), name);
    assert_eq!(
        viewer.camera_view.as_ref().map(|v| v.image),
        Some(moved_down)
    );
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    assert_eq!(
        viewer.camera_lock.as_ref().map(|l| l.image),
        Some(moved_down)
    );
    viewer.camera.nodal_pan(60.0, 20.0);
    let pending = pending_pose(&viewer, &state.scene[0]);

    // The undo puts the photograph back at its old index, and another one at
    // the index the lock holds.
    state.undo(id).expect("the deletion to undo");
    assert_ne!(image_name(&state, IMAGE - 1), name);
    resnap_camera_view(&mut viewer, &state);

    let back = ImageRef::new(id, IMAGE);
    assert_eq!(viewer.camera_lock.as_ref().map(|l| l.image), Some(back));
    assert_eq!(viewer.camera_view.as_ref().map(|v| v.image), Some(back));
    let (degrees, distance) = apart(&pending_pose(&viewer, &state.scene[0]), &pending);
    assert!(
        degrees < 1e-9 && distance < 1e-9,
        "the held camera was snapped: {degrees} deg, {distance}"
    );
    let neighbour = sfmtool_core::reconstruction::move_camera::pose_of(
        &state.scene[0].recon().image_set.images[IMAGE - 1],
    );
    commit(&mut viewer, &mut state).expect("a movable camera");
    let (degrees, distance) = apart(&stored_pose(&state), &pending);
    assert!(
        degrees < 1e-6 && distance < 1e-6,
        "the commit did not move the photograph taken in hand"
    );
    let after = sfmtool_core::reconstruction::move_camera::pose_of(
        &state.scene[0].recon().image_set.images[IMAGE - 1],
    );
    let (degrees, distance) = apart(&after, &neighbour);
    assert!(
        degrees < 1e-9 && distance < 1e-9,
        "another camera moved: {degrees} deg, {distance}"
    );
}

/// The points the held image observes in the version at the cursor, read from
/// the base's tracks with the overlay's deletions taken out, independently of
/// the lock's own walk over the overlay.
fn observed_by(state: &AppState, image: usize) -> std::collections::HashSet<u32> {
    let node = &state.scene[0];
    node.recon()
        .point_set
        .tracks
        .iter()
        .filter(|row| row.image_index as usize == image)
        .map(|row| row.point_index)
        .filter(|&point| !node.is_point_deleted(point))
        .collect()
}

/// An undo across a Delete Image, which dropped a deleted point and so gave
/// every later point a lower index, takes the held camera's highlighted
/// points again from the version it lands on, so the tint stays on the points
/// the commit will move.
#[test]
fn a_held_camera_s_highlighted_points_follow_an_undo_that_renumbers_them() {
    let (mut state, mut viewer, id) = plain();
    // A point deleted first is folded into the Delete Image's new base, which
    // renumbers every point after it.
    state
        .delete_point(PointRef::new(id, 0))
        .expect("a live point");
    state.delete_image(ImageRef::new(id, 1)).expect("an image");
    follow_camera_view_image(&mut viewer, &state);
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    let taken = viewer.camera_lock.as_ref().expect("a held lock");
    assert_eq!(taken.highlighted, observed_by(&state, IMAGE - 1));
    let taken = taken.highlighted.clone();

    state.undo(id).expect("the deletion to undo");
    resnap_camera_view(&mut viewer, &state);

    let expected = observed_by(&state, IMAGE);
    assert!(!expected.is_empty());
    assert_ne!(expected, taken, "the undo renumbered no observed point");
    let lock = viewer.camera_lock.as_ref().expect("a held lock");
    assert_eq!(lock.image, ImageRef::new(id, IMAGE));
    assert_eq!(lock.highlighted, expected);
}

/// An undo of a Delete Point under a held lock gives the residual readout the
/// point's observation back: the lock's samples are the observations of the
/// version the cursor lands on.
#[test]
fn a_held_camera_s_readout_takes_back_the_observations_an_undo_restores() {
    let (mut state, mut viewer, id) = measured();
    let point = *observed_by(&state, IMAGE)
        .iter()
        .min()
        .expect("an observed point");
    state
        .delete_point(PointRef::new(id, point as usize))
        .expect("a live point");
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.camera.nodal_pan(60.0, 20.0);
    let taken = viewer
        .camera_lock
        .as_ref()
        .expect("a held lock")
        .samples
        .len();

    state.undo(id).expect("the deletion to undo");
    resnap_camera_view(&mut viewer, &state);

    let node = &state.scene[0];
    let samples = edited_image_reprojection_samples(node.edited(), IMAGE);
    assert!(samples.len() > taken, "the undo restored no observation");
    let lock = viewer.camera_lock.as_ref().expect("a held lock");
    assert_eq!(lock.samples.len(), samples.len());
    let pending = pending_pose(&viewer, node);
    let camera = node.recon().image_set.image_intrinsics(IMAGE);
    assert_eq!(
        residuals(lock, &pending).0,
        residual_quantiles_px(&camera, &pending, &samples)
    );
}

/// A redo that deletes the held photograph drops the lock with nothing
/// committed and ends camera view.
#[test]
fn a_held_camera_whose_photograph_a_redo_deletes_is_dropped() {
    let (mut state, mut viewer, id) = plain();
    state
        .delete_image(ImageRef::new(id, IMAGE))
        .expect("an image");
    follow_camera_view_image(&mut viewer, &state);
    assert!(viewer.camera_view.is_none(), "the photograph is gone");
    state.undo(id).expect("the deletion to undo");
    viewer
        .jump_to_camera_view(ImageRef::new(id, IMAGE), &state.scene[0])
        .expect("the image is back");
    enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.camera.nodal_pan(60.0, 20.0);
    let versions = state.scene[0].history.versions().len();

    state.redo(id).expect("the deletion to redo");
    resnap_camera_view(&mut viewer, &state);

    assert!(viewer.camera_lock.is_none(), "the lock was kept");
    assert!(viewer.camera_view.is_none(), "camera view was kept");
    assert_eq!(state.scene[0].history.versions().len(), versions);
}

/// An edit that renumbers the images while a transition eases into camera
/// view moves the view the transition will take up to its photograph's new
/// index, and one that deletes that photograph lands the transition with no
/// camera view.
#[test]
fn an_eased_entry_into_camera_view_follows_its_photograph() {
    let (mut state, mut viewer, id) = plain();
    viewer.camera_view = None;
    let name = image_name(&state, IMAGE);
    let node = &state.scene[0];
    viewer.enter_camera_view(ImageRef::new(id, IMAGE), node, 0.0, &mut state.action_log);
    assert!(viewer.camera_view.is_none(), "the entry eases");

    state.delete_image(ImageRef::new(id, 1)).expect("an image");
    follow_camera_view_image(&mut viewer, &state);
    let moved_down = ImageRef::new(id, IMAGE - 1);
    assert_eq!(
        viewer.transition_end().and_then(|end| end.3),
        Some(moved_down)
    );
    viewer.finish_transition();
    let view = viewer.camera_view.as_ref().expect("the entry landed");
    assert_eq!(view.image, moved_down);
    assert_eq!(view.name, name);

    // The same entry, with the photograph deleted under the ease.
    viewer.camera_view = None;
    let node = &state.scene[0];
    viewer.enter_camera_view(moved_down, node, 0.0, &mut state.action_log);
    state.delete_image(moved_down).expect("an image");
    follow_camera_view_image(&mut viewer, &state);
    assert!(viewer.transition_end().is_some(), "the ease was ended");
    viewer.finish_transition();
    assert!(viewer.camera_view.is_none(), "landed on another photograph");
}
