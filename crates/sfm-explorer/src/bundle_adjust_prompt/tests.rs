// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The dialog's defaults, its camera rows and the keys it answers to. The
//! gates above it are exercised against real values in `state/edits/tests.rs`,
//! where there are nodes to gate.

use crate::scene::ReconId;

use super::*;

/// One frame of the dialog over an 800x600 screen, with `events` delivered to
/// it, reporting whatever it answered.
fn frame(prompt: &mut BundleAdjustPrompt, events: Vec<egui::Event>) -> Option<BundleAdjustAnswer> {
    let ctx = egui::Context::default();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(800.0, 600.0),
        )),
        events,
        ..Default::default()
    };
    let mut answer = None;
    crate::test_support::run_frame_headless(&ctx, input, |ui| {
        answer = prompt.show(ui.ctx());
    });
    answer
}

/// One key press, as the events of a frame.
fn press(key: egui::Key) -> Vec<egui::Event> {
    vec![egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    }]
}

#[test]
fn a_dialog_that_was_never_asked_draws_nothing_and_answers_nothing() {
    let mut prompt = BundleAdjustPrompt::default();
    assert_eq!(frame(&mut prompt, Vec::new()), None);
    assert!(prompt.pending.is_none());
}

#[test]
fn an_ordinary_frame_answers_nothing_and_leaves_the_dialog_up() {
    let mut prompt = BundleAdjustPrompt::default();
    prompt.ask(
        ReconId::next(),
        "bull".to_string(),
        BundleAdjustGates::default(),
    );
    assert!(prompt.pending.is_some());

    assert_eq!(frame(&mut prompt, Vec::new()), None);
    assert!(prompt.pending.is_some(), "the dialog closed on its own");
}

#[test]
fn escape_cancels_and_closes_the_dialog() {
    let mut prompt = BundleAdjustPrompt::default();
    prompt.ask(
        ReconId::next(),
        "bull".to_string(),
        BundleAdjustGates::default(),
    );

    assert_eq!(
        frame(&mut prompt, press(egui::Key::Escape)),
        None,
        "escape ran the adjustment"
    );
    assert!(prompt.pending.is_none(), "escape left the dialog up");
}

/// One camera row's gate: camera `camera`, `camera_model`, with the refusals
/// its model gives.
fn gate(camera: usize, camera_model: &'static str) -> CameraGate {
    let spline = matches!(camera_model, "SFMTOOL_FISHEYE" | "SFMTOOL_PINHOLE");
    let focal = matches!(
        camera_model,
        "SIMPLE_PINHOLE"
            | "SIMPLE_FISHEYE"
            | "SIMPLE_RADIAL_FISHEYE"
            | "SFMTOOL_FISHEYE"
            | "SFMTOOL_PINHOLE"
    );
    let distortion = spline || camera_model == "SIMPLE_RADIAL_FISHEYE";
    let pinhole = camera_model == "SFMTOOL_PINHOLE";
    CameraGate {
        camera,
        camera_model,
        images: 3,
        focal_refusal: (!focal).then(|| format!("camera {camera} cannot release its focal")),
        distortion_refusal: (!distortion)
            .then(|| format!("camera {camera} has no distortion to release")),
        principal_point_refusal: (camera_model == "EQUIRECTANGULAR")
            .then(|| format!("camera {camera} has no principal point")),
        image_radial_bspline_refusal: (!pinhole)
            .then(|| format!("camera {camera} cannot release a radial correction")),
        image_rolling_shutter_refusal: (!pinhole)
            .then(|| format!("camera {camera} cannot release a rolling shutter")),
        varied: Vec::new(),
        scanlines: None,
    }
}

/// A rig: a spline camera 0, an `OPENCV_FISHEYE` camera 1 that can release
/// nothing, and a `SIMPLE_PINHOLE` camera 3 with a focal and no distortion.
/// Camera 2 is in the image set and no posed image uses it, so it has no row.
fn rig() -> BundleAdjustGates {
    BundleAdjustGates {
        camera_count: 4,
        cameras: vec![
            gate(0, "SFMTOOL_FISHEYE"),
            gate(1, "OPENCV_FISHEYE"),
            gate(3, "SIMPLE_PINHOLE"),
        ],
    }
}

/// Ask about the rig, let `set` touch the rows, and answer with Enter.
fn rig_answer(set: impl FnOnce(&mut Pending)) -> BundleAdjustAnswer {
    let mut prompt = BundleAdjustPrompt::default();
    prompt.ask(ReconId::next(), "kerry".to_string(), rig());
    set(prompt.pending.as_mut().unwrap());
    frame(&mut prompt, press(egui::Key::Enter)).expect("one answer")
}

const FOCAL: CameraRelease = CameraRelease::FOCAL;
const BOTH: CameraRelease = CameraRelease::FOCAL_AND_DISTORTION;
const HELD: CameraRelease = CameraRelease::HELD;

#[test]
fn enter_runs_it_with_every_camera_held_and_the_points_crossing_which_is_the_default() {
    let mut prompt = BundleAdjustPrompt::default();
    let id = ReconId::next();
    prompt.ask(id, "kerry".to_string(), rig());
    let pending = prompt.pending.as_ref().unwrap();
    assert_eq!(
        pending.rows.len(),
        3,
        "one row per camera the posed images use"
    );
    assert!(pending
        .rows
        .iter()
        .all(|r| !r.focal && !r.distortion && !r.principal_point));

    assert_eq!(
        frame(&mut prompt, press(egui::Key::Enter)),
        Some(BundleAdjustAnswer {
            recon: id,
            releases: vec![HELD; 4],
            free_points: FreePointPolicy::CROSS,
            decision_steps: false,
            rolling_shutter_scanlines: vec![None; 4],
        })
    );
    assert!(prompt.pending.is_none(), "the answered dialog stayed up");
}

#[test]
fn clearing_the_crossing_checkbox_keeps_every_point_as_it_is() {
    let answer = rig_answer(|p| p.free_points_cross = false);
    assert_eq!(answer.free_points, FreePointPolicy::NO_CROSS);
    assert_eq!(answer.releases, vec![HELD; 4]);
}

#[test]
fn each_row_releases_its_own_camera_and_the_rest_are_held() {
    let answer = rig_answer(|p| {
        p.rows[0] = RowState {
            focal: true,
            distortion: true,
            principal_point: false,
            ..RowState::default()
        };
        p.rows[2].focal = true;
    });
    // Camera 2 has no row and camera 1 was left clear: both held.
    assert_eq!(answer.releases, vec![BOTH, HELD, HELD, FOCAL]);
}

#[test]
fn a_release_the_camera_s_model_cannot_take_is_never_answered() {
    // Ticked on the rows that grey them, as a stale state could leave them:
    // the OPENCV_FISHEYE releases nothing, the pinhole no distortion.
    let answer = rig_answer(|p| {
        p.rows[1] = RowState {
            focal: true,
            distortion: true,
            principal_point: false,
            ..RowState::default()
        };
        p.rows[2] = RowState {
            focal: true,
            distortion: true,
            principal_point: false,
            ..RowState::default()
        };
    });
    assert_eq!(answer.releases, vec![HELD, HELD, HELD, FOCAL]);
}

#[test]
fn the_principal_point_is_answered_without_a_focal() {
    // Camera 0 ticks the principal point alone; camera 1, the OPENCV_FISHEYE
    // that can release neither its focal nor its distortion, ticks it too;
    // camera 3 ticks it with its focal.
    let answer = rig_answer(|p| {
        p.rows[0].principal_point = true;
        p.rows[1].principal_point = true;
        p.rows[2] = RowState {
            focal: true,
            distortion: false,
            principal_point: true,
            ..RowState::default()
        };
    });
    let pp = CameraRelease {
        principal_point: true,
        ..HELD
    };
    let focal_and_pp = CameraRelease {
        principal_point: true,
        ..FOCAL
    };
    assert_eq!(answer.releases, vec![pp, pp, HELD, focal_and_pp]);
}

/// A panorama's row releases nothing whatever its boxes hold, and its gate
/// says why for each of them.
#[test]
fn a_panorama_releases_nothing() {
    let mut prompt = BundleAdjustPrompt::default();
    let gates = BundleAdjustGates {
        camera_count: 1,
        cameras: vec![gate(0, "EQUIRECTANGULAR")],
    };
    prompt.ask(ReconId::next(), "panorama".to_string(), gates);
    prompt.pending.as_mut().unwrap().rows[0] = RowState {
        focal: true,
        distortion: true,
        principal_point: true,
        image_focal: true,
        image_principal_point: true,
        ..RowState::default()
    };
    let answer = frame(&mut prompt, press(egui::Key::Enter)).expect("one answer");
    assert_eq!(answer.releases, vec![HELD]);

    let mut recon = sfmtool_core::SfmrReconstruction::demo(50);
    recon.image_set.cameras[0].model = CameraModel::Equirectangular;
    let gates = camera_gates(&EditedReconstruction::new(std::sync::Arc::new(recon)));
    let panorama = &gates[0];
    assert!(panorama.focal_refusal.is_some() && panorama.distortion_refusal.is_some());
    let why = panorama.principal_point_refusal.as_deref().unwrap();
    assert!(why.contains("Camera 0, an EQUIRECTANGULAR camera"), "{why}");
}

#[test]
fn a_row_s_distortion_is_released_only_with_its_own_focal() {
    let answer = rig_answer(|p| {
        p.rows[0].distortion = true;
        p.rows[2].focal = true;
    });
    // The pinhole's focal does not carry the spline camera's distortion.
    assert_eq!(answer.releases, vec![HELD, HELD, HELD, FOCAL]);
}

#[test]
fn a_greyed_checkbox_says_which_camera_and_why() {
    let gates = rig();
    let opencv = &gates.cameras[1];
    assert!(opencv.focal_refusal.is_some() && opencv.distortion_refusal.is_some());
    let pinhole = &gates.cameras[2];
    assert!(pinhole.focal_refusal.is_none());
    assert!(pinhole
        .distortion_refusal
        .as_deref()
        .is_some_and(|why| why.contains("camera 3")));
    let spline = &gates.cameras[0];
    assert!(spline.focal_refusal.is_none() && spline.distortion_refusal.is_none());
}

#[test]
fn a_second_ask_does_not_stack_a_second_dialog() {
    let mut prompt = BundleAdjustPrompt::default();
    let first = ReconId::next();
    prompt.ask(first, "bull".to_string(), BundleAdjustGates::default());
    prompt.ask(
        ReconId::next(),
        "other".to_string(),
        BundleAdjustGates::default(),
    );

    let answer = frame(&mut prompt, press(egui::Key::Enter)).expect("one answer");
    assert_eq!(answer.recon, first);
}

#[test]
fn drawing_a_row_clears_its_distortion_when_its_focal_is_clear() {
    let mut prompt = BundleAdjustPrompt::default();
    prompt.ask(ReconId::next(), "kerry".to_string(), rig());
    prompt.pending.as_mut().unwrap().rows[0].distortion = true;

    assert_eq!(frame(&mut prompt, Vec::new()), None);

    let pending = prompt.pending.as_ref().expect("still up");
    assert!(
        !pending.rows[0].distortion,
        "the drawn row kept its distortion"
    );
}

#[test]
fn the_decision_steps_on_are_the_passes_defaults() {
    let on = passes_options(true);
    let defaults = sfmtool_core::geometry::AdjustmentPassesOptions::default();
    assert_eq!(on.loss_scale_sigmas, defaults.loss_scale_sigmas);
    assert_eq!(on.guard_sigmas, defaults.guard_sigmas);
    assert_eq!(on.max_passes, defaults.max_passes);
    assert_eq!(on.mismatch, defaults.mismatch);
    assert_eq!(on.tracks, defaults.tracks);
    assert_eq!(on.classes, defaults.classes);
}

/// Off is one pass of one solve, no guard, a loss scale far wider than the
/// residuals, and steps that decide nothing but a one-observation track, and
/// the passes accept every one of those settings.
#[test]
fn the_decision_steps_off_are_one_solve_over_every_observation() {
    let off = passes_options(false);
    assert_eq!(off.max_passes, 1);
    assert_eq!(
        off.loss_scale_sigmas,
        vec![EVERY_OBSERVATION_LOSS_SCALE_SIGMAS]
    );
    assert_eq!(off.guard_sigmas, f64::INFINITY);
    assert_eq!(off.mismatch.set_aside_sigmas, f64::INFINITY);
    assert_eq!(off.classes.inlier_sigmas, f64::INFINITY);
    assert_eq!(off.classes.stuck_fraction, 0.0);
    assert_eq!(off.classes.min_observations, 1);
    assert_eq!(off.tracks.inlier_sigmas, f64::INFINITY);
    assert_eq!(off.tracks.min_track, 2);
    assert_eq!((off.settled_fraction, off.settled_sigma_fall), (1.0, 1.0));
    off.check().expect("the passes accept the settings");
}

#[test]
fn enter_answers_the_decision_steps_the_checkbox_states() {
    let mut prompt = BundleAdjustPrompt::default();
    prompt.ask(
        ReconId::next(),
        "bull".to_string(),
        BundleAdjustGates::default(),
    );
    assert_eq!(
        prompt.decision_steps_box(),
        Some(false),
        "the checkbox opens clear"
    );
    prompt.pending.as_mut().unwrap().decision_steps = true;

    let answer = frame(&mut prompt, press(egui::Key::Enter)).expect("one answer");
    assert!(answer.decision_steps);
}

#[test]
fn the_dialog_opens_on_a_node_with_the_decision_steps_last_run_there() {
    let mut prompt = BundleAdjustPrompt::default();
    let adjusted = ReconId::next();
    let other = ReconId::next();
    prompt.remember_decision_steps(adjusted, true);

    prompt.ask(adjusted, "bull".to_string(), BundleAdjustGates::default());
    assert_eq!(prompt.decision_steps_box(), Some(true));
    assert_eq!(frame(&mut prompt, press(egui::Key::Escape)), None);

    prompt.ask(other, "other".to_string(), BundleAdjustGates::default());
    assert_eq!(prompt.decision_steps_box(), Some(false));
}

#[test]
fn the_per_image_releases_are_answered_without_the_shared_one_of_their_kind() {
    // Camera 0 ticks both per-image boxes beside its shared focal; camera 1,
    // the OPENCV_FISHEYE, ticks both and has its focal refused; camera 3 ticks
    // the per-image principal point beside the shared one.
    let answer = rig_answer(|p| {
        p.rows[0] = RowState {
            focal: true,
            image_focal: true,
            image_principal_point: true,
            ..RowState::default()
        };
        p.rows[1] = RowState {
            image_focal: true,
            image_principal_point: true,
            ..RowState::default()
        };
        p.rows[2] = RowState {
            principal_point: true,
            image_principal_point: true,
            ..RowState::default()
        };
    });
    let both = CameraRelease {
        image_focal: true,
        image_principal_point: true,
        ..HELD
    };
    let image_pp = CameraRelease {
        image_principal_point: true,
        ..HELD
    };
    assert_eq!(answer.releases, vec![both, image_pp, HELD, image_pp]);
}

#[test]
fn a_per_image_focal_carries_the_distortion() {
    let answer = rig_answer(|p| {
        p.rows[0] = RowState {
            distortion: true,
            image_focal: true,
            ..RowState::default()
        };
    });
    assert_eq!(
        answer.releases[0],
        CameraRelease {
            distortion: true,
            image_focal: true,
            ..HELD
        }
    );
}

#[test]
fn drawing_a_row_keeps_its_distortion_beside_a_per_image_focal_and_its_own_boxes() {
    // A drawn row whose per-image focal is ticked keeps its distortion, and
    // drawing the shared boxes ticked and greyed leaves what the user set in
    // them alone, so clearing a per-image box gives the shared one back.
    let mut prompt = BundleAdjustPrompt::default();
    prompt.ask(ReconId::next(), "kerry".to_string(), rig());
    prompt.pending.as_mut().unwrap().rows[0] = RowState {
        distortion: true,
        image_focal: true,
        image_principal_point: true,
        ..RowState::default()
    };

    assert_eq!(frame(&mut prompt, Vec::new()), None);

    let row = prompt.pending.as_ref().expect("still up").rows[0];
    assert!(row.distortion, "the drawn row lost its distortion");
    assert!(
        !row.focal && !row.principal_point,
        "the shared boxes were set"
    );
}

#[test]
fn a_camera_that_varies_a_parameter_opens_with_its_per_image_box_ticked() {
    // Camera 0 varies its focal and principal point per image, camera 1 varies
    // nothing, and camera 3, a SIMPLE_PINHOLE, varies every parameter, two of
    // which its model cannot take.
    use ImageAdjustmentParameter::*;
    let gates = BundleAdjustGates {
        camera_count: 4,
        cameras: vec![
            CameraGate {
                varied: vec![Focal, PrincipalPoint],
                ..gate(0, "SFMTOOL_PINHOLE")
            },
            gate(1, "SFMTOOL_PINHOLE"),
            CameraGate {
                varied: ImageAdjustmentParameter::ALL.to_vec(),
                ..gate(3, "SIMPLE_PINHOLE")
            },
        ],
    };
    let mut prompt = BundleAdjustPrompt::default();
    let id = ReconId::next();
    prompt.ask(id, "dino".to_string(), gates);
    let rows = prompt.pending.as_ref().unwrap().rows.clone();
    assert_eq!(
        rows[0],
        RowState {
            image_focal: true,
            image_principal_point: true,
            ..RowState::default()
        },
        "the shared boxes open clear and the varied per-image ones ticked"
    );
    assert_eq!(
        rows[1],
        RowState::default(),
        "a camera varying nothing opens clear"
    );
    assert_eq!(
        rows[2],
        RowState {
            image_focal: true,
            image_principal_point: true,
            ..RowState::default()
        },
        "a box the model cannot take opens clear, whatever the camera varies"
    );

    // Enter answers the per-image releases the rows opened with, and the
    // shared box of a ticked per-image kind is drawn ticked and greyed
    // without being set.
    let answer = frame(&mut prompt, press(egui::Key::Enter)).expect("one answer");
    let focal_and_pp = CameraRelease {
        image_focal: true,
        image_principal_point: true,
        ..HELD
    };
    assert_eq!(
        answer.releases,
        vec![focal_and_pp, HELD, HELD, focal_and_pp]
    );
}

#[test]
fn a_varied_parameter_whose_box_is_greyed_opens_clear() {
    // An OPENCV_FISHEYE varying its focal cannot release it per image, and an
    // SFMTOOL_PINHOLE whose radial correction is refused (a domain end that
    // is not positive) keeps that box clear while its rates open ticked.
    use ImageAdjustmentParameter::*;
    let gates = BundleAdjustGates {
        camera_count: 2,
        cameras: vec![
            CameraGate {
                varied: vec![Focal],
                ..gate(0, "OPENCV_FISHEYE")
            },
            CameraGate {
                varied: vec![RadialBspline, RollingShutter],
                image_radial_bspline_refusal: Some("no domain".to_string()),
                ..gate(1, "SFMTOOL_PINHOLE")
            },
        ],
    };
    let mut prompt = BundleAdjustPrompt::default();
    prompt.ask(ReconId::next(), "rig".to_string(), gates);
    let rows = &prompt.pending.as_ref().unwrap().rows;
    assert_eq!(rows[0], RowState::default());
    assert_eq!(
        rows[1],
        RowState {
            image_rolling_shutter: true,
            ..RowState::default()
        }
    );
}

/// Two `SFMTOOL_PINHOLE` cameras, camera 0 storing no scanlines setting and
/// camera 1 storing columns, and an `OPENCV_FISHEYE` camera 2, which can take
/// neither correction.
fn pinholes() -> BundleAdjustGates {
    BundleAdjustGates {
        camera_count: 3,
        cameras: vec![
            gate(0, "SFMTOOL_PINHOLE"),
            CameraGate {
                scanlines: Some(RollingShutterScanlines::Columns),
                ..gate(1, "SFMTOOL_PINHOLE")
            },
            gate(2, "OPENCV_FISHEYE"),
        ],
    }
}

#[test]
fn the_scanlines_choice_opens_on_the_stored_setting_or_unknown() {
    let mut prompt = BundleAdjustPrompt::default();
    prompt.ask(ReconId::next(), "dino".to_string(), pinholes());
    let rows = &prompt.pending.as_ref().unwrap().rows;
    // No stored setting is never an assumed rows.
    assert_eq!(rows[0].scanlines, RollingShutterScanlinesChoice::Unknown);
    assert_eq!(rows[1].scanlines, RollingShutterScanlinesChoice::Columns);
    assert!(rows
        .iter()
        .all(|r| !r.image_radial_bspline && !r.image_rolling_shutter));
}

#[test]
fn the_corrections_are_answered_with_the_scanlines_of_each_camera_that_releases_its_rates() {
    let mut prompt = BundleAdjustPrompt::default();
    let id = ReconId::next();
    prompt.ask(id, "dino".to_string(), pinholes());
    {
        let rows = &mut prompt.pending.as_mut().unwrap().rows;
        rows[0].image_radial_bspline = true;
        rows[0].image_rolling_shutter = true;
        rows[1].image_rolling_shutter = true;
        rows[1].scanlines = RollingShutterScanlinesChoice::Rows;
        // Camera 2 is an OPENCV_FISHEYE: what its greyed boxes hold is never
        // answered.
        rows[2].image_radial_bspline = true;
        rows[2].image_rolling_shutter = true;
    }
    let answer = frame(&mut prompt, press(egui::Key::Enter)).expect("one answer");
    assert_eq!(
        answer.releases,
        vec![
            CameraRelease {
                image_radial_bspline: true,
                image_rolling_shutter: true,
                ..HELD
            },
            CameraRelease {
                image_rolling_shutter: true,
                ..HELD
            },
            HELD,
        ]
    );
    assert_eq!(
        answer.rolling_shutter_scanlines,
        vec![
            Some(RollingShutterScanlinesChoice::Unknown),
            Some(RollingShutterScanlinesChoice::Rows),
            None,
        ]
    );

    // The job runs with exactly these, and the core function's defaults for
    // the rest.
    let options = answer.options();
    assert_eq!(options.releases, answer.releases);
    assert_eq!(
        options.rolling_shutter_scanlines,
        answer.rolling_shutter_scanlines
    );
    assert_eq!(options.free_points, answer.free_points);
    assert_eq!(
        options.image_prior,
        sfmtool_core::geometry::ImagePriorOptions::default()
    );
}

#[test]
fn a_scanlines_choice_is_answered_only_beside_a_released_rolling_shutter() {
    let mut prompt = BundleAdjustPrompt::default();
    prompt.ask(ReconId::next(), "dino".to_string(), pinholes());
    {
        let rows = &mut prompt.pending.as_mut().unwrap().rows;
        rows[0].image_radial_bspline = true;
        rows[1].scanlines = RollingShutterScanlinesChoice::Rows;
    }
    let answer = frame(&mut prompt, press(egui::Key::Enter)).expect("one answer");
    assert_eq!(
        answer.releases[0],
        CameraRelease {
            image_radial_bspline: true,
            ..HELD
        }
    );
    assert_eq!(answer.rolling_shutter_scanlines, vec![None; 3]);
}

#[test]
fn drawing_a_row_keeps_its_corrections_and_its_scanlines_choice() {
    // Drawing the second line, with the Scanlines choice shown, leaves what
    // the user set alone, and a cleared rolling shutter keeps the choice for
    // when it is ticked again.
    let mut prompt = BundleAdjustPrompt::default();
    prompt.ask(ReconId::next(), "dino".to_string(), pinholes());
    {
        let rows = &mut prompt.pending.as_mut().unwrap().rows;
        rows[0].image_radial_bspline = true;
        rows[0].image_rolling_shutter = true;
        rows[0].scanlines = RollingShutterScanlinesChoice::Columns;
        rows[1].scanlines = RollingShutterScanlinesChoice::Rows;
    }

    assert_eq!(frame(&mut prompt, Vec::new()), None);

    let rows = &prompt.pending.as_ref().expect("still up").rows;
    assert!(rows[0].image_radial_bspline && rows[0].image_rolling_shutter);
    assert_eq!(rows[0].scanlines, RollingShutterScanlinesChoice::Columns);
    assert!(!rows[1].image_rolling_shutter);
    assert_eq!(rows[1].scanlines, RollingShutterScanlinesChoice::Rows);
}
