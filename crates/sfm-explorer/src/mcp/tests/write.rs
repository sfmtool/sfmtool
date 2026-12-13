// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;

// ── Closing, and stale references ───────────────────────────────────────

#[test]
fn closing_one_reconstruction_leaves_the_other_selected() {
    let (mut state, mut viewer) = two_reconstructions();
    let out = call(
        &mut state,
        &mut viewer,
        "close_reconstruction",
        json!({ "reconstruction_label": "alpha" }),
    );
    assert_eq!(out["closed"], json!(["alpha"]));
    let scene = ok(&mut state, &mut viewer, Command::GetScene);
    assert_eq!(scene["selection"]["reconstruction_label"], "beta");
    assert_eq!(scene["scene"].as_array().expect("scene").len(), 1);
}

#[test]
fn closing_everything_empties_the_scene() {
    let (mut state, mut viewer) = two_reconstructions();
    let out = call(
        &mut state,
        &mut viewer,
        "close_reconstruction",
        json!({ "all": true }),
    );
    assert_eq!(out["closed"], json!(["alpha", "beta"]));
    let scene = ok(&mut state, &mut viewer, Command::GetScene);
    assert!(scene["scene"].as_array().expect("scene").is_empty());
    assert_eq!(scene["selection"]["reconstruction_label"], Value::Null);
}

/// Delete a point of `label`, which leaves it with changes not on disk.
fn dirty(state: &mut AppState, viewer: &mut Viewer3D, label: &str) {
    call(
        state,
        viewer,
        "delete_point",
        json!({ "reconstruction_label": label, "point": 3 }),
    );
    let id = super::super::resolve_reconstruction(state, Some(label)).expect("the label is loaded");
    assert!(state.is_dirty(id), "the delete left {label} dirty");
}

/// Parse a `close_reconstruction` call and apply it as the agent.
fn close(state: &mut AppState, viewer: &mut Viewer3D, arguments: Value) -> Outcome {
    let map = arguments.as_object().cloned().expect("an object");
    let command = tools::parse("close_reconstruction", Some(&map))
        .expect("a close_reconstruction call parses");
    agent(state, viewer, command)
}

/// The Scene panel's Close puts up the close prompt on a dirty node; the
/// tool, which cannot answer a prompt, refuses in the prompt's words and
/// leaves the node and its history where they were.
#[test]
fn closing_a_dirty_reconstruction_is_refused_and_keeps_it() {
    let (mut state, mut viewer) = two_reconstructions();
    dirty(&mut state, &mut viewer, "alpha");
    let versions = state.scene[0].history.versions().len();
    let outcome = close(
        &mut state,
        &mut viewer,
        json!({ "reconstruction_label": "alpha" }),
    );
    let error = match outcome {
        Outcome::Done(Err(error)) => error,
        _ => panic!("closing a dirty node must be refused"),
    };
    assert!(
        error
            .0
            .starts_with("Did not close: alpha has changes that are not on disk."),
        "{error}"
    );
    assert!(error.0.contains("save_reconstruction"), "{error}");
    assert!(
        error
            .0
            .contains("force_close_no_confirmation_no_save: true"),
        "{error}"
    );
    assert_eq!(state.scene.len(), 2, "the refusal closed something");
    assert_eq!(state.scene[0].label, "alpha");
    assert!(
        state.is_dirty(state.scene[0].id),
        "the refusal kept alpha dirty"
    );
    assert_eq!(
        state.scene[0].history.versions().len(),
        versions,
        "the refusal kept alpha's history"
    );
    let last = state.action_log.entries().last().expect("an entry");
    assert!(last.failed, "{last:?}");
    assert_eq!(last.actor, Actor::Mcp);
    assert!(
        last.text.starts_with("close_reconstruction failed: "),
        "{}",
        last.text
    );
}

/// A clean node closes while another is dirty: only the nodes being closed
/// are asked about.
#[test]
fn closing_a_clean_reconstruction_beside_a_dirty_one_closes_it() {
    let (mut state, mut viewer) = two_reconstructions();
    dirty(&mut state, &mut viewer, "alpha");
    let out = call(
        &mut state,
        &mut viewer,
        "close_reconstruction",
        json!({ "reconstruction_label": "beta" }),
    );
    assert_eq!(out["closed"], json!(["beta"]));
    assert_eq!(out["discarded"], json!([]));
    assert_eq!(state.scene.len(), 1);
}

#[test]
fn a_forced_close_of_a_dirty_reconstruction_closes_it_and_names_what_it_lost() {
    let (mut state, mut viewer) = two_reconstructions();
    dirty(&mut state, &mut viewer, "alpha");
    let out = call(
        &mut state,
        &mut viewer,
        "close_reconstruction",
        json!({ "reconstruction_label": "alpha", "force_close_no_confirmation_no_save": true }),
    );
    assert_eq!(out["closed"], json!(["alpha"]));
    assert_eq!(out["discarded"], json!(["alpha"]));
    assert_eq!(state.scene.len(), 1);
    assert_eq!(state.scene[0].label, "beta");
}

/// File ▸ Close All asks once about every dirty node, and the tool's refusal
/// names each of them and closes none.
#[test]
fn closing_all_with_dirty_reconstructions_is_refused_naming_each() {
    let (mut state, mut viewer) = two_reconstructions();
    dirty(&mut state, &mut viewer, "alpha");
    dirty(&mut state, &mut viewer, "beta");
    let outcome = close(&mut state, &mut viewer, json!({ "all": true }));
    let error = match outcome {
        Outcome::Done(Err(error)) => error,
        _ => panic!("closing all with dirty nodes must be refused"),
    };
    assert!(
        error
            .0
            .contains("2 reconstructions have changes that are not on disk: alpha, beta."),
        "{error}"
    );
    assert!(error.0.contains("File ▸ Close All"), "{error}");
    assert!(
        error
            .0
            .contains("force_close_no_confirmation_no_save: true"),
        "{error}"
    );
    assert_eq!(state.scene.len(), 2, "the refusal closed something");
    assert!(state.any_dirty());

    let out = call(
        &mut state,
        &mut viewer,
        "close_reconstruction",
        json!({ "all": true, "force_close_no_confirmation_no_save": true }),
    );
    assert_eq!(out["closed"], json!(["alpha", "beta"]));
    assert_eq!(out["discarded"], json!(["alpha", "beta"]));
    assert!(state.scene.is_empty());
}

#[test]
fn close_reconstruction_parses_its_force_argument_and_refuses_a_non_boolean() {
    let parse = |arguments: Value| {
        tools::parse(
            "close_reconstruction",
            Some(arguments.as_object().expect("an object")),
        )
    };
    assert_eq!(
        parse(json!({ "all": true })),
        Ok(Command::CloseReconstruction {
            target: super::super::CloseTarget::All,
            discard_unsaved: false,
        })
    );
    assert_eq!(
        parse(
            json!({ "reconstruction_label": "alpha", "force_close_no_confirmation_no_save": true })
        ),
        Ok(Command::CloseReconstruction {
            target: super::super::CloseTarget::One("alpha".into()),
            discard_unsaved: true,
        })
    );
    let error = parse(json!({ "all": true, "force_close_no_confirmation_no_save": "yes" }))
        .expect_err("a string is not a boolean");
    assert!(
        error.0.contains("force_close_no_confirmation_no_save"),
        "{error}"
    );
}

/// A ref to a reconstruction that has closed is a refusal naming what *is*
/// loaded — never a silent no-op, and never a bare "not found".
#[test]
fn an_unknown_label_names_what_is_loaded() {
    let (mut state, mut viewer) = two_reconstructions();
    let error = refused(
        &mut state,
        &mut viewer,
        Command::SelectReconstruction {
            reconstruction_label: "gamma".into(),
        },
    );
    assert!(error.0.contains("gamma"), "{error}");
    assert!(error.0.contains("alpha"), "{error}");
    assert!(error.0.contains("beta"), "{error}");
}

#[test]
fn every_ref_taking_tool_refuses_an_index_that_names_nothing() {
    let (mut state, mut viewer) = two_reconstructions();
    // The image and camera lists are dense and are refused by their count; a
    // point index is a place in a version's own index space, which an edit
    // leaves holes in, so what it is refused by is naming no live point.
    for (command, expected) in [
        (
            Command::GetCameraImage {
                reconstruction_label: None,
                camera_image: super::super::CameraImageSel::Index(99),
            },
            "out of range",
        ),
        (
            Command::SelectCameraImage {
                reconstruction_label: None,
                camera_image: super::super::CameraImageSel::Index(99),
            },
            "out of range",
        ),
        (
            Command::GetCameraIntrinsics {
                reconstruction_label: None,
                camera_intrinsics_index: 99,
            },
            "out of range",
        ),
        (
            Command::SelectCameraIntrinsics {
                reconstruction_label: None,
                camera_intrinsics_index: 99,
            },
            "out of range",
        ),
        (
            Command::GetIntrinsicAdjustments {
                reconstruction_label: None,
                camera_intrinsics_index: 99,
            },
            "out of range",
        ),
        (
            Command::GetPoint {
                point: crate::goto_point::PointQuery::Index(9_999),
            },
            "no point 9999",
        ),
        (
            Command::SelectPoint {
                point: crate::goto_point::PointQuery::Index(9_999),
            },
            "no point 9999",
        ),
    ] {
        let described = format!("{command:?}");
        let error = refused(&mut state, &mut viewer, command);
        assert!(error.0.contains(expected), "{described} said {error:?}");
    }
}

#[test]
fn an_unknown_camera_image_name_says_what_a_name_looks_like() {
    let (mut state, mut viewer) = two_reconstructions();
    let error = refused(
        &mut state,
        &mut viewer,
        Command::GetCameraImage {
            reconstruction_label: None,
            camera_image: super::super::CameraImageSel::Name("A_003.jpg".into()),
        },
    );
    assert!(error.0.contains("A_003.jpg"), "{error}");
    assert!(error.0.contains("relative path"), "{error}");
}

/// A label survives a node being replaced under a fresh `ReconId` — the whole
/// reason the label rather than the id is the wire handle.
#[test]
fn a_label_still_resolves_after_a_node_is_replaced() {
    let (mut state, mut viewer) = two_reconstructions();
    let before = state.scene[0].id;
    // A node swapped out under its label, which is what the handle has to
    // survive.
    let mut replacement =
        SceneNode::from_path(std::path::Path::new("/runs/alpha.sfmr"), recon(8, "A"));
    replacement.label = "alpha".to_string();
    state.scene[0] = replacement;
    assert_ne!(state.scene[0].id, before, "a replacement mints a fresh id");
    state.selected_recon = Some(state.scene[0].id);

    let out = call(
        &mut state,
        &mut viewer,
        "select_camera_image",
        json!({ "reconstruction_label": "alpha", "camera_image": 1 }),
    );
    assert_eq!(out["selection"]["camera_image"]["index"], 1);
}

/// The selection can go stale against the reconstruction under it, and the
/// scene report has to survive that rather than panicking on an index that no
/// longer exists.
#[test]
fn get_scene_survives_a_selection_that_has_gone_stale() {
    let (mut state, mut viewer) = two_reconstructions();
    let alpha = state.scene[0].id;
    state.selected_point = Some(PointRef::new(alpha, 9_999));
    let scene = ok(&mut state, &mut viewer, Command::GetScene);
    assert_eq!(scene["selection"]["point"]["index"], 9999);
}

// ── Quitting ────────────────────────────────────────────────────────────

/// Parse a `quit` call and apply it as the agent.
fn quit(state: &mut AppState, viewer: &mut Viewer3D, arguments: Value) -> Outcome {
    let map = arguments.as_object().cloned().expect("an object");
    let command = tools::parse("quit", Some(&map)).expect("a quit call parses");
    agent(state, viewer, command)
}

/// Delete a point of `alpha`, which leaves it with changes not on disk.
fn dirty_alpha(state: &mut AppState, viewer: &mut Viewer3D) {
    call(
        state,
        viewer,
        "delete_point",
        json!({ "reconstruction_label": "alpha", "point": 3 }),
    );
    assert!(state.any_dirty(), "the delete left alpha dirty");
}

#[test]
fn quit_parses_its_force_argument_and_refuses_a_non_boolean() {
    let parse =
        |arguments: Value| tools::parse("quit", Some(arguments.as_object().expect("an object")));
    assert_eq!(
        parse(json!({})),
        Ok(Command::Quit {
            discard_unsaved: false
        })
    );
    assert_eq!(
        parse(json!({ "force_quit_no_confirmation_no_save": true })),
        Ok(Command::Quit {
            discard_unsaved: true
        })
    );
    let error = parse(json!({ "force_quit_no_confirmation_no_save": "yes" }))
        .expect_err("a string is not a boolean");
    assert!(
        error.0.contains("force_quit_no_confirmation_no_save"),
        "{error}"
    );
}

#[test]
fn quit_on_a_clean_scene_says_the_viewer_is_quitting() {
    let (mut state, mut viewer) = two_reconstructions();
    match quit(&mut state, &mut viewer, json!({})) {
        Outcome::Quit(reply) => {
            assert_eq!(reply["quitting"], json!(true), "{reply}");
            assert_eq!(reply["discarded"], json!([]), "{reply}");
            let message = reply["message"].as_str().expect("a message");
            assert!(message.contains("The viewer is quitting"), "{message}");
        }
        _ => panic!("a quit with nothing unsaved must quit"),
    }
}

/// File ▸ Quit puts up the close prompt where a node is dirty; the tool,
/// which cannot answer a prompt, refuses in the prompt's words and leaves
/// everything where it was.
#[test]
fn quit_with_unsaved_changes_is_refused_naming_them() {
    let (mut state, mut viewer) = two_reconstructions();
    dirty_alpha(&mut state, &mut viewer);
    let map = json!({}).as_object().cloned().expect("an object");
    let command = tools::parse("quit", Some(&map)).expect("a quit call parses");
    let error = refused(&mut state, &mut viewer, command);
    assert!(
        error.0.contains("alpha has changes that are not on disk."),
        "{error}"
    );
    assert!(!error.0.contains("beta"), "{error}");
    assert!(error.0.contains("save_reconstruction"), "{error}");
    assert!(
        error.0.contains("force_quit_no_confirmation_no_save: true"),
        "{error}"
    );
    assert_eq!(state.scene.len(), 2);
    assert!(state.is_dirty(state.scene[0].id), "the refusal kept alpha");
    let last = state.action_log.entries().last().expect("an entry");
    assert!(last.failed, "{last:?}");
    assert_eq!(last.actor, Actor::Mcp);
    assert_eq!(last.kind, Kind::Session);
    assert!(last.text.starts_with("quit failed: "), "{}", last.text);
}

#[test]
fn a_forced_quit_with_unsaved_changes_quits_and_names_what_it_lost() {
    let (mut state, mut viewer) = two_reconstructions();
    dirty_alpha(&mut state, &mut viewer);
    match quit(
        &mut state,
        &mut viewer,
        json!({ "force_quit_no_confirmation_no_save": true }),
    ) {
        Outcome::Quit(reply) => {
            assert_eq!(reply["quitting"], json!(true), "{reply}");
            assert_eq!(reply["discarded"], json!(["alpha"]), "{reply}");
        }
        _ => panic!("a forced quit must quit"),
    }
}

/// Parse a tool call the way the transport would, without applying it.
fn parsed(name: &str, arguments: Value) -> Command {
    tools::parse(name, Some(arguments.as_object().expect("an object"))).expect("the call parses")
}

/// Apply one frame's batch as the drain does, with the drain's quitting flag.
fn batch(
    state: &mut AppState,
    viewer: &mut Viewer3D,
    quitting: &mut bool,
    commands: Vec<Command>,
) -> Vec<Outcome> {
    apply_as_agent(state, viewer, &mut NoWindow, commands, quitting).outcomes
}

/// The refusal an outcome carries, or a panic naming what it was instead.
#[track_caller]
fn refusal(outcome: &Outcome) -> &ToolError {
    match outcome {
        Outcome::Done(Err(error)) => error,
        Outcome::Done(Ok(_)) => panic!("expected a refusal, got success"),
        Outcome::Deferred(_) => panic!("expected a refusal, got a deferral"),
        Outcome::Quit(_) => panic!("expected a refusal, got a quit"),
    }
}

/// A write the same frame applies after a `quit` would be answered as done and
/// then lost with the viewer, so it is refused and nothing changes.
#[test]
fn a_write_after_a_quit_in_the_same_batch_is_refused_and_not_applied() {
    let (mut state, mut viewer) = two_reconstructions();
    let points = state.scene[0].point_count();
    let mut quitting = false;
    let outcomes = batch(
        &mut state,
        &mut viewer,
        &mut quitting,
        vec![
            parsed("quit", json!({})),
            parsed(
                "delete_point",
                json!({ "reconstruction_label": "alpha", "point": 3 }),
            ),
        ],
    );
    assert!(matches!(outcomes[0], Outcome::Quit(_)), "the quit quits");
    assert!(quitting, "a quit that is not refused sets the flag");
    assert_eq!(refusal(&outcomes[1]).0, super::super::write::QUITTING);
    assert!(!state.any_dirty(), "the refused delete changed nothing");
    assert_eq!(state.scene[0].point_count(), points);
    let last = state.action_log.entries().last().expect("an entry");
    assert!(last.failed, "{last:?}");
    assert_eq!(last.actor, Actor::Mcp);
    assert!(
        last.text
            .starts_with("delete_point failed: The viewer is quitting"),
        "{}",
        last.text
    );
}

/// Every call, a read included, is refused once the viewer is quitting: the
/// rest of the quit's batch, and a batch in a frame after it.
#[test]
fn a_read_after_a_quit_is_refused_in_its_batch_and_after_it() {
    let (mut state, mut viewer) = two_reconstructions();
    let mut quitting = false;
    let outcomes = batch(
        &mut state,
        &mut viewer,
        &mut quitting,
        vec![
            parsed(
                "quit",
                json!({ "force_quit_no_confirmation_no_save": true }),
            ),
            Command::GetScene,
        ],
    );
    assert!(matches!(outcomes[0], Outcome::Quit(_)), "the quit quits");
    assert_eq!(refusal(&outcomes[1]).0, super::super::write::QUITTING);
    let later = batch(
        &mut state,
        &mut viewer,
        &mut quitting,
        vec![Command::GetScene],
    );
    assert_eq!(refusal(&later[0]).0, super::super::write::QUITTING);
}

/// A refused `quit` leaves the viewer running, so the calls after it are
/// applied as usual.
#[test]
fn a_call_after_a_refused_quit_is_applied() {
    let (mut state, mut viewer) = two_reconstructions();
    dirty_alpha(&mut state, &mut viewer);
    let mut quitting = false;
    let outcomes = batch(
        &mut state,
        &mut viewer,
        &mut quitting,
        vec![
            parsed("quit", json!({})),
            parsed(
                "delete_point",
                json!({ "reconstruction_label": "alpha", "point": 4 }),
            ),
        ],
    );
    assert!(refusal(&outcomes[0]).0.starts_with("Did not quit"));
    assert!(!quitting, "a refused quit does not set the flag");
    match &outcomes[1] {
        Outcome::Done(Ok(_)) => {}
        Outcome::Done(Err(error)) => panic!("the delete was refused: {error}"),
        _ => panic!("the delete answers in this frame"),
    }
}
