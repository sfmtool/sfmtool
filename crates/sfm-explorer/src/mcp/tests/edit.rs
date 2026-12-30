// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::state::edits::ConfiguredOp;

// ── The editing surface ─────────────────────────────────────────────────
//
// One fixture for all of it: a node a resection and an adjustment can both run
// on, which is also an `embedded_patches` node with a path, so every family
// here has something to work with. It is the Scene Graph tests' own node, for
// the reason those tests borrow it from each other -- "a node an edit can run
// on" is one thing, and a second answer to it would be a second thing to keep
// in step.
//
// What these assert about an edit is the boundary and not the edit: the version
// it pushed, the reply's shape, the refusal's words, and the one Action Log row
// it left as the agent. What each family *does* to a reconstruction is asserted
// in `state::edits::tests`, over the same `AppState` calls these make.

/// A scene holding one editable node, `run_a`, selected, with a photograph
/// cached for its first two images so the edits that read pixels find them.
pub(super) fn editable() -> (AppState, Viewer3D) {
    let mut state = AppState::new();
    state.append_node(crate::scene_graph::tests::resectable_node(
        "/runs/run_a.sfmr",
    ));
    let id = state.scene[0].id;
    state.select_recon(id);
    let camera = &state.scene[0].recon().image_set.cameras[0];
    let (width, height) = (camera.width, camera.height);
    for index in 0..2 {
        let data: Vec<u8> = (0..(width * height * 3)).map(|i| (i % 251) as u8).collect();
        state.insert_photograph(
            id,
            index,
            sfmtool_core::camera::image::ImageU8::new(width, height, 3, data).unwrap(),
        );
    }
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1280, 720];
    state.window = Some(FakeWindow::default().info());
    (state, viewer)
}

/// How many versions `run_a` holds.
pub(super) fn version_count(state: &AppState) -> usize {
    state.scene[0].history.versions().len()
}

/// The serial of the first node's newest version, as the wire spells it.
fn newest_serial(state: &AppState) -> String {
    let newest = state.scene[0].history.versions().last();
    newest.expect("a version").serial.to_string()
}

/// The Action Log's rows, oldest first, as `(actor, failed, text)`.
pub(super) fn rows(state: &AppState) -> Vec<(Actor, bool, String)> {
    state
        .action_log
        .entries()
        .map(|entry| (entry.actor, entry.failed, entry.text.clone()))
        .collect()
}

/// The failed rows of the Action Log, which is what "one refusal, one entry"
/// is counted over.
pub(super) fn failures(state: &AppState) -> Vec<(Actor, bool, String)> {
    rows(state).into_iter().filter(|row| row.1).collect()
}

/// Nudge image 1 off its stored pose, which is what gives a resection and an
/// adjustment something to pull back.
pub(super) fn perturb(state: &mut AppState, distance: f64) {
    let image = &mut state.scene[0].recon_mut().image_set.images[1];
    image.translation_xyz += nalgebra::Vector3::new(distance, -distance * 0.7, distance * 0.5);
}

/// A point edit pushes a version, and the reply says which one and what it did.
#[test]
fn delete_point_pushes_a_version_the_reply_names() {
    let (mut state, mut viewer) = editable();
    let reply = call(
        &mut state,
        &mut viewer,
        "delete_point",
        json!({ "reconstruction_label": "run_a", "point": 3 }),
    );

    assert_eq!(version_count(&state), 2);
    assert_eq!(reply["reconstruction_label"], "run_a");
    let serial = state.scene[0].history.current_version().serial.to_string();
    assert_eq!(reply["serial"], serial);
    assert_eq!(reply["cursor"], serial);
    assert_eq!(reply["label"], "Deleted point 3 in run_a");
    assert_eq!(reply["dirty"], true);
    // The report is the sentence the edit recorded, serials and all, which is
    // where each family's own numbers are.
    let report = reply["report"].as_str().expect("a report");
    assert!(report.starts_with("Deleted point 3 in run_a"), "{report}");
    assert!(report.contains(&serial), "{report}");

    // And it is the agent's row, not the human's.
    let last = rows(&state).pop().expect("one entry per edit");
    assert_eq!(last, (Actor::Mcp, false, report.to_string()));
}

/// Many points deleted in one call are one version, and the reply has
/// `delete_point`'s shape.
#[test]
fn delete_points_pushes_one_version_the_reply_names() {
    let (mut state, mut viewer) = editable();
    let reply = call(
        &mut state,
        &mut viewer,
        "delete_points",
        json!({ "reconstruction_label": "run_a", "points": [7, 3, 5, 3] }),
    );

    assert_eq!(version_count(&state), 2);
    for point in [3, 5, 7] {
        assert!(state.scene[0].is_point_deleted(point), "{point} survived");
    }
    assert_eq!(reply["reconstruction_label"], "run_a");
    let serial = state.scene[0].history.current_version().serial.to_string();
    assert_eq!(reply["serial"], serial);
    assert_eq!(reply["cursor"], serial);
    assert_eq!(reply["label"], "Deleted 3 points in run_a");
    assert_eq!(reply["dirty"], true);
    assert_eq!(reply["changed"], true);
    let report = reply["report"].as_str().expect("a report");
    assert!(report.starts_with("Deleted 3 points in run_a"), "{report}");
    assert!(report.contains(&serial), "{report}");
    let last = rows(&state).pop().expect("one entry per edit");
    assert_eq!(last, (Actor::Mcp, false, report.to_string()));
}

/// A list naming a dead point, an empty list and a list that is not one of
/// whole numbers are each refused, and none of them pushes a version.
#[test]
fn delete_points_refuses_a_list_it_cannot_delete_whole() {
    let (mut state, mut viewer) = editable();
    call(
        &mut state,
        &mut viewer,
        "delete_point",
        json!({ "reconstruction_label": "run_a", "point": 4 }),
    );
    for (points, expected) in [
        (json!([1, 4]), "no live point at edited index 4"),
        (json!([]), "No points to delete."),
        (json!([1, -2]), "points"),
        (json!("1, 2"), "points"),
    ] {
        let error = refused_call(
            &mut state,
            &mut viewer,
            "delete_points",
            json!({ "reconstruction_label": "run_a", "points": points }),
        );
        assert!(error.0.contains(expected), "{points}: {error}");
        assert_eq!(version_count(&state), 2, "{points}");
    }
    assert!(
        !state.scene[0].is_point_deleted(1),
        "half a list was deleted"
    );
}

/// A retriangulated point pushes a version, and the report names the verdict
/// its own observations supported rather than merely that something happened.
#[test]
fn retriangulate_point_pushes_a_version_that_names_its_verdict() {
    let (mut state, mut viewer) = editable();
    let reply = call(
        &mut state,
        &mut viewer,
        "retriangulate_point",
        json!({ "reconstruction_label": "run_a", "point": 3 }),
    );

    assert_eq!(version_count(&state), 2);
    assert_eq!(reply["reconstruction_label"], "run_a");
    let serial = state.scene[0].history.current_version().serial.to_string();
    assert_eq!(reply["serial"], serial);
    assert_eq!(reply["label"], "Retriangulated point 3 in run_a");
    let report = reply["report"].as_str().expect("a report");
    assert!(
        report.starts_with("Retriangulated point 3 in run_a"),
        "{report}"
    );
    assert!(
        report.contains("finite") || report.contains("infinity") || report.contains("left where"),
        "the report names no verdict: {report}"
    );
    // And where to find the point next: a rewritten point names its new
    // index, and one the answer left as it was says so.
    assert!(
        report.contains(", now point ")
            || report.contains(", unchanged")
            || report.contains("left where it was"),
        "the report names neither a new index nor an unchanged point: {report}"
    );
    let last = rows(&state).pop().expect("one entry per edit");
    assert_eq!(last, (Actor::Mcp, false, report.to_string()));
}

/// The whole-value retriangulation goes to a worker, and the version it comes
/// back with is the node's next one.
#[test]
fn retriangulate_all_points_defers_and_comes_back_with_a_version() {
    let (mut state, mut viewer) = editable();
    let map = json!({ "reconstruction_label": "run_a" })
        .as_object()
        .cloned()
        .expect("an object");
    let command = tools::parse("retriangulate_all_points", Some(&map)).expect("a well-formed call");
    let pending = match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        Outcome::Done(Err(e)) => panic!("expected a deferral, got refusal: {e}"),
        _ => panic!("the retriangulation must defer"),
    };
    assert_eq!(pending.operation_name, "Retriangulate all points");
    state.finish_background_tasks();

    let reply = match super::super::edit::background_reply(&state, &pending).expect("it finished") {
        Ok(ToolOutput::Json(value)) => value,
        Ok(ToolOutput::Png { .. }) => panic!("expected JSON, got an image"),
        Err(e) => panic!("expected success, got refusal: {e}"),
    };
    assert_eq!(version_count(&state), 2);
    assert_eq!(reply["label"], json!("Retriangulated run_a"), "{reply}");
    let report = reply["report"].as_str().expect("a report");
    assert!(report.contains("points moved"), "{report}");
}

/// A reconstruction whose images are taken through two cameras is
/// retriangulated over the wire, not refused.
#[test]
fn retriangulate_all_points_accepts_two_cameras() {
    let (mut state, mut viewer) = editable();
    with_two_cameras(&mut state);
    let map = json!({ "reconstruction_label": "run_a" })
        .as_object()
        .cloned()
        .expect("an object");
    let command = tools::parse("retriangulate_all_points", Some(&map)).expect("a well-formed call");
    let pending = match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        Outcome::Done(Err(e)) => panic!("expected a deferral, got refusal: {e}"),
        _ => panic!("the retriangulation must defer"),
    };
    state.finish_background_tasks();

    match super::super::edit::background_reply(&state, &pending).expect("it finished") {
        Ok(ToolOutput::Json(reply)) => {
            assert_eq!(reply["label"], json!("Retriangulated run_a"), "{reply}")
        }
        Ok(ToolOutput::Png { .. }) => panic!("expected JSON, got an image"),
        Err(e) => panic!("expected success, got refusal: {e}"),
    }
    assert_eq!(version_count(&state), 2);
}

/// `fit` and `consensus_px` are read by both retriangulation tools: absent,
/// the fit over every observation; `consensus` with or without a bound; and a
/// bound that is not a finite, positive number, one given with the fit over
/// every observation, a fit the viewer does not know and a bound that is not a
/// number are refused in a sentence, not a panic.
#[test]
fn the_retriangulation_tools_read_a_fit_and_a_bound() {
    use crate::state::edits::RetriangulateFit;
    for (tool, extra) in [
        ("retriangulate_point", json!({ "point": 3 })),
        ("retriangulate_all_points", json!({})),
    ] {
        let parsed = |arguments: Value| {
            let mut map = extra.as_object().cloned().expect("an object");
            map.insert("reconstruction_label".into(), json!("run_a"));
            map.extend(arguments.as_object().cloned().expect("an object"));
            tools::parse(tool, Some(&map)).map(|command| match command {
                Command::RetriangulatePoint { fit, .. }
                | Command::RetriangulateAllPoints { fit, .. } => fit,
                _ => panic!("{tool} parsed as another command"),
            })
        };
        assert_eq!(
            parsed(json!({})).unwrap(),
            RetriangulateFit::AllObservations
        );
        assert_eq!(
            parsed(json!({ "fit": "all_observations" })).unwrap(),
            RetriangulateFit::AllObservations
        );
        assert_eq!(
            parsed(json!({ "fit": "consensus" })).unwrap(),
            RetriangulateFit::CONSENSUS
        );
        assert_eq!(
            parsed(json!({ "fit": "consensus", "consensus_px": 2.5 })).unwrap(),
            RetriangulateFit::Consensus {
                bound_px: Some(2.5)
            }
        );
        for (arguments, words) in [
            (
                json!({ "fit": "consensus", "consensus_px": 0.0 }),
                "finite, positive number of pixels",
            ),
            (
                json!({ "fit": "consensus", "consensus_px": -1.0 }),
                "finite, positive number of pixels",
            ),
            (
                json!({ "consensus_px": 2.0 }),
                "only with fit \"consensus\"",
            ),
            (
                json!({ "fit": "all_observations", "consensus_px": 2.0 }),
                "only with fit \"consensus\"",
            ),
            (
                json!({ "fit": "ransac" }),
                "does not know the fit \"ransac\"",
            ),
            (
                json!({ "fit": "consensus", "consensus_px": "two" }),
                "consensus_px to be a number",
            ),
        ] {
            let error = parsed(arguments.clone()).expect_err("refused");
            assert!(error.0.contains(words), "{tool} {arguments}: {}", error.0);
        }
    }
}

/// Move observation 1 of the first point of `run_a` with at least five
/// observations 30 px along each axis, toward the middle of its image, and
/// return that point and the image the observation was made in.
fn contaminate_one_observation(state: &mut AppState) -> (u32, u32) {
    let recon = state.scene[0].recon_mut();
    let counts = recon.point_set.observation_counts.clone();
    let point = counts.iter().position(|&c| c >= 5).expect("a long track");
    let row = recon.point_set.observation_offsets[point] + 1;
    let image = recon.point_set.tracks[row].image_index;
    let camera =
        &recon.image_set.cameras[recon.image_set.images[image as usize].camera_index as usize];
    let extent = [camera.width as f32, camera.height as f32];
    let keypoints = recon.point_set.keypoints_xy.as_mut().expect("inline");
    for axis in 0..2 {
        let sign = if keypoints[[row, axis]] > extent[axis] / 2.0 {
            -1.0
        } else {
            1.0
        };
        keypoints[[row, axis]] += sign * 30.0;
    }
    (point as u32, image)
}

/// `retriangulate_point` with the consensus fit pushes its version, and its
/// reply's `consensus` object gives the bound, the counts, the disagreeing
/// observation and what was selected.
#[test]
fn retriangulate_point_by_consensus_reports_what_it_found_and_selected() {
    let (mut state, mut viewer) = editable();
    let (point, image) = contaminate_one_observation(&mut state);
    let reply = call(
        &mut state,
        &mut viewer,
        "retriangulate_point",
        json!({ "reconstruction_label": "run_a", "point": point, "fit": "consensus" }),
    );
    assert_eq!(version_count(&state), 2);
    assert_eq!(
        reply["label"],
        json!(format!(
            "Retriangulated point {point} in run_a with the consensus fit"
        ))
    );
    let now = state.scene[0]
        .edited()
        .live_index_of_base(point)
        .expect("the point survived");
    let consensus = &reply["consensus"];
    let sigma = consensus["median_noise_px"]
        .as_f64()
        .expect("a measured noise");
    assert_eq!(consensus["bound_px"].as_f64(), Some(5.0 * sigma), "{reply}");
    assert_eq!(consensus["moved_points"], json!(1), "{reply}");
    assert_eq!(consensus["no_consensus_count"], json!(0), "{reply}");
    assert_eq!(consensus["disagreeing_count"], json!(1), "{reply}");
    assert_eq!(
        consensus["disagreeing_observations"],
        json!([{ "point_index": now, "observation": 1, "image_index": image }]),
        "{reply}"
    );
    assert_eq!(
        consensus["selected"],
        json!({ "point_index": now, "image_index": image }),
        "{reply}"
    );
    // The fit over every observation carries no such object.
    let reply = call(
        &mut state,
        &mut viewer,
        "retriangulate_point",
        json!({ "reconstruction_label": "run_a", "point": 3 }),
    );
    assert_eq!(reply.get("consensus"), None, "{reply}");
}

/// `retriangulate_all_points` with the consensus fit runs as its own
/// operation, and the version it comes back with carries the `consensus`
/// object at the bound the call gave.
#[test]
fn retriangulate_all_points_by_consensus_comes_back_with_what_it_found() {
    let (mut state, mut viewer) = editable();
    let (point, image) = contaminate_one_observation(&mut state);
    let map = json!({
        "reconstruction_label": "run_a",
        "fit": "consensus",
        "consensus_px": 2.0,
    })
    .as_object()
    .cloned()
    .expect("an object");
    let command = tools::parse("retriangulate_all_points", Some(&map)).expect("a well-formed call");
    let pending = match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        Outcome::Done(Err(e)) => panic!("expected a deferral, got refusal: {e}"),
        _ => panic!("the retriangulation must defer"),
    };
    assert_eq!(
        pending.operation_name,
        "Retriangulate all points with the consensus fit"
    );
    state.finish_background_tasks();

    let reply = match super::super::edit::background_reply(&state, &pending).expect("it finished") {
        Ok(ToolOutput::Json(value)) => value,
        Ok(ToolOutput::Png { .. }) => panic!("expected JSON, got an image"),
        Err(e) => panic!("expected success, got refusal: {e}"),
    };
    assert_eq!(version_count(&state), 2);
    assert_eq!(
        reply["label"],
        json!("Retriangulated run_a with the consensus fit"),
        "{reply}"
    );
    let consensus = &reply["consensus"];
    assert_eq!(consensus["bound_px"], json!(2.0), "{reply}");
    assert_eq!(consensus["median_noise_px"], Value::Null, "{reply}");
    assert_eq!(consensus["disagreeing_count"], json!(1), "{reply}");
    assert_eq!(
        consensus["selected"],
        json!({ "point_index": point, "image_index": image }),
        "{reply}"
    );
    let report = reply["report"].as_str().expect("a report");
    assert!(
        report.contains(" with the consensus fit at 2.000 px: "),
        "{report}"
    );
    assert!(
        report.contains(", 1 disagreeing observation kept"),
        "{report}"
    );
}
/// The refit of every point goes to a worker, and the version it comes back
/// with is the node's next one. Over the bench's fixture, an embedded_patches
/// node with a patch frame per point and a photograph cached for every image.
#[test]
fn refit_all_points_defers_and_comes_back_with_a_version() {
    let (mut state, _) = crate::bench::tests::state();
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1280, 720];
    state.window = Some(FakeWindow::default().info());
    let map = json!({ "reconstruction_label": "demo" })
        .as_object()
        .cloned()
        .expect("an object");
    let command = tools::parse("refit_all_points", Some(&map)).expect("a well-formed call");
    let pending = match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        Outcome::Done(Err(e)) => panic!("expected a deferral, got refusal: {e}"),
        _ => panic!("the refit must defer"),
    };
    assert_eq!(pending.operation_name, "Refit all points");
    state.finish_background_tasks();

    let reply = match super::super::edit::background_reply(&state, &pending).expect("it finished") {
        Ok(ToolOutput::Json(value)) => value,
        Ok(ToolOutput::Png { .. }) => panic!("expected JSON, got an image"),
        Err(e) => panic!("expected success, got refusal: {e}"),
    };
    assert_eq!(version_count(&state), 2);
    assert_eq!(reply["label"], json!("Refit demo"), "{reply}");
    let report = reply["report"].as_str().expect("a report");
    assert!(report.contains("points refit"), "{report}");
}

/// A node whose points carry no patch frame is refused at once, in the greyed
/// menu entry's words, and nothing starts.
#[test]
fn refit_all_points_is_refused_without_patch_frames() {
    let (mut state, mut viewer) = editable();
    let map = json!({ "reconstruction_label": "run_a" })
        .as_object()
        .cloned()
        .expect("an object");
    let command = tools::parse("refit_all_points", Some(&map)).expect("a well-formed call");
    match agent(&mut state, &mut viewer, command) {
        Outcome::Done(Err(e)) => {
            assert!(e.to_string().contains("no patch frame"), "{e}")
        }
        _ => panic!("a node with no patch frames must be refused"),
    }
    assert!(state.running_tasks().next().is_none());
    assert_eq!(version_count(&state), 1);
}

/// Calls `refine_all_normals` on the node `demo` with `normal`, the default step
/// where it is `None`, runs the task it starts, and gives the reply.
fn refined(state: &mut AppState, normal: Option<Value>) -> Value {
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1280, 720];
    state.window = Some(FakeWindow::default().info());
    let mut arguments = json!({ "reconstruction_label": "demo" });
    if let Some(normal) = normal {
        arguments["normal"] = normal;
    }
    let command =
        tools::parse("refine_all_normals", arguments.as_object()).expect("a well-formed call");
    let pending = match agent(state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        Outcome::Done(Err(e)) => panic!("expected a deferral, got refusal: {e}"),
        _ => panic!("the refinement must defer"),
    };
    assert_eq!(pending.operation_name, "Refine all normals");
    state.finish_background_tasks();
    match super::super::edit::background_reply(state, &pending).expect("it finished") {
        Ok(ToolOutput::Json(value)) => value,
        Ok(ToolOutput::Png { .. }) => panic!("expected JSON, got an image"),
        Err(e) => panic!("expected success, got refusal: {e}"),
    }
}

/// The refinement of every normal goes to a worker under the operation name
/// the Background Tasks panel shows, and the version it comes back with is the
/// node's next one, its report the Action Log's sentence. Over the bench's
/// fixture, as for the refit.
#[test]
fn refine_all_normals_defers_and_comes_back_with_a_version() {
    let (mut state, _) = crate::bench::tests::state();
    let reply = refined(&mut state, None);
    assert_eq!(version_count(&state), 2);
    assert_eq!(reply["changed"], json!(true), "{reply}");
    assert_eq!(
        reply["label"],
        json!("Refined the normals of demo with the masked-plane normal"),
        "{reply}"
    );
    let report = reply["report"].as_str().expect("a report");
    assert!(report.contains("finite points turned"), "{report}");
}

/// A refinement that turns no normal, of a node with pending point deletions,
/// answers `changed: true` at the version it made, which holds them merged, and
/// says both in its report. Run again, with nothing left to merge, it answers
/// `changed: false`.
#[test]
fn refine_all_normals_that_turns_nothing_answers_whether_it_merged_edits() {
    let (mut state, _, _) = crate::state::edits::unturnable_state();
    let merged = refined(&mut state, Some(json!({ "op": "grown_plane_normal" })));
    assert_eq!(version_count(&state), 3);
    assert_eq!(merged["changed"], json!(true), "{merged}");
    assert_eq!(merged["values"]["turned"], json!(0), "{merged}");
    let report = merged["report"].as_str().expect("a report");
    let label = merged["label"].as_str().expect("a label");
    assert!(report.starts_with(label), "{label} in {report}");
    assert!(label.ends_with("; pending edits merged"), "{label}");

    let reply = refined(&mut state, Some(json!({ "op": "grown_plane_normal" })));
    assert_eq!(version_count(&state), 4);
    assert_eq!(reply["changed"], json!(false), "{reply}");
    assert_eq!(reply["serial"], json!(newest_serial(&state)), "{reply}");
    assert_eq!(reply["values"]["turned"], json!(0), "{reply}");
    let report = reply["report"].as_str().expect("a report");
    let label = reply["label"].as_str().expect("a label");
    assert!(report.starts_with(label), "{label} in {report}");
    assert!(
        report.starts_with("Refined the normals of demo with the grown-plane normal: 0 of "),
        "{report}"
    );
    assert!(!report.contains("merged"), "{report}");
}

/// `normal` chooses the step, as for `fit_bench_track_normal`; with none it
/// is the masked-plane normal at its defaults. Every normal op is taken, and
/// an old method name is refused with the ops there are. What each step's run
/// writes is the edit's tests' (`state/edits/run_op/tests/refine_all_normals.rs`).
#[test]
fn refine_all_normals_parses_the_step_normal_names() {
    use crate::normal_step::NormalStep;
    let parse = |args: serde_json::Value| {
        tools::parse("refine_all_normals", args.as_object()).map(|command| match command {
            Command::RunOp { op, .. } => {
                assert_eq!(op.id(), "refine_all_normals");
                op
            }
            other => panic!("not a refinement: {other:?}"),
        })
    };
    let step = |args| parse(args).unwrap_or_else(|e| panic!("{e}"));
    let refine = |normal: Value| {
        let op = &sfmtool_ops::RefineAllNormals;
        ConfiguredOp::new(op, json!({ "normal": normal })).expect("taken")
    };
    assert_eq!(
        step(json!({ "reconstruction_label": "demo" })),
        NormalStep::masked_plane().refine_all().expect("taken")
    );
    for member in sfmtool_ops::registry::TRACK_NORMAL {
        let id = member.op.id();
        let named = step(json!({ "reconstruction_label": "demo", "normal": { "op": id } }));
        assert_eq!(named, refine(json!({ "op": id, "params": {} })));
    }
    let coloured = step(json!({
        "reconstruction_label": "demo",
        "normal": { "op": "masked_plane_normal", "params": { "colour_reading": true } },
    }));
    assert_eq!(
        coloured,
        refine(json!({ "op": "masked_plane_normal", "params": { "colour_reading": true } }))
    );
    assert_ne!(coloured, refine(json!({ "op": "masked_plane_normal" })));

    let refused = parse(json!({
        "reconstruction_label": "demo",
        "normal": { "op": "masked_plane" },
    }))
    .expect_err("an old method name is no op")
    .to_string();
    assert!(
        refused.starts_with("refine_all_normals refuses `normal.op`: unknown op \"masked_plane\""),
        "{refused}"
    );
    for member in sfmtool_ops::registry::TRACK_NORMAL {
        assert!(refused.contains(member.op.id()), "{refused}");
    }
    let retired = parse(json!({ "reconstruction_label": "demo", "method": "masked_plane" }))
        .expect_err("method is no argument");
    assert!(
        retired.to_string().contains("has no argument \"method\""),
        "{retired}"
    );
}

/// A node whose points carry no patch frame is refused at once, in the greyed
/// menu entry's words, and nothing starts.
#[test]
fn refine_all_normals_is_refused_without_patch_frames() {
    let (mut state, mut viewer) = editable();
    let map = json!({ "reconstruction_label": "run_a" })
        .as_object()
        .cloned()
        .expect("an object");
    let command = tools::parse("refine_all_normals", Some(&map)).expect("a well-formed call");
    match agent(&mut state, &mut viewer, command) {
        Outcome::Done(Err(e)) => {
            assert!(e.to_string().contains("no patch frame"), "{e}")
        }
        _ => panic!("a node with no patch frames must be refused"),
    }
    assert!(state.running_tasks().next().is_none());
    assert_eq!(version_count(&state), 1);
}

/// The expansion of every track's views goes to a worker under the operation
/// name the Background Tasks panel shows, on six points of the seoul_bull
/// ground truth with an observation taken out of three of the tracks. The
/// version it comes back with is the node's next one, its report the Action
/// Log's sentence with the run's counts, and the value holds the observations
/// the report says were added. A second call, which finds nothing to add,
/// answers with a version of the same reconstruction and `changed: false`.
#[test]
fn expand_all_track_views_adds_observations_and_comes_back_with_a_version() {
    let (mut state, _, _) = crate::state::edits::expand_state();
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1280, 720];
    state.window = Some(FakeWindow::default().info());
    let observations = |state: &AppState| state.scene[0].edited().base.observation_count();
    let before = observations(&state);
    let mut call = |state: &mut AppState| {
        let map = json!({ "reconstruction_label": "demo" })
            .as_object()
            .cloned()
            .expect("an object");
        let command =
            tools::parse("expand_all_track_views", Some(&map)).expect("a well-formed call");
        let pending = match agent(state, &mut viewer, command) {
            Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
            Outcome::Done(Err(e)) => panic!("expected a deferral, got refusal: {e}"),
            _ => panic!("the expansion must defer"),
        };
        assert_eq!(pending.operation_name, "Expand all track views");
        state.finish_background_tasks();
        match super::super::edit::background_reply(state, &pending).expect("it finished") {
            Ok(ToolOutput::Json(value)) => value,
            Ok(ToolOutput::Png { .. }) => panic!("expected JSON, got an image"),
            Err(e) => panic!("expected success, got refusal: {e}"),
        }
    };

    let reply = call(&mut state);
    assert_eq!(version_count(&state), 2);
    assert_eq!(reply["changed"], json!(true), "{reply}");
    assert_eq!(
        reply["label"],
        json!("Expanded the track views of demo"),
        "{reply}"
    );
    let added = observations(&state) - before;
    assert!(added > 0, "{reply}");
    let report = reply["report"].as_str().expect("a report");
    let counts = format!(
        "Expanded the track views of demo: added {added} observation{} to ",
        if added == 1 { "" } else { "s" }
    );
    assert!(report.starts_with(&counts), "{report}");
    for said in [" of 6 points (", " candidate"] {
        assert!(report.contains(said), "{report}");
    }
    // The values are the report's, with only the count of the statuses.
    assert_eq!(reply["serial"], json!(newest_serial(&state)), "{reply}");
    assert_eq!(reply["values"]["added"], json!(added), "{reply}");
    assert_eq!(reply["values"]["points"], json!({ "count": 6 }), "{reply}");
    // The node holds no SIFT index, and the run says so.
    let skipped = &reply["values"]["sift_index_skipped"];
    assert_eq!(*skipped, json!("no_features"), "{reply}");

    let again = call(&mut state);
    assert_eq!(version_count(&state), 3, "{again}");
    assert_eq!(again["changed"], json!(false), "{again}");
    assert_eq!(again["serial"], json!(newest_serial(&state)), "{again}");
    assert_eq!(again["values"]["added"], json!(0), "{again}");
    let report = again["report"].as_str().expect("a report");
    assert!(
        report.starts_with("Expanded the track views of demo: added 0 observations to 0 of 6 "),
        "{report}"
    );
}

/// The tool's settings are its op's params, read by their schema: a setting
/// left out is its default, and one the op does not take is refused by its
/// path under the arguments, as is every source of views switched off.
#[test]
fn expand_all_track_views_parses_its_op_s_params_and_refuses_by_path() {
    let parse = |args: serde_json::Value| {
        tools::parse("expand_all_track_views", args.as_object()).map(|command| match command {
            Command::RunOp { op, .. } => {
                assert_eq!(op.id(), "expand_all_track_views");
                op
            }
            other => panic!("not an expansion: {other:?}"),
        })
    };
    let defaults = ConfiguredOp::at_defaults(&sfmtool_ops::ExpandAllTrackViews);
    assert_eq!(
        parse(json!({ "reconstruction_label": "demo" })).expect("taken"),
        defaults
    );
    let set = parse(json!({
        "reconstruction_label": "demo",
        "geometry": { "min_relative_zncc": 0.5 },
    }))
    .expect("taken");
    let params = json!({ "geometry": { "min_relative_zncc": 0.5 } });
    let expected = ConfiguredOp::new(&sfmtool_ops::ExpandAllTrackViews, params);
    assert_eq!(set, expected.expect("taken"));
    assert_ne!(set, defaults);

    let off = parse(json!({
        "reconstruction_label": "demo",
        "geometry": { "enabled": false },
        "sift_index": { "enabled": false },
    }))
    .expect_err("no source is on")
    .to_string();
    assert!(
        off.starts_with(
            "expand_all_track_views refuses `geometry.enabled`: no source of views is switched on"
        ),
        "{off}"
    );
    for (geometry, says) in [
        (
            json!({ "min_relative_zncc": 1.5 }),
            "expand_all_track_views refuses `geometry.min_relative_zncc`: 1.5 is outside the \
             range 0.0..=1.0",
        ),
        (
            json!({ "min_relative_zncc": "high" }),
            "expand_all_track_views refuses `geometry.min_relative_zncc`: ",
        ),
        (
            json!({ "bar": 0.5 }),
            "expand_all_track_views refuses `geometry.bar`: unknown key; the keys here are \
             `enabled`, `min_relative_zncc`, `min_relative_zncc_long_move`",
        ),
    ] {
        let refused = parse(json!({ "reconstruction_label": "demo", "geometry": geometry }))
            .expect_err("the op does not take it")
            .to_string();
        assert!(refused.starts_with(says), "{refused}");
    }
    let flat = parse(json!({ "reconstruction_label": "demo", "min_relative_zncc": 0.5 }))
        .expect_err("the bar is the geometry's");
    assert!(
        flat.to_string()
            .contains("has no argument \"min_relative_zncc\""),
        "{flat}"
    );
}

/// A node whose points carry no patch frame is refused at once, in the greyed
/// menu entry's words, and nothing starts.
#[test]
fn expand_all_track_views_is_refused_without_patch_frames() {
    let (mut state, mut viewer) = editable();
    let map = json!({ "reconstruction_label": "run_a" })
        .as_object()
        .cloned()
        .expect("an object");
    let command = tools::parse("expand_all_track_views", Some(&map)).expect("a well-formed call");
    match agent(&mut state, &mut viewer, command) {
        Outcome::Done(Err(e)) => {
            let refused = e.to_string();
            assert!(
                refused.starts_with("Expand all track views of run_a refused: "),
                "{refused}"
            );
            assert!(refused.contains("no patch frame"), "{refused}");
        }
        _ => panic!("a node with no patch frames must be refused"),
    }
    assert!(state.running_tasks().next().is_none());
    assert_eq!(version_count(&state), 1);
}

/// Starts `prune_covered_observations` with `arguments` on a fresh node it runs
/// on, waits for it, and gives the state and the reply.
fn pruned(mut arguments: Value) -> (AppState, Value) {
    let (mut state, mut viewer) = editable();
    // The fixture's points carry no patch frame, so the node the wire acts on
    // is the one that does.
    state.scene.clear();
    state.append_node(crate::scene_graph::tests::prunable_node("/runs/run_a.sfmr"));
    arguments["reconstruction_label"] = json!("run_a");
    let command = tools::parse("prune_covered_observations", arguments.as_object())
        .expect("a well-formed call");
    let pending = match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        Outcome::Done(Err(e)) => panic!("expected a deferral, got refusal: {e}"),
        _ => panic!("the prune must defer"),
    };
    assert_eq!(pending.operation_name, "Prune covered observations");
    state.finish_background_tasks();
    match super::super::edit::background_reply(&state, &pending).expect("it finished") {
        Ok(ToolOutput::Json(reply)) => (state, reply),
        Ok(ToolOutput::Png { .. }) => panic!("expected JSON, got an image"),
        Err(e) => panic!("expected success, got refusal: {e}"),
    }
}

/// An op's tool goes to a worker, and the version it comes back with holds what
/// core gives at the settings of the call, which are not the defaults.
#[test]
fn an_op_s_tool_defers_and_comes_back_with_the_version_core_gives() {
    use sfmtool_core::reconstruction::prune_covered::{
        prune_covered_observations, PruneCoveredOptions,
    };
    let node = crate::scene_graph::tests::prunable_node("/runs/run_a.sfmr");
    let by_core = |options| {
        prune_covered_observations(
            node.edited(),
            &options,
            &sfmtool_core::progress::Progress::none(),
        )
        .expect("the fixture carries frames, pixels and poses")
        .0
    };
    let options = PruneCoveredOptions {
        ratio: 4.0,
        ..Default::default()
    };
    let expected = by_core(options);
    assert!(expected != by_core(PruneCoveredOptions::default()));

    let (state, reply) = pruned(json!({ "ratio": 4.0 }));
    assert_eq!(version_count(&state), 2);
    assert!(*state.scene[0].edited() == expected);
    assert_eq!(
        reply["label"],
        json!("Pruned covered observations in run_a")
    );
    let report = reply["report"].as_str().expect("a report");
    assert!(report.contains("observations retired"), "{report}");
}

/// A run of an op that changes nothing answers `changed: false` at the version
/// it made, which holds the reconstruction of the one before it.
#[test]
fn an_op_s_tool_that_changes_nothing_answers_changed_false() {
    let (state, reply) = pruned(json!({ "footprint_fraction": 0.02 }));
    assert_eq!(version_count(&state), 2);
    assert_eq!(reply["changed"], json!(false), "{reply}");
    assert_eq!(reply["serial"], json!(newest_serial(&state)), "{reply}");
    let report = reply["report"].as_str().expect("a report");
    assert!(report.contains("no effect"), "{report}");
}

/// A setting an op does not take is refused at the parse, by its path: one the
/// schema refuses, and one only the op's own check does.
#[test]
fn an_op_s_tool_refuses_a_setting_by_its_path() {
    for (setting, value, why) in [
        ("ratio", json!(0.5), "0.5 is outside the range 1.0.."),
        ("min_observations", json!("two"), "expected "),
        (
            "footprint_fraction",
            json!(0),
            "the footprint fraction must be finite and above zero, and 0 is not",
        ),
    ] {
        let mut arguments = json!({ "reconstruction_label": "run_a" });
        arguments[setting] = value;
        let refused = tools::parse("prune_covered_observations", arguments.as_object())
            .expect_err("not a setting the op takes");
        let expected = format!("prune_covered_observations refuses `{setting}`: {why}");
        assert!(refused.0.starts_with(&expected), "{refused}");
    }
}

/// An edit the state refuses pushes no version, answers in the state's words,
/// and leaves exactly one failed row.
#[test]
fn a_refused_edit_pushes_no_version_and_is_logged_once() {
    let (mut state, mut viewer) = editable();
    state.action_log.clear();
    let error = refused_call(
        &mut state,
        &mut viewer,
        "delete_camera_image",
        json!({ "reconstruction_label": "run_a", "camera_image": 99 }),
    );
    assert!(error.0.contains("out of range"), "{error}");
    assert_eq!(version_count(&state), 1);
    assert_eq!(failures(&state).len(), 1, "{:?}", rows(&state));
}

/// A bulk edit renumbers the image set, and the reply is read off the version
/// it pushed rather than off the request.
#[test]
fn delete_camera_image_renumbers_and_reports_the_version() {
    let (mut state, mut viewer) = editable();
    let before = state.scene[0].recon().image_set.images.len();
    let reply = call(
        &mut state,
        &mut viewer,
        "delete_camera_image",
        json!({ "reconstruction_label": "run_a", "camera_image": 1 }),
    );
    assert_eq!(
        state.scene[0].recon().image_set.images.len(),
        before - 1,
        "the image set did not shrink"
    );
    assert!(
        reply["label"]
            .as_str()
            .expect("a label")
            .starts_with("Deleted image "),
        "{reply}"
    );
}

/// The resection lands as the node's next version, and its report is the
/// resection's own summary.
#[test]
fn resecting_pushes_a_version_and_reports_the_estimate() {
    let (mut state, mut viewer) = editable();
    let id = state.scene[0].id;
    crate::resect::tests::give_cluster_patches(&mut state, id);
    perturb(&mut state, 0.30);
    let reply = worked(
        &mut state,
        &mut viewer,
        "resect_camera_image",
        json!({ "reconstruction_label": "run_a", "camera_image": 1 }),
    );
    assert_eq!(version_count(&state), 2);
    let report = reply["report"].as_str().expect("a report");
    assert!(report.starts_with("Resected "), "{report}");
    assert!(report.contains("inliers"), "{report}");
    assert_eq!(reply["values"]["image_name"], "image_001.jpg");
    assert!(reply["values"]["translation"].as_f64().unwrap() > 0.1);
    assert!(report.contains(" clusters)"), "{report}");
}

/// A camera image with no pose is resected as any other, and given one.
#[test]
fn resecting_an_unposed_camera_image_registers_it() {
    let (mut state, mut viewer) = editable();
    let id = state.scene[0].id;
    crate::resect::tests::give_cluster_patches(&mut state, id);
    state.scene[0].recon_mut().image_set.images[1].translation_xyz =
        nalgebra::Vector3::from_element(f64::NAN);
    let reply = worked(
        &mut state,
        &mut viewer,
        "resect_camera_image",
        json!({ "reconstruction_label": "run_a", "camera_image": 1 }),
    );
    assert_eq!(version_count(&state), 2);
    assert!(state.scene[0].recon().image_set.images[1].is_posed());
    let report = reply["report"].as_str().expect("a report");
    assert!(report.contains(" clusters), registered, "), "{report}");
}

/// A refusal to begin is the greyed menu entry's reason, answered at once, and is
/// the one row the log gets.
#[test]
fn a_resection_with_too_few_posed_images_is_refused_in_the_states_words() {
    let (mut state, mut viewer) = editable();
    let id = state.scene[0].id;
    for image in &mut state.scene[0].recon_mut().image_set.images[3..] {
        image.translation_xyz.x = f64::NAN;
    }
    let refusal = state
        .resect_image_refusal(crate::scene::ImageRef::new(id, 1))
        .expect("two others are posed");
    state.action_log.clear();
    let arguments = json!({ "reconstruction_label": "run_a", "camera_image": 1 });
    let error = refused_call(&mut state, &mut viewer, "resect_camera_image", arguments);
    assert!(error.0.ends_with(&refusal), "{error}");
    assert_eq!(version_count(&state), 1);

    let failed = failures(&state);
    assert_eq!(failed.len(), 1, "one refusal is one entry");
    // The state's own sentence, not the drain's `{tool} failed: …` wrapper.
    assert_eq!(failed[0].2, error.0);
    assert_eq!(failed[0].0, Actor::Mcp);
}

/// A resection with files to build is in the slow queue and one with none in the
/// fast queue, on the running task, on the finished one and on the handle; a run
/// that cannot build pushes no version.
#[test]
fn a_resection_is_in_the_queue_its_missing_files_choose() {
    use crate::resect::tests::{give_cluster_patches, take_cluster_patches};
    let (mut state, mut viewer) = editable();
    let id = state.scene[0].id;
    let path = give_cluster_patches(&mut state, id);
    take_cluster_patches(&mut state, id, &path);
    for (queue, versions) in [("slow", 1), ("fast", 2)] {
        let task = state
            .start_resect_image(crate::scene::ImageRef::new(id, 1))
            .expect("three others are posed");
        let pending = super::super::edit::started_or(
            &state,
            Some(task),
            super::super::Answer::Version(id),
            |_| panic!("a task runs"),
        );
        let super::super::Outcome::Deferred(super::super::Deferred::Background(mut pending)) =
            pending
        else {
            panic!("the call waits for the task");
        };
        pending.queued -= super::super::REPLY_DIRECTLY_WITHIN;
        let handle = super::super::edit::background_reply(&state, &pending)
            .expect("past the window")
            .expect("a handle");
        let super::super::ToolOutput::Json(handle) = handle else {
            panic!("a handle is JSON");
        };
        assert_eq!(handle["queue"], queue);
        for finished in [false, true] {
            if finished {
                state.finish_background_task(task);
            }
            let read = call(
                &mut state,
                &mut viewer,
                "get_background_tasks",
                json!({ "operation_id": task }),
            );
            assert_eq!(read["queue"], queue, "{read}");
            assert_eq!(read["running"], !finished, "{read}");
        }
        // The slow run has no photograph to build from.
        assert_eq!(version_count(&state), versions);
        give_cluster_patches(&mut state, id);
    }
}

/// Start a `bundle_adjust` the way the frame does, let the operation finish,
/// and answer it the way the readback phase does.
///
/// The tool defers rather than answering inside the call, so a test that wants
/// the reply has to do what the frame does: start it, let the worker run, and
/// ask [`super::super::edit::background_reply`] for the answer.
#[track_caller]
pub(super) fn adjusted(state: &mut AppState, viewer: &mut Viewer3D, arguments: Value) -> Value {
    let map = arguments.as_object().cloned().expect("an object");
    let command = tools::parse("bundle_adjust", Some(&map)).expect("a well-formed call");
    let pending = match agent(state, viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        Outcome::Done(Err(e)) => panic!("expected a deferral, got refusal: {e}"),
        _ => panic!("bundle_adjust must defer"),
    };
    state.finish_background_tasks();
    match super::super::edit::background_reply(state, &pending).expect("the operation finished") {
        Ok(ToolOutput::Json(value)) => value,
        Ok(ToolOutput::Png { .. }) => panic!("expected JSON, got an image"),
        Err(e) => panic!("expected success, got refusal: {e}"),
    }
}

/// Every camera of the node's value switched to a four-coefficient
/// `SFMTOOL_PINHOLE` whose spline is flat, which projects exactly as the
/// pinhole it replaces.
fn with_flat_spline_cameras(state: &mut AppState) {
    let recon = state.scene[0].recon_mut();
    for camera in &mut recon.image_set.cameras {
        let (f, _) = camera.focal_lengths();
        let (cx, cy) = camera.principal_point();
        camera.model = sfmtool_core::CameraModel::SfmtoolPinhole {
            focal_length: f,
            principal_point_x: cx,
            principal_point_y: cy,
            bspline_rho_max: 1.0,
            bspline: vec![0.0; 4],
        };
    }
}

/// `run_a` with its camera made a single-focal `SIMPLE_PINHOLE`, which can
/// release its focal and has no distortion, and a copy of its original
/// two-focal `PINHOLE` as camera 1 taking image 2, whose focal cannot be
/// released. Two cameras through the same lens, so the observations still
/// describe the geometry.
fn with_two_cameras(state: &mut AppState) {
    let recon = state.scene[0].recon_mut();
    let original = recon.image_set.cameras[0].clone();
    let camera = &mut recon.image_set.cameras[0];
    let (f, _) = camera.focal_lengths();
    let (cx, cy) = camera.principal_point();
    camera.model = sfmtool_core::CameraModel::SimplePinhole {
        focal_length: f,
        principal_point_x: cx,
        principal_point_y: cy,
    };
    recon.image_set.cameras.push(original);
    recon.image_set.images[2].camera_index = 1;
}

/// The defaults reach every camera, and a `cameras` entry overrides them for
/// the camera it names; the label says what each camera released.
#[test]
fn bundle_adjust_releases_each_camera_as_its_entry_says() {
    let (mut state, mut viewer) = editable();
    with_two_cameras(&mut state);
    perturb(&mut state, 0.02);

    // The default focal release reaches camera 1 too, whose PINHOLE model
    // cannot take it: the core function's refusal, naming it.
    let map = json!({ "reconstruction_label": "run_a", "release_focal": true })
        .as_object()
        .cloned()
        .expect("an object");
    let command = tools::parse("bundle_adjust", Some(&map)).expect("a well-formed call");
    let pending = match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        _ => panic!("bundle_adjust must defer"),
    };
    state.finish_background_tasks();
    let Err(error) =
        super::super::edit::background_reply(&state, &pending).expect("the operation finished")
    else {
        panic!("expected a refusal");
    };
    assert!(error.0.contains("camera 1, a PINHOLE"), "{error}");
    assert_eq!(version_count(&state), 1);

    // Held through its entry, the solve runs and releases camera 0 alone.
    let reply = adjusted(
        &mut state,
        &mut viewer,
        json!({
            "reconstruction_label": "run_a",
            "release_focal": true,
            "cameras": [{ "camera_intrinsics_index": 1, "release_focal": false }]
        }),
    );
    let label = reply["label"].as_str().expect("a label");
    assert_eq!(
        label,
        "Bundle adjusted run_a, camera 0 focal released, camera 1 held"
    );
    let report = reply["report"].as_str().expect("a report");
    assert!(
        report.contains(", camera 0 focal ") && !report.contains("camera 1 focal"),
        "{report}"
    );
    assert_eq!(version_count(&state), 2);
}

/// An entry naming a camera the reconstruction does not have, or one camera
/// twice, is refused before anything starts.
#[test]
fn bundle_adjust_refuses_a_camera_entry_it_cannot_apply() {
    let (mut state, mut viewer) = editable();
    let error = refused_call(
        &mut state,
        &mut viewer,
        "bundle_adjust",
        json!({
            "reconstruction_label": "run_a",
            "cameras": [{ "camera_intrinsics_index": 5 }]
        }),
    );
    assert!(
        error.0.contains("camera_intrinsics_index 5") && error.0.contains("1 camera"),
        "{error}"
    );
    let error = refused_call(
        &mut state,
        &mut viewer,
        "bundle_adjust",
        json!({
            "reconstruction_label": "run_a",
            "cameras": [{ "camera_intrinsics_index": 0 }, { "camera_intrinsics_index": 0 }]
        }),
    );
    assert!(error.0.contains("twice"), "{error}");
    assert_eq!(version_count(&state), 1);
    assert!(state.running_tasks().next().is_none());
}

/// The `cameras` entries parse to overrides whose left-out fields stay open
/// for the defaults, and an entry with an argument it does not have is
/// refused.
#[test]
fn bundle_adjust_parses_its_camera_entries() {
    let map = json!({
        "reconstruction_label": "a",
        "release_focal": true,
        "cameras": [
            { "camera_intrinsics_index": 1, "release_distortion": true, "release_principal_point": true },
            { "camera_intrinsics_index": 0, "release_focal": false, "release_distortion": false }
        ]
    })
    .as_object()
    .cloned()
    .expect("an object");
    let Command::BundleAdjust { cameras, .. } =
        tools::parse("bundle_adjust", Some(&map)).expect("a well-formed call")
    else {
        panic!("not a bundle_adjust");
    };
    assert_eq!(
        cameras,
        vec![
            super::super::CameraReleaseOverride {
                camera_intrinsics_index: 1,
                release_focal: None,
                release_distortion: Some(true),
                release_principal_point: Some(true),
                release_image_focal: None,
                release_image_principal_point: None,
                release_image_radial_bspline: None,
                release_image_rolling_shutter: None,
                rolling_shutter_scanlines: None,
            },
            super::super::CameraReleaseOverride {
                camera_intrinsics_index: 0,
                release_focal: Some(false),
                release_distortion: Some(false),
                release_principal_point: None,
                release_image_focal: None,
                release_image_principal_point: None,
                release_image_radial_bspline: None,
                release_image_rolling_shutter: None,
                rolling_shutter_scanlines: None,
            },
        ]
    );

    for (cameras, expected) in [
        (json!([{ "camera": 0 }]), "has no argument"),
        (
            json!([{ "release_focal": true }]),
            "camera_intrinsics_index",
        ),
        (json!([3]), "cameras"),
        (json!({ "camera_intrinsics_index": 0 }), "cameras"),
    ] {
        let map = json!({ "reconstruction_label": "a", "cameras": cameras })
            .as_object()
            .cloned()
            .expect("an object");
        let error = tools::parse("bundle_adjust", Some(&map)).expect_err("refused at the parse");
        assert!(error.0.contains(expected), "{error}");
    }
}

/// `decision_steps` is off unless the call sets it, as the dialog opens, and
/// `schedule`, which is not an argument of the tool, is refused by name rather
/// than ignored.
#[test]
fn bundle_adjust_parses_its_decision_steps() {
    let parse = |extra: Value| {
        let mut map = json!({ "reconstruction_label": "a" })
            .as_object()
            .cloned()
            .expect("an object");
        map.extend(extra.as_object().cloned().expect("an object"));
        tools::parse("bundle_adjust", Some(&map)).map(|command| match command {
            Command::BundleAdjust { decision_steps, .. } => decision_steps,
            _ => panic!("not a bundle_adjust"),
        })
    };
    assert!(!parse(json!({})).expect("well formed"));
    assert!(parse(json!({ "decision_steps": true })).expect("well formed"));
    let error = parse(json!({ "decision_steps": "off" })).expect_err("refused at the parse");
    assert!(error.0.contains("decision_steps"), "{error}");
    let error = parse(json!({ "schedule": [[null, 1000]] })).expect_err("refused at the parse");
    assert!(error.0.contains("schedule"), "{error}");
}

/// The per-image releases, each camera's override of them, and the prior's
/// widths parse into the request; a prior the wire cannot state is refused at
/// the parse.
#[test]
fn bundle_adjust_parses_its_per_image_releases_and_prior() {
    let map = json!({
        "reconstruction_label": "a",
        "release_image_principal_point": true,
        "cameras": [{ "camera_intrinsics_index": 1, "release_image_focal": true,
                      "release_image_principal_point": false }],
        "image_prior": { "floor": { "principal_point": 0.002 },
                         "fixed": { "focal": 0.01 } }
    })
    .as_object()
    .cloned()
    .expect("an object");
    let Command::BundleAdjust {
        release_image_focal,
        release_image_principal_point,
        cameras,
        image_prior,
        ..
    } = tools::parse("bundle_adjust", Some(&map)).expect("a well-formed call")
    else {
        panic!("not a bundle_adjust");
    };
    assert!(!release_image_focal && release_image_principal_point);
    assert_eq!(cameras[0].release_image_focal, Some(true));
    assert_eq!(cameras[0].release_image_principal_point, Some(false));
    let defaults = sfmtool_core::geometry::ImagePriorOptions::default();
    assert_eq!(image_prior.loose, defaults.loose);
    assert_eq!(image_prior.floor.principal_point, 0.002);
    assert_eq!(image_prior.floor.focal, defaults.floor.focal);
    assert_eq!(
        image_prior.fixed,
        Some(sfmtool_core::geometry::ImagePriorWidths {
            focal: 0.01,
            ..defaults.loose
        })
    );

    for (prior, expected) in [
        (json!({ "wide": {} }), "has no argument"),
        (json!({ "loose": { "f": 0.1 } }), "has no argument"),
        (json!({ "loose": { "focal": 0.0 } }), "positive number"),
        (json!({ "floor": 3 }), "wants floor to be an object"),
        (json!([0.1]), "wants image_prior to be an object"),
    ] {
        let map = json!({ "reconstruction_label": "a", "image_prior": prior.clone() })
            .as_object()
            .cloned()
            .expect("an object");
        let error = tools::parse("bundle_adjust", Some(&map)).expect_err("refused at the parse");
        assert!(error.0.contains(expected), "{prior}: {error}");
    }
}

/// A per-image release on the wire releases each image's principal point, the
/// label says so, and the reply carries the spread of the camera's images and
/// the prior's widths.
#[test]
fn bundle_adjust_reports_the_per_image_spread() {
    let (mut state, mut viewer) = editable();
    perturb(&mut state, 0.02);
    let reply = adjusted(
        &mut state,
        &mut viewer,
        json!({ "reconstruction_label": "run_a", "release_image_principal_point": true }),
    );
    let report = reply["report"].as_str().expect("a report");
    assert!(
        report.contains("principal point released per image"),
        "{report}"
    );
    assert!(
        report.contains(", per-image widths principal point "),
        "{report}"
    );
    let rows = reply["image_adjustments"]
        .as_array()
        .expect("the per-image spread");
    assert_eq!(rows.len(), 1, "{reply}");
    let row = &rows[0];
    assert_eq!(row["camera_intrinsics_index"], 0);
    assert_eq!(row["release_image_principal_point"], true);
    assert_eq!(row["release_image_focal"], false);
    assert_eq!(row["prior_derived"], true);
    assert!(row["prior"]["principal_point"].as_f64().is_some(), "{row}");
    assert_eq!(row["prior"]["focal"], Value::Null);
    assert!(row["principal_point_std_px"].as_array().is_some(), "{row}");
    assert!(row["near_prior"].as_array().is_some(), "{row}");

    // A run with nothing released per image carries no such field.
    let reply = adjusted(
        &mut state,
        &mut viewer,
        json!({ "reconstruction_label": "run_a" }),
    );
    assert_eq!(reply["image_adjustments"], Value::Null, "{reply}");
}

/// The reply's `passes` says how the passes ended and lists what they set
/// aside; with the decision steps off, the default, it is one solve, the entry
/// says so, and the dialog opens on the node as its last adjustment ran.
#[test]
fn bundle_adjust_answers_with_its_passes() {
    let (mut state, mut viewer) = editable();
    perturb(&mut state, 0.02);
    let reply = adjusted(
        &mut state,
        &mut viewer,
        json!({ "reconstruction_label": "run_a", "decision_steps": true }),
    );
    let passes = &reply["passes"];
    assert_eq!(passes["decision_steps"], true, "{reply}");
    assert!(
        ["settled", "pass_limit"].contains(&passes["end"].as_str().expect("an end")),
        "{passes}"
    );
    assert!(passes["passes"].as_u64().expect("a count") >= 1, "{passes}");
    assert!(passes["sigma_px"].as_f64().expect("a noise level") > 0.0);
    for list in [
        "set_aside_observations",
        "set_aside_points",
        "stuck_images",
        "unconstrained_images",
    ] {
        assert!(passes[list].is_array(), "{list}: {passes}");
    }
    let report = reply["report"].as_str().expect("a report");
    assert!(report.contains(" at a noise level of "), "{report}");

    let id = state.scene[0].id;
    state.open_bundle_adjust(id);
    assert_eq!(state.bundle_adjust_prompt.decision_steps_box(), Some(true));
    state.bundle_adjust_prompt = Default::default();

    let reply = adjusted(
        &mut state,
        &mut viewer,
        json!({ "reconstruction_label": "run_a" }),
    );
    let passes = &reply["passes"];
    assert_eq!(passes["decision_steps"], false, "{reply}");
    assert_eq!(passes["end"], "settled", "{passes}");
    assert_eq!(passes["passes"], 1, "{passes}");
    assert_eq!(passes["set_aside_observations"], json!([]), "{passes}");
    assert_eq!(passes["stuck_images"], json!([]), "{passes}");
    let report = reply["report"].as_str().expect("a report");
    assert!(
        report.contains(", one solve over every observation at a noise level of "),
        "{report}"
    );

    state.open_bundle_adjust(id);
    assert_eq!(state.bundle_adjust_prompt.decision_steps_box(), Some(false));
}

/// `switch_camera_model`'s arguments parse into the request the edit takes,
/// with every default left open.
#[test]
fn switch_camera_model_parses_its_request() {
    let map = json!({ "reconstruction_label": "a", "camera_intrinsics_index": 1 })
        .as_object()
        .cloned()
        .expect("an object");
    assert_eq!(
        tools::parse("switch_camera_model", Some(&map)).expect("a well-formed call"),
        Command::SwitchCameraModel {
            reconstruction_label: "a".to_string(),
            request: crate::state::edits::SwitchCameraModelRequest {
                camera: 1,
                ..Default::default()
            },
        }
    );
    let map = json!({
        "reconstruction_label": "a",
        "camera_intrinsics_index": 0,
        "camera_model": "SFMTOOL_FISHEYE",
        "coeff_count": 10,
        "spline_domain_deg": 108.0,
        "theta_fit_deg": 80.0
    })
    .as_object()
    .cloned()
    .expect("an object");
    assert_eq!(
        tools::parse("switch_camera_model", Some(&map)).expect("a well-formed call"),
        Command::SwitchCameraModel {
            reconstruction_label: "a".to_string(),
            request: crate::state::edits::SwitchCameraModelRequest {
                camera: 0,
                camera_model: Some("SFMTOOL_FISHEYE".to_string()),
                coeff_count: Some(10),
                spline_domain_deg: Some(108.0),
                theta_fit_deg: Some(80.0),
                drop_image_adjustments: Vec::new(),
            },
        }
    );
    let map = json!({ "reconstruction_label": "a" })
        .as_object()
        .cloned()
        .expect("an object");
    let error = tools::parse("switch_camera_model", Some(&map)).expect_err("no camera");
    assert!(error.0.contains("camera_intrinsics_index"), "{error}");
}

/// With no model named, a spline camera's switch is a refit of its spline:
/// its own count and domain unless they are named, one version, and the fit's
/// numbers in the reply.
#[test]
fn switch_camera_model_refits_a_spline_with_its_own_count_and_domain_by_default() {
    let (mut state, mut viewer) = editable();
    with_flat_spline_cameras(&mut state);

    let reply = call(
        &mut state,
        &mut viewer,
        "switch_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "coeff_count": 6
        }),
    );
    assert_eq!(
        reply["label"],
        "Refit spline of camera 0 of run_a: 4 → 6 coefficients, domain 45.0° kept"
    );
    assert_eq!(reply["changed"], true);
    let fit = &reply["fit"];
    assert_eq!(fit["theta_fit_source"], "spline_domain");
    assert_eq!(fit["camera_model_before"], "SFMTOOL_PINHOLE");
    assert_eq!(fit["camera_model_after"], "SFMTOOL_PINHOLE");
    assert!(fit["rms_px"].as_f64().is_some_and(|r| r >= 0.0), "{fit}");
    assert!(fit["monotone_constraint"]["active"].is_boolean(), "{fit}");
    let report = reply["report"].as_str().expect("a report");
    assert!(
        report.contains("fit rms ") && report.contains("median error"),
        "{report}"
    );
    let camera = &state.scene[0].recon().image_set.cameras[0];
    let (bspline, rho_max, _) = camera.model.radial_spline().expect("a spline");
    assert_eq!(bspline.len(), 6);
    assert_eq!(
        rho_max.to_bits(),
        1.0f64.to_bits(),
        "the domain end was not kept"
    );
    assert_eq!(version_count(&state), 2);

    // A named domain with the count left out keeps the count.
    let reply = call(
        &mut state,
        &mut viewer,
        "switch_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "spline_domain_deg": 50.0
        }),
    );
    assert_eq!(
        reply["label"],
        "Refit spline of camera 0 of run_a: 6 coefficients kept, domain 45.0° → 50.0°"
    );
    assert!((reply["fit"]["spline_domain_deg"].as_f64().unwrap() - 50.0).abs() < 1e-9);
    assert_eq!(version_count(&state), 3);
}

/// A named model is a switch between models.
#[test]
fn switch_camera_model_switches_to_a_named_model() {
    let (mut state, mut viewer) = editable();
    let before = state.scene[0].recon().image_set.cameras[0]
        .model_name()
        .to_string();
    let reply = call(
        &mut state,
        &mut viewer,
        "switch_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "camera_model": "sfmtool_pinhole"
        }),
    );
    assert_eq!(
        reply["label"],
        format!("Switched camera 0 of run_a from {before} to SFMTOOL_PINHOLE")
    );
    assert_eq!(
        state.scene[0].recon().image_set.cameras[0].model_name(),
        "SFMTOOL_PINHOLE"
    );
    assert_eq!(version_count(&state), 2);
}

/// A camera the image set does not have, and a refit the model cannot make, are
/// refused naming the camera, and push nothing.
#[test]
fn switch_camera_model_refuses_naming_the_camera() {
    let (mut state, mut viewer) = editable();
    with_flat_spline_cameras(&mut state);
    let error = refused_call(
        &mut state,
        &mut viewer,
        "switch_camera_model",
        json!({ "reconstruction_label": "run_a", "camera_intrinsics_index": 5 }),
    );
    assert!(error.0.contains("camera 5 does not exist"), "{error}");
    // SFMTOOL_PINHOLE cannot end its domain at 95°.
    let error = refused_call(
        &mut state,
        &mut viewer,
        "switch_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "spline_domain_deg": 95.0
        }),
    );
    assert!(error.0.contains("camera 0"), "{error}");
    assert!(error.0.contains("spline domain"), "{error}");
    assert_eq!(version_count(&state), 1);
}

/// `run_a`'s camera 0 made `SFMTOOL_PINHOLE`, with image 2 carrying a radial
/// correction and rolling-shutter rates and the camera varying all four
/// per-image parameters.
fn with_lens_corrections_on_camera_0(state: &mut AppState) {
    use crate::test_support::{as_sfmtool_pinhole, with_lens_corrections, LENS_CORRECTIONS};
    let recon = state.scene[0].recon_mut();
    let pinhole = as_sfmtool_pinhole(recon.clone());
    *recon = with_lens_corrections(
        pinhole,
        2,
        LENS_CORRECTIONS,
        sfmtool_core::camera::RollingShutterScanlines::Rows,
    );
}

/// `drop_per_image_adjustments` names per-image parameters by the camera's
/// `per_image_adjustments` words; an unknown word, one named twice, one the
/// camera does not vary, a value that is not an array, and the argument in the
/// proposal form are refused, and push nothing.
#[test]
fn switch_camera_model_checks_its_drops() {
    let (mut state, mut viewer) = editable();
    with_lens_corrections_on_camera_0(&mut state);
    let switch = |drops: Value| {
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "camera_model": "SFMTOOL_FISHEYE",
            "drop_per_image_adjustments": drops,
        })
    };
    for (drops, needle) in [
        (json!(["shutter"]), "got \"shutter\""),
        (json!(["focal", "focal"]), "names \"focal\" twice"),
        (json!("focal"), "an array of"),
        (json!([3]), "an array of"),
    ] {
        let error = refused_call(
            &mut state,
            &mut viewer,
            "switch_camera_model",
            switch(drops),
        );
        assert!(error.0.contains(needle), "{needle}: {error}");
    }
    let map = json!({
        "reconstruction_label": "run_a",
        "proposal": true,
        "drop_per_image_adjustments": ["focal"],
    })
    .as_object()
    .cloned()
    .expect("an object");
    let error = tools::parse("switch_camera_model", Some(&map)).expect_err("the proposal form");
    assert!(
        error.0.contains("takes no drop_per_image_adjustments"),
        "{error}"
    );
    assert_eq!(version_count(&state), 1);

    // A camera that varies nothing per image has nothing to drop.
    let (mut state, mut viewer) = editable();
    let error = refused_call(
        &mut state,
        &mut viewer,
        "switch_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "drop_per_image_adjustments": ["principal_point"],
        }),
    );
    assert!(
        error
            .0
            .contains("camera 0 does not vary its principal point per image"),
        "{error}"
    );
    let error = refused_call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "drop_per_image_adjustments": ["focal"],
        }),
    );
    assert!(error.0.contains("does not vary its focal"), "{error}");
    assert!(state.camera_model_proposal.is_none());
    assert_eq!(version_count(&state), 1);
}

/// A switch to a model that cannot carry the radial correction and the
/// rates is refused while they are kept, and with them dropped it switches,
/// naming the drops in the label and the fit.
#[test]
fn switch_camera_model_drops_what_it_is_asked_to() {
    let (mut state, mut viewer) = editable();
    with_lens_corrections_on_camera_0(&mut state);
    let error = refused_call(
        &mut state,
        &mut viewer,
        "switch_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "camera_model": "SFMTOOL_FISHEYE",
            "drop_per_image_adjustments": ["radial_bspline"],
        }),
    );
    assert!(error.0.contains("rolling-shutter rates"), "{error}");
    assert!(error.0.contains("drop them per image"), "{error}");
    assert_eq!(version_count(&state), 1);

    let reply = call(
        &mut state,
        &mut viewer,
        "switch_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "camera_model": "SFMTOOL_FISHEYE",
            "drop_per_image_adjustments": ["rolling_shutter", "radial_bspline"],
        }),
    );
    assert_eq!(
        reply["label"],
        "Switched camera 0 of run_a from SFMTOOL_PINHOLE to SFMTOOL_FISHEYE, dropped \
         per-image radial correction and rolling-shutter rates"
    );
    assert_eq!(
        reply["fit"]["dropped_per_image_adjustments"],
        json!(["radial_bspline", "rolling_shutter"])
    );
    let flags = state.scene[0]
        .recon()
        .image_set
        .camera_per_image_adjustments(0);
    assert!(flags.focal && flags.principal_point);
    assert!(!flags.radial_bspline && !flags.rolling_shutter);
    assert_eq!(version_count(&state), 2);
}

/// The proposed block lists each per-image parameter the camera varies with
/// whether the proposal drops it and whether the target requires it; a target
/// that cannot carry the corrections drops them on its own, and a refit that
/// can keeps them unless asked.
#[test]
fn propose_camera_model_reports_and_takes_its_drops() {
    let (mut state, mut viewer) = editable();
    with_lens_corrections_on_camera_0(&mut state);
    let entries = |proposed: &Value| -> Vec<(String, bool, bool)> {
        proposed["per_image_adjustment_drops"]
            .as_array()
            .expect("a list")
            .iter()
            .map(|e| {
                (
                    e["parameter"].as_str().unwrap().to_string(),
                    e["drop"].as_bool().unwrap(),
                    e["required"].as_bool().unwrap(),
                )
            })
            .collect()
    };
    let owned = |rows: &[(&str, bool, bool)]| -> Vec<(String, bool, bool)> {
        rows.iter()
            .map(|&(p, d, r)| (p.to_string(), d, r))
            .collect()
    };
    let reply = call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "camera_model": "SFMTOOL_FISHEYE",
        }),
    );
    let proposed = &reply["proposed"];
    assert_eq!(
        entries(proposed),
        owned(&[
            ("focal", false, false),
            ("principal_point", false, false),
            ("radial_bspline", true, true),
            ("rolling_shutter", true, true),
        ])
    );
    assert_eq!(
        proposed["request"]["drop_per_image_adjustments"],
        json!(["radial_bspline", "rolling_shutter"])
    );
    assert_eq!(proposed["refusal"], Value::Null, "{proposed}");

    // The camera's own spline model keeps the corrections, and drops what
    // the call names.
    let reply = call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "drop_per_image_adjustments": ["principal_point"],
        }),
    );
    let proposed = &reply["proposed"];
    assert_eq!(proposed["refit_spline"], true);
    assert_eq!(
        entries(proposed),
        owned(&[
            ("focal", false, false),
            ("principal_point", true, false),
            ("radial_bspline", false, false),
            ("rolling_shutter", false, false),
        ])
    );
    assert_eq!(proposed["refusal"], Value::Null, "{proposed}");
    assert_eq!(version_count(&state), 1);
}

/// An `SFMTOOL_PINHOLE` refit on a new domain end keeps the radial correction
/// and refits it: the proposal lists it as neither dropped nor required but
/// refitted, its fit reports the images' refit, and the direct switch, which
/// used to refuse it, switches and reports the same.
#[test]
fn a_moved_domain_refits_the_radial_correction_over_the_wire() {
    let (mut state, mut viewer) = editable();
    with_lens_corrections_on_camera_0(&mut state);
    let reply = call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "spline_domain_deg": 45.0,
        }),
    );
    let proposed = &reply["proposed"];
    assert_eq!(proposed["refusal"], Value::Null, "{proposed}");
    let radial = proposed["per_image_adjustment_drops"]
        .as_array()
        .expect("a list")
        .iter()
        .find(|e| e["parameter"] == "radial_bspline")
        .expect("the camera varies it")
        .clone();
    assert_eq!(
        radial,
        json!({ "parameter": "radial_bspline", "drop": false, "required": false, "refitted": true })
    );
    assert_eq!(proposed["request"]["drop_per_image_adjustments"], json!([]));
    let refitted = &proposed["fit"]["radial_corrections"];
    assert!(
        refitted["rms_px"].as_f64().is_some_and(|r| r >= 0.0),
        "{refitted}"
    );
    assert!(
        refitted["max_px"].as_f64() >= refitted["rms_px"].as_f64(),
        "{refitted}"
    );
    let images = refitted["images"].as_array().expect("a list");
    assert!(images.iter().any(|i| i["image"] == 2), "{refitted}");
    assert!(images[0]["radial_bspline"]
        .as_array()
        .is_some_and(|e| e.len() == 2));
    // The camera's own domain end carries the correction as it is.
    let reply = call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        json!({ "reconstruction_label": "run_a", "camera_intrinsics_index": 0 }),
    );
    assert_eq!(reply["proposed"]["fit"]["radial_corrections"], Value::Null);
    call(
        &mut state,
        &mut viewer,
        "cancel_camera_model_proposal",
        json!({ "reconstruction_label": "run_a" }),
    );

    let reply = call(
        &mut state,
        &mut viewer,
        "switch_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "spline_domain_deg": 45.0,
        }),
    );
    let fit = &reply["fit"];
    assert_eq!(fit["dropped_per_image_adjustments"], json!([]));
    assert!(
        fit["radial_corrections"]["max_px"].as_f64().is_some(),
        "{fit}"
    );
    let flags = state.scene[0]
        .recon()
        .image_set
        .camera_per_image_adjustments(0);
    assert!(flags.radial_bspline && flags.rolling_shutter);
    assert_eq!(version_count(&state), 2);
}

/// The adjustment runs on the node's value and reports its residuals.
#[test]
fn bundle_adjust_pushes_a_version_and_reports_its_residuals() {
    let (mut state, mut viewer) = editable();
    perturb(&mut state, 0.02);
    let reply = adjusted(
        &mut state,
        &mut viewer,
        json!({ "reconstruction_label": "run_a" }),
    );
    assert_eq!(version_count(&state), 2);
    let report = reply["report"].as_str().expect("a report");
    assert!(report.contains("median residual"), "{report}");
    assert!(!report.contains("focal released"), "{report}");
    // An operation that finished inside the window answers as it always did:
    // no handle, and nothing for a reader to discriminate on.
    assert_eq!(reply["running"], Value::Null, "{reply}");
}

/// An operation that outlives the window answers with a handle instead.
#[test]
fn a_slow_adjustment_answers_with_a_handle_naming_it() {
    let (mut state, _viewer) = editable();
    let id = state.scene[0].id;
    // A worker held open, so the operation is still running when the reply is
    // asked for; and a call that started long enough ago to be past the window,
    // which is what the frame's clock would have reached.
    let (open, held) = std::sync::mpsc::channel::<()>();
    state
        .start_background_task(
            crate::background::Operation::BUNDLE_ADJUST,
            id,
            Box::new(move |_progress| {
                let _ = held.recv();
                crate::background::Finished::Failed("nothing".to_string())
            }),
        )
        .expect("nothing else is running");
    let task = state.running_tasks().next().expect("running");
    let pending = super::super::BackgroundReply {
        operation_id: task.id,
        operation_name: task.operation.name,
        queue: task.queue,
        answer: super::super::Answer::Version(id),
        label: task.label.clone(),
        queued: std::time::Instant::now() - super::super::REPLY_DIRECTLY_WITHIN,
    };

    let reply =
        match super::super::edit::background_reply(&state, &pending).expect("past the window") {
            Ok(ToolOutput::Json(value)) => value,
            _ => panic!("a handle is JSON"),
        };
    assert_eq!(reply["running"], json!(true), "{reply}");
    assert_eq!(reply["operation"], json!("Bundle adjust"), "{reply}");
    assert_eq!(reply["queue"], json!("slow"), "{reply}");
    assert_eq!(reply["reconstruction_label"], json!("run_a"), "{reply}");
    assert_eq!(
        reply["operation_id"],
        json!(pending.operation_id),
        "{reply}"
    );

    // Inside the window and still running, there is no answer yet: the frame
    // moves on and asks again.
    let fresh = super::super::BackgroundReply {
        queued: std::time::Instant::now(),
        ..pending
    };
    assert!(
        super::super::edit::background_reply(&state, &fresh).is_none(),
        "an operation inside the window answered early",
    );

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
}

/// A background edit that ran to its end and found nothing to change pushes no
/// version, and its reply says so: `changed: false`, at the version the node
/// still stands at, with the run's own sentence as the report.
#[test]
fn a_background_edit_that_changes_nothing_answers_changed_false() {
    let (mut state, _viewer) = editable();
    let id = state.scene[0].id;
    let before = state.node(id).expect("loaded").history.current_version();
    let (serial, label) = (before.serial.to_string(), before.label.clone());
    state
        .start_background_task(
            crate::state::edits::operation_of(&sfmtool_ops::PruneCoveredObservations)
                .expect("it edits one reconstruction"),
            id,
            Box::new(|_progress| {
                crate::background::Finished::NoChange("Nothing to prune".to_string())
            }),
        )
        .expect("nothing else is running");
    let task = state.running_tasks().next().expect("running");
    let pending = super::super::BackgroundReply {
        operation_id: task.id,
        operation_name: task.operation.name,
        queue: task.queue,
        answer: super::super::Answer::Version(id),
        label: task.label.clone(),
        queued: std::time::Instant::now(),
    };
    state.finish_background_tasks();
    assert_eq!(version_count(&state), 1);

    let reply = match super::super::edit::background_reply(&state, &pending)
        .expect("the operation has finished")
    {
        Ok(ToolOutput::Json(value)) => value,
        _ => panic!("a version reply is JSON"),
    };
    assert_eq!(reply["changed"], json!(false), "{reply}");
    assert_eq!(reply["serial"], json!(serial), "{reply}");
    assert_eq!(reply["cursor"], json!(serial), "{reply}");
    assert_eq!(reply["label"], json!(label), "{reply}");
    assert_eq!(reply["report"], json!("Nothing to prune"), "{reply}");
}

/// The conversion is a background task on the wire, and `get_scene` says what
/// it changed: one call defers, the frame answers with the version it pushed,
/// and the node's `feature_source` has flipped.
#[test]
fn convert_to_embedded_patches_defers_and_flips_the_feature_source() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let (mut state, id) = crate::state::edits::tests::convertible_state(dir.path());
    state.select_recon(id);
    state.window = Some(FakeWindow::default().info());
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1280, 720];

    let before = call(&mut state, &mut viewer, "get_scene", json!({}));
    let node = &before["scene"][0];
    assert_eq!(node["feature_source"], json!("sift_files"), "{before}");
    assert_eq!(node["has_patch_data"], json!(false), "{before}");

    let map = json!({ "reconstruction_label": "run_a" })
        .as_object()
        .cloned()
        .expect("an object");
    let command =
        tools::parse("convert_to_embedded_patches", Some(&map)).expect("a well-formed call");
    let pending = match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        Outcome::Done(Err(e)) => panic!("expected a deferral, got refusal: {e}"),
        _ => panic!("the conversion must defer"),
    };
    assert_eq!(pending.operation_name, "Convert to embedded patches");
    state.finish_background_tasks();

    let reply = match super::super::edit::background_reply(&state, &pending).expect("it finished") {
        Ok(ToolOutput::Json(value)) => value,
        Ok(ToolOutput::Png { .. }) => panic!("expected JSON, got an image"),
        Err(e) => panic!("expected success, got refusal: {e}"),
    };
    assert_eq!(version_count(&state), 2);
    assert_eq!(
        reply["label"],
        json!("Converted run_a to embedded patches"),
        "{reply}"
    );
    let report = reply["report"].as_str().expect("a report");
    assert_eq!(
        report.split(" (").next().expect("a sentence"),
        "Converted run_a to embedded patches: 24 points framed, 8 images read",
        "{report}"
    );

    // The same operation, read back through the tool an agent polls, under the
    // same name and id the handle carried.
    let over = call(&mut state, &mut viewer, "get_background_tasks", json!({}))["slow"]
        ["last_finished"]
        .clone();
    assert_eq!(over["running"], json!(false), "{over}");
    assert_eq!(over["finished"], json!(true), "{over}");
    assert_eq!(
        over["operation"],
        json!("Convert to embedded patches"),
        "{over}"
    );
    assert_eq!(over["reconstruction_label"], json!("run_a"), "{over}");
    assert_eq!(over["operation_id"], json!(pending.operation_id), "{over}");

    let after = call(&mut state, &mut viewer, "get_scene", json!({}));
    let node = &after["scene"][0];
    assert_eq!(node["feature_source"], json!("embedded_patches"), "{after}");
    // This fixture has no photographs to render from, so the narrower field beside
    // the feature source does not move.
    assert_eq!(node["has_patch_data"], json!(false), "{after}");
}

/// A node that already carries embedded patches is refused inline, in the
/// sentence the greyed menu entry carries, and nothing is pushed.
#[test]
fn convert_to_embedded_patches_is_refused_on_an_embedded_node() {
    let (mut state, mut viewer) = editable();
    let error = refused_call(
        &mut state,
        &mut viewer,
        "convert_to_embedded_patches",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert!(error.0.contains("already an embedded_patches"), "{error}");
    assert_eq!(version_count(&state), 1);
    assert!(state.running_tasks().next().is_none());
}

/// Run a deferring tool on `run_a` and answer it the way the frame does once
/// its task has landed, returning the reply and the operation it named.
fn deferred_call(state: &mut AppState, viewer: &mut Viewer3D, name: &str) -> (Value, String) {
    deferred_call_on(state, viewer, name, "run_a")
}

/// [`deferred_call`] on the node `label`.
fn deferred_call_on(
    state: &mut AppState,
    viewer: &mut Viewer3D,
    name: &str,
    label: &str,
) -> (Value, String) {
    let map = json!({ "reconstruction_label": label })
        .as_object()
        .cloned()
        .expect("an object");
    let command = tools::parse(name, Some(&map)).expect("a well-formed call");
    let pending = match agent(state, viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        Outcome::Done(Err(e)) => panic!("expected a deferral, got refusal: {e}"),
        _ => panic!("{name} must defer"),
    };
    state.finish_background_tasks();
    let reply = match super::super::edit::background_reply(state, &pending).expect("it finished") {
        Ok(ToolOutput::Json(value)) => value,
        Ok(ToolOutput::Png { .. }) => panic!("expected JSON, got an image"),
        Err(e) => panic!("expected success, got refusal: {e}"),
    };
    (reply, pending.operation_name.to_string())
}

/// `convert_to_patch_surfaces` runs on a worker and answers with the version
/// it pushed, and `get_scene`'s `patch_surfaces` flips; converting again is
/// refused in the greyed entry's sentence; `drop_patch_surfaces` flips it
/// back and is then refused in turn. A node with no patch frames is refused
/// too.
#[test]
fn the_patch_surface_tools_convert_and_drop() {
    let (mut state, mut viewer) = editable();
    let label = json!({ "reconstruction_label": "run_a" });
    let error = refused_call(
        &mut state,
        &mut viewer,
        "convert_to_patch_surfaces",
        label.clone(),
    );
    assert!(error.0.contains("has no patch frames"), "{error}");
    assert_eq!(version_count(&state), 1);

    let mut state = AppState::new();
    state.append_node(crate::scene_graph::tests::prunable_node("/runs/run_a.sfmr"));
    state.select_recon(state.scene[0].id);
    state.window = Some(FakeWindow::default().info());
    let scene = call(&mut state, &mut viewer, "get_scene", json!({}));
    assert_eq!(scene["scene"][0]["patch_surfaces"], json!(false), "{scene}");

    let (reply, operation) = deferred_call(&mut state, &mut viewer, "convert_to_patch_surfaces");
    assert_eq!(operation, "Convert to patch surfaces");
    assert_eq!(version_count(&state), 2);
    let report = reply["report"].as_str().expect("a report");
    assert!(
        report.starts_with("Converted run_a to patch surfaces: 120 points unmeasured"),
        "{report}"
    );
    assert_eq!(reply["changed"], json!(true), "{reply}");
    let values = json!({ "points": 120, "resolution": 24 });
    assert_eq!(reply["values"], values, "{reply}");
    let scene = call(&mut state, &mut viewer, "get_scene", json!({}));
    assert_eq!(scene["scene"][0]["patch_surfaces"], json!(true), "{scene}");
    let error = refused_call(
        &mut state,
        &mut viewer,
        "convert_to_patch_surfaces",
        label.clone(),
    );
    assert!(error.0.contains("already holds patch surfaces"), "{error}");

    let (reply, operation) = deferred_call(&mut state, &mut viewer, "drop_patch_surfaces");
    assert_eq!(operation, "Drop patch surfaces");
    assert_eq!(version_count(&state), 3);
    let report = reply["report"].as_str().expect("a report");
    assert!(
        report.starts_with(
            "Dropped the patch surfaces of 120 points of run_a, discarding 0 measured surfaces"
        ),
        "{report}"
    );
    let values = json!({
        "points": 120,
        "measured": 0,
        "bitmaps_and_readings": "nothing_else",
    });
    assert_eq!(reply["values"], values, "{reply}");
    let scene = call(&mut state, &mut viewer, "get_scene", json!({}));
    assert_eq!(scene["scene"][0]["patch_surfaces"], json!(false), "{scene}");
    let error = refused_call(&mut state, &mut viewer, "drop_patch_surfaces", label);
    assert!(error.0.contains("holds no patch surfaces"), "{error}");
    assert_eq!(version_count(&state), 3);
}

/// `get_colour_model` and `get_colour_records` report what the Colour Model
/// panel shows: the counts and the calibration's figures, each camera's
/// curves, one connected set's histograms with every calibrated image in a
/// bin, and each image's record, with nothing but `null` for the image that is
/// not calibrated. The records are paged, and an offset past the end is an
/// empty page.
#[test]
fn the_colour_model_reads_report_the_panels_figures() {
    use crate::state::edits::colour_model_tests::{
        calibrated_demo, colour_state_of, with_images_not_calibrated,
    };
    let recon = with_images_not_calibrated(calibrated_demo(), &[2]);
    let stored = recon.colour_model().clone();
    let (mut state, _) = colour_state_of(recon);
    let mut viewer = Viewer3D::new();

    let model = call(&mut state, &mut viewer, "get_colour_model", json!({}));
    assert_eq!(model["reconstruction_label"], "demo");
    assert_eq!(model["camera_images"], 5);
    assert_eq!(model["calibrated_images"], 4);
    let record = stored.calibration().expect("calibrated");
    assert_eq!(
        model["calibration"]["held_out_leftover_stops_rgb"],
        json!(record.held_out_leftover_stops_rgb)
    );
    assert_eq!(model["calibration"]["point_count"], record.point_count);
    assert_eq!(model["view_direction_term"], Value::Null);
    let cameras = model["camera_intrinsics"].as_array().expect("cameras");
    assert_eq!(cameras.len(), stored.model().vignetting().len());
    let (vignetting, response) = (stored.model().vignetting()[0], stored.model().response()[0]);
    assert_eq!(
        cameras[0],
        json!({
            "camera_intrinsics_index": 0,
            "vignetting": {
                "kept": !vignetting.is_zero(),
                "coefficients_rgb": vignetting.coefficients_rgb,
                "covered_radius": vignetting.covered_radius,
            },
            "response": {
                "calibrated": response.calibrated,
                "coefficient": response.coefficient,
                "covered_level": response.covered_level,
            },
        })
    );
    let sets = model["connected_sets"].as_array().expect("sets");
    assert_eq!(sets.len(), 1);
    assert_eq!(sets[0]["camera_images"], 4);
    let histograms = sets[0]["histograms"].as_object().expect("histograms");
    assert_eq!(histograms.len(), 4);
    for (key, histogram) in histograms {
        let counts = histogram["counts"].as_array().expect("counts");
        let binned: u64 = counts.iter().filter_map(Value::as_u64).sum();
        assert_eq!(binned, 4, "{key}");
        let edges = histogram["edges"].as_array().expect("edges");
        assert_eq!(edges.len(), counts.len() + 1, "{key}");
    }

    let records = call(
        &mut state,
        &mut viewer,
        "get_colour_records",
        json!({ "offset": 1, "limit": 2 }),
    );
    assert_eq!(
        (&records["total"], &records["offset"]),
        (&json!(5), &json!(1))
    );
    let rows = records["colour_records"].as_array().expect("rows");
    assert_eq!(rows.len(), 2);
    let image = stored.model().images()[1];
    let errors = stored.image_record_standard_errors()[1];
    assert_eq!(
        rows[0],
        json!({
            "index": 1,
            "name": state.scene[0].recon().image_set.images[1].name,
            "calibrated": true,
            "exposure_offset_stops": image.exposure_offset,
            "exposure_offset_standard_error_stops": errors.exposure_offset_stops,
            "channel_offsets_stops_rgb": image.channel_offsets,
            "channel_offset_standard_error_stops": errors.channel_offset_stops,
            "connected_set": record.image_connected_sets[1],
        })
    );
    assert_eq!(
        rows[1],
        json!({
            "index": 2,
            "name": state.scene[0].recon().image_set.images[2].name,
            "calibrated": false,
            "exposure_offset_stops": null,
            "exposure_offset_standard_error_stops": null,
            "channel_offsets_stops_rgb": null,
            "channel_offset_standard_error_stops": null,
            "connected_set": null,
        })
    );
    let past = json!({ "offset": 9 });
    let past = call(&mut state, &mut viewer, "get_colour_records", past);
    assert_eq!(past["colour_records"], json!([]));
}

/// On the identity model the figures of a calibration are `null` and there is
/// no connected set, while each camera's curves read as not kept.
#[test]
fn the_identity_colour_model_reads_as_not_calibrated() {
    let (mut state, _) = crate::state::edits::colour_model_tests::colour_state();
    let mut viewer = Viewer3D::new();
    let model = call(&mut state, &mut viewer, "get_colour_model", json!({}));
    assert_eq!(model["calibrated_images"], 0);
    assert_eq!(model["calibration"], Value::Null);
    assert_eq!(model["connected_sets"], json!([]));
    let points = state.scene[0].recon().point_count();
    assert_eq!(
        model["points"],
        json!({
            "with_view_direction_term": 0,
            "without_view_direction_term": points,
            "with_too_few_calibrated_views": null,
            "histograms": { "view_direction_term_size_stops": null },
        })
    );
    assert_eq!(model["camera_intrinsics"][0]["vignetting"]["kept"], false);
    assert_eq!(
        model["camera_intrinsics"][0]["response"]["calibrated"],
        false
    );
}

/// `calibrate_uncalibrated_images`, `drop_colour_model` and
/// `calibrate_colour_model` each run on a worker and answer with the version
/// they pushed and the Action Log's sentence as `report`; `get_scene`'s
/// `colour_model`, with the cameras whose response is calibrated, and
/// `get_camera_image`'s `colour_calibrated` follow each one; and each is
/// refused at once, in the greyed entry's sentence, where the model does not
/// allow it.
#[test]
fn the_colour_model_tools_calibrate_and_drop() {
    use crate::state::edits::colour_model_tests::{
        calibrated_demo, colour_state_of, with_images_not_calibrated, with_response, SHOULDER,
    };
    let cameras = calibrated_demo().camera_count();
    let shoulder = with_response(calibrated_demo(), SHOULDER);
    let (mut state, id) = colour_state_of(with_images_not_calibrated(&shoulder, &[0]));
    state.select_recon(id);
    state.window = Some(FakeWindow::default().info());
    let mut viewer = Viewer3D::new();
    let label = json!({ "reconstruction_label": "demo" });
    let image_0 = json!({ "reconstruction_label": "demo", "camera_image": 0 });
    let colour_model = |state: &mut AppState, viewer: &mut Viewer3D| {
        call(state, viewer, "get_scene", json!({}))["scene"][0]["colour_model"].clone()
    };
    let calibrated_0 = |state: &mut AppState, viewer: &mut Viewer3D| {
        call(state, viewer, "get_camera_image", image_0.clone())["colour_calibrated"].clone()
    };
    let scene = colour_model(&mut state, &mut viewer);
    assert_eq!(scene["calibrated_images"], json!(4), "{scene}");
    assert_eq!(scene["cameras_with_response"], json!(cameras), "{scene}");
    assert_eq!(
        scene["held_out_leftover_stops_rgb"]
            .as_array()
            .map(Vec::len),
        Some(3),
        "{scene}"
    );
    assert_eq!(calibrated_0(&mut state, &mut viewer), json!(false));

    let (reply, operation) = deferred_call_on(
        &mut state,
        &mut viewer,
        "calibrate_uncalibrated_images",
        "demo",
    );
    assert_eq!(operation, "Calibrate images not calibrated");
    assert_eq!(version_count(&state), 2);
    assert_eq!(reply["changed"], json!(true), "{reply}");
    assert_eq!(
        reply["label"],
        json!("Calibrated 1 image of demo that was not calibrated")
    );
    let report = reply["report"].as_str().expect("a report");
    assert!(report.contains("4 images calibrated already"), "{report}");
    // The whole run's values, and of a value per image the count.
    let values = &reply["values"];
    for name in ["image_outcomes", "image_record_standard_errors"] {
        assert_eq!(values[name], json!({ "count": 5 }), "{reply}");
    }
    assert_eq!(values["options"]["min_observations"], json!(3), "{reply}");
    assert_eq!(calibrated_0(&mut state, &mut viewer), json!(true));
    let error = refused_call(
        &mut state,
        &mut viewer,
        "calibrate_uncalibrated_images",
        label.clone(),
    );
    assert!(error.0.contains("is calibrated already"), "{error}");

    let (reply, operation) = deferred_call_on(&mut state, &mut viewer, "drop_colour_model", "demo");
    assert_eq!(operation, "Drop colour model");
    assert_eq!(version_count(&state), 3);
    let report = reply["report"].as_str().expect("a report");
    assert!(
        report.starts_with("Dropped the colour model of demo: 5 of 5 images were calibrated"),
        "{report}"
    );
    assert!(
        report.contains(&format!(" and {cameras} had a calibrated response (")),
        "{report}"
    );
    assert_eq!(reply["values"]["calibrated_images"], json!(5), "{reply}");
    assert_eq!(
        reply["values"]["cameras_with_response"],
        json!(cameras),
        "{reply}"
    );
    let scene = colour_model(&mut state, &mut viewer);
    assert_eq!(
        scene,
        json!({
            "calibrated_images": 0,
            "cameras_with_response": 0,
            "held_out_leftover_stops_rgb": null,
            "points_with_view_direction_term": 0,
        })
    );
    assert_eq!(calibrated_0(&mut state, &mut viewer), json!(false));
    let error = refused_call(&mut state, &mut viewer, "drop_colour_model", label.clone());
    assert!(error.0.contains("identity colour model"), "{error}");
    let error = refused_call(
        &mut state,
        &mut viewer,
        "calibrate_uncalibrated_images",
        label,
    );
    assert!(error.0.contains("no calibrated image"), "{error}");

    let (reply, operation) =
        deferred_call_on(&mut state, &mut viewer, "calibrate_colour_model", "demo");
    assert_eq!(operation, "Calibrate colour model");
    assert_eq!(version_count(&state), 4);
    let version = reply["label"].as_str().expect("a label");
    assert!(
        version.starts_with("Calibrated the colour model of demo: 5 of 5 images, held-out"),
        "{version}"
    );
    let report = reply["report"].as_str().expect("a report");
    assert!(report.starts_with(version), "{report}");
    assert!(report.contains("; vignetting kept: "), "{report}");
    assert!(report.contains("; response calibrated: "), "{report}");
    let scene = colour_model(&mut state, &mut viewer);
    assert_eq!(scene["calibrated_images"], json!(5));
    let with_response = (state.scene[0]
        .recon()
        .colour_model()
        .model()
        .response()
        .iter())
    .filter(|response| response.calibrated)
    .count();
    assert_eq!(
        scene["cameras_with_response"],
        json!(with_response),
        "{scene}"
    );
    assert_eq!(calibrated_0(&mut state, &mut viewer), json!(true));
    assert_eq!(reply["changed"], json!(true), "{reply}");
    // The values of the whole run, and of a value per image or per camera the count.
    let values = &reply["values"];
    assert_eq!(values["state"], json!("calibrated"), "{reply}");
    assert_eq!(values["image_observation_counts"], json!({ "count": 5 }));
    assert_eq!(
        values["camera_response_reasons"],
        json!({ "count": cameras })
    );

    // A second run finds the same model: a version that holds it, and a reply that
    // says so.
    let (reply, _) = deferred_call_on(&mut state, &mut viewer, "calibrate_colour_model", "demo");
    assert_eq!(version_count(&state), 5);
    assert_eq!(reply["changed"], json!(false), "{reply}");
    let report = reply["report"].as_str().expect("a report");
    assert!(
        report.contains("; the colour model is unchanged"),
        "{report}"
    );
}

/// `clear_inconsistent_colour` runs on a worker and answers with the version
/// it pushed, its label counting the views retired and the Action Log's
/// sentence as `report`; it is refused at once, in the greyed entry's
/// sentence, on a colour model that calibrates no image.
#[test]
fn the_clear_inconsistent_colour_tool_retires_views_and_is_refused_without_a_calibration() {
    use crate::state::edits::colour_model_tests::{calibrated_demo, colour_state, colour_state_of};
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    state.select_recon(id);
    state.window = Some(FakeWindow::default().info());
    let mut viewer = Viewer3D::new();
    let views = state.scene[0].recon().point_set.tracks.len();

    let (reply, operation) =
        deferred_call_on(&mut state, &mut viewer, "clear_inconsistent_colour", "demo");
    assert_eq!(operation, "Clear inconsistent colour");
    assert_eq!(version_count(&state), 2);
    assert_eq!(reply["changed"], json!(true), "{reply}");
    let label = reply["label"].as_str().expect("a label");
    assert!(
        label.starts_with("Cleared inconsistent colour in demo: ")
            && label.ends_with(&format!(" of {views} judged views retired")),
        "{label}"
    );
    let report = reply["report"].as_str().expect("a report");
    assert!(
        report.starts_with(&format!("{label}; bar ")) && report.contains("; judged "),
        "{report}"
    );

    let (mut state, _) = colour_state();
    state.window = Some(FakeWindow::default().info());
    let error = refused_call(
        &mut state,
        &mut viewer,
        "clear_inconsistent_colour",
        json!({ "reconstruction_label": "demo" }),
    );
    assert!(
        error.0.starts_with(
            "Clear inconsistent colour of demo refused: The colour model of demo calibrates no \
             image"
        ),
        "{error}"
    );
    assert_eq!(version_count(&state), 1);
}

/// The id in a handle goes on naming its operation after that operation has
/// finished, which is what an agent comes back with.
#[test]
fn a_handle_s_id_still_names_the_operation_once_it_has_finished() {
    let (mut state, mut viewer) = editable();
    perturb(&mut state, 0.02);
    let map = json!({ "reconstruction_label": "run_a" })
        .as_object()
        .cloned()
        .expect("an object");
    let command = tools::parse("bundle_adjust", Some(&map)).expect("a well-formed call");
    let pending = match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        _ => panic!("bundle_adjust must defer"),
    };
    state.finish_background_tasks();
    assert!(state.running_tasks().next().is_none());

    let reply = match super::super::edit::background_reply(&state, &pending).expect("it finished") {
        Ok(ToolOutput::Json(value)) => value,
        other => panic!("expected the version, got {}", other.is_err()),
    };
    let cursor = state.scene[0].history.current_version().serial.to_string();
    assert_eq!(reply["cursor"], json!(cursor), "{reply}");
    assert!(reply["report"]
        .as_str()
        .expect("a report")
        .contains("Bundle adjusted run_a"));

    // An id that names no operation this session is never answered with
    // somebody else's run: it is told the outcome is gone and where to look.
    let stranger = super::super::BackgroundReply {
        operation_id: pending.operation_id + 1,
        ..pending
    };
    match super::super::edit::background_reply(&state, &stranger).expect("an answer, not a wait") {
        Err(error) => assert!(error.0.contains("get_action_log"), "{error}"),
        Ok(_) => panic!("a stale handle was answered with another operation's version"),
    }
}

/// A deferred reply finds its own task by id when another task, from the other
/// queue, landed after it and before the reply was resolved: the case one slot
/// of "the last finished task" answered with the other task's outcome.
#[test]
fn a_deferred_reply_finds_its_task_after_another_has_landed() {
    let (mut state, _viewer) = editable();
    let first = state.scene[0].id;
    state.append_node(crate::scene::SceneNode::demo(
        sfmtool_core::SfmrReconstruction::demo(8),
    ));
    let second = state.scene[1].id;
    let slow = state
        .start_background_task(
            crate::background::Operation::BUNDLE_ADJUST,
            first,
            Box::new(|_progress| crate::background::Finished::Failed("the solve's own".into())),
        )
        .expect("the slow queue is idle");
    let task = state.running_task(slow).expect("running");
    let pending = super::super::BackgroundReply {
        operation_id: slow,
        operation_name: task.operation.name,
        queue: task.queue,
        answer: super::super::Answer::Version(first),
        label: task.label.clone(),
        queued: task.started,
    };
    let fast = state
        .start_background_task(
            crate::background::Operation::BENCH_FIT,
            second,
            Box::new(|_progress| crate::background::Finished::Failed("the fit's own".into())),
        )
        .expect("the fast queue is idle");
    state.finish_background_task(slow);
    state.finish_background_task(fast);
    assert_eq!(state.last_finished_task().map(|task| task.id), Some(fast));

    match super::super::edit::background_reply(&state, &pending).expect("it finished") {
        Err(error) => assert_eq!(error.0, "the solve's own", "{error}"),
        Ok(_) => panic!("a failed solve was answered with a version"),
    }
}

/// Cancelling is refused when there is nothing to cancel, and stops the
/// operation when there is.
#[test]
fn cancel_background_tasks_stops_what_is_running_and_refuses_when_nothing_is() {
    let (mut state, mut viewer) = editable();
    let error = refused_call(
        &mut state,
        &mut viewer,
        "cancel_background_tasks",
        json!({}),
    );
    assert!(error.0.contains("Nothing is running"), "{error}");

    perturb(&mut state, 0.02);
    let map = json!({ "reconstruction_label": "run_a" })
        .as_object()
        .cloned()
        .expect("an object");
    let command = tools::parse("bundle_adjust", Some(&map)).expect("a well-formed call");
    match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(_)) => {}
        _ => panic!("bundle_adjust must defer"),
    }
    let task = state.running_tasks().next().expect("running").id;
    let reply = call(
        &mut state,
        &mut viewer,
        "cancel_background_tasks",
        json!({}),
    );
    assert_eq!(
        reply,
        json!({
            "cancelling": [{
                "operation": "Bundle adjust",
                "reconstruction_label": "run_a",
                "operation_id": task,
            }],
            "removed": [],
            "refused": [],
        }),
        "{reply}"
    );

    state.finish_background_tasks();
    // Whether the solve reached a poll before finishing is a race, so what is
    // asserted is the flag's effect on the state machine rather than which of
    // the two rows landed: either way the operation is over and the node free.
    assert!(state.running_tasks().next().is_none());
    assert_eq!(state.busy_refusal(state.scene[0].id), None);

    // A task named after it has finished is refused by name, with the
    // sentence the panel's tooltip would carry, and so is one never started.
    let reply = call(
        &mut state,
        &mut viewer,
        "cancel_background_tasks",
        json!({ "operation_ids": [task, task + 1] }),
    );
    assert_eq!(reply["cancelling"], json!([]), "{reply}");
    assert_eq!(
        reply["refused"],
        json!([
            {
                "operation": "Bundle adjust",
                "reconstruction_label": "run_a",
                "operation_id": task,
                "reason": "Bundle adjust of run_a has already finished.",
            },
            {
                "operation_id": task + 1,
                "reason": format!("No background task with operation_id {} is running.", task + 1),
            },
        ]),
        "{reply}"
    );
}

/// With a task in each queue, cancelling with no argument asks both to stop,
/// and naming one asks that one alone.
#[test]
fn cancel_background_tasks_names_one_or_stops_every_running_task() {
    let (mut state, mut viewer) = editable();
    let first = state.scene[0].id;
    state.append_node(crate::scene::SceneNode::demo(
        sfmtool_core::SfmrReconstruction::demo(8),
    ));
    let second = state.scene[1].id;
    let held = |state: &mut AppState, operation, node| {
        let (open, wait) = std::sync::mpsc::channel::<()>();
        let task = state
            .start_background_task(
                operation,
                node,
                Box::new(move |progress| {
                    let _ = wait.recv();
                    if progress.is_cancelled() {
                        crate::background::Finished::Cancelled
                    } else {
                        crate::background::Finished::Failed("not cancelled".to_string())
                    }
                }),
            )
            .expect("its queue is idle");
        (task, open)
    };
    let (slow, open_slow) = held(
        &mut state,
        crate::background::Operation::BUNDLE_ADJUST,
        first,
    );
    let (fast, open_fast) = held(&mut state, crate::background::Operation::BENCH_FIT, second);

    let reply = call(
        &mut state,
        &mut viewer,
        "cancel_background_tasks",
        json!({ "operation_ids": [fast] }),
    );
    let named: Vec<&Value> = reply["cancelling"]
        .as_array()
        .expect("a list")
        .iter()
        .map(|task| &task["operation_id"])
        .collect();
    assert_eq!(named, [&json!(fast)], "{reply}");
    open_fast.send(()).expect("the fit is waiting");
    state.finish_background_task(fast);
    assert_eq!(
        state.finished_task(fast).map(|task| task.outcome.is_err()),
        Some(true)
    );
    assert!(
        state.running_task(slow).is_some(),
        "the solve was cancelled too"
    );

    let reply = call(
        &mut state,
        &mut viewer,
        "cancel_background_tasks",
        json!({}),
    );
    let named: Vec<&Value> = reply["cancelling"]
        .as_array()
        .expect("a list")
        .iter()
        .map(|task| &task["operation_id"])
        .collect();
    assert_eq!(named, [&json!(slow)], "{reply}");
    open_slow.send(()).expect("the solve is waiting");
    state.finish_background_task(slow);
    let ended = state.finished_task(slow).expect("it finished");
    assert_eq!(
        ended.outcome,
        Err("Bundle adjust of run_a cancelled".to_string())
    );
}

// ── What an agent reads about a background operation ────────────────────
//
// The seam under these is `background::tests`, which drives a real worker over
// the real channel. What is asserted here is only what reaches the wire: one
// shape for a running operation and a finished one, a `get_scene` block that
// does not grow with the solve, and a breakdown that is the entry's.

/// Start a fake operation on `run_a` that reports through `work` and then waits,
/// so a test can read a running operation at an instant it chose rather than
/// one the scheduler did.
///
/// Returns the sender that lets the job finish. A fake rather than a real
/// adjustment because what is under test is the reply: a solve fast enough to
/// be deterministic reports nothing worth reading, and one slow enough to read
/// is a test that takes a minute.
pub(super) fn running_operation(
    state: &mut AppState,
    work: impl FnOnce(&sfmtool_core::progress::Progress<'_>) + Send + 'static,
) -> std::sync::mpsc::Sender<()> {
    let id = state.scene[0].id;
    let (open, held) = std::sync::mpsc::channel::<()>();
    let (said, heard) = std::sync::mpsc::channel::<()>();
    state
        .start_background_task(
            crate::background::Operation::BUNDLE_ADJUST,
            id,
            Box::new(move |progress| {
                work(progress);
                said.send(()).expect("the test is listening");
                let _ = held.recv();
                crate::background::Finished::Failed("the fake worker produced nothing".to_string())
            }),
        )
        .expect("nothing else is running");
    heard.recv().expect("the worker reported");
    state.poll_background_tasks();
    open
}

/// A job that reports the shape a solve reports: a stage that closed, a stage
/// with a folded child and a count, and a stage still open when it is read.
fn reporting_job(progress: &sfmtool_core::progress::Progress<'_>) {
    drop(progress.phase("gather arrays"));
    {
        let solve = progress.phase("solve");
        for round in 1..=2u64 {
            drop(solve.phase("round"));
            solve.count(round, Some(3), "round");
        }
    }
    // Left open on purpose: the open stage is what `phase` names, and a reply
    // that only ever saw closed ones would not exercise it.
    std::mem::forget(progress.phase("damping ladder"));
}

/// The keys of a JSON object, sorted, for asserting a block's whole shape
/// rather than the fields a test happened to think of.
#[track_caller]
pub(super) fn keys(value: &Value) -> Vec<String> {
    let mut keys: Vec<String> = value
        .as_object()
        .unwrap_or_else(|| panic!("expected an object, got {value}"))
        .keys()
        .cloned()
        .collect();
    keys.sort();
    keys
}

/// One call answers both "is it still going" and "what did it cost", and the
/// two answers are the same shape with `running` telling them apart.
#[test]
fn get_background_tasks_reads_one_shape_running_and_finished() {
    let (mut state, mut viewer) = editable();

    // Nothing has run: each queue is there, running nothing and having
    // finished nothing.
    let idle = call(&mut state, &mut viewer, "get_background_tasks", json!({}));
    assert_eq!(
        idle,
        json!({
            "slow": { "running": null, "waiting": [], "last_finished": null },
            "fast": { "running": null, "waiting": [], "last_finished": null },
        }),
        "{idle}"
    );

    let open = running_operation(&mut state, reporting_job);
    let operation_id = state.running_tasks().next().expect("running").id;
    let by_id = json!({ "operation_id": operation_id });
    let live = call(
        &mut state,
        &mut viewer,
        "get_background_tasks",
        by_id.clone(),
    );
    // The queue's view and the task's own are one answer.
    let queues = call(&mut state, &mut viewer, "get_background_tasks", json!({}));
    assert_eq!(
        queues["slow"]["running"]["operation_id"],
        live["operation_id"]
    );
    assert_eq!(queues["fast"]["running"], Value::Null, "{queues}");
    assert_eq!(live["running"], json!(true), "{live}");
    assert_eq!(live["queue"], json!("slow"), "{live}");
    assert_eq!(live.get("finished"), None, "{live}");
    assert_eq!(live["operation"], json!("Bundle adjust"), "{live}");
    assert_eq!(live["reconstruction_label"], json!("run_a"), "{live}");
    assert_eq!(live["operation_id"], json!(operation_id), "{live}");
    assert_eq!(live["cancellable"], json!(true), "{live}");
    assert!(
        live["elapsed_s"].as_f64().expect("a duration") >= 0.0,
        "{live}"
    );
    // The kernel's own count, unit and all, and the stage it is inside.
    assert_eq!(
        live["progress"],
        json!({ "done": 2, "total": 3, "unit": "round" }),
        "{live}"
    );
    assert_eq!(live["phase"], json!("damping ladder"), "{live}");
    // The stages it has reported so far, in the Background panel's own order
    // and spelling, which is unfolded: the two rounds are two rows, because
    // this tool answers about an operation being watched rather than one read
    // about afterwards.
    assert_eq!(
        wire_detail_lines(&json!({ "detail": live["phases"] })),
        [
            "gather arrays",
            "solve",
            "  round",
            "  round",
            "damping ladder"
        ],
        "{live}"
    );

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();

    let over = call(&mut state, &mut viewer, "get_background_tasks", by_id);
    let queues = call(&mut state, &mut viewer, "get_background_tasks", json!({}));
    assert_eq!(queues["slow"]["running"], Value::Null, "{queues}");
    assert_eq!(queues["slow"]["last_finished"], over, "{queues}");
    assert_eq!(over["running"], json!(false), "{over}");
    assert_eq!(over["finished"], json!(true), "{over}");
    // The same operation, under the same names: an agent parses one shape.
    for field in ["operation", "queue", "reconstruction_label", "operation_id"] {
        assert_eq!(over[field], live[field], "{field} moved: {over}");
    }
    assert!(
        over["elapsed_s"].as_f64().expect("a cost") >= live["elapsed_s"].as_f64().expect("so far"),
        "the finished cost is shorter than the elapsed it was read at: {over}"
    );
    // How it ended, in the Action Log's own two fields and its own words.
    assert_eq!(over["failed"], json!(true), "{over}");
    assert_eq!(
        over["text"],
        json!("the fake worker produced nothing"),
        "{over}"
    );

    // An id no task has had is refused rather than answered with another's.
    let error = refused_call(
        &mut state,
        &mut viewer,
        "get_background_tasks",
        json!({ "operation_id": operation_id + 1 }),
    );
    assert!(
        error.0.contains(&format!(
            "No background task has operation_id {}",
            operation_id + 1
        )),
        "{error}"
    );
}

/// The breakdown this tool reports is the transcript, and the Action Log entry
/// is the summary of that transcript: every run the wire reported is counted in
/// the row the entry folds it into.
///
/// The two present one operation differently on purpose, for the reason the
/// Background panel and the Action Log panel differ
/// (`specs/gui/operation-progress.md`). What they must never do is disagree
/// about what happened.
#[test]
fn the_entry_is_the_summary_of_the_breakdown_the_wire_reported() {
    let (mut state, mut viewer) = editable();
    let open = running_operation(&mut state, reporting_job);
    let since = state.action_log.revision();
    let task = state.running_tasks().next().expect("running").id;
    open.send(()).expect("the worker is waiting");
    state.finish_background_task(task);

    let reply = call(
        &mut state,
        &mut viewer,
        "get_background_tasks",
        json!({ "operation_id": task }),
    );
    let log = ok(&mut state, &mut viewer, action_log_detail(since));
    let row = row_starting(&log, "the fake worker produced nothing");
    let wire = reply["phases"].as_array().expect("an array");
    for folded in row["detail"].as_array().expect("an array") {
        if folded["kind"] != json!("phase") {
            continue;
        }
        // Absent means one, which is how this surface spells a stage that ran
        // once.
        let runs = folded["runs"].as_u64().unwrap_or(1);
        let reported = wire
            .iter()
            .filter(|run| {
                run["kind"] == folded["kind"]
                    && run["name"] == folded["name"]
                    && run["depth"] == folded["depth"]
            })
            .count();
        assert_eq!(
            reported as u64, runs,
            "the entry folded {runs} runs of {} and the wire reported {reported}",
            folded["name"],
        );
    }
    assert_the_panel_agrees(&state, &row);
}

/// A breakdown on the wire is capped at the same size an entry's is, and says
/// how many it dropped. The **last** rows rather than the first, because this
/// is a transcript and nothing has collapsed the repetition in it: the first
/// hundred and twenty-eight rows of a long solve are its first few seconds and
/// say nothing about where it has got to.
#[test]
fn a_long_breakdown_is_capped_and_says_how_many_it_dropped() {
    let (mut state, mut viewer) = editable();
    let reported = ActionLog::DETAIL_EVENTS + 40;
    let open = running_operation(&mut state, move |progress| {
        for i in 0..reported {
            progress.message(Level::Info, format_args!("event {i}"));
        }
    });

    let task = json!({ "operation_id": state.running_tasks().next().expect("running").id });
    let live = call(
        &mut state,
        &mut viewer,
        "get_background_tasks",
        task.clone(),
    );
    let rows = live["phases"].as_array().expect("an array").clone();
    assert_eq!(rows.len(), ActionLog::DETAIL_EVENTS + 1, "{live}");
    // What it left out is said first, and what it kept is the recent end.
    assert_eq!(
        rows[0]["text"],
        json!("40 earlier events dropped"),
        "{live}"
    );
    assert_eq!(rows[1]["text"], json!("event 40"), "{live}");
    assert_eq!(
        rows[ActionLog::DETAIL_EVENTS]["text"],
        json!(format!("event {}", reported - 1)),
        "{live}"
    );

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
    let over = call(&mut state, &mut viewer, "get_background_tasks", task);
    assert_eq!(over["phases"], live["phases"], "{over}");
}

/// `get_scene` says the viewer is busy and stops there.
///
/// The most-polled tool on the surface carries a list whose entries' size does
/// not depend on the operation: no phase table, no open phase, no status line,
/// and nothing at all once the operation is over.
#[test]
fn get_scene_says_the_viewer_is_busy_without_carrying_the_solve() {
    let (mut state, mut viewer) = editable();
    let idle = ok(&mut state, &mut viewer, Command::GetScene);
    assert_eq!(
        idle["background_tasks"],
        json!([]),
        "{}",
        idle["background_tasks"]
    );

    let open = running_operation(&mut state, |progress| {
        reporting_job(progress);
        progress.set_status_message(format_args!("refining images/IMG_0007.jpg"));
    });
    let scene = ok(&mut state, &mut viewer, Command::GetScene);
    let tasks = scene["background_tasks"].as_array().expect("a list");
    assert_eq!(tasks.len(), 1, "{tasks:?}");
    let block = &tasks[0];
    assert_eq!(
        keys(block),
        [
            "elapsed_s",
            "fraction",
            "operation",
            "operation_id",
            "queue",
            "reconstruction_label",
            "running",
        ],
        "the get_scene entry has grown: {block}"
    );
    assert_eq!(block["queue"], json!("slow"), "{block}");
    assert_eq!(block["running"], json!(true), "{block}");
    assert_eq!(block["operation"], json!("Bundle adjust"), "{block}");
    assert_eq!(block["reconstruction_label"], json!("run_a"), "{block}");
    // The one field a caller polls for movement, and the whole of what
    // `get_background_tasks` would add is absent here.
    assert!(block["fraction"].is_number(), "{block}");

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
    // Empty again, rather than the operation that just ended: the list is
    // read as "is the viewer busy", and an entry that outlived the operation
    // would be carried by every poll for the rest of the session.
    let after = ok(&mut state, &mut viewer, Command::GetScene);
    assert_eq!(after["background_tasks"], json!([]), "{after}");
}

/// A running task that has been asked to stop says `cancelling: true` in
/// `get_scene`'s entry and in `get_background_tasks`, from the request until it
/// lands, and carries no such field before it.
#[test]
fn a_task_asked_to_stop_says_cancelling_until_it_lands() {
    let (mut state, mut viewer) = editable();
    let open = running_operation(&mut state, reporting_job);
    let id = state.running_tasks().next().expect("running").id;
    let task = json!({ "operation_id": id });

    let before = call(
        &mut state,
        &mut viewer,
        "get_background_tasks",
        task.clone(),
    );
    assert!(before.get("cancelling").is_none(), "{before}");

    call(
        &mut state,
        &mut viewer,
        "cancel_background_tasks",
        json!({ "operation_ids": [id] }),
    );
    let asked = call(
        &mut state,
        &mut viewer,
        "get_background_tasks",
        task.clone(),
    );
    assert_eq!(asked["cancelling"], json!(true), "{asked}");
    let scene = ok(&mut state, &mut viewer, Command::GetScene);
    assert_eq!(
        scene["background_tasks"][0]["cancelling"],
        json!(true),
        "{scene}"
    );

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
    let over = call(&mut state, &mut viewer, "get_background_tasks", task);
    assert!(over.get("cancelling").is_none(), "{over}");
}

/// A task that waits reaches the wire as one that has not started: its handle
/// carries `waiting: true`, with the window for a direct answer measured from
/// when it was queued; `get_background_tasks` lists it under its queue's
/// `waiting` and answers about it by id without phases; `get_scene` lists it
/// with `waiting`; and `cancel_background_tasks` with no argument removes it,
/// after which the deferred reply answers with its cancelled row.
#[test]
fn a_waiting_task_is_reported_waiting_and_removed_by_a_cancel() {
    let (mut state, mut viewer) = editable();
    state.append_node(crate::scene_graph::tests::resectable_node(
        "/runs/run_b.sfmr",
    ));
    let open = running_operation(&mut state, reporting_job);
    let ahead = state.running_tasks().next().expect("running").id;
    let map = json!({ "reconstruction_label": "run_b" })
        .as_object()
        .cloned()
        .expect("an object");
    let command = tools::parse("bundle_adjust", Some(&map)).expect("a well-formed call");
    let pending = match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        Outcome::Done(Err(e)) => panic!("a busy queue refused the call: {e}"),
        _ => panic!("bundle_adjust must defer"),
    };
    let queued = pending.operation_id;
    assert!(state.waiting_task(queued).is_some(), "it did not wait");

    // Inside the window from when it was queued there is no answer yet; past
    // it, the handle says the task has not started.
    assert!(super::super::edit::background_reply(&state, &pending).is_none());
    let past = super::super::BackgroundReply {
        queued: std::time::Instant::now() - super::super::REPLY_DIRECTLY_WITHIN,
        ..pending
    };
    let handle = match super::super::edit::background_reply(&state, &past).expect("past the window")
    {
        Ok(ToolOutput::Json(value)) => value,
        _ => panic!("a handle is JSON"),
    };
    assert_eq!(
        handle,
        json!({
            "running": true,
            "waiting": true,
            "operation": "Bundle adjust",
            "queue": "slow",
            "reconstruction_label": "run_b",
            "operation_id": queued,
        }),
        "{handle}"
    );

    let waiting = json!({
        "running": true,
        "waiting": true,
        "operation": "Bundle adjust",
        "queue": "slow",
        "reconstruction_label": "run_b",
        "operation_id": queued,
    });
    let queues = call(&mut state, &mut viewer, "get_background_tasks", json!({}));
    assert_eq!(queues["slow"]["waiting"], json!([waiting]), "{queues}");
    assert_eq!(
        queues["slow"]["running"]["operation_id"],
        json!(ahead),
        "{queues}"
    );
    assert_eq!(queues["fast"]["waiting"], json!([]), "{queues}");
    let by_id = call(
        &mut state,
        &mut viewer,
        "get_background_tasks",
        json!({ "operation_id": queued }),
    );
    assert_eq!(by_id, waiting, "{by_id}");
    let scene = ok(&mut state, &mut viewer, Command::GetScene);
    let tasks = scene["background_tasks"].as_array().expect("a list");
    assert_eq!(tasks.len(), 2, "{tasks:?}");
    assert_eq!(tasks[0]["operation_id"], json!(ahead), "{tasks:?}");
    assert_eq!(tasks[1], waiting, "{tasks:?}");

    let reply = call(
        &mut state,
        &mut viewer,
        "cancel_background_tasks",
        json!({}),
    );
    assert_eq!(
        reply,
        json!({
            "cancelling": [{
                "operation": "Bundle adjust",
                "reconstruction_label": "run_a",
                "operation_id": ahead,
            }],
            "removed": [{
                "operation": "Bundle adjust",
                "reconstruction_label": "run_b",
                "operation_id": queued,
            }],
            "refused": [],
        }),
        "{reply}"
    );
    let removed = "Bundle adjust of run_b cancelled before it started";
    let over = call(
        &mut state,
        &mut viewer,
        "get_background_tasks",
        json!({ "operation_id": queued }),
    );
    assert_eq!(over["finished"], json!(true), "{over}");
    assert_eq!(over["failed"], json!(true), "{over}");
    assert_eq!(over["text"], json!(removed), "{over}");
    match super::super::edit::background_reply(&state, &past).expect("it is over") {
        Err(error) => assert_eq!(error.0, removed),
        Ok(_) => panic!("a removed task was answered with a version"),
    }

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
    assert!(state.waiting_tasks().next().is_none());
}

/// The apply timeout names what is running, and keeps its old guesses when
/// nothing is.
#[test]
fn the_timeout_message_names_an_operation_only_while_one_is_running() {
    let idle = super::super::server::timeout_message(&[]);
    assert!(idle.contains("did not answer within 30 seconds"), "{idle}");
    assert!(idle.contains("modal dialog"), "{idle}");
    assert!(!idle.contains("get_background_tasks"), "{idle}");

    let adjusting = crate::background::Busy {
        operation: "Bundle adjust",
        label: "dino_dog_toy-embedded".to_string(),
    };
    let busy = super::super::server::timeout_message(std::slice::from_ref(&adjusting));
    assert!(busy.contains("did not answer within 30 seconds"), "{busy}");
    assert!(
        busy.contains(
            "Bundle adjust on dino_dog_toy-embedded is running in the background; \
             get_background_tasks says how far along it has got."
        ),
        "{busy}"
    );
    // The two guesses are gone: they name things that did not happen.
    assert!(!busy.contains("modal dialog"), "{busy}");
    assert!(!busy.contains("mid-drag"), "{busy}");

    // With a task in each queue, it names both.
    let both = super::super::server::timeout_message(&[
        adjusting,
        crate::background::Busy {
            operation: "Fit track",
            label: "bull".to_string(),
        },
    ]);
    assert!(
        both.contains(
            "Bundle adjust on dino_dog_toy-embedded and Fit track on bull are running in the \
             background; get_background_tasks says how far along each has got."
        ),
        "{both}"
    );
}

/// The notice the message reads is written where the task is written, so the
/// two cannot disagree about whether anything is running.
#[test]
fn the_busy_notice_tracks_the_operation() {
    let (mut state, _viewer) = editable();
    assert_eq!(crate::background::busy(&state.busy_notice), []);

    let open = running_operation(&mut state, |_| {});
    assert_eq!(
        crate::background::busy(&state.busy_notice),
        [crate::background::Busy {
            operation: "Bundle adjust",
            label: "run_a".to_string(),
        }]
    );

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
    assert_eq!(crate::background::busy(&state.busy_notice), []);
}

/// Undo, redo and the jump answer with the version now showing, and refuse at
/// the ends in the state's words.
#[test]
fn the_cursor_moves_answer_with_the_version_now_showing() {
    let (mut state, mut viewer) = editable();
    let first = state.scene[0].history.current_version().serial.to_string();
    call(
        &mut state,
        &mut viewer,
        "delete_point",
        json!({ "reconstruction_label": "run_a", "point": 3 }),
    );
    let edited = state.scene[0].history.current_version().serial.to_string();

    let undone = call(
        &mut state,
        &mut viewer,
        "undo",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert_eq!(undone["cursor"], first);
    assert_eq!(undone["dirty"], false);
    // A cursor move made no version, so it reports none of its own.
    assert_eq!(undone["report"], Value::Null);

    let error = refused_call(
        &mut state,
        &mut viewer,
        "undo",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert_eq!(error.0, "Nothing to undo in run_a.");

    let redone = call(
        &mut state,
        &mut viewer,
        "redo",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert_eq!(redone["cursor"], edited);

    let jumped = call(
        &mut state,
        &mut viewer,
        "jump_to_version",
        json!({ "reconstruction_label": "run_a", "serial": first }),
    );
    assert_eq!(jumped["cursor"], first);
    assert_eq!(jumped["label"], state.scene[0].history.versions()[0].label);
}

/// A serial the node does not hold is refused naming the read that lists them.
#[test]
fn a_serial_that_is_not_a_version_of_the_node_is_refused() {
    let (mut state, mut viewer) = editable();
    let error = refused_call(
        &mut state,
        &mut viewer,
        "jump_to_version",
        json!({ "reconstruction_label": "run_a", "serial": "v99999" }),
    );
    assert!(error.0.contains("v99999"), "{error}");
    assert!(error.0.contains("get_reconstruction_history"), "{error}");
}

/// Every refusal of a cursor move, on the wire and in the log: the error is the
/// state's sentence, and the one failed row carries it under the tool's name.
///
/// The one sentence that is the wire's own is a serial the node never minted,
/// because the wire receives a string the state never sees: it is quoted as it
/// arrived, and the refusal names the read that lists the spellings it takes.
#[test]
fn the_cursor_moves_refuse_on_the_wire_in_the_states_words() {
    let (mut state, mut viewer) = editable();
    state.action_log.clear();
    let label = json!({ "reconstruction_label": "run_a" });
    let undo = refused_call(&mut state, &mut viewer, "undo", label.clone());
    assert_eq!(undo.0, "Nothing to undo in run_a.");
    let redo = refused_call(&mut state, &mut viewer, "redo", label.clone());
    assert_eq!(redo.0, "Nothing to redo in run_a.");

    for point in [3, 4] {
        call(
            &mut state,
            &mut viewer,
            "delete_point",
            json!({ "reconstruction_label": "run_a", "point": point }),
        );
    }
    let here = state.scene[0].history.current_version().serial.to_string();
    let first = state.scene[0].history.versions()[0].serial.to_string();
    let jump = |serial: &str| json!({ "reconstruction_label": "run_a", "serial": serial });
    let already = refused_call(&mut state, &mut viewer, "jump_to_version", jump(&here));
    assert_eq!(already.0, format!("{here} is already what run_a shows."));
    let unknown = refused_call(&mut state, &mut viewer, "jump_to_version", jump("v99999"));
    assert_eq!(
        unknown.0,
        "\"v99999\" is not a version of run_a; get_reconstruction_history lists its \
         versions, spelled as \"v12\"."
    );
    state.scene[0].history.versions_mut_for_test()[1].value = None;
    let released = refused_call(&mut state, &mut viewer, "jump_to_version", jump(&first));
    let released_text = format!(
        "Cannot go to {first}: its value, or one on the way to it, was released to keep run_a \
         inside the history budget."
    );
    assert_eq!(released.0, released_text);

    let failed: Vec<String> = failures(&state).into_iter().map(|row| row.2).collect();
    assert_eq!(
        failed,
        [
            "undo failed: Nothing to undo in run_a.".to_string(),
            "redo failed: Nothing to redo in run_a.".to_string(),
            format!("jump_to_version failed: {here} is already what run_a shows."),
            format!("jump_to_version failed: {}", unknown.0),
            format!("jump_to_version failed: {released_text}"),
        ]
    );
    assert!(failures(&state).iter().all(|row| row.0 == Actor::Mcp));
}

/// A node with an operation running on it refuses all three moves with the
/// sentence every other edit of it gets, and the cursor stays.
#[test]
fn the_cursor_moves_refuse_a_busy_node_on_the_wire() {
    let (mut state, mut viewer) = editable();
    call(
        &mut state,
        &mut viewer,
        "delete_point",
        json!({ "reconstruction_label": "run_a", "point": 3 }),
    );
    let first = state.scene[0].history.versions()[0].serial.to_string();
    let open = running_operation(&mut state, |_| {});
    let busy = "run_a is busy: Bundle adjust is still running.";

    for (tool, arguments) in [
        ("undo", json!({ "reconstruction_label": "run_a" })),
        ("redo", json!({ "reconstruction_label": "run_a" })),
        (
            "jump_to_version",
            json!({ "reconstruction_label": "run_a", "serial": first }),
        ),
    ] {
        let error = refused_call(&mut state, &mut viewer, tool, arguments);
        assert_eq!(error.0, busy, "{tool}");
    }
    assert_eq!(state.scene[0].history.cursor(), 1, "a refusal moved");

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
}

/// A busy node with unsaved changes refuses a close, forced or not, with the
/// busy sentence: no argument closes it, so the question about its unsaved
/// changes does not come up.
#[test]
fn close_reconstruction_refuses_a_busy_dirty_node_with_the_busy_sentence() {
    let (mut state, mut viewer) = editable();
    call(
        &mut state,
        &mut viewer,
        "delete_point",
        json!({ "reconstruction_label": "run_a", "point": 3 }),
    );
    assert!(state.is_dirty(state.scene[0].id));
    let open = running_operation(&mut state, |_| {});
    let busy = "run_a is busy: Bundle adjust is still running.";

    for arguments in [
        json!({ "reconstruction_label": "run_a" }),
        json!({ "reconstruction_label": "run_a", "force_close_no_confirmation_no_save": true }),
        json!({ "all": true }),
        json!({ "all": true, "force_close_no_confirmation_no_save": true }),
    ] {
        let error = refused_call(&mut state, &mut viewer, "close_reconstruction", arguments);
        assert_eq!(error.0, busy);
    }
    assert_eq!(state.scene.len(), 1, "a refusal closed the node");

    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
}

/// `get_reconstruction_history` is the Edit History panel's reading of the same
/// list: every version in order, the cursor, the version on disk, and the
/// released rows.
#[test]
fn get_reconstruction_history_lists_the_versions_with_the_cursor_and_the_released_rows() {
    let (mut state, mut viewer) = editable();
    for point in [3, 4] {
        call(
            &mut state,
            &mut viewer,
            "delete_point",
            json!({ "reconstruction_label": "run_a", "point": point }),
        );
    }
    // The budget releases a version's value while keeping its row. Reaching the
    // real budget from a test would mean a reconstruction of gigabytes, so the
    // release itself is what is arranged -- on the oldest version, which is the
    // one the budget takes first and the one an undo does not need.
    state.scene[0].history.versions_mut_for_test()[0].value = None;

    let history = call(
        &mut state,
        &mut viewer,
        "get_reconstruction_history",
        json!({ "reconstruction_label": "run_a" }),
    );
    let versions = history["versions"].as_array().expect("a version list");
    assert_eq!(versions.len(), 3);
    assert_eq!(history["reconstruction_label"], "run_a");
    assert_eq!(history["dirty"], true);
    assert_eq!(history["can_undo"], true);
    assert_eq!(history["can_redo"], false);
    assert_eq!(history["cursor"], versions[2]["serial"]);
    assert_eq!(history["disk_serial"], versions[0]["serial"]);

    assert_eq!(versions[0]["is_on_disk"], true);
    assert_eq!(versions[2]["is_cursor"], true);
    assert_eq!(versions[0]["is_cursor"], false);
    assert_eq!(versions[0]["held"], false, "the released row says so");
    assert_eq!(versions[2]["held"], true);
    assert!(
        versions[2]["label"]
            .as_str()
            .expect("a label")
            .starts_with("Deleted point 4"),
        "{history}"
    );
    // The same instant format the Action Log's own rows carry.
    let at = versions[0]["at"].as_str().expect("a timestamp");
    assert!(at.len() >= 19 && at.as_bytes()[10] == b'T', "{at}");
}

/// A node that came from no file has no version on disk, and says so rather
/// than naming one.
#[test]
fn a_node_from_no_file_reports_no_version_on_disk() {
    let (mut state, mut viewer) = two_reconstructions();
    state.append_node(SceneNode::demo(SfmrReconstruction::demo(16)));
    let history = call(
        &mut state,
        &mut viewer,
        "get_reconstruction_history",
        json!({ "reconstruction_label": "demo" }),
    );
    assert_eq!(history["path"], Value::Null);
    assert_eq!(history["disk_serial"], Value::Null);
    assert_eq!(history["versions"][0]["is_on_disk"], false);
}

/// Save As writes where it is told and re-points the node; Save afterwards
/// writes over what Save As chose.
#[test]
fn save_reconstruction_writes_to_a_path_and_then_over_it() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("edited.sfmr");
    // A plain demo node rather than [`editable`]'s: what a save is about is the
    // file it writes, and this one is a value the writer accepts whole.
    let mut state = AppState::new();
    state.append_node(SceneNode::from_path(
        &dir.join("recon.sfmr"),
        SfmrReconstruction::demo(64),
    ));
    let mut viewer = Viewer3D::new();
    call(
        &mut state,
        &mut viewer,
        "delete_point",
        json!({ "reconstruction_label": "recon", "point": 3 }),
    );

    let saved = call(
        &mut state,
        &mut viewer,
        "save_reconstruction",
        json!({ "reconstruction_label": "recon", "path": path.display().to_string() }),
    );
    assert!(path.exists(), "the file was not written");
    // Save As re-points and re-labels the node, so the reply says what to call
    // it next time.
    assert_eq!(saved["reconstruction_label"], "edited");
    assert_eq!(saved["path"], path.display().to_string());
    assert_eq!(
        saved["serial"],
        state.scene[0].history.disk_serial().to_string()
    );
    assert!(!state.is_dirty(state.scene[0].id), "a save leaves it clean");

    // And with no path it goes over the file the node now has.
    call(
        &mut state,
        &mut viewer,
        "delete_point",
        json!({ "reconstruction_label": "edited", "point": 4 }),
    );
    let again = call(
        &mut state,
        &mut viewer,
        "save_reconstruction",
        json!({ "reconstruction_label": "edited" }),
    );
    assert_eq!(again["path"], path.display().to_string());
    assert!(!state.is_dirty(state.scene[0].id));
}

/// A node that came from no file is refused a pathless save, in the words the
/// File menu's own Save uses.
#[test]
fn saving_a_node_from_no_file_without_a_path_is_refused() {
    let (mut state, mut viewer) = two_reconstructions();
    state.append_node(SceneNode::demo(SfmrReconstruction::demo(16)));
    let error = refused_call(
        &mut state,
        &mut viewer,
        "save_reconstruction",
        json!({ "reconstruction_label": "demo" }),
    );
    assert!(error.0.contains("came from no file"), "{error}");
}

/// `minimal: true` writes a copy where it is told and leaves the node where it
/// was; it needs a path, and never goes over the node's own file.
#[test]
fn save_reconstruction_minimal_writes_a_copy_and_leaves_the_node() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let own = dir.join("recon.sfmr");
    let copy = dir.join("recon-minimal.sfmr");
    let mut state = AppState::new();
    state.append_node(SceneNode::from_path(&own, SfmrReconstruction::demo(64)));
    let mut viewer = Viewer3D::new();
    call(
        &mut state,
        &mut viewer,
        "delete_point",
        json!({ "reconstruction_label": "recon", "point": 3 }),
    );
    let points = state.scene[0].point_count();

    let reply = call(
        &mut state,
        &mut viewer,
        "save_reconstruction",
        json!({
            "reconstruction_label": "recon",
            "path": copy.display().to_string(),
            "minimal": true,
        }),
    );
    assert_eq!(reply["minimal"], true);
    assert_eq!(reply["reconstruction_label"], "recon");
    assert_eq!(reply["path"], copy.display().to_string());
    let written = sfmtool_sfmr_format::read_sfmr(&copy).expect("a readable copy");
    assert!(written.thumbnails_y_x_rgb.is_none());
    assert!(written.metadata.workspace.absolute_path.is_empty());
    assert_eq!(written.metadata.operation, "minimal");
    assert_eq!(written.metadata.point_count as usize, points);
    let node = &state.scene[0];
    assert_eq!(node.path.as_deref(), Some(own.as_path()));
    assert!(
        state.is_dirty(node.id),
        "a minimal copy saves nothing of the node"
    );

    let error = refused_call(
        &mut state,
        &mut viewer,
        "save_reconstruction",
        json!({ "reconstruction_label": "recon", "minimal": true }),
    );
    assert!(error.0.contains("pass path"), "{error}");
}

/// `workspace_path` is recorded as it stands, wherever the file is written, and
/// it needs a path of its own: a save over the node's own file leaves the file
/// where it already is, so the path it records is already the right one.
#[test]
fn save_reconstruction_states_the_workspace_path_and_needs_a_path() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let own = dir.join("recon.sfmr");
    let copy = dir.join("published").join("recon.sfmr");
    std::fs::create_dir_all(copy.parent().expect("a parent")).expect("a writable temp dir");
    let mut state = AppState::new();
    state.append_node(SceneNode::from_path(&own, SfmrReconstruction::demo(32)));
    let mut viewer = Viewer3D::new();

    call(
        &mut state,
        &mut viewer,
        "save_reconstruction",
        json!({
            "reconstruction_label": "recon",
            "path": copy.display().to_string(),
            "minimal": true,
            "workspace_path": "../shared/ws",
        }),
    );
    let written = sfmtool_sfmr_format::read_sfmr(&copy).expect("a readable copy");
    assert_eq!(written.metadata.workspace.relative_path, "../shared/ws");

    let error = refused_call(
        &mut state,
        &mut viewer,
        "save_reconstruction",
        json!({ "reconstruction_label": "recon", "workspace_path": "." }),
    );
    assert!(error.0.contains("pass path with workspace_path"), "{error}");
}

/// The editing tools name their reconstruction rather than defaulting to the
/// selection, and an unknown label is refused naming what is loaded.
#[test]
fn every_editing_tool_requires_its_reconstruction_label() {
    let (mut state, mut viewer) = editable();
    for (name, arguments) in [
        ("get_reconstruction_history", json!({})),
        ("undo", json!({})),
        ("redo", json!({})),
        ("jump_to_version", json!({ "serial": "v0" })),
        ("save_reconstruction", json!({})),
        ("delete_point", json!({ "point": 3 })),
        ("delete_camera_image", json!({ "camera_image": 1 })),
        (
            "move_camera_image",
            json!({ "camera_image": 1, "world_from_camera": {
                "rotation_wxyz": [1.0, 0.0, 0.0, 0.0], "translation": [0.0, 0.0, 0.0] } }),
        ),
        ("resect_camera_image", json!({ "camera_image": 1 })),
        ("add_camera_image_to_tracks", json!({ "camera_image": 1 })),
        (
            "add_camera_images",
            json!({ "images": [{ "image_name": "a.jpg" }] }),
        ),
        ("bundle_adjust", json!({})),
        ("convert_to_embedded_patches", json!({})),
        ("convert_to_patch_surfaces", json!({})),
        ("drop_patch_surfaces", json!({})),
        ("calibrate_colour_model", json!({})),
        ("calibrate_uncalibrated_images", json!({})),
        ("drop_colour_model", json!({})),
        ("clear_inconsistent_colour", json!({})),
    ] {
        let error = refused_call(&mut state, &mut viewer, name, arguments);
        assert!(error.0.contains("reconstruction_label"), "{name}: {error}");
    }

    let error = refused_call(
        &mut state,
        &mut viewer,
        "get_reconstruction_history",
        json!({ "reconstruction_label": "run_b" }),
    );
    assert!(error.0.contains("run_a"), "{error}");
}

/// A point id belonging to another reconstruction is refused rather than
/// edited: the two handles one call carries have to name the same node.
#[test]
fn a_point_from_another_reconstruction_is_refused() {
    let (mut state, mut viewer) = editable();
    state.append_node(SceneNode::from_path(
        std::path::Path::new("/runs/other.sfmr"),
        SfmrReconstruction::demo(16),
    ));
    let other = state.scene[1].id;
    let id = crate::point_ids::mint(&state.scene[1], 2).expect("a point id");
    state.select_recon(other);

    let error = refused_call(
        &mut state,
        &mut viewer,
        "delete_point",
        json!({ "reconstruction_label": "run_a", "point": id }),
    );
    assert!(error.0.contains("other"), "{error}");
    assert_eq!(version_count(&state), 1);
}

/// The editing arguments are parsed by shape before anything is applied.
#[test]
fn the_editing_arguments_are_parsed_by_shape() {
    for (name, arguments, expected) in [
        (
            "jump_to_version",
            json!({ "reconstruction_label": "run_a", "serial": 4 }),
            "serial",
        ),
        (
            "move_camera_image",
            json!({ "reconstruction_label": "run_a", "camera_image": 1 }),
            "world_from_camera",
        ),
        (
            "move_camera_image",
            json!({ "reconstruction_label": "run_a", "camera_image": 1,
                    "world_from_camera": { "rotation_wxyz": [1.0, 0.0, 0.0],
                                           "translation": [0.0, 0.0, 0.0] } }),
            "rotation_wxyz",
        ),
        (
            "bundle_adjust",
            json!({ "reconstruction_label": "run_a", "release_focal": "yes" }),
            "release_focal",
        ),
        (
            "save_reconstruction",
            json!({ "reconstruction_label": "run_a", "path": 7 }),
            "path",
        ),
        (
            "delete_point",
            json!({ "reconstruction_label": "run_a", "point_index": 3 }),
            "point_index",
        ),
        (
            "undo",
            json!({ "reconstruction_label": "run_a", "steps": 2 }),
            "steps",
        ),
    ] {
        let map = arguments.as_object().cloned().expect("an object");
        let error = tools::parse(name, Some(&map)).expect_err("refused at the parse");
        assert!(error.0.contains(expected), "{name}: {error}");
    }
}

/// The optional arguments have the defaults the tools advertise.
#[test]
fn the_editing_defaults_are_what_the_schemas_say() {
    let parse = |name: &str, arguments: Value| {
        let map = arguments.as_object().cloned().expect("an object");
        tools::parse(name, Some(&map)).expect("a well-formed call")
    };
    assert_eq!(
        parse(
            "resect_camera_image",
            json!({ "reconstruction_label": "a", "camera_image": "images/x.jpg" })
        ),
        Command::ResectCameraImage {
            reconstruction_label: "a".to_string(),
            camera_image: super::super::CameraImageSel::Name("images/x.jpg".to_string()),
        }
    );
    assert_eq!(
        parse(
            "add_camera_image_to_tracks",
            json!({ "reconstruction_label": "a", "camera_image": 2 })
        ),
        Command::AddCameraImageToTracks {
            reconstruction_label: "a".to_string(),
            camera_image: super::super::CameraImageSel::Index(2),
        }
    );
    // The pose arrives in a sub-object, and comes out of the parse as the two
    // arrays the command carries.
    assert_eq!(
        parse(
            "move_camera_image",
            json!({ "reconstruction_label": "a", "camera_image": 1,
                    "world_from_camera": { "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                                           "translation": [1.5, -2.0, 3.0] } })
        ),
        Command::MoveCameraImage {
            reconstruction_label: "a".to_string(),
            camera_image: super::super::CameraImageSel::Index(1),
            rotation_wxyz: [1.0, 0.0, 0.0, 0.0],
            translation: [1.5, -2.0, 3.0],
        }
    );
    assert_eq!(
        parse(
            "bundle_adjust",
            json!({ "reconstruction_label": "a", "release_focal": true })
        ),
        Command::BundleAdjust {
            reconstruction_label: "a".to_string(),
            release_focal: true,
            release_distortion: false,
            release_principal_point: false,
            release_image_focal: false,
            release_image_principal_point: false,
            release_image_radial_bspline: false,
            release_image_rolling_shutter: false,
            rolling_shutter_scanlines: None,
            cameras: Vec::new(),
            free_points_cross: true,
            decision_steps: false,
            image_prior: Default::default(),
        }
    );
    assert_eq!(
        parse(
            "bundle_adjust",
            json!({
                "reconstruction_label": "a",
                "release_focal": true,
                "release_distortion": true
            })
        ),
        Command::BundleAdjust {
            reconstruction_label: "a".to_string(),
            release_focal: true,
            release_distortion: true,
            release_principal_point: false,
            release_image_focal: false,
            release_image_principal_point: false,
            release_image_radial_bspline: false,
            release_image_rolling_shutter: false,
            rolling_shutter_scanlines: None,
            cameras: Vec::new(),
            free_points_cross: true,
            decision_steps: false,
            image_prior: Default::default(),
        }
    );
    assert_eq!(
        parse(
            "bundle_adjust",
            json!({ "reconstruction_label": "a", "release_principal_point": true })
        ),
        Command::BundleAdjust {
            reconstruction_label: "a".to_string(),
            release_focal: false,
            release_distortion: false,
            release_principal_point: true,
            release_image_focal: false,
            release_image_principal_point: false,
            release_image_radial_bspline: false,
            release_image_rolling_shutter: false,
            rolling_shutter_scanlines: None,
            cameras: Vec::new(),
            free_points_cross: true,
            decision_steps: false,
            image_prior: Default::default(),
        }
    );
    assert_eq!(
        parse(
            "bundle_adjust",
            json!({ "reconstruction_label": "a", "free_points_cross": false })
        ),
        Command::BundleAdjust {
            reconstruction_label: "a".to_string(),
            release_focal: false,
            release_distortion: false,
            release_principal_point: false,
            release_image_focal: false,
            release_image_principal_point: false,
            release_image_radial_bspline: false,
            release_image_rolling_shutter: false,
            rolling_shutter_scanlines: None,
            cameras: Vec::new(),
            free_points_cross: false,
            decision_steps: false,
            image_prior: Default::default(),
        }
    );
    assert_eq!(
        parse(
            "save_reconstruction",
            json!({ "reconstruction_label": "a" })
        ),
        Command::SaveReconstruction {
            reconstruction_label: "a".to_string(),
            path: None,
            minimal: false,
            workspace_path: None,
        }
    );
}

// ── move_camera_image ───────────────────────────────────────────────────
//
// The pose edit the human makes with a lock and the viewport, which an agent
// makes by sending the pose: it has no hand to place a camera with, and the
// pose is the whole input.

/// A pose for `run_a`'s image `index`, turned and shifted off where it stands,
/// in the node's own frame -- which is the frame the tool takes and every read
/// on this surface reports.
fn moved_pose(state: &AppState, index: usize) -> (Vec<f64>, Vec<f64>) {
    let stored = sfmtool_core::reconstruction::move_camera::pose_of(
        &state.scene[0].recon().image_set.images[index],
    );
    let turn = nalgebra::UnitQuaternion::from_axis_angle(&nalgebra::Vector3::y_axis(), 0.2_f64);
    let rotation = turn * stored.rotation.as_nalgebra();
    let quaternion = rotation.as_ref();
    (
        vec![quaternion.w, quaternion.i, quaternion.j, quaternion.k],
        vec![
            stored.translation.x + 0.3,
            stored.translation.y - 0.1,
            stored.translation.z + 0.05,
        ],
    )
}

/// One `move_camera_image` call, with the pose in the sub-object the wire
/// carries it in.
#[track_caller]
fn move_camera(
    state: &mut AppState,
    viewer: &mut Viewer3D,
    index: usize,
    quaternion: &[f64],
    translation: &[f64],
) -> Value {
    call(
        state,
        viewer,
        "move_camera_image",
        json!({
            "reconstruction_label": "run_a",
            "camera_image": index,
            "world_from_camera": {
                "rotation_wxyz": quaternion,
                "translation": translation,
            },
        }),
    )
}

/// The pose edit pushes a version like every other edit here, and the reply is
/// that version rather than a second rendering of the pose: where the camera
/// now stands is what the reads answer.
#[test]
fn move_camera_image_pushes_a_version_the_reply_names() {
    let (mut state, mut viewer) = editable();
    let (quaternion, translation) = moved_pose(&state, 1);

    let reply = move_camera(&mut state, &mut viewer, 1, &quaternion, &translation);

    assert_eq!(version_count(&state), 2);
    assert_eq!(reply["reconstruction_label"], "run_a");
    let serial = state.scene[0].history.current_version().serial.to_string();
    assert_eq!(reply["serial"], serial);
    assert_eq!(reply["cursor"], serial);
    assert_eq!(reply["dirty"], true);
    let report = reply["report"].as_str().expect("a report");
    assert!(report.starts_with("Moved camera "), "{report}");
    assert!(report.contains(&serial), "{report}");
    assert!(
        reply["label"]
            .as_str()
            .expect("a label")
            .starts_with("Moved camera "),
        "{reply}"
    );

    // The camera stands where the call put it, in the node's own frame.
    let centre = state.scene[0].recon().image_set.images[1].camera_center();
    for (axis, expected) in translation.iter().enumerate() {
        assert!(
            (centre[axis] - expected).abs() < 1e-9,
            "centre {axis}: {centre:?}"
        );
    }

    // And it is the agent's row, under the kind every edit of a value is filed
    // under.
    let last = rows(&state).pop().expect("one entry per edit");
    assert_eq!(last, (Actor::Mcp, false, report.to_string()));
}

/// An image the node does not have is refused before anything moves, and the
/// refusal is the one row it leaves.
#[test]
fn move_camera_image_refuses_an_image_that_is_not_there() {
    let (mut state, mut viewer) = editable();
    state.action_log.clear();
    let error = refused_call(
        &mut state,
        &mut viewer,
        "move_camera_image",
        json!({
            "reconstruction_label": "run_a",
            "camera_image": 99,
            "world_from_camera": {
                "rotation_wxyz": [1.0, 0.0, 0.0, 0.0],
                "translation": [0.0, 0.0, 0.0],
            },
        }),
    );
    assert!(error.0.contains("out of range"), "{error}");
    assert_eq!(version_count(&state), 1);
    assert_eq!(failures(&state).len(), 1, "{:?}", rows(&state));
}

/// A camera in hand on the node is ended before the wire's own pose lands on
/// it, and committed because it had been moved: two hands on one image, two
/// versions, in the order they happened.
#[test]
fn move_camera_image_commits_a_lock_held_on_the_same_node_first() {
    let (mut state, mut viewer) = editable();
    hold_the_camera(&mut state, &mut viewer, 1);

    let (quaternion, translation) = moved_pose(&state, 1);
    move_camera(&mut state, &mut viewer, 1, &quaternion, &translation);

    assert!(viewer.camera_lock.is_none(), "the lock survived an edit");
    assert_eq!(
        version_count(&state),
        3,
        "the hand's move and the wire's are two versions"
    );
}

/// A view command that leaves camera view is a step away from a camera in
/// hand, as `,` and `.` are: the lock ends first, as a commit when it has been
/// moved. A field-of-view change keeps camera view, so it keeps the lock.
#[test]
fn a_view_command_that_leaves_camera_view_commits_a_held_lock_first() {
    let (mut state, mut viewer) = editable();
    hold_the_camera(&mut state, &mut viewer, 1);

    call(
        &mut state,
        &mut viewer,
        "set_view",
        json!({ "fov_short_axis_deg": 40.0 }),
    );
    assert!(
        viewer.camera_lock.is_some(),
        "a field-of-view change ended the lock"
    );
    assert_eq!(version_count(&state), 1);

    call(
        &mut state,
        &mut viewer,
        "set_view",
        json!({ "target": [1.0, 2.0, 3.0] }),
    );
    assert!(
        viewer.camera_lock.is_none(),
        "the lock survived a placement"
    );
    assert!(
        viewer.camera_view.is_none(),
        "the placement left camera view up"
    );
    assert_eq!(version_count(&state), 2, "the hand's move was committed");
    let texts: Vec<String> = rows(&state).into_iter().map(|row| row.2).collect();
    assert!(
        texts.iter().any(|text| text.starts_with("Moved camera ")),
        "the commit recorded itself; the log holds {texts:?}"
    );
}

/// The lock ends before the form is applied, so a leaving form that then
/// refuses has still ended it -- as a commit, since the hand had moved -- while
/// the view itself stays where the hand left it.
#[test]
fn a_refused_view_command_that_leaves_camera_view_has_still_ended_the_lock() {
    let (mut state, mut viewer) = editable();
    hold_the_camera(&mut state, &mut viewer, 1);
    let held = crate::camera_lock::pending_pose(&viewer, &state.scene[0]);

    let error = refused_call(
        &mut state,
        &mut viewer,
        "set_view",
        json!({ "target": [1.0, 2.0, 3.0], "fov_short_axis_deg": 170.0 }),
    );
    assert!(error.0.contains("fov_short_axis_deg"), "{error}");
    assert!(viewer.camera_lock.is_none(), "the lock survived");
    assert_eq!(version_count(&state), 2, "the hand's move was committed");
    assert_viewport_at(&state, &viewer, &held, "after the refused placement");
}

/// The rule is the wire's rather than the pose edit's: any edit landing on the
/// node ends the lock first, since an edit under one would leave the reviewer
/// holding a camera whose stored pose had moved beneath them.
#[test]
fn another_edit_on_the_node_commits_a_held_lock_too() {
    let (mut state, mut viewer) = editable();
    hold_the_camera(&mut state, &mut viewer, 1);

    call(
        &mut state,
        &mut viewer,
        "delete_point",
        json!({ "reconstruction_label": "run_a", "point": 3 }),
    );

    assert!(viewer.camera_lock.is_none(), "the lock survived an edit");
    assert_eq!(version_count(&state), 3);
    // The commit is recorded before the edit that displaced it, as it happened.
    let texts: Vec<String> = rows(&state).into_iter().map(|row| row.2).collect();
    let moved = texts
        .iter()
        .position(|text| text.starts_with("Moved camera "))
        .expect("the commit recorded itself");
    let deleted = texts
        .iter()
        .position(|text| text.starts_with("Deleted point 3"))
        .expect("the edit recorded itself");
    assert!(moved < deleted, "{texts:?}");
}

/// An op's tool runs on a worker, and the lock ends before the run is given
/// its input: the op's version comes after the hand's, from the pose it left.
#[test]
fn an_op_s_tool_commits_a_held_lock_before_it_starts() {
    let (mut state, mut viewer) = editable();
    state.scene.clear();
    state.append_node(crate::scene_graph::tests::prunable_node("/runs/run_a.sfmr"));
    hold_the_camera(&mut state, &mut viewer, 1);
    let before = stored_pose(&state, 1);
    let held = crate::camera_lock::pending_pose(&viewer, &state.scene[0]);
    assert!(
        (held
            .rotation
            .as_nalgebra()
            .angle_to(before.rotation.as_nalgebra()))
            > 1e-3
    );

    let command = tools::parse(
        "prune_covered_observations",
        json!({ "reconstruction_label": "run_a" }).as_object(),
    )
    .expect("a well-formed call");
    let _ = agent(&mut state, &mut viewer, command);
    assert!(viewer.camera_lock.is_none(), "the lock survived the prune");
    assert_eq!(
        version_count(&state),
        2,
        "the hand's move was not committed"
    );
    state.finish_background_tasks();
    assert_eq!(version_count(&state), 3);
    let pruned = stored_pose(&state, 1);
    assert!(
        pruned
            .rotation
            .as_nalgebra()
            .angle_to(held.rotation.as_nalgebra())
            < 1e-9,
        "the prune ran on the pose stored before the move"
    );
}

/// Take image `index` of `run_a` in hand and move it past the dead band, which
/// is what makes an implicit end a commit rather than a silent drop.
fn hold_the_camera(state: &mut AppState, viewer: &mut Viewer3D, index: usize) {
    let image = crate::scene::ImageRef::new(state.scene[0].id, index);
    state.select_image(Some(image));
    viewer
        .jump_to_camera_view(image, &state.scene[0])
        .expect("a posed image is looked through");
    crate::camera_lock::enter(viewer, state).expect("camera view of a posed image");
    viewer.camera.nodal_pan(50.0, 0.0);
}

/// `run_a`'s stored pose for image `index`, in its own frame.
fn stored_pose(state: &AppState, index: usize) -> sfmtool_core::Se3Transform {
    sfmtool_core::reconstruction::move_camera::pose_of(
        &state.scene[0].recon().image_set.images[index],
    )
}

/// Assert the viewport is standing at `expected`, in `run_a`'s own frame.
#[track_caller]
fn assert_viewport_at(
    state: &AppState,
    viewer: &Viewer3D,
    expected: &sfmtool_core::Se3Transform,
    what: &str,
) {
    let at = crate::camera_lock::pending_pose(viewer, &state.scene[0]);
    let degrees = at
        .rotation
        .as_nalgebra()
        .rotation_to(expected.rotation.as_nalgebra())
        .angle()
        .to_degrees();
    let distance = (at.translation - expected.translation).norm();
    assert!(
        degrees < 1e-9 && distance < 1e-9,
        "{what}: the viewport is {degrees} deg and {distance} away from the pose it should show"
    );
}

/// A cursor move can restore the pose of the very camera the viewport is
/// looking through, and camera view follows the value rather than staying where
/// a hand left it -- so all three moves re-snap it, as the Edit menu's own Undo
/// and Redo do.
#[test]
fn the_cursor_moves_resnap_a_camera_view_onto_the_version_they_land_on() {
    let (mut state, mut viewer) = editable();
    let image = crate::scene::ImageRef::new(state.scene[0].id, 1);
    let first = state.scene[0].history.current_version().serial.to_string();
    let stored = stored_pose(&state, 1);

    // Moved on the wire, then looked through again: the viewport stands at the
    // new pose, which is what each cursor move below has to take it off.
    let (quaternion, translation) = moved_pose(&state, 1);
    move_camera(&mut state, &mut viewer, 1, &quaternion, &translation);
    let moved = stored_pose(&state, 1);
    state.select_image(Some(image));
    viewer
        .jump_to_camera_view(image, &state.scene[0])
        .expect("a posed image is looked through");
    assert_viewport_at(&state, &viewer, &moved, "the look-through");

    call(
        &mut state,
        &mut viewer,
        "undo",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert_viewport_at(&state, &viewer, &stored, "undo");

    call(
        &mut state,
        &mut viewer,
        "redo",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert_viewport_at(&state, &viewer, &moved, "redo");

    call(
        &mut state,
        &mut viewer,
        "jump_to_version",
        json!({ "reconstruction_label": "run_a", "serial": first }),
    );
    assert_viewport_at(&state, &viewer, &stored, "jump_to_version");

    // A refused move landed on nothing, so it moves the viewport no more than
    // the version: a free-look offset the human is holding is theirs to keep.
    viewer.camera.nodal_pan(40.0, 10.0);
    let held = crate::camera_lock::pending_pose(&viewer, &state.scene[0]);
    refused_call(
        &mut state,
        &mut viewer,
        "undo",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert_viewport_at(&state, &viewer, &held, "a refused undo");
}

/// A drawn action carries what it cost on the wire, in milliseconds.
///
/// The agent's half of the Action Log's duration column: an agent driving the
/// viewer can read back how long its own command took to reach the screen,
/// which is the measurement that `get_action_log` is otherwise silent about.
#[test]
fn get_action_log_reports_what_a_drawn_action_cost() {
    let (mut state, mut viewer) = quiet_scene();
    state
        .action_log
        .record(Kind::File, "Opened alpha from /runs/alpha.sfmr");
    state
        .action_log
        .settle(std::time::Instant::now(), Vec::new());

    let reply = ok(&mut state, &mut viewer, action_log_read(0, &Actor::ALL));

    let entries = reply["entries"].as_array().expect("an array");
    let row = entries.last().expect("at least the open");
    let took = row["took_ms"].as_f64().expect("a drawn row carries a cost");
    assert!(
        (0.0..60_000.0).contains(&took),
        "a plausible number of milliseconds, got {took}",
    );
}

// ── The 3D viewport's tool ──────────────────────────────────────────────

/// `set_viewer_3d_display` switches the tool, and the document reads it back
/// under `tool`, as the tool strip would show it.
#[test]
fn set_viewer_3d_display_switches_the_tool() {
    use crate::viewer_3d::brush::Tool;
    let (mut state, mut viewer) = editable();
    let read = ok(&mut state, &mut viewer, Command::GetViewer3dDisplay);
    assert_eq!(read["viewer_3d_display"]["tool"], "navigate");

    let reply = call(
        &mut state,
        &mut viewer,
        "set_viewer_3d_display",
        json!({ "tool": "eraser_brush" }),
    );
    assert_eq!(reply["viewer_3d_display"]["tool"], "eraser_brush");
    assert_eq!(viewer.tool, Tool::EraserBrush);
    assert!(
        state
            .action_log
            .entries()
            .any(|e| e.text == "Eraser brush tool"),
        "{:?}",
        rows(&state)
    );

    let error = refused_call(
        &mut state,
        &mut viewer,
        "set_viewer_3d_display",
        json!({ "tool": "lasso" }),
    );
    assert!(error.0.contains("navigate, eraser_brush"), "{error}");
    assert_eq!(viewer.tool, Tool::EraserBrush);
}

/// The eraser brush is refused while a camera is in hand, whole: the call's
/// other fields are not applied either, and the lock is left as it was.
#[test]
fn set_viewer_3d_display_refuses_the_brush_while_a_camera_is_in_hand() {
    use crate::viewer_3d::brush::Tool;
    let (mut state, mut viewer) = editable();
    hold_the_camera(&mut state, &mut viewer, 1);
    let grid = state.show_grid;
    let error = refused_call(
        &mut state,
        &mut viewer,
        "set_viewer_3d_display",
        json!({ "tool": "eraser_brush", "show_grid": !grid }),
    );
    assert!(error.0.contains("camera is being moved"), "{error}");
    assert_eq!(viewer.tool, Tool::Navigate);
    assert_eq!(state.show_grid, grid, "the other field was applied");
    assert!(viewer.camera_lock.is_some(), "the lock was ended");

    // Navigate is not refused: it is what the lock leaves the viewport in.
    let reply = call(
        &mut state,
        &mut viewer,
        "set_viewer_3d_display",
        json!({ "tool": "navigate" }),
    );
    assert_eq!(reply["viewer_3d_display"]["tool"], "navigate");
}

// ── The camera model proposal ───────────────────────────────────────────

/// Every point position `run_a` holds.
fn point_positions(state: &AppState) -> Vec<[f64; 3]> {
    state.scene[0]
        .recon()
        .point_set
        .points
        .iter()
        .map(|p| [p.position.x, p.position.y, p.position.z])
        .collect()
}

/// `switch_camera_model { proposal: true }` parses to the proposal's Apply,
/// and refuses the fit's arguments; `propose_camera_model` parses to the
/// request the panel's controls make.
#[test]
fn the_proposal_tools_parse() {
    let parse = |name: &str, arguments: Value| {
        let map = arguments.as_object().cloned().expect("an object");
        tools::parse(name, Some(&map))
    };
    assert_eq!(
        parse(
            "switch_camera_model",
            json!({ "reconstruction_label": "a", "proposal": true })
        )
        .expect("a well-formed call"),
        Command::ApplyCameraModelProposal {
            reconstruction_label: "a".to_string(),
            camera: None,
        }
    );
    let error = parse(
        "switch_camera_model",
        json!({ "reconstruction_label": "a", "proposal": true, "coeff_count": 6 }),
    )
    .expect_err("a fit argument with the proposal form");
    assert!(error.0.contains("takes no coeff_count"), "{error}");
    assert_eq!(
        parse(
            "propose_camera_model",
            json!({
                "reconstruction_label": "a",
                "camera_intrinsics_index": 1,
                "camera_model": "SFMTOOL_FISHEYE",
                "theta_fit_deg": 80.0,
                "preview_retriangulation": true
            })
        )
        .expect("a well-formed call"),
        Command::ProposeCameraModel {
            reconstruction_label: "a".to_string(),
            request: crate::state::edits::SwitchCameraModelRequest {
                camera: 1,
                camera_model: Some("SFMTOOL_FISHEYE".to_string()),
                theta_fit_deg: Some(80.0),
                ..Default::default()
            },
            preview_retriangulation: Some(true),
            animate: None,
        }
    );
    assert_eq!(
        parse(
            "cancel_camera_model_proposal",
            json!({ "reconstruction_label": "a" })
        )
        .expect("a well-formed call"),
        Command::CancelCameraModelProposal {
            reconstruction_label: "a".to_string(),
        }
    );
}

/// `propose_camera_model` pushes nothing and answers with the `proposed`
/// block; the same call again keeps the generation, a changed one advances
/// it; `get_camera_intrinsics` reports the block; and
/// `cancel_camera_model_proposal` drops it, refusing when none is open.
#[test]
fn propose_camera_model_opens_a_proposal_and_pushes_nothing() {
    let (mut state, mut viewer) = editable();
    with_flat_spline_cameras(&mut state);
    let arguments = json!({ "reconstruction_label": "run_a", "camera_intrinsics_index": 0 });
    let reply = call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        arguments.clone(),
    );
    let proposed = &reply["proposed"];
    assert_eq!(proposed["camera_model"], "SFMTOOL_PINHOLE");
    assert_eq!(proposed["refit_spline"], true);
    assert_eq!(proposed["request"]["coeff_count"], 4);
    assert_eq!(proposed["request"]["spline_domain_deg"], Value::Null);
    assert_eq!(proposed["fit"]["theta_fit_source"], "spline_domain");
    assert!(proposed["fit_report"].as_str().unwrap().starts_with("rms "));
    assert_eq!(proposed["camera"]["camera_model"], "SFMTOOL_PINHOLE");
    let generation = proposed["generation"].as_u64().expect("a generation");
    assert_eq!(version_count(&state), 1);

    let again = call(&mut state, &mut viewer, "propose_camera_model", arguments);
    assert_eq!(again["proposed"]["generation"].as_u64(), Some(generation));
    let changed = call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "coeff_count": 6
        }),
    );
    assert!(changed["proposed"]["generation"].as_u64() > Some(generation));

    let read = call(
        &mut state,
        &mut viewer,
        "get_camera_intrinsics",
        json!({ "reconstruction_label": "run_a", "camera_intrinsics_index": 0 }),
    );
    assert_eq!(read["proposed"]["request"]["coeff_count"], 6);
    assert_eq!(read["camera_model"], "SFMTOOL_PINHOLE");

    call(
        &mut state,
        &mut viewer,
        "cancel_camera_model_proposal",
        json!({ "reconstruction_label": "run_a" }),
    );
    let read = call(
        &mut state,
        &mut viewer,
        "get_camera_intrinsics",
        json!({ "reconstruction_label": "run_a", "camera_intrinsics_index": 0 }),
    );
    assert!(read.get("proposed").is_none(), "{read}");
    let error = refused_call(
        &mut state,
        &mut viewer,
        "cancel_camera_model_proposal",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert!(
        error.0.contains("No camera model proposal is open"),
        "{error}"
    );
    assert_eq!(version_count(&state), 1);
}

/// Opening a proposal selects the Image Detail's Change to proposed field,
/// which `get_image_detail_display` reports, and cancelling it restores the
/// mode before it.
#[test]
fn a_proposal_selects_the_change_field_on_the_wire() {
    let (mut state, mut viewer) = editable();
    with_flat_spline_cameras(&mut state);
    let field = |state: &mut AppState, viewer: &mut Viewer3D| {
        call(state, viewer, "get_image_detail_display", json!({}))["image_detail_display"]
            ["intrinsics"]["field"]
            .clone()
    };
    assert_eq!(field(&mut state, &mut viewer), "distortion");
    call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        json!({ "reconstruction_label": "run_a", "camera_intrinsics_index": 0 }),
    );
    assert_eq!(field(&mut state, &mut viewer), "change_to_proposed");
    call(
        &mut state,
        &mut viewer,
        "cancel_camera_model_proposal",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert_eq!(field(&mut state, &mut viewer), "distortion");
}

/// An unknown model and a count on a model without a spline open nothing; a
/// fit the core refuses opens a proposal carrying the refusal.
#[test]
fn propose_camera_model_refuses_a_target_and_carries_a_refused_fit() {
    let (mut state, mut viewer) = editable();
    let error = refused_call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "camera_model": "NOT_A_MODEL"
        }),
    );
    assert!(error.0.contains("camera 0"), "{error}");
    assert!(state.camera_model_proposal.is_none());

    let reply = call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "camera_model": "SFMTOOL_PINHOLE",
            "spline_domain_deg": 95.0
        }),
    );
    assert_eq!(reply["proposed"]["camera"], Value::Null);
    assert!(
        reply["proposed"]["refusal"]
            .as_str()
            .is_some_and(|why| why.contains("camera 0")),
        "{reply}"
    );
    let error = refused_call(
        &mut state,
        &mut viewer,
        "switch_camera_model",
        json!({ "reconstruction_label": "run_a", "proposal": true }),
    );
    assert!(error.0.contains("refused"), "{error}");
}

/// The proposal form applies the open proposal as the `Switch camera model`
/// background task: one version that switches the camera and moves its
/// tracks, labelled with the retriangulation; an undo over the wire puts both
/// back.
#[test]
fn switch_camera_model_with_proposal_applies_it_and_moves_the_tracks() {
    let (mut state, mut viewer) = editable();
    for point in state.scene[0].recon_mut().point_set.points.iter_mut() {
        point.position.y += 0.01;
    }
    let before = point_positions(&state);
    let model_before = state.scene[0].recon().image_set.cameras[0]
        .model_name()
        .to_string();
    call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "camera_model": "SFMTOOL_PINHOLE"
        }),
    );
    let map = json!({ "reconstruction_label": "run_a", "proposal": true })
        .as_object()
        .cloned()
        .expect("an object");
    let command = tools::parse("switch_camera_model", Some(&map)).expect("a well-formed call");
    let pending = match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        Outcome::Done(Err(e)) => panic!("expected a deferral, got refusal: {e}"),
        _ => panic!("the proposal's Apply must defer"),
    };
    assert_eq!(pending.operation_name, "Switch camera model");
    assert!(state.camera_model_proposal.is_none());
    state.finish_background_tasks();
    let reply = match super::super::edit::background_reply(&state, &pending).expect("it finished") {
        Ok(ToolOutput::Json(value)) => value,
        Ok(ToolOutput::Png { .. }) => panic!("expected JSON, got an image"),
        Err(e) => panic!("expected success, got refusal: {e}"),
    };
    assert_eq!(
        reply["label"],
        format!(
            "Switched camera 0 of run_a from {model_before} to SFMTOOL_PINHOLE and \
             retriangulated its tracks"
        )
    );
    let report = reply["report"].as_str().expect("a report");
    assert!(report.contains("points moved"), "{report}");
    // The same `fit` object the direct form answers with.
    let fit = &reply["fit"];
    assert_eq!(fit["camera_intrinsics_index"], 0);
    assert_eq!(fit["camera_model_before"], model_before.as_str());
    assert_eq!(fit["camera_model_after"], "SFMTOOL_PINHOLE");
    assert!(fit["rms_px"].as_f64().is_some(), "{fit}");
    assert!(fit["observations"].as_u64().is_some_and(|n| n > 0), "{fit}");
    assert!(fit["monotone_constraint"]["active"].is_boolean(), "{fit}");
    assert_eq!(version_count(&state), 2);
    assert_ne!(point_positions(&state), before, "no track moved");

    call(
        &mut state,
        &mut viewer,
        "undo",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert_eq!(point_positions(&state), before);
    assert_eq!(
        state.scene[0].recon().image_set.cameras[0].model_name(),
        model_before
    );
}

/// The direct form is an edit tool naming the node, so it applies an open
/// proposal first; the Apply makes the node busy and the direct switch is
/// refused with the busy sentence. With no proposal open, it moves no point.
#[test]
fn a_direct_switch_applies_an_open_proposal_first() {
    let (mut state, mut viewer) = editable();
    call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "camera_model": "SFMTOOL_PINHOLE"
        }),
    );
    let direct = json!({
        "reconstruction_label": "run_a",
        "camera_intrinsics_index": 0,
        "camera_model": "SFMTOOL_FISHEYE"
    });
    let error = refused_call(
        &mut state,
        &mut viewer,
        "switch_camera_model",
        direct.clone(),
    );
    assert!(
        error.0.contains("Switch camera model is still running"),
        "{error}"
    );
    assert!(state.camera_model_proposal.is_none());
    state.finish_background_tasks();
    assert_eq!(version_count(&state), 2);

    let before = point_positions(&state);
    call(&mut state, &mut viewer, "switch_camera_model", direct);
    assert_eq!(version_count(&state), 3);
    assert_eq!(
        point_positions(&state),
        before,
        "the direct switch moved a point"
    );
}

/// An undo over the wire drops an open proposal.
#[test]
fn an_undo_over_the_wire_drops_the_proposal() {
    let (mut state, mut viewer) = editable();
    call(
        &mut state,
        &mut viewer,
        "delete_point",
        json!({ "reconstruction_label": "run_a", "point": 3 }),
    );
    call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "camera_model": "SFMTOOL_PINHOLE"
        }),
    );
    call(
        &mut state,
        &mut viewer,
        "undo",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert!(state.camera_model_proposal.is_none());
    assert_eq!(state.scene[0].history.cursor(), 0);
}

/// On a node whose observations carry no pixel the proposal form is the
/// switch alone, answered at once with the version and the `fit` object.
#[test]
fn switch_camera_model_with_proposal_on_a_sift_node_answers_with_fit() {
    let workspace = tempfile::tempdir().expect("a temporary directory");
    let (mut state, id) = crate::state::edits::tests::convertible_state(workspace.path());
    state.select_recon(id);
    let mut viewer = Viewer3D::new();
    call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "camera_model": "SFMTOOL_PINHOLE"
        }),
    );
    let reply = call(
        &mut state,
        &mut viewer,
        "switch_camera_model",
        json!({ "reconstruction_label": "run_a", "proposal": true }),
    );
    assert_eq!(reply["changed"], true);
    let report = reply["report"].as_str().expect("a report");
    assert!(
        report.contains("its tracks were not retriangulated"),
        "{report}"
    );
    let fit = &reply["fit"];
    assert_eq!(fit["camera_intrinsics_index"], 0);
    assert_eq!(fit["camera_model_after"], "SFMTOOL_PINHOLE");
    assert!(fit["rms_px"].as_f64().is_some(), "{fit}");
    assert!(fit.get("median_error_before_px").is_some(), "{fit}");
}

/// The preview on the wire: `propose_camera_model` with
/// `preview_retriangulation` answers with a `pending` triangulation block,
/// `get_camera_intrinsics` reports it `ready` once the job lands, with the
/// counts and the observation comparison; under `animate: false` the blend
/// stays at 0 until the answer lands and then takes 1 in one frame; a call
/// that only changes the preview keeps the generation; and the proposal form
/// of `switch_camera_model` with the answer in hand replies with the version
/// at once.
#[test]
fn the_preview_is_reported_and_its_answer_applied_at_once() {
    let (mut state, mut viewer) = editable();
    for point in state.scene[0].recon_mut().point_set.points.iter_mut() {
        point.position.y += 0.01;
    }
    let arguments = json!({
        "reconstruction_label": "run_a",
        "camera_intrinsics_index": 0,
        "camera_model": "SFMTOOL_PINHOLE"
    });
    let opened = call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        arguments.clone(),
    );
    let generation = opened["proposed"]["generation"]
        .as_u64()
        .expect("a generation");
    assert_eq!(opened["proposed"]["triangulation"]["state"], "off");
    assert_eq!(opened["proposed"]["observation_comparison"], Value::Null);

    let mut ticked = arguments.clone();
    ticked["preview_retriangulation"] = json!(true);
    ticked["animate"] = json!(false);
    let reply = call(&mut state, &mut viewer, "propose_camera_model", ticked);
    let proposed = &reply["proposed"];
    assert_eq!(proposed["generation"].as_u64(), Some(generation));
    assert_eq!(proposed["preview_retriangulation"], true);
    assert_eq!(proposed["animate"], false);
    assert_eq!(proposed["triangulation"]["state"], "pending");
    assert_eq!(proposed["s"], 0.0);

    // Before the answer there is nothing to move toward.
    state.step_camera_model_preview(1.0 / 60.0);
    state.settle_camera_model_proposal_job();
    let read = |state: &mut AppState, viewer: &mut Viewer3D| {
        call(
            state,
            viewer,
            "get_camera_intrinsics",
            json!({ "reconstruction_label": "run_a", "camera_intrinsics_index": 0 }),
        )["proposed"]
            .clone()
    };
    let proposed = read(&mut state, &mut viewer);
    let triangulation = &proposed["triangulation"];
    assert_eq!(triangulation["state"], "ready", "{triangulation}");
    assert_eq!(triangulation["generation"].as_u64(), Some(generation));
    assert!(triangulation["tracks"].as_u64().is_some_and(|n| n > 0));
    assert!(triangulation["move"].as_u64().is_some_and(|n| n > 0));
    assert_eq!(triangulation["lose_position"], 0);
    assert!(triangulation["lost_points"].as_array().is_some());
    assert!(triangulation["median_shift"].as_f64().is_some());
    let comparison = &proposed["observation_comparison"];
    assert!(comparison["observations"].as_u64().is_some_and(|n| n > 0));
    assert!(comparison["before"]["median_px"].as_f64().is_some());
    assert_eq!(proposed["s"], 0.0, "the blend moved before a frame");

    // The frame the answer lands in sets the blend to 1.
    state.step_camera_model_preview(1.0 / 60.0);
    assert_eq!(read(&mut state, &mut viewer)["s"], 1.0);

    // Under `animate: false` the reply already holds the blend at its new
    // goal: 0 when the preview is cleared, 1 when it is ticked again on the
    // answer it holds.
    let mut cleared = arguments.clone();
    cleared["preview_retriangulation"] = json!(false);
    let reply = call(&mut state, &mut viewer, "propose_camera_model", cleared);
    assert_eq!(reply["proposed"]["s"], 0.0, "{reply}");
    assert_eq!(read(&mut state, &mut viewer)["s"], 0.0);
    let mut again = arguments.clone();
    again["preview_retriangulation"] = json!(true);
    let reply = call(&mut state, &mut viewer, "propose_camera_model", again);
    assert_eq!(reply["proposed"]["s"], 1.0, "{reply}");
    assert_eq!(reply["proposed"]["triangulation"]["state"], "ready");

    let applied = call(
        &mut state,
        &mut viewer,
        "switch_camera_model",
        json!({ "reconstruction_label": "run_a", "proposal": true }),
    );
    assert!(applied.get("running").is_none(), "{applied}");
    assert!(state.running_tasks().next().is_none(), "it solved again");
    assert!(
        applied["label"]
            .as_str()
            .is_some_and(|label| label.ends_with("and retriangulated its tracks")),
        "{applied}"
    );
    assert_eq!(applied["fit"]["camera_model_after"], "SFMTOOL_PINHOLE");
    assert_eq!(version_count(&state), 2);
}

/// The proposal's job runs as a quiet task, which the wire does not report:
/// `get_scene`'s `background_tasks` stays empty while only it runs,
/// `get_background_tasks` shows the fast queue running nothing, and
/// `cancel_background_tasks` with no argument finds nothing to stop and leaves
/// it running.
#[test]
fn a_running_proposal_job_is_not_reported_or_cancelled_on_the_wire() {
    let (mut state, mut viewer) = editable();
    call(
        &mut state,
        &mut viewer,
        "propose_camera_model",
        json!({
            "reconstruction_label": "run_a",
            "camera_intrinsics_index": 0,
            "camera_model": "SFMTOOL_PINHOLE",
            "preview_retriangulation": true
        }),
    );
    let (release, hold) = std::sync::mpsc::channel();
    state.proposal_jobs.hold_next = Some(hold);
    assert!(state.drive_camera_model_proposal_job());
    let task = state.proposal_jobs.queued_task().expect("queued");
    assert!(state.quiet_task_running(task));

    let scene = call(&mut state, &mut viewer, "get_scene", json!({}));
    assert_eq!(scene["background_tasks"], json!([]), "{scene}");
    let tasks = call(&mut state, &mut viewer, "get_background_tasks", json!({}));
    assert_eq!(tasks["fast"]["running"], json!(null), "{tasks}");
    assert_eq!(tasks["fast"]["waiting"], json!([]), "{tasks}");
    let error = refused_call(
        &mut state,
        &mut viewer,
        "cancel_background_tasks",
        json!({}),
    );
    assert!(error.0.contains("Nothing is running"), "{error}");
    assert!(
        !state.quiet_task_cancelled(task),
        "a cancel of everything someone asked for stopped the proposal's job"
    );

    release.send(()).expect("the job is held");
    state.settle_camera_model_proposal_job();
    let proposed = call(
        &mut state,
        &mut viewer,
        "get_camera_intrinsics",
        json!({ "reconstruction_label": "run_a", "camera_intrinsics_index": 0 }),
    )["proposed"]
        .clone();
    assert_eq!(proposed["triangulation"]["state"], "ready", "{proposed}");
}

/// The corrections' releases, the scanlines choice, each camera's override of
/// them and the corrections' prior widths parse into the request; a scanlines
/// name the wire does not know is refused at the parse.
#[test]
fn bundle_adjust_parses_its_corrections_and_scanlines() {
    use sfmtool_core::reconstruction::bundle_adjust::RollingShutterScanlinesChoice;
    let map = json!({
        "reconstruction_label": "a",
        "release_image_radial_bspline": true,
        "release_image_rolling_shutter": true,
        "rolling_shutter_scanlines": "COLUMNS",
        "cameras": [{ "camera_intrinsics_index": 1, "release_image_radial_bspline": false,
                      "rolling_shutter_scanlines": "UNKNOWN" }],
        "image_prior": { "loose": { "radial_bspline": 0.02, "rolling_shutter": 0.03 } }
    })
    .as_object()
    .cloned()
    .expect("an object");
    let Command::BundleAdjust {
        release_image_radial_bspline,
        release_image_rolling_shutter,
        rolling_shutter_scanlines,
        cameras,
        image_prior,
        ..
    } = tools::parse("bundle_adjust", Some(&map)).expect("a well-formed call")
    else {
        panic!("not a bundle_adjust");
    };
    assert!(release_image_radial_bspline && release_image_rolling_shutter);
    assert_eq!(
        rolling_shutter_scanlines,
        Some(RollingShutterScanlinesChoice::Columns)
    );
    assert_eq!(cameras[0].release_image_radial_bspline, Some(false));
    assert_eq!(cameras[0].release_image_rolling_shutter, None);
    assert_eq!(
        cameras[0].rolling_shutter_scanlines,
        Some(RollingShutterScanlinesChoice::Unknown)
    );
    assert_eq!(image_prior.loose.radial_bspline, 0.02);
    assert_eq!(image_prior.loose.rolling_shutter, 0.03);

    for (arguments, expected) in [
        (
            json!({ "reconstruction_label": "a", "rolling_shutter_scanlines": "rows" }),
            "wants rolling_shutter_scanlines to be \"ROWS\", \"COLUMNS\" or \"UNKNOWN\"",
        ),
        (
            json!({ "reconstruction_label": "a", "rolling_shutter_scanlines": 2 }),
            "wants rolling_shutter_scanlines to be a string",
        ),
        (
            json!({ "reconstruction_label": "a",
                    "cameras": [{ "camera_intrinsics_index": 0,
                                  "rolling_shutter_scanlines": "X" }] }),
            "\"ROWS\", \"COLUMNS\" or \"UNKNOWN\"",
        ),
        (
            json!({ "reconstruction_label": "a",
                    "image_prior": { "floor": { "rolling_shutter": -1.0 } } }),
            "positive number",
        ),
    ] {
        let map = arguments.as_object().cloned().expect("an object");
        let error = tools::parse("bundle_adjust", Some(&map)).expect_err("refused at the parse");
        assert!(error.0.contains(expected), "{arguments}: {error}");
    }
}

/// The rolling shutter released on the wire: with no scanlines given on a
/// camera that stores none, both settings are raced and the reply carries both
/// costs; a call-wide setting and a camera's own override are each solved on
/// as given, with no race; and the corrections' spreads and widths are in the
/// reply.
#[test]
fn bundle_adjust_solves_the_rolling_shutter_on_the_scanlines_it_is_given() {
    let (mut state, mut viewer) = editable();
    with_flat_spline_cameras(&mut state);
    perturb(&mut state, 0.02);
    assert_eq!(
        state.scene[0]
            .recon()
            .image_set
            .camera_per_image_adjustments(0)
            .rolling_shutter_scanlines,
        None
    );

    // Omitted on a camera that stores no setting: UNKNOWN, a race.
    let reply = adjusted(
        &mut state,
        &mut viewer,
        json!({ "reconstruction_label": "run_a", "release_image_radial_bspline": true,
                "release_image_rolling_shutter": true }),
    );
    let report = reply["report"].as_str().expect("a report");
    assert!(
        report.contains("radial distortion and rolling shutter released per image"),
        "{report}"
    );
    assert!(report.contains(" chosen: cost "), "{report}");
    let row = &reply["image_adjustments"][0];
    assert_eq!(row["release_image_radial_bspline"], true, "{row}");
    assert_eq!(row["release_image_rolling_shutter"], true, "{row}");
    let chosen = row["rolling_shutter_scanlines"]
        .as_str()
        .expect("the setting used");
    assert!(chosen == "ROWS" || chosen == "COLUMNS", "{row}");
    let race = &row["scanlines_race"];
    assert!(race["rows_cost"].as_f64().is_some(), "{row}");
    assert!(race["columns_cost"].as_f64().is_some(), "{row}");
    assert!(race["observations"].as_u64().is_some(), "{row}");
    assert!(race["sigma_px"].as_f64().is_some(), "{row}");
    // This scene's two solves end nearly level, so neither is stopped.
    assert_eq!(race["stopped_early"], false, "{row}");
    assert_eq!(race["stop"], Value::Null, "{row}");
    assert!(report.contains("both solves run to the end"), "{report}");
    assert!(row["prior"]["radial_bspline"].as_f64().is_some(), "{row}");
    assert!(row["prior"]["rolling_shutter"].as_f64().is_some(), "{row}");
    assert_eq!(row["prior"]["focal"], Value::Null, "{row}");
    assert_eq!(row["radial_bspline_std"].as_array().map(Vec::len), Some(2));
    assert_eq!(row["rolling_shutter_std"].as_array().map(Vec::len), Some(3));
    assert_eq!(
        row["rolling_shutter_mean"].as_array().map(Vec::len),
        Some(3)
    );
    assert!(row["near_prior"].as_array().is_some(), "{row}");

    // Given call-wide: one solve on it, and no race.
    let reply = adjusted(
        &mut state,
        &mut viewer,
        json!({ "reconstruction_label": "run_a", "release_image_rolling_shutter": true,
                "rolling_shutter_scanlines": "COLUMNS" }),
    );
    let row = &reply["image_adjustments"][0];
    assert_eq!(row["rolling_shutter_scanlines"], "COLUMNS", "{row}");
    assert_eq!(row["scanlines_race"], Value::Null, "{row}");
    let report = reply["report"].as_str().expect("a report");
    assert!(report.contains(", rolling shutter on columns"), "{report}");

    // A camera's own override wins over the call's.
    let reply = adjusted(
        &mut state,
        &mut viewer,
        json!({ "reconstruction_label": "run_a", "release_image_rolling_shutter": true,
                "rolling_shutter_scanlines": "UNKNOWN",
                "cameras": [{ "camera_intrinsics_index": 0,
                              "rolling_shutter_scanlines": "ROWS" }] }),
    );
    let row = &reply["image_adjustments"][0];
    assert_eq!(row["rolling_shutter_scanlines"], "ROWS", "{row}");
    assert_eq!(row["scanlines_race"], Value::Null, "{row}");

    // Omitted on a camera that now stores rows: that setting, and no race.
    let reply = adjusted(
        &mut state,
        &mut viewer,
        json!({ "reconstruction_label": "run_a", "release_image_rolling_shutter": true }),
    );
    let row = &reply["image_adjustments"][0];
    assert_eq!(row["rolling_shutter_scanlines"], "ROWS", "{row}");
    assert_eq!(row["scanlines_race"], Value::Null, "{row}");

    // A camera's override can hold what the call releases.
    let reply = adjusted(
        &mut state,
        &mut viewer,
        json!({ "reconstruction_label": "run_a", "release_image_rolling_shutter": true,
                "cameras": [{ "camera_intrinsics_index": 0,
                              "release_image_rolling_shutter": false }] }),
    );
    assert_eq!(reply["image_adjustments"], Value::Null, "{reply}");
}

/// The corrections on a camera that cannot take them are the core function's
/// refusal, naming the camera.
#[test]
fn bundle_adjust_refuses_the_corrections_on_a_camera_that_cannot_take_them() {
    let (mut state, mut viewer) = editable();
    for (key, what) in [
        ("release_image_radial_bspline", "radial correction"),
        ("release_image_rolling_shutter", "rolling shutter"),
    ] {
        let map = json!({ "reconstruction_label": "run_a", key: true })
            .as_object()
            .cloned()
            .expect("an object");
        let command = tools::parse("bundle_adjust", Some(&map)).expect("a well-formed call");
        let error = match agent(&mut state, &mut viewer, command) {
            Outcome::Done(Err(error)) => error,
            Outcome::Deferred(super::super::Deferred::Background(pending)) => {
                state.finish_background_tasks();
                match super::super::edit::background_reply(&state, &pending)
                    .expect("the operation finished")
                {
                    Err(error) => error,
                    Ok(_) => panic!("a PINHOLE cannot take {key}"),
                }
            }
            _ => panic!("bundle_adjust must defer or refuse"),
        };
        assert!(
            error
                .0
                .contains(&format!("{what} cannot be released per image on camera 0")),
            "{error}"
        );
    }
}

/// A race whose trailing solve was stopped answers with where: the solve
/// stopped, its round and iteration, the gap there and the winner's cost at
/// the end.
#[test]
fn a_stopped_race_reply_says_where_the_trailing_solve_was_stopped() {
    let (mut state, _) = editable();
    with_flat_spline_cameras(&mut state);
    perturb(&mut state, 0.02);
    let options = sfmtool_core::BundleAdjustOptions {
        rolling_shutter_scanlines: vec![Some(
            sfmtool_core::reconstruction::bundle_adjust::RollingShutterScanlinesChoice::Unknown,
        )],
        // A threshold of nothing and a count of one, so that the rule stops
        // the trailing solve of this scene, whose solves end nearly level.
        scanlines_early_stop:
            sfmtool_core::reconstruction::bundle_adjust::ScanlinesEarlyStopOptions {
                enabled: true,
                gap_threshold: 0.0,
                count: 1,
            },
        ..sfmtool_core::BundleAdjustOptions::uniform(
            1,
            sfmtool_core::reconstruction::bundle_adjust::CameraRelease {
                image_radial_bspline: true,
                image_rolling_shutter: true,
                ..sfmtool_core::reconstruction::bundle_adjust::CameraRelease::HELD
            },
        )
    };
    let (_, report) = sfmtool_core::bundle_adjust(
        state.scene[0].recon(),
        &options,
        &sfmtool_core::progress::Progress::none(),
    )
    .expect("well posed");
    let stop = report.cameras[0]
        .scanlines_race
        .and_then(|race| race.stop)
        .expect("the trailing solve was stopped");
    let rows = crate::mcp::edit::image_adjustments_json(&report.cameras);
    let race = &rows[0]["scanlines_race"];
    assert_eq!(race["stopped_early"], true, "{race}");
    let wire = &race["stop"];
    assert_eq!(wire["stopped"], stop.stopped.as_str(), "{race}");
    assert_eq!(wire["round"], stop.round, "{race}");
    assert_eq!(wire["iteration"], stop.iteration, "{race}");
    assert_eq!(wire["gap"].as_f64(), Some(stop.gap), "{race}");
    assert_eq!(
        wire["winner_cost"].as_f64(),
        Some(stop.winner_cost),
        "{race}"
    );
    assert_ne!(
        rows[0]["rolling_shutter_scanlines"], wire["stopped"],
        "the stopped solve is not the one chosen"
    );
}

// ── save_point_patch ─────────────────────────────────────────────────────

/// A state holding [`crate::test_support::framed`] as a node read from
/// `dir/bull.sfmr`, selected.
fn framed_state(dir: &std::path::Path) -> (AppState, Viewer3D) {
    let mut state = AppState::new();
    state.append_node(SceneNode::from_path(
        &dir.join("bull.sfmr"),
        crate::test_support::framed(16),
    ));
    (state, Viewer3D::new())
}

/// `save_point_patch` writes a file the format's reader reads back as the
/// point asked for, by index and by `pt3d_` id, and leaves the node as it
/// was: no version, and not dirty.
#[test]
fn save_point_patch_writes_the_point_and_leaves_the_node() {
    let tmp = tempfile::tempdir().unwrap();
    let (mut state, mut viewer) = framed_state(tmp.path());
    let path = tmp.path().join("bull-point7.sfmr-patch.json");
    let serial = state.scene[0].history.current_version().serial.to_string();

    let reply = call(
        &mut state,
        &mut viewer,
        "save_point_patch",
        json!({
            "reconstruction_label": "bull",
            "point": 7,
            "path": path.display().to_string(),
        }),
    );
    assert_eq!(
        reply,
        json!({
            "reconstruction_label": "bull",
            "point": 7,
            "path": path.display().to_string(),
            "serial": serial,
        })
    );
    let data = sfmtool_sfmr_patch_format::read_sfmr_patch(&path).unwrap();
    let base = &state.scene[0].edited().base;
    assert_eq!(data.source.point_index, 7);
    let p = &base.point_set.points[7];
    assert_eq!(
        data.position_xyzw,
        [p.position.x, p.position.y, p.position.z, p.w]
    );
    let track: Vec<String> = base
        .track_image_indices(7)
        .unwrap()
        .into_iter()
        .map(|i| base.image_set.images[i].name.clone())
        .collect();
    let names: Vec<String> = data
        .observations
        .iter()
        .map(|o| o.image_name.clone())
        .collect();
    assert_eq!(names, track);
    assert_eq!(version_count(&state), 1);
    assert!(!state.is_dirty(state.scene[0].id));
    let (_, failed, text) = rows(&state).pop().unwrap();
    assert!(!failed);
    assert!(
        text.starts_with(&format!(
            "Saved point 7 of bull at {serial} as a patch file to "
        )),
        "{text}"
    );

    // A `pt3d_` id names the same kind of point, in its own reconstruction.
    let id = crate::point_ids::mint(&state.scene[0], 9).expect("a point id");
    let by_id = tmp.path().join("by-id.sfmr-patch.json");
    call(
        &mut state,
        &mut viewer,
        "save_point_patch",
        json!({
            "reconstruction_label": "bull",
            "point": id,
            "path": by_id.display().to_string(),
        }),
    );
    let data = sfmtool_sfmr_patch_format::read_sfmr_patch(&by_id).unwrap();
    assert_eq!(data.source.point_index, 9);
}

/// A point with no patch frame and a path in a directory that does not exist
/// are refused in `AppState`'s words, each with one failed `File` row and no
/// file; a call with no path is refused at the parse.
#[test]
fn save_point_patch_refusals_write_nothing() {
    let tmp = tempfile::tempdir().unwrap();
    let (mut state, mut viewer) = framed_state(tmp.path());

    let frameless = tmp.path().join("frameless.sfmr-patch.json");
    let error = refused_call(
        &mut state,
        &mut viewer,
        "save_point_patch",
        json!({
            "reconstruction_label": "bull",
            "point": crate::test_support::FRAMELESS_POINT,
            "path": frameless.display().to_string(),
        }),
    );
    assert!(
        error
            .0
            .starts_with("Cannot save point 2 of bull: Point 2 has no patch"),
        "{error}"
    );
    assert!(!frameless.exists());

    let nowhere = tmp.path().join("missing").join("p.sfmr-patch.json");
    let error = refused_call(
        &mut state,
        &mut viewer,
        "save_point_patch",
        json!({
            "reconstruction_label": "bull",
            "point": 5,
            "path": nowhere.display().to_string(),
        }),
    );
    assert!(
        error
            .0
            .starts_with("Cannot save point 5 of bull: Failed to write file '"),
        "{error}"
    );
    assert_eq!(
        error.0.matches(&nowhere.display().to_string()).count(),
        1,
        "{error}"
    );
    assert!(!nowhere.exists());

    let failed = failures(&state);
    assert_eq!(failed.len(), 2, "{:?}", rows(&state));
    let kinds: Vec<Kind> = state
        .action_log
        .entries()
        .filter(|entry| entry.failed)
        .map(|entry| entry.kind)
        .collect();
    assert_eq!(kinds, [Kind::File, Kind::File]);

    // No path is refused at the parse, before the state is asked: no file is
    // written anywhere and the Action Log gains no row.
    let logged = rows(&state).len();
    let error = refused_call(
        &mut state,
        &mut viewer,
        "save_point_patch",
        json!({ "reconstruction_label": "bull", "point": 5 }),
    );
    assert_eq!(error.0, "save_point_patch needs path.");
    assert_eq!(rows(&state).len(), logged);
    let written: Vec<_> = std::fs::read_dir(tmp.path())
        .unwrap()
        .map(|entry| entry.unwrap().file_name())
        .collect();
    assert!(written.is_empty(), "{written:?}");
}

// ── Add Images ──────────────────────────────────────────────────────────

/// `list_camera_image_candidates` lists what the Add Images dialog lists, with
/// the camera the rule chooses and how, and `add_camera_images` appends the
/// named photographs on a worker and comes back with the version.
#[test]
fn add_camera_images_appends_what_list_camera_image_candidates_lists() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let (mut state, id) = crate::add_images::tests::workspace_state(dir.path());
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1280, 720];
    state.window = Some(FakeWindow::default().info());

    let listed = call(
        &mut state,
        &mut viewer,
        "list_camera_image_candidates",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert_eq!(listed["image_directories"], json!(["frames"]), "{listed}");
    let rows = listed["candidates"].as_array().expect("candidates");
    let row = |name: &str| {
        rows.iter()
            .find(|row| row["image_name"] == name)
            .unwrap_or_else(|| panic!("{name} not in {listed}"))
    };
    assert_eq!(rows.len(), 4, "{listed}");
    let f9 = row("frames/f_9.jpg");
    assert_eq!(f9["camera_choice"], "sequence", "{f9}");
    assert_eq!(f9["sequence_image"], "frames/f_8.jpg", "{f9}");
    assert_eq!(f9["camera_intrinsics_index"], 0, "{f9}");
    assert_eq!(f9["width"], 32, "{f9}");
    assert_eq!(f9["refusal"], Value::Null, "{f9}");
    let big = row("frames/big.png");
    assert_eq!(big["camera_choice"], "no_camera_of_size", "{big}");
    assert_eq!(big["camera_intrinsics_index"], Value::Null, "{big}");
    let refusal = big["refusal"].as_str().expect("a refusal");
    assert!(refusal.starts_with("frames/big.png: no camera"), "{big}");

    let map = json!({
        "reconstruction_label": "run_a",
        "images": [{ "image_name": "frames/f_9.jpg" }],
    })
    .as_object()
    .cloned()
    .expect("an object");
    let command = tools::parse("add_camera_images", Some(&map)).expect("a well-formed call");
    let pending = match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        Outcome::Done(Err(e)) => panic!("expected a deferral, got refusal: {e}"),
        _ => panic!("the edit must defer"),
    };
    assert_eq!(pending.operation_name, "Add images");
    state.finish_background_tasks();
    let reply = match super::super::edit::background_reply(&state, &pending).expect("it finished") {
        Ok(ToolOutput::Json(value)) => value,
        Ok(ToolOutput::Png { .. }) => panic!("expected JSON, got an image"),
        Err(e) => panic!("expected success, got refusal: {e}"),
    };
    assert_eq!(reply["label"], json!("Added 1 image"), "{reply}");
    let images = &state.node(id).expect("loaded").recon().image_set.images;
    assert_eq!(images.len(), 9);
    assert!(!images[8].is_posed());
}

/// Both tools refuse a node that cannot take images in the greyed entry's
/// words, and the write refuses a call that names no image or an argument its
/// image objects do not have.
#[test]
fn add_camera_images_is_refused_as_the_entry_is() {
    let (mut state, mut viewer) = editable();
    let id = state.scene[0].id;
    let entry = state
        .add_images_refusal(id)
        .expect("run_a has no workspace");

    let error = refused_call(
        &mut state,
        &mut viewer,
        "add_camera_images",
        json!({ "reconstruction_label": "run_a", "images": [{ "image_name": "a.jpg" }] }),
    );
    assert!(error.0.contains(&entry), "{error}");
    let error = refused_call(
        &mut state,
        &mut viewer,
        "list_camera_image_candidates",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert_eq!(error.0, entry);
    assert!(state.running_tasks().next().is_none());
    assert_eq!(version_count(&state), 1);

    let error = refused_call(
        &mut state,
        &mut viewer,
        "add_camera_images",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert!(error.0.contains("needs images"), "{error}");
    let error = refused_call(
        &mut state,
        &mut viewer,
        "add_camera_images",
        json!({ "reconstruction_label": "run_a", "images": [{ "name": "a.jpg" }] }),
    );
    assert!(error.0.contains("name"), "{error}");
}

/// `sort_camera_images_by_name` puts the images in order as one version,
/// reports how many moved, and moves camera view to its photograph's new
/// index; asked again it is refused in the greyed entry's words and pushes
/// nothing.
#[test]
fn sort_camera_images_by_name_sorts_once_and_then_refuses() {
    let (mut state, mut viewer) = editable();
    let id = state.scene[0].id;
    let n = state.scene[0].recon().image_count() as u32;
    let order: Vec<u32> = (0..n).rev().collect();
    let reversed = state.scene[0]
        .recon()
        .subset_by_image_indices(&order, false)
        .unwrap();
    state.scene[0].history.push(
        sfmtool_core::EditedReconstruction::new(std::sync::Arc::new(reversed)),
        crate::document::PointMap::Removed(Vec::new()),
        "reversed",
    );
    let looked = crate::scene::ImageRef::new(id, 0);
    let name = state.scene[0].recon().image_set.images[0].name.clone();
    viewer
        .jump_to_camera_view(looked, &state.scene[0])
        .expect("the image is posed");
    let versions = version_count(&state);

    let reply = call(
        &mut state,
        &mut viewer,
        "sort_camera_images_by_name",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert_eq!(version_count(&state), versions + 1);
    assert_eq!(reply["changed"], json!(true), "{reply}");
    assert_eq!(reply["label"], json!("Sorted images by name"), "{reply}");
    let moved = reply["images_moved"].as_u64().expect("a count");
    // Reversed, every image moves but the middle one of an odd count.
    assert_eq!(moved, if n.is_multiple_of(2) { n } else { n - 1 } as u64);
    let report = reply["report"].as_str().expect("a report");
    assert!(report.starts_with("Sorted the "), "{report}");
    let new = viewer
        .camera_view
        .as_ref()
        .expect("still in camera view")
        .image;
    assert_eq!(new, crate::scene::ImageRef::new(id, n as usize - 1));
    assert_eq!(
        state.scene[0].recon().image_set.images[new.index()].name,
        name
    );

    let error = refused_call(
        &mut state,
        &mut viewer,
        "sort_camera_images_by_name",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert_eq!(error.0, "The images are already in the image name order.");
    assert_eq!(version_count(&state), versions + 1);
}
