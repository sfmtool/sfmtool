// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `fill_surface_gaps` and `get_fill_surface_gaps_report` at the wire: what
//! the call parses to and what it refuses, the replies of landed runs,
//! and the report read back, its fill-ins worst first, a page at a time, and
//! followed to the version at the cursor.
//!
//! What a run writes is tested in `state/edits/run_op/tests/fill_surface_gaps.rs`,
//! whose fixtures these use.

use sfmtool_params::Values;

use super::super::fill_surface_gaps::ReportPage;
use super::*;
use crate::state::edits::{filled_state, gap_state, mixed_report, ConfiguredOp, OpRun};

fn viewer_for(state: &mut AppState) -> Viewer3D {
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1280, 720];
    state.window = Some(FakeWindow::default().info());
    viewer
}

fn parse(name: &str, args: Value) -> Result<Command, ToolError> {
    tools::parse(name, Some(&args.as_object().cloned().expect("an object")))
}

/// Each setting the call states reaches the op under its own name, and the rest
/// are core's defaults; a value of the wrong type, out of its range or refused by
/// the op's own check, and an argument the tool does not have, are refused at the
/// parse.
#[test]
fn fill_surface_gaps_parses_each_setting_it_states() {
    let run = |params: Value| Command::RunOp {
        reconstruction_label: "demo".to_string(),
        op: ConfiguredOp::new(&sfmtool_ops::FillSurfaceGaps, params).expect("taken"),
    };
    let settings = json!({
        "keypoint_sigma_px": 0.05,
        "noise_bar_sigmas": 2.5,
        "max_size_ratio": 1.25,
        "min_separation": 1.75,
        "max_separation": 2.75,
        "min_shared_share": 0.625,
        "max_slope_difference": 0.25,
        "min_views": 4,
        "min_included_share": 0.75,
        "settled_half_extents": 0.125,
        "max_fits": 5,
    });
    for params in [json!({}), settings] {
        let mut args = params.clone();
        args["reconstruction_label"] = json!("demo");
        let command = parse("fill_surface_gaps", args).expect("a well-formed call");
        assert_eq!(command, run(params));
    }

    for (args, words) in [
        (
            json!({ "reconstruction_label": "demo", "keypoint_sigma_px": "small" }),
            "keypoint_sigma_px",
        ),
        (
            json!({ "reconstruction_label": "demo", "min_views": 1 }),
            "min_views",
        ),
        (
            json!({ "reconstruction_label": "demo", "max_fits": 4294967296u64 }),
            "max_fits",
        ),
        (
            json!({ "reconstruction_label": "demo", "keypoint_sigma_px": 0.0 }),
            "keypoint_sigma_px is 0, and it must be",
        ),
        (
            json!({ "reconstruction_label": "demo", "report": "fill-ins.json" }),
            "report",
        ),
        (json!({}), "needs reconstruction_label"),
    ] {
        let refused = parse("fill_surface_gaps", args.clone()).expect_err("refused");
        assert!(refused.to_string().contains(words), "{args}: {refused}");
    }
}

/// Runs `fill_surface_gaps` at the defaults and gives the reply it lands with.
fn filled(state: &mut AppState, viewer: &mut Viewer3D) -> Value {
    let args = json!({ "reconstruction_label": "demo" });
    let command = parse("fill_surface_gaps", args).expect("a well-formed call");
    let pending = match agent(state, viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        Outcome::Done(Err(e)) => panic!("expected a deferral, got refusal: {e}"),
        _ => panic!("the run must defer"),
    };
    assert_eq!(pending.operation_name, "Fill surface gaps");
    state.finish_background_tasks();
    match super::super::edit::background_reply(state, &pending).expect("it finished") {
        Ok(ToolOutput::Json(value)) => value,
        Ok(ToolOutput::Png { .. }) => panic!("expected JSON, got an image"),
        Err(e) => panic!("expected success, got refusal: {e}"),
    }
}

/// The run goes to a worker under the operation's name, and its reply is the
/// version it made, the Action Log's sentence as `report` and its counts as
/// `values`, with the count of the sites and not the sites. A second run over
/// the first one's answer writes no fill-in, replies `changed: false` with a
/// version of its own, and leaves the first run's report the one that is read.
#[test]
fn fill_surface_gaps_comes_back_with_the_version_and_the_counts() {
    let (mut state, _) = gap_state();
    let mut viewer = viewer_for(&mut state);
    let first = filled(&mut state, &mut viewer);
    assert_eq!(state.scene[0].history.versions().len(), 2);
    assert_eq!(
        first["label"],
        json!("Filled the surface gaps of demo"),
        "{first}"
    );
    assert_eq!(first["changed"], json!(true), "{first}");
    let sentence = first["report"].as_str().expect("the sentence");
    assert!(
        sentence.contains("1 fill-in written at 1 site"),
        "{sentence}"
    );
    assert_eq!(first["values"]["accepted"], json!(1), "{first}");
    assert_eq!(first["values"]["sites"], json!({ "count": 1 }), "{first}");

    let second = filled(&mut state, &mut viewer);
    assert_eq!(state.scene[0].history.versions().len(), 3);
    assert_eq!(second["changed"], json!(false), "{second}");
    assert_ne!(second["serial"], first["serial"], "{second}");
    assert_eq!(second["values"]["accepted"], json!(0), "{second}");
    assert_eq!(second["values"]["refusals"]["covered"], json!(1));
    let report = call(
        &mut state,
        &mut viewer,
        "get_fill_surface_gaps_report",
        json!({ "reconstruction_label": "demo" }),
    );
    assert_eq!(report["version"], first["serial"], "{report}");
    assert_eq!(report["cursor"], second["serial"], "{report}");
    assert_eq!(report["fill_ins"][0]["point"], json!(3), "{report}");
}

/// A node that holds no patch surfaces is refused at once, in the greyed menu
/// entry's words, and nothing starts.
#[test]
fn fill_surface_gaps_is_refused_without_patch_surfaces() {
    let mut state = AppState::new();
    state.append_node(crate::scene_graph::tests::prunable_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    state.select_recon(id);
    let mut viewer = viewer_for(&mut state);
    let refusal = refused_call(
        &mut state,
        &mut viewer,
        "fill_surface_gaps",
        json!({ "reconstruction_label": "run_a" }),
    );
    assert!(
        refusal.to_string().contains(
            "Fill surface gaps of run_a refused: This reconstruction holds no patch surfaces."
        ),
        "{refusal}"
    );
    assert!(state.running_tasks().next().is_none());
    assert_eq!(state.scene[0].history.versions().len(), 1);
}

/// The report is refused before any run. After one it states the run's
/// counts and lists the fill-in with its neighbours and its agreement with
/// each, under the indexes of the version at the cursor: a neighbour deleted
/// since reads `null`, a fill-in deleted since is left out, and with the run
/// undone there is no report until it is redone.
#[test]
fn the_report_follows_the_fill_ins_to_the_version_at_the_cursor() {
    let (mut state, _) = gap_state();
    let mut viewer = viewer_for(&mut state);
    let args = json!({ "reconstruction_label": "demo" });
    let refusal = refused_call(
        &mut state,
        &mut viewer,
        "get_fill_surface_gaps_report",
        args.clone(),
    );
    assert!(
        refusal
            .to_string()
            .starts_with("No run of Fill Surface Gaps made the version demo is at"),
        "{refusal}"
    );
    assert!(
        refusal
            .to_string()
            .ends_with("it is not saved with the file."),
        "{refusal}"
    );

    let (mut state, id) = filled_state();
    let mut viewer = viewer_for(&mut state);
    let made = state.scene[0].history.current_version().serial.to_string();
    let report = call(
        &mut state,
        &mut viewer,
        "get_fill_surface_gaps_report",
        args.clone(),
    );
    assert_eq!(report["reconstruction_label"], json!("demo"));
    assert_eq!(report["version"], json!(made));
    assert_eq!(report["cursor"], json!(made));
    assert_eq!(report["noise_bar_sigmas"], json!(3.0));
    assert_eq!(
        (
            &report["candidate_pairs"],
            &report["sites"],
            &report["accepted"],
            &report["dropped"],
            &report["agreeing_with_both"],
            &report["fill_ins_at_cursor"],
        ),
        (
            &json!(1),
            &json!(1),
            &json!(1),
            &json!(0),
            &json!(1),
            &json!(1)
        ),
        "{report}"
    );
    assert_eq!(report["refusals"].as_object().expect("an object").len(), 8);
    assert_eq!(report["refusals"]["covered"], json!(0));
    assert_eq!(report["drops"].as_object().expect("an object").len(), 7);
    assert_eq!(report["drops"]["not_converged"], json!(0));
    assert!(report.get("dropped_sites").is_none(), "{report}");
    let fill_in = &report["fill_ins"][0];
    assert_eq!(fill_in["point"], json!(3), "{report}");
    assert_eq!(
        fill_in["point_id"],
        json!(crate::scene::point_id(&state.scene[0], 3))
    );
    assert_eq!(fill_in["neighbours"], json!([1, 2]));
    assert_eq!(fill_in["views"], json!(8), "{fill_in}");
    let z: Vec<f64> = fill_in["agreement"]
        .as_array()
        .expect("two sides")
        .iter()
        .map(|side| side["z"].as_f64().expect("the fill-in overlaps both"))
        .collect();
    assert_eq!(z.len(), 2);
    assert_eq!(
        fill_in["worst_abs_z"].as_f64().expect("a number"),
        z[0].abs().max(z[1].abs())
    );
    assert!(fill_in["agreement"][0]["texels"].as_u64().expect("a count") >= 8);

    // A neighbour deleted: the fill-in stays, and that neighbour is null.
    state
        .delete_point(PointRef::new(id, 1))
        .expect("a live point");
    let report = call(
        &mut state,
        &mut viewer,
        "get_fill_surface_gaps_report",
        args.clone(),
    );
    assert_eq!(report["version"], json!(made));
    assert_ne!(report["cursor"], json!(made));
    assert_eq!(report["fill_ins"][0]["point"], json!(3));
    assert_eq!(report["fill_ins"][0]["neighbours"], json!([null, 2]));

    // The fill-in deleted: the run's counts stand and the list is empty.
    state
        .delete_point(PointRef::new(id, 3))
        .expect("a live point");
    let report = call(
        &mut state,
        &mut viewer,
        "get_fill_surface_gaps_report",
        args.clone(),
    );
    assert_eq!(report["accepted"], json!(1));
    assert_eq!(report["fill_ins_at_cursor"], json!(0));
    assert_eq!(report["fill_ins"], json!([]));

    // Back before the run, no report describes the version.
    for _ in 0..3 {
        state.undo(id).expect("a version to take back");
    }
    assert_eq!(state.scene[0].point_count(), 3);
    let refusal = refused_call(
        &mut state,
        &mut viewer,
        "get_fill_surface_gaps_report",
        args.clone(),
    );
    assert!(
        refusal.to_string().contains("No run of Fill Surface Gaps"),
        "{refusal}"
    );

    state.redo(id).expect("the run to redo");
    let report = call(
        &mut state,
        &mut viewer,
        "get_fill_surface_gaps_report",
        args,
    );
    assert_eq!(report["version"], json!(made));
    assert_eq!(report["fill_ins"][0]["point"], json!(3), "{report}");
}

/// A bulk edit after the run closes up a deleted slot and so renumbers the
/// points behind it: the report gives the fill-in and its neighbours under
/// the indexes they have now, and the fill-in under the point ID it had.
#[test]
fn the_report_gives_the_indexes_a_later_bulk_edit_moved() {
    let (mut state, id) = filled_state();
    let mut viewer = viewer_for(&mut state);
    let made = state.scene[0].history.current_version().serial.to_string();
    let name = crate::scene::point_id(&state.scene[0], 3);
    let position = state.scene[0].recon().point_set.points[3].position;

    state
        .delete_point(PointRef::new(id, 0))
        .expect("a live point");
    state
        .start_retriangulate_all_points(id, crate::state::edits::RetriangulateFit::AllObservations)
        .expect("the fixture's points can be retriangulated");
    state.finish_background_tasks();
    assert_eq!(state.scene[0].point_count(), 3, "the fold closed the slot");
    assert!(state.scene[0].edited().deleted_points.is_empty());

    let report = call(
        &mut state,
        &mut viewer,
        "get_fill_surface_gaps_report",
        json!({ "reconstruction_label": "demo" }),
    );
    assert_eq!(report["version"], json!(made));
    assert_eq!(report["fill_ins_at_cursor"], json!(1));
    let fill_in = &report["fill_ins"][0];
    assert_eq!(fill_in["point"], json!(2), "{report}");
    assert_eq!(fill_in["point_id"], json!(name));
    assert_eq!(fill_in["neighbours"], json!([0, 1]));
    let now = state.scene[0].recon().point_set.points[2].position;
    assert!((now - position).norm() < 1e-3, "{now} is not {position}");
}

/// Over a report of four fill-ins and three dropped sites: the fill-ins come
/// worst first, the one with no agreement last and its `worst_abs_z` null;
/// `offset` and `limit` take a page of that order; and `include_dropped`
/// lists the dropped sites, in site order, with each one's reason.
#[test]
fn the_report_lists_the_fill_ins_worst_first_a_page_at_a_time() {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(SfmrReconstruction::demo(16)));
    let mut viewer = viewer_for(&mut state);
    let run = OpRun::new(&sfmtool_ops::FillSurfaceGaps, mixed_report(3.0).to_value());
    let history = &mut state.scene[0].history;
    history.push_op_run(None, run, "a run of fill_surface_gaps");
    let points = |report: &Value| -> Vec<u64> {
        report["fill_ins"]
            .as_array()
            .expect("a list")
            .iter()
            .map(|fill_in| fill_in["point"].as_u64().expect("an index"))
            .collect()
    };

    let report = call(
        &mut state,
        &mut viewer,
        "get_fill_surface_gaps_report",
        json!({ "reconstruction_label": "demo" }),
    );
    assert_eq!(points(&report), [11, 13, 10, 12]);
    assert_eq!(
        (&report["offset"], &report["limit"]),
        (&json!(0), &json!(50))
    );
    assert_eq!(
        (
            &report["points_at_infinity"],
            &report["unmeasured_points"],
            &report["candidate_pairs"],
            &report["sites"],
            &report["accepted"],
            &report["dropped"],
            &report["agreeing_with_both"],
            &report["fill_ins_at_cursor"],
        ),
        (
            &json!(2),
            &json!(1),
            &json!(16),
            &json!(7),
            &json!(4),
            &json!(3),
            &json!(1),
            &json!(4)
        ),
        "{report}"
    );
    assert_eq!(
        report["refusals"],
        json!({
            "dissimilar_size": 0, "too_close": 5, "too_few_shared_images": 0,
            "too_few_edge_texels": 0, "depth_edge": 3, "crease": 1, "covered": 0,
            "next_to_site": 0,
        })
    );
    assert_eq!(
        report["drops"],
        json!({
            "step": 0, "no_finite_position": 0, "not_converged": 2, "too_few_views": 1,
            "not_localizable": 0, "mask_too_small": 0, "moved_off_site": 0,
        })
    );
    let worst = &report["fill_ins"][0];
    assert_eq!(worst["neighbours"], json!([2, 3]));
    assert_eq!(worst["worst_abs_z"], json!(4.3));
    assert_eq!(worst["agreement"][0]["z"], json!(-4.3));
    assert_eq!(worst["agreement"][1]["z"], json!(0.2));
    assert_eq!(worst["gap_px"], json!(0.1));
    assert_eq!(report["fill_ins"][1]["agreement"][0], Value::Null);
    assert_eq!(report["fill_ins"][3]["worst_abs_z"], Value::Null);

    let page = call(
        &mut state,
        &mut viewer,
        "get_fill_surface_gaps_report",
        json!({ "reconstruction_label": "demo", "offset": 1, "limit": 2, "include_dropped": true }),
    );
    assert_eq!(points(&page), [13, 10]);
    assert_eq!(page["fill_ins_at_cursor"], json!(4));
    let dropped = page["dropped_sites"].as_array().expect("the dropped sites");
    assert_eq!(dropped.len(), 2, "limit caps the dropped sites too");
    assert_eq!(dropped[0]["neighbours"], json!([1, 2]));
    assert_eq!(dropped[0]["outcome"], json!("not_converged"));
    assert_eq!(dropped[1]["outcome"], json!("too_few_views"));
    assert_eq!(
        dropped[1]["reason"],
        json!("2 observations are in, and 3 are needed")
    );

    // The parse: the page's defaults, the cap, and what it refuses.
    let command = parse(
        "get_fill_surface_gaps_report",
        json!({ "reconstruction_label": "demo", "limit": 9999 }),
    )
    .expect("a well-formed call");
    assert_eq!(
        command,
        Command::GetFillSurfaceGapsReport {
            reconstruction_label: "demo".to_string(),
            page: ReportPage {
                offset: 0,
                limit: 500,
                include_dropped: false,
            },
        }
    );
    let refused = parse(
        "get_fill_surface_gaps_report",
        json!({ "reconstruction_label": "demo", "limit": 0 }),
    )
    .expect_err("limit has a minimum");
    assert!(
        refused.to_string().contains("wants limit to be 1 or more"),
        "{refused}"
    );
}
