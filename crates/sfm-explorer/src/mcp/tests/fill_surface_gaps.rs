// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `fill_surface_gaps` and `get_fill_surface_gaps_report` at the wire: what
//! the call parses to and what it refuses, the reply a landed run carries,
//! and the report read back, its fill-ins worst first, a page at a time, and
//! followed to the version at the cursor.
//!
//! What a run writes is the edit's tests'
//! (`state/edits/fill_surface_gaps/tests.rs`), whose fixtures these use.

use std::sync::Arc;

use super::super::fill_surface_gaps::{FillSurfaceGapsRequest, ReportPage};
use super::*;
use crate::state::edits::{filled_state, gap_state, mixed_report, FillSurfaceGapsRun};

fn viewer_for(state: &mut AppState) -> Viewer3D {
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1280, 720];
    state.window = Some(FakeWindow::default().info());
    viewer
}

fn parse(name: &str, args: Value) -> Result<Command, ToolError> {
    tools::parse(name, Some(&args.as_object().cloned().expect("an object")))
}

/// With the label alone every setting is the core default; each setting the
/// call states reaches the run's options under its own name; and a value of
/// the wrong type, a negative count, a count too large and an argument the
/// tool does not have are refused at the parse.
#[test]
fn fill_surface_gaps_parses_each_setting_it_states() {
    let command = parse(
        "fill_surface_gaps",
        json!({ "reconstruction_label": "demo" }),
    )
    .expect("a well-formed call");
    let Command::FillSurfaceGaps { request } = command else {
        panic!("parsed as another command");
    };
    assert_eq!(
        request,
        FillSurfaceGapsRequest {
            reconstruction_label: "demo".to_string(),
            ..Default::default()
        }
    );
    let defaults = sfmtool_core::bench::FillSurfaceGapsOptions::default();
    let options = request.options();
    assert_eq!(options.keypoint_sigma_px, defaults.keypoint_sigma_px);
    assert_eq!(options.max_fits, defaults.max_fits);

    let command = parse(
        "fill_surface_gaps",
        json!({
            "reconstruction_label": "demo",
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
        }),
    )
    .expect("a well-formed call");
    let Command::FillSurfaceGaps { request } = command else {
        panic!("parsed as another command");
    };
    let options = request.options();
    assert_eq!(
        (
            options.keypoint_sigma_px,
            options.noise_bar_sigmas,
            options.max_size_ratio,
            options.min_separation,
            options.max_separation,
            options.min_shared_share,
        ),
        (0.05, 2.5, 1.25, 1.75, 2.75, 0.625)
    );
    assert_eq!(
        (
            options.max_slope_difference,
            options.min_views,
            options.min_included_share,
            options.settled_half_extents,
            options.max_fits,
        ),
        (0.25, 4, 0.75, 0.125, 5)
    );

    for (args, words) in [
        (
            json!({ "reconstruction_label": "demo", "keypoint_sigma_px": "small" }),
            "wants keypoint_sigma_px to be a number",
        ),
        (
            json!({ "reconstruction_label": "demo", "min_views": -1 }),
            "wants min_views to be a whole number, zero or more",
        ),
        (
            json!({ "reconstruction_label": "demo", "max_fits": 4294967296u64 }),
            "wants max_fits to be at most 4294967295",
        ),
        (
            json!({ "reconstruction_label": "demo", "report": "fill-ins.json" }),
            "has no argument \"report\"",
        ),
        (json!({}), "needs reconstruction_label"),
    ] {
        let refused = parse("fill_surface_gaps", args.clone()).expect_err("refused");
        assert!(refused.to_string().contains(words), "{args}: {refused}");
    }
}

/// The run goes to a worker under the operation's name, and the reply it
/// comes back with is the version it made, the Action Log's sentence as
/// `report`, and the run's report as `fill_surface_gaps`, its fill-in under
/// the index a `select_point` takes.
#[test]
fn fill_surface_gaps_defers_and_comes_back_with_the_version_and_the_report() {
    let (mut state, _) = gap_state();
    let mut viewer = viewer_for(&mut state);
    let command = parse(
        "fill_surface_gaps",
        json!({ "reconstruction_label": "demo" }),
    )
    .expect("a well-formed call");
    let pending = match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        Outcome::Done(Err(e)) => panic!("expected a deferral, got refusal: {e}"),
        _ => panic!("the run must defer"),
    };
    assert_eq!(pending.operation_name, "Fill surface gaps");
    state.finish_background_tasks();

    let reply = match super::super::edit::background_reply(&state, &pending).expect("it finished") {
        Ok(ToolOutput::Json(value)) => value,
        Ok(ToolOutput::Png { .. }) => panic!("expected JSON, got an image"),
        Err(e) => panic!("expected success, got refusal: {e}"),
    };
    assert_eq!(state.scene[0].history.versions().len(), 2);
    assert_eq!(
        reply["label"],
        json!("Filled the surface gaps of demo"),
        "{reply}"
    );
    assert_eq!(reply["changed"], json!(true), "{reply}");
    let sentence = reply["report"].as_str().expect("the sentence");
    assert!(
        sentence.contains("1 fill-in written at 1 site"),
        "{sentence}"
    );
    let report = &reply["fill_surface_gaps"];
    assert_eq!(report["version"], reply["serial"], "{reply}");
    assert_eq!(report["accepted"], json!(1), "{reply}");
    assert_eq!(report["fill_ins"][0]["point"], json!(3), "{reply}");
    // The same object the read returns.
    let read = call(
        &mut state,
        &mut viewer,
        "get_fill_surface_gaps_report",
        json!({ "reconstruction_label": "demo" }),
    );
    assert_eq!(&read, report);
}

/// A second run over the first one's answer writes no fill-in: the reply says
/// `changed: false`, stands at the version the node was at, and still carries
/// the run's counts, with no version of its own.
#[test]
fn a_run_that_writes_nothing_replies_with_its_counts_and_no_version() {
    let (mut state, _) = filled_state();
    let mut viewer = viewer_for(&mut state);
    let at = state.scene[0].history.current_version().serial.to_string();
    let command = parse(
        "fill_surface_gaps",
        json!({ "reconstruction_label": "demo" }),
    )
    .expect("a well-formed call");
    let pending = match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        _ => panic!("the run must defer"),
    };
    state.finish_background_tasks();
    let reply = match super::super::edit::background_reply(&state, &pending).expect("it finished") {
        Ok(ToolOutput::Json(value)) => value,
        _ => panic!("expected JSON"),
    };
    assert_eq!(reply["changed"], json!(false), "{reply}");
    assert_eq!(reply["serial"], json!(at), "{reply}");
    let report = &reply["fill_surface_gaps"];
    assert_eq!(report["version"], Value::Null, "{reply}");
    assert_eq!(report["accepted"], json!(0), "{reply}");
    assert_eq!(report["refusals"]["covered"], json!(1), "{reply}");
    assert_eq!(report["fill_ins"], json!([]), "{reply}");
}

/// A node that holds no patch surfaces is refused at once, in the greyed menu
/// entry's words, and so is a setting the run does not take, in the core's;
/// nothing starts.
#[test]
fn fill_surface_gaps_is_refused_without_patch_surfaces_and_for_a_bad_setting() {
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

    let (mut state, _) = gap_state();
    let mut viewer = viewer_for(&mut state);
    let refusal = refused_call(
        &mut state,
        &mut viewer,
        "fill_surface_gaps",
        json!({ "reconstruction_label": "demo", "keypoint_sigma_px": 0.0 }),
    );
    assert!(
        refusal
            .to_string()
            .starts_with("Fill surface gaps of demo refused: keypoint_sigma_px is 0"),
        "{refusal}"
    );
    assert!(state.running_tasks().next().is_none());
    assert_eq!(state.scene[0].history.versions().len(), 1);
}

/// The report is refused before any run. After one it states the run's
/// counts and lists the fill-in with its neighbours and its agreement with
/// each, under the indexes of the version at the cursor: a neighbour deleted
/// since reads `null`, a fill-in deleted since is left out, and with the run
/// undone there is no report.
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
        args,
    );
    assert!(
        refusal.to_string().contains("No run of Fill Surface Gaps"),
        "{refusal}"
    );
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
    let serial = state.scene[0].history.current_version().serial;
    state.scene[0]
        .fill_surface_gaps_runs
        .push(Arc::new(FillSurfaceGapsRun {
            serial,
            report: mixed_report(),
            noise_bar_sigmas: 3.0,
        }));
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
