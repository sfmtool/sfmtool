// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `get_colour_residuals`: a page of the views' colour residuals with the
//! panel's histograms, answered in the frame from the cache and on landing
//! where it has none; and `find_points`' column of them.

use super::super::edit::background_reply;
use super::super::find_points::shortest;
use super::super::{BackgroundReply, Deferred};
use super::find_points::answered;
use super::*;
use crate::scene::PointRef;
use crate::state::edits::colour_model_tests::{
    calibrated_demo, colour_state, colour_state_of, with_images_not_calibrated,
};

/// Apply one call as the agent.
fn ask(state: &mut AppState, arguments: Value) -> Outcome {
    let map = arguments.as_object().expect("an object");
    let command = tools::parse("get_colour_residuals", Some(map)).expect("a well-formed call");
    agent(state, &mut Viewer3D::new(), command)
}

/// The run a call that found nothing cached waits for.
#[track_caller]
fn deferred(outcome: Outcome) -> BackgroundReply {
    match outcome {
        Outcome::Deferred(Deferred::Background(pending)) => pending,
        Outcome::Done(Err(error)) => panic!("refused: {error}"),
        _ => panic!("a call with nothing cached must wait"),
    }
}

/// The reply of a call the cache answers in the frame.
#[track_caller]
fn cached(state: &mut AppState, arguments: Value) -> Value {
    match ask(state, arguments) {
        Outcome::Done(Ok(ToolOutput::Json(value))) => value,
        _ => panic!("the cache holds the answer"),
    }
}

#[test]
fn a_call_with_nothing_cached_starts_the_run_and_answers_when_it_lands() {
    let recon = with_images_not_calibrated(calibrated_demo(), &[2]);
    let (mut state, id) = colour_state_of(recon);
    let pending = deferred(ask(&mut state, json!({ "limit": 3 })));
    assert_eq!(pending.operation_name, "Compute colour residuals");
    // A second call waits for the same run.
    let second = deferred(ask(&mut state, json!({ "offset": 1, "limit": 1 })));
    assert_eq!(second.operation_id, pending.operation_id);
    state.finish_background_tasks();
    let landed =
        |state: &AppState, pending: &BackgroundReply| match background_reply(state, pending)
            .expect("it landed")
        {
            Ok(ToolOutput::Json(value)) => value,
            _ => panic!("expected JSON"),
        };
    let reply = landed(&state, &pending);

    let held = state.colour_residuals(id).expect("cached");
    let total = held.views().len();
    let mut without = std::collections::BTreeMap::new();
    for reason in held.views().iter().filter_map(|v| v.residual.err()) {
        *without.entry(reason.name()).or_insert(0) += 1;
    }
    let of_image_2 = held.views().iter().filter(|v| v.image == 2).count();
    assert_eq!(without["image_not_calibrated"], of_image_2);
    assert_eq!(reply["reconstruction_label"], "demo");
    assert_eq!(reply["total"], total);
    assert_eq!(
        reply["with_residual"],
        total - without.values().sum::<usize>()
    );
    assert_eq!(reply["without_residual"], json!(without));
    for (key, shown) in [("level_stops", &held.level), ("chroma_stops", &held.chroma)] {
        let shown = shown.as_ref().expect("views with a residual");
        assert_eq!(
            reply["histograms"][key],
            json!({ "mean": shown.mean, "edges": shown.edges, "counts": shown.counts() }),
            "{key}"
        );
    }
    let node = state.node(id).unwrap();
    let rows: Vec<Value> = (held.views()[..3].iter())
        .map(|view| {
            let residual = view.residual.ok();
            json!({
                "point_index": view.point,
                "point_id": crate::scene::point_id(node, view.point as usize),
                "camera_image_index": view.image,
                "camera_image_name": node.recon().image_set.images[view.image as usize].name,
                "colour_residual": residual.map(|r| json!({
                    "level_stops": shortest(r.level_stops),
                    "level_uncertainty_stops": shortest(r.level_uncertainty_stops),
                    "chroma_stops": shortest(r.chroma_stops),
                    "chroma_uncertainty_stops": shortest(r.chroma_uncertainty_stops),
                    "stops_rgb": r.stops_rgb.map(shortest),
                })),
                "view_count": residual.map(|r| r.view_count),
                "read_texels": residual.map(|r| r.read_texels),
                "no_residual_reason": view.residual.err().map(|reason| reason.name()),
            })
        })
        .collect();
    assert_eq!(reply["views"], json!(rows));
    // The page has a view with a residual and two with none, each for its own
    // reason.
    let reasons = [0, 1, 2].map(|k| rows[k]["no_residual_reason"].clone());
    assert_eq!(
        reasons,
        [
            json!("image_not_calibrated"),
            json!("too_few_calibrated_views"),
            Value::Null
        ]
    );
    assert!(rows[2]["colour_residual"].is_object());

    let reply = landed(&state, &second);
    assert_eq!(
        (&reply["offset"], &reply["views"]),
        (&json!(1), &json!([rows[1]]))
    );
}

/// The cached answer is paged, and an offset past the end is an empty page
/// with the histograms still in it.
#[test]
fn the_pages_are_slices_of_one_order() {
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    state.start_colour_residuals(id).unwrap();
    state.finish_background_tasks();
    let total = state.colour_residuals(id).unwrap().views().len();
    assert!(total > 500, "{total}");
    let views = |reply: &Value| reply["views"].as_array().expect("a list").clone();
    let all = views(&cached(&mut state, json!({ "limit": 5000 })));
    assert_eq!(all.len(), 500, "the most a page holds");
    assert_eq!(views(&cached(&mut state, json!({}))), all[..50]);
    let page = cached(&mut state, json!({ "offset": 7, "limit": 5 }));
    assert_eq!(views(&page), all[7..12]);
    assert_eq!(page["offset"], 7);
    let entry = state.action_log.entries().last().expect("a row");
    assert_eq!(entry.text, "get_colour_residuals demo 7..12");
    let last = cached(&mut state, json!({ "offset": total - 2, "limit": 5 }));
    let held = state.colour_residuals(id).unwrap().views();
    let indexes = |field: &str| -> Vec<Value> {
        (views(&last).iter())
            .map(|view| view[field].clone())
            .collect()
    };
    let end = &held[total - 2..];
    assert_eq!(
        indexes("point_index"),
        [json!(end[0].point), json!(end[1].point)]
    );
    assert_eq!(
        indexes("camera_image_index"),
        [json!(end[0].image), json!(end[1].image)]
    );
    let past = cached(&mut state, json!({ "offset": u64::MAX }));
    assert_eq!(past["views"], json!([]));
    assert_eq!(past["histograms"], page["histograms"]);
}

#[test]
fn a_call_that_cannot_be_answered_is_refused() {
    for (arguments, named) in [
        (json!({ "limit": 0 }), "limit"),
        (json!({ "offset": -1 }), "offset"),
        (json!({ "offset": "3" }), "offset"),
        (json!({ "reconstruction_label": 3 }), "reconstruction_label"),
        (json!({ "point": 3 }), "point"),
    ] {
        let error = tools::parse("get_colour_residuals", arguments.as_object());
        let error = error.expect_err("a bad argument").0;
        assert!(error.contains(named), "{named}: {error}");
    }
    let refused = |state: &mut AppState, arguments| match ask(state, arguments) {
        Outcome::Done(Err(error)) => error.0,
        _ => panic!("expected a refusal"),
    };
    let (mut state, _) = colour_state();
    let error = refused(&mut state, json!({}));
    assert!(error.contains("no image is calibrated"), "{error}");
    assert_eq!(state.running_tasks().count(), 0);
    let error = refused(&mut state, json!({ "reconstruction_label": "other" }));
    assert!(error.contains("other"), "{error}");
}

/// A version that moved while the run was under way refuses the call, and the
/// answer stays for the version it is of. A cancelled run refuses it too.
#[test]
fn a_call_whose_version_moved_or_whose_run_was_cancelled_is_refused() {
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    let refused =
        |state: &AppState, pending: &BackgroundReply| match background_reply(state, pending)
            .expect("it landed")
        {
            Err(error) => error.0,
            Ok(_) => panic!("expected a refusal"),
        };
    let pending = deferred(ask(&mut state, json!({})));
    state.cancel_background_task(pending.operation_id);
    state.finish_background_tasks();
    let error = refused(&state, &pending);
    assert!(error.ends_with("cancelled"), "{error}");

    let pending = deferred(ask(&mut state, json!({})));
    state.delete_point(PointRef::new(id, 1)).unwrap();
    state.finish_background_tasks();
    let error = refused(&state, &pending);
    assert_eq!(
        error,
        "demo changed before its colour residuals could be read back; call \
         get_colour_residuals again."
    );
    state.undo(id).unwrap();
    cached(&mut state, json!({}));
}

/// A `find_points` call that names the residuals' column, to bound, to sort by
/// or to return, is refused until `get_colour_residuals` has computed them for
/// the version at the cursor, and queues nothing; any other call is answered.
/// Then the column is answered from them, with the track table cached or not.
#[test]
fn find_points_reads_the_residuals_column_once_they_are_computed() {
    const COLUMN: &str = "max_colour_residual_level_stops";
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    let mut viewer = Viewer3D::new();
    let refused = |state: &mut AppState| {
        for arguments in [
            json!({ "bounds": [{ "column": COLUMN, "min": 0 }] }),
            json!({ "order_by": { "column": COLUMN } }),
            json!({ "columns": ["track_length", COLUMN] }),
        ] {
            let command = tools::parse("find_points", arguments.as_object()).unwrap();
            match agent(state, &mut Viewer3D::new(), command) {
                Outcome::Done(Err(error)) => assert_eq!(
                    error.0,
                    "find_points reads the column max_colour_residual_level_stops from the \
                     colour residuals of demo, which are not computed for the version at the \
                     cursor: call get_colour_residuals, which computes them, then call \
                     find_points again."
                ),
                _ => panic!("expected a refusal: {arguments}"),
            }
        }
        assert_eq!(state.running_tasks().count(), 0);
    };
    refused(&mut state);

    // Computed with no table cached: Find points makes one for the column.
    deferred(ask(&mut state, json!({})));
    state.finish_background_tasks();
    assert!(state.track_table(id).is_none());
    let query = json!({
        "bounds": [{ "column": COLUMN, "min": 0 }],
        "order_by": { "column": COLUMN, "descending": true },
        "columns": [COLUMN],
        "limit": 500,
    });
    let reply = answered(&mut state, &mut viewer, query.clone());
    let mut expected = std::collections::BTreeMap::new();
    for view in state.colour_residuals(id).unwrap().views() {
        if let Ok(residual) = view.residual {
            let largest = expected.entry(view.point).or_insert(0.0_f32);
            *largest = largest.max(residual.level_stops.abs());
        }
    }
    let mut expected: Vec<(u32, f32)> = expected.into_iter().collect();
    expected.sort_by(|a, b| b.1.total_cmp(&a.1));
    assert_eq!(reply["matched"], expected.len(), "{reply}");
    let rows: Vec<(Value, Value)> = (reply["points"].as_array().unwrap().iter())
        .map(|row| (row["index"].clone(), row[COLUMN].clone()))
        .collect();
    let expected: Vec<(Value, Value)> = (expected.iter().take(500))
        .map(|&(point, largest)| (json!(point), json!(shortest(largest))))
        .collect();
    assert_eq!(rows, expected);

    // An edit moves the version, whose residuals are not computed; a call that
    // does not name the column is not refused.
    state.delete_point(PointRef::new(id, 1)).unwrap();
    refused(&mut state);
    let length = json!({ "columns": ["track_length"] });
    let reply = answered(&mut state, &mut viewer, length);
    assert_eq!(reply["matched"], calibrated_demo().point_count() - 1);
    refused(&mut state);

    // Computed with a table cached, the call answers in the frame.
    deferred(ask(&mut state, json!({})));
    state.finish_background_tasks();
    let command = tools::parse("find_points", query.as_object()).unwrap();
    match agent(&mut state, &mut viewer, command) {
        Outcome::Done(Ok(ToolOutput::Json(reply))) => {
            let points = reply["points"].as_array().unwrap();
            assert!(!points.is_empty() && points.iter().all(|point| point["index"] != 1));
        }
        _ => panic!("the table holds the column"),
    }

    // A reconstruction that has no residuals cannot supply the column.
    let (mut state, _) = colour_state();
    let command = tools::parse("find_points", query.as_object()).unwrap();
    match agent(&mut state, &mut viewer, command) {
        Outcome::Done(Err(error)) => assert!(
            error
                .0
                .starts_with("demo cannot supply the column max_colour_residual_level_stops:"),
            "{error}"
        ),
        _ => panic!("expected a refusal"),
    }
}
