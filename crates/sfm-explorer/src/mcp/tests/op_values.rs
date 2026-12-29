// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `get_op_values`: the values of the run that made a version, the records of
//! the points, images and cameras asked about under the indexes the call gives
//! them, and the refusals. What a run keeps with its version is tested in
//! `state/edits/run_op/`.

use super::*;
use crate::document::{PointMap, HISTORY_BUDGET_BYTES};
use crate::mcp::CameraImageSel;
use crate::normal_step::NormalStep;
use crate::scene::{PointRef, ReconId};
use crate::state::edits::{expand_state, ConfiguredOp};
use sfmtool_params::ElementType;

/// A node with four versions: as loaded, the expansion of six points, the
/// deletion of point 0, and a refinement of the normals, which renumbers the
/// points left.
fn expanded_and_refined() -> (AppState, Viewer3D, ReconId) {
    let (mut state, id, _) = expand_state();
    let expand = ConfiguredOp::at_defaults(&sfmtool_ops::ExpandAllTrackViews);
    state.start_op(id, &expand).expect("it can run");
    state.finish_background_tasks();
    state.delete_point(PointRef::new(id, 0)).expect("a point");
    let refine = NormalStep::grown_plane().refine_all().expect("taken");
    state.start_op(id, &refine).expect("it can run");
    state.finish_background_tasks();
    let history = &state.scene[0].history;
    assert_eq!(history.versions().len(), 4);
    assert_eq!(history.current().base.point_count(), 5);
    (state, Viewer3D::new(), id)
}

/// The serial of the version at `at`, as the wire spells it.
fn serial(state: &AppState, at: usize) -> String {
    state.scene[0].history.versions()[at].serial.to_string()
}

fn values(state: &mut AppState, viewer: &mut Viewer3D, mut arguments: Value) -> Value {
    arguments["reconstruction_label"] = json!("demo");
    call(state, viewer, "get_op_values", arguments)
}

/// Without a serial the run is the newest one's; with one, the run that made
/// that version, where a bare index is followed back from the version at the
/// cursor and an id is found in the run's version, though the point has been
/// deleted since.
#[test]
fn a_run_s_records_are_read_under_the_indexes_of_the_version_it_made() {
    let (mut state, mut viewer, id) = expanded_and_refined();
    let run = |state: &AppState, at: usize, index: u32| {
        let run = state.scene[0].history.versions()[at].op_run.as_ref();
        Value::Object(
            run.expect("a run")
                .records_of(ElementType::Point, index)
                .expect("held"),
        )
    };

    let newest = values(&mut state, &mut viewer, json!({ "points": [3] }));
    assert_eq!(newest["serial"], json!(serial(&state, 3)));
    assert_eq!(newest["op"], json!("refine_all_normals"));
    assert_eq!(newest["values"]["points"], json!({ "count": 5 }));
    assert_eq!(newest["points"][0]["index"], json!(3));
    assert_eq!(newest["points"][0]["records"], run(&state, 3, 3));

    // The id of the deleted point, as the expansion's version names it.
    state.undo(id).expect("the refinement to take back");
    state.undo(id).expect("the deletion to take back");
    let deleted = crate::point_ids::mint(&state.scene[0], 0).expect("a base point");
    state.redo(id).expect("the deletion");
    state.redo(id).expect("the refinement");

    let asked = json!({ "serial": serial(&state, 1), "points": [3, deleted] });
    let first = values(&mut state, &mut viewer, asked);
    assert_eq!(first["serial"], json!(serial(&state, 1)));
    assert_eq!(first["cursor"], json!(serial(&state, 3)));
    assert_eq!(first["op"], json!("expand_all_track_views"));
    assert_eq!(first["label"], json!("Expanded the track views of demo"));
    let points = first["points"].as_array().expect("a list");
    assert_eq!(points.len(), 2);
    assert_eq!(points[0]["point"], json!(3));
    assert_eq!(points[0]["index"], json!(4), "{first}");
    assert_eq!(points[0]["records"], run(&state, 1, 4));
    assert!(points[0]["records"]["points"]["outcome"].is_object());
    assert_eq!(points[1]["point"], json!(deleted));
    assert_eq!(points[1]["index"], json!(0), "{first}");
    assert_eq!(points[1]["records"], run(&state, 1, 0));

    // In the version the refinement made, that point is no more.
    let gone = values(&mut state, &mut viewer, json!({ "points": [deleted, 9] }));
    for entry in gone["points"].as_array().expect("a list") {
        assert_eq!(entry["index"], Value::Null, "{gone}");
        assert_eq!(entry["records"], Value::Null, "{gone}");
    }
    let why = gone["points"][0]["refused"].as_str().expect("a reason");
    assert!(why.contains("names is not in Refined the normals"), "{why}");
    let why = gone["points"][1]["refused"].as_str().expect("a reason");
    let none = format!("no point 9 at {}", serial(&state, 3));
    assert!(why.contains(&none), "{why}");
}

/// A version no run made is refused with the ones a run did, and so is a node
/// that has none.
#[test]
fn a_version_no_run_made_is_refused_with_the_ones_a_run_did() {
    let (mut state, mut viewer, _) = expanded_and_refined();
    let [loaded, first, deletion, second] = [0, 1, 2, 3].map(|at| serial(&state, at));
    for by_no_run in [loaded, deletion] {
        let arguments = json!({ "reconstruction_label": "demo", "serial": by_no_run });
        let refused = refused_call(&mut state, &mut viewer, "get_op_values", arguments);
        let starts = format!("{by_no_run} of demo was not made");
        assert!(refused.0.starts_with(&starts), "{refused}");
        let ends = format!("{first}, {second} were.");
        assert!(refused.0.ends_with(&ends), "{refused}");
    }

    let (mut state, _, _) = expand_state();
    let arguments = json!({ "reconstruction_label": "demo" });
    let refused = refused_call(&mut state, &mut viewer, "get_op_values", arguments);
    assert!(refused.0.contains("No version of demo"), "{refused}");
}

/// Of a version the budget has released, the values of the whole run are still
/// given, and a call that names points is refused.
#[test]
fn a_released_version_s_run_has_its_values_and_no_records() {
    let (mut state, mut viewer, _) = expanded_and_refined();
    let expansion = serial(&state, 1);
    let asked = json!({ "serial": expansion });
    let before = values(&mut state, &mut viewer, asked.clone());
    assert_eq!(before["points"], json!([]));

    let history = &mut state.scene[0].history;
    for version in history.versions_mut_for_test() {
        version.unshared_bytes = HISTORY_BUDGET_BYTES;
    }
    let next = history.current().clone();
    history.push(next, PointMap::Removed(Vec::new()), "An edit");
    assert!(history.versions()[1].value.is_none());

    let after = values(&mut state, &mut viewer, asked);
    assert_eq!(after["values"], before["values"]);
    let arguments = json!({ "reconstruction_label": "demo", "serial": expansion, "points": [0] });
    let refused = refused_call(&mut state, &mut viewer, "get_op_values", arguments);
    assert!(
        refused.0.contains(&format!("released {expansion}")),
        "{refused}"
    );
}

/// The records of a value per image are read for an image named or given by its
/// index at the cursor, which is found in the run's version by its name though a
/// later deletion moved it, and those of a value per camera by the camera's index
/// in the run's version. One that is not there is answered with why.
#[test]
fn a_run_s_records_are_read_per_image_and_per_camera() {
    use crate::state::edits::colour_model_tests::{colour_state, the_calibration};
    let (mut state, id) = colour_state();
    state.start_op(id, &the_calibration()).expect("it can run");
    state.finish_background_tasks();
    let names: Vec<String> = (state.scene[0].recon().image_set.images.iter())
        .map(|image| image.name.clone())
        .collect();
    let removed = crate::scene::ImageRef::new(id, 1);
    state.delete_image(removed).expect("an image");
    let records = |state: &AppState, element: ElementType, index: u32| {
        let run = state.scene[0].history.versions()[1].op_run.as_ref();
        let records = run.expect("a run").records_of(element, index);
        Value::Object(records.expect("held"))
    };
    let mut viewer = Viewer3D::new();
    let asked = json!({
        "camera_images": [1, names[1], 9, "none.jpg"],
        "camera_intrinsics_indexes": [0, 7],
    });
    let reply = values(&mut state, &mut viewer, asked);
    assert_eq!(reply["op"], json!("calibrate_colour_model"));
    assert_eq!(reply["points"], json!([]));

    let images = reply["camera_images"].as_array().expect("a list");
    assert_eq!(images.len(), 4);
    // The image at 1 now was at 2 when the run made its version.
    for (entry, index) in [(&images[0], 2), (&images[1], 1)] {
        assert_eq!(entry["index"], json!(index), "{reply}");
        assert_eq!(entry["records"], records(&state, ElementType::Image, index));
        assert_eq!(entry["refused"], Value::Null);
    }
    assert_eq!(images[1]["camera_image"], json!(names[1]));
    let per_image: Vec<&String> = images[0]["records"].as_object().unwrap().keys().collect();
    assert_eq!(per_image.len(), 3, "{reply}");
    let used = &images[0]["records"]["image_observation_counts"]["value"];
    assert!(used.as_u64().expect("a count") > 0, "{reply}");
    for (entry, says) in [(&images[2], "9"), (&images[3], "none.jpg")] {
        assert_eq!(entry["index"], Value::Null, "{reply}");
        assert_eq!(entry["records"], Value::Null, "{reply}");
        let why = entry["refused"].as_str().expect("a reason");
        assert!(why.contains(says), "{why}");
    }

    let cameras = reply["camera_intrinsics"].as_array().expect("a list");
    assert_eq!(
        cameras[0]["records"],
        records(&state, ElementType::Camera, 0)
    );
    let f = &cameras[0]["records"]["camera_vignetting_f_values"]["value"];
    assert!(f.is_number(), "{reply}");
    let why = cameras[1]["refused"].as_str().expect("a reason");
    assert!(why.contains("index 7 is out of range"), "{why}");
}

/// Images are indexes and names, cameras indexes, and each list holds at most a
/// page.
#[test]
fn images_are_indexes_and_names_and_cameras_indexes() {
    let parse = |key: &str, asked: Value| {
        let arguments = json!({ "reconstruction_label": "demo", key: asked });
        tools::parse("get_op_values", arguments.as_object())
    };
    let taken = parse("camera_images", json!([4, "a.jpg"])).expect("taken");
    let Command::GetOpValues { asked, .. } = taken else {
        panic!("parsed as another command");
    };
    let expected = [
        CameraImageSel::Index(4),
        CameraImageSel::Name("a.jpg".into()),
    ];
    assert_eq!(asked.camera_images, expected);
    let taken = parse("camera_intrinsics_indexes", json!([1, 0])).expect("taken");
    let Command::GetOpValues { asked, .. } = taken else {
        panic!("parsed as another command");
    };
    assert_eq!(asked.camera_intrinsics_indexes, [1, 0]);
    let many = vec![0; super::super::read::MAX_LIMIT + 1];
    for key in ["camera_images", "camera_intrinsics_indexes"] {
        for wrong in [json!([-1]), json!(3), json!([{ "index": 3 }]), json!(many)] {
            let refused = parse(key, wrong).expect_err("not a list of them");
            assert!(refused.0.contains(key), "{refused}");
        }
    }
    let refused = parse("camera_intrinsics_indexes", json!(["OPENCV"])).expect_err("not an index");
    assert!(refused.0.contains("camera_intrinsics_indexes"), "{refused}");
}

/// `points` takes indexes and ids, at most a page of them.
#[test]
fn points_are_indexes_and_ids_and_at_most_a_page() {
    let parse = |points: Value| {
        let arguments = json!({ "reconstruction_label": "demo", "points": points });
        tools::parse("get_op_values", arguments.as_object())
    };
    let taken = parse(json!([4, "pt3d_0123abcd_7"])).expect("taken");
    let Command::GetOpValues { asked, .. } = taken else {
        panic!("parsed as another command");
    };
    assert_eq!(asked.points.len(), 2);
    let many = vec![0; super::super::read::MAX_LIMIT + 1];
    for wrong in [json!([-1]), json!(3), json!([{ "point": 3 }]), json!(many)] {
        let refused = parse(wrong).expect_err("not a list of points");
        assert!(refused.0.contains("points"), "{refused}");
    }
}
