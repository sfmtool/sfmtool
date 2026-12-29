// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;

// ── get_scene ───────────────────────────────────────────────────────────

#[test]
fn get_scene_reports_both_reconstructions_by_label() {
    let (mut state, mut viewer) = two_reconstructions();
    let scene = ok(&mut state, &mut viewer, Command::GetScene);

    let labels: Vec<&str> = scene["scene"]
        .as_array()
        .expect("scene is an array")
        .iter()
        .map(|node| node["label"].as_str().expect("a label"))
        .collect();
    assert_eq!(labels, ["alpha", "beta"]);
    assert_eq!(scene["selection"]["reconstruction_label"], "alpha");
    assert_eq!(scene["solo"], Value::Null);
    assert_eq!(scene["scene"][0]["counts"]["camera_images"], 8);
    assert_eq!(scene["scene"][0]["counts"]["camera_intrinsics"], 2);
    assert_eq!(scene["scene"][0]["display"]["drawn"], true);
}

/// The view block's six stored fields are what `set_view`'s exact form takes
/// back, so a view read out of `get_scene` has to restore the same view.
#[test]
fn the_view_block_round_trips_through_set_view() {
    let (mut state, mut viewer) = two_reconstructions();
    call(
        &mut state,
        &mut viewer,
        "set_view",
        json!({ "position": [2.0, -3.0, 1.0], "target": [0.0, 0.0, 0.0] }),
    );
    let before = ok(&mut state, &mut viewer, Command::GetScene)["view"].clone();

    // Move somewhere else entirely, then restore from what was read.
    call(
        &mut state,
        &mut viewer,
        "set_view",
        json!({ "position": [-9.0, 4.0, 7.0], "target": [1.0, 1.0, 1.0] }),
    );
    call(
        &mut state,
        &mut viewer,
        "set_view",
        json!({
            "position": before["position"],
            "quaternion_wxyz": before["quaternion_wxyz"],
            "target_distance": before["target_distance"],
            "world_up": before["world_up"],
            "fov_short_axis_deg": before["fov_short_axis_deg"],
        }),
    );

    let after = ok(&mut state, &mut viewer, Command::GetScene)["view"].clone();
    for field in [
        "position",
        "quaternion_wxyz",
        "target_distance",
        "world_up",
        "fov_short_axis_deg",
    ] {
        assert_eq!(after[field], before[field], "{field} did not round-trip");
    }
    // And so does everything derived from them, which is the actual claim:
    // `derived` is not extra state, it is arithmetic over those six.
    assert_eq!(after["derived"]["target"], before["derived"]["target"]);
    assert_eq!(after["derived"]["forward"], before["derived"]["forward"]);
}

// ── The per-entity reads ────────────────────────────────────────────────

#[test]
fn list_camera_images_pages_and_reports_the_total() {
    let (mut state, mut viewer) = two_reconstructions();
    let page = call(
        &mut state,
        &mut viewer,
        "list_camera_images",
        json!({ "reconstruction_label": "alpha", "offset": 2, "limit": 3 }),
    );
    assert_eq!(page["total"], 8);
    assert_eq!(page["offset"], 2);
    let rows = page["camera_images"].as_array().expect("rows");
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0]["index"], 2);
    assert_eq!(rows[0]["name"], "images/A_002.jpg");
    // The images in the first half were built on camera 0.
    assert_eq!(rows[0]["camera_intrinsics_index"], 0);
}

/// An offset past the end is an empty page rather than a refusal: a caller
/// walking a reconstruction should learn it has reached the end from `total`
/// and an empty array, not from an error it has to distinguish from a real one.
#[test]
fn listing_past_the_end_is_an_empty_page() {
    let (mut state, mut viewer) = two_reconstructions();
    let page = call(
        &mut state,
        &mut viewer,
        "list_camera_images",
        json!({ "offset": 99 }),
    );
    assert_eq!(page["total"], 8);
    assert!(page["camera_images"].as_array().expect("rows").is_empty());
}

/// A camera image takes either handle, and both have to land on the same image.
#[test]
fn a_camera_image_is_addressable_by_index_or_by_name() {
    let (mut state, mut viewer) = two_reconstructions();
    let by_index = call(
        &mut state,
        &mut viewer,
        "get_camera_image",
        json!({ "camera_image": 5 }),
    );
    let by_name = call(
        &mut state,
        &mut viewer,
        "get_camera_image",
        json!({ "camera_image": "images/A_005.jpg" }),
    );
    assert_eq!(by_index, by_name);
    assert_eq!(by_index["index"], 5);
    // Second half of the reconstruction, so the other lens.
    assert_eq!(by_index["camera_intrinsics_index"], 1);
}

#[test]
fn get_camera_intrinsics_names_its_parameters_and_its_users() {
    let (mut state, mut viewer) = two_reconstructions();
    let lens = call(
        &mut state,
        &mut viewer,
        "get_camera_intrinsics",
        json!({ "reconstruction_label": "alpha", "camera_intrinsics_index": 1 }),
    );
    assert_eq!(lens["camera_intrinsics_index"], 1);
    assert_eq!(lens["camera_image_indices"], json!([4, 5, 6, 7]));
    let params = lens["params"].as_object().expect("a parameter map");
    assert!(
        !params.is_empty(),
        "every camera model has at least a focal length"
    );
    assert!(
        params.values().all(|v| v.is_number()),
        "parameters are numbers keyed by name: {params:?}"
    );
    // The fixture sits beside no .sift file, so nothing is detected and a
    // sift_files value has no observed pixel either; the field is still there.
    let outermost = &lens["outermost_keypoint"];
    assert_eq!(outermost["detected"], Value::Null, "{outermost}");
    assert_eq!(outermost["detected_camera_images"], 0, "{outermost}");
}

/// An intrinsics handle copied from any reply is the argument for the next
/// tool, without digging into a nested record or translating a bare `index`.
#[test]
fn camera_intrinsics_has_one_handle_across_replies() {
    let (mut state, mut viewer) = two_reconstructions();
    let page = call(
        &mut state,
        &mut viewer,
        "list_camera_images",
        json!({ "reconstruction_label": "alpha", "offset": 5, "limit": 1 }),
    );
    let row = &page["camera_images"][0];
    assert_eq!(row["index"], 5, "the row's index names the image");
    let lens_index = row["camera_intrinsics_index"].clone();

    let image = call(
        &mut state,
        &mut viewer,
        "get_camera_image",
        json!({ "reconstruction_label": "alpha", "camera_image": row["name"] }),
    );
    assert_eq!(image["camera_intrinsics_index"], lens_index);
    assert!(image["camera_intrinsics"].get("index").is_none());

    let lens = call(
        &mut state,
        &mut viewer,
        "get_camera_intrinsics",
        json!({ "reconstruction_label": "alpha", "camera_intrinsics_index": lens_index }),
    );
    assert_eq!(
        lens["camera_intrinsics_index"],
        image["camera_intrinsics_index"]
    );
    assert!(lens.get("index").is_none());

    let selected = call(
        &mut state,
        &mut viewer,
        "select_camera_intrinsics",
        json!({ "reconstruction_label": "alpha", "camera_intrinsics_index": lens["camera_intrinsics_index"] }),
    );
    let selection = &selected["selection"]["camera_intrinsics"];
    assert_eq!(
        selection["camera_intrinsics_index"],
        lens["camera_intrinsics_index"]
    );
    assert!(selection.get("index").is_none());

    let scene = call(&mut state, &mut viewer, "get_scene", json!({}));
    assert_eq!(scene["selection"]["camera_intrinsics"], *selection);
}

/// A bare index resolves against the selected reconstruction; a qualified id
/// names its own, which is what lets a pasted point id reach a different one.
#[test]
fn get_point_takes_both_id_shapes() {
    let (mut state, mut viewer) = two_reconstructions();
    let bare = call(&mut state, &mut viewer, "get_point", json!({ "point": 3 }));
    assert_eq!(bare["reconstruction_label"], "alpha");
    assert_eq!(bare["index"], 3);

    let id = bare["id"].as_str().expect("a point id").to_string();
    let qualified = call(&mut state, &mut viewer, "get_point", json!({ "point": id }));
    assert_eq!(qualified, bare);
    assert!(qualified["track"].as_array().expect("a track").len() > 1);
    // The fields of a track row that `sfm explorer-call --field`'s example
    // (`track.0.name`) and `tests/test_explorer_call_command.py`'s stand-in
    // reply name.
    let row = &qualified["track"][0];
    assert!(row["camera_image_index"].is_u64(), "{row}");
    assert!(row["name"].is_string(), "{row}");
    assert_eq!(row["xy"].as_array().map(Vec::len), Some(2), "{row}");
    assert!(row.get("reproj_error").is_some(), "{row}");
}

/// A `sift_files` reconstruction with a `.sift` file per image, where feature
/// `f` of image `i` sits at `(100 + f, 200 + i)`, after image 0's file was
/// deleted and image 1's replaced by another extraction. Point `p` is feature
/// `p` of its images. `inline` says whether the reconstruction carries the
/// keypoints too, as a current file does.
fn with_unusable_sift_files(dir: &std::path::Path, inline: bool) -> (AppState, Viewer3D) {
    let (source, _) = crate::state::edits::tests::convertible_state(dir);
    let mut recon = source.scene[0].recon().clone();
    if inline {
        recon.fill_keypoints_from_sift(&sfmtool_core::progress::Progress::none());
    }
    assert_eq!(recon.keypoints_xy().is_some(), inline);
    std::fs::remove_file(recon.sift_path_for_image(0).unwrap()).expect("remove image 0's file");
    std::fs::copy(
        recon.sift_path_for_image(2).unwrap(),
        recon.sift_path_for_image(1).unwrap(),
    )
    .expect("replace image 1's file");

    let mut state = AppState::new();
    state.append_node(SceneNode::from_path(&dir.join("run_a.sfmr"), recon));
    state.select_recon(state.scene[0].id);
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1280, 720];
    (state, viewer)
}

/// The reconstruction's own keypoint is the observation's pixel, so a `.sift`
/// file that is missing or another extraction changes nothing in the reply.
#[test]
fn get_point_reports_the_inline_keypoint_whatever_became_of_the_sift_file() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let (mut state, mut viewer) = with_unusable_sift_files(dir.path(), true);

    // Point 8 is seen in image 0, whose file is gone, and image 1, whose file
    // is another extraction.
    let reply = call(&mut state, &mut viewer, "get_point", json!({ "point": 8 }));
    let track = reply["track"].as_array().expect("a track");
    assert_eq!(track.len(), 2, "{reply}");
    let node = &state.scene[0];
    let view = node.edited().point(8).expect("a live point");
    for (image, row) in track.iter().enumerate() {
        assert_eq!(row["camera_image_index"], image, "{row}");
        assert_eq!(row["xy"], json!([108.0, 200.0 + image as f64]), "{row}");
        assert!(row.get("xy_unavailable_reason").is_none(), "{row}");
        let recon = node.recon();
        let (error, _) = crate::metrics::compute_observation_metrics(
            view.point(),
            &recon.image_set.images[image],
            &recon.image_set.image_intrinsics(image),
            [108.0, 200.0 + image as f32],
        );
        assert_eq!(row["reproj_error"], json!(error), "{row}");
    }
}

/// Without the inline column the pixel is the `.sift` feature's, and where
/// that file cannot be used the reply gives no pixel and no error, and says
/// which file and why. Image Detail's `point` target refuses with the same
/// reason rather than centring a place nothing was seen at.
#[test]
fn an_observation_with_no_readable_pixel_is_null_and_says_why() {
    let dir = tempfile::tempdir().expect("a temporary directory");
    let (mut state, mut viewer) = with_unusable_sift_files(dir.path(), false);
    let name = |image: usize| state.scene[0].recon().image_set.images[image].name.clone();
    let missing = format!("No .sift file could be read for {}.", name(0));
    let other = format!(
        "The .sift file of {} is not the one the reconstruction was built from.",
        name(1)
    );

    let reply = call(&mut state, &mut viewer, "get_point", json!({ "point": 8 }));
    for (row, reason) in [(0, &missing), (1, &other)] {
        let row = &reply["track"][row];
        assert_eq!(row["xy"], Value::Null, "{row}");
        assert_eq!(row["reproj_error"], Value::Null, "{row}");
        assert_eq!(row["xy_unavailable_reason"], json!(reason), "{row}");
    }

    // Point 9 is seen in images 1 and 2, and image 2's file is the right one.
    let reply = call(&mut state, &mut viewer, "get_point", json!({ "point": 9 }));
    assert_eq!(reply["track"][0]["xy"], Value::Null, "{reply}");
    let read = &reply["track"][1];
    assert_eq!(read["xy"], json!([109.0, 202.0]), "{read}");
    assert!(read["reproj_error"].is_f64(), "{read}");
    assert!(read.get("xy_unavailable_reason").is_none(), "{read}");

    for (image, reason) in [(0, &missing), (1, &other)] {
        let error = refused_call(
            &mut state,
            &mut viewer,
            "set_image_detail_view",
            json!({ "camera_image": image, "point": 8 }),
        );
        assert!(error.0.contains(reason.as_str()), "{}", error.0);
    }
}

// ── The selection invariants, across the boundary ───────────────────────

#[test]
fn selecting_a_camera_image_selects_the_intrinsics_it_was_shot_through() {
    let (mut state, mut viewer) = two_reconstructions();
    let selection = call(
        &mut state,
        &mut viewer,
        "select_camera_image",
        json!({ "reconstruction_label": "alpha", "camera_image": 6 }),
    )["selection"]
        .clone();
    assert_eq!(selection["camera_image"]["index"], 6);
    assert_eq!(selection["camera_intrinsics"]["camera_intrinsics_index"], 1);
    assert_eq!(selection["reconstruction_label"], "alpha");
}

#[test]
fn selecting_a_different_lens_clears_the_camera_image() {
    let (mut state, mut viewer) = two_reconstructions();
    call(
        &mut state,
        &mut viewer,
        "select_camera_image",
        json!({ "camera_image": 6 }),
    );
    let selection = call(
        &mut state,
        &mut viewer,
        "select_camera_intrinsics",
        json!({ "camera_intrinsics_index": 0 }),
    )["selection"]
        .clone();
    assert_eq!(selection["camera_intrinsics"]["camera_intrinsics_index"], 0);
    assert_eq!(
        selection["camera_image"],
        Value::Null,
        "image 6 uses lens 1, so asking for lens 0 is a different subject"
    );
}

/// Asking for the lens the selected image already uses is not a statement about
/// the image, so the image stays.
#[test]
fn selecting_the_lens_an_image_already_uses_keeps_that_image() {
    let (mut state, mut viewer) = two_reconstructions();
    call(
        &mut state,
        &mut viewer,
        "select_camera_image",
        json!({ "camera_image": 6 }),
    );
    let selection = call(
        &mut state,
        &mut viewer,
        "select_camera_intrinsics",
        json!({ "camera_intrinsics_index": 1 }),
    )["selection"]
        .clone();
    assert_eq!(selection["camera_image"]["index"], 6);
}

#[test]
fn selecting_a_reconstruction_drops_another_ones_finer_selection() {
    let (mut state, mut viewer) = two_reconstructions();
    call(
        &mut state,
        &mut viewer,
        "select_camera_image",
        json!({ "reconstruction_label": "beta", "camera_image": 1 }),
    );
    let selection = call(
        &mut state,
        &mut viewer,
        "select_reconstruction",
        json!({ "reconstruction_label": "alpha" }),
    )["selection"]
        .clone();
    assert_eq!(selection["reconstruction_label"], "alpha");
    assert_eq!(selection["camera_image"], Value::Null);
    assert_eq!(selection["camera_intrinsics"], Value::Null);
}

/// The joint states are reached by composing calls, which is what makes one
/// target per call sufficient. The second call filters the image only on the
/// reconstruction, so it keeps it.
#[test]
fn a_camera_image_and_a_point_can_be_selected_together() {
    let (mut state, mut viewer) = two_reconstructions();
    call(
        &mut state,
        &mut viewer,
        "select_camera_image",
        json!({ "reconstruction_label": "alpha", "camera_image": 2 }),
    );
    let selection = call(
        &mut state,
        &mut viewer,
        "select_point",
        json!({ "point": 7 }),
    )["selection"]
        .clone();
    assert_eq!(selection["camera_image"]["index"], 2);
    assert_eq!(selection["point"]["index"], 7);

    // And the other order reaches the same place.
    let (mut state, mut viewer) = two_reconstructions();
    call(
        &mut state,
        &mut viewer,
        "select_point",
        json!({ "point": 7 }),
    );
    let selection = call(
        &mut state,
        &mut viewer,
        "select_camera_image",
        json!({ "camera_image": 2 }),
    )["selection"]
        .clone();
    assert_eq!(selection["camera_image"]["index"], 2);
    assert_eq!(selection["point"]["index"], 7);
}

/// Dismissing a photograph says nothing about the lens — the viewer's own rule,
/// and the reason `clear_selection` has a scope at all.
#[test]
fn clearing_the_camera_image_keeps_its_intrinsics() {
    let (mut state, mut viewer) = two_reconstructions();
    call(
        &mut state,
        &mut viewer,
        "select_camera_image",
        json!({ "camera_image": 6 }),
    );
    let selection = call(
        &mut state,
        &mut viewer,
        "clear_selection",
        json!({ "scope": "camera_image" }),
    )["selection"]
        .clone();
    assert_eq!(selection["camera_image"], Value::Null);
    assert_eq!(selection["camera_intrinsics"]["camera_intrinsics_index"], 1);
}

#[test]
fn clearing_everything_leaves_only_the_reconstruction() {
    let (mut state, mut viewer) = two_reconstructions();
    call(
        &mut state,
        &mut viewer,
        "select_camera_image",
        json!({ "camera_image": 6 }),
    );
    call(
        &mut state,
        &mut viewer,
        "select_point",
        json!({ "point": 7 }),
    );
    let selection =
        call(&mut state, &mut viewer, "clear_selection", json!({}))["selection"].clone();
    assert_eq!(selection["camera_image"], Value::Null);
    assert_eq!(selection["camera_intrinsics"], Value::Null);
    assert_eq!(selection["point"], Value::Null);
    assert_eq!(selection["reconstruction_label"], "alpha");
}

/// `get_camera_image` reports the image's intrinsic adjustment and the focal
/// and principal point it was taken with, and `get_camera_intrinsics` which
/// parameters its camera varies per image.
#[test]
fn get_camera_image_reports_the_image_s_own_intrinsics() {
    use crate::test_support::{with_adjustment, ADJUSTMENT};

    let (_, mut viewer) = two_reconstructions();
    let mut state = AppState::new();
    state.append_node(SceneNode::from_path(
        std::path::Path::new("/runs/alpha.sfmr"),
        with_adjustment(recon(8, "A"), 5, ADJUSTMENT),
    ));
    let image = |state: &mut AppState, viewer: &mut Viewer3D, index: usize| {
        call(
            state,
            viewer,
            "get_camera_image",
            json!({ "camera_image": index }),
        )
    };

    // The demo camera: focal 1000 px, principal point (960, 540), 1920 × 1080.
    let adjusted = image(&mut state, &mut viewer, 5);
    assert_eq!(
        adjusted["intrinsic_adjustment"],
        json!({
            "focal": 0.01,
            "principal_point": [0.02, -0.01],
            "radial_bspline": [0.0, 0.0],
            "rolling_shutter": [0.0, 0.0, 0.0],
        })
    );
    let intrinsics = &adjusted["image_intrinsics"];
    let number = |value: &Value| value.as_f64().expect("a number");
    for (k, expected) in [(0, 1010.0), (1, 1010.0)] {
        let got = number(&intrinsics["focal_lengths"][k]);
        assert!((got - expected).abs() < 1e-9, "{intrinsics}");
    }
    for (k, expected) in [(0, 960.0 + 21.6), (1, 540.0 - 10.8)] {
        let got = number(&intrinsics["principal_point"][k]);
        assert!((got - expected).abs() < 1e-9, "{intrinsics}");
    }
    // The shared camera's block is unchanged.
    assert_eq!(adjusted["camera_intrinsics"]["camera_model"], "PINHOLE");

    // An image of the same camera with no adjustment reads the camera as it is.
    let plain = image(&mut state, &mut viewer, 4);
    assert_eq!(
        plain["intrinsic_adjustment"],
        json!({
            "focal": 0.0,
            "principal_point": [0.0, 0.0],
            "radial_bspline": [0.0, 0.0],
            "rolling_shutter": [0.0, 0.0, 0.0],
        })
    );
    assert_eq!(
        plain["image_intrinsics"],
        json!({
            "focal_lengths": [1000.0, 1000.0],
            "principal_point": [960.0, 540.0],
            "params": {
                "focal_length_x": 1000.0,
                "focal_length_y": 1000.0,
                "principal_point_x": 960.0,
                "principal_point_y": 540.0,
            },
            "rolling_shutter": null,
        })
    );

    let lens = |state: &mut AppState, viewer: &mut Viewer3D, index: usize| {
        call(
            state,
            viewer,
            "get_camera_intrinsics",
            json!({ "camera_intrinsics_index": index }),
        )
    };
    assert_eq!(
        lens(&mut state, &mut viewer, 1)["per_image_adjustments"],
        json!(["focal", "principal_point"])
    );
    assert_eq!(
        lens(&mut state, &mut viewer, 0)["per_image_adjustments"],
        json!([])
    );
    assert_eq!(
        lens(&mut state, &mut viewer, 0)["rolling_shutter_scanlines"],
        Value::Null
    );
}

/// `get_camera_image` reports an image's radial correction and rolling-shutter
/// rates as stored, and the spline and rolling shutter its intrinsics carry
/// with them applied; `get_camera_intrinsics` names both as varying per image
/// and reports the camera's scanlines setting.
#[test]
fn get_camera_image_reports_the_image_s_lens_corrections() {
    use crate::test_support::{as_sfmtool_pinhole, with_lens_corrections, LENS_CORRECTIONS};

    let (_, mut viewer) = two_reconstructions();
    let mut state = AppState::new();
    state.append_node(SceneNode::from_path(
        std::path::Path::new("/runs/alpha.sfmr"),
        with_lens_corrections(
            as_sfmtool_pinhole(recon(8, "A")),
            5,
            LENS_CORRECTIONS,
            sfmtool_core::camera::RollingShutterScanlines::Columns,
        ),
    ));
    let image = |state: &mut AppState, viewer: &mut Viewer3D, index: usize| {
        call(
            state,
            viewer,
            "get_camera_image",
            json!({ "camera_image": index }),
        )
    };

    let corrected = image(&mut state, &mut viewer, 5);
    assert_eq!(
        corrected["intrinsic_adjustment"],
        json!({
            "focal": 0.0,
            "principal_point": [0.0, 0.0],
            "radial_bspline": [0.01, 0.02],
            "rolling_shutter": [0.02, -0.01, 0.005],
        })
    );
    let intrinsics = &corrected["image_intrinsics"];
    assert_eq!(
        intrinsics["rolling_shutter"],
        json!({ "scanlines": "COLUMNS", "rates": [0.02, -0.01, 0.005] })
    );
    // The camera's spline is zero, so the image's is its correction written
    // in the camera's four-coefficient basis, ending at e_1.
    let params = &intrinsics["params"];
    assert_eq!(params["bspline_rho_max"], json!(1.2));
    let end = params["bspline_c3"].as_f64().expect("a number");
    assert!((end - 0.02).abs() < 1e-12, "{params}");
    assert_eq!(
        corrected["camera_intrinsics"]["camera_model"],
        "SFMTOOL_PINHOLE"
    );

    let plain = image(&mut state, &mut viewer, 4);
    assert_eq!(plain["image_intrinsics"]["rolling_shutter"], Value::Null);
    assert_eq!(
        plain["image_intrinsics"]["params"]["bspline_c3"],
        json!(0.0)
    );

    let lens = call(
        &mut state,
        &mut viewer,
        "get_camera_intrinsics",
        json!({ "camera_intrinsics_index": 1 }),
    );
    assert_eq!(
        lens["per_image_adjustments"],
        json!([
            "focal",
            "principal_point",
            "radial_bspline",
            "rolling_shutter"
        ])
    );
    assert_eq!(lens["rolling_shutter_scanlines"], "COLUMNS");
    // The rates' statistics are stored in radians per short side and shown,
    // as Image Detail's legend shows them, in milliradians.
    let rates = &lens["per_image_statistics"]["rolling_shutter"];
    assert_eq!(rates["unit"], "rad per short side");
    assert_eq!(rates["display_unit"], "mrad per short side");
    assert_eq!(rates["display_scale"], 1000.0);
    assert_eq!(rates["components"][0]["max"], 0.02);
}

/// `get_camera_intrinsics` states the statistics of the camera's per-image
/// values in their stored units, with the panel's units beside them, and
/// `get_intrinsic_adjustments` every image's values they are taken over.
#[test]
fn per_image_statistics_and_every_images_adjustment() {
    use crate::test_support::{with_adjustment, ADJUSTMENT};

    let (_, mut viewer) = two_reconstructions();
    let mut state = AppState::new();
    state.append_node(SceneNode::from_path(
        std::path::Path::new("/runs/alpha.sfmr"),
        with_adjustment(recon(8, "A"), 5, ADJUSTMENT),
    ));
    let lens = |state: &mut AppState, viewer: &mut Viewer3D, index: usize| {
        call(
            state,
            viewer,
            "get_camera_intrinsics",
            json!({ "camera_intrinsics_index": index }),
        )
    };
    // Camera 0 varies nothing.
    assert_eq!(
        lens(&mut state, &mut viewer, 0)["per_image_statistics"],
        Value::Null
    );

    // Camera 1's images 4 to 7, of which image 5 alone is adjusted: a focal
    // scale of 0.01 and an offset of (0.02, −0.01) of the 1080 px short side.
    let statistics = lens(&mut state, &mut viewer, 1)["per_image_statistics"].clone();
    assert_eq!(statistics["camera_image_indices"], json!([4, 5, 6, 7]));
    assert_eq!(statistics["radial_bspline"], Value::Null);
    assert_eq!(statistics["rolling_shutter"], Value::Null);
    let focal = &statistics["focal"];
    assert_eq!(focal["unit"], "focal scale");
    assert_eq!(focal["display_unit"], "%");
    assert_eq!(focal["display_scale"], 100.0);
    let number = |value: &Value| value.as_f64().expect("a number");
    let component = &focal["components"][0];
    // The geometric mean of 1 + s over four images, one of them 1.01.
    let mean = (0.01f64.ln_1p() / 4.0).exp_m1();
    assert!((number(&component["mean"]) - mean).abs() < 1e-15, "{focal}");
    assert!((number(&component["max"]) - 0.01).abs() < 1e-15, "{focal}");
    assert_eq!(component["min"], 0.0);
    let pp = &statistics["principal_point"];
    assert_eq!(pp["unit"], "short side");
    assert_eq!(pp["display_unit"], "px");
    assert_eq!(pp["display_scale"], 1080.0);
    assert_eq!(pp["components"][0]["max"], 0.02);
    assert_eq!(pp["components"][1]["min"], -0.01);
    assert_eq!(pp["components"][1]["beyond_two_standard_deviations"], 0);
    // The panel's histogram of Δcx, 0 px three times and 21.6 px once: a
    // mean of 5.4 px and two standard deviations reaching −13.3 and 24.1 px,
    // binned 10 px wide on round edges and put back into the short side.
    let histogram = &pp["components"][0]["histogram"];
    assert_eq!(histogram["counts"], json!([0, 0, 3, 0, 1]), "{histogram}");
    let edges: Vec<f64> = histogram["edges"]
        .as_array()
        .expect("edges")
        .iter()
        .map(|e| 1080.0 * number(e))
        .collect();
    for (edge, expected) in edges.iter().zip([-20.0, -10.0, 0.0, 10.0, 20.0, 30.0]) {
        assert!((edge - expected).abs() < 1e-9, "{edges:?}");
    }
    assert_eq!(edges.len(), 6);
    let focal_histogram = &component["histogram"];
    assert_eq!(
        focal_histogram["counts"]
            .as_array()
            .expect("counts")
            .iter()
            .map(|c| c.as_u64().unwrap())
            .sum::<u64>(),
        4,
        "{focal_histogram}"
    );

    let adjustments = call(
        &mut state,
        &mut viewer,
        "get_intrinsic_adjustments",
        json!({ "camera_intrinsics_index": 1 }),
    );
    assert_eq!(adjustments["camera_intrinsics_index"], 1);
    assert_eq!(
        adjustments["per_image_adjustments"],
        json!(["focal", "principal_point"])
    );
    let rows = adjustments["camera_images"].as_array().expect("rows");
    let indices: Vec<u64> = rows.iter().map(|r| r["index"].as_u64().unwrap()).collect();
    assert_eq!(indices, [4, 5, 6, 7]);
    assert!(rows.iter().all(|r| r["in_statistics"] == true));
    assert_eq!(
        rows[1]["intrinsic_adjustment"],
        json!({
            "focal": 0.01,
            "principal_point": [0.02, -0.01],
            "radial_bspline": [0.0, 0.0],
            "rolling_shutter": [0.0, 0.0, 0.0],
        })
    );
    assert_eq!(rows[0]["intrinsic_adjustment"]["focal"], 0.0);
}

/// An unposed image is listed, outside the statistics, which are over the
/// camera's posed images.
#[test]
fn an_unposed_image_is_listed_outside_the_statistics() {
    use crate::test_support::{with_adjustment, ADJUSTMENT};

    let (_, mut viewer) = two_reconstructions();
    let mut state = AppState::new();
    let mut reconstruction = with_adjustment(recon(8, "A"), 5, ADJUSTMENT);
    reconstruction.image_set.images[5].translation_xyz.x = f64::NAN;
    state.append_node(SceneNode::from_path(
        std::path::Path::new("/runs/alpha.sfmr"),
        reconstruction,
    ));
    let statistics = call(
        &mut state,
        &mut viewer,
        "get_camera_intrinsics",
        json!({ "camera_intrinsics_index": 1 }),
    )["per_image_statistics"]
        .clone();
    assert_eq!(statistics["camera_image_indices"], json!([4, 6, 7]));
    assert_eq!(statistics["focal"]["components"][0]["max"], 0.0);
    let rows = call(
        &mut state,
        &mut viewer,
        "get_intrinsic_adjustments",
        json!({ "camera_intrinsics_index": 1 }),
    )["camera_images"]
        .clone();
    let listed: Vec<bool> = rows
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["in_statistics"].as_bool().unwrap())
        .collect();
    assert_eq!(listed, [true, false, true, true]);
}
