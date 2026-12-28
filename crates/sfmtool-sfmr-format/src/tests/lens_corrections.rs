// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The per-image radial B-spline correction and rolling-shutter rates:
//! the two optional `images/` columns, the names
//! `"radial_bspline"` and `"rolling_shutter"` in the cameras'
//! `per_image_adjustments` key, the cameras' `rolling_shutter_scanlines` key,
//! and the rules a reader, a writer and a verifier hold them to.

use super::problem_in;
use super::{
    archive_names, images_digest, make_embedded_test_data, make_test_data, read_json_entry_of,
    rewrite_entries,
};
use crate::*;
use ndarray::Array2;

const RADIAL_ENTRY: &str = "images/radial_bspline_adjustments.3.2.float64.zst";
const ROLLING_ENTRY: &str = "images/rolling_shutter_rates_xyz.3.3.float64.zst";

/// The parameters of a spline camera of focal 500 with no coefficients, whose
/// domain end is named `domain_end`.
fn spline_parameters(domain_end: &str) -> std::collections::BTreeMap<String, f64> {
    [
        ("focal_length", 500.0),
        ("principal_point_x", 320.0),
        ("principal_point_y", 240.0),
        (domain_end, 1.0),
        ("bspline_coeff_count", 0.0),
    ]
    .map(|(name, value)| (name.to_string(), value))
    .into()
}

/// Make `camera` an `SFMTOOL_FISHEYE` one.
fn make_fisheye(camera: &mut SfmrCamera) {
    camera.model = "SFMTOOL_FISHEYE".into();
    camera.parameters = spline_parameters("bspline_theta_max");
}

/// Make camera 0 of a `cameras/metadata.json` an `SFMTOOL_FISHEYE` one.
fn make_stored_fisheye(json: &mut serde_json::Value) {
    json[0]["model"] = "SFMTOOL_FISHEYE".into();
    json[0]["parameters"] = serde_json::json!(spline_parameters("bspline_theta_max"));
}

/// Give `data` a second camera, holding image 2, that varies nothing, and
/// make camera 0 an `SFMTOOL_PINHOLE` camera that reads rows and varies the
/// radial B-spline correction and the rolling shutter, with values in images
/// 0 and 1 whose bits a round trip has to keep.
fn add_corrections(data: &mut SfmrData) {
    let mut second = data.cameras[0].clone();
    second.width = 640;
    second.height = 480;
    data.cameras.push(second);
    data.metadata.camera_count = 2;
    data.camera_indexes[2] = 1;
    data.cameras[0].model = "SFMTOOL_PINHOLE".into();
    data.cameras[0].parameters = spline_parameters("bspline_rho_max");
    data.cameras[0].per_image_adjustments = vec!["radial_bspline".into(), "rolling_shutter".into()];
    data.cameras[0].rolling_shutter_scanlines = Some(RollingShutterScanlines::Rows);
    data.radial_bspline_adjustments = Some(
        Array2::from_shape_vec(
            (3, 2),
            vec![1.25e-3, -7.0e-4, -1.0e-17, 1.0 / 3.0, 0.0, 0.0],
        )
        .unwrap(),
    );
    data.rolling_shutter_rates_xyz = Some(
        Array2::from_shape_vec(
            (3, 3),
            vec![
                2.0e-3,
                -3.1e-4,
                1.0 / 7.0,
                -0.0,
                5.0e-5,
                -1.0e-3,
                0.0,
                0.0,
                0.0,
            ],
        )
        .unwrap(),
    );
}

fn data_with_corrections() -> SfmrData {
    let mut data = make_test_data();
    add_corrections(&mut data);
    data
}

fn bits(a: &Array2<f64>) -> Vec<u64> {
    a.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn both_columns_and_both_camera_keys_round_trip_bit_for_bit() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    for (name, mut data) in [
        ("sift.sfmr", data_with_corrections()),
        ("embedded.sfmr", {
            let mut embedded = make_embedded_test_data();
            add_corrections(&mut embedded);
            embedded
        }),
    ] {
        let path = dir.join(name);
        let radial = data.radial_bspline_adjustments.clone().unwrap();
        let rolling = data.rolling_shutter_rates_xyz.clone().unwrap();
        write_sfmr_with_options(&path, &mut data, &WriteOptions::default()).unwrap();
        assert_eq!(data.metadata.version, SFMR_FORMAT_VERSION);

        let names = archive_names(&path);
        assert!(names.contains(&RADIAL_ENTRY.to_string()), "{names:?}");
        assert!(names.contains(&ROLLING_ENTRY.to_string()), "{names:?}");

        let loaded = read_sfmr(&path).unwrap();
        assert_eq!(
            bits(loaded.radial_bspline_adjustments.as_ref().unwrap()),
            bits(&radial)
        );
        assert_eq!(
            bits(loaded.rolling_shutter_rates_xyz.as_ref().unwrap()),
            bits(&rolling)
        );
        assert_eq!(
            loaded.cameras[0].per_image_adjustments,
            vec!["radial_bspline".to_string(), "rolling_shutter".to_string()]
        );
        assert_eq!(
            loaded.cameras[0].rolling_shutter_scanlines,
            Some(RollingShutterScanlines::Rows)
        );
        assert!(loaded.cameras[1].per_image_adjustments.is_empty());
        assert_eq!(loaded.cameras[1].rolling_shutter_scanlines, None);
        let cameras = read_json_entry_of(&path, "cameras/metadata.json.zst");
        assert_eq!(cameras[0]["rolling_shutter_scanlines"], "ROWS");
        assert!(cameras[1].get("rolling_shutter_scanlines").is_none());

        let (valid, errors) = verify_sfmr(&path).unwrap();
        assert!(valid, "{name}: {errors:?}");
        // Each column in its lexicographic slot: the format's rule, spelled
        // out independently of the writer and the verifier.
        assert_eq!(
            format!("{:032x}", images_digest(&path)),
            loaded.content_hash.images_xxh128,
            "{name}"
        );
    }
}

/// Every one of the four names on one camera, with all four columns, sorts and
/// hashes in the format's order.
#[test]
fn all_four_per_image_columns_round_trip_together() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("all.sfmr");
    let mut data = data_with_corrections();
    data.cameras[0].per_image_adjustments = PER_IMAGE_ADJUSTMENT_NAMES
        .iter()
        .map(|n| n.to_string())
        .collect();
    data.focal_adjustments = Some(ndarray::Array1::from_vec(vec![0.01, -0.02, 0.0]));
    data.principal_point_adjustments_xy = Some(Array2::from_elem((3, 2), 0.0));
    data.principal_point_adjustments_xy.as_mut().unwrap()[[1, 0]] = 0.004;
    write_sfmr_with_options(&path, &mut data, &WriteOptions::default()).unwrap();
    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.focal_adjustments, data.focal_adjustments);
    assert_eq!(
        loaded.principal_point_adjustments_xy,
        data.principal_point_adjustments_xy
    );
    assert_eq!(
        loaded.radial_bspline_adjustments,
        data.radial_bspline_adjustments
    );
    assert_eq!(
        loaded.rolling_shutter_rates_xyz,
        data.rolling_shutter_rates_xyz
    );
    assert!(verify_sfmr(&path).unwrap().0);
    assert_eq!(
        format!("{:032x}", images_digest(&path)),
        loaded.content_hash.images_xxh128
    );
}

#[test]
fn a_scanlines_setting_without_rates_round_trips_through_the_guarded_paths() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("scanlines.sfmr");
    let mut data = make_test_data();
    data.cameras[0].rolling_shutter_scanlines = Some(RollingShutterScanlines::Columns);
    write_sfmr(&path, &mut data).unwrap();
    let names = archive_names(&path);
    assert!(
        !names
            .iter()
            .any(|n| n.contains("radial_bspline") || n.contains("rolling_shutter")),
        "{names:?}"
    );
    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(
        loaded.cameras[0].rolling_shutter_scanlines,
        Some(RollingShutterScanlines::Columns)
    );
    assert!(loaded.radial_bspline_adjustments.is_none());
    assert!(loaded.rolling_shutter_rates_xyz.is_none());
    assert!(verify_sfmr(&path).unwrap().0);
}

#[test]
fn a_file_without_corrections_writes_no_column_and_no_key() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("plain.sfmr");
    write_sfmr(&path, &mut make_test_data()).unwrap();
    let names = archive_names(&path);
    assert!(
        !names
            .iter()
            .any(|n| n.contains("radial_bspline") || n.contains("rolling_shutter")),
        "{names:?}"
    );
    let cameras = read_json_entry_of(&path, "cameras/metadata.json.zst");
    assert!(
        cameras[0].get("rolling_shutter_scanlines").is_none(),
        "{cameras}"
    );
    let loaded = read_sfmr(&path).unwrap();
    assert!(loaded.radial_bspline_adjustments.is_none());
    assert!(loaded.rolling_shutter_rates_xyz.is_none());
    assert_eq!(loaded.cameras[0].rolling_shutter_scanlines, None);
}

#[test]
fn the_images_and_cameras_hashes_change_with_the_columns_and_the_keys() {
    let options = WriteOptions {
        skip_recompute_depth_stats: true,
        ..Default::default()
    };
    let mut plain = make_test_data();
    let without = content_hash_of(&mut plain, &options).unwrap();

    // The scanlines setting alone changes the cameras JSON and nothing in the
    // images section.
    let mut scanlines = make_test_data();
    scanlines.cameras[0].rolling_shutter_scanlines = Some(RollingShutterScanlines::Rows);
    let with_scanlines = content_hash_of(&mut scanlines, &options).unwrap();
    assert_ne!(with_scanlines.cameras_xxh128, without.cameras_xxh128);
    assert_eq!(with_scanlines.images_xxh128, without.images_xxh128);
    assert_ne!(with_scanlines.content_xxh128, without.content_xxh128);
    let mut columns = make_test_data();
    columns.cameras[0].rolling_shutter_scanlines = Some(RollingShutterScanlines::Columns);
    let with_columns = content_hash_of(&mut columns, &options).unwrap();
    assert_ne!(with_columns.cameras_xxh128, with_scanlines.cameras_xxh128);

    // The two columns change the images section; a value in one changes the
    // images section and nothing else.
    let mut corrected = data_with_corrections();
    let with_values = content_hash_of(&mut corrected, &options).unwrap();
    let mut zero = data_with_corrections();
    zero.radial_bspline_adjustments = Some(Array2::zeros((3, 2)));
    zero.rolling_shutter_rates_xyz = Some(Array2::zeros((3, 3)));
    let with_zero = content_hash_of(&mut zero, &options).unwrap();
    assert_eq!(with_values.cameras_xxh128, with_zero.cameras_xxh128);
    assert_ne!(with_values.images_xxh128, with_zero.images_xxh128);
    assert_eq!(with_values.points3d_xxh128, with_zero.points3d_xxh128);
    assert_eq!(with_values.tracks_xxh128, with_zero.tracks_xxh128);

    let mut rates_changed = data_with_corrections();
    rates_changed.rolling_shutter_rates_xyz.as_mut().unwrap()[[1, 2]] = 2.0e-3;
    let with_other_rates = content_hash_of(&mut rates_changed, &options).unwrap();
    assert_ne!(with_other_rates.images_xxh128, with_values.images_xxh128);
}

/// Write `data_with_corrections`, rewrite it with `edit`,
/// and return the reader's error and the verifier's errors.
fn read_and_verify_edited(
    dir: &std::path::Path,
    edit: impl Fn(&str, &[u8]) -> Option<Vec<u8>>,
) -> (String, Vec<String>) {
    let good = dir.join("good.sfmr");
    write_sfmr_with_options(
        &good,
        &mut data_with_corrections(),
        &WriteOptions::default(),
    )
    .unwrap();
    let bad = dir.join("bad.sfmr");
    rewrite_entries(&good, &bad, edit);
    let err = match read_sfmr(&bad) {
        Ok(_) => panic!("the reader accepted the edited file"),
        Err(e) => e.to_string(),
    };
    let (valid, errors) = verify_sfmr(&bad).unwrap();
    assert!(!valid);
    (err, errors)
}

/// The edit that replaces the cameras JSON with `edit` applied to it.
fn edit_cameras(edit: impl Fn(&mut serde_json::Value)) -> impl Fn(&str, &[u8]) -> Option<Vec<u8>> {
    move |name, raw| {
        (name == "cameras/metadata.json.zst").then(|| {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            edit(&mut json);
            serde_json::to_vec(&json).unwrap()
        })
    }
}

/// The edit that replaces the rolling-shutter column's values.
fn edit_rates(values: [f64; 9]) -> impl Fn(&str, &[u8]) -> Option<Vec<u8>> {
    move |name, _| (name == ROLLING_ENTRY).then(|| bytemuck::cast_slice(&values).to_vec())
}

/// The edit that replaces the radial B-spline column's values.
fn edit_radial(values: [f64; 6]) -> impl Fn(&str, &[u8]) -> Option<Vec<u8>> {
    move |name, _| (name == RADIAL_ENTRY).then(|| bytemuck::cast_slice(&values).to_vec())
}

fn assert_named(err: &str, errors: &[String], needle: &str) {
    assert!(err.contains(needle), "reader: {err}");
    assert!(
        errors.iter().any(|e| e.contains(needle)),
        "verifier: {errors:?}"
    );
}

/// The writer's error for `data`, which it must refuse.
fn write_error(dir: &std::path::Path, mut data: SfmrData) -> String {
    write_sfmr_with_options(&dir.join("w.sfmr"), &mut data, &WriteOptions::default())
        .unwrap_err()
        .to_string()
}

#[test]
fn a_column_without_a_listing_camera_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    for (names, needle) in [
        (
            serde_json::json!(["rolling_shutter"]),
            "no camera lists \"radial_bspline\"",
        ),
        (
            serde_json::json!(["radial_bspline"]),
            "no camera lists \"rolling_shutter\"",
        ),
    ] {
        let (err, errors) = read_and_verify_edited(
            &dir,
            edit_cameras(move |json| json[0]["per_image_adjustments"] = names.clone()),
        );
        assert_named(&err, &errors, needle);
    }
    let mut data = data_with_corrections();
    data.cameras[0].per_image_adjustments = vec!["radial_bspline".into()];
    let err = write_error(&dir, data);
    assert!(err.contains("no camera lists \"rolling_shutter\""), "{err}");
}

#[test]
fn a_listing_camera_without_its_column_is_refused_by_the_writer() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let mut data = data_with_corrections();
    data.radial_bspline_adjustments = None;
    let err = write_error(&dir, data);
    assert!(
        err.contains("images/radial_bspline_adjustments is absent"),
        "{err}"
    );
    let mut data = data_with_corrections();
    data.rolling_shutter_rates_xyz = None;
    let err = write_error(&dir, data);
    assert!(
        err.contains("images/rolling_shutter_rates_xyz is absent"),
        "{err}"
    );
}

#[test]
fn a_non_zero_row_under_a_camera_that_does_not_list_it_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    // Image 2 is camera 1's, which varies nothing.
    let (err, errors) = read_and_verify_edited(
        &dir,
        edit_rates([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0e-4, 0.0]),
    );
    assert_named(&err, &errors, "row 2");
    assert!(err.contains("does not list"), "{err}");
    let (err, errors) =
        read_and_verify_edited(&dir, edit_radial([0.0, 0.0, 0.0, 0.0, 3.0e-3, 0.0]));
    assert_named(&err, &errors, "row 2");

    let mut data = data_with_corrections();
    data.radial_bspline_adjustments.as_mut().unwrap()[[2, 1]] = 0.5;
    let err = write_error(&dir, data);
    assert!(
        err.contains("radial_bspline_adjustments row 2") && err.contains("does not list"),
        "{err}"
    );
    // A negative zero is a zero.
    let mut data = data_with_corrections();
    data.rolling_shutter_rates_xyz.as_mut().unwrap()[[2, 0]] = -0.0;
    write_sfmr_with_options(&dir.join("z.sfmr"), &mut data, &WriteOptions::default()).unwrap();
}

#[test]
fn a_non_finite_value_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (err, errors) = read_and_verify_edited(
        &dir,
        edit_rates([0.0, f64::NAN, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    );
    assert_named(
        &err,
        &errors,
        "rolling_shutter_rates_xyz row 0 is not finite",
    );
    let (err, errors) =
        read_and_verify_edited(&dir, edit_radial([0.0, 0.0, f64::INFINITY, 0.0, 0.0, 0.0]));
    assert_named(
        &err,
        &errors,
        "radial_bspline_adjustments row 1 is not finite",
    );

    let mut data = data_with_corrections();
    data.rolling_shutter_rates_xyz.as_mut().unwrap()[[1, 1]] = f64::NEG_INFINITY;
    let err = write_error(&dir, data);
    assert!(err.contains("not finite"), "{err}");
}

#[test]
fn a_radial_bspline_correction_on_a_camera_that_is_not_sfmtool_pinhole_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (err, errors) = read_and_verify_edited(&dir, edit_cameras(make_stored_fisheye));
    assert_named(&err, &errors, "only an SFMTOOL_PINHOLE camera may list it");

    let mut data = data_with_corrections();
    data.cameras[0].model = "PINHOLE".into();
    data.cameras[0].parameters = data.cameras[1].parameters.clone();
    let err = write_error(&dir, data);
    assert!(err.contains("on a PINHOLE camera"), "{err}");
}

#[test]
fn rolling_shutter_rates_without_a_scanlines_setting_are_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (err, errors) = read_and_verify_edited(
        &dir,
        edit_cameras(|json| {
            json[0]
                .as_object_mut()
                .unwrap()
                .remove("rolling_shutter_scanlines");
        }),
    );
    assert_named(&err, &errors, "has no rolling_shutter_scanlines");

    let mut data = data_with_corrections();
    data.cameras[0].rolling_shutter_scanlines = None;
    let err = write_error(&dir, data);
    assert!(err.contains("has no rolling_shutter_scanlines"), "{err}");
}

#[test]
fn a_scanlines_value_other_than_rows_or_columns_is_refused() {
    for value in ["Rows", "X", "UNKNOWN"] {
        let tmp = tempfile::tempdir().unwrap();
        let dir = tmp.path().to_path_buf();
        let (err, errors) = read_and_verify_edited(
            &dir,
            edit_cameras(move |json| {
                json[1]["rolling_shutter_scanlines"] = serde_json::json!(value);
            }),
        );
        assert_named(&err, &errors, value);
    }
    assert_eq!(
        RollingShutterScanlines::parse("COLUMNS"),
        Ok(RollingShutterScanlines::Columns)
    );
    assert_eq!(RollingShutterScanlines::Rows.as_str(), "ROWS");
    assert!(RollingShutterScanlines::parse("UNKNOWN")
        .unwrap_err()
        .contains("\"UNKNOWN\""));
}

#[test]
fn the_new_names_parse_in_order() {
    assert_eq!(
        parse_per_image_adjustment_names(&["radial_bspline"]).unwrap(),
        [false, false, true, false]
    );
    assert_eq!(
        parse_per_image_adjustment_names(&["focal", "rolling_shutter"]).unwrap(),
        [true, false, false, true]
    );
    assert_eq!(
        parse_per_image_adjustment_names(&PER_IMAGE_ADJUSTMENT_NAMES).unwrap(),
        [true, true, true, true]
    );
    for out_of_order in [
        &["rolling_shutter", "radial_bspline"][..],
        &["radial_bspline", "principal_point"][..],
    ] {
        let err = parse_per_image_adjustment_names(out_of_order).unwrap_err();
        assert!(err.contains("out of the order"), "{err}");
    }

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let (err, errors) = read_and_verify_edited(
        &dir,
        edit_cameras(|json| {
            json[0]["per_image_adjustments"] =
                serde_json::json!(["rolling_shutter", "radial_bspline"]);
        }),
    );
    assert_named(&err, &errors, "out of the order");
}

/// The public reader and writer take a reconstruction that varies either
/// correction alone, with every value zero as well, and keep its flags. A
/// broken rule is still reported as the format error it is.
#[test]
fn the_reader_and_the_writer_keep_each_correction_alone() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    for (tag, names) in [
        ("radial", vec!["radial_bspline"]),
        ("rolling", vec!["rolling_shutter"]),
    ] {
        let mut data = data_with_corrections();
        data.cameras[0].per_image_adjustments = names.iter().map(|n| n.to_string()).collect();
        if tag == "radial" {
            data.rolling_shutter_rates_xyz = None;
        } else {
            data.radial_bspline_adjustments = None;
            data.rolling_shutter_rates_xyz = Some(Array2::zeros((3, 3)));
        }
        let path = dir.join(format!("{tag}.sfmr"));
        write_sfmr(&path, &mut data).unwrap();
        let loaded = read_sfmr(&path).unwrap();
        assert_eq!(loaded.cameras[0].per_image_adjustments, names, "{tag}");
        assert_eq!(
            loaded.radial_bspline_adjustments, data.radial_bspline_adjustments,
            "{tag}"
        );
        assert_eq!(
            loaded.rolling_shutter_rates_xyz, data.rolling_shutter_rates_xyz,
            "{tag}"
        );
    }
    // A broken rule is reported as the format error it is.
    let path = dir.join("broken.sfmr");
    write_sfmr_with_options(
        &dir.join("good.sfmr"),
        &mut data_with_corrections(),
        &WriteOptions::default(),
    )
    .unwrap();
    rewrite_entries(
        &dir.join("good.sfmr"),
        &path,
        edit_cameras(|json| {
            json[0]
                .as_object_mut()
                .unwrap()
                .remove("rolling_shutter_scanlines");
        }),
    );
    let Err(err) = read_sfmr(&path).map_err(|e| problem_in(e, &path)) else {
        panic!("the reader accepted a broken file");
    };
    assert!(matches!(err, SfmrError::InvalidFormat(_)), "{err}");
}

/// Non-zero rolling-shutter rates on an image of a camera that is not
/// `SFMTOOL_PINHOLE` are refused by the writer, the reader and the verifier:
/// the format defines the rates on that model alone. Zero rates there, and a
/// listing with no rates, stay valid.
#[test]
fn rolling_shutter_rates_on_a_camera_that_is_not_sfmtool_pinhole_are_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    // Camera 0 lists the rolling shutter alone, so the radial column goes.
    let rolling_only = || {
        let mut data = data_with_corrections();
        data.cameras[0].per_image_adjustments = vec!["rolling_shutter".into()];
        data.radial_bspline_adjustments = None;
        data
    };

    let mut data = rolling_only();
    make_fisheye(&mut data.cameras[0]);
    let err = write_error(&dir, data);
    assert!(
        err.contains("rolling_shutter_rates_xyz row 0")
            && err.contains("is a SFMTOOL_FISHEYE camera"),
        "{err}"
    );

    // Zero rates on such a camera are no rolling shutter, and are written.
    let mut zero = rolling_only();
    make_fisheye(&mut zero.cameras[0]);
    zero.rolling_shutter_rates_xyz = Some(Array2::zeros((3, 3)));
    write_sfmr_with_options(&dir.join("zero.sfmr"), &mut zero, &WriteOptions::default()).unwrap();
    assert!(verify_sfmr(&dir.join("zero.sfmr")).unwrap().0);

    // A file whose camera is changed after the write is refused on read and
    // reported by the verifier.
    let good = dir.join("pinhole.sfmr");
    write_sfmr_with_options(&good, &mut rolling_only(), &WriteOptions::default()).unwrap();
    let bad = dir.join("fisheye.sfmr");
    rewrite_entries(&good, &bad, edit_cameras(make_stored_fisheye));
    let err = match read_sfmr(&bad) {
        Ok(_) => panic!("the reader accepted rates on a SFMTOOL_FISHEYE camera"),
        Err(e) => e.to_string(),
    };
    let (valid, errors) = verify_sfmr(&bad).unwrap();
    assert!(!valid);
    assert_named(
        &err,
        &errors,
        "only an SFMTOOL_PINHOLE camera's images may carry non-zero rolling-shutter rates",
    );
}
