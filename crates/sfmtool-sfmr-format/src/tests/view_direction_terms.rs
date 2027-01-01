// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The view-direction terms of the `colour_model/` section: their round
//! trip, their place in the section's hash, every rule
//! [`validate_view_direction_terms`] and the figures' validation check, and
//! how files of a version, or of a development build, without them read.

use ndarray::{Array1, Array2};

use super::colour_model::{
    as_version_20, calibrated_model, read_error, stored_metadata, with_metadata_edit,
};
use super::{decompressed_entries, make_test_data, no_patch_parents, write_restamped};
use crate::*;

const COEFFICIENTS: &str = "colour_model/point_view_direction_coefficients.5.3.float16.zst";
const STATUS: &str = "colour_model/point_view_direction_status.5.uint8.zst";

fn figures() -> ViewDirectionTermFigures {
    ViewDirectionTermFigures {
        leftover_stops: 0.1,
        leftover_without_term_stops: 0.18,
        coefficient_spread_stops: 0.35,
        gain_noise_factor: 1.7,
        min_views: 6,
        point_count: 214,
    }
}

/// Points 0 and 4 fitted, 4 at zero; the others not fitted.
fn terms() -> ViewDirectionTermColumns {
    let mut coefficients = Array2::zeros((5, 3));
    for (a, b) in [0.5f32, -0.123_456_7, -0.25].into_iter().enumerate() {
        coefficients[[0, a]] = b;
    }
    ViewDirectionTermColumns {
        coefficients,
        status: Array1::from_vec(vec![1, 0, 0, 0, 1]),
    }
}

/// [`make_test_data`] with a calibrated model, [`terms`] and [`figures`],
/// where point 2 stores no patch and point 3 is at infinity.
fn data_with_terms() -> SfmrData {
    let mut data = make_test_data();
    data.positions_xyzw[[3, 3]] = 0.0;
    let row = |p: usize, r: [f32; 3], c: usize| if p == 2 { 0.0 } else { r[c] };
    data.patch_parent_point_indexes = no_patch_parents(&data);
    data.patch_u_halfvec_xyz = Some(Array2::from_shape_fn((5, 3), |(p, c)| {
        row(p, [0.1, 0.0, 0.0], c)
    }));
    data.patch_v_halfvec_xyz = Some(Array2::from_shape_fn((5, 3), |(p, c)| {
        row(p, [0.0, 0.1, 0.0], c)
    }));
    data.reference_observations = Some(Array1::from_elem(5, NO_REFERENCE_OBSERVATION));
    let mut model = calibrated_model();
    model.calibration.as_mut().unwrap().view_direction_term = Some(figures());
    data.colour_model = Some(model);
    data.view_direction_terms = Some(terms());
    data
}

fn figures_of(data: &mut SfmrData) -> &mut Option<ViewDirectionTermFigures> {
    let model = data.colour_model.as_mut().unwrap();
    &mut model.calibration.as_mut().unwrap().view_direction_term
}

/// Both the reader and the verifier refuse `path` with `expected`.
fn assert_refused(path: &std::path::Path, expected: &str) {
    let message = read_error(path);
    assert!(message.contains(expected), "{message}");
    let (ok, errors) = verify_sfmr(path).unwrap();
    assert!(
        !ok && errors.iter().any(|e| e.contains(expected)),
        "{expected}: {errors:?}"
    );
}

/// `path`'s entries with `edit` applied to the raw bytes of `entry`, every
/// hash restamped, written to `dst`.
fn with_entry_edit(
    path: &std::path::Path,
    dst: &std::path::Path,
    entry: &str,
    edit: impl Fn(&mut Vec<u8>),
) {
    let mut entries = decompressed_entries(path);
    let raw = &mut entries.iter_mut().find(|(n, _)| n == entry).unwrap().1;
    edit(raw);
    write_restamped(&entries, dst);
}

#[test]
fn the_terms_and_their_figures_round_trip_as_float16() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("terms.sfmr");
    let mut data = data_with_terms();
    let options = |d: &mut SfmrData| {
        let calibration = d.colour_model.as_mut().unwrap().calibration.as_mut();
        calibration.unwrap().colour_test.as_mut().unwrap().options = StoredColourTestOptions {
            view_direction_term: true,
            ..calibrated_model()
                .calibration
                .unwrap()
                .colour_test
                .unwrap()
                .options
        };
    };
    options(&mut data);
    write_sfmr(&path, &mut data).unwrap();
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));

    let mut loaded = read_sfmr(&path).unwrap();
    let read = loaded.view_direction_terms.clone().unwrap();
    // The value written holds what a reader gets back.
    assert_eq!(data.view_direction_terms.as_ref(), Some(&read));
    assert_eq!(read.status, terms().status);
    let rounded = half::f16::from_f32(-0.123_456_7).to_f32();
    assert_ne!(rounded, -0.123_456_7);
    assert_eq!(read.coefficients.row(0).to_vec(), [0.5, rounded, -0.25]);
    assert!(read.coefficients.iter().skip(3).all(|&b| b == 0.0));
    let record = loaded
        .colour_model
        .as_ref()
        .unwrap()
        .calibration
        .clone()
        .unwrap();
    assert_eq!(record.view_direction_term, Some(figures()));
    assert!(record.colour_test.unwrap().options.view_direction_term);

    let meta = stored_metadata(&path);
    assert_eq!(
        meta["point_view_direction_status_names"],
        serde_json::json!(["not_fitted", "fitted"])
    );
    let object = &meta["calibration"]["view_direction_term"];
    assert_eq!(object.as_object().unwrap().len(), 6);
    assert_eq!(object["min_views"], 6);
    assert_eq!(object["point_count"], 214);
    assert_eq!(
        object["leftover_stops"].as_f64().map(|v| v as f32),
        Some(0.1)
    );

    // A second write of what was read stores the same bytes.
    let again = tmp.path().join("again.sfmr");
    write_sfmr(&again, &mut loaded).unwrap();
    let hash = |p: &std::path::Path| read_sfmr_content_hash(p).unwrap().content_xxh128;
    assert_eq!(hash(&again), hash(&path));

    // The section's hash covers each of the values: a coefficient, a status
    // alone, a figure and the colour test's setting.
    type Change = fn(&mut SfmrData);
    let changes: [Change; 4] = [
        |d| d.view_direction_terms.as_mut().unwrap().coefficients[[0, 2]] = -0.5,
        |d| d.view_direction_terms.as_mut().unwrap().status[4] = 0,
        |d| figures_of(d).as_mut().unwrap().min_views = 7,
        |d| {
            let calibration = d.colour_model.as_mut().unwrap().calibration.as_mut();
            let test = calibration.unwrap().colour_test.as_mut().unwrap();
            test.options.view_direction_term = false;
        },
    ];
    let base = read_sfmr_content_hash(&path).unwrap();
    for (k, change) in changes.into_iter().enumerate() {
        let mut data = data_with_terms();
        options(&mut data);
        change(&mut data);
        let changed = tmp.path().join("changed.sfmr");
        write_sfmr(&changed, &mut data).unwrap();
        let hash = read_sfmr_content_hash(&changed).unwrap();
        assert_ne!(hash.colour_model_xxh128, base.colour_model_xxh128, "{k}");
        assert_ne!(hash.content_xxh128, base.content_xxh128, "{k}");
        assert_eq!(hash.points3d_xxh128, base.points3d_xxh128, "{k}");
    }
}

#[test]
fn a_value_without_terms_is_written_with_no_point_fitted() {
    let tmp = tempfile::tempdir().unwrap();
    let path = tmp.path().join("none.sfmr");
    let mut data = data_with_terms();
    *figures_of(&mut data) = None;
    // Columns with no term say the same thing for any point count.
    let mut hashes = Vec::new();
    for terms in [None, Some(ViewDirectionTermColumns::not_fitted(9))] {
        data.view_direction_terms = terms;
        write_sfmr(&path, &mut data).unwrap();
        let expected = Some(ViewDirectionTermColumns::not_fitted(5));
        assert_eq!(data.view_direction_terms, expected);
        assert_eq!(read_sfmr(&path).unwrap().view_direction_terms, expected);
        hashes.push(read_sfmr_content_hash(&path).unwrap().content_xxh128);
    }
    assert_eq!(hashes[0], hashes[1]);
    assert_eq!(
        stored_metadata(&path)["calibration"]["view_direction_term"],
        serde_json::Value::Null
    );
}

#[test]
fn the_writer_refuses_terms_the_format_does_not_allow() {
    let tmp = tempfile::tempdir().unwrap();
    type Change = fn(&mut SfmrData);
    fn columns(d: &mut SfmrData) -> &mut ViewDirectionTermColumns {
        d.view_direction_terms.as_mut().unwrap()
    }
    fn figure(d: &mut SfmrData) -> &mut ViewDirectionTermFigures {
        figures_of(d).as_mut().unwrap()
    }
    let cases: [(Change, &str); 21] = [
        (
            |d| columns(d).coefficients = Array2::zeros((4, 3)),
            "point_view_direction_coefficients has shape [4, 3], not [5, 3]",
        ),
        (
            |d| columns(d).coefficients = Array2::zeros((5, 2)),
            "point_view_direction_coefficients has shape [5, 2], not [5, 3]",
        ),
        (
            |d| columns(d).status = Array1::from_vec(vec![1, 0]),
            "point_view_direction_status has 2 rows, not one for each of the 5 points",
        ),
        (
            |d| columns(d).coefficients[[0, 1]] = f32::NAN,
            "point_view_direction_coefficients row 0 is not finite",
        ),
        // Finite as float32, infinite as the float16 a file stores.
        (
            |d| columns(d).coefficients[[0, 1]] = 1e6,
            "point_view_direction_coefficients row 0 is not finite as float16",
        ),
        (
            |d| columns(d).coefficients[[1, 2]] = 0.5,
            "point 1's view-direction term is not fitted and its coefficients are [0.0, 0.0, 0.5]",
        ),
        (
            |d| columns(d).status[1] = 2,
            "point_view_direction_status row 1 is 2, past the 2 names",
        ),
        (
            |d| columns(d).status[3] = 1,
            "point 3 is at infinity and its view-direction term is fitted",
        ),
        (
            |d| columns(d).status[2] = 1,
            "point 2 has no patch frame that gives a normal",
        ),
        (
            |d| {
                d.patch_parent_point_indexes = None;
                d.patch_u_halfvec_xyz = None;
                d.patch_v_halfvec_xyz = None;
                d.reference_observations = None;
            },
            "point 0 has no patch frame that gives a normal",
        ),
        (
            |d| *figures_of(d) = None,
            "2 points have a fitted view-direction term, but",
        ),
        (
            |d| d.view_direction_terms = None,
            "holds figures, but no point's view-direction term is fitted",
        ),
        (
            |d| d.colour_model = None,
            "2 points have a fitted view-direction term, but",
        ),
        (
            |d| figure(d).leftover_stops = -0.1,
            "view_direction_term.leftover_stops is -0.1",
        ),
        (
            |d| figure(d).leftover_stops = 0.2,
            "leftover_stops is 0.2, more than the 0.18",
        ),
        (
            |d| figure(d).leftover_without_term_stops = f32::INFINITY,
            "view_direction_term.leftover_without_term_stops is inf",
        ),
        (
            |d| {
                figure(d).leftover_stops = 0.0;
                figure(d).leftover_without_term_stops = 0.0;
            },
            "leftover_without_term_stops is 0; it is greater than 0",
        ),
        (
            |d| figure(d).coefficient_spread_stops = f32::NAN,
            "view_direction_term.coefficient_spread_stops is NaN",
        ),
        (
            |d| figure(d).gain_noise_factor = -1.0,
            "view_direction_term.gain_noise_factor is -1",
        ),
        (
            |d| figure(d).min_views = 0,
            "view_direction_term.min_views is 0; it is at least 1",
        ),
        (
            |d| figure(d).point_count = 0,
            "view_direction_term.point_count is 0; it is at least 1",
        ),
    ];
    for (change, expected) in cases {
        let path = tmp.path().join("refused.sfmr");
        let mut data = data_with_terms();
        change(&mut data);
        match write_sfmr(&path, &mut data) {
            Err(SfmrError::InvalidFormat(m)) => assert!(m.contains(expected), "{expected}: {m}"),
            other => panic!("{expected}: {other:?}"),
        }
        assert!(!path.exists());
    }

    // `-0` is written as `+0` rather than refused.
    let path = tmp.path().join("zero.sfmr");
    let mut data = data_with_terms();
    columns(&mut data).coefficients[[4, 0]] = -0.0;
    write_sfmr(&path, &mut data).unwrap();
    let read = read_sfmr(&path).unwrap().view_direction_terms.unwrap();
    assert_eq!(read.coefficients[[4, 0]].to_bits(), 0);
}

#[test]
fn the_reader_and_verifier_refuse_terms_the_format_does_not_allow() {
    let tmp = tempfile::tempdir().unwrap();
    let good = tmp.path().join("good.sfmr");
    write_sfmr(&good, &mut data_with_terms()).unwrap();
    let bad = tmp.path().join("bad.sfmr");

    let set = |row: usize, value: f32| {
        move |raw: &mut Vec<u8>| {
            raw[row * 6..row * 6 + 2]
                .copy_from_slice(&half::f16::from_f32(value).to_bits().to_le_bytes())
        }
    };
    for (row, value, expected) in [
        (0, f32::NAN, "coefficients row 0 is not finite"),
        (0, -0.0, "coefficients row 0 holds -0"),
        (1, 0.5, "point 1's view-direction term is not fitted"),
    ] {
        with_entry_edit(&good, &bad, COEFFICIENTS, set(row, value));
        assert_refused(&bad, expected);
    }
    for (row, code, expected) in [
        (
            1,
            2,
            "point_view_direction_status row 1 is 2, past the 2 names",
        ),
        (3, 1, "point 3 is at infinity"),
        (2, 1, "point 2 has no patch frame"),
    ] {
        with_entry_edit(&good, &bad, STATUS, |raw| raw[row] = code);
        assert_refused(&bad, expected);
    }

    // The metadata: a legend of undefined names, figures out of range,
    // figures missing, and an option that is not a boolean.
    type Edit = fn(&mut serde_json::Value);
    let cases: [(Edit, &str); 9] = [
        (
            |m| m["point_view_direction_status_names"] = serde_json::json!(["not_fitted", "x"]),
            "point_view_direction_status_names[1] is \"x\", not one of",
        ),
        (
            |m| m["point_view_direction_status_names"] = serde_json::json!(["not_fitted"]),
            "point_view_direction_status row 0 is 1, past the 1 names",
        ),
        (
            |m| m["calibration"]["view_direction_term"] = serde_json::Value::Null,
            "2 points have a fitted view-direction term, but",
        ),
        (
            |m| m["calibration"]["view_direction_term"]["leftover_stops"] = 5.into(),
            "leftover_stops is 5, more than",
        ),
        (
            |m| m["calibration"]["view_direction_term"]["min_views"] = 1.5.into(),
            "view_direction_term's min_views is 1.5, not a whole number",
        ),
        (
            |m| m["calibration"]["view_direction_term"]["level"] = 1.into(),
            "view_direction_term has the key level, which the format does not define",
        ),
        (
            |m| {
                let calibration = m["calibration"].as_object_mut().unwrap();
                calibration.remove("view_direction_term");
            },
            "calibration has no view_direction_term",
        ),
        (
            |m| m["calibration"]["colour_test"]["options"]["view_direction_term"] = 1.into(),
            "options.view_direction_term is 1, not true or false",
        ),
        (
            |m| {
                let options = &mut m["calibration"]["colour_test"]["options"];
                options
                    .as_object_mut()
                    .unwrap()
                    .remove("view_direction_term");
            },
            "options has no view_direction_term",
        ),
    ];
    for (edit, expected) in cases {
        with_metadata_edit(&good, &bad, edit);
        assert_refused(&bad, expected);
    }

    // A permuted legend with permuted codes is the same column.
    let permuted: Vec<_> = decompressed_entries(&good)
        .into_iter()
        .map(|(name, raw)| match name.as_str() {
            STATUS => (name, raw.iter().map(|c| 1 - c).collect()),
            "colour_model/metadata.json.zst" => {
                let mut json: serde_json::Value = serde_json::from_slice(&raw).unwrap();
                json["point_view_direction_status_names"] =
                    serde_json::json!(["fitted", "not_fitted"]);
                (name, serde_json::to_vec(&json).unwrap())
            }
            _ => (name, raw),
        })
        .collect();
    write_restamped(&permuted, &bad);
    assert_eq!(verify_sfmr(&bad).unwrap(), (true, vec![]));
    assert_eq!(
        read_sfmr(&bad).unwrap().view_direction_terms,
        read_sfmr(&good).unwrap().view_direction_terms
    );
}

#[test]
fn the_term_entries_go_with_version_21() {
    let tmp = tempfile::tempdir().unwrap();
    let current = tmp.path().join("current.sfmr");
    write_sfmr(&current, &mut data_with_terms()).unwrap();
    let entries = decompressed_entries(&current);
    let v20_entries = as_version_20(entries.clone());

    // A version 20 file holds no term: every point reads as not fitted and
    // the calibration without figures.
    let v20 = tmp.path().join("v20.sfmr");
    write_restamped(&v20_entries, &v20);
    assert_eq!(verify_sfmr(&v20).unwrap(), (true, vec![]));
    let mut loaded = read_sfmr(&v20).unwrap();
    assert_eq!(
        loaded.view_direction_terms,
        Some(ViewDirectionTermColumns::not_fitted(5))
    );
    assert_eq!(*figures_of(&mut loaded), None);

    for entry in [COEFFICIENTS, STATUS] {
        // A version 20 file carrying one of the two.
        let carrying = tmp.path().join("v20_carrying.sfmr");
        let mut with_one = v20_entries.clone();
        with_one.extend(entries.iter().find(|(name, _)| name == entry).cloned());
        write_restamped(&with_one, &carrying);
        let expected = "version 20 .sfmr file must not carry colour_model/point_view_direction_ \
                        entries (introduced in version 21)";
        for (reader, error) in super::every_reader_error(&carrying) {
            let error = error.unwrap_or_else(|| panic!("{entry}: {reader} read it"));
            assert!(error.to_string().contains(expected), "{reader}: {error}");
        }
        assert_refused(&carrying, expected);

        // A file of a version that defines the term without it, which a
        // development build wrote at version 21: the refusal names the entry and what to do.
        let missing = tmp.path().join("missing.sfmr");
        let without: Vec<_> = (entries.iter())
            .filter(|(name, _)| name != entry)
            .cloned()
            .collect();
        write_restamped(&without, &missing);
        assert_refused(
            &missing,
            &format!("the file has no {entry}, which every file of version 21 or later carries"),
        );
        assert_refused(
            &missing,
            "write the reconstruction again from the file it was made from",
        );
    }
}
