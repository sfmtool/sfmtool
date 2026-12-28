// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The points' view-direction terms on the wire: `get_scene`'s count,
//! `get_point`'s block, `find_points`' two columns and `get_colour_model`'s
//! histogram.

use super::find_points::answered;
use super::*;
use crate::state::edits::colour_model_tests::{
    calibrated_demo, colour_state_of, with_direction_terms, with_images_not_calibrated,
};

/// Terms on three points of the demo scene, one of them fitted at zero.
const TERMS: [(usize, [f32; 3]); 3] = [
    (9, [0.0, 0.72, 0.96]),
    (4, [0.3, 0.4, 0.0]),
    (6, [0.0, 0.0, 0.0]),
];

#[test]
fn the_reads_report_the_points_view_direction_terms() {
    let (mut state, _) = colour_state_of(with_direction_terms(calibrated_demo(), &TERMS));
    let mut viewer = Viewer3D::new();
    let scene = call(&mut state, &mut viewer, "get_scene", json!({}));
    let model = &scene["scene"][0]["colour_model"];
    assert_eq!(model["points_with_view_direction_term"], 3, "{model}");

    let mut term = |point: u32| {
        let point = json!({ "point": point });
        call(&mut state, &mut viewer, "get_point", point)["view_direction_term"].clone()
    };
    assert_eq!(term(0), Value::Null);
    let zero = json!({
        "coefficients_stops": [0.0, 0.0, 0.0], "size_stops": 0.0, "range_stops": 0.0,
    });
    assert_eq!(term(6), zero);
    let nine = term(9);
    assert_eq!(nine["coefficients_stops"], json!([0.0, 0.72, 0.96]));
    assert_eq!(nine["size_stops"], 1.2);
    let range = nine["range_stops"].as_f64().expect("calibrated views");
    assert!(range > 0.0 && range < 2.4, "{nine}");

    let found = answered(
        &mut state,
        &mut viewer,
        json!({
            "bounds": [{ "column": "view_direction_term_size_stops", "min": 0 }],
            "order_by": { "column": "view_direction_term_range_stops", "descending": true },
            "columns": ["view_direction_term_size_stops", "view_direction_term_range_stops"],
        }),
    );
    let rows = found["points"].as_array().expect("points");
    assert_eq!((&found["matched"], rows.len()), (&json!(3), 3), "{found}");
    let row = rows.iter().find(|row| row["index"] == 9).expect("point 9");
    assert_eq!(row["view_direction_term_size_stops"], nine["size_stops"]);
    assert_eq!(row["view_direction_term_range_stops"], nine["range_stops"]);
    assert_eq!(rows[2]["index"], 6, "the zero range is last: {found}");

    let points = call(&mut state, &mut viewer, "get_colour_model", json!({}))["points"].clone();
    let count = calibrated_demo().point_count();
    assert_eq!(points["with_view_direction_term"], 3);
    assert_eq!(points["without_view_direction_term"], count - 3);
    let few = points["with_too_few_calibrated_views"].as_u64();
    let few = few.expect("the fit's min_views is stated");
    assert!(few > 0 && few < count as u64 - 3, "{points}");
    let histogram = &points["histograms"]["view_direction_term_size_stops"];
    assert_eq!(histogram["edges"], json!([0.0, 0.5, 1.0, 1.5, 2.0]));
    assert_eq!(histogram["counts"], json!([1, 1, 1, 0]));
    let mean = histogram["mean"].as_f64().unwrap();
    assert!((mean - 1.7 / 3.0).abs() < 1e-6, "{mean}");
}

/// A term whose point has no view of a calibrated image keeps its size and has
/// no range.
#[test]
fn a_term_with_no_calibrated_view_has_no_range() {
    let recon = with_direction_terms(calibrated_demo(), &TERMS);
    let seen = recon.observations_for_point(9).unwrap().iter();
    let seen: Vec<usize> = seen.map(|o| o.image_index as usize).collect();
    assert!(seen.len() < 5, "one image is left calibrated: {seen:?}");
    let (mut state, _) = colour_state_of(with_images_not_calibrated(&recon, &seen));
    let mut viewer = Viewer3D::new();
    let point = call(&mut state, &mut viewer, "get_point", json!({ "point": 9 }));
    let term = &point["view_direction_term"];
    assert_eq!(
        (&term["size_stops"], &term["range_stops"]),
        (&json!(1.2), &Value::Null)
    );
}
