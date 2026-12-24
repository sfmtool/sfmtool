// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use nalgebra::{Rotation3, Vector3};
use ndarray::Array2;

use super::test_support::{stops_from, test_figures, with_test_view_direction_terms};
use super::*;
use crate::progress::Progress;
use crate::reconstruction::colour_model::StoredColourModel;
use crate::reconstruction::data::test_support::with_test_patch_surface;
use crate::reconstruction::EditedReconstruction;
use crate::Se3Transform;

/// The directions the predictions are compared from.
fn directions() -> [Vector3<f64>; 4] {
    [
        Vector3::x(),
        Vector3::y(),
        Vector3::z(),
        Vector3::new(0.48, -0.6, 0.64),
    ]
}

/// The demo with patch frames, a term on every point but point 2, which has
/// no patch, and point 4, which is at infinity.
fn termed(points: usize) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(points);
    recon.point_set.points[4].w = 0.0;
    with_test_patch_surface(&mut recon, 2);
    recon.point_set.patch_surface = None;
    recon.rebuild_derived_fields();
    let recon = with_test_view_direction_terms(&recon);
    for p in 0..points {
        let has = p != 2 && p != 4;
        assert_eq!(recon.point_set.view_direction_term(p).is_some(), has);
    }
    recon
}

/// `recon` with every patch frame turned by `turn`.
fn turned(recon: &SfmrReconstruction, turn: &Rotation3<f64>) -> SfmrReconstruction {
    let mut out = recon.clone_for_edit();
    let set = &mut out.point_set;
    for column in [&mut set.patch_u_halfvec_xyz, &mut set.patch_v_halfvec_xyz] {
        for mut row in column.as_mut().unwrap().outer_iter_mut() {
            let turned = turn * Vector3::new(row[0], row[1], row[2]).map(f64::from);
            (0..3).for_each(|a| row[a] = turned[a] as f32);
        }
    }
    set.carry_patch_surface_in_place(
        &recon.point_set,
        PatchFrameEdit::Compared,
        &Progress::none(),
    )
    .unwrap();
    out
}

fn saved_and_read(recon: &SfmrReconstruction) -> SfmrReconstruction {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("recon.sfmr");
    recon.save(&path, &Progress::none()).unwrap();
    SfmrReconstruction::from_sfmr_data(sfmtool_sfmr_format::read_sfmr(&path).unwrap()).unwrap()
}

#[test]
fn a_turned_frame_turns_the_coefficients_and_keeps_every_prediction() {
    let recon = termed(8);
    let turn = Rotation3::from_axis_angle(
        &nalgebra::Unit::new_normalize(Vector3::new(0.3, -0.5, 0.8)),
        0.9,
    );
    let out = turned(&recon, &turn);
    let read = saved_and_read(&out);
    for p in [0, 1, 3, 5, 6, 7] {
        let was = recon.point_set.view_direction_term(p).unwrap();
        let is = out.point_set.view_direction_term(p).unwrap();
        assert!((0..3).any(|a| (was[a] - is[a]).abs() > 0.05), "point {p}");
        for d in directions() {
            let expected = stops_from(&recon.point_set, p, &d).unwrap();
            let held = stops_from(&out.point_set, p, &d).unwrap();
            assert!((held - expected).abs() < 1e-6, "point {p} from {d}");
            // Stored as float16, each coefficient, under 1 here, is within
            // 2^-12 of what it was.
            let stored = stops_from(&read.point_set, p, &d).unwrap();
            assert!((stored - expected).abs() < 3.0 / 4096.0, "point {p}");
        }
    }
    for p in [2, 4] {
        assert_eq!(out.point_set.view_direction_term(p), None);
    }
}

#[test]
fn the_rule_keeps_turns_or_drops_a_term_by_the_change_of_its_frame() {
    use PatchFrameEdit::{Compared, MovedAtAngularSize, PositiveSimilarity, Reflection};
    let old = StoredPatchFrame {
        position: [0.5, -0.25, 3.0],
        w: 1.0,
        u: [0.1, 0.0, 0.0],
        v: [0.0, 0.2, 0.0],
    };
    let term = [0.3f32, -0.7, 0.11];
    let carry =
        |new: &StoredPatchFrame, edit| carry_view_direction_term(Some(term), &old, new, edit);
    // A centre that moves alone, along the normal or along the surface,
    // keeps the same bits.
    let moved = StoredPatchFrame {
        position: [1.5, -0.25, 7.0],
        ..old
    };
    for edit in [Compared, MovedAtAngularSize, PositiveSimilarity] {
        assert_eq!(carry(&moved, edit), Some(term));
    }
    assert_eq!(carry(&moved, Reflection), Some([0.3, -0.7, -0.11]));
    // Another size along either axis is another piece of surface, unless the
    // edit says the size follows the distance.
    for (u, v) in [(1.001f32, 1.0f32), (1.0, 0.999), (2.0, 2.0)] {
        let sized = StoredPatchFrame {
            u: old.u.map(|c| c * u),
            v: old.v.map(|c| c * v),
            ..old
        };
        assert_eq!(carry(&sized, Compared), None, "{u} {v}");
        let kept = carry(&sized, MovedAtAngularSize).unwrap();
        for a in 0..3 {
            assert!((kept[a] - term[a]).abs() < 1e-6);
        }
    }
    // The rounding of a component is no change of size.
    let rounded = StoredPatchFrame {
        u: [f32::from_bits(0.1f32.to_bits() + 1), 0.0, 0.0],
        ..old
    };
    assert!(carry(&rounded, Compared).is_some());
    // Seen from behind, the normal turns over.
    let behind = StoredPatchFrame {
        u: old.u.map(|c| -c),
        ..old
    };
    let flipped = carry(&behind, Compared).unwrap();
    for (a, expected) in [-0.3f32, -0.7, -0.11].into_iter().enumerate() {
        assert!((flipped[a] - expected).abs() < 1e-6, "{flipped:?}");
    }
    // No term at infinity or without a normal, before or after the edit.
    let infinite = StoredPatchFrame { w: 0.0, ..old };
    let flat = StoredPatchFrame { v: old.u, ..old };
    let missing = StoredPatchFrame {
        u: [0.0; 3],
        v: [0.0; 3],
        ..old
    };
    for edit in [Compared, MovedAtAngularSize, PositiveSimilarity, Reflection] {
        for bad in [&infinite, &flat, &missing] {
            assert_eq!(carry(bad, edit), None);
            assert_eq!(carry_view_direction_term(Some(term), bad, &old, edit), None);
        }
        assert_eq!(carry_view_direction_term(None, &old, &old, edit), None);
    }
}

#[test]
fn a_turn_to_a_coefficient_float16_cannot_hold_drops_the_term() {
    let mut recon = termed(8);
    // An eighth of a turn about the normal of point 0 takes `(b, b, 0)` to
    // `(√2 b, 0, 0)`: 84,853 for 60,000, and 56,569 for 40,000.
    let normal = {
        let f = recon.point_set.stored_patch_frame(0).unwrap();
        let (u, v) = (f.u.map(f64::from), f.v.map(f64::from));
        Vector3::from(u).cross(&Vector3::from(v))
    };
    let turn = Rotation3::from_axis_angle(
        &nalgebra::Unit::new_normalize(normal),
        std::f64::consts::FRAC_PI_4,
    );
    for (b, kept) in [(60_000.0f32, false), (40_000.0, true)] {
        let mut columns = recon.point_set.view_direction_term_columns();
        for (a, value) in [b, b, 0.0].into_iter().enumerate() {
            columns.coefficients[[0, a]] = value;
        }
        recon.set_view_direction_terms(&columns).unwrap();
        // Both are values a file holds as they are.
        assert!(saved_and_read(&recon)
            .point_set
            .view_direction_term(0)
            .is_some());
        let out = turned(&recon, &turn);
        assert_eq!(out.point_set.view_direction_term(0).is_some(), kept, "{b}");
        assert!(out.point_set.view_direction_term(1).is_some());
        // What the rule leaves, a save takes.
        let read = saved_and_read(&out);
        assert_eq!(read.point_set.view_direction_term(0).is_some(), kept, "{b}");
        if kept {
            let largest = out.point_set.view_direction_term(0).unwrap()[0];
            assert!((largest - 56_568.543).abs() < 0.1, "{largest}");
        }
    }
}

#[test]
fn a_similarity_keeps_the_terms_and_a_reflection_turns_the_normal_over() {
    let recon = termed(8);
    let similarity = Se3Transform {
        rotation: crate::RotQuaternion::from_axis_angle(Vector3::new(0.3, -0.2, 0.9), 1.1).unwrap(),
        translation: Vector3::new(1.0, 2.0, -3.0),
        scale: 2.5,
    };
    let axis = nalgebra::Unit::new_normalize(Vector3::new(0.3, -0.2, 0.9));
    let turn = Rotation3::from_axis_angle(&axis, 1.1);
    for scale in [2.5, -1.5] {
        let moved = recon.apply_se3_transform(&Se3Transform {
            scale,
            ..similarity.clone()
        });
        for p in 0..8 {
            for d in directions() {
                let expected = stops_from(&recon.point_set, p, &d);
                let is = stops_from(&moved.point_set, p, &(turn * d * scale.signum()));
                match (expected, is) {
                    (Some(expected), Some(is)) => {
                        assert!((expected - is).abs() < 1e-6, "{scale}: point {p}")
                    }
                    (expected, is) => assert_eq!(expected, is, "{scale}: point {p}"),
                }
            }
        }
        assert_eq!(moved.view_direction_figures(), Some(&test_figures()));
    }
}

#[test]
fn the_terms_move_with_their_points() {
    let recon = termed(12);
    let term = |r: &SfmrReconstruction, p: usize| r.point_set.view_direction_term(p);
    // Every third point taken out.
    let mask: Vec<bool> = (0..12).map(|p| p % 3 != 1).collect();
    let kept: Vec<usize> = (0..12).filter(|&p| mask[p]).collect();
    let filtered = recon.filter_points_by_mask(&mask);
    for (q, &p) in kept.iter().enumerate() {
        assert_eq!(term(&filtered, q), term(&recon, p), "point {q}");
    }
    // Images reordered and one dropped.
    let subset = recon
        .subset_by_image_indices(&[5, 3, 1, 0, 2, 4, 6], true)
        .unwrap();
    assert!(subset.point_set.has_view_direction_terms());
    for (q, point) in subset.point_set.points.iter().enumerate() {
        let p = (0..12)
            .find(|&p| recon.point_set.points[p].position == point.position)
            .unwrap();
        assert_eq!(term(&subset, q), term(&recon, p), "point {q}");
    }
    // Points in another order, with a new one among them.
    let old = &recon.point_set;
    let rows = [Some(7), None, Some(2), Some(3), Some(0)];
    let mut new = old.clone();
    new.points = rows
        .iter()
        .map(|r| old.points[r.unwrap_or(1)].clone())
        .collect();
    let select = |a: &Option<Array2<f32>>| {
        let a = a.as_ref().unwrap();
        Some(a.select(ndarray::Axis(0), &rows.map(|r| r.unwrap_or(1))))
    };
    new.patch_u_halfvec_xyz = select(&old.patch_u_halfvec_xyz);
    new.patch_v_halfvec_xyz = select(&old.patch_v_halfvec_xyz);
    new.carry_view_direction_terms(old, &rows, PatchFrameEdit::Compared);
    assert_eq!(
        new.view_direction_terms.unwrap(),
        [
            term(&recon, 7),
            None,
            None,
            term(&recon, 3),
            term(&recon, 0)
        ]
    );
    // Only points without a term left: no column.
    let only: Vec<bool> = (0..12).map(|p| p == 2 || p == 4).collect();
    let none = recon.filter_points_by_mask(&only);
    assert_eq!(none.point_set.view_direction_terms, None);
    assert_eq!(none.view_direction_figures(), None);
    assert_eq!(saved_and_read(&none).view_direction_figures(), None);
}

#[test]
fn an_edited_value_carries_the_terms_of_the_points_it_replaces() {
    let recon = Arc::new(termed(8));
    let mut edited = EditedReconstruction::new(Arc::clone(&recon));
    let term = |e: &EditedReconstruction, i: u32| e.point(i).unwrap().view_direction_term();
    let old = |p: usize| recon.point_set.view_direction_term(p);
    // One observation fewer.
    let mut fewer = edited.point(0).unwrap().to_record();
    fewer.observations.pop();
    let at_0 = edited.replace_point(0, fewer).unwrap();
    // The frame a half turn about its normal.
    let mut half = edited.point(1).unwrap().to_record();
    for axis in [&mut half.patch_u_halfvec, &mut half.patch_v_halfvec] {
        *axis = axis.map(|a| a.map(|c| -c));
    }
    let at_1 = edited.replace_point(1, half).unwrap();
    // Twice the size.
    let mut grown = edited.point(3).unwrap().to_record();
    grown.patch_u_halfvec = grown.patch_u_halfvec.map(|u| u.map(|c| 2.0 * c));
    let at_3 = edited.replace_point(3, grown).unwrap();
    // A merge, and a new point.
    let same = edited.point(5).unwrap().to_record();
    let added = edited.add_point(same.clone()).unwrap();
    let at_5 = edited.replace_point_by(5, same, None).unwrap();
    edited.delete_point(6).unwrap();

    let [a, b, c] = old(1).unwrap();
    let expected = [
        (at_0, old(0)),
        (at_1, Some([-a, -b, c])),
        (at_3, None),
        (at_5, None),
        (added, None),
        (2, None),
        (4, None),
        (7, old(7)),
    ];
    let (mat, map) = edited.materialize();
    let mat = EditedReconstruction::new(Arc::new(mat));
    let map = crate::reconstruction::PointMap::Rows(map);
    for (index, expected) in expected {
        let at = map.forward(index).unwrap();
        for is in [term(&edited, index), term(&mat, at)] {
            match (is, expected) {
                (Some(is), Some(expected)) => assert!(
                    (0..3).all(|a| (is[a] - expected[a]).abs() < 1e-6),
                    "index {index}: {is:?}"
                ),
                (is, expected) => assert_eq!(is, expected, "index {index}"),
            }
        }
    }
    assert_eq!(mat.point_count(), 8);
}

#[test]
fn columns_the_format_refuses_leave_the_value_as_it_was() {
    let recon = termed(8);
    let refused = |recon: &SfmrReconstruction, columns: &ViewDirectionTermColumns, needle: &str| {
        let mut out = recon.clone();
        let error = out.set_view_direction_terms(columns).unwrap_err();
        assert!(error.to_string().contains(needle), "{error}");
        assert_eq!(
            out.point_set.view_direction_terms,
            recon.point_set.view_direction_terms
        );
    };
    let one = |p: usize, b: f32| {
        let mut columns = ViewDirectionTermColumns::not_fitted(8);
        columns.status[p] = ViewDirectionStatus::Fitted.code();
        columns.coefficients[[p, 0]] = b;
        columns
    };
    recon
        .clone()
        .set_view_direction_terms(&one(0, 0.5))
        .unwrap();
    refused(&recon, &one(4, 0.5), "infinity");
    refused(&recon, &one(2, 0.5), "frame");
    refused(&recon, &one(0, f32::NAN), "finite");
    // Finite as float32 and not as the float16 a file holds.
    refused(&recon, &one(0, 1.0e6), "finite");
    let mut short = one(0, 0.5);
    short.status = ndarray::Array1::zeros(7);
    refused(&recon, &short, "7");
    let mut unfitted = one(0, 0.5);
    unfitted.status[0] = 0;
    unfitted.status[1] = 1;
    refused(&recon, &unfitted, "point 0");
    // No figures to have been fitted under: not calibrated, and calibrated
    // with none stated.
    let identity = SfmrReconstruction::with_colour_model(
        &recon,
        StoredColourModel::identity(recon.image_count(), recon.camera_count()),
    )
    .unwrap();
    refused(&identity, &one(0, 0.5), "view_direction_term");
    // Every point not fitted needs none, and clears the terms.
    let mut cleared = recon.clone();
    cleared
        .set_view_direction_terms(&ViewDirectionTermColumns::not_fitted(8))
        .unwrap();
    assert_eq!(cleared.point_set.view_direction_terms, None);
}

#[test]
fn the_terms_go_with_the_calibration_they_were_fitted_with() {
    let recon = termed(8);
    let model = recon.colour_model();
    // A model whose record holds the figures keeps the terms; the same
    // records without the figures, and no model, do not.
    let kept = recon.with_colour_model(model.clone()).unwrap();
    assert_eq!(
        kept.point_set.view_direction_terms,
        recon.point_set.view_direction_terms
    );
    let without = model.with_view_direction_figures(None).unwrap();
    let dropped = recon.with_colour_model(without).unwrap();
    assert_eq!(dropped.point_set.view_direction_terms, None);
    let mut other = test_figures();
    other.leftover_stops = 0.03125;
    let another = model.with_view_direction_figures(Some(other)).unwrap();
    let dropped = recon.with_colour_model(another).unwrap();
    assert_eq!(dropped.point_set.view_direction_terms, None);
    let (dropped, _) = recon.drop_colour_model();
    assert_eq!(dropped.point_set.view_direction_terms, None);
    assert_eq!(dropped.view_direction_figures(), None);
    // An image subset keeps them while a calibrated image is left.
    let calibrated = |i: &u32| model.model().images()[*i as usize].calibrated;
    let (with, none): (Vec<u32>, Vec<u32>) = (0..recon.image_count() as u32).partition(calibrated);
    let left = recon.subset_by_image_indices(&with, false).unwrap();
    assert!(left.point_set.has_view_direction_terms());
    let left = recon.subset_by_image_indices(&none, false).unwrap();
    assert!(left.colour_model().calibration().is_none());
    assert_eq!(left.point_set.view_direction_terms, None);
}

#[test]
fn a_save_and_a_load_keep_the_terms_and_their_figures() {
    let recon = termed(8);
    let read = saved_and_read(&recon);
    assert_eq!(
        read.point_set.view_direction_terms,
        recon.point_set.view_direction_terms
    );
    assert_eq!(read.view_direction_figures(), Some(&test_figures()));
    assert!(read.point_set.view_direction_term_columns().status[2] == 0);
    // Figures no point has a term for are not stored.
    let mut cleared = recon.clone();
    cleared.point_set.view_direction_terms = None;
    let read = saved_and_read(&cleared);
    let record = read.colour_model().calibration().unwrap();
    assert_eq!(record.view_direction_term, None);
}
