// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests of the picture's geometry and of what a [`TermView`] works out, at
//! values computed by hand. What the panel draws of them is tested in
//! `track_view/body/tests/view_direction.rs`.

use super::*;

/// The unit direction `angle` degrees from the normal, toward `azimuth`
/// degrees from `u` to `v`.
fn at_angle(angle: f64, azimuth: f64) -> [f64; 3] {
    let (sin, cos) = angle.to_radians().sin_cos();
    let (across, along) = azimuth.to_radians().sin_cos();
    [sin * along, sin * across, cos]
}

#[track_caller]
fn near<const N: usize>(got: [f64; N], expected: [f64; N]) {
    let close = got.iter().zip(expected).all(|(a, b)| (a - b).abs() < 1e-12);
    assert!(close, "{got:?}, not {expected:?}");
}

/// The distance from the centre is the viewing angle over 90°, `u` is to the
/// right and `v` up, and a view from behind the patch is on the rim.
#[test]
fn a_direction_is_placed_by_its_viewing_angle() {
    near(disc_position([0.0, 0.0, 1.0]), [0.0, 0.0]);
    near(disc_position(at_angle(30.0, 0.0)), [1.0 / 3.0, 0.0]);
    near(disc_position(at_angle(60.0, 90.0)), [0.0, 2.0 / 3.0]);
    near(disc_position(at_angle(45.0, 180.0)), [-0.5, 0.0]);
    near(disc_position(at_angle(90.0, -90.0)), [0.0, -1.0]);
    // 0.6 and 0.8 are the cosine and the sine of the azimuth.
    near(disc_position([0.36, 0.48, -0.8]), [0.6, 0.8]);
    near(disc_position([0.0, 0.0, -1.0]), [1.0, 0.0]);
}

/// The direction shaded at a place is the one a mark there stands for, and
/// there is none outside the disc.
#[test]
fn the_shade_at_a_place_is_that_of_the_direction_marked_there() {
    for (angle, azimuth) in [(0.0, 0.0), (30.0, 20.0), (72.0, 200.0), (89.0, -45.0)] {
        let direction = at_angle(angle, azimuth);
        near(direction_at(disc_position(direction)).unwrap(), direction);
    }
    near(direction_at([0.0, -1.0]).unwrap(), [0.0, -1.0, 0.0]);
    assert_eq!(direction_at([0.8, 0.7]), None);
}

/// Of `[0.6, 0, 0.8]`, whose length is 1, the largest value over the disc is
/// 1, in its own direction, and the smallest −0.6, on the rim opposite; of
/// `[0.6, 0, −0.8]` they are 0.6 and −1, which the disc's rim and its own
/// opposite give. The scale's end is the larger of the two distances from the
/// mean.
#[test]
fn the_scale_ends_at_the_largest_shade_of_the_disc() {
    let end = |term, mean| (largest_shade(term, mean) * 1e6).round() / 1e6;
    assert_eq!(end([0.6, 0.0, 0.8], 0.0), 1.0);
    assert_eq!(end([0.6, 0.0, 0.8], 0.5), 1.1);
    assert_eq!(end([0.6, 0.0, 0.8], 0.1), 0.9);
    assert_eq!(end([0.6, 0.0, -0.8], 0.5), 1.5);
    assert_eq!(end([0.6, 0.0, -0.8], -0.9), 1.5);
    assert_eq!(end([0.0; 3], 0.0), 0.0);
}

/// The hull of a square's corners, a point inside it and one on its edge is
/// the corners; a place is in it or on its edge, or outside. Marks on one
/// line, or fewer than three, have a hull with no inside.
#[test]
fn the_hull_holds_what_is_between_the_marks() {
    let corners = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];
    let mut points = vec![[0.1, 0.2], [0.0, -0.5]];
    points.extend(corners);
    let hull = convex_hull(points);
    assert_eq!(hull, corners);
    for inside in [[0.0, 0.0], [0.5, 0.1], [-0.5, 0.5]] {
        assert!(in_hull(&hull, inside), "{inside:?}");
    }
    for outside in [[0.6, 0.0], [0.0, -0.51], [-0.4, 0.7]] {
        assert!(!in_hull(&hull, outside), "{outside:?}");
    }
    let triangle = convex_hull(vec![[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]]);
    assert!(in_hull(&triangle, [0.4, 0.4]));
    assert!(!in_hull(&triangle, [0.6, 0.6]));
    let line = convex_hull(vec![[0.0, 0.0], [0.2, 0.2], [0.4, 0.4]]);
    assert!(!in_hull(&line, [0.2, 0.2]), "{line:?}");
    assert!(!in_hull(&convex_hull(vec![[0.1, 0.1]]), [0.1, 0.1]));
}

/// The disc of a term along `u` is red on its right and blue on its left, and
/// that of one along `v` red at its top; it is opaque in the hull of the marks
/// and fainter outside it, and clear outside the disc.
#[test]
fn the_disc_is_shaded_by_the_term_and_fainter_outside_the_marks() {
    let side = 40;
    let right_half = [[0.0, -1.0], [1.0, -1.0], [1.0, 1.0], [0.0, 1.0]];
    let along_u = disc_image([1.0, 0.0, 0.0], 0.0, 1.0, &right_half, side);
    let texel = |image: &egui::ColorImage, x: usize, y: usize| image.pixels()[y * side + x];
    // The last texel but one of the middle row is 0.925 of the way to the rim.
    let right = texel(&along_u, 38, 20);
    assert_eq!(right.a(), 255);
    assert!(right.r() > 150 && right.b() < 70, "{right:?}");
    let left = texel(&along_u, 1, 20);
    assert_eq!(left.a(), (255.0_f32 * OUTSIDE_HULL_STRENGTH).round() as u8);
    assert!(left.b() > left.r(), "{left:?}");
    assert_eq!(texel(&along_u, 0, 0), egui::Color32::TRANSPARENT);
    let along_v = disc_image([0.0, 1.0, 0.0], 0.0, 1.0, &right_half, side);
    let (top, bottom) = (texel(&along_v, 20, 1), texel(&along_v, 20, 38));
    assert!(top.r() > top.b(), "{top:?}");
    assert!(bottom.b() > bottom.r(), "{bottom:?}");
    // Less a mean of its own value there, the shade is the ramp's middle.
    let level = disc_image([0.0, 0.0, 0.5], 0.5, 1.0, &right_half, side);
    let centre = texel(&level, 20, 20);
    assert!(centre.r().abs_diff(centre.b()) < 4, "{centre:?}");
}

/// A view of the term `[0.5, −0.25, 1]` from `(0, 0, 1)`, `(0.6, 0, 0.8)`,
/// `(0, 0.8, 0.6)` and, from an image that is not calibrated, behind, and
/// from an image that gives no direction: `1`, `1.1`, `0.4` and `−1` stops.
/// The mean of the calibrated three is `2.5 / 3`.
fn view() -> TermView {
    let row = |direction, calibrated| TermRow {
        direction,
        calibrated,
        kept: true,
        residual: None,
    };
    TermView {
        term: Some([0.5, -0.25, 1.0]),
        line: String::new(),
        opens: true,
        rows: vec![
            row(Some([0.0, 0.0, 1.0]), true),
            row(Some([0.6, 0.0, 0.8]), true),
            row(Some([0.0, 0.8, 0.6]), true),
            row(Some([0.0, 0.0, -1.0]), false),
            row(None, true),
        ],
        evaluating: false,
        mean: Some(2.5 / 3.0),
    }
}

/// A tile seen from where the term says 0.4 stops is brought to the
/// reference's 1 stop by a gain of `2^0.6`, and back by its inverse; the
/// reference's own gain is 1.
#[test]
fn a_tiles_gain_brings_it_to_the_references_direction() {
    let view = view();
    let gain = |observation, reference| view.tile_gain(observation, reference).unwrap();
    assert!((gain(2, 0) - 1.515_716_6).abs() < 1e-6, "{}", gain(2, 0));
    assert!((gain(0, 2) * gain(2, 0) - 1.0).abs() < 1e-6);
    assert_eq!(gain(1, 1), 1.0);
    assert_eq!(view.tile_gain(4, 0), None, "no direction");
    assert_eq!(view.tile_gain(0, 4), None, "no direction");
    let none = TermView { term: None, ..view };
    assert_eq!(none.tile_gain(2, 0), None, "no term");
}

/// The marks' shapes and places, the hull they make, and what each says: the
/// angle, the prediction less the mean, and that an image is not calibrated.
#[test]
fn a_mark_states_its_angle_and_what_the_term_predicts() {
    let view = view();
    let marks = view.marks();
    let shape: Vec<_> = (marks.iter())
        .map(|mark| (mark.observation, mark.behind, mark.calibrated))
        .collect();
    assert_eq!(
        shape,
        [
            (0, false, true),
            (1, false, true),
            (2, false, true),
            (3, true, false)
        ]
    );
    // The hull leaves out the image that is not calibrated, whose mark is on
    // the rim.
    assert_eq!(view.hull().len(), 3);
    assert!(!view.hull().contains(&marks[3].at));
    assert_eq!(
        view.mark_lines(2),
        [
            "Viewing angle: 53.1\u{b0}",
            "Predicted: \u{2212}0.43 stops against the mean of the views"
        ]
    );
    assert_eq!(
        view.mark_name(1, 7, "a.jpg"),
        "View direction of image 7 a.jpg: 36.9\u{b0}, +0.27 stops"
    );
    let behind = view.mark_lines(3);
    assert_eq!(behind.len(), 3, "{behind:?}");
    assert_eq!(behind[0], "Viewing angle: 180.0\u{b0}, behind the patch");
    assert!(behind[2].starts_with("Not calibrated"), "{behind:?}");
    assert!(view.mark_name(3, 1, "b").ends_with(", not calibrated"));

    let mut dropped = view.clone();
    dropped.rows[1].kept = false;
    assert_eq!(dropped.hull().len(), 2, "a row that is out makes no hull");
    let lines = dropped.mark_lines(1);
    assert!(lines[2].starts_with("Not in the track"), "{lines:?}");
    // With no term a mark still says where it was seen from.
    dropped.term = None;
    dropped.mean = None;
    assert_eq!(dropped.mark_lines(0), ["Viewing angle: 0.0\u{b0}"]);
}

/// A residual of `level` stops, with a chroma of 0.25.
fn residual(level: f32) -> ColourResidual {
    ColourResidual {
        stops_rgb: [level; 3],
        level_stops: level,
        chroma_stops: 0.25,
        level_uncertainty_stops: 0.0625,
        chroma_uncertainty_stops: 0.125,
        read_texels: 576,
        view_count: 4,
    }
}

/// A mark is filled with the disc's colour at what its photograph shows: the
/// prediction less the mean, `1 − 2.5 / 3` stops in the first view, plus the
/// level of its residual. One with no residual, and any on a disc with no
/// shade, keeps the marks' yellow, and one of an image that is not calibrated
/// is empty.
#[test]
fn a_mark_is_filled_by_what_its_photograph_shows() {
    let mut view = view();
    view.rows[0].residual = Some(Ok(residual(0.5)));
    view.rows[1].residual = Some(Err(NoColourResidualReason::NoTexelRead));
    view.rows[3].residual = Some(Err(NoColourResidualReason::ImageNotCalibrated));
    let fill = |view: &TermView, end| -> Vec<Option<egui::Color32>> {
        view.marks().iter().map(|mark| mark.fill(end)).collect()
    };
    let shown = shade_colour(1.0 - 2.5 / 3.0 + 0.5, 2.0);
    assert_ne!(shown, shade_colour(1.0 - 2.5 / 3.0, 2.0));
    assert_ne!(shown, shade_colour(1.5, 2.0));
    let yellow = Some(MARK_FILL);
    assert_eq!(fill(&view, Some(2.0)), [Some(shown), yellow, yellow, None]);
    for no_scale in [None, Some(0.0)] {
        assert_eq!(fill(&view, no_scale), [yellow, yellow, yellow, None]);
    }
    // Past the ends of the scale a mark has the colour of the end.
    view.rows[0].residual = Some(Ok(residual(-9.0)));
    assert_eq!(
        fill(&view, Some(2.0))[0],
        Some(shade_colour(-2.0, 2.0)),
        "past the scale"
    );
    view.term = None;
    view.mean = None;
    assert_eq!(fill(&view, None)[0], yellow, "no term");
}

/// A mark's hover states the residual after the prediction, or why there is
/// none; an image that is not calibrated is said once.
#[test]
fn a_mark_states_its_residual_after_the_prediction() {
    let mut view = view();
    view.rows[2].residual = Some(Ok(residual(-0.5)));
    assert_eq!(
        view.mark_lines(2),
        [
            "Viewing angle: 53.1\u{b0}",
            "Predicted: \u{2212}0.43 stops against the mean of the views",
            "Residual: \u{2212}0.50 \u{b1} 0.06 stops level, 0.25 \u{b1} 0.12 chroma"
        ]
    );
    assert_eq!(
        view.mark_name(2, 7, "a.jpg"),
        "View direction of image 7 a.jpg: 53.1\u{b0}, \u{2212}0.43 stops, residual \
         \u{2212}0.50 \u{b1} 0.06"
    );
    view.rows[2].residual = Some(Err(NoColourResidualReason::NoTexelRead));
    let lines = view.mark_lines(2);
    assert_eq!(lines.len(), 3, "{lines:?}");
    assert!(
        lines[2].starts_with("No colour residual: no texel of the patch"),
        "{lines:?}"
    );
    let before = view.mark_lines(3);
    view.rows[3].residual = Some(Err(NoColourResidualReason::ImageNotCalibrated));
    assert_eq!(view.mark_lines(3), before);
}

/// Where there is no mean, no text speaks of one: with a term and no
/// calibrated view the prediction is the term's own value, and with no term
/// there is none.
#[test]
fn no_text_speaks_of_a_mean_there_is_none_of() {
    let mut view = view();
    assert!(view.colour_hover().contains("its mean over the views"));
    view.mean = None;
    view.rows[1].calibrated = false;
    view.rows[1].kept = false;
    let uncalibrated = "Not calibrated: its colours are not known to the model";
    assert_eq!(
        view.mark_lines(1),
        [
            "Viewing angle: 36.9\u{b0}",
            "Predicted: +1.10 stops from the term's zero, with no calibrated view in the track to \
             take a mean of",
            uncalibrated,
            "Not in the track"
        ]
    );
    let faint = "since the track has no view of a calibrated image.";
    assert!(view.colour_hover().ends_with(faint));
    assert!(!view.colour_hover().contains("mean"));
    view.term = None;
    assert_eq!(
        view.mark_lines(1),
        [
            "Viewing angle: 36.9\u{b0}",
            uncalibrated,
            "Not in the track"
        ]
    );
    assert!(view.colour_hover().contains("no colour"));
}

/// The disc uploaded for a view is shaded by the term less the mean: at the
/// normal, where [`view`]'s term is 1, it is `1 − 2.5 / 3` stops, on a scale
/// that ends at the mean less the term's smallest value, the `0.559` stops
/// across the patch.
#[test]
fn the_disc_drawn_is_less_the_mean() {
    let ctx = egui::Context::default();
    let drawn = DrawnDisc::of(&ctx, &view());
    let (texture, end) = drawn.0.as_ref().expect("a term");
    let expected_end = 2.5 / 3.0 + 0.5_f64.hypot(0.25);
    assert!((end - expected_end).abs() < 1e-6, "{end}");
    let mut deltas = ctx.tex_manager().write().take_delta();
    let egui::ImageData::Color(image) = deltas.set[&texture.id()][0].image.clone();
    deltas.clear();
    // The texel up and right of the centre, in the hull of the marks.
    let texel = image.pixels()[(DISC_TEXELS / 2 - 1) * DISC_TEXELS + DISC_TEXELS / 2];
    let expected = shade_colour(1.0 - 2.5 / 3.0, expected_end);
    for k in 0..4 {
        let (got, wanted) = (texel.to_array()[k], expected.to_array()[k]);
        assert!(got.abs_diff(wanted) <= 4, "{texel:?}, not {expected:?}");
    }
}

/// The sign is always printed, but for a value that rounds to zero.
#[test]
fn stops_are_printed_with_their_sign() {
    let printed = [0.124, -0.4, 0.004, -0.004].map(signed_stops);
    assert_eq!(printed, ["+0.12", "\u{2212}0.40", "0.00", "0.00"]);
}
