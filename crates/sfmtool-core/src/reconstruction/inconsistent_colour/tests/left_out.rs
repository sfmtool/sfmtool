// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The left-out views: judged against the views that are not left out, and
//! no part of what those are judged against.

use super::*;
use crate::reconstruction::PointConstraintColumns;
use crate::{NO_REFERENCE_IMAGE, POINT_CONSTRAINT_FREE, POINT_CONSTRAINT_HELD};

/// `views` with those `left_out` picks by their row left out.
fn leaving_out(views: &[View], left_out: impl Fn(usize) -> bool) -> Vec<View> {
    let mut views = views.to_vec();
    for view in &mut views {
        view.left_out = left_out(view.row);
    }
    views
}

/// The views of `views` that `left_out` does not pick.
fn without(views: &[View], left_out: impl Fn(usize) -> bool) -> Vec<View> {
    (views.iter())
        .filter(|view| !left_out(view.row))
        .cloned()
        .collect()
}

fn run_leaving_out(
    recon: &SfmrReconstruction,
    pixels: &[Pixels],
    left_out_views: &[bool],
    options: &ClearInconsistentColourOptions,
) -> (SfmrReconstruction, ClearInconsistentColourReport) {
    let photographs = Photographs::new(recon, pixels);
    clear_inconsistent_colour_at_views(
        recon,
        &photographs.views(),
        Some(left_out_views),
        test_pool(),
        options,
        &Progress::none(),
    )
    .unwrap()
}

/// One flag per observation of `recon`, set for the rows in `rows`.
fn flags(recon: &SfmrReconstruction, rows: &[usize]) -> Vec<bool> {
    (0..recon.point_set.tracks.len())
        .map(|row| rows.contains(&row))
        .collect()
}

#[test]
fn the_flags_of_the_other_views_are_those_without_the_left_out_ones() {
    // Eleven views of a step edge. Of the five that are left in, two hold a
    // block, one stronger than the other. The six that are left out are
    // further away, so softer, and most of them show another colour, so in the
    // consensus, in the blur the views are compared at and in the count of the
    // views flagged at once they would each make a difference.
    let left_out = |row: usize| row >= 5;
    let views: Vec<View> = (0..11)
        .map(|row| {
            let mut view = tile(row, |y, x| {
                let edge = if x < 12 { 60.0 } else { 180.0 };
                let block = (4..12).contains(&y) && (3..10).contains(&x);
                let own = 0.4 * ((row * 7 + y * 5 + x * 3) % 9) as f32;
                match row {
                    3 if block => [edge + 30.0 + own; 3],
                    4 if block => [edge + 20.0 + own; 3],
                    7.. => [230.0 - own; 3],
                    _ => [edge + own; 3],
                }
            });
            if left_out(row) {
                view.scale = 0.25;
            }
            view
        })
        .collect();
    let flagged = |views: &[View]| {
        let refs: Vec<&View> = views.iter().collect();
        flag_views(&refs, None, R, &UNIT_MODEL, 9.0, 4)
    };
    let all = flagged(&leaving_out(&views, left_out));
    let alone = flagged(&without(&views, left_out));
    for row in 0..5 {
        assert_eq!(all.flag[row], alone.flag[row], "view {row}");
        assert_eq!(all.compared[row].q, alone.compared[row].q, "view {row}");
        assert_eq!(count(&all.flag[row]) > 0, row == 3 || row == 4, "{row}");
    }
    // Each left-out view that shows another colour is flagged all over.
    for row in 7..11 {
        assert!(count(&all.flag[row]) > R * R / 2, "view {row}");
    }
    // With none left out the others are read otherwise.
    let none = flagged(&views);
    assert_ne!(none.compared[0].q, all.compared[0].q);

    // Two views with a block and two without, of which the rule flags the
    // first of the four, then the other that agrees with it. Eight left-out
    // views differ from them all over: were they flagged in the same turns,
    // or counted in the third of the views flagged in one, the four would be
    // flagged otherwise.
    let left_out = |row: usize| row >= 4;
    let views: Vec<View> = (0..12)
        .map(|row| {
            tile(row, |y, x| {
                let block = (4..14).contains(&y) && (4..14).contains(&x);
                match row {
                    0 | 1 if block => [160.0; 3],
                    0..4 => [100.0; 3],
                    _ => [230.0; 3],
                }
            })
        })
        .collect();
    let all = flagged(&leaving_out(&views, left_out));
    let alone = flagged(&without(&views, left_out));
    for row in 0..4 {
        assert_eq!(count(&alone.flag[row]) > 0, row < 2, "{row}");
        assert_eq!(all.flag[row], alone.flag[row], "view {row}");
    }
}

#[test]
fn the_two_views_left_in_a_point_follow_the_rule_of_a_two_view_point() {
    let block = |y: usize, x: usize| (8..14).contains(&y) && (8..14).contains(&x);
    let views = [
        tile(0, |_, _| [200.0; 3]),
        tile(1, |_, _| [100.0; 3]),
        tile(2, |y, x| if block(y, x) { [200.0; 3] } else { [100.0; 3] }),
    ];
    let options = ClearInconsistentColourOptions::default();
    let judge = |left_out: &[usize], reference: usize| {
        let views = leaving_out(&views, |row| left_out.contains(&row));
        judge_point(
            &point_read(views, Some(reference)),
            R,
            &UNIT_MODEL,
            1.0,
            1,
            &options,
        )
    };
    // Of the two left in, the flags go to the one that is not the reference.
    for (reference, other) in [(1, 2), (2, 1)] {
        let judged = judge(&[0], reference);
        assert!(judged.not_judged.is_empty());
        assert_eq!(judged.views[reference].flagged_texels, 0);
        assert_eq!(judged.views[other].flagged_texels, 36);
        assert_eq!(judged.views[0].decision, ColourDecision::Retired);
    }
    // With one left in, the others are judged against it and it is not
    // judged; with none, no view is.
    let too_few = NotJudgedReason::TooFewCalibratedViews;
    let judged = judge(&[0, 2], 1);
    assert_eq!(judged.not_judged, vec![(1, too_few)]);
    let rows: Vec<(usize, u32)> = (judged.views.iter())
        .map(|view| (view.row, view.flagged_texels))
        .collect();
    assert_eq!(rows, vec![(0, 576), (2, 36)]);
    let judged = judge(&[0, 1, 2], 1);
    assert!(judged.views.is_empty());
    assert_eq!(
        judged.not_judged,
        vec![(0, too_few), (1, too_few), (2, too_few)]
    );
}

#[test]
fn the_term_of_a_point_is_fitted_to_the_views_that_are_not_left_out() {
    // Seven views on a trend with the direction, one of them brighter by a
    // stop, which is left out.
    const GLARE: usize = 3;
    let left_out = |row: usize| row == GLARE;
    let bright = |row: usize| if row == GLARE { 1.0 } else { 0.0 };
    let views = views_from(&spread_directions(7), |row, d| trend(d) + bright(row));
    let mut all = leaving_out(&views, left_out);
    assert!(term_model().take_terms(&mut all, R));
    let mut alone = without(&views, left_out);
    assert!(term_model().take_terms(&mut alone, R));
    let kept = without(&all, left_out);
    for (view, expected) in kept.iter().zip(&alone) {
        assert!(expected.direction_term.is_some());
        assert_eq!(view.direction_term, expected.direction_term);
    }
    // The left-out view's term is fitted to those six, in its own direction:
    // the one a view that shows the trend there and is left out is given.
    let term = all[GLARE].direction_term.unwrap();
    let mut good = leaving_out(
        &views_from(&spread_directions(7), |_, d| trend(d)),
        left_out,
    );
    assert!(term_model().take_terms(&mut good, R));
    assert_eq!(good[GLARE].direction_term, Some(term));
    // It is found to differ, and nothing else is.
    let options = ClearInconsistentColourOptions::default();
    let judged = judge_point(
        &point_read(all, None),
        R,
        &TERM_ERROR_MODEL,
        9.0,
        4,
        &options,
    );
    for view in &judged.views {
        assert_eq!(view.flagged_texels > 0, view.row == GLARE, "{}", view.row);
    }

    // The fewest views a term needs are not enough with one of them left out,
    // whichever it is.
    let fewest = views_from(&spread_directions(MIN_TERM_VIEWS), |_, d| trend(d));
    assert!(term_model().take_terms(&mut fewest.clone(), R));
    for one in 0..MIN_TERM_VIEWS {
        let mut views = leaving_out(&fewest, |row| row == one);
        assert!(!term_model().take_terms(&mut views, R));
        assert!(views.iter().all(|view| view.direction_term.is_none()));
    }
}

#[test]
fn a_left_out_view_is_judged_and_the_others_as_if_it_were_not_held() {
    let [_, on] = term_off_and_on();
    let figures = ViewDirectionTermFigures {
        min_views: 4,
        ..FIGURES
    };
    // Three of the point's views are covered, and left out: more than are left
    // in.
    const COVERED: [usize; 3] = [OTHER_ROW, 2, 3];
    let pixels = (COVERED.iter()).fold(demo_pixels(), |pixels, &row| {
        let image = demo().point_set.tracks[row].image_index as usize;
        let (x, y) = keypoint_pixel(demo(), row);
        painted(&pixels, image, x - 20, y - 20, 40, 235)
    });
    let recon = with_test_at(
        &with_terms(demo(), figures, [0.0; 3], &[]),
        &demo_pixels(),
        &on,
    );
    let test = *recon.colour_model().colour_test().unwrap();
    let (whole_out, whole) = run(&recon, &pixels, &on);
    // No flag set is the call with no argument.
    let (none_out, none) = run_leaving_out(&recon, &pixels, &flags(&recon, &[]), &on);
    assert_eq!(none, whole);
    assert_eq!(
        none_out.point_set.tracks.len(),
        whole_out.point_set.tracks.len()
    );

    let left_out = flags(&recon, &COVERED);
    let (out, report) = run_leaving_out(&recon, &pixels, &left_out, &on);
    let keep_row: Vec<bool> = left_out.iter().map(|&flag| !flag).collect();
    let (bare, _) = demo().select_rows(&keep_row, &vec![true; demo().point_count()]);
    let bare = with_model_test(&with_terms(&bare, figures, [0.0; 3], &[]), test);
    let (_, expected) = run(&bare, &pixels, &on);
    for row in COVERED {
        let decision = report.observations[row].decision;
        assert_eq!(decision, ColourDecision::Retired, "row {row}");
    }
    let kept: Vec<_> = (report.observations.iter().zip(&keep_row))
        .filter_map(|(view, &keep)| keep.then_some(*view))
        .collect();
    assert_eq!(kept, expected.observations);
    // Left in, the three would leave the two others flagged.
    assert_ne!(kept[0], whole.observations[REFERENCE_ROW]);
    assert_eq!(report.view_direction_term, expected.view_direction_term);
    // They are retired as views that are not left out are.
    assert_eq!(out.point_set.observation_offsets[POINT + 1], 2);
}

#[test]
fn the_noise_floors_are_read_from_the_views_left_in_and_the_null_from_all() {
    // Image 0 shows a grey square over many of its tiles, and all of its views
    // are left out.
    let recon = demo();
    let clean = demo_pixels();
    let (x, y) = keypoint_pixel(recon, OTHER_ROW);
    let spoiled = painted(&clean, 0, x - 60, y - 60, 120, 235);
    let left_out: Vec<bool> = (recon.point_set.tracks.iter())
        .map(|track| track.image_index == 0)
        .collect();
    // The floors with no view left out and no square, which the settings of the
    // null have no part in.
    let whole_clean = demo_with_test().colour_model().colour_test().unwrap();
    let read =
        |pixels: &[Pixels], left_out: Option<&[bool]>, options: &ClearInconsistentColourOptions| {
            let photographs = Photographs::new(recon, pixels);
            let views = photographs.views();
            let progress = Progress::none();
            ColourTest::of_reconstruction(recon, &views, left_out, test_pool(), options, &progress)
                .unwrap()
                .to_stored(options)
        };
    let mut spoiled_floors = Vec::new();
    for options in [ClearInconsistentColourOptions::default(), wide()] {
        let whole = read(&spoiled, None, &options);
        spoiled_floors.push(whole.noise_floor_variances_levels2);
        let left = read(&spoiled, Some(&left_out), &options);
        let left_clean = read(&clean, Some(&left_out), &options);
        assert_eq!(
            left.noise_floor_variances_levels2,
            left_clean.noise_floor_variances_levels2
        );
        assert_ne!(
            left.noise_floor_variances_levels2,
            whole.noise_floor_variances_levels2
        );
        // With no view left out the square moves them.
        assert_ne!(
            whole.noise_floor_variances_levels2,
            whole_clean.noise_floor_variances_levels2
        );
        // The null holds the views of image 0, so what they show is in the
        // bar.
        assert_eq!(
            (left.null_source, left.null_pair_count, left.null_view_count),
            (
                whole.null_source,
                whole.null_pair_count,
                whole.null_view_count
            )
        );
        assert!(left.bar > left_clean.bar, "{left:?} {left_clean:?}");
    }
    assert_eq!(spoiled_floors[0], spoiled_floors[1]);
}

#[test]
fn held_and_infinite_points_with_left_out_views_are_judged_as_others_are() {
    // The second point is held, and the third goes to infinity along its ray
    // from image 0, its patch as wide from there as it was.
    let (held, far) = (1, 2);
    let mut recon = demo().clone_for_edit();
    let center = recon.image_set.images[0].camera_center();
    let set = &mut recon.point_set;
    let mut constraints = PointConstraintColumns {
        point_constraints: vec![POINT_CONSTRAINT_FREE; set.points.len()],
        constraint_distances: vec![f64::NAN; set.points.len()],
        constraint_reference_images: vec![NO_REFERENCE_IMAGE; set.points.len()],
    };
    constraints.point_constraints[held] = POINT_CONSTRAINT_HELD;
    set.point_constraints = Some(constraints);
    let ray = set.points[far].position - center;
    set.points[far].position = nalgebra::Point3::from(ray.normalize());
    set.points[far].w = 0.0;
    for column in [&mut set.patch_u_halfvec_xyz, &mut set.patch_v_halfvec_xyz] {
        for value in column.as_mut().unwrap().row_mut(far) {
            *value /= ray.norm() as f32;
        }
    }
    recon.rebuild_derived_fields();
    // Every point but those two is given a term.
    let [_, on] = term_off_and_on();
    let figures = ViewDirectionTermFigures {
        min_views: 3,
        ..FIGURES
    };
    let recon = with_test_at(
        &with_terms(&recon, figures, [0.0; 3], &[held, far]),
        &demo_pixels(),
        &on,
    );
    // Three views of the point at infinity are covered with a dark grey, and
    // left out with one of the held point. Were they left in, the other two
    // would be the ones flagged.
    let covered = [5 * far, 5 * far + 2, 5 * far + 3];
    let pixels = (covered.iter()).fold(demo_pixels(), |pixels, &row| {
        let image = recon.point_set.tracks[row].image_index as usize;
        let (x, y) = keypoint_pixel(&recon, row);
        painted(&pixels, image, x - 20, y - 20, 40, 10)
    });
    let left_out = flags(&recon, &[5 * held, covered[0], covered[1], covered[2]]);
    let (_, report) = run_leaving_out(&recon, &pixels, &left_out, &on);
    let of = |point: usize| &report.observations[5 * point..5 * (point + 1)];
    let constrained = ColourDecision::NotJudged(NotJudgedReason::PointConstrained);
    assert!(of(held).iter().all(|view| view.decision == constrained));
    assert_eq!(report.points[far].judged, 5);
    for k in [0, 2, 3] {
        assert_eq!(of(far)[k].decision, ColourDecision::Retired);
    }
    let (_, whole) = run(&recon, &pixels, &on);
    for k in [1, 4] {
        assert_eq!(of(far)[k].decision, ColourDecision::Clean);
        let left_in = whole.observations[5 * far + k].decision;
        assert_eq!(left_in, ColourDecision::Retired);
    }
    // The other two are judged as without the three.
    let keep_row: Vec<bool> = left_out.iter().map(|&flag| !flag).collect();
    let (bare, _) = recon.select_rows(&keep_row, &vec![true; recon.point_count()]);
    let (_, expected) = run(&bare, &pixels, &on);
    let kept: Vec<_> = (report.observations.iter().zip(&keep_row))
        .filter_map(|(view, &keep)| keep.then_some(*view))
        .collect();
    assert_eq!(kept, expected.observations);
}

#[test]
fn left_out_views_that_are_not_one_flag_per_observation_are_an_error() {
    let recon = demo();
    let photographs = Photographs::new(recon, &demo_pixels());
    let cache = PhotographCache::new(Default::default());
    let (options, progress) = (wide(), Progress::none());
    for length in [0, 394, 396] {
        let left_out = vec![false; length];
        let expected = ClearInconsistentColourError::LeftOutViewCount {
            flags: length,
            observations: 395,
        }
        .to_string();
        let given = Some(left_out.as_slice());
        let at_views = clear_inconsistent_colour_at_views(
            recon,
            &photographs.views(),
            given,
            test_pool(),
            &options,
            &progress,
        );
        assert_eq!(at_views.map(|_| ()).unwrap_err().to_string(), expected);
        let through_cache =
            clear_inconsistent_colour(recon, &cache, given, test_pool(), &options, &progress);
        assert_eq!(through_cache.map(|_| ()).unwrap_err().to_string(), expected);
    }
}
