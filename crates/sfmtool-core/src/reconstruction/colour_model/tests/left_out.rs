// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The left-out views of a joint calibration, which gives what it gives where
//! the reconstruction does not hold them.

use nalgebra::Point3;

use super::*;
use crate::reconstruction::inconsistent_colour::direction_term::MIN_TERM_VIEWS;
use crate::reconstruction::inconsistent_colour::{
    clear_inconsistent_colour_at_views, ClearInconsistentColourOptions, ColourDirection, ColourTest,
};
use crate::reconstruction::PointConstraintColumns;
use crate::{
    NO_REFERENCE_IMAGE, POINT_CONSTRAINT_FREE, POINT_CONSTRAINT_HELD, POINT_CONSTRAINT_RANGED,
};

/// `recon` without the observations `left_out` marks.
fn without(recon: &SfmrReconstruction, left_out: &[bool]) -> SfmrReconstruction {
    let keep_row: Vec<bool> = left_out.iter().map(|&flag| !flag).collect();
    recon
        .select_rows(&keep_row, &vec![true; recon.point_count()])
        .0
}

#[test]
fn a_calibration_that_leaves_views_out_is_the_one_without_their_observations() {
    // The demo scene with its first point held, its second ranged and its
    // third at infinity, each of which has a view left out.
    let mut recon = demo_recon().clone_for_edit();
    let center = recon.image_set.images[0].camera_center();
    let set = &mut recon.point_set;
    let points = set.points.len();
    let mut constraints = PointConstraintColumns {
        point_constraints: vec![POINT_CONSTRAINT_FREE; points],
        constraint_distances: vec![f64::NAN; points],
        constraint_reference_images: vec![NO_REFERENCE_IMAGE; points],
    };
    constraints.point_constraints[0] = POINT_CONSTRAINT_HELD;
    constraints.point_constraints[1] = POINT_CONSTRAINT_RANGED;
    constraints.constraint_distances[1] = f64::INFINITY;
    set.point_constraints = Some(constraints);
    let ray = set.points[2].position - center;
    set.points[2].position = Point3::from(ray.normalize());
    set.points[2].w = 0.0;
    for column in [&mut set.patch_u_halfvec_xyz, &mut set.patch_v_halfvec_xyz] {
        for value in column.as_mut().unwrap().row_mut(2) {
            *value /= ray.norm() as f32;
        }
    }
    recon.rebuild_derived_fields();
    let offsets = recon.point_set.observation_offsets.clone();
    // Beside them every ninth view, and all the views but two of the fourth
    // point, which leaves it fewer than a used point has.
    let left_out: Vec<bool> = (0..recon.point_set.tracks.len())
        .map(|row| {
            row % 9 == 0
                || offsets[..3].contains(&row)
                || (offsets[3] + 2..offsets[4]).contains(&row)
        })
        .collect();
    let photographs = Photographs::new(&recon, demo_photographs_through(&demo_truth(0.35)));
    let calibrate = |recon: &SfmrReconstruction, left_out: Option<&[bool]>| {
        let calibration = calibrate_colour_model_at_views(
            recon,
            &photographs.views(),
            left_out,
            test_pool(),
            &ColourCalibrationOptions::default(),
            &Progress::none(),
        )
        .unwrap();
        assert_eq!(calibration.state, ColourCalibrationState::Calibrated);
        format!("{calibration:?}")
    };
    let whole = calibrate(&recon, None);
    let left = calibrate(&recon, Some(&left_out));
    assert_eq!(left, calibrate(&without(&recon, &left_out), None));
    assert_ne!(left, whole);
    // No flag set leaves nothing out.
    assert_eq!(calibrate(&recon, Some(&vec![false; left_out.len()])), whole);
}

#[test]
fn a_point_s_term_is_fitted_without_its_left_out_view_which_is_judged() {
    let (dir, whole) = seoul_bull_copy();
    // Every other point that has the views a term needs.
    let offsets = &whole.point_set.observation_offsets;
    let mut long = 0;
    let mask: Vec<bool> = (offsets.windows(2))
        .map(|of_point| {
            let is_long = of_point[1] - of_point[0] >= MIN_TERM_VIEWS;
            long += usize::from(is_long);
            is_long && long % 2 == 0
        })
        .collect();
    let recon = whole.filter_points_by_mask(&mask);
    let offsets = recon.point_set.observation_offsets.clone();
    // The first point of eight views or more is darkened in its third view.
    let dark = (0..recon.point_count())
        .find(|&p| offsets[p + 1] - offsets[p] >= 8)
        .unwrap();
    let dark_row = offsets[dark] + 2;
    let image = recon.point_set.tracks[dark_row].image_index as usize;
    let keypoints = recon.keypoints_xy().unwrap();
    let (x, y) = (keypoints[[dark_row, 0]], keypoints[[dark_row, 1]]);
    let path = dir.path().join(&recon.image_set.images[image].name);
    let mut photograph = image::open(&path).unwrap().to_rgb8();
    for (px, py, pixel) in photograph.enumerate_pixels_mut() {
        if (px as f32 - x).abs() < 20.0 && (py as f32 - y).abs() < 20.0 {
            pixel.0 = pixel.0.map(|v| v / 2);
        }
    }
    photograph.save(&path).unwrap();

    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    let read = read_photographs(&recon, &cache, None, &Progress::none()).unwrap();
    let views = read.available_views();
    let calibrate = |recon: &SfmrReconstruction, left_out: Option<&[bool]>| {
        let options = ColourCalibrationOptions::default();
        recon
            .calibrate_colour_model(&views, left_out, test_pool(), &options, &Progress::none())
            .unwrap()
    };
    let (_, all) = calibrate(&recon, None);
    // Beside the dark view, one view of a point that has a term from the fewest
    // views one needs.
    let fewest = (0..recon.point_count())
        .find(|&p| {
            offsets[p + 1] - offsets[p] == MIN_TERM_VIEWS
                && all.point_view_direction_terms[p].is_some()
        })
        .unwrap();
    let left_out: Vec<bool> = (0..offsets[recon.point_count()])
        .map(|row| row == dark_row || row == offsets[fewest])
        .collect();
    let (held, report) = calibrate(&recon, Some(&left_out));
    let bare = without(&recon, &left_out);
    let (_, expected) = calibrate(&bare, None);
    assert_eq!(format!("{report:?}"), format!("{expected:?}"));
    // The dark view was in the term, which is another one without it, and the
    // point of the fewest views has none.
    let term = held.point_set.view_direction_term(dark);
    assert!(term.is_some());
    assert_ne!(term, all.point_view_direction_terms[dark]);
    assert_eq!(held.point_set.view_direction_term(fewest), None);
    // The colour test stored is read with the same views left out.
    let options = ClearInconsistentColourOptions::default();
    let test = |left_out: Option<&[bool]>| {
        let progress = Progress::none();
        ColourTest::of_reconstruction(&held, &views, left_out, test_pool(), &options, &progress)
            .unwrap()
            .to_stored(&options)
    };
    let stored = held.colour_model().colour_test().copied();
    assert_eq!(stored, Some(test(Some(&left_out))));
    assert_ne!(stored, Some(test(None)));
    // The dark view is judged, and it alone of the point's views is flagged.
    // Its texels are over 0.27% of the null's in so few points, which at the
    // default quantile puts the bar among them.
    let options = ClearInconsistentColourOptions {
        texel_quantile: 0.98,
        ..options
    };
    let (_, judged) = clear_inconsistent_colour_at_views(
        &held,
        &views,
        Some(&left_out),
        test_pool(),
        &options,
        &Progress::none(),
    )
    .unwrap();
    for row in offsets[dark]..offsets[dark + 1] {
        let view = judged.observations[row];
        assert_eq!(view.flagged_texels > 0, row == dark_row, "{view:?}");
    }
    let direction = judged.observations[dark_row].direction;
    assert_eq!(direction, Some(ColourDirection::Darker));
}

#[test]
fn left_out_views_that_are_not_one_flag_per_observation_are_an_error() {
    let recon = demo_recon();
    let observations = recon.point_set.tracks.len();
    let photographs = Photographs::new(recon, demo_photographs_through(&demo_truth(0.0)));
    let views = photographs.views();
    let cache = PhotographCache::new(PhotographCacheOptions::default());
    let (options, progress) = (ColourCalibrationOptions::default(), Progress::none());
    for flags in [0, observations - 1, observations + 1] {
        let left_out = vec![false; flags];
        let given = Some(left_out.as_slice());
        let expected = ColourCalibrationError::LeftOutViewCount {
            flags,
            observations,
        };
        let through_cache =
            calibrate_colour_model(recon, &cache, given, test_pool(), &options, &progress);
        assert_eq!(through_cache.unwrap_err(), expected);
        let stored = recon.calibrate_colour_model(&views, given, test_pool(), &options, &progress);
        assert_eq!(stored.map(|_| ()).unwrap_err(), expected);
    }
}
