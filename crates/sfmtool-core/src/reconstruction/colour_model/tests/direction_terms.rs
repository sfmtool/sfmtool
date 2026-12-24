// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The view-direction terms a joint calibration fits with the records: known
//! coefficients recovered within the error expected of them, the part the
//! data do not determine, the points with no term, the figures, what the
//! reconstruction holds, and a settled calibration that keeps them.

use nalgebra::{Matrix3, Point3, Vector3};

use super::super::calibrate::render_points;
use super::super::fit::{fit_increment, FitRow, FitTerms, TermRows};
use super::super::gains::PointDirections;
use super::*;
use crate::reconstruction::inconsistent_colour::direction_term::MIN_TERM_VIEWS;
use crate::reconstruction::PointConstraintColumns;
use crate::{
    NO_REFERENCE_IMAGE, POINT_CONSTRAINT_FREE, POINT_CONSTRAINT_HELD, POINT_CONSTRAINT_RANGED,
};

/// A scene of points whose patches look brighter from one side than from
/// another, photographed by [`IMAGES`] images with known records.
struct Scene {
    points: usize,
    /// The views of point `p`, `views[p % views.len()]` of them.
    views: &'static [usize],
    /// The standard deviation of a coefficient between points, in stops.
    spread: f64,
    /// What every point's coefficients hold beside their own, in stops.
    shared: Vector3<f64>,
    /// The standard deviation of a view's error common to the three
    /// channels, in stops.
    error: f64,
    /// Whether every patch in an image is seen from one direction in its own
    /// frame. Otherwise each view has a direction of its own.
    one_direction_per_image: bool,
    seed: u64,
}

const IMAGES: usize = 24;

impl Scene {
    fn new(points: usize, views: &'static [usize], seed: u64) -> Self {
        Self {
            points,
            views,
            spread: 0.3,
            shared: Vector3::zeros(),
            error: 0.05,
            one_direction_per_image: false,
            seed,
        }
    }
}

/// A scene's tiles, the records they were made with and each point's
/// coefficients.
struct Made {
    tiles: Rendered,
    records: ColourModel,
    coefficients: Vec<Vector3<f64>>,
    /// Per image, the direction it sees every patch from, where it does.
    image_directions: Vec<Vector3<f64>>,
}

/// A unit direction within 60° of the normal, uniform in its tangents.
fn direction(state: &mut u64) -> Vector3<f64> {
    let angle = std::f64::consts::TAU * uniform(state);
    let sine = 60.0_f64.to_radians().sin() * uniform(state).sqrt();
    Vector3::new(
        sine * angle.cos(),
        sine * angle.sin(),
        (1.0 - sine * sine).sqrt(),
    )
}

fn make(scene: &Scene) -> Made {
    let mut state = scene.seed;
    let records = random_model(IMAGES, 0.4, 0.05, vec![CameraVignetting::default()], 77);
    let image_directions: Vec<_> = (0..IMAGES).map(|_| direction(&mut state)).collect();
    let coefficients: Vec<Vector3<f64>> = (0..scene.points)
        .map(|_| {
            let own = Vector3::from([0; 3].map(|_| normal(&mut state)));
            scene.shared + own * scene.spread
        })
        .collect();
    let mut points = Vec::new();
    for (p, term) in coefficients.iter().enumerate() {
        let texture: Vec<[f64; 3]> = (0..TEXELS)
            .map(|_| [0; 3].map(|_| 0.04 + 0.2 * uniform(&mut state)))
            .collect();
        let count = scene.views[p % scene.views.len()];
        let mut images: Vec<u32> = (0..IMAGES as u32).collect();
        for k in 0..count {
            let pick = k + (uniform(&mut state) * (images.len() - k) as f64) as usize;
            images.swap(k, pick);
        }
        let mut of_views = Vec::new();
        let views = images[..count]
            .iter()
            .map(|&image| {
                let own = direction(&mut state);
                let seen_from = if scene.one_direction_per_image {
                    image_directions[image as usize]
                } else {
                    own
                };
                of_views.push(seen_from);
                let common = term.dot(&seen_from) + scene.error * normal(&mut state);
                let record = records.images()[image as usize].log2_gains();
                let mut rgb = Vec::with_capacity(3 * TEXELS);
                for texel in &texture {
                    for (value, gain) in texel.iter().zip(record) {
                        let light = value * (f64::from(gain) + common).exp2();
                        rgb.push(srgb_encode(light as f32).round().clamp(1.0, 254.0) as u8);
                    }
                }
                TileView {
                    image,
                    camera: 0,
                    radius_powers: [0.0; 3],
                    rgb,
                }
            })
            .collect();
        points.push(PointTiles {
            point: p as u32,
            texels: TEXELS,
            views,
            own: Vec::new(),
            directions: Some(PointDirections {
                of_views,
                second_half: (0..TEXELS).map(|t| t % 2 == 1).collect(),
                can_have_term: true,
            }),
        });
    }
    Made {
        tiles: Rendered {
            points,
            common_texel_count: 0,
            clipped_texel_count: 0,
        },
        records,
        coefficients,
        image_directions,
    }
}

fn calibrated(tiles: &Rendered) -> ColourCalibration {
    let options = ColourCalibrationOptions::default();
    calibrate_from_tiles(
        tiles,
        &[0; IMAGES],
        1,
        &options,
        ResponseTerm::Left,
        &Progress::none(),
    )
    .unwrap()
}

/// The root mean square difference between the exposure offsets of `model`
/// and `expected`, one per image, each about its mean.
fn exposure_error(model: &ColourModel, expected: &[f64]) -> f64 {
    let off: Vec<f64> = (model.images().iter().zip(expected))
        .map(|(record, expected)| f64::from(record.exposure_offset) - expected)
        .collect();
    let mean = off.iter().sum::<f64>() / off.len() as f64;
    (off.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / off.len() as f64).sqrt()
}

fn exposures(model: &ColourModel) -> Vec<f64> {
    (model.images().iter())
        .map(|record| f64::from(record.exposure_offset))
        .collect()
}

#[test]
fn known_coefficients_and_records_are_recovered_within_their_expected_error() {
    for (views, seed) in [(&[6][..], 1), (&[8], 2), (&[14], 3)] {
        let n = views[0];
        let scene = Scene::new(2400 / n, views, seed);
        let made = make(&scene);
        let got = calibrated(&made.tiles);
        let figures = got.view_direction_term.unwrap();
        assert_eq!(figures.min_views as usize, MIN_TERM_VIEWS);
        assert_eq!(figures.point_count as usize, scene.points);
        // The figures are those the tiles were made with.
        let (left, spread) = (
            f64::from(figures.leftover_stops) / scene.error,
            f64::from(figures.coefficient_spread_stops) / scene.spread,
        );
        assert!((0.85..1.15).contains(&left), "{n} views: leftover {left}");
        assert!((0.9..1.1).contains(&spread), "{n} views: spread {spread}");
        assert!(figures.leftover_without_term_stops > 2.0 * figures.leftover_stops);
        // The squared error of the coefficients over what the readings'
        // error and the prior leave of them, `T (Σ off offᵀ + λ I)⁻¹`.
        let (mut error, mut expected) = (0.0, 0.0);
        for (p, truth) in made.coefficients.iter().enumerate() {
            let fitted = got.point_view_direction_terms[p].expect("a term");
            error += (Vector3::from(fitted.map(f64::from)) - truth).norm_squared();
            let of_views = &made.tiles.points[p].directions.as_ref().unwrap().of_views;
            let mean = of_views.iter().sum::<Vector3<f64>>() / n as f64;
            let mut information = Matrix3::identity() / scene.spread.powi(2);
            for off in of_views.iter().map(|d| d - mean) {
                information += off * off.transpose() / scene.error.powi(2);
            }
            expected += information.try_inverse().unwrap().trace();
        }
        let ratio = error / expected;
        assert!((0.8..1.25).contains(&ratio), "{n} views: {ratio}");
        // About 100 views determine a record, each to 0.05 stops.
        let off = exposure_error(&got.model, &exposures(&made.records));
        assert!(off < 0.01, "{n} views: records off by {off}");
        let stated = got.image_record_standard_errors[0].exposure_offset_stops;
        let ratio = off / f64::from(stated);
        assert!((0.5..1.5).contains(&ratio), "{n} views: {off} of {stated}");
    }
}

#[test]
fn a_dependence_every_point_shares_goes_to_the_records_where_the_data_do_not_tell() {
    // Every patch in an image is seen from the image's one direction, and
    // every patch is brighter from the same side of its frame: adding
    // `shared · d` to the image's exposure predicts every view as well.
    let shared = Vector3::new(0.3, -0.2, 0.5);
    let made = make(&Scene {
        shared,
        spread: 0.2,
        one_direction_per_image: true,
        ..Scene::new(300, &[8], 11)
    });
    let got = calibrated(&made.tiles);
    assert_eq!(got.view_direction_term.unwrap().point_count, 300);
    let with_shared: Vec<f64> = (exposures(&made.records).iter())
        .zip(&made.image_directions)
        .map(|(exposure, d)| exposure + shared.dot(d))
        .collect();
    let off = exposure_error(&got.model, &with_shared);
    assert!(
        off < 0.03,
        "records off by {off} from those with the shared part"
    );
    assert!(exposure_error(&got.model, &exposures(&made.records)) > 0.1);
    let terms = &got.point_view_direction_terms;
    let mean: Vector3<f64> = (terms.iter().flatten())
        .map(|b| Vector3::from(b.map(f64::from)))
        .sum::<Vector3<f64>>()
        / 300.0;
    assert!(mean.norm() < 0.01, "the terms hold {mean:?} of it");
    // The records' own gauge is as without terms: they sum to zero.
    let residual = (got.model)
        .recentring_residual(&got.image_connected_sets)
        .unwrap();
    assert!(residual < 1e-5, "{residual}");
}

#[test]
fn the_shrinkage_alone_fixes_what_the_images_could_hold_of_the_coefficients() {
    // The same scene as one linear system. Whatever vector is moved from
    // every point's coefficients to the images, the residuals stay, so the
    // cost is least where the coefficients sum to zero.
    let mut state = 5;
    let image_directions: Vec<_> = (0..12).map(|_| direction(&mut state)).collect();
    let (mut rows, mut directions, mut groups) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..40 {
        let start = rows.len();
        let first = (uniform(&mut state) * 12.0) as usize;
        for image in (0..7).map(|k| (first + 5 * k) % 12) {
            let d = image_directions[image];
            rows.push(FitRow {
                image: image as u32,
                camera: 0,
                radius_powers: [0.0; 3],
                response: [0.0; 3],
                y: [0.7 * d.x + 0.4 * d.z + 0.02 * normal(&mut state); 3],
            });
            directions.push(d);
        }
        groups.push(start..rows.len());
    }
    let terms = FitTerms {
        images: &[true; 12],
        vignetting: &[false],
        response: &[false],
    };
    let term_rows = TermRows {
        directions: &directions,
        shrinkage: 0.05,
    };
    let fitted = fit_increment(&rows, &groups, terms, Some(term_rows), &Progress::none()).unwrap();
    let sum: Vector3<f64> = fitted.coefficients.iter().sum();
    let largest = (fitted.coefficients.iter()).fold(0.0, |m: f64, b| m.max(b.norm()));
    assert!(largest > 1e-3, "{largest}");
    assert!(sum.norm() < 1e-6 * largest, "{sum:?} of {largest}");
}

#[test]
fn a_point_with_few_views_or_at_infinity_has_no_term_and_does_not_bend_the_records() {
    // Four fifths of the points have fewer views than a term needs, and look
    // as different from each side as the others.
    let mut made = make(&Scene {
        error: 0.02,
        spread: 0.5,
        ..Scene::new(300, &[3, 5, 5, 5, 8], 21)
    });
    // Point 4 can have no term, as a point at infinity or one held by a
    // constraint, and point 9 is seen from one direction alone.
    let of = |points: &mut Vec<PointTiles>, p: usize| points[p].directions.take().unwrap();
    let mut at_infinity = of(&mut made.tiles.points, 4);
    at_infinity.can_have_term = false;
    made.tiles.points[4].directions = Some(at_infinity);
    let mut one_direction = of(&mut made.tiles.points, 9);
    one_direction.of_views.fill(Vector3::z());
    made.tiles.points[9].directions = Some(one_direction);
    let got = calibrated(&made.tiles);
    for (p, term) in got.point_view_direction_terms.iter().enumerate() {
        assert_eq!(term.is_some(), p % 5 == 4 && p > 9, "point {p}");
    }
    assert_eq!(got.view_direction_term.unwrap().point_count, 58);
    // With a level alone fitted to them, the points of few views put the
    // records off by more than 0.02.
    let off = exposure_error(&got.model, &exposures(&made.records));
    assert!(off < 0.01, "records off by {off}");
}

/// The tiles the calibration reads of each point of `recon` it uses.
fn rendered_points(recon: &SfmrReconstruction) -> Vec<PointTiles> {
    let photographs = Photographs::new(recon, demo_photographs_through(&demo_truth(0.0)));
    let cloud = PatchCloud::from_stored_patch_frames(recon)
        .unwrap()
        .unwrap();
    render_points(
        &cloud,
        recon,
        &photographs.views(),
        test_pool(),
        &ColourCalibrationOptions::default(),
        &Progress::none(),
    )
    .unwrap()
    .points
}

/// The directions of each point of `recon` the calibration uses.
fn rendered_directions(recon: &SfmrReconstruction) -> Vec<Option<PointDirections>> {
    let mut directions = vec![None; recon.point_count()];
    for point in rendered_points(recon) {
        directions[point.point as usize] = point.directions;
    }
    directions
}

#[test]
fn a_point_held_ranged_or_at_infinity_can_have_no_term() {
    let demo = demo_recon();
    let before = rendered_directions(demo);
    let used: Vec<usize> = (0..before.len()).filter(|&p| before[p].is_some()).collect();
    assert!(used.len() > 100, "{}", used.len());
    for &p in &used {
        assert!(before[p].as_ref().unwrap().can_have_term, "point {p}");
    }
    let [held, ranged, far] = [used[0], used[1], used[2]];
    let mut recon = demo.clone_for_edit();
    let set = &mut recon.point_set;
    let mut constraints = PointConstraintColumns {
        point_constraints: vec![POINT_CONSTRAINT_FREE; before.len()],
        constraint_distances: vec![f64::NAN; before.len()],
        constraint_reference_images: vec![NO_REFERENCE_IMAGE; before.len()],
    };
    constraints.point_constraints[held] = POINT_CONSTRAINT_HELD;
    constraints.point_constraints[ranged] = POINT_CONSTRAINT_RANGED;
    constraints.constraint_distances[ranged] = f64::INFINITY;
    set.point_constraints = Some(constraints);
    // The third point goes to infinity along its ray from image 0, its patch
    // as wide from there as it was.
    let ray = set.points[far].position - demo.image_set.images[0].camera_center();
    set.points[far].position = Point3::from(ray.normalize());
    set.points[far].w = 0.0;
    for column in [&mut set.patch_u_halfvec_xyz, &mut set.patch_v_halfvec_xyz] {
        for value in column.as_mut().unwrap().row_mut(far) {
            *value /= ray.norm() as f32;
        }
    }
    recon.rebuild_derived_fields();
    let after = rendered_directions(&recon);
    for &p in &used {
        let directions = after[p].as_ref().expect("a point still used");
        let free = ![held, ranged, far].contains(&p);
        assert_eq!(directions.can_have_term, free, "point {p}");
        // Of the point at infinity every view has one direction.
        let first = directions.of_views[0];
        let one = (directions.of_views.iter()).all(|d| (d - first).norm() < 1e-9);
        assert_eq!(one, p == far, "point {p}: {:?}", directions.of_views);
    }
}

#[test]
fn an_added_image_is_read_with_the_stored_terms_divided_out() {
    let recon = demo_recon();
    let truth = demo_truth(0.35);
    let (joint, without) = add_demo_image_0(&truth, &Progress::none());
    // The same image against the same records, with one term at every point.
    let term = Vector3::new(0.1, -0.05, 0.2);
    let terms = vec![Some(term.cast::<f32>().into()); recon.point_count()];
    let photographs = Photographs::new(recon, demo_photographs_through(&truth));
    let added = calibrate_uncalibrated_images_at_views(
        recon,
        &photographs.views(),
        test_pool(),
        &SettledColourCalibration {
            view_direction_terms: Some(SettledViewDirectionTerms {
                coefficients: &terms,
                leftover_share: 0.5,
            }),
            ..settled(&joint)
        },
        &ColourCalibrationOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    let moved = exposures(&added.model)[0] - exposures(&without.unwrap().model)[0];
    // A term that says image 0's view of a point is brighter than the others
    // leaves that much less to image 0's record.
    let mut said = Vec::new();
    for point in rendered_points(recon) {
        let of_views = point.directions.unwrap().of_views;
        let of_image_0 = point.views.iter().position(|view| view.image == 0);
        if let Some(own) = of_image_0 {
            let others = of_views.iter().sum::<Vector3<f64>>() - of_views[own];
            said.push(term.dot(&(of_views[own] - others / (of_views.len() - 1) as f64)));
        }
    }
    let expected = -said.iter().sum::<f64>() / said.len() as f64;
    assert!(expected.abs() > 0.02, "{expected}");
    assert!(
        (moved - expected).abs() < 0.1 * expected.abs(),
        "the record moved by {moved}, not {expected}"
    );
}

#[test]
fn too_few_points_or_no_dependence_on_the_direction_fits_no_term() {
    // Nineteen points could have a term, one fewer than the figures need.
    let few = make(&Scene::new(76, &[8, 4, 4, 4], 31));
    let got = calibrated(&few.tiles);
    assert_eq!(got.view_direction_term, None);
    assert!(got.point_view_direction_terms.is_empty());
    assert_eq!(
        got.held_out_record_variance_ratio_common,
        got.held_out_record_variance_ratio_chromatic
    );
    // The calibration is the one that reads no direction, to the bit.
    let mut without = few.tiles.clone();
    for point in &mut without.points {
        point.directions = None;
    }
    assert_eq!(format!("{:?}", calibrated(&without)), format!("{got:?}"));
}

#[test]
fn a_calibration_stores_its_terms_and_adding_an_image_keeps_them() {
    let (_dir, recon) = seoul_bull_copy();
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    let read = ReadViews::read(&recon, &cache, None, &Progress::none()).unwrap();
    let mut views = read.views();
    let withheld = views[9].take();
    let options = ColourCalibrationOptions::default();
    let run = || {
        recon
            .calibrate_colour_model(&views, test_pool(), &options, &Progress::none())
            .unwrap()
    };
    let (held, report) = run();
    let figures = report.view_direction_term.unwrap();
    assert_eq!(held.view_direction_figures(), Some(&figures));
    let mut fitted = 0;
    for p in 0..held.point_count() {
        let term = held.point_set.view_direction_term(p);
        let reported = report.point_view_direction_terms.get(p).copied().flatten();
        assert_eq!(term, reported);
        fitted += u64::from(term.is_some());
    }
    assert_eq!(fitted, figures.point_count);
    assert!((50..100).contains(&fitted), "{fitted}");
    // Run again it gives the same bits.
    let (again, report_again) = run();
    assert_eq!(format!("{report_again:?}"), format!("{report:?}"));
    assert_eq!(
        again.content_xxh128().unwrap().content_xxh128,
        held.content_xxh128().unwrap().content_xxh128
    );
    // Calibrating the image added on its own leaves the terms and their
    // figures as they were.
    views[9] = withheld;
    let (added, settled) = held
        .calibrate_uncalibrated_images(&views, test_pool(), &options, &Progress::none())
        .unwrap();
    assert_eq!(
        settled.image_outcomes[9],
        ImageCalibrationOutcome::NewlyCalibrated
    );
    assert_eq!(
        added.point_set.view_direction_term_columns(),
        held.point_set.view_direction_term_columns()
    );
    assert_eq!(added.view_direction_figures(), Some(&figures));
}
