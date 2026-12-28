// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Clearing inconsistent colour: the statistic and the rule on constructed
//! tiles, and the step on the demo scene's five-view points with blocks
//! painted into its photographs.

mod left_out;

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use sfmtool_sfmr_format::{
    ViewDirectionStatus, ViewDirectionTermColumns, ViewDirectionTermFigures,
};

use super::direction_term::{
    DirectionReading, DirectionTerm, DirectionTermModel, MIN_FIT_POINTS, MIN_TERM_VIEWS,
};
use super::rule::{
    bars, flag_point, largest_region, near_identical_pairs, regions_at_least, NullView,
};
use super::statistic::{
    compare, fit_noise_floors, fit_rows, scale_light, LightGain, RecordVariance, MIN_FIT_ROWS,
};
use super::tile_gain::{read_gains, GainReading, TileGains};
use super::*;
use crate::camera::image::{Gamma, ImageU8};
use crate::camera::sampler::test_pool;
use crate::camera::TiledPhotograph;
use crate::geometry::RigidTransform;
use crate::numeric::splitmix64;
use crate::patch::stored_bitmap::render_patch_bitmap;
use crate::progress::Event;
use crate::reconstruction::colour_model::{
    ColourCalibration, ColourCalibrationOptions, ColourTestNullSource,
};
use crate::reconstruction::data::default_demo_scene;

// ---- Constructed tiles ----

/// The side of the constructed tiles and of the demo scene's patches.
const R: usize = 24;

/// An expected error of one stored level in every plane and nothing else.
const UNIT_MODEL: ErrorModel = ErrorModel {
    floors: [[1.0, 0.0]; 3],
    common_stops: 0.0,
    chromatic_stops: 0.0,
};

/// A view read at every texel, at one photograph pixel per texel, whose
/// colour at row `y` and column `x` is `colour(y, x)`.
fn tile(row: usize, colour: impl Fn(usize, usize) -> [f32; 3]) -> View {
    View {
        row,
        read: vec![true; R * R],
        measured: false,
        encoded: (0..R * R).map(|k| colour(k / R, k % R)).collect(),
        slope2: vec![1.0; R * R],
        scale: 1.0,
        direction: [0.0, 0.0, 1.0],
        direction_in_patch: [0.0, 0.0, 1.0],
        direction_term: None,
        record_variance: RecordVariance::default(),
        left_out: false,
    }
}

/// The record variance of an image whose record is off by an error of
/// variance `v` stops² in each channel, independently: a covariance of
/// `v I`, which is `v 11ᵀ/3 + v P`, so an exposure part of `v/3` and a
/// channel part whose `(3/2) σ_c²` is `v`.
fn independent(v: f32) -> RecordVariance {
    RecordVariance {
        exposure: v / 3.0,
        channel: 2.0 * v / 3.0,
    }
}

/// A grey step edge: 60 left of column `column`, 180 from it on.
fn edge(row: usize, column: usize) -> View {
    tile(
        row,
        move |_, x| if x < column { [60.0; 3] } else { [180.0; 3] },
    )
}

fn count(flags: &[bool]) -> usize {
    flags.iter().filter(|&&f| f).count()
}

#[test]
fn a_view_displaced_by_one_texel_is_not_flagged_at_a_sharp_edge() {
    // Three views with the edge at column 12 and one with it a texel over.
    // Its column 12 holds 60 where the others hold 180, a difference of 120
    // levels in each channel, and the consensus takes 60 one texel away, so
    // the difference outside that range is nothing.
    let views = [edge(0, 12), edge(1, 12), edge(2, 12), edge(3, 13)];
    let refs: Vec<&View> = views.iter().collect();
    let flagged = flag_point(&refs, R, &UNIT_MODEL, 1.0, 1);
    for (j, flags) in flagged.flag.iter().enumerate() {
        assert_eq!(count(flags), 0, "view {j}");
    }
    assert!(flagged.compared[3].q.iter().all(|&q| q == 0.0));
    assert_eq!(count(&flagged.compared[3].ok), R * R);

    // Three texels over, columns 13 and 14 are further than a texel from any
    // consensus texel that holds 60, and are flagged, darker.
    let views = [edge(0, 12), edge(1, 12), edge(2, 12), edge(3, 15)];
    let refs: Vec<&View> = views.iter().collect();
    let flagged = flag_point(&refs, R, &UNIT_MODEL, 1.0, 1);
    let expected: Vec<bool> = (0..R * R).map(|k| k % R == 13 || k % R == 14).collect();
    assert_eq!(flagged.flag[3], expected);
    assert!((0..R * R)
        .filter(|&k| expected[k])
        .all(|k| flagged.compared[3].level[k] < -50.0));
    for j in 0..3 {
        assert_eq!(count(&flagged.flag[j]), 0, "view {j}");
    }
}

#[test]
fn the_difference_is_over_the_expected_error_of_the_floors_and_the_view_count() {
    // One view 10 levels brighter in every channel over a block, against
    // three that agree: the level plane differs by 10·√3, the chroma planes
    // by nothing, and the expected variance is the floor of 4 levels² times
    // one plus the variance of a median of three others over one's, which is
    // `1 − √3/π` for normal values.
    let block = |y: usize, x: usize| (4..12).contains(&y) && (4..12).contains(&x);
    let views = [
        tile(0, |_, _| [100.0; 3]),
        tile(1, |_, _| [100.0; 3]),
        tile(2, |_, _| [100.0; 3]),
        tile(3, |y, x| if block(y, x) { [110.0; 3] } else { [100.0; 3] }),
    ];
    let refs: Vec<&View> = views.iter().collect();
    let read: Vec<&[bool]> = views.iter().map(|v| v.read.as_slice()).collect();
    let model = ErrorModel {
        floors: [[4.0, 0.0]; 3],
        ..UNIT_MODEL
    };
    let compared = compare(&refs, &read, &read, &vec![false; refs.len()], R, &model);
    let expected = 300.0 / (4.0 * (2.0 - 3.0_f32.sqrt() / std::f32::consts::PI));
    let inside = 6 * R + 6;
    assert!((compared[3].q[inside] - expected).abs() < 1e-3 * expected);
    assert!(compared[3].level[inside] > 0.0);
    assert_eq!(compared[3].q[0], 0.0);
    // The others are compared with a median the one view does not move.
    assert!(compared[0].q.iter().all(|&q| q == 0.0));
    // Where the other views are at a quarter of a photograph pixel per
    // texel their blur is two texels, and the sharp view is blurred up to it
    // before it is compared: the block's edge is spread, so its corner
    // texel differs by a quarter of what it did and a texel in its middle by
    // most of it.
    let mut soft = views.clone();
    for view in &mut soft[..3] {
        view.scale = 0.25;
    }
    let refs: Vec<&View> = soft.iter().collect();
    let blurred = compare(&refs, &read, &read, &vec![false; refs.len()], R, &model);
    assert!(blurred[3].q[4 * R + 4] < 0.25 * compared[3].q[4 * R + 4]);
    assert!(blurred[3].q[7 * R + 7] > 0.6 * expected);
    assert!(blurred[3].q[7 * R + 7] < expected);
}

#[test]
fn regions_are_four_connected_and_counted_by_size() {
    // An L of five texels, a single texel touching it only at a corner, and
    // a pair elsewhere.
    let r = 6;
    let mut mask = vec![false; r * r];
    for k in [0, 6, 12, 13, 14, 21, 34, 35] {
        mask[k] = true;
    }
    assert_eq!(largest_region(&mask, r), 5);
    let big = regions_at_least(&mask, r, 2);
    assert_eq!(count(&big), 7);
    assert!(
        !big[21],
        "a texel that meets the L at a corner is not part of it"
    );
    assert_eq!(count(&regions_at_least(&mask, r, 6)), 0);
    assert_eq!(largest_region(&vec![false; r * r], r), 0);
}

/// A null view on a 4 × 4 grid: `q` of 1 everywhere, and 10 over the 2 × 2
/// block at the top left where `block`.
fn null_view(block: bool) -> NullView {
    NullView {
        q: (0..16)
            .map(|k| {
                if block && k % 4 < 2 && k / 4 < 2 {
                    10.0
                } else {
                    1.0
                }
            })
            .collect(),
        ok: vec![true; 16],
    }
}

#[test]
fn the_bar_and_the_minimum_region_are_quantiles_of_the_null_views() {
    // A hundred null views, ten with a block of four texels at 10: 40 of
    // 1600 texels, 2.5%.
    let null: Vec<NullView> = (0..100).map(|k| null_view(k < 10)).collect();
    let options = |texel_quantile: f64, view_quantile: f64| ClearInconsistentColourOptions {
        texel_quantile,
        view_quantile,
        ..Default::default()
    };
    // At 0.95 the bar is the bulk's 1, the blocks are over it, and the
    // largest region is 4 in a tenth of the views and 0 in the rest.
    assert_eq!(bars(&null, 4, &options(0.95, 0.8)), (1.0, 1));
    assert_eq!(bars(&null, 4, &options(0.95, 0.95)), (1.0, 5));
    // At 0.99 the bar is the blocks' own 10, and nothing is over it.
    assert_eq!(bars(&null, 4, &options(0.99, 0.95)), (10.0, 1));
    // A texel that was not compared is not part of the null.
    let mut masked = null.clone();
    for view in &mut masked {
        for k in [0, 1, 4, 5] {
            view.ok[k] = false;
        }
    }
    assert_eq!(bars(&masked, 4, &options(0.999, 0.95)), (1.0, 1));
    // With no null view nothing can be flagged.
    let (bar, min_region) = bars(&[], 4, &options(0.95, 0.95));
    assert!(bar.is_infinite() && min_region > 16);
}

/// A view seen from `degrees` off the z axis, in the x–z plane, at `scale`.
fn seen_from(degrees: f64, scale: f32) -> View {
    let mut view = tile(0, |_, _| [100.0; 3]);
    view.direction = [degrees.to_radians().sin(), 0.0, degrees.to_radians().cos()];
    view.scale = scale;
    view
}

#[test]
fn near_identical_pairs_are_nearest_views_within_the_angle_and_the_scale_ratio() {
    let options = ClearInconsistentColourOptions::default();
    let pairs = |views: &[View]| {
        let refs: Vec<&View> = views.iter().collect();
        near_identical_pairs(&refs, &options)
    };
    // Two views 3° apart pair once. A third near them at 1.3 times the
    // scale pairs with neither, and a fourth 40° off has no view within 5°.
    assert_eq!(
        pairs(&[
            seen_from(0.0, 1.0),
            seen_from(3.0, 1.0),
            seen_from(3.5, 1.3),
            seen_from(40.0, 1.0)
        ]),
        vec![(0, 1)]
    );
    // A chain: the first's nearest is the second, whose nearest is the
    // third, and the third's nearest is the second again, which is the pair
    // already counted.
    assert_eq!(
        pairs(&[
            seen_from(0.0, 1.0),
            seen_from(3.0, 1.0),
            seen_from(5.5, 1.0)
        ]),
        vec![(0, 1), (1, 2)]
    );
    // 6° apart is not near-identical.
    assert_eq!(pairs(&[seen_from(0.0, 1.0), seen_from(6.0, 1.0)]), vec![]);
    // A scale ratio of 1.1 is within the limit.
    assert_eq!(
        pairs(&[seen_from(0.0, 1.0), seen_from(1.0, 1.1)]),
        vec![(0, 1)]
    );
}

/// A standard normal number, by Box and Muller's transform.
fn normal(state: &mut u64) -> f32 {
    let mut uniform = || (splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64;
    let (a, b) = (uniform().max(1e-300), uniform());
    ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
}

#[test]
fn the_noise_floors_are_fitted_to_the_views_own_differences() {
    // Five views of one grey, each texel and channel with noise of 3 stored
    // levels. In the orthonormal basis each plane's noise is 3 levels too,
    // and both floors' regressors are the same at one pixel per texel, so
    // their sum is what the fit determines. Each view is compared with a
    // median of four others, whose variance is 0.298 of one view's, and
    // nothing in the scene but the noise moves the differences, so the fit
    // reads the 3 levels back.
    let mut state = 11;
    let views: Vec<View> = (0..5)
        .map(|row| {
            let noise: Vec<[f32; 3]> = (0..R * R)
                .map(|_| [0; 3].map(|_| 100.0 + 3.0 * normal(&mut state)))
                .collect();
            tile(row, |y, x| noise[y * R + x])
        })
        .collect();
    let refs: Vec<&View> = views.iter().collect();
    let model = ErrorModel {
        floors: [[0.0; 2]; 3],
        ..UNIT_MODEL
    };
    let rows = fit_rows(7, &refs, &[], R, &model, 1.0);
    assert_eq!(rows.len(), 5 * R * R);
    let floors = fit_noise_floors(&rows).unwrap();
    for (p, floor) in floors.iter().enumerate() {
        let levels = (floor[0] + floor[1]).sqrt();
        assert!((2.85..3.15).contains(&levels), "plane {p}: {levels}");
    }
    // A share of the texels is a share of the rows, the same ones each time.
    let some = fit_rows(7, &refs, &[], R, &model, 0.25);
    assert!((500..940).contains(&some.len()), "{}", some.len());
    assert_eq!(some.len(), fit_rows(7, &refs, &[], R, &model, 0.25).len());
    // Too few rows fit nothing.
    let few = fit_rows(
        7,
        &refs,
        &[],
        R,
        &model,
        (MIN_FIT_ROWS / 4) as f64 / (5 * R * R) as f64,
    );
    assert!(few.len() < MIN_FIT_ROWS);
    assert_eq!(fit_noise_floors(&few), None);
    assert_eq!(fit_rows(7, &refs[..1], &[], R, &model, 1.0).len(), 0);
}

#[test]
fn the_noise_floors_are_fitted_without_clipping_rows_under_the_fixed_variance() {
    // Rows whose squared difference is drawn as `(9 + fixed) χ²₁`: a floor
    // of 9 levels² under a fixed variance of none, 9 and 36 levels² in the
    // three planes. A row whose noise came out low has a squared difference
    // under its fixed variance; clipping its target at zero while keeping
    // the high ones would fit the floor high where the fixed variance is
    // like the floor or larger.
    let fixed = [0.0_f32, 9.0, 36.0];
    let mut state = 41;
    let mut rows = super::statistic::FitRows::default();
    for _ in 0..50_000 {
        let squared = fixed.map(|f| (9.0 + f) * normal(&mut state).powi(2));
        rows.push_for_test(squared, [[1.0, 0.0, 0.0, 0.0, 0.0]; 3], fixed);
    }
    let floors = fit_noise_floors(&rows).unwrap();
    for (p, floor) in floors.iter().enumerate() {
        assert!((8.5..9.5).contains(&floor[0]), "plane {p}: {floor:?}");
    }
}

#[test]
fn the_variance_of_a_median_is_that_of_the_median_of_normal_values() {
    // Against the variance of the median of `m` normal values drawn here,
    // over 40,000 draws each: the sampling error of each is about 0.7% of
    // it, and the median's variance is 0.298 for four values, not the
    // `π/8 = 0.393` the large-count limit `π/(2m)` gives.
    use crate::numeric::median_variance;
    let mut state = 43;
    let draws = 40_000;
    for m in 3..=8 {
        let mut values = vec![0.0_f32; m];
        let mut sum2 = 0.0_f64;
        for _ in 0..draws {
            values.iter_mut().for_each(|v| *v = normal(&mut state));
            sum2 += f64::from(crate::numeric::median(&values)).powi(2);
        }
        let read = sum2 / draws as f64;
        let want = f64::from(median_variance(m));
        assert!(
            (read / want - 1.0).abs() < 0.03,
            "m = {m}: {read} against {want}"
        );
    }
    assert_eq!(median_variance(1), 1.0);
    assert_eq!(median_variance(2), 0.5);
    let three = 1.0 - 3.0_f32.sqrt() / std::f32::consts::PI;
    assert!((median_variance(3) - three).abs() < 1e-6);
    // Past the table the variance falls on toward `π/(2m)`, an even count's
    // under it by more for its size than an odd one's.
    for m in 30..80 {
        assert!(median_variance(m + 1) < median_variance(m), "{m}");
        if m % 2 == 0 {
            let (even, odd) = (
                m as f32 * median_variance(m),
                (m - 1) as f32 * median_variance(m - 1),
            );
            assert!(even < odd, "{m}");
        }
    }
    let far = median_variance(10_000) * 10_000.0;
    assert!((far - std::f32::consts::FRAC_PI_2).abs() < 1e-3, "{far}");
}

/// One point's images and its views, one each per view.
type ImagesAndViews = (Vec<u32>, Vec<View>);

/// The Y-plane noise floor, in stored levels, fitted to `points`, each a
/// point's views with their images, with each view's gain from `gains`
/// divided out where it is given and nothing divided out otherwise, under a
/// calibration whose common leftover is `common_stops`.
fn level_floor(points: &[ImagesAndViews], gains: Option<&TileGains>, common_stops: f32) -> f32 {
    let model = ErrorModel {
        floors: [[0.0; 2]; 3],
        common_stops,
        ..UNIT_MODEL
    };
    let mut rows = super::statistic::FitRows::default();
    for (p, (images, views)) in points.iter().enumerate() {
        let refs: Vec<&View> = views.iter().collect();
        let shrunk: Vec<f32> = match gains {
            Some(gains) => (images.iter().zip(read_gains(&refs, R)))
                .map(|(&image, reading)| gains.shrunk(image, reading.as_ref()))
                .collect(),
            None => Vec::new(),
        };
        rows.append(fit_rows(p as u32, &refs, &shrunk, R, &model, 0.25));
    }
    let floors = fit_noise_floors(&rows).unwrap();
    (floors[0][0] + floors[0][1]).sqrt()
}

/// Thirty points, each seen by five of eight images. A view is a grey of
/// 100 stored levels with its light times its image's gain (a spread of 0.3
/// stops between images) and its tile's own (`TILE_SPREAD_STOPS`), and noise
/// of 3 levels at each texel and channel. A gain common to the channels
/// moves the level plane by about 57 levels a stop there, so the tiles' own
/// gains are some 9 levels and the images' 17 against the noise's 3. With
/// the images' trends and spreads of the tile gains read from the views.
///
/// Each image's colour record is off by `record_sd` stops in each channel,
/// independently, and its views carry that as their record error.
fn tile_gain_points(record_sd: f32) -> (Vec<ImagesAndViews>, TileGains) {
    let images = 8_u32;
    let mut state = 23;
    let trend: Vec<f32> = (0..images).map(|_| 0.3 * normal(&mut state)).collect();
    let mut record_state = 59;
    let record: Vec<[f32; 3]> = (0..images)
        .map(|_| [0; 3].map(|_| record_sd * normal(&mut record_state)))
        .collect();
    let linear = sfmtool_sfmr_format::colour_srgb_decode(100.0);
    let points: Vec<ImagesAndViews> = (0..30_u32)
        .map(|p| {
            let seen: Vec<u32> = (0..5).map(|k| (p + 3 * k) % images).collect();
            let views = (seen.iter().enumerate())
                .map(|(row, &image)| {
                    let gain = trend[image as usize] + TILE_SPREAD_STOPS * normal(&mut state);
                    let colour =
                        (record[image as usize]).map(|e| srgb_encode(linear * (gain + e).exp2()));
                    let noise: Vec<[f32; 3]> = (0..R * R)
                        .map(|_| colour.map(|c| c + 3.0 * normal(&mut state)))
                        .collect();
                    View {
                        record_variance: independent(record_sd * record_sd),
                        ..tile(row, |y, x| noise[y * R + x])
                    }
                })
                .collect();
            (seen, views)
        })
        .collect();
    let readings: Vec<(u32, GainReading)> = (points.iter())
        .flat_map(|(images, views)| {
            let refs: Vec<&View> = views.iter().collect();
            (images.iter().copied().zip(read_gains(&refs, R)))
                .filter_map(|(image, reading)| Some((image, reading?)))
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(readings.len(), 150);
    let gains = TileGains::fit(&readings, images as usize);
    (points, gains)
}

/// The spread of the tiles' own gains in [`tile_gain_points`], in stops.
const TILE_SPREAD_STOPS: f32 = 0.15;

#[test]
fn the_noise_floors_are_fitted_with_each_view_s_tile_gain_divided_out() {
    let (points, gains) = tile_gain_points(0.0);
    // The tiles' own spread is read back.
    let pooled = gains.pooled2.sqrt();
    assert!((0.1..0.22).contains(&pooled), "{pooled}");
    // With the gains divided out, the level floor is the noise; with
    // nothing divided out it holds the tiles' gains as well.
    let divided = level_floor(&points, Some(&gains), 0.0);
    assert!((2.85..3.15).contains(&divided), "{divided}");
    let as_they_are = level_floor(&points, None, 0.0);
    assert!(as_they_are > 6.0, "{as_they_are}");
}

#[test]
fn the_calibration_s_common_leftover_is_not_taken_off_the_gain_divided_differences() {
    // A calibration of these views takes each image's gain into its model
    // and leaves the tiles' own, so its common leftover is their spread.
    // Dividing out each view's gain removes that spread from the
    // differences the floors are fitted to; taking the leftover off them
    // again would leave about nothing of the noise's 3 levels, since the
    // leftover is some 9 levels a view.
    let (points, gains) = tile_gain_points(0.0);
    let floor = level_floor(&points, Some(&gains), TILE_SPREAD_STOPS);
    assert!((2.85..3.15).contains(&floor), "{floor}");
}

#[test]
fn the_record_error_s_part_common_to_the_channels_is_not_taken_off_the_gain_divided_differences() {
    // Each image's record is off by 0.1 stops in each channel,
    // independently, and its views carry that record error. A view's gain
    // is read from its light summed over the channels, so its image's trend
    // takes the mean of the image's three errors with it, which on a grey is
    // all the level plane holds of them, some 11 levels² a view. Taking
    // that off the level plane's differences again would leave some 2
    // levels of the noise's 3.
    let (points, gains) = tile_gain_points(0.1);
    let floor = level_floor(&points, Some(&gains), TILE_SPREAD_STOPS);
    assert!((2.85..3.15).contains(&floor), "{floor}");
}

#[test]
fn the_record_errors_of_the_consensus_views_are_taken_off_the_differences() {
    // Points of three views of a grey of 100 stored levels, each view's
    // record off by its own error in each channel, independently, with a
    // standard error of 0.05, 0.1 or 0.2 stops, and noise of 3 levels at
    // each texel and channel. A view's consensus is the mean of the other
    // two, so it carries half the mean of their record variances: some 9
    // levels² in each plane against the view's own 19 and the noise's 13
    // (9 times the consensus factor of 1.5). Taking off the view's own
    // record error alone would leave the consensus's in the floors, which
    // then read some 4.1 levels rather than the noise's 3.
    let sds = [0.05_f32, 0.1, 0.2];
    let linear = sfmtool_sfmr_format::colour_srgb_decode(100.0);
    let mut state = 67;
    let points: Vec<Vec<View>> = (0..500)
        .map(|p| {
            (0..3)
                .map(|row| {
                    let sd = sds[(p + row) % 3];
                    let colour =
                        [0; 3].map(|_| srgb_encode(linear * (sd * normal(&mut state)).exp2()));
                    let texels: Vec<[f32; 3]> = (0..R * R)
                        .map(|_| colour.map(|c| c + 3.0 * normal(&mut state)))
                        .collect();
                    View {
                        record_variance: independent(sd * sd),
                        ..tile(row, |y, x| texels[y * R + x])
                    }
                })
                .collect()
        })
        .collect();
    let model = ErrorModel {
        floors: [[0.0; 2]; 3],
        ..UNIT_MODEL
    };
    let mut rows = super::statistic::FitRows::default();
    for (p, views) in points.iter().enumerate() {
        let refs: Vec<&View> = views.iter().collect();
        rows.append(fit_rows(p as u32, &refs, &[], R, &model, 0.25));
    }
    let floors = fit_noise_floors(&rows).unwrap();
    for (p, floor) in floors.iter().enumerate() {
        let levels = (floor[0] + floor[1]).sqrt();
        assert!((2.7..3.3).contains(&levels), "plane {p}: {levels}");
    }
    // The statistic's expected error holds the same term. On a grey each
    // plane takes `a² R` of a record variance of `R` stops² in each channel,
    // so a consensus of two views whose record variances are 0.01 stops²
    // adds `v(2) a² 0.01`, half of the view's own.
    let a = super::statistic::levels_per_stop(100.0);
    let (none, record) = (RecordVariance::default(), independent(0.01));
    let own = super::statistic::expected_variance([100.0; 3], 2, 1.0, 1.0, record, none, &model);
    let both = super::statistic::expected_variance([100.0; 3], 2, 1.0, 1.0, record, record, &model);
    for p in 0..3 {
        assert!((own[p] / (a * a * 0.01) - 1.0).abs() < 1e-3, "{own:?}");
        assert!((both[p] / (a * a * 0.015) - 1.0).abs() < 1e-3, "{both:?}");
    }
}

#[test]
fn the_record_error_s_exposure_part_moves_the_three_channels_together() {
    // Points of three views of a grey of 100 stored levels, each view's
    // record off by an exposure error of 0.1 stops, the same in its three
    // channels, with noise of 3 levels at each texel and channel. On a grey
    // an error common to the channels moves only the level plane, by
    // `√3 a` a stop: some 32 levels² a view against the noise's 9. Taken as
    // three independent channels of 0.1 stops each, the record error would
    // give each plane a third of that, so the level floor would hold the
    // rest, some 5.4 levels, and the chroma planes, which hold none of it,
    // would have about 16 levels² a row taken off the noise's 13.5.
    let sd = 0.1_f32;
    let linear = sfmtool_sfmr_format::colour_srgb_decode(100.0);
    let mut state = 83;
    let points: Vec<Vec<View>> = (0..500)
        .map(|_| {
            (0..3)
                .map(|row| {
                    let exposure = sd * normal(&mut state);
                    let colour = srgb_encode(linear * exposure.exp2());
                    let texels: Vec<[f32; 3]> = (0..R * R)
                        .map(|_| [0; 3].map(|_| colour + 3.0 * normal(&mut state)))
                        .collect();
                    View {
                        record_variance: RecordVariance {
                            exposure: sd * sd,
                            channel: 0.0,
                        },
                        ..tile(row, |y, x| texels[y * R + x])
                    }
                })
                .collect()
        })
        .collect();
    let model = ErrorModel {
        floors: [[0.0; 2]; 3],
        ..UNIT_MODEL
    };
    let mut rows = super::statistic::FitRows::default();
    for (p, views) in points.iter().enumerate() {
        let refs: Vec<&View> = views.iter().collect();
        rows.append(fit_rows(p as u32, &refs, &[], R, &model, 0.25));
    }
    let floors = fit_noise_floors(&rows).unwrap();
    for (p, floor) in floors.iter().enumerate() {
        let levels = (floor[0] + floor[1]).sqrt();
        assert!((2.7..3.3).contains(&levels), "plane {p}: {levels}");
    }
    // The statistic's expected error holds the same term: `3 a² σ_t²` in
    // the level plane and none in the chroma planes.
    let a = super::statistic::levels_per_stop(100.0);
    let record = RecordVariance {
        exposure: 0.01,
        channel: 0.0,
    };
    let none = RecordVariance::default();
    let expected =
        super::statistic::expected_variance([100.0; 3], 2, 1.0, 1.0, record, none, &model);
    assert!(
        (expected[0] / (3.0 * a * a * 0.01) - 1.0).abs() < 1e-3,
        "{expected:?}"
    );
    assert!(
        expected[1].abs() < 1e-3 && expected[2].abs() < 1e-3,
        "{expected:?}"
    );
}

#[test]
fn the_chromatic_leftover_sums_to_zero_over_the_channels() {
    // Five views of a grey of 100 stored levels with a chromatic error at
    // each texel: per channel `s · n_c` stops less the mean of the three,
    // so the three sum to zero and each has the spread `κ_x = s √(2/3)`,
    // what the calibration reads as its chromatic leftover. Each texel and
    // channel has noise of 3 levels too. The error is drawn per texel, not
    // per view, so that the fit reads many draws of it.
    let s = 0.15_f32;
    let kx = s * (2.0_f32 / 3.0).sqrt();
    let linear = sfmtool_sfmr_format::colour_srgb_decode(100.0);
    let mut state = 31;
    let points: Vec<Vec<View>> = (0..30)
        .map(|_| {
            (0..5)
                .map(|row| {
                    let texels: Vec<[f32; 3]> = (0..R * R)
                        .map(|_| {
                            let e = [0; 3].map(|_| s * normal(&mut state));
                            let mean = (e[0] + e[1] + e[2]) / 3.0;
                            e.map(|e| {
                                srgb_encode(linear * (e - mean).exp2()) + 3.0 * normal(&mut state)
                            })
                        })
                        .collect();
                    tile(row, |y, x| texels[y * R + x])
                })
                .collect()
        })
        .collect();
    let model = ErrorModel {
        floors: [[0.0; 2]; 3],
        chromatic_stops: kx,
        ..UNIT_MODEL
    };
    // On a grey the error moves no level: the expected error of the level
    // plane holds none of it, and each chroma plane holds `(3/2) κ_x² a²`,
    // here times 2 for a consensus of one other view.
    let a = super::statistic::levels_per_stop(100.0);
    let none = RecordVariance::default();
    let expected = super::statistic::expected_variance([100.0; 3], 1, 1.0, 1.0, none, none, &model);
    assert!(expected[0].abs() < 1e-3, "{expected:?}");
    for p in [1, 2] {
        let want = 2.0 * 1.5 * kx * kx * a * a;
        assert!((expected[p] / want - 1.0).abs() < 1e-3, "{expected:?}");
    }
    // So the level floor the fit reads is the noise's 3 levels. Taking the
    // chromatic leftover as three independent channels would take some 16
    // levels² off the level plane's differences, more than the noise's 9.
    // The chroma planes read the noise's 3 levels too, under a chromatic
    // term of some 32 levels² a row against the noise's 12, each with the
    // consensus factor of four others.
    let mut rows = super::statistic::FitRows::default();
    for (p, views) in points.iter().enumerate() {
        let refs: Vec<&View> = views.iter().collect();
        rows.append(fit_rows(p as u32, &refs, &[], R, &model, 0.25));
    }
    let floors = fit_noise_floors(&rows).unwrap();
    for (p, floor) in floors.iter().enumerate() {
        let levels = (floor[0] + floor[1]).sqrt();
        assert!((2.8..3.2).contains(&levels), "plane {p}: {levels}");
    }
}

#[test]
fn an_image_s_tile_spread_is_not_widened_by_a_few_glare_views() {
    // Image 0's views deviate from its trend with a spread of 0.1 stops,
    // and a tenth of them are a stop brighter, as under glare; image 1's
    // spread is 0.2 stops. Image 2 has one view, two stops off.
    let mut state = 41;
    let reading = |gain: f32| GainReading {
        gain,
        spread: 0.05,
        texels: 400,
        halves: None,
        views: 20,
    };
    let mut readings: Vec<(u32, GainReading)> = Vec::new();
    let mut plain = Vec::new();
    for k in 0..400 {
        let glare = if k % 10 == 0 { 1.0 } else { 0.0 };
        let deviation = 0.1 * normal(&mut state) + glare;
        plain.push(deviation);
        readings.push((0, reading(0.2 + deviation)));
        readings.push((1, reading(-0.1 + 0.2 * normal(&mut state))));
    }
    readings.push((2, reading(2.0)));
    let gains = TileGains::fit(&readings, 3);
    let mean = plain.iter().sum::<f32>() / plain.len() as f32;
    let sd = (plain.iter().map(|d| (d - mean).powi(2)).sum::<f32>() / plain.len() as f32).sqrt();
    assert!(sd > 0.3, "the glare views widen a plain spread: {sd}");
    let [own0, own1, own2] = [0, 1, 2].map(|i| gains.spread2[i].sqrt());
    assert!((0.08..0.13).contains(&own0), "{own0}");
    assert!((0.16..0.24).contains(&own1), "{own1}");
    // The image with one view takes about the pooled spread.
    let pooled = gains.pooled2.sqrt();
    assert!(
        (own2 - pooled).abs() < 0.2 * pooled,
        "{own2} against {pooled}"
    );
}

/// One point read as `views`, with `reference` among them.
fn point_read(views: Vec<View>, reference: Option<usize>) -> PointRead {
    PointRead {
        point: 0,
        measured: false,
        reference,
        views,
        not_judged: Vec::new(),
    }
}

#[test]
fn in_a_two_view_point_the_flag_goes_to_the_view_that_is_not_the_reference() {
    // Two views that differ over a 6 × 6 block. Nothing says which of the
    // two is right, and the rule alone flags the view with the block, whose
    // region is the stronger. Whichever view is the reference, the other
    // takes every flagged texel.
    let block = |y: usize, x: usize| (8..14).contains(&y) && (8..14).contains(&x);
    let views = || {
        vec![
            tile(0, |_, _| [100.0; 3]),
            tile(1, |y, x| if block(y, x) { [200.0; 3] } else { [100.0; 3] }),
        ]
    };
    let options = ClearInconsistentColourOptions::default();
    for reference in [0, 1] {
        let point = point_read(views(), Some(reference));
        let judged = judge_point(&point, R, &UNIT_MODEL, 1.0, 1, &options);
        let of = |row: usize| judged.views.iter().find(|v| v.row == row).unwrap();
        let (kept, other) = (of(reference), of(1 - reference));
        assert_eq!(
            kept.decision,
            ColourDecision::Clean,
            "reference {reference}"
        );
        assert_eq!(kept.flagged_texels, 0);
        assert_eq!(other.decision, ColourDecision::KeptWhole);
        assert_eq!(other.flagged_texels, 36, "reference {reference}");
        assert!(other.read_texels >= other.flagged_texels);
        // The view with the block is brighter, and the one without darker.
        let expected = if reference == 0 {
            ColourDirection::Brighter
        } else {
            ColourDirection::Darker
        };
        assert_eq!(other.direction, Some(expected));
    }
    // A single view has nothing to be compared with.
    let alone = judge_point(
        &point_read(views().split_off(1), None),
        R,
        &UNIT_MODEL,
        1.0,
        1,
        &options,
    );
    assert!(alone.views.is_empty());
    assert_eq!(
        alone.not_judged,
        vec![(1, NotJudgedReason::TooFewCalibratedViews)]
    );
}

#[test]
fn a_view_is_retired_over_its_point_s_limit_and_kept_whole_under_it() {
    // One view of four differs over a block of 12 × 12 texels, a quarter of
    // the tile.
    let block = |y: usize, x: usize| y < 12 && x < 12;
    let views = || {
        let mut views: Vec<View> = (0..3).map(|row| tile(row, |_, _| [100.0; 3])).collect();
        views.push(tile(
            3,
            |y, x| {
                if block(y, x) {
                    [40.0; 3]
                } else {
                    [100.0; 3]
                }
            },
        ));
        views
    };
    let decide = |measured: bool, surface: f32, flat: f32| {
        let mut point = point_read(views(), Some(0));
        point.measured = measured;
        for view in &mut point.views {
            view.measured = measured;
        }
        let options = ClearInconsistentColourOptions {
            max_flagged_share_surface: surface,
            max_flagged_share_flat: flat,
            ..Default::default()
        };
        let mut judged = judge_point(&point, R, &UNIT_MODEL, 1.0, 1, &options);
        assert!(judged.not_judged.is_empty());
        let view = judged.views.pop().unwrap();
        assert_eq!((view.read_texels, view.flagged_texels), (576, 144));
        assert_eq!(view.direction, Some(ColourDirection::Darker));
        for other in &judged.views {
            assert_eq!(other.decision, ColourDecision::Clean);
        }
        view.decision
    };
    // The defaults are the two chosen limits.
    let defaults = ClearInconsistentColourOptions::default();
    assert_eq!(
        defaults.max_flagged_share_surface,
        MAX_FLAGGED_SHARE_SURFACE
    );
    assert_eq!(defaults.max_flagged_share_flat, MAX_FLAGGED_SHARE_FLAT);
    assert_eq!(
        (MAX_FLAGGED_SHARE_SURFACE, MAX_FLAGGED_SHARE_FLAT),
        (0.33, 0.5)
    );
    // A quarter is under both, so the view is kept whole on a measured point
    // and on a flat one.
    assert_eq!(decide(true, 0.33, 0.5), ColourDecision::KeptWhole);
    assert_eq!(decide(false, 0.33, 0.5), ColourDecision::KeptWhole);
    // Each state reads its own limit: a limit under a quarter retires the
    // view of the state it is the limit of, and only that one.
    assert_eq!(decide(true, 0.2, 0.5), ColourDecision::Retired);
    assert_eq!(decide(false, 0.33, 0.2), ColourDecision::Retired);
    assert_eq!(decide(true, 0.33, 0.2), ColourDecision::KeptWhole);
    assert_eq!(decide(false, 0.2, 0.5), ColourDecision::KeptWhole);
    // At the limit is not over it.
    assert_eq!(decide(true, 0.25, 0.5), ColourDecision::KeptWhole);
    assert_eq!(decide(false, 0.33, 0.25), ColourDecision::KeptWhole);
}

#[test]
fn options_out_of_range_are_errors() {
    let bad = |change: fn(&mut ClearInconsistentColourOptions)| {
        let mut options = ClearInconsistentColourOptions::default();
        change(&mut options);
        matches!(
            options.validate(),
            Err(ClearInconsistentColourError::Options(_))
        )
    };
    assert!(ClearInconsistentColourOptions::default().validate().is_ok());
    assert!(bad(|o| o.texel_quantile = 1.0));
    assert!(bad(|o| o.texel_quantile = f64::NAN));
    assert!(bad(|o| o.view_quantile = 0.0));
    assert!(bad(|o| o.max_flagged_share_surface = 1.5));
    assert!(bad(|o| o.max_flagged_share_flat = -0.1));
    assert!(bad(|o| o.max_flagged_share_flat = f32::NAN));
    assert!(bad(|o| o.pair_max_angle_deg = 0.0));
    assert!(bad(|o| o.pair_max_scale_ratio = 0.9));
    assert!(bad(|o| o.pair_max_scale_ratio = f64::INFINITY));
    assert!(bad(|o| o.sampler = SamplerChoice::PerView {
        anisotropic_threshold: f64::NAN
    }));
}

/// The unit direction `tilt_deg` off the patch's normal, toward `azimuth_deg`
/// from its `u` axis.
fn direction_at(tilt_deg: f64, azimuth_deg: f64) -> [f64; 3] {
    let (tilt, azimuth) = (tilt_deg.to_radians(), azimuth_deg.to_radians());
    [
        tilt.sin() * azimuth.cos(),
        tilt.sin() * azimuth.sin(),
        tilt.cos(),
    ]
}

/// `count` directions spread over the cone within 65° of the normal, by the
/// golden angle.
fn spread_directions(count: usize) -> Vec<[f64; 3]> {
    (0..count)
        .map(|k| {
            direction_at(
                10.0 + 55.0 * (k as f64 / (count - 1) as f64),
                137.5 * k as f64,
            )
        })
        .collect()
}

/// A model of the view-direction terms of points whose coefficients spread by
/// 0.4 stops and whose views vary by 0.08 stops beside them, a tenth of the
/// variance they vary by with no term.
fn term_model() -> DirectionTermModel {
    DirectionTermModel {
        coefficient_variance: 0.16,
        leftover_variance: 0.0064,
        leftover_share: 0.1,
        noise_factor: 1.0,
        min_views: MIN_TERM_VIEWS,
    }
}

/// The error model of [`term_model`]'s reconstruction: a noise floor of one
/// level, and the common leftover the views vary by with no term.
const TERM_ERROR_MODEL: ErrorModel = ErrorModel {
    floors: [[1.0, 0.0]; 3],
    common_stops: 0.253,
    chromatic_stops: 0.0,
};

/// Views of one grey patch from `directions`, each brighter than 100 stored
/// levels by `stops` of its place and direction.
fn views_from(directions: &[[f64; 3]], stops: impl Fn(usize, [f64; 3]) -> f64) -> Vec<View> {
    (directions.iter().enumerate())
        .map(|(row, &direction)| {
            let level = scale_light(100.0, stops(row, direction).exp2() as f32);
            let mut view = tile(row, |_, _| [level; 3]);
            view.direction = direction;
            view.direction_in_patch = direction.map(|d| d as f32);
            view
        })
        .collect()
}

/// The coefficients of the planted trend, in stops.
const TREND: [f64; 3] = [0.7, 0.4, -1.0];

fn trend(direction: [f64; 3]) -> f64 {
    (0..3).map(|a| TREND[a] * direction[a]).sum()
}

/// The rows of `views` that are flagged at the bar 9, a difference of three
/// expected errors, through the terms of [`term_model`] where `with_term`.
fn flagged_rows(mut views: Vec<View>, with_term: bool) -> Vec<usize> {
    if with_term {
        assert!(term_model().take_terms(&mut views, R));
        // Each view is judged with the share of the common leftover that the
        // term leaves, not with the whole.
        for view in &views {
            assert_eq!(view.direction_term.unwrap().leftover_share, 0.1);
        }
    }
    let options = ClearInconsistentColourOptions::default();
    let point = point_read(views, None);
    let judged = judge_point(&point, R, &TERM_ERROR_MODEL, 9.0, 4, &options);
    assert!(judged.not_judged.is_empty());
    (judged.views.iter())
        .filter(|view| view.flagged_texels > 0)
        .map(|view| view.row)
        .collect()
}

#[test]
fn a_smooth_trend_with_the_viewing_direction_is_not_flagged_through_the_direction_term() {
    let directions = spread_directions(16);
    let views = views_from(&directions, |_, d| trend(d));
    // With no term the views furthest from the others along the trend are.
    assert!(!flagged_rows(views.clone(), false).is_empty());
    assert_eq!(flagged_rows(views, true), Vec::<usize>::new());
}

#[test]
fn a_glare_view_is_flagged_through_the_direction_term_and_no_other_view_is() {
    let directions = spread_directions(16);
    // The glare is planted in a view near the normal, one half way out and
    // the outermost, on the trend and on a patch with none.
    for glare in [0, 8, 15] {
        for size in [0.0, 1.0] {
            let views = views_from(&directions, |row, d| {
                size * trend(d) + if row == glare { 1.3 } else { 0.0 }
            });
            assert_eq!(flagged_rows(views, true), vec![glare], "trend {size}");
        }
    }
    // Among six views.
    let six = spread_directions(6);
    for glare in 0..6 {
        let views = views_from(&six, |row, _| if row == glare { 1.3 } else { 0.0 });
        assert_eq!(flagged_rows(views, true), vec![glare]);
    }
}

#[test]
fn a_point_with_few_views_or_one_viewing_direction_is_compared_as_with_no_term() {
    let few = spread_directions(MIN_TERM_VIEWS - 1);
    // Every view of a point at infinity is given the patch's normal.
    let one = vec![[0.0, 0.0, 1.0]; 12];
    let oblique = vec![direction_at(40.0, 20.0); 12];
    for directions in [few, one, oblique] {
        // Views that differ, so that what they are compared to matters.
        let views = views_from(&directions, |row, d| trend(d) + 0.1 * row as f64);
        let mut with_term = views.clone();
        assert!(!term_model().take_terms(&mut with_term, R));
        let q = |views: &[View]| {
            let refs: Vec<&View> = views.iter().collect();
            let read: Vec<&[bool]> = views.iter().map(|v| v.read.as_slice()).collect();
            compare(
                &refs,
                &read,
                &read,
                &vec![false; refs.len()],
                R,
                &TERM_ERROR_MODEL,
            )
            .into_iter()
            .flat_map(|view| view.q)
            .map(f32::to_bits)
            .collect::<Vec<u32>>()
        };
        assert!(q(&views).iter().any(|&bits| f32::from_bits(bits) > 0.0));
        assert_eq!(q(&with_term), q(&views));
    }
    // No view at all, and views with no texel read.
    assert!(!term_model().take_terms(&mut [], R));
    let mut unread = views_from(&spread_directions(8), |_, d| trend(d));
    for view in &mut unread {
        view.read.fill(false);
    }
    assert!(!term_model().take_terms(&mut unread, R));
}

/// Readings of `directions` with the gain `gain(place, direction)` and no
/// noise of their own.
fn readings_of(
    directions: &[[f64; 3]],
    mut gain: impl FnMut(usize, [f64; 3]) -> f64,
) -> Vec<DirectionReading> {
    (directions.iter().enumerate())
        .map(|(k, &d)| DirectionReading {
            direction: d.into(),
            gain: gain(k, d),
            noise2: 0.0,
            record2: 0.0,
        })
        .collect()
}

#[test]
fn four_views_have_a_term_that_removes_part_of_a_trend_and_three_have_none() {
    let views = |count: usize| views_from(&spread_directions(count), |_, d| trend(d));
    // The largest difference of a view of `views` from the others, in
    // expected errors: the square root of its largest `q`.
    let largest = |views: &[View]| {
        let refs: Vec<&View> = views.iter().collect();
        let read: Vec<&[bool]> = views.iter().map(|v| v.read.as_slice()).collect();
        let common = vec![false; refs.len()];
        (compare(&refs, &read, &read, &common, R, &TERM_ERROR_MODEL).iter())
            .flat_map(|view| view.q.iter().copied())
            .fold(0.0_f32, f32::max)
            .sqrt()
    };
    let mut three = views(3);
    assert!(!term_model().take_terms(&mut three, R));
    assert!(three.iter().all(|view| view.direction_term.is_none()));
    let mut four = views(4);
    let without = largest(&four);
    assert!(term_model().take_terms(&mut four, R));
    assert!(four.iter().all(|view| view.direction_term.is_some()));
    let with = largest(&four);
    assert!(with < 0.8 * without, "{with} against {without}");
    // One of four views left out leaves too few, and one of five does not.
    for (count, enough) in [(4, false), (5, true)] {
        let mut views = views(count);
        views[1].left_out = true;
        assert_eq!(term_model().take_terms(&mut views, R), enough);
        for view in &views {
            assert_eq!(view.direction_term.is_some(), enough, "{count} views");
        }
    }
}

#[test]
fn a_term_of_four_views_is_finite_whatever_the_directions_and_gains() {
    // Three of the four in one direction, all four on one arc, and four
    // directions within a hundredth of a degree: the three a view is compared
    // through leave at least one coefficient to the shrinkage alone.
    let one = direction_at(20.0, 30.0);
    let layouts = [
        vec![one, one, one, direction_at(50.0, 200.0)],
        (0..4).map(|k| direction_at(15.0 * k as f64, 0.0)).collect(),
        (0..4)
            .map(|k| direction_at(30.0 + 0.0025 * k as f64, 0.0))
            .collect(),
        spread_directions(4),
    ];
    // Gains that agree, one that differs, and gains so far apart that each is
    // an outlier to the others.
    let gains = [[0.0; 4], [0.0, 1.3, 0.0, 0.0], [0.0, 3.0, 7.0, 13.0]];
    let models = [
        term_model(),
        // Coefficients known to spread far, and views with no leftover.
        DirectionTermModel {
            coefficient_variance: 1e6,
            ..term_model()
        },
        DirectionTermModel {
            leftover_variance: 0.0,
            ..term_model()
        },
    ];
    for directions in &layouts {
        for gains in gains {
            let views = readings_of(directions, |k, _| gains[k]);
            for model in &models {
                for skip in 0..4 {
                    let term =
                        (model.term(&views, Some(skip), &views[skip].direction)).expect("a term");
                    let own = directions[skip].map(|d| d as f32);
                    for from in directions {
                        let from = from.map(|d| d as f32);
                        assert!(term.stops_between(from, own).is_finite(), "{term:?}");
                        assert!(term.variance_between(from, own).is_finite(), "{term:?}");
                    }
                    assert!(term.coefficients.iter().all(|b| b.is_finite()), "{term:?}");
                }
                assert!((model.own_errors(&views).iter())
                    .all(|error| error.is_some_and(f64::is_finite)));
            }
        }
    }
}

#[test]
fn a_moderate_outlying_view_moves_few_predictions_past_their_error_and_flags_no_more_good_views() {
    // Points of four to seven views, their coefficients drawn at the
    // model's spread of 0.4 stops and each view off by its leftover of 0.08,
    // with one view 0.3 or 0.5 stops brighter or darker than that: four to
    // six leftovers, which few views cannot always tell from a trend.
    const POINTS: usize = 600;
    let model = term_model();
    let mut state = 23;
    for count in MIN_TERM_VIEWS..=7 {
        let directions = spread_directions(count);
        // View `j` less the median of the others, each brought to its
        // direction by `term`, the brightness the term gives that direction
        // against the mean of the others', and the expected error.
        let compared = |views: &[DirectionReading], j: usize, term: Option<&DirectionTerm>| {
            let own = directions[j].map(|d| d as f32);
            let mut mean = [0.0_f32; 3];
            let mut others = Vec::new();
            for k in (0..count).filter(|&k| k != j) {
                let from = directions[k].map(|d| d as f32);
                mean = [0, 1, 2].map(|a| mean[a] + from[a] / (count - 1) as f32);
                let brought = term.map_or(0.0, |term| term.stops_between(from, own));
                others.push(views[k].gain as f32 + brought);
            }
            let difference = views[j].gain as f32 - crate::numeric::median(&others);
            let factor = 1.0 + crate::numeric::median_variance(count - 1);
            let whole = TERM_ERROR_MODEL.common_stops.powi(2) * factor;
            match term {
                None => (difference, 0.0, whole.sqrt()),
                Some(term) => {
                    let variance = whole * term.leftover_share + term.variance_between(mean, own);
                    (difference, term.stops_between(mean, own), variance.sqrt())
                }
            }
        };
        for size in [0.3, 0.5] {
            let (mut moved, mut flagged, mut flagged_without) = (0, 0, 0);
            for point in 0..POINTS {
                let own = [0; 3].map(|_| 0.4 * f64::from(normal(&mut state)));
                let clean = readings_of(&directions, |_, d| {
                    (0..3).map(|a| own[a] * d[a]).sum::<f64>()
                        + 0.08 * f64::from(normal(&mut state))
                });
                let outlier = point % count;
                let mut views = clean.clone();
                views[outlier].gain += if (point / count) % 2 == 0 {
                    size
                } else {
                    -size
                };
                // The outlying view's own reading is not in its prediction.
                assert_eq!(
                    model.term(&views, Some(outlier), &views[outlier].direction),
                    model.term(&clean, Some(outlier), &clean[outlier].direction)
                );
                for j in (0..count).filter(|&j| j != outlier) {
                    let term = model.term(&views, Some(j), &views[j].direction).unwrap();
                    let (difference, trend, off_by) = compared(&views, j, Some(&term));
                    let (_, clean_trend, _) = compared(
                        &clean,
                        j,
                        model.term(&clean, Some(j), &clean[j].direction).as_ref(),
                    );
                    moved += usize::from((trend - clean_trend).abs() > off_by);
                    flagged += usize::from(difference.abs() > 3.0 * off_by);
                    let (difference, _, off_by) = compared(&views, j, None);
                    flagged_without += usize::from(difference.abs() > 3.0 * off_by);
                }
            }
            let good = POINTS * (count - 1);
            let context = format!(
                "{count} views, {size} stops, of {good} good views: {moved} moved, \
                 {flagged} flagged, {flagged_without} with no term"
            );
            // Under 15% of the good views' predictions move by more than the
            // error expected of the comparison, and under half as many good
            // views are flagged as with no term.
            assert!(20 * moved < 3 * good, "{context}");
            assert!(2 * flagged < flagged_without, "{context}");
        }
    }
}

#[test]
fn the_coefficients_are_drawn_to_zero_where_the_views_say_little_of_them() {
    let model = term_model();
    // The coefficients a view past the last of `views` is compared through,
    // which are fitted to every one of `views`.
    let coefficients = |model: &DirectionTermModel, views: &[DirectionReading]| {
        let and_one_more = [views, &views[..1]].concat();
        (model
            .term(&and_one_more, Some(views.len()), &views[0].direction)
            .unwrap())
        .coefficients
    };
    // Many views spread widely give the planted coefficients back.
    let wide = readings_of(&spread_directions(40), |_, d| 0.5 * trend(d));
    let found = coefficients(&model, &wide);
    for a in 0..3 {
        let planted = 0.5 * TREND[a] as f32;
        assert!(
            (found[a] - planted).abs() < 0.12 * 0.5,
            "axis {a}: {found:?}"
        );
    }
    // Six views within a few degrees of each other say little: a difference
    // of the leftover's size between them moves the coefficients by under a
    // half of the spread of 0.4.
    let near: Vec<[f64; 3]> = (0..6)
        .map(|k| direction_at(30.0 + 1.5 * (k % 3) as f64, 20.0 + 3.0 * k as f64))
        .collect();
    let views = readings_of(&near, |k, _| 0.08 * [1.0, -1.0][k % 2]);
    let size = |c: [f32; 3]| c.iter().map(|v| v * v).sum::<f32>().sqrt();
    let shrunk = size(coefficients(&model, &views));
    assert!(shrunk < 0.2, "{shrunk}");
    // Were the coefficients known to spread far, the same views would give
    // large ones.
    let loose = DirectionTermModel {
        coefficient_variance: 1e4,
        ..model
    };
    let free = size(coefficients(&loose, &views));
    assert!(free > 0.8, "{free}");
}

#[test]
fn the_spread_of_the_coefficients_and_the_leftover_are_read_from_the_points() {
    // Points of 6 to 17 views whose coefficients spread by 0.4 stops and
    // whose views vary by 0.08 beside them, one view in fifteen with a glare
    // of a stop.
    let points = |count: usize, spread: f64, state: &mut u64| -> Vec<Vec<DirectionReading>> {
        (0..count)
            .map(|p| {
                let n = 6 + p % 12;
                let directions: Vec<[f64; 3]> = (0..n)
                    .map(|k| {
                        let tilt = 10.0 + 50.0 * ((k * 7 + p) % n) as f64 / n as f64;
                        direction_at(tilt, 137.5 * k as f64 + 31.0 * p as f64)
                    })
                    .collect();
                let own = [0; 3].map(|_| spread * f64::from(normal(state)));
                readings_of(&directions, |k, d| {
                    let glare = if (k + p) % 15 == 0 { 1.0 } else { 0.0 };
                    (0..3).map(|a| own[a] * d[a]).sum::<f64>()
                        + 0.08 * f64::from(normal(state))
                        + glare
                })
            })
            .collect()
    };
    let fit = |points: &[Vec<DirectionReading>]| {
        DirectionTermModel::fit(points, 1.0, &Progress::none()).unwrap()
    };
    let mut state = 91;
    let model = fit(&points(300, 0.4, &mut state)).unwrap();
    let (spread, leftover) = (
        model.coefficient_variance.sqrt(),
        model.leftover_variance.sqrt(),
    );
    assert!((0.34..0.46).contains(&spread), "{spread}");
    assert!((0.07..0.095).contains(&leftover), "{leftover}");
    // The views' brightness varies more with no term, by what the term took.
    assert!(model.leftover_share < 0.4, "{}", model.leftover_share);
    // Where nothing depends on the direction the term leaves the views as
    // they are, or all but.
    if let Some(model) = fit(&points(300, 0.0, &mut state)) {
        assert!(model.coefficient_variance.sqrt() < 0.1, "{model:?}");
        assert!(model.leftover_share > 0.85, "{model:?}");
    }
    // Points of four and five views have a term under the figures but no part
    // in them, however far their coefficients spread.
    let more = points(300, 0.4, &mut state);
    let mut with_few = more.clone();
    with_few.extend((0..600).map(|p| {
        let own = [0; 3].map(|_| 3.0 * f64::from(normal(&mut state)));
        readings_of(&spread_directions(4 + p % 2), |_, d| {
            (0..3).map(|a| own[a] * d[a]).sum()
        })
    }));
    assert!(fit(&more).is_some());
    assert_eq!(fit(&with_few), fit(&more));
    // Too few points, or none that can have a term, give no model.
    let few = points(MIN_FIT_POINTS - 1, 0.4, &mut state);
    assert_eq!(fit(&few), None);
    assert_eq!(fit(&[]), None);
    let one = vec![readings_of(&[[0.0, 0.0, 1.0]; 9], |k, _| 0.1 * k as f64); 40];
    assert_eq!(fit(&one), None);
    // A cancelled run stops.
    let flag = AtomicBool::new(true);
    let sink = |_: Event<'_>| {};
    let cancelled = Progress::to(&sink).cancelled_by(&flag);
    let many = points(MIN_FIT_POINTS, 0.4, &mut state);
    assert!(DirectionTermModel::fit(&many, 1.0, &cancelled).is_err());
}

#[test]
fn an_image_s_record_error_is_not_in_the_leftover_fitted_beside_the_direction_term() {
    // Views that vary by 0.05 stops of their own and by the error of their
    // image's record, 0.08 stops, which their readings state.
    let mut state = 17;
    let points: Vec<Vec<DirectionReading>> = (0..300)
        .map(|p| {
            let directions: Vec<[f64; 3]> = (0..10)
                .map(|k| direction_at(10.0 + 5.0 * k as f64, 137.5 * k as f64 + 31.0 * p as f64))
                .collect();
            let own = [0; 3].map(|_| 0.4 * f64::from(normal(&mut state)));
            let mut readings = readings_of(&directions, |_, d| {
                (0..3).map(|a| own[a] * d[a]).sum::<f64>()
                    + 0.05 * f64::from(normal(&mut state))
                    + 0.08 * f64::from(normal(&mut state))
            });
            for reading in &mut readings {
                reading.record2 = 0.08 * 0.08;
            }
            readings
        })
        .collect();
    let model = DirectionTermModel::fit(&points, 1.0, &Progress::none())
        .unwrap()
        .unwrap();
    // With the record error left in it the leftover would be 0.094.
    let leftover = model.leftover_variance.sqrt();
    assert!((0.03..0.07).contains(&leftover), "{leftover}");
}

#[test]
fn a_view_s_own_error_and_its_record_s_are_each_in_the_expected_error_once() {
    // A calibration whose half fits' records add a quarter to the variance
    // of the common part of its held-out residuals and a half to that of the
    // chromatic part, and whose leftover holds the noise of the
    // other views beside the spread of one view.
    let mut record = demo().colour_model().calibration().unwrap().clone();
    record.held_out_leftover_common_stops = 0.13;
    record.held_out_leftover_chromatic_stops = 0.06;
    record.held_out_view_spread_common_stops = Some(0.1);
    record.held_out_view_spread_chromatic_stops = Some(0.05);
    record.held_out_record_variance_ratio_common = Some(0.25);
    record.held_out_record_variance_ratio_chromatic = Some(0.5);
    let model = ErrorModel::with_floors([[0.0; 2]; 3], Some(&record));
    // One view against another, on a grey, each of an image whose record is
    // known to 0.03 and 0.02 stops. The level plane takes the views' own
    // error, 0.1² / 1.25 each, and the records' errors at their own size.
    let per_stop = 40.0_f32;
    let known = RecordVariance {
        exposure: 0.03 * 0.03,
        channel: 0.02 * 0.02,
    };
    let [level, chroma, _] =
        super::statistic::expected_variance_at([per_stop; 3], 1, 1.0, 1.0, known, known, &model);
    let want = 3.0 * per_stop.powi(2) * 2.0 * (0.01 / 1.25 + 0.0009);
    assert!((level / want - 1.0).abs() < 1e-4, "{level} against {want}");
    let want = 1.5 * per_stop.powi(2) * 2.0 * (0.0025 / 1.5 + 0.0004);
    assert!((chroma / want - 1.0).abs() < 1e-4, "{chroma}, {want}");
    // A calibration that measured neither the spread nor the ratio has its
    // leftover whole.
    record.held_out_view_spread_common_stops = None;
    record.held_out_view_spread_chromatic_stops = None;
    record.held_out_record_variance_ratio_common = None;
    record.held_out_record_variance_ratio_chromatic = None;
    let whole = ErrorModel::with_floors([[0.0; 2]; 3], Some(&record));
    assert_eq!((whole.common_stops, whole.chromatic_stops), (0.13, 0.06));
}

#[test]
fn a_view_with_a_term_is_expected_to_be_off_by_the_leftover_it_leaves_and_its_prediction() {
    // A view 60° off the normal against three views at the normal, all of
    // one saturated colour, with a term that says a patch is 0.5 stops
    // brighter along `u`, known to 0.1.
    let colour = [180.0_f32, 100.0, 60.0];
    let mut views: Vec<View> = (0..4).map(|row| tile(row, |_, _| colour)).collect();
    let (tilt, term) = (
        60.0_f32.to_radians().sin(),
        DirectionTerm {
            coefficients: [0.5, 0.0, 0.0],
            covariance: [[0.01, 0.0, 0.0], [0.0; 3], [0.0; 3]],
            leftover_share: 0.25,
        },
    );
    views[3].direction_in_patch = [tilt, 0.0, 0.5];
    let q_and_level = |views: &[View], model: &ErrorModel| {
        let refs: Vec<&View> = views.iter().collect();
        let read: Vec<&[bool]> = views.iter().map(|v| v.read.as_slice()).collect();
        let compared =
            compare(&refs, &read, &read, &vec![false; refs.len()], R, model).swap_remove(3);
        (compared.q[0], compared.level[0])
    };
    let model = ErrorModel {
        common_stops: 0.2,
        ..UNIT_MODEL
    };
    // With no term the views agree.
    assert_eq!(q_and_level(&views, &model), (0.0, 0.0));
    views[3].direction_term = Some(term);
    let (q, level) = q_and_level(&views, &model);
    // Brought to the view's direction the others are brighter by 0.5 sin 60°
    // stops, so the view is darker by that change of the level plane.
    let directed = colour.map(|e| scale_light(e, (0.5 * tilt).exp2()));
    let sum = |c: [f32; 3]| c.iter().sum::<f32>() / 3.0_f32.sqrt();
    let difference = sum(colour) - sum(directed);
    let per_stop = sum(directed.map(super::statistic::levels_per_stop));
    let factor = 1.0 + crate::numeric::median_variance(3);
    let expected =
        factor * (1.0 + 0.25 * 0.04 * per_stop.powi(2)) + 0.01 * tilt.powi(2) * per_stop.powi(2);
    let want = difference / expected.sqrt();
    assert!(difference < -10.0);
    assert!((level / want - 1.0).abs() < 1e-3, "{level} against {want}");
    // The chroma planes are read as with no term: they agree.
    assert!((q / (want * want) - 1.0).abs() < 2e-3);
}

#[test]
fn a_gain_of_the_light_is_the_change_of_the_encoded_value() {
    for stops in [-1.5_f32, -0.2, 0.0, 0.4, 2.0] {
        let gain = LightGain::of_stops(stops);
        for encoded in [0.0_f32, 2.0, 9.0, 10.5, 12.0, 40.0, 128.0, 255.0, 300.0] {
            let want = scale_light(encoded, stops.exp2());
            let got = gain.apply(encoded);
            assert!(
                (got - want).abs() < 2e-3,
                "{encoded} by {stops}: {got}, {want}"
            );
        }
    }
}

/// The figures [`with_terms`] stores: a leftover of a third of the one with
/// no term, and a term at the five views the demo scene's points have.
pub(crate) const FIGURES: ViewDirectionTermFigures = ViewDirectionTermFigures {
    leftover_stops: 0.05,
    leftover_without_term_stops: 0.15,
    coefficient_spread_stops: 0.4,
    gain_noise_factor: 1.5,
    min_views: 5,
    point_count: 79,
};

/// `recon` storing `figures` and, for each point but those of `without`, a
/// view-direction term of the coefficients `b`.
pub(crate) fn with_terms(
    recon: &SfmrReconstruction,
    figures: ViewDirectionTermFigures,
    b: [f32; 3],
    without: &[usize],
) -> SfmrReconstruction {
    let model = (recon.colour_model())
        .with_view_direction_figures(Some(figures))
        .unwrap();
    let mut out = recon.with_colour_model(model).unwrap();
    let mut columns = ViewDirectionTermColumns::not_fitted(recon.point_count());
    for p in (0..recon.point_count()).filter(|p| !without.contains(p)) {
        columns.status[p] = ViewDirectionStatus::Fitted.code();
        for (axis, &b) in b.iter().enumerate() {
            columns.coefficients[[p, axis]] = b;
        }
    }
    out.set_view_direction_terms(&columns).unwrap();
    out
}

/// The step's defaults with the view-direction term off and on.
fn term_off_and_on() -> [ClearInconsistentColourOptions; 2] {
    [false, true].map(|view_direction_term| ClearInconsistentColourOptions {
        view_direction_term,
        ..Default::default()
    })
}

/// `recon` with the test of `pixels` stored at `options`.
pub(crate) fn with_test_at(
    recon: &SfmrReconstruction,
    pixels: &[Pixels],
    options: &ClearInconsistentColourOptions,
) -> SfmrReconstruction {
    let photographs = Photographs::new(recon, pixels);
    let views = photographs.views();
    let progress = Progress::none();
    let test = ColourTest::of_reconstruction(recon, &views, None, test_pool(), options, &progress)
        .unwrap();
    with_model_test(recon, test.to_stored(options))
}

/// `recon` with `test` in its colour model.
pub(crate) fn with_model_test(
    recon: &SfmrReconstruction,
    test: StoredColourTest,
) -> SfmrReconstruction {
    let model = (recon.colour_model().with_colour_test(Some(test))).unwrap();
    recon.with_colour_model(model).unwrap()
}

#[test]
fn the_step_compares_the_points_that_store_a_term_under_the_stored_figures() {
    let [off, on] = term_off_and_on();
    let pixels = with_block(OTHER_ROW, 12, 235);
    // One test, stored as read with the terms and as read without them, so
    // that the runs differ in what a view is compared through alone.
    let plain = with_test_at(few(), &pixels, &off);
    let test = *plain.colour_model().colour_test().unwrap();
    assert!(!test.options.view_direction_term);
    let mut with_term = test;
    with_term.options.view_direction_term = true;
    let stored = |figures, b, without: &[usize]| {
        with_model_test(&with_terms(few(), figures, b, without), with_term)
    };
    let (_, by_level) = run(&plain, &pixels, &off);
    let flagged = |report: &ClearInconsistentColourReport, p: usize| {
        (report.observations.iter())
            .filter(|o| o.point as usize == p)
            .map(|o| o.flagged_texels)
            .collect::<Vec<_>>()
    };
    assert!(flagged(&by_level, POINT)[OTHER_ROW] > 0);

    let every = stored(FIGURES, [0.0; 3], &[]);
    let (_, report) = run(&every, &pixels, &on);
    assert_eq!(report.bar, by_level.bar);
    let term = report.view_direction_term.unwrap();
    assert_eq!(term.point_count, few().point_count());
    assert_eq!(term.coefficient_spread_stops, 0.4);
    // The common leftover is the calibration's view spread without the
    // errors of its half fits' records, times the stored `η / η₀`.
    let record = few().colour_model().calibration().unwrap();
    let ratio = record.held_out_record_variance_ratio_common.unwrap();
    let whole = record.held_out_view_spread_common_stops.unwrap() / (1.0 + ratio).sqrt();
    assert!((term.leftover_common_stops / whole * 3.0 - 1.0).abs() < 1e-5);
    assert_ne!(flagged(&report, POINT), flagged(&by_level, POINT));

    // The coefficients are fitted again to each view's others: what the file
    // holds of them changes nothing.
    let (_, others) = run(&stored(FIGURES, [3.0, -2.0, 1.0], &[]), &pixels, &on);
    assert_eq!(others, report);

    // A point that stores no term is compared with none, and the others as
    // before.
    let (_, but_one) = run(&stored(FIGURES, [0.0; 3], &[POINT]), &pixels, &on);
    let count = but_one.view_direction_term.unwrap().point_count;
    assert_eq!(count, few().point_count() - 1);
    for p in 0..few().point_count() {
        let want = if p == POINT { &by_level } else { &report };
        assert_eq!(flagged(&but_one, p), flagged(want, p), "point {p}");
    }

    // Under figures whose terms need six views, as those of a calibration
    // that gave a term from six are, no point of five has one: the stored
    // count is asked for, not that of a calibration made now.
    let six = ViewDirectionTermFigures {
        min_views: 6,
        ..FIGURES
    };
    let (_, none) = run(&stored(six, [0.0; 3], &[]), &pixels, &on);
    assert_eq!(none.view_direction_term.unwrap().point_count, 0);
    assert_eq!(none.observations, by_level.observations);
}

#[test]
fn a_test_is_stored_and_taken_back_with_whether_it_was_read_through_terms() {
    let [off, on] = term_off_and_on();
    let recon = with_terms(few(), FIGURES, [0.0; 3], &[]);
    let stored = with_test_at(&recon, &demo_pixels(), &on);
    let test = *stored.colour_model().colour_test().unwrap();
    assert!(test.options.view_direction_term);
    // The bar is that of views compared through their terms.
    let (_, read) = run(&recon, &demo_pixels(), &on);
    assert_eq!(test.bar, Some(read.bar));
    let (_, read_off) = run(&recon, &demo_pixels(), &off);
    assert_ne!(read_off.bar, read.bar);

    // With photographs the test was not read from, a run with the term on
    // judges by the stored one and a run with it off reads its own.
    let pixels = with_cover(OTHER_ROW, 235);
    let (_, judged) = run(&stored, &pixels, &on);
    assert_eq!(judged.bar, read.bar);
    let (_, own) = run(&recon, &pixels, &on);
    assert_ne!(own.bar, read.bar);
    let (_, off_by_stored) = run(&stored, &pixels, &off);
    let (_, off_read) = run(&recon, &pixels, &off);
    assert_eq!(off_by_stored, off_read);
    assert!(ColourTest::of_stored(&stored, &on).is_some());
    assert_eq!(ColourTest::of_stored(&stored, &off), None);

    // Where an edit left no point a term, the views are compared with none,
    // and the test read through terms does not serve.
    let mut dropped = stored.clone();
    let none = ViewDirectionTermColumns::not_fitted(dropped.point_count());
    dropped.set_view_direction_terms(&none).unwrap();
    assert_eq!(ColourTest::of_stored(&dropped, &on), None);
}

#[test]
fn in_a_reconstruction_that_stores_no_term_the_option_changes_nothing() {
    let [off, on] = term_off_and_on();
    assert_eq!(demo().view_direction_figures(), None);
    // The test stored was asked for at the defaults, which have the option on.
    assert_eq!(on, ClearInconsistentColourOptions::default());
    let stored = demo_with_test();
    // The test records that no view was compared through a term.
    let test = stored.colour_model().colour_test().unwrap();
    assert!(!test.options.view_direction_term);
    // Photographs that differ from those the stored test was read from, so
    // that judging by it differs from reading the test again.
    let pixels = with_cover(OTHER_ROW, 235);
    let (_, by_stored) = run(stored, &pixels, &off);
    assert_ne!(by_stored.bar, covered_report().bar);
    assert_eq!(by_stored.view_direction_term, None);
    let (_, mut with_term) = run(stored, &pixels, &on);
    let term = with_term.view_direction_term.take().unwrap();
    assert_eq!((term.point_count, term.coefficient_spread_stops), (0, 0.0));
    let record = demo().colour_model().calibration().unwrap();
    let ratio = record.held_out_record_variance_ratio_common.unwrap();
    assert!(ratio > 0.0);
    assert_eq!(
        term.leftover_common_stops,
        record.held_out_view_spread_common_stops.unwrap() / (1.0 + ratio).sqrt()
    );
    assert_eq!(with_term, by_stored);
}

#[test]
fn stored_figures_at_the_ends_of_their_ranges_give_a_report() {
    let [_, on] = term_off_and_on();
    let photographs = Photographs::new(few(), &demo_pixels());
    let views = photographs.views();
    let largest = ViewDirectionTermFigures {
        leftover_stops: f32::MAX,
        leftover_without_term_stops: f32::MAX,
        coefficient_spread_stops: f32::MAX,
        gain_noise_factor: f32::MAX,
        min_views: 1,
        point_count: 1,
    };
    let least = ViewDirectionTermFigures {
        leftover_stops: 0.0,
        leftover_without_term_stops: f32::MIN_POSITIVE,
        coefficient_spread_stops: 0.0,
        gain_noise_factor: 0.0,
        min_views: 1,
        point_count: 1,
    };
    let free = ViewDirectionTermFigures {
        coefficient_spread_stops: f32::MAX,
        ..least
    };
    for figures in [largest, least, free] {
        let recon = with_terms(few(), figures, [0.0; 3], &[]);
        let (_, report) = clear_inconsistent_colour_at_views(
            &recon,
            &views,
            None,
            test_pool(),
            &on,
            &Progress::none(),
        )
        .unwrap();
        assert!(report.noise_floors_fitted, "{figures:?}");
        assert!(!report.bar.is_nan(), "{figures:?}");
        let term = report.view_direction_term.unwrap();
        assert_eq!(term.point_count, few().point_count(), "{figures:?}");
    }
    // A point with one view, the fewest the figures allow, has no other to
    // fit a term to.
    let mut one = views_from(&spread_directions(8)[..1], |_, _| 0.0);
    let model = DirectionTermModel::of_figures(&largest);
    model.take_terms(&mut one, R);
    assert_eq!(one[0].direction_term, None);
}

#[test]
fn the_masked_plane_normal_s_flags_are_the_step_s_with_and_without_a_term() {
    let [_, on] = term_off_and_on();
    let pixels = with_block(OTHER_ROW, 12, 235);
    let photographs = Photographs::new(demo(), &pixels);
    let views = photographs.views();
    let flat = measured();
    let heights = BitmapSurface::of_observation(&flat.point_set, POINT, OTHER_ROW)
        .unwrap()
        .heights;
    let cloud = PatchCloud::from_stored_patch_frames(&flat)
        .unwrap()
        .unwrap();
    let i = cloud
        .point_indexes
        .iter()
        .position(|&p| p as usize == POINT);
    let patch = &cloud.patches[i.unwrap()];
    let keypoints = flat.keypoints_xy().unwrap();
    let surface_views: Vec<SurfaceView<'_>> = (0..5)
        .map(|row| {
            let view = views[row].unwrap();
            SurfaceView {
                image: row as u32,
                view,
                keypoint: Some([0, 1].map(|a| f64::from(keypoints[[row, a]]))),
                seen: stored_surface_seen_texels(patch, &heights, view.camera, view.cam_from_world),
            }
        })
        .collect();
    let mut counts = Vec::new();
    for without in [&[][..], &[POINT]] {
        let recon = with_test_at(&with_terms(&flat, FIGURES, [0.0; 3], without), &pixels, &on);
        let (_, report) = run(&recon, &pixels, &on);
        let test = ColourTest::of_stored(&recon, &on).unwrap();
        let has_term = recon.point_set.view_direction_term(POINT).is_some();
        let flags = test
            .flag_surface_views(
                patch,
                &heights,
                &surface_views,
                has_term,
                Some(REFERENCE_ROW),
                test_pool(),
                &Progress::none(),
            )
            .unwrap();
        let flagged: Vec<u32> = (flags.iter().flatten())
            .map(|view| view.flag.iter().filter(|&&f| f).count() as u32)
            .collect();
        let by_the_step: Vec<u32> = (report.observations[..5].iter())
            .map(|o| o.flagged_texels)
            .collect();
        assert_eq!(flagged, by_the_step);
        assert!(flagged[OTHER_ROW] > 0);
        counts.push(flagged);
    }
    assert_ne!(counts[0], counts[1]);
}

// ---- The step on the demo scene ----

/// A photograph's width, height and interleaved RGB bytes.
pub(crate) type Pixels = (u32, u32, Vec<u8>);

/// The demo scene's five photographs.
pub(crate) fn demo_pixels() -> Vec<Pixels> {
    default_demo_scene()
        .photographs()
        .iter()
        .map(|p| (p.width(), p.height(), p.data().to_vec()))
        .collect()
}

/// `pixels` with a square of side `size` at `(x0, y0)` of photograph `image`
/// set to the grey `value`.
pub(crate) fn painted(
    pixels: &[Pixels],
    image: usize,
    x0: i64,
    y0: i64,
    size: i64,
    value: u8,
) -> Vec<Pixels> {
    let mut pixels = pixels.to_vec();
    let (w, h, data) = &mut pixels[image];
    for y in y0.max(0)..(y0 + size).min(i64::from(*h)) {
        for x in x0.max(0)..(x0 + size).min(i64::from(*w)) {
            let k = (y * i64::from(*w) + x) as usize * 3;
            data[k..k + 3].fill(value);
        }
    }
    pixels
}

/// The photograph of image `image` made of `pixels`. The demo scene's own are
/// tiled once, and a test that paints in one photograph tiles that one.
fn tiled(image: usize, (w, h, data): &Pixels) -> TiledPhotograph {
    static UNPAINTED: OnceLock<Vec<TiledPhotograph>> = OnceLock::new();
    let scene = default_demo_scene();
    match scene.photographs().get(image) {
        Some(own) if (own.width(), own.height(), own.data()) == (*w, *h, data.as_slice()) => {
            UNPAINTED.get_or_init(|| scene.tiled_photographs())[image].clone()
        }
        _ => {
            let pixels = ImageU8::new(*w, *h, 3, data.clone()).unwrap();
            TiledPhotograph::from_image(pixels, Gamma::SRGB)
        }
    }
}

/// A reconstruction's cameras and poses with photographs for them.
pub(crate) struct Photographs {
    cameras: Vec<crate::camera::CameraIntrinsics>,
    poses: Vec<RigidTransform>,
    sources: Vec<TiledPhotograph>,
}

impl Photographs {
    pub(crate) fn new(recon: &SfmrReconstruction, pixels: &[Pixels]) -> Self {
        Self {
            cameras: (recon.image_set.all_image_intrinsics().into_iter())
                .map(std::borrow::Cow::into_owned)
                .collect(),
            poses: (recon.image_set.images.iter())
                .map(|image| {
                    let (q, t) = (image.quaternion_wxyz, image.translation_xyz);
                    RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
                })
                .collect(),
            sources: (pixels.iter().enumerate())
                .map(|(image, pixels)| tiled(image, pixels))
                .collect(),
        }
    }

    pub(crate) fn views(&self) -> Vec<Option<ProjectedImage<'_>>> {
        (0..self.cameras.len())
            .map(|i| {
                Some(ProjectedImage {
                    camera: &self.cameras[i],
                    cam_from_world: &self.poses[i],
                    source: &self.sources[i],
                })
            })
            .collect()
    }
}

/// The demo scene's points that all five cameras see, 79 points and 395
/// observations on flat patches, with the colour model calibrated on the
/// scene's photographs and no colour test stored in it, as a file older than
/// version 21 holds it: the step and the masked-plane normal read the test
/// from the value. Built once.
pub(crate) fn demo() -> &'static SfmrReconstruction {
    static RECON: OnceLock<SfmrReconstruction> = OnceLock::new();
    RECON.get_or_init(|| {
        let (recon, _) = demo_calibration();
        let five: Vec<bool> = (recon.point_set.observation_offsets.windows(2))
            .map(|of_point| of_point[1] - of_point[0] == 5)
            .collect();
        let recon = recon.filter_points_by_mask(&five);
        assert_eq!(
            (recon.point_count(), recon.point_set.tracks.len()),
            (79, 395)
        );
        // The test of the calibration was read over every point of the scene.
        assert!(recon.colour_model().colour_test().is_some());
        let model = recon.colour_model().with_colour_test(None).unwrap();
        assert!(model.colour_test().is_none());
        recon.with_colour_model(model).unwrap()
    })
}

/// `recon` with the colour test read from the photographs `pixels` stored in
/// its colour model: what a calibration of `recon`'s colour model stores,
/// without fitting the model again.
pub(crate) fn with_stored_test(
    recon: &SfmrReconstruction,
    pixels: &[Pixels],
) -> SfmrReconstruction {
    let photographs = Photographs::new(recon, pixels);
    let test = read_colour_test_to_store(
        recon,
        &photographs.views(),
        None,
        test_pool(),
        &Progress::none(),
    )
    .unwrap();
    assert!(test.is_some());
    let model = recon.colour_model().with_colour_test(test).unwrap();
    recon.with_colour_model(model).unwrap()
}

/// The whole demo scene calibrated on its photographs at the default options,
/// and the calibration's report, run once.
pub(crate) fn demo_calibration() -> &'static (SfmrReconstruction, ColourCalibration) {
    static CALIBRATED: OnceLock<(SfmrReconstruction, ColourCalibration)> = OnceLock::new();
    CALIBRATED.get_or_init(|| {
        let recon = default_demo_scene()
            .reconstruction(&Progress::none())
            .unwrap();
        let photographs = Photographs::new(&recon, &demo_pixels());
        let (recon, calibration) = recon
            .calibrate_colour_model(
                &photographs.views(),
                None,
                test_pool(),
                &ColourCalibrationOptions::default(),
                &Progress::none(),
            )
            .unwrap();
        assert!(calibration.model.images().iter().all(|r| r.calibrated));
        (recon, calibration)
    })
}

/// [`demo`] with one in three of its points, [`POINT`] among them, 27 points
/// and 135 observations: for the tests of what is decided for the views of
/// one or a few points, where the others only have to be enough for the noise
/// floors and the bars to be read from them.
fn few() -> &'static SfmrReconstruction {
    static RECON: OnceLock<SfmrReconstruction> = OnceLock::new();
    RECON.get_or_init(|| {
        let demo = demo();
        let third: Vec<bool> = (0..demo.point_count()).map(|p| p % 3 == POINT).collect();
        let recon = demo.filter_points_by_mask(&third);
        assert_eq!(
            (recon.point_count(), recon.point_set.tracks.len()),
            (27, 135)
        );
        recon
    })
}

/// [`few`] holding patch surfaces, every point measured with a flat surface
/// that every observation sees all of.
fn measured() -> SfmrReconstruction {
    let mut recon = few().to_patch_surfaces(&Progress::none()).unwrap();
    let mut surface = (**recon.point_set.patch_surface.as_ref().unwrap()).clone();
    surface
        .status
        .fill(sfmtool_sfmr_format::PatchSurfaceStatus::Measured.code());
    recon.point_set.patch_surface = Some(Arc::new(surface));
    recon.point_set.validate_patch_surface().unwrap();
    recon
}

/// Options under which the demo scene's five cameras give near-identical
/// pairs: each view pairs with the view nearest it, whatever the angle.
fn wide() -> ClearInconsistentColourOptions {
    ClearInconsistentColourOptions {
        pair_max_angle_deg: 180.0,
        pair_max_scale_ratio: 1e6,
        min_null_pairs: 1,
        ..Default::default()
    }
}

/// [`wide`] with no view of a measured point retired, so every run judges
/// the same views.
fn wide_keeping() -> ClearInconsistentColourOptions {
    ClearInconsistentColourOptions {
        max_flagged_share_surface: 1.0,
        ..wide()
    }
}

fn run(
    recon: &SfmrReconstruction,
    pixels: &[Pixels],
    options: &ClearInconsistentColourOptions,
) -> (SfmrReconstruction, ClearInconsistentColourReport) {
    let photographs = Photographs::new(recon, pixels);
    clear_inconsistent_colour_at_views(
        recon,
        &photographs.views(),
        None,
        test_pool(),
        options,
        &Progress::none(),
    )
    .unwrap()
}

/// The report of a run of the step on [`demo`], which stores no colour test,
/// run once.
type SharedReport = OnceLock<ClearInconsistentColourReport>;

/// The report on the scene's own photographs at the default options.
fn default_report() -> &'static ClearInconsistentColourReport {
    static REPORT: SharedReport = OnceLock::new();
    REPORT.get_or_init(|| run(demo(), &demo_pixels(), &Default::default()).1)
}

/// The report on the scene's own photographs under [`wide`].
fn wide_report() -> &'static ClearInconsistentColourReport {
    static REPORT: SharedReport = OnceLock::new();
    REPORT.get_or_init(|| run(demo(), &demo_pixels(), &wide()).1)
}

/// The report at the default options on the photographs with
/// `with_cover(OTHER_ROW, 235)`.
fn covered_report() -> &'static ClearInconsistentColourReport {
    static REPORT: SharedReport = OnceLock::new();
    REPORT.get_or_init(|| run(demo(), &with_cover(OTHER_ROW, 235), &Default::default()).1)
}

/// [`demo`] with the test of the scene's own photographs at the default
/// options stored, as [`with_stored_test`] stores it, made once.
fn demo_with_test() -> &'static SfmrReconstruction {
    static RECON: OnceLock<SfmrReconstruction> = OnceLock::new();
    RECON.get_or_init(|| with_stored_test(demo(), &demo_pixels()))
}

/// The point the tests paint over: the first, whose views are its rows 0 to
/// 4 in images 0 to 4, with the view in image 1 its reference.
const POINT: usize = 0;
/// The row of [`POINT`]'s view that is not its reference, in image 0.
const OTHER_ROW: usize = 0;
/// The row of [`POINT`]'s reference view, in image 1.
const REFERENCE_ROW: usize = 1;

/// The whole pixel under the keypoint of observation `row`.
pub(crate) fn keypoint_pixel(recon: &SfmrReconstruction, row: usize) -> (i64, i64) {
    let keypoints = recon.keypoints_xy().unwrap();
    (keypoints[[row, 0]] as i64, keypoints[[row, 1]] as i64)
}

/// The scene's photographs with a square of `size` pixels of the grey
/// `value` over the lower right of the tile of observation `row`, starting a
/// pixel up and left of its keypoint. A side of 12 covers about a fifth of
/// the tile.
fn with_block(row: usize, size: i64, value: u8) -> Vec<Pixels> {
    let recon = demo();
    let image = recon.point_set.tracks[row].image_index as usize;
    let (x, y) = keypoint_pixel(recon, row);
    painted(&demo_pixels(), image, x - 1, y - 1, size, value)
}

/// The scene's photographs with a square of 40 pixels of the grey `value`
/// centred on the keypoint of observation `row`, which covers its tile.
fn with_cover(row: usize, value: u8) -> Vec<Pixels> {
    let recon = demo();
    let image = recon.point_set.tracks[row].image_index as usize;
    let (x, y) = keypoint_pixel(recon, row);
    painted(&demo_pixels(), image, x - 20, y - 20, 40, value)
}

fn all_set(recon: &SfmrReconstruction, row: usize) -> bool {
    stored_bits(recon, row).unwrap().iter().all(|&bit| bit)
}

#[test]
fn the_test_point_is_the_one_the_tests_assume() {
    let set = &demo().point_set;
    assert_eq!(set.observation_offsets[POINT..POINT + 2], [0, 5]);
    let images: Vec<u32> = set.tracks[0..5].iter().map(|t| t.image_index).collect();
    assert_eq!(images, [0, 1, 2, 3, 4]);
    assert_eq!(set.reference_observation_row(POINT), Some(REFERENCE_ROW));
    assert_ne!(OTHER_ROW, REFERENCE_ROW);
}

#[test]
fn a_block_in_one_photograph_is_flagged_in_that_view_only_brighter_or_darker() {
    let recon = measured();
    // Without a block every view of the point is clean.
    let (_, clean) = run(&recon, &demo_pixels(), &wide());
    for row in 0..5 {
        assert_eq!(clean.observations[row].decision, ColourDecision::Clean);
    }
    for (value, direction) in [
        (235, ColourDirection::Brighter),
        (20, ColourDirection::Darker),
    ] {
        let (out, report) = run(&recon, &with_block(OTHER_ROW, 12, value), &wide());
        let view = report.observations[OTHER_ROW];
        assert_eq!(view.decision, ColourDecision::KeptWhole, "{value}");
        assert_eq!(view.direction, Some(direction));
        assert_eq!(view.read_texels, 576);
        assert!((50..=180).contains(&view.flagged_texels), "{view:?}");
        // The point's other views are clean and read every texel.
        for row in (0..5).filter(|&row| row != OTHER_ROW) {
            let other = report.observations[row];
            assert_eq!(other.decision, ColourDecision::Clean, "row {row}");
            assert_eq!((other.read_texels, other.flagged_texels), (576, 0));
        }
        assert_eq!(out.point_set.observation_offsets[POINT + 1], 5);
        assert!(report.reference_changes.iter().all(|c| c.point != 0));
        assert_eq!(
            out.point_set.reference_observation_row(POINT),
            Some(REFERENCE_ROW)
        );
        assert_eq!(report.surface.judged, 135);
        assert_eq!(report.flat.judged, 0);
        assert_eq!(
            (0..5).map(|i| report.images[i].flagged()).sum::<usize>(),
            report.counts.flagged()
        );
        assert!(report.images[0].flagged() >= 1);
    }
}

#[test]
fn a_texel_over_a_channel_at_0_is_read_and_one_over_a_channel_at_255_is_not() {
    let recon = few();
    let image = recon.point_set.tracks[OTHER_ROW].image_index as usize;
    let (x, y) = keypoint_pixel(recon, OTHER_ROW);
    // The view's photograph with blue at `value` in a square of 12 pixels
    // over the lower right of its tile, red and green as they are.
    let with_blue = |value: u8| {
        let mut pixels = demo_pixels();
        let (w, _, data) = &mut pixels[image];
        for (px, py) in (y - 1..y + 11).flat_map(|py| (x - 1..x + 11).map(move |px| (px, py))) {
            data[(py as usize * *w as usize + px as usize) * 3 + 2] = value;
        }
        let (_, report) = run(recon, &pixels, &wide());
        report.observations[OTHER_ROW]
    };
    let view = with_blue(0);
    assert_eq!(view.read_texels, 576);
    assert!((50..=180).contains(&view.flagged_texels), "{view:?}");
    let view = with_blue(255);
    assert!((396..=526).contains(&view.read_texels), "{view:?}");
    assert_eq!(view.flagged_texels, 0);
}

#[test]
fn a_view_covered_by_a_block_is_retired_on_a_flat_and_on_a_measured_point() {
    for recon in [few().clone(), measured()] {
        let (out, report) = run(&recon, &with_cover(OTHER_ROW, 235), &wide());
        let view = report.observations[OTHER_ROW];
        assert_eq!(view.decision, ColourDecision::Retired);
        assert!(view.flagged_share() > 0.9, "{view:?}");
        // Its observation is gone and the point's four others stay.
        let set = &out.point_set;
        assert_eq!(set.observation_offsets[POINT + 1], 4);
        let images: Vec<u32> = set.tracks[0..4].iter().map(|t| t.image_index).collect();
        assert_eq!(images, [1, 2, 3, 4]);
        assert_eq!(set.tracks.len(), 135 - report.counts.retired);
        assert!(report.counts.retired >= 1);
        let point = report.points[POINT];
        assert_eq!(
            (
                point.observations_before,
                point.observations_after,
                point.retired
            ),
            (5, 4, 1)
        );
        assert!(!point.dropped && report.dropped_points.is_empty());
        set.validate_patch_surface().unwrap();
        assert_eq!(set.reference_observation_row(POINT), Some(0));
    }
}

#[test]
fn a_flat_point_is_judged_at_the_flat_limit_with_or_without_patch_surfaces() {
    // A block flags the test point's view in image 0 under both limits, and
    // a limit of 0 for a measured point would retire it there. On a point
    // with no patch surface, and on an unmeasured point of a reconstruction
    // that holds patch surfaces, the flat limit holds and the view is kept
    // whole; on a measured point it is retired.
    let pixels = with_block(OTHER_ROW, 12, 235);
    let options = ClearInconsistentColourOptions {
        max_flagged_share_surface: 0.0,
        ..wide()
    };
    let (out, report) = run(few(), &pixels, &options);
    let view = report.observations[OTHER_ROW];
    assert_eq!(view.decision, ColourDecision::KeptWhole);
    assert!((50..=180).contains(&view.flagged_texels), "{view:?}");
    assert_eq!(view.direction, Some(ColourDirection::Brighter));
    assert!(out.point_set.patch_surface().is_none());
    assert_eq!(out.point_set.tracks.len(), 135 - report.counts.retired);
    assert_eq!((report.flat.judged, report.surface.judged), (135, 0));

    let unmeasured = few().to_patch_surfaces(&Progress::none()).unwrap();
    let (out, held) = run(&unmeasured, &pixels, &options);
    assert_eq!(held.observations, report.observations);
    out.point_set.validate_patch_surface().unwrap();

    let (_, surfaced) = run(&measured(), &pixels, &options);
    assert_eq!(
        surfaced.observations[OTHER_ROW].decision,
        ColourDecision::Retired
    );
}

/// The input row of each row of the step's result: the rows whose view was
/// not retired, of the points that were not dropped.
fn kept_rows(recon: &SfmrReconstruction, report: &ClearInconsistentColourReport) -> Vec<usize> {
    (0..recon.point_set.tracks.len())
        .filter(|&row| {
            report.observations[row].decision != ColourDecision::Retired
                && !(report.dropped_points).contains(&recon.point_set.tracks[row].point_index)
        })
        .collect()
}

#[test]
fn the_step_leaves_every_visibility_bit_as_stored() {
    // A measured reconstruction whose test point's views in images 2 and 3
    // hold a cleared block, as the masked-plane normal's cell-shift test
    // leaves one, though the surface's geometry sees every texel. A block in
    // image 1 flags the test point's reference view there under the limit,
    // so its reference is chosen again and its bitmap rendered again; a
    // cover in image 4 retires the views under it.
    let recon = with_cleared_block(&with_cleared_block(&measured(), 2), 3);
    let (x, y) = keypoint_pixel(demo(), 4);
    let pixels = painted(
        &with_block(REFERENCE_ROW, 12, 235),
        4,
        x - 20,
        y - 20,
        40,
        235,
    );
    let (out, report) = run(&recon, &pixels, &wide());
    let decision = |row: usize| report.observations[row].decision;
    assert_eq!(decision(REFERENCE_ROW), ColourDecision::KeptWhole);
    assert_eq!(decision(4), ColourDecision::Retired);
    for row in [OTHER_ROW, 2, 3] {
        assert_eq!(decision(row), ColourDecision::Clean, "row {row}");
    }
    let change = (report.reference_changes.iter())
        .find(|c| c.point == POINT as u32)
        .unwrap();
    assert_eq!(change.outcome, ReferenceOutcome::ReplacedByUnflagged);
    assert_eq!(report.remade, RemadeBitmaps::RenderedAgain);
    assert!(report.changed);
    // Every view kept holds exactly the bits it held, the cleared blocks of
    // the clean views and the full row of the flagged one included.
    let kept = kept_rows(&recon, &report);
    assert_eq!(kept.len(), out.point_set.tracks.len());
    assert!(kept.len() < recon.point_set.tracks.len());
    for (out_row, &row) in kept.iter().enumerate() {
        assert_eq!(
            stored_bits(&out, out_row),
            stored_bits(&recon, row),
            "row {row}"
        );
    }
    assert!(!all_set(&out, 2) && all_set(&out, REFERENCE_ROW));
    out.point_set.validate_patch_surface().unwrap();
}

/// `recon` with the 8 × 8 block of texels at the top left cleared in the
/// visibility bits of observation `row`.
fn with_cleared_block(recon: &SfmrReconstruction, row: usize) -> SfmrReconstruction {
    let mut recon = recon.clone();
    let mut surface = (**recon.point_set.patch_surface.as_ref().unwrap()).clone();
    for k in (0..R * R).filter(|k| k / R < 8 && k % R < 8) {
        surface.visibility_y_x_bits[[row, k / 8]] &= !(1 << (k % 8));
    }
    recon.point_set.patch_surface = Some(Arc::new(surface));
    recon.point_set.validate_patch_surface().unwrap();
    recon
}

/// `recon` with only the images `calibrated` marks calibrated.
pub(crate) fn calibrated_only(
    recon: &SfmrReconstruction,
    calibrated: [bool; 5],
) -> SfmrReconstruction {
    let images: Vec<Option<usize>> = (0..5).map(|i| calibrated[i].then_some(i)).collect();
    let stored = recon
        .colour_model()
        .rearranged(&images, &[Some(0)])
        .unwrap();
    recon.with_colour_model(stored).unwrap()
}

#[test]
fn a_view_that_is_not_judged_keeps_its_observation_and_bits_and_is_reported_as_not_judged() {
    // The view of the point in image 2 holds cleared bits, and its
    // photograph has a block over all of its tile. Image 2 is not
    // calibrated.
    const ROW: usize = 2;
    let recon = calibrated_only(
        &with_cleared_block(&measured(), ROW),
        [true, true, false, true, true],
    );
    let before = stored_bits(&recon, ROW).unwrap();
    assert_eq!(before.iter().filter(|&&bit| !bit).count(), 64);
    let pixels = with_cover(ROW, 235);
    let (out, report) = run(&recon, &pixels, &wide());
    let reason = NotJudgedReason::ImageNotCalibrated;
    for o in report.observations.iter().filter(|o| o.image == 2) {
        assert_eq!(o.decision, ColourDecision::NotJudged(reason));
        assert_eq!((o.read_texels, o.flagged_texels, o.direction), (0, 0, None));
    }
    assert_eq!(report.counts.not_judged, [27, 0, 0, 0, 0, 0]);
    assert_eq!(report.counts.judged, 108);
    assert_eq!(
        report.counts.clean + report.counts.flagged() + report.counts.not_judged_total(),
        135
    );
    assert_eq!(
        (report.images[2].judged, report.images[2].clean),
        (0, 0),
        "a view not judged is not counted as clean"
    );
    assert_eq!(report.images[2].not_judged_total(), 27);
    assert_eq!(report.points[POINT].judged, 4);
    // The observation and its bits are as they were.
    assert_eq!(out.point_set.observation_offsets[POINT + 1], 5);
    assert_eq!(stored_bits(&out, ROW).unwrap(), before);
    // The same view, calibrated, is retired for the block.
    let (_, judged) = run(&with_cleared_block(&measured(), ROW), &pixels, &wide());
    assert_eq!(judged.observations[ROW].decision, ColourDecision::Retired);

    // An image with no photograph is not judged either, and says so.
    let photographs = Photographs::new(&recon, &demo_pixels());
    let mut views = photographs.views();
    views[3] = None;
    let (_, report) = clear_inconsistent_colour_at_views(
        &recon,
        &views,
        None,
        test_pool(),
        &wide(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(report.counts.not_judged, [27, 27, 0, 0, 0, 0]);
    assert_eq!(report.counts.judged, 81);
    for o in report.observations.iter().filter(|o| o.image == 3) {
        let reason = NotJudgedReason::NoPhotograph;
        assert_eq!(o.decision, ColourDecision::NotJudged(reason));
    }

    // With one calibrated image no point has two views to compare: nothing
    // is judged, nothing is flagged and nothing changes.
    let one = calibrated_only(&recon, [true, false, false, false, false]);
    let (out, report) = run(&one, &pixels, &wide());
    assert_eq!(report.counts.not_judged, [108, 0, 0, 0, 27, 0]);
    assert_eq!((report.counts.judged, report.null_view_count), (0, 0));
    assert!(report.bar.is_infinite() && !report.noise_floors_fitted);
    assert!(!report.changed);
    assert_eq!(stored_bits(&out, ROW).unwrap(), before);
    assert_eq!(out.point_set.tracks.len(), 135);
    // With none, there is no colour to judge by.
    let none = recon
        .with_colour_model(crate::reconstruction::colour_model::StoredColourModel::identity(5, 1))
        .unwrap();
    let photographs = Photographs::new(&none, &pixels);
    assert!(matches!(
        clear_inconsistent_colour_at_views(
            &none,
            &photographs.views(),
            None,
            test_pool(),
            &wide(),
            &Progress::none()
        ),
        Err(ClearInconsistentColourError::NotCalibrated)
    ));
}

#[test]
fn a_flagged_reference_view_is_replaced_by_the_rule_s_choice_among_the_unflagged_views() {
    let recon = few();
    let pixels = with_block(REFERENCE_ROW, 12, 235);
    let (out, report) = run(recon, &pixels, &wide());
    let view = report.observations[REFERENCE_ROW];
    assert_eq!(view.decision, ColourDecision::KeptWhole);
    for row in (0..5).filter(|&row| row != REFERENCE_ROW) {
        assert_eq!(report.observations[row].decision, ColourDecision::Clean);
    }
    // What the reference-view rule picks among the four views with no flag.
    let photographs = Photographs::new(recon, &pixels);
    let views: Vec<ProjectedImage<'_>> = photographs.views().into_iter().flatten().collect();
    let cloud = PatchCloud::from_stored_patch_frames(recon)
        .unwrap()
        .unwrap();
    let keypoints = recon.keypoints_xy().unwrap();
    let rows = [0, 2, 3, 4];
    let expected = render_patch_bitmap(
        cloud.patch(POINT),
        &views,
        test_pool(),
        &rows.map(|row| row as u32),
        &rows.map(|row| {
            [
                f64::from(keypoints[[row, 0]]),
                f64::from(keypoints[[row, 1]]),
            ]
        }),
        |_| None,
        &KeypointSubpixelParams::default(),
        &Progress::none(),
    )
    .unwrap()
    .unwrap();
    let chosen = rows[expected.reference];
    let change = *(report.reference_changes.iter())
        .find(|c| c.point == POINT as u32)
        .unwrap();
    assert_eq!(
        change,
        ReferenceChange {
            point: POINT as u32,
            from_image: 1,
            from_flagged_share: view.flagged_share(),
            to_image: Some(chosen as u32),
            outcome: ReferenceOutcome::ReplacedByUnflagged,
        }
    );
    assert!(report.points[POINT].reference_flagged);
    assert_eq!(out.point_set.reference_observation_row(POINT), Some(chosen));
    // The stored bitmap is made again: it is the new reference's render.
    assert_eq!(report.remade, RemadeBitmaps::RenderedAgain);
    let bitmaps = out.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap();
    let stored: Vec<u8> = (bitmaps.index_axis(ndarray::Axis(0), POINT).iter())
        .copied()
        .collect();
    assert_eq!(stored, expected.rgba);
    let was = recon.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap();
    assert_ne!(
        stored,
        (was.index_axis(ndarray::Axis(0), POINT).iter())
            .copied()
            .collect::<Vec<u8>>()
    );
    // A point whose reference has no flag keeps it.
    assert!(report.reference_changes.iter().all(|c| {
        report.observations[recon
            .point_set
            .reference_observation_row(c.point as usize)
            .unwrap()]
        .flagged_texels
            > 0
    }));
}

#[test]
fn where_every_view_is_flagged_the_least_flagged_becomes_the_reference() {
    let recon = demo();
    let photographs = Photographs::new(recon, &demo_pixels());
    let views = photographs.views();
    let cloud = PatchCloud::from_stored_patch_frames(recon)
        .unwrap()
        .unwrap();
    let context = Context {
        recon,
        cloud: &cloud,
        views: &views,
        left_out_views: None,
        pool: test_pool(),
        records: vec![None; 5],
        record_variances: vec![RecordVariance::default(); 5],
        keypoints: recon.keypoints_xy().unwrap(),
        resolution: R,
        sampler: SamplerChoice::default(),
    };
    // Every view of every point judged and clean, but the test point's,
    // which are flagged over `flagged` texels of 576.
    let decisions = |flagged: [u32; 5], retired: [bool; 5]| {
        let mut observations: Vec<ObservationColourDecision> = (recon.point_set.tracks.iter())
            .map(|t| ObservationColourDecision {
                point: t.point_index,
                image: t.image_index,
                decision: ColourDecision::Clean,
                read_texels: 576,
                flagged_texels: 0,
                direction: None,
            })
            .collect();
        let mut gone = vec![false; observations.len()];
        for row in 0..5 {
            observations[row].flagged_texels = flagged[row];
            observations[row].decision = match (flagged[row], retired[row]) {
                (0, _) => ColourDecision::Clean,
                (_, true) => ColourDecision::Retired,
                (_, false) => ColourDecision::KeptWhole,
            };
            gone[row] = retired[row];
        }
        let changes = choose_references(&context, &observations, &gone, &Progress::none()).unwrap();
        assert_eq!(changes.len(), 1);
        (changes[0].to_image, changes[0].outcome)
    };
    let kept = [false; 5];
    assert_eq!(
        decisions([300, 400, 50, 200, 120], kept),
        (Some(2), ReferenceOutcome::ReplacedByLeastFlagged)
    );
    // The reference itself can be the least flagged, and stays.
    assert_eq!(
        decisions([300, 40, 50, 200, 120], kept),
        (Some(1), ReferenceOutcome::Kept)
    );
    // A retired view is not a candidate.
    assert_eq!(
        decisions(
            [300, 400, 500, 200, 120],
            [false, false, true, false, false]
        ),
        (Some(4), ReferenceOutcome::ReplacedByLeastFlagged)
    );
    // One view with no flag is chosen whatever the others' shares.
    assert_eq!(
        decisions([300, 400, 50, 0, 120], kept),
        (Some(3), ReferenceOutcome::ReplacedByUnflagged)
    );
    // With every view but one retired the point is dropped and has no
    // reference.
    assert_eq!(
        decisions([300, 400, 500, 200, 120], [true, true, true, false, true]),
        (None, ReferenceOutcome::NoReference)
    );
}

#[test]
fn the_step_gives_the_same_result_on_one_thread_as_on_four() {
    // A third of the scene's five-view points, with a cover over a view so
    // that views are flagged and retired, cleared on a pool of one thread and
    // on one of four. The model stores no test, so each run reads the noise floors,
    // the null views of the near-identical pairs and the bars itself.
    let recon = few();
    assert!(recon.colour_model().colour_test().is_none());
    let pixels = with_cover(OTHER_ROW, 235);
    let run_on = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| run(recon, &pixels, &wide()))
    };
    let (cleared, report) = run_on(1);
    let (cleared_4, report_4) = run_on(4);
    assert!(report.counts.retired > 0 && report.null == NullSource::NearIdenticalPairs);
    // `{:?}` compares a NaN in the report as equal to itself.
    assert_eq!(format!("{report:?}"), format!("{report_4:?}"));
    assert_eq!(cleared.point_set.tracks, cleared_4.point_set.tracks);
    assert_eq!(
        cleared.point_set.reference_observations,
        cleared_4.point_set.reference_observations
    );
}

#[test]
fn a_second_run_on_a_result_with_no_view_retired_makes_the_same_decisions_and_changes_nothing() {
    let recon = measured();
    let options = wide_keeping();
    let pixels = with_block(OTHER_ROW, 12, 235);
    let (first, report) = run(&recon, &pixels, &options);
    assert_eq!(
        report.observations[OTHER_ROW].decision,
        ColourDecision::KeptWhole
    );
    assert_eq!(report.counts.retired, 0);

    // Again on its own result: the same views are flagged over the same
    // texels, and the result is the input.
    let (second, again) = run(&first, &pixels, &options);
    assert_eq!(again.observations, report.observations);
    assert_eq!(
        (again.bar, again.min_region_texels),
        (report.bar, report.min_region_texels)
    );
    assert!(!again.changed && again.reference_changes.is_empty());
    assert_eq!(second.point_set.tracks.len(), 135);
}

#[test]
fn a_view_is_judged_at_its_stored_keypoint() {
    // A block beside the test point's tile in image 0, five pixels clear of
    // it. At its keypoint the view is clean; with the keypoint 16 pixels
    // towards the block its tile takes the block in and is flagged, and with
    // the keypoint put back it is clean again.
    let (x, y) = keypoint_pixel(demo(), OTHER_ROW);
    let pixels = painted(&demo_pixels(), 0, x + 18, y - 7, 14, 235);
    let options = wide_keeping();
    let recon = measured();
    let (_, right) = run(&recon, &pixels, &options);
    assert_eq!(
        right.observations[OTHER_ROW].decision,
        ColourDecision::Clean
    );

    let mut misplaced = recon.clone();
    misplaced.point_set.keypoints_xy.as_mut().unwrap()[[OTHER_ROW, 0]] += 16.0;
    let (out, wrong) = run(&misplaced, &pixels, &options);
    let view = wrong.observations[OTHER_ROW];
    assert_eq!(view.decision, ColourDecision::KeptWhole);
    assert!(view.flagged_texels >= 40, "{view:?}");

    let mut fixed = out;
    fixed.point_set.keypoints_xy = recon.point_set.keypoints_xy.clone();
    let (_, after) = run(&fixed, &pixels, &options);
    assert_eq!(
        after.observations[OTHER_ROW].decision,
        ColourDecision::Clean
    );
}

#[test]
fn the_bars_come_from_near_identical_pairs_and_from_every_view_where_there_are_too_few() {
    let recon = demo();
    let pixels = demo_pixels();
    // The scene's five cameras are far more than 5° apart: no pair, and the
    // bars are read from all 395 views.
    let fallback = default_report();
    assert_eq!(fallback.null, NullSource::AllViews);
    assert_eq!(
        (fallback.null_pair_count, fallback.null_view_count),
        (0, 395)
    );
    assert!(fallback.noise_floors_fitted);
    // With any angle allowed each view pairs with its nearest.
    let pairs = wide_report();
    assert_eq!(pairs.null, NullSource::NearIdenticalPairs);
    assert!(
        (100..395).contains(&pairs.null_pair_count),
        "{}",
        pairs.null_pair_count
    );
    assert_eq!(pairs.null_view_count, pairs.null_pair_count);
    assert!(pairs.bar.is_finite() && pairs.bar > 0.0);
    assert!((1..=576).contains(&pairs.min_region_texels));
    // Asked for more pairs than there are, it falls back and says so.
    let (_, short) = run(
        recon,
        &pixels,
        &ClearInconsistentColourOptions {
            min_null_pairs: 1000,
            ..wide()
        },
    );
    assert_eq!(short.null, NullSource::AllViews);
    assert_eq!(
        (short.null_pair_count, short.null_view_count),
        (pairs.null_pair_count, 395)
    );
    assert_eq!(
        (short.bar, short.min_region_texels),
        (fallback.bar, fallback.min_region_texels)
    );
    assert_ne!(short.bar, pairs.bar);
}

#[test]
fn the_step_judges_by_the_test_the_colour_model_stores_where_it_was_read_at_its_settings() {
    // The test stored is the one read from the scene's own photographs.
    let stored = demo_with_test();
    let test = *stored.colour_model().colour_test().unwrap();
    let default = ClearInconsistentColourOptions::default();
    let read = default_report();
    assert_eq!(test.bar.map(f32::to_bits), Some(read.bar.to_bits()));
    assert_eq!(test.min_region_texels as usize, read.min_region_texels);
    let (_, from_stored) = run(stored, &demo_pixels(), &default);
    assert_eq!(&from_stored, read);

    // With photographs that differ from those it was read from, a value
    // that stores no test reads another, and one that stores it judges by
    // it: the bar, the minimum region, the null and the floors are the
    // stored ones.
    let pixels = with_cover(OTHER_ROW, 235);
    let read_again = covered_report();
    assert_ne!(read_again.bar, read.bar);
    let (out, judged) = run(stored, &pixels, &default);
    assert_eq!(
        (judged.bar, judged.min_region_texels, judged.null),
        (read.bar, read.min_region_texels, read.null)
    );
    assert_eq!(
        (judged.null_pair_count, judged.null_view_count),
        (read.null_pair_count, read.null_view_count)
    );
    assert_eq!(judged.noise_floors_levels, read.noise_floors_levels);
    // The model, and the test in it, are carried.
    assert_eq!(out.colour_model().colour_test(), Some(&test));

    // At other settings the test is read again.
    let (_, wide_stored) = run(stored, &demo_pixels(), &wide());
    let wide_read = wide_report();
    assert_eq!(&wide_stored, wide_read);
    assert_eq!(wide_read.null, NullSource::NearIdenticalPairs);
    assert_ne!(test.null_source, ColourTestNullSource::NearIdenticalPairs);

    // A test read at another patch resolution is read again.
    let other_resolution = StoredColourTest {
        resolution: test.resolution + 1,
        ..test
    };
    let model = (stored.colour_model())
        .with_colour_test(Some(other_resolution))
        .unwrap();
    let elsewhere = stored.with_colour_model(model).unwrap();
    assert_eq!(ColourTest::of_stored(&elsewhere, &default), None);
    assert!(ColourTest::of_stored(stored, &default).is_some());
    let (_, read_at_its_resolution) = run(&elsewhere, &pixels, &default);
    assert_eq!(&read_at_its_resolution, read_again);
}

#[test]
fn bad_views_and_a_cancelled_call_are_errors_and_the_phases_are_reported_in_order() {
    let recon = few();
    let photographs = Photographs::new(recon, &demo_pixels());
    let views = photographs.views();
    let call = |recon: &SfmrReconstruction,
                views: &[Option<ProjectedImage<'_>>],
                progress: &Progress<'_>| {
        clear_inconsistent_colour_at_views(recon, views, None, test_pool(), &wide(), progress)
            .map(|(_, report)| report)
    };
    assert!(matches!(
        call(recon, &views[..4], &Progress::none()),
        Err(ClearInconsistentColourError::ViewCount {
            views: 4,
            images: 5
        })
    ));
    let mut no_keypoints = recon.clone();
    no_keypoints.point_set.keypoints_xy = None;
    assert!(matches!(
        call(&no_keypoints, &views, &Progress::none()),
        Err(ClearInconsistentColourError::NoInlineKeypoints)
    ));
    let bad = ClearInconsistentColourOptions {
        texel_quantile: 2.0,
        ..wide()
    };
    assert!(matches!(
        clear_inconsistent_colour_at_views(
            recon,
            &views,
            None,
            test_pool(),
            &bad,
            &Progress::none()
        ),
        Err(ClearInconsistentColourError::Options(_))
    ));

    let events = std::sync::Mutex::new(Vec::<String>::new());
    let flag = AtomicBool::new(false);
    let cancel_at_judging = AtomicBool::new(false);
    let sink = |event: Event<'_>| {
        if let Event::Enter { phase, .. } = event {
            events.lock().unwrap().push(phase.to_owned());
            if phase == "judge views" && cancel_at_judging.load(Ordering::Relaxed) {
                flag.store(true, Ordering::Relaxed);
            }
        }
    };
    let progress = Progress::to(&sink).cancelled_by(&flag);
    call(recon, &views, &progress).unwrap();
    {
        let events = events.lock().unwrap();
        let at = |name: &str| events.iter().position(|e| e == name).unwrap();
        let order = [
            "read noise floors",
            "read null views",
            "judge views",
            "choose references",
            "write back",
        ]
        .map(at);
        assert!(order.windows(2).all(|w| w[0] < w[1]), "{events:?}");
    }
    // Cancelled as the judging begins, and before anything.
    events.lock().unwrap().clear();
    cancel_at_judging.store(true, Ordering::Relaxed);
    assert!(matches!(
        call(recon, &views, &progress),
        Err(ClearInconsistentColourError::Cancelled)
    ));
    assert!(events.lock().unwrap().iter().all(|e| e != "write back"));
    events.lock().unwrap().clear();
    assert!(matches!(
        call(recon, &views, &progress),
        Err(ClearInconsistentColourError::Cancelled)
    ));
    assert!(events.lock().unwrap().is_empty());
}
