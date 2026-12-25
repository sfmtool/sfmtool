// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests of the texels each view is read on: which texels are a view's own
//! at a point, the views a texel's median is taken over, the factor on a
//! view's gain where the number of views differs from texel to texel, and
//! the same rule in the calibration of images that are not calibrated. See
//! `specs/core/reconstruction/colour-model.md` § "What is used".

use super::super::calibrate::{render_points, render_view, Rendered, RenderedView};
use super::super::calibrate_images::calibrate_images_from_tiles;
use super::super::gains::{
    own_texels, read_point, GainScratch, GainTexels, PointReading, PointReads, PointTiles,
    ResponseTables, TileView,
};
use super::super::*;
use super::{
    calibrate_tiles, calibrate_uncalibrated_tiles, converged, demo_photographs_through, demo_recon,
    demo_truth, random_model, record_difference, referenced, restricted, settled, synthetic_tiles,
    truth_in_frame, uniform, Photographs, Synthetic, TEXELS,
};
use crate::camera::image::{Gamma, ImageU8};
use crate::camera::sampler::test_pool;
use crate::camera::TiledPhotograph;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::PatchCloud;
use crate::progress::Progress;
use crate::reconstruction::data::default_demo_scene;
use crate::SfmrReconstruction;

const T: bool = true;
const F: bool = false;

// ---- Which texels are a view's own ----

#[test]
fn a_texel_is_a_view_s_own_where_enough_views_have_it() {
    // Three views of five texels: every view has texels 0 and 4, two have
    // texel 1, and one each has texels 2 and 3.
    let seen = vec![
        vec![T, T, T, F, T],
        vec![T, T, F, F, T],
        vec![T, F, F, T, T],
    ];
    // Three views needed: only the texels all three have.
    let mut own = seen.clone();
    assert_eq!(own_texels(&mut own, 3, 1), [0, 4]);
    assert_eq!(own, vec![vec![T, F, F, F, T]; 3]);
    // Two needed: texel 1 as well, for the two views that have it. A texel
    // only one view has is no view's own, whatever the number needed.
    let mut own = seen.clone();
    assert_eq!(own_texels(&mut own, 2, 1), [0, 1, 4]);
    assert_eq!(
        own,
        vec![
            vec![T, T, F, F, T],
            vec![T, T, F, F, T],
            vec![T, F, F, F, T],
        ]
    );
    // No view, and views of no texel, give nothing and do not panic.
    assert!(own_texels(&mut [], 3, 20).is_empty());
    assert!(own_texels(&mut [Vec::new(), Vec::new()], 2, 20).is_empty());
}

#[test]
fn a_view_with_too_few_texels_is_taken_out_and_the_texels_are_counted_again() {
    // Four views of six texels; the fourth has one texel. With two texels
    // needed it is taken out, and the other three keep all six: what the
    // fourth does not have costs them nothing.
    let mut own = vec![vec![T; 6], vec![T; 6], vec![T; 6], vec![T, F, F, F, F, F]];
    assert_eq!(own_texels(&mut own, 3, 2), [0, 1, 2, 3, 4, 5]);
    assert_eq!(own, vec![vec![T; 6], vec![T; 6], vec![T; 6], vec![F; 6]]);

    // Three views, three needed, the third with half the texels and four
    // needed: it is taken out, which leaves no texel three views have, so
    // the other two are taken out as well.
    let mut own = vec![vec![T; 6], vec![T; 6], vec![T, T, T, F, F, F]];
    assert!(own_texels(&mut own, 3, 4).is_empty());
    assert_eq!(own, vec![vec![F; 6]; 3]);
    // With three texels needed all three views keep the three they share.
    let mut own = vec![vec![T; 6], vec![T; 6], vec![T, T, T, F, F, F]];
    assert_eq!(own_texels(&mut own, 3, 3), [0, 1, 2]);
    assert_eq!(own, vec![vec![T, T, T, F, F, F]; 3]);
}

// ---- Points with marks ----

/// A point of `views` views and `texels` texels with the marks `own`, and
/// black pixels.
fn marked_point(views: usize, texels: usize, own: Vec<bool>) -> PointTiles {
    PointTiles {
        directions: None,
        point: 0,
        texels,
        views: (0..views as u32)
            .map(|image| TileView {
                image,
                camera: 0,
                radius_powers: [0.0; 3],
                rgb: vec![0; 3 * texels],
            })
            .collect(),
        own,
    }
}

// ---- Reading a point ----

/// A point of one random texture of `texels` texels, view `v` of it
/// `stops[v]` stops brighter, stored through the sRGB curve, by image `v`
/// of camera 0.
fn textured_point(stops: &[f64], texels: usize, seed: u64) -> PointTiles {
    let mut state = seed;
    let texture: Vec<[f64; 3]> = (0..texels)
        .map(|_| [0; 3].map(|_| 0.04 + 0.26 * uniform(&mut state)))
        .collect();
    let views = stops
        .iter()
        .enumerate()
        .map(|(image, stops)| TileView {
            image: image as u32,
            camera: 0,
            radius_powers: [0.0; 3],
            rgb: texture
                .iter()
                .flatten()
                // Each view rounds its own noise in, so no two are equal.
                .map(|value| {
                    let light = value * stops.exp2() * (1.0 + 0.02 * (uniform(&mut state) - 0.5));
                    srgb_encode(light as f32).round().clamp(1.0, 254.0) as u8
                })
                .collect(),
        })
        .collect();
    PointTiles {
        directions: None,
        point: 0,
        texels,
        views,
        own: Vec::new(),
    }
}

/// `point` on its texels `range`, with the views `views`.
fn sub_point(point: &PointTiles, views: &[usize], range: std::ops::Range<usize>) -> PointTiles {
    PointTiles {
        directions: None,
        point: point.point,
        texels: range.len(),
        views: views
            .iter()
            .map(|&v| TileView {
                rgb: point.views[v].rgb[3 * range.start..3 * range.end].to_vec(),
                ..point.views[v].clone()
            })
            .collect(),
        own: Vec::new(),
    }
}

const ALL_READS: PointReads = PointReads {
    regressors: true,
    levels: true,
    kept: true,
};

/// Everything [`read_point`] reads of `point` through a model of identity
/// records and a response of coefficient −1, so that a texel stored above
/// 128 is read through the response and the regressors are not zero.
fn read_all(point: &PointTiles, texels: GainTexels<'_>) -> PointReading {
    read_through(point, texels, -1.0)
}

/// [`read_all`] with a response of `coefficient`; `0` is the sRGB decode.
fn read_through(point: &PointTiles, texels: GainTexels<'_>, coefficient: f32) -> PointReading {
    let response = CameraResponse {
        coefficient,
        covered_level: 250.0,
        calibrated: coefficient != 0.0,
    };
    let model = ColourModel::new(
        vec![
            ImageColourRecord {
                calibrated: true,
                ..ImageColourRecord::IDENTITY
            };
            point.views.len()
        ],
        vec![CameraVignetting::default()],
        vec![response],
    )
    .unwrap();
    read_point(
        point,
        &model,
        &ResponseTables::of(&model),
        None,
        texels,
        ALL_READS,
        &mut GainScratch::default(),
    )
}

/// The bits of a reading's numbers, so that two readings compare exactly,
/// `NaN` included.
fn reading_bits(reading: &PointReading) -> Vec<u32> {
    (reading.gains.iter())
        .chain(&reading.regressors)
        .chain(&reading.levels)
        .flatten()
        .map(|value| value.to_bits())
        .collect()
}

#[test]
fn a_point_with_every_texel_marked_reads_as_one_with_no_marks_to_the_bit() {
    // Stored values up to 254, so that the response is read.
    let unmarked = textured_point(&[1.6, 1.2, 1.9, 1.4, 1.5], 96, 3);
    let marked = PointTiles {
        own: vec![T; 5 * 96],
        ..unmarked.clone()
    };
    let trimmed = GainTexels::Trimmed(0.8);
    let (a, b) = (read_all(&unmarked, trimmed), read_all(&marked, trimmed));
    assert!(a.gains.iter().flatten().all(|y| y.is_finite()));
    assert!(a.regressors.iter().flatten().any(|&phi| phi > 0.0));
    assert_eq!(reading_bits(&a), reading_bits(&b));
    assert_eq!(a.kept, b.kept);
    // The trim left some texels out, so the flags say something.
    let kept = a.kept.iter().filter(|&&kept| kept).count();
    assert!(kept < a.kept.len() && kept > a.kept.len() / 2, "{kept}");
    // And held to those texels.
    let held = GainTexels::Held(&a.kept);
    assert_eq!(
        reading_bits(&read_all(&unmarked, held)),
        reading_bits(&read_all(&marked, held))
    );
}

#[test]
fn a_view_is_read_on_its_own_texels_against_the_views_that_have_each() {
    // Four views of 48 texels. View 3 has only the first 24 as its own, and
    // what it stores on the others is twice as bright as the surface.
    let (n, m) = (4, 48);
    let mut point = textured_point(&[0.3, -0.2, 0.1, -0.4], m, 11);
    for value in &mut point.views[3].rgb[3 * 24..] {
        *value = srgb_encode(2.0 * srgb_decode(*value)).round().min(254.0) as u8;
    }
    let mut own = vec![T; n * m];
    own[3 * m + 24..].fill(F);
    let marked = PointTiles {
        own,
        ..point.clone()
    };
    // No trim, so that a gain is one least-squares gain over the texels,
    // and the sRGB decode, so that the gains can be computed here.
    let all = GainTexels::Trimmed(1.0);
    let read_all = |point: &PointTiles, texels| read_through(point, texels, 0.0);
    let reading = read_all(&marked, all);

    // View 3's gain and levels are those it has at the point of the first
    // 24 texels, to the bit; its flags are set there and nowhere else.
    let first = read_all(&sub_point(&point, &[0, 1, 2, 3], 0..24), all);
    for values in [
        (&reading.gains, &first.gains),
        (&reading.levels, &first.levels),
    ] {
        assert_eq!(values.0[3].map(f32::to_bits), values.1[3].map(f32::to_bits));
    }
    for c in 0..3 {
        let flags = &reading.kept[(3 * 3 + c) * m..(3 * 3 + c + 1) * m];
        assert!(flags[..24].iter().all(|&kept| kept), "channel {c}");
        assert!(flags[24..].iter().all(|&kept| !kept), "channel {c}");
    }

    // Views 0 to 2 are read on all 48, against three others on the first 24
    // and against the two others that have them on the rest. Their gains
    // are computed here from the stored bytes.
    let last = read_all(&sub_point(&point, &[0, 1, 2], 24..48), all);
    for v in 0..3 {
        for c in 0..3 {
            let value = |u: usize, t: usize| f64::from(srgb_decode(point.views[u].rgb[3 * t + c]));
            let (mut xt, mut xx) = (0.0, 0.0);
            for t in 0..m {
                let mut others: Vec<f64> = (0..n)
                    .filter(|&u| u != v && (u != 3 || t < 24))
                    .map(|u| value(u, t))
                    .collect();
                others.sort_by(f64::total_cmp);
                let k = others.len();
                let target = 0.5 * (others[(k - 1) / 2] + others[k / 2]);
                xt += value(v, t) * target;
                xx += value(v, t) * value(v, t);
            }
            let want = -(xt / xx).log2();
            let got = f64::from(reading.gains[v][c]);
            assert!((got - want).abs() < 1e-5, "view {v}: {got} against {want}");
            // A mean over the texels, so the mean of the two halves' means.
            let levels = 0.5 * (first.levels[v][c] + last.levels[v][c]);
            let got = reading.levels[v][c];
            assert!(
                (got - levels).abs() < 1e-3,
                "view {v}: {got} against {levels}"
            );
        }
    }
    // The response regressor is read over every texel that two views or
    // more have, the view's own or not: through a model in which the four
    // views have one record and one camera it is the same number for each,
    // view 3 included, and is not the regressor of the first 24 texels.
    let through_response = read_through(&marked, all, -1.0);
    let regressors: Vec<[u32; 3]> = (through_response.regressors.iter())
        .map(|phi| phi.map(f32::to_bits))
        .collect();
    assert!(through_response.regressors[0].iter().all(|&phi| phi > 0.0));
    assert_eq!(regressors, [regressors[0]; 4]);
    let of_first = read_through(&sub_point(&point, &[0, 1, 2, 3], 0..24), all, -1.0);
    assert_ne!(regressors[3], of_first.regressors[3].map(f32::to_bits));

    // Read with no marks, the brighter half of view 3 is in its own gain
    // and in every median: its gain is a third of a stop elsewhere and the
    // other views' are elsewhere too.
    let unmarked = read_all(&point, all);
    for v in 0..n {
        let moved = (unmarked.gains[v][1] - reading.gains[v][1]).abs();
        let least = if v == 3 { 0.3 } else { 0.02 };
        assert!(moved > least, "view {v} moved by {moved} stops");
    }
}

#[test]
fn what_a_view_stores_on_a_texel_that_is_not_its_own_is_not_read() {
    let (n, m) = (4, 48);
    let point = textured_point(&[1.3, 1.0, 1.6, 1.2], m, 5);
    let mut own = vec![T; n * m];
    own[2 * m + 10..2 * m + 30].fill(F);
    let marked = PointTiles {
        own,
        ..point.clone()
    };
    let mut other = marked.clone();
    for (k, value) in other.views[2].rgb[3 * 10..3 * 30].iter_mut().enumerate() {
        *value = (k * 37 % 256) as u8;
    }
    assert_ne!(marked, other);
    let trimmed = GainTexels::Trimmed(0.8);
    let (a, b) = (read_all(&marked, trimmed), read_all(&other, trimmed));
    assert_eq!(reading_bits(&a), reading_bits(&b));
    assert_eq!(a.kept, b.kept);
    let held = GainTexels::Held(&a.kept);
    assert_eq!(
        reading_bits(&read_all(&marked, held)),
        reading_bits(&read_all(&other, held))
    );
}

#[test]
fn a_texel_one_view_has_gives_nothing_and_a_view_with_no_texel_has_no_gain() {
    let (n, m) = (3, 48);
    let point = textured_point(&[1.3, 1.0, 1.6], m, 9);
    let trimmed = GainTexels::Trimmed(0.8);
    // The last 24 texels are view 0's alone. Every view reads as it does at
    // the point of the first 24, to the bit.
    let mut own = vec![T; n * m];
    own[m + 24..2 * m].fill(F);
    own[2 * m + 24..].fill(F);
    let alone = PointTiles {
        own,
        ..point.clone()
    };
    let reading = read_all(&alone, trimmed);
    let first = read_all(&sub_point(&point, &[0, 1, 2], 0..24), trimmed);
    assert_eq!(reading_bits(&reading), reading_bits(&first));
    for v in 0..n {
        for c in 0..3 {
            let flags = &reading.kept[(3 * v + c) * m..(3 * v + c + 1) * m];
            assert_eq!(
                flags[..24],
                first.kept[(3 * v + c) * 24..(3 * v + c + 1) * 24]
            );
            assert!(flags[24..].iter().all(|&kept| !kept));
        }
    }

    // View 2 has no texel of its own. It has no gain, and views 0 and 1
    // read as the point of those two views does. Nothing panics.
    let mut own = vec![T; n * m];
    own[2 * m..].fill(F);
    let without = PointTiles {
        own,
        ..point.clone()
    };
    let reading = read_all(&without, trimmed);
    let pair = read_all(&sub_point(&point, &[0, 1], 0..m), trimmed);
    assert!(reading.gains[2].iter().all(|y| y.is_nan()));
    assert!(reading.levels[2].iter().all(|e| e.is_nan()));
    assert!(reading.kept[6 * m..].iter().all(|&kept| !kept));
    for v in 0..2 {
        assert_eq!(
            reading.gains[v].map(f32::to_bits),
            pair.gains[v].map(f32::to_bits)
        );
        assert_eq!(
            reading.levels[v].map(f32::to_bits),
            pair.levels[v].map(f32::to_bits)
        );
    }
    // Held to its flags, which mark no texel of view 2, the same.
    let held = read_all(&without, GainTexels::Held(&reading.kept));
    assert!(held.gains[2].iter().all(|y| y.is_nan()));
    assert!(held.gains[0].iter().all(|y| y.is_finite()));

    // Two views that share no texel: neither has a gain.
    let mut own = vec![F; 2 * m];
    own[..24].fill(T);
    own[m + 24..].fill(T);
    let apart = PointTiles {
        own,
        ..sub_point(&point, &[0, 1], 0..m)
    };
    let reading = read_all(&apart, trimmed);
    assert!(reading.gains.iter().flatten().all(|y| y.is_nan()));
}

// ---- A calibration on marked tiles ----

/// The texels of a synthetic tile that [`with_glare`] brightens: 26 of 64,
/// more than the fifth a trimmed gain leaves out.
const GLARE: usize = 26;

/// `rendered` with glare in every view by an image `glares` accepts: the
/// view stores its first [`GLARE`] texels one stop brighter than the
/// surface is.
fn with_glare(rendered: &Rendered, glares: impl Fn(u32) -> bool) -> Rendered {
    let mut out = rendered.clone();
    for view in out.points.iter_mut().flat_map(|point| &mut point.views) {
        if glares(view.image) {
            for value in &mut view.rgb[..3 * GLARE] {
                *value = srgb_encode(2.0 * srgb_decode(*value)).round().min(254.0) as u8;
            }
        }
    }
    out
}

/// `rendered` with the first [`GLARE`] texels marked as not its own in
/// every view by an image `glares` accepts or, with `every_view`, in every
/// view of a point that has such a view: the rule that keeps only the texels
/// every view of a point has, under which a texel one view lacks is no
/// view's.
fn marking_glare(rendered: &Rendered, glares: impl Fn(u32) -> bool, every_view: bool) -> Rendered {
    let mut out = rendered.clone();
    for point in &mut out.points {
        if !point.views.iter().any(|view| glares(view.image)) {
            continue;
        }
        point.own = vec![T; point.views.len() * TEXELS];
        for (v, view) in point.views.iter().enumerate() {
            if every_view || glares(view.image) {
                point.own[v * TEXELS..v * TEXELS + GLARE].fill(F);
            }
        }
    }
    out
}

/// The texels each view of `rendered` is read on, summed: its own that
/// another view of the point has too.
fn texels_read(rendered: &Rendered) -> usize {
    (rendered.points.iter())
        .map(|point| {
            (0..point.texels)
                .map(|t| {
                    let having = (0..point.views.len())
                        .filter(|&v| point.is_own(v, t))
                        .count();
                    if having >= 2 {
                        having
                    } else {
                        0
                    }
                })
                .sum::<usize>()
        })
        .sum()
}

#[test]
fn glare_marked_in_the_views_that_have_it_costs_the_other_views_nothing() {
    let image_cameras = vec![0u32; 10];
    let truth = random_model(10, 0.6, 0.1, vec![CameraVignetting::default()], 17);
    let spec = Synthetic {
        image_sets: vec![(0..10).collect()],
        image_cameras: image_cameras.clone(),
        points: 150,
        views: 6,
        noise_stops: 0.02,
        wrong_surface_share: 0.0,
        max_radius: 1.0,
        seed: 2,
    };
    let clean = synthetic_tiles(&truth, &spec);
    let glares = |image: u32| image < 3;
    let glare = with_glare(&clean, glares);
    let calibrate =
        |rendered: &Rendered| calibrate_tiles(rendered, &image_cameras, 1, &converged());
    let (of_clean, unmarked) = (calibrate(&clean), calibrate(&glare));
    let marked_tiles = marking_glare(&glare, glares, false);
    let marked = calibrate(&marked_tiles);
    let before_tiles = marking_glare(&glare, glares, true);
    let before = calibrate(&before_tiles);

    // Unmarked, the glare is in the gains of the three images' views: their
    // records are over a tenth of a stop from the clean calibration's.
    let moved = record_difference(&of_clean.model, &unmarked.model);
    assert!(moved > 0.1, "the records moved by {moved} stops");
    // Marked in the views that have it, the records are the clean ones to
    // within the fit's tolerance.
    let moved = record_difference(&of_clean.model, &marked.model);
    assert!(moved < 0.01, "the records moved by {moved} stops");
    let moved = record_difference(&of_clean.model, &before.model);
    assert!(moved < 0.01, "the records moved by {moved} stops");
    assert_eq!(marked.observation_count, of_clean.observation_count);

    // The marks cost the texels marked and no other: a point's other views
    // keep theirs, where the rule that keeps only the texels every view has
    // leaves them out of every view.
    let glare_views = (clean.points.iter())
        .flat_map(|point| &point.views)
        .filter(|view| glares(view.image))
        .count();
    let glare_points = (clean.points.iter())
        .filter(|point| point.views.iter().any(|view| glares(view.image)))
        .count();
    let all = texels_read(&clean);
    assert_eq!(all, 150 * 6 * TEXELS);
    assert_eq!(texels_read(&marked_tiles), all - glare_views * GLARE);
    assert_eq!(texels_read(&before_tiles), all - glare_points * 6 * GLARE);
    assert!(glare_points * 6 > 3 * glare_views);

    // What the marked texels store is read nowhere: with other bytes there
    // the calibration is the same, every figure of its report included.
    let mut other = marked_tiles.clone();
    for point in &mut other.points {
        for v in 0..point.views.len() {
            if !point.is_own(v, 0) {
                point.views[v].rgb[..3 * GLARE].fill(250);
            }
        }
    }
    assert_ne!(other, marked_tiles);
    assert_eq!(format!("{:?}", calibrate(&other)), format!("{marked:?}"));
    // And a point whose marks are all set is one with none.
    let mut all_marked = clean.clone();
    for point in &mut all_marked.points {
        point.own = vec![T; point.views.len() * TEXELS];
    }
    assert_eq!(
        format!("{:?}", calibrate(&all_marked)),
        format!("{of_clean:?}")
    );
}

#[test]
fn the_factor_ends_a_fit_of_points_whose_views_have_different_texels_in_three_rounds() {
    // Points of six views, three of which have only the first sixteenth of
    // the texels: a view is compared with five others there and with two on
    // the rest. The factor `(n - 1) / n` of the point's six views takes an
    // offset in full on average over the views, and the fit ends on its
    // tolerance in three rounds and at the truth. With no factor it takes
    // five.
    let image_cameras = vec![0u32; 9];
    let truth = random_model(9, 0.6, 0.1, vec![CameraVignetting::default()], 5);
    let spec = Synthetic {
        image_sets: vec![(0..9).collect()],
        image_cameras: image_cameras.clone(),
        points: 300,
        views: 6,
        noise_stops: 0.0,
        wrong_surface_share: 0.0,
        max_radius: 1.0,
        seed: 13,
    };
    let mut rendered = synthetic_tiles(&truth, &spec);
    for point in &mut rendered.points {
        point.own = vec![T; 6 * TEXELS];
        for v in 3..6 {
            point.own[v * TEXELS + TEXELS / 16..(v + 1) * TEXELS].fill(F);
        }
    }
    let options = ColourCalibrationOptions {
        max_rounds: 20,
        ..Default::default()
    };
    let calibration = calibrate_tiles(&rendered, &image_cameras, 1, &options);
    assert!(calibration.rounds <= 3, "{} rounds", calibration.rounds);
    let mut centred = truth.clone();
    centred.recentre(&calibration.image_connected_sets).unwrap();
    let difference = record_difference(&centred, &calibration.model);
    assert!(difference < 0.01, "records differ by {difference} stops");
}

// ---- The images that are not calibrated ----

#[test]
fn an_added_image_is_compared_with_the_calibrated_views_that_have_each_texel() {
    // Six images; the first five are calibrated on clean tiles and image 5
    // is added. In the tiles it is added on, the views by images 0 and 1
    // have glare.
    let image_cameras = vec![0u32; 6];
    let truth = random_model(6, 0.6, 0.1, vec![CameraVignetting::default()], 23);
    let spec = Synthetic {
        image_sets: vec![(0..6).collect()],
        image_cameras: image_cameras.clone(),
        points: 600,
        views: 4,
        noise_stops: 0.02,
        wrong_surface_share: 0.0,
        max_radius: 1.0,
        seed: 31,
    };
    let clean = synthetic_tiles(&truth, &spec);
    let joint = calibrate_tiles(
        &restricted(&clean, |image| image < 5),
        &image_cameras,
        1,
        &converged(),
    );
    let input = settled(&joint);
    let glares = |image: u32| image < 2;
    let unmarked_tiles = referenced(&with_glare(&clean, glares), &input);
    // The glare marked in the reference views that have it, and the added
    // view read on the texels two reference views have.
    let mut marked_tiles = unmarked_tiles.clone();
    for point in &mut marked_tiles.points {
        let n = point.reference.views.len();
        point.reference.own = vec![T; n * TEXELS];
        let mut having = n;
        for (v, view) in point.reference.views.iter().enumerate() {
            if glares(view.image) {
                point.reference.own[v * TEXELS..v * TEXELS + GLARE].fill(F);
                having -= 1;
            }
        }
        if having < 2 {
            for view in &mut point.views {
                view.texels.retain(|&t| t as usize >= GLARE);
            }
        }
    }
    let calibrate = |tiles| {
        calibrate_images_from_tiles(
            tiles,
            &input,
            &ColourCalibrationOptions::default(),
            &Progress::none(),
        )
        .unwrap()
    };
    let of_clean = calibrate_uncalibrated_tiles(&clean, &input);
    let (unmarked, marked) = (calibrate(&unmarked_tiles), calibrate(&marked_tiles));
    let expected = truth_in_frame(&truth, &joint.model, |_| true, 5);
    let error = |calibration: &UncalibratedImageCalibration| {
        super::record_error(&calibration.model, 5, expected)
    };
    assert!(error(&of_clean) < 0.005, "{}", error(&of_clean));
    assert!(error(&unmarked) > 0.015, "{}", error(&unmarked));
    assert!(error(&marked) < 0.005, "{}", error(&marked));
    assert_eq!(marked.observation_count, of_clean.observation_count);
    // What a reference view stores on a texel that is not its own is not
    // read.
    let mut other = marked_tiles.clone();
    for point in &mut other.points {
        for v in 0..point.reference.views.len() {
            if !point.reference.is_own(v, 0) {
                point.reference.views[v].rgb[..3 * GLARE].fill(3);
            }
        }
    }
    assert_ne!(other, marked_tiles);
    assert_eq!(format!("{:?}", calibrate(&other)), format!("{marked:?}"));
}

// ---- The render ----

/// The demo scene's photographs as they are.
fn demo_views() -> Photographs {
    Photographs::new(
        demo_recon(),
        demo_photographs_through(&ColourModel::identity(5, 1)),
    )
}

/// The tiles and counts of `recon`'s points under the rule that keeps, of a
/// point's texels, those every one of its views sees and none clips, and
/// reads every view on those: what a view read on its own texels is
/// compared with.
fn tiles_on_the_texels_all_views_see(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    options: &ColourCalibrationOptions,
) -> Rendered {
    let cloud = PatchCloud::from_stored_patch_frames(recon)
        .unwrap()
        .unwrap();
    let keypoints = recon.keypoints_xy().unwrap();
    let set = &recon.point_set;
    let mut out = Rendered::default();
    for (patch, &point) in cloud.patches.iter().zip(&cloud.point_indexes) {
        let p = point as usize;
        let rendered: Vec<RenderedView> = (set.observation_offsets[p]
            ..set.observation_offsets[p + 1])
            .filter_map(|j| {
                let view = views[set.tracks[j].image_index as usize].as_ref()?;
                let none = Progress::none();
                Some(
                    render_view(
                        patch,
                        p,
                        j,
                        view,
                        recon,
                        keypoints,
                        test_pool(),
                        options,
                        &none,
                    )
                    .unwrap(),
                )
            })
            .collect();
        if rendered.len() < options.min_observations {
            continue;
        }
        let samples = rendered[0].seen.len();
        let common: Vec<usize> = (0..samples)
            .filter(|&k| rendered.iter().all(|view| view.seen[k]))
            .collect();
        let used: Vec<usize> = (common.iter().copied())
            .filter(|&k| !rendered.iter().any(|view| view.clipped[k]))
            .collect();
        out.common_texel_count += common.len() as u64;
        out.clipped_texel_count += (common.len() - used.len()) as u64;
        if used.len() >= options.min_texels {
            out.points.push(PointTiles {
                directions: None,
                point,
                texels: used.len(),
                views: (rendered.iter())
                    .map(|view| view.on_texels(&used, &used, recon))
                    .collect(),
                own: Vec::new(),
            });
        }
    }
    out
}

fn render(
    recon: &SfmrReconstruction,
    views: &[Option<ProjectedImage<'_>>],
    options: &ColourCalibrationOptions,
) -> Rendered {
    let cloud = PatchCloud::from_stored_patch_frames(recon)
        .unwrap()
        .unwrap();
    render_points(
        &cloud,
        recon,
        views,
        None,
        test_pool(),
        options,
        &Progress::none(),
    )
    .unwrap()
}

#[test]
fn where_every_view_sees_every_texel_the_tiles_are_those_of_the_texels_all_views_share() {
    // The demo scene holds no patch surface and no tile of it leaves its
    // photograph, so every view sees every texel. Image 0 is 2.6 stops
    // over, which clips a third of the texels its views share with others.
    let recon = demo_recon();
    let photographs = Photographs::new(recon, demo_photographs_through(&demo_truth(2.6)));
    let views = photographs.views();
    let options = ColourCalibrationOptions::default();
    let rendered = render(recon, &views, &options);
    assert!(rendered.points.len() > 100, "{}", rendered.points.len());
    assert!(rendered.clipped_texel_count > 10_000);
    assert!(rendered.points.iter().all(|point| point.own.is_empty()));
    // Tiles and counts are the same, every byte and every radius power. The
    // reference reads no direction.
    let mut rendered = rendered;
    for point in &mut rendered.points {
        point.directions = None;
    }
    assert_eq!(
        rendered,
        tiles_on_the_texels_all_views_see(recon, &views, &options)
    );
}

/// The side of the demo scene's patch bitmaps.
const R: usize = 24;

/// Whether texel `k` is in the 8 × 8 block the tests clear.
fn in_block(k: usize) -> bool {
    k / R < 8 && k % R < 8
}

/// The demo scene with a measured flat surface on every point, and the
/// visibility bit of texel `k` of a point's observation cleared where
/// `clear` says so, given the observation's image and its place among the
/// point's observations.
fn demo_with_cleared(clear: impl Fn(u32, usize, usize) -> bool) -> SfmrReconstruction {
    let mut recon = demo_recon().to_patch_surfaces(&Progress::none()).unwrap();
    let set = &mut recon.point_set;
    assert_eq!(set.default_bitmap_resolution() as usize, R);
    let mut surface = (**set.patch_surface.as_ref().unwrap()).clone();
    surface
        .status
        .fill(sfmtool_sfmr_format::PatchSurfaceStatus::Measured.code());
    for p in 0..set.points.len() {
        let observations = set.observation_offsets[p]..set.observation_offsets[p + 1];
        for (place, j) in observations.enumerate() {
            for k in (0..R * R).filter(|&k| clear(set.tracks[j].image_index, place, k)) {
                surface.visibility_y_x_bits[[j, k / 8]] &= !(1 << (k % 8));
            }
        }
    }
    set.patch_surface = Some(std::sync::Arc::new(surface));
    recon
}

#[test]
fn a_block_cleared_in_one_view_stays_in_the_point_s_other_views() {
    let photographs = demo_views();
    let views = photographs.views();
    let options = ColourCalibrationOptions::default();
    let flat = demo_with_cleared(|_, _, _| false);
    let cleared = demo_with_cleared(|_, place, k| place == 0 && in_block(k));
    let (of_flat, of_cleared) = (
        render(&flat, &views, &options),
        render(&cleared, &views, &options),
    );
    assert_eq!(of_flat.points.len(), of_cleared.points.len());
    let (mut three, mut more) = (0, 0);
    for (a, b) in of_flat.points.iter().zip(&of_cleared.points) {
        let n = a.views.len();
        assert_eq!((a.point, n), (b.point, b.views.len()));
        assert!(a.own.is_empty() && a.texels == R * R);
        if n == 3 {
            // Two views are left with the block, fewer than a texel needs:
            // it is read in none, and every view has the rest.
            assert!(b.own.is_empty() && b.texels == R * R - 64);
            three += 1;
        } else {
            // The block is not the first view's own, and is every other
            // view's, whose bytes and radius powers are as with nothing
            // cleared.
            assert_eq!(b.texels, R * R);
            for v in 0..n {
                for t in 0..R * R {
                    assert_eq!(b.is_own(v, t), !(v == 0 && in_block(t)));
                }
            }
            assert_eq!(a.views[1..], b.views[1..]);
            assert_ne!(a.views[0].radius_powers, b.views[0].radius_powers);
            more += 1;
        }
    }
    assert!(three > 10 && more > 100, "{three} and {more}");
    // The counts: a texel is counted where three views see it.
    assert_eq!(of_flat.common_texel_count, ((three + more) * R * R) as u64);
    assert_eq!(
        of_cleared.common_texel_count,
        of_flat.common_texel_count - 64 * three as u64
    );
    assert_eq!(
        (of_flat.clipped_texel_count, of_cleared.clipped_texel_count),
        (0, 0)
    );
    // Under the rule that reads every view on the texels all views see, the
    // block is in no view of any point.
    let before = tiles_on_the_texels_all_views_see(&cleared, &views, &options);
    assert!(before.points.iter().all(|point| point.texels == R * R - 64));

    // An observation with every bit cleared has no texel: it is not used,
    // and a point it leaves with two views is not used either.
    let blind = demo_with_cleared(|_, place, _| place == 0);
    let of_blind = render(&blind, &views, &options);
    assert_eq!(of_blind.points.len(), more);
    assert!(of_blind.points.iter().all(|point| point.own.is_empty()));
    for (a, b) in (of_flat.points.iter())
        .filter(|point| point.views.len() > 3)
        .zip(&of_blind.points)
    {
        assert_eq!(a.views[1..], b.views[..]);
    }
    let calibrate = |recon: &SfmrReconstruction| {
        calibrate_colour_model_at_views(
            recon,
            &views,
            None,
            test_pool(),
            &options,
            &Progress::none(),
        )
        .unwrap()
    };
    let (of_flat, of_cleared, of_blind) =
        (calibrate(&flat), calibrate(&cleared), calibrate(&blind));
    assert_eq!(of_cleared.observation_count, of_flat.observation_count);
    assert_eq!(of_blind.point_count, more);
    assert_eq!(
        of_blind.observation_count,
        of_flat.observation_count - more - 3 * three
    );
    assert_eq!(of_blind.state, ColourCalibrationState::Calibrated);
    let moved = record_difference(&of_flat.model, &of_cleared.model);
    assert!(moved < 0.005, "the records moved by {moved} stops");

    // A view clips a texel only where it sees it. Image 0 is 2.6 stops
    // over, so its photograph is clipped under many samples. With every bit
    // of its observations cleared it sees none of them, and the other views
    // have the tiles and the counts they have with no photograph of image 0.
    let over = Photographs::new(demo_recon(), demo_photographs_through(&demo_truth(2.6)));
    let over_views = over.views();
    let mut without_image_0 = over_views.clone();
    without_image_0[0] = None;
    assert!(render(&flat, &over_views, &options).clipped_texel_count > 10_000);
    let unseen = demo_with_cleared(|image, _, _| image == 0);
    let of_unseen = render(&unseen, &over_views, &options);
    assert!(of_unseen.points.len() > 100, "{}", of_unseen.points.len());
    assert_eq!(of_unseen, render(&unseen, &without_image_0, &options));
}

#[test]
fn a_texel_over_a_channel_at_0_is_used_and_one_over_a_channel_at_255_is_not() {
    let recon = demo_recon();
    let options = ColourCalibrationOptions::default();
    // The tiles of the scene with blue at `value` in one pixel of 64 of
    // image 0's photograph, red and green as they are.
    let with_blue = |value: Option<u8>| {
        let sources = (default_demo_scene().photographs().iter().enumerate())
            .map(|(i, photograph)| {
                let (w, h) = (photograph.width(), photograph.height());
                let mut data = photograph.data().to_vec();
                if let (0, Some(value)) = (i, value) {
                    for (k, pixel) in data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                        let k = k as u32;
                        if (k % w).is_multiple_of(8) && (k / w).is_multiple_of(8) {
                            pixel[2] = value;
                        }
                    }
                }
                TiledPhotograph::from_image(ImageU8::new(w, h, 3, data).unwrap(), Gamma::SRGB)
            })
            .collect();
        render(recon, &Photographs::new(recon, sources).views(), &options)
    };
    let used = |rendered: &Rendered| rendered.points.iter().map(|p| p.texels).sum::<usize>();
    let (plain, at_0, at_255) = (with_blue(None), with_blue(Some(0)), with_blue(Some(255)));
    // At 0 the texels are used, with the values the photograph stores.
    assert_eq!(at_0.clipped_texel_count, plain.clipped_texel_count);
    assert_eq!(used(&at_0), used(&plain));
    assert_ne!(at_0.points, plain.points);
    // At 255 they are left out and counted.
    let clipped = at_255.clipped_texel_count - plain.clipped_texel_count;
    assert!(clipped > 1_000, "{clipped}");
    assert!(used(&at_255) + 1_000 < used(&plain));
}

#[test]
fn an_added_image_keeps_a_texel_that_one_calibrated_view_of_its_point_does_not_see() {
    // Image 0 is withheld from a joint calibration of the demo scene and
    // then added. In the reconstruction it is added to, every observation
    // by image 1 has the block cleared.
    let truth = demo_truth(0.35);
    let photographs = Photographs::new(demo_recon(), demo_photographs_through(&truth));
    let views = photographs.views();
    let mut without = views.clone();
    without[0] = None;
    let none = Progress::none();
    let flat = demo_with_cleared(|_, _, _| false);
    let cleared = demo_with_cleared(|image, _, k| image == 1 && in_block(k));
    let joint =
        calibrate_colour_model_at_views(&flat, &without, None, test_pool(), &converged(), &none)
            .unwrap();
    assert!(joint.model.images()[1..]
        .iter()
        .all(|record| record.calibrated));
    let add = |recon: &SfmrReconstruction| {
        let options = ColourCalibrationOptions::default();
        let input = settled(&joint);
        calibrate_uncalibrated_images_at_views(recon, &views, test_pool(), &input, &options, &none)
            .unwrap()
    };
    let (to_flat, to_cleared) = (add(&flat), add(&cleared));

    // Image 0's observations of points with two or more calibrated views,
    // and those of them whose point has exactly two, one by image 1.
    let set = &flat.point_set;
    let (mut compared, mut two_with_image_1) = (0, 0);
    for p in 0..set.points.len() {
        let observations = &set.tracks[set.observation_offsets[p]..set.observation_offsets[p + 1]];
        let by = |image: u32| observations.iter().any(|o| o.image_index == image);
        if by(0) && observations.len() >= 3 {
            compared += 1;
            two_with_image_1 += usize::from(observations.len() == 3 && by(1));
        }
    }
    assert_eq!((two_with_image_1, compared), (96, 247));
    assert_eq!(to_flat.observation_count, compared);
    assert_eq!(to_flat.common_texel_count, (compared * R * R) as u64);
    // The block stays in image 0's view wherever two calibrated views still
    // see it, and goes only where image 1 is one of two.
    assert_eq!(
        to_cleared.common_texel_count,
        to_flat.common_texel_count - 64 * two_with_image_1 as u64
    );
    assert_eq!(to_cleared.observation_count, compared);
    use ImageCalibrationOutcome::NewlyCalibrated;
    assert_eq!(to_flat.image_outcomes[0], NewlyCalibrated);
    assert_eq!(to_cleared.image_outcomes[0], NewlyCalibrated);
    let (a, b) = (
        to_flat.model.images()[0].log2_gains(),
        to_cleared.model.images()[0].log2_gains(),
    );
    for c in 0..3 {
        assert!((a[c] - b[c]).abs() < 0.005, "{a:?} against {b:?}");
    }
}

#[test]
fn a_point_with_views_left_out_keeps_each_other_view_s_texels() {
    #[rustfmt::skip]
    let own = vec![
        T, T, T, T,
        T, T, F, F,
        T, F, T, T,
    ];
    let point = marked_point(3, 4, own);
    let left = point.with_views(|view| view.image != 0);
    assert_eq!(
        left.views.iter().map(|view| view.image).collect::<Vec<_>>(),
        [1, 2]
    );
    assert_eq!(left.own, [T, T, F, F, T, F, T, T]);
    assert!(left.is_own(0, 1) && !left.is_own(1, 1));
    // Left with the views that have every texel, it carries no marks, as a
    // point whose views all have every texel does.
    let left = point.with_views(|view| view.image == 0);
    assert!(left.own.is_empty() && left.views.len() == 1 && left.texels == 4);
    assert_eq!(
        marked_point(3, 4, Vec::new())
            .with_views(|view| view.image > 0)
            .views
            .len(),
        2
    );
}
