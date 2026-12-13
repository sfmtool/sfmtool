// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour model and its calibration: the model's arithmetic and
//! validation, the calibration on synthetic tiles whose truth is known, on
//! the demo scene's photographs with a known record applied, and on
//! `seoul_bull_sculpture`.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use super::calibrate::{calibrate_from_tiles, Rendered};
use super::gains::{PointTiles, TileView};
use super::*;
use crate::camera::image::ImageU8;
use crate::camera::sampler::{test_pool, test_regions, Sampler, SamplerChoice};
use crate::camera::{PhotographCache, PhotographCacheOptions, TiledPhotograph};
use crate::geometry::RigidTransform;
use crate::numeric::splitmix64;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::observation_reading::view_tile_ellipse;
use crate::patch::reference_view::{render_view_tile, view_tile_sample_positions, ViewTile};
use crate::patch::PatchCloud;
use crate::progress::{Event, Progress};
use crate::reconstruction::data::default_demo_scene;
use crate::SfmrReconstruction;

// ---- Random numbers and truths ----

/// A uniform number in `[0, 1)`.
fn uniform(state: &mut u64) -> f64 {
    (splitmix64(state) >> 11) as f64 / (1u64 << 53) as f64
}

/// A standard normal number, by Box and Muller's transform.
fn normal(state: &mut u64) -> f64 {
    let (a, b) = (uniform(state).max(1e-300), uniform(state));
    (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()
}

/// A model with every image calibrated: exposure offsets within
/// `±exposure`, channel offsets within about `±channel` summing to zero, and
/// `vignetting` per camera.
fn random_model(
    images: usize,
    exposure: f64,
    channel: f64,
    vignetting: Vec<CameraVignetting>,
    seed: u64,
) -> ColourModel {
    let mut state = seed;
    let records = (0..images)
        .map(|_| {
            let c = [0; 3].map(|_| channel * (2.0 * uniform(&mut state) - 1.0));
            let mean = (c[0] + c[1] + c[2]) / 3.0;
            ImageColourRecord {
                exposure_offset: (exposure * (2.0 * uniform(&mut state) - 1.0)) as f32,
                channel_offsets: c.map(|c| (c - mean) as f32),
                calibrated: true,
            }
        })
        .collect();
    ColourModel::new(records, vignetting).unwrap()
}

/// One vignetting curve in the three channels, a little apart.
fn vignetting(a1: f32, a2: f32) -> CameraVignetting {
    CameraVignetting {
        coefficients_rgb: [
            [a1, a2, 0.0],
            [1.05 * a1, a2, 0.0],
            [0.95 * a1, 1.1 * a2, 0.0],
        ],
    }
}

/// What [`synthetic_tiles`] makes.
struct Synthetic {
    /// The image sets a point's views are drawn from: each point takes
    /// `views` distinct images of one set, the sets in turn.
    image_sets: Vec<Vec<u32>>,
    image_cameras: Vec<u32>,
    points: usize,
    views: usize,
    /// The standard deviation, in stops, of a gain error drawn per view and
    /// channel.
    noise_stops: f64,
    /// The share of views whose tile is another surface.
    wrong_surface_share: f64,
    seed: u64,
}

const TEXELS: usize = 64;

/// The tiles of points photographed through `truth`: each point is a random
/// texture, and each view of it is that texture multiplied by the gain of
/// the view's image at a random radius, encoded to 8 bits.
fn synthetic_tiles(truth: &ColourModel, spec: &Synthetic) -> Rendered {
    let mut state = spec.seed;
    let mut points = Vec::new();
    let texture = |state: &mut u64| -> Vec<[f64; 3]> {
        (0..TEXELS)
            .map(|_| [0; 3].map(|_| 0.04 + 0.26 * uniform(state)))
            .collect()
    };
    for point in 0..spec.points {
        let set = &spec.image_sets[point % spec.image_sets.len()];
        let surface = texture(&mut state);
        // `views` distinct images of the set, by a partial shuffle.
        let mut images = set.clone();
        for k in 0..spec.views {
            let pick = k + (uniform(&mut state) * (images.len() - k) as f64) as usize;
            images.swap(k, pick);
        }
        let views = images[..spec.views]
            .iter()
            .map(|&image| {
                let camera = spec.image_cameras[image as usize];
                let radius = uniform(&mut state) as f32;
                let r2 = radius * radius;
                let record = truth.images()[image as usize].log2_gains();
                let falloff = truth.vignetting()[camera as usize].log2_gains(radius);
                let shown = if uniform(&mut state) < spec.wrong_surface_share {
                    texture(&mut state)
                } else {
                    surface.clone()
                };
                let mut rgb = Vec::with_capacity(TEXELS * 3);
                let error = [0; 3].map(|_| spec.noise_stops * normal(&mut state));
                for texel in &shown {
                    for c in 0..3 {
                        let stops = f64::from(record[c] + falloff[c]) + error[c];
                        let stored = srgb_encode((texel[c] * stops.exp2()) as f32).round();
                        rgb.push(stored.clamp(1.0, 254.0) as u8);
                    }
                }
                TileView {
                    image,
                    camera,
                    radius_powers: [r2, r2 * r2, r2 * r2 * r2],
                    rgb,
                }
            })
            .collect();
        points.push(PointTiles {
            point: point as u32,
            texels: TEXELS,
            views,
        });
    }
    Rendered {
        points,
        common_texel_count: (spec.points * TEXELS) as u64,
        clipped_texel_count: 0,
    }
}

/// Options that run a fit to convergence, so a test compares with the truth
/// rather than with a fit stopped early.
fn converged() -> ColourCalibrationOptions {
    ColourCalibrationOptions {
        max_rounds: 20,
        tolerance_stops: 2e-4,
        ..Default::default()
    }
}

fn calibrate_tiles(
    rendered: &Rendered,
    image_cameras: &[u32],
    cameras: usize,
    options: &ColourCalibrationOptions,
) -> ColourCalibration {
    calibrate_from_tiles(rendered, image_cameras, cameras, options, &Progress::none()).unwrap()
}

/// The largest difference between the image records of two models, in
/// stops, over the calibrated images of `a`.
fn record_difference(a: &ColourModel, b: &ColourModel) -> f32 {
    a.images()
        .iter()
        .zip(b.images())
        .filter(|(a, _)| a.calibrated)
        .flat_map(|(a, b)| {
            let (a, b) = (a.log2_gains(), b.log2_gains());
            [0, 1, 2].map(|c| (a[c] - b[c]).abs())
        })
        .fold(0.0, f32::max)
}

/// The largest difference between two cameras' vignetting over the radii
/// from 0 to `tenths` tenths of the corner radius, in stops.
fn vignetting_difference(a: &CameraVignetting, b: &CameraVignetting, tenths: u8) -> f32 {
    (1..=tenths)
        .flat_map(|k| {
            let radius = 0.1 * f32::from(k);
            let (a, b) = (a.log2_gains(radius), b.log2_gains(radius));
            [0, 1, 2].map(|c| (a[c] - b[c]).abs())
        })
        .fold(0.0, f32::max)
}

// ---- The model ----

#[test]
fn the_encode_inverts_the_decode_for_every_stored_value() {
    assert_eq!(srgb_decode(0), 0.0);
    assert_eq!(srgb_decode(255), 1.0);
    for stored in 0..=255u8 {
        let back = srgb_encode(srgb_decode(stored));
        assert!(
            (back - f32::from(stored)).abs() < 0.01,
            "{stored} decodes and encodes to {back}"
        );
    }
    // Past 1 the curve goes on, so a corrected value above white keeps its
    // difference from white.
    assert!(srgb_encode(2.0) > 300.0);
    assert_eq!(srgb_encode(-0.5), 0.0);
}

#[test]
fn a_record_divides_by_its_exposure_channel_offsets_and_vignetting() {
    let model = ColourModel::new(
        vec![
            ImageColourRecord::IDENTITY,
            ImageColourRecord {
                exposure_offset: 1.0,
                channel_offsets: [0.5, -0.25, -0.25],
                calibrated: true,
            },
        ],
        vec![CameraVignetting {
            coefficients_rgb: [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
        }],
    )
    .unwrap();
    let record = model.photograph_record(1, 0, 400, 300).unwrap();
    // The centre is the middle of the photograph and a corner is at radius 1.
    assert_eq!(record.normalised_radius([200.0, 150.0]), 0.0);
    assert!((record.normalised_radius([400.0, 300.0]) - 1.0).abs() < 1e-6);
    assert!((record.normalised_radius([0.0, 0.0]) - 1.0).abs() < 1e-6);
    // At the centre the vignetting is 1: the gains are the image's.
    let centre = record.log2_gains([200.0, 150.0]);
    assert_eq!(centre, [1.5, 0.75, 0.75]);
    // Half way to the corner, r² = 1/4: −1/4, −1/16 and −1/64 stops.
    let half = record.log2_gains([300.0, 225.0]);
    for (got, want) in half
        .iter()
        .zip([1.5 - 0.25, 0.75 - 0.0625, 0.75 - 0.015_625])
    {
        assert!((got - want).abs() < 1e-6, "{got} against {want}");
    }
    // A stored value is decoded and divided by the gain.
    let common = record.to_common_linear([128, 128, 128], [200.0, 150.0]);
    let linear = srgb_decode(128);
    for (got, stops) in common.iter().zip(centre) {
        assert!((got - linear / stops.exp2()).abs() < 1e-7);
    }
    // The identity record changes nothing anywhere.
    let identity = model.photograph_record(0, 0, 400, 300).unwrap();
    assert_eq!(
        ColourModel::identity(2, 1)
            .photograph_record(0, 0, 400, 300)
            .unwrap()
            .to_common_linear([7, 100, 250], [10.0, 20.0]),
        [srgb_decode(7), srgb_decode(100), srgb_decode(250)]
    );
    assert_ne!(identity.correction_factors([0.0, 0.0]), [1.0; 3]);
    assert!(ColourModel::identity(3, 2).is_identity());
    assert!(!model.is_identity());
}

#[test]
fn invalid_parameters_and_indexes_are_errors() {
    let record = |exposure_offset: f32, channel_offsets: [f32; 3]| ImageColourRecord {
        exposure_offset,
        channel_offsets,
        calibrated: true,
    };
    assert!(matches!(
        ColourModel::new(vec![record(f32::NAN, [0.0; 3])], vec![]),
        Err(ColourModelError::NonFinite { .. })
    ));
    assert!(matches!(
        ColourModel::new(vec![record(0.0, [f32::INFINITY, 0.0, 0.0])], vec![]),
        Err(ColourModelError::NonFinite { .. })
    ));
    assert_eq!(
        ColourModel::new(
            vec![record(0.0, [0.0; 3]), record(0.0, [0.1, 0.1, 0.0])],
            vec![]
        ),
        Err(ColourModelError::ChannelOffsetSum { image: 1, sum: 0.2 })
    );
    let mut falloff = CameraVignetting::default();
    falloff.coefficients_rgb[2][1] = f32::NAN;
    assert!(matches!(
        ColourModel::new(vec![], vec![falloff]),
        Err(ColourModelError::NonFinite { .. })
    ));

    let mut model = ColourModel::identity(3, 1);
    assert_eq!(
        model.recentre(&[0, 0]),
        Err(ColourModelError::ConnectedSets { sets: 2, images: 3 })
    );
    assert_eq!(
        model.recentring_residual(&[0; 4]),
        Err(ColourModelError::ConnectedSets { sets: 4, images: 3 })
    );
    assert_eq!(
        model.photograph_record(3, 0, 10, 10),
        Err(ColourModelError::ImageOutOfRange {
            image: 3,
            images: 3
        })
    );
    assert_eq!(
        model.photograph_record(0, 1, 10, 10),
        Err(ColourModelError::CameraOutOfRange {
            camera: 1,
            cameras: 1
        })
    );
    assert_eq!(
        model.photograph_record(0, 0, 0, 10),
        Err(ColourModelError::ImageSize {
            width: 0,
            height: 10
        })
    );
}

#[test]
fn recentring_zeroes_each_set_and_keeps_every_comparison_within_a_set() {
    // Offsets that are neither centred over the sets nor summing to zero in
    // an image, built without `new`, as a fit's increment leaves them.
    let mut model = ColourModel::identity(5, 0);
    for (i, record) in model.images.iter_mut().enumerate() {
        record.exposure_offset = 0.3 * i as f32 + 0.2;
        record.channel_offsets = [0.1 * i as f32, -0.05, 0.07 * (i * i) as f32];
        record.calibrated = i != 4;
    }
    let before = model.clone();
    let sets = [0, 1, 0, 1, 1];
    assert!(model.recentring_residual(&sets).unwrap() > 0.1);
    model.recentre(&sets).unwrap();
    assert!(model.recentring_residual(&sets).unwrap() < 1e-6);
    // The image that is not calibrated is left as it was.
    assert_eq!(model.images[4], before.images[4]);
    // Within a set, the difference between two images' gains is unchanged:
    // the recentring moved every image of the set by one constant per
    // channel.
    for (a, b) in [(0, 2), (1, 3)] {
        let was =
            [0, 1, 2].map(|c| before.images[a].log2_gains()[c] - before.images[b].log2_gains()[c]);
        let is =
            [0, 1, 2].map(|c| model.images[a].log2_gains()[c] - model.images[b].log2_gains()[c]);
        for c in 0..3 {
            assert!((was[c] - is[c]).abs() < 1e-6, "{was:?} became {is:?}");
        }
    }
    // A model made by `new` from the recentred records is accepted: each
    // calibrated
    // image's offsets sum to zero.
    ColourModel::new(model.images[..4].to_vec(), vec![]).unwrap();
}

// ---- The calibration on synthetic tiles ----

#[test]
fn the_calibration_recovers_a_known_model_up_to_the_gauge() {
    let image_cameras: Vec<u32> = (0..12).map(|i| u32::from(i >= 8)).collect();
    let truth = random_model(
        12,
        0.7,
        0.15,
        vec![vignetting(-0.5, -0.15), CameraVignetting::default()],
        11,
    );
    let spec = |noise_stops: f64| Synthetic {
        image_sets: vec![(0..12).collect()],
        image_cameras: image_cameras.clone(),
        points: 400,
        views: 5,
        noise_stops,
        wrong_surface_share: 0.0,
        seed: 5,
    };
    let exact = calibrate_tiles(
        &synthetic_tiles(&truth, &spec(0.0)),
        &image_cameras,
        2,
        &converged(),
    );
    assert_eq!(exact.state, ColourCalibrationState::Calibrated);
    assert_eq!(exact.image_connected_sets, vec![0; 12]);
    assert_eq!((exact.point_count, exact.observation_count), (400, 2000));
    assert_eq!(exact.image_observation_counts.iter().sum::<u32>(), 2000);
    assert!(exact.model.images().iter().all(|r| r.calibrated));
    assert!(
        exact
            .model
            .recentring_residual(&exact.image_connected_sets)
            .unwrap()
            < 1e-5
    );
    // The truth in the calibration's gauge.
    let mut centred = truth.clone();
    centred.recentre(&exact.image_connected_sets).unwrap();
    let records = record_difference(&centred, &exact.model);
    assert!(records < 0.01, "records differ by {records} stops");
    let falloff = vignetting_difference(&centred.vignetting()[0], &exact.model.vignetting()[0], 10);
    assert!(falloff < 0.02, "vignetting differs by {falloff} stops");
    // The camera with no falloff has none fitted to speak of, kept or not.
    let none = vignetting_difference(
        &CameraVignetting::default(),
        &exact.model.vignetting()[1],
        10,
    );
    assert!(
        none < 0.02,
        "a flat camera was fitted {none} stops of falloff"
    );
    // Only 8-bit rounding is left, where the gains spread by tenths of a
    // stop before.
    for c in 0..3 {
        assert!(exact.held_out_leftover_stops_rgb[c] < 0.01, "{exact:?}");
        assert!(exact.uncorrected_spread_stops_rgb[c] > 0.2, "{exact:?}");
    }

    // With a gain error of 0.05 stops per view and channel, the held-out
    // leftover is near it. A view's gain is read against the median of the
    // point's four other views, whose own errors add about a fifth to its
    // spread, so the leftover is a little above the error injected.
    let noisy = calibrate_tiles(
        &synthetic_tiles(&truth, &spec(0.05)),
        &image_cameras,
        2,
        &converged(),
    );
    for c in 0..3 {
        let leftover = noisy.held_out_leftover_stops_rgb[c];
        assert!((0.045..0.075).contains(&leftover), "leftover {leftover}");
    }
    // The errors are independent between channels, so a third of their
    // variance is common and two thirds chromatic.
    let (common, chromatic) = (
        noisy.held_out_leftover_common_stops,
        noisy.held_out_leftover_chromatic_stops,
    );
    assert!((0.025..0.045).contains(&common), "common {common}");
    assert!((0.035..0.06).contains(&chromatic), "chromatic {chromatic}");
    let records = record_difference(&centred, &noisy.model);
    assert!(
        records < 0.03,
        "records differ by {records} stops under noise"
    );
}

#[test]
fn each_connected_set_is_recentred_and_an_image_with_too_few_observations_is_not_calibrated() {
    // Images 0 to 5 and 6 to 11 share no point. Image 12 is observed by one
    // point only, and image 13 by none.
    let image_cameras = vec![0u32; 14];
    let mut truth = random_model(14, 0.6, 0.1, vec![CameraVignetting::default()], 3);
    let spec = Synthetic {
        image_sets: vec![(0..6).collect(), (6..12).collect()],
        image_cameras: image_cameras.clone(),
        points: 300,
        views: 4,
        noise_stops: 0.02,
        wrong_surface_share: 0.0,
        seed: 9,
    };
    let mut rendered = synthetic_tiles(&truth, &spec);
    // One view of the first point, which is of the first set, is of image 12.
    let lone = Synthetic {
        image_sets: vec![vec![12, 0, 1, 2]],
        points: 1,
        seed: 21,
        ..spec
    };
    let mut extra = synthetic_tiles(&truth, &lone).points.remove(0);
    extra.views.sort_by_key(|view| view.image);
    extra.point = 300;
    rendered.points.push(extra);

    let calibration = calibrate_tiles(&rendered, &image_cameras, 1, &converged());
    let mut sets = vec![0u32; 6];
    sets.extend([1; 6]);
    sets.extend([0, 2]);
    assert_eq!(calibration.image_connected_sets, sets);
    assert_eq!(calibration.image_observation_counts[12], 1);
    assert_eq!(calibration.image_observation_counts[13], 0);
    assert_eq!(calibration.state, ColourCalibrationState::Calibrated);
    let images = calibration.model.images();
    assert!(images[..12].iter().all(|r| r.calibrated));
    assert_eq!(images[12], ImageColourRecord::IDENTITY);
    assert_eq!(images[13], ImageColourRecord::IDENTITY);
    // Each set's means are zero on their own.
    for set in [0..6, 6..12] {
        let mean: f32 = images[set.clone()]
            .iter()
            .map(|r| r.exposure_offset)
            .sum::<f32>()
            / 6.0;
        assert!(mean.abs() < 1e-5, "set {set:?} has mean exposure {mean}");
        for c in 0..3 {
            let mean: f32 = images[set.clone()]
                .iter()
                .map(|r| r.channel_offsets[c])
                .sum::<f32>()
                / 6.0;
            assert!(mean.abs() < 1e-5, "set {set:?} has mean offset {mean}");
        }
    }
    // The truth recentred over the same sets, with the two images the
    // calibration left out not counted, is what was recovered.
    truth.images[12].calibrated = false;
    truth.images[13].calibrated = false;
    truth.recentre(&sets).unwrap();
    let difference = record_difference(&truth, &calibration.model);
    assert!(difference < 0.02, "records differ by {difference} stops");
}

#[test]
fn views_of_another_surface_move_the_records_by_under_a_twentieth_of_a_stop() {
    let image_cameras = vec![0u32; 10];
    let truth = random_model(10, 0.6, 0.1, vec![CameraVignetting::default()], 17);
    let spec = |wrong_surface_share: f64| Synthetic {
        image_sets: vec![(0..10).collect()],
        image_cameras: image_cameras.clone(),
        points: 400,
        views: 6,
        noise_stops: 0.02,
        wrong_surface_share,
        seed: 2,
    };
    let clean = calibrate_tiles(
        &synthetic_tiles(&truth, &spec(0.0)),
        &image_cameras,
        1,
        &converged(),
    );
    // One view in seven shows a texture unrelated to its point's.
    let spoiled = calibrate_tiles(
        &synthetic_tiles(&truth, &spec(1.0 / 7.0)),
        &image_cameras,
        1,
        &converged(),
    );
    assert!(spoiled.model.images().iter().all(|r| r.calibrated));
    let mut centred = truth.clone();
    centred.recentre(&spoiled.image_connected_sets).unwrap();
    let from_truth = record_difference(&centred, &spoiled.model);
    assert!(
        from_truth < 0.05,
        "records are {from_truth} stops from the truth"
    );
    let from_clean = record_difference(&clean.model, &spoiled.model);
    assert!(from_clean < 0.05, "records moved by {from_clean} stops");
    // The wrong views are in the held-out gains too, and the leftover, a
    // robust spread, stays near that of the clean tiles.
    for c in 0..3 {
        let (a, b) = (
            clean.held_out_leftover_stops_rgb[c],
            spoiled.held_out_leftover_stops_rgb[c],
        );
        assert!(b < 2.0 * a, "leftover {a} became {b}");
    }
}

#[test]
fn too_little_data_is_not_calibrated_and_not_an_error() {
    let options = ColourCalibrationOptions::default();
    // No point at all.
    let none = calibrate_tiles(&Rendered::default(), &[0, 0, 0], 1, &options);
    assert_eq!(none.state, ColourCalibrationState::NotCalibrated);
    assert_eq!(none.state.name(), "not_calibrated");
    assert!(none.model.is_identity());
    assert_eq!(none.image_connected_sets, vec![0, 1, 2]);
    assert!(none.held_out_leftover_stops_rgb.iter().all(|v| v.is_nan()));
    assert_eq!(
        (none.point_count, none.observation_count, none.rounds),
        (0, 0, 0)
    );
    // One image.
    let truth = ColourModel::identity(1, 1);
    let spec = Synthetic {
        image_sets: vec![vec![0]],
        image_cameras: vec![0],
        points: 10,
        views: 1,
        noise_stops: 0.0,
        wrong_surface_share: 0.0,
        seed: 1,
    };
    let one = calibrate_tiles(&synthetic_tiles(&truth, &spec), &[0], 1, &options);
    assert_eq!(one.state, ColourCalibrationState::NotCalibrated);
    assert!(one.model.is_identity());
    // One usable point: nothing to hold out.
    let truth = random_model(4, 0.5, 0.1, vec![CameraVignetting::default()], 4);
    let spec = Synthetic {
        image_sets: vec![(0..4).collect()],
        image_cameras: vec![0; 4],
        points: 1,
        views: 4,
        ..spec
    };
    let single = calibrate_tiles(&synthetic_tiles(&truth, &spec), &[0; 4], 1, &options);
    assert_eq!(single.state, ColourCalibrationState::NotCalibrated);
    assert!(single.model.is_identity());
    assert_eq!(single.point_count, 1);
}

// ---- The calibration on photographs ----

/// The demo scene's reconstruction, built once.
fn demo_recon() -> &'static SfmrReconstruction {
    static RECON: OnceLock<SfmrReconstruction> = OnceLock::new();
    RECON.get_or_init(|| {
        default_demo_scene()
            .reconstruction(&Progress::none())
            .unwrap()
    })
}

/// A reconstruction's cameras and poses with photographs for them, to make
/// views of.
struct Photographs {
    cameras: Vec<crate::camera::CameraIntrinsics>,
    poses: Vec<RigidTransform>,
    sources: Vec<TiledPhotograph>,
}

impl Photographs {
    fn new(recon: &SfmrReconstruction, sources: Vec<TiledPhotograph>) -> Self {
        Self {
            cameras: recon
                .image_set
                .all_image_intrinsics()
                .into_iter()
                .map(std::borrow::Cow::into_owned)
                .collect(),
            poses: recon
                .image_set
                .images
                .iter()
                .map(|image| {
                    let (q, t) = (image.quaternion_wxyz, image.translation_xyz);
                    RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
                })
                .collect(),
            sources,
        }
    }

    fn views(&self) -> Vec<Option<ProjectedImage<'_>>> {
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

/// The demo scene's photographs as cameras with the records of `truth`
/// would have taken them: each pixel decoded, multiplied by its image's gain
/// at the pixel, and encoded again, clipping at 255.
fn demo_photographs_through(truth: &ColourModel) -> Vec<TiledPhotograph> {
    default_demo_scene()
        .photographs()
        .iter()
        .enumerate()
        .map(|(i, photograph)| {
            let (w, h) = (photograph.width(), photograph.height());
            let record = truth.photograph_record(i, 0, w, h).unwrap();
            let mut data = photograph.data().to_vec();
            for (k, pixel) in data.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                let position = [(k as u32 % w) as f32 + 0.5, (k as u32 / w) as f32 + 0.5];
                let stops = record.log2_gains(position);
                for c in 0..3 {
                    let stored = srgb_encode(srgb_decode(pixel[c]) * stops[c].exp2());
                    pixel[c] = stored.round().clamp(0.0, 255.0) as u8;
                }
            }
            TiledPhotograph::from_image(ImageU8::new(w, h, 3, data).unwrap())
        })
        .collect()
}

fn calibrate_demo(
    truth: &ColourModel,
    progress: &Progress<'_>,
) -> Result<ColourCalibration, ColourCalibrationError> {
    let recon = demo_recon();
    let photographs = Photographs::new(recon, demo_photographs_through(truth));
    calibrate_colour_model_at_views(
        recon,
        &photographs.views(),
        test_pool(),
        &converged(),
        progress,
    )
}

/// Five records for the demo scene's five images, and falloff for its one
/// camera.
fn demo_truth(brightest: f32) -> ColourModel {
    let record = |exposure_offset: f32, channel_offsets: [f32; 3]| ImageColourRecord {
        exposure_offset,
        channel_offsets,
        calibrated: true,
    };
    ColourModel::new(
        vec![
            record(brightest, [0.0; 3]),
            record(-0.4, [0.1, 0.0, -0.1]),
            record(0.1, [-0.06, 0.12, -0.06]),
            record(-0.25, [0.0; 3]),
            record(0.3, [0.05, -0.1, 0.05]),
        ],
        vec![vignetting(-0.45, -0.1)],
    )
    .unwrap()
}

#[test]
fn the_calibration_recovers_a_record_applied_to_the_demo_photographs() {
    let truth = demo_truth(0.35);
    let calibration = calibrate_demo(&truth, &Progress::none()).unwrap();
    assert_eq!(calibration.state, ColourCalibrationState::Calibrated);
    assert_eq!(calibration.image_connected_sets, vec![0; 5]);
    assert!(calibration.point_count > 100, "{}", calibration.point_count);
    assert!(calibration.model.images().iter().all(|r| r.calibrated));
    let mut centred = truth.clone();
    centred.recentre(&calibration.image_connected_sets).unwrap();
    let records = record_difference(&centred, &calibration.model);
    assert!(records < 0.03, "records differ by {records} stops");
    // The scene's points lie within eight tenths of the corner radius, and
    // past the observations the curve is an extrapolation.
    let falloff = vignetting_difference(
        &centred.vignetting()[0],
        &calibration.model.vignetting()[0],
        8,
    );
    assert!(falloff < 0.03, "vignetting differs by {falloff} stops");
    // The scene's surfaces are diffuse and its poses exact, so what is left
    // is resampling and JPEG noise, far under the spread before the fit.
    for c in 0..3 {
        let (left, before) = (
            calibration.held_out_leftover_stops_rgb[c],
            calibration.uncorrected_spread_stops_rgb[c],
        );
        assert!(left < 0.04 && before > 3.0 * left, "{left} from {before}");
    }
}

#[test]
fn clipped_samples_are_left_out_of_the_fit_and_counted() {
    // Image 0 is 2.6 stops brighter than the common space, which blows a
    // third of the texels its views share with others out to 255. A gain
    // read with the blown-out texels in would come out low, more in the
    // channel that clips most: fitted with them, image 0's red gain is 0.07
    // stops off. With them left out the record is recovered.
    let truth = demo_truth(2.6);
    let calibration = calibrate_demo(&truth, &Progress::none()).unwrap();
    let mild = calibrate_demo(&demo_truth(0.35), &Progress::none()).unwrap();
    assert!(
        mild.clipped_texel_count < 100,
        "{}",
        mild.clipped_texel_count
    );
    assert_eq!(calibration.common_texel_count, mild.common_texel_count);
    let share = calibration.clipped_texel_count as f64 / calibration.common_texel_count as f64;
    assert!((0.2..0.5).contains(&share), "{share} of the texels clipped");
    // Points left with too few texels are not used.
    assert!(calibration.point_count < mild.point_count);
    let mut centred = truth.clone();
    centred.recentre(&calibration.image_connected_sets).unwrap();
    assert!(calibration.model.images()[0].calibrated);
    let difference = record_difference(&centred, &calibration.model);
    assert!(difference < 0.03, "records differ by {difference} stops");
}

#[test]
fn the_calibration_reports_its_phases_and_counts_in_order_and_stops_when_cancelled() {
    let events = std::sync::Mutex::new(Vec::<String>::new());
    let counts = std::sync::Mutex::new(Vec::<(String, u64)>::new());
    let flag = AtomicBool::new(false);
    let cancel_at_fit = AtomicBool::new(false);
    let sink = |event: Event<'_>| match event {
        Event::Enter { phase, .. } => {
            events.lock().unwrap().push(phase.to_owned());
            if phase == "fit colour model" && cancel_at_fit.load(Ordering::Relaxed) {
                flag.store(true, Ordering::Relaxed);
            }
        }
        Event::Count { done, unit, .. } => counts.lock().unwrap().push((unit.to_owned(), done)),
        _ => {}
    };
    let progress = Progress::to(&sink).cancelled_by(&flag);
    let truth = demo_truth(0.35);
    calibrate_demo(&truth, &progress).unwrap();
    {
        let events = events.lock().unwrap();
        let render = events.iter().position(|e| e == "render tiles").unwrap();
        let fit = events.iter().position(|e| e == "fit colour model").unwrap();
        assert!(render < fit, "{events:?}");
        let counts = counts.lock().unwrap();
        for unit in ["points", "fits"] {
            let of_unit: Vec<u64> = counts.iter().filter(|c| c.0 == unit).map(|c| c.1).collect();
            assert!(of_unit.len() >= 2, "{unit}: {of_unit:?}");
            assert!(
                of_unit.windows(2).all(|w| w[0] < w[1]),
                "{unit}: {of_unit:?}"
            );
        }
        assert_eq!(counts.iter().rfind(|c| c.0 == "fits").unwrap().1, 7);
    }
    // Cancelled when the fit begins: the render is done and no fit runs to
    // its end.
    counts.lock().unwrap().clear();
    cancel_at_fit.store(true, Ordering::Relaxed);
    assert_eq!(
        calibrate_demo(&truth, &progress),
        Err(ColourCalibrationError::Cancelled)
    );
    assert!(counts.lock().unwrap().iter().all(|c| c.0 != "fits"));
    // Cancelled before it starts: nothing is rendered.
    counts.lock().unwrap().clear();
    assert_eq!(
        calibrate_demo(&truth, &progress),
        Err(ColourCalibrationError::Cancelled)
    );
    assert!(counts.lock().unwrap().is_empty());
}

#[test]
fn invalid_options_and_views_are_errors() {
    let recon = demo_recon();
    let photographs = Photographs::new(recon, default_demo_scene().tiled_photographs());
    let views = photographs.views();
    let run = |options: ColourCalibrationOptions, views: &[Option<ProjectedImage<'_>>]| {
        calibrate_colour_model_at_views(recon, views, test_pool(), &options, &Progress::none())
    };
    let default = ColourCalibrationOptions::default();
    for options in [
        ColourCalibrationOptions {
            min_observations: 1,
            ..default
        },
        ColourCalibrationOptions {
            min_texels: 0,
            ..default
        },
        ColourCalibrationOptions {
            trim_share: 0.0,
            ..default
        },
        ColourCalibrationOptions {
            trim_share: 1.5,
            ..default
        },
        ColourCalibrationOptions {
            trim_share: f32::NAN,
            ..default
        },
        ColourCalibrationOptions {
            max_rounds: 0,
            ..default
        },
        ColourCalibrationOptions {
            tolerance_stops: -1.0,
            ..default
        },
        ColourCalibrationOptions {
            tolerance_stops: f32::NAN,
            ..default
        },
    ] {
        assert!(
            matches!(
                run(options, &views),
                Err(ColourCalibrationError::Options(_))
            ),
            "{options:?}"
        );
    }
    assert_eq!(
        run(default, &views[..4]),
        Err(ColourCalibrationError::ViewCount {
            views: 4,
            images: 5
        })
    );
    // No photograph to hand is too little data, not an error.
    let none: Vec<Option<ProjectedImage<'_>>> = vec![None; 5];
    let calibration = run(default, &none).unwrap();
    assert_eq!(calibration.state, ColourCalibrationState::NotCalibrated);
    assert_eq!(calibration.point_count, 0);
    // A tile's positions must be one per sample.
    let cloud = PatchCloud::from_stored_patch_frames(recon)
        .unwrap()
        .unwrap();
    let view = views[0].as_ref().unwrap();
    let tile = render_view_tile(
        &cloud.patches[0],
        view,
        &mut test_regions(view.source),
        None,
        8,
        SamplerChoice::per_view(),
        &Progress::none(),
    )
    .unwrap();
    let record = ColourModel::identity(5, 1)
        .photograph_record(0, 0, 640, 480)
        .unwrap();
    assert_eq!(
        tile_in_common_colour(&tile, &[None; 63], &record),
        Err(ColourModelError::SamplePositions {
            positions: 63,
            samples: 64
        })
    );
    // A tile a caller built with flags for another number of samples is
    // refused, not indexed.
    let mut short = tile.clone();
    short.valid.pop();
    assert_eq!(
        tile_in_common_colour(&short, &[None; 64], &record),
        Err(ColourModelError::TileShape {
            shape: [8, 8, 3],
            valid: 63
        })
    );
}

/// A point of the demo scene that image `image` observes, with its
/// keypoint there.
fn demo_observation(image: u32) -> (usize, [f64; 2]) {
    let recon = demo_recon();
    let set = &recon.point_set;
    let keypoints = recon.keypoints_xy().unwrap();
    let j = set
        .tracks
        .iter()
        .position(|t| t.image_index == image)
        .unwrap();
    (
        set.tracks[j].point_index as usize,
        [f64::from(keypoints[[j, 0]]), f64::from(keypoints[[j, 1]])],
    )
}

#[test]
fn a_tile_through_the_identity_model_is_the_tile_and_reads_the_same() {
    let recon = demo_recon();
    let scene = default_demo_scene();
    let photographs = Photographs::new(recon, scene.tiled_photographs());
    let views = photographs.views();
    let view = views[2].as_ref().unwrap();
    let (point, keypoint) = demo_observation(2);
    let cloud = PatchCloud::from_stored_patch_frames(recon)
        .unwrap()
        .unwrap();
    let patch = &cloud.patches[point];
    let render = |sampler: SamplerChoice| {
        render_view_tile(
            patch,
            view,
            &mut test_regions(view.source),
            Some(keypoint),
            24,
            sampler,
            &Progress::none(),
        )
        .unwrap()
    };
    let tile = render(SamplerChoice::per_view());
    let reading = view_tile_ellipse(&tile);
    let positions = view_tile_sample_positions(patch, None, view, Some(keypoint), 24);
    assert_eq!(positions.len(), 24 * 24);
    assert!(
        tile.valid.iter().all(|&v| v),
        "the patch is inside its photograph"
    );

    // Through the identity model, re-encoded and rounded, every byte of the
    // tile comes back, so the reading taken on it is the reading of the tile
    // as rendered.
    let identity = ColourModel::identity(5, 1)
        .photograph_record(2, 0, 640, 480)
        .unwrap();
    let common = tile_in_common_colour(&tile, &positions, &identity).unwrap();
    assert_eq!(common.valid, tile.valid);
    let encoded = common.encoded_rgb();
    let back = ViewTile {
        samples: encoded.mapv(|v| v.round() as u8),
        ..tile.clone()
    };
    assert_eq!(back, tile);
    assert_eq!(view_tile_ellipse(&back), reading);
    // Rendering and mapping the tile left the tile itself as it was.
    assert_eq!(render(SamplerChoice::per_view()), tile);

    // A record that is not the identity changes the common-space values and
    // not the tile: one stop brighter halves every linear value.
    let brighter = ColourModel::new(
        vec![
            ImageColourRecord {
                exposure_offset: 1.0,
                channel_offsets: [0.0; 3],
                calibrated: true
            };
            5
        ],
        vec![CameraVignetting::default()],
    )
    .unwrap()
    .photograph_record(2, 0, 640, 480)
    .unwrap();
    let halved = tile_in_common_colour(&tile, &positions, &brighter).unwrap();
    for (half, whole) in halved.linear_rgb.iter().zip(&common.linear_rgb) {
        assert!((half - 0.5 * whole).abs() < 1e-7);
    }

    // The positions are where the render reads the photograph: a bilinear
    // read of the photograph at each one is the bilinear tile's sample.
    let bilinear = render(SamplerChoice::Fixed(Sampler::Bilinear));
    let photograph = &scene.photographs()[2];
    let (w, h) = (photograph.width() as usize, photograph.height() as usize);
    let pixel = |x: usize, y: usize, c: usize| f32::from(photograph.data()[(y * w + x) * 3 + c]);
    let mut worst = 0.0_f32;
    for (k, position) in positions.iter().enumerate() {
        let [x, y] = position.unwrap();
        // A pixel's centre is at its index plus one half.
        let (fx, fy) = (x - 0.5, y - 0.5);
        let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
        assert!(x0 + 1 < w && y0 + 1 < h);
        let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
        for c in 0..3 {
            let read = (1.0 - ty) * ((1.0 - tx) * pixel(x0, y0, c) + tx * pixel(x0 + 1, y0, c))
                + ty * ((1.0 - tx) * pixel(x0, y0 + 1, c) + tx * pixel(x0 + 1, y0 + 1, c));
            worst = worst.max((read - f32::from(bilinear.samples[[k / 24, k % 24, c]])).abs());
        }
    }
    assert!(
        worst <= 1.0,
        "a sample is {worst} grey levels from its position's read"
    );
}

/// A copy of `seoul_bull_sculpture`'s photographs, workspace marker and
/// first ground truth in a temporary directory.
fn seoul_bull_copy() -> (tempfile::TempDir, SfmrReconstruction) {
    let source = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../test-data/images/seoul_bull_sculpture");
    let dir = tempfile::TempDir::new().unwrap();
    let name = "seoul_bull_sculpture_ground_truth_v01.sfmr";
    for entry in std::fs::read_dir(&source).unwrap() {
        let path = entry.unwrap().path();
        let file = path.file_name().unwrap().to_str().unwrap().to_owned();
        if file.ends_with(".jpg") || file == ".sfm-workspace.json" || file == name {
            std::fs::copy(&path, dir.path().join(&file)).unwrap();
        }
    }
    let recon = SfmrReconstruction::load(&dir.path().join(name), &Progress::none()).unwrap();
    (dir, recon)
}

#[test]
fn the_calibration_of_seoul_bull_is_recentred_and_leaves_about_a_tenth_of_a_stop() {
    let (_dir, recon) = seoul_bull_copy();
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    let calibration = calibrate_colour_model(
        &recon,
        &cache,
        test_pool(),
        &ColourCalibrationOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(calibration.state, ColourCalibrationState::Calibrated);
    assert_eq!(calibration.image_connected_sets, vec![0; 17]);
    // An image whose record is too close to the identity to lower its
    // held-out residuals is left at the identity; at most two of the
    // seventeen are.
    let kept = calibration
        .model
        .images()
        .iter()
        .filter(|r| r.calibrated)
        .count();
    assert!(kept >= 15, "{kept} images calibrated");
    // The fit stops on its tolerance, before the cap on its rounds.
    assert!(calibration.rounds < 6, "{} rounds", calibration.rounds);
    assert!(calibration.point_count > 200, "{}", calibration.point_count);
    assert!(
        calibration.observation_count > 1000,
        "{}",
        calibration.observation_count
    );
    assert!(calibration.clipped_texel_count > 0);
    assert!(
        calibration
            .model
            .recentring_residual(&calibration.image_connected_sets)
            .unwrap()
            < 1e-5
    );
    // The photographs' exposures differ by about a stop from the darkest to
    // the brightest.
    let exposures: Vec<f32> = calibration
        .model
        .images()
        .iter()
        .map(|r| r.exposure_offset)
        .collect();
    let (low, high) = exposures
        .iter()
        .fold((f32::MAX, f32::MIN), |(lo, hi), &e| (lo.min(e), hi.max(e)));
    assert!(
        (-0.8..-0.2).contains(&low) && (0.3..1.0).contains(&high),
        "{exposures:?}"
    );
    // The model explains most of the gains' spread, and what it leaves is
    // mostly common to the channels.
    for c in 0..3 {
        let (left, before) = (
            calibration.held_out_leftover_stops_rgb[c],
            calibration.uncorrected_spread_stops_rgb[c],
        );
        assert!((0.05..0.13).contains(&left), "leftover {left}");
        assert!(left < 0.75 * before, "leftover {left} from {before}");
    }
    assert!(
        calibration.held_out_leftover_chromatic_stops < calibration.held_out_leftover_common_stops,
        "{calibration:?}"
    );
}
