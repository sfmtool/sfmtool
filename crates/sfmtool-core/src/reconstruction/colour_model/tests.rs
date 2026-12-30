// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour model and its calibration: the model's arithmetic and
//! validation, the calibration on synthetic tiles whose truth is known, on
//! the demo scene's photographs with a known record applied, and on
//! `seoul_bull_sculpture`; then the same for the calibration of the images
//! a model holds as not calibrated.

mod direction_terms;
mod keep_rule;
mod left_out;
mod operations;
mod own_texels;
mod response;
mod stored;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use rayon::prelude::*;

use super::calibrate::{calibrate_from_tiles, Rendered, ResponseTerm};
use super::calibrate_images::{calibrate_images_from_tiles, split_views, Referenced};
use super::fit::{fit_increment, huber_location, FitRow, FitTerms};
use super::gains::{
    read_gains_against_references, GainScratch, PointTiles, ReferencedPoint, ResponseTables,
    TileView, UncalibratedView,
};
use super::*;
use crate::camera::image::{Gamma, ImageU8};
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
use crate::{PatchSurfaceColumns, SfmrReconstruction};

// ---- Random numbers and truths ----

/// A model of `images` and `vignetting` in which every camera has the
/// identity response: [`ColourModel::new`] with no response term.
pub(super) fn without_response(
    images: Vec<ImageColourRecord>,
    vignetting: Vec<CameraVignetting>,
) -> Result<ColourModel, ColourModelError> {
    let response = vec![CameraResponse::default(); vignetting.len()];
    ColourModel::new(images, vignetting, response)
}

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
    without_response(records, vignetting).unwrap()
}

/// One vignetting curve in the three channels, a little apart, covered out
/// to the corner.
fn vignetting(a1: f32, a2: f32) -> CameraVignetting {
    CameraVignetting {
        coefficients_rgb: [
            [a1, a2, 0.0],
            [1.05 * a1, a2, 0.0],
            [0.95 * a1, 1.1 * a2, 0.0],
        ],
        covered_radius: 1.0,
    }
}

/// What [`synthetic_tiles`] makes.
#[derive(Clone)]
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
    /// The share of the views of images 0, 1 and 2 whose tile is another
    /// surface, one stop brighter than the point's. Only some images have
    /// such views, and all of them err the same way, so a fit that does not
    /// bound them puts the error into those images' records; spread evenly
    /// over every image it would move only the gauge.
    wrong_surface_share: f64,
    /// The views' radii are uniform from 0 to this.
    max_radius: f32,
    seed: u64,
}

/// The texels of a synthetic tile: a few more than the fewest a view is used
/// with. What a tile says of a view is one gain, which these determine to
/// well under the error the tests give a view, and a calibration's time is in
/// proportion to them.
const TEXELS: usize = 24;

/// The texels whose light is drawn for each texture, of which a tile holds the
/// first: with a fixed number of draws, the images, radii and errors of the
/// views do not depend on how many texels a test asks for.
const DRAWN_TEXELS: usize = 64;

/// The tiles of points photographed through `truth`: each point is a random
/// texture, and each view of it is that texture multiplied by the gain of
/// the view's image at a random radius, encoded to 8 bits.
fn synthetic_tiles(truth: &ColourModel, spec: &Synthetic) -> Rendered {
    synthetic_tiles_of_brightness(truth, spec, 1.0)
}

/// [`synthetic_tiles`] with every texture `brightness` times as bright, each
/// view encoded through the response of its camera in `truth`. At `1` the
/// textures store values up to about 150 before any gain, under the level a
/// response starts at.
fn synthetic_tiles_of_brightness(
    truth: &ColourModel,
    spec: &Synthetic,
    brightness: f64,
) -> Rendered {
    synthetic_tiles_of_texels(truth, spec, brightness, TEXELS)
}

/// [`synthetic_tiles_of_brightness`] with tiles of `texels` texels, no more
/// than [`DRAWN_TEXELS`].
fn synthetic_tiles_of_texels(
    truth: &ColourModel,
    spec: &Synthetic,
    brightness: f64,
    texels: usize,
) -> Rendered {
    assert!(texels <= DRAWN_TEXELS);
    let curves: Vec<ResponseCurve> = truth.response().iter().map(|r| r.curve()).collect();
    let mut state = spec.seed;
    let mut points = Vec::new();
    let texture = |state: &mut u64| -> Vec<[f64; 3]> {
        let mut drawn: Vec<[f64; 3]> = (0..DRAWN_TEXELS)
            .map(|_| [0; 3].map(|_| brightness * (0.04 + 0.26 * uniform(state))))
            .collect();
        drawn.truncate(texels);
        drawn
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
                let radius = spec.max_radius * uniform(&mut state) as f32;
                let r2 = radius * radius;
                let record = truth.images()[image as usize].log2_gains();
                let falloff = truth.vignetting()[camera as usize].log2_gains(radius);
                let draw = uniform(&mut state);
                let shown = if image < 3 && draw < spec.wrong_surface_share {
                    let mut other = texture(&mut state);
                    for value in other.iter_mut().flatten() {
                        *value *= 2.0;
                    }
                    other
                } else {
                    surface.clone()
                };
                let mut rgb = Vec::with_capacity(texels * 3);
                let error = [0; 3].map(|_| spec.noise_stops * normal(&mut state));
                for texel in &shown {
                    let light = [0, 1, 2].map(|c| {
                        let stops = f64::from(record[c] + falloff[c]) + error[c];
                        (texel[c] * stops.exp2()) as f32
                    });
                    for stored in curves[camera as usize].encode(light) {
                        rgb.push(stored.round().clamp(1.0, 254.0) as u8);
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
            directions: None,
            point: point as u32,
            texels,
            views,
            own: Vec::new(),
        });
    }
    Rendered {
        points,
        common_texel_count: (spec.points * texels) as u64,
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
    calibrate_from_tiles(
        rendered,
        image_cameras,
        cameras,
        options,
        ResponseTerm::Fitted,
        &Progress::none(),
    )
    .unwrap()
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
    let model = without_response(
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
            covered_radius: 1.0,
        }],
    )
    .unwrap();
    let record = model.photograph_record(1, 0, 400, 300).unwrap();
    // The centre is the middle of the photograph and a corner is at radius 1.
    assert_eq!(record.normalised_radius([200.0, 150.0]), 0.0);
    assert!((record.normalised_radius([400.0, 300.0]) - 1.0).abs() < 1e-6);
    assert!((record.normalised_radius([0.0, 0.0]) - 1.0).abs() < 1e-6);
    // At the centre the vignetting is 1: the gains are the image's.
    let centre = record.log2_gains([200.0, 150.0], 200.0);
    assert_eq!(centre, [1.5, 0.75, 0.75]);
    // Half way to the corner, r² = 1/4: −1/4, −1/16 and −1/64 stops.
    let half = record.log2_gains([300.0, 225.0], 200.0);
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
    assert_ne!(identity.correction_factors([0.0, 0.0], 0.0), [1.0; 3]);
    assert!(ColourModel::identity(3, 2).is_identity());
    assert!(!model.is_identity());
}

#[test]
fn past_its_covered_radius_a_vignetting_curve_keeps_its_value_there() {
    let coefficients_rgb = [[-0.5, -0.2, 0.3], [1.4, -4.9, 4.9], [0.0, 0.0, -1.0]];
    let curve = CameraVignetting {
        coefficients_rgb,
        covered_radius: 0.6,
    };
    let polynomial = |radius: f32| {
        coefficients_rgb
            .map(|[a1, a2, a3]| a1 * radius.powi(2) + a2 * radius.powi(4) + a3 * radius.powi(6))
    };
    // Inside the covered radius, and at it, the curve is the polynomial.
    for radius in [0.0, 0.2, 0.45, 0.6] {
        for (got, want) in curve.log2_gains(radius).iter().zip(polynomial(radius)) {
            assert!(
                (got - want).abs() < 1e-6,
                "at {radius}: {got} against {want}"
            );
        }
    }
    // Past it, in every channel, the value at the covered radius, which is
    // not the polynomial's: in green that runs on to +1.4 stops at a corner.
    let at_cover = curve.log2_gains(0.6);
    for radius in [0.6001, 0.8, 1.0, 1.4, f32::INFINITY] {
        assert_eq!(curve.log2_gains(radius), at_cover, "at {radius}");
    }
    assert!((polynomial(1.0)[1] - 1.4).abs() < 1e-5);
    assert!((at_cover[1] - polynomial(1.0)[1]).abs() > 1.0);
    assert!(!curve.is_zero());

    // A photograph's record holds it too: a sample at a corner is corrected
    // as a sample at the covered radius is.
    let model = without_response(
        vec![ImageColourRecord {
            exposure_offset: 0.25,
            channel_offsets: [0.0; 3],
            calibrated: true,
        }],
        vec![curve],
    )
    .unwrap();
    let record = model.photograph_record(0, 0, 400, 300).unwrap();
    // 150 px from the centre of a photograph whose corner is 250 px away.
    let on_cover = [350.0, 150.0];
    assert!((record.normalised_radius(on_cover) - 0.6).abs() < 1e-6);
    for corner in [[0.0, 0.0], [400.0, 300.0], [400.0, 0.0]] {
        let (held, cover) = (
            record.log2_gains(corner, 0.0),
            record.log2_gains(on_cover, 0.0),
        );
        for ((held, cover), curve) in held.iter().zip(cover).zip(at_cover) {
            assert!((held - cover).abs() < 1e-6, "{held} against {cover}");
            assert!((held - (0.25 + curve)).abs() < 1e-6);
        }
        let (a, b) = (
            record.to_common_linear([90, 120, 200], corner),
            record.to_common_linear([90, 120, 200], on_cover),
        );
        for c in 0..3 {
            assert!((a[c] - b[c]).abs() < 1e-6);
        }
    }

    // A covered radius of zero holds the curve at the centre, where it is
    // 1: no vignetting, whatever the coefficients.
    let uncovered = CameraVignetting {
        coefficients_rgb,
        covered_radius: 0.0,
    };
    assert_eq!(uncovered.log2_gains(0.9), [0.0; 3]);
    assert!(uncovered.is_zero());
    assert!(without_response(vec![], vec![uncovered])
        .unwrap()
        .is_identity());
}

#[test]
fn the_calibration_reads_a_view_past_the_covered_radius_at_the_held_value() {
    // The calibration evaluates a view's vignetting from the view's mean
    // radius powers, in the gains and in the fit's regressors, and a model
    // is applied per sample. The two agree on the hold: a view whose radius
    // is past the covered radius reads the curve's value at it.
    let curve = CameraVignetting {
        coefficients_rgb: [[-0.5, -0.2, 0.3], [1.4, -4.9, 4.9], [0.0, 0.0, -1.0]],
        covered_radius: 0.6,
    };
    let model = without_response(
        vec![ImageColourRecord {
            exposure_offset: 0.25,
            channel_offsets: [0.1, -0.3, 0.2],
            calibrated: true,
        }],
        vec![curve],
    )
    .unwrap();
    let image = model.images()[0].log2_gains();
    for radius in [0.0_f32, 0.3, 0.59, 0.61, 0.9, 1.0] {
        let r2 = radius * radius;
        let view = TileView {
            image: 0,
            camera: 0,
            radius_powers: [r2, r2 * r2, r2 * r2 * r2],
            rgb: Vec::new(),
        };
        let (got, curve_value) = (view.log2_gains(&model), curve.log2_gains(radius));
        for c in 0..3 {
            let want = image[c] + curve_value[c];
            assert!(
                (got[c] - want).abs() < 1e-6,
                "at {radius}: {} against {want}",
                got[c]
            );
        }
        let held = radius.min(0.6).powi(2);
        for (power, want) in
            view.held_radius_powers(&curve)
                .iter()
                .zip([held, held * held, held * held * held])
        {
            assert!((power - want).abs() < 1e-6, "at {radius}: {power}");
        }
    }
}

#[test]
fn a_calibration_covers_the_radii_its_views_reach_and_holds_the_curve_past_them() {
    // The views of camera 0 stop at 0.7 of the corner radius. Camera 1 has
    // no view.
    let image_cameras = vec![0u32; 10];
    let truth = random_model(
        10,
        0.5,
        0.1,
        vec![vignetting(-0.9, -0.4), CameraVignetting::default()],
        23,
    );
    let spec = Synthetic {
        image_sets: vec![(0..10).collect()],
        image_cameras: image_cameras.clone(),
        points: 200,
        views: 5,
        noise_stops: 0.0,
        wrong_surface_share: 0.0,
        max_radius: 0.7,
        seed: 41,
    };
    let rendered = synthetic_tiles(&truth, &spec);
    let calibration = calibrate_tiles(&rendered, &image_cameras, 2, &converged());
    let fitted = calibration.model.vignetting()[0];
    // The covered radius is the 0.99 quantile of the views' radii: under
    // 0.7, the largest, and near 0.99 of it.
    let radii: Vec<f64> = (rendered.points.iter().flat_map(|p| &p.views))
        .map(|view| f64::from(view.radius_powers[0].sqrt()))
        .collect();
    let expected = crate::numeric::quantile(&radii, COVERED_RADIUS_QUANTILE) as f32;
    assert_eq!(fitted.covered_radius, expected);
    assert!((0.68..0.7).contains(&expected), "{expected}");
    assert!(!fitted.is_zero());
    // Inside it the truth's curve is recovered.
    let inside = vignetting_difference(&truth.vignetting()[0], &fitted, 6);
    assert!(inside < 0.02, "vignetting differs by {inside} stops");
    // A sample at a corner gets the value at the covered radius, not the
    // polynomial's there, which the truth puts 0.6 stops lower.
    let record = calibration.model.photograph_record(0, 0, 640, 480).unwrap();
    let cover = fitted.log2_gains(expected);
    let image = calibration.model.images()[0].log2_gains();
    let corner = record.log2_gains([640.0, 480.0], 0.0);
    for c in 0..3 {
        assert!((corner[c] - (image[c] + cover[c])).abs() < 1e-6);
        let truth_at_cover = truth.vignetting()[0].log2_gains(expected)[c];
        assert!((cover[c] - truth_at_cover).abs() < 0.02);
        assert!(truth.vignetting()[0].log2_gains(1.0)[c] < cover[c] - 0.5);
    }
    // The camera with no view covers nothing and has no vignetting.
    assert_eq!(
        calibration.model.vignetting()[1],
        CameraVignetting::default()
    );
}

#[test]
fn invalid_parameters_and_indexes_are_errors() {
    let record = |exposure_offset: f32, channel_offsets: [f32; 3]| ImageColourRecord {
        exposure_offset,
        channel_offsets,
        calibrated: true,
    };
    assert!(matches!(
        without_response(vec![record(f32::NAN, [0.0; 3])], vec![]),
        Err(ColourModelError::NonFinite { .. })
    ));
    assert!(matches!(
        without_response(vec![record(0.0, [f32::INFINITY, 0.0, 0.0])], vec![]),
        Err(ColourModelError::NonFinite { .. })
    ));
    assert_eq!(
        without_response(
            vec![record(0.0, [0.0; 3]), record(0.0, [0.1, 0.1, 0.0])],
            vec![]
        ),
        Err(ColourModelError::ChannelOffsetSum { image: 1, sum: 0.2 })
    );
    let mut falloff = CameraVignetting::default();
    falloff.coefficients_rgb[2][1] = f32::NAN;
    assert!(matches!(
        without_response(vec![], vec![falloff]),
        Err(ColourModelError::NonFinite { .. })
    ));
    let covered = |covered_radius: f32| {
        without_response(
            vec![],
            vec![
                CameraVignetting::default(),
                CameraVignetting {
                    covered_radius,
                    ..Default::default()
                },
            ],
        )
    };
    assert!(matches!(
        covered(f32::NAN),
        Err(ColourModelError::NonFinite { .. })
    ));
    assert!(matches!(
        covered(f32::INFINITY),
        Err(ColourModelError::NonFinite { .. })
    ));
    assert_eq!(
        covered(-0.25),
        Err(ColourModelError::CoveredRadius {
            camera: 1,
            radius: -0.25
        })
    );
    // Zero, the corner and past the corner are all accepted.
    for radius in [0.0, 1.0, 1.5] {
        covered(radius).unwrap();
    }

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
    without_response(model.images[..4].to_vec(), vec![]).unwrap();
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
        max_radius: 1.0,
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
    // The views' radii run up to the corner, and the curve is covered to
    // within a hundredth of it.
    assert!(exact.model.vignetting()[0].covered_radius > 0.98);
    let falloff = vignetting_difference(&centred.vignetting()[0], &exact.model.vignetting()[0], 9);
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
fn the_record_variance_ratio_is_the_part_of_the_leftover_the_half_fits_records_add() {
    // Twelve images, each view off by an error of 0.1 stops per channel of
    // its own. With 600 points a half fit has 200 views of an image, and its
    // record's error adds about a 175th to a residual's variance, a view of a
    // point of eight counting seven eighths; with 18
    // it has six or so, and the error adds a sixth or more.
    let truth = random_model(12, 0.4, 0.05, vec![CameraVignetting::default()], 5);
    let image_cameras = vec![0u32; 12];
    let calibrated = |points: usize, seed: u64| {
        let spec = Synthetic {
            image_sets: vec![(0..12).collect()],
            image_cameras: image_cameras.clone(),
            points,
            views: 8,
            noise_stops: 0.1,
            wrong_surface_share: 0.0,
            max_radius: 1.0,
            seed,
        };
        // Three rounds: the leftovers are within 0.02 of those of a fit run
        // to its tolerance, in half the time.
        let options = ColourCalibrationOptions {
            max_rounds: 3,
            ..ColourCalibrationOptions::default()
        };
        calibrate_tiles(&synthetic_tiles(&truth, &spec), &image_cameras, 1, &options)
    };
    let variances = |c: &ColourCalibration| {
        [
            c.held_out_leftover_common_stops,
            c.held_out_leftover_chromatic_stops,
        ]
        .map(|stops| stops * stops)
    };
    let many = calibrated(600, 1);
    let ratio = many.held_out_record_variance_ratio_common;
    assert_eq!(ratio, many.held_out_record_variance_ratio_chromatic);
    assert!((0.0055..0.0060).contains(&ratio), "{ratio}");
    let few: Vec<ColourCalibration> = (0..40).map(|seed| calibrated(18, 100 + seed)).collect();
    let mean =
        |of: &dyn Fn(&ColourCalibration) -> f32| few.iter().map(of).sum::<f32>() / few.len() as f32;
    let ratio = mean(&|c| c.held_out_record_variance_ratio_common);
    assert!((0.19..0.24).contains(&ratio), "{ratio}");
    // Over 400 such calibrations the leftover's variance is 1.23 times that
    // of calibrations of 600 points, and 1.02 times once the ratio is taken
    // out of it: the fits are less exact than the mean of their views is.
    for (part, known) in variances(&many).into_iter().enumerate() {
        let whole = mean(&|c| variances(c)[part]) / known;
        let without =
            mean(&|c| variances(c)[part] / (1.0 + c.held_out_record_variance_ratio_common)) / known;
        assert!(whole > 1.2, "part {part}: {whole}");
        assert!((0.9..1.13).contains(&without), "part {part}: {without}");
    }
}

#[test]
fn a_view_s_own_error_has_the_variance_of_one_view_whatever_the_view_count() {
    // The gains of points of `n` views against the median of each view's
    // others, with a term of up to a stop common to the point's views, which
    // the median of the gains gives exactly for an even count alone.
    let mut state = 11;
    for n in [2, 3, 4, 5, 8, 14] {
        let factor = 1.0 + crate::numeric::median_variance(n - 1);
        for _ in 0..50 {
            let errors: Vec<f32> = (0..n).map(|_| 0.1 * normal(&mut state) as f32).collect();
            let term = 2.0 * uniform(&mut state) as f32 - 1.0;
            let less_others: Vec<f32> = (0..n)
                .map(|j| {
                    let others: Vec<f32> = (0..n).filter(|&k| k != j).map(|k| errors[k]).collect();
                    errors[j] - crate::numeric::median(&others)
                })
                .collect();
            // One more view has no gain, and is not counted.
            let mut gains: Vec<[f32; 3]> = less_others.iter().map(|&y| [y + term; 3]).collect();
            gains.push([f32::NAN; 3]);
            let own = super::calibrate::own_errors(&gains);
            assert!(own[n].iter().all(|e| e.is_nan()));
            for (own, y) in own.iter().zip(&less_others) {
                for channel in own {
                    let want = y / factor.sqrt();
                    assert!((channel - want).abs() < 1e-5, "{n}: {channel}, {want}");
                }
            }
        }
    }
    // A gain that no other view of the point has one beside says nothing.
    assert!(super::calibrate::own_errors(&[[0.3; 3]])[0]
        .iter()
        .all(|e| e.is_nan()));
}

#[test]
fn the_view_spread_of_a_calibration_is_one_view_s_error_at_any_view_count() {
    // Ten images, each view off by an error of 0.1 stops per channel of its
    // own, on points of two, three, four, five and eight views, and on points
    // of all of these together. The errors are independent between channels,
    // so a third of their variance is common to the channels and two thirds
    // are chromatic.
    let truth = random_model(10, 0.4, 0.05, vec![CameraVignetting::default()], 5);
    let image_cameras = vec![0u32; 10];
    let tiles = |views: usize, observations: usize| {
        let spec = Synthetic {
            image_sets: vec![(0..10).collect()],
            image_cameras: image_cameras.clone(),
            points: observations / views,
            views,
            noise_stops: 0.1,
            wrong_surface_share: 0.0,
            max_radius: 1.0,
            seed: 40 + views as u64,
        };
        // A view's error is one gain of its whole tile, so a few texels read
        // it.
        synthetic_tiles_of_texels(&truth, &spec, 1.0, 16)
    };
    // The leftover, which holds the noise of the other views, is 1.2 to 2
    // times the views' own variance on these.
    let counts = [2, 3, 4, 5, 8];
    let mut mixed = tiles(counts[0], 1000);
    for &views in &counts[1..] {
        for mut point in tiles(views, 1000).points {
            point.point = mixed.points.len() as u32;
            mixed.points.push(point);
        }
    }
    let cases = (counts
        .map(|views| (views.to_string(), tiles(views, 3000)))
        .into_iter())
    .chain([("mixed".to_string(), mixed)]);
    let options = ColourCalibrationOptions {
        max_rounds: 3,
        ..ColourCalibrationOptions::default()
    };
    for (case, tiles) in cases {
        let c = calibrate_tiles(&tiles, &image_cameras, 1, &options);
        let over_known = |common: f32, chromatic: f32| {
            let records = 1.0 + c.held_out_record_variance_ratio_common;
            [
                common * common / records / (0.01 / 3.0),
                chromatic * chromatic / records / (0.02 / 3.0),
            ]
        };
        let leftover = over_known(
            c.held_out_leftover_common_stops,
            c.held_out_leftover_chromatic_stops,
        );
        let spread = over_known(
            c.held_out_view_spread_common_stops,
            c.held_out_view_spread_chromatic_stops,
        );
        for part in spread {
            assert!((0.88..1.12).contains(&part), "{case}: {spread:?}");
        }
        for part in leftover {
            assert!(part > 1.15, "{case}: {leftover:?}");
        }
    }
}

#[test]
fn a_record_s_squared_error_is_its_squared_standard_error() {
    // Twelve images that need no record, each view off by an error of 0.1
    // stops per channel of its own, so a record is its own error. A third of
    // the errors' variance is common to the channels and two thirds are
    // chromatic. The difference of two records does not move with the gauge,
    // and is off by the errors of both.
    let truth = random_model(12, 0.0, 0.0, vec![CameraVignetting::default()], 5);
    let image_cameras = vec![0u32; 12];
    let parts = |d: [f64; 3]| {
        let mean = (d[0] + d[1] + d[2]) / 3.0;
        let chromatic = d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 3.0;
        [mean * mean, chromatic]
    };
    let squares =
        |errors: ImageRecordStandardErrors| errors.to_array().map(|error| f64::from(error).powi(2));
    let options = ColourCalibrationOptions {
        max_rounds: 3,
        ..ColourCalibrationOptions::default()
    };
    for (of_image, views, calibrations) in [(12, 3, 150), (12, 8, 150), (40, 3, 60), (40, 8, 60)] {
        let sums = (0..calibrations)
            .into_par_iter()
            .map(|seed| {
                let spec = Synthetic {
                    image_sets: vec![(0..12).collect()],
                    image_cameras: image_cameras.clone(),
                    points: of_image * 12 / views,
                    views,
                    noise_stops: 0.1,
                    wrong_surface_share: 0.0,
                    max_radius: 1.0,
                    seed: 1000 + seed,
                };
                // A view's error is one gain of its whole tile, so a few
                // texels read it.
                let tiles = synthetic_tiles_of_texels(&truth, &spec, 1.0, 16);
                let c = calibrate_tiles(&tiles, &image_cameras, 1, &options);
                let records: Vec<([f64; 3], [f64; 2])> = (c.model.images().iter())
                    .zip(&c.image_record_standard_errors)
                    .filter(|(record, _)| record.calibrated)
                    .map(|(record, &errors)| (record.log2_gains().map(f64::from), squares(errors)))
                    .collect();
                assert!(records.len() >= 10, "{}", records.len());
                let mut sums = [[0.0; 2]; 2];
                for (i, a) in records.iter().enumerate() {
                    for b in &records[..i] {
                        let error = parts([0, 1, 2].map(|c| a.0[c] - b.0[c]));
                        for k in 0..2 {
                            sums[0][k] += error[k];
                            sums[1][k] += a.1[k] + b.1[k];
                        }
                    }
                }
                sums
            })
            .reduce(
                || [[0.0; 2]; 2],
                |a, b| [0, 1].map(|i| [0, 1].map(|k| a[i][k] + b[i][k])),
            );
        // An image's spread is the larger of its own and the pooled one, so
        // on images that scatter alike it is over the truth: how much, from
        // the errors themselves.
        let mut state = 3;
        let truth_of_view = [0.01 / 3.0, 0.02 / 3.0];
        let floors = truth_of_view.map(|variance: f64| variance.sqrt() as f32);
        let mut larger = [0.0; 2];
        let draws = 2000;
        for _ in 0..draws {
            let rows: Vec<[f64; 3]> = (0..of_image)
                .map(|_| [0; 3].map(|_| 0.1 * normal(&mut state)))
                .collect();
            let errors = super::calibrate::record_standard_errors(&rows, floors, 1.0);
            for k in 0..2 {
                larger[k] += squares(errors)[k] / truth_of_view[k] / f64::from(draws);
            }
        }
        for k in 0..2 {
            let ratio = sums[0][k] / sums[1][k] * larger[k];
            assert!(
                (0.85..1.15).contains(&ratio),
                "{of_image} views of an image, {views} of a point, part {k}: {ratio}"
            );
        }
    }
}

#[test]
fn an_image_whose_views_are_each_alone_at_their_points_is_not_calibrated() {
    // Images 1 to 5 see fifty points together. Image 0 sees ten more, whose
    // other two views have no red and no green: each channel has a gain, and
    // image 0's view is the only one with a gain in all three. The first of
    // the ten has whole views when `whole` is 1.
    let truth = random_model(6, 0.0, 0.0, vec![CameraVignetting::default()], 5);
    let image_cameras = vec![0u32; 6];
    let spec = Synthetic {
        image_sets: vec![(1..6).collect()],
        image_cameras: image_cameras.clone(),
        points: 60,
        views: 3,
        noise_stops: 0.1,
        wrong_surface_share: 0.0,
        max_radius: 1.0,
        seed: 1,
    };
    for whole in [0, 1, 10] {
        let mut tiles = synthetic_tiles(&truth, &spec);
        for (k, point) in tiles.points[50..].iter_mut().enumerate() {
            point.views[0].image = 0;
            for (view, channel) in [(1, 0), (2, 1)] {
                if k >= whole {
                    for texel in point.views[view].rgb.chunks_mut(3) {
                        texel[channel] = 0;
                    }
                }
            }
        }
        let c = calibrate_tiles(&tiles, &image_cameras, 1, &Default::default());
        assert_eq!(c.image_observation_counts[0], 10);
        // One view that counts does not determine a record; ten do.
        let calibrated: Vec<bool> = c.model.images().iter().map(|r| r.calibrated).collect();
        assert_eq!(calibrated[0], whole == 10, "{whole} whole points");
        assert_eq!(calibrated[1..], [true; 5]);
        let errors = c.image_record_standard_errors[0].to_array();
        assert_eq!(errors[0].is_finite(), whole > 0, "{whole}: {errors:?}");
        assert_eq!(errors[1].is_finite(), whole > 0, "{whole}: {errors:?}");
        // What the calibration returns can be stored.
        StoredColourModel::from_calibration(&c).unwrap();
    }
}

#[test]
fn each_connected_set_is_recentred_and_an_image_the_data_do_not_determine_is_not_calibrated() {
    // Images 0 to 5 and 6 to 11 share no point. Image 12 is observed by one
    // point only. Image 13 is observed by twelve, each time at another
    // exposure, half a stop apart at one standard deviation. Image 14 is
    // observed by none.
    let image_cameras = vec![0u32; 15];
    let mut truth = random_model(15, 0.6, 0.1, vec![CameraVignetting::default()], 3);
    let spec = Synthetic {
        image_sets: vec![(0..6).collect(), (6..12).collect()],
        image_cameras: image_cameras.clone(),
        points: 300,
        views: 4,
        noise_stops: 0.02,
        wrong_surface_share: 0.0,
        max_radius: 1.0,
        seed: 9,
    };
    let mut rendered = synthetic_tiles(&truth, &spec);
    // A point of the first set with one more image among its views.
    let mut add_point = |truth: &ColourModel, image: u32, seed: u64| {
        let one = Synthetic {
            image_sets: vec![vec![image, 0, 1, 2]],
            points: 1,
            seed,
            ..spec.clone()
        };
        let mut extra = synthetic_tiles(truth, &one).points.remove(0);
        extra.views.sort_by_key(|view| view.image);
        extra.point = rendered.points.len() as u32;
        rendered.points.push(extra);
    };
    add_point(&truth, 12, 21);
    let mut state = 77;
    for k in 0..12 {
        let mut scattered = truth.clone();
        scattered.images[13].exposure_offset += (0.5 * normal(&mut state)) as f32;
        add_point(&scattered, 13, 100 + k);
    }

    let calibration = calibrate_tiles(&rendered, &image_cameras, 1, &converged());
    let mut sets = vec![0u32; 6];
    sets.extend([1; 6]);
    sets.extend([0, 0, 2]);
    assert_eq!(calibration.image_connected_sets, sets);
    assert_eq!(calibration.image_observation_counts[12..], [1, 12, 0]);
    assert_eq!(calibration.state, ColourCalibrationState::Calibrated);
    let images = calibration.model.images();
    assert!(images[..12].iter().all(|r| r.calibrated));
    assert_eq!(images[12..], [ImageColourRecord::IDENTITY; 3]);
    // The standard errors say why. A record is determined where the error
    // of each part is below its leftover: a well-observed image's is the
    // leftover over the square root of its hundred or so views; one view
    // gives the leftover itself in the exposure offset, a single mean having
    // no spread, and at least the leftover in the channel offsets, whose
    // three differences from that mean have one (the leftover reported is
    // that of the half fits with the images calibrated, a little off the one
    // the errors were judged against); twelve views scattered in
    // exposure give
    // their own spread over the square root of twelve in the exposure
    // offset, which is above it, and none in the channel offsets, which
    // stay below theirs; no view gives none.
    let leftover = floors(&calibration);
    let errors: Vec<[f32; 2]> = (calibration.image_record_standard_errors.iter())
        .map(|e| e.to_array())
        .collect();
    for k in 0..2 {
        for (error, &n) in errors[..12]
            .iter()
            .zip(&calibration.image_observation_counts)
        {
            let ratio = error[k] * (n as f32).sqrt() / leftover[k];
            assert!((0.9..1.6).contains(&ratio), "{n} views: {ratio}");
        }
        let one = errors[12][k] / leftover[k];
        assert!(one > 0.9, "one view: {one} leftovers");
        assert_eq!(errors[14][k], f32::INFINITY);
    }
    let one = errors[12][0] / leftover[0];
    assert!((0.9..1.1).contains(&one), "one view: {one} leftovers");
    assert!(errors[13][0] > 2.0 * leftover[0], "{:?}", errors[13]);
    assert!(errors[13][1] < leftover[1], "{:?}", errors[13]);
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
    // The truth recentred over the same sets, with the three images the
    // calibration left out not counted, is what was recovered.
    for image in 12..15 {
        truth.images[image].calibrated = false;
    }
    truth.recentre(&sets).unwrap();
    let difference = record_difference(&truth, &calibration.model);
    assert!(difference < 0.02, "records differ by {difference} stops");
}

#[test]
fn photographs_that_already_match_are_calibrated_at_the_identity() {
    // Every image's true record is the identity: nothing has to be
    // adjusted, and the data determine that as well as they would any other
    // record, so every image is calibrated, with a record near zero.
    let image_cameras = vec![0u32; 8];
    let truth = ColourModel::identity(8, 1);
    let spec = Synthetic {
        image_sets: vec![(0..8).collect()],
        image_cameras: image_cameras.clone(),
        points: 300,
        views: 4,
        noise_stops: 0.03,
        wrong_surface_share: 0.0,
        max_radius: 1.0,
        seed: 31,
    };
    let calibration = calibrate_tiles(
        &synthetic_tiles(&truth, &spec),
        &image_cameras,
        1,
        &ColourCalibrationOptions::default(),
    );
    assert_eq!(calibration.state, ColourCalibrationState::Calibrated);
    for (image, record) in calibration.model.images().iter().enumerate() {
        assert!(record.calibrated, "image {image} is not calibrated");
        let largest = record
            .log2_gains()
            .iter()
            .fold(0.0_f32, |m, g| m.max(g.abs()));
        assert!(largest < 0.015, "image {image} is {largest} stops off");
        let errors = calibration.image_record_standard_errors[image].to_array();
        for (error, leftover) in errors.into_iter().zip(floors(&calibration)) {
            assert!(error < 0.2 * leftover, "image {image}: {error}");
        }
    }
}

#[test]
fn the_factor_on_a_view_s_gain_ends_a_fit_of_three_view_points_in_three_rounds() {
    // What the factor `(n - 1) / n` on each view's `y` gives, tested
    // directly: with three views a point's `y`, scaled, is each view's
    // offset from the point's mean exactly, so the first round removes the
    // record but for what the trim and the 8-bit rounding leave, and the
    // fit ends on its tolerance in three rounds. Without the factor each
    // round leaves half of what it started with, and this fit, whose
    // offsets reach 0.6 stops, takes ten rounds.
    let image_cameras = vec![0u32; 9];
    let truth = random_model(9, 0.6, 0.1, vec![CameraVignetting::default()], 5);
    let spec = Synthetic {
        image_sets: vec![(0..9).collect()],
        image_cameras: image_cameras.clone(),
        points: 300,
        views: 3,
        noise_stops: 0.0,
        wrong_surface_share: 0.0,
        max_radius: 1.0,
        seed: 13,
    };
    let options = ColourCalibrationOptions {
        max_rounds: 20,
        ..Default::default()
    };
    let calibration = calibrate_tiles(&synthetic_tiles(&truth, &spec), &image_cameras, 1, &options);
    assert!(calibration.rounds <= 3, "{} rounds", calibration.rounds);
    let mut centred = truth.clone();
    centred.recentre(&calibration.image_connected_sets).unwrap();
    let difference = record_difference(&centred, &calibration.model);
    assert!(difference < 0.01, "records differ by {difference} stops");
}

#[test]
fn a_fit_stops_inside_its_solve_when_cancelled() {
    // Two points of three views, each view's `y` its image's offset from
    // the point's mean.
    let offsets = [0.3, -0.1, -0.2, 0.4];
    let point = |images: [u32; 3]| {
        let mean = images.iter().map(|&i| offsets[i as usize]).sum::<f64>() / 3.0;
        images.map(|image| FitRow {
            image,
            camera: 0,
            radius_powers: [0.0; 3],
            response: [0.0; 3],
            y: [offsets[image as usize] - mean; 3],
        })
    };
    let rows = [point([0, 1, 2]), point([1, 2, 3])].concat();
    let groups = [0..3, 3..6];
    let terms = FitTerms {
        images: &[true; 4],
        vignetting: &[false],
        response: &[false],
    };
    let fitted = fit_increment(&rows, &groups, terms, None, &Progress::none()).unwrap();
    // The offsets come back up to the gauge, a constant over the images.
    let shift = fitted.image_log2_gains[0][0] - offsets[0];
    for (image, offset) in offsets.iter().enumerate() {
        for c in 0..3 {
            let got = fitted.image_log2_gains[image][c] - shift;
            assert!((got - offset).abs() < 1e-9, "image {image}: {got}");
        }
    }
    // The same fit under a cancelled `Progress` returns from its first
    // conjugate-gradient iteration with no increment.
    let flag = AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&flag);
    assert_eq!(
        fit_increment(&rows, &groups, terms, None, &cancelled),
        Err(crate::progress::Cancelled)
    );
}

#[test]
fn brighter_views_of_another_surface_move_the_records_by_under_a_twentieth_of_a_stop() {
    let image_cameras = vec![0u32; 10];
    let truth = random_model(10, 0.6, 0.1, vec![CameraVignetting::default()], 17);
    let spec = |wrong_surface_share: f64| Synthetic {
        image_sets: vec![(0..10).collect()],
        image_cameras: image_cameras.clone(),
        points: 200,
        views: 6,
        noise_stops: 0.02,
        wrong_surface_share,
        max_radius: 1.0,
        seed: 2,
    };
    let clean = calibrate_tiles(
        &synthetic_tiles(&truth, &spec(0.0)),
        &image_cameras,
        1,
        &converged(),
    );
    // One view in five of images 0, 1 and 2 shows another texture, one stop
    // brighter than its point's. All of them push those three images'
    // records the same way: fitted with every Huber weight at 1, they come
    // out 0.15 stops from the truth, and with the weights 0.012.
    let spoiled = calibrate_tiles(
        &synthetic_tiles(&truth, &spec(0.2)),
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
        max_radius: 1.0,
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
                let stops = record.recorded_log2_gains(position);
                for c in 0..3 {
                    let stored = srgb_encode(srgb_decode(pixel[c]) * stops[c].exp2());
                    pixel[c] = stored.round().clamp(0.0, 255.0) as u8;
                }
            }
            TiledPhotograph::from_image(ImageU8::new(w, h, 3, data).unwrap(), Gamma::SRGB)
        })
        .collect()
}

/// `recon` with patch tiles of [`COARSE`] texels a side, a quarter of the
/// texels of its own: it holds no bitmap, and patch surfaces of that
/// resolution, none of them measured, so every tile is of the flat patch.
fn with_coarse_tiles(recon: &SfmrReconstruction) -> SfmrReconstruction {
    let mut coarse = recon.clone_for_edit();
    let set = &mut coarse.point_set;
    let has_patch: Vec<bool> = (0..set.points.len())
        .map(|p| (set.stored_patch_frame(p)).is_some_and(|frame| frame.has_patch_surface()))
        .collect();
    let point_indexes: Vec<u32> = set.tracks.iter().map(|t| t.point_index).collect();
    set.patch_bitmaps_y_x_rgba = None;
    set.patch_surface =
        PatchSurfaceColumns::default_rows(COARSE, &has_patch, &point_indexes).map(Arc::new);
    set.validate_patch_surface().unwrap();
    assert_eq!(set.default_bitmap_resolution() as usize, COARSE);
    coarse
}

/// The texels a side of [`with_coarse_tiles`]'s tiles: 144 a tile, seven
/// times the fewest a view is used with. A calibration's time is in
/// proportion to them.
const COARSE: usize = 12;

/// [`demo_recon`] with coarse tiles, made once: for the tests of a
/// calibration of the scene that do not turn on the size of a tile.
fn coarse_demo() -> &'static SfmrReconstruction {
    static RECON: OnceLock<SfmrReconstruction> = OnceLock::new();
    RECON.get_or_init(|| with_coarse_tiles(demo_recon()))
}

/// The demo scene's photographs as they are, made once.
fn plain_photographs() -> &'static Photographs {
    static PHOTOGRAPHS: OnceLock<Photographs> = OnceLock::new();
    PHOTOGRAPHS
        .get_or_init(|| Photographs::new(demo_recon(), default_demo_scene().tiled_photographs()))
}

/// The demo scene's photographs through [`demo_truth`] with image 0 `0.35`
/// stops brighter than the common space, where hardly a texel clips, made
/// once.
fn mild_photographs() -> &'static Photographs {
    static PHOTOGRAPHS: OnceLock<Photographs> = OnceLock::new();
    PHOTOGRAPHS
        .get_or_init(|| Photographs::new(demo_recon(), demo_photographs_through(&demo_truth(0.35))))
}

/// [`mild_photographs`] with image 0 `2.6` stops brighter than the common
/// space, which clips many of its texels, made once. The other four are the
/// same photographs.
fn bright_photographs() -> &'static Photographs {
    static PHOTOGRAPHS: OnceLock<Photographs> = OnceLock::new();
    PHOTOGRAPHS
        .get_or_init(|| Photographs::new(demo_recon(), demo_photographs_through(&demo_truth(2.6))))
}

fn calibrate_demo(photographs: &Photographs) -> ColourCalibration {
    calibrate_colour_model_at_views(
        coarse_demo(),
        &photographs.views(),
        None,
        test_pool(),
        &converged(),
        &Progress::none(),
    )
    .unwrap()
}

/// The calibration of the demo scene on [`mild_photographs`], run once.
fn mild_demo_calibration() -> &'static ColourCalibration {
    static CALIBRATION: OnceLock<ColourCalibration> = OnceLock::new();
    CALIBRATION.get_or_init(|| calibrate_demo(mild_photographs()))
}

/// `recon` with the points whose index `keep` accepts.
fn with_points(recon: &SfmrReconstruction, keep: impl Fn(usize) -> bool) -> SfmrReconstruction {
    let mask: Vec<bool> = (0..recon.point_count()).map(keep).collect();
    recon.filter_points_by_mask(&mask)
}

/// Five records for the demo scene's five images, and falloff for its one
/// camera.
fn demo_truth(brightest: f32) -> ColourModel {
    let record = |exposure_offset: f32, channel_offsets: [f32; 3]| ImageColourRecord {
        exposure_offset,
        channel_offsets,
        calibrated: true,
    };
    without_response(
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
    let calibration = mild_demo_calibration();
    assert_eq!(calibration.state, ColourCalibrationState::Calibrated);
    assert_eq!(calibration.image_connected_sets, vec![0; 5]);
    assert!(calibration.point_count > 100, "{}", calibration.point_count);
    assert!(calibration.model.images().iter().all(|r| r.calibrated));
    let mut centred = truth.clone();
    centred.recentre(&calibration.image_connected_sets).unwrap();
    let records = record_difference(&centred, &calibration.model);
    assert!(records < 0.03, "records differ by {records} stops");
    // The curve is recovered over the radii the scene's views cover, which
    // is most of the way to the corner; past them it is held.
    let fitted = calibration.model.vignetting()[0];
    assert!((0.6..1.0).contains(&fitted.covered_radius), "{fitted:?}");
    let tenths = (10.0 * fitted.covered_radius).floor() as u8;
    let falloff = vignetting_difference(&centred.vignetting()[0], &fitted, tenths);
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
    let calibration = calibrate_demo(bright_photographs());
    let mild = mild_demo_calibration();
    assert!(
        mild.clipped_texel_count < 25,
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
    // What is reported does not depend on how many points there are, so a
    // sixth of them do.
    let recon = with_points(coarse_demo(), |p| p % 6 == 0);
    let views = mild_photographs().views();
    let options = ColourCalibrationOptions::default();
    let calibrate =
        || calibrate_colour_model_at_views(&recon, &views, None, test_pool(), &options, &progress);
    assert_eq!(
        calibrate().unwrap().state,
        ColourCalibrationState::Calibrated
    );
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
        assert_eq!(counts.iter().rfind(|c| c.0 == "fits").unwrap().1, 32);
    }
    // Cancelled when the fit begins: the render is done and no fit runs to
    // its end.
    counts.lock().unwrap().clear();
    cancel_at_fit.store(true, Ordering::Relaxed);
    assert_eq!(calibrate(), Err(ColourCalibrationError::Cancelled));
    assert!(counts.lock().unwrap().iter().any(|c| c.0 == "points"));
    assert!(counts.lock().unwrap().iter().all(|c| c.0 != "fits"));
    // Cancelled before it starts: nothing is rendered.
    counts.lock().unwrap().clear();
    assert_eq!(calibrate(), Err(ColourCalibrationError::Cancelled));
    assert!(counts.lock().unwrap().is_empty());
}

#[test]
fn invalid_options_and_views_are_errors() {
    let recon = demo_recon();
    let views = plain_photographs().views();
    let run = |options: ColourCalibrationOptions, views: &[Option<ProjectedImage<'_>>]| {
        calibrate_colour_model_at_views(
            recon,
            views,
            None,
            test_pool(),
            &options,
            &Progress::none(),
        )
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
                Err(ColourCalibrationError::Options { .. })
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
    let views = plain_photographs().views();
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
    let positions = view_tile_sample_positions(
        patch,
        None,
        view.camera,
        view.cam_from_world,
        Some(keypoint),
        24,
    );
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
    let encoded = common.encoded_rgb(&CameraResponse::default()).unwrap();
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
    let brighter = without_response(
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

/// The calibration of [`seoul_bull_copy`]'s reconstruction at the default
/// options, through a photograph cache, run once for the tests that read it.
fn seoul_bull_calibration() -> &'static ColourCalibration {
    static CALIBRATION: OnceLock<ColourCalibration> = OnceLock::new();
    CALIBRATION.get_or_init(|| {
        let (_dir, recon) = seoul_bull_copy();
        let cache = PhotographCache::new(PhotographCacheOptions {
            budget_bytes: 1 << 30,
            ..Default::default()
        });
        calibrate_colour_model(
            &recon,
            &cache,
            None,
            test_pool(),
            &ColourCalibrationOptions::default(),
            &Progress::none(),
        )
        .unwrap()
    })
}

#[test]
fn the_calibration_of_seoul_bull_is_recentred_and_leaves_about_a_tenth_of_a_stop() {
    let calibration = seoul_bull_calibration();
    assert_eq!(calibration.state, ColourCalibrationState::Calibrated);
    assert_eq!(calibration.image_connected_sets, vec![0; 17]);
    // Every image has 46 observations or more, which determine its record,
    // the ones near the identity included: each standard error is under a
    // quarter of the leftover.
    assert!(calibration.model.images().iter().all(|r| r.calibrated));
    for errors in &calibration.image_record_standard_errors {
        for (error, leftover) in errors.to_array().into_iter().zip(floors(calibration)) {
            assert!(error < 0.25 * leftover, "{errors:?}");
        }
    }
    // The fit on every point ends because a round changed nothing by the
    // tolerance, not because it ran out of rounds: `rounds` is under 6,
    // and the cap is 10. This is a check that the default cap is enough for this
    // dataset; what the factor on each view's gain does to the number of
    // rounds is tested on its own, on points of three views.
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

// ---- Rearranging a model ----

#[test]
fn a_model_is_carried_to_added_dropped_and_reordered_images_and_cameras() {
    let model = random_model(
        4,
        0.5,
        0.1,
        vec![vignetting(-0.4, -0.1), vignetting(-0.2, 0.0)],
        7,
    );
    let identity = |n| (0..n).map(Some).collect::<Vec<Option<usize>>>();
    // Named in place, every image and camera is carried as it is.
    assert_eq!(model.rearranged(&identity(4), &identity(2)).unwrap(), model);
    // Grown: an image added in the middle and one at the end, and a camera
    // added at the end, start at the identity, not calibrated, with no
    // curve.
    let grown = model
        .rearranged(
            &[Some(0), None, Some(1), Some(2), Some(3), None],
            &[Some(0), Some(1), None],
        )
        .unwrap();
    assert_eq!(grown.images().len(), 6);
    for (new, old) in [(0, 0), (2, 1), (3, 2), (4, 3)] {
        assert_eq!(grown.images()[new], model.images()[old]);
    }
    assert_eq!(grown.images()[1], ImageColourRecord::IDENTITY);
    assert_eq!(grown.images()[5], ImageColourRecord::IDENTITY);
    assert_eq!(grown.vignetting()[..2], *model.vignetting());
    assert_eq!(grown.vignetting()[2], CameraVignetting::default());
    assert!(grown.vignetting()[2].is_zero());
    // Dropped and reordered: images 3 and 1 in that order, camera 1 alone.
    // The records are the ones they were: nothing is recentred.
    let fewer = model.rearranged(&[Some(3), Some(1)], &[Some(1)]).unwrap();
    assert_eq!(
        fewer.images(),
        [model.images()[3], model.images()[1]].as_slice()
    );
    assert_eq!(fewer.vignetting(), &model.vignetting()[1..]);
    // One camera named twice is one lens described twice.
    let split = model.rearranged(&[], &[Some(0), Some(0)]).unwrap();
    assert_eq!(split.vignetting(), [model.vignetting()[0]; 2].as_slice());
    assert!(split.images().is_empty());
    // An index past the model, and one image named for two places.
    assert_eq!(
        model.rearranged(&[Some(4)], &[]),
        Err(ColourModelError::ImageOutOfRange {
            image: 4,
            images: 4
        })
    );
    assert_eq!(
        model.rearranged(&[], &[Some(2)]),
        Err(ColourModelError::CameraOutOfRange {
            camera: 2,
            cameras: 2
        })
    );
    assert_eq!(
        model.rearranged(&[Some(1), None, Some(1)], &[]),
        Err(ColourModelError::ImageRepeated { image: 1 })
    );
    assert_eq!(
        model.recentring_residual_among(&[0; 4], &[true; 3]),
        Err(ColourModelError::CountedImages {
            flags: 3,
            images: 4
        })
    );
}

// ---- Calibrating the images that are not calibrated, on synthetic tiles ----

/// The points of `rendered` with only their views by images `keep` accepts,
/// less the points left with fewer than three.
fn restricted(rendered: &Rendered, keep: impl Fn(u32) -> bool) -> Rendered {
    let points: Vec<PointTiles> = (rendered.points.iter())
        .map(|point| PointTiles {
            views: (point.views.iter())
                .filter(|view| keep(view.image))
                .cloned()
                .collect(),
            ..point.clone()
        })
        .filter(|point| point.views.len() >= 3)
        .collect();
    Rendered {
        common_texel_count: (points.len() * TEXELS) as u64,
        points,
        clipped_texel_count: 0,
    }
}

/// A joint calibration as what a later calibration of uncalibrated images
/// is given.
fn settled(calibration: &ColourCalibration) -> SettledColourCalibration<'_> {
    SettledColourCalibration {
        model: &calibration.model,
        image_connected_sets: &calibration.image_connected_sets,
        held_out_leftover_common_stops: calibration.held_out_leftover_common_stops,
        held_out_leftover_chromatic_stops: calibration.held_out_leftover_chromatic_stops,
        held_out_record_variance_ratios: [
            calibration.held_out_record_variance_ratio_common,
            calibration.held_out_record_variance_ratio_chromatic,
        ],
        view_direction_terms: (calibration.view_direction_term.as_ref()).map(|figures| {
            SettledViewDirectionTerms::new(&calibration.point_view_direction_terms, figures)
        }),
    }
}

/// A joint calibration's held-out leftover common to the channels and its
/// chromatic leftover: what the standard errors of a record's exposure
/// offset and of its channel offsets are judged against.
fn floors(calibration: &ColourCalibration) -> [f32; 2] {
    [
        calibration.held_out_leftover_common_stops,
        calibration.held_out_leftover_chromatic_stops,
    ]
}

/// The tiles of `rendered` as the calibration of uncalibrated images reads
/// them: each point's views split by `settled` into its calibrated views and
/// the others, every view on every texel.
fn referenced(rendered: &Rendered, settled: &SettledColourCalibration<'_>) -> Referenced {
    let mut out = Referenced::default();
    for point in &rendered.points {
        let images: Vec<u32> = point.views.iter().map(|view| view.image).collect();
        let Some((references, uncalibrated, set)) = split_views(
            &images,
            settled.model.images(),
            settled.image_connected_sets,
            2,
        ) else {
            continue;
        };
        out.common_texel_count += (uncalibrated.len() * TEXELS) as u64;
        out.points.push(ReferencedPoint {
            direction_stops: None,
            reference: PointTiles {
                directions: None,
                point: point.point,
                texels: TEXELS,
                views: (references.iter())
                    .map(|&k| point.views[k].clone())
                    .collect(),
                own: Vec::new(),
            },
            set,
            views: (uncalibrated.iter())
                .map(|&k| UncalibratedView {
                    view: point.views[k].clone(),
                    texels: (0..TEXELS as u32).collect(),
                })
                .collect(),
        });
    }
    out
}

fn calibrate_uncalibrated_tiles(
    rendered: &Rendered,
    settled: &SettledColourCalibration<'_>,
) -> UncalibratedImageCalibration {
    calibrate_images_from_tiles(
        &referenced(rendered, settled),
        settled,
        &UncalibratedImageCalibrationOptions::default(),
        &Progress::none(),
    )
    .unwrap()
}

/// `truth`'s `Δt + c_ch` of image `image` in the frame of `model`: moved by
/// the mean, over the calibrated images `of_set` accepts, of what `model`'s
/// records differ from `truth`'s by. A joint calibration returns the truth
/// up to one such constant per connected set and channel.
fn truth_in_frame(
    truth: &ColourModel,
    model: &ColourModel,
    of_set: impl Fn(usize) -> bool,
    image: usize,
) -> [f32; 3] {
    let anchors: Vec<usize> = (0..model.images().len())
        .filter(|&i| model.images()[i].calibrated && of_set(i))
        .collect();
    let own = truth.images()[image].log2_gains();
    [0, 1, 2].map(|c| {
        let shift: f32 = (anchors.iter())
            .map(|&i| model.images()[i].log2_gains()[c] - truth.images()[i].log2_gains()[c])
            .sum::<f32>()
            / anchors.len() as f32;
        own[c] + shift
    })
}

/// The largest difference, in stops, between `model`'s record of `image`
/// and `expected`.
fn record_error(model: &ColourModel, image: usize, expected: [f32; 3]) -> f32 {
    let got = model.images()[image].log2_gains();
    (0..3).fold(0.0, |m, c| m.max((got[c] - expected[c]).abs()))
}

/// Every value of `model`'s records `images` and of its cameras'
/// vignetting and responses, as bits.
fn bits(model: &ColourModel, images: std::ops::Range<usize>) -> Vec<u32> {
    let records = model.images()[images].iter().flat_map(|record| {
        std::iter::once(record.exposure_offset)
            .chain(record.channel_offsets)
            .chain([f32::from(u8::from(record.calibrated))])
    });
    let cameras = model.vignetting().iter().flat_map(|camera| {
        (camera.coefficients_rgb.into_iter().flatten()).chain([camera.covered_radius])
    });
    let responses = model.response().iter().flat_map(|response| {
        [
            response.coefficient,
            response.covered_level,
            f32::from(u8::from(response.calibrated)),
        ]
    });
    (records.chain(cameras).chain(responses))
        .map(f32::to_bits)
        .collect()
}

#[test]
fn images_added_after_a_calibration_are_fitted_into_its_frame_and_nothing_else_moves() {
    // Twelve images. Images 0 to 9 are of camera 0, which has falloff;
    // images 10 and 11 are of camera 1, which has none. The first eight are
    // calibrated jointly, and the other four are then added.
    let image_cameras: Vec<u32> = (0..12).map(|i| u32::from(i >= 10)).collect();
    let truth = random_model(
        12,
        0.7,
        0.15,
        vec![vignetting(-0.5, -0.15), CameraVignetting::default()],
        19,
    );
    let spec = Synthetic {
        image_sets: vec![(0..12).collect()],
        image_cameras: image_cameras.clone(),
        points: 600,
        views: 5,
        noise_stops: 0.02,
        wrong_surface_share: 0.0,
        max_radius: 1.0,
        seed: 29,
    };
    let rendered = synthetic_tiles(&truth, &spec);
    let joint = calibrate_tiles(
        &restricted(&rendered, |image| image < 8),
        &image_cameras,
        2,
        &converged(),
    );
    assert!(joint.model.images()[..8].iter().all(|r| r.calibrated));
    assert_eq!(joint.model.images()[8..], [ImageColourRecord::IDENTITY; 4]);
    // Camera 1 has no calibrated image, so the joint calibration gave it no
    // curve.
    assert_eq!(joint.model.vignetting()[1], CameraVignetting::default());
    assert!(!joint.model.vignetting()[0].is_zero());

    let added = calibrate_uncalibrated_tiles(&rendered, &settled(&joint));
    use ImageCalibrationOutcome::{AlreadyCalibrated, NewlyCalibrated};
    assert_eq!(added.image_outcomes[..8], [AlreadyCalibrated; 8]);
    assert_eq!(added.image_outcomes[8..], [NewlyCalibrated; 4]);
    assert_eq!(NewlyCalibrated.name(), "newly_calibrated");
    // The records of the first eight and both cameras' vignetting are the
    // settled model's, bit for bit, and camera 1 still has no curve.
    assert_eq!(bits(&added.model, 0..8), bits(&joint.model, 0..8));
    assert_eq!(added.model.vignetting()[1], CameraVignetting::default());
    // Each added record is the truth's in the settled records' frame, to
    // within 0.03 stops under a gain error of 0.02 stops per view. Images 8
    // and 9 would be about 0.2 stops off without camera 0's falloff taken
    // out of their views: that is the falloff's mean over the radii.
    for image in 8..12 {
        let record = added.model.images()[image];
        assert!(record.calibrated);
        assert!(record.channel_offsets.iter().sum::<f32>().abs() < 1e-6);
        let expected = truth_in_frame(&truth, &joint.model, |_| true, image);
        let error = record_error(&added.model, image, expected);
        assert!(error < 0.03, "image {image} is {error} stops off");
        // Its standard error is reported and is below the leftover.
        let errors = added.image_record_standard_errors[image].to_array();
        for (e, leftover) in errors.into_iter().zip(floors(&joint)) {
            assert!(e > 0.0 && e < 0.5 * leftover);
        }
        assert!(added.image_observation_counts[image] > 100);
    }
    assert!(added.image_record_standard_errors[..8]
        .iter()
        .all(|e| e.to_array().iter().all(|e| e.is_nan())));
    assert_eq!(added.image_observation_counts[..8], [0; 8]);
    assert_eq!(
        added.observation_count,
        added.image_observation_counts.iter().sum::<u32>() as usize
    );
    assert!(added.point_count > 400 && added.point_count <= 600);
    assert_eq!(added.image_connected_sets, vec![0; 12]);
    assert_eq!(
        [
            added.held_out_leftover_common_stops,
            added.held_out_leftover_chromatic_stops
        ],
        floors(&joint)
    );

    // The recentring constraint holds over the eight images of the joint
    // calibration, and not over all twelve: the four added records were
    // counted in no mean.
    let sets = &added.image_connected_sets;
    let before: Vec<bool> = (added.image_outcomes.iter())
        .map(|&o| o == AlreadyCalibrated)
        .collect();
    let among = added
        .model
        .recentring_residual_among(sets, &before)
        .unwrap();
    assert!(among < 1e-5, "{among}");
    let over_all = added.model.recentring_residual(sets).unwrap();
    assert!(over_all > 0.01, "{over_all}");

    // Each image is fitted on its own: with image 9's views taken away,
    // image 8's record is the same to the bit.
    let without_9 = restricted(&rendered, |image| image != 9);
    let alone = calibrate_uncalibrated_tiles(&without_9, &settled(&joint));
    assert_eq!(bits(&alone.model, 8..9), bits(&added.model, 8..9));
    assert_eq!(
        alone.image_outcomes[9],
        ImageCalibrationOutcome::NotCalibrated
    );

    // Run again on its own result, nothing is left to calibrate and
    // nothing changes.
    let again_input = SettledColourCalibration {
        model: &added.model,
        ..settled(&joint)
    };
    let again = calibrate_uncalibrated_tiles(&rendered, &again_input);
    assert_eq!(again.image_outcomes, vec![AlreadyCalibrated; 12]);
    assert_eq!(bits(&again.model, 0..12), bits(&added.model, 0..12));
    assert_eq!((again.point_count, again.observation_count), (0, 0));
}

#[test]
fn an_added_image_the_data_do_not_determine_stays_not_calibrated() {
    // Images 0 to 5 are calibrated. Image 6 is added with plenty of views.
    // Image 7 has one view, image 8 twelve at exposures half a stop apart
    // at one standard deviation, and image 9 none. Images 10 and 11 see
    // points only with each other and with one calibrated image, which is
    // one calibrated view too few to compare with.
    let image_cameras = vec![0u32; 12];
    let truth = random_model(12, 0.6, 0.1, vec![CameraVignetting::default()], 3);
    let spec = Synthetic {
        image_sets: vec![(0..7).collect()],
        image_cameras: image_cameras.clone(),
        points: 300,
        views: 4,
        noise_stops: 0.02,
        wrong_surface_share: 0.0,
        max_radius: 1.0,
        seed: 9,
    };
    let mut rendered = synthetic_tiles(&truth, &spec);
    let mut add_points = |truth: &ColourModel, images: Vec<u32>, points: usize, seed: u64| {
        let more = Synthetic {
            views: images.len(),
            image_sets: vec![images],
            points,
            seed,
            ..spec.clone()
        };
        for mut extra in synthetic_tiles(truth, &more).points {
            extra.point = rendered.points.len() as u32;
            rendered.points.push(extra);
        }
    };
    add_points(&truth, vec![7, 0, 1, 2], 1, 21);
    let mut state = 77;
    for k in 0..12 {
        let mut scattered = truth.clone();
        scattered.images[8].exposure_offset += (0.5 * normal(&mut state)) as f32;
        add_points(&scattered, vec![8, 0, 1, 2], 1, 100 + k);
    }
    add_points(&truth, vec![10, 11, 3], 40, 55);

    let joint = calibrate_tiles(
        &restricted(&rendered, |image| image < 6),
        &image_cameras,
        1,
        &converged(),
    );
    assert!(joint.model.images()[..6].iter().all(|r| r.calibrated));
    let added = calibrate_uncalibrated_tiles(&rendered, &settled(&joint));
    use ImageCalibrationOutcome::{NewlyCalibrated, NotCalibrated};
    assert_eq!(added.image_outcomes[6], NewlyCalibrated);
    assert_eq!(added.image_outcomes[7..], [NotCalibrated; 5]);
    assert_eq!(NotCalibrated.name(), "not_calibrated");
    // The one that succeeds is the truth's in the settled frame, and the
    // ones that fail are at the identity.
    let expected = truth_in_frame(&truth, &joint.model, |_| true, 6);
    let error = record_error(&added.model, 6, expected);
    assert!(error < 0.03, "image 6 is {error} stops off");
    assert_eq!(added.model.images()[7..], [ImageColourRecord::IDENTITY; 5]);
    assert_eq!(bits(&added.model, 0..6), bits(&joint.model, 0..6));
    // The standard errors say why: one view gives the leftover itself, less
    // the part its half fits' records add, and is refused for the whole of
    // it; twelve scattered views give their own spread
    // over the square root of twelve, which is above it; no view, and no
    // view with two calibrated views to compare with, give none.
    assert!(added.image_observation_counts[6] > 100);
    assert_eq!(added.image_observation_counts[7..], [1, 12, 0, 0, 0]);
    let leftover = floors(&joint);
    let records = (1.0 + joint.held_out_record_variance_ratio_common).sqrt();
    assert!(records > 1.001, "{records}");
    let errors: Vec<[f32; 2]> = (added.image_record_standard_errors.iter())
        .map(|e| e.to_array())
        .collect();
    for k in 0..2 {
        assert!((errors[7][k] - leftover[k] / records).abs() < 1e-6);
        for error in &errors[9..12] {
            assert_eq!(error[k], f32::INFINITY);
        }
    }
    // Image 8's views scatter in exposure, which its exposure offset's
    // standard error shows and its channel offsets' does not.
    assert!(errors[8][0] > 2.0 * leftover[0], "{:?}", errors[8]);
    assert!(errors[8][1] < leftover[1], "{:?}", errors[8]);
    // The forty points of images 10 and 11 have one calibrated view each,
    // and are not used at all.
    let images = [10, 11, 3];
    let records = joint.model.images();
    assert_eq!(split_views(&images, records, &[0; 12], 2), None);
    // Two calibrated views are needed whatever the options ask for: the
    // point's own term is read from them against one another.
    assert_eq!(split_views(&images, records, &[0; 12], 1), None);
    assert_eq!(
        split_views(&[10, 3, 11, 4], records, &[0; 12], 1),
        Some((vec![1, 3], vec![0, 2], 0))
    );
    // A point with no view that is not calibrated has nothing to fit.
    assert_eq!(split_views(&[0, 1, 2], records, &[0; 12], 2), None);
    assert_eq!(
        added.point_count,
        added.image_observation_counts[6] as usize + 1 + 12
    );
}

#[test]
fn an_added_image_is_fitted_in_the_connected_set_most_of_its_views_compare_with() {
    // Images 0 to 5 and 6 to 11 share no point, so a joint calibration
    // recentres each on its own and the exposure of one set relative to
    // the other is unknown. Image 12 is added: thirty of its views are of
    // points the first set sees, ten of points the second sees, and one of
    // a point with calibrated views of both sets.
    let image_cameras = vec![0u32; 13];
    let mut truth = random_model(13, 0.6, 0.1, vec![CameraVignetting::default()], 43);
    // The second set a stop and a half brighter, so its frame is far from
    // the first's.
    for record in &mut truth.images[6..12] {
        record.exposure_offset += 1.5;
    }
    let spec = Synthetic {
        image_sets: vec![(0..6).collect(), (6..12).collect()],
        image_cameras: image_cameras.clone(),
        points: 300,
        views: 4,
        noise_stops: 0.02,
        wrong_surface_share: 0.0,
        max_radius: 1.0,
        seed: 61,
    };
    let mut rendered = synthetic_tiles(&truth, &spec);
    let joint = calibrate_tiles(&rendered, &image_cameras, 1, &converged());
    let mut sets = vec![0u32; 6];
    sets.extend([1; 6]);
    sets.push(2);
    assert_eq!(joint.image_connected_sets, sets);
    let more = Synthetic {
        image_sets: vec![
            vec![12, 0, 1, 2],
            vec![12, 2, 3, 4],
            vec![12, 3, 4, 5],
            vec![12, 6, 7, 8],
        ],
        points: 40,
        seed: 62,
        ..spec.clone()
    };
    rendered
        .points
        .extend(synthetic_tiles(&truth, &more).points);
    let mixed = Synthetic {
        image_sets: vec![vec![12, 0, 1, 6]],
        points: 1,
        seed: 63,
        ..spec.clone()
    };
    rendered
        .points
        .extend(synthetic_tiles(&truth, &mixed).points);
    assert_eq!(
        split_views(&[12, 0, 1, 6], joint.model.images(), &sets, 2),
        None
    );

    let added = calibrate_uncalibrated_tiles(&rendered, &settled(&joint));
    assert_eq!(
        added.image_outcomes[12],
        ImageCalibrationOutcome::NewlyCalibrated
    );
    // Fitted on the thirty views that compare with the first set, in that
    // set's frame, and placed in that set.
    assert_eq!(added.image_observation_counts[12], 30);
    assert_eq!((added.point_count, added.observation_count), (30, 30));
    assert_eq!(added.image_connected_sets[12], 0);
    assert_eq!(added.image_connected_sets[..12], sets[..12]);
    let in_first = truth_in_frame(&truth, &joint.model, |i| i < 6, 12);
    let in_second = truth_in_frame(&truth, &joint.model, |i| i >= 6, 12);
    assert!((in_first[0] - in_second[0]).abs() > 1.0);
    let error = record_error(&added.model, 12, in_first);
    assert!(error < 0.03, "image 12 is {error} stops off");

    // With as many views against each set, the lowest-numbered set is
    // taken. Image 4 is in two of the three groups of points that compare
    // image 12 with the first set, so without its points image 12 has ten
    // views against each set.
    let tied = Rendered {
        points: (rendered.points.iter())
            .filter(|point| {
                let has = |image| point.views.iter().any(|view| view.image == image);
                !(has(12) && has(4))
            })
            .cloned()
            .collect(),
        ..rendered.clone()
    };
    let added = calibrate_uncalibrated_tiles(&tied, &settled(&joint));
    assert_eq!(
        added.image_outcomes[12],
        ImageCalibrationOutcome::NewlyCalibrated
    );
    assert_eq!(added.image_observation_counts[12], 10);
    assert_eq!(added.image_connected_sets[12], 0);
    let error = record_error(&added.model, 12, in_first);
    assert!(error < 0.05, "image 12 is {error} stops off");
}

#[test]
fn brighter_views_of_another_surface_do_not_move_an_added_image_s_record() {
    // Images 0, 1 and 2 are added to seven calibrated ones. One view in
    // five of each shows another texture, one stop brighter than its
    // point's, and all of them push the record the same way.
    let image_cameras = vec![0u32; 10];
    let truth = random_model(10, 0.6, 0.1, vec![CameraVignetting::default()], 17);
    let spec = Synthetic {
        image_sets: vec![(0..10).collect()],
        image_cameras: image_cameras.clone(),
        points: 400,
        views: 6,
        noise_stops: 0.02,
        wrong_surface_share: 0.2,
        max_radius: 1.0,
        seed: 2,
    };
    let rendered = synthetic_tiles(&truth, &spec);
    let joint = calibrate_tiles(
        &restricted(&rendered, |image| image >= 3),
        &image_cameras,
        1,
        &converged(),
    );
    let input = settled(&joint);
    let added = calibrate_uncalibrated_tiles(&rendered, &input);
    // The mean of what each image's views measure its record as, which a
    // fit with no bound on a view would return, and the Huber location the
    // calibration takes.
    let tiles = referenced(&rendered, &input);
    let mut scratch = GainScratch::default();
    let mut gains: Vec<[Vec<f64>; 3]> = vec![Default::default(); 3];
    for point in &tiles.points {
        let tables = ResponseTables::of(&joint.model);
        let y = read_gains_against_references(point, &joint.model, &tables, 0.8, &mut scratch);
        for (view, y) in point.views.iter().zip(y) {
            for c in 0..3 {
                gains[view.view.image as usize][c].push(f64::from(y[c]));
            }
        }
    }
    for (image, gains) in gains.iter().enumerate() {
        assert_eq!(
            added.image_outcomes[image],
            ImageCalibrationOutcome::NewlyCalibrated
        );
        let expected = truth_in_frame(&truth, &joint.model, |_| true, image);
        let error = record_error(&added.model, image, expected);
        assert!(error < 0.05, "image {image} is {error} stops off");
        for c in 0..3 {
            let y = &gains[c];
            let mean = (y.iter().sum::<f64>() / y.len() as f64) as f32;
            assert!(
                mean - expected[c] > 0.15,
                "the mean is {} stops off",
                mean - expected[c]
            );
            let location = huber_location(y) as f32;
            let fitted = added.model.images()[image].log2_gains()[c];
            assert!((location - fitted).abs() < 1e-6);
        }
    }
}

#[test]
fn the_huber_location_is_the_mean_of_close_values_and_bounds_a_far_one() {
    assert!(huber_location(&[]).is_nan());
    assert_eq!(huber_location(&[0.25]), 0.25);
    // Values within the bound of one another: the mean.
    let close = [0.10, 0.11, 0.12, 0.13, 0.14];
    assert!((huber_location(&close) - 0.12).abs() < 1e-9);
    // One value far away moves the mean by its fifth, to 1.09, and the
    // location by under two hundredths.
    let far = [0.10, 0.11, 0.12, 0.13, 5.0];
    let location = huber_location(&far);
    assert!((0.115..0.135).contains(&location), "{location}");
    // Values that agree exactly have no spread to scale by, and give back
    // their value.
    assert_eq!(huber_location(&[0.5; 4]), 0.5);
}

#[test]
fn a_settled_calibration_is_checked_and_a_record_given_to_an_uncalibrated_image_is_refused() {
    let model = random_model(3, 0.5, 0.1, vec![CameraVignetting::default()], 1);
    let run_with_terms = |sets: &[u32],
                          leftover: [f32; 2],
                          ratio: f32,
                          terms: Option<SettledViewDirectionTerms<'_>>| {
        calibrate_images_from_tiles(
            &Referenced::default(),
            &SettledColourCalibration {
                model: &model,
                image_connected_sets: sets,
                held_out_leftover_common_stops: leftover[0],
                held_out_leftover_chromatic_stops: leftover[1],
                held_out_record_variance_ratios: [0.02, ratio],
                view_direction_terms: terms,
            },
            &UncalibratedImageCalibrationOptions::default(),
            &Progress::none(),
        )
    };
    let run_with =
        |sets: &[u32], leftover: [f32; 2], ratio: f32| run_with_terms(sets, leftover, ratio, None);
    let run = |sets: &[u32], leftover: [f32; 2]| run_with(sets, leftover, 0.02);
    assert_eq!(
        run(&[0, 0], [0.1; 2]),
        Err(ColourCalibrationError::ConnectedSetCount { sets: 2, images: 3 })
    );
    // The leftover of a calibration that calibrated nothing is `NaN`.
    use ImageRecordPart::{ChannelOffsets, ExposureOffset};
    assert!(matches!(
        run(&[0; 3], [0.1, f32::NAN]),
        Err(ColourCalibrationError::HeldOutLeftover { part: ChannelOffsets, value }) if value.is_nan()
    ));
    assert_eq!(
        run(&[0; 3], [-0.5, 0.1]),
        Err(ColourCalibrationError::HeldOutLeftover {
            part: ExposureOffset,
            value: -0.5
        })
    );
    assert!(matches!(
        run(&[0; 3], [f32::INFINITY, 0.1]),
        Err(ColourCalibrationError::HeldOutLeftover {
            part: ExposureOffset,
            ..
        })
    ));
    assert!(run_with(&[0; 3], [0.1; 2], 0.0).is_ok());
    assert_eq!(
        run_with(&[0; 3], [0.1; 2], -0.5),
        Err(ColourCalibrationError::HeldOutRecordVarianceRatio { value: -0.5 })
    );
    assert!(matches!(
        run_with(&[0; 3], [0.1; 2], f32::NAN),
        Err(ColourCalibrationError::HeldOutRecordVarianceRatio { value }) if value.is_nan()
    ));
    // The view-direction terms: finite coefficients and a share from 0 to 1.
    let run_terms = |coefficient: f32, leftover_share: f32| {
        let coefficients = [None, Some([0.1, coefficient, 0.0])];
        let terms = SettledViewDirectionTerms {
            coefficients: &coefficients,
            leftover_share,
        };
        run_with_terms(&[0; 3], [0.1; 2], 0.02, Some(terms))
    };
    for share in [0.0, 1.0] {
        assert!(run_terms(0.2, share).is_ok(), "{share}");
    }
    for (coefficient, share) in [
        (f32::NAN, 0.5),
        (f32::INFINITY, 0.5),
        (0.2, -0.1),
        (0.2, 1.1),
        (0.2, f32::NAN),
    ] {
        assert_eq!(
            run_terms(coefficient, share),
            Err(ColourCalibrationError::ViewDirectionTerms),
            "{coefficient}, {share}"
        );
    }
    // An image that is not calibrated holds the identity record, so no
    // model gives the fit a record of the caller's to start from: `new`
    // refuses one, in the exposure offset and in a channel offset.
    for (exposure_offset, channel_offsets) in [(0.4, [0.0; 3]), (0.0, [0.1, -0.1, 0.0])] {
        let mut records = model.images().to_vec();
        records[1] = ImageColourRecord {
            exposure_offset,
            channel_offsets,
            calibrated: false,
        };
        assert_eq!(
            without_response(records, model.vignetting().to_vec()),
            Err(ColourModelError::UncalibratedRecord { image: 1 })
        );
    }

    // With no tile, every image is as it was.
    let nothing = run(&[0; 3], [0.1, 0.0]).unwrap();
    assert_eq!(nothing.model, model);
    assert_eq!(
        nothing.image_outcomes,
        vec![ImageCalibrationOutcome::AlreadyCalibrated; 3]
    );
    assert_eq!(
        ImageCalibrationOutcome::AlreadyCalibrated.name(),
        "already_calibrated"
    );
}

// ---- Calibrating the images that are not calibrated, on photographs ----

/// The joint calibration of the demo scene with image 0's photograph
/// withheld, run once. It is the one of [`mild_photographs`] and of
/// [`bright_photographs`], which differ in image 0 alone.
fn demo_calibration_without_image_0() -> &'static ColourCalibration {
    static CALIBRATION: OnceLock<ColourCalibration> = OnceLock::new();
    CALIBRATION.get_or_init(|| {
        let mut views = mild_photographs().views();
        views[0] = None;
        calibrate_colour_model_at_views(
            coarse_demo(),
            &views,
            None,
            test_pool(),
            &converged(),
            &Progress::none(),
        )
        .unwrap()
    })
}

/// Image 0 of the demo scene, on `photographs`, calibrated against
/// [`demo_calibration_without_image_0`].
fn add_demo_image_0(
    photographs: &Photographs,
    progress: &Progress<'_>,
) -> Result<UncalibratedImageCalibration, ColourCalibrationError> {
    calibrate_uncalibrated_images_at_views(
        coarse_demo(),
        &photographs.views(),
        test_pool(),
        &settled(demo_calibration_without_image_0()),
        &UncalibratedImageCalibrationOptions::default(),
        progress,
    )
}

/// [`add_demo_image_0`] on [`mild_photographs`], run once.
fn mild_demo_image_0_added() -> &'static UncalibratedImageCalibration {
    static ADDED: OnceLock<UncalibratedImageCalibration> = OnceLock::new();
    ADDED.get_or_init(|| add_demo_image_0(mild_photographs(), &Progress::none()).unwrap())
}

#[test]
fn an_image_added_to_the_demo_scene_is_calibrated_with_its_clipped_samples_left_out() {
    use ImageCalibrationOutcome::{AlreadyCalibrated, NewlyCalibrated};
    // Image 0 is 0.35 stops brighter than the common space.
    let truth = demo_truth(0.35);
    let joint = demo_calibration_without_image_0();
    let mild = mild_demo_image_0_added();
    assert!(!joint.model.images()[0].calibrated);
    assert!(joint.model.images()[1..].iter().all(|r| r.calibrated));
    assert_eq!(mild.image_outcomes[0], NewlyCalibrated);
    assert_eq!(mild.image_outcomes[1..], [AlreadyCalibrated; 4]);
    assert_eq!(bits(&mild.model, 1..5), bits(&joint.model, 1..5));
    let expected = truth_in_frame(&truth, &joint.model, |_| true, 0);
    let error = record_error(&mild.model, 0, expected);
    assert!(error < 0.03, "image 0 is {error} stops off");
    assert!(mild.point_count > 50, "{}", mild.point_count);
    assert_eq!(mild.observation_count, mild.point_count);
    assert!(
        mild.clipped_texel_count < 25,
        "{}",
        mild.clipped_texel_count
    );

    // 2.6 stops brighter, half of the texels image 0's views share with
    // the calibrated views are blown out to 255. They are left out and
    // counted, and the record is recovered; a gain read with them in would
    // come out low.
    let truth = demo_truth(2.6);
    let bright = add_demo_image_0(bright_photographs(), &Progress::none()).unwrap();
    assert_eq!(bright.common_texel_count, mild.common_texel_count);
    let share = bright.clipped_texel_count as f64 / bright.common_texel_count as f64;
    assert!(
        (0.4..0.65).contains(&share),
        "{share} of the texels clipped"
    );
    // Views left with too few texels are not used.
    assert!(bright.observation_count < mild.observation_count);
    assert_eq!(bright.image_outcomes[0], NewlyCalibrated);
    let expected = truth_in_frame(&truth, &joint.model, |_| true, 0);
    let error = record_error(&bright.model, 0, expected);
    assert!(error < 0.03, "image 0 is {error} stops off");
}

#[test]
fn calibrating_an_added_image_reports_its_phases_and_counts_and_stops_when_cancelled() {
    let events = std::sync::Mutex::new(Vec::<String>::new());
    let counts = std::sync::Mutex::new(Vec::<(String, u64)>::new());
    let flag = AtomicBool::new(false);
    let cancel_at_fit = AtomicBool::new(false);
    let sink = |event: Event<'_>| match event {
        Event::Enter { phase, .. } => {
            events.lock().unwrap().push(phase.to_owned());
            if phase == "fit colour records" && cancel_at_fit.load(Ordering::Relaxed) {
                flag.store(true, Ordering::Relaxed);
            }
        }
        Event::Count { done, unit, .. } => counts.lock().unwrap().push((unit.to_owned(), done)),
        _ => {}
    };
    let progress = Progress::to(&sink).cancelled_by(&flag);
    add_demo_image_0(mild_photographs(), &progress).unwrap();
    {
        let events = events.lock().unwrap();
        let render = events.iter().position(|e| e == "render tiles").unwrap();
        let fit = events.iter().position(|e| e == "fit colour records");
        assert!(render < fit.unwrap(), "{events:?}");
        let counts = counts.lock().unwrap();
        let points: Vec<u64> = (counts.iter().filter(|c| c.0 == "points"))
            .map(|c| c.1)
            .collect();
        assert!(points.len() >= 2 && points.windows(2).all(|w| w[0] < w[1]));
        // One image was not calibrated, and it was fitted.
        let images: Vec<u64> = (counts.iter().filter(|c| c.0 == "images"))
            .map(|c| c.1)
            .collect();
        assert_eq!(images, [1]);
    }
    // Cancelled when the fit begins: the render is done and no image is
    // fitted.
    counts.lock().unwrap().clear();
    cancel_at_fit.store(true, Ordering::Relaxed);
    assert_eq!(
        add_demo_image_0(mild_photographs(), &progress),
        Err(ColourCalibrationError::Cancelled)
    );
    assert!(counts.lock().unwrap().iter().all(|c| c.0 != "images"));
    // Cancelled before it starts: nothing is rendered.
    counts.lock().unwrap().clear();
    assert_eq!(
        add_demo_image_0(mild_photographs(), &progress),
        Err(ColourCalibrationError::Cancelled)
    );
    assert!(counts.lock().unwrap().is_empty());
}

#[test]
fn a_model_or_views_that_do_not_fit_the_reconstruction_are_errors() {
    let recon = demo_recon();
    let views = plain_photographs().views();
    let run = |model: &ColourModel,
               sets: &[u32],
               leftover: [f32; 2],
               options: UncalibratedImageCalibrationOptions,
               views: &[Option<ProjectedImage<'_>>]| {
        calibrate_uncalibrated_images_at_views(
            recon,
            views,
            test_pool(),
            &SettledColourCalibration {
                model,
                image_connected_sets: sets,
                held_out_leftover_common_stops: leftover[0],
                held_out_leftover_chromatic_stops: leftover[1],
                held_out_record_variance_ratios: [0.02; 2],
                view_direction_terms: None,
            },
            &options,
            &Progress::none(),
        )
    };
    let default = UncalibratedImageCalibrationOptions::default();
    let model = ColourModel::identity(5, 1);
    let fewer = ColourModel::identity(4, 1);
    assert_eq!(
        run(&fewer, &[0; 4], [0.1; 2], default, &views),
        Err(ColourCalibrationError::ModelSize {
            model_images: 4,
            model_cameras: 1,
            images: 5,
            cameras: 1
        })
    );
    let more_cameras = ColourModel::identity(5, 2);
    assert!(matches!(
        run(&more_cameras, &[0; 5], [0.1; 2], default, &views),
        Err(ColourCalibrationError::ModelSize {
            model_cameras: 2,
            ..
        })
    ));
    assert_eq!(
        run(&model, &[0; 6], [0.1; 2], default, &views),
        Err(ColourCalibrationError::ConnectedSetCount { sets: 6, images: 5 })
    );
    assert!(matches!(
        run(&model, &[0; 5], [f32::NAN; 2], default, &views),
        Err(ColourCalibrationError::HeldOutLeftover {
            part: ImageRecordPart::ExposureOffset,
            ..
        })
    ));
    let bad = UncalibratedImageCalibrationOptions {
        trim_share: 0.0,
        ..default
    };
    assert!(matches!(
        run(&model, &[0; 5], [0.1; 2], bad, &views),
        Err(ColourCalibrationError::Options { .. })
    ));
    assert_eq!(
        run(&model, &[0; 5], [0.1; 2], default, &views[..4]),
        Err(ColourCalibrationError::ViewCount {
            views: 4,
            images: 5
        })
    );
    // A model with no calibrated image has nothing to compare with: every
    // image stays not calibrated, which is not an error.
    let none = run(&model, &[0; 5], [0.1; 2], default, &views).unwrap();
    assert_eq!(
        none.image_outcomes,
        vec![ImageCalibrationOutcome::NotCalibrated; 5]
    );
    assert!(none.model.is_identity());
    assert_eq!((none.point_count, none.common_texel_count), (0, 0));
}

#[test]
fn images_withheld_from_seoul_bull_s_calibration_and_added_agree_with_calibrating_all() {
    let (_dir, recon) = seoul_bull_copy();
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    let options = ColourCalibrationOptions::default();
    let read = read_photographs(&recon, &cache, None, &Progress::none()).unwrap();
    let views = read.available_views();
    assert!(views.iter().all(|view| view.is_some()));
    // Every image calibrated together, and the same with three withheld.
    let all = seoul_bull_calibration();
    let withheld = [2usize, 9, 14];
    let mut without = views.clone();
    for &image in &withheld {
        without[image] = None;
    }
    let joint = calibrate_colour_model_at_views(
        &recon,
        &without,
        None,
        test_pool(),
        &options,
        &Progress::none(),
    )
    .unwrap();
    for (image, record) in joint.model.images().iter().enumerate() {
        assert_eq!(record.calibrated, !withheld.contains(&image));
    }
    // The three added through the photograph cache, which decodes what the
    // fit reads.
    let added = calibrate_uncalibrated_images(
        &recon,
        &cache,
        test_pool(),
        &settled(&joint),
        &UncalibratedImageCalibrationOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(bits(&added.model, 0..2), bits(&joint.model, 0..2));
    assert_eq!(added.model.vignetting(), joint.model.vignetting());
    assert_eq!(added.image_connected_sets, vec![0; 17]);
    assert!(added.clipped_texel_count > 0);
    // The two calibrations' frames differ by a constant per channel, read
    // on the fourteen images both calibrated jointly. In the frame of the
    // calibration of all seventeen, each added record is within 0.05 stops
    // of the record that calibration gave the image: 0.028, 0.008 and
    // 0.026 stops. Without the point's own term taken from each view's
    // gain they are 0.058, 0.074 and 0.070.
    let mut worst = 0.0_f32;
    for &image in &withheld {
        assert_eq!(
            added.image_outcomes[image],
            ImageCalibrationOutcome::NewlyCalibrated
        );
        let errors = added.image_record_standard_errors[image].to_array();
        for (error, leftover) in errors.into_iter().zip(floors(&joint)) {
            assert!(error < 0.25 * leftover);
        }
        let expected = truth_in_frame(&all.model, &joint.model, |_| true, image);
        let difference = record_error(&added.model, image, expected);
        worst = worst.max(difference);
    }
    assert!(worst < 0.05, "an added record is {worst} stops off");
    // A joint calibration's own records move too when three images are
    // withheld from it: by up to 0.038 stops for the fourteen, once the two
    // are in one frame. How far depends on the photographs' decoder: with up
    // to every byte of the photographs moved by one level at random it is up
    // to 0.062, so the bound is above that. This assertion fails only where
    // the records depend about twice as much on which images are given; the
    // narrower bound above is the one that tests how an image is added.
    for image in (0..17).filter(|image| !withheld.contains(image)) {
        let expected = truth_in_frame(&all.model, &joint.model, |_| true, image);
        let moved = record_error(&joint.model, image, expected);
        assert!(moved < 0.07, "image {image} moved by {moved} stops");
    }
}
