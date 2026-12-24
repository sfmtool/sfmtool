// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The patch atlas in the common colour space, the HUD's *Colour
//! Correction* box: which tiles are written through the colour model, that a
//! written tile is the core functions' output texel for texel, and that the
//! atlas follows the box and the model across the uploads and frames that
//! change them.
//!
//! The atlas is not a copy source, so the bytes are read from
//! `PatchResources::written_tiles`, what the last write of the atlas placed in
//! each slot.

use std::sync::Arc;

use ndarray::{Array2, Array4};
use sfmtool_core::reconstruction::colour_model::{
    CameraResponse, CameraVignetting, ColourCalibrationRecord, ColourModel, ImageColourRecord,
    ImageRecordStandardErrors, StoredColourCalibrationOptions, StoredColourModel,
};
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};

use super::super::super::SceneRenderer;
use super::super::Uploaded;
use super::{bundle, demo, device, sync, with_embedded_keypoints, with_patches, RECON, SILENT};

/// The tile edge of every fixture's bitmaps.
const R: usize = 8;

/// The images of the demo scene that are calibrated; the others are not.
const CALIBRATED: [bool; 8] = [true, true, true, true, true, true, false, false];

/// A response with a strong shoulder, so a decode and an encode through it
/// differ from the sRGB curve's above stored level 128.
const SHOULDER: CameraResponse = CameraResponse {
    coefficient: -2.0,
    covered_level: 230.0,
    calibrated: true,
};

/// A stored colour model of the demo scene's eight images and one camera:
/// each image of [`CALIBRATED`] with `record(image)`, the others not
/// calibrated, and the camera with `vignetting` and `response`.
fn stored_model(
    record: impl Fn(usize) -> ImageColourRecord,
    vignetting: CameraVignetting,
    response: CameraResponse,
) -> StoredColourModel {
    let records = (0..CALIBRATED.len())
        .map(|image| {
            if CALIBRATED[image] {
                ImageColourRecord {
                    calibrated: true,
                    ..record(image)
                }
            } else {
                ImageColourRecord::IDENTITY
            }
        })
        .collect();
    let model = ColourModel::new(records, vec![vignetting], vec![response]).unwrap();
    let errors = CALIBRATED
        .iter()
        .map(|&calibrated| {
            if calibrated {
                ImageRecordStandardErrors {
                    exposure_offset_stops: 0.01,
                    channel_offset_stops: 0.01,
                }
            } else {
                ImageRecordStandardErrors::NAN
            }
        })
        .collect();
    let calibration = ColourCalibrationRecord {
        image_connected_sets: vec![0; CALIBRATED.len()],
        point_count: 10,
        observation_count: 20,
        held_out_leftover_stops_rgb: [0.1; 3],
        held_out_leftover_levels_rgb: Some([5.0; 3]),
        held_out_leftover_common_stops: 0.1,
        held_out_leftover_chromatic_stops: 0.05,
        held_out_view_spread_common_stops: Some(0.09),
        held_out_view_spread_chromatic_stops: Some(0.045),
        held_out_record_variance_ratio_common: Some(0.02),
        held_out_record_variance_ratio_chromatic: Some(0.02),
        options: StoredColourCalibrationOptions {
            min_observations: 3,
            min_texels: 20,
            trim_share: 0.8,
            max_rounds: 10,
            tolerance_stops: 0.003,
            sampler: sfmtool_sfmr_format::ReadingSampler::PerView,
            anisotropic_threshold: Some(0.1),
        },
        colour_test: None,
        view_direction_term: None,
    };
    StoredColourModel::new(model, errors, Some(calibration)).unwrap()
}

/// A model no calibration would find, with a record per image that differs
/// from every other, vignetting and a response: each part of the correction
/// moves a texel. `stops` is added to every calibrated exposure, so two
/// values of it are two calibrations of the same scene.
fn model(stops: f32) -> StoredColourModel {
    stored_model(
        |image| ImageColourRecord {
            exposure_offset: 0.4 * image as f32 - 1.1 + stops,
            channel_offsets: [0.1, -0.15, 0.05],
            calibrated: true,
        },
        CameraVignetting {
            coefficients_rgb: [[-0.4, 0.05, 0.0], [-0.35, 0.04, 0.0], [-0.3, 0.03, 0.0]],
            covered_radius: 0.95,
        },
        SHOULDER,
    )
}

/// A model whose calibrated records are the identity, with no vignetting and
/// the shouldered response: a decode and an encode through one curve.
fn identity_records() -> StoredColourModel {
    stored_model(
        |_| ImageColourRecord::IDENTITY,
        CameraVignetting::default(),
        SHOULDER,
    )
}

/// The demo scene of `points` points, each with an `R × R` patch whose texels
/// vary, some of them without colour (alpha `0`) and some above the
/// response's start; a keypoint per observation spread over the photograph;
/// point `p`'s reference its observation `p % 2`; and the colour model
/// `colour`.
fn scene(points: usize, colour: StoredColourModel) -> SfmrReconstruction {
    let mut recon = with_embedded_keypoints(with_patches(
        demo(points),
        R,
        &vec![true; points],
        None,
        None,
    ));
    recon.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(Array4::from_shape_fn(
        (points, R, R, 4),
        |(p, y, x, c)| match c {
            3 if (x + y) % 7 == 0 => 0,
            3 => 255,
            _ => ((p * 37 + y * 29 + x * 13 + c * 61) % 256) as u8,
        },
    )));
    let rows = recon.point_set.tracks.len();
    recon.point_set.keypoints_xy = Some(Array2::from_shape_fn((rows, 2), |(k, axis)| {
        if axis == 0 {
            100.0 + 230.0 * (k % 8) as f32
        } else {
            60.0 + 130.0 * (k % 7) as f32
        }
    }));
    recon.point_set.reference_observations = Some((0..points).map(|p| (p % 2) as i32).collect());
    recon.with_colour_model(colour).unwrap()
}

/// Point `point`'s stored bitmap, row-major.
fn stored_tile(recon: &SfmrReconstruction, point: usize) -> Vec<u8> {
    let bitmaps = recon.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap();
    bitmaps
        .index_axis(ndarray::Axis(0), point)
        .iter()
        .copied()
        .collect()
}

/// The image and keypoint of point `point`'s reference observation.
fn reference(recon: &SfmrReconstruction, point: usize) -> (usize, [f32; 2]) {
    let set = &recon.point_set;
    let within = set.reference_observations.as_ref().unwrap()[point] as usize;
    let row = set.observation_offsets[point] + within;
    let keypoints = set.keypoints_xy.as_ref().unwrap();
    (
        set.tracks[row].image_index as usize,
        [keypoints[[row, 0]], keypoints[[row, 1]]],
    )
}

/// Point `point`'s tile in the common colour space, computed here from the
/// core functions alone: each texel with colour taken into the common space
/// through the reference photograph's record at its keypoint, encoded
/// through its camera's response, rounded and clamped; the alpha kept.
fn expected_tile(recon: &SfmrReconstruction, point: usize) -> Vec<u8> {
    let (image, keypoint) = reference(recon, point);
    let model = recon.colour_model().model();
    let camera = recon.image_set.images[image].camera_index as usize;
    let size = &recon.image_set.cameras[camera];
    let record = model
        .photograph_record(image, camera, size.width, size.height)
        .unwrap();
    let response = model.response()[camera];
    let stored = stored_tile(recon, point);
    stored
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|texel| {
            if texel[3] == 0 {
                return texel.to_vec();
            }
            let common = record.to_common_linear([texel[0], texel[1], texel[2]], keypoint);
            let stored = response.encode(common);
            let [r, g, b] = stored.map(|v| v.round().clamp(0.0, 255.0) as u8);
            vec![r, g, b, texel[3]]
        })
        .collect()
}

/// What the base's atlas holds in slot `slot`, as last written.
fn written(renderer: &SceneRenderer, slot: usize) -> &[u8] {
    &bundle(renderer)
        .patch
        .as_ref()
        .expect("an atlas")
        .written_tiles[slot]
}

/// Whether point `point`'s reference image is calibrated.
fn reference_calibrated(recon: &SfmrReconstruction, point: usize) -> bool {
    CALIBRATED[reference(recon, point).0]
}

/// One frame's uploads for the node, as `app.rs` runs them: the base, the
/// additions and the mask ([`sync`]), then the atlases' colours.
fn frame(
    renderer: &mut SceneRenderer,
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    edited: &EditedReconstruction,
) -> Uploaded {
    sync(renderer, device, queue, RECON, edited);
    renderer.follow_patch_colour(queue, RECON, edited, &SILENT)
}

/// With the box ticked, each patch whose reference photograph is calibrated
/// is written as the core functions give it, and differs from its stored
/// bitmap; each other patch is written as stored.
#[test]
fn a_ticked_box_writes_each_calibrated_patch_through_the_colour_model() {
    let (device, queue) = device();
    let recon = scene(12, model(0.0));
    let mut renderer = SceneRenderer::new();
    renderer.patch_colour_correction = true;
    renderer.upload_patches(&device, &queue, RECON, &recon, &SILENT);

    let mut corrected = 0;
    for point in 0..12 {
        let stored = stored_tile(&recon, point);
        if reference_calibrated(&recon, point) {
            assert_eq!(
                written(&renderer, point),
                expected_tile(&recon, point),
                "{point}"
            );
            assert_ne!(written(&renderer, point), stored, "{point} was not changed");
            corrected += 1;
        } else {
            assert_eq!(written(&renderer, point), stored, "{point}");
        }
    }
    assert!(corrected > 0 && corrected < 12, "{corrected} corrected");
}

/// A calibrated photograph whose record is the identity, with no vignetting,
/// is written byte for byte as stored, though its camera's response is not
/// the sRGB curve: the decode and the encode through one curve cancel.
#[test]
fn an_identity_record_writes_the_stored_bitmap_byte_for_byte() {
    let (device, queue) = device();
    let recon = scene(12, identity_records());
    let mut renderer = SceneRenderer::new();
    renderer.patch_colour_correction = true;
    renderer.upload_patches(&device, &queue, RECON, &recon, &SILENT);

    assert!(
        bundle(&renderer)
            .patch
            .as_ref()
            .unwrap()
            .coloured_through
            .is_some(),
        "the atlas was not written through the model"
    );
    for point in 0..12 {
        assert_eq!(
            written(&renderer, point),
            stored_tile(&recon, point),
            "{point}"
        );
    }
}

/// A patch whose reference image is not calibrated, and one whose bitmap is
/// not the render of one observation (reference `-1`), are written as stored
/// beside a calibrated patch that is not.
#[test]
fn a_patch_without_one_calibrated_photograph_is_written_as_stored() {
    let (device, queue) = device();
    let mut recon = scene(12, model(0.0));
    let calibrated = (0..12)
        .find(|&point| reference_calibrated(&recon, point))
        .unwrap();
    let not_calibrated = (0..12)
        .find(|&point| !reference_calibrated(&recon, point))
        .expect("a point whose reference image is not calibrated");
    let no_reference = (0..12)
        .find(|&point| point != calibrated && point != not_calibrated)
        .unwrap();
    recon.point_set.reference_observations.as_mut().unwrap()[no_reference] = -1;
    let mut renderer = SceneRenderer::new();
    renderer.patch_colour_correction = true;
    renderer.upload_patches(&device, &queue, RECON, &recon, &SILENT);

    assert_ne!(
        written(&renderer, calibrated),
        stored_tile(&recon, calibrated)
    );
    for point in [not_calibrated, no_reference] {
        assert_eq!(
            written(&renderer, point),
            stored_tile(&recon, point),
            "{point}"
        );
    }
}

/// With the box clear every patch is written as stored, and so is every
/// patch of a reconstruction with no calibrated image while it is ticked.
#[test]
fn a_clear_box_or_no_calibrated_image_writes_the_stored_bitmaps() {
    let (device, queue) = device();
    let calibrated = scene(6, model(0.0));
    let uncalibrated = calibrated
        .with_colour_model(StoredColourModel::identity(8, 1))
        .unwrap();
    for (name, recon, ticked) in [
        ("box clear", &calibrated, false),
        ("nothing calibrated", &uncalibrated, true),
    ] {
        let mut renderer = SceneRenderer::new();
        renderer.patch_colour_correction = ticked;
        renderer.upload_patches(&device, &queue, RECON, recon, &SILENT);
        let patch = bundle(&renderer).patch.as_ref().unwrap();
        assert!(patch.coloured_through.is_none(), "{name}");
        for point in 0..6 {
            assert_eq!(
                written(&renderer, point),
                stored_tile(recon, point),
                "{name} {point}"
            );
        }
    }
}

/// The atlas follows the box, a calibration, a drop of the model and an undo,
/// each on the frame it lands: the box by the frame's comparison, the others
/// by the upload of the base they come with, which keeps the atlas (the
/// bitmaps are the same column) and writes its tiles again.
#[test]
fn the_atlas_follows_the_box_a_calibration_a_drop_and_an_undo() {
    let (device, queue) = device();
    let first = Arc::new(scene(6, model(0.0)));
    let point = (0..6)
        .find(|&point| reference_calibrated(&first, point))
        .unwrap();
    let stored = stored_tile(&first, point);
    let mut renderer = SceneRenderer::new();
    let loaded = EditedReconstruction::new(Arc::clone(&first));
    assert_eq!(
        frame(&mut renderer, &device, &queue, &loaded),
        Uploaded::Reused
    );
    assert_eq!(written(&renderer, point), stored, "box clear");

    // Tick: the next frame writes the tiles through the model.
    renderer.patch_colour_correction = true;
    assert_eq!(
        frame(&mut renderer, &device, &queue, &loaded),
        Uploaded::Built(6)
    );
    assert_eq!(written(&renderer, point), expected_tile(&first, point));
    // And the frame after it writes nothing.
    assert_eq!(
        frame(&mut renderer, &device, &queue, &loaded),
        Uploaded::Reused
    );

    // A calibration: a new base with another model and the same bitmaps.
    let recalibrated = Arc::new(first.with_colour_model(model(0.5)).unwrap());
    assert!(Arc::ptr_eq(
        recalibrated
            .point_set
            .patch_bitmaps_y_x_rgba
            .as_ref()
            .unwrap(),
        first.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap(),
    ));
    let after = expected_tile(&recalibrated, point);
    assert_ne!(after, expected_tile(&first, point));
    frame(
        &mut renderer,
        &device,
        &queue,
        &EditedReconstruction::new(Arc::clone(&recalibrated)),
    );
    assert_eq!(written(&renderer, point), after, "the calibration");

    // A drop: the identity model, so every tile as stored.
    let dropped = Arc::new(
        recalibrated
            .with_colour_model(StoredColourModel::identity(8, 1))
            .unwrap(),
    );
    frame(
        &mut renderer,
        &device,
        &queue,
        &EditedReconstruction::new(dropped),
    );
    assert_eq!(written(&renderer, point), stored, "the drop");

    // An undo back to the first value.
    frame(&mut renderer, &device, &queue, &loaded);
    assert_eq!(
        written(&renderer, point),
        expected_tile(&first, point),
        "the undo"
    );

    // Clear: stored again.
    renderer.patch_colour_correction = false;
    frame(&mut renderer, &device, &queue, &loaded);
    assert_eq!(written(&renderer, point), stored, "the box cleared");
}

/// A new base whose point is rendered from another observation, with the
/// same bitmap column, writes that point's tile through its new reference's
/// photograph and keypoint.
#[test]
fn a_change_of_reference_writes_the_tile_through_the_new_reference() {
    let (device, queue) = device();
    let first = Arc::new(scene(6, model(0.0)));
    // A point both of whose observations are of calibrated images, with
    // different records.
    let point = (0..6)
        .find(|&point| {
            let set = &first.point_set;
            let rows = set.observation_offsets[point]..set.observation_offsets[point + 1];
            rows.clone().count() == 2
                && rows
                    .clone()
                    .all(|row| CALIBRATED[set.tracks[row].image_index as usize])
        })
        .expect("a point seen by two calibrated images");
    let mut moved = (*first).clone();
    let column = moved.point_set.reference_observations.as_mut().unwrap();
    column[point] = 1 - column[point];
    let moved = Arc::new(moved);
    assert_ne!(expected_tile(&moved, point), expected_tile(&first, point));

    let mut renderer = SceneRenderer::new();
    renderer.patch_colour_correction = true;
    frame(
        &mut renderer,
        &device,
        &queue,
        &EditedReconstruction::new(Arc::clone(&first)),
    );
    assert_eq!(written(&renderer, point), expected_tile(&first, point));
    frame(
        &mut renderer,
        &device,
        &queue,
        &EditedReconstruction::new(Arc::clone(&moved)),
    );
    assert_eq!(written(&renderer, point), expected_tile(&moved, point));
}

/// A point an edit replaced goes into the additions' own atlas, written
/// through the colour model as the base's are, and that atlas follows the box
/// too.
#[test]
fn the_additions_atlas_is_written_through_the_colour_model_and_follows_the_box() {
    let (device, queue) = device();
    let base = Arc::new(scene(6, model(0.0)));
    let point = (0..6)
        .find(|&point| reference_calibrated(&base, point))
        .unwrap();
    let mut edited = EditedReconstruction::new(Arc::clone(&base));
    let mut record = edited.point(point as u32).unwrap().to_record();
    record.point.position.x += 1.0;
    edited.replace_point(point as u32, record).unwrap();

    let mut renderer = SceneRenderer::new();
    renderer.patch_colour_correction = true;
    frame(&mut renderer, &device, &queue, &edited);
    let added = |renderer: &SceneRenderer| {
        bundle(renderer)
            .additions
            .as_ref()
            .and_then(|additions| additions.patch.as_ref())
            .expect("the addition's atlas")
            .written_tiles[0]
            .clone()
    };
    assert_eq!(added(&renderer), expected_tile(&base, point));

    renderer.patch_colour_correction = false;
    assert_eq!(
        frame(&mut renderer, &device, &queue, &edited),
        Uploaded::Built(7)
    );
    assert_eq!(added(&renderer), stored_tile(&base, point));
}
