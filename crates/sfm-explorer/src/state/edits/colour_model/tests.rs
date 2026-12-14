// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour model's three edits: the versions they push, their labels and
//! Action Log sentences for one and for many, undo and redo, their refusals,
//! and a calibration that changes nothing. They run on the demo scene, whose
//! five photographs are given an exposure each, so a calibration has
//! something to find.

use std::sync::{Arc, OnceLock};

use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::reconstruction::colour_model::{
    srgb_decode, srgb_encode, ColourCalibration, ColourCalibrationOptions, ColourCalibrationState,
    ColourModel, DroppedColourModel, ImageCalibrationOutcome, ImageColourRecord, StoredColourModel,
    UncalibratedImageCalibration, UncalibratedImageReason,
};
use sfmtool_core::SfmrReconstruction;

use super::{
    colour_model_state, dropped_text, images_not_calibrated_text, joint_label, joint_text,
    ColourCalibrationKind,
};
use crate::scene::{ReconId, SceneNode};
use crate::state::AppState;

/// The exposure, in stops, each of the demo scene's five photographs is
/// given: what a joint calibration finds, recentred.
const EXPOSURES: [f32; 5] = [0.3, -0.4, 0.1, -0.25, 0.2];

/// A state holding `recon`, a value of the demo scene's images, as its one
/// node, with the scene's photographs in the photograph cache, each brighter
/// by its [`EXPOSURES`] entry in linear light.
pub(crate) fn colour_state_of(recon: SfmrReconstruction) -> (AppState, ReconId) {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(recon));
    let id = state.selected_recon.expect("a selected reconstruction");
    let photographs = crate::test_support::demo_scene().scene.photographs();
    for (index, photograph) in photographs.iter().enumerate() {
        let gain = EXPOSURES[index].exp2();
        let data = photograph
            .data()
            .iter()
            .map(|&v| srgb_encode(srgb_decode(v) * gain).round().clamp(0.0, 255.0) as u8)
            .collect();
        let image = ImageU8::new(
            photograph.width(),
            photograph.height(),
            photograph.channels(),
            data,
        )
        .unwrap();
        state.insert_photograph(id, index, image);
    }
    (state, id)
}

/// [`colour_state_of`] the demo scene's value, which holds the identity
/// colour model.
pub(crate) fn colour_state() -> (AppState, ReconId) {
    colour_state_of(crate::test_support::demo_scene().recon.clone())
}

/// The demo scene's value with its colour model calibrated jointly by the
/// edit, once for the test binary.
pub(crate) fn calibrated_demo() -> &'static SfmrReconstruction {
    static CALIBRATED: OnceLock<SfmrReconstruction> = OnceLock::new();
    CALIBRATED.get_or_init(|| {
        let (mut state, id) = colour_state();
        run(&mut state, id, Some(ColourCalibrationKind::Joint));
        let (text, failed) = newest(&state);
        assert!(!failed, "{text}");
        state.scene[0].recon().clone()
    })
}

/// `recon`, whose colour model is calibrated, with `images` reset to not
/// calibrated and every other part of the stored model as it was.
pub(crate) fn with_images_not_calibrated(
    recon: &SfmrReconstruction,
    images: &[usize],
) -> SfmrReconstruction {
    let stored = recon.colour_model();
    let mut records = stored.model().images().to_vec();
    let mut errors = stored.image_record_standard_errors_stops_rgb().to_vec();
    for &image in images {
        records[image] = ImageColourRecord::IDENTITY;
        errors[image] = [f32::NAN; 3];
    }
    let model = ColourModel::new(records, stored.model().vignetting().to_vec()).unwrap();
    let reset = StoredColourModel::new(model, errors, stored.calibration().cloned()).unwrap();
    recon.with_colour_model(reset).unwrap()
}

/// The newest Action Log entry's text and whether it failed.
fn newest(state: &AppState) -> (String, bool) {
    let entry = state.action_log.entries().next_back().expect("an entry");
    (entry.text.clone(), entry.failed)
}

/// The colour model the node holds at its cursor.
fn model(state: &AppState) -> StoredColourModel {
    state.scene[0].recon().colour_model().clone()
}

/// How many images the node's colour model holds as calibrated.
fn calibrated_images(state: &AppState) -> usize {
    (model(state).model().images().iter())
        .filter(|record| record.calibrated)
        .count()
}

/// Start the calibration of `kind`, or the drop where `kind` is `None`, on
/// `id`, and drive it to its end.
fn run(state: &mut AppState, id: ReconId, kind: Option<ColourCalibrationKind>) {
    match kind {
        Some(kind) => state.start_calibrate_colour_model(id, kind),
        None => state.start_drop_colour_model(id),
    }
    .expect("not refused");
    state.finish_background_tasks();
}

/// The bits of every value of a stored colour model, for comparing two of
/// them bit for bit.
fn bits(model: &StoredColourModel) -> Vec<u32> {
    let columns = model.to_columns();
    (columns.image_exposure_offsets.iter())
        .chain(&columns.image_channel_offsets_rgb)
        .chain(&columns.image_record_standard_errors_rgb)
        .chain(&columns.camera_vignetting_rgb_r2_r4_r6)
        .chain(&columns.camera_vignetting_covered_radii)
        .map(|v| v.to_bits())
        .collect()
}

/// The joint calibration pushes one version holding a calibrated model, its
/// label carrying the images calibrated and the held-out leftover and its
/// entry the points it was fitted from; no point moves; undo gives back the
/// identity model it replaced and redo the calibrated one, bit for bit; and
/// a second run, which finds the same model, pushes no version.
#[test]
fn the_joint_calibration_is_an_undoable_version_with_its_leftover_in_the_label() {
    let (mut state, id) = colour_state();
    let before = model(&state);
    let points = state.scene[0].recon().point_set.points.clone();
    assert!(before.is_identity());

    run(&mut state, id, Some(ColourCalibrationKind::Joint));
    let (text, failed) = newest(&state);
    assert!(!failed, "{text}");
    let versions = state.scene[0].history.versions();
    assert_eq!(versions.len(), 2);
    let label = &state.scene[0].history.current_version().label;
    assert!(
        label.starts_with(
            "Calibrated the colour model of demo: 5 of 5 images, held-out leftover R 0."
        ),
        "{label}"
    );
    assert!(label.ends_with(" stops"), "{label}");
    assert!(
        text.starts_with(&format!("{label}, from ")) && text.contains(" observations in "),
        "{text}"
    );
    assert!(
        text.ends_with(&format!(
            " ({} \u{2192} {})",
            versions[0].serial, versions[1].serial
        )),
        "{text}"
    );
    let after = model(&state);
    assert_eq!(calibrated_images(&state), 5);
    let record = after.calibration().expect("a calibration record");
    assert!(label.contains(&super::stops(record.held_out_leftover_stops_rgb)));
    // The brightest photograph is calibrated brighter than the darkest.
    let exposure = |image: usize| after.model().images()[image].exposure_offset;
    assert!(exposure(0) > exposure(1) + 0.5, "{after:?}");
    assert_eq!(state.scene[0].recon().point_set.points, points);

    state.undo(id).expect("one version to undo");
    assert_eq!(bits(&model(&state)), bits(&before));
    assert!(model(&state).is_identity());
    state.redo(id).expect("one version to redo");
    assert_eq!(bits(&model(&state)), bits(&after));
    assert_eq!(model(&state), after);

    run(&mut state, id, Some(ColourCalibrationKind::Joint));
    let (text, failed) = newest(&state);
    assert!(!failed, "{text}");
    assert!(text.ends_with("; the colour model is unchanged"), "{text}");
    assert_eq!(state.scene[0].history.versions().len(), 2);
}

/// Calibrating the images not calibrated, two of them reset on the
/// calibrated value, pushes one version that calibrates them and holds every
/// other record and the vignetting bit for bit; its label and entry count
/// the images; undo gives back the model with the two not calibrated.
#[test]
fn the_images_not_calibrated_are_calibrated_and_the_rest_kept_bit_for_bit() {
    let reset = with_images_not_calibrated(calibrated_demo(), &[0, 3]);
    let (mut state, id) = colour_state_of(reset);
    let before = model(&state);
    assert_eq!(calibrated_images(&state), 3);

    run(
        &mut state,
        id,
        Some(ColourCalibrationKind::ImagesNotCalibrated),
    );
    let (text, failed) = newest(&state);
    assert!(!failed, "{text}");
    assert_eq!(state.scene[0].history.versions().len(), 2);
    assert_eq!(
        state.scene[0].history.current_version().label,
        "Calibrated 2 images of demo that were not calibrated"
    );
    assert!(
        text.starts_with(
            "Calibrated 2 images of demo that were not calibrated: judged against the \
             held-out leftover R 0."
        ),
        "{text}"
    );
    assert!(
        text.contains(" stops, 3 images calibrated already ("),
        "{text}"
    );
    assert_eq!(calibrated_images(&state), 5);
    let after = model(&state);
    for image in [1, 2, 4] {
        assert_eq!(
            after.model().images()[image],
            before.model().images()[image],
            "image {image}"
        );
    }
    assert_eq!(after.model().vignetting(), before.model().vignetting());

    state.undo(id).expect("one version to undo");
    assert_eq!(bits(&model(&state)), bits(&before));
    state.redo(id).expect("one version to redo");
    assert_eq!(bits(&model(&state)), bits(&after));
}

/// Dropping the calibrated model pushes one version holding the identity
/// model, and undo gives the calibrated model back bit for bit.
#[test]
fn the_drop_leaves_the_identity_model_and_its_undo_restores_the_model() {
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    let before = model(&state);
    run(&mut state, id, None);
    let (text, failed) = newest(&state);
    assert!(!failed, "{text}");
    assert_eq!(
        state.scene[0].history.current_version().label,
        "Dropped the colour model of demo"
    );
    assert!(
        text.starts_with("Dropped the colour model of demo: 5 of 5 images were calibrated and "),
        "{text}"
    );
    assert!(model(&state).is_identity());
    state.undo(id).expect("one version to undo");
    assert_eq!(bits(&model(&state)), bits(&before));
    assert_eq!(model(&state), before);
}

/// Each edit is refused, in the sentence its greyed menu entry carries: on
/// the identity model the calibration of the images not calibrated in the
/// core's words and the drop; on a model with every image calibrated the
/// former again; and on a node with no patch frames both calibrations. A
/// refused start logs a failure and pushes nothing.
#[test]
fn each_edit_is_refused_in_its_greyed_entry_s_sentence() {
    use ColourCalibrationKind::{ImagesNotCalibrated, Joint};
    let (mut state, id) = colour_state();
    assert_eq!(state.calibrate_colour_model_refusal(id, Joint), None);
    let why = state
        .calibrate_colour_model_refusal(id, ImagesNotCalibrated)
        .expect("no calibrated image");
    assert!(
        why.starts_with("The colour model has no calibrated image") && why.ends_with('.'),
        "{why}"
    );
    let refused = state
        .start_calibrate_colour_model(id, ImagesNotCalibrated)
        .expect_err("refused");
    assert_eq!(
        refused,
        format!("Calibrate images not calibrated of demo refused: {why}")
    );
    assert!(newest(&state).1, "the refusal is logged as a failure");
    assert_eq!(
        state.drop_colour_model_refusal(id).as_deref(),
        Some(
            "demo holds the identity colour model: no image is calibrated and no camera has \
             a vignetting curve."
        )
    );
    assert!(state.start_drop_colour_model(id).is_err());
    assert_eq!(state.scene[0].history.versions().len(), 1);

    let (state, id) = colour_state_of(calibrated_demo().clone());
    assert_eq!(
        state
            .calibrate_colour_model_refusal(id, ImagesNotCalibrated)
            .as_deref(),
        Some("Every one of the 5 images of demo is calibrated already.")
    );
    assert_eq!(state.drop_colour_model_refusal(id), None);

    let mut state = AppState::new();
    state.append_node(crate::scene_graph::tests::resectable_node(
        "/runs/run_a.sfmr",
    ));
    let id = state.scene[0].id;
    for kind in [Joint, ImagesNotCalibrated] {
        let why = state
            .calibrate_colour_model_refusal(id, kind)
            .expect("no patch frames");
        assert!(why.contains("carry no patch frame"), "{why}");
    }
}

/// A photograph that cannot be read fails the run, naming the image, and
/// pushes no version.
#[test]
fn a_photograph_that_cannot_be_read_fails_the_calibration() {
    let (mut state, id) = colour_state();
    // An empty cache, and the demo's workspace holds no files.
    state.photographs = Arc::new(sfmtool_core::camera::PhotographCache::new(
        sfmtool_core::camera::PhotographCacheOptions::default(),
    ));
    run(&mut state, id, Some(ColourCalibrationKind::Joint));
    let (text, failed) = newest(&state);
    assert!(failed, "{text}");
    assert!(
        text.starts_with("Calibrate colour model of demo refused: Cannot read "),
        "{text}"
    );
    assert_eq!(state.scene[0].history.versions().len(), 1);
}

/// A joint calibration's report with `calibrated` of `images` images
/// calibrated, from `points` points, without running one.
fn joint_report(images: usize, calibrated: usize, points: usize) -> ColourCalibration {
    let records = (0..images)
        .map(|i| ImageColourRecord {
            calibrated: i < calibrated,
            ..ImageColourRecord::IDENTITY
        })
        .collect();
    ColourCalibration {
        model: ColourModel::new(records, Vec::new()).unwrap(),
        state: if calibrated > 0 {
            ColourCalibrationState::Calibrated
        } else {
            ColourCalibrationState::NotCalibrated
        },
        image_connected_sets: vec![0; images],
        image_observation_counts: vec![1; images],
        point_count: points,
        observation_count: points,
        common_texel_count: 0,
        clipped_texel_count: 0,
        held_out_leftover_stops_rgb: [0.0864, 0.075, 0.1126],
        held_out_leftover_common_stops: 0.05,
        held_out_leftover_chromatic_stops: 0.04,
        uncorrected_spread_stops_rgb: [0.5; 3],
        image_record_standard_errors_stops_rgb: vec![[0.01; 3]; images],
        rounds: points,
        options: ColourCalibrationOptions::default(),
    }
}

/// The joint calibration's label and entry read correctly for one and for
/// many, and say so where no image was calibrated.
#[test]
fn the_joint_calibration_s_words_read_for_one_and_for_many() {
    assert_eq!(
        joint_text("bull", &joint_report(1, 1, 1)),
        "Calibrated the colour model of bull: 1 of 1 image, held-out leftover R 0.086, \
         G 0.075, B 0.113 stops, from 1 point and 1 observation in 1 round"
    );
    assert_eq!(
        joint_text("bull", &joint_report(17, 15, 280)),
        "Calibrated the colour model of bull: 15 of 17 images, held-out leftover R 0.086, \
         G 0.075, B 0.113 stops, from 280 points and 280 observations in 280 rounds; 2 \
         images left not calibrated"
    );
    assert_eq!(
        joint_text("bull", &joint_report(17, 16, 2)),
        "Calibrated the colour model of bull: 16 of 17 images, held-out leftover R 0.086, \
         G 0.075, B 0.113 stops, from 2 points and 2 observations in 2 rounds; 1 image \
         left not calibrated"
    );
    let none = joint_report(3, 0, 0);
    assert_eq!(
        joint_label("bull", &none),
        "Calibrated the colour model of bull: no image calibrated"
    );
    assert_eq!(
        joint_text("bull", &none),
        "Calibrated the colour model of bull: no image calibrated, from 0 points and 0 \
         observations in 0 rounds; the colour model is the identity model"
    );
}

/// A calibration of the images not calibrated whose images came to
/// `outcomes`, those left not calibrated for `reasons`.
fn images_report(
    outcomes: &[ImageCalibrationOutcome],
    reasons: &[Option<UncalibratedImageReason>],
) -> UncalibratedImageCalibration {
    let n = outcomes.len();
    UncalibratedImageCalibration {
        model: ColourModel::identity(n, 0),
        image_outcomes: outcomes.to_vec(),
        not_calibrated_reasons: reasons.to_vec(),
        image_connected_sets: vec![0; n],
        image_observation_counts: vec![0; n],
        point_count: 0,
        observation_count: 0,
        common_texel_count: 0,
        clipped_texel_count: 0,
        image_record_standard_errors_stops_rgb: vec![[0.0; 3]; n],
        held_out_leftover_stops_rgb: [0.0864, 0.075, 0.1126],
        options: ColourCalibrationOptions::default(),
    }
}

/// The entry of a calibration of the images not calibrated reads correctly
/// for one and for many, names the reasons the report gives for each image
/// left not calibrated, and leaves out a count of zero.
#[test]
fn the_images_not_calibrated_words_read_for_one_and_for_many() {
    use ImageCalibrationOutcome::{AlreadyCalibrated, NewlyCalibrated, NotCalibrated};
    let standard_error = UncalibratedImageReason::StandardError {
        channel: 2,
        standard_error_stops: 0.2,
        held_out_leftover_stops: 0.1,
    };
    let no_view = UncalibratedImageReason::NoComparableView;
    assert_eq!(
        images_not_calibrated_text(
            "bull",
            &images_report(&[NewlyCalibrated, AlreadyCalibrated], &[None, None])
        ),
        "Calibrated 1 image of bull that was not calibrated: judged against the held-out \
         leftover R 0.086, G 0.075, B 0.113 stops, 1 image calibrated already"
    );
    assert_eq!(
        images_not_calibrated_text(
            "bull",
            &images_report(
                &[
                    NewlyCalibrated,
                    NewlyCalibrated,
                    NotCalibrated,
                    NotCalibrated,
                    NotCalibrated,
                    AlreadyCalibrated,
                    AlreadyCalibrated,
                ],
                &[
                    None,
                    None,
                    Some(no_view),
                    Some(standard_error),
                    Some(standard_error),
                    None,
                    None,
                ],
            )
        ),
        "Calibrated 2 images of bull that were not calibrated: judged against the held-out \
         leftover R 0.086, G 0.075, B 0.113 stops, 3 images left not calibrated (1 with no \
         view that can be compared with calibrated views, 2 whose record's standard error \
         is not below the held-out leftover), 2 images calibrated already"
    );
    assert_eq!(
        images_not_calibrated_text("bull", &images_report(&[NotCalibrated], &[Some(no_view)])),
        "Calibrated no image of bull: judged against the held-out leftover R 0.086, G 0.075, \
         B 0.113 stops, 1 image left not calibrated (1 with no view that can be compared \
         with calibrated views)"
    );
}

/// The drop's entry reads correctly for one and for many.
#[test]
fn the_drop_s_words_read_for_one_and_for_many() {
    let dropped = |calibrated_images, cameras_with_vignetting| DroppedColourModel {
        calibrated_images,
        cameras_with_vignetting,
    };
    assert_eq!(
        dropped_text("bull", 1, 1, dropped(1, 1)),
        "Dropped the colour model of bull: 1 of 1 image was calibrated and 1 of 1 camera had \
         a vignetting curve"
    );
    assert_eq!(
        dropped_text("bull", 17, 2, dropped(16, 0)),
        "Dropped the colour model of bull: 16 of 17 images were calibrated and 0 of 2 \
         cameras had a vignetting curve"
    );
}

/// What the drop entry's hover text says of the model: the images
/// calibrated, for one and for many, with the leftover, or that none is.
#[test]
fn the_colour_model_s_state_reads_for_one_and_for_many() {
    let leftover = super::stops(
        calibrated_demo()
            .colour_model()
            .calibration()
            .expect("a record")
            .held_out_leftover_stops_rgb,
    );
    let state_of = |recon: SfmrReconstruction| colour_model_state(&SceneNode::demo(recon));
    assert_eq!(
        state_of(calibrated_demo().clone()),
        format!(
            "5 of 5 images are calibrated; the last joint calibration's held-out leftover is \
             {leftover}."
        )
    );
    assert_eq!(
        state_of(with_images_not_calibrated(calibrated_demo(), &[0, 1, 2, 3])),
        format!(
            "1 of 5 images is calibrated; the last joint calibration's held-out leftover is \
             {leftover}."
        )
    );
    assert_eq!(
        state_of(crate::test_support::demo_scene().recon.clone()),
        "No image is calibrated."
    );
}
