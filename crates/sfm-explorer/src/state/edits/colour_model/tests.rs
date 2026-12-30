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
    srgb_decode, srgb_encode, CameraResponse, ColourCalibrationOptions, ColourModel,
    ImageCalibrationOutcome, ImageColourRecord, ImageRecordPart, ImageRecordStandardErrors,
    StoredColourModel, UncalibratedImageCalibration, UncalibratedImageReason,
    ViewDirectionTermFigures,
};
use sfmtool_core::SfmrReconstruction;
use sfmtool_sfmr_format::{ViewDirectionStatus, ViewDirectionTermColumns};

use super::{colour_model_state, images_not_calibrated_text};
use crate::scene::{ReconId, SceneNode};
use crate::state::edits::{op_refusal, ConfiguredOp};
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
    for index in 0..EXPOSURES.len() {
        state.insert_photograph(id, index, exposed_photograph(index));
    }
    (state, id)
}

/// The demo scene's photograph `index`, brighter by its [`EXPOSURES`] entry
/// in linear light: what [`colour_state_of`] puts in the cache for it.
pub(crate) fn exposed_photograph(index: usize) -> ImageU8 {
    let photograph = &crate::test_support::demo_scene().scene.photographs()[index];
    let gain = EXPOSURES[index].exp2();
    let data = photograph
        .data()
        .iter()
        .map(|&v| srgb_encode(srgb_decode(v) * gain).round().clamp(0.0, 255.0) as u8)
        .collect();
    ImageU8::new(
        photograph.width(),
        photograph.height(),
        photograph.channels(),
        data,
    )
    .unwrap()
}

/// [`colour_state_of`] the demo scene's value, which holds the identity
/// colour model.
pub(crate) fn colour_state() -> (AppState, ReconId) {
    colour_state_of(crate::test_support::demo_scene().recon.clone())
}

/// The demo scene's value with its colour model calibrated by Calibrate Colour
/// Model, once for the test binary.
pub(crate) fn calibrated_demo() -> &'static SfmrReconstruction {
    static CALIBRATED: OnceLock<SfmrReconstruction> = OnceLock::new();
    CALIBRATED.get_or_init(|| {
        let (mut state, id) = colour_state();
        run_op(&mut state, id, &the_calibration());
        let (text, failed) = newest(&state);
        assert!(!failed, "{text}");
        state.scene[0].recon().clone()
    })
}

/// `recon`, whose colour model is calibrated, with the view-direction term
/// each entry of `terms` gives a point, by its index, and none on the others,
/// fitted from at least 4 views.
pub(crate) fn with_direction_terms(
    recon: &SfmrReconstruction,
    terms: &[(usize, [f32; 3])],
) -> SfmrReconstruction {
    let figures = ViewDirectionTermFigures {
        leftover_stops: 0.0625,
        leftover_without_term_stops: 0.125,
        coefficient_spread_stops: 0.25,
        gain_noise_factor: 1.5,
        min_views: 4,
        point_count: terms.len() as u64,
    };
    let model = (recon.colour_model())
        .with_view_direction_figures(Some(figures))
        .unwrap();
    let mut out = recon.with_colour_model(model).unwrap();
    let mut columns = ViewDirectionTermColumns::not_fitted(out.point_count());
    for &(point, term) in terms {
        columns.status[point] = ViewDirectionStatus::Fitted.code();
        for (axis, b) in term.into_iter().enumerate() {
            columns.coefficients[[point, axis]] = b;
        }
    }
    out.set_view_direction_terms(&columns).unwrap();
    out
}

/// `recon`, whose colour model is calibrated, with `images` reset to not
/// calibrated and every other part of the stored model as it was.
pub(crate) fn with_images_not_calibrated(
    recon: &SfmrReconstruction,
    images: &[usize],
) -> SfmrReconstruction {
    let stored = recon.colour_model();
    let mut records = stored.model().images().to_vec();
    let mut errors = stored.image_record_standard_errors().to_vec();
    for &image in images {
        records[image] = ImageColourRecord::IDENTITY;
        errors[image] = ImageRecordStandardErrors::NAN;
    }
    let model = ColourModel::new(
        records,
        stored.model().vignetting().to_vec(),
        stored.model().response().to_vec(),
    )
    .unwrap();
    let reset = StoredColourModel::new(model, errors, stored.calibration().cloned()).unwrap();
    recon.with_colour_model(reset).unwrap()
}

/// A calibrated response with a strong shoulder: `log2 w` falls to `-2`
/// stops at stored level 255, held from stored level 230.
pub(crate) const SHOULDER: CameraResponse = CameraResponse {
    coefficient: -2.0,
    covered_level: 230.0,
    calibrated: true,
};

/// `recon`'s colour model with every camera's response `response`, every
/// other part of the stored model as it was.
pub(crate) fn with_response(
    recon: &SfmrReconstruction,
    response: CameraResponse,
) -> SfmrReconstruction {
    let stored = recon.colour_model();
    let model = ColourModel::new(
        stored.model().images().to_vec(),
        stored.model().vignetting().to_vec(),
        vec![response; stored.model().response().len()],
    )
    .unwrap();
    let changed = StoredColourModel::new(
        model,
        stored.image_record_standard_errors().to_vec(),
        stored.calibration().cloned(),
    )
    .unwrap();
    recon.with_colour_model(changed).unwrap()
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

/// Drop Colour Model, which is an op.
fn the_drop() -> ConfiguredOp {
    ConfiguredOp::at_defaults(&sfmtool_ops::DropColourModel)
}

/// Calibrate Colour Model at its defaults, which is an op.
pub(crate) fn the_calibration() -> ConfiguredOp {
    ConfiguredOp::at_defaults(&sfmtool_ops::CalibrateColourModel)
}

/// Start `op` on `id`, and drive it to its end.
fn run_op(state: &mut AppState, id: ReconId, op: &ConfiguredOp) {
    state.start_op(id, op).expect("not refused");
    state.finish_background_tasks();
}

/// Start the calibration of the images not calibrated on `id`, and drive it to
/// its end.
fn run_images_not_calibrated(state: &mut AppState, id: ReconId) {
    state
        .start_calibrate_images_not_calibrated(id)
        .expect("not refused");
    state.finish_background_tasks();
}

/// The bits of every value of a stored colour model, for comparing two of
/// them bit for bit.
fn bits(model: &StoredColourModel) -> Vec<u32> {
    let columns = model.to_columns();
    (columns.image_exposure_offsets.iter())
        .chain(&columns.image_channel_offsets_rgb)
        .chain(&columns.image_exposure_offset_standard_errors)
        .chain(&columns.image_channel_offset_standard_errors)
        .chain(&columns.camera_vignetting_rgb_r2_r4_r6)
        .chain(&columns.camera_vignetting_covered_radii)
        .chain(&columns.camera_response_q2)
        .chain(&columns.camera_response_covered_levels)
        .map(|v| v.to_bits())
        .chain(columns.camera_response_status.iter().map(|&s| u32::from(s)))
        .collect()
}

/// The joint calibration pushes one version holding a calibrated model, its
/// label carrying the images calibrated and the held-out leftover and its
/// entry the points it was fitted from; no point moves; undo gives back the
/// identity model it replaced and redo the calibrated one, bit for bit; and
/// a second run, which finds the same model, says so and pushes a version that
/// holds it, as every finished run of an op does.
#[test]
fn the_joint_calibration_is_an_undoable_version_with_its_leftover_in_the_label() {
    let (mut state, id) = colour_state();
    let before = model(&state);
    let points = state.scene[0].recon().point_set.points.clone();
    assert!(before.is_identity());

    run_op(&mut state, id, &the_calibration());
    let (text, failed) = newest(&state);
    assert!(!failed, "{text}");
    let versions = state.scene[0].history.versions();
    assert_eq!(versions.len(), 2);
    let label = state.scene[0].history.current_version().label.clone();
    assert!(
        label.starts_with(
            "Calibrated the colour model of demo: 5 of 5 images, held-out leftover R 0."
        ),
        "{label}"
    );
    assert!(label.ends_with(" stops"), "{label}");
    assert!(
        text.starts_with(&format!("{label} and R "))
            && text.contains(" stored levels, from ")
            && text.contains(" observations in ")
            && text.contains("; vignetting kept: ")
            && text.contains("; response calibrated: "),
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

    run_op(&mut state, id, &the_calibration());
    let (text, failed) = newest(&state);
    assert!(!failed, "{text}");
    assert!(text.contains("; the colour model is unchanged"), "{text}");
    assert_eq!(state.scene[0].history.versions().len(), 3);
    assert_eq!(model(&state), after);
    // The Edit History panel shows the short label, not the sentence, and it says
    // that nothing changed.
    assert_eq!(
        state.scene[0].history.current_version().label,
        format!("{label}; the colour model is unchanged")
    );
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

    run_images_not_calibrated(&mut state, id);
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
             held-out leftover 0."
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
    assert_eq!(after.model().response(), before.model().response());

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
    run_op(&mut state, id, &the_drop());
    let (text, failed) = newest(&state);
    assert!(!failed, "{text}");
    assert_eq!(
        state.scene[0].history.current_version().label,
        "Dropped the colour model of demo"
    );
    assert!(
        text.starts_with("Dropped the colour model of demo: 5 of 5 images were calibrated, "),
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
    let (mut state, id) = colour_state();
    assert_eq!(op_refusal(&state.scene[0], None, &the_calibration()), None);
    let why = state
        .calibrate_images_not_calibrated_refusal(id)
        .expect("no calibrated image");
    assert!(
        why.starts_with("The colour model has no calibrated image") && why.ends_with('.'),
        "{why}"
    );
    let refused = state
        .start_calibrate_images_not_calibrated(id)
        .expect_err("refused");
    assert_eq!(
        refused,
        format!("Calibrate images not calibrated of demo refused: {why}")
    );
    assert!(newest(&state).1, "the refusal is logged as a failure");
    assert_eq!(
        op_refusal(&state.scene[0], None, &the_drop()).as_deref(),
        Some(
            "demo holds the identity colour model: no image is calibrated and no camera has \
             a vignetting curve or a response."
        )
    );
    assert!(state.start_op(id, &the_drop()).is_err());
    assert_eq!(state.scene[0].history.versions().len(), 1);

    let (state, id) = colour_state_of(calibrated_demo().clone());
    assert_eq!(
        state.calibrate_images_not_calibrated_refusal(id).as_deref(),
        Some("Every one of the 5 images of demo is calibrated already.")
    );
    assert_eq!(op_refusal(&state.scene[0], None, &the_drop()), None);

    let mut state = AppState::new();
    state.append_node(crate::scene_graph::tests::resectable_node(
        "/runs/run_a.sfmr",
    ));
    let id = state.scene[0].id;
    let refusals = [
        op_refusal(&state.scene[0], None, &the_calibration()),
        state.calibrate_images_not_calibrated_refusal(id),
    ];
    for why in refusals {
        let why = why.expect("no patch frames");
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
    run_op(&mut state, id, &the_calibration());
    let (text, failed) = newest(&state);
    assert!(failed, "{text}");
    assert!(
        text.starts_with("Calibrate colour model of demo refused: Cannot read "),
        "{text}"
    );
    assert_eq!(state.scene[0].history.versions().len(), 1);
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
        image_record_standard_errors: vec![
            ImageRecordStandardErrors {
                exposure_offset_stops: 0.0,
                channel_offset_stops: 0.0,
            };
            n
        ],
        held_out_leftover_common_stops: 0.0841,
        held_out_leftover_chromatic_stops: 0.0472,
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
        part: ImageRecordPart::ChannelOffsets,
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
         leftover 0.084 common and 0.047 chromatic stops, 1 image calibrated already"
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
         leftover 0.084 common and 0.047 chromatic stops, 3 images left not calibrated (1 with no \
         view that can be compared with calibrated views, 2 whose record's standard error \
         is not below the held-out leftover), 2 images calibrated already"
    );
    assert_eq!(
        images_not_calibrated_text("bull", &images_report(&[NotCalibrated], &[Some(no_view)])),
        "Calibrated no image of bull: judged against the held-out leftover 0.084 common and \
         0.047 chromatic stops, 1 image left not calibrated (1 with no view that can be compared \
         with calibrated views)"
    );
}

/// What the drop entry's hover text says of the model: the images
/// calibrated, for one and for many, with the leftover and the cameras with
/// a calibrated response, or that none is, with the cameras where some
/// camera's response is calibrated.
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
    let cameras = calibrated_demo().camera_count();
    assert_eq!(
        state_of(with_response(calibrated_demo(), CameraResponse::default())),
        format!(
            "5 of 5 images are calibrated; the last joint calibration's held-out leftover is \
             {leftover}; cameras with a calibrated response: 0 of {cameras}."
        )
    );
    let shoulder = with_response(calibrated_demo(), SHOULDER);
    assert_eq!(
        state_of(with_images_not_calibrated(&shoulder, &[0, 1, 2, 3])),
        format!(
            "1 of 5 images is calibrated; the last joint calibration's held-out leftover is \
             {leftover}; cameras with a calibrated response: {cameras} of {cameras}."
        )
    );
    // Every image not calibrated, so no calibration record, and every camera
    // with a calibrated response.
    let identity = crate::test_support::demo_scene().recon.clone();
    let model = ColourModel::new(
        identity.colour_model().model().images().to_vec(),
        identity.colour_model().model().vignetting().to_vec(),
        vec![SHOULDER; cameras],
    )
    .unwrap();
    let errors = vec![ImageRecordStandardErrors::NAN; model.images().len()];
    let responses_only = StoredColourModel::new(model, errors, None).unwrap();
    assert_eq!(
        state_of(identity.with_colour_model(responses_only).unwrap()),
        format!(
            "No image is calibrated; cameras with a calibrated response: {cameras} of {cameras}."
        )
    );
    assert_eq!(
        state_of(crate::test_support::demo_scene().recon.clone()),
        "No image is calibrated."
    );
}
