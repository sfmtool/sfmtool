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
    srgb_decode, srgb_encode, CameraResponse, CameraVignetting, ColourCalibration,
    ColourCalibrationOptions, ColourCalibrationState, ColourModel, DroppedColourModel,
    ImageCalibrationOutcome, ImageColourRecord, ImageRecordPart, ImageRecordStandardErrors,
    StoredColourModel, UncalibratedImageCalibration, UncalibratedImageReason,
    UncalibratedResponseReason, ViewDirectionTermFigures, VignettingNotKeptReason,
};
use sfmtool_core::SfmrReconstruction;
use sfmtool_sfmr_format::{ViewDirectionStatus, ViewDirectionTermColumns};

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
    run(&mut state, id, None);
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
             a vignetting curve or a response."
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
/// calibrated, from `points` points, without running one, with one camera
/// whose response is not calibrated for want of data.
fn joint_report(images: usize, calibrated: usize, points: usize) -> ColourCalibration {
    with_responses(
        joint_report_of(images, calibrated, points),
        &[(
            CameraResponse::default(),
            Some(UncalibratedResponseReason::NoData),
        )],
    )
}

/// [`joint_report`] with a camera per entry of `responses`, each with its
/// response and the reason it is not calibrated, and with no data for a
/// vignetting curve.
fn with_responses(
    report: ColourCalibration,
    responses: &[(CameraResponse, Option<UncalibratedResponseReason>)],
) -> ColourCalibration {
    let no_data = (
        CameraVignetting::default(),
        Some(VignettingNotKeptReason::NoData),
    );
    let cameras: Vec<_> = (responses.iter())
        .map(|(response, reason)| (no_data, *response, *reason))
        .collect();
    with_cameras(report, &cameras)
}

/// One camera of a report: its vignetting with the reason it is not kept,
/// its response, and the reason that is not calibrated.
type ReportCamera = (
    (CameraVignetting, Option<VignettingNotKeptReason>),
    CameraResponse,
    Option<UncalibratedResponseReason>,
);

/// [`joint_report`] with a camera per entry of `cameras`.
fn with_cameras(report: ColourCalibration, cameras: &[ReportCamera]) -> ColourCalibration {
    let model = ColourModel::new(
        report.model.images().to_vec(),
        cameras.iter().map(|((curve, _), _, _)| *curve).collect(),
        cameras.iter().map(|(_, response, _)| *response).collect(),
    )
    .unwrap();
    let responses: Vec<_> = cameras.iter().map(|(_, _, reason)| reason).collect();
    ColourCalibration {
        model,
        camera_vignetting_log2_gains_at_covered_radii_rgb: vec![[-0.2; 3]; cameras.len()],
        camera_vignetting_standard_errors_stops_rgb: vec![[0.04; 3]; cameras.len()],
        camera_vignetting_f_values: vec![12.0; cameras.len()],
        camera_vignetting_p_values: vec![0.01; cameras.len()],
        camera_vignetting_reasons: cameras.iter().map(|((_, reason), _, _)| *reason).collect(),
        camera_response_coefficient_standard_errors: vec![0.5; responses.len()],
        camera_response_z_values: vec![3.5; responses.len()],
        camera_response_reasons: responses.into_iter().copied().collect(),
        ..report
    }
}

/// [`joint_report`] with no camera.
fn joint_report_of(images: usize, calibrated: usize, points: usize) -> ColourCalibration {
    let records = (0..images)
        .map(|i| ImageColourRecord {
            calibrated: i < calibrated,
            ..ImageColourRecord::IDENTITY
        })
        .collect();
    ColourCalibration {
        model: ColourModel::new(records, Vec::new(), Vec::new()).unwrap(),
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
        held_out_leftover_levels_rgb: [3.06, 2.52, 3.15],
        held_out_view_spread_common_stops: 0.045,
        held_out_view_spread_chromatic_stops: 0.036,
        held_out_record_variance_ratio_common: 0.03,
        held_out_record_variance_ratio_chromatic: 0.03,
        view_direction_term: None,
        point_view_direction_terms: Vec::new(),
        uncorrected_spread_stops_rgb: [0.5; 3],
        image_record_standard_errors: vec![
            ImageRecordStandardErrors {
                exposure_offset_stops: 0.01,
                channel_offset_stops: 0.01,
            };
            images
        ],
        camera_vignetting_log2_gains_at_covered_radii_rgb: Vec::new(),
        camera_vignetting_standard_errors_stops_rgb: Vec::new(),
        camera_vignetting_f_values: Vec::new(),
        camera_vignetting_p_values: Vec::new(),
        camera_vignetting_reasons: Vec::new(),
        camera_response_coefficient_standard_errors: Vec::new(),
        camera_response_z_values: Vec::new(),
        camera_response_reasons: Vec::new(),
        keep_passes: 1,
        judged_fit_returned: true,
        rounds: points,
        converged: true,
        options: ColourCalibrationOptions::default(),
    }
}

/// The joint calibration's label and entry read correctly for one and for
/// many, carry the leftover in stored levels and the response of each camera
/// with data, and say so where no image was calibrated.
#[test]
fn the_joint_calibration_s_words_read_for_one_and_for_many() {
    assert_eq!(
        joint_label("bull", &joint_report(1, 1, 1)),
        "Calibrated the colour model of bull: 1 of 1 image, held-out leftover R 0.086, \
         G 0.075, B 0.113 stops"
    );
    assert_eq!(
        joint_text("bull", &joint_report(1, 1, 1)),
        "Calibrated the colour model of bull: 1 of 1 image, held-out leftover R 0.086, \
         G 0.075, B 0.113 stops and R 3.1, G 2.5, B 3.2 stored levels, from 1 point and 1 \
         observation in 1 round; view-direction terms: at no point; vignetting kept: by no camera; response calibrated: by no \
         camera"
    );
    assert_eq!(
        joint_text("bull", &joint_report(17, 15, 280)),
        "Calibrated the colour model of bull: 15 of 17 images, held-out leftover R 0.086, \
         G 0.075, B 0.113 stops and R 3.1, G 2.5, B 3.2 stored levels, from 280 points and \
         280 observations in 280 rounds; view-direction terms: at no point; vignetting kept: by no camera; response \
         calibrated: by no camera; 2 images left not calibrated"
    );
    assert_eq!(
        joint_text("bull", &joint_report(17, 16, 2)),
        "Calibrated the colour model of bull: 16 of 17 images, held-out leftover R 0.086, \
         G 0.075, B 0.113 stops and R 3.1, G 2.5, B 3.2 stored levels, from 2 points and 2 \
         observations in 2 rounds; view-direction terms: at no point; vignetting kept: by no camera; response calibrated: by \
         no camera; 1 image left not calibrated"
    );
    let none = with_responses(
        joint_report_of(3, 0, 0),
        &[(
            CameraResponse::default(),
            Some(UncalibratedResponseReason::NoData),
        )],
    );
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

/// The joint calibration's entry says how many points have a view-direction
/// term and what is left with the terms and without them, in the words of
/// `sfm xform --calibrate-colour-model`.
#[test]
fn the_joint_calibration_s_entry_counts_the_points_with_a_view_direction_term() {
    let report = ColourCalibration {
        view_direction_term: Some(ViewDirectionTermFigures {
            leftover_stops: 0.0554,
            leftover_without_term_stops: 0.0816,
            coefficient_spread_stops: 0.15,
            gain_noise_factor: 1.5,
            min_views: 4,
            point_count: 114,
        }),
        ..joint_report(17, 17, 259)
    };
    let text = joint_text("bull", &report);
    assert!(
        text.contains(
            "in 259 rounds; view-direction terms: at 114 of 259 points, leftover 0.055 stops \
             with them and 0.082 without; vignetting kept: "
        ),
        "{text}"
    );
}

/// The joint calibration's entry gives each camera's response in the words
/// of `sfm xform --calibrate-colour-model`'s summary: the cameras whose
/// response it calibrated, with the stored level the curve reaches and its
/// `log2 w` there, for one and for several, and the cameras with data it
/// left not calibrated, with each reason; a camera with no data is left out.
#[test]
fn the_joint_calibration_s_entry_gives_each_camera_s_response() {
    let dino = CameraResponse {
        coefficient: -1.765,
        covered_level: 236.0,
        calibrated: true,
    };
    let kerry = CameraResponse {
        coefficient: -5.582,
        covered_level: 211.0,
        calibrated: true,
    };
    let not = |covered_level| CameraResponse {
        covered_level,
        ..CameraResponse::default()
    };
    let not_better = UncalibratedResponseReason::NotBetter {
        levels_without: 2.9433,
        levels_with: 2.9516,
    };
    let not_determined = UncalibratedResponseReason::NotDetermined {
        z: 1.366,
        min_z: 3.0,
        coefficient_standard_error: 1.039,
    };
    let text = |responses: &[(CameraResponse, Option<UncalibratedResponseReason>)]| {
        joint_text(
            "bull",
            &with_responses(joint_report_of(17, 17, 259), responses),
        )
    };
    let opening = "Calibrated the colour model of bull: 17 of 17 images, held-out leftover \
                   R 0.086, G 0.075, B 0.113 stops and R 3.1, G 2.5, B 3.2 stored levels, from \
                   259 points and 259 observations in 259 rounds; view-direction terms: at no point; vignetting kept: by no \
                   camera; ";
    assert_eq!(
        text(&[(dino, None)]),
        format!("{opening}response calibrated: camera 0 to stored level 236, -1.28 stops there")
    );
    assert_eq!(
        text(&[(not(208.0), Some(not_better))]),
        format!(
            "{opening}response calibrated: by no camera; response not calibrated: camera 0 \
             (not better: held-out leftover 2.95 stored levels with the response, not below \
             2.94 without)"
        )
    );
    assert_eq!(
        text(&[
            (not(0.0), Some(UncalibratedResponseReason::NoData)),
            (dino, None),
            (not(215.0), Some(not_determined)),
            (kerry, None),
            (not(240.0), Some(UncalibratedResponseReason::NotIncreasing)),
        ]),
        format!(
            "{opening}response calibrated: camera 1 to stored level 236, -1.28 stops there, \
             camera 3 to stored level 211, -2.38 stops there; response not calibrated: camera \
             2 (not determined: its coefficient is 1.37 standard errors from zero, under the \
             3 needed), \
             camera 4 (not increasing: the curve of a fit of its response is not strictly \
             increasing, so two stored levels would stand for one light)"
        )
    );
    // A camera one of whose fits did not converge, and one whose views are
    // in too few groups of photographs for a standard error, which is then
    // infinite.
    let too_few_groups = UncalibratedResponseReason::NotDetermined {
        z: 0.0,
        min_z: 3.0,
        coefficient_standard_error: f32::INFINITY,
    };
    assert_eq!(
        text(&[
            (not(220.0), Some(UncalibratedResponseReason::NotConverged)),
            (not(230.0), Some(too_few_groups)),
        ]),
        format!(
            "{opening}response calibrated: by no camera; response not calibrated: camera 0 \
             (not converged: a fit of its response did not meet the tolerance in the rounds \
             allowed), camera 1 (not determined: its views are in fewer than three groups of \
             photographs, too few for a standard error)"
        )
    );
}

/// The joint calibration's entry gives each camera's vignetting in the words
/// of `sfm xform --calibrate-colour-model`'s summary, before the responses:
/// the cameras that keep a curve, with the radius it reaches, and the
/// cameras with data that keep none, with each reason; a camera with no
/// data is left out.
#[test]
fn the_joint_calibration_s_entry_gives_each_camera_s_vignetting() {
    let curve = |covered_radius| CameraVignetting {
        coefficients_rgb: [[-0.5, 0.25, 0.0]; 3],
        covered_radius,
    };
    let none = CameraVignetting::default();
    let no_response = (
        CameraResponse::default(),
        Some(UncalibratedResponseReason::NoData),
    );
    let text = |curves: &[(CameraVignetting, Option<VignettingNotKeptReason>)]| {
        let cameras: Vec<ReportCamera> = (curves.iter())
            .map(|curve| (*curve, no_response.0, no_response.1))
            .collect();
        joint_text(
            "bull",
            &with_cameras(joint_report_of(17, 17, 259), &cameras),
        )
    };
    let opening = "Calibrated the colour model of bull: 17 of 17 images, held-out leftover \
                   R 0.086, G 0.075, B 0.113 stops and R 3.1, G 2.5, B 3.2 stored levels, from \
                   259 points and 259 observations in 259 rounds; view-direction terms: at no \
                   point; ";
    let closing = "; response calibrated: by no camera";
    assert_eq!(
        text(&[(curve(0.829), None)]),
        format!("{opening}vignetting kept: camera 0 to radius 0.83{closing}")
    );
    let not_determined = VignettingNotKeptReason::NotDetermined {
        f: 4.21,
        p: 0.3312,
        max_p: 0.05,
        standard_errors_stops_rgb: [0.01, 0.012, 0.02],
    };
    assert_eq!(
        text(&[(none, Some(not_determined))]),
        format!(
            "{opening}vignetting kept: by no camera; vignetting not kept: camera 0 (not \
             determined: its curve is not told from none, p 0.331, not under the 0.05 \
             needed){closing}"
        )
    );
    // Several cameras: two that keep a curve, one with no data, one whose
    // fits did not converge, and one whose views are in too few groups of
    // photographs, whose standard errors are then infinite.
    let too_few_groups = VignettingNotKeptReason::NotDetermined {
        f: 0.0,
        p: 1.0,
        max_p: 0.05,
        standard_errors_stops_rgb: [f32::INFINITY; 3],
    };
    assert_eq!(
        text(&[
            (curve(0.69), None),
            (none, Some(VignettingNotKeptReason::NoData)),
            (none, Some(VignettingNotKeptReason::NotConverged)),
            (curve(0.684), None),
            (none, Some(too_few_groups)),
        ]),
        format!(
            "{opening}vignetting kept: camera 0 to radius 0.69, camera 3 to radius 0.68; \
             vignetting not kept: camera 2 (not converged: a fit of its curve did not meet \
             the tolerance in the rounds allowed), camera 4 (not determined: its views are \
             in fewer than four groups of photographs, too few to tell a curve from \
             none){closing}"
        )
    );
}

/// Where the fit on every point ended on the most rounds allowed without
/// meeting its tolerance, the joint calibration's entry says so after the
/// rounds, in the words of `sfm xform --calibrate-colour-model`.
#[test]
fn the_joint_calibration_s_entry_says_when_the_fit_did_not_converge() {
    let report = ColourCalibration {
        rounds: 20,
        converged: false,
        ..joint_report(17, 17, 259)
    };
    assert_eq!(
        joint_text("bull", &report),
        "Calibrated the colour model of bull: 17 of 17 images, held-out leftover R 0.086, \
         G 0.075, B 0.113 stops and R 3.1, G 2.5, B 3.2 stored levels, from 259 points and 259 \
         observations in 20 rounds, the most allowed, without meeting the tolerance; \
         view-direction terms: at no point; vignetting kept: by no camera; response calibrated: by no camera"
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

/// The drop's entry reads correctly for one and for many.
#[test]
fn the_drop_s_words_read_for_one_and_for_many() {
    let dropped =
        |calibrated_images, cameras_with_vignetting, cameras_with_response| DroppedColourModel {
            calibrated_images,
            cameras_with_vignetting,
            cameras_with_response,
        };
    assert_eq!(
        dropped_text("bull", 1, 1, dropped(1, 1, 0)),
        "Dropped the colour model of bull: 1 of 1 image was calibrated, 1 of 1 camera had a \
         vignetting curve and 0 had a calibrated response"
    );
    assert_eq!(
        dropped_text("bull", 17, 2, dropped(16, 0, 1)),
        "Dropped the colour model of bull: 16 of 17 images were calibrated, 0 of 2 cameras \
         had a vignetting curve and 1 had a calibrated response"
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
