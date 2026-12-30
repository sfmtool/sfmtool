// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Calibrate Colour Model on photographs of a known exposure each: the run is
//! the core step on the input merged, a second run finds the same model, the
//! settings the op takes and refuses, and its text.

use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock};

use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{Gamma, PhotographCache, PhotographCacheOptions, TiledPhotograph};
use sfmtool_core::reconstruction::colour_model::{
    srgb_decode, srgb_encode, CameraResponse, CameraVignetting, ColourCalibration,
    ColourCalibrationError, ColourCalibrationOptions, ColourCalibrationState, ColourModel,
    ImageColourRecord, ImageRecordStandardErrors, UncalibratedResponseReason,
    ViewDirectionTermFigures, VignettingNotKeptReason,
};
use sfmtool_core::reconstruction::{DemoScene, DemoSceneOptions};
use sfmtool_core::workspace::cache::WorkspaceCache;
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};
use sfmtool_ops::{
    replaced_reconstruction, CalibrateColourModel, DynOp, DynRun, ObjectValue, Op, OpContext,
    OpError, Replaced,
};
use sfmtool_params::serde_json::json;
use sfmtool_params::{ElementType, FieldType, Params, Values};
use sfmtool_progress::Progress;

#[path = "support/pending_edits.rs"]
mod pending_edits;

const CALIBRATE: &dyn DynOp = &CalibrateColourModel;

/// The exposure, in stops, each of the scene's five photographs is given.
const EXPOSURES: [f32; 5] = [0.3, -0.4, 0.1, -0.25, 0.2];

/// The point of [`SCENE`] that is at infinity.
const AT_INFINITY: u32 = 5;

/// The demo scene in small photographs with small patch bitmaps, whose side is
/// that of the tiles a calibration renders, and few points: a calibration's time
/// is in proportion to the texels.
static DEMO: LazyLock<DemoScene> = LazyLock::new(|| {
    let options = DemoSceneOptions {
        image_width: 320,
        image_height: 240,
        focal_length_px: 280.0,
        ground_point_spacing: 0.5,
        face_point_spacing: 0.25,
        patch_half_extent: 0.12,
        patch_bitmap_resolution: 12,
        ..Default::default()
    };
    DemoScene::render(&options, &Progress::none()).expect("the scene renders")
});

/// The value of [`DEMO`] with a point at infinity.
static SCENE: LazyLock<Arc<SfmrReconstruction>> = LazyLock::new(|| {
    let mut recon = DEMO.reconstruction(&Progress::none()).expect("a value");
    let point = &mut recon.point_set.points[AT_INFINITY as usize];
    point.position = point.position.coords.normalize().into();
    point.w = 0.0;
    Arc::new(recon)
});

/// The scene's photographs, each brighter by its [`EXPOSURES`] entry in linear
/// light.
static CACHE: LazyLock<WorkspaceCache> = LazyLock::new(|| {
    let photographs = (DEMO.photographs().iter().zip(EXPOSURES)).map(|(photograph, stops)| {
        let encode = |&v: &u8| {
            let light = srgb_decode(v) * stops.exp2();
            srgb_encode(light).round().clamp(0.0, 255.0) as u8
        };
        let (w, h) = (photograph.width(), photograph.height());
        let data = photograph.data().iter().map(encode).collect();
        let image = ImageU8::new(w, h, photograph.channels(), data);
        TiledPhotograph::from_image(image.expect("a photograph"), Gamma::SRGB)
    });
    WorkspaceCache::with_photographs(&SCENE.workspace_dir, photographs.collect())
});

fn run(edited: &EditedReconstruction) -> DynRun {
    run_with(edited, &CACHE)
}

fn run_with(edited: &EditedReconstruction, cache: &WorkspaceCache) -> DynRun {
    let inputs = [ObjectValue::new(edited.clone())];
    let context = OpContext::new(cache);
    let run = CALIBRATE.run(&inputs, &json!({}), &context, &Progress::none());
    let run = run.expect("the scene is taken");
    CALIBRATE.values_schema().check_values(&run.values).unwrap();
    run
}

/// The run on [`SCENE`] as it is, made once.
static FIRST: LazyLock<DynRun> =
    LazyLock::new(|| run(&EditedReconstruction::new(Arc::clone(&SCENE))));

/// The reconstruction of [`FIRST`].
fn calibrated() -> Arc<EditedReconstruction> {
    next_of(&FIRST)
}

/// The next reconstruction that `run` gave.
fn next_of(run: &DynRun) -> Arc<EditedReconstruction> {
    match replaced_reconstruction(CALIBRATE, run.outputs.clone()).unwrap() {
        Replaced::Next { object, .. } => object,
        other => panic!("a next reconstruction, not {other:?}"),
    }
}

/// What core gives for `recon` at the defaults.
fn by_core(recon: &SfmrReconstruction) -> (SfmrReconstruction, ColourCalibration) {
    let every: Vec<usize> = (0..recon.image_count()).collect();
    let read = CACHE.read_views(recon, &every, &Progress::none()).unwrap();
    let (pool, options) = (RegionPool::for_kernel_call(), Default::default());
    let views = read.available_views();
    recon
        .calibrate_colour_model(&views, None, &pool, &options, &Progress::none())
        .unwrap()
}

/// Everything `recon` holds, as a hash.
fn hash(recon: &SfmrReconstruction) -> impl std::fmt::Debug + PartialEq {
    recon.content_xxh128().expect("hashes").content_xxh128
}

/// With and without pending edits, among them a point at infinity, the run is
/// core's calibration of the merged value: it finds the exposures, moves no point
/// and leads each to itself, and its values are core's report.
#[test]
fn a_run_is_the_core_step_on_the_merged_reconstruction() {
    let pending = pending_edits::with_pending_edits(&SCENE, AT_INFINITY);
    let ran = run(&pending);
    let next = pending_edits::assert_merged(CALIBRATE, &pending, &ran, false);
    let plain = EditedReconstruction::new(Arc::clone(&SCENE));
    for (edited, next, ran) in [(&plain, calibrated(), &*FIRST), (&pending, next, &ran)] {
        let (merged, _) = edited.materialize();
        let (direct, report) = by_core(&merged);
        assert_eq!(hash(&next.base), hash(&direct));
        assert_eq!(ran.values, report.to_value());
        assert_eq!(next.base.point_set.points, merged.point_set.points);

        let images = next.base.colour_model().model().images();
        assert!(images.iter().all(|record| record.calibrated));
        let found = images[0].exposure_offset - images[1].exposure_offset;
        let given = EXPOSURES[0] - EXPOSURES[1];
        assert!((found - given).abs() < 0.1, "{found} for {given}");
    }
}

/// The values hold a list per image and per camera, each entry with the index of
/// its element, and neither the model nor the points' terms, which the
/// reconstruction holds.
#[test]
fn the_values_name_images_and_cameras() {
    let schema = CALIBRATE.values_schema();
    let keyed = |element: ElementType| -> Vec<&str> {
        let of = |field: &FieldType| matches!(field, FieldType::PerElement { element: e, .. } if *e == element);
        let fields = schema.fields.iter().filter(|f| of(&f.field_type));
        fields.map(|f| f.name).collect()
    };
    assert_eq!(keyed(ElementType::Point), [""; 0]);
    assert_eq!(
        keyed(ElementType::Image),
        [
            "image_connected_sets",
            "image_observation_counts",
            "image_record_standard_errors",
        ]
    );
    assert_eq!(
        keyed(ElementType::Camera),
        [
            "camera_vignetting_log2_gains_at_covered_radii_rgb",
            "camera_vignetting_standard_errors_stops_rgb",
            "camera_vignetting_f_values",
            "camera_vignetting_p_values",
            "camera_vignetting_reasons",
            "camera_response_coefficient_standard_errors",
            "camera_response_z_values",
            "camera_response_reasons",
        ]
    );
    for name in ["model", "point_view_direction_terms"] {
        assert!(schema.fields.iter().all(|f| f.name != name), "{name}");
    }

    let values = &FIRST.values;
    let counts = SCENE.point_set.tracks.iter().fold([0; 5], |mut n, t| {
        n[t.image_index as usize] += 1;
        n
    });
    for (i, entry) in (values["image_observation_counts"].as_array().unwrap())
        .iter()
        .enumerate()
    {
        assert_eq!(entry["index"], json!(i));
        let used = entry["value"].as_u64().expect("a count");
        assert!((1..=counts[i]).contains(&used), "image {i}: {used}");
    }
    let errors = &values["image_record_standard_errors"][3]["value"];
    assert!(errors["exposure_offset_stops"].as_f64().unwrap() > 0.0);
    assert_eq!(values["state"], json!("calibrated"));
}

/// Over the first run's reconstruction a second finds the same model and changes
/// nothing: an input with no pending edits is left unchanged, one with some comes
/// back merged, and the text says that the model is as it was.
#[test]
fn a_second_run_changes_nothing_and_says_so() {
    let first = calibrated();
    let again = run(&first);
    let output = replaced_reconstruction(CALIBRATE, again.outputs.clone()).unwrap();
    assert!(matches!(output, Replaced::Unchanged), "{output:?}");
    assert_eq!(again.values, FIRST.values);
    let sentence = |run: &DynRun| run.text.sentence("bull");
    assert_eq!(
        again.text.sentence("bull"),
        format!("{}; the colour model is unchanged", sentence(&FIRST))
    );
    assert_eq!(
        again.text.outcome,
        format!("{}; the colour model is unchanged", FIRST.text.outcome)
    );
    // The label is the short one, which a history shows whole.
    let label = |run: &DynRun| run.text.label.with_name("bull");
    assert_eq!(
        label(&again),
        format!("{}; the colour model is unchanged", label(&FIRST))
    );
    assert!(label(&again).len() < 160, "{}", label(&again));

    // An edit that a calibration does not see: a point's record given again.
    let mut pending = EditedReconstruction::clone(&first);
    let last = pending.point_count() as u32 - 1;
    let record = pending.point(last).unwrap().to_record();
    pending.replace_point(last, record).unwrap();
    let ran = run(&pending);
    pending_edits::assert_merged(CALIBRATE, &pending, &ran, true);
}

/// On photographs whose calibration gives some points a view-direction term, the
/// output has the terms. A file stores them as `float16`, so a save and a load
/// change them, and a run on what is read back still changes nothing. A run on the
/// same model with one term gone gives a next version that has it again.
#[test]
fn the_view_direction_terms_are_compared_as_a_file_stores_them() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../test-data/images/seoul_bull_sculpture");
    let truth = SfmrReconstruction::load(
        &dir.join("seoul_bull_sculpture_ground_truth_v01.sfmr"),
        &Progress::none(),
    )
    .expect("the ground truth loads");
    // A third of the points, for time.
    let kept: Vec<bool> = (0..truth.point_count()).map(|p| p % 3 == 0).collect();
    let truth = truth.filter_points_by_mask(&kept);
    let images = &truth.image_set.images;
    let paths: Vec<PathBuf> = images.iter().map(|i| dir.join(&i.name)).collect();
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let decoder = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 0,
        ..Default::default()
    });
    let (found, _) = decoder.get_many(&refs, &Progress::none()).unwrap();
    let photographs = (found.into_iter())
        .map(|p| TiledPhotograph::clone(&p.expect("every photograph is checked in")))
        .collect();
    let cache = WorkspaceCache::with_photographs(&dir, photographs);

    let first = next_of(&run_with(&EditedReconstruction::new(truth.into()), &cache));
    let terms = |recon: &SfmrReconstruction| recon.point_set.view_direction_terms.clone();
    let fitted = terms(&first.base).expect("some point has a term");
    let with_term = fitted.iter().position(Option::is_some).unwrap();
    assert!(fitted.iter().any(Option::is_none));

    // The file is a minimal one, so its reader needs a workspace around it.
    let saved = tempfile::tempdir().unwrap();
    let marker = ".sfm-workspace.json";
    std::fs::copy(dir.join(marker), saved.path().join(marker)).unwrap();
    let path = saved.path().join("calibrated.sfmr");
    first.base.save(&path, &Progress::none()).unwrap();
    let mut read = SfmrReconstruction::load(&path, &Progress::none()).unwrap();
    // The cache holds the photographs of the first workspace.
    read.workspace_dir = dir;
    assert_ne!(terms(&read), Some(fitted.clone()));
    let again = run_with(&EditedReconstruction::new(read.into()), &cache);
    let output = replaced_reconstruction(CALIBRATE, again.outputs).unwrap();
    assert!(matches!(output, Replaced::Unchanged), "{output:?}");

    let mut without = first.base.clone_for_edit();
    without.point_set.view_direction_terms.as_mut().unwrap()[with_term] = None;
    assert_eq!(without.colour_model(), first.base.colour_model());
    let restored = next_of(&run_with(
        &EditedReconstruction::new(without.into()),
        &cache,
    ));
    assert_eq!(restored.base.colour_model(), first.base.colour_model());
    assert_eq!(terms(&restored.base), Some(fitted));
}

/// The op takes the calibration's own settings at core's defaults. One out of its
/// range is refused by the schema, and one the range cannot say by core's own
/// check, each by its name.
#[test]
fn the_settings_are_the_calibration_s_own() {
    let schema = CALIBRATE.params_schema();
    let shown: Vec<_> = (schema.fields.iter())
        .map(|f| (f.name, f.label, f.unit))
        .collect();
    assert_eq!(
        shown,
        [
            ("min_observations", "Min observations", None),
            ("min_texels", "Min texels", None),
            ("trim_share", "Trim share", None),
            ("max_rounds", "Max rounds", None),
            ("tolerance_stops", "Tolerance", Some("stops")),
            ("sampler", "Sampler", None),
        ]
    );
    let defaults = ColourCalibrationOptions::default().to_value();
    assert_eq!(schema.default_value(), defaults);

    for (name, bad) in [
        ("min_observations", json!(1)),
        ("min_texels", json!(0)),
        ("trim_share", json!(1.1)),
        ("max_rounds", json!(0)),
        ("tolerance_stops", json!(-0.1)),
    ] {
        let Err(OpError::Params(e)) = CALIBRATE.check_params(&json!({ name: bad })) else {
            panic!("{name} of {bad} is refused by the schema");
        };
        assert_eq!(e.path().to_string(), name);
    }
    let error = (CALIBRATE.check_params(&json!({ "trim_share": 0.0 }))).expect_err("refused");
    assert!(
        matches!(
            error,
            OpError::ColourCalibration(ColourCalibrationError::Options { .. })
        ),
        "{error:?}"
    );
    let (path, why) = error.setting().expect("a setting");
    assert_eq!(path.to_string(), "trim_share");
    assert_eq!(
        why,
        "trim_share is 0; it must be greater than 0 and at most 1"
    );
}

fn text(calibration: &ColourCalibration) -> sfmtool_ops::OpText {
    CalibrateColourModel::text(&Default::default(), calibration)
}

fn label(calibration: &ColourCalibration) -> String {
    text(calibration).label.with_name("bull")
}

/// The sentence, which is the outcome after what was calibrated.
fn sentence(calibration: &ColourCalibration) -> String {
    let text = text(calibration);
    let sentence = text.sentence("bull");
    assert_eq!(
        sentence,
        format!("Calibrated the colour model of bull: {}", text.outcome)
    );
    sentence
}

/// A calibration's report with `calibrated` of `images` images
/// calibrated, from `points` points, without running one, with one camera
/// whose response is not calibrated for want of data.
fn report(images: usize, calibrated: usize, points: usize) -> ColourCalibration {
    with_responses(
        report_of(images, calibrated, points),
        &[(
            CameraResponse::default(),
            Some(UncalibratedResponseReason::NoData),
        )],
    )
}

/// [`report`] with a camera per entry of `responses`, each with its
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

/// [`report`] with a camera per entry of `cameras`.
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

/// [`report`] with no camera.
fn report_of(images: usize, calibrated: usize, points: usize) -> ColourCalibration {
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

/// The label and the sentence read correctly for one and for
/// many, carry the leftover in stored levels and the response of each camera
/// with data, and say so where no image was calibrated.
#[test]
fn the_words_read_for_one_and_for_many() {
    assert_eq!(
        label(&report(1, 1, 1)),
        "Calibrated the colour model of bull: 1 of 1 image, held-out leftover R 0.086, \
         G 0.075, B 0.113 stops"
    );
    assert_eq!(
        sentence(&report(1, 1, 1)),
        "Calibrated the colour model of bull: 1 of 1 image, held-out leftover R 0.086, \
         G 0.075, B 0.113 stops and R 3.1, G 2.5, B 3.2 stored levels, from 1 point and 1 \
         observation in 1 round; view-direction terms: at no point; vignetting kept: by no camera; response calibrated: by no \
         camera"
    );
    assert_eq!(
        sentence(&report(17, 15, 280)),
        "Calibrated the colour model of bull: 15 of 17 images, held-out leftover R 0.086, \
         G 0.075, B 0.113 stops and R 3.1, G 2.5, B 3.2 stored levels, from 280 points and \
         280 observations in 280 rounds; view-direction terms: at no point; vignetting kept: by no camera; response \
         calibrated: by no camera; 2 images left not calibrated"
    );
    assert_eq!(
        sentence(&report(17, 16, 2)),
        "Calibrated the colour model of bull: 16 of 17 images, held-out leftover R 0.086, \
         G 0.075, B 0.113 stops and R 3.1, G 2.5, B 3.2 stored levels, from 2 points and 2 \
         observations in 2 rounds; view-direction terms: at no point; vignetting kept: by no camera; response calibrated: by \
         no camera; 1 image left not calibrated"
    );
    let none = with_responses(
        report_of(3, 0, 0),
        &[(
            CameraResponse::default(),
            Some(UncalibratedResponseReason::NoData),
        )],
    );
    assert_eq!(
        label(&none),
        "Calibrated the colour model of bull: no image calibrated"
    );
    assert_eq!(
        sentence(&none),
        "Calibrated the colour model of bull: no image calibrated, from 0 points and 0 \
         observations in 0 rounds; the colour model is the identity model"
    );
}

/// The sentence says how many points have a view-direction
/// term and what is left with the terms and without them, in the words of
/// `sfm xform --calibrate-colour-model`.
#[test]
fn the_sentence_counts_the_points_with_a_view_direction_term() {
    let report = ColourCalibration {
        view_direction_term: Some(ViewDirectionTermFigures {
            leftover_stops: 0.0554,
            leftover_without_term_stops: 0.0816,
            coefficient_spread_stops: 0.15,
            gain_noise_factor: 1.5,
            min_views: 4,
            point_count: 114,
        }),
        ..report(17, 17, 259)
    };
    let text = sentence(&report);
    assert!(
        text.contains(
            "in 259 rounds; view-direction terms: at 114 of 259 points, leftover 0.055 stops \
             with them and 0.082 without; vignetting kept: "
        ),
        "{text}"
    );
}

/// The sentence gives each camera's response in the words
/// of `sfm xform --calibrate-colour-model`'s summary: the cameras whose
/// response it calibrated, with the stored level the curve reaches and its
/// `log2 w` there, for one and for several, and the cameras with data it
/// left not calibrated, with each reason; a camera with no data is left out.
#[test]
fn the_sentence_gives_each_camera_s_response() {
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
        sentence(&with_responses(report_of(17, 17, 259), responses))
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

/// The sentence gives each camera's vignetting in the words
/// of `sfm xform --calibrate-colour-model`'s summary, before the responses:
/// the cameras that keep a curve, with the radius it reaches, and the
/// cameras with data that keep none, with each reason; a camera with no
/// data is left out.
#[test]
fn the_sentence_gives_each_camera_s_vignetting() {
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
        sentence(&with_cameras(report_of(17, 17, 259), &cameras))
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
/// meeting its tolerance, the sentence says so after the
/// rounds, in the words of `sfm xform --calibrate-colour-model`.
#[test]
fn the_sentence_says_when_the_fit_did_not_converge() {
    let report = ColourCalibration {
        rounds: 20,
        converged: false,
        ..report(17, 17, 259)
    };
    assert_eq!(
        sentence(&report),
        "Calibrated the colour model of bull: 17 of 17 images, held-out leftover R 0.086, \
         G 0.075, B 0.113 stops and R 3.1, G 2.5, B 3.2 stored levels, from 259 points and 259 \
         observations in 20 rounds, the most allowed, without meeting the tolerance; \
         view-direction terms: at no point; vignetting kept: by no camera; response calibrated: by no camera"
    );
}
