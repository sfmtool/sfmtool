// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Calibrate Images Not Calibrated on photographs of a known exposure each, over
//! a colour model that a joint calibration fitted without one of them: the run is
//! the core step on the input merged, an image that no view determines leaves the
//! model as it was, the settings the op takes and refuses, and its text.

use std::sync::{Arc, LazyLock};

use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{Gamma, TiledPhotograph};
use sfmtool_core::reconstruction::colour_model::{
    srgb_decode, srgb_encode, ColourCalibrationError, ColourModel, ImageCalibrationOutcome,
    ImageRecordPart, ImageRecordStandardErrors, UncalibratedImageCalibration,
    UncalibratedImageCalibrationOptions, UncalibratedImageReason,
};
use sfmtool_core::reconstruction::{DemoScene, DemoSceneOptions};
use sfmtool_core::workspace::cache::WorkspaceCache;
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};
use sfmtool_ops::{
    replaced_reconstruction, CalibrateUncalibratedImages, DynOp, DynRun, ObjectValue, Op,
    OpContext, OpError, Replaced,
};
use sfmtool_params::serde_json::json;
use sfmtool_params::{ElementType, FieldType, Params, Values};
use sfmtool_progress::Progress;

#[path = "support/pending_edits.rs"]
mod pending_edits;

const CALIBRATE: &dyn DynOp = &CalibrateUncalibratedImages;

/// The exposure, in stops, each of the scene's five photographs is given.
const EXPOSURES: [f32; 5] = [0.3, -0.4, 0.1, -0.25, 0.2];

/// The image that the joint calibration was not given.
const ADDED: usize = 1;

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

/// The scene's photographs, each brighter by its [`EXPOSURES`] entry in linear
/// light.
static PHOTOGRAPHS: LazyLock<Vec<TiledPhotograph>> = LazyLock::new(|| {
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
    photographs.collect()
});

/// The value of [`DEMO`] with a point at infinity and the colour model of a joint
/// calibration that was not given [`ADDED`]'s photograph.
static SCENE: LazyLock<Arc<SfmrReconstruction>> = LazyLock::new(|| {
    let mut recon = DEMO.reconstruction(&Progress::none()).expect("a value");
    let point = &mut recon.point_set.points[AT_INFINITY as usize];
    point.position = point.position.coords.normalize().into();
    point.w = 0.0;
    let cache = WorkspaceCache::with_photographs(&recon.workspace_dir, PHOTOGRAPHS.clone());
    let every: Vec<usize> = (0..recon.image_count()).collect();
    let read = (cache.read_views(&recon, &every, &Progress::none())).unwrap();
    let mut views = read.available_views();
    views[ADDED] = None;
    let (pool, options) = (RegionPool::for_kernel_call(), Default::default());
    let (calibrated, _) = recon
        .calibrate_colour_model(&views, None, &pool, &options, &Progress::none())
        .unwrap();
    Arc::new(calibrated)
});

/// A cache of the scene's photographs, that of [`ADDED`] white all over with
/// `white`: every texel of it is clipped, so none of its views can be compared.
fn cache(white: bool) -> WorkspaceCache {
    let mut photographs = PHOTOGRAPHS.clone();
    if white {
        let shot = &DEMO.photographs()[ADDED];
        let (w, h) = (shot.width(), shot.height());
        let image = ImageU8::new(w, h, 3, vec![255; (w * h * 3) as usize]);
        photographs[ADDED] = TiledPhotograph::from_image(image.unwrap(), Gamma::SRGB);
    }
    WorkspaceCache::with_photographs(&SCENE.workspace_dir, photographs)
}

fn run(edited: &EditedReconstruction, cache: &WorkspaceCache) -> DynRun {
    let inputs = [ObjectValue::new(edited.clone())];
    let context = OpContext::new(cache);
    let run = CALIBRATE.run(&inputs, &json!({}), &context, &Progress::none());
    let run = run.expect("the scene is taken");
    CALIBRATE.values_schema().check_values(&run.values).unwrap();
    run
}

/// With and without pending edits, among them a point at infinity, the run is
/// core's calibration of the merged value: it finds the exposure of the image that
/// was not calibrated, moves no other record and no point, and its values are
/// core's report. A second run is refused, since no image is left.
#[test]
fn a_run_is_the_core_step_on_the_merged_reconstruction() {
    let cache = cache(false);
    let plain = EditedReconstruction::new(Arc::clone(&SCENE));
    let pending = pending_edits::with_pending_edits(&SCENE, AT_INFINITY);
    for edited in [plain, pending] {
        let ran = run(&edited, &cache);
        let next = if edited.has_edits() {
            pending_edits::assert_merged(CALIBRATE, &edited, &ran, false)
        } else {
            match replaced_reconstruction(CALIBRATE, ran.outputs.clone()).unwrap() {
                Replaced::Next { object, .. } => object,
                other => panic!("a next reconstruction, not {other:?}"),
            }
        };
        let (merged, _) = edited.materialize();
        let every: Vec<usize> = (0..merged.image_count()).collect();
        let read = (cache.read_views(&merged, &every, &Progress::none())).unwrap();
        let (views, pool) = (read.available_views(), RegionPool::for_kernel_call());
        let (direct, report) = merged
            .calibrate_uncalibrated_images(&views, &pool, &Default::default(), &Progress::none())
            .unwrap();
        let hash = |recon: &SfmrReconstruction| recon.content_xxh128().unwrap().content_xxh128;
        assert_eq!(hash(&next.base), hash(&direct));
        assert_eq!(ran.values, report.to_value());
        assert_eq!(next.base.point_set.points, merged.point_set.points);

        let held = merged.colour_model().model().images();
        let images = next.base.colour_model().model().images();
        assert!(!held[ADDED].calibrated && images[ADDED].calibrated);
        for i in (0..images.len()).filter(|&i| i != ADDED) {
            assert_eq!(images[i], held[i], "image {i}");
        }
        let found = images[ADDED].exposure_offset - images[0].exposure_offset;
        let given = EXPOSURES[ADDED] - EXPOSURES[0];
        assert!((found - given).abs() < 0.1, "{found} for {given}");

        let again = CALIBRATE.check(&[ObjectValue::new((*next).clone())], &json!({}));
        assert_eq!(
            again,
            Err(OpError::ColourCalibration(
                ColourCalibrationError::EveryImageCalibrated {
                    image_count: images.len()
                }
            ))
        );
    }
}

/// The values hold a list per image, each entry with the index of its image, and
/// not the model, which the reconstruction holds. An image that was calibrated
/// already has no standard error of this calibration.
#[test]
fn the_values_name_images() {
    let schema = CALIBRATE.values_schema();
    let fields = |per_image: bool| -> Vec<&str> {
        let is = |field: &FieldType| {
            matches!(
                field,
                FieldType::PerElement {
                    element: ElementType::Image,
                    ..
                }
            )
        };
        let fields = schema.fields.iter();
        let kept = fields.filter(|f| is(&f.field_type) == per_image);
        kept.map(|f| f.name).collect()
    };
    assert_eq!(
        fields(true),
        [
            "image_outcomes",
            "not_calibrated_reasons",
            "image_connected_sets",
            "image_observation_counts",
            "image_record_standard_errors",
        ]
    );
    assert_eq!(
        fields(false),
        [
            "point_count",
            "observation_count",
            "common_texel_count",
            "clipped_texel_count",
            "held_out_leftover_common_stops",
            "held_out_leftover_chromatic_stops",
            "options",
        ]
    );

    let report = report(2, [1, 1]);
    let values = report.to_value();
    schema.check_values(&values).unwrap();
    let at = |name: &str, i: usize| {
        assert_eq!(values[name][i]["index"], json!(i), "{name}");
        values[name][i]["value"].clone()
    };
    let outcomes: Vec<_> = (0..5).map(|i| at("image_outcomes", i)).collect();
    assert_eq!(
        outcomes,
        [
            "newly_calibrated",
            "newly_calibrated",
            "not_calibrated",
            "not_calibrated",
            "already_calibrated",
        ]
    );
    let reasons: Vec<_> = (0..5).map(|i| at("not_calibrated_reasons", i)).collect();
    assert_eq!(reasons[0], json!(null));
    assert_eq!(reasons[2], json!({ "kind": "no_comparable_view" }));
    assert_eq!(
        reasons[3],
        json!({
            "kind": "standard_error",
            "part": "channel_offsets",
            "standard_error_stops": 0.25,
            "held_out_leftover_stops": 0.0625,
        })
    );
    let error = |i| at("image_record_standard_errors", i)["exposure_offset_stops"].clone();
    assert_eq!((error(0), error(4)), (json!(0.125), json!(null)));
}

/// Where no image can be calibrated the model stays as it was: an input with no
/// pending edits is left unchanged, one with some comes back merged, and the text
/// says that nothing changed, in a label that a history shows whole.
#[test]
fn a_run_that_calibrates_no_image_changes_nothing_and_says_so() {
    let cache = cache(true);
    let ran = run(&EditedReconstruction::new(Arc::clone(&SCENE)), &cache);
    let output = replaced_reconstruction(CALIBRATE, ran.outputs.clone()).unwrap();
    assert!(matches!(output, Replaced::Unchanged), "{output:?}");
    assert_eq!(
        ran.text.label.with_name("bull"),
        "Calibrated no image of bull; the colour model is unchanged"
    );
    let record = SCENE.colour_model().calibration().unwrap();
    let outcome = format!(
        "judged against the held-out leftover {:.3} common and {:.3} chromatic stops, 1 image \
         left not calibrated (1 with no view that can be compared with calibrated views), 4 \
         images calibrated already; the colour model is unchanged",
        record.held_out_leftover_common_stops, record.held_out_leftover_chromatic_stops
    );
    assert_eq!(ran.text.outcome, outcome);
    assert_eq!(
        ran.text.sentence("bull"),
        format!("Calibrated no image of bull: {outcome}")
    );

    let pending = pending_edits::with_pending_edits(&SCENE, AT_INFINITY);
    let merged = run(&pending, &cache);
    pending_edits::assert_merged(CALIBRATE, &pending, &merged, true);
    assert_eq!(merged.text, ran.text);
}

/// The op takes the settings of core's options at their defaults. One out of its
/// range is refused by the schema, and one the range cannot say by core's own
/// check, each by its name.
#[test]
fn the_settings_are_the_calibration_s_own() {
    let schema = CALIBRATE.params_schema();
    let shown: Vec<_> = (schema.fields.iter()).map(|f| (f.name, f.label)).collect();
    assert_eq!(
        shown,
        [
            ("min_observations", "Min observations"),
            ("min_texels", "Min texels"),
            ("trim_share", "Trim share"),
            ("sampler", "Sampler"),
        ]
    );
    let defaults = UncalibratedImageCalibrationOptions::default().to_value();
    assert_eq!(schema.default_value(), defaults);

    // The last is a setting of the joint calibration alone.
    for (name, bad) in [
        ("min_observations", json!(1)),
        ("min_texels", json!(0)),
        ("trim_share", json!(1.1)),
        ("max_rounds", json!(20)),
    ] {
        let Err(OpError::Params(e)) = CALIBRATE.check_params(&json!({ name: bad })) else {
            panic!("{name} of {bad} is refused by the schema");
        };
        assert!(e.to_string().contains(name), "{e}");
    }
    let error = (CALIBRATE.check_params(&json!({ "trim_share": 0.0 }))).expect_err("refused");
    let (path, why) = error.setting().expect("a setting");
    assert_eq!(path.to_string(), "trim_share");
    assert_eq!(
        why,
        "trim_share is 0; it must be greater than 0 and at most 1"
    );
}

/// A report that calibrated `newly` images, left `left` not calibrated, for want
/// of a view and for a standard error, and had one calibrated already.
fn report(newly: usize, left: [usize; 2]) -> UncalibratedImageCalibration {
    use ImageCalibrationOutcome::{AlreadyCalibrated, NewlyCalibrated, NotCalibrated};
    let too_wide = UncalibratedImageReason::StandardError {
        part: ImageRecordPart::ChannelOffsets,
        standard_error_stops: 0.25,
        held_out_leftover_stops: 0.0625,
    };
    let no_view = UncalibratedImageReason::NoComparableView;
    let of = |n, outcome, reason, error| {
        let errors = ImageRecordStandardErrors {
            exposure_offset_stops: error,
            channel_offset_stops: error,
        };
        std::iter::repeat_n((outcome, reason, errors), n)
    };
    let images: Vec<_> = of(newly, NewlyCalibrated, None, 0.125)
        .chain(of(left[0], NotCalibrated, Some(no_view), f32::INFINITY))
        .chain(of(left[1], NotCalibrated, Some(too_wide), 0.25))
        .chain(of(1, AlreadyCalibrated, None, f32::NAN))
        .collect();
    let n = images.len();
    UncalibratedImageCalibration {
        model: ColourModel::identity(n, 1),
        image_outcomes: images.iter().map(|image| image.0).collect(),
        not_calibrated_reasons: images.iter().map(|image| image.1).collect(),
        image_connected_sets: vec![0; n],
        image_observation_counts: vec![1; n],
        image_record_standard_errors: images.iter().map(|image| image.2).collect(),
        point_count: 1,
        observation_count: 1,
        common_texel_count: 1,
        clipped_texel_count: 0,
        held_out_leftover_common_stops: 0.0838,
        held_out_leftover_chromatic_stops: 0.0474,
        options: Default::default(),
    }
}

/// The label and the sentence read correctly for no image, one and many, and give
/// the images left out by reason, a count of zero left out.
#[test]
fn the_words_read_for_none_one_and_many() {
    let said = |newly, left| {
        let text = CalibrateUncalibratedImages::text(&Default::default(), &report(newly, left));
        let label = text.label.with_name("bull");
        let sentence = text.sentence("bull");
        assert_eq!(sentence, format!("{label}: {}", text.outcome));
        sentence
    };
    let judged = "judged against the held-out leftover 0.084 common and 0.047 chromatic stops";
    assert_eq!(
        said(1, [0, 0]),
        format!(
            "Calibrated 1 image of bull that was not calibrated: {judged}, 1 image calibrated \
             already"
        )
    );
    assert_eq!(
        said(2, [1, 2]),
        format!(
            "Calibrated 2 images of bull that were not calibrated: {judged}, 3 images left not \
             calibrated (1 with no view that can be compared with calibrated views, 2 whose \
             record's standard error is not below the held-out leftover), 1 image calibrated \
             already"
        )
    );
    assert_eq!(
        said(0, [0, 1]),
        format!(
            "Calibrated no image of bull: {judged}, 1 image left not calibrated (1 whose \
             record's standard error is not below the held-out leftover), 1 image calibrated \
             already"
        )
    );
}
