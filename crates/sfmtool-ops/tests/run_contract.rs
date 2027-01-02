// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a surface needs to run any op through `DynOp`, on every op whose one
//! input is a reconstruction: a check of the settings alone, a check that
//! refuses what the run refuses, a run with nothing in its context but the
//! workspace's cache, the map from the input's points to the output's, "nothing
//! changed", a cancel told from a failure, and the texts.
//!
//! The reconstruction is seoul_bull's checked-in solve file, 623 points. No
//! test here reads a photograph's file: the photographs are blank ones of the
//! camera's size in the run's cache, and every run that would sample one is
//! refused or cancelled first, or run at settings under which it changes nothing.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use sfmtool_core::bench::{
    ExpandTrackViewsError, ExpandTrackViewsOptions, ExpandTrackViewsReport,
    ExpandTrackViewsSkipCounts, FillSurfaceGapsError, MaskedPlaneColourTest, MaskedPlaneOutcome,
    MaskedPlaneSurface, NormalError, NormalLeftUnchanged, NormalTurned, PatchCoverError,
    RefineNormalsError, RefineNormalsOutcome, RefineNormalsReport, RefinedNormal,
};
use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{Gamma, PhotographCache, PhotographCacheOptions, TiledPhotograph};
use sfmtool_core::reconstruction::colour_model::{
    CameraResponse, CameraVignetting, ColourCalibrationError, ColourCalibrationRecord, ColourModel,
    ImageColourRecord, ImageRecordStandardErrors, StoredColourCalibrationOptions,
    StoredColourModel,
};
use sfmtool_core::reconstruction::prune_covered::{
    prune_covered_observations, PruneCoveredError, PruneCoveredOptions, PruneCoveredReport,
};
use sfmtool_core::reconstruction::{DroppedSurfaces, ObservationSource, PointMap, ReadingSampler};
use sfmtool_core::workspace::cache::{WorkspaceCache, WorkspaceCacheOptions};
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};
use sfmtool_ops::{
    edits_one_reconstruction, registry, replaced_reconstruction, BuildPatchCover,
    CalibrateColourModel, CalibrateUncalibratedImages, ConvertToPatchSurfaces, DropColourModel,
    DropColourModelReport, DropPatchSurfaces, DropPatchSurfacesReport, DynOp, DynRun,
    ExpandAllTrackViews, FillSurfaceGaps, ObjectType, ObjectValue, Op, OpContext, OpError,
    PhotographScope, PruneCoveredObservations, ReconstructionInput, RefineAllNormals,
    RefineAllNormalsOptions, Replaced, ResectImage, SiftIndexAbsent,
};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{Params, ParamsErrorKind, Values};
use sfmtool_progress::{Event, Progress};

#[path = "support/pending_edits.rs"]
mod pending_edits;

static SOLVE: LazyLock<Arc<SfmrReconstruction>> = LazyLock::new(|| {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../test-data/images/seoul_bull_sculpture/",
        "seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr"
    );
    let recon = SfmrReconstruction::load(path.as_ref(), &Progress::none());
    Arc::new(recon.expect("the solve file loads"))
});

/// The solve file's images.
const IMAGES: usize = 17;

fn solve() -> EditedReconstruction {
    EditedReconstruction::new(Arc::clone(&SOLVE))
}

/// The solve file changed by `change`.
fn changed(change: impl FnOnce(&mut SfmrReconstruction)) -> EditedReconstruction {
    let mut recon = SfmrReconstruction::clone(&SOLVE);
    change(&mut recon);
    EditedReconstruction::new(Arc::new(recon))
}

/// The cache of a context whose run reads no photograph.
static NO_PHOTOGRAPHS: LazyLock<WorkspaceCache> =
    LazyLock::new(|| WorkspaceCache::with_photographs(&SOLVE.workspace_dir, Vec::new()));

/// A blank photograph of the solve file's camera with one, three or four
/// channels. A clone copies no pixel.
fn blank(channels: u32) -> TiledPhotograph {
    static BLANK: LazyLock<[TiledPhotograph; 3]> = LazyLock::new(|| {
        let camera = &SOLVE.image_set.cameras[0];
        [1, 3, 4].map(|n| {
            let (w, h) = (camera.width, camera.height);
            let image = ImageU8::new(w, h, n, vec![0; (w * h * n) as usize]);
            TiledPhotograph::from_image(image.expect("a blank image"), Gamma::SRGB)
        })
    });
    BLANK[[1, 3, 4]
        .iter()
        .position(|&n| n == channels)
        .expect("1, 3 or 4")]
    .clone()
}

/// Calls `f` with a context whose cache was given one blank photograph per image,
/// of these channel counts.
fn with_channels<R>(channels: &[u32; IMAGES], f: impl FnOnce(&OpContext<'_>) -> R) -> R {
    let photographs = channels.map(blank).to_vec();
    let cache = WorkspaceCache::with_photographs(&SOLVE.workspace_dir, photographs);
    f(&OpContext::new(&cache))
}

/// The ops whose one input is a reconstruction.
fn reconstruction_ops() -> Vec<&'static dyn DynOp> {
    let ops: Vec<_> = (registry::OPS.iter().copied())
        .filter(|op| {
            let types: Vec<_> = op.inputs().iter().map(|p| p.object_type).collect();
            types == [ObjectType::Reconstruction]
        })
        .collect();
    let ids: Vec<&str> = ops.iter().map(|op| op.id()).collect();
    assert_eq!(
        ids,
        [
            "refine_all_normals",
            "expand_all_track_views",
            "prune_covered_observations",
            "resect_image",
            "convert_to_patch_surfaces",
            "drop_patch_surfaces",
            "drop_colour_model",
            "fill_surface_gaps",
            "build_patch_cover",
            "calibrate_colour_model",
            "calibrate_uncalibrated_images",
        ]
    );
    ops
}

/// The point of [`SURFACED`] and [`COLOURED`] that is at infinity.
const AT_INFINITY: usize = 5;

/// The points of [`SURFACED`] whose patch surface is measured, one of them at
/// infinity.
const MEASURED: [usize; 2] = [3, AT_INFINITY];

fn move_to_infinity(recon: &mut SfmrReconstruction) {
    let point = &mut recon.point_set.points[AT_INFINITY];
    point.position = (point.position.coords.normalize()).into();
    point.w = 0.0;
}

/// The solve file with a point at infinity, a grey stored bitmap for each point
/// and patch surfaces, those of [`MEASURED`] measured, on the default rows, which a
/// measured point may hold.
static SURFACED: LazyLock<Arc<SfmrReconstruction>> = LazyLock::new(|| {
    let mut recon = SfmrReconstruction::clone(&SOLVE);
    move_to_infinity(&mut recon);
    let points = recon.point_count();
    recon.point_set.reference_observations = Some(vec![0; points]);
    recon.point_set.patch_bitmaps_y_x_rgba =
        Some(Arc::new(ndarray::Array4::from_elem((points, 8, 8, 4), 7)));
    let mut recon = recon.to_patch_surfaces(&Progress::none()).expect("framed");
    let surface = recon.point_set.patch_surface().expect("just converted");
    let mut surface = surface.clone();
    for point in MEASURED {
        surface.status[point] = 1;
    }
    recon.point_set.patch_surface = Some(Arc::new(surface));
    Arc::new(recon)
});

/// The solve file with a point at infinity and a colour model whose one fitted
/// part is the response of its camera.
static COLOURED: LazyLock<Arc<SfmrReconstruction>> = LazyLock::new(|| {
    let mut recon = SfmrReconstruction::clone(&SOLVE);
    move_to_infinity(&mut recon);
    let cameras = recon.camera_count();
    let response = CameraResponse {
        coefficient: -2.0,
        covered_level: 230.0,
        calibrated: true,
    };
    let model = ColourModel::new(
        vec![ImageColourRecord::IDENTITY; IMAGES],
        vec![CameraVignetting::default(); cameras],
        vec![response; cameras],
    );
    let errors = vec![ImageRecordStandardErrors::NAN; IMAGES];
    let model = StoredColourModel::new(model.expect("a model"), errors, None);
    Arc::new(
        recon
            .with_colour_model(model.expect("a stored model"))
            .expect("it fits"),
    )
});

/// The solve file with a colour model whose first `calibrated` images are
/// calibrated, each with the record that changes nothing.
fn with_calibrated_images(calibrated: usize) -> Arc<SfmrReconstruction> {
    let records = (0..IMAGES).map(|i| ImageColourRecord {
        calibrated: i < calibrated,
        ..ImageColourRecord::IDENTITY
    });
    let cameras = SOLVE.camera_count();
    let model = ColourModel::new(
        records.collect(),
        vec![CameraVignetting::default(); cameras],
        vec![CameraResponse::default(); cameras],
    );
    let measured = ImageRecordStandardErrors {
        exposure_offset_stops: 0.01,
        channel_offset_stops: 0.01,
    };
    let errors = (0..IMAGES).map(|i| {
        if i < calibrated {
            measured
        } else {
            ImageRecordStandardErrors::NAN
        }
    });
    let record = ColourCalibrationRecord {
        image_connected_sets: vec![0; IMAGES],
        point_count: 100,
        observation_count: 500,
        held_out_leftover_stops_rgb: [0.1; 3],
        held_out_leftover_levels_rgb: None,
        held_out_leftover_common_stops: 0.08,
        held_out_leftover_chromatic_stops: 0.05,
        held_out_view_spread_common_stops: None,
        held_out_view_spread_chromatic_stops: None,
        held_out_record_variance_ratio_common: None,
        held_out_record_variance_ratio_chromatic: None,
        options: StoredColourCalibrationOptions {
            min_observations: 3,
            min_texels: 20,
            trim_share: 0.8,
            max_rounds: 20,
            tolerance_stops: 0.003,
            sampler: ReadingSampler::BilinearMip,
            anisotropic_threshold: None,
        },
        colour_test: None,
        view_direction_term: None,
    };
    let model = StoredColourModel::new(model.expect("a model"), errors.collect(), Some(record));
    Arc::new(
        SOLVE
            .with_colour_model(model.expect("a stored model"))
            .expect("it fits"),
    )
}

/// The solve file with every image but the last calibrated.
static ONE_NOT_CALIBRATED: LazyLock<Arc<SfmrReconstruction>> =
    LazyLock::new(|| with_calibrated_images(IMAGES - 1));

/// A reconstruction that `op` takes: the solve file, or one that holds what the
/// op drops or reads.
fn taken_by(op: &dyn DynOp) -> EditedReconstruction {
    EditedReconstruction::new(Arc::clone(match op.id() {
        DropPatchSurfaces::ID | FillSurfaceGaps::ID => &SURFACED,
        DropColourModel::ID => &COLOURED,
        CalibrateUncalibratedImages::ID => &ONE_NOT_CALIBRATED,
        _ => &SOLVE,
    }))
}

/// The params that `op` runs with here: its defaults, and an image for the op that
/// has to be given one.
fn params_of(op: &dyn DynOp) -> Value {
    match op.id() {
        ResectImage::ID => json!({ "image_index": 1 }),
        _ => json!({}),
    }
}

/// The refusal of `T`'s run called directly, which asks no [`Op::check`] first.
/// The run refuses `edited` before it enters a phase, so before it loads anything.
/// The photographs are grey, the channel count the check judges memory at.
fn run_refusal<T: Op<Inputs = ReconstructionInput>>(
    edited: &EditedReconstruction,
    params: &Value,
) -> OpError {
    with_channels(&[1; IMAGES], |ctx| {
        T::run(
            ReconstructionInput {
                reconstruction: Arc::new(edited.clone()),
            },
            &T::Params::from_value(params).expect("the schema takes the params"),
            ctx,
            &Progress::to(&|event| assert!(!matches!(event, Event::Enter { .. }), "{event:?}")),
        )
        .map(|_| ())
        .expect_err("the run refuses the input")
    })
}

/// [`run_refusal`] of the op `id`.
fn run_refusal_of(id: &str, edited: &EditedReconstruction, params: &Value) -> OpError {
    match id {
        RefineAllNormals::ID => run_refusal::<RefineAllNormals>(edited, params),
        ExpandAllTrackViews::ID => run_refusal::<ExpandAllTrackViews>(edited, params),
        PruneCoveredObservations::ID => run_refusal::<PruneCoveredObservations>(edited, params),
        ResectImage::ID => run_refusal::<ResectImage>(edited, params),
        ConvertToPatchSurfaces::ID => run_refusal::<ConvertToPatchSurfaces>(edited, params),
        DropPatchSurfaces::ID => run_refusal::<DropPatchSurfaces>(edited, params),
        DropColourModel::ID => run_refusal::<DropColourModel>(edited, params),
        FillSurfaceGaps::ID => run_refusal::<FillSurfaceGaps>(edited, params),
        BuildPatchCover::ID => run_refusal::<BuildPatchCover>(edited, params),
        CalibrateColourModel::ID => run_refusal::<CalibrateColourModel>(edited, params),
        CalibrateUncalibratedImages::ID => {
            run_refusal::<CalibrateUncalibratedImages>(edited, params)
        }
        other => panic!("no typed run of {other} here; add it"),
    }
}

/// Settings are refused with no input to run on, by the schema and then by the
/// op's own check.
#[test]
fn settings_are_checked_without_an_input() {
    for op in reconstruction_ops() {
        assert_eq!(op.check_params(&json!({})), Ok(()), "{}", op.id());
        let Err(OpError::Params(e)) = op.check_params(&json!({ "guess": 1 })) else {
            panic!("{} takes an unknown setting", op.id());
        };
        assert!(matches!(e.kind(), ParamsErrorKind::UnknownKey { .. }));
    }
    let expand = registry::op("expand_all_track_views").unwrap();
    let off = json!({ "geometry": { "enabled": false }, "sift_index": { "enabled": false } });
    assert!(matches!(
        expand.check_params(&off),
        Err(OpError::NoViewSource { .. })
    ));
    // One source off is taken, and a setting of the SIFT index out of its
    // range is refused by its path.
    for one_off in ["geometry", "sift_index"] {
        let params = json!({ one_off: { "enabled": false } });
        assert_eq!(expand.check_params(&params), Ok(()), "{one_off}");
    }
    for (key, bad) in [("constellation_target", 0), ("min_inliers", 2)] {
        let Err(OpError::Params(e)) = expand.check_params(&json!({ "sift_index": { key: bad } }))
        else {
            panic!("a {key} of {bad} is refused");
        };
        assert!(matches!(e.kind(), ParamsErrorKind::OutOfRange { .. }));
        assert_eq!(e.path().to_string(), format!("sift_index.{key}"));
    }

    let prune = registry::op("prune_covered_observations").unwrap();
    for (key, bad) in [
        ("footprint_fraction", json!(-0.1)),
        ("ratio", json!(0.99)),
        ("min_fine_radius_px", json!(-1.0)),
        ("min_observations", json!(0)),
    ] {
        let Err(OpError::Params(e)) = prune.check_params(&json!({ key: bad })) else {
            panic!("{key} of {bad} is refused");
        };
        assert_eq!(e.path().to_string(), key);
        assert!(matches!(e.kind(), ParamsErrorKind::OutOfRange { .. }));
    }
    // A range has an inclusive start, so the op's own check refuses 0.
    let zero = json!({ "footprint_fraction": 0.0 });
    let refused = Err(OpError::PruneCovered(
        PruneCoveredError::BadFootprintFraction(0.0),
    ));
    assert_eq!(prune.check_params(&zero), refused);
    // The check with an input asks the settings too.
    let inputs = [ObjectValue::new(solve())];
    assert_eq!(prune.check(&inputs, &zero), refused);
}

/// Every input that a run refuses before it reads a photograph is refused by
/// the op's check, with the same error.
#[test]
fn the_check_refuses_each_input_the_run_refuses() {
    let sift_files = changed(|recon| {
        let (rows, images) = (recon.point_set.tracks.len(), recon.image_count());
        recon.point_set.keypoints_xy = None;
        recon.point_set.observations = ObservationSource::SiftFiles {
            feature_indexes: vec![0; rows],
            feature_tool_hashes: vec![[0; 16]; images],
            sift_content_hashes: vec![[0; 16]; images],
        };
    });
    let no_frames = changed(|recon| {
        recon.point_set.patch_u_halfvec_xyz = None;
        recon.point_set.patch_v_halfvec_xyz = None;
    });
    let no_pose = changed(|recon| {
        for image in &mut recon.image_set.images {
            image.translation_xyz.x = f64::NAN;
        }
    });
    for (what, input) in [
        ("no inline keypoints", &sift_files),
        ("no patch frames", &no_frames),
        ("no posed image", &no_pose),
    ] {
        for op in reconstruction_ops() {
            let refuses = match op.id() {
                // A resection needs no frame, and reads a feature's position from
                // its `.sift` file.
                ResectImage::ID => what == "no posed image",
                ConvertToPatchSurfaces::ID => what == "no patch frames",
                // What these two refuse is below.
                DropPatchSurfaces::ID | DropColourModel::ID => false,
                _ => true,
            };
            if !refuses {
                continue;
            }
            let params = params_of(op);
            let refused = op
                .check(&[ObjectValue::new(input.clone())], &params)
                .expect_err(what);
            assert_eq!(refused, run_refusal_of(op.id(), input, &params), "{what}");
        }
    }
    // The edits that give a reconstruction a part it holds or not, on one that has
    // it already, lacks what the part needs, or has nothing to drop.
    let surfaced = EditedReconstruction::new(Arc::clone(&SURFACED));
    let all_calibrated = EditedReconstruction::new(with_calibrated_images(IMAGES));
    for (id, input, expected) in [
        (
            ConvertToPatchSurfaces::ID,
            &surfaced,
            OpError::HoldsPatchSurfaces,
        ),
        (
            ConvertToPatchSurfaces::ID,
            &no_frames,
            OpError::NoFramesForPatchSurfaces,
        ),
        (DropPatchSurfaces::ID, &solve(), OpError::NoPatchSurfaces),
        (DropColourModel::ID, &solve(), OpError::IdentityColourModel),
        (
            FillSurfaceGaps::ID,
            &solve(),
            OpError::FillSurfaceGaps(FillSurfaceGapsError::NoPatchSurfaces),
        ),
        (
            CalibrateUncalibratedImages::ID,
            &solve(),
            OpError::ColourCalibration(ColourCalibrationError::NoSettledCalibration),
        ),
        (
            CalibrateUncalibratedImages::ID,
            &all_calibrated,
            OpError::ColourCalibration(ColourCalibrationError::EveryImageCalibrated {
                image_count: IMAGES,
            }),
        ),
    ] {
        let op = registry::op(id).unwrap();
        let refused = op.check(&[ObjectValue::new(input.clone())], &json!({}));
        assert_eq!(refused, Err(expected.clone()));
        assert!(expected.is_refusal(), "{expected}");
        assert_eq!(run_refusal_of(id, input, &json!({})), expected);
    }
    // What is left passes the check of each.
    for op in reconstruction_ops() {
        assert_eq!(
            op.check(&[ObjectValue::new(taken_by(op))], &params_of(op)),
            Ok(()),
            "{}",
            op.id()
        );
    }

    // An observation of an image the value does not hold, which the prune
    // reads as one with no footprint and does not refuse.
    let point = SOLVE.point_set.tracks[7].point_index;
    let image_count = SOLVE.image_count();
    for (id, expected) in [
        (
            "refine_all_normals",
            OpError::RefineNormals(RefineNormalsError::ImageOutOfRange {
                point,
                image: 99,
                image_count,
            }),
        ),
        (
            "expand_all_track_views",
            OpError::ExpandTrackViews(ExpandTrackViewsError::ImageOutOfRange {
                point,
                image: 99,
                image_count,
            }),
        ),
        (
            "build_patch_cover",
            OpError::PatchCover(PatchCoverError::ImageOutOfRange {
                point,
                image: 99,
                image_count,
            }),
        ),
        (
            "calibrate_colour_model",
            OpError::ColourCalibration(ColourCalibrationError::ImageOutOfRange {
                point,
                image: 99,
                image_count,
            }),
        ),
        (
            "calibrate_uncalibrated_images",
            OpError::ColourCalibration(ColourCalibrationError::ImageOutOfRange {
                point,
                image: 99,
                image_count,
            }),
        ),
    ] {
        let op = registry::op(id).unwrap();
        let mut lost_image = SfmrReconstruction::clone(&taken_by(op).base);
        lost_image.point_set.tracks[7].image_index = 99;
        let lost_image = EditedReconstruction::new(Arc::new(lost_image));
        let refused = op.check(&[ObjectValue::new(lost_image.clone())], &json!({}));
        assert_eq!(refused, Err(expected.clone()));
        assert_eq!(run_refusal_of(id, &lost_image, &json!({})), expected);
        // With its point deleted, though not yet merged, the run does not
        // see the observation.
        let mut deleted = lost_image.clone();
        deleted.delete_points(&[point]).unwrap();
        assert_eq!(op.check(&[ObjectValue::new(deleted)], &json!({})), Ok(()));
    }

    // A point whose step would hold more memory than a run may give it.
    let refine = registry::op("refine_all_normals").unwrap();
    let wide =
        json!({ "normal": { "op": "masked_plane_normal", "params": { "resolution": 1024 } } });
    let no_bitmaps = changed(|recon| recon.point_set.drop_patch_bitmaps());
    let refused = refine
        .check(&[ObjectValue::new(no_bitmaps.clone())], &wide)
        .expect_err("a point is over the budget");
    assert!(
        matches!(
            refused,
            OpError::RefineNormals(RefineNormalsError::TooLarge { .. })
        ),
        "{refused}"
    );
    assert_eq!(refused, run_refusal::<RefineAllNormals>(&no_bitmaps, &wide));
}

/// Whether a point's memory fits is judged by the channels of the photographs
/// a run loads, and by the check, which has none, at one channel. A run that is
/// not refused is cancelled as it starts to refine, which comes after.
#[test]
fn a_run_is_refused_for_memory_by_the_channels_of_its_photographs() {
    let refine = registry::op("refine_all_normals").unwrap();
    let input = changed(|recon| recon.point_set.drop_patch_bitmaps());
    // Image 0 observed by no point, so the run does not load its photograph.
    let unobserved = changed(|recon| {
        recon.point_set.drop_patch_bitmaps();
        for observation in &mut recon.point_set.tracks {
            observation.image_index = observation.image_index.max(1);
        }
    });
    let mut one_rgb = [1; IMAGES];
    one_rgb[0] = 3;
    let refused = |input: &EditedReconstruction, params: &Value, channels: &[u32; IMAGES]| {
        let flag = AtomicBool::new(false);
        let cancel = |event: Event<'_>| {
            if matches!(event, Event::Enter { phase, .. } if phase == "refine normals") {
                flag.store(true, Ordering::Relaxed);
            }
        };
        let progress = Progress::to(&cancel).cancelled_by(&flag);
        let inputs = [ObjectValue::new(input.clone())];
        match with_channels(channels, |ctx| refine.run(&inputs, params, ctx, &progress)) {
            Err(OpError::RefineNormals(RefineNormalsError::TooLarge { .. })) => true,
            Err(OpError::Cancelled) => false,
            other => panic!("neither refused for memory nor cancelled: {other:?}"),
        }
    };
    // Resolutions between the largest that fit at one, three and four channels.
    for (op, resolution, by_channels) in [
        ("grown_plane_normal", 900, [false, true, true]),
        ("grown_plane_normal", 800, [false, false, true]),
        ("masked_plane_normal", 900, [false, true, true]),
        ("masked_plane_normal", 740, [false, false, true]),
    ] {
        let params = json!({ "normal": { "op": op, "params": { "resolution": resolution } } });
        assert_eq!(
            refine.check(&[ObjectValue::new(input.clone())], &params),
            Ok(())
        );
        let runs = [1, 3, 4].map(|n| refused(&input, &params, &[n; IMAGES]));
        assert_eq!(runs, by_channels, "{op} at {resolution}");
        assert_eq!(refused(&input, &params, &one_rgb), by_channels[1]);
        assert!(!refused(&unobserved, &params, &one_rgb));
    }
}

/// A context with the workspace's cache and nothing else serves every op. One
/// that reads photographs asks the cache as its run starts, so a cache that has
/// none ends the run there.
#[test]
fn a_context_that_holds_only_the_cache_serves_every_op() {
    for op in reconstruction_ops() {
        let entered = Mutex::new(Vec::new());
        let sink = |event: Event<'_>| {
            if let Event::Enter { phase, .. } = event {
                entered.lock().unwrap().push(phase.to_owned());
            }
        };
        let run = op.run(
            &[ObjectValue::new(taken_by(op))],
            &params_of(op),
            &OpContext::new(&NO_PHOTOGRAPHS),
            &Progress::to(&sink),
        );
        let loads: &[&str] = match op.id() {
            RefineAllNormals::ID
            | DropPatchSurfaces::ID
            | FillSurfaceGaps::ID
            | BuildPatchCover::ID
            | CalibrateColourModel::ID
            | CalibrateUncalibratedImages::ID => &["decode images"],
            ExpandAllTrackViews::ID => &["find the SIFT index", "decode images"],
            // It ends without the cluster patches, which this cache does not build.
            ResectImage::ID => &["find the cluster patches"],
            _ => {
                assert!(run.is_ok(), "{}: {:?}", op.id(), run.err());
                continue;
            }
        };
        let error = run.map(|_| ()).unwrap_err();
        match op.id() {
            ResectImage::ID => {
                assert_eq!(error, OpError::NoClusterPatches(SiftIndexAbsent::NotBuilt))
            }
            _ => assert!(matches!(error, OpError::WorkspaceCache(_)), "{error:?}"),
        }
        assert!(!error.is_refusal());
        assert_eq!(entered.into_inner().unwrap(), loads);
    }
}

#[test]
fn a_scope_names_the_images_of_the_input_as_it_stands() {
    let mut edited = solve();
    let every: Vec<usize> = (0..IMAGES).collect();
    assert_eq!(PhotographScope::All.images(&edited), every);
    assert_eq!(PhotographScope::Observed.images(&edited), every);

    // With every point but one deleted, the images that point observes.
    let kept = 1;
    let deleted: Vec<u32> = edited.live_indexes().filter(|&i| i != kept).collect();
    edited.delete_points(&deleted).unwrap();
    let mut observed: Vec<usize> = SOLVE
        .point_set
        .tracks
        .iter()
        .filter(|t| t.point_index == kept)
        .map(|t| t.image_index as usize)
        .collect();
    observed.sort_unstable();
    assert!((2..IMAGES).contains(&observed.len()), "{observed:?}");
    assert_eq!(PhotographScope::Observed.images(&edited), observed);
    assert_eq!(PhotographScope::All.images(&edited), every);
}

/// A cancel is [`OpError::Cancelled`] from every op, whether it comes before
/// the run or during it.
#[test]
fn a_cancelled_run_is_told_from_a_failed_one() {
    for op in reconstruction_ops() {
        let mut pending = taken_by(op);
        pending.delete_points(&[0]).unwrap();
        for input in [taken_by(op), pending] {
            let run = |progress: &Progress<'_>| {
                with_channels(&[3; IMAGES], |ctx| {
                    op.run(
                        &[ObjectValue::new(input.clone())],
                        &params_of(op),
                        ctx,
                        progress,
                    )
                    .map(|_| ())
                })
            };
            let flag = AtomicBool::new(true);
            let before = run(&Progress::none().cancelled_by(&flag));
            assert_eq!(before, Err(OpError::Cancelled), "{}", op.id());

            // Cancelled as the run enters its first stage after a load of its
            // own, or counts outside a load where core's render opens no stage, so
            // it is core's own cancelled error that converts.
            let loads = ["find the SIFT index", "decode images"];
            flag.store(false, Ordering::Relaxed);
            let loading = AtomicBool::new(false);
            let cancel = |event: Event<'_>| match event {
                Event::Enter { phase, .. } if loads.contains(&phase) => {
                    loading.store(true, Ordering::Relaxed);
                }
                Event::Leave { phase, .. } if loads.contains(&phase) => {
                    loading.store(false, Ordering::Relaxed);
                }
                Event::Enter { .. } => flag.store(true, Ordering::Relaxed),
                Event::Count { .. } if !loading.load(Ordering::Relaxed) => {
                    flag.store(true, Ordering::Relaxed);
                }
                _ => {}
            };
            let during = run(&Progress::to(&cancel).cancelled_by(&flag));
            // The drop of the colour model is one copy, with no stage to cancel it
            // in where there are no pending edits to merge.
            if op.id() == DropColourModel::ID && !input.has_edits() {
                assert!(!flag.load(Ordering::Relaxed), "it entered a stage");
                assert_eq!(during, Ok(()));
                continue;
            }
            assert!(flag.load(Ordering::Relaxed), "{} entered a stage", op.id());
            assert_eq!(during, Err(OpError::Cancelled), "{}", op.id());
        }
    }
}

/// Runs the op `id` on `edited` through `DynOp`, at its defaults, and gives the
/// next version, its map and the run.
fn next_of(
    id: &str,
    edited: &EditedReconstruction,
    ctx: &OpContext<'_>,
) -> (Arc<EditedReconstruction>, PointMap, DynRun) {
    let op = registry::op(id).unwrap();
    let inputs = [ObjectValue::new(edited.clone())];
    let run = op
        .run(&inputs, &json!({}), ctx, &Progress::none())
        .expect("the op runs");
    op.values_schema().check_values(&run.values).unwrap();
    match replaced_reconstruction(op, run.outputs.clone()).unwrap() {
        Replaced::Next { object, maps, .. } => (object, maps.points, run),
        Replaced::Unchanged => panic!("{id} changed nothing"),
    }
}

/// The hash of everything `recon` holds.
fn hash(recon: &SfmrReconstruction) -> impl std::fmt::Debug + PartialEq {
    recon.content_xxh128().expect("hashes").content_xxh128
}

/// Without edits, and with a pending deletion of point 0, which moves every
/// other point down by one.
fn with_and_without_an_edit(base: &Arc<SfmrReconstruction>) -> [EditedReconstruction; 2] {
    let edited = EditedReconstruction::new(Arc::clone(base));
    let mut pending = edited.clone();
    pending.delete_points(&[0]).unwrap();
    [edited, pending]
}

/// Asserts that `next`, reached by `map` from `edited`, holds the point at
/// infinity still at infinity, no pending edit, and every other point where
/// `map` says.
fn assert_points_stand(edited: &EditedReconstruction, next: &EditedReconstruction, map: &PointMap) {
    assert!(!next.has_edits());
    assert_eq!(next.point_count(), edited.point_count());
    for i in edited.live_indexes() {
        let j = map.forward(i).expect("no point is dropped");
        let [before, after] = [(edited, i), (next, j)].map(|(recon, i)| {
            let view = recon.point(i).expect("a live point");
            view.point().clone()
        });
        assert_eq!((before.position, before.w), (after.position, after.w));
    }
    let direction = map.forward(AT_INFINITY as u32).unwrap();
    assert!(next.point(direction).unwrap().point().is_at_infinity());
}

/// The conversion through `DynOp` is the core step on the merged value, a point
/// at infinity among its points, and reads no photograph.
#[test]
fn a_conversion_to_patch_surfaces_is_the_core_step() {
    let mut base = SfmrReconstruction::clone(&SOLVE);
    move_to_infinity(&mut base);
    for edited in with_and_without_an_edit(&Arc::new(base)) {
        let ctx = OpContext::new(&NO_PHOTOGRAPHS);
        let (next, map, run) = next_of(ConvertToPatchSurfaces::ID, &edited, &ctx);
        let (merged, _) = edited.materialize();
        let direct = merged.to_patch_surfaces(&Progress::none()).unwrap();
        assert_eq!(hash(&next.base), hash(&direct));
        assert!(next.has_patch_surface());
        assert_points_stand(&edited, &next, &map);

        let (points, resolution) = (
            edited.point_count(),
            direct.point_set.patch_surface().unwrap().resolution,
        );
        assert_eq!(
            run.values,
            json!({ "points": points, "resolution": resolution })
        );
        assert_eq!(
            run.text.sentence("bull"),
            format!(
                "Converted bull to patch surfaces: {points} points unmeasured, \
                 {resolution}x{resolution} texels"
            )
        );
    }
}

/// The drop through `DynOp` is the core step on the merged value with the
/// cache's photographs, which renders the measured points again.
#[test]
fn a_drop_of_patch_surfaces_is_the_core_step() {
    for edited in with_and_without_an_edit(&SURFACED) {
        let every: Vec<usize> = (0..IMAGES).collect();
        let (merged, _) = edited.materialize();
        let ((next, map, run), direct) = with_channels(&[3; IMAGES], |ctx| {
            let read = (ctx.cache.read_views(&merged, &every, &Progress::none())).unwrap();
            let pool = RegionPool::for_kernel_call();
            let direct = merged.drop_patch_surfaces(Some(&read.views()), &pool, &Progress::none());
            (next_of(DropPatchSurfaces::ID, &edited, ctx), direct)
        });
        let (direct, how) = direct.unwrap();
        assert_eq!(how, DroppedSurfaces::RenderedAgain);
        assert_eq!(hash(&next.base), hash(&direct));
        assert!(!next.has_patch_surface());
        assert_points_stand(&edited, &next, &map);
        // The photographs are black, and the stored bitmaps are grey.
        let bitmaps = |recon: &SfmrReconstruction| recon.point_set.patch_bitmaps_y_x_rgba.clone();
        assert!(bitmaps(&next.base).unwrap() != bitmaps(&merged).unwrap());

        let points = edited.point_count();
        assert_eq!(
            run.values,
            json!({
                "points": points,
                "measured": MEASURED.len(),
                "bitmaps_and_readings": "rendered_again",
            })
        );
        assert_eq!(
            run.text.label.with_name("bull"),
            "Dropped the patch surfaces of bull"
        );
    }
}

/// A photograph that is not there, or not its camera's size, leaves the drop
/// without photographs: the bitmaps go, and the values and the text say so.
#[test]
fn a_drop_of_patch_surfaces_without_a_photograph_clears() {
    let (direct, how) =
        (SURFACED.drop_patch_surfaces(None, &RegionPool::for_kernel_call(), &Progress::none()))
            .unwrap();
    assert_eq!(how, DroppedSurfaces::Cleared);
    let edited = EditedReconstruction::new(Arc::clone(&SURFACED));

    // A workspace that holds no file.
    let dir = tempfile::tempdir().unwrap();
    let mut elsewhere = SfmrReconstruction::clone(&SURFACED);
    elsewhere.workspace_dir = dir.path().to_path_buf();
    let options = WorkspaceCacheOptions {
        build_missing: false,
        ..Default::default()
    };
    let read = Arc::new(PhotographCache::new(PhotographCacheOptions::default()));
    let empty = WorkspaceCache::new(dir.path(), read, options);
    let elsewhere = EditedReconstruction::new(Arc::new(elsewhere));

    let small = ImageU8::new(4, 4, 3, vec![0; 48]).unwrap();
    let mut photographs = vec![blank(3); IMAGES];
    photographs[2] = TiledPhotograph::from_image(small, Gamma::SRGB);
    let odd = WorkspaceCache::with_photographs(&SOLVE.workspace_dir, photographs);

    for (input, cache) in [(&elsewhere, &empty), (&edited, &odd)] {
        let (next, _, run) = next_of(DropPatchSurfaces::ID, input, &OpContext::new(cache));
        assert_eq!(hash(&next.base), hash(&direct));
        assert!(next.base.point_set.patch_bitmaps_y_x_rgba.is_none());
        assert_eq!(run.values["bitmaps_and_readings"], json!("cleared"));
        assert!(run.text.outcome.contains("no photographs to render from"));
    }
}

/// A reconstruction with neither bitmaps nor readings has nothing to render, so
/// the drop asks for no photograph.
#[test]
fn a_drop_of_patch_surfaces_with_nothing_to_render_reads_no_photograph() {
    let mut recon = SfmrReconstruction::clone(&SURFACED);
    recon.point_set.drop_patch_bitmaps();
    recon.point_set.observation_readings = None;
    let edited = EditedReconstruction::new(Arc::new(recon));
    let ctx = OpContext::new(&NO_PHOTOGRAPHS);
    let (next, _, run) = next_of(DropPatchSurfaces::ID, &edited, &ctx);
    assert!(!next.has_patch_surface());
    assert_eq!(run.values["bitmaps_and_readings"], json!("nothing_else"));
}

/// The drop's sentence puts the count of points before the name, and its outcome
/// follows a label.
#[test]
fn a_drop_of_patch_surfaces_has_a_sentence_of_its_own() {
    for (how, rest) in [
        (DroppedSurfaces::NothingElse, ""),
        (
            DroppedSurfaces::RenderedAgain,
            "; those points' bitmaps and readings were rendered again on the flat square",
        ),
        (
            DroppedSurfaces::Cleared,
            "; with no photographs to render from, the patch bitmaps were dropped and those \
             points' readings cleared",
        ),
    ] {
        let report = DropPatchSurfacesReport {
            points: 12,
            measured: 2,
            bitmaps_and_readings: how,
        };
        let text = DropPatchSurfaces::text(&Default::default(), &report);
        assert_eq!(
            text.sentence("bull"),
            format!(
                "Dropped the patch surfaces of 12 points of bull, discarding 2 measured \
                 surfaces{rest}"
            )
        );
        assert_eq!(
            text.outcome,
            format!("12 points, 2 measured surfaces discarded{rest}")
        );
    }
}

/// The drop of the colour model through `DynOp` is the core step on the merged
/// value, and reads no photograph.
#[test]
fn a_drop_of_the_colour_model_is_the_core_step() {
    for edited in with_and_without_an_edit(&COLOURED) {
        let ctx = OpContext::new(&NO_PHOTOGRAPHS);
        let (next, map, run) = next_of(DropColourModel::ID, &edited, &ctx);
        let (merged, _) = edited.materialize();
        assert!(!merged.colour_model().is_identity());
        assert_eq!(hash(&next.base), hash(&merged.drop_colour_model().0));
        assert!(next.base.colour_model().is_identity());
        assert_points_stand(&edited, &next, &map);
        assert_eq!(
            run.values,
            json!({
                "images": IMAGES,
                "calibrated_images": 0,
                "cameras": 1,
                "cameras_with_vignetting": 0,
                "cameras_with_response": 1,
            })
        );
    }
}

/// The drop's text reads correctly for one and for many.
#[test]
fn a_drop_of_the_colour_model_counts_one_and_many() {
    let said = |[images, calibrated_images]: [usize; 2],
                [cameras, curves, responses]: [usize; 3]| {
        let report = DropColourModelReport {
            images,
            calibrated_images,
            cameras,
            cameras_with_vignetting: curves,
            cameras_with_response: responses,
        };
        DropColourModel::text(&Default::default(), &report).sentence("bull")
    };
    assert_eq!(
        said([1, 1], [1, 1, 0]),
        "Dropped the colour model of bull: 1 of 1 image was calibrated, 1 of 1 camera had a \
         vignetting curve and 0 had a calibrated response"
    );
    assert_eq!(
        said([17, 16], [2, 0, 1]),
        "Dropped the colour model of bull: 16 of 17 images were calibrated, 0 of 2 cameras \
         had a vignetting curve and 1 had a calibrated response"
    );
}

/// Runs the prune through `DynOp` with a cache that holds no photograph.
fn prune(edited: &EditedReconstruction, params: Value) -> sfmtool_ops::DynRun {
    registry::op("prune_covered_observations")
        .unwrap()
        .run(
            &[ObjectValue::new(edited.clone())],
            &params,
            &OpContext::new(&NO_PHOTOGRAPHS),
            &Progress::none(),
        )
        .expect("the prune runs")
}

/// A footprint wide enough to retire observations of the solve file, which
/// was pruned at the defaults.
fn wide() -> PruneCoveredOptions {
    PruneCoveredOptions {
        footprint_fraction: 3.0,
        ..Default::default()
    }
}

/// The prune through `DynOp` is the core step, and its map takes each point of
/// the input, pending edits included, to the same point of the output.
#[test]
fn a_prune_s_map_follows_the_points_of_an_edited_input() {
    // A point that the prune of the unedited value keeps, moved to a new index
    // by a pending replacement, behind a pending deletion of point 0.
    let (_, kept, _) = prune_covered_observations(&solve(), &wide(), &Progress::none()).unwrap();
    let survivor = (1..SOLVE.point_count() as u32)
        .find(|&i| kept.forward(i).is_some())
        .expect("a point is kept");
    let mut edited = solve();
    let record = edited.point(survivor).unwrap().to_record();
    edited.delete_points(&[0]).unwrap();
    let replaced = edited.replace_point(survivor, record).unwrap();

    let run = prune(&edited, wide().to_value());
    let output = replaced_reconstruction(
        registry::op("prune_covered_observations").unwrap(),
        run.outputs.clone(),
    )
    .unwrap();
    let Replaced::Next {
        object: next, maps, ..
    } = output
    else {
        panic!("a next reconstruction, not {output:?}");
    };
    let map = maps.points;
    assert!(!next.has_edits());
    let position =
        |recon: &EditedReconstruction, i: u32| recon.point(i).map(|p| p.point().position);
    let mut reached = Vec::new();
    for i in edited.live_indexes() {
        if let Some(j) = map.forward(i) {
            assert_eq!(position(&next, j), position(&edited, i), "point {i}");
            assert_eq!(map.inverse(j), Some(i));
            reached.push(j);
        }
    }
    // Every point of the output is reached once, and some point was dropped.
    reached.sort_unstable();
    assert_eq!(reached, (0..next.point_count() as u32).collect::<Vec<_>>());
    assert!(reached.len() < edited.point_count());
    // The pending edits are in the map: the deleted point and the index the
    // replacement retired lead nowhere, and the replacement's index does.
    assert_eq!((map.forward(0), map.forward(survivor)), (None, None));
    let landed = map.forward(replaced).expect("the replaced point is kept");
    assert_eq!(position(&next, landed), position(&solve(), survivor));

    // The core step gives the same value, map and report.
    let (direct, direct_map, report) =
        prune_covered_observations(&edited, &wide(), &Progress::none()).unwrap();
    assert_eq!(map, direct_map);
    assert_eq!(run.values, report.to_value());
    PruneCoveredReport::schema()
        .check_values(&run.values)
        .unwrap();
    let hash = |recon: &EditedReconstruction| {
        let hashes = recon.base.content_xxh128().expect("hashes");
        hashes.content_xxh128
    };
    assert_eq!(hash(&next), hash(&direct));
    assert_eq!(
        run.text.outcome,
        format!(
            "{} of {} observations retired, {} points dropped",
            report.census.rows_removed,
            report.observations_before,
            report.points_before - report.points_after
        )
    );
}

/// Settings under which `op` finds nothing to change in the solve file, or `None`
/// for an op that changes any input it takes. Panics for an op that is not named
/// here, so that an op added later says which of the two it is.
fn settings_that_change_nothing(op: &dyn DynOp) -> Option<Value> {
    match op.id() {
        RefineAllNormals::ID => Some(json!({ "point_indexes": [] })),
        // No view agrees perfectly with a track.
        ExpandAllTrackViews::ID => Some(json!({
            "geometry": { "min_relative_zncc": 1.0 },
            "sift_index": { "enabled": false },
        })),
        // No observation is a billion times finer than another.
        PruneCoveredObservations::ID => Some(json!({ "ratio": 1e9 })),
        // One finite point has a measured surface, and a pair takes two.
        FillSurfaceGaps::ID => Some(json!({})),
        // The photographs are blank, so no surface is measured in them.
        BuildPatchCover::ID => Some(json!({})),
        // The photographs are blank, so nothing determines a record, and the solve
        // file holds the identity model that gives.
        CalibrateColourModel::ID => Some(json!({})),
        // As blank, so the image that is not calibrated stays so.
        CalibrateUncalibratedImages::ID => Some(json!({})),
        ConvertToPatchSurfaces::ID | DropPatchSurfaces::ID | DropColourModel::ID => None,
        other => panic!(
            "no settings here under which {other} changes nothing; add them, or `None` if it \
             changes every input it takes"
        ),
    }
}

/// A finished run of any op leaves its caller with a reconstruction that has no
/// pending edits: the next version, which is the input merged where the run
/// changed nothing. An input with none is left unchanged by such a run.
///
/// The run of Resect Image needs files that a workspace of this module does not
/// have; `resect_ops.rs` holds it to the same rule. For any other op that
/// [`settings_that_change_nothing`] does not name, this test fails.
#[test]
fn a_finished_run_leaves_no_pending_edits() {
    for op in registry::OPS
        .iter()
        .copied()
        .filter(|op| edits_one_reconstruction(*op))
    {
        if op.id() == ResectImage::ID {
            continue;
        }
        let mut base = SfmrReconstruction::clone(&taken_by(op).base);
        move_to_infinity(&mut base);
        let base = Arc::new(base);
        let nothing = settings_that_change_nothing(op);
        let params = nothing.clone().unwrap_or_else(|| params_of(op));
        let run = |edited: &EditedReconstruction| {
            with_channels(&[3; IMAGES], |ctx| {
                let inputs = [ObjectValue::new(edited.clone())];
                op.run(&inputs, &params, ctx, &Progress::none())
                    .unwrap_or_else(|error| panic!("{}: {error}", op.id()))
            })
        };

        let edited = pending_edits::with_pending_edits(&base, AT_INFINITY as u32);
        let merged = run(&edited);
        let next = pending_edits::assert_merged(op, &edited, &merged, nothing.is_some());

        if nothing.is_some() {
            let plain = run(&next);
            let output = replaced_reconstruction(op, plain.outputs).unwrap();
            assert!(
                matches!(output, Replaced::Unchanged),
                "{}: {output:?}",
                op.id()
            );
            assert!(output.changed_nothing());
            assert_eq!(output.maps().points.forward(7), Some(7));
            // The merge alone makes no difference to what the run measured.
            assert_eq!(plain.values, merged.values, "{}", op.id());
            assert_eq!(plain.text, merged.text, "{}", op.id());
        }
    }
}

/// A prune that retires nothing says so in its values and its outcome, whether
/// or not it merged pending edits.
#[test]
fn a_prune_that_retires_nothing_says_so() {
    let mut edited = solve();
    edited.delete_points(&[0]).unwrap();
    for input in [solve(), edited] {
        let run = prune(&input, json!({}));
        assert_eq!(run.values["changed"], json!(false));
        assert_eq!(
            run.text.outcome,
            "no effect, no observation is covered by a finer one"
        );
    }
}

/// The settings of the prune as a form and a help text show them.
#[test]
fn the_prune_s_settings_are_described() {
    let op = registry::op("prune_covered_observations").unwrap();
    let schema = op.params_schema();
    let shown: Vec<_> = (schema.fields.iter())
        .map(|f| (f.name, f.label, f.unit, f.advanced))
        .collect();
    assert_eq!(
        shown,
        [
            ("footprint_fraction", "Footprint fraction", None, false),
            ("ratio", "Scale ratio", None, false),
            ("min_fine_radius_px", "Min fine radius", Some("px"), true),
            ("min_observations", "Min observations", None, false),
        ]
    );
    assert_eq!(
        schema.default_value(),
        PruneCoveredOptions::default().to_value()
    );
}

#[test]
fn a_prune_s_text_leaves_out_the_counts_of_zero() {
    let options = PruneCoveredOptions::default();
    let mut report = PruneCoveredReport {
        census: Default::default(),
        degenerate_rows: 0,
        protected_rows: 9,
        protected_rows_spared: 0,
        points_before: 20,
        points_after: 20,
        observations_before: 100,
        observations_after: 88,
        changed: true,
        bands: Vec::new(),
    };
    report.census.rows_removed = 12;
    let text = PruneCoveredObservations::text(&options, &report);
    assert_eq!(
        text.label.with_name("bull"),
        "Pruned covered observations in bull"
    );
    assert_eq!(text.outcome, "12 of 100 observations retired");
    report.points_after = 17;
    report.protected_rows_spared = 4;
    report.degenerate_rows = 5;
    assert_eq!(
        PruneCoveredObservations::text(&options, &report).outcome,
        "12 of 100 observations retired, 3 points dropped, 4 pinned rows spared, 5 rows \
         without a usable footprint"
    );
}

#[test]
fn an_expansion_s_text_names_the_skipped_points_by_reason() {
    let mut report = ExpandTrackViewsReport {
        searched: 6,
        expanded: 2,
        candidates: 5,
        added: 3,
        ..Default::default()
    };
    // The options with the named sources switched on.
    let sources = |geometry: bool, sift_index: bool| {
        let mut options = ExpandTrackViewsOptions::default();
        options.geometry.enabled = geometry;
        options.sift_index.enabled = sift_index;
        options
    };
    // With the SIFT index switched off, the geometry is the one source.
    let text = ExpandAllTrackViews::text(&sources(true, false), &report);
    assert_eq!(
        text.label.with_name("bull"),
        "Expanded the track views of bull"
    );
    assert_eq!(
        text.outcome,
        "added 3 observations to 2 of 6 points (5 candidates), all from the geometry"
    );

    // Both sources asked: what each added, and what they disagreed on.
    (report.added_by_geometry, report.added_by_both) = (2, 1);
    report.source_disagreements = 1;
    assert_eq!(
        ExpandAllTrackViews::text(&sources(true, true), &report).outcome,
        "added 3 observations to 2 of 6 points (5 candidates): 2 from the geometry, 0 from \
         the SIFT index and 1 from both, which disagreed on 1 candidate"
    );
    // The index alone.
    assert_eq!(
        ExpandAllTrackViews::text(&sources(false, true), &report).outcome,
        "added 3 observations to 2 of 6 points (5 candidates), all from the SIFT index"
    );
    // The index switched on and not there, for each reason, with the geometry
    // and without it.
    report.sift_index_skipped = Some(SiftIndexAbsent::NotBuilt);
    assert_eq!(
        ExpandAllTrackViews::text(&sources(true, true), &report).outcome,
        "added 3 observations to 2 of 6 points (5 candidates), all from the geometry; the \
         SIFT index was not asked: the workspace has no index of these images"
    );
    report.sift_index_skipped = Some(SiftIndexAbsent::NoFeatures);
    assert_eq!(
        ExpandAllTrackViews::text(&sources(true, true), &report).outcome,
        "added 3 observations to 2 of 6 points (5 candidates), all from the geometry; the \
         SIFT index was not asked: no image has a .sift file"
    );
    // What the geometry moved, and the images it refused at its edge.
    report.sift_index_skipped = None;
    (report.added_moved, report.largest_move_px) = (1, 2.96);
    assert_eq!(
        ExpandAllTrackViews::text(&sources(true, false), &report).outcome,
        "added 3 observations to 2 of 6 points (5 candidates), all from the geometry; geometry \
         search: 1 moved 3.0 texels"
    );
    (report.added_moved, report.refused_at_edge) = (2, 4);
    assert_eq!(
        ExpandAllTrackViews::text(&sources(true, false), &report).outcome,
        "added 3 observations to 2 of 6 points (5 candidates), all from the geometry; geometry \
         search: 2 moved up to 3.0 texels, 4 refused at the edge of the search"
    );
    // And what the descriptor search moved.
    report.added_sift_index_moved = 1;
    report.largest_sift_index_move_px = 3.12;
    assert_eq!(
        ExpandAllTrackViews::text(&sources(true, false), &report).outcome,
        "added 3 observations to 2 of 6 points (5 candidates), all from the geometry; geometry \
         search: 2 moved up to 3.0 texels, 4 refused at the edge of the search; descriptor \
         search: 1 moved 3.1 texels"
    );
    (
        report.added_sift_index_moved,
        report.largest_sift_index_move_px,
    ) = (0, 0.0);
    (
        report.added_moved,
        report.largest_move_px,
        report.refused_at_edge,
    ) = (0, 0.0, 0);
    report.sift_index_skipped = Some(SiftIndexAbsent::NoFeatures);
    let none = ExpandTrackViewsReport {
        searched: 6,
        sift_index_skipped: Some(SiftIndexAbsent::NotBuilt),
        ..Default::default()
    };
    assert_eq!(
        ExpandAllTrackViews::text(&sources(false, true), &none).outcome,
        "added 0 observations to 0 of 6 points (0 candidates); no source was asked: the \
         geometry is switched off, and the SIFT index was not asked: the \
         workspace has no index of these images"
    );

    (report.expanded, report.candidates, report.added) = (1, 1, 1);
    report.skipped = ExpandTrackViewsSkipCounts {
        no_patch_frame: 4,
        observation_turned_out: 1,
        ..Default::default()
    };
    assert_eq!(
        ExpandAllTrackViews::text(&sources(true, false), &report).outcome,
        "added 1 observation to 1 of 6 points (1 candidate), all from the geometry; skipped: \
         4 no patch frame, 1 observation turned out"
    );
    // The skipped points come after the sources.
    assert_eq!(
        ExpandAllTrackViews::text(&sources(true, true), &report).outcome,
        "added 1 observation to 1 of 6 points (1 candidate), all from the geometry; the SIFT \
         index was not asked: no image has a .sift file; skipped: 4 no patch frame, 1 \
         observation turned out"
    );
}

/// The outcome sentence of a refinement whose points came out as `outcomes`,
/// those at `discarded` with their measured surface discarded.
fn refined(outcomes: Vec<RefineNormalsOutcome>, discarded: &[usize]) -> String {
    let points = outcomes.into_iter().enumerate();
    let report = RefineNormalsReport::of_points(
        points
            .map(|(k, outcome)| RefinedNormal {
                outcome,
                surface_discarded: discarded.contains(&k),
            })
            .collect(),
        None,
    );
    RefineAllNormals::text(&Default::default(), &report).outcome
}

#[test]
fn a_refinement_s_text_counts_what_happened_to_each_point() {
    for (normal, label) in [
        (
            json!({}),
            "Refined the normals of bull with the masked-plane normal",
        ),
        (
            json!({ "normal": { "op": "grown_plane_normal" } }),
            "Refined the normals of bull with the grown-plane normal",
        ),
    ] {
        let options = RefineAllNormalsOptions::from_value(&normal).unwrap();
        let text = RefineAllNormals::text(&options, &Default::default());
        assert_eq!(text.label.with_name("bull"), label);
    }

    let turned = |turn_deg, unchanged, by| RefineNormalsOutcome::Turned {
        turn_deg,
        unchanged,
        by,
    };
    let grown = |low_confidence| NormalTurned::GrownPlane {
        joined: 3,
        low_confidence,
        agreement: Some(0.8),
    };
    let weak = RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::WeakTurn {
        turn_deg: Some(80.0),
        agreement: Some(0.7),
    });
    assert_eq!(
        refined(
            vec![
                turned(4.0, false, grown(false)),
                turned(10.0, false, grown(true)),
                turned(2.0, true, grown(false)),
                RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::NoneJoined),
                weak.clone(),
                weak,
                RefineNormalsOutcome::NotRefined(NormalError::TooFewObservations(1)),
                RefineNormalsOutcome::NoBitmap,
                RefineNormalsOutcome::AtInfinity,
                RefineNormalsOutcome::AtInfinity,
            ],
            &[]
        ),
        "3 of 8 finite points turned, 1 of them as stored, 1 of them with low confidence, \
         3 points left their normal unchanged (1 with no view joined, \
         2 with a large turn on weak evidence), 2 points left as they were (1 with too few \
         observations, 1 with no bitmap to render), 2 points at infinity skipped, median \
         turn 4.0\u{b0}"
    );

    assert_eq!(
        refined(
            vec![
                turned(6.0, false, grown(false)),
                turned(6.0, false, grown(false)),
                RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::NoneJoined),
            ],
            &[0, 2]
        ),
        "2 of 3 finite points turned, 2 measured patch surfaces discarded, 1 point left its \
         normal unchanged (1 with no view joined), median turn 6.0\u{b0}"
    );

    let masked = |outcome, masked_rounds, surface| NormalTurned::MaskedPlane {
        grown_plane_turned: true,
        outcome,
        masked_rounds,
        member_cells: 120,
        sigma_deg: Some(0.5),
        surface,
        read_by_colour: false,
    };
    let measured = Some(MaskedPlaneSurface::Measured {
        included_texels: 500,
    });
    assert_eq!(
        refined(
            vec![
                turned(
                    4.0,
                    false,
                    masked(MaskedPlaneOutcome::Converged, 5, measured)
                ),
                turned(
                    4.0,
                    false,
                    masked(
                        MaskedPlaneOutcome::TooFewCells,
                        0,
                        Some(MaskedPlaneSurface::TooFewCells)
                    )
                ),
                turned(
                    4.0,
                    false,
                    masked(MaskedPlaneOutcome::NoReference, 2, measured)
                ),
                RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::NoMaskedFit),
            ],
            &[]
        ),
        "3 of 4 finite points turned, 1 of them by Grown Plane alone, 2 of them with a \
         measured patch surface, 1 point left its normal unchanged (1 with no plane found), \
         median turn 4.0\u{b0}"
    );

    assert_eq!(
        refined(
            vec![
                RefineNormalsOutcome::AtInfinity,
                RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::NoneJoined),
            ],
            &[]
        ),
        "0 of 1 finite points turned, 1 point left its normal unchanged (1 with no view \
         joined), 1 point at infinity skipped"
    );
}

/// A run whose colour test could not be read says so at the end of its
/// sentence; one that applied it, or whose value has none, adds nothing.
#[test]
fn a_refinement_s_text_says_that_its_colour_test_was_not_read() {
    let said = |colour_test| {
        let report = RefineNormalsReport::of_points(Vec::new(), colour_test);
        RefineAllNormals::text(&Default::default(), &report).outcome
    };
    let plain = said(None);
    assert_eq!(said(Some(MaskedPlaneColourTest::Applied)), plain);
    assert_eq!(said(Some(MaskedPlaneColourTest::NotAvailable)), plain);
    assert_eq!(
        said(Some(MaskedPlaneColourTest::PhotographsMissing)),
        format!(
            "{plain}, visibility bits decided by cell shift, as the colour test was not read \
             and needs the photograph of every image a point observes"
        )
    );
}
