// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What a surface needs to run any op through `DynOp`, on every op whose one
//! input is a reconstruction: a check of the settings alone, a check that
//! refuses what the run refuses, the resources a run is refused without, the
//! map from the input's points to the output's, "nothing changed", a cancel
//! told from a failure, and the texts.
//!
//! The reconstruction is seoul_bull's checked-in solve file, 623 points. No
//! test here reads a photograph's file: the photographs are blank ones of the
//! camera's size in the run's cache, and one-pixel placeholders in the views
//! that a surface prepares, and every run that would sample one is refused or
//! cancelled first.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, LazyLock};

use sfmtool_core::bench::{
    ExpandTrackViewsError, ExpandTrackViewsOptions, ExpandTrackViewsReport,
    ExpandTrackViewsSkipCounts, MaskedPlaneColourTest, MaskedPlaneOutcome, MaskedPlaneSurface,
    NormalError, NormalLeftUnchanged, NormalTurned, RefineNormalsError, RefineNormalsOutcome,
    RefineNormalsReport, RefinedNormal,
};
use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{Gamma, TiledPhotograph};
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::reconstruction::prune_covered::{
    prune_covered_observations, PruneCoveredError, PruneCoveredOptions, PruneCoveredReport,
};
use sfmtool_core::reconstruction::ObservationSource;
use sfmtool_core::workspace::cache::WorkspaceCache;
use sfmtool_core::{EditedReconstruction, RigidTransform, SfmrReconstruction};
use sfmtool_ops::{
    registry, DynOp, ExpandAllTrackViews, ObjectType, ObjectValue, Op, OpContext, OpError,
    OutputValue, PhotographScope, Photographs, PruneCoveredObservations, ReconstructionInput,
    ReconstructionOutput, RefineAllNormals, RefineAllNormalsOptions, Resource, Resources,
    SiftIndex, SiftIndexAbsent,
};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{Params, ParamsErrorKind, Values};
use sfmtool_progress::{Event, Progress};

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

/// Calls `f` with one placeholder view per image of the solve file.
fn with_placeholders<R>(f: impl FnOnce(&OpContext<'_>) -> R) -> R {
    with_channels(&[3; IMAGES], f)
}

/// Calls `f` with a placeholder view per image, of these channel counts, with a
/// cache of blank photographs of the same channels, and no SIFT index.
fn with_channels<R>(channels: &[u32; IMAGES], f: impl FnOnce(&OpContext<'_>) -> R) -> R {
    let sources = channels.map(|n| {
        let pixel = ImageU8::new(1, 1, n, vec![0; n as usize]).expect("one pixel");
        TiledPhotograph::from_image(pixel, Gamma::SRGB)
    });
    let pose = RigidTransform::from_wxyz_translation([1.0, 0.0, 0.0, 0.0], [0.0; 3]);
    let views: Vec<ProjectedImage<'_>> = (sources.iter())
        .map(|source| ProjectedImage {
            camera: &SOLVE.image_set.cameras[0],
            cam_from_world: &pose,
            source,
        })
        .collect();
    let pool = RegionPool::for_kernel_call();
    let photographs = channels.map(blank).to_vec();
    let cache = WorkspaceCache::with_photographs(&SOLVE.workspace_dir, photographs);
    f(&OpContext::new(&cache)
        .with_photographs(Photographs {
            images: &views,
            pool: &pool,
        })
        .with_sift_index(SiftIndex::Absent(SiftIndexAbsent::NotBuilt)))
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
            "prune_covered_observations"
        ]
    );
    ops
}

/// The refusal of `T`'s run called directly, which asks no [`Op::check`].
/// The placeholders are grey, the channel count the check judges memory at.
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
            T::Resources::from_context(ctx).expect("the context has every resource"),
            ctx,
            &Progress::none(),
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
            let refused = op
                .check(&[ObjectValue::new(input.clone())], &json!({}))
                .expect_err(what);
            assert_eq!(
                refused,
                run_refusal_of(op.id(), input, &json!({})),
                "{what}"
            );
        }
    }
    // What is left passes the check of each.
    for op in reconstruction_ops() {
        assert_eq!(
            op.check(&[ObjectValue::new(solve())], &json!({})),
            Ok(()),
            "{}",
            op.id()
        );
    }

    // An observation of an image the value does not hold, which the prune
    // reads as one with no footprint and does not refuse.
    let lost_image = changed(|recon| recon.point_set.tracks[7].image_index = 99);
    let point = lost_image.base.point_set.tracks[7].point_index;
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
    ] {
        let op = registry::op(id).unwrap();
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

/// A run whose context lacks what the op declares is refused by name before it
/// reports anything; an op that declares nothing starts with an empty context.
#[test]
fn a_run_without_a_resource_the_op_reads_is_refused() {
    for op in reconstruction_ops() {
        let events = AtomicUsize::new(0);
        let count = |_: Event<'_>| {
            events.fetch_add(1, Ordering::Relaxed);
        };
        let run = op.run(
            &[ObjectValue::new(solve())],
            &json!({}),
            &OpContext::new(&NO_PHOTOGRAPHS),
            &Progress::to(&count),
        );
        if op.reads().photographs.is_none() {
            // It starts: the prune runs, and the refinement asks the cache, which
            // has no photograph.
            match run.map(|_| ()) {
                Ok(()) => assert_eq!(op.id(), PruneCoveredObservations::ID),
                Err(OpError::WorkspaceCache(_)) => assert_eq!(op.id(), RefineAllNormals::ID),
                Err(other) => panic!("{}: {other:?}", op.id()),
            }
            assert!(events.into_inner() > 0);
            continue;
        }
        let refused = run.expect_err("the op declares photographs");
        assert_eq!(
            refused,
            OpError::MissingResource {
                resource: Resource::Photographs
            }
        );
        assert!(refused.to_string().contains("photographs"));
        assert_eq!(events.into_inner(), 0, "{}", op.id());
    }
    // With the photographs and nothing said of the SIFT index, the expansion
    // is refused for the index where its source is on, and runs where it is
    // off.
    let expand = registry::op("expand_all_track_views").unwrap();
    with_channels(&[1; IMAGES], |with_index| {
        let Photographs { images, pool } =
            <sfmtool_ops::AllPhotographs<'_> as Resources<'_>>::from_context(with_index)
                .expect("the context holds the photographs")
                .0;
        let photographs_only =
            OpContext::new(with_index.cache).with_photographs(Photographs { images, pool });
        let inputs = [ObjectValue::new(solve())];
        let refused = expand
            .run(&inputs, &json!({}), &photographs_only, &Progress::none())
            .expect_err("the run reads the SIFT index");
        assert_eq!(
            refused,
            OpError::MissingResource {
                resource: Resource::SiftIndex
            }
        );
        assert!(!refused.is_refusal());
        let off = json!({ "sift_index": { "enabled": false } });
        let run = expand.run(&inputs, &off, &photographs_only, &Progress::none());
        assert!(
            !matches!(run, Err(OpError::MissingResource { .. })),
            "{:?}",
            run.err()
        );
    });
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
    let mut pending = solve();
    pending.delete_points(&[0]).unwrap();
    for op in reconstruction_ops() {
        for input in [solve(), pending.clone()] {
            let run = |progress: &Progress<'_>| {
                with_placeholders(|ctx| {
                    op.run(
                        &[ObjectValue::new(input.clone())],
                        &json!({}),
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
            // own, so it is core's own cancelled error that converts.
            flag.store(false, Ordering::Relaxed);
            let cancel = |event: Event<'_>| {
                if matches!(event, Event::Enter { phase, .. } if phase != "decode images") {
                    flag.store(true, Ordering::Relaxed);
                }
            };
            let during = run(&Progress::to(&cancel).cancelled_by(&flag));
            assert!(flag.load(Ordering::Relaxed), "{} entered a stage", op.id());
            assert_eq!(during, Err(OpError::Cancelled), "{}", op.id());
        }
    }
}

/// Runs the prune through `DynOp` with no resource.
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
    let [OutputValue::Reconstruction(ReconstructionOutput::Next {
        reconstruction: next,
        map,
    })] = &run.outputs[..]
    else {
        panic!("one next reconstruction, not {:?}", run.outputs);
    };
    assert!(!next.has_edits());
    let position =
        |recon: &EditedReconstruction, i: u32| recon.point(i).map(|p| p.point().position);
    let mut reached = Vec::new();
    for i in edited.live_indexes() {
        if let Some(j) = map.forward(i) {
            assert_eq!(position(next, j), position(&edited, i), "point {i}");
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
    assert_eq!(position(next, landed), position(&solve(), survivor));

    // The core step gives the same value, map and report.
    let (direct, direct_map, report) =
        prune_covered_observations(&edited, &wide(), &Progress::none()).unwrap();
    assert_eq!(*map, direct_map);
    assert_eq!(run.values, report.to_value());
    PruneCoveredReport::schema()
        .check_values(&run.values)
        .unwrap();
    let hash = |recon: &EditedReconstruction| {
        let hashes = recon.base.content_xxh128().expect("hashes");
        hashes.content_xxh128
    };
    assert_eq!(hash(next), hash(&direct));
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

/// A prune that retires nothing says that the input stands, pending edits and
/// all, and gives no value to push.
#[test]
fn a_prune_that_retires_nothing_leaves_its_input_unchanged() {
    let mut edited = solve();
    edited.delete_points(&[0]).unwrap();
    for input in [solve(), edited] {
        let run = prune(&input, json!({}));
        let [OutputValue::Reconstruction(output @ ReconstructionOutput::Unchanged)] =
            &run.outputs[..]
        else {
            panic!("an unchanged reconstruction, not {:?}", run.outputs);
        };
        // The input is not renumbered, and the values name no point.
        assert!(input
            .live_indexes()
            .all(|i| output.map().forward(i) == Some(i)));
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
