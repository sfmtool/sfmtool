// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Expand All Track Views on real tracks: six points of the seoul_bull
//! ground truth and its photographs, which are checked in, with one
//! observation taken out of three of the tracks. The op through `Op` and
//! through `DynOp` gives what `expand_track_views` gives called directly; a
//! point gains back the observation taken from it, no point loses or
//! moves one; the values fit the op's values schema and their totals are
//! the sums of the per-point statuses; an input with a pending point edit
//! is materialised first; and the params with every source off are refused
//! by the path of the switch.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use sfmtool_core::bench::{
    expand_track_views, ExpandTrackViewsError, ExpandTrackViewsOptions, ExpandTrackViewsReport,
    GeometryViewSourceOptions,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions, TiledPhotograph};
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::reconstruction::PointMap;
use sfmtool_core::{EditedReconstruction, RigidTransform, SfmrReconstruction};
use sfmtool_ops::registry;
use sfmtool_ops::{
    AllPhotographs, ExpandAllTrackViews, ObjectType, ObjectValue, Op, OpContext, OpError,
    OutputValue, Photographs, PortRole, ReconstructionInput, ReconstructionOutput,
};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{ParamPath, Params, ParamsErrorKind, Values};
use sfmtool_progress::Progress;

/// How many points the test reconstruction keeps.
const POINTS: usize = 6;

/// How many of them have an observation taken out.
const SHORTENED: usize = 3;

/// Six points of the seoul_bull ground truth with its photographs and
/// poses, the first three with one observation taken out of their tracks,
/// and the image each of those was taken out of.
struct Shortened {
    recon: Arc<SfmrReconstruction>,
    sources: Vec<Arc<TiledPhotograph>>,
    poses: Vec<RigidTransform>,
    removed: Vec<u32>,
}

impl Shortened {
    fn get() -> &'static Shortened {
        static ONCE: OnceLock<Shortened> = OnceLock::new();
        ONCE.get_or_init(Shortened::load)
    }

    fn load() -> Self {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../test-data/images/seoul_bull_sculpture");
        let truth = SfmrReconstruction::load(
            &dir.join("seoul_bull_sculpture_ground_truth_v01.sfmr"),
            &Progress::none(),
        )
        .expect("the ground truth loads");
        let images = &truth.image_set.images;
        let paths: Vec<PathBuf> = images.iter().map(|i| dir.join(&i.name)).collect();
        let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
        let (found, _) = PhotographCache::new(PhotographCacheOptions {
            budget_bytes: 0,
            ..Default::default()
        })
        .get_many(&refs, &Progress::none())
        .expect("nothing cancels the decode");
        let sources: Vec<Arc<TiledPhotograph>> = found
            .into_iter()
            .map(|p| p.expect("every photograph is checked in"))
            .collect();
        let poses: Vec<RigidTransform> = images
            .iter()
            .map(|image| {
                let q = image.quaternion_wxyz;
                let t = image.translation_xyz;
                RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
            })
            .collect();

        // The first six points with at least eight observations, and no
        // other point.
        let offsets = &truth.point_set.observation_offsets;
        let kept: Vec<u32> = (0..truth.point_count())
            .filter(|&p| offsets[p + 1] - offsets[p] >= 8)
            .take(POINTS)
            .map(|p| p as u32)
            .collect();
        assert_eq!(kept.len(), POINTS);
        let dropped: Vec<u32> = (0..truth.point_count() as u32)
            .filter(|p| !kept.contains(p))
            .collect();
        let mut edited = EditedReconstruction::new(Arc::new(truth));
        edited.delete_points(&dropped).expect("live points");
        // Out of each of the first three, the last observation that is not
        // the point's reference observation.
        let mut removed = Vec::new();
        for &point in &kept[..SHORTENED] {
            let mut record = edited.point(point).expect("a kept point").to_record();
            let reference = record.reference_observation.unwrap_or(-1);
            let last = record.observations.len() as i32 - 1;
            let take = if reference == last { last - 1 } else { last };
            removed.push(record.observations.remove(take as usize).image_index);
            if reference > take {
                record.reference_observation = Some(reference - 1);
            }
            edited
                .replace_point(point, record)
                .expect("a shorter track");
        }
        let (recon, _) = edited.materialize();
        assert_eq!(recon.point_count(), POINTS);
        Self {
            recon: Arc::new(recon),
            sources,
            poses,
            removed,
        }
    }

    fn views(&self) -> Vec<ProjectedImage<'_>> {
        self.recon
            .image_set
            .images
            .iter()
            .zip(&self.poses)
            .zip(&self.sources)
            .map(|((image, cam_from_world), source)| ProjectedImage {
                camera: &self.recon.image_set.cameras[image.camera_index as usize],
                cam_from_world,
                source,
            })
            .collect()
    }

    fn edited(&self) -> EditedReconstruction {
        EditedReconstruction::new(Arc::clone(&self.recon))
    }
}

/// Each observation of point `p` of `recon`: its image and its keypoint.
fn observations(recon: &SfmrReconstruction, p: usize) -> Vec<(u32, [f32; 2])> {
    let set = &recon.point_set;
    let keypoints = set.keypoints_xy().expect("inline keypoints");
    (set.observation_offsets[p]..set.observation_offsets[p + 1])
        .map(|row| {
            (
                set.tracks[row].image_index,
                [keypoints[[row, 0]], keypoints[[row, 1]]],
            )
        })
        .collect()
}

/// The next reconstruction of `output`, with its map.
fn next_of(output: ReconstructionOutput) -> (Arc<EditedReconstruction>, PointMap) {
    match output {
        ReconstructionOutput::Next {
            reconstruction,
            map,
        } => (reconstruction, map),
        ReconstructionOutput::Unchanged { .. } => panic!("the run changed something"),
    }
}

/// A run that adds nothing says that its input stands, pending edits and all,
/// and its map leads from each live index of the input to the point's status.
/// No image of a real track agrees with it perfectly, so a bar of 1 admits
/// none.
#[test]
fn an_expansion_that_adds_nothing_leaves_its_input_unchanged() {
    let shortened = Shortened::get();
    let views = shortened.views();
    let pool = RegionPool::for_kernel_call();
    let mut pending = shortened.edited();
    pending.delete_points(&[0, 1]).expect("live points");
    let record = pending.point(3).expect("a live point").to_record();
    let replaced = pending.replace_point(3, record).expect("a live point");
    let live: Vec<u32> = pending.live_indexes().collect();
    assert_eq!((&live[..], replaced), (&[2, 4, 5, 6][..], 6));
    let run = registry::op("expand_all_track_views")
        .unwrap()
        .run(
            &[ObjectValue::new(pending.clone())],
            &json!({ "geometry": { "min_relative_zncc": 1.0 } }),
            &OpContext::new().with_photographs(Photographs {
                images: &views,
                pool: &pool,
            }),
            &Progress::none(),
        )
        .expect("the op runs");
    let [OutputValue::Reconstruction(ReconstructionOutput::Unchanged { map })] = &run.outputs[..]
    else {
        panic!("an unchanged reconstruction, not {:?}", run.outputs);
    };
    // The values number the points of the merged input. The same position at
    // both ends of the map says it is the same point.
    let merged = pending.materialize().0;
    let reported: Vec<u32> = live.iter().map(|&i| map.forward(i).unwrap()).collect();
    assert_eq!(reported, [0, 2, 3, 1]);
    for (&i, &k) in live.iter().zip(&reported) {
        assert_eq!(
            merged.point_set.points[k as usize].position,
            pending.point(i).unwrap().point().position
        );
        assert_eq!(run.values["points"][k as usize]["index"], json!(k));
    }
    assert_eq!((map.forward(0), map.forward(3)), (None, None));
    assert_eq!(run.values["searched"], json!(4));
    assert_eq!(run.values["added"], json!(0));
}

#[test]
fn the_op_is_registered_with_a_geometry_source_that_is_on() {
    let op = registry::op("expand_all_track_views").expect("registered");
    assert_eq!(op.meta().title, "Expand All Track Views");
    assert_eq!(op.inputs().len(), 1);
    assert_eq!(op.inputs()[0].object_type, ObjectType::Reconstruction);
    assert_eq!(
        op.outputs()[0].role,
        Some(PortRole::Replaces(op.inputs()[0].name))
    );
    // The defaults: the geometry on, at Geometry Search's bar.
    let defaults = ExpandTrackViewsOptions::default();
    assert_eq!(
        defaults.to_value(),
        json!({ "geometry": { "enabled": true, "min_relative_zncc": 0.7 } })
    );
    assert_eq!(
        ExpandTrackViewsOptions::from_value(&json!({})).unwrap(),
        defaults
    );
    let fields: Vec<&str> = op.params_schema().fields.iter().map(|f| f.name).collect();
    assert_eq!(fields, ["geometry"]);
}

#[test]
fn every_source_off_and_a_bad_bar_are_refused_by_path() {
    let shortened = Shortened::get();
    let op = registry::op("expand_all_track_views").unwrap();
    let inputs = [ObjectValue::new(shortened.edited())];
    let views = shortened.views();
    let pool = RegionPool::for_kernel_call();
    let photographs = Photographs {
        images: &views,
        pool: &pool,
    };
    let ctx = OpContext::new().with_photographs(photographs);
    let off = json!({ "geometry": { "enabled": false } });
    let expected = OpError::NoViewSource {
        path: ParamPath::root().key("geometry").key("enabled"),
    };
    assert_eq!(op.check(&inputs, &off).unwrap_err(), expected);
    assert_eq!(
        op.run(&inputs, &off, &ctx, &Progress::none()).unwrap_err(),
        expected
    );
    assert!(
        expected.to_string().starts_with("`geometry.enabled`:"),
        "{expected}"
    );
    // The check of the params alone, which needs no reconstruction, refuses
    // the same and passes the defaults.
    let all_off = ExpandTrackViewsOptions {
        geometry: GeometryViewSourceOptions {
            enabled: false,
            ..Default::default()
        },
    };
    assert_eq!(
        ExpandAllTrackViews::check_params(&all_off).unwrap_err(),
        expected
    );
    ExpandAllTrackViews::check_params(&ExpandTrackViewsOptions::default()).unwrap();
    // With the switch on, the same params pass the check.
    op.check(&inputs, &json!({ "geometry": { "enabled": true } }))
        .unwrap();

    // A bar out of range is refused by the schema, by its path.
    let high = json!({ "geometry": { "min_relative_zncc": 1.5 } });
    let Err(OpError::Params(e)) = op.check(&inputs, &high) else {
        panic!("a bar of 1.5 is refused");
    };
    assert_eq!(
        e.path(),
        &ParamPath::root().key("geometry").key("min_relative_zncc")
    );
    assert!(matches!(e.kind(), ParamsErrorKind::OutOfRange { .. }));
    // A typed caller's is refused by the op's own check.
    let typed = ExpandTrackViewsOptions {
        geometry: GeometryViewSourceOptions {
            min_relative_zncc: 1.5,
            ..Default::default()
        },
    };
    let typed_inputs = ReconstructionInput {
        reconstruction: Arc::new(shortened.edited()),
    };
    assert_eq!(
        ExpandAllTrackViews::check(&typed_inputs, &typed).unwrap_err(),
        OpError::ExpandTrackViews(ExpandTrackViewsError::BadMinRelativeZncc(1.5))
    );
    // An object of another count is refused before the params are run.
    assert!(matches!(
        op.check(&[], &json!({})),
        Err(OpError::PortCount {
            expected: 1,
            got: 0
        })
    ));
}

#[test]
fn the_op_is_expand_track_views_and_gives_back_the_observations_taken_out() {
    let shortened = Shortened::get();
    let views = shortened.views();
    let pool = RegionPool::for_kernel_call();
    let photographs = Photographs {
        images: &views,
        pool: &pool,
    };
    let ctx = OpContext::new().with_photographs(photographs);
    let options = ExpandTrackViewsOptions::default();
    let (direct, direct_report) =
        expand_track_views(&shortened.recon, &views, &pool, &options, &Progress::none())
            .expect("the run expands");
    let (typed, typed_report) = ExpandAllTrackViews::run(
        ReconstructionInput {
            reconstruction: Arc::new(shortened.edited()),
        },
        &options,
        AllPhotographs(photographs),
        &Progress::none(),
    )
    .expect("the op runs");
    let dynamic = registry::op("expand_all_track_views")
        .unwrap()
        .run(
            &[ObjectValue::new(shortened.edited())],
            &json!({}),
            &ctx,
            &Progress::none(),
        )
        .expect("the op runs through DynOp");

    // The three give one report and one reconstruction.
    assert_eq!(typed_report, direct_report);
    assert_eq!(dynamic.values, direct_report.to_value());
    let [OutputValue::Reconstruction(ReconstructionOutput::Next {
        reconstruction: output,
        map,
    })] = &dynamic.outputs[..]
    else {
        panic!("one next reconstruction, not {:?}", dynamic.outputs);
    };
    assert_eq!(map.forward(2), Some(2));
    let (typed, _) = next_of(typed);
    assert!(!output.has_edits() && !typed.has_edits());
    for p in 0..POINTS {
        let expected = observations(&direct, p);
        assert_eq!(observations(&typed.base, p), expected);
        assert_eq!(observations(&output.base, p), expected);
    }

    // The values fit the schema, and the totals are the sums of the
    // per-point statuses.
    ExpandTrackViewsReport::schema()
        .check_values(&dynamic.values)
        .unwrap();
    let points = dynamic.values["points"].as_array().unwrap();
    assert_eq!(points.len(), POINTS);
    let sum = |key: &str| -> u64 {
        points
            .iter()
            .filter_map(|p| p["outcome"][key].as_u64())
            .sum()
    };
    let count = |kind: &str| {
        points
            .iter()
            .filter(|p| p["outcome"]["kind"] == kind)
            .count() as u64
    };
    assert_eq!(dynamic.values["added"], json!(sum("added")));
    assert_eq!(dynamic.values["candidates"], json!(sum("candidates")));
    assert_eq!(dynamic.values["searched"], json!(count("searched")));
    let skipped: u64 = (dynamic.values["skipped"].as_object().unwrap().values())
        .map(|n: &Value| n.as_u64().unwrap())
        .sum();
    assert_eq!(skipped + count("searched"), POINTS as u64);
    assert_eq!(count("searched"), POINTS as u64);

    // Each point's status is at its index, and each added observation is
    // one the output's track has and the input's did not.
    let mut added_rows = 0;
    for (p, point) in points.iter().enumerate() {
        assert_eq!(point["index"], json!(p));
        let before = observations(&shortened.recon, p);
        let after = observations(&direct, p);
        // No observation the point had is gone or moved.
        for observation in &before {
            assert!(after.contains(observation), "point {p}: {observation:?}");
        }
        let gained: Vec<u64> = after
            .iter()
            .filter(|(image, _)| !before.iter().any(|(i, _)| i == image))
            .map(|(image, _)| u64::from(*image))
            .collect();
        let reported: Vec<u64> = (point["outcome"]["added_images"].as_array().unwrap().iter())
            .map(|i| i.as_u64().unwrap())
            .collect();
        assert_eq!(gained, reported, "point {p}");
        assert_eq!(after.len(), before.len() + gained.len());
        added_rows += gained.len();
    }
    assert_eq!(direct_report.added, added_rows);

    // A point an observation was taken out of gains it back where the
    // geometry admits the image and the thresholds take it in. Not every
    // real track does: on this data two of the three do, and the third's
    // candidate is left out by the thresholds. The test asks only that
    // one does.
    let regained = (shortened.removed.iter().enumerate())
        .filter(|&(p, &image)| observations(&direct, p).iter().any(|(i, _)| *i == image))
        .count();
    assert!(regained >= 1, "{:?}", direct_report.points);

    // An input with a pending point edit is materialised first: with the
    // last point deleted and not merged, the output holds the other five,
    // each with the track the run over all six gave it, and no edit.
    let mut pending = shortened.edited();
    pending
        .delete_points(&[POINTS as u32 - 1])
        .expect("a live point");
    assert!(pending.has_edits());
    let (merged, merged_report) = ExpandAllTrackViews::run(
        ReconstructionInput {
            reconstruction: Arc::new(pending),
        },
        &options,
        AllPhotographs(photographs),
        &Progress::none(),
    )
    .expect("the op runs on pending edits");
    let (merged, map) = next_of(merged);
    assert_eq!(map.forward(POINTS as u32 - 1), None);
    assert!(!merged.has_edits());
    assert_eq!(merged.base.point_count(), POINTS - 1);
    assert_eq!(merged_report.points.len(), POINTS - 1);
    for p in 0..POINTS - 1 {
        assert_eq!(observations(&merged.base, p), observations(&direct, p));
    }
}
