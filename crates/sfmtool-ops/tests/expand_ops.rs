// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Expand All Track Views on real tracks: six points of the seoul_bull
//! ground truth and its photographs, which are checked in, with one
//! observation taken out of three of the tracks. The op through `Op` and
//! through `DynOp` gives what `expand_track_views` gives called directly; a
//! point gains back the observation taken from it, no point loses or
//! moves one; the values fit the op's values schema and their totals are
//! the sums of the per-point statuses; an input with a pending point edit
//! is materialised first; the params with every source off are refused by
//! the path of the switch; and a run loads the photographs and, where its source
//! is switched on, the SIFT index through the workspace's cache, builds an index
//! that is not there, and reports one it cannot have.
//!
//! A run that may write a file has a workspace of its own in a temporary
//! directory.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, OnceLock};
use std::time::Duration;

use sfmtool_core::bench::{
    expand_track_views, ExpandTrackViewsError, ExpandTrackViewsOptions, ExpandTrackViewsReport,
    GeometryViewSourceOptions, SiftIndexSource, SiftIndexViewSourceOptions,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions, TiledPhotograph};
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::reconstruction::PointMap;
use sfmtool_core::workspace::cache::{WorkspaceCache, WorkspaceCacheError, WorkspaceCacheOptions};
use sfmtool_core::{EditedReconstruction, RigidTransform, SfmrReconstruction};
use sfmtool_ops::registry;
use sfmtool_ops::{
    replaced_reconstruction, DynRun, ExpandAllTrackViews, ObjectType, ObjectValue, Op, OpContext,
    OpError, OutputValue, PhotographScope, PortRole, ReconstructionInput, Replaced,
    SiftIndexAbsent,
};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{ParamPath, Params, ParamsErrorKind, Values};
use sfmtool_progress::{Event, Progress};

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
    /// The cache of a run's context, given the same photographs. The workspace is
    /// the checked-in one, in which no image has a `.sift` file, and this cache
    /// writes none.
    cache: WorkspaceCache,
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
        let given = sources.iter().map(|s| TiledPhotograph::clone(s)).collect();
        let cache = WorkspaceCache::with_photographs(&recon.workspace_dir, given);
        Self {
            recon: Arc::new(recon),
            sources,
            cache,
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

/// The workspace files that hold no photograph, by their paths.
fn written(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut open = vec![dir.to_path_buf()];
    while let Some(dir) = open.pop() {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                open.push(path);
            } else if path.extension().is_none_or(|e| e != "jpg") {
                files.push(path);
            }
        }
    }
    files.sort();
    files
}

/// Eight points of seoul_bull's checked-in solve file, whose tracks were made
/// from SIFT features, so that the index proposes images for them, in a workspace
/// of its own: a temporary directory that holds the photographs and no other file.
struct Workspace {
    dir: tempfile::TempDir,
    recon: Arc<SfmrReconstruction>,
}

impl Workspace {
    fn new() -> Self {
        static ONCE: OnceLock<SfmrReconstruction> = OnceLock::new();
        let some_points = ONCE.get_or_init(|| {
            let name = "seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr";
            let path = Shortened::get().recon.workspace_dir.join(name);
            let solve = SfmrReconstruction::load(&path, &Progress::none());
            let mut edited = EditedReconstruction::new(Arc::new(solve.expect("it loads")));
            let others: Vec<u32> = edited.live_indexes().skip(8).collect();
            edited.delete_points(&others).expect("live points");
            edited.materialize().0
        });
        let mut recon = some_points.clone();
        let dir = tempfile::tempdir().expect("a temporary directory");
        for image in &recon.image_set.images {
            let to = dir.path().join(&image.name);
            std::fs::create_dir_all(to.parent().unwrap()).unwrap();
            std::fs::copy(recon.workspace_dir.join(&image.name), to).unwrap();
        }
        recon.workspace_dir = dir.path().to_path_buf();
        let recon = Arc::new(recon);
        Self { dir, recon }
    }

    /// A cache of the workspace that has read nothing, and builds what is missing
    /// where `build_missing` is set.
    fn cache(&self, build_missing: bool) -> WorkspaceCache {
        let photographs = PhotographCache::new(PhotographCacheOptions::default());
        let options = WorkspaceCacheOptions {
            build_missing,
            ..Default::default()
        };
        WorkspaceCache::new(self.dir.path(), Arc::new(photographs), options)
    }

    /// A cache of the workspace that was given its photographs.
    fn given_photographs(&self) -> WorkspaceCache {
        let shortened = Shortened::get();
        let names = |recon: &SfmrReconstruction| -> Vec<String> {
            let images = recon.image_set.images.iter();
            images.map(|image| image.name.clone()).collect()
        };
        assert_eq!(names(&self.recon), names(&shortened.recon));
        let photographs = shortened.sources.iter();
        let photographs = photographs.map(|s| TiledPhotograph::clone(s)).collect();
        WorkspaceCache::with_photographs(self.dir.path(), photographs)
    }

    fn inputs(&self) -> [ObjectValue; 1] {
        let edited = EditedReconstruction::new(Arc::clone(&self.recon));
        [ObjectValue::new(edited)]
    }

    /// The op's run at `params` with `cache`, and the phases it entered at its top.
    fn run(
        &self,
        cache: &WorkspaceCache,
        params: &Value,
    ) -> (Result<DynRun, OpError>, Vec<String>) {
        entered(|progress| {
            let op = registry::op("expand_all_track_views").unwrap();
            op.run(&self.inputs(), params, &OpContext::new(cache), progress)
        })
    }

    /// The phases of a run at the defaults that is cancelled when `at` says so of
    /// an event. Its input has a point deleted, which the run would merge after its
    /// load, in a phase of its own.
    fn cancelled_at(
        &self,
        cache: &WorkspaceCache,
        at: impl Fn(&Event<'_>) -> bool + Sync,
    ) -> Vec<String> {
        let flag = AtomicBool::new(false);
        let phases = Mutex::new(Vec::new());
        let sink = |event: Event<'_>| {
            if let Event::Enter { phase, depth: 0 } = event {
                phases.lock().unwrap().push(phase.to_owned());
            }
            flag.fetch_or(at(&event), Ordering::SeqCst);
        };
        let op = registry::op("expand_all_track_views").unwrap();
        let progress = Progress::to(&sink).cancelled_by(&flag);
        let mut edited = EditedReconstruction::new(Arc::clone(&self.recon));
        edited.delete_points(&[0]).expect("a live point");
        let run = op.run(
            &[ObjectValue::new(edited)],
            &json!({}),
            &OpContext::new(cache),
            &progress,
        );
        assert_eq!(run.map(|_| ()), Err(OpError::Cancelled));
        assert!(flag.load(Ordering::SeqCst), "nothing cancelled the run");
        phases.into_inner().unwrap()
    }
}

/// What `run` answers, and the phases it entered at its top.
fn entered<R>(run: impl FnOnce(&Progress<'_>) -> R) -> (R, Vec<String>) {
    let phases = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Enter { phase, depth: 0 } = event {
            phases.lock().unwrap().push(phase.to_owned());
        }
    };
    let answer = run(&Progress::to(&sink));
    (answer, phases.into_inner().unwrap())
}

/// The content hash of `recon`.
fn content(recon: &SfmrReconstruction) -> String {
    recon.content_xxh128().expect("hashes").content_xxh128
}

/// The content hash of the next reconstruction that `run` gives.
fn next_content(run: &DynRun) -> String {
    let output = replaced_reconstruction(
        registry::op("expand_all_track_views").unwrap(),
        run.outputs.clone(),
    )
    .unwrap();
    let Replaced::Next {
        object: reconstruction,
        ..
    } = output
    else {
        panic!("a next reconstruction, not {output:?}");
    };
    assert!(!reconstruction.has_edits());
    content(&reconstruction.base)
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
fn next_of(output: Replaced<EditedReconstruction>) -> (Arc<EditedReconstruction>, PointMap) {
    match output {
        Replaced::Next { object, maps, .. } => (object, maps.points),
        Replaced::Unchanged => panic!("the run changed something"),
    }
}

/// A run that adds nothing gives its input with the pending edits merged, and the
/// statuses go by the indexes there, one per point. No image of a real track
/// agrees with it perfectly, so a bar of 1 admits none.
#[test]
fn an_expansion_that_adds_nothing_gives_its_input_merged() {
    let shortened = Shortened::get();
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
            &OpContext::new(&shortened.cache),
            &Progress::none(),
        )
        .expect("the op runs");
    let output = replaced_reconstruction(
        registry::op("expand_all_track_views").unwrap(),
        run.outputs.clone(),
    )
    .unwrap();
    assert!(output.changed_nothing());
    let (next, map) = next_of(output);
    assert!(!next.has_edits());
    assert_eq!(next_content(&run), content(&pending.materialize().0));
    // The merge puts the replaced point back in its place, the second left.
    let led: Vec<Option<u32>> = live.iter().map(|&i| map.forward(i)).collect();
    assert_eq!(led, [0, 2, 3, 1].map(Some));
    let points = run.values["points"].as_array().unwrap();
    let reported: Vec<&Value> = points.iter().map(|p| &p["index"]).collect();
    assert_eq!(reported, [0, 1, 2, 3]);
    ExpandTrackViewsReport::schema()
        .check_values(&run.values)
        .unwrap();
    assert_eq!(run.values["searched"], json!(4));
    assert_eq!(run.values["added"], json!(0));
}

#[test]
fn the_op_is_registered_with_both_sources_on() {
    let op = registry::op("expand_all_track_views").expect("registered");
    assert_eq!(op.meta().title, "Expand All Track Views");
    assert_eq!(op.inputs().len(), 1);
    assert_eq!(op.inputs()[0].object_type, ObjectType::Reconstruction);
    assert_eq!(
        op.outputs()[0].role,
        Some(PortRole::Replaces(op.inputs()[0].name))
    );
    // The defaults: the geometry on, at Geometry Search's bar, and the SIFT
    // index on, at the descriptor search's constellation size and bar.
    let defaults = ExpandTrackViewsOptions::default();
    assert_eq!(
        defaults.to_value(),
        json!({
            "geometry": {
                "enabled": true,
                "min_relative_zncc": 0.7,
                "min_relative_zncc_long_move": 0.85,
            },
            "sift_index": { "enabled": true, "constellation_target": 50, "min_inliers": 8 },
        })
    );
    assert_eq!(
        ExpandTrackViewsOptions::from_value(&json!({})).unwrap(),
        defaults
    );
    let fields: Vec<&str> = op.params_schema().fields.iter().map(|f| f.name).collect();
    assert_eq!(fields, ["geometry", "sift_index"]);
}

#[test]
fn every_source_off_and_a_bad_bar_are_refused_by_path() {
    let shortened = Shortened::get();
    let op = registry::op("expand_all_track_views").unwrap();
    let inputs = [ObjectValue::new(shortened.edited())];
    let ctx = OpContext::new(&shortened.cache);
    let off = json!({ "geometry": { "enabled": false }, "sift_index": { "enabled": false } });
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
        sift_index: SiftIndexViewSourceOptions {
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
    let typed = |min_relative_zncc, min_relative_zncc_long_move| ExpandTrackViewsOptions {
        geometry: GeometryViewSourceOptions {
            enabled: true,
            min_relative_zncc,
            min_relative_zncc_long_move,
        },
        ..Default::default()
    };
    let typed_inputs = ReconstructionInput {
        reconstruction: Arc::new(shortened.edited()),
    };
    let refused = OpError::ExpandTrackViews(ExpandTrackViewsError::BadMinRelativeZncc(1.5));
    assert_eq!(
        ExpandAllTrackViews::check(&typed_inputs, &typed(1.5, 0.85)).unwrap_err(),
        refused
    );
    let refused = OpError::ExpandTrackViews(ExpandTrackViewsError::BadMinRelativeZnccLongMove(1.5));
    assert!(refused.is_refusal());
    assert_eq!(
        ExpandAllTrackViews::check(&typed_inputs, &typed(0.7, 1.5)).unwrap_err(),
        refused
    );
    // Its run asks that check before it reads anything.
    let (run, phases) = entered(|progress| {
        ExpandAllTrackViews::run(typed_inputs, &typed(0.7, 1.5), &ctx, progress).map(|_| ())
    });
    assert_eq!((run, phases), (Err(refused), Vec::new()));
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
    let ctx = OpContext::new(&shortened.cache);
    let options = ExpandTrackViewsOptions::default();
    let (direct, direct_report) = expand_track_views(
        &shortened.recon,
        &views,
        &RegionPool::for_kernel_call(),
        Err(SiftIndexAbsent::NoFeatures),
        &options,
        &Progress::none(),
    )
    .expect("the run expands");
    let (typed, typed_report) = ExpandAllTrackViews::run(
        ReconstructionInput {
            reconstruction: Arc::new(shortened.edited()),
        },
        &options,
        &ctx,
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
    let output = replaced_reconstruction(
        registry::op("expand_all_track_views").unwrap(),
        dynamic.outputs.clone(),
    )
    .unwrap();
    let Replaced::Next {
        object: output,
        maps,
        ..
    } = output
    else {
        panic!("a next reconstruction, not {output:?}");
    };
    let map = maps.points;
    assert_eq!(map.forward(2), Some(2));
    let (typed, _) = next_of(typed);
    assert!(!output.has_edits() && !typed.has_edits());
    assert_eq!(content(&typed.base), content(&direct));
    assert_eq!(content(&output.base), content(&direct));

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
        &ctx,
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

/// What a run gives in a workspace of files is what `expand_track_views` gives on
/// photographs decoded and an index opened beforehand, by another cache. The
/// first run extracts the features and builds the index, before it decodes a
/// photograph, and the next run finds both; each photograph is decoded once for
/// the two. A run whose cache was given the photographs finds the index too. A
/// run with the index's source switched off does not look for it.
#[test]
fn a_run_that_loads_gives_what_core_gives_on_what_is_loaded_beforehand() {
    let workspace = Workspace::new();
    let cache = workspace.cache(true);
    let (first, phases) = workspace.run(&cache, &json!({}));
    let first = first.expect("the run builds what it reads");
    let finds = ["find the SIFT index"];
    let builds = ["build SIFT features", "build SIFT index"];
    let expands = [
        "decode images",
        "expand track views",
        "write back",
        "read regions",
    ];
    assert_eq!(phases, [&finds[..], &builds, &expands].concat());
    let decodes = || cache.stats().photographs.photographs_decoded;
    let images = workspace.recon.image_count();
    assert_eq!(decodes(), images as u64);
    let built = written(workspace.dir.path());
    let of_kind = |kind: &str| {
        let files = built.iter();
        files
            .filter(|f| f.extension().is_some_and(|e| e == kind))
            .count()
    };
    assert_eq!((of_kind("sift"), of_kind("kdf")), (images, 1));

    let prepared = workspace.cache(false);
    let index = prepared
        .sift_index(&workspace.recon, &Progress::none())
        .expect("the files are whole")
        .expect("the run built it");
    let every: Vec<usize> = (0..images).collect();
    let read = prepared
        .read_views(&workspace.recon, &every, &Progress::none())
        .expect("every photograph is there");
    let direct = |index: Result<SiftIndexSource<'_>, SiftIndexAbsent>, params: &Value| {
        let (next, report) = expand_track_views(
            &workspace.recon,
            &read.views(),
            &RegionPool::for_kernel_call(),
            index,
            &ExpandTrackViewsOptions::from_value(params).expect("settings of the op"),
            &Progress::none(),
        )
        .expect("the run expands");
        (content(&next), report)
    };
    let (expected, report) = direct(Ok(index.source()), &json!({}));
    assert_eq!(report.sift_index_skipped, None);
    assert!(report.added_by_both > 0);
    assert_eq!(first.values, report.to_value());
    assert_eq!(next_content(&first), expected);

    let (second, phases) = workspace.run(&cache, &json!({}));
    assert_eq!(phases, [&finds[..], &expands].concat());
    assert_eq!(decodes(), images as u64);
    let given = workspace.given_photographs();
    for again in [second, workspace.run(&given, &json!({})).0] {
        let again = again.expect("the index is there");
        assert_eq!(again.values, first.values);
        assert_eq!(next_content(&again), expected);
    }

    let off = json!({ "sift_index": { "enabled": false } });
    let (geometry, phases) = workspace.run(&cache, &off);
    let geometry = geometry.expect("a run that reads no index");
    assert_eq!(phases, expands);
    let (expected, report) = direct(Err(SiftIndexAbsent::NotBuilt), &off);
    assert_eq!(geometry.values, report.to_value());
    assert_eq!(geometry.values["sift_index_skipped"], Value::Null);
    assert_eq!(next_content(&geometry), expected);
    let said = &geometry.text.outcome;
    assert!(!said.contains("SIFT index"), "{said}");
    assert_eq!(written(workspace.dir.path()), built);
}

/// An index the run cannot have is no refusal: the values and the sentence give
/// the reason, the run is the geometry's, and with the geometry off it changes
/// nothing. A cache that may not build, or was given its photographs, writes
/// nothing; one that may, and a file stands where the indexes go, answers that
/// they cannot be written.
#[test]
fn an_index_the_run_cannot_have_is_reported_with_its_reason() {
    let workspace = Workspace::new();
    let (looks, builds) = (workspace.cache(false), workspace.cache(true));
    let geometry = json!({ "sift_index": { "enabled": false } });
    let (geometry, _) = workspace.run(&builds, &geometry);
    let geometry = geometry.expect("a run that reads no index");
    assert!(geometry.values["added"].as_u64().unwrap() > 0);
    assert!(written(workspace.dir.path()).is_empty());

    let reported = |cache: &WorkspaceCache, wire: &str, said: &str| {
        let before = written(workspace.dir.path());
        let (run, phases) = workspace.run(cache, &json!({}));
        let run = run.expect("an absent index is not a refusal");
        assert_eq!(run.values["sift_index_skipped"], json!(wire));
        assert_eq!(run.values["points"], geometry.values["points"]);
        assert_eq!(next_content(&run), next_content(&geometry));
        let said = format!("the SIFT index was not asked: {said}");
        assert!(run.text.outcome.contains(&said), "{}", run.text.outcome);
        // With the index the one source on, the run changes nothing.
        let alone = json!({ "geometry": { "enabled": false } });
        let (alone, _) = workspace.run(cache, &alone);
        let alone = alone.expect("an absent index is not a refusal");
        assert!(matches!(&alone.outputs[..], [OutputValue::Unchanged]));
        assert_eq!(alone.values["sift_index_skipped"], json!(wire));
        assert_eq!(alone.values["candidates"], json!(0));
        let said = &alone.text.outcome;
        assert!(said.contains("no source was asked"), "{said}");
        assert_eq!(written(workspace.dir.path()), before);
        phases
    };

    let no_features = "no image has a .sift file";
    let phases = reported(&looks, "no_features", no_features);
    assert_eq!(phases[..2], ["find the SIFT index", "decode images"]);
    let given = workspace.given_photographs();
    reported(&given, "no_features", no_features);

    // The features are extracted and stay, and the index has no place to go.
    let in_the_way = workspace.dir.path().join(".sfm-sift-indexes");
    std::fs::write(&in_the_way, b"").unwrap();
    let first = workspace.run(&builds, &json!({})).0;
    let first = first.expect("an absent index is not a refusal");
    assert_eq!(first.values["sift_index_skipped"], json!("not_writable"));
    let unwritable = "it cannot be written in the workspace";
    reported(&builds, "not_writable", unwritable);
    std::fs::remove_file(in_the_way).unwrap();

    let not_built = "the workspace has no index of these images";
    reported(&looks, "not_built", not_built);
    reported(&given, "not_built", not_built);
}

/// What the cache cannot answer fails the run before it merges an edit or
/// searches for a point, and is no refusal of the request. With the index's
/// source on, the request for the index meets it first.
#[test]
fn a_run_that_cannot_load_says_why() {
    let workspace = Workspace::new();
    let shortened = Shortened::get();
    let images = workspace.recon.image_count();
    let failure = |cache: &WorkspaceCache, params: &Value| {
        let (run, phases) = workspace.run(cache, params);
        let error = run.map(|_| ()).unwrap_err();
        assert!(!error.is_refusal(), "{error}");
        match error {
            OpError::WorkspaceCache(error) => (error, phases),
            other => panic!("an error of the cache, not {other:?}"),
        }
    };
    let (both, geometry) = (json!({}), json!({ "sift_index": { "enabled": false } }));
    let (find, decode) = ("find the SIFT index", "decode images");

    // The photograph of an image that no track of the input observes: the run
    // reads every one.
    let edited = EditedReconstruction::new(Arc::clone(&workspace.recon));
    let observed = PhotographScope::Observed.images(&edited);
    let unobserved = (0..images).find(|image| !observed.contains(image));
    let unobserved = unobserved.expect("eight points leave an image out");
    let name = &workspace.recon.image_set.images[unobserved].name;
    std::fs::remove_file(workspace.dir.path().join(name)).unwrap();
    for (params, phase) in [(&both, find), (&geometry, decode)] {
        let cache = workspace.cache(true);
        let (error, phases) = failure(&cache, params);
        let WorkspaceCacheError::Photograph { image, .. } = &error else {
            panic!("a photograph that is not there, not {error:?}");
        };
        assert_eq!((image, &phases[..]), (name, &[phase.to_owned()][..]));
        assert_eq!(cache.stats().photographs.decodes, 0);
    }
    assert!(written(workspace.dir.path()).is_empty());

    let too_few = WorkspaceCache::with_photographs(workspace.dir.path(), Vec::new());
    let (error, phases) = failure(&too_few, &both);
    let photographs = 0;
    let expected = WorkspaceCacheError::SuppliedPhotographs {
        photographs,
        images,
    };
    assert_eq!(
        (error, &phases[..]),
        (expected, &[find, decode].map(String::from)[..])
    );
    for (params, phase) in [(&both, find), (&geometry, decode)] {
        let (error, phases) = failure(&shortened.cache, params);
        assert!(
            matches!(error, WorkspaceCacheError::OtherWorkspace { .. }),
            "{error:?}"
        );
        assert_eq!(phases, [phase]);
    }
}

/// On a reconstruction that records another feature tool and has none of its
/// `.sift` files, a run with the index's source on fails before it reads a
/// photograph, extracts nothing and is no refusal of the request; one with the
/// source off needs no features and runs.
#[test]
fn a_run_extracts_no_features_of_another_tool() {
    let mut workspace = Workspace::new();
    let recon = Arc::make_mut(&mut workspace.recon);
    recon.metadata.workspace.contents.feature_tool = "colmap".to_owned();
    let cache = workspace.cache(true);
    let (run, phases) = workspace.run(&cache, &json!({}));
    let error = run.map(|_| ()).unwrap_err();
    assert!(!error.is_refusal(), "{error}");
    let expected = WorkspaceCacheError::FeaturesOfAnotherTool {
        tool: "colmap".to_owned(),
        observations_index_them: false,
    };
    assert_eq!(error, OpError::WorkspaceCache(expected));
    assert_eq!(phases, ["find the SIFT index"]);
    assert!(written(workspace.dir.path()).is_empty());

    let (run, _) = workspace.run(&cache, &json!({ "sift_index": { "enabled": false } }));
    assert_eq!(
        run.expect("it runs").values["sift_index_skipped"],
        Value::Null
    );
    assert!(written(workspace.dir.path()).is_empty());
}

/// A cancel ends the run as [`OpError::Cancelled`] wherever its load has got to:
/// before the run, in the look for the index, while the features are extracted,
/// while the index is built, and as the photographs are read. A build that is
/// cancelled leaves no index and keeps the `.sift` files it wrote.
#[test]
fn a_run_can_be_cancelled_wherever_its_load_is() {
    let workspace = Workspace::new();
    let cache = workspace.cache(true);
    let on_entering = |wanted: &'static str| move |event: &Event<'_>| matches!(event, Event::Enter { phase, .. } if *phase == wanted);
    let find = "find the SIFT index";
    let (features, index) = ("build SIFT features", "build SIFT index");
    let flag = AtomicBool::new(true);
    let op = registry::op("expand_all_track_views").unwrap();
    let (run, phases) = entered(|progress| {
        let progress = progress.cancelled_by(&flag);
        op.run(
            &workspace.inputs(),
            &json!({}),
            &OpContext::new(&cache),
            &progress,
        )
        .map(|_| ())
    });
    assert_eq!((run, phases), (Err(OpError::Cancelled), Vec::new()));

    let cancelled = |wanted| workspace.cancelled_at(&cache, on_entering(wanted));
    assert_eq!(cancelled(find), [find]);
    assert_eq!(cancelled(features), [find, features]);
    assert!(written(workspace.dir.path()).is_empty());
    assert_eq!(cancelled(index), [find, features, index]);
    let images = workspace.recon.image_count();
    let sift = written(workspace.dir.path());
    assert_eq!(sift.len(), images);
    assert!(sift.iter().all(|path| path.extension().unwrap() == "sift"));
    assert_eq!(cache.stats().photographs.decodes, 0);

    let found = cache.sift_index(&workspace.recon, &Progress::none());
    assert!(matches!(found, Ok(Ok(_))), "the files are there");
    let left_the_read = |event: &Event<'_>| matches!(event, Event::Leave { phase, .. } if *phase == "decode images");
    let phases = workspace.cancelled_at(&cache, left_the_read);
    assert_eq!(phases, [find, "decode images"]);
}

/// A run that waits for another run's build of the index stops when it is
/// cancelled, while the other still builds.
#[test]
fn a_run_that_waits_for_another_s_build_can_be_cancelled() {
    let workspace = Workspace::new();
    let cache = workspace.cache(true);
    let (building, builds) = mpsc::channel();
    let (waited, ended) = mpsc::channel::<()>();
    let ended = Mutex::new(ended);
    // Far above the time a run takes here, so that a wait that never ends is a
    // failure.
    let hang = Duration::from_secs(120);
    std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            workspace.cancelled_at(&cache, |event| {
                let builds = matches!(
                    event,
                    Event::Enter {
                        phase: "build SIFT features",
                        ..
                    }
                );
                if builds {
                    building.send(()).unwrap();
                    // Until the other run has ended, which is cancelled.
                    let other = ended.lock().unwrap().recv_timeout(hang);
                    assert_eq!(other, Ok(()), "the other run still waits");
                }
                builds
            })
        });
        builds.recv_timeout(hang).expect("the first run builds");
        let phases = workspace.cancelled_at(&cache, |event| {
            matches!(event, Event::Status { text } if text.starts_with("Waiting for another build"))
        });
        waited.send(()).unwrap();
        assert_eq!(phases, ["find the SIFT index"]);
        let phases = first.join().expect("the first run ends");
        assert_eq!(phases, ["find the SIFT index", "build SIFT features"]);
    });
}
