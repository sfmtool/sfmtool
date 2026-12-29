// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Resect Image as an op: what it refuses, what a run builds in the workspace and
//! reports, that its answer is the core resection's, and what it says of a run.
//!
//! The reconstruction is seoul_bull's checked-in solve file in a workspace of its
//! own, a temporary directory that holds the photographs. Only one test
//! builds the files a run reads, which takes most of this module's time.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
use sfmtool_core::geometry::{
    resect_image_in_place, ResectImageOptions, ResectImageReport, ResectSource,
};
use sfmtool_core::workspace::cache::{WorkspaceCache, WorkspaceCacheError, WorkspaceCacheOptions};
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};
use sfmtool_ops::{
    registry, replaced_reconstruction, DynRun, ObjectValue, Op, OpContext, OpError, Replaced,
    ResectImage, ResectOneImageOptions, SiftIndexAbsent,
};
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{Params, ParamsErrorKind, Values};
use sfmtool_progress::{Event, Progress};

#[path = "support/pending_edits.rs"]
mod pending_edits;

static SOLVE: LazyLock<SfmrReconstruction> = LazyLock::new(|| {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
        "../../test-data/images/seoul_bull_sculpture/\
         seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr",
    );
    let solve = SfmrReconstruction::load(&path, &Progress::none()).expect("the solve file loads");
    let kept: Vec<u32> = (0..IMAGES).collect();
    (solve.subset_by_image_indices(&kept, true)).expect("a subset")
});

/// How many images of the solve file the tests keep: enough for a resection, and few
/// to extract features from.
const IMAGES: u32 = 6;

/// The image the tests resect.
const IMAGE: u32 = 2;

/// The cut solve file as the reconstruction of a workspace of its own, which holds the
/// photographs and no other file.
fn workspace() -> (tempfile::TempDir, SfmrReconstruction) {
    let dir = tempfile::tempdir().unwrap();
    let mut recon = SOLVE.clone();
    for image in &recon.image_set.images {
        let to = dir.path().join(&image.name);
        std::fs::create_dir_all(to.parent().unwrap()).unwrap();
        std::fs::copy(recon.workspace_dir.join(&image.name), to).unwrap();
    }
    recon.workspace_dir = dir.path().to_path_buf();
    (dir, recon)
}

fn cache(dir: &Path, build_missing: bool) -> WorkspaceCache {
    let photographs = Arc::new(PhotographCache::new(PhotographCacheOptions::default()));
    let options = WorkspaceCacheOptions {
        build_missing,
        ..Default::default()
    };
    WorkspaceCache::new(dir, photographs, options)
}

/// Runs the op through `DynOp` on [`IMAGE`], cancelling as the phase `cancel_at`
/// opens, and returns the run and the phases at its top.
fn run(
    edited: &EditedReconstruction,
    cache: &WorkspaceCache,
    cancel_at: Option<&str>,
) -> (Result<DynRun, OpError>, Vec<String>) {
    let (phases, flag) = (Mutex::new(Vec::new()), AtomicBool::new(false));
    let sink = |event: Event<'_>| {
        if let Event::Enter { phase, depth } = event {
            if Some(phase) == cancel_at {
                flag.store(true, Ordering::Relaxed);
            }
            if depth == 0 {
                phases.lock().unwrap().push(phase.to_owned());
            }
        }
    };
    let answer = registry::op("resect_image").expect("registered").run(
        &[ObjectValue::new(edited.clone())],
        &json!({ "image_index": IMAGE }),
        &OpContext::new(cache),
        &Progress::to(&sink).cancelled_by(&flag),
    );
    (answer, phases.into_inner().unwrap())
}

/// The files of the workspace that are no photograph.
fn built(dir: &Path) -> Vec<PathBuf> {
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

/// A run in a workspace that holds the photographs alone builds the three kinds of
/// file, each in a phase of its own, then resects as core does from the same
/// clusters. The next run builds nothing and answers the same, and a run that is
/// cancelled once its build is done has no output and keeps the files.
#[test]
fn a_run_builds_what_the_workspace_is_missing_and_resects_from_it() {
    let (dir, mut recon) = workspace();
    // A pose the structure contradicts.
    recon.image_set.images[IMAGE as usize].translation_xyz.x += 0.4;
    // A point at infinity that the image does not observe, so it is not
    // triangulated again.
    let far = (2..recon.point_count())
        .find(|&p| {
            let mut seen = recon.observations_for_point(p).unwrap().iter();
            seen.all(|o| o.image_index != IMAGE)
        })
        .expect("a point the image does not observe");
    let point = &mut recon.point_set.points[far];
    (point.position, point.w) = (point.position.coords.normalize().into(), 0.0);
    let edited = pending_edits::with_pending_edits(&Arc::new(recon), far as u32);
    let cache = cache(dir.path(), true);

    let (first, phases) = run(&edited, &cache, None);
    let first = first.expect("the image is resected");
    let resection = ["materialise", "resect", "row map"];
    let find = "find the cluster patches";
    let builds = [
        "build SIFT features",
        "build SIFT index",
        "build cluster patches",
    ];
    assert_eq!(phases, [&[find][..], &builds, &resection].concat());
    let files = built(dir.path());

    let clusters = cache
        .read_cluster_patches(&edited.base, &Progress::none())
        .unwrap()
        .expect("the run built them");
    let (merged, _) = edited.materialize();
    let (expected, report) = resect_image_in_place(
        &merged,
        IMAGE as usize,
        ResectSource::TracksAndClusters(&clusters),
        &ResectImageOptions::default(),
    )
    .expect("resects");
    assert!(report.cluster_correspondences > 0 && report.translation.unwrap() > 0.1);
    assert_eq!(first.values, report.to_value());
    let next = |run: &DynRun| {
        let output =
            replaced_reconstruction(registry::op("resect_image").unwrap(), run.outputs.clone())
                .unwrap();
        let Replaced::Next { object, maps, .. } = output else {
            panic!("a next version, not {output:?}");
        };
        (object, maps.points)
    };
    let (resected, map) = next(&first);
    let pose = |recon: &SfmrReconstruction| {
        let image = &recon.image_set.images[IMAGE as usize];
        (image.quaternion_wxyz, image.translation_xyz)
    };
    assert_eq!(pose(&resected.base), pose(&expected));
    assert_eq!(resected.base.point_count(), expected.point_count());

    // The map takes each point that is left to the point its track became, and the
    // deleted one to none.
    let op = registry::op("resect_image").unwrap();
    let merged = pending_edits::assert_merged(op, &edited, &first, false);
    let far = (edited.live_indexes())
        .find(|&i| edited.point(i).unwrap().point().is_at_infinity())
        .and_then(|i| map.forward(i))
        .expect("the point at infinity is kept");
    assert!(merged.point(far).unwrap().point().is_at_infinity());
    let images_of = |edited: &EditedReconstruction, point: u32| -> Vec<u32> {
        let point = edited.point(point).expect("live");
        point.observations().iter().map(|o| o.image_index).collect()
    };
    let mapped: Vec<(u32, u32)> = (edited.live_indexes())
        .filter_map(|point| Some((point, map.forward(point)?)))
        .collect();
    assert!(mapped.len() > 100, "{}", mapped.len());
    for (before, after) in mapped {
        assert_eq!(images_of(&edited, before), images_of(&resected, after));
    }

    let (second, phases) = run(&edited, &cache, None);
    let second = second.expect("the image is resected again");
    assert_eq!(phases, [&[find][..], &resection].concat());
    assert_eq!(second.values, first.values);
    assert_eq!(pose(&next(&second).0.base), pose(&expected));

    for cancel_at in [find, "materialise", "resect"] {
        let (cancelled, phases) = run(&edited, &cache, Some(cancel_at));
        assert_eq!(cancelled.err(), Some(OpError::Cancelled), "{cancel_at}");
        assert_eq!(phases.last().unwrap(), cancel_at);
    }
    assert_eq!(built(dir.path()), files);

    // No pose passes a gate of 1 where a correspondence is off, and the run then
    // has no output, only the reason.
    let refused = registry::op("resect_image").unwrap().run(
        &[ObjectValue::new(edited.clone())],
        &json!({ "image_index": IMAGE, "accept_gate": 1.0 }),
        &OpContext::new(&cache),
        &Progress::none(),
    );
    let error = refused.expect_err("under the gate");
    assert!(matches!(error, OpError::ResectionRefused { .. }));
    assert!(error.is_refusal());
    let name = &edited.base.image_set.images[IMAGE as usize].name;
    assert!(error.to_string().contains(name.as_str()), "{error}");
}

/// A run that gets no cluster patches fails with the reason and does not go on with
/// the tracks alone.
#[test]
fn a_run_without_cluster_patches_fails() {
    let (dir, recon) = workspace();
    let edited = EditedReconstruction::new(Arc::new(recon));
    let find = ["find the cluster patches"];
    let (answer, phases) = run(&edited, &cache(dir.path(), false), None);
    let error = answer.expect_err("none are built");
    assert_eq!(error, OpError::NoClusterPatches(SiftIndexAbsent::NotBuilt));
    assert!(!error.is_refusal());
    assert_eq!(phases, find);
    assert!(built(dir.path()).is_empty());

    // With no `.sift` file, and features of a tool the run does not extract, there is
    // nothing to make them from.
    let mut recon = (*edited.base).clone();
    recon.metadata.workspace.contents.feature_tool = "colmap".into();
    let edited = EditedReconstruction::new(Arc::new(recon));
    let (answer, phases) = run(&edited, &cache(dir.path(), true), None);
    let error = answer.expect_err("none can be built");
    assert_eq!(error, features_of_colmap());
    assert_eq!(phases, find);
    assert!(built(dir.path()).is_empty());
}

/// Why a run fails that needs the features of a reconstruction that records
/// `colmap` and has no `.sift` file.
fn features_of_colmap() -> OpError {
    OpError::WorkspaceCache(WorkspaceCacheError::FeaturesOfAnotherTool {
        tool: "colmap".into(),
        observations_index_them: false,
    })
}

/// What the run refuses by its params and its input, the check refuses, before
/// anything is read.
#[test]
fn the_image_is_checked() {
    let op = registry::op("resect_image").unwrap();
    let refusal = |edited: &EditedReconstruction, params: Value| {
        let refused = op.check(&[ObjectValue::new(edited.clone())], &params);
        let refused = refused.expect_err("refused");
        assert!(refused.is_refusal());
        let cache = cache(&edited.base.workspace_dir, false);
        let run = op.run(
            &[ObjectValue::new(edited.clone())],
            &params,
            &OpContext::new(&cache),
            &Progress::to(&|event| panic!("the run started: {event:?}")),
        );
        assert_eq!(run.err(), Some(refused.clone()));
        refused
    };
    let edited = EditedReconstruction::new(Arc::new(SOLVE.clone()));
    let none = refusal(&edited, json!({}));
    assert_eq!(none.setting().unwrap().0.to_string(), "image_index");
    let past = refusal(&edited, json!({ "image_index": IMAGES }));
    assert_eq!(past.setting().unwrap().0.to_string(), "image_index");
    assert!(
        matches!(
            past,
            OpError::NoSuchImage {
                image: 6,
                image_count: 6,
                ..
            }
        ),
        "{past:?}"
    );

    // Three other posed images are enough, whether or not the image is posed.
    let mut few = SOLVE.clone();
    for image in &mut few.image_set.images[3..] {
        image.translation_xyz.x = f64::NAN;
    }
    let few = EditedReconstruction::new(Arc::new(few));
    assert_eq!(
        refusal(&few, json!({ "image_index": 0 })),
        OpError::TooFewPosedImages { others: 2 }
    );
    let unposed = op.check(&[ObjectValue::new(few)], &json!({ "image_index": 3 }));
    assert_eq!(unposed, Ok(()));

    for (key, bad) in [
        ("min_obs", json!(0)),
        ("accept_gate", json!(1.1)),
        ("max_cluster_residual_px", json!(-1.0)),
    ] {
        let Err(OpError::Params(e)) = op.check_params(&json!({ key: bad })) else {
            panic!("{key} of {bad} is refused");
        };
        assert!(matches!(e.kind(), ParamsErrorKind::OutOfRange { .. }));
        assert_eq!(e.path().to_string(), key);
    }
}

/// The params are core's settings beside the image, at core's defaults.
#[test]
fn the_settings_default_to_core_s() {
    let core = ResectImageOptions::default();
    assert_eq!(
        ResectOneImageOptions::default().to_value(),
        json!({
            "image_index": null,
            "min_obs": core.resect.min_obs,
            "accept_gate": core.resect.accept_gate,
            "seed": core.resect.seed,
            "max_cluster_residual_px": core.max_cluster_residual_px,
        })
    );
}

/// A report of an accepted resection of a posed image that moved it by 0.25 in the
/// reconstruction's own units, with `translation_scene` as given.
fn moved_report(translation_scene: Option<f64>) -> ResectImageReport {
    ResectImageReport {
        image_index: 1,
        image_name: "images/image_001.jpg".into(),
        source: "test",
        rotation_only: translation_scene.is_none(),
        correspondences: 10,
        track_correspondences: 6,
        bearing_correspondences: 2,
        cluster_correspondences: 4,
        inliers: 9,
        track_inliers: 5,
        bearing_inliers: 2,
        cluster_inliers: 4,
        clusters_considered: 7,
        clusters_skipped: 1,
        clusters_untracked: 1,
        clusters_failed: 0,
        clusters_inconsistent: 1,
        inlier_fraction: 0.9,
        accepted: true,
        registered: false,
        refusal: None,
        rotation_deg: Some(1.5),
        translation: Some(0.25),
        translation_scene,
        scene_scale: translation_scene.map(|s| 0.25 / s),
        held_out_points: 6,
        retriangulated: 3,
        removed_points: 0,
    }
}

#[test]
fn the_text_gives_the_move_in_scene_scale_units_or_in_the_reconstruction_s_own() {
    let text = |report: &ResectImageReport| ResectImage::text(&Default::default(), report);
    let rest = "re-triangulated; clusters 7 considered, 1 skipped, 1 untracked, 0 failed to \
                triangulate, 1 inconsistent";
    let scaled = text(&moved_report(Some(0.125)));
    assert_eq!(
        scaled.label.with_name("run_a"),
        "Resected image_001.jpg (run_a)"
    );
    assert_eq!(
        scaled.outcome,
        format!(
            "10 pts (4 finite tracks, 2 tracks at infinity, 4 clusters), inliers 9/10 (0.90; 3 \
             finite tracks, 2 tracks at infinity, 4 clusters), rotation 1.50°, translation \
             0.125 (scene-scale), 3 {rest}"
        )
    );
    // With no camera-to-structure distance to divide by, the translation is in
    // the reconstruction's own units and says no scale.
    let own = text(&moved_report(None)).outcome;
    assert!(
        own.contains("), rotation 1.50°, translation 0.250, 3 re-triangulated;"),
        "{own}"
    );
    // An image that had no pose has no move.
    let mut registered = moved_report(None);
    registered.registered = true;
    (registered.rotation_deg, registered.translation) = (None, None);
    let registered = text(&registered).outcome;
    assert!(
        registered.contains("), registered, 3 re-triangulated;"),
        "{registered}"
    );
}
