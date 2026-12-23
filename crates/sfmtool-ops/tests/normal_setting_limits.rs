// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The limits of the normal ops' numeric settings, on every setting their
//! schemas list: a value past a limit is refused at the setting's key, and an
//! op given one setting at its largest, the others at their defaults, reserves
//! its buffers and starts on one track of three observations without a panic.
//!
//! The runs are cancelled soon after they start, and four go at once, so they
//! say nothing about a run over many points. `normal_working_memory.rs` tests
//! what one point holds and how many points a run works on at once.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::Duration;

use sfmtool_core::bench::{create_track, Bench, CreateTrackOptions, NormalError, TrackNormal};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::{EditedReconstruction, RigidTransform, SfmrReconstruction};
use sfmtool_ops::registry::TRACK_NORMAL;
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{FieldType, Limit, Range};
use sfmtool_progress::Progress;

/// How long a run at a setting's largest value goes on before it is cancelled.
const CANCEL_AFTER: Duration = Duration::from_millis(100);

/// A numeric setting of an op.
struct Setting {
    key: &'static str,
    range: Range,
}

impl Setting {
    /// Its largest value: the end of its range, or the type's where it has
    /// none.
    fn largest(&self) -> Value {
        match self.range.end {
            Some(Limit::Integer(end)) => json!(end as i64),
            Some(Limit::Float(end)) => json!(end),
            None => json!(f64::MAX),
        }
    }

    /// The params that give it `value`.
    fn params(&self, value: Value) -> Value {
        json!({ self.key: value })
    }
}

/// The numeric settings of the member `id`, each of which states a range,
/// and an integer one an upper limit.
fn settings_of(id: &str) -> Vec<Setting> {
    let member = sfmtool_ops::registry::track_normal_member(id).expect("a member");
    let mut out = Vec::new();
    for field in member.op.params_schema().fields {
        let integer = match field.field_type {
            FieldType::Integer { .. } => true,
            FieldType::Float { .. } => false,
            FieldType::Bool | FieldType::Enum { .. } => continue,
            other => panic!("no case here for a {other:?}; add one"),
        };
        let key = field.name;
        let range = (field.range).unwrap_or_else(|| panic!("{id}: {key} has no range"));
        assert!(
            !integer || range.end.is_some(),
            "{id}: {key} has no upper limit"
        );
        out.push(Setting { key, range });
    }
    out
}

/// The step of `id` at `params`, or what its schema or its check refuses.
fn configured(id: &str, params: &Value) -> Result<Box<dyn TrackNormal>, String> {
    let member = sfmtool_ops::registry::track_normal_member(id).expect("a member");
    let step = member.build(params).map_err(|e| e.to_string())?;
    step.check().map_err(|e| e.to_string())?;
    Ok(step)
}

/// Every integer setting has an upper limit, and a number past a setting's
/// limit is refused at its key.
#[test]
fn a_number_past_a_limit_is_refused_at_its_key() {
    let mut keys = Vec::new();
    for member in TRACK_NORMAL {
        let id = member.op.id();
        for setting in settings_of(id) {
            let key = setting.key;
            keys.push(format!("{id}.{key}"));
            let past = match setting.range.end {
                Some(Limit::Integer(end)) => json!(end as i64 + 1),
                Some(Limit::Float(end)) => json!(end * 1.01 + 0.01),
                None => continue,
            };
            let refused = configured(id, &setting.params(past))
                .err()
                .unwrap_or_else(|| panic!("{id}: {key} past its limit was accepted"));
            assert!(refused.contains(&format!("`{key}`")), "{id}: {refused}");
        }
    }
    assert_eq!(
        keys,
        [
            "grown_plane_normal.resolution",
            "pairwise_flow_normal.resolution",
            "masked_plane_normal.read_half_extents",
            "masked_plane_normal.cell_side",
            "masked_plane_normal.resolution",
        ]
    );
}

/// Each numeric setting runs at its largest value, on a short track of a
/// reconstruction that stores no patch bitmap, whose own resolution would
/// take the place of the setting's. A buffer past the machine's memory ends
/// the test process. A run is cancelled after [`CANCEL_AFTER`], by when the
/// step has reserved its buffers.
#[test]
fn a_size_at_its_largest_value_runs() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../test-data/images/seoul_bull_sculpture");
    let mut recon = SfmrReconstruction::load(
        &dir.join("seoul_bull_sculpture_ground_truth_v01.sfmr"),
        &Progress::none(),
    )
    .expect("the ground truth loads");
    recon.point_set.patch_bitmaps_y_x_rgba = None;
    recon.point_set.reference_observations = None;
    let offsets = &recon.point_set.observation_offsets;
    let point = (0..recon.point_count())
        .find(|&p| offsets[p + 1] - offsets[p] == 3)
        .expect("a track of three observations") as u32;
    let images = &recon.image_set.images;
    let paths: Vec<PathBuf> = images.iter().map(|i| dir.join(&i.name)).collect();
    let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
    let (sources, _) = PhotographCache::new(PhotographCacheOptions::default())
        .get_many(&refs, &Progress::none())
        .expect("nothing cancels the decode");
    let poses: Vec<RigidTransform> = images
        .iter()
        .map(|image| {
            let (q, t) = (image.quaternion_wxyz, image.translation_xyz);
            RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
        })
        .collect();
    let views: Vec<ProjectedImage<'_>> = images
        .iter()
        .zip(&poses)
        .zip(&sources)
        .map(|((image, cam_from_world), source)| ProjectedImage {
            camera: &recon.image_set.cameras[image.camera_index as usize],
            cam_from_world,
            source: source.as_ref().expect("every photograph is checked in"),
        })
        .collect();
    let edited = EditedReconstruction::new(Arc::new(recon.clone()));
    let (bench, report) = create_track(
        &Bench::new(),
        &edited,
        point,
        &CreateTrackOptions::default(),
    )
    .expect("the point is live");
    let track = bench.track(&report.label).expect("just put on");
    let pool = RegionPool::for_kernel_call();
    let runs: Vec<(&str, Setting)> = (TRACK_NORMAL.iter())
        .flat_map(|member| {
            let id = member.op.id();
            settings_of(id)
                .into_iter()
                .map(move |setting| (id, setting))
        })
        .collect();
    // A few at a time, since what a run does after its cancel is mostly one
    // render on one thread.
    let (runs, ran) = (Mutex::new(runs.into_iter()), AtomicUsize::new(0));
    let run_each = || loop {
        let Some((id, setting)) = runs.lock().unwrap().next() else {
            return;
        };
        let key = setting.key;
        let step = configured(id, &setting.params(setting.largest()))
            .unwrap_or_else(|refused| panic!("{id}: {key} at its largest: {refused}"));
        let cancel = AtomicBool::new(false);
        let (finished, wait) = mpsc::channel::<()>();
        let result = std::thread::scope(|scope| {
            let cancel = &cancel;
            scope.spawn(move || {
                let _ = wait.recv_timeout(CANCEL_AFTER);
                cancel.store(true, Ordering::Relaxed);
            });
            let progress = Progress::none().cancelled_by(cancel);
            let result = step.run(track, &edited, &views, &pool, &progress);
            drop(finished);
            result
        });
        match result {
            Ok(_) | Err(NormalError::Cancelled) => ran.fetch_add(1, Ordering::Relaxed),
            Err(e) => panic!("{id}: {key} at its largest: {e}"),
        };
    };
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(run_each);
        }
    });
    let ran = ran.into_inner();
    assert_eq!(ran, 5);
}
