// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The limits of the normal ops' numeric settings, on every setting their
//! schemas list, nested ones included: a value past a limit is refused at the
//! setting's full key, and an op given one size at its limit, the others at
//! their defaults, reserves its buffers and starts on one track of three
//! observations without a panic.
//!
//! The runs are cancelled soon after they start, and four go at once, so they
//! say nothing about a run over many points or about sizes given together.
//! `normal_working_memory.rs` tests what one point holds and how many points
//! a run works on at once.

use std::collections::{BTreeMap, BTreeSet};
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
use sfmtool_params::{Field, FieldType, Limit, Range, Schema};
use sfmtool_progress::Progress;

/// The integer settings that need no upper limit, by the last part of their
/// key: each selects among what a track has, is itself held to another
/// setting, or counts passes of a loop that ends by itself.
const WITHOUT_A_LIMIT: &[&str] = &[
    // How many of the track's views, pairs or cells to use, or to require.
    "max_pairs",
    "max_selected_views",
    "max_views",
    "max_capped_cells",
    "min_rays",
    "min_cells",
    // Held to `max_crop_samples` or `max_read_samples`.
    "min_samples_per_patch",
    "max_samples_per_patch",
    "min_read_samples",
    // A step of a grid whose size has a limit, and levels of its pyramid.
    "patch_stride",
    "finest_scale",
    "coarsest_scale",
    // When to use the GPU, and when a loop that no longer gains stops.
    "gpu_min_pixels",
    "stall_iters",
    // Passes of a loop that stops when a pass changes nothing.
    "max_iterations",
];

/// The settings a buffer's size follows, by the last part of their key. Each
/// is run at its largest value.
const SIZES: &[&str] = &[
    "resolution",
    "search",
    "max_offset_px",
    "max_seed_offset_px",
    "max_cache_bytes",
    "cell_shift_bound_px",
    "rotation_starts",
    "working_resolution",
    "spot_window",
    "max_crop_samples",
    "max_read_samples",
    "patch_size",
    "cell_side",
    "cell_reach",
];

/// How long a run at a setting's largest value goes on before it is cancelled.
const CANCEL_AFTER: Duration = Duration::from_millis(100);

/// A numeric setting of an op: its key's parts, and the variant each part's
/// tagged variant needs, where it has one.
struct Setting {
    keys: Vec<(String, Option<&'static str>)>,
    range: Option<Range>,
    integer: bool,
    list: bool,
}

impl Setting {
    fn key(&self) -> String {
        let keys: Vec<&str> = self.keys.iter().map(|(key, _)| key.as_str()).collect();
        keys.join(".")
    }

    fn leaf(&self) -> &str {
        &self.keys.last().expect("a setting has a key").0
    }

    /// Its largest value, or the type's where it has no limit.
    fn largest(&self) -> Value {
        match (self.range.and_then(|range| range.end), self.integer) {
            (Some(Limit::Integer(end)), _) => json!(end as i64),
            (Some(Limit::Float(end)), _) => json!(end),
            (None, true) => json!(u32::MAX),
            (None, false) => json!(f64::MAX),
        }
    }

    /// The params that give it `value`.
    fn params(&self, value: Value) -> Value {
        let value = if self.list { json!([value]) } else { value };
        self.keys.iter().rev().fold(value, |inner, (key, kind)| {
            let mut object = json!({});
            object[key.as_str()] = inner;
            if let Some(kind) = kind {
                object["kind"] = json!(kind);
            }
            object
        })
    }
}

fn numbers(schema: &Schema, prefix: &[(String, Option<&'static str>)], out: &mut Vec<Setting>) {
    numbers_of(schema, None, prefix, out);
}

fn numbers_of(
    schema: &Schema,
    kind: Option<&'static str>,
    prefix: &[(String, Option<&'static str>)],
    out: &mut Vec<Setting>,
) {
    for field in &schema.fields {
        let mut keys = prefix.to_vec();
        keys.push((field.name.to_owned(), kind));
        number(field, &field.field_type, keys, false, out);
    }
}

fn number(
    field: &Field,
    field_type: &FieldType,
    keys: Vec<(String, Option<&'static str>)>,
    list: bool,
    out: &mut Vec<Setting>,
) {
    match field_type {
        FieldType::Optional(item) => number(field, item, keys, list, out),
        FieldType::List(item) => number(field, item, keys, true, out),
        FieldType::Struct(inner) => numbers(inner, &keys, out),
        FieldType::TaggedVariant { variants } => {
            for variant in variants {
                numbers_of(&variant.fields, Some(variant.name), &keys, out);
            }
        }
        FieldType::Integer { .. } | FieldType::Float { .. } => out.push(Setting {
            keys,
            range: field.range,
            integer: matches!(field_type, FieldType::Integer { .. }),
            list,
        }),
        _ => {}
    }
}

fn settings_of(id: &str) -> Vec<Setting> {
    let member = sfmtool_ops::registry::track_normal_member(id).expect("a member");
    let mut out = Vec::new();
    numbers(&member.op.params_schema(), &[], &mut out);
    out
}

/// The step of `id` at `params`, or what its schema or its check refuses.
fn configured(id: &str, params: &Value) -> Result<Box<dyn TrackNormal>, String> {
    let member = sfmtool_ops::registry::track_normal_member(id).expect("a member");
    let step = member.build(params).map_err(|e| e.to_string())?;
    step.check().map_err(|e| e.to_string())?;
    Ok(step)
}

/// Every integer setting states an upper limit or is one of the named ones
/// that need none, and a number past any setting's limit is refused at its
/// full key.
#[test]
fn every_integer_setting_has_a_limit_or_needs_none() {
    let mut unlimited = BTreeSet::new();
    let mut sizes = BTreeSet::new();
    for member in TRACK_NORMAL {
        let id = member.op.id();
        for setting in settings_of(id) {
            let key = setting.key();
            if SIZES.contains(&setting.leaf()) {
                sizes.insert(setting.leaf().to_owned());
            }
            let Some(end) = setting.range.and_then(|range| range.end) else {
                assert!(!SIZES.contains(&setting.leaf()), "{id}: {key} has no limit");
                if setting.integer {
                    unlimited.insert(setting.leaf().to_owned());
                }
                continue;
            };
            let past = match end {
                Limit::Integer(end) => json!(end as i64 + 1),
                Limit::Float(end) => json!(end * 1.01 + 0.01),
            };
            let refused = configured(id, &setting.params(past))
                .err()
                .unwrap_or_else(|| panic!("{id}: {key} past its limit was accepted"));
            assert!(refused.contains(&format!("`{key}")), "{id}: {refused}");
        }
    }
    // A name that no setting has any more is taken off the lists above.
    assert_eq!(
        unlimited,
        WITHOUT_A_LIMIT.iter().map(|s| s.to_string()).collect()
    );
    assert_eq!(sizes, SIZES.iter().map(|s| s.to_string()).collect());
}

/// A read square of more cells than the masked plane lays is refused at the
/// cell's side, and the largest square is taken at the default cell and at the
/// smallest cell it allows.
#[test]
fn a_read_square_of_too_many_cells_is_refused() {
    let given = |read: u32, cell: u32| {
        configured(
            "masked_plane_normal",
            &json!({ "max_read_samples": read, "cell_side": cell }),
        )
    };
    for (read, cell) in [(256, 2), (512, 4), (1024, 8)] {
        assert!(given(read, cell).is_ok(), "{read} by {cell}");
    }
    for (read, cell) in [(257, 2), (1024, 6)] {
        let refused = given(read, cell).expect_err("too many cells");
        assert!(refused.contains("cell_side"), "{refused}");
    }
}

/// Each setting a buffer's size follows runs at its largest value, on a short
/// track of a reconstruction that stores no patch bitmap, whose own
/// resolution would take the place of the settings'. A buffer past the
/// machine's memory ends the test process. Each key runs once, by the last
/// op that has it, and a run is cancelled after [`CANCEL_AFTER`], by when the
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
    let mut runs: BTreeMap<String, (&str, Setting)> = BTreeMap::new();
    for member in TRACK_NORMAL.iter().rev() {
        for setting in settings_of(member.op.id()) {
            if SIZES.contains(&setting.leaf()) && !setting.key().starts_with("grown_plane.") {
                runs.entry(setting.key())
                    .or_insert((member.op.id(), setting));
            }
        }
    }
    // A few at a time, since what a run does after its cancel is mostly one
    // render on one thread.
    let (runs, ran) = (Mutex::new(runs.into_iter()), AtomicUsize::new(0));
    let run_each = || loop {
        let Some((key, (id, setting))) = runs.lock().unwrap().next() else {
            return;
        };
        let step = match configured(id, &setting.params(setting.largest())) {
            Ok(step) => step,
            // Too large beside the other settings' defaults.
            Err(refused) => {
                assert!(
                    refused.contains("min_read_samples"),
                    "{id}: {key}: {refused}"
                );
                continue;
            }
        };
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
    assert!(ran >= 15, "{ran} settings ran");
}
