// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The memory each normal step says a point holds
//! ([`TrackNormal::working_memory`]) against what its run allocates, counted
//! by this test program's allocator, and the bound a run over many points
//! keeps from it at every setting that sizes a buffer. One test, so that
//! nothing else allocates while a run is measured.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;

use sfmtool_core::bench::{
    create_track, Bench, CreateTrackOptions, TrackNormal, WorkingMemory, WorkingSizes,
};
use sfmtool_core::camera::sampler::{RegionPool, REGION_POOL_BYTES_PER_THREAD};
use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::{EditedReconstruction, RigidTransform, SfmrReconstruction};
use sfmtool_ops::registry::track_normal_member;
use sfmtool_params::serde_json::{json, Value};
use sfmtool_progress::Progress;

/// The system allocator, counting the bytes held and the most ever held.
struct Counting;

static HELD: AtomicI64 = AtomicI64::new(0);
static MOST: AtomicI64 = AtomicI64::new(0);

fn count(bytes: i64) {
    let held = HELD.fetch_add(bytes, Ordering::Relaxed) + bytes;
    MOST.fetch_max(held, Ordering::Relaxed);
}

// SAFETY: every call is passed to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as i64);
        System.alloc(layout)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as i64);
        System.alloc_zeroed(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(-(layout.size() as i64));
        System.dealloc(ptr, layout)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The sizes of the reconstruction the runs read, once its bitmaps are taken
/// away.
const SIZES: WorkingSizes = WorkingSizes {
    stored_resolution: None,
    channels: 3,
    views: 11,
};

fn configured(id: &str, params: &Value) -> Box<dyn TrackNormal> {
    let step = track_normal_member(id)
        .expect("a member")
        .build(params)
        .unwrap_or_else(|e| panic!("{id} {params}: {e}"));
    step.check()
        .unwrap_or_else(|e| panic!("{id} {params}: {e}"));
    step
}

/// What a run on `threads` threads holds at most for its points together.
fn held_by_a_run(memory: &WorkingMemory, threads: usize) -> u64 {
    memory.points_at_once(threads) as u64 * memory.per_point + threads as u64 * memory.per_thread
}

#[test]
fn a_point_holds_no_more_than_its_step_says() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../test-data/images/seoul_bull_sculpture");
    let recon = SfmrReconstruction::load(
        &dir.join("seoul_bull_sculpture_ground_truth_v01.sfmr"),
        &Progress::none(),
    )
    .expect("the ground truth loads");
    // The point most images see: 11 of them.
    let offsets = &recon.point_set.observation_offsets;
    let point = (0..recon.point_count())
        .max_by_key(|&p| offsets[p + 1] - offsets[p])
        .expect("the ground truth has points") as u32;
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
    // The copy that stores no patch bitmap runs at the settings' resolutions.
    let mut bare = recon.clone();
    bare.point_set.patch_bitmaps_y_x_rgba = None;
    bare.point_set.reference_observations = None;
    let edited = EditedReconstruction::new(Arc::new(bare));
    let (bench, report) = create_track(
        &Bench::new(),
        &edited,
        point,
        &CreateTrackOptions::default(),
    )
    .expect("the point is live");
    let track = bench.track(&report.label).expect("just put on");
    let pool = RegionPool::for_kernel_call();

    let evaluate = json!({ "localize": { "resolution": 128 } });
    let runs: [(&str, Value); 13] = [
        ("grown_plane_normal", json!({})),
        ("pairwise_flow_normal", json!({ "rounds": 1 })),
        ("masked_plane_normal", json!({})),
        ("grid_plane_normal", json!({})),
        ("finite_difference_normal", json!({})),
        ("grown_plane_normal", json!({ "working_resolution": 128 })),
        ("grown_plane_normal", json!({ "spot_window": 128 })),
        (
            "grown_plane_normal",
            json!({ "fit": { "refine": { "resolution": 64 } } }),
        ),
        ("grid_plane_normal", json!({ "working_resolution": 256 })),
        (
            "grid_plane_normal",
            json!({ "fit": { "evaluate": evaluate } }),
        ),
        (
            "grid_plane_normal",
            json!({ "fit": { "refine": { "resolution": 128 } } }),
        ),
        (
            "finite_difference_normal",
            json!({ "fit": { "localize": { "resolution": 128 } } }),
        ),
        (
            "masked_plane_normal",
            json!({ "start": "given", "min_read_samples": 256, "max_read_samples": 256 }),
        ),
    ];
    // Once each before measuring, so that what a first run leaves behind, such
    // as the reconstruction's own cached readings, is not counted.
    for (id, params) in &runs[..5] {
        let _ = configured(id, params).run(track, &edited, &views, &pool, &Progress::none());
    }
    for (id, params) in &runs {
        let step = configured(id, params);
        let pool = RegionPool::for_kernel_call();
        let start = std::time::Instant::now();
        let before = HELD.load(Ordering::Relaxed);
        MOST.store(before, Ordering::Relaxed);
        let answer = step.run(track, &edited, &views, &pool, &Progress::none());
        let held = (MOST.load(Ordering::Relaxed) - before) as u64;
        answer.unwrap_or_else(|e| panic!("{id} {params}: {e}"));
        let memory = step.working_memory(SIZES);
        // The pool bounds the regions itself, and this run's threads hold the
        // parts of the one point.
        let threads = pool.capacity() / REGION_POOL_BYTES_PER_THREAD;
        let said = memory.per_point + threads * memory.per_thread;
        let regions = pool.stats().peak_bytes;
        println!(
            "{id} {params}: held {held} less {regions}, said {} + {}, {:?}",
            memory.per_point,
            memory.per_thread,
            start.elapsed()
        );
        assert!(
            held.saturating_sub(regions) <= said,
            "{id} {params}: held {held}, said {said}"
        );
    }

    // At the default settings a run works on a point per thread, whatever the
    // machine; a run at a limit holds no more than its budget, or is refused
    // naming the setting.
    let gib = 1u64 << 30;
    for (id, _) in &runs[..5] {
        let memory = configured(id, &json!({})).working_memory(SIZES);
        for threads in [1, 16, 64, 512] {
            assert_eq!(memory.points_at_once(threads), threads, "{id} on {threads}");
        }
    }
    let r = |stage: &str| json!({ "fit": { stage: { "resolution": 1024 } } });
    for (id, params, refused) in [
        (
            "grown_plane_normal",
            json!({ "working_resolution": 512 }),
            None,
        ),
        ("grown_plane_normal", json!({ "spot_window": 512 }), None),
        (
            "grown_plane_normal",
            r("refine"),
            Some("fit.refine.resolution"),
        ),
        (
            "grid_plane_normal",
            json!({ "working_resolution": 512 }),
            None,
        ),
        ("grid_plane_normal", r("refine"), None),
        ("grid_plane_normal", r("localize"), None),
        (
            "pairwise_flow_normal",
            json!({ "max_crop_samples": 1024 }),
            None,
        ),
        (
            "masked_plane_normal",
            json!({ "max_read_samples": 1024 }),
            None,
        ),
        (
            "masked_plane_normal",
            json!({ "grown_plane": { "spot_window": 512 } }),
            None,
        ),
        (
            "masked_plane_normal",
            json!({ "grown_plane": r("refine") }),
            Some("grown_plane.fit.refine.resolution"),
        ),
        ("finite_difference_normal", r("localize"), None),
    ] {
        let memory = configured(id, &params).working_memory(SIZES);
        let refusal = (!memory.fits()).then_some(memory.setting.as_str());
        assert_eq!(refusal, refused, "{id} {params}: {memory:?}");
        for threads in [1, 8, 32].into_iter().filter(|_| refused.is_none()) {
            let held = held_by_a_run(&memory, threads);
            assert!(held <= 4 * gib, "{id} {params} on {threads}: {held}");
        }
    }
    // Stored patch bitmaps set the resolution in place of the settings, and
    // `working_resolution` is then what makes the grid smaller.
    let memory = configured("grown_plane_normal", &json!({})).working_memory(WorkingSizes {
        stored_resolution: Some(2048),
        ..SIZES
    });
    assert_eq!(
        (memory.fits(), memory.setting.as_str()),
        (false, "working_resolution")
    );
}
