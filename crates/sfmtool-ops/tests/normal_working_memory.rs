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
    create_track, Bench, CreateTrackOptions, MaskedPlaneColourTest, NormalEstimate, TrackNormal,
    WorkingCause, WorkingMemory, WorkingSizes,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{PhotographCache, PhotographCacheOptions};
use sfmtool_core::patch::normal_refine::ProjectedImage;
use sfmtool_core::reconstruction::colour_model::ColourCalibrationOptions;
use sfmtool_core::{EditedReconstruction, PatchSurfaceColumns, RigidTransform, SfmrReconstruction};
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
    surface_resolution: None,
    channels: 3,
    views: 11,
};

/// The threads a measured run works on.
const THREADS: usize = 4;

/// Texels a side of the surfaces a run is measured with: enough that what they
/// hold is a large part of a point's.
const SURFACE_RESOLUTION: u32 = 64;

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
    memory.held(memory.points_at_once(threads), threads)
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
    // With a colour model, so that the masked plane can read by colour.
    let seen: Vec<Option<ProjectedImage<'_>>> = views.iter().copied().map(Some).collect();
    let (recon, _) = recon
        .calibrate_colour_model(
            &seen,
            &RegionPool::for_kernel_call(),
            &ColourCalibrationOptions::default(),
            &Progress::none(),
        )
        .expect("the ground truth's points calibrate its images");
    // The copy that stores no patch bitmap runs at the settings' resolutions.
    let mut bare = recon.clone();
    bare.point_set.patch_bitmaps_y_x_rgba = None;
    bare.point_set.reference_observations = None;
    // And one that holds a surface for each point, every one unmeasured, which
    // makes the masked plane read every view of the point once more.
    let mut surfaced = bare.clone();
    let set = &mut surfaced.point_set;
    let has_patch: Vec<bool> = (0..recon.point_count())
        .map(|p| {
            set.stored_patch_frame(p)
                .is_some_and(|f| f.has_patch_surface())
        })
        .collect();
    let point_indexes: Vec<u32> = set.tracks.iter().map(|t| t.point_index).collect();
    set.patch_surface = Some(Arc::new(
        PatchSurfaceColumns::default_rows(SURFACE_RESOLUTION as usize, &has_patch, &point_indexes)
            .expect("a small resolution"),
    ));
    let on_bench = |recon: SfmrReconstruction| {
        let edited = EditedReconstruction::new(Arc::new(recon));
        let (bench, report) = create_track(
            &Bench::new(),
            &edited,
            point,
            &CreateTrackOptions::default(),
        )
        .expect("the point is live");
        let track = bench.track(&report.label).expect("just put on").clone();
        (edited, track)
    };
    let (edited, track) = on_bench(bare);
    let (edited_surfaced, track_surfaced) = on_bench(surfaced);
    let pool = RegionPool::for_kernel_call();
    // A few threads, so that what each thread holds is a small part of what a run
    // is allowed and hides none of the rest.
    let threads = rayon::ThreadPoolBuilder::new()
        .num_threads(THREADS)
        .build()
        .expect("a small pool");

    let evaluate = json!({ "localize": { "resolution": 128 } });
    // Cells of 4 samples and the least number of views: what a cell holds and
    // what a second reading of every view holds are then most of a point's.
    let small_cells = |more: Value| {
        let mut params = json!({
            "start": "given", "cell_side": 4, "min_read_samples": 128, "max_read_samples": 128
        });
        let given = params.as_object_mut().expect("an object");
        given.extend(more.as_object().expect("an object").clone());
        params
    };
    let runs: Vec<(&str, Value)> = vec![
        ("grown_plane_normal", json!({})),
        ("pairwise_flow_normal", json!({ "rounds": 1 })),
        ("masked_plane_normal", json!({})),
        ("grid_plane_normal", json!({})),
        ("finite_difference_normal", json!({})),
        // Crops as large as the setting lets them be, and a pair for each thread.
        (
            "pairwise_flow_normal",
            json!({ "rounds": 1, "max_crop_samples": 128, "max_pairs": THREADS, "radii": [1.0] }),
        ),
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
        (
            "masked_plane_normal",
            small_cells(json!({ "cell_side": 2, "min_read_samples": 96, "max_read_samples": 96 })),
        ),
        (
            "masked_plane_normal",
            small_cells(
                json!({ "cell_reach": 32, "min_read_samples": 64, "max_read_samples": 64 }),
            ),
        ),
        (
            "masked_plane_normal",
            small_cells(json!({ "colour_reading": true })),
        ),
        (
            "masked_plane_normal",
            small_cells(json!({ "max_views": 2 })),
        ),
        (
            "grid_plane_normal",
            json!({ "record_detail": true, "working_resolution": 256, "acceptance": "none",
                "update_tolerance_px": 0.0 }),
        ),
        (
            "grid_plane_normal",
            json!({ "working_resolution": 32, "cell_shift_bound_px": 32.0 }),
        ),
        (
            "grown_plane_normal",
            json!({ "max_grid_rounds": 255, "max_selected_views": 64 }),
        ),
    ];
    // Once each before measuring, so that what a first run leaves behind, such
    // as the reconstruction's own cached readings, is not counted.
    let by_colour = ("masked_plane_normal", json!({ "colour_reading": true }));
    // The pairwise flow's first run leaves the same with less to read.
    let first = [0, 2, 3, 4, 5].map(|k| &runs[k]);
    for ((id, params), (track, edited)) in (first.into_iter())
        .map(|run| (run, (&track, &edited)))
        .chain([
            (&by_colour, (&track, &edited)),
            (&by_colour, (&track_surfaced, &edited_surfaced)),
        ])
    {
        let step = configured(id, params);
        let _ = threads.install(|| step.run(track, edited, &views, &pool, &Progress::none()));
    }
    let bare = (&track, &edited, SIZES);
    let surfaced = (
        &track_surfaced,
        &edited_surfaced,
        WorkingSizes {
            surface_resolution: Some(SURFACE_RESOLUTION),
            ..SIZES
        },
    );
    // The runs whose memory follows the number of cells or of views, which are
    // what the second reading adds to.
    let read_twice = |params: &Value| {
        *params == json!({})
            || ["colour_reading", "max_views"]
                .iter()
                .any(|key| params.get(key).is_some())
            || params.get("cell_side") == Some(&json!(2))
    };
    let measured = (runs.iter().map(|run| (run, bare))).chain(
        runs.iter()
            .filter(|(id, params)| *id == "masked_plane_normal" && read_twice(params))
            .map(|run| (run, surfaced)),
    );
    for ((id, params), (track, edited, sizes)) in measured {
        let step = configured(id, params);
        let pool = RegionPool::for_kernel_call();
        let before = HELD.load(Ordering::Relaxed);
        MOST.store(before, Ordering::Relaxed);
        // A detailed run keeps every view's offset search until the last is done.
        let progress = Progress::none().detailed(true);
        let answer = threads.install(|| step.run(track, edited, &views, &pool, &progress));
        let held = (MOST.load(Ordering::Relaxed) - before) as u64;
        let (_, report) = answer.unwrap_or_else(|e| panic!("{id} {params}: {e}"));
        // By colour, and not by the reading that stands in for it.
        if let NormalEstimate::MaskedPlane(fit) = report.estimate {
            let applied = sizes
                .surface_resolution
                .map(|_| MaskedPlaneColourTest::Applied);
            assert_eq!(fit.colour_test, applied, "{id} {params}");
        }
        let memory = step.working_memory(sizes);
        // The pool bounds the regions itself.
        let said = memory.held(1, THREADS);
        let regions = pool.stats().peak_bytes;
        let held = held.saturating_sub(regions);
        assert!(
            held <= said,
            "{id} {params}, {sizes:?}: held {held}, said {said}"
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
        let refusal = (!memory.fits()).then_some(&memory.cause);
        let refused = refused.map(|key: &str| WorkingCause::Setting(key.to_owned()));
        assert_eq!(refusal, refused.as_ref(), "{id} {params}: {memory:?}");
        for threads in [1, 8, 32].into_iter().filter(|_| refused.is_none()) {
            let held = held_by_a_run(&memory, threads);
            assert!(held <= 4 * gib, "{id} {params} on {threads}: {held}");
        }
    }
    // Stored patch bitmaps set the resolution in place of the settings, and
    // a `working_resolution` sets a grid of its own. The bitmaps are the cause,
    // named as no setting, and the setting that helps goes by its own key.
    for (id, instead) in [
        ("grown_plane_normal", Some("working_resolution")),
        (
            "masked_plane_normal",
            Some("grown_plane.working_resolution"),
        ),
        ("finite_difference_normal", None),
    ] {
        let resolution = if instead.is_some() { 2048 } else { 8192 };
        let memory = configured(id, &json!({})).working_memory(WorkingSizes {
            stored_resolution: Some(resolution),
            ..SIZES
        });
        assert!(!memory.fits(), "{id}: {memory:?}");
        assert_eq!(
            memory.cause,
            WorkingCause::StoredBitmaps {
                resolution,
                instead: instead.map(str::to_owned),
            },
            "{id}"
        );
    }
}
