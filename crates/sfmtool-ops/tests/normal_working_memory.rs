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
    create_track, resize_patch, Bench, CreateTrackOptions, EditableTrack, MaskedPlaneColourTest,
    MaskedPlaneSurface, NormalEstimate, TrackNormal, WorkingCause, WorkingMemory, WorkingSizes,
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

/// The sizes the runs read, of the reconstruction once its bitmaps are taken
/// away and of the point most images see.
const SIZES: WorkingSizes = WorkingSizes {
    stored_resolution: None,
    surface_resolution: None,
    channels: 3,
    views: 11,
};

/// The threads a measured run works on: a few, so that what each thread holds
/// is a small part of what a run is allowed and hides none of the rest.
const THREADS: usize = 4;

/// A point of the ground truth that three images see and whose patch, made
/// [`WIDE`] times its size, the pairwise flow reads on the largest crops in
/// each of its three rounds.
const FLOW_POINT: usize = 3;

/// A point of the ground truth that eight images see, on a surface with enough
/// texture that cells two samples wide find it tilted from its patch, and how
/// many times its size its patch is made to read them at the most samples.
const SMALL_CELL_POINT: usize = 4;
const SMALL_CELL_WIDE: f64 = 9.0;

/// The least first step of a masked fit, degrees: three times the 0.09° (0.6 of
/// a fitted tilt of 0.15°) under which the first round ends the fit. No masked
/// round comes before the first step, so what differs between platforms in it
/// is small, and a fit held to this one runs a second round on all.
const LEAST_FIRST_STEP_DEG: f64 = 0.27;

/// How many times its size a patch is made for the largest buffers: large
/// enough that every read square below is read at the most samples its
/// settings allow.
const WIDE: f64 = 6.0;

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

/// The most samples a side the masked plane reads its square at under
/// `params`: twice the patch resolution over the square.
fn read_samples(params: &Value) -> u32 {
    let number = |key: &str, default: f64| params.get(key).map_or(default, |v| v.as_f64().unwrap());
    (2.0 * number("resolution", 24.0) * number("read_half_extents", 3.0)) as u32
}

/// A track on the bench, the value it is of, and the sizes a bound for it is
/// asked at.
struct Input {
    track: EditableTrack,
    edited: EditedReconstruction,
    sizes: WorkingSizes,
}

impl Input {
    /// The point `point` of `edited`, its patch `scale` times its size. Inputs
    /// of one value share the readings it keeps, such as its colour test.
    fn new(edited: &EditedReconstruction, point: usize, scale: f64) -> Self {
        let edited = edited.clone();
        let (bench, report) = create_track(
            &Bench::new(),
            &edited,
            point as u32,
            &CreateTrackOptions::default(),
        )
        .expect("the point is live");
        let track = bench.track(&report.label).expect("just put on");
        let half = track.track().expect("a track").patch_frame.as_ref();
        let half = half.expect("a framed track").squared().half_extent[0];
        let (track, _) = resize_patch(track, &edited, scale * half, None).expect("a finite half");
        let set = &edited.base.point_set;
        let sizes = WorkingSizes {
            surface_resolution: set.patch_surface().map(|s| s.resolution as u32),
            views: track.observations.len(),
            ..SIZES
        };
        Self {
            track,
            edited,
            sizes,
        }
    }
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
    let offsets = &recon.point_set.observation_offsets;
    // The point most images see: 11 of them.
    let point = (0..recon.point_count())
        .max_by_key(|&p| offsets[p + 1] - offsets[p])
        .expect("the ground truth has points");
    let edited = |recon| EditedReconstruction::new(Arc::new(recon));
    // The copy that stores no patch bitmap runs at the settings' resolutions.
    let without_bitmaps = |recon: &SfmrReconstruction| {
        let mut bare = recon.clone();
        bare.point_set.patch_bitmaps_y_x_rgba = None;
        bare.point_set.reference_observations = None;
        bare
    };
    // Of the whole reconstruction, so that which point it is has no part in
    // the colours calibrated below.
    let flow_wide = Input::new(&edited(without_bitmaps(&recon)), FLOW_POINT, WIDE);
    // The point most images see and one point in four, `SMALL_CELL_POINT` among
    // them, which are enough to calibrate every image's colours and to read the
    // colour test from: both render every view of every point. One in twelve
    // leaves some images with too few views to calibrate.
    let kept: Vec<bool> = (0..recon.point_count())
        .map(|p| p % 4 == 0 || p == point)
        .collect();
    let point = kept[..point].iter().filter(|&&k| k).count();
    let small_cell_point = kept[..SMALL_CELL_POINT].iter().filter(|&&k| k).count();
    assert!(kept[SMALL_CELL_POINT]);
    let recon = recon.filter_points_by_mask(&kept);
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
    let (recon, calibration) = recon
        .calibrate_colour_model(
            &seen,
            None,
            &RegionPool::for_kernel_call(),
            &ColourCalibrationOptions::default(),
            &Progress::none(),
        )
        .expect("the ground truth's points calibrate its images");
    let calibrated = calibration.model.images().iter().map(|i| i.calibrated);
    assert_eq!(calibrated.filter(|&c| c).count(), images.len());
    let bare = without_bitmaps(&recon);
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
    let (bare, surfaced) = (edited(bare), edited(surfaced));
    let wide = Input::new(&bare, point, WIDE);
    let wide_surfaced = Input::new(&surfaced, point, WIDE);
    let [small_cells, small_cells_surfaced] =
        [&bare, &surfaced].map(|r| Input::new(r, small_cell_point, SMALL_CELL_WIDE));
    // Within the photographs, so that the grown plane's views join.
    let own_size = Input::new(&bare, point, 1.0);
    let flow_small = Input::new(&bare, point, 0.5);
    assert_eq!(wide.sizes, SIZES);
    let pool = RegionPool::for_kernel_call();
    let pool_of = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a small pool")
    };
    let (few, one) = (pool_of(THREADS), pool_of(1));

    let given = |mut params: Value| {
        params["start"] = json!("given");
        params["read_half_extents"] = json!(1.0);
        params
    };
    // Once each before measuring, so that what a first run leaves behind, such
    // as the reconstruction's own cached readings, is not counted.
    let warm = |id: &str, params: Value, input: &Input| {
        let step = configured(id, &params);
        let (track, edited) = (&input.track, &input.edited);
        few.install(|| step.run(track, edited, &views, &pool, &Progress::none()))
            .unwrap_or_else(|e| panic!("{id} {params}: {e}"));
    };
    let by_colour = given(json!({ "colour_reading": true }));
    warm("grown_plane_normal", json!({}), &own_size);
    warm("masked_plane_normal", json!({}), &wide);
    warm("masked_plane_normal", by_colour.clone(), &wide);
    warm("masked_plane_normal", by_colour, &wide_surfaced);

    // 256 samples a side over cells of 8, 128 over cells of 4 and 96 over
    // cells of 2: what a cell holds is then most of a point's.
    let large_cells = [
        given(json!({ "resolution": 128 })),
        given(json!({ "resolution": 64, "cell_side": 4 })),
        given(json!({ "resolution": 64, "cell_side": 4, "colour_reading": true })),
    ];
    let cells_of_two = given(json!({ "resolution": 48, "cell_side": 2 }));
    let mut runs: Vec<(&str, Value, &Input)> = vec![
        ("grown_plane_normal", json!({}), &own_size),
        ("grown_plane_normal", json!({ "resolution": 64 }), &own_size),
        // The flow of many pairs on several threads, on the smallest crops,
        // since a flow over the largest takes seconds. What it holds is a few
        // hundredths of its bound, so the next run is the one that checks the
        // bound.
        (
            "pairwise_flow_normal",
            json!({ "resolution": 64 }),
            &flow_small,
        ),
        // Nine pairs on the largest crops, three in each of three rounds. The
        // bound has room for the pairs being read and none for those already
        // read, so on one thread it is less than this run would hold if each
        // pair's samples were kept until the step ends.
        (
            "pairwise_flow_normal",
            json!({ "resolution": 64 }),
            &flow_wide,
        ),
    ];
    for (wide, small_cells) in [
        (&wide, &small_cells),
        (&wide_surfaced, &small_cells_surfaced),
    ] {
        runs.push(("masked_plane_normal", json!({}), wide));
        runs.push(("masked_plane_normal", cells_of_two.clone(), small_cells));
        runs.extend((large_cells.iter()).map(|p| ("masked_plane_normal", p.clone(), wide)));
    }
    for (id, params, input) in runs {
        let sizes = input.sizes;
        let threads = match id {
            "pairwise_flow_normal" if sizes.views < SIZES.views => &one,
            _ => &few,
        };
        let step = configured(id, &params);
        let pool = RegionPool::for_kernel_call();
        let before = HELD.load(Ordering::Relaxed);
        MOST.store(before, Ordering::Relaxed);
        // A detailed run keeps every view's offset search until the last is done.
        let progress = Progress::none().detailed(true);
        let answer =
            threads.install(|| step.run(&input.track, &input.edited, &views, &pool, &progress));
        let held = (MOST.load(Ordering::Relaxed) - before) as u64;
        let (_, report) = answer.unwrap_or_else(|e| panic!("{id} {params}: {e}"));
        // Each run does what it is measured for.
        match report.estimate {
            NormalEstimate::GrownPlane(fit) => {
                assert!(fit.joined() > 0, "{id} {params}: no view joined");
            }
            NormalEstimate::PairwiseFlow(fit) => {
                let many = sizes.views == SIZES.views;
                assert_eq!(fit.rounds.len(), 3);
                for round in &fit.rounds {
                    // As many pairs as a round reads, or every pair of three.
                    assert_eq!(round.pairs.len(), if many { 10 } else { 3 });
                    // The largest crops, 128 samples a patch and a half-width
                    // of three half-extents, each read at its full side.
                    let half_width = round.crop_half_width;
                    assert!(many || half_width == 192, "{half_width}");
                    assert!(many || round.pairs.iter().all(|pair| pair.level == 0));
                }
            }
            NormalEstimate::MaskedPlane(fit) => {
                let surfaced = sizes.surface_resolution.is_some();
                let applied = surfaced.then_some(MaskedPlaneColourTest::Applied);
                assert_eq!(fit.colour_test, applied, "{id} {params}");
                let measured = matches!(fit.surface, Some(MaskedPlaneSurface::Measured { .. }));
                assert_eq!(measured, surfaced, "{id} {params}: {fit}");
                // By colour, and not by the reading that stands in for it.
                assert_eq!(fit.read_by_colour, step.colour_reading(), "{id} {params}");
                assert_eq!(fit.side, read_samples(&params), "{id} {params}: {fit}");
                // From its second round a fit holds the cells of two.
                assert!(fit.rounds >= 2, "{id} {params}: {fit}");
                let first = fit.steps_deg[0];
                assert!(first > LEAST_FIRST_STEP_DEG, "{id} {params}: {first}");
            }
        }
        let memory = step.working_memory(sizes);
        // The pool bounds the regions itself.
        let said = memory.held(1, threads.current_num_threads());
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
    for id in [
        "grown_plane_normal",
        "pairwise_flow_normal",
        "masked_plane_normal",
    ] {
        let memory = configured(id, &json!({})).working_memory(SIZES);
        for threads in [1, 16, 64, 512] {
            assert_eq!(memory.points_at_once(threads), threads, "{id} on {threads}");
        }
    }
    for (id, params, refused) in [
        ("grown_plane_normal", json!({ "resolution": 512 }), None),
        (
            "grown_plane_normal",
            json!({ "resolution": 1024 }),
            Some("resolution"),
        ),
        ("pairwise_flow_normal", json!({ "resolution": 1024 }), None),
        ("masked_plane_normal", json!({ "resolution": 170 }), None),
        (
            "masked_plane_normal",
            json!({ "resolution": 1024 }),
            Some("resolution"),
        ),
        (
            "masked_plane_normal",
            json!({ "read_half_extents": 1e9 }),
            None,
        ),
        ("masked_plane_normal", json!({ "cell_side": 2 }), None),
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
    // Stored patch bitmaps set the resolution in place of the setting, and
    // are the cause, named as no setting.
    for (id, resolution) in [
        ("grown_plane_normal", 2048),
        ("masked_plane_normal", 2048),
        ("pairwise_flow_normal", 8192),
    ] {
        let memory = configured(id, &json!({})).working_memory(WorkingSizes {
            stored_resolution: Some(resolution),
            ..SIZES
        });
        assert!(!memory.fits(), "{id}: {memory:?}");
        assert_eq!(
            memory.cause,
            WorkingCause::StoredBitmaps { resolution },
            "{id}"
        );
    }
}
