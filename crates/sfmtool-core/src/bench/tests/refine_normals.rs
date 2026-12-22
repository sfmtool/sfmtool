// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Refining every finite point's normal: the default step is the masked-plane
//! normal; with the grown plane as the step, each turned point's answer is the
//! bench's Grown Plane Normal and Commit of it, its centre and its keypoints
//! do not move, a point at infinity is skipped and counted, a point the step
//! leaves unchanged or refuses keeps every column it had, a measured patch
//! surface is discarded wherever a step that measures none answers, and
//! kept where it refuses, held and ranged points are refined
//! and keep their constraint, and the run reports its points, can be
//! cancelled and refuses what it cannot refine.
//!
//! The scenes are the grown plane normal's: a textured plane seen from six
//! views out to 50 degrees, and a flat wall seen from the same views.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;

use sfmtool_sfmr_format::{
    NO_REFERENCE_IMAGE, POINT_CONSTRAINT_FREE, POINT_CONSTRAINT_HELD, POINT_CONSTRAINT_RANGED,
};

use super::grown_plane_normal::{camera, degrees, textured_plane, truth, wide_centres, HALF};
use super::scene::{fixture_points, with_columns, Scene, PLANE_Z, WORLD};
use super::*;
use crate::bench::refine_normals::refine_normals_in;
use crate::camera::sampler::RegionPool;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Event;
use crate::reconstruction::bulk_point_order::tests::assert_the_point_order_changes_nothing;
use crate::reconstruction::bulk_point_order::BulkPointOrder;
use crate::reconstruction::data::PointConstraintColumns;

/// The bitmap side the value stores.
const BITMAP_R: usize = 8;

/// Three points on the textured plane.
fn three_points() -> Vec<Point3<f64>> {
    vec![
        WORLD,
        Point3::new(0.15, 0.1, PLANE_Z),
        Point3::new(-0.2, 0.05, PLANE_Z),
    ]
}

/// A value of `points` over `scene`, every one seen by every image at its
/// exact projection, each on a patch of half-length [`HALF`] whose normal is
/// turned `by` degrees off the plane's, with a bitmap column.
fn tilted_value(scene: &Scene, points: &[Point3<f64>], by: f64) -> SfmrReconstruction {
    let mut recon = fixture_points(scene, points);
    let turn = nalgebra::Rotation3::from_axis_angle(
        &nalgebra::Unit::new_normalize(Vector3::new(1.0, 0.5, 0.0)),
        by.to_radians(),
    );
    let patch = OrientedPatch::from_center_normal(
        points[0],
        turn * truth(),
        Vector3::new(0.0, 1.0, 0.0),
        [HALF, HALF],
    );
    let halfvec = |axis: Vector3<f64>, half: f64| {
        let v = axis * half;
        [v.x as f32, v.y as f32, v.z as f32]
    };
    let set = &mut recon.point_set;
    let n = points.len();
    let rows = |v: [f32; 3]| ndarray::Array2::from_shape_vec((n, 3), v.repeat(n)).expect("(P, 3)");
    set.patch_u_halfvec_xyz = Some(rows(halfvec(patch.u_axis, patch.half_extent[0])));
    set.patch_v_halfvec_xyz = Some(rows(halfvec(patch.v_axis, patch.half_extent[1])));
    let normal = patch.normal();
    for point in &mut set.points {
        point.normal = Vector3::new(normal.x as f32, normal.y as f32, normal.z as f32);
    }
    with_columns(recon, BITMAP_R)
}

/// The textured plane's scene.
fn plane_scene() -> Scene {
    Scene::looking_at(&wide_centres(), WORLD, camera(), textured_plane)
}

/// The run with the grown plane normal at its defaults as the step, the step
/// most of these tests are about; the default step is the masked-plane
/// normal.
fn grown_plane() -> RefineNormalsOptions {
    RefineNormalsOptions {
        step: RefineNormalsStep::GrownPlane(GrownPlaneNormalOptions::default()),
        point_indexes: None,
    }
}

/// The default run is the masked-plane normal at its defaults over every
/// finite point.
#[test]
fn the_default_step_is_the_masked_plane_normal_at_its_defaults() {
    let defaults = RefineNormalsOptions::default();
    assert_eq!(defaults.point_indexes, None);
    let RefineNormalsStep::MaskedPlane(masked) = &defaults.step else {
        panic!("the default step is {:?}", defaults.step);
    };
    assert_eq!(
        format!("{masked:?}"),
        format!("{:?}", crate::bench::MaskedPlaneNormalOptions::default())
    );
}

fn refine_over(
    scene: &Scene,
    recon: &SfmrReconstruction,
) -> (SfmrReconstruction, RefineNormalsReport) {
    refine_normals(
        recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &grown_plane(),
        &Progress::none(),
    )
    .expect("the run refines")
}

/// Point `p` of `recon` as a whole record.
fn record_of(recon: &SfmrReconstruction, p: u32) -> PointRecord {
    EditedReconstruction::new(Arc::new(recon.clone()))
        .point(p)
        .expect("a live point")
        .to_record()
}

fn outcome_of(report: &RefineNormalsReport, p: u32) -> &RefineNormalsOutcome {
    &report.point(p).expect("a status per point").outcome
}

/// The outward normal point `p`'s patch frame states.
fn frame_normal(recon: &SfmrReconstruction, p: u32) -> Vector3<f64> {
    EditedReconstruction::new(Arc::new(recon.clone()))
        .point(p)
        .and_then(|point| point.patch_frame())
        .expect("a framed point")
        .normal()
}

/// Give every point of `recon` the constraint triple `triples[p]`.
fn constrain(recon: &mut SfmrReconstruction, triples: &[(u8, f64, u32)]) {
    assert_eq!(triples.len(), recon.point_count());
    recon.point_set.point_constraints = Some(PointConstraintColumns {
        point_constraints: triples.iter().map(|t| t.0).collect(),
        constraint_distances: triples.iter().map(|t| t.1).collect(),
        constraint_reference_images: triples.iter().map(|t| t.2).collect(),
    });
}

const FREE: (u8, f64, u32) = (POINT_CONSTRAINT_FREE, f64::NAN, NO_REFERENCE_IMAGE);

/// Make point `p` of `recon` a bearing along its direction from the origin,
/// with the zero normal a `w = 0` row carries.
fn to_infinity(recon: &mut SfmrReconstruction, p: usize) {
    let point = &mut recon.point_set.points[p];
    point.position = Point3::from(point.position.coords.normalize());
    point.w = 0.0;
    point.normal = Vector3::zeros();
    recon.rebuild_derived_fields();
}

// ---- A refinement of one point is the bench's --------------------------------

#[test]
fn every_finite_point_is_turned_onto_the_plane_as_the_bench_turns_and_commits_it() {
    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let (out, report) = refine_over(&scene, &recon);
    assert_eq!(report.read(), 3, "{report:?}");
    assert_eq!(report.turned(), 3, "{report:?}");
    assert_eq!(report.unchanged(), 0, "{report:?}");
    assert_eq!(report.at_infinity(), 0, "{report:?}");
    assert!(
        report.median_turn_deg().is_some_and(|t| t > 20.0),
        "{report:?}"
    );
    // The patches turned and no keypoint moved.
    assert_eq!(out.point_set.keypoints_xy(), recon.point_set.keypoints_xy());

    // No index moves, and no observation is added or removed.
    assert_eq!(out.point_count(), recon.point_count());
    assert_eq!(out.point_set.tracks, recon.point_set.tracks);
    let edited = EditedReconstruction::new(Arc::new(recon.clone()));
    for p in 0..3u32 {
        let before = degrees(frame_normal(&recon, p), truth());
        let after = degrees(frame_normal(&out, p), truth());
        assert!(
            before > 20.0 && after < 2.0,
            "point {p}: {before} -> {after}"
        );
        // The centre does not move.
        assert_eq!(
            out.point_set.points[p as usize].position, recon.point_set.points[p as usize].position,
            "point {p}"
        );
        assert_eq!(out.point_set.points[p as usize].w, 1.0);

        // The record written is the one the bench's Grown Plane Normal and
        // Commit write for the point alone: the turned frame, the keypoints
        // as given, the bitmap it rendered and the readings it took.
        let (bench, created) =
            create_track(&Bench::new(), &edited, p, &CreateTrackOptions::default())
                .expect("a live point");
        let track = bench.track(&created.label).expect("just put on");
        let (turned, _) = grown_plane_normal(
            track,
            &edited,
            &scene.views(),
            &RegionPool::for_kernel_call(),
            &GrownPlaneNormalOptions::default(),
            &Progress::none(),
        )
        .expect("the step runs");
        let (committed, written) = commit(&edited, &turned).expect("the track commits");
        let bench_record = committed
            .point(written.point)
            .expect("the committed point")
            .to_record();
        let refined = record_of(&out, p);
        assert!(
            refined.agrees_with(&bench_record),
            "point {p}: the run wrote {refined:?} and the bench {bench_record:?}"
        );
        assert!(
            refined
                .patch_bitmap
                .as_ref()
                .is_some_and(|b| b.iter().any(|&v| v != 0)),
            "point {p}: the bitmap was rendered again"
        );
    }
}

/// Every keypoint but the first of each point pushed `nudge` px off its
/// content.
fn nudged(recon: &SfmrReconstruction, nudge: [f32; 2]) -> SfmrReconstruction {
    let mut out = recon.clone();
    let offsets = out.point_set.observation_offsets.clone();
    let Some(keypoints_xy) = out.point_set.keypoints_xy.as_mut() else {
        panic!("embedded_patches");
    };
    for p in 0..recon.point_count() {
        for row in offsets[p] + 1..offsets[p + 1] {
            keypoints_xy[[row, 0]] += nudge[0];
            keypoints_xy[[row, 1]] += nudge[1];
        }
    }
    out
}

#[test]
fn keypoints_off_their_content_stay_where_they_were_given_through_two_runs() {
    // Pushed off the content by less than the step's growth recovers, so the
    // views still join and the shifts the fit solves for are not zero: the
    // step used to write those shifts into the keypoints.
    let scene = plane_scene();
    let recon = nudged(&tilted_value(&scene, &three_points(), 25.0), [0.6, -0.4]);
    let (first, report) = refine_over(&scene, &recon);
    assert_eq!(report.turned(), 3, "{report:?}");
    assert!(
        report.median_turn_deg().is_some_and(|t| t > 20.0),
        "{report:?}"
    );
    assert_eq!(
        first.point_set.keypoints_xy(),
        recon.point_set.keypoints_xy()
    );

    // A second run starts from the keypoints the first was given, and moves
    // none of them either.
    let (second, again) = refine_over(&scene, &first);
    assert_eq!(again.read(), 3, "{again:?}");
    assert_eq!(
        second.point_set.keypoints_xy(),
        recon.point_set.keypoints_xy()
    );
}

// ---- Points at infinity ------------------------------------------------------

#[test]
fn a_point_at_infinity_is_skipped_counted_and_left_as_it_was() {
    let scene = plane_scene();
    let mut recon = tilted_value(&scene, &three_points(), 25.0);
    to_infinity(&mut recon, 1);
    let (out, report) = refine_over(&scene, &recon);
    assert_eq!(outcome_of(&report, 1), &RefineNormalsOutcome::AtInfinity);
    assert_eq!(report.at_infinity(), 1, "{report:?}");
    assert_eq!(report.read(), 2, "{report:?}");
    assert_eq!(report.turned(), 2, "{report:?}");
    let (stored, kept) = (record_of(&recon, 1), record_of(&out, 1));
    assert!(stored.agrees_with(&kept), "{stored:?} became {kept:?}");
    assert_eq!(out.point_set.points[1].w, 0.0);
    assert_eq!(out.point_set.infinity_point_count, 1);
}

// ---- Constraints ------------------------------------------------------------

#[test]
fn held_and_ranged_points_are_turned_and_keep_their_constraint_and_centre() {
    let scene = plane_scene();
    let mut recon = tilted_value(&scene, &three_points(), 25.0);
    let distance =
        (recon.point_set.points[2].position - recon.image_set.images[0].camera_center()).norm();
    let triples = [
        (POINT_CONSTRAINT_HELD, f64::NAN, NO_REFERENCE_IMAGE),
        FREE,
        (POINT_CONSTRAINT_RANGED, distance, 0),
    ];
    constrain(&mut recon, &triples);
    let (out, report) = refine_over(&scene, &recon);
    assert_eq!(report.turned(), 3, "{report:?}");
    let columns = out.point_set.point_constraints.as_ref().expect("kept");
    for (p, triple) in triples.iter().enumerate() {
        assert_eq!(columns.point_constraints[p], triple.0, "point {p}");
        assert_eq!(
            columns.constraint_reference_images[p], triple.2,
            "point {p}"
        );
        assert!(
            columns.constraint_distances[p] == triple.1
                || (columns.constraint_distances[p].is_nan() && triple.1.is_nan()),
            "point {p}"
        );
        assert_eq!(
            out.point_set.points[p].position, recon.point_set.points[p].position,
            "point {p}"
        );
        assert!(
            degrees(frame_normal(&out, p as u32), truth()) < 2.0,
            "point {p}"
        );
    }
}

// ---- Points the step does not turn -------------------------------------------

#[test]
fn a_flat_wall_turns_nothing_and_every_point_keeps_its_columns() {
    let scene = Scene::looking_at(&wide_centres(), WORLD, camera(), |_, _| 127.5);
    let recon = tilted_value(&scene, &three_points(), 15.0);
    let (out, report) = refine_over(&scene, &recon);
    assert_eq!(report.turned(), 0, "{report:?}");
    assert_eq!(report.none_joined(), 3, "{report:?}");
    assert_eq!(out.point_set.keypoints_xy(), recon.point_set.keypoints_xy());
    assert_eq!(report.median_turn_deg(), None);
    for p in 0..3u32 {
        assert_eq!(
            outcome_of(&report, p),
            &RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::NoneJoined)
        );
        assert!(
            record_of(&recon, p).agrees_with(&record_of(&out, p)),
            "point {p}"
        );
    }
    // Nothing was written, so no readings column was added.
    assert!(out.point_set.observation_readings.is_none());
}

#[test]
fn a_point_with_one_observation_is_refused_and_left_as_it_was() {
    let scene = plane_scene();
    let recon = with_one_observation(tilted_value(&scene, &three_points(), 25.0), scene.len());

    let (out, report) = refine_over(&scene, &recon);
    assert_eq!(
        outcome_of(&report, 0),
        &RefineNormalsOutcome::NotRefined(NormalError::TooFewObservations(1))
    );
    assert_eq!(report.kept(), 1);
    assert_eq!(
        report.with_error(|e| matches!(e, NormalError::TooFewObservations(_))),
        1
    );
    assert!(record_of(&recon, 0).agrees_with(&record_of(&out, 0)));
    assert_eq!(report.turned(), 2, "{report:?}");
}

// ---- The run -----------------------------------------------------------------

#[test]
fn the_run_reports_its_points_and_stops_when_cancelled() {
    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let before = recon.content_xxh128().expect("hashes").content_xxh128;

    // The stages and the count of points.
    let phases = Mutex::new(Vec::new());
    let counted = AtomicU64::new(0);
    let sink = |event: Event<'_>| match event {
        Event::Enter { phase, .. } => phases.lock().unwrap().push(phase.to_string()),
        Event::Count { done, total, unit } => {
            assert_eq!((total, unit), (Some(3), "points"));
            counted.fetch_max(done, Ordering::Relaxed);
        }
        _ => {}
    };
    refine_normals(
        &recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &grown_plane(),
        &Progress::to(&sink),
    )
    .expect("the run refines");
    assert_eq!(*phases.lock().unwrap(), ["refine normals", "write back"]);
    assert_eq!(counted.load(Ordering::Relaxed), 3);

    // Cancelled before it started.
    let stop = AtomicBool::new(true);
    let refused = refine_normals(
        &recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &grown_plane(),
        &Progress::none().cancelled_by(&stop),
    )
    .err()
    .expect("cancelled before it started");
    assert_eq!(refused, RefineNormalsError::Cancelled);

    // Part way: on one thread the first point counted asks the run to stop,
    // and no point after it is refined.
    let stop = AtomicBool::new(false);
    let counted = AtomicU64::new(0);
    let sink = |event: Event<'_>| {
        if let Event::Count { done, .. } = event {
            counted.fetch_max(done, Ordering::Relaxed);
            stop.store(true, Ordering::Relaxed);
        }
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool");
    let refused = pool
        .install(|| {
            refine_normals(
                &recon,
                &scene.views(),
                &RegionPool::for_kernel_call(),
                &grown_plane(),
                &Progress::to(&sink).cancelled_by(&stop),
            )
        })
        .err()
        .expect("cancelled part way");
    assert_eq!(refused, RefineNormalsError::Cancelled);
    assert_eq!(counted.load(Ordering::Relaxed), 1);
    assert_eq!(
        recon.content_xxh128().expect("hashes").content_xxh128,
        before
    );
}

/// A detailed run reports `write back` as a stage, with the renders of its
/// written points summed inside it rather than sent one by one at the top,
/// and, run under `report_photograph_reads`, what its reads of the
/// photographs cost.
#[test]
fn a_detailed_run_sums_the_write_back_renders_and_the_photograph_reads() {
    use crate::reconstruction::data::test_support::with_test_patch_surface;
    let scene = plane_scene();
    // Two of the three points hold a measured surface, which the grown plane
    // normal discards: the write back renders and reads those two again.
    let mut recon = tilted_value(&scene, &three_points(), 25.0);
    recon.point_set.reference_observations = Some(vec![0; 3]);
    with_test_patch_surface(&mut recon, BITMAP_R);
    // Every phase as it opened and closed, and how many times each name
    // opened at each depth.
    let entered = Mutex::new(Vec::<(String, u8)>::new());
    let left = Mutex::new(Vec::<(String, u8, String)>::new());
    let messages = Mutex::new(Vec::<String>::new());
    let sink = |event: Event<'_>| match event {
        Event::Enter { phase, depth } => entered.lock().unwrap().push((phase.to_string(), depth)),
        Event::Leave {
            phase, depth, note, ..
        } => left
            .lock()
            .unwrap()
            .push((phase.to_string(), depth, note.unwrap_or("").to_string())),
        Event::Message { text, .. } => messages.lock().unwrap().push(text.to_string()),
        _ => {}
    };
    let run = |progress: &Progress<'_>| {
        crate::camera::report_photograph_reads(progress, |progress| {
            refine_normals(
                &recon,
                &scene.views(),
                &RegionPool::for_kernel_call(),
                &grown_plane(),
                progress,
            )
            .expect("the run refines")
        })
    };
    let (detailed, report) = run(&Progress::to(&sink).detailed(true));
    assert_eq!(report.turned(), 3);
    assert_eq!(report.discarded_surfaces(), 2);
    let entered = entered.into_inner().unwrap();
    let left = left.into_inner().unwrap();
    let messages = messages.into_inner().unwrap();

    // The top level holds the two stages and the two rows of the reads, each
    // once, and no render.
    let top: Vec<&str> = entered
        .iter()
        .filter(|(_, depth)| *depth == 0)
        .map(|(phase, _)| phase.as_str())
        .collect();
    assert_eq!(
        top,
        ["refine normals", "write back", "photograph reads"],
        "the scene's photographs hold their tiles, so the cache is not read"
    );
    // Under `write back` each render phase is one row, with how many times
    // it ran: the renders of the two discarded points' bitmaps and readings.
    let write_back_at = entered
        .iter()
        .position(|(phase, depth)| phase == "write back" && *depth == 0)
        .expect("write back is reported");
    let reads_at = entered
        .iter()
        .position(|(phase, _)| phase == "photograph reads")
        .expect("the reads are reported");
    let inside: Vec<&str> = entered[write_back_at + 1..reads_at]
        .iter()
        .map(|(phase, depth)| {
            assert_eq!(*depth, 1, "{phase}");
            phase.as_str()
        })
        .collect();
    assert!(!inside.is_empty());
    let mut unique = inside.clone();
    unique.sort_unstable();
    unique.dedup();
    assert_eq!(unique.len(), inside.len(), "{inside:?}");
    let renders: u64 = left
        .iter()
        .filter(|(phase, depth, _)| *depth == 1 && inside.contains(&phase.as_str()))
        .filter(|(phase, _, _)| phase.starts_with("render "))
        .map(|(_, _, note)| {
            let runs = note.strip_suffix(" runs").expect("a count of runs");
            runs.parse::<u64>().expect("a count of runs")
        })
        .sum();
    // The readings alone render each of the six views of the two points.
    assert!(
        renders >= 12,
        "{renders} renders under write back: {left:?}"
    );
    assert!(
        messages
            .iter()
            .any(|m| m.contains("the wall times of writing the points back, summed")),
        "{messages:?}"
    );
    // The reads: every render of the run read through a view's regions.
    let reads = left
        .iter()
        .find(|(phase, depth, _)| phase == "photograph reads" && *depth == 0)
        .map(|(_, _, note)| note.clone())
        .expect("the reads are reported");
    let reads: u64 = reads
        .strip_suffix(" reads")
        .and_then(|n| n.parse().ok())
        .expect("a count of reads");
    assert!(reads >= renders, "{reads} reads, {renders} renders");

    // Without detail the run reports its two stages alone and writes the
    // same value.
    let entered = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Enter { phase, depth } = event {
            entered.lock().unwrap().push((phase.to_string(), depth));
        }
    };
    let (plain, _) = run(&Progress::to(&sink));
    assert_eq!(
        *entered.lock().unwrap(),
        [
            ("refine normals".to_string(), 0),
            ("write back".to_string(), 0)
        ]
    );
    assert_eq!(
        plain.content_xxh128().expect("hashes").content_xxh128,
        detailed.content_xxh128().expect("hashes").content_xxh128
    );
}

/// The counts arrive in order, whichever worker finishes a point first: a
/// sink that holds an earlier count longer than a later one, as a slow sink
/// on a busy machine might, still records them in order, since the run
/// reports each count under the lock that keeps the last one reported.
#[test]
fn the_counts_of_points_arrive_in_order_from_parallel_workers() {
    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let counts = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Count { done, .. } = event {
            // The first count waits longest before it is recorded, so a count
            // reported beside it without the lock would be recorded first.
            std::thread::sleep(std::time::Duration::from_millis(40 * (3 - done)));
            counts.lock().unwrap().push(done);
        }
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .expect("a pool");
    pool.install(|| {
        refine_normals(
            &recon,
            &scene.views(),
            &RegionPool::for_kernel_call(),
            &grown_plane(),
            &Progress::to(&sink),
        )
    })
    .expect("the run refines");
    let counts = counts.into_inner().unwrap();
    assert!(
        counts.windows(2).all(|w| w[0] < w[1]),
        "counts out of order: {counts:?}"
    );
    assert_eq!(counts.last(), Some(&3));
}

#[test]
fn one_thread_and_the_default_pool_give_the_same_value() {
    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool");
    let (one, one_report) = pool.install(|| refine_over(&scene, &recon));
    let (many, many_report) = refine_over(&scene, &recon);
    assert_eq!(
        one.content_xxh128().expect("hashes").content_xxh128,
        many.content_xxh128().expect("hashes").content_xxh128
    );
    assert_eq!(format!("{one_report:?}"), format!("{many_report:?}"));
}

/// The grown plane normal, saying that each point holds `per_point` bytes,
/// counting how many points it runs and how many at once, and setting
/// `cancel` as it starts each.
#[derive(Debug, Default)]
struct Heavy {
    step: GrownPlaneNormalOptions,
    per_point: u64,
    started: AtomicU64,
    running: AtomicU64,
    most: AtomicU64,
    cancel: Option<Arc<AtomicBool>>,
}

impl TrackNormal for Heavy {
    fn run(
        &self,
        track: &EditableTrack,
        edited: &EditedReconstruction,
        images: &[ProjectedImage<'_>],
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<(EditableTrack, NormalReport), NormalError> {
        self.started.fetch_add(1, Ordering::SeqCst);
        if let Some(cancel) = &self.cancel {
            cancel.store(true, Ordering::Relaxed);
        }
        let now = self.running.fetch_add(1, Ordering::SeqCst) + 1;
        self.most.fetch_max(now, Ordering::SeqCst);
        let answer = self.step.run(track, edited, images, pool, progress);
        self.running.fetch_sub(1, Ordering::SeqCst);
        answer
    }

    fn check(&self) -> Result<(), NormalError> {
        self.step.check()
    }

    fn working_memory(&self, _sizes: WorkingSizes) -> WorkingMemory {
        WorkingMemory {
            per_point: self.per_point,
            per_part: 0,
            parts: 0,
            cause: WorkingCause::Setting("working_resolution".to_owned()),
        }
    }

    fn fit(&self) -> &FitOptions {
        &self.step.fit
    }
}

/// A step whose points hold much memory runs on fewer of them at once, with
/// the answer of a run on all of them; one whose single point is over the
/// budget is refused naming the setting, before any point runs.
#[test]
fn a_run_works_on_as_many_points_at_once_as_its_budget_holds() {
    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let run = |per_point: u64, threads: usize| {
        let heavy = Heavy {
            per_point,
            ..Heavy::default()
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a pool");
        let answer = pool.install(|| {
            refine_normals_by(
                &recon,
                &scene.views(),
                &RegionPool::for_kernel_call(),
                &heavy,
                None,
                &Progress::none(),
            )
        });
        (answer, heavy.most.into_inner())
    };
    let budget = MAX_POINT_WORKING_BYTES;
    let (one_by_one, most) = run(budget, 3);
    let (one_by_one, report) = one_by_one.expect("one point fits");
    assert_eq!(most, 1);
    assert_eq!(report.turned(), 3);
    // One, two and every point at once, on one thread, on as many threads as
    // points and on more.
    for (per_point, at_once) in [(budget, 1), (budget / 2, 2), (1, 3)] {
        for threads in [1, 3, 8] {
            let (other, most) = run(per_point, threads);
            let (other, other_report) = other.expect("the points fit");
            assert!(most <= at_once.min(threads as u64), "{most} on {threads}");
            assert_eq!(
                one_by_one.content_xxh128().expect("hashes").content_xxh128,
                other.content_xxh128().expect("hashes").content_xxh128,
                "{at_once} at once on {threads} threads"
            );
            assert_eq!(format!("{report:?}"), format!("{other_report:?}"));
        }
    }

    let (refused, most) = run(budget + 1, 3);
    let refused = refused.err().expect("one point does not fit");
    assert_eq!(
        refused,
        RefineNormalsError::TooLarge {
            cause: WorkingCause::Setting("working_resolution".to_owned()),
            bytes: budget + 1,
            budget,
        }
    );
    assert!(refused.to_string().starts_with("`working_resolution` "));
    assert_eq!(most, 0);
}

/// A cancel while points wait for their turn starts none of them.
#[test]
fn a_cancel_starts_no_point_that_waits_for_its_turn() {
    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let cancel = Arc::new(AtomicBool::new(false));
    let heavy = Heavy {
        per_point: MAX_POINT_WORKING_BYTES,
        cancel: Some(Arc::clone(&cancel)),
        ..Heavy::default()
    };
    let answer = refine_normals_by(
        &recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &heavy,
        None,
        &Progress::none().cancelled_by(&cancel),
    );
    assert_eq!(answer.err(), Some(RefineNormalsError::Cancelled));
    assert_eq!(heavy.started.into_inner(), 1);
}

/// Refine All Normals refuses the setting only a single point's step reads,
/// and that step takes it.
#[test]
fn a_run_refuses_a_setting_it_does_not_read() {
    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let step = GridPlaneNormalOptions {
        record_detail: true,
        ..Default::default()
    };
    assert_eq!(step.check(), Ok(()));
    let refused = refine_normals_by(
        &recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &step,
        None,
        &Progress::none(),
    )
    .err()
    .expect("refused");
    assert!(
        refused.to_string().contains("`record_detail`: not read: "),
        "{refused}"
    );
}

/// The message for bitmaps that are too large names them, and no setting that
/// does not exist.
#[test]
fn a_refusal_for_the_stored_bitmaps_says_they_are_the_cause() {
    let too_large = |instead: Option<&str>| {
        RefineNormalsError::TooLarge {
            cause: WorkingCause::StoredBitmaps {
                resolution: 2048,
                instead: instead.map(str::to_owned),
            },
            bytes: 8 << 30,
            budget: MAX_POINT_WORKING_BYTES,
        }
        .to_string()
    };
    let said = "the reconstruction's stored patch bitmaps, 2048 samples a side, are too large for \
                this step: one point's step could hold 8.0 GiB of memory, and may hold 4.0 GiB";
    assert_eq!(too_large(None), said);
    assert_eq!(
        too_large(Some("grown_plane.working_resolution")),
        format!("{said}; `grown_plane.working_resolution` sets a smaller grid in place of theirs")
    );
}

/// The run in the bulk kernels' point order gives the value and report of a
/// run over the points by index, and reads through the one pool its caller
/// made. Each point's reference is in another image.
#[test]
fn the_run_in_the_point_order_is_the_run_by_index() {
    let scene = plane_scene();
    let mut recon = tilted_value(&scene, &three_points(), 25.0);
    recon.point_set.reference_observations = Some(vec![2, 0, 1]);
    let order = BulkPointOrder::of_all_points(&recon.point_set);
    assert_the_point_order_changes_nothing(&order, |order, pool| {
        let views = scene.views();
        let (value, report) = refine_normals_in(
            &recon,
            &views,
            pool,
            &grown_plane(),
            order,
            &Progress::none(),
        )
        .expect("the run refines");
        assert!(report.turned() > 0, "the run turns points: {report:?}");
        format!(
            "{:?} {report:?}",
            value.content_xxh128().expect("hashes").content_xxh128
        )
    });
}

#[test]
fn the_run_refuses_a_value_it_cannot_refine() {
    let scene = plane_scene();
    let views = scene.views();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let run = |recon: &SfmrReconstruction,
               views: &[crate::patch::normal_refine::ProjectedImage<'_>],
               options: &RefineNormalsOptions| {
        refine_normals(
            recon,
            views,
            &RegionPool::for_kernel_call(),
            options,
            &Progress::none(),
        )
        .err()
        .expect("refused")
    };
    let defaults = RefineNormalsOptions::default();

    let sift = SfmrReconstruction::demo(4);
    assert_eq!(run(&sift, &[], &defaults), RefineNormalsError::NoKeypoints);

    let mut without_patch_frame = recon.clone();
    without_patch_frame.point_set.patch_u_halfvec_xyz = None;
    without_patch_frame.point_set.patch_v_halfvec_xyz = None;
    assert_eq!(
        run(&without_patch_frame, &views, &defaults),
        RefineNormalsError::NoPatchFrames
    );

    let mut unposed = recon.clone();
    for row in &mut unposed.image_set.images {
        row.quaternion_wxyz = nalgebra::UnitQuaternion::new_unchecked(nalgebra::Quaternion::new(
            f64::NAN,
            0.0,
            0.0,
            0.0,
        ));
        row.translation_xyz = Vector3::new(f64::NAN, f64::NAN, f64::NAN);
    }
    assert_eq!(
        run(&unposed, &views, &defaults),
        RefineNormalsError::NoPosedImage
    );

    assert_eq!(
        run(&recon, &views[..2], &defaults),
        RefineNormalsError::ViewsMissing {
            got: 2,
            expected: scene.len()
        }
    );

    let bad = RefineNormalsOptions {
        step: RefineNormalsStep::GrownPlane(GrownPlaneNormalOptions {
            spot_window: 0,
            ..GrownPlaneNormalOptions::default()
        }),
        ..grown_plane()
    };
    assert!(
        run(&recon, &views, &bad)
            == RefineNormalsError::BadOption(NormalError::BadGrownPlaneOption(
                "spot_window".into()
            )),
        "a first window of no samples is refused"
    );

    let past_the_end = RefineNormalsOptions {
        point_indexes: Some(vec![0, 3]),
        ..grown_plane()
    };
    assert_eq!(
        run(&recon, &views, &past_the_end),
        RefineNormalsError::PointOutOfRange {
            point: 3,
            point_count: 3
        }
    );
}

// ---- A list of points --------------------------------------------------------

#[test]
fn a_list_of_points_refines_those_and_leaves_the_others_bit_for_bit() {
    let scene = plane_scene();
    let mut recon = tilted_value(&scene, &three_points(), 25.0);
    to_infinity(&mut recon, 1);
    let (full, full_report) = refine_over(&scene, &recon);

    // Point 2 asked for twice, point 1 (at infinity) once, point 0 not at
    // all.
    let options = RefineNormalsOptions {
        point_indexes: Some(vec![2, 1, 2]),
        ..grown_plane()
    };
    let (out, report) = refine_normals(
        &recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &options,
        &Progress::none(),
    )
    .expect("the run refines");
    assert_eq!(report.points.len(), 3, "{report:?}");
    assert_eq!(outcome_of(&report, 0), &RefineNormalsOutcome::NotAsked);
    assert_eq!(outcome_of(&report, 1), &RefineNormalsOutcome::AtInfinity);
    assert_eq!(report.not_asked(), 1, "{report:?}");
    assert_eq!(report.read(), 1, "{report:?}");
    assert_eq!(report.turned(), 1, "{report:?}");

    // The point asked for gets the full run's answer for it.
    assert_eq!(
        format!("{:?}", outcome_of(&report, 2)),
        format!("{:?}", outcome_of(&full_report, 2))
    );
    assert!(record_of(&out, 2).agrees_with(&record_of(&full, 2)));
    assert!(degrees(frame_normal(&out, 2), truth()) < 2.0);

    // The point not asked for keeps every column it had, bit for bit, where
    // the full run turned it. The readings column the write added for point
    // 2 holds no reading for it, as for any point a run does not rewrite.
    let mut kept = record_of(&out, 0);
    for observation in &mut kept.observations {
        let reading = observation.reading.take().expect("the column was added");
        assert!(reading.plain_bitmap_zncc.is_nan() && reading.cos_view_angle.is_nan());
    }
    kept.reading_options = None;
    assert_eq!(format!("{kept:?}"), format!("{:?}", record_of(&recon, 0)));
    assert!(degrees(frame_normal(&full, 0), truth()) < 2.0);
    assert!(degrees(frame_normal(&out, 0), truth()) > 20.0);
    assert_eq!(
        out.point_set
            .patch_u_halfvec_xyz
            .as_ref()
            .map(|a| a.row(0).to_vec()),
        recon
            .point_set
            .patch_u_halfvec_xyz
            .as_ref()
            .map(|a| a.row(0).to_vec())
    );
    assert_eq!(
        out.point_set
            .patch_v_halfvec_xyz
            .as_ref()
            .map(|a| a.row(0).to_vec()),
        recon
            .point_set
            .patch_v_halfvec_xyz
            .as_ref()
            .map(|a| a.row(0).to_vec())
    );
}

#[test]
fn an_empty_list_refines_nothing_and_returns_the_value_as_it_was() {
    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let options = RefineNormalsOptions {
        point_indexes: Some(Vec::new()),
        ..grown_plane()
    };
    let (out, report) = refine_normals(
        &recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &options,
        &Progress::none(),
    )
    .expect("the run refines");
    assert_eq!(report.not_asked(), 3, "{report:?}");
    assert_eq!(report.read(), 0, "{report:?}");
    assert_eq!(report.mean_agreement(), None);
    assert_eq!(
        out.content_xxh128().expect("hashes").content_xxh128,
        recon.content_xxh128().expect("hashes").content_xxh128
    );
}

// ---- The agreement -----------------------------------------------------------

#[test]
fn a_turned_point_reports_how_well_its_views_agree_at_the_plane() {
    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let (_, report) = refine_over(&scene, &recon);
    let mut agreements = Vec::new();
    for p in 0..3u32 {
        let RefineNormalsOutcome::Turned {
            by: NormalTurned::GrownPlane { agreement, .. },
            ..
        } = *outcome_of(&report, p)
        else {
            panic!("point {p} turned: {report:?}");
        };
        // The textured plane seen at its own plane: the views agree well.
        let agreement = agreement.expect("joined views have scores");
        assert!(
            agreement > 0.5 && agreement <= 1.0,
            "point {p}: {agreement}"
        );
        agreements.push(agreement);
    }
    let mean = agreements.iter().sum::<f64>() / 3.0;
    let reported = report.mean_agreement().expect("turned points' agreement");
    assert!((reported - mean).abs() < 1e-12);

    // No point turned on a flat wall, so there is no agreement to average.
    let wall = Scene::looking_at(&wide_centres(), WORLD, camera(), |_, _| 127.5);
    let (_, report) = refine_over(&wall, &tilted_value(&wall, &three_points(), 15.0));
    assert_eq!(report.none_joined(), 3, "{report:?}");
    assert_eq!(report.mean_agreement(), None);
}

// ---- The pairwise-flow normal as the step ------------------------------------

/// The run with the pairwise-flow normal at `options` as the step, over the
/// points of `list`.
fn refine_by_flow(
    scene: &Scene,
    recon: &SfmrReconstruction,
    options: &PairwiseFlowNormalOptions,
    list: &[u32],
) -> (SfmrReconstruction, RefineNormalsReport) {
    let options = RefineNormalsOptions {
        step: RefineNormalsStep::PairwiseFlow(options.clone()),
        point_indexes: Some(list.to_vec()),
    };
    refine_normals(
        recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &options,
        &Progress::none(),
    )
    .expect("the run refines")
}

/// With the pairwise-flow normal as the step, a point whose patch starts 25
/// degrees off the textured plane is turned onto it, its record the one the
/// bench's Pairwise Flow Normal and Commit write for the point alone, and
/// the report carries the step's radius and `σ` and none of the grown plane's
/// numbers. A setting the step does not take refuses the run.
#[test]
fn the_pairwise_flow_normal_as_the_step_turns_a_point_as_the_bench_does() {
    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let step = PairwiseFlowNormalOptions::default();
    let (out, report) = refine_by_flow(&scene, &recon, &step, &[0]);
    assert_eq!(report.read(), 1, "{report:?}");
    assert_eq!(report.turned(), 1, "{report:?}");
    assert_eq!(report.single_pair(), 0, "{report:?}");
    assert_eq!(report.low_confidence(), 0, "{report:?}");
    assert_eq!(report.mean_agreement(), None, "{report:?}");
    assert!(
        report.median_turn_deg().is_some_and(|t| t > 20.0),
        "{report:?}"
    );
    assert_eq!(out.point_set.keypoints_xy(), recon.point_set.keypoints_xy());
    let edited = EditedReconstruction::new(Arc::new(recon.clone()));
    let p = 0;
    let RefineNormalsOutcome::Turned {
        by:
            NormalTurned::PairwiseFlow {
                single_pair,
                chosen_radius,
                sigma_deg,
            },
        unchanged,
        ..
    } = *outcome_of(&report, p)
    else {
        panic!("point {p} turned by the pairwise-flow normal: {report:?}");
    };
    assert!(!single_pair && !unchanged, "point {p}");
    let chosen_radius = chosen_radius.expect("a turned point's radius");
    assert!(step.radii.contains(&chosen_radius), "point {p}");
    assert!(
        sigma_deg.is_some_and(|s| s > 0.0 && s <= step.max_sigma_deg),
        "point {p}"
    );
    let after = degrees(frame_normal(&out, p), truth());
    assert!(after < 2.0, "point {p}: {after}° off");
    assert_eq!(
        out.point_set.points[p as usize].position,
        recon.point_set.points[p as usize].position
    );

    let (bench, created) = create_track(&Bench::new(), &edited, p, &CreateTrackOptions::default())
        .expect("a live point");
    let track = bench.track(&created.label).expect("just put on");
    let (turned, _) = pairwise_flow_normal(
        track,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &step,
        &Progress::none(),
    )
    .expect("the step runs");
    let (committed, written) = commit(&edited, &turned).expect("the track commits");
    let bench_record = committed
        .point(written.point)
        .expect("the committed point")
        .to_record();
    assert!(
        record_of(&out, p).agrees_with(&bench_record),
        "point {p}: the run's record is not the bench's"
    );
    // Points 1 and 2 were not asked for.
    assert_eq!(report.not_asked(), 2, "{report:?}");

    let bad = PairwiseFlowNormalOptions {
        rounds: 0,
        ..PairwiseFlowNormalOptions::default()
    };
    let options = RefineNormalsOptions {
        step: RefineNormalsStep::PairwiseFlow(bad),
        point_indexes: None,
    };
    assert_eq!(
        refine_normals(
            &recon,
            &scene.views(),
            &RegionPool::for_kernel_call(),
            &options,
            &Progress::none()
        )
        .err(),
        Some(RefineNormalsError::BadOption(
            NormalError::BadPairwiseFlowOption("rounds".into())
        ))
    );
}

/// The pairwise-flow normal's two outcomes that leave a normal as it was are
/// reported as such and write nothing: on a flat wall each point is
/// undetermined, and on the textured plane, with the bar on the mean viewing
/// direction lowered under the plane's angle from it, unstable.
#[test]
fn an_undetermined_or_unstable_point_is_reported_and_keeps_its_columns() {
    let one_round = PairwiseFlowNormalOptions {
        rounds: 1,
        ..PairwiseFlowNormalOptions::default()
    };
    let wall = Scene::looking_at(&wide_centres(), WORLD, camera(), |_, _| 127.5);
    let flat = tilted_value(&wall, &three_points(), 15.0);
    let (out, report) = refine_by_flow(&wall, &flat, &one_round, &[0, 1]);
    assert_eq!(report.undetermined(), 2, "{report:?}");
    assert_eq!(report.turned(), 0, "{report:?}");

    let scene = plane_scene();
    let textured = tilted_value(&scene, &three_points(), 25.0);
    let far = PairwiseFlowNormalOptions {
        max_normal_from_mean_view_deg: 1.0,
        ..one_round
    };
    let (out_far, report_far) = refine_by_flow(&scene, &textured, &far, &[0, 1]);
    assert_eq!(report_far.unstable(), 2, "{report_far:?}");
    assert_eq!(report_far.turned(), 0, "{report_far:?}");

    for (before, after, report, why) in [
        (&flat, &out, &report, NormalLeftUnchanged::Undetermined),
        (
            &textured,
            &out_far,
            &report_far,
            NormalLeftUnchanged::Unstable,
        ),
    ] {
        for p in 0..2u32 {
            assert_eq!(
                outcome_of(report, p),
                &RefineNormalsOutcome::LeftUnchanged(why),
                "point {p}"
            );
            assert!(
                record_of(before, p).agrees_with(&record_of(after, p)),
                "point {p}"
            );
        }
        // Nothing was written, so no readings column was added.
        assert!(after.point_set.observation_readings.is_none());
    }
}

// ---- The masked-plane normal as the step -------------------------------------

/// The run with the masked-plane normal at `options` as the step, over the
/// points of `list`.
fn refine_by_mask(
    scene: &Scene,
    recon: &SfmrReconstruction,
    options: &crate::bench::MaskedPlaneNormalOptions,
    list: &[u32],
) -> (SfmrReconstruction, RefineNormalsReport) {
    let options = RefineNormalsOptions {
        step: RefineNormalsStep::MaskedPlane(Box::new(options.clone())),
        point_indexes: Some(list.to_vec()),
    };
    refine_normals(
        recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &options,
        &Progress::none(),
    )
    .expect("the run refines")
}

/// With the masked-plane normal as the step, a point whose patch starts 25
/// degrees off the textured plane is turned onto it by both stages. In a
/// value that holds no patch surface its record is the one the bench's
/// Masked Plane Normal and Commit write for the point alone, and the value
/// gains no surface; in one that holds patch surfaces it is turned to within
/// a degree of that normal (the run turns it to the normal of the surface it
/// measures, which on a plane is the masked fit's within its noise) and is
/// measured. A per-cell state in the options is not read: no point shares
/// another's cells. On the flat wall neither stage finds a plane, and the
/// point is left as it was.
#[test]
fn the_masked_plane_normal_as_the_step_turns_a_point_as_the_bench_does() {
    use crate::bench::{
        masked_plane_normal, MaskedPlaneCellClass, MaskedPlaneNormalOptions, MaskedPlaneState,
    };
    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    // A state laid for this half-extent that selects no cell: were the run to
    // pass it on, the first round would fit nothing and the masked fit would
    // end with too few cells.
    let edited = EditedReconstruction::new(Arc::new(recon.clone()));
    let track = track_of_point(&edited, 0, None).expect("a live point");
    let half = track
        .track()
        .and_then(|payload| payload.patch_frame.as_ref())
        .expect("a framed track")
        .squared()
        .half_extent[0];
    let carried = MaskedPlaneNormalOptions {
        warm_start: Some(MaskedPlaneState {
            reading: MaskedPlaneNormalOptions::default().reading(),
            half_extent: half,
            spacing: 6.0 * half / 48.0,
            side: 48,
            cells_per_side: 11,
            classes: vec![MaskedPlaneCellClass::Off; 121],
            heights: vec![0.0; 121],
            selected: vec![false; 121],
        }),
        ..MaskedPlaneNormalOptions::default()
    };
    {
        // The state does matter to this point's step when it is passed.
        let (_, passed) = masked_plane_normal(
            &track,
            &edited,
            &scene.views(),
            &RegionPool::for_kernel_call(),
            &carried,
            &Progress::none(),
        )
        .expect("the step runs");
        let NormalEstimate::MaskedPlane(fit) = &passed.estimate else {
            panic!("a masked-plane estimate");
        };
        assert_eq!(
            (&fit.warm_start, fit.outcome),
            (
                &crate::bench::MaskedPlaneWarmStart::Used,
                crate::bench::MaskedPlaneOutcome::TooFewCells
            ),
            "{fit}"
        );
    }
    let (out, report) = refine_by_mask(&scene, &recon, &carried, &[0]);
    assert_eq!((report.read(), report.turned()), (1, 1), "{report:?}");
    assert_eq!(report.grown_plane_only(), 0, "{report:?}");
    let p = 0;
    let RefineNormalsOutcome::Turned {
        by:
            NormalTurned::MaskedPlane {
                grown_plane_turned,
                outcome,
                member_cells,
                sigma_deg,
                ..
            },
        ..
    } = *outcome_of(&report, p)
    else {
        panic!("point {p} turned by the masked-plane normal: {report:?}");
    };
    assert!(grown_plane_turned && outcome.converged(), "{outcome:?}");
    assert!(member_cells >= 4 && sigma_deg.is_some_and(|s| s > 0.0 && s < 2.0));
    let after = degrees(frame_normal(&out, p), truth());
    assert!(after < 2.0, "point {p}: {after}° off");
    // A value with no patch surface measures none and gains none.
    assert!(
        matches!(
            outcome_of(&report, p),
            RefineNormalsOutcome::Turned {
                by: NormalTurned::MaskedPlane { surface: None, .. },
                ..
            }
        ),
        "{report:?}"
    );
    assert_eq!(report.measured_surfaces(), 0, "{report:?}");
    assert!(out.point_set.patch_surface().is_none());

    let (bench, created) = create_track(&Bench::new(), &edited, p, &CreateTrackOptions::default())
        .expect("a live point");
    let track = bench.track(&created.label).expect("just put on");
    let (turned, _) = masked_plane_normal(
        track,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &MaskedPlaneNormalOptions::default(),
        &Progress::none(),
    )
    .expect("the step runs");
    let (committed, written) = commit(&edited, &turned).expect("the track commits");
    let bench_record = committed
        .point(written.point)
        .expect("the committed point")
        .to_record();
    assert!(
        record_of(&out, p).agrees_with(&bench_record),
        "point {p}: the run's record is not the bench's"
    );

    // A value that holds patch surfaces: the point is measured, turned to
    // within a degree of the bench's normal.
    let surfaced = super::scene::with_unmeasured_surfaces(recon.clone(), BITMAP_R);
    let (out, report) = refine_by_mask(&scene, &surfaced, &carried, &[0]);
    assert_eq!(report.measured_surfaces(), 1, "{report:?}");
    let bench_normal = bench_record
        .patch_u_halfvec
        .zip(bench_record.patch_v_halfvec)
        .map(|(u, v)| {
            let u = Vector3::new(u[0] as f64, u[1] as f64, u[2] as f64);
            let v = Vector3::new(v[0] as f64, v[1] as f64, v[2] as f64);
            u.cross(&v)
        })
        .expect("a framed record");
    let apart = degrees(frame_normal(&out, p), bench_normal);
    assert!(apart < 1.0, "point {p}: {apart}° from the bench's normal");

    let wall = Scene::looking_at(&wide_centres(), WORLD, camera(), |_, _| 127.5);
    let flat = tilted_value(&wall, &three_points(), 15.0);
    let (out, report) = refine_by_mask(&wall, &flat, &MaskedPlaneNormalOptions::default(), &[0]);
    assert_eq!(
        outcome_of(&report, 0),
        &RefineNormalsOutcome::LeftUnchanged(NormalLeftUnchanged::NoMaskedFit),
        "{report:?}"
    );
    assert_eq!(report.no_masked_fit(), 1);
    assert!(record_of(&flat, 0).agrees_with(&record_of(&out, 0)));
}

/// A masked fit that ends with too few member cells measures no patch
/// surface: its plane is not one the cells were fitted to, so no surface is
/// read from it, and the patch is turned to the masked-plane normal's answer.
/// The fit is made to end so by a per-cell state: one that selects no cell
/// ends it before its first step, and one that selects every cell, with a
/// bar on a height's σ that no cell clears so that no later round has a
/// member, ends it after a step, holding the per-cell state a surface would
/// be read from.
#[test]
fn a_masked_fit_with_too_few_cells_measures_no_surface() {
    use crate::bench::{
        masked_plane_normal, MaskedPlaneCellClass, MaskedPlaneNormalOptions, MaskedPlaneOutcome,
        MaskedPlaneState, MaskedPlaneSurface,
    };
    use sfmtool_sfmr_format::PatchSurfaceStatus;
    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let plain = EditedReconstruction::new(Arc::new(recon.clone()));
    let edited = EditedReconstruction::new(Arc::new(
        recon.to_patch_surfaces(&Progress::none()).expect("framed"),
    ));
    let track = track_of_point(&edited, 0, None).expect("a live point");
    let half = track
        .track()
        .and_then(|payload| payload.patch_frame.as_ref())
        .expect("a framed track")
        .squared()
        .half_extent[0];
    let state = |selected: bool, max_height_sigma: f64| MaskedPlaneState {
        reading: MaskedPlaneNormalOptions {
            max_height_sigma,
            ..MaskedPlaneNormalOptions::default()
        }
        .reading(),
        half_extent: half,
        spacing: 6.0 * half / 48.0,
        side: 48,
        cells_per_side: 11,
        classes: vec![MaskedPlaneCellClass::Off; 121],
        heights: vec![0.0; 121],
        selected: vec![selected; 121],
    };
    let before_a_step = MaskedPlaneNormalOptions {
        warm_start: Some(state(false, 0.5)),
        ..MaskedPlaneNormalOptions::default()
    };
    let after_a_step = MaskedPlaneNormalOptions {
        warm_start: Some(state(true, 1e-12)),
        max_height_sigma: 1e-12,
        ..MaskedPlaneNormalOptions::default()
    };
    let views = scene.views();
    let pool = RegionPool::for_kernel_call();
    for (options, stepped) in [(before_a_step, false), (after_a_step, true)] {
        let (turned, report) =
            masked_plane_normal(&track, &edited, &views, &pool, &options, &Progress::none())
                .expect("the step runs");
        let NormalEstimate::MaskedPlane(fit) = &report.estimate else {
            panic!("a masked-plane estimate");
        };
        assert_eq!(fit.outcome, MaskedPlaneOutcome::TooFewCells, "{fit}");
        assert_eq!(fit.rounds > 0, stepped, "{fit}");
        assert_eq!(fit.state.is_some(), stepped, "{fit}");
        assert_eq!(fit.surface, Some(MaskedPlaneSurface::TooFewCells), "{fit}");
        let surface = turned
            .track()
            .and_then(|payload| payload.patch_surface.as_ref())
            .expect("the turned track carries a surface");
        assert_eq!(surface.status, PatchSurfaceStatus::Unmeasured);
        let (answer, _) =
            masked_plane_normal(&track, &plain, &views, &pool, &options, &Progress::none())
                .expect("the step runs");
        let normal = |t: &EditableTrack| {
            t.track()
                .and_then(|payload| payload.patch_frame.as_ref())
                .expect("a framed track")
                .normal()
        };
        assert_eq!(normal(&turned), normal(&answer));
    }
}

/// Whether the masked-plane normal turned a point is read from the rounds its
/// masked fit stepped, not from how it stopped: a fit that stepped and then
/// found too few member cells or lost its reference is a turn by the masked
/// fit, even where the Grown Plane stage turned nothing; one that stopped
/// before its first step is no turn without the Grown Plane stage, and a turn
/// by Grown Plane alone with it. The fits are a real run's report with its
/// ending replaced; the masked fit's own tests show such endings happen after
/// a step (`too_few_cells_after_a_step_keeps_where_the_step_left_the_plane`).
#[test]
fn a_masked_fit_is_a_turn_when_it_stepped_whatever_ended_it() {
    use crate::bench::refine_normals::masked_plane_turned;
    use crate::bench::{
        masked_plane_normal, MaskedPlaneFit, MaskedPlaneNormalOptions, MaskedPlaneSurface,
    };
    const NO_CELLS: Option<MaskedPlaneSurface> = Some(MaskedPlaneSurface::NoCellReading);
    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let edited = EditedReconstruction::new(Arc::new(recon));
    let track = track_of_point(&edited, 0, None).expect("a live point");
    let (_, report) = masked_plane_normal(
        &track,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &MaskedPlaneNormalOptions::default(),
        &Progress::none(),
    )
    .expect("the step runs");
    let NormalEstimate::MaskedPlane(fit) = &report.estimate else {
        panic!("a masked-plane estimate");
    };
    assert!(
        fit.rounds > 0 && fit.grown_plane.as_ref().is_some_and(|g| g.turned()),
        "{fit}"
    );
    let ended = |outcome, rounds, grown_plane| MaskedPlaneFit {
        outcome,
        rounds,
        grown_plane,
        ..(**fit).clone()
    };
    let grown = fit.grown_plane.clone();
    for outcome in [
        MaskedPlaneOutcome::TooFewCells,
        MaskedPlaneOutcome::NoReference,
    ] {
        // Stepped twice, then stopped: the masked fit's turn.
        assert_eq!(
            masked_plane_turned(&ended(outcome, 2, None), NO_CELLS),
            Ok(NormalTurned::MaskedPlane {
                grown_plane_turned: false,
                outcome,
                masked_rounds: 2,
                member_cells: fit.member_cells,
                sigma_deg: fit.sigma_weak_deg,
                surface: NO_CELLS,
                read_by_colour: fit.read_by_colour,
            })
        );
        // Stopped before a step, with nothing from Grown Plane: no turn.
        assert_eq!(
            masked_plane_turned(&ended(outcome, 0, None), NO_CELLS),
            Err(NormalLeftUnchanged::NoMaskedFit)
        );
        // Stopped before a step after Grown Plane turned it: Grown Plane's.
        let by = masked_plane_turned(&ended(outcome, 0, grown.clone()), NO_CELLS);
        assert!(
            matches!(
                by,
                Ok(NormalTurned::MaskedPlane {
                    grown_plane_turned: true,
                    masked_rounds: 0,
                    ..
                })
            ),
            "{by:?}"
        );
    }
    // The count of turns by Grown Plane alone reads the same rounds.
    let turned = |by| RefinedNormal {
        index: 0,
        outcome: RefineNormalsOutcome::Turned {
            turn_deg: 1.0,
            unchanged: false,
            by,
        },
        surface_discarded: false,
    };
    let report = RefineNormalsReport {
        points: [
            ended(MaskedPlaneOutcome::TooFewCells, 2, grown.clone()),
            ended(MaskedPlaneOutcome::TooFewCells, 0, grown.clone()),
        ]
        .iter()
        .map(|f| turned(masked_plane_turned(f, NO_CELLS).expect("a turn")))
        .collect(),
        colour_test: None,
    };
    assert_eq!(report.grown_plane_only(), 1);
}

/// With the masked-plane normal as the step, in a value that holds patch
/// surfaces, a point at infinity is skipped and keeps its default rows,
/// every code 0 as the format requires of a point at infinity, while the
/// finite points it turns are measured; and a run cancelled part way writes
/// nothing.
#[test]
fn the_masked_plane_normal_skips_a_point_at_infinity_and_stops_when_cancelled() {
    use crate::bench::MaskedPlaneNormalOptions;
    use sfmtool_sfmr_format::PatchSurfaceStatus;
    let scene = plane_scene();
    let mut recon = tilted_value(&scene, &three_points(), 25.0);
    to_infinity(&mut recon, 2);
    let recon = super::scene::with_unmeasured_surfaces(recon, BITMAP_R);
    let (out, report) = refine_by_mask(
        &scene,
        &recon,
        &MaskedPlaneNormalOptions::default(),
        &[0, 1, 2],
    );
    assert_eq!(outcome_of(&report, 2), &RefineNormalsOutcome::AtInfinity);
    assert_eq!(report.measured_surfaces(), 2, "{report:?}");
    out.point_set
        .validate_patch_surface()
        .expect("the surface keeps the format's rules");
    let surface = out.point_set.patch_surface().expect("a patch surface");
    assert_eq!(surface.resolution, BITMAP_R);
    for p in 0..2 {
        assert_eq!(surface.status_of(p), Some(PatchSurfaceStatus::Measured));
    }
    assert_eq!(surface.status_of(2), Some(PatchSurfaceStatus::Unmeasured));
    assert!(surface
        .height_codes_y_x
        .index_axis(ndarray::Axis(0), 2)
        .iter()
        .all(|&c| c == 0));
    assert!(record_of(&recon, 2).point.position.coords.relative_eq(
        &record_of(&out, 2).point.position.coords,
        0.0,
        0.0
    ));

    // Part way: on one thread the first point counted asks the run to stop.
    let stop = AtomicBool::new(false);
    let sink = |event: Event<'_>| {
        if let Event::Count { .. } = event {
            stop.store(true, Ordering::Relaxed);
        }
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool");
    let refused = pool
        .install(|| {
            refine_normals(
                &recon,
                &scene.views(),
                &RegionPool::for_kernel_call(),
                &RefineNormalsOptions {
                    step: RefineNormalsStep::MaskedPlane(Box::default()),
                    point_indexes: None,
                },
                &Progress::to(&sink).cancelled_by(&stop),
            )
        })
        .err()
        .expect("cancelled part way");
    assert_eq!(refused, RefineNormalsError::Cancelled);
}

/// Converting to patch surfaces, measuring them with the masked-plane normal
/// and dropping them leaves each measured point's bitmap and readings those of
/// its flat square: equal to a direct flat render and read of the same frames,
/// with no texel without colour that the flat render has colour at, while the
/// surface's render before the drop had some. Without photographs the drop
/// drops the bitmap column, keeps the references and clears the measured
/// points' readings.
#[test]
fn dropping_measured_surfaces_renders_and_reads_their_points_on_the_flat_square() {
    use crate::bench::MaskedPlaneNormalOptions;
    use crate::patch::cloud::PatchCloud;
    use crate::patch::keypoint_subpixel::KeypointSubpixelParams;
    use crate::patch::normal_refine::ProjectedImage;
    use crate::patch::observation_reading::{read_cloud_observations, sampler_of_options};
    use crate::patch::stored_bitmap::{render_patch_cloud_bitmaps, UnreferencedPoints};
    use crate::reconstruction::DroppedSurfaces;

    let scene = plane_scene();
    let mut recon = tilted_value(&scene, &three_points(), 25.0);
    // Each point's first observation as its reference, so its bitmap is a
    // render of it, through the surface once it is measured.
    recon.point_set.reference_observations = Some(vec![0; 3]);
    let recon = recon.to_patch_surfaces(&Progress::none()).expect("framed");
    let (out, report) = refine_by_mask(
        &scene,
        &recon,
        &MaskedPlaneNormalOptions::default(),
        &[0, 1, 2],
    );
    assert_eq!(report.measured_surfaces(), 3, "{report:?}");
    let options = out
        .point_set
        .observation_readings
        .as_ref()
        .expect("read")
        .options;
    // The plane is flat and seen whole, so the fit excludes no texel. Point
    // 0's surface is given a field that excludes a corner and that no view
    // sees along one edge, and its bitmap and readings follow it as a run's
    // would, so its render through the surface has texels without colour.
    let r = BITMAP_R;
    let codes: Vec<i8> = (0..r * r)
        .map(|i| {
            if i % r < 2 && i / r < 2 {
                sfmtool_sfmr_format::PATCH_HEIGHT_EXCLUDED
            } else {
                4
            }
        })
        .collect();
    let bits: Vec<bool> = (0..r * r)
        .map(|i| i % r != r - 1 && !(i % r < 2 && i / r < 2))
        .collect();
    let images: Vec<u32> = (0..scene.len() as u32).collect();
    let mut out = out;
    let frame = out.point_set.stored_patch_frame(0).expect("framed");
    let packed = sfmtool_sfmr_format::pack_visibility_bits(&bits);
    crate::bench::refine_normals::write_surfaces(
        &mut out.point_set,
        vec![(
            0,
            crate::bench::TrackPatchSurface::measured(
                frame,
                r,
                codes,
                images.iter().map(|&i| (i, packed.clone())).collect(),
            ),
        )],
    );
    out.point_set.validate_patch_surface().expect("valid");
    crate::patch::observation_reading::follow_measured_surfaces(
        &mut out,
        &[0],
        &scene.views(),
        &RegionPool::for_kernel_call(),
        sampler_of_options(&options),
        &Progress::none(),
    )
    .expect("rendered");
    let alpha_zero = |recon: &SfmrReconstruction| {
        let bitmaps = recon
            .point_set
            .patch_bitmaps_y_x_rgba
            .as_deref()
            .expect("bitmaps");
        bitmaps
            .index_axis(ndarray::Axis(3), 3)
            .iter()
            .filter(|&&a| a == 0)
            .count()
    };

    let views = scene.views();
    let pool = RegionPool::for_kernel_call();
    let (dropped, how) = out
        .drop_patch_surfaces(Some(&views), &pool, &Progress::none())
        .expect("a value with patch surfaces");
    assert_eq!(how, DroppedSurfaces::RenderedAgain);
    assert!(dropped.point_set.patch_surface().is_none());

    // The flat render and read of the same frames, made directly.
    let mut flat = out.clone();
    flat.point_set.patch_surface = None;
    let cloud = PatchCloud::from_stored_patch_frames(&flat)
        .unwrap()
        .expect("framed");
    let wrapped: Vec<Option<ProjectedImage<'_>>> = views.iter().copied().map(Some).collect();
    let sampler = sampler_of_options(&options);
    let rendered = render_patch_cloud_bitmaps(
        &cloud,
        &flat,
        &wrapped,
        &pool,
        &KeypointSubpixelParams {
            resolution: BITMAP_R as u32,
            sampler,
            ..Default::default()
        },
        UnreferencedPoints::Skip,
        &Progress::none(),
    )
    .expect("rendered");
    flat.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(rendered.bitmaps));
    // The scores are read against the stored bitmap, so the flat one first.
    let read = read_cloud_observations(
        &cloud,
        &flat,
        &wrapped,
        &pool,
        options.resolution as usize,
        sampler,
        &Progress::none(),
    )
    .expect("read");
    assert_eq!(read.options, options);
    assert_eq!(
        dropped.point_set.patch_bitmaps_y_x_rgba,
        flat.point_set.patch_bitmaps_y_x_rgba
    );
    assert_eq!(
        dropped
            .point_set
            .observation_readings
            .as_ref()
            .expect("kept")
            .rows,
        read.rows
    );
    assert_eq!(alpha_zero(&dropped), alpha_zero(&flat));
    assert!(
        alpha_zero(&out) > alpha_zero(&flat),
        "the surface's render had texels without colour that the flat one has not"
    );

    // Without photographs: the bitmaps go, the references stay, and the
    // measured points' readings are cleared.
    let (cleared, how) = out
        .drop_patch_surfaces(None, &pool, &Progress::none())
        .expect("a value with patch surfaces");
    assert_eq!(how, DroppedSurfaces::Cleared);
    assert!(cleared.point_set.patch_bitmaps_y_x_rgba.is_none());
    assert_eq!(
        cleared.point_set.reference_observations,
        out.point_set.reference_observations
    );
    assert!(cleared
        .point_set
        .observation_readings
        .as_ref()
        .expect("kept")
        .rows
        .iter()
        .all(|row| *row == crate::reconstruction::ObservationReading::NOT_MEASURED));
}

/// The surfaces a run writes: a point measured holds its rows and the status
/// measured, and a point the step turned and measured none of is unmeasured
/// with the default rows, whatever it held; a point not written keeps its
/// rows. A value with no patch surface is left without one.
#[test]
fn a_measured_point_holds_its_rows_and_one_measured_with_none_is_unmeasured() {
    use crate::bench::refine_normals::write_surfaces;
    use crate::bench::TrackPatchSurface;
    use crate::reconstruction::data::test_support::{
        default_rows, surface_rows, surface_status, with_test_patch_surface,
    };
    use sfmtool_sfmr_format::{pack_visibility_bits, PatchSurfaceStatus, PATCH_HEIGHT_EXCLUDED};
    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let r = BITMAP_R;
    // A field of 3s with one excluded texel off the centre, every image
    // seeing every included texel but texel 1.
    let mut codes = vec![3i8; r * r];
    codes[0] = PATCH_HEIGHT_EXCLUDED;
    let bits: Vec<bool> = (0..r * r).map(|i| i > 1).collect();
    let images: Vec<u32> = (0..scene.len() as u32).collect();
    let frame = |p: usize| recon.point_set.stored_patch_frame(p).expect("framed");
    let rows = TrackPatchSurface::measured(
        frame(1),
        r,
        codes.clone(),
        images
            .iter()
            .map(|&i| (i, pack_visibility_bits(&bits)))
            .collect(),
    );

    let mut measured = recon.clone();
    with_test_patch_surface(&mut measured, r);
    let before = measured.point_set.clone();
    assert_eq!(
        surface_status(&before, 0),
        PatchSurfaceStatus::Measured,
        "the fixture's point 0 is measured"
    );
    write_surfaces(
        &mut measured.point_set,
        vec![
            (0, TrackPatchSurface::unmeasured(frame(0), r)),
            (1, rows.clone()),
        ],
    );
    let set = &measured.point_set;
    set.validate_patch_surface().expect("valid");
    assert_eq!(surface_status(set, 0), PatchSurfaceStatus::Unmeasured);
    assert_eq!(surface_rows(set, 0), default_rows(set, 0));
    assert_eq!(surface_status(set, 1), PatchSurfaceStatus::Measured);
    let (heights, observed) = surface_rows(set, 1);
    assert_eq!(heights, codes);
    assert!(observed
        .iter()
        .all(|row| *row == pack_visibility_bits(&bits)));
    assert_eq!(surface_rows(set, 2), surface_rows(&before, 2));
    assert_eq!(surface_status(set, 2), surface_status(&before, 2));

    // No surface: none is made.
    let mut none = recon.clone();
    assert!(none.point_set.patch_surface().is_none());
    write_surfaces(
        &mut none.point_set,
        vec![(1, rows), (2, TrackPatchSurface::unmeasured(frame(2), r))],
    );
    assert!(none.point_set.patch_surface().is_none());
}

// ---- The bitmap is the render of the stored frame -----------------------------

/// The turned frame is stored as `f32` half-vectors, so dropping and adding
/// the bitmaps gives back the run's only where the run renders through the
/// frame as stored. Three points rarely put a sample on an 8-bit boundary;
/// `stored_bitmap.rs` holds the grid that does.
#[test]
fn each_turned_bitmap_is_the_render_of_the_frame_the_value_stores() {
    use crate::patch::cloud::PatchCloud;
    use crate::patch::normal_refine::ProjectedImage;
    use crate::patch::stored_bitmap::{render_patch_cloud_bitmaps, UnreferencedPoints};

    let scene = plane_scene();
    let recon = tilted_value(&scene, &three_points(), 25.0);
    let views = scene.views();
    let (out, report) = refine_over(&scene, &recon);
    assert_eq!(report.turned(), 3, "{report:?}");
    let cloud = PatchCloud::from_stored_patch_frames(&out)
        .unwrap()
        .expect("framed");
    let wrapped: Vec<Option<ProjectedImage<'_>>> = views.iter().copied().map(Some).collect();
    let params = crate::patch::keypoint_subpixel::KeypointSubpixelParams {
        resolution: BITMAP_R as u32,
        ..GrownPlaneNormalOptions::default().fit.refine.clone()
    };
    let again = render_patch_cloud_bitmaps(
        &cloud,
        &out,
        &wrapped,
        crate::camera::sampler::test_pool(),
        &params,
        UnreferencedPoints::Pick,
        &Progress::none(),
    )
    .expect("not cancelled");
    assert_eq!(
        Some(&again.bitmaps),
        out.point_set.patch_bitmaps_y_x_rgba.as_deref(),
        "dropping and adding the bitmaps gives back the run's"
    );
}

/// Point 0 of `recon` keeping only its first observation of the `n` images,
/// so the step refuses it.
fn with_one_observation(mut recon: SfmrReconstruction, n: usize) -> SfmrReconstruction {
    let keep: Vec<usize> = (0..recon.point_set.tracks.len())
        .filter(|&row| row == 0 || row >= n)
        .collect();
    let set = &mut recon.point_set;
    set.tracks = keep.iter().map(|&row| set.tracks[row]).collect();
    let Some(keypoints_xy) = set.keypoints_xy.as_mut() else {
        panic!("embedded_patches");
    };
    *keypoints_xy = keypoints_xy.select(ndarray::Axis(0), &keep);
    set.observation_counts[0] = 1;
    set.observation_confidence = Some(vec![200; keep.len()]);
    recon.rebuild_derived_fields();
    recon
}

/// The bitmaps a writer renders for `recon`'s points from their stored
/// references, and the readings it takes against them, under the options of
/// `recon`'s readings column.
fn fresh_render_and_read(
    scene: &Scene,
    recon: &SfmrReconstruction,
) -> (
    ndarray::Array4<u8>,
    Vec<crate::reconstruction::ObservationReading>,
) {
    use crate::patch::cloud::PatchCloud;
    use crate::patch::observation_reading::{read_cloud_observations, sampler_of_options};
    use crate::patch::stored_bitmap::{render_patch_cloud_bitmaps, UnreferencedPoints};
    let views = scene.views();
    let wrapped: Vec<_> = views.iter().copied().map(Some).collect();
    let cloud = PatchCloud::from_stored_patch_frames(recon)
        .unwrap()
        .expect("framed");
    let options = recon
        .point_set
        .observation_readings
        .as_ref()
        .expect("read")
        .options;
    let sampler = sampler_of_options(&options);
    let pool = RegionPool::for_kernel_call();
    let rendered = render_patch_cloud_bitmaps(
        &cloud,
        recon,
        &wrapped,
        &pool,
        &crate::patch::keypoint_subpixel::KeypointSubpixelParams {
            resolution: BITMAP_R as u32,
            sampler,
            ..Default::default()
        },
        UnreferencedPoints::Skip,
        &Progress::none(),
    )
    .expect("rendered");
    let mut with_bitmaps = recon.clone();
    with_bitmaps.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(rendered.bitmaps.clone()));
    let read = read_cloud_observations(
        &cloud,
        &with_bitmaps,
        &wrapped,
        &pool,
        options.resolution as usize,
        sampler,
        &Progress::none(),
    )
    .expect("read");
    (rendered.bitmaps, read.rows)
}

/// Assert that point `p` of `out` is unmeasured with its default rows, and
/// that its bitmap and readings are those a writer renders and reads on its
/// flat square.
fn assert_flat_square(scene: &Scene, out: &SfmrReconstruction, p: usize) {
    use crate::reconstruction::data::test_support::{default_rows, surface_rows, surface_status};
    use sfmtool_sfmr_format::PatchSurfaceStatus;
    let set = &out.point_set;
    set.validate_patch_surface().expect("valid");
    assert_eq!(
        surface_status(set, p),
        PatchSurfaceStatus::Unmeasured,
        "point {p}"
    );
    assert_eq!(surface_rows(set, p), default_rows(set, p), "point {p}");
    let (bitmaps, readings) = fresh_render_and_read(scene, out);
    let stored = set.patch_bitmaps_y_x_rgba.as_deref().expect("bitmaps");
    assert_eq!(
        stored.index_axis(ndarray::Axis(0), p),
        bitmaps.index_axis(ndarray::Axis(0), p),
        "point {p}: the bitmap"
    );
    let run = set.observation_offsets[p]..set.observation_offsets[p + 1];
    assert_eq!(
        set.observation_readings.as_ref().expect("read").rows[run.clone()],
        readings[run],
        "point {p}: the readings"
    );
}

/// A step that measures no surface discards a measured point's surface
/// wherever it answers: a measured point the grown plane normal turns is
/// written unmeasured, with the default rows and the bitmap and readings a
/// writer gives its flat square, and is reported; an unmeasured point stays
/// unmeasured, and a measured point the step refuses keeps its rows and
/// every other column.
#[test]
fn a_turned_measured_point_is_left_unmeasured_on_its_flat_square() {
    use crate::reconstruction::data::test_support::{
        surface_rows, surface_status, with_test_patch_surface,
    };
    use sfmtool_sfmr_format::PatchSurfaceStatus;
    let scene = plane_scene();
    let mut recon = with_one_observation(tilted_value(&scene, &three_points(), 25.0), scene.len());
    recon.point_set.reference_observations = Some(vec![0; 3]);
    with_test_patch_surface(&mut recon, BITMAP_R);
    for p in 0..2 {
        assert_eq!(
            surface_status(&recon.point_set, p),
            PatchSurfaceStatus::Measured
        );
    }
    let (out, report) = refine_over(&scene, &recon);
    assert_eq!(
        outcome_of(&report, 0),
        &RefineNormalsOutcome::NotRefined(NormalError::TooFewObservations(1))
    );
    assert_eq!(report.turned(), 2, "{report:?}");
    assert_eq!(report.discarded_surfaces(), 1, "{report:?}");
    let discarded: Vec<bool> = report.points.iter().map(|p| p.surface_discarded).collect();
    assert_eq!(discarded, [false, true, false]);

    // The refused point keeps its measured rows and its record.
    assert_eq!(
        surface_status(&out.point_set, 0),
        PatchSurfaceStatus::Measured
    );
    assert_eq!(
        surface_rows(&out.point_set, 0),
        surface_rows(&recon.point_set, 0)
    );
    assert!(record_of(&recon, 0).agrees_with(&record_of(&out, 0)));
    // The measured point turned is unmeasured on its flat square, and the
    // unmeasured one stays unmeasured.
    assert!(degrees(frame_normal(&out, 1), truth()) < 2.0);
    assert_flat_square(&scene, &out, 1);
    assert_eq!(
        surface_status(&out.point_set, 2),
        PatchSurfaceStatus::Unmeasured
    );

    // The pairwise-flow normal, the run's other step that measures no
    // surface, does the same.
    let (out, report) = refine_by_flow(&scene, &recon, &PairwiseFlowNormalOptions::default(), &[1]);
    assert_eq!(report.turned(), 1, "{report:?}");
    assert_eq!(report.discarded_surfaces(), 1, "{report:?}");
    assert_flat_square(&scene, &out, 1);
}

/// A step that answers and leaves the normal as it was still discards a
/// measured point's surface: on the flat wall the grown plane normal turns
/// nothing, and each measured point is written unmeasured in the frame it
/// had, with its keypoints, the default rows and its flat square's bitmap
/// and readings, while the unmeasured point keeps every column it had. The
/// bench's step answers the same way.
#[test]
fn a_measured_point_whose_normal_is_left_unchanged_is_left_unmeasured() {
    use crate::reconstruction::data::test_support::with_test_patch_surface;
    let scene = Scene::looking_at(&wide_centres(), WORLD, camera(), |_, _| 127.5);
    let mut recon = tilted_value(&scene, &three_points(), 15.0);
    recon.point_set.reference_observations = Some(vec![0; 3]);
    with_test_patch_surface(&mut recon, BITMAP_R);
    let (out, report) = refine_over(&scene, &recon);
    assert_eq!(report.turned(), 0, "{report:?}");
    assert_eq!(report.none_joined(), 3, "{report:?}");
    assert_eq!(report.discarded_surfaces(), 2, "{report:?}");
    assert_eq!(out.point_set.keypoints_xy(), recon.point_set.keypoints_xy());
    for p in 0..2 {
        assert_eq!(
            out.point_set.stored_patch_frame(p),
            recon.point_set.stored_patch_frame(p),
            "point {p}: the frame is kept"
        );
        assert_flat_square(&scene, &out, p);
    }
    assert!(record_of(&recon, 2).agrees_with(&record_of(&out, 2)));

    let edited = EditedReconstruction::new(Arc::new(recon));
    let track = track_of_point(&edited, 0, None).expect("a live point");
    let (turned, step) = grown_plane_normal(
        &track,
        &edited,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &GrownPlaneNormalOptions::default(),
        &Progress::none(),
    )
    .expect("the step answers");
    let NormalEstimate::GrownPlane(sequence) = &step.estimate else {
        panic!("a grown-plane estimate");
    };
    assert_eq!(sequence.outcome, GrownPlaneOutcome::NoneJoined);
    assert!(step.surface_discarded, "{step}");
    let carried = turned
        .track()
        .and_then(|p| p.patch_surface_in_frame())
        .expect("a surface");
    assert_eq!(
        carried.status,
        sfmtool_sfmr_format::PatchSurfaceStatus::Unmeasured
    );
}

/// A value whose every point is unmeasured is refined as one that holds no
/// patch surface: the same report, frames, bitmaps, colours, keypoints and
/// readings, with no surface discarded and every point still unmeasured.
#[test]
fn unmeasured_points_are_refined_as_points_with_no_surface() {
    use crate::reconstruction::data::test_support::{default_rows, surface_rows};
    let scene = plane_scene();
    let plain = tilted_value(&scene, &three_points(), 25.0);
    let surfaced = super::scene::with_unmeasured_surfaces(plain.clone(), BITMAP_R);
    let (a, report_a) = refine_over(&scene, &plain);
    let (b, report_b) = refine_over(&scene, &surfaced);
    assert_eq!(report_a, report_b);
    assert_eq!(report_b.discarded_surfaces(), 0);
    assert_eq!(report_b.turned(), 3, "{report_b:?}");
    let (a, b) = (&a.point_set, &b.point_set);
    assert_eq!(a.patch_u_halfvec_xyz, b.patch_u_halfvec_xyz);
    assert_eq!(a.patch_v_halfvec_xyz, b.patch_v_halfvec_xyz);
    assert_eq!(a.patch_bitmaps_y_x_rgba, b.patch_bitmaps_y_x_rgba);
    assert_eq!(a.keypoints_xy(), b.keypoints_xy());
    assert_eq!(a.reference_observations, b.reference_observations);
    for p in 0..3 {
        assert_eq!(a.points[p].color, b.points[p].color);
        assert_eq!(surface_rows(b, p), default_rows(b, p));
    }
    assert_eq!(
        a.observation_readings.as_ref().expect("read").rows,
        b.observation_readings.as_ref().expect("read").rows
    );
}
