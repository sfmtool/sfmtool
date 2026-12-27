// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! *Create Track Here* as a pair of versions: what a run that builds a track
//! leaves on the bench and in the reconstruction, what one that is refused
//! leaves (nothing), and when the gesture is greyed.
//!
//! The fixture is the capture core's track-at-pixel tests are decided against
//! (`sfmtool-core`'s `bench/tests/scene.rs`), rebuilt here because that one is
//! private to core's test build: pinhole cameras looking down world `+z` at a
//! textured plane, with a grid of points on the plane that every camera sees at
//! its exact projection. The grid's middle point is left out, and the query is
//! made where it would be, which is where core's own tests hold a point out.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use nalgebra::{Point3, Quaternion, UnitQuaternion, Vector3};
use ndarray::{Array2, Array4};
use sfmtool_core::camera::image::ImageU8;
use sfmtool_core::camera::{CameraIntrinsics, CameraModel};
use sfmtool_core::patch::cloud::OrientedPatch;
use sfmtool_core::progress::{Event, Progress};
use sfmtool_core::{ObservationSource, Point3D, SfmrImage, SfmrReconstruction, TrackObservation};

use super::{CreatedTrack, NOT_EMBEDDED_PATCHES, NOT_POSED};
use crate::action_log::Kind;
use crate::background::{Finished, Job, Operation};
use crate::progress::Detail;
use crate::scene::{ImageRef, ReconId, SceneNode};
use crate::state::AppState;

// ── The plane capture ───────────────────────────────────────────────────

const IMG_W: u32 = 128;
const IMG_H: u32 = 128;
const FOCAL: f64 = 160.0;
const PLANE_Z: f64 = 4.0;
const HALF_EXTENT: f64 = 0.12;
/// The camera centres, in world space: core's three.
const CENTERS: [[f64; 3]; 3] = [[-0.5, -0.3, 0.0], [0.45, 0.25, 0.0], [0.1, -0.55, 0.0]];
/// The point the query is made at: the middle of the grid, which the
/// reconstruction does not hold.
const HELD_OUT: Point3<f64> = Point3::new(0.0, 0.0, PLANE_Z);

fn pinhole() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: FOCAL,
            focal_length_y: FOCAL,
            principal_point_x: f64::from(IMG_W) / 2.0,
            principal_point_y: f64::from(IMG_H) / 2.0,
        },
        width: IMG_W,
        height: IMG_H,
        rolling_shutter: None,
    }
}

/// The plane's texture, in scene units: three sinusoids at different periods
/// and directions, so every patch of it registers in two dimensions. On a
/// plane at `depth` the periods grow with it, so each photograph shows the
/// same pattern whatever the depth.
fn texture(x: f64, y: f64, depth: f64) -> f64 {
    let s = PLANE_Z / depth;
    127.5
        + 55.0 * (x * 17.0 * s).sin()
        + 45.0 * (y * 23.0 * s).cos()
        + 25.0 * ((x + y) * 31.0 * s).sin()
}

/// What a pinhole at `center` looking down world `+z` sees of the plane
/// `z = depth`.
fn photograph_at(center: [f64; 3], depth: f64) -> ImageU8 {
    let (cx, cy) = (f64::from(IMG_W) / 2.0, f64::from(IMG_H) / 2.0);
    let mut data = Vec::with_capacity((IMG_W * IMG_H) as usize);
    for row in 0..IMG_H {
        for col in 0..IMG_W {
            let dx = (f64::from(col) + 0.5 - cx) / FOCAL;
            let dy = (f64::from(row) + 0.5 - cy) / FOCAL;
            let lambda = depth - center[2];
            let x = center[0] + lambda * dx;
            let y = center[1] + lambda * dy;
            data.push(texture(x, y, depth).clamp(0.0, 255.0).round() as u8);
        }
    }
    ImageU8::new(IMG_W, IMG_H, 1, data).unwrap()
}

/// The image row of a camera at `center`: a half-turn about `x`, which puts
/// the camera's `-z` axis along world `+z`.
fn image_row(i: usize) -> SfmrImage {
    let center = CENTERS[i];
    SfmrImage {
        name: format!("image_{i}.jpg"),
        camera_index: 0,
        quaternion_wxyz: UnitQuaternion::from_quaternion(Quaternion::new(0.0, 1.0, 0.0, 0.0)),
        translation_xyz: Vector3::new(-center[0], center[1], center[2]),
        intrinsic_adjustment: Default::default(),
        readings: None,
    }
}

/// Where `world` lands in image `i`, in source-image px.
pub(crate) fn project(i: usize, world: Point3<f64>) -> [f64; 2] {
    let row = image_row(i);
    let cam = row.quaternion_wxyz.to_rotation_matrix() * world.coords + row.translation_xyz;
    let (u, v) = pinhole()
        .ray_to_pixel([cam.x, cam.y, cam.z])
        .expect("every camera of the plane capture sees every point on it");
    [u, v]
}

/// Where the held-out point would be seen in image 0: a pixel on the textured
/// plane with neighbours all around it.
pub(crate) fn textured_pixel() -> [f64; 2] {
    project(0, HELD_OUT)
}

/// A pixel of image 0 more than every member's neighbourhood radius from every
/// point's projection, so no member finds anything to build from.
pub(crate) fn lonely_pixel() -> [f64; 2] {
    [2.0, 125.0]
}

/// The grid: five by five points on the plane 0.3 apart, less the middle one.
fn grid() -> Vec<Point3<f64>> {
    (-2..=2)
        .flat_map(|j| {
            (-2..=2).map(move |i| Point3::new(0.3 * f64::from(i), 0.3 * f64::from(j), PLANE_Z))
        })
        .filter(|p| *p != HELD_OUT)
        .collect()
}

/// An `embedded_patches` reconstruction of the plane capture: every grid
/// point observed by every image at its exact projection, standing on a patch
/// that faces the cameras.
pub(crate) fn plane_recon() -> SfmrReconstruction {
    plane_recon_with(&grid(), PLANE_Z)
}

/// The capture's reconstruction holding `points`, on a plane at `depth`: every
/// point observed by every image at its exact projection, standing on a patch
/// that faces the cameras and grows with the depth.
fn plane_recon_with(points: &[Point3<f64>], depth: f64) -> SfmrReconstruction {
    let half_extent = HALF_EXTENT * depth / PLANE_Z;
    let n = CENTERS.len();
    let mut recon = SfmrReconstruction::demo(1);
    recon.image_set.cameras = vec![pinhole()];
    recon.image_set.images = (0..n).map(image_row).collect();
    let stats_row = recon.image_set.depth_statistics.images[0].clone();
    recon.image_set.depth_statistics.images.resize(n, stats_row);
    let histogram_row = recon.image_set.depth_histogram_counts[0].clone();
    recon
        .image_set
        .depth_histogram_counts
        .resize(n, histogram_row);

    let set = &mut recon.point_set;
    set.points = points
        .iter()
        .map(|&position| Point3D {
            position,
            w: 1.0,
            color: [120, 130, 140],
            rms_reprojection_error: 0.5,
            normal: Vector3::new(0.0, 0.0, -1.0),
        })
        .collect();
    set.tracks = (0..points.len() as u32)
        .flat_map(|point_index| {
            (0..n as u32).map(move |image_index| TrackObservation {
                image_index,
                point_index,
            })
        })
        .collect();
    set.observation_counts = vec![n as u32; points.len()];
    let mut keypoints = Array2::<f32>::zeros((set.tracks.len(), 2));
    for (row, obs) in set.tracks.iter().enumerate() {
        let p = project(obs.image_index as usize, points[obs.point_index as usize]);
        keypoints[[row, 0]] = p[0] as f32;
        keypoints[[row, 1]] = p[1] as f32;
    }
    set.keypoints_xy = Some(keypoints);
    set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; n],
    };
    let mut u = Array2::<f32>::zeros((points.len(), 3));
    let mut v = Array2::<f32>::zeros((points.len(), 3));
    for (p, &center) in points.iter().enumerate() {
        let patch = OrientedPatch::from_center_normal(
            center,
            Vector3::new(0.0, 0.0, -1.0),
            Vector3::new(0.0, 1.0, 0.0),
            [half_extent, half_extent],
        );
        for c in 0..3 {
            u[[p, c]] = (patch.u_axis[c] * half_extent) as f32;
            v[[p, c]] = (patch.v_axis[c] * half_extent) as f32;
        }
    }
    set.patch_u_halfvec_xyz = Some(u);
    set.patch_v_halfvec_xyz = Some(v);
    // A bitmap per point, as a file with patches carries, so the commit the
    // run ends in needs the track to bring one.
    set.patch_bitmaps_y_x_rgba = Some(Arc::new(Array4::zeros((points.len(), 8, 8, 4))));
    recon.metadata.feature_source = "embedded_patches".to_string();
    recon.rebuild_derived_fields();
    recon
}

/// Put the capture's photographs in the viewer's photograph cache, so the
/// run finds them without a file on disk.
pub(crate) fn cache_photographs(state: &mut AppState, id: ReconId) {
    cache_photographs_at(state, id, PLANE_Z);
}

/// [`cache_photographs`] of the plane at `depth`.
fn cache_photographs_at(state: &mut AppState, id: ReconId, depth: f64) {
    for (i, &center) in CENTERS.iter().enumerate() {
        state.insert_photograph(id, i, photograph_at(center, depth));
    }
}

/// A state holding the plane capture as its one node, with its photographs
/// cached.
pub(crate) fn plane_state() -> (AppState, ReconId) {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(plane_recon()));
    let id = state.selected_recon.expect("a selected reconstruction");
    cache_photographs(&mut state, id);
    (state, id)
}

/// How far out [`far_plane_state`] puts its plane: far enough past the
/// cameras' spread that the photographs cannot tell it from infinity.
pub(crate) const FAR_DEPTH: f64 = 1e7;

/// A state holding the capture of a plane [`FAR_DEPTH`] out, with its
/// photographs cached, and the pixel of image 0 to query: the middle of the
/// photograph. The node's one point sits well away from it, past the reach of
/// the points source, so a find there is the far-field sweep's.
pub(crate) fn far_plane_state() -> (AppState, ReconId, [f64; 2]) {
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(far_plane_recon()));
    let id = state.selected_recon.expect("a selected reconstruction");
    cache_far_photographs(&mut state, id);
    (state, id, FAR_PIXEL)
}

/// The pixel of image 0 a find on the far plane is made at: the middle of
/// the photograph.
pub(crate) const FAR_PIXEL: [f64; 2] = [64.0, 64.0];

/// The reconstruction of [`far_plane_state`]: one point on the far plane, some
/// eighty pixels from [`FAR_PIXEL`] in image 0.
pub(crate) fn far_plane_recon() -> SfmrReconstruction {
    let off = 0.35 * FAR_DEPTH;
    plane_recon_with(&[Point3::new(off, off, FAR_DEPTH)], FAR_DEPTH)
}

/// Put the far plane's photographs in the viewer's photograph cache.
pub(crate) fn cache_far_photographs(state: &mut AppState, id: ReconId) {
    cache_photographs_at(state, id, FAR_DEPTH);
}

/// What a job run to its end reported, each with the innermost phase open when
/// it arrived.
#[derive(Default)]
pub(crate) struct Reported {
    /// `(phase, done, total)` of every count.
    pub(crate) counts: Vec<(String, u64, Option<u64>)>,
    /// `(phase, fraction)` of every move of the bar.
    pub(crate) fractions: Vec<(String, f32)>,
    /// The text of every message.
    pub(crate) messages: Vec<String>,
}

impl Reported {
    /// The `(done, total)` of every count `phase` reported.
    pub(crate) fn counts_in(&self, phase: &str) -> Vec<(u64, Option<u64>)> {
        self.counts
            .iter()
            .filter(|(of, ..)| of == phase)
            .map(|&(_, done, total)| (done, total))
            .collect()
    }

    /// Where `phase` left the bar.
    pub(crate) fn last_in(&self, phase: &str) -> f32 {
        let of_phase = self.fractions.iter().rfind(|(of, _)| of == phase);
        of_phase
            .unwrap_or_else(|| panic!("{phase} moves the bar"))
            .1
    }
}

/// Run `job`, cancelling it once `stop_at(phase, done)` holds for a count.
pub(crate) fn run_reported(
    job: Job,
    stop_at: impl Fn(&str, u64) -> bool + Sync,
) -> (Finished, Reported) {
    let stop = AtomicBool::new(false);
    let seen = Mutex::new((Vec::<String>::new(), Reported::default()));
    let sink = |event: Event<'_>| {
        // Never held across a panic, and the job's own threads report one at a
        // time.
        let (open, reported) = &mut *seen.lock().unwrap();
        let phase = open.last().cloned().unwrap_or_default();
        match event {
            Event::Enter { phase, .. } => open.push(phase.to_string()),
            Event::Leave { .. } => {
                open.pop();
            }
            Event::Count { done, total, .. } => {
                if stop_at(&phase, done) {
                    stop.store(true, Ordering::Relaxed);
                }
                reported.counts.push((phase, done, total));
            }
            Event::Fraction { of_whole } => reported.fractions.push((phase, of_whole)),
            Event::Message { text, .. } => reported.messages.push(text.to_string()),
            _ => {}
        }
    };
    let finished = job(&Progress::to(&sink).cancelled_by(&stop));
    (finished, seen.into_inner().unwrap().1)
}

fn versions(state: &AppState, id: ReconId) -> usize {
    state.node(id).expect("loaded").history.versions().len()
}

fn live_points(state: &AppState, id: ReconId) -> usize {
    state.node(id).expect("loaded").edited().point_count()
}

/// The Action Log's rows written since `since` entries, as `(kind, failed,
/// text)`.
fn rows_after(state: &AppState, since: usize) -> Vec<(Kind, bool, String)> {
    state
        .action_log
        .entries()
        .skip(since)
        .map(|entry| (entry.kind, entry.failed, entry.text.clone()))
        .collect()
}

// ── The run that builds a track ────────────────────────────────────────

/// A pixel on the textured plane between the points: the cascade builds a
/// track there, which lands as two versions -- the track put on the bench and
/// focused, then committed as a new point -- and the item settles on the point
/// it wrote, which is the selection.
#[test]
fn a_track_built_at_a_pixel_is_put_on_the_bench_and_committed() {
    let (mut state, id) = plane_state();
    let image = ImageRef::new(id, 0);
    let points_before = live_points(&state, id);
    let versions_before = versions(&state, id);
    let rows_before = state.action_log.len();

    state
        .start_create_track_at_pixel(image, textured_pixel(), None)
        .expect("a posed image of an embedded_patches node");
    assert_eq!(
        state.running_tasks().next().map(|task| task.operation.name),
        Some(Operation::CREATE_TRACK_AT_PIXEL.name),
        "the run is on a worker"
    );
    state.finish_background_tasks();

    assert_eq!(
        versions(&state, id) - versions_before,
        2,
        "the put and the commit"
    );
    assert_eq!(
        live_points(&state, id),
        points_before + 1,
        "one point created"
    );

    let Some(CreatedTrack::Committed {
        item,
        member,
        point,
    }) = state
        .last_finished_task()
        .and_then(|task| task.created_track.clone())
    else {
        panic!(
            "expected a committed track, got {:?}",
            state.last_finished_task().map(|t| &t.outcome)
        );
    };
    // The workspace has no index files of this node, so the clusters member has nothing to
    // read and the neighbours' transfer is what builds it.
    assert_eq!(member, "transfer");
    assert!(point.changed && point.replaced.is_none(), "{point:?}");
    // Labelled as a cluster started at the same pixel would be.
    let p = textured_pixel();
    assert_eq!(
        item,
        format!("image_0@{},{}", p[0].round() as i64, p[1].round() as i64)
    );

    // The item is on the bench, focused, and seated on the point it wrote.
    let node = state.node(id).expect("loaded");
    let bench = node.history.current_bench();
    assert_eq!(state.focused_item_label(id), Some(item.as_str()));
    let track = bench.track(&item).expect("on the bench");
    assert_eq!(state.resolved_origin(node, track), Some(point.point));
    // The committed point is the selection, which Track View follows.
    assert_eq!(
        state.selected_point.map(|p| p.point),
        Some(point.point),
        "the commit selects the point it wrote"
    );

    // One bench row, then the commit's edit row, then the selection's.
    let rows = rows_after(&state, rows_before);
    let kinds: Vec<Kind> = rows.iter().map(|(kind, _, _)| *kind).collect();
    assert_eq!(
        kinds,
        [Kind::Bench, Kind::Edit, Kind::Selection],
        "{rows:?}"
    );
    assert!(rows.iter().all(|(_, failed, _)| !failed), "{rows:?}");
    assert!(
        rows[0].2.starts_with(&format!("Created {item} at ("))
            && rows[0].2.contains("with the transfer member"),
        "{}",
        rows[0].2
    );

    // One undo takes the point back and leaves the track on the bench.
    state.undo(id).expect("an undo");
    assert_eq!(live_points(&state, id), points_before);
    let bench = state.node(id).expect("loaded").history.current_bench();
    assert!(bench.track(&item).is_some(), "the track stays on the bench");
}

// ── The run that is refused ────────────────────────────────────────────

/// A pixel with no point anywhere near it: every member refuses, nothing is
/// put on the bench or committed, and one failed row says so in one sentence
/// -- the last member's stage and reason, then the missing index files --
/// with every member's refusal among its detail lines.
#[test]
fn a_refused_run_commits_nothing_and_logs_each_member() {
    let (mut state, id) = plane_state();
    let image = ImageRef::new(id, 0);
    // The premise: the pixel is further from every point's projection than any
    // member looks.
    let lonely = lonely_pixel();
    for point in grid() {
        let p = project(0, point);
        let d = ((p[0] - lonely[0]).powi(2) + (p[1] - lonely[1]).powi(2)).sqrt();
        assert!(d > 60.0, "a point projects {d} px from the lonely pixel");
    }
    let versions_before = versions(&state, id);
    let rows_before = state.action_log.len();
    let bench_before = Arc::clone(state.node(id).expect("loaded").history.current_bench());

    state
        .start_create_track_at_pixel(image, lonely, None)
        .expect("the run starts; the cascade is what refuses");
    state.finish_background_tasks();

    assert_eq!(versions(&state, id), versions_before, "nothing pushed");
    assert!(Arc::ptr_eq(
        &bench_before,
        state.node(id).expect("loaded").history.current_bench()
    ));
    let entry = state
        .action_log
        .entries()
        .skip(rows_before)
        .find(|entry| entry.failed)
        .expect("a failed row");
    assert_eq!(entry.kind, Kind::Bench);
    assert!(
        entry
            .text
            .starts_with("Cannot create a track at (2.0, 125.0) in image_0.jpg: every member refused; the last, constellation, at constellation: "),
        "{}",
        entry.text
    );
    // The index files the clusters and constellation members read were not
    // there.
    assert!(
        entry
            .text
            .contains("The workspace had no SIFT index of these images when the run started, so the constellation member had nothing to read.")
            && entry.text.contains(
                "The workspace had no cluster patches of these images when the run started, so the clusters member had nothing to read."
            ),
        "{}",
        entry.text
    );
    let messages: Vec<&str> = entry
        .detail
        .iter()
        .filter_map(|row| match row {
            Detail::Message { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    for (member, stage) in [
        ("clusters", "clusters"),
        ("transfer", "neighbourhood"),
        ("sweep", "prior"),
        ("constellation", "constellation"),
    ] {
        let line = format!("{member} refused at {stage}: ");
        assert!(
            messages.iter().any(|m| m.starts_with(&line)),
            "no detail line {line:?} in {messages:?}"
        );
    }
    let Some(CreatedTrack::Refused { refusals }) = state
        .last_finished_task()
        .and_then(|task| task.created_track.clone())
    else {
        panic!("expected a refusal");
    };
    assert_eq!(refusals.len(), 4, "{refusals:?}");
}

// ── The reads of the index files ───────────────────────────────────────

/// With a SIFT index the worker counts the `.sift` files it reads the
/// keypoints from, over a tenth of what the decode leaves of the bar, and then
/// reads the cluster patches, whose end moves the bar over four tenths more
/// and leaves the cascade the rest. The `.sift` file the fixture leaves out is
/// warned of, counted, and does not end the run; a cluster-patches file that
/// does not read is warned of and takes its share too; and a cancel after the
/// first `.sift` file stops the reads there.
#[test]
fn the_index_file_reads_move_the_bar_and_stop_between_files() {
    let dir = tempfile::tempdir().expect("a directory");
    let (mut state, id, _) = crate::sift_index::tests::searchable(dir.path());
    let images = state.node(id).expect("loaded").recon().image_count() as u64;
    let job = |state: &mut AppState| {
        state
            .create_track_at_pixel_job(ImageRef::new(id, 0), [960.0, 540.0], None)
            .expect("a posed image of an embedded_patches node")
    };

    let (finished, reported) = run_reported(job(&mut state), |_, _| false);
    assert!(matches!(finished, Finished::TrackAtPixel(_)));
    let every: Vec<_> = (0..=images).map(|done| (done, Some(images))).collect();
    assert_eq!(reported.counts_in("read keypoints"), every);
    assert!((reported.last_in("decode images") - 0.5).abs() < 1e-6);
    assert!((reported.last_in("read keypoints") - 0.55).abs() < 1e-6);
    assert_bar_leaves_the_cascade_its_share(&reported);
    let unread = reported
        .messages
        .iter()
        .filter(|m| m.ends_with("that image has no keypoints to query with"));
    assert_eq!(unread.count(), 1, "{:?}", reported.messages);

    // The job reads the file it found when it was made. One that no longer reads
    // by the time it runs is warned of.
    let damaged = job(&mut state);
    let path = state.cluster_patches(id).expect("found").path.clone();
    std::fs::write(&path, b"no archive").unwrap();
    let (finished, reported) = run_reported(damaged, |_, _| false);
    assert!(matches!(finished, Finished::TrackAtPixel(_)));
    assert_bar_leaves_the_cascade_its_share(&reported);
    let unread = reported
        .messages
        .iter()
        .filter(|m| m.starts_with("Cannot read the cluster patches: "));
    assert_eq!(unread.count(), 1, "{:?}", reported.messages);

    let (finished, reported) = run_reported(job(&mut state), |phase, done| {
        phase == "read keypoints" && done == 1
    });
    assert!(matches!(finished, Finished::Cancelled));
    assert_eq!(reported.counts_in("read keypoints"), every[..2]);
}

/// The bar of a run that read the cluster patches: it never runs backwards, it
/// stands at three quarters when that read ends, and it is not full.
fn assert_bar_leaves_the_cascade_its_share(reported: &Reported) {
    let bar: Vec<f32> = reported.fractions.iter().map(|&(_, f)| f).collect();
    assert!(bar.is_sorted(), "the bar runs backwards: {bar:?}");
    assert!((reported.last_in("read cluster patches") - 0.75).abs() < 1e-6);
    assert!(bar.last().is_some_and(|&f| f < 1.0), "{bar:?}");
}

// ── When the gesture is greyed ─────────────────────────────────────────

#[test]
fn create_track_here_is_greyed_where_it_cannot_run() {
    let (mut state, id) = plane_state();
    let image = ImageRef::new(id, 0);
    assert_eq!(state.create_track_here_refusal(image), None);

    // An image with no pose has no ray through the pixel.
    state.scene[0].recon_mut().image_set.images[1]
        .translation_xyz
        .x = f64::NAN;
    assert_eq!(
        state
            .create_track_here_refusal(ImageRef::new(id, 1))
            .as_deref(),
        Some(NOT_POSED)
    );

    // A pixel off the photograph is the gesture's refusal, in one row, and no
    // task.
    let rows_before = state.action_log.len();
    assert!(state
        .start_create_track_at_pixel(image, [-5.0, 10.0], None)
        .is_err());
    assert!(state.running_tasks().next().is_none());
    let rows = rows_after(&state, rows_before);
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert!(
        rows[0].1 && rows[0].2.contains("not on the 128x128 photograph"),
        "{rows:?}"
    );

    // A busy node refuses every step on it.
    state
        .start_create_track_at_pixel(image, textured_pixel(), None)
        .expect("starts");
    let why = state.create_track_here_refusal(image).expect("busy");
    assert!(why.contains("is busy"), "{why}");
    state.cancel_background_tasks();
    state.finish_background_tasks();

    // A node whose observations are `.sift` features cannot take the commit.
    let mut sift = AppState::new();
    sift.append_node(SceneNode::demo(SfmrReconstruction::demo(4)));
    let sift_id = sift.selected_recon.expect("selected");
    assert_eq!(
        sift.create_track_here_refusal(ImageRef::new(sift_id, 0))
            .as_deref(),
        Some(NOT_EMBEDDED_PATCHES)
    );
}
