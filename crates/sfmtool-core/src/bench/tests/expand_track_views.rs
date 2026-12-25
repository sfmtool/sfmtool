// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Expanding the views of every track of a reconstruction: a point gains an
//! observation in an image that sees its patch and holds none in an image
//! behind it or one whose photograph does not agree, its own observations
//! are not touched, a point the evaluation would take an observation from
//! is left as it was, a bearing is searched as a bearing, the per-point
//! statuses add up to the report's totals, and the run reports its stages,
//! can be cancelled and refuses what it cannot run.
//!
//! The scene is the one the tests of filling surface gaps use, a textured
//! plane seen by pinholes that look at it from 25 degrees off its normal,
//! whose texture is fine enough for a view of the patch to clear the
//! bench's self-similarity bar, with a fifth camera behind the plane.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use sfmtool_params::Values;
use sfmtool_sfmr_format::{NO_REFERENCE_IMAGE, POINT_CONSTRAINT_FREE, POINT_CONSTRAINT_RANGED};

use super::pairwise_flow_normal::{camera, centres, plane, texture, DISTANCE};
use super::scene::{fixture_with_columns, with_rendered_columns};
use super::*;
use crate::progress::Event;
use crate::reconstruction::data::PointConstraintColumns;
use crate::reconstruction::edited::RecordObservation;

/// The patch's half-extent: 12.5 px in a view facing the plane.
const HALF: f64 = 0.25;

/// The image behind the plane, which sees the patch's back.
const BEHIND: u32 = 3;

/// The fifth image, which sees the point from in front.
const FIFTH: u32 = 4;

/// How far, in radians, [`misplaced_scene`] turns the fifth camera's pose
/// away from the one its photograph was taken at: 16 px at the scene's
/// focal length, over half a patch width. The photograph's ZNCC to the
/// track's appearance there is above zero and far under the default bar.
const MISPLACED_YAW: f64 = 0.08;

const FREE: (u8, f64, u32) = (POINT_CONSTRAINT_FREE, f64::NAN, NO_REFERENCE_IMAGE);

/// The plane's normal, toward the cameras in front of it.
fn normal() -> Vector3<f64> {
    Vector3::new(0.0, 0.0, -1.0)
}

/// The textured plane through [`WORLD`] seen by five cameras that look at
/// the point: three in front, 25 degrees off the plane's normal, of which
/// the first two observe the point; one straight behind the plane; and a
/// fifth in front.
fn five_views() -> Scene {
    let mut centers = centres(normal(), 25.0, &[0.0, 90.0, 180.0], DISTANCE);
    let behind = WORLD.coords - normal() * DISTANCE;
    centers.push([behind.x, behind.y, behind.z]);
    centers.extend(centres(normal(), 25.0, &[270.0], DISTANCE));
    Scene::looking_at(&centers, WORLD, camera(), plane(normal(), 30.0, 2.0))
}

/// [`five_views`], built once for the tests that only read it.
fn scene() -> &'static Scene {
    static SCENE: OnceLock<Scene> = OnceLock::new();
    SCENE.get_or_init(five_views)
}

/// [`five_views`] with the fifth camera's pose turned away from where its
/// photograph was taken, so the photograph does not show the patch where
/// the pose projects it; built once.
fn misplaced_scene() -> &'static Scene {
    static SCENE: OnceLock<Scene> = OnceLock::new();
    SCENE.get_or_init(|| {
        let mut scene = five_views();
        scene.misplace_camera(FIFTH as usize, MISPLACED_YAW, 0.0);
        scene
    })
}

/// A value over `scene` holding one point at [`WORLD`] on a patch facing
/// the front cameras, observed by images 0 and 1 at its exact projections,
/// with its bitmap rendered from its reference observation.
fn point_value(scene: &Scene) -> SfmrReconstruction {
    let patch = OrientedPatch::from_center_normal(
        WORLD,
        normal(),
        Vector3::new(0.0, 1.0, 0.0),
        [HALF, HALF],
    );
    with_rendered_columns(
        fixture_of(scene, WORLD, 1.0, &[0, 1], &patch),
        scene,
        BITMAP_R,
    )
}

/// Expand `recon` over `scene`'s photographs at `options`.
fn expand_over(
    scene: &Scene,
    recon: &SfmrReconstruction,
    options: &ExpandTrackViewsOptions,
) -> (SfmrReconstruction, ExpandTrackViewsReport) {
    expand_track_views(
        recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        options,
        &Progress::none(),
    )
    .expect("the run expands")
}

/// The images point `p` of `recon` observes, in track order.
fn images_of(recon: &SfmrReconstruction, p: usize) -> Vec<u32> {
    let set = &recon.point_set;
    set.tracks[set.observation_offsets[p]..set.observation_offsets[p + 1]]
        .iter()
        .map(|o| o.image_index)
        .collect()
}

/// The keypoint of point `p` of `recon` in `image`.
fn keypoint_in(recon: &SfmrReconstruction, p: usize, image: u32) -> [f32; 2] {
    let set = &recon.point_set;
    let k = images_of(recon, p)
        .iter()
        .position(|&i| i == image)
        .expect("the point observes the image");
    let row = set.observation_offsets[p] + k;
    let kp = set.keypoints_xy().expect("inline keypoints");
    [kp[[row, 0]], kp[[row, 1]]]
}

/// Point `p` of `recon` as a whole record.
fn record_of(recon: &SfmrReconstruction, p: u32) -> PointRecord {
    EditedReconstruction::new(Arc::new(recon.clone()))
        .point(p)
        .expect("a live point")
        .to_record()
}

/// What the run did to point `p`, as the counts and images of a searched
/// point.
fn searched(report: &ExpandTrackViewsReport, p: u32) -> (usize, usize, Vec<u32>) {
    match &report.point(p).expect("a status per point").outcome {
        ExpandTrackViewsOutcome::Searched {
            candidates,
            added,
            added_images,
        } => (*candidates, *added, added_images.clone()),
        other => panic!("point {p} was not searched: {other:?}"),
    }
}

#[test]
fn a_point_gains_the_views_that_see_its_patch_and_keeps_its_own() {
    // With every pose right, the point gains both images in front of it
    // that it does not observe, and not the one behind it.
    let scene = scene();
    let recon = point_value(scene);
    assert_eq!(images_of(&recon, 0), [0, 1]);
    let (out, report) = expand_over(scene, &recon, &ExpandTrackViewsOptions::default());
    assert_eq!(images_of(&out, 0), [0, 1, 2, FIFTH]);
    assert_eq!(searched(&report, 0), (2, 2, vec![2, FIFTH]));
    assert!(!images_of(&out, 0).contains(&BEHIND));

    // Its own observations sit where they sat, and the added ones at the
    // patch centre's projection.
    for image in [0, 1] {
        assert_eq!(keypoint_in(&out, 0, image), keypoint_in(&recon, 0, image));
    }
    for image in [2, FIFTH] {
        let expected = scene.project(image as usize, WORLD);
        let [x, y] = keypoint_in(&out, 0, image);
        assert_eq!([x, y], [expected[0] as f32, expected[1] as f32]);
    }
    // The point itself, its patch frame and its bitmap are the ones it had.
    let (before, after) = (record_of(&recon, 0), record_of(&out, 0));
    assert_eq!(after.point.position, before.point.position);
    assert_eq!(after.point.w, 1.0);
    assert_eq!(after.patch_u_halfvec, before.patch_u_halfvec);
    assert_eq!(after.patch_v_halfvec, before.patch_v_halfvec);
    assert_eq!(after.patch_bitmap, before.patch_bitmap);
    assert_eq!(out.point_count(), 1);
    assert_eq!(out.point_set.tracks.len(), 4);

    // With the fifth camera's pose wrong, its photograph does not agree
    // with the patch where the pose projects it, and it is not added.
    let scene = misplaced_scene();
    let recon = point_value(scene);
    let (out, report) = expand_over(scene, &recon, &ExpandTrackViewsOptions::default());
    assert_eq!(images_of(&out, 0), [0, 1, 2]);
    assert_eq!(searched(&report, 0), (1, 1, vec![2]));

    // A second run finds nothing more, and writes the value it was given.
    let (again, report) = expand_over(scene, &out, &ExpandTrackViewsOptions::default());
    assert_eq!(searched(&report, 0), (0, 0, vec![]));
    assert!(record_of(&out, 0).agrees_with(&record_of(&again, 0)));
}

#[test]
fn a_candidate_the_geometry_admits_is_added_only_where_the_evaluation_takes_it_in() {
    // At a bar of zero the geometry admits the fifth image although its
    // photograph does not agree; the evaluation scores it under the track's
    // thresholds and leaves it out.
    let scene = misplaced_scene();
    let recon = point_value(scene);
    let options = ExpandTrackViewsOptions {
        geometry: GeometryViewSourceOptions {
            min_relative_zncc: 0.0,
            ..Default::default()
        },
    };
    let (out, report) = expand_over(scene, &recon, &options);
    assert_eq!(searched(&report, 0), (2, 1, vec![2]));
    assert_eq!(images_of(&out, 0), [0, 1, 2]);
    assert_eq!((report.candidates, report.added), (2, 1));
}

#[test]
fn a_point_whose_own_observation_the_evaluation_turns_out_keeps_every_observation() {
    // The point also observes image 2, at a keypoint off the photograph.
    // The geometry admits the fifth image, and the evaluation that judges
    // it finds the observation in image 2 off its photograph, unpins it and
    // turns it out. A commit of that track would drop the observation, so
    // the point is skipped and written as it was.
    let scene = scene();
    let mut edited = EditedReconstruction::new(Arc::new(point_value(scene)));
    let mut record = edited.point(0).expect("the point").to_record();
    record.observations.push(RecordObservation {
        image_index: 2,
        keypoint_xy: Some([-40.0, -40.0]),
        ..record.observations[0].clone()
    });
    edited
        .replace_point(0, record)
        .expect("a third observation");
    let recon = edited.materialize().0;
    assert_eq!(images_of(&recon, 0), [0, 1, 2]);

    let (out, report) = expand_over(scene, &recon, &ExpandTrackViewsOptions::default());
    assert_eq!(
        report.point(0).expect("a status").outcome,
        ExpandTrackViewsOutcome::Skipped {
            why: ExpandTrackViewsSkip::ObservationTurnedOut
        }
    );
    assert_eq!(
        report.skipped,
        ExpandTrackViewsSkipCounts {
            observation_turned_out: 1,
            ..Default::default()
        }
    );
    assert_eq!((report.searched, report.added), (0, 0));
    assert_eq!(images_of(&out, 0), [0, 1, 2]);
    assert_eq!(keypoint_in(&out, 0, 2), [-40.0, -40.0]);
    assert!(record_of(&out, 0).agrees_with(&record_of(&recon, 0)));
}

/// The one-point fixture over `scene` with two points added: one that
/// already observes image 2, and one with no patch frame. The first point
/// is ranged from image 0.
fn three_point_value(scene: &Scene) -> SfmrReconstruction {
    let mut base = point_value(scene);
    base.point_set.point_constraints = Some(PointConstraintColumns {
        point_constraints: vec![POINT_CONSTRAINT_RANGED],
        constraint_distances: vec![4.5],
        constraint_reference_images: vec![0],
    });
    let mut edited = EditedReconstruction::new(Arc::new(base));
    let record = edited.point(0).expect("the point").to_record();
    let mut full = record.clone();
    let pixel = scene.project(2, WORLD);
    full.observations.push(RecordObservation {
        image_index: 2,
        keypoint_xy: Some([pixel[0] as f32, pixel[1] as f32]),
        ..full.observations[0].clone()
    });
    full.constraint = Some(FREE);
    edited.add_point(full).expect("a point observing image 2");
    let mut frameless = record;
    frameless.patch_u_halfvec = Some([0.0; 3]);
    frameless.patch_v_halfvec = Some([0.0; 3]);
    frameless.constraint = Some(FREE);
    edited
        .add_point(frameless)
        .expect("a point with no patch frame");
    edited.materialize().0
}

#[test]
fn the_per_point_statuses_add_up_to_the_totals() {
    let scene = misplaced_scene();
    let recon = three_point_value(scene);
    assert_eq!(recon.point_count(), 3);
    let (out, report) = expand_over(scene, &recon, &ExpandTrackViewsOptions::default());

    // One status per point, at the index the point has in both values.
    assert_eq!(report.points.len(), 3);
    let indexes: Vec<u32> = report.points.iter().map(|(index, _)| index).collect();
    assert_eq!(indexes, [0, 1, 2]);
    assert_eq!(searched(&report, 0), (1, 1, vec![2]));
    assert_eq!(searched(&report, 1), (0, 0, vec![]));
    assert_eq!(
        report.point(2).expect("a status").outcome,
        ExpandTrackViewsOutcome::Skipped {
            why: ExpandTrackViewsSkip::NoPatchFrame
        }
    );

    // The totals are the sums of the statuses.
    let mut sums = (0, 0, 0, 0, 0);
    for (_, point) in report.points.iter() {
        match &point.outcome {
            ExpandTrackViewsOutcome::Searched {
                candidates,
                added,
                added_images,
            } => {
                assert_eq!(*added, added_images.len());
                sums.0 += 1;
                sums.1 += usize::from(*added > 0);
                sums.2 += candidates;
                sums.3 += added;
            }
            ExpandTrackViewsOutcome::Skipped { .. } => sums.4 += 1,
        }
    }
    assert_eq!(
        sums,
        (
            report.searched,
            report.expanded,
            report.candidates,
            report.added,
            report.skipped.total()
        )
    );
    assert_eq!(sums, (2, 1, 1, 1, 1));
    assert_eq!(
        report.skipped,
        ExpandTrackViewsSkipCounts {
            no_patch_frame: 1,
            ..Default::default()
        }
    );
    assert_eq!(
        out.point_set.tracks.len(),
        recon.point_set.tracks.len() + report.added
    );

    // The points that gained nothing are the ones they were, and the one
    // that grew keeps its constraint.
    assert_eq!(out.point_count(), 3);
    for p in [1, 2] {
        let (a, b) = (record_of(&out, p), record_of(&recon, p));
        assert!(a.agrees_with(&b), "point {p}");
    }
    assert_eq!(images_of(&out, 0), [0, 1, 2]);
    assert_eq!(
        record_of(&out, 0).constraint,
        Some((POINT_CONSTRAINT_RANGED, 4.5, 0))
    );
    assert_ne!(
        record_of(&out, 1).constraint,
        Some((POINT_CONSTRAINT_RANGED, 4.5, NO_REFERENCE_IMAGE))
    );

    // What the report writes fits its values schema, the totals with it.
    let values = report.to_value();
    ExpandTrackViewsReport::schema()
        .check_values(&values)
        .expect("the values fit the schema");
    assert_eq!(values["added"], 1);
    assert_eq!(values["points"][0]["outcome"]["kind"], "searched");
    assert_eq!(values["points"][0]["outcome"]["added_images"][0], 2);
    assert_eq!(
        values["points"][2]["outcome"]["why"]["kind"],
        "no_patch_frame"
    );
    assert_eq!(values["points"][2]["outcome"]["kind"], "skipped");
    assert_eq!(values["skipped"]["no_patch_frame"], 1);
}

/// How far the far plane of [`a_point_at_infinity_is_searched_as_a_bearing`]
/// stands from its cameras.
const FAR: f64 = 400.0;

#[test]
fn a_point_at_infinity_is_searched_as_a_bearing() {
    // Four cameras 0.05 apart look at a textured plane 400 away, so the
    // parallax between any two is under a tenth of a pixel, and the point
    // is the bearing they all see the plane's middle along. Three observe
    // it; the fourth sees the same content along the bearing.
    let centers: Vec<[f64; 3]> = (0..4).map(|k| [f64::from(k) * 0.05, 0.0, 0.0]).collect();
    let far_plane = |c: [f64; 3], d: [f64; 3]| {
        let t = (FAR - c[2]) / d[2];
        128.0 + texture(c[0] + d[0] * t, c[1] + d[1] * t, 30.0, FAR / DISTANCE)
    };
    let scene = Scene::looking_at(&centers, Point3::new(0.0, 0.0, FAR), camera(), far_plane);
    let direction = Point3::new(0.0, 0.0, 1.0);
    let patch_frame = OrientedPatch::from_infinity_direction(
        direction,
        Vector3::new(0.0, 1.0, 0.0),
        [HALF / DISTANCE, HALF / DISTANCE],
    );
    let recon = with_rendered_columns(
        fixture_of(&scene, direction, 0.0, &[0, 1, 2], &patch_frame),
        &scene,
        BITMAP_R,
    );
    assert_eq!(recon.point_set.infinity_point_count, 1);
    let (out, report) = expand_over(&scene, &recon, &ExpandTrackViewsOptions::default());
    assert_eq!(searched(&report, 0), (1, 1, vec![3]));
    assert_eq!(images_of(&out, 0), [0, 1, 2, 3]);
    // It is written as the bearing it was, and its observations sit where
    // they sat.
    let (before, after) = (record_of(&recon, 0), record_of(&out, 0));
    assert_eq!(after.point.w, 0.0);
    assert_eq!(after.point.position, before.point.position);
    assert_eq!(out.point_set.infinity_point_count, 1);
    for image in [0, 1, 2] {
        assert_eq!(keypoint_in(&out, 0, image), keypoint_in(&recon, 0, image));
    }
}

#[test]
fn the_run_refuses_what_it_cannot_run() {
    let scene = Scene::new();
    let recon = fixture_with_columns(&scene, WORLD, BITMAP_R);
    let refusal = |recon: &SfmrReconstruction, views: &[_], options: &ExpandTrackViewsOptions| {
        expand_track_views(
            recon,
            views,
            &RegionPool::for_kernel_call(),
            options,
            &Progress::none(),
        )
        .err()
        .expect("the run is refused")
    };
    let geometry = |enabled, min_relative_zncc| ExpandTrackViewsOptions {
        geometry: GeometryViewSourceOptions {
            enabled,
            min_relative_zncc,
        },
    };
    let views = scene.views();
    assert_eq!(
        refusal(&recon, &views, &geometry(false, 0.7)),
        ExpandTrackViewsError::NoSource
    );
    assert_eq!(
        refusal(&recon, &views, &geometry(true, 1.5)),
        ExpandTrackViewsError::BadMinRelativeZncc(1.5)
    );
    assert!(matches!(
        refusal(&recon, &views, &geometry(true, f64::NAN)),
        ExpandTrackViewsError::BadMinRelativeZncc(bar) if bar.is_nan()
    ));
    assert_eq!(
        refusal(&recon, &views[..2], &ExpandTrackViewsOptions::default()),
        ExpandTrackViewsError::ViewsMissing {
            got: 2,
            expected: 3
        }
    );
    let mut frameless = recon.clone();
    frameless.point_set.patch_u_halfvec_xyz = None;
    frameless.point_set.patch_v_halfvec_xyz = None;
    assert_eq!(
        refusal(&frameless, &views, &ExpandTrackViewsOptions::default()),
        ExpandTrackViewsError::NoPatchFrames
    );
}

#[test]
fn the_run_reports_its_stages_and_stops_when_cancelled() {
    let scene = misplaced_scene();
    let recon = three_point_value(scene);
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
    expand_track_views(
        &recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &ExpandTrackViewsOptions::default(),
        &Progress::to(&sink),
    )
    .expect("the run expands");
    assert_eq!(
        *phases.lock().unwrap(),
        ["expand track views", "write back"]
    );
    assert_eq!(counted.load(Ordering::Relaxed), 3);

    // Cancelled before it started.
    let stop = AtomicBool::new(true);
    let refused = expand_track_views(
        &recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        &ExpandTrackViewsOptions::default(),
        &Progress::none().cancelled_by(&stop),
    )
    .err()
    .expect("cancelled before it started");
    assert_eq!(refused, ExpandTrackViewsError::Cancelled);

    // Part way: on one thread the first point counted asks the run to stop,
    // and no point after it is expanded.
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
            expand_track_views(
                &recon,
                &scene.views(),
                &RegionPool::for_kernel_call(),
                &ExpandTrackViewsOptions::default(),
                &Progress::to(&sink).cancelled_by(&stop),
            )
        })
        .err()
        .expect("cancelled part way");
    assert_eq!(refused, ExpandTrackViewsError::Cancelled);
    assert_eq!(counted.load(Ordering::Relaxed), 1);
    assert_eq!(
        recon.content_xxh128().expect("hashes").content_xxh128,
        before
    );
}
