// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Expanding the views of every track of a reconstruction: a point gains an
//! observation in an image that sees its patch and holds none in an image
//! behind it or one whose photograph does not agree, its own observations
//! are not touched, a point the evaluation would take an observation from
//! is left as it was, a bearing is searched as a bearing, the per-point
//! statuses add up to the report's totals, and the run reports its stages,
//! can be cancelled and refuses what it cannot run. Then the SIFT index as a
//! second source of views: what it adds alone and beside the geometry, that
//! the evaluation judges its candidates, what the two sources agree and
//! disagree on, a run with no index, and two places across a panorama's seam.
//!
//! The scene is the one the tests of filling surface gaps use, a textured
//! plane seen by pinholes that look at it from 25 degrees off its normal,
//! whose texture is fine enough for a view of the patch to clear the
//! bench's self-similarity bar, with a fifth camera behind the plane.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use sfmtool_params::Values;
use sfmtool_sfmr_format::{NO_REFERENCE_IMAGE, POINT_CONSTRAINT_FREE, POINT_CONSTRAINT_RANGED};

use super::scene::{fixture_with_columns, with_rendered_columns, PANORAMA_W};
use super::textured_scene::{camera, centres, plane, texture, DISTANCE};
use super::*;
use crate::features::kdforest::{
    FeatureGeometry, FeatureOrigin, ImageKeypoints, KdForestParams, KdForestU8, KdfOpenOptions,
    KdfSiftSources, KdfWorkspaceContents, KdfWorkspaceMetadata, KdfWriteOptions, LazyKdForestU8,
};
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

/// Expand `recon` over `scene`'s photographs at `options`, with no SIFT
/// index file.
fn expand_over(
    scene: &Scene,
    recon: &SfmrReconstruction,
    options: &ExpandTrackViewsOptions,
) -> (SfmrReconstruction, ExpandTrackViewsReport) {
    expand_track_views(
        recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        Err(SiftIndexAbsent::NotBuilt),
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
            ..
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

    // Its own observations sit where they sat, and the added ones where the
    // photograph shows the patch, which with the poses right is the patch
    // centre's projection.
    for image in [0, 1] {
        assert_eq!(keypoint_in(&out, 0, image), keypoint_in(&recon, 0, image));
    }
    for image in [2, FIFTH] {
        let off = off_projection(scene, &out, 0, image);
        assert!(off < 0.3, "image {image} is {off} px off");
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

    // With the fifth camera's pose wrong by more than the search looks, its
    // photograph does not agree with the patch anywhere near where the pose
    // projects it, and it is not added.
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
    // At bars of zero the geometry admits the fifth image although its
    // photograph does not agree anywhere it looks; the evaluation scores it under the track's
    // thresholds and leaves it out.
    let scene = misplaced_scene();
    let recon = point_value(scene);
    let options = ExpandTrackViewsOptions {
        geometry: GeometryViewSourceOptions {
            min_relative_zncc: 0.0,
            min_relative_zncc_long_move: 0.0,
            ..Default::default()
        },
        ..Default::default()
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
                ..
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

#[test]
fn a_view_whose_pose_is_a_few_texels_wrong_is_added_where_it_shows_the_patch() {
    // The fifth camera is turned by 4 px after its photograph was taken.
    let mut scene = five_views();
    let shown_at = scene.project(FIFTH as usize, WORLD);
    scene.misplace_camera(FIFTH as usize, 0.02, 0.0);
    let recon = point_value(&scene);
    let (out, report) = expand_over(&scene, &recon, &ExpandTrackViewsOptions::default());
    assert_eq!(searched(&report, 0), (2, 2, vec![2, FIFTH]));
    let [x, y] = keypoint_in(&out, 0, FIFTH);
    let off = (f64::from(x) - shown_at[0]).hypot(f64::from(y) - shown_at[1]);
    assert!(off < 0.5, "added {off} px from where the image shows it");
    for image in [0, 1] {
        assert_eq!(keypoint_in(&out, 0, image), keypoint_in(&recon, 0, image));
    }
    // The move is the fifth image's, and image 2 did not move.
    assert_eq!((report.added_moved, report.refused_at_edge), (1, 0));
    assert!((3.0..5.0).contains(&report.largest_move_px));
    assert_eq!(
        report.placement_text(),
        Some(format!("1 moved {:.1} texels", report.largest_move_px))
    );

    // Its bar for a long move is the option's.
    let mut strict = ExpandTrackViewsOptions::default();
    strict.geometry.min_relative_zncc_long_move = 1.0;
    let (_, report) = expand_over(&scene, &recon, &strict);
    assert_eq!(searched(&report, 0), (1, 1, vec![2]));
    assert_eq!(report.placement_text(), None);

    // With the reach of the search short of the patch, the image is refused
    // at its edge, and the totals count it.
    let mut scene = five_views();
    scene.misplace_camera(FIFTH as usize, 6.8 / 200.0, 0.0);
    let (out, report) = expand_over(
        &scene,
        &point_value(&scene),
        &ExpandTrackViewsOptions::default(),
    );
    assert_eq!(images_of(&out, 0), [0, 1, 2]);
    assert_eq!((report.candidates, report.refused_at_edge), (1, 1));
    assert_eq!(
        report.placement_text().as_deref(),
        Some("1 refused at the edge of the search")
    );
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
            Err(SiftIndexAbsent::NotBuilt),
            options,
            &Progress::none(),
        )
        .err()
        .expect("the run is refused")
    };
    let sources = |geometry, min_relative_zncc, sift_index| ExpandTrackViewsOptions {
        geometry: GeometryViewSourceOptions {
            enabled: geometry,
            min_relative_zncc,
            ..Default::default()
        },
        sift_index: SiftIndexViewSourceOptions {
            enabled: sift_index,
            ..Default::default()
        },
    };
    let geometry = |enabled, min_relative_zncc| sources(enabled, min_relative_zncc, true);
    let views = scene.views();
    // Every source off is refused, and one source off is not.
    assert_eq!(
        refusal(&recon, &views, &sources(false, 0.7, false)),
        ExpandTrackViewsError::NoSource
    );
    assert_eq!(sources(false, 0.7, true).check(), Ok(()));
    assert_eq!(sources(true, 0.7, false).check(), Ok(()));
    let index_settings = |constellation_target, min_inliers| ExpandTrackViewsOptions {
        sift_index: SiftIndexViewSourceOptions {
            enabled: true,
            constellation_target,
            min_inliers,
        },
        ..Default::default()
    };
    assert_eq!(
        refusal(&recon, &views, &index_settings(0, 8)),
        ExpandTrackViewsError::BadConstellationTarget(0)
    );
    assert_eq!(
        refusal(&recon, &views, &index_settings(50, 2)),
        ExpandTrackViewsError::BadMinInliers(2)
    );
    assert_eq!(index_settings(1, 3).check(), Ok(()));
    assert_eq!(
        refusal(&recon, &views, &geometry(true, 1.5)),
        ExpandTrackViewsError::BadMinRelativeZncc(1.5)
    );
    assert!(matches!(
        refusal(&recon, &views, &geometry(true, f64::NAN)),
        ExpandTrackViewsError::BadMinRelativeZncc(bar) if bar.is_nan()
    ));
    let mut long_move = geometry(true, 0.7);
    long_move.geometry.min_relative_zncc_long_move = -0.1;
    assert_eq!(
        refusal(&recon, &views, &long_move),
        ExpandTrackViewsError::BadMinRelativeZnccLongMove(-0.1)
    );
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
        Err(SiftIndexAbsent::NotBuilt),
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
        Err(SiftIndexAbsent::NotBuilt),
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
                Err(SiftIndexAbsent::NotBuilt),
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

// ---- The SIFT index as a source of views -----------------------------------

/// How many keypoints [`planted_index`] plants in each image.
const PLANTED: usize = 30;

/// A SIFT index and each image's keypoints: thirty points with a descriptor
/// each, the same thirty in every image, each put where `place` says the image
/// sees it. Written to a `.kdf`, each image's keypoints row for row with its
/// features in the index. The directory is kept alive with the forest.
struct PlantedIndex {
    _dir: tempfile::TempDir,
    forest: LazyKdForestU8,
    rows: SiftIndexRows,
    keypoints: Vec<ImageKeypoints>,
}

impl PlantedIndex {
    fn source(&self) -> SiftIndexSource<'_> {
        SiftIndexSource {
            forest: &self.forest,
            rows: &self.rows,
            keypoints: &self.keypoints,
        }
    }
}

/// Thirty points of the surface within `spread` of `around` in x and y.
fn surface_points(around: Point3<f64>, spread: f64) -> Vec<Point3<f64>> {
    let mut rng = StdRng::seed_from_u64(11);
    (0..PLANTED)
        .map(|_| {
            Point3::new(
                around.x + rng.random_range(-spread..spread),
                around.y + rng.random_range(-spread..spread),
                around.z,
            )
        })
        .collect()
}

/// The index of `images` images, with a row for each in their order.
fn planted_index(
    images: usize,
    points: &[Point3<f64>],
    place: impl Fn(usize, Point3<f64>) -> [f64; 2],
) -> PlantedIndex {
    let row_images: Vec<usize> = (0..images).collect();
    planted_index_of(&row_images, images, points, place)
}

/// The index whose rows are the images `row_images`, for a value of `images`
/// images: an image past those is not one of the value's, and one of the
/// value's that is not there has no row and no keypoint.
fn planted_index_of(
    row_images: &[usize],
    images: usize,
    points: &[Point3<f64>],
    place: impl Fn(usize, Point3<f64>) -> [f64; 2],
) -> PlantedIndex {
    let mut rng = StdRng::seed_from_u64(5);
    let vectors: Vec<Vec<u8>> = points
        .iter()
        .map(|_| (0..128).map(|_| rng.random_range(0..=u8::MAX)).collect())
        .collect();
    let shape = [[1.5_f32, 0.0], [0.0, 1.5]];
    let mut descriptors = Vec::new();
    let mut origins = Vec::new();
    let mut geometry: Vec<FeatureGeometry> = Vec::new();
    let mut keypoints = vec![ImageKeypoints::default(); images];
    for (table_row, &image) in row_images.iter().enumerate() {
        let mut kp = ImageKeypoints::default();
        for (row, (&p, vector)) in points.iter().zip(&vectors).enumerate() {
            let px = place(image, p);
            let at = [px[0] as f32, px[1] as f32];
            descriptors.extend_from_slice(vector);
            origins.push(FeatureOrigin {
                image_index: table_row as u32,
                image_feature_index: row as u32,
            });
            geometry.push([at, shape[0], shape[1]]);
            kp.positions.push(at);
            kp.affine_shapes.push(shape);
        }
        if let Some(of_image) = keypoints.get_mut(image) {
            *of_image = kp;
        }
    }
    let name = |image: usize| format!("image_{image}.jpg");
    let table = row_images.len();
    let sources = KdfSiftSources {
        workspace: KdfWorkspaceMetadata {
            absolute_path: "/ws".into(),
            relative_path: ".".into(),
            contents: KdfWorkspaceContents {
                feature_tool: "test".into(),
                feature_type: "sift".into(),
                feature_options: serde_json::json!({}),
                feature_prefix_dir: "features/sift".into(),
            },
        },
        image_names: row_images.iter().map(|&image| name(image)).collect(),
        feature_tool_hashes: (0..table).map(|i| [i as u8; 16]).collect(),
        sift_content_hashes: (0..table).map(|i| [100 + i as u8; 16]).collect(),
        origins,
        geometry,
    };
    let count = sources.origins.len();
    let forest = KdForestU8::build(
        &descriptors,
        count,
        128,
        KdForestParams {
            num_trees: 4,
            leaf_size: 8,
            seed: 3,
            ..KdForestParams::balanced()
        },
        &Progress::none(),
    )
    .expect("nothing asked it to stop");
    let dir = tempfile::tempdir().expect("a temporary directory");
    let path = dir.path().join("index.kdf");
    forest
        .write_kdf(
            &path,
            Some(&sources),
            &KdfWriteOptions::default(),
            &Progress::none(),
        )
        .expect("the index is written");
    let forest = LazyKdForestU8::open(&path, KdfOpenOptions::default()).expect("it opens");
    let names: Vec<String> = (0..images).map(name).collect();
    PlantedIndex {
        _dir: dir,
        rows: SiftIndexRows::new(&forest, &names),
        forest,
        keypoints,
    }
}

/// The index of [`five_views`]: thirty points of the plane within 0.4 of
/// [`WORLD`], 20 px in a view, each at its projection in every image, with
/// those of `image` moved `shift_px` along x where one is named. The
/// projections are the ones the photographs were taken at, whatever pose
/// `scene` gives a camera.
fn five_view_index(shifted: Option<(usize, f64)>) -> PlantedIndex {
    let taken_at = scene();
    planted_index(taken_at.len(), &surface_points(WORLD, 0.4), |image, p| {
        let [x, y] = taken_at.project(image, p);
        match shifted {
            Some((moved, by)) if moved == image => [x + by, y],
            _ => [x, y],
        }
    })
}

/// The options with the named sources switched on, at their defaults.
fn sources(geometry: bool, sift_index: bool) -> ExpandTrackViewsOptions {
    ExpandTrackViewsOptions {
        geometry: GeometryViewSourceOptions {
            enabled: geometry,
            ..Default::default()
        },
        sift_index: SiftIndexViewSourceOptions {
            enabled: sift_index,
            ..Default::default()
        },
    }
}

/// Expand `recon` over `scene`'s photographs with `index`.
fn expand_with(
    scene: &Scene,
    recon: &SfmrReconstruction,
    index: Result<&PlantedIndex, SiftIndexAbsent>,
    options: &ExpandTrackViewsOptions,
) -> (SfmrReconstruction, ExpandTrackViewsReport) {
    expand_track_views(
        recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        index.map(PlantedIndex::source),
        options,
        &Progress::none(),
    )
    .expect("the run expands")
}

/// What point `p` gained by source: from the geometry alone, from the index
/// alone, from both, and the images the two disagreed on.
fn by_source(report: &ExpandTrackViewsReport, p: u32) -> (usize, usize, usize, usize) {
    match &report.point(p).expect("a status per point").outcome {
        ExpandTrackViewsOutcome::Searched {
            added_by_geometry,
            added_by_sift_index,
            added_by_both,
            source_disagreements,
            ..
        } => (
            *added_by_geometry,
            *added_by_sift_index,
            *added_by_both,
            *source_disagreements,
        ),
        other => panic!("point {p} was not searched: {other:?}"),
    }
}

/// How far the keypoint of point `p` of `recon` in `image` is from where
/// `scene` projects [`WORLD`], in px.
fn off_projection(scene: &Scene, recon: &SfmrReconstruction, p: usize, image: u32) -> f64 {
    let [x, y] = keypoint_in(recon, p, image);
    let at = scene.project(image as usize, WORLD);
    (f64::from(x) - at[0]).hypot(f64::from(y) - at[1])
}

#[test]
fn the_index_alone_adds_the_views_the_evaluation_takes_in() {
    // The index finds the patch in the two images in front that the point
    // does not observe. The image behind the plane holds the keypoints
    // mirrored, which no warp the query fits is, so the index does not
    // propose it.
    let scene = scene();
    let recon = point_value(scene);
    let index = five_view_index(None);
    let (out, report) = expand_with(scene, &recon, Ok(&index), &sources(false, true));
    assert_eq!(searched(&report, 0), (2, 2, vec![2, FIFTH]));
    assert_eq!(by_source(&report, 0), (0, 2, 0, 0));
    assert_eq!(images_of(&out, 0), [0, 1, 2, FIFTH]);
    assert_eq!(report.sift_index_skipped, None);
    assert_eq!(
        (
            report.added_by_geometry,
            report.added_by_sift_index,
            report.added_by_both,
            report.source_disagreements
        ),
        (0, 2, 0, 0)
    );

    // The point's own observations sit where they sat, and each added one
    // where the photograph shows the patch, which with the poses right is the
    // patch centre's projection.
    for image in [0, 1] {
        assert_eq!(keypoint_in(&out, 0, image), keypoint_in(&recon, 0, image));
    }
    for image in [2, FIFTH] {
        let off = off_projection(scene, &out, 0, image);
        assert!(off < 0.3, "image {image} is {off} px off");
    }
    let (before, after) = (record_of(&recon, 0), record_of(&out, 0));
    assert_eq!(after.point.position, before.point.position);
    assert_eq!(after.patch_bitmap, before.patch_bitmap);

    // With the keypoints of image 2 planted 50 px from where the image
    // shows them, the index proposes image 2 there, and the evaluation
    // leaves it out: a descriptor match alone adds nothing.
    let index = five_view_index(Some((2, 50.0)));
    let (out, report) = expand_with(scene, &recon, Ok(&index), &sources(false, true));
    assert_eq!(searched(&report, 0), (2, 1, vec![FIFTH]));
    assert_eq!(images_of(&out, 0), [0, 1, FIFTH]);

    // A bar no image's matches reach gives no candidate.
    let mut strict = sources(false, true);
    strict.sift_index.min_inliers = PLANTED + 1;
    let (out, report) = expand_with(scene, &recon, Ok(&index), &strict);
    assert_eq!(searched(&report, 0), (0, 0, vec![]));
    assert!(record_of(&out, 0).agrees_with(&record_of(&recon, 0)));
}

/// The index's rows are matched to the value's images by name. Rows in the
/// value's order give the run that taking a row for its image gives; rows in
/// another order, with one of no image of the value and without one for the
/// image behind, add the same images at the same places.
#[test]
fn the_index_s_rows_are_read_as_the_images_of_the_same_names() {
    let scene = scene();
    let recon = point_value(scene);
    let options = sources(false, true);
    let content = |out: &SfmrReconstruction| out.content_xxh128().expect("hashes").content_xxh128;
    let mut index = five_view_index(None);
    let (by_name, report) = expand_with(scene, &recon, Ok(&index), &options);
    index.rows = SiftIndexRows::in_order(&index.forest);
    let (in_order, in_order_report) = expand_with(scene, &recon, Ok(&index), &options);
    assert_eq!(report, in_order_report);
    assert_eq!(content(&by_name), content(&in_order));

    // Row 1 is of an image 9 that sees what image 2 sees.
    let images = scene.len();
    let row_images = [FIFTH as usize, 9, 2, 0, 1];
    let moved = planted_index_of(
        &row_images,
        images,
        &surface_points(WORLD, 0.4),
        |image, p| scene.project(if image == 9 { 2 } else { image }, p),
    );
    let (out, moved_report) = expand_with(scene, &recon, Ok(&moved), &options);
    assert_eq!(searched(&moved_report, 0), (2, 2, vec![2, FIFTH]));
    assert_eq!(images_of(&out, 0), [0, 1, 2, FIFTH]);
    for image in [2, FIFTH] {
        let (got, want) = (keypoint_in(&out, 0, image), keypoint_in(&by_name, 0, image));
        let apart = (got[0] - want[0]).hypot(got[1] - want[1]);
        assert!(apart < 0.01, "image {image} is {apart} px apart");
    }
}

#[test]
fn the_index_s_candidate_is_added_where_the_photograph_shows_the_patch() {
    // The index's keypoints of image 2 are 4 px from where the image shows
    // them, so its warp puts the patch that far off, and the observation is
    // added on the patch.
    let scene = scene();
    let recon = point_value(scene);
    let index = five_view_index(Some((2, 4.0)));
    let (out, report) = expand_with(scene, &recon, Ok(&index), &sources(false, true));
    assert_eq!(by_source(&report, 0), (0, 2, 0, 0));
    let off = off_projection(scene, &out, 0, 2);
    assert!(off < 0.3, "{off} px off");
    assert_eq!((report.added_moved, report.added_sift_index_moved), (0, 1));
    let moved = report.largest_sift_index_move_px;
    assert!((3.0..5.0).contains(&moved), "moved {moved} texels");
    assert_eq!(
        report.sift_index_placement_text(),
        Some(format!("1 moved {moved:.1} texels"))
    );

    // The geometry finds the same place from the same start, so with both
    // sources the image has the geometry's candidate alone, and nothing of
    // the index's own is added.
    let (both, report) = expand_with(scene, &recon, Ok(&index), &sources(true, true));
    assert_eq!(by_source(&report, 0), (0, 0, 2, 0));
    assert_eq!(report.added_sift_index_moved, 0);
    assert!(off_projection(scene, &both, 0, 2) < 0.3);
}

#[test]
fn an_image_both_sources_propose_is_added_at_the_index_s_place_where_only_that_place_holds() {
    // The fifth camera's pose is wrong by 16 px. At bars of zero the
    // geometry admits the fifth image at the best match within 6 texels of
    // the patch centre's projection, where the photograph does not show the
    // patch, and a run of the geometry alone leaves it out.
    let scene = misplaced_scene();
    let recon = point_value(scene);
    let index = five_view_index(None);
    let mut options = sources(true, false);
    options.geometry.min_relative_zncc = 0.0;
    options.geometry.min_relative_zncc_long_move = 0.0;
    let (alone, alone_report) = expand_with(scene, &recon, Ok(&index), &options);
    assert_eq!(searched(&alone_report, 0), (2, 1, vec![2]));
    assert_eq!(images_of(&alone, 0), [0, 1, 2]);

    // The index proposes the same image where the photograph shows the
    // patch. The two places are within the 40 px that the sources may be
    // apart and agree, so the image is one candidate that both proposed. It
    // has a candidate observation at each place, and the evaluation takes in
    // the one at the index's.
    options.sift_index.enabled = true;
    let (out, report) = expand_with(scene, &recon, Ok(&index), &options);
    assert_eq!(searched(&report, 0), (2, 2, vec![2, FIFTH]));
    assert_eq!(by_source(&report, 0), (0, 0, 2, 0));
    assert_eq!(images_of(&out, 0), [0, 1, 2, FIFTH]);
    let off = off_projection(scene, &out, 0, FIFTH);
    assert!((15.0..17.0).contains(&off), "the fifth is {off} px off");
    assert!(off_projection(scene, &out, 0, 2) < 0.1);
}

#[test]
fn both_sources_add_what_either_finds_and_count_what_they_agree_on() {
    // With every pose right the two sources propose the same two images in
    // front at the same places.
    let scene = scene();
    let recon = point_value(scene);
    let index = five_view_index(None);
    let (out, report) = expand_with(scene, &recon, Ok(&index), &sources(true, true));
    assert_eq!(searched(&report, 0), (2, 2, vec![2, FIFTH]));
    assert_eq!(by_source(&report, 0), (0, 0, 2, 0));
    // The index's search starts from the projection too, so it finds the
    // geometry's places, and the record is the one a run of the geometry alone
    // writes.
    let (alone, alone_report) = expand_with(scene, &recon, Ok(&index), &sources(true, false));
    assert_eq!(searched(&alone_report, 0), (2, 2, vec![2, FIFTH]));
    assert_eq!(by_source(&alone_report, 0), (2, 0, 0, 0));
    assert!(record_of(&out, 0).agrees_with(&record_of(&alone, 0)));
    assert!(off_projection(scene, &out, 0, 2) < 0.1);

    // With the fifth camera's pose wrong, the geometry does not admit the
    // fifth image and the index finds it, where the photograph shows the
    // patch: 16 px from the point's projection.
    let scene = misplaced_scene();
    let recon = point_value(scene);
    let (alone, alone_report) = expand_with(scene, &recon, Ok(&index), &sources(true, false));
    assert_eq!(images_of(&alone, 0), [0, 1, 2]);
    assert_eq!(by_source(&alone_report, 0), (1, 0, 0, 0));
    let (out, report) = expand_with(scene, &recon, Ok(&index), &sources(true, true));
    assert_eq!(searched(&report, 0), (2, 2, vec![2, FIFTH]));
    assert_eq!(by_source(&report, 0), (0, 1, 1, 0));
    assert_eq!(images_of(&out, 0), [0, 1, 2, FIFTH]);
    let off = off_projection(scene, &out, 0, FIFTH);
    assert!((15.0..17.0).contains(&off), "the fifth is {off} px off");
    assert_eq!(
        (
            report.added,
            report.added_by_geometry,
            report.added_by_sift_index,
            report.added_by_both
        ),
        (2, 0, 1, 1)
    );
}

#[test]
fn an_image_the_sources_place_apart_is_a_disagreement_added_where_the_evaluation_takes_it() {
    // The index's keypoints of image 2 are 50 px from where the image shows
    // them, further than the 40 px of reprojection error a track takes in,
    // so the two sources propose image 2 at places they disagree on. Both
    // places are judged: the index's is left out, the geometry's is added,
    // and the observation counts as the geometry's.
    let scene = scene();
    let recon = point_value(scene);
    let index = five_view_index(Some((2, 50.0)));
    let (out, report) = expand_with(scene, &recon, Ok(&index), &sources(true, true));
    assert_eq!(searched(&report, 0), (2, 2, vec![2, FIFTH]));
    assert_eq!(by_source(&report, 0), (1, 0, 1, 1));
    assert_eq!(report.source_disagreements, 1);
    assert!(off_projection(scene, &out, 0, 2) < 0.1);

    // 30 px apart is inside the bar: the two agree, and the image is added
    // at the geometry's place, the one of the two the evaluation takes in.
    let index = five_view_index(Some((2, 30.0)));
    let (out, report) = expand_with(scene, &recon, Ok(&index), &sources(true, true));
    assert_eq!(by_source(&report, 0), (0, 0, 2, 0));
    assert_eq!(report.source_disagreements, 0);
    assert!(off_projection(scene, &out, 0, 2) < 0.1);
    // Image 2 is one candidate image, with a candidate at each place.
    assert_eq!(searched(&report, 0), (2, 2, vec![2, FIFTH]));
}

#[test]
fn the_sources_are_apart_by_the_projection_and_not_by_the_place_the_geometry_found() {
    // The fifth camera is turned by 4 px, and the index's keypoints there are
    // planted 38 px past the patch, away from its projection: 38 px from the
    // place the geometry finds, and 42 px from the projection. The evaluation
    // judges a reprojection error from the projection, against 40 px, so the
    // two disagree.
    let mut turned = five_views();
    turned.misplace_camera(FIFTH as usize, 0.02, 0.0);
    let past = scene().project(FIFTH as usize, WORLD)[0] - turned.project(FIFTH as usize, WORLD)[0];
    assert!((3.0..5.0).contains(&past.abs()), "{past}");
    let recon = point_value(&turned);
    let index = five_view_index(Some((FIFTH as usize, 38.0 * past.signum())));
    let (_, report) = expand_with(&turned, &recon, Ok(&index), &sources(true, true));
    assert_eq!(by_source(&report, 0), (1, 0, 1, 1));
}

#[test]
fn the_sources_are_apart_by_the_place_the_index_s_search_found_and_not_by_its_warp() {
    // The fifth camera is turned by 38 px, and the index's keypoints there are
    // planted 4 px past the patch, away from its projection: the warp's pixel
    // is 42 px from the projection, over the 40 px the sources may be apart,
    // and the patch, which the search finds from that pixel, is 38 px from
    // it. At bars of zero the geometry proposes the image too.
    let mut turned = five_views();
    turned.misplace_camera(FIFTH as usize, 0.1877, 0.0);
    let past = scene().project(FIFTH as usize, WORLD)[0] - turned.project(FIFTH as usize, WORLD)[0];
    assert!((37.5..38.5).contains(&past.abs()), "{past}");
    let recon = point_value(&turned);
    let index = five_view_index(Some((FIFTH as usize, 4.0 * past.signum())));
    let mut options = sources(true, true);
    options.geometry.min_relative_zncc = 0.0;
    options.geometry.min_relative_zncc_long_move = 0.0;
    let (out, report) = expand_with(&turned, &recon, Ok(&index), &options);
    // The fifth image is added at the index's place, and counts as both's.
    assert_eq!(by_source(&report, 0), (0, 0, 2, 0));
    let off = off_projection(&turned, &out, 0, FIFTH);
    assert!((37.5..38.5).contains(&off), "the fifth is {off} px off");
    assert_eq!(report.added_sift_index_moved, 1);
}

#[test]
fn a_run_with_no_index_asks_the_geometry_alone_and_says_why() {
    let scene = misplaced_scene();
    let recon = three_point_value(scene);
    let (off, off_report) = expand_with(
        scene,
        &recon,
        Err(SiftIndexAbsent::NotBuilt),
        &sources(true, false),
    );
    assert_eq!(off_report.sift_index_skipped, None);
    assert_eq!(off_report.added, 1);
    for why in [SiftIndexAbsent::NotBuilt, SiftIndexAbsent::NoFeatures] {
        // With the geometry on, the run is the geometry's.
        let (out, report) = expand_with(scene, &recon, Err(why), &sources(true, true));
        assert_eq!(report.sift_index_skipped, Some(why));
        assert_eq!(report.points, off_report.points);
        assert_eq!(
            out.content_xxh128().expect("hashes").content_xxh128,
            off.content_xxh128().expect("hashes").content_xxh128
        );

        // With the index the one source on, nothing is asked and nothing
        // changes: the points with an observation and a patch are searched
        // and have no candidate.
        let (out, report) = expand_with(scene, &recon, Err(why), &sources(false, true));
        assert_eq!(report.sift_index_skipped, Some(why));
        assert_eq!(
            (report.searched, report.candidates, report.added),
            (2, 0, 0)
        );
        assert_eq!(report.skipped.no_patch_frame, 1);
        assert_eq!(
            out.content_xxh128().expect("hashes").content_xxh128,
            recon.content_xxh128().expect("hashes").content_xxh128
        );
    }
    let values = off_report.to_value();
    assert!(values["sift_index_skipped"].is_null());
    let (_, report) = expand_with(
        scene,
        &recon,
        Err(SiftIndexAbsent::NoFeatures),
        &sources(true, true),
    );
    let values = report.to_value();
    ExpandTrackViewsReport::schema()
        .check_values(&values)
        .expect("the values fit the schema");
    assert_eq!(values["sift_index_skipped"], "no_features");
    assert_eq!(values["added_by_geometry"], 1);
    assert_eq!(values["points"][0]["outcome"]["added_by_geometry"], 1);
    assert_eq!(values["points"][0]["outcome"]["source_disagreements"], 0);
}

#[test]
fn the_by_source_counts_of_the_points_add_up_to_the_totals() {
    // Three points over the scene with the fifth pose wrong: the first
    // gains image 2 from both sources and the fifth from the index, the
    // second, which observes image 2, the fifth from the index, and the
    // third has no patch frame.
    let scene = misplaced_scene();
    let recon = three_point_value(scene);
    let index = five_view_index(None);
    let (out, report) = expand_with(scene, &recon, Ok(&index), &sources(true, true));
    assert_eq!(by_source(&report, 0), (0, 1, 1, 0));
    assert_eq!(by_source(&report, 1), (0, 1, 0, 0));
    assert_eq!(images_of(&out, 1), [0, 1, 2, FIFTH]);
    assert_eq!(
        report.point(2).expect("a status").outcome,
        ExpandTrackViewsOutcome::Skipped {
            why: ExpandTrackViewsSkip::NoPatchFrame
        }
    );
    let mut sums = (0, 0, 0, 0);
    for p in 0..2 {
        let (geometry, sift_index, both, disagreements) = by_source(&report, p);
        let (_, added, _) = searched(&report, p);
        assert_eq!(added, geometry + sift_index + both, "point {p}");
        sums.0 += geometry;
        sums.1 += sift_index;
        sums.2 += both;
        sums.3 += disagreements;
    }
    assert_eq!(
        sums,
        (
            report.added_by_geometry,
            report.added_by_sift_index,
            report.added_by_both,
            report.source_disagreements
        )
    );
    assert_eq!(sums, (0, 2, 1, 0));
    assert_eq!(report.added, 3);
    // No observation a point had is removed or moved.
    for p in 0..2 {
        for image in images_of(&recon, p) {
            assert_eq!(
                keypoint_in(&out, p, image),
                keypoint_in(&recon, p, image),
                "point {p} image {image}"
            );
        }
    }
    assert!(record_of(&out, 2).agrees_with(&record_of(&recon, 2)));
}

#[test]
fn the_index_finds_a_view_of_a_point_at_infinity() {
    // The far plane of the bearing test, with thirty of its points indexed
    // at their projections. The index alone finds the fourth image, and the
    // point is written as the bearing it was.
    let centers: Vec<[f64; 3]> = (0..4).map(|k| [f64::from(k) * 0.05, 0.0, 0.0]).collect();
    let far_plane = |c: [f64; 3], d: [f64; 3]| {
        let t = (FAR - c[2]) / d[2];
        128.0 + texture(c[0] + d[0] * t, c[1] + d[1] * t, 30.0, FAR / DISTANCE)
    };
    let middle = Point3::new(0.0, 0.0, FAR);
    let scene = Scene::looking_at(&centers, middle, camera(), far_plane);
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
    let index = planted_index(
        scene.len(),
        &surface_points(middle, 0.4 * FAR / DISTANCE),
        |image, p| scene.project(image, p),
    );
    let (out, report) = expand_with(&scene, &recon, Ok(&index), &sources(false, true));
    assert_eq!(searched(&report, 0), (1, 1, vec![3]));
    assert_eq!(by_source(&report, 0), (0, 1, 0, 0));
    assert_eq!(images_of(&out, 0), [0, 1, 2, 3]);
    let (before, after) = (record_of(&recon, 0), record_of(&out, 0));
    assert_eq!(after.point.w, 0.0);
    assert_eq!(after.point.position, before.point.position);
    assert_eq!(out.point_set.infinity_point_count, 1);
    for image in [0, 1, 2] {
        assert_eq!(keypoint_in(&out, 0, image), keypoint_in(&recon, 0, image));
    }
}

#[test]
fn an_index_of_other_images_is_refused_and_a_run_with_one_stops_when_cancelled() {
    let scene = misplaced_scene();
    let recon = three_point_value(scene);
    let run = |index: &PlantedIndex, progress: &Progress<'_>| {
        expand_track_views(
            &recon,
            &scene.views(),
            &RegionPool::for_kernel_call(),
            Ok(index.source()),
            &sources(false, true),
            progress,
        )
    };

    // An index over four images, for a value of five.
    let four = planted_index(4, &surface_points(WORLD, 0.4), |image, p| {
        scene.project(image, p)
    });
    assert_eq!(
        run(&four, &Progress::none()).err(),
        Some(ExpandTrackViewsError::SiftIndexImages {
            keypoints: 4,
            forest: 4,
            expected: 5
        })
    );
    // One with a row for none of the value's images.
    let mut foreign = five_view_index(None);
    foreign.rows = SiftIndexRows::new(&foreign.forest, &["a.jpg", "b.jpg", "c.jpg", "d", "e"]);
    assert_eq!(
        run(&foreign, &Progress::none()).err(),
        Some(ExpandTrackViewsError::SiftIndexImages {
            keypoints: 5,
            forest: 0,
            expected: 5
        })
    );
    // Keypoints of four images beside a forest over five.
    let mut short = five_view_index(None);
    short.keypoints.pop();
    assert_eq!(
        run(&short, &Progress::none()).err(),
        Some(ExpandTrackViewsError::SiftIndexImages {
            keypoints: 4,
            forest: 5,
            expected: 5
        })
    );

    // Cancelled before it started, and part way: on one thread the first
    // point counted asks the run to stop, and no point after it is expanded.
    let index = five_view_index(None);
    let stop = AtomicBool::new(true);
    assert_eq!(
        run(&index, &Progress::none().cancelled_by(&stop)).err(),
        Some(ExpandTrackViewsError::Cancelled)
    );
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
        .install(|| run(&index, &Progress::to(&sink).cancelled_by(&stop)))
        .err();
    assert_eq!(refused, Some(ExpandTrackViewsError::Cancelled));
    assert_eq!(counted.load(Ordering::Relaxed), 1);
    // Not stopped, the same run adds the views.
    let (_, report) = run(&index, &Progress::none()).expect("the run expands");
    assert_eq!(report.added, 3);
}

/// How far left of the first panorama's seam [`seam_scene`]'s point
/// projects, in px.
const SEAM_LEFT_PX: f64 = 2.0;

/// How far right of where the first panorama shows them [`seam_index`]
/// plants its keypoints, in px.
const SEAM_SHIFT_PX: f64 = 20.0;

/// Three full panoramas with the textured plane straight behind them, and a
/// point of the plane. The first camera's seam, where its photograph's left
/// and right edges meet, is 2 px to the right of the point, and the seams of
/// the other two are 60 px from it.
fn seam_scene() -> (Scene, Point3<f64>) {
    let centers = [[1e-4, 0.0, 0.0], [1.5, 0.25, 0.0], [-1.5, -0.55, 0.0]];
    let scene = Scene::panoramas(&centers, PLANE_Z, std::f64::consts::PI);
    (scene, Point3::new(-0.05, 0.0, PLANE_Z))
}

/// An index of `scene` whose thirty points are all across the first camera's
/// seam from `at`, each at its projection in every image, with those of the
/// first image moved [`SEAM_SHIFT_PX`] further from the seam. The warp into
/// the first image is fitted to keypoints right of the seam, so it carries an
/// observation of `at` to a pixel right of the seam as well.
fn seam_index(scene: &Scene, at: Point3<f64>) -> PlantedIndex {
    let beside = Point3::new(at.x + 0.5, at.y, at.z);
    planted_index(scene.len(), &surface_points(beside, 0.4), |image, p| {
        let [x, y] = scene.project(image, p);
        if image == 0 {
            assert!((0.0..40.0).contains(&x), "a keypoint at x = {x}");
            [x + SEAM_SHIFT_PX, y]
        } else {
            [x, y]
        }
    })
}

#[test]
fn places_a_few_pixels_apart_across_a_panorama_s_seam_agree() {
    // The point is observed by the second and third panoramas. The geometry
    // finds the first at the point's projection, 2 px inside the
    // photograph's right edge. The index's keypoints are planted 20 px on,
    // and the warp fitted to them carries the observation to about 17.5 px
    // inside the left edge. That is 23 texels from the projection, so the
    // index's search starts there, and with a reach of 6 texels the best
    // match it finds, about 13 px inside the left edge, is across the seam
    // too. The two places are about 15 px apart the shorter way round the
    // panorama, as a reprojection error is measured, and about 1009 px apart
    // as a plain difference of pixels, which is over the 40 px the sources may
    // be apart and agree.
    let (scene, at) = seam_scene();
    let projection = scene.project(0, at);
    let left_of_seam = f64::from(PANORAMA_W) - projection[0];
    assert!(
        (left_of_seam - SEAM_LEFT_PX).abs() < 0.1,
        "the point is {left_of_seam} px left of the seam"
    );
    let patch =
        OrientedPatch::from_center_normal(at, normal(), Vector3::new(0.0, 1.0, 0.0), [HALF, HALF]);
    let recon = with_rendered_columns(
        fixture_of(&scene, at, 1.0, &[1, 2], &patch),
        &scene,
        BITMAP_R,
    );
    let index = seam_index(&scene, at);
    let (out, report) = expand_with(&scene, &recon, Ok(&index), &sources(true, true));
    assert_eq!(searched(&report, 0), (1, 1, vec![0]));
    // Both proposed the image, at places that agree.
    assert_eq!(by_source(&report, 0), (0, 0, 1, 0));
    assert_eq!((report.added_by_both, report.source_disagreements), (1, 0));
    // The place taken in is the geometry's, where the photograph shows the
    // patch.
    assert_eq!(images_of(&out, 0), [0, 1, 2]);
    let [x, y] = keypoint_in(&out, 0, 0).map(f64::from);
    let off = (x - projection[0]).hypot(y - projection[1]);
    assert!(off < 0.2, "the observation is {off} px off the projection");
}
