// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The bench on full panoramas, where the plane is ahead of every camera and
//! where it is straight behind, across the seam at which the left and right
//! edges meet. The two captures hold the same pixels half a width apart, so
//! what is read off one is read off the other.

use nalgebra::{Point3, Vector3};

use super::scene::{fixture_of, fixture_points, Scene, PANORAMA_W, PLANE_Z, WORLD};
use super::*;
use crate::bench::fit::projected_size_px;
use crate::bench::track_at_pixel::tests::matches_file;
use crate::bench::track_at_pixel::{
    build_track_at_pixel, CascadeMember, MatchesClusters, StageRecord, TrackAtPixelOptions,
    TrackAtPixelSources,
};

/// The width of the photographs.
const WIDTH: f64 = PANORAMA_W as f64;

/// The centres of three cameras whose seams are at or near [`WORLD`]:
/// from the first, [`WORLD`] is on the seam to within a hundredth of a pixel.
const CENTERS: [[f64; 3]; 3] = [[1e-4, 0.0, 0.0], [0.45, 0.25, 0.0], [-0.3, -0.55, 0.0]];

/// The captures with the plane ahead and with it behind.
fn ahead_and_behind() -> [Scene; 2] {
    [0.0, std::f64::consts::PI].map(|turn| Scene::panoramas(&CENTERS, PLANE_Z, turn))
}

/// A square facing the cameras round `center`, `half` to a side.
fn square(center: Point3<f64>, half: f64) -> OrientedPatch {
    OrientedPatch::from_center_normal(
        center,
        Vector3::new(0.0, 0.0, -1.0),
        Vector3::new(0.0, 1.0, 0.0),
        [half, half],
    )
}

#[test]
fn a_patch_across_the_seam_is_the_size_it_is_ahead() {
    let [ahead, behind] = ahead_and_behind();
    let patch = square(WORLD, 0.4);
    let corner =
        |scene: &Scene, s: f64| scene.project(0, patch.corner_homogeneous(s, 0.0).0.into());
    assert!((corner(&behind, 1.0)[0] - corner(&behind, -1.0)[0]).abs() > 0.9 * WIDTH);
    for (a, b) in ahead.views().iter().zip(&behind.views()) {
        let (a, b) = (projected_size_px(&patch, a), projected_size_px(&patch, b));
        let (a, b) = (a.expect("it projects"), b.expect("it projects"));
        assert!((10.0..20.0).contains(&a), "{a}");
        assert!((a - b).abs() < 1e-9, "{a} ahead, {b} behind");
    }
}

/// A track built from what is round a pixel beside the seam, by each member that
/// reads points or clusters, is the one built where the seam is on the far side.
///
/// The first camera's seam is between the queried place and the nearest point
/// and cluster to it, 4 px from each side. Querying that camera's photograph
/// crosses the seam where the pixel is, and querying the second's crosses it
/// where the pixel is carried to.
#[test]
fn a_track_at_a_pixel_beside_the_seam_is_the_track_ahead() {
    let mut grid: Vec<Point3<f64>> = [-0.45, -0.25, -0.05, 0.4, 0.6]
        .into_iter()
        .flat_map(|x| (-2..=2).map(move |j| Point3::new(x, 0.2 * f64::from(j), PLANE_Z)))
        .collect();
    let held_out = grid.len() as u32;
    let place = Point3::new(0.1, 0.0, PLANE_Z);
    grid.push(place);
    let names = ["image_0.jpg", "image_1.jpg", "image_2.jpg"];
    let scenes = ahead_and_behind();
    let members = [
        CascadeMember::Clusters,
        CascadeMember::Transfer,
        CascadeMember::Sweep,
    ];
    for (member, image) in members.into_iter().flat_map(|m| [(m, 0), (m, 1)]) {
        let member_and_image = (member, image);
        let built = scenes.each_ref().map(|scene| {
            let mut edited = EditedReconstruction::new(Arc::new(fixture_points(scene, &grid)));
            edited.delete_point(held_out).expect("the point is live");
            let cluster = (0..3)
                .map(|i| {
                    let p = scene.project(i as usize, Point3::new(-0.1, 0.0, PLANE_Z));
                    (i, p.map(|v| v as f32), u8::from(i != image))
                })
                .collect();
            let file = matches_file(&names, &[cluster], 4.0, true);
            let clusters = MatchesClusters::new(&file, &names).expect("a cluster file");
            let sources = TrackAtPixelSources {
                sift_index: None,
                clusters: Some(&clusters),
            };
            let options = TrackAtPixelOptions {
                members: vec![member],
                ..TrackAtPixelOptions::default()
            };
            let (track, report) = build_track_at_pixel(
                &edited,
                &scene.views(),
                &RegionPool::for_kernel_call(),
                &sources,
                image,
                scene.project(image as usize, place),
                &options,
                &Progress::none(),
            )
            .unwrap_or_else(|e| panic!("{member_and_image:?} builds a track: {e}"));
            assert_eq!(track.verdict_counts().0, 3, "{member_and_image:?}");
            // A cluster and an affine map carry the pixel to both of the other
            // photographs, over the seam of the one it crosses.
            let tried = report.stages.iter().find_map(|stage| match stage {
                StageRecord::Candidates { tried } => tried.first(),
                _ => None,
            });
            if member != CascadeMember::Sweep {
                let carried = tried.map(|candidate| candidate.sightings);
                assert_eq!(carried, Some(2), "{member_and_image:?}");
            }
            let payload = track.track().expect("a track");
            let half = payload.patch_frame.as_ref().expect("a patch").half_extent[0];
            (payload.position.expect("a finite point"), half)
        });
        let [(p, half), (q, half_behind)] = built;
        let off = (p - place).norm();
        assert!(
            off < 0.05,
            "{member_and_image:?}: the point is {off} from the one held out"
        );
        assert!(
            (p - q).norm() < 5e-3,
            "{member_and_image:?}: {p} ahead, {q} behind"
        );
        assert!(
            (half_behind / half - 1.0).abs() < 1e-2,
            "{member_and_image:?}: {half} {half_behind}"
        );
    }
}

/// The step that grows a plane reads the keypoints' shifts and each view's
/// scale in pixels, so a tilted patch across the seam comes back to the plane
/// as one ahead does.
#[test]
fn a_grown_plane_across_the_seam_is_the_plane_ahead() {
    let turned = scenes_grown_normal();
    let truth = Vector3::new(0.0, 0.0, -1.0);
    for n in turned {
        let off = n.dot(&truth).clamp(-1.0, 1.0).acos().to_degrees();
        assert!(off < 1.0, "{off} degrees off the plane");
    }
    let apart = turned[0]
        .dot(&turned[1])
        .clamp(-1.0, 1.0)
        .acos()
        .to_degrees();
    assert!(apart < 0.05, "{apart} degrees apart");
}

/// The normal the grown plane step ends at from one tilted by 8 degrees, with
/// the plane ahead and with it behind.
fn scenes_grown_normal() -> [Vector3<f64>; 2] {
    ahead_and_behind().map(|scene| {
        let edited = EditedReconstruction::new(Arc::new(fixture_of(
            &scene,
            WORLD,
            1.0,
            &[0, 1, 2],
            &square(WORLD, 0.4),
        )));
        let (bench, label) = bench_with_point(&edited, 0);
        let tilt = nalgebra::Rotation3::from_axis_angle(&Vector3::y_axis(), 8f64.to_radians());
        let track = track_of(&bench, &label);
        let (track, _) = tilt_patch(&track, &edited, tilt * Vector3::new(0.0, 0.0, -1.0))
            .expect("a finite track");
        let (next, _) = grown_plane_normal(
            &track,
            &edited,
            &scene.views(),
            &RegionPool::for_kernel_call(),
            &GrownPlaneNormalOptions::default(),
            &Progress::none(),
        )
        .expect("the step runs");
        patch_frame_of(&next).normal()
    })
}

/// A cluster's sighting beside the seam, its edge dragged to a pixel past the
/// photograph's edge or to the same pixel at the other edge: both are the one
/// place, and the patch grows by the pointer's distance, not by a width.
#[test]
fn a_cluster_resized_across_the_seam_grows_by_the_pointer_s_distance() {
    let scene = &ahead_and_behind()[1];
    let edited = EditedReconstruction::new(Arc::new(fixture_of(
        scene,
        WORLD,
        1.0,
        &[0, 1],
        &square(WORLD, 0.4),
    )));
    let seed = ClusterSeed::from_pixel(0, "image_0", [WIDTH - 4.0, 250.0], 10.0);
    let (bench, report) =
        create_cluster(&Bench::default(), &seed).expect("a seed on the photograph");
    let track = track_of(&bench, &report.label);
    // The far edge, 10 px to the left of the seed, holds: the patch spans from
    // there to the pointer, 26 px or 34, about a middle at each side of the seam.
    for (pointer, half, middle) in [
        (WIDTH + 12.0, 13.0, WIDTH - 1.0),
        (12.0, 13.0, WIDTH - 1.0),
        (20.0, 17.0, 3.0),
    ] {
        let (next, report) = resize_patch_to_pixel(
            &track,
            &edited,
            Viewpoint::Observation(0),
            Edge::PlusU,
            [pointer, 250.0],
        )
        .expect("a pointer that names a size");
        assert_eq!(
            report.clamped_from, None,
            "nothing is past a panorama's side"
        );
        assert!((report.half - half).abs() < 1e-9, "{}", report.half);
        let site = next.observations[0].site().expect("placed");
        assert!((site[0] - middle).abs() < 1e-9, "{site:?}");
    }
    // Past the top there is nothing, so that is still a clamp.
    let camera = scene.views()[0].camera.clone();
    let (from, at) = clamp_to_photograph(&camera, [-3.0, -5.0]);
    assert_eq!(from, Some([-3.0, -5.0]));
    assert_eq!(at[0], WIDTH - 3.0);
    assert!((0.0..1.0).contains(&at[1]));
}
