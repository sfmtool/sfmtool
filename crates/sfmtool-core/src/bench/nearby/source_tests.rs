// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The matching sources, decided against the bench's synthetic capture:
//! pinhole cameras looking down world `+z` at a textured plane, with a grid of
//! points on it that every camera sees at its exact projection. One point is
//! deleted from the version and the query is made at its pixel, the way the
//! harness holds a point out. The other sources are decided on the same
//! plane seen by four cameras, with clusters, keypoints and descriptors placed
//! at the point's exact projections.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nalgebra::{Point3, Vector3};
use ndarray::{Array2, Array3};

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use sfmtool_sift_format::{
    write_sift, FeatureToolMetadata, SiftContentHash, SiftData, SiftError, SiftMetadata,
    SIFT_FORMAT_VERSION,
};

use crate::bench::sift_index::SiftIndexRows;
use crate::bench::tests::scene::{
    edited as scene_edited, fixture_points, Scene, PANORAMA_W, PLANE_Z,
};
use crate::bench::track_at_pixel::tests::matches_file;
use crate::bench::track_at_pixel::{
    MatchesClusters, SiftIndexSource, ViewCamera, STATUS_KEPT, STATUS_REFERENCE,
    STATUS_REJECTED_LOW_ZNCC, STATUS_REJECTED_SHIFT, STATUS_REJECTED_UNLOCALIZABLE_CELLS,
};
use crate::camera::sampler::RegionPool;
use crate::camera::{CameraIntrinsics, CameraModel};
use crate::features::kdforest::{
    FeatureGeometry, FeatureOrigin, ImageKeypoints, KdForestParams, KdForestU8, KdfOpenOptions,
    KdfSiftSources, KdfWorkspaceContents, KdfWorkspaceMetadata, KdfWriteOptions, LazyKdForestU8,
};
use crate::geometry::RigidTransform;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::{Event, Progress};
use crate::reconstruction::data::SfmrReconstruction;
use crate::reconstruction::edited::EditedReconstruction;

use super::candidate::same_sightings;
use super::*;

/// The grid's point at the middle, which the queries hold out.
const HELD_OUT: u32 = 12;

/// A five-by-five grid of points on the plane, 0.3 apart, which all three of
/// the scene's cameras see.
fn grid() -> Vec<Point3<f64>> {
    (-2..=2)
        .flat_map(|j| (-2..=2).map(move |i| Point3::new(0.3 * i as f64, 0.3 * j as f64, PLANE_Z)))
        .collect()
}

/// `recon` as a version with the middle point deleted.
fn held_out(recon: SfmrReconstruction) -> EditedReconstruction {
    let mut edited = EditedReconstruction::new(Arc::new(recon));
    edited.delete_point(HELD_OUT).expect("the point is live");
    edited
}

/// Where the held-out point sits in image 0.
fn held_out_pixel(scene: &Scene) -> [f64; 2] {
    scene.project(0, grid()[HELD_OUT as usize])
}

// ---- The reconstruction's own points -----------------------------------------

#[test]
fn the_points_observed_near_the_pixel_are_found_nearest_first() {
    let scene = Scene::new();
    let edited = held_out(fixture_points(&scene, &grid()));
    let views = scene.views();
    let pixel = held_out_pixel(&scene);
    let found = nearby_points(
        &edited,
        &views,
        0,
        pixel,
        &PointsOptions::default(),
        &Progress::none(),
    )
    .expect("the query is valid");

    // The grid is 12 px apart in image 0: the eight around the held-out point
    // are within 40 px, and the cap keeps eight.
    assert_eq!(found.len(), 8);
    assert!(found.iter().all(|c| c.point != Some(HELD_OUT)));
    assert!(found
        .windows(2)
        .all(|w| w[0].distance_px <= w[1].distance_px));
    let first = &found[0];
    assert!((first.distance_px - 12.0).abs() < 1e-3);
    assert_eq!(first.source, NearbySource::Points);
    assert_eq!(first.id, first.point);
    let point = grid()[first.point.unwrap() as usize];
    assert!((first.position - point.coords).norm() < 1e-12);
    // Every camera sees it, the queried image's sighting first, at the pixel
    // the candidate sits at.
    assert_eq!(first.n_views(), 3);
    assert_eq!(first.image(), 0);
    assert_eq!(first.sightings[0].1, first.query_pixel);
    assert_eq!(first.errors_px.len(), 3);
    assert!(first.max_reproj_px < 1e-3);
    assert!((first.depth - PLANE_Z).abs() < 1e-9);
    assert!(first.max_ray_angle_deg > 5.0);
    // Its range holds its own distance.
    let t = first.ray_distance(&views).expect("image 0 is a view");
    let [near, far] = first.range(&views, 1.0).expect("image 0 is a view");
    assert!(near < t && t < far);
    // A queried image that is not a view is refused, not indexed.
    let mut stray = first.clone();
    stray.sightings[0].0 = 9;
    let refused = Err(DistanceRangeError::NoSuchImage {
        image: 9,
        image_count: 3,
    });
    assert_eq!(stray.ray_distance(&views), refused);
    assert_eq!(stray.range(&views, 1.0), refused.map(|_: f64| [0.0; 2]));

    // A smaller radius or cap keeps fewer.
    let options = PointsOptions {
        radius_px: 13.0,
        ..PointsOptions::default()
    };
    let four =
        nearby_points(&edited, &views, 0, pixel, &options, &Progress::none()).expect("valid");
    assert_eq!(four.len(), 4);
    let options = PointsOptions {
        max_points: 2,
        ..PointsOptions::default()
    };
    assert_eq!(
        nearby_points(&edited, &views, 0, pixel, &options, &Progress::none())
            .expect("valid")
            .len(),
        2
    );
}

#[test]
fn a_point_one_photograph_puts_elsewhere_is_left_out() {
    let scene = Scene::new();
    let mut recon = fixture_points(&scene, &grid());
    // The point just right of the held-out one, 3 px off in image 1.
    let moved = HELD_OUT + 1;
    let n = scene.len();
    match recon.point_set.keypoints_xy.as_mut() {
        Some(keypoints_xy) => {
            keypoints_xy[[moved as usize * n + 1, 0]] += 3.0;
        }
        None => unreachable!("the fixture embeds its keypoints"),
    }
    let edited = held_out(recon);
    let views = scene.views();
    let pixel = held_out_pixel(&scene);
    let options = PointsOptions {
        radius_px: 13.0,
        ..PointsOptions::default()
    };
    let found =
        nearby_points(&edited, &views, 0, pixel, &options, &Progress::none()).expect("valid");
    assert_eq!(found.len(), 3);
    assert!(found.iter().all(|c| c.point != Some(moved)));

    // A looser bar lets it back in, with its error.
    let options = PointsOptions {
        max_reproj_px: 4.0,
        ..options
    };
    let found =
        nearby_points(&edited, &views, 0, pixel, &options, &Progress::none()).expect("valid");
    let back = found
        .iter()
        .find(|c| c.point == Some(moved))
        .expect("within the looser bar");
    assert!((back.max_reproj_px - 3.0).abs() < 1e-3);
}

#[test]
fn points_with_too_few_observations_are_left_out() {
    let scene = Scene::new();
    let edited = held_out(fixture_points(&scene, &grid()));
    let views = scene.views();
    let options = PointsOptions {
        min_views: 4,
        ..PointsOptions::default()
    };
    let found = nearby_points(
        &edited,
        &views,
        0,
        held_out_pixel(&scene),
        &options,
        &Progress::none(),
    )
    .expect("valid");
    assert!(found.is_empty());
}

#[test]
fn a_point_at_infinity_is_found_as_a_bearing() {
    let scene = Scene::new();
    // One point, a direction every camera sees, observed where it projects.
    let direction = Point3::from(Vector3::new(0.01, -0.02, 1.0).normalize());
    let mut recon = fixture_points(&scene, &[direction]);
    recon.point_set.points[0].w = 0.0;
    recon.point_set.points[0].normal = Vector3::zeros();
    let Some(keypoints_xy) = recon.point_set.keypoints_xy.as_mut() else {
        unreachable!("the fixture embeds its keypoints");
    };
    for image in 0..scene.len() {
        let p = scene.project_homogeneous(image, direction, 0.0);
        keypoints_xy[[image, 0]] = p[0] as f32;
        keypoints_xy[[image, 1]] = p[1] as f32;
    }
    recon.rebuild_derived_fields();
    let edited = EditedReconstruction::new(Arc::new(recon));
    let views = scene.views();
    let pixel = scene.project_homogeneous(0, direction, 0.0);
    let found = nearby_points(
        &edited,
        &views,
        0,
        pixel,
        &PointsOptions::default(),
        &Progress::none(),
    )
    .expect("the query is valid");

    // Projected as a direction, it meets every observation, so it is kept,
    // as a bearing.
    assert_eq!(found.len(), 1);
    let c = &found[0];
    assert_eq!(c.point, Some(0));
    assert!(c.at_infinity);
    assert!((c.position - direction.coords).norm() < 1e-12);
    assert_eq!(c.n_views(), 3);
    assert_eq!(c.sightings[0].0, 0);
    assert!(c.max_reproj_px < 1e-3);
    assert_eq!(c.max_ray_angle_deg, 0.0);
    assert_eq!(c.depth, f64::INFINITY);
    assert_eq!(c.ray_distance(&views), Ok(f64::INFINITY));
}

#[test]
fn a_source_refuses_a_query_that_names_no_place() {
    let scene = Scene::new();
    let edited = held_out(fixture_points(&scene, &grid()));
    let views = scene.views();
    let options = PointsOptions::default();
    assert!(matches!(
        nearby_points(
            &edited,
            &views,
            7,
            [10.0, 10.0],
            &options,
            &Progress::none()
        ),
        Err(NearbySourceError::NoSuchImage { image: 7, .. })
    ));
    assert!(matches!(
        nearby_points(
            &edited,
            &views,
            0,
            [-1.0, 10.0],
            &options,
            &Progress::none()
        ),
        Err(NearbySourceError::PixelOffImage { .. })
    ));
    assert!(matches!(
        nearby_points(
            &edited,
            &views[..2],
            0,
            [10.0, 10.0],
            &options,
            &Progress::none()
        ),
        Err(NearbySourceError::InputMismatch { input: "views", .. })
    ));
}

// ---- The cluster-patches clusters --------------------------------------------

/// Four cameras a metre or so apart, all looking down world `+z`, so a
/// cluster can lose one bad member and keep three.
const FOUR: [[f64; 3]; 4] = [
    [-0.5, -0.3, 0.0],
    [0.45, 0.25, 0.0],
    [0.1, -0.55, 0.0],
    [0.3, 0.4, 0.0],
];

/// The point the clusters are built on, and where the query is made.
const ON_PLANE: Point3<f64> = Point3::new(0.05, -0.1, PLANE_Z);

/// A member at `world`'s projection in `image`, `off` px to the right, with
/// the `.matches` status `status`.
fn member(
    scene: &Scene,
    image: u32,
    world: Point3<f64>,
    off: f32,
    status: u8,
) -> (u32, [f32; 2], u8) {
    let p = scene.project(image as usize, world);
    (image, [p[0] as f32 + off, p[1] as f32], status)
}

fn four_names() -> Vec<String> {
    (0..4).map(|i| format!("image_{i}.jpg")).collect()
}

fn clusters_of(clusters: &[Vec<(u32, [f32; 2], u8)>]) -> MatchesClusters {
    let names = four_names();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    MatchesClusters::new(&matches_file(&names, clusters, 1.0, true), &names).expect("clusters")
}

#[test]
fn a_cluster_with_a_bad_member_keeps_the_good_ones() {
    let scene = Scene::from_centers(&FOUR, PLANE_Z);
    let views = scene.views();
    // The reference in image 1, the queried member in image 0, a kept member
    // in image 2 and one 8 px off in image 3.
    let clusters = clusters_of(&[vec![
        member(&scene, 1, ON_PLANE, 0.0, STATUS_REFERENCE),
        member(&scene, 0, ON_PLANE, 0.0, STATUS_KEPT),
        member(&scene, 2, ON_PLANE, 0.0, STATUS_KEPT),
        member(&scene, 3, ON_PLANE, 8.0, STATUS_KEPT),
    ]]);
    let pixel = scene.project(0, ON_PLANE);
    let found = nearby_cluster_tracks(
        &views,
        &clusters,
        0,
        pixel,
        &ClusterTracksOptions::default(),
        &Progress::none(),
    )
    .expect("valid");
    assert_eq!(found.len(), 1);
    let c = &found[0];
    assert_eq!(c.source, NearbySource::Clusters);
    assert_eq!(c.id, Some(0));
    assert_eq!(c.point, None);
    // The queried member first, then the rest in the order the file lists
    // them, without the bad one.
    let images: Vec<u32> = c.sightings.iter().map(|s| s.0).collect();
    assert_eq!(images, vec![0, 1, 2]);
    assert!(c.max_reproj_px < 1e-3);
    assert!((c.position - ON_PLANE.coords).norm() < 1e-4);
    assert!(c.distance_px < 1e-3);
    assert!((c.depth - PLANE_Z).abs() < 1e-4);

    // With the bad member within the bar, it stays.
    let options = ClusterTracksOptions {
        max_reproj_px: 20.0,
        ..ClusterTracksOptions::default()
    };
    let found = nearby_cluster_tracks(&views, &clusters, 0, pixel, &options, &Progress::none())
        .expect("valid");
    assert_eq!(found[0].n_views(), 4);
}

#[test]
fn a_cluster_whose_worst_member_is_the_queried_one_gives_nothing() {
    let scene = Scene::from_centers(&FOUR, PLANE_Z);
    let views = scene.views();
    let clusters = clusters_of(&[vec![
        member(&scene, 1, ON_PLANE, 0.0, STATUS_REFERENCE),
        member(&scene, 0, ON_PLANE, 8.0, STATUS_KEPT),
        member(&scene, 2, ON_PLANE, 0.0, STATUS_KEPT),
        member(&scene, 3, ON_PLANE, 0.0, STATUS_KEPT),
    ]]);
    let pixel = scene.project(0, ON_PLANE);
    let found = nearby_cluster_tracks(
        &views,
        &clusters,
        0,
        pixel,
        &ClusterTracksOptions::default(),
        &Progress::none(),
    )
    .expect("valid");
    assert!(found.is_empty());
}

#[test]
fn the_member_policy_decides_which_members_are_used() {
    let scene = Scene::from_centers(&FOUR, PLANE_Z);
    let views = scene.views();
    // Image 1 holds a kept member at the point and a rejected one 30 px away;
    // image 2's only member was rejected for its ZNCC, and image 3's by the
    // capped-cell gate at its refined shape.
    let clusters = clusters_of(&[vec![
        member(&scene, 0, ON_PLANE, 0.0, STATUS_REFERENCE),
        member(&scene, 1, ON_PLANE, 30.0, STATUS_REJECTED_SHIFT),
        member(&scene, 1, ON_PLANE, 0.0, STATUS_KEPT),
        member(&scene, 2, ON_PLANE, 0.0, STATUS_REJECTED_LOW_ZNCC),
        member(
            &scene,
            3,
            ON_PLANE,
            0.0,
            STATUS_REJECTED_UNLOCALIZABLE_CELLS,
        ),
    ]]);
    let pixel = scene.project(0, ON_PLANE);
    let images = |members: ClusterMembers| -> Vec<u32> {
        let options = ClusterTracksOptions {
            members,
            ..ClusterTracksOptions::default()
        };
        let found = nearby_cluster_tracks(&views, &clusters, 0, pixel, &options, &Progress::none())
            .expect("valid");
        found[0].sightings.iter().map(|s| s.0).collect()
    };
    // Any member: the kept one in image 1 is preferred to the rejected one,
    // and the rejected members of images 2 and 3 are used.
    assert_eq!(images(ClusterMembers::Any), vec![0, 1, 2, 3]);
    // Only the reference and the kept.
    assert_eq!(images(ClusterMembers::Kept), vec![0, 1]);

    // A queried member the policy does not admit gives nothing.
    let clusters = clusters_of(&[vec![
        member(&scene, 0, ON_PLANE, 0.0, STATUS_REJECTED_LOW_ZNCC),
        member(&scene, 1, ON_PLANE, 0.0, STATUS_REFERENCE),
        member(&scene, 2, ON_PLANE, 0.0, STATUS_KEPT),
    ]]);
    let options = ClusterTracksOptions {
        members: ClusterMembers::Kept,
        ..ClusterTracksOptions::default()
    };
    assert!(
        nearby_cluster_tracks(&views, &clusters, 0, pixel, &options, &Progress::none())
            .expect("valid")
            .is_empty()
    );
}

#[test]
fn sightings_meet_where_their_rays_do_with_each_error() {
    let scene = Scene::from_centers(&FOUR, PLANE_Z);
    let views = scene.views();
    let mut sightings: Vec<(u32, [f64; 2])> = (0..4)
        .map(|i| (i, scene.project(i as usize, ON_PLANE)))
        .collect();
    let met = triangulate_sightings(&views, &sightings).expect("the rays meet");
    assert!((met.position - ON_PLANE.coords).norm() < 1e-9);
    assert!(met.max_error_px() < 1e-6);
    // One sighting off by 4 px carries most of the error.
    sightings[2].1[0] += 4.0;
    let met = triangulate_sightings(&views, &sightings).expect("the rays meet");
    let worst = (0..4)
        .max_by(|&a, &b| met.errors_px[a].total_cmp(&met.errors_px[b]))
        .unwrap();
    assert_eq!(worst, 2);
    // One ray fixes no point, and an image that is not there none either.
    assert!(triangulate_sightings(&views, &sightings[..1]).is_none());
    assert!(triangulate_sightings(&views, &[(0, [64.0, 64.0]), (9, [64.0, 64.0])]).is_none());
}

/// A sighting on the other side of a panorama's seam from where the point lands
/// is off by the pixels between them round the panorama, not its width, so it
/// still bounds how far along its ray the point can be.
#[test]
fn a_sighting_across_a_panorama_s_seam_bounds_the_distance() {
    let scene = Scene::from_centers(&FOUR[..2], PLANE_Z);
    let panorama = CameraIntrinsics {
        model: CameraModel::Equirectangular,
        width: 2000,
        height: 1000,
        rolling_shutter: None,
    };
    let poses = [[0.0; 3], [-1.0, 0.0, 0.0]]
        .map(|t| RigidTransform::from_wxyz_translation([1.0, 0.0, 0.0, 0.0], t));
    let views: Vec<ProjectedImage<'_>> = poses
        .iter()
        .zip(scene.views())
        .map(|(cam_from_world, view)| ProjectedImage {
            camera: &panorama,
            cam_from_world,
            source: view.source,
        })
        .collect();
    // Behind both panoramas, whose forward axis is `-z`.
    let point = Vector3::new(1e-3, 0.3, 4.0);
    let [mut sighting, pixel] = [0, 1].map(|i| {
        panorama
            .project_homogeneous(&poses[i], point, 1.0)
            .expect("a panorama sees every direction")
    });
    assert!(sighting[0] > 1999.5);
    sighting[0] += 0.4 - 2000.0;
    assert!((0.0..0.5).contains(&sighting[0]));
    let distance = (point - Vector3::x()).norm();
    let sightings = [(0, sighting), (1, pixel)];
    let [near, far] = distance_range(&views, 1, pixel, &sightings, distance, 1.0).expect("valid");
    assert!(
        near > 0.98 * distance && near < distance,
        "{near} of {distance}"
    );
    assert!(
        far < 1.02 * distance && far > distance,
        "{far} of {distance}"
    );
}

// ---- Guided matching ---------------------------------------------------------

/// A few plane points around [`ON_PLANE`], each seen by every camera, with a
/// descriptor of its own; point 0 is [`ON_PLANE`] itself.
struct Features {
    keypoints: Vec<ImageKeypoints>,
    descriptors: Vec<Vec<u8>>,
}

/// A descriptor of values in `20..=200`, from `seed`.
fn descriptor(seed: u64) -> Vec<u8> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..128)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            20 + ((s >> 33) % 181) as u8
        })
        .collect()
}

/// `d` with `by` added to its first `dims` values.
fn nudged(d: &[u8], by: u8, dims: usize) -> Vec<u8> {
    d.iter()
        .enumerate()
        .map(|(i, &v)| if i < dims { v + by } else { v })
        .collect()
}

/// Every image's keypoints at the projections of twelve plane points, the
/// first [`ON_PLANE`], with the same descriptors in image 0 and 2; image 1's
/// copy of point 0's differs by 4 in every value (a distance of 45), and image
/// 3's by 27 (a distance of 305, past the strict bar and within the loose).
fn features(scene: &Scene) -> Features {
    let mut points = vec![ON_PLANE];
    for k in 1..12 {
        let a = k as f64 * 2.1;
        let r = 0.08 + 0.02 * k as f64;
        points.push(Point3::new(
            ON_PLANE.x + r * a.cos(),
            ON_PLANE.y + r * a.sin(),
            PLANE_Z,
        ));
    }
    let mut keypoints = Vec::new();
    let mut descriptors = Vec::new();
    for image in 0..scene.len() {
        let mut kp = ImageKeypoints::default();
        let mut desc = Vec::new();
        for (k, &p) in points.iter().enumerate() {
            let px = scene.project(image, p);
            kp.positions.push([px[0] as f32, px[1] as f32]);
            kp.affine_shapes.push([[1.0, 0.0], [0.0, 1.0]]);
            let d = descriptor(k as u64);
            desc.extend(match (k, image) {
                (0, 1) => nudged(&d, 4, 128),
                (0, 3) => nudged(&d, 27, 128),
                _ => d,
            });
        }
        keypoints.push(kp);
        descriptors.push(desc);
    }
    Features {
        keypoints,
        descriptors,
    }
}

/// Guided matching at [`ON_PLANE`]'s pixel in image 0: the sightings of the
/// candidate on its keypoint, row 0.
fn guided_images(scene: &Scene, f: &Features, options: &GuidedOptions) -> Vec<u32> {
    let views = scene.views();
    let descriptors: Vec<ImageDescriptors> = f
        .descriptors
        .iter()
        .map(|d| ImageDescriptors::new(d.clone()).expect("whole rows"))
        .collect();
    let rays = KeypointRays::new(views.len());
    let source = GuidedSource {
        keypoints: &f.keypoints,
        descriptors: &descriptors,
        rays: &rays,
    };
    let pixel = scene.project(0, ON_PLANE);
    let found =
        guided_matches(&views, &source, 0, pixel, options, &Progress::none()).expect("valid");
    let c = found
        .iter()
        .find(|c| c.id == Some(0))
        .expect("the keypoint at the pixel is matched");
    assert_eq!(c.source, NearbySource::Guided);
    assert!(c.distance_px < 1e-3);
    assert!(c.max_reproj_px < 0.01);
    assert!((c.position - ON_PLANE.coords).norm() < 1e-3);
    c.sightings.iter().map(|s| s.0).collect()
}

#[test]
fn guided_matching_finds_the_match_along_the_ray_and_the_loose_one_after() {
    let scene = Scene::from_centers(&FOUR, PLANE_Z);
    let f = features(&scene);
    // Images 1 and 2 match within the bar; image 3 only within the loose one,
    // added once the others have fixed the point.
    assert_eq!(
        guided_images(&scene, &f, &GuidedOptions::default()),
        vec![0, 1, 2, 3]
    );
    let strict = GuidedOptions {
        loose_distance: 250.0,
        ..GuidedOptions::default()
    };
    assert_eq!(guided_images(&scene, &f, &strict), vec![0, 1, 2]);
}

#[test]
fn guided_matching_refuses_an_ambiguous_match() {
    let scene = Scene::from_centers(&FOUR, PLANE_Z);
    let mut f = features(&scene);
    // A keypoint in image 1 on the queried ray, further out, whose descriptor
    // is nearly as close as the true match's: 50 against 45, over the ratio.
    let views = scene.views();
    let camera = ViewCamera::new(&views[0]);
    let pixel = scene.project(0, ON_PLANE);
    let decoy = Point3::from(camera.center + camera.ray(pixel).unwrap().normalize() * 6.5);
    let at = scene.project(1, decoy);
    f.keypoints[1].positions.push([at[0] as f32, at[1] as f32]);
    f.keypoints[1].affine_shapes.push([[1.0, 0.0], [0.0, 1.0]]);
    f.descriptors[1].extend(nudged(&descriptor(0), 5, 100));
    assert_eq!(
        guided_images(&scene, &f, &GuidedOptions::default()),
        vec![0, 2, 3]
    );
    // A looser ratio takes the nearer descriptor, the true match.
    let loose = GuidedOptions {
        ratio: 0.95,
        ..GuidedOptions::default()
    };
    assert_eq!(guided_images(&scene, &f, &loose), vec![0, 1, 2, 3]);
}

#[test]
fn guided_matching_refuses_descriptors_that_do_not_match_the_keypoints() {
    let scene = Scene::from_centers(&FOUR, PLANE_Z);
    let f = features(&scene);
    let views = scene.views();
    let mut descriptors: Vec<ImageDescriptors> = f
        .descriptors
        .iter()
        .map(|d| ImageDescriptors::new(d.clone()).expect("whole rows"))
        .collect();
    descriptors[2] = ImageDescriptors::new(vec![0; 128]).expect("one whole row");
    // Bytes that are not whole rows are refused.
    assert_eq!(
        ImageDescriptors::new(vec![0; 200]),
        Err(DescriptorRowsError { bytes: 200 })
    );
    let rays = KeypointRays::new(views.len());
    let source = GuidedSource {
        keypoints: &f.keypoints,
        descriptors: &descriptors,
        rays: &rays,
    };
    let pixel = scene.project(0, ON_PLANE);
    assert!(matches!(
        guided_matches(
            &views,
            &source,
            0,
            pixel,
            &GuidedOptions::default(),
            &Progress::none()
        ),
        Err(NearbySourceError::RowMismatch { image: 2, .. })
    ));
}

// ---- The constellation query -------------------------------------------------

/// Thirty plane points around [`ON_PLANE`] with a descriptor each, seen by
/// every camera at their projections, written to a `.kdf` with one corpus
/// image per scene image; and every image's keypoints, row for row with its
/// corpus features. The directory is kept alive with the forest.
fn constellation_index(scene: &Scene) -> (tempfile::TempDir, LazyKdForestU8, Vec<ImageKeypoints>) {
    let mut rng = StdRng::seed_from_u64(11);
    let points: Vec<Point3<f64>> = (0..30)
        .map(|_| {
            Point3::new(
                ON_PLANE.x + rng.random_range(-0.4..0.4),
                ON_PLANE.y + rng.random_range(-0.4..0.4),
                PLANE_Z,
            )
        })
        .collect();
    let vectors: Vec<Vec<u8>> = points
        .iter()
        .map(|_| (0..128).map(|_| rng.random_range(0..=u8::MAX)).collect())
        .collect();
    let shape = [[1.5_f32, 0.0], [0.0, 1.5]];
    let mut descriptors = Vec::new();
    let mut origins = Vec::new();
    let mut geometry: Vec<FeatureGeometry> = Vec::new();
    let mut keypoints = Vec::new();
    for image in 0..scene.len() {
        let mut kp = ImageKeypoints::default();
        for (row, (&p, vector)) in points.iter().zip(&vectors).enumerate() {
            let px = scene.project(image, p);
            let at = [px[0] as f32, px[1] as f32];
            descriptors.extend_from_slice(vector);
            origins.push(FeatureOrigin {
                image_index: image as u32,
                image_feature_index: row as u32,
            });
            geometry.push([at, shape[0], shape[1]]);
            kp.positions.push(at);
            kp.affine_shapes.push(shape);
        }
        keypoints.push(kp);
    }
    let images = scene.len();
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
        image_names: (0..images).map(|i| format!("image_{i}.jpg")).collect(),
        feature_tool_hashes: (0..images).map(|i| [i as u8; 16]).collect(),
        sift_content_hashes: (0..images).map(|i| [100 + i as u8; 16]).collect(),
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
    let lazy = LazyKdForestU8::open(&path, KdfOpenOptions::default()).expect("it opens");
    (dir, lazy, keypoints)
}

/// The rows of `forest` as the first `images` of the scene's images.
fn rows_as(forest: &LazyKdForestU8, images: usize) -> SiftIndexRows {
    let names: Vec<String> = (0..images).map(|i| format!("image_{i}.jpg")).collect();
    SiftIndexRows::new(forest, &names)
}

#[test]
fn the_constellation_carries_the_pixel_into_every_image_it_matches() {
    let scene = Scene::from_centers(&FOUR, PLANE_Z);
    let views = scene.views();
    let edited = scene_edited(&scene, ON_PLANE);
    let (_dir, forest, keypoints) = constellation_index(&scene);
    let rows = rows_as(&forest, 4);
    let index = SiftIndexSource {
        forest: &forest,
        rows: &rows,
        keypoints: &keypoints,
    };
    let pixel = scene.project(0, ON_PLANE);
    let found = constellation_seeds(
        &edited,
        &views,
        &index,
        0,
        pixel,
        &ConstellationSeedOptions::default(),
        &Progress::none(),
    )
    .expect("valid");

    // The pixel's own query: every other image, the pixel carried to where
    // the point projects in each, meeting at the point.
    assert_eq!(found.len(), 1);
    let c = &found[0];
    assert_eq!(c.source, NearbySource::Constellation);
    assert_eq!(c.id, None);
    assert_eq!(c.query_pixel, pixel);
    assert_eq!(c.distance_px, 0.0);
    let images: Vec<u32> = c.sightings.iter().map(|s| s.0).collect();
    assert_eq!(images[0], 0);
    let mut others = images[1..].to_vec();
    others.sort_unstable();
    assert_eq!(others, vec![1, 2, 3]);
    for &(image, at) in &c.sightings[1..] {
        let want = scene.project(image as usize, ON_PLANE);
        assert!((at[0] - want[0]).hypot(at[1] - want[1]) < 0.01);
    }
    assert!(c.max_reproj_px < 0.01);
    assert!((c.position - ON_PLANE.coords).norm() < 1e-3);

    // From the keypoints near the pixel as well: one more candidate each,
    // named by its row and sitting at it.
    let options = ConstellationSeedOptions {
        at: ConstellationAt::Keypoints,
        lateral_max: 2,
        lateral_radius_px: 30.0,
        ..ConstellationSeedOptions::default()
    };
    let found = constellation_seeds(
        &edited,
        &views,
        &index,
        0,
        pixel,
        &options,
        &Progress::none(),
    )
    .expect("valid");
    assert_eq!(found.len(), 3);
    for c in &found[1..] {
        let row = c.id.expect("a keypoint's query names its row") as usize;
        let p = keypoints[0].positions[row];
        assert_eq!(c.query_pixel, [f64::from(p[0]), f64::from(p[1])]);
        assert_eq!(c.n_views(), 4);
    }
    assert!(found[1].distance_px <= found[2].distance_px);

    // A bar no image reaches finds nothing.
    let options = ConstellationSeedOptions {
        min_inliers: 40,
        ..ConstellationSeedOptions::default()
    };
    assert!(constellation_seeds(
        &edited,
        &views,
        &index,
        0,
        pixel,
        &options,
        &Progress::none()
    )
    .expect("valid")
    .is_empty());
}

#[test]
fn a_constellation_query_that_cannot_be_made_is_refused() {
    let scene = Scene::from_centers(&FOUR, PLANE_Z);
    let views = scene.views();
    let edited = scene_edited(&scene, ON_PLANE);
    let (dir, forest, keypoints) = constellation_index(&scene);
    let rows = rows_as(&forest, 4);
    let index = SiftIndexSource {
        forest: &forest,
        rows: &rows,
        keypoints: &keypoints,
    };
    let pixel = scene.project(0, ON_PLANE);

    // A radius that holds no keypoint is nothing to ask, not a refusal.
    let options = ConstellationSeedOptions {
        target: 1,
        ..ConstellationSeedOptions::default()
    };
    assert_eq!(
        constellation_seeds(
            &edited,
            &views,
            &index,
            0,
            [1.0, 1.0],
            &options,
            &Progress::none()
        ),
        Ok(Vec::new())
    );

    // A seed radius that gives no patch shape is refused.
    let options = ConstellationSeedOptions {
        seed_radius_px: 0.0,
        ..ConstellationSeedOptions::default()
    };
    assert!(matches!(
        constellation_seeds(
            &edited,
            &views,
            &index,
            0,
            pixel,
            &options,
            &Progress::none()
        ),
        Err(NearbySourceError::ConstellationQuery(_))
    ));

    // An index whose file is cut short after it was opened cannot be read,
    // and that is refused rather than taken for a pixel nothing matches.
    std::fs::OpenOptions::new()
        .write(true)
        .open(dir.path().join("index.kdf"))
        .expect("the index file opens for writing")
        .set_len(0)
        .expect("the index file is cut short");
    assert!(matches!(
        constellation_seeds(
            &edited,
            &views,
            &index,
            0,
            pixel,
            &ConstellationSeedOptions::default(),
            &Progress::none()
        ),
        Err(NearbySourceError::ConstellationQuery(_))
    ));
}

#[test]
fn an_index_matched_to_other_images_is_refused_and_a_row_of_none_is_left_out() {
    let (_dir, forest, keypoints, scene) = forest_over_four_images();
    let views = scene.views();
    let edited = scene_edited(&scene, ON_PLANE);
    let pixel = scene.project(0, ON_PLANE);
    let seeds = |rows: &SiftIndexRows| {
        constellation_seeds(
            &edited,
            &views,
            &SiftIndexSource {
                forest: &forest,
                rows,
                keypoints: &keypoints,
            },
            0,
            pixel,
            &ConstellationSeedOptions::default(),
            &Progress::none(),
        )
    };

    // Rows matched to all four images would name image 3, which has no
    // camera; and rows of none of the images match nothing.
    let none = SiftIndexRows::new(&forest, &["a.jpg", "b.jpg", "c.jpg"]);
    for (rows, count) in [(rows_as(&forest, 4), 4), (none, 0)] {
        match seeds(&rows) {
            Err(NearbySourceError::InputMismatch {
                input: "forest",
                got,
                image_count: 3,
            }) => assert_eq!(got, count),
            other => panic!("{other:?}"),
        }
    }

    // Matched to the three the reconstruction has, the same forest finds
    // those, and what it finds in the fourth row is left out.
    let found = seeds(&rows_as(&forest, 3)).expect("valid");
    assert_eq!(found.len(), 1);
    let mut images: Vec<u32> = found[0].sightings.iter().map(|s| s.0).collect();
    images.sort_unstable();
    assert_eq!(images, [0, 1, 2]);
}

/// The constellation fixture's forest over all four images, beside a scene,
/// views and keypoints of only the first three, for the tests that the
/// constellation and its callers refuse that forest where its rows are matched
/// to all four.
fn forest_over_four_images() -> (
    tempfile::TempDir,
    LazyKdForestU8,
    Vec<ImageKeypoints>,
    Scene,
) {
    let (dir, forest, mut keypoints) = constellation_index(&Scene::from_centers(&FOUR, PLANE_Z));
    keypoints.truncate(3);
    (
        dir,
        forest,
        keypoints,
        Scene::from_centers(&FOUR[..3], PLANE_Z),
    )
}

#[test]
fn finding_the_nearby_tracks_refuses_an_index_matched_to_more_images() {
    let (_dir, forest, keypoints, scene) = forest_over_four_images();
    let rows = rows_as(&forest, 4);
    let views = scene.views();
    let edited = scene_edited(&scene, ON_PLANE);
    let sources = NearbyTrackSources {
        sift_index: Some(SiftIndexSource {
            forest: &forest,
            rows: &rows,
            keypoints: &keypoints,
        }),
        ..NearbyTrackSources::default()
    };
    let found = find_nearby_tracks(
        &edited,
        &views,
        &crate::camera::sampler::RegionPool::for_kernel_call(),
        &sources,
        0,
        scene.project(0, ON_PLANE),
        // Only the points source runs, so the refusal is the up-front check
        // of every input given, not the constellation source's own.
        &NearbyTrackOptions {
            sources: vec![NearbySource::Points],
            ..NearbyTrackOptions::default()
        },
        &Progress::none(),
    );
    assert!(matches!(
        found,
        Err(NearbyTracksError::InputMismatch {
            input: "forest",
            got: 4,
            image_count: 3,
        })
    ));
}

#[test]
fn building_the_track_at_a_pixel_refuses_an_index_matched_to_more_images() {
    use crate::bench::track_at_pixel::{
        build_track_at_pixel, TrackAtPixelError, TrackAtPixelOptions, TrackAtPixelSources,
    };
    let (_dir, forest, keypoints, scene) = forest_over_four_images();
    let rows = rows_as(&forest, 4);
    let views = scene.views();
    let edited = scene_edited(&scene, ON_PLANE);
    let sources = TrackAtPixelSources {
        sift_index: Some(SiftIndexSource {
            forest: &forest,
            rows: &rows,
            keypoints: &keypoints,
        }),
        ..TrackAtPixelSources::default()
    };
    let built = build_track_at_pixel(
        &edited,
        &views,
        &crate::camera::sampler::RegionPool::for_kernel_call(),
        &sources,
        0,
        scene.project(0, ON_PLANE),
        &TrackAtPixelOptions::default(),
        &Progress::none(),
    );
    assert!(matches!(
        built,
        Err(TrackAtPixelError::InputMismatch {
            input: "forest",
            got: 4,
            image_count: 3,
        })
    ));
}

// ---- Cancellation ------------------------------------------------------------

/// The guided source's inputs over `f`'s keypoints and descriptors.
fn guided_parts(f: &Features, images: usize) -> (Vec<ImageDescriptors>, KeypointRays) {
    let descriptors = f
        .descriptors
        .iter()
        .map(|d| ImageDescriptors::new(d.clone()).expect("whole rows"))
        .collect();
    (descriptors, KeypointRays::new(images))
}

#[test]
fn a_cancelled_progress_stops_every_source() {
    let stop = AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&stop);

    let scene = Scene::new();
    let edited = held_out(fixture_points(&scene, &grid()));
    let views = scene.views();
    let pixel = held_out_pixel(&scene);
    let options = PointsOptions::default();
    assert!(matches!(
        nearby_points(&edited, &views, 0, pixel, &options, &cancelled),
        Err(NearbySourceError::Cancelled)
    ));

    let scene = Scene::from_centers(&FOUR, PLANE_Z);
    let views = scene.views();
    let pixel = scene.project(0, ON_PLANE);
    let clusters = clusters_of(&[vec![
        member(&scene, 1, ON_PLANE, 0.0, STATUS_REFERENCE),
        member(&scene, 0, ON_PLANE, 0.0, STATUS_KEPT),
        member(&scene, 2, ON_PLANE, 0.0, STATUS_KEPT),
    ]]);
    let options = ClusterTracksOptions::default();
    assert!(matches!(
        nearby_cluster_tracks(&views, &clusters, 0, pixel, &options, &cancelled),
        Err(NearbySourceError::Cancelled)
    ));

    let f = features(&scene);
    let (descriptors, rays) = guided_parts(&f, views.len());
    let source = GuidedSource {
        keypoints: &f.keypoints,
        descriptors: &descriptors,
        rays: &rays,
    };
    let options = GuidedOptions::default();
    assert!(matches!(
        guided_matches(&views, &source, 0, pixel, &options, &cancelled),
        Err(NearbySourceError::Cancelled)
    ));

    let edited = scene_edited(&scene, ON_PLANE);
    let (_dir, forest, keypoints) = constellation_index(&scene);
    let rows = rows_as(&forest, 4);
    let index = SiftIndexSource {
        forest: &forest,
        rows: &rows,
        keypoints: &keypoints,
    };
    let options = ConstellationSeedOptions::default();
    assert!(matches!(
        constellation_seeds(&edited, &views, &index, 0, pixel, &options, &cancelled),
        Err(NearbySourceError::Cancelled)
    ));
}

/// One `.sift` file per entry of `counts` in `dir`, `image_{i}.sift` holding
/// that many features, whose keypoints and descriptors name the image and the
/// row, and what a read of them gives back.
fn sift_files(
    dir: &std::path::Path,
    counts: &[usize],
) -> (Vec<PathBuf>, Vec<ImageKeypoints>, Vec<ImageDescriptors>) {
    let mut paths = Vec::new();
    let mut keypoints = Vec::new();
    let mut descriptors = Vec::new();
    for (image, &rows) in counts.iter().enumerate() {
        let positions = Array2::from_shape_fn((rows, 2), |(row, axis)| {
            (100 * image + 10 * row + axis) as f32
        });
        let shapes = Array3::from_shape_fn((rows, 2, 2), |(row, i, j)| {
            (100 * image + 10 * row + 2 * i + j) as f32 + 0.5
        });
        let bytes = Array2::from_shape_fn((rows, 128), |(row, k)| (50 * image + 7 * row + k) as u8);
        let path = dir.join(format!("image_{image}.sift"));
        let data = SiftData {
            feature_tool_metadata: FeatureToolMetadata {
                feature_tool: "test".into(),
                feature_type: "sift".into(),
                feature_options: serde_json::json!({"image_to_gray": {"formula": "G"}}),
            },
            metadata: SiftMetadata {
                version: SIFT_FORMAT_VERSION,
                image_name: format!("image_{image}.jpg"),
                image_file_xxh128: "0".repeat(32),
                image_file_size: 1,
                image_width: 640,
                image_height: 480,
                feature_count: rows as u32,
                sharpness: 0.0,
                gradient_structure_tensor_xx_yy_xy: [0.0; 3],
            },
            content_hash: SiftContentHash::default(),
            positions_xy: positions.clone(),
            affine_shapes: shapes.clone(),
            descriptors: bytes.clone(),
            thumbnail_y_x_rgb: Array3::zeros((128, 128, 3)),
        };
        write_sift(&path, &data, 1, &Progress::none()).expect("the .sift file writes");
        paths.push(path);
        keypoints.push(ImageKeypoints {
            positions: (0..rows)
                .map(|r| [positions[[r, 0]], positions[[r, 1]]])
                .collect(),
            affine_shapes: (0..rows)
                .map(|r| [0, 1].map(|i| [0, 1].map(|j| shapes[[r, i, j]])))
                .collect(),
        });
        descriptors
            .push(ImageDescriptors::new(bytes.iter().copied().collect()).expect("whole rows"));
    }
    (paths, keypoints, descriptors)
}

#[test]
fn the_sift_files_are_read_into_both_columns_and_counted() {
    let dir = tempfile::tempdir().expect("a directory");
    // A different number of features in each, one with none.
    let (paths, keypoints, descriptors) = sift_files(dir.path(), &[3, 1, 0, 2]);
    let counts = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Count { done, total, unit } = event {
            counts.lock().unwrap().push((done, total, unit.to_string()));
        }
    };
    let read = read_sift_files(&paths, &Progress::to(&sink)).expect("every file reads");
    assert_eq!(read, (keypoints, descriptors));
    let expected: Vec<_> = (0..=4).map(|k| (k, Some(4), "image".to_string())).collect();
    assert_eq!(counts.into_inner().unwrap(), expected);
}

#[test]
fn a_missing_or_damaged_sift_file_is_named_once_and_refused() {
    let dir = tempfile::tempdir().expect("a directory");
    let (mut paths, ..) = sift_files(dir.path(), &[1, 1]);
    let missing = dir.path().join("missing.sift");
    paths.insert(1, missing.clone());
    let error = read_sift_files(&paths, &Progress::none()).expect_err("one is missing");
    assert_eq!(error.path, missing);
    assert!(
        matches!(&error.source, SiftError::IoPath { source, .. }
            if source.kind() == std::io::ErrorKind::NotFound),
        "{error:?}"
    );
    let name = missing.display().to_string();
    assert_eq!(error.to_string().matches(&name).count(), 1, "{error}");

    std::fs::write(&missing, b"not a zip archive").expect("the file is written");
    let error = read_sift_files(&paths, &Progress::none()).expect_err("one is damaged");
    assert_eq!(error.path, missing);
    assert_eq!(error.to_string().matches(&name).count(), 1, "{error}");
}

#[test]
fn a_cancel_between_two_sift_files_stops_the_reads() {
    let dir = tempfile::tempdir().expect("a directory");
    let (mut paths, ..) = sift_files(dir.path(), &[1, 1]);
    // Opening either of these would fail with `NotFound` rather than
    // `Cancelled`.
    paths.extend(["a", "b"].map(|name| dir.path().join(name)));
    let stop = AtomicBool::new(false);
    let counted = AtomicU64::new(0);
    let sink = |event: Event<'_>| {
        if let Event::Count { done, .. } = event {
            counted.store(done, Ordering::Relaxed);
            stop.store(done == 2, Ordering::Relaxed);
        }
    };
    // One thread reads the files one after another in their order, so the
    // cancel comes between the second and the third.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool");
    let error = pool
        .install(|| read_sift_files(&paths, &Progress::to(&sink).cancelled_by(&stop)))
        .expect_err("cancelled");
    assert!(matches!(error.source, SiftError::Cancelled(_)), "{error:?}");
    assert_eq!(counted.load(Ordering::Relaxed), 2);
}

#[test]
fn guided_matching_counts_the_images_and_stops_between_them() {
    let scene = Scene::from_centers(&FOUR, PLANE_Z);
    let views = scene.views();
    let pixel = scene.project(0, ON_PLANE);
    let f = features(&scene);
    let (descriptors, rays) = guided_parts(&f, views.len());
    let source = GuidedSource {
        keypoints: &f.keypoints,
        descriptors: &descriptors,
        rays: &rays,
    };
    let options = GuidedOptions::default();

    // Left to run, it counts the three other images, ending at three of three.
    let counts = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| {
        if let Event::Count { done, total, unit } = event {
            counts.lock().unwrap().push((done, total, unit.to_string()));
        }
    };
    guided_matches(&views, &source, 0, pixel, &options, &Progress::to(&sink)).expect("valid");
    let counts = counts.into_inner().unwrap();
    assert_eq!(counts.len(), 4);
    assert_eq!(counts.last(), Some(&(3, Some(3), "image".to_string())));

    // Asked to stop at the first count: no other image is matched.
    let stop = AtomicBool::new(false);
    let counted = AtomicU64::new(0);
    let sink = |event: Event<'_>| {
        if let Event::Count { .. } = event {
            counted.fetch_add(1, Ordering::Relaxed);
            stop.store(true, Ordering::Relaxed);
        }
    };
    let found = guided_matches(
        &views,
        &source,
        0,
        pixel,
        &options,
        &Progress::to(&sink).cancelled_by(&stop),
    );
    assert!(matches!(found, Err(NearbySourceError::Cancelled)));
    assert_eq!(counted.load(Ordering::Relaxed), 1);
}

#[test]
fn the_constellation_query_runs_under_the_callers_progress() {
    let scene = Scene::from_centers(&FOUR, PLANE_Z);
    let views = scene.views();
    let edited = scene_edited(&scene, ON_PLANE);
    let (_dir, forest, keypoints) = constellation_index(&scene);
    let rows = rows_as(&forest, 4);
    let index = SiftIndexSource {
        forest: &forest,
        rows: &rows,
        keypoints: &keypoints,
    };
    let pixel = scene.project(0, ON_PLANE);
    // Asked to stop as the index query opens its phase: the search stops
    // before it grows the seed, so the source gives no candidate.
    let stop = AtomicBool::new(false);
    let sink = |event: Event<'_>| {
        if let Event::Enter {
            phase: "query index",
            ..
        } = event
        {
            stop.store(true, Ordering::Relaxed);
        }
    };
    let found = constellation_seeds(
        &edited,
        &views,
        &index,
        0,
        pixel,
        &ConstellationSeedOptions::default(),
        &Progress::to(&sink).cancelled_by(&stop),
    );
    assert!(matches!(found, Err(NearbySourceError::Cancelled)));
}

#[test]
fn finding_the_nearby_tracks_runs_each_source_under_its_phase() {
    let scene = Scene::from_centers(&FOUR, PLANE_Z);
    let views = scene.views();
    let edited = scene_edited(&scene, ON_PLANE);
    let pixel = scene.project(0, ON_PLANE);
    let f = features(&scene);
    let (descriptors, rays) = guided_parts(&f, views.len());
    let sources = NearbyTrackSources {
        guided: Some(GuidedSource {
            keypoints: &f.keypoints,
            descriptors: &descriptors,
            rays: &rays,
        }),
        ..NearbyTrackSources::default()
    };
    let options = NearbyTrackOptions {
        sources: vec![NearbySource::Guided],
        far_field_when: FarFieldWhen::Never,
        ..NearbyTrackOptions::default()
    };
    // Asked to stop at guided matching's first count, which it reports inside
    // the `guided` phase the search opened for it.
    let stop = AtomicBool::new(false);
    let counted_in = Mutex::new(Vec::new());
    let open = Mutex::new(Vec::<String>::new());
    let sink = |event: Event<'_>| match event {
        Event::Enter { phase, .. } => open.lock().unwrap().push(phase.to_string()),
        Event::Leave { .. } => {
            open.lock().unwrap().pop();
        }
        Event::Count { .. } => {
            counted_in
                .lock()
                .unwrap()
                .push(open.lock().unwrap().clone());
            stop.store(true, Ordering::Relaxed);
        }
        _ => {}
    };
    let found = find_nearby_tracks(
        &edited,
        &views,
        &crate::camera::sampler::RegionPool::for_kernel_call(),
        &sources,
        0,
        pixel,
        &options,
        &Progress::to(&sink).cancelled_by(&stop),
    );
    assert!(matches!(found, Err(NearbyTracksError::Cancelled)));
    assert_eq!(
        counted_in.into_inner().unwrap(),
        vec![vec!["guided".to_string()]]
    );
}

/// A find's phases in the order they opened, each with where the bar stood when
/// the next one opened (or the find ended), in percent; and how many index
/// queries ran. Fails when the bar runs backwards, once the find has returned:
/// a panic in the sink would reach it again from the open phases' drops and
/// abort the test process.
fn bar_of(
    edited: &EditedReconstruction,
    scene: &Scene,
    sources: &NearbyTrackSources<'_>,
    options: &NearbyTrackOptions,
) -> (Vec<(String, f32)>, usize) {
    let seen = Mutex::new((Vec::<(String, f32)>::new(), 0, Vec::new()));
    let sink = |event: Event<'_>| {
        let (ends, queries, backwards) = &mut *seen.lock().unwrap();
        let last = ends.last().map_or(0.0, |&(_, end)| end);
        match event {
            Event::Enter { phase, depth: 0 } => ends.push((phase.to_string(), last)),
            Event::Enter {
                phase: "query index",
                ..
            } => *queries += 1,
            Event::Fraction { of_whole } => {
                let percent = 100.0 * of_whole;
                if percent < last - 1e-4 {
                    backwards.push((ends.len(), last, percent));
                }
                if let Some(open) = ends.last_mut() {
                    open.1 = percent;
                }
            }
            _ => {}
        }
    };
    find_nearby_tracks(
        edited,
        &scene.views(),
        &crate::camera::sampler::RegionPool::for_kernel_call(),
        sources,
        0,
        scene.project(0, ON_PLANE),
        options,
        &Progress::to(&sink),
    )
    .expect("the query is valid");
    let (ends, queries, backwards) = seen.into_inner().unwrap();
    assert!(
        backwards.is_empty(),
        "the bar ran backwards, as (phases opened, from, to): {backwards:?} in {ends:?}"
    );
    (ends, queries)
}

#[test]
fn each_stage_of_a_find_moves_the_bar_over_a_share_of_its_own() {
    let assert_ends = |got: Vec<(String, f32)>, want: &[(&str, f32)]| {
        let near = got.len() == want.len()
            && (got.iter().zip(want)).all(|(g, w)| g.0 == w.0 && (g.1 - w.1).abs() < 1e-3);
        assert!(near, "got {got:?}, want {want:?}");
    };
    let scene = Scene::from_centers(&FOUR, PLANE_Z);
    let edited = scene_edited(&scene, ON_PLANE);
    let clusters = clusters_of(&[vec![
        member(&scene, 1, ON_PLANE, 0.0, STATUS_REFERENCE),
        member(&scene, 0, ON_PLANE, 0.0, STATUS_KEPT),
        member(&scene, 2, ON_PLANE, 0.0, STATUS_KEPT),
    ]]);
    let f = features(&scene);
    let (descriptors, rays) = guided_parts(&f, scene.len());
    let (_dir, forest, keypoints) = constellation_index(&scene);
    let rows = rows_as(&forest, 4);
    let every_source = NearbyTrackSources {
        clusters: Some(&clusters),
        guided: Some(GuidedSource {
            keypoints: &f.keypoints,
            descriptors: &descriptors,
            rays: &rays,
        }),
        sift_index: Some(SiftIndexSource {
            forest: &forest,
            rows: &rows,
            keypoints: &keypoints,
        }),
    };

    // Every stage runs, so each ends where the weights before it add up to.
    // The constellation is asked from keypoints as well, so that it makes
    // several queries, which share its part of the bar.
    let every_stage = NearbyTrackOptions {
        stop: StopRule::Never,
        far_field_when: FarFieldWhen::Always,
        constellation: ConstellationSeedOptions {
            at: ConstellationAt::Keypoints,
            lateral_radius_px: 30.0,
            ..ConstellationSeedOptions::default()
        },
        ..NearbyTrackOptions::default()
    };
    let (ends, queries) = bar_of(&edited, &scene, &every_source, &every_stage);
    assert!(queries > 1, "{queries} index queries");
    assert_ends(
        ends,
        &[
            ("points", 0.5),
            ("clusters", 1.0),
            ("guided", 41.0),
            ("constellation", 57.0),
            ("far-field sweep", 64.0),
            ("depth layers", 83.0),
            ("bench tracks", 100.0),
        ],
    );

    // The points source ends the search, the sweep is not needed, and the one
    // track is an existing point, so nothing is built: the depth layers take
    // what all of those would have had.
    let first_is_enough = NearbyTrackOptions {
        enough_count: 1,
        ..NearbyTrackOptions::default()
    };
    let (ends, _) = bar_of(&edited, &scene, &every_source, &first_is_enough);
    assert_ends(
        ends,
        &[
            ("points", 0.5),
            ("depth layers", 100.0),
            ("bench tracks", 100.0),
        ],
    );

    // A source with no input takes no share: the points, the layers and
    // nothing else divide the bar.
    let no_tracks = NearbyTrackOptions {
        far_field_when: FarFieldWhen::Never,
        tracks: BenchTrackOptions {
            build: false,
            ..BenchTrackOptions::default()
        },
        ..every_stage
    };
    let none = NearbyTrackSources::default();
    let (ends, _) = bar_of(&edited, &scene, &none, &no_tracks);
    let points = 100.0 * 0.5 / 19.5;
    assert_ends(
        ends,
        &[
            ("points", points),
            ("clusters", points),
            ("guided", points),
            ("constellation", points),
            ("depth layers", 100.0),
        ],
    );
}

// ---- Across a panorama's seam ------------------------------------------------

/// Two exact sightings of a point behind two panoramas meet at it, with one of
/// them on the seam.
#[test]
fn sightings_behind_two_panoramas_meet_with_no_error() {
    let scene = Scene::panoramas(&[[0.0; 3], [1.0, 0.0, 0.0]], PLANE_Z, std::f64::consts::PI);
    let point = Point3::new(1e-3, 0.3, PLANE_Z);
    let sightings = [0, 1].map(|i| (i, scene.project(i as usize, point)));
    assert!(sightings[0].1[0] < 0.5 || sightings[0].1[0] > f64::from(PANORAMA_W) - 0.5);
    let met = triangulate_sightings(&scene.views(), &sightings).expect("the rays meet");
    assert!((met.position - point.coords).norm() < 1e-9);
    assert!(met.max_error_px() < 1e-6);
}

/// Two cameras whose sightings of a point are at each edge of their panoramas,
/// a fraction of a pixel off it, are off where the rays meet by that fraction.
#[test]
fn sightings_at_each_edge_of_a_panorama_are_off_by_a_fraction_of_a_pixel() {
    let centers = [[0.0; 3], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
    let scene = Scene::panoramas(&centers, PLANE_Z, std::f64::consts::PI);
    let point = Point3::new(0.0, 0.3, PLANE_Z);
    let mut sightings = [0, 1, 2].map(|i| (i, scene.project(i as usize, point)));
    sightings[0].1[0] = 0.4;
    sightings[1].1[0] = f64::from(PANORAMA_W) - 0.4;
    let met = triangulate_sightings(&scene.views(), &sightings).expect("the rays meet");
    assert!(
        (0.2..1.0).contains(&met.max_error_px()),
        "{}",
        met.max_error_px()
    );
}

/// A point whose keypoint is across the seam from its projection, by a fraction
/// of a pixel, is found, with that fraction as its error.
#[test]
fn a_point_seen_across_the_seam_from_its_projection_is_found() {
    let scene = Scene::panoramas(&FOUR, PLANE_Z, std::f64::consts::PI);
    let point = Point3::new(FOUR[0][0] + 1e-4, 0.0, PLANE_Z);
    let mut recon = fixture_points(&scene, &[point]);
    let width = f64::from(PANORAMA_W);
    let at = scene.project(0, point);
    let across = if at[0] < 1.0 { width - 0.2 } else { 0.2 };
    recon.point_set.keypoints_xy.as_mut().expect("keypoints")[[0, 0]] = across as f32;
    let edited = EditedReconstruction::new(Arc::new(recon));
    let options = PointsOptions::default();
    let found = nearby_points(&edited, &scene.views(), 0, at, &options, &Progress::none())
        .expect("the query is valid");
    assert_eq!(found.len(), 1);
    assert!(
        (0.1..0.3).contains(&found[0].max_reproj_px),
        "{}",
        found[0].max_reproj_px
    );
}

/// A fisheye's sightings of a point 100 degrees off its axis meet as a
/// panorama's do; a perspective lens has no sighting there to meet.
#[test]
fn sightings_past_ninety_degrees_off_a_fisheye_meet() {
    let fisheye = CameraIntrinsics {
        model: CameraModel::SimpleFisheye {
            focal_length: 240.0,
            principal_point_x: 500.0,
            principal_point_y: 500.0,
        },
        width: 1000,
        height: 1000,
        rolling_shutter: None,
    };
    let scene = Scene::looking_at(
        &[[0.0; 3], [0.0, 1.0, 0.0]],
        Point3::new(0.0, 0.0, 1000.0),
        fisheye,
        |_, _| 128.0,
    );
    let angle = 100f64.to_radians();
    let point = Point3::new(5.0 * angle.sin(), 0.0, 5.0 * angle.cos());
    let sightings = [0, 1].map(|i| (i, scene.project(i as usize, point)));
    let met = triangulate_sightings(&scene.views(), &sightings).expect("the rays meet");
    assert!((met.position - point.coords).norm() < 1e-9);
    assert!(met.max_error_px() < 1e-6);
}

/// What each source finds round a pixel beside the seam, by its distances and
/// positions, with the plane ahead of the panoramas or behind them.
fn found_round(scene: &Scene) -> [Vec<NearbyCandidate>; 3] {
    let views = scene.views();
    let width = f64::from(PANORAMA_W);
    // A pixel and a half to the left of the point, which puts the seam between
    // the two when the point is behind.
    let p = scene.project(0, ON_PLANE);
    let pixel = [(p[0] - 1.5).rem_euclid(width), p[1]];
    let points: Vec<Point3<f64>> = (-1..=1)
        .flat_map(|j| {
            (-1..=1).map(move |i| ON_PLANE + Vector3::new(f64::from(i), f64::from(j), 0.0) * 0.2)
        })
        .collect();
    let edited = EditedReconstruction::new(Arc::new(fixture_points(scene, &points)));
    let none = Progress::none();
    let near = nearby_points(&edited, &views, 0, pixel, &PointsOptions::default(), &none);
    let clusters = clusters_of(&[(0..4)
        .map(|i| member(scene, i, ON_PLANE, 0.0, STATUS_KEPT))
        .collect()]);
    let options = ClusterTracksOptions::default();
    let grouped = nearby_cluster_tracks(&views, &clusters, 0, pixel, &options, &none);
    let f = features(scene);
    let descriptors: Vec<ImageDescriptors> = f
        .descriptors
        .iter()
        .map(|d| ImageDescriptors::new(d.clone()).expect("whole rows"))
        .collect();
    let rays = KeypointRays::new(views.len());
    let source = GuidedSource {
        keypoints: &f.keypoints,
        descriptors: &descriptors,
        rays: &rays,
    };
    let guided = guided_matches(&views, &source, 0, pixel, &GuidedOptions::default(), &none);
    [near, grouped, guided].map(|found| found.expect("the query is valid"))
}

/// Every source finds round a pixel beside the seam, behind the panoramas, what
/// it finds round the same pixel ahead of them.
#[test]
fn the_sources_find_behind_a_panorama_what_they_find_ahead() {
    // The first camera sees `ON_PLANE` on its seam.
    let mut centers = FOUR;
    centers[0][0] = ON_PLANE.x - 1e-4;
    let [ahead, behind] = [0.0, std::f64::consts::PI]
        .map(|turn| found_round(&Scene::panoramas(&centers, PLANE_Z, turn)));
    for ((a, b), least) in ahead.iter().zip(&behind).zip([8, 1, 6]) {
        assert!(a.len() >= least, "{} found", a.len());
        assert!(
            (a[0].distance_px - 1.5).abs() < 1e-3,
            "{}",
            a[0].distance_px
        );
        assert!((a[0].position - ON_PLANE.coords).norm() < 1e-3);
        assert_eq!(a.len(), b.len());
        for (a, b) in a.iter().zip(b) {
            assert_eq!((a.id, a.sightings.len()), (b.id, b.sightings.len()));
            assert!((a.position - b.position).norm() < 1e-3);
            assert!((a.distance_px - b.distance_px).abs() < 1e-3);
            assert!((a.max_reproj_px - b.max_reproj_px).abs() < 1e-3);
        }
    }
}

/// Sightings on each side of the seam, a fraction of a pixel apart, are the
/// same track; at one width apart on a lens they are not.
#[test]
fn sightings_either_side_of_the_seam_are_the_same_track() {
    let panoramas = Scene::panoramas(&FOUR[..2], PLANE_Z, 0.0);
    let w = f64::from(PANORAMA_W);
    let a = [(0, [0.2, 50.0]), (1, [70.0, 40.0])];
    let b = [(0, [w - 0.2, 50.0]), (1, [70.0, 40.0])];
    assert!(same_sightings(&panoramas.views(), &a, &b));
    let lenses = Scene::from_centers(&FOUR[..2], PLANE_Z);
    assert!(!same_sightings(&lenses.views(), &a, &b));
}

/// The far-field sweep of a pixel behind the panoramas reads the plane's depth
/// from the photographs' own content, as it does ahead. The pixel is 40 px off
/// the seam, since a window that crosses the seam is not read.
#[test]
fn the_far_field_sweep_behind_a_panorama_reads_the_depth_ahead() {
    // A plane far enough to be within the sweep's disparities.
    let depth = 30.0;
    let [ahead, behind] = [0.0, std::f64::consts::PI].map(|turn| {
        let scene = Scene::panoramas(&FOUR, depth, turn);
        let point = Point3::new(7.5, 0.0, depth);
        let edited = EditedReconstruction::new(Arc::new(fixture_points(&scene, &[point])));
        let found = far_field_sweep(
            &edited,
            &scene.views(),
            &RegionPool::for_kernel_call(),
            0,
            scene.project(0, point),
            &FarFieldOptions::default(),
            &Progress::none(),
        )
        .expect("the query is valid");
        let first = found.readings.first().expect("a reading").clone();
        assert!(
            (first.position - point.coords).norm() < 0.1 * depth,
            "{first:?}"
        );
        first
    });
    assert_eq!(ahead.views.len(), 4);
    assert_eq!(behind.views.len(), 4);
    assert!((ahead.position - behind.position).norm() < 0.05 * depth);
}
