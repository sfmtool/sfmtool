// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::camera::{CameraModel, RollingShutter, RollingShutterScanlines};

fn test_cam() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::SimplePinhole {
            focal_length: 700.0,
            principal_point_x: 400.0,
            principal_point_y: 400.0,
        },
        width: 800,
        height: 800,
        rolling_shutter: None,
    }
}

/// A camera whose rolling shutter the projection cannot apply.
fn shutter_cam() -> CameraIntrinsics {
    CameraIntrinsics {
        rolling_shutter: Some(RollingShutter {
            scanlines: RollingShutterScanlines::Rows,
            rates: [1e-3, 0.0, 0.0],
        }),
        ..test_cam()
    }
}

fn length(
    array: &'static str,
    len: usize,
    reference: &'static str,
    expected: usize,
) -> GrowthStepError {
    GrowthStepError::Length {
        array,
        len,
        reference,
        expected,
    }
}

/// Point and image indexes, pixels, rows and the at-infinity flags of a
/// handful of observations.
type Observed = (Vec<u32>, Vec<u32>, Vec<[f64; 2]>, Vec<[f64; 3]>, Vec<bool>);

/// Three points seen by image 0, a position, a direction and an unplaced
/// row, and the position also by image 1 and the direction by image 2.
fn three_kinds() -> Observed {
    let point = vec![0, 0, 1, 1, 2];
    let image = vec![0, 1, 0, 2, 0];
    let uv = vec![
        [400.0, 400.0],
        [410.0, 400.0],
        [100.0, 120.0],
        [110.0, 120.0],
        [300.0, 300.0],
    ];
    let points = vec![[0.0, 0.0, -5.0], [0.6, 0.0, -0.8], [f64::NAN; 3]];
    let at_infinity = vec![false, true, false];
    (point, image, uv, points, at_infinity)
}

#[test]
fn the_count_is_of_placed_positions_in_the_counted_images() {
    let (point, image, _uv, points, at_infinity) = three_kinds();
    let count = |flags: Option<&[bool]>, images: Option<&[bool]>| {
        count_observations_of_finite_points(&point, &image, &points, flags, images, 4).unwrap()
    };
    // The direction and the unplaced row are not counted; image 3 has no
    // observation.
    assert_eq!(count(Some(&at_infinity), None), vec![1, 1, 0, 0]);
    // With no flags the direction's row is read as a position.
    assert_eq!(count(None, None), vec![2, 1, 1, 0]);
    // An image `images` leaves out has a count of 0.
    assert_eq!(
        count(Some(&at_infinity), Some(&[false, true, true, true])),
        vec![0, 1, 0, 0]
    );
    // No observations give a zero per image, and no images an empty result.
    assert_eq!(
        count_observations_of_finite_points(&[], &[], &points, None, None, 2).unwrap(),
        vec![0, 0]
    );
    assert_eq!(
        count_observations_of_finite_points(&[], &[], &[], None, None, 0).unwrap(),
        Vec::<usize>::new()
    );
}

#[test]
fn the_count_refuses_arrays_that_do_not_fit() {
    let (point, image, _uv, points, at_infinity) = three_kinds();
    let count = |point: &[u32],
                 image: &[u32],
                 flags: Option<&[bool]>,
                 images: Option<&[bool]>,
                 image_count: usize| {
        count_observations_of_finite_points(point, image, &points, flags, images, image_count)
            .unwrap_err()
    };
    assert_eq!(
        count(&point, &image[..4], None, None, 3),
        length("image_indexes", 4, "point_indexes", 5)
    );
    assert_eq!(
        count(&point, &image, Some(&at_infinity[..2]), None, 3),
        length("point_at_infinity", 2, "points", 3)
    );
    assert_eq!(
        count(&point, &image, None, Some(&[true, true]), 3),
        length("images", 2, "image_count", 3)
    );
    assert_eq!(
        count(&[0, 0, 1, 3, 2], &image, None, None, 3),
        GrowthStepError::PointIndex {
            index: 3,
            point: 3,
            point_count: 3
        }
    );
    assert_eq!(
        count(&point, &image, None, None, 2),
        GrowthStepError::ImageIndex {
            index: 3,
            image: 2,
            image_count: 2
        }
    );
}

#[test]
fn counting_refuses_an_image_count_past_the_cap() {
    let (point, image, _, points, _) = three_kinds();
    // One more than the cap is refused before anything is allocated, and so
    // is a count no allocation could hold.
    for image_count in [MAX_COUNTED_IMAGES + 1, 1 << 40, usize::MAX] {
        assert_eq!(
            count_observations_of_finite_points(&point, &image, &points, None, None, image_count),
            Err(GrowthStepError::ImageCountTooLarge { image_count })
        );
    }
    // A count the cap allows gives one entry per image.
    let counts =
        count_observations_of_finite_points(&point, &image, &points, None, None, 1000).unwrap();
    assert_eq!(counts.len(), 1000);
    assert_eq!(counts.iter().sum::<usize>(), 4);
}

#[test]
fn gathering_takes_an_images_positions_in_observation_order() {
    let (mut point, mut image, mut uv, points, at_infinity) = three_kinds();
    // A second position seen by image 0, listed first.
    point.insert(0, 0);
    image.insert(0, 0);
    uv.insert(0, [395.0, 401.0]);
    let got =
        gather_image_correspondences(0, &point, &image, &uv, &points, Some(&at_infinity)).unwrap();
    assert_eq!(got.observation_indexes, vec![0, 1]);
    assert_eq!(got.uv, vec![uv[0], uv[1]]);
    assert_eq!(got.points, vec![points[0], points[0]]);
    // With no flags the direction's row is gathered as a position.
    let got = gather_image_correspondences(0, &point, &image, &uv, &points, None).unwrap();
    assert_eq!(got.observation_indexes, vec![0, 1, 3]);
    assert_eq!(got.points[2], points[1]);
    // Image 2 sees only the direction, and image 9 is named by no row.
    for image_index in [2, 9] {
        let got = gather_image_correspondences(
            image_index,
            &point,
            &image,
            &uv,
            &points,
            Some(&at_infinity),
        )
        .unwrap();
        assert_eq!(got, ImageCorrespondences::default());
    }
    // Its length is the image's count.
    let counts =
        count_observations_of_finite_points(&point, &image, &points, Some(&at_infinity), None, 3)
            .unwrap();
    assert_eq!(counts, vec![2, 1, 0]);
}

#[test]
fn gathering_refuses_arrays_that_do_not_fit() {
    let (point, image, uv, points, at_infinity) = three_kinds();
    let gather = |point: &[u32], image: &[u32], uv: &[[f64; 2]], flags: Option<&[bool]>| {
        gather_image_correspondences(0, point, image, uv, &points, flags).unwrap_err()
    };
    assert_eq!(
        gather(&point, &image[..2], &uv, None),
        length("image_indexes", 2, "point_indexes", 5)
    );
    assert_eq!(
        gather(&point, &image, &uv[..1], None),
        length("uv", 1, "point_indexes", 5)
    );
    assert_eq!(
        gather(&point, &image, &uv, Some(&at_infinity[..1])),
        length("point_at_infinity", 1, "points", 3)
    );
    assert_eq!(
        gather(&[0, 7, 1, 1, 2], &image, &uv, None),
        GrowthStepError::PointIndex {
            index: 1,
            point: 7,
            point_count: 3
        }
    );
}

#[test]
fn the_inlier_fraction_counts_every_correspondence_and_bounds_strictly() {
    let cam = test_cam();
    let r = UnitQuaternion::from_scaled_axis(Vector3::new(0.0, 0.1, 0.0));
    let t = Vector3::new(0.3, -0.1, 0.2);
    let world = [[0.0, 0.0, -5.0], [1.0, 0.5, -6.0], [-1.0, 0.2, -4.0]];
    let project = |x: &[f64; 3]| {
        let c = r * Vector3::new(x[0], x[1], x[2]) + t;
        let (u, v) = cam.ray_to_pixel([c.x, c.y, c.z]).unwrap();
        [u, v]
    };
    let mut uv: Vec<[f64; 2]> = world.iter().map(project).collect();
    let fraction = |uv: &[[f64; 2]], world: &[[f64; 3]], threshold: f64| {
        pose_inlier_fraction(&cam, &r, &t, uv, world, threshold).unwrap()
    };
    assert_eq!(fraction(&uv, &world, 3.0), 1.0);
    // 2 px off is inside 3 px and outside 2 px: the bound is strict.
    uv[1][0] += 2.0;
    assert_eq!(fraction(&uv, &world, 3.0), 1.0);
    assert_eq!(fraction(&uv, &world, 2.0), 2.0 / 3.0);
    // An unplaced point and a point behind the camera are counted and are
    // not inliers.
    let mut with_bad = world.to_vec();
    with_bad.push([f64::NAN; 3]);
    with_bad.push([0.0, 0.0, 5.0]);
    uv.push([400.0, 400.0]);
    uv.push([400.0, 400.0]);
    assert_eq!(fraction(&uv, &with_bad, 3.0), 3.0 / 5.0);
    // No correspondences give 0.
    assert_eq!(fraction(&[], &[], 3.0), 0.0);
}

#[test]
fn the_inlier_fraction_refuses_a_fisheye_point_on_the_far_side_of_its_ray() {
    // An equidistant fisheye maps both its axis and the antipode of the axis
    // to the principal point, so only the in-front rule tells them apart.
    let cam = CameraIntrinsics {
        model: CameraModel::EquidistantFisheye {
            focal_length: 138.0,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    };
    let r = UnitQuaternion::identity();
    let t = Vector3::zeros();
    // On the axis in front, past 90° off axis, and on the axis behind.
    let world = [[0.0, 0.0, -5.0], [3.0, 1.0, 1.5], [0.0, 0.0, 5.0]];
    let uv: Vec<[f64; 2]> = world
        .iter()
        .map(|x| {
            let (u, v) = cam.ray_to_pixel(*x).unwrap();
            [u, v]
        })
        .collect();
    assert_eq!(uv[2], [240.0, 240.0]);
    let fraction = pose_inlier_fraction(&cam, &r, &t, &uv, &world, 3.0).unwrap();
    assert_eq!(fraction, 2.0 / 3.0);
}

#[test]
fn the_inlier_fraction_refuses_an_observation_past_a_fisheye_reach() {
    // An `SFMTOOL_FISHEYE` lens that reaches a little over 314 px: the pixel
    // 1 px past the reach has no ray, though a point near the antipode lands
    // within a few pixels of it.
    let cam = CameraIntrinsics {
        model: CameraModel::SfmtoolFisheye {
            focal_length: 100.0,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
            bspline_theta_max: 2.0,
            bspline: vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.01],
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    };
    let r = UnitQuaternion::identity();
    let t = Vector3::zeros();
    let near_antipode = [0.02, 0.0, 4.0];
    let (u, v) = cam.ray_to_pixel(near_antipode).unwrap();
    // The reach: where the ray a hair off the antipode lands, toward +u.
    let (rim_u, _) = cam.ray_to_pixel([1e-9, 0.0, 1.0]).expect("in the domain");
    let past = [rim_u + 1.0, 240.0];
    assert_eq!(cam.pixel_to_ray(past[0], past[1]), None);
    assert!((u - past[0]).hypot(v - past[1]) < 3.0);
    let world = [near_antipode, near_antipode];
    let uv = [[u, v], past];
    let fraction = pose_inlier_fraction(&cam, &r, &t, &uv, &world, 3.0).unwrap();
    assert_eq!(fraction, 0.5);
}

#[test]
fn the_inlier_fraction_refuses_arrays_that_do_not_fit() {
    let cam = test_cam();
    let r = UnitQuaternion::identity();
    let t = Vector3::zeros();
    let uv = [[400.0, 400.0]; 2];
    let world = [[0.0, 0.0, -5.0]; 2];
    assert_eq!(
        pose_inlier_fraction(&cam, &r, &t, &uv, &world[..1], 3.0).unwrap_err(),
        length("points", 1, "uv", 2)
    );
    assert!(matches!(
        pose_inlier_fraction(&shutter_cam(), &r, &t, &uv, &world, 3.0).unwrap_err(),
        GrowthStepError::Camera(_)
    ));
}

/// Three cameras 1 apart along X looking along -Z, and the pixels at which
/// they see `world`, one observation per camera and point, sorted by point.
type Views = (
    Vec<UnitQuaternion<f64>>,
    Vec<Vector3<f64>>,
    Vec<u32>,
    Vec<u32>,
    Vec<[f64; 2]>,
);

fn three_views(cam: &CameraIntrinsics, world: &[[f64; 3]]) -> Views {
    let quats = vec![UnitQuaternion::identity(); 3];
    let trans: Vec<Vector3<f64>> = (0..3)
        .map(|i| Vector3::new(-(i as f64), 0.0, 0.0))
        .collect();
    let (mut point, mut image, mut uv) = (Vec::new(), Vec::new(), Vec::new());
    for (c, x) in world.iter().enumerate() {
        for (i, t) in trans.iter().enumerate() {
            let p = Vector3::new(x[0], x[1], x[2]) + t;
            let (u, v) = cam.ray_to_pixel([p.x, p.y, p.z]).unwrap();
            point.push(c as u32);
            image.push(i as u32);
            uv.push([u, v]);
        }
    }
    (quats, trans, point, image, uv)
}

#[test]
fn triangulating_fills_the_unplaced_rows_and_no_other() {
    let cam = test_cam();
    let world = [
        [0.5, 0.2, -6.0],
        [1.0, -0.3, -5.0],
        [0.2, 0.1, -7.0],
        [1.5, 0.4, -8.0],
    ];
    let (quats, trans, point, image, uv) = three_views(&cam, &world);
    // Point 0 unplaced, point 1 a position that is not where its rays meet,
    // point 2 a direction, point 3 unplaced with a stale direction flag.
    let before = vec![
        [f64::NAN; 3],
        [9.0, 9.0, 9.0],
        [0.0, 0.6, -0.8],
        [f64::NAN; 3],
    ];
    let mut points = before.clone();
    let mut flags = vec![false, false, true, true];
    let placed = triangulate_unplaced_points(
        &cam,
        &point,
        &image,
        &uv,
        &quats,
        &trans,
        &[true, true, false],
        &mut points,
        Some(&mut flags),
    )
    .unwrap();
    assert_eq!(placed, 2);
    for c in [0, 3] {
        for (got, want) in points[c].iter().zip(&world[c]) {
            assert!((got - want).abs() < 1e-9, "point {c}: {got} vs {want}");
        }
    }
    assert_eq!(points[1], before[1]);
    assert_eq!(points[2], before[2]);
    assert_eq!(flags, vec![false, false, true, false]);

    // With one posed image no point has two rays, so nothing is placed, and
    // with none posed the same.
    for posed in [[true, false, false], [false, false, false]] {
        let mut points = before.clone();
        let placed = triangulate_unplaced_points(
            &cam,
            &point,
            &image,
            &uv,
            &quats,
            &trans,
            &posed,
            &mut points,
            None,
        )
        .unwrap();
        assert_eq!(placed, 0);
        assert!(points[0][0].is_nan() && points[3][0].is_nan());
    }

    // No observations and no points: nothing to do.
    let placed =
        triangulate_unplaced_points(&cam, &[], &[], &[], &[], &[], &[], &mut [], None).unwrap();
    assert_eq!(placed, 0);
}

#[test]
fn triangulating_counts_only_the_rows_that_end_placed() {
    let cam = test_cam();
    // Point 0 is seen by images 0 and 1, point 1 by images 1 and 2, whose
    // translation is not finite: its solve gives no finite point.
    let world = [[0.5, 0.2, -6.0], [1.0, -0.3, -5.0]];
    let (quats, mut trans, point, image, uv) = three_views(&cam, &world);
    let keep: Vec<usize> = (0..point.len())
        .filter(|&k| (point[k], image[k]) != (0, 2) && (point[k], image[k]) != (1, 0))
        .collect();
    let point: Vec<u32> = keep.iter().map(|&k| point[k]).collect();
    let image: Vec<u32> = keep.iter().map(|&k| image[k]).collect();
    let uv: Vec<[f64; 2]> = keep.iter().map(|&k| uv[k]).collect();
    assert_eq!(point, [0, 0, 1, 1]);
    trans[2] = Vector3::new(f64::NAN, f64::NAN, f64::NAN);

    // An unplaced row can hold an infinity as well as a NaN.
    let mut points = vec![[f64::NAN; 3], [f64::INFINITY, 0.0, 0.0]];
    let mut flags = vec![true, true];
    let placed = triangulate_unplaced_points(
        &cam,
        &point,
        &image,
        &uv,
        &quats,
        &trans,
        &[true; 3],
        &mut points,
        Some(&mut flags),
    )
    .unwrap();
    assert!(points[0][0].is_finite());
    // The row of point 1 was written, and is still unplaced.
    assert!(points[1].iter().all(|v| v.is_nan()), "{:?}", points[1]);
    assert_eq!(placed, 1);
    assert_eq!(flags, vec![false, false]);
}

#[test]
fn triangulating_does_not_read_the_pose_of_an_image_that_is_not_posed() {
    let cam = test_cam();
    let world = [[0.5, 0.2, -6.0]];
    let (mut quats, mut trans, point, image, uv) = three_views(&cam, &world);
    let run = |quats: &[UnitQuaternion<f64>], trans: &[Vector3<f64>]| {
        let mut points = vec![[f64::NAN; 3]];
        triangulate_unplaced_points(
            &cam,
            &point,
            &image,
            &uv,
            quats,
            trans,
            &[true, true, false],
            &mut points,
            None,
        )
        .unwrap();
        points[0]
    };
    let first = run(&quats, &trans);
    quats[2] = UnitQuaternion::from_scaled_axis(Vector3::new(0.3, 0.2, 0.1));
    trans[2] = Vector3::new(f64::NAN, 4.0, 5.0);
    assert_eq!(run(&quats, &trans), first);
    // The same pose on a posed image moves the point.
    quats[1] = quats[2];
    assert_ne!(run(&quats, &trans), first);
}

#[test]
fn triangulating_refuses_arrays_that_do_not_fit() {
    let cam = test_cam();
    let world = [[0.5, 0.2, -6.0], [1.0, -0.3, -5.0]];
    let (quats, trans, point, image, uv) = three_views(&cam, &world);
    let posed = [true; 3];
    #[allow(clippy::too_many_arguments)]
    fn run(
        cam: &CameraIntrinsics,
        point: &[u32],
        image: &[u32],
        uv: &[[f64; 2]],
        quats: &[UnitQuaternion<f64>],
        trans: &[Vector3<f64>],
        posed: &[bool],
        flags: usize,
    ) -> GrowthStepError {
        let before = vec![[f64::NAN; 3]; 2];
        let mut points = before.clone();
        let mut flags = vec![false; flags];
        let err = triangulate_unplaced_points(
            cam,
            point,
            image,
            uv,
            quats,
            trans,
            posed,
            &mut points,
            Some(&mut flags),
        )
        .unwrap_err();
        // Refused before anything is written.
        assert!(points.iter().all(|row| row[0].is_nan()));
        err
    }
    assert_eq!(
        run(&cam, &point, &image[..5], &uv, &quats, &trans, &posed, 2),
        length("image_indexes", 5, "point_indexes", 6)
    );
    assert_eq!(
        run(&cam, &point, &image, &uv[..2], &quats, &trans, &posed, 2),
        length("uv", 2, "point_indexes", 6)
    );
    assert_eq!(
        run(&cam, &point, &image, &uv, &quats, &trans[..2], &posed, 2),
        length("translations", 2, "quaternions", 3)
    );
    assert_eq!(
        run(&cam, &point, &image, &uv, &quats, &trans, &posed[..1], 2),
        length("posed", 1, "quaternions", 3)
    );
    assert_eq!(
        run(&cam, &point, &image, &uv, &quats, &trans, &posed, 3),
        length("point_at_infinity", 3, "points", 2)
    );
    assert_eq!(
        run(
            &cam,
            &[0, 0, 0, 1, 1, 2],
            &image,
            &uv,
            &quats,
            &trans,
            &posed,
            2
        ),
        GrowthStepError::PointIndex {
            index: 5,
            point: 2,
            point_count: 2
        }
    );
    assert_eq!(
        run(
            &cam,
            &point,
            &[0, 1, 2, 0, 3, 2],
            &uv,
            &quats,
            &trans,
            &posed,
            2
        ),
        GrowthStepError::ImageIndex {
            index: 4,
            image: 3,
            image_count: 3
        }
    );
    assert_eq!(
        run(
            &cam,
            &[0, 1, 0, 1, 1, 1],
            &image,
            &uv,
            &quats,
            &trans,
            &posed,
            2
        ),
        GrowthStepError::PointIndexesDecrease { index: 2 }
    );
    assert!(matches!(
        run(
            &shutter_cam(),
            &point,
            &image,
            &uv,
            &quats,
            &trans,
            &posed,
            2
        ),
        GrowthStepError::Camera(_)
    ));
}

#[test]
fn each_error_names_what_is_wrong() {
    assert_eq!(
        length("uv", 1, "point_indexes", 5).to_string(),
        "uv has 1 entries but point_indexes has 5"
    );
    assert_eq!(
        GrowthStepError::PointIndex {
            index: 3,
            point: 7,
            point_count: 4
        }
        .to_string(),
        "point_indexes[3] is 7, and there are 4 points"
    );
    assert_eq!(
        GrowthStepError::ImageIndex {
            index: 2,
            image: 9,
            image_count: 5
        }
        .to_string(),
        "image_indexes[2] is 9, and there are 5 images"
    );
    assert_eq!(
        GrowthStepError::PointIndexesDecrease { index: 2 }.to_string(),
        "point_indexes must be nondecreasing, and point_indexes[2] is less than the entry \
         before it"
    );
    assert_eq!(
        GrowthStepError::Camera("no".into()).to_string(),
        "camera: no"
    );
    assert_eq!(
        GrowthStepError::ImageCountTooLarge {
            image_count: 1 << 40
        }
        .to_string(),
        "image_count is 1099511627776, and at most 134217728 images are counted"
    );
    assert_eq!(
        GrowthStepError::OutOfMemory { image_count: 7 }.to_string(),
        "could not allocate the counts of 7 images"
    );
}
