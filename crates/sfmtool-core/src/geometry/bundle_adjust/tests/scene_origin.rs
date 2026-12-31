// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A solve does not depend on where the scene's origin is: with the scene moved
//! a million units from it, a solve gives the same cameras relative to the same
//! points, to the rounding of the coordinates.

use super::*;

/// How far these tests move the scene: 10⁶ units, where a scene stated in a
/// metric map projection can lie. One unit in the last place of a coordinate
/// this large is 1.2·10⁻¹⁰.
const MOVE: Vector3<f64> = Vector3::new(4.8e5, -6.0e5, 6.4e5);

/// How far two answers may lie apart, in radians and in the distance between
/// the first and the last camera, about 6 units. A camera-frame point is the
/// sum of coordinates this large, so it is off by a few units in the last
/// place, some 5·10⁻¹⁰ units. The pixels of these scenes are exact, so both
/// solves end where that rounding stops them; 10⁻⁶ allows for the scene to
/// multiply it by a thousand and more.
const TOLERANCE: f64 = 1e-6;

/// The scene moved by [`MOVE`]: its cameras and its positions, the directions
/// `mask` marks left as they are.
fn moved(s: &Scene, mask: &[bool]) -> Scene {
    let mut out = s.clone();
    for (q, t) in out.quats.iter().zip(&mut out.trans) {
        *t -= q * MOVE;
    }
    for (x, _) in out.points.iter_mut().zip(mask).filter(|(_, &dir)| !dir) {
        *x = (Vector3::from(*x) + MOVE).into();
    }
    out
}

/// The scene in its first camera's frame, in units of the distance from the
/// first camera to the last: each camera's rotation, the centres and the
/// points. The rotation, the place and the size of the world, which a solve
/// leaves free, are taken out.
fn shape(s: &Scene) -> (Vec<UnitQuaternion<f64>>, Vec<Vector3<f64>>) {
    let centres = centres_of(s);
    let size = (centres[centres.len() - 1] - centres[0]).norm();
    let place = |x: Vector3<f64>| s.quats[0] * (x - centres[0]) / size;
    let turns = s.quats.iter().map(|q| q * s.quats[0].inverse()).collect();
    let points = s.points.iter().map(|x| Vector3::from(*x));
    (
        turns,
        centres.iter().copied().chain(points).map(place).collect(),
    )
}

/// Solves the scene of [`make_perturbed_scene`] at its own place and moved, and
/// checks that the two answers have one shape, the one the pixels were made
/// from.
fn check_moved_scene(cons: Option<&PointConstraints>, free_points: FreePointPolicy) {
    let truth = shape(&make_scene(6, 60));
    let start = make_perturbed_scene();
    let mask = vec![false; start.points.len()];
    for (mut s, what) in [
        (start.clone(), "at its own place"),
        (moved(&start, &mask), "moved"),
    ] {
        let out = run_constrained(&mut s, None, cons, free_points, None, false, &settings());
        assert!(out.point_at_infinity.iter().all(|&dir| !dir), "{what}");
        let got = shape(&s);
        let turn = got.0.iter().zip(&truth.0).map(|(a, b)| a.angle_to(b));
        let shift = got.1.iter().zip(&truth.1).map(|(a, b)| (a - b).norm());
        let (turn, shift) = (turn.fold(0.0, f64::max), shift.fold(0.0, f64::max));
        assert!(
            turn <= TOLERANCE && shift <= TOLERANCE,
            "{what}: a camera is turned by {turn:e}, and a camera or a point shifted by {shift:e}"
        );
    }
}

#[test]
fn positions_solve_alike_wherever_the_origin_is() {
    check_moved_scene(None, FreePointPolicy::NO_CROSS);
}

#[test]
fn points_in_inverse_depth_solve_alike_wherever_the_origin_is() {
    check_moved_scene(None, FreePointPolicy::CROSS);
}

#[test]
fn points_at_a_distance_from_cameras_solve_alike_wherever_the_origin_is() {
    // Every third point is held at its true distance from one camera, and every
    // third at its true distance from the mean of two.
    let truth = make_scene(6, 60);
    let centres = centres_of(&truth);
    let mut cons = PointConstraints::all_free(truth.points.len());
    for (p, x) in truth.points.iter().enumerate() {
        let x = Vector3::from(*x);
        let (from, reference) = match p % 3 {
            0 => (centres[4], DistanceReference::Image(4)),
            1 => (
                (centres[1] + centres[3]) / 2.0,
                DistanceReference::ImageMean(vec![1, 3]),
            ),
            _ => continue,
        };
        cons.constrain_distance(p, (x - from).norm(), Some(reference));
    }
    check_moved_scene(Some(&cons), FreePointPolicy::NO_CROSS);
}

#[test]
fn an_image_of_directions_alone_keeps_its_centre_far_from_the_origin() {
    let mut s = make_scene(6, 40);
    let centre = Vector3::new(8.0 * 0.5f64.sin(), 0.2, 8.0 * 0.5f64.cos());
    let level = UnitQuaternion::face_towards(&centre, &Vector3::y()).inverse();
    let last = s.quats.len();
    s.quats.push(level);
    s.trans.push(-(level * centre));
    let ids = add_direction_tracks(&mut s, 15, 500, 0.0);
    assert!(s.obs_img.iter().any(|&i| i as usize == last));
    let mask = dir_mask(&s, &ids);
    let mut s = moved(&s, &mask);
    let true_turn = level * s.quats[0].inverse();
    // The last camera turned by 0.7° about its own centre.
    s.quats[last] = UnitQuaternion::from_scaled_axis(Vector3::new(0.01, -0.008, 0.006)) * level;
    s.trans[last] = -(s.quats[last] * (centre + MOVE));
    let start = camera_centre(&s.quats[last], &s.trans[last]);
    let no_cross = FreePointPolicy::NO_CROSS;
    run_masked_with(&mut s, &mask, no_cross, false, &settings(), 12);

    let turn = (s.quats[last] * s.quats[0].inverse()).angle_to(&true_turn);
    assert!(turn <= TOLERANCE, "the camera is {turn:e} rad off");
    // Each of at most 60 turns rounds the centre by a few units in the last
    // place.
    let shift = (camera_centre(&s.quats[last], &s.trans[last]) - start).norm();
    assert!(shift <= 1e-7, "the camera centre moved by {shift:e}");
}

/// The point the cameras turn about lies among the points that are near them.
#[test]
fn the_middle_of_a_scene_is_among_its_near_points() {
    let s = make_scene(6, 60);
    let x: Vec<Vector3<f64>> = s.points.iter().map(|&x| x.into()).collect();
    let middle_of = |s: &Scene, x: &[Vector3<f64>], is_direction: &dyn Fn(usize) -> bool| {
        let pairs = s.obs_img.iter().zip(&s.obs_pt);
        let obs = pairs.map(|(&i, &p)| (i as usize, p as usize));
        scene_middle(&s.quats, &s.trans, x, is_direction, obs)
    };
    let middle = middle_of(&s, &x, &|_| false);
    let mean = x.iter().sum::<Vector3<f64>>() / x.len() as f64;
    assert!((middle - mean).norm() < 0.5, "{middle} against {mean}");

    // A point a million units off adds no more than its share of a reciprocal
    // distance, and one marked as a direction adds nothing.
    let mut far = x.clone();
    far[0] = far[0].normalize() * 1e6;
    let without = middle_of(&s, &x, &|p| p == 0);
    assert!((middle_of(&s, &far, &|_| false) - without).norm() < 1e-4);
    assert_eq!(middle_of(&s, &far, &|p| p == 0), without);

    // It moves with the scene, to the rounding of the coordinates.
    let away = moved(&s, &vec![false; x.len()]);
    let x_away: Vec<Vector3<f64>> = away.points.iter().map(|&x| x.into()).collect();
    let shift = middle_of(&away, &x_away, &|_| false) - middle;
    assert!((shift - MOVE).norm() < 1e-7);

    // With no point at a finite distance it is the mean of the centres.
    let centres = centres_of(&s);
    let mean = centres.iter().sum::<Vector3<f64>>() / centres.len() as f64;
    assert!((middle_of(&s, &x, &|_| true) - mean).norm() < 1e-12);
}
