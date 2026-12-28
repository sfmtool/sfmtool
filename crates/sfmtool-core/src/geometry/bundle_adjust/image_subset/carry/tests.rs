// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The carried poses on states laid out by hand: the motion is exact where the
//! neighbours moved alike, the nearest ones and not the others give it, a rig
//! frame keeps its shape, and few neighbours, none, and no scale are handled;
//! how far a refined pose may lie from the carried one; and which of an image's
//! three poses it is given.

use super::*;
use crate::geometry::bundle_adjust::image_subset::image_units;

/// Poses that a test changes.
#[derive(Clone, Debug, PartialEq)]
struct State {
    quats: Vec<UnitQuaternion<f64>>,
    trans: Vec<Vector3<f64>>,
}

impl State {
    /// `n` cameras on a line with spacing 1, wobbling off it, each looking its
    /// own way.
    fn line(n: usize) -> State {
        let quats: Vec<_> = (0..n)
            .map(|i| {
                let a = i as f64;
                UnitQuaternion::from_euler_angles(0.7 * a, 0.3 - 0.4 * a, 1.1 * a)
            })
            .collect();
        let trans = quats
            .iter()
            .enumerate()
            .map(|(i, q)| {
                let a = i as f64;
                -(q * Vector3::new(a, 0.4 * (1.7 * a).sin(), 0.3 * (2.3 * a).cos()))
            })
            .collect();
        State { quats, trans }
    }

    fn poses(&self) -> Poses<'_> {
        Poses {
            quats: &self.quats,
            trans: &self.trans,
        }
    }

    /// Image `i` moved by a similarity of the world.
    fn moved(&self, i: usize, m: &Motion) -> (UnitQuaternion<f64>, Vector3<f64>) {
        let q = self.quats[i] * m.turn.inverse();
        let centre = m.scale * (m.turn * self.poses().centre(i)) + m.shift;
        (q, -(q * centre))
    }

    fn put(&mut self, i: usize, (q, t): (UnitQuaternion<f64>, Vector3<f64>)) {
        self.quats[i] = q;
        self.trans[i] = t;
    }

    /// The largest of the angle and the offset between image `i`'s pose and
    /// `pose`.
    fn off(&self, i: usize, (q, t): (UnitQuaternion<f64>, Vector3<f64>)) -> f64 {
        let centre = -(q.inverse() * t);
        self.quats[i]
            .angle_to(&q)
            .max((self.poses().centre(i) - centre).norm())
    }

    fn carry(
        &mut self,
        before: &State,
        images: &[usize],
        anchors: &[usize],
        placed: &[usize],
        frames: Option<&[u32]>,
    ) -> bool {
        let units = image_units(self.quats.len(), frames);
        carry_poses(
            &before.poses(),
            &mut self.quats,
            &mut self.trans,
            images,
            anchors,
            placed,
            &units,
        )
    }
}

struct Motion {
    turn: UnitQuaternion<f64>,
    scale: f64,
    shift: Vector3<f64>,
}

fn motion(angles: [f64; 3], scale: f64, shift: [f64; 3]) -> Motion {
    Motion {
        turn: UnitQuaternion::from_euler_angles(angles[0], angles[1], angles[2]),
        scale,
        shift: shift.into(),
    }
}

/// A pose a failed refinement could have left.
fn lost() -> (UnitQuaternion<f64>, Vector3<f64>) {
    (
        UnitQuaternion::from_euler_angles(2.0, 1.0, 0.0),
        Vector3::new(1e9, 0.0, 3.0),
    )
}

#[test]
fn an_image_moves_as_its_nearest_neighbours_did() {
    // Fifteen cameras on a line, image 3 lost. Its seven nearest, 0 to 7, move
    // by one similarity, but for two of them, and the rest by another.
    let before = State::line(15);
    let near = motion([0.2, -0.5, 0.9], 2.5, [4.0, -3.0, 8.0]);
    let far = motion([-0.8, 0.1, 0.3], 2.5, [-9.0, 1.0, 2.0]);
    let mut state = before.clone();
    let anchors: Vec<usize> = (0..15).filter(|&i| i != 3).collect();
    for &i in &anchors {
        let m = if i > 7 || i == 2 || i == 5 {
            &far
        } else {
            &near
        };
        state.put(i, before.moved(i, m));
    }
    state.put(3, lost());
    // The scale is read from images that moved together.
    let placed = [0, 1, 4, 6, 7];
    assert!(state.carry(&before, &[3], &anchors, &placed, None));
    let off = state.off(3, before.moved(3, &near));
    assert!(off < 1e-9, "{off} from the neighbours' motion");
    // No other image is moved.
    assert_eq!(
        (state.quats[12], state.trans[12]),
        before.moved(12, &far),
        "image 12"
    );

    // An image at the other end has the others for its neighbours.
    state.put(13, lost());
    let anchors: Vec<usize> = (0..15).filter(|&i| i != 3 && i != 13).collect();
    assert!(state.carry(&before, &[13], &anchors, &placed, None));
    let off = state.off(13, before.moved(13, &far));
    assert!(off < 1e-9, "{off} from the far neighbours' motion");
}

#[test]
fn a_rig_frame_carried_whole_keeps_its_shape() {
    // Images 6 and 7 are one frame. Every other image moved a little its own
    // way, so the images nearest 6 and those nearest 7 do not agree.
    let before = State::line(14);
    let frames: Vec<u32> = (0..14).map(|i| i / 2).collect();
    let anchors: Vec<usize> = (0..14).filter(|i| i / 2 != 3).collect();
    let mut start = before.clone();
    for &i in &anchors {
        let a = 0.02 * (3.1 * i as f64).sin();
        let m = motion([a, 0.3 + 2.0 * a, -a], 1.0, [5.0 * a, 1.0, -a]);
        start.put(i, before.moved(i, &m));
    }
    // The pose of image 7 in image 6's camera, and the length of its offset.
    let between = |s: &State| {
        (
            s.quats[7] * s.quats[6].inverse(),
            s.quats[6] * (s.poses().centre(7) - s.poses().centre(6)),
        )
    };
    let (turn, offset) = between(&before);
    let mut whole = start.clone();
    assert!(whole.carry(&before, &[6, 7], &anchors, &anchors, Some(&frames)));
    let (turn_after, offset_after) = between(&whole);
    assert!(turn_after.angle_to(&turn) < 1e-7);
    let scale = offset_after.norm() / offset.norm();
    assert!((offset_after - scale * offset).norm() < 1e-9);
    assert!((scale - 1.0).abs() < 0.05, "scale {scale}");
    assert!(whole.quats[6].angle_to(&before.quats[6]) > 0.2);

    // Carried as two images they come apart.
    let mut apart = start.clone();
    assert!(apart.carry(&before, &[6, 7], &anchors, &anchors, None));
    let (turn_apart, _) = between(&apart);
    assert!(turn_apart.angle_to(&turn) > 1e-3);

    // A frame's image is carried alike when the other is not: the neighbours
    // are the frame's.
    let mut one = start.clone();
    assert!(one.carry(&before, &[6], &anchors, &anchors, Some(&frames)));
    assert_eq!(
        (one.quats[6], one.trans[6]),
        (whole.quats[6], whole.trans[6])
    );
    assert_eq!(
        (one.quats[7], one.trans[7]),
        (start.quats[7], start.trans[7])
    );
}

#[test]
fn few_neighbours_and_no_scale_still_carry_and_none_keeps_the_pose() {
    let before = State::line(6);
    let m = motion([0.4, 0.2, -0.3], 1.0, [1.0, 2.0, 3.0]);
    let mut state = before.clone();
    state.put(4, before.moved(4, &m));
    state.put(1, lost());

    // One neighbour: the image moves rigidly with it. One image has no
    // distance to read a scale from.
    let mut one = state.clone();
    assert!(one.carry(&before, &[1], &[4], &[4], None));
    let off = one.off(1, before.moved(1, &m));
    assert!(off < 1e-9, "{off}");

    // None: the pose from before, and the call says it moved nothing.
    let mut none = state.clone();
    assert!(!none.carry(&before, &[1], &[], &[4], None));
    assert_eq!(
        (none.quats[1], none.trans[1]),
        (before.quats[1], before.trans[1])
    );

    // Centres mirrored through a point have no positive scale, and the offset
    // from the neighbour keeps its size.
    let mut mirrored = before.clone();
    for i in 0..6 {
        mirrored.trans[i] = -before.trans[i];
    }
    mirrored.put(1, lost());
    let placed = [0, 2, 3, 4, 5];
    assert!(mirrored.carry(&before, &[1], &[4], &placed, None));
    let gap = |s: &State| (s.poses().centre(1) - s.poses().centre(4)).norm();
    assert!((gap(&mirrored) - gap(&before)).abs() < 1e-9);
}

#[test]
fn the_reach_is_four_times_the_median_distance_from_the_carried_poses() {
    // Every image moved a little its own way; the even ones carry.
    // Images 16 to 31 stand where 0 to 15 do, and are not placed.
    let mut before = State::line(16);
    before.quats.extend_from_within(..);
    before.trans.extend_from_within(..);
    let mut after = before.clone();
    for i in 0..32 {
        let a = 0.03 * (2.9 * (i % 16) as f64).sin();
        let m = motion([a, 0.3 - a, 2.0 * a], 1.5, [3.0 * a, 1.0, -a]);
        after.put(i, before.moved(i, &m));
    }
    let anchors: Vec<usize> = (0..16).step_by(2).collect();
    let placed: Vec<usize> = (0..16).filter(|&i| i != 11).collect();
    let pairs: Vec<u32> = (0..32).map(|i| i / 2).collect();
    for frames in [None, Some(&pairs[..])] {
        // Each image's twin, carried by the anchors that are not of the image's
        // unit.
        let (mut angles, mut distances): (Vec<f64>, Vec<f64>) = placed
            .iter()
            .map(|&i| {
                let of_others: Vec<usize> = anchors
                    .iter()
                    .copied()
                    .filter(|&j| j != i && (frames.is_none() || j / 2 != i / 2))
                    .collect();
                let mut to = after.clone();
                assert!(to.carry(&before, &[i + 16], &of_others, &placed, frames));
                (
                    to.quats[i + 16].angle_to(&after.quats[i]),
                    (to.poses().centre(i + 16) - after.poses().centre(i)).norm(),
                )
            })
            .unzip();
        let reach = |units: &ImageUnits, anchors: &[usize]| {
            carry_reach(&before.poses(), &after.poses(), anchors, &placed, units)
        };
        let units = image_units(32, frames);
        let got = reach(&units, &anchors).unwrap();
        let expected = (
            4.0 * median_in_place(&mut angles),
            4.0 * median_in_place(&mut distances),
        );
        assert!(expected.0 > 0.01 && expected.1 > 0.01, "{expected:?}");
        assert!(
            (got.angle - expected.0).abs() < 1e-9,
            "{got:?}, {expected:?}"
        );
        assert!(
            (got.distance - expected.1).abs() < 1e-9,
            "{got:?}, {expected:?}"
        );
        assert!(reach(&units, &[]).is_none());
    }
    // One frame of anchors has no other to be carried by, and here no other
    // image is placed.
    let one = carry_reach(
        &before.poses(),
        &after.poses(),
        &[4, 5],
        &[4, 5],
        &image_units(32, Some(&pairs)),
    );
    assert!(one.is_none());
}

#[test]
fn an_image_gets_the_pose_most_of_its_observations_agree_with_within_reach() {
    use ImagePoseRefinementEnd::{Stuck, Unconstrained};
    let at = |angle: f64, x: f64| -> Pose {
        let q = UnitQuaternion::from_euler_angles(0.0, angle, 0.0);
        (q, -(q * Vector3::new(x, 0.0, 0.0)))
    };
    let report = |end, inliers_before, inliers_after| ImagePoseRefinement {
        image: 0,
        end,
        iterations: 1,
        evaluations: 1,
        observations: 40,
        observations_of_finite_points: 40,
        used: 40,
        down_weighted: 0,
        set_aside: 0,
        inliers_before,
        inliers_after,
        start_cost: 0.0,
        cost: 0.0,
    };
    let reach = Reach {
        angle: 0.2,
        distance: 3.0,
    };
    let near = at(0.1, 2.0);
    // 5 of the observations agree with the carried pose.
    let choose = |first: (Pose, usize), again: (Pose, usize), end, reach| {
        choose_pose(
            &at(0.0, 0.0),
            (&first.0, &report(end, 0, first.1)),
            (&again.0, &report(end, 5, again.1)),
            reach,
        )
    };
    let within = Some(&reach);
    // The most observations; at equal counts the first refinement's pose; and
    // the carried pose where neither has more than it.
    let cases = [
        (9, 8, Chosen::First),
        (8, 9, Chosen::Again),
        (9, 9, Chosen::First),
        (5, 4, Chosen::Carried),
        (5, 6, Chosen::Again),
    ];
    for (n1, n2, expected) in cases {
        let got = choose((near, n1), (near, n2), Stuck, within);
        assert_eq!(got, expected, "{n1} and {n2}");
    }
    // Too far in either measure, a pose is not taken however many agree.
    for far in [at(0.3, 0.0), at(0.0, 4.0)] {
        let got = choose((far, 30), (near, 7), Stuck, within);
        assert_eq!(got, Chosen::Again);
        let got = choose((far, 30), (far, 30), Stuck, within);
        assert_eq!(got, Chosen::Carried);
    }
    // Nor one of an image that was not refined, nor any without a reach.
    let best = (near, 30);
    assert_eq!(choose(best, best, Unconstrained, within), Chosen::Carried);
    assert_eq!(choose(best, best, Stuck, None), Chosen::Carried);
}
