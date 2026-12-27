// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The carried poses on states laid out by hand: the motion is exact where the
//! neighbours moved alike, the nearest ones and not the others give it, a rig
//! frame keeps its shape, and few neighbours, none, and no scale are handled.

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
