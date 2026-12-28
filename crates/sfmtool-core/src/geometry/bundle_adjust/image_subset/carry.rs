// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The pose of an image the placement could not fit: the one it had before the
//! subset's adjustment, moved as that adjustment moved the subset's images
//! nearest it, or a refined one where the image's observations support it more
//! and it lies within the run's reach of the carried one. The rules and their
//! measurements are in `specs/core/geometry/image-subset-adjustment.md` § "The
//! carried poses".

use nalgebra::{UnitQuaternion, Vector3};

use super::pose_sets::{median_pose, similarity_between, Poses};
use super::{ImagePoseRefinement, ImagePoseRefinementEnd, ImageUnits};
use crate::numeric::median_in_place;

/// How many of the subset's images, the nearest, an image is carried by. Odd,
/// so that each median is one of the values, and seven, so that three
/// neighbours that moved apart from the rest do not decide it. The result
/// hardly depends on it:
/// `specs/core/geometry/image-subset-adjustment-measurements.md` § "The
/// carried poses".
pub(super) const CARRY_NEIGHBOURS: usize = 7;

/// How many times the median distance of the run's fitting images from their
/// carried poses a refined pose may lie from the carried one. On a large
/// capture 2 to 4 let through no pose over 5° off and 5 lets through four;
/// on small ones 4 leaves the most images within 1°. It is tuned on those runs:
/// `specs/core/geometry/image-subset-adjustment-measurements.md` § "The reach".
const REACH_MEDIANS: f64 = 4.0;

/// One image's pose, world to camera.
type Pose = (UnitQuaternion<f64>, Vector3<f64>);

/// The motions of the subset's images, `anchors`, between two states, by which
/// the other images are carried.
struct Carrier<'a> {
    before: &'a Poses<'a>,
    units: &'a ImageUnits,
    /// The images the motions are of.
    anchors: &'a [usize],
    /// Per anchor: its centre before and after, and its turn.
    moves: Vec<(Vector3<f64>, Vector3<f64>, UnitQuaternion<f64>)>,
    /// The mean centre before of each unit's images.
    middles: Vec<Vector3<f64>>,
    /// The scale between the two states.
    scale: f64,
}

/// Where a unit goes: its turn, its middle before and its middle after.
struct UnitMotion {
    turn: UnitQuaternion<f64>,
    from: Vector3<f64>,
    to: Vector3<f64>,
}

impl<'a> Carrier<'a> {
    /// The scale is fitted over `placed`, and is 1 where none is positive.
    fn new(
        before: &'a Poses<'a>,
        after: &Poses<'_>,
        anchors: &'a [usize],
        placed: &[usize],
        units: &'a ImageUnits,
    ) -> Self {
        let mut middles = vec![(Vector3::zeros(), 0.0); units.ids.len()];
        for (i, &unit) in units.of_image.iter().enumerate() {
            let (sum, count) = &mut middles[unit as usize];
            *sum += before.centre(i);
            *count += 1.0;
        }
        Carrier {
            before,
            units,
            anchors,
            moves: anchors
                .iter()
                .map(|&j| (before.centre(j), after.centre(j), before.turn(after, j)))
                .collect(),
            middles: middles.into_iter().map(|(sum, n)| sum / n).collect(),
            scale: similarity_between(before, after, placed).map_or(1.0, |fit| fit.scale),
        }
    }

    /// Where the unit goes with the anchors nearest its middle, those of its
    /// own images left out where `others_only`; `None` with no anchor.
    fn motion(&self, unit: usize, others_only: bool) -> Option<UnitMotion> {
        let from = self.middles[unit];
        let mut near: Vec<(f64, usize)> = self
            .moves
            .iter()
            .enumerate()
            .filter(|&(k, _)| !others_only || self.units.of_image[self.anchors[k]] as usize != unit)
            .map(|(k, (centre, _, _))| ((centre - from).norm_squared(), k))
            .collect();
        // By distance, and then by the image's index, which `anchors` is in
        // the order of.
        let order = |a: &(f64, usize), b: &(f64, usize)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if near.len() > CARRY_NEIGHBOURS {
            near.select_nth_unstable_by(CARRY_NEIGHBOURS, order);
            near.truncate(CARRY_NEIGHBOURS);
        }
        near.sort_unstable_by(order);
        let nearest = near.first()?.1;
        let neighbours = || near.iter().map(|&(_, k)| &self.moves[k]);
        let (turn, to) = median_pose(
            neighbours().map(|&(_, _, turn)| turn),
            neighbours().map(|(was, is, turn)| is + self.scale * (turn * (from - was))),
            &self.moves[nearest].2.coords,
        );
        Some(UnitMotion { turn, from, to })
    }

    /// Image `i`'s pose before, moved by its unit's motion.
    fn pose(&self, i: usize, m: &UnitMotion) -> Pose {
        let centre = m.to + self.scale * (m.turn * (self.before.centre(i) - m.from));
        let quat = self.before.quats[i] * m.turn.inverse();
        (quat, -(quat * centre))
    }
}

/// The angle between two poses' rotations, radians, and the distance between
/// their centres.
fn apart(a: &Pose, b: &Pose) -> (f64, f64) {
    let centre = |(q, t): &Pose| -(q.inverse() * t);
    (a.0.angle_to(&b.0), (centre(a) - centre(b)).norm())
}

/// How far from its carried pose an image of this run may lie: an angle,
/// radians, and a distance between centres.
#[derive(Clone, Copy, Debug)]
pub(super) struct Reach {
    angle: f64,
    distance: f64,
}

impl Reach {
    /// Whether the two poses are within it of each other in both.
    fn holds(&self, a: &Pose, b: &Pose) -> bool {
        let (angle, distance) = apart(a, b);
        angle <= self.angle && distance <= self.distance
    }
}

/// The reach of the run: [`REACH_MEDIANS`] times the median, over the images
/// `placed`, of the angle and of the distance between the pose an image has in
/// `after` and the one the `anchors` nearest it carry it to, an image's own
/// unit not among them. `None` where no image has an anchor of another unit.
pub(super) fn carry_reach(
    before: &Poses<'_>,
    after: &Poses<'_>,
    anchors: &[usize],
    placed: &[usize],
    units: &ImageUnits,
) -> Option<Reach> {
    let carrier = Carrier::new(before, after, anchors, placed, units);
    let (mut angles, mut distances): (Vec<f64>, Vec<f64>) = placed
        .iter()
        .filter_map(|&i| {
            let motion = carrier.motion(units.of_image[i] as usize, true)?;
            let own = (after.quats[i], after.trans[i]);
            Some(apart(&own, &carrier.pose(i, &motion)))
        })
        .unzip();
    (!angles.is_empty()).then(|| Reach {
        angle: REACH_MEDIANS * median_in_place(&mut angles),
        distance: REACH_MEDIANS * median_in_place(&mut distances),
    })
}

/// The pose of an image the refinement could not fit, as
/// [`choose_pose`] chose it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Chosen {
    /// The pose its first refinement reached.
    First,
    /// The pose the subset's images carried it to.
    Carried,
    /// The pose a refinement from the carried pose reached.
    Again,
}

/// Which of its three poses an image the first refinement could not fit is
/// given, by its own observations: the refined pose, `first` from where the
/// image was or `again` from `carried`, that more of them agree with, `first`
/// at equal counts, if more agree with it than with the carried pose and it is
/// within `reach` of that pose; else the carried one. A pose of an image that
/// was not refined is not one of them, and with no `reach` neither is any.
///
/// At equal counts the two refinements have nearly always reached one pose,
/// where their costs would differ by rounding.
pub(super) fn choose_pose(
    carried: &Pose,
    first: (&Pose, &ImagePoseRefinement),
    again: (&Pose, &ImagePoseRefinement),
    reach: Option<&Reach>,
) -> Chosen {
    let Some(reach) = reach else {
        return Chosen::Carried;
    };
    let mut most = again.1.inliers_before;
    let mut chosen = Chosen::Carried;
    for (which, (pose, report)) in [(Chosen::First, first), (Chosen::Again, again)] {
        if report.inliers_after > most
            && report.end != ImagePoseRefinementEnd::Unconstrained
            && reach.holds(pose, carried)
        {
            (most, chosen) = (report.inliers_after, which);
        }
    }
    chosen
}

/// Gives each image of `images` its pose of `before`, moved by the motion from
/// `before` to the present poses of the [`CARRY_NEIGHBOURS`] images of
/// `anchors` nearest it, or of every one where there are fewer.
///
/// The images of one unit are moved by one similarity, so a rig frame carried
/// whole keeps its shape: the neighbours are those whose centres are nearest
/// the mean centre `f` of the unit's images, all in `before`. Each neighbour
/// says where `f` goes if it moved rigidly with that neighbour, offsets scaled
/// by the one scale between the two states, which is fitted over `placed`. The
/// unit turns by the median of the neighbours' turns about the median of those
/// places.
///
/// With no anchor nothing is moved: the poses are those of `before`. With no
/// positive scale between the two states the offsets keep their size. Returns
/// whether the images were moved.
pub(super) fn carry_poses(
    before: &Poses<'_>,
    quats: &mut [UnitQuaternion<f64>],
    trans: &mut [Vector3<f64>],
    images: &[usize],
    anchors: &[usize],
    placed: &[usize],
    units: &ImageUnits,
) -> bool {
    for &i in images {
        quats[i] = before.quats[i];
        trans[i] = before.trans[i];
    }
    if images.is_empty() || anchors.is_empty() {
        return false;
    }
    let after = Poses {
        quats: &*quats,
        trans: &*trans,
    };
    let carrier = Carrier::new(before, &after, anchors, placed, units);
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); units.ids.len()];
    for &i in images {
        members[units.of_image[i] as usize].push(i);
    }
    for (unit, members) in members.iter().enumerate() {
        if members.is_empty() {
            continue;
        }
        if let Some(motion) = carrier.motion(unit, false) {
            for &i in members {
                (quats[i], trans[i]) = carrier.pose(i, &motion);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests;
