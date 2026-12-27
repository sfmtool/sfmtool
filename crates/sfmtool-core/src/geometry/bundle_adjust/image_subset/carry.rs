// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The pose of an image the placement could not fit: the one it had before the
//! subset's adjustment, moved as that adjustment moved the subset's images
//! nearest it. The rule and its measurements are in
//! `specs/core/geometry/image-subset-adjustment.md` § "The carried poses".

use nalgebra::{UnitQuaternion, Vector3};

use super::pose_sets::{median_pose, similarity_between, Poses};
use super::ImageUnits;

/// How many of the subset's images, the nearest, an image is carried by. Odd,
/// so that each median is one of the values, and seven, so that three
/// neighbours that moved apart from the rest do not decide it. The result
/// hardly depends on it:
/// `specs/core/geometry/image-subset-adjustment-measurements.md` § "The
/// carried poses".
pub(super) const CARRY_NEIGHBOURS: usize = 7;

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
    let scale = similarity_between(before, &after, placed).map_or(1.0, |fit| fit.scale);
    // Per anchor: its centre before and after, and its turn.
    let moves: Vec<(Vector3<f64>, Vector3<f64>, UnitQuaternion<f64>)> = anchors
        .iter()
        .map(|&j| (before.centre(j), after.centre(j), before.turn(&after, j)))
        .collect();
    // The mean centre of each unit's images.
    let mut middles = vec![(Vector3::zeros(), 0.0); units.ids.len()];
    for (i, &unit) in units.of_image.iter().enumerate() {
        let (sum, count) = &mut middles[unit as usize];
        *sum += before.centre(i);
        *count += 1.0;
    }
    let mut members: Vec<Vec<usize>> = vec![Vec::new(); units.ids.len()];
    for &i in images {
        members[units.of_image[i] as usize].push(i);
    }
    for (members, (sum, count)) in members.iter().zip(middles) {
        if members.is_empty() {
            continue;
        }
        let middle: Vector3<f64> = sum / count;
        let mut near: Vec<(f64, usize)> = moves
            .iter()
            .enumerate()
            .map(|(k, (centre, _, _))| ((centre - middle).norm_squared(), k))
            .collect();
        // By distance, and then by the image's index, which `anchors` is in
        // the order of.
        near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        near.truncate(CARRY_NEIGHBOURS);
        let neighbours = || near.iter().map(|&(_, k)| &moves[k]);
        let (turn, place) = median_pose(
            neighbours().map(|&(_, _, turn)| turn),
            neighbours().map(|(from, to, turn)| to + scale * (turn * (middle - from))),
            &moves[near[0].1].2.coords,
        );
        for &i in members {
            let centre = place + scale * (turn * (before.centre(i) - middle));
            quats[i] = before.quats[i] * turn.inverse();
            trans[i] = -(quats[i] * centre);
        }
    }
    true
}

#[cfg(test)]
mod tests;
