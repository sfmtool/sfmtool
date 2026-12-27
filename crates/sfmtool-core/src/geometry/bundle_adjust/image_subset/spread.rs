// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The spread choice of an image subset: images, or rig frames, that together
//! see every part of the scene, and each part from several directions, read
//! from the poses, points and observations alone. The method is
//! `specs/core/geometry/image-subset-adjustment.md` § "The spread choice".

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use nalgebra::{UnitQuaternion, Vector3};
use rayon::prelude::*;

use super::{image_units, random_order, ImageUnits};
use crate::geometry::bundle_adjust::{check_length, check_observation_indexes, BaInputError};
use crate::numeric::quantile_in_place;
use crate::progress::{Cancelled, Progress};

/// How many times the points are cut in half: at most `2^8 = 256` cells.
const CUTS: usize = 8;
/// A cell of this many points or fewer is not cut again, so that a cell cut
/// from another holds at least four points, enough for an image to see it by
/// [`MIN_OBSERVATIONS`].
const MAX_UNCUT_POINTS: usize = 8;
/// Each cube face of the direction grid is divided into this many squares a
/// side, which makes a bin about 30° across.
const FACE_DIVISIONS: usize = 3;
/// The bins of the direction grid.
const DIRECTION_BINS: usize = 6 * FACE_DIVISIONS * FACE_DIVISIONS;
/// The observations a unit needs in a cell and direction bin to see it, so
/// that one stray observation does not count as seeing a part of the scene.
const MIN_OBSERVATIONS: u32 = 3;
/// The gain of a pair in a cell with no bin marked. Gains are whole numbers
/// so that their sums do not depend on the order of the terms and equal gains
/// compare equal; this one divides exactly by every count up to 16.
const FULL_GAIN: u64 = 720_720 << 20;

/// What [`choose_spread_image_subset`] chose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpreadImageSubset {
    /// The units chosen, in the order they were chosen: image indexes, or the
    /// frame indexes of the call's `image_frame`.
    pub units: Vec<u32>,
    /// How many of `units`, from the front, were chosen for the part of the
    /// scene they add; the rest are the random fill. Below `units.len()`, it
    /// is the capture's saturation point: with these units chosen, no other
    /// unit sees a part of the scene from a direction they do not.
    pub spread_units: usize,
    /// The images of `units`, ascending.
    pub images: Vec<usize>,
}

/// The refusals of [`choose_spread_image_subset`].
#[derive(Clone, Debug, PartialEq)]
pub enum SpreadImageSubsetError {
    /// An array length or an observation's index, as
    /// [`bundle_adjust_solve`](crate::geometry::bundle_adjust_solve) reports it.
    Input(BaInputError),
    /// `image_frame` is not one entry per image.
    ImageFrameLength {
        /// Its length.
        len: usize,
        /// The image count.
        num_images: usize,
    },
    /// An image has a pose with a component that is not finite.
    StartPose {
        /// The image.
        image: usize,
    },
    /// The call was cancelled.
    Cancelled,
}

impl std::fmt::Display for SpreadImageSubsetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(e) => e.fmt(f),
            Self::ImageFrameLength { len, num_images } => write!(
                f,
                "image_frame has {len} entries, not one per image ({num_images})"
            ),
            Self::StartPose { image } => write!(
                f,
                "image {image} has a pose with a component that is not finite"
            ),
            Self::Cancelled => write!(f, "the choice of the image subset was cancelled"),
        }
    }
}

impl std::error::Error for SpreadImageSubsetError {}

impl From<BaInputError> for SpreadImageSubsetError {
    fn from(e: BaInputError) -> Self {
        Self::Input(e)
    }
}

impl From<Cancelled> for SpreadImageSubsetError {
    fn from(_: Cancelled) -> Self {
        Self::Cancelled
    }
}

/// Chooses `size` units, images or, with `image_frame`, whole rig frames,
/// that together see every part of the scene, and each part from several
/// directions: the choice
/// [`ImageSubset::Spread`](super::ImageSubset::Spread) makes, for a caller
/// that wants the units in order or the capture's saturation point.
///
/// 1. The finite points with an observation are cut into up to 256 **cells**
///    by repeated median cuts, each along the axis the cell is widest on.
///    Every observation is of a cell from a **direction**, that of the ray
///    from its image's centre to its point, in one of 54 bins about 30°
///    across. A point at infinity has a direction and no position, so its
///    cell is its direction's bin, apart from the finite points' cells.
/// 2. A unit **sees** a cell from a direction where it has three
///    observations there or more. Each step takes the unit with the largest
///    sum, over what it sees that no chosen unit does, of `1/(1 + n)`, `n` the
///    directions the chosen units see that cell from; the one with more
///    observations and then the smaller index on a tie.
/// 3. Where no unit has anything to add, the capture is **saturated**, and
///    the rest of `size` is filled at random from `seed`, in the order
///    [`ImageSubset::Random`](super::ImageSubset::Random) takes units.
///
/// A `size` at or over the number of units chooses every one, so a call with
/// `size` the image count gives the saturation point in
/// [`SpreadImageSubset::spread_units`]. An observation whose point's row is
/// not finite, or lies on its image's centre, has no direction and is seen
/// from none.
///
/// The spread units do not depend on `seed`, and nothing depends on the
/// thread count.
///
/// `progress` receives the count of units chosen and, once the choice is
/// made, the value `gain_evaluations`, how many times a unit's gain was
/// computed.
///
/// # Errors
///
/// [`SpreadImageSubsetError::Input`] for an array not as long as what it is
/// parallel to or an observation of an image or point past the arrays,
/// [`SpreadImageSubsetError::ImageFrameLength`] and
/// [`SpreadImageSubsetError::StartPose`] as
/// [`bundle_adjust_image_subset`](super::bundle_adjust_image_subset) refuses
/// them, and [`SpreadImageSubsetError::Cancelled`] when `progress` was
/// cancelled.
#[allow(clippy::too_many_arguments)]
pub fn choose_spread_image_subset(
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &[[f64; 3]],
    obs_img: &[u32],
    obs_pt: &[u32],
    point_at_infinity: Option<&[bool]>,
    image_frame: Option<&[u32]>,
    size: usize,
    seed: u64,
    progress: &Progress<'_>,
) -> Result<SpreadImageSubset, SpreadImageSubsetError> {
    let (n_img, n_pt) = (quats.len(), points.len());
    check_length("trans", trans.len(), "quats", n_img)?;
    check_length("obs_pt", obs_pt.len(), "obs_img", obs_img.len())?;
    if let Some(mask) = point_at_infinity {
        check_length("point_at_infinity", mask.len(), "points", n_pt)?;
    }
    check_observation_indexes(obs_img, n_img, obs_pt, n_pt)?;
    if let Some(len) = image_frame.map(<[u32]>::len).filter(|&len| len != n_img) {
        return Err(SpreadImageSubsetError::ImageFrameLength {
            len,
            num_images: n_img,
        });
    }
    if let Some(image) = super::first_pose_not_finite(quats, trans) {
        return Err(SpreadImageSubsetError::StartPose { image });
    }
    let no_directions;
    let is_dir = match point_at_infinity {
        Some(mask) => mask,
        None => {
            no_directions = vec![false; n_pt];
            &no_directions
        }
    };
    Ok(spread_choice(
        quats,
        trans,
        points,
        obs_img,
        obs_pt,
        is_dir,
        image_frame,
        size,
        seed,
        progress,
    )?)
}

/// [`choose_spread_image_subset`] on arrays already checked.
#[allow(clippy::too_many_arguments)]
pub(super) fn spread_choice(
    quats: &[UnitQuaternion<f64>],
    trans: &[Vector3<f64>],
    points: &[[f64; 3]],
    obs_img: &[u32],
    obs_pt: &[u32],
    is_dir: &[bool],
    image_frame: Option<&[u32]>,
    size: usize,
    seed: u64,
    progress: &Progress<'_>,
) -> Result<SpreadImageSubset, Cancelled> {
    let units = image_units(quats.len(), image_frame);
    let size = size.min(units.ids.len());
    progress.check_cancel()?;
    let (cell_of_point, finite_cells) = cells(points, obs_pt, is_dir);
    progress.check_cancel()?;
    // A pair of a cell and a direction bin is `cell · DIRECTION_BINS + bin`;
    // the cells of the points at infinity follow the finite ones, one per bin.
    let n_cells = finite_cells + DIRECTION_BINS;
    let centres: Vec<Vector3<f64>> = quats
        .iter()
        .zip(trans)
        .map(|(q, t)| -(q.inverse() * t))
        .collect();
    let pairs: Vec<Option<u32>> = obs_img
        .par_iter()
        .zip(obs_pt)
        .map(|(&i, &p)| {
            let p = p as usize;
            let row = Vector3::from(points[p]);
            let (cell, bin) = if is_dir[p] {
                let bin = direction_bin(row)?;
                (finite_cells + bin, bin)
            } else {
                let cell = cell_of_point[p]?;
                (cell as usize, direction_bin(row - centres[i as usize])?)
            };
            Some((cell * DIRECTION_BINS + bin) as u32)
        })
        .collect();
    progress.check_cancel()?;
    let (seen, observations) = seen_pairs(&units, obs_img, &pairs, n_cells * DIRECTION_BINS);
    drop(pairs);

    let (mut chosen, evaluations) = greedy(&seen, &observations, n_cells, size, progress)?;
    let spread_units = chosen.len();
    let mut taken = vec![false; units.ids.len()];
    for &u in &chosen {
        taken[u] = true;
    }
    chosen.extend(
        random_order(&units.ids, seed)
            .into_iter()
            .filter(|&u| !taken[u])
            .take(size - spread_units),
    );
    progress.count(size as u64, Some(size as u64), "units");
    progress.value("gain_evaluations", evaluations as f64);
    Ok(SpreadImageSubset {
        units: chosen.iter().map(|&u| units.ids[u]).collect(),
        spread_units,
        images: units.images_of(&chosen),
    })
}

/// Each finite, observed point's cell, `None` for every other point, and how
/// many cells there are.
///
/// Every cell of more than [`MAX_UNCUT_POINTS`] points is cut in two halves
/// of equal count, [`CUTS`] times over, along the axis with the widest range
/// between the 10% and 90% quantiles of its points' coordinates, which a few
/// far points do not decide. Points with equal coordinates are ordered by
/// index. The coordinates stay `f64`, as given: an `f32` could merge the
/// points of a scene far from its origin.
fn cells(points: &[[f64; 3]], obs_pt: &[u32], is_dir: &[bool]) -> (Vec<Option<u32>>, usize) {
    let mut observed = vec![false; points.len()];
    for &p in obs_pt {
        observed[p as usize] = true;
    }
    let mut order: Vec<u32> = (0..points.len())
        .filter(|&p| observed[p] && !is_dir[p] && points[p].iter().all(|c| c.is_finite()))
        .map(|p| p as u32)
        .collect();
    let mut groups: Vec<&mut [u32]> = Vec::new();
    if !order.is_empty() {
        groups.push(&mut order);
    }
    for _ in 0..CUTS {
        groups = groups
            .into_par_iter()
            .flat_map_iter(|group| {
                if group.len() <= MAX_UNCUT_POINTS {
                    return vec![group];
                }
                let axis = widest_axis(points, group);
                let half = group.len() / 2;
                group.select_nth_unstable_by(half, |&a, &b| {
                    points[a as usize][axis]
                        .total_cmp(&points[b as usize][axis])
                        .then(a.cmp(&b))
                });
                let (low, high) = group.split_at_mut(half);
                vec![low, high]
            })
            .collect();
    }
    let mut cell_of_point = vec![None; points.len()];
    for (cell, group) in groups.iter().enumerate() {
        for &p in group.iter() {
            cell_of_point[p as usize] = Some(cell as u32);
        }
    }
    (cell_of_point, groups.len())
}

/// The axis the points of `group` span the widest range of between their 10%
/// and 90% quantiles, the first of equal ones.
fn widest_axis(points: &[[f64; 3]], group: &[u32]) -> usize {
    let mut coordinates = Vec::with_capacity(group.len());
    let ranges = [0, 1, 2].map(|axis| {
        coordinates.clear();
        coordinates.extend(group.iter().map(|&p| points[p as usize][axis]));
        let low = quantile_in_place(&mut coordinates, 0.1);
        quantile_in_place(&mut coordinates, 0.9) - low
    });
    let mut widest = 0;
    for axis in 1..3 {
        if ranges[axis] > ranges[widest] {
            widest = axis;
        }
    }
    widest
}

/// The bin of the direction `d`, of any length: the cube face it leaves
/// through and the square of that face's grid. `None` for a zero vector and
/// one that is not finite.
fn direction_bin(d: Vector3<f64>) -> Option<usize> {
    let size = d.abs();
    let mut axis = 0;
    for a in 1..3 {
        if size[a] > size[axis] {
            axis = a;
        }
    }
    let depth = size[axis];
    if !(depth > 0.0 && d.iter().all(|c| c.is_finite())) {
        return None;
    }
    let square = |c: f64| {
        let k = (c / depth + 1.0) / 2.0 * FACE_DIVISIONS as f64;
        (k as usize).min(FACE_DIVISIONS - 1)
    };
    let face = 2 * axis + usize::from(d[axis] > 0.0);
    let (a, b) = (square(d[(axis + 1) % 3]), square(d[(axis + 2) % 3]));
    Some((face * FACE_DIVISIONS + a) * FACE_DIVISIONS + b)
}

/// Each unit's pairs with [`MIN_OBSERVATIONS`] observations or more, and its
/// count of observations. `pairs` is parallel to `obs_img`.
fn seen_pairs(
    units: &ImageUnits,
    obs_img: &[u32],
    pairs: &[Option<u32>],
    n_pairs: usize,
) -> (Vec<Vec<u32>>, Vec<usize>) {
    let unit = |o: usize| units.of_image[obs_img[o] as usize] as usize;
    // Every unit's pairs side by side, its own from `starts[unit]`.
    let mut observations = vec![0usize; units.ids.len()];
    let mut starts = vec![0usize; units.ids.len() + 1];
    for (o, pair) in pairs.iter().enumerate() {
        observations[unit(o)] += 1;
        starts[unit(o) + 1] += usize::from(pair.is_some());
    }
    for u in 0..units.ids.len() {
        starts[u + 1] += starts[u];
    }
    let mut next = starts.clone();
    let mut of_units = vec![0u32; starts[units.ids.len()]];
    for (o, pair) in pairs.iter().enumerate() {
        if let Some(pair) = *pair {
            of_units[next[unit(o)]] = pair;
            next[unit(o)] += 1;
        }
    }
    let seen = (0..units.ids.len())
        .into_par_iter()
        .map_init(
            || vec![0u32; n_pairs],
            |count, u| {
                let of_unit = &of_units[starts[u]..starts[u + 1]];
                let mut seen = Vec::new();
                for &pair in of_unit {
                    count[pair as usize] += 1;
                    if count[pair as usize] == MIN_OBSERVATIONS {
                        seen.push(pair);
                    }
                }
                for &pair in of_unit {
                    count[pair as usize] = 0;
                }
                seen
            },
        )
        .collect();
    (seen, observations)
}

/// The units chosen for what they add, in order, until `size` of them or
/// until none adds anything, and how many gains were computed.
///
/// A unit's gain only falls as pairs are marked, so the gain the heap holds
/// is a bound on it, and a unit whose gain was computed since the last mark
/// and is still at the top is the best: the others are not computed again.
fn greedy(
    seen: &[Vec<u32>],
    observations: &[usize],
    n_cells: usize,
    size: usize,
    progress: &Progress<'_>,
) -> Result<(Vec<usize>, usize), Cancelled> {
    let mut marked = vec![false; n_cells * DIRECTION_BINS];
    let mut bins_marked = vec![0u64; n_cells];
    let gain = |unit: usize, marked: &[bool], bins_marked: &[u64]| -> u64 {
        seen[unit]
            .iter()
            .filter(|&&pair| !marked[pair as usize])
            .map(|&pair| FULL_GAIN / (1 + bins_marked[pair as usize / DIRECTION_BINS]))
            .sum()
    };
    // (gain, observations, the smaller index first, units chosen when the
    // gain was computed).
    let mut heap: BinaryHeap<(u64, usize, Reverse<usize>, usize)> = (0..seen.len())
        .map(|u| {
            (
                gain(u, &marked, &bins_marked),
                observations[u],
                Reverse(u),
                0,
            )
        })
        .collect();
    let mut evaluations = heap.len();
    let mut chosen = Vec::new();
    while chosen.len() < size {
        let Some((bound, count, Reverse(unit), computed_at)) = heap.pop() else {
            break;
        };
        if bound == 0 {
            break;
        }
        if computed_at < chosen.len() {
            let now = gain(unit, &marked, &bins_marked);
            evaluations += 1;
            heap.push((now, count, Reverse(unit), chosen.len()));
            continue;
        }
        progress.check_cancel()?;
        for &pair in &seen[unit] {
            if !std::mem::replace(&mut marked[pair as usize], true) {
                bins_marked[pair as usize / DIRECTION_BINS] += 1;
            }
        }
        chosen.push(unit);
        progress.count(chosen.len() as u64, Some(size as u64), "units");
    }
    Ok((chosen, evaluations))
}

#[cfg(test)]
mod tests;
