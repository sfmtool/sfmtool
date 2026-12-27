// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The spread choice of an image subset: images, or rig frames, that together
//! see every part of the scene from several directions and are linked by the
//! points they share, read from the poses, points and observations alone. The
//! method is `specs/core/geometry/image-subset-adjustment.md` § "The spread
//! choice".

use std::cmp::Reverse;

use nalgebra::{UnitQuaternion, Vector3};
use rayon::prelude::*;

use super::{image_units, AdjustmentPassesOptions, ImageUnits};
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
/// The gain of a sighting that earns the most. Gains are whole numbers so that
/// their sums do not depend on the order of the terms and equal gains compare
/// equal; this one divides exactly by every count up to 16.
const FULL_GAIN: u64 = 720_720 << 20;
/// The views of a cell that earn the full gain, or three quarters of it for the
/// first: two views place a point, and the third is the first that checks the
/// depth they give it.
const FULL_VIEWS: u32 = 3;

/// What [`choose_spread_image_subset`] chose.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpreadImageSubset {
    /// The units chosen, in the order they were chosen: image indexes, or the
    /// frame indexes of the call's `image_frame`.
    pub units: Vec<u32>,
    /// Those of `units`, in that order, that were taken though they share too
    /// few points with the units chosen before them for the solve to hold them
    /// to those, no unit left sharing enough. Empty where the whole choice is
    /// linked. The first unit, which has none before it, is not listed.
    pub weakly_linked: Vec<u32>,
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
/// that together see every part of the scene from several directions and are
/// linked by the points they share: the choice
/// [`ImageSubset::Spread`](super::ImageSubset::Spread) makes, for a caller
/// that wants the units in order.
///
/// 1. The finite points with an observation are cut into up to 256 **cells**
///    by repeated median cuts, each along the axis the cell is widest on.
///    Every observation is of a cell from a **direction**, that of the ray
///    from its image's centre to its point, in one of 54 bins about 30°
///    across. A point at infinity has a direction and no position, so its
///    cell is its direction's bin, apart from the finite points' cells.
/// 2. A unit **sees** a cell from a direction where it has three
///    observations there or more. Its **gain** is a sum over what it sees:
///    most for a cell one or two chosen units see from other directions, three
///    quarters of that for a cell none does, and less with each view past
///    the third and with each chosen unit that sees the cell from the same
///    direction. A gain does not run out, so a large `size` gives every cell
///    more views by the same rule.
/// 3. A unit's **link** counts the equations its finite points give between
///    its pose and those of the chosen units: one for a point one chosen unit
///    sees, two for a point two or more do. After the first unit, each step
///    takes the unit with the largest gain of those whose link is 48 or more;
///    the one with more observations and then the smaller index on a tie.
/// 4. Where no unit's link is enough, the step takes the unit with the largest
///    link, by its gain on a tie, and lists it in
///    [`SpreadImageSubset::weakly_linked`]. Where every link is 0 that starts
///    a component of its own from the unit with the largest gain.
///
/// A `size` at or over the number of units chooses every one, and a smaller
/// `size` chooses the front of what a larger one does. An observation whose
/// point's row is not finite is not read, and one whose point lies on its
/// image's centre is seen from no direction.
///
/// Nothing depends on the thread count.
///
/// `progress` receives the count of units chosen and, once the choice is
/// made, the values `gain_updates` and `link_updates`, how many terms of the
/// units' gains and links the steps changed.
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

    let shared = SharedPoints::new(&units, obs_img, obs_pt, |p| {
        !is_dir[p] && points[p].iter().all(|c| c.is_finite())
    });
    progress.check_cancel()?;

    let (chosen, weakly_linked) = greedy(&seen, &shared, &observations, n_cells, size, progress)?;
    let ids = |positions: &[usize]| positions.iter().map(|&u| units.ids[u]).collect();
    Ok(SpreadImageSubset {
        units: ids(&chosen),
        weakly_linked: ids(&weakly_linked),
        images: units.images_of(&chosen),
    })
}

/// The link a unit needs to be taken for its gain: enough equations that, with
/// as many of the unit's observations wrong as an image classed fitting may
/// have, the rest are worth the fewest observations a solve is run on, two
/// equations each. 48 at the passes' defaults, which is 24 points two chosen
/// units see, or 48 that one does.
fn min_link() -> u32 {
    let passes = AdjustmentPassesOptions::default();
    (2.0 * passes.min_obs as f64 / (1.0 - passes.classes.stuck_fraction)).ceil() as u32
}

/// The gain of one sighting of a cell that `views` chosen units see, `same` of
/// them from the sighting's direction.
fn sighting_gain(views: u32, same: u32) -> u64 {
    let full = match views {
        0 => FULL_GAIN / 4 * 3,
        v if v < FULL_VIEWS => FULL_GAIN,
        v => FULL_GAIN * u64::from(FULL_VIEWS - 1) / u64::from(v),
    };
    match same {
        0 => full,
        n => full / (4 * u64::from(n)),
    }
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

/// Lists of `u32` side by side, list `k` being
/// `items[starts[k]..starts[k + 1]]`.
struct Lists {
    starts: Vec<usize>,
    items: Vec<u32>,
}

impl Lists {
    /// `n` lists of the `(list, item)` entries `each` hands to its argument,
    /// each list in the order of its entries. `each` is run twice and gives
    /// the same entries both times.
    fn new(n: usize, each: impl Fn(&mut dyn FnMut(usize, u32))) -> Self {
        let mut starts = vec![0usize; n + 1];
        each(&mut |list, _| starts[list + 1] += 1);
        for k in 0..n {
            starts[k + 1] += starts[k];
        }
        let mut next = starts.clone();
        let mut items = vec![0u32; starts[n]];
        each(&mut |list, item| {
            items[next[list]] = item;
            next[list] += 1;
        });
        Self { starts, items }
    }

    fn of(&self, list: usize) -> &[u32] {
        &self.items[self.starts[list]..self.starts[list + 1]]
    }
}

/// Which units see which of the points a link counts, each pair once.
struct SharedPoints {
    of_unit: Lists,
    units_of: Lists,
}

impl SharedPoints {
    fn new(
        units: &ImageUnits,
        obs_img: &[u32],
        obs_pt: &[u32],
        counts: impl Fn(usize) -> bool,
    ) -> Self {
        let n_units = units.ids.len();
        let n_pt = obs_pt.iter().map(|&p| p as usize + 1).max().unwrap_or(0);
        let counted: Vec<bool> = (0..n_pt).map(counts).collect();
        let with_repeats = Lists::new(n_units, |entry| {
            for (&i, &p) in obs_img.iter().zip(obs_pt) {
                if counted[p as usize] {
                    entry(units.of_image[i as usize] as usize, p);
                }
            }
        });
        // A frame's images can see one point, and an image can see one twice.
        let mut last = vec![u32::MAX; n_pt];
        let mut starts = vec![0usize; n_units + 1];
        let mut items = Vec::with_capacity(with_repeats.items.len());
        for u in 0..n_units {
            for &p in with_repeats.of(u) {
                if std::mem::replace(&mut last[p as usize], u as u32) != u as u32 {
                    items.push(p);
                }
            }
            starts[u + 1] = items.len();
        }
        let of_unit = Lists { starts, items };
        let units_of = Lists::new(n_pt, |entry| {
            for u in 0..n_units {
                for &p in of_unit.of(u) {
                    entry(p as usize, u as u32);
                }
            }
        });
        Self { of_unit, units_of }
    }
}

/// The units chosen, `size` of them, in order, and those of them taken with a
/// link under [`min_link`].
///
/// Every unit's gain and link are kept exact: taking a unit changes the views
/// of the cells it sees and of its points, and through the lists of the units
/// that see each of those, exactly the gains and links those views enter. A
/// point changes links twice at most, so all the links together cost two
/// passes over the observations however many units are taken.
fn greedy(
    seen: &[Vec<u32>],
    shared: &SharedPoints,
    observations: &[usize],
    n_cells: usize,
    size: usize,
    progress: &Progress<'_>,
) -> Result<(Vec<usize>, Vec<usize>), Cancelled> {
    let n_units = seen.len();
    // Each cell's sightings, as (unit, direction bin).
    let mut sightings: Vec<Vec<(u32, u32)>> = vec![Vec::new(); n_cells];
    for (u, pairs) in seen.iter().enumerate() {
        for &pair in pairs {
            let pair = pair as usize;
            sightings[pair / DIRECTION_BINS].push((u as u32, (pair % DIRECTION_BINS) as u32));
        }
    }
    let mut views = vec![0u32; n_cells];
    let mut bin_views = vec![0u32; n_cells * DIRECTION_BINS];
    let mut gain: Vec<u64> = seen
        .iter()
        .map(|pairs| pairs.len() as u64 * sighting_gain(0, 0))
        .collect();
    let mut point_views = vec![0u8; shared.units_of.starts.len() - 1];
    let mut link = vec![0u32; n_units];
    let mut taken = vec![false; n_units];
    let (mut chosen, mut weakly_linked) = (Vec::new(), Vec::new());
    let (mut gain_updates, mut link_updates) = (0usize, 0usize);
    let enough = min_link();
    while chosen.len() < size {
        progress.check_cancel()?;
        let left = || (0..n_units).filter(|&u| !taken[u]);
        let by_gain = |u: usize| (gain[u], observations[u], Reverse(u));
        let linked = left()
            .filter(|&u| chosen.is_empty() || link[u] >= enough)
            .max_by_key(|&u| by_gain(u));
        let unit = match linked {
            Some(unit) => unit,
            None => {
                let Some(unit) = left().max_by_key(|&u| (link[u], by_gain(u))) else {
                    break;
                };
                weakly_linked.push(unit);
                unit
            }
        };
        taken[unit] = true;
        chosen.push(unit);

        let mut cells: Vec<usize> = seen[unit]
            .iter()
            .map(|&pair| pair as usize / DIRECTION_BINS)
            .collect();
        cells.sort_unstable();
        cells.dedup();
        let before: Vec<[u64; DIRECTION_BINS]> = cells
            .iter()
            .map(|&cell| cell_gains(cell, &views, &bin_views))
            .collect();
        for &pair in &seen[unit] {
            bin_views[pair as usize] += 1;
        }
        for (&cell, before) in cells.iter().zip(&before) {
            views[cell] += 1;
            let after = cell_gains(cell, &views, &bin_views);
            for &(u, bin) in &sightings[cell] {
                let (u, bin) = (u as usize, bin as usize);
                gain[u] = gain[u] - before[bin] + after[bin];
            }
            gain_updates += sightings[cell].len();
        }
        for &p in shared.of_unit.of(unit) {
            // A first view gives every other unit of the point one equation,
            // a second the other, and a later one none.
            if point_views[p as usize] < 2 {
                point_views[p as usize] += 1;
                let units = shared.units_of.of(p as usize);
                for &u in units {
                    link[u as usize] += 1;
                }
                link_updates += units.len();
            }
        }
        progress.count(chosen.len() as u64, Some(size as u64), "units");
    }
    progress.value("gain_updates", gain_updates as f64);
    progress.value("link_updates", link_updates as f64);
    Ok((chosen, weakly_linked))
}

/// The gain of a sighting of `cell` from each direction bin.
fn cell_gains(cell: usize, views: &[u32], bin_views: &[u32]) -> [u64; DIRECTION_BINS] {
    std::array::from_fn(|bin| sighting_gain(views[cell], bin_views[cell * DIRECTION_BINS + bin]))
}

#[cfg(test)]
mod tests;
