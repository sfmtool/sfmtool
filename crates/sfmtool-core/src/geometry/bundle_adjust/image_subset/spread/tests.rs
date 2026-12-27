// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The spread choice on scenes small enough to order by hand, and on the
//! test-data ground truths against a choice that computes every gain and link
//! at every step.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::AtomicBool;

use super::super::tests::{scene, with_directions, Scene, DINO, KERRY, SEATTLE, SEOUL_BULL};
use super::*;

/// Images that do not turn, at `centres`, and the points each observes.
#[derive(Default)]
struct Hand {
    centres: Vec<[f64; 3]>,
    points: Vec<[f64; 3]>,
    is_dir: Vec<bool>,
    obs_img: Vec<u32>,
    obs_pt: Vec<u32>,
    frames: Option<Vec<u32>>,
}

impl Hand {
    /// Adds an image at `centre` that observes `points`.
    fn image(&mut self, centre: [f64; 3], points: impl IntoIterator<Item = usize>) {
        for p in points {
            self.obs_img.push(self.centres.len() as u32);
            self.obs_pt.push(p as u32);
        }
        self.centres.push(centre);
    }

    fn choose(&self, size: usize) -> SpreadImageSubset {
        self.try_choose(size, &Progress::none()).unwrap()
    }

    fn try_choose(
        &self,
        size: usize,
        progress: &Progress<'_>,
    ) -> Result<SpreadImageSubset, SpreadImageSubsetError> {
        let trans: Vec<Vector3<f64>> = self.centres.iter().map(|&c| -Vector3::from(c)).collect();
        choose_spread_image_subset(
            &vec![UnitQuaternion::identity(); self.centres.len()],
            &trans,
            &self.points,
            &self.obs_img,
            &self.obs_pt,
            Some(&self.is_dir),
            self.frames.as_deref(),
            size,
            progress,
        )
    }
}

/// Four parts of 64 points each, 100 apart along x: points `64k..64k + 64` are
/// part `k`, and the median cuts make cells of its points in eights, eight of
/// them.
fn four_parts() -> Hand {
    let points: Vec<[f64; 3]> = (0..256)
        .map(|p| {
            let k = p % 64;
            [
                100.0 * (p / 64) as f64 + 0.01 * k as f64,
                0.02 * (k % 3) as f64,
                0.01 * (k % 2) as f64,
            ]
        })
        .collect();
    Hand {
        is_dir: vec![false; points.len()],
        points,
        ..Default::default()
    }
}

/// The four parts seen by six images. Image 5 sees `shared` points of part 2,
/// and nothing links part 3.
fn six_images_sharing(shared: usize) -> Hand {
    let mut s = four_parts();
    s.image([50.0, 0.0, 1000.0], 0..128); // 0: parts 0 and 1 from above
    s.image([10.0, 0.0, 0.0], 0..64); // 1: part 0 from the right
    s.image([0.0, 0.0, 12.0], 0..64); // 2: part 0 from above, as image 0
    s.image([150.0, 0.0, 1000.0], 64..192); // 3: parts 1 and 2 from above
    s.image([300.0, 0.0, 10.0], 192..256); // 4: part 3 from above
    s.image([210.0, 0.0, 0.0], 128..128 + shared); // 5: part 2 from the right
    s
}

fn six_images() -> Hand {
    six_images_sharing(40)
}

#[test]
fn a_view_shared_with_one_or_two_units_earns_the_most() {
    let twelfths = |views, same| sighting_gain(views, same) as f64 / FULL_GAIN as f64 * 12.0;
    // A new cell, a second and a third view, and less with each after it.
    let by_views: Vec<f64> = (0..5).map(|v| twelfths(v, 0)).collect();
    assert_eq!(by_views, [9.0, 12.0, 12.0, 8.0, 6.0]);
    // From a direction one chosen unit has, and two.
    assert_eq!([twelfths(1, 1), twelfths(2, 2)], [3.0, 1.5]);
    // It does not run out at the counts of a large capture.
    assert!(sighting_gain(100_000, 100_000) > 0);
}

#[test]
fn a_unit_is_taken_for_its_gain_only_where_enough_shared_points_link_it() {
    assert_eq!(min_link(), 48);
    // Per part of eight cells, a new one is worth 6, a second view 8 and one
    // from the same direction 2. Images 0 and 3 tie at 12, and the smaller
    // index is first. Then 3 (2 + 6) and 1 (8) tie, and 3 has more
    // observations. Then image 1. Images 4 (6) and 5 (5) are worth more than
    // image 2 (2), but only 2 is linked. With it taken no unit is: 5, which
    // shares 40 points, comes before 4, which shares none.
    let whole = six_images().choose(6);
    assert_eq!(whole.units, [0, 3, 1, 2, 5, 4]);
    assert_eq!(whole.weakly_linked, [5, 4]);
    assert_eq!(whole.images, [0, 1, 2, 3, 4, 5]);
    // A smaller size is the front of it.
    let front = six_images().choose(4);
    assert_eq!(front.units, whole.units[..4]);
    assert_eq!(front.weakly_linked, [0u32; 0]);

    // Forty-eight points seen once link image 5, and one fewer does not.
    let linked = six_images_sharing(48).choose(6);
    assert_eq!(linked.units, [0, 3, 1, 5, 2, 4]);
    assert_eq!(linked.weakly_linked, [4]);
    assert_eq!(six_images_sharing(47).choose(6).weakly_linked, [5, 4]);

    // So do 24 points two chosen units see, and 23 do not.
    for (shared, weakly_linked) in [(24, vec![]), (23, vec![2])] {
        let mut s = four_parts();
        s.image([0.0, 0.0, 10.0], 0..64);
        s.image([10.0, 0.0, 0.0], 0..64);
        s.image([0.0, 10.0, 0.0], 0..shared);
        assert_eq!(s.choose(3).units, [0, 1, 2]);
        assert_eq!(s.choose(3).weakly_linked, weakly_linked, "{shared}");
    }
}

#[test]
fn a_frame_is_one_unit_and_its_images_see_together() {
    // Images 0 and 1 each hold two observations of one cell, too few alone and
    // enough together; image 2 has more observations, two of each part and
    // each part in another direction, and sees none of them.
    let mut s = four_parts();
    s.image([0.0, 0.0, 10.0], 0..2);
    s.image([0.0, 0.0, 10.0], 2..4);
    s.image(
        [150.0, 30.0, 0.0],
        (0..4).flat_map(|k| [64 * k, 64 * k + 1]),
    );
    assert_eq!(s.choose(1).units, [2]);
    s.frames = Some(vec![70, 70, 5]);
    let one = s.choose(1);
    assert_eq!((one.units, one.images), (vec![70], vec![0, 1]));

    // A point both images of a frame see is one point of its link: frame 9
    // sees 30 points twice, and shares 30 with image 0's frame and not 60.
    let mut s = four_parts();
    s.image([0.0, 0.0, 10.0], 0..64);
    s.image([10.0, 0.0, 0.0], 0..30);
    s.image([10.0, 0.0, 0.0], 0..30);
    s.frames = Some(vec![8, 9, 9]);
    assert_eq!(s.choose(2).weakly_linked, [9]);

    // Kerry park's frames, whole.
    let s = scene(KERRY);
    let frames = s.frames.as_deref().unwrap();
    let out = choose(s, 6);
    assert_eq!(out.units.len(), 6);
    let expected: Vec<usize> = (0..s.n_img())
        .filter(|&i| out.units.contains(&frames[i]))
        .collect();
    assert_eq!(out.images, expected);
    assert_eq!(out.images.len(), 12);
}

/// The choice on a ground truth's own state.
fn choose(s: &Scene, size: usize) -> SpreadImageSubset {
    choose_spread_image_subset(
        &s.quats,
        &s.trans,
        &s.points,
        &s.obs_img,
        &s.obs_pt,
        Some(&s.at_infinity),
        s.frames.as_deref(),
        size,
        &Progress::none(),
    )
    .unwrap()
}

#[test]
fn a_point_at_infinity_is_seen_from_one_direction_wherever_the_image_is() {
    // Four directions near +z and four near +x. Images 0 and 2 see the first
    // from places on either side of where a position (0, 0, 1) would be, so
    // that read as positions they would be seen from two directions.
    let mut s = Hand::default();
    for k in 0..4 {
        let e = 0.01 * f64::from(k);
        s.points.push([e, 0.0, (1.0 - e * e).sqrt()]);
    }
    for k in 0..4 {
        let e = 0.01 * f64::from(k);
        s.points.push([(1.0 - e * e).sqrt(), e, 0.0]);
    }
    s.is_dir = vec![true; 8];
    s.image([0.0; 3], 0..4);
    s.image([0.0; 3], 4..8);
    s.image([0.0, 0.0, 50.0], 0..4);
    // Image 2 comes last, its one cell seen from the same direction. A
    // direction does not hold a centre, so it is no link.
    let out = s.choose(3);
    assert_eq!(out.units, [0, 1, 2]);
    assert_eq!(out.weakly_linked, [1, 2]);

    // Read as positions, with the same rows, they link image 2 to image 0.
    s.is_dir = vec![false; 8];
    assert_eq!(s.choose(3).units, [0, 2, 1]);

    // Beside finite points, a direction is a part of the scene of its own:
    // of two images that see one part, with as many observations, the one
    // that sees a direction is worth more.
    let mut mixed = four_parts();
    mixed.points.extend((0..48).map(|_| [0.0, 0.0, -1.0]));
    mixed.is_dir.extend([true; 48]);
    mixed.image([0.0, 0.0, 10.0], (0..64).chain(0..4));
    mixed.image([0.0, 0.0, 12.0], (0..64).chain(256..260));
    assert_eq!(mixed.choose(1).units, [1]);

    // Forty-eight directions two images share do not link them.
    let mut mixed_link = four_parts();
    mixed_link.points = mixed.points;
    mixed_link.is_dir = mixed.is_dir;
    mixed_link.image([0.0, 0.0, 10.0], (0..64).chain(256..304));
    mixed_link.image([0.0, 0.0, 10.0], (0..47).chain(256..304));
    assert_eq!(mixed_link.choose(2).weakly_linked, [1]);
}

#[test]
fn degenerate_scenes_choose_without_a_direction() {
    // No image at all, and no unit asked for.
    let none = Hand::default().choose(5);
    assert_eq!((none.units.len(), none.weakly_linked.len()), (0, 0));
    let zero = six_images().choose(0);
    assert_eq!((zero.units.len(), zero.images.len()), (0, 0));
    // A size past the units takes every one.
    let all = six_images().choose(usize::MAX);
    assert_eq!(all.images, (0..6).collect::<Vec<_>>());
    assert_eq!(all.units.len(), 6);

    // Images with no observation, by their index, none linked to the first.
    let mut blind = four_parts();
    for _ in 0..4 {
        blind.image([0.0; 3], []);
    }
    let out = blind.choose(3);
    assert_eq!((out.units, out.weakly_linked), (vec![0, 1, 2], vec![1, 2]));

    // A row that is not finite, a point on the image's centre and a zero
    // direction are seen from nowhere, however many; ten equal positions are
    // still cut, and seen.
    let mut odd = Hand {
        points: [vec![[f64::NAN; 3]; 60], vec![[0.0; 3]; 8]].concat(),
        is_dir: [vec![false; 64], vec![true; 4]].concat(),
        ..Default::default()
    };
    odd.points.extend([[3.0, 3.0, 3.0]; 10]);
    odd.is_dir.extend([false; 10]);
    odd.image([0.0; 3], 0..68);
    odd.image([0.0; 3], 68..78);
    // Rows that are not finite are no link either.
    odd.image([0.0; 3], 0..60);
    let out = odd.choose(3);
    assert_eq!((out.units, out.weakly_linked), (vec![1, 0, 2], vec![0, 2]));
}

#[test]
fn directions_fall_in_54_bins_of_about_30_degrees() {
    // A grid of directions over the sphere reaches every bin, a bin does not
    // depend on the length, and no two directions of one are over 60° apart.
    let mut members: Vec<Vec<Vector3<f64>>> = vec![Vec::new(); DIRECTION_BINS];
    for k in 0..2000 {
        let z = 1.0 - (2.0 * k as f64 + 1.0) / 2000.0;
        let (sin, cos) = (k as f64 * 2.399_963).sin_cos();
        let d = Vector3::new((1.0 - z * z).sqrt() * cos, (1.0 - z * z).sqrt() * sin, z);
        let bin = direction_bin(d).unwrap();
        assert_eq!(direction_bin(d * 1e-3), Some(bin));
        members[bin].push(d);
    }
    for (bin, members) in members.iter().enumerate() {
        assert!(!members.is_empty(), "bin {bin}");
        for a in members {
            assert!(members.iter().all(|b| a.dot(b) > 0.5), "bin {bin}");
        }
    }
    for d in [[0.0; 3], [f64::NAN, 1.0, 0.0], [f64::INFINITY, 1.0, 0.0]] {
        assert_eq!(direction_bin(d.into()), None);
    }
}

/// Each unit's finite points, by its position among the ascending unit ids,
/// and the ids.
fn unit_points(s: &Scene) -> (Vec<u32>, Vec<BTreeSet<u32>>) {
    let of_image: Vec<u32> = match &s.frames {
        Some(frames) => frames.clone(),
        None => (0..s.n_img() as u32).collect(),
    };
    let ids: Vec<u32> = BTreeSet::from_iter(of_image.iter().copied())
        .into_iter()
        .collect();
    let mut points = vec![BTreeSet::new(); ids.len()];
    for (&i, &p) in s.obs_img.iter().zip(&s.obs_pt) {
        if !s.at_infinity[p as usize] {
            let u = ids.binary_search(&of_image[i as usize]).unwrap();
            points[u].insert(p);
        }
    }
    (ids, points)
}

/// The equations the points of `unit` give with `chosen`: one per point one
/// of them sees, two per point more do.
fn link_to(points: &[BTreeSet<u32>], unit: usize, chosen: &[usize]) -> usize {
    points[unit]
        .iter()
        .map(|p| {
            chosen
                .iter()
                .filter(|&&c| points[c].contains(p))
                .take(2)
                .count()
        })
        .sum()
}

#[test]
fn every_unit_of_a_small_choice_is_linked_to_those_before_it() {
    // At every size the measurements take, on every capture, no unit had to be
    // taken with too weak a link, and a count from the observations says so.
    for (path, size) in [(SEOUL_BULL, 16), (DINO, 16), (SEATTLE, 16), (KERRY, 10)] {
        let s = scene(path);
        let out = choose(s, size);
        assert_eq!(out.units.len(), size, "{path}");
        assert_eq!(out.weakly_linked, [0u32; 0], "{path}");
        let (ids, points) = unit_points(s);
        let at: Vec<usize> = out
            .units
            .iter()
            .map(|id| ids.binary_search(id).unwrap())
            .collect();
        for k in 1..at.len() {
            let link = link_to(&points, at[k], &at[..k]);
            assert!(link >= 48, "{path}: unit {k} has a link of {link}");
        }
    }
}

#[test]
fn the_choice_is_the_one_that_computes_every_gain_and_link_at_every_step() {
    // The dino's 85 images, kerry park's 24 frames, and seattle with
    // directions added.
    let directions = with_directions(scene(SEATTLE)).0;
    for s in [scene(DINO), scene(KERRY), &directions] {
        let (ids, points) = unit_points(s);
        let n = ids.len();
        let unit = |i: usize| {
            let id = s.frames.as_ref().map_or(i as u32, |f| f[i]);
            ids.binary_search(&id).unwrap()
        };
        // Each unit's (cell, bin) pairs with three observations, by a map.
        let (cell_of_point, finite_cells) = cells(&s.points, &s.obs_pt, &s.at_infinity);
        let mut count = BTreeMap::new();
        let mut observations = vec![0usize; n];
        for (&i, &p) in s.obs_img.iter().zip(&s.obs_pt) {
            let (i, p) = (i as usize, p as usize);
            let row = Vector3::from(s.points[p]);
            let key = if s.at_infinity[p] {
                let bin = direction_bin(row).unwrap();
                (unit(i), finite_cells + bin, bin)
            } else {
                let centre = -(s.quats[i].inverse() * s.trans[i]);
                let bin = direction_bin(row - centre).unwrap();
                (unit(i), cell_of_point[p].unwrap() as usize, bin)
            };
            *count.entry(key).or_insert(0usize) += 1;
            observations[unit(i)] += 1;
        }
        let sees: Vec<BTreeSet<(usize, usize)>> = (0..n)
            .map(|u| {
                count
                    .range((u, 0, 0)..(u + 1, 0, 0))
                    .filter(|&(_, &k)| k >= 3)
                    .map(|(&(_, cell, bin), _)| (cell, bin))
                    .collect()
            })
            .collect();
        let mut chosen: Vec<usize> = Vec::new();
        let mut weakly_linked = Vec::new();
        while chosen.len() < n {
            let gain = |u: usize| -> u64 {
                sees[u]
                    .iter()
                    .map(|&(cell, bin)| {
                        let from = |c: &&usize| sees[**c].iter().any(|&(at, _)| at == cell);
                        let views = chosen.iter().filter(from).count();
                        let same = chosen.iter().filter(|&&c| sees[c].contains(&(cell, bin)));
                        sighting_gain(views as u32, same.count() as u32)
                    })
                    .sum()
            };
            let left: Vec<_> = (0..n)
                .filter(|u| !chosen.contains(u))
                .map(|u| {
                    let link = link_to(&points, u, &chosen);
                    (link, gain(u), observations[u], Reverse(u))
                })
                .collect();
            let linked = left
                .iter()
                .filter(|&&(link, ..)| chosen.is_empty() || link >= 48)
                .max_by_key(|&&(_, gain, observations, u)| (gain, observations, u));
            let &(.., Reverse(u)) = linked.unwrap_or_else(|| {
                let best = left.iter().max().unwrap();
                weakly_linked.push(ids[best.3 .0]);
                best
            });
            chosen.push(u);
        }
        let expected: Vec<u32> = chosen.iter().map(|&u| ids[u]).collect();
        let out = choose(s, n);
        assert_eq!(out.units, expected);
        assert_eq!(out.weakly_linked, weakly_linked);
    }
}

#[test]
fn bad_input_is_refused_and_a_cancel_stops_the_choice() {
    let refused = |change: &dyn Fn(&mut Hand)| {
        let mut s = six_images();
        change(&mut s);
        s.try_choose(3, &Progress::none()).unwrap_err()
    };
    assert!(matches!(
        refused(&|s| s.obs_img[0] = 6),
        SpreadImageSubsetError::Input(BaInputError::ObservationImageOutOfRange { image: 6, .. })
    ));
    assert!(matches!(
        refused(&|s| s.obs_pt[0] = 256),
        SpreadImageSubsetError::Input(BaInputError::ObservationPointOutOfRange { point: 256, .. })
    ));
    for change in [
        &(|s: &mut Hand| s.obs_pt.truncate(1)) as &dyn Fn(&mut Hand),
        &|s| s.is_dir.truncate(1),
    ] {
        assert!(matches!(
            refused(change),
            SpreadImageSubsetError::Input(BaInputError::Length { len: 1, .. })
        ));
    }
    assert_eq!(
        refused(&|s| s.frames = Some(vec![0; 5])),
        SpreadImageSubsetError::ImageFrameLength {
            len: 5,
            num_images: 6
        }
    );
    assert_eq!(
        refused(&|s| s.centres[4][1] = f64::NAN),
        SpreadImageSubsetError::StartPose { image: 4 }
    );
    let flag = AtomicBool::new(true);
    assert_eq!(
        six_images().try_choose(3, &Progress::none().cancelled_by(&flag)),
        Err(SpreadImageSubsetError::Cancelled)
    );
}
