// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The spread choice on scenes small enough to order by hand, and on two
//! test-data ground truths against a choice that computes every gain at every
//! step.

use std::sync::atomic::AtomicBool;

use super::super::tests::{scene, with_directions, Scene, DINO, KERRY, SEATTLE};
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

    fn choose(&self, size: usize, seed: u64) -> SpreadImageSubset {
        self.try_choose(size, seed, &Progress::none()).unwrap()
    }

    fn try_choose(
        &self,
        size: usize,
        seed: u64,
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
            seed,
            progress,
        )
    }
}

/// Four parts of eight points each, 100 apart along x: points `8k..8k + 8`
/// are part `k`, and the median cuts make each part a cell.
fn four_parts() -> Hand {
    let points: Vec<[f64; 3]> = (0..32)
        .map(|p| {
            let k = p % 8;
            [
                100.0 * (p / 8) as f64 + 0.01 * k as f64,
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

/// The four parts seen by ten images, of which five have something to add.
fn ten_images() -> Hand {
    let mut s = four_parts();
    s.image([0.0, 0.0, 10.0], 0..8); // 0: part 0 from above
    s.image([10.0, 0.0, 0.0], 0..8); // 1: part 0 from the right
    s.image([0.0, 0.0, 12.0], 0..8); // 2: part 0 from above, as image 0
    s.image([100.0, 0.0, 10.0], 8..16); // 3: part 1 from above
    s.image([250.0, 0.0, 1000.0], 16..32); // 4: parts 2 and 3 from above
    s.image([0.0, 10.0, 0.0], 0..10); // 5: part 0 from behind, two points of part 1
    s.image([110.0, 0.0, 0.0], 8..10); // 6: two points of part 1, too few to see it
    for _ in 7..10 {
        s.image([0.0; 3], []); // 7 to 9: nothing
    }
    s
}

#[test]
fn every_part_is_seen_before_a_second_direction_of_one_and_then_the_fill_is_random() {
    let s = ten_images();
    // Image 4 adds two parts. Images 0, 1, 2, 3 and 5 then add one each, and 5
    // has the most observations; that leaves part 1, which image 3 sees,
    // ahead of a second direction of part 0, for which 0 and 1 tie. Image 1
    // adds a third.
    let whole = s.choose(5, 0);
    assert_eq!(whole.units, [4, 5, 3, 0, 1]);
    assert_eq!(whole.spread_units, 5);
    assert_eq!(whole.images, [0, 1, 3, 4, 5]);
    // A smaller size is the front of it.
    assert_eq!(s.choose(3, 0).units, [4, 5, 3]);
    assert_eq!(s.choose(3, 0).spread_units, 3);

    // Past saturation the seed fills, in the order a random choice takes
    // the units in, and the units before it are the same.
    let fills: Vec<Vec<u32>> = (0..4)
        .map(|seed| {
            let out = s.choose(8, seed);
            assert_eq!(out, s.choose(8, seed), "seed {seed}");
            assert_eq!(out.spread_units, 5, "seed {seed}");
            assert_eq!(out.units[..5], whole.units, "seed {seed}");
            let random: Vec<u32> = random_order(&(0..10).collect::<Vec<_>>(), seed)
                .into_iter()
                .map(|u| u as u32)
                .filter(|u| !whole.units.contains(u))
                .take(3)
                .collect();
            assert_eq!(out.units[5..], random, "seed {seed}");
            random
        })
        .collect();
    assert!(fills.iter().any(|f| f != &fills[0]), "{fills:?}");
}

#[test]
fn a_frame_is_one_unit_and_its_images_see_together() {
    // Images 0 and 1 each hold two observations of part 0, too few alone and
    // enough together; image 2 sees part 1, and image 3, of its frame,
    // nothing.
    let mut s = four_parts();
    s.image([0.0, 0.0, 10.0], 0..2);
    s.image([0.0, 0.0, 10.0], 2..4);
    s.image([100.0, 0.0, 10.0], 8..16);
    s.image([100.0, 0.0, 10.0], []);
    assert_eq!(s.choose(4, 0).spread_units, 1);

    s.frames = Some(vec![70, 70, 5, 5]);
    let one = s.choose(1, 0);
    assert_eq!((one.units, one.images), (vec![5], vec![2, 3]));
    let both = s.choose(9, 0);
    assert_eq!(both.units, [5, 70]);
    assert_eq!(both.spread_units, 2);
    assert_eq!(both.images, [0, 1, 2, 3]);

    // Kerry park's frames, whole.
    let s = scene(KERRY);
    let frames = s.frames.as_deref().unwrap();
    let out = choose(s, 6, 0);
    assert_eq!(out.units.len(), 6);
    let expected: Vec<usize> = (0..s.n_img())
        .filter(|&i| out.units.contains(&frames[i]))
        .collect();
    assert_eq!(out.images, expected);
    assert_eq!(out.images.len(), 12);
}

/// The choice on a ground truth's own state.
fn choose(s: &Scene, size: usize, seed: u64) -> SpreadImageSubset {
    choose_spread_image_subset(
        &s.quats,
        &s.trans,
        &s.points,
        &s.obs_img,
        &s.obs_pt,
        Some(&s.at_infinity),
        s.frames.as_deref(),
        size,
        seed,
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
    let out = s.choose(3, 0);
    assert_eq!(out.units, [0, 1, 2]);
    assert_eq!(out.spread_units, 2);

    // Read as positions, with the same rows, the third image adds a
    // direction.
    s.is_dir = vec![false; 8];
    assert_eq!(s.choose(3, 0).spread_units, 3);

    // Beside finite points, a direction is a part of the scene of its own.
    let mut mixed = four_parts();
    mixed.points.extend((0..4).map(|_| [0.0, 0.0, -1.0]));
    mixed.is_dir.extend([true; 4]);
    mixed.image([0.0, 0.0, 10.0], 0..8);
    mixed.image([0.0, 0.0, 12.0], (0..8).chain(32..36));
    mixed.image([0.0, 0.0, 14.0], 0..8);
    let out = mixed.choose(3, 0);
    assert_eq!((out.units[0], out.spread_units), (1, 1));
}

#[test]
fn degenerate_scenes_choose_without_a_direction() {
    // No image at all, and no unit asked for.
    let none = Hand::default().choose(5, 0);
    assert_eq!((none.units.len(), none.spread_units), (0, 0));
    let zero = ten_images().choose(0, 0);
    assert_eq!((zero.units.len(), zero.images.len()), (0, 0));
    // A size past the units takes every one.
    let all = ten_images().choose(usize::MAX, 3);
    assert_eq!(all.images, (0..10).collect::<Vec<_>>());
    assert_eq!((all.units.len(), all.spread_units), (10, 5));

    // Images with no observation: the fill alone.
    let mut blind = four_parts();
    for _ in 0..4 {
        blind.image([0.0; 3], []);
    }
    let out = blind.choose(2, 0);
    assert_eq!((out.units.len(), out.spread_units), (2, 0));

    // A row that is not finite, a point on the image's centre and a zero
    // direction are seen from nowhere; twenty equal positions are still
    // cut, and seen.
    let mut odd = Hand {
        points: [vec![[f64::NAN; 3]; 4], vec![[0.0; 3]; 8]].concat(),
        is_dir: [vec![false; 8], vec![true; 4]].concat(),
        ..Default::default()
    };
    odd.points.extend([[3.0, 3.0, 3.0]; 20]);
    odd.is_dir.extend([false; 20]);
    odd.image([0.0; 3], 0..12);
    odd.image([0.0; 3], 12..32);
    let out = odd.choose(2, 0);
    assert_eq!((out.units, out.spread_units), (vec![1, 0], 1));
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

#[test]
fn the_choice_is_the_one_that_computes_every_gain_at_every_step() {
    // The dino's 85 images, and seattle with directions added.
    let directions = with_directions(scene(SEATTLE)).0;
    for s in [scene(DINO), &directions] {
        let n = s.n_img();
        // Each image's (cell, bin) pairs with three observations, by a map.
        let (cell_of_point, finite_cells) = cells(&s.points, &s.obs_pt, &s.at_infinity);
        let mut count = std::collections::BTreeMap::new();
        for (&i, &p) in s.obs_img.iter().zip(&s.obs_pt) {
            let (i, p) = (i as usize, p as usize);
            let row = Vector3::from(s.points[p]);
            let key = if s.at_infinity[p] {
                let bin = direction_bin(row).unwrap();
                (i, finite_cells + bin, bin)
            } else {
                let centre = -(s.quats[i].inverse() * s.trans[i]);
                let bin = direction_bin(row - centre).unwrap();
                (i, cell_of_point[p].unwrap() as usize, bin)
            };
            *count.entry(key).or_insert(0usize) += 1;
        }
        let observations = |i: usize| s.obs_img.iter().filter(|&&j| j as usize == i).count();
        let mut marked = std::collections::BTreeSet::new();
        let mut expected: Vec<u32> = Vec::new();
        loop {
            let gain = |i: usize| -> u64 {
                count
                    .range((i, 0, 0)..(i + 1, 0, 0))
                    .filter(|&(&(_, cell, bin), &k)| k >= 3 && !marked.contains(&(cell, bin)))
                    .map(|(&(_, cell, _), _)| {
                        FULL_GAIN / (1 + marked.range((cell, 0)..(cell + 1, 0)).count() as u64)
                    })
                    .sum()
            };
            let best = (0..n)
                .filter(|&i| !expected.contains(&(i as u32)))
                .map(|i| (gain(i), observations(i), Reverse(i)))
                .max();
            let Some((1.., _, Reverse(i))) = best else {
                break;
            };
            expected.push(i as u32);
            for (&(_, cell, bin), &k) in count.range((i, 0, 0)..(i + 1, 0, 0)) {
                if k >= 3 {
                    marked.insert((cell, bin));
                }
            }
        }
        let out = choose(s, n, 0);
        assert_eq!(out.spread_units, expected.len());
        assert_eq!(out.units[..out.spread_units], expected);
        assert!(expected.len() > 10 && out.units.len() == n);
    }
}

#[test]
fn bad_input_is_refused_and_a_cancel_stops_the_choice() {
    let refused = |change: &dyn Fn(&mut Hand)| {
        let mut s = ten_images();
        change(&mut s);
        s.try_choose(3, 0, &Progress::none()).unwrap_err()
    };
    assert!(matches!(
        refused(&|s| s.obs_img[0] = 10),
        SpreadImageSubsetError::Input(BaInputError::ObservationImageOutOfRange { image: 10, .. })
    ));
    assert!(matches!(
        refused(&|s| s.obs_pt[0] = 32),
        SpreadImageSubsetError::Input(BaInputError::ObservationPointOutOfRange { point: 32, .. })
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
        refused(&|s| s.frames = Some(vec![0; 9])),
        SpreadImageSubsetError::ImageFrameLength {
            len: 9,
            num_images: 10
        }
    );
    assert_eq!(
        refused(&|s| s.centres[4][1] = f64::NAN),
        SpreadImageSubsetError::StartPose { image: 4 }
    );
    let flag = AtomicBool::new(true);
    assert_eq!(
        ten_images().try_choose(3, 0, &Progress::none().cancelled_by(&flag)),
        Err(SpreadImageSubsetError::Cancelled)
    );
}
