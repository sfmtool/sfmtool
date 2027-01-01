// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The one rule that moves the patch parents, and each whole edit that moves
//! points, drops them or takes their patches away.

use ndarray::Array2;
use sfmtool_sfmr_format::NO_PATCH_PARENT as NONE;

use super::*;
use crate::reconstruction::SfmrReconstruction;
use crate::{RotQuaternion, Se3Transform};

#[test]
fn a_link_lands_on_the_nearest_node_that_has_a_landing() {
    // 0 <- 1 <- 2 <- 3, and 4 alone.
    let next = [NONE, 0, 1, 2, NONE];
    let land = |landing: &[u32]| nearest_landings(|i| next[i], landing);
    assert_eq!(land(&[0, 1, 2, 3, 4]), [0, 1, 2, 3, 4]);
    assert_eq!(land(&[7, NONE, NONE, 3, 4]), [7, 7, 7, 3, 4]);
    assert_eq!(land(&[NONE, 5, NONE, NONE, NONE]), [NONE, 5, 5, 5, NONE]);
    assert_eq!(land(&[NONE; 5]), [NONE; 5]);
    assert_eq!(land(&[]), Vec::<u32>::new());
    // No valid value holds a cycle or a link past the nodes; both end.
    assert_eq!(nearest_landings(|i| [1, 0, 9][i], &[NONE; 3]), [NONE; 3]);
}

#[test]
fn a_chain_as_long_as_the_points_lands_without_recursing() {
    // A walk that started again at each node would take 5 * 10^11 steps, and
    // one that recursed would overflow the stack.
    const N: u32 = 1_000_000;
    let mut landing = vec![NONE; N as usize];
    landing[0] = 3;
    let up = nearest_landings(|i| (i as u32).wrapping_sub(1), &landing);
    assert!(up.iter().all(|&l| l == 3));
    landing[0] = NONE;
    landing[N as usize - 1] = 8;
    let down = nearest_landings(|i| i as u32 + 1, &landing);
    assert!(down.iter().all(|&l| l == 8));
}

/// A demo value of eight points, points 4 and 5 at infinity, all with a patch
/// but point 7, and these links: 0 <- 1 <- 2 <- 3, 0 <- 6, 4 <- 5.
fn linked() -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(8);
    for p in [4, 5] {
        let point = &mut recon.point_set.points[p];
        point.position = nalgebra::Point3::from(point.position.coords.normalize());
        point.w = 0.0;
    }
    let half = |axis: usize| {
        Array2::from_shape_fn((8, 3), |(p, a)| {
            if a == axis && p != 7 {
                0.1 / (p + 1) as f32
            } else {
                0.0
            }
        })
    };
    recon.point_set.patch_u_halfvec_xyz = Some(half(0));
    recon.point_set.patch_v_halfvec_xyz = Some(half(1));
    recon.point_set.reference_observations = Some(vec![-1; 8]);
    recon.point_set.patch_parent_point_indexes = Some(vec![NONE, 0, 1, 2, NONE, 4, 0, NONE]);
    recon.rebuild_derived_fields();
    recon.point_set.validate_patch_parents().unwrap();
    recon
}

/// The parents of `recon`, which keep the format's rules.
fn parents(recon: &SfmrReconstruction) -> Vec<u32> {
    recon.point_set.validate_patch_parents().unwrap();
    recon.point_set.patch_parent_point_indexes.clone().unwrap()
}

#[test]
fn dropped_and_reordered_points_take_their_links_with_them() {
    let old = linked().point_set;
    let carried = |rows: &[Option<usize>], without_patch: &[usize]| {
        let mut set = old.clone();
        set.points = vec![old.points[0].clone(); rows.len()];
        let u = old.patch_u_halfvec_xyz.as_ref().unwrap();
        set.patch_u_halfvec_xyz = Some(Array2::from_shape_fn(
            (rows.len(), 3),
            |(q, a)| match rows[q] {
                _ if without_patch.contains(&q) => 0.0,
                Some(p) => u[[p, a]],
                None => [0.5, 0.0, 0.0][a],
            },
        ));
        set.carry_patch_parents(&old, rows);
        set.validate_patch_parents().unwrap();
        set.patch_parent_point_indexes.unwrap()
    };
    let same: Vec<_> = (0..8).map(Some).collect();
    assert_eq!(carried(&same, &[]), [NONE, 0, 1, 2, NONE, 4, 0, NONE]);
    // In reverse, with a new point first.
    let reversed: Vec<_> = [None].into_iter().chain((0..8).rev().map(Some)).collect();
    assert_eq!(
        carried(&reversed, &[]),
        [NONE, NONE, 8, 4, NONE, 6, 7, 8, NONE]
    );
    // Points 1 and 2 dropped: 3 goes to 0. Point 4 dropped: 5 has none.
    assert_eq!(
        carried(&[Some(3), Some(5), Some(0), Some(6)], &[]),
        [2, NONE, NONE, 2]
    );
    // Point 1 keeps its place and loses its patch, as does the bearing 4.
    assert_eq!(
        carried(&same, &[1, 4]),
        [NONE, NONE, 0, 2, NONE, NONE, 0, NONE]
    );
    // Every ancestor of 3 gone.
    assert_eq!(carried(&[Some(3)], &[]), [NONE]);
    assert_eq!(carried(&[], &[]), Vec::<u32>::new());
    // A point selected twice takes its children to its first place.
    assert_eq!(carried(&[Some(1), Some(1), Some(2)], &[]), [NONE, NONE, 0]);
}

#[test]
fn the_column_comes_and_goes_with_the_patch_frame() {
    let old = linked().point_set;
    let rows: Vec<_> = (0..8).map(Some).collect();
    let mut without = old.clone();
    without.patch_u_halfvec_xyz = None;
    without.patch_v_halfvec_xyz = None;
    without.carry_patch_parents(&old, &rows);
    assert_eq!(without.patch_parent_point_indexes, None);
    let mut again = old.clone();
    again.carry_patch_parents(&without, &rows);
    assert_eq!(again.patch_parent_point_indexes, Some(vec![NONE; 8]));

    // The column with no frame, or breaking a rule, is refused.
    without.patch_parent_point_indexes = Some(vec![NONE; 8]);
    let error = without.validate_patch_parents().unwrap_err();
    assert!(error.contains("requires the patch frame"), "{error}");
    again.patch_parent_point_indexes.as_mut().unwrap()[0] = 7;
    let error = again.validate_patch_parents().unwrap_err();
    assert!(error.contains("names a point that has no patch"), "{error}");
}

#[test]
fn a_conversion_to_the_columns_of_a_file_and_back_keeps_the_links() {
    let recon = linked();
    let data = recon.to_sfmr_data();
    let stored = data.patch_parent_point_indexes.as_ref().unwrap();
    assert_eq!(stored.to_vec(), parents(&recon));
    let back = SfmrReconstruction::from_sfmr_data(data).unwrap();
    assert_eq!(parents(&back), parents(&recon));

    // A value with a frame and no column is written with no patch having a
    // parent, and one with no frame is written without the column.
    let mut bare = recon.clone();
    bare.point_set.patch_parent_point_indexes = None;
    let stored = bare.to_sfmr_data().patch_parent_point_indexes;
    assert_eq!(stored.unwrap().to_vec(), vec![NONE; 8]);
    assert_eq!(
        SfmrReconstruction::demo(3)
            .to_sfmr_data()
            .patch_parent_point_indexes,
        None
    );

    let mut cyclic = recon.to_sfmr_data();
    cyclic.patch_parent_point_indexes.as_mut().unwrap()[0] = 3;
    let error = SfmrReconstruction::from_sfmr_data(cyclic)
        .err()
        .expect("a cycle")
        .to_string();
    assert!(error.contains("its own ancestor"), "{error}");
}

#[test]
fn each_whole_edit_moves_the_links() {
    let recon = linked();
    let before = parents(&recon);

    // A similarity moves no point.
    let moved = recon.apply_se3_transform(&Se3Transform::new(
        RotQuaternion::identity(),
        nalgebra::Vector3::new(1.0, 2.0, 3.0),
        2.0,
    ));
    assert_eq!(parents(&moved), before);

    // A point mask.
    let kept = recon.filter_points_by_mask(&[true, false, false, true, false, true, true, true]);
    assert_eq!(parents(&kept), [NONE, 0, NONE, 0, NONE]);

    // An image subset, which drops the points its images do not see. Point 1
    // is the only one the last image alone sees.
    let mut seen = recon.clone();
    let last = seen.image_count() as u32 - 1;
    for track in &mut seen.point_set.tracks {
        let one = track.point_index == 1;
        track.image_index = if one { last } else { track.image_index % last };
    }
    seen.rebuild_derived_fields();
    let images: Vec<u32> = (0..last).rev().collect();
    let subset = seen.subset_by_image_indices(&images, true).unwrap();
    assert_eq!(subset.point_count(), 7);
    assert_eq!(parents(&subset), [NONE, 0, 1, NONE, 3, 0, NONE]);

    // The selection of points and observation rows every pass that takes rows
    // out goes through.
    let points = [0, 1, 2, 3, 4, 5, 6, 7].map(|p| p != 1 && p != 4);
    let rows: Vec<bool> = (recon.point_set.tracks.iter())
        .map(|t| points[t.point_index as usize])
        .collect();
    let masked = recon
        .filter_observations_by_mask(&points, &rows, &crate::progress::Progress::none())
        .unwrap();
    assert_eq!(parents(&masked), [NONE, 0, 1, NONE, 0, NONE]);

    // The bearings placed at finite positions keep their links.
    assert_eq!(parents(&recon.materialize_points_at_infinity()), before);
}
