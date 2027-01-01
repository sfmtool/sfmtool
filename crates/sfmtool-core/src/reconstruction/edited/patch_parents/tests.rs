// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The patch parents through each point edit of an overlay and its
//! materialisation.

use std::collections::HashMap;
use std::sync::Arc;

use sfmtool_sfmr_format::NO_PATCH_PARENT as NONE;

use super::super::tests::{fixture, new_record};
use super::*;
use crate::reconstruction::{PointRecord, SfmrReconstruction};

/// A value of `parents.len()` points, every one with a patch and the last at
/// infinity, with these links.
fn linked(parents: &[u32]) -> SfmrReconstruction {
    let mut recon = fixture(parents.len());
    let last = recon.point_set.points.last_mut().unwrap();
    last.position = nalgebra::Point3::new(0.0, 0.6, 0.8);
    last.w = 0.0;
    recon.point_set.patch_parent_point_indexes = Some(parents.to_vec());
    recon.point_set.validate_patch_parents().unwrap();
    recon.rebuild_derived_fields();
    recon
}

/// An overlay of 0 <- 1 <- 2 <- 3, and 0 <- 4.
fn chain() -> EditedReconstruction {
    EditedReconstruction::new(Arc::new(linked(&[NONE, 0, 1, 2, 0])))
}

fn record(edited: &EditedReconstruction, seed: u32) -> PointRecord {
    new_record(seed, edited.base.image_count() as u32)
}

fn without_patch(mut record: PointRecord) -> PointRecord {
    record.patch_u_halfvec = Some([0.0; 3]);
    record.patch_v_halfvec = Some([0.0; 3]);
    record
}

/// The parents of the materialised value, which keep the format's rules.
fn parents(edited: &EditedReconstruction) -> Vec<u32> {
    let set = edited.materialize().0.point_set;
    set.validate_patch_parents().unwrap();
    set.patch_parent_point_indexes.unwrap()
}

#[test]
fn a_deleted_points_children_go_to_its_nearest_live_ancestor() {
    let whole = chain();
    assert_eq!(parents(&whole), [NONE, 0, 1, 2, 0]);
    let mut edited = whole.clone();
    edited.delete_point(1).unwrap();
    assert_eq!(parents(&edited), [NONE, 0, 1, 0]);
    edited.delete_points(&[2]).unwrap();
    assert_eq!(parents(&edited), [NONE, 0, 0]);
    let before = edited.clone();
    edited.delete_point(0).unwrap();
    assert_eq!(parents(&edited), [NONE, NONE]);
    // Undo returns to the version before, which the edit left as it was.
    assert_eq!(parents(&before), [NONE, 0, 0]);
    assert_eq!(parents(&whole), [NONE, 0, 1, 2, 0]);
}

#[test]
fn a_replacement_has_the_parent_and_the_children_of_the_point_it_replaces() {
    let mut edited = chain();
    let one = edited.replace_point(1, record(&edited, 1)).unwrap();
    assert_eq!(parents(&edited), [NONE, 0, 1, 2, 0]);
    // A replacement of the replacement, and of its parent.
    let one = edited.replace_point(one, record(&edited, 2)).unwrap();
    edited.replace_point(0, record(&edited, 3)).unwrap();
    assert_eq!(parents(&edited), [NONE, 0, 1, 2, 0]);
    edited.delete_point(one).unwrap();
    assert_eq!(parents(&edited), [NONE, 0, 1, 0]);

    // An added point has no parent, and moves no link.
    edited.add_point(record(&edited, 4)).unwrap();
    assert_eq!(parents(&edited), [NONE, 0, 1, 0, NONE]);
}

#[test]
fn a_replacement_without_a_patch_passes_the_children_on() {
    let mut edited = chain();
    let bare = without_patch(record(&edited, 1));
    let one = edited.replace_point(1, bare).unwrap();
    assert_eq!(parents(&edited), [NONE, NONE, 0, 2, 0]);
    // A patch given to the point again is a new one: no link comes back.
    edited.replace_point(one, record(&edited, 2)).unwrap();
    assert_eq!(parents(&edited), [NONE, NONE, 0, 2, 0]);
}

/// The overlay of `parents` after `kept` is rewritten and `absorbed` joined
/// into it.
fn joined(parents: &[u32], kept: u32, absorbed: &[u32]) -> EditedReconstruction {
    let mut edited = EditedReconstruction::new(Arc::new(linked(parents)));
    let new = edited.replace_point(kept, record(&edited, 1)).unwrap();
    edited.join_points(new, absorbed).unwrap();
    edited
}

#[test]
fn a_joined_point_has_the_children_of_both_and_a_parent_outside_both() {
    // 0 <- 1 <- 2 <- 3 <- 4, 1 <- 5.
    let tree = [NONE, 0, 1, 2, 3, 1];
    // An absorbed child: its child goes to the joined point.
    assert_eq!(parents(&joined(&tree, 2, &[3])), [NONE, 0, 1, 2, 1]);
    // The absorbed parent, whose other child goes to the joined point, and
    // whose parent is the joined point's.
    assert_eq!(parents(&joined(&tree, 2, &[1])), [NONE, 0, 1, 2, 1]);
    // An absorbed ancestor further up: the patch between is inside it, so it
    // is inside the joined point and is not its parent.
    assert_eq!(parents(&joined(&tree, 3, &[1])), [NONE, 2, 0, 2, 2]);
    // Two absorbed ancestors, the top one among them: 1, 3, 4 and 5 are left.
    assert_eq!(parents(&joined(&tree, 4, &[0, 2])), [2, 2, NONE, 0]);
    // A patch of another branch.
    assert_eq!(parents(&joined(&tree, 5, &[3])), [NONE, 0, 1, 4, 1]);

    // A joined point without a patch has no children and no parent.
    let mut edited = EditedReconstruction::new(Arc::new(linked(&tree)));
    let bare = without_patch(record(&edited, 1));
    let new = edited.replace_point(2, bare).unwrap();
    edited.join_points(new, &[1]).unwrap();
    assert_eq!(parents(&edited), [NONE, NONE, 0, 2, 0]);
}

#[test]
fn a_join_that_names_no_point_to_join_changes_nothing() {
    let mut edited = chain();
    let new = edited.replace_point(1, record(&edited, 1)).unwrap();
    let before = edited.clone();
    for (into, absorbed, named) in [(0, 2, 0), (new, 1, 1), (new, new, new), (99, 2, 99)] {
        assert_eq!(
            edited.join_points(into, &[3, absorbed]),
            Err(EditError::NoSuchPoint(named))
        );
        assert!(edited == before);
    }
}

#[test]
fn a_base_with_no_links_gains_none() {
    let mut edited = joined(&[NONE; 6], 2, &[1]);
    edited.delete_point(0).unwrap();
    assert_eq!(parents(&edited), [NONE; 4]);
    // And a base with no frame has no column.
    let bare = EditedReconstruction::new(Arc::new(SfmrReconstruction::demo(3)));
    let bare = bare.materialize().0.point_set;
    assert_eq!(bare.patch_parent_point_indexes, None);
}

/// A run of many edits gives the links that following each edit on a plain
/// map of ids, one edit at a time, gives.
#[test]
fn a_run_of_edits_agrees_with_the_rule_applied_one_edit_at_a_time() {
    let mut random = 0x9e37_79b9_u32;
    let mut pick = |n: usize| {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        random as usize % n
    };
    let mut links = 0;
    for _ in 0..40 {
        let n = 24usize;
        let tree: Vec<u32> = (0..n as u32)
            .map(|p| match pick(p as usize + 1) as u32 {
                own if own == p => NONE,
                parent => parent,
            })
            .collect();
        let mut edited = EditedReconstruction::new(Arc::new(linked(&tree)));
        // The live points by their index, each with its parent.
        let mut model: HashMap<u32, u32> = (0..n as u32).zip(tree).collect();
        // Take `gone` out of the model, its children going to `to`.
        let take = |model: &mut HashMap<u32, u32>, gone: u32, to: u32| {
            model.remove(&gone).unwrap();
            for parent in model.values_mut().filter(|p| **p == gone) {
                *parent = to;
            }
        };
        for step in 0..12 {
            let mut live: Vec<u32> = model.keys().copied().collect();
            live.sort_unstable();
            let p = live[pick(live.len())];
            let other = live[pick(live.len())];
            match pick(3) {
                0 => {
                    edited.delete_point(p).unwrap();
                    let up = model[&p];
                    take(&mut model, p, up);
                }
                1 => {
                    let new = edited.replace_point(p, record(&edited, step)).unwrap();
                    model.insert(new, model[&p]);
                    take(&mut model, p, new);
                }
                _ if p != other => {
                    let new = edited.replace_point(p, record(&edited, step)).unwrap();
                    edited.join_points(new, &[other]).unwrap();
                    let chain = |from: u32| {
                        let mut chain = vec![];
                        let mut at = from;
                        while at != NONE {
                            chain.push(at);
                            at = model[&at];
                        }
                        chain
                    };
                    let inside = |a: u32| chain(a).iter().any(|&b| b == p || b == other);
                    let up = chain(p).into_iter().find(|&a| !inside(a)).unwrap_or(NONE);
                    model.insert(new, up);
                    take(&mut model, p, new);
                    take(&mut model, other, new);
                    *model.get_mut(&new).unwrap() = up;
                }
                _ => {}
            }
        }
        let (value, map) = edited.materialize();
        value.point_set.validate_patch_parents().unwrap();
        let got = value.point_set.patch_parent_point_indexes.unwrap();
        assert_eq!(got.len(), model.len());
        for (&index, &parent) in &model {
            let row = map.forward(index).unwrap() as usize;
            let expected = match parent {
                NONE => NONE,
                parent => map.forward(parent).unwrap(),
            };
            assert_eq!(got[row], expected, "point {index}");
            links += usize::from(expected != NONE);
        }
    }
    assert!(links > 200, "only {links} links were left to compare");
}
