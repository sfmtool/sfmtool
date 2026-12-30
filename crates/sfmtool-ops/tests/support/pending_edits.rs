// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The rule on pending edits that every op that edits one reconstruction keeps:
//! the reconstruction a caller holds after a finished run has none, and the map
//! leads each point of the input to the same point there.

use std::sync::Arc;

use sfmtool_core::{EditedReconstruction, SfmrReconstruction};
use sfmtool_ops::{replaced_reconstruction, DynOp, DynRun, Replaced};
use sfmtool_params::{ElementType, FieldType};

/// `base` with point 0 deleted, point 1 moved, the deleted point's record added
/// as a new point, and `infinity` replaced by its own record. Each changes the
/// index of some point when it is merged.
pub fn with_pending_edits(base: &Arc<SfmrReconstruction>, infinity: u32) -> EditedReconstruction {
    let mut edited = EditedReconstruction::new(Arc::clone(base));
    let record = |edited: &EditedReconstruction, i| edited.point(i).expect("live").to_record();
    let first = record(&edited, 0);
    edited.delete_points(&[0]).unwrap();
    let mut moved = record(&edited, 1);
    moved.point.position.x += 0.01;
    edited.replace_point(1, moved).unwrap();
    let far = record(&edited, infinity);
    assert!(far.point.is_at_infinity());
    edited.replace_point(infinity, far).unwrap();
    edited.add_point(first).unwrap();
    edited
}

/// What tells one point of the inputs here from another, and stays on a point
/// that an op keeps: the images that observe it, with its pixel in each.
fn sightings(edited: &EditedReconstruction, point: u32) -> Vec<(u32, [u32; 2])> {
    let record = edited.point(point).expect("a live point").to_record();
    let seen = record.observations.iter();
    seen.map(|o| {
        let xy = o.keypoint_xy.expect("an inline keypoint");
        (o.image_index, xy.map(f32::to_bits))
    })
    .collect()
}

/// Asserts that `run`, a finished run of `op` on `edited`, which has pending
/// edits, keeps the rule, and gives the next version. With `only_merged` the run
/// is one that changed nothing, whose next version is `edited` merged.
pub fn assert_merged(
    op: &dyn DynOp,
    edited: &EditedReconstruction,
    run: &DynRun,
    only_merged: bool,
) -> Arc<EditedReconstruction> {
    let id = op.id();
    assert!(edited.has_edits());
    let output = replaced_reconstruction(op, run.outputs.clone()).unwrap();
    assert_eq!(output.changed_nothing(), only_merged, "{id}");
    let Replaced::Next {
        object: next, maps, ..
    } = &output
    else {
        panic!("{id}: a next version, not {output:?}");
    };
    assert!(!next.has_edits(), "{id}");
    // A surface takes the value out without a copy.
    assert_eq!(Arc::strong_count(&next.base), 1, "{id}");

    // A live point leads to itself, or nowhere where the run dropped it, and
    // every point of the next version is reached once. A deleted or replaced
    // point leads nowhere.
    let mut reached = Vec::new();
    for i in 0..edited.index_bound() {
        let to = maps.points.forward(i);
        match (edited.point(i), to) {
            (Some(_), Some(j)) => {
                assert_eq!(sightings(edited, i), sightings(next, j), "{id}: point {i}");
                reached.push(j);
            }
            (Some(_), None) => assert!(!only_merged, "{id}: point {i} was dropped"),
            (None, to) => assert_eq!(to, None, "{id}: point {i} is deleted"),
        }
    }
    reached.sort_unstable();
    let every: Vec<u32> = (0..next.point_count() as u32).collect();
    assert_eq!(reached, every, "{id}");

    // The values name the elements of the next version.
    for field in &op.values_schema().fields {
        if let FieldType::PerElement { element, .. } = field.field_type {
            let count = match element {
                ElementType::Point => next.point_count(),
                ElementType::Image => next.base.image_count(),
                ElementType::Camera => next.base.image_set.cameras.len(),
                other => panic!("{id}: {} is keyed by {other}", field.name),
            };
            let every: Vec<u32> = (0..count as u32).collect();
            let entries = run.values[field.name].as_array().expect("a list");
            let indexes: Vec<u32> = (entries.iter())
                .map(|entry| entry["index"].as_u64().unwrap() as u32)
                .collect();
            assert_eq!(indexes, every, "{id}: {}", field.name);
        }
    }

    if only_merged {
        let hash = |recon: &SfmrReconstruction| recon.content_xxh128().unwrap().content_xxh128;
        assert_eq!(hash(&next.base), hash(&edited.materialize().0), "{id}");
    }
    Arc::clone(next)
}
