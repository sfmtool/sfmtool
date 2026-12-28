// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The kept states, on a bench track of the demo reconstruction and a copy
//! of it whose patch has moved.

use sfmtool_core::bench::{EditableTrack, MaskedPlaneCellClass, MaskedPlaneState, Stage};

use super::{MaskedPlaneCells, MaskedPlaneStates};

/// A state of one cell, told apart by its spacing.
fn a_state(spacing: f64) -> MaskedPlaneState {
    MaskedPlaneState {
        reading: Default::default(),
        half_extent: 1.0,
        spacing,
        side: 48,
        cells_per_side: 1,
        classes: vec![MaskedPlaneCellClass::Member],
        heights: vec![0.0],
        selected: vec![true],
    }
}

/// What a step that left `a_state(spacing)` and reported no positions read.
fn cells(spacing: f64) -> MaskedPlaneCells {
    MaskedPlaneCells {
        state: a_state(spacing),
        rows: Vec::new(),
    }
}

/// `track` with its patch's centre moved along x.
fn moved(track: &EditableTrack) -> EditableTrack {
    let mut moved = track.clone();
    let Stage::Track(payload) = &mut moved.stage else {
        panic!("a track-stage item");
    };
    payload
        .patch_frame
        .as_mut()
        .expect("a framed track")
        .center
        .x += 0.01;
    moved
}

#[test]
fn a_state_is_handed_out_only_for_the_patch_it_was_left_at() {
    let (mut state, id) = crate::bench::tests::state();
    let label = crate::bench::tests::put_on_bench(&mut state, id);
    let track = (**state.bench_track(id, &label).expect("on the bench")).clone();
    let other = moved(&track);
    let states = MaskedPlaneStates::default();
    assert_eq!(states.for_track(id, &label, &track), None, "nothing kept");

    states.keep(id, &label, &track, Some(cells(0.1)));
    assert_eq!(states.for_track(id, &label, &track), Some(a_state(0.1)));
    assert_eq!(
        states.for_track(id, &label, &other),
        None,
        "the patch moved"
    );
    assert_eq!(
        states.for_track(id, "another", &track),
        None,
        "another track's label"
    );

    // A later step's state replaces the earlier one, for its own frame.
    states.keep(id, &label, &other, Some(cells(0.2)));
    assert_eq!(states.for_track(id, &label, &other), Some(a_state(0.2)));
    assert_eq!(states.for_track(id, &label, &track), None);
    // A step that leaves no state drops the track's entry.
    states.keep(id, &label, &other, None);
    assert_eq!(states.len(), 0);

    states.keep(id, &label, &track, Some(cells(0.1)));
    states.forget_node(id);
    assert_eq!(states.len(), 0, "the node's entries are forgotten");
    states.keep(id, &label, &track, Some(cells(0.1)));
    states.clear();
    assert_eq!(states.len(), 0);
}
