// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The passes' clause and breakdown rows, on outcomes written out by hand.
//! A run that produces them is in `state/edits/tests.rs`.

use super::*;

fn name(i: usize) -> String {
    format!("IMG_{i:04}.jpg")
}

fn outcome() -> AdjustedPasses {
    AdjustedPasses {
        decision_steps: true,
        sigma_px: Some(0.1419),
        end: PassesEnd::Settled,
        passes: 3,
        set_aside_observations: vec![(4, Some(17)), (2, Some(9)), (4, Some(3)), (5, None)],
        set_aside_points: vec![12, 40],
        stuck: vec![7],
        unconstrained: vec![0, 1, 2, 3, 5],
    }
}

#[test]
fn the_clause_says_how_the_passes_ended_and_counts_each_list() {
    assert_eq!(
        outcome().clause(name),
        ", settled after 3 passes at a noise level of 0.142 px: 4 observations set aside, \
         2 points set aside, 1 image stuck (IMG_0007.jpg), 5 images unconstrained \
         (IMG_0000.jpg, IMG_0001.jpg, IMG_0002.jpg and 2 more)"
    );
}

#[test]
fn the_clause_leaves_out_an_empty_list_and_says_a_pass_limit() {
    let passes = AdjustedPasses {
        end: PassesEnd::PassLimit,
        passes: 8,
        set_aside_observations: Vec::new(),
        set_aside_points: Vec::new(),
        stuck: Vec::new(),
        unconstrained: Vec::new(),
        ..outcome()
    };
    assert_eq!(
        passes.clause(name),
        ", 8 passes without settling, at a noise level of 0.142 px"
    );
    let unmeasured = AdjustedPasses {
        sigma_px: None,
        ..passes
    };
    assert_eq!(unmeasured.clause(name), ", 8 passes without settling");
}

#[test]
fn the_clause_with_the_steps_off_says_one_solve() {
    let passes = AdjustedPasses {
        decision_steps: false,
        passes: 1,
        set_aside_observations: Vec::new(),
        set_aside_points: vec![3],
        stuck: Vec::new(),
        unconstrained: Vec::new(),
        ..outcome()
    };
    assert_eq!(
        passes.clause(name),
        ", one solve over every observation at a noise level of 0.142 px: 1 point set aside"
    );
}

#[test]
fn the_rows_list_every_item_grouped_for_a_person_to_find() {
    assert_eq!(
        outcome().rows(name),
        [
            "stuck images: IMG_0007.jpg",
            "unconstrained images: IMG_0000.jpg, IMG_0001.jpg, IMG_0002.jpg, IMG_0003.jpg, \
             IMG_0005.jpg",
            "observations set aside, by image and point after the adjustment: \
             IMG_0002.jpg 9; IMG_0004.jpg 3, 17; 1 of deleted points",
            "points set aside and deleted, by index before the adjustment: 12, 40",
        ]
    );
}

#[test]
fn the_rows_cut_a_long_list_and_say_how_many_more() {
    let passes = AdjustedPasses {
        set_aside_observations: (0..60).map(|p| (p % 2, Some(p as u32))).collect(),
        set_aside_points: (0..55).collect(),
        stuck: Vec::new(),
        unconstrained: (0..52).collect(),
        ..outcome()
    };
    let rows = passes.rows(name);
    assert_eq!(rows.len(), 3, "{rows:?}");
    assert!(rows[0].ends_with("IMG_0049.jpg and 2 more"), "{}", rows[0]);
    // 30 points under each of two images: the first image's 30 and the
    // second's first 20 make the 50 shown.
    assert!(rows[1].ends_with(", 39 and 10 more"), "{}", rows[1]);
    assert!(rows[1].contains("IMG_0000.jpg 0, 2, 4"), "{}", rows[1]);
    assert!(rows[2].ends_with(", 49 and 5 more"), "{}", rows[2]);
}

#[test]
fn an_outcome_with_nothing_set_aside_adds_no_row() {
    let passes = AdjustedPasses {
        set_aside_observations: Vec::new(),
        set_aside_points: Vec::new(),
        stuck: Vec::new(),
        unconstrained: Vec::new(),
        ..outcome()
    };
    assert!(passes.rows(name).is_empty());
}

#[test]
fn the_wire_names_each_end() {
    let named = |end| AdjustedPasses { end, ..outcome() }.end_name();
    assert_eq!(named(PassesEnd::Settled), "settled");
    assert_eq!(named(PassesEnd::PassLimit), "pass_limit");
    assert_eq!(named(PassesEnd::Stopped), "stopped");
    assert_eq!(named(PassesEnd::Degenerate), "degenerate");
}
