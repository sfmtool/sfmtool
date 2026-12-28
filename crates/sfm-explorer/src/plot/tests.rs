// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The arithmetic of the shared plot code. The ladder its ticks walk is tested
//! with the projection plot's own labels, in
//! `intrinsics_detail/projection_plot/tests.rs`.

use super::*;

/// Two rule labels at the same angle go on two rows, and one near the right
/// edge is put left of its rule so it stays on the plot.
#[test]
fn rule_labels_take_the_first_row_with_room_and_stay_on_the_plot() {
    let mut placed = Vec::new();
    let size = egui::vec2(60.0, 10.0);
    let a = place_label(&mut placed, size, 100.0, 20.0, (50.0, 300.0)).unwrap();
    let b = place_label(&mut placed, size, 100.0, 20.0, (50.0, 300.0)).unwrap();
    assert_eq!(a.x, b.x);
    assert!(b.y > a.y);
    let c = place_label(&mut placed, size, 290.0, 20.0, (50.0, 300.0)).unwrap();
    assert!(c.x + size.x <= 300.0);
    assert!(c.x + size.x <= 290.0);
}
