// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The two columns of a point's view-direction term, and the query another
//! panel's control leaves for this one.

use sfmtool_core::analysis::track_table::TrackTableColumn;

use super::{frame, input, shown};
use crate::state::edits::colour_model_tests::{
    calibrated_demo, colour_state_of, with_direction_terms,
};
use crate::table_sort::{SortRule, TableSort};
use crate::test_support::painted_texts;
use crate::track_table_panel::{
    cell_text, column_title, offered, sort_hover, BoundText, DEFAULT_COLUMNS,
};

const SIZE: TrackTableColumn = TrackTableColumn::ViewDirectionTermSizeStops;
const RANGE: TrackTableColumn = TrackTableColumn::ViewDirectionTermRangeStops;

/// Sizes of 1.2, 0.5 and 0, on points 9, 4 and 6.
const TERMS: [(usize, [f32; 3]); 3] = [
    (9, [0.0, 0.72, 0.96]),
    (4, [0.3, 0.4, 0.0]),
    (6, [0.0, 0.0, 0.0]),
];

/// Hidden until they are ticked, offered only where a point has a term, and
/// ordered with the largest first by a first click.
#[test]
fn the_term_columns_are_hidden_and_sort_the_largest_first() {
    for (column, title) in [(SIZE, "Dir. term (stops)"), (RANGE, "Dir. range (stops)")] {
        assert_eq!(column_title(column), title);
        assert!(!DEFAULT_COLUMNS.contains(&column));
        assert_eq!(
            TableSort::first_click(column),
            TableSort {
                column,
                descending: true
            }
        );
        assert!(column.worst_first_descending());
        assert!(sort_hover(None, column).ends_with("worst first."));
        for (recon, expected) in [
            (calibrated_demo().clone(), false),
            (with_direction_terms(calibrated_demo(), &TERMS), true),
        ] {
            let (state, _) = colour_state_of(recon);
            assert_eq!(offered(column, state.scene[0].edited()), expected);
        }
    }
}

/// A point with no term shows no value, and sorts last whichever way the sort
/// runs; one whose term is zero shows 0 and is ordered by it.
#[test]
fn a_point_with_no_term_has_an_empty_cell_and_sorts_last() {
    let (mut state, id) = colour_state_of(with_direction_terms(calibrated_demo(), &TERMS));
    let (ctx, mut panel) = shown(&mut state);
    panel.query.set_shown(RANGE, true);
    panel.query.click_heading(SIZE);
    frame(&ctx, &mut panel, &mut state);
    state.settle_track_table_columns();
    frame(&ctx, &mut panel, &mut state);
    let table = state.track_table(id).unwrap();
    for column in [SIZE, RANGE] {
        assert_eq!(cell_text(table, column, 0), "-", "{column:?}");
        assert_eq!(cell_text(table, column, 6), "0", "{column:?}");
    }
    assert_eq!(cell_text(table, SIZE, 4), "0.500");
    assert_eq!(cell_text(table, SIZE, 9), "1.20");
    let range = table.values(RANGE).unwrap()[9];
    assert!(range > 0.0 && range < 2.4, "{range}");

    assert_eq!(&panel.rows()[..4], [9, 4, 6, 0]);
    panel.query.click_heading(SIZE);
    frame(&ctx, &mut panel, &mut state);
    assert_eq!(&panel.rows()[..4], [6, 4, 9, 0]);
}

/// The query another panel's control leaves shows the points it asked for and
/// nothing less: the bounds that stood and *Seen in selected image* are
/// cleared, the column is shown with its bounds in its boxes, and the other
/// columns stay as they were.
#[test]
fn a_query_from_another_panel_replaces_the_bounds_and_the_order() {
    let (mut state, _) = colour_state_of(with_direction_terms(calibrated_demo(), &TERMS));
    let (ctx, mut panel) = shown(&mut state);
    let track = TrackTableColumn::TrackLength;
    panel.query.bound_mut(track).min = "1000".to_string();
    panel.query.seen_in_selected_image = true;
    frame(&ctx, &mut panel, &mut state);
    assert!(panel.rows().is_empty());

    (state.track_table_query).list_largest(SIZE, [Some(0.25), None]);
    frame(&ctx, &mut panel, &mut state);
    assert_eq!(panel.rows(), [9, 4]);
    assert_eq!(panel.query.bound(track), &BoundText::default());
    let expected = BoundText {
        min: "0.25".to_string(),
        max: String::new(),
    };
    assert_eq!(panel.query.bound(SIZE), &expected);
    assert!(!panel.query.seen_in_selected_image);
    let mut columns = DEFAULT_COLUMNS.to_vec();
    columns.push(SIZE);
    assert_eq!(panel.query.shown, columns);
    let painted = painted_texts(&ctx, input(1200.0), |ui| panel.show(ui, &mut state));
    let heading = painted.iter().any(|t| t == "Dir. term (stops)");
    assert!(heading, "{painted:?}");
}
