// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The column of the colour residuals, which the colour residual cache fills.

use super::{click, frame, input, painted_at, shown};
use crate::colour_residuals::tests::{land, residuals_of};
use crate::scene::PointRef;
use crate::state::edits::colour_model_tests::{calibrated_demo, colour_state, colour_state_of};
use crate::state::AppState;
use crate::table_sort::TableSort;
use crate::test_support::painted_texts;
use crate::track_table::RESIDUAL_COLUMN;
use crate::track_table_panel::{
    cell_text, column_title, offered, TrackTablePanel, TrackTableQuery,
};
use sfmtool_core::analysis::track_table::TrackTableColumn;

/// What the line under the header opens with while the residuals of the
/// version on show are not computed.
const NOT_COMPUTED: &str = "Max. colour res. (stops) is not computed for this version; Compute \
                            Residuals in the Colour Model panel fills it.";

/// Residuals of points 2, 5, 7 and 9 alone: point 2's largest level is
/// negative, and point 7's one view has no residual.
const VIEWS: [(u32, u32, Option<[f32; 2]>); 6] = [
    (2, 0, Some([0.3, 0.1])),
    (2, 1, Some([-0.9, 0.1])),
    (5, 0, Some([0.4, 0.1])),
    (5, 3, None),
    (7, 0, None),
    (9, 2, Some([0.0, 0.1])),
];

/// The panel over the calibrated demo scene with no column but the residuals'
/// shown, and one frame drawn since its table landed.
fn panel_of(state: &mut AppState) -> (egui::Context, TrackTablePanel) {
    let (ctx, mut panel) = shown(state);
    panel.query.shown = vec![RESIDUAL_COLUMN];
    frame(&ctx, &mut panel, state);
    (ctx, panel)
}

fn texts(ctx: &egui::Context, panel: &mut TrackTablePanel, state: &mut AppState) -> Vec<String> {
    painted_texts(ctx, input(1200.0), |ui| panel.show(ui, state))
}

#[test]
fn the_column_is_hidden_until_chosen_and_sorts_the_largest_first() {
    assert_eq!(column_title(RESIDUAL_COLUMN), "Max. colour res. (stops)");
    assert!(!TrackTableQuery::default().is_shown(RESIDUAL_COLUMN, &[]));
    let expected = TableSort {
        column: RESIDUAL_COLUMN,
        descending: true,
    };
    assert_eq!(TableSort::first_click(RESIDUAL_COLUMN), expected);
    let (calibrated, _) = colour_state_of(calibrated_demo().clone());
    assert!(offered(RESIDUAL_COLUMN, calibrated.scene[0].edited()));
    let (not_calibrated, _) = colour_state();
    assert!(!offered(RESIDUAL_COLUMN, not_calibrated.scene[0].edited()));

    // Hidden, the table says nothing of it.
    let (mut state, _) = colour_state_of(calibrated_demo().clone());
    let (ctx, mut panel) = shown(&mut state);
    let painted = texts(&ctx, &mut panel, &mut state);
    assert!(
        !painted.iter().any(|t| t.contains("colour res")),
        "{painted:?}"
    );
}

/// The cells read `…` until the residuals of the version land, then each
/// point's largest magnitude, or `-` for a point none of whose views has one;
/// an edit takes them away again and its undo brings them back. The panel
/// queues nothing for the column.
#[test]
fn the_cells_follow_the_residuals_of_the_version_on_show() {
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    let (ctx, mut panel) = panel_of(&mut state);
    assert!(!state.drive_track_table_columns(), "no job computes it");
    assert_eq!(state.running_tasks().count(), 0);
    let painted = texts(&ctx, &mut panel, &mut state);
    assert!(painted.iter().any(|t| t == NOT_COMPUTED), "{painted:?}");
    let dots = |painted: &[String]| painted.iter().filter(|t| *t == "\u{2026}").count();
    let rows = panel.drawn().len();
    assert!(rows > 9);
    assert_eq!(dots(&painted), rows);

    land(&mut state, id, residuals_of(&VIEWS));
    let painted = texts(&ctx, &mut panel, &mut state);
    assert_eq!(dots(&painted), 0);
    assert!(
        !painted.iter().any(|t| t.contains("Colour Model panel")),
        "{painted:?}"
    );
    let cells = |state: &AppState| {
        let table = state.track_table(id).expect("cached");
        [2, 5, 7, 9, 4].map(|row| cell_text(table, RESIDUAL_COLUMN, row))
    };
    assert_eq!(cells(&state), ["0.900", "0.400", "-", "0", "-"]);
    assert!(painted.iter().any(|t| t == "0.900"), "{painted:?}");

    state.delete_point(PointRef::new(id, 1)).unwrap();
    frame(&ctx, &mut panel, &mut state);
    state.settle_track_table_columns();
    let painted = texts(&ctx, &mut panel, &mut state);
    assert!(painted.iter().any(|t| t == NOT_COMPUTED), "{painted:?}");
    assert_eq!(dots(&painted), panel.drawn().len());

    state.undo(id).unwrap();
    frame(&ctx, &mut panel, &mut state);
    state.settle_track_table_columns();
    frame(&ctx, &mut panel, &mut state);
    assert_eq!(cells(&state), ["0.900", "0.400", "-", "0", "-"]);
}

/// A click on the heading sorts by the magnitude, the points with no value
/// last both ways, and a bound keeps the points within it.
#[test]
fn the_column_sorts_and_bounds_the_rows() {
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    let (ctx, mut panel) = panel_of(&mut state);
    land(&mut state, id, residuals_of(&VIEWS));
    let heading = painted_at(&ctx, &mut panel, &mut state, "Max. colour res. (stops)");
    click(&ctx, &mut panel, &mut state, heading);
    frame(&ctx, &mut panel, &mut state);
    assert_eq!(panel.rows()[..5], [2, 5, 9, 0, 1]);
    click(&ctx, &mut panel, &mut state, heading);
    frame(&ctx, &mut panel, &mut state);
    assert_eq!(panel.rows()[..5], [9, 5, 2, 0, 1]);
    panel.query.bound_mut(RESIDUAL_COLUMN).min = "0.35".into();
    frame(&ctx, &mut panel, &mut state);
    assert_eq!(panel.rows(), [5, 2]);
}

/// While the residuals are not computed, a bound and the sort on the column
/// apply nothing and the rest of the query applies at once, since no job will
/// bring the column; when they land, the whole query does.
#[test]
fn the_rest_of_the_query_does_not_wait_for_the_residuals() {
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    let (ctx, mut panel) = panel_of(&mut state);
    let every = panel.rows().len();
    panel.query.click_heading(RESIDUAL_COLUMN);
    panel.query.bound_mut(RESIDUAL_COLUMN).min = "0".into();
    let painted = texts(&ctx, &mut panel, &mut state);
    let line = format!("{NOT_COMPUTED} Not filtering or sorting by it until then.");
    assert!(painted.contains(&line), "{painted:?}");
    assert!(
        !painted.iter().any(|t| t.ends_with(" ready.")),
        "{painted:?}"
    );
    assert_eq!(panel.rows().len(), every);

    // A bound on another column, set meanwhile.
    let errors = state.track_table(id).unwrap();
    let errors = errors.values(TrackTableColumn::RmsErrorPx).unwrap();
    let limit = errors[5].max(errors[9]);
    let kept: Vec<u32> = (0..every as u32)
        .filter(|&p| errors[p as usize] <= limit)
        .collect();
    assert!(kept.len() < every, "the bound keeps every point");
    panel.query.bound_mut(TrackTableColumn::RmsErrorPx).max = f64::from(limit).to_string();
    frame(&ctx, &mut panel, &mut state);
    assert_eq!(panel.rows(), kept);

    land(&mut state, id, residuals_of(&VIEWS));
    frame(&ctx, &mut panel, &mut state);
    let expected: Vec<u32> = [2, 5, 9].into_iter().filter(|p| kept.contains(p)).collect();
    assert_eq!(panel.rows(), expected);
}

/// The residuals of one version computed again, from photographs that have
/// changed, replace the column and order the rows anew.
#[test]
fn residuals_computed_again_for_one_version_replace_the_column() {
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    let (ctx, mut panel) = panel_of(&mut state);
    land(&mut state, id, residuals_of(&VIEWS));
    panel.query.click_heading(RESIDUAL_COLUMN);
    frame(&ctx, &mut panel, &mut state);
    assert_eq!(panel.rows()[..3], [2, 5, 9]);
    let recomputed = panel.recomputed();
    frame(&ctx, &mut panel, &mut state);
    assert_eq!(panel.recomputed(), recomputed, "nothing moved");

    let views = [(5, 0, Some([0.1, 0.0])), (9, 2, Some([-1.5, 0.0]))];
    land(&mut state, id, residuals_of(&views));
    frame(&ctx, &mut panel, &mut state);
    assert_eq!(panel.rows()[..3], [9, 5, 0]);
}

/// The line says that a run is under way for the version on show.
#[test]
fn the_line_says_that_the_residuals_are_being_computed() {
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    let (ctx, mut panel) = panel_of(&mut state);
    state.start_colour_residuals(id).unwrap();
    let running = "Max. colour res. (stops) is being computed.";
    let painted = texts(&ctx, &mut panel, &mut state);
    assert!(painted.iter().any(|t| t == running), "{painted:?}");
    state.finish_background_tasks();
    let painted = texts(&ctx, &mut panel, &mut state);
    assert!(!painted.iter().any(|t| t == running), "{painted:?}");
}
