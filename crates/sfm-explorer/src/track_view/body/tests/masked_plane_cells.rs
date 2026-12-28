// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests for the masked-plane cells Track View draws in a row's *Heights*
//! cell and its hover view: the marks built headless from hand-made cells,
//! and the column, the rows' marks and the hover views in whole frames after
//! a *Masked Plane Normal* on the demo scene.

use std::sync::Arc;

use sfmtool_core::bench::{EditableTrack, MaskedPlaneCellClass, MaskedPlaneState};

use super::super::masked_plane_cells::{row_marks, tile_picture_rect, CellMark, MarkKind};
use super::super::table::{ColumnLayout, HEIGHTS_HEADING, TILE_SIZE};
use super::super::{BodyMode, TrackBody};
use super::{at_pointer, painted, row_y, run_frame};
use crate::bench::geometry::PatchEdit;
use crate::bench::masked_plane_states::{CellRow, MaskedPlaneCells};
use crate::click::RowClick;
use crate::normal_step::NormalStep;
use crate::state::AppState;

/// The blue end, the pale middle and the red end of the height ramp.
const BLUE: egui::Color32 = egui::Color32::from_rgb(33, 102, 172);
const MIDDLE: egui::Color32 = egui::Color32::from_rgb(236, 236, 236);
const RED: egui::Color32 = egui::Color32::from_rgb(178, 24, 43);

/// A state of three cells a side over a read square six half-extents wide:
/// 16 samples cut into cells of 8, 4 apart, so the cells' centres are at
/// `-1.5`, `0` and `1.5` half-extents and only the middle cell, 4, lies in
/// the patch's own square. The classes and heights are the caller's.
pub(super) fn a_state(classes: [MaskedPlaneCellClass; 9], heights: [f64; 9]) -> MaskedPlaneState {
    MaskedPlaneState {
        reading: Default::default(),
        half_extent: 1.0,
        spacing: 6.0 / 16.0,
        side: 16,
        cells_per_side: 3,
        classes: classes.to_vec(),
        heights: heights.to_vec(),
        selected: vec![false; 9],
    }
}

/// The mark drawn for cell `cell`, if one is.
fn mark_of(marks: &[CellMark], cell: usize) -> Option<&CellMark> {
    marks.iter().find(|mark| mark.cell == cell)
}

/// Each cell a view matched is drawn at the place the row's hover view shows
/// its photograph position at, whatever the cell's place on the grid: the
/// keypoint's own pixel is the middle of the picture, and a position beside
/// it lies to that side. A cell with no match in the view is not drawn, nor
/// is an `unseen` cell. The class gives the mark and the height its colour,
/// red above the plane and blue below, full at the largest height of the
/// member cells, which a cell off the plane beyond it is drawn at; the
/// middle cell alone is of the patch's own square. An observation whose
/// keypoint is not the one the view was read at, or whose image the cells
/// have no row of, draws nothing.
#[test]
fn a_rows_marks_follow_its_photograph_positions_and_carry_class_and_height() {
    use MaskedPlaneCellClass::{Member, NoHeight, Off, Unknown, Unseen};
    let (mut state, id) = crate::bench::tests::state();
    let label = crate::bench::tests::put_on_bench(&mut state, id);
    let track: EditableTrack = (**state.bench_track(id, &label).expect("on the bench")).clone();
    let recon = state.node(id).expect("loaded").recon();
    let observation = 0;
    let image = track.observations[observation].image;
    let [x, y] = track.observations[observation].site().expect("a keypoint");
    let (x, y) = (x as f32, y as f32);
    let nan = f32::NAN;

    let state_of_cells = a_state(
        [
            Member, Member, Off, Off, Member, NoHeight, Unknown, Unseen, Member,
        ],
        [0.2, -0.2, 5.0, -5.0, 0.0, f64::NAN, f64::NAN, 0.0, 0.1],
    );
    let cells = MaskedPlaneCells {
        state: state_of_cells,
        rows: vec![CellRow {
            image,
            keypoint: track.observations[observation].site(),
            positions: vec![
                [x + 3.0, y],
                [x - 3.0, y],
                [x, y + 3.0],
                [x, y - 3.0],
                [x, y],
                [x + 1.0, y + 1.0],
                [x - 1.0, y - 1.0],
                // An unseen cell, with the position the reference gives it.
                [x + 2.0, y + 2.0],
                // A member this view did not match.
                [nan, nan],
            ],
        }],
    };
    assert_eq!(cells.height_scale(), 0.2);
    let marks = row_marks(recon, &track, observation, None, &cells).expect("the row has marks");
    let cell =
        |k: usize| *mark_of(&marks.marks, k).unwrap_or_else(|| panic!("no mark for cell {k}"));

    assert_eq!(
        marks.marks.iter().map(|m| m.cell).collect::<Vec<_>>(),
        vec![0, 1, 2, 3, 4, 5, 6],
        "the unseen cell and the unmatched cell are not drawn"
    );
    // The keypoint's pixel is the middle of the picture.
    let middle = cell(4).at;
    assert!(
        (middle[0] - 0.5).abs() < 1e-4 && (middle[1] - 0.5).abs() < 1e-4,
        "the keypoint's own pixel is drawn at {middle:?}"
    );
    // Positions beside the keypoint lie on opposite sides of the middle,
    // inside the picture, and not on it.
    for (one, other) in [(0, 1), (2, 3), (5, 6)] {
        let (a, b) = (cell(one).at, cell(other).at);
        let offset = |at: [f32; 2]| [at[0] - 0.5, at[1] - 0.5];
        let (da, db) = (offset(a), offset(b));
        let length = da[0].hypot(da[1]);
        assert!(
            length > 1e-3 && length < 0.5,
            "cell {one}, 3 px from the keypoint, is drawn {length} of the picture from its middle"
        );
        assert!(
            (da[0] + db[0]).abs() < 0.05 * length && (da[1] + db[1]).abs() < 0.05 * length,
            "cells {one} and {other} are not opposite: {a:?} and {b:?}"
        );
    }

    let kinds: Vec<MarkKind> = (0..7).map(|k| cell(k).kind).collect();
    assert_eq!(
        kinds,
        [
            MarkKind::Member,
            MarkKind::Member,
            MarkKind::Off,
            MarkKind::Off,
            MarkKind::Member,
            MarkKind::NoHeight,
            MarkKind::Unknown,
        ]
    );
    assert_eq!(cell(0).colour, RED, "a member at the scale above the plane");
    assert_eq!(cell(1).colour, BLUE, "a member at the scale below it");
    assert_eq!(
        cell(2).colour,
        RED,
        "a cell off the plane, beyond the scale"
    );
    assert_eq!(cell(3).colour, BLUE);
    assert_eq!(cell(4).colour, MIDDLE, "a member on the plane");
    assert_eq!(
        (0..7).map(|k| cell(k).in_patch).collect::<Vec<_>>(),
        [false, false, false, false, true, false, false],
        "only the middle cell is of the patch's own square"
    );
    let caption = marks.caption();
    assert!(
        caption.contains("full at \u{b1}0.200 half-extents"),
        "{caption}"
    );
    assert!(caption.contains("matched 8 of 9 cells"), "{caption}");

    // Another observation has no row; nor has this one once its keypoint is
    // not the one the row was read at.
    assert!(row_marks(recon, &track, 1, None, &cells).is_none());
    let mut moved = cells.clone();
    moved.rows[0].keypoint = Some([f64::from(x) + 1.0, f64::from(y)]);
    assert!(row_marks(recon, &track, observation, None, &moved).is_none());
}

/// The picture a *Heights* cell's marks are laid on is the cell widened three
/// times about its centre, so the middle of the picture is the middle of the
/// cell and the cell's edges are a third and two thirds of the way across it.
#[test]
fn a_tiles_marks_are_laid_on_its_hover_views_picture() {
    let tile = egui::Rect::from_min_size(egui::pos2(100.0, 40.0), egui::vec2(64.0, 64.0));
    let picture = tile_picture_rect(tile);
    assert_eq!(picture.center(), tile.center());
    assert_eq!(picture.size(), egui::vec2(192.0, 192.0));
    let at = |share: f32| picture.min.x + share * picture.width();
    assert_eq!(at(1.0 / 3.0), tile.min.x);
    assert_eq!(at(2.0 / 3.0), tile.max.x);
}

/// Whether one frame of `panel` painted the *Heights* heading.
fn heights_heading(panel: &mut TrackBody, ctx: &egui::Context, state: &AppState) -> bool {
    painted(panel, ctx, state, Vec::new())
        .iter()
        .any(|text| text == HEIGHTS_HEADING)
}

/// How many cells each row drew in its *Heights* cell on the last frame, by
/// observation.
fn heights_drawn(panel: &TrackBody, rows: usize) -> Vec<Option<usize>> {
    (0..rows)
        .map(|observation| {
            panel
                .rows()
                .iter()
                .find(|row| row.observation == observation)
                .unwrap_or_else(|| panic!("row {observation} was not drawn"))
                .heights
        })
        .collect()
}

/// The bullets of the tooltip shown with the pointer at rest on `at`: the
/// strings the panel painted that open with a bullet.
pub(super) fn hover_bullets(
    panel: &mut TrackBody,
    ctx: &egui::Context,
    state: &AppState,
    at: egui::Pos2,
) -> Vec<String> {
    at_pointer(panel, ctx, state, at, false);
    // egui shows a tooltip once the pointer has come to rest, so a few
    // frames with no movement in them.
    for _ in 0..12 {
        run_frame(panel, ctx, state);
    }
    painted(panel, ctx, state, Vec::new())
        .into_iter()
        .filter(|text| text.starts_with('\u{2022}'))
        .collect()
}

/// Edited mode draws the *Heights* column beside *Patch* whether or not the
/// track has cells, and before any step every row's cell is empty. After a
/// *Masked Plane Normal* on the demo scene's ground point every row of a
/// view of the fit draws its marks there: each at the distance from the
/// middle of its hover view's picture that its cell lies from the middle of
/// the read square, as the reference's positions are the cells' centres
/// projected. Hovering a row's *Heights* cell shows the tile's hover view
/// with the cells' bullet, and hovering its *Patch* tile shows that view
/// without it. Viewed mode draws no *Heights* column and builds no marks, a
/// row whose keypoint has moved draws an empty cell with no hover view, and
/// after another step turns the patch every row's cell is empty again.
#[test]
fn the_rows_draw_the_cells_a_masked_plane_normal_left_in_the_heights_column() {
    let (mut state, id, label, _) = crate::bench::tests::scene_bench_with_turned_normal(
        crate::bench::tests::scene_ground_point(),
        15.0,
    );
    let mut panel = TrackBody::new();
    let ctx = egui::Context::default();
    // A tooltip waits out `tooltip_delay` before it shows, which a headless
    // frame has no wall clock to pass.
    ctx.all_styles_mut(|style| {
        style.interaction.tooltip_delay = 0.0;
        style.interaction.tooltip_grace_time = 0.0;
    });
    run_frame(&mut panel, &ctx, &state);
    let rows = state
        .bench_track(id, &label)
        .expect("on the bench")
        .observations
        .len();
    assert_eq!(rows, 4);
    assert!(
        heights_heading(&mut panel, &ctx, &state),
        "no Heights heading before any step left cells"
    );
    assert_eq!(heights_drawn(&panel, rows), vec![None; rows]);
    assert!(panel.cell_marks.is_empty());

    state
        .start_bench_normal(id, &label, NormalStep::masked_plane())
        .expect("a framed finite track");
    state.finish_background_tasks();
    run_frame(&mut panel, &ctx, &state);
    assert!(
        heights_heading(&mut panel, &ctx, &state),
        "no Heights heading after the step"
    );
    let track = Arc::clone(state.bench_track(id, &label).expect("on the bench"));
    let cells = state
        .masked_plane_states
        .cells_for_track(id, &label, &track)
        .expect("the step left cells");
    for (observation, &drawn) in heights_drawn(&panel, rows).iter().enumerate() {
        let marks = panel
            .cell_marks(observation)
            .unwrap_or_else(|| panic!("row {observation} built no marks"));
        assert!(!marks.marks.is_empty(), "row {observation} draws no cell");
        assert_eq!(
            drawn,
            Some(marks.marks.len()),
            "row {observation} did not draw its marks in its Heights cell"
        );
    }
    // The reference's row: each cell at its own distance from the middle.
    let reference = (0..rows)
        .find(|&o| track.observations[o].image == cells.rows[0].image)
        .expect("the reference is a row of the track");
    let marks = panel.cell_marks(reference).expect("built above");
    let mut checked = 0;
    for mark in &marks.marks {
        let [cx, cy] = cells
            .state
            .cell_centre_half_extents(mark.cell)
            .expect("a cell of the grid");
        // The picture is three patch widths, six half-extents, across.
        let expected = cx.hypot(cy) / 6.0;
        let drawn = f64::from((mark.at[0] - 0.5).hypot(mark.at[1] - 0.5));
        assert!(
            (drawn - expected).abs() < 0.02,
            "cell {} lies {expected} of the picture from the middle and is drawn {drawn} from it",
            mark.cell
        );
        assert_eq!(mark.in_patch, cx.abs() <= 1.0 && cy.abs() <= 1.0);
        checked += 1;
    }
    assert!(
        checked > 20,
        "only {checked} cells of the reference were drawn"
    );
    assert!(marks.marks.iter().any(|mark| mark.in_patch));
    assert!(marks.marks.iter().any(|mark| !mark.in_patch));

    // Hovering a row's Heights cell shows the tile's hover view with the
    // cells' bullet; hovering its Patch tile shows that view without it.
    let cols = ColumnLayout::new(BodyMode::Edited);
    let hovered = 0;
    let y = row_y(
        &mut panel,
        &ctx,
        &state,
        track.observations[hovered].image as usize,
    );
    // Inside the cell: its column's left edge plus half a tile, and far
    // enough below the top of the row to be within the tile's height.
    let in_cell = |x: f32| egui::pos2(x + TILE_SIZE / 2.0 + 8.0, y + 20.0);
    let heights_x = cols.heights_x().expect("Edited mode has a Heights column");
    let over_heights = hover_bullets(&mut panel, &ctx, &state, in_cell(heights_x));
    let caption = panel.cell_marks(hovered).expect("built above").caption();
    assert!(
        over_heights.contains(&caption),
        "the Heights cell's hover view has no bullet for the cells: {over_heights:?}"
    );
    assert!(
        over_heights
            .iter()
            .any(|t| t.starts_with("\u{2022} Box: the patch")),
        "the Heights cell's hover view is not the tile's: {over_heights:?}"
    );
    let over_patch = hover_bullets(&mut panel, &ctx, &state, in_cell(cols.tile_x()));
    assert!(
        over_patch
            .iter()
            .any(|t| t.starts_with("\u{2022} Box: the patch")),
        "no hover view over the Patch tile: {over_patch:?}"
    );
    assert!(
        !over_patch.iter().any(|t| t.contains("Cells:")),
        "the Patch tile's hover view has a bullet for the cells: {over_patch:?}"
    );
    // The cell's hover region takes no click: a click there is the row's.
    let clicked = at_pointer(&mut panel, &ctx, &state, in_cell(heights_x), true);
    assert_eq!(
        clicked.pick_row.map(|pick| (pick.observation, pick.click)),
        Some((hovered, RowClick::Select)),
        "a click on the Heights cell did not pick the row"
    );

    // Viewed mode draws none: with the item no longer focused the panel
    // shows the point it was read from, whose observations sit at the
    // keypoints the views were read at, with no Heights column and no marks.
    state.unfocus_bench_item();
    state.refresh_viewed_track();
    let viewed = run_frame(&mut panel, &ctx, &state);
    assert_eq!(viewed.mode, Some(BodyMode::Viewed), "test setup");
    assert!(
        !heights_heading(&mut panel, &ctx, &state),
        "the Heights heading is drawn in Viewed mode"
    );
    assert!(
        panel.cell_marks.is_empty(),
        "marks were built in Viewed mode"
    );
    assert!(
        panel.rows().iter().all(|row| row.heights.is_none()),
        "a row drew cells in Viewed mode"
    );
    state
        .focus_bench_item(id, &label)
        .expect("the item is on the bench");
    state.refresh_viewed_track();
    let edited = run_frame(&mut panel, &ctx, &state);
    assert_eq!(edited.mode, Some(BodyMode::Edited), "test setup");

    // One sighting moved: its row draws no cells and has no hover view on
    // its Heights cell, the others still draw theirs.
    let moved = 1;
    let [x, y] = track.observations[moved].site().expect("a keypoint");
    state
        .edit_bench_patch(
            id,
            &label,
            &PatchEdit::Sight {
                observation: moved,
                pixel: [x + 2.0, y],
            },
        )
        .expect("a sighting on the photograph");
    run_frame(&mut panel, &ctx, &state);
    for (observation, &drawn) in heights_drawn(&panel, rows).iter().enumerate() {
        assert_eq!(
            panel.cell_marks(observation).is_some(),
            observation != moved,
            "row {observation} after observation {moved} moved"
        );
        assert_eq!(
            drawn.is_some(),
            observation != moved,
            "row {observation}'s Heights cell after observation {moved} moved"
        );
    }
    let y = row_y(
        &mut panel,
        &ctx,
        &state,
        track.observations[moved].image as usize,
    );
    let over_empty = hover_bullets(
        &mut panel,
        &ctx,
        &state,
        egui::pos2(heights_x + TILE_SIZE / 2.0 + 8.0, y + 20.0),
    );
    assert_eq!(
        over_empty,
        Vec::<String>::new(),
        "an empty Heights cell has a hover view"
    );

    // Another step turns the patch: the column stays and every cell is
    // empty.
    state
        .start_bench_normal(id, &label, NormalStep::grown_plane())
        .expect("a framed finite track");
    state.finish_background_tasks();
    run_frame(&mut panel, &ctx, &state);
    assert!(
        heights_heading(&mut panel, &ctx, &state),
        "no Heights heading after the patch was turned again"
    );
    assert!((0..rows).all(|observation| panel.cell_marks(observation).is_none()));
    assert_eq!(heights_drawn(&panel, rows), vec![None; rows]);
}
