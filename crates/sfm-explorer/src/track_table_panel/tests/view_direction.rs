// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The two columns of a point's view-direction term, and the query another
//! panel's control leaves for this one.

use sfmtool_core::analysis::track_table::TrackTableColumn;

use super::{frame, input, shown, viewer_context};
use crate::scene::PointRef;
use crate::state::edits::colour_model_tests::{
    calibrated_demo, colour_state_of, with_direction_terms,
};
use crate::state::AppState;
use crate::table_sort::{SortRule, TableSort};
use crate::test_support::{output_text_rects, painted_texts, PaintedText};
use crate::track_table_panel::{
    cell_text, column_title, offered, sort_hover, BoundText, TrackTablePanel, CELL_PAD,
    DEFAULT_COLUMNS,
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

/// One frame in a window `width` wide at `time`, with the wheel turned
/// sideways by `wheel` over the rows, and what it painted and listed.
fn narrow_frame(
    ctx: &egui::Context,
    panel: &mut TrackTablePanel,
    state: &mut AppState,
    (width, time, wheel): (f32, f64, f32),
) -> egui::FullOutput {
    let mut raw = input(600.0);
    raw.screen_rect = Some(egui::Rect::from_min_size(
        egui::Pos2::ZERO,
        egui::vec2(width, 600.0),
    ));
    raw.time = Some(time);
    if wheel != 0.0 {
        raw.events = vec![
            egui::Event::PointerMoved(egui::pos2(width / 2.0, 200.0)),
            egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(wheel, 0.0),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: egui::Modifiers::NONE,
            },
        ];
    }
    let mut output = ctx.run_ui(raw, |ui| panel.show(ui, state));
    output.textures_delta.clear();
    output
}

/// The heading, the two bound boxes and the largest cell of *Dir. term*, each
/// where it is laid out, and `None` for one wholly out of view, which egui
/// does not paint or list.
fn size_column(output: &egui::FullOutput) -> [Option<egui::Rect>; 4] {
    let texts = output_text_rects(output);
    let text = |wanted: &str| texts.iter().find(|t| t.text == wanted).map(|t| t.rect);
    let update = output.platform_output.accesskit_update.as_ref();
    let nodes = &update.expect("AccessKit is on").nodes;
    let bound = |label: &str| {
        let node = (nodes.iter()).find(|(_, node)| node.label() == Some(label))?;
        let b = node.1.bounds()?;
        Some(egui::Rect::from_min_max(
            egui::pos2(b.x0 as f32, b.y0 as f32),
            egui::pos2(b.x1 as f32, b.y1 as f32),
        ))
    };
    [
        text("Dir. term (stops)"),
        bound("minimum Dir. term (stops)"),
        bound("maximum Dir. term (stops)"),
        text("1.20"),
    ]
}

/// In a panel narrower than its columns, the query another panel's control
/// leaves scrolls the table sideways until the whole of the column it lists by
/// is in view, right of the pinned columns, whichever side it was past; and
/// once, so that a scroll the person makes afterwards stands. A heading the
/// person clicks scrolls nothing sideways.
#[test]
fn a_query_from_another_panel_brings_its_column_into_view_once() {
    let (mut state, _) = colour_state_of(with_direction_terms(calibrated_demo(), &TERMS));
    let ctx = viewer_context();
    ctx.enable_accesskit();
    let mut panel = TrackTablePanel::new();
    let mut time = 0.0;
    let mut run = |panel: &mut TrackTablePanel, state: &mut AppState, width: f32, wheel: f32| {
        time += 0.1;
        narrow_frame(&ctx, panel, state, (width, time, wheel))
    };
    // Columns past the one listed by, so that it can lie past either edge.
    panel
        .query
        .set_shown(TrackTableColumn::ConditionNumber, true);
    panel.query.set_shown(SIZE, true);
    panel.query.set_shown(RANGE, true);
    run(&mut panel, &mut state, 420.0, 0.0);
    state.settle_track_table_columns();
    let output = run(&mut panel, &mut state, 420.0, 0.0);
    let painted = output_text_rects(&output);
    let track = |texts: &[PaintedText]| {
        let track = texts.iter().find(|t| t.text == "Track");
        track.expect("the first value column").rect.left()
    };
    let unscrolled = track(&painted);
    // The first Point cell painted, whichever point the order puts there.
    let point_cell = |texts: &[PaintedText]| {
        let cell = texts.iter().find(|t| t.text.starts_with('#'));
        cell.expect("a Point cell").rect.left()
    };
    let point_left = point_cell(&painted);

    let whole = |output: &egui::FullOutput, width: f32, pinned: f32| {
        (size_column(output).iter())
            .all(|r| r.is_some_and(|r| r.left() >= pinned && r.right() <= width))
    };
    let pinned = unscrolled - CELL_PAD;
    for (width, toward_end) in [(420.0, false), (420.0, true), (668.0, false)] {
        // To one end, with frames after the wheel for its motion to run out.
        let mut scroll = |panel: &mut TrackTablePanel, state: &mut AppState, wheel: f32| {
            if wheel != 0.0 {
                for k in 0..12 {
                    run(panel, state, width, if k < 4 { wheel } else { 0.0 });
                }
            }
            run(panel, state, width, 0.0);
            run(panel, state, width, 0.0)
        };
        let end = if toward_end { -250.0 } else { 250.0 };
        let before = scroll(&mut panel, &mut state, end);
        assert!(!whole(&before, width, pinned), "{width} {toward_end}");
        panel.query.click_heading(SIZE);
        let clicked = scroll(&mut panel, &mut state, 0.0);
        assert_eq!(
            size_column(&clicked)[..3],
            size_column(&before)[..3],
            "a click on the heading scrolled the table"
        );

        state
            .track_table_query
            .list_largest(SIZE, [Some(0.0), None]);
        let listed = scroll(&mut panel, &mut state, 0.0);
        let column = size_column(&listed);
        assert!(whole(&listed, width, pinned), "{width}: {column:?}");
        assert_eq!(
            point_cell(&output_text_rects(&listed)),
            point_left,
            "the Point column is pinned"
        );

        // The person scrolls back, and the table stays there.
        let back = scroll(&mut panel, &mut state, 250.0);
        assert_eq!(track(&output_text_rects(&back)), unscrolled, "{width}");
    }
}

/// A query left while the rows are out of date scrolls nothing until the new
/// version's rows are drawn, and is not lost.
#[test]
fn a_query_left_while_the_rows_are_out_of_date_scrolls_once_they_are_not() {
    let (mut state, id) = colour_state_of(with_direction_terms(calibrated_demo(), &TERMS));
    let ctx = viewer_context();
    ctx.enable_accesskit();
    let mut panel = TrackTablePanel::new();
    panel.query.set_shown(SIZE, true);
    let run = |panel: &mut TrackTablePanel, state: &mut AppState, time: f64| {
        size_column(&narrow_frame(&ctx, panel, state, (420.0, time, 0.0)))
    };
    run(&mut panel, &mut state, 0.1);
    state.settle_track_table_columns();
    let before = run(&mut panel, &mut state, 0.2);
    assert!(
        before[2].is_none_or(|max| max.right() > 420.0),
        "{before:?}"
    );

    let deleted = PointRef {
        recon: id,
        point: 0,
    };
    state.delete_point(deleted).expect("deletable");
    (state.track_table_query).list_largest(SIZE, [Some(0.0), None]);
    run(&mut panel, &mut state, 0.3);
    assert_eq!(run(&mut panel, &mut state, 0.4)[..3], before[..3]);

    state.settle_track_table_columns();
    run(&mut panel, &mut state, 0.5);
    let listed = run(&mut panel, &mut state, 0.6);
    let max = listed[2].expect("the maximum box is drawn");
    assert!(max.right() <= 420.0, "{listed:?}");
}
