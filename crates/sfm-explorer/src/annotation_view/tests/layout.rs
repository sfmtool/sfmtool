// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Headless tests of Annotation View's layout across panel widths: nothing
//! is wider than the panel, and the endpoint blocks stack where two do not
//! fit and sit side by side where they do. The panel is drawn inside a
//! scroll area that scrolls both ways, with the tab body's margin, as
//! egui_dock draws every tab body, so a row wider than the panel widens the
//! content as it does in the viewer.

use super::super::*;
use crate::state::AppState;

/// The widths the panel is drawn at, in points, with whether the endpoint
/// blocks sit side by side there.
const WIDTHS: [(f32, bool); 5] = [
    (200.0, false),
    (272.0, false),
    (428.0, false),
    (500.0, true),
    (900.0, true),
];

/// The measurement fixture with long image names, in a node with a long
/// label, as a file of a real dataset has.
fn long_named_state() -> (AppState, ReconId) {
    long_named(crate::measurements::fixture::measured_reconstruction(Some(
        "m",
    )))
}

/// `recon` with long image names, in a node with a long label.
fn long_named(mut recon: sfmtool_core::SfmrReconstruction) -> (AppState, ReconId) {
    for image in &mut recon.image_set.images {
        image.name = format!(
            "a_long_directory_name/{}_with_a_long_suffix.jpg",
            image.name
        );
    }
    let mut state = AppState::new();
    let node = crate::scene::SceneNode::from_path(
        std::path::Path::new("seoul_bull_sculpture_ground_truth_v02.sfmr"),
        recon,
    );
    let id = state.append_node(node);
    (state, id)
}

/// One frame of the panel in a window `width` points wide, inside a scroll
/// area that scrolls both ways and a frame with the tab body's margin, as
/// egui_dock's `DockArea` with its default style draws a tab. The part of the
/// content the scroll area shows comes back.
fn dock_frame(
    panel: &mut AnnotationView,
    ctx: &egui::Context,
    state: &AppState,
    width: f32,
) -> egui::Rect {
    let raw = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(width, 900.0),
        )),
        ..Default::default()
    };
    let mut shown = egui::Rect::NOTHING;
    crate::test_support::run_frame_headless(ctx, raw, |ui| {
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE)
            .show(ui, |ui| {
                shown = egui::ScrollArea::both()
                    .show(ui, |ui| {
                        egui::Frame::new()
                            .inner_margin(ui.style().spacing.window_margin)
                            .show(ui, |ui| {
                                let available = ui.available_rect_before_wrap();
                                ui.expand_to_include_rect(available);
                                panel.show(ui, state);
                            });
                    })
                    .inner_rect;
            });
    });
    shown
}

/// What is wrong with the panel's layout at each width, drawn from `state`
/// on a fresh context, settled for a frame.
fn layout_faults(state: &AppState) -> Vec<String> {
    let mut faults = Vec::new();
    for (width, side_by_side) in WIDTHS {
        let mut panel = AnnotationView::new();
        let ctx = egui::Context::default();
        let mut shown = egui::Rect::NOTHING;
        for _ in 0..2 {
            shown = dock_frame(&mut panel, &ctx, state, width);
        }
        faults.extend(frame_faults(&panel, &ctx, shown, width, side_by_side));
    }
    faults
}

/// What is wrong with the frame `ctx` last ran of `panel`, `width` points
/// wide, showing `shown`: a widget reaching past the panel's right edge, a
/// pixel field squeezed narrower than the other, the two pixel fields of a
/// block on one line more than a tenth of a point from level, or the blocks
/// side by side where they should stack (`side_by_side` false) or stacked
/// where they should sit side by side.
fn frame_faults(
    panel: &AnnotationView,
    ctx: &egui::Context,
    shown: egui::Rect,
    width: f32,
    side_by_side: bool,
) -> Vec<String> {
    let mut faults = Vec::new();
    let widest = ctx.viewport(|viewport| {
        viewport
            .prev_pass
            .widgets
            .layers()
            .flat_map(|(_, rects)| rects.iter().map(|w| w.rect.max.x))
            .fold(f32::NEG_INFINITY, f32::max)
    });
    if widest > shown.max.x + 0.5 {
        faults.push(format!(
            "at {width}: a widget reaches x = {widest}, past the panel's edge at {}",
            shown.max.x
        ));
    }
    // The fixture's pixels are shorter than `PIXEL_FIELD_TEXT`, so both
    // of a block's pixel fields are that text's width unless the line
    // squeezed one.
    for side in EndpointSide::BOTH {
        let (Some(x), Some(y)) = (
            panel.pixel_field_rect(side, PixelAxis::X),
            panel.pixel_field_rect(side, PixelAxis::Y),
        ) else {
            continue;
        };
        if (x.width() - y.width()).abs() > 0.5 {
            faults.push(format!(
                "at {width}: {side:?}'s pixel fields are {} and {} wide",
                x.width(),
                y.width()
            ));
        }
        let one_line = x.max.y > y.min.y && y.max.y > x.min.y;
        if one_line && (x.min.y - y.min.y).abs() > 0.1 {
            faults.push(format!(
                "at {width}: {side:?}'s pixel fields share a line at tops {} and {}",
                x.min.y, y.min.y
            ));
        }
    }
    let (Some(a), Some(b)) = (
        panel.block_rect(EndpointSide::A),
        panel.block_rect(EndpointSide::B),
    ) else {
        return faults;
    };
    let beside = a.max.x <= b.min.x && a.min.y == b.min.y;
    let stacked = a.max.y <= b.min.y;
    if side_by_side && !beside {
        faults.push(format!("at {width}: {a:?} and {b:?} are not side by side"));
    }
    if !side_by_side && !stacked {
        faults.push(format!("at {width}: {a:?} and {b:?} are not stacked"));
    }
    faults
}

/// A stored measurement, read only, and the panel with nothing selected:
/// the header, the blocks and the list of measurements fit at every width.
#[test]
fn the_read_only_panel_fits_every_width() {
    let (mut state, id) = long_named_state();
    let faults = layout_faults(&state);
    assert!(faults.is_empty(), "with nothing selected: {faults:#?}");
    state.select_measurement(MeasurementRef::distance(id, 1));
    let faults = layout_faults(&state);
    assert!(faults.is_empty(), "{faults:#?}");
}

/// An item with both endpoints placed: the toolbar, the header's fields and
/// the blocks' image drop-downs and pixel fields fit at every width.
#[test]
fn the_edited_panel_fits_every_width() {
    let (mut state, id) = long_named_state();
    state
        .put_measurement_on_bench(MeasurementRef::distance(id, 1))
        .unwrap();
    let faults = layout_faults(&state);
    assert!(faults.is_empty(), "{faults:#?}");
}

/// A new item with endpoint B not placed, whose bench label names the long
/// image name: B's block with its instruction fits at every width.
#[test]
fn an_unplaced_endpoint_fits_every_width() {
    let (mut state, id) = long_named_state();
    state
        .start_measurement(ImageRef::new(id, 0), [100.0, 50.0])
        .unwrap();
    let faults = layout_faults(&state);
    assert!(faults.is_empty(), "{faults:#?}");
}

/// An edge whose label and image names are long, stored and on the bench as
/// an item with a long label there, and its link in the empty state: nothing
/// is wider than the panel at any width.
#[test]
fn an_edge_fits_every_width() {
    use crate::annotations::AnnotationRef;
    let mut recon = crate::measurements::fixture::measured_reconstruction(Some("m"));
    let mut rows = crate::annotations::fixture::edges_in_three_images();
    rows[0].label = "ridge_of_the_roof".repeat(40);
    recon.image_set.annotations.edge = Some(sfmtool_core::EdgeAnnotationsData::from_rows(&rows));
    let (mut state, id) = long_named(recon);
    let faults = layout_faults(&state);
    assert!(faults.is_empty(), "with nothing selected: {faults:#?}");
    state.select_annotation(AnnotationRef::edge(id, 0));
    let faults = layout_faults(&state);
    assert!(faults.is_empty(), "stored: {faults:#?}");
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    state
        .rename_bench_item(id, "edge #0", &"a long name of my own ".repeat(8))
        .unwrap();
    assert!(state.focused_annotation_label(id).is_some());
    let faults = layout_faults(&state);
    assert!(faults.is_empty(), "on the bench: {faults:#?}");
}

/// The first frame at a new width is laid out for that width: from 900
/// points to each width where the blocks stack, and from 200 points to each
/// where they sit side by side, read only and edited, nothing reaches past
/// the panel's edge on that frame and the blocks are already as that width
/// says, as on every frame of a splitter drag.
#[test]
fn the_first_frame_at_a_new_width_fits_it() {
    let (mut state, id) = long_named_state();
    state.select_measurement(MeasurementRef::distance(id, 1));
    for editing in [false, true] {
        if editing {
            state
                .put_measurement_on_bench(MeasurementRef::distance(id, 1))
                .unwrap();
        }
        for (width, side_by_side) in WIDTHS {
            let from = if side_by_side { 200.0 } else { 900.0 };
            let mut panel = AnnotationView::new();
            let ctx = egui::Context::default();
            for _ in 0..2 {
                dock_frame(&mut panel, &ctx, &state, from);
            }
            let shown = dock_frame(&mut panel, &ctx, &state, width);
            let faults = frame_faults(&panel, &ctx, shown, width, side_by_side);
            assert!(
                faults.is_empty(),
                "editing {editing}, from {from}: {faults:#?}"
            );
        }
    }
}
