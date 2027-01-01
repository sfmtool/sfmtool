// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Headless frames of Image Detail drawing stored edges and an edge item over
//! image 0 of the measured fixture ([`crate::annotations::distance::fixture`]): the
//! marks and lines, the arrows and ticks at explicit positions, what the two
//! options draw, the presses, the hover, and when the layer is built.
//!
//! The panel is 900 x 700 and the photograph 640 x 480, so at zoom 1 it is
//! fitted at 1.40625 panel points a pixel, its corner at (0, 12.5).

use eframe::egui::{self, pos2, Pos2};
use sfmtool_core::bench::EdgeSides;
use sfmtool_core::{EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex};

use super::super::measurements::tests::{
    click, drag, frame, gestures, placement, pyramid, settled,
};
use super::*;
use crate::annotations::distance::DistanceRef;
use crate::click::Click;
use crate::measurement_marks::MeasurementGesture;

mod handles;
mod projected;
mod signs;

fn vertex(image: u32, xy: [f32; 2], tangent_xy: [f32; 2], sides: (bool, bool)) -> EdgeVertex {
    EdgeVertex {
        image,
        xy,
        tangent_xy,
        surface_left: sides.0,
        surface_right: sides.1,
    }
}

/// The measured fixture storing three edges:
///
/// | # | Vertices |
/// |---|---|
/// | 0 `sill` | image 0 at (100, 100) and (200, 100), image 1 at (150, 150), image 0 at (300, 400) and (400, 400) |
/// | 1 `gutter` | image 0 at (500, 100) and (500, 300) |
/// | 2 `far` | image 1 at (50, 50) and (60, 60) |
pub(in crate::image_detail) fn state_with_edges() -> (AppState, ReconId) {
    let row = |label: &str, vertices| EdgeAnnotationRow {
        vertices,
        label: label.into(),
    };
    state_storing(&[
        row(
            "sill",
            vec![
                vertex(0, [100.0, 100.0], [1.0, 0.0], (false, true)),
                vertex(0, [200.0, 100.0], [0.0, 1.0], (true, false)),
                vertex(1, [150.0, 150.0], [1.0, 0.0], (true, true)),
                vertex(0, [300.0, 400.0], [0.6, 0.8], (true, true)),
                vertex(0, [400.0, 400.0], [1.0, 0.0], (true, false)),
            ],
        ),
        row(
            "gutter",
            vec![
                vertex(0, [500.0, 100.0], [0.0, 1.0], (true, false)),
                vertex(0, [500.0, 300.0], [0.0, 1.0], (true, false)),
            ],
        ),
        row(
            "far",
            vec![
                vertex(1, [50.0, 50.0], [1.0, 0.0], (true, false)),
                vertex(1, [60.0, 60.0], [1.0, 0.0], (true, false)),
            ],
        ),
    ])
}

fn state_storing(rows: &[EdgeAnnotationRow]) -> (AppState, ReconId) {
    let mut recon = crate::annotations::distance::fixture::measured_reconstruction(Some("m"));
    recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(rows));
    let mut state = AppState::new();
    let id = state.append_node(crate::scene::SceneNode::from_path(
        std::path::Path::new("edged.sfmr"),
        recon,
    ));
    (state, id)
}

/// What the layer draws in one frame at `at`, in its own colours: the lines
/// (arrow shafts and ticks among them), the arrow heads and the marks.
#[derive(Debug, Default)]
struct Painted {
    lines: Vec<[Pos2; 2]>,
    heads: Vec<Vec<Pos2>>,
    marks: Vec<Pos2>,
}

impl Painted {
    fn has_line(&self, a: Pos2, b: Pos2) -> bool {
        self.lines
            .iter()
            .any(|l| l[0].distance(a) < 1e-2 && l[1].distance(b) < 1e-2)
    }
}

fn painted(layer: &EdgeLayer, at: &Placement, vertex_annotations: bool) -> Painted {
    painted_under(layer, at, vertex_annotations, None)
}

/// [`painted`] while `press` is held.
fn painted_under(
    layer: &EdgeLayer,
    at: &Placement,
    vertex_annotations: bool,
    press: Option<&Press>,
) -> Painted {
    let ctx = egui::Context::default();
    let input = egui::RawInput {
        screen_rect: Some(at.panel_rect),
        ..Default::default()
    };
    let mut output = ctx.run_ui(input, |ui| {
        layer.draw(ui.painter(), at, vertex_annotations, press);
    });
    output.textures_delta.clear();
    let mut out = Painted::default();
    for clipped in output.shapes {
        match clipped.shape {
            egui::Shape::LineSegment { points, stroke } if stroke.color != HALO => {
                out.lines.push(points);
            }
            egui::Shape::Path(path) => out.heads.push(path.points),
            egui::Shape::Circle(circle) if circle.fill != Color32::TRANSPARENT => {
                out.marks.push(circle.center);
            }
            _ => {}
        }
    }
    out
}

/// The layer built from `state` and the fitted placement of image 0.
fn built(state: &AppState, show_all: bool) -> (EdgeLayer, Placement) {
    let layer = EdgeLayer::build(state, state.scene[0].id, show_all);
    (layer, placement(state, &super::super::ImageDetail::new()))
}

/// The drawn edges with a vertex in the image at `at`, as stored index (or
/// `None` for the item) and role, in draw order.
fn drawn_in(layer: &EdgeLayer, at: &Placement) -> Vec<(Option<usize>, Role)> {
    layer
        .in_image(at)
        .iter()
        .map(|e| &layer.drawn[e.drawn])
        .map(|d| (d.stored.map(EdgeRef::index), d.role))
        .collect()
}

/// A mark at each vertex in the image shown, and a line between two only
/// where they are consecutive in the edge: the sill's second and fourth
/// vertices, neighbours in image 0 with one in image 1 between them, have
/// none. In image 1 it is one mark and no line.
#[test]
fn a_line_joins_consecutive_vertices_in_the_image_shown() {
    let (mut state, id) = state_with_edges();
    state.select_annotation(EdgeRef::new(id, 0));
    let (layer, at) = built(&state, false);
    let drawn = painted(&layer, &at, false);
    let p = |x: f64, y: f64| at.to_panel([x, y]);
    assert_eq!(
        drawn.marks,
        vec![
            p(100.0, 100.0),
            p(200.0, 100.0),
            p(300.0, 400.0),
            p(400.0, 400.0)
        ]
    );
    assert_eq!(
        drawn.lines,
        vec![
            [p(100.0, 100.0), p(200.0, 100.0)],
            [p(300.0, 400.0), p(400.0, 400.0)]
        ]
    );
    let other = Placement {
        image: ImageRef::new(id, 1),
        ..at
    };
    let drawn = painted(&layer, &other, false);
    assert_eq!(drawn.marks, vec![p(150.0, 150.0)]);
    assert!(drawn.lines.is_empty(), "{:?}", drawn.lines);
}

/// The arrow points along the tangent and the tick is on the flagged side as
/// a driver sees it: heading right in the image, the right is down; heading
/// down, the left is toward greater `x`. At zoom 2 under a pan of (300, 250)
/// the photograph's corner is at (-150, -75), 2.8125 points a pixel, so the
/// sill's first two vertices are at (131.25, 206.25) and (412.5, 206.25), and
/// the arrows and ticks keep the lengths they have at zoom 1.
#[test]
fn ticks_are_on_a_drivers_side_under_zoom_and_pan() {
    let (mut state, id) = state_with_edges();
    state.select_annotation(EdgeRef::new(id, 0));
    let (layer, fitted) = built(&state, false);
    let mut detail = super::super::ImageDetail::new();
    detail.zoom = 2.0;
    detail.pan = egui::vec2(300.0, 250.0);
    let moved = placement(&state, &detail);
    let cases = [
        (fitted, pos2(140.625, 153.125), pos2(281.25, 153.125)),
        (moved, pos2(131.25, 206.25), pos2(412.5, 206.25)),
    ];
    for (at, first, second) in cases {
        let drawn = painted(&layer, &at, true);
        assert!(
            drawn.marks[0].distance(first) < 1e-2 && drawn.marks[1].distance(second) < 1e-2,
            "{:?}",
            drawn.marks
        );
        // The first vertex: tangent (1, 0), a surface on the right alone.
        assert!(drawn.heads[0][0].distance(first + egui::vec2(26.0, 0.0)) < 1e-2);
        let below = [first + egui::vec2(0.0, 5.0), first + egui::vec2(0.0, 15.0)];
        let above = [first - egui::vec2(0.0, 5.0), first - egui::vec2(0.0, 15.0)];
        assert!(drawn.has_line(below[0], below[1]), "{drawn:?}");
        assert!(!drawn.has_line(above[0], above[1]), "{drawn:?}");
        // The second: tangent (0, 1), a surface on the left alone.
        assert!(drawn.heads[1][0].distance(second + egui::vec2(0.0, 26.0)) < 1e-2);
        let toward = [
            second + egui::vec2(5.0, 0.0),
            second + egui::vec2(15.0, 0.0),
        ];
        let away = [
            second - egui::vec2(5.0, 0.0),
            second - egui::vec2(15.0, 0.0),
        ];
        assert!(drawn.has_line(toward[0], toward[1]), "{drawn:?}");
        assert!(!drawn.has_line(away[0], away[1]), "{drawn:?}");
    }
    // A slanted tangent with both sides flagged: a tick each way, at right
    // angles to it.
    let slanted = &layer.in_image(&fitted)[0].vertices[2];
    let shapes = VertexShapes::of(slanted, Pos2::ZERO, MARK_RADIUS).unwrap();
    assert!(shapes.head[0].distance(pos2(15.6, 20.8)) < 1e-3);
    assert!(shapes.right.unwrap()[1].distance(pos2(-12.0, 9.0)) < 1e-3);
    assert!(shapes.left.unwrap()[1].distance(pos2(12.0, -9.0)) < 1e-3);
}

/// The panel passes *Edge vertex annotations* on: off, a frame has no arrow
/// head, and the marks and lines stay.
#[test]
fn edge_vertex_annotations_hides_the_arrows_and_ticks_alone() {
    let (mut state, id) = state_with_edges();
    state.select_annotation(EdgeRef::new(id, 1));
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    let color = Color32::from_rgb(STORED_RGB[0], STORED_RGB[1], STORED_RGB[2]);
    let mut counts = |state: &AppState| {
        let shapes = frame(&mut detail, &ctx, state, &photograph, Vec::new()).shapes;
        let lines = shapes
            .iter()
            .filter(
                |s| matches!(s, egui::Shape::LineSegment { stroke, .. } if stroke.color == color),
            )
            .count();
        let heads = shapes
            .iter()
            .filter(|s| matches!(s, egui::Shape::Path(p) if p.fill == color))
            .count();
        let marks = shapes
            .iter()
            .filter(|s| matches!(s, egui::Shape::Circle(c) if c.fill == color))
            .count();
        (lines, heads, marks)
    };
    // One line of the edge, and at each of two vertices a shaft and a tick.
    assert_eq!(counts(&state), (5, 2, 2));
    state.feature_display.show_edge_vertex_annotations = false;
    assert_eq!(counts(&state), (1, 0, 2));
}

/// With the option off only the selected edge is drawn, and with it on every
/// stored edge with a vertex in the image, the selected one last and wider,
/// the others dimmer; a selected edge with no vertex in the image draws
/// nothing there. A hidden node's stored edges are not drawn, while the
/// focused item is, over the stored row it came from, as with the
/// measurements.
#[test]
fn show_all_edges_draws_the_stored_edges_of_a_visible_node() {
    let (mut state, id) = state_with_edges();
    let (layer, at) = built(&state, false);
    assert_eq!(drawn_in(&layer, &at), vec![]);
    let (layer, _) = built(&state, true);
    assert_eq!(
        drawn_in(&layer, &at),
        vec![(Some(0), Role::Other), (Some(1), Role::Other)]
    );
    state.select_annotation(EdgeRef::new(id, 2));
    assert_eq!(drawn_in(&built(&state, false).0, &at), vec![]);

    let edge = EdgeRef::new(id, 0);
    state.select_annotation(edge);
    assert_eq!(
        drawn_in(&built(&state, false).0, &at),
        vec![(Some(0), Role::Selected)]
    );
    let (layer, _) = built(&state, true);
    assert_eq!(
        drawn_in(&layer, &at),
        vec![(Some(1), Role::Other), (Some(0), Role::Selected)]
    );
    let of = |index: usize| {
        let edge = Some(EdgeRef::new(id, index));
        layer.drawn.iter().find(|d| d.stored == edge).unwrap()
    };
    assert_eq!((of(0).width, of(1).width), (3.5, 2.0));
    assert!(of(1).color.a() < of(0).color.a());

    state.put_annotation_on_bench(edge).unwrap();
    assert_eq!(
        drawn_in(&built(&state, true).0, &at),
        vec![
            (Some(1), Role::Other),
            (Some(0), Role::Selected),
            (None, Role::Item)
        ]
    );
    state.scene[0].visible = false;
    assert_eq!(
        drawn_in(&built(&state, true).0, &at),
        vec![(None, Role::Item)]
    );
}

/// A press on a stored edge is the edge's (G7): a click on its mark asks to
/// select that vertex and one on its line to select the edge, each leaving the
/// points alone, a Ctrl-click carries its click, a double-click on a mark asks
/// to look through that vertex's image and one on a line does not, and a drag
/// from it pans nothing.
#[test]
fn a_stored_edge_takes_its_press() {
    let (mut state, id) = state_with_edges();
    let edge = EdgeRef::new(id, 1);
    state.feature_display.show_all_edges = true;
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    let at = placement(&state, &detail);
    let mark = at.to_panel([500.0, 100.0]);
    let line = at.to_panel([500.0, 200.0]);
    let vertex = VertexTarget {
        index: 0,
        image: at.image,
        pixel: [500.0, 100.0],
        tip: false,
        projected: false,
    };
    for (pos, times, want) in [
        (
            mark,
            1,
            MeasurementGesture::SelectVertex(Some(edge), vertex, Click::Select),
        ),
        (line, 1, MeasurementGesture::SelectEdge(edge, Click::Select)),
        (line, 2, MeasurementGesture::SelectEdge(edge, Click::Select)),
        (
            mark,
            2,
            MeasurementGesture::LookThroughVertex(Some(edge), vertex),
        ),
    ] {
        let responses = click(&mut detail, &ctx, &state, &photograph, pos, times);
        assert!(responses
            .iter()
            .all(|r| r.select_point.is_none() && !r.clear_point));
        assert_eq!(gestures(responses).last(), Some(&want), "{pos:?} x{times}");
        assert_eq!(detail.zoom, 1.0, "a double-click zoomed");
    }
    let target = detail.edges.layer().mark_target(&at, mark).unwrap();
    assert_eq!(
        measurement_marks::click_gesture(&target, true, Click::Toggle),
        Some(MeasurementGesture::SelectVertex(
            Some(edge),
            vertex,
            Click::Toggle
        ))
    );
    let responses = drag(
        &mut detail,
        &ctx,
        &state,
        &photograph,
        mark,
        egui::vec2(42.0, 21.0),
    );
    assert_eq!(gestures(responses), vec![]);
    assert_eq!(detail.pan, egui::Vec2::ZERO, "the photograph panned");

    // The hover text is the edge's row text, with the pointing hand.
    let moved = vec![egui::Event::PointerMoved(line)];
    frame(&mut detail, &ctx, &state, &photograph, moved);
    let hovered = frame(&mut detail, &ctx, &state, &photograph, Vec::new());
    let rows = edge::edge_rows(state.scene[0].edited().annotations());
    let text = edge::row_text(edge, &rows[1]);
    assert!(hovered.texts.contains(&text), "{:?}", hovered.texts);
    assert_eq!(hovered.cursor, egui::CursorIcon::PointingHand);
}

/// The pixel of the feature measurement 0's endpoint A is on.
fn on_feature() -> [f32; 2] {
    let measured = crate::annotations::distance::fixture::measured_reconstruction(Some("m"));
    let distance = measured.image_set.annotations.distance.as_ref().unwrap();
    [
        distance.endpoints_xy[[0, 0, 0]],
        distance.endpoints_xy[[0, 0, 1]],
    ]
}

/// The pixel of the item's second vertex, with no feature near it.
const ON_NOTHING: [f32; 2] = [600.0, 30.0];

/// Two stored edges whose vertices in image 0 are at the same places, one on a
/// tracked feature and one on nothing, with *Show all edges* on. The first is
/// selected.
fn state_with_an_edge_under_another() -> (AppState, EdgeRef, EdgeRef) {
    let row = |label: &str| EdgeAnnotationRow {
        vertices: vec![
            vertex(0, on_feature(), [1.0, 0.0], (true, false)),
            vertex(0, ON_NOTHING, [1.0, 0.0], (true, false)),
        ],
        label: label.into(),
    };
    let (mut state, id) = state_storing(&[row("sill"), row("under")]);
    state.feature_display.show_all_edges = true;
    let edge = EdgeRef::new(id, 0);
    state.select_annotation(edge);
    (state, edge, EdgeRef::new(id, 1))
}

/// `count` clicks on `pixel` of image 0 in a fresh panel on `state`: the
/// gestures and the points asked for, and the zoom after them.
fn clicks_at(
    state: &AppState,
    pixel: [f32; 2],
    count: usize,
) -> (Vec<MeasurementGesture>, PointsAsked, f32) {
    let photograph = pyramid();
    let (mut detail, ctx) = settled(state, &photograph);
    let pos = placement(state, &detail).to_panel(pixel.map(f64::from));
    let responses = click(&mut detail, &ctx, state, &photograph, pos, count);
    let asked = PointsAsked {
        select: responses.iter().any(|r| r.select_point.is_some()),
        clear: responses.iter().any(|r| r.clear_point),
        edit_on_bench: detail.target_point.is_some(),
    };
    (gestures(responses), asked, detail.zoom)
}

/// What some clicks asked of the points.
#[derive(Debug, Default, PartialEq)]
struct PointsAsked {
    select: bool,
    clear: bool,
    edit_on_bench: bool,
}

/// The mark of the item's own vertex at `pixel` of image 0, the vertex on the
/// feature being the first.
fn items_mark(state: &AppState, pixel: [f32; 2]) -> VertexTarget {
    VertexTarget {
        index: usize::from(pixel == ON_NOTHING),
        image: ImageRef::new(state.scene[0].id, 0),
        pixel: pixel.map(f64::from),
        tip: false,
        projected: false,
    }
}

/// The look through the item's own vertex at `pixel` of image 0.
fn look_through_the_item(state: &AppState, pixel: [f32; 2]) -> MeasurementGesture {
    MeasurementGesture::LookThroughVertex(None, items_mark(state, pixel))
}

/// A double-click on the focused item's mark over a tracked feature looks
/// through the item's vertex and does not ask for *Edit on Bench* of the
/// feature's point, which the same double-click asks for with no edge drawn.
#[test]
fn a_double_click_on_the_items_mark_does_not_edit_the_feature_under_it() {
    let (mut state, edge, _) = state_with_an_edge_under_another();
    state.put_annotation_on_bench(edge).unwrap();
    let (gestures, asked, _) = clicks_at(&state, on_feature(), 2);
    assert_eq!(gestures, vec![look_through_the_item(&state, on_feature())]);
    assert_eq!(asked, PointsAsked::default());

    let (bare, _) = state_storing(&[]);
    let (_, asked, _) = clicks_at(&bare, on_feature(), 2);
    assert!(asked.edit_on_bench, "no tracked feature is under the mark");
}

/// A double-click on the focused item's mark over nothing looks through the
/// item's vertex and does not zoom the photograph, which the same double-click
/// does with no edge drawn. One on the item's line asks for nothing.
#[test]
fn a_double_click_on_the_items_mark_does_not_zoom() {
    let (mut state, edge, _) = state_with_an_edge_under_another();
    state.put_annotation_on_bench(edge).unwrap();
    let (gestures, _, zoom) = clicks_at(&state, ON_NOTHING, 2);
    assert_eq!(gestures, vec![look_through_the_item(&state, ON_NOTHING)]);
    assert_eq!(zoom, 1.0);
    let [a, b] = [on_feature(), ON_NOTHING];
    let on_line = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
    let line = clicks_at(&state, on_line, 2);
    assert_eq!(line, (vec![], PointsAsked::default(), 1.0));

    let (bare, _) = state_storing(&[]);
    assert!(clicks_at(&bare, ON_NOTHING, 2).2 > 1.0);
}

/// A click on the focused item's mark asks to select its vertex and one on its
/// line for nothing: not the other stored edge under it, nor the feature's
/// point, nor to clear the point. With
/// that other edge selected and nothing on the bench, the click is the edge's.
#[test]
fn a_click_on_the_item_does_not_select_the_edge_under_it() {
    let (mut state, edge, _) = state_with_an_edge_under_another();
    state.put_annotation_on_bench(edge).unwrap();
    let [a, b] = [on_feature(), ON_NOTHING];
    let on_line = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
    let mark =
        |pixel| MeasurementGesture::SelectVertex(None, items_mark(&state, pixel), Click::Select);
    for (pixel, want) in [(a, vec![mark(a)]), (b, vec![mark(b)]), (on_line, vec![])] {
        let (gestures, asked, _) = clicks_at(&state, pixel, 1);
        assert_eq!(gestures, want, "{pixel:?}");
        assert_eq!(asked, PointsAsked::default(), "{pixel:?}");
    }

    let (mut state, _, under) = state_with_an_edge_under_another();
    state.select_annotation(under);
    let on_mark = clicks_at(&state, a, 1).0;
    assert!(
        matches!(on_mark[..], [MeasurementGesture::SelectVertex(Some(e), _, Click::Select)] if e == under),
        "{on_mark:?}"
    );
    assert_eq!(
        clicks_at(&state, on_line, 1).0,
        vec![MeasurementGesture::SelectEdge(under, Click::Select)]
    );
}

/// Another stored edge's mark under the focused item's line is taken before the
/// line, as a mark is before any line; beside the mark the line is taken.
#[test]
fn another_edges_mark_is_taken_before_the_items_line() {
    let row = |vertices: &[[f32; 2]]| EdgeAnnotationRow {
        vertices: vertices
            .iter()
            .map(|&xy| vertex(0, xy, [1.0, 0.0], (true, false)))
            .collect(),
        label: String::new(),
    };
    let (mut state, id) = state_storing(&[
        row(&[[100.0, 30.0], [500.0, 30.0]]),
        row(&[[300.0, 30.0], [300.0, 200.0]]),
    ]);
    state.feature_display.show_all_edges = true;
    state.put_annotation_on_bench(EdgeRef::new(id, 0)).unwrap();
    let on_mark = clicks_at(&state, [300.0, 30.0], 1).0;
    let other = EdgeRef::new(id, 1);
    assert!(
        matches!(on_mark[..], [MeasurementGesture::SelectVertex(Some(e), v, Click::Select)] if e == other && v.index == 0),
        "{on_mark:?}"
    );
    assert_eq!(clicks_at(&state, [250.0, 30.0], 1).0, vec![]);
}

/// A double-click on the focused item's mark over another stored edge's mark
/// looks through the item's vertex, naming no stored edge to select. With the
/// other edge on top it names that edge.
#[test]
fn a_double_click_on_the_items_mark_does_not_look_through_the_edge_under_it() {
    let (mut state, edge, _) = state_with_an_edge_under_another();
    state.put_annotation_on_bench(edge).unwrap();
    for pixel in [on_feature(), ON_NOTHING] {
        let (gestures, _, _) = clicks_at(&state, pixel, 2);
        assert_eq!(gestures, vec![look_through_the_item(&state, pixel)]);
    }

    let (mut state, _, under) = state_with_an_edge_under_another();
    state.select_annotation(under);
    let (gestures, _, _) = clicks_at(&state, ON_NOTHING, 2);
    assert!(
        matches!(gestures[..], [MeasurementGesture::LookThroughVertex(Some(e), ..)] if e == under),
        "{gestures:?}"
    );
}

/// The rest of what the focused item's mark does: a Ctrl-click, single or
/// double, asks for the vertex's Ctrl-click, a hover shows the item's text
/// with the open hand of a handle, and a right-click opens the photograph's
/// menu at that pixel and selects nothing (G3).
#[test]
fn the_items_mark_is_a_handle_and_leaves_a_right_click_to_the_photograph() {
    let (mut state, edge, _) = state_with_an_edge_under_another();
    state.put_annotation_on_bench(edge).unwrap();
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    let at = placement(&state, &detail);
    let mark = at.to_panel(on_feature().map(f64::from));
    let target = detail.edges.layer().mark_target(&at, mark).unwrap();
    for double in [false, true] {
        assert_eq!(
            measurement_marks::click_gesture(&target, double, Click::Toggle),
            Some(MeasurementGesture::SelectVertex(
                None,
                items_mark(&state, on_feature()),
                Click::Toggle
            ))
        );
    }

    let moved = vec![egui::Event::PointerMoved(mark)];
    frame(&mut detail, &ctx, &state, &photograph, moved);
    let hovered = frame(&mut detail, &ctx, &state, &photograph, Vec::new());
    let text = "edge #0  sill  2 vertices in 1 image".to_string();
    assert!(hovered.texts.contains(&text), "{:?}", hovered.texts);
    assert_eq!(hovered.cursor, egui::CursorIcon::Grab);

    let secondary = |pressed| egui::Event::PointerButton {
        pos: mark,
        button: egui::PointerButton::Secondary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    let events = vec![secondary(true), secondary(false)];
    let opened = frame(&mut detail, &ctx, &state, &photograph, events).response;
    let [x, y] = opened.context_menu_pixel.expect("the menu opened");
    let [want_x, want_y] = on_feature();
    assert!(
        (x - want_x).abs() < 0.01 && (y - want_y).abs() < 0.01,
        "at ({x}, {y})"
    );
    assert_eq!(opened.select_point, None);
    assert_eq!(opened.measurement_gesture, None);
}

/// Marks are tried before lines whichever of the two kinds they belong to,
/// and a measurement before an edge.
#[test]
fn a_mark_is_tried_before_a_line_of_either_kind() {
    let measured = crate::annotations::distance::fixture::measured_reconstruction(Some("m"));
    let distance = measured.image_set.annotations.distance.as_ref().unwrap();
    let end = |side: usize| {
        [
            distance.endpoints_xy[[0, side, 0]],
            distance.endpoints_xy[[0, side, 1]],
        ]
    };
    let (a, b) = (end(0), end(1));
    let middle = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
    // One vertex on the measurement's A and one on the middle of its line.
    let (mut state, id) = state_storing(&[EdgeAnnotationRow {
        vertices: vec![
            vertex(0, a, [1.0, 0.0], (true, false)),
            vertex(0, middle, [1.0, 0.0], (true, false)),
        ],
        label: "sill".into(),
    }]);
    state.select_annotation(DistanceRef::new(id, 0));
    state.feature_display.show_all_edges = true;
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    let at = placement(&state, &detail);
    let mut first = |pixel: [f32; 2]| {
        let pos = at.to_panel(pixel.map(f64::from));
        gestures(click(&mut detail, &ctx, &state, &photograph, pos, 1)).remove(0)
    };
    assert!(matches!(first(a), MeasurementGesture::SelectEndpoint(..)));
    assert!(matches!(
        first(middle),
        MeasurementGesture::SelectVertex(..)
    ));
    // A quarter of the way along, both lines and no mark.
    let quarter = [a[0] * 0.5 + middle[0] * 0.5, a[1] * 0.5 + middle[1] * 0.5];
    assert!(matches!(first(quarter), MeasurementGesture::Select(..)));
}

/// A pan, a zoom or another image builds nothing; each thing the layer reads
/// builds it again.
#[test]
fn the_layer_is_built_only_when_what_it_reads_changes() {
    let (mut state, id) = state_with_edges();
    let mut cache = EdgeLayerCache::default();
    let mut updated = |state: &AppState, show_all: bool, builds: usize, what: &str| {
        cache.update(state, id, show_all);
        cache.update(state, id, show_all);
        assert_eq!(cache.builds, builds, "{what}");
        assert_eq!(*cache.layer(), EdgeLayer::build(state, id, show_all));
    };
    updated(&state, false, 1, "the first build");
    updated(&state, true, 2, "the option");
    state.select_image(Some(ImageRef::new(id, 1)));
    updated(&state, true, 2, "another image");
    let edge = EdgeRef::new(id, 0);
    state.select_annotation(edge);
    updated(&state, true, 3, "the selection");
    state.set_annotation_auto_commit(false);
    state.put_annotation_on_bench(edge).unwrap();
    updated(&state, true, 4, "the focused item");
    let step = crate::bench::annotation::EdgeStep::SetSides(EdgeSides {
        left: true,
        right: true,
    });
    state.step_bench_edge(id, "edge #0", &step).unwrap();
    updated(&state, true, 5, "a step on the item");
    state.commit_bench_annotation(id, "edge #0").unwrap();
    updated(&state, true, 6, "the commit");
    state.click_item_vertex(id, 1, Click::Select);
    updated(&state, true, 6, "the selected vertex");
    state.undo(id).unwrap();
    updated(&state, true, 7, "an undo");
    state.redo(id).unwrap();
    updated(&state, true, 8, "a redo");
    state.rename_bench_item(id, "edge #0", "renamed").unwrap();
    updated(&state, true, 9, "the item's label on the bench");
    state.scene[0].tint = crate::scene::NodeTint::Tint(&crate::scene::TINT_PALETTE[1]);
    updated(&state, true, 10, "the tint");
    state.delete_image(ImageRef::new(id, 1)).unwrap();
    updated(&state, true, 11, "an image deleted");
    state.scene[0].visible = false;
    updated(&state, true, 12, "the eye");
}

/// Degenerate vertices draw what can be drawn and take a press without a
/// panic: a pixel that is not finite has no mark and ends the lines on each
/// side of it, a tangent of no length has no arrow, coincident vertices have
/// a line of no length, and an image the reconstruction lacks draws nothing
/// in any other.
#[test]
fn degenerate_vertices_do_not_panic() {
    let (state, id) = state_with_edges();
    let (_, at) = built(&state, false);
    let mut layer = EdgeLayer::default();
    let v = |index: usize, pixel: [f64; 2], tangent: [f32; 2]| DrawnVertex {
        index,
        pixel,
        tangent,
        left: true,
        right: true,
        elsewhere: [None; 2],
    };
    let along = [1.0, 0.0];
    layer.push(
        &[],
        DrawnEdge {
            stored: Some(EdgeRef::new(id, 0)),
            role: Role::Other,
            hover: String::new(),
            color: Color32::WHITE,
            width: LINE_WIDTH,
            vertices: Vec::new(),
        },
        [
            (0, v(0, [100.0, 100.0], [0.0, 0.0])),
            (0, v(1, [f64::NAN, 100.0], along)),
            (0, v(2, [200.0, 200.0], [f32::NAN, 0.0])),
            (0, v(3, [200.0, 200.0], along)),
            (99, v(4, [200.0, 200.0], along)),
            (0, v(5, [1e300, 1e300], along)),
        ]
        .into_iter(),
    );
    let drawn = painted(&layer, &at, true);
    let twice = at.to_panel([200.0, 200.0]);
    assert_eq!(drawn.marks, vec![at.to_panel([100.0, 100.0]), twice, twice]);
    assert_eq!(drawn.heads.len(), 1, "one tangent is a direction");
    // The line of no length, and the one arrow's shaft and two ticks.
    assert_eq!(drawn.lines.len(), 4, "{:?}", drawn.lines);
    assert_eq!(drawn.lines[0], [twice, twice]);
    assert!(layer.mark_target(&at, twice).is_some());
    assert!(layer.line_target(&at, twice).is_some());
}

/// An item of one vertex is one mark with its arrow and ticks, and nothing
/// outside the panel is drawn.
#[test]
fn a_one_vertex_item_is_one_mark_and_what_is_out_of_view_is_not_drawn() {
    let (mut state, id) = state_with_edges();
    let sides = EdgeSides {
        left: true,
        right: false,
    };
    state
        .start_edge(ImageRef::new(id, 0), [320.0, 240.0], [1.0, 0.0], sides)
        .unwrap();
    let (layer, at) = built(&state, false);
    let drawn = painted(&layer, &at, true);
    assert_eq!(drawn.marks, vec![pos2(450.0, 350.0)]);
    assert_eq!((drawn.heads.len(), drawn.lines.len()), (1, 2));
    assert!(layer.mark_target(&at, pos2(450.0, 350.0)).is_some());
    let away = Placement {
        image_rect: at.image_rect.translate(egui::vec2(2000.0, 0.0)),
        ..at
    };
    let drawn = painted(&layer, &away, true);
    assert_eq!((drawn.marks.len(), drawn.lines.len()), (0, 0));
}
