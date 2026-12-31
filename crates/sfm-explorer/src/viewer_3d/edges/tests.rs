// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Headless frames of the 3D view drawing the edge of [`cliff_state`]: which
//! vertices, lines, arrows and surfaces are drawn with which option, what a
//! hover and a click ask for, the off-screen indicator, and when the layer is
//! built. The view is the measurements' tests' own: from ten units back along
//! `+Y`, `+X` to the right and `+Z` up.

use eframe::egui;
use nalgebra::Point3;

use crate::annotations::edge::fixture::cliff_state;
use crate::annotations::edge::world_vertices;
use crate::annotations::EdgeRef;
use crate::click::Click;
use crate::measurement_marks::{MeasurementGesture, VertexTarget};
use crate::scene::{ImageRef, ReconId};
use crate::scene_renderer::{pack_rgba8, OverlayInstance};
use crate::state::AppState;
use crate::viewer_3d::measurements::tests::{click, eye, frame, looking_from, projected};

use super::super::Viewer3D;
use super::{encoded_rgba, instances, EdgeLayer, HALO};

/// Away from everything drawn.
const CORNER: egui::Pos2 = egui::pos2(5.0, 5.0);

/// How many of the instances are of `kind`, halos left out.
fn count(layer: &EdgeLayer, kind: u32) -> usize {
    let halo = pack_rgba8(encoded_rgba(HALO));
    let is_drawn = |i: &&OverlayInstance| i.kind == kind && i.color != halo;
    instances(layer).iter().filter(is_drawn).count()
}

/// The layer of `state` with the two options as given.
fn layer(state: &AppState, show_all: bool, annotated: bool) -> EdgeLayer {
    EdgeLayer::build(state, show_all, annotated)
}

fn selected_cliff() -> (AppState, ReconId, EdgeRef) {
    let (mut state, id) = cliff_state();
    let edge = EdgeRef::new(id, 0);
    state.select_annotation(edge);
    (state, id, edge)
}

/// The cliff's vertex 2 has no position: it is not drawn, and the line is
/// broken there, so of four vertices three marks and one line are drawn. Each
/// has an arrow with two barbs, and the four flagged sides with a patch a
/// surface. With *Edge vertex annotations* off, only the marks and the line.
#[test]
fn an_edge_is_broken_at_a_vertex_with_no_position() {
    let (state, ..) = selected_cliff();
    let annotated = layer(&state, false, true);
    let drawn: Vec<usize> = annotated.drawn[0]
        .vertices
        .iter()
        .map(|v| v.index)
        .collect();
    assert_eq!(drawn, [0, 1, 3]);
    let counts = |layer: &EdgeLayer| {
        [
            OverlayInstance::RING,
            OverlayInstance::DISC,
            OverlayInstance::SEGMENT,
            OverlayInstance::BARB,
            OverlayInstance::PARALLELOGRAM,
        ]
        .map(|kind| count(layer, kind))
    };
    // The line and three arrows' shafts are the segments.
    assert_eq!(counts(&annotated), [3, 3, 4, 6, 4]);
    assert_eq!(counts(&layer(&state, false, false)), [3, 3, 1, 0, 0]);
}

/// Every surface comes before every halo and stroke, so no surface tints a
/// line, and each is translucent.
#[test]
fn the_surfaces_are_drawn_under_the_lines() {
    let (state, ..) = selected_cliff();
    let drawn = instances(&layer(&state, false, true));
    let surfaces = drawn
        .iter()
        .take_while(|i| i.kind == OverlayInstance::PARALLELOGRAM);
    assert_eq!(surfaces.clone().count(), 4);
    for surface in surfaces {
        let alpha = surface.color >> 24;
        assert!((40..200).contains(&alpha), "alpha {alpha}");
    }
    let rest = &drawn[4..];
    assert!(rest
        .iter()
        .all(|i| i.kind != OverlayInstance::PARALLELOGRAM));
}

/// *Show all edges* off draws the selected edge and the focused item alone,
/// and a hidden reconstruction draws its item alone, as for a measurement.
#[test]
fn the_selected_edge_and_the_item_are_drawn_whatever_the_option_says() {
    let (mut state, id) = cliff_state();
    let drawn = |state: &AppState, show_all: bool| -> Vec<Option<EdgeRef>> {
        let layer = layer(state, show_all, true);
        layer.drawn.iter().map(|d| d.stored).collect()
    };
    let edge = EdgeRef::new(id, 0);
    assert_eq!(drawn(&state, false), []);
    assert_eq!(drawn(&state, true), [Some(edge)]);
    let put = state.put_annotation_on_bench(edge).unwrap();
    assert_eq!(drawn(&state, true), [Some(edge), None], "the item on top");
    assert_eq!(drawn(&state, false).last(), Some(&None));
    state.scene[0].visible = false;
    assert_eq!(drawn(&state, true), [None]);
    let hover = &layer(&state, true, true).drawn[0].hover;
    assert_eq!(
        *hover,
        format!("{}  cliff  4 vertices in 1 image", put.label)
    );
}

/// A mark names its vertex by its index in the edge, which is not its place
/// among the drawn ones, and a line names the edge alone; a double-click looks
/// through the vertex. Hovering either shows the row's text. Where the line is
/// broken nothing takes the press, and it is the viewport's.
#[test]
fn a_click_on_an_edge_s_mark_or_line_is_the_edge_s() {
    let (mut state, id, edge) = selected_cliff();
    let (mut viewer, ctx) = looking_from(&mut state, eye(), CORNER);
    let rect = frame(&mut viewer, &ctx, &mut state, Vec::new(), CORNER).rect;
    let at: Vec<egui::Pos2> = world_vertices(&state.scene, edge)
        .into_iter()
        .map(|p| projected(&viewer, rect, p))
        .collect();
    let row = state.scene[0].recon().image_set.annotations.edge.as_ref();
    let pixel = row.unwrap().rows()[0].vertices[3].xy.map(f64::from);
    let vertex = VertexTarget {
        index: 3,
        image: ImageRef::new(id, 0),
        pixel,
        tip: false,
    };

    click(&mut viewer, &ctx, &mut state, at[2], 1);
    assert_eq!(
        viewer.measurement_gesture.take(),
        Some(MeasurementGesture::SelectVertex(
            Some(edge),
            vertex,
            Click::Select
        ))
    );
    assert_eq!(viewer.pending_click, None, "no pick under the mark");
    let middle = at[0].lerp(at[1], 0.5);
    click(&mut viewer, &ctx, &mut state, middle, 1);
    assert_eq!(
        viewer.measurement_gesture.take(),
        Some(MeasurementGesture::SelectEdge(edge, Click::Select))
    );
    click(&mut viewer, &ctx, &mut state, at[2], 2);
    assert_eq!(
        viewer.measurement_gesture.take(),
        Some(MeasurementGesture::LookThroughVertex(Some(edge), vertex))
    );

    let gap = at[0].lerp(at[2], 0.5);
    for (pos, over) in [(at[2], true), (middle, true), (gap, false)] {
        let moved = vec![egui::Event::PointerMoved(pos)];
        frame(&mut viewer, &ctx, &mut state, moved, pos);
        let shown = frame(&mut viewer, &ctx, &mut state, Vec::new(), pos);
        let text = "Edge #0  cliff  4 vertices in 1 image".to_string();
        assert_eq!(shown.texts.contains(&text), over, "{:?}", shown.texts);
        assert_eq!(shown.cursor == egui::CursorIcon::PointingHand, over);
    }
    click(&mut viewer, &ctx, &mut state, gap, 1);
    assert_eq!(viewer.measurement_gesture, None);
    assert!(viewer.pending_click.is_some(), "a click in the gap picks");
}

/// With the selected edge out of view the indicator names it, and a click on
/// it frames every vertex that has a position.
#[test]
fn a_click_on_the_indicator_frames_the_edge() {
    let (mut state, _, edge) = selected_cliff();
    let far = Point3::new(-40.0, -10.0, 0.0);
    let (mut viewer, ctx) = looking_from(&mut state, far, CORNER);
    let shown = frame(&mut viewer, &ctx, &mut state, Vec::new(), CORNER);
    let title = "Edge #0".to_string();
    assert!(shown.texts.contains(&title), "{:?}", shown.texts);
    let mut screen = None;
    crate::test_support::run_frame_headless(&ctx, egui::RawInput::default(), |ui| {
        screen = Some(viewer.measurement_screen(ui.painter(), shown.rect));
    });
    let indicator = screen.unwrap().indicator.expect("off screen");
    let on_it = indicator.tip - indicator.direction * 6.0;
    click(&mut viewer, &ctx, &mut state, on_it, 1);
    viewer.finish_transition();
    let vertices = world_vertices(&state.scene, edge);
    assert_eq!(vertices.len(), 3);
    for p in vertices {
        let at = projected(&viewer, shown.rect, p);
        assert!(shown.rect.contains(at), "{p:?} at {at:?}");
    }
    let shown = frame(&mut viewer, &ctx, &mut state, Vec::new(), CORNER);
    assert!(!shown.texts.contains(&title), "the indicator is gone");
}

/// A frame that changes only the camera builds nothing and hands nothing
/// over. Each change to what the edges are drawn from builds them once.
#[test]
fn the_layer_is_built_when_its_key_changes_and_not_for_the_camera() {
    let (mut state, id, edge) = selected_cliff();
    let (mut viewer, ctx) = looking_from(&mut state, eye(), CORNER);
    assert!(viewer.edges.take_upload().is_some());
    viewer.camera.orbit(40.0, 15.0);
    viewer.camera.fov = 0.3;
    frame(&mut viewer, &ctx, &mut state, Vec::new(), CORNER);
    assert_eq!(viewer.edges.take_upload(), None, "the camera alone");

    let changed = |viewer: &mut Viewer3D, state: &mut AppState, what: &str| {
        frame(viewer, &ctx, state, Vec::new(), CORNER);
        let built = viewer.edges.take_upload();
        assert_eq!(built, Some(instances(viewer.edges.layer())), "{what}");
        frame(viewer, &ctx, state, Vec::new(), CORNER);
        assert_eq!(viewer.edges.take_upload(), None, "{what}, a frame later");
    };
    state.show_all_edges = true;
    changed(&mut viewer, &mut state, "show all toggled");
    state.show_edge_vertex_annotations = false;
    changed(&mut viewer, &mut state, "vertex annotations toggled");
    state.select_vertex(edge, 1);
    changed(&mut viewer, &mut state, "a vertex selected");
    let put = state.put_annotation_on_bench(edge).unwrap();
    changed(&mut viewer, &mut state, "the item focused");
    state
        .set_bench_annotation_label(id, &put.label, "gutter")
        .unwrap();
    changed(&mut viewer, &mut state, "a step on the item");
    state.scene[0].history.transform_mut().scale = 2.0;
    changed(&mut viewer, &mut state, "the display transform changed");
    state.scene[0].tint = crate::scene::NodeTint::Tint(&crate::scene::TINT_PALETTE[0]);
    changed(&mut viewer, &mut state, "the node tinted");
    state.scene[0].visible = false;
    changed(&mut viewer, &mut state, "the node hidden");

    viewer.edges.clear();
    assert_eq!(viewer.edges.take_upload(), Some(Vec::new()));
}

/// Positions, arrows and surfaces are put through the node's display
/// transform.
#[test]
fn an_edge_is_drawn_through_the_display_transform() {
    let (mut state, ..) = selected_cliff();
    let plain = layer(&state, false, true).drawn[0].vertices[0].clone();
    state.scene[0].history.transform_mut().scale = 2.0;
    state.scene[0].history.transform_mut().translation = nalgebra::Vector3::new(0.5, 0.0, 1.0);
    let moved = layer(&state, false, true).drawn[0].vertices[0].clone();
    let world = |p: Point3<f64>| Point3::new(2.0 * p.x + 0.5, 2.0 * p.y, 2.0 * p.z + 1.0);
    let close = |a: Point3<f64>, b: Point3<f64>| (a - b).norm() < 1e-9;
    assert!(close(moved.position, world(plain.position)));
    let (arrow, was) = (moved.shape.arrow.unwrap(), plain.shape.arrow.unwrap());
    assert!(close(arrow[1], world(was[1])));
    let (side, was) = (moved.shape.sides[0].unwrap(), plain.shape.sides[0].unwrap());
    assert!((side.out - was.out * 2.0).norm() < 1e-9);
}
