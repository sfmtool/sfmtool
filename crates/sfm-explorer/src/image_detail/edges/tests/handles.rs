// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The focused edge item's handles: a drag of a vertex's mark and of an
//! arrow's tip, drawn while it is held and made as one step, which of two
//! close handles a press takes, the selected vertex's mark, and *Remove
//! Vertex* in the menu.

use super::super::super::measurements::tests::{
    assert_a_gap_abandons_a_press, assert_a_new_image_abandons_a_press, circle_centres,
    drags_carried_on, frame_of, press, Frame,
};
use super::*;
use crate::image_detail::{BenchMenu, ImageDetail};

/// The handles' fixture: `sill` on the bench and focused, its first two
/// vertices at (100, 100) with the tangent (1, 0) and a surface on the right,
/// and at (200, 100) with (0, 1) and one on the left; Auto-Commit clear.
fn state_with_the_sill() -> (AppState, ReconId) {
    let (mut state, id) = state_with_edges();
    state.set_measurement_auto_commit(false);
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    (state, id)
}

/// An item with a vertex in image 0 at each of `vertices`, a pixel and a
/// tangent.
fn state_with_an_item(vertices: &[([f32; 2], [f32; 2])]) -> (AppState, ReconId) {
    let (mut state, id) = state_storing(&[EdgeAnnotationRow {
        vertices: vertices
            .iter()
            .map(|&(xy, tangent)| vertex(0, xy, tangent, (true, false)))
            .collect(),
        label: "item".into(),
    }]);
    state
        .put_annotation_on_bench(AnnotationRef::edge(id, 0))
        .unwrap();
    (state, id)
}

/// The item's vertex `index`.
fn held(state: &AppState, id: ReconId, index: usize) -> sfmtool_core::bench::EditableEdgeVertex {
    let label = state.focused_annotation_label(id).unwrap();
    state
        .bench_annotation(id, label)
        .unwrap()
        .as_edge()
        .unwrap()
        .vertices[index]
}

/// The one step the drag's responses ask for on the item `edge #0`, made on
/// `state` as the dock makes it.
fn make(state: &mut AppState, asked: Vec<MeasurementGesture>) -> AnnotationStep {
    let [MeasurementGesture::EditEdge { node, item, step }] = asked.as_slice() else {
        panic!("one step asked for: {asked:?}");
    };
    assert_eq!(item, "edge #0");
    state.edit_annotation(*node, item, step);
    step.clone()
}

/// A press on `target` whose pointer has gone from `from` to `to`.
fn dragging(target: Target, from: Pos2, to: Pos2) -> Press {
    Press {
        target,
        from,
        to,
        moved: true,
        cancelled: false,
        click: Click::Select,
    }
}

fn index_of(target: Option<Target>) -> Option<(usize, bool)> {
    match target {
        Some(Target::Edge {
            edge: None,
            vertex: Some(v),
        }) => Some((v.index, v.tip)),
        _ => None,
    }
}

/// A drag of a vertex's mark moves the vertex to the pixel under the release
/// in one version, its tangent and flags as they were, and pans nothing; an
/// undo puts it back. One released past the photograph's edge lands on it.
#[test]
fn a_drag_of_a_mark_moves_the_vertex_in_one_version() {
    let (mut state, id) = state_with_the_sill();
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    let at = placement(&state, &detail);
    let before = held(&state, id, 1);
    let mark = at.to_panel(before.pixel);
    let versions = state.scene[0].history.all_serials().len();
    let by = egui::vec2(70.3125, 14.0625); // 50 and 10 pixels
    let asked = gestures(drag(&mut detail, &ctx, &state, &photograph, mark, by));
    assert_eq!(detail.pan, egui::Vec2::ZERO, "the photograph panned");
    make(&mut state, asked);
    let after = held(&state, id, 1);
    assert!((after.pixel[0] - 250.0).abs() < 1e-3 && (after.pixel[1] - 110.0).abs() < 1e-3);
    assert_eq!((after.tangent, after.sides), (before.tangent, before.sides));
    assert_eq!(state.scene[0].history.all_serials().len(), versions + 1);
    state.undo(id).unwrap();
    assert_eq!(held(&state, id, 1), before);

    let away = egui::vec2(0.0, -400.0);
    let asked = gestures(drag(&mut detail, &ctx, &state, &photograph, mark, away));
    make(&mut state, asked);
    assert_eq!(held(&state, id, 1).pixel[1], 0.0, "not held in the image");
}

/// While a mark is held its vertex is drawn under the pointer, with its line
/// and its arrow; and while a tip is held its arrow and ticks are drawn turned
/// toward the pointer, the arrow no longer than before. The other vertices
/// stay, and nothing of it is drawn once Escape abandons the press.
#[test]
fn a_held_handle_is_drawn_as_a_release_would_leave_it() {
    let (state, _) = state_with_the_sill();
    let (layer, at) = built(&state, false);
    let [first, second] = [[100.0, 100.0], [200.0, 100.0]].map(|p| at.to_panel(p));
    let still = painted(&layer, &at, false);
    // The item's four marks in this image come last, over the stored edge's.
    let [m0, m1] = [still.marks.len() - 4, still.marks.len() - 3];
    assert_eq!([still.marks[m0], still.marks[m1]], [first, second]);

    let to = second + egui::vec2(40.0, 60.0);
    let mut press = dragging(layer.mark_target(&at, second).unwrap(), second, to);
    let drawn = painted_under(&layer, &at, false, Some(&press));
    assert!(drawn.marks[m1].distance(to) < 1e-2, "{:?}", drawn.marks);
    assert!(drawn.has_line(first, to), "{:?}", drawn.lines);
    assert!(drawn.heads[1][0].distance(to + egui::vec2(0.0, 26.0)) < 1e-2);
    assert_eq!(drawn.marks[m0], still.marks[m0]);
    press.cancelled = true;
    let drawn = painted_under(&layer, &at, false, Some(&press));
    assert_eq!(drawn.marks, still.marks);

    // The first vertex's tip, dragged to 100 points below it: its arrow points
    // down, and the surface on its right is toward smaller x.
    let tip = first + egui::vec2(26.0, 0.0);
    let to = first + egui::vec2(0.0, 100.0);
    let press = dragging(layer.tip_target(&at, tip).unwrap(), tip, to);
    let drawn = painted_under(&layer, &at, false, Some(&press));
    assert!(drawn.heads[0][0].distance(first + egui::vec2(0.0, 26.0)) < 1e-2);
    let tick = [first - egui::vec2(5.0, 0.0), first - egui::vec2(15.0, 0.0)];
    assert!(drawn.has_line(tick[0], tick[1]), "{:?}", drawn.lines);
    assert_eq!(drawn.marks, still.marks);
}

/// A drag of an arrow's tip turns the vertex's tangent toward the release, at
/// zoom 1 and under a zoom and a pan, with *Edge vertex annotations* off, and
/// moves no vertex; one released inside the vertex's mark asks for nothing.
#[test]
fn a_drag_of_a_tip_turns_the_tangent() {
    let (mut state, id) = state_with_the_sill();
    state.feature_display.show_edge_vertex_annotations = false;
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    for (zoom, pan) in [(1.0, egui::Vec2::ZERO), (2.0, egui::vec2(300.0, 250.0))] {
        detail.zoom = zoom;
        detail.pan = pan;
        frame(&mut detail, &ctx, &state, &photograph, Vec::new());
        let pan = detail.pan;
        let at = placement(&state, &detail);
        let before = held(&state, id, 0);
        assert_eq!(before.tangent, [1.0, 0.0]);
        let mark = at.to_panel(before.pixel);
        let tip = mark + egui::vec2(26.0, 0.0);
        // Released at (60, 80) from the vertex.
        let by = egui::vec2(34.0, 80.0);
        let asked = gestures(drag(&mut detail, &ctx, &state, &photograph, tip, by));
        make(&mut state, asked);
        let after = held(&state, id, 0);
        assert!(
            (after.tangent[0] - 0.6).abs() < 1e-4 && (after.tangent[1] - 0.8).abs() < 1e-4,
            "{:?}",
            after.tangent
        );
        assert_eq!((after.pixel, after.sides), (before.pixel, before.sides));
        assert_eq!(detail.pan, pan, "the photograph panned");
        state.undo(id).unwrap();

        let back = egui::vec2(-24.0, 2.0);
        let asked = drag(&mut detail, &ctx, &state, &photograph, tip, back);
        assert_eq!(gestures(asked), vec![]);
    }
}

/// A mark is taken before a tip at the same place, and zoomed in, where the
/// arrow keeps its length and the mark has moved away, the tip is taken. A tip
/// is taken before the edge's own line under it.
#[test]
fn a_mark_is_taken_before_a_tip_and_a_tip_before_a_line() {
    // 20 pixels apart, 28.125 points at zoom 1, along the first's tangent.
    let right = [1.0, 0.0];
    let (state, _) = state_with_an_item(&[([300.0, 200.0], right), ([320.0, 200.0], right)]);
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    let (layer, _) = built(&state, false);
    // Whose vertex a click at each vertex's arrow tip selects, and whether by
    // the tip; and whether the edge's line is under the first tip as well.
    let mut taken = |zoom: f32| {
        detail.zoom = zoom;
        detail.pan = egui::Vec2::ZERO;
        frame(&mut detail, &ctx, &state, &photograph, Vec::new());
        let at = placement(&state, &detail);
        let first = at.to_panel([300.0, 200.0]);
        let second = at.to_panel([320.0, 200.0]);
        let tip = first + egui::vec2(26.0, 0.0);
        let hits = [tip, second].map(|pos| {
            let asked = gestures(click(&mut detail, &ctx, &state, &photograph, pos, 1));
            let [MeasurementGesture::SelectVertex(vertex, Click::Select)] = asked.as_slice() else {
                panic!("a vertex clicked: {asked:?}");
            };
            (vertex.index, vertex.tip)
        });
        (hits, layer.line_target(&at, tip).is_some())
    };
    assert_eq!(taken(1.0), ([(1, false), (1, false)], true));
    assert_eq!(taken(2.0), ([(0, true), (1, false)], true));
}

/// Of vertices at one place the last is taken, which is drawn on top, and the
/// selected one instead where one of them is; so each can be dragged off.
#[test]
fn of_coincident_vertices_the_selected_one_is_taken() {
    let place = ([300.0, 200.0], [1.0, 0.0]);
    let (mut state, id) = state_with_an_item(&[place, place, place]);
    let pos = built(&state, false).1.to_panel([300.0, 200.0]);
    let taken = |state: &AppState| {
        let (layer, at) = built(state, false);
        let tip = pos + egui::vec2(26.0, 0.0);
        (
            index_of(layer.mark_target(&at, pos)),
            index_of(layer.tip_target(&at, tip)),
        )
    };
    assert_eq!(taken(&state), (Some((2, false)), Some((2, true))));
    for vertex in [0, 1] {
        state.click_item_vertex(id, vertex, Click::Select);
        assert_eq!(taken(&state), (Some((vertex, false)), Some((vertex, true))));
    }
}

/// A click on a tip selects its vertex as one on its mark does. With the
/// node's bench view-only, a drag of either asks for nothing and pans nothing,
/// the cursor is the pointing hand, and a click still selects. A stored edge's
/// tips take no press.
#[test]
fn a_view_only_bench_has_no_edge_handles() {
    let (state, id) = state_with_the_sill();
    let mut recon = (*state.scene[0].edited().base).clone();
    let count = recon.point_set.tracks.len();
    recon.point_set.observations = sfmtool_core::ObservationSource::SiftFiles {
        feature_indexes: vec![0; count],
        feature_tool_hashes: vec![[0u8; 16]; 3],
        sift_content_hashes: vec![[0u8; 16]; 3],
    };
    let mut view_only = AppState::new();
    let other = view_only.append_node(crate::scene::SceneNode::from_path(
        std::path::Path::new("edged.sfmr"),
        recon,
    ));
    view_only
        .put_annotation_on_bench(AnnotationRef::edge(other, 0))
        .unwrap();
    let photograph = pyramid();
    for (state, id, cursor) in [
        (&state, id, egui::CursorIcon::Grab),
        (&view_only, other, egui::CursorIcon::PointingHand),
    ] {
        let (mut detail, ctx) = settled(state, &photograph);
        let at = placement(state, &detail);
        let mark = at.to_panel([100.0, 100.0]);
        let tip = mark + egui::vec2(26.0, 0.0);
        for (pos, is_tip) in [(mark, false), (tip, true)] {
            let asked = gestures(click(&mut detail, &ctx, state, &photograph, pos, 1));
            let target = VertexTarget {
                index: 0,
                image: ImageRef::new(id, 0),
                pixel: [100.0, 100.0],
                tip: is_tip,
            };
            let want = MeasurementGesture::SelectVertex(target, Click::Select);
            assert_eq!(asked, vec![want]);
            let hovered = frame(&mut detail, &ctx, state, &photograph, Vec::new());
            assert_eq!(hovered.cursor, cursor);
            if cursor == egui::CursorIcon::PointingHand {
                let by = egui::vec2(42.0, 21.0);
                let asked = drag(&mut detail, &ctx, state, &photograph, pos, by);
                assert_eq!(gestures(asked), vec![]);
                assert_eq!(detail.pan, egui::Vec2::ZERO);
            }
        }
    }
    let (mut stored, id) = state_with_edges();
    stored.select_annotation(AnnotationRef::edge(id, 0));
    let (layer, at) = built(&stored, false);
    let tip = at.to_panel([100.0, 100.0]) + egui::vec2(26.0, 0.0);
    assert_eq!(layer.tip_target(&at, tip), None);
}

/// [`assert_a_new_image_abandons_a_press`] of a press `offset` from the first
/// vertex's mark moved by `by`, with the marks and the arrows' heads in place.
fn assert_a_new_image_abandons(offset: egui::Vec2, by: egui::Vec2) {
    let (state, _) = state_with_the_sill();
    let mark = placement(&state, &ImageDetail::new()).to_panel([100.0, 100.0]);
    // A turned arrow moves no circle: its head is a filled triangle.
    let drawn = |frame: &Frame| {
        let heads = frame.shapes.iter().filter_map(|shape| match shape {
            egui::Shape::Path(path) if path.closed && path.points.len() == 3 => {
                Some(path.points[0])
            }
            _ => None,
        });
        (circle_centres(frame), heads.collect::<Vec<_>>())
    };
    assert_a_new_image_abandons_a_press(&state, mark + offset, by, drawn);
}

/// Selecting another image while a mark is held abandons its drag: the vertex
/// is drawn back and the release makes no step.
#[test]
fn selecting_another_image_abandons_a_mark_drag() {
    assert_a_new_image_abandons(egui::Vec2::ZERO, egui::vec2(30.0, 60.0));
}

/// The same for an arrow's tip.
#[test]
fn selecting_another_image_abandons_a_tip_drag() {
    assert_a_new_image_abandons(egui::vec2(26.0, 0.0), egui::vec2(30.0, 60.0));
}

/// The same for a press that has not moved: its release selects no vertex.
#[test]
fn selecting_another_image_abandons_a_click_on_a_mark() {
    assert_a_new_image_abandons(egui::Vec2::ZERO, egui::Vec2::ZERO);
}

/// A frame that does not draw the photograph a vertex's mark or tip is held on
/// abandons the press for good, a drag and a click, and so does another image
/// drawn at the same index, there with a vertex at the same pixel.
#[test]
fn a_frame_without_the_photograph_abandons_a_press_on_a_vertex() {
    let at_100 = |image| vertex(image, [100.0, 100.0], [1.0, 0.0], (true, false));
    let new_state = || {
        let (mut state, id) = state_storing(&[EdgeAnnotationRow {
            vertices: vec![at_100(0), at_100(1)],
            label: "item".into(),
        }]);
        state
            .put_annotation_on_bench(AnnotationRef::edge(id, 0))
            .unwrap();
        state
    };
    let mark = placement(&new_state(), &ImageDetail::new()).to_panel([100.0, 100.0]);
    let tip = mark + egui::vec2(26.0, 0.0);
    let by = egui::vec2(30.0, 60.0);
    for (from, by) in [(mark, by), (tip, by), (mark, egui::Vec2::ZERO)] {
        assert_a_gap_abandons_a_press(new_state, from, by);
    }
}

/// A second pass of a frame, a resize of the panel and the photograph read
/// again at another resolution leave a mark's drag and a tip's held, and the
/// release asks for the one step.
#[test]
fn a_vertex_drag_is_carried_on_while_the_photograph_is_drawn() {
    let (state, _) = state_with_the_sill();
    let mark = placement(&state, &ImageDetail::new()).to_panel([100.0, 100.0]);
    for from in [mark, mark + egui::vec2(26.0, 0.0)] {
        for (case, asked) in drags_carried_on(&state, from, egui::vec2(30.0, 60.0)) {
            assert!(
                matches!(asked.as_slice(), [MeasurementGesture::EditEdge { .. }]),
                "{case}: {asked:?}"
            );
        }
    }
}

/// A tip released inside its vertex's mark gives no direction, by the radius
/// the mark is drawn at: 5 points, and 8 on the selected vertex.
#[test]
fn a_tip_released_inside_the_mark_as_drawn_turns_nothing() {
    let (mut state, id) = state_with_the_sill();
    for (selected, inside, outside) in [(None, 4.5, 6.0), (Some(0), 7.5, 8.5)] {
        if let Some(vertex) = selected {
            state.click_item_vertex(id, vertex, Click::Select);
        }
        let (layer, at) = built(&state, false);
        let mark = at.to_panel([100.0, 100.0]);
        let tip = mark + egui::vec2(26.0, 0.0);
        let turned = |distance: f32| {
            let to = mark + egui::vec2(0.0, distance);
            let press = dragging(layer.tip_target(&at, tip).unwrap(), tip, to);
            layer.drag_step(&press, &at).is_some()
        };
        assert_eq!(
            [turned(inside), turned(outside)],
            [false, true],
            "selected: {selected:?}"
        );
    }
}

/// Put a vertex after the item's first, in the same image, which then has the index
/// the vertex after it had.
fn add_a_second_vertex(state: &mut AppState, id: ReconId) {
    let step = AnnotationStep::AddVertex {
        vertex: Some(1),
        image: 0,
        pixel: [50.0, 50.0],
        tangent: Some([1.0, 0.0]),
        sides: None,
    };
    state.step_bench_annotation(id, "edge #0", &step).unwrap();
}

/// A step made elsewhere while the button is down, which leaves another vertex
/// at the pressed index, a press whose image is no longer the one shown, and a Ctrl
/// drag leave the release with nothing to do.
#[test]
fn a_release_moves_only_the_vertex_that_was_pressed() {
    let (mut state, id) = state_with_the_sill();
    let (layer, at) = built(&state, false);
    let mark = at.to_panel([200.0, 100.0]);
    let to = mark + egui::vec2(30.0, 0.0);
    let press = dragging(layer.mark_target(&at, mark).unwrap(), mark, to);
    assert!(layer.drag_step(&press, &at).is_some());
    let elsewhere = Placement {
        image: ImageRef::new(id, 1),
        ..at
    };
    assert_eq!(layer.drag_step(&press, &elsewhere), None);
    let toggled = Press {
        click: Click::Toggle,
        ..press.clone()
    };
    assert_eq!(layer.drag_step(&toggled, &at), None, "a Ctrl drag");
    add_a_second_vertex(&mut state, id);
    let (layer, _) = built(&state, false);
    assert_eq!(layer.drag_step(&press, &at), None);
}

/// The selected vertex's mark is drawn 1.6 times as large as the others, its
/// tick is as long outside the ring as theirs, and its arrow's tip stays 26
/// points from it, where a press takes it.
#[test]
fn the_selected_vertexs_mark_is_larger() {
    let (mut state, id) = state_with_the_sill();
    state.click_item_vertex(id, 1, Click::Select);
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    let at = placement(&state, &detail);
    let shapes = frame(&mut detail, &ctx, &state, &photograph, Vec::new()).shapes;
    let color = crate::bench::verdict_color(sfmtool_core::bench::Verdict::In);
    let radius = |pixel| {
        let centre = at.to_panel(pixel);
        shapes.iter().find_map(|s| match s {
            egui::Shape::Circle(c) if c.center == centre && c.stroke.color == color => {
                Some(c.radius)
            }
            _ => None,
        })
    };
    assert_eq!(radius([100.0, 100.0]), Some(5.0));
    assert_eq!(radius([200.0, 100.0]), Some(8.0));
    let (layer, _) = built(&state, false);
    let [first, second] = [[100.0, 100.0], [200.0, 100.0]].map(|p| at.to_panel(p));
    let drawn = painted(&layer, &at, true);
    let ticks = [
        (first + egui::vec2(0.0, 5.0), first + egui::vec2(0.0, 15.0)),
        (
            second + egui::vec2(8.0, 0.0),
            second + egui::vec2(18.0, 0.0),
        ),
    ];
    for (ring, end) in ticks {
        assert!(drawn.has_line(ring, end), "{ring:?}: {:?}", drawn.lines);
    }
    let tip = second + egui::vec2(0.0, 26.0);
    assert!(drawn.heads.iter().any(|head| head[0].distance(tip) < 1e-2));
    assert_eq!(index_of(layer.tip_target(&at, tip)), Some((1, true)));
}

/// While a mark or a tip is held no text is painted beside the pointer, moved
/// or not, neither the edge's nor the panel's tooltip over a feature; and it
/// is back once the button comes up.
#[test]
fn no_hover_text_covers_the_photograph_while_a_handle_is_held() {
    let (state, _) = state_with_the_sill();
    let photograph = pyramid();
    let mark = placement(&state, &ImageDetail::new()).to_panel([100.0, 100.0]);
    let feature = placement(&state, &ImageDetail::new()).to_panel(on_feature().map(f64::from));
    for from in [mark, mark + egui::vec2(26.0, 0.0)] {
        let (mut detail, ctx) = settled(&state, &photograph);
        // The panel's own texts, the intrinsics grid's among them.
        let idle = frame(&mut detail, &ctx, &state, &photograph, Vec::new()).texts;
        let mut texts = |event| frame(&mut detail, &ctx, &state, &photograph, vec![event]).texts;
        let moved = egui::Event::PointerMoved;
        texts(moved(from));
        let hovered = texts(moved(from));
        assert!(
            hovered.iter().any(|t| t.contains("edge #0")),
            "test setup: {hovered:?}"
        );
        for event in [press(from, true), moved(feature), moved(feature)] {
            assert_eq!(texts(event), idle);
        }
        let released = texts(press(feature, false));
        assert!(
            released.iter().any(|t| t.starts_with("Point3D #")),
            "{released:?}"
        );
    }
}

/// Whether `texts` holds a feature's tooltip and no edge's hover text.
fn only_the_tooltip(texts: &[String]) -> bool {
    texts.iter().any(|t| t.starts_with("Point3D #")) && !texts.iter().any(|t| t.contains("edge #0"))
}

/// Escape brings the panel's tooltip back in its own frame, with the button
/// still down, and the hover text of the mark or tip pressed is not painted
/// where the pointer has gone.
#[test]
fn the_tooltip_is_back_once_escape_abandons_a_press() {
    let (state, _) = state_with_the_sill();
    let photograph = pyramid();
    let at = placement(&state, &ImageDetail::new());
    let mark = at.to_panel([100.0, 100.0]);
    let feature = at.to_panel(on_feature().map(f64::from));
    let escape = egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    };
    let moved = egui::Event::PointerMoved;
    for from in [mark, mark + egui::vec2(26.0, 0.0)] {
        let (mut detail, ctx) = settled(&state, &photograph);
        for event in [moved(from), press(from, true), moved(feature)] {
            frame(&mut detail, &ctx, &state, &photograph, vec![event]);
        }
        for events in [vec![escape.clone()], Vec::new(), vec![moved(feature)]] {
            let texts = frame(&mut detail, &ctx, &state, &photograph, events).texts;
            assert!(only_the_tooltip(&texts), "{texts:?}");
            assert!(detail.measurement_press.is_some(), "test setup");
        }
    }
}

/// So does another photograph drawn while the button is down (G13), over a
/// feature of that photograph.
#[test]
fn the_tooltip_is_back_once_another_photograph_is_drawn() {
    let (state, _) = state_with_the_sill();
    let photograph = pyramid();
    let at = placement(&state, &ImageDetail::new());
    let mark = at.to_panel([100.0, 100.0]);
    // Measurement 1's endpoint B is on a feature of image 1.
    let measured = crate::measurements::fixture::measured_reconstruction(Some("m"));
    let distance = measured.image_set.measurements.distance.as_ref().unwrap();
    let feature = [0, 1].map(|c| f64::from(distance.endpoints_xy[[1, 1, c]]));
    let feature = at.to_panel(feature);
    let moved = egui::Event::PointerMoved;
    let (mut detail, ctx) = settled(&state, &photograph);
    for event in [moved(mark), press(mark, true), moved(feature)] {
        frame(&mut detail, &ctx, &state, &photograph, vec![event]);
    }
    for _ in 0..2 {
        let drawn = frame_of(&mut detail, &ctx, &state, 1, &photograph, Vec::new());
        assert!(only_the_tooltip(&drawn.texts), "{:?}", drawn.texts);
        assert!(detail.measurement_press.is_some(), "test setup");
    }
}

/// With the photograph's menu open, neither the mark's hover text nor the
/// tooltip of a feature under the pointer is painted behind it.
#[test]
fn no_hover_text_is_painted_behind_the_open_menu() {
    let (state, _) = state_with_the_sill();
    let photograph = pyramid();
    let at = placement(&state, &ImageDetail::new());
    let shown = |texts: &[String]| {
        texts
            .iter()
            .any(|t| t.contains("edge #0") || t.starts_with("Point3D #"))
    };
    for pixel in [[100.0, 100.0], on_feature().map(f64::from)] {
        let (mut detail, ctx) = settled(&state, &photograph);
        let pos = at.to_panel(pixel);
        let moved = || vec![egui::Event::PointerMoved(pos)];
        frame(&mut detail, &ctx, &state, &photograph, moved());
        let hovered = frame(&mut detail, &ctx, &state, &photograph, moved());
        assert!(shown(&hovered.texts), "test setup: {:?}", hovered.texts);
        open_menu(&mut detail, &ctx, &state, &photograph, pos);
        for to in [pos, pos - egui::vec2(3.0, 3.0)] {
            let to = vec![egui::Event::PointerMoved(to)];
            let texts = frame(&mut detail, &ctx, &state, &photograph, to).texts;
            assert!(texts.iter().any(|t| t == "Create Track Here"), "{texts:?}");
            assert!(!shown(&texts), "{texts:?}");
        }
    }
}

/// Right-click at `pos`, then a frame for the menu to be laid out in.
fn open_menu(
    detail: &mut ImageDetail,
    ctx: &egui::Context,
    state: &AppState,
    photograph: &crate::test_support::HeldPhotograph,
    pos: Pos2,
) -> Frame {
    let secondary = |pressed| egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Secondary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    let moved = egui::Event::PointerMoved(pos);
    frame(detail, ctx, state, photograph, vec![moved]);
    let events = vec![secondary(true), secondary(false)];
    let opened = frame(detail, ctx, state, photograph, events);
    assert!(opened.response.context_menu_pixel.is_some());
    frame(detail, ctx, state, photograph, Vec::new())
}

/// *Remove Vertex* is in the photograph's menu only where the right-click was
/// on a mark of the focused item, beside the entries that act on the pixel, and
/// names the vertex; a click on it asks to remove that vertex though the
/// pointer has moved since. It goes when the item no longer has the vertex.
#[test]
fn remove_vertex_is_offered_on_a_mark_of_the_focused_item() {
    let (mut state, id) = state_with_the_sill();
    let photograph = pyramid();
    let entry = |texts: &[String]| {
        texts
            .iter()
            .find(|t| t.starts_with("Remove Vertex"))
            .cloned()
    };
    let on = |state: &AppState, pixel: [f64; 2], by: egui::Vec2| {
        let (mut detail, ctx) = settled(state, &photograph);
        let pos = placement(state, &detail).to_panel(pixel) + by;
        let texts = open_menu(&mut detail, &ctx, state, &photograph, pos).texts;
        assert!(texts.iter().any(|t| t == "Create Track Here"), "{texts:?}");
        entry(&texts)
    };
    let none = egui::Vec2::ZERO;
    assert_eq!(
        on(&state, [200.0, 100.0], none).as_deref(),
        Some("Remove Vertex 1")
    );
    // A line, an arrow's tip, another edge's mark and empty photograph.
    state.feature_display.show_all_edges = true;
    assert_eq!(on(&state, [150.0, 100.0], none), None);
    assert_eq!(on(&state, [100.0, 100.0], egui::vec2(26.0, 0.0)), None);
    assert_eq!(on(&state, [500.0, 100.0], none), None);
    assert_eq!(on(&state, [50.0, 300.0], none), None);

    let (mut detail, ctx) = settled(&state, &photograph);
    let pos = placement(&state, &detail).to_panel([200.0, 100.0]);
    let opened = open_menu(&mut detail, &ctx, &state, &photograph, pos);
    let label = opened
        .shapes
        .iter()
        .find_map(|s| match s {
            egui::Shape::Text(t) if t.galley.text() == "Remove Vertex 1" => {
                Some(t.visual_bounding_rect().center())
            }
            _ => None,
        })
        .expect("the entry is drawn");
    let removed = click(&mut detail, &ctx, &state, &photograph, label, 1);
    assert_eq!(removed.last().unwrap().remove_vertex, Some(1));

    let (mut detail, ctx) = settled(&state, &photograph);
    open_menu(&mut detail, &ctx, &state, &photograph, pos);
    add_a_second_vertex(&mut state, id);
    let texts = frame(&mut detail, &ctx, &state, &photograph, Vec::new()).texts;
    assert!(texts.iter().any(|t| t == "Create Track Here"));
    assert_eq!(entry(&texts), None, "another vertex is at that index");
}

/// The menu's refusal is the step's own sentence for the only vertex, and the
/// default menu has none.
#[test]
fn removing_the_only_vertex_is_refused_in_cores_sentence() {
    let (mut state, id) = state_with_an_item(&[([300.0, 200.0], [1.0, 0.0]); 2]);
    assert_eq!(BenchMenu::default().remove_vertex, None);
    assert_eq!(state.remove_vertex_refusal(id, "edge #0"), None);
    let step = AnnotationStep::RemoveVertex { vertex: 0 };
    state.edit_annotation(id, "edge #0", &step);
    let why = state.remove_vertex_refusal(id, "edge #0").unwrap();
    assert_eq!(
        why,
        "Cannot remove vertex 0 of edge #0: this is the edge's only vertex, and an edge on the \
         bench keeps at least one."
    );
    state.edit_annotation(id, "edge #0", &step);
    assert_eq!(state.action_log.entries().last().unwrap().text, why);
}
