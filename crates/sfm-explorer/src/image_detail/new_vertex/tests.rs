// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Drawing an edge in headless frames of Image Detail, over the fixture of
//! [`crate::image_detail::edges`]'s tests: what the menu starts, what a press
//! adds, what is drawn before and during it, which presses are not the tool's,
//! and what abandons one. Each frame's requests are applied to the state as
//! the dock applies them.

use super::super::edges::tests::state_with_edges;
use super::super::measurements::tests::{
    assert_a_gap_abandons_a_press, frame_of, placement, press, pyramid, settled, Frame,
};
use super::*;
use crate::test_support::HeldPhotograph;
use sfmtool_core::bench::EditableEdgeVertex;

/// The panel with a state it edits.
struct Drawing {
    state: AppState,
    id: ReconId,
    detail: ImageDetail,
    ctx: egui::Context,
    photograph: HeldPhotograph,
    /// The image shown.
    shown: usize,
}

impl Drawing {
    /// The panel on image 0 of the fixture, with Auto-Commit clear.
    fn new() -> Self {
        let (mut state, id) = state_with_edges();
        state.set_annotation_auto_commit(false);
        let photograph = pyramid();
        let (detail, ctx) = settled(&state, &photograph);
        Self {
            state,
            id,
            detail,
            ctx,
            photograph,
            shown: 0,
        }
    }

    /// [`Drawing::new`] adding to an edge with one vertex, at (100, 200) with
    /// the tangent (1, 0) and a surface on the left.
    fn with_a_vertex() -> Self {
        let mut drawing = Self::new();
        let image = ImageRef::new(drawing.id, 0);
        let sides = EdgeSides {
            left: true,
            right: false,
        };
        let state = &mut drawing.state;
        state
            .start_edge(image, [100.0, 200.0], [1.0, 0.0], sides)
            .unwrap();
        state.set_adding_vertices(drawing.id, true);
        drawing
    }

    fn frame(&mut self, events: Vec<egui::Event>) -> Frame {
        let frame = frame_of(
            &mut self.detail,
            &self.ctx,
            &self.state,
            self.shown,
            &self.photograph,
            events,
        );
        if let Some([x, y]) = frame.response.new_edge {
            let image = ImageRef::new(self.id, self.shown);
            self.state
                .new_edge_here(image, [f64::from(x), f64::from(y)]);
        }
        if let Some(placement) = frame.response.place_vertex {
            self.state.place_vertex(placement);
        }
        frame
    }

    fn at(&self) -> Placement {
        Placement {
            image: ImageRef::new(self.id, self.shown),
            ..placement(&self.state, &self.detail)
        }
    }

    fn move_to(&mut self, pos: Pos2) -> Frame {
        self.frame(vec![egui::Event::PointerMoved(pos)])
    }

    /// Press at `pos`, move by `by` and release; the frame before the release.
    fn drag(&mut self, pos: Pos2, by: Vec2) -> Frame {
        self.move_to(pos);
        self.frame(vec![press(pos, true)]);
        let held = self.move_to(pos + by);
        self.frame(vec![press(pos + by, false)]);
        held
    }

    fn click(&mut self, pos: Pos2) {
        self.move_to(pos);
        self.frame(vec![press(pos, true), press(pos, false)]);
    }

    /// Right-click at `pos` and return the frame with the menu laid out.
    fn open_menu(&mut self, pos: Pos2) -> Frame {
        let secondary = |pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Secondary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };
        self.move_to(pos);
        self.frame(vec![secondary(true), secondary(false)]);
        self.frame(Vec::new())
    }

    /// Right-click at `pos` and choose *New Edge from Here*.
    fn new_edge_from(&mut self, pos: Pos2) {
        let menu = self.open_menu(pos);
        let entry = menu
            .shapes
            .iter()
            .find_map(|s| match s {
                egui::Shape::Text(t) if t.galley.text() == adding::NEW_EDGE_HERE_LABEL => {
                    Some(t.visual_bounding_rect().center())
                }
                _ => None,
            })
            .expect("the entry is drawn");
        self.click(entry);
        self.frame(Vec::new());
    }

    /// The vertices of the focused edge.
    fn vertices(&self) -> Vec<EditableEdgeVertex> {
        let Some(label) = self.state.focused_edge_label(self.id) else {
            return Vec::new();
        };
        let item = self.state.bench_edge(self.id, label).unwrap();
        item.as_edge().unwrap().vertices.clone()
    }

    fn hint(&self) -> String {
        let image = ImageRef::new(self.id, self.shown);
        NewVertexTool::of(&self.state, self.id)
            .expect("adding is on")
            .hint(Some(image))
    }
}

/// What a frame drew of a vertex to be added at `pos`, in the item's colour at
/// `opacity`.
#[derive(Debug, Default, PartialEq)]
struct NewVertexShapes {
    /// Whether its mark is there.
    mark: bool,
    /// The direction its arrow points in.
    arrow: Option<Vec2>,
    /// The directions of its ticks.
    ticks: Vec<Vec2>,
    /// Where the lines to it come from.
    lines_from: Vec<Pos2>,
}

fn new_vertex(frame: &Frame, pos: Pos2, opacity: f32) -> NewVertexShapes {
    let color =
        crate::bench::verdict_color(sfmtool_core::bench::Verdict::In).gamma_multiply(opacity);
    let mut out = NewVertexShapes::default();
    for shape in &frame.shapes {
        match shape {
            egui::Shape::Circle(c) if c.fill == color && c.center.distance(pos) < 0.1 => {
                out.mark = true;
            }
            egui::Shape::Path(path) if path.fill == color => {
                let tip = path.points[0] - pos;
                if (tip.length() - 26.0).abs() < 0.1 {
                    out.arrow = Some(tip.normalized());
                }
            }
            egui::Shape::LineSegment { points, stroke } if stroke.color == color => {
                let [a, b] = points.map(|p| p - pos);
                if b.length() < 0.1 {
                    out.lines_from.push(points[0]);
                } else if (a.length() - 5.0).abs() < 0.1 && (b.length() - 15.0).abs() < 0.1 {
                    out.ticks.push(b.normalized());
                }
            }
            _ => {}
        }
    }
    out
}

fn close(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).hypot(a[1] - b[1]) < 0.01
}

/// The menu's entry starts an edge at the pixel right-clicked, drawn as a mark
/// with two ticks and no arrow; a drag from it adds the first vertex there
/// with the direction of the drag, a click after it one whose tangent runs
/// from the vertex before, and a drag another. Fitted, and zoomed in with the
/// photograph moved, the pixels are those pressed on; and the photograph does
/// not move.
#[test]
fn an_edge_is_drawn_press_by_press() {
    for zoom in [1.0, 3.0] {
        let mut d = Drawing::new();
        d.detail.zoom = zoom;
        d.detail.pan = Vec2::new(40.0, -25.0) * (zoom - 1.0);
        d.frame(Vec::new());
        let (at, pan) = (d.at(), d.detail.pan);
        assert!((at.scale - 1.40625 * zoom).abs() < 1e-4);
        let start = at.to_panel([310.0, 250.0]);
        d.new_edge_from(start);
        assert!(d.vertices().is_empty(), "an item before a vertex");
        let away = d.move_to(start + Vec2::new(60.0, 60.0));
        let up = [Vec2::new(-1.0, 0.0), Vec2::new(1.0, 0.0)];
        let marked = new_vertex(&away, start, 1.0);
        assert_eq!((marked.mark, marked.arrow), (true, None));
        assert_eq!(marked.ticks, up);
        assert_eq!(
            d.hint(),
            "Drag to place the first vertex and its direction. Esc: stop."
        );

        // From 6 points beside the mark, within its reach.
        d.drag(start + Vec2::new(6.0, 0.0), Vec2::new(0.0, -30.0));
        assert_eq!(
            d.hint(),
            "Click to add a vertex, or drag to set its direction. Esc: stop."
        );
        d.click(at.to_panel([350.0, 250.0]));
        d.drag(at.to_panel([350.0, 290.0]), Vec2::new(30.0, 40.0));
        let made = d.vertices();
        assert_eq!(made.len(), 3, "zoom {zoom}");
        for (vertex, pixel, tangent) in [
            (made[0], [310.0, 250.0], [0.0, -1.0]),
            (made[1], [350.0, 250.0], [1.0, 0.0]),
            (made[2], [350.0, 290.0], [0.6, 0.8]),
        ] {
            assert!(close(vertex.pixel, pixel), "{vertex:?} at zoom {zoom}");
            assert!(close(vertex.tangent.map(f64::from), tangent), "{vertex:?}");
            assert_eq!(vertex.sides, EdgeSides::BOTH);
        }
        assert_eq!(d.detail.pan, pan, "the photograph moved");
        assert_eq!(d.detail.zoom, zoom);
    }
}

/// A drag begun off the marked start places the first vertex where it began,
/// and a click, on the mark or off it, places none and says why.
#[test]
fn the_first_vertex_needs_a_drag_and_may_leave_its_mark() {
    let mut d = Drawing::new();
    let start = d.at().to_panel([310.0, 250.0]);
    d.new_edge_from(start);
    let elsewhere = d.at().to_panel([200.0, 300.0]);
    // Eight points beside the mark, which is no direction.
    for pos in [start + Vec2::new(8.0, 0.0), elsewhere] {
        d.click(pos);
        assert!(d.vertices().is_empty());
        assert!(d
            .hint()
            .starts_with("A click gives the first vertex no direction."));
    }
    // Shorter than the vertex's mark: a click too.
    d.drag(elsewhere, Vec2::new(4.5, 0.0));
    assert!(d.vertices().is_empty());
    d.drag(elsewhere, Vec2::new(5.5, 0.0));
    let made = d.vertices();
    assert_eq!(made.len(), 1);
    assert!(close(made[0].pixel, [200.0, 300.0]), "{:?}", made[0]);
    assert_eq!(made[0].tangent, [1.0, 0.0]);
}

/// Before the press the vertex is drawn dimmed under the pointer, with the
/// tangent a click gives it, the ticks of its flags and the line from the last
/// vertex; while it is held, at the press with its arrow toward the pointer;
/// and both are what is then stored. The pointer is a crosshair and no text is
/// painted beside it. Ctrl, which is not the tool's, draws none.
#[test]
fn the_vertex_is_drawn_as_it_will_be_added() {
    for zoom in [1.0, 2.0] {
        let mut d = Drawing::with_a_vertex();
        d.detail.zoom = zoom;
        d.frame(Vec::new());
        let at = d.at();
        let last = at.to_panel([100.0, 200.0]);
        let pos = at.to_panel([200.0, 200.0]);
        let no_pointer = d.frame(vec![egui::Event::PointerGone]);
        d.move_to(pos);
        let hovering = d.frame(Vec::new());
        let shown = new_vertex(&hovering, pos, OTHER_OPACITY);
        assert!(shown.mark);
        assert!((shown.arrow.unwrap() - Vec2::X).length() < 1e-3);
        assert_eq!(shown.ticks.len(), 1, "{shown:?}");
        assert!((shown.ticks[0] - Vec2::new(0.0, -1.0)).length() < 1e-3);
        assert_eq!(shown.lines_from.len(), 1);
        assert!(shown.lines_from[0].distance(last) < 0.01);
        assert_eq!(hovering.cursor, egui::CursorIcon::Crosshair);
        assert_eq!(hovering.texts, no_pointer.texts);

        let ctrl = egui::Modifiers {
            ctrl: true,
            ..Default::default()
        };
        let held_ctrl = d.frame(vec![egui::Event::ModifiersChanged(ctrl)]);
        assert!(!new_vertex(&held_ctrl, pos, OTHER_OPACITY).mark);
        d.frame(vec![egui::Event::ModifiersChanged(Default::default())]);

        let held = d.drag(pos, Vec2::new(0.0, 50.0));
        let shown = new_vertex(&held, pos, 1.0);
        assert!(shown.mark);
        assert!((shown.arrow.unwrap() - Vec2::Y).length() < 1e-3);
        assert!((shown.ticks[0] - Vec2::X).length() < 1e-3, "{shown:?}");
        assert!(shown.lines_from[0].distance(last) < 0.01);
        assert_eq!(held.texts, no_pointer.texts);
        assert_eq!(d.vertices()[1].tangent, [0.0, 1.0]);
    }
}

/// With the last vertex in another image and drawn where it projects, the line to
/// the vertex to be added comes from there, at 0.6 of the strength a line from a
/// vertex of the image shown has; where it has no position there is none.
#[test]
fn the_line_to_a_new_vertex_comes_from_a_projected_one() {
    use crate::annotations::distance::fixture::{measured_reconstruction, project};
    let recon = measured_reconstruction(Some("m"));
    // A quarter up the patch of point 1, which has a surface on the right of an
    // edge that heads right.
    let place = nalgebra::Vector3::new(1.5, 0.1, 0.0);
    let [there, here] = [1, 0].map(|i| project(&recon, i, place, 1.0).map(f64::from));
    let item = crate::bench::verdict_color(sfmtool_core::bench::Verdict::In);
    let sides = EdgeSides {
        left: false,
        right: true,
    };
    for (pixel, drawn) in [(there, true), ([5.0, 5.0], false)] {
        let mut drawing = Drawing::new();
        let image = ImageRef::new(drawing.id, 1);
        let state = &mut drawing.state;
        state.start_edge(image, pixel, [1.0, 0.0], sides).unwrap();
        state.set_adding_vertices(drawing.id, true);
        let pos = drawing.at().to_panel([200.0, 300.0]);
        let from = drawing.at().to_panel(here);
        let frame = drawing.move_to(pos);
        let color = item
            .gamma_multiply(OTHER_OPACITY)
            .gamma_multiply(crate::measurement_marks::PROJECTED_OPACITY);
        let lines: Vec<_> = (frame.shapes.iter())
            .filter_map(|s| match s {
                egui::Shape::LineSegment { points, stroke } if stroke.color == color => {
                    Some(points[0].distance(from) < 0.1 && points[1].distance(pos) < 0.1)
                }
                _ => None,
            })
            .collect();
        assert_eq!(lines, if drawn { vec![true] } else { vec![] });
    }
}

/// A click inside the last vertex's mark, as large as it is drawn, adds
/// nothing, also where an earlier vertex would give it a direction, and says
/// so; before it and while it is held no vertex is drawn there. A click just
/// outside the mark adds one, as does a drag from the mark, and as does a
/// click at the same pixels once zooming in has parted them.
#[test]
fn a_click_on_the_last_vertex_adds_nothing() {
    for zoom in [0.5, 1.0, 2.0] {
        for selected in [false, true] {
            let new = || {
                let mut d = Drawing::with_a_vertex();
                d.detail.zoom = zoom;
                d.frame(Vec::new());
                d.click(d.at().to_panel([300.0, 200.0]));
                if selected {
                    d.state.select_item_vertex(d.id, 1);
                }
                d.frame(Vec::new());
                assert_eq!(d.vertices().len(), 2, "test setup");
                d
            };
            let radius = if selected { 8.0 } else { 5.0 };
            let mut d = new();
            let last = d.at().to_panel([300.0, 200.0]);
            for off in [0.0, 0.3, radius - 0.3] {
                // Aslant, so that no part of the vertex's own drawing is where
                // that of one at the press would be.
                let pos = last + Vec2::new(0.6, 0.8) * off;
                let hovering = d.move_to(pos);
                let drawn = new_vertex(&hovering, pos, OTHER_OPACITY);
                assert_eq!(drawn, NewVertexShapes::default(), "at {off}");
                let held = d.frame(vec![press(pos, true)]);
                // The item's own mark is there, and nothing at the press.
                let drawn = new_vertex(&held, pos, 1.0);
                assert!(
                    off == 0.0 || drawn == NewVertexShapes::default(),
                    "at {off}"
                );
                d.frame(vec![press(pos, false)]);
                assert_eq!(d.vertices().len(), 2, "at {off}, zoom {zoom}");
                assert!(d
                    .hint()
                    .starts_with("A click on the last vertex adds nothing."));
            }

            let by = Vec2::new(0.0, 20.0);
            let held = d.drag(last + Vec2::new(0.0, 1.0), by);
            let drawn = new_vertex(&held, last + Vec2::new(0.0, 1.0), 1.0);
            assert!((drawn.arrow.unwrap() - Vec2::Y).length() < 1e-3);
            assert_eq!(d.vertices().len(), 3, "a drag");

            let mut d = new();
            let near = last + Vec2::new(0.0, radius + 0.3);
            assert!(new_vertex(&d.move_to(near), near, OTHER_OPACITY).mark);
            d.click(near);
            assert_eq!(d.vertices().len(), 3, "beside it, zoom {zoom}");
        }
    }

    let mut d = Drawing::with_a_vertex();
    d.click(d.at().to_panel([300.0, 200.0]));
    d.click(d.at().to_panel([300.0, 202.0]));
    assert_eq!(d.vertices().len(), 2, "two pixels are 2.8 points");
    d.detail.zoom = 3.0;
    d.frame(Vec::new());
    d.click(d.at().to_panel([300.0, 202.0]));
    assert_eq!(d.vertices().len(), 3, "two pixels are 8.4 points");
}

/// While adding, a plain press adds a vertex wherever it lands on the
/// photograph: on a mark, an arrow's tip and a line of the edge, on another
/// edge's mark and on a measurement's.
#[test]
fn a_plain_press_adds_a_vertex_whatever_is_under_it() {
    let mut d = Drawing::with_a_vertex();
    d.state.feature_display.show_all_edges = true;
    d.state.feature_display.show_all_measurements = true;
    let at = d.at();
    d.click(at.to_panel([200.0, 200.0]));
    let tip = at.to_panel([200.0, 200.0]) + Vec2::new(26.0, 0.0);
    let measured = crate::annotations::distance::DistanceRef::new(d.id, 0);
    let row = d.state.distance_row(measured).unwrap();
    let mark = row.pixel(crate::annotations::distance::EndpointSide::A);
    let places = [
        tip,
        at.to_panel([150.0, 200.0]),
        at.to_panel([500.0, 100.0]),
        at.to_panel(mark.map(f64::from)),
        at.to_panel([200.0, 200.0]),
    ];
    for (count, pos) in (3..).zip(places) {
        d.click(pos);
        let made = d.vertices();
        assert_eq!(made.len(), count, "at {pos:?}");
        let last = at.to_panel(made[count - 1].pixel);
        assert!(last.distance(pos) < 0.01, "{last:?} is not at {pos:?}");
    }
    assert!(close(d.vertices()[0].pixel, [100.0, 200.0]), "it moved");
}

/// What is not an unmodified left press on the photograph is as it is with
/// *Add vertices* off: a Shift, a middle and a right drag move and zoom the
/// photograph, a Ctrl-click on a mark is the mark's, a right-click on a mark
/// offers to remove its vertex, and a left drag beside the photograph pans it.
#[test]
fn other_presses_keep_their_meaning() {
    let shift = egui::Modifiers {
        shift: true,
        ..Default::default()
    };
    let none = egui::Modifiers::NONE;
    use egui::PointerButton::{Middle, Primary, Secondary};
    for (button, modifiers, beside) in [
        (Primary, shift, false),
        (Middle, none, false),
        (Secondary, none, false),
        (Primary, none, true),
    ] {
        let mut d = Drawing::with_a_vertex();
        d.detail.zoom = 1.5;
        d.frame(Vec::new());
        if beside {
            // Short of the panel's top edge, and wider than the panel, so that
            // there is somewhere to pan to.
            d.detail.zoom = 1.01;
            d.frame(Vec::new());
        }
        let at = d.at();
        let from = if beside {
            assert!(at.image_rect.top() > at.panel_rect.top() + 7.0);
            Pos2::new(450.0, at.image_rect.top() - 6.0)
        } else {
            at.to_panel([300.0, 200.0])
        };
        let before = (d.detail.pan, d.detail.zoom);
        let event = |pos, pressed| egui::Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers,
        };
        d.move_to(from);
        d.frame(vec![
            egui::Event::ModifiersChanged(modifiers),
            event(from, true),
        ]);
        let to = from + Vec2::new(30.0, 40.0);
        d.move_to(from + Vec2::new(15.0, 20.0));
        d.move_to(to);
        d.frame(vec![event(to, false)]);
        let after = (d.detail.pan, d.detail.zoom);
        assert_ne!(after, before, "{button:?} {modifiers:?}: the view stayed");
        assert_eq!(d.vertices().len(), 1, "{button:?} {modifiers:?}");
    }

    let mut d = Drawing::with_a_vertex();
    let mark = d.at().to_panel([100.0, 200.0]);
    let menu = d.open_menu(mark);
    assert!(menu.texts.iter().any(|t| t == "Remove Vertex 0"));

    let mut d = Drawing::with_a_vertex();
    let command = egui::Modifiers {
        ctrl: true,
        command: true,
        ..Default::default()
    };
    d.move_to(mark);
    d.frame(vec![egui::Event::ModifiersChanged(command)]);
    let event = |pressed| egui::Event::PointerButton {
        pos: mark,
        button: Primary,
        pressed,
        modifiers: command,
    };
    d.frame(vec![event(true)]);
    let asked = d.frame(vec![event(false)]).response.measurement_gesture;
    assert!(
        matches!(
            asked,
            Some(crate::measurement_marks::MeasurementGesture::SelectVertex(None, v, click))
                if v.index == 0 && click.toggles()
        ),
        "{asked:?}"
    );
    assert_eq!(d.vertices().len(), 1);
}

/// The press that closes an open menu does only that, and draws no vertex
/// under the menu; the two clicks of a double-click add one vertex, and zoom
/// nothing.
#[test]
fn a_press_that_closes_a_menu_and_a_second_click_add_nothing() {
    let mut d = Drawing::with_a_vertex();
    let pos = d.at().to_panel([400.0, 300.0]);
    d.open_menu(pos);
    let beside = pos - Vec2::new(80.0, 0.0);
    let menu = d.move_to(beside);
    assert!(menu.texts.iter().any(|t| t == "Create Track Here"));
    assert!(!new_vertex(&menu, beside, OTHER_OPACITY).mark);
    d.click(beside);
    let after = d.frame(Vec::new());
    assert!(!after.texts.iter().any(|t| t == "Create Track Here"));
    assert_eq!(d.vertices().len(), 1);
    d.click(beside);
    assert_eq!(d.vertices().len(), 2);

    // The frames are half a second apart. Both clicks in one frame, and one in
    // each of two.
    d.ctx
        .options_mut(|o| o.input_options.max_double_click_delay = 2.0);
    for (one_frame, count) in [(true, 3), (false, 4)] {
        let other = pos + Vec2::new(0.0, 60.0 + 20.0 * count as f32);
        d.move_to(other);
        for _ in 0..6 {
            d.frame(Vec::new());
        }
        let once = || vec![press(other, true), press(other, false)];
        let double = if one_frame {
            d.frame([once(), once()].concat())
        } else {
            d.frame(once());
            assert_eq!(d.vertices().len(), count);
            d.frame(once())
        };
        assert!(double.response.view.is_some());
        assert_eq!(d.vertices().len(), count, "in one frame: {one_frame}");
    }
    assert_eq!(d.detail.zoom, 1.0);
}

/// A held press adds nothing once *Add vertices* goes off, as at Escape, also
/// where it is on again by the release, and the photograph stays put until the
/// button is up.
#[test]
fn a_held_press_is_given_up_when_adding_goes_off() {
    let mut d = Drawing::with_a_vertex();
    let pos = d.at().to_panel([300.0, 300.0]);
    d.move_to(pos);
    d.frame(vec![press(pos, true)]);
    d.move_to(pos + Vec2::new(20.0, 0.0));
    d.state.set_adding_vertices(d.id, false);
    let after = d.move_to(pos + Vec2::new(60.0, 0.0));
    assert!(!new_vertex(&after, pos, 1.0).mark);
    d.state.set_adding_vertices(d.id, true);
    d.frame(vec![press(pos + Vec2::new(60.0, 0.0), false)]);
    assert_eq!(d.vertices().len(), 1);
    assert_eq!(d.detail.pan, Vec2::ZERO);
    assert_eq!(d.detail.measurement_press, None);
}

/// Escape during a press that adds a vertex turns *Add vertices* off, though a
/// button is held, and the release adds nothing.
#[test]
fn escape_during_a_press_that_adds_a_vertex_turns_adding_off() {
    let mut d = Drawing::with_a_vertex();
    d.state.show_panel(crate::dock::Tab::ImageDetail);
    let pos = d.at().to_panel([300.0, 300.0]);
    d.move_to(pos);
    d.frame(vec![press(pos, true)]);
    d.move_to(pos + Vec2::new(20.0, 0.0));
    let input = egui::RawInput {
        events: vec![egui::Event::Key {
            key: egui::Key::Escape,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: egui::Modifiers::NONE,
        }],
        ..Default::default()
    };
    let viewer = crate::viewer_3d::Viewer3D::new();
    let (state, detail) = (&mut d.state, &d.detail);
    d.ctx
        .run_ui(input, |ui| {
            state.escape_adding_vertices(ui.ctx(), false, detail, &viewer);
        })
        .textures_delta
        .clear();
    assert!(d.state.adding_vertices.is_none());
    d.frame(Vec::new());
    d.frame(vec![press(pos + Vec2::new(20.0, 0.0), false)]);
    assert_eq!(d.vertices().len(), 1);
}

/// Another image drawn, or a frame that draws none, while the button is down
/// abandons the press (G13), whether it comes up before or after; and while
/// the previous photograph is kept no vertex is drawn over it.
#[test]
fn a_press_on_a_photograph_that_is_replaced_adds_nothing() {
    let new_state = || Drawing::with_a_vertex().state;
    let from = Drawing::new().at().to_panel([300.0, 300.0]);
    assert_a_gap_abandons_a_press(new_state, from, Vec2::new(40.0, 0.0));

    for late in [false, true] {
        let mut d = Drawing::with_a_vertex();
        d.move_to(from);
        d.frame(vec![press(from, true)]);
        let to = from + Vec2::new(40.0, 0.0);
        assert!(new_vertex(&d.move_to(to), from, 1.0).mark);
        let loaded = std::mem::replace(&mut d.photograph, HeldPhotograph::dropped());
        d.shown = 1;
        let kept = d.frame(Vec::new());
        assert_eq!(kept.response.view.unwrap().image.index(), 0, "test setup");
        assert!(!new_vertex(&kept, from, 1.0).mark);
        assert!(!new_vertex(&kept, to, OTHER_OPACITY).mark);
        if late {
            d.photograph = loaded;
            d.frame(Vec::new());
        }
        d.frame(vec![press(to, false)]);
        assert_eq!(d.vertices().len(), 1, "late: {late}");
    }
}

/// An edge is drawn on in another photograph: *Add vertices* stays on, the
/// first vertex there has no tangent to offer and so needs a drag, drawn with
/// no arrow and no line and said in the hint, and the one after it takes a
/// click. Committed and saved, the file holds the edge as drawn.
#[test]
fn an_edge_goes_on_in_another_photograph_and_is_stored() {
    let mut d = Drawing::new();
    // A file stores what it reads of each photograph.
    let dir = tempfile::TempDir::new().unwrap();
    std::fs::write(dir.path().join(".sfm-workspace.json"), "{}").unwrap();
    let base = &mut d.state.scene[0].history.current_mut().base;
    let recon = std::sync::Arc::make_mut(base);
    recon.workspace_dir = dir.path().to_path_buf();
    for image in &recon.image_set.images {
        let grey = image::RgbImage::from_pixel(640, 480, image::Rgb([90, 90, 90]));
        grey.save(dir.path().join(&image.name)).unwrap();
    }
    let progress = sfmtool_core::progress::Progress::none();
    let first = dir.path().join(&recon.image_set.images[0].name);
    let hashed = sfmtool_core::features::sift::xxh128_of_file(&first, &progress);
    let (hash, _) = hashed.unwrap().unwrap();
    let hash = u128::from_str_radix(&hash, 16).unwrap().to_be_bytes();
    recon.point_set.observations = sfmtool_core::ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![hash; 3],
    };

    let start = d.at().to_panel([310.0, 250.0]);
    d.new_edge_from(start);
    d.drag(start, Vec2::new(40.0, 0.0));
    d.click(d.at().to_panel([400.0, 250.0]));

    d.state.select_image(Some(ImageRef::new(d.id, 1)));
    d.shown = 1;
    d.frame(Vec::new());
    let pos = d.at().to_panel([50.0, 60.0]);
    let hovering = d.move_to(pos);
    let shown = new_vertex(&hovering, pos, OTHER_OPACITY);
    assert!(shown.mark && shown.arrow.is_none() && shown.lines_from.is_empty());
    assert_eq!(shown.ticks.len(), 2);
    assert_eq!(
        d.hint(),
        "Drag to add a vertex and its direction: the last vertex is in another image. Esc: stop."
    );
    d.click(pos);
    assert_eq!(d.vertices().len(), 2, "a click had a direction");
    assert!(d.hint().starts_with("A click gives no direction here"));
    d.drag(pos, Vec2::new(0.0, 40.0));
    d.click(d.at().to_panel([50.0, 160.0]));
    let made = d.vertices();

    let label = d.state.focused_edge_label(d.id).unwrap().to_string();
    d.state.commit_bench_annotation(d.id, &label).unwrap();
    let path = dir.path().join("drawn.sfmr");
    d.state.save_node_as(d.id, &path, None).unwrap();
    let read = sfmtool_core::SfmrReconstruction::load(&path, &progress).unwrap();
    let rows = crate::annotations::edge::edge_rows(&read.image_set.annotations);
    let stored = &rows.last().unwrap().vertices;
    assert_eq!(rows.len(), 4);
    let want = [
        (0, [310.0, 250.0], [1.0, 0.0]),
        (0, [400.0, 250.0], [1.0, 0.0]),
        (1, [50.0, 60.0], [0.0, 1.0]),
        (1, [50.0, 160.0], [0.0, 1.0]),
    ];
    assert_eq!((stored.len(), made.len()), (4, 4));
    for (vertex, (image, pixel, tangent)) in stored.iter().zip(want) {
        assert_eq!(vertex.image, image);
        assert!(close(vertex.xy.map(f64::from), pixel), "{vertex:?}");
        assert!(
            close(vertex.tangent_xy.map(f64::from), tangent),
            "{vertex:?}"
        );
        assert!(vertex.surface_left && vertex.surface_right);
    }
}

/// While a background task holds the node a press adds nothing and draws
/// nothing, and the hint gives the reason; adding stays on.
#[test]
fn a_busy_node_takes_no_vertex() {
    let mut d = Drawing::with_a_vertex();
    d.state
        .start_background_task(
            crate::background::Operation::BENCH_FIT,
            d.id,
            Box::new(move |_| crate::background::Finished::Cancelled),
        )
        .unwrap();
    let pos = d.at().to_panel([300.0, 300.0]);
    let hovering = d.move_to(pos);
    assert!(!new_vertex(&hovering, pos, OTHER_OPACITY).mark);
    d.drag(pos, Vec2::new(30.0, 0.0));
    assert_eq!(d.vertices().len(), 1);
    assert!(d.state.adding_vertices.is_some());
    let hint = d.hint();
    assert!(
        hint.starts_with("No vertex can be added now.") && hint.contains("busy"),
        "{hint}"
    );
    assert!(hint.ends_with("running. Esc: stop."), "{hint}");
}

/// The texts the hint of `tool` paints in a panel `width` points wide, and where
/// what is under it begins. They are inside the row.
fn painted_hint(tool: &NewVertexTool, image: ImageRef, width: f32) -> (String, f32) {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            Pos2::ZERO,
            Vec2::new(width, 400.0),
        )),
        ..Default::default()
    };
    let (mut top, mut painted) = (0.0, String::new());
    let mut output = egui::Context::default().run_ui(input, |ui| {
        tool.show_hint(ui, Some(image));
        top = ui.available_rect_before_wrap().top();
    });
    output.textures_delta.clear();
    for clipped in &output.shapes {
        if let egui::Shape::Text(text) = &clipped.shape {
            let rect = text.visual_bounding_rect();
            painted += text.galley.text();
            assert!(rect.right() <= width && rect.bottom() <= top, "{painted}");
            assert!(!text.galley.elided, "{painted}");
        }
    }
    (painted, top)
}

/// A reason that no vertex can be added is shortened where the row does not hold
/// it, and the hint ends in how to stop at every width.
#[test]
fn a_long_reason_leaves_how_to_stop_in_the_hint() {
    let d = Drawing::with_a_vertex();
    let mut tool = NewVertexTool::of(&d.state, d.id).unwrap();
    let why = crate::bench::view_only_sentence("é_scan", ViewOnlyStep::AnnotationEdit);
    tool.refusal = Some(why);
    let image = ImageRef::new(d.id, d.shown);
    let whole = tool.hint(Some(image));
    let mut kept = Vec::new();
    for width in (20..=300).step_by(20).map(|tens| tens as f32 * 10.0) {
        let (painted, _) = painted_hint(&tool, image, width);
        if painted != whole {
            let start = painted.strip_suffix("… Esc: stop.");
            let start = start.unwrap_or_else(|| panic!("{painted:?} at {width}"));
            assert!(whole.starts_with(start), "{painted:?}");
            assert!(start.starts_with("No vertex can be added now."));
        }
        kept.push(painted.len());
    }
    assert!(kept[0] < whole.len(), "nothing was shortened: {kept:?}");
    assert_eq!(kept[kept.len() - 1], whole.len(), "{kept:?}");

    // The hover text has the whole of a shortened hint, and a whole one has none.
    for (width, times) in [(200.0, 1), (3000.0, 0)] {
        let mut form = crate::test_support::FormDriver::new(egui::vec2(width, 400.0));
        let mut draw = |ui: &mut egui::Ui| tool.show_hint(ui, Some(image));
        form.frame(Vec::new(), &mut draw);
        let over = egui::Event::PointerMoved(Pos2::new(12.0, 12.0));
        form.frame(vec![over], &mut draw);
        form.frame(Vec::new(), &mut draw);
        form.frame(Vec::new(), &mut draw);
        let shown = form.texts.iter().filter(|text| **text == whole).count();
        let in_row = usize::from(times == 0);
        assert_eq!(shown, times + in_row, "at {width}: {:?}", form.texts);
    }
}

/// The hint is a row of one height at each panel width, whichever of its texts
/// it shows, from a new edge's start through its first vertex into another
/// photograph and while a task holds the node, so the photograph under it does
/// not move from press to press. Its texts wrap and are cut off nowhere, but
/// for the reason that no vertex can be added.
#[test]
fn the_hint_keeps_its_height() {
    let mut d = Drawing::new();
    let start = d.at().to_panel([310.0, 250.0]);
    d.new_edge_from(start);
    // The narrowest panel, the widths where one text wraps and another does
    // not, and one where none does.
    let widths: Vec<f32> = (20..=100).map(|tens| tens as f32 * 10.0).collect();
    let below = |d: &Drawing, whole: bool| -> Vec<f32> {
        let tool = NewVertexTool::of(&d.state, d.id).unwrap();
        let image = ImageRef::new(d.id, d.shown);
        let text = tool.hint(Some(image));
        let row = |&width: &f32| {
            let (painted, top) = painted_hint(&tool, image, width);
            assert!(!whole || painted == text, "{painted} at {width}");
            top
        };
        widths.iter().map(row).collect()
    };
    let tops = below(&d, true);
    assert!(
        tops[0] > tops[widths.len() - 1],
        "it does not wrap: {tops:?}"
    );
    let same = |d: &Drawing, whole: bool| {
        assert_eq!(below(d, whole), tops, "{}", d.hint());
    };
    let pressed = |d: &mut Drawing, count: usize| {
        assert_eq!(d.vertices().len(), count, "test setup");
        let needed = d.state.adding_vertices.as_ref().unwrap().needed_drag;
        assert_eq!(needed.is_some(), d.hint().starts_with("A click"));
        same(d, true);
    };
    d.click(start);
    pressed(&mut d, 0);
    d.drag(start, Vec2::new(30.0, 0.0));
    pressed(&mut d, 1);
    d.click(start);
    pressed(&mut d, 1);
    d.state.select_image(Some(ImageRef::new(d.id, 1)));
    d.shown = 1;
    d.frame(Vec::new());
    same(&d, true);
    d.click(start);
    pressed(&mut d, 1);
    d.drag(start, Vec2::new(30.0, 0.0));
    pressed(&mut d, 2);
    d.state
        .start_background_task(
            crate::background::Operation::BENCH_FIT,
            d.id,
            Box::new(move |_| crate::background::Finished::Cancelled),
        )
        .unwrap();
    same(&d, false);
}
