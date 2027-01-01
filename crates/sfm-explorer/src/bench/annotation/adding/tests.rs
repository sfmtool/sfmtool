// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Adding vertices without a panel: the steps a press makes, what turns
//! *Add vertices* off, and Escape. The gestures are
//! `image_detail::new_vertex`'s tests.

use super::*;
use crate::annotations::edge::fixture::editable_edged_state;
use crate::annotations::EdgeRef;
use eframe::egui;

fn press(id: ReconId, image: usize, x: f64, tangent: Option<[f64; 2]>) -> VertexPlacement {
    VertexPlacement {
        image: ImageRef::new(id, image),
        pixel: [x, 60.0],
        tangent,
        on_last: false,
    }
}

/// A state adding to a new edge from image 0, with Auto-Commit `auto`.
fn started(auto: bool) -> (AppState, ReconId) {
    let (mut state, id) = editable_edged_state();
    state.set_annotation_auto_commit(auto);
    state.new_edge_here(ImageRef::new(id, 0), [40.0, 60.0]);
    (state, id)
}

/// The vertices of the focused edge.
fn vertices(state: &AppState, id: ReconId) -> Vec<sfmtool_core::bench::EditableEdgeVertex> {
    let label = state.focused_edge_label(id).expect("an edge is focused");
    let item = state.bench_edge(id, label).unwrap();
    item.as_edge().unwrap().vertices.clone()
}

fn versions(state: &AppState) -> usize {
    state.scene[0].history.all_serials().len()
}

fn last_row(state: &AppState) -> (String, bool) {
    let row = state.action_log.entries().last().unwrap();
    (row.text.clone(), row.failed)
}

/// Each vertex is one version, taken back by one undo with adding still on;
/// undoing the first takes the item off the bench and adding with it. A
/// click's tangent is the direction from the vertex before it, and a vertex
/// copies the flags of the one before unless others are chosen for it.
#[test]
fn each_vertex_is_one_version_and_one_undo() {
    let (mut state, id) = started(false);
    let before = versions(&state);
    assert!(
        state.bench(id).unwrap().is_empty(),
        "an item before a vertex"
    );
    state.set_next_vertex_sides(EdgeSides {
        left: false,
        right: true,
    });
    state.place_vertex(press(id, 0, 40.0, Some([0.0, -8.0])));
    state.place_vertex(press(id, 0, 90.0, None));
    state.set_next_vertex_sides(EdgeSides::BOTH);
    state.place_vertex(press(id, 0, 140.0, Some([3.0, 4.0])));
    assert_eq!(versions(&state), before + 3);
    let made: Vec<_> = vertices(&state, id)
        .iter()
        .map(|v| (v.pixel[0], v.tangent, v.sides.left, v.sides.right))
        .collect();
    assert_eq!(
        made,
        [
            (40.0, [0.0, -1.0], false, true),
            (90.0, [1.0, 0.0], false, true),
            (140.0, [0.6, 0.8], true, true),
        ]
    );
    assert_eq!(
        state.next_vertex_sides(state.adding_vertices.as_ref().unwrap()),
        EdgeSides::BOTH
    );
    for left in [2, 1] {
        state.undo(id).unwrap();
        assert_eq!(vertices(&state, id).len(), left);
        assert!(state.adding_vertices.is_some(), "{left} left");
    }
    state.undo(id).unwrap();
    assert!(state.bench(id).unwrap().is_empty());
    assert_eq!(state.adding_vertices, None);
    state.redo(id).unwrap();
    assert_eq!(state.adding_vertices, None, "a redo turned it on");
}

/// A click adds nothing where there is no direction to give: a first vertex,
/// one in an image the last vertex is not in, and one where the last vertex
/// is. It pushes no version and writes no row, and says so to the panel until
/// a vertex is added.
#[test]
fn a_click_with_no_direction_adds_nothing() {
    let (mut state, id) = started(false);
    let try_click = |state: &mut AppState, image: usize, x: f64| {
        let before = (versions(state), state.action_log.entries().len());
        state.place_vertex(press(id, image, x, None));
        let after = (versions(state), state.action_log.entries().len());
        assert_eq!(after, before, "image {image}, x {x}");
        let adding = state.adding_vertices.as_ref().expect("adding stays on");
        assert_eq!(adding.needed_drag, Some(ImageRef::new(id, image)));
    };
    try_click(&mut state, 0, 40.0);
    state.place_vertex(press(id, 0, 40.0, Some([1.0, 0.0])));
    assert_eq!(state.adding_vertices.as_ref().unwrap().needed_drag, None);
    try_click(&mut state, 1, 90.0);
    try_click(&mut state, 0, 40.0);
    assert_eq!(vertices(&state, id).len(), 1);
}

/// With Auto-Commit ticked the second vertex appends the row, and each later
/// one, and each undo, changes that row.
#[test]
fn auto_commit_stores_the_edge_from_its_second_vertex() {
    let (mut state, id) = started(true);
    let stored = |state: &AppState| {
        let node = state.node(id).unwrap();
        crate::annotations::edge::edge_rows(node.edited().annotations())
            .get(3)
            .map(|row| row.vertices.len())
    };
    state.place_vertex(press(id, 0, 40.0, Some([1.0, 0.0])));
    assert_eq!(stored(&state), None);
    state.place_vertex(press(id, 0, 90.0, None));
    assert_eq!(stored(&state), Some(2));
    state.place_vertex(press(id, 1, 50.0, Some([1.0, 0.0])));
    assert_eq!(stored(&state), Some(3));
    assert!(state.adding_vertices.is_some());
    state.undo(id).unwrap();
    assert_eq!(stored(&state), Some(2));
    assert!(state.adding_vertices.is_some());
}

/// *New Edge from Here* unfocuses the focused item, puts nothing on the bench
/// and selects nothing else. It is refused, as one failed row, on a view-only
/// bench.
#[test]
fn a_new_edge_puts_nothing_on_the_bench() {
    let (mut state, id) = editable_edged_state();
    state.put_annotation_on_bench(EdgeRef::new(id, 1)).unwrap();
    let before = versions(&state);
    state.set_adding_vertices(id, true);
    state.new_edge_here(ImageRef::new(id, 0), [40.0, 60.0]);
    assert_eq!(state.focused_item(), None);
    assert_eq!(versions(&state), before);
    let adding = state.adding_vertices_in(id).unwrap();
    assert!(matches!(adding.to, AddingTo::New { .. }));

    let (mut state, id) = crate::annotations::edge::fixture::edged_state();
    state.new_edge_here(ImageRef::new(id, 0), [40.0, 60.0]);
    assert_eq!(state.adding_vertices, None);
    let (text, failed) = last_row(&state);
    assert!(
        failed && text.ends_with("then start the edge again."),
        "{text}"
    );
}

/// The toggle with no item focused starts a new edge with no place marked for its
/// first vertex, which is then wherever the press is, and raises Image Detail. With
/// a measurement focused it does nothing. *New Edge from Here* leaves Image Detail
/// in front and opens Annotation View beside it where that is closed.
#[test]
fn the_toggle_starts_a_new_edge_and_raises_image_detail() {
    let (mut state, id) = editable_edged_state();
    state.show_panel(Tab::Viewer3D);
    assert!(!state.panel_is_in_front(Tab::ImageDetail), "test setup");
    state.toggle_adding_vertices(id, true);
    assert!(state.starts_new_edge(id));
    assert!(state.panel_is_in_front(Tab::ImageDetail));
    assert!(state.bench(id).unwrap().is_empty());
    state.place_vertex(press(id, 1, 70.0, Some([0.0, 1.0])));
    assert!(!state.starts_new_edge(id) && state.adding_vertices.is_some());
    assert_eq!(vertices(&state, id)[0].pixel, [70.0, 60.0]);
    state.toggle_adding_vertices(id, false);
    assert_eq!(state.adding_vertices, None);

    let (mut state, id) = started(false);
    state.set_adding_vertices(id, false);
    state.hide_panel(Tab::AnnotationView);
    state.show_panel(Tab::ImageDetail);
    state.new_edge_here(ImageRef::new(id, 0), [40.0, 60.0]);
    assert!(state.is_panel_open(Tab::AnnotationView));
    assert!(state.panel_is_in_front(Tab::ImageDetail));

    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    let measurement = crate::annotations::DistanceRef::new(id, 0);
    state.put_annotation_on_bench(measurement).unwrap();
    state.set_adding_vertices(id, true);
    assert_eq!(state.adding_vertices, None);
}

/// Everything that turns *Add vertices* off, for an edge with a vertex and for
/// one without: its own click, another focused item, the item unfocused or
/// discarded, another reconstruction selected, this one closed, and Image
/// Detail closed. Another image of the same reconstruction leaves it on, and
/// so does Image Detail behind another tab. Each change is one row.
#[test]
fn what_turns_adding_off() {
    type Do = fn(&mut AppState, ReconId);
    let cases: [(&str, bool, Do); 9] = [
        ("its own click", false, |s, id| {
            s.set_adding_vertices(id, false)
        }),
        ("another item", false, |s, id| {
            s.put_annotation_on_bench(EdgeRef::new(id, 1)).unwrap();
        }),
        ("unfocused", false, |s, _| s.unfocus_bench_item()),
        ("discarded", false, |s, id| {
            if let Some(label) = s.focused_edge_label(id).map(str::to_string) {
                s.discard_bench_item(id, &label).unwrap();
            } else {
                s.set_adding_vertices(id, false);
            }
        }),
        ("another reconstruction", false, |s, _| {
            let recon = crate::annotations::edge::fixture::editable_edged_reconstruction();
            let path = std::path::Path::new("other.sfmr");
            let other = s.append_node(crate::scene::SceneNode::from_path(path, recon));
            s.select_recon(other);
        }),
        ("closed", false, |s, id| s.close_node(id).unwrap()),
        ("the panel closed", false, |s, _| {
            s.hide_panel(Tab::ImageDetail)
        }),
        ("another image", true, |s, id| {
            s.select_image(Some(ImageRef::new(id, 2)))
        }),
        ("the panel behind", true, |s, _| s.show_panel(Tab::Viewer3D)),
    ];
    for (case, stays, change) in cases {
        for with_a_vertex in [false, true] {
            let (mut state, id) = started(false);
            if with_a_vertex {
                state.place_vertex(press(id, 0, 40.0, Some([1.0, 0.0])));
            } else if case == "unfocused" {
                continue;
            }
            change(&mut state, id);
            state.settle_adding_vertices();
            let on = state.adding_vertices.is_some();
            assert_eq!(on, stays, "{case}, a vertex: {with_a_vertex}");
            let mut rows = state.action_log.entries();
            let said = rows.any(|row| row.text == "Add vertices off");
            assert_eq!(said, !stays, "{case}, a vertex: {with_a_vertex}");
        }
    }
}

/// Escape turns it off and is taken, so nothing else reads that press; a
/// second press is not. The key is left to an open dialog, to a field with the
/// keyboard, and to what is in front of a hidden Image Detail.
#[test]
fn escape_turns_adding_off_and_does_nothing_else() {
    let ctx = egui::Context::default();
    let (detail, viewer) = (ImageDetail::new(), Viewer3D::new());
    // Run one frame with Escape pressed, and say whether anything after the
    // toggle still reads it.
    let escape = |state: &mut AppState, field: bool| {
        let input = || egui::RawInput {
            events: vec![egui::Event::Key {
                key: egui::Key::Escape,
                physical_key: None,
                pressed: true,
                repeat: false,
                modifiers: egui::Modifiers::NONE,
            }],
            ..Default::default()
        };
        let mut text = String::new();
        if field {
            for _ in 0..2 {
                ctx.run_ui(Default::default(), |ui| {
                    ui.text_edit_singleline(&mut text).request_focus();
                })
                .textures_delta
                .clear();
            }
        }
        let mut left = false;
        let keyboard_taken = ctx.egui_wants_keyboard_input();
        assert_eq!(keyboard_taken, field, "test setup");
        ctx.run_ui(input(), |ui| {
            state.escape_adding_vertices(ui.ctx(), keyboard_taken, &detail, &viewer);
            left = ui.input(|i| i.key_pressed(egui::Key::Escape));
            if field {
                ui.text_edit_singleline(&mut text);
            }
        })
        .textures_delta
        .clear();
        left
    };
    let (mut state, _) = started(false);
    state.show_panel(Tab::ImageDetail);
    assert!(escape(&mut state, true), "taken from the field");
    assert!(state.adding_vertices.is_some());
    ctx.run_ui(Default::default(), |_| {})
        .textures_delta
        .clear();
    state.open_goto_point();
    assert!(escape(&mut state, false), "taken from the dialog");
    assert!(state.adding_vertices.is_some());
    state.goto_point = Default::default();
    state.show_panel(Tab::Viewer3D);
    assert!(escape(&mut state, false), "taken with the panel hidden");
    assert!(state.adding_vertices.is_some());
    state.show_panel(Tab::ImageDetail);
    assert!(!escape(&mut state, false), "read again");
    assert_eq!(state.adding_vertices, None);
    assert!(escape(&mut state, false), "taken with nothing to turn off");
}

/// Escape is a held press's, in whichever panel it began: with a button down,
/// and in the frame it comes up, the key is left for what the press is of, and
/// *Add vertices* stays on.
#[test]
fn escape_is_left_to_a_press_held_elsewhere() {
    let key = || egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    };
    let pos = egui::pos2(50.0, 50.0);
    let button = |button, pressed| egui::Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    use egui::PointerButton::{Middle, Primary, Secondary};
    for (which, comes_up) in [
        (Primary, false),
        (Primary, true),
        (Middle, false),
        (Secondary, false),
    ] {
        let case = format!("{which:?}, up {comes_up}");
        let (mut state, _) = started(false);
        state.show_panel(Tab::ImageDetail);
        let (detail, viewer) = (ImageDetail::new(), Viewer3D::new());
        let ctx = egui::Context::default();
        let mut frame = |events: Vec<egui::Event>| {
            let input = egui::RawInput {
                events,
                ..Default::default()
            };
            let mut read = false;
            ctx.run_ui(input, |ui| {
                state.escape_adding_vertices(ui.ctx(), false, &detail, &viewer);
                read = ui.input(|i| i.key_pressed(egui::Key::Escape));
            })
            .textures_delta
            .clear();
            (read, state.adding_vertices.is_some())
        };
        frame(vec![egui::Event::PointerMoved(pos), button(which, true)]);
        let mut events = vec![key()];
        if comes_up {
            events.push(button(which, false));
        }
        assert_eq!(frame(events), (true, true), "{case}");
        frame(vec![button(which, false)]);
        assert_eq!(frame(vec![key()]), (false, false), "{case}, released");
    }
}
