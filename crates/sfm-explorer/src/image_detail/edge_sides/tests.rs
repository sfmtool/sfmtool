// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The side controls of Image Detail's toolbar, on the fixture in
//! [`crate::annotations::edge::fixture`]: when they are there, what they show, the
//! step a click asks for, and why they are greyed.

use super::*;
use crate::annotations::edge::fixture::editable_edged_state;
use crate::annotations::EdgeRef;
use crate::click::Click;

/// Run a frame of the controls with `events` and return the step asked for and
/// each control's name, ticked state, whether it is greyed and its centre.
fn frame(
    ctx: &egui::Context,
    controls: &EdgeSidesControls,
    events: Vec<egui::Event>,
) -> (Option<EdgeToolbarGesture>, Vec<Control>, Vec<String>) {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(800.0, 200.0),
        )),
        time: Some(ctx.input(|i| i.time) + 1.0),
        events,
        ..Default::default()
    };
    let mut gesture = None;
    let mut output = ctx.run_ui(input, |ui| {
        ui.horizontal_wrapped(|ui| gesture = controls.show(ui).or(gesture.take()));
    });
    output.textures_delta.clear();
    let texts = crate::test_support::output_texts(&output);
    let update = output.platform_output.accesskit_update.unwrap();
    let mut controls: Vec<Control> = update
        .nodes
        .iter()
        .filter_map(|(_, node)| {
            let b = node.bounds()?;
            let centre = egui::pos2((b.x0 + b.x1) as f32 / 2.0, (b.y0 + b.y1) as f32 / 2.0);
            matches!(
                node.role(),
                egui::accesskit::Role::CheckBox | egui::accesskit::Role::Button
            )
            .then(|| Control {
                name: node.label().unwrap_or_default().to_string(),
                on: node.toggled() == Some(egui::accesskit::Toggled::True),
                greyed: node.is_disabled(),
                centre,
            })
        })
        .collect();
    controls.sort_by(|a, b| a.centre.x.total_cmp(&b.centre.x));
    (gesture, controls, texts)
}

#[derive(Debug)]
struct Control {
    name: String,
    on: bool,
    greyed: bool,
    centre: egui::Pos2,
}

/// The step a click on the control `label` asks for, and the text shown when
/// the pointer rests on it.
fn click(controls: &EdgeSidesControls, label: &str) -> (Option<EdgeStep>, Vec<String>) {
    let (gesture, texts) = asked(controls, label);
    let step = gesture.map(|gesture| match gesture {
        EdgeToolbarGesture::Step { item, step } => {
            assert_eq!(item, "edge #0");
            step
        }
        other => panic!("not a step: {other:?}"),
    });
    (step, texts)
}

/// What a click on the control `label` asks for, and the text shown when the
/// pointer rests on it.
fn asked(controls: &EdgeSidesControls, label: &str) -> (Option<EdgeToolbarGesture>, Vec<String>) {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let (_, drawn, _) = frame(&ctx, controls, Vec::new());
    let pos = drawn.iter().find(|c| c.name == label).unwrap().centre;
    let button = |pressed| egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    let moved = vec![egui::Event::PointerMoved(pos)];
    frame(&ctx, controls, moved);
    let mut texts = Vec::new();
    for _ in 0..3 {
        texts = frame(&ctx, controls, Vec::new()).2;
    }
    let (gesture, ..) = frame(&ctx, controls, vec![button(true), button(false)]);
    (gesture, texts)
}

/// Each control's name, tick and greying, as one frame draws them.
fn drawn(controls: &EdgeSidesControls) -> Vec<(String, bool, bool)> {
    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let (_, drawn, _) = frame(&ctx, controls, Vec::new());
    drawn
        .into_iter()
        .map(|c| (c.name, c.on, c.greyed))
        .collect()
}

fn row(left: (bool, bool), right: (bool, bool), all_greyed: bool) -> Vec<(String, bool, bool)> {
    vec![
        (SURFACE_ON_LEFT_LABEL.into(), left.0, left.1),
        (SURFACE_ON_RIGHT_LABEL.into(), right.0, right.1),
        (SIDES_TO_ALL_VERTICES_LABEL.into(), false, all_greyed),
    ]
}

/// They are there only with an edge item focused, greyed with the reason
/// until a vertex is selected, and then show its flags: a click sets or clears
/// one and keeps the other, and the button gives the edge the pair, each made
/// as one version. The only flag set is greyed with a text that is true of the
/// vertex as it stands, not the step's sentence about the one a click would
/// leave.
#[test]
fn the_side_controls_show_and_set_the_selected_vertexs_flags() {
    let (mut state, id) = editable_edged_state();
    assert_eq!(EdgeSidesControls::of(&state, id), None);
    // `ridge`: a surface on the left at its first two vertices, on both sides
    // at its third.
    let edge = EdgeRef::new(id, 0);
    state.select_annotation(edge);
    assert_eq!(EdgeSidesControls::of(&state, id), None, "a stored edge");
    state.put_annotation_on_bench(edge).unwrap();
    let controls = EdgeSidesControls::of(&state, id).unwrap();
    assert_eq!(drawn(&controls), row((false, true), (false, true), true));
    let (step, texts) = click(&controls, SURFACE_ON_LEFT_LABEL);
    assert_eq!(step, None);
    assert!(
        texts.iter().any(|t| t == NO_VERTEX_SELECTED),
        "no reason shown: {texts:?}"
    );

    // The left alone: it cannot be cleared, and the right can be set.
    state.click_item_vertex(id, 0, Click::Select);
    let controls = EdgeSidesControls::of(&state, id).unwrap();
    assert_eq!(drawn(&controls), row((true, true), (false, false), false));
    let (step, texts) = click(&controls, SURFACE_ON_LEFT_LABEL);
    assert_eq!(step, None);
    let why = "A vertex needs a surface on at least one side, and vertex 0 has one on the left \
               alone. To clear it, tick Surface on right first.";
    assert!(texts.iter().any(|t| t == why), "{texts:?}");

    state.click_item_vertex(id, 2, Click::Select);
    let controls = EdgeSidesControls::of(&state, id).unwrap();
    assert_eq!(drawn(&controls), row((true, false), (true, false), false));
    let left_off = EdgeSides {
        left: false,
        right: true,
    };
    let (step, _) = click(&controls, SURFACE_ON_LEFT_LABEL);
    let want = EdgeStep::SetVertexSides {
        vertex: 2,
        sides: left_off,
    };
    assert_eq!(step, Some(want.clone()));
    state.edit_edge(id, "edge #0", &want);

    // The right alone now: it cannot be cleared, and the left can be set.
    let controls = EdgeSidesControls::of(&state, id).unwrap();
    assert_eq!(drawn(&controls), row((false, false), (true, true), false));
    let (step, texts) = click(&controls, SURFACE_ON_RIGHT_LABEL);
    assert_eq!(step, None);
    let why = "A vertex needs a surface on at least one side, and vertex 2 has one on the right \
               alone. To clear it, tick Surface on left first.";
    assert!(texts.iter().any(|t| t == why), "{texts:?}");
    let why = "Cannot set the sides of vertex 2 of edge #0: vertex 2 has neither side flag set: a \
               vertex states a surface to the left of the edge, to the right, or both.";
    let neither = EdgeStep::SetVertexSides {
        vertex: 2,
        sides: EdgeSides {
            left: false,
            right: false,
        },
    };
    assert_eq!(
        state.step_bench_edge(id, "edge #0", &neither),
        Err(why.to_string()),
        "the step's sentence changed"
    );

    // The left set beside it, the right can be cleared.
    let sides = |left, right| EdgeSides { left, right };
    for (label, want) in [
        (SURFACE_ON_LEFT_LABEL, sides(true, true)),
        (SURFACE_ON_RIGHT_LABEL, sides(true, false)),
        (SURFACE_ON_RIGHT_LABEL, sides(true, true)),
        (SURFACE_ON_LEFT_LABEL, left_off),
    ] {
        let controls = EdgeSidesControls::of(&state, id).unwrap();
        let step = click(&controls, label).0.expect("a live toggle");
        state.edit_edge(id, "edge #0", &step);
        let item = state.bench_edge(id, "edge #0").unwrap();
        assert_eq!(item.as_edge().unwrap().vertices[2].sides, want, "{label}");
    }
    let controls = EdgeSidesControls::of(&state, id).unwrap();

    let versions = state.node(id).unwrap().history.versions().len();
    let (step, _) = click(&controls, SIDES_TO_ALL_VERTICES_LABEL);
    assert_eq!(step, Some(EdgeStep::SetSides(left_off)));
    state.edit_edge(id, "edge #0", &step.unwrap());
    let item = state.bench_edge(id, "edge #0").unwrap();
    let vertices = &item.as_edge().unwrap().vertices;
    assert!(vertices.iter().all(|v| v.sides == left_off));
    let history = &state.node(id).unwrap().history;
    assert_eq!(history.versions().len(), versions + 1);
}

/// While vertices are added the controls are of the next vertex: they show
/// both sides for a new edge, whose *Sides to All Vertices* is greyed, and the
/// last vertex's for an edge, whichever vertex is selected; a click on one
/// chooses the next vertex's flags and changes no vertex, and the button gives
/// the edge's vertices the flags shown. *Add vertices* is greyed with the
/// reason where no edge is focused.
#[test]
fn while_adding_the_side_controls_are_of_the_next_vertex() {
    let (mut state, id) = editable_edged_state();
    let toolbar = EdgeToolbar::of(&state, id);
    assert!(toolbar
        .add_refusal
        .unwrap()
        .starts_with("No edge is being edited."));
    state.new_edge_here(crate::scene::ImageRef::new(id, 0), [40.0, 30.0]);
    let toolbar = EdgeToolbar::of(&state, id);
    assert_eq!((toolbar.adding, toolbar.add_refusal), (true, None));
    let controls = toolbar.sides.unwrap();
    assert_eq!(drawn(&controls), row((true, false), (true, false), true));
    assert_eq!(asked(&controls, SIDES_TO_ALL_VERTICES_LABEL).0, None);
    let sides = |left, right| EdgeSides { left, right };
    assert_eq!(
        asked(&controls, SURFACE_ON_LEFT_LABEL).0,
        Some(EdgeToolbarGesture::NextVertexSides(sides(false, true)))
    );

    // `ridge`: a surface on the left at vertex 0, on both sides at its last.
    state.put_annotation_on_bench(EdgeRef::new(id, 0)).unwrap();
    state.click_item_vertex(id, 0, Click::Select);
    let selected = EdgeSidesControls::of(&state, id).unwrap();
    assert_eq!(drawn(&selected), row((true, true), (false, false), false));
    assert_eq!(EdgeToolbar::of(&state, id).add_refusal, None);
    state.set_adding_vertices(id, true);
    let controls = EdgeSidesControls::of(&state, id).unwrap();
    assert_eq!(drawn(&controls), row((true, false), (true, false), false));
    let (gesture, texts) = asked(&controls, SURFACE_ON_RIGHT_LABEL);
    assert_eq!(
        gesture,
        Some(EdgeToolbarGesture::NextVertexSides(sides(true, false)))
    );
    assert!(texts.iter().any(|t| t == NEXT_VERTEX_LABEL), "{texts:?}");
    assert!(
        texts
            .iter()
            .any(|t| t.contains("the next vertex to be added, vertex 3")),
        "{texts:?}"
    );
    state.set_next_vertex_sides(sides(true, false));
    let controls = EdgeSidesControls::of(&state, id).unwrap();
    assert_eq!(drawn(&controls), row((true, true), (false, false), false));
    assert_eq!(
        click(&controls, SIDES_TO_ALL_VERTICES_LABEL).0,
        Some(EdgeStep::SetSides(sides(true, false)))
    );
}
