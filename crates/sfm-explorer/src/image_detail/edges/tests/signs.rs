// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The signs of vertices in another image: which vertices have one, where it
//! is drawn, and what a click on it and its hover text do.

use super::super::super::measurements::tests::press;
use super::*;

/// The signs drawn in one frame at `at`, by the centre of each one's ground.
fn signs(layer: &EdgeLayer, at: &Placement) -> Vec<Pos2> {
    let ctx = egui::Context::default();
    let input = egui::RawInput {
        screen_rect: Some(at.panel_rect),
        ..Default::default()
    };
    let mut output = ctx.run_ui(input, |ui| {
        layer.draw(ui.painter(), at, false, None);
    });
    output.textures_delta.clear();
    output
        .shapes
        .into_iter()
        .filter_map(|clipped| match clipped.shape {
            egui::Shape::Rect(rect) if rect.fill == SIGN_GROUND => Some(rect.rect.center()),
            _ => None,
        })
        .collect()
}

/// The neighbour a press at `pos` names, by its index and image.
fn named(layer: &EdgeLayer, at: &Placement, pos: Pos2) -> Option<(usize, usize)> {
    match layer.sign_target(at, pos)? {
        Target::EdgeSign { neighbour, .. } => Some((neighbour.index, neighbour.image.index())),
        _ => None,
    }
}

/// `sill` goes from image 0 to image 1 and back: its vertices either side have
/// a sign each, beyond the arrow for the next vertex and behind the vertex for
/// the one before, on a stored edge with *Edge vertex annotations* off as
/// well; the one in image 1 has both. The distances are in points of the
/// panel, so a zoom changes none.
#[test]
fn a_vertex_beside_one_in_another_image_has_a_sign() {
    let (mut state, id) = state_with_edges();
    state.select_annotation(EdgeRef::new(id, 0));
    let (layer, fitted) = built(&state, false);
    for zoom in [1.0, 2.5] {
        let at = Placement {
            scale: fitted.scale * zoom,
            image_rect: egui::Rect::from_min_size(
                fitted.image_rect.min - Vec2::splat(100.0 * (zoom - 1.0)),
                fitted.image_rect.size() * zoom,
            ),
            panel_rect: fitted.panel_rect.expand(600.0),
            ..fitted
        };
        // Vertex 1 at (200, 100) heads down, and vertex 3 at (300, 400) along
        // (0.6, 0.8).
        let next = at.to_panel([200.0, 100.0]) + Vec2::new(0.0, 44.0);
        let previous = at.to_panel([300.0, 400.0]) - Vec2::new(0.6, 0.8) * 28.0;
        let drawn = signs(&layer, &at);
        assert_eq!(drawn.len(), 2, "{drawn:?}");
        assert!(drawn[0].distance(next) < 0.01 && drawn[1].distance(previous) < 0.01);
        assert_eq!(named(&layer, &at, next), Some((2, 1)));
        assert_eq!(named(&layer, &at, previous), Some((2, 1)));
        assert_eq!(named(&layer, &at, next + Vec2::new(10.0, 0.0)), None);
        let there = Placement {
            image: ImageRef::new(id, 1),
            ..at
        };
        let middle = there.to_panel([150.0, 150.0]);
        let drawn = signs(&layer, &there);
        assert_eq!(drawn.len(), 2);
        assert_eq!(named(&layer, &there, middle + Vec2::X * 44.0), Some((3, 0)));
        assert_eq!(named(&layer, &there, middle - Vec2::X * 28.0), Some((1, 0)));
    }
}

/// A sign that would be outside the panel is turned about its vertex into it,
/// off the vertex's other sign, for a vertex at each corner and side heading
/// any way; and a vertex outside the panel has none.
#[test]
fn a_sign_is_drawn_whole_inside_the_panel() {
    let panel = egui::Rect::from_min_size(Pos2::ZERO, Vec2::new(300.0, 200.0));
    let neighbour = Neighbour {
        index: 0,
        image: 1,
        pixel: [0.0; 2],
    };
    for (x, y) in [
        (3.0, 3.0),
        (297.0, 3.0),
        (150.0, 197.0),
        (3.0, 100.0),
        (297.0, 197.0),
    ] {
        for heading in 0..16 {
            let along = Vec2::angled(heading as f32 * std::f32::consts::TAU / 16.0);
            let vertex = DrawnVertex {
                index: 1,
                pixel: [0.0; 2],
                tangent: [along.x, along.y],
                left: true,
                right: true,
                elsewhere: [Some(neighbour); 2],
            };
            let pos = Pos2::new(x, y);
            let signs: Vec<_> = vertex.signs(pos, panel).collect();
            assert_eq!(signs.len(), 2);
            for sign in &signs {
                let ground =
                    egui::Rect::from_center_size(sign.pos, Vec2::splat(2.0 * SIGN_HALF_SIZE));
                assert!(
                    panel.contains_rect(ground),
                    "{sign:?} for {pos:?} {along:?}"
                );
                assert!(sign.pos.distance(pos) > 27.0);
            }
            assert!(signs[0].pos.distance(signs[1].pos) > 2.0 * SIGN_HALF_SIZE);
            assert_eq!(vertex.signs(pos - Vec2::splat(300.0), panel).count(), 0);
        }
    }
}

/// Resting on a sign shows the pointing hand and names the other image; a
/// click on it shows that image and selects the neighbouring vertex, of the
/// focused item and of a stored edge; and a drag from it moves nothing. A Ctrl
/// press is not its own.
#[test]
fn a_click_on_a_sign_shows_the_other_image() {
    for item in [true, false] {
        let (mut state, id) = state_with_edges();
        let edge = EdgeRef::new(id, 0);
        if item {
            state.put_annotation_on_bench(edge).unwrap();
        } else {
            state.select_annotation(edge);
        }
        let photograph = pyramid();
        let (mut detail, ctx) = settled(&state, &photograph);
        let at = placement(&state, &detail);
        let sign = at.to_panel([200.0, 100.0]) + Vec2::new(0.0, 44.0);
        let moved = vec![egui::Event::PointerMoved(sign)];
        frame(&mut detail, &ctx, &state, &photograph, moved);
        let hovered = frame(&mut detail, &ctx, &state, &photograph, Vec::new());
        assert_eq!(hovered.cursor, egui::CursorIcon::PointingHand);
        let text = "The edge goes on in image_001.jpg, at vertex 2. Click to show it.";
        assert!(
            hovered.texts.iter().any(|t| t == text),
            "{:?}",
            hovered.texts
        );

        let dragged = gestures(drag(
            &mut detail,
            &ctx,
            &state,
            &photograph,
            sign,
            Vec2::new(40.0, 0.0),
        ));
        assert_eq!(dragged, []);
        assert_eq!(detail.pan, Vec2::ZERO);

        let ctrl = egui::Modifiers {
            ctrl: true,
            command: true,
            ..Default::default()
        };
        frame(
            &mut detail,
            &ctx,
            &state,
            &photograph,
            vec![
                egui::Event::ModifiersChanged(ctrl),
                egui::Event::PointerMoved(sign),
                egui::Event::PointerButton {
                    pos: sign,
                    button: egui::PointerButton::Primary,
                    pressed: true,
                    modifiers: ctrl,
                },
            ],
        );
        assert_eq!(detail.measurement_press, None, "a Ctrl press was taken");
        let up = vec![
            egui::Event::ModifiersChanged(Default::default()),
            press(sign, false),
        ];
        frame(&mut detail, &ctx, &state, &photograph, up);

        let clicked = gestures(click(&mut detail, &ctx, &state, &photograph, sign, 1));
        let [MeasurementGesture::SelectVertex(of, vertex, Click::Select)] = clicked.as_slice()
        else {
            panic!("{clicked:?}");
        };
        assert_eq!(*of, (!item).then_some(edge));
        match of {
            Some(edge) => state.click_vertex(*edge, vertex.index, Click::Select),
            None => state.click_item_vertex(id, vertex.index, Click::Select),
        }
        assert_eq!(state.selected_image, Some(ImageRef::new(id, 1)));
        assert_eq!(state.selected_annotation_vertex(), Some(2));
        assert_eq!(state.focused_edge_label(id).is_some(), item);
    }
}
