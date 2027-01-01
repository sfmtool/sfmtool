// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The vertices of other images in headless frames of Image Detail: which are
//! drawn and how, where the signs are left, what a press on one does, its menu
//! entry, and how often they are projected.

use super::super::super::measurements::tests::{frame_of, frame_on, press};
use super::*;
use crate::annotations::distance::fixture::{measured_reconstruction, project, POINTS, SKY};
use crate::image_detail::BenchMenu;
use crate::test_support::HeldPhotograph;

/// The edge of these tests, by the image of each vertex and the point whose patch
/// it is on, a quarter of the patch above its centre, so with a surface on the right
/// of an edge that heads right:
///
/// | # | Image | On the patch of |
/// |---|---|---|
/// | 0 | 1 | point 2, at x = -1.5 |
/// | 1 | 0 | point 0, at the origin |
/// | 2 | 1 | point 1, at x = 1.5 |
/// | 3 | 1 | point 0 |
/// | 4 | 1 | none: (5, 5), which no patch holds |
/// | 5 | 1 | the point at infinity |
const PLACES: [(usize, Option<usize>); 6] = [
    (1, Some(2)),
    (0, Some(0)),
    (1, Some(1)),
    (1, Some(0)),
    (1, None),
    (1, Some(SKY as usize)),
];

/// Where a vertex on the patch of `point` lands in image `image`.
fn seen(image: usize, point: usize) -> [f64; 2] {
    let recon = measured_reconstruction(Some("m"));
    let (xyz, w) = match POINTS.get(point) {
        Some(&[x, y, z]) => ([x, y + 0.1, z], 1.0),
        None => ([0.0, 0.01, -1.0], 0.0),
    };
    project(&recon, image, xyz.into(), w).map(f64::from)
}

/// Vertex `index` of that edge as the file stores it.
fn vertex_of(index: usize) -> EdgeVertex {
    let (image, point) = PLACES[index];
    let xy = point.map_or([5.0; 2], |point| seen(image, point));
    vertex(
        image as u32,
        xy.map(|v| v as f32),
        [1.0, 0.0],
        (false, true),
    )
}

/// The fixture storing that edge.
fn state() -> (AppState, ReconId) {
    let vertices = std::array::from_fn::<_, { PLACES.len() }, _>(vertex_of);
    let (mut state, id) = state_storing(&[EdgeAnnotationRow {
        vertices: vertices.to_vec(),
        label: "border".into(),
    }]);
    state.set_annotation_auto_commit(false);
    (state, id)
}

fn state_with_the_item() -> (AppState, ReconId) {
    let (mut state, id) = state();
    state.put_annotation_on_bench(EdgeRef::new(id, 0)).unwrap();
    (state, id)
}

/// The panel's edges for image `image`, as a frame on it makes them.
fn shown(state: &AppState, image: usize) -> (EdgeLayerCache, Placement) {
    let id = state.scene[0].id;
    let image = ImageRef::new(id, image);
    let mut cache = EdgeLayerCache::default();
    cache.update(state, id, state.feature_display.show_all_edges);
    cache.project(&state.scene[0].edited().base.image_set, image);
    let at = Placement {
        image,
        ..placement(state, &super::super::super::ImageDetail::new())
    };
    (cache, at)
}

/// The indices of the vertices projected into image `image` and of the lines
/// to them, of the topmost edge that has any: the item where there is one.
fn projected(state: &AppState, image: usize) -> Option<(Vec<usize>, Vec<usize>)> {
    let (cache, at) = shown(state, image);
    let edge = cache.layer().projected_into(&at).last()?;
    Some((
        edge.vertices.iter().map(|v| v.index).collect(),
        edge.lines.iter().map(|line| line.first).collect(),
    ))
}

/// Of the edge on the bench every vertex with a position is projected, with the
/// lines between them, also into an image that none of its vertices is in. Of a
/// stored edge, selected or not, only the neighbours of the vertices in the image
/// are, and nothing where it has none there.
#[test]
fn the_edited_edge_shows_every_vertex_and_a_stored_one_its_neighbours() {
    let (mut state, id) = state_with_the_item();
    let here = Some((vec![0, 2, 3, 5], vec![0, 1, 2]));
    assert_eq!(projected(&state, 0), here);
    let nowhere = Some((vec![0, 1, 2, 3, 5], vec![0, 1, 2]));
    assert_eq!(projected(&state, 2), nowhere);
    state.unfocus_bench_item();
    let neighbours = Some((vec![0, 2], vec![0, 1]));
    for (selected, show_all) in [(true, false), (true, true), (false, true)] {
        state.select_annotation(EdgeRef::new(id, 0));
        if !selected {
            state.click_annotation(EdgeRef::new(id, 0), Click::Toggle);
        }
        state.feature_display.show_all_edges = show_all;
        assert_eq!(projected(&state, 0), neighbours, "{selected} {show_all}");
        assert_eq!(projected(&state, 2), None, "{selected} {show_all}");
    }
    state.feature_display.show_all_edges = false;
    assert_eq!(projected(&state, 0), None, "Show all edges is off");
}

/// Each is where the image's own camera sees its position, one at infinity where
/// it sees its direction; and an image with no pose shows none.
#[test]
fn a_vertex_is_drawn_where_its_position_projects() {
    let (mut state, _) = state_with_the_item();
    let (cache, at) = shown(&state, 0);
    for v in &cache.layer().projected_into(&at)[0].vertices {
        let want = seen(0, PLACES[v.index].1.unwrap());
        let off = (v.pixel[0] - want[0]).hypot(v.pixel[1] - want[1]);
        assert!(off < 0.01, "vertex {} is off by {off}", v.index);
        assert_eq!(v.own_image, 1);
    }
    let base = &mut state.scene[0].history.current_mut().base;
    let image = &mut std::sync::Arc::make_mut(base).image_set.images[0];
    image.translation_xyz = nalgebra::Vector3::repeat(f64::NAN);
    assert_eq!(projected(&state, 0), None);
}

/// What a frame draws in `color`: its rings, its dots and its lines.
fn drawn_in_color(shapes: &[egui::Shape], color: Color32) -> (Vec<(Pos2, f32)>, usize, usize) {
    let (mut rings, mut dots, mut lines) = (Vec::new(), 0, 0);
    for shape in shapes {
        match shape {
            egui::Shape::Circle(c) if c.stroke.color == color => rings.push((c.center, c.radius)),
            egui::Shape::Circle(c) if c.fill == color => dots += 1,
            egui::Shape::LineSegment { stroke, .. } if stroke.color == color => lines += 1,
            egui::Shape::Path(path) if path.fill == color => lines += 1,
            _ => {}
        }
    }
    (rings, dots, lines)
}

/// What is projected is drawn at 0.6 of the edge's own opacity: a ring with no
/// dot, larger on the selected vertex, and the lines, with no arrows or ticks,
/// whatever *Edge vertex annotations* says. The vertex of the image shown is at
/// the full strength, and so is a line between two of them alone.
#[test]
fn a_projected_mark_is_a_fainter_ring() {
    let (mut state, id) = state_with_the_item();
    let photograph = pyramid();
    let color = crate::bench::verdict_color(sfmtool_core::bench::Verdict::In);
    let faint = color.gamma_multiply(0.6);
    for annotated in [true, false] {
        state.feature_display.show_edge_vertex_annotations = annotated;
        let (mut detail, ctx) = settled(&state, &photograph);
        let at = placement(&state, &detail);
        let shapes = frame(&mut detail, &ctx, &state, &photograph, Vec::new()).shapes;
        let (rings, dots, lines) = drawn_in_color(&shapes, faint);
        let want: Vec<_> = [2, 1, 0, SKY as usize]
            .map(|point| at.to_panel(seen(0, point)))
            .to_vec();
        assert_eq!(rings.len(), 4);
        for ((pos, radius), want) in rings.iter().zip(want) {
            assert!(pos.distance(want) < 0.05 && *radius == 5.0, "{rings:?}");
        }
        assert_eq!((dots, lines), (0, 3));
        let (rings, dots, lines) = drawn_in_color(&shapes, color);
        assert_eq!((rings.len(), dots), (1, 1));
        // Its shaft, its tick and its arrow head.
        assert_eq!(lines, 3, "no line at the full strength");
    }
    state.click_projected_vertex(id, None, 2, Click::Select);
    let (mut detail, ctx) = settled(&state, &photograph);
    let shapes = frame(&mut detail, &ctx, &state, &photograph, Vec::new()).shapes;
    let radii = drawn_in_color(&shapes, faint).0;
    assert_eq!(
        radii.iter().map(|r| r.1).collect::<Vec<_>>(),
        [5.0, 8.0, 5.0, 5.0]
    );
}

/// A stored edge that is not the selected one is dimmed, and what is projected
/// of it is that much fainter again.
#[test]
fn a_projected_mark_of_a_dimmed_edge_is_fainter_again() {
    let (mut state, _) = state();
    state.feature_display.show_all_edges = true;
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    let shapes = frame(&mut detail, &ctx, &state, &photograph, Vec::new()).shapes;
    let [r, g, b] = STORED_RGB;
    let dimmed = Color32::from_rgb(r, g, b).gamma_multiply(OTHER_OPACITY);
    let (rings, dots, lines) = drawn_in_color(&shapes, dimmed.gamma_multiply(0.6));
    assert_eq!((rings.len(), dots, lines), (2, 0, 2));
}

/// A vertex whose neighbour is drawn where it projects has no sign for it, and
/// one whose neighbour has no position or is outside the photograph keeps it.
#[test]
fn a_sign_is_left_only_where_the_neighbour_is_not_drawn() {
    let signs = |state: &AppState, image: usize, index: usize| {
        let (cache, at) = shown(state, image);
        let edges = cache.layer().edges_at(&at);
        let edge = edges.last().unwrap();
        let vertex = edge.vertices().iter().find(|v| v.index == index).unwrap();
        let pos = at.to_panel(vertex.pixel);
        let signs: Vec<_> = edge.signs(vertex, pos, at.panel_rect).collect();
        for sign in &signs {
            let named = cache.layer().sign_target(&at, sign.pos);
            assert!(matches!(named, Some(Target::EdgeSign { .. })), "{named:?}");
        }
        signs.iter().map(|s| s.neighbour.index).collect::<Vec<_>>()
    };
    let (mut state, id) = state_with_the_item();
    assert!(signs(&state, 0, 1).is_empty());
    // Vertex 2 put where nothing is read.
    let step = EdgeStep::MoveVertex {
        vertex: 2,
        image: 1,
        pixel: [5.0, 5.0],
        tangent: None,
    };
    state.step_bench_edge(id, "edge #0", &step).unwrap();
    assert_eq!(signs(&state, 0, 1), [2]);
    // Image 0 turned away, so that it sees neither neighbour.
    let (mut state, _) = state_with_the_item();
    let base = &mut state.scene[0].history.current_mut().base;
    let image = &mut std::sync::Arc::make_mut(base).image_set.images[0];
    image.translation_xyz.z += 1000.0;
    assert_eq!(signs(&state, 0, 1), [2, 0]);
}

/// The mark of vertex `index` as a press on it where it projects names it.
fn target(state: &AppState, index: usize) -> VertexTarget {
    let (image, point) = PLACES[index];
    VertexTarget {
        index,
        image: ImageRef::new(state.scene[0].id, image),
        pixel: point
            .map_or([5.0; 2], |point| seen(image, point))
            .map(|v| f64::from(v as f32)),
        tip: false,
        projected: true,
    }
}

/// A click on a projected mark asks to select its vertex, a double-click to look
/// through its own image, and a drag from it for nothing, on the focused item and
/// on a stored edge; the pointer over it is a hand, which no handle has, and the
/// hover text names the photograph the vertex is placed in. A click on a
/// projected line is one on the edge.
#[test]
fn a_press_on_a_projected_mark_is_one_on_its_vertex() {
    let photograph = pyramid();
    for item in [true, false] {
        let (state, id) = if item {
            state_with_the_item()
        } else {
            let (mut state, id) = state();
            state.select_annotation(EdgeRef::new(id, 0));
            (state, id)
        };
        let edge = (!item).then(|| EdgeRef::new(id, 0));
        let (mut detail, ctx) = settled(&state, &photograph);
        let at = placement(&state, &detail);
        let mark = at.to_panel(seen(0, 1));
        let vertex = target(&state, 2);
        let mut asked =
            |times| gestures(click(&mut detail, &ctx, &state, &photograph, mark, times));
        let select = MeasurementGesture::SelectVertex(edge, vertex, Click::Select);
        assert_eq!(asked(1), [select]);
        let look = MeasurementGesture::LookThroughVertex(edge, vertex);
        assert_eq!(asked(2).last(), Some(&look));

        let (mut detail, ctx) = settled(&state, &photograph);
        let hovered = frame(
            &mut detail,
            &ctx,
            &state,
            &photograph,
            vec![egui::Event::PointerMoved(mark)],
        );
        assert_eq!(hovered.cursor, egui::CursorIcon::PointingHand);
        let text = "Vertex 2, placed in image_001.jpg";
        assert!(
            hovered.texts.iter().any(|t| t.ends_with(text)),
            "{:?}",
            hovered.texts
        );
        let by = egui::vec2(40.0, 30.0);
        let pan = detail.pan;
        let dragged = drag(&mut detail, &ctx, &state, &photograph, mark, by);
        assert!(gestures(dragged).is_empty());
        assert_eq!(detail.pan, pan, "the press is the mark's");

        let along = mark + (at.to_panel(seen(0, 0)) - mark) * 0.5;
        let on_line = shown(&state, 0).0.layer().line_target(&at, along);
        assert_eq!(on_line, Some(Target::Edge { edge, vertex: None }));
    }
}

/// Where a vertex of the image shown and a projected one are close together, a
/// press inside the ring of the first is that one's, though the other is nearer,
/// and one outside it is the nearest's.
#[test]
fn a_press_in_the_ring_of_a_vertex_of_the_image_takes_it() {
    let (mut state, id) = state_with_the_item();
    let (_, at) = shown(&state, 0);
    // Vertex 1 set 8 panel points left of where vertex 2 is projected.
    let other = at.to_panel(seen(0, 1));
    let step = EdgeStep::MoveVertex {
        vertex: 1,
        image: 0,
        pixel: at.to_image(other - egui::vec2(8.0, 0.0)),
        tangent: None,
    };
    state.step_bench_edge(id, "edge #0", &step).unwrap();
    let (cache, at) = shown(&state, 0);
    let taken = |x: f32| match cache.layer().mark_target(&at, other + egui::vec2(x, 0.0)) {
        Some(Target::Edge {
            vertex: Some(v), ..
        }) => (v.index, v.projected),
        taken => panic!("{taken:?}"),
    };
    assert_eq!(taken(-3.5), (1, false), "in its ring, and nearer the other");
    assert_eq!(taken(-2.5), (2, true), "outside its ring");
    assert_eq!(taken(-8.0), (1, false));
}

/// A frame projects once for each image shown and each change of what the layer
/// reads: not for a pan, a zoom, a selected vertex or a frame in between.
#[test]
fn the_edges_are_projected_once_for_an_image_and_a_version() {
    let (mut state, id) = state_with_the_item();
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    let mut projections = |state: &AppState, image: usize, zoom: f32| {
        detail.zoom = zoom;
        for _ in 0..3 {
            frame_of(&mut detail, &ctx, state, image, &photograph, Vec::new());
        }
        detail.edges.projections
    };
    assert_eq!(projections(&state, 0, 1.0), 1);
    assert_eq!(projections(&state, 0, 3.0), 1, "a zoom");
    state.click_projected_vertex(id, None, 2, Click::Select);
    assert_eq!(projections(&state, 0, 1.0), 1, "a selected vertex");
    assert_eq!(projections(&state, 1, 1.0), 2, "another image");
    let step = EdgeStep::SetSides(EdgeSides {
        left: true,
        right: false,
    });
    state.step_bench_edge(id, "edge #0", &step).unwrap();
    assert_eq!(projections(&state, 1, 1.0), 3, "a step");
}

/// A version in which the image shown has another pose or camera draws
/// the vertices where they are then, and an undo where they were.
#[test]
fn a_changed_camera_projects_the_edges_again() {
    type Change = fn(&mut ImageSet);
    let changes: [(&str, Change); 2] = [
        ("the pose", |set| set.images[0].translation_xyz.x += 0.2),
        ("the camera", |set| {
            let camera = set.images[0].camera_index as usize;
            set.cameras[camera].model = match set.cameras[camera].model.clone() {
                sfmtool_core::CameraModel::SimplePinhole {
                    focal_length,
                    principal_point_x,
                    principal_point_y,
                } => sfmtool_core::CameraModel::SimplePinhole {
                    focal_length: focal_length * 1.1,
                    principal_point_x,
                    principal_point_y,
                },
                other => panic!("test setup: {other:?}"),
            };
        }),
    ];
    for (what, change) in changes {
        let (mut state, id) = state_with_the_item();
        let mut cache = EdgeLayerCache::default();
        let mut pixels = |state: &AppState| -> Vec<[f64; 2]> {
            let (_, at) = shown(state, 0);
            cache.update(state, id, false);
            cache.project(&state.scene[0].edited().base.image_set, at.image);
            let edge = &cache.layer().projected_into(&at)[0];
            edge.vertices.iter().map(|v| v.pixel).collect()
        };
        let before = pixels(&state);
        let history = &mut state.scene[0].history;
        let mut edited = history.current().clone();
        change(&mut std::sync::Arc::make_mut(&mut edited.base).image_set);
        let bench = history.current_version().bench.clone();
        history.push_pair(
            Some(edited),
            bench,
            None,
            crate::document::PointMap::Removed(Vec::new()),
            what,
            None,
        );
        assert_ne!(pixels(&state)[0], before[0], "{what}");
        state.undo(id).unwrap();
        assert_eq!(pixels(&state), before, "the undo of {what}");
    }
}

/// The line between a vertex being dragged and a projected one follows the drag.
#[test]
fn a_projected_line_follows_a_dragged_vertex() {
    let (state, _) = state_with_the_item();
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    let at = placement(&state, &detail);
    let (from, by) = (at.to_panel(seen(0, 0)), egui::vec2(0.0, 90.0));
    let faint = crate::bench::verdict_color(sfmtool_core::bench::Verdict::In).gamma_multiply(0.6);
    for event in [
        egui::Event::PointerMoved(from),
        press(from, true),
        egui::Event::PointerMoved(from + by),
    ] {
        frame(&mut detail, &ctx, &state, &photograph, vec![event]);
    }
    let shapes = frame(&mut detail, &ctx, &state, &photograph, Vec::new()).shapes;
    let ends = |want: Pos2| {
        let lines = shapes.iter().filter_map(|s| match s {
            egui::Shape::LineSegment { points, stroke } if stroke.color == faint => Some(points),
            _ => None,
        });
        lines.flatten().filter(|p| p.distance(want) < 0.1).count()
    };
    assert_eq!(ends(from + by), 2);
    // The line from vertex 2 to vertex 3, which is there too, has not moved.
    assert_eq!(ends(from), 1);
}

/// Right-click at `pos` of image `image`, and the frame the menu is laid out in.
fn menu(
    state: &AppState,
    image: usize,
    pos: Pos2,
    photograph: &HeldPhotograph,
) -> (
    crate::image_detail::ImageDetail,
    egui::Context,
    Vec<egui::Shape>,
) {
    menu_on(state, image, pos, photograph, BenchMenu::default())
}

/// [`menu`] with the bench as `bench` says.
fn menu_on(
    state: &AppState,
    image: usize,
    pos: Pos2,
    photograph: &HeldPhotograph,
    bench: BenchMenu<'_>,
) -> (
    crate::image_detail::ImageDetail,
    egui::Context,
    Vec<egui::Shape>,
) {
    let (mut detail, ctx) = settled(state, photograph);
    let secondary = |pressed| egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Secondary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    let mut shapes = Vec::new();
    for events in [
        Vec::new(),
        vec![egui::Event::PointerMoved(pos)],
        vec![secondary(true), secondary(false)],
        Vec::new(),
    ] {
        shapes = frame_on(&mut detail, &ctx, state, image, photograph, events, bench).shapes;
    }
    (detail, ctx, shapes)
}

/// Where the text `text` is in `shapes`.
fn entry(shapes: &[egui::Shape], text: &str) -> Option<Pos2> {
    shapes.iter().find_map(|s| match s {
        egui::Shape::Text(t) if t.galley.text() == text => Some(t.visual_bounding_rect().center()),
        _ => None,
    })
}

/// *Move Vertex N to This Image* is in the menu on a projected mark of the
/// focused item, beside *Remove Vertex N*, and asks for the vertex *Switch
/// image…* offers in that image; on the image's own mark and on a stored edge's
/// it is absent. It is greyed with the reason where no observation shows the
/// place, and on a busy or view-only bench by the menu's own refusal.
#[test]
fn a_projected_vertex_can_be_moved_to_the_image_shown() {
    let (mut state, id) = state_with_the_item();
    let photograph = pyramid();
    let (_, at) = shown(&state, 0);
    let label = "Move Vertex 2 to This Image";
    let mark = at.to_panel(seen(0, 1));
    let (mut detail, ctx, shapes) = menu(&state, 0, mark, &photograph);
    assert!(entry(&shapes, "Remove Vertex 2").is_some());
    let pos = entry(&shapes, label).expect("the entry is drawn");
    let asked = click(&mut detail, &ctx, &state, &photograph, pos, 1);
    let (vertex, to) = asked.last().unwrap().move_vertex.expect("asked for");
    assert_eq!((vertex, to.image), (2, 0));
    let want = seen(0, 1);
    assert!((f64::from(to.xy[0]) - want[0]).hypot(f64::from(to.xy[1]) - want[1]) < 0.01);

    // The whole of it, its tangent and flags too, is the popup's first row for
    // the image.
    let held = vertex_of(2);
    let options = MeasurementEndpointOptions::default();
    let offers = edge_vertex_views(state.scene[0].edited(), &held, &options).unwrap();
    let offer = offers.iter().find(|offer| offer.view.image == 0).unwrap();
    assert!(!offer.view.resolves_elsewhere());
    assert_eq!(Some(to), offer.moved);
    assert_ne!(to.tangent_xy, held.tangent_xy);
    assert_eq!((to.surface_left, to.surface_right), (false, true));

    // The step, and where the vertex then is.
    let step = EdgeStep::SwitchVertex { vertex, to };
    state.edit_edge(id, "edge #0", &step);
    assert_eq!(projected(&state, 0).unwrap().0, [0, 3, 5]);
    let (_, _, shapes) = menu(&state, 0, mark, &photograph);
    assert!(entry(&shapes, "Remove Vertex 2").is_some());
    assert_eq!(entry(&shapes, label), None, "it is in this image");

    // Image 2 sees the points and observes none of them.
    let (state, _) = state_with_the_item();
    let (mut detail, ctx, shapes) = menu(&state, 2, mark, &photograph);
    let pos = entry(&shapes, label).expect("the entry is drawn, greyed");
    for events in [
        vec![egui::Event::PointerMoved(pos)],
        Vec::new(),
        vec![press(pos, true), press(pos, false)],
    ] {
        let asked = frame_of(&mut detail, &ctx, &state, 2, &photograph, events).response;
        assert_eq!(asked.move_vertex, None);
    }
    let (cache, at) = shown(&state, 2);
    let why = |index| {
        let asked = target(&state, index);
        cache
            .layer()
            .move_here(state.scene[0].edited(), at.image, &asked)
            .unwrap_err()
    };
    assert!(
        why(2).contains("has an observation in this photograph"),
        "{}",
        why(2)
    );
    assert!(why(4).starts_with("Vertex 4 has no position"), "{}", why(4));

    // A task holding the node, and a view-only bench, each in the menu's words.
    let (state, _) = state_with_the_item();
    for bench in [
        BenchMenu {
            busy: Some("A task holds it."),
            ..BenchMenu::default()
        },
        BenchMenu {
            view_only_label: Some("edged"),
            ..BenchMenu::default()
        },
    ] {
        let why = match bench.view_only_label {
            Some(label) => crate::bench::view_only_sentence(label, ViewOnlyStep::AnnotationEdit),
            None => bench.busy.unwrap().to_string(),
        };
        let (mut detail, ctx, shapes) = menu_on(&state, 0, mark, &photograph, bench);
        let pos = entry(&shapes, label).expect("the entry is drawn, greyed");
        let mut texts = Vec::new();
        for events in [
            vec![egui::Event::PointerMoved(pos)],
            Vec::new(),
            Vec::new(),
            vec![press(pos, true), press(pos, false)],
        ] {
            let asked = frame_on(&mut detail, &ctx, &state, 0, &photograph, events, bench);
            assert_eq!(asked.response.move_vertex, None, "{why}");
            texts.extend(asked.texts);
        }
        assert!(texts.contains(&why), "{why}: {texts:?}");
    }

    let (mut state, id) = state_with_the_item();
    state.unfocus_bench_item();
    state.select_annotation(EdgeRef::new(id, 0));
    let (_, _, shapes) = menu(&state, 0, mark, &photograph);
    assert!(entry(&shapes, "Create Track Here").is_some());
    assert_eq!(entry(&shapes, label), None, "a stored edge's");
}
