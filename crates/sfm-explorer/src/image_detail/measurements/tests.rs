// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Headless frames of Image Detail drawing the fixture's measurements
//! ([`crate::annotations::distance::fixture`]) over image 0: marks at the endpoint
//! pixels, the warning colour of a refused endpoint, the hover, a click and a
//! double-click, a press on a mark owning it (G7), the focused item's handle
//! drag, and the off-screen indicator.
//!
//! The photograph is a flat stand-in of the fixture's size; the panel is the
//! whole frame, so at zoom 1 the image is fitted and centred in it.

use crate::test_support::HeldPhotograph;
use eframe::egui;
use sfmtool_core::camera::image::ImageU8;

use crate::annotations::distance::{DistanceRef, EndpointSide};
use crate::click::Click;
use crate::measurement_marks::{DrawnId, MeasurementGesture};
use crate::state::{AppState, IntrinsicsDisplaySettings};

use super::super::{BenchMenu, ImageDetail, ImageDetailResponse};
use super::Placement;

const PANEL: egui::Vec2 = egui::vec2(900.0, 700.0);
const IMAGE: egui::Vec2 = egui::vec2(640.0, 480.0);

/// What one frame left behind.
pub(in crate::image_detail) struct Frame {
    pub(in crate::image_detail) response: ImageDetailResponse,
    pub(in crate::image_detail) texts: Vec<String>,
    pub(in crate::image_detail) cursor: egui::CursorIcon,
    pub(in crate::image_detail) shapes: Vec<egui::Shape>,
}

pub(in crate::image_detail) fn pyramid() -> HeldPhotograph {
    let pixels = ImageU8::new(640, 480, 3, vec![90u8; 640 * 480 * 3]).unwrap();
    HeldPhotograph::new(&pixels)
}

/// One frame of the panel on image 0 of the state's first node, its
/// measurements and edges built as the dock builds them.
pub(in crate::image_detail) fn frame(
    detail: &mut ImageDetail,
    ctx: &egui::Context,
    state: &AppState,
    photograph: &HeldPhotograph,
    events: Vec<egui::Event>,
) -> Frame {
    frame_of(detail, ctx, state, 0, photograph, events)
}

/// [`frame`] with image `index` the selected one, its photograph `photograph`.
pub(in crate::image_detail) fn frame_of(
    detail: &mut ImageDetail,
    ctx: &egui::Context,
    state: &AppState,
    index: usize,
    photograph: &HeldPhotograph,
    events: Vec<egui::Event>,
) -> Frame {
    let shown = Shot {
        node: 0,
        selected: Some(index),
        panel: PANEL,
    };
    frame_showing(detail, ctx, state, shown, photograph, events)
}

/// [`frame_of`] with the bench as `bench` says it is.
pub(in crate::image_detail) fn frame_on(
    detail: &mut ImageDetail,
    ctx: &egui::Context,
    state: &AppState,
    index: usize,
    photograph: &HeldPhotograph,
    events: Vec<egui::Event>,
    bench: BenchMenu<'_>,
) -> Frame {
    let shown = Shot {
        node: 0,
        selected: Some(index),
        panel: PANEL,
    };
    frame_with(detail, ctx, state, shown, photograph, events, bench)
}

/// What a frame shows, where it is not image 0 of the first node in a panel
/// of [`PANEL`].
struct Shot {
    /// The node's index in the scene.
    node: usize,
    selected: Option<usize>,
    panel: egui::Vec2,
}

/// [`frame`] showing `shown`, the selected image's photograph `photograph`.
fn frame_showing(
    detail: &mut ImageDetail,
    ctx: &egui::Context,
    state: &AppState,
    shown: Shot,
    photograph: &HeldPhotograph,
    events: Vec<egui::Event>,
) -> Frame {
    let node = &state.scene[shown.node];
    let view_only = (state.bench_is_view_only(node.id)).then_some(node.label.as_str());
    let bench = BenchMenu {
        view_only_label: view_only,
        ..BenchMenu::default()
    };
    frame_with(detail, ctx, state, shown, photograph, events, bench)
}

fn frame_with(
    detail: &mut ImageDetail,
    ctx: &egui::Context,
    state: &AppState,
    shown: Shot,
    photograph: &HeldPhotograph,
    events: Vec<egui::Event>,
    bench: BenchMenu<'_>,
) -> Frame {
    detail
        .measurements
        .update(state, state.feature_display.show_all_measurements);
    let node = &state.scene[shown.node];
    detail
        .edges
        .update(state, node.id, state.feature_display.show_all_edges);
    detail.new_vertex = crate::image_detail::NewVertexTool::of(state, node.id);
    let mut intrinsics = IntrinsicsDisplaySettings::default();
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, shown.panel)),
        events,
        // Half a second a frame, so clicks on separate frames are never a
        // double-click and the two of one frame are.
        time: Some(ctx.input(|i| i.time) + 0.5),
        ..Default::default()
    };
    let mut response = None;
    let mut output = ctx.run_ui(input, |ui| {
        // The dock applies the gesture of every pass of a frame.
        let (earlier, placed) = response
            .take()
            .map_or((None, None), |r: ImageDetailResponse| {
                (r.measurement_gesture, r.place_vertex)
            });
        let mut shown = detail.show(
            ui,
            node.edited(),
            node.id,
            node.history.current_version().serial,
            shown.selected,
            None,
            None,
            None,
            bench,
            &[],
            &crate::platform::ScrollInput::default(),
            None,
            Some(photograph.source()),
            &state.feature_display,
            &mut intrinsics,
            None,
        );
        shown.measurement_gesture = shown.measurement_gesture.or(earlier);
        shown.place_vertex = shown.place_vertex.or(placed);
        response = Some(shown);
    });
    output.textures_delta.clear();
    Frame {
        response: response.expect("the panel ran"),
        texts: crate::test_support::output_texts(&output),
        cursor: output.platform_output.cursor_icon,
        shapes: output.shapes.into_iter().map(|s| s.shape).collect(),
    }
}

/// The placement of image 0 at `detail`'s view: fitted at zoom 1, and moved
/// by the pan and the zoom.
pub(in crate::image_detail) fn placement(state: &AppState, detail: &ImageDetail) -> Placement {
    let panel_rect = egui::Rect::from_min_size(egui::Pos2::ZERO, PANEL);
    let fit = (PANEL.x / IMAGE.x).min(PANEL.y / IMAGE.y);
    let scale = fit * detail.zoom;
    Placement {
        image: crate::scene::ImageRef::new(state.scene[0].id, 0),
        image_size: IMAGE,
        image_rect: egui::Rect::from_center_size(panel_rect.center() + detail.pan, IMAGE * scale),
        scale,
        panel_rect,
    }
}

/// Where `side`'s pixel of stored measurement `index` lands in the panel.
fn at_pixel(
    state: &AppState,
    detail: &ImageDetail,
    index: usize,
    side: EndpointSide,
) -> egui::Pos2 {
    let m = DistanceRef::new(state.scene[0].id, index);
    let [x, y] = state.distance_row(m).unwrap().pixel(side);
    let at = placement(state, detail);
    at.image_rect.min + egui::vec2(x as f32, y as f32) * at.scale
}

pub(in crate::image_detail) fn press(pos: egui::Pos2, pressed: bool) -> egui::Event {
    egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    }
}

/// Click `times` times at `pos`, all in one frame as a double-click arrives,
/// returning both frames' responses.
pub(in crate::image_detail) fn click(
    detail: &mut ImageDetail,
    ctx: &egui::Context,
    state: &AppState,
    photograph: &HeldPhotograph,
    pos: egui::Pos2,
    times: usize,
) -> Vec<ImageDetailResponse> {
    let events = (0..times)
        .flat_map(|_| [press(pos, true), press(pos, false)])
        .collect();
    vec![
        frame(
            detail,
            ctx,
            state,
            photograph,
            vec![egui::Event::PointerMoved(pos)],
        )
        .response,
        frame(detail, ctx, state, photograph, events).response,
    ]
}

/// A panel and context that have laid out twice.
pub(in crate::image_detail) fn settled(
    state: &AppState,
    photograph: &HeldPhotograph,
) -> (ImageDetail, egui::Context) {
    let mut detail = ImageDetail::new();
    let ctx = egui::Context::default();
    for _ in 0..2 {
        frame(&mut detail, &ctx, state, photograph, Vec::new());
    }
    (detail, ctx)
}

pub(in crate::image_detail) fn gestures(
    responses: Vec<ImageDetailResponse>,
) -> Vec<MeasurementGesture> {
    responses
        .into_iter()
        .filter_map(|r| r.measurement_gesture)
        .collect()
}

/// Press at `from`, move by `by`, and select image 1 with the button down, and
/// check that nothing comes of the press (G13): with the release in the first
/// frame that keeps image 0, after a frame that keeps it, after image 1 has
/// replaced it, and where image 1 is in the cache and replaces it at once. In a
/// frame that keeps image 0, `marks` reads what it read before the press.
pub(in crate::image_detail) fn assert_a_new_image_abandons_a_press<
    T: PartialEq + std::fmt::Debug,
>(
    state: &AppState,
    from: egui::Pos2,
    by: egui::Vec2,
    marks: impl Fn(&Frame) -> T,
) {
    let photograph = pyramid();
    let loading = HeldPhotograph::dropped();
    let moved = |pos| vec![egui::Event::PointerMoved(pos)];
    let released = vec![press(from + by, false)];
    for end in [
        "at once",
        "while image 0 is kept",
        "once image 1 is drawn",
        "with image 1 in the cache",
    ] {
        let (mut detail, ctx) = settled(state, &photograph);
        let still = marks(&frame(&mut detail, &ctx, state, &photograph, moved(from)));
        let pan = detail.pan;
        let mut run = |index, photograph: &HeldPhotograph, events| {
            let frame = frame_of(&mut detail, &ctx, state, index, photograph, events);
            assert_eq!(frame.response.measurement_gesture, None, "{end}");
            frame
        };
        run(0, &photograph, vec![press(from, true)]);
        let held = run(0, &photograph, moved(from + by));
        assert_eq!(marks(&held) == still, by == egui::Vec2::ZERO, "{end}");
        let shown = |frame: &Frame| frame.response.view.map(|v| v.image.index());
        if end == "while image 0 is kept" || end == "once image 1 is drawn" {
            let kept = run(1, &loading, Vec::new());
            assert_eq!(shown(&kept), Some(0), "test setup: image 0 is kept");
            assert_eq!(marks(&kept), still, "{end}");
        }
        if end.contains("image 1") {
            assert_eq!(
                shown(&run(1, &photograph, Vec::new())),
                Some(1),
                "test setup"
            );
            run(1, &photograph, released.clone());
        } else {
            assert_eq!(shown(&run(1, &loading, released.clone())), Some(0));
        }
        assert_eq!(detail.pan, pan, "{end}: the photograph panned");
        assert_eq!(detail.measurement_press, None, "{end}");
    }
}

/// Press at `from` in image 0 of `new_state`'s first node, move by `by`, and
/// check that nothing comes of the press once a frame has not drawn that
/// photograph (G13), whatever draws next: the button comes up in that frame,
/// or after the panel has drawn a photograph again. The frame draws nothing
/// for want of a selected image, as another reconstruction's image loads or
/// with the panel not shown, and image 0 is drawn after it; or image 0 is
/// deleted, or sorted to the end, and it draws the image that took its index.
pub(in crate::image_detail) fn assert_a_gap_abandons_a_press(
    new_state: impl Fn() -> AppState,
    from: egui::Pos2,
    by: egui::Vec2,
) {
    let photograph = pyramid();
    let loading = HeldPhotograph::dropped();
    let to = from + by;
    let mut applied = Vec::new();
    for gap in ["none selected", "loading", "not shown", "deleted", "sorted"] {
        for released_in_gap in [true, false] {
            let case = format!("{gap}, released in the gap: {released_in_gap}");
            let mut state = new_state();
            // The name that a sort by name puts last.
            let base = &mut state.scene[0].history.current_mut().base;
            std::sync::Arc::make_mut(base).image_set.images[0].name = "z.jpg".into();
            let recon = state.scene[0].recon().clone();
            // Pushed, as `append_node` would take the focus off the item.
            state.scene.push(crate::scene::SceneNode::from_path(
                std::path::Path::new("other.sfmr"),
                recon,
            ));
            let (mut detail, ctx) = settled(&state, &photograph);
            let mut asked = Vec::new();
            for events in [
                vec![egui::Event::PointerMoved(from)],
                vec![press(from, true)],
                vec![egui::Event::PointerMoved(to)],
            ] {
                asked.push(frame(&mut detail, &ctx, &state, &photograph, events).response);
            }
            assert!(detail.measurement_press.is_some(), "test setup: {case}");
            let up = vec![press(to, false)];
            let events = if released_in_gap {
                up.clone()
            } else {
                Vec::new()
            };
            let shot = |node, selected| Shot {
                node,
                selected,
                panel: PANEL,
            };
            let mut run = |state: &AppState, shot, photograph: &HeldPhotograph, events| {
                let frame = frame_showing(&mut detail, &ctx, state, shot, photograph, events);
                let drawn = frame.response.view.is_some();
                asked.push(frame.response);
                drawn
            };
            let drawn = match gap {
                "none selected" => run(&state, shot(0, None), &photograph, events),
                "loading" => run(&state, shot(1, Some(0)), &loading, events),
                "not shown" => {
                    let input = egui::RawInput {
                        events,
                        ..Default::default()
                    };
                    ctx.run_ui(input, |_| {}).textures_delta.clear();
                    false
                }
                _ => {
                    let id = state.scene[0].id;
                    if gap == "deleted" {
                        let image = crate::scene::ImageRef::new(id, 0);
                        state.delete_image(image).unwrap();
                    } else {
                        state.sort_images_by_name(id).unwrap();
                    }
                    run(&state, shot(0, Some(0)), &photograph, events)
                }
            };
            let replaced = ["deleted", "sorted"].contains(&gap);
            assert_eq!(drawn, replaced, "test setup: {case}");
            // The pointer goes on before the photograph is drawn again.
            let on = vec![egui::Event::PointerMoved(to + egui::vec2(50.0, 0.0))];
            assert!(run(&state, shot(0, Some(0)), &photograph, on), "{case}");
            if !released_in_gap {
                run(&state, shot(0, Some(0)), &photograph, up);
            }
            assert_eq!(detail.measurement_press, None, "{case}");
            assert!(asked.iter().all(|r| r.place_vertex.is_none()), "{case}");
            applied.extend(
                gestures(asked)
                    .into_iter()
                    .map(|asked| (case.clone(), asked)),
            );
        }
    }
    assert!(applied.is_empty(), "applied after a gap: {applied:#?}");
}

/// Press at `from`, move by `by` and release, and return what the gesture asks
/// for, with something in between that keeps the photograph drawn: every frame
/// laid out twice, the panel resized, or the photograph dropped from the cache
/// and read again at half its size.
pub(in crate::image_detail) fn drags_carried_on(
    state: &AppState,
    from: egui::Pos2,
    by: egui::Vec2,
) -> Vec<(&'static str, Vec<MeasurementGesture>)> {
    let photograph = pyramid();
    let loading = HeldPhotograph::dropped();
    let half = ImageU8::new(320, 240, 3, vec![90u8; 320 * 240 * 3]).unwrap();
    let half = HeldPhotograph::new(&half);
    let cases = ["two passes", "resized", "read again"];
    cases
        .into_iter()
        .map(|case| {
            let (mut detail, ctx) = settled(state, &photograph);
            let passes = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            if case == "two passes" {
                let passes = passes.clone();
                let again = move |ui: &mut egui::Ui| {
                    passes.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if ui.ctx().current_pass_index() == 0 {
                        ui.ctx().request_discard("a second pass");
                    }
                };
                ctx.on_end_pass("again", std::sync::Arc::new(again));
            }
            let panel = if case == "resized" {
                PANEL * 0.9
            } else {
                PANEL
            };
            let (between, after) = if case == "read again" {
                (&loading, &half)
            } else {
                (&photograph, &photograph)
            };
            let moved = |pos| vec![egui::Event::PointerMoved(pos)];
            let steps = [
                (PANEL, &photograph, moved(from)),
                (PANEL, &photograph, vec![press(from, true)]),
                (panel, between, moved(from + by * 0.5)),
                (panel, after, moved(from + by)),
                (panel, after, vec![press(from + by, false)]),
            ];
            let frames = steps.len();
            let responses = steps.into_iter().map(|(panel, photograph, events)| {
                let shot = Shot {
                    node: 0,
                    selected: Some(0),
                    panel,
                };
                frame_showing(&mut detail, &ctx, state, shot, photograph, events).response
            });
            let asked = gestures(responses.collect());
            if case == "two passes" {
                let ran = passes.load(std::sync::atomic::Ordering::Relaxed);
                assert_eq!(ran, 2 * frames, "test setup");
            }
            (case, asked)
        })
        .collect()
}

/// The screen the panel builds for its current view.
fn screen(
    detail: &ImageDetail,
    ctx: &egui::Context,
    state: &AppState,
) -> crate::measurement_marks::Screen {
    let at = placement(state, detail);
    let mut out = None;
    crate::test_support::run_frame_headless(ctx, egui::RawInput::default(), |ui| {
        out = Some(detail.measurement_screen(ui.painter(), &at));
    });
    out.unwrap()
}

/// A mark at each endpoint pixel in the image shown, a line where both are
/// in it, and a refused endpoint's mark in the warning colour; an endpoint
/// in another image draws no mark there.
#[test]
fn marks_are_at_the_endpoint_pixels_in_the_image_shown() {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    state.feature_display.show_all_measurements = true;
    let photograph = pyramid();
    let (detail, ctx) = settled(&state, &photograph);
    let screen = screen(&detail, &ctx, &state);
    let layer = detail.measurements.layer();
    let of = |index: usize| {
        screen
            .of(layer, &DrawnId::Stored(DistanceRef::new(id, index)))
            .unwrap_or_else(|| panic!("measurement {index} is not drawn"))
    };
    let both = of(0);
    assert_eq!(both.marks.len(), 2);
    assert!(
        both.marks[0]
            .pos
            .distance(at_pixel(&state, &detail, 0, EndpointSide::A))
            < 1e-3
    );
    assert!(
        both.marks[1]
            .pos
            .distance(at_pixel(&state, &detail, 0, EndpointSide::B))
            < 1e-3
    );
    assert_eq!(both.line, Some([both.marks[0].pos, both.marks[1].pos]));
    // Measurement 1's B is in image 1: its A alone, no line.
    assert_eq!(of(1).marks.len(), 1);
    assert_eq!(of(1).line, None);
    // Measurement 2's B is refused: drawn, in the warning colour.
    let refused = of(2);
    assert_eq!(refused.marks.len(), 2);
    assert!(!refused.marks[0].warning && refused.marks[1].warning);
    // Measurement 3's B is on a point at infinity: its pixel is drawn.
    assert_eq!(of(3).marks.len(), 2);
    assert!(of(3).marks.iter().all(|m| !m.warning));
}

/// Hovering a mark shows the row text and the pointing hand; a click on it
/// asks to select that endpoint and selects no feature's point under it
/// (G7); a double-click asks to look through it; a click on the line asks to
/// select the measurement.
#[test]
fn a_mark_owns_its_press_and_answers_a_click_and_a_double_click() {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    let m = DistanceRef::new(id, 0);
    state.select_annotation(m);
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    let a = at_pixel(&state, &detail, 0, EndpointSide::A);
    let b = at_pixel(&state, &detail, 0, EndpointSide::B);

    frame(
        &mut detail,
        &ctx,
        &state,
        &photograph,
        vec![egui::Event::PointerMoved(a)],
    );
    let hovered = frame(&mut detail, &ctx, &state, &photograph, Vec::new());
    let hover = detail.measurements.layer().drawn[0].hover.clone();
    assert!(
        hovered.texts.contains(&hover),
        "{hover:?} not in {:?}",
        hovered.texts
    );
    assert_eq!(hovered.cursor, egui::CursorIcon::PointingHand);

    let responses = click(&mut detail, &ctx, &state, &photograph, a, 1);
    assert!(
        responses.iter().all(|r| r.select_point.is_none()),
        "a feature lies under the mark"
    );
    assert_eq!(
        gestures(responses),
        vec![MeasurementGesture::SelectEndpoint(
            DrawnId::Stored(m),
            EndpointSide::A,
            Click::Select
        )]
    );
    let responses = click(&mut detail, &ctx, &state, &photograph, b, 2);
    assert_eq!(
        gestures(responses).last(),
        Some(&MeasurementGesture::LookThrough(
            DrawnId::Stored(m),
            EndpointSide::B
        ))
    );
    let responses = click(&mut detail, &ctx, &state, &photograph, a.lerp(b, 0.5), 1);
    assert!(
        responses.iter().all(|r| !r.clear_point),
        "a click on the line cleared the point"
    );
    assert_eq!(
        gestures(responses),
        vec![MeasurementGesture::Select(
            DrawnId::Stored(m),
            Click::Select
        )]
    );
    // The same click on the feature with no measurement drawn selects its
    // point.
    state.selected_annotation = None;
    let responses = click(&mut detail, &ctx, &state, &photograph, a, 1);
    assert!(
        responses.iter().any(|r| r.select_point.is_some()),
        "the feature is under the mark"
    );
}

/// Drag `from` by `by` in `steps` frames and release, returning every
/// frame's response.
pub(in crate::image_detail) fn drag(
    detail: &mut ImageDetail,
    ctx: &egui::Context,
    state: &AppState,
    photograph: &HeldPhotograph,
    from: egui::Pos2,
    by: egui::Vec2,
) -> Vec<ImageDetailResponse> {
    let mut out = vec![
        frame(
            detail,
            ctx,
            state,
            photograph,
            vec![egui::Event::PointerMoved(from)],
        )
        .response,
        frame(detail, ctx, state, photograph, vec![press(from, true)]).response,
    ];
    for step in 1..=4 {
        let at = from + by * (step as f32 / 4.0);
        out.push(
            frame(
                detail,
                ctx,
                state,
                photograph,
                vec![egui::Event::PointerMoved(at)],
            )
            .response,
        );
    }
    out.push(
        frame(
            detail,
            ctx,
            state,
            photograph,
            vec![press(from + by, false)],
        )
        .response,
    );
    out
}

/// A drag of the focused item's handle asks, on release, to set that
/// endpoint to the pixel under the release in the image shown, and the step
/// it asks for is one version; the photograph does not pan under it.
#[test]
fn a_handle_drag_sets_the_endpoint_in_one_version() {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    let m = DistanceRef::new(id, 0);
    state.put_annotation_on_bench(m).unwrap();
    let label = state.focused_distance_label(id).unwrap().to_string();
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    let a = at_pixel(&state, &detail, 0, EndpointSide::A);
    let pan = detail.pan;
    let responses = drag(
        &mut detail,
        &ctx,
        &state,
        &photograph,
        a,
        egui::vec2(42.0, 21.0),
    );
    assert_eq!(detail.pan, pan, "the photograph panned under a handle");
    let at = placement(&state, &detail);
    let release = a + egui::vec2(42.0, 21.0);
    let want = [
        f64::from((release.x - at.image_rect.min.x) / at.scale),
        f64::from((release.y - at.image_rect.min.y) / at.scale),
    ];
    let sets: Vec<_> = gestures(responses);
    let [MeasurementGesture::SetEndpoint(set)] = sets.as_slice() else {
        panic!("one set asked for: {sets:?}");
    };
    assert_eq!(
        (set.node, set.item.as_str(), set.side, set.image),
        (id, label.as_str(), EndpointSide::A, 0)
    );
    assert!((set.pixel[0] - want[0]).abs() < 1e-3 && (set.pixel[1] - want[1]).abs() < 1e-3);
    let versions = state.scene[0].history.all_serials().len();
    state.set_endpoint(set);
    assert_eq!(
        state.scene[0].history.all_serials().len(),
        versions + 1,
        "one version"
    );
    let (_, pixel) = state.focused_item_endpoint(id, EndpointSide::A).unwrap();
    assert!((pixel[0] - want[0]).abs() < 1e-3, "{pixel:?}");
}

/// On a view-only bench the item's marks are not handles: a drag of one asks
/// for nothing, and still pans nothing, the press being the mark's.
#[test]
fn a_view_only_bench_draws_no_handles() {
    let mut recon = crate::annotations::distance::fixture::measured_reconstruction(Some("m"));
    let count = recon.point_set.tracks.len();
    recon.point_set.observations = sfmtool_core::ObservationSource::SiftFiles {
        feature_indexes: vec![0; count],
        feature_tool_hashes: vec![[0u8; 16]; 3],
        sift_content_hashes: vec![[0u8; 16]; 3],
    };
    let mut state = AppState::new();
    let id = state.append_node(crate::scene::SceneNode::from_path(
        std::path::Path::new("measured.sfmr"),
        recon,
    ));
    assert!(state.bench_is_view_only(id));
    state
        .put_annotation_on_bench(DistanceRef::new(id, 0))
        .unwrap();
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    assert!(detail.measurements.layer().drawn.iter().all(|d| !d.handles));
    let a = at_pixel(&state, &detail, 0, EndpointSide::A);
    let pan = detail.pan;
    frame(
        &mut detail,
        &ctx,
        &state,
        &photograph,
        vec![egui::Event::PointerMoved(a)],
    );
    let hovered = frame(&mut detail, &ctx, &state, &photograph, Vec::new());
    assert_eq!(hovered.cursor, egui::CursorIcon::PointingHand, "not a grab");
    let responses = drag(
        &mut detail,
        &ctx,
        &state,
        &photograph,
        a,
        egui::vec2(42.0, 21.0),
    );
    assert_eq!(gestures(responses), Vec::new());
    assert_eq!(detail.pan, pan);
}

/// Zoomed in away from the selected measurement, an indicator points to its
/// endpoints, and a click on it centres the panel on them at the same zoom;
/// in view there is none.
#[test]
fn the_indicator_points_to_an_endpoint_outside_the_view_and_centres_it() {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    state.select_annotation(DistanceRef::new(id, 0));
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    assert!(screen(&detail, &ctx, &state).indicator.is_none(), "in view");
    // Zoomed in on the image's top-left corner, the endpoints near its middle
    // are off the panel's bottom right.
    detail.zoom = 8.0;
    detail.pan = egui::vec2(2000.0, 1500.0);
    frame(&mut detail, &ctx, &state, &photograph, Vec::new());
    let (zoom, pan) = (detail.zoom, detail.pan);
    let shown = screen(&detail, &ctx, &state);
    let indicator = shown.indicator.clone().expect("off the panel");
    let a = at_pixel(&state, &detail, 0, EndpointSide::A);
    let b = at_pixel(&state, &detail, 0, EndpointSide::B);
    let toward = (a.lerp(b, 0.5) - egui::pos2(450.0, 350.0)).normalized();
    assert!(
        indicator.direction.dot(toward) > 0.999,
        "{:?}",
        indicator.direction
    );
    let painted = frame(&mut detail, &ctx, &state, &photograph, Vec::new());
    assert!(painted.texts.contains(&"Distance #0".to_string()));
    click(
        &mut detail,
        &ctx,
        &state,
        &photograph,
        indicator.tip - indicator.direction * 6.0,
        1,
    );
    assert_eq!(detail.zoom, zoom, "the zoom is kept");
    assert_ne!(detail.pan, pan);
    let a = at_pixel(&state, &detail, 0, EndpointSide::A);
    let b = at_pixel(&state, &detail, 0, EndpointSide::B);
    assert!(
        a.lerp(b, 0.5).distance(egui::pos2(450.0, 350.0)) < 1.0,
        "the midpoint is centred: {:?}",
        a.lerp(b, 0.5)
    );
    assert!(screen(&detail, &ctx, &state).indicator.is_none());
}

/// Escape while a handle is held abandons the drag: the mark goes back, the
/// release asks for no step, and the photograph does not pan.
#[test]
fn escape_abandons_a_handle_drag() {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    state
        .put_annotation_on_bench(DistanceRef::new(id, 0))
        .unwrap();
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    let a = at_pixel(&state, &detail, 0, EndpointSide::A);
    let still = circle_centres(&frame(&mut detail, &ctx, &state, &photograph, Vec::new()));
    let pan = detail.pan;
    let by = egui::vec2(42.0, 21.0);
    let escape = egui::Event::Key {
        key: egui::Key::Escape,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    };
    let mut responses = vec![
        frame(
            &mut detail,
            &ctx,
            &state,
            &photograph,
            vec![egui::Event::PointerMoved(a)],
        )
        .response,
        frame(&mut detail, &ctx, &state, &photograph, vec![press(a, true)]).response,
        frame(
            &mut detail,
            &ctx,
            &state,
            &photograph,
            vec![egui::Event::PointerMoved(a + by * 0.5)],
        )
        .response,
        frame(
            &mut detail,
            &ctx,
            &state,
            &photograph,
            vec![egui::Event::PointerMoved(a + by), escape],
        )
        .response,
    ];
    let abandoned = frame(&mut detail, &ctx, &state, &photograph, Vec::new());
    assert_eq!(circle_centres(&abandoned), still, "the mark went back");
    responses.push(
        frame(
            &mut detail,
            &ctx,
            &state,
            &photograph,
            vec![press(a + by, false)],
        )
        .response,
    );
    assert_eq!(gestures(responses), Vec::new(), "Escape abandoned the drag");
    assert_eq!(detail.pan, pan);
    // Without the Escape, the same drag asks for the step.
    let responses = drag(&mut detail, &ctx, &state, &photograph, a, by);
    assert_eq!(gestures(responses).len(), 1);
}

/// Selecting another image while the item's handle is held abandons the drag:
/// the mark goes back and the release sets no endpoint, in either image.
#[test]
fn selecting_another_image_abandons_a_handle_drag() {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    state
        .put_annotation_on_bench(DistanceRef::new(id, 0))
        .unwrap();
    let a = at_pixel(&state, &ImageDetail::new(), 0, EndpointSide::A);
    let by = egui::vec2(42.0, 21.0);
    assert_a_new_image_abandons_a_press(&state, a, by, circle_centres);
}

/// A state with measurement 1 on the bench, and where its handle A is: B is in
/// image 1, so deleting image 0 leaves the item with a mark in image 0.
fn state_with_a_handle() -> (AppState, egui::Pos2) {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    state
        .put_annotation_on_bench(DistanceRef::new(id, 1))
        .unwrap();
    let a = at_pixel(&state, &ImageDetail::new(), 1, EndpointSide::A);
    (state, a)
}

/// A frame that does not draw the photograph a handle is held on abandons its
/// drag for good, and so does another image drawn at the same index.
#[test]
fn a_frame_without_the_photograph_abandons_a_handle_drag() {
    let (_, a) = state_with_a_handle();
    assert_a_gap_abandons_a_press(|| state_with_a_handle().0, a, egui::vec2(42.0, 21.0));
}

/// No text is painted beside the pointer while a handle is held, and it is
/// back once the button comes up.
#[test]
fn no_hover_text_is_painted_while_a_handle_is_held() {
    let (state, a) = state_with_a_handle();
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    // The panel's own texts, the intrinsics grid's among them.
    let idle = frame(&mut detail, &ctx, &state, &photograph, Vec::new()).texts;
    let mut texts = |event| frame(&mut detail, &ctx, &state, &photograph, vec![event]).texts;
    let (moved, to) = (egui::Event::PointerMoved, a + egui::vec2(42.0, 21.0));
    texts(moved(a));
    let hovered = texts(moved(a));
    assert_ne!(hovered, idle, "test setup");
    for event in [press(a, true), moved(to), moved(to)] {
        assert_eq!(texts(event), idle);
    }
    texts(press(to, false));
    texts(moved(a));
    assert_eq!(texts(moved(a)), hovered);
}

/// A second pass of a frame, a resize of the panel and the photograph read
/// again at another resolution leave a handle's drag held, and its release
/// asks for the one step.
#[test]
fn a_handle_drag_is_carried_on_while_the_photograph_is_drawn() {
    let (state, a) = state_with_a_handle();
    for (case, asked) in drags_carried_on(&state, a, egui::vec2(42.0, 21.0)) {
        assert!(
            matches!(asked.as_slice(), [MeasurementGesture::SetEndpoint(_)]),
            "{case}: {asked:?}"
        );
    }
}

/// Where the circles a frame painted have their centres.
pub(in crate::image_detail) fn circle_centres(frame: &Frame) -> Vec<egui::Pos2> {
    let circles = frame.shapes.iter().filter_map(|shape| match shape {
        egui::Shape::Circle(circle) => Some(circle.center),
        _ => None,
    });
    circles.collect()
}

/// A stored measurement whose columns disagree in length, one of whose
/// pixels is not a number, is drawn by a whole frame without a panic: that
/// pixel draws no mark and no line, and every mark drawn is at a finite
/// position.
#[test]
fn a_measurement_with_mismatched_columns_and_a_nan_pixel_draws() {
    let mut recon = crate::annotations::distance::fixture::measured_reconstruction(Some("m"));
    let m = recon.image_set.annotations.distance.as_mut().unwrap();
    m.image_indexes = m.image_indexes.slice(ndarray::s![..4, ..]).to_owned();
    m.units = m.units.slice(ndarray::s![..4]).to_owned();
    m.endpoints_xy[[0, 0, 0]] = f32::NAN;
    let mut state = AppState::new();
    let id = state.append_node(crate::scene::SceneNode::from_path(
        std::path::Path::new("measured.sfmr"),
        recon,
    ));
    state.feature_display.show_all_measurements = true;
    state.select_annotation(DistanceRef::new(id, 0));
    let photograph = pyramid();
    let (mut detail, ctx) = settled(&state, &photograph);
    let shown = frame(&mut detail, &ctx, &state, &photograph, Vec::new());
    assert!(!shown.texts.is_empty(), "the frame drew");
    let screen = screen(&detail, &ctx, &state);
    assert!(
        !screen.measurements.is_empty(),
        "the other measurements are drawn"
    );
    let nan_row = DrawnId::Stored(DistanceRef::new(id, 0));
    let nan = screen
        .of(detail.measurements.layer(), &nan_row)
        .expect("its other endpoint is in the image");
    let sides: Vec<EndpointSide> = nan.marks.iter().map(|m| m.side).collect();
    assert_eq!(sides, vec![EndpointSide::B], "A's pixel is not a number");
    assert!(nan.line.is_none());
    for m in &screen.measurements {
        for mark in &m.marks {
            assert!(mark.pos.x.is_finite() && mark.pos.y.is_finite(), "{mark:?}");
        }
    }
}
