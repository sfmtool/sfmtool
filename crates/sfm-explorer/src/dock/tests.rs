// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Headless tests for the tab bodies' own drawing.

use super::*;

/// A camera to hand the toolbar, so the intrinsics half of the row is drawn too.
fn demo_node() -> SceneNode {
    SceneNode::from_path(
        std::path::Path::new("/runs/demo.sfmr"),
        sfmtool_core::SfmrReconstruction::demo(16),
    )
}

/// The width the Image Detail panel is left believing it has, after its overlay
/// toolbar has been drawn into a dock cell `cell_width` wide.
fn available_after_toolbar(cell_width: f32, overlay_mode: OverlayMode) -> egui::Rect {
    toolbar_in_cell(cell_width, overlay_mode, &Default::default()).0
}

/// Draw the overlay toolbar into a dock cell `cell_width` wide, in one frame,
/// and return the rect the panel is left with below it and the frame's output.
fn toolbar_in_cell(
    cell_width: f32,
    overlay_mode: OverlayMode,
    edges: &crate::image_detail::EdgeToolbar,
) -> (egui::Rect, egui::FullOutput) {
    let node = demo_node();
    let camera_ref =
        crate::image_detail::ImageIntrinsicsKey::of_image(node.id, &node.recon().image_set, 0)
            .expect("image 0 and its camera");
    let camera = &node.recon().image_set.cameras[0];
    let mut settings = FeatureDisplaySettings {
        overlay_mode,
        ..Default::default()
    };
    let mut intrinsics = IntrinsicsDisplaySettings::default();
    let mut detail = ImageDetail::new();

    let ctx = egui::Context::default();
    ctx.enable_accesskit();
    let input = egui::RawInput {
        // Room to the right of the cell for the toolbar to spill into, the way
        // a neighbouring dock cell would offer it.
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(2000.0, 700.0),
        )),
        ..Default::default()
    };
    let mut available = egui::Rect::NOTHING;
    let mut output = ctx.run_ui(input, |ui| {
        let cell = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(cell_width, 700.0));
        let mut cell_ui = ui.new_child(egui::UiBuilder::new().max_rect(cell));
        show_overlay_toolbar(
            &mut cell_ui,
            &mut settings,
            &mut intrinsics,
            &mut detail,
            Some((camera_ref, camera)),
            None,
            edges,
        );
        available = cell_ui.available_rect_before_wrap();
    });
    output.textures_delta.clear();
    (available, output)
}

/// The toolbar's controls as the frame's AccessKit tree states them: each
/// one's role, its name and the rectangle it was drawn in.
fn toolbar_controls(output: &egui::FullOutput) -> Vec<(egui::accesskit::Role, String, egui::Rect)> {
    use egui::accesskit::Role;
    let update = output
        .platform_output
        .accesskit_update
        .as_ref()
        .expect("AccessKit is enabled");
    let nodes: std::collections::HashMap<_, _> = update.nodes.iter().cloned().collect();
    // A dropdown's name is the label it is `labelled_by`.
    let name = |node: &egui::accesskit::Node| match node.label() {
        Some(label) => label.to_owned(),
        None => node
            .labelled_by()
            .iter()
            .filter_map(|id| nodes.get(id))
            .filter_map(|label| label.label().or(label.value()))
            .collect::<Vec<_>>()
            .join(" "),
    };
    update
        .nodes
        .iter()
        .map(|(_, node)| node)
        .filter(|node| {
            matches!(
                node.role(),
                Role::CheckBox | Role::ComboBox | Role::SpinButton | Role::Button
            )
        })
        .map(|node| {
            let b = node.bounds().expect("a control has a rectangle");
            let rect = egui::Rect::from_min_max(
                egui::pos2(b.x0 as f32, b.y0 as f32),
                egui::pos2(b.x1 as f32, b.y1 as f32),
            );
            (node.role(), name(node), rect)
        })
        .collect()
}

/// The bug this exists for. The toolbar was once one unwrapped row of
/// controls, and a group of controls it keeps together can still be wider than
/// a very narrow dock cell — and egui grows a `Ui`'s `max_rect` to include any
/// widget that overflowed it. Uncontained, a 400 px cell left the panel below
/// believing it had 726 px, reaching well into the dock cell next door.
/// `ImageDetail::show` lays the image out in that rect *and* asks whether the
/// pointer is inside it to decide whether a trackpad gesture is addressed to
/// it, so scrolling the Camera Intrinsics panel beside it panned the image — for
/// exactly as far into that panel as the overhang reached, which is why widening
/// the Image Detail panel made the symptom go away.
#[test]
fn the_overlay_toolbar_never_widens_the_panel_it_is_drawn_in() {
    for mode in OverlayMode::ALL {
        for cell_width in [150.0, 300.0, 400.0, 700.0, 1400.0] {
            let available = available_after_toolbar(cell_width, mode);
            assert!(
                available.right() <= cell_width + 0.5,
                "{mode:?} in a {cell_width}px cell left {}px of overhang",
                available.right() - cell_width,
            );
        }
    }
}

/// And it still takes the vertical space it needs, in the cell it was given.
#[test]
fn the_overlay_toolbar_leaves_the_rest_of_the_cell_below_it() {
    let available = available_after_toolbar(400.0, OverlayMode::Features);
    assert!(
        available.top() > 0.0,
        "the toolbar consumed no height: {available:?}",
    );
    assert!(
        available.bottom() >= 690.0 && available.left() <= 0.5,
        "the rest of the cell is not left to the image: {available:?}",
    );
}

/// In a panel narrower than the toolbar's one row, the controls go on as many
/// rows as they need: every one of them is drawn inside the panel, each
/// dropdown on the row of the label that names it, and the image area starts
/// below the last row. Before the row wrapped, *Show all measurements* and the
/// intrinsics controls lay past the right edge of a 553 px panel, where nobody
/// could reach them.
#[test]
fn the_overlay_toolbar_wraps_every_control_into_a_narrow_panel() {
    use egui::accesskit::Role;
    let cell_width = 360.0;
    for mode in OverlayMode::ALL {
        let (available, output) = toolbar_in_cell(cell_width, mode, &Default::default());
        let controls = toolbar_controls(&output);
        let mut expected = vec![
            (Role::ComboBox, "Overlay:"),
            (
                Role::CheckBox,
                crate::viewer_3d::display::SHOW_ALL_MEASUREMENTS_LABEL,
            ),
            (Role::CheckBox, "Show all edges"),
            (Role::CheckBox, "Edge vertex annotations"),
            (Role::CheckBox, "Add vertices"),
            (Role::CheckBox, "Intrinsics"),
            (Role::Button, "⚙ Intrinsics settings"),
        ];
        if mode != OverlayMode::None {
            expected.extend([
                (Role::ComboBox, "Max:"),
                (Role::CheckBox, "Min/max size:"),
                (Role::SpinButton, "minimum size (px)"),
                (Role::SpinButton, "maximum size (px)"),
            ]);
        }
        if mode == OverlayMode::Features {
            expected.push((Role::CheckBox, "Tracked only"));
        }
        for (role, name) in &expected {
            assert!(
                controls.iter().any(|(r, n, _)| r == role && n == name),
                "{mode:?}: no {role:?} named {name:?} in {controls:#?}",
            );
        }
        assert_eq!(controls.len(), expected.len(), "{mode:?}: {controls:#?}");
        for (role, name, rect) in &controls {
            assert!(
                rect.left() >= -0.5 && rect.right() <= cell_width + 0.5,
                "{mode:?}: {role:?} {name:?} at {rect:?} is outside the {cell_width}px panel",
            );
            assert!(
                rect.bottom() <= available.top() + 0.5,
                "{mode:?}: {role:?} {name:?} at {rect:?} reaches into the image area \
                 {available:?}",
            );
        }
        // Each dropdown is named by the label drawn just before it, on its row.
        for name in ["Overlay:", "Max:"] {
            let Some((_, _, combo)) = controls.iter().find(|(_, n, _)| n == name) else {
                continue;
            };
            let label = crate::test_support::output_text_rects(&output)
                .into_iter()
                .find(|t| t.text == name)
                .expect("the label is painted");
            assert!(
                label.rect.right() <= combo.left()
                    && label.rect.center().y > combo.top()
                    && label.rect.center().y < combo.bottom(),
                "{mode:?}: label {name:?} at {:?} is not beside its dropdown at {combo:?}",
                label.rect,
            );
        }
        if mode != OverlayMode::None {
            // Otherwise the test would pass with the row unwrapped.
            let rows = controls
                .iter()
                .map(|(_, _, rect)| rect.center().y.round() as i32)
                .collect::<std::collections::BTreeSet<_>>();
            assert!(rows.len() > 1, "{mode:?}: one row: {controls:#?}");
        }
    }
}

/// The three side controls are on one row at every panel width that holds
/// them, the widths at which one of them was once left on another row among
/// them; and in a panel narrower than the three together they wrap, each
/// inside the panel. So they are while *Add vertices* is on, with the label
/// that says they are of the next vertex on the row of the first.
#[test]
fn the_side_controls_wrap_as_one_group_unless_the_panel_is_narrower() {
    let (mut state, id) = crate::annotations::edge::fixture::editable_edged_state();
    state
        .put_annotation_on_bench(crate::annotations::EdgeRef::new(id, 0))
        .unwrap();
    for adding in [false, true] {
        state.set_adding_vertices(id, adding);
        let edges = crate::image_detail::EdgeToolbar::of(&state, id);
        let drawn = |cell_width: f32| {
            let (available, output) = toolbar_in_cell(cell_width, OverlayMode::None, &edges);
            let controls = toolbar_controls(&output);
            let rects = [
                "Surface on left",
                "Surface on right",
                "Sides to All Vertices",
            ]
            .map(|name| {
                let (_, _, rect) = controls
                    .iter()
                    .find(|(_, n, _)| n == name)
                    .unwrap_or_else(|| panic!("{cell_width}: no {name:?} in {controls:#?}"));
                assert!(
                    rect.left() >= -0.5
                        && rect.right() <= cell_width + 0.5
                        && rect.bottom() <= available.top() + 0.5,
                    "{cell_width}: {name:?} at {rect:?}",
                );
                *rect
            });
            let label = crate::test_support::output_text_rects(&output)
                .into_iter()
                .find(|t| t.text == "Next vertex:");
            assert_eq!(label.is_some(), adding);
            if let Some(label) = label {
                assert!(
                    cell_width < 300.0
                        || (label.rect.right() <= rects[0].left()
                            && (label.rect.center().y - rects[0].center().y).abs() < 3.0),
                    "{cell_width}: {:?} is not beside {:?}",
                    label.rect,
                    rects[0]
                );
            }
            rects
        };
        let one_row = |rects: [egui::Rect; 3]| {
            let row = |r: egui::Rect| r.center().y.round() as i32;
            row(rects[0]) == row(rects[1]) && row(rects[1]) == row(rects[2])
        };
        for cell_width in [480.0, 510.0, 814.0, 972.0, 1400.0] {
            let rects = drawn(cell_width);
            assert!(one_row(rects), "{cell_width}: {rects:?}");
        }
        for cell_width in [180.0, 300.0] {
            let rects = drawn(cell_width);
            assert!(!one_row(rects), "{cell_width}: {rects:?}");
        }
    }
}

// ── Track View's Surface Tiling Mode, as the dock applies it ────────────

/// Apply one Edited-mode Track View response through the dock, as a frame
/// does after drawing the panel.
fn apply_track_edit(
    state: &mut AppState,
    track_view: &mut TrackView,
    id: ReconId,
    response: TrackBodyResponse,
) {
    with_tabs(state, track_view, |tabs, ui| {
        tabs.apply_track_edit_response(ui, id, response)
    });
}

/// Run `apply` once over a dock built on `state` and `track_view`, inside a
/// headless frame, as a frame applies what its panels asked for.
fn with_tabs(
    state: &mut AppState,
    track_view: &mut TrackView,
    apply: impl FnOnce(&mut TabContext<'_>, &mut egui::Ui),
) {
    with_tabs_in(state, track_view, egui::RawInput::default(), apply);
}

/// [`with_tabs`], in a frame given `input`.
fn with_tabs_in(
    state: &mut AppState,
    track_view: &mut TrackView,
    input: egui::RawInput,
    apply: impl FnOnce(&mut TabContext<'_>, &mut egui::Ui),
) {
    Panels::default().frame(state, track_view, input, apply);
}

/// The dock's panels but Track View, and the context they are drawn in, kept
/// from one frame to the next.
struct Panels {
    ctx: egui::Context,
    viewer_3d: Viewer3D,
    scene_graph: SceneGraphPanel,
    image_browser: ImageBrowser,
    image_detail: ImageDetail,
    intrinsics_detail: IntrinsicsDetail,
    colour_model: ColourModelPanel,
    track_table: crate::track_table_panel::TrackTablePanel,
    annotation_view: crate::annotation_view::AnnotationView,
}

impl Default for Panels {
    fn default() -> Self {
        Self {
            ctx: egui::Context::default(),
            viewer_3d: Viewer3D::new(),
            scene_graph: SceneGraphPanel::new(),
            image_browser: ImageBrowser::new(),
            image_detail: ImageDetail::new(),
            intrinsics_detail: IntrinsicsDetail::new(),
            colour_model: ColourModelPanel::new(),
            track_table: crate::track_table_panel::TrackTablePanel::new(),
            annotation_view: crate::annotation_view::AnnotationView::new(),
        }
    }
}

impl Panels {
    /// Run `apply` over the dock in one headless frame given `input`, and give
    /// back the texts the frame painted.
    fn frame(
        &mut self,
        state: &mut AppState,
        track_view: &mut TrackView,
        input: egui::RawInput,
        apply: impl FnOnce(&mut TabContext<'_>, &mut egui::Ui),
    ) -> Vec<crate::test_support::PaintedText> {
        let mut apply = Some(apply);
        let output = self.output(state, track_view, input, |tabs, ui| {
            if let Some(apply) = apply.take() {
                apply(tabs, ui);
            }
        });
        crate::test_support::output_text_rects(&output)
    }

    /// Run `draw` over the dock in each pass of one headless frame given
    /// `input`, and give back what the frame output.
    fn output(
        &mut self,
        state: &mut AppState,
        track_view: &mut TrackView,
        input: egui::RawInput,
        mut draw: impl FnMut(&mut TabContext<'_>, &mut egui::Ui),
    ) -> egui::FullOutput {
        let scroll_input = platform::ScrollInput::default();
        let ctx = self.ctx.clone();
        let mut output = ctx.run_ui(input, |ui| {
            let mut tabs = TabContext {
                state: &mut *state,
                viewer_3d: &mut self.viewer_3d,
                scene_graph: &mut self.scene_graph,
                image_browser: &mut self.image_browser,
                image_detail: &mut self.image_detail,
                track_view: &mut *track_view,
                track_table: &mut self.track_table,
                annotation_view: &mut self.annotation_view,
                intrinsics_detail: &mut self.intrinsics_detail,
                colour_model: &mut self.colour_model,
                frame: Progress::none(),
                scene_texture_id: None,
                hover_depth: None,
                hover_pick: None,
                gesture_events: &[],
                scroll_input: &scroll_input,
                diagnostics: None,
                handler_ok: true,
            };
            draw(&mut tabs, ui);
        });
        output.textures_delta.clear();
        output
    }
}

/// The toolbar's *Normal With Settings...* opens the settings dialog on the
/// focused item, and starts no step.
#[test]
fn normal_with_settings_opens_the_dialog_on_the_focused_item() {
    let (mut state, id) = crate::bench::tests::state();
    crate::bench::tests::put_on_bench(&mut state, id);
    let focused = *state.focused_item().expect("the item just put on");
    let response = TrackBodyResponse {
        mode: Some(crate::track_view::BodyMode::Edited),
        normal_with_settings: true,
        ..TrackBodyResponse::default()
    };
    apply_track_edit(&mut state, &mut TrackView::new(), id, response);
    assert_eq!(
        state.normal_settings_prompt.target(),
        Some(crate::normal_settings_prompt::NormalTarget::Track(focused))
    );
    assert!(state.running_tasks().next().is_none());
}

/// The toolbar's *Duplicate* in Surface Tiling Mode is the mode's duplicate:
/// the copy's verdicts are handed back to the thresholds, and once its
/// evaluation has settled the rows they turned `out` are dropped, as with
/// Ctrl+D.
#[test]
fn the_duplicate_button_in_surface_tiling_mode_unpins_the_copy_and_drops_its_out_rows() {
    use crate::bench::tests::{put_with_rows_the_bars_refuse, Refused};
    let (mut state, id) = crate::bench::tests::state();
    let (label, refused) = put_with_rows_the_bars_refuse(&mut state, id, Refused::Some);
    let mut track_view = TrackView::new();
    track_view.set_surface_tiling(true);

    let response = TrackBodyResponse {
        mode: Some(crate::track_view::BodyMode::Edited),
        duplicate: true,
        ..TrackBodyResponse::default()
    };
    apply_track_edit(&mut state, &mut track_view, id, response);
    // The frames after it: the copy's evaluation settles, and the drop runs.
    state.settle_bench_evaluation();
    state.drive_surface_tiling();

    let copy = state.focused_item_label(id).expect("the copy").to_string();
    assert_ne!(copy, label);
    assert!(state.surface_tiling.is_none(), "the drop is still waiting");
    let track = state.bench_track(id, &copy).expect("on the bench");
    assert!(track.observations.iter().all(|o| !o.pinned));
    assert_eq!(track.observations.len(), 3 - refused.len());
    assert!(
        track
            .observations
            .iter()
            .all(|o| !refused.contains(&o.image)),
        "a row the thresholds turned out was kept"
    );
    assert!(
        state
            .bench_track(id, &label)
            .expect("the original")
            .observations
            .iter()
            .all(|o| o.pinned),
        "the original was unpinned"
    );
}

/// Clearing the *Surface Tiling Mode* box ends the sequence under way, with
/// the stop row saying why.
#[test]
fn clearing_surface_tiling_mode_stops_the_sequence() {
    let (mut state, id) = crate::bench::tests::state();
    let label = crate::bench::tests::put_on_bench(&mut state, id);
    state
        .edit_bench_patch_by_gesture(
            id,
            &label,
            &crate::bench::PatchEdit::Translate {
                by: [0.01, 0.0, 0.0],
            },
            true,
        )
        .expect("a move in the mode");
    assert!(
        state.surface_tiling.is_some(),
        "the move started no sequence"
    );
    let mut track_view = TrackView::new();

    let response = TrackBodyResponse {
        mode: Some(crate::track_view::BodyMode::Edited),
        surface_tiling_off: true,
        ..TrackBodyResponse::default()
    };
    apply_track_edit(&mut state, &mut track_view, id, response);

    assert!(state.surface_tiling.is_none());
    let last = state.action_log.entries().last().expect("a row");
    assert!(last.failed);
    assert_eq!(
        last.text,
        format!(
            "Surface tiling of {label} stopped at Fit (step 1 of 7): Surface Tiling Mode \
             was turned off"
        )
    );
}

/// An Image Detail drag of the patch: the dot of `row` slid one pixel along
/// its photograph's `x`, which with *Lock* ticked moves the patch and every
/// sighting with it.
fn detail_slide(state: &AppState, id: ReconId, label: &str, row: usize) -> crate::bench::PatchEdit {
    let track = state.bench_track(id, label).expect("on the bench");
    let [x, y] = track.observations[row].site().expect("a placed row");
    crate::bench::PatchEdit::TranslateToPixel {
        viewpoint: sfmtool_core::bench::Viewpoint::Observation(row),
        pixel: [x + 1.0, y],
    }
}

/// In Surface Tiling Mode a patch edit made with Image Detail's handles
/// starts the tiling sequence, as a 3D viewer gesture does, through the same
/// dock call; with the mode off the same edit starts none.
#[test]
fn an_image_detail_patch_edit_starts_the_sequence_only_in_surface_tiling_mode() {
    let (mut state, id) = crate::bench::tests::state();
    let label = crate::bench::tests::put_on_bench(&mut state, id);
    state.settle_bench_evaluation();
    let mut track_view = TrackView::new();

    let edit = detail_slide(&state, id, &label, 0);
    with_tabs(&mut state, &mut track_view, |tabs, _| {
        tabs.apply_patch_gesture(id, &label, &edit)
    });
    let last = state.action_log.entries().last().expect("a row");
    assert!(
        last.text.starts_with(&format!("Moved {label} ")),
        "{}",
        last.text
    );
    assert!(state.surface_tiling.is_none(), "the mode is off");

    track_view.set_surface_tiling(true);
    let edit = detail_slide(&state, id, &label, 0);
    with_tabs(&mut state, &mut track_view, |tabs, _| {
        tabs.apply_patch_gesture(id, &label, &edit)
    });
    let texts: Vec<String> = state
        .action_log
        .entries()
        .map(|entry| entry.text.clone())
        .collect();
    let n = texts.len();
    assert!(
        texts[n - 2].starts_with(&format!("Moved {label} ")),
        "{texts:?}"
    );
    assert!(
        texts[n - 1].starts_with(&format!("Surface tiling {label} after the move")),
        "{texts:?}"
    );
    assert_eq!(
        state.surface_tiling_status(id, &label).as_deref(),
        Some("Step 1 of 7: Fit")
    );
}

/// In Surface Tiling Mode an Image Detail edit of one sighting alone moves no
/// patch, so it starts no sequence.
#[test]
fn an_image_detail_sighting_edit_starts_no_sequence() {
    let (mut state, id) = crate::bench::tests::state();
    let label = crate::bench::tests::put_on_bench(&mut state, id);
    state.settle_bench_evaluation();
    let mut track_view = TrackView::new();
    track_view.set_surface_tiling(true);
    let [x, y] = state
        .bench_track(id, &label)
        .expect("on the bench")
        .observations[0]
        .site()
        .expect("a placed row");
    let edit = crate::bench::PatchEdit::Sight {
        observation: 0,
        pixel: [x + 1.0, y],
    };

    with_tabs(&mut state, &mut track_view, |tabs, _| {
        tabs.apply_patch_gesture(id, &label, &edit)
    });

    let last = state.action_log.entries().last().expect("a row");
    assert!(!last.failed, "{}", last.text);
    assert!(state.surface_tiling.is_none(), "{}", last.text);
}

/// A double-click on an endpoint block in Annotation View is the click, then
/// camera view through the endpoint's image turned toward its pixel: the same
/// end state `Viewer3D::look_through_toward_feature` gives that pixel, as a
/// double-click on a Track View row does.
#[test]
fn an_endpoints_double_click_looks_through_its_image_toward_its_pixel() {
    use crate::annotations::distance::{DistanceRef, EndpointSide};
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    let measurement = DistanceRef::new(id, 1);
    let row = state.distance_row(measurement).expect("row 1");
    let image = ImageRef::new(id, row.image(EndpointSide::B) as usize);
    let [x, y] = row.pixel(EndpointSide::B);
    let mut expected = Viewer3D::new();
    let node = crate::scene::node_by_id(&state.scene, id).unwrap();
    expected.look_through_toward_feature(
        image,
        node,
        [x as f32, y as f32],
        0.0,
        &mut crate::action_log::ActionLog::default(),
    );
    let expected = expected.transition_end().expect("a transition");

    let mut track_view = TrackView::new();
    let mut end = None;
    with_tabs(&mut state, &mut track_view, |tabs, ui| {
        tabs.apply_annotation_view_response(
            ui,
            crate::annotation_view::AnnotationViewResponse {
                select_vertex: Some((measurement.into(), EndpointSide::B.index())),
                look_through: Some((measurement, EndpointSide::B)),
                ..Default::default()
            },
        );
        end = tabs.viewer_3d.transition_end();
    });
    let end = end.expect("the double-click started a transition");
    assert_eq!(
        end.3,
        Some(image),
        "it does not end in camera view on the image"
    );
    assert!(end.1.angle_to(&expected.1) < 1e-9, "turned differently");
    assert!((end.0 - expected.0).norm() < 1e-9, "stands elsewhere");
    assert_eq!(
        state.selected_annotation_vertex(),
        Some(EndpointSide::B.index())
    );
    assert_eq!(state.selected_image, Some(image));
}

/// A stored edge's vertex row in Annotation View reaches the vertex and image
/// selections and the camera view through the dock: a click selects the vertex
/// and its image and asks Image Detail for the pixel, a Ctrl-click there clears
/// the vertex alone, and a double-click ends where
/// `Viewer3D::look_through_toward_feature` ends for that pixel.
#[test]
fn a_vertex_rows_gestures_select_and_look_through_its_image() {
    use crate::click::Click;
    let (mut state, id) = crate::annotations::edge::fixture::measured_and_edged_state();
    let edge = crate::annotations::EdgeRef::new(id, 1);
    let image = ImageRef::new(id, 1);
    let pixel = [13.0, 20.0];
    let mut expected = Viewer3D::new();
    let node = crate::scene::node_by_id(&state.scene, id).unwrap();
    let mut log = crate::action_log::ActionLog::default();
    expected.look_through_toward_feature(image, node, pixel, 0.0, &mut log);
    let expected = expected.transition_end().expect("a transition");

    let mut track_view = TrackView::new();
    let mut apply = |state: &mut AppState, click, look| {
        let mut end = None;
        with_tabs(state, &mut track_view, |tabs, ui| {
            tabs.apply_annotation_view_response(
                ui,
                crate::annotation_view::AnnotationViewResponse {
                    select_vertex: Some((edge.into(), 0)),
                    look_through_vertex: look,
                    click,
                    ..Default::default()
                },
            );
            end = tabs.viewer_3d.transition_end();
        });
        end
    };
    assert_eq!(state.selected_image, None);
    assert!(apply(&mut state, Click::Select, None).is_none());
    assert_eq!(state.selected_image, Some(image));
    assert_eq!(
        state.take_look(image),
        Some(crate::image_detail::Look::Reveal { pixel })
    );
    assert_eq!(state.selected_edge(), Some(edge));
    assert_eq!(state.selected_annotation_vertex(), Some(0));
    assert!(apply(&mut state, Click::Toggle, None).is_none());
    assert_eq!(state.selected_annotation_vertex(), None);
    assert_eq!(state.selected_edge(), Some(edge));
    assert_eq!(state.selected_image, Some(image));
    let end = apply(&mut state, Click::Select, Some((image, pixel))).expect("a transition");
    assert_eq!(end.3, Some(image), "not in camera view on the image");
    assert!(end.1.angle_to(&expected.1) < 1e-9, "turned differently");
    assert!((end.0 - expected.0).norm() < 1e-9, "stands elsewhere");
}

/// Vertex 0 at `(111, 20)` of `image`, as a press on its mark names it.
fn vertex_at(image: ImageRef) -> crate::measurement_marks::VertexTarget {
    crate::measurement_marks::VertexTarget {
        index: 0,
        image,
        pixel: [111.0, 20.0],
        tip: false,
    }
}

/// What Image Detail asks for of a drawn stored edge reaches the shared paths:
/// a click on its line selects the edge and a Ctrl-click clears it, a click on
/// a vertex's mark selects the edge and the vertex and a Ctrl-click clears the
/// vertex alone (G1), and a double-click on the mark also enters camera view on
/// the vertex's image, turned toward its pixel (G2).
#[test]
fn a_drawn_edges_gestures_select_it_and_look_through_its_vertex() {
    use crate::click::Click;
    use crate::measurement_marks::MeasurementGesture;
    let (mut state, id) = crate::annotations::edge::fixture::measured_and_edged_state();
    let edge = crate::annotations::EdgeRef::new(id, 1);
    let mut track_view = TrackView::new();
    let mut apply = |state: &mut AppState, gesture| {
        let mut end = None;
        with_tabs(state, &mut track_view, |tabs, ui| {
            tabs.apply_measurement_gesture(ui, gesture);
            end = tabs.viewer_3d.transition_end();
        });
        end
    };
    let select = MeasurementGesture::SelectEdge(edge, Click::Select);
    assert!(apply(&mut state, select).is_none());
    assert_eq!(state.selected_edge(), Some(edge));
    let toggle = MeasurementGesture::SelectEdge(edge, Click::Toggle);
    apply(&mut state, toggle);
    assert_eq!(state.selected_edge(), None);
    let image = ImageRef::new(id, 1);
    for (click, vertex) in [(Click::Select, Some(0)), (Click::Toggle, None)] {
        let mark = MeasurementGesture::SelectVertex(Some(edge), vertex_at(image), click);
        assert!(apply(&mut state, mark).is_none());
        assert_eq!(state.selected_edge(), Some(edge), "{click:?}");
        assert_eq!(state.selected_annotation_vertex(), vertex, "{click:?}");
    }
    let look = MeasurementGesture::LookThroughVertex(Some(edge), vertex_at(image));
    let end = apply(&mut state, look).expect("a transition");
    assert_eq!(end.3, Some(image), "not in camera view on the image");
    assert_eq!(state.selected_edge(), Some(edge));
    let node = crate::scene::node_by_id(&state.scene, id).unwrap();
    let mut expected = Viewer3D::new();
    let mut log = crate::action_log::ActionLog::default();
    expected.look_through_toward_feature(image, node, [111.0, 20.0], 0.0, &mut log);
    let expected = expected.transition_end().expect("a transition");
    assert!(end.1.angle_to(&expected.1) < 1e-9, "turned differently");
}

/// A double-click on the focused edge item's mark enters camera view on the
/// vertex's image and leaves the item focused and the selection as it was,
/// where the same gesture on another stored edge unfocuses the item.
#[test]
fn a_double_click_on_the_focused_edge_items_mark_keeps_it_focused() {
    use crate::measurement_marks::MeasurementGesture;
    let (mut state, id) = crate::annotations::edge::fixture::measured_and_edged_state();
    let origin = crate::annotations::EdgeRef::new(id, 1);
    let other = crate::annotations::EdgeRef::new(id, 0);
    state.put_annotation_on_bench(origin).unwrap();
    let image = ImageRef::new(id, 1);
    let mut track_view = TrackView::new();
    let mut look = |state: &mut AppState, edge| {
        let mut end = None;
        with_tabs(state, &mut track_view, |tabs, ui| {
            let look = MeasurementGesture::LookThroughVertex(edge, vertex_at(image));
            tabs.apply_measurement_gesture(ui, look);
            end = tabs.viewer_3d.transition_end();
        });
        end
    };
    let end = look(&mut state, None).expect("a transition");
    assert_eq!(end.3, Some(image), "not in camera view on the image");
    assert_eq!(state.focused_edge_label(id), Some("edge #1"));
    assert_eq!(state.selected_edge(), Some(origin));
    assert_eq!(state.selected_item_vertex(id), Some(0), "its vertex");
    look(&mut state, Some(other));
    assert_eq!(state.focused_edge_label(id), None);
}

/// The focused edge item's gestures reach the state through the dock: a click
/// on a mark or a vertex row selects the vertex and a Ctrl-click clears it, a
/// released drag is one step, a refused one a failed row, and a click on
/// *Surface on right* in Image Detail's toolbar sets the vertex's flag.
#[test]
fn an_edge_items_gestures_reach_their_steps() {
    use crate::annotation_view::AnnotationViewResponse;
    use crate::bench::annotation::EdgeStep;
    use crate::click::Click;
    use crate::measurement_marks::MeasurementGesture;
    let (mut state, id) = crate::annotations::edge::fixture::editable_edged_state();
    state
        .put_annotation_on_bench(crate::annotations::EdgeRef::new(id, 0))
        .unwrap();
    let mut track_view = TrackView::new();
    let mut apply = |state: &mut AppState, gesture| {
        with_tabs(state, &mut track_view, |tabs, ui| {
            tabs.apply_measurement_gesture(ui, gesture);
        });
    };
    let mark = vertex_at(ImageRef::new(id, 0));
    apply(
        &mut state,
        MeasurementGesture::SelectVertex(None, mark, Click::Select),
    );
    assert_eq!(state.selected_item_vertex(id), Some(0));
    apply(
        &mut state,
        MeasurementGesture::SelectVertex(None, mark, Click::Toggle),
    );
    assert_eq!(state.selected_item_vertex(id), None);
    let edit = |tangent| MeasurementGesture::EditEdge {
        node: id,
        item: "edge #0".into(),
        step: EdgeStep::SetVertexTangent { vertex: 0, tangent },
    };
    apply(&mut state, edit([0.0, 2.0]));
    let first = |state: &AppState| {
        let item = state.bench_edge(id, "edge #0").unwrap();
        item.as_edge().unwrap().vertices[0]
    };
    assert_eq!(first(&state).tangent, [0.0, 1.0]);
    apply(&mut state, edit([0.0, 0.0]));
    let row = state.action_log.entries().last().unwrap();
    assert!(
        row.text
            .starts_with("Cannot set the tangent of vertex 0 of edge #0"),
        "{}",
        row.text
    );
    with_tabs(&mut state, &mut track_view, |tabs, ui| {
        let response = AnnotationViewResponse {
            select_item_vertex: Some((id, 0)),
            ..Default::default()
        };
        tabs.apply_annotation_view_response(ui, response);
    });
    assert_eq!(state.selected_item_vertex(id), Some(0));
    assert!(!first(&state).sides.right, "test setup");

    let mut panels = Panels::default();
    panels.ctx.enable_accesskit();
    let mut run = |state: &mut AppState, events| {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(1600.0, 700.0),
            )),
            events,
            ..Default::default()
        };
        panels.output(state, &mut track_view, input, |tabs, ui| {
            tabs.show_image_detail(ui)
        })
    };
    let output = run(&mut state, Vec::new());
    let controls = toolbar_controls(&output);
    let (_, _, rect) = controls
        .iter()
        .find(|(_, name, _)| name == "Surface on right")
        .expect("the toggle is in the toolbar");
    let pos = rect.center();
    let button = |pressed| egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    run(&mut state, vec![egui::Event::PointerMoved(pos)]);
    run(&mut state, vec![button(true)]);
    run(&mut state, vec![button(false)]);
    assert!(first(&state).sides.left && first(&state).sides.right);
    state.unfocus_bench_item();
    let output = run(&mut state, Vec::new());
    assert!(toolbar_controls(&output)
        .iter()
        .all(|(_, name, _)| !name.starts_with("Surface") && !name.starts_with("Sides")));
}

/// A control of an edge vertex's block in Annotation View reaches its step through
/// the dock: a pixel and another image are each one version with an endpoint's
/// label, undone and redone, the image keeps the pixel, and a refused step and
/// text that is no number are one failed row each. While Auto-Commit is ticked the
/// stored edge follows in the same version.
#[test]
fn an_edge_vertexs_block_reaches_its_steps() {
    use crate::annotation_view::AnnotationViewResponse;
    use crate::bench::annotation::EdgeStep;
    let (mut state, id) = crate::annotations::edge::fixture::cliff_state();
    state
        .put_annotation_on_bench(crate::annotations::EdgeRef::new(id, 0))
        .unwrap();
    let mut track_view = TrackView::new();
    let mut ask = |state: &mut AppState, step| {
        with_tabs(state, &mut track_view, |tabs, ui| {
            let response = AnnotationViewResponse {
                edit_edge: Some((id, "edge #0".into(), step)),
                ..Default::default()
            };
            tabs.apply_annotation_view_response(ui, response);
        });
        state.action_log.entries().last().unwrap().text.clone()
    };
    let vertex = |state: &AppState| {
        let item = state.bench_edge(id, "edge #0").unwrap();
        item.as_edge().unwrap().vertices[1]
    };
    // Neither upright nor level, so each photograph shows it in a direction of its own.
    let slanted = EdgeStep::SetVertexTangent {
        vertex: 1,
        tangent: [0.6, -0.8],
    };
    ask(&mut state, slanted);
    let before = vertex(&state);
    let moved = EdgeStep::MoveVertex {
        vertex: 1,
        image: 0,
        pixel: [before.pixel[0] + 1.0, before.pixel[1]],
        tangent: None,
    };
    let [x, y] = [before.pixel[0] + 1.0, before.pixel[1]];
    let said = |image: &str| {
        format!("Moved vertex 1 of edge #0 to {image} ({x:.1}, {y:.1}) and committed edge #0 in ")
    };
    let row = ask(&mut state, moved);
    assert!(row.starts_with(&said("image_000.jpg")), "{row}");
    let put = |image| EdgeStep::SetVertexImage { vertex: 1, image };
    let row = ask(&mut state, put(1));
    assert!(row.starts_with(&said("image_001.jpg")), "{row}");
    let after = vertex(&state);
    assert_eq!((after.image, after.pixel), (1, [x, y]));
    assert_eq!(after.sides, before.sides);
    // The cameras are near each other, so it turns a little.
    let turned = (after.tangent[0] - before.tangent[0]).abs();
    assert!((1e-3..0.1).contains(&turned), "{after:?} {before:?}");
    let stored = |state: &AppState| {
        let edges = state.node(id).unwrap().edited().annotations().edge.clone();
        edges.unwrap().rows()[0].vertices[1].image
    };
    assert_eq!(stored(&state), 1);
    state.undo(id).unwrap();
    assert_eq!((vertex(&state).image, stored(&state)), (0, 0));
    state.redo(id).unwrap();
    assert_eq!((vertex(&state), stored(&state)), (after, 1));

    assert_eq!(
        ask(&mut state, put(9)),
        "Cannot move vertex 1 of edge #0: vertex 1 is in image 9, past the reconstruction's 3 \
         images."
    );
}

/// Annotation View's requests on an edge reach their steps through the dock:
/// a link selects the edge, the *Edit* box puts it on the bench, *Commit*
/// writes the item, a tick of Auto-Commit writes what the item holds, the
/// label field is the label step, committed with it, and a commit and a label
/// that are refused are one failed row each.
#[test]
fn an_edges_requests_reach_their_steps() {
    use crate::annotation_view::AnnotationViewResponse;
    use crate::annotations::EdgeRef;
    let (mut state, id) = crate::annotations::edge::fixture::editable_edged_state();
    let mut track_view = TrackView::new();
    let mut apply = |state: &mut AppState, response: AnnotationViewResponse| {
        with_tabs(state, &mut track_view, |tabs, ui| {
            tabs.apply_annotation_view_response(ui, response)
        });
    };
    let edge = EdgeRef::new(id, 1);
    assert_eq!(state.selected_edge(), None);
    apply(
        &mut state,
        AnnotationViewResponse {
            select_annotation: Some(edge.into()),
            ..Default::default()
        },
    );
    assert_eq!(state.selected_edge(), Some(edge));
    apply(
        &mut state,
        AnnotationViewResponse {
            set_edit: Some((id, true)),
            ..Default::default()
        },
    );
    assert_eq!(state.focused_edge_label(id), Some("edge #1"));
    let auto = |on| AnnotationViewResponse {
        set_auto_commit: Some(on),
        ..Default::default()
    };
    apply(&mut state, auto(false));
    state
        .set_bench_annotation_label(id, "edge #1", "lintel")
        .unwrap();
    let label = |state: &AppState| {
        let node = state.node(id).unwrap();
        crate::annotations::edge::edge_rows(node.edited().annotations())[1]
            .label
            .clone()
    };
    assert_eq!(label(&state), "sill");
    let commit = |item: &str| AnnotationViewResponse {
        commit: Some((id, item.to_string())),
        ..Default::default()
    };
    apply(&mut state, commit("edge #1"));
    assert_eq!(label(&state), "lintel");
    assert!(!state.action_log.entries().last().unwrap().failed);
    apply(&mut state, commit("edge #9"));
    let last = state.action_log.entries().last().unwrap();
    assert!(last.failed);
    assert_eq!(last.text, "Nothing on the bench is called edge #9.");

    let set_label = |to: &str| AnnotationViewResponse {
        set_label: Some((id, "edge #1".to_string(), to.to_string())),
        ..Default::default()
    };
    apply(&mut state, set_label("rim"));
    assert_eq!(state.bench_edge(id, "edge #1").unwrap().label, "rim");
    assert_eq!(label(&state), "lintel");
    apply(&mut state, auto(true));
    assert_eq!(label(&state), "rim");
    apply(&mut state, set_label("soffit"));
    assert_eq!(label(&state), "soffit");
    apply(&mut state, set_label(" "));
    let last = state.action_log.entries().last().unwrap();
    assert!(last.failed);
    assert_eq!(last.kind, crate::action_log::Kind::Bench);
    assert_eq!(
        last.text,
        "Cannot set the label of edge #1: a label must not be empty or only white space."
    );
    assert_eq!(label(&state), "soffit");
}

/// A Viewed-mode row's Ctrl-click reaches `AppState::click_image` through the
/// dock: on the selected image's row it clears the image, keeping its camera,
/// and a click there keeps it.
#[test]
fn a_viewed_row_s_ctrl_click_on_the_selected_image_clears_it() {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    let image = ImageRef::new(id, 1);
    state.select_image(Some(image));
    let camera = state.selected_camera;
    let mut track_view = TrackView::new();
    let row = |click| TrackBodyResponse {
        select_image: Some(1),
        reveal_feature: Some([3.0, 4.0]),
        click,
        ..Default::default()
    };
    with_tabs(&mut state, &mut track_view, |tabs, ui| {
        tabs.apply_viewed_response(ui, id, row(crate::click::Click::Select))
    });
    assert_eq!(state.selected_image, Some(image), "a click toggled it off");
    with_tabs(&mut state, &mut track_view, |tabs, ui| {
        tabs.apply_viewed_response(ui, id, row(crate::click::Click::Toggle))
    });
    assert_eq!(state.selected_image, None, "a Ctrl-click kept it");
    assert_eq!(state.selected_camera, camera);
}

/// The edited mode header's fields reach the steps through the dock: a label
/// committed in the panel is the label step, and a stated distance the step
/// refuses is a failed row in the step's words.
#[test]
fn the_measurement_header_fields_reach_their_steps() {
    use crate::annotations::distance::DistanceRef;
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    state
        .put_annotation_on_bench(DistanceRef::new(id, 0))
        .unwrap();
    let mut track_view = TrackView::new();
    with_tabs(&mut state, &mut track_view, |tabs, ui| {
        tabs.apply_annotation_view_response(
            ui,
            crate::annotation_view::AnnotationViewResponse {
                set_label: Some((id, "distance #0".into(), "paw width".into())),
                set_distance: Some((id, "distance #0".into(), "0cm".into())),
                ..Default::default()
            },
        );
    });
    let item = state.bench_distance(id, "distance #0").unwrap();
    assert_eq!(item.label, "paw width");
    let last = state.action_log.entries().last().expect("a row");
    assert!(last.failed);
    assert_eq!(
        last.text,
        "Cannot set the stated distance of distance #0: the stated distance is 0, which must \
         be finite and strictly positive."
    );
    // A label the file does not store is a failed row too, and the item
    // keeps the label it had.
    with_tabs(&mut state, &mut track_view, |tabs, ui| {
        tabs.apply_annotation_view_response(
            ui,
            crate::annotation_view::AnnotationViewResponse {
                set_label: Some((id, "distance #0".into(), "x".repeat(513))),
                ..Default::default()
            },
        );
    });
    let last = state.action_log.entries().last().expect("a row");
    assert!(last.failed);
    assert_eq!(
        last.text,
        "Cannot set the label of distance #0: a label has at most 512 characters, and this one \
         has 513."
    );
    let item = state.bench_distance(id, "distance #0").unwrap();
    assert_eq!(item.label, "paw width");
}

/// A row of the *Switch image…* popup reaches its step through the dock: one
/// bench version, labelled by the two images, moving the endpoint.
#[test]
fn a_switch_popup_row_reaches_its_step() {
    use crate::annotations::distance::{DistanceRef, EndpointSide};
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    // Auto-Commit cleared: each step stays on the bench until a commit.
    state.annotation_auto_commit = false;
    state
        .put_annotation_on_bench(DistanceRef::new(id, 1))
        .unwrap();
    let before = state.node(id).unwrap().history.versions().len();
    let mut track_view = TrackView::new();
    with_tabs(&mut state, &mut track_view, |tabs, ui| {
        tabs.apply_annotation_view_response(
            ui,
            crate::annotation_view::AnnotationViewResponse {
                switch_endpoint: Some(crate::annotation_view::EndpointSwitch {
                    node: id,
                    item: "distance #1".into(),
                    side: EndpointSide::A,
                    image: 1,
                    pixel: [415.0, 240.0],
                }),
                ..Default::default()
            },
        );
    });
    let node = state.node(id).unwrap();
    assert_eq!(node.history.versions().len(), before + 1);
    assert_eq!(
        node.history.current_version().label,
        "Moved endpoint A of distance #1 from image_000.jpg to image_001.jpg"
    );
    let item = state.bench_distance(id, "distance #1").unwrap();
    let a = item.as_distance().unwrap().endpoints[0].unwrap();
    assert_eq!((a.image, a.pixel), (1, [415.0, 240.0]));
}

/// An endpoint block's fields reach the step through the dock: a set is one
/// bench version labelled by the pixel, a pixel outside its image is a failed
/// row in the format's sentence with no version, and a pixel that is not a
/// number is the failed row the panel wrote.
#[test]
fn the_endpoint_fields_reach_their_step() {
    use crate::annotations::distance::{DistanceRef, EndpointSide};
    use crate::bench::annotation::distance::EndpointSet;
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    // Auto-Commit cleared: each step stays on the bench until a commit.
    state.annotation_auto_commit = false;
    state
        .put_annotation_on_bench(DistanceRef::new(id, 0))
        .unwrap();
    let set = |pixel: [f64; 2]| EndpointSet {
        node: id,
        item: "distance #0".into(),
        side: EndpointSide::B,
        image: 1,
        pixel,
    };
    let before = state.node(id).unwrap().history.versions().len();
    let mut track_view = TrackView::new();
    with_tabs(&mut state, &mut track_view, |tabs, ui| {
        tabs.apply_annotation_view_response(
            ui,
            crate::annotation_view::AnnotationViewResponse {
                set_endpoint: Some(set([100.0, 50.5])),
                ..Default::default()
            },
        );
    });
    let node = state.node(id).unwrap();
    assert_eq!(node.history.versions().len(), before + 1);
    assert_eq!(
        node.history.current_version().label,
        "Moved endpoint B of distance #0 to image_001.jpg (100.0, 50.5)"
    );
    let b = state.bench_distance(id, "distance #0").unwrap();
    let b = b.as_distance().unwrap().endpoints[1].unwrap();
    assert_eq!((b.image, b.pixel), (1, [100.0, 50.5]));

    with_tabs(&mut state, &mut track_view, |tabs, ui| {
        tabs.apply_annotation_view_response(
            ui,
            crate::annotation_view::AnnotationViewResponse {
                set_endpoint: Some(set([100.0, 480.0])),
                ..Default::default()
            },
        );
    });
    assert_eq!(state.node(id).unwrap().history.versions().len(), before + 1);
    let last = state.action_log.entries().last().expect("a row");
    assert!(last.failed);
    assert_eq!(
        last.text,
        "Cannot move endpoint B of distance #0: endpoint B's pixel (100, 480) is outside image \
         1, which is [0, 640) x [0, 480)."
    );

    let why = "Cannot move endpoint B of distance #0: \"abc\" is not a number.";
    with_tabs(&mut state, &mut track_view, |tabs, ui| {
        tabs.apply_annotation_view_response(
            ui,
            crate::annotation_view::AnnotationViewResponse {
                move_refused: Some(why.into()),
                ..Default::default()
            },
        );
    });
    let last = state.action_log.entries().last().expect("a row");
    assert!(last.failed);
    assert_eq!(last.text, why);
}

// ── Hover ownership (G6) ─────────────────────────────────────────────────

/// A frame of the whole dock with the pointer at the window's middle, then
/// the forgetting of a hover no panel owned, as the app runs them.
fn dock_frame_with_pointer_in_the_middle(state: &mut AppState) {
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(800.0, 600.0));
    let input = egui::RawInput {
        screen_rect: Some(screen),
        events: vec![egui::Event::PointerMoved(screen.center())],
        ..Default::default()
    };
    let mut track_view = TrackView::new();
    with_tabs_in(state, &mut track_view, input, |tabs, ui| {
        let mut dock =
            std::mem::replace(&mut tabs.state.dock, egui_dock::DockState::new(Vec::new()));
        egui_dock::DockArea::new(&mut dock).show_inside(ui, tabs);
        tabs.state.dock = dock;
        tabs.state.forget_unowned_hover();
    });
}

/// The panels that produce no hover clear both hover fields while the
/// pointer is over them, so a highlight left by the panel it came from does
/// not stay.
#[test]
fn a_panel_that_produces_no_hover_clears_both_hover_fields() {
    for tab in [Tab::EditHistory, Tab::ActionLog, Tab::BackgroundTasks] {
        let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
        state.dock = egui_dock::DockState::new(vec![tab]);
        state.hovered_image = Some(ImageRef::new(id, 1));
        state.hovered_point = Some(PointRef::new(id, 0));
        dock_frame_with_pointer_in_the_middle(&mut state);
        assert_eq!(state.hovered_image, None, "{tab:?}");
        assert_eq!(state.hovered_point, None, "{tab:?}");
    }
}

/// Track View's Edited mode owns the hover while it has the pointer: it sets
/// the image it hovers and clears the point it does not produce, and the
/// hover it owned is kept through the frame and forgotten after the next one,
/// in which no panel owns it.
#[test]
fn track_view_edited_mode_owns_both_hover_fields() {
    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    state.hovered_point = Some(PointRef::new(id, 0));
    let mut track_view = TrackView::new();
    let response = TrackBodyResponse {
        has_pointer: true,
        hovered_image: Some(1),
        ..Default::default()
    };
    apply_track_edit(&mut state, &mut track_view, id, response);
    assert_eq!(state.hovered_image, Some(ImageRef::new(id, 1)));
    assert_eq!(state.hovered_point, None);
    state.forget_unowned_hover();
    assert_eq!(state.hovered_image, Some(ImageRef::new(id, 1)), "owned");
    state.forget_unowned_hover();
    assert_eq!(state.hovered_image, None, "kept with no owner");
}

// ── Which panels read the `.sift` files ─────────────────────────────────

/// Track View draws the viewed track of a `sift_files` reconstruction from its
/// inline keypoints and reads no `.sift` file. Image Detail, drawn after it,
/// reads the file of the image it shows.
#[test]
fn track_view_reads_no_sift_file_and_image_detail_reads_its_own() {
    let dir = tempfile::tempdir().unwrap();
    let (source, _) = crate::state::edits::tests::convertible_state(dir.path());
    let mut recon = source.scene[0].recon().clone();
    recon.fill_keypoints_from_sift(&Progress::none());
    assert!(recon.keypoints_xy().is_some());
    let mut state = AppState::new();
    state.append_node(SceneNode::from_path(&dir.path().join("run_a.sfmr"), recon));
    let id = state.scene[0].id;
    // Point 8 is seen in images 0 and 1.
    state.select_point(PointRef::new(id, 8));
    let image = ImageRef::new(id, 0);
    state.select_image(Some(image));

    let mut track_view = TrackView::new();
    with_tabs(&mut state, &mut track_view, |tabs, ui| {
        tabs.show_track_view(ui)
    });
    let viewed = state.viewed_track().expect("the viewed track is built");
    assert_eq!(viewed.point, 8);
    let read = |state: &AppState| state.sift_cache.keys().copied().collect::<Vec<_>>();
    assert_eq!(read(&state), []);

    with_tabs(&mut state, &mut track_view, |tabs, ui| {
        tabs.show_image_detail(ui)
    });
    assert_eq!(read(&state), [image]);
}

// ── The image menu's Delete Image, as the dock applies it ───────────────

/// The image menu's `Delete Image` moves camera view down an index with its
/// photograph when an earlier image goes, ending a camera held in hand on
/// the node first, and ends camera view when the photograph looked through is
/// the one deleted.
#[test]
fn delete_image_moves_camera_view_with_its_photograph_or_ends_it() {
    let mut state = AppState::new();
    state.append_node(demo_node());
    let id = state.scene[0].id;
    state.select_recon(id);
    let viewed = ImageRef::new(id, 5);
    let images = state.node(id).unwrap().recon().image_set.images.len();
    let name = state.node(id).unwrap().recon().image_set.images[5]
        .name
        .clone();
    let mut track_view = TrackView::new();
    with_tabs(&mut state, &mut track_view, |tabs, _ui| {
        tabs.viewer_3d.panel_size = [640, 480];
        let looking_through = |tabs: &TabContext<'_>| {
            tabs.viewer_3d
                .camera_view
                .as_ref()
                .map(|view| (view.image.index(), view.name.clone()))
        };
        tabs.state.select_image(Some(viewed));
        tabs.viewer_3d
            .jump_to_camera_view(viewed, tabs.state.node(id).unwrap())
            .expect("the image is posed");
        crate::camera_lock::enter(tabs.viewer_3d, tabs.state).expect("a camera to hold");

        tabs.apply_image_menu_action(ImageRef::new(id, 1), ImageMenuAction::Delete);
        assert!(tabs.viewer_3d.camera_lock.is_none(), "the lock was kept");
        assert_eq!(looking_through(tabs), Some((4, name.clone())));

        tabs.apply_image_menu_action(ImageRef::new(id, 4), ImageMenuAction::Delete);
        assert_eq!(looking_through(tabs), None);
    });
    assert_eq!(
        state.node(id).unwrap().recon().image_set.images.len(),
        images - 2
    );
}

// ── The Edit History panel's jump, as the dock applies it ───────────────

/// A jump in the Edit History panel puts camera view on the pose the version
/// it lands on gives the photograph, as the Edit menu's Undo and Redo do.
#[test]
fn an_edit_history_jump_resnaps_camera_view_onto_the_version_it_lands_on() {
    let mut state = AppState::new();
    state.append_node(demo_node());
    let id = state.scene[0].id;
    state.select_recon(id);
    let viewed = ImageRef::new(id, 5);
    let pose = |state: &AppState| {
        sfmtool_core::reconstruction::move_camera::pose_of(
            &state.scene[0].recon().image_set.images[5],
        )
    };
    let apart = |a: &sfmtool_core::Se3Transform, b: &sfmtool_core::Se3Transform| {
        (
            a.rotation
                .as_nalgebra()
                .rotation_to(b.rotation.as_nalgebra())
                .angle()
                .to_degrees(),
            (a.translation - b.translation).norm(),
        )
    };
    let stored = pose(&state);
    let mut track_view = TrackView::new();
    with_tabs(&mut state, &mut track_view, |tabs, _ui| {
        tabs.viewer_3d.panel_size = [640, 480];
        tabs.state.select_image(Some(viewed));
        tabs.viewer_3d
            .jump_to_camera_view(viewed, tabs.state.node(id).unwrap())
            .expect("the image is posed");
        crate::camera_lock::enter(tabs.viewer_3d, tabs.state).expect("a camera to hold");
        tabs.viewer_3d.camera.nodal_pan(60.0, 20.0);
        crate::camera_lock::commit(tabs.viewer_3d, tabs.state).expect("a movable camera");
        let moved = pose(tabs.state);
        assert!(
            apart(&moved, &stored).0 > 1.0,
            "the move changed nothing for the jump to undo"
        );
        let versions: Vec<_> = tabs.state.scene[0]
            .history
            .versions()
            .iter()
            .map(|version| version.serial)
            .collect();
        assert_eq!(versions.len(), 2);

        for (serial, expected, what) in [
            (versions[0], &stored, "the jump back"),
            (versions[1], &moved, "the jump forward"),
        ] {
            tabs.apply_edit_history_jump(id, serial);
            let (degrees, distance) = apart(&pose(tabs.state), expected);
            assert!(
                degrees < 1e-9 && distance < 1e-9,
                "{what} landed on a version with another pose"
            );
            let at = crate::camera_lock::pending_pose(tabs.viewer_3d, &tabs.state.scene[0]);
            let (degrees, distance) = apart(&at, expected);
            assert!(
                degrees < 1e-9 && distance < 1e-9,
                "{what}: the viewport is {degrees} deg and {distance} away from the version's pose"
            );
        }
    });
}

/// What the Colour Model panel reports goes where the other panels' goes: a
/// hovered image is hovered everywhere, with the point hover cleared, a click
/// selects the image, a Ctrl-click on it clears it, and an entry of the image
/// menu is the edit the other panels' menus make.
#[test]
fn the_colour_model_panels_gestures_go_through_the_shared_paths() {
    use crate::state::edits::colour_model_tests::{calibrated_demo, colour_state_of};
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    let image = ImageRef::new(id, 2);
    let apply = |state: &mut AppState, response: ColourModelResponse| {
        with_tabs(state, &mut TrackView::new(), |tabs, ui| {
            tabs.apply_colour_model_response(ui, id, response)
        });
    };
    state.hovered_point = Some(PointRef::new(id, 0));
    apply(
        &mut state,
        ColourModelResponse {
            hovered_image: Some(2),
            has_pointer: true,
            select_image: Some(2),
            ..Default::default()
        },
    );
    assert_eq!(state.hovered_image, Some(image));
    assert_eq!(state.hovered_point, None);
    assert_eq!(state.selected_image, Some(image));
    let toggled = ColourModelResponse {
        select_image: Some(2),
        click: crate::click::Click::Toggle,
        ..Default::default()
    };
    apply(&mut state, toggled);
    assert_eq!(state.selected_image, None);

    let deleted = ColourModelResponse {
        menu_action: Some((2, ImageMenuAction::Delete)),
        ..Default::default()
    };
    apply(&mut state, deleted);
    let images = &state.node(id).expect("loaded").recon().image_set.images;
    assert_eq!(images.len(), 4);
}

/// A bin of the terms' sizes hovers and selects its point through the shared
/// paths, a Ctrl-click clearing it, and *List in Track Table* sets that panel's
/// query, clearing the bounds it had, and brings the panel to the front, whose
/// rows are then the bin's points, the largest term first.
#[test]
fn the_colour_model_panels_points_reach_the_track_table() {
    use crate::state::edits::colour_model_tests::{
        calibrated_demo, colour_state_of, with_direction_terms,
    };
    let terms = [
        (3, [0.1, 0.0, 0.0]),
        (5, [0.0, 0.0, -0.12]),
        (9, [0.0, 0.72, 0.96]),
    ];
    let (mut state, id) = colour_state_of(with_direction_terms(calibrated_demo(), &terms));
    let point = PointRef::new(id, 5);
    let mut panels = Panels::default();
    let mut apply = |state: &mut AppState, response: ColourModelResponse| {
        let mut response = Some(response);
        panels.output(state, &mut TrackView::new(), frame_input(), |tabs, ui| {
            if let Some(response) = response.take() {
                tabs.apply_colour_model_response(ui, id, response);
            }
            tabs.track_table.show(ui, tabs.state);
        });
        state.settle_track_table_columns();
        panels.output(state, &mut TrackView::new(), frame_input(), |tabs, ui| {
            tabs.track_table.show(ui, tabs.state);
        });
        panels.track_table.rows().to_vec()
    };
    state.hovered_image = Some(ImageRef::new(id, 0));
    let click = |click| ColourModelResponse {
        hovered_point: Some(5),
        has_pointer: true,
        select_point: Some(5),
        click,
        ..Default::default()
    };
    let every = apply(&mut state, click(crate::click::Click::Select));
    assert_eq!(every.len(), calibrated_demo().point_count());
    assert_eq!(state.hovered_point, Some(point));
    assert_eq!(state.hovered_image, None);
    assert_eq!(state.selected_point, Some(point));
    apply(&mut state, click(crate::click::Click::Toggle));
    assert_eq!(state.selected_point, None);

    let mut list = |state: &mut AppState, bounds| {
        crate::app::list_terms(state, bounds);
        apply(state, ColourModelResponse::default())
    };
    state.hide_panel(Tab::TrackTable);
    assert!(!state.is_panel_open(Tab::TrackTable));
    assert_eq!(list(&mut state, [Some(0.0), None]), [9, 5, 3]);
    assert!(state.panel_is_in_front(Tab::TrackTable));
    assert_eq!(list(&mut state, [Some(0.0), Some(0.5)]), [5, 3]);
    assert_eq!(list(&mut state, [Some(1.0), Some(1.5)]), [9]);
}

/// A bin of the residuals selects the point and the image of its view, and a
/// Ctrl-click on that view deselects the point alone. *Compute Residuals*
/// starts the run and its *Cancel* stops it, and one that cannot start is a
/// failed row.
#[test]
fn the_colour_model_panels_residuals_go_through_the_shared_paths() {
    use crate::state::edits::colour_model_tests::{calibrated_demo, colour_state, colour_state_of};
    let apply = |state: &mut AppState, id, response: ColourModelResponse| {
        with_tabs(state, &mut TrackView::new(), |tabs, ui| {
            tabs.apply_colour_model_response(ui, id, response)
        });
    };
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    let click = |view, click| ColourModelResponse {
        select_view: Some(view),
        click,
        ..Default::default()
    };
    let selected = |state: &AppState| {
        let point = state.selected_point.map(|point| point.index());
        (point, state.selected_image.map(|image| image.index()))
    };
    use crate::click::Click::{Select, Toggle};
    apply(&mut state, id, click((5, 2), Select));
    assert_eq!(selected(&state), (Some(5), Some(2)));
    // The same image's view of another point is another view.
    apply(&mut state, id, click((6, 2), Toggle));
    assert_eq!(selected(&state), (Some(6), Some(2)));
    apply(&mut state, id, click((6, 2), Toggle));
    assert_eq!(selected(&state), (None, Some(2)));

    let compute = || ColourModelResponse {
        compute_residuals: true,
        ..Default::default()
    };
    apply(&mut state, id, compute());
    let run = state.residuals_state(id).run.expect("started");
    let cancel = ColourModelResponse {
        cancel_residuals: Some(run.task),
        ..Default::default()
    };
    apply(&mut state, id, cancel);
    assert!(state.running_task(run.task).unwrap().stopping());
    state.finish_background_tasks();
    assert!(state.colour_residuals.latest(id).is_none());

    let (mut state, id) = colour_state();
    apply(&mut state, id, compute());
    let entry = state.action_log.entries().last().expect("a row");
    assert!(
        entry.failed && entry.text.contains("no image is calibrated"),
        "{}",
        entry.text
    );
}

/// A click on a camera's title in the Colour Model tab selects the camera and
/// a double-click frames its images in the 3D view, as in the Scene tree. The
/// title of the selected camera is drawn as selected and no other is. The
/// pointer over a title clears the hover another panel left, and a Ctrl-click
/// clears the selection.
#[test]
fn the_colour_model_tabs_camera_titles_select_and_frame() {
    use crate::state::edits::colour_model_tests::{calibrated_demo, colour_state_of};
    let mut recon = calibrated_demo().clone();
    let camera = recon.image_set.cameras[0].clone();
    recon.image_set.cameras.push(camera);
    recon.image_set.images[4].camera_index = 1;
    let images: Vec<Option<usize>> = (0..recon.image_set.images.len()).map(Some).collect();
    let model = recon.colour_model().rearranged(&images, &[Some(0), None]);
    recon.set_colour_model(model.unwrap()).unwrap();
    let (mut state, id) = colour_state_of(recon);

    let mut panels = Panels::default();
    panels.ctx.enable_accesskit();
    panels.viewer_3d.panel_size = [640, 480];
    let mut time = 0.0;
    let mut frame = |state: &mut AppState, events: Vec<egui::Event>| {
        time += 0.02;
        let input = egui::RawInput {
            time: Some(time),
            events,
            ..frame_input()
        };
        let mut track_view = TrackView::new();
        panels.output(state, &mut track_view, input, |tabs, ui| {
            tabs.show_colour_model(ui);
        })
    };
    // Each title's middle, and whether it is drawn as selected.
    let titles = |output: &egui::FullOutput| -> Vec<(egui::Pos2, bool)> {
        let update = output.platform_output.accesskit_update.as_ref();
        let nodes = update.expect("AccessKit is on").nodes.iter();
        let title = nodes.filter(|(_, node)| {
            node.label()
                .is_some_and(|label| label.starts_with("Camera #"))
        });
        title
            .map(|(_, node)| {
                let at = node.bounds().expect("a title has a rectangle");
                let middle = egui::vec2((at.x0 + at.x1) as f32, (at.y0 + at.y1) as f32) / 2.0;
                (
                    middle.to_pos2(),
                    node.toggled() == Some(egui::accesskit::Toggled::True),
                )
            })
            .collect()
    };
    let selected = |output: &egui::FullOutput| -> Vec<bool> {
        titles(output).into_iter().map(|(_, on)| on).collect()
    };
    frame(&mut state, Vec::new());
    let output = frame(&mut state, Vec::new());
    assert_eq!(selected(&output), [false, false]);
    let at = titles(&output)[1].0;
    let press = |pressed, modifiers| egui::Event::PointerButton {
        pos: at,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers,
    };

    state.own_hover(Some(ImageRef::new(id, 0)), None);
    frame(&mut state, vec![egui::Event::PointerMoved(at)]);
    assert_eq!(state.hovered_image, None);
    let plain = egui::Modifiers::default();
    let framed = |state: &AppState| {
        let entries = state.action_log.entries();
        entries
            .filter(|entry| entry.text == "Framed camera #1 of demo")
            .count()
    };
    for (clicks, framings) in [(1, 0), (2, 1)] {
        for pressed in [true, false] {
            frame(&mut state, vec![press(pressed, plain)]);
        }
        assert_eq!(state.selected_camera, Some(CameraRef::new(id, 1)));
        assert_eq!(framed(&state), framings, "after {clicks} clicks");
    }
    let output = frame(&mut state, Vec::new());
    assert_eq!(selected(&output), [false, true]);

    let ctrl = egui::Modifiers::CTRL | egui::Modifiers::COMMAND;
    frame(&mut state, vec![egui::Event::ModifiersChanged(ctrl)]);
    for pressed in [true, false] {
        frame(&mut state, vec![press(pressed, ctrl)]);
    }
    assert_eq!(state.selected_camera, None);
    let output = frame(&mut state, Vec::new());
    assert_eq!(selected(&output), [false, false]);
}

/// The images whose bins and rows a panel marks, and the points whose bins it
/// does, are the selected and the hovered one of the reconstruction asked for,
/// and none of another's.
#[test]
fn highlighted_images_and_points_are_those_of_the_reconstruction_asked_for() {
    let (shown, other) = (ReconId::from_raw(1), ReconId::from_raw(2));
    let mut state = AppState::new();
    state.selected_image = Some(ImageRef::new(shown, 3));
    state.own_hover(Some(ImageRef::new(shown, 5)), None);
    let both = crate::histogram::Highlight {
        selected: Some(3),
        hovered: Some(5),
    };
    assert_eq!(state.highlighted_images(shown), both);
    let neither = crate::histogram::Highlight::default();
    assert_eq!(state.highlighted_images(other), neither);

    state.selected_point = Some(PointRef::new(shown, 3));
    state.own_hover(None, Some(PointRef::new(shown, 5)));
    assert_eq!(state.highlighted_points(shown), both);
    assert_eq!(state.highlighted_points(other), neither);
}

/// A frame of the tab `draw` draws, once its layout has settled, with its
/// context: `selected` and `hovered` are the images of `state`'s only
/// reconstruction that are selected and hovered, and the pointer is nowhere.
fn marked_tab(
    state: &mut AppState,
    [selected, hovered]: [usize; 2],
    draw: impl Fn(&mut TabContext<'_>, &mut egui::Ui),
) -> (egui::FullOutput, egui::Context) {
    let id = state.scene[0].id;
    state.select_image(Some(ImageRef::new(id, selected)));
    state.own_hover(Some(ImageRef::new(id, hovered)), None);
    let mut panels = Panels::default();
    panels.ctx.enable_accesskit();
    let mut frame = || {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 900.0),
            )),
            ..Default::default()
        };
        panels.output(state, &mut TrackView::new(), input, &draw)
    };
    for _ in 0..4 {
        frame();
    }
    let output = frame();
    (output, panels.ctx)
}

/// Check the marks of each of `histograms`, a histogram with the start of its
/// bins' names, in a frame of [`marked_tab`].
fn assert_bin_marks(
    output: &egui::FullOutput,
    ctx: &egui::Context,
    histograms: &[(String, crate::histogram::Histogram)],
    [selected, hovered]: [usize; 2],
) {
    use crate::test_support::{expected_bin_marks, output_bin_marks};
    let mut apart = 0;
    for (named, histogram) in histograms {
        let expected = expected_bin_marks(histogram, selected, hovered);
        apart += usize::from(!expected.iter().any(|bin| bin.outlined && bin.brighter));
        assert_eq!(output_bin_marks(output, ctx, named), expected, "{named}");
    }
    assert!(apart > 0, "the two images share a bin in every histogram");
}

/// The Colour Model tab hands its panel the selected and the hovered image:
/// their bins are marked, and their rows filled.
#[test]
fn the_colour_model_tab_marks_the_selected_and_the_hovered_images() {
    use crate::colour_model_panel::figures::{connected_sets, image_figures, COMPONENTS};
    use crate::state::edits::colour_model_tests::{calibrated_demo, colour_state_of};
    let (mut state, _) = colour_state_of(calibrated_demo().clone());
    let images = [0, 4];
    let (output, ctx) = marked_tab(&mut state, images, |tabs, ui| tabs.show_colour_model(ui));

    let recon = state.scene[0].recon();
    let figures = image_figures(&recon.image_set.colour_model_in_step());
    let set = connected_sets(&figures).swap_remove(0);
    let named = COMPONENTS.iter().map(|component| format!("{component} "));
    let histograms: Vec<_> = named.zip(set.histograms).collect();
    assert_bin_marks(&output, &ctx, &histograms, images);

    // The fills painted over the whole of an image's row.
    let rects = crate::test_support::output_rects(&output);
    let update = output.platform_output.accesskit_update.as_ref();
    let nodes = &update.expect("AccessKit is on").nodes;
    let fills = |image: usize| -> Vec<egui::Color32> {
        let named = format!("Image #{image} ");
        let row = nodes
            .iter()
            .find(|(_, node)| node.label().is_some_and(|label| label.starts_with(&named)))
            .and_then(|(_, node)| node.bounds())
            .unwrap_or_else(|| panic!("no row of image {image}"));
        let row = egui::Rect::from_min_max(
            egui::pos2(row.x0 as f32, row.y0 as f32),
            egui::pos2(row.x1 as f32, row.y1 as f32),
        );
        let over = rects.iter().filter(|shape| {
            (shape.rect.min - row.min).length() < 0.1 && (shape.rect.max - row.max).length() < 0.1
        });
        over.map(|shape| shape.fill).collect()
    };
    let visuals = &ctx.global_style().visuals;
    let [selection, hover] = [
        visuals.selection.bg_fill,
        visuals.widgets.hovered.weak_bg_fill,
    ];
    for image in 0..figures.len() {
        assert_eq!(
            [selection, hover].map(|fill| fills(image).contains(&fill)),
            images.map(|marked| marked == image),
            "the row of image {image}"
        );
    }
}

/// The Camera Intrinsics tab hands its panel the selected and the hovered
/// image: their bins are marked.
#[test]
fn the_camera_intrinsics_tab_marks_the_selected_and_the_hovered_images() {
    use crate::intrinsics_detail::tests::{seoul_bull_histograms, seoul_bull_v02};
    let mut state = AppState::new();
    state.append_node(seoul_bull_v02());
    let images = [0, 16];
    let (output, ctx) = marked_tab(&mut state, images, |tabs, ui| {
        tabs.show_intrinsics_detail(ui)
    });
    let histograms = seoul_bull_histograms(&state.scene[0]);
    assert_bin_marks(&output, &ctx, &histograms, images);
}

// ── A raised panel's tab is in view in its tab bar ───────────────────────

/// A click on a bin of the Colour Model tab's residuals, made while Track View
/// is behind another tab, has the row of the view it gives on screen once
/// Track View is in front again.
#[test]
fn a_view_picked_behind_track_view_is_on_screen_once_the_tab_is_shown() {
    use crate::state::edits::tests::projected_embedded_demo_with_tracks;
    let recon = projected_embedded_demo_with_tracks(4, |_| 8);
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(recon));
    let id = state.selected_recon.expect("a selected reconstruction");
    let mut frames = DockFrames::new();
    frames.state = state;
    frames.state.select_point(PointRef::new(id, 0));
    frames.state.show_panel(Tab::TrackView);
    // Whether the index of image 7, the first cell of its row, is whole on
    // screen in Track View.
    let shown = |frames: &mut DockFrames| {
        let texts = frames.run(Vec::new());
        let panel = frames.leaf(Tab::TrackView).viewport;
        let on_screen = |t: &crate::test_support::PaintedText| {
            t.text == "7" && panel.intersect(t.clip).contains_rect(t.rect)
        };
        texts.iter().any(on_screen)
    };
    assert!(!shown(&mut frames), "row 7 is below the panel");
    assert_eq!(frames.track_view.body().rows().len(), 8);

    crate::test_support::dock_behind_the_scene_tree(&mut frames.state, Tab::TrackView);
    frames.run(Vec::new());
    let response = ColourModelResponse {
        select_view: Some((1, 7)),
        ..Default::default()
    };
    with_tabs(&mut frames.state, &mut TrackView::new(), |tabs, ui| {
        tabs.apply_colour_model_response(ui, id, response)
    });
    frames.run(Vec::new());
    frames.state.show_panel(Tab::TrackView);
    assert!(shown(&mut frames));
}

/// The whole dock, a few frames of it in a window of 1280 x 720, where the
/// right-hand node is too narrow for its four tabs.
struct DockFrames {
    state: AppState,
    panels: Panels,
    track_view: TrackView,
}

impl DockFrames {
    fn new() -> Self {
        let mut frames = Self {
            state: AppState::new(),
            panels: Panels::default(),
            track_view: TrackView::new(),
        };
        frames.run(Vec::new());
        frames
    }

    /// Run one frame with each of `events`, then three without, and give back
    /// the texts the last one painted.
    fn run(&mut self, events: Vec<egui::Event>) -> Vec<crate::test_support::PaintedText> {
        let mut frame = |events| {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280.0, 720.0),
                )),
                events,
                ..Default::default()
            };
            let (state, track_view) = (&mut self.state, &mut self.track_view);
            self.panels.frame(state, track_view, input, |tabs, ui| {
                let empty = egui_dock::DockState::new(Vec::new());
                let mut dock = std::mem::replace(&mut tabs.state.dock, empty);
                egui_dock::DockArea::new(&mut dock).show_inside(ui, tabs);
                tabs.state.tab_bars.after_dock(&mut dock, ui.ctx());
                tabs.state.dock = dock;
            })
        };
        for event in events {
            frame(vec![event]);
        }
        frame(Vec::new());
        frame(Vec::new());
        frame(Vec::new())
    }

    /// Press the button at the first point of `path`, move to each other with
    /// it held, and release it at the last: a click for a path of one point.
    fn drag(&mut self, path: &[egui::Pos2]) {
        let button = |pos, pressed| egui::Event::PointerButton {
            pos,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::default(),
        };
        let (from, to) = (path[0], path[path.len() - 1]);
        let mut events = vec![egui::Event::PointerMoved(from), button(from, true)];
        events.extend(path[1..].iter().map(|&at| egui::Event::PointerMoved(at)));
        events.push(button(to, false));
        self.run(events);
    }

    fn leaf(&mut self, tab: Tab) -> &mut egui_dock::LeafNode<Tab> {
        let at = self.state.dock.find_tab(&tab).expect("docked");
        self.state.dock.leaf_mut(at.node_path()).expect("a leaf")
    }

    /// Where the title of `tab` is painted in its bar, and the part of the bar
    /// that shows tabs.
    fn title(&mut self, tab: Tab) -> [egui::Rect; 2] {
        let texts = self.run(Vec::new());
        let (bar, body) = (self.leaf(tab).rect, self.leaf(tab).viewport);
        let title = texts.iter().find(|t| {
            let y = t.rect.center().y;
            t.text == tab.title()
                && (bar.top()..body.top()).contains(&y)
                && (bar.left()..bar.right()).contains(&t.clip.center().x)
        });
        let title = title.unwrap_or_else(|| panic!("no tab of {tab:?}"));
        [title.rect, title.clip]
    }

    fn is_in_view(&mut self, tab: Tab) -> bool {
        let [title, bar] = self.title(tab);
        bar.contains_rect(title)
    }
}

/// `show_panel` brings the tab of the panel it raises into view, whichever
/// panel it is, and again where the panel was in front with its tab scrolled
/// away. A scroll of the bar made afterwards stands.
#[test]
fn show_panel_brings_the_tab_into_view() {
    let mut frames = DockFrames::new();
    assert!(!frames.is_in_view(Tab::ColourModel), "its bar has room");
    for tab in Tab::ALL.into_iter().chain([Tab::ColourModel]) {
        frames.state.show_panel(tab);
        assert!(frames.is_in_view(tab), "{tab:?}");
    }
    frames.leaf(Tab::ColourModel).scroll = 0.0;
    assert!(!frames.is_in_view(Tab::ColourModel), "the bar moved back");
    frames.state.show_panel(Tab::ColourModel);
    assert!(frames.is_in_view(Tab::ColourModel), "raised again");
}

/// A panel that comes to the front by another route has its tab brought into
/// view too: a click on the part of it that shows, and a layout applied with
/// it in front, over one that had it in front already.
#[test]
fn any_other_raise_brings_the_tab_into_view() {
    let mut frames = DockFrames::new();
    let cut = Tab::IntrinsicsDetail;
    let [title, bar] = frames.title(cut);
    assert!(title.left() < bar.right() - 4.0 && title.right() > bar.right());
    let pos = egui::pos2((title.left() + bar.right()) / 2.0, title.center().y);
    frames.drag(&[pos]);
    assert!(frames.state.panel_is_in_front(cut), "the click raised it");
    assert!(frames.is_in_view(cut));

    frames.state.show_panel(Tab::ColourModel);
    frames.run(Vec::new());
    let layout = frames.state.layout();
    frames.state.apply_layout(&layout).expect("its own layout");
    assert_eq!(frames.leaf(Tab::ColourModel).scroll, 0.0);
    assert!(frames.is_in_view(Tab::ColourModel));
}

/// A tab in front of its node is brought into view in the bar of the node it
/// is dragged into, where it is in front again, and in its own bar when it is
/// moved to the other end of it.
#[test]
fn moving_a_front_tab_brings_it_into_view() {
    let mut frames = DockFrames::new();
    let from = frames.title(Tab::SceneGraph)[0].center();
    let to = frames.leaf(Tab::TrackView).rect.center();
    frames.drag(&[from, from + egui::vec2(60.0, 60.0), to, to]);
    let tabs = [
        Tab::TrackView,
        Tab::AnnotationView,
        Tab::IntrinsicsDetail,
        Tab::ColourModel,
        Tab::SceneGraph,
    ];
    assert_eq!(frames.leaf(Tab::SceneGraph).tabs, tabs);
    assert!(frames.state.panel_is_in_front(Tab::SceneGraph));
    assert!(frames.is_in_view(Tab::SceneGraph), "into another node");

    frames.state.show_panel(Tab::TrackView);
    assert!(frames.is_in_view(Tab::TrackView));
    let at = frames.state.dock.find_tab(&Tab::TrackView).expect("docked");
    let append = (at.node_path(), egui_dock::TabInsert::Append);
    frames.state.dock.move_tab(at, append);
    assert!(frames.state.panel_is_in_front(Tab::TrackView));
    assert!(frames.is_in_view(Tab::TrackView), "along its own node");
}

/// The close of the tab in front brings the tab that takes its place into
/// view.
#[test]
fn closing_the_front_tab_brings_the_next_into_view() {
    let mut frames = DockFrames::new();
    for tab in [Tab::ColourModel, Tab::AnnotationView] {
        frames.state.show_panel(tab);
        frames.run(Vec::new());
    }
    assert!(!frames.is_in_view(Tab::TrackView), "its bar has room");
    // The close button is right of the title.
    let title = frames.title(Tab::AnnotationView)[0];
    frames.drag(&[title.right_center() + egui::vec2(20.0, 0.0)]);
    assert!(!frames.state.is_panel_open(Tab::AnnotationView));
    assert!(frames.state.panel_is_in_front(Tab::TrackView));
    assert!(frames.is_in_view(Tab::TrackView));
}

/// A bar scrolled away from its front tab stays so while the tree around its
/// node is restructured and while a panel opens behind the tab.
#[test]
fn a_change_that_moves_no_front_tab_leaves_the_bars_alone() {
    let mut frames = DockFrames::new();
    let front = Tab::ColourModel;
    frames.state.hide_panel(Tab::AnnotationView);
    frames.state.show_panel(front);
    frames.run(Vec::new());
    frames.leaf(front).scroll = 0.0;
    let stays_away = |frames: &mut DockFrames| {
        assert!(!frames.is_in_view(front), "its tab came into view");
        assert_eq!(frames.leaf(front).scroll, 0.0);
    };
    stays_away(&mut frames);
    let path = |frames: &DockFrames| {
        let at = frames.state.dock.find_tab(&front).expect("docked");
        at.node_path()
    };
    let before = path(&frames);
    for tab in [Tab::ImageBrowser, Tab::ActionLog, Tab::EditHistory] {
        frames.state.hide_panel(tab);
        frames.run(Vec::new());
    }
    assert_ne!(path(&frames), before, "the tree was not restructured");
    stays_away(&mut frames);
    frames.state.show_panel_beside(Tab::AnnotationView, front);
    frames.run(Vec::new());
    assert_eq!(frames.leaf(front).tabs.len(), 4);
    assert!(frames.state.panel_is_in_front(front));
    stays_away(&mut frames);
}

/// One frame of input for a 1600 by 900 window.
fn frame_input() -> egui::RawInput {
    egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1600.0, 900.0),
        )),
        ..Default::default()
    }
}
