// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Dock tab identity and tab rendering.
//!
//! Names the twelve panels (Scene, Background, 3D Viewer, Image Browser, Image
//! Detail, Track View, Annotation View, Camera Intrinsics, Action Log, Edit
//! History, Track Table, Colour Model) and holds the `TabViewer`
//! implementation that renders each panel's content. How they are *arranged* —
//! the default grid, the Panels menu, the layout file — is [`crate::layout`].

use egui_dock::TabViewer;
use sfmtool_core::progress::Progress;

use crate::action_log::Kind;
use crate::background::Operation;
use crate::colour_model_panel::{ColourModelPanel, ColourModelResponse};
use crate::document::VersionSerial;
use crate::image_browser::ImageBrowser;
use crate::image_detail::ImageDetail;
use crate::image_menu::ImageMenuAction;
use crate::intrinsics_detail::IntrinsicsDetail;
use crate::platform;
use crate::scene::{selected_node, CameraRef, ImageRef, PointRef, ReconId, SceneNode};
use crate::scene_graph::{SceneGraphPanel, SceneGraphResponse};
use crate::state::{AppState, FeatureDisplaySettings, IntrinsicsDisplaySettings, OverlayMode};
use crate::track_table_panel::TrackTablePanel;
use crate::track_view::{TrackBodyResponse, TrackView};
use crate::viewer_3d::Viewer3D;
use crate::widget_name::set_widget_name;

mod tab_bars;
#[cfg(test)]
mod tests;

pub(crate) use tab_bars::TabBars;

/// Tabs that can appear in the dock area.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Tab {
    SceneGraph,
    /// The long operations each queue is running off the GUI thread, and what
    /// each queue's last one cost. See [`crate::background::panel`].
    BackgroundTasks,
    Viewer3D,
    ImageBrowser,
    ImageDetail,
    /// The selected point read as a track, or the focused item
    /// while its *Edit* box is ticked. See [`crate::track_view`].
    TrackView,
    /// One measurement of the selected reconstruction: its endpoints and what
    /// the reconstruction makes of it. See [`crate::annotation_view`].
    AnnotationView,
    IntrinsicsDetail,
    ActionLog,
    EditHistory,
    /// Every live point of the selected reconstruction as a row of the track
    /// table. See [`crate::track_table_panel`].
    TrackTable,
    /// What the selected reconstruction's colour model holds. See
    /// [`crate::colour_model_panel`].
    ColourModel,
}

impl Tab {
    pub(crate) fn title(self) -> &'static str {
        match self {
            Tab::SceneGraph => "Scene",
            Tab::BackgroundTasks => "Background Tasks",
            Tab::Viewer3D => "3D Viewer",
            Tab::ImageBrowser => "Image Browser",
            Tab::ImageDetail => "Image Detail",
            Tab::TrackView => "Track View",
            Tab::AnnotationView => "Annotation View",
            Tab::IntrinsicsDetail => "Camera Intrinsics",
            Tab::ActionLog => "Action Log",
            Tab::EditHistory => "Edit History",
            Tab::TrackTable => "Track Table",
            Tab::ColourModel => "Colour Model",
        }
    }
}

/// The body rectangle of `panel`, in logical points, or `None` when the panel
/// is not docked or has not been laid out.
///
/// `LeafNode::viewport` is the tab *body*, below the tab bar. `Rect::NOTHING`
/// is what a leaf carries until the dock has drawn it once, and it is not a
/// rectangle anything can be measured against, so it reads as `None`.
pub(crate) fn panel_body_points(
    dock: &egui_dock::DockState<Tab>,
    panel: Tab,
) -> Option<egui::Rect> {
    let path = dock.find_tab(&panel)?;
    let leaf = dock.leaf(path.node_path()).ok()?;
    let rect = leaf.viewport;
    (rect.is_finite() && rect.is_positive()).then_some(rect)
}

/// Holds mutable references to all state needed to render any tab.
pub(crate) struct TabContext<'a> {
    pub(crate) state: &'a mut AppState,
    pub(crate) viewer_3d: &'a mut Viewer3D,
    pub(crate) scene_graph: &'a mut SceneGraphPanel,
    pub(crate) image_browser: &'a mut ImageBrowser,
    pub(crate) image_detail: &'a mut ImageDetail,
    pub(crate) track_view: &'a mut TrackView,
    pub(crate) annotation_view: &'a mut crate::annotation_view::AnnotationView,
    pub(crate) track_table: &'a mut TrackTablePanel,
    pub(crate) intrinsics_detail: &'a mut IntrinsicsDetail,
    pub(crate) colour_model: &'a mut ColourModelPanel,
    /// Where the panel work that can outlast a frame reports: the `.sift`
    /// reads the overlays ask for.
    ///
    /// The **egui pass's own** `Progress`, not the frame collector's, and that
    /// is not a detail: a phase carries its depth, and one opened at the top
    /// of the frame while the pass is open would read as the pass's sibling
    /// rather than its child -- which would leave the pass's own row unclosed.
    /// A panel body runs inside the pass, so what it opens nests under it and
    /// reaches the entry the frame settles.
    pub(crate) frame: Progress<'a>,
    // Per-frame values needed by viewer_3d.show():
    pub(crate) scene_texture_id: Option<egui::TextureId>,
    pub(crate) hover_depth: Option<f32>,
    /// The entity under the cursor in the 3D viewport, decoded from the pick
    /// buffer — a ref, so the overlay knows which reconstruction it names.
    pub(crate) hover_pick: Option<crate::scene_renderer::PickTarget>,
    pub(crate) gesture_events: &'a [platform::GestureEvent],
    pub(crate) scroll_input: &'a platform::ScrollInput,
    pub(crate) diagnostics: Option<(u32, u32, u32, u32)>,
    pub(crate) handler_ok: bool,
}

impl TabViewer for TabContext<'_> {
    type Tab = Tab;

    fn id(&mut self, tab: &mut Self::Tab) -> egui::Id {
        egui::Id::unique(*tab)
    }

    fn title(&mut self, tab: &mut Self::Tab) -> egui::WidgetText {
        tab.title().into()
    }

    fn on_tab_button(&mut self, tab: &mut Self::Tab, response: &egui::Response) {
        self.state.tab_bars.note(*tab, response);
    }

    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Self::Tab) {
        match tab {
            Tab::SceneGraph => {
                let response = self.scene_graph.show(ui, self.state);
                self.apply_scene_graph_response(ui, response);
            }
            // The other one: a session that has run nothing in the background
            // is a thing this panel says out loud rather than showing blank.
            Tab::BackgroundTasks => crate::background::panel::show(ui, self.state),
            Tab::Viewer3D => self.show_viewer_3d(ui),
            Tab::ImageBrowser => self.show_image_browser(ui),
            Tab::ImageDetail => self.show_image_detail(ui),
            Tab::TrackView => self.show_track_view(ui),
            Tab::AnnotationView => self.show_annotation_view(ui),
            Tab::IntrinsicsDetail => self.show_intrinsics_detail(ui),
            // One of the two tabs with no empty state: an empty scene still has
            // a session, and the log is exactly what says so.
            Tab::ActionLog => crate::action_log::show(ui, &mut self.state.action_log),
            Tab::EditHistory => self.show_edit_history(ui),
            Tab::TrackTable => self.track_table.show(ui, self.state),
            Tab::ColourModel => self.show_colour_model(ui),
        }
    }

    /// Every panel closes, the 3D Viewer included — a window showing only the
    /// Image Detail panel is a legitimate way to study a feature overlay, and
    /// the Panels menu is the way back from any of it.
    ///
    /// The close button and the removal are `egui_dock`'s (`is_closeable`
    /// defaults to `true`); what the viewer adds is the log line, because the
    /// tab bar's button and the menu's tick are the same action and should
    /// read the same in the record.
    fn on_close(&mut self, tab: &mut Self::Tab) -> egui_dock::tab_viewer::OnCloseResponse {
        self.state.record_closed(*tab);
        egui_dock::tab_viewer::OnCloseResponse::Close
    }
}

impl TabContext<'_> {
    /// The 3D Viewer tab: the reconstruction-stepping keys, the HUD, and the
    /// viewport itself, in the borrow order the three of them require.
    fn show_viewer_3d(&mut self, ui: &mut egui::Ui) {
        // `[` / `]` step the selected reconstruction. Handled here
        // rather than inside `show` because it is the one viewport
        // binding that needs the whole scene; gated on the same
        // keyboard arbitration the viewport's own bindings use, so a
        // HUD `DragValue` being typed into still owns the keys.
        if !ui.ctx().egui_wants_keyboard_input() {
            // The Move Camera keys go first, and for the same reason `[` / `]`
            // are here: they need the state the viewport is not handed. A
            // `,` / `.` step has already happened by now, at the app level,
            // and released any lock it found held.
            if let Some(moved) = crate::camera_lock::handle_keys(ui, self.viewer_3d, self.state) {
                self.forget_recon(moved);
            }
            if let Some(moved) = crate::camera_lock::exit_implicitly_on_look_through_key(
                ui,
                self.viewer_3d,
                self.state,
            ) {
                self.forget_recon(moved);
            }
            if let Some(moved) =
                crate::camera_lock::exit_implicitly_on_recon_step(ui, self.viewer_3d, self.state)
            {
                self.forget_recon(moved);
            }
            self.viewer_3d.handle_recon_step(ui, self.state);
        }
        if self.state.selected_recon.is_some() {
            // The HUD goes up before the viewport claims the rect: it
            // lives on its own `Area` layer (so it still paints on top),
            // and `show` below consults the rect it occupies to arbitrate
            // every pointer input path.
            self.viewer_3d
                .show_hud(ui, self.state, self.diagnostics, self.handler_ok);
            // The tool strip at the left edge, for the same reason and in the
            // same way.
            self.viewer_3d
                .show_tool_strip(ui, &mut self.state.action_log);
        }
        // Read before the node is borrowed out of the scene: the status
        // line is derived from the whole log, and the viewport call
        // below holds the log mutably for the keyboard bindings.
        let status = self.state.status_message();
        // Read here for the same reason: the point menu greys its entries with
        // it, and the answer is the whole state's rather than the node's.
        let busy = self
            .state
            .selected_recon
            .and_then(|id| self.state.edit_refusal(id));
        // What the viewport is told about the node's bench: the focused item,
        // which its bench layer draws as scene geometry. Read out here, before
        // the node is borrowed out of the scene, for the reason `busy` above
        // is -- and owned (its own `Arc`, not a borrow of the state), the way
        // the Image Detail panel's own bench value is read out.
        let focused = self.state.selected_recon.and_then(|id| {
            let label = self.state.focused_track_label(id)?.to_string();
            let track = self.state.bench_track(id, &label).cloned()?;
            // The one selected observation, which the figure draws larger.
            let selected = self.state.selected_bench_observation(id, &label);
            Some((label, track, selected))
        });
        let bench_refusal = self
            .state
            .selected_recon
            .and_then(|id| {
                self.state
                    .bench_edit_refusal(id, crate::bench::ViewOnlyStep::Track)
            })
            .is_some();
        // The camera model proposal's banner, for the proposal open on the
        // node the viewport shows.
        self.viewer_3d.proposal_banner = self
            .state
            .selected_recon
            .and_then(|id| self.state.camera_model_proposal_on(id))
            .map(|proposal| {
                let selected = self
                    .state
                    .selected_point
                    .filter(|point| point.recon == proposal.recon)
                    .map(|point| point.point);
                proposal.banner_lines(selected)
            })
            .unwrap_or_default();
        // The focused measurement item, which the point menu's Set Endpoint
        // entries set an endpoint of.
        self.viewer_3d.endpoint_target = self.state.endpoint_target();
        // Why the point menu's New Measurement from Here is refused, by node.
        self.viewer_3d.measurement_start = self.state.measurement_start();
        // The image menu a right-click on a frustum opens, for the node of the
        // frustum it stands on or is about to open on, and only then.
        self.viewer_3d.image_menu = self
            .viewer_3d
            .image_menu_node()
            .and_then(|id| self.state.image_menu(id));
        // The size surfels are drawn at, which the point menu reads the
        // texel under the pointer against; none at zero opacity, where every
        // node draws dots (`NodeDisplay::of`).
        self.viewer_3d.surfel_scale = (self.state.patch_opacity > 0.0)
            .then(|| 2f64.powf(f64::from(self.state.patch_size_log2)));
        // The measurements it draws, with its own Show all measurements,
        // built again only when what they are built from has changed.
        self.viewer_3d
            .measurements
            .update(self.state, self.state.show_all_measurements);
        // Fetched only after `show_hud` has handed back its `&mut
        // AppState`: the node borrows `state.scene`, and the two cannot
        // overlap.
        let node = selected_node(&self.state.scene, self.state.selected_recon);
        if let Some(node) = node {
            let bench = focused.as_ref().map(|(_, track, selected)| {
                crate::viewer_3d::bench_track::BenchTrack {
                    node: node.id,
                    track,
                    edited: node.edited(),
                    transform: node.transform(),
                    selected: *selected,
                    // A view-only bench offers no handle, as a busy node does.
                    busy: bench_refusal,
                }
            });
            self.viewer_3d.show(
                ui,
                node,
                &self.state.scene,
                self.state.solo,
                self.state.filter_3d.as_ref(),
                self.state.selected_image,
                self.state.show_grid,
                self.state.length_scale,
                status.as_deref(),
                self.gesture_events,
                self.scroll_input,
                self.state.show_controls_help,
                self.state.show_fps,
                self.state.show_target_indicator,
                self.scene_texture_id,
                self.hover_depth,
                self.hover_pick,
                busy.as_deref(),
                bench,
                &mut self.state.action_log,
            );
            // The viewport owns the hover while the pointer is over it; the
            // pick read-back after the dock pass writes what it hovers.
            if self.viewer_3d.hover_pixel.is_some() {
                self.state.keep_hover();
            }
            // A gesture over the bench figure's handles: the patch slid,
            // resized or turned, or one of its marks clicked. Applied here
            // rather than in the viewport because both halves need the state
            // mutably, and it is borrowed out of for the whole of that call.
            self.apply_bench_gesture(focused.as_ref().map(|(label, _, _)| label.as_str()));
            // A released stroke of the eraser brush: its painted points
            // deleted as one version, applied here for the same reason.
            if let Some(gesture) = self.viewer_3d.brush_gesture.take() {
                gesture.apply(self.state);
            }
            // A click on a measurement's mark or line, applied here for the
            // same reason.
            if let Some(gesture) = self.viewer_3d.measurement_gesture.take() {
                self.apply_measurement_gesture(ui, gesture);
            }
            // An entry of the image menu a frustum opened, carried out through
            // the path the Scene tree's and the Image Browser's take.
            if let Some((image, action)) = self.viewer_3d.image_menu_action.take() {
                self.apply_image_menu_action(image, action);
            }
        } else {
            // Nothing selected is nothing on a bench: the figure would
            // otherwise hang in the scene after the node that held it closed.
            self.viewer_3d.bench_figure = None;
            self.viewer_3d.clear_measurement_instances();
            ui.centered_and_justified(|ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space(100.0);
                    if let Some(msg) = &status {
                        ui.colored_label(egui::Color32::RED, msg);
                        ui.add_space(20.0);
                    }
                    ui.heading("SfM Explorer");
                    ui.add_space(20.0);
                    ui.label("No reconstruction loaded.");
                    ui.add_space(10.0);
                    ui.label("Use File > Open to load a .sfmr file,");
                    ui.label("or File > Load Demo Data to see sample data.");
                });
            });
        }
    }

    /// Carry out what a drag or a click over the 3D viewer's bench figure asked
    /// for, on the track called `label`.
    ///
    /// One version per drag, through `AppState::edit_bench_patch` -- the call
    /// the wire's patch tools and the Image Detail panel's handles all make, so
    /// a gesture out in the world and one over a photograph are the same step
    /// with the same sentence. A click on a mark selects that row in Track View,
    /// as clicking a mark there does: the mark and the row are one observation,
    /// and a Ctrl-click adds the row to the selection or takes it out (G12).
    fn apply_bench_gesture(&mut self, label: Option<&str>) {
        use crate::viewer_3d::bench_track::BenchGesture;
        let Some(gesture) = self.viewer_3d.bench_gesture.take() else {
            return;
        };
        let (Some(id), Some(label)) = (self.state.selected_recon, label) else {
            return;
        };
        match gesture {
            BenchGesture::Edit(edit) => self.apply_patch_gesture(id, label, &edit),
            BenchGesture::SelectRow(observation, click) => {
                self.state
                    .pick_bench_observation(id, label, observation, click.into(), &[]);
            }
        }
    }

    /// Apply one released handle gesture of the 3D viewer or of Image Detail
    /// to the track called `label`, logging a refusal as a failed row.
    ///
    /// In Surface Tiling Mode a gesture that moved the patch is followed by
    /// the fit, search, normal and commit steps, once per released gesture
    /// (`AppState::edit_bench_patch_by_gesture`). Both panels come here, so a
    /// drag over a photograph and one out in the world start the same
    /// sequence.
    fn apply_patch_gesture(&mut self, id: ReconId, label: &str, edit: &crate::bench::PatchEdit) {
        let tiling = self.track_view.surface_tiling();
        if let Err(why) = self
            .state
            .edit_bench_patch_by_gesture(id, label, edit, tiling)
        {
            self.state
                .action_log
                .fail(crate::action_log::Kind::Bench, why);
        }
    }

    /// Apply what Track View asked for in Edited mode: each step on the focused
    /// item.
    ///
    /// Applied here rather than in the panel for the reason the Edit History
    /// panel's jump is: the panel holds `&AppState` while it draws, and every
    /// step below needs it mutably. One gesture per frame, so the order these
    /// are read in decides nothing.
    fn apply_track_edit_response(
        &mut self,
        ui: &egui::Ui,
        id: ReconId,
        response: TrackBodyResponse,
    ) {
        let refuse = |state: &mut AppState, outcome: Result<(), String>| {
            if let Err(why) = outcome {
                state.action_log.fail(Kind::Bench, why);
            }
        };
        if let Some(label) = response.discard.as_deref() {
            let outcome = self.state.discard_bench_item(id, label);
            refuse(self.state, outcome);
        }
        if let Some((label, to)) = response.rename.as_ref() {
            let outcome = self.state.rename_bench_item(id, label, to);
            refuse(self.state, outcome);
        }
        if response.request_goto_point {
            self.state.open_goto_point();
        }
        if response.has_pointer {
            // Track View owns the hover when it has the pointer, and produces
            // no hovered point.
            self.state
                .own_hover(response.hovered_image.map(|i| ImageRef::new(id, i)), None);
        }
        // Everything below acts on the focused item, which is what a bench
        // panel's gesture means when it names no item.
        let focused = self.state.focused_track_label(id).map(str::to_string);
        let Some(label) = focused else {
            return;
        };
        if let Some((observation, verdict)) = response.set_verdict {
            let outcome = self
                .state
                .set_bench_verdict(id, &label, observation, verdict);
            refuse(self.state, outcome);
        }
        if let Some(observations) = response.unpin_verdicts.as_deref() {
            let outcome = self.state.unpin_bench_verdicts(id, &label, observations);
            refuse(self.state, outcome);
        }
        if let Some(observations) = response.pin_verdicts.as_deref() {
            let outcome = self.state.pin_bench_verdicts(id, &label, observations);
            refuse(self.state, outcome);
        }
        if let Some(thresholds) = response.apply_thresholds.as_ref() {
            let outcome = self.state.apply_bench_thresholds(id, &label, thresholds);
            refuse(self.state, outcome);
        }
        if let Some(observation) = response.accept_walk {
            let outcome = self.state.accept_bench_walk(id, &label, observation);
            refuse(self.state, outcome);
        }
        if let Some(observation) = response.set_reference {
            let outcome = self.state.set_bench_reference(id, &label, observation);
            refuse(self.state, outcome);
        }
        if let Some(pick) = response.pick_row.as_ref() {
            self.state.pick_bench_observation(
                id,
                &label,
                pick.observation,
                pick.click,
                &pick.shown,
            );
        }
        if let Some(rows) = response.split.as_ref() {
            let outcome = self.state.split_bench_track(id, &label, rows).map(|_| ());
            refuse(self.state, outcome);
        }
        if response.duplicate {
            let outcome = if self.track_view.surface_tiling() {
                self.state.duplicate_for_surface_tiling(id, &label)
            } else {
                self.state.duplicate_bench_item(id, &label)
            };
            refuse(self.state, outcome.map(|_| ()));
        }
        if response.surface_tiling_off {
            self.state
                .stop_surface_tiling("Surface Tiling Mode was turned off");
        }
        if response.fit {
            // At the radius the live evaluation reads at. A refusal to begin
            // is logged by the starter, in the words its own gate uses; there
            // is nothing to say twice.
            let _ = self.state.start_bench_fit(id, &label);
        }
        if let Some(stage) = response.set_stage {
            let _ = self.state.start_bench_stage(id, &label, stage);
        }
        if let Some(step) = response.normal {
            // A refusal is logged by the starter, as the fit's is.
            let _ = self.state.start_bench_normal(id, &label, step);
        }
        if response.normal_with_settings {
            self.state.open_bench_normal_settings(id, &label);
        }
        if let Some(observation) = response.search_descriptors {
            let _ = self
                .state
                .start_bench_descriptor_search(id, &label, observation, None, None);
        }
        if let Some(observation) = response.search_geometry {
            let _ = self
                .state
                .start_bench_geometry_search(id, &label, observation);
        }
        if response.commit {
            match self.state.commit_bench_track(id, &label) {
                Err(why) => self.state.action_log.fail(Kind::Edit, why),
                // A commit that found the point already holding this track
                // pushed no version, so the caches still describe the value
                // the node holds and there is nothing to forget.
                Ok(written) if !written.changed => {}
                Ok(_) => {
                    // The commit gave the node a new version, so what the
                    // panels cached about its points describes a value it no
                    // longer holds. The point it wrote is already the
                    // selection, chosen by the step itself so that the wire's
                    // commit and this one leave the viewer in the same place.
                    self.forget_recon(id);
                }
            }
        }
        if let Some(image) = response.select_image {
            let image = ImageRef::new(id, image);
            match response.reveal_feature {
                Some(pixel) => self.state.reveal_in_image(image, pixel),
                None => self.state.select_image(Some(image)),
            }
        }
        // After the steps, because ending a held camera move needs the state
        // mutably, as it does for a Viewed-mode row. The row's observation comes
        // with it, so the view turns to show where that observation is.
        if let Some(image) = response.request_camera_view {
            self.look_through_toward(ui, ImageRef::new(id, image), response.reveal_feature);
        }
    }

    /// The Edit History tab: the selected node's versions, and the jump a click on
    /// one of them asks for.
    ///
    /// The jump is applied here rather than in the panel for the reason every
    /// other panel's response is: the panel holds `&AppState` while it draws,
    /// and moving the cursor needs it mutably.
    fn show_edit_history(&mut self, ui: &mut egui::Ui) {
        let response = crate::edit_history_panel::show(ui, self.state);
        if let Some((id, serial)) = response.jump {
            self.apply_edit_history_jump(id, serial);
        }
    }

    /// Move `id`'s history cursor to `serial`, as a click on a version row
    /// of the Edit History panel asks.
    fn apply_edit_history_jump(&mut self, id: ReconId, serial: VersionSerial) {
        if let Err(message) = self.state.jump_to_version(id, serial) {
            self.state.action_log.fail(Kind::Edit, message);
            return;
        }
        // The cursor moved over any number of steps, one of which may have
        // been a bulk edit, so the image-keyed textures the panels hold are
        // statements about an image set that has been renumbered.
        self.forget_recon(id);
        // Camera view follows its photograph and the pose the version gives
        // it, as after the Edit menu's Undo and Redo and the wire's cursor
        // moves.
        crate::camera_lock::resnap_camera_view(self.viewer_3d, self.state);
    }

    /// The Image Browser tab: the selected reconstruction's image strip, and
    /// the selection and hover it reports back.
    fn show_image_browser(&mut self, ui: &mut egui::Ui) {
        // The image menu the thumbnails open, read before the node is borrowed
        // out of the scene. The strip shows the selected node, so that is the
        // node the menu's image belongs to.
        let image_menu = selected_node(&self.state.scene, self.state.selected_recon)
            .map(|node| node.id)
            .and_then(|id| {
                self.state.refresh_index_files(id);
                self.state.image_menu(id)
            });
        let node = selected_node(&self.state.scene, self.state.selected_recon);
        if let Some(node) = node {
            let recon = node.recon();
            let id = node.id;
            // The strip shows exactly one reconstruction's sequence.
            // Name it whenever there is more than one to confuse it
            // with; with a single file the header would be pure chrome
            // in an already-short panel.
            if self.state.scene.len() > 1 {
                ui.horizontal(|ui| {
                    ui.label(egui::RichText::new(&node.label).strong());
                    ui.label(
                        egui::RichText::new(format!("({} images)", recon.image_set.images.len()))
                            .weak()
                            .small(),
                    );
                });
            }
            let track_images = compute_track_images(self.state, node);
            let hover_track_images = compute_hover_track_images(self.state, node);
            let sibling_images =
                crate::scene::camera_sibling_images(node, self.state.selected_camera);
            let camera_view_image = self
                .viewer_3d
                .camera_view
                .as_ref()
                .and_then(|cv| cv.image.index_in(id));
            let camera_view_switching = self.viewer_3d.switching_to().is_some();
            let response = self.image_browser.show(
                ui,
                recon,
                id,
                node.display_thumbnails.as_deref(),
                self.state.selected_image_in(id),
                &track_images,
                &hover_track_images,
                &sibling_images,
                self.state.hovered_image_in(id),
                camera_view_image,
                camera_view_switching,
                self.gesture_events,
                self.scroll_input,
                image_menu.as_ref(),
                &mut self.state.action_log,
            );
            // Held back rather than applied here: `select_image`
            // wants `&mut AppState`, and `node` is borrowed out of the
            // scene for the camera-view calls below.
            let new_selection = response
                .selection_changed
                .map(|sel| sel.map(|i| ImageRef::new(id, i)));
            let requested_view = response.request_camera_view;
            // Instant camera switch during animation playback. Logs
            // nothing: it follows the selection step that produced it,
            // and a `Looking through …` between every two
            // `Selected image …` would break the coalescing that keeps
            // a scrub to one line.
            // A step onto an image with no pose leaves camera view, and that
            // one line is written, once, since playback switches no more
            // after it.
            let mut refused = None;
            if let Some(img_idx) = response.request_camera_switch {
                if self.viewer_3d.camera_view.is_some() && self.viewer_3d.camera_lock.is_none() {
                    refused = self
                        .viewer_3d
                        .switch_camera_view(ImageRef::new(id, img_idx), node)
                        .err();
                }
            }
            if let Some(why) = refused {
                self.state.action_log.fail(Kind::View, why);
            }
            if response.has_pointer {
                // The browser owns the hover when it has the pointer, and
                // produces no hovered point.
                self.state
                    .own_hover(response.hovered_image.map(|i| ImageRef::new(id, i)), None);
            }
            match new_selection {
                Some(Some(image)) => self.state.click_image(image, None, response.click),
                Some(None) => self.state.select_image(None),
                None => {}
            }
            // After the node's borrow, because ending a held camera move
            // needs the state mutably.
            if let Some(img_idx) = requested_view {
                self.look_through(ui, ImageRef::new(id, img_idx));
            }
            if let Some((img_idx, action)) = response.menu_action {
                self.apply_image_menu_action(ImageRef::new(id, img_idx), action);
            }
        } else {
            ui.centered_and_justified(|ui| {
                ui.label("No reconstruction loaded");
            });
        }
    }

    /// Look through `image`, ending a held camera move first.
    ///
    /// Every panel that asks for a camera view goes through this, so the rule
    /// that a step away from a camera in hand commits it is stated once rather
    /// than at each of the panels that can take that step. See
    /// [`crate::camera_lock`].
    fn look_through(&mut self, ui: &egui::Ui, image: ImageRef) {
        self.look_through_toward(ui, image, None);
    }

    /// Look through `image` as [`Self::look_through`] does, and when `feature`
    /// names a pixel in it, turn the view until that feature is in the middle
    /// of the viewport ([`Viewer3D::look_through_toward_feature`]).
    ///
    /// Track View's rows ask with the feature, since a row names an
    /// observation, and so do an edge's vertex rows in Annotation View, since a
    /// vertex names a pixel; a panel that names only an image asks without.
    fn look_through_toward(&mut self, ui: &egui::Ui, image: ImageRef, feature: Option<[f32; 2]>) {
        if let Some(moved) = crate::camera_lock::exit_implicitly(self.viewer_3d, self.state) {
            self.forget_recon(moved);
        }
        let Some(node) = crate::scene::node_by_id(&self.state.scene, image.recon) else {
            return;
        };
        let current_time = ui.input(|i| i.time);
        if let Some(pixel) = feature {
            self.viewer_3d.look_through_toward_feature(
                image,
                node,
                pixel,
                current_time,
                &mut self.state.action_log,
            );
        } else if self.viewer_3d.camera_view.is_some() {
            self.viewer_3d.animated_switch_camera_view(
                image,
                node,
                current_time,
                &mut self.state.action_log,
            );
        } else {
            self.viewer_3d
                .enter_camera_view(image, node, current_time, &mut self.state.action_log);
        }
    }

    /// The Image Detail tab: one image at full size with its feature and
    /// intrinsics overlays, and the selection the overlays report back.
    fn show_image_detail(&mut self, ui: &mut egui::Ui) {
        // Before the node is fetched, because taking the request needs the
        // state mutably and the node borrows the scene out of it for the rest
        // of this method. Taken rather than read: it asks for one view, on the
        // frame the panel shows the image the request named.
        let look = self
            .state
            .selected_image
            .and_then(|image| self.state.take_look(image));
        let node = selected_node(&self.state.scene, self.state.selected_recon);
        if let Some(node) = node {
            let recon = node.recon();
            let id = node.id;
            // Read out before the cache borrows below: they hold `&mut`
            // into `state`, which rules out an `&self.state` method call
            // for as long as their results are alive.
            let selected_image = self.state.selected_image_in(id);
            let selected_point = self.state.selected_point_in(id);
            let hovered_point = self.state.hovered_point_in(id);
            // What the panel is told about the node's bench: the task holding
            // it, and its focused item, which the menu's two bench entries are
            // greyed by and the bench layer draws. Read out here, beside the
            // selection, for the same reason -- and owned (the label a
            // `String`, the track its own `Arc`), because the panel is handed
            // `&mut` into the state further down the same call.
            let bench_busy = self.state.busy_refusal(id);
            // The focused measurement item, which the menu's Set Endpoint
            // entries set an endpoint of, and why they are greyed on this
            // node, if they are.
            let endpoint_target = self.state.endpoint_target();
            let endpoint_refusal = endpoint_target.as_ref().map(|target| target.refusal_on(id));
            // The node's label when its bench is view-only, which the menu's
            // entries that edit the bench are greyed by, each in its own words.
            let bench_view_only = self
                .state
                .bench_is_view_only(id)
                .then(|| self.state.node(id).map(|node| node.label.clone()))
                .flatten();
            // The measurements it draws, with its own Show all measurements,
            // built again only when what they are built from has changed.
            self.image_detail
                .measurements
                .update(self.state, self.state.feature_display.show_all_measurements);
            // And the edges, with Show all edges, likewise.
            self.image_detail.edges.update(
                self.state,
                id,
                self.state.feature_display.show_all_edges,
            );
            // Why *Create Track Here* and *Find Nearby Tracks* are greyed on the
            // image shown, if they are.
            let create_track_refusal = selected_image
                .and_then(|idx| self.state.create_track_here_refusal(ImageRef::new(id, idx)));
            let (bench_label, bench_track) = match self.state.focused_track_label(id) {
                Some(label) => (
                    Some(label.to_string()),
                    self.state.bench_track(id, label).cloned(),
                ),
                None => (None, None),
            };
            // The intrinsics the selected image was taken with, its camera
            // with its intrinsic adjustment applied — the subject of the
            // intrinsics layer, and `None` with no image selected.
            let image_intrinsics = selected_image.and_then(|idx| {
                Some((
                    crate::image_detail::ImageIntrinsicsKey::of_image(id, &recon.image_set, idx)?,
                    crate::scene::image_intrinsics(&recon.image_set, idx)?,
                ))
            });
            let camera = image_intrinsics
                .as_ref()
                .map(|(key, intrinsics)| (*key, &**intrinsics));
            // What the panel's controls were before this frame ran.
            // The toolbar, the gear popup and the `I` key inside
            // `ImageDetail::show` all write straight into the two
            // settings structs, so one snapshot around the whole
            // stretch is what turns any of them into an Action Log
            // entry — in the same words `set_image_detail_display`
            // produces, since both call one differ.
            let before = crate::state::ImageDetailDisplay::snapshot(
                &self.state.feature_display,
                &self.state.intrinsics_display,
            );
            // The side controls of the edge item focused on this node, where
            // one is, read before the toolbar borrows the display settings.
            let edge_sides = crate::image_detail::EdgeSidesControls::of(self.state, id);
            let remove_vertex_refusal = edge_sides
                .as_ref()
                .and_then(|sides| self.state.remove_vertex_refusal(id, &sides.item));
            // Overlay toolbar at the top of the detail panel
            let sides_step = show_overlay_toolbar(
                ui,
                &mut self.state.feature_display,
                &mut self.state.intrinsics_display,
                self.image_detail,
                camera,
                self.state.camera_model_proposal.as_ref(),
                edge_sides.as_ref(),
            );

            // Determine how many SIFT features to load based on overlay mode
            let read_count_for_image = |idx: usize| -> usize {
                if self.state.feature_display.overlay_mode == crate::state::OverlayMode::None {
                    // Only need tracked features
                    recon.point_set.max_track_feature_index[idx] as usize + 1
                } else {
                    // Need up to max_features (or all tracked features, whichever is more)
                    let tracked = recon.point_set.max_track_feature_index[idx] as usize + 1;
                    let display = self
                        .state
                        .feature_display
                        .max_features
                        .unwrap_or(usize::MAX);
                    tracked.max(display)
                }
            };

            // Only `sift_files` reconstructions have `.sift` companions;
            // an embedded_patches recon reads its keypoints inline, so
            // skip the (always-failing, per-frame) cache probe.
            let sift = selected_image.and_then(|idx| {
                recon.feature_indexes()?;
                let read_count = read_count_for_image(idx);
                crate::state::ensure_sift_cached(
                    &mut self.state.sift_cache,
                    recon,
                    ImageRef::new(id, idx),
                    read_count,
                    &self.frame,
                )
            });
            // The photograph's layout and tiles come from the shared cache
            // (also used by Track View's patch tiles), so each image is
            // decoded from disk at most once while the cache holds it, and
            // never on this thread: the panel asks for what it misses on the
            // rayon pool and draws it on the repaint that follows.
            let photograph_path =
                selected_image.and_then(|idx| crate::state::photograph_path(recon, idx));
            let detail_photograph =
                photograph_path
                    .as_deref()
                    .map(|path| crate::state::PhotographSource {
                        cache: &self.state.photographs,
                        requests: &self.state.photograph_requests,
                        path,
                    });
            let detail_response = self.image_detail.show(
                ui,
                node.edited(),
                id,
                node.history.current_version().serial,
                selected_image,
                look,
                selected_point,
                hovered_point,
                crate::image_detail::BenchMenu {
                    busy: bench_busy.as_deref(),
                    view_only_label: bench_view_only.as_deref(),
                    focused_track: bench_track.as_deref(),
                    lock: self.track_view.lock(),
                    create_track: create_track_refusal.as_deref(),
                    set_endpoint: endpoint_refusal.as_ref().map(|why| why.as_deref()),
                    remove_vertex: remove_vertex_refusal.as_deref(),
                },
                self.gesture_events,
                self.scroll_input,
                sift,
                detail_photograph,
                &self.state.feature_display,
                &mut self.state.intrinsics_display,
                self.state.camera_model_proposal.as_ref(),
            );
            // While animation plays, the tiles of the image it shows next at
            // the view the panel will carry over to it, asked for a frame
            // ahead so their decode starts before the frame that draws them.
            let upcoming = self
                .image_browser
                .upcoming_image(selected_image, recon.image_set.images.len());
            if let (Some(view), Some(next)) = (&detail_response.view, upcoming) {
                if let Some(path) = crate::state::photograph_path(recon, next) {
                    self.image_detail.prefetch(
                        ui.ctx(),
                        view,
                        ImageRef::new(id, next),
                        crate::state::PhotographSource {
                            cache: &self.state.photographs,
                            requests: &self.state.photograph_requests,
                            path: &path,
                        },
                    );
                }
            }
            let after = crate::state::ImageDetailDisplay::snapshot(
                &self.state.feature_display,
                &self.state.intrinsics_display,
            );
            crate::state::record_image_detail_changes(&mut self.state.action_log, &before, &after);
            // What the panel ended the frame looking at, for the wire's view
            // tools: the panel is the only thing that knows how big its body
            // is. A frame that drew no image publishes nothing and leaves the
            // last reading standing, which is the reading a view tool should
            // still be answering from.
            if let Some(view) = detail_response.view {
                self.state
                    .publish_image_detail_view(view, detail_response.tiles);
            }
            // Through the setters rather than the field: the point is inside
            // the selected reconstruction already, so the coupling rules are a
            // no-op here, but the setters are also what record the selection.
            detail_response.apply_point_click(self.state, id);
            // The bench gesture at the pixel the menu carried out, one step on
            // the node's bench that Track View then shows; a refusal is one
            // failed row, in the words the step's own gate uses. *Start cluster
            // on the bench here* is not applied here: it raises Track View, so
            // the panel keeps it for `app.rs` (`ImageDetail::take_cluster_start`).
            if let Some(pixel) = detail_response.add_bench_observation {
                if let (Some(image), Some(label)) = (self.state.selected_image, &bench_label) {
                    // No shape: the track is worked at the scale its reference
                    // already has, and a pixel says nothing about that.
                    let seed = crate::bench::Seed::Pixel {
                        pixel: [f64::from(pixel[0]), f64::from(pixel[1])],
                        radius_px: None,
                    };
                    if let Err(why) = self.state.add_bench_observation(label, image, &seed) {
                        self.state
                            .action_log
                            .fail(crate::action_log::Kind::Bench, why);
                    }
                }
            }
            // Set Endpoint A Here or B Here: that endpoint of the focused
            // measurement item set to the image shown and the pixel the menu
            // was opened at, one bench step; a refusal is one failed row.
            if let (Some((side, [x, y])), Some(image), Some(target)) = (
                detail_response.set_endpoint_here,
                selected_image,
                &endpoint_target,
            ) {
                self.state
                    .set_endpoint(&crate::bench::measurement::EndpointSet {
                        node: target.node,
                        item: target.item.clone(),
                        side,
                        image: image as u32,
                        pixel: [f64::from(x), f64::from(y)],
                    });
            }
            // The focused edge item's side controls in the toolbar and Remove
            // Vertex in the menu, each one step on it.
            let removal = detail_response
                .remove_vertex
                .map(|vertex| crate::bench::annotation::AnnotationStep::RemoveVertex { vertex });
            if let (Some(sides), Some(step)) = (&edge_sides, sides_step.or(removal)) {
                self.state.edit_annotation(id, &sides.item, &step);
            }
            // Create Track Here, from the menu entry or a Control+Shift click:
            // the run starts on a worker, and its refusal, in front of the
            // worker or from the cascade, is one failed row.
            if let (Some(pixel), Some(image)) = (detail_response.create_track_here, selected_image)
            {
                self.state
                    .create_track_here(ImageRef::new(id, image), pixel);
            }
            // Find Nearby Tracks, from the menu entry: the run starts on a
            // worker, and a refusal in front of it is one failed row.
            if let (Some(pixel), Some(image)) = (detail_response.find_nearby_tracks, selected_image)
            {
                self.state
                    .find_nearby_tracks_here(ImageRef::new(id, image), pixel);
            }
            // A drag of one of the bench layer's handles: the sighting placed,
            // the patch resized or turned. One version per gesture, through the
            // call the wire's patch tools make, so a drag and a tool call are
            // the same step with the same sentence; and, in Surface Tiling
            // Mode, the sequence after a move, as the 3D viewer's handles start.
            if let Some(edit) = detail_response.bench_edit {
                if let Some(label) = &bench_label {
                    self.apply_patch_gesture(id, label, &edit);
                }
            }
            // A click on one of the bench layer's marks selects that row in
            // Track View's Edited mode, which is the same gesture as clicking the row
            // there: the mark and the row are one observation. A Ctrl-click adds
            // the row to the selection or takes it out, as on the row (G12).
            if let Some(observation) = detail_response.select_bench_row {
                if let Some(label) = &bench_label {
                    self.state.pick_bench_observation(
                        id,
                        label,
                        observation,
                        detail_response.click.into(),
                        &[],
                    );
                }
            }
            // A click, a double-click or a handle drag on a drawn measurement
            // or a drawn edge.
            if let Some(gesture) = detail_response.measurement_gesture {
                self.apply_measurement_gesture(ui, gesture);
            }
            if detail_response.has_pointer {
                // Detail owns the hover when it has the pointer, and produces
                // no hovered image.
                self.state.own_hover(
                    None,
                    detail_response.hovered_point.map(|p| PointRef::new(id, p)),
                );
            }
        } else {
            ui.centered_and_justified(|ui| {
                ui.label("No reconstruction loaded");
            });
        }
    }

    /// The Track View tab: the Edit box and the body in whichever mode the box
    /// says, with each gesture applied after the draw.
    fn show_track_view(&mut self, ui: &mut egui::Ui) {
        // The viewed track, built or taken from its cache here because the
        // panel is handed `&AppState`. With an item focused there is none. The
        // frame cleared it before the dock drew, so a frame that does not draw
        // this tab leaves none (`crate::bench::viewed`).
        self.state.refresh_viewed_track();
        // The node's index files, looked for in either mode: a `.kdf` opens
        // without decoding a tree or a descriptor block and the
        // cluster-patches file is read for its metadata alone, so a session
        // that finds the files the last one built is a session that can
        // search. What the look found is held, so a frame in which nothing
        // moved costs one stat.
        if let Some(id) = self.state.selected_recon {
            self.state.refresh_index_files(id);
        }
        let response = self.track_view.show(ui, self.state);
        let Some(id) = self.state.selected_recon else {
            return;
        };
        // The box (`AppState::set_editing`): a put is a bench step, refused in
        // its own words; focusing an item already on the bench and unfocusing
        // are not.
        if let Some(on) = response.set_edit {
            if let Err(why) = self.state.set_editing(id, on) {
                self.state.action_log.fail(Kind::Bench, why);
            }
        }
        // A chip in the recent items strip: focus its item, which selects the
        // item's node and origin. No version, so a busy node does not refuse it.
        if let Some((node, label)) = &response.focus_item {
            if let Err(why) = self.state.focus_bench_item(*node, label) {
                self.state.action_log.fail(Kind::Selection, why);
            }
        }
        let Some(body) = response.body else {
            return;
        };
        // The patch-file actions name what the panel drew: a point in Viewed
        // mode, the focused track in Edited mode, and either way the selected
        // reconstruction for a load. The app puts up the native dialog after
        // the dock has finished.
        if let Some(request) = body.save_patch.clone() {
            match request {
                crate::save_patch::SavePatchRequest::Point(point) => {
                    self.state.request_save_patch(point);
                }
                crate::save_patch::SavePatchRequest::Track { recon, label } => {
                    self.state.request_save_track_patch(recon, &label);
                }
            }
        }
        if let Some(recon) = body.load_patch {
            self.state.request_load_patch(recon);
        }
        match body.mode {
            Some(crate::track_view::BodyMode::Edited) => {
                self.apply_track_edit_response(ui, id, body)
            }
            // The viewed track, or the empty state in its place: the same
            // selection, hover and dialog gestures and nothing that steps.
            Some(crate::track_view::BodyMode::Viewed) | None => {
                self.apply_viewed_response(ui, id, body)
            }
        }
    }

    /// The Annotation View tab: the selected measurement or annotation, or the
    /// focused item of either kind, and what its endpoint blocks, vertex rows
    /// and links report.
    ///
    /// An endpoint's click selects the endpoint and its image and reveals its
    /// pixel in Image Detail (`AppState::select_endpoint`); its double-click
    /// does that, then enters camera view through the image turned toward the
    /// pixel, as a double-click on a Track View row does. An edge's vertex row
    /// does the same with its image and pixel, and one of the focused item selects
    /// that vertex too. The panel owns both hover fields while it has the
    /// pointer, and produces no hovered point.
    fn show_annotation_view(&mut self, ui: &mut egui::Ui) {
        let response = self.annotation_view.show(ui, self.state);
        self.apply_annotation_view_response(ui, response);
    }

    /// Apply what Annotation View asked for: the hover, the selections, the
    /// *Edit* box, the toolbar, the Go to Point dialog and the camera view.
    pub(crate) fn apply_annotation_view_response(
        &mut self,
        ui: &egui::Ui,
        response: crate::annotation_view::AnnotationViewResponse,
    ) {
        if response.has_pointer {
            self.state.own_hover(response.hovered_image, None);
        }
        if let Some(measurement) = response.select_measurement {
            self.state.click_measurement(measurement, response.click);
        }
        if let Some(annotation) = response.select_annotation {
            self.state.click_annotation(annotation, response.click);
        }
        if let Some((measurement, side)) = response.select_endpoint {
            self.state.click_endpoint(measurement, side, response.click);
        }
        // A stored edge's vertex row names an image and a pixel of it, as a
        // Track View row does; the focused item's names its vertex.
        if let Some((image, pixel)) = response.select_vertex {
            self.state.click_image(image, Some(pixel), response.click);
        }
        if let Some((id, vertex)) = response.select_item_vertex {
            self.state.click_item_vertex(id, vertex, response.click);
        }
        if let Some((id, side)) = response.select_item_endpoint {
            self.state.click_item_endpoint(id, side, response.click);
        }
        if let Some(id) = response.goto_point {
            self.state.goto_point.open(Some(id));
        }
        // The box: a put is a bench step, refused in its own words; focusing
        // an item already on the bench and unfocusing are not.
        if let Some((id, on)) = response.set_edit {
            if let Err(why) = self.state.set_measurement_or_annotation_editing(id, on) {
                self.state.action_log.fail(Kind::Bench, why);
            }
        }
        // A tick commits what the focused item holds uncommitted, in its own
        // row, or nothing where that commit is refused.
        if let Some(on) = response.set_auto_commit {
            if let Some(Err(why)) = self.state.set_measurement_auto_commit(on) {
                self.state.action_log.fail(Kind::Edit, why);
            }
        }
        if let Some((id, label)) = response.commit {
            if let Err(why) = self.state.commit_bench_measurement(id, &label) {
                self.state.action_log.fail(Kind::Edit, why);
            }
        }
        if let Some((id, label)) = response.commit_annotation {
            if let Err(why) = self.state.commit_bench_annotation(id, &label) {
                self.state.action_log.fail(Kind::Edit, why);
            }
        }
        if let Some((id, label)) = response.discard {
            if let Err(why) = self.state.discard_bench_item(id, &label) {
                self.state.action_log.fail(Kind::Bench, why);
            }
        }
        if let Some((id, label, to)) = response.rename {
            if let Err(why) = self.state.rename_bench_item(id, &label, &to) {
                self.state.action_log.fail(Kind::Bench, why);
            }
        }
        if let Some((id, label, to)) = response.set_label {
            if let Err(why) = self.state.set_bench_measurement_label(id, &label, &to) {
                self.state.action_log.fail(Kind::Bench, why);
            }
        }
        if let Some((id, label, to)) = response.set_annotation_label {
            let step = crate::bench::annotation::AnnotationStep::SetLabel(to);
            self.state.edit_annotation(id, &label, &step);
        }
        if let Some((id, label, text)) = response.set_distance {
            if let Err(why) = self.state.set_bench_measurement_distance(id, &label, &text) {
                self.state.action_log.fail(Kind::Bench, why);
            }
        }
        // An endpoint block's image drop-down or pixel field: one step that
        // sets the image and the pixel, or a refused number in one failed row.
        if let Some(set) = &response.set_endpoint {
            self.state.set_endpoint(set);
        }
        if let Some(why) = response.endpoint_refused {
            self.state.action_log.fail(Kind::Bench, why);
        }
        if let Some(switch) = response.switch_endpoint {
            if let Err(why) = self.state.set_bench_measurement_endpoint(
                switch.node,
                &switch.item,
                switch.side,
                switch.image,
                switch.pixel,
                crate::bench::measurement::EndpointMove::Switch,
            ) {
                self.state.action_log.fail(Kind::Bench, why);
            }
        }
        if let Some((id, side)) = response.look_through_item {
            let label = self
                .state
                .focused_item_label(id)
                .unwrap_or_default()
                .to_string();
            self.look_through_endpoint(
                ui,
                crate::measurement_marks::DrawnId::Item { node: id, label },
                side,
            );
        }
        if let Some((image, pixel)) = response.look_through_vertex {
            self.look_through_toward(ui, image, Some(pixel));
        }
        // Last, because ending a held camera move needs the state mutably.
        if let Some((measurement, side)) = response.look_through {
            self.look_through_endpoint(
                ui,
                crate::measurement_marks::DrawnId::Stored(measurement),
                side,
            );
        }
    }

    /// A double-click on an endpoint, on its block in Annotation View or on
    /// its mark in the 3D view or Image Detail: select the endpoint as a click
    /// does, then enter camera view through its image turned toward its pixel,
    /// as a double-click on a Track View row does. An endpoint whose image is
    /// past the image set selects and moves nothing more.
    pub(crate) fn look_through_endpoint(
        &mut self,
        ui: &egui::Ui,
        id: crate::measurement_marks::DrawnId,
        side: crate::measurements::EndpointSide,
    ) {
        let target = match id {
            crate::measurement_marks::DrawnId::Item { node, .. } => {
                self.state.select_item_endpoint(node, side);
                self.state.focused_item_endpoint(node, side)
            }
            crate::measurement_marks::DrawnId::Stored(measurement) => {
                self.state.select_endpoint(measurement, side);
                self.state
                    .distance_row(measurement)
                    .and_then(|row| row.endpoint(side))
                    .map(|e| (ImageRef::new(measurement.recon, e.image as usize), e.pixel))
            }
        };
        let Some((image, [x, y])) = target else {
            return;
        };
        let held = crate::scene::node_by_id(&self.state.scene, image.recon)
            .is_some_and(|node| image.index() < node.recon().image_set.images.len());
        if held {
            self.look_through_toward(ui, image, Some([x as f32, y as f32]));
        }
    }

    /// Apply what a click, a double-click or a handle drag on a drawn
    /// measurement asked for, in the 3D view or Image Detail.
    ///
    /// A click on a stored measurement's line selects it, and one on its mark
    /// selects it and that endpoint, as a click on the endpoint block does; on
    /// the focused item a mark's click selects that endpoint of the item, and
    /// its line's asks for nothing, the item being focused already. A
    /// Ctrl-click on the measurement or the endpoint already selected clears
    /// it (G1, `AppState::click_measurement`, `AppState::click_endpoint`). A
    /// double-click on a mark is [`Self::look_through_endpoint`]. A released
    /// handle drag is the *Set an endpoint's image and pixel* step, a refusal
    /// one failed row.
    ///
    /// A click on a stored edge selects it (`AppState::click_annotation`), as
    /// one on its Scene tree row does, and a double-click on its vertex's mark
    /// selects it and enters camera view as one on the vertex's row in
    /// Annotation View does (G2). On the focused edge item a click on a
    /// vertex's mark or arrow tip selects the vertex, a Ctrl-click on the one
    /// selected clears it (`AppState::click_item_vertex`), a double-click
    /// selects it and enters camera view, leaving the item focused, and a
    /// released drag is one step on the item (`AppState::edit_annotation`).
    pub(crate) fn apply_measurement_gesture(
        &mut self,
        ui: &egui::Ui,
        gesture: crate::measurement_marks::MeasurementGesture,
    ) {
        use crate::measurement_marks::{DrawnId, MeasurementGesture};
        match gesture {
            MeasurementGesture::Select(DrawnId::Stored(measurement), click) => {
                self.state.click_measurement(measurement, click);
            }
            MeasurementGesture::Select(DrawnId::Item { .. }, _) => {}
            MeasurementGesture::SelectEndpoint(DrawnId::Stored(measurement), side, click) => {
                self.state.click_endpoint(measurement, side, click);
            }
            MeasurementGesture::SelectEndpoint(DrawnId::Item { node, .. }, side, click) => {
                self.state.click_item_endpoint(node, side, click);
            }
            MeasurementGesture::LookThrough(id, side) => self.look_through_endpoint(ui, id, side),
            MeasurementGesture::SetEndpoint(set) => self.state.set_endpoint(&set),
            MeasurementGesture::SelectEdge(edge, click) => {
                self.state.click_annotation(edge, click);
            }
            MeasurementGesture::SelectVertex(vertex, click) => {
                self.state
                    .click_item_vertex(vertex.image.recon, vertex.index, click);
            }
            MeasurementGesture::LookThroughVertex(edge, vertex) => {
                match edge {
                    Some(edge) => self.state.select_annotation(edge),
                    None => self
                        .state
                        .select_item_vertex(vertex.image.recon, vertex.index),
                }
                let pixel = vertex.pixel.map(|v| v as f32);
                self.look_through_toward(ui, vertex.image, Some(pixel));
            }
            MeasurementGesture::EditEdge { node, item, step } => {
                self.state.edit_annotation(node, &item, &step);
            }
        }
    }

    /// Apply what Track View asked for in Viewed mode or from its empty state:
    /// the image selection and the camera view its rows report, the hover,
    /// the Go to Point dialog, and the read-only bars its boxes moved.
    fn apply_viewed_response(&mut self, ui: &egui::Ui, id: ReconId, response: TrackBodyResponse) {
        let new_selection = response
            .select_image
            .map(|img_idx| (ImageRef::new(id, img_idx), response.reveal_feature));
        let requested_view = response
            .request_camera_view
            .map(|img_idx| (ImageRef::new(id, img_idx), response.reveal_feature));
        if response.has_pointer {
            // Track View owns the hover when it has the pointer, and produces
            // no hovered point.
            self.state
                .own_hover(response.hovered_image.map(|i| ImageRef::new(id, i)), None);
        }
        if response.request_goto_point {
            self.state.open_goto_point();
        }
        // No version, no row: the bars judge the viewed track's readings and
        // nothing else.
        if let Some(bars) = response.viewed_thresholds {
            self.state.set_viewed_thresholds(bars);
        }
        // The row names an observation, so the selection carries its pixel
        // with it and the Image Detail panel brings it into view when the
        // image arrives zoomed in on somewhere else.
        // A Ctrl-click on the selected image's row clears the image (G1).
        if let Some((image, pixel)) = new_selection {
            self.state.click_image(image, pixel, response.click);
        }
        // Last, because ending a held camera move needs the state mutably. The
        // row's observation comes with the image, so the view turns to show
        // it.
        if let Some((image, feature)) = requested_view {
            self.look_through_toward(ui, image, feature);
        }
    }

    /// The Camera Intrinsics tab: the selected camera's model and its derived
    /// quantities, for the camera and image the selection names, and the
    /// camera model proposal when one is open on that camera.
    fn show_intrinsics_detail(&mut self, ui: &mut egui::Ui) {
        // Read before the node is borrowed out of the scene, since it asks
        // the whole state.
        let switch_refusal = self
            .state
            .selected_camera
            .and_then(|camera| self.state.switch_model_refusal(camera));
        let node = selected_node(&self.state.scene, self.state.selected_recon);
        if let Some(node) = node {
            // Both indices are read out of the *selected* node: the
            // selection coupling puts `selected_camera` inside the
            // selected reconstruction (`select_camera` selects the
            // recon that owns it, and `select_recon` filters it), so
            // there is no third recon for this panel to follow.
            let selected_camera = self.state.selected_camera.and_then(|c| c.index_in(node.id));
            let images = self.state.highlighted_images(node.id);
            let response = self.intrinsics_detail.show(
                ui,
                node,
                selected_camera,
                images,
                self.state.camera_model_proposal.as_mut(),
                switch_refusal.as_deref(),
            );
            if response.has_pointer {
                // The panel raises an image only from a per-image
                // histogram's bin, the image a click there would select,
                // and never a point, so owning the pointer means setting
                // the one and clearing the other: a highlight left over
                // from the panel the pointer came from would otherwise
                // sit there for as long as the user reads a table.
                self.state.own_hover(response.hovered_image, None);
            }
            if let Some(image) = response.select_image {
                self.state.click_image(image, None, response.click);
            }
            if let Some(camera) = response.switch_model {
                let moved = crate::camera_model_proposal::open_in_window(
                    self.viewer_3d,
                    self.state,
                    camera,
                    false,
                );
                if let Some(moved) = moved {
                    self.forget_recon(moved);
                }
            }
            match response.proposal {
                Some((camera, crate::intrinsics_detail::ProposalAction::Apply)) => {
                    // A refusal is already an Action Log row, written by the
                    // apply in the words the greyed button carries.
                    if let Ok(applied) = self.state.apply_camera_model_proposal(camera.recon) {
                        if let Some(id) = applied.pushed() {
                            self.forget_recon(id);
                        }
                    }
                }
                Some((camera, crate::intrinsics_detail::ProposalAction::Cancel)) => {
                    self.state.drop_camera_model_proposal(
                        camera.recon,
                        crate::camera_model_proposal::Dropped::Cancelled,
                    );
                }
                None => {}
            }
            // Last, because ending a held camera move needs the state mutably.
            if let Some(image) = response.request_camera_view {
                self.look_through(ui, image);
            }
        } else {
            ui.centered_and_justified(|ui| {
                ui.label("No reconstruction loaded");
            });
        }
    }

    /// The Colour Model tab: the images, the cameras and the points of the
    /// selected reconstruction's colour model, and the selection, hover, camera
    /// view, framing and image menu its rows, histograms and camera titles
    /// report back, with the start and the stop of the residuals' run. The
    /// click on *List in Track Table* is `app.rs`'s to apply
    /// ([`ColourModelPanel::take_term_list`]).
    fn show_colour_model(&mut self, ui: &mut egui::Ui) {
        let node = selected_node(&self.state.scene, self.state.selected_recon);
        let Some(id) = node.map(|node| node.id) else {
            ui.centered_and_justified(|ui| {
                ui.label("No reconstruction loaded");
            });
            return;
        };
        self.state.refresh_index_files(id);
        let state = &*self.state;
        let Some(node) = state.node(id) else { return };
        let selected_camera = state.selected_camera.and_then(|c| c.index_in(id));
        let (images, points) = (state.highlighted_images(id), state.highlighted_points(id));
        let menu = || state.image_menu(id);
        let residuals = state.residuals_state(id);
        let response =
            self.colour_model
                .show(ui, node, images, points, selected_camera, &residuals, &menu);
        self.apply_colour_model_response(ui, id, response);
    }

    /// Apply what the Colour Model panel reported of the images, the cameras
    /// and the points of `id`.
    fn apply_colour_model_response(
        &mut self,
        ui: &egui::Ui,
        id: ReconId,
        response: ColourModelResponse,
    ) {
        let image = |index| ImageRef::new(id, index);
        if response.has_pointer {
            self.state.own_hover(
                response.hovered_image.map(image),
                response.hovered_point.map(|index| PointRef::new(id, index)),
            );
        }
        if let Some(index) = response.select_point {
            let point = PointRef::new(id, index);
            self.state.click_point(point, response.click);
        }
        if let Some((point, index)) = response.select_view {
            let point = PointRef::new(id, point);
            self.state.click_view(point, image(index), response.click);
        }
        if let Some(index) = response.select_camera {
            let camera = CameraRef::new(id, index);
            self.state.click_camera(camera, response.click);
        }
        if let Some(index) = response.select_image {
            self.state.click_image(image(index), None, response.click);
        }
        if response.compute_residuals {
            if let Err(why) = self.state.start_colour_residuals(id) {
                let kind = Operation::COMPUTE_COLOUR_RESIDUALS.kind;
                self.state.action_log.fail(kind, why);
            }
        }
        if let Some(task) = response.cancel_residuals {
            self.state.cancel_background_task(task);
        }
        if let Some(index) = response.zoom_to_camera {
            self.zoom_to_camera(ui, CameraRef::new(id, index));
        }
        // Last, because each can need the whole state: ending a held camera
        // move, and an edit.
        if let Some(index) = response.request_camera_view {
            self.look_through(ui, image(index));
        }
        if let Some((index, action)) = response.menu_action {
            self.apply_image_menu_action(image(index), action);
        }
    }

    /// Frame the images that share the lens `camera` in the 3D view, as a
    /// double-click on a camera does in every panel (G2): for a rig that is one
    /// sensor's entire trajectory.
    fn zoom_to_camera(&mut self, ui: &egui::Ui, camera: CameraRef) {
        if let Some(node) = crate::scene::node_by_id(&self.state.scene, camera.recon) {
            let centres = crate::scene::FitPoints::positions(crate::scene::camera_world_centres(
                node,
                camera.index(),
            ));
            let what = format!("Framed camera #{} of {}", camera.index(), node.label);
            self.zoom_to_fit(ui, &centres, what);
        }
    }

    /// Apply what the Scene panel reported: selection, hover, camera view,
    /// per-node zoom-to-fit, and the node lifecycle operations.
    fn apply_scene_graph_response(&mut self, ui: &egui::Ui, response: SceneGraphResponse) {
        // Coarsest first: a recon row click is the one that enforces the
        // finer-selection invariant, and a finer selection reported in the same
        // frame should win over it rather than be cleared by it. A selection
        // in another node than a camera held in hand ends the lock after the
        // frame, wherever it was made (`camera_lock::exit_implicitly_on_selection`).
        if let Some(id) = response.select_recon {
            self.state.click_recon(id, response.click);
        }
        // A Bench row: a click selects its node, as the node row does, and a
        // Ctrl-click on the focused item's row unfocuses it.
        if let Some((id, position)) = response.click_bench_item {
            self.state.click_bench_item(id, position, response.click);
        }
        // Between the two: a camera is coarser than an image (it names the
        // whole set of images that share it) and finer than a reconstruction,
        // and `select_camera` clears an image taken through a *different* lens
        // — so an image reported in the same frame has to be applied after it.
        if let Some(camera) = response.select_camera {
            self.state.click_camera(camera, response.click);
        }
        if let Some(image) = response.select_image {
            self.state.click_image(image, None, response.click);
        }
        if let Some(point) = response.select_point {
            self.state.click_point(point, response.click);
        }
        // A double-click's raise and framing are `app.rs`'s, once the dock is
        // back in the state; its click selects here like any other.
        if let Some(measurement) = response.select_measurement {
            self.state.click_measurement(measurement, response.click);
        }
        if let Some(annotation) = response.select_annotation {
            self.state.click_annotation(annotation, response.click);
        }
        if let Some(image) = response.request_camera_view {
            self.look_through(ui, image);
        }
        if response.has_pointer {
            // The Scene panel owns both hover fields while it has the pointer,
            // and produces only the image hover.
            self.state.own_hover(response.hovered_image, None);
        }
        // Solo is display-only and independent of selection, so it neither
        // waits on the selection application above nor disturbs it.
        if let Some(id) = response.toggle_solo {
            self.state.toggle_solo(id);
        }
        if let Some(id) = response.zoom_to_node {
            if let Some(node) = crate::scene::node_by_id(&self.state.scene, id) {
                // Framed where the node is *drawn*, so zoom-to-fit on an aligned
                // node lands on it rather than on its native coordinates.
                let points = crate::scene::FitPoints::of(node);
                let what = format!("Framed {}", node.label);
                self.zoom_to_fit(ui, &points, what);
            }
        }
        if let Some(camera) = response.zoom_to_camera {
            self.zoom_to_camera(ui, camera);
        }
        // Alignment before the node lifecycle below: both take a `ReconId`, and
        // a frame that somehow reported both should still fit before it closes.
        if let Some((source, target, options)) = response.align_node {
            self.state.align_node(source, target, options);
        }
        if let Some((image, action)) = response.image_menu {
            self.apply_image_menu_action(image, action);
        }
        // Both record their own outcome, refusals included, so the `Err` has
        // nobody left to tell.
        if let Some(id) = response.reset_transform {
            let _ = self.state.reset_node_transform(id);
        }
        // A bulk edit: the value is a whole new base, so what the panels cached
        // about its geometry describes a value the node no longer shows.
        if let Some(id) = response.bake_transform {
            if self.state.bake_node_transform(id).is_ok() {
                self.forget_recon(id);
            }
        }
        // A question first: the dialog it opens scales the node on `Apply`
        // (see `app/modals.rs`).
        if let Some(id) = response.scale_to_median_measurement {
            self.state.open_measurement_scale(id);
        }
        // A question first rather than a worker: the dialog it opens starts
        // the solve on `Run` (see `app/modals.rs`).
        if let Some(id) = response.bundle_adjust {
            self.state.open_bundle_adjust(id);
        }
        // A question first as well: the dialog lists the photographs and
        // starts the edit on `Add` (see `app/modals.rs`).
        if let Some(id) = response.add_images {
            self.state.open_add_images(id);
        }
        // A bulk edit on this thread that renumbers the images: a camera held
        // in hand on the node is ended first, as an edit of the node ends it
        // from any other gesture, and afterwards the panels' image-keyed
        // caches go and camera view moves to its photograph's new index. The
        // refusal is already an Action Log row, written by the edit.
        if let Some(id) = response.sort_images_by_name {
            if let Some(moved) =
                crate::camera_lock::exit_implicitly_for(self.viewer_3d, self.state, id)
            {
                self.forget_recon(moved);
            }
            if self.state.sort_images_by_name(id).is_ok() {
                crate::camera_lock::follow_camera_view_image(self.viewer_3d, self.state);
                self.forget_recon(id);
            }
        }
        // The same without the renumbering: the panels' caches go because the
        // node's `.sift` files are looked for elsewhere afterwards.
        if let Some(id) = response.switch_sift_extraction {
            if let Some(moved) =
                crate::camera_lock::exit_implicitly_for(self.viewer_3d, self.state, id)
            {
                self.forget_recon(moved);
            }
            if self.state.switch_sift_extraction(id).is_ok() {
                self.forget_recon(id);
            }
        }
        // A bulk edit that goes to a worker: this returns as soon as the
        // operation is running, and the version it produces is pushed by the
        // frame that collects it, which drops the panel caches itself off
        // `Polled::installed`.
        if let Some(id) = response.convert_to_embedded_patches {
            let _ = self.state.start_convert_to_embedded_patches(id);
        }
        // The colour model's two calibrations, landing as the conversion's does.
        if let Some((id, kind)) = response.calibrate_colour_model {
            let _ = self.state.start_calibrate_colour_model(id, kind);
        }
        if let Some(id) = response.clear_inconsistent_colour {
            let _ = self.state.start_clear_inconsistent_colour(id);
        }
        if let Some((id, fit)) = response.retriangulate_all_points {
            let _ = self.state.start_retriangulate_all_points(id, fit);
        }
        if let Some(id) = response.refit_all_points {
            let _ = self.state.start_refit_all_points(id);
        }
        if let Some((id, op)) = response.run_op {
            let _ = self.state.start_op(id, &op);
        }
        if let Some(id) = response.refine_all_normals_with_settings {
            self.state.open_refine_all_normals(id);
        }
        if let Some((id, op)) = response.open_op_settings {
            self.state.open_op_settings(id, op);
        }
        if let Some(id) = response.close_node {
            // Closing a node is a step away from a camera held in hand on it,
            // and it happens before the question below: an answer that arrives
            // two frames later would find the pose it was asked about gone.
            if let Some(moved) =
                crate::camera_lock::exit_implicitly_for(self.viewer_3d, self.state, id)
            {
                self.forget_recon(moved);
            }
            // So is a camera model proposal open on it, which is applied by
            // the same rule. Where that starts the background task the node
            // is busy, and the close below is refused with the busy sentence.
            if let Some(switched) = self.state.end_camera_model_proposal_on(id) {
                self.forget_recon(switched);
            }
            // A node whose cursor is not at its file is a question, not a
            // close: the prompt asks it, and `app.rs` carries out whichever
            // answer comes back on a later frame. A busy node is refused
            // before the question, since no answer could close it.
            if let Some(why) = self.state.busy_refusal(id) {
                self.state.action_log.fail(Kind::File, why);
            } else if self.state.is_dirty(id) {
                self.state
                    .close_prompt
                    .ask(crate::close_prompt::PendingClose::Node(id));
            } else {
                match self.state.close_node(id) {
                    Ok(()) => self.forget_recon(id),
                    Err(message) => self.state.action_log.fail(Kind::File, message),
                }
            }
        }
        // The Bench rows, whose items the tree names by position so that the
        // response stays a `Copy` value; the label is read off the bench here.
        // A row's double-click is not applied here: it raises Track View, so
        // the panel keeps it for `app.rs` (`SceneGraphPanel::take_bench_edit`).
        if let Some((id, position)) = response.discard_bench_item {
            if let Some(label) = self.bench_label_at(id, position) {
                if let Err(why) = self.state.discard_bench_item(id, &label) {
                    self.state.action_log.fail(Kind::Bench, why);
                }
            }
        }
        if let Some(id) = response.clear_bench {
            if let Err(why) = self.state.clear_bench(id) {
                self.state.action_log.fail(Kind::Bench, why);
            }
        }
        if let Some(measurement) = response.delete_measurement {
            if let Err(why) = self.state.delete_measurement(measurement) {
                self.state.action_log.fail(Kind::Edit, why);
            }
        }
        if let Some(annotation) = response.delete_annotation {
            if let Err(why) = self.state.delete_annotation(annotation) {
                self.state.action_log.fail(Kind::Edit, why);
            }
        }
    }

    /// The label of the item at `position` on `id`'s bench.
    fn bench_label_at(&self, id: ReconId, position: usize) -> Option<String> {
        self.state
            .bench(id)?
            .entries()
            .get(position)
            .map(|entry| entry.label.clone())
    }

    /// Carry out an entry of the image menu chosen on `image`, from a Scene
    /// tree image row, an Image Browser thumbnail, a frustum in the 3D view or a
    /// Colour Model row: the one path all four take.
    fn apply_image_menu_action(&mut self, image: ImageRef, action: ImageMenuAction) {
        match action {
            // Nothing is logged here for these two: each step logs its own
            // refusal to begin, and the frame the answer lands on logs the
            // outcome and drops the panels' caches for the node.
            ImageMenuAction::Resect => {
                let _ = self.state.start_resect_image(image);
            }
            ImageMenuAction::AddToTracks => {
                let _ = self.state.start_add_image_to_tracks(image);
            }
            // Look through the image, then take it in hand. Two steps rather
            // than one because the lock is only ever entered from camera view,
            // which is the whole of what it is.
            ImageMenuAction::MoveCamera => {
                if let Some(moved) = crate::camera_lock::exit_implicitly(self.viewer_3d, self.state)
                {
                    self.forget_recon(moved);
                }
                // The immediate entry rather than the animated one: the lock
                // is entered from camera view, and the animated entry does not
                // arrive there until its ease has finished.
                // An image that cannot be looked through is refused here, in
                // the look-through's words, before the lock is tried: the
                // lock would otherwise be tried on the camera view left as it
                // was, which is not the image asked for.
                if let Some(node) = crate::scene::node_by_id(&self.state.scene, image.recon) {
                    if let Err(why) = self.viewer_3d.jump_to_camera_view(image, node) {
                        self.state.action_log.fail(Kind::View, why);
                        return;
                    }
                }
                if let Err(message) = crate::camera_lock::enter(self.viewer_3d, self.state) {
                    self.state.action_log.fail(Kind::View, message);
                }
            }
            // A bulk edit that renumbers the images, applied as the sort is: a
            // camera held in hand on the node is ended first, and afterwards
            // camera view moves to its photograph's new index, or ends where
            // the photograph deleted was the one looked through.
            ImageMenuAction::Delete => {
                if let Some(moved) =
                    crate::camera_lock::exit_implicitly_for(self.viewer_3d, self.state, image.recon)
                {
                    self.forget_recon(moved);
                }
                match self.state.delete_image(image) {
                    Ok(()) => {
                        crate::camera_lock::follow_camera_view_image(self.viewer_3d, self.state)
                    }
                    Err(message) => self.state.action_log.fail(Kind::Edit, message),
                }
                // A bulk edit renumbers the image set, so the panels'
                // textures are keyed by indexes that now name other images.
                self.forget_recon(image.recon);
            }
        }
    }

    /// Frame `points` in the 3D viewport, if it has been laid out at least
    /// once (before that there is no aspect ratio to fit against).
    ///
    /// Shared by the two zoom-to-fit requests the Scene panel makes — a whole
    /// node, and the images of one camera — so that "the same framing" is
    /// literally the same call rather than two that have to be kept in step.
    ///
    /// `what` is the Action Log text, recorded only when the framing actually
    /// happened: before the viewport has been laid out once there is no aspect
    /// ratio to fit against, and nothing moved. While a camera is held for
    /// Move Camera nothing moves either (G4), and the log says why.
    fn zoom_to_fit(&mut self, ui: &egui::Ui, points: &crate::scene::FitPoints, what: String) {
        if let Some(aspect) = self.viewer_3d.panel_aspect() {
            let current_time = ui.input(|i| i.time);
            if self
                .viewer_3d
                .zoom_to_fit_points(points, aspect, current_time)
            {
                self.state.action_log.record(Kind::View, what);
            } else if self.viewer_3d.camera_lock.is_some() {
                self.state
                    .action_log
                    .fail(Kind::View, crate::viewer_3d::FIT_LOCK_REFUSAL);
            }
        }
    }

    /// Drop every panel-local cache entry belonging to `id`.
    ///
    /// `AppState::close_node` and the edits handle the shared caches and the
    /// selection; the renderer releases the GPU bundle from `retain_nodes` on
    /// the next frame. This is the third piece: the texture caches the panels
    /// own privately.
    fn forget_recon(&mut self, id: ReconId) {
        self.image_browser.forget_recon(id);
        self.image_detail.forget_recon(id);
        self.track_view.forget_recon(id);
        self.intrinsics_detail.forget_recon(id);
    }
}

/// Draw the overlay mode toolbar at the top of the image detail panel.
///
/// Two layers' controls in one wrapping row: the feature filters, which keep
/// their show-when-a-mode-is-active rule, and the intrinsics layer's checkbox
/// and gear, which are always shown because that layer composes with every
/// mode including `None`. In a panel narrower than the row the controls go on
/// as many rows as they need, so every one of them is drawn.
///
/// `edge_sides` are the side controls of the edge item focused on the node
/// shown, drawn after *Edge vertex annotations* as a group of their own; the
/// step a click on one asks for comes back, for the caller to make.
pub(crate) fn show_overlay_toolbar(
    ui: &mut egui::Ui,
    settings: &mut FeatureDisplaySettings,
    intrinsics: &mut IntrinsicsDisplaySettings,
    detail: &mut ImageDetail,
    camera: Option<(
        crate::image_detail::ImageIntrinsicsKey,
        &sfmtool_core::camera::CameraIntrinsics,
    )>,
    proposal: Option<&crate::camera_model_proposal::CameraModelProposal>,
    edge_sides: Option<&crate::image_detail::EdgeSidesControls>,
) -> Option<crate::bench::annotation::AnnotationStep> {
    // The row wraps, but a group of controls kept together (the size checkbox
    // and its two values, say) can still be wider than a very narrow panel —
    // and egui grows a `Ui`'s `max_rect` to include any widget that overflowed
    // it (`Placer::advance_after_rects`). Left to do that, the toolbar would
    // leave the `available_rect_before_wrap` that `ImageDetail::show` reads
    // below reporting a panel that reaches into the *neighbouring* dock cell:
    // the image would be laid out in the wrong rectangle, and — since that
    // same rect decides whether a gesture is addressed to this panel
    // (`platform::pointer_in_rect`) — a trackpad scroll over the panel next
    // door would pan the image. So the rows are drawn in a child `Ui`, and
    // only the width it was *offered*, with the height the rows took, is
    // allocated back. What overflows stays clipped by the `ScrollArea`
    // egui_dock wraps every tab body in.
    let offered = ui.available_rect_before_wrap();
    let mut row = ui.new_child(egui::UiBuilder::new().max_rect(offered));
    let step = show_overlay_toolbar_row(
        &mut row, settings, intrinsics, detail, camera, proposal, edge_sides,
    );
    let height = row.min_rect().height();
    ui.advance_cursor_after_rect(egui::Rect::from_min_size(
        offered.min,
        egui::vec2(offered.width(), height),
    ));
    step
}

/// The toolbar's checkbox that draws every stored edge in the image shown.
const SHOW_ALL_EDGES_LABEL: &str = "Show all edges";

/// The toolbar's checkbox that draws the arrows and ticks of the drawn edges.
const EDGE_VERTEX_ANNOTATIONS_LABEL: &str = "Edge vertex annotations";

/// The toolbar's own contents, so that the containment in
/// [`show_overlay_toolbar`] wraps a single call.
fn show_overlay_toolbar_row(
    ui: &mut egui::Ui,
    settings: &mut FeatureDisplaySettings,
    intrinsics: &mut IntrinsicsDisplaySettings,
    detail: &mut ImageDetail,
    camera: Option<(
        crate::image_detail::ImageIntrinsicsKey,
        &sfmtool_core::camera::CameraIntrinsics,
    )>,
    proposal: Option<&crate::camera_model_proposal::CameraModelProposal>,
    edge_sides: Option<&crate::image_detail::EdgeSidesControls>,
) -> Option<crate::bench::annotation::AnnotationStep> {
    let mut step = None;
    ui.horizontal_wrapped(|ui| {
        let row_width = ui.available_width();
        // A wrapping layout would otherwise break a checkbox's text across two
        // rows; a control moves to the next row whole instead.
        ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Extend);

        // Each dropdown is `labelled_by` the label before it, which names it
        // for a screen reader and in `get_widgets`, and is kept on its row.
        toolbar_group(ui, "overlay", |ui| {
            let label = ui.label("Overlay:");
            egui::ComboBox::from_id_salt("overlay_mode")
                .selected_text(settings.overlay_mode.label())
                .width(100.0)
                .show_ui(ui, |ui| {
                    for mode in OverlayMode::ALL {
                        ui.selectable_value(&mut settings.overlay_mode, mode, mode.label());
                    }
                })
                .response
                .labelled_by(label.id);
        });

        if settings.overlay_mode != OverlayMode::None {
            ui.separator();
            toolbar_group(ui, "max_features", |ui| {
                let label = ui.label("Max:");
                egui::ComboBox::from_id_salt("max_features")
                    .selected_text(match settings.max_features {
                        Some(n) => format!("{n}"),
                        None => "All".to_string(),
                    })
                    .width(60.0)
                    .show_ui(ui, |ui| {
                        for &preset in &[100usize, 500, 1000, 5000] {
                            ui.selectable_value(
                                &mut settings.max_features,
                                Some(preset),
                                format!("{preset}"),
                            );
                        }
                        ui.selectable_value(&mut settings.max_features, None, "All");
                    })
                    .response
                    .labelled_by(label.id);
            });

            ui.separator();
            toolbar_group(ui, "feature_size", |ui| {
                let mut has_size_filter =
                    settings.min_feature_size.is_some() || settings.max_feature_size.is_some();
                ui.checkbox(&mut has_size_filter, "Min/max size:");
                // The checkbox's text names the pair, so each box has a name of
                // its own that says which bound it is.
                let min = ui.add(
                    egui::DragValue::new(&mut settings.min_feature_size_value)
                        .range(0.0..=1000.0)
                        .speed(0.2)
                        .suffix("px"),
                );
                set_widget_name(&min, "minimum size (px)");
                let max = ui.add(
                    egui::DragValue::new(&mut settings.max_feature_size_value)
                        .range(0.5..=1000.0)
                        .speed(0.5)
                        .suffix("px"),
                );
                set_widget_name(&max, "maximum size (px)");
                if has_size_filter {
                    settings.min_feature_size = Some(settings.min_feature_size_value);
                    settings.max_feature_size = Some(settings.max_feature_size_value);
                } else {
                    settings.min_feature_size = None;
                    settings.max_feature_size = None;
                };
            });

            if settings.overlay_mode == OverlayMode::Features {
                ui.separator();
                ui.checkbox(&mut settings.tracked_only, "Tracked only");
            }
        }

        // Shown in every mode: the measurements and the edges are layers of
        // their own, as the intrinsics layer is, and compose with each.
        ui.separator();
        ui.checkbox(
            &mut settings.show_all_measurements,
            crate::viewer_3d::display::SHOW_ALL_MEASUREMENTS_LABEL,
        )
        .on_hover_text(
            "Draw every measurement with an endpoint in this image. Off, only the selected \
             measurement and the one being edited are drawn.",
        );
        ui.checkbox(&mut settings.show_all_edges, SHOW_ALL_EDGES_LABEL)
            .on_hover_text(
                "Draw every stored edge with a vertex in this image. Off, only the selected \
                 edge and the one being edited are drawn.",
            );
        ui.checkbox(
            &mut settings.show_edge_vertex_annotations,
            EDGE_VERTEX_ANNOTATIONS_LABEL,
        )
        .on_hover_text(
            "Draw, at each vertex of a drawn edge, an arrow along the edge's tangent and a \
             tick toward each side that has a surface. The edge being edited keeps its own \
             either way.",
        );
        if let Some(edge_sides) = edge_sides {
            ui.separator();
            step = toolbar_group_within(ui, "edge_sides", row_width, |ui| edge_sides.show(ui));
        }

        // The layer's own report, built here so that the popup's footer and the
        // on-image legend read one computation rather than two.
        let grid_cols = intrinsics.grid_cols;
        let (layer, change) = detail.popup_layers(camera, proposal, grid_cols);
        ui.separator();
        toolbar_group(ui, "intrinsics", |ui| {
            crate::image_detail::show_intrinsics_controls(
                ui,
                intrinsics,
                camera.map(|(_, camera)| camera),
                layer,
                change,
            );
        });
    });
    ui.separator();
    step
}

/// Draw `add_contents` left to right as one piece of the wrapping toolbar row,
/// so that it moves to the next row whole when it does not fit on this one.
///
/// egui decides whether to wrap from the size a widget asks for *before* it is
/// drawn, and a nested layout does not know its own width until its contents
/// are drawn. So the group asks for the width it measured on the last pass,
/// kept under `name` in egui's memory, and when that width changes it asks
/// egui to discard the pass, so that the next pass lays the row out with the
/// new width.
fn toolbar_group<R>(
    ui: &mut egui::Ui,
    name: &str,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    let id = toolbar_group_id(ui, name);
    let known = ui.data(|data| data.get_temp::<f32>(id));
    let desired = egui::vec2(known.unwrap_or(0.0), ui.spacing().interact_size.y);
    let group = ui.allocate_ui_with_layout(
        desired,
        egui::Layout::left_to_right(egui::Align::Center),
        add_contents,
    );
    let width = group.response.rect.width();
    if known.is_none_or(|known| (known - width).abs() > 0.5) {
        ui.data_mut(|data| data.insert_temp(id, width));
        ui.ctx()
            .request_discard("an Image Detail toolbar group changed width");
    }
    group.inner
}

/// [`toolbar_group`] where the group is no wider than `row_width`, and the
/// controls one by one in the wrapping row where it is, so that a panel
/// narrower than the group cuts none of them off. The first pass draws the
/// group, to measure it, and is discarded.
fn toolbar_group_within<R>(
    ui: &mut egui::Ui,
    name: &str,
    row_width: f32,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    let id = toolbar_group_id(ui, name);
    let known = ui.data(|data| data.get_temp::<f32>(id));
    if known.is_some_and(|width| width > row_width) {
        return add_contents(ui);
    }
    toolbar_group(ui, name, add_contents)
}

/// Where egui's memory keeps the width of the toolbar group `name`.
fn toolbar_group_id(ui: &egui::Ui, name: &str) -> egui::Id {
    ui.scope_id().with(("toolbar_group", name))
}

/// Return the image indices in the selected point's track, or empty if none.
///
/// Both this and [`compute_hover_track_images`] return indices **local to
/// `node`**: a track never spans reconstructions, so the ids the caller already
/// holds are enough context and every consumer (frustum colors, browser
/// borders) works in one recon's index space anyway.
pub(crate) fn compute_track_images(state: &AppState, node: &SceneNode) -> Vec<usize> {
    let Some(point_idx) = state.selected_point_in(node.id) else {
        return Vec::new();
    };
    // Through the overlay: a point this version deleted lights no frustums,
    // and one it added or modified lights the track it holds now.
    node.edited().track_image_indices(point_idx as u32)
}

/// Return the image indices in the hovered point's track, or empty if none.
pub(crate) fn compute_hover_track_images(state: &AppState, node: &SceneNode) -> Vec<usize> {
    let Some(point) = state.hovered_point else {
        return Vec::new();
    };
    // Suppress if same as selected point (selected track is already shown).
    if state.selected_point == Some(point) {
        return Vec::new();
    }
    let Some(point_idx) = point.index_in(node.id) else {
        return Vec::new();
    };
    // Through the overlay: a point this version deleted lights no frustums,
    // and one it added or modified lights the track it holds now.
    node.edited().track_image_indices(point_idx as u32)
}
