// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Input handling for the 3D viewer.
//!
//! Mouse drag, scroll/trackpad, platform gestures, keyboard shortcuts,
//! and click handling — all extracted from [`Viewer3D::show`].

use eframe::egui::{self, Rect};
use nalgebra::Vector3;

use super::{
    bench_track, CameraViewMode, Viewer3D, ViewportCamera, DRAG_ZOOM_SPEED, MOUSE_WHEEL_ZOOM_SPEED,
    TRACKPAD_ZOOM_SPEED,
};
use crate::bench::geometry;
use crate::platform::GestureEvent;
use crate::scene::{ImageRef, SceneNode};
use crate::state::AppState;

impl Viewer3D {
    /// Handles `,` / `.` -- stepping the **selected image** back and forward
    /// through the selected reconstruction's image set, wrapping at both
    /// ends.
    ///
    /// In camera view the viewport comes along, switching which camera it looks
    /// through; outside it only the selection moves and the viewport stays
    /// where the reviewer left it. Camera view is viewport state that outlives
    /// the 3D Viewer being on screen, so it follows the step whether or not
    /// that panel is drawn this frame -- the same rule a selection change from
    /// any other panel already obeys, and what keeps a hidden viewport from
    /// coming back looking at an image the selection left behind.
    ///
    /// Called from `app::menu::shortcuts` rather than from
    /// [`Viewer3D::show`]: the keys step a selection every panel shares, so a
    /// handler inside the viewport's tab body would go quiet exactly when
    /// another tab was in front of it. The caller gates it on egui's own
    /// keyboard arbitration, so `,` typed into a text field is a comma.
    ///
    /// Stepping stays inside the selected reconstruction: an image or camera
    /// view belonging to another node is not a position in this sequence, so it
    /// reads as "nothing selected" and stepping starts from the top.
    pub(crate) fn handle_image_step(&mut self, ui: &egui::Ui, state: &mut AppState) {
        let Some(recon_id) = state.selected_recon else {
            return;
        };
        let forward = ui.input(|i| {
            let back = i.key_pressed(egui::Key::Comma);
            let fwd = i.key_pressed(egui::Key::Period);
            // Both in one frame cancel out rather than picking a winner, as
            // they do for `[` / `]`.
            (fwd != back).then_some(fwd)
        });
        let Some(forward) = forward else {
            return;
        };
        let Some(node) = crate::scene::node_by_id(&state.scene, recon_id) else {
            return;
        };
        let n = node.recon().image_set.images.len();
        if n == 0 {
            return;
        }
        // The camera being looked through outranks the selection: in camera
        // view the sequence position is where the viewport is, or goes while
        // a step waits for its photograph, so a key held down steps on from
        // the last step rather than from the image still shown.
        let current = self
            .camera_view
            .as_ref()
            .map(CameraViewMode::target)
            .or(state.selected_image)
            .and_then(|image| image.index_in(recon_id));
        let index = match (current, forward) {
            (None, _) => 0,
            (Some(c), true) if c + 1 >= n => 0,
            (Some(c), true) => c + 1,
            (Some(0), false) => n - 1,
            (Some(c), false) => c - 1,
        };
        let image = ImageRef::new(recon_id, index);
        let refused = self.switch_camera_view(image, node).err();
        // After the node's borrow: the setter needs the state mutably, and it
        // is the setter rather than the field because it is what keeps the
        // selected camera in step.
        state.select_image(Some(image));
        if let Some(why) = refused {
            state.action_log.fail(crate::action_log::Kind::View, why);
        }
    }

    /// Handles `[` / `]` — stepping the **selected reconstruction** back and
    /// forward in tree order, the reconstruction analogue of
    /// [`Viewer3D::handle_image_step`].
    ///
    /// When an image is selected, stepping carries the selection to the
    /// **same-named image** in the new reconstruction if one exists — and, in
    /// camera view, the view follows it. Flipping `[` / `]` while looking
    /// through a camera is the core comparison move: same photo, two solves.
    /// With no same-named image the finer selection clears, per the invariant
    /// that all of it lives inside the selected reconstruction.
    ///
    /// **A solo travels with the step.** Solo and selection are otherwise
    /// independent — soloing does not select, selecting does not solo — but a
    /// solo left behind on the node you just stepped away from would leave the
    /// viewport showing a reconstruction no panel is talking about any more,
    /// and pressing `]` again would appear to do nothing at all. Soloed
    /// stepping is A/B comparison in its sharpest form: one reconstruction on
    /// screen at a time, the same photo, one keystroke apart.
    ///
    /// Called from `dock.rs` rather than from [`Viewer3D::show`]: stepping is
    /// the one viewport binding that needs the whole scene, not just the node
    /// being drawn.
    pub(crate) fn handle_recon_step(&mut self, ui: &egui::Ui, state: &mut AppState) {
        if state.scene.len() < 2 {
            return; // nothing to step to
        }
        let forward = ui.input(|i| {
            let back = i.key_pressed(egui::Key::OpenBracket);
            let fwd = i.key_pressed(egui::Key::CloseBracket);
            // Both in one frame cancel out rather than picking a winner.
            (fwd != back).then_some(fwd)
        });
        let Some(forward) = forward else {
            return;
        };

        let Some(current) = state.selected_recon else {
            return;
        };
        let Some(from) = state.scene.iter().position(|n| n.id == current) else {
            return;
        };
        let n = state.scene.len();
        let to = if forward {
            (from + 1) % n
        } else {
            (from + n - 1) % n
        };
        let new_id = state.scene[to].id;

        // Match by image *name*: the same photo solved twice is the same name
        // in two reconstructions, whatever index each solve gave it.
        let name = state
            .selected_image
            .filter(|i| i.recon == current)
            .and_then(|i| state.scene[from].recon().image_set.images.get(i.index()))
            .map(|image| image.name.clone());
        let carried = name.and_then(|name| {
            state.scene[to]
                .recon()
                .image_set
                .images
                .iter()
                .position(|image| image.name == name)
        });

        // Through the setter: it is what scopes every finer selection —
        // image, camera and point — to the node being stepped onto.
        state.select_recon(new_id);
        // An active solo follows the step (see the doc comment); no solo stays
        // no solo — stepping never starts one.
        if state.solo.is_some() {
            state.solo = Some(new_id);
        }
        // A 3D point has no cross-reconstruction identity, so it never carries.
        state.selected_point = None;
        let was_in_camera_view = self
            .camera_view
            .as_ref()
            .is_some_and(|cv| cv.target().recon == current);
        match carried {
            Some(index) => {
                let image = ImageRef::new(new_id, index);
                state.select_image(Some(image));
                if was_in_camera_view {
                    if let Err(why) = self.switch_camera_view(image, &state.scene[to]) {
                        state.action_log.fail(crate::action_log::Kind::View, why);
                    }
                }
            }
            None => {
                state.select_image(None);
                if was_in_camera_view {
                    self.leave_camera_view();
                }
            }
        }
    }

    /// Run the bench figure's handles for this frame: pick a drag up at the
    /// press, follow it, cancel it or finish it, set the cursor, and say whether
    /// the pointer's gesture is the bench's.
    ///
    /// Called before [`Viewer3D::handle_drag`] so the orbit, the pan and the
    /// zoom are suppressed from the **press** onward rather than from the moment
    /// egui would call the gesture a drag. The hit test is against the figure
    /// the last frame built, which is the figure on screen and so the one the
    /// person pressed on: the eye has not moved yet, and it will not move while
    /// the button is down over a handle.
    pub(super) fn update_bench_drag(
        &mut self,
        ui: &egui::Ui,
        response: &egui::Response,
        rect: Rect,
        bench: Option<&bench_track::BenchTrack<'_>>,
    ) -> bool {
        // A gesture that outlives the node it was editing, or the track it was
        // editing, is dropped: its handle names something that is not up. So is
        // one a background task caught, which is what "no handle takes a press"
        // means once a press has already happened.
        let live = bench.filter(|bench| !bench.busy);
        if live.is_none_or(|bench| self.bench_drag.is_some_and(|drag| drag.node != bench.node)) {
            self.bench_drag = None;
        }
        let Some(bench) = live else {
            return false;
        };
        let (Some(patch_frame), Some(figure)) = (
            bench_track::patch_frame_of(bench.track),
            self.bench_figure.as_ref(),
        ) else {
            self.bench_drag = None;
            return false;
        };
        // The node's similarity, which the figure went out through and a pointer
        // has to come back through: the core steps act in the reconstruction's
        // own coordinates and the figure is drawn in the world's.
        let Ok(into_recon) = bench.transform.inverse() else {
            self.bench_drag = None;
            return false;
        };
        // The two degenerate views, each refusing the handles that read its own
        // geometry: a plane seen edge-on and a normal seen end-on both turn a
        // pixel of pointer motion into an unbounded distance. They are
        // complementary, so between them some handle is always live; a refused
        // handle takes no press and shows no cursor, which is a refusal the
        // person can see in the figure.
        let eye = into_recon.apply_to_point(&self.camera.position());
        let plane_refused = geometry::plane_is_edge_on(patch_frame, eye);
        let normal_refused = geometry::normal_is_end_on(patch_frame, eye);
        // The arrowhead takes no refusal of its own, and needs none: its two
        // gestures are decided by the same cosine the two above are, at a third
        // bar, and each is well determined exactly where the other is not.
        let handles = bench_track::Handles::project(
            figure,
            &self.camera,
            rect,
            geometry::tilt_gesture(patch_frame, eye),
        );
        let takes_press = |handle: bench_track::Handle| !match handle {
            bench_track::Handle::Normal => normal_refused,
            bench_track::Handle::Arrowhead(_) => false,
            _ => plane_refused,
        };
        if self
            .bench_drag
            .is_some_and(|drag| !takes_press(drag.handle))
        {
            self.bench_drag = None;
        }

        let (pressed, down, pointer, modifiers) = ui.input(|i| {
            (
                i.pointer.primary_pressed(),
                i.pointer.primary_down(),
                i.pointer.interact_pos().or(i.pointer.hover_pos()),
                i.modifiers,
            )
        });
        // Only an unmodified primary press is tested: Alt, Ctrl and Shift drags
        // and the middle and secondary buttons are navigation's, and they stay
        // navigation's.
        let plain = !(modifiers.alt || modifiers.ctrl || modifiers.command || modifiers.shift)
            && !crate::platform::other_mouse_button_down();
        if self.bench_drag.is_none() && pressed && plain {
            let taken = pointer
                .filter(|_| response.contains_pointer())
                .and_then(|press| Some((press, handles.hit(press).filter(|h| takes_press(*h))?)))
                .and_then(|(press, handle)| {
                    let at = self.bench_ray_point(rect, patch_frame, &into_recon, press, handle)?;
                    Some(bench_track::Drag::new(bench.node, handle, at, press))
                });
            if let Some(drag) = taken {
                // An easing camera would otherwise move under the gesture, and
                // the drag is a statement about where the pointer is on the
                // figure as it stands.
                self.cancel_transition();
                self.bench_drag = Some(drag);
            }
        }
        if let Some((pos, handle)) = response
            .interact_pointer_pos()
            .or(pointer)
            .zip(self.bench_drag.map(|drag| drag.handle))
        {
            let at = self.bench_ray_point(rect, patch_frame, &into_recon, pos, handle);
            // Escape abandons the gesture. The drag is kept until the button
            // comes up so the viewport does not start orbiting halfway through.
            let cancelled = ui.input(|i| i.key_pressed(egui::Key::Escape));
            if let Some(drag) = &mut self.bench_drag {
                drag.follow(pos, at);
                drag.cancelled |= cancelled;
            }
        }
        // The button coming up ends it, whether or not egui ever called it a
        // drag: a press that never moved is a **click**, which on an
        // observation's circle selects that row and anywhere else does nothing.
        let mut ended = false;
        if !down {
            if let Some(drag) = self.bench_drag.take() {
                ended = true;
                self.bench_gesture = if drag.moved {
                    drag.edit(patch_frame).map(bench_track::BenchGesture::Edit)
                } else if let bench_track::Handle::Circle { observation } = drag.handle {
                    (!drag.cancelled).then_some(bench_track::BenchGesture::SelectRow(
                        observation,
                        crate::click::Click::Select,
                    ))
                } else {
                    None
                };
            }
        }

        let hovered = self.bench_drag.map(|drag| drag.handle).or_else(|| {
            ui.input(|i| i.pointer.hover_pos())
                .filter(|_| response.contains_pointer())
                .and_then(|pos| handles.hit(pos))
                .filter(|handle| takes_press(*handle))
        });
        if let Some(handle) = hovered {
            ui.ctx().set_cursor_icon(match self.bench_drag {
                Some(drag) if !drag.cancelled && drag.handle == bench_track::Handle::Dot => {
                    egui::CursorIcon::Grabbing
                }
                _ => handles.cursor(handle),
            });
        }
        // A Ctrl-click on an observation's circle is G12's Ctrl-click on its
        // Track View row. The Ctrl press is not taken above, since a Ctrl drag
        // zooms the view, so the click is read once egui calls it one, and the
        // frame it lands in is the figure's, so it picks nothing under it.
        let mut toggled = false;
        if self.bench_drag.is_none() && !ended && response.clicked() {
            let click = crate::click::Click::now(ui);
            let circle = response
                .interact_pointer_pos()
                .and_then(|pos| handles.hit(pos))
                .filter(|handle| click.toggles() && takes_press(*handle));
            if let Some(bench_track::Handle::Circle { observation }) = circle {
                self.bench_gesture = Some(bench_track::BenchGesture::SelectRow(observation, click));
                toggled = true;
            }
        }
        self.bench_drag.is_some() || ended || toggled
    }

    /// Where the pointer at `pos` meets `handle`'s own geometry, in the
    /// reconstruction's own coordinates.
    ///
    /// The viewport's own ray, taken back through the node's similarity: the
    /// figure is drawn in the world and the steps act in the reconstruction. A
    /// similarity preserves angles, so the degenerate-view tests read the same
    /// on either side of it.
    ///
    /// **The handle decides what the ray is met with**, because that is what
    /// the gesture is about: the three plane handles name a point of the
    /// patch frame's plane, the normal's segment a point of the line the normal
    /// runs along, and the arrowhead a point of whichever plane the gesture it
    /// took at the press reads.
    fn bench_ray_point(
        &self,
        rect: Rect,
        patch_frame: &sfmtool_core::patch::cloud::OrientedPatch,
        into_recon: &sfmtool_core::Se3Transform,
        pos: egui::Pos2,
        handle: bench_track::Handle,
    ) -> Option<nalgebra::Point3<f64>> {
        let (origin, direction) = self.camera.ray_through(pos, rect);
        let origin = into_recon.apply_to_point(&origin);
        let direction = into_recon.rotation.to_rotation_matrix() * direction;
        match handle {
            bench_track::Handle::Normal => {
                geometry::normal_line_point(patch_frame, origin, direction)
            }
            bench_track::Handle::Arrowhead(tilt) => {
                geometry::tilt_point(patch_frame, tilt, origin, direction)
            }
            _ => geometry::plane_point(patch_frame, origin, direction),
        }
    }

    /// Handles mouse drag interactions (orbit, pan, zoom, nodal pan).
    ///
    /// `owns_pointer` is the one thing that stops it: a stroke of the eraser
    /// brush deletes points and a gesture that began on one of the bench
    /// figure's handles is an edit of the track, and the pointer can only mean
    /// one thing.
    ///
    /// With the eraser brush on, Alt + left drag orbits in free view as it
    /// does in camera view, since the brush has taken the unmodified left drag
    /// that orbits in Navigate.
    pub(super) fn handle_drag(
        &mut self,
        ui: &egui::Ui,
        response: &egui::Response,
        rect: Rect,
        fly_keys_held: bool,
        owns_pointer: bool,
    ) {
        if owns_pointer {
            return;
        }
        // A press that has moved less than egui's click threshold may still be
        // a click, and a right-click is the menu (G3), so motion counts as a
        // drag only once egui has ruled the click out, as `dragged()` does.
        let any_button_dragging = ui.input(|i| {
            let pointer = &i.pointer;
            pointer.is_moving()
                && pointer.any_down()
                && !pointer.could_any_button_be_click()
                && response.hovered()
        });

        // Read button state from the platform layer (Windows subclass proc) since
        // EnableMouseInPointer(true) makes egui report all buttons as Primary.
        // Middle-drag = pan, right-drag = zoom, left-drag = modifier-dependent.
        #[cfg(target_os = "windows")]
        let (middle_down, secondary_down) = {
            let state = crate::platform::windows::mouse_button_state();
            (
                state & crate::platform::windows::BUTTON_MIDDLE != 0,
                state & crate::platform::windows::BUTTON_RIGHT != 0,
            )
        };
        #[cfg(not(target_os = "windows"))]
        let (middle_down, secondary_down) = (false, false);

        if any_button_dragging || response.dragged() {
            // Cancel any in-progress target transition when user starts navigating
            self.cancel_transition();
            let delta = if !self.view_dragging {
                // The first frame of the drag: the motion since the press,
                // which the click threshold held back.
                ui.input(
                    |i| match (i.pointer.press_origin(), i.pointer.latest_pos()) {
                        (Some(origin), Some(latest)) => latest - origin,
                        _ => i.pointer.delta(),
                    },
                )
            } else if response.dragged() {
                response.drag_delta()
            } else {
                ui.input(|i| i.pointer.delta())
            };
            self.view_dragging = true;
            // Lock fly-mode nodal pan when drag starts with fly keys held
            if !self.fly_drag_locked && fly_keys_held {
                self.fly_drag_locked = true;
            }
            let modifiers = ui.input(|i| i.modifiers);
            if self.fly_drag_locked {
                // Fly mode: all drags become nodal pan (mouse-look) — keeps camera view
                self.camera.nodal_pan(delta.x as f64, delta.y as f64);
            } else if middle_down {
                // Middle-drag = pan — exits camera view
                self.leave_camera_view();
                self.camera.pan(
                    -delta.x as f64,
                    delta.y as f64,
                    rect.width() as f64,
                    rect.height() as f64,
                );
            } else if secondary_down {
                // Right-drag = zoom (Alt+right = target push/pull)
                if modifiers.alt {
                    // Target push/pull — keeps camera view
                    self.camera
                        .target_push_pull(delta.y as f64 * DRAG_ZOOM_SPEED);
                } else if self.camera_view.is_some() {
                    // Zoom FOV — keeps camera view
                    self.camera.zoom_fov(delta.y as f64 * DRAG_ZOOM_SPEED);
                } else {
                    // Zoom — exits camera view
                    self.leave_camera_view();
                    self.camera.zoom(delta.y as f64 * DRAG_ZOOM_SPEED);
                }
            } else if modifiers.alt && modifiers.shift {
                // Alt+Shift+drag = pan — exits camera view
                self.leave_camera_view();
                self.camera.pan(
                    -delta.x as f64,
                    delta.y as f64,
                    rect.width() as f64,
                    rect.height() as f64,
                );
            } else if modifiers.alt {
                if self.camera_view.is_some() || self.tool == super::brush::Tool::EraserBrush {
                    // Alt+drag in camera view, or with the brush on, = orbit —
                    // exits camera view
                    self.leave_camera_view();
                    self.camera.orbit(delta.x as f64, delta.y as f64);
                } else {
                    // Alt+drag = nodal pan (free-look) — keeps camera view
                    self.camera.nodal_pan(delta.x as f64, delta.y as f64);
                }
            } else if modifiers.ctrl || modifiers.command {
                if self.camera_view.is_some() {
                    // Ctrl+drag in camera view = zoom FOV — keeps camera view
                    self.camera.zoom_fov(delta.y as f64 * DRAG_ZOOM_SPEED);
                } else {
                    // Ctrl+drag = zoom (vertical motion) — exits camera view
                    self.leave_camera_view();
                    self.camera.zoom(delta.y as f64 * DRAG_ZOOM_SPEED);
                }
            } else if modifiers.shift {
                // Shift+drag = pan — exits camera view
                self.leave_camera_view();
                self.camera.pan(
                    -delta.x as f64,
                    delta.y as f64,
                    rect.width() as f64,
                    rect.height() as f64,
                );
            } else if self.camera_view.is_some() {
                // Unmodified drag in camera view = nodal pan (free-look) — keeps camera view
                self.camera.nodal_pan(delta.x as f64, delta.y as f64);
            } else {
                // Left-drag = orbit — exits camera view
                self.leave_camera_view();
                self.camera.orbit(delta.x as f64, delta.y as f64);
            }
        } else {
            // No drag in progress — release fly drag lock
            self.fly_drag_locked = false;
            self.view_dragging = false;
        }
    }

    /// Handles scroll events (trackpad scroll and mouse wheel).
    pub(super) fn handle_scroll(
        &mut self,
        rect: Rect,
        scroll_input: &crate::platform::ScrollInput,
        fly_keys_held: bool,
    ) {
        // Cancel target transition on any scroll/gesture input
        if scroll_input.has_trackpad_scroll() || scroll_input.has_mouse_wheel() {
            self.cancel_transition();
        }
        if scroll_input.has_trackpad_scroll() {
            let delta = scroll_input.delta;
            let mods = scroll_input.modifiers;
            if fly_keys_held {
                // Fly mode: two-finger drag becomes nodal pan — keeps camera view
                self.camera.nodal_pan(-delta.x as f64, delta.y as f64);
            } else if mods.alt && (mods.ctrl || mods.command) {
                // Target push/pull — keeps camera view
                self.camera
                    .target_push_pull(delta.y as f64 * TRACKPAD_ZOOM_SPEED);
            } else if mods.alt && mods.shift {
                // Pan — exits camera view
                self.leave_camera_view();
                self.camera.pan(
                    delta.x as f64,
                    -delta.y as f64,
                    rect.width() as f64,
                    rect.height() as f64,
                );
            } else if mods.alt {
                if self.camera_view.is_some() {
                    // Alt+scroll in camera view = orbit — exits camera view
                    self.leave_camera_view();
                    self.camera.orbit(-delta.x as f64, delta.y as f64);
                } else {
                    // Nodal pan (free-look) — keeps camera view
                    self.camera.nodal_pan(-delta.x as f64, delta.y as f64);
                }
            } else if mods.ctrl || mods.command {
                if self.camera_view.is_some() {
                    // Zoom FOV — keeps camera view
                    self.camera.zoom_fov(delta.y as f64 * TRACKPAD_ZOOM_SPEED);
                } else {
                    // Zoom — exits camera view
                    self.leave_camera_view();
                    self.camera.zoom(delta.y as f64 * TRACKPAD_ZOOM_SPEED);
                }
            } else if mods.shift {
                // Pan — exits camera view
                self.leave_camera_view();
                self.camera.pan(
                    delta.x as f64,
                    -delta.y as f64,
                    rect.width() as f64,
                    rect.height() as f64,
                );
            } else if self.camera_view.is_some() {
                // Unmodified scroll in camera view = nodal pan (free-look) — keeps camera view
                self.camera.nodal_pan(-delta.x as f64, delta.y as f64);
            } else {
                // Orbit — exits camera view
                self.leave_camera_view();
                self.camera.orbit(-delta.x as f64, delta.y as f64);
            }
        } else if scroll_input.has_mouse_wheel() {
            let delta = scroll_input.delta;
            let mods = scroll_input.modifiers;
            if mods.alt {
                // Target push/pull — keeps camera view
                self.camera
                    .target_push_pull(delta.y as f64 * MOUSE_WHEEL_ZOOM_SPEED);
            } else if self.camera_view.is_some() {
                // Zoom FOV — keeps camera view
                self.camera
                    .zoom_fov(delta.y as f64 * MOUSE_WHEEL_ZOOM_SPEED);
            } else {
                // Zoom — exits camera view
                self.leave_camera_view();
                self.camera.zoom(delta.y as f64 * MOUSE_WHEEL_ZOOM_SPEED);
            }
        }
    }

    /// Handles pinch-to-zoom gesture. A Ctrl+scroll is not a pinch here: it
    /// zooms through [`Self::handle_scroll`] (see
    /// [`crate::platform::pinch_zoom_delta`]).
    pub(super) fn handle_pinch(&mut self, ui: &egui::Ui, pointer_over: bool) {
        let zoom_delta = if pointer_over {
            crate::platform::pinch_zoom_delta(ui.ctx())
        } else {
            1.0
        };
        if zoom_delta != 1.0 {
            if self.alt_held {
                // Alt+pinch = target push/pull — keeps camera view
                self.camera
                    .target_push_pull((zoom_delta - 1.0) as f64 * 1.0);
            } else if self.camera_view.is_some() {
                // Pinch zoom FOV — keeps camera view
                self.camera.zoom_fov((zoom_delta - 1.0) as f64 * 1.0);
            } else {
                // Pinch zoom — exits camera view
                self.leave_camera_view();
                log::debug!("Pinch zoom_delta: {:.4}", zoom_delta);
                // zoom_delta > 1 means zoom in (pinch spread), < 1 means zoom out (pinch together)
                self.camera.zoom((zoom_delta - 1.0) as f64 * 1.0);
            }
        }
    }

    /// Handles platform-specific precision touchpad gestures.
    pub(super) fn handle_gestures(
        &mut self,
        ui: &egui::Ui,
        gesture_events: &[GestureEvent],
        rect: Rect,
        fly_keys_held: bool,
    ) {
        for event in gesture_events {
            // Force repaint while gestures are pouring in
            ui.ctx().request_repaint();
            // Cancel target transition on any gesture input
            self.cancel_transition();

            match event {
                GestureEvent::Pan { dx, dy } => {
                    let modifiers = ui.input(|i| i.modifiers);
                    if fly_keys_held {
                        // Fly mode: touchpad pan becomes nodal pan — keeps camera view
                        self.camera.nodal_pan(-*dx, *dy);
                    } else if modifiers.alt && (modifiers.ctrl || modifiers.command) {
                        // Target push/pull — keeps camera view
                        self.camera.target_push_pull(*dy * DRAG_ZOOM_SPEED);
                    } else if modifiers.alt && modifiers.shift {
                        // Pan — exits camera view
                        self.leave_camera_view();
                        self.camera
                            .pan(*dx, *dy, rect.width() as f64, rect.height() as f64);
                    } else if modifiers.alt {
                        if self.camera_view.is_some() {
                            // Alt+gesture in camera view = orbit — exits camera view
                            self.leave_camera_view();
                            self.camera.orbit(-*dx, *dy);
                        } else {
                            // Nodal pan (free-look) — keeps camera view
                            self.camera.nodal_pan(-*dx, *dy);
                        }
                    } else if modifiers.shift {
                        // Pan — exits camera view
                        self.leave_camera_view();
                        self.camera
                            .pan(*dx, *dy, rect.width() as f64, rect.height() as f64);
                    } else if modifiers.ctrl || modifiers.command {
                        if self.camera_view.is_some() {
                            // Zoom FOV — keeps camera view
                            self.camera.zoom_fov(*dy * DRAG_ZOOM_SPEED);
                        } else {
                            // Zoom — exits camera view
                            self.leave_camera_view();
                            self.camera.zoom(*dy * DRAG_ZOOM_SPEED);
                        }
                    } else if self.camera_view.is_some() {
                        // Unmodified gesture in camera view = nodal pan (free-look) — keeps camera view
                        self.camera.nodal_pan(-*dx, *dy);
                    } else {
                        // Orbit — exits camera view
                        self.leave_camera_view();
                        self.camera.orbit(-*dx, *dy);
                    }
                }
                GestureEvent::Zoom { scale } => {
                    let modifiers = ui.input(|i| i.modifiers);
                    if modifiers.alt {
                        // Target push/pull — keeps camera view
                        self.camera.target_push_pull((*scale - 1.0) * 35.0);
                    } else if self.camera_view.is_some() {
                        // Zoom FOV — keeps camera view
                        self.camera.zoom_fov((*scale - 1.0) * 35.0);
                    } else {
                        // Zoom — exits camera view
                        self.leave_camera_view();
                        self.camera.zoom((*scale - 1.0) * 35.0);
                    }
                }
            }
        }
    }

    /// Handles WASD fly navigation (continuous movement while keys held).
    pub(super) fn handle_fly_keys(
        &mut self,
        ui: &egui::Ui,
        fly_keys_held: bool,
        log: &mut crate::action_log::ActionLog,
    ) {
        if !fly_keys_held {
            return;
        }

        let dt = ui.input(|i| i.stable_dt) as f64;
        let speed = self.camera.camera.target_distance * dt;
        let sprint = if ui.input(|i| i.modifiers.shift) {
            3.0
        } else {
            1.0
        };

        // WASD/RF movement — moves camera center, exits camera view
        self.cancel_transition();
        let mut fwd = 0.0;
        let mut right = 0.0;
        let mut up = 0.0;
        ui.input(|i| {
            if i.key_down(egui::Key::W) {
                fwd += 1.0;
            }
            if i.key_down(egui::Key::S) {
                fwd -= 1.0;
            }
            if i.key_down(egui::Key::D) {
                right += 1.0;
            }
            if i.key_down(egui::Key::A) {
                right -= 1.0;
            }
            if i.key_down(egui::Key::R) {
                up += 1.0;
            }
            if i.key_down(egui::Key::F) {
                up -= 1.0;
            }
        });
        if fwd != 0.0 || right != 0.0 || up != 0.0 {
            self.leave_camera_view();
            self.camera.fly_move(
                fwd * speed * sprint,
                right * speed * sprint,
                up * speed * sprint,
            );
        }

        // QE tilt — orientation only, keeps camera view. Rolling the view asks
        // for a view that is not level, so it turns Maintain Z-up off rather
        // than being turned back.
        let tilt_speed = std::f64::consts::FRAC_PI_2 * dt * sprint;
        let (left, right) = ui.input(|i| (i.key_down(egui::Key::Q), i.key_down(egui::Key::E)));
        if (left || right) && self.maintain_z_up {
            self.maintain_z_up = false;
            super::display::Field::MaintainZUp.record(log, super::display::FieldValue::Flag(false));
        }
        if left {
            self.camera.tilt(-tilt_speed);
        }
        if right {
            self.camera.tilt(tilt_speed);
        }

        ui.ctx().request_repaint(); // continuous animation while flying
    }

    /// Handles the viewport's own keyboard shortcuts: Z (zoom-to-fit / camera
    /// view) and Home (level horizon / view reset).
    ///
    /// `,` / `.` are not here: they step the image selection wherever the
    /// window is pointed, so they are handled at the app level by
    /// [`Viewer3D::handle_image_step`].
    pub(super) fn handle_keyboard(
        &mut self,
        ui: &egui::Ui,
        rect: Rect,
        node: &SceneNode,
        selected_image: Option<ImageRef>,
        log: &mut crate::action_log::ActionLog,
    ) {
        use crate::action_log::Kind;

        let recon_id = node.id;
        ui.input(|i| {
            let current_time = i.time;
            if i.key_pressed(egui::Key::Z) {
                if let Some(image) = selected_image.filter(|s| s.recon == recon_id) {
                    // Z with frustum selected = view through camera. A camera
                    // in hand is refused rather than looked through again:
                    // another image's `Z` has already ended the lock by now
                    // (`camera_lock::exit_implicitly_on_look_through_key`), so
                    // one still held is the image's own.
                    if self.camera_lock.is_some() {
                        log.fail(Kind::View, super::LOOK_LOCK_REFUSAL);
                    } else {
                        self.enter_camera_view(image, node, current_time, log);
                    }
                } else {
                    // Z with no selection = zoom to fit, on where the node is
                    // drawn rather than on its native coordinates.
                    let aspect = rect.width() as f64 / rect.height() as f64;
                    let points = crate::scene::FitPoints::of(node);
                    if self.zoom_to_fit_points(&points, aspect, current_time) {
                        log.record(Kind::View, format!("Framed {}", node.label));
                    } else if self.camera_lock.is_some() {
                        log.fail(Kind::View, super::FIT_LOCK_REFUSAL);
                    }
                }
            }
            if i.key_pressed(egui::Key::Home) {
                // Both forms of Home move the viewport away from the camera by
                // a *reset* rather than by a hand, so neither is a move anybody
                // asked for while a camera is in hand.
                if self.camera_lock.is_some() {
                    log.fail(
                        Kind::View,
                        "Home is refused while a camera is being moved; \
                         M or Enter commits, Esc cancels.",
                    );
                    return;
                }
                self.leave_camera_view();
                if i.modifiers.shift {
                    // Shift+Home = full view reset
                    self.camera = ViewportCamera::default();
                    self.view_initialized = false;
                    log.record(Kind::View, "Reset the view");
                } else {
                    log.record(Kind::View, "Levelled the horizon");
                    // Home = level horizon: reset world_up to Z-up,
                    // re-orient camera to align with new up without moving
                    self.camera.world_up = Vector3::z();
                    let forward = self.camera.camera.forward();
                    self.camera.set_orientation_from_forward(forward);
                }
            }
        });
    }

    /// Handles click events (depth/entity pick requests).
    pub(super) fn handle_click(&mut self, ui: &egui::Ui, response: &egui::Response, rect: Rect) {
        if response.clicked() {
            if let Some(pos) = response.interact_pointer_pos() {
                let ppp = ui.ctx().pixels_per_point();
                self.pending_click = Some(super::texture_pixel(pos, rect, ppp));
                self.pending_click_is_alt = self.alt_held;
                self.pending_click_is_double = response.double_clicked();
                self.pending_click_kind = crate::click::Click::now(ui);
                self.pick_ppp = ppp;
                self.pick_rect = rect;
            }
        }
    }
}
