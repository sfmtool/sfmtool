// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! View manipulation for the image detail panel: drag-pan, right-drag zoom,
//! mouse-wheel / trackpad scroll, pinch-to-zoom, the double-click zoom and the
//! `Z` view reset, and Windows DirectManipulation gesture events.

use super::ImageDetail;
use crate::platform::{self, GestureEvent, ScrollInput};

/// One double-click's worth of zoom: half a power of two, so two of them
/// double the magnification and the steps land on the round zooms a reader
/// thinks in.
const DOUBLE_CLICK_ZOOM: f32 = std::f32::consts::SQRT_2;

/// Drag zoom speed: maps pixel delta to zoom factor.
const DRAG_ZOOM_SPEED: f32 = 0.005;
/// Mouse wheel zoom speed: maps line delta to zoom factor.
const MOUSE_WHEEL_ZOOM_SPEED: f32 = 0.15;
/// Trackpad scroll zoom speed (for Ctrl+scroll zoom).
const TRACKPAD_ZOOM_SPEED: f32 = 0.01;

impl ImageDetail {
    /// Process all view-manipulation input for the current frame, mutating
    /// `pan`/`zoom`.
    ///
    /// `double_click_taken` says a double-click this frame already meant
    /// something else -- Edit on Bench on the feature under it -- so the zoom
    /// below leaves it alone. Decided by the caller, which is the only place
    /// that has both the gesture and the overlay.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn handle_input(
        &mut self,
        ui: &egui::Ui,
        interact_response: &egui::Response,
        panel_rect: egui::Rect,
        panel_center: egui::Pos2,
        panel_size: egui::Vec2,
        display_size: egui::Vec2,
        scroll_input: &ScrollInput,
        gesture_events: &[GestureEvent],
        bench_dragging: bool,
        double_click_taken: bool,
    ) {
        let pointer_over = platform::pointer_in_rect(ui.ctx(), panel_rect);

        // Double-click off a feature: one step in, about the cursor. Anchored
        // where every other zoom here is anchored, so the pixel under the
        // pointer stays under it, and clamped by the same limits.
        if interact_response.double_clicked() && !double_click_taken {
            let cursor_rel = ui
                .input(|i| i.pointer.hover_pos())
                .map(|p| p - panel_center)
                .unwrap_or(egui::Vec2::ZERO);
            self.zoom_at(DOUBLE_CLICK_ZOOM, cursor_rel);
            self.clamp_pan(display_size, panel_size);
        }

        // Z key to reset view (when panel is hovered), unless a text input or
        // number box has the keyboard, which keeps the letter.
        if pointer_over && !ui.ctx().egui_wants_keyboard_input() {
            let z_pressed = ui.input(|i| i.key_pressed(egui::Key::Z));
            if z_pressed {
                self.reset_view();
            }
        }

        // Drag to pan
        // On Windows, EnableMouseInPointer makes all buttons report as Primary.
        // Use platform-specific button state to distinguish middle/right.
        #[cfg(target_os = "windows")]
        let (_middle_down, secondary_down) = {
            let state = crate::platform::windows::mouse_button_state();
            (
                state & crate::platform::windows::BUTTON_MIDDLE != 0,
                state & crate::platform::windows::BUTTON_RIGHT != 0,
            )
        };
        #[cfg(not(target_os = "windows"))]
        let (_middle_down, secondary_down) = (false, false);

        // Motion counts as a drag only once egui has ruled a click out, as
        // `dragged()` does, so a right-click that moves a little opens the
        // menu (G3) and leaves the zoom alone.
        let any_button_dragging = ui.input(|i| {
            let pointer = &i.pointer;
            pointer.is_moving()
                && pointer.any_down()
                && !pointer.could_any_button_be_click()
                && interact_response.hovered()
        });
        // A drag that has hold of a bench handle is an edit of the track, and
        // the pointer means one thing at a time: the photograph stays put for
        // the whole gesture, cancelled or not, until the button comes up.
        if (any_button_dragging || interact_response.dragged()) && !bench_dragging {
            let delta = if !self.view_dragging {
                // The first frame of the drag: the motion since the press,
                // which the click threshold held back.
                ui.input(
                    |i| match (i.pointer.press_origin(), i.pointer.latest_pos()) {
                        (Some(origin), Some(latest)) => latest - origin,
                        _ => i.pointer.delta(),
                    },
                )
            } else if interact_response.dragged() {
                interact_response.drag_delta()
            } else {
                ui.input(|i| i.pointer.delta())
            };
            self.view_dragging = true;
            if secondary_down {
                // Right-drag vertical = zoom
                let cursor_rel = ui
                    .input(|i| i.pointer.hover_pos())
                    .map(|p| p - panel_center)
                    .unwrap_or(egui::Vec2::ZERO);
                let zoom_factor = 1.0 + delta.y * DRAG_ZOOM_SPEED;
                self.zoom_at(zoom_factor, cursor_rel);
            } else {
                // Left-drag, middle-drag, shift+drag = pan
                self.pan += delta;
            }
            self.clamp_pan(display_size, panel_size);
        } else if !ui.input(|i| i.pointer.any_down()) {
            self.view_dragging = false;
        }

        // Scroll wheel / trackpad scroll
        if pointer_over {
            if scroll_input.has_trackpad_scroll() {
                let delta = scroll_input.delta;
                let mods = scroll_input.modifiers;
                if mods.ctrl || mods.command {
                    // Ctrl+scroll = zoom toward cursor
                    let cursor_rel = ui
                        .input(|i| i.pointer.hover_pos())
                        .map(|p| p - panel_center)
                        .unwrap_or(egui::Vec2::ZERO);
                    let zoom_factor = 1.0 + delta.y * TRACKPAD_ZOOM_SPEED;
                    self.zoom_at(zoom_factor, cursor_rel);
                } else {
                    // Trackpad two-finger scroll = pan. The photograph moves
                    // the way egui's delta says the content moves, on both
                    // axes, as it does under the DirectManipulation pan below:
                    // that pan's `dx` is egui's x negated
                    // (`platform::gesture_scroll_events`), so `-= dx` there is
                    // `+= delta.x` here.
                    self.pan.x += delta.x;
                    self.pan.y += delta.y;
                }
                self.clamp_pan(display_size, panel_size);
            } else if scroll_input.has_mouse_wheel() {
                // Mouse wheel = zoom toward cursor
                let cursor_rel = ui
                    .input(|i| i.pointer.hover_pos())
                    .map(|p| p - panel_center)
                    .unwrap_or(egui::Vec2::ZERO);
                let zoom_factor = 1.0 + scroll_input.delta.y * MOUSE_WHEEL_ZOOM_SPEED;
                self.zoom_at(zoom_factor, cursor_rel);
                self.clamp_pan(display_size, panel_size);
            }
        }

        // Pinch-to-zoom (trackpad pinch) — only when pointer over panel. A
        // Ctrl+scroll has zoomed above already, so it is not read again as a
        // pinch here (`platform::pinch_zoom_delta`).
        let zoom_delta = if pointer_over {
            platform::pinch_zoom_delta(ui.ctx())
        } else {
            1.0
        };
        if zoom_delta != 1.0 {
            let cursor_rel = ui
                .input(|i| i.pointer.hover_pos())
                .map(|p| p - panel_center)
                .unwrap_or(egui::Vec2::ZERO);
            self.zoom_at(zoom_delta, cursor_rel);
            self.clamp_pan(display_size, panel_size);
        }

        // DirectManipulation gesture events (Windows precision touchpad)
        let gesture_events = if pointer_over { gesture_events } else { &[] };
        for event in gesture_events {
            ui.ctx().request_repaint();
            match event {
                GestureEvent::Pan { dx, dy } => {
                    let modifiers = ui.input(|i| i.modifiers);
                    if modifiers.ctrl || modifiers.command {
                        // Ctrl+pan = zoom
                        let cursor_rel = ui
                            .input(|i| i.pointer.hover_pos())
                            .map(|p| p - panel_center)
                            .unwrap_or(egui::Vec2::ZERO);
                        let zoom_factor = 1.0 + (*dy as f32) * DRAG_ZOOM_SPEED;
                        self.zoom_at(zoom_factor, cursor_rel);
                    } else {
                        // DM pan = scroll the viewport (push convention, opposite of grab).
                        // Sign convention matches 3D viewer shift+DM → camera.pan(dx, dy):
                        // camera moves by (dx, dy), content moves opposite.
                        self.pan.x -= *dx as f32;
                        self.pan.y += *dy as f32;
                    }
                    self.clamp_pan(display_size, panel_size);
                }
                GestureEvent::Zoom { scale } => {
                    let cursor_rel = ui
                        .input(|i| i.pointer.hover_pos())
                        .map(|p| p - panel_center)
                        .unwrap_or(egui::Vec2::ZERO);
                    self.zoom_at(*scale as f32, cursor_rel);
                    self.clamp_pan(display_size, panel_size);
                }
            }
        }
    }
}
