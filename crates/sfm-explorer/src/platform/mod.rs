// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Platform-specific gesture handling, and on macOS the application menu's
//! Quit item and the Dock icon.
//!
//! Provides cross-platform abstractions for precision touchpad gestures.

#[cfg(target_os = "macos")]
pub(crate) mod macos;
#[cfg(target_os = "windows")]
pub(crate) mod windows;

/// Cross-platform gesture event.
///
/// These events represent high-level gestures detected from precision touchpad
/// input, providing pixel-level deltas for smooth viewport navigation.
#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub(crate) enum GestureEvent {
    /// Pan/scroll gesture with pixel deltas.
    ///
    /// Positive dx means panning right, positive dy means panning up.
    Pan { dx: f64, dy: f64 },

    /// Pinch zoom gesture.
    ///
    /// Scale > 1.0 means zoom in (fingers spreading apart),
    /// scale < 1.0 means zoom out (fingers pinching together).
    Zoom { scale: f64 },
}

/// Turn this frame's DirectManipulation pan gestures into egui scroll events.
///
/// DM claims precision-touchpad contacts for the whole window (`SetContact` on
/// `DM_POINTERHITTEST`, in the `windows` submodule), so Windows never synthesises a
/// `WM_MOUSEWHEEL` for a two-finger scroll and egui's own `egui::ScrollArea`s
/// — the scene graph tree and its inner lists, the camera intrinsics panel,
/// Track View, the Action Log's list and the Background panel's
/// phase table — receive nothing at all. Feeding the pan back in as a
/// `Point`-unit `MouseWheel` event is what makes them scroll, and it is the
/// only thing that does: a panel with no gesture handling of its own is
/// scrolled on Windows entirely by this. The two that follow their own tail
/// ([`crate::action_log`], [`crate::background::panel`]) are held to that here
/// as well, since a pan that did not reach them would also never release the
/// tail. The panels that
/// read [`GestureEvent`]s themselves do not double-handle it: they take their
/// wheel input through [`ScrollInput`], which suppresses `Point` scroll for
/// exactly the frames DM was active.
///
/// A pan with Ctrl (or Cmd) held is dropped. Those frames are already claimed
/// as a zoom gesture by the panels that handle DM, and egui reads a Ctrl+wheel
/// as a request to zoom the whole UI — the two together would zoom twice over.
pub(crate) fn gesture_scroll_events(
    gestures: &[GestureEvent],
    modifiers: egui::Modifiers,
) -> Vec<egui::Event> {
    if modifiers.ctrl || modifiers.command {
        return Vec::new();
    }
    gestures
        .iter()
        .filter_map(|event| match *event {
            // `dy` already carries egui's own sign (positive = the content
            // moves down), which `Event::MouseWheel` documents for `delta`, so
            // it crosses unscaled and unflipped. `dx` does not: DM reports a
            // horizontal pan opposite to the way egui reads a wheel's X, which
            // is why the image strip adds `dx` to its scroll offset where it
            // subtracts a wheel's `delta.x` from it (`image_browser.rs`).
            // Negating here is what puts the two on the same convention.
            GestureEvent::Pan { dx, dy } => Some(egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(-dx as f32, dy as f32),
                // `Move` is what egui asks for when the phase is unknown. DM
                // reports no touch down/up around the gesture, and claiming
                // `Start`/`End` here would reset egui's scroll smoothing
                // partway through one.
                phase: egui::TouchPhase::Move,
                // DM delivers the fingers' pan and its own inertia after they
                // lift as the same `Pan`, so neither `Trackpad` nor `Momentum`
                // can be told apart here. `Unknown` is also what `egui_winit`
                // gives a Windows touchpad's wheel messages, and it keeps
                // egui's trackpad-only rubber-banding off.
                source: egui::MouseWheelSource::Unknown,
                modifiers,
            }),
            // Pinch stays with the panels that zoom their own content; no
            // scroll area has anything to do with it.
            GestureEvent::Zoom { .. } => None,
        })
        .collect()
}

/// Accumulated scroll-wheel input for one frame.
///
/// Built once per frame in the main UI loop and shared across all panels,
/// so that each panel applies the same DirectManipulation-aware suppression
/// without duplicating event-reading logic.
pub(crate) struct ScrollInput {
    /// Total scroll delta accumulated from all `MouseWheel` events this frame.
    pub(crate) delta: egui::Vec2,
    /// Unit type of the scroll events.
    /// `Point` = trackpad two-finger scroll, `Line` = discrete mouse wheel.
    pub(crate) unit: egui::MouseWheelUnit,
    /// Modifiers held during the scroll events.
    pub(crate) modifiers: egui::Modifiers,
    /// Whether DirectManipulation is actively providing gesture data this frame.
    /// When true, trackpad-style scroll events are suppressed to avoid
    /// double-handling (DM gesture events provide higher-quality input).
    dm_active: bool,
}

impl Default for ScrollInput {
    fn default() -> Self {
        Self {
            delta: egui::Vec2::ZERO,
            unit: egui::MouseWheelUnit::Line,
            modifiers: egui::Modifiers::default(),
            dm_active: false,
        }
    }
}

impl ScrollInput {
    /// Accumulate scroll events from the egui context for this frame.
    ///
    /// `dm_active` should be true when the DirectManipulation gesture handler
    /// is operational and produced gesture events this frame.
    pub(crate) fn from_ctx(ctx: &egui::Context, dm_active: bool) -> Self {
        let mut delta = egui::Vec2::ZERO;
        let mut unit = egui::MouseWheelUnit::Line;
        let mut modifiers = egui::Modifiers::default();

        ctx.input(|i| {
            for event in &i.events {
                if let egui::Event::MouseWheel {
                    unit: u,
                    delta: d,
                    modifiers: m,
                    ..
                } = event
                {
                    delta += *d;
                    unit = *u;
                    modifiers = *m;
                }
            }
        });

        Self {
            delta,
            unit,
            modifiers,
            dm_active,
        }
    }

    /// Whether trackpad-style scroll navigation should be used.
    ///
    /// Returns true when scroll events came from a trackpad (`Point` units)
    /// and DirectManipulation is NOT actively handling gestures. When DM is
    /// active, its gesture events provide higher-quality input and trackpad
    /// scroll would be double-handling.
    pub(crate) fn has_trackpad_scroll(&self) -> bool {
        matches!(self.unit, egui::MouseWheelUnit::Point)
            && !self.dm_active
            && self.delta != egui::Vec2::ZERO
    }

    /// Whether discrete mouse-wheel scroll should be used.
    pub(crate) fn has_mouse_wheel(&self) -> bool {
        !matches!(self.unit, egui::MouseWheelUnit::Point) && self.delta != egui::Vec2::ZERO
    }
}

/// This frame's pinch, as a zoom factor: a two-finger pinch on a touch screen
/// (egui's multi-touch), or a trackpad pinch the platform reports as
/// `egui::Event::Zoom`. 1 when there is none.
///
/// `InputState::zoom_delta` is not this: egui also turns a Ctrl+scroll into a
/// zoom factor there, spread over the frames after the wheel event as its
/// scroll smoothing is. The panels that zoom on a pinch already zoom on that
/// scroll through [`ScrollInput`], so reading `zoom_delta` as a pinch zoomed a
/// Ctrl+wheel notch twice, about a fifth again on top of the notch's own step.
pub(crate) fn pinch_zoom_delta(ctx: &egui::Context) -> f32 {
    ctx.input(|i| match i.multi_touch() {
        Some(touch) => touch.zoom_delta,
        None => i
            .events
            .iter()
            .map(|event| match event {
                egui::Event::Zoom(factor) => *factor,
                _ => 1.0,
            })
            .product(),
    })
}

/// Check if the platform's tracked pointer position is within the given egui rect.
///
/// This uses the pointer position tracked directly from WM_POINTER messages,
/// which remains valid even when egui's hover state goes stale (e.g. after a
/// double-click with no subsequent mouse movement). Falls back to egui's
/// `latest_pos` on non-Windows platforms.
pub(crate) fn pointer_in_rect(ctx: &egui::Context, rect: egui::Rect) -> bool {
    #[cfg(test)]
    if let Some(pos) = TEST_POINTER_POS.with(|p| p.get()) {
        return rect.contains(pos);
    }
    #[cfg(target_os = "windows")]
    {
        let (px, py) = windows::pointer_client_pos();
        let ppp = ctx.pixels_per_point();
        let logical_pos = egui::pos2(px as f32 / ppp, py as f32 / ppp);
        rect.contains(logical_pos)
    }
    #[cfg(not(target_os = "windows"))]
    {
        ctx.input(|i| i.pointer.latest_pos())
            .is_some_and(|p| rect.contains(p))
    }
}

/// Put the tracked pointer where a synthetic pointer move put egui's: `pos` in
/// window points, `window_px` the same place in the window's physical pixels.
///
/// The MCP input tools move the pointer with egui events alone, which on
/// Windows leaves [`pointer_in_rect`] reading wherever the real cursor last
/// was, so a scroll aimed at the 3D viewport would be ignored by it, and a
/// scroll aimed at a list could be taken by the viewport under the real
/// cursor. Writing the move here as well is what a real mouse move does: the
/// window procedure writes the same position from `WM_POINTER*`, and the next
/// real mouse message overwrites this one. On Linux and macOS
/// `pointer_in_rect` already reads egui's pointer, so there is nothing to do.
/// Under `cfg(test)` it places the thread's test pointer instead, so headless
/// tests see the move without sharing the window's statics.
#[cfg_attr(not(feature = "mcp"), allow(dead_code))]
pub(crate) fn move_tracked_pointer(pos: egui::Pos2, window_px: [f32; 2]) {
    #[cfg(test)]
    {
        let _ = window_px;
        set_test_pointer_pos(Some(pos));
    }
    #[cfg(all(not(test), target_os = "windows"))]
    {
        let _ = pos;
        windows::set_pointer_client_pos(window_px[0].round() as i32, window_px[1].round() as i32);
    }
    #[cfg(all(not(test), not(target_os = "windows")))]
    {
        let _ = (pos, window_px);
    }
}

/// Whether a mouse button other than the primary one is down.
///
/// Windows routes every button through `WM_POINTER*` and reports them all as
/// egui's Primary (`EnableMouseInPointer`), so egui alone cannot say which
/// button a press was. The two bench layers have to know, because a secondary
/// press is a panel's right-drag and its context menu and a middle press is its
/// pan, and none of those is a handle being grabbed. Elsewhere there is nothing
/// to disambiguate.
pub(crate) fn other_mouse_button_down() -> bool {
    #[cfg(test)]
    if TEST_OTHER_BUTTON_DOWN.with(|down| down.get()) {
        return true;
    }
    #[cfg(target_os = "windows")]
    {
        windows::mouse_button_state() & (windows::BUTTON_MIDDLE | windows::BUTTON_RIGHT) != 0
    }
    #[cfg(not(target_os = "windows"))]
    {
        false
    }
}

/// Whether the middle and the secondary mouse buttons are down, in that order:
/// what a panel's drag reads to tell its pan and its zoom from a left drag.
///
/// On Windows it is the button state the window's `WM_POINTER*` messages
/// carry (`windows::mouse_button_state`). Elsewhere winit hands egui the real
/// button of every press and release, so egui's pointer state says which
/// buttons are down.
pub(crate) fn middle_and_secondary_down(ctx: &egui::Context) -> (bool, bool) {
    #[cfg(target_os = "windows")]
    {
        let _ = ctx;
        let state = windows::mouse_button_state();
        (
            state & windows::BUTTON_MIDDLE != 0,
            state & windows::BUTTON_RIGHT != 0,
        )
    }
    #[cfg(not(target_os = "windows"))]
    {
        ctx.input(|i| (i.pointer.middle_down(), i.pointer.secondary_down()))
    }
}

// Test-only override of the platform pointer position, in logical points.
// On Windows the real source is a pair of statics fed by the window's pointer
// messages, which no amount of synthesized egui input will move; making the
// override thread-local instead keeps parallel tests from clobbering each
// other's pointer, which shared statics would not.
#[cfg(test)]
thread_local! {
    static TEST_POINTER_POS: std::cell::Cell<Option<egui::Pos2>> =
        const { std::cell::Cell::new(None) };
}

// Test-only override of `other_mouse_button_down`, thread-local for the
// reason the pointer's is: a headless test stands for a Windows window whose
// right or middle button is down, which no synthesized egui input can say.
#[cfg(test)]
thread_local! {
    static TEST_OTHER_BUTTON_DOWN: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Test-only: say that a button other than the primary one is down, as the
/// Windows button state would, for the current thread.
#[cfg(test)]
pub(crate) fn set_test_other_button_down(down: bool) {
    TEST_OTHER_BUTTON_DOWN.with(|d| d.set(down));
}

/// Test-only: place the platform's tracked pointer at `pos` (logical points),
/// or clear the override with `None`, for the current thread.
#[cfg(test)]
pub(crate) fn set_test_pointer_pos(pos: Option<egui::Pos2>) {
    TEST_POINTER_POS.with(|p| p.set(pos));
}

/// Trait for platform-specific gesture handlers.
///
/// Implementations should process raw pointer/touch input and produce
/// high-level gesture events that can be polled each frame.
///
/// Note: This trait does not require `Send` because gesture handlers typically
/// wrap platform-specific COM objects that must be accessed from the UI thread.
#[allow(dead_code)]
pub(crate) trait GestureHandler {
    /// Poll all pending gesture events.
    ///
    /// Returns a vector of events that have occurred since the last poll.
    /// Events are returned in chronological order.
    fn poll_events(&self) -> Vec<GestureEvent>;
}

#[cfg(test)]
mod tests;
