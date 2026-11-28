// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::Click;
use eframe::egui::Modifiers;

/// Ctrl alone (⌘ on macOS, which egui reports as `command`) is the
/// Ctrl-click; a plain click, Shift, Alt, and Ctrl with Shift or Alt are
/// clicks. Ctrl+Shift is Image Detail's Create Track Here and Ctrl+Alt is the
/// 3D view's Alt-click, so neither may be read as a Ctrl-click.
#[test]
fn only_ctrl_alone_is_the_ctrl_click() {
    assert_eq!(Click::of(Modifiers::COMMAND), Click::Toggle);
    assert!(Click::of(Modifiers::COMMAND).toggles());
    for modifiers in [
        Modifiers::NONE,
        Modifiers::SHIFT,
        Modifiers::ALT,
        Modifiers::COMMAND | Modifiers::SHIFT,
        Modifiers::COMMAND | Modifiers::ALT,
    ] {
        assert_eq!(Click::of(modifiers), Click::Select, "{modifiers:?}");
    }
}
