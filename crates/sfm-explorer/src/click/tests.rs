// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::{Click, RowClick};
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

/// G12's four clicks on a row: Ctrl alone toggles, Shift alone selects the
/// range, Ctrl+Shift adds it, and a plain click or any click with Alt selects
/// the row alone. A mark's two clicks are the row's click and Ctrl-click.
#[test]
fn a_row_reads_g12s_four_clicks() {
    for (modifiers, click) in [
        (Modifiers::NONE, RowClick::Select),
        (Modifiers::COMMAND, RowClick::Toggle),
        (Modifiers::SHIFT, RowClick::Range),
        (Modifiers::COMMAND | Modifiers::SHIFT, RowClick::AddRange),
        (Modifiers::ALT, RowClick::Select),
        (Modifiers::ALT | Modifiers::SHIFT, RowClick::Select),
        (Modifiers::ALT | Modifiers::COMMAND, RowClick::Select),
    ] {
        assert_eq!(RowClick::of(modifiers), click, "{modifiers:?}");
    }
    assert_eq!(RowClick::from(Click::Select), RowClick::Select);
    assert_eq!(RowClick::from(Click::Toggle), RowClick::Toggle);
}
