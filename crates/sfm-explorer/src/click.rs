// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The two clicks rule G1 of the interaction rules gives a selection target: a
//! click, which selects what it is on, and a Ctrl-click (⌘-click on macOS),
//! which clears the selection when it is on the item already selected
//! (`specs/gui/interaction-rules.md`); and the four clicks rule G12 gives a
//! row of a list with a multi-selection ([`RowClick`]).
//!
//! A panel reads which one a click was with [`Click::now`] on the frame the
//! click lands, and hands it to the `AppState::click_*` method for the kind
//! of item it is on, so the choice between selecting and clearing is made in
//! one place for every panel that shows that kind (G8).

use eframe::egui;

#[cfg(test)]
mod tests;

/// Which of G1's two clicks a click on a selection target was.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Click {
    /// A click: select the item. Every click that is not a Ctrl-click is
    /// this one, a Shift-click and an Alt-click among them. The 3D view's
    /// Alt-click is not one of G1's clicks: it sets the orbit target and
    /// selects nothing, whatever its kind (`apply_viewport_click`).
    #[default]
    Select,
    /// A Ctrl-click, Ctrl (⌘ on macOS) held with neither Shift nor Alt:
    /// clear the item's selection when it is the item already selected, and
    /// otherwise select it as a click does. The single-selection form of
    /// G12's Ctrl-click, which adds an item to a selection or takes it out.
    Toggle,
}

impl Click {
    /// The click `modifiers` make.
    ///
    /// egui's `command` is Ctrl on Windows and Linux and ⌘ on macOS, which is
    /// G12's "On macOS, Cmd stands for Ctrl".
    pub(crate) fn of(modifiers: egui::Modifiers) -> Self {
        if modifiers.command_only() {
            Self::Toggle
        } else {
            Self::Select
        }
    }

    /// The click the modifiers held in this frame make: read on the frame a
    /// click lands, since that is the frame its modifiers are the click's.
    pub(crate) fn now(ui: &egui::Ui) -> Self {
        ui.input(|i| Self::of(i.modifiers))
    }

    /// Whether this is the Ctrl-click.
    pub(crate) fn toggles(self) -> bool {
        self == Self::Toggle
    }
}

/// Which of G12's four clicks a click on a row of a list with a
/// multi-selection was.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowClick {
    /// A click: select the row alone and make it the anchor. Every click
    /// that is none of the other three is this one, an Alt-click among them.
    #[default]
    Select,
    /// A Ctrl-click, Ctrl (⌘ on macOS) held with neither Shift nor Alt: add
    /// the row to the selection, or take it out, and make it the anchor.
    Toggle,
    /// A Shift-click, Shift held with neither Ctrl nor Alt: select the rows
    /// from the anchor to the row, in the order the list shows, in place of
    /// the selection.
    Range,
    /// A Ctrl+Shift-click, Ctrl and Shift held without Alt: add the rows from
    /// the anchor to the row to the selection.
    AddRange,
}

impl RowClick {
    /// The click `modifiers` make on a row. egui's `command` is Ctrl on
    /// Windows and Linux and ⌘ on macOS, as in [`Click::of`].
    pub(crate) fn of(modifiers: egui::Modifiers) -> Self {
        if modifiers.alt {
            return Self::Select;
        }
        match (modifiers.command, modifiers.shift) {
            (false, false) => Self::Select,
            (true, false) => Self::Toggle,
            (false, true) => Self::Range,
            (true, true) => Self::AddRange,
        }
    }

    /// The click the modifiers held in this frame make on a row: read on the
    /// frame the click lands, as [`Click::now`] is.
    pub(crate) fn now(ui: &egui::Ui) -> Self {
        ui.input(|i| Self::of(i.modifiers))
    }
}

/// A click on a mark that stands for a row is the row's click or its
/// Ctrl-click (G12): G1's two clicks, read as the row's.
impl From<Click> for RowClick {
    fn from(click: Click) -> Self {
        match click {
            Click::Select => Self::Select,
            Click::Toggle => Self::Toggle,
        }
    }
}
