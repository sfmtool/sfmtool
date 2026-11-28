// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The two clicks rule G1 of the interaction rules gives a selection target: a
//! click, which selects what it is on, and a Ctrl-click (⌘-click on macOS),
//! which clears the selection when it is on the item already selected
//! (`specs/gui/interaction-rules.md`).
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
    /// this one, a Shift-click and an Alt-click among them.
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
