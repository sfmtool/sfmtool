// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The style the viewer's egui context starts with: egui's default, except
//! that no scroll area rubber-bands.
//!
//! egui rubber-bands a scroll area dragged or coasting past its end: the
//! content follows with resistance and springs back when let go. It does so
//! for a drag-to-scroll, which a scroll area allows by default once egui has
//! seen a touch screen, and for a trackpad wheel. On Windows the viewer's left
//! mouse button reaches egui as a touch contact (see `context_menu.rs`), so
//! with the rubber band on, a left drag on the content of any scroll area
//! would stretch it past its end. With it off, a scroll area stops at its
//! ends, and an offset a panel sets past the end of the content is clamped to
//! it on the same frame rather than springing back over the next ones, which
//! the Track Table's rows rely on when it scales their offset to a new row
//! height.
//!
//! See `specs/gui/architecture.md` § "Style".

#[cfg(test)]
mod tests;

/// Give `ctx` the viewer's style, in both its dark and its light theme.
/// Called once, when the viewer's egui context is made.
pub(crate) fn install(ctx: &egui::Context) {
    ctx.all_styles_mut(|style| style.spacing.scroll.kinetic.rubber_band = false);
}
