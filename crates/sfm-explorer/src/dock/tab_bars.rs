// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Scrolling a raised panel's tab into view in its tab bar. See
//! `specs/gui/panel-layout.md` § "The raised panel's tab".
//!
//! `egui_dock` scrolls the tab bar of a node too narrow for its tabs, by
//! `LeafNode::scroll`, and only a wheel or a drag of the bar's scroll bar moves
//! it: setting the active tab does not. It does show each tab it draws to
//! `TabViewer::on_tab_button`, with the tab's rectangle and the part of it
//! inside the bar, which is what the bar has to be scrolled by.

use egui_dock::DockState;

use super::Tab;

/// The tabs in front in their nodes, and which of them have come to the front
/// since their bars were last drawn.
#[derive(Debug, Default)]
pub(crate) struct TabBars {
    /// The front tab of each node, as of the last frame.
    fronts: Vec<Tab>,
    /// The tabs to scroll into view once their bars have been drawn.
    raised: Vec<Tab>,
    /// For each tab this frame drew past an end of its bar, what to add to
    /// the bar's scroll to bring it in.
    outside: Vec<(Tab, f32)>,
}

impl TabBars {
    /// Scroll the tab of `tab` into view when its bar is next drawn, whether
    /// or not it was in front already.
    pub(crate) fn raise(&mut self, tab: Tab) {
        self.raised.push(tab);
    }

    /// The dock was replaced by another, whose bars start unscrolled: bring
    /// every front tab into view.
    pub(crate) fn forget(&mut self) {
        self.fronts.clear();
    }

    /// Note where the bar being drawn has `tab`.
    pub(super) fn note(&mut self, tab: Tab, response: &egui::Response) {
        // `interact_rect` is the tab cut off at the bar's ends, and where all
        // of the tab is past one, that end is still the edge it is cut at.
        let (tab_x, seen) = (response.rect.x_range(), response.interact_rect.x_range());
        let scroll_by = if tab_x.min < seen.min {
            seen.min - tab_x.min
        } else {
            seen.max - tab_x.max
        };
        if scroll_by != 0.0 {
            self.outside.push((tab, scroll_by));
        }
    }

    /// After `dock` was drawn: scroll the bars of the raised tabs, and note
    /// the tabs that came to the front in this frame by any other route (a
    /// click, a drag, the close of the tab before them, a loaded layout) for
    /// the next, when their bars are drawn as they then are.
    pub(crate) fn after_dock(&mut self, dock: &mut DockState<Tab>, ctx: &egui::Context) {
        let raised = std::mem::take(&mut self.raised);
        let outside = std::mem::take(&mut self.outside);
        let mut fronts = Vec::new();
        for (_, leaf) in dock.iter_leaves_mut() {
            let Some(&front) = leaf.tabs.get(leaf.active.0) else {
                continue;
            };
            fronts.push(front);
            if !self.fronts.contains(&front) {
                self.raised.push(front);
                ctx.request_repaint();
            }
            let by = outside.iter().find(|(tab, _)| *tab == front);
            if let Some((_, by)) = by.filter(|_| raised.contains(&front)) {
                leaf.scroll += by;
                ctx.request_repaint();
            }
        }
        self.fronts = fronts;
    }
}
