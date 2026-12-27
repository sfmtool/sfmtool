// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Colour Model row: the one row for the colour model every
//! reconstruction holds, with how much of it is calibrated. Its panel is
//! [`crate::colour_model_panel`].

use super::menus::show_colour_model_entries;
use super::*;

/// The key of the row in [`row_id`].
pub(super) const ROW: &str = "colour_model";

/// The row's name, which is its panel's.
const NAME: &str = "Colour Model";

/// `Colour Model   48 of 48 images · leftover 0.21 stops`, directly under the
/// Camera Intrinsics group.
///
/// A row rather than a group, since its images are the Camera Images rows and
/// its cameras the Camera Intrinsics rows already, and with no eye, since it
/// draws nothing in the viewport. A click selects the reconstruction, which
/// the Colour Model panel follows, a double-click also raises that panel, and
/// the menu holds the reconstruction row's colour model entries.
///
/// Its whole width is the target, and its texts are not interactive, for the
/// reason [`index_files_row`] gives. The target is named by the row's name and
/// its fullest status, so that its name is the same at every panel width.
pub(super) fn show_colour_model_row(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    ui.horizontal(|ui| {
        ui.set_height(ROW_HEIGHT);
        let rect = ui.available_rect_before_wrap();
        let row = ui.interact(rect, row_id(node.id, ROW), egui::Sense::click());
        // The groups' triangle and eye columns, both blank, so the name sits
        // on the same x as theirs. The triangle has no space after it
        // (`CollapsingState::show_header`).
        ui.add_space(ui.spacing().indent);
        ui.add_space(TOGGLE_WIDTH + ui.spacing().item_spacing.x);
        ui.add(egui::Label::new(NAME).selectable(false));
        let small = egui::TextStyle::Small.resolve(ui.style());
        // Up to the panel's edge: a longer row above widens the tree past it.
        let left = ui.available_rect_before_wrap().left();
        let room = ui.available_width().min(ui.clip_rect().right() - left);
        let (fullest, shorter) = statuses(node);
        let fullest_width = ui
            .painter()
            .layout_no_wrap(fullest.clone(), small, egui::Color32::WHITE)
            .size()
            .x;
        // The shortest is drawn whether or not it fits, as the reconstruction
        // row's point count and the Index Files row's status are.
        let status = match &shorter {
            Some(shorter) if fullest_width > room => shorter,
            _ => &fullest,
        };
        let mut text = egui::RichText::new(status).small();
        if calibrated(node) == 0 {
            text = text.weak();
        }
        ui.add(egui::Label::new(text).selectable(false));
        row.widget_info(|| {
            egui::WidgetInfo::labeled(egui::Role::Button, true, format!("{NAME} {fullest}"))
        });
        let row = out.hit(row_id(node.id, ROW), row).on_hover_text(format!(
            "{}\n\nDouble-click to show it in the {NAME} panel.",
            crate::state::edits::colour_model_state(node)
        ));
        if row.clicked() {
            out.response.select_recon = Some(node.id);
            out.response.click = Click::now(ui);
        }
        // A Ctrl double-click is two Ctrl-clicks, which raise nothing (G1).
        if row.double_clicked() && !Click::now(ui).toggles() {
            out.response.open_colour_model = Some(node.id);
        }
        // Closing is left to `ui.close()` on the entries that act, so a greyed
        // entry clicked to read its reason keeps the menu up.
        crate::context_menu::on_secondary_click(&row)
            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
            .show(|ui| show_colour_model_entries(ui, node, out));
    });
}

/// How many of the node's images are calibrated.
fn calibrated(node: &SceneNode) -> usize {
    let model = node.recon().image_set.colour_model_in_step();
    let images = model.model().images();
    images.iter().filter(|record| record.calibrated).count()
}

/// What the row says of the model: how many images are calibrated and the
/// largest of the three channels' held-out leftovers, then, where there is a
/// leftover, the same without it, for a panel too narrow for both.
fn statuses(node: &SceneNode) -> (String, Option<String>) {
    let calibrated = calibrated(node);
    if calibrated == 0 {
        return ("not calibrated".to_string(), None);
    }
    let model = node.recon().image_set.colour_model_in_step();
    let total = model.model().images().len();
    let count = format!(
        "{calibrated} of {total} {}",
        if total == 1 { "image" } else { "images" }
    );
    let leftover = model.calibration().map(|record| {
        record
            .held_out_leftover_stops_rgb
            .into_iter()
            .fold(0.0, f32::max)
    });
    match leftover {
        Some(leftover) => (
            format!("{count} \u{b7} leftover {leftover:.2} stops"),
            Some(count),
        ),
        None => (count, None),
    }
}
