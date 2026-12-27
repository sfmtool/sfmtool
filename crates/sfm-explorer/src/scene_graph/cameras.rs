// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Scene Graph's camera and image rows: the two groups under a
//! reconstruction that list what it was shot with and what it was shot from.
//!
//! `Camera Intrinsics` lists the models — one row per camera, with the
//! parameters that fit on a line and the rest in a tooltip. `Camera Images`
//! lists the photographs, virtualized because a reconstruction can carry
//! thousands of them. Each image row opens the image menu of
//! [`crate::image_menu`], the one the Image Browser strip opens on a thumbnail.

use eframe::egui;
use sfmtool_core::camera::RollingShutterScanlines;
use sfmtool_core::reconstruction::PerImageAdjustments;
use sfmtool_core::CameraIntrinsics;

use crate::action_log::{visibility_text, Layer};
use crate::click::Click;
use crate::scene::{CameraRef, ImageRef, SceneNode};

use super::widgets::eye_toggle;
use super::{row_id, NodeContext, TreeOutput, LIST_MAX_HEIGHT, ROW_HEIGHT, TOGGLE_WIDTH};

#[cfg(test)]
mod tests;

/// Camera count up to which the Camera Intrinsics group opens by itself.
///
/// A typical reconstruction has one camera and a rig has two or three: for
/// those the list *is* the answer, and hiding it behind a triangle costs a
/// click for nothing. Beyond a handful — a per-image-intrinsics solve can
/// produce hundreds — it behaves like the image list and stays out of the way.
const INTRINSICS_AUTO_EXPAND_MAX: usize = 4;

/// `[▸] Camera Intrinsics (2)`, expanding to one row per intrinsics record.
///
/// **No eye.** Every other group row's eye drives a visibility flag on the
/// node, and intrinsics have no geometry of their own to hide; the column is
/// left blank rather than filled with a disabled glyph that would answer
/// nothing, and the label indents to match the groups above and below it.
///
/// Placed above Camera Images because it is the coarser of the two: an image
/// row denotes one posed view, a camera row denotes the whole set of them that
/// share a lens.
pub(super) fn show_camera_intrinsics_group(
    ui: &mut egui::Ui,
    node: &SceneNode,
    ctx: &NodeContext,
    out: &mut TreeOutput,
) {
    let count = node.recon().image_set.cameras.len();
    let state = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        row_id(node.id, "intrinsics"),
        count <= INTRINSICS_AUTO_EXPAND_MAX,
    );
    let header = state.show_header(ui, |ui| {
        ui.set_height(ROW_HEIGHT);
        // The blank eye column, *allocated* rather than skipped: an eye is a
        // widget, so only allocating the same box keeps this label on the same
        // x as the ones that have one.
        ui.allocate_exact_size(egui::vec2(TOGGLE_WIDTH, ROW_HEIGHT), egui::Sense::hover());
        ui.label(format!("Camera Intrinsics ({count})"));
    });
    header.body(|ui| show_camera_rows(ui, node, ctx, out));
}

/// The per-camera rows: `#0  OPENCV_FISHEYE  480×480  f 129.1/129.3  24 images`.
///
/// Laid out plainly rather than virtualized — the count is bounded by the
/// number of *distinct* intrinsics, which is small even in the pathological
/// per-image case — but capped at [`LIST_MAX_HEIGHT`] behind a scroll area like
/// the image list, so that pathological case cannot bury the node below it
/// either.
fn show_camera_rows(ui: &mut egui::Ui, node: &SceneNode, ctx: &NodeContext, out: &mut TreeOutput) {
    let cameras = &node.recon().image_set.cameras;
    if cameras.is_empty() {
        ui.weak("No cameras");
        return;
    }
    // One pass over the images rather than one per row: the rows want a count
    // each, and the image list is the long one.
    let mut uses = vec![0usize; cameras.len()];
    for image in &node.recon().image_set.images {
        if let Some(count) = uses.get_mut(image.camera_index as usize) {
            *count += 1;
        }
    }

    egui::ScrollArea::vertical()
        .id_salt(row_id(node.id, "intrinsics_list"))
        .max_height(LIST_MAX_HEIGHT)
        // Shrink vertically: two cameras should take two rows, not the 220px
        // box the image list always fills.
        .auto_shrink([false, true])
        .show(ui, |ui| {
            for (index, camera) in cameras.iter().enumerate() {
                let reference = CameraRef::new(node.id, index);
                let selected = ctx.selected_camera == Some(reference);
                let varies = node.recon().image_set.camera_per_image_adjustments(index);
                let mut text =
                    egui::RichText::new(camera_row_text(index, camera, uses[index], varies));
                if uses[index] == 0 && !selected {
                    // A camera no image references is legal in a `.sfmr` and
                    // worth seeing rather than hiding — but it describes
                    // nothing that is on screen, so it reads weak.
                    text = text.weak();
                }
                // Salted like the image rows, so a row's identity is its camera
                // index rather than its position in whatever slice is drawn.
                let row = ui
                    .push_id(index, |ui| ui.add(egui::Button::selectable(selected, text)))
                    .inner
                    .on_hover_ui(|ui| camera_tooltip(ui, camera, varies));
                let row = out.hit(row_id(node.id, &format!("intrinsics_{index}")), row);
                if row.clicked() {
                    out.response.select_camera = Some(reference);
                    out.response.click = Click::now(ui);
                }
                if row.double_clicked() && !Click::now(ui).toggles() {
                    out.response.zoom_to_camera = Some(reference);
                }
                // The row's menu, with its one entry: a camera model proposal
                // on this camera. `close_behavior` as on the image rows, so a
                // greyed entry clicked to read its reason keeps the menu up.
                crate::context_menu::on_secondary_click(&row)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show(|ui| {
                        let refusal = crate::camera_model_proposal::open_refusal(
                            node,
                            index,
                            out.busy_refusal(node.id),
                            out.proposal,
                        );
                        let entry = ui
                            .add_enabled(
                                refusal.is_none(),
                                egui::Button::new(super::menus::SWITCH_CAMERA_MODEL),
                            )
                            .on_disabled_hover_text(refusal.unwrap_or_default())
                            .on_hover_text(
                                "Fit this camera to another camera model, or refit its spline, \
                                 in the Camera Intrinsics panel, and compare the two before \
                                 applying.",
                            );
                        let key = format!("switch_camera_model_{index}");
                        if out.hit(row_id(node.id, &key), entry).clicked() {
                            out.response.switch_camera_model = Some(reference);
                            ui.close();
                        }
                    });
                // No hover channel, deliberately: cross-panel hover is a
                // two-field protocol with an ownership rule per panel, and a
                // third field threaded through every panel would buy a preview
                // of a selection that is one click away.
            }
        });
}

/// `#0  OPENCV_FISHEYE  480×480  f 129.1/129.3  24 images` — one intrinsics
/// record on one line, with a `β` on a model whose parameterization is not yet
/// frozen, and after the image count the tag naming what the camera varies per
/// image ([`per_image_tag`]).
fn camera_row_text(
    index: usize,
    camera: &CameraIntrinsics,
    uses: usize,
    varies: PerImageAdjustments,
) -> String {
    let beta = if camera.model.beta_note().is_some() {
        " β"
    } else {
        ""
    };
    let images = if uses == 1 {
        "1 image".to_string()
    } else {
        format!("{uses} images")
    };
    let tag = per_image_tag(varies)
        .map(|tag| format!("  {tag}"))
        .unwrap_or_default();
    format!(
        "#{index}  {}{beta}  {}×{}  {}  {images}{tag}",
        camera.model.model_name(),
        camera.width,
        camera.height,
        focal_text(camera),
    )
}

/// `per image: f, pp, radial, shutter`: the parameters the camera varies per
/// image, abbreviated, in the order the `.sfmr` file lists them, or `None` for
/// a camera that varies none, whose row is unchanged. The tooltip names them
/// in full ([`per_image_names`]).
fn per_image_tag(varies: PerImageAdjustments) -> Option<String> {
    let short: Vec<&str> = [
        (varies.focal, "f"),
        (varies.principal_point, "pp"),
        (varies.radial_bspline, "radial"),
        (varies.rolling_shutter, "shutter"),
    ]
    .into_iter()
    .filter_map(|(on, name)| on.then_some(name))
    .collect();
    (!short.is_empty()).then(|| format!("per image: {}", short.join(", ")))
}

/// `Varies per image: focal, principal point, radial correction,
/// rolling-shutter rates (read on columns)`, the tooltip's line for the tag,
/// or `None` for a camera that varies nothing.
fn per_image_names(varies: PerImageAdjustments) -> Option<String> {
    let rates = match varies.rolling_shutter_scanlines {
        Some(RollingShutterScanlines::Rows) => "rolling-shutter rates (read on rows)",
        Some(RollingShutterScanlines::Columns) => "rolling-shutter rates (read on columns)",
        None => "rolling-shutter rates (scanlines not known)",
    };
    let names: Vec<&str> = [
        (varies.focal, "focal"),
        (varies.principal_point, "principal point"),
        (varies.radial_bspline, "radial correction"),
        (varies.rolling_shutter, rates),
    ]
    .into_iter()
    .filter_map(|(on, name)| on.then_some(name))
    .collect();
    (!names.is_empty()).then(|| format!("Varies per image: {}", names.join(", ")))
}

/// `f 129.1`, or `f 129.1/129.3` when the model carries two focal lengths and
/// they differ.
///
/// One decimal, because the row is a summary — the exact values are in the
/// hover tooltip one pointer-rest away.
fn focal_text(camera: &CameraIntrinsics) -> String {
    let (fx, fy) = camera.focal_lengths();
    if fx == fy {
        format!("f {fx:.1}")
    } else {
        format!("f {fx:.1}/{fy:.1}")
    }
}

/// The hover tooltip: the model's whole parameter list, in the order
/// [`sfmtool_core::CameraModel::parameter_names`] declares.
///
/// That order is the point — it is the one `sfm inspect` prints, so the tree
/// and the CLI can be read side by side rather than diffed against a
/// `BTreeMap`'s lexicographic order, which separates related terms and puts
/// `bspline_c10` before `bspline_c2`.
///
/// The parameters the camera varies per image follow the table, named in
/// full. A beta model's note lands here too, under a separator, rather than on
/// the `β` itself: egui hangs a tooltip off a whole widget, and the row is one
/// button — so a sub-span of its label has nowhere of its own to put one.
fn camera_tooltip(ui: &mut egui::Ui, camera: &CameraIntrinsics, varies: PerImageAdjustments) {
    ui.label(format!(
        "{} · {}×{}",
        camera.model.model_name(),
        camera.width,
        camera.height
    ));
    let parameters = camera.parameters();
    let width = parameters
        .iter()
        .map(|(name, _)| name.chars().count())
        .max()
        .unwrap_or(0);
    let mut table = String::new();
    for (name, value) in &parameters {
        table.push_str(&format!("{name:<width$}  {value:>14.6}\n"));
    }
    if parameters.is_empty() {
        ui.label(crate::intrinsics_detail::NO_PARAMETERS);
    } else {
        ui.label(egui::RichText::new(table.trim_end()).monospace());
    }
    if let Some(names) = per_image_names(varies) {
        ui.label(names);
    }
    if let Some(note) = camera.model.beta_note() {
        ui.separator();
        ui.label(egui::RichText::new(note).weak());
    }
}

/// `[▸] [👁] Camera Images (243)`, expanding to a virtualized per-image list.
///
/// Counts `recon.images.len()`: a `.sfmr` *image* is one posed view, and the
/// intrinsics several of them share is a *camera* — a distinction the row used
/// to lose by calling itself `Cameras`.
pub(super) fn show_camera_images_group(
    ui: &mut egui::Ui,
    node: &mut SceneNode,
    ctx: &NodeContext,
    out: &mut TreeOutput,
) {
    let state = egui::collapsing_header::CollapsingState::load_with_default_open(
        ui.ctx(),
        row_id(node.id, "camera_images"),
        // Collapsed: the image list is the Image Browser's job, and an
        // expanded-by-default list would bury every node below this one.
        false,
    );
    let id = node.id;
    let header = state.show_header(ui, |ui| {
        ui.set_height(ROW_HEIGHT);
        let eye = eye_toggle(
            ui,
            row_id(id, "camera_images_eye"),
            &mut node.show_camera_images,
            None,
            "Show camera images",
            "Show this node's camera frustums and image quads",
        );
        let shown = node.show_camera_images;
        out.logged(row_id(id, "camera_images_eye"), eye, || {
            visibility_text(&node.label, Layer::CameraImages, shown)
        });
        ui.label(format!(
            "Camera Images ({})",
            node.recon().image_set.images.len()
        ));
    });
    header.body(|ui| show_camera_image_rows(ui, node, ctx, out));
}

/// The per-image rows, laid out only for the visible slice of the list.
fn show_camera_image_rows(
    ui: &mut egui::Ui,
    node: &SceneNode,
    ctx: &NodeContext,
    out: &mut TreeOutput,
) {
    let count = node.recon().image_set.images.len();
    if count == 0 {
        ui.weak("No images");
        return;
    }
    let menus = out.image_menus;
    let menu = menus.get(&node.id);

    // Scroll the selected row into view only when the selection moved and it
    // belongs to this node. Driven by an explicit offset rather than
    // `scroll_to_me`, because a virtualized row outside the rendered slice is
    // never built and so could never ask to be scrolled to.
    let scroll_target = (ctx.selection_moved)
        .then(|| ctx.selected_image?.index_in(node.id))
        .flatten()
        .filter(|&row| row < count);

    let row_height = ROW_HEIGHT + ui.spacing().item_spacing.y;
    let mut area = egui::ScrollArea::vertical()
        .id_salt(row_id(node.id, "image_list"))
        .max_height(LIST_MAX_HEIGHT)
        .auto_shrink([false, false]);
    if let Some(row) = scroll_target {
        let centered = row as f32 * row_height - LIST_MAX_HEIGHT / 2.0;
        area = area.vertical_scroll_offset(centered.max(0.0));
    }
    area.show_rows(ui, ROW_HEIGHT, count, |ui, range| {
        for index in range {
            let image = ImageRef::new(node.id, index);
            let name = node
                .recon()
                .image_set
                .images
                .get(index)
                .map(|i| i.name.as_str())
                .unwrap_or("?");
            let selected = ctx.selected_image == Some(image);
            // Hover highlight comes from the shared hover state, not from
            // egui's own, so a hover raised in the 3D viewport or the browser
            // lights this row up too.
            let hovered = ctx.hovered_image == Some(image);
            let mut text = egui::RichText::new(name.to_string());
            if hovered && !selected {
                text = text.color(ui.visuals().strong_text_color());
            }
            // Salted by image index, so a row keeps one id however far the
            // virtualized list has scrolled. Left to egui's auto ids a row's
            // identity would be its position in the *rendered slice*, which
            // moves under it on every scroll.
            let row = ui
                .push_id(index, |ui| ui.add(egui::Button::selectable(selected, text)))
                .inner;
            let row = out.hit(row_id(node.id, &format!("image_{index}")), row);
            if row.clicked() {
                out.response.select_image = Some(image);
                out.response.click = Click::now(ui);
            }
            if row.double_clicked() && !Click::now(ui).toggles() {
                out.response.request_camera_view = Some(image);
            }
            if row.hovered() {
                out.response.hovered_image = Some(image);
            }
            // `close_behavior` is set for the same reason the reconstruction
            // row's menu sets it: egui's default closes on any click inside the
            // menu, and a greyed entry the user clicks to read its explanation
            // would take the menu down with it.
            // The image menu, which the Image Browser strip shows on a
            // thumbnail too (`crate::image_menu`).
            if let Some(menu) = menu {
                out.note_index_menu(node.id, &row);
                crate::context_menu::on_secondary_click(&row)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .show(|ui| {
                        let chosen = crate::image_menu::show(ui, index, menu, &mut |key, entry| {
                            out.mark(row_id(node.id, &format!("{key}_{index}")), entry.rect);
                        });
                        if let Some(action) = chosen {
                            out.response.image_menu = Some((image, action));
                        }
                    });
            }
        }
    });
}
