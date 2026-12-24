// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The Scene Graph's context menus: everything that opens on a right-click and
//! closes when it is used.
//!
//! One menu per row kind. The reconstruction row's ([`node_context_menu`])
//! carries the whole-node actions (select, zoom to fit, align, reset and bake
//! transform, scale to the median measurement, tint, bundle adjust,
//! retriangulate, refit, prune covered
//! observations, add images, sort images by name, build the .sift files and
//! the index files,
//! convert to embedded patches, convert to and drop patch surfaces,
//! calibrate and drop the colour model, clear inconsistent colour, close),
//! the three
//! Index Files rows' ([`index_files_menu`], [`sift_index_menu`],
//! [`cluster_patches_menu`]) carry the ways to give a node its index files or
//! let go of them. The image row's menu is not here: it is the image menu of
//! [`crate::image_menu`], which the Image Browser strip shows as well. They are
//! together because a menu is the one place in the panel where an item is
//! *described* rather than drawn:
//! each entry has a verb, an availability rule and a hover text explaining a
//! refusal, and those three read as a set.
//!
//! Nothing here mutates the scene beyond a node's own display state. An action
//! that touches a reconstruction is reported on [`TreeOutput::response`] and
//! carried out by `AppState` after the frame, so a menu item cannot leave the
//! tree half-walked.

use eframe::egui;
use sfmtool_ops::DynOp;

use crate::action_log::{tint_text, Kind};
use crate::align::AlignSource;
use crate::scene::{NodeTint, ReconId, SceneNode, TINT_PALETTE};
use crate::state::edits::{op_refusal, ConfiguredOp};

use super::{row_id, AlignTarget, IndexFilesRows, TreeOutput};

/// The reconstruction row's context menu.
///
/// `Solo` is deliberately absent: it lives on the row itself, where a view mode
/// toggled this often belongs (see [`super::show_node_header`]).
pub(super) fn node_context_menu(ui: &mut egui::Ui, node: &mut SceneNode, out: &mut TreeOutput) {
    if ui.button("Select").clicked() {
        out.response.select_recon = Some(node.id);
        ui.close();
    }
    if ui.button("Zoom to Fit").clicked() {
        out.response.zoom_to_node = Some(node.id);
        ui.close();
    }
    ui.separator();
    show_align_menu(ui, node, out);
    show_transform_entries(ui, node, out);
    ui.separator();
    show_tint_menu(ui, node, out);
    ui.separator();
    show_bundle_adjust_entry(ui, node, out);
    show_retriangulate_entry(ui, node, out);
    show_refit_entry(ui, node, out);
    show_refine_normals_entry(ui, node, out);
    show_fill_surface_gaps_entry(ui, node, out);
    show_expand_track_views_entry(ui, node, out);
    // Directly under the entries that re-read the points and that add to them,
    // since a reviewer uses it after them.
    show_op_entries(ui, node, &sfmtool_ops::PruneCoveredObservations, out);
    show_add_images_entry(ui, node, out);
    show_sort_images_entry(ui, node, out);
    // Above the conversion because it is where a person looks first: the
    // reconstruction row is the row they have in hand when they find a search
    // greyed, and the Index Files rows below it offer the same entry.
    if let Some(rows) = out.index_files.get(&node.id) {
        show_build_entries(ui, node.id, rows, out);
    }
    show_convert_entry(ui, node, out);
    show_patch_surface_entries(ui, node, out);
    show_colour_model_entries(ui, node, out);
    ui.separator();
    if out
        .hit(row_id(node.id, "close_node"), ui.button("Close"))
        .clicked()
    {
        out.response.close_node = Some(node.id);
        ui.close();
    }
}

/// What the Camera Intrinsics row's entry that opens a camera model proposal is
/// called, in the menu and in the tests that aim at it. The Edit menu's entry
/// has the same name.
pub(crate) const SWITCH_CAMERA_MODEL: &str = "Switch Camera Model…";

/// What the entry that writes a node's display transform into its
/// reconstruction is called, in the menu and in the tests that aim at it.
pub(crate) const BAKE_TRANSFORM: &str = "Bake Transform";

/// `Reset Transform` and `Bake Transform`, under `Align to ▸`: compute a
/// transform, discard it, keep it.
///
/// Both push a version, so a busy node greys both on its own sentence first, as
/// on every sibling entry that makes one; then both need a transform to act
/// on, which is the one gate [`crate::scene::SceneNode::has_transform`] states.
fn show_transform_entries(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    let refusal = out.edit_refusal(node.id).map(str::to_string).or_else(|| {
        (!node.has_transform()).then(|| crate::display_transform::IN_OWN_FRAME_HINT.to_string())
    });
    let reset = ui
        .add_enabled(refusal.is_none(), egui::Button::new("Reset Transform"))
        .on_disabled_hover_text(refusal.clone().unwrap_or_default())
        .on_hover_text(
            "Draw this reconstruction in its own frame again. Undo (Ctrl+Z) puts the transform \
             back.",
        );
    if out.hit(row_id(node.id, "reset_transform"), reset).clicked() {
        out.response.reset_transform = Some(node.id);
        ui.close();
    }
    let bake = ui
        .add_enabled(refusal.is_none(), egui::Button::new(BAKE_TRANSFORM))
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(
            "Write the transform this reconstruction is drawn under into its points and poses, \
             and return it to its own frame, as one version. The picture does not move; a save \
             then carries the new frame. Undo (Ctrl+Z) puts both back.",
        );
    if out.hit(row_id(node.id, "bake_transform"), bake).clicked() {
        out.response.bake_transform = Some(node.id);
        ui.close();
    }
    show_scale_to_median_measurement_entry(ui, node, out);
}

/// What the entry that scales a node to the unit its stored distance
/// measurements imply is called, in the menu and in the tests that aim at it.
pub(crate) const SCALE_TO_MEDIAN_MEASUREMENT: &str = "Scale to Median Measurement...";

/// `Scale to Median Measurement...`, directly under `Bake Transform`: like the
/// bake it writes a similarity into the reconstruction's own numbers as one
/// version, here the uniform scale the measurements give, behind a dialog that
/// asks for the unit and shows how well the measurements agree. Unlike the
/// bake it moves the picture, since the view is left where it is.
///
/// Greyed rather than hidden when it cannot run: a busy node and an open
/// camera model proposal first, on their own sentences, as on every sibling
/// entry that makes a version, then the gate the wire asks too
/// (`measurement_scale_prompt::refusal`): no stored distance measurement, or
/// none that gives a factor.
fn show_scale_to_median_measurement_entry(
    ui: &mut egui::Ui,
    node: &SceneNode,
    out: &mut TreeOutput,
) {
    let refusal = out
        .edit_refusal(node.id)
        .map(str::to_string)
        .or_else(|| crate::measurement_scale_prompt::refusal(node));
    let entry = ui
        .add_enabled(
            refusal.is_none(),
            egui::Button::new(SCALE_TO_MEDIAN_MEASUREMENT),
        )
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(
            "Scale this reconstruction to a physical unit by the median of the factors its \
             distance measurements imply, as one version. Asks first for the unit, and shows \
             how well the measurements agree. The 3D view stays where it is, so the scene is \
             drawn larger or smaller; Z frames it again. Undo (Ctrl+Z) puts the scale back.",
        );
    if out
        .hit(row_id(node.id, "scale_to_median_measurement"), entry)
        .clicked()
    {
        out.response.scale_to_median_measurement = Some(node.id);
        ui.close();
    }
}

/// `Add Images...`: photographs of the node's workspace appended as images
/// without poses, behind a dialog that lists the ones in the node's own image
/// directories with the camera each would be read through.
///
/// Above `Build SIFT Files`, the step that follows it, with only `Sort Images
/// by Name` between them: an added image has no `.sift` file until that entry
/// builds one, and no index file lists
/// it until `Build Index Files` is run again. Greyed rather than hidden when
/// it cannot run: a busy node and an open camera model proposal first, on
/// their own sentences, then the core edit's refusals of the whole
/// reconstruction (`add_images::node_refusal`), which the step and the wire
/// ask too.
fn show_add_images_entry(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    let refusal = out
        .edit_refusal(node.id)
        .map(str::to_string)
        .or_else(|| crate::add_images::node_refusal(node.recon()));
    let entry = ui
        .add_enabled(
            refusal.is_none(),
            egui::Button::new(crate::add_images::ADD_IMAGES),
        )
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(
            "Add photographs of the workspace that this reconstruction does not hold, as images \
             without poses, as one version. Lists the ones in its image directories with the \
             camera each would be read through. Runs on a worker thread and can be cancelled; \
             Undo (Ctrl+Z) takes them out again.",
        );
    if out.hit(row_id(node.id, "add_images"), entry).clicked() {
        out.response.add_images = Some(node.id);
        ui.close();
    }
}

/// `Sort Images by Name`: the node's image table put in the image name order,
/// as one version.
///
/// Directly under `Add Images...`, which appends the images it adds after the
/// existing ones, and above `Build SIFT Files` and `Build Index Files`, whose
/// index files list the images in the node's order, so that sorting before
/// building them builds them once. Greyed rather than hidden when it cannot
/// run, on the gate the wire and the edit ask too
/// (`state::edits::sort_images_refusal`): a busy node and an open camera model
/// proposal first, on their own sentences, then a rig, in the core edit's
/// words, and images already in order.
fn show_sort_images_entry(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    let refusal = crate::state::edits::sort_images_refusal(node, out.edit_refusal(node.id));
    let entry = ui
        .add_enabled(
            refusal.is_none(),
            egui::Button::new(crate::state::edits::SORT_IMAGES_BY_NAME),
        )
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(
            "Put this reconstruction's images in the order of their names, as one version, \
             with every point, observation and measurement following its image. The SIFT \
             index and the cluster patches then list the images in the old order and have \
             to be built again. Undo (Ctrl+Z) puts the old order back.",
        );
    if out
        .hit(row_id(node.id, "sort_images_by_name"), entry)
        .clicked()
    {
        out.response.sort_images_by_name = Some(node.id);
        ui.close();
    }
}

/// What the entry that converts a node's observations is called, in the menu
/// and in the tests that aim at it.
pub(crate) const CONVERT_TO_EMBEDDED_PATCHES: &str = "Convert to Embedded Patches";

/// What the entry that gives every point of a node an unmeasured patch surface
/// is called, in the menu and in the tests that aim at it.
pub(crate) const CONVERT_TO_PATCH_SURFACES: &str = "Convert to Patch Surfaces";

/// What the entry that discards a node's patch surfaces is called, in the menu
/// and in the tests that aim at it.
pub(crate) const DROP_PATCH_SURFACES: &str = "Drop Patch Surfaces";

/// What the entry that refines every pose and point of a node is called, in the
/// menu and in the tests that aim at it.
pub(crate) const BUNDLE_ADJUST: &str = "Bundle Adjust...";

/// `Bundle Adjust...`: every pose and point of the node refined against its
/// observations, behind a dialog that asks whether the cameras' focal lengths
/// are released.
///
/// First of the whole-value edits because it is the widest of them: it moves
/// the cameras as well as the points the entries under it re-read. Greyed
/// rather than hidden when it cannot run, on the edit's own gate
/// (`bundle_adjust_prompt::refusal`), so the entry and the edit cannot disagree
/// about when the adjustment can run. A busy node is refused first, as it is on
/// every sibling entry.
fn show_bundle_adjust_entry(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    let refusal = out
        .edit_refusal(node.id)
        .map(str::to_string)
        .or_else(|| crate::bundle_adjust_prompt::refusal(node.edited()));
    let entry = ui
        .add_enabled(refusal.is_none(), egui::Button::new(BUNDLE_ADJUST))
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(
            "Refine every pose and point of this reconstruction against its observations, as \
             one version. Asks first whether the focal lengths are released. Runs on a \
             worker thread and can be cancelled; Undo (Ctrl+Z) puts the geometry back.",
        );
    if out.hit(row_id(node.id, "bundle_adjust"), entry).clicked() {
        out.response.bundle_adjust = Some(node.id);
        ui.close();
    }
}

/// What the submenu that re-solves every point of a node is called, in the
/// menu and in the tests that aim at it.
pub(crate) const RETRIANGULATE_ALL_POINTS: &str = "Retriangulate All Points";

/// What the hover text of each entry says after the fit it reads.
const RETRIANGULATE_HOVER_TAIL: &str = "as one version. Moves no camera. Runs on a worker thread \
     and can be cancelled; Undo (Ctrl+Z) puts the geometry back.";

/// `Retriangulate All Points ▸`: every point of the node re-read from its own
/// observations, at the poses and the lenses the value already holds, by the
/// fit the entry names: `All Observations` or `Consensus`.
///
/// A submenu of the two fits, as `Refine All Normals ▸` is of its steps.
/// Greyed rather than hidden when it cannot run, for the reason
/// [`show_convert_entry`] is, and on `AppState`'s own sentence so the greyed
/// entry and a call that asks anyway give one answer; greyed as a plain
/// button, since a greyed submenu would not show why.
fn show_retriangulate_entry(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    use crate::state::edits::RetriangulateFit;
    use crate::state::edits::{ALL_OBSERVATIONS_LABEL, CONSENSUS_LABEL};
    let id = node.id;
    if let Some(refusal) = crate::state::edits::retriangulate_refusal(node, out.edit_refusal(id)) {
        let entry = ui
            .add_enabled(false, egui::Button::new(RETRIANGULATE_ALL_POINTS))
            .on_disabled_hover_text(refusal);
        out.hit(row_id(id, "retriangulate_all_points"), entry);
        return;
    }
    let menu = crate::context_menu::submenu(ui, RETRIANGULATE_ALL_POINTS, |ui| {
        let entries = [
            (
                RetriangulateFit::AllObservations,
                ALL_OBSERVATIONS_LABEL,
                "retriangulate_all_points_all_observations",
                format!(
                    "Re-solve every point from all of its observations at these poses and \
                     these lenses, {RETRIANGULATE_HOVER_TAIL}"
                ),
            ),
            (
                RetriangulateFit::CONSENSUS,
                CONSENSUS_LABEL,
                "retriangulate_all_points_consensus",
                format!(
                    "Re-solve every point from the observations a majority of its track agree \
                     on, within {} times the median noise of the reprojection errors, at these \
                     poses and these lenses, {RETRIANGULATE_HOVER_TAIL} Keeps every \
                     observation: the ones that disagree stay in their tracks and are counted, \
                     and one is selected. A point no majority agrees on is left where it was.",
                    sfmtool_core::geometry::bundle_adjust::MismatchOptions::default()
                        .set_aside_sigmas
                ),
            ),
        ];
        for (fit, label, name, hover) in entries {
            let entry = ui.button(label).on_hover_text(hover);
            if out.hit(row_id(id, name), entry).clicked() {
                out.response.retriangulate_all_points = Some((id, fit));
                // Both levels, as `Refine All Normals ▸`'s entries close them.
                egui::Popup::close_all(ui.ctx());
            }
        }
    });
    out.hit(row_id(id, "retriangulate_all_points"), menu.response);
}

/// What the entry that refits every point of a node is called, in the menu and
/// in the tests that aim at it.
pub(crate) const REFIT_ALL_POINTS: &str = "Refit All Points";

/// `Refit All Points`: every point of the node fitted to the render of its
/// reference observation, as Track View's *Fit* does with every observation
/// kept, and committed.
///
/// Directly under [`show_retriangulate_entry`], since both re-read the points
/// at the poses and the lenses the value holds, and this one reads the
/// keypoints again from the photographs first. Greyed rather than hidden when
/// it cannot run, on the gate the job and the wire ask
/// (`state::edits::refit_refusal`).
fn show_refit_entry(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    let refusal = crate::state::edits::refit_refusal(node, out.edit_refusal(node.id));
    let entry = ui
        .add_enabled(refusal.is_none(), egui::Button::new(REFIT_ALL_POINTS))
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(
            "Fit every point to the render of its reference observation, as Track View's Fit \
             does with every observation kept: rewrite each observation's keypoint, \
             re-triangulate the point and render its patch bitmap again, as one version. Moves \
             no camera. Reads every photograph the points observe. Runs on a worker thread and \
             can be cancelled; Undo (Ctrl+Z) puts the points back.",
        );
    if out
        .hit(row_id(node.id, "refit_all_points"), entry)
        .clicked()
    {
        out.response.refit_all_points = Some(node.id);
        ui.close();
    }
}

/// What the submenu that refines the normal of every point of a node is
/// called, in the menu and in the tests that aim at it.
pub(crate) const REFINE_ALL_NORMALS: &str = "Refine All Normals";

/// What the submenu's entry for the grown-plane normal is called.
pub(crate) const REFINE_BY_GROWN_PLANE: &str = "Grown Plane";

/// What the submenu's entry for the pairwise-flow normal is called.
pub(crate) const REFINE_BY_PAIRWISE_FLOW: &str = "Pairwise Flow";

/// What the submenu's entry for the masked-plane normal is called.
pub(crate) const REFINE_BY_MASKED_PLANE: &str = "Masked Plane";

/// What the submenu's entry that opens the dialog of the steps' settings is
/// called.
pub(crate) const REFINE_WITH_SETTINGS: &str = "With Settings...";

/// What the hover text of every entry says after the step it runs.
const REFINE_HOVER_TAIL: &str = "with every observation kept, and render each patch bitmap \
     again, as one version. Moves no camera, no point's centre and no keypoint, and skips \
     points at infinity. Reads every photograph the points observe. Runs on a worker thread \
     and can be cancelled; Undo (Ctrl+Z) puts the points back.";

/// `Refine All Normals ▸`: every finite point of the node turned to its
/// grown-plane, pairwise-flow or masked-plane normal, as Track View's *Grown
/// Plane Normal*, *Pairwise Flow Normal* or *Masked Plane Normal* does with
/// every observation kept, and committed.
///
/// Directly under [`show_refit_entry`], since it is the same kind of run over
/// the bench's steps: that one moves each point and keeps the way it faces,
/// this one turns each patch and keeps its centre. A submenu of the three steps,
/// named as the step is in Track View without its *Normal*. Below them
/// `With Settings...` opens the dialog of the steps' settings. Greyed rather
/// than hidden when it cannot run, on the gate the job and the wire ask
/// (`state::edits::refine_refusal`), as a plain button as `Align to` is, since
/// a greyed submenu would not show why.
fn show_refine_normals_entry(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    use crate::normal_step::NormalStep;
    let id = node.id;
    if let Some(refusal) = crate::state::edits::refine_refusal(node, out.edit_refusal(id)) {
        let entry = ui
            .add_enabled(false, egui::Button::new(REFINE_ALL_NORMALS))
            .on_disabled_hover_text(refusal);
        out.hit(row_id(id, "refine_all_normals"), entry);
        return;
    }
    let menu = crate::context_menu::submenu(ui, REFINE_ALL_NORMALS, |ui| {
        let entries = [
            (
                NormalStep::grown_plane(),
                REFINE_BY_GROWN_PLANE,
                "refine_all_normals_grown_plane",
                format!(
                    "Turn every finite point's patch to its grown-plane normal, as Track View's \
                     Grown Plane Normal does {REFINE_HOVER_TAIL}"
                ),
            ),
            (
                NormalStep::pairwise_flow(),
                REFINE_BY_PAIRWISE_FLOW,
                "refine_all_normals_pairwise_flow",
                format!(
                    "Turn every finite point's patch to its pairwise-flow normal, as Track \
                     View's Pairwise Flow Normal does {REFINE_HOVER_TAIL} It reads the optical \
                     flow between pairs of each point's views, so it takes far longer than \
                     Grown Plane."
                ),
            ),
            (
                NormalStep::masked_plane(),
                REFINE_BY_MASKED_PLANE,
                "refine_all_normals_masked_plane",
                format!(
                    "Turn every finite point's patch to its masked-plane normal, as Track \
                     View's Masked Plane Normal does {REFINE_HOVER_TAIL} It runs Grown Plane, \
                     then fits a plane to only the parts of a square three patch widths \
                     across that lie on it, so it takes several times longer than Grown Plane. \
                     Where the reconstruction holds patch surfaces, it also stores the surface \
                     it measures there with each point."
                ),
            ),
        ];
        for (step, label, name, hover) in entries {
            let entry = ui.button(label).on_hover_text(hover);
            if out.hit(row_id(id, name), entry).clicked() {
                out.response.refine_all_normals = Some((id, step));
                // Both levels, as `Align to`'s targets close them.
                egui::Popup::close_all(ui.ctx());
            }
        }
        ui.separator();
        let entry = ui.button(REFINE_WITH_SETTINGS).on_hover_text(
            "Choose the step, read what each is good for, and change its settings before it \
             runs on every finite point.",
        );
        if out
            .hit(row_id(id, "refine_all_normals_with_settings"), entry)
            .clicked()
        {
            out.response.refine_all_normals_with_settings = Some(id);
            egui::Popup::close_all(ui.ctx());
        }
    });
    out.hit(row_id(id, "refine_all_normals"), menu.response);
}

/// What the entry that fills a node's surface gaps is called, in the menu and
/// in the tests that aim at it.
pub(crate) const FILL_SURFACE_GAPS: &str = "Fill Surface Gaps";

/// `Fill Surface Gaps`: a measured patch added between each pair of the
/// node's neighbouring patch surfaces that look like one surface and overlap
/// little, at the run's default settings.
///
/// Directly under [`show_refine_normals_entry`], since it is a run over the
/// bench's steps as that one is, and reads the patch surfaces that entry's
/// *Masked Plane* measures. Greyed rather than hidden when it cannot run, on
/// the gate the job and the wire ask
/// (`state::edits::fill_surface_gaps_refusal`).
fn show_fill_surface_gaps_entry(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    let refusal = crate::state::edits::fill_surface_gaps_refusal(node, out.edit_refusal(node.id));
    let entry = ui
        .add_enabled(refusal.is_none(), egui::Button::new(FILL_SURFACE_GAPS))
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(
            "Add a measured patch between each pair of neighbouring patch surfaces that look \
             like one surface and overlap little, as one version. Each is measured from the \
             photographs as a track made by hand in Track View is, and the Action Log says how \
             many agree with both neighbours and names the ones that agree worst. Moves and \
             removes nothing, and skips points at infinity. Reads every photograph the points \
             observe. Runs on a worker thread and can be cancelled; Undo (Ctrl+Z) removes the \
             added points.",
        );
    if out
        .hit(row_id(node.id, "fill_surface_gaps"), entry)
        .clicked()
    {
        out.response.fill_surface_gaps = Some(node.id);
        ui.close();
    }
}

/// What the entry that expands the track views of every point of a node is
/// called, in the menu and in the tests that aim at it. It opens a dialog,
/// so it ends in three dots as `Bundle Adjust...` does.
pub(crate) const EXPAND_ALL_TRACK_VIEWS: &str = "Expand All Track Views...";

/// `Expand All Track Views...`: every point of the node given an observation
/// in each image that sees its patch and that its track's thresholds take
/// in, as Track View's *Geometry Search* does with every observation kept,
/// and committed. The entry opens the dialog of the run's settings.
///
/// Directly under [`show_fill_surface_gaps_entry`], since it is a run over
/// the bench's steps as that one is: that one adds points, this one adds
/// observations to the points there are, and the entry under it retires
/// observations. Greyed rather than hidden when it cannot run, on the gate
/// the dialog, the job and the wire ask (`state::edits::expand_refusal`).
fn show_expand_track_views_entry(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    let refusal = crate::state::edits::expand_refusal(node, out.edit_refusal(node.id));
    let entry = ui
        .add_enabled(refusal.is_none(), egui::Button::new(EXPAND_ALL_TRACK_VIEWS))
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(
            "Add to every point an observation in each image that sees its patch and that \
             its track's thresholds take in, as Track View's Geometry Search does with every \
             observation kept, as one version. Opens the run's settings first. Removes and \
             moves no observation, and moves no point and no camera. Reads the photograph of \
             every image. Runs on a worker thread and can be cancelled; Undo (Ctrl+Z) removes \
             the added observations.",
        );
    if out
        .hit(row_id(node.id, "expand_all_track_views"), entry)
        .clicked()
    {
        out.response.expand_all_track_views = Some(node.id);
        ui.close();
    }
}

/// The two entries of `op`, one under the other: its title, which runs it at
/// its defaults, and `<title> With Settings...`, which opens its settings
/// dialog. Their rows are keyed by the op's id and `<id>_with_settings`.
///
/// Every word is the op's, so an op `AppState::start_op` takes needs one call
/// here to be on the menu. Both are greyed rather than hidden when the op
/// cannot run, on the refusal of the job and the wire
/// (`state::edits::op_refusal`).
fn show_op_entries(
    ui: &mut egui::Ui,
    node: &SceneNode,
    op: &'static dyn DynOp,
    out: &mut TreeOutput,
) {
    let id = node.id;
    let meta = op.meta();
    let at_defaults = ConfiguredOp::at_defaults(op);
    let refusal = op_refusal(node, out.edit_refusal(id), &at_defaults);
    let mut entry = |ui: &mut egui::Ui, key: &str, name: &str, how: &str| {
        let entry = ui
            .add_enabled(refusal.is_none(), egui::Button::new(name))
            .on_disabled_hover_text(refusal.clone().unwrap_or_default())
            .on_hover_text(format!(
                "{} {how} on a worker thread, as one version, and can be cancelled; Undo \
                 (Ctrl+Z) takes the version back.",
                meta.doc
            ));
        let clicked = out.hit(row_id(id, key), entry).clicked();
        if clicked {
            ui.close();
        }
        clicked
    };
    let run = entry(ui, op.id(), meta.title, "Runs at the default settings,");
    let with_settings = entry(
        ui,
        &format!("{}_with_settings", op.id()),
        &format!("{} With Settings...", meta.title),
        "Opens its settings first. Runs",
    );
    if run {
        out.response.run_op = Some((id, op));
    }
    if with_settings {
        out.response.open_op_settings = Some((id, op));
    }
}

/// `Convert to Embedded Patches`: the one entry on this menu that is a bulk
/// edit of the reconstruction rather than display state.
///
/// Kept visible and greyed rather than hidden when it cannot run, like every
/// other refusable entry in the panel: the operation exists on every
/// reconstruction row, and an entry that vanishes reads as one that was never
/// built. The hover text is `AppState`'s own sentence, so the greyed entry and
/// a call that asks anyway give one answer.
fn show_convert_entry(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    let refusal = crate::state::edits::convert_refusal(node, out.edit_refusal(node.id));
    let entry = ui
        .add_enabled(
            refusal.is_none(),
            egui::Button::new(CONVERT_TO_EMBEDDED_PATCHES),
        )
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(
            "Give every point a patch frame from its mean viewing direction and carry each \
             observation's .sift keypoint inline, as one version. Runs on a worker thread, and \
             reads the workspace's .sift files. Undo (Ctrl+Z) puts the sift_files version back.",
        );
    if out
        .hit(row_id(node.id, "to_embedded_patches"), entry)
        .clicked()
    {
        out.response.convert_to_embedded_patches = Some(node.id);
        ui.close();
    }
}

/// `Convert to Patch Surfaces` and `Drop Patch Surfaces`, directly under
/// `Convert to Embedded Patches`: the mode a reconstruction is converted into
/// after embedded patches, and the way back out of it.
///
/// Each is greyed rather than hidden when it cannot run, on the sentence of
/// its own gate (`state::edits::to_patch_surfaces_refusal`,
/// `drop_patch_surfaces_refusal`), which the wire's tools and the edits ask
/// too. On a node that can be converted the drop is greyed with *‹label›
/// holds no patch surfaces.*, and on one that holds them the conversion with
/// *‹label› already holds patch surfaces.*, so the pair says which mode the
/// node is in.
fn show_patch_surface_entries(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    let edit = out.edit_refusal(node.id).map(str::to_string);
    let refusal = crate::state::edits::to_patch_surfaces_refusal(node, edit.as_deref());
    let entry = ui
        .add_enabled(
            refusal.is_none(),
            egui::Button::new(CONVERT_TO_PATCH_SURFACES),
        )
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(
            "Give every point a patch surface that is not yet measured, as one version: \
             each patch is still its flat square, and Refine All Normals ▸ Masked Plane then \
             stores the surface it measures for each point it turns. Reads no files. Runs on a \
             worker thread and can be cancelled; Undo (Ctrl+Z) takes the surfaces away again.",
        );
    if out
        .hit(row_id(node.id, "to_patch_surfaces"), entry)
        .clicked()
    {
        out.response.convert_to_patch_surfaces = Some(node.id);
        ui.close();
    }
    let refusal = crate::state::edits::drop_patch_surfaces_refusal(node, edit.as_deref());
    let entry = ui
        .add_enabled(refusal.is_none(), egui::Button::new(DROP_PATCH_SURFACES))
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(
            "Discard every patch surface, measured surfaces included, as one version, so \
             each patch is its flat square again. The measured points' patch bitmaps and \
             readings are rendered and read again on the flat square from the photographs, \
             or, where a photograph cannot be read, the bitmaps are dropped and those \
             readings cleared. Runs on a worker thread and can be cancelled; Undo (Ctrl+Z) \
             puts the surfaces, bitmaps and readings back.",
        );
    if out
        .hit(row_id(node.id, "drop_patch_surfaces"), entry)
        .clicked()
    {
        out.response.drop_patch_surfaces = Some(node.id);
        ui.close();
    }
}

/// What the entry that calibrates a node's colour model jointly is called, in
/// the menu and in the tests that aim at it.
pub(crate) const CALIBRATE_COLOUR_MODEL: &str = "Calibrate Colour Model";

/// What the entry that calibrates the images of a node's colour model that
/// are not calibrated is called, in the menu and in the tests that aim at it.
pub(crate) const CALIBRATE_IMAGES_NOT_CALIBRATED: &str = "Calibrate Images Not Calibrated";

/// What the entry that drops a node's colour model is called, in the menu and
/// in the tests that aim at it.
pub(crate) const DROP_COLOUR_MODEL: &str = "Drop Colour Model";

/// `Calibrate Colour Model`, `Calibrate Images Not Calibrated` and `Drop
/// Colour Model`, directly under `Drop Patch Surfaces`: like that pair, they
/// replace a part the reconstruction holds as one version, here its colour
/// model, and the drop is the way back to the identity model.
///
/// Each is greyed rather than hidden when it cannot run, on the sentence of
/// its own gate (`state::edits::calibrate_colour_model_refusal`,
/// `calibrate_images_not_calibrated_refusal`, `drop_colour_model_refusal`),
/// which the wire's tools and the edits ask too. The drop's hover text ends
/// with what the model holds (`state::edits::colour_model_state`), and on a
/// node that holds the identity model it is greyed saying so, so the entry is
/// where a person reads the model's state.
fn show_colour_model_entries(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    use crate::state::edits::ColourCalibrationKind;
    let edit = out.edit_refusal(node.id).map(str::to_string);
    let refusal = crate::state::edits::calibrate_colour_model_refusal(node, edit.as_deref());
    let entry = ui
        .add_enabled(refusal.is_none(), egui::Button::new(CALIBRATE_COLOUR_MODEL))
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(
            "Fit every image's exposure and colour balance and every camera's vignetting and \
             response from the colours the points' patches have in each photograph, as one \
             version that replaces the colour model. An image the data do not determine is left not \
             calibrated. Reads every photograph the points observe. Runs on a worker thread \
             and can be cancelled; Undo (Ctrl+Z) puts the colour model back.",
        );
    if out
        .hit(row_id(node.id, "calibrate_colour_model"), entry)
        .clicked()
    {
        out.response.calibrate_colour_model = Some((node.id, ColourCalibrationKind::Joint));
        ui.close();
    }
    let refusal =
        crate::state::edits::calibrate_images_not_calibrated_refusal(node, edit.as_deref());
    let entry = ui
        .add_enabled(
            refusal.is_none(),
            egui::Button::new(CALIBRATE_IMAGES_NOT_CALIBRATED),
        )
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(
            "Fit the exposure and colour balance of each image that is not calibrated against \
             the calibrated images that see the same points, as one version. Every calibrated \
             image and every camera's vignetting and response stay as they are. Reads every photograph the \
             points observe. Runs on a worker thread and can be cancelled; Undo (Ctrl+Z) puts \
             the colour model back.",
        );
    if out
        .hit(row_id(node.id, "calibrate_images_not_calibrated"), entry)
        .clicked()
    {
        out.response.calibrate_colour_model =
            Some((node.id, ColourCalibrationKind::ImagesNotCalibrated));
        ui.close();
    }
    let refusal = crate::state::edits::drop_colour_model_refusal(node, edit.as_deref());
    let entry = ui
        .add_enabled(refusal.is_none(), egui::Button::new(DROP_COLOUR_MODEL))
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(format!(
            "Reset the colour model to the identity model, as one version: every image not \
             calibrated and every camera without a vignetting curve and with the identity \
             response. Reads no files. Runs on a \
             worker thread; Undo (Ctrl+Z) puts the colour model back. {}",
            crate::state::edits::colour_model_state(node)
        ));
    if out
        .hit(row_id(node.id, "drop_colour_model"), entry)
        .clicked()
    {
        out.response.drop_colour_model = Some(node.id);
        ui.close();
    }
    show_clear_inconsistent_colour_entry(ui, node, edit.as_deref(), out);
}

/// `Clear Inconsistent Colour`, directly under `Drop Colour Model`: it reads
/// the photographs through the colour model the entries above it fill in.
///
/// Greyed rather than hidden when it cannot run, on the sentence of its gate
/// (`state::edits::clear_inconsistent_colour_refusal`), which the wire's tool
/// and the edit ask too: on a model that calibrates no image the sentence
/// names `Calibrate Colour Model`, directly above.
fn show_clear_inconsistent_colour_entry(
    ui: &mut egui::Ui,
    node: &SceneNode,
    edit: Option<&str>,
    out: &mut TreeOutput,
) {
    use sfmtool_core::reconstruction::inconsistent_colour::{
        MAX_FLAGGED_SHARE_FLAT, MAX_FLAGGED_SHARE_SURFACE,
    };
    let refusal = crate::state::edits::clear_inconsistent_colour_refusal(node, edit);
    let entry = ui
        .add_enabled(
            refusal.is_none(),
            egui::Button::new(crate::state::edits::CLEAR_INCONSISTENT_COLOUR),
        )
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(format!(
            "Compare each view of each point, through the colour model, with what the \
             point's other views agree on, and retire the views that differ in colour over \
             more than {:.0}% of their patch ({:.0}% on a flat patch), as one version. \
             Writes no visibility bit. Reads every photograph the points observe. Runs on a \
             worker thread and can be cancelled; Undo (Ctrl+Z) puts the views back.",
            MAX_FLAGGED_SHARE_SURFACE * 100.0,
            MAX_FLAGGED_SHARE_FLAT * 100.0
        ));
    if out
        .hit(row_id(node.id, "clear_inconsistent_colour"), entry)
        .clicked()
    {
        out.response.clear_inconsistent_colour = Some(node.id);
        ui.close();
    }
}

/// The two builds, in the order they have to run: the `.sift` files, then the
/// index files read from them.
///
/// Together on every Scene tree menu that offers the index-files build, and
/// drawn as the same pair in Track View's row menu
/// (`track_view::body::table`), because a build greyed for want of `.sift`
/// files has its remedy directly above it.
fn show_build_entries(ui: &mut egui::Ui, id: ReconId, rows: &IndexFilesRows, out: &mut TreeOutput) {
    show_build_sift_files_entry(ui, id, rows, out);
    show_build_index_files_entry(ui, id, rows, out);
}

/// `Build SIFT Files`, or `Switch SIFT Extraction to sfmtool and Build SIFT
/// Files` on a node whose workspace definition names another feature tool:
/// every image's `.sift` file, built in the workspace.
///
/// Greyed rather than hidden on its own sentence. Live when every file is
/// already there too, since a build skips the files that are up to date.
fn show_build_sift_files_entry(
    ui: &mut egui::Ui,
    id: ReconId,
    rows: &IndexFilesRows,
    out: &mut TreeOutput,
) {
    let refusal = rows.sift_build_refusal.clone();
    let hover = crate::sift_files::build_sift_files_hover(&rows.sift_record_change);
    let entry = ui
        .add_enabled(refusal.is_none(), egui::Button::new(rows.sift_build_label))
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(hover);
    if out.hit(row_id(id, "build_sift_files"), entry).clicked() {
        out.response.build_sift_files = Some(id);
        ui.close();
    }
}

/// `Build Index Files` / `Rebuild Index Files`: the node's SIFT index and
/// its cluster patches, built beside its `.sfmr`.
///
/// On every menu that names the index files, under one function, so they
/// cannot drift apart in what the entry is called or in when it is live.
/// Greyed rather than hidden on its own sentence, like every other refusable
/// entry here: an entry that vanishes reads as one that was never built.
fn show_build_index_files_entry(
    ui: &mut egui::Ui,
    id: ReconId,
    rows: &IndexFilesRows,
    out: &mut TreeOutput,
) {
    let refusal = rows.build_refusal.clone();
    let entry = ui
        .add_enabled(refusal.is_none(), egui::Button::new(rows.build_label))
        .on_disabled_hover_text(refusal.unwrap_or_default())
        .on_hover_text(
            "Index every .sift file of this reconstruction into a SIFT index, cluster its \
             features and refine the clusters into patches, and write both files beside its \
             .sfmr. What a bench search reads. A current SIFT index is kept when only the \
             cluster patches are missing or out of date. Runs on a worker thread.",
        );
    if out.hit(row_id(id, "build_index_files"), entry).clicked() {
        out.response.build_index_files = Some(id);
        ui.close();
    }
}

/// What the entry that lets go of a node's index files is called, in the
/// menus and in the tests that aim at it.
pub(crate) const CLOSE_INDEX_FILES: &str = "Close Index Files";

/// `Close Index Files`: let go of both files, leaving them on disk.
fn show_close_index_files_entry(
    ui: &mut egui::Ui,
    id: ReconId,
    rows: &IndexFilesRows,
    out: &mut TreeOutput,
) {
    let busy = out.busy_refusal(id).map(str::to_string);
    let close = rows.close_refusal.clone().or(busy);
    let entry = ui
        .add_enabled(close.is_none(), egui::Button::new(CLOSE_INDEX_FILES))
        .on_disabled_hover_text(close.unwrap_or_default())
        .on_hover_text("Let go of the open index files, leaving the files where they are.");
    if out.hit(row_id(id, "close_index_files"), entry).clicked() {
        out.response.close_index_files = Some(id);
        ui.close();
    }
}

/// `Open...`: a file of the person's choosing, of the kind the row names.
fn show_open_entry(
    ui: &mut egui::Ui,
    id: ReconId,
    key: &str,
    hover: &str,
    out: &mut TreeOutput,
) -> bool {
    let busy = out.busy_refusal(id).map(str::to_string);
    let open = ui
        .add_enabled(busy.is_none(), egui::Button::new("Open..."))
        .on_disabled_hover_text(busy.unwrap_or_default())
        .on_hover_text(hover);
    let clicked = out.hit(row_id(id, key), open).clicked();
    if clicked {
        ui.close();
    }
    clicked
}

/// The Index Files group row's menu: the build and letting go of both files.
pub(super) fn index_files_menu(
    ui: &mut egui::Ui,
    id: ReconId,
    rows: &IndexFilesRows,
    out: &mut TreeOutput,
) {
    show_build_entries(ui, id, rows, out);
    show_close_index_files_entry(ui, id, rows, out);
}

/// The SIFT Index row's menu: the build, a `.kdf` of the person's choosing,
/// and letting go of both files.
pub(super) fn sift_index_menu(
    ui: &mut egui::Ui,
    id: ReconId,
    rows: &IndexFilesRows,
    out: &mut TreeOutput,
) {
    show_build_entries(ui, id, rows, out);
    let hover = "Search a .kdf of your own choosing. One that is not over this reconstruction's \
                 images opens all the same, and the row says why it will not do.";
    if show_open_entry(ui, id, "open_sift_index", hover, out) {
        out.response.open_sift_index = Some(id);
    }
    show_close_index_files_entry(ui, id, rows, out);
}

/// The Cluster Patches row's menu: the build, a `.matches` of the person's
/// choosing, and letting go of both files.
pub(super) fn cluster_patches_menu(
    ui: &mut egui::Ui,
    id: ReconId,
    rows: &IndexFilesRows,
    out: &mut TreeOutput,
) {
    show_build_entries(ui, id, rows, out);
    let hover = "Open a cluster-patches .matches of your own choosing. One that is not over this \
                 reconstruction's images, or not made from its SIFT index, opens all the same, \
                 and the row says why it will not do.";
    if show_open_entry(ui, id, "open_cluster_patches", hover, out) {
        out.response.open_cluster_patches = Some(id);
    }
    show_close_index_files_entry(ui, id, rows, out);
}

/// `Tint ▸`: `Original`, then the palette.
///
/// Written straight into the node, like the eyes it sits beside and unlike
/// `Solo`: a tint *is* per-node display state, so there is nothing for
/// `dock.rs` to arbitrate. It reaches the GPU on the next frame's display
/// mirror, so the menu can stay open while the user tries colors and watches
/// the viewport — which is why the entries close nothing.
fn show_tint_menu(ui: &mut egui::Ui, node: &mut SceneNode, out: &mut TreeOutput) {
    let id = node.id;
    let menu = crate::context_menu::submenu(ui, "Tint", |ui| {
        let original = ui.radio_value(&mut node.tint, NodeTint::Original, "Original");
        let original = out.hit(row_id(id, "tint_original"), original);
        // `changed()`, not `clicked()`: these are radios, so re-choosing the
        // colour a node already wears is not a change and writes no entry.
        if original.changed() {
            out.log
                .record(Kind::Scene, tint_text(&node.label, node.tint));
        }
        ui.separator();
        for color in TINT_PALETTE.iter() {
            let [r, g, b] = color.rgb;
            // The entry is written in its own color: a palette is only useful
            // if you can see what you are choosing, and a colored name needs no
            // glyph that egui's bundled fonts might not have.
            let label = egui::RichText::new(color.name).color(egui::Color32::from_rgb(r, g, b));
            let entry = ui.radio_value(&mut node.tint, NodeTint::Tint(color), label);
            let entry = out.hit(row_id(id, &format!("tint_{}", color.name)), entry);
            if entry.changed() {
                out.log
                    .record(Kind::Scene, tint_text(&node.label, node.tint));
            }
        }
    });
    out.hit(row_id(id, "tint_menu"), menu.response);
}

/// `Align to ▸`: the fit's two options, then one entry per other loaded node.
///
/// Options above targets rather than a popup per target: there are two of them,
/// they persist between opens, and a submenu three levels deep to set a radio
/// button would cost more than it explains.
fn show_align_menu(ui: &mut egui::Ui, node: &SceneNode, out: &mut TreeOutput) {
    let others: Vec<&AlignTarget> = out.targets.iter().filter(|t| t.id != node.id).collect();
    if others.is_empty() {
        // Kept visible but dead: the operation exists, it just has nothing to
        // align to yet, and hiding it would make it look unimplemented.
        ui.add_enabled(false, egui::Button::new("Align to"))
            .on_disabled_hover_text("Load a second reconstruction to align this one to it");
        return;
    }

    let id = node.id;

    let menu = crate::context_menu::submenu(ui, "Align to", |ui| {
        ui.label(egui::RichText::new("Correspondences").weak().small());
        // "Camera Poses", not "Cameras": this fits the two clouds' *poses*
        // onto one another, and under the tree's vocabulary a bare "Cameras"
        // now reads as the intrinsics the Camera Images group is drawn from.
        let cameras = ui.radio_value(
            &mut out.align_options.source,
            AlignSource::Cameras,
            "Camera Poses",
        );
        out.hit(row_id(id, "align_cameras"), cameras);
        // Always available: the fit matches points by feature index when both
        // nodes have them and by keypoint position otherwise.
        let points = ui.radio_value(&mut out.align_options.source, AlignSource::Points, "Points");
        out.hit(row_id(id, "align_points"), points);

        ui.separator();
        ui.label(egui::RichText::new("Fit").weak().small());
        let similarity = ui.radio_value(&mut out.align_options.estimate_scale, true, "Similarity");
        out.hit(row_id(id, "align_similarity"), similarity);
        let rigid = ui.radio_value(&mut out.align_options.estimate_scale, false, "Rigid");
        out.hit(row_id(id, "align_rigid"), rigid);

        ui.separator();
        for target in &others {
            let button = ui.button(&target.label);
            let button = out.hit(row_id(id, &format!("align_to_{}", target.label)), button);
            if button.clicked() {
                out.response.align_node = Some((id, target.id, *out.align_options));
                // Both levels: `ui.close()` here would dismiss this submenu and
                // leave the reconstruction row's menu standing open behind it.
                egui::Popup::close_all(ui.ctx());
            }
        }
    });
    out.hit(row_id(id, "align_menu"), menu.response);
}
