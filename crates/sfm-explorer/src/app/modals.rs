// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Dialog rendering and deferred close requests.

use super::{
    menu::forget_selected,
    save::{save_dirty_before_closing, save_outcome},
    UiParts, UiRequests,
};
use crate::dock::Tab;

pub(super) fn show(root_ui: &mut egui::Ui, parts: &mut UiParts<'_>, requests: &mut UiRequests) {
    let UiParts {
        app_state,
        viewer_3d,
        image_browser,
        image_detail,
        track_view,
        intrinsics_detail,
    } = parts;
    let UiRequests {
        close_all_requested,
        quit_requested,
        quit_from_menu,
    } = requests;
    // The Scale to Median Measurement dialog, and the scale it asks for. The
    // dialog reads the node as the scene holds it on this frame, so it closes
    // with the node and follows an undo; the edit runs here, on the GUI
    // thread, and leaves the 3D view where it is.
    let pending = app_state.measurement_scale_prompt.pending();
    let busy = pending.and_then(|p| app_state.edit_refusal(p.recon));
    let node = pending.and_then(|p| crate::scene::node_by_id(&app_state.scene, p.recon));
    if let Some(answer) = app_state
        .measurement_scale_prompt
        .show(root_ui.ctx(), node, busy)
    {
        // A camera held in hand on the node is ended first, as an edit of
        // the node ends it from any other gesture.
        let moved = crate::camera_lock::exit_implicitly_for(viewer_3d, app_state, answer.recon);
        forget_selected(
            moved,
            image_browser,
            image_detail,
            track_view,
            intrinsics_detail,
        );
        // The refusal is already an Action Log row, written by the edit.
        if app_state
            .scale_node_to_median_measurement(answer.recon, answer.unit)
            .is_ok()
        {
            // A bulk edit: the value is a whole new base, so what the panels
            // cached about its geometry describes a value the node no longer
            // shows.
            forget_selected(
                Some(answer.recon),
                image_browser,
                image_detail,
                track_view,
                intrinsics_detail,
            );
        }
    }

    // The Bundle Adjust dialog, and the adjustment it asks for. The
    // solve starts here and runs on a worker; the version it produces
    // is installed by the poll at the top of a later frame, which is
    // also where the panel caches it invalidates are dropped.
    if let Some(answer) = app_state.bundle_adjust_prompt.show(root_ui.ctx()) {
        // The refusal is already an Action Log row: the start writes it
        // itself, in the words the menu's own gate uses.
        let _ =
            app_state.start_bundle_adjust(answer.recon, &answer.options(), answer.decision_steps);
    }

    // The Refine All Normals dialog. `Run` starts the edit on a worker through
    // the function the submenu's other entries go to, which writes a refusal
    // to the Action Log itself.
    let pending = app_state.refine_all_normals_prompt.recon();
    let busy = pending.and_then(|id| app_state.edit_refusal(id));
    let node = pending.and_then(|id| crate::scene::node_by_id(&app_state.scene, id));
    if let Some((id, step)) =
        app_state
            .refine_all_normals_prompt
            .show(root_ui.ctx(), node, busy.as_deref())
    {
        let _ = app_state.start_refine_all_normals(id, step);
    }

    // The Expand All Track Views dialog. `Run` starts the edit on a worker
    // through the function the wire's tool goes to, which writes a refusal to
    // the Action Log itself.
    let pending = app_state.expand_all_track_views_prompt.recon();
    let busy = pending.and_then(|id| app_state.edit_refusal(id));
    let node = pending.and_then(|id| crate::scene::node_by_id(&app_state.scene, id));
    if let Some((id, params)) =
        app_state
            .expand_all_track_views_prompt
            .show(root_ui.ctx(), node, busy.as_deref())
    {
        let _ = app_state.start_expand_all_track_views(id, &params);
    }

    // The Add Images dialog. `Add` starts the edit on a worker, whose version
    // is installed by a later frame's poll; `Browse...` asks for files here,
    // through the native dialog, and lists each in the dialog or says there
    // why it cannot be.
    let pending = app_state
        .add_images_prompt
        .pending
        .as_ref()
        .map(|p| p.recon);
    let loaded = pending.is_some_and(|id| app_state.node(id).is_some());
    let busy = pending.and_then(|id| app_state.edit_refusal(id));
    match app_state
        .add_images_prompt
        .show(root_ui.ctx(), loaded, busy)
    {
        // The refusal is already an Action Log row, written by the start.
        Some(crate::add_images::AddImagesReply::Add(answer)) => {
            let _ = app_state.start_add_images(answer.recon, answer.images);
        }
        Some(crate::add_images::AddImagesReply::Browse { recon, directory }) => {
            // The filter takes the extensions without their leading `.`.
            let extensions = sfmtool_core::workspace::PHOTOGRAPH_EXTENSIONS
                .map(|extension| extension.trim_start_matches('.'));
            if let Some(paths) = rfd::FileDialog::new()
                .add_filter("Photographs", &extensions)
                .set_directory(directory)
                .pick_files()
            {
                for path in paths {
                    app_state.browse_add_images(recon, &path);
                }
            }
        }
        None => {}
    }

    // The workspace path a minimal copy records. The file was chosen in the
    // native dialog `File > Save As Minimal...` opened, and nothing has been
    // written yet, so this frame's answer is the save itself; a cancelled prompt
    // writes nothing and logs nothing, as a dismissed file dialog does.
    if let Some(answer) = app_state.save_minimal_prompt.show(root_ui.ctx()) {
        let outcome =
            app_state.save_minimal_copy(answer.recon, &answer.path, Some(&answer.workspace_path));
        save_outcome(app_state, Some(outcome));
    }

    // The close prompt, and the answer to whichever question it asked.
    // Drawn before the panels so it sits over them, and answered here so
    // the close it was standing in front of happens on the same frame.
    // What the menu asked for goes through the prompt when something is
    // dirty; what the prompt answered goes straight through, since the
    // question has already been put.
    let mut close_all_now = false;
    let dirty = app_state.dirty_labels();
    if let Some(answer) = app_state.close_prompt.show(root_ui.ctx(), &dirty) {
        let (pending, save_first) = match answer {
            crate::close_prompt::CloseAnswer::Save(pending) => (pending, true),
            crate::close_prompt::CloseAnswer::Discard(pending) => (pending, false),
        };
        if !save_first || save_dirty_before_closing(app_state, pending) {
            match pending {
                crate::close_prompt::PendingClose::Node(id) => {
                    forget_selected(
                        Some(id),
                        image_browser,
                        image_detail,
                        track_view,
                        intrinsics_detail,
                    );
                    if let Err(message) = app_state.close_node(id) {
                        app_state
                            .action_log
                            .fail(crate::action_log::Kind::File, message);
                    }
                }
                crate::close_prompt::PendingClose::All => close_all_now = true,
                crate::close_prompt::PendingClose::Quit => *quit_requested = true,
            }
        }
    }

    if std::mem::take(close_all_requested) {
        // Closing a camera model proposal's node applies the proposal first,
        // as closing that node alone does.
        if let Some(switched) = app_state.end_camera_model_proposal_implicitly() {
            forget_selected(
                Some(switched),
                image_browser,
                image_detail,
                track_view,
                intrinsics_detail,
            );
        }
        if app_state.any_dirty() {
            app_state
                .close_prompt
                .ask(crate::close_prompt::PendingClose::All);
        } else {
            close_all_now = true;
        }
    }
    if close_all_now {
        for node in &app_state.scene {
            let id = node.id;
            image_browser.forget_recon(id);
            image_detail.forget_recon(id);
            track_view.forget_recon(id);
            intrinsics_detail.forget_recon(id);
        }
        if let Err(message) = app_state.close_all() {
            app_state
                .action_log
                .fail(crate::action_log::Kind::File, message);
        }
    }
    // The window's close button asks the same question, from the event loop
    // (`WindowEvent::CloseRequested` in `lib.rs`).
    if *quit_from_menu && !app_state.request_quit() {
        *quit_requested = false;
    }

    if app_state.show_demo_dialog {
        let mut open = true;
        let mut load_clicked = false;
        egui::Window::new("Load Demo Data")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(root_ui.ctx(), |ui| {
                ui.horizontal(|ui| {
                    // `labelled_by` the label, which names the box.
                    let label = ui.label("Number of points:");
                    ui.add(
                        egui::DragValue::new(&mut app_state.demo_num_points)
                            .range(crate::demo_data::POINT_COUNT_RANGE)
                            .speed(10.0),
                    )
                    .labelled_by(label.id);
                });
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("Load").clicked() {
                        load_clicked = true;
                    }
                    if ui.button("Cancel").clicked() {
                        app_state.show_demo_dialog = false;
                    }
                });
            });
        if !open {
            app_state.show_demo_dialog = false;
        }
        if load_clicked {
            // A background task that writes the scene and opens it as File >
            // Open does, so the node arrives through the same path.
            app_state.load_demo(app_state.demo_num_points);
            app_state.show_demo_dialog = false;
        }
    }

    // Go to Point. `select_point` also selects the owning
    // reconstruction, so a pasted ID naming a *different* loaded file
    // moves the whole session there — which is what makes an ID copied
    // out of one session usable in the next.
    if let Some(point) =
        app_state
            .goto_point
            .show(root_ui.ctx(), &app_state.scene, app_state.selected_recon)
    {
        app_state.select_point(point);
        // Raise the panel that answers "what is this point?", so the
        // jump has something to show for itself even when Track View
        // is tabbed behind Image Detail (which is the default layout)
        // — or closed, which `show_panel` re-opens at its home rather
        // than silently finding nothing to raise.
        app_state.show_panel(Tab::TrackView);
    }
}
