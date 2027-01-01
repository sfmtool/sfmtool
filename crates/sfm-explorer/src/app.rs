// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! App method implementations.
//!
//! Contains the core rendering loop (`run_ui_and_paint`), GPU state
//! synchronization, readback processing, and platform-specific helpers.
//!
//! `run_ui_and_paint` is a thin orchestrator that wires four per-frame phases:
//! - [`App::prepare_uploads`] — sync GPU buffers/uniforms from app state.
//! - [`App::render_scene`] — encode the 3D scene render passes.
//! - [`App::run_egui_pass`] — run the egui/dock UI and tessellate.
//! - [`App::process_pick_readback`] — apply hover/selection from GPU pick.

use std::sync::Arc;
// Unconditional: the frame loop times its Action Log entries on every platform.
// The DirectManipulation tick below is the Windows-only user of it.
use std::time::Instant;

use egui_dock::{DockArea, DockState};
use egui_winit::State as EguiWinitState;
use winit::window::Window;

use sfmtool_core::progress::{Phase, Progress};
use sfmtool_core::progress_note;

use crate::dock::{self, TabContext};

#[cfg(test)]
mod tests;
use crate::platform;
use crate::progress::Collector;
use crate::scene_renderer::{NodeDisplay, PickTarget, Uploaded};
use crate::App;

pub(crate) mod menu;
mod modals;
mod save;

use menu::forget_selected;

/// Mutable panel state shared by the menu and dialogs during one egui frame.
struct UiParts<'a> {
    app_state: &'a mut crate::state::AppState,
    viewer_3d: &'a mut crate::viewer_3d::Viewer3D,
    image_browser: &'a mut crate::image_browser::ImageBrowser,
    image_detail: &'a mut crate::image_detail::ImageDetail,
    track_view: &'a mut crate::track_view::TrackView,
    intrinsics_detail: &'a mut crate::intrinsics_detail::IntrinsicsDetail,
}

/// The menu bar, its shortcuts and the dialogs, drawn exactly as
/// [`App::run_egui_pass`] draws them, for a headless test that drives them with
/// real egui frames: no GPU and no window, so the panels the menus drop caches
/// from are held here fresh.
#[cfg(all(test, feature = "mcp"))]
pub(crate) struct Chrome {
    image_browser: crate::image_browser::ImageBrowser,
    /// Public so a test that draws the Image Detail panel draws this one, the
    /// one the menus drop caches from.
    pub(crate) image_detail: crate::image_detail::ImageDetail,
    track_view: crate::track_view::TrackView,
    intrinsics_detail: crate::intrinsics_detail::IntrinsicsDetail,
    /// Whether File ▸ Quit has been pressed.
    pub(crate) quit_requested: bool,
}

#[cfg(all(test, feature = "mcp"))]
impl Chrome {
    pub(crate) fn new() -> Self {
        Self {
            image_browser: crate::image_browser::ImageBrowser::new(),
            image_detail: crate::image_detail::ImageDetail::new(),
            track_view: crate::track_view::TrackView::new(),
            intrinsics_detail: crate::intrinsics_detail::IntrinsicsDetail::new(),
            quit_requested: false,
        }
    }

    /// Draw the menu bar, read its shortcuts and draw the dialogs, in the
    /// order the frame does.
    pub(crate) fn show(
        &mut self,
        root_ui: &mut egui::Ui,
        state: &mut crate::state::AppState,
        viewer: &mut crate::viewer_3d::Viewer3D,
        host: &mut dyn crate::window::WindowHost,
    ) {
        let mut requests = UiRequests::default();
        let mut parts = UiParts {
            app_state: state,
            viewer_3d: viewer,
            image_browser: &mut self.image_browser,
            image_detail: &mut self.image_detail,
            track_view: &mut self.track_view,
            intrinsics_detail: &mut self.intrinsics_detail,
        };
        menu::show(root_ui, &mut parts, &mut requests, host);
        menu::shortcuts(root_ui, &mut parts);
        modals::show(root_ui, &mut parts, &mut requests);
        self.quit_requested |= requests.quit_requested;
    }
}

#[derive(Default)]
struct UiRequests {
    close_all_requested: bool,
    quit_requested: bool,
    quit_from_menu: bool,
}

#[cfg(target_os = "windows")]
use crate::platform::windows::WinGestureHandler;
#[cfg(target_os = "windows")]
use crate::DM_UPDATE_INTERVAL;
#[cfg(target_os = "windows")]
use windows::Win32::Foundation::HWND;

impl App {
    #[cfg(target_os = "windows")]
    pub(crate) fn window_hwnd(&self) -> Option<HWND> {
        use raw_window_handle::{HasWindowHandle, RawWindowHandle};

        let window = self.window.as_ref()?;
        let window_handle = window.window_handle().ok()?;
        if let RawWindowHandle::Win32(win32) = window_handle.as_raw() {
            Some(HWND(win32.hwnd.get() as *mut std::ffi::c_void))
        } else {
            None
        }
    }

    #[cfg(target_os = "windows")]
    pub(crate) fn try_init_gesture_handler(&mut self) {
        if self.gesture_handler.is_some() {
            return;
        }
        let Some(early_dm) = self.early_dm.as_ref() else {
            return;
        };
        let Some(hwnd) = self.window_hwnd() else {
            return;
        };

        match WinGestureHandler::new(hwnd, early_dm) {
            Ok(handler) => {
                log::info!("Windows precision touchpad gesture handler initialized");
                self.gesture_handler = Some(handler);
                self.early_dm = None;
                self.next_dm_update = Some(Instant::now() + DM_UPDATE_INTERVAL);
            }
            Err(e) => {
                log::warn!("Failed to initialize gesture handler: {:?}", e);
                self.early_dm = None;
            }
        }
    }

    /// Per-frame render + UI loop. Orchestrates the four phase methods below.
    pub(crate) fn run_ui_and_paint(&mut self) {
        // Bail unless every GPU resource is initialized. The phase helpers take
        // `&mut self`, so we clone the cheap Arc-backed device/queue handles up
        // front to avoid holding conflicting borrows of `self` across the calls.
        if self.window.is_none()
            || self.egui_winit_state.is_none()
            || self.wgpu_device.is_none()
            || self.wgpu_queue.is_none()
            || self.wgpu_surface.is_none()
            || self.wgpu_surface_config.is_none()
            || self.egui_renderer.is_none()
        {
            return;
        }
        let device = self.wgpu_device.clone().unwrap();
        let queue = self.wgpu_queue.clone().unwrap();
        // `Arc<Window>` is cheap to clone; owning it here (rather than borrowing
        // `self.window`) frees `self` for the `&mut self` phase methods below and
        // lets `run_egui_pass` take a non-`Option` `&Window`.
        let window = self.window.clone().unwrap();

        // Where this frame's own phases land. Built here, once per frame, for
        // two reasons: it is where the detail level the Action Log currently
        // holds is read, and it is where the events of a frame that ended early
        // (one that could not present, and so never reached `settle`) are
        // dropped rather than charged to the next frame's entries.
        //
        // The clone is what lets the guards below stand around the `&mut self`
        // phase calls: a guard borrowing `self.frame` would conflict with every
        // one of them.
        self.frame = Arc::new(Collector::new(self.state.action_log.detailed_timing()));
        let frame = Arc::clone(&self.frame);

        // Phase 0: refresh the window snapshot, then apply every MCP tool call
        // that has arrived since the last frame. First, ahead of everything
        // else, so a command's effect is in the very frame the agent's request
        // woke: an agent can `set_view` then `screenshot` and get the new view,
        // a window change lands before egui reads the window size for this
        // frame's layout, and the title sync below already reflects a file the
        // agent just opened.
        //
        // The snapshot is taken every frame, not only in frames the endpoint is
        // live for: Panels ▸ Save Layout… reads it, and the normal rectangle it
        // remembers has to be current at the moment the window is maximized
        // (`AppState::observe_window`). An idle viewer renders no frames at all.
        self.state.observe_window(&window);
        // Before the MCP drain, so a completed operation's version is on screen
        // in the frame it landed and an agent's call in that same frame reads
        // the new value rather than the one the worker was handed.
        let polled = self.state.poll_background_tasks();
        // The files dropped on the window since the last frame, opened as one
        // request. Before the drain, so an agent's call in this frame sees
        // the open the drop started.
        if self.state.open_dropped(&mut self.dropped_files) {
            self.egui_ctx.request_repaint();
        }
        for &id in &polled.installed {
            // A bulk edit gives the node a whole new base, so what the panels
            // cached about the geometry describes a value it no longer holds.
            forget_selected(
                Some(id),
                &mut self.image_browser,
                &mut self.image_detail,
                &mut self.track_view,
                &mut self.intrinsics_detail,
            );
        }
        if polled.changed {
            // The operation is still going, or has just landed: either way the
            // next frame has something new to draw.
            self.egui_ctx.request_repaint();
        }
        // The camera model proposal's job lands here, before the drain, so an
        // agent's read in this frame sees the comparison and the answer the
        // worker just brought back (`crate::camera_model_proposal::job`). It
        // is driven before the live evaluation because it goes first among
        // the quiet tasks: in a frame where both are queued into an idle fast
        // queue, it is the one that starts.
        if self.state.drive_camera_model_proposal_job() {
            self.egui_ctx.request_repaint();
        }
        // *Build mipmaps* lands here too, so a run that has ended is
        // forgotten and the next queued, and the panels drawn below show
        // the photographs it made. Between the two above and below, its
        // place among the quiet tasks.
        if self.state.drive_build_mipmaps() {
            self.egui_ctx.request_repaint();
        }
        // The display thumbnail rows awaiting the photographs it answered are
        // read on the rayon pool, and those read are filled in, so the
        // panels drawn below and the frustum atlas show them
        // (`crate::state::thumbnail_fills`).
        if self.state.drive_thumbnail_fills() {
            self.egui_ctx.request_repaint();
        }
        // The bench's live evaluation lands here too, for the same reason
        // (`specs/gui/bench.md` § "Live evaluation").
        if self.state.drive_bench_evaluation() {
            self.egui_ctx.request_repaint();
        }
        // And the Track Table's columns, so a `find_points` call drained below
        // reads the columns the table job just brought back. After those
        // above, because it waits behind them among the quiet tasks.
        if self.state.drive_track_table_columns() {
            self.egui_ctx.request_repaint();
        }
        // And its reference picks, which wait behind its columns.
        if self.state.drive_track_table_picks() {
            self.egui_ctx.request_repaint();
        }
        // After both, so a Surface Tiling Mode sequence sees the step it waits
        // on end, and the evaluation after it land, in the frame they do
        // (`crate::bench::surface_tiling`).
        let tiling = self.state.drive_surface_tiling();
        if let Some(id) = tiling.committed {
            // The commit gave the node a new version, as the Commit button's
            // does, so the panels' caches of its points are dropped.
            forget_selected(
                Some(id),
                &mut self.image_browser,
                &mut self.image_detail,
                &mut self.track_view,
                &mut self.intrinsics_detail,
            );
        }
        if tiling.changed {
            self.egui_ctx.request_repaint();
        }
        #[cfg(feature = "mcp")]
        self.drain_mcp(&window);

        // After the drain, so a selection an agent made in another node than
        // a camera held for Move Camera ends the lock before the frame draws
        // it. The selections the panels and the 3D view make are tended after
        // the pick read-back below.
        self.end_lock_on_selection();

        // After the drain, so a selection an agent moved this frame ends a
        // camera model proposal on the node it left before the panels draw:
        // a step away from the proposal's node applies it, and a proposal
        // whose node has gone or whose version is no longer current is
        // dropped (`crate::camera_model_proposal`).
        if let Some(id) = self.state.tend_camera_model_proposal() {
            forget_selected(
                Some(id),
                &mut self.image_browser,
                &mut self.image_detail,
                &mut self.track_view,
                &mut self.intrinsics_detail,
            );
        }

        // One frame of the proposal's preview blend, after the drain and the
        // proposal's endings, so a preview an agent asked for, or a proposal
        // that just ended, is drawn as it now stands.
        let dt = self.egui_ctx.input(|i| i.stable_dt as f64);
        if self.state.step_camera_model_preview(dt) {
            self.egui_ctx.request_repaint();
        }

        // Keep the window title in step with the loaded file. Compared against
        // the last applied title rather than set unconditionally: `set_title`
        // is a window-manager round-trip, and this runs every frame.
        let title = self.state.window_title();
        if title != self.applied_title {
            window.set_title(&title);
            self.applied_title = title;
        }

        // Camera view is keyed by `ImageRef`, so replacing the loaded file
        // leaves it pointing at a reconstruction that is no longer in the
        // scene. Drop it rather than let it address nothing (the spec's
        // "clears any camera-view state pointing into it" on node removal).
        if self
            .viewer_3d
            .camera_view
            .as_ref()
            .is_some_and(|cv| self.state.node(cv.image.recon).is_none())
        {
            self.viewer_3d.camera_view = None;
        }

        // Ensure scene texture and pipeline match the 3D panel size
        let [pw, ph] = self.viewer_3d.panel_size;
        if pw > 0 && ph > 0 {
            let renderer = self.egui_renderer.as_mut().unwrap();
            self.scene_renderer.ensure_size(&device, renderer, pw, ph);
        }

        // Phase 1: sync all GPU buffers/uniforms from the current app state.
        //
        // When this began is what divides the log entries this frame can time
        // from the ones that have to wait for the next: an entry written before
        // it has its uploads and its draw in this frame, and one written after
        // it -- everything the egui pass handles -- does not. See
        // `ActionLog::settle`.
        let uploads_began = Instant::now();
        self.prepare_uploads(&device, &queue, &frame);

        // Phase 2: render the 3D scene into the offscreen texture. The encoder is
        // created here (not inside `render_scene`) because it is shared with the
        // egui pass below — both run in the same submission.
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("render encoder"),
        });
        {
            let _phase = frame.phase("scene render");
            self.render_scene(&device, &queue, &mut encoder);
        }

        // Phase 3: run the egui/dock UI, publish accessibility, and tessellate.
        // `egui_winit::State` is not `Clone` and `run_egui_pass` needs it `&mut`,
        // so move it out of `self` for the call and restore it afterward — this
        // hands the phase method a non-`Option` `&mut State` rather than relying
        // on it to re-unwrap a field the top-of-function guard already checked.
        let mut egui_winit_state = self.egui_winit_state.take().unwrap();
        // A camera-view step the pass records is drawn by the next frame's
        // uploads, so a step that has its photograph kept lands at once
        // rather than with the next event.
        let switching_before = self.viewer_3d.switching_to().cloned();
        // `mut` only so the delta can be `clear`ed once handled: since epaint
        // 0.36 a `TexturesDelta` debug-asserts on drop that nothing was left
        // unapplied, and every path out of this function below has to say so.
        let (clipped_primitives, mut textures_delta, pixels_per_point) = {
            // The guard is handed to the pass as well as timing it: a panel
            // body that reads a `.sift` file off disk reports under this
            // phase, which is where it happened.
            let phase = frame.phase("egui pass");
            self.run_egui_pass(&window, &mut egui_winit_state, &phase)
        };
        self.egui_winit_state = Some(egui_winit_state);
        if self
            .viewer_3d
            .switching_to()
            .is_some_and(|target| Some(target) != switching_before.as_ref())
        {
            self.egui_ctx.request_repaint();
        }

        // A widget listing needs this frame's layout and not its pixels, so it
        // is answered here rather than after the present.
        #[cfg(feature = "mcp")]
        self.resolve_mcp_widgets();

        // After the pass, which is where this frame's steps were applied: a
        // change of a control in this frame's panels queues the proposal's
        // job on the new inputs in the same frame, ahead of the evaluation
        // below, as above.
        if self.state.drive_camera_model_proposal_job() {
            self.egui_ctx.request_repaint();
        }

        // The panels drew this frame and queued the photographs whose
        // mipmaps they wait on, so *Build mipmaps* is queued in the same
        // frame, after the proposal's job and ahead of the evaluation, its
        // place among the quiet tasks (`crate::state::build_mipmaps`).
        if self.state.drive_build_mipmaps() {
            self.egui_ctx.request_repaint();
        }

        // A step that changed an input to a bench track's evaluation queues
        // the evaluation of the new inputs in the same frame. The tool calls
        // drained above are covered by this call as well.
        if self.state.drive_bench_evaluation() {
            self.egui_ctx.request_repaint();
        }

        // The Track Table drew this frame and said which node it shows, so
        // its table job is queued for that node in the same frame.
        if self.state.drive_track_table_columns() {
            self.egui_ctx.request_repaint();
        }
        // And the reference picks for the rows it drew once its scroll
        // stopped.
        if self.state.drive_track_table_picks() {
            self.egui_ctx.request_repaint();
        }

        // A refusal the person at the window just walked into brings the
        // Action Log forward, so the sentence saying why is on the screen
        // rather than in a hidden tab. Here because the dock is back in the
        // state and this frame's arrangement is already drawn: the panel moves
        // for the next frame, which the repaint below asks for.
        if self.state.surface_failed_user_action() {
            self.egui_ctx.request_repaint();
        }

        // --- Acquire the surface, encode the egui pass, submit, and present. ---
        let renderer = self.egui_renderer.as_mut().unwrap();

        // Apply egui's texture set-deltas now, before acquiring the surface. Doing
        // this unconditionally keeps the renderer's texture set in sync with the
        // egui context even on frames we cannot present (see below); otherwise a
        // skipped `set` makes a later partial update panic with "texture has not
        // been allocated yet".
        for (id, image_deltas) in &textures_delta.set {
            // egui batches a frame's deltas per texture; they are ordered
            // and must be applied in sequence (a full `set` followed by partial
            // patches on top of it).
            for image_delta in image_deltas {
                renderer.update_texture(&device, &queue, *id, image_delta);
            }
        }

        let surface = self.wgpu_surface.as_ref().unwrap();
        let surface_config = self.wgpu_surface_config.as_ref().unwrap();

        // Acquire the surface texture only now, after the egui pass above has
        // already published the AccessKit tree via handle_platform_output. A
        // window that can't present its surface — e.g. occluded / off-screen on
        // a headless CI runner — still updates its accessibility tree each
        // frame; we just skip the GPU submit and present. Free released egui
        // textures before returning so the renderer stays in sync.
        let output = match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(output)
            | wgpu::CurrentSurfaceTexture::Suboptimal(output) => output,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                surface.configure(&device, surface_config);
                for id in &textures_delta.free {
                    renderer.free_texture(id);
                }
                textures_delta.clear();
                return;
            }
            other => {
                log::error!("wgpu surface error: {:?}", other);
                for id in &textures_delta.free {
                    renderer.free_texture(id);
                }
                textures_delta.clear();
                return;
            }
        };
        let view = output.texture.create_view(&Default::default());

        let screen_descriptor = eframe::egui_wgpu::ScreenDescriptor {
            size_in_pixels: [surface_config.width, surface_config.height],
            pixels_per_point,
        };

        // Update buffers and render (encoder was created earlier for the scene pass)
        let user_cmd_bufs = renderer.update_buffers(
            &device,
            &queue,
            &mut encoder,
            &clipped_primitives,
            &screen_descriptor,
        );

        let render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("egui render pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.1,
                        g: 0.1,
                        b: 0.12,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        renderer.render(
            &mut render_pass.forget_lifetime(),
            &clipped_primitives,
            &screen_descriptor,
        );

        // The frame the human is about to see, copied off the surface for a
        // pending `screenshot` of the window or of a panel. Here and nowhere
        // else: after the egui pass, so the picture has every panel in it, and
        // before the present, because a surface texture handed back to the
        // presentation engine is no longer readable. Nothing is encoded in a
        // frame with no such screenshot waiting.
        #[cfg(feature = "mcp")]
        let surface_copy = self.encode_screenshot_copy(&device, &mut encoder, &output.texture);

        // Submit. Scoped so the phase closes before the settle below reads the
        // frame's events, which is the one ordering constraint here: a present
        // still open would be a present nothing had recorded.
        {
            let _phase = frame.phase("present");
            let mut cmd_bufs: Vec<wgpu::CommandBuffer> = user_cmd_bufs;
            cmd_bufs.push(encoder.finish());
            queue.submit(cmd_bufs);
            queue.present(output);
        }

        // The frame is on its way to the screen, so every action it drew is
        // done being waited on: each of those log entries learns what it cost,
        // and inherits what this frame spent showing it.
        self.state.action_log.settle(uploads_began, frame.take());

        // Phase 4: apply hover/selection from the 5x5 depth + pick readback.
        self.process_pick_readback(&device);

        // After every selection this frame made, in the panels and in the 3D
        // view, so one in another node than a camera held in hand ends the
        // lock. The frame has been presented with the lock still drawn, so a
        // lock ended here asks for the next frame.
        if self.end_lock_on_selection() {
            self.egui_ctx.request_repaint();
        }

        // Phase 5: answer the MCP calls that were waiting on this frame having
        // happened. After the present, so what is read back is the image the
        // human is looking at right now.
        #[cfg(feature = "mcp")]
        self.resolve_mcp_deferred(&device, &queue, surface_copy);

        // Free textures released by egui this frame.
        let renderer = self.egui_renderer.as_mut().unwrap();
        for id in &textures_delta.free {
            renderer.free_texture(id);
        }
        textures_delta.clear();
    }

    /// Phase 1: upload/refresh all GPU buffers and uniforms from app state —
    /// point cloud, frustum geometry + colors, track rays, camera-view
    /// background image, adaptive clip planes, and per-frame camera uniforms.
    ///
    /// Everything node-shaped here is a loop over `state.scene`, keyed by
    /// `ReconId`. The scene still holds at most one node (phase 3 lifts that),
    /// so the loops run once — but the renderer no longer assumes it.
    ///
    /// The five uploads the frame names sit under one `uploads` phase, and each
    /// says what it did as well as what it cost: an upload that kept what the
    /// GPU already held and one that rewrote it in no time both read `<1 ms`,
    /// and the note is the only thing that tells them apart. Three of them are
    /// handed their own phase and open detail stages under it, which is where
    /// a surprising number gets its second question answered.
    fn prepare_uploads(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, frame: &Collector) {
        let uploads = frame.phase("uploads");
        // A node that has left the scene takes its GPU bundle with it.
        let scene = &self.state.scene;
        self.scene_renderer
            .retain_nodes(|id| scene.iter().any(|n| n.id == id));

        // A camera-view step moves the camera here, in the frame its
        // photograph lands in the texture, before anything below reads the
        // pose or the image looked through.
        settle_camera_view(
            &mut self.viewer_3d,
            &self.state,
            &mut self.scene_renderer,
            (device, queue),
            &self.egui_ctx,
        );
        let hidden_image = self.viewer_3d.camera_view.as_ref().map(|cv| cv.image);

        // Per-node data upload, keyed on the identity of the node's base.
        //
        // A load or a bulk edit hands the node a base the renderer
        // has not seen, and the three uploads below run. A point edit leaves
        // the base the same `Arc`, so none of them does: what it changed is the
        // version's deleted set, which reaches the shaders as the mask written
        // at the end of each iteration. See `specs/gui/document-model.md`.
        let mut uploaded_any = false;
        let mut arrived_any = false;
        // The HUD's Colour Correction box, before any atlas is written, so a
        // node uploaded this frame is written in the colours it is drawn in.
        self.scene_renderer.patch_colour_correction = self.state.patch_colour_correction;
        for i in 0..self.state.scene.len() {
            let node = &self.state.scene[i];
            let id = node.id;
            let base = std::sync::Arc::clone(&node.edited().base);
            if self.scene_renderer.base_changed(id, &base) {
                // A node arriving in the scene and a node whose base an edit
                // replaced are the same upload, and are told apart only here:
                // the scene scale below is derived for the first but not the
                // second. See `has_uploaded_base`.
                arrived_any |= !self.scene_renderer.has_uploaded_base(id);
                let recon = node.recon();
                {
                    let mut phase = uploads.phase("points");
                    let did = self.scene_renderer.upload_points(device, id, recon, &phase);
                    note_upload(&mut phase, did, "point", "points");
                }
                {
                    let mut phase = uploads.phase("thumbnails");
                    let did = self.scene_renderer.upload_thumbnails(
                        device,
                        queue,
                        id,
                        recon,
                        node.display_thumbnails.as_ref(),
                        &phase,
                    );
                    note_upload(&mut phase, did, "image", "images");
                }
                {
                    let mut phase = uploads.phase("patch atlas");
                    let did = self
                        .scene_renderer
                        .upload_patches(device, queue, id, recon, &phase);
                    note_upload(&mut phase, did, "tile", "tiles");
                }
                self.scene_renderer.set_uploaded_base(id, base);
                uploaded_any = true;
            } else if self
                .scene_renderer
                .thumbnails_changed(id, node.display_thumbnails.as_ref())
            {
                // Rows filled in after the open: the atlas keeps its texture
                // and only their cells are written again.
                let mut phase = uploads.phase("thumbnails");
                let did = self.scene_renderer.upload_thumbnails(
                    device,
                    queue,
                    id,
                    node.recon(),
                    node.display_thumbnails.as_ref(),
                    &phase,
                );
                note_upload(&mut phase, did, "image", "images");
            }
            // The overlay's additions are the other half of the same question,
            // and are keyed on the addition set rather than on the base: a base
            // change empties them, and a point edit that adds a point rebuilds
            // only them. The mask below covers both.
            let edited = node.edited();
            if self.scene_renderer.additions_changed(id, edited) {
                self.scene_renderer
                    .upload_additions(device, queue, id, edited);
                uploaded_any = true;
            }
            // The atlases' colours: a tick of the Colour Correction box, or a
            // colour model the node's version holds that the atlases were not
            // written through, rewrites them before anything is drawn. After
            // the uploads above, which write a new base or addition set
            // through the current model already.
            {
                let mut phase = uploads.phase("patch colour");
                match self
                    .scene_renderer
                    .follow_patch_colour(queue, id, edited, &phase)
                {
                    // On almost every frame nothing changed, and a row of
                    // that would be noise, as the deleted mask's is.
                    Uploaded::Reused => phase.cancel(),
                    did => note_upload(&mut phase, did, "tile", "tiles"),
                }
            }
            // The points a camera being moved observes are drawn in the hover
            // tint for the lock's duration: they are the ones the commit will
            // move, and telling them from the fixed ones is the whole of what
            // the reviewer is steering by.
            //
            // The eraser brush's marks go beside them: the points its stroke
            // has painted, and the points under its circle before a press.
            let mut marks = crate::scene_renderer::PointMarks::none();
            if let Some(lock) = self.viewer_3d.camera_lock.as_ref() {
                if lock.image.recon == id {
                    marks.highlighted = &lock.highlighted;
                }
            }
            let (painted, under_brush) = self.viewer_3d.brush_marks(id);
            if let Some(painted) = painted {
                marks.painted = painted;
            }
            if let Some(under_brush) = under_brush {
                marks.under_brush = under_brush;
            }
            // The Track Table's filter, on the node it shows and only with a
            // kept set built for the version in view: point indexes can shift
            // across an edit, so until the table's new rows land every point
            // is drawn (`crate::filter_3d`).
            if let Some(filter) = self.state.filter_3d.as_ref().filter(|f| f.node == id) {
                let document = node.history.current_version().document_serial;
                if let Some(kept) = filter.kept_for(document) {
                    marks.kept = Some(kept);
                    marks.filter_hides = filter.mode == crate::filter_3d::Filter3dMode::Hide;
                }
            }
            let mut phase = uploads.phase("deleted mask");
            let written = self.scene_renderer.update_point_mask(
                queue,
                id,
                &node.edited().deleted_points,
                marks,
            );
            if written == 0 {
                // Unlike the three above, this runs on every frame rather than
                // when something decided to upload, and the usual answer is
                // that the mask already says what the version says. A row of
                // that under every entry would be noise, and a phase that
                // wrote nothing is a phase that did not run.
                phase.cancel();
            } else {
                note_upload(&mut phase, Uploaded::Built(written), "entry", "entries");
            }
        }

        // The camera model proposal's preview: its buffers on its node, after
        // the uploads above so a base that changed this frame is the one the
        // rows are checked against, and its blend into the node's uniforms
        // below.
        {
            let draw = self.state.camera_model_preview_draw();
            self.scene_renderer.set_preview(device, draw.as_ref());
        }

        // Mirror each node's Scene-panel display state onto its bundle. After
        // the uploads above, so a node loaded this frame already has a bundle
        // to carry it. This is how effective visibility, the interaction cursor
        // and the tint reach the draw loop and the per-recon uniform write: the
        // renderer ANDs these with the global HUD toggles and never looks at
        // the scene itself.
        //
        // `visible` is the one composed value: the node's own eye AND the
        // scene's solo override, resolved here by `scene::is_visible` so the
        // draw filter, the bounds union and the stats overlay are all reading
        // the same rule rather than three copies of it.
        //
        // The node transform rides along in the same sync: from the bundle it
        // becomes the per-recon `model` matrix, scales the node's splat size,
        // and moves its bounding sphere into the union.
        let mut transform_changed = false;
        {
            let renderer = &mut self.scene_renderer;
            let solo = self.state.solo;
            for node in &self.state.scene {
                renderer.set_node_display(
                    node.id,
                    NodeDisplay::of(node, solo, self.state.patch_opacity),
                );
                // Setting or resetting a transform is a world-space change, so
                // it re-derives `length_scale` and re-sizes frustum geometry
                // exactly as a fresh upload does. The mirror is where that is
                // noticed: what the bundle held is what was last drawn.
                transform_changed |= renderer.set_node_transform(node.id, node.transform().clone());
            }
        }

        // `length_scale` is global and re-derived from the union of the loaded
        // nodes, on the two occasions that give the viewer no scale to keep: a
        // node arriving, which brings data nothing has been sized against yet,
        // and a transform, which is a change of the world the scale is measured
        // in. An edit is neither. A bulk edit hands its node a new base and so
        // reaches the upload phase exactly as a load does, but the viewer has
        // been looking at that node all along -- re-deriving here would throw
        // away the scene scale the user set, which is a view preference and not
        // a property of the data. Frustum geometry below depends on the value,
        // so it has to settle before that upload.
        if arrived_any || transform_changed {
            if let Some(seed) = self.scene_renderer.length_scale_seed() {
                crate::viewer_3d::display::seed_length_scale(&mut self.state, seed);
            }
        }

        // Re-upload frustum geometry if length_scale or frustum_size_multiplier
        // changed — including the change a fresh upload just made.
        let geometry_changed = uploaded_any
            || transform_changed
            || self.state.length_scale != self.prev_frustum_length_scale
            || self.state.frustum_size_multiplier != self.prev_frustum_size_multiplier;
        // The selected point lights the frustums of the images that observe it,
        // and that track is the *version's* rather than the index's -- so this
        // asks what the track rays ask: the point, and the identity of the value
        // it is read out of. A retriangulation of every point renumbers nothing
        // and can leave a track observed from a different set of images, which a
        // comparison of the selection alone reads as no change at all.
        let point_source = selected_point_source(&self.state);
        let point_selection_changed = point_source != self.prev_selected_point;
        let colors_changed = self.state.selected_image != self.prev_selected_image
            || self.state.selected_camera != self.prev_selected_camera
            || point_selection_changed
            || hidden_image != self.prev_hidden_image;
        if geometry_changed || colors_changed {
            for node in &self.state.scene {
                let id = node.id;
                if geometry_changed {
                    // Frustum stubs are built in the node's own coordinates and
                    // then scaled by its `model` matrix, so the length passed in
                    // is divided by the node's scale — what reaches the screen
                    // is `length_scale` in *world* units, whatever frame the
                    // node was solved in.
                    let scale = node.transform().scale as f32;
                    let node_length_scale = if scale > 0.0 && scale.is_finite() {
                        self.state.length_scale / scale
                    } else {
                        self.state.length_scale
                    };
                    self.scene_renderer.upload_frustums(
                        device,
                        id,
                        node.recon(),
                        node_length_scale,
                        self.state.frustum_size_multiplier,
                    );
                }
                // Colors index the owning node's own buffer, so these stay
                // local indices.
                let track_images = dock::compute_track_images(&self.state, node);
                let sibling_images =
                    crate::scene::camera_sibling_images(node, self.state.selected_camera);
                self.scene_renderer.update_frustum_colors(
                    queue,
                    id,
                    node.recon().image_set.images.len(),
                    self.state.selected_image_in(id),
                    hidden_image.and_then(|h| h.index_in(id)),
                    &track_images,
                    &sibling_images,
                );
            }
            self.prev_frustum_length_scale = self.state.length_scale;
            self.prev_frustum_size_multiplier = self.state.frustum_size_multiplier;
            self.prev_selected_image = self.state.selected_image;
            self.prev_selected_camera = self.state.selected_camera;
            self.prev_selected_point = point_source;
            self.prev_hidden_image = hidden_image;
        }

        // Write or empty the track rays' region of the overlay ribbon store when
        // what they were built from changes, or when a transform moved the node
        // the selection lives in; any other frame writes nothing for them.
        sync_track_rays(
            &mut self.state,
            &mut self.scene_renderer,
            &mut self.prev_ray_source,
            transform_changed,
            (device, queue),
            &uploads,
        );

        // The focused item, as the figure the 3D viewer built out of
        // what the dock handed it. Handed over every frame and written only
        // when it differs from the figure last written: nothing in it depends
        // on the camera, the arrowhead's barbs turning to face the eye in the
        // shader, so a frame that changed only the view writes nothing.
        self.scene_renderer
            .upload_bench_track(device, queue, self.viewer_3d.bench_figure.as_ref());
        // The measurements' rings, dots and lines, only when the 3D viewer
        // built them again: nothing in them depends on the camera, so a frame
        // that changed only the view writes nothing.
        if let Some(instances) = self.viewer_3d.measurement_upload.take() {
            self.scene_renderer
                .upload_measurements(device, queue, &instances);
        }
        // The edges' pieces, likewise.
        if let Some(instances) = self.viewer_3d.edges.take_upload() {
            self.scene_renderer.upload_edges(device, queue, &instances);
        }

        // Upload/clear background image for camera view mode. The background is
        // a singleton too, serving the camera view's own node — whose transform
        // the uniform update below needs, the mesh being built in that node's
        // own coordinates.
        let bg_transform =
            match hidden_image.and_then(|image| Some((image, self.state.node(image.recon)?))) {
                Some((image, node)) => {
                    // While a camera is in hand the photograph is rigidly
                    // attached to it, so the mesh -- built around the *stored*
                    // pose -- is turned by the model matrix instead of rebuilt.
                    let transform = crate::camera_lock::background_transform(&self.viewer_3d, node)
                        .unwrap_or_else(|| node.transform().clone());
                    // The photograph's layout and level come from the
                    // photograph cache, read on the rayon pool on a miss and
                    // never on this thread, at any budget.
                    let path = crate::state::photograph_path(node.recon(), image.index());
                    let source = path.as_deref().map(|path| crate::state::PhotographSource {
                        cache: &self.state.photographs,
                        requests: &self.state.photograph_requests,
                        path,
                    });
                    let ctx = &self.egui_ctx;
                    self.scene_renderer.upload_bg_image(
                        device,
                        queue,
                        node.recon(),
                        image,
                        || {
                            source.map_or(crate::state::DisplayLayout::Unreadable, |source| {
                                crate::state::display_layout(source, ctx)
                            })
                        },
                        |layout, level| {
                            source.map_or(crate::state::DisplayLevel::Unreadable, |source| {
                                crate::state::display_level(source, layout, level, ctx)
                            })
                        },
                    );
                    Some(transform)
                }
                None => {
                    self.scene_renderer.clear_bg_image();
                    None
                }
            };

        // Update adaptive clip planes from the union of the loaded nodes'
        // bounds. Uses time-based smoothing so transitions are frame-rate
        // independent.
        if !self.state.scene.is_empty() {
            let dt = self.egui_ctx.input(|i| i.stable_dt as f64);
            let (center, radius) = self.scene_renderer.scene_bounds();
            self.viewer_3d.camera.update_clip_planes(center, radius, dt);
        }

        // Update camera uniforms for the current frame. Selection and hover go
        // in as refs: the renderer knows each node's pick base, so it is the
        // one place that can turn a ref into the global index the shaders
        // compare against.
        let target_radius = self.state.target_size_multiplier
            * self.viewer_3d.target_indicator_radius_scale
            * self.state.length_scale;
        self.scene_renderer.update_uniforms(
            queue,
            &self.viewer_3d.camera,
            self.state.point_size_log2,
            self.state.infinity_point_px,
            self.state.show_points_at_infinity,
            self.state.edl_line_thickness,
            self.viewer_3d.supernova_view_pos,
            self.viewer_3d.supernova_active,
            target_radius,
            self.viewer_3d.supernova_time,
            self.state.selected_point,
            self.viewer_3d
                .hover_highlight(self.state.hovered_point, self.state.selected_point),
            self.state
                .hovered_image
                .filter(|h| self.state.selected_image != Some(*h)),
            self.state.patch_size_log2,
            self.state.patch_opacity,
            self.state.patch_alpha_cutoff,
            self.state.patch_view_direction,
            self.viewer_3d.overlay_view.pixels_per_point,
            self.viewer_3d.camera_view.is_some(),
        );

        // Update background image uniforms every frame in camera view (viewport
        // resize or free-look rotation changes the view_proj). Writing the node
        // transform here rather than baking it into the mesh is what keeps an
        // `Align to…` while camera view is open from leaving a stale background.
        if let Some(transform) = bg_transform.filter(|_| self.viewer_3d.camera_view.is_some()) {
            self.scene_renderer
                .update_bg_image_uniforms(queue, &self.viewer_3d.camera, &transform);
        }
    }

    /// Phase 2: encode the 3D scene render passes (scene, target indicator,
    /// track rays, measurements and bench figure) and the depth/pick readback
    /// copies into
    /// `encoder`.
    fn render_scene(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let in_camera_view = self.viewer_3d.camera_view.is_some();

        // Render the 3D scene to the offscreen texture
        self.scene_renderer.render(
            encoder,
            self.state.show_points,
            self.state.show_camera_images,
            in_camera_view,
        );

        // Render target indicator (after EDL pass, blended onto EDL output)
        if self.viewer_3d.target_indicator_visible {
            let target = self.viewer_3d.camera.target();
            let target_pos = [target.x as f32, target.y as f32, target.z as f32];
            let world_up = self.viewer_3d.camera.world_up;
            let world_up_f32 = [world_up.x as f32, world_up.y as f32, world_up.z as f32];
            self.scene_renderer.update_target_uniforms(
                queue,
                &self.viewer_3d.camera,
                target_pos,
                self.viewer_3d.target_indicator_rotation as f32,
                world_up_f32,
                self.viewer_3d.target_indicator_alpha_scale,
                self.state.target_size_multiplier * self.viewer_3d.target_indicator_radius_scale,
                self.state.target_fog_multiplier,
                self.state.length_scale,
            );
            self.scene_renderer.render_target_indicator(encoder);
        }

        // The measurements into their own layer, which the 3D view paints
        // over the scene texture, and then the track rays and the focused
        // item, last of the post-EDL passes onto it: the focused item is the
        // thing being worked on, so nothing else the scene texture holds is
        // over it. While the proposal's preview has moved the selected point
        // off its stored position the rays, which end there, are left out.
        self.scene_renderer.update_bench_track_uniforms(
            queue,
            &self.viewer_3d.camera,
            self.viewer_3d.overlay_view,
        );
        self.scene_renderer
            .render_bench_track(encoder, !self.state.preview_hides_track_rays());

        // A region of the pick buffer, when the viewport asked for one last
        // frame. It replaces the 5×5 hover read rather than adding to it: the
        // 5×5 copy below runs beside it only for a click waiting on its pick.
        let region = self.viewer_3d.pick_region_request.take();
        if let Some(rect) = region {
            self.scene_renderer.copy_pick_region(device, encoder, rect);
        }

        // Copy 5x5 depth + pick region under the mouse (shared by hover + click),
        // or under a right-click that waits on its pick there.
        if region.is_none()
            || self.viewer_3d.pending_click.is_some()
            || self.viewer_3d.awaits_menu_pick()
        {
            if let Some([px, py]) = self.viewer_3d.readback_pixel() {
                self.scene_renderer.copy_readback_region(encoder, px, py);
            }
        }
    }

    /// Phase 3: run the egui/dock UI for this frame, publish the AccessKit tree
    /// via `handle_platform_output`, and tessellate. Returns the tessellated
    /// primitives, the frame's texture deltas, and the pixels-per-point scale.
    fn run_egui_pass(
        &mut self,
        window: &Arc<Window>,
        egui_winit_state: &mut EguiWinitState,
        progress: &Progress<'_>,
    ) -> (Vec<egui::ClippedPrimitive>, egui::TexturesDelta, f32) {
        // The Panels menu's Save and Load carry the window's placement as well
        // as the panels, so the menu body is drawn with a host. A clone of the
        // frame's `Arc<Window>`, which is what `WindowHost` is implemented for.
        let mut window_host = window.clone();
        let scene_texture_id = self.scene_renderer.texture_id();
        self.viewer_3d.measurement_texture = self.scene_renderer.measurement_texture_id();
        let hover_depth = self.scene_renderer.hover_depth();
        let hover_pick = self.scene_renderer.hover_pick();

        // Before the pass, so that fonts a finished search installs are in
        // place for this frame's text.
        self.system_fonts.update(&self.egui_ctx, &mut self.state);

        let mut raw_input = egui_winit_state.take_egui_input(window);

        // An agent's `click`, `hover`, `drag`, `scroll`, `press_key` or
        // `type_text`: the next step's events, behind the real mouse and
        // keyboard's, before anything below reads the frame's modifiers.
        #[cfg(feature = "mcp")]
        self.feed_mcp_input(&mut raw_input.events);

        // Gather gesture events
        #[cfg(target_os = "windows")]
        let (gesture_events, diagnostics) = self
            .gesture_handler
            .as_ref()
            .map(|h| {
                let events = h.poll_events();
                if !events.is_empty() {
                    self.egui_ctx.request_repaint();
                }
                (events, Some(h.get_diagnostics()))
            })
            .unwrap_or_default();
        #[cfg(not(target_os = "windows"))]
        let (gesture_events, diagnostics) = (Vec::new(), None);

        #[cfg(target_os = "windows")]
        let handler_ok = self.gesture_handler.is_some();
        #[cfg(not(target_os = "windows"))]
        let handler_ok = false;

        // Hand the DM pan on to egui as a scroll event as well, so the panels
        // built out of plain `ScrollArea`s scroll under a two-finger gesture —
        // DM having swallowed the contacts, no wheel event reaches egui by
        // itself. `ScrollInput` below keeps the DM-driven panels from reading
        // it a second time.
        //
        // The modifiers are the ones this frame's input carries, falling back
        // to the state egui already holds: `RawInput` has no modifier field,
        // only the `ModifiersChanged` events that move it.
        let modifiers = raw_input
            .events
            .iter()
            .rev()
            .find_map(|event| match event {
                egui::Event::ModifiersChanged(modifiers) => Some(*modifiers),
                _ => None,
            })
            .unwrap_or_else(|| self.egui_ctx.input(|i| i.modifiers));
        raw_input
            .events
            .extend(platform::gesture_scroll_events(&gesture_events, modifiers));

        let app_state = &mut self.state;
        let viewer_3d = &mut self.viewer_3d;
        let scene_graph = &mut self.scene_graph;
        let image_browser = &mut self.image_browser;
        let image_detail = &mut self.image_detail;
        let track_view = &mut self.track_view;
        let track_table = &mut self.track_table;
        let annotation_view = &mut self.annotation_view;
        let intrinsics_detail = &mut self.intrinsics_detail;
        let colour_model = &mut self.colour_model;

        // Both close paths are collected here rather than acted on in the menu
        // closure, because a dirty node turns either of them into a question
        // first and the answer arrives on a later frame.
        let mut requests = UiRequests::default();

        let keyboard_taken = self.egui_ctx.egui_wants_keyboard_input();
        let full_output = self.egui_ctx.run_ui(raw_input, |root_ui| {
            // Accumulate scroll events once per frame, with DM-aware suppression.
            let scroll_input = platform::ScrollInput::from_ctx(
                root_ui.ctx(),
                handler_ok && !gesture_events.is_empty(),
            );

            {
                let mut parts = UiParts {
                    app_state,
                    viewer_3d,
                    image_browser,
                    image_detail,
                    track_view,
                    intrinsics_detail,
                };
                // Before anything else reads Escape, which turns Add vertices
                // off and does nothing else then.
                parts.app_state.settle_adding_vertices();
                parts.app_state.escape_adding_vertices(
                    root_ui.ctx(),
                    keyboard_taken,
                    parts.image_detail,
                    parts.viewer_3d,
                );
                menu::show(root_ui, &mut parts, &mut requests, &mut window_host);
                menu::shortcuts(root_ui, &mut parts);
                modals::show(root_ui, &mut parts, &mut requests);
            }

            egui::CentralPanel::default().show(root_ui, |ui| {
                // `TabContext` holds `&mut AppState` while `DockArea` needs the
                // dock mutably, and `AppState::dock` would make those one
                // borrow. So the frame takes the dock *out* of the state for
                // the duration of the call and puts it straight back — two
                // pointer swaps. Nothing inside a tab body reads `state.dock`,
                // and nothing may: a tab that needs a layout operation reports
                // it in its response struct and the frame applies it after.
                let mut dock = std::mem::replace(&mut app_state.dock, DockState::new(Vec::new()));
                // Track View asks for the viewed track again when it draws, so
                // a frame in which it is hidden leaves none current and the
                // live evaluation drops it (`crate::bench::viewed`).
                // A selected annotation the version on screen no longer holds
                // is cleared before any panel reads it.
                app_state.prune_selected_annotation();
                app_state.hide_viewed_track();
                // The Track Table says which node it shows when it draws, for
                // the same reason: a frame in which it is hidden asks its table
                // job for nothing (`crate::track_table_panel::job`).
                app_state.hide_track_table();
                let mut tab_context = TabContext {
                    state: app_state,
                    viewer_3d,
                    scene_graph,
                    image_browser,
                    image_detail,
                    track_view,
                    track_table,
                    annotation_view,
                    intrinsics_detail,
                    colour_model,
                    frame: *progress,
                    scene_texture_id,
                    hover_depth,
                    hover_pick,
                    gesture_events: &gesture_events,
                    scroll_input: &scroll_input,
                    diagnostics,
                    handler_ok,
                };
                DockArea::new(&mut dock).show_inside(ui, &mut tab_context);
                app_state.tab_bars.after_dock(&mut dock, ui.ctx());
                app_state.dock = dock;
                app_state.forget_unowned_hover();
                // The Track Table's filter of the 3D view holds while the
                // table is open behind another tab, and goes with a close.
                let table_open = app_state.is_panel_open(dock::Tab::TrackTable);
                track_table.after_dock(app_state, table_open);
                // The tab responses that end in a layout operation are applied
                // here, with the dock back in the state: the three panels' point
                // gestures (Edit on Bench raises Track View), Image Detail's
                // *Start cluster on the bench here*, the Scene tree's
                // double-click on a Bench row, and a double-click on a row
                // that names a point, each of which raises Track View.
                // Applied inside a tab body the raise would land on the
                // placeholder dock and be overwritten by the line above.
                if let Some(request) = viewer_3d.point_menu.take() {
                    app_state.apply_point_gesture(request, dock::Tab::Viewer3D);
                }
                // The patch menu's reframe records its own outcome, refusals
                // included.
                if let Some((id, mode)) = viewer_3d.patch_menu.take() {
                    let _ = app_state.reframe_on_patch(id, mode);
                }
                if let Some(request) = image_detail.take_point_gesture() {
                    app_state.apply_point_gesture(request, dock::Tab::ImageDetail);
                }
                if let Some(request) = track_table.take_point_gesture() {
                    app_state.apply_point_gesture(request, dock::Tab::TrackTable);
                }
                // Either panel's Save Patch..., once the gesture has selected
                // the point, and Track View's Save/Load Patch...: the native
                // dialogs are modal, so they are put up here, outside every tab
                // body.
                if let Some(request) = app_state.take_save_patch_request() {
                    save::save_patch_with_dialog(app_state, request);
                }
                if let Some(id) = app_state.take_load_patch_request() {
                    save::load_patch_with_dialog(app_state, id);
                }
                // A double-click on a tracked feature also moves the 3D
                // viewport's target onto the point, turning to it first when
                // it is far from the middle of the viewport; a point at
                // infinity is turned toward.
                if let Some(point) = image_detail.take_target_point() {
                    let current_time = ui.input(|i| i.time);
                    turn_and_move_onto(
                        viewer_3d,
                        crate::scene::world_point(&app_state.scene, point),
                        current_time,
                    );
                }
                if let Some((image, pixel)) = image_detail.take_cluster_start() {
                    app_state.start_cluster_here(image, pixel);
                }
                if let Some((image, [x, y])) = image_detail.take_measurement_start() {
                    app_state.start_measurement_here(
                        image,
                        [f64::from(x), f64::from(y)],
                        dock::Tab::ImageDetail,
                    );
                }
                if let Some((image, [x, y])) = image_detail.take_edge_start() {
                    app_state.new_edge_here(image, [f64::from(x), f64::from(y)]);
                }
                if let Some((id, on)) = annotation_view.take_add_vertices() {
                    app_state.toggle_adding_vertices(id, on);
                }
                if let Some((id, position)) = scene_graph.take_bench_edit() {
                    let current_time = ui.input(|i| i.time);
                    apply_bench_edit(app_state, viewer_3d, id, position, current_time);
                }
                // A double-click on a row that names a point, in either panel
                // that has such rows.
                if let Some(point) = scene_graph.take_point_open() {
                    let current_time = ui.input(|i| i.time);
                    apply_point_open(
                        app_state,
                        viewer_3d,
                        point,
                        dock::Tab::SceneGraph,
                        current_time,
                    );
                }
                if let Some(point) = track_table.take_point_open() {
                    let current_time = ui.input(|i| i.time);
                    apply_point_open(
                        app_state,
                        viewer_3d,
                        point,
                        dock::Tab::TrackTable,
                        current_time,
                    );
                }
                if let Some(annotation) = scene_graph.take_annotation_open() {
                    let current_time = ui.input(|i| i.time);
                    apply_annotation_open(app_state, viewer_3d, annotation, current_time);
                }
                // A double-click on the Colour Model row, whose click has
                // selected the reconstruction the panel follows.
                if scene_graph.take_colour_model_open().is_some() {
                    app_state.show_panel_beside(dock::Tab::ColourModel, dock::Tab::SceneGraph);
                }
                // The Colour Model panel's *List in Track Table*.
                if let Some(bounds) = colour_model.take_term_list() {
                    list_terms(app_state, bounds);
                }
                // A Camera Intrinsics row's `Switch Camera Model…`, which
                // raises the Camera Intrinsics panel on the proposal.
                if let Some(camera) = scene_graph.take_switch_camera_model() {
                    let moved = crate::camera_model_proposal::open_in_window(
                        viewer_3d, app_state, camera, true,
                    );
                    forget_selected(
                        moved,
                        image_browser,
                        image_detail,
                        track_view,
                        intrinsics_detail,
                    );
                }
            });
        });

        self.quit_requested |= requests.quit_requested;

        // A waiting `get_widgets` or `screenshot` reads the widgets of this
        // pass here, before the AccessKit update below is handed to the
        // platform and consumed. Nothing is read in any other frame.
        #[cfg(feature = "mcp")]
        self.capture_mcp_widgets(full_output.platform_output.accesskit_update.as_ref());

        egui_winit_state.handle_platform_output(window, full_output.platform_output);

        // Tessellate now so the caller only has to update textures + present.
        let pixels_per_point = full_output.pixels_per_point;
        let clipped_primitives = self
            .egui_ctx
            .tessellate(full_output.shapes, pixels_per_point);
        (
            clipped_primitives,
            full_output.textures_delta,
            pixels_per_point,
        )
    }

    /// End a Move Camera lock that a selection in another node has stepped
    /// away from (`camera_lock::exit_implicitly_on_selection`), dropping the
    /// panel caches of a node the commit pushed a version on. Returns whether
    /// a lock was ended.
    fn end_lock_on_selection(&mut self) -> bool {
        let held = self.viewer_3d.camera_lock.is_some();
        let moved =
            crate::camera_lock::exit_implicitly_on_selection(&mut self.viewer_3d, &mut self.state);
        forget_selected(
            moved,
            &mut self.image_browser,
            &mut self.image_detail,
            &mut self.track_view,
            &mut self.intrinsics_detail,
        );
        held && self.viewer_3d.camera_lock.is_none()
    }

    /// Phase 4: read back the 5x5 depth + pick region (shared by hover + click)
    /// and update transient hover state plus pending-click selection.
    fn process_pick_readback(&mut self, device: &wgpu::Device) {
        // A region read stands in for the hover read on its frame, so with no
        // 5×5 read beside it nothing is hovered: the region's reader draws its
        // own feedback in place of the hover's.
        if self.scene_renderer.pick_region_pending() {
            self.viewer_3d.pick_region = self.scene_renderer.read_pick_region(device);
            if !self.scene_renderer.readback_pending() {
                self.scene_renderer.clear_hover();
                self.state.hovered_image = None;
                self.state.hovered_point = None;
            }
        }
        let Some(readback) = self.scene_renderer.read_readback_result(device) else {
            return;
        };

        // `readback.pick` arrives already decoded: the pick id carries a 2-bit
        // tag and a global index, and the renderer's sorted base tables turn
        // that back into a ref naming its own reconstruction.

        // Update transient hover state from GPU pick buffer.
        // Only when the 3D viewer has pointer focus (hover_pixel is set for
        // the current frame). This avoids stale one-frame-delayed readback
        // results from overwriting hover state after the pointer left.
        //
        // With the eraser brush on, the circle's preview stands in for the
        // single-point hover, so the viewport hovers nothing, whether or not
        // this frame read a region.
        if self.viewer_3d.hover_pixel.is_some()
            && self.viewer_3d.tool == crate::viewer_3d::brush::Tool::EraserBrush
        {
            self.scene_renderer.clear_hover();
            self.state.hovered_image = None;
            self.state.hovered_point = None;
        } else if self.viewer_3d.hover_pixel.is_some() {
            match readback.pick {
                Some(PickTarget::Image(image)) => {
                    self.state.hovered_image = Some(image);
                    self.state.hovered_point = None;
                }
                Some(PickTarget::Point(point)) => {
                    // The shader clips a masked point, so the buffer should
                    // never name one; the check is what keeps that a property
                    // of the document rather than of one shader.
                    self.state.hovered_point = point_is_live(&self.state, point).then_some(point);
                    self.state.hovered_image = None;
                }
                None => {
                    self.state.hovered_image = None;
                    self.state.hovered_point = None;
                }
            }
        }

        // A right-click waiting on the pick at its pixel takes this read when
        // it was copied there, and opens its menu on the next frame.
        let menu_pick = match readback.pick {
            Some(PickTarget::Point(point)) if !point_is_live(&self.state, point) => None,
            pick => pick,
        };
        self.viewer_3d.pick_read(readback.pixel, menu_pick);

        // Handle click using the same readback result
        if let Some(click_pixel) = self.viewer_3d.pending_click.take() {
            let current_time = self.egui_ctx.input(|i| i.time);
            let moved = apply_viewport_click(
                &mut self.state,
                &mut self.viewer_3d,
                click_pixel,
                readback.depth,
                readback.pick,
                current_time,
            );
            forget_selected(
                moved,
                &mut self.image_browser,
                &mut self.image_detail,
                &mut self.track_view,
                &mut self.intrinsics_detail,
            );
        }
    }
}

/// Move camera view onto the image a step goes to in the frame its photograph
/// can be drawn, and otherwise read ahead the photographs of the images
/// before and after the one camera view shows.
///
/// While a step waits ([`crate::viewer_3d::CameraViewMode::switching_to`]),
/// the image it goes to is asked for with
/// [`crate::scene_renderer::SceneRenderer::upload_bg_image_when_ready`],
/// which leaves the texture alone until that image's photograph can be
/// drawn; in the frame it can, its photograph is in the texture and the
/// camera moves onto the image, so the pose and the photograph change
/// together. A step whose image has left its node, been given another index
/// or lost its pose ends, the camera staying where it is, and so does one
/// found while a camera is held for Move Camera, which never moves off the
/// image held.
///
/// With no step waiting, the levels the background would draw for the images
/// before and after the one shown in its node are read ahead
/// ([`crate::state::prefetch_level`]), wrapping at the ends as `,` / `.` do,
/// so the next step usually finds its level kept and lands in the frame after
/// the key. Images with no pose are skipped, since no step lands on them.
///
/// While an ease into camera view runs, which drops camera view until it
/// lands ([`crate::viewer_3d::Viewer3D::enter_camera_view`]), the level of
/// the image it lands on is read ahead the same way
/// ([`crate::viewer_3d::Viewer3D::pending_camera_view`]), so the photograph
/// is usually kept by the frame the ease lands in.
fn settle_camera_view(
    viewer: &mut crate::viewer_3d::Viewer3D,
    state: &crate::state::AppState,
    renderer: &mut crate::scene_renderer::SceneRenderer,
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    ctx: &egui::Context,
) {
    if viewer.camera_view.is_none() {
        let pending = viewer.pending_camera_view().map(|view| view.image);
        if let Some((image, node)) =
            pending.and_then(|image| Some((image, state.node(image.recon)?)))
        {
            read_ahead_level(node, image.index(), state, renderer, device, ctx);
        }
        return;
    }
    // A turn inside camera view that started after the step is let finish
    // first; it hands the step back when it lands.
    let Some(view) = viewer
        .camera_view
        .as_ref()
        .filter(|_| !viewer.in_transition())
    else {
        return;
    };
    if let Some(target) = view.switching_to.clone() {
        if viewer.camera_lock.is_some() {
            viewer.cancel_camera_view_switch();
            return;
        }
        let Some(node) = state
            .node(target.image.recon)
            .filter(|node| crate::viewer_3d::switch_target_holds(node, &target))
        else {
            viewer.cancel_camera_view_switch();
            return;
        };
        let path = crate::state::photograph_path(node.recon(), target.image.index());
        let source = path.as_deref().map(|path| crate::state::PhotographSource {
            cache: &state.photographs,
            requests: &state.photograph_requests,
            path,
        });
        let ready = renderer.upload_bg_image_when_ready(
            device,
            queue,
            node.recon(),
            target.image,
            || {
                source.map_or(crate::state::DisplayLayout::Unreadable, |source| {
                    crate::state::display_layout(source, ctx)
                })
            },
            |layout, level| {
                source.map_or(crate::state::DisplayLevel::Unreadable, |source| {
                    crate::state::display_level(source, layout, level, ctx)
                })
            },
        );
        if ready {
            viewer.finish_camera_view_switch(node);
        }
        return;
    }
    let Some(node) = state.node(view.image.recon) else {
        return;
    };
    let images = &node.recon().image_set.images;
    let (n, shown) = (images.len(), view.image.index());
    if n < 2 || shown >= n {
        return;
    }
    let mut neighbours = vec![(shown + 1) % n, (shown + n - 1) % n];
    neighbours.dedup();
    for index in neighbours {
        if images[index].is_posed() {
            read_ahead_level(node, index, state, renderer, device, ctx);
        }
    }
}

/// Read ahead the level the background would draw for image `index` of
/// `node` ([`crate::state::prefetch_level`]), for [`settle_camera_view`].
/// An index past the node's images reads nothing.
fn read_ahead_level(
    node: &crate::scene::SceneNode,
    index: usize,
    state: &crate::state::AppState,
    renderer: &crate::scene_renderer::SceneRenderer,
    device: &wgpu::Device,
    ctx: &egui::Context,
) {
    if let Some(path) = crate::state::photograph_path(node.recon(), index) {
        let source = crate::state::PhotographSource {
            cache: &state.photographs,
            requests: &state.photograph_requests,
            path: &path,
        };
        crate::state::prefetch_level(source, |layout| renderer.bg_level_for(device, layout), ctx);
    }
}

/// The note beside an upload's time: `reused`, or how much it wrote.
///
/// A count of one is ordinary for the deleted mask, which is what the two
/// spellings of the unit are for.
fn note_upload(phase: &mut Phase<'_>, did: Uploaded, unit: &str, units: &str) {
    match did {
        Uploaded::Reused => progress_note!(*phase, "reused"),
        Uploaded::Built(n) => {
            progress_note!(*phase, "{n} {}", if n == 1 { unit } else { units })
        }
    }
}

/// Move the 3D viewport's orbit target onto `target`, turning the camera
/// first when it is far from the middle of the viewport
/// ([`crate::viewer_3d::Viewer3D::turn_and_move_target_to`]), or turn toward
/// it when it is a bearing ([`crate::viewer_3d::Viewer3D::turn_toward_bearing`]).
/// `None` moves nothing.
///
/// The view move of the double-clicks made outside the viewport on a point it
/// draws: a tracked feature in Image Detail, a Bench row in the Scene tree,
/// and a row that names a point ([`apply_point_open`]). Each can name a point
/// anywhere in the scene, which is why the move may turn; a point already in
/// the middle of the viewport is panned to as the viewport's own double-click
/// on it pans.
fn turn_and_move_onto(
    viewer_3d: &mut crate::viewer_3d::Viewer3D,
    target: Option<crate::scene::WorldPoint>,
    current_time: f64,
) {
    match target {
        Some(crate::scene::WorldPoint::At(position)) => {
            viewer_3d.turn_and_move_target_to(position, current_time);
        }
        Some(crate::scene::WorldPoint::Toward(direction)) => {
            viewer_3d.turn_toward_bearing(direction, current_time);
        }
        None => {}
    }
}

/// A double-click on a row that names a point, a Track Table row or the Scene
/// tree's `selected:` row, made in the panel `from`: what a double-click on a
/// tracked feature in Image Detail does (G2). The point is selected and its
/// track put on the bench, or the item already there from it focused, with
/// Track View raised beside `from` (`PointGesture::EditOnBench`), and the 3D
/// viewport moves onto the point under G4 ([`turn_and_move_onto`]), which moves
/// nothing while a camera is held for Move Camera.
///
/// Applied by the frame once the dock is back in the state, since the raise is
/// a layout operation.
fn apply_point_open(
    state: &mut crate::state::AppState,
    viewer_3d: &mut crate::viewer_3d::Viewer3D,
    point: crate::scene::PointRef,
    from: crate::dock::Tab,
    current_time: f64,
) {
    state.apply_point_gesture(crate::state::edits::PointGesture::EditOnBench(point), from);
    turn_and_move_onto(
        viewer_3d,
        crate::scene::world_point(&state.scene, point),
        current_time,
    );
}

/// A Scene tree double-click on the Bench row at `position` on `id`'s bench:
/// focus the item and raise the panel that edits it beside the tree
/// ([`crate::state::AppState::edit_bench_item_at`]), and move the 3D viewport
/// onto the item's own point ([`crate::scene::bench_world_point`]). A
/// cluster-stage item has no point, so for one the viewport stays where it is.
///
/// Applied by the frame once the dock is back in the state, since the raise is
/// a layout operation.
fn apply_bench_edit(
    state: &mut crate::state::AppState,
    viewer_3d: &mut crate::viewer_3d::Viewer3D,
    id: crate::scene::ReconId,
    position: usize,
    current_time: f64,
) {
    state.edit_bench_item_at(id, position);
    let target = crate::scene::node_by_id(&state.scene, id)
        .and_then(|node| crate::scene::bench_world_point(node, position));
    turn_and_move_onto(viewer_3d, target, current_time);
}

/// A Scene tree double-click on an Annotations row, or *Edit on Bench* in its
/// menu: put the annotation on the bench and focus it, or focus its item
/// where it is on the bench already
/// ([`crate::state::AppState::put_annotation_on_bench`], which selects it),
/// and raise Annotation View beside the tree. A distance's finite endpoints, or
/// an edge's vertices that have a finite position, are framed in the 3D view,
/// keeping its orientation
/// ([`crate::viewer_3d::Viewer3D::frame_keeping_orientation`]); an annotation
/// with none leaves the view where it is. A refused put (a busy node) is one failed row, and
/// nothing is raised or framed.
///
/// Applied by the frame once the dock is back in the state, since the raise is
/// a layout operation.
pub(crate) fn apply_annotation_open(
    state: &mut crate::state::AppState,
    viewer_3d: &mut crate::viewer_3d::Viewer3D,
    annotation: crate::annotations::AnnotationRef,
    current_time: f64,
) {
    use crate::annotations::AnnotationRef;
    if let Err(why) = state.put_annotation_on_bench(annotation) {
        state.action_log.fail(crate::action_log::Kind::Bench, why);
        return;
    }
    state.show_panel_beside(
        crate::dock::Tab::AnnotationView,
        crate::dock::Tab::SceneGraph,
    );
    let points = match annotation {
        AnnotationRef::Distance(distance) => {
            crate::annotations::distance::world_endpoints(&state.scene, distance)
        }
        AnnotationRef::Edge(edge) => crate::annotations::edge::world_vertices(&state.scene, edge),
    };
    viewer_3d.frame_keeping_orientation(&points, current_time);
}

/// The Colour Model panel's *List in Track Table*: the Track Table's query is
/// set to the points whose view-direction term's size lies between the two
/// `bounds`, the largest first, and that panel raised.
///
/// Applied by the frame once the dock is back in the state, since the raise is
/// a layout operation.
pub(crate) fn list_terms(state: &mut crate::state::AppState, bounds: [Option<f64>; 2]) {
    let size = sfmtool_core::analysis::track_table::TrackTableColumn::ViewDirectionTermSizeStops;
    state.track_table_query.list_largest(size, bounds);
    state.show_panel_beside(crate::dock::Tab::TrackTable, crate::dock::Tab::ColourModel);
}

/// A click in the 3D view at `click_pixel`, resolved with the `depth` and the
/// `pick` read back at its pixel. Returns the node a Move Camera commit pushed
/// a version on, whose panel caches the caller drops.
///
/// An Alt+click sets the orbit target from the depth under the pointer
/// ([`crate::viewer_3d::Viewer3D::apply_pick_result`]) and does nothing else:
/// it is a navigation gesture, as every Alt gesture in the 3D view is, and not
/// one of G1's clicks, which never move the 3D view. So it selects nothing,
/// clears nothing on empty space, and an Alt double-click does none of a
/// double-click's actions.
///
/// Any other click selects what the pick names (G1), or on a double-click also
/// does what it stands for (G2): camera view through a frustum's image, the
/// bench and Track View for a point ([`apply_point_click`]) with the pan onto
/// it. A click on empty space clears the image and the point, except a
/// Ctrl-click, which names no item and changes nothing.
fn apply_viewport_click(
    state: &mut crate::state::AppState,
    viewer_3d: &mut crate::viewer_3d::Viewer3D,
    click_pixel: [u32; 2],
    depth: Option<f32>,
    pick: Option<PickTarget>,
    current_time: f64,
) -> Option<crate::scene::ReconId> {
    if viewer_3d.pending_click_is_alt {
        if let Some(depth) = depth {
            viewer_3d.apply_pick_result(depth, click_pixel, current_time);
        }
        return None;
    }

    // Entity pick: select frustum or point. A Ctrl-click (G1) clears the
    // one already selected, and a Ctrl double-click, which is two
    // Ctrl-clicks, does none of a double-click's actions.
    let click = viewer_3d.pending_click_kind;
    let is_double = viewer_3d.pending_click_is_double && !click.toggles();
    let mut moved = None;
    match pick {
        Some(PickTarget::Image(image)) => {
            // Selecting an entity selects its reconstruction too — the
            // viewport can pick into any visible node, so this is where
            // a click can move the selection between files.
            state.click_image(image, None, click);
            if is_double {
                // Double-clicking another frustum is a step away from a
                // camera held in hand, and a step away commits it.
                moved = crate::camera_lock::exit_implicitly(viewer_3d, state);
                // Double-click on frustum → enter/switch camera view mode
                if let Some(node) = crate::scene::node_by_id(&state.scene, image.recon) {
                    if viewer_3d.camera_view.is_some() {
                        viewer_3d.animated_switch_camera_view(
                            image,
                            node,
                            current_time,
                            &mut state.action_log,
                        );
                    } else {
                        viewer_3d.enter_camera_view(
                            image,
                            node,
                            current_time,
                            &mut state.action_log,
                        );
                    }
                }
            }
        }
        Some(PickTarget::Point(point)) if point_is_live(state, point) => {
            apply_point_click(state, point, is_double, click);
            if is_double {
                match crate::scene::world_point(&state.scene, point) {
                    Some(crate::scene::WorldPoint::At(position)) => {
                        viewer_3d.move_target_to(position, current_time);
                    }
                    Some(crate::scene::WorldPoint::Toward(direction)) => {
                        viewer_3d.turn_toward_bearing(direction, current_time);
                    }
                    None => {}
                }
            }
        }
        None if !click.toggles() => {
            // Clicked on background — deselect. The image goes; the camera
            // it named stays, per the coupling rule in
            // `AppState::select_image`. A Ctrl-click there names no item, so
            // it changes nothing (G1).
            //
            // One entry for the click rather than one per field it
            // dropped: the two inner calls are muted and what they
            // between them achieved is recorded once.
            let had_image = state.selected_image.is_some();
            let had_point = state.selected_point.is_some();
            state.action_log.mute();
            state.select_image(None);
            state.selected_point = None;
            state.action_log.unmute();
            let text = match (had_image, had_point) {
                (true, true) => Some("Cleared selection"),
                (true, false) => Some("Deselected image"),
                (false, true) => Some("Deselected point"),
                (false, false) => None,
            };
            if let Some(text) = text {
                state
                    .action_log
                    .record(crate::action_log::Kind::Selection, text);
            }
        }
        // A pick that named a point this version deleted, or a
        // background Ctrl-click: nothing to do.
        _ => {}
    }
    moved
}

/// What a viewport click that picked a point does to the document: select it,
/// or on a Ctrl-click deselect it where it is the selected point
/// (`AppState::click_point`), and on a double-click, which the caller never
/// reports for a Ctrl double-click, put its track on the bench and raise Track
/// View. The
/// double-click's pan onto the point is the viewport's half, applied beside
/// this by the caller ([`crate::viewer_3d::Viewer3D::move_target_to`]).
///
/// The pick arrives one frame late through the GPU readback, so this is reached
/// from [`App::process_pick_readback`] rather than from the panel body -- which
/// is also what makes the raise safe: that phase runs after the egui pass has
/// put the dock back in the state, so the layout operation lands on the real
/// dock rather than on the placeholder the pass swapped in.
///
/// A double-click arrives as two clicks, and the first of them already selected
/// the point, so the selection here moves nothing and writes no second Action
/// Log row. Staging a point a track already came from focuses that track
/// rather than putting a second one on ([`crate::state::AppState`]'s bench),
/// so a double-click on a point already on the bench raises the panel on the
/// item that is there.
fn apply_point_click(
    state: &mut crate::state::AppState,
    point: crate::scene::PointRef,
    is_double: bool,
    click: crate::click::Click,
) {
    if is_double {
        state.apply_point_gesture(
            crate::state::edits::PointGesture::EditOnBench(point),
            crate::dock::Tab::Viewer3D,
        );
    } else {
        state.click_point(point, click);
    }
}

/// Whether `point` names a point the version on screen still holds.
///
/// The pick buffer's indexes are the base's instance rows, which stay stable
/// across a point edit, so a row whose point this version deleted is still an
/// index the readback can carry. The shader clips it and it should never arrive,
/// and this is what makes that a property of the document rather than of one
/// shader.
fn point_is_live(state: &crate::state::AppState, point: crate::scene::PointRef) -> bool {
    crate::scene::node_by_id(&state.scene, point.recon)
        .is_some_and(|node| !node.is_point_deleted(point.point))
}

/// What everything drawn for the selection is built from: the selected point,
/// and the identity of the value it is read out of.
///
/// The point alone is not enough, and that was the bug. A bundle adjustment
/// that renumbers nothing leaves the selection exactly where it was and
/// replaces every position under it; a retriangulation of every point can leave
/// its track observed from a different set of images; an undo of either does the
/// same in reverse. Same point, different value, and a comparison of the
/// selection reads as no change at all. A `VersionSerial` is minted once and
/// never reused, so holding it against the last frame's asks the question this
/// needs asked: is what is on screen built from the value on screen?
///
/// `None` where there is no selection or the node it names has gone, which the
/// gates treat as a change like any other.
fn selected_point_source(
    state: &crate::state::AppState,
) -> Option<(crate::scene::PointRef, crate::document::VersionSerial)> {
    let point = state.selected_point?;
    let node = crate::scene::node_by_id(&state.scene, point.recon)?;
    Some((point, node.history.current_version().serial))
}

/// Write the track rays' region of the overlay ribbon store when their key
/// has changed since `prev_ray_source` was recorded: the selected point and the
/// version it is read out of, its liveness and its node's visibility
/// ([`track_ray_source`]), or the node's transform (`transform_changed`).
/// Returns whether it wrote; with the key unchanged it writes nothing.
///
/// Track rays are a singleton serving the single selection, built from the
/// node that owns the selected point — and, the store having no per-recon
/// `model` matrix, they are built through that node's transform on the CPU, so
/// this is the build as much as the upload. The observing images' keypoints are
/// read into the SIFT cache first, on this thread, so a build never waits on
/// them.
fn sync_track_rays(
    state: &mut crate::state::AppState,
    renderer: &mut crate::scene_renderer::SceneRenderer,
    prev_ray_source: &mut Option<(crate::scene::PointRef, crate::document::VersionSerial)>,
    transform_changed: bool,
    (device, queue): (&wgpu::Device, &wgpu::Queue),
    uploads: &Progress<'_>,
) -> bool {
    let ray_source = track_ray_source(state);
    if ray_source == *prev_ray_source && !transform_changed {
        return false;
    }
    *prev_ray_source = ray_source;
    let rays = uploads.phase("track rays");
    let selected = state
        .selected_point
        .and_then(|p| Some((p, crate::scene::node_by_id(&state.scene, p.recon)?)));
    match selected {
        // `track_ray_source` is `None` for a node that is not visible and for
        // a point this version does not have: liveness rather than a bound on
        // the base's rows, since a deleted point draws no rays and an added
        // one is past that bound.
        Some((point, node)) if ray_source.is_some() => {
            let (edited, transform) = (node.edited(), node.transform().clone());
            crate::state::cache_track_sift(&mut state.sift_cache, edited, point, &rays);
            renderer.upload_track_rays(device, queue, edited, point, &state.sift_cache, &transform);
        }
        _ => renderer.clear_track_rays(device, queue),
    }
    true
}

/// What the **track rays** are built from: [`selected_point_source`], refused
/// where there are no rays to draw.
///
/// `None` in two cases beyond that one's: a point this version does not have,
/// and a node that is not on screen. The gate treats either as a change like
/// any other, so the rays are cleared rather than left where they do not belong.
///
/// Visibility is in here because the rays are a singleton with no node of their
/// own in the draw loop: the scene pass draws whatever their region holds,
/// so nothing else would stop a hidden node's rays from hanging in the air over
/// the node that is still shown. The frustum colours need no such rule: they
/// are the node's own, and a hidden node draws none of them.
fn track_ray_source(
    state: &crate::state::AppState,
) -> Option<(crate::scene::PointRef, crate::document::VersionSerial)> {
    let (point, serial) = selected_point_source(state)?;
    let node = crate::scene::node_by_id(&state.scene, point.recon)?;
    if !crate::scene::is_visible(node, state.solo) {
        return None;
    }
    node.edited().point(point.point)?;
    Some((point, serial))
}
