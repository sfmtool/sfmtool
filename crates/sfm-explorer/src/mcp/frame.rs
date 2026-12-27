// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Where MCP meets the frame: the three phases `App::run_ui_and_paint` calls.
//!
//! [`App::drain_mcp`] runs first in the frame, before the uploads, so a
//! command's effect is in the very frame the agent's request woke — including
//! a `set_window_layout`, which is applied before egui reads the window size
//! for that frame's layout. [`App::encode_screenshot_copy`] runs in the middle,
//! after the egui pass and before the present, because a surface texture is
//! only readable while it is still the frame's. [`App::resolve_mcp_deferred`]
//! runs last, after the present, and answers the one tool whose reply is a
//! picture of that frame.
//!
//! These are `impl App` and live here rather than in [`crate::app`] so the
//! whole surface — including the parts that have to know about `wgpu` and
//! `winit` — stays in one feature-gated module.

use std::sync::Arc;

use image::ImageFormat;
use sfmtool_core::camera::image::{ImageEncodeOptions, ImageU8};
use winit::window::Window;

use super::{
    apply_as_agent, panel_crop, Deferred, Outcome, Reply, Request, ScreenshotSource, ToolError,
    ToolOutput,
};
use crate::action_log::{Actor, Kind};
use crate::state::AppState;
use crate::App;

/// Why a `screenshot` of the window is refused where the platform will not let
/// the swapchain be copied from.
///
/// The alternative — rendering every frame through an intermediate texture and
/// blitting it to the surface — is a per-frame cost for a case none of the three
/// supported backends has shown, so the refusal says what is true and points at
/// the one picture that is still available.
pub(super) const UNREADABLE_SURFACE: &str =
    "This platform's window surface cannot be read back, so there is nothing to photograph. \
     screenshot { \"panel_name\": \"viewer_3d\", \"hud\": false } reads the 3D render target \
     instead, which does not go through the surface.";

/// One row of a `copy_texture_to_buffer` destination must start on a 256-byte
/// boundary, so a capture buffer is padded per row and unpadded on the way out.
const COPY_ALIGNMENT: u32 = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;

/// Four bytes per pixel, for every surface format this reads back.
const BYTES_PER_PIXEL: u32 = 4;

/// A copy of this frame's surface texture, encoded before the present and
/// mapped after it.
///
/// Carries the geometry with the buffer because the surface can be reconfigured
/// between the copy and the map, and what was photographed is the size it was
/// then.
pub(crate) struct SurfaceCopy {
    staging: wgpu::Buffer,
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    format: wgpu::TextureFormat,
}

/// Tightly packed RGBA8, top row first: what both readback paths produce and
/// what the PNG encoder takes.
struct Rgba {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl App {
    /// Apply every tool call that has arrived since the last frame.
    ///
    /// Drained into a vector first, then applied: `apply` needs `&mut` on two
    /// `App` fields, and the receiver is a third.
    ///
    /// This is the only point in the process where MCP touches application
    /// state. Everything a reply reports was read here, at one instant, with
    /// exclusive access — which is why a `get_scene` can never straddle a load.
    ///
    pub(crate) fn drain_mcp(&mut self, window: &Arc<Window>) {
        if self.mcp_rx.is_none() {
            return;
        }
        // The window snapshot every read answers from was taken by
        // `run_ui_and_paint` just above, before this drain — every frame, not
        // only the ones the endpoint is live for. Applying a window layout
        // refreshes it again after its change, so a later call in this batch
        // sees the window the earlier one asked for.
        let rx = self.mcp_rx.as_mut().expect("just checked");
        let mut requests: Vec<Request> = Vec::new();
        while let Ok(request) = rx.try_recv() {
            requests.push(request);
        }
        if requests.is_empty() {
            return;
        }
        // Deliberately not timed as a phase of the frame.
        //
        // A command is applied here, in phase 0, which is before the upload
        // phase the Action Log settles against, so an entry an agent's command
        // writes is stamped by this very frame. A guard around this loop would
        // therefore put the whole of that operation inside the frame's
        // overhead, and the entry would carry its own cost twice: once as its
        // own stages and again as the drain that ran them. A ninety-five second
        // adjustment read as a ninety-five second overhead in a ninety-five
        // second entry, with `elsewhere` saturated at zero.
        //
        // What is left once the commands are subtracted is a `try_recv` loop
        // and a deserialization, and every command worth timing records an
        // entry of its own. The egui pass has no such problem: an entry written
        // there is written after the upload phase, so it waits for the next
        // frame and never lands inside the pass that ran it.
        // Split so the application phase can be a plain function over
        // `(&mut AppState, &mut Viewer3D)` — which is what puts the whole of
        // it, the Action Log's actor switch included, under headless test.
        let mut commands = Vec::with_capacity(requests.len());
        let mut replies = Vec::with_capacity(requests.len());
        for Request { command, reply } in requests {
            commands.push(command);
            replies.push(reply);
        }
        let mut host = window.clone();
        // The flag the event loop ends on is the one that says the viewer is
        // quitting: a `quit` in this batch sets it, and every call after that
        // is refused rather than applied.
        let applied = apply_as_agent(
            &mut self.state,
            &mut self.viewer_3d,
            &mut host,
            commands,
            &mut self.quit_requested,
        );
        // A bulk edit or a cursor move renumbers, so what the panels cached
        // about the image set they had -- rendered patches, prepared track rows,
        // per-camera derived quantities -- describes a geometry the node no
        // longer holds. Dropped here for the same reason the menus and the Edit
        // History panel drop it around the same `AppState` calls; the panels
        // are `App`'s, which is why this is the drain's job and not the
        // vocabulary's.
        for id in applied.stale {
            self.image_browser.forget_recon(id);
            self.image_detail.forget_recon(id);
            self.track_view.forget_recon(id);
            self.intrinsics_detail.forget_recon(id);
        }
        for (outcome, reply) in applied.outcomes.into_iter().zip(replies) {
            match outcome {
                // A dropped receiver means the client hung up mid-call, which
                // is normal and not worth a log line.
                Outcome::Done(answer) => {
                    let _ = reply.send(answer);
                }
                Outcome::Deferred(Deferred::Input(input)) => self.mcp_input.push(input, reply),
                Outcome::Deferred(deferred) => self.mcp_deferred.push((deferred, reply)),
                // `apply_as_agent` has set the request to end, which the event
                // loop acts on after this frame as it does on File ▸ Quit's.
                // `run_with_args` stops the endpoint only once it has written
                // the replies it holds, so this one reaches the caller.
                Outcome::Quit(answer) => {
                    let _ = reply.send(Ok(ToolOutput::Json(answer)));
                }
            }
            if let Some(status) = self.state.mcp.as_mut() {
                status.requests += 1;
            }
        }
    }

    /// Refuse every call still queued once the event loop has ended, and every
    /// one sent after, as a call after a `quit` is refused.
    ///
    /// Called by `run_with_args` before it drops the viewer. Closing the
    /// channel first means a call the server sends from here on is refused by
    /// the server itself, so none is left to be dropped unanswered.
    pub(crate) fn refuse_mcp_after_quit(&mut self) {
        let Some(rx) = self.mcp_rx.as_mut() else {
            return;
        };
        rx.close();
        while let Ok(Request { reply, .. }) = rx.try_recv() {
            let _ = reply.send(Err(ToolError::new(super::write::QUITTING)));
        }
    }

    /// Read the widgets of the frame egui has just finished, when a waiting
    /// call wants them.
    ///
    /// Called from the egui pass, after `run_ui` and before
    /// `handle_platform_output` consumes the AccessKit update, which is the
    /// one moment the pass's widget rectangles and its tree are both there.
    /// Nothing is read in a frame with no `get_widgets` or `screenshot`
    /// waiting, which is nearly all of them. A call that waits past a frame
    /// that stopped before its present is given the newer frame, so a picture
    /// and its listing stay of one frame.
    pub(crate) fn capture_mcp_widgets(&mut self, update: Option<&egui::accesskit::TreeUpdate>) {
        let wants = |deferred: &Deferred| {
            matches!(
                deferred,
                Deferred::Screenshot { .. } | Deferred::Widgets { .. }
            )
        };
        if !self.mcp_input.wants_frame()
            && !self
                .mcp_deferred
                .iter()
                .any(|(deferred, _)| wants(deferred))
        {
            return;
        }
        let window_px = self
            .wgpu_surface_config
            .as_ref()
            .map(|config| [config.width, config.height])
            .unwrap_or_else(|| {
                let size = self.egui_ctx.viewport_rect().size() * self.egui_ctx.pixels_per_point();
                [size.x.round() as u32, size.y.round() as u32]
            });
        let captured = Arc::new(super::widgets::WidgetFrame::capture(
            &self.egui_ctx,
            update,
            &self.state.dock,
            window_px,
        ));
        for (deferred, _) in &mut self.mcp_deferred {
            match deferred {
                Deferred::Screenshot { frame, .. } | Deferred::Widgets { frame, .. } => {
                    *frame = Some(captured.clone());
                }
                Deferred::Background(_) | Deferred::ImageDetailView(_) | Deferred::Input(_) => {}
            }
        }
        // Every capture, whoever asked for it, so that an id from any listing
        // can later be named in a refusal. An input step's frame goes to its
        // command, which is answered here when that was its last frame.
        self.mcp_input.remember(&captured);
        self.mcp_input.after_pass(&captured);
    }

    /// Put the next step of a waiting input call into this frame's input.
    ///
    /// Called from the egui pass, straight after `take_egui_input`, so the
    /// events sit behind whatever the real mouse and keyboard sent this frame,
    /// as a second person's would. Nothing is added in a frame with no input
    /// call waiting.
    pub(crate) fn feed_mcp_input(&mut self, events: &mut Vec<egui::Event>) {
        if self.mcp_input.is_empty() {
            return;
        }
        let held = super::input::EguiHeld {
            menu_pick: self.viewer_3d.awaits_menu_pick(),
            ..super::input::EguiHeld::of(&self.egui_ctx)
        };
        events.extend(self.mcp_input.before_pass(&mut self.state, held));
        // An idle viewer draws nothing of its own accord, and every step and
        // the reply after the last one needs a frame.
        if !self.mcp_input.is_empty() {
            self.egui_ctx.request_repaint();
        }
    }

    /// Answer every `get_widgets` whose frame has been laid out.
    ///
    /// Straight after the egui pass rather than after the present: a listing
    /// needs the layout, not the pixels, so it does not wait on the surface.
    pub(crate) fn resolve_mcp_widgets(&mut self) {
        let mut waiting = Vec::new();
        for (deferred, reply) in std::mem::take(&mut self.mcp_deferred) {
            match deferred {
                Deferred::Widgets {
                    panel,
                    crop,
                    frame: Some(frame),
                } => {
                    let _ = reply.send(frame.listing(panel, crop).map(ToolOutput::Json));
                }
                other => waiting.push((other, reply)),
            }
        }
        self.mcp_deferred = waiting;
    }

    /// Encode a copy of the surface texture into this frame's encoder, when a
    /// screenshot of the window or of a panel is waiting for it.
    ///
    /// Called between the egui pass and `present`, into the same encoder, for
    /// the reason the copy exists at all: the surface texture is the frame the
    /// human is about to see, and it is not readable once it has been handed
    /// back to the presentation engine. `None` in every frame that has no such
    /// screenshot pending, which is nearly all of them — the cost of this
    /// feature is one copy per screenshot and nothing in any other frame.
    pub(crate) fn encode_screenshot_copy(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        surface: &wgpu::Texture,
    ) -> Option<SurfaceCopy> {
        if !self.surface_readable || !self.mcp_deferred.iter().any(reads_the_surface) {
            return None;
        }
        let (width, height) = (surface.width(), surface.height());
        if width == 0 || height == 0 {
            return None;
        }
        let padded_bytes_per_row =
            (width * BYTES_PER_PIXEL).div_ceil(COPY_ALIGNMENT) * COPY_ALIGNMENT;
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("window screenshot staging"),
            size: u64::from(padded_bytes_per_row) * u64::from(height),
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: surface,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_bytes_per_row),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        Some(SurfaceCopy {
            staging,
            width,
            height,
            padded_bytes_per_row,
            format: surface.format(),
        })
    }

    /// Answer the tool calls that needed this frame to have been rendered.
    ///
    /// `surface` is what [`App::encode_screenshot_copy`] enqueued, mapped once
    /// however many screenshots of this frame are waiting: they are all
    /// pictures of the same pixels, differing only in where they are cropped.
    pub(crate) fn resolve_mcp_deferred(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface: Option<SurfaceCopy>,
    ) {
        if self.mcp_deferred.is_empty() {
            return;
        }
        // Mapped once, and only if something asked for it. The result is shared
        // by reference below, refusal included, so a platform that cannot be
        // read back says so once per frame rather than once per copy.
        let window_image = surface.map(|copy| copy.read(device));
        // Physical pixels per logical point as *this frame* used them, which is
        // the window's scale factor composed with egui's zoom — the same number
        // the frame handed the renderer, and the only one the dock's rectangles
        // are in step with.
        let pixels_per_point = self.egui_ctx.pixels_per_point();
        // What could not be answered this frame goes back, which is every
        // frame's answer for an operation that is still running and has not yet
        // outlived the window its caller waits inside.
        let mut waiting = Vec::new();
        for (deferred, reply) in std::mem::take(&mut self.mcp_deferred) {
            match deferred {
                Deferred::Screenshot {
                    source,
                    max_dimension,
                    caption,
                    crop,
                    widgets,
                    frame,
                } => {
                    let image = match source {
                        ScreenshotSource::ViewportRender => self.viewport_render(device, queue),
                        ScreenshotSource::Window | ScreenshotSource::Panel(_) => {
                            match window_image.as_ref() {
                                None => Err(ToolError::new(UNREADABLE_SURFACE)),
                                Some(Err(error)) => Err(error.clone()),
                                Some(Ok(frame)) => self.crop(frame, source, pixels_per_point),
                            }
                        }
                    };
                    let panel = match source {
                        ScreenshotSource::Window => None,
                        ScreenshotSource::ViewportRender => Some(crate::dock::Tab::Viewer3D),
                        ScreenshotSource::Panel(panel) => Some(panel),
                    };
                    let image = image.and_then(|image| match crop {
                        Some(crop) => crop_to(image, crop, panel),
                        None => Ok(image),
                    });
                    // What is open over the dock leads the caption, so a
                    // dialog the human opened is said rather than having to be
                    // noticed in the picture.
                    let caption = match frame.as_deref().and_then(|f| f.open_sentence()) {
                        Some(open) => format!("{open} {caption}"),
                        None => caption,
                    };
                    let listing = match (widgets, frame.as_deref()) {
                        (false, _) => Ok(None),
                        (true, Some(frame)) => frame.listing(panel, crop).map(Some),
                        (true, None) => Err(ToolError::new(
                            "The frame this picture is of was not laid out with its widgets \
                             read, so there is no listing to go with it.",
                        )),
                    };
                    let answer =
                        image.and_then(|image| encode(image, max_dimension, caption, listing?));
                    let _ = reply.send(record_late_refusal(&mut self.state, "screenshot", answer));
                }
                // Answered by `resolve_mcp_widgets` straight after the egui
                // pass; one still here is from a frame that stopped before its
                // pass, and waits for the next.
                pending @ Deferred::Widgets { .. } => waiting.push((pending, reply)),
                Deferred::Background(pending) => {
                    super::edit::look_before_reply(&mut self.state, &pending);
                    match super::edit::background_reply(&self.state, &pending) {
                        Some(answer) => {
                            let _ = reply.send(answer);
                        }
                        None => waiting.push((Deferred::Background(pending), reply)),
                    }
                }
                // After the egui pass, so the geometry this reads is the one
                // the frame that has just drawn published: a call that opened
                // the panel and moved the selection is answered by its own
                // frame rather than by the next one.
                Deferred::ImageDetailView(pending) => {
                    match super::display::pending_view_reply(&self.state, &pending) {
                        Some(answer) => {
                            let _ = reply.send(answer);
                        }
                        None => waiting.push((Deferred::ImageDetailView(pending), reply)),
                    }
                }
                // Handed to `mcp_input` by the drain; never held here.
                Deferred::Input(input) => self.mcp_input.push(input, reply),
            }
        }
        let still_waiting = !waiting.is_empty();
        self.mcp_deferred = waiting;
        // A call waiting on an operation that reports nothing would otherwise
        // wait for whatever wakes the loop next, which on an idle viewer is
        // nothing at all. The deadline is a clock, so the frames have to keep
        // coming until it is reached.
        if still_waiting {
            self.egui_ctx.request_repaint();
        }
    }

    /// The 3D viewport's own render target — `viewer_3d` with `hud: false`.
    ///
    /// A separate copy of a separate texture at a separate point in the frame,
    /// which is why it stays its own path: it reads the `edl output` texture
    /// the viewport rendered into, so the picture carries nothing egui painted
    /// over it.
    fn viewport_render(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
    ) -> Result<Rgba, ToolError> {
        let capture = self
            .scene_renderer
            .capture_edl_output(device, queue)
            .ok_or_else(|| {
                ToolError::new(
                    "The 3D viewport has not rendered yet, so there is nothing to photograph.",
                )
            })?;
        Ok(Rgba {
            width: capture.width,
            height: capture.height,
            pixels: capture.rgba,
        })
    }

    /// The whole frame, or the part of it one panel's body occupies.
    ///
    /// The rectangle is read *here* rather than when the command was applied: a
    /// panel a `show_panel` earlier in the same batch opened has no rectangle
    /// until this frame's egui pass has laid the dock out.
    fn crop(
        &self,
        frame: &Rgba,
        source: ScreenshotSource,
        pixels_per_point: f32,
    ) -> Result<Rgba, ToolError> {
        let ScreenshotSource::Panel(panel) = source else {
            return Ok(Rgba {
                width: frame.width,
                height: frame.height,
                pixels: frame.pixels.clone(),
            });
        };
        let [x, y, width, height] = panel_crop(
            &self.state.dock,
            panel,
            pixels_per_point,
            [frame.width, frame.height],
        )
        .ok_or_else(|| {
            ToolError::new(format!(
                "The {} panel has not been laid out in the window, so there is no rectangle to \
                 crop to. It may have been closed since the call was made.",
                panel.title()
            ))
        })?;
        let mut pixels = Vec::with_capacity((width * height * BYTES_PER_PIXEL) as usize);
        for row in y..y + height {
            let start = ((row * frame.width + x) * BYTES_PER_PIXEL) as usize;
            let end = start + (width * BYTES_PER_PIXEL) as usize;
            pixels.extend_from_slice(&frame.pixels[start..end]);
        }
        Ok(Rgba {
            width,
            height,
            pixels,
        })
    }
}

/// A deferred read's answer, with a refusal reached at readback recorded.
///
/// The drain logged the read when it applied the call, before the frame it
/// waits for had been drawn, so a refusal only that frame can reach (a surface
/// that cannot be read back, a panel that was not laid out, a crop outside the
/// picture taken) would otherwise leave that row on its own, reading as a
/// success. This adds one failed row as the agent's, in the words the agent
/// receives, which is what a refusal at apply time leaves.
pub(super) fn record_late_refusal(
    state: &mut AppState,
    tool: &'static str,
    answer: Reply,
) -> Reply {
    if let Err(error) = &answer {
        state.action_log.fail_as(
            Actor::Mcp,
            Kind::Query(tool),
            format!("{tool} failed: {error}"),
        );
    }
    answer
}

/// Whether a deferred screenshot needs the presented surface.
fn reads_the_surface((deferred, _): &(Deferred, tokio::sync::oneshot::Sender<Reply>)) -> bool {
    match deferred {
        Deferred::Screenshot { source, .. } => !matches!(source, ScreenshotSource::ViewportRender),
        Deferred::Widgets { .. }
        | Deferred::Background(_)
        | Deferred::ImageDetailView(_)
        | Deferred::Input(_) => false,
    }
}

/// Crop a picture of a target to a rectangle of it.
///
/// The rectangle was checked against the target's last laid-out size when the
/// call was applied; this checks it against the picture actually taken, which
/// can differ in the frame that opened a panel or resized the window.
fn crop_to(
    picture: Rgba,
    crop: [u32; 4],
    panel: Option<crate::dock::Tab>,
) -> Result<Rgba, ToolError> {
    super::widgets::check_crop(crop, [picture.width, picture.height], panel)?;
    let [x, y, width, height] = crop;
    let mut pixels = Vec::with_capacity((width * height * BYTES_PER_PIXEL) as usize);
    for row in y..y + height {
        let start = ((row * picture.width + x) * BYTES_PER_PIXEL) as usize;
        let end = start + (width * BYTES_PER_PIXEL) as usize;
        pixels.extend_from_slice(&picture.pixels[start..end]);
    }
    Ok(Rgba {
        width,
        height,
        pixels,
    })
}

impl SurfaceCopy {
    /// Map the copy and unpack it into tightly packed RGBA8.
    ///
    /// The unpad and the swizzle are one pass, because they are one walk over
    /// the same bytes: each source row is `padded_bytes_per_row` long and only
    /// its first `width * 4` bytes are pixels, and a BGRA surface — which is
    /// what DX12 hands out on Windows — has to have its channels swapped, since
    /// `image` has no BGRA8 colour type to encode from.
    fn read(&self, device: &wgpu::Device) -> Result<Rgba, ToolError> {
        let swizzle = match self.format {
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb => true,
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => false,
            other => {
                return Err(ToolError::new(format!(
                    "The window surface is {other:?}, which this viewer does not know how to turn \
                     into a PNG. screenshot {{ \"panel_name\": \"viewer_3d\", \"hud\": false }} \
                     reads the 3D render target instead."
                )))
            }
        };
        let slice = self.staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        if !rx.recv().map(|r| r.is_ok()).unwrap_or(false) {
            return Err(ToolError::new(
                "The window could not be read back off the GPU this frame.",
            ));
        }
        let data = slice
            .get_mapped_range()
            .map_err(|_| ToolError::new("The window screenshot buffer could not be read."))?;
        let pixels = unpad(
            &data,
            self.width,
            self.height,
            self.padded_bytes_per_row,
            swizzle,
        );
        drop(data);
        self.staging.unmap();
        Ok(Rgba {
            width: self.width,
            height: self.height,
            pixels,
        })
    }
}

/// Strip the row padding a `copy_texture_to_buffer` destination carries, and
/// swap B and R on the way out where the surface was BGRA.
///
/// Split out from the map so the arithmetic is testable over a synthetic
/// buffer, which is the only way to test it without a window.
fn unpad(
    data: &[u8],
    width: u32,
    height: u32,
    padded_bytes_per_row: u32,
    swizzle: bool,
) -> Vec<u8> {
    let unpadded = (width * BYTES_PER_PIXEL) as usize;
    let mut out = Vec::with_capacity(unpadded * height as usize);
    for row in 0..height {
        let start = (row * padded_bytes_per_row) as usize;
        out.extend_from_slice(&data[start..start + unpadded]);
    }
    if swizzle {
        for pixel in out
            .as_chunks_mut::<{ BYTES_PER_PIXEL as usize }>()
            .0
            .iter_mut()
        {
            pixel.swap(0, 2);
        }
    }
    out
}

/// The smallest `max_dimension` a `screenshot` takes. The tool schema
/// advertises it as the `"minimum"` and the parser refuses anything smaller.
pub(super) const MIN_MAX_DIMENSION: u32 = 16;

/// Shrink if asked to, encode as a PNG, and wrap it with its caption.
///
/// Shared by both readback paths: what a picture is a picture *of* differs, and
/// nothing after that does.
fn encode(
    picture: Rgba,
    max_dimension: Option<u32>,
    mut caption: String,
    widgets: Option<serde_json::Value>,
) -> Reply {
    let (source_width, source_height) = (picture.width, picture.height);
    let mut rgba = image::RgbaImage::from_raw(source_width, source_height, picture.pixels)
        .ok_or_else(|| ToolError::new("The captured image was the wrong size."))?;
    if let Some(limit) = max_dimension {
        let longest = source_width.max(source_height);
        if longest > limit {
            // Lanczos3 rather than a nearest or triangle filter: what a
            // downscaled point cloud is asked to answer is "is this noisy",
            // and a cheap filter's aliasing invents exactly that.
            let scale = f64::from(limit) / f64::from(longest);
            let width = ((f64::from(source_width) * scale).round() as u32).max(1);
            let height = ((f64::from(source_height) * scale).round() as u32).max(1);
            rgba = image::imageops::resize(
                &rgba,
                width,
                height,
                image::imageops::FilterType::Lanczos3,
            );
            // Every `_px` rectangle stays in the unscaled pixels, so a caller
            // that reads one against this picture scales it once, on its side.
            caption.push_str(&format!(
                " Scaled by {:.4} from {source_width}×{source_height} for max_dimension; \
                 every _px rectangle is in the unscaled pixels.",
                f64::from(width) / f64::from(source_width)
            ));
        }
    }

    // Encoded by sfmtool's one image writer, as a PNG file it writes would be.
    let (width, height) = (rgba.width(), rgba.height());
    let not_encoded = |e: &dyn std::fmt::Display| {
        ToolError::new(format!("The screenshot could not be encoded: {e}"))
    };
    let bytes = ImageU8::new(width, height, 4, rgba.into_raw())
        .map_err(|e| not_encoded(&e))?
        .encode(ImageFormat::Png, &ImageEncodeOptions::default())
        .map_err(|e| not_encoded(&e))?;
    debug_assert_eq!(image::guess_format(&bytes).ok(), Some(ImageFormat::Png));

    Ok(ToolOutput::Png {
        bytes,
        width,
        height,
        caption,
        widgets,
    })
}

#[cfg(test)]
mod tests;
