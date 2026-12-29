// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! SfM Explorer GUI application.
//!
//! A viewer for SfM reconstructions with 3D point cloud visualization,
//! camera frustums, and image browsing capabilities. What a user sees and
//! does in it, and the principles behind that, are in
//! `specs/gui/user-experience.md`.
//!
//! Uses winit + wgpu directly with egui as an embedded UI renderer,
//! bypassing eframe. Windows DirectManipulation (precision touchpad
//! gestures) could not be made to work through eframe's event loop
//! and window management layers, but works when we own the event loop
//! and window creation directly (`specs/gui/windows-precision-touchpad.md`).

// specs/STANDARDS.md § "Viewer items are no more visible than their users
// need": an item reachable only inside the crate is `pub(crate)` or narrower,
// and bare `pub` is kept for the crate's public interface. Set here rather
// than in the manifest because `[lints] workspace = true` cannot be combined
// with crate-local entries.
#![warn(unreachable_pub)]

mod action_log;
mod add_image_to_tracks;
mod add_images;
mod align;
mod annotations;
mod app;
mod app_icon;
mod background;
mod bench;
mod bundle_adjust_prompt;
mod camera_lock;
mod camera_model_proposal;
mod cli;
mod click;
mod close_prompt;
mod cluster_patches;
mod colormap;
mod colour_model_panel;
mod colour_residuals;
mod context_menu;
mod demo_data;
mod display_thumbnails;
mod display_transform;
mod dock;
mod document;
mod edit_history_panel;
mod elide;
mod filter_3d;
mod fonts;
mod goto_point;
mod gpu_backend;
mod histogram;
mod image_browser;
mod image_detail;
mod image_menu;
mod index_files;
mod intrinsics_detail;
mod layout;
#[cfg(feature = "mcp")]
mod mcp;
mod measurement_marks;
mod measurement_scale_prompt;
mod measurement_view;
mod measurements;
mod metrics;
mod motion;
mod normal_settings_prompt;
mod normal_step;
mod op_settings_prompt;
mod patch_pictures;
mod platform;
mod plot;
mod point_ids;
mod point_menu;
mod pointer_label;
mod progress;
mod property_sheet;
mod repaint;
mod resect;
mod save_minimal_prompt;
mod save_patch;
mod scene;
mod scene_graph;
mod scene_renderer;
mod settings_prompt;
mod sift_files;
mod sift_index;
mod state;
mod style;
mod table_sort;
#[cfg(test)]
mod test_support;
mod texture;
mod track_table;
mod track_table_panel;
mod track_view;
mod viewer_3d;
mod widget_name;
mod window;

pub use cli::DEFAULT_MCP_PORT;
#[cfg(feature = "mcp")]
pub use mcp::{tool_catalog, validate_tool_call, CatalogTool, ToolExample};

use std::sync::Arc;
#[cfg(target_os = "windows")]
use std::time::{Duration, Instant};

use egui::ViewportId;

use image_browser::ImageBrowser;
use image_detail::ImageDetail;
use intrinsics_detail::IntrinsicsDetail;
use progress::Collector;
use scene::{CameraRef, ImageRef, PointRef};
use scene_graph::SceneGraphPanel;
use scene_renderer::SceneRenderer;
use state::AppState;
use track_view::TrackView;
use viewer_3d::Viewer3D;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
#[cfg(target_os = "windows")]
use winit::event_loop::ControlFlow;
use winit::event_loop::{ActiveEventLoop, EventLoop, EventLoopProxy};
use winit::window::{Window, WindowAttributes};

#[cfg(target_os = "windows")]
use platform::windows::{EarlyDmState, WinGestureHandler};

/// Interval for DirectManipulation update polling.
#[cfg(target_os = "windows")]
const DM_UPDATE_INTERVAL: Duration = Duration::from_millis(16);

/// User event type that carries AccessKit events through the winit event loop.
#[derive(Debug)]
pub(crate) enum UserEvent {
    AccessKit(egui_winit::accesskit_winit::Event),
    /// A background operation has something to say, or has finished.
    ///
    /// Carries nothing, for the reason the MCP wake below carries nothing: what
    /// was reported is in the collector both threads hold, and this is only the
    /// wake that gets an idle event loop to read it. Unconditional rather than
    /// behind the `mcp` feature, because running an operation off the GUI
    /// thread is not an MCP feature.
    Background,
    /// An MCP tool call is waiting on the command channel.
    ///
    /// Carries nothing: the request itself travels over the channel, and this
    /// is only the wake. `App::user_event` requests a redraw for any user
    /// event, and `run_ui_and_paint` drains the whole queue, so one wake covers
    /// however many requests arrived alongside it.
    #[cfg(feature = "mcp")]
    McpRequest,
    /// egui asked for a repaint from a thread other than the GUI thread.
    ///
    /// Carries nothing: the redraw `App::user_event` asks for is the whole of
    /// it. A wake rather than a call to `Window::request_redraw` on that
    /// thread, which on macOS waits for the main thread while egui's lock is
    /// held; see [`repaint`].
    Repaint,
}

impl From<egui_winit::accesskit_winit::Event> for UserEvent {
    fn from(event: egui_winit::accesskit_winit::Event) -> Self {
        Self::AccessKit(event)
    }
}

/// Run the viewer with the process's own command line, `std::env::args()`
/// without the program name, and end the process if it fails. This is what the
/// `sfm-explorer` binary calls; see [`run_with_args`] for what it does.
///
/// On a [`RunError`] it prints the error's message to stderr and ends the
/// process with the error's [`RunError::exit_status`]. It is the only function
/// in the crate that ends the process.
pub fn run() {
    if let Err(error) = run_with_args(std::env::args().skip(1)) {
        eprintln!("{error}");
        std::process::exit(error.exit_status());
    }
}

/// Why [`run_with_args`] did not run the viewer until its window closed: the
/// message to show the person who started it, and the exit status a program
/// that exists only to run the viewer ends with.
///
/// The statuses are those of a command-line program: 2 when the command line is
/// wrong (it does not parse, or asks for `--mcp` in a build without the `mcp`
/// feature), and 1 when the viewer could not start for another reason (the MCP
/// endpoint could not bind its port, or the event loop, the window or its GPU
/// device could not be created).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunError {
    message: String,
    exit_status: i32,
}

impl RunError {
    /// A command line the viewer cannot act on: exit status 2.
    fn usage(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            exit_status: 2,
        }
    }

    /// A viewer that could not start: exit status 1.
    fn startup(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            exit_status: 1,
        }
    }

    /// What went wrong, for a person to read. It can run over several lines.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The status a process that exists to run the viewer exits with: 2 for a
    /// command line it cannot act on, 1 for anything else.
    pub fn exit_status(&self) -> i32 {
        self.exit_status
    }
}

impl std::fmt::Display for RunError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RunError {}

/// Run the viewer with the command line given, without the program name:
/// parse it, open the window, and return when the window closes.
///
/// The arguments are the ones the viewer's `--help` describes: `--mcp [PORT]`,
/// `--no-default-layout`, `--demo`, `-h` / `--help`, and the files to load.
/// With `--help` it prints the usage text to stdout and returns `Ok` without
/// opening a window.
///
/// It takes its arguments rather than reading `std::env::args()` so that a
/// caller other than the `sfm-explorer` binary can run it. The `sfmtool-py`
/// extension exposes it to Python as `sfmtool._sfmtool.run_explorer`, which
/// `sfm explorer` calls in the `sfm` process.
///
/// It does not end the process. A failure is returned as a [`RunError`] with
/// the message and the exit status [`run`] ends the binary with: status 2 when
/// the command line does not parse (an unknown option, or `--mcp=` followed by
/// something that is not a port number) or asks for `--mcp` in a build without
/// the `mcp` feature, and status 1 when the MCP endpoint cannot bind its port
/// or the event loop, the window or its GPU device cannot be created. The
/// command line is checked before anything else is done, so an error of status
/// 2 leaves the process as it found it. The MCP port is bound before the event
/// loop is created, so a bind failure does not use up the process's one event
/// loop. A failure while the window is being created closes it and ends the
/// event loop before the error is returned.
///
/// **Call it on the process's main thread, and once per process.** `winit`
/// creates its event loop only on the main thread, on every platform, and
/// panics when asked from another thread rather than returning an error. It
/// also refuses to create a second event loop in one process, which a second
/// call reports as a [`RunError`]. It also sets process-wide state that
/// outlives the call: it initializes the global `env_logger` logger, unless a
/// logger is already installed, and on Windows it sets the process's DPI
/// awareness. An MCP endpoint it started is stopped before it returns, once
/// the endpoint has written the replies it holds.
pub fn run_with_args(args: impl IntoIterator<Item = String>) -> Result<(), RunError> {
    let args = cli::parse(args).map_err(RunError::usage)?;
    if args.help {
        print!("{}", cli::USAGE);
        return Ok(());
    }
    // Refused here, before the event loop is created, rather than ignored: a
    // viewer that came up with no endpoint would leave the agent that asked for
    // it with nothing to connect to.
    #[cfg(not(feature = "mcp"))]
    if args.mcp_port.is_some() {
        return Err(RunError::usage(
            "This SfM Explorer build was made without the \"mcp\" feature, so --mcp has nothing \
             to start. Rebuild with it (it is on by default) to use the MCP endpoint.",
        ));
    }

    #[cfg(target_os = "windows")]
    unsafe {
        use windows::Win32::UI::HiDpi::{
            SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
        };
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    }

    // A logger installed earlier, by a previous call or by the program this
    // runs inside, is left in place.
    let _ = env_logger::try_init();

    // The first log entry, before anything is loaded: a session read back later
    // — next to an agent's transcript, or in a bug report — should say what it
    // was and when it started.
    let mut state = AppState::new();
    // The demo loads write in the system temporary directory, after a sweep
    // there of what ended viewers left behind.
    demo_data::start_in_temp_dir(&mut state);
    state.action_log.record_as(
        action_log::Actor::Viewer,
        action_log::Kind::Session,
        format!("SfM Explorer {} started", env!("CARGO_PKG_VERSION")),
    );

    // The MCP endpoint, if it was asked for. Bound before anything else is
    // created, so a port collision is reported on a terminal rather than
    // behind a window that came up looking fine, and so it does not use up the
    // process's one event loop. The server reaches the viewer through the
    // event loop's proxy, which does not exist yet: it goes into this slot once
    // the loop is built. A request that arrives before then waits in the
    // channel, which the first frame drains.
    #[cfg(feature = "mcp")]
    let mcp_proxy = Arc::new(std::sync::OnceLock::new());
    #[cfg(feature = "mcp")]
    let (mcp_rx, mcp_endpoint) = start_mcp(&mut state, args.mcp_port, &mcp_proxy)?.unzip();

    // Create DirectManipulation manager BEFORE the winit EventLoop so that
    // DM_POINTERHITTEST messages are generated for precision touchpad contacts.
    #[cfg(target_os = "windows")]
    let early_dm = match platform::windows::create_manager() {
        Ok(state) => Some(state),
        Err(e) => {
            log::warn!("Failed to create DirectManipulation manager: {:?}", e);
            None
        }
    };

    let event_loop = EventLoop::<UserEvent>::with_user_event()
        .build()
        .map_err(event_loop_error)?;
    let proxy = event_loop.create_proxy();
    #[cfg(feature = "mcp")]
    let _ = mcp_proxy.set(proxy.clone());

    // How a background worker gets an idle event loop to look at what it has
    // reported. A closure rather than the proxy, so that nothing reachable
    // from `AppState` knows what a `winit` proxy is.
    state.wake = Some({
        let proxy = proxy.clone();
        Arc::new(move || {
            let _ = proxy.send_event(UserEvent::Background);
        })
    });

    // Every path becomes its own scene node, in the order given, through one
    // background open that the first frames drive to its end. It starts after
    // the endpoint has been brought up, so the Action Log reads in the order
    // the session happened and a file named on the command line sits under the
    // session lines that explain where it came from. The window comes up while
    // the files are read, and the Background Tasks panel shows how far along
    // the open is.
    if !args.paths.is_empty() {
        state.open_files(args.paths.clone());
    }

    // `--demo`, after starting the files: the same background load the
    // dialog's Load button starts, at the point count the dialog offers, so
    // the node is indistinguishable from the menu's. It runs from the fast
    // queue behind the open, so its node is appended after the files'.
    if args.demo {
        state.load_demo(state.demo_num_points);
    }

    let egui_ctx = egui::Context::default();
    fonts::install(&egui_ctx);
    style::install(&egui_ctx);
    let mut app = App {
        proxy,
        egui_ctx,
        egui_winit_state: None,
        window: None,
        // wgpu state
        wgpu_device: None,
        wgpu_queue: None,
        wgpu_surface: None,
        wgpu_surface_config: None,
        egui_renderer: None,
        // app state
        state,
        viewer_3d: Viewer3D::new(),
        scene_graph: SceneGraphPanel::new(),
        image_browser: ImageBrowser::new(),
        image_detail: ImageDetail::new(),
        track_view: TrackView::new(),
        track_table: crate::track_table_panel::TrackTablePanel::new(),
        measurement_view: crate::measurement_view::MeasurementView::new(),
        intrinsics_detail: IntrinsicsDetail::new(),
        colour_model: crate::colour_model_panel::ColourModelPanel::new(),
        scene_renderer: SceneRenderer::new(),
        frame: Arc::new(Collector::new(false)),
        prev_frustum_length_scale: 0.0,
        prev_frustum_size_multiplier: 0.0,
        prev_selected_image: None,
        prev_selected_camera: None,
        prev_selected_point: None,
        prev_ray_source: None,
        prev_hidden_image: None,
        quit_requested: false,
        dropped_files: Vec::new(),
        startup_error: None,
        applied_title: String::new(),
        system_fonts: fonts::SystemFallback::new(),
        no_default_layout: args.no_default_layout,
        #[cfg(feature = "mcp")]
        mcp_rx,
        #[cfg(feature = "mcp")]
        mcp_deferred: Vec::new(),
        #[cfg(feature = "mcp")]
        mcp_input: mcp::InputQueue::default(),
        #[cfg(feature = "mcp")]
        surface_readable: false,
        #[cfg(target_os = "windows")]
        early_dm,
        #[cfg(target_os = "windows")]
        gesture_handler: None,
        #[cfg(target_os = "windows")]
        next_dm_update: None,
    };

    let ran = event_loop.run_app(&mut app);
    let startup_error = app.startup_error.take();
    // The viewer first, then the endpoint. A call queued for a frame that will
    // not come is refused as quitting, dropping the viewer drops every call it
    // was still holding, which answers each with an error, and the endpoint
    // then stops once it has written every reply in its hands: a `quit`'s
    // among them, which was sent on the frame that ended the loop.
    #[cfg(feature = "mcp")]
    app.refuse_mcp_after_quit();
    drop(app);
    #[cfg(feature = "mcp")]
    if let Some(endpoint) = mcp_endpoint {
        if !endpoint.stop(MCP_STOP_WITHIN) {
            log::warn!(
                "The MCP endpoint did not stop within {} seconds of the window closing.",
                MCP_STOP_WITHIN.as_secs()
            );
        }
    }
    // A window that could not be created ends the event loop cleanly, so its
    // error is the one to report rather than the loop's own result.
    if let Some(error) = startup_error {
        return Err(error);
    }
    ran.map_err(|e| RunError::startup(format!("The viewer's event loop failed: {e}")))
}

/// The error for an event loop `winit` would not create, which is what a second
/// run in one process, or a session with no display, runs into first.
fn event_loop_error(error: winit::error::EventLoopError) -> RunError {
    match error {
        winit::error::EventLoopError::RecreationAttempt => RunError::startup(
            "SfM Explorer has already run in this process, and winit allows only one event loop \
             per process. Run the viewer in a new process.",
        ),
        other => RunError::startup(format!(
            "Could not create the viewer's window event loop: {other}. Check that a display is \
             available."
        )),
    }
}

/// How long the closing viewer waits for its MCP endpoint to write the replies
/// it holds. A reply on loopback is written in well under a millisecond; this
/// is the bound on a client that stops reading, so it cannot hold the viewer
/// open.
#[cfg(feature = "mcp")]
const MCP_STOP_WITHIN: std::time::Duration = std::time::Duration::from_secs(2);

/// Bring the MCP endpoint up, or return `None` because it was not asked for.
///
/// **A bind failure stops the viewer from starting.** Two viewers on one port
/// is the common mistake, and a viewer that silently came up without the
/// endpoint the agent was told to use is worse than one that refused to start.
///
/// The endpoint line goes to stdout, because that is what a human pastes into
/// a client config; the error is returned, for the caller to report.
///
/// It runs before the event loop is built, so a bind failure leaves the
/// process's one event loop unused. `proxy` is empty until the loop exists, and
/// the server's wake does nothing until then.
#[cfg(feature = "mcp")]
fn start_mcp(
    state: &mut AppState,
    port: Option<u16>,
    proxy: &Arc<std::sync::OnceLock<EventLoopProxy<UserEvent>>>,
) -> Result<
    Option<(
        tokio::sync::mpsc::UnboundedReceiver<mcp::Request>,
        mcp::server::Endpoint,
    )>,
    RunError,
> {
    let Some(port) = port else {
        return Ok(None);
    };
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    // The server's whole access to the viewer: this channel, and a wake. A
    // closure rather than the proxy itself, so `mcp::server` depends on no
    // winit type and can be driven by a test with no event loop at all. Before
    // the proxy is in its slot there is no loop to wake, and the request waits
    // for the first frame.
    let proxy = Arc::clone(proxy);
    let busy = std::sync::Arc::clone(&state.busy_notice);
    let endpoint = mcp::serve(port, tx, busy, move || {
        if let Some(proxy) = proxy.get() {
            let _ = proxy.send_event(UserEvent::McpRequest);
        }
    })
    .map_err(|e| RunError::startup(e.to_string()))?;
    let address = endpoint.address;
    println!("SfM Explorer MCP endpoint: http://{address}/mcp");
    state.mcp = Some(state::McpStatus::new(address.port()));
    let url = state.mcp.as_ref().expect("just set").endpoint();
    state.action_log.record_as(
        action_log::Actor::Viewer,
        action_log::Kind::Session,
        format!("MCP endpoint listening on {url}"),
    );
    Ok(Some((rx, endpoint)))
}

pub(crate) struct App {
    pub(crate) proxy: EventLoopProxy<UserEvent>,
    pub(crate) egui_ctx: egui::Context,
    pub(crate) egui_winit_state: Option<egui_winit::State>,
    pub(crate) window: Option<Arc<Window>>,
    // Raw wgpu state (matching the working winit_wgpu test pattern)
    pub(crate) wgpu_device: Option<wgpu::Device>,
    pub(crate) wgpu_queue: Option<wgpu::Queue>,
    pub(crate) wgpu_surface: Option<wgpu::Surface<'static>>,
    pub(crate) wgpu_surface_config: Option<wgpu::SurfaceConfiguration>,
    pub(crate) egui_renderer: Option<eframe::egui_wgpu::Renderer>,
    // App state
    pub(crate) state: AppState,
    pub(crate) viewer_3d: Viewer3D,
    pub(crate) scene_graph: SceneGraphPanel,
    pub(crate) image_browser: ImageBrowser,
    pub(crate) image_detail: ImageDetail,
    pub(crate) track_view: TrackView,
    pub(crate) track_table: crate::track_table_panel::TrackTablePanel,
    pub(crate) measurement_view: crate::measurement_view::MeasurementView,
    pub(crate) intrinsics_detail: IntrinsicsDetail,
    pub(crate) colour_model: crate::colour_model_panel::ColourModelPanel,
    pub(crate) scene_renderer: SceneRenderer,
    /// Where this frame's own phases land: the uploads, the two draws and the
    /// present, which are nobody's operation and everybody's wait.
    ///
    /// Here rather than on [`AppState`] because that is what the panels borrow,
    /// and behind an `Arc` because the phase guards are opened around
    /// `&mut self` calls in the frame loop, which a guard borrowing a field of
    /// `self` could not be. Replaced at the top of every frame, which is both
    /// how it reads the detail level the Action Log currently holds and how the
    /// events of a frame that ended early are dropped.
    ///
    /// What becomes of the events is [`action_log::ActionLog::settle`]'s: they
    /// belong to whichever entries this frame stamped, because one upload and
    /// one draw showed all of them.
    pub(crate) frame: Arc<Collector>,
    pub(crate) prev_frustum_length_scale: f32,
    pub(crate) prev_frustum_size_multiplier: f32,
    pub(crate) prev_selected_image: Option<ImageRef>,
    /// `AppState::selected_camera` as of the previous frame: the sibling
    /// highlight is a per-image frustum color, so a camera selection moves it
    /// exactly as an image or point selection moves the other two.
    pub(crate) prev_selected_camera: Option<CameraRef>,
    /// What the frustum colours on screen were built from: the selected point
    /// and the identity of the value its track was read out of, so a version
    /// that leaves the selection where it is still re-lights the images that
    /// observe it. See `app::selected_point_source`.
    pub(crate) prev_selected_point: Option<(PointRef, crate::document::VersionSerial)>,
    /// What the track rays on screen were built from, so a frame can tell
    /// whether they still describe the value under them. See
    /// `app::track_ray_source`.
    pub(crate) prev_ray_source: Option<(PointRef, crate::document::VersionSerial)>,
    pub(crate) prev_hidden_image: Option<ImageRef>,
    /// Set by File > Quit and by an MCP `quit` that is not refused, and read by
    /// the event loop right after the frame that set it, which then exits; also
    /// set by a close request from the window system that finds nothing
    /// unsaved, which exits at once.
    /// Once it is set, `mcp::apply_as_agent` refuses every later tool call.
    pub(crate) quit_requested: bool,
    /// The files dropped on the window since the last frame, in the order the
    /// window system reported them. Winit reports each file of a drop as a
    /// `WindowEvent::DroppedFile` of its own, all before the redraw the drop
    /// asks for, so the next frame opens them together
    /// (`AppState::open_dropped`).
    pub(crate) dropped_files: Vec<std::path::PathBuf>,
    /// Why the window could not be created, set by `resumed` as it ends the
    /// event loop, and returned by [`run_with_args`] once `run_app` has
    /// returned.
    startup_error: Option<RunError>,
    /// Window title as last handed to the window manager, so the per-frame
    /// sync in `run_ui_and_paint` only calls `set_title` when it changes.
    /// Starts empty so the first frame always applies the real title.
    pub(crate) applied_title: String,
    /// The system font fallback for Han, Kana and Hangul, driven once a frame
    /// at the start of the egui pass. See [`fonts::SystemFallback`].
    pub(crate) system_fonts: fonts::SystemFallback,
    /// `--no-default-layout`: start from the stock grid whatever is saved at
    /// [`layout::default_layout_path`]. Read once, in `resumed`.
    pub(crate) no_default_layout: bool,
    /// Tool calls waiting to be applied, or `None` when no endpoint is running.
    ///
    /// Drained at the top of every frame ([`App::drain_mcp`]) and nowhere else:
    /// that one point is what makes a reply a snapshot taken with exclusive
    /// access rather than a read that could straddle a load.
    #[cfg(feature = "mcp")]
    pub(crate) mcp_rx: Option<tokio::sync::mpsc::UnboundedReceiver<mcp::Request>>,
    /// Tool calls whose answer needs this frame to have been rendered —
    /// `screenshot`, and only `screenshot`. Resolved in the readback phase,
    /// where the `wgpu::Device` already is.
    #[cfg(feature = "mcp")]
    pub(crate) mcp_deferred: Vec<(mcp::Deferred, tokio::sync::oneshot::Sender<mcp::Reply>)>,
    /// The `click`, `hover`, `drag`, `scroll`, `press_key` and `type_text`
    /// calls, run one after another: each feeds its events to egui a step per frame before the
    /// pass and is answered after the pass of its last frame.
    #[cfg(feature = "mcp")]
    pub(crate) mcp_input: mcp::InputQueue,
    /// Whether the window surface was configured with `COPY_SRC`, which is what
    /// a screenshot of the window reads back from. Set once, when the surface
    /// is first configured; a platform that refuses the usage leaves it false
    /// and every window screenshot is refused rather than attempted.
    #[cfg(feature = "mcp")]
    pub(crate) surface_readable: bool,
    #[cfg(target_os = "windows")]
    pub(crate) early_dm: Option<EarlyDmState>,
    #[cfg(target_os = "windows")]
    pub(crate) gesture_handler: Option<WinGestureHandler>,
    #[cfg(target_os = "windows")]
    pub(crate) next_dm_update: Option<Instant>,
}

impl ApplicationHandler<UserEvent> for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_some() || self.startup_error.is_some() {
            return;
        }
        if let Err(message) = self.open_window(event_loop) {
            // Drop the window, still hidden, and stop the loop; `run_with_args`
            // returns the error once `run_app` has returned.
            self.window = None;
            self.startup_error = Some(RunError::startup(message));
            event_loop.exit();
        }
    }

    #[allow(unused_variables)]
    fn new_events(&mut self, event_loop: &ActiveEventLoop, cause: winit::event::StartCause) {
        // Drive DirectManipulation updates on a timer (matching the working test).
        #[cfg(target_os = "windows")]
        if self.gesture_handler.is_some() {
            let now = Instant::now();
            let should_update = match cause {
                winit::event::StartCause::ResumeTimeReached { .. } => true,
                winit::event::StartCause::WaitCancelled {
                    requested_resume: Some(deadline),
                    ..
                } if now >= deadline => true,
                _ => false,
            };

            if should_update {
                if let Some(handler) = self.gesture_handler.as_ref() {
                    handler.update();
                }
                self.next_dm_update = Some(now + DM_UPDATE_INTERVAL);
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }

            if let Some(next) = self.next_dm_update {
                event_loop.set_control_flow(ControlFlow::WaitUntil(next));
            }
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: winit::window::WindowId,
        event: WindowEvent,
    ) {
        if let Some(egui_winit_state) = self.egui_winit_state.as_mut() {
            if let Some(window) = self.window.as_ref() {
                // On Windows a secondary or middle click reaches us as a
                // `Touch`, which egui would read as the primary button; the
                // platform layer hands back the `MouseInput` it should have
                // been. See `platform::windows::restore_mouse_button`.
                #[cfg(target_os = "windows")]
                let restored = platform::windows::restore_mouse_button(&event);
                #[cfg(not(target_os = "windows"))]
                let restored: Option<[WindowEvent; 2]> = None;

                // And every click that *is* passed through as a contact ends
                // with egui-winit forgetting where the pointer is, which costs
                // every plain `ScrollArea` its wheel and its trackpad pan until
                // the mouse next moves. See
                // `platform::windows::restore_pointer_after_click`. The
                // rewritten events above need none of this: dropping the
                // `Touch` drops the `PointerGone` with it.
                #[cfg(target_os = "windows")]
                let restored_pointer = restored
                    .is_none()
                    .then(|| platform::windows::restore_pointer_after_click(&event))
                    .flatten();
                #[cfg(not(target_os = "windows"))]
                let restored_pointer: Option<WindowEvent> = None;

                let mut repaint = false;
                match restored.as_ref() {
                    Some(events) => {
                        for event in events {
                            repaint |= egui_winit_state.on_window_event(window, event).repaint;
                        }
                    }
                    None => {
                        repaint = egui_winit_state.on_window_event(window, &event).repaint;
                    }
                }
                if let Some(moved) = restored_pointer.as_ref() {
                    repaint |= egui_winit_state.on_window_event(window, moved).repaint;
                }
                if repaint {
                    window.request_redraw();
                }
            }
        }

        match event {
            // The window's close button, Alt+F4, the taskbar's Close and, on
            // macOS, the application menu's Quit (`platform::macos`): the
            // window system asking to close, which asks what File ▸ Quit asks
            // (`AppState::request_quit`). With nothing unsaved the viewer ends
            // now, as it would after the frame File ▸ Quit was pressed in;
            // otherwise the close prompt is drawn in the next frame, in a
            // window brought back from the taskbar so the prompt can be seen.
            WindowEvent::CloseRequested => {
                if self.state.request_quit() {
                    self.quit_requested = true;
                    event_loop.exit();
                } else if let Some(window) = self.window.as_ref() {
                    window.set_minimized(false);
                    window.focus_window();
                    window.request_redraw();
                }
            }
            // A file dropped on the window. Kept for the next frame, which
            // opens every file of the drop as File ▸ Open opens the files
            // picked in its dialog (`App::run_ui_and_paint`).
            WindowEvent::DroppedFile(path) => {
                self.dropped_files.push(path);
                if let Some(window) = self.window.as_ref() {
                    window.request_redraw();
                }
            }
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    if let (Some(device), Some(surface), Some(config)) = (
                        self.wgpu_device.as_ref(),
                        self.wgpu_surface.as_ref(),
                        self.wgpu_surface_config.as_mut(),
                    ) {
                        config.width = size.width;
                        config.height = size.height;
                        surface.configure(device, config);
                    }
                }
            }
            WindowEvent::RedrawRequested => {
                self.run_ui_and_paint();
                // A frame that bailed early — GPU state not up yet, or a
                // surface that could not be presented — leaves any deferred
                // screenshot unanswered. Ask for another frame rather than let
                // it sit until the caller's timeout: an idle viewer requests no
                // redraws of its own, so nothing else would come along.
                #[cfg(feature = "mcp")]
                if !self.mcp_deferred.is_empty() || !self.mcp_input.is_empty() {
                    if let Some(window) = self.window.as_ref() {
                        window.request_redraw();
                    }
                }
                if self.quit_requested {
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    #[allow(unused_variables)]
    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        #[cfg(target_os = "windows")]
        if let Some(next) = self.next_dm_update {
            event_loop.set_control_flow(ControlFlow::WaitUntil(next));
        }
    }

    fn user_event(&mut self, _event_loop: &ActiveEventLoop, event: UserEvent) {
        match event {
            UserEvent::AccessKit(ak_event) => match ak_event.window_event {
                egui_winit::accesskit_winit::WindowEvent::ActionRequested(request) => {
                    if let Some(state) = self.egui_winit_state.as_mut() {
                        state.on_accesskit_action_request(request);
                    }
                }
                egui_winit::accesskit_winit::WindowEvent::InitialTreeRequested => {}
                egui_winit::accesskit_winit::WindowEvent::AccessibilityDeactivated => {}
            },
            // Nothing to do here for either of these: the redraw below is the
            // whole handling. What was reported is drained and applied at the
            // top of the frame the wake causes.
            UserEvent::Background => {}
            #[cfg(feature = "mcp")]
            UserEvent::McpRequest => {}
            UserEvent::Repaint => {}
        }
        if let Some(window) = self.window.as_ref() {
            window.request_redraw();
        }
    }
}

impl App {
    /// Create the window, its GPU surface and device, and the egui renderer
    /// around them, and show the window. The error is the message for a
    /// [`RunError`]: no window, no GPU adapter for its surface (on Linux, often
    /// a missing Vulkan driver), or no device.
    fn open_window(&mut self, event_loop: &ActiveEventLoop) -> Result<(), String> {
        // Step 1: Create window (raw winit, matching working test). It is
        // shown after AccessKit registers its UIAutomation provider.
        let attributes = WindowAttributes::default()
            .with_title(crate::state::WINDOW_TITLE_BASE)
            .with_inner_size(winit::dpi::LogicalSize::new(1280, 720))
            .with_min_inner_size(winit::dpi::LogicalSize::new(800, 600))
            .with_visible(false);
        // The application icon (`app_icon`). macOS ignores a window icon and
        // takes the Dock icon below instead.
        #[cfg(not(target_os = "macos"))]
        let attributes = attributes.with_window_icon(app_icon::window_icon());
        #[cfg(target_os = "windows")]
        let attributes = {
            use winit::platform::windows::WindowAttributesExtWindows;
            attributes.with_taskbar_icon(app_icon::taskbar_icon())
        };
        let window = Arc::new(
            event_loop
                .create_window(attributes)
                .map_err(|e| format!("Could not create the viewer's window: {e}"))?,
        );

        self.window = Some(window.clone());

        // On macOS, make the application menu's Quit (Cmd+Q) a close request,
        // so it asks `AppState::request_quit` as the close button does, and
        // give the application its Dock icon.
        #[cfg(target_os = "macos")]
        {
            platform::macos::route_quit_to_window(&window);
            platform::macos::set_dock_icon(app_icon::DOCK_ICON_PNG);
        }

        // Step 2: Raw wgpu setup, on the platform's backends in order of
        // preference: Vulkan then DirectX 12 on Windows, Metal on macOS,
        // Vulkan elsewhere (`gpu_backend`).
        let gpu_backend::WindowGpu {
            surface,
            adapter,
            device,
            queue,
        } = gpu_backend::open_window_gpu(window.clone())?;

        let size = window.inner_size();
        let mut surface_config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .ok_or("The GPU adapter does not support the window's surface.")?;
        // `COPY_SRC` on the swapchain is what lets the MCP `screenshot` tool
        // photograph the window the human is looking at rather than only the 3D
        // render target. `get_default_config` asks for `RENDER_ATTACHMENT`
        // alone, and a usage the surface does not advertise is a validation
        // error at `configure` — so it is added only where the platform allows
        // it (DX12, Vulkan and Metal all do in practice) and the viewer
        // remembers whether it got it. The same config is what `resize`
        // reconfigures with, so the flag survives a resize.
        let surface_readable = surface
            .get_capabilities(&adapter)
            .usages
            .contains(wgpu::TextureUsages::COPY_SRC);
        if surface_readable {
            surface_config.usage |= wgpu::TextureUsages::COPY_SRC;
        }
        surface.configure(&device, &surface_config);
        log::debug!(
            "surface {:?}, readable: {surface_readable}",
            surface_config.format
        );
        #[cfg(feature = "mcp")]
        {
            self.surface_readable = surface_readable;
        }

        // Step 3: Initialize DirectManipulation AFTER wgpu (matching working test order)
        #[cfg(target_os = "windows")]
        self.try_init_gesture_handler();

        // Step 4: Create egui renderer (uses raw wgpu device, not Painter)
        let egui_renderer = eframe::egui_wgpu::Renderer::new(
            &device,
            surface_config.format,
            eframe::egui_wgpu::RendererOptions::default(),
        );

        // Step 5: Set up egui-winit integration
        let max_texture_side = device.limits().max_texture_dimension_2d as usize;
        let mut egui_winit_state = egui_winit::State::new(
            self.egui_ctx.clone(),
            ViewportId::ROOT,
            event_loop,
            Some(window.scale_factor() as f32),
            event_loop.system_theme(),
            Some(max_texture_side),
        );

        // Repaint callback: a redraw on this thread, the GUI thread, and a
        // wake through the proxy on any other (see `repaint`).
        let repaint_window = window.clone();
        let repaint_proxy = self.proxy.clone();
        self.egui_ctx
            .set_request_repaint_callback(repaint::repaint_callback(
                move || repaint_window.request_redraw(),
                move || {
                    let _ = repaint_proxy.send_event(UserEvent::Repaint);
                },
            ));

        // Initialize AccessKit so egui's widget tree is visible to UIAutomation
        // (and screen readers). Must happen after egui_winit_state is created
        // but while the window is still hidden.
        egui_winit_state.init_accesskit::<UserEvent>(event_loop, &window, self.proxy.clone());
        self.egui_ctx.enable_accesskit();

        self.wgpu_device = Some(device);
        self.wgpu_queue = Some(queue);
        self.wgpu_surface = Some(surface);
        self.wgpu_surface_config = Some(surface_config);
        self.egui_renderer = Some(egui_renderer);
        self.egui_winit_state = Some(egui_winit_state);

        // The default layout, if the human saved one — window and panels both,
        // through the same path as Panels ▸ Load Layout…. Applied while the
        // window is still hidden, so a saved "maximized on the left monitor"
        // comes up that way rather than appearing at 1280 × 720 in the middle
        // and jumping. A file that is absent is nothing: no entry, no log line.
        if !self.no_default_layout {
            if let Some(path) = layout::default_layout_path().filter(|path| path.is_file()) {
                let mut host = window.clone();
                self.state.load_layout_file(&mut host, &path);
            }
        }

        window.set_visible(true);

        // Schedule initial DM update and repaint
        #[cfg(target_os = "windows")]
        if let Some(next) = self.next_dm_update {
            event_loop.set_control_flow(ControlFlow::WaitUntil(next));
        }

        window.request_redraw();
        Ok(())
    }
}

#[cfg(test)]
mod tests;
