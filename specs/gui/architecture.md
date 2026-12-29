# GUI Architecture

SfM Explorer, the sfmtool 3D viewer, is a native Rust application in the
`sfm-explorer` crate. It opens a `winit` window, draws the 3D scene with `wgpu`,
and draws its panels with `egui` inside the same frame, running its own event
loop rather than eframe's. `pixi run gui` runs the crate's `sfm-explorer`
binary; `sfm explorer` calls the viewer in its own process through
`run_explorer` in the `sfmtool._sfmtool` extension. Both reach
`sfm_explorer::run_with_args`. `lib.rs` owns the window and the event loop,
`app.rs` runs each frame, `dock.rs` routes the panels, `scene_renderer/` owns
the GPU passes and `state.rs` holds the application state. This spec records why the viewer is built on this stack, what each
module is responsible for, the order of the render passes, how it is built and
launched, its performance targets, what differs per platform, and how it is
tested.

For the user experience goals driving these choices, see
[user-experience.md](user-experience.md).

---

## Technology Stack

### Decision: Rust with PyO3 Bindings

The GUI is implemented in Rust and exposed to Python via PyO3. A pure Python
GUI (PyQt + VisPy/Open3D) was considered but discarded due to performance
concerns with 10M+ points and GIL limitations for background image loading.

| Component | Choice | Notes |
|-----------|--------|-------|
| GUI Framework | **egui** | Immediate mode, rendered via wgpu (using `egui_wgpu` from the `eframe` crate) |
| 3D Rendering | **wgpu** | WebGPU API, Vulkan/Metal/DX12 backends |
| Window Management | **winit** | Cross-platform window creation and event loop |
| Python Bindings | **PyO3** | Zero-copy numpy array passing |
| Build Tool | **maturin** | Builds Rust extensions as Python wheels |

### Why This Stack

- **egui + wgpu**: Proven combination (used by Rerun, others)
- **Performance**: Native rendering loop, no GIL, true multithreading
- **Scale**: wgpu handles 10M+ points trivially via GPU instancing
- **Cross-platform**: Single codebase for Windows/macOS/Linux
- **Future**: Can compile to WASM for web deployment

### Key Rust Crates

| Crate | Purpose |
|-------|---------|
| `nalgebra` | Linear algebra (quaternions, matrices, transforms) |
| `image` | Image loading and resizing for thumbnails |
| `rayon` | Parallel iterators |
| `eframe` | Used for its `egui_wgpu` sub-crate (renderer + screen descriptor), not the eframe event loop |
| `egui` + `egui-winit` | Immediate-mode UI + winit integration |
| `egui_dock` | Dockable tab layout for multi-panel interface |
| `skrifa` | The font parser egui uses, at epaint's version; checks a system font file before egui is given it (§ "Fonts") |
| `winit` | Window creation and event loop |
| `pollster` | Blocking executor for wgpu async operations |
| `rfd` | Native file open dialogs |
| `windows` | Windows API bindings for DirectManipulation (Windows-only) |
| `mimalloc` | The global allocator of the `sfm-explorer` binary ([`main.rs`](../../crates/sfm-explorer/src/main.rs)), the one the extension sets for `sfm explorer` ([python-bindings.md § "The global allocator"](../python-bindings.md#the-global-allocator)); the library sets none |

### Why Custom Event Loop (Not eframe)

The GUI uses a custom winit + wgpu event loop rather than eframe (egui's
built-in framework) because of a Windows-specific incompatibility:
DirectManipulation for precision touchpad support does not work on windows
created through eframe's `WgpuWinitApp::resumed()` code path. The symptom is
that `DM_POINTERHITTEST` is never generated, preventing trackpad gesture
recognition.

The custom event loop creates the winit window directly and integrates egui
via `eframe::egui_wgpu` (the wgpu renderer from the eframe crate, used
standalone without eframe's event loop), giving full control over
DirectManipulation initialization order. See [windows-precision-touchpad.md](windows-precision-touchpad.md)
for the DirectManipulation details.

---

## Crate Structure

```
sfmtool/
├── Cargo.toml                    # Workspace root
├── crates/
│   ├── sfmtool-sfmr-format/      # .sfmr file read/write/verify
│   │   └── src/
│   │       ├── types.rs          # SfmrCamera, SfmrData, SfmrMetadata
│   │       ├── read.rs           # .sfmr archive reading
│   │       ├── write.rs          # .sfmr archive writing
│   │       └── verify.rs         # .sfmr integrity verification
│   │
│   ├── sfmtool-sift-format/      # .sift file read/write/verify
│   │   └── src/
│   │       ├── types.rs          # SiftData, SiftMetadata
│   │       ├── read.rs           # .sift archive reading
│   │       ├── write.rs          # .sift archive writing
│   │       └── verify.rs         # .sift integrity verification
│   │
│   ├── sfmtool-core/             # Core data structures and algorithms
│   │   └── src/
│   │       ├── camera.rs         # Camera struct (position, orientation, target_distance)
│   │       ├── reconstruction.rs # SfmrReconstruction, SfmrImage, Point3D
│   │       ├── frustum.rs        # Frustum corner computation
│   │       └── ...               # Feature matching, alignment, spatial indexing
│   │
│   ├── sfm-explorer/              # GUI application
│   │   ├── assets/icon/          # The application icon: SVG source, PNG sizes, .ico
│   │   ├── build.rs              # Windows manifest and .exe icon resource
│   │   ├── examples/             # DirectManipulation reference examples (feature-gated)
│   │   └── src/
│   │       ├── main.rs           # Thin entry-point shim (calls into lib.rs)
│   │       ├── lib.rs            # Winit event loop, wgpu setup, window/DPI plumbing
│   │       ├── gpu_backend.rs    # The backend and adapter the window draws through: Vulkan before DX12 on Windows, the high-performance GPU
│   │       ├── app.rs            # Per-frame pipeline: uploads, render passes, egui pass
│   │       ├── app_icon.rs       # The embedded window icons
│   │       ├── dock.rs           # egui_dock Tab enum and TabViewer impl (12 panels)
│   │       ├── dock/tab_bars.rs  # Scrolling a raised panel's tab into view in its tab bar
│   │       ├── viewer_3d/        # ViewportCamera, interaction, fly navigation
│   │       │   ├── mod.rs        # Viewer3D state and per-frame `show`
│   │       │   ├── camera.rs     # ViewportCamera + clip-plane / FOV control
│   │       │   ├── input.rs      # Mouse / scroll / pinch / keyboard dispatch
│   │       │   └── overlay.rs    # Status text + grid overlay
│   │       ├── scene_renderer/   # GPU rendering pipeline
│   │       │   ├── mod.rs        # SceneRenderer struct, initialization
│   │       │   ├── render.rs     # Multi-pass render method
│   │       │   ├── readback.rs   # GPU pick + depth readback
│   │       │   ├── sizing.rs     # Texture creation and resize
│   │       │   ├── uniforms.rs   # Uniform buffer updates
│   │       │   ├── gpu_types.rs  # GPU data struct definitions, pick tags, constants
│   │       │   ├── overlay_ribbons.rs # The overlay ribbon store: one buffer, a region per overlay producer
│   │       │   ├── compass.rs          # Orientation-compass mesh generation
│   │       │   ├── distorted_mesh.rs   # Tessellated mesh for distorted cameras
│   │       │   ├── upload/       # Per-resource GPU data upload
│   │       │   │   ├── mod.rs          # Upload module wiring
│   │       │   │   ├── points.rs       # Point cloud instance buffer
│   │       │   │   ├── frustums.rs     # Frustum edges, image quads, color buffer
│   │       │   │   ├── thumbnails.rs   # Camera thumbnail atlas
│   │       │   │   ├── patches.rs      # Patch instances + bitmap atlas
│   │       │   │   ├── bg_image.rs     # Camera-view background image
│   │       │   │   └── track_rays.rs   # Selected-point observation rays, a producer of the overlay ribbon store
│   │       │   └── pipelines/    # Per-pass pipeline creation
│   │       │       ├── mod.rs          # Pipeline module re-exports
│   │       │       ├── points.rs       # Point splat pipeline
│   │       │       ├── edl.rs          # Eye-Dome Lighting post-process pipeline
│   │       │       ├── frustum.rs      # Frustum wireframe pipeline
│   │       │       ├── image_quad.rs   # Pinhole image quad pipeline (instanced)
│   │       │       ├── distorted_quad.rs # Distorted image quad pipeline (indexed)
│   │       │       ├── bg_image.rs     # Shared background-image bind group resources (layout, uniform, sampler)
│   │       │       ├── bg_distorted.rs # Background image pipeline (distorted; the only BG mesh pipeline)
│   │       │       ├── patch.rs        # Patch/surfel rendering pipeline
│   │       │       └── target.rs       # Target indicator pipeline
│   │       ├── state.rs              # Shared application state (AppState)
│   │       └── state/
│   │           └── ops.rs        # AppState's reconstruction operations (align)
│   │       ├── demo_data.rs          # Load Demo Data: the temporary workspaces, their locks, the sweep at start
│   │       ├── layout.rs             # The layout document: window placement + panel arrangement
│   │       ├── window.rs             # WindowHost, the window snapshot, and the `window` section
│   │       ├── image_browser.rs      # Thumbnail strip with horizontal scrolling
│   │       ├── image_menu.rs         # The image menu, shared by image rows, thumbnails, frustums and Colour Model rows
│   │       ├── add_image_to_tracks.rs # The image menu's Add Image to Tracks: gate, background job, log line
│   │       ├── image_detail/         # Full-resolution image display panel
│   │       │   ├── mod.rs            # Panel state and per-frame `show`
│   │       │   ├── input.rs          # Pan / zoom / hover dispatch
│   │       │   └── overlay.rs        # Feature + reprojection overlays
│   │       ├── colour_model_panel.rs # Colour Model: the header and the images' table and histograms
│   │       ├── colour_model_panel/   # The cameras' plots (cameras.rs), the points' histogram (points.rs), the residuals' histograms (residuals.rs), and the figures (figures.rs) the MCP tools read too
│   │       ├── colour_residuals.rs   # The colour residual cache, and Compute colour residuals, which fills it
│   │       ├── histogram.rs          # The histogram Camera Intrinsics, Colour Model and the measurement scale dialog draw
│   │       ├── plot.rs               # The palette, scale, axes, rules and curve strokes the hand-painted plots share
│   │       ├── track_table_panel.rs  # Track Table: every point as a row, its query and row list
│   │       ├── track_table_panel/    # The table job (job.rs) that fills the track table cache
│   │       ├── table_sort.rs         # The heading-click sort rule Track View, Track Table and Colour Model share
│   │       ├── track_view/           # Track View: the Edit checkbox and its one body
│   │       │   ├── mod.rs            # The box, the empty state, and the choice of mode
│   │       │   └── body/             # One track, Viewed (Edit clear) or Edited (Edit ticked)
│   │       │       ├── mod.rs        # Body state, header, toolbar, threshold boxes
│   │       │       ├── table.rs      # Observation table, rows, Keep or Verdict column
│   │       │       ├── tile.rs       # Per-observation tiles
│   │       │       ├── crop.rs       # Per-observation crops of the photograph
│   │       │       ├── surface_plot.rs # Self-similarity surface plots
│   │       │       └── patch.rs      # The tile's warp and the stored bitmap's picture
│   │       ├── bench.rs              # Every bench step as a version of the node
│   │       ├── bench/live.rs         # The live evaluation of every bench track
│   │       ├── colormap.rs           # Shared colour ramps for overlays
│   │       ├── context_menu.rs       # The context-menu builder every panel opens with
│   │       ├── metrics.rs            # Reprojection error, ray angles, triangulation diagnostics
│   │       ├── texture.rs            # RGB thumbnails expanded to egui's RGBA ColorImage
│   │       ├── widget_name.rs        # The AccessKit name of a control no visible text names
│   │       ├── platform/
│   │       │   ├── mod.rs
│   │       │   ├── macos.rs      # The application menu's Quit made a close request; the Dock icon
│   │       │   └── windows.rs    # DirectManipulation touchpad integration
│   │       └── shaders/
│   │           ├── common.wgsl         # Prelude prepended to six scene shaders: ReconUniforms, PICK_TAG_*, INF_DEPTH, MASK_*
│   │           ├── points.wgsl         # Point splat rendering
│   │           ├── edl.wgsl            # Eye-Dome Lighting post-process
│   │           ├── frustum.wgsl        # Frustum wireframe rendering
│   │           ├── image_quad.wgsl     # Image texture on frustum far plane (pinhole)
│   │           ├── distorted_quad.wgsl # Tessellated image quad (distorted cameras)
│   │           ├── bg_image_distorted.wgsl # Background image rendering (distorted)
│   │           ├── patch.wgsl           # Patch/surfel rendering
│   │           ├── target_indicator.wgsl # Rotating 3D compass / world-up indicator at target
│   │           └── bench_track.wgsl     # The overlay ribbon store's figures: track rays, the bench's focused item, the measurements (post-EDL)
│   │
│   ├── sfmtool-colmap/           # COLMAP format read/write
│   │   └── src/
│   │
│   └── sfmtool-py/               # PyO3 bindings
│       └── src/
│           └── lib.rs            # Python module (sfmtool._sfmtool)
```

The points, frustum, image quad, distorted quad, patch and bench track
pipelines build their shader source as `common.wgsl` followed by their own
file, so a new scene shader that reads the per-recon block or writes a pick ID
is prepended the same way rather than declaring those values again. See
[scene-graph.md](scene-graph.md#per-recon-uniforms) § "Per-recon uniforms".

### Module Responsibilities

| Module | Responsibility |
|--------|---------------|
| `main.rs` | Thin entry-point shim (~6 lines) that calls into `lib::run`. |
| `lib.rs` | Window creation, wgpu device/surface, DirectManipulation init, `winit` event loop, Windows DPI awareness, `egui_dock` `DockState` initialization from `Layout::default()` ([panel-layout.md](panel-layout.md)). |
| `repaint.rs` | egui's repaint callback: a redraw when egui calls it on the GUI thread, and a `UserEvent::Repaint` sent through the event loop's proxy when it calls it on any other, such as a rayon task that has just read a photograph. See § "macOS" below for why a task must not call `Window::request_redraw`. |
| `app_icon.rs` | The application icon's PNG sizes, embedded per platform and decoded into the window icons `lib.rs` creates the window with ([application-icon.md](application-icon.md)). |
| `app.rs` | The per-frame pipeline (`App::run_ui_and_paint`): per-frame uploads (a camera-view step landing with its photograph, points, frustums, frustum colors, thumbnails, track rays, bg image, clip planes), camera-uniform updates, scene encoder + render passes, egui pass with the dock UI, AccessKit propagation, surface acquire/present, pick-result dispatch. |
| `app/menu.rs`, `app/modals.rs`, `app/save.rs` | The menu bar and keyboard shortcuts, modal answers and deferred closes, and File-menu save handling, respectively. The egui pass calls them in that order before drawing the dock. |
| `dock.rs` | `Tab` enum (12 variants) and `egui_dock::TabViewer` implementation: routes each tab to its panel's `show()` and threads the cross-panel `*Response` shape into `AppState`. |
| `viewer_3d/` | `ViewportCamera` (wraps `Camera` from sfmtool-core with FOV/clip planes), orbit/pan/zoom math, WASD fly navigation with Q/E tilt, input handling (mouse/trackpad/keyboard), Alt-mode target control, camera view mode, grid drawing. `mod.rs` orchestrates; `camera.rs`/`input.rs`/`overlay.rs` own the sub-concerns; `display.rs` lists the HUD's display fields, which the HUD and the MCP `viewer_3d_display` tools share. |
| `scene_renderer/` | All GPU pipeline management across ~14 modules: texture creation/resize, point upload, frustum upload (pinhole + distorted), thumbnail texture array atlas loading, uniform updates, multi-pass rendering, GPU readback, per-pass pipeline creation (`pipelines/` subdirectory). |
| `state.rs` | `AppState` struct: reconstruction data, visibility toggles, selected image/points, hover state, rendering parameters, the dock, and the window snapshot — plus the small selection and lookup accessors the panels call every frame. |
| `state/ops.rs` | `AppState`'s reconstruction *operations*, as a second `impl` block: `align_node`, which runs a fit, moves the node by its answer, and writes the sentence the user reads about it. |
| `demo_data.rs` | *File > Load Demo Data* and `--demo` as a background task: `start_load_demo` and `load_demo`, the worker's `load_demo_job` (render the demo scene, write it as a workspace, open its `demo.sfmr`), the temporary workspaces it writes and their lock files (`DemoWorkspaces`, whose `Drop` deletes them at exit), and the `sweep` at start that deletes those of ended viewers. See [background-tasks.md](background-tasks.md) § "Loading demo data". |
| `state/open.rs` | Opening a file as a background task: `start_open` and `open_files`, the worker's `open_job` (the read, then the thumbnails and patch bitmaps a file lacks, built for display), and `append_opened`, which makes the nodes when the task lands. See [background-tasks.md](background-tasks.md) § "Opening a file". |
| `layout.rs` | The layout document — the window's placement and the panel arrangement, its JSON, and the `AppState` operations the Panels menu and the MCP tools share. See [panel-layout.md](panel-layout.md). |
| `window.rs` | What the window is (`WindowInfo`, `WindowState`, `MonitorInfo`), the `window` section of a layout document (`WindowChange`, `MonitorRect`, `fit_to_monitor`), and the `WindowHost` seam every `winit` window call goes through — five primitives and the provided `apply` that orders them. |
| `image_browser.rs` | Horizontally-scrollable thumbnail strip with click-to-select, double-click to enter camera view, a right click that opens the image menu on a thumbnail, gesture-driven panning, lazy thumbnail loading, navigation minibar + animation playback. |
| `image_menu.rs` | The image menu: `show`, which lays out an image's context-menu entries (`Resect Image`, `Add Image to Tracks`, `Move Camera`, `Delete Image`) with their greyed states and gives back the one chosen, and `AppState::image_menu`, which says why each is greyed. A Scene tree image row, an Image Browser thumbnail, a frustum in the 3D view and a Colour Model panel row all call `show`, and the dock carries the entry out through one function. See [scene-graph.md](scene-graph.md) § "Image menu". |
| `image_detail/` | Full-resolution image display for the selected camera, with lazy loading, aspect-ratio-preserving fit, pan/zoom that persists across image and reconstruction switches, and 7 overlay modes. |
| `track_view/` | Track View ([track-view.md](track-view.md)). `mod.rs` draws the *Edit* checkbox, which reads the focused item, and the empty state, and hands the rest to `body/`, the one body that draws a track in two modes: with *Edit* clear the viewed track, the selected point read as an editable track off every bench, read-only, with the point's summary in the header and a *Verdict* column the session's read-only bars colour; with *Edit* ticked the focused item of the selected node's bench, with its verdict switches, the threshold boxes that apply to it, and the toolbar that fits, moves the stage, splits and commits. Both show the crop, the rendered tile, the ZNCC and self-similarity readings and the evaluation's state. `table.rs` draws the table, `tile.rs` and `crop.rs` the two pictures per row and their hover views, `patch.rs` the warp and the stored bitmap's conversion. The header's triangulation numbers are `metrics.rs`, at the crate root. |
| `track_table_panel.rs`, `track_table_panel/` | The Track Table panel ([track-table.md](track-table.md)): the query it keeps as panel state, the row list it computes again only when the query, the version or the cached columns change, the virtualised rows, and in `job.rs` the quiet *Track Table columns* job that fills the track table cache (`track_table.rs`) it shares with `find_points`. `table_sort.rs` holds the heading-click sort rule it shares with Track View and the Colour Model panel. |
| `colour_model_panel.rs`, `colour_model_panel/` | The Colour Model panel ([colour-model-panel.md](colour-model-panel.md)): the header, the sortable table of the images' colour records and their histograms, in `cameras.rs` the plots of each camera's vignetting and response, in `residuals.rs` the histograms of the views' colour residuals, and in `figures.rs` the numbers, which the MCP tools `get_colour_model` and `get_colour_records` read too. `colour_residuals.rs` holds the cache of the residuals and the operation that fills it, which `get_colour_residuals` reads too. |
| `histogram.rs`, `plot.rs` | The histogram's bins, painting and pointer, which the Camera Intrinsics panel, the Colour Model panel and the measurement scale dialog share, and the palette, linear scale and 1/2/5 tick ladder it shares with the projection plot and the Colour Model panel's camera plots, with the axes, labelled rules and solid-then-dotted line those two share. |
| `bench.rs` | Every step on a node's bench, as a version of that node: the `AppState` methods that call the pure `sfmtool_core::bench` steps, push one version and write one Action Log row, and the two that read photographs as background tasks. `bench/live.rs` keeps every track evaluated against its current inputs, on a worker of its own, with no version and no row. See [bench.md](bench.md). |
| `goto_point.rs` | Go to Point: parses a typed point index or `pt3d_<hash>_<index>` ID, resolves it against the loaded scene (bare index → selected node, hash → the node carrying it), and owns the modal that collects it. Parse and lookup are plain functions over the scene slice; the dialog returns a `PointRef` rather than applying it. See [goto-point.md](goto-point.md). |
| `save_minimal_prompt.rs` | The workspace path `File > Save As Minimal...` asks about once its file dialog has named a file: a `SaveMinimalPrompt` holding the chosen file and the text of the field, prefilled with the path the save would measure, and reporting a `SaveMinimalAnswer` for the caller to write with rather than writing anything itself. See [saving.md](saving.md) § "The workspace path prompt". |
| `colormap.rs` | The two color ramps — `ERROR_COLORMAP` and `QUALITY_COLORMAP` — one `ramp(value, vmin, vmax, &Colormap)` that samples either, and the colorbar legend the heatmap overlays draw. |
| `context_menu.rs` | `on_secondary_click(&response)`, the builder every context menu in the window is opened with. It is `egui::Popup::context_menu` restricted to `clicked_by(Secondary)`, since egui's own builder also opens on a long touch, and on Windows the left mouse button reaches egui as a touch contact, so a left press rested for 0.8 s would otherwise put the menu up. `on_secondary_click_where(&response, here)` is its form for a widget that hit-tests its own parts, such as the Image Browser strip, and `once_decided(&response, open, at)` its form for the 3D view's menu, which opens at the click's place once the pick at the click's pixel is read back. Its module documentation gives the reason in full. `scroll_to_fit(ui, contents)` draws a menu's entries in a scroll area no higher than the window, for a menu that can be taller than it; the Scene panel's reconstruction row menu is drawn through it. |
| `fonts.rs` | The viewer's fonts: egui's bundled `FontDefinitions` with Hack added as the proportional family's last face, installed on the egui context when it is made; `fonts/system.rs` adds faces the operating system has for Han, Kana and Hangul once text needs them, after checking each file with skrifa, the font parser egui uses. See § "Fonts" below. |
| `style.rs` | The style the egui context starts with, installed on it when it is made: egui's default, with the rubber band of every scroll area turned off. See § "Style" below. |
| `metrics.rs` | Triangulation numerics: per-observation reprojection error and ray angle, whole-track condition number and inverse-depth z-score, and the widest pairwise ray angle. At the crate root because three surfaces quote the same numbers — Track View's table, the Image Detail overlay's heatmaps, and the MCP `get_point` tool. |
| `texture.rs` | `thumbnail_color_image`, which expands one display thumbnail, 3-channel RGB, into the RGBA `egui::ColorImage` the Image Browser uploads, reading the extent off the thumbnail rather than assuming the 128-pixel edge the `.sfmr` format stores, and `rgb_to_color_image` under it. Image Detail's photograph tiles, which have one to four channels, are converted by `texture_image` in `image_detail/photograph_tiles.rs`. |
| `property_sheet.rs` | The form that edits any settings value: `show_sheet`, which draws a `sfmtool_params::Sheet` and returns the edits made, and `PropertySheet`, which holds the value, applies them and keeps each op's settings while another is chosen. See [property-sheet.md](property-sheet.md). |
| `settings_prompt.rs` | The settings dialog: `SettingsPrompt`, a window with the property sheet of an operation's params, `Run` and `Cancel`, opened on a target, and the `Settings` trait a dialog says what differs with (the schema, the check that makes what `Run` answers with, the title and the first line). It names no operation. See [property-sheet.md](property-sheet.md) § "The settings dialog". |
| `normal_settings_prompt.rs` | The settings dialog that `Refine All Normals ▸ With Settings...` opens on a reconstruction and Track View's *Normal With Settings...* on a bench track: its `Settings`, with the two targets and the check that makes the `NormalStep` to run, and the functions of `AppState` that open and draw it. See [edits/refine-all-normals.md](edits/refine-all-normals.md) § "The settings dialog". |
| `op_settings_prompt.rs` | The settings dialog of an op that `AppState::start_op` runs, such as the ones `Expand All Track Views...` and `Prune Covered Observations...` open on a reconstruction: its `Settings`, whose words, form and check are the op's, and the functions of `AppState` that open and draw it. It names no op. See [property-sheet.md](property-sheet.md) § "The dialog of an op". |
| `widget_name.rs` | `set_widget_name(&response, name)`, which gives a control its own AccessKit label: a control that no visible text names, such as a number box followed only by a unit, and a button that shows only a glyph. A control with a label beside it is linked to that label with `Response::labelled_by` instead. The rule for how each is worded, and the name `get_widgets` lists it under, is in [mcp-server.md](mcp-server.md) § "`get_widgets`". |

---

## Rendering Pipeline

The renderer uses a multi-pass architecture with three color render targets
plus hardware depth. All scene geometry shares the same depth buffer for
correct mutual occlusion.

### Render Targets

| Target | Format | Purpose |
|--------|--------|---------|
| Color | Rgba8UnormSrgb | Visible scene color |
| Linear depth | R32Float | EDL shading + depth readback for Alt+click |
| Pick ID | R32Uint | Entity identification (hover + click) |
| HW depth | Depth32Float | Z-test during rendering |

These four formats are declared once, in `scene_renderer/gpu_types.rs`, as
`GBUFFER_COLOR_FORMAT` / `GBUFFER_LINEAR_DEPTH_FORMAT` / `GBUFFER_PICK_FORMAT` /
`HW_DEPTH_FORMAT`, alongside the reversed-Z `GBUFFER_DEPTH_STATE` and the
`gbuffer_targets(color_blend)` helper that builds the three-target array. Both
sides of the contract read them: `scene_renderer/sizing.rs` allocates the
textures and every pass-1 pipeline in `scene_renderer/pipelines/` declares its
targets. `pipelines/tests.rs` binds every pass-1 pipeline inside a pass
built from the same constants, so a producer that drifts from the consumer
fails headlessly rather than at the first frame on a real GPU.

### Colour spaces

**A colour held as `u8` is sRGB-encoded; a colour held as floating point in a
scene shader is linear light.** The scene's colour targets, the G-buffer's
colour and the EDL output, are `Rgba8UnormSrgb`: the hardware takes what a
shader writes as linear and encodes it on write, and decodes a sample of an
`*Srgb` texture to linear on read. So:

- **A colour stays sRGB-encoded in every buffer that holds it as bytes**: a
  point's stored colour, a frustum's colour word, an overlay piece's colour
  (`OverlayInstance::color`, `BenchDiscVertex::color`), the bench's violets and
  the track rays' orange as `u8` constants. Converting to linear before
  quantizing to 8 bits would lose the precision of the dark levels, where the
  transfer function is steepest.
- **The conversion happens in `f32`, where the byte becomes a float.** A
  shader unpacks a packed colour with `unpack_srgb_rgba` in `common.wgsl`,
  which applies the exact piecewise sRGB transfer function (IEC 61966-2-1)
  to the colour channels and leaves the alpha linear. A CPU value bound for a
  shader is decoded on the CPU when it becomes a float: the tint's colour in
  `NodeTint::to_uniform`. The target encodes every decoded byte back to
  itself, so a point is drawn in its stored colour.
- **A texture sampled through an `*Srgb` format decodes on its own**: the
  camera thumbnails, the background photograph and the patch atlas need no
  shader code, and the EDL pass reads the G-buffer back in linear light.
- **A colour constant written in a shader is linear.** One that names an sRGB
  colour is written as that colour's linear value, with the sRGB triple named
  on the line before it (`// sRGB (235, 30, 30)` over `FAILURE_COLOR`), and a
  pipeline test checks each pair. Constants of 0 and 1 are the same in both
  spaces, so the selection's yellow and the hover's cyan are written as they
  are. A `wgpu::Color` clear value is linear too: the background's
  (30, 30, 35) is cleared as `(0.012983, 0.012983, 0.016807)`, and the EDL
  pass's `BACKGROUND_COLOR` holds the same values.

**The exception is the measurements' layer** (`MEASUREMENT_TARGET_FORMAT`,
`Rgba8Unorm`), which egui composites over the scene as it composites its own
painting ([measurement-view.md](measurement-view.md) § "Drawing
measurements"). egui works on encoded values, so the layer holds them: the
measurements' pipeline is built on the overlay shader's `vs_measurement`
entry, which draws each piece's bytes as they are, with no decoding. Those
bytes are egui's own premultiplied ones (`Color32::to_array`) rather than a
colour with the alpha divided out, since a division rounded back to a byte
would move a translucent colour off what egui painted; the overlay pass's blend
is premultiplied for that reason, and the scene's pieces are premultiplied in
the shader after decoding.

### Pass Order

`SceneRenderer::render` (`scene_renderer/render.rs`) records Passes 0 to 2b;
`App::render_scene` (`app.rs`) then records Passes 3 to 5 after it, each from
its own `SceneRenderer` method. Passes 1a to 1e are draws in one render pass,
the one that attaches the G-buffer and the hardware depth; every other pass is
a render pass of its own.

```
Pass 0:  Background image (camera view mode only)
  Input:  Full-resolution camera photograph
  Output: EDL output texture (cleared to BG_COLOR, image drawn)

Pass 1a: Point splats
  Input:  Point instance buffer (position + color)
  Output: Color + linear depth (positive) + pick ID + hw depth

Pass 1b: Frustum wireframes
  Input:  Frustum edge buffer (endpoints + color + index)
  Output: Color + linear depth (0.0) + pick ID + hw depth

Pass 1c: Image quads (pinhole instanced + distorted indexed)
  Input:  Image quad instances + thumbnail texture array atlas
  Output: Color + linear depth (0.0) + pick ID + hw depth

Pass 1d: Patch surfels, then the measured patch surfaces of nodes in Patches
  Input:  Patch instance buffer + patch texture array atlas (+ the height
          atlas and the box corner buffer for the surfaces, marched per
          fragment)
  Output: Color + linear depth (negated) + pick ID (the patch's point) + hw depth
          (a surface's at its hit, written by the fragment stage)

Pass 1e: The Track Table filter's dimmed points, surfels and patch surfaces
  Input:  The instance buffers of Passes 1a and 1d, drawn again at DIM_ALPHA
  Output: Color + linear depth + pick ID + hw depth

Pass 2:  EDL post-process
  Input:  Color + linear depth textures
  Output: EDL output texture (edge darkening, a dark point's light rim
          when Pass 0 drew no photograph, supernova glow; loaded after Pass 0,
          cleared to BG_COLOR otherwise)

Pass 2b: Hidden outlines (while a drawn surfel is highlighted)
  Input:  Patch instances + hw depth (read-only, compared Less)
  Output: EDL output color where the scene hides a highlighted surfel's outline

Pass 3:  Target indicator (while Alt is held, while the HUD's Target indicator
         is on, and for the flash after the target moves)
  Input:  Compass edge instances + star mesh + hw depth (sampled)
  Output: EDL output color (additive blending, reads depth for occlusion)

Pass 4:  Measurements, then the track rays and the bench figure (while the
         3D viewer draws a measurement, the selected point's track rays or
         the focused item)
  Input:  The overlay ribbon store's regions for each target (the
          measurements' segments, rings and discs; then the track rays'
          segments, the figure's centre disc mesh and the figure's segments
          and arrowhead barbs) + the frame's pixels per point and pull toward
          the eye + hw depth (sampled). Nothing in an instance depends on the
          camera, the shader turning the barbs to face the eye, so each
          producer writes only when what it draws changes
  Output: The measurement layer, a Rgba8Unorm texture of its own cleared
          to transparent every frame; then EDL output color (alpha blending,
          reads depth for occlusion; neither writes a pick ID or depth)
```

The 3D view paints the measurement layer over the scene texture, the grid and
the axes, where the egui overlay it replaced was painted, so egui composites a
translucent mark or line exactly as it composited the overlay's
([measurement-view.md](measurement-view.md) § "Drawing measurements").

For detailed specifications of each pass, see:
- [point-cloud-rendering.md](point-cloud-rendering.md) — Points, the dimmed
  draw, EDL, target indicator, supernova
- [camera-views.md](camera-views.md) — Background image, frustum wireframes,
  image quads, pick buffer
- [patch-rendering.md](patch-rendering.md) — Patch surfels and the hidden
  outline
- § "Track Ray Visualization" below, and
  [scene-graph.md](scene-graph.md) § "Track rays and background image" —
  Track rays
- [viewer-3d-bench-layer.md](viewer-3d-bench-layer.md) — The bench figure, the
  track rays drawn under it and the measurements' pass drawn just before them,
  all drawn from the overlay ribbon store

### GPU Readback

A 5x5 pixel region around the cursor is read back from both the linear depth
and pick ID textures every frame using `wgpu::Buffer::map_async`. This serves:

- **Hover overlay**: Shows entity info under cursor (point index, camera name,
  depth value)
- **Click picking**: Alt+click reads depth to set orbit target and selects
  nothing; a click without Alt reads pick ID to select/deselect cameras
- **Fuzzy matching**: Center-first search (center pixel → 3x3 → 5x5) makes it
  easy to click on thin wireframe lines

On a frame the viewport asks for a larger rectangle of the pick buffer instead,
that region read replaces the 5x5 hover read
([camera-views.md](camera-views.md) § "Region reads").

### Track Ray Visualization

When a 3D point is selected, track rays show the observation rays from each
camera that contributed to that point. Each ray is an orange stroke from the
camera centre along the camera's observation ray:
- **To a finite point** it ends at the nearest point on that ray to the
  selected 3D point. The gap between the ray's end and the point shows the
  reprojection error in 3D space.
- **To a point at infinity** it ends at the observation direction, a
  homogeneous end with `w = 0`, which is drawn at its vanishing point: where
  the direction meets the horizon, which is where the point's own splat is
  drawn ([point-cloud-rendering.md](point-cloud-rendering.md) § "Points at
  Infinity"). So every ray of the track reaches the point on screen, the way
  the rays to a finite point end at or near it.

**Data flow**: the rays are a producer of the overlay ribbon store
([viewer-3d-bench-layer.md](viewer-3d-bench-layer.md) § "The overlay ribbon
store"). `upload/track_rays.rs::track_ray_instances` builds one
`OverlayInstance` segment per observation: it looks up the observation's
keypoint (the one stored inline, or the cached SIFT feature position in a
reconstruction that stores none: `state::observation_xy`),
unprojects it through the image's own intrinsics to a world-space direction,
and puts the camera centre (`a`, `w = 1`) and the far end (`b`) through the
owning node's transform. The store has no per-node model matrix, so this is
done on the CPU: a place goes through the whole similarity, and a direction
through its rotation only, since a similarity's scale and translation do not
move a direction. An observation whose keypoint cannot be read draws no ray.
`upload_track_rays` writes the instances into the store's `TrackRays` region,
and `clear_track_rays` empties it.

**When they are rebuilt**: whenever what they were built from changes, which is
the selected point *and the version of the node that owns it*, plus that node's
transform. The point alone is not enough: a bundle adjustment that renumbers
nothing leaves the selection exactly where it was and replaces every position
under it, and an undo of one does the same in reverse. A `VersionSerial` is
minted once and never reused, so holding the last frame's against this one's
asks whether the rays on screen were built from the value on screen. A frame
on which none of this has changed writes nothing for the rays
(`app::sync_track_rays`). The observing images' keypoints are read into the SIFT
cache on the frame that builds the rays, before the build, so the cache is not
part of what the rays are keyed on.

That pair -- point and version serial -- is `app::selected_point_source`, and
everything the frame draws *for the selection* is gated on it, the rays and the
frustum colours of the images that observe the point alike. A commit of a bench
track moves both halves at once: the selection lands on the row the commit
wrote, above the node's point count where it replaced one, and the version under
it is the one the commit pushed.

**When they are cleared**: whenever there is nothing to draw: no selection, a
node that has gone, a point this version does not have, or a node that is not
visible. Visibility belongs here because the rays are a singleton with no node
of their own in the draw loop: the scene pass draws whatever their region of the
store holds, so nothing else would stop a hidden or solo'd-out node's rays
hanging in the air over the node still shown. While the camera model
proposal's preview moves the selected point, the pass leaves the rays out
without emptying their region
([edits/switch-camera-model.md](edits/switch-camera-model.md) § "What the
preview does not change").

**Rendering**: the rays are drawn by the overlay ribbon store's pass onto the
scene texture, first, before the bench figure's centre disc and segments, with
`bench_track.wgsl`. Each is a segment in the rays' orange, sRGB `(255, 165, 0)`
at alpha 153 (0.6), the orange of the frustum highlights, 0.75 points
to either side (`TRACK_RAY_HALF_WIDTH`), anti-aliased over about a point as the
other overlays are. Its flags are `HOLD` with no pull toward the eye: where the
scene hides it, it is drawn at `BEHIND_OPACITY`, so a ray going into the scene
shows where it goes. A ray's end at infinity is pinned at `INF_DEPTH`, behind
every finite thing, so the part of a ray to a point at infinity that finite
geometry covers is dimmed, and the rest is drawn at full strength. A ray whose
direction points away from the eye is clipped at the near plane, as every
segment is, and drawn from the camera centre to the screen's edge.

### Scene-to-egui Integration

The 3D scene renders to an offscreen texture, which is then displayed as an
egui `Image` filling the central panel. egui renders its own UI (menu bar,
overlays, controls) on top. This avoids the complexity of mixing egui and wgpu
render passes.

### Style

The egui context starts with egui's default style, in both its dark and its
light theme, with one change (`style.rs`): no scroll area rubber-bands. egui
rubber-bands a scroll area dragged or coasting past its end, letting the
content follow with resistance and springing it back when let go. It does so
for a drag on the content, which a scroll area takes as a scroll by default
once egui has seen a touch screen, and for a trackpad wheel. On Windows the
viewer's left mouse button reaches egui as a touch contact (see `context_menu.rs`
in § "Module Responsibilities"), so with the rubber band on, a left drag on
the content of any scroll area would stretch it past its end. With it off, a
scroll area stops at its ends, and an offset a panel sets past the end of its
content, as the Track Table does when it scales its offset to a new row height
([track-table.md](track-table.md)) and Track View does on every frame
([track-view.md](track-view.md)), is clamped to that end on the same frame.

The rest of egui's default style is kept, including the spacing egui 0.37
made roomier (`button_padding`, `interact_size.y` and `item_spacing.y`). A
panel that has to fit a line at the default window size sets narrower spacing
on its own `Ui`, as the Scene panel and the Background Tasks panel do.

### Fonts

The viewer draws its text in egui's bundled fonts (`fonts.rs`). The
proportional family is Ubuntu-Light, then the egui-icons, NotoEmoji-Regular
and emoji-icon-font faces, then Hack; the monospace family is egui's own, Hack
first and then the same four. The two emoji faces are bundled only with
egui's `monochrome_emoji_fonts` feature, which the viewer turns on: it draws
characters only they have, such as the Background Tasks panel's `🗙`, and it
gives egui no way to find colour emoji among the system's fonts. egui's own
proportional family stops before Hack, and none of its four faces has `→`
(U+2192), `▸` (U+25B8) or `●` (U+25CF): without Hack, a tooltip, a label or
a button in the proportional font draws each of them as an empty box, where
the same text in the monospace font draws the character. With Hack as the
last face, a character the other four lack is drawn from Hack and every other
character is drawn as before. No font file is added: Hack ships inside egui
with the other four.

None of the bundled faces has Han, Kana or Hangul, so an image name, a
reconstruction label or a path in Chinese, Japanese or Korean would draw as
empty boxes. For those the viewer uses a font the operating system already
has (`fonts/system.rs`). No font is shipped with the viewer and none is a
dependency of it: the fallback only reads files that are already on the
machine, and draws boxes as before where there are none.

**Candidates.** Each system has a fixed list of files, tried in order. Each
file is listed for the script groups it is expected to draw: *Han and Kana*
(Chinese and Japanese) or *Hangul* (Korean), or both.

| System | Files, in order |
|---|---|
| Windows, in `%WINDIR%\Fonts` (`%SystemRoot%` when `WINDIR` is unset) | `msyh.ttc` (Microsoft YaHei), `YuGothR.ttc`, `YuGothM.ttc` (Yu Gothic), `msgothic.ttc` (MS Gothic), `simsun.ttc` (SimSun) for Han and Kana; `malgun.ttf` (Malgun Gothic), `gulim.ttc` for Hangul |
| macOS | `/System/Library/Fonts/PingFang.ttc`, `/System/Library/Fonts/Hiragino Sans GB.ttc`, `/System/Library/Fonts/Supplemental/Songti.ttc` for Han and Kana; `Arial Unicode.ttf` in `/System/Library/Fonts/Supplemental` and `/Library/Fonts` for both; `/System/Library/Fonts/AppleSDGothicNeo.ttc`, `/System/Library/Fonts/Supplemental/AppleGothic.ttf` for Hangul |
| Linux and other Unix systems | `NotoSansCJK-Regular.ttc` in `/usr/share/fonts/opentype/noto`, `/usr/share/fonts/noto-cjk`, `/usr/share/fonts/google-noto-cjk` and `/usr/share/fonts/truetype/noto`, then `/usr/share/fonts/google-noto-sans-cjk-vf-fonts/NotoSansCJK-VF.ttc`, then `NotoSansCJK-Regular.ttc` in `$XDG_DATA_HOME/fonts`, `~/.local/share/fonts` and `~/.fonts`, all for both; then `wqy-microhei.ttc` and `wqy-zenhei.ttc` in `/usr/share/fonts/truetype/wqy` and `DroidSansFallbackFull.ttf` in `/usr/share/fonts/truetype/droid` for both; `NanumGothic.ttf` in `/usr/share/fonts/truetype/nanum` for Hangul |

**Selection.** The groups are taken in turn, Han and Kana first. A group that
a face already taken draws is skipped; otherwise the first file on the list
for that group that exists, opens and has a face drawing the group is taken.
A face draws a group when its character map, as skrifa reads it, maps every
character of a short sample of the group (common Han ideographs, Hiragana
and Katakana; common Hangul syllables) to a glyph with an outline. In a
`.ttc` collection the face taken is the one drawing the group whose `OS/2`
weight is nearest 400 (regular), the first of those on a tie, and egui is
given that face's index. Because a file that draws both groups is listed
before the single-group files, one face is loaded where one will do (Noto
Sans CJK on Linux); on Windows it is two, Microsoft YaHei for Han and Kana
and Malgun Gothic for Hangul, about 19.7 MB and 13.5 MB. The faces go after
Hack at the end of both families, the Han and Kana face before the Hangul
one, so a Han character both have is drawn in the Chinese or Japanese face,
and no character the bundled faces draw changes its font.

**When it loads.** At startup nothing is read. Once a frame, before the egui
pass, `SystemFallback::update` scans the text of each reconstruction whose
current version it has not scanned (its label, its path, its image names and
its rig and sensor names) and each Action Log entry written since the last
frame, which carries the paths of files opened or refused. When any of that
text has a character in a Han, Kana or Hangul block that no bundled face has,
the search runs once on its own thread and wakes the event loop when it
ends. The next frame installs its faces with one `Context::set_fonts` and
writes one Action Log line (kind Session, actor Viewer) naming the files and
face indexes used. After that the fallback does nothing more for the rest of
the session, whatever is opened later: it never searches twice and never
runs two searches at once. On this development machine the search read and
checked both Windows files, the trial build of each in egui's fonts
included, in about 20 ms with the files in the disk cache, and the first
frame with the new fonts took about 17 ms longer to build them.

**When none is found.** A missing file is passed over without a word. A file
that cannot be read, does not open as a font, has no face for its group, or
whose face egui does not load is passed over too, and named in the Action
Log line. When no face is found for a group, the line says so, the fonts are
left as they were, and the characters draw as boxes as before.

**Checking a file.** egui panics when a face in its font definitions does
not open, the first time a family that holds the face is used, so each file
is checked before egui is given it, with
[skrifa](https://crates.io/crates/skrifa), the font parser egui itself
loads fonts with. `sfm-explorer` depends on it at the version and features
epaint asks for, so it adds no crate to the build. A face passes when:

- `skrifa::FontRef::from_index` opens it at its index, which is the call
  egui makes and panics on when it fails;
- every table its directory lists lies inside the file, so a file copied in
  part is refused;
- skrifa's metrics give it a `unitsPerEm` other than `0`, which egui divides
  every glyph's scale by; and
- it has outlines skrifa draws (`glyf`, CFF or CFF2), which is where egui
  takes each glyph's shape from.

The character map the sample is checked against, and the `OS/2` weight, are
read from the face skrifa opened, so they are the ones egui uses. Then the
face taken for a group is built, alone, into egui's fonts once on the search
thread, inside `catch_unwind`, and both families are used there, since
egui builds a family's faces only when the family is first used: when egui
builds a face it also gives it to skrifa's autohinter and to the harfrust
shaper, which read further tables and refuse some files skrifa opens, and
skrifa 0.44's autohinter panicked inside itself on some byte-changed copies
of egui's own Hack that pass the checks above. A panic there refuses the
face, with a line in the Action Log, rather
than reaching the frame that installs it. What no check made when a face is
loaded can catch is a glyph outline damaged so that drawing that glyph
panics inside skrifa (read-fonts 0.41's simple-glyph reader does on one with
no points but some flag bytes); a file from the operating system is not
expected to carry one.

`fonts/tests.rs` reads the non-ASCII characters out of the viewer's own
string and character literals, test files left out, and fails on one that
either family has no glyph for, so a new string with a character neither
family draws is caught before it is drawn as a box. It asks each family's
faces for their character maps rather than calling egui's `has_glyph`, which
answers no for every character of the face that also holds the replacement
glyph, as Hack does for the monospace family. A space is checked like any
other character, the no-break space (U+00A0) of the Camera Intrinsics tables'
cells among them, since egui looks it up in the faces and draws a box when
none has it; only ASCII whitespace and the thin spaces U+2009 and U+202F,
which egui draws with the space's glyph, are left out. The scan is the one
check of the characters the viewer's literals spell. Text built at run time
is checked with the same function, `fonts::lacking_glyphs`, in the tests of
the Action Log row's tooltip and of the Switch Camera Model banner.

`fonts/system/tests.rs` tests the fallback without the machine's fonts: it
builds small TrueType files and collections in memory, with the tables
skrifa needs, and passes the selection a reader over them, so the
candidate lists, first-found order, the face index in a collection, damaged
files and the one-time search are checked on any machine. It also checks
that the code points read from egui's bundled faces are the ones egui maps,
that each bundled face passes the check and egui draws with it, that every
cut-short copy of a bundled face is refused, that the check never panics on
byte-changed copies or random bytes, that egui builds its fonts from each
byte-changed face the check passes, and that the trial build refuses a face
egui cannot parse. One test reads the real candidates
and passes over itself when this machine has no Hangul face.

---

## Build System

### Pixi Integration

The Rust crates are built using pixi to manage the Rust toolchain and system
dependencies. This follows the pattern used by
[rattler](https://github.com/conda/rattler) and its
[py-rattler](https://github.com/conda/rattler/tree/main/py-rattler) Python
bindings.

**Why pixi for Rust?**
- Reproducible Rust toolchain version across all developers
- Handles system dependencies (OpenSSL, pkg-config, compilers)
- Unified environment for both Python and Rust development
- Single `pixi run` command to build, test, and develop

### Development Workflow

```bash
# Build and test Rust code
pixi run cargo-build
pixi run cargo-test

# Run the standalone GUI binary (release mode)
pixi run gui

# Format and lint Rust code
pixi run cargo-fmt
pixi run cargo-clippy

# Check for build errors without producing binaries
pixi run cargo-check
```

### Python Integration

The viewer is a library, `sfm_explorer`, with two entry points: `run`, which
reads the process's command line, and `run_with_args`, which takes it as an
argument. The crate's `sfm-explorer` binary calls `run`, and `pixi run gui`
builds and runs that binary. The `sfmtool-py` crate exposes `run_with_args` to
Python as `sfmtool._sfmtool.run_explorer`, so the viewer is part of the
extension module in every wheel. `run_with_args` reports a failure as a
`RunError` carrying a message and an exit status (2 for a command line it
cannot act on, 1 for a viewer that could not start), and `run` is the only
function that ends the process with it. `run_explorer` must be called on the
process's main thread, and once per process, because `winit` creates the
viewer's event loop only on the main thread, on every platform, and only once
per process; and the viewer sets process-wide state (the logger, and on Windows
the DPI awareness). `sfm explorer` calls it on the `sfm` process's main thread
as the last thing it does, and exits with the status it returns; see
[explorer-command.md](../cli/visualization/explorer-command.md).

---

## Performance Design

### Target Scale

| Metric | Target |
|--------|--------|
| Points | 10,000,000+ |
| Cameras | 10,000+ |
| Frame rate | 30+ fps during navigation |

### GPU Memory Budget

| Item | Size (10K cameras, 10M points) |
|------|-------------------------------|
| Point instance buffer | 160 MB |
| Frustum edge buffer | 2.5 MB |
| Image quad instances | 640 KB |
| Thumbnail texture array atlas (128x128) | 625 MB |
| Pick buffer (1920x1080) | 8.3 MB |
| Depth textures | ~16 MB |

Thumbnail memory is the main concern at scale. The atlas uses a
`texture_2d_array` with multiple pages to stay within GPU texture dimension
limits (e.g. 8192px → 64×64 = 4096 cells per page, multiple pages for larger
datasets). Compressed texture formats (BC7/ASTC) would reduce memory ~4x.
The thumbnails come from the file's own thumbnail column or, for a file that
carries none, are built on the background task that opens it (see
[background-tasks.md](background-tasks.md) § "Opening a file"). Each loaded
reconstruction has an atlas of its own that holds every one of its images'
thumbnails for as long as the reconstruction is loaded: the atlas has no
eviction.

### Design Decisions for Performance

- **GPU instancing**: Points and frustum edges use instanced draw calls, not
  individual draw calls per entity
- **Buffer re-upload on change**: Frustum edges are re-uploaded (~2.5 MB) when
  selection changes, rather than maintaining a separate selection uniform buffer.
  This is simpler and fast enough.
- **Single depth readback**: One 5x5 region per frame, or one requested pick
  rectangle, not full-screen readback
- **Lazy image loading**: Thumbnails loaded on reconstruction open; full-res
  photographs decoded on demand, off the GUI thread, into a shared cache under a
  byte budget ([../core/camera/photograph-cache.md](../core/camera/photograph-cache.md))

---

## Platform-Specific Details

### GPU adapter

On every platform, and on whichever backend it opens, the viewer asks wgpu
for the high-performance adapter that can present to the window
(`gpu_backend::adapter_options`, `PowerPreference::HighPerformance`). wgpu
drops the adapters that cannot present to the window's surface, orders the
rest as discrete GPU, integrated GPU, other, virtual GPU, then software, and
gives the first. A laptop with both an integrated and a discrete GPU draws on
the discrete one; the integrated GPU is used where it is the only hardware
adapter, and a discrete GPU that cannot present to the window is never
chosen. No setting chooses another adapter: the viewer reads neither
`WGPU_POWER_PREF` nor `WGPU_ADAPTER_NAME`.

### Windows

- **DirectManipulation API**: Precision touchpad gesture recognition (pan,
  pinch, inertia). Requires specific initialization order relative to winit.
  See [windows-precision-touchpad.md](windows-precision-touchpad.md).
- **Trackpad scroll in `ScrollArea`s**: DM claims the touchpad contacts for the
  whole window, so Windows never synthesises a `WM_MOUSEWHEEL` for a two-finger
  scroll and egui's own scroll areas — the scene graph tree and its inner
  lists, the Camera Intrinsics panel, Track View's table — would sit still
  under one. `platform::gesture_scroll_events` converts each frame's DM pan back
  into a `Point`-unit `Event::MouseWheel` on the raw input, which is what makes
  them scroll. X is negated on the way through: DM reports a horizontal pan
  with the opposite sign to the way egui reads a wheel's X, which is why the
  image strip adds `dx` to its scroll offset where it subtracts a wheel
  `delta.x` from it.
  The panels that read DM gestures directly (3D viewport, Image Detail,
  Image Browser) do not double-handle it: they take wheel input through
  `platform::ScrollInput`, which suppresses `Point` scroll for exactly the
  frames DM was active. A pan under Ctrl/Cmd is dropped instead of forwarded,
  since those frames are already a zoom gesture for the panels that handle DM
  and egui reads a Ctrl+wheel as a request to zoom the whole UI.
- **DPI awareness**: `SetProcessDpiAwarenessContext` for per-monitor DPI
- **Graphics backend**: Vulkan via wgpu where the machine has a hardware
  Vulkan device, DirectX 12 otherwise (`gpu_backend::backend_preference`).
  Vulkan comes first for one reason: the measured patch surfaces are
  ray-marched in a fragment stage that writes the depth of its hit, and such a
  stage keeps early depth rejection only if it declares which way it moves the
  depth (`@early_depth_test(less_equal)`), which wgpu 30 offers on Vulkan and
  GLES alone (`wgpu::Features::SHADER_EARLY_DEPTH_TEST`; see
  [patch-rendering.md § Early depth rejection](patch-rendering.md#early-depth-rejection)).
  Everything else the viewer draws is the same on both. The viewer falls back
  to DirectX 12 when Vulkan gives no window surface, no adapter for it, only a
  software adapter, or no device: a machine without a Vulkan driver, or a CI
  runner with only the WARP software device behind DirectX 12, opens the
  window as before (`gpu_backend::open_window_gpu`, which logs each refusal as
  a warning and names the backend and adapter it opened on). On DirectX 12 the
  march's shader is built without the declaration
  (`pipelines::patch::surface_shader_source`), so it draws the same picture
  with every box fragment running the march. `WGPU_BACKEND` does not choose
  the backend here: the viewer names its backends itself. The fallback is
  reached, for a check, by hiding the Vulkan driver from the loader: with
  `VK_DRIVER_FILES` and `VK_ICD_FILENAMES` pointing at a file that does not
  exist, Vulkan creates no surface and the viewer opens on DirectX 12.
- **GPU adapter**: on a laptop with an Intel integrated GPU and an NVIDIA
  discrete GPU, Vulkan and DirectX 12 both list the integrated GPU first, so
  a request with no power preference would draw on it. With the
  high-performance preference (see [GPU adapter](#gpu-adapter) above) the
  viewer draws on the discrete GPU on both backends, and the startup log line
  names it.

### macOS

- **Graphics backend**: Metal via wgpu.
- **Trackpad gestures**: no native handling of their own. A two-finger scroll
  arrives through winit as a scroll, and a pinch as egui's `Event::Zoom`,
  which the 3D viewport and Image Detail read through
  `platform::pinch_zoom_delta`. That reads the pinch alone, not egui's
  `zoom_delta`, which also carries the zoom egui derives from a Ctrl+scroll;
  the two panels zoom on that scroll through `platform::ScrollInput`
  already.
- **Event loop**: `winit` creates its event loop only on the process's main
  thread on macOS, which is one reason `sfm explorer` runs the viewer in a child
  process of its own.
- **Repaints from other threads**: `winit`'s `Window::request_redraw`, called
  from a thread other than the main one, runs on the main thread and waits
  until it has run there. egui calls its repaint callback with its context's
  lock held, so a rayon task whose `request_repaint` called it while the GUI
  thread was in a frame held that lock while it waited, and the GUI thread's
  next read of the context waited for the lock: the viewer stopped answering.
  The callback (`repaint.rs`) therefore calls `request_redraw` only on the GUI
  thread, and from any other thread sends a `UserEvent::Repaint` through the
  event loop's proxy, which does not wait.
- **Testing**: the windowed `ui_basic` suite runs on macOS in the
  `ui-test-macos` CI job, the same way as on Windows and Linux; see "Testing"
  below. It needs no Accessibility (TCC) grant.

### Linux

- **Graphics backend**: Vulkan via wgpu, on X11 or Wayland through winit. It is
  the only backend the crate compiles in for this platform (`wgpu`'s features
  in `crates/sfm-explorer/Cargo.toml` name `dx12`, `vulkan` and `metal`), so
  there is nothing to fall back to: a machine carrying the Vulkan loader with
  no ICD behind it — a bare CI runner is the usual one — exits with status 1
  at startup, with "Could not open the window on a GPU: Vulkan: could not
  create the window's GPU surface" or "... could not find a GPU adapter for the
  window", rather than degrading to software GL. A software Vulkan device is
  taken here, since no other backend remains. Mesa's lavapipe is enough to run the viewer, and is what the
  `ui-test-linux` CI job installs.
- **Accessibility**: AT-SPI2 over D-Bus, published by AccessKit's Unix adapter,
  which egui-winit sets up. Unlike UI Automation and the AX API, this is not
  part of the OS: the tree exists only where a session bus and the
  `at-spi-bus-launcher` / `at-spi2-registryd` daemons are running. `ui_basic`
  does not read this tree, so its Linux job starts none of it; see "Testing"
  below.
- **Touchpad gestures**: none of their own. The precision-touchpad handling
  under Windows is DirectManipulation-specific, and Linux gets whatever winit
  reports as scroll and egui's built-in pinch handling.

## Testing

The crate's tests split by what they need underneath them. The **lib** tests
are headless and run anywhere: `scene_renderer/upload/tests.rs` drives real
`wgpu` uploads on the `noop` backend, which validates in wgpu-core while
stubbing the driver, and `track_view/tests.rs` and
`track_view/body/tests.rs` run whole egui frames through `Context::run_ui`.
Everything decidable without an OS is decided there, because it is decidable in
milliseconds and on every platform.

The **`ui_basic`** integration tests are the other half: a real window and a
real GPU surface. They exist for the defects that live below egui and that a
headless frame cannot show — a menu item wired to a command the event loop
never reads, a HUD check box that never reaches the window, a `screenshot` of a
frame that was actually presented, a right mouse button that never reaches
egui. They run on all three desktop platforms via `pixi run ui-test`, one
window at a time (a process-wide mutex, so a plain `cargo test` behaves like
`--test-threads=1`).

Because they need a window, they are **off by default**. `ui_basic` is declared
in [`crates/sfm-explorer/Cargo.toml`](../../crates/sfm-explorer/Cargo.toml) as an
explicit `[[test]]` target with `required-features = ["ui-tests"]`, so
`cargo test --workspace` builds and runs the lib tests and nothing windowed,
while `pixi run ui-test` expands to
`cargo test -p sfm-explorer --features ui-tests --test ui_basic --
--test-threads=1 --nocapture`. Cargo *silently skips* a target whose required
features are off rather than reporting anything, so every invocation that is
supposed to see this file — including the clippy gate that type-checks it on
Linux — names the feature explicitly.

### Two ways of reading the window

**Most of the tests read the window through the viewer's own MCP endpoint.**
Each launches the viewer with `--mcp 0` (an ephemeral port, since a developer
running the suite very likely has a viewer of their own on 8787) and reads the
port it prints. `get_widgets` lists every widget egui drew in a frame, with its
role, name, rectangle, enabled and toggled state, and reports open dialogs and
menus as their own blocks; `click` presses a widget by id, the way a person's
mouse would; `screenshot` and the command vocabulary do the rest
([mcp-server.md](mcp-server.md) § "`get_widgets`", § "`click` / `hover`").
That is the information the platform's accessibility tree carries, read inside
the viewer's process instead of across the operating system's accessibility
bridge, and the bridge is the expensive part: on a GitHub-hosted Windows runner
one walk of the viewer's tree through it can take about 18.6s. Read
in-process, the listing also says what the platform trees do not report the
same way on every platform: whether a menu item is enabled, which widget owns a
context menu, and which items open a submenu.

An MCP test never reads the accessibility API. `McpViewer` waits on
the endpoint instead: it polls `get_widgets` until the menu bar's `File` button
is listed, which says the window exists and has drawn a frame, and that point
ends the test's launch time. Until the first frame each poll waits out the
viewer's apply timeout and is asked again, so the launch's budget,
`LAUNCH_TIMEOUT`, is four apply timeouts (120 s) from the spawn, covering the
endpoint line and the polls: the first viewer of a CI job is the slow one, and
on one hosted Windows runner it had not drawn a frame 69 s after its spawn.
Every reply comes after a frame the viewer drew,
and a `click` reply after the frame in which a menu or dialog it opened
appears, so a test asserts on a menu straight from the click that opened it.
Anything that can take more frames — a background load, a layout change —
is polled for with `McpViewer::wait_for`, a `get_widgets` loop with a deadline.

Names repeat across roles (the HUD has a `Points` check box, slider and
label), so lookups take a role and a name. A menu item drawn with a keyboard
shortcut carries it in its name (`Save Ctrl+S`, `Save ⌘S` on macOS), and a
shortcut has no space in it, so `menu_item` matches the label alone or the
label followed by one word, and no test spells a platform's shortcut.

**A call waits on the viewer's apply timeout, not the suite's.** The viewer
answers a call its GUI thread has not answered within its apply timeout with
an error ([mcp-server.md](mcp-server.md) § "Parameters"), and on a hosted
Windows runner, which draws through the WARP software device, one frame can be
slow: the call that waits on the first frame to draw a scene just loaded has
taken more than ten seconds on some hosts, where it takes a few seconds on
most, and the apply timeout leaves a margin over that. `McpViewer::call`
sends each call once and leaves the waiting to that limit, since the GUI
thread still applies a call whose caller has stopped waiting, and a second
`click` would press twice. Its socket waits `READ_TIMEOUT` (60 s), twice the
apply timeout, so a slow frame meets the viewer's limit, and a viewer that
never answers still fails the test. The suite repeats the viewer's apply
timeout once, as `VIEWER_APPLY_TIMEOUT`, since the crate does not export it,
and sizes `READ_TIMEOUT` and `LAUNCH_TIMEOUT` from it; the test
`viewer_apply_timeout_matches_the_viewer` fails when it differs from the
viewer's constant. The exit File > Quit
causes is waited on for `EXIT_TIMEOUT` (60 s).

**One smoke test reads the tree through the platform, on Windows only,**
because what it checks is outside the viewer's process. `window_appears` checks
that the tree reaches UI Automation with the menu bar's four buttons in it, so
a published but empty tree fails; this is what a screen reader needs. It runs
on Windows alone because the viewer's own accessibility logic is
Windows-specific: the viewer creates its window hidden and shows it only after
AccessKit has registered its UI Automation provider. On macOS and Linux the
AccessKit adapters are egui-winit's, with no code of the viewer's around them,
and on every platform the MCP tests show that the tree has content, because
`get_widgets` reads the same AccessKit update the adapters publish. The
`#[ignore]`d `dump_widgets` prints the whole window's `get_widgets` listing for
a person debugging one.

**One test sends real OS input.**
`a_real_right_click_opens_the_reconstruction_rows_context_menu` (Windows)
presses the right mouse button with `SendInput` on the Scene panel's `demo`
row. A synthetic `click` goes into egui's input and never passes through
winit, so it cannot see a defect in how the operating system's input reaches
egui. On Windows `EnableMouseInPointer` makes every mouse button arrive as a
touch, and a right click reaches egui only because
`platform::windows::restore_mouse_button` rewrites it
([scene-graph.md](scene-graph.md)). The input is real;
where to press and what happened are both read over MCP. The point is the
window block's `inner_position`, the drawable area's top-left corner on the
desktop, plus the centre of the row label's `rect_px` in a `get_widgets`
listing of the whole window, which is measured from that corner
([mcp-server.md](mcp-server.md) § "The window block"). Both are physical
pixels. The viewer is per-monitor DPI aware, and `SetCursorPos` takes
coordinates in the *calling* process's DPI context, so the test makes its own
process per-monitor aware (`SetProcessDpiAwarenessContext` with
`DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2`) before it aims and checks that the
awareness took; without that, on a scaled display the cursor would land at the
logical point rather than the physical one. After the press it polls
`get_widgets` until a `context_menu` owned by a widget in the `scene` panel is
listed, checks that the menu's `owner.at_px` (where egui received the button)
is inside the label it aimed at, and checks a few of the menu's entries. Its
MCP twin, `the_reconstruction_rows_context_menu_lists_every_entry`, runs on all
three platforms and asserts everything the menu holds.

Setup goes through the **command line** rather than the UI: `--demo` starts
the background load File > Load Demo Data… starts, at the dialog's default
point count, after any files named on the line, and the suite's `launch_demo`
waits until `get_scene` lists the `demo` node it makes, as a test waits on a
file named on the line. Each viewer the suite launches has `TMP`, `TEMP` and
`TMPDIR` pointed at a temporary directory of the test's own, so the demo
workspace is written there and deleted with it once the test has killed the
viewer, and the system temporary directory is never touched. Exactly one test
drives the route that shortcut replaces —
`the_scene_panel_lists_the_loaded_reconstruction` clicks through the menu and
the dialog, then asserts on what arrived — so the route stays covered. Two
tests start the viewer on a saved default layout file, which is the one piece
of setup that is not a flag.

### The smoke test's tree walks

`window_appears` calls UI Automation directly through the `windows` crate. It
launches the viewer without an MCP endpoint and finds its window by process id:
the visible, titled top-level window `EnumWindows` reports for that pid (winit's
own helper windows are invisible and untitled). The viewer makes that window
visible only after its UI Automation provider is registered, so the window
appearing ends the test's launch time.

It then joins the multithreaded COM apartment, creates a `CUIAutomation`
client, and takes the window's element with `ElementFromHandle`. **One walk is
one `FindAllBuildCache(TreeScope_Subtree)` against that element**, with a true
condition and a cache request for the name and control type properties: one
cross-process call that returns the window and every node beneath it with
those two properties already fetched. Rooting at the window loses nothing to
look at, because the viewer runs a single egui viewport and paints its menus
and popups inside that one window.

The test polls that walk with a deadline until one snapshot holds a node of
control type Button named exactly each of `File`, `Edit`, `Go` and `Panels`,
and then asserts that the same snapshot holds no `View` button. Polling is
what keeps it honest on a slow runner, where the menu bar can land in the tree
a walk or two after the window appears; a failed walk counts as "not yet"
until the deadline.

### What the suite costs

**The suite reports what it costs, in every log.** As each test's `Guard`
drops — so a panicking test reports too — it prints a line, and after it the
running total; the last `UIPROBE TOTAL` is the run's:

```text
UIPROBE test=file_menu_items launch_ms=369 window_ms=0 ops=0 op_ms=0 walks=0 walk_ms=0 calls=2 call_ms=12 total_ms=431
UIPROBE TOTAL tests=20 launch_ms=10438 window_ms=16 ops=1 op_ms=35 walks=2 walk_ms=67 calls=54 call_ms=660 total_ms=13672 mean_launch_ms=521 mean_op_ms=35 mean_walk_ms=33 mean_call_ms=12
```

`launch_ms` is the process spawn and GPU init up to the point the viewer is
usable: for the smoke test its window becoming visible, for an MCP test the
first `get_widgets` that lists the menu bar. It is work no change to what the
tests *ask* makes cheaper, so `mean_launch_ms` moving between two runs means
the *machine* moved. `window_ms`, `ops`, `op_ms`, `walks` and `walk_ms` are the
accessibility bridge's share and are zero for every test but the Windows smoke
test: `window_ms` is creating the UI Automation client and taking the window's
element; `ops` is how many *waits* on the tree the test made — the wait for the
menu bar is one op however many walks it polls, so `ops` moves only when the
tests change — and `op_ms` the time inside them; `walks` is how many subtree
queries those waits took (plus the one `UIPROBE TREE` makes), and `walk_ms` the
time inside those calls and nothing else, so `walk_ms` close to `op_ms` says the
platform's query is what costs and a gap says the suite was waiting for the app
to draw. `calls` and `call_ms` are the
MCP tool calls a test made after its launch, polls included, and the time spent
waiting for their replies; each reply follows at least one drawn frame, so
`mean_call_ms` is close to the price of a few frames. `total_ms` is the guard's
whole life, teardown included, and alone distinguishes none of this, which is
why one log carries all of it. The counters are process-wide statics reset per
guard, which is sound only because `UI_TEST_LOCK` keeps exactly one guard alive
at a time. The `ui-test` pixi task, and its Linux form, pass `--nocapture`,
since libtest discards a passing test's stdout and these lines are wanted on
green runs above all.

A call that takes `SLOW_CALL` (5 s) or more prints a line of its own once it
returns, naming the tool, whether the viewer answered it rather than failing
it, and its wait, which `call_ms` also counts:

```text
UIPROBE SLOW test=toggle_hud_layer_checkbox tool=get_widgets answered=true call_ms=12408
```

A readiness poll of a launch prints the same line with `at=launch` after the
tool. Those polls are not among a test's `calls`, and a launch that fails
reports `launch_ms=0`, so these lines are what say how long the viewer kept
the polls waiting, and whether it answered any of them.

`window_appears` prints the denominator the walk averages need, once per run:

```text
UIPROBE TREE nodes=52 walk_ms=31
```

`nodes` and `walk_ms` come from one more walk of the same kind the wait makes,
so it prices the same work, taken after the menu bar has been seen, against the
viewer's empty state. The window itself is counted among the nodes. `walk_ms /
nodes` is the per-node price of a UI Automation subtree query.

The Windows job also brackets the suite with
[`ci_windows_ui_snapshot.ps1`](../../scripts/ci_windows_ui_snapshot.ps1). Its
`UIENV` lines record the hosted image and OS, CPU model and topology, current
clock and load, memory and disk, interactive session and desktop processes,
display mode, power plan, effective Defender state, and UI Automation version.
These are observations rather than setup: an unavailable probe reports itself
and cannot suppress the tests. The same snapshot after the suite distinguishes
a runner that arrived slow from resource pressure accumulated by the build.
Runners on the same image differ in speed, and these properties are what show
which host attribute moves with the cost.

### What the lock covers

**Whatever a test puts outside its own process is the lock's business too.** The
`Guard` that holds the mutex owns the viewer process *and* anything the test
placed in the developer's home directory — the two tests that start the viewer
on a saved default layout write one path there — and it drops them in that
order, so the file is back before the next test can take the lock. Restored
after the lock is released, it would race the next test's own `rename` of it
under a plain multi-threaded `cargo test`, and that test would fail with
"Access is denied".

### Platforms

The MCP tests run the same way on all three platforms, and need only what the
viewer itself needs: a display to open a window on and a GPU surface. Neither
they nor the smoke test need anything set up for the platform's accessibility
API — UI Automation is always live on Windows, and the macOS and Linux runs do
not read the accessibility tree at all, so macOS needs no Accessibility (TCC)
grant and Linux no AT-SPI daemons.

A headless Linux box has no display, so the Linux `ui-test` task goes through
[`scripts/display_env.sh`](../../scripts/display_env.sh), which starts Xvfb
when neither `DISPLAY` nor `WAYLAND_DISPLAY` is set and otherwise only runs the
command. The `ui-test-linux` CI job apt-installs `xvfb` for it, with the X
client libraries winit loads at run time.

Every test needs a working GPU surface, since each draws real frames and the
screenshot tests decode the PNG a presented frame produced — on Linux that
means a Vulkan ICD, per "Linux" above. The right-click test is Windows-only:
it presses the button through `SendInput` to check the `WM_POINTER` routing,
which exists only there.

**A test that synthesizes OS input aims first.** `SendInput` presses a button
wherever the cursor happens to be, on whatever window is under it, and neither
of those belongs to the test process: the viewer has just launched, another
application can be in front of it, the point can be off-screen, and
`SetCursorPos` can be clamped or refused outright. Every one of those looks
identical from inside the test — the menu never opens, a widget lookup burns
its full budget, and the failure reads like a product regression. So
`ui_basic`'s `aim_at` raises the viewer's own window, moves the cursor, and
checks that the window under it belongs to that process before a button is
pressed, retrying the *aim* and never the assertion; `mouse_event` checks that
`SendInput` actually inserted the event rather than being refused. Raising
takes two calls, because the obvious one does not carry: `SetForegroundWindow`
is refused whenever the caller is not already the foreground process, which a
test runner launched from a terminal is not, so `aim_at` follows it with a
`SetWindowPos` to `HWND_TOPMOST` — no such restriction, and Z order is all
`WindowFromPoint` reads — and lets the left click do the activating. Nothing
raises a window above a locked session's lock screen, so on a locked desktop
the aim fails and says which process is on top (`explorer.exe`, whose
`LockScreenBackstopFrame` covers every monitor).

In CI the three suites are three jobs — `ui-test-windows`, `ui-test-macos`,
`ui-test-linux` — each running `pixi run -e ui ui-test`, which passes
`--features ui-tests`. The crate's coverage comes from a fourth job,
`viewer-coverage`, which runs on pushes to main only:
[`scripts/coverage.sh viewer`](../../scripts/coverage.sh) runs the lib tests
and then the same `ui_basic` command under `cargo llvm-cov`, on Linux, and the
job uploads the report to Codecov under the `viewer` flag. Instrumented, the
two suites take about 20-35 min, against about 4 min for `ui-test-linux`, so
pull requests run only the latter and Codecov carries the `viewer` flag's
coverage forward from main. That run builds in a target
directory of its own, `target/llvm-cov-viewer`, so its objects never mix with
a plain build's or with those of the `test-linux-rust` coverage jobs, which
excludes `sfm-explorer`. It uses llvm-cov's continuous mode, in which the
counters are written to a memory-mapped `.profraw` file as they change: a
`ui_basic` test ends its viewer with `Child::kill`, and a killed process runs
no exit handler, which is where the profile runtime otherwise writes them.
The lib tests also run uninstrumented in `test-os-rust`: on Windows and on
macOS its `rest` job's `cargo test --workspace --exclude sfmtool-core
--tests --examples` reaches them precisely because `ui_basic` is gated out of
it.
