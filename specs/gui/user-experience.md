# GUI User Experience

SfM Explorer is sfmtool's desktop viewer for Structure-from-Motion
reconstructions stored as `.sfmr` files: a user opens one or several, moves
freely around their points and cameras in 3D, selects and inspects them across
docked panels, and edits a reconstruction and saves it back to disk. This
spec sets the design principles that experience is built on and summarizes what
a user sees and does: the controls, overlays and panel layout. It is the
starting point for the other viewer specs, which it links for the details of
each part. The viewer is the `sfm-explorer` crate, whose root is
[lib.rs](../../crates/sfm-explorer/src/lib.rs).

## Vision

Interacting with an SfM reconstruction should be **fun**.

> **Load a reconstruction. Move around it freely. Build spatial intuition.**

A reconstruction is a rich 3D artifact — thousands of camera positions tracing
a path through space, millions of colored points forming a ghostly model of a
real place. The sfmtool viewer is designed so that the moment you open a
reconstruction, you can fluidly navigate the 3D space, see the structure from
any angle, and understand how the cameras observed the scene. Everything
else — selection, filtering, analysis overlays — builds on top of that
foundation.

## Design Principles

### 1. Start with View Navigation

The single most important feature is the ability to move through the 3D space
easily and naturally. If navigation feels good, you explore freely. If it
feels bad, nothing else matters.

This means:
- **Smooth with any input device**: Whether you have a mouse or a trackpad,
  orbit, zoom, and pan should feel as smooth as scrolling a web page. For
  Windows trackpads, this required using the DirectManipulation APIs to map gestures
  to 3D motion directly.
- **Understand and control the camera target**: The orbit pivot (target point)
  is critical hidden state. Making it visible and directly controllable via the
  Alt modifier — combining visual feedback, nodal pan, and depth-under-cursor
  auto-targeting — keeps you oriented while exploring.
- **Continuous, fluid motion**: Orbit, pan, and zoom are always available
  through modifier keys and gestures — no mode switches needed for basic
  navigation. The transition between "circle around something" (orbit) and
  "look around from here" (Alt nodal pan) is seamless.

See [viewport-navigation.md](viewport-navigation.md) for the full
navigation spec.

### 2. Spatial Understanding Through Rendering

SfM co-solves two things: the **structure** (3D points) and the **motion**
(camera poses). The viewer shows both, plus spatial reference, as layers that
reinforce each other:

| Layer | What It Shows | SfM Role |
|-------|---------------|----------|
| **Point cloud** | 3D points colored from photographs | Structure |
| **Camera frustums** | Camera positions, orientations, and images | Motion |
| **Ground plane grid** | Reference frame with axes | Spatial context |

The point cloud uses Eye-Dome Lighting (EDL), a technique popularized by
CloudCompare and Potree, to create depth perception without requiring surface
normals — edges of depth discontinuities are darkened, giving the sparse point
cloud a sense of solidity.

Camera frustums are rendered as wireframe pyramids with the actual photograph
projected onto their far plane as a thumbnail image. This lets you see both
where a camera was and what it saw, directly in the 3D space.

See [point-cloud-rendering.md](point-cloud-rendering.md) for the point
cloud and EDL specification, and [camera-views.md](camera-views.md) for
camera frustum and image rendering.

### 3. Interact Directly with the Scene

Input should map naturally to what you see. When you drag to pan, the scene
moves with your cursor. When you scroll to zoom, the speed scales with
distance to the target so it feels proportional whether you're far away or
close up. Operations are tuned so that the visual result on screen matches
what your hands are doing.

This extends to picking — click a frustum to select a camera, Alt+click a
point to set the orbit target there. The pick buffer (GPU-based entity
identification) makes it easy to click on thin wireframe lines and individual
points.

### 4. Dark, Cinematic Aesthetic

The viewer uses a dark theme:
- Dark background for high contrast with colored points
- Subtle grid lines that don't compete with the data
- Cyan/white accents for selection and the target indicator
- The supernova effect creates a "star in a nebula" feel when
  revealing the target point in the point cloud

## How It Works

### What You See When You Open a Reconstruction

1. The point cloud fills the viewport, automatically framed to show all points
2. Camera frustums appear as small wireframe pyramids scattered through the
   scene, each showing a thumbnail of its photograph
3. A ground plane grid provides spatial reference at Z=0
4. An axis gizmo in the corner shows the current orientation (X=red, Y=green,
   Z=blue)

### Core Interactions

| Goal | Trackpad | Mouse |
|------|----------|-------|
| Look from a different angle | Two-finger drag | Left-drag |
| Move sideways | Shift + two-finger drag | Middle-drag |
| Get closer or further | Ctrl + two-finger drag | Scroll wheel or right-drag |
| Select a camera | Click on a frustum | Click on a frustum |
| Orbit around a point of interest | Alt+click on it, then orbit | Alt+click on it, then orbit |
| Look around from here | Alt + two-finger drag | Alt + left-drag |
| Move the target forward or back | Alt + Ctrl + two-finger drag | Alt + scroll |
| See where the orbit target is | Hold Alt | Hold Alt |
| Keep the target visible | Tick Target indicator in the display controls | Tick Target indicator in the display controls |
| Fly through the scene | WASD + R/F | WASD + R/F |
| Zoom to fit everything | Press Z | Press Z |
| View through a selected camera | Select frustum, then Z (or double-click frustum) | Select frustum, then Z (or double-click frustum) |

What a click, a double-click, a right-click and a hover do in every panel
follows one set of numbered rules, [interaction-rules.md](interaction-rules.md).

### Information Overlays

Contextual information is painted straight onto the viewport, anchored to its
edges and corners (`viewer_3d/overlay.rs::draw_info_overlay`):

- **Scene stats** (top-left): `N points (M at infinity) | K images | F fps`.
  The parenthetical appears only when the reconstruction carries `w = 0`
  points; `(S shown)` follows the point count while the Track Table
  filters the 3D view ([track-table.md](track-table.md) § "Filtering the 3D
  view"); the frame rate only while the HUD's Debug > Frame rate toggle is on
  (it is, by default).
- **Camera position** (top-centre): `Pos: [x, y, z]`, on the stats line's row
  while at least 12 px separates the two. In a narrower view it drops to the
  status line's row (28 px down) when that row is clear of the status message,
  and otherwise to a row of its own under it (46 px down), so it is never
  drawn over either (`overlay::camera_position_top`).
- **Hover overlay** (bottom-left): Shows what's under the cursor, drawn only
  while the cursor is over the viewport, so it goes when the cursor moves onto
  the HUD, into another panel or off the window
  - Over a point: `Point3D #N | depth: X.XXXX`
  - Over a frustum: `Camera: image_name`
  - Over background with depth: `depth: X.XXXX`
- **Controls help** (bottom-right): One-line navigation reference, togglable
  from the HUD's Debug section (on by default)

The axis gizmo (`draw_axis_indicator`) also sits in the bottom-left corner,
sharing that space with the hover overlay. The **top-right** corner is left
free for the [viewport HUD](viewport-hud.md); the DirectManipulation
touchpad counters are developer instrumentation and are in the HUD's Debug
section.

### UI Controls

Every 3D-viewport display control lives in the **viewport HUD**
(`viewer_3d/hud.rs`) — a panel drawn inside the viewport itself, collapsed by
default to a gear at its top-right corner. A panel owns its own controls, as
the Image Detail and Image Browser panels already do. See
[viewport-hud.md](viewport-hud.md) for layout, section defaults and the
input-arbitration rules that let a widget float over a rect the viewport
otherwise claims entirely.

| Section | Control | Range / default | Purpose |
|---------|---------|-----------------|---------|
| Layers | Points | on | Toggle point cloud visibility, as dots, squares or patches by each node's point style |
| Layers | Camera Images | on | Toggle frustum and image quad visibility |
| Layers | Grid | on | Toggle ground plane grid |
| Layers | Points at ∞ | on | Toggle `w = 0` points |
| Layers | Target indicator | off | Keep the orbit target's indicator drawn without holding Alt |
| Size | Points | −3…+3, default 0 | Multiplier on the auto point size (log₂ scale) |
| Size | Reset point size | — | Return Points to 0 |
| Size | ∞ (px) | 1–16 px, default 3 | On-screen splat radius for `w = 0` points |
| Size | Scene | 0.001–100, log scale | Scene length scale (affects target indicator, frustum size) |
| Patches | Opacity | 0–1, default 1.0 | Global multiply on patch color alpha; at 0 the points drawn as patches are drawn as dots |
| Patches | Size | −3…+3, default 0 | Multiplier on stored patch half-extents (log₂) |
| Patches | Edge cutoff | 0–1, default 0.0 | Coverage alpha below which patch texels are discarded; a texel with alpha 0 carries no colour and is never drawn |
| Camera | Maintain Z-up | on | Turn the view back to +Z up whenever it is not looking through a camera; Q and E turn it off |
| Camera | FOV ° | 10°–120°, default 45° | Viewport FOV |
| Camera | Reset FOV | — | Return FOV to 45° |
| Advanced | EDL width | 0.5–8 px, default 2.4 | EDL neighbour-sample reach |
| Advanced | Frustum | 0.05–5, log, default 0.5 | Frustum stub depth as a fraction of length scale |
| Advanced | Target | 0.05–5, log, default 0.3 | Target indicator radius multiplier |
| Advanced | Target fog | 0.5–100, log, default 10 | Target indicator fog falloff multiplier |
| Debug | Controls help | on | Paint the bottom-right navigation cheat sheet |
| Debug | Frame rate | on | Include fps in the top-left scene stats |
| Debug | MCP status line | on | Show an agent's actions in the status line; off, the line is empty after an agent's action until a person acts ([action-log.md](action-log.md#the-viewport-status-line)) |
| Debug | Touchpad counters | — | DirectManipulation `H`/`C`/`U`/`G` counters and handler status |

The whole **Patches** section is omitted while no node draws patches. Whether a
node's points are drawn as dots, squares or patches is its point style, the
Dots/Squares/Patches selector under its Points row in the Scene panel, which a
node with patch frames and bitmaps carries and starts at Patches
([scene-graph.md](scene-graph.md#point-style)). See
[patch-rendering.md](patch-rendering.md#ui-controls).

There is no **View** menu — with the display controls in the HUD, nothing
app-global about the *viewport* is left for it to hold. **File** holds
*Open...*; *Save*, *Save As...*, *Save As Minimal...* and *Save Patch...*
([saving.md](saving.md)); *Close All*, which puts up the unsaved-changes
prompt when a node is dirty ([saving.md](saving.md#the-close-prompt));
*Load Demo Data...*
([background-tasks.md](background-tasks.md#loading-demo-data)); and *Quit*.

**Panels** lists every docked panel with a tick beside each open one, and
holds Reset Layout and Save / Load Layout. It is the way back from a closed
panel, which is what makes every panel closeable in the first place. Save Layout
writes the window's placement as well as the panel arrangement, and opens on
`~/.sfm-explorer-default-layout.json` — the file the viewer reads at startup — so
"keep it like this" is Save Layout…, Enter. See
[panel-layout.md](panel-layout.md).

**Edit** holds Undo and Redo of the selected reconstruction and the edits
that act on one point, image or camera: Delete Point, Delete Image, Move
Camera and Switch Camera Model…
([edit-history.md](edit-history.md#the-edit-menu-and-its-shortcuts)).

**Go** (Go to Point…, Ctrl/Cmd+G) holds the one navigation that is
app-global: it takes a typed or pasted point index — or a
whole `pt3d_<hash>_<index>` ID — and selects that point, switching the selected
reconstruction when the ID names a different loaded file. It is the way *back
in* from an ID copied out into a constraints file or a CLI run, and it is
reachable from Track View too. See
[goto-point.md](goto-point.md).

The window title names the loaded file — `SfM Explorer - kerry_park.sfmr` —
falling back to plain `SfM Explorer` before any load. Demo data is a file too:
*File > Load Demo Data...* writes the demo scene, a textured ground plane with
a cube on it seen by five cameras, as a workspace in the system temporary
directory and opens its `demo.sfmr`, so the title reads `SfM Explorer -
demo.sfmr`, Image Detail shows the scene's photographs, and the workspace is
deleted when the viewer exits ([background-tasks.md](background-tasks.md)
§ "Loading demo data").

## Design Influences

The interaction design draws from several sources:

- **Blender**: Viewport grid, orbit/pan/zoom control scheme, trackpad gesture
  handling approach (DirectManipulation on Windows)
- **Houdini**: Alt-key modifier for view control, explicit pivot setting
- **Potree/RealityCapture**: Click-to-set-pivot on point clouds
- **CloudCompare**: Point cloud navigation patterns

## Scene Scalability

The viewer should handle real-world reconstruction sizes:

| Metric | Target |
|--------|--------|
| Points | 10,000,000+ |
| Cameras | 10,000+ |
| Frame rate during navigation | 30+ fps |

This drives the technology choices: GPU-based rendering via wgpu, instanced
drawing, and lazy image loading. See [architecture.md](architecture.md)
for the technical architecture.

## Multi-Panel Layout

The viewer uses an `egui_dock`-based dockable, tabbed interface with four
panels. Panels can be re-docked, reordered, and resized:

- **3D Viewer** — Top-left (~67% width). Point cloud, frustums, navigation.
- **Image Detail** — Tabbed behind the 3D Viewer, so it opens at the same width.
  Full-resolution image of the selected camera, with a 7-mode overlay toolbar
  (features, reproj error, track length, max track angle, depth reliability,
  condition number, none).
- **Track View** — Top-right (~33% width), with Annotation View and Camera
  Intrinsics behind it.
  With its *Edit* box clear, per-observation diagnostics for the selected 3D
  point: per-image reprojection error, ray angle, thumbnails,
  copy-`pt3d_<hash>_<index>` and the Go to Point button that takes one back.
  With it ticked, the focused item and the steps that measure, fit and
  commit it.
- **Annotation View** — Behind Track View. One annotation of the selected
  reconstruction, stored or on the bench. For an edge, a row per vertex; for a
  distance measurement, each endpoint's photograph, pixel and crop, the
  point it resolves to, and the length the reconstruction gives it against the
  stated one ([annotation-view.md](annotation-view.md)).
- **Image Browser** — Bottom strip (~20% height). Horizontally-scrollable
  thumbnails with click-to-select, gesture-driven panning, and a navigation
  minibar with animation playback.

Selecting a camera or point in any panel updates all others — clicking a
frustum in the 3D viewer highlights it in the browser and loads the image in
the detail panel, and vice versa; clicking a point exposes its track across
the panels.
