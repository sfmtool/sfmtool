# Multi-Panel GUI with Image Browser and Detail Pane

## Overview

The viewer's window is a dockable, tabbed workspace rather than a single
full-window 3D view: panels can be resized, re-tabbed and dragged into new
splits, and they stay in step with one another through a shared selection.
Four panel types:

1. **3D Viewer** — the existing viewport (point cloud, frustums, navigation)
2. **Image Browser** — bottom strip of 128×128 thumbnails for browsing the image sequence
3. **Image Detail** — full-resolution image view for the selected camera
4. **Track View** — the selected 3D point's observations, or the focused bench
   item while its *Edit* box is ticked (see [track-view.md](track-view.md));
   the right-hand column beside the two pictures.

A fifth panel, **Scene**, was added by
[scene-graph.md](scene-graph.md); it takes a narrow left split of the
root, and everything below describes the arrangement to its right.

## Default Layout

```
┌───────┬──────────────────────────────────────┬──────────────┐
│  File                                        │  (menu bar)  │
├───────┼──────────────────────────────────────┼──────────────┤
│       │[3D Viewer][Image Detail][Track Table]│ [Track View] │
│       │                                      │              │
│ Scene │              3D Viewer               │  Track View  │
│       │                                      │              │
├───────┤                                      │              │
│Backgr.├──────────────────────────────────────┴──────────────┤
│       │[Image Browser][Action Log][Edit History]            │
│       │ ◀ [img01] [img02] [img03] [img04] ... ▶             │
└───────┴─────────────────────────────────────────────────────┘
```

- **Scene**: left, ~18% width, upper ~72% of that column. The tree of loaded
  reconstructions.
- **Background Tasks**: under the tree, the rest of the left column. What the
  long operations running off the GUI thread, one per queue, are doing, and what
  the last ones cost ([background-tasks.md](background-tasks.md)).
- **3D Viewer**: top-left of the rest, ~2/3 of its width. Point cloud,
  frustums, navigation. It is the active member of its tab group.
- **Image Detail**: behind the 3D Viewer in that same group, one click away.
  Full-resolution image of the selected camera. The two are the large pictures
  of one selection and each wants the width, so they take turns in the middle
  rather than halving it.
- **Track Table**: the third tab of that group, behind both. Every point of the
  selected reconstruction as a sortable, filterable row
  ([track-table.md](track-table.md)); the middle is the area with the height
  for its rows.
- **Track View**: top-right, ~1/3 width, sharing a tab group with Annotation
  View ([annotation-view.md](annotation-view.md)), Camera
  Intrinsics and Colour Model ([colour-model-panel.md](colour-model-panel.md)),
  and the active member of it. The column beside the
  pictures is where the tables about the selection go.
- **Image Browser**: bottom strip, full width, ~20% of the height.
  Horizontally-scrollable strip of 128×128 thumbnails. It shares its tab group
  with the **Action Log** ([action-log.md](action-log.md)) and the **Edit
  History** panel ([edit-history.md](edit-history.md)), and is the active
  member, so the viewer opens on the strip.

Since we use `egui_dock`, the user can re-dock any panel anywhere (float, reorder tabs,
resize splits, etc.), and close any of them — the **Panels** menu is what
re-opens one and what puts this grid back
([panel-layout.md](panel-layout.md)).

## Panel Interaction Model

### Image Selection

All four panels share `AppState::selected_image` as the central image selection state:

```
   Image Browser ──click──▶ selected_image ◀──click── 3D Viewer (frustum pick)
                                  │
                    ┌─────────────┼─────────────┐
                    ▼             ▼             ▼
             Image Browser   3D Viewer    Image Detail
             (cyan border)  (cyan frustum) (loads full-res)
```

**Selection flow:**
- **Image Browser → others**: Click a thumbnail to select. The 3D viewer highlights the
  corresponding frustum (cyan). The detail pane loads and displays the full-resolution image.
- **3D Viewer → others**: Click a frustum to select (existing GPU pick behavior). The image
  browser highlights the corresponding thumbnail and scrolls it into view. The detail pane
  loads the full-resolution image.
- **Image Detail → others**: The detail pane shows whatever image is selected, and a
  click on a feature or off every feature selects or clears a point (see "Selection
  input" below). The `,`/`.` keys step the selection back/forward
  (wrapping at the ends) even when not in camera view mode; they are handled for
  the whole window rather than by one panel, so they work whichever tab is in
  front ([camera-views.md](camera-views.md#navigating-between-cameras)).
- **Deselect**: Clicking background in the 3D viewer clears `selected_image` and the
  detail pane shows "No image selected." Re-clicking an already-selected thumbnail keeps
  it selected, and Ctrl-clicking it clears it (G1 of
  [interaction-rules.md](interaction-rules.md)).

**What changes when `selected_image` changes:**
- Image Browser: cyan highlight border moves to the new thumbnail
- 3D Viewer: frustum re-upload with new selection color (already implemented via
  `prev_selected_image` change detection)
- Image Detail: shows the new full-resolution image from the viewer's photograph cache
  ([../core/camera/photograph-cache.md](../core/camera/photograph-cache.md)), which reads
  its header and decodes it on the rayon pool on a miss while the panel says "Loading
  image…" until its layout is known (same path as
  `upload_bg_image` in camera view mode, but drawn as egui textures of photograph tiles instead of a wgpu
  background pass)

### 3D Point Selection

All four panels also share `AppState::selected_point: Option<usize>` for 3D point selection.
A selected 3D point implies its track — the set of `(image_index, feature_index)` observations
from `PointSet::tracks`.

**Data model**: Tracks are stored sorted by `(point_index, image_index)` in
`PointSet::tracks`, with `observation_counts[i]` giving the number of observations
for point `i`. To find observations for a point, compute the offset from the prefix sum of
`observation_counts` and read `observation_counts[point_idx]` entries.

**Derived state**: When `selected_point` changes, compute the set of track images:
```rust
/// Set of image indices that participate in the selected point's track.
fn track_images(recon: &SfmrReconstruction, point_index: usize) -> HashSet<usize>
```
This derived set drives the cross-panel highlighting described below.

**Cross-panel effects of point selection:**

```
                          selected_point
                                │
              ┌─────────────────┼──────────────────┐
              ▼                 ▼                   ▼
       Image Browser       3D Viewer          Image Detail
       (highlight track    (highlight point    (highlight SIFT
        images)             + track frustums)   feature keypoint)
```

- **3D Viewer**:
  - The selected point is outlined in a distinct highlight color (e.g., yellow or magenta)
    to distinguish it from the existing cyan frustum selection color, while preserving
    the original point color.
  - Frustums for images in the track set are highlighted with a secondary color (e.g.,
    a subtler tint or outline) to indicate they observe the selected point. This is
    distinct from the primary `selected_image` cyan highlight.
- **Image Browser**:
  - Thumbnails for images in the track set receive a secondary highlight (e.g., a
    colored dot, border tint, or subtle overlay) distinct from the cyan `selected_image`
    border. This shows which images observe the selected 3D point.
- **Image Detail**:
  - If the currently `selected_image` is in the track set, the SIFT feature keypoint
    corresponding to the selected point's observation is highlighted on the image. The
    feature index comes from `TrackObservation::feature_index` for the observation where
    `image_index` matches `selected_image`. The keypoint location (x, y, scale,
    orientation) is read from the `.sift` file for that image. A file that is not
    [the one the reconstruction was built from](../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only)
    gives no features and a warning in the log, as a missing one does; it is
    opened again only once its length or modification time changes. The
    keypoint is then the one the reconstruction stores inline (§ "Data
    Loading").
  - If the selected image is not in the track set, no feature highlighting is shown.

**Selection input**:
- Point picking in the 3D viewer uses the existing GPU pick buffer (or a depth-based
  approach). Clicking a point sets `selected_point` to that point.
- Clicking empty space in the 3D viewer clears `selected_point`.
- In Image Detail, a click on a feature that observes a point selects that point, and a
  click anywhere else in the panel (empty photograph, a keypoint the solve matched to no
  point, the panel around the photograph) clears `selected_point`, as a click on empty
  space in the 3D viewer does (G1 of [interaction-rules.md](interaction-rules.md)). A
  Ctrl-click there names no item and changes nothing. A click that a bench handle or
  mark, a measurement or Create Track Here's Control+Shift click takes selects no point
  and clears none (`ImageDetailResponse::apply_point_click`).
- Point selection and image selection are independent — both can be active simultaneously.

### 3D Point Hover

A single hovered 3D point provides live feedback as the mouse moves over the point cloud.
This complements the persistent `selected_point` with a transient, softer highlight.

**State**: `AppState::hovered_point: Option<usize>`. Updated every frame from the 3D
viewer's existing GPU pick buffer (`SceneRenderer::hover_pick_id`). Currently
`hover_pick_id` lives only in `SceneRenderer` and is passed as a parameter to the
status text overlay in `viewer_3d/overlay.rs`. To enable cross-panel hover, the
resolved point index is promoted to `AppState`:

```rust
// In AppState:
/// Transiently hovered 3D point index from the 3D viewer's pick buffer.
/// Updated every frame; None when the cursor is not over a point.
pub hovered_point: Option<usize>,
```

Each frame, after `SceneRenderer::read_readback_result()`, app.rs extracts the point index:
```rust
let hover_pick_id = self.scene_renderer.hover_pick_id();
let tag = hover_pick_id & PICK_TAG_MASK;
let index = (hover_pick_id & PICK_INDEX_MASK) as usize;
state.hovered_point = if tag == PICK_TAG_POINT { Some(index) } else { None };
```

**Cross-panel effects**: The hover point drives the same track-based highlighting as
point selection, but with a visually softer treatment:

```
                          hovered_point
                                │
              ┌─────────────────┼──────────────────┐
              ▼                 ▼                   ▼
       Image Browser       3D Viewer          Image Detail
       (soft highlight     (soft highlight    (soft highlight
        track images)       hovered point)     feature keypoint)
```

- **3D Viewer**:
  - The hovered point is rendered with a soft highlight (e.g., brighter or with a subtle
    glow/outline) distinct from both the normal color and the selection highlight.
  - The existing status text ("Point3D #N | depth: X.XXXX") remains in the bottom-left.
  - Frustums for images in the hover point's track are not highlighted (too noisy when
    moving the mouse rapidly). Only the selected point's track highlights frustums.

- **Image Browser**:
  - Thumbnails for images in the hover point's track receive a soft highlight (e.g., a
    dimmed border, subtle background tint, or small indicator dot). This should be
    visually lighter than the selection highlight — enough to notice but not distracting
    as the mouse moves.
  - The highlight updates every frame as `hovered_point` changes. Since the track lookup
    is O(observation_count) for that point, this is cheap (typical tracks have 2–20
    observations).

- **Image Detail**:
  - If the currently `selected_image` is in the hover point's track, the corresponding
    SIFT feature keypoint is highlighted with a soft indicator (e.g., a thin circle
    outline or a translucent highlight ring) distinct from the stronger selection
    highlight.
  - This gives immediate feedback: "this feature on the current image corresponds to the
    point you're hovering over in 3D."
  - If the selected image is not in the hover point's track, no hover highlight is shown
    on the detail panel.

**Visual hierarchy**: The three highlighting tiers from strongest to softest:

| Tier | Source | 3D point color | Frustum highlight | Browser highlight | Detail feature |
|------|--------|---------------|-------------------|-------------------|----------------|
| **Selection** | `selected_point` | Bold (yellow/magenta) | Yes (secondary color) | Strong border/tint | Bold color/ring |
| **Hover** | `hovered_point` | Soft (brighter/glow) | No | Soft border/dot | Thin outline |
| **Normal** | — | Original point color | Normal | No highlight | Normal (if overlay on) |

When hover and selection overlap (hovering the selected point, or hovering a point whose
track shares images with the selected point's track), both are visible. The hover adds an
additional visual cue on top of the selection styling — e.g., a second outer ring, a
brightness boost, or a size pulse — so the user always sees which specific element the
cursor is over.

**Performance**: Track lookup for a single hover point is trivial — prefix-sum into the
tracks array to find the observation range, read a handful of `(image_index,
feature_index)` pairs. This runs every frame but costs negligible time.

## Architecture

The `egui_dock` layout lives in
[dock.rs](../../crates/sfm-explorer/src/dock.rs) and the three non-viewport
panels beside it —
[image_browser.rs](../../crates/sfm-explorer/src/image_browser.rs),
[image_detail/](../../crates/sfm-explorer/src/image_detail),
[track_view/](../../crates/sfm-explorer/src/track_view) — while
the cross-panel selection state they share is `AppState` in
[state.rs](../../crates/sfm-explorer/src/state.rs).

### Tab Model

```rust
// dock.rs
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Tab {
    SceneGraph,
    BackgroundTasks,
    Viewer3D,
    ImageBrowser,
    ImageDetail,
    TrackView,
    AnnotationView,
    IntrinsicsDetail,
    ActionLog,
    EditHistory,
}
```

The three panels this spec is about are `Viewer3D`, `ImageBrowser` and
`ImageDetail`. The rest are the tabs later panels added to the same enum, each
specified on its own:

| Tab | Title | Spec |
|---|---|---|
| `SceneGraph` | Scene | [scene-graph.md](scene-graph.md) |
| `BackgroundTasks` | Background Tasks | [background-tasks.md](background-tasks.md) |
| `TrackView` | Track View | [track-view.md](track-view.md) |
| `AnnotationView` | Annotation View | [annotation-view.md](annotation-view.md) |
| `IntrinsicsDetail` | Camera Intrinsics | [camera-intrinsics.md](camera-intrinsics.md) |
| `ActionLog` | Action Log | [action-log.md](action-log.md) |
| `EditHistory` | Edit History | [edit-history.md](edit-history.md) |

`AnnotationView` and `IntrinsicsDetail` share Track View's tab group as its
second and third, non-active,
members; `ActionLog` and `EditHistory` share the Image Browser's as its second
and third.

### TabContext and TabViewer

```rust
struct TabContext<'a> {
    state: &'a mut AppState,
    viewer_3d: &'a mut Viewer3D,
    image_browser: &'a mut ImageBrowser,
    image_detail: &'a mut ImageDetail,
    // ... scene_texture_id, gesture_events, etc.
}

impl egui_dock::TabViewer for TabContext<'_> {
    type Tab = Tab;
    fn title(&mut self, tab: &mut Tab) -> egui::WidgetText { ... }
    fn ui(&mut self, ui: &mut egui::Ui, tab: &mut Tab) { ... }
}
```

### DockState Initialization

The default grid is `Layout::default()`, in
`crates/sfm-explorer/src/layout.rs`, and the viewer starts on
`Layout::default().to_dock()` — the same value Panels ▸ Reset Layout restores.
Written as a tree of panel names rather than as a sequence of splits, it is:

```rust
Split { split: LeftRight, fraction: 0.18,
    first:  Split { split: TopBottom, fraction: 0.72,
        first:  Leaf { tabs: [SceneGraph] },
        second: Leaf { tabs: [BackgroundTasks] } },
    second: Split { split: TopBottom, fraction: 0.8,
        first:  Split { split: LeftRight, fraction: 0.67,
            first:  Leaf { tabs: [Viewer3D, ImageDetail] },
            second: Leaf { tabs: [TrackView, AnnotationView, IntrinsicsDetail] } },
        second: Leaf { tabs: [ImageBrowser, ActionLog, EditHistory] } } }
```

`fraction` is the share of the **first** child in layout order.
(`egui_dock` 0.19's doc comment says "the old node" for both directions of a
split, which is true only of Right and Below; 0.21 gave the Scene panel four
fifths of the window when it was read the other way. `Layout::to_dock` only
ever splits Right and Below for exactly that reason.) A leaf opens on its
**first** tab, which is what puts the 3D Viewer, Track View and the Image
Browser in front of the tabs they share a node with.

The panels are **closeable**, so the grid above is the layout they start in
rather than the only one they have. [panel-layout.md](panel-layout.md) carries
the Panels menu, the home position a re-opened panel lands at, and the layout
file the viewer saves and loads.

### Integration in app.rs

The dock fills the central panel, under the menu bar:

```rust
egui::CentralPanel::default().show(ctx, |ui| {
    DockArea::new(&mut dock).show_inside(ui, &mut tab_context);
});
```

`dock` is taken out of `AppState` for the duration of the call and put back
straight after, because `TabContext` holds the state mutably at the same time —
see [panel-layout.md](panel-layout.md) § "Implementation notes".

## Panel Specifications

### Image Browser

A horizontally-scrollable strip of 128×128 thumbnails.

**Thumbnails**: The image browser displays the same 128×128 thumbnails used on the 3D
viewer's frustum far planes and beside every Track View row: the node's **display
thumbnails** (see "Thumbnail loading" below), cached as egui textures (separate from the
GPU texture atlas in `SceneRenderer`, since egui has its own texture management).

**Aspect ratio**: The 128×128 thumbnails are square, but the source images are typically
not. The image browser must display thumbnails at the correct aspect ratio. The aspect
ratio is obtained from the camera intrinsics:
`recon.cameras[image.camera_index as usize]` → `CameraIntrinsics { width, height }`.
The 128×128 pixel data is drawn at the correct aspect ratio to fit within the strip
height (e.g., a 640×360 source produces a 128×72 drawn region). This is the same
approach the 3D viewer uses for frustum image quads — the square texture is UV-mapped
to the correct proportions.

**Layout**: Manual offset-based horizontal panning (not `ScrollArea`, to support
DirectManipulation gesture-driven scrolling on Windows). Each thumbnail is rendered
via `egui::Image` sized to the correct aspect ratio derived from camera intrinsics.
A left drag over the thumbnails pans them, grabbing the content, as do the
mouse wheel and a trackpad scroll; a right or middle drag leaves the strip where
it is. When the panel is resized (changing thumbnail height), the scroll offset is rescaled
so that the image at the center of the viewport stays anchored in place.

**Selection**:
- Click to select (G1). Clicking an already-selected thumbnail keeps it selected,
  and Ctrl-clicking it, or the minibar at its position, deselects it. A Ctrl
  double-click enters no camera view. Clicking background in the 3D viewer also
  deselects.
- Selected thumbnail gets a cyan border (matching the 3D viewer's selection color).
- When `selected_image` changes externally (e.g., frustum click in 3D viewer), the
  browser auto-scrolls to keep the selected thumbnail visible.

**Context menu**: a right click on a thumbnail opens the **image menu** for that
image (G3 and G8 of the interaction rules,
[interaction-rules.md](interaction-rules.md)), the same menu a camera image row
of the Scene tree and a frustum in the 3D view open
([scene-graph.md](scene-graph.md) § "Image menu", which owns its entries). The
three are one menu: the strip, the tree and the 3D view all call `image_menu::show` in
[image_menu.rs](../../crates/sfm-explorer/src/image_menu.rs), which lays out the
entries (`Resect Image`, `Add Image to Tracks`, `Move Camera`, `Delete Image`) with their greyed states
and hover reasons and gives back the one chosen, and the dock carries it out
through the same function whichever place it came from.

- The thumbnail stands for that image of the node the strip is showing, which is
  the **selected** reconstruction. With several reconstructions loaded, the
  menu acts on the selected one, the one the strip's header names; choosing
  another reconstruction switches the strip and with it the node a thumbnail's
  menu acts on.
- A right click (G3) opens the menu on the thumbnail under the pointer. A
  right click on the minibar or between thumbnails opens no menu.
- The strip draws its thumbnails with one painter and hit-tests them itself, so
  the menu hangs off the strip's own response and remembers which thumbnail it
  was opened on (`context_menu::on_secondary_click_where` opens it only over a
  thumbnail).

**Thumbnail loading**: every panel that draws a thumbnail reads the node's display
column ([display_thumbnails.rs](../../crates/sfm-explorer/src/display_thumbnails.rs),
`SceneNode::display_thumbnails`), which comes from one of two sources:

- **The file's own column.** When the `.sfmr` carries thumbnails, the display column is
  the image set's own `Arc`, shared rather than copied.
- **Rows the open builds.** When the file carries none (one written
  without them), the open that reads it builds every row before the node appears, as a
  stage of its background task (`thumbnails`, [background-tasks.md](background-tasks.md)
  § "Opening a file"). `DisplayThumbnails::build` builds the rows in parallel, each from
  the first source that can supply it:
  1. **The image's `.sift`**, when it verifiably belongs to the image
     (`sfmtool_core::reconstruction::thumbnail::verified_sift_thumbnail`, which reads the
     thumbnail, the metadata and the stored hashes alone with
     `sfmtool_sift_format::read_sift_thumbnail`). In a `sift_files` file the `.sift`'s
     content hash must be the image's `sift_content_hashes` entry; in an
     `embedded_patches` file its recorded `image_file_xxh128` must be the image's
     `image_file_hashes` entry. A `.sift` thumbnail is the 128 x 128 row an extractor
     already reduced from the photograph, so reading it is a 48 KiB decompression where
     the photograph is a full decode and a resize.
  2. **The photograph** at `workspace_dir.join(name)`, the path Image Detail reads
     full-resolution images from, decoded by `ImageU8::read_rgb` (no EXIF
     orientation applied, matching the SIFT extractors) and resized to 128 x 128 by area
     averaging with `sfmtool_core::reconstruction::thumbnail::thumbnail_from_rgb`. For
     a photograph at least 128 pixels on each side that resize follows OpenCV's
     `INTER_AREA` arithmetic, so the row equals the one an extractor stores in the
     `.sift`. An out-of-core photograph, one in a workspace with a side over 1536 px and no side of 1 px
     ([mipmaps.md](../core/camera/mipmaps.md)), whose coarsest mip level file
     is current is resized from that file's level instead, read through the viewer's
     photograph cache, which turns a decode of the whole photograph into one of a file
     at most a photograph tile on a side; its row differs slightly from one of the
     whole photograph and is for display only. One whose mipmap is not current gets
     the grey placeholder and **awaits its mipmap** (below), since the open neither
     makes a mipmap nor decodes such a photograph whole. The function is
     `sfmtool_core::reconstruction::thumbnail::display_thumbnail_row`, with
     `NotCurrentMipmap::Placeholder`, which answers such a row as
     `ThumbnailSource::AwaitingMipmap`.
  3. **A flat placeholder**, the neutral mid-grey `PLACEHOLDER_GREY` (128), for an image
     neither source can supply; its path is logged.

  When not one row comes from either source or awaits a mipmap, the node has no display
  column: the frustums draw their outlines without image quads, and the Image Browser and
  Track View draw the placeholder rectangle. The build writes no Action Log line of its
  own; the open's `thumbnails` stage says how many rows came from each source and how
  many await their mipmaps.

**A row awaiting its mipmap is filled in later.** The open puts each out-of-core
photograph whose mipmap is not current on *Build mipmaps*' list
([background-tasks.md](background-tasks.md) § "Build mipmaps"), and its row shows the
grey placeholder until that task answers the photograph. Each frame,
`AppState::drive_thumbnail_fills`
([thumbnail_fills.rs](../../crates/sfm-explorer/src/state/thumbnail_fills.rs)) takes
the photographs the task has answered, made or not, starts one read on the rayon pool
for each whose row a node awaits, and gives each such node a new display column with
the landed rows filled in (`DisplayThumbnails::with_rows`), sharing every other row.
The new column copies nothing: its rows, names, awaiting rows and filled rows are shared
with the old one behind an `Arc`, each filled row is written once into the shared store,
and each value sees only the fills up to its own count, so the old value still draws
what it drew.
The read is `photograph_thumbnail_row` with `NotCurrentMipmap::DecodeOriginal`: from the
coarsest mip level file when the mipmap is current, and from a whole decode of the
original when it is still not (its build failed, or its levels could not be written and,
under the cache's budget, were not kept), as for a photograph whose mipmap cannot be
made or read; the grey placeholder stays only when neither can be read. A row is read
once: nothing it reads makes or queues a mipmap, so no request or repaint follows it at
any budget. A row whose mipmap the open's own patch bitmap render made (or another
task's reads, before the open's `mipmaps` stage) is not on the list, so the open fills
it in itself, on its worker, before the node appears. The GUI thread reads no
photograph for any of this. A node closed before its rows landed gets none of them, and
the rows of a node opened since are filled when the task answers its photographs. The
filled rows are the node's like the rest of its column: no version is pushed, the node
gains no unsaved changes, and a save writes no thumbnail.

**A version that gains an image** the column was not built for, as *Add Images* makes in a
file with no thumbnail column, gets its row from `drive_thumbnail_fills` too: read on the
same pool, once for each base the node holds, from the image's `.sift` thumbnail, else from
its photograph, decoded whole where its mipmap is not current (the open leaves such an
out-of-core photograph as the placeholder until *Build mipmaps*), and appended to the
column (`DisplayThumbnails::with_names`). That is a new build of the column, whose count of
fills starts again, so the strip reloads its thumbnails and its barcode from it, the new
row included, wherever it is scrolled ([edits/add-images.md](edits/add-images.md)). A file that carries thumbnails needs none:
the edit writes the new row into the value's own column, which `row_for` falls back to.

**Display thumbnails are the node's, not the value's.** They live on the scene node beside
its history and never enter an `ImageSet`, so nothing the viewer builds can reach a save
or a content hash: a file opened without thumbnails is saved without them, whatever was
drawn. The viewer has no command that writes them into a value; `sfm xform
--add-thumbnails` is how a file gains thumbnails. They are **keyed by image name**, so the
one column built when the node opens serves every version: Delete Image renumbers the image
set and Undo renumbers it back, and a name still finds its row. An image the column was
not built for falls back to the value's own column when it carries one.

**Every row is built when the node appears**, so no panel ever draws a row that is still
being built; only a row awaiting its mipmap changes afterwards, from the placeholder to
the photograph. The Image Browser and the frustum atlas each read the column once and
keep what they read, and each compares the column's count of fills
(`DisplayThumbnails::fills`) with the one it read, so a fill makes them read again only
the rows filled since (`DisplayThumbnails::filled_after`): the Image Browser drops those
rows' textures, which load again from the filled rows, and writes those images' columns
of its barcode again (§ "Navigation minibar"), and the atlas writes those cells into the
texture it has ([camera-views.md](camera-views.md)
§ "Thumbnail loading").

- Cache: `HashMap<usize, egui::TextureHandle>` in `ImageBrowser`. An image with no picture
  is not cached, and its cell draws the placeholder rectangle.
- Lazy: load a few thumbnails per frame to avoid stalling. Visible thumbnails load on the
  frame they are drawn.

**Label**: each thumbnail is labelled below with its image's name, less the start every
image name in the reconstruction shares, which a leading `…` stands for. The end of the
name is kept, file extension included, so the label reads as a file name:

| Names in the reconstruction | Label of one |
|---|---|
| `seoul_bull_sculpture_01.jpg` … `seoul_bull_sculpture_17.jpg` | `…04.jpg` |
| `dino_dog_toy_01.jpg` … `dino_dog_toy_85.jpg` | `…53.jpg` |
| `fisheye_left/frame_01.jpg` … `fisheye_right/frame_24.jpg` | `…left/frame_01.jpg`, `…right/frame_01.jpg` |

- The shared start is the longest start every name has in common, backed up to the last
  place a reader would split a name: just after a separator (`/`, `\`, `_`, `-`, `.` or a
  space), or where a run of digits begins. So a run of digits is never split (`frame_1.jpg`
  and `frame_12.jpg` share `frame_1` and are labelled `…1.jpg` and `…12.jpg`), and nor is
  a word (`cam_left/` and `cam_lower/` share `cam_l` and keep `left/` and `lower/`).
- The cut leaves at least one character of every name. Nothing is left out, and no `…`
  drawn, for a reconstruction of one image, for names that share no such start, or where
  the shared start is a single character.
- Names are cut on characters, not bytes, so a name in any script is cut whole.
- A label still wider than its thumbnail is shortened in the middle to the thumbnail's
  width, measured in the label's font, keeping its leading `…`, its start and its end,
  where the frame number and the extension are: `…left/fr…_01.jpg`. No label is wider than
  its thumbnail, so none reaches its neighbour's; a thumbnail too narrow to keep a character
  of the name beside the marks has no label, rather than one of marks alone. The shortening is `crate::elide::middle`, the one the Background Tasks
  panel uses.
- The number of characters left out is computed once per image set and kept with the
  thumbnail cache, which drops it with the thumbnails: when the strip shows another node or
  a different image count, and when the panels' caches for the node are dropped, which
  Delete Image, Undo, Redo, a jump in Edit History and every other edit that can renumber
  the images do.

The rule and its tests are in
[image_browser/label.rs](../../crates/sfm-explorer/src/image_browser/label.rs).

**Tooltip**: hovering a thumbnail shows a tooltip beside the pointer, in three lines:

```text
seoul_bull_sculpture_04.jpg
<workspace_dir>/seoul_bull_sculpture_04.jpg
image index 3 (0-based, 17 images), camera 0
```

The first line is the image's name as the reconstruction stores it, relative to the
workspace; the second the path it is read from, `workspace_dir.join(name)`, as Image
Detail reads it; the third its image index, marked 0-based so it is
not read as a count from 1 (the index the MCP tools use), the number of images, and its
camera index, followed by `, unposed` for an
image whose pose is not finite (`SfmrImage::is_posed`, the rule the Scene tree's *Resect Image* greys by),
and then by `, colour calibrated` for an image the reconstruction's colour model holds as
calibrated ([edits/calibrate-colour-model.md](edits/calibrate-colour-model.md)); an image
that is not calibrated has nothing about colour on the line. It is
egui's ordinary tooltip on the strip's own response, so it waits for the hover delay, is
hidden by a click and while the image menu is open, and leaves the cross-panel hover and
the click and double-click handling as they are. The second line is a local path, so a
screenshot of the tooltip crops it out.

**An image with no pose** is marked on the strip itself, since it draws no frustum in the
3D viewer: a `no pose` label on a dark backing in the top-left corner of its thumbnail
(`image_browser::NO_POSE_MARK`), which the tooltip's `, unposed` explains. Such images are
what *Add Images* appends ([edits/add-images.md](edits/add-images.md)). A double-click on
its thumbnail selects it and enters no camera view, as § "Entering Camera View Mode" says.

### Image Detail

Full-resolution image display for the selected camera, with SIFT feature overlays.

#### Base Image

**Image loading**: The panel draws the photograph at `workspace_dir.join(&img.name)`, the
same path `SceneRenderer::upload_bg_image` reads for camera view mode. Its layout and its
photograph tiles come from the viewer's photograph cache and are never read or decoded on
the GUI thread, at any cache budget
([state/photograph_requests.rs](../../crates/sfm-explorer/src/state/photograph_requests.rs),
[../core/camera/photograph-cache.md](../core/camera/photograph-cache.md) § "Layouts and
tiles"):

- **The layout.** Each frame asks `state::display_layout`, which answers the cache's
  `layout` and, while it is not known, starts one `request_layout` on the rayon pool, a
  read of the file's header, and repaints when it ends. A file that cannot be read or
  decoded shows "Failed to load image". A photograph whose workspace file the cache
  refuses, since the file cannot be read or parsed or its `mipmap_options` is invalid
  ([../core/camera/photograph-cache.md](../core/camera/photograph-cache.md) § "A changed
  file and remembered failures"), shows "Workspace file error:" over the file's error,
  which names the file and the key (`…/.sfm-workspace.json: mipmap_options.jpeg_quality
  is 0; it must be …`), wrapped to the panel's width, with no repaint and nothing asked
  for but a check of the workspace file on the rayon pool; every photograph of that
  workspace shows it until the file changes, and the frame after the check finds it
  changed reads the photograph again.
- **A photograph waiting for its mipmap.** An out-of-core photograph whose mipmap is
  missing or stale is `Building`: the panel asks for none of its tiles, the frame's ask
  queues it once for the quiet task *Build mipmaps*, which makes it
  ([background-tasks.md](background-tasks.md) § "Build mipmaps"), and in place of the
  image the panel draws a spinner over "Building mipmap…", repainting while it turns.
  Once the build making the mipmap has published the photograph's coarsest level, the
  panel draws that level under the spinner, its tiles laid over the level-0 pixels they
  cover in the view of the photograph's own size, so the overlays, which are in level-0
  pixels, line up with it and the view carries over to the photograph unchanged. It is
  the selected photograph at low resolution, so it takes the gestures the photograph
  does, under G1 to G12 ([interaction-rules.md](interaction-rules.md)); the spinner
  and its label are painted over it and take no pointer. The level's tiles are the
  ones the finished mipmap answers, so they stay drawn as the photograph's tiles land.
  The panel does not keep drawing the image it showed before meanwhile, since a mipmap takes
  seconds to make rather than the milliseconds a tile decode takes; an image the panel
  has already drawn, whose files are found changed later, keeps its uploaded tiles. The
  run of the task that makes the mipmap ends with a repaint, and the panel then asks for
  the tiles as for any photograph.
- **Switching images.** A newly selected image is drawn once the tiles its first frame
  uploads first, the overview level's (§ "Uploads" below), have landed: each frame asks
  for them and uploads them at the view the panel will carry over to the image, with any
  look asked for on the switch applied. Until then the panel keeps drawing the image it
  showed before, its tiles, its overlays and its view, so stepping, the strip and
  animation never flash an empty image area; a look asked for meanwhile is kept and
  applied on the frame that first draws the new image, and `get_image_detail_view`
  reports the image still drawn. Only where there is no such image (the first image the
  panel shows, an image of another reconstruction, or a previous image with no tile
  uploaded) the panel shows "Loading image…" instead. While the previous image is kept,
  its gestures follow G13 ([interaction-rules.md](interaction-rules.md)): a click,
  double-click, drag or right-click on it does nothing, hover highlights the point under
  the pointer (G6), and the wheel and `Z` move the view, which carries over to the new
  image.
- **The tiles.** Each frame asks `state::display_tiles` for the tiles it would upload
  this frame (§ "Uploads" below), and for no tile it has uploaded already. Those the cache
  holds are handed over at once; for the rest it starts one `try_decode_tiles` on the
  rayon pool per photograph, at most one in flight per photograph however many frames or
  panels ask, and repaints when it ends. That decode never waits: when the build budget
  has no room for it or another caller is decoding the photograph it ends at once, decoding
  nothing, and the panel asks again on a frame 50 ms later. A decode that does not fit
  under the build budget is granted when nothing else is reserved, so under a build
  budget of 0 (`SFM_EXPLORER_BUILD_BUDGET_MB=0`) the panel decodes one photograph at a
  time, and a photograph larger than the whole budget is decoded when no other decode
  runs. The tiles a decode answers are
  kept for the panel until it asks for them, so a cache of budget 0, which keeps nothing,
  still hands them over; each ask for a photograph drops the kept tiles of it that it does
  not ask for, answered for a view that has moved on, so a photograph keeps at most one
  decode's answer, 16 tiles, and the answers of the four photographs answered last are
  kept, about 51 MB at most. A photograph whose decode fails is answered as unreadable
  until its file's length or modification time changes, which each frame that asks for
  it checks with one stat of the file on the rayon pool; then it is decoded again.

**Display: photograph tiles.** The panel never makes a texture of the whole photograph.
It draws **photograph tiles**: 512 x 512 blocks of one pyramid level, each uploaded as
one egui texture with a one-pixel border of its neighbours' pixels, so no texture is
larger than 514 x 514 and a photograph of any size is drawn within the GPU device's
8192 px texture limit. The GUI thread copies only the tiles it uploads, never the whole
level 0. The code is
[image_detail/photograph_tiles.rs](../../crates/sfm-explorer/src/image_detail/photograph_tiles.rs).

- **Which level.** With `s` the physical screen pixels one level-0 pixel spans
  (`effective_scale` times the pixels per point), the level is `round(log2(1 / s))`,
  clamped to the pyramid's levels (`level_for_scale`), so a drawn texel covers between
  0.71 and 1.41 screen pixels; at `s ≥ 0.71` it is level 0, full resolution.
- **Where a tile goes.** Every coordinate the panel uses, the overlays', the bench
  layer's and the intrinsics layer's included, stays in level-0 pixels. Level `l`'s tile
  at column `c` and row `r` is drawn over level-0 pixels `c·512·2^l` to
  `(c+1)·512·2^l` (and the same for rows), clipped to the level's width times `2^l`, so
  a coarse level ends less than one of its texels short of the right and bottom edges.
  Its texture coordinates are inset by the border texel, and the textures are linearly
  filtered, so neighbouring tiles blend across their shared edge from each other's
  pixels as one texture would, and at level 0 a tile draws exactly the pixels a single
  texture of the photograph did.
- **Which tiles.** Those of the level whose core meets the part of the photograph the
  panel shows.
- **Uploads.** At most 16 tiles are uploaded in one frame. The first is the overview
  level's, the finest level that is one tile (or the coarsest level when none is), when
  it is coarser than the level drawn; the rest are the drawn level's visible tiles. These
  are the tiles the panel asks the cache for on the frame. A frame that uploaded 16 while
  visible tiles of the drawn level are still to be uploaded asks for a repaint, so a jump
  to a new place spreads its uploads over a few frames; a tile still being decoded
  repaints when its decode ends.
- **While tiles load.** A tile that is not uploaded yet is drawn from the nearest
  coarser level whose tiles over its area are all uploaded, clipped to its area, so once
  a photograph has been drawn the panel is never blank and sharpens tile by tile.
- **Textures kept.** At most 256 tile textures (about 270 MB of GPU memory), of any of
  the images shown, the least recently drawn dropped first. The panel also keeps the
  level sizes of the image it showed last, so when the cache has dropped that image's
  tiles its uploaded tiles are still drawn while it is decoded again. The cache answers
  the same layout on every frame while the photograph's size stays the same, so a frame
  that changes nothing builds no layout.
- **The next image while animation plays.** On every frame of animation playback the
  dock asks the panel (`ImageDetail::prefetch`) for the tiles of the image the animation
  shows next, the ones the frame that shows it would upload, at the view the panel
  carries over to it (§ "View persistence across image, reconstruction and panel
  changes") and without the ones already uploaded. They are asked for with
  `state::prefetch_tiles`, which starts the same one decode a photograph has on the
  rayon pool, peeks at nothing on the GUI thread, and starts nothing once every tile is
  answered; the frame that shows the image is handed them.
- **For agents.** `get_image_detail_view` reports the level the last frame drew and
  `tiles_pending`, how many of that level's visible tiles it drew from a coarser level or
  not at all, so an agent waits for `0` before a screenshot it means to judge pixels by
  ([mcp-server.md](mcp-server.md) § "The Image Detail view").

**Empty state**: When no image is selected, show "No image selected" centered in the panel.

#### Feature Overlays

The Image Detail panel supports drawing SIFT feature overlays on top of the image. These
correspond to the CLI visualization commands (`sfm sift --draw`, `sfm heatmap`) but
rendered interactively via egui rather than baked into an output image.

**Overlay modes** (selectable via a dropdown or toolbar at the top of the panel):

| Mode | What it shows | Corresponds to |
|------|--------------|----------------|
| **None** | Clean image, no overlays | — |
| **Features** | SIFT keypoint ellipses + center dots | `sfm sift --draw` |
| **Reproj Error** | Colored circles by reprojection error | `sfm heatmap --metric reproj` |
| **Track Length** | Colored circles by observation count | `sfm heatmap --metric tracks` |
| **Max Track Angle** | Colored circles by max pairwise ray angle (triangulation angle) | `sfm heatmap --metric angle` |
| **Depth Reliability** | Colored circles by inverse-depth z-score (low ⇒ near-infinity) | `sfm analyze --depth-reliability` |
| **Condition Number** | Colored circles by `log10` of the normal-matrix condition number | the same diagnostic |

> _An **intrinsics layer** — principal point, angular axes, iso-angle rings,
> distortion field — is drawn on this panel **independently of the mode above**,
> composing with any of them (including `None`). It is not an `OverlayMode`
> variant: the enum, the filters below, and the exclusivity among the seven
> modes are all unchanged. Its own state lives in a sibling
> `IntrinsicsDisplaySettings`, and it draws beneath the feature layers in a
> haloed near-white so it survives an arbitrary colormap underneath — except its
> principal-point marker, which draws last, over everything. It contributes one
> checkbox and one gear to the toolbar row, and `I` toggles it while the pointer
> is over the panel (beside the panel's existing `Z`). It also contributes text
> to **this panel's one hover tooltip**, appended below a painted rule to
> whatever the feature layer produced; with the layer off that tooltip is
> unchanged. It is not painted while a press on a measurement's or an edge's
> mark or an arrow's tip is held, nor while the panel's context menu is open
> ([annotation-view.md](annotation-view.md) § "Drawing measurements"). See
> [camera-intrinsics.md](camera-intrinsics.md) § "Image
> Detail: the Intrinsics overlay layer"._

#### The bench layer

The focused item on the node's **bench** ([`bench.md`](bench.md)) is drawn on
this panel as a second layer, independent of the mode above in the same way the
intrinsics layer is, and **last**: it is the one thing here that is not about
the reconstruction, so no mode turns it off and nothing draws on top of it. It
is drawn only for the *focused* item: the bench holds several and this panel
shows the one being worked on. Its marks and handles are in the images that
track observes; an image it does not observe shows at most the **ghost
outline** described below, which takes the patch-wide handles while Track View's
*Lock* is ticked.

The colours are the bench's own, one violet per verdict (`in`, `out`), used
nowhere else in the panel, so a mark on the bench is never read as
committed structure; the strokes are thicker than a feature ellipse's.

What is drawn is the track's own geometry rather than a symbol for it, and
differs by stage:

- At the **track stage**, the square boundary of the patch **slid across its
  line of sight until its centre sits on this image's keypoint's ray**
  (`bench::geometry::SeenSquare`, through `OrientedPatch::seen_at_keypoint`),
  sampled, each sample pushed through the camera's own forward projection, and
  drawn as a closed polyline. A keypoint marks where its photograph sees the
  patch's centre, so a gap between the keypoint and the centre's projection
  means this photograph sees the patch slid there, and projecting the slid
  patch gives the square with the perspective the photograph really has. It is
  the square Track View's tile is cut through, so the outline over the
  photograph and the tile beside it are one square. Where the slide refuses
  the keypoint's ray (at or past a right angle to the line of sight, which
  takes a field of view wider than a right angle or a centre behind the
  camera) the outline is the patch as it stands, as the tile is. The patch's own projection is the hollow centre the offset segments run
  to. The outline is the curve a distorting lens really maps that square to,
  rather than the quadrilateral through its four corners:
  `OrientedPatch::boundary` supplies the samples
  ([`../core/patch/patch-cloud.md`](../core/patch/patch-cloud.md)), eight per
  edge and more when the projection is large. A sample behind the camera or
  outside the lens model's domain **breaks** the polyline there, so an outline
  that leaves the model's field is drawn as the arcs that are defined rather
  than closed across a chord that means nothing. Beside it, each observation's
  own keypoint as a filled dot and, for **every** observation whatever its
  verdict, in that observation's own colour, the segment from that dot to the
  patch's own projection with a hollow circle at the projection: the gap is
  the *Proj. err (px / deg)* column's first number, drawn. Where the two coincide the segment has no
  length and is not seen, which needs no special casing and is the answer as
  much as a long segment is. It is drawn for a judged observation as well as a
  proposed one because where this image's feature sits relative to the
  projection is what the layer is read for, and an observation already voted
  *in* is exactly the one whose answer is worth having in view.
- Also at the **track stage**, the patch's **normal**: the 3D viewer's segment
  and arrowhead ([`viewer-3d-bench-layer.md`](viewer-3d-bench-layer.md) § "What
  is drawn") built in the world and projected into this photograph, in the
  outline's colour and the offset segments' 1.5 px width. It stands out of the
  slid patch's centre, so it leaves the centre of the square drawn, which in a
  member image is the sighting's dot, not the hollow centre: the arrow belongs
  to the outline, and one leaving the hollow centre would part from its own
  square by the projection offset. The slid patch is the patch moved across its
  own plane, so its normal line is parallel to the patch's and a depth or a
  facing read off either is the same. The arrow is `2h` long in scene units, the 3D
  viewer's `NORMAL_LENGTH`, its barbs `0.5h` back and `0.2h` to either side
  along `n x (eye - tip)` with this photograph's camera centre as the eye, so it
  is the patch's size, foreshortens with the view exactly as the square does,
  and is small on screen when the patch is. That is the point of drawing it
  here: seen from an oblique photograph the arrow stands against the very
  surface the patch is meant to lie on, which is geometry to align it by. It is
  left out where the normal is within 5 degrees of this camera's line of sight
  (`bench::geometry::normal_is_end_on`, the bar the 3D viewer refuses its
  segment at), for a track at infinity, whose normal is its bearing, and where
  any of its points falls behind the camera or outside the lens model's
  domain.
- At the **cluster stage** there is no geometry, so each observation in this
  image contributes the parallelogram its refined 2x2 affine shape maps the
  template's square to, at the refined position, with the seed's own
  parallelogram dashed behind it. How far the two are apart is how far the
  refinement moved and how much it turned. The square is `[-radius, radius]` at
  the cluster's own radius, which it carries from the moment it is started
  ([`../core/bench/editable-track.md`](../core/bench/editable-track.md)
  § "The cluster stage's units"), so a seed clicked at a radius in pixels is
  drawn at that many pixels before anything has evaluated it.

**The ghost outline.** An image counts as the track's when it holds an
observation of any verdict, so an `out` sighting is drawn as above. In an image with **no** observation, the track stage still has a patch
standing in the world, and the layer draws where this camera sees it: the
patch's own square, not slid since there is no keypoint here to slide it onto,
sampled and projected as the member outline is and in the same stroke,
in the `in` colour at 80% opacity (`GHOST_OPACITY`, 0.8). The patch can then
be followed across every photograph of the capture, and the transparency says
this image is not one of its sightings. With Track View's *Lock* ticked the
ghost also draws a **hollow centre mark** at the patch's own projection, a
circle of the keypoint dot's radius in the ghost colour, so its centre handle
has something to grab, and the normal, from that centre and in the same colour.
The mark is hollow because a member image's hollow circle marks the same place,
the patch's own projection, and a filled dot would read as a keypoint. With the
lock cleared the ghost is the outline alone. It keeps the ghost opacity either
way.

No ghost is drawn at the cluster stage, which has no shared geometry to
project, nor at a track stage with no patch frame yet. Nor is one drawn where the
camera cannot see the square: its back face turned to the camera
(`OrientedPatch::is_front_facing`), its plane within 5 degrees of edge-on (the
bar `bench::geometry::plane_is_edge_on` refuses the 3D viewport's plane handles
at), or its centre behind the camera or outside the lens model's domain. Past
those tests a boundary sample that fails to project breaks the curve, exactly
as in a member outline. Occlusion is not tested: the ghost is where the square
would be seen, not a claim that nothing stands in front of it.

Clicking a mark selects that observation's row in Track View's Edited mode
([`track-view.md`](track-view.md) § "Row gestures"): the mark and the row are one observation, so
clicking either is the one gesture. A Ctrl-click on a mark adds its row to the
selected rows or takes it out, as a Ctrl-click on the row does (G12). The layer is on top, so a click it catches
does not also select a feature underneath (G7 of the interaction rules,
[interaction-rules.md](interaction-rules.md)). That holds for every handle below,
the ones that are no observation's mark included (an outline's corner or edge
past the marks, the normal's arrowhead, the ghost's centre): a click whose press
a handle took selects no feature's point, and a double-click on a handle is
neither *Edit on Bench* nor the zoom. A feature of another point under a handle
is therefore not selected by a click on the handle, which would unfocus the
item being edited ([`track-view.md`](track-view.md) § "The selection and the
focused item").

##### The handles

**What the layer draws, it edits.** Each mark is a handle, so the geometry a
person is looking at is the geometry they take hold of, and there is no second
picture of the patch to keep in step with the first. **The ghost outline is a
handle too while Track View's *Lock* is ticked**: another view of the patch can
make plain where it belongs when the photographs that see it do not, so the
ghost offers the patch-wide handles a member outline offers, read against the
patch as it stands in this image. Its centre mark slides the patch until the
patch's own centre is under the pointer, an edge resizes it with the opposite
edge held, a corner spins it about its normal, and its normal's segment and
arrowhead move and tilt it as below. A click on it selects no row, the ghost
having no sighting. With the lock cleared the ghost is display only, having no
keypoint of its own for a dot to move: it offers no handle and no cursor, and a
press on it pans the photograph as a press on empty image does.

- **The dot moves the patch.** At the track stage a track has one patch and
  every observation is a view of it, so dragging a mark slides that patch
  across its own plane until that sighting's slid centre sits under the
  pointer: the half-vectors and the normal are kept, and **every**
  observation's slid point moves with the patch, so the outline moves in every
  image at once. At the **cluster** stage there is
  no shared geometry, so the mark is that sighting's own seed and nothing else
  moves. With Track View's *Lock* cleared the track stage's mark is that
  sighting's own keypoint as well (below). The cursor is `Move` on hover and
  `Grabbing` while it is held.
- **An edge resizes the patch, with the opposite edge left where it is.**
  Dragging one of the outline's four edges is "put this edge here", and what a
  person expects is the other three where the geometry puts them rather than the
  far edge running away: with the dragged edge at `+h` from the centre and the
  far one at `-h`, a pointer naming the offset `p` gives the new half-length
  `(p + h) / 2` and moves the centre by `h' - h` along the drag. Patch frames are
  square, so that is **one** scale and not two ([`../core/patch/patch-cloud.md`](../core/patch/patch-cloud.md)).
  The cursor comes from the edge's orientation **on screen**, which is what says
  which edge is under the pointer when a lens has bent the square: near
  horizontal takes `ResizeVertical`, near vertical `ResizeHorizontal`, and
  oblique the diagonal its slope names.
- **A corner turns it.** Dragging a corner rotates the patch in its own plane --
  about the patch's outward normal at the track stage, about the sighting at
  the cluster stage -- keeping its place and its size. egui has no cursor for a
  rotation, so a corner takes the resize cursor lying along the way it travels:
  the tangent of the circle it spins on, the perpendicular of its radius from
  the sighting it spins about. Running the pointer along an edge and onto a
  corner therefore turns the cursor from across the edge to along the arc.
- **The normal's segment moves the patch along its normal.** At the track stage
  only. Both ends of the drag are read on the drawn normal's own line, and their
  difference along `n` is a `translate_patch` with that normal part and no
  other, so a segment grabbed near its tip does not jump the patch out to where
  the tip was. The sightings move by different amounts in their photographs,
  which is the parallax the old depth was wrong by. The cursor is the resize
  cursor lying along the segment on screen.
- **The arrowhead turns the normal.** At the track stage only. It is the 3D
  viewer's arrowhead with this photograph's camera for the eye: at the press
  `bench::geometry::tilt_gesture` decides between an **aim** (the normal within
  45 degrees of this camera's line of sight) and a **swing** (about the axis of
  the patch's plane nearest the camera), the gesture is held for the whole drag,
  and the normal it names is a `tilt_patch` toward it, which stops 80 degrees
  from any observation's camera ([`viewer-3d-bench-layer.md`](viewer-3d-bench-layer.md)
  § "The arrowhead's two gestures"). The new normal leans toward the pointer.
  The cursor is `AllScroll` for an aim and, for a swing, the resize cursor along
  the arc the head travels.

**The pointer is read against the patch, not against the screen.** A pixel is a
ray, the ray meets the patch's own plane, and what the pointer named is the
offset of that meeting on the patch's axes
(`OrientedPatch::keypoint_plane_offset`). So an edge put under the pointer
*reprojects onto the pointer*, through whatever distortion the lens has, and a
turn is the angle swept on the patch's own surface rather than the foreshortened
one swept on screen. The square the pointer is read against is the one drawn:
through an observation's outline it is **the patch slid onto that sighting's
keypoint's ray**, and through the ghost the patch as it stands, which is what
`sfmtool_core::bench::Viewpoint` names to the two pixel steps (`Observation`
and `Image`). One type, `bench::geometry::SeenSquare`, gives both the drawing
and every reading of it -- the dot, an edge, a corner, the normal's segment and
the arrowhead -- and the core pixel steps read the same slid patch
(`OrientedPatch::anchored_at_keypoint`), so a dragged edge or corner lands under
the pointer on the outline as it is redrawn, through whatever distortion the
lens has and at any slant, to within the rescaling a moved centre gives the
redrawn slid square ([editable-track.md](../core/bench/editable-track.md)). A
sighting whose keypoint's ray the slide refuses has no slid square: its outline
is the patch as it stands, and the core steps refuse a drag through it. The
normal's two handles read the same ray against the geometry the 3D viewer's do
(the normal's line, and the plane the arrowhead's gesture reads), on the slid
patch: the pixel is unprojected through the lens model's own inverse into a ray
from this photograph's camera centre
(`bench::geometry::pixel_ray`), which is the one difference from the 3D viewer,
whose ray is its own camera's. A photograph taken from the side of the patch is
therefore as good a vantage for depth and facing as the 3D view is, and a
fisheye's pixel names the ray its lens really images there.

At the track stage the patch is shared, so all three gestures change the
outline in **every** image. The two that move its centre -- the slide and the
resize -- also move the track's point and **carry every sighting's slid point
with the patch in 3D**: with `q_i` the slid patch's centre, where the
keypoint's ray meets the plane through the centre facing that camera, and `d`
the centre's displacement, the keypoint becomes the projection of the slid
centre carried by `d` (`OrientedPatch::carried_slide_center`). The pointer is read against the slid square of the sighting the
gesture came through, so that sighting lands under the pointer, and the others
move with the patch. A turn moves the centre nowhere and the slid point is
worked out from the keypoint each time, so every keypoint stays where it is. None of the three pins anything: where the
patch is says nothing about whether a sighting belongs to it
([`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "Placing,
sizing and turning by hand"). At the cluster stage each sighting has its own
affine shape and its own seed, so every gesture touches only the observation
whose mark or outline was grabbed.

**Track View's *Lock* decides what the track stage's dot is**
([`track-view.md`](track-view.md) § "The toolbar"). Ticked, which is how it
starts, the dot slides the patch as above. Cleared, the dot moves **that one
sighting's keypoint** and nothing else: the patch keeps its place, its size and
its turn, every other sighting keeps its own, and the step is the one the
cluster stage's dot already is (`sight_observation`), so the sighting is pinned
and the measurements read at its old pixel are dropped. This is how a keypoint
that settled on the wrong detail is put right without dragging the rest of the
track after it. In this photograph the outline follows the dot, being the patch
slid onto the keypoint's ray, while the hollow centre stays where the patch
projects, so the segment between them grows by the drag.

A track-stage sighting has a place of its own and no shape, depth or facing of
its own; its size, its turn and its normal are the patch's. So while the lock is
cleared **the outline's edges and corners and the normal's segment and arrowhead
take no drag**: they are drawn, a press on one pans the photograph as a press off
the layer does, and no cursor is offered over them. **The ghost is display
only** as well, and draws neither its centre mark nor its normal, for the same
reason and because it has no keypoint of its own for a dot to move. Offering any
of them patch-wide would make a resize, a spin, a move along the normal or a
tilt move every sighting under a setting whose whole promise is that a drag here
moves one. At the cluster stage the lock changes nothing, every handle there
being one sighting's already, and the box is greyed. The lock reaches this panel
only: the 3D viewer's handles are the patch's own, and its marks select rather
than move.

**The press decides which handle, not the drag.** A pointer press inside the
panel is hit-tested against the geometry that frame starts from -- which is what
the person pressed on, since nothing has panned yet -- and if it lands on a
handle the gesture is that handle's from that moment, before egui would call it
a drag at all. The alternative loses the gesture: egui reports a drag only once
the pointer has left the press by several pixels, which is also the frame the
view's pan starts on, so a hit test made then would be given a pointer several
pixels from the press, which a small handle is often no longer under, and what
the person gets is a pan. So the pan is suppressed from the **press**, for as
long as the button is down over a handle, and a press that hits no handle
leaves the view's own drag exactly as it was. A press on a handle that never
moves is a click: it selects that observation's row and edits nothing.

The reach is nine panel pixels for a dot, a corner or the arrowhead and eight
from an edge's polyline or the normal's segment, generous against the marks they
draw, because the two misses do not cost the same: a handle missed by two pixels
pans the photograph, which the person then has to undo by eye, while one caught
a little early is released without motion and does nothing.

**The order the reaches are tried is arrowhead, dot, corner, edge, normal
segment**, the nearest taken within each. The dot sits inside the outline it
anchors and a corner is where two edges meet, so one nearest-thing search over
them all would make the smaller handles unreachable. The segment and the
arrowhead take the places the 3D viewer gives them, for its reasons: the segment
leaves the centre, where the dot already is, and has the whole of its length to
be reached along, so it is last and an edge it crosses keeps the press; the
arrowhead is a point at the segment's far end, so it is first. Among the dot,
the corners and the edges the order is this panel's own, the dot before the
corners, where the 3D viewer tries its corners first: in a photograph the dot is
a sighting and the thing most often reached for.

**One version per drag**, the ghost's and the normal's included. While the
pointer is down nothing is pushed: the layer draws from a transient copy, the
track the release would produce, built by the same core step and read under the
same lock. The release applies it through
`AppState::edit_bench_patch`, which is the call the wire's eight patch tools
make, so one gesture is one version, one Action Log row of kind `Bench`, and one
Undo. A drag that ends where it started pushes nothing, the way a verdict an
observation already holds does. With Track View's **Surface Tiling Mode** on,
a released drag that moved the patch is followed by Fit, Masked Plane Normal,
Fit, Find matches by geometry, Masked Plane Normal, Fit and Commit, once per
drag, as a drag of
the 3D viewer's handles is: the dock applies the drags of both panels through
`AppState::edit_bench_patch_by_gesture`, which makes the edit and starts that
sequence ([`track-view.md`](track-view.md) § "Surface Tiling Mode"). A drag of
one sighting alone moves no patch and starts none. **Escape abandons the
drag**: the preview goes
and nothing is pushed. The photograph does not pan for the whole of a handle
drag, cancelled or not, until the button comes up: the pointer means one thing
at a time, and what it means was decided where the button went down.

The layer is [image_detail/bench_track.rs](../../crates/sfm-explorer/src/image_detail/bench_track.rs),
and what a pointer means against a patch is
[bench/geometry.rs](../../crates/sfm-explorer/src/bench/geometry.rs), which the
wire's patch tools read it through too.
Like the selection, what the panel is told about the bench is passed in by the
dock rather than read by the panel: one value carrying the task holding the node,
the focused item and Track View's *Lock*, which both this layer and the menu's
two bench entries read, so what is offered and what is drawn cannot disagree
about which track is focused or what its dot does.

#### The measurements

The selected measurement, the focused measurement item and, with the toolbar's
*Show all measurements* on, every stored measurement of the reconstruction are
drawn over everything, after the bench layer: a mark at each endpoint pixel in
the image shown, whether or not the endpoint resolves, a refused one in the
warning colour, and a line where both endpoints are in that image. The focused
item is drawn in the bench's violet, and its marks are **handles**: a drag of
one sets that endpoint to the image shown and the pixel under the release, held
inside the image, as one bench step when the button comes up, and draws the
mark under the pointer while it is held. A view-only or busy bench offers no
handle. Hovering a mark or a line shows the measurement's row text; a click on
a mark selects the measurement and that endpoint, a double-click looks through
it, and a click on a stored measurement's line selects it. A press on a mark or
a line is theirs (G7): it pans nothing and selects no feature's point under
it. When the selected measurement has an endpoint in the image but no part of
it is inside the panel, an arrow at the panel's edge points to that pixel,
labelled `Distance #2`, and a click on it centres the panel on the pixel at the
current zoom. See [annotation-view.md](annotation-view.md) § "Drawing
measurements"; the code is
[image_detail/measurements.rs](../../crates/sfm-explorer/src/image_detail/measurements.rs).

#### The edges

The selected edge, the focused edge item and, with the toolbar's *Show all
edges* on, every stored edge of the reconstruction with a vertex in the image
shown are drawn over the bench layer and under the measurements: a mark at each
vertex in the image shown, a line between two consecutive vertices that are
both in it, fainter rings and lines for vertices of other images where they
project into this one, and an arrow along each vertex's tangent and a tick toward each
side that has a surface, on a stored edge only with *Edge vertex annotations*
on. Hovering a mark or a line shows the edge's row text, a click on a stored
edge selects it, and a double-click on an edge's mark looks through the
vertex's image. A click on a projected vertex selects it and leaves the image
shown. A press on a mark or a line is the edge's (G7), the focused
item's as well. The focused item's marks and the tips of its arrows are
handles: a drag of a mark moves the vertex and a drag of a tip turns its
tangent, one bench step each, and a click on either selects the vertex, whose row
in Annotation View is then marked. A click or a drag on the item's
line changes nothing. A vertex whose neighbour in the edge is in another image
and cannot be drawn in this one has a small sign, and a click on it shows that image. With Annotation View's *Add
vertices* on, each press on the photograph adds a vertex to the focused edge, the
vertex is drawn at the pointer before it, and a row between the toolbar and the
photograph says what the next press does. See [annotation-view.md](annotation-view.md) § "Drawing
edges" and § "Adding vertices"; the code is
[image_detail/edges.rs](../../crates/sfm-explorer/src/image_detail/edges.rs) and
[image_detail/new_vertex.rs](../../crates/sfm-explorer/src/image_detail/new_vertex.rs).

#### Feature Filtering

Extracted `.sift` files list features by decreasing size (largest first); a derived file,
such as one `sfm undistort` writes, keeps its source order and may not be exactly sorted
(see [Feature ordering](../formats/sift-file-format.md#feature-ordering)). The Image Detail
panel provides scene-level filtering controls to limit which features are displayed. Both
filters produce a prefix of the array, so they compose naturally; on a file that is not
exactly sorted, that prefix is close to, but not exactly, the set the filters describe.

**Scene-level settings** (in `AppState`):

```rust
struct FeatureDisplaySettings {
    /// Maximum number of features to display per image. None = unlimited.
    /// Since features are sorted by decreasing size, this shows the N largest.
    max_features: Option<usize>,
    /// Minimum feature size threshold (in pixels). None = no threshold.
    /// Feature size = average of column norms of the 2×2 affine shape matrix
    /// (same as `_sift_utils.py:feature_size()`).
    min_feature_size: Option<f32>,
    /// Maximum feature size threshold (in pixels). None = no threshold.
    /// Features larger than this are excluded.
    max_feature_size: Option<f32>,
    /// Drag value for the min size slider (persists when checkbox is unchecked).
    min_feature_size_value: f32,
    /// Drag value for the max size slider (persists when checkbox is unchecked).
    max_feature_size_value: f32,
    /// If true, only show features that participate in a track (have an
    /// associated 3D point). Equivalent to CLI `--filter-sfm`.
    tracked_only: bool,
    /// The panel's *Show all measurements*: draw every stored measurement
    /// with an endpoint in the image shown, not only the selected one and the
    /// focused measurement item.
    show_all_measurements: bool,
    /// The panel's *Show all edges*: draw every stored edge with a vertex in
    /// the image shown, not only the selected one and the focused item.
    show_all_edges: bool,
    /// The panel's *Edge vertex annotations*: draw the tangent's arrow and the
    /// flagged sides' ticks at each vertex of a drawn stored edge. The focused
    /// edge item's are drawn whatever it says.
    show_edge_vertex_annotations: bool,
}
```

**Defaults**: `overlay_mode: Features`, `max_features: None` (all), `tracked_only: true`,
size filters disabled with persisted slider values (min: 0.0, max: 50.0),
`show_all_measurements: false`, `show_all_edges: false`,
`show_edge_vertex_annotations: true`.

These settings, together with the intrinsics layer's, are also readable and
writable over MCP as one `image_detail_display` document
([mcp-server.md](mcp-server.md) § "`get_image_detail_display` /
`set_image_detail_display`"), and every change to them — from the toolbar or
from the tool — records a `Display` entry in the Action Log. The two size
options are one `feature_size_px` object on the wire, because the toolbar's
single checkbox re-derives both from the persisted slider values every frame.

**Effective feature set per image**: The actual number of features displayed varies per
image. Filtering is applied in order:

1. **max_features** — Truncates to the N largest features (prefix of sorted array).
2. **min_feature_size** — Scans backward from the truncation point to exclude features
   smaller than the threshold (produces a shorter prefix).
3. **max_feature_size** — Excludes individual features larger than the threshold from
   within the prefix (per-feature check, since large features are at the start).
4. **tracked_only** — Excludes features without an associated 3D point.

**I/O optimization**: `sfmtool_sift_format::read_sift_partial(path, count,
progress)` keeps the first `count` rows of each feature entry. It still
decompresses each entry whole, so `max_features` saves the copy of the tail
rather than its read. The size threshold
requires reading affine shapes to check, but since features are sorted, only
`max_features` entries need to be read before truncating further.

**UI controls**: A toolbar row at the top of the Image Detail panel, alongside the overlay
mode selector:

```
[Overlay: Features ▾]  [Max: All ▾]  [☐ Min/max size: 0.0  50.0]  [☑ Tracked only]  [☐ Show all measurements]  [☐ Show all edges]  [☑ Edge vertex annotations]  |  [☐ Intrinsics] [⚙]
```

The row wraps: in a panel narrower than it, the controls go on as many rows as
they need, so every control is drawn and reachable at any panel width that
fits the widest group kept together below. A control moves to the next row
whole, and a group of controls moves together: a dropdown with the label that
names it (`Overlay:`, `Max:`), the *Min/max size* checkbox with its two values,
and the *Intrinsics* checkbox with its gear. egui
decides whether to wrap from the size an item asks for before it is drawn, so
each group asks for the width it measured on the previous pass and discards the
pass when that width changes (`toolbar_group` in
[`dock.rs`](../../crates/sfm-explorer/src/dock.rs)). The image area starts below
the last row.

- **Max features**: dropdown with common presets (100, 500, 1000, 5000, All). Changing
  this may trigger a re-read of SIFT data if the new value is larger than what was
  previously loaded (since `read_sift_partial` was used with the old count).
- **Min/max size**: single checkbox + two drag values (min: 0.0–1000 px, max: 0.5–1000 px). The drag values
  are always visible and editable; the checkbox controls whether both size filters are
  applied. Values persist when unchecked so users can toggle without losing their settings.
  The checkbox's text names the pair, so each box has a name of its own in the
  accessibility tree and `get_widgets`: `minimum size (px)` and `maximum size (px)`.
  The two dropdowns are named by the labels before them, `Overlay:` and `Max:`.
- **Tracked only**: checkbox. When enabled, only features with a track observation are
  drawn. In Features mode, untracked features are hidden. In heatmap modes, untracked
  features are always hidden (they have no metric). This is independent of the size
  filters — applied after the size-based prefix truncation.
- **Show all measurements**: checkbox, shown in every mode, since the
  measurements are a layer of their own. Off, the panel draws the selected
  measurement and the focused measurement item; on, every stored measurement of
  the reconstruction with an endpoint in the image shown as well (§ "The
  measurements"). It records as `Show all measurements in Image Detail on`, so
  its row is told from the 3D view's checkbox of the same name.
- **Show all edges**: checkbox, shown in every mode. Off, the panel draws the
  selected edge and the focused edge item; on, every stored edge of the
  reconstruction with a vertex in the image shown as well (§ "The edges"). It
  records as `Show all edges in Image Detail on`.
- **Edge vertex annotations**: checkbox, on at launch and shown in every mode.
  It draws the arrows and ticks at the vertices of the drawn stored edges, whose
  marks and lines stay when it is off. The focused edge item's arrows and ticks
  are drawn whatever it says, since the arrows are handles. It records as `Edge
  vertex annotations in Image Detail off`.

The controls of an edge, *Add vertices* and the sides of its vertices, are in
Annotation View ([annotation-view.md](annotation-view.md) § "Adding vertices" and §
"The side controls").

#### Data Loading

When an overlay mode is active and `selected_image` changes, load:

1. **SIFT data** for the image via `sfmtool_sift_format::read_sift_partial()`:
   - `positions: Array2<f32>` (N×2) — keypoint (x, y) locations
   - `affine_shapes: Array3<f32>` (N×2×2) — oriented affine shape matrices
   - Read count: `max_features.unwrap_or(total_feature_count)`
   - Descriptors are not needed for visualization and can be discarded.
   - For an image of a `sift_files` reconstruction whose `.sift` file gives nothing
     (missing, unreadable, or not the one the reconstruction was built from), and for every
     image of an `embedded_patches` one, the features are the image's observations at the
     reconstruction's inline keypoints, all of them tracked. Each one's affine shape is its
     point's patch frame projected into the image; an observation of a point with no patch
     frame has only its center dot. `max_features` and the size filters apply to these too,
     in the order above. When the file is put back, the overlay is built again from its
     features on the next frame. A previous image kept while the selected one loads keeps
     the overlay it has; one that a change of settings or version builds meanwhile takes the
     inline keypoints, until that image is the selected one again.
   - Cache per image index: `HashMap<usize, (Vec<[f32; 2]>, Vec<[[f32; 2]; 2]>)>`
     keyed by `(image_index, read_count)`. Invalidate if `max_features` increases
     beyond the cached read count.

2. **Track mapping** for the image from `PointSet::tracks`:
   - Build `image_idx → Vec<(feature_idx, point_idx)>` mapping (same approach as the
     heatmap command, lines 161-174 of `_commands/heatmap.py`)
   - Only features that participate in a track have associated 3D points and metrics
   - Features not in any track are untracked (drawn differently or omitted depending on mode)

3. **Per-point metrics** looked up by `point_idx`:
   - Reprojection error: `PointSet::points[point_idx].rms_reprojection_error`
   - Track length: `PointSet::observation_counts[point_idx]`
   - Max track angle (triangulation angle): max pairwise angle (degrees) between
     world-space rays from observing cameras to the 3D point. Computed on
     demand when the Max Track Angle overlay is active, cached per-feature in
     the overlay state for the duration of the current mode.

**Drawing (egui painter)**:

All feature overlays are drawn using `egui::Painter` on top of the image widget. Feature
positions in image pixel coordinates are transformed to panel coordinates using the
image-to-panel transform (accounting for the fitted image size and offset within the panel).

- **Features mode**: For each SIFT feature:
  - Draw an oriented ellipse (green stroke) from the 2×2 affine shape matrix. Decompose
    via SVD to get semi-axis lengths and rotation angle — equivalent to the
    transformed circle drawn by [`draw_sift_features`](../../src/sfmtool/sift/draw.py).
  - Draw a small filled circle (red) at the center position.
  - Only draw features within the visible panel region for performance.
  - The "Tracked only" checkbox controls whether untracked features are shown.

- **Heatmap modes** (Reproj Error / Track Length / Max Track Angle): For each tracked feature:
  - Draw a filled circle at the feature position.
  - Color is mapped from the metric value using the same colormap definitions as
    `visualization/_colormap.py` for error and tracks. Max Track Angle uses a
    red→yellow→green gradient (low angle = weak triangulation = red,
    high = well-triangulated = green).
  - Circle radius is a fixed size in image pixels (default ~5px, configurable via the
    overlay toolbar).
  - Show a small colorbar legend in the corner of the panel with min/max range labels.
  - Untracked features are not drawn in heatmap modes (they have no associated metric).

**Interaction with 3D point selection**:

When `selected_point` is set and the selected image participates in that
point's track, the corresponding feature keypoint is highlighted with an additional
visual indicator (regardless of the current overlay mode):

- In **None** mode: draw just the selected feature's ellipse (or circle) so the user
  can see which feature on this image corresponds to the selected 3D point.
- In **Features** mode: the selected feature gets a distinct color (e.g., yellow or
  magenta) instead of the default green, making it stand out.
- In **Heatmap** modes: the selected feature gets an additional outline ring or border
  to distinguish it from the surrounding heatmap circles.

The feature index comes from `TrackObservation::feature_index` for the observation where
`image_index == selected_image` and `point_index == selected_point`.

**Performance considerations**:
- Images can have 10K+ SIFT features. The `max_features` setting (default 500) is the
  primary performance control — it limits both I/O (via `read_sift_partial`) and drawing.
  At 500 features, egui painter handles ellipses comfortably every frame.
- SIFT data loading is done lazily when the overlay mode is first activated or when the
  selected image changes. Descriptors (N×128 u8) are not needed and can be discarded.
- The track mapping is built once when the reconstruction loads and cached in `AppState`
  or `ImageDetail`.

### 3D Viewer

No changes to the 3D viewer's rendering or interaction. Its existing behavior already
supports the selection model:

- Frustum click sets/clears `selected_image` via GPU pick buffer.
- Frustum re-upload on `selected_image` change applies cyan highlight.
- Camera view mode (Z key) is independent — it sets the viewport pose and loads a wgpu
  background texture. The detail pane's full-res image display is separate and doesn't
  conflict.

## Relationship to Camera View Mode

The 3D viewer's camera view mode (Z key with a frustum selected) and the image detail pane
both display a full-resolution image, but they serve different purposes and don't conflict:

| Aspect | Camera View Mode | Image Detail Pane |
|--------|-----------------|-------------------|
| **Purpose** | Navigate the 3D scene from a camera's perspective | Inspect the image itself |
| **Trigger** | Z key with frustum selected | Automatic on selection |
| **Rendering** | wgpu background pass behind point cloud | egui textures of photograph tiles in its own panel |
| **Navigation** | Overrides viewport pose + FOV | No 3D navigation effect |
| **Exits when** | Any navigation input (orbit, pan, zoom) | Never (always shows selected) |

They coexist naturally: you can be in camera view mode in the 3D viewer while the detail
pane also shows the same image in its own panel.

### Entering Camera View Mode

Camera view mode can be entered in three ways:

- **Z key** (existing): with a frustum selected, press Z to view through that camera.
- **Double-click a frustum** in the 3D viewer: G2 of the interaction rules
  ([interaction-rules.md](interaction-rules.md)), which selects the image and
  enters camera view mode.
- **Double-click a thumbnail** in the image browser: G2, which selects the image and
  enters camera view mode in the 3D viewer.

All three paths set `selected_image` and activate `CameraViewMode` on the `Viewer3D`. The
3D viewer then snaps to the camera's pose with best-fit FOV and loads the full-resolution
background image (existing behavior). An image with no pose is not looked through
([camera-views.md](camera-views.md) § "Viewing camera N (common operation)").

## Image Detail: 2D pan and zoom navigation

The image detail panel supports pan and zoom to inspect the full-resolution
image, similar to how the 3D viewer navigates the point cloud but in 2D.

**State** (in `ImageDetail`):

- `pan: egui::Vec2` — offset of image center from panel center, in panel pixels
- `zoom: f32` — zoom level (1.0 = fit to panel, at most the zoom limit below)
- `last_display_size: Option<egui::Vec2>` — the displayed image extent `pan` was
  measured against, recorded at the end of each frame that drew an image and
  cleared by a view reset. See "View persistence" below.

**Navigation controls** (sign conventions in the list after the table):

| Action | Input | Behavior |
|--------|-------|----------|
| Pan | Left/middle button drag | Translate the image (grab-and-drag) |
| Pan | Trackpad two-finger scroll | Translate the image (scroll direction, see below) |
| Pan | DM Pan gesture | Translate the image (scroll direction, see below) |
| Zoom | Scroll wheel | Zoom toward cursor position |
| Zoom | Right button drag (vertical) | Zoom toward cursor position |
| Zoom | Pinch | Zoom toward cursor position |
| Zoom | Ctrl + two-finger scroll | Zoom toward cursor position |
| Zoom | Ctrl + DM Pan gesture | Zoom |
| Zoom | DM Zoom gesture | Zoom toward cursor position |
| Zoom | Double-click off a feature | One step of √2 in, toward the cursor position; a Ctrl double-click, two Ctrl-clicks (G1), does not zoom |
| Fit | Z key | Reset pan and zoom to fit image in panel |
| Create Track Here | Ctrl + Shift + left click | Build a track at the clicked pixel, put it on the bench and commit it (see "the context menu" below) |

- **Sign conventions**: Mouse drag uses "grab the content" convention (content
  follows cursor). A trackpad scroll moves the photograph the way egui's
  scroll delta says the content moves, on both axes, as an `egui::ScrollArea`
  and the image strip move theirs, so it follows the system's scroll-direction
  setting. A DM pan does the same: its `dx` is egui's x negated
  (`platform::gesture_scroll_events`), so the photograph moves by `-dx, dy`.
- **Zoom-to-cursor**: Zoom is anchored at the cursor position so the point
  under the cursor stays fixed: `pan = pan * ratio + cursor_rel * (1 - ratio)`.
- **Zoom limits**: Minimum = 1.0 (fit-to-panel). Maximum = `max(32, 8 / fit_scale)`,
  where `fit_scale` is the panel points one level-0 pixel spans at the fit
  (`view::zoom_limit`, `ViewGeometry::zoom_limit`): one pixel of any photograph can be
  enlarged to 8 points, and a photograph that fits at a quarter of its size or larger
  keeps 32×. A 16320 px photograph in a 400 point panel fits at 0.0245, where 32× would
  reach only 0.78 points a pixel; its limit is 326×. The limit is the frame's: a zoom
  carried over from a larger photograph or a larger panel that is past it is brought back
  to it about the panel centre.
- **Pan limits**: Clamped so the image overlaps the panel by at least 50px.
- **View persistence**: The view outlives the image it was set on — see below.
- **What a double-click means is decided before the view input runs.** It
  follows G2 of the interaction rules ([interaction-rules.md](interaction-rules.md)).
  On a feature that observes a point it is `Edit on Bench` (see "the context
  menu" below) and the view does not move; anywhere else -- empty image, or a
  keypoint the solve matched to no point -- it is the zoom above. The hit test is the
  click's own, so a double-click stages the point a single click there would
  have selected. Two double-clicks are a doubling of the magnification, and √2
  is what puts the steps on the round zooms a reader thinks in. A Ctrl
  double-click is two Ctrl-clicks (G1) and is neither.
- **A double-click on a tracked feature also moves the 3D viewport's orbit
  target onto its point**, under G4 (`Viewer3D::turn_and_move_target_to`, or
  `Viewer3D::turn_toward_bearing` for a point at infinity, which keeps camera
  view), over the viewport's ~200ms eased transition; the `Edit on Bench`
  entry does not. The point can be anywhere in the scene, so the move may turn
  the camera, level with the world's up, before the pan; the two are one
  transition, and a pan leaves camera view. The panel reports the point with
  `ImageDetail::take_target_point` and `app.rs` applies it after the frame,
  since the 3D viewport is not the panel's to move.
- **Fit is the `Z` key**, with the pointer over the panel and no text input or
  number box holding the keyboard, and the wire's
  `set_image_detail_view { fit }` ([mcp-server.md](mcp-server.md)).
- **A left click with Control and Shift held is `Create Track Here`** at the
  pixel clicked, read against the geometry the click was made on. It is the
  whole of what that click means: its press takes no bench handle, and it
  selects no point and no bench row. With both keys held, a double-click is
  neither `Edit on Bench` nor the zoom; its second click is a second request,
  which the node, busy with the first, refuses in one failed row. Control is
  the physical Control key on every platform (egui's `ctrl`, not `command`),
  and Alt must be up. No other gesture of this panel reads that pair of
  modifiers: a Shift or Control drag still pans, and Control with the scroll
  wheel or a trackpad gesture still zooms.

### Image Detail: the context menu

A right **click** inside the image, press and release within egui's drag
threshold, opens a context menu at the pointer. A right **drag** is the zoom
above, and the threshold is what tells the two apart, so a zoom gesture never
puts a menu up. The zoom and the pan start only past the threshold, so a right
click that moves a little leaves the view as it was, and their first step takes
in the motion made under it, so a drag moves the view as far as the pointer
moved. The menu is opened on egui's own `clicked_by(Secondary)` rather than on
the buttons-down state the pan/zoom handler reads
(`platform::middle_and_secondary_down`), which is what makes
that distinction available at all. A **left** press opens nothing however long
it is held (G3; the module documentation of
[`context_menu.rs`](../../crates/sfm-explorer/src/context_menu.rs) says why).

The right-click follows G3 of
[interaction-rules.md](interaction-rules.md), so *Add observation to bench
track here* can name a pixel on another point's feature. The entries act at the pixel the menu
was opened at, kept in `ImageDetail::menu_pixel`. While the menu is open and
that pixel is on a feature that observes a point, hit-tested as *Edit on Bench*
is, the panel draws that feature with the cyan hover highlight
(`ImageDetailResponse::menu_point`), in place of a point hovered in another
panel, unless its point is the selected one, and
stops when the menu closes.

Its five entries work through the node's **bench** ([`bench.md`](bench.md)),
in this order:

| Entry | What it does |
|-------|--------------|
| `Create Track Here` (`Ctrl+Shift+Click`) | Builds a track at the clicked pixel with the track-at-pixel cascade, on a worker, puts it on the bench as the focused item and commits it as a new point |
| `Edit on Bench` | Puts the track of the point the feature under the pointer observes on the bench as a track-stage track, and raises Track View on it |
| `Find Nearby Tracks` | Finds the tracks the photographs agree on near the clicked pixel, on a worker, puts every usable one on the bench under its label, commits the ones that are not existing points as new points, all as one version, and makes the nearest the pixel on the best-ranked depth layer the focused item |
| `Start cluster on the bench here` | Puts a cluster-stage track on the bench seeded at the clicked pixel, with the node's own default patch radius, and raises Track View on it |
| `Add observation to bench track here` | Adds a candidate sighting at that pixel to the focused item: at the track stage the pixel is its keypoint, at the cluster stage its seed |

After a separator come the measurement entries. `New Measurement from Here` is
always offered: it puts a new measurement item on the node's bench with
endpoint A at the image shown and the pixel the menu was opened at and nothing
else, focuses it, and raises Annotation View beside Image Detail, never over
it (G9), in one version (`Put distance from IMG_0042@142,198 on the bench`).
It is greyed with the reason as hover text while a background task holds the
node and on a view-only bench, there in the sentence that ends *then start the
measurement again.* (`overlay::new_measurement_entry`), and the
panel keeps the pixel for `app.rs`, which applies it once the dock is back in
the state (`ImageDetail::take_measurement_start`,
`AppState::start_measurement_here`), since the raise is a layout operation
([annotation-view.md](annotation-view.md) § "Creating a measurement").
With a measurement item focused, two more follow it:
`Set Endpoint A Here` and `Set Endpoint B Here`, which set that endpoint of the
focused item to the image shown and the pixel the menu was opened at, one bench
step (`Moved endpoint B of distance #2 to IMG_0004.jpg (412.3, 230.5)`, or `Set
endpoint B of …` for an endpoint not placed). Any pixel of the photograph is
taken, since the pixel is what the endpoint stores, whether a feature is under
it or not. They are absent with no measurement item focused, and greyed with
the reason as hover text while a step on the item would be refused (a
background task holding the node, or a view-only bench) and on a node other
than the item's (`EndpointTarget::refusal_on`). The panel reports the endpoint
and the pixel in its response (`set_endpoint_here`), and the dock makes the
step through `AppState::set_endpoint`, a refusal being one failed row
([annotation-view.md](annotation-view.md) § "Setting an endpoint by hand").

After a separator, `New Edge from Here` is always offered: it turns *Add
vertices* on and marks the pixel the menu was opened at as the place of a new
edge's first vertex, which the next drag gives its direction. It puts nothing on
the bench, unfocuses the focused item and raises Annotation View beside Image Detail,
never over it. It is greyed with the
reason as hover text while a background task holds the node and on a view-only
bench, there in the sentence that ends *then start the edge again.*
(`overlay::new_edge_entry`). The panel keeps the pixel for `app.rs`
(`ImageDetail::take_edge_start`), which calls `AppState::new_edge_here` once the
frame is drawn
([annotation-view.md](annotation-view.md) § "Adding vertices").

Where the right-click was on the mark of a vertex of the focused edge item that is
in another image and projected into this one, `Move Vertex N to This Image` follows
it in the same group. It puts the vertex in this image at the same place on the
surface, as a click on this photograph's row in Annotation View's *Switch image…*
popup does, one bench step (`EdgeStep::SwitchVertex`, through
`AppState::edit_edge`). Where the popup would have several rows for this
photograph, it takes the first whose mark says nothing against it, and else the
first that gives the edge a direction. It is greyed with the reason as hover text
while a background task holds the node, on a view-only bench, where the vertex
reads no position, where no patch it can read has an observation in this
photograph, and where the edge has no direction here. Where the vertex would read
another point here, which the popup marks with ⚠, the hover text says so. The offer
is worked out once for a vertex, an image and a version
(`EdgeLayer::move_here`).

Where the right-click was on a mark of the focused edge item, projected or not,
`Remove Vertex N`
follows it in the same group, naming the vertex by its index. It removes that
vertex from the item, one bench step (`Removed vertex 1 of edge #2`), through
`AppState::edit_edge`. It is absent anywhere else, an arrow's tip
included, and goes from an open menu when the item no longer has that vertex at
that pixel. It is greyed with the reason as hover text where the step would be
refused: in core's sentence for the edge's only vertex, while a background task
holds the node, and on a view-only bench (`AppState::remove_vertex_refusal`).
The panel keeps the vertex with the pixel (`ImageDetail::menu_vertex`), and
every other entry acts on the pixel, as it does with no mark there.

After another separator comes `Save Patch...`, the 3D viewport's point menu's
last entry too: it writes the point `Edit on Bench` would stage, the one the
feature under the place the menu was opened at observes, as a patch file,
through the save dialog ([saving.md](saving.md) § "Save Patch"). It is greyed
with the reason as hover text where there is no feature, where the feature
belongs to no 3D point, and where the point has no patch to save
(`overlay::save_patch_entry`); a background task holding the node does not
grey it, since saving changes nothing. The panel reports
`PointGesture::SavePatch`, the request the viewport's entry reports, which
selects the point and leaves the dialog to `app.rs`.

What `Edit on Bench` and the two bench entries put on the bench is edited
afterwards in Track View ([`track-view.md`](track-view.md)), and the commit
there is what reaches the reconstruction. `Create Track Here` and `Find Nearby
Tracks` are the two that commit by themselves, and what they commit stays on
the bench afterwards, seated on the points it wrote, for Track View to work on
if it needs it. Every entry but `Edit on Bench` and `Save Patch...`, which name a
point, and `Remove Vertex N` and `Move Vertex N to This Image`, which name a
vertex, names a pixel, and this menu
is the viewer's way to name one by pointing at it (Annotation View's endpoint
fields take one typed), so this is where every gesture that needs one pointed
at lives.

On a `sift_files` node the bench is view-only ([`bench.md`](bench.md) § "A
view-only bench"): `Start cluster on the bench here` and `Add observation to
bench track here` are greyed with the sentence that names Convert to Embedded
Patches and ends in what to do after it, *then start the cluster again.* for
the first and *then put the point on the bench again.* for the second, and the
bench layer draws the focused item with no handle on it. `Edit on Bench` stays
live, since putting a point on the bench is how it is viewed.

`Create Track Here` acts at the pixel the menu was opened at, **not** at a
feature near it, so it is offered anywhere on the photograph, whether or not a
feature is under the pointer. Its shortcut is drawn beside it, as the menu bar
draws a key's. It is greyed, with the state's own sentence on hover
(`AppState::create_track_here_refusal`, which the step and the wire also refuse
with), while a background task holds the node, on an image with no pose (a
non-finite rotation or translation), and on a node whose observations are
`.sift` features, since the commit it ends in writes keypoints inline and only
an `embedded_patches` reconstruction stores them. The index files do not grey
it: a run builds those that are missing, and fails with the reason where it
cannot have one ([`bench.md`](bench.md) § "Create Track Here"). It raises no
panel, so the dock applies it where it reads the panel's response: the point the
commit writes becomes the selection, which Track View already follows.

`Find Nearby Tracks` sits directly below `Edit on Bench`. It too acts at the
pixel the menu was opened at, and it is greyed with `Create Track Here`'s
sentences, word for word, since it ends in the same commit
(`AppState::find_nearby_tracks_refusal`). It raises no panel either: the
nearest track on the best-ranked layer becomes the focused item and its point,
existing or just committed, the selection ([`bench.md`](bench.md) § "Find
Nearby Tracks").

`Edit on Bench` is the same entry the 3D viewport's point menu offers, under the
same name and reporting the same request
([viewport-navigation.md](viewport-navigation.md) § "The point context menu"),
so one gesture is one code path wherever it was made. What it needs is a
**point**, and what names one here is the feature under the place the menu was
opened at. Which features those are is what the observations are backed by: an
`embedded_patches` node keeps a keypoint per observation, so every feature it
draws belongs to a point; a `sift_files` node draws the `.sift` keypoints, and
one the solve matched to nothing is a feature with no point behind it (where
the image's `.sift` file cannot be used it draws its observations only, as an
`embedded_patches` node does). Both ways of having nothing to stage grey the
entry rather than hide it, in words that say which it was -- there is no
feature here, or that feature belongs to no 3D point. The hit test is the one a
left click selects by, so the entry offers the point a click there would have
selected.

The two lower entries are offered whatever backs the node's observations,
because a bench track is seeds in one image's pixels until it is
committed. Starting a cluster needs nothing but a pixel and a node no background
task is holding; adding to the bench track is greyed until an item is focused,
with *"No track is being edited: tick Edit in Track View, click a recent item
beside it, or double-click a Bench item in the Scene tree."*, since a bench
with items on it can have none focused. An image the focused item already holds a sighting in is not a
refusal -- a second one joins unpinned and `out` and is scored like any other, and
it is the `in` verdict a track cannot hold twice
([`../core/bench/editable-track.md`](../core/bench/editable-track.md)). A busy
node greys all four, carrying the state's own busy sentence.

The pixel is recorded on the frame the menu opens, in source-image coordinates
through the same `panel_to_image` transform the feature hit-testing uses: the
menu's entries are laid out on later frames, by which time the pointer has moved
off the place the user named. It is also what `Edit on Bench` hit-tests at, so
the point the entry stages is the point that was under the pointer when the menu
went up.

`Edit on Bench` and `Start cluster on the bench here` end in a layout
operation, the raise of Track View, which `Add observation` does not, so they
cannot be carried out where the panel's response is read: the frame swaps the
dock out of the state while a tab body draws, and a raise applied there would
land on the placeholder. The panel keeps each request instead
(`ImageDetail::take_point_gesture`, `ImageDetail::take_cluster_start`), as the
viewport keeps its menu's, and `app.rs` drains them once the dock is back,
the cluster through `AppState::start_cluster_here`. Neither raise covers Image
Detail: when Track View is a tab in Image Detail's own node, it stays behind
it, and the bench layer shows the focused item in the image the gesture was
made in ([panel-layout.md](panel-layout.md) § "A raise from a gesture").

**Rendering** (`image_detail/`):
- `base_scale = min(panel_w / tex_w, panel_h / tex_h)` fits the image to panel
- `effective_scale = base_scale * zoom`, `image_center = panel_center + pan`
- Image drawn via `egui::Painter::image()` with clip to panel rect
- Feature overlays use `image_to_panel(px, py)` and `panel_to_image(pos)`
  transforms derived from `image_rect` and `effective_scale` each frame
- Features outside the visible panel are culled for performance when zoomed in
- The panel rect is `ui.available_rect_before_wrap()`, which is only the panel's
  own if nothing above it has overflowed — see "The toolbar may not widen the
  panel" below

### The toolbar may not widen the panel

egui grows a `Ui`'s `max_rect` to include any widget that overflowed it
(`Placer::advance_after_rects`). The overlay toolbar wraps, but a group of
controls it keeps together, such as the *Min/max size* checkbox with its two
values, can be wider than a very narrow dock cell. In such a cell it overflows,
and the `available_rect_before_wrap()` the panel reads below it then describes
a rectangle reaching into the **neighbouring** dock cell.

That rect is load-bearing twice over: the image is fitted and centred in it, and
`platform::pointer_in_rect` tests it to decide whether a trackpad gesture is
addressed to this panel (see
[windows-precision-touchpad.md](windows-precision-touchpad.md#which-panel-a-gesture-is-addressed-to)).
An overhang therefore both mis-lays-out the image and steals gestures aimed at
whatever sits to the right — scrolling the Camera Intrinsics panel beside it
panned the image, for exactly as far into that panel as the overhang reached,
which is why widening the Image Detail panel made the symptom disappear.

So `show_overlay_toolbar` draws its rows into a child `Ui` and allocates back
only the width it was *offered*, with the height the rows took, leaving the
parent's `max_rect` alone. What does not
fit stays clipped by the `ScrollArea` egui_dock wraps every tab body in. The
panel is the only one that reads its rect *after* drawing something — every other
tab takes `available_rect_before_wrap()` as its first act, which is pristine by
construction.

### View persistence across image, reconstruction and panel changes

The panel is used to *compare*: flipping between two images with `,` / `.`,
between reconstructions with `[` / `]`, clicking a thumbnail in the strip, or
selecting a different image in the Scene Graph. Comparing a detail — a feature
that moves, a blur, a mis-registered edge — means being zoomed in on it while
the switch happens, so the view is **not** reset on any of those. Only the
explicit `Z` fit resets it. Animation playback needs no special case for this:
it is the same image switch as any other.

What is held fixed is the *region of the image*, not the raw `pan`. `pan` is in
panel pixels, so the same value frames a different part of an image of another
resolution. The invariant is the normalized image coordinate at the panel
centre:

```
anchor = 0.5 - pan / display_size          (per axis)
```

Each frame computes `display_size` from the photograph's level-0 size, panel rect and
zoom, then rescales `pan` by the ratio against `last_display_size` before
anything else uses it, and re-clamps to the pan limits. A change of image
resolution, of aspect ratio, or of panel size therefore all keep the same
region framed; two images of equal size in an unchanged panel give a ratio of
1 and carry the view over untouched, so a `,` / `.` flip is pixel-stable.

`zoom` is relative to fit, so it needs no rescale: at 8× two images of different
resolutions each show one eighth of their own frame. The rescale runs *before*
input handling and `last_display_size` is recorded *after* it, so a zoom gesture
within a frame is never mistaken for a change of extent. `reset_view` clears
`last_display_size` for the same reason — a fit view has nothing to carry.

### Looking at a place: the one function every request goes through

Three things ask this panel to look somewhere: a row click in another panel
(below), the wire's `set_image_detail_view`
([mcp-server.md](mcp-server.md) § "The Image Detail view"), and the panel's own
`Z` fit. What each of them *means* is one pure function over the frame's
geometry, in
[image_detail/view.rs](../../crates/sfm-explorer/src/image_detail/view.rs), so
two callers asking for the same place land in the same pixel:

```rust
/// What the panel was looking at on the frame it last drew: the view, and the
/// frame it is held in. Both halves, because neither is meaningful alone.
pub(crate) struct ViewGeometry {
    pub(crate) image: ImageRef,
    pub(crate) image_size: [f32; 2],   // the photograph's own pixels
    pub(crate) panel_size: [f32; 2],   // the panel body, in points
    pub(crate) pan: [f32; 2],          // image centre off panel centre, in points
    pub(crate) zoom: f32,              // 1.0 = fitted
}

impl ViewGeometry {
    /// Panel points one source pixel spans at zoom 1, and at the standing zoom.
    pub(crate) fn fit_scale(&self) -> f32;
    pub(crate) fn scale(&self) -> f32;
    /// The closest the panel zooms in this frame: `zoom_limit(fit_scale)`.
    pub(crate) fn zoom_limit(&self) -> f32;
    pub(crate) fn display_size(&self) -> [f32; 2];
    /// The rectangle of the photograph the panel shows, `[x0, y0, x1, y1]`.
    pub(crate) fn visible_rect(&self) -> [f32; 4];
}

/// Where a caller is asking the panel to look.
pub(crate) enum Look {
    Reveal { pixel: [f32; 2] },
    Pixel { pixel: [f32; 2], zoom: Option<f32> },
    Rect([f32; 4]),
    Fit,
}

/// The view `look` settles on, starting from `view`. Only `pan` and `zoom`
/// move.
pub(crate) fn look_at(view: ViewGeometry, look: &Look) -> ViewGeometry;

/// The closest the panel zooms for a photograph that fits at `fit_scale` panel
/// points a pixel: `max(ZOOM_LIMIT_FLOOR, PIXEL_ZOOM / fit_scale)`, 32 and 8.
pub(crate) fn zoom_limit(fit_scale: f32) -> f32;
```

- **`Pixel`** puts that place at the panel centre, at the zoom it names or at
  the standing one.
- **`Rect`** zooms so the rectangle fills the panel on its tighter axis and
  centres it; given its far corner first it frames the same region.
- **`Fit`** is `Z`: zoom 1.0, pan zero.
- **`Reveal`** is the row click's rule, below.

Every outcome obeys the two limits a hand obeys: the zoom is clamped to
between 1 and the zoom limit and the pan to the rule that keeps `PAN_MARGIN` points of the
image on the panel. `visible_rect` is **not** clipped to the photograph -- at
fit zoom the letterboxed axis runs past both edges -- because the invariant
worth having is that its centre is the image pixel at the centre of the panel,
which is what every `Look` aims.

**The geometry is published, not asked for.** The panel is the only thing that
knows how big its body is, and it knows that only while it is drawing, so each
frame that draws a photograph reports its `ViewGeometry` in
`ImageDetailResponse::view` and the dock puts it on
`AppState::image_detail_view`. That is what the wire's two view tools read; a
frame that drew no photograph publishes nothing and leaves the last reading
standing, and before any frame has drawn there is no reading at all. A view tool
arriving then has nothing to measure against, so it leaves its request standing
and waits for the frame that draws the photograph to publish one
([mcp-server.md](mcp-server.md) § "The Image Detail view"): what is missing is
the reading, not the view.

**A request travels beside the selection**, as `AppState::look:
Option<(ImageRef, Look)>`, written by `AppState::look_at_in_image` (which
selects the image through `select_image` as it goes) and *taken* by the dock
with `AppState::take_look` on the frame this panel shows that image. Taken
rather than read: it asks for a single view, and a request left standing would
re-frame the panel on every later frame.

### Revealing a feature named by another panel

A row of Track View, in either of its modes, is an
*observation*: it names an image **and** a place in it. Clicking one selects
the image, and this panel then shows it at whatever view was left behind, which
by the persistence above can be a corner of the frame the feature is nowhere
near. So the selection carries the feature's pixel with it, and the panel brings
that pixel into view.

The request sits beside the selection rather than in either panel:
`AppState::reveal_in_image` writes a `Look::Reveal` into `AppState::look`
(selecting the image through `select_image` as it goes, so the coupling rules
and the Action Log row are the ones every selection gets), and the dock takes it
on the frame this panel shows that image, handing it to `ImageDetail::show`.
Both panels report the pixel in their response as `reveal_feature` and the dock
turns either into that one call, so the rule below has one implementation
instead of one per panel.

`select_image` clears the field, which is what makes every other way of
selecting an image reveal nothing: the Image Browser, the Scene tree, a frustum
click and `,` / `.` name a photograph and not a place in one, and the view they
arrive at is exactly the one the persistence rule carries over.

What the panel does with the pixel, after the rescale and the pan clamp that
open every frame (so the test is against the view this frame actually starts
from):

- **At fit zoom, nothing.** The whole image is on screen, so there is nothing to
  bring into it, and the margin below would otherwise slide a fitted image
  off-centre for a feature near its edge.
- **When the pixel is already inside the middle `1 - 2 * REVEAL_MARGIN` of the
  panel per axis, nothing.** Walking down a track's rows must not jerk the image
  about for features that are all in one corner of the view. The margin is 5% of
  the panel per axis: a feature a few pixels inside the panel edge is on screen
  but not visible in any useful sense, half its neighbourhood cut off.
- **Otherwise pan so the pixel is at the panel centre**: `pan = display_size / 2
  - pixel * effective_scale`, clamped by the same pan limits as any other pan.
  Centring a pixel of the image asks for a `pan` of at most `display_size / 2`,
  which the limit `(display_size + panel_size) / 2 - 50` allows for any panel
  wider than 100 px, so the clamp bites only in a very small panel; there a
  corner feature ends on screen but off centre.

The **zoom is never touched**. It is the magnification the user chose to inspect
at, and a reveal is a statement about position. That is the whole of what makes
`Look::Reveal` a separate variant rather than a `Look::Pixel` with no zoom: the
two refusals above.

Implemented as `Look::Reveal` in
[image_detail/view.rs](../../crates/sfm-explorer/src/image_detail/view.rs) and
applied by `ImageDetail::look`
([image_detail/mod.rs](../../crates/sfm-explorer/src/image_detail/mod.rs)), and
covered headlessly in
[image_detail/tests.rs](../../crates/sfm-explorer/src/image_detail/tests.rs): a
feature out of view ends centred with the zoom unchanged, one already in view
leaves the pan alone, a fit-zoom reveal moves nothing, a corner feature in a
panel small enough for the limit to bite stops at the clamp, and the view the
frame publishes is centred on the pixel the look named -- which is the reading
`get_image_detail_view` answers with.

## Navigation minibar

A thin navigation minibar below the thumbnail strip that provides
at-a-glance position awareness and fast random-access navigation across the
full image sequence. This is essential for large datasets (100s–10Ks of
images) where the visible thumbnails represent a tiny fraction of the total
and mouse-drag panning alone is too slow for long-distance jumps.

The minibar is analogous to VS Code's minimap — a compressed visual
representation of the full content that doubles as an interactive navigation
control.

### Visual design

The minibar is ~20px tall, rendered directly below the thumbnail strip,
spanning the full width of the Image Browser panel. It has three layers,
bottom to top:

1. **Color barcode** (background): Each image in the sequence is represented
   as a narrow vertical stripe with 8 pixels of height. Each pixel is the
   average color of the corresponding vertical eighth of the 128×128
   thumbnail (top eighth, second eighth, etc.), giving a rough sense of each
   image's vertical color layout. The full sequence is mapped proportionally
   to the bar width, so the bar always represents the entire image set
   regardless of count.

   At high image counts (e.g., 10K images on a 1500px bar), multiple images
   share pixels and their colors blend together. This is intentional — the
   blended pattern creates recognizable visual landmarks. Scene changes,
   lighting shifts, indoor/outdoor transitions, and camera repositions all
   produce visible color boundaries that give the user spatial memory of the
   sequence ("the bright outdoor section is in the middle, the dark hallway
   starts near the end").

2. **Viewport indicator** (overlay): A 1px white border rectangle showing
   which portion of the sequence is currently visible in the thumbnail strip
   above. Width is proportional to
   `visible_thumbnail_count / total_image_count`. For large sequences this
   becomes a thin sliver, immediately communicating how much content exists
   beyond the visible window.

3. **Selection markers** (top): Thin vertical tick marks drawn over the color
   barcode:
   - **Cyan tick**: Currently selected image (`selected_image`). Visible
     even when the selected thumbnail is scrolled off-screen, so the user
     always knows where their selection is relative to the current view.
   - **Secondary color ticks**: Images in the track set from
     `selected_point` (if any). Uses the same secondary highlight color as
     the thumbnail track highlighting.

### Interaction

| Action | Input | Behavior |
|--------|-------|----------|
| Jump | Click on bar | Select the image at the clicked position (G1; a Ctrl-click on the selected one clears it) |
| Scrub | Left drag on bar | Select the image under the pointer in every frame of the drag |

- The position maps to an image index via `(x / bar_width) * num_images`. The
  strip scrolls the selected image into view as it does for any change of
  selection, centring its thumbnail when it was outside the visible region.
- A drag selects as it goes and is never a Ctrl-click; it can start anywhere on
  the bar, on the viewport indicator or not. A click or a drag on the bar
  pauses the animation. The play button at the bar's left end is not part of
  the bar for either.
- Only the left button scrubs. A right or middle drag on the bar selects no
  image and pans nothing, and a right click on it opens no menu.
- The minibar does not consume pan gestures that start in the thumbnail strip
  area above. Only pointer events within the minibar's own rect trigger
  navigation.

### Data model

```rust
struct NavigationMinibar {
    /// Texture: width = num_images, height = 8, RGBA.
    /// Each column has 8 pixels representing the average color of each
    /// vertical eighth of the thumbnail.
    color_barcode: Option<egui::TextureHandle>,
    /// The barcode's pixels, 8 rows of one pixel per image, kept so that a
    /// fill writes again only the columns of the rows it filled.
    barcode_pixels: Vec<egui::Color32>,
    /// Number of images when the barcode was last built (for invalidation).
    cached_image_count: usize,
}
```

- The color barcode texture is built once every display row is loaded. For each
  image, the 128×128 thumbnail is divided into 8 horizontal bands (16 rows
  each), and the average color of each band becomes one pixel in the column.
- The barcode texture is invalidated and rebuilt when the reconstruction
  changes (same trigger as `ImageBrowser::thumbnail_cache` invalidation).
- When rows awaiting their mipmaps are filled in (§ "Thumbnail loading"),
  `ImageBrowser::patch_barcode` computes the columns of those images alone,
  from their filled rows, writes them into the kept pixels and updates the
  texture with one `TextureHandle::set_partial` a column, so the barcode is
  what a build of the whole of it would give while a fill reads only the rows
  it filled.
- egui stretches the texture to fill the bar rect, so rendering cost is
  independent of image count.

### Rendering

- Paint the color barcode as a textured mesh stretched to the minibar rect.
- Paint the viewport indicator as a `rect_stroke` with a 1px white border
  over the corresponding horizontal span. The span is computed from
  `offset_x` and the visible thumbnail count.
- Paint selection ticks as thin `rect_filled` calls (1–2px wide, full
  minibar height) at the proportional x-position of each marked image.

### Performance

- The barcode is a single texture upload, built once all thumbnails are
  loaded, and a fill afterwards uploads only its images' columns. No
  per-frame cost scales with image count.
- Navigation hit-testing is a simple `rect.contains(pointer_pos)` check.
- Position-to-index mapping is O(1): `index = (x / width) * num_images`.

## Non-goals

- **Co-track point highlighting.** Selecting a point does not highlight the
  other 3D points its track images observe. That set is potentially enormous —
  a single point's track images may see thousands of others — so the highlight
  would read as "most of the cloud" rather than as an answer, and there is no
  obvious rule for trimming it that is not itself a new feature.
- **A grid mode in the image browser.** The strip is one row, horizontally
  scrolled. A multi-row thumbnail grid would show more of a large sequence at
  once, at the cost of the position-along-a-sequence reading the strip and its
  minibar are built around.
- **Epipolar lines from the selected image** as a feature-overlay mode on the
  Image Detail panel. `sfm epipolar` draws them offline; nothing in the viewer
  does.
