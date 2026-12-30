# Cross-Panel Hover Tracking

Resting the pointer on something in one panel of the viewer highlights the same
thing wherever else it appears: hover a 3D point and the thumbnails of the images
that observe it light up; hover a thumbnail and that camera's frustum brightens in
the 3D view. The highlight is transient — it follows the cursor and leaves nothing
behind — so it sits alongside click-to-select rather than replacing it, and lets
someone explore how the images and the structure relate before committing to a
selection.

## Motivation

The GUI supports click-to-select for images (frustum click or thumbnail click)
and points (3D point click or feature click in detail panel). Selection
propagates across all panels via `AppState::selected_image` and
`AppState::selected_point`.

Cross-panel hover feedback adds lightweight, transient visual cues that help the
user understand spatial relationships before committing to a selection. When
hovering over a 3D point, the user can see which images observe it. When
hovering over a thumbnail, the corresponding frustum highlights in the 3D view.

## Design

### Hover State

Two fields on `AppState`, in
[state.rs](../../crates/sfm-explorer/src/state.rs) with the
`AppState::own_hover` that writes them:

```rust
pub(crate) hovered_image: Option<ImageRef>,  // the image under the pointer
pub(crate) hovered_point: Option<PointRef>,  // the 3D point under the pointer
```

These are written every frame by the panel that has the pointer. Only one
panel has the pointer at a time, so there is no conflict.

Both fields are cleared in `append_node()` alongside `selected_image` and
`selected_point` when an opened reconstruction lands.

### Hover Sources

| Panel | Produces `hovered_image` | Produces `hovered_point` |
|-------|--------------------------|--------------------------|
| 3D Viewer | From GPU pick buffer (frustum tag) | From GPU pick buffer (point tag) |
| Scene tree | From a camera's image row ([scene-graph.md](scene-graph.md)) | — |
| Image Browser | From thumbnail hit-test | — |
| Image Detail | — | From nearest-feature hit-test (8px radius) |
| Track View | From an observation row, or its mark in the picture of the view-direction term: the row's image, in Viewed and Edited mode ([track-view.md](track-view.md)) | — |
| Track Table | — | From a live row: the row's point ([track-table.md](track-table.md#selection-and-hover)) |
| Annotation View | From an endpoint block or an edge's vertex row: the endpoint's or the vertex's image ([annotation-view.md](annotation-view.md)) | — |
| Camera Intrinsics | From a per-image histogram's bin: the image a click there selects ([camera-intrinsics.md](camera-intrinsics.md#2-parameters)) | — |
| Colour Model | From an image's row, from a bin of an images' histogram or from a tick under a residuals' histogram: the image a click there selects ([colour-model-panel.md](colour-model-panel.md#gestures)) | From a bin of the view-direction terms' sizes, or of the residuals: the point a click there selects |

Edit History, Action Log and Background Tasks produce no hover.

**Panel pointer ownership:** a panel that produces a hover owns it while it
has the pointer, and writes both fields through `AppState::own_hover`: the
one it produces, and `None` for the other, so a highlight left by the panel
the pointer came from does not stay (G6 of
[interaction-rules.md](interaction-rules.md)). Each panel reports a
`has_pointer` flag in its response for this, except the Track Table, which
owns the hover only over its live rows. The 3D Viewer owns it while the
pointer is over its viewport (`hover_pixel` is set) through
`AppState::keep_hover`, which writes neither field: the pick read-back after
the egui pass writes them.

**Leaving a panel:** after the dock's panels have drawn,
`AppState::forget_unowned_hover` clears both fields when no panel owned the
hover in that pass. So the pointer over a panel that produces no hover, over
the 3D Viewer's HUD, over a tab bar, or off the window altogether clears both,
and moving it into another panel hands the hover to that panel. Off the
window, egui gets `Event::PointerGone` and has no pointer position, so no
panel has the pointer; a person's mouse moving off the window and the MCP
`hover` with `leave: true` ([mcp-server.md](mcp-server.md#click--hover)) both
end there.

**Frame timing:** Hover state persists across frames (NOT cleared at frame
start). This is essential because uniform writing happens before the egui
panel pass — the uniforms use the previous frame's hover state, which is
set either by the readback (for 3D viewer) or by panel responses (for
the other panels). The readback runs after the egui pass, setting hover for
the next frame's uniform writing.

**One-frame readback delay:** The GPU pick buffer readback is one frame behind.
When the pointer moves from the 3D viewer to another panel, the readback
result from the previous frame may still arrive. The readback-to-hover
conversion is gated on whether the 3D viewer currently has pointer focus
(check `viewer_3d.hover_pixel.is_some()` for the *current* frame).

### Hover Consumers

#### 3D Viewer

| Hover State | Visual Effect |
|-------------|---------------|
| `hovered_image` (from browser) | Brightness boost on hovered frustum wireframe (via uniform in fragment shader) |
| `hovered_point` (from detail) | Brightness boost on hovered 3D point (via uniform in fragment shader) |

The 3D viewer also renders hover info in the bottom-left overlay. This
is independent of the `hovered_*` state fields — the overlay shows info for
whatever entity is under the cursor in the 3D viewport itself, and only while
the cursor is over the viewport (`hover_pixel` is set): the read-back it comes
from runs only then, so what it last read is stale once the cursor is on the
HUD, in another panel or off the window.

#### Image Browser

| Hover State | Visual Effect |
|-------------|---------------|
| `hovered_point` (from 3D/detail) | Semi-transparent orange fill on thumbnails of images that observe the hovered point |
| `hovered_image` (from 3D viewer) | Soft highlight border on the hovered frustum's thumbnail |

The browser computes `hover_track_images` from `hovered_point` using the same
`compute_track_images()` helper used for selection. Displayed as a softer
version of the existing orange border (semi-transparent orange fill rather than
a border stroke).

The browser communicates hover back via `hovered_image: Option<usize>` on
`ImageBrowserResponse`, set each frame based on which thumbnail the pointer
is over.

#### Image Detail

| Hover State | Visual Effect |
|-------------|---------------|
| `hovered_point` (from 3D viewer) | White outline circle at the feature's location in the current image |

When `hovered_point` is `Some` and differs from `selected_point`, the
observation of that point in the currently displayed image's feature list is
found and drawn with a white outline circle (slightly larger than normal
feature circles).

The detail panel communicates hover back via `hovered_point: Option<usize>` on
`ImageDetailResponse`. The hit-test uses an 8px radius for nearest-feature
search.

#### Camera Intrinsics and Colour Model

| Hover State | Visual Effect |
|-------------|---------------|
| `hovered_image` (from any panel) | A brighter bar, with a translucent band behind it, on the histogram bin that holds the image, and in the Colour Model panel the hover fill on its row, and on the bin and the tick of the selected point's view in the image under the residuals' histograms |
| `hovered_point` (from any panel) | The same bar and band on the bin of the Colour Model panel's histogram of the view-direction terms' sizes that holds the point |

### Performance Considerations

**Frustum hover highlight via uniform (NOT re-upload):** `hovered_image` is
passed as a uniform to the frustum shader, which boosts brightness in the
fragment shader. This is zero-cost per frame — no frustum buffer re-upload.

The `hovered_image_index: u32` field is in `FrustumUniforms`. The sentinel
value `0xFFFFFFFF` means "no hover".

**Point hover highlight via uniform:** `hovered_point_index: u32` in
`PointUniforms` follows the existing `selected_point_index` pattern. The
point fragment shader highlights the hovered point with a distinct color
(bright cyan) when it differs from the selected point. Sentinel: `0xFFFFFFFF`.

**Hover track images:** Computing track images requires scanning the track
observations array for a point index. This is O(track_length), typically
< 100 observations. Negligible at 60 fps.

**Detail feature lookup:** Finding a feature by point index in the current
image's feature list is O(N) where N is the number of features (typically
< 10,000). Negligible per frame.

### State Lifetime

Hover state is transient but persists across frames:
- Set every frame by the panel that owns the hover (`AppState::own_hover`)
- Replaced when a different panel takes the pointer (each panel clears the
  hover field it does not produce when it has the pointer)
- Cleared after a dock pass in which no panel owned the hover
  (`AppState::forget_unowned_hover`)
- Cleared when an opened reconstruction lands (`append_node()`)
- Never persisted or saved
- Does not affect GPU buffer uploads (frustums, points, track rays)
- Does not trigger SIFT cache loading or image loading

### Interaction with Selection

- Hover and selection are independent: hovering does not change selection
  (G6 of the interaction rules, [interaction-rules.md](interaction-rules.md))
- When `hovered_point == selected_point`, the hover highlight is suppressed
  (the selection highlight is already stronger)
- When `hovered_image == selected_image`, the hover highlight is suppressed
- Click converts hover to selection (existing behavior, unchanged)

### Point Index Mapping

The point shader uses `instance_index` as the point3d_index, and the frustum
shader uses `frustum_index` from instance data. Both match the reconstruction
array indices because points and frustums are uploaded in order. The hover
uniform comparison relies on this assumption.
