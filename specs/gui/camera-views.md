# Camera Views: Frustum Wireframes and Image Projection

SfM Explorer's 3D viewer draws each registered camera of a reconstruction as a
wireframe frustum pyramid at the camera's pose, with a thumbnail of the
camera's photograph drawn on the frustum's far plane. The pyramid's opening
follows the camera's field of view, and its depth is a fixed fraction of the
scene's length scale. This shows where each photograph was taken from and which
way it faced, next to the point cloud. Clicking a frustum selects that image.
Double-clicking it, or pressing Z with it selected, enters camera view: the
viewport takes that camera's pose and field of view and draws the
full-resolution photograph behind the scene, so the reconstructed points can be
compared with what the camera actually saw. `,` and `.` step the selection to
the previous and next image, and in camera view the viewport moves with it.

For the point cloud rendering pipeline that these integrate with, see
[point-cloud-rendering.md](point-cloud-rendering.md). For navigation
controls including Alt+click target picking, see
[viewport-navigation.md](viewport-navigation.md).

## Goal

Show each registered camera as a wireframe frustum pyramid in the 3D scene,
with its photograph projected onto the far plane. Support click-to-select via
GPU pick buffer, hover identification, and selection highlighting.

---

## Data Model (`sfmtool-core`)

Each registered camera pose lives in `reconstruction::SfmrImage`:

```rust
pub struct SfmrImage {
    pub name: String,                          // relative path to image file
    pub camera_index: u32,                     // index into cameras[] for intrinsics
    pub quaternion_wxyz: UnitQuaternion<f64>,  // world-to-camera rotation (canonical convention)
    pub translation_xyz: Vector3<f64>,         // world-to-camera translation
}
```

Intrinsics are stored separately in `SfmrCamera`:

```rust
pub struct SfmrCamera {
    pub model: String,                         // e.g. "PINHOLE", "SIMPLE_RADIAL"
    pub width: u32,
    pub height: u32,
    pub parameters: HashMap<String, f64>,      // focal_length or focal_length_x/y, etc.
}
```

The relationship is: `recon.images[i]` (an `SfmrImage`) references
`recon.cameras[image.camera_index]`.

**Each image is drawn through its own intrinsics.** An image may carry an
intrinsic adjustment of its camera's focal and principal point, and on an
`SFMTOOL_PINHOLE` camera a radial correction added to the camera's spline and
rolling-shutter rates read on the camera's scanlines setting
([../formats/sfmr-file-format.md](../formats/sfmr-file-format.md#per-image-intrinsic-adjustments-optional),
[../core/camera/sfmtool-pinhole-kernels.md](../core/camera/sfmtool-pinhole-kernels.md#per-image-corrections)),
so the intrinsics an image was taken with are its camera's with that
adjustment applied, `ImageSet::image_intrinsics(i)`. Everything in this spec
that reads an image's intrinsics reads those: the frustum's opening and its
image quad, the background photograph's mesh, the field of view camera view
fits, and the ray a pixel of the photograph names. An image whose adjustment is
zero, which is every image of a file without adjustments, is drawn through its
camera exactly. The geometry is built when it changes, not every frame
([`frustum_geometry`](../../crates/sfm-explorer/src/scene_renderer/upload/frustums.rs),
[`bg_image_mesh`](../../crates/sfm-explorer/src/scene_renderer/upload/bg_image.rs)),
so each image's intrinsics are read once per build.

**The lens is applied on the CPU.** No shader distorts or undistorts: every
vertex that depends on a lens, the tessellated frustum grid, its image quad
and the background mesh, is placed along a ray `pixel_to_ray` of the image's
intrinsics gave, and the shaders only transform those positions. So the radial
correction and the rolling shutter reach the GPU as vertex positions, as the
camera's own distortion does. An image whose intrinsics distort, which
includes non-zero rolling-shutter rates on an undistorted lens
(`CameraIntrinsics::has_distortion`), takes the tessellated path: a flat quad
between four corner rays would leave out how the readout bends the frame's
edges. The field of view camera view fits reads only the image's focal, as it
does for a distorted lens; the background mesh is what places the photograph
along the image's own rays, exact at its grid nodes.

There is already a `camera/frustum.rs` module with `compute_frustum_corners()` that takes
raw arrays (`&[f64; 3]` center, `&[f64; 9]` rotation, individual intrinsic floats).
It returns `[f64; 24]` (8 corners × 3 coords: near TL/TR/BR/BL then far TL/TR/BR/BL).

### Viewport Camera (`sfmtool-core`)

The viewport navigation camera is `Camera` (in `sfmtool-core`), wrapped by
`ViewportCamera` (in `sfm-explorer`) which adds FOV and clip planes:

```rust
pub struct Camera {
    pub position: Point3<f64>,
    pub orientation: UnitQuaternion<f64>,  // world-to-camera rotation (same convention)
    pub target_distance: f64,
}
```

Both `SfmrImage.quaternion_wxyz` and `Camera.orientation` store the **same thing**:
a world-to-camera rotation quaternion, into the **same camera frame**. The
`.sfmr` canonical convention (right-handed Z-up world; camera looks down
**−Z** with **+X right, +Y up** — see the "Coordinate System Conventions"
section of [`sfmr-file-format.md`](../formats/sfmr-file-format.md)) is
exactly the OpenGL-style frame the viewport camera and its reversed-Z GL
projection already use, so no axis flip or convention bridge sits between
reconstruction poses and viewport poses anywhere in the viewer. The only
difference is that `Camera` stores the world-space position directly, while
`SfmrImage` stores it implicitly as `C = -R^T * t`.

---

## Image Pose to World-Space Pose

To render a frustum, we need the camera's world-space position and a
camera-to-world rotation (the inverse of what's stored):

```
world_position   = -R^T * t           (already: SfmrImage::camera_center())
R_world_from_cam = R^T = quat.inverse().to_rotation_matrix()
```

`SfmrImage::camera_to_world_rotation_flat()` produces the rotation as
a row-major `[f64; 9]` that `compute_frustum_corners()` expects.

---

## Frustum Geometry

### World-space rotation

`SfmrImage` provides a helper to produce the camera-to-world rotation in the
format that `compute_frustum_corners()` expects. Defined in
[reconstruction/data.rs](../../crates/sfmtool-core/src/reconstruction/data.rs):

```rust
impl SfmrImage {
    pub fn camera_to_world_rotation_flat(&self) -> [f64; 9] {
        let r = self.quaternion_wxyz.inverse().to_rotation_matrix();
        let m = r.matrix();
        [m[(0,0)], m[(0,1)], m[(0,2)],
         m[(1,0)], m[(1,1)], m[(1,2)],
         m[(2,0)], m[(2,1)], m[(2,2)]]
    }
}
```

### Intrinsic access

The frustum upload reads each image's intrinsics through
`ImageSet::image_intrinsics`, which gives a `CameraIntrinsics` with that
image's per-image adjustments applied.
`CameraIntrinsics::focal_lengths()` returns `(fx, fy)` for every camera model,
`(f, f)` for a model with one focal length (e.g. `SIMPLE_RADIAL`), and
`CameraIntrinsics::principal_point()` returns `(cx, cy)`. A
`CameraIntrinsics` holds each parameter of its model as a field, so neither
call can find a parameter missing.

### GPU data layout for frustum wireframes

With `near_z = 0` the four near-plane corners collapse to a single apex at
the camera center. This gives a 4-sided pyramid with 8 edges:

```
Apex → far TL, Apex → far TR, Apex → far BR, Apex → far BL   (4 side edges)
Far face: TL-TR, TR-BR, BR-BL, BL-TL                          (4 base edges)
```

Each edge is an instance with two 3D endpoints, expanded to a screen-space-width
ribbon quad in the vertex shader (same technique as the target indicator).

```rust
#[repr(C)]
struct FrustumEdge {
    endpoint_a: [f32; 3],
    color_packed: u32,      // R8G8B8A8 — white default, cyan selected
    endpoint_b: [f32; 3],
    frustum_index: u32,     // image index for pick buffer output
}
```

For N cameras: `N * 8` edge instances. At 32 bytes each, 10K cameras = 2.5 MB.

**Open question**: The frustum wireframe doesn't currently indicate which way
is "up" for the camera. Some applications add a small triangle wireframe on
top of the frustum (like an arrowhead pointing up from the TL–TR edge),
making the camera's orientation immediately readable. This would add 2–3
extra edges per frustum.

### Selection highlighting

Selection is encoded directly in the `color_packed` field of each edge during
`upload_frustums()`. When selection changes, the entire edge buffer is
re-uploaded. This is cheap (< 2.5 MB for 10K cameras) and avoids the
complexity of a separate `FrustumMeta` storage buffer.

| State | Color | Alpha |
|-------|-------|-------|
| Default | White (255, 255, 255) | 0.7 |
| Selected | Cyan (0, 255, 255) | 1.0 |

### Frustum stub sizing

```
near_z = 0                                          (apex at camera center)
far_z  = length_scale * frustum_size_multiplier     (stub depth)
```

The image's intrinsics (fx, fy, the principal point, width, height) determine
the opening angle and aspect ratio of each pyramid. `frustum_size_multiplier`
defaults to `0.5`.

Frustum geometry is re-uploaded when any of these change:
- `length_scale` (UI slider)
- `frustum_size_multiplier` (the HUD's "Frustum" slider)
- `selected_image` (click pick)

This is tracked via `prev_frustum_length_scale`, `prev_frustum_size_multiplier`,
and `prev_selected_image` on the `App` struct.

---

## Frustum Shader (`frustum.wgsl`)

Frustums are **scene geometry**, not overlay UI. They write to the hardware
depth buffer and are occluded by points just like any other object in the
scene. This is a deliberate contrast with the target indicator, which uses
glow, depth-aware transparency, and animation.

### Vertex shader

- Reads edge endpoints (world space) and `color_packed` from instance buffer,
  and decodes its sRGB colour bytes into linear light (`unpack_srgb_rgba`,
  [architecture.md](architecture.md) § "Colour spaces")
- Selects endpoint A or B based on quad corner `x` (-1 or 1)
- Projects both endpoints to clip space
- Computes perpendicular direction in NDC for ribbon-quad expansion
- Expands by `line_half_width` pixels (default 1.0 px)
- Passes `frustum_index` as `@interpolate(flat)` for the pick buffer

### Fragment shader

Three outputs:

```wgsl
@location(0) color: vec4<f32>      // premultiplied RGBA from vertex stage
@location(1) linear_depth: f32     // always 0.0 (frustums don't affect EDL)
@location(2) pick_id: u32          // PICK_TAG_FRUSTUM | frustum_index
```

### Three render targets

The render pass uses three color attachments plus hardware depth:

| Attachment | Format | Written by points | Written by frustums / image quads | Purpose |
|------------|--------|-------------------|-----------------------------------|---------|
| `@location(0)` color | Rgba8UnormSrgb | Yes | Yes | Visible color |
| `@location(1)` linear depth | R32Float | Yes (positive) | Yes (**writes 0.0**) | EDL shading + mouse depth readback |
| `@location(2)` pick ID | R32Uint | Yes (`PICK_TAG_POINT \| point3d_index`) | Yes | Entity picking |
| hw depth | Depth32Float | Yes | Yes | Z-test during rendering |

**Frustums and image quads write 0.0 to linear depth:**

Frustums and image quads actively write `0.0` to the linear depth texture.
This is critical: when frustum geometry occludes a point, the point's positive
depth value must be cleared — otherwise the EDL shader would apply shading
to what is visually frustum geometry. Writing `0.0` ensures the EDL shader's
`depth <= 0` check correctly identifies these pixels and skips EDL.

Mouse depth readback also benefits: `depth == 0` means Alt+click snaps to
points, not wireframes or image quads.

### EDL shader compatibility

The EDL post-process shader (`edl.wgsl`) uses a three-way check:

```
alpha == 0    → background (no points or frustums rendered here)
depth <= 0    → frustum, image quad or surfel pixel (composite over background without EDL)
depth > 0     → point splat pixel (apply full EDL shading)
```

A surfel writes its depth negated rather than `0`, so the depth readback,
which takes the magnitude, finds it
([patch-rendering.md](patch-rendering.md#render-targets--reuse-the-image-quad-convention)).

### Render order

[architecture.md](architecture.md#pass-order) § "Pass Order" lists every pass
the renderer records, with what each reads and writes. The ones this spec
covers are Pass 0 (the background image), Pass 1b (frustum wireframes) and
Pass 1c (image quads); Passes 1b and 1c write color, hardware depth, `0.0`
linear depth and a pick ID.

Pass 0 only runs when in camera view mode. It renders the selected camera's
photograph into `edl_output_view`, cleared to `BG_COLOR` so
that letterbox/pillarbox bars match the normal background. The EDL pass then
uses `LoadOp::Load` (instead of `Clear`) to preserve this background, and
`discard`s empty pixels so the image shows through. See
[Photograph background](#photograph-background) for
details.

---

## Pick Buffer

### Pick ID encoding

The pick buffer stores a single `u32` per pixel:

```
Bits 31..30:  entity type tag (2 bits; tag 3 is reserved)
Bits 29..0:   global entity index (recon pick base + local index)
```

| Tag | Constant | Entity type | Index meaning |
|-----|----------|-------------|---------------|
| `0` | `PICK_TAG_NONE` | None (background) | — |
| `1` | `PICK_TAG_FRUSTUM` | Frustum / camera | Global image index |
| `2` | `PICK_TAG_POINT` | 3D point | Global point index |

[scene-graph.md § Picking](scene-graph.md#picking) describes the global index
spaces and how they decode back to a reconstruction, and where the tag values
are defined on the Rust and WGSL sides.

### Unified hover + click readback

A single pair of 5×5 staging buffers serves both hover (every frame) and click.
Every frame, the pixel under the cursor is read back, or, while a right-click
waits on its pick, the click's pixel (`Viewer3D::readback_pixel`;
[viewport-navigation.md](viewport-navigation.md) § "The point context menu"):

1. `copy_readback_region(encoder, cx, cy)` — copies a 5×5 pixel region from
   **both** the linear depth texture and the pick buffer to staging buffers.
2. `read_readback_result(device)` — maps both staging buffers, searches for
   valid values using center → 3×3 → 5×5 priority, caches results for hover
   overlay, and returns a `ReadbackResult` for click handling:

```rust
pub struct ReadbackResult {
    pub depth: Option<f32>,          // nearest valid depth in 5x5 region
    pub pick: Option<PickTarget>,    // the picked entity, decoded to a typed ref
    pub pixel: [u32; 2],             // the pixel the region was centred on
}
```

Cached accessors for the hover overlay:
- `hover_depth() -> Option<f32>` — depth under cursor
- `hover_pick() -> Option<PickTarget>` — entity under cursor

The 5×5 fuzzy search makes it easy to hover over and click on thin wireframe lines.
Both hover tooltip and click selection use the same readback result. A
right-click takes it only when `pixel` is its own (`Viewer3D::pick_read`), so
the point menu never opens on a read taken where the pointer was before.

### Region reads

The eraser brush ([edits/eraser-brush.md](edits/eraser-brush.md)) needs
every point shown inside its circle, not the one under the cursor, so the
renderer also reads a rectangle of the pick buffer
([scene_renderer/pick_region.rs](../../crates/sfm-explorer/src/scene_renderer/pick_region.rs)).
It is requested a frame ahead and answered a frame later, as the 5×5 read is:

1. During its frame the viewport sets `Viewer3D::pick_region_request` to a
   `PixelRect`, in physical pixels of the scene texture.
2. The next frame's scene encoding takes the request, and
   `copy_pick_region(device, encoder, rect)` cuts the rectangle to the texture
   and copies it to a staging buffer, rows padded to wgpu's 256-byte alignment.
   The staging buffer grows to the largest region asked for and is kept.
3. After the present, `read_pick_region(device)` maps it and decodes it into a
   `PickRegion`, which `App` stores in `Viewer3D::pick_region`, where the
   viewport's next frame reads it. Each pixel tagged `PICK_TAG_POINT` decodes
   through the per-reconstruction pick ranges as a click's pick does, to a
   `PointRef`; any other pixel, and an id outside every range, is `None`.

**A region read replaces the hover read on its frame.** The 5×5 copy runs beside
it only when a click or a right-click is waiting on its pick, since Alt+click
still sets the target while the brush is on. On a frame with a region read and no 5×5 read,
nothing is hovered: the hovered point and image are cleared, and
`hover_depth` and `hover_pick` read as none.

The capsule test is a pure function, so it is tested without a GPU:

```rust
pub(crate) fn points_in_capsule(
    region: &PickRegion,
    recon: ReconId,
    from: [f32; 2],
    to: [f32; 2],
    radius: f32,
) -> HashSet<u32>;
```

It returns the indexes of `recon`'s points shown by a pixel of the region whose
centre, `(x + 0.5, y + 0.5)`, lies within `radius` of the segment from `from` to
`to`, all in physical pixels. That capsule is the area a circle sweeps between
two cursor positions, so a fast drag leaves no gaps; `from == to` is the circle
itself. Pixels of other reconstructions are skipped. The indexes are the edited
indexes the pick buffer carries. `PixelRect::around_capsule(from, to, radius)` is
the smallest rectangle holding every pixel the capsule can select, and is what a
caller requests. The answer to a request made in frame N is read after frame
N + 1's present, so the viewport sees it in frame N + 2; a caller that asks on
every frame keeps the capsules it asked for and matches each answer by the
rectangle it named (`PickRegion::requested`; `PickRegion::rect` is that
rectangle cut to the texture):

```rust
// Frame N: ask for the area the circle swept since the last request.
let rect = PixelRect::around_capsule(from, to, radius);
viewer.pick_region_request = Some(rect);
asked.push((rect, from, to));
// Each frame: select from whatever answer has arrived.
if let Some(region) = viewer.pick_region.take() {
    if let Some(&(_, from, to)) = asked.iter().find(|(rect, ..)| *rect == region.requested()) {
        painted.extend(points_in_capsule(&region, recon, from, to, radius));
    }
}
```

The map blocks until the copy is done, as the 5×5 read's does. A preview's
region is small (a 24-pixel radius at a pixels-per-point of 2 is 97 × 97 pixels,
37 kB); a stroke's grows with how far the pointer moved in a frame.

### Click handling in Viewer3D

A single `pending_click: Option<[u32; 2]>` field with a `pending_click_is_alt: bool`
flag tracks whether a click needs to be resolved.

On click result:
- **Alt+Click**: Uses `depth` to set orbit target via `apply_pick_result()`,
  and selects nothing ([viewport-navigation.md](viewport-navigation.md#depth-under-cursor-auto-targeting))
- **Any other click**: Uses `pick` to select frustums, under the interaction
  rules ([interaction-rules.md](interaction-rules.md)):
  - Click a frustum: G1 (`selected_image = Some(idx)`).
  - Double-click a frustum: G2, enter camera view through its image, or
    switch camera when already in camera view.
  - Click background (Ctrl not held): G1, which clears the selection.

### Why GPU picking over CPU ray testing

- **Occlusion-correct**: Depth test ensures you pick what you see.
- **Scales to all entity types**: Each shader just writes its own tag
  (points write `PICK_TAG_POINT`, frustums write `PICK_TAG_FRUSTUM`).
  New entity types only need a new tag constant.
- **Cheap**: One extra `R32Uint` render target adds ~8 MB at 1080p.

---

## AppState Fields

```rust
pub struct AppState {
    // ... existing fields ...

    /// Whether to show camera frustum wireframes and images.
    pub show_camera_images: bool,     // checkbox: "Show Camera Images"

    /// Currently selected image index (set by click-picking a frustum).
    pub selected_image: Option<usize>,

    /// Frustum visualization depth multiplier.
    /// far_z = length_scale * frustum_size_multiplier.
    pub frustum_size_multiplier: f32,  // default 0.5
}
```

---

## Image Textures in Frustums

### Concept

For each camera, render its image as a textured quad on the frustum's far plane.
The four far-plane corners from `compute_frustum_corners()` define the quad
vertices. UV coordinates are derived from the quad corner positions.

### Rendering approach

A separate sub-pass (Pass 1c) from the wireframe edges:

```
Per-frustum textured quad:
  - 4 vertices (triangle strip, reuses point quad vertex buffer)
  - 1 instance per camera (4 world-space corners + frustum_index)
  - Texture: 2D texture array atlas with thumbnails packed in grid pages
  - Rendered opaque (alpha 1.0, no blending)
```

### GPU data layout

```rust
#[repr(C)]
struct ImageQuadInstance {
    corner_tl: [f32; 3],
    frustum_index: u32,     // atlas grid index + pick ID
    corner_tr: [f32; 3],
    _pad0: u32,
    corner_bl: [f32; 3],
    _pad1: u32,
    corner_br: [f32; 3],
    _pad2: u32,
}
```

64 bytes per instance. For N cameras: N × 64 bytes (640 KB for 10K cameras).

### Image quad pipeline

- **Depth test**: ON (occluded by points in front)
- **Depth write**: ON (occludes points behind)
- **Linear depth**: Writes 0.0 (same as frustum wireframes — no EDL effect)
- **Pick ID**: Writes `PICK_TAG_FRUSTUM | frustum_index` (same entity as wireframes)
- **Blending**: None (rendered opaque)

### Shader (`image_quad.wgsl`)

Bind group:
- `@binding(0)` Uniforms (view_proj, atlas_cols, atlas_rows, images_per_page)
- `@binding(1)` `texture_2d_array<f32>` — thumbnail texture array atlas (multi-page grid)
- `@binding(2)` Sampler (linear filtering)

Vertex shader: bilinear interpolation of 4 corners based on quad position.
Fragment shader: computes page (layer) and within-page atlas UV from
frustum_index, images_per_page, and grid dimensions, then samples the
texture array atlas. Outputs opaque color to 3 targets.

### Thumbnail loading

The atlas is filled from the node's **display column**
([display_thumbnails.rs](../../crates/sfm-explorer/src/display_thumbnails.rs)): the
file's own thumbnail column when it carries one, otherwise the rows the open built
from each image's `.sift` or photograph before the node appeared (see
[multi-panel-image-browser.md](multi-panel-image-browser.md) § "Thumbnail
loading"). A node with no display column and a value with no column of its own
gets no atlas.

On reconstruction load, `upload_thumbnails()` synchronously:

1. Computes atlas grid dimensions constrained by the GPU's
   `max_texture_dimension_2d` limit. When one page isn't enough (e.g.
   8192px limit → 64×64 = 4096 cells, but >4096 images), creates a
   `texture_2d_array` with multiple pages (layers). Each page has the
   same cols×rows grid layout.
2. Fills the atlas a row of cells at a time: each image's display row, looked up
   by image name in the value's image order, is expanded RGB → RGBA directly
   into a band
   spanning the atlas, at its own cell (page = `i / images_per_page`, cell
   within page = `i % images_per_page`), and each filled band goes up in one
   `write_texture`. The band is shared with the patch atlas, which is where the
   reason for it is written down (`upload/atlas.rs`): one call per tile is
   priced by the tile count rather than the pixel count, which an image set
   feels as it grows.
3. Creates the image quad bind group (uniforms + texture array view + sampler)

A cell for an image with no picture in either column holds a flat mid-grey
placeholder. The atlas is kept, not rebuilt, while the display column, the value's own column and the image list
are the ones it was built from (`UploadedThumbnails` in
[upload/thumbnails.rs](../../crates/sfm-explorer/src/scene_renderer/upload/thumbnails.rs)
holds all three: the display column and the value's column by pointer, and the
image names), which is every edit that leaves the image list alone.

Every row is built when the node appears, and only a row awaiting its
photograph's mipmap changes afterwards, when the viewer fills it in and gives
the node a new display column ([multi-panel-image-browser.md](multi-panel-image-browser.md)
§ "Thumbnail loading"). Each frame, a node whose base did not change is asked
`thumbnails_changed`, a pointer comparison of its display column with the
atlas's; when it changed, `upload_thumbnails` keeps the texture and writes
again only the cells of the rows filled since the atlas was written
(`DisplayThumbnails::filled_after` against the old column's count of fills),
one `write_texture` a cell, when the new column is the old one with rows filled
in and the image list and the value's column are the same. Any other change
builds the atlas whole.

The shader receives `images_per_page` as a uniform so it can compute the
texture array layer and within-page UV from the flat `frustum_index`.

Image quad instances are generated alongside frustum edges in `upload_frustums()`,
but only when `thumbnail_texture` exists. They are re-uploaded on
length_scale / frustum_size_multiplier changes (same as frustum wireframes).

---

## Background Photograph Loading

`upload_bg_image()` draws the viewed camera's photograph from one level of its
pyramid, the coarsest that covers the viewport within the GPU's texture limit.
The pixels come from the viewer's photograph cache, read on the rayon pool,
never on the GUI thread, and `clear_bg_image()` releases the texture
on leaving camera view. Exactly one background texture is resident at a time.
A step to another camera moves the camera in the frame the new photograph is
in the texture, so the pose and the photograph change together, and the
levels of the images before and after the one shown are read ahead so that a
step usually finds its level kept — see
[Photograph background](#photograph-background) and
[A step waits for its photograph](#a-step-waits-for-its-photograph).

---

## Viewing Through a Camera

When a frustum is selected and the user presses Z, the viewport transitions to
view through that camera — showing exactly what the camera saw, with its
photograph as the background.

### Viewing camera N (common operation)

Several actions cause the viewport to view through a specific camera. The
behavior differs depending on whether the viewport is already in camera view.

**An image with no pose is never looked through.** An image whose rotation or
translation is not finite has no pose (`SfmrImage::is_posed`), and a view
through it would put the viewport at NaN. Every action that looks through an
image asks one check first, `viewer_3d::look_through_refusal`, which the
`Viewer3D` entries below call before computing a pose, so the actions cannot
disagree about which images they refuse:

- A deliberate look-through (Z, a double-click on a thumbnail, a Scene tree
  image row, a Camera Intrinsics image link, a Track View row or a measurement
  endpoint, and the image menu's `Move Camera`) changes nothing and writes
  *Cannot look through `<image>`: it carries no pose* to the Action Log as a
  failed row, which the status line shows. An unposed image draws no frustum,
  so there is none to double-click.
- A step onto such an image while in camera view (`,`/`.`, `[`/`]` and
  playback's camera follow) leaves camera view with the viewport where it
  stands, and writes the same sentence followed by *Left camera view.* The
  selection still moves. Staying on the camera stepped from would leave the
  sequence position behind the selection, so the next step would come back to
  the refused image.
- MCP `set_view`'s `look_through` and `bench_observation` forms refuse the call
  with the same sentence ([mcp-server.md](mcp-server.md)).

**Entering from non-camera-view** (Z key, first double-click):

1. **Set the viewport camera pose** to match camera N's extrinsics
   (position from `camera_center()`, orientation from `quaternion_wxyz`).
   The stored quaternion is used **directly** — reconstruction camera
   frames and the viewport camera share the canonical −Z-forward / +Y-up
   convention, so there is no COLMAP-frame flip here. (Before the
   canonical convention, `.sfmr` poses were COLMAP-convention and this
   step conjugated in a 180°-about-X rotation; that bridge is removed.)
2. **Set `target_distance`** to the median depth of points visible to this
   camera, computed from the per-image depth histogram stored in the `.sfmr`
3. **Set FOV** to `best_fit_fov()` for perspective cameras; leave unchanged
   for fisheye cameras (see [FOV handling on enter](#fov-handling-on-enter))
4. **Set camera view mode** — stores the camera's image and
   world-from-camera rotation
5. **Trigger full-res image load** for camera N (via `upload_bg_image()`)

The animated entry, and the animated switch a double-click makes in camera
view, drop camera view for the length of the ease, so the background is
cleared while the camera moves and camera N's photograph is first drawn when
the ease ends. While the ease runs, the frame reads ahead the level the
background would draw for camera N (`app::settle_camera_view`, through
`state::prefetch_level` as the [read ahead around a step](#a-step-waits-for-its-photograph)
does), so the level is usually kept by the frame the ease lands in and drawn
in it. Where it is not, the view shows the scene alone until the level lands,
at camera N's pose, so the eased entry never draws a photograph from another
camera's pose and needs no wait of its own.

**Switching between cameras** (`,`/`.` keys, double-click while in camera view):

The steps below are applied together. A step with `,`/`.`, `[`/`]` or
playback applies them in the frame the new image's photograph can be drawn
([A step waits for its photograph](#a-step-waits-for-its-photograph)); a
double-click eases toward them.

1. **Keep the current FOV** unchanged
2. **Compute the relative orientation** of the viewport with respect to the
   outgoing SfM camera, then apply it to the new SfM camera (see
   [Camera-to-camera transitions](#camera-to-camera-transitions))
3. **Set the viewport position** to the new camera's center
4. **Set `target_distance`** from the new camera's median depth
5. **Transform `world_up`** through the same relative rotation
6. **Update `CameraViewMode`** with the new image index and rotation
7. **Draw camera N's photograph**, which a step has already put in the
   texture

This preserves the user's relative viewing direction across camera switches.

The `,`/`.` keys also update `selected_image` to match the new camera,
keeping the image browser strip and 3D viewport highlight in sync with the
viewed camera.

### Entering camera view

When Z is pressed with a frustum selected, the [view camera N](#viewing-camera-n-common-operation)
operation is performed with N = the selected frustum's image index.

### FOV best-fit

The image's intrinsics define two fields of view:

```
vfov_cam = 2 * atan(height / (2 * fy))
hfov_cam = 2 * atan(width  / (2 * fx))
```

When entering camera view mode, the viewport FOV is computed **once** so that
the camera's entire field of view fits within the viewport — the image is as
large as possible without any part being cropped. This is the same logic as
fitting a rectangle inside another rectangle: match the constraining axis.
The best-fit FOV is evaluated on entry (from the viewport aspect at that
moment) and stored; it is **not** re-evaluated per frame. After entry the FOV
is under user control (slider, zoom). See
[FOV handling while in camera view](#fov-handling-while-in-camera-view) for why
a per-frame override cannot coexist with that.

The viewport has its own aspect ratio (`viewport_width / viewport_height`).
For a given vertical FOV, the viewport's horizontal FOV is determined by:
`hfov_viewport = 2 * atan(tan(vfov/2) * viewport_aspect)`. The best-fit
chooses the vertical FOV that makes the camera's image fit exactly on the
constraining axis:

```
# Try fitting by vertical FOV
vfov = vfov_cam
hfov_at_vfov = 2 * atan(tan(vfov/2) * viewport_aspect)

if hfov_at_vfov >= hfov_cam:
    # Image fits horizontally — use vfov_cam
    # (image fills full height, pillarbox bars on sides if wider viewport)
    viewport_vfov = vfov_cam
else:
    # Image is wider than viewport can show at vfov_cam —
    # fit by horizontal FOV instead
    # (image fills full width, letterbox bars top/bottom)
    viewport_vfov = 2 * atan(tan(hfov_cam/2) / viewport_aspect)
```

The resulting `viewport_vfov` is the vertical FOV for the projection matrix.
To store it in the `fov` field (which uses the min-dimension convention), we
convert: in landscape viewports `fov = viewport_vfov` directly; in portrait
viewports `fov = 2 * atan(tan(viewport_vfov/2) * viewport_aspect)`.

No special rendering mode is needed — the standard projection matrix with
the viewport's own aspect ratio is used. The image naturally fills the
constraining axis and has bars on the other. 3D geometry aligns with the
photograph because the FOVs match on the fitted axis and the projection
is correct on both axes.

### Photograph background

The selected camera's photograph is drawn as a textured mesh behind the 3D
scene, laid along the rays of the image's pixels, so that it fills the image's
portion of the viewport (the area inside the letterbox/pillarbox bars). The
texture is one level of the photograph's pyramid, chosen for the viewport, not
the 128×128 thumbnail used for frustum far-plane textures.

#### Image loading

`upload_bg_image()` on `SceneRenderer`
([bg_image.rs](../../crates/sfm-explorer/src/scene_renderer/upload/bg_image.rs))
holds one photograph level at a time, the viewed camera's. It takes the
photograph's layout and the level's pixels from two closures the app passes,
`state::display_layout` and `state::display_level` over the viewer's
photograph cache
([photograph_requests.rs](../../crates/sfm-explorer/src/state/photograph_requests.rs);
[photograph-cache.md](../core/camera/photograph-cache.md) § "In the viewer").
The first answers the layout the cache knows, and while it is not known
starts one read of the photograph's header on the rayon pool. The second
starts one task on the rayon pool, unless the level is kept, that asks for
the level's tiles with the cache's `try_decode_tiles` and builds the level
from the tiles that call answers, at every budget; the task makes no other call to the cache, and
never calls `get_level`, which could wait on the photograph's slot. When the
decode does not fit under the build budget beside other decodes, or another
caller is decoding the photograph, `try_decode_tiles` answers `Busy` without
waiting, and the background asks again 50 ms later. Each task asks for a
repaint when it ends, and the level it read is kept, with the last levels
asked for (**Memory**, below). So no frame and no task of the background waits on a slot
or on the build count, at any budget, and a read of a photograph shares the
limit of one task per photograph with Image Detail's tile decodes. The decode
is the cache's `ImageU8::read_rgb` (the file's contents choose the decoder
and the EXIF orientation is ignored, as in
[reading-and-writing-images.md](../core/camera/reading-and-writing-images.md))
and its pyramid of `ImageU8Pyramid::full_levels` levels, so the background
shares its pixels with Image Detail. An out-of-core photograph whose mipmap
is missing or stale is `Building`: `display_layout` queues it for the quiet
task *Build mipmaps* ([background-tasks.md](background-tasks.md) § "Build
mipmaps"), and no level of it is asked for. Once the build making the
mipmap has published the photograph's coarsest level, level `K`, the one
tile a build encodes first (about one decode's time after it starts), the
background draws that level, its texture coordinates scaled for level `K` as
for any level, copied into the texture once rather than on every frame that
asks; the run wakes the viewer when it is published. Until then it is
loading, as a level being read is.
When the run that makes the mipmap ends with a repaint, the photograph's own
level is asked for, and the coarsest level stays drawn until it lands. A
photograph whose decode failed is remembered with its file's length and
modification time and not decoded again until the file changes, under a
budget of 0 too.

The loader state:

```
bg_image_texture: Option<Texture>          // one level of one photograph
bg_image_loaded: Option<LoadedBgLevel>     // its image, its level, and the
                                           // sizes of every level
bg_image_mesh_key: Option<BgMeshKey>       // what the mesh was built from
```

**Which level** (`background_level`). The coarsest level whose longer side is
still at least the viewport's longer side in physical pixels (the renderer's
`current_size`), but no finer than the first level whose longer side fits the
device's `max_texture_dimension_2d`. The viewer asks for
`wgpu::Limits::default()`, whose limit is 8192, so a 16320 x 12240 photograph
is drawn from level 2 (4080 x 3060) in a 3840 px viewport and from level 3
(2040 x 1530) in a 1920 px one, and never from a texture wider than 8192.
Once no texture is larger than this level or a photograph tile, nothing needs
more than the default limits, and they keep the level and the atlases'
paging the same on every machine; the adapter's own limits (16384 on most
desktop GPUs) would raise the finest level by one on some machines and change
nothing else.
A photograph shorter than the viewport is drawn from level 0. A pyramid with no
level inside the limit, which only a photograph a pixel or two tall can have,
draws nothing.

When viewing camera N, each frame:
- If `bg_image_loaded` holds this image at the level the rule gives for the
  current viewport, the texture is kept and the photograph is not asked for.
  The level is chosen from the stored level sizes, so a resize that does not
  change the level asks for nothing, and one that does asks the cache again.
- Otherwise the photograph's layout is asked for, the level chosen from its
  level sizes, and that level asked for:
  - **Ready**: the level is copied into a new `Rgba8UnormSrgb` texture of its
    size, RGB to RGBA with alpha 255 (the pipeline draws with no blending, so
    the alpha has no visible effect), and the bind group is rebuilt. This
    copy, of a level whose longer side is less than twice the viewport's, is
    the only work on the GUI thread.
  - **Loading**, the layout or the level: the texture keeps another level of
    the same image, so after a resize that changes the level the photograph
    stays drawn until the new level lands. A photograph of another image is
    cleared, since the view looks through a camera it was not taken from. A
    step never reaches this, since it moves the camera only once its
    photograph is in the texture
    ([A step waits for its photograph](#a-step-waits-for-its-photograph)); a
    jump onto another image from camera view (MCP `set_view`'s
    `look_through` and `bench_observation` forms, the image menu's `Move
    Camera`) draws nothing until the new photograph lands. The 3D view takes
    clicks as usual meanwhile, since a click picks a frustum or a point and
    never the photograph.
  - **Unreadable**, the layout or the level: nothing is drawn. The failure is
    remembered, so later frames ask again without decoding the file.
- Then, if `bg_image_mesh_key` does not hold the loaded image with its
  intrinsics (its camera with its intrinsic adjustment applied), its
  camera-to-world rotation and the level's texture-coordinate scale, rebuild
  the mesh (below) and the key. The photograph depends on the image alone and
  the mesh on all four, so a version that changes an image's camera, its
  intrinsic adjustment (a bundle adjustment that releases it per image writes
  one) or its pose redraws the photograph where its rays now point, without
  asking for it again.

**Texture coordinates** (`level_uv_scale`). Each halving drops an odd last
column or row, so level `l`, of `w_l` x `h_l`, covers only the level-0 columns
`0` to `w_l·2^l` and rows `0` to `h_l·2^l`. The mesh's texture coordinates,
0 to 1 across the photograph, are multiplied by `width / (w_l·2^l)` and
`height / (h_l·2^l)`, so each level-0 pixel lands on the texel that covers it
and the dropped columns and rows, fewer than `2^l`, fall past the texture's
edge, where the sampler clamps, instead of the level being stretched over them.

When exiting camera view: `clear_bg_image()` releases the texture and bind
group. Re-entering finds the level kept if it is among the last three asked
for, and otherwise the photograph in the cache, if the budget kept it, and a
task reads its level again, without decoding.

**Memory.** Beside the texture, the levels the tasks read are kept in
`PhotographRequests`, three at most and one per photograph, the one asked for
longest ago dropped first: the level of the image shown and those of the
images before and after it, which the read ahead keeps asking for, or during
an eased entry or switch the level of the image it lands on. A level
handed to the texture stays kept, so a step back to the image just shown
lands without a read, and a level another level of the same photograph
replaces, after a resize, is dropped. Levels stay kept after camera view is
left, until newer ones push them out. Each is the level the background
draws, as RGB, so 37 MB for level 2 (4080 x 3060) of a 200-megapixel
photograph in a 3840 px viewport, 111 MB for three, and at most 8192 x 6144
x 3 bytes, 151 MB, for a 4:3 photograph under the texture limit of 8192;
9 MB for a 2040 x 1536 photograph in a 1920 px viewport. While it builds the
level, a task also holds the level's tiles that `try_decode_tiles` answered,
each with its one-pixel border, about as many bytes again (38 MB for those 48
tiles of 514 x 514), and drops them once the level is built.

#### Rendering the background image

The background image renders into the EDL output texture (`edl_output_view`)
in a pass that runs before the EDL post-process. The EDL pass then
preserves this pre-rendered background for pixels where no geometry was
rendered.

**Background pass** (only runs when `camera_view` is active):
- Target: `edl_output_view`
- Clear: `BG_COLOR` (the standard dark background — fills the letterbox/
  pillarbox bars)
- Draw: the background mesh (below) textured with the photograph's chosen
  level. The pass is skipped while no photograph has landed (there is no bind
  group), and the EDL pass then clears to `BG_COLOR` as outside camera view
- No depth test, no depth write — this pass only touches `edl_output_view`
- Uses a simple shader: the vertex stage projects the mesh's ray directions,
  the fragment stage samples the texture

**EDL pass:**
- When `camera_view` is active: `LoadOp::Load` (preserves the background
  rendered in the previous pass)
- When `camera_view` is inactive: `LoadOp::Clear(BG_COLOR)`
- EDL pipeline uses **premultiplied alpha blending** on the color attachment:
  `src + dst × (1 − src_alpha)`. This composites the EDL output over
  whatever is already in the render target — either the pre-rendered image
  (camera view) or `BG_COLOR` (normal view).
- EDL shader outputs premultiplied color + alpha instead of compositing
  over `BG_COLOR` itself:
  - Empty pixels (`alpha <= 0`): `discard`. Preserves the render target
    contents (image or clear color).
  - Frustum pixels (`depth <= 0`): `vec4(color.rgb, alpha)`. The
    `color.rgb` from Pass 1 is already premultiplied.
  - Point pixels (`depth > 0`): apply EDL shading and supernova, then
    output `vec4(edl_shade(color.rgb, alpha, response) + supernova * alpha, alpha)`,
    where `edl_shade` is the premultiplied colour times the shade plus a dark
    point's rim times its alpha, a rim the pass leaves out while this
    photograph is drawn
    ([point-cloud-rendering.md](point-cloud-rendering.md#algorithm) §
    "Algorithm").
    The blend hardware adds `background × (1 − alpha)`, reproducing the
    same composite formula but against the actual background content.

The `BG_COLOR` constant is not used for compositing in the shader.
It remains only in the `LoadOp::Clear` value for normal (non-camera-view)
rendering.

In camera view the background pass is Pass 0, the first pass of the frame
([architecture.md](architecture.md#pass-order) § "Pass Order"). When not in
camera view it is skipped and the other passes run in the same order.

#### Background mesh shader

The background uses a tessellated mesh with vertices on the unit sphere
(ray directions from `pixel_to_ray`). The shader projects through a
`view_proj` matrix and forces depth to the far plane:

```wgsl
struct BgUniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> bg: BgUniforms;
@group(0) @binding(1) var bg_texture: texture_2d<f32>;
@group(0) @binding(2) var bg_sampler: sampler;

@vertex
fn vs_main(@location(0) position: vec3<f32>, @location(1) uv: vec2<f32>) -> VertexOutput {
    var out: VertexOutput;
    let clip = bg.view_proj * (bg.model * vec4<f32>(position, 0.0));
    out.clip_pos = vec4<f32>(clip.xy, clip.w, clip.w);  // depth = far plane
    out.uv = uv;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return textureSample(bg_texture, bg_sampler, in.uv);
}
```

Single render target (`edl_output_view`), no depth, no blending (opaque).
Using `w=0` transforms the position as a direction (no translation), so the
mesh appears infinitely far away. Vertices are pre-rotated during mesh
generation by the image's camera-to-world rotation — into the **owning node's
own coordinates**, exactly as frustum wireframes and image quads are built —
so `view_proj` is the standard `projection * view` used by all other
pipelines. Free-look navigation works automatically because the viewport
camera's orientation is captured in the view matrix.

`model` is that node's transform (see
[scene-graph.md](scene-graph.md), "Node Transforms and Alignment"),
the same per-recon matrix every other pass applies, written into the BG
uniform block each frame from the node the viewed camera belongs to. Camera
view enters at the node's *transformed* pose, so without it an aligned node's
background image would stay in the node's original orientation and swing out
of the view — behind the camera, for a half-turn alignment. Applying it in the
shader rather than baking it into the mesh is what keeps an `Align to…` while
camera view is open from leaving a stale background; with `w = 0` only the
rotation survives (the translation drops out and the uniform scale cancels in
the perspective divide).

### Navigating between cameras

While in camera view mode, the `,` and `.` keys step through camera images
sequentially:

| Key | Action |
|-----|--------|
| `,` | Switch to the previous camera image (by index in `recon.images`) |
| `.` | Switch to the next camera image (by index in `recon.images`) |

Navigation wraps around: pressing `.` on the last image goes to the first,
and pressing `,` on the first image goes to the last.

Each step performs the [view camera N](#viewing-camera-n-common-operation)
operation with the new image index. The transition is immediate (no
animation), matching the quick scrubbing intent of `,`/`.` for reviewing
a sequence of images, and lands in the frame the new image's photograph can
be drawn ([A step waits for its photograph](#a-step-waits-for-its-photograph)).

These keys are chosen to match the `<`/`>` mnemonics (same physical keys
without Shift) commonly used for previous/next in video editors and image
viewers. They are also the Vim keys for paragraph navigation, reinforcing
the "step through a sequence" mental model.

Outside camera view mode, `,`/`.` still step through images — they move
`selected_image` back/forward with the same wrap-around — but the 3D
viewport is left alone. This lets you scrub through the image browser /
image detail panel without the viewport jumping around.

#### A step waits for its photograph

A step changes the camera's pose and the photograph behind the view in one
frame, so the 3D view never draws one image's photograph from another
camera's pose. `Viewer3D::switch_camera_view`, which the `,`/`.` and
`[`/`]` keys and the Image Browser's playback and arrow keys call in camera
view, records the image as `CameraViewMode::switching_to` and leaves the
camera where it is. At the start of each frame's uploads, before anything
reads the pose (`app::settle_camera_view`), the app asks
`SceneRenderer::upload_bg_image_when_ready` for that image's background, the
layout and the level `upload_bg_image` would choose. While the layout or the
level is being read, or the mipmap of an out-of-core photograph is being made
and its coarsest level is not yet published, it changes nothing, and the view
keeps the image it shows, with its photograph. In the frame the level is
ready, or the coarsest level is published, the texture takes it and
`Viewer3D::finish_camera_view_switch` moves the camera onto the image, with
the relative orientation kept from the pose the view has then. A photograph
that cannot be read, a workspace file error, or an image with no photograph
path switches at once, with no photograph drawn. The frame a step is recorded
in asks for a repaint, so a step whose level is kept lands in the next frame
and not with the next event.

A second step while one waits replaces it, and steps on from it rather than
from the image shown, so a key held down moves on through the sequence and
nothing queues up; a step back to the image shown ends it. Leaving camera
view, entering it again on any image, an animated switch, a step onto an
image with no pose (which leaves camera view, as above), and a version or a
node change that removes the image, gives its index to another image or
takes its pose all end a waiting step, the camera staying where it is.

Taking the camera in hand for Move Camera (`camera_lock::enter`) while a step
waits takes the step's camera, the one the selection already names, so the
lock, camera view and the selection name the same image. It does what a jump
from camera view does: the camera snaps to that image's stored pose, camera
view moves onto the image, the step ends, and the background draws no
photograph until the image's own lands. A step never lands while a lock is
held, and none is recorded under one: `,`/`.` and `[`/`]` end the lock before
they step, as above, and playback switches no camera while one is held. A
turn or an ease inside camera view that is running when a step is recorded
is landed first, and one that starts while a step waits is let finish
before the step lands.

Only the 3D view waits. The selection moves to the new image at once, so the
Image Browser, Image Detail and the other panels follow it under
[G1](interaction-rules.md) in the frame of the key, and the 3D view highlights
the newly selected frustum while it still looks through the camera stepped
from. That view is the scene from a real camera with that camera's own
photograph, not a picture standing in for the selected one, so
[G13](interaction-rules.md) does not apply to it: a click picks a frustum or a
point as usual, and free look turns the view, whose turn the step keeps when
it lands. The `looking_through` of the view MCP reports names the image the
view shows until the step lands.

While no step waits, the frame reads ahead the levels the background would
draw for the images before and after the one shown in its node, wrapping at
the ends as the keys do and skipping images with no pose
(`state::prefetch_level`), so a step either way usually finds its level kept
and lands in the frame after the key. The read ahead starts a header read
where the layout is not known and then one level read per photograph, and
never one for a photograph that failed or whose mipmap is being made: it
starts no check of a failed file and queues nothing for *Build mipmaps*,
whose list keeps the order the panels asked in, and it waits while a step
waits, so it never delays the image a step goes to. It shares the limit of
one read per photograph with Image Detail's and Track View's tile decodes,
and those read other photographs except during playback, when Image Detail
asks for the next image's tiles too; whichever asks first reads first.

#### Where the keys are handled

`Viewer3D::handle_image_step`, called from `app::menu::shortcuts` at the top of
the frame, before the dock is drawn. They are the window's keys rather than the
viewport's: the selection they step is shared by every panel, and the stock
layout keeps the 3D Viewer and Image Detail in one node, so a handler living in
the viewport's tab body would fall silent for as long as the photograph was the
tab in front. The caller gates them on `egui_wants_keyboard_input`, like every
other accelerator, so a comma typed into a text field or a `DragValue` is a
comma.

Being app-level, the step does not ask which tab is drawn. Camera view is
viewport state that outlives its panel being on screen, so it follows the step
whether or not the 3D Viewer is visible: a hidden viewport comes back looking
through the image the selection now names, rather than through one the reviewer
left several steps ago. A camera held in hand is committed first, by
`camera_lock::exit_implicitly_on_image_step` -- before the step, so the commit
reads the pose the viewport is still holding
([edits/move-camera.md](edits/move-camera.md)).

### Exiting camera view

Camera view exits when navigation moves the camera center — orbiting, panning,
dolly zoom, or WASD fly movement. Orientation-only navigation (nodal pan /
free-look, tilt, FOV changes, target distance changes) keeps camera view
active. See
[Which navigation keeps camera view](#which-navigation-keeps-camera-view) for the
full input table.

When camera view exits, the mode flag is cleared and the image background is
hidden. The camera's pose and FOV are kept as-is. Navigation continues
smoothly from that state.

There's no special exit action; you just start moving the camera center.
Pressing Z again (with no frustum selected) performs zoom-to-fit as usual.
Pressing Home also exits camera view (explicit reset).

Camera view also ends, with the viewport where it stands, when the photograph
it looks through is deleted, by Delete Image or by a redo of one, or is taken
out by an undo of the Add Images that brought it in, as
[edit-history.md](edit-history.md) says; an undo that puts a deleted image back
does not enter it again. An animated entry still easing toward such a
photograph lands with no camera view, and one easing toward a photograph that
an edit moved to another index lands on that index.

---

## Distorted Frustum Rendering

### Motivation

The current frustum visualization assumes a pinhole camera: the image quad is a
flat rectangle and the wireframe base is four straight edges. Real cameras have
lens distortion (barrel, pincushion, or more complex), which means the actual
field of view is not rectangular. For cameras solved with distortion models
(SIMPLE_RADIAL, RADIAL, OPENCV, etc.), the frustum should show the true
projected shape of the image boundary.

The approach is to tessellate the frustum far plane into a grid mesh, with each
vertex placed along the ray corresponding to its pixel after accounting for
distortion. For pinhole cameras (no distortion), this produces the same flat
quad as today. For distorted cameras, the mesh curves to show the actual FOV
shape.

---

### Distortion Convention (COLMAP)

The camera models and parameters are COLMAP's, and their kernel math is
stated below in COLMAP's **optical frame** (+Z forward, y down). Canonical
camera space (−Z forward, +Y up) meets that frame at the camera-model
boundary through the involutive flip `S = diag(1, −1, −1)`: `project`-style
entry points map their canonical input through `S` before the kernels, and
`pixel_to_ray`-style entry points map the kernel output back through `S`,
so rays returned to the rest of the viewer are canonical (a pixel's ray has
negative z). See the "Coordinate System Conventions" section of
[`sfmr-file-format.md`](../formats/sfmr-file-format.md).

COLMAP's camera model projects a 3D point to pixel coordinates in three
steps (optical-frame coordinates):

```
1. Normalize:    x = X/Z,  y = Y/Z
2. Distort:      (x_d, y_d) = distort(x, y, k1, k2, ...)
3. Pixel coords: u = fx * x_d + cx,  v = fy * y_d + cy
```

To go from a pixel (u, v) back to a 3D ray direction, we reverse this:

```
1. Normalized distorted:  x_d = (u - cx) / fx,  y_d = (v - cy) / fy
2. Undistort:             (x, y) = undistort(x_d, y_d, k1, k2, ...)
3. Ray direction:         normalize(x, -y, -1)     (canonical camera frame,
                          i.e. S · normalize(x, y, 1))
```

The undistortion step (step 2) requires iterative solving because the distortion
function is not analytically invertible. Newton's method converges in 5-10
iterations for typical lens parameters.

The current `compute_frustum_corners()` only performs steps 1 and 3 (skipping
undistortion), which is correct for PINHOLE/SIMPLE_PINHOLE but wrong for
distorted models — it treats distorted normalized coordinates as if they were
undistorted ray directions.

---

### Undistortion by Camera Model

All iterative undistortion uses the same pattern: given distorted coordinates
(x_d, y_d), find undistorted (x, y) such that `distort(x, y) == (x_d, y_d)`.
Initialize with (x, y) = (x_d, y_d) and iterate:

```
for _ in 0..max_iterations:
    (x_d_est, y_d_est) = distort(x, y)
    x += x_d - x_d_est
    y += y_d - y_d_est
    if |x_d - x_d_est| + |y_d - y_d_est| < 1e-10:
        break
```

This is a fixed-point iteration (equivalent to Newton's method for the
identity-plus-correction form of these distortion models). It converges
reliably for typical distortion magnitudes.

**PINHOLE / SIMPLE_PINHOLE**: No distortion. (x, y) = (x_d, y_d).

**SIMPLE_RADIAL** (k1):

```
r² = x² + y²
x_d = x * (1 + k1 * r²)
y_d = y * (1 + k1 * r²)
```

**RADIAL** (k1, k2):

```
r² = x² + y²
x_d = x * (1 + k1 * r² + k2 * r⁴)
y_d = y * (1 + k1 * r² + k2 * r⁴)
```

**OPENCV** (k1, k2, p1, p2):

```
r² = x² + y²
radial = 1 + k1 * r² + k2 * r⁴
x_d = x * radial + 2 * p1 * x * y + p2 * (r² + 2 * x²)
y_d = y * radial + p1 * (r² + 2 * y²) + 2 * p2 * x * y
```

**FULL_OPENCV** (k1, k2, p1, p2, k3, k4, k5, k6): Same structure as
OPENCV but with a rational radial factor `(1 + k1*r² + k2*r⁴ + k3*r⁶) /
(1 + k4*r² + k5*r⁴ + k6*r⁶)`. Can be added straightforwardly when needed.

#### Fisheye Models

COLMAP defines 7 fisheye camera models, all sharing the same
**equidistant base projection** via `BaseFisheyeCameraModel`. The shared
projection pipeline is:

```
Forward (3D → pixel):
  1. Perspective normalize:  (u, v) = (X/Z, Y/Z)
  2. Equidistant mapping:    r = sqrt(u² + v²), θ = atan(r)
                             (uu, vv) = (u, v) * θ/r
  3. Distortion (additive):  (uu_d, vv_d) = (uu + duu, vv + dvv)
  4. Pixel coordinates:      pixel_x = fx * uu_d + cx
                             pixel_y = fy * vv_d + cy

Inverse (pixel → 3D ray):
  1. Remove focal/center:    (uu_d, vv_d) = ((px - cx)/fx, (py - cy)/fy)
  2. Undistort:              (uu, vv) = undistort(uu_d, vv_d)
  3. Inverse equidistant:    θ = sqrt(uu² + vv²)
                             scale = sin(θ) / (θ * cos(θ))  [= tan(θ)/θ]
                             (u, v) = (uu, vv) * scale
  4. Ray direction:          (u, v, 1) in the optical frame; the boundary
                             flip returns the canonical ray (u, -v, -1)
```

Step 3 (inverse equidistant) produces `(u, v)` in perspective image-plane
coordinates where `u = tan(θ)`. This is why all fisheye models have the
flat far-plane degeneracy described in
[Fisheye Camera Rendering](#fisheye-camera-rendering).

Our `distort_fisheye()` in `camera/distortion.rs` combines steps 2+3 of the forward
path into a single function operating on perspective coordinates `(x, y)`:
`theta_d = theta * (1 + k1*θ² + ...)`, `scale = theta_d / r`. This is
mathematically equivalent to COLMAP's separated approach.

The 7 COLMAP fisheye models sfmtool reads differ only in the distortion applied
in step 3 (in equidistant/theta space) and in focal length parameterization:

| COLMAP Model | Focal | Distortion Params | Distortion Formula |
|---|---|---|---|
| `SIMPLE_FISHEYE` | f | none | none |
| `FISHEYE` | fx, fy | none | none |
| `SIMPLE_RADIAL_FISHEYE` | f | k | radial: `k*θ²` |
| `RADIAL_FISHEYE` | f | k1, k2 | radial: `k1*θ² + k2*θ⁴` |
| `OPENCV_FISHEYE` | fx, fy | k1, k2, k3, k4 | radial: `k1*θ² + k2*θ⁴ + k3*θ⁶ + k4*θ⁸` |
| `THIN_PRISM_FISHEYE` | fx, fy | k1,k2,p1,p2,k3,k4,sx1,sy1 | radial + tangential + thin prism (see below) |
| `RAD_TAN_THIN_PRISM_FISHEYE` | fx, fy | k0..k5,p0,p1,s0..s3 | 6th-order radial + tangential + thin prism (see below) |

**SIMPLE_FISHEYE** (f, cx, cy): The equidistant projection `r = f·θ` with no
distortion. COLMAP has it from version 4.0.

**FISHEYE** (fx, fy, cx, cy): `SIMPLE_FISHEYE` with a focal length for each
axis. COLMAP has it from version 4.0.

**SIMPLE_RADIAL_FISHEYE** (f, cx, cy, k): Equidistant projection with one
radial distortion coefficient. The fisheye analog of SIMPLE_RADIAL. Distortion
in theta-space: `duu = uu * k*θ²`, `dvv = vv * k*θ²` where `θ² = uu² + vv²`.

**RADIAL_FISHEYE** (f, cx, cy, k1, k2): Equidistant projection with two
radial distortion coefficients. The fisheye analog of RADIAL. Distortion:
`duu = uu * (k1*θ² + k2*θ⁴)`.

**OPENCV_FISHEYE** (fx, fy, cx, cy, k1, k2, k3, k4): Equidistant projection
with four radial distortion coefficients. Distortion:
`duu = uu * (k1*θ² + k2*θ⁴ + k3*θ⁶ + k4*θ⁸)`.

**THIN_PRISM_FISHEYE** (fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1):
Equidistant projection with radial, tangential, and thin-prism distortion.
Distortion in theta-space:

```
θ² = uu² + vv²;  θ⁴ = θ²²;  θ⁶ = θ⁴*θ²;  θ⁸ = θ⁴²
radial = k1*θ² + k2*θ⁴ + k3*θ⁶ + k4*θ⁸
duu = uu*radial + 2*p1*uu*vv + p2*(θ² + 2*uu²) + sx1*θ²
dvv = vv*radial + 2*p2*uu*vv + p1*(θ² + 2*vv²) + sy1*θ²
```

**RAD_TAN_THIN_PRISM_FISHEYE** (fx, fy, cx, cy, k0..k5, p0, p1, s0..s3):
Meta/Aria fisheye model with 6th-order radial, tangential, and thin-prism
distortion. 16 total parameters. The distortion is more complex: radial
coefficients apply as `th_radial = 1 + k0*θ² + k1*θ⁴ + ... + k5*θ¹²`, then
tangential and thin-prism terms are applied to the radially-distorted
coordinates. See COLMAP source or the
[Aria documentation](https://facebookresearch.github.io/projectaria_tools/docs/tech_insights/camera_intrinsic_models)
for the full formula.

---

### Tessellated Image Quad

#### Grid geometry

The image quad for each camera is tessellated into an `N × N` vertex grid
(`(N-1) × (N-1)` cells, each split into 2 triangles). `N` is a compile-time
constant, recommended **N = 5** (4 subdivisions per edge).

For each camera, grid vertex `(i, j)` where `i, j ∈ [0, N-1]` corresponds to
pixel coordinates:

```
u = (i / (N-1)) * width
v = (j / (N-1)) * height
```

The vertex's world-space position is computed by:

1. Normalized distorted coords: `x_d = (u - cx) / fx`, `y_d = (v - cy) / fy`
2. Undistort to get the true ray direction: `(x, y) = undistort(x_d, y_d)`
3. Camera-space point on far plane: `p_cam = (x, -y, -1.0) * far_z`
   (no normalization; scale so depth = far_z, i.e. camera-space
   z = −far_z — the undistorted `(x, y)` are optical-frame image-plane
   coordinates, mapped through `S` into the canonical camera frame)
4. Transform to world space: `p_world = camera_center + R_cam_to_world * p_cam`

UV coordinates for texture lookup:

```
uv = (i / (N-1), j / (N-1))
```

This maps the full thumbnail texture across the mesh. The UVs are regular even
though the geometry is warped — the distortion is "baked into" the vertex
positions, and the texture (which is the actual distorted photograph) maps
onto the curved surface correctly.

#### Why N = 5

Lens distortion is smooth and low-frequency. A 4-subdivision grid (25 vertices)
captures the curvature well while keeping triangle counts low for scalability
to large camera counts. Comparison:

| N | Vertices/camera | Triangles/camera | Edges (boundary) |
|---|-----------------|------------------|-------------------|
| 2 | 4 | 2 | 4 (same as current) |
| 5 | 25 | 32 | 16 |
| 9 | 81 | 128 | 32 |
| 17 | 289 | 512 | 64 |

N = 5 is the sweet spot — visually smooth curves with minimal geometry
overhead. N = 2 reproduces the current flat-quad behavior exactly.

#### GPU data layout

The instanced `ImageQuadInstance` with 4 corners is replaced by a shared vertex
buffer + index buffer approach:

```rust
#[repr(C)]
struct DistortedQuadVertex {
    position: [f32; 3],   // world-space position
    uv: [f32; 2],         // texture coordinate (0..1)
    frustum_index: u32,   // image index for atlas grid lookup + pick ID
}
// 24 bytes per vertex
```

All cameras' meshes are concatenated into a single vertex buffer and a single
index buffer. Each camera contributes `N * N` vertices and `(N-1) * (N-1) * 6`
indices.

The index buffer uses `u32` indices. For camera `k`, its vertices start at
offset `k * N * N` in the vertex buffer, and its indices are pre-offset to
reference the correct vertices.

A single `draw_indexed()` call renders all image quads.

#### Memory estimates (N = 5)

| Item | Per camera | 10K cameras |
|------|-----------|-------------|
| Vertices (25 × 24 bytes) | 600 B | 5.9 MB |
| Indices (32 × 3 × 4 bytes) | 384 B | 3.8 MB |
| **Total** | ~1 KB | **~9.7 MB** |

Compare to current: 64 bytes per camera (640 KB for 10K). The tessellated
approach uses ~15× more memory for the mesh, but this is still very modest
compared to the thumbnail texture atlas (625 MB for 10K cameras at 128×128
RGBA).

#### Shader changes (`distorted_quad.wgsl`)

The shader simplifies — no more bilinear corner interpolation in the vertex
shader. Vertex positions and UVs come directly from the vertex buffer:

```wgsl
struct Uniforms {
    view_proj: mat4x4<f32>,
    atlas_cols: u32,
    atlas_rows: u32,
    images_per_page: u32,
}

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var thumbnail_texture: texture_2d_array<f32>;
@group(0) @binding(2) var thumbnail_sampler: sampler;

// PICK_TAG_FRUSTUM is declared in common.wgsl, which the pipeline prepends.

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) frustum_index: u32,
    @location(2) uv: vec2<f32>,
}

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) frustum_index: u32,
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_pos = uniforms.view_proj * vec4(in.position, 1.0);
    out.uv = in.uv;
    out.frustum_index = in.frustum_index;
    return out;
}

// Fragment shader computes page and atlas UV from frustum_index,
// images_per_page, and grid dimensions, samples texture array, outputs pick ID
```

The pipeline vertex layout changes from per-vertex `quad_pos` + per-instance
4-corner attributes to a single per-vertex layout with position, UV, and
frustum index.

---

### Tessellated Frustum Wireframe

The frustum wireframe edges are updated to follow the distorted boundary:

**Side edges** (4 total): Unchanged — straight lines from the camera center
(apex) to the four corner vertices of the tessellated grid. These are rays
through specific pixels, which are straight lines in 3D regardless of
distortion.

**Base edges**: Instead of 4 straight edges around the far face, the base
outline follows the tessellated grid boundary. For an `N × N` grid, the
boundary has `4 * (N - 1)` edge segments:

```
Top edge:    (0,0)→(1,0)→...→(N-1,0)           N-1 segments
Right edge:  (N-1,0)→(N-1,1)→...→(N-1,N-1)     N-1 segments
Bottom edge: (N-1,N-1)→(N-2,N-1)→...→(0,N-1)   N-1 segments
Left edge:   (0,N-1)→(0,N-2)→...→(0,0)          N-1 segments
```

For N = 5: 4 side edges + 16 base segments = **20 edges per camera** (vs 8
currently).

The existing `FrustumEdge` struct and frustum shader are reused without change.
The only difference is that `upload_frustums()` emits more edges per camera,
with the base edge endpoints taken from the tessellated grid's boundary
vertices.

#### Memory estimate (N = 5)

| Item | Per camera | 10K cameras |
|------|-----------|-------------|
| Edges (20 × 32 bytes) | 640 B | 6.3 MB |

Compare to current: 8 × 32 = 256 bytes per camera (2.5 MB for 10K).

---

### Pinhole Fast Path

Cameras with no effective distortion use the existing untessellated rendering
path: a flat 4-vertex image quad (via `ImageQuadInstance`) and 8 straight
wireframe edges. This saves memory and draw complexity for the common case
where many or all cameras are pinhole.

A camera is considered "effectively pinhole" when either:

1. **Model type**: `Pinhole` or `SimplePinhole` (no distortion parameters).
2. **Zero distortion parameters**: Any distortion model (e.g. `SimpleRadial`,
   `Radial`, `OpenCV`) where all distortion coefficients are zero (or below
   a small epsilon like `1e-12`). This handles cases where a solver outputs
   a distortion-capable model but converges to zero distortion.

`CameraModel` provides an `has_distortion() -> bool` method that implements
this check. It returns `false` for pinhole models and for distortion models
with all-zero coefficients.

During `upload_frustums()`, each camera is checked via `has_distortion()`:

- **No distortion**: Use the current code path — `compute_frustum_corners()`
  for the 4 corner positions, `ImageQuadInstance` for the image quad, and
  8 `FrustumEdge` entries for the wireframe.
- **Has distortion**: Use `compute_distorted_frustum_grid()` for the N×N
  tessellated grid, `DistortedQuadVertex` entries for the image quad mesh,
  and 4 + 4*(N-1) `FrustumEdge` entries for the wireframe.

Both types of image quads are rendered in the same draw pass. The pinhole
quads use the existing instanced pipeline, and the distorted quads use the
vertex/index buffer pipeline. Two `draw` calls in Pass 1c (one instanced,
one indexed) handle the mixed case. If all cameras are pinhole, the indexed
draw is skipped entirely (and vice versa).

---

### CPU-Side Computation

All tessellation and undistortion happens on CPU during `upload_frustums()`.
The GPU receives pre-computed world-space vertex positions — no distortion
math in shaders.

#### Why CPU, not GPU

- **Runs once per upload** (not per frame) — when length_scale, frustum_size,
  or selection changes. Cost is negligible.
- **Avoids shader complexity**: No branching on camera model type in WGSL.
  No iterative Newton's method on GPU.
- **Any distortion model**: New models only require a Rust function, not
  shader changes.
- **Shared vertex buffer**: All cameras' meshes are pre-built into one draw
  call.

#### New Rust API (`sfmtool-core`)

```rust
/// Undistort normalized image coordinates to recover the true ray direction.
///
/// Given distorted normalized coordinates (x_d, y_d) and camera model
/// parameters, returns undistorted (x, y) such that distort(x, y) ≈ (x_d, y_d).
///
/// Returns (x_d, y_d) unchanged for pinhole models (no distortion).
pub fn undistort_point(
    x_d: f64,
    y_d: f64,
    model: &str,
    params: &HashMap<String, f64>,
) -> (f64, f64);

/// Compute a tessellated grid of world-space positions for a camera's
/// far-plane image quad, accounting for lens distortion.
///
/// Returns `N * N` world-space positions as `[f64; N*N*3]` and
/// boundary vertex positions for wireframe edges.
pub fn compute_distorted_frustum_grid(
    camera_center: &[f64; 3],
    r_world_from_cam: &[f64; 9],
    camera: &SfmrCamera,
    far_z: f64,
    subdivisions: usize,   // N-1 (e.g., 8 for an N=9 grid)
) -> DistortedFrustumGrid;

pub struct DistortedFrustumGrid {
    /// World-space positions, row-major: grid[j * N + i] = vertex at (i, j).
    /// Length: N * N * 3.
    pub positions: Vec<f64>,
    /// Grid dimension (N = subdivisions + 1).
    pub grid_size: usize,
}
```

The `DistortedFrustumGrid` provides all the data needed to build both the
image quad vertex/index buffers and the wireframe edge buffer.

#### Integration into `upload_frustums()`

The existing `upload_frustums()` method changes as follows:

1. For each camera, call `compute_distorted_frustum_grid()` instead of
   `compute_frustum_corners()`.
2. **Wireframe edges**: Extract the 4 corner vertices for side edges (apex to
   grid corners at `(0,0)`, `(N-1,0)`, `(N-1,N-1)`, `(0,N-1)`). Walk the
   grid boundary to emit base edge segments.
3. **Image quad mesh**: Iterate the grid to build `DistortedQuadVertex` entries
   (position + UV + frustum_index). Build triangle indices for `(N-1)*(N-1)*2`
   triangles per camera.

For pinhole cameras, `undistort_point()` is a no-op, and the resulting mesh
is a flat quad identical to the current behavior.

---

### Effect on Background Image (Camera View Mode)

For perspective-like cameras (SIMPLE_RADIAL, RADIAL, OPENCV, FULL_OPENCV),
the existing distorted background mesh (`generate_bg_distorted_mesh`) works
correctly — the distortion is modest enough that `unproject` returns bounded
image-plane coordinates, and the tessellated mesh renders properly.

For fisheye cameras, the background image requires the spherical mesh approach
described in [Fisheye Camera Rendering](#fisheye-camera-rendering).

---

### Effect on Pick Buffer

No change to pick buffer behavior. All vertices in a camera's tessellated mesh
write the same `PICK_TAG_FRUSTUM | frustum_index`, so clicking anywhere on the
distorted quad selects the same camera as before.

---

## Fisheye Camera Rendering

### Problem: Flat Far-Plane Degeneracy

The existing distorted frustum pipeline places grid vertices on a **flat
plane at depth far_z** (camera-space `z = −far_z`):

```rust
let (x, y) = camera.unproject(u, v);   // optical-frame image plane, y down
let p_cam = Vector3::new(x * far_z, -y * far_z, -far_z);   // canonical frame
```

For perspective-like cameras (SIMPLE_RADIAL, RADIAL, OPENCV, FULL_OPENCV),
the unprojected `(x, y)` values are bounded because FOV is typically < 120°.
The flat far-plane works well.

For **OPENCV_FISHEYE** cameras, `unproject` returns image-plane coordinates
`(x, y)` where the ray direction is `(x, −y, −1)` up to scale and
`x = tan(theta)`. At wide angles:

| θ (degrees) | tan(θ)  | Lateral offset at far_z |
|-------------|---------|-------------------------|
| 45°         | 1.0     | 1.0 × far_z             |
| 70°         | 2.7     | 2.7 × far_z             |
| 80°         | 5.7     | 5.7 × far_z             |
| 85°         | 11.4    | 11.4 × far_z            |
| 89°         | 57.3    | 57.3 × far_z            |
| 90°         | ∞       | ∞                        |

A fisheye camera with 150° FOV has corner pixels at θ ≈ 75°, producing
`tan(75°) ≈ 3.7`. The frustum extends 3.7× farther sideways than it is deep
— a comically flat, wide shape that looks nothing like the camera's actual
field of view.

At θ ≥ 90° (full hemisphere or beyond), `tan(θ)` becomes infinite or
negative, causing the geometry to explode or flip.

### Solution: Spherical Far-Surface

For fisheye cameras, place grid vertices on a **sphere of radius far_z**
centered at the camera, rather than on a flat plane. Each vertex lies along
the correct ray direction at a fixed distance from the camera:

```rust
let dir = camera.pixel_to_ray(u, v);   // canonical unit ray (forward = −Z)
let p_cam = dir * far_z;
```

This produces a **dome-shaped** frustum that accurately represents the
camera's wide FOV. The wireframe boundary traces a curve on the dome surface,
and the image quad texture maps onto the dome correctly.

**Properties of the spherical approach:**

- All vertices are equidistant from the camera center (radius = far_z)
- Works for **any FOV**, including > 180° — rays beyond the hemisphere simply
  point backward, and the mesh wraps around the sphere accordingly. There is
  no angular limit or clamping needed.
- For narrow FOV cameras (θ < 30°), the dome is nearly flat — visually
  indistinguishable from the flat-plane result
- Side edges (apex to corners) remain straight lines (they are rays)
- Base edges between adjacent grid vertices are short chords of the sphere,
  which appear curved when there are enough subdivisions
- From the outside, the frustum of an ultra-wide (e.g., 220°) fisheye
  camera looks like a nearly-closed sphere with a small opening at the back

**When to use spherical vs flat placement:**

The spherical approach is used when `CameraModel::needs_ray_path()` returns
true: the 8 fisheye variants, for which `CameraModel::is_fisheye()` is true, and
`EQUIRECTANGULAR`, whose full panorama is drawn as a whole sphere. All
perspective-like distortion models continue to use the flat far-plane. This
avoids changing the visual appearance of existing perspective camera frustums.

### Detection: `CameraModel::is_fisheye()`

Add a method to distinguish fisheye from perspective-like models:

```rust
impl CameraModel {
    /// Returns true for camera models that use a fisheye (equidistant)
    /// projection, which requires spherical far-surface placement in the GUI.
    pub fn is_fisheye(&self) -> bool {
        matches!(
            self,
            CameraModel::SimpleFisheye { .. }
            | CameraModel::Fisheye { .. }
            | CameraModel::SfmtoolFisheye { .. }
            | CameraModel::SimpleRadialFisheye { .. }
            | CameraModel::RadialFisheye { .. }
            | CameraModel::OpenCVFisheye { .. }
            | CameraModel::ThinPrismFisheye { .. }
            | CameraModel::RadTanThinPrismFisheye { .. }
        )
    }
}
```

This is distinct from `has_distortion()` — a fisheye camera with all-zero k
values (or no distortion parameters at all, like `SimpleFisheye` and `Fisheye`, and
`SfmtoolFisheye` with a zero spline) still needs spherical placement because its
projection model is fundamentally different (equidistant vs perspective). A full
panorama, which has no distortion either, needs it for the same reason. The
detection is by model type, not distortion magnitude.

### Changes to `compute_distorted_frustum_grid()`

The grid computation in `camera/frustum.rs` is modified to use spherical placement
for fisheye and panorama cameras:

```rust
for j in 0..n {
    for i in 0..n {
        let u = (i as f64 / (n - 1) as f64) * w;
        let v = (j as f64 / (n - 1) as f64) * h;

        let p_cam = if camera.model.needs_ray_path() {
            // Spherical: place on sphere of radius far_z along the
            // canonical unit ray; a pixel past the lens's reach takes the
            // ray at the rim of it
            let dir = camera.pixel_to_ray_within_reach(u, v);
            dir * far_z
        } else {
            // Flat: perspective projection, place on plane at depth far_z
            // (canonical camera-space z = −far_z)
            let (x, y) = camera.unproject(u, v);
            Vector3::new(x * far_z, -y * far_z, -far_z)
        };

        let p_world = center + r * p_cam;
        // ...
    }
}
```

No other changes needed — the wireframe edge extraction, image quad mesh
generation, and pick buffer all work unchanged because they operate on the
grid positions regardless of how those positions were computed.

### Increased Subdivisions for Fisheye

The curvature of the spherical far-surface is much higher than the subtle
warp from radial distortion. The default `DISTORTION_SUBDIVISIONS` (N-1 = 4,
giving a 5×5 grid) is sufficient for perspective cameras but produces
visible faceting on fisheye domes.

Use a higher subdivision count for fisheye and panorama cameras:

```rust
const DISTORTION_SUBDIVISIONS: usize = 4;      // perspective distortion
const FISHEYE_SUBDIVISIONS: usize = 16;         // fisheye dome, panorama sphere

let subdivisions = if camera.model.needs_ray_path() {
    FISHEYE_SUBDIVISIONS
} else {
    DISTORTION_SUBDIVISIONS
};
```

A 17×17 grid (16 subdivisions) has 289 vertices and 512 triangles per camera
— still modest. The wireframe boundary has 64 edge segments, producing smooth
curves.

### Changes to Background Image (Camera View Mode)

The background image uses a unified tessellated mesh pipeline for all camera
models. Mesh vertices are unit ray directions on the sphere, computed via
`CameraIntrinsics::pixel_to_ray()`. This avoids the `tan(theta)` singularity
entirely and correctly handles fisheye cameras with FOV at and beyond 180
degrees.

#### Unit-sphere mesh generation

`generate_bg_distorted_mesh` calls `pixel_to_ray_within_reach` of the
image's intrinsics for each grid vertex to get a unit ray direction in camera
local space: `pixel_to_ray`'s ray, or, for a pixel that has none, the ray at
the rim of the lens's reach. Such a pixel is past the reach of an
`SFMTOOL_FISHEYE` spline, more than `f·π` from the principal point of a
`SIMPLE_FISHEYE` camera, or outside the ellipse with half-axes `fx·π` and
`fy·π` around that of a `FISHEYE` one
([sfmtool-fisheye-kernels.md](../core/camera/sfmtool-fisheye-kernels.md#inverse)),
so the image's corners past the reach are drawn folded onto the rim of what
the lens sees:

```rust
let ray = camera.pixel_to_ray_within_reach(s * w, t * h);
vertices.push(BgDistortedVertex {
    position: [ray[0] as f32, ray[1] as f32, ray[2] as f32],
    uv: [s as f32, t as f32],
});
```

For pinhole cameras, the rays point into the forward hemisphere. For fisheye
cameras, the rays can span beyond 90 degrees from the optical axis, wrapping
past the equator of the unit sphere.

#### Shader projection

The vertex shader projects unit-sphere positions through a `view_proj` matrix.
Using `w=0` transforms the position as a direction (no translation effect),
then depth is forced to the far plane:

```wgsl
let clip = bg.view_proj * vec4<f32>(position, 0.0);
out.clip_pos = vec4<f32>(clip.xy, clip.w, clip.w);
```

For rays beyond 90 degrees from the optical axis (pointing behind the
camera — positive camera-space z under the canonical −Z-forward
convention), the GPU clips triangles that straddle the boundary. Content
within the viewport's perspective FOV renders correctly.

#### Subdivision counts

```rust
const BG_PINHOLE_SUBDIVISIONS: usize = 1;       // no distortion, 4 vertices
const BG_DISTORTION_SUBDIVISIONS: usize = 32;   // perspective + distortion
const BG_FISHEYE_SUBDIVISIONS: usize = 64;      // fisheye, panorama (highly non-linear)
```

All cameras use the same pipeline — the subdivision count is the only
difference.

### FOV Handling for Fisheye Cameras

For fisheye cameras and full panoramas, the FOV is **not changed** on entering
camera view. The fisheye image is projected onto a unit sphere and the viewport
provides a perspective window into that sphere. The user can free-look to
explore the full fisheye field of view and adjust the viewport FOV with the
slider to see more or less of the image at once.

This differs from perspective cameras, where `best_fit_fov()` is computed
once on entry so the background image fills the viewport exactly. See
[FOV handling on enter](#fov-handling-on-enter) for details.

---

## Persistent camera view and free-look navigation

Camera view is persistent: the background image stays up through
orientation-only navigation, so the user can free-look around a fisheye image
with a viewport FOV narrower than the lens. It is also the mode the Move Camera
edit is made of ([`edits/move-camera.md`](edits/move-camera.md)): with a lock
held the camera comes along instead of being left behind, and the background is
turned to the pending pose through the node's model matrix rather than by a
rebuilt mesh.

That rests on one BG mesh for every camera model. Mesh vertices are unit ray
directions from `pixel_to_ray`, transformed to world space by the
camera-to-world rotation at mesh-generation time — the same convention frustum
wireframes and image quads use — so the BG shader takes the same
`view_proj = projection * view` transform as every other pipeline, with `w = 0`
so only the view rotation reaches the directions. That is what supports fisheye
cameras at and beyond 180° FOV.

### Which navigation keeps camera view

Camera view stays active for any input that does **not** move the camera
center. The background image remains visible and the `CameraViewMode` struct
is preserved. Inputs that translate the camera position exit camera view as
before.

| Input | Camera method | Moves center? | Keeps camera view? | Under the Move Camera lock |
|-------|---------------|---------------|--------------------|----------------------------|
| Left-drag / two-finger drag / gesture | `nodal_pan()` | No | **Yes** | Yes: turns the camera |
| Alt-drag / Alt+two-finger / Alt+gesture | `orbit()` | Yes | **No** | Yes: orbits the camera |
| Shift-drag / middle-drag (pan) | `pan()` | Yes | No | Yes: pans the camera |
| Ctrl-drag / right-drag / scroll wheel / pinch (zoom) | `zoom_fov()` | No | **Yes** | Yes: the FOV only |
| Alt+Ctrl scroll/drag (target push/pull) | `target_push_pull()` | No | Yes | Yes: the target only |
| WASD (fly move) | `fly_move()` | Yes | No | Yes: flies the camera |
| Q/E (tilt) | `tilt()` | No | Yes | Yes: rolls the camera |
| FOV slider | sets `camera.fov` | No | Yes | Yes: the FOV only |
| Alt+pinch | `target_push_pull()` | No | Yes | Yes: the target only |
| Home | resets orientation | N/A | No (explicit reset) | Refused, with a status line |
| Zoom to Fit (`Z` with no camera selected, Scene panel row) | `compute_fit()` | Yes | No | Refused, with a status line |
| `Z` with the image looked through selected | `enter_camera_view()` | Back to the stored pose | Yes, after the ease | Refused, with a status line |

The MCP `set_view` tool's relative forms follow the same table, since each goes
through the method of the gesture it stands for: `turn` is `nodal_pan_by` and
keeps camera view (and the lock), while `move` and `orbit` move the center and
leave it, the lock ending first as a commit
([mcp-server.md](mcp-server.md#the-relative-forms)).

**The Move Camera lock** is camera view with the camera coming along: while it is
held, the pose the viewport is at *is* the pending pose of the image being looked
through, so no input leaves camera view: every **No** in the fourth column's
neighbour becomes a **Yes**, and the two inputs that were never part of a pose,
the field of view and the orbit target, still are not. Every path that would
otherwise drop camera view goes through one funnel,
`Viewer3D::leave_camera_view`, which is where the lock is consulted. `Home`,
Zoom to Fit and `Z` on the held image are refused rather than carried to the
camera: they move the viewport by a reset, a framing or a return to the stored
pose rather than by a hand, so none is a move of the camera anybody asked for.
`Z` with another image selected looks through that image, a step away from
the camera in hand, so the lock is committed first, as a double-click on
another frustum commits it. The lock, and what committing it does, are
[`edits/move-camera.md`](edits/move-camera.md).

**Swapped bindings in camera view:** The default (unmodified) drag/scroll/gesture
performs **nodal pan** (free-look) instead of orbit, keeping camera view active.
Alt+drag performs **orbit** instead of nodal pan, exiting camera view. This swap
only applies while in camera view mode — outside camera view, the standard
bindings apply (unmodified = orbit, Alt = nodal pan). The rationale is that
free-look is the primary navigation in camera view (exploring a fisheye image),
while orbit is a deliberate exit.

**FOV zoom in camera view:** All zoom controls (scroll wheel, Ctrl+drag,
right-drag, pinch, gesture zoom) adjust the viewport FOV via `zoom_fov()`
instead of dollying the camera. This keeps camera view active and lets the user
zoom in/out on the background image. FOV is clamped to 5°–160°. Outside camera
view, zoom controls dolly the camera as before.

For gesture events (Windows DirectManipulation), the same swapped logic applies:
unmodified pan gesture calls `nodal_pan` (keeps camera view), Alt+pan gesture
calls `orbit` (exits), zoom gestures call `zoom_fov` (keeps camera view), etc.

### FOV handling on enter

When entering camera view, the FOV behavior depends on the camera model:

- **Perspective cameras**: set `camera.fov` to `best_fit_fov()` as today.
  This ensures the background image fills the viewport.
- **Fisheye cameras and full panoramas**: do **not** change `camera.fov`. The
  viewport keeps
  whatever FOV it had before entering camera view. The fisheye image covers
  a much wider area than the viewport's perspective projection can show, so
  best-fit is not meaningful. The user sees a perspective window into the
  fisheye sphere and can free-look to explore the full field of view.

### FOV handling while in camera view

`camera.fov` is not overridden per frame. Recomputing `best_fit_fov()` every
frame would handle window resizes, but it cannot coexist with a persistent camera
view: the user may have changed the FOV with the slider or a zoom control, and a
per-frame override would undo it. So the FOV is set once on entry from
non-camera-view — perspective cameras only, as above — and is under user control
after that.

### Camera-to-camera transitions

When switching from one camera view to another (`,`/`.` keys, double-click
on image in the strip or viewport), the transition preserves the user's
relative viewing direction:

1. **Keep the current FOV** — do not recompute `best_fit_fov()`.
2. **Compute the relative orientation** of the viewport camera with respect
   to the outgoing SfM camera:
   ```
   R_old_cam_from_world = R_world_from_old_cam.inverse()
   R_relative = R_old_cam_from_world * R_viewport
   ```
   where `R_viewport` is the viewport camera's current orientation (which may
   differ from the outgoing SfM camera if the user has been free-looking).
3. **Apply the relative orientation to the new SfM camera**:
   ```
   R_viewport_new = R_world_from_new_cam * R_relative
   ```
4. **Set the viewport position** to the new camera's center.
5. **Set `target_distance`** from the new camera's median depth.
6. **Update `world_up`** by transforming through the same relative rotation:
   ```
   up_in_old_cam = R_old_cam_from_world * world_up
   world_up_new = R_world_from_new_cam * up_in_old_cam
   ```
7. **Draw the new camera's background image**, in the same frame for a
   step ([A step waits for its photograph](#a-step-waits-for-its-photograph)).

This means if the user is looking 30 degrees to the right of camera A's
optical axis when they press `.`, they will be looking 30 degrees to the
right of camera B's optical axis after the switch. The view feels stable
relative to the cameras rather than jumping to each camera's optical axis.

When entering camera view from non-camera-view (Z key, first double-click),
the current behavior is preserved: set the viewport pose to exactly match
the SfM camera, set FOV to best-fit (perspective only), etc.

### BG mesh view_proj update

Because BG mesh vertices are pre-rotated to world space during mesh
generation (same convention as frustum wireframes), the BG uniform's
`view_proj` is simply the standard `projection * view` — the same
transform used by every other pipeline.

```
view_proj = projection * view
```

The shader uses `w=0` to transform positions as directions (no
translation), so only the view matrix's rotation affects the mesh.
Free-look navigation works automatically because the viewport camera's
orientation is captured in the view matrix.

The `CameraViewMode` struct stores the SfM camera's `r_world_from_cam`
rotation for the camera-to-camera transition math (not for the BG
uniform computation).

### `CameraViewMode`

```rust
pub(crate) struct CameraViewMode {
    pub(crate) image: ImageRef,
    /// The image's `.sfmr` name, by which camera view follows it when a
    /// version gives it another index.
    pub(crate) name: String,
    /// World-from-camera rotation of the SfM camera being viewed.
    /// Used to compute the relative view rotation for the BG mesh.
    pub(crate) r_world_from_cam: UnitQuaternion<f64>,
    /// The image a step goes to while its photograph is read, with its name.
    pub(crate) switching_to: Option<SwitchTarget>,
}
```

It carries no FOV of its own — there is no `vfov_cam`/`hfov_cam`, because the FOV
is not force-updated per frame — and `best_fit_fov()` is a standalone function
used only at entry. Camera view exit is decided per action rather than by a
blanket clear: only the center-moving operations in the table above drop the
mode.

## Non-goals

- **No camera up indicator on the frustum wireframes.** A frustum's roll is
  legible only from the image texture on its far plane; see the
  [GPU data layout](#gpu-data-layout-for-frustum-wireframes) open question for
  what an indicator would cost in the per-edge vertex format.
- **Thumbnail loading is synchronous**, on the upload path. There is no LRU
  texture cache with a memory budget, and a large reconstruction pays the cost
  of its rows at load time, in the open; only a row awaiting its photograph's
  mipmap is read later, on the rayon pool
  ([multi-panel-image-browser.md](multi-panel-image-browser.md) § "Thumbnail
  loading"), and its cell written again. The
  background photograph is decoded off the GUI thread through the photograph
  cache ([Photograph background](#photograph-background)), and the levels of
  the images either side of the one shown are read ahead, but no thumbnail
  stands in while a photograph loads.
- **No `FULL_OPENCV` (rational radial) distortion model** in the frustum and
  background meshes.
- **Textures are uncompressed `Rgba8`.** BC7/ASTC would cut the thumbnail atlas
  roughly fourfold at 10K cameras; nothing does that today.
- **The viewport projection is always perspective**, so a fisheye camera's full
  field of view cannot be shown at once. An equidistant viewport shader would
  show it without the perspective re-projection; free-look plus a narrower FOV is
  the current answer.

---

## Size Estimates

| Item | Size |
|------|------|
| Frustum edges — pinhole (8 × 32 bytes × 10K cameras) | 2.5 MB |
| Frustum edges — distorted N=5 (20 × 32 bytes × 10K cameras) | 6.3 MB |
| Frustum edges — fisheye N=17 (68 × 32 bytes × 10K cameras) | 21.8 MB |
| Image quad instances — pinhole (64 bytes × 10K cameras) | 640 KB |
| Image quad mesh — distorted N=5 (vertices + indices × 10K cameras) | ~10 MB |
| Image quad mesh — fisheye N=17 (vertices + indices × 10K cameras) | ~130 MB † |
| Pick buffer (R32Uint, 1920×1080) | 8.3 MB |
| Readback staging buffers (2 × 256 × 5 bytes) | 2.5 KB |
| Thumbnail texture array atlas (128×128 RGBA × 10K cameras) | 625 MB (across multiple pages if needed) |
| Background texture: one level, its longer side less than twice the viewport's (level 2 of a 16320×12240 photograph, 4080×3060 RGBA, for a 3840 px viewport) | ~50 MB |
| Background levels kept for the image shown and the two either side of it (three such levels, RGB) | ~111 MB |
| Background uniform buffer (view_proj mat4) | 64 bytes |

† Fisheye cameras at 10K scale are unlikely in practice — fisheye is
typically used with camera rigs that have a few fisheye sensors. A
reconstruction with 500 fisheye cameras would use ~6.5 MB for the image
quad mesh.

Square thumbnails (128×128) store images with non-square pixels. The
distortion is compensated on the GPU: each frustum quad has the correct
aspect ratio from camera intrinsics, and UV 0→1 mapping stretches the
texture back to the original proportions. For 10K+ cameras, consider
compressed formats (BC7/ASTC) for ~4× reduction.
