# Patch (Surfel) Rendering in the 3D Viewport

The SfM Explorer draws a reconstruction's **embedded patches** in the 3D
viewport as small textured, oriented quads ("surfels"). An embedded patch is a
small square of surface stored with a 3D point in the `.sfmr` file: a frame (the
point's position and two in-plane half-extent vectors, whose cross product is
the normal) and an RGBA bitmap of what the surface looks like there. The viewer
draws one surfel for each point that has both. A reconstruction that carries
frames but no bitmaps draws no patches. Under the Patches point style a point
whose patch surface is measured is drawn as that surface instead, ray-marched
inside a box around its square ([Measured patch surfaces](#measured-patch-surfaces)).

The point-splat renderer draws each 3D point as a camera-facing round billboard
(see [point-cloud-rendering.md](point-cloud-rendering.md)). A patch adds the
surface information a splat lacks: instead of a view-facing dot, each point is
drawn as a **world-oriented rectangle** textured with the point's patch bitmap,
so the viewport shows the reconstructed *surface* — orientation, texture, and
local appearance — not just a cloud of colored specks.

This is the 3D-viewport counterpart to the 2D patch-strip inspectors
(`sfm inspect --strips`, `sfm compare --strips`), which show a point's patch
and its views of it as rows of 2D tiles.

---

## Data source (already present)

Everything this feature needs is already carried on the loaded
`SfmrReconstruction` (`crates/sfmtool-core/src/reconstruction/data.rs:203-212`),
as columnar per-3D-point arrays parallel to `points`:

| Field | Type | Meaning |
|-------|------|---------|
| `patch_u_halfvec_xyz` | `Option<Array2<f32>>` `(P, 3)` | in-plane axis **u** × half-extent, world space |
| `patch_v_halfvec_xyz` | `Option<Array2<f32>>` `(P, 3)` | in-plane axis **v** × half-extent, world space |
| `patch_bitmaps_y_x_rgba` | `Option<Array4<u8>>` `(P, R, R, 4)` | per-point RGBA tile; **alpha = per-pixel cross-view agreement confidence**, and alpha `0` = no colour |
| `points[i].position` | `Point3<f64>` | patch **center** (not stored on the patch — it *is* the point) |
| `points[i].w` | `f64` | `1.0` finite, `0.0` at infinity |
| `points[i].normal` | `Vector3<f32>` | outward normal (`= normalize(u × v)`) |
| `patch_surface` | `Option<Arc<PatchSurfaceColumns>>` | per point, its height codes `(P, R, R)` and status; a measured patch is drawn by the march ([Measured patch surfaces](#measured-patch-surfaces)) |

Key facts that shape the design:

- **The center is the point position; the normal is derived** from `u × v` (a
  right-handed frame — `u × v` points back toward the camera for a front-facing
  patch). The raster reverses `v` (steps rows along `−v`) to render un-mirrored,
  which is why the vertex shader flips the bitmap's `v` texture coordinate. There
  is no separate patch struct at rest — the frame is the two half-vectors.
- **A point with no patch is an all-zero row**, of the frame or of the
  bitmaps. A point has a patch to draw when its `u` row is nonzero
  (`patch_frame_is_stored`, the format's own test for a present row) and some
  texel of its bitmap row carries colour, its alpha above `0`
  (`patch_bitmap_is_stored`), both in
  `sfmtool_core::reconstruction` and the rule the web export reads too; the
  Track Table's *Patch* cell reads the bitmap half. A zero `v` beside a nonzero
  `u` is a degenerate frame, not a missing one, as the format's derived
  normals count it: the point is packed as a surfel whose quad has no area.
  The uploader skips every other point, so no surfel is drawn as a black
  square.
- **`u`/`v` are present-or-absent together.** Bitmaps require the frame but are
  independent of it: a reconstruction can carry frames with **no** bitmaps (e.g.
  a `to-embedded-patches` result before `refine_normals(render_bitmaps=True)`).
  See [What gets drawn](#what-gets-drawn-by-what-the-reconstruction-carries).
- **Four corners are trivial:** `center ± u_halfvec ± v_halfvec`. This is exactly
  `OrientedPatch::to_world(±1, ±1)` (`patch/cloud.rs:92-98`), and the `(s, t) ∈
  [-1, 1]²` patch frame maps to bitmap UV identically to the existing camera
  image-quad shader (`u = (x+1)·0.5`, `v = (y+1)·0.5`,
  `shaders/image_quad.wgsl:24,40-42`).

No new format work, no new bindings, no `maturin` rebuild: the renderer reads
fields the reconstruction already exposes.

---

## The pipeline mirrors the camera image-quad pipeline

The viewport already has a textured-quad pipeline — the **image quad** that
projects a camera thumbnail onto a frustum's far plane
(`scene_renderer/pipelines/image_quad.rs`, `shaders/image_quad.wgsl`, drawn in
`scene_renderer/render.rs:270-283`). The patch pipeline is that pipeline with two
changes: per-instance orientation vectors (instead of four precomputed corners),
and a per-instance atlas layer. It lives in **Pass 1** (the MRT geometry pass)
alongside points and image quads, so patches occlude and are occluded by both.

### Per-instance data

Compute corners in the vertex shader (smaller buffer, mirrors the point-splat
billboard expansion) rather than precomputing four corners CPU-side:

```rust
#[repr(C)]
struct PatchInstance {
    center: [f32; 3],       // world position (unit direction when w == 0)
    w: f32,                  // 1.0 finite, 0.0 at infinity
    u_halfvec: [f32; 3],     // world-space u axis × half-extent
    height_min: f32,         // a marched patch's lowest included height
    v_halfvec: [f32; 3],     // world-space v axis × half-extent
    atlas_layer: u32,        // page-packed index into the patch texture array
    point_index: u32,        // global recon.points index — for picking (see below)
    height_max: f32,         // a marched patch's highest included height
    measured: u32,           // 1: the Patches style draws it by the march
    _pad0: u32,
    view_direction_term: [f32; 4],   // the coefficients and b · d_ref
    view_direction_bounds: [f32; 2], // the ends the term is held between
}
```

The last two fields are for the HUD's [View Direction](#view-direction) box, and
take 24 of the instance's 88 bytes, 2.4 MB at 100,000 patches.
With them the surfel pipelines use the 16 vertex attributes that wgpu's default
limit allows, so a further per-patch value needs a place in one of these or a
buffer binding.

`atlas_layer` and `point_index` differ because zero-row points get no patch: the
uploader compacts present patches into the instance/atlas buffers, so the
instance's atlas slot is *not* its point index. `point_index` is carried
explicitly so picking resolves to the original point.

### Vertex shader (`shaders/patch.wgsl`)

Given the unit quad the point pipeline also reads (the splat corner buffer,
`SplatCorner { position: [f32; 2], dimmed: u32 }` in slot 0, corners at `±1`,
whose `dimmed` marks the Track Table filter's dimmed draw; see
[point-cloud-rendering.md](point-cloud-rendering.md) § "The Track Table's
filter"):

```wgsl
// s, t in [-1, 1] from the unit quad corner
let corner_world = center + s * u_halfvec + t * v_halfvec;   // finite (w == 1)
let clip = view_proj * vec4(corner_world, 1.0);
// uv for the bitmap: (s, t) -> [0, 1]
let uv = vec2((s + 1.0) * 0.5, (t + 1.0) * 0.5);
```

For **points at infinity** (`w == 0`), the corner is a *direction*
`center + s·u + t·v` and must be transformed with the same `w = 0` homogeneous
path the point splats and background mesh already use — `view_proj * vec4(dir,
0.0)`, translation drops out, depth biased to `INF_EPSILON` (see
[point-cloud-rendering.md §Points at Infinity](point-cloud-rendering.md#points-at-infinity)
and `OrientedPatch::corner_homogeneous`, `patch/cloud.rs:100-110`). An infinity
patch is a tangent-to-the-sky quad; it holds angular position under camera
translation, exactly like its point splat.

The same vertex shader also applies the front-face cull (see
[Blending and face culling](#blending-and-face-culling)): a back-facing patch
returns a clipped vertex before corner expansion, so its quad drops out, unless
it is highlighted, when it passes `back_facing = 1` flat to the fragment stage
instead.

### Fragment shader

1. Measure the fragment's distance to the quad's nearest edge in screen pixels,
   `edge_px`: each patch coordinate's distance to its nearer edge over the
   length of its screen-space gradient (`dpdx`, `dpdy`). It comes first because
   WGSL allows derivatives only in uniform control flow, before any `discard`.
2. Read the bitmap at `uv` → `texel` (`patch_texel`). A texel whose alpha is
   `0` carries no colour, whatever its colour bytes hold
   ([formats/sfmr-file-format.md § `points3d/patch_bitmaps_y_x_rgba`](../formats/sfmr-file-format.md#points3dpatch_bitmaps_y_x_rgbanrr4uint8zst-optional)):
   off the photograph, or a measured patch's excluded texel or one its
   reference observation does not see. The shader loads the four texels a
   linear sampler would blend at `uv` (`textureLoad`, each clamped to the
   patch's own cell), weights each by its bilinear weight where its alpha is
   above `0` and by nothing where it is `0`, and divides the summed colour and
   alpha by the summed weight, `coverage`. So a hole does not darken the
   texels beside it, as blending its black colour bytes would, and colour
   bytes another writer left at alpha `0` never show. Where every texel
   carries colour the read is the linear sampler's blend. The noop device
   runs no shader, so
   [pipelines/patch/tests.rs](../../crates/sfm-explorer/src/scene_renderer/pipelines/patch/tests.rs)
   pins `patch_texel`'s lines and mirrors them on the CPU, and checks the
   mirror on tiles with holes.
3. **Outline.** A fragment of a highlighted surfel (its point selected, hovered
   or called out) with `edge_px` under 2.5 points, in pixels by
   `PatchUniforms::pixels_per_point`, is in the outline band; see
   [Picking, hover, selection](#picking-hover-selection).
4. **Texels without colour, and the edge cutoff.** A fragment whose
   `coverage` is under one half (`PATCH_COVERAGE_TO_DRAW`) is discarded at
   every edge cutoff, so what is behind a hole shows through it, and a click
   there picks what is behind, since a discarded fragment writes no pick id.
   Along a straight edge of a hole that cut is the boundary between its
   texels and their neighbours; at a hole's corner the bilinear weights round
   it. The
   alpha of the texels that carry colour, `texel.alpha`, is per-pixel
   cross-view confidence, not opacity. The edge cutoff treats it as coverage:
   `discard` when `texel.alpha < alpha_cutoff`, so ragged patch edges and
   unfilled corners can drop out and the quad reads as a fitted surfel, not a
   hard rectangle. **The default is `0.0`** — discard no texel that carries
   colour, render each opaque — which reads better in practice than a carved
   edge; raise the slider to trim ragged borders. A fragment in the outline
   band is never discarded, so the outline traces the whole square. Every
   fragment outside the band of a back-facing surfel is discarded, so a
   highlighted surfel seen from behind shows its outline and no texels.
5. Colour: the texel, times its patch's [View Direction](#view-direction) gain
   (`lit_texel`), tinted, then the brush's red or pale red for mask word
   `3` or `4`, else the highlight colour in the outline band. Output
   premultiplied RGBA to the color target, at the global `patch_opacity` times
   the filter's dim alpha, or opaque in the outline band.
6. Depth targets — see below.
7. Pick target: `PICK_TAG_POINT | point_index`, in the outline band too.

### Render targets — reuse the image-quad convention

The three-MRT + hardware-depth layout is identical to points/image-quads
(`point-cloud-rendering.md §Three Render Targets`). Patches follow the
**image-quad** convention, not the point convention, except that their linear
depth still carries their depth:

| Target | Patch writes | Rationale |
|--------|-------------|-----------|
| Color `Rgba8UnormSrgb` | premultiplied patch color × opacity | visible surfel |
| Linear depth `R32Float` | **minus** the view-space depth (`0.0` for a patch at infinity) | the EDL pass shades only depth `> 0`, so a textured surface gets no edge-darkening; the depth readback reads the magnitude, so Alt+click sets the target on a patch |
| Pick `R32Uint` | `PICK_TAG_POINT \| point_index` | clicking a patch selects its point |
| HW depth `Depth32Float` | **real** reversed-Z depth, `depth_write = true`, `depth_compare = Greater` | correct occlusion against points, frustums, and other patches |

Writing real hardware depth and negated linear depth means patches **occlude
correctly** yet are treated by the EDL pass as "surface" pixels (its
`depth <= 0` branch, which frustums and image quads take with `0.0`), which is
the behavior we want. The sign is all that keeps a patch out of EDL: the
5×5 depth readback (`scene_renderer/readback.rs`) takes each pixel's magnitude,
so Alt+click and the hover text's depth find a patch's depth as they find a
splat's, where with `0.0` they would find none and Alt+click on a patch would
leave the target where it was. The target indicator, which reads the hardware
depth, sees a patch at its real depth. See [Open questions](#open-questions)
for the EDL-on-patches alternative.

`PICK_TAG_POINT | point_index` is deliberate: a patch and its point are the same
entity, so a patch click reuses all existing point selection/hover/track-detail
wiring for free — no `PICK_TAG_PATCH`, no new pick decode branch.

### Blending and face culling

- **Blending:** `PREMULTIPLIED_ALPHA_BLENDING` on the color target, as points and
  image quads use. With `depth_write = true`, back-to-front ordering isn't
  guaranteed, so soft-alpha edges between overlapping patches can composite
  imperfectly; the `alpha_cutoff` discard keeps this from being visible in
  practice (hard coverage instead of translucency). Order-independent
  transparency is out of scope for v1.
- **Culling:** render **front-face only** — a patch is drawn only from the side
  its outward normal faces. This is a facing test in the vertex shader, not
  hardware winding culling (the pipeline keeps `cull_mode: None`): the
  reversed-Z, −Z-forward viewport camera has no other culled geometry to anchor
  a winding convention to, so a per-instance geometric test is unambiguous. Each patch
  computes `outward = cross(u_halfvec, v_halfvec)` (a positive multiple of the
  normal — no normalize needed) and collapses its quad to a clipped vertex when
  `dot(outward, camera_pos − center) ≤ 0`. A point at infinity is never culled
  and never back-facing (its normal faces every observer). The surfel of a
  selected, hovered or called-out point is not culled either: the test marks it
  back-facing, a flat `back_facing` output rather than `@builtin(front_facing)`,
  which would depend on a winding the pipeline has no convention for, and the
  fragment stage draws its outline alone (see
  [Picking, hover, selection](#picking-hover-selection)). The camera world
  position is supplied in `PatchUniforms.camera_pos`. Dimming/tinting back faces
  instead of hiding them is a possible later refinement.

---

## Texture atlas (mirror the thumbnail atlas)

All patch bitmaps share one resolution `R` (`patch_bitmap_resolution` in
`points3d/metadata.json`), so they pack naturally into a
**`texture_2d_array<f32>`** (`Rgba8UnormSrgb`), exactly like the camera-thumbnail
atlas (`scene_renderer/upload/thumbnails.rs`). Because `R` is small (typ. 16–64) and
the patch count `P` can exceed the array-layer limit (~2048), reuse the
thumbnail atlas's **page-grid packing** (multiple patches tiled per layer,
`atlas_layer` decodes to `(layer, cell)` — `upload/thumbnails.rs`), or a plain
one-patch-per-layer array when `P` is small.

Upload path (new `SceneRenderer::upload_patches` in `upload/patches.rs`, gated on the
frame arrays **and** the bitmaps being `Some`):

1. Return early unless both the `(u, v)` frame arrays and `patch_bitmaps_y_x_rgba`
   are present (a frame-only reconstruction renders nothing in v1 — flat-shaded
   fallback deferred). Walk the points and skip each whose `u` row is zero or
   whose bitmap row is all zero (points without a patch).
2. Fill the atlas a row of cells at a time: each present patch's `(R, R, 4)`
   tile is scattered into a band spanning the atlas, and each filled band goes
   up in one `write_texture`. Then push a `PatchInstance` per patch (center =
   `points[i].position`, `w = points[i].w`, `u/v` from the half-vec arrays,
   `atlas_layer`, `point_index = i`).

   **The band is what keeps the upload proportional to the pixels rather than
   to the patch count.** The bitmaps are tile-major and the atlas is grid-major,
   so one of the two has to scatter into the other. A `write_texture` per tile
   asks the driver to, and costs one call per patch; the call dominates a tile
   this small, so a 2 KiB patch tile cost about what a 64 KiB thumbnail did and
   an atlas was priced by how many tiles it held. Scattering into a band first
   makes one row of cells contiguous and its upload one call. A row of cells
   rather than a whole page, because a page is bounded only by the GPU's 2D
   texture limit while a band is `atlas_width` by `R`. See
   `upload/atlas.rs`.
3. Build the bind group (uniform + `texture_2d_array` + the node's
   `ReconUniforms`), mirroring `rebuild_frustum_bind_group`
   (`upload/frustums.rs`). There is no sampler: the fragment shader loads the
   texels it blends ([Fragment shader](#fragment-shader) step 2).

Called from `App::prepare_uploads` (`app.rs:224-388`) beside `upload_thumbnails`.

Each instance also has an entry in a liveness buffer, its point's mask word
([point-cloud-rendering.md](point-cloud-rendering.md) § "Per-Point Data"), which
is how an edit's deleted set reaches this pass. A deleted point's surfel is a
clipped vertex, and the surfel of a point the eraser brush has painted, or has
under its circle, is drawn in the brush's red or pale red in place of its texels,
as the point's splat is. A surfel whose point takes the highlight (`2`) is
outlined in the hover's cyan. Because the instances are compacted, a point's
slot is not its point index, so the bundle keeps the point-index-to-slot map the
mask write needs.

### The overlay's additions get a second atlas

A node draws its base's atlas and then, when its current version added a
patch-bearing point, a **second, small atlas** of its own, packed by the same
code over a shorter list. Two draws in one pass; nothing in the shader tells them
apart, because each `PatchResources` already carries its own grid dimensions in
its own uniform block.

**The frame writes a block per atlas it draws**, and the two read one list:
`ReconResources::patch_atlases` yields the base's atlas and then the additions',
and both the per-frame uniform write (`scene_renderer/uniforms.rs`) and the patch
pass (`scene_renderer/render.rs`) walk it. They have to agree, because a block
carries the view-projection as well as the grid: an atlas whose block is never
written reads it as zeros, and a zero `view_proj` takes every corner of every
surfel in that atlas to `vec4(0, 0, 0, 0)`. Such an atlas draws nothing at all
rather than drawing wrongly, so the failure looks like a point that has no patch
-- which is what a point committed from the bench is. That list is what
[scene_renderer/upload/tests.rs](../../crates/sfm-explorer/src/scene_renderer/upload/tests.rs)
asserts on, through the draw loop's own filter: a version that added a
patch-bearing point is two atlases with two uniform blocks, and neither is
covered by writing the other's.

**A rebuilt atlas is born with the version's deleted set already in it.** The
frame's mask write is a *difference* -- it walks the indexes that entered or
left the set since the last frame -- so it has nothing to say on a frame that
rebuilt the buffer it would have corrected. The additions' buffers are rebuilt
whenever the addition set moves, and an edit that **creates** a point moves that
set without moving the deleted set: an atlas built all-alive then goes on
drawing the surfel of an addition an earlier edit replaced, at the position that
point used to have, and clicking it does nothing, because the click path drops a
ref the version has deleted. So the liveness buffer is a function of the deleted
set where it is built. The base's atlas passes an empty set, which is not an
exception: a new base arrives with an empty overlay, and the point upload before
it clears the mask the frame compares against, so the version's own set is
written over the top on that same frame.

A second atlas rather than slots appended to the base's: the base's atlas is
exactly what a run of point edits shares, so appending to it would mean building
a new texture per edit and re-uploading every tile. An addition's instance
carries its **edited** index as `point_index`, so one deleted-mask write finds
either atlas's slot with the same lookup. A materialisation replaces both with
one. See [document-model.md](document-model.md), "Change detection by identity".

### The camera model proposal's preview

While a camera model proposal's preview is drawn on the node
([edits/switch-camera-model.md](edits/switch-camera-model.md) § "The
preview"), each surfel buffer has a **surfel preview buffer** beside it
([`upload/preview.rs`](../../crates/sfm-explorer/src/scene_renderer/upload/preview.rs)),
written by slot rather than by point, through `slot_of_point`, the way the
liveness buffer is: one `SurfelPreview` per slot, the target centre with the
flag in a `vec4<f32>` (the flags are the point preview buffer's) and the size
factor in an `f32`. The additions' atlas gets its own, through its own slot
map, keyed by the version's index past the base's rows.

The node's surfels are drawn with the patch pipeline's `vs_preview` variant,
which reads it in a fourth vertex slot. A moving surfel's centre is blended as
its point is, keeping its orientation, and its half-vectors are scaled by
`mix(1, size_factor, s)`; the factor is `patch_frame_factor` for the move,
measured from the switched value's camera centroid taken once, which is the
factor the retriangulation rescales the frame by, so the surfel keeps its
angular size and ends at the size Apply writes. A point at infinity keeps its
size. A surfel whose point loses its position stands where it is and takes
`mix(texel, FAILURE_COLOR, s)`, after the tint and before the eraser brush's
reds. The instance buffer is never written.

### Memory

The atlas is `P × R × R × 4` bytes. At `R = 32`, 100k patches ≈ 400 MB — real,
and larger than the point buffer. v1 uploads every present patch (and logs the
atlas size in MiB) and relies on the fact that patch-bearing reconstructions are
usually far smaller than raw point clouds. If the count exceeds what the GPU's
texture-array limits can hold across all atlas pages, the surplus is dropped
with a `log::warn` — only reachable at extreme counts.
[LOD / streaming / distance culling](#open-questions) is deferred but flagged.

---

## Measured patch surfaces

A point whose [patch surface](../formats/sfmr-file-format.md#patch-surface-optional-version-18)
is measured has more than a flat square: a height field over the square's
`R × R` texels, some of them excluded. Under the **Patches** point style
([scene-graph.md § Point style](scene-graph.md#point-style)) the viewer draws
such a patch as its surface. Under **Squares** it draws it as its square, as it
draws every patch. On a node with no measured patch surface the two styles draw
the same.

The surface is drawn by **ray marching**: for each patch a simple box is
rasterized, and its fragment stage follows the view ray through the patch's
height field in the patch's own coordinates, discards the fragments whose ray
misses, and writes the colour, depth and pick id of the hit. Tessellating each
patch into a displaced grid would draw the same picture, but the work goes
where the precedents for many small, separately oriented primitives put it:
surface splatting, molecular viewers' sphere and cylinder impostors and relief
mapping inside an extruded prism each rasterize a proxy and intersect per
pixel, writing depth. A patch is a small, shallow field, and a ray crosses
few of its cells.

### What is marched

`upload::patches::marched_surface` decides it per point when the atlas is
built, and records it in the instance (`PatchInstance::measured`,
`height_min`, `height_max`). A patch is marched when its point is finite, its
status is `measured`, and the patch surface's resolution is the bitmaps'
(which the format requires wherever a file stores both; an in-memory
reconstruction that breaks it is drawn flat rather than read past a row). Every
other patch is drawn as its square under both styles:

- **An unmeasured patch** is the flat square by definition.
- **A point at infinity** has only `0` and excluded codes, and its bitmap's
  alpha already leaves its excluded texels out of the square
  ([formats/sfmr-file-format.md § `points3d/patch_bitmaps_y_x_rgba`](../formats/sfmr-file-format.md#points3dpatch_bitmaps_y_x_rgbanrr4uint8zst-optional)).

The **height atlas** holds the marched patches' codes: an `R8Sint` texture
array on the colour atlas's grid, cell for cell, filled a row of cells at a
time as the colour atlas is (`upload/atlas.rs`), bound at binding 2 beside it.
A cell of a patch that is not marched holds zeros, which nothing reads; with
no marched patch the texture is a single texel. Each marched patch's codes go
in with every texel whose bitmap colour has alpha `0` stored as excluded: the
bitmap carries no colour there, so the march passes through it as it passes
through an excluded texel, and folding that into the codes costs the shader
no second atlas read per cell. `height_min` and `height_max` are the lowest and
highest height of the texels left included, in half-extents; a patch with
none left is marched and draws nothing, as the format says of a patch whose
every texel is excluded.

The atlas is kept across a new base only while the patch surface column is
the same, by pointer, as the bitmap column is (`repack_patches`); an edit that
resamples a measured patch hands over a new column, and both atlases are built
again.

### The box

`vs_surface` (and `vs_surface_preview` on the node a camera model proposal's
preview is on, which moves the frame as the surfel's preview moves it) builds
each patch's box from the **box corner buffer** (`gpu_types::BOX_CORNERS`):
36 vertices, six faces of two triangles, for the first draw, and the same 36
marked as the Track Table filter's dimmed draw, as the splat corner buffer
marks its corners. The patch frame is `u`, `v` and `n`, the unit normal scaled
to the half-extent `√|u × v|`, so a point at patch coordinates `(s, t, h)` is
`centre + s u + t v + h n`. The box is `s, t ∈ [−1, 1]` and
`h ∈ [height_min − 10⁻³, height_max + 10⁻³]`; the padding gives a patch whose
included texels share one height a segment for the ray to find it in.

- **The faces drawn.** The camera is taken into patch coordinates (the rows of
  the inverse of `[u v n]`). A face is drawn when the camera is outside the box
  on its side, so the faces drawn cover the box's silhouette exactly once and
  each of their fragments is where its ray enters the box.
- **The camera inside.** Within four near distances of the box along each of
  its axes, the camera counts as inside it: a face that close could cross the
  near plane and lose the fragments behind the cut. Face 0 is then a quad
  facing the camera just past the near plane (`1.001` near distances away, 16
  times that across, enough to fill any view), with the view's axes read off
  `view_proj`, and the other faces are not drawn. Every ray from the camera is
  rasterized once on the quad and starts its march there.
- **From below.** The box is drawn whatever side of the surface the camera is
  on. A camera below `height_min` sees the surface's underside, which the
  march does not draw, but a ray from there can pass up through the underside
  and then meet a part that rises more steeply than the ray, from above; that
  part faces the camera and is drawn.
- A deleted point, a point the Track Table filter leaves out of this draw, and
  every box of a node in Squares (`ReconUniforms::patch_surfaces` is 0) are
  clipped vertices too. The patch surface draw also skips a node whose style is
  not Patches on the CPU (`render::PatchPipelines::Surfaces`).

The rasterized point is passed to the fragment stage in patch coordinates and
in clip space, and the camera in both, flat. Both are affine in world
position, so perspective-correct interpolation gives each fragment its own
exactly.

### The march

`fs_surface` follows the ray `o + σ d`, with `o` the rasterized point and `d`
from the camera to it, so `σ = 0` at the fragment and `−1` at the camera. It is
clipped to the box, and starts no nearer than `σ = 0`.

- **The surface** is the format's default reading of the field
  ([formats/sfmr-file-format.md § Between texel centres](../formats/sfmr-file-format.md#between-texel-centres)),
  as `PatchSurfaceHeights::height_at` in the core reads it: bilinear in
  `(s, t)` between the texel centres, an excluded corner's weight dropped and
  the rest renormalised, clamped to the outermost centres over the half texel
  between them and the square's edge, and on the surface only where the texel
  nearest the point is included.
- **The cell walk.** In grid coordinates `g = ((s + 1) R/2 − 1/2,
  (1 − t) R/2 − 1/2)` texel `(y, x)` has its centre at `(x, y)`, and a **cell**
  is the square between four texel centres. Cells `−1` and `R − 1` are the
  outer half texels, where the clamped corners make the surface constant
  across. The ray visits the cells it crosses in order, a 2D DDA, at most
  `2 (R + 1)` of them, so no cell is stepped over however steeply or shallowly
  the ray crosses the patch.
- **The cubic in a cell.** Along the ray inside a cell the fractions `fx`, `fy`
  and the ray's height `z` are linear in `σ`. The surface's height is `N / W`,
  `N` the included corners' heights weighted by their bilinear weights and `W`
  those weights, each weight a product of two linear factors and so quadratic
  in `σ`. The ray meets the surface where `N − z W = 0`, a cubic, whose sign is
  that of the surface's height less the ray's wherever `W > 0`. A **hit** is
  the first place it rises through zero: the ray passing from above the
  surface to below it.
- **Excluded corners.** Where a cell has an excluded corner it is cut at
  `fx = 1/2` and `fy = 1/2` into the squares of its four texels, and a root
  counts only in an included texel's square, where `W ≥ 1/4`. A ray crossing an
  excluded texel's square finds nothing there and goes on. With all four
  corners included `W = 1` across the cell, it is one piece, and `N − z` is
  a quadratic (`first_rise_quadratic`), solved in closed form. Most cells take
  this path, which costs a square root where the cubic's costs a bisection.
- **Finding the root.** The quadratic's roots are taken in the order that
  avoids cancellation, and the first one in the cell at which it is rising is
  the hit. A cubic piece is cut at its turning points, so every stretch is
  monotone, and the first stretch that starts below zero and ends at or above
  it is bisected 20 times, exact to `2⁻²⁰` of a stretch. Neither has a step
  size to choose or a thin feature a fixed step could miss.
- **From below.** A ray that starts under the surface never rises through zero
  until it has been above it, so the underside is not drawn; a ray that passes
  up through the underside, or out from under an overhang, and then meets the
  surface from above draws that hit.

The march has one CPU copy, in `f32` like the shader,
`march_patch_surface` in `sfmtool-core`
([core/reconstruction/patch-surface.md § Marching a ray through the surface](../core/reconstruction/patch-surface.md#marching-a-ray-through-the-surface)),
which `sfm render-patches` draws measured patches with.
`pipelines/patch/march_tests.rs` pins the shader's lines that copy follows,
and core checks the copy against `PatchSurfaceHeights` walked in steps of
`10⁻⁴` along hundreds of rays over random fields, with and without excluded
texels: the two agree on which rays hit, and on where to within a step. The
noop device runs no shader, so that is the check of the march itself.

### The hit

- **Colour.** The bitmap at the hit's place in the square, read by
  `patch_texel` as a surfel reads it, multiplied by the patch's
  [View Direction](#view-direction) gain, tinted, taken to the failure colour by
  the proposal's preview and replaced by the eraser brush's reds as a surfel's
  is. The edge cutoff discards a hit whose texel's alpha is below it, as it
  discards a surfel's fragment; the patch opacity and the filter's dim alpha
  apply as they do to a surfel.
- **Depth.** Clip space is affine in world position and the camera sits at
  `σ = −1`, so the hit's clip position is `clip_frag + σ (clip_frag −
  clip_cam)`. Its depth `z / w` is written as `@builtin(frag_depth)`, so
  patches occlude each other and every other piece of geometry where their
  surfaces are, and the linear depth target takes `−w`, as a surfel's does.
- **Pick id.** `PICK_TAG_POINT | point_index`, so a click on the surface picks
  its point, and Alt+click finds the surface's depth.

### Early depth rejection

A fragment stage that writes depth runs for every fragment rasterized, unless
it declares which way it moves the depth: the march would otherwise run for
every box fragment behind nearer geometry. The march never writes a depth
nearer than its fragment's, since it starts at `σ = 0` and moves away from the
camera, and under reversed-Z with the `Greater` test a farther point has a
smaller depth. So `fs_surface` declares `@early_depth_test(less_equal)`: a
fragment whose box face already fails the test fails at its hit too, and the
test may run before the shader. wgpu 30 offers the declaration only on Vulkan
and GLES (`wgpu::Features::SHADER_EARLY_DEPTH_TEST`), which is why the viewer
prefers Vulkan on Windows
([architecture.md § Platform Considerations](architecture.md#platform-specific-details)).
`pipelines::patch::surface_shader_source` adds the declaration where the device
has the feature and leaves it out where it does not (DirectX 12, Metal), where
the picture is the same and the march runs for every box fragment.

The march is the costly part of drawing patches: every box fragment that
passes the depth test runs it, so a view crowded with large, overlapping
measured patches costs far more in Patches than in Squares, which draws the
same patches flat.

### Outline, picking and the rest

- **Outline.** A highlighted measured patch keeps its surfel for its outline
  alone: the surfel pass draws the band along its square's edge, at the
  square's depth, and discards every other fragment of it
  (`VertexOutput::marched`), and the hidden-outline pass draws the band where
  the scene hides it, as for any surfel. The surface itself is drawn in its
  own colours.
- **Picking, hover and selection** go through the point, as for a surfel.
- **Anti-aliasing.** The G-buffer has one sample per pixel, so the surface's
  silhouette and the edges of its excluded texels are hard, as a surfel's
  edges and holes are.


---

## UI controls

Whether a node's points are drawn as patches is its **point style**, the
Dots/Squares/Patches selector under the Scene panel's Points row
([scene-graph.md](scene-graph.md#point-style)): under Squares and Patches the
patch pass draws each point that has a surfel, and the point pass leaves out
that point's splat, so each point is drawn once, as its patch or as its dot.
Patches draws a measured patch surface by the march and Squares as its square
([Measured patch surfaces](#measured-patch-surfaces)). A node opened from a
file that carries a patch frame **and** bitmaps starts in Patches. There
is no patches toggle; the HUD's and the node's Points switches govern patches
as they govern dots.

A **Patches** section on the [viewport HUD](viewport-hud.md#sections)
(`state.rs` + `viewer_3d/hud.rs`) holds the controls below. The whole section
is *hidden* while no node draws patches.

| Control | Default | Effect |
|---------|---------|--------|
| **Patch opacity** (slider 0–1) | 1.0 | global multiply on patch color alpha; at 0 the patch pass is skipped and the points that have a patch are drawn as dots |
| **Patch size** (`patch_size_log2`, −3…+3) | 0 | scale factor on `u/v` half-vecs, mirroring `point_size_log2`; lets you shrink surfels to see between them or grow them to close the surface |
| **Edge cutoff** (slider 0–1) | 0.0 | `alpha_cutoff` for the coverage discard of the texels that carry colour (0 = every such texel drawn opaque); a texel with alpha `0` is never drawn |
| **Colour Correction** (checkbox, `patch_colour_correction`) | off | draws each patch that is the render of one calibrated photograph in the reconstruction's common colour space ([Colour Correction](#colour-correction)) |
| **View Direction** (checkbox, `patch_view_direction`) | off | draws each patch at the brightness its point's view-direction term gives for the direction the 3D camera sees it from ([View Direction](#view-direction)) |

A shrunk surfel, or one the edge cutoff carves, leaves no dot behind it: the
point is drawn as its patch, and what the patch does not cover shows what is
behind it.

---

## Colour Correction

A stored patch bitmap is a render of the point's reference photograph in that
photograph's own colours, so neighbouring patches whose reference photographs
were exposed differently are drawn as a patchwork of brightness and colour. A
reconstruction's colour model
([`../core/reconstruction/colour-model.md`](../core/reconstruction/colour-model.md))
holds one colour record per photograph, which puts the photographs in one
common colour space. The Patches section's **Colour Correction** box draws
the patches through it. It is the 3D view's counterpart of Track View's box of
the same name ([track-view.md](track-view.md#colour-correction)), which draws a
track's rows in its reference photograph's colours.

**The control.** A check box in the HUD's Patches section, after the sliders,
drawn and recorded as the HUD's other display check boxes are: one entry of
`viewer_3d::display::Field` (`PatchColourCorrection`), stored in
`AppState::patch_colour_correction`, its change recorded as `Colour
Correction on` or `off` under `Display`, kept for the session and not saved
([viewport-hud.md](viewport-hud.md#state-ownership)), and read and written
over MCP as `patch_colour_correction`
([mcp-server.md](mcp-server.md#get_viewer_3d_display--set_viewer_3d_display)).
It is **off by default**, as Track View's box is, since it changes how every
patch looks. It is hidden with the section while no node draws patches, as
the sliders are. Where no image of a reconstruction is calibrated it stays
enabled and draws that reconstruction's patches as stored, as the HUD's other
check boxes stay enabled where they have nothing to draw, such as *Points at
∞* in a reconstruction with no point at infinity; its hover text says so.
Its hover text reads: "Draw each patch in the reconstruction's common colour
space, through its colour model: as the patch's own camera would have stored
it at the common exposure and colour balance, with its photograph's vignetting
taken out, so patches from photographs exposed differently match. A patch
whose photograph is not calibrated, or whose bitmap is not the render of one
photograph, is drawn as stored, and so is every patch while no image is
calibrated. A value brighter than white is drawn white. Only the drawing
changes."

**What it draws.** With the box ticked, each patch whose bitmap is the render
of one calibrated photograph is drawn as its own camera would have stored it
at the common exposure and colour balance, with the photograph's vignetting
taken out. Per texel that carries colour (alpha above `0`), on its three
channels together, with `S_rgb` the stored colour, `p` the reference
observation's keypoint, `record` the reference photograph's colour record
(`ColourModel::photograph_record` at its camera's width and height) and
`curve` the response of the same photograph's camera:

```text
stored = curve.encode(record.to_common_linear(S_rgb, p))
level  = clamp(round(stored), 0, 255)            per channel
```

`to_common_linear` decodes the texel through the camera's response and divides
it by the photograph's gain at `p`: its exposure offset, its channel offsets
and its camera's vignetting at `p`'s radius. `encode` stores the result through
the same camera's response (`ResponseCurve::encode`). The alpha is kept, and a
texel without colour is drawn as stored. A value the correction lifts past
white is drawn white, as Track View draws it, and nothing marks a clamped
patch.

**Why out through the patch's own camera's response.** Encoding through the
camera the patch was stored by, rather than through the plain sRGB curve,
keeps a patch whose record is the identity (exposure and channel offsets of
zero and no vignetting) byte for byte as stored, since the decode and the
encode through one curve cancel, and keeps the camera's highlights where it
stored them: a camera whose response compresses its highlights, read through
its own curve into the common space and written out through the sRGB curve,
would have every bright texel pushed toward white. So patches whose reference
photographs share a camera are drawn in one space, and patches of two cameras
with different responses are each drawn as its own camera would store the
same light. A camera's response differs from the sRGB curve only above stored
level 128 ([the response](../core/reconstruction/colour-model.md#the-response)),
so on a rig such as `kerry_park`'s two fisheye cameras, a surface the two
cameras both see is drawn at the common exposure and balance in each camera's
patches, and where their responses differ its highlights still differ by the
difference between the two curves.

**Where the vignetting is taken.** A stored bitmap does not carry the
photograph positions its texels were sampled at, and the upload has none at
hand: rebuilding them needs the patch's warp through its reference view
(`view_tile_sample_positions`), per patch. So the whole patch takes the
vignetting at its reference observation's keypoint, the photograph position of
its centre. A texel's gain then differs from the one at its own position by the
vignetting curve's slope times the difference in normalised radius. For a
patch that spans 2% of the centre-to-corner distance on a curve that falls one
stop from centre to corner as `r²`, that is at most 0.02 stops, 1.4% of the
light, under one stored level at mid-grey; a larger patch near the corner of a
strongly vignetted camera differs by proportionally more. On the curves a
calibration fits to `kerry_park`'s two 480-pixel fisheye cameras, which rise
and fall within the covered radius, a texel 0.03 of the centre-to-corner
distance (about 10 pixels) from the keypoint differs by up to 0.09 stops, and
one 0.06 away by up to 0.14 stops, about 10% of the light. That difference is
the vignetting across the patch, which the stored bitmap holds as well: the
correction takes out its value at the keypoint and leaves its variation
across the patch as stored.

**Which patches are drawn as stored**, each for its reason:

- **A patch whose bitmap is not the render of one photograph**: a point whose
  reference observation is `-1`, a mean of the views an older file stores or
  the render of an observation an edit has since removed, or a point set with
  no reference column. Which patch is the render of one photograph is decided
  by the point's reference observation (`PointSet::reference_observations`),
  the column Track View reads its reference from
  (`crate::bench::reference_in_use`), so the two views agree. A column the
  viewer rendered for display has the observation that render picked, and is
  corrected through it.
- **A patch whose reference observation has no keypoint**, since there is no
  position to take the vignetting at.
- **A patch whose reference photograph is not calibrated**, which has no
  colour record
  ([`../drafts/image-photometric-model.md`](../drafts/image-photometric-model.md#images-that-are-not-calibrated)).
  It is not drawn in another photograph's colours instead.
- **Every patch of a reconstruction with no calibrated image**, which is the
  rule above for each.
- **A point drawn without a bitmap**, as a dot: its colour is the point's
  stored colour, a property of the point and not of a photograph. Whatever
  wrote the point chose it, a solve or, for a point a bench commit or a fit
  writes, the bitmap's centre texel at that moment, and nothing reads it back
  from a photograph when it is drawn, so the box leaves it as stored.

Only the drawing changes: no stored bitmap, reading or file is modified, Track
View's header patch and the Track Table's patches stay as stored, and toggling
the box pushes no version.

**Where the correction runs.** On the CPU, as the atlas's tiles are written,
through the core functions themselves (`PhotographColourRecord::to_common_linear`
and `ResponseCurve::encode`), so each texel is exactly what they give; a
shader would have to reproduce the response curve's inverse, which is read
from a table of 256 levels. A record is made once per photograph and a curve
once per camera, and the tiles of one row of atlas cells are corrected in
parallel before the row is uploaded
([`upload/patch_colour.rs`](../../crates/sfm-explorer/src/scene_renderer/upload/patch_colour.rs)).
It runs where the atlas upload runs, in the frame's uploads on the UI thread,
under the `patch colour` phase of the frame's Action Log entry. A toggle or a
change of model writes the atlas's tiles again in place, into the texture the
node holds, keeping its grid, instances and liveness. Measured in a release
build on the headless device, so without the driver's copy into the texture,
on the demo scene with a colour model with a response: ticking the box costs
about 11 ms for 1,200 patches at 16 texels a side and 21 ms at 32, a
calibration landing on a ticked box about the same, and clearing it, which
writes the stored bytes, 2 to 3 ms. At 100,000 patches ticking it costs
0.3 s at 16 texels a side and 1.0 s at 32, about twice the atlas's own
upload (0.13 s and 0.47 s), and clearing it about the upload. A frame on which
nothing changed compares one model with another and writes nothing.

**Staying current.** Each atlas keeps what it was written through
(`PatchResources::coloured_through`): a copy of the colour model, one record
per image and one curve and one response per camera, and per slot the
reference photograph, its camera and size and the keypoint, or nothing for an
atlas written as stored. It is compared by value, as Track View's mapped tiles
keep theirs, not by an address or a version:

- **Every frame**, after the node's uploads and before anything is drawn,
  `SceneRenderer::follow_patch_colour` compares the model each atlas holds,
  the base's and the additions', with the one the box asks for: none while
  the box is clear or no image is calibrated, else the node's colour model.
  Where they differ it writes the atlas again. That is a tick or a clear of
  the box, and a model that changed with no new upload. The comparison is
  linear in the image count, and nothing at all while the box is clear and
  the atlas holds nothing.
- **A new base** (a calibration, a drop of the model, an undo or a redo, and
  any bulk edit) is uploaded through the model it holds. Where the upload
  keeps the atlas, because the bitmaps and the packing are the same, it
  compares the whole of what the atlas was written through, the model and
  each slot's photograph and keypoint, and writes the tiles again where any
  differs, so a change of a point's reference, or of the keypoint it is
  anchored on, is drawn on the frame it lands.
- **The overlay's additions** are written through the model when their atlas
  is built, and followed by the per-frame comparison as the base's are.
- **A switch between reconstructions** needs nothing: each node's atlases keep
  their own.

So a tick of the box, a calibration, a drop, an undo or a redo is drawn on the
frame it lands, with no frame of the old colours.

---

## View Direction

A reconstruction's colour model holds, for each point it could fit one to, a
**view-direction term**: how many stops brighter or darker the point's patch is
from one direction than from another
([core/reconstruction/colour-model.md § The view-direction terms](../core/reconstruction/colour-model.md#the-view-direction-terms)).
The Patches section's **View Direction** box draws each patch at the brightness
its term gives for the 3D camera's own position, so the patches brighten and
darken as the view moves. It needs only the stored coefficients and the
cameras' positions, and no photograph.

**The control.** A check box after *Colour Correction*, one entry of
`viewer_3d::display::Field` (`PatchViewDirection`), stored in
`AppState::patch_view_direction`, its change recorded as `View Direction on` or
`off` under `Display`, kept for the session and not saved
([viewport-hud.md](viewport-hud.md#state-ownership)), and read and written over
MCP as `patch_view_direction`
([mcp-server.md](mcp-server.md#get_viewer_3d_display--set_viewer_3d_display)).
It is **off when the viewer starts**: it draws a prediction in place of the
stored colours, and with it on two screenshots from different positions differ
in brightness as well as in viewpoint. It is hidden with the section while no
node draws patches. Where no point has a term it stays enabled and changes
nothing, as *Colour Correction* does with no calibrated image, and its hover
text says so. The two boxes are independent: with both ticked the gain
multiplies the corrected texel.

**What it draws.** The light of every texel of a patch is multiplied by one
gain, the same for the three channels:

```text
d_eye = unit direction from the patch centre to the 3D camera's eye
gain  = 2^( clamp(b · d_eye, lo, hi) − b · d_ref )
```

`b · d` is the term as
[the format defines it](../formats/sfmr-file-format.md#the-view-direction-term),
`b_u d_u + b_v d_v + b_n d_n` in stops, with the direction taken along the
patch's unit `u`, unit `v` and outward normal. `b · d_ref` is its value at the
reference observation's direction, and `lo` and `hi` are its smallest and
largest over the point's views of calibrated images and the reference
observation (`view_direction_term_bounds`). The gain applies to both ways a
patch is drawn, the surfel (`fs_main`) and the marched surface (`fs_surface`),
and both take the direction from the patch centre and not from the texel. It
multiplies the texel before the node's tint and the patch opacity, and a channel
it takes past white is drawn white, as *Colour Correction* draws it. The
outline, the eraser brush's reds, the depth and the pick id do not change. Only
the drawing changes: no stored bitmap, reading or file is modified.

- **The gain is 1 at the reference photograph's direction.** The stored bitmap
  is the render of the reference observation with no view-direction term
  applied, so it already holds the brightness seen from there. *Colour
  Correction* takes out the photograph's exposure, colour balance and
  vignetting and not the direction, so the zero is the same with it on. The
  reference photograph need not be calibrated, since its exposure multiplies
  every texel of the bitmap alike. `b · d_ref`, like the values at the other
  views, is read by the calibration's rule, from the patch slid onto the
  observation's keypoint, while `d_eye` is from the patch centre itself. So with
  the eye at the reference camera's centre the exponent differs from 0 by at
  most the size of the term times the angle, in radians, between the keypoint
  and the projected centre: 0.001 stops for a term of one stop and a keypoint
  one pixel off at a focal length of 1000 pixels.
- **The term is held within its values over the point's views.** `b · d` is
  linear in a unit direction, so without the clamp the exponent could reach
  twice the term's size at a direction no photograph was taken from, several
  stops for the largest terms, and the term says nothing of such directions.
  The clamp is read from each point's data and has no constant to choose. It
  limits the brightness and not the direction: a direction far from every view
  can still give a value inside the range, which nothing has checked.
- **Behind the patch.** A surfel shows no texels from behind. A marched surface
  is drawn from every side, since a steep part of it can face an eye that is
  behind the square, and the same formula and clamp hold there. An eye exactly
  at the patch centre takes the normal as its direction.
- **The projection.** The 3D camera has a perspective projection and no
  orthographic one, so the direction is always the one to the eye, and a change
  of the field of view changes no gain. Looking through a calibrated
  photograph's camera, each patch with a term that the photograph observes has
  the brightness the term predicts for the photograph's direction.

**Patches whose gain is 1** from every direction, and which are drawn exactly as
with the box clear:

- one whose point has no term, which includes every point at infinity;
- one whose reference observation is `-1` or whose reference observation's image
  has no pose, since there is no `d_ref`; *Colour Correction* leaves the first
  as stored too;
- one whose term takes a single value over those views, such as a point with
  one, since `lo` and `hi` are then both `b · d_ref`.

A point drawn as a dot keeps its stored colour, which does not record the
direction it was seen from, so there is no `d_ref` to measure from.

**Where the gain is computed.** `upload::patch_view_direction::instance_terms`
gives each instance the coefficients, `b · d_ref`, `lo` and `hi`, six `f32`, all
zero where the gain is 1. They depend on the reconstruction and not on the 3D
camera, so they are computed where the instances are built: once for each new
base, over the observations of the points that have a term, in parallel, and
for the overlay's additions when their atlas is built. A node with no term
computes nothing. The instances hold them whether or not the box is ticked, so
ticking it and moving the 3D camera write only the uniform blocks that every
frame writes. The one per-frame input is a flag in
`PatchUniforms` (`view_direction`). The vertex stage computes the gain
(`view_direction_gain` in `patch.wgsl`) after the node's transform and passes it
flat to the fragment stage; with the flag clear it is exactly 1. A calibration,
a drop of the model and any other bulk edit give the node a new base, which
rewrites its instances and keeps its atlas
([document-model.md § Change detection by identity](document-model.md#change-detection-by-identity)),
so a changed term costs one instance buffer and no texel. While a camera model
proposal's preview moves a patch, `d_eye` is from the centre as drawn, and the
values at the point's views stay those of the stored position.

The noop device runs no shader, so
[pipelines/patch/view_direction_tests.rs](../../crates/sfm-explorer/src/scene_renderer/pipelines/patch/view_direction_tests.rs)
pins the lines of `view_direction_gain` and `lit_texel`, mirrors them on the CPU
and checks the mirror against gains worked out by hand;
[upload/tests/patch_view_direction.rs](../../crates/sfm-explorer/src/scene_renderer/upload/tests/patch_view_direction.rs)
checks what the instances hold.

### Linear light and stored levels

The stored bitmap holds the reference photograph's own 8-bit levels, as its
camera encoded them. The atlas is an `Rgba8UnormSrgb` texture, so a read applies
the plain sRGB decode, the shader multiplies the result by the gain, and the
`Rgba8UnormSrgb` colour target applies the sRGB encode. With *Colour Correction*
on, the tiles are encoded again through the patch's own camera's response, so
they are still levels as that camera stores them.

So the shader's value is `E · w_k(m)`: the light `E` the camera recorded times
its [response](../core/reconstruction/colour-model.md#the-response) at the
pixel's brightest level `m`. `w_k` is 1 at and below level 128, and at every
level for a camera with no calibrated response. The displayed light changes by
exactly the gain. For a camera with no calibrated response, and wherever the
texel's level is at most 128 both before and after, the result is also what the
camera would have stored for light changed by the gain. Elsewhere it differs
from that by the change of `log2 w_k = b_k q²` between the two levels. (`b_k` is
the camera's response coefficient, not the point's term.) That difference is
never more than `|log2 w_k|` at the covered level and, for a `b_k` below zero,
always less than the gain. At the worst level, for the responses a calibration
fits on copies of two ground truths, which hold none as checked in
([colour-model.md § The held-out leftover](../core/reconstruction/colour-model.md#the-held-out-leftover)):

| Camera | `b_k`, covered level | Gain ±0.3 stops | Gain ±1 stop | Limit for any gain |
|---|---|---|---|---|
| `dino_dog_toy` | −1.788, 236 | 0.19 stops | 0.59 stops | 1.29 stops |
| `kerry_park` second, camera 0 | −4.488, 227 | 0.24 stops | 0.77 stops | 2.73 stops |

With these cameras the shader changes a highlight by more than the camera would
have. The worst case for one stop darker on `kerry_park` is a texel at level
227: the camera would store 212 and the shader shows 167. For 0.3 stops darker
it would store 223 and the shader shows 207. The viewer accepts this difference
and stores the patches as photographed;
[drafts/colour-model-view.md § Linear light](../drafts/colour-model-view.md#linear-light)
says what would remove it.

---

## What gets drawn, by what the reconstruction carries

Patches are drawn only when the reconstruction has **both** the per-point frame
and `patch_bitmaps_y_x_rgba`. That is the textured case specified above, and it
is the only one the renderer handles: `upload_patches` returns early when the
bitmaps are absent, so such a node marks no point as having a surfel and draws
every point as a dot whatever its style, it opens in the Dots style, and its
Points row has no point style selector under it.

So a **frame-only** reconstruction — which is what `sfm xform
--to-embedded-patches` produces before any bitmap render — shows no patches,
exactly like a `sift_files` reconstruction that has no frames either. Drawing
those patches flat-shaded, so their orientation is legible without a texture, is
proposed in
[`../drafts/patch-rendering-flat-shaded-amendment.md`](../drafts/patch-rendering-flat-shaded-amendment.md).

---

## Points at infinity

Handled by the `w`-branch already threaded through the point renderer and the
`OrientedPatch` corner math (`corner_homogeneous`). An infinity patch is a
tangent-sphere quad around the point's direction: transform corners with `w = 0`
(rotation only), bias depth like infinity splats, write `0.0` linear depth (EDL
passthrough). It renders at a fixed angular size and holds position under camera
translation — the same no-parallax guarantee as the infinity point splats and
the background image mesh. No special data handling: `points[i].w` already flags
these rows and `recon.patches` re-marks them on load.

The "Points at ∞" toggle covers these surfels as well as the splats. `patch.wgsl`
reads the same per-node `ReconUniforms::show_infinity` that `points.wgsl` does
and, when it is 0, collapses a `w = 0` surfel to a clipped vertex, so the
surfel neither draws nor writes its point's pick id. Finite surfels are
unaffected.

---

## Picking, hover, selection

Because patches write `PICK_TAG_POINT | point_index`, the existing pick pipeline
(`app.rs::process_pick_readback`) resolves a patch click to its 3D point with **no
new code** — selection highlight, cross-panel hover, and Track View all work through the point they already key on.

The surfel shows its point's highlight itself, as an **outline**: a band
2.5 panel points wide just inside the quad's edge, in the selection's yellow
for the selected point, else the hover's cyan for the hovered point or a point
the viewport calls out (mask word `2`). That is the precedence and the colours
the point's splat takes (`SELECTED_COLOR`, `HOVERED_COLOR` in `common.wgsl`),
and the eraser brush's reds come before it as they do there. The point has no
dot while it is highlighted, so it is still drawn once
([scene-graph.md](scene-graph.md#point-style)). The shader reads the two
indexes from `PatchUniforms::selected_point_index` and `hovered_point_index`
and the call-out from the mask word.

- **Width.** 2.5 points (`OUTLINE_WIDTH_POINTS`) is the stroke the bench
  draws the patch being edited with (twice `BENCH_LINE_HALF_WIDTH`, also in
  points), so the two read as the same kind of mark at any window scale. The
  shader turns it into pixels with `PatchUniforms::pixels_per_point`, the
  frame's pixels per point, which the bench pass's camera block carries too.
  It is constant on screen because it is measured with screen-space
  derivatives, and the band lies inside the quad, so the vertex stage does not
  grow it. A surfel under about 5 points across is all band, a solid square in
  the highlight colour, so a far-away highlighted point still reads.
- **Edge cutoff.** The band is exempt from the coverage discard, so the
  outline traces the whole square at any edge cutoff, while the texels inside
  it are carved as usual.
- **Back faces.** A highlighted surfel is exempt from the front-face cull, so
  a point selected from behind its patch still shows where it is. Seen from
  behind it draws the band alone: the vertex stage marks it back-facing by the
  cull's own sign test, and the fragment stage discards every texel inside the
  band, so the outline reads as the patch's back rather than as its picture.
- **Opacity.** The band is drawn opaque, whatever `patch_opacity` and the
  Track Table filter's dim alpha, and the texels inside it keep both. At
  opacity 0 the node draws dots, and the dot takes the highlight colour.
- **Depth and picking.** The band writes depth and the point's pick id like the
  rest of the surfel, so a click on the outline picks the point, and where
  other geometry is in front of it the depth test hides it there.
- **Hidden outline.** Where the scene hides a highlighted surfel's band, the
  band is drawn again over it, at `BEHIND_OPACITY` (0.45, `common.wgsl`), so a
  highlighted point behind other geometry can still be found; see
  [The hidden outline](#the-hidden-outline).
- A point at infinity is outlined the same way: its surfel is never culled or
  back-facing, and the derivatives measure the band on its quad as on any
  other.

### The hidden outline

A second pass draws the part of each highlighted surfel's band that the scene
hides, after the EDL pass and onto its output, as the target indicator and
the overlay ribbon store's pass, which draws the track rays and the bench
figure, are drawn ([architecture.md](architecture.md#pass-order) § "Pass
Order"). It runs before those, so they stay on top of it. It is recorded only in a
frame where a drawn surfel is highlighted
(`SceneRenderer::has_outlined_surfel`, read when the frame writes its uniforms).

- **Geometry.** The pass draws the same instance buffers with the same bind
  group and the same two draws as the patch pass, through a second pair of
  entry points in `patch.wgsl`: `vs_hidden_outline` (and
  `vs_hidden_outline_preview` on the node a camera model proposal's preview is
  on) collapses every surfel that is not outlined and places the rest with the
  surfel's own placement, and `fs_hidden_outline` keeps the band and discards
  the rest. So an outline is drawn here exactly where its surfel is: moved by
  the preview, under the node's visibility, solo and Points eye, the point
  style, the deleted mask, the Track Table filter's hide, the points at
  infinity toggle, and at opacity 0 not at all, since the node then draws dots.
- **Only where hidden.** The pass attaches the scene's hardware depth
  read-only, and the pipelines test it `Less`
  (`HIDDEN_OUTLINE_DEPTH_STATE`), the strict reverse of the patch pass's
  `Greater` under reversed-Z: a fragment passes only where something nearer
  was drawn. Where the band is the nearest thing it lands on the depth its own
  surfel wrote and fails, so the part the patch pass already drew opaque is not
  drawn twice. The position output is `@invariant`, so both pipelines compute
  the same depth for a fragment. A highlighted surfel at infinity sits behind
  every finite thing, so its band is drawn wherever finite geometry covers it.
- **Colour and opacity.** The band's colours and precedence (`outline_color`),
  at `BEHIND_OPACITY` in straight alpha, the opacity the bench figure
  is drawn through the scene with. The bench figure fades further with depth
  behind the scene, over four of its half-lengths, down to a floor of 0.15;
  the outline does not. A surfel's half-length is about the spacing of the
  points, so nearly every hidden outline would sit at that floor, and the
  outline is there to say where a highlighted point is however deep it lies.
- **Nothing else changes.** The pass writes only the EDL output: no linear
  depth, so the EDL shading is the same, no pick id, so a click on the faded
  outline picks what is in front of it, and no depth.

---

## Open questions

- **EDL on patches.** v1 writes negated linear depth (no EDL) for a clean
  textured look. The alternative — write real positive linear depth so EDL edge-darkens
  patch boundaries — could improve solidity/depth reading of a dense surfel
  field but may fight the texture. Prototype both; the choice may become a
  toggle.
- **Back-face dimming.** Back faces are **culled** in v1 (front-face only — see
  [Blending and face culling](#blending-and-face-culling)). An alternative is to
  dim/tint them rather than hide them; deferred.
- **Transparency order.** Depth-write + alpha-cutoff avoids the problem for hard
  edges. If soft edges matter, weighted-OIT or depth-peeling is a later add.
- **LOD / memory.** `P × R × R × 4` atlas can dominate GPU memory. Distance-based
  culling, a mip'd/downsampled atlas for far patches, or streaming the atlas are
  all deferred; v1 uploads everything and logs the size.
- **Size source.** Half-extents come from `PatchExtent::FeatureSize` at build
  time; the `patch_size_log2` slider only scales them uniformly. Whether the
  viewer should offer alternate extent policies (or re-derive per-view) is out of
  scope.

Known limitations (inherited or minor, not yet addressed):

- **Infinity patches at the clip plane.** The `w = 0` cull is per corner, so an
  infinity patch straddling the camera's side plane (only reachable at large
  `patch_size_log2`) can smear toward screen center for a frame instead of
  clipping cleanly. A per-instance cull on the center direction would fix it.
