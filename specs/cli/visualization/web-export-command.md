# `sfm web-export` Command

`sfm web-export` turns an `.sfmr` reconstruction into a directory that a web
browser shows as an interactive 3D view: the points, their oriented patches
textured with the patch bitmaps, and the cameras as frustums with each image's
thumbnail on the far surface, the way SfM Explorer draws them. The directory is
plain static files with no server-side code, so it can be served by any static
host, embedded in another page with an `<iframe>`, or published as the
supporting files of a claude.ai artifact. That last use is the one it is shaped
for: a report about a reconstruction can show the reconstruction itself, and a
reader can turn it with a mouse, or with touch on a phone.

It is a viewer and nothing more. Nothing in the page edits the reconstruction,
and the page reads no `.sfmr`, no `.sift` and no photographs: everything it
draws is baked into the directory by the command, including every camera-model
computation, so the browser draws only triangles, lines and points.

## Command Syntax

```bash
sfm web-export RECON.sfmr -o OUT_DIR [OPTIONS...]
```

Registered under the Visualization category, beside `sfm render-patches` and
`sfm panorama`.

| Option | Default | Meaning |
|--------|---------|---------|
| `-o, --output DIR` | required | Directory to write. Created if missing; refused if it exists and is not empty, unless `--overwrite`. |
| `--overwrite` | off | Remove the files this command writes (`scene.json`, `index.html`, `web-export.js`, `patches-<n>.jpg`, `patches-coverage-<n>.png`, `thumbs-<n>.jpg`) from an existing directory, then write. Other files there are kept. |
| `--no-patches` | off | Leave out the patch atlas; points are drawn as round splats in their stored colour. |
| `--no-thumbnails` | off | Leave out the thumbnail atlas; frustums are drawn as wireframes only. |
| `--patch-size PX` | the file's bitmap size | Resample patch tiles to this many texels a side (for example 12) by area averaging, to shrink the atlas. |
| `--jpeg-quality Q` | 85 | JPEG quality for both atlases, 1 to 100. |
| `--max-points N` | none | Keep the N points with the most observations, ties going to the lower index; the rest are left out. |
| `--start-image NAME` | none | Open the page looking through this image's camera instead of framing the whole scene. The name is the image name the reconstruction stores; an unknown name is refused before anything is written. |
| `--single-file` | off | Write one self-contained `index.html` with the data, the atlases and the viewer inline, refused if it would pass 16 MB. |

The help says that the thumbnails of the photographs are in the output, so
sharing the directory or the artifact shares them.

**Thumbnails come from the file** when it carries the column. When it does not,
each image's row is its `.sift` thumbnail, or its photograph decoded and resized,
or a flat grey placeholder, in that order: the rows SfM Explorer's open builds
for its display thumbnails ([GLOSSARY](../../GLOSSARY.md) "display thumbnails"),
made by the same function. When no image yields a row, the thumbnail atlas is
left out. A photograph out of core, one in a workspace with a side over
1536 px and no side of 1 px, is resized from its coarsest mip level file rather
than from a whole decode. An
export writes its thumbnails once, so for such a photograph whose mipmap is
missing or stale it makes the mipmap first, through the photograph cache the
patch bitmap render reads with, writing its files into the workspace, and then
reads the row from it (`NotCurrentMipmap::Make`): the row SfM Explorer shows
once that mipmap is made. When the mipmap cannot be made or read, the row is
the whole decode's.

**Patch bitmaps come from the file** when it carries them. A file with patch
frames and inline keypoints but no bitmaps has them rendered from its
photographs by the render SfM Explorer's open runs for its display patch
bitmaps (each point's tile from the reference observation the file stores for
it, or for a point at `-1` the reference view's tile, as
[reference-view.md](../../core/patch/reference-view.md) § "The stored
bitmap" describes);
when no photograph can be read, the points are drawn as splats. A photograph
that cannot be decoded, or is not its camera's size, is left out of the
render; a read of one the render was handed that fails ends the export with
`WebExportError::Photograph`, which the binding raises as a `RuntimeError`
and the command reports as its failure with exit status 1, the message
naming the photograph (a refusal is a usage error, exit status 2). The
command reads the photographs through a
photograph cache of the default budget, made for the run
([photograph-cache.md](../../core/camera/photograph-cache.md)), so a tile
of an out-of-core photograph that the render reads again is kept rather
than decoded from its mip level file again. On 8 photographs of 16320 x
12240 with current mipmaps that takes about 1.2 s, where a cache that keeps
nothing took 41 to 64 s; in core the cache holds the photographs' tiles
while the thumbnails decode them whole again, which raised the peak from
10.0 to 14.9 GB on the same 8. The cache keeps at most its budget, a quarter of
physical memory clamped to between 1 and 16 GiB unless
`SFM_EXPLORER_PHOTOGRAPH_CACHE_MB` sets it, so the peak rises by at most
that, and by much less in a workspace, where an in-core photograph has no
side over 1536 px or is 1 px high or wide.
A point with no
frame (an all-zero `u` row) or a bitmap row with no texel whose alpha is
above `0`, such as an all-zero row, is drawn as a splat
either way, by the rule SfM Explorer's surfels follow
([patch-rendering.md](../../gui/patch-rendering.md#data-source-already-present), the
`sfmtool_core::reconstruction` functions `patch_frame_is_stored` and
`patch_bitmap_is_stored`). A point at infinity follows the same rule: with a
patch it is drawn as its patch, and without one as a splat.

A reconstruction whose per-point columns are not parallel to its points (a
patch frame, bitmap or observation-count column with another row count, one of
`u` and `v` without the other, or bitmaps without the patch frame) is refused
before anything is written, with a message naming the column. For a wrong row
count the message also gives the column's shape (its length, for the
observation counts) and the point count. The observations, images and cameras
are checked the same way before anything is written:

- `observation_offsets` that are not the prefix sum of `observation_counts`
  (one entry more than the counts, starting at 0), or counts that do not add
  up to the track rows (`PointSet::validate_observation_offsets`), since a
  patch bitmap render reads each point's track rows and keypoints through the
  offsets; the message gives the offsets' length and the counts' length, the
  first wrong entry and what it should be, or the counts' sum and the track
  row count;
- a track row naming an image past the images, `observation_counts` that do not
  give each point exactly the track rows that name it, or an observation or
  per-image column (`keypoints_xy`, `feature_indexes`, the per-image hashes)
  whose length is not the observation or image count, or `keypoints_xy` without
  two columns (`SfmrReconstruction::validate_observation_columns`); the message names the
  row and its image index, the point and its two counts, the column and its
  length with the count it must match, or the keypoint column count;
- an image whose camera index is past the cameras, or whose per-image
  adjustment its camera cannot take (`ImageSet::check_image_intrinsics`); the
  message names the image by index and name, and the camera index and camera
  count or what the camera cannot take;
- a thumbnail column not shaped `(N, 128, 128, 3)` for `N` images
  (`ImageSet::validate_thumbnail_column`); the message gives its shape and the
  image count.

A reconstruction that `SfmrReconstruction::load` returns cannot be like that; a
Rust caller that builds the value itself can.

The command prints the points written, the patches and where their bitmaps came
from, where the thumbnails came from, the GPU memory the atlases take once
decoded, and each file with its size. When the decoded atlases pass 256 MB it
warns, naming `--patch-size 12` (which quarters the patch atlas) and
`--max-points`, since a phone may refuse that much texture memory or reload the
tab.

## What it writes

```
OUT_DIR/
  index.html        the viewer page; open it from a server or point an iframe at it
  web-export.js     the viewer, an ES module: mount(element, scene, options)
  scene.json        what the scene holds, the per-point arrays included
  patches-0.jpg …   patch colour atlas pages, 4096 by 4096 at most
  patches-coverage-0.png …  a patch page's coverage, only for a page with texels
                    that carry no colour
  thumbs-0.jpg …    thumbnail atlas pages, 4096 by 4096 at most
```

`index.html` and `web-export.js` are the same bytes for every scene of one
sfmtool version. They live in the Python package, under
[src/sfmtool/web_export/](../../../src/sfmtool/web_export/), and the command
copies them in; they are package data rather than strings compiled into the
Rust crate, so they are edited without a rebuild. Everything scene-specific is
in the other files.

A page's files are all web file types, because a claude.ai artifact serves only
a fixed list of them (pages, scripts, JSON and text, images, fonts, media, PDF)
and refuses to publish a raw `.bin`. That is why the point arrays travel inside
`scene.json` as base64 rather than as a binary file of their own. Base64 costs a
third more bytes before compression and little after it, and saves a fetch.

### `scene.json`

Compact JSON with the keys of every object sorted, written through
`sfmtool_archive_io::canonical_json_bytes` as a format's JSON entries are, so
the same reconstruction and options give the same bytes.

| Key | Holds |
|-----|-------|
| `format` | `1`, the layout described here |
| `generator` | `sfmtool <version>` |
| `source` | `name`, the `.sfmr` file name, and `content_xxh128`, its content hash |
| `center` | the scene centre in the reconstruction's frame, `f64`: the per-axis median of the finite points |
| `radius` | the 80th-percentile distance of the finite points from `center` |
| `point_size` | the splat radius, SfM Explorer's automatic point size (the trimmed median nearest-neighbour distance) |
| `length_scale` | SfM Explorer's length scale: ten splat radii, or the camera spacing when that is smaller |
| `frustum_length` | half the length scale, SfM Explorer's default frustum size |
| `view` | the initial view: `eye`, `target`, vertical `fov` in degrees, and `start_image` (a name or `null`) |
| `points` | `count`, `at_infinity`, `left_out` (by `--max-points`), `with_patch`, and `arrays`, the layout of `points_b64` |
| `points_b64` | the point arrays, one base64 byte block |
| `cameras` | per image: `name`, `center`, `rotation_wxyz` (world from camera), `grid` (`[first vertex, vertices per edge]` in `frustums_b64`) and `thumb` (`[page, cell]` in the thumbnail atlas, absent without one) |
| `frustum_arrays`, `frustums_b64` | the cameras' far-surface grid vertices, one base64 byte block |
| `atlases` | `patches` and `thumbnails`, each `null` or `pages` (`file`, `width`, `height`, and for a patch page with texels that carry no colour `coverage`, its coverage page), `size` (tile texels), `tile` (with border), `border` (1), `cols` and `per_page` |

Every coordinate is in the reconstruction's frame (Z up, a camera looking down
its own −Z) with `center` subtracted, so a georeferenced scene far from the
origin keeps its precision in `f32`. A point at infinity keeps its unit
direction as it is. The framing view looks at the centre from 30 degrees above
the side the cameras are on, far enough back for the larger of `radius` and the
90th-percentile camera distance to fill a 50-degree view. A `--start-image` view
puts the eye at that camera's centre and the target on its optical axis, as far
out as the scene centre lies along it, with the camera's vertical field of view
held to 20 to 100 degrees.

### The byte blocks

Each block is little-endian arrays one after another, each starting on a 4-byte
boundary. Its `arrays` entry gives each array's `offset` in bytes, `type`
(`f32`, `u32`, `u16`, `u8`), `components` and `count`.

| `points` array | Type | Per point |
|----------------|------|-----------|
| `position` | `f32 × 3` | place relative to `center`, or unit direction when at infinity |
| `patch_u`, `patch_v` | `f32 × 3` each | half-vectors of the patch frame, zero when the point is drawn as a splat; present only with a patch atlas |
| `patch_cell` | `u32` | atlas page in the high byte, cell in the low 24 bits; all ones for a splat; present only with a patch atlas |
| `color_w` | `u8 × 4` | stored colour, then 1 for a place or 0 for a direction |
| `observations` | `u16` | track length, clamped to 65,535; shown on hover |
| `source_index` | `u32` | the point's index in the `.sfmr`; present only when `--max-points` left points out |

`frustum_arrays` has one array, `vertex`, `f32 × 3`. A camera's grid is
`vertices per edge` squared vertices, row major from the top-left pixel corner
to the bottom-right one. A pinhole camera without distortion has two per edge,
its far-plane corners. Any other camera has nine per edge, each vertex its
pixel's ray at `frustum_length`: on the far plane for a perspective lens, and on
the sphere of that radius for a fisheye, so the image surface bends the way the
lens does. This is SfM Explorer's frustum grid, from the same function.

### Atlases

Patch tiles are packed in point order and thumbnails in image order into a grid
of cells, each tile ringed by a one-texel border copied from its own edge, so
bilinear sampling at a tile's edge never reads its neighbour. A set that fits one
page is laid out close to square, so a small scene writes a small page; a larger
one fills pages of `4096 / tile` cells a side, and the last page is cut to the
rows it uses. Every page has the same `cols`, so a cell index finds its texel on
any page. Pages are baseline JPEG with 4:4:4 chroma, encoded by
`ImageU8::encode`
([core/camera/reading-and-writing-images.md](../../core/camera/reading-and-writing-images.md)).
The patch bitmaps' alpha above `0` is left out: it is per-pixel cross-view
confidence, not transparency, and SfM Explorer's default edge cutoff of 0
draws every texel that carries colour
opaque anyway.

**Texels without colour.** A texel whose alpha is `0` carries no colour,
whatever its colour bytes hold
([formats/sfmr-file-format.md § `points3d/patch_bitmaps_y_x_rgba`](../../formats/sfmr-file-format.md#points3dpatch_bitmaps_y_x_rgbanrr4uint8zst-optional)):
off the photograph, or a measured patch's excluded texel or one its reference
observation does not see. A patch page holding a tile with such a texel gets a
**coverage page** beside it, `patches-coverage-<n>.png`, named by the page's
`coverage` key in `scene.json`: an 8-bit greyscale PNG of the same size and
grid, each texel the share of its area that carries colour (`255` for a whole
texel, `0` for none; the cells and borders laid out as on the colour page).
The tile's colour is the area average of only the texels that carry colour,
so with `--patch-size` a hole does not darken the texels around it and a block
of texels without colour stays one, its coverage the share it takes; and in
the colour page each texel without colour holds the colour of the nearest
texels that carry it, filled ring by ring outward, so neither the page's
bilinear sampling nor its JPEG coding puts black beside a hole. The viewer
draws a patch fragment only where the bilinear read of the coverage page is
at least one half, as SfM Explorer draws its surfels
([gui/patch-rendering.md § Fragment shader](../../gui/patch-rendering.md#fragment-shader)),
so a hole shows what is behind it. A tile whose every texel carries colour is
its colour bytes, or their `resize_area` at `--patch-size`, as before coverage
pages were written, so the `scene.json` and pages of a file without such
texels are the same bytes they were; only the copied `web-export.js` differs.
Of the six checked-in ground truths, the three whose rendered bitmaps run off
their photographs at a few texels (two to five patches each) write one
coverage page of 2.3 to 6.5 KB at 24 texels and 1.3 to 2.3 KB at 12, beside
patch pages of 69 to 293 KB, which change by under 30 bytes; the other three
write none.

Pages are at most 4096 by 4096, the texture size every current phone's WebGL2
supports. A decoded page takes 64 MB of GPU memory whatever its JPEG size, and a
coverage page, which the viewer uploads at one byte a texel, 16 MB; that is
what the 256 MB warning counts.

### Sizes

Measured with the defaults (24-texel patches, quality 85), when the pages were
written by the `image` crate's JPEG encoder. `ImageU8::encode` writes the same
pages 1.5 to 2.3% larger (Seoul bull's and the dino's patch and thumbnail
pages), so the page sizes here are about 2% low:

| Reconstruction | Points | Images | `scene.json` | Patch pages | Thumbnail pages | Total | Decoded atlases |
|----------------|--------|--------|--------------|-------------|-----------------|-------|-----------------|
| Seoul bull ground truth (bitmaps rendered from photographs) | 280, 266 patches | 17 | 44 KB | 57 KB | 114 KB | 239 KB | 2.0 MB |
| Kerry Park tk107 (fisheye) | 384, 377 patches | 48 | 96 KB | 73 KB | 289 KB | 483 KB | 4.1 MB |
| Dino dog toy, 85 images, as embedded patches (bitmaps rendered) | 18,443, 18,426 patches | 85 | 1.2 MB | 3.1 MB (one 3536² page) | 409 KB | 4.7 MB | 53.5 MB |
| The same with `--patch-size 12` | | | 1.2 MB | 1.3 MB (one 1904² page) | 409 KB | 2.9 MB | 19.6 MB |
| OmniHilltop, a 12-camera rig | 46,242, 46,238 patches | 156 | 2.9 MB | 6.1 MB (two pages) | 744 KB | 9.7 MB | 129.5 MB |
| Dino Ledge with `--max-points 150000 --patch-size 12` | 150,000 of 530,674 | 500 | 10.3 MB | 12.5 MB (two pages) | 4.7 MB | 27.5 MB | 144.8 MB |

The patch mosaic runs at about 2 bits per texel at 24 texels and 3 at 12, so a
full 4096 page of 24-texel patches (157 by 157 cells, 24,649 patches) is about
4 MB. `scene.json` costs about 65 bytes per point with patches and 30 without,
so 100,000 points with 24-texel patches come to about 6.5 MB of `scene.json`
and 17 MB of patch pages over five pages: inside the artifact limits of 16 MB
per text file, 15 MB per binary file and 64 MB per version, but past the 256 MB
decoded warning. `scene.json` reaches the 16 MB text-file limit at about 240,000
points, so Dino Ledge's 530,674 points do not fit whole; `--max-points` keeps
the most-observed points and `--patch-size 12` quarters the patch pages. As
single files, Kerry Park tk107 is 604 KB and the dino 5.9 MB.

**On a phone** (WebGL2, texture limit 16,384, a 120 Hz display), each view
drawn in a claude.ai artifact: Kerry Park tk107 and the dino draw
at the display's 120 frames per second, and Dino Ledge's 150,000 patches at 50
to 60, rising when either the patches or the points are turned off.

## The viewer

[`web-export.js`](../../../src/sfmtool/web_export/web-export.js) exports one
function:

```js
import { mount } from "./web-export.js";
const view = await mount(document.getElementById("scene"), "scene.json", {
  showPatches: true, showPoints: true, showCameras: true, background: "#202020",
});
```

`mount(element, scene, options)` takes the URL of a `scene.json`, or the parsed
scene itself (atlas files then resolve against `options.base`), and draws into
the element. Its options are `showPatches`, `showPoints`, `showCameras`,
`background`, `startImage` (open through this camera), `startActive`, `showStats` (a
frame-rate readout in the corner), `fillsPage` (the view is its whole page, as
in `index.html`; see § "On a phone") and
`onEvent(key, value)` for load and frame-rate reports. It returns `{ scene,
stats, setActive, setFull }`.

[`index.html`](../../../src/sfmtool/web_export/index.html) is a full-window
standalone page that mounts active and reads its options from its query string
(`?patches=0&points=0&cameras=0&start=<image name>&bg=<colour>&stats=1`,
the last showing a frame-rate readout in the view's corner), so an iframe
chooses them with no script in the host page. An artifact either iframes
`scene/index.html` or imports `scene/web-export.js` and mounts into its own
element; the second keeps the view in the page's own layout. A page that
iframes views calls `hostFrames()` from the module once, so their Expand works
(§ "On a phone"). A `--single-file`
page carries the scene in a `<script type="application/json" id="wx-scene">`
element, with the atlas and coverage pages as data URIs, and the viewer in a
`<script type="text/plain" id="wx-module">` element that `index.html` imports
through a blob URL.

What it draws, each matching SfM Explorer's rule for a reconstruction in the
Patches point style, with its Patches button off matching the Dots style
([gui/scene-graph.md](../../gui/scene-graph.md#point-style)):

- **Patches**: one instanced mesh per atlas page, corners `centre ± u ± v`,
  textured from the atlas, a patch seen from behind not drawn, and with a
  coverage page a fragment where it reads under one half not drawn.
- **Patches at infinity**: the same quad around the point's unit direction,
  its corners directions projected with `w = 0`, so it keeps its direction
  and angular size as the camera moves and is drawn behind everything finite.
  It faces every observer, so it is never culled
  ([gui/patch-rendering.md](../../gui/patch-rendering.md#points-at-infinity)).
- **Points without a patch, and every point when patches are off**: round
  camera-facing splats `2 × point_size` across, or for a point at infinity a
  4-pixel splat projected with `w = 0`, so it keeps its direction as the
  camera moves, drawn behind everything finite.
- **Cameras**: frustum wireframes from the grid, and each image's thumbnail on
  the grid surface. The `start_image` camera's own frustum is hidden while the
  eye is within two frustum lengths of it, since the view opens inside it.

What it does: orbit, pan and zoom about a target with Z up, by mouse and by
touch; a double-click or double-tap on a point or camera re-centres the orbit
there; hovering with a mouse, or tapping, shows a point's index and track
length, or a camera's image name; toggles for patches, points and cameras; a
button that returns to the initial view. It has none of SfM Explorer's
eye-dome lighting, selection or editing.

### On a phone

**Gestures.** One finger drags to orbit, two fingers pinch to zoom and drag
together to pan, and a double-tap re-centres the orbit. These are three.js's
OrbitControls with `ONE: ROTATE, TWO: DOLLY_PAN`. A tap does what hovering does
with a mouse: the label shows until the next tap.

**Scrolling the page around the view.** An inline view in a longer page starts
inactive: its canvas takes `touch-action: pan-y pinch-zoom`, so a one-finger
drag scrolls the page past it, and a "Tap to explore" label covers it. A tap
activates it, the canvas takes `touch-action: none` and every gesture goes to
the view, until the reader taps outside it. Expand fills the window and activates
the view; Close, or Escape, restores it. A view mounted into an element of a page
does this with CSS fixed positioning, not the Fullscreen API, which iPhones
offer only for video, and does so whether or not that page is itself in a frame:
a claude.ai artifact page always is. A view that is the whole page of an iframe
(`index.html`, which mounts with `fillsPage`) cannot grow past the iframe's box,
so it asks the page that holds it: it posts a greeting to its parent, a parent running `hostFrames()`
answers, and from then on Expand and Close post messages that pin the iframe to
the window and release it. A view whose parent does not answer uses the
Fullscreen API when the iframe allows it (`allow="fullscreen"`), and otherwise
shows no Expand button rather than one that does nothing. `index.html` mounts active, since it has no page to scroll.

**Controls and limits.** Every button is at least 44 CSS pixels square, in one
wrapping row at the top right. The canvas renders at a device pixel ratio of at
most 2. The viewer reads `MAX_TEXTURE_SIZE` and, when a patch page is larger,
draws splats with a notice; a thumbnail page that is too large is left out.
Without WebGL2 the element shows a message and the first camera's thumbnail,
cut out of the atlas with CSS.

This behaviour has been checked in a claude.ai artifact on desktop Firefox and
on a phone, where Kerry Park tk107 drew at the display's own 120 frames per
second and the phone reported a maximum texture size of 16,384.

### three.js, imported by full URL

The viewer draws with three.js 0.180.0, pinned in `web-export.js` so an old
export keeps working when the library moves on. It imports the library by full
URL from jsDelivr's `+esm` build,
`https://cdn.jsdelivr.net/npm/three@0.180.0/+esm`, and OrbitControls from
`https://cdn.jsdelivr.net/npm/three@0.180.0/examples/jsm/controls/OrbitControls.js/+esm`,
which jsDelivr rewrites to import that same URL, so one copy of the library
loads. There is no import map: a claude.ai artifact ignores one, because its
page has already started loading modules by the time the page's own content,
and its map, is read. jsDelivr is also one of the two script hosts an artifact
allows.

three.js rather than Babylon.js because the viewer writes its own shaders for
patches, splats and points at infinity either way, so what the library adds is
camera control, texture loading and draw calls, and three.js does that in about
a tenth of the download (0.2 MB compressed against 1.6 MB).

## Code

- **Core**: [`sfmtool_core::web_export`](../../../crates/sfmtool-core/src/web_export.rs)
  builds everything scene-specific. `build_web_export(recon, &options,
  &photographs, progress)` returns the files in memory with a
  `WebExportReport`; `write_web_export(recon, out_dir, &options, &photographs,
  progress)` writes them and returns the report. `photographs` is the
  `PhotographCache` the bitmap render and the thumbnails read through, which
  makes the mipmaps they need; the caller makes it, so a caller that reads the
  same photographs in another call passes the cache that call reads through,
  and a mipmap either makes is made once. `WebExportOptions` carries the
  options above, plus `source_name`, `generator` and `max_page_size` (4096
  unless a caller packs smaller pages).
  The report lists each file with its size, the point, patch and camera counts,
  where the thumbnail rows came from, whether the bitmaps were rendered, the
  decoded atlas bytes and the warnings. Atlas packing is
  [`web_export::atlas`](../../../crates/sfmtool-core/src/web_export/atlas.rs).
  The shared pieces it calls are the display thumbnail row
  (`reconstruction::thumbnail::display_thumbnail_row`), the display patch bitmap
  render (`patch::display_bitmaps::render_display_patch_bitmaps`, at the patch
  surface's resolution where the file holds a patch surface and at 24
  otherwise), the scene
  statistics (`analysis::scene_scale`) and the frustum grid
  (`camera::frustum::compute_distorted_frustum_grid`), each the one SfM Explorer
  uses.

  ```rust
  let options = WebExportOptions { max_points: Some(50_000), ..Default::default() };
  let photographs = PhotographCache::new(PhotographCacheOptions::default());
  let report = write_web_export(
      &recon,
      Path::new("site"),
      &options,
      &photographs,
      &Progress::none(),
  )?;
  ```

- **Binding**: `sfmtool.fileio.write_web_export(recon, out_dir, *, patches,
  thumbnails, patch_size, jpeg_quality, max_points, start_image, source_name,
  generator, cache=None)`, returning the report as a dict. `cache` is the
  `sfmtool.photographs.PhotographCache` to read the photographs through; `None`
  makes a cache of the default budget for the call, as
  `ImagePyramidSet.read` does
  ([python-bindings.md](../../python-bindings.md)).
  `sfmtool.web_export.export_reconstruction` takes the same `cache` and
  passes it on.
- **Python**: the command in
  [`_commands/web_export.py`](../../../src/sfmtool/_commands/web_export.py),
  which passes a `PhotographCache()` of the default budget, and
  in [`sfmtool.web_export`](../../../src/sfmtool/web_export/__init__.py) the
  directory checks, the copy of the two static files and the single-file page.

## Not provided

- The page shows no covisibility or track lines, and no patch confidence.
- SfM Explorer has no export of its own; it would need only the core module.
- No glTF is written. glTF points have no size, no notion of a point at
  infinity and nowhere to put per-image names for hover.
- There is no JavaScript test harness in the repository; the viewer is checked
  by hand in a browser.

## Tests

- Rust, in `web_export/tests.rs`: tile placement and edge-copied borders, page
  overflow onto several pages, JPEG page size, a pinhole grid on the flat far
  plane, a fisheye grid on the frustum sphere, byte-block offsets and the
  origin shift back to `f64`, a point at infinity exported with its patch and
  one without a patch as a splat, `--max-points` selection, patch resampling,
  a patch tile with a hole (no darkening beside it, at the bitmap's size or
  resampled, whatever its colour bytes hold; a block without colour stays
  one; a tile with no hole its colour bytes and no coverage), the coverage
  pages' grid, an export of a patch with a hole writing its coverage page and
  one without holes writing none,
  the start view and an unknown start image, and an export making the
  missing mipmaps of out-of-core photographs through the cache it is given,
  counted in that cache, with a second export through it making none.
- Python, in [`tests/test_web_export.py`](../../../tests/test_web_export.py),
  on the Seoul bull ground truth into a temporary directory: `scene.json`
  against the files written and the `.sfmr`, page sizes, the non-empty
  directory refusal and `--overwrite`, leaving out atlases, the start image,
  the single-file page and its 16 MB refusal, a `RuntimeError` from
  `write_web_export` reported as the command's failure, and, with the
  photographs of a copy of the workspace enlarged to 1080 x 1920 so they are
  out of core, the mipmaps the export makes counted in the cache passed to
  `write_web_export`, nothing decoded whole, and `ImagePyramidSet.read`
  through that cache making none.
