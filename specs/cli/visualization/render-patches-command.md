# `sfm render-patches` Command

## Overview

Renders a reconstruction's per-point oriented patches on top of its source
images. Each finite 3D point can carry an oriented planar patch — the quad
spanned by its in-plane half-extent vectors `u`, `v`, centred on the point, with
the point's surface normal. The command projects those quads into every
registered image and composites them onto the source frame. Where the
reconstruction holds measured patch surfaces, the texture, normal and flat
modes draw each measured patch as its surface, as SfM Explorer's Patches
point style does ([Measured patch surfaces](#measured-patch-surfaces)).

This is a qualitative aid for visually inspecting a reconstruction's geometry
and patches.

## Command Syntax

```bash
sfm render-patches <RECONSTRUCTION.sfmr> --output <DIR> [OPTIONS...]
```

The reconstruction must have `feature_source == "embedded_patches"` — the only
source that carries per-point patch frames and reference bitmaps. A `sift_files`
reconstruction is rejected with a `UsageError` naming
`sfm xform --to-embedded-patches`; the check runs right after load, before any
rendering. Produce a suitable input with:

```bash
sfm xform in.sfmr out.sfmr --to-embedded-patches
# for --mode texture, build the bitmaps too:
sfm xform in.sfmr out.sfmr --to-embedded-patches --add-patch-bitmaps
```

## Options

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `--output / -o` | path | required | Output directory for the overlay images: new, empty or already [marked](../../workspace/workspace.md#directories-a-search-leaves-out) as holding no photographs, and marked by the command |
| `--mode` | `texture` \| `normal` \| `flat` \| `wire` | `texture` | Patch fill (see below) |
| `--border / --no-border` | flag | `--no-border` | Outline each patch quad |
| `--border-color` | `R,G,B` | `0,255,0` | Border colour |
| `--border-thickness` | int | 1 | Border thickness (pixels) |
| `--alpha` | float | 1.0 | Global patch opacity (0.0–1.0) |
| `--opaque [V]` | float (0–1) | off | Texture mode: paint texels with confidence > `V` at full opacity, drop the rest. Bare `--opaque` ⇒ `0.1` |
| `--scale` | float | 1.0 | Shrink/grow each quad about its centre |
| `--upscale` | float | 1.0 | Upscale the output canvas (and projected coords) for legibility |
| `--backface-cull / --no-backface-cull` | flag | on | Skip patches whose normal faces away from the camera |
| `--images` | str (repeatable) | all | Only render images whose name contains this substring |

## Fill Modes

| Mode | What it draws | Best for evaluating |
|------|---------------|---------------------|
| `texture` | Warps the per-point RGBA patch bitmap onto the projected quad; a measured patch shows its bitmap on its surface | Photometric/patch quality — texture should continue the image. **Requires patch bitmaps** (`sfm xform --add-patch-bitmaps`). |
| `normal` | Flat-shades each quad by its world normal, `(n + 1) / 2`; a measured patch is shaded per pixel by its surface's normal | The normal field's smoothness/sanity |
| `flat` | Flat-shades each quad by the point's reconstruction colour; a measured patch fills its surface's outline | Coverage / point colours |
| `wire` | Outline only, no fill | Geometry and coverage without occluding the image |

## Behaviour Notes

- **Painter's algorithm for the flat squares.** Flat squares are sorted
  back-to-front by depth and composited in that order; there is *no* depth
  buffer among them, so a distant square can show through a nearer one. A
  measured surface is ordered against them pixel by pixel, as
  [Measured patch surfaces](#measured-patch-surfaces) says.
- **`--scale` breaks texture alignment.** Scaling a quad away from `1.0` moves
  its texture off the image content it came from, so use `1.0` for alignment
  checks; `--scale` is only for de-cluttering geometry/normal views.
- **Texture alpha.** By default each texel is composited with the bitmap's
  per-pixel cross-view confidence alpha (the source image bleeds through where
  confidence is low). `--opaque [V]` instead paints every texel whose normalised
  confidence exceeds `V` at full opacity and drops the rest, so any texture/image
  mismatch is real rather than masked by bleed-through. Bare `--opaque` uses
  `V=0.1`; `--opaque 0` keeps every texel with any confidence at all.
- **Texels with no colour.** A texel whose alpha is `0` carries no colour,
  whatever its colour bytes hold. In a bitmap with such a texel, the colour
  warped onto the image is interpolated over the texels whose alpha is above
  `0` only, so a hole neither darkens nor tints the texels around it; its
  alpha is warped as it is, so the hole itself is not painted. A bitmap whose
  every texel carries colour is warped as it is.
- **Projection** goes through the camera model's `ray_to_pixel`, so distorted
  and fisheye cameras (e.g. `OPENCV_FISHEYE` rigs) are handled. Each patch is
  drawn as a straight-edged quad, so a large patch on a fisheye does not follow
  the lens curvature within the quad. A square behind the image plane, one more
  than 90 degrees off the camera's axis, is not drawn, also where a fisheye sees
  it. An `EQUIRECTANGULAR` camera sees all round, so its squares are drawn
  wherever they are, one across the seam at both edges of the image, and are
  sorted by distance from the camera; one that encloses a pole of the image is
  left out.

## Measured patch surfaces

In a reconstruction that holds a patch surface
([core/reconstruction/patch-surface.md](../../core/reconstruction/patch-surface.md)),
the texture, normal and flat modes draw each finite point whose patch surface
is measured and whose height field is not flat as that surface: for every
pixel of the canvas, the ray through it is marched through the surfaces, and
the nearest hit is drawn
([core/patch/patch-cloud.md § Rendering measured surfaces into a photograph](../../core/patch/patch-cloud.md#rendering-measured-surfaces-into-a-photograph)).
The surface is the one SfM Explorer's Patches point style draws, found by the
same march.

- **Which patches.** An unmeasured patch, a measured one whose field is flat
  (every texel included at height `0`), a point at infinity, and every patch
  of a file whose bitmaps are at another resolution than its surface are
  drawn as flat squares, exactly as in a file with no patch surface. A file
  with no measured patch that is not flat renders byte for byte as it would
  with no patch surface.
- **Holes.** An excluded texel is a hole the ray passes through, to whatever is
  behind it. In texture mode so is a texel whose bitmap alpha is `0`, since it
  carries no colour; the normal and flat modes draw it, as it is on the
  surface.
- **Fill.** Texture mode draws the bitmap at the hit, the blend of the texels
  around it that carry colour, with the blend's alpha taking the place of the
  warped alpha in `--alpha` and `--opaque`. Normal mode colours each pixel by
  the surface's world normal at the hit, `(n + 1) / 2` as for a square, so a
  curved surface shades across itself. Flat mode fills the surface's outline
  with the point's colour.
- **Occlusion.** Each pixel keeps the nearest surface its ray meets, so
  measured surfaces occlude one another correctly. Against the flat squares
  the surfaces are ordered by distance from the camera centre at each pixel a
  square paints: as the painter's order reaches a square, a surface hit
  farther than the square there is composited first and the square painted
  over it, and a square farther than a hit already composited is not painted
  there, since it can no longer be put under the hit. A square's distance at a
  pixel is that of the place on the square the pixel shows, through the
  homography the square is drawn by. Where the painter's order of two squares
  is wrong at a pixel and a hit lies between them, a farther square behind a
  hit that is not opaque is therefore left out there rather than shown
  through it.
- **Pixels.** A surface's pixels follow the camera model ray by ray, so on a
  distorted or fisheye camera it follows the lens within the patch, where a
  square is a straight-edged quad. Canvas pixel `(x, y)` is the ray through
  the photograph's point `((x + ½) / upscale, (y + ½) / upscale)`, with pixel
  centres at `½` as everywhere else in sfmtool. A square is drawn by OpenCV,
  whose pixel `(x, y)` is at `(x, y)` in the projected coordinates, half a
  canvas pixel up and left of where the surfaces put it; the squares keep that
  so that a file with no measured surface renders as it always has, and an
  image that holds both can show seams of half a canvas pixel between them.
- **Back faces.** With `--backface-cull`, a ray that meets a surface from
  below, the side its normal points away from, passes through it, as in the
  viewer, so a measured patch is culled part by part rather than by its
  frame's normal. `--no-backface-cull` draws it from below too.
- **`--scale`** scales the surface with its square, heights included.
- **`--border` and `wire`.** A measured patch's outline is its flat square's
  quad, drawn after every fill so it is not hidden by the surface it outlines.
  Wire mode draws every patch as that outline.

## Output

One image per rendered frame, named `<image-stem>_<mode>.png`. The stem is the
image's full relative path without its extension, with `/` replaced by `__`, so
per-sensor rig frames with the same basename (e.g. `fisheye_left/frame_05` and
`fisheye_right/frame_05`) have different names.

When two images of the reconstruction would still share a name, such as
`p/a.jpg`, `p/a.png` and `p__a.jpg`, every render is written in a subdirectory
instead, `<DIR>/p/a.jpg_wire.png`, by the rule `sfm heatmap` follows
([When two images would share a file](heatmap-command.md#when-two-images-would-share-a-file)).
All the images of the reconstruction decide it, also with `--images`, so an
image's file has the same name whichever images are rendered.

As each image's file is written the command prints its line,
`  images/frame_05.jpg: 812 patches -> images__frame_05_wire.png`, and at the
end `Rendered <n> image(s) to: <dir>`. The renderer, `render_patches` in
[`_patch_renderer.py`](../../../src/sfmtool/visualization/_patch_renderer.py),
reports into the `sfmtool.progress.Progress` it is given
([python-progress.md](../../python-progress.md)): a phase per image, named by
the image and noting `<n> patches -> <file>`, the file's path relative to
`<DIR>`, once the file is written,
with the image's surface render nested under it, and after each image a
count of the `images` rendered. The command prints each such note from its
`on_event` handler. Cancelling the `Progress` stops the render at the next
image, or in the surface render, with `InterruptedError`.

## Usage Examples

```bash
# Textured patches with outlines (needs bitmaps)
sfm render-patches out.sfmr -o renders/ --border

# Honest alignment check — no confidence bleed-through
sfm render-patches out.sfmr -o renders/ --opaque

# Normal field on small images, scaled up for legibility
sfm render-patches out.sfmr -o renders/ --mode normal --upscale 3

# Just two views, wireframe geometry
sfm render-patches out.sfmr -o renders/ --mode wire --images _08 --images _12
```
