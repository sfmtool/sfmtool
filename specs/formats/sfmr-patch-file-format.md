# The patch file format

A `.sfmr-patch.json` file holds one point of a structure-from-motion
reconstruction together with its **patch**: the small oriented square of
surface the point stands for, as the photographs that see it show it. It is
made for keeping an interesting patch on its own, such as a curved surface, a
depth edge or a wrong visibility mask, as a small example or test fixture,
without keeping the reconstruction it came from. It is not a reconstruction:
it holds no camera intrinsics, no camera poses beyond each camera's centre and
no image pixels. It holds enough for someone with the named photographs to
draw the patch again from each of them, and for someone holding a solve of
those photographs to triangulate the point and check its normal.

The file is one JSON text (RFC 8259) in UTF-8. The name ends in
`.sfmr-patch.json`; what comes before it is the writer's choice.

## Format design principles

- **Readable.** A person opening the file in a text editor can find each
  value by its key and see each grid as rows: the visibility bits as rows of
  `0` and `1`, the bitmap as rows of hexadecimal colours, the height field
  and the texel pixels as rows of numbers.
- **Compact enough to keep beside tests.** At the usual texel grid of 24 by
  24, a file is about 10 kilobytes per photograph that sees the point, most
  of it the texel pixels ([Encoding](#encoding)).
- **Self-describing values, no hidden state.** Every value means the same in
  every file; nothing depends on another file.
- **One texel grid.** The height field, the visibility bits, the bitmap and
  the texel pixels share one `R × R` grid.

## Format versions

The top-level `version` records the format version. The current version,
which a conforming writer writes, is `1`, and it is the only version a reader
reads. A reader refuses a file of any other version, before reading the rest
of it, as an unsupported version: `unsupported .sfmr-patch.json format
version V (this build reads version 1)`. A `version` that is not an unsigned
integer is refused as JSON of the wrong shape, not as an unsupported version.
How a format's version changes, and which older versions a reader keeps
reading, is in [format-versions.md](format-versions.md).
[Version History](#version-history) at the end of this spec lists what each
version changed.

## Conventions

**World coordinates** are those of the reconstruction the patch came from, in
the unit `source.world_space_unit` names. The world is right-handed. A point
is homogeneous: `w = 1` and a Euclidean position, or `w = 0` and a nonzero
direction, a **point at infinity** seen in that direction from every camera.

**Pixel coordinates** have their origin at the top-left corner of the image,
`x` increasing to the right and `y` increasing down, and the centre of the
pixel in column `i` and row `j` at `(i + 0.5, j + 0.5)`.

**The patch frame** is the point's position `C` (the centre of the patch; for
a point at infinity, its direction) and two half-extent vectors `u` and `v`:
the patch is the square `C + s·u + t·v` for `s, t ∈ [−1, 1]`. Its outward
normal is `n = normalize(u × v)` and its **half-extent** `e = sqrt(|u × v|)`.
Where `u` and `v` are perpendicular and of equal length, as a square patch's
are, `e` is the length of each; the format does not require them to be.

**The texel grid** divides the square into `R × R` texels. Texel `(y, x)`,
row `y` from the top and column `x` from the left, `0 ≤ y, x < R`, has its
centre at the patch coordinates `s = (x + 0.5)·2/R − 1` and
`t = 1 − (y + 0.5)·2/R`: columns run along `+u` and rows run along `−v`, so the
first row is the edge at `t = +1`. Every grid in the file is listed row by row,
`y` outer and `x` inner.

**A keypoint** is where one photograph sees the patch's centre. Where it
differs from the centre's projection, that photograph sees the patch **slid**:
moved, keeping its `u`, `v` and size, so that its centre lies on the
keypoint's ray. For a finite point the moved centre is where the keypoint's
ray meets the plane through `C` perpendicular to the line from the camera
centre `K` to `C`: with `d = (C − K)/|C − K|` and `r` the ray's direction,
`C' = K + r·((C − K)·d)/(r·d)`; where the ray is at or past a right angle to
the line of sight (`r·d ≤ 0`), or the camera centre is `C`, the patch is not
slid. For a point at infinity, with `d` its direction and `û`, `v̂` the unit
directions of `u` and `v`, the ray's direction is written as
`r = λ·(d + a·û + b·v̂)`, solving for `λ`, `a` and `b`, and the moved centre is
`d + a·û + b·v̂` scaled to unit length, which is the ray's own direction; where
`λ ≤ 0` (the ray points away from the direction) or `d`, `û` and `v̂` do not
span space, the patch is not slid.

## The top-level object

The file is one object with these keys. A conforming writer writes every key,
in this order, with `null` where the value is absent; a reader accepts the
keys in any order, treats a missing key whose value may be `null` as `null`,
and refuses a key the format does not define.

| Key | Value |
|-----|-------|
| `format` | The string `"sfmr-patch"`. |
| `version` | The format version, `1`. |
| `source` | Where the patch came from ([below](#source)). |
| `point` | The point ([below](#point)). |
| `patch_frame` | The patch frame ([below](#patch_frame)). |
| `resolution` | `R`, the edge of the texel grid, an integer from 1 to 1024. A reader refuses a larger one before it allocates any grid, so a small file cannot make a reader allocate a large grid. |
| `patch_surface` | The patch surface, or `null` ([below](#patch_surface)). |
| `patch_bitmap_y_x_rgba` | The stored bitmap, or `null` ([below](#patch_bitmap_y_x_rgba)). |
| `reference_observation` | The index, into `observations`, of the observation the bitmap is the image of; or `null` where the file names none. |
| `observations` | The photographs that see the point, in the source's track order, at least two ([below](#observations)). |

### `source`

| Key | Value |
|-----|-------|
| `content_xxh128` | The content hash of the `.sfmr` file the patch came from, its `content_xxh128` ([sfmr-file-format.md § Content Hash](sfmr-file-format.md#2-content-hash-content_hashjsonzst)), 32 lowercase hexadecimal digits, as that file states it; or `null` for a reconstruction that was not read from a file. It identifies the source and is not checked against anything. |
| `point_index` | The index of the point in the source reconstruction, a non-negative integer. |
| `world_space_unit` | The unit of the world coordinates: one of `"mm"`, `"cm"`, `"m"`, `"in"` and `"ft"`; or `null` where the source declares none. |

### `point`

| Key | Value |
|-----|-------|
| `position_xyzw` | `[x, y, z, w]`, finite, `w` either `1` or `0`; with `w = 0`, `[x, y, z]` is not zero. |
| `color_rgb` | `[r, g, b]`, each an integer from 0 to 255. |
| `rms_reprojection_error_px` | A finite number of at least 0: the root mean square, over the observations whose camera the point projects through (in front of it and inside its lens model's domain), of the distance in pixels between that projection and the observation's keypoint, in the source reconstruction when the file was written; `0` where it projects through none. |
| `normal_confidence` | The confidence in the point's normal, an integer from 0 (the normal has no support from the data) to 255 (it is derived wholly from the data), the values between a graded scale; or `null` where the source holds no such confidence. A point at infinity, whose normal is zero, has `0` or `null`. |

### `patch_frame`

| Key | Value |
|-----|-------|
| `u_halfvec_xyz` | `u`, three finite numbers, each the nearest 32-bit float to the value written. Not zero. |
| `v_halfvec_xyz` | `v`, likewise. `u × v` is not zero. |
| `normal_xyz` | `normalize(u × v)`, computed in 32-bit floating point, stated for a reader's convenience. A frame so small that `u × v` is zero in 32-bit arithmetic gives no normal, and the file is refused. A reader refuses a file where a component differs from the one `u` and `v` give by more than `10⁻⁵`. |
| `half_extent` | `sqrt(|u × v|)`, stated for a reader's convenience. A reader refuses a file where it differs from the one `u` and `v` give by more than `10⁻⁵` of that value. |

A writer states the normal and half-extent that `u` and `v` give, so in a
sound file they differ from them only by the rounding of their decimals, far
below `10⁻⁵`. The check refuses a file whose `u` or `v` was edited without
them.

The patch's centre is the point's position.

### `patch_surface`

The patch surface says which texels of the square are part of the patch, how
far each lies from the flat square, and whether that was measured. Together
with each observation's `patch_visibility_y_x` it describes the patch's
surface; it is `null` where the source held no patch surface, and then no
observation holds visibility bits.

| Key | Value |
|-----|-------|
| `status` | `"measured"` where the height codes and the visibility bits state a measured surface, or `"unmeasured"` where nothing measured it and the patch is its flat square. A measured surface may be flat and seen whole. |
| `height_codes_y_x` | `R` rows of `R` integers from −128 to 127, one **height code** a texel. |

A height code of `−128` marks an **excluded texel**, one that is not part of
the patch and has no height. Every other code `c` is a height
`h = c · (32 + |c|) / 20193`, so `h(±127) = ±1`, measured in half-extents `e`
along the normal `n` from the flat square: texel `(y, x)`'s place on the
surface is `C + s·u + t·v + h·e·n` at the texel centre's `(s, t)`. Small heights are
stored more finely than large ones: one code apart is about `0.0016 e` near
the square and `0.014 e` at the ends of the range.

A conforming file keeps these rules:

- An unmeasured patch has every code `0`, and every observation every bit `1`.
- A point at infinity has no code but `0` and `−128`: a direction has no
  height along its normal.
- Where any texel is included, one of the **centre texels** is: the texel
  `(R/2, R/2)` for an odd `R` (integer division), and the four texels in rows
  and columns `R/2 − 1` and `R/2` for an even `R`. The point lies on its
  surface.
- An excluded texel's visibility bit is `0` in every observation.

### `patch_bitmap_y_x_rgba`

The point's stored bitmap: the colour of the patch as its reference
observation's photograph shows it, `R` strings, one a row, each of `8·R`
hexadecimal digits, two for each of red, green, blue and alpha of each texel
in turn (`"rrggbbaa"`, as in many colour pickers). A writer writes lowercase
digits; a reader accepts either case. `null` where the source stored no
bitmap for the point.

The bitmap is the source's stored bitmap as it was, byte for byte. Alpha is
a confidence from 0 to 255 in the colour of the texel, and `0` marks a texel
that carries no colour. Where `reference_observation` names an observation,
the bitmap is that observation's photograph sampled at each texel, alpha
`255` where the sample is on the photograph and `0` where it is not, and, for
a measured patch rendered through its surface, `0` at excluded texels and at
texels the reference observation does not see. A bitmap of a measured patch
rendered through its flat square may carry colour at such texels: the height
codes and the visibility bits, not the alpha, say which texels are part of
the patch and which the reference observation sees. Where
`reference_observation` is `null`, the bitmap is not the image of one of the
observations: it may be a blend of several, its alpha their agreement and
coverage, or the image of an observation the source no longer holds.

### `observations`

Each element is one photograph that sees the point, an object with these
keys:

| Key | Value |
|-----|-------|
| `image_name` | The photograph's path relative to its workspace directory, with `/` between its components, under the image-name rule of the `.sfmr` format's [`images/names.json.zst`](sfmr-file-format.md#imagesnamesjsonzst), which keeps the name inside the workspace on every platform. Two observations may name the same image. |
| `keypoint_xy` | `[x, y]`, two finite numbers, each the nearest 32-bit float to the value written: where the photograph sees the patch's centre, in pixels. |
| `camera_center_xyz` | `[x, y, z]`, finite: the photograph's camera centre in world coordinates. |
| `patch_visibility_y_x` | With a `patch_surface`, `R` strings of `R` characters, each `1` where the photograph shows the patch's surface at that texel and `0` where it does not (the texel is hidden, or excluded); `null` without one. |
| `texel_pixels_y_x_xy` | `R` rows of `R` entries: for each texel, `[x, y]`, the pixel of the photograph where the texel centre's place lands, or `null` where it lands on no pixel. |

**Texel pixels.** Each texel centre's place is on the patch as this
photograph sees it, slid onto its keypoint ([Conventions](#conventions)):
on the measured surface where `patch_surface.status` is `"measured"`, and on
the flat square otherwise. The pixel is that place projected through the
photograph's camera as the source reconstruction had it, its intrinsics and
lens distortion included; for a point at infinity, the place is a direction
and is projected from the camera centre without translation. An entry is
`null` at an excluded texel, and where the place is behind the camera,
outside its lens model's domain or off the photograph; a reader refuses a file
with a pixel at an excluded texel. A writer writes each coordinate to the
nearest hundredth of a pixel. For a fisheye or equirectangular camera, a
writer may interpolate the projection of the flat square, within `0.02`
pixels of the exact one, at a grid of 16 texels a side or more. The texel pixels hold the
camera's projection near the patch without its parameters: someone with the
photograph samples it at these pixels to draw the patch again from it.

## Encoding

- **Numbers** are JSON numbers. The writer writes each one as the shortest
  decimal that reads back to the same value: a 64-bit float for positions,
  camera centres, the half-extent and the RMS error, and a 32-bit float for
  `u`, `v`, the normal and the keypoints, which are stored in a
  reconstruction at that precision.
- **Texel pixels** are written to a hundredth of a pixel. That moves a pixel
  by at most `0.005` in each coordinate, a small share of the tenths of a
  pixel to which a keypoint locates a patch, and makes a coordinate six or
  seven characters rather than up to nine. Each texel is `[x, y]`, one row of
  `R` of them a line, so at `R = 24` an observation's texel pixels are about
  10 kilobytes, 24 lines of up to about 420 characters.
- **Visibility bits** are rows of `0` and `1` characters rather than packed
  bytes, so the mask's shape is visible in the file: 24 lines of 24
  characters at `R = 24`.
- **The bitmap** is rows of hexadecimal colours rather than nested lists of
  four numbers, about half the size, and each texel still reads as a colour.
- **The height field** is rows of integers, at most four characters each.

The writer puts each key on its own line, indented by two spaces a level, and
each row of a grid on a line of its own. A reader accepts any JSON layout of
the same values.

## What a conforming file is

A conforming file is JSON of the shape above, of version `1`, in which every
value keeps the rules this spec gives it: the counts (`R` rows of `R`
entries, `8·R` digits, at least two observations, a `reference_observation`
below their count), the finite numbers, the frame that gives a normal and
whose stated normal and half-extent agree with it, the patch surface's
rules, visibility bits exactly where there is a patch surface, a texel pixel
that is two finite numbers or `null` and `null` at an excluded texel, a
`resolution` from 1 to 1024, and the image names, unit and content
hash in their forms. A reader refuses a file that breaks one; a writer
refuses to write such a value.

A consumer that adds the patch to a reconstruction of the same photographs
matches each observation to that reconstruction's photographs by
`image_name`. The file's world coordinates need not be that reconstruction's:
the camera centres and keypoints say how far they disagree.

## Example

Parts of a file for a measured patch at `R = 24` seen by three photographs,
36 kilobytes in all, with rows and the ends of long lines cut (`…`). Its
source was edited in memory and not read from a file, so it names no content
hash:

```json
{
  "format": "sfmr-patch",
  "version": 1,
  "source": {
    "content_xxh128": null,
    "point_index": 50,
    "world_space_unit": "m"
  },
  "point": {
    "position_xyzw": [-1.1125005628964304, 0.9431072336210544, 0.26366470887092985, 1.0],
    "color_rgb": [99, 99, 99],
    "rms_reprojection_error_px": 0.1692580305759432,
    "normal_confidence": null
  },
  "patch_frame": {
    "u_halfvec_xyz": [0.043702584, -0.008993596, -0.00060813484],
    "v_halfvec_xyz": [0.006490013, 0.02930413, 0.033019964],
    "normal_xyz": [-0.1401926, -0.7267105, 0.67248625],
    "half_extent": 0.044622532011205036
  },
  "resolution": 24,
  "patch_surface": {
    "status": "measured",
    "height_codes_y_x": [
      [-128, -128, -128, -128, -128, -128, -128, -128, -128, -128, …],
      …
      [-128, -128, -128, -128, 64, 52, 38, 18, -17, -37, -50, -48, …],
      [79, 76, 73, 70, 67, 56, 42, 25, -8, -32, -48, -48, -46, …],
      …
    ]
  },
  "patch_bitmap_y_x_rgba": [
    "00000000000000000000000000000000…",
    …
    "a7b34fffaab653ffaeba57ffb3bf5dffb9c563ffbfca6bffbfc973ff…",
    …
  ],
  "reference_observation": 0,
  "observations": [
    {
      "image_name": "seoul_bull_sculpture_07.jpg",
      "keypoint_xy": [41.23178, 208.27553],
      "camera_center_xyz": [0.5418494670930969, -2.5892811170294747, 1.2862885625556988],
      "patch_visibility_y_x": [
        "000000000000000000000000",
        "000000000000000000100000",
        "000000000000011111100000",
        "000000000111111111100000",
        "000011111111111111110000",
        "111111111111111111110000",
        …
      ],
      "texel_pixels_y_x_xy": [
        [null, null, null, null, null, null, null, null, null, …],
        …
        [null, null, null, null, [39.39, 205.3], [39.84, 205.5], [40.28, 205.7], …],
        [[37.93, 205.2], [38.26, 205.29], [38.59, 205.37], [38.91, 205.46], …],
        …
      ]
    },
    …
  ]
}
```

## Implementations

The [`sfmtool-sfmr-patch-format`](../../crates/sfmtool-sfmr-patch-format/)
crate reads, writes and verifies the format and checks its rules, using the
patch surface's coding and rules from `sfmtool-sfmr-format`. It is bound for
Python as `read_sfmr_patch`, `read_sfmr_patch_metadata`, `write_sfmr_patch`
and `verify_sfmr_patch` in `sfmtool.fileio`
([fileio/sfmr_patch.rs](../../crates/sfmtool-py/src/fileio/sfmr_patch.rs)).
Saving a point or a bench track to a file and loading one as an editable
track are in [core/bench/patch-file.md](../core/bench/patch-file.md).

Every error of a reader names the file once. A failed filesystem call, or a
file whose bytes are not UTF-8, is `SfmrPatchError::IoPath`, and any other
error, such as a text that is not JSON or a broken rule, is the `source` of a
`SfmrPatchError::InFile` with the path
([archive-io-crate.md § Naming the file in an error](archive-io-crate.md#naming-the-file-in-an-error)).
`verify_sfmr_patch` returns that `IoPath` too, and returns `false` with the
reason, which does not name the file, where the text breaks the format. A
failed write is an `IoPath` that names the file.

## Version History

One line per version, newest first. This build writes and reads version 1
([Format versions](#format-versions)).

- **Version 1**: the first version.
