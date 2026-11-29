# `.sfmr` Version 18: Patch Surface

**Status:** Draft. A proposal for a file format change; nothing here is
implemented. Decided:
- version 18, a new version rather than a change of version 17 in place,
  adds one optional pair of arrays, the **patch surface**: a per-point
  **height field** and per-observation **visibility bits**. A file carries
  both or neither;
- the data is defined on the patch's own texel grid, with no reference to
  any algorithm that produces it: one signed 8-bit code per texel, `−128` for
  an excluded texel and `−127` to `127` for a height along the patch frame's
  own normal, in half-extents, on the curve `h = code · (32 + |code|) / 20193`;
- the height is `0` at the patch centre, and nothing constrains the tilt of
  the included texels;
- an observation's visibility bit at a texel says whether its photograph
  shows the patch's surface there, and is `0` at every excluded texel; the
  default row is `1` at every included texel;
- the codes are samples of the surface at the texel centres, and the surface
  between them is interpolated, bilinearly by default;
- the field's resolution is the patch bitmaps' resolution;
- in a file that carries the pair, bitmap texel `(y, x)` is the colour of the
  patch's surface at field texel `(y, x)`: the reference observation's
  photograph where that texel's place on the surface projects. With every
  height `0` this is the bitmap the format defines today;
- the pair is part of the reconstruction: it participates in the section
  hashes, and a minimal file keeps it;
- the observation readings are redefined over the included, visible texels
  of a render that follows the surface, as part of the change that implements
  this version.

Entry names, metadata keys, hash slots, the bit packing, the half-extent's
definition, and the rules and refusals marked proposed are proposals. Open questions are at the end.

Amends: [formats/sfmr-file-format.md](../formats/sfmr-file-format.md)
(version 17), under [formats/format-versions.md](../formats/format-versions.md).
Related: [masked-plane-normal-open-questions.md](masked-plane-normal-open-questions.md)
§ "Storing the per-cell heights" asks whether a normal step's per-cell heights
should be stored; that step is one possible producer of this data.
[sharper-patch-bitmap.md](sharper-patch-bitmap.md) decides that the stored
bitmap is the reference observation's render.

## Purpose

A reconstruction's 3D points can each carry a **patch**: a small square of
surface centred on the point, given by two half-extent vectors `u` and `v` in
the plane of the square, whose cross product points along the outward normal.
Version 17 treats that square as flat and wholly part of the point's surface.
Real patches are often neither: a patch on a fence post may extend past the
post's edge onto the wall behind it, a patch on a sculpture is curved, and a
branch in front of a wall may hide part of the square in some photographs.
Version 18 can store, for each patch, which texels of its square are the
surface and how far each lies above or below the flat square, and, for each
observation, which of those texels its photograph shows. The data is expensive
to obtain and cannot be regenerated cheaply from the photographs, so it is kept
wherever the patch frame is kept and is part of what the content hash
identifies.

This draft defines the stored data and what it means in space and within a
`.sfmr` file. How a producer measures it, and how an editor carries it
through a change of the patch frame, are not part of the format.

## What a file holds

Two entries and two `points3d/metadata.json` keys (names proposed):

| Entry | Shape, type | Meaning |
|---|---|---|
| `points3d/patch_heights_y_x.{N}.{R}.{R}.int8.zst` | `(N, R, R)` `int8` | Per point, one code per texel of its patch square ([The height field](#the-height-field)) |
| `tracks/patch_visibility_y_x_bits.{M}.{B}.uint8.zst` | `(M, B)` `uint8`, `B = ⌈R² / 8⌉` | Per observation, one bit per texel of its point's patch square, packed ([The visibility bits](#the-visibility-bits)) |

`N` is the point count, `M` the observation count and `R` the
`patch_surface_resolution` key. The file-structure tree gains:

```
├── points3d/
│   ├── patch_heights_y_x.{N}.{R}.{R}.int8.zst         # (Optional, version 18+, with the patch frame) per-texel height codes, −128 excluded
├── tracks/
│   ├── patch_visibility_y_x_bits.{M}.{B}.uint8.zst    # (Optional, version 18+, with the height field) per-texel visibility bits, packed
```

`int8` is an element type the container defines; the list of types a `.sfmr`
file uses gains it.

```json
{
  "has_patch_surface": true,
  "patch_surface_resolution": 24
}
```

- **`has_patch_surface`**: whether the two entries are present. One flag for
  the pair, in `points3d/metadata.json`, as `has_uv_frames` there already
  decides whether `tracks/reference_observations` is present.
- **`patch_surface_resolution`**: `R`, or `null` without the pair. It is its
  own key because a file without bitmaps, such as a minimal file, has
  `patch_bitmap_resolution` `null`.

A writer writes both keys in every version 18 file (`false` and `null`
without the pair). A reader takes a missing flag as `false` and a missing
resolution as `null`.

## The height field

### Texels

A patch's square is cut into an `R × R` grid of **texels**, the grid of the
patch bitmap. Texel `(y, x)`, row `y` and column `x` from `0` to `R − 1`, has
its centre at the patch coordinates

```
s = (2x + 1) / R − 1        t = 1 − (2y + 1) / R
```

so columns step along `+u` and rows along `−v`, as the bitmap's do, and the
texel covers the square of side `2 / R` around that centre.

### Codes

- **`−128`: excluded.** The texel is not part of the patch.
- **`−127` to `127`: included**, at height `h(code)` half-extents along the
  patch frame's normal, where

  ```
  h(code) = code · (32 + |code|) / 20193
  ```

`h(±127) = ±1` exactly (`127 · 159 = 20193`). The step between neighbouring
codes is `(33 + 2|code|) / 20193` half-extents, from the smaller code's
magnitude: about `0.00163` between `0` and `1`, and `0.0141` between `126`
and `127`. A decoder evaluates the formula, or a 256-entry table of it.

The patch is its included texels, each displaced from the flat square by its
height. They form one surface with one height at each texel. The height is
measured along the frame's own normal and refers to nothing else: no camera,
no photograph and no viewing direction.

### Position in space

For a finite point, with `C` its Euclidean position (`(x, y, z) / w` of
`points3d/positions_xyzw`), `u` and `v` its `patch_u_halfvec_xyz` and
`patch_v_halfvec_xyz` rows, the centre of included texel `(y, x)` is

```
X(y, x) = C + s·u + t·v + h(code) · e · n
n = normalize(u × v)        e = sqrt(|u × v|)
```

`n` is the outward normal the frame defines, computed as the format spec's
§ "Derived normals" computes it, so positive heights lie on the side a
front-facing patch shows its observers. `e`, the **half-extent**, is the
square root of the area the half-vectors span (proposed); for a square frame,
`u ⊥ v` and `|u| = |v|`, it is `|u|`.

### Between texel centres

The codes are samples of the surface at the texel centres, and the surface
between them is interpolated. Bilinear interpolation in `(s, t)` is the
default reading; a consumer may sample with another reconstruction filter
where that suits it, as it may when it samples the bitmap's colour. A point
whose nearest texel is excluded is not on the surface (proposed).

### Which texels are included

- **The centre.** The point is on its surface, so the height at the patch
  centre `(s, t) = (0, 0)` is `0`, to within the coding step. The **centre
  texels** are the four texels around the centre at an even `R` (rows and
  columns `R/2 − 1` and `R/2`) and the middle texel at an odd `R`; at least
  one is included in any patch that has an included texel, and the centre
  height is the mean of the included centre texels' heights, which is what
  bilinear interpolation gives there.
- **An occluder or another surface** in front of or behind the patch is
  excluded, even where its height is in range and it touches the included
  region in the grid, unless it is the same surface, continuous with the
  included region: it could hide the continuous surface that other views see
  around it. Where some views see the continuous surface behind an occluder,
  the field holds that surface's height there, and the visibility bits of the
  views the occluder hides are `0` there.
- **A texel that could not be measured** is stored as included, at a height
  that continues its neighbours', or as excluded. No per-texel confidence is
  stored.
- **A patch whose every texel is excluded** says that no surface around the
  point is known. A consumer draws and scores no texel of it.

How a producer decides any of these, continuity among them, is its own
choice.

### Encoding a height

A writer stores the nearest code to the height it means, a tie going to the
smaller magnitude; a height outside `[−1, 1]` cannot be stored. "Nearest" is
exact in integers: the midpoint between `h(k)` and `h(k + 1)`, `k ≥ 0`, is
`(2k² + 66k + 33) / 40386`, so the magnitude of the code of `h` is the number
of `k` in `0 … 126` with `2k² + 66k + 33 < 40386 · |h|`, the product taken in
binary64.

**Why this curve.** These are estimates from the geometry. A height error
`δ` moves a texel's render by about `δ · E · sin θ` pixels, `E` the
half-extent in the photograph's pixels and `θ` the angle between the ray and
the normal: 0.07 pixel for `δ = 0.005`, `E = 20` and 45°. Near zero, where a
nearly flat patch's heights lie, the curve's step is 0.00163 half-extents,
against 0.0079 for a linear code over `±1`. The range `±1` covers relief and
moderate curvature: a sphere of radius two half-extents lies
`2 − √2 ≈ 0.59` below the tangent plane at the patch's corner.

## The visibility bits

Each observation has one bit per texel of its point's patch square, on the
same texel grid:

- **`1`**: this observation's photograph shows the patch's surface at this
  texel.
- **`0`**: it does not: an occluder hides it, it falls outside the photograph,
  or the view is unusable there for any other reason.

The bit is `0` at every excluded texel. The default row, which a writer with
no visibility information writes and a new observation starts with, is `1`
at every included texel.

**Packing (proposed).** Row `j` holds observation `j`'s bits in texel order
`i = y · R + x`; bit `i` is bit `i mod 8` of byte `⌊i / 8⌋`, bit 0 the least
significant. When `R²` is not a multiple of 8 the bits after `R² − 1` are
padding and are `0`. The rows are parallel to the other `tracks/*` columns,
sorted by `(point_indexes, image_indexes)`.

## Within a `.sfmr` file

- **The point and its frame.** The field is stated in the patch frame's
  coordinates. A change to the frame (moving the point off its surface,
  resizing, turning or reversing the frame) changes what every stored code
  means. Presence is a property of the file: it carries both arrays for every
  point, or neither. In a file that carries them, a writer that changes one
  point's frame stores, in that point's row and its observations' rows,
  either what the new frame's patch is or the default (every texel included
  at height `0`, every texel's bit `1`); a file that carries no pair is
  unaffected. For example, reversing the normal negates every height, keeps `−128`,
  and moves the texels with the reversed axes so each keeps its place in
  space. How a writer computes new arrays is not part of the format.
- **The patch bitmap.** Field texel `(y, x)` and bitmap texel `(y, x)` are
  the same texel of the same surface. Bitmap texel `(y, x)` is the colour of
  the patch's surface there: the reference observation's photograph sampled
  where the texel's place in space projects, the position
  [Position in space](#position-in-space) gives, with its height, on the
  patch re-anchored on the reference's keypoint as the format spec re-anchors
  the square; not where the flat square's point at `(s, t)` projects. With
  every height `0` that is the bitmap the format spec defines, so a file
  without the pair, or with default rows, holds the bitmaps it holds today. A
  writer that fills the bitmap by rendering through the flat square stores an
  approximation of it. At an excluded texel no colour is defined: a writer
  stores alpha `0` there, the format's mark for a sample that carries no
  data, and a reader reads no colour there whatever the bytes hold
  (proposed); no file is refused for those bytes. This defines a bitmap that
  is its reference observation's render; a bitmap beside a reference of
  `-1`, which the format spec says is not the render of one of the point's
  observations, keeps the meaning the format spec gives it.
- **The reference observation.** Its visibility bits, like any
  observation's, say at which texels its photograph shows the patch's
  surface, and so at which texels the bitmap has a colour from it. What the
  bitmap holds at an included texel whose bit is `0` is open
  ([Filling the stored bitmap](#open-questions)).
- **Keypoints.** An observation's keypoint is where the patch centre is seen
  in its photograph. The centre is on the surface at height `0`, so the
  keypoint's meaning is unchanged.
- **The observation readings.** See
  [The observation readings](#the-observation-readings).
- **Points at infinity.** For `w = 0` the patch is a region of the sphere of
  directions with its normal fixed at `−d`, texel `(y, x)` the direction
  `d + s·u + t·v` with `d` the point's `(x, y, z)`; a displacement along the
  normal has no meaning, so only exclusion carries meaning and every included
  texel holds `0`.
- **Points without a patch.** A point whose `u` is zero, or whose frame gives
  no normal, has no patch surface; it stores zero rows in both arrays, which
  are not read (proposed).

## Validity

The presence rules of the format spec's § "Per-point patch frame" gain one:
**the patch surface requires the patch frame**. A writer refuses to write,
and a reader and a verifier refuse, a file where:

- `has_patch_surface` is `true` without `has_uv_frames`;
- the flag is `true` and either entry is missing, or `false` and either is
  present;
- with the flag `true`, `patch_surface_resolution` is not a positive integer
  equal to the `R` of the height entry's name, or `B` is not `⌈R² / 8⌉`;
  with the flag `false`, it is present and not `null`;
- `has_patch_bitmaps` is `true` and `patch_surface_resolution` differs from
  `patch_bitmap_resolution`;
- a visibility bit is `1` at an excluded texel, or a padding bit is `1`, so
  that equal content has equal bytes;
- a point with a patch has an included texel and no included centre texel,
  since the point would not lie on its surface (proposed);
- a point at infinity holds a code other than `0` or `−128`, which has no
  meaning (proposed).

A version 16 or 17 file that carries either entry or either key is refused,
since no writer of those versions wrote them. The bitmap's bytes are not
checked against the field: its value at an excluded texel is not read, and
no rule refuses it (proposed).

## Hashes and minimal files

Both entries participate in their section hashes when present, in their
lexicographic slots: `patch_heights_y_x` in `points3d_xxh128` after
`patch_bitmaps_y_x_rgba` (after `normal_confidence`, or `metadata.json`
without it, when the bitmaps are absent) and before `patch_u_halfvec_xyz`;
`patch_visibility_y_x_bits` in `tracks_xxh128` after `observation_counts` and
before `plain_bitmap_zncc_deficit` (before `point_indexes` without the
readings). `points3d/metadata.json`, which carries the keys, is already
hashed.

A minimal file keeps the pair and its resolution key and drops the bitmaps,
which a later render rebuilds at the field's resolution.

Because the pair is part of the reconstruction, the naming rule `AGENTS.md`
gives for checked-in ground-truth files applies: a ground truth whose patch
surface changes is written as a new `_vNN` file, while rewriting a file at
version 18 with no patch surface keeps its name.

## Older versions

The current version becomes 18 and the oldest version read stays 16. A
version 16 or 17 file has no patch surface: it reads with `has_patch_surface`
`false`, and a consumer treats each patch as the default, every texel
included at height `0` and every texel's visibility bit `1`.
`sfm ws upgrade` rewrites it by loading and saving, which writes version 18
without the pair.

Version 17 is unreleased (sfmtool 0.4.1 writes version 16), but one
checked-in file, `seattle_backyard_ground_truth_v01.sfmr`, and the
development builds that wrote it are at version 17; a change in place would
leave them reading the pair as absent and dropping it on a re-save, so the
change takes a new version.

## The observation readings

The format spec defines each observation's readings (its ZNCC
self-similarity ellipse, the angle, tilt and zoom of its render, and its
plain and blur-matched scores against the stored bitmap) on its `R × R`
render through the point's flat patch re-anchored on its keypoint. It says
the stored bitmap's alpha is `0` on samples off the reference observation's
photograph, and does not say which samples of an observation's render a
reading covers where part of the patch falls outside that observation's
photograph. This repository's readers leave out samples without data
([zncc-self-similarity-radius.md](../core/patch/zncc-self-similarity-radius.md),
[blur-matched-zncc.md](../core/patch/blur-matched-zncc.md) § "Scores against
the stored bitmap"). With the patch surface the readings are redefined
(decided) to be taken over the included texels the observation's bits mark
visible, on a render that follows the surface. Their scores are against the
stored bitmap, which in such a file is the surface's colour as the reference
observation shows it ([Within a `.sfmr` file](#within-a-sfmr-file)). This
draft does not design them.

## Size

Raw, `R²` bytes per point and `⌈R² / 8⌉` per observation: 576 and 72 at
`R = 24`, 144 and 18 at `R = 12`.

**Measured.** zstd at level 3, each array compressed whole, `R = 24`. The
fields are what one run of the
[masked-plane normal](../core/bench/masked-plane-normal.md) step gave for
each point, mapped to texels (cells on the plane, or continuous with it,
included at their heights; the rest excluded), with the visibility bits `1`
at every included texel, so the numbers describe that step's output today,
not a limit of the format. The points are all those of
`seoul_bull_sculpture_ground_truth_v02`, `kerry_park_ground_truth_v02`,
`dino_dog_toy_ground_truth_v01` and `seattle_backyard_ground_truth_v01`, and
a 300-point sample of a reconstruction of 38,853 points with patch bitmaps,
made from 4K photographs.

| | seoul_bull | kerry_park | dino_dog_toy | seattle_backyard | 38,853 points |
|---|---|---|---|---|---|
| Height array, bytes per point | 289 | 317 | 407 | 390 | 340 |
| Current file, bytes per point | 201 (minimal) | 312 (minimal) | 496 (minimal) | 302 (minimal) | with bitmaps |
| The pair, as a share of the current file | +154% | +110% | +89% | +137% | about +20% |

- A file of default patches stores the height array in under 0.1 byte per
  point; the measured exclusions with every height `0`, in 28 to 52.
- The visibility array, `1` at every included texel, took 1.7 to 8.7 bytes
  per observation.
- A measured field takes 67% to 84% of its raw 576 bytes: its heights vary
  at the scale of a texel. A reversible filter that predicts each code from
  its neighbours, before zstd, made the array 17% to 26% smaller on the four
  ground truths and about 3% on the large reconstruction; it is not proposed.
  Smoother heights would cost less; that is not measured.
- In the mapping, 0.7% to 20% of the patches had a height out of range, and
  up to 18% on the large reconstruction no included centre texel; those were
  stored as the default. The curve's round-trip error on the measured heights
  was at most 0.0069 half-extents (RMS 0.0009 to 0.0015).

At `R = 24` the pair roughly doubles a minimal file when every patch carries
a measured field.

## Squares larger than their surface

This follows from the definition; it is neither a rule nor a plan. A patch
is the included texels of its square, so its square need not fit inside its
surface: a larger square with excluded texels can describe an oblong or
asymmetric region of the surface. Producing such masks depends on generating
masks and normals together well enough, which does not exist yet. Nothing in
the arrays changes for it. It affects three things:

- **The half-extent no longer measures the patch's size.** A consumer that
  uses `e` as the patch's scale needs a size derived from the included
  texels.
- **Coarser texels and height steps.** At the same `R` a larger square has
  larger texels on the surface and, since heights are in half-extents,
  coarser height steps in world units.
- **The centre texels stay included.** The square stays centred on the
  point, so an asymmetric region can reach far to one side of the point but
  must contain a centre texel.

## A consumer: the viewer's point style

SfM Explorer's point style today is Dots or Patches (`PointStyle::Dots`,
`PointStyle::Patches`; `point_style` `"dots"` or `"patches"` on
`set_reconstruction_display` and in `get_scene`), Patches drawing each point
that has a patch as its flat, textured square
([gui/scene-graph.md](../gui/scene-graph.md#point-style)). The viewer is
planned to offer Dots, Squares and Patches: Squares draws what Patches draws
today, and Patches draws each patch as its included texels displaced by
their heights. The existing style name and its wire value then change
meaning, which the viewer's own spec will have to settle; a file of default
patches draws the same under both.

## What the implementing change owes

As [format-versions.md § What a version change consists of](../formats/format-versions.md#what-a-version-change-consists-of)
lists, landed together:

1. `SFMR_FORMAT_VERSION` becomes 18, with a gate constant for the patch
   surface, as `MEASUREMENTS_FORMAT_VERSION` is for `measurements/`.
2. The writer writes version 18, both keys always and the entries with the
   pair, refuses what [Validity](#validity) refuses, and has the encoder in
   the format crate.
3. The reader accepts versions 16 to 18, reads a version 16 or 17 file
   without the pair, and validates a version 18 file in the format crate;
   `verify_sfmr` checks the same.
4. `sfm ws upgrade` converts version 16 and 17 files by load and save.
5. Tests: reading version 16 and 17 files; refusing versions 15 and 19; each
   refusal in [Validity](#validity); the encoder's codes at the midpoints, `0`
   and `±1`; a round trip of the pair; the bit order and padding.
6. No checked-in file is rewritten. The checked-in `.sfmr` files stay at
   the version they hold, which the reader in item 3 still reads, as
   [format-versions.md § What a version change consists of](../formats/format-versions.md#what-a-version-change-consists-of)
   item 6 and [§ Dropping a version](../formats/format-versions.md#dropping-a-version)
   say, until the reader is about to stop accepting that version or a file
   needs the patch surface stored.
7. The format spec: the tree lines, the entries, the keys, the presence
   rule, the hash slots, the minimal-file rule, the current version in
   § "Format versions" and in
   [format-versions.md § Where the versions are](../formats/format-versions.md#where-the-versions-are),
   a "Version 17 → Version 18" subsection, `int8` in the element types, and a
   Version History line:

   > **Version 18**: adds the optional patch surface, `points3d/patch_heights_y_x`
   > (per-texel height codes on the curve `h = code · (32 + |code|) / 20193`,
   > `−128` excluded) and `tracks/patch_visibility_y_x_bits` (per-observation,
   > per-texel visibility bits), present together, flagged by
   > `has_patch_surface` with `patch_surface_resolution` in
   > `points3d/metadata.json`.

8. The Python surface in `sfmtool.fileio` with the same I/O shape as the
   other columns, the in-memory reconstruction's columns and read-only
   getters, and `clone_with_changes`.
9. The format spec's § "`points3d/patch_bitmaps_y_x_rgba`" and
   § "`tracks/reference_observations`": the bitmap redefined as the colour of
   the patch's surface at each texel, as
   [Within a `.sfmr` file](#within-a-sfmr-file) says, with alpha `0` at an
   excluded texel. A version 16 or 17 file's bitmaps are unaffected, since
   its fields read as the default.
10. The observation readings redefined, in the format spec and their writers,
   over the included, visible texels against the render that follows the
   surface, with the samples a reading covers stated in the format spec,
   including those off the photograph, and what
   `observation_reading_options` records about the render.
11. Every writer in the repository that changes a patch frame writes arrays
    that hold the new frame's patch, the default, or no pair
    ([Within a `.sfmr` file](#within-a-sfmr-file)).
12. Glossary entries for **patch surface**, **height field**, **excluded
    texel** and **visibility bits**, and the release notes line.

## Open questions

- **Filling the stored bitmap.** The bitmap is the patch's surface as the
  reference observation's photograph shows it, and the included texels the
  reference does not see, where its visibility bit is `0`, have no colour
  from it. What the bitmap holds there is open: no colour (alpha `0`, as off
  the photograph), or a colour from an observation that does see the texel.
  A fill changes what the bitmap is, which the format spec defines as the
  reference observation's render alone, so it needs that definition changed,
  and perhaps a way to mark the filled texels (the alpha channel, or the
  reference's bits).
- **No per-texel confidence.** A texel that continues its neighbours and a
  measured one look the same. Whether a consumer needs to tell them apart is
  open.
- **Only the patch's own square is stored.** A producer that reads a wider
  square, as the masked-plane normal reads one three times as wide, gets back
  only the central part on a later run. Whether that matters is not
  measured.
