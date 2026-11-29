# `.sfmr` Version 18: Patch Surface

**Status:** Draft. A proposal for a file format change; nothing here is
implemented. Decided:
- version 18 adds one optional pair of arrays, the **patch surface**: a
  per-point **height field** and per-observation **visibility bits**, which
  together say which part of a patch's square is the surface and where that
  surface lies. A file carries both arrays or neither;
- the definition names no algorithm and no cell grid of one. Its granularity
  is the patch's own texel grid, one signed 8-bit code per texel, `−128` for
  an excluded texel and `−127` to `127` for a height along the patch frame's
  own normal, in fractions of the patch half-extent, on the curve
  `h = code · (32 + |code|) / 20193`;
- the height is `0` at the patch centre, and there is no rule on the tilt of
  the included texels;
- the visibility bit of an observation at a texel says whether that
  observation's photograph shows the surface there, and is `0` at every
  excluded texel. A new observation's bits are `1` at every included texel,
  and so are the bits a writer with no visibility information writes;
- the field's grid resolution is the patch bitmaps' resolution: a file with
  bitmaps holds both at one `R`;
- the change is a new version, 18, not a change of version 17 in place;
- a resampling edit whose result the format cannot hold stores the flat
  default for that patch ([Fallback for a resampling edit](#fallback-for-a-resampling-edit));
- turning the patch's normal resamples the field: the old field is formed
  into a surface and read again along the new normal, and a new texel where
  the old surface gives no value is excluded ([Turning the normal](#turning-the-normal));
- the observation readings are redefined to be taken over the included,
  visible texels of a render that follows the surface, as part of the change
  that implements this version ([The observation readings](#the-observation-readings));
- the pair cannot be regenerated cheaply from the photographs, so it is part
  of the reconstruction: it participates in the section hashes, and a minimal
  file keeps it.

Because the pair is part of the reconstruction, the naming rule `AGENTS.md`
gives for the checked-in ground-truth files applies to it: the `_vNN` in such
a file's name versions the reconstruction it holds, so a ground truth whose
patch surface changes is written as a new `_vNN` file, while rewriting a file
at version 18 with no patch surface keeps its name.

Everything else below is proposed, and marked so where it is a detail of the
format: entry names, metadata keys, hash slots, the encoding's refusal and
tie rule, the centre rule, the editing rules, the interpolation rule and the
treatment of points at infinity. The questions still open are in
[Open questions](#open-questions).

Amends: [formats/sfmr-file-format.md](../formats/sfmr-file-format.md)
(version 17), under the rules of
[formats/format-versions.md](../formats/format-versions.md).

Related drafts: [masked-plane-normal-open-questions.md](masked-plane-normal-open-questions.md)
§ "Storing the per-cell heights" asks whether a normal step's per-cell
heights should be stored, which this draft answers with a general surface
that such a step can write;
[two-tier-patch-density.md](two-tier-patch-density.md) proposes two patch
resolutions; [sharper-patch-bitmap.md](sharper-patch-bitmap.md) decides what
the stored bitmap is.

## Purpose

A reconstruction's 3D points can each carry a **patch**: a small square of
surface centred on the point, given by two half-extent vectors `u` and `v`
in the plane of the square, whose cross product is the outward normal. The
patch is used to render each photograph that sees the point onto a common
grid, so that the views can be compared, aligned and scored. Version 17
treats that square as flat and as wholly part of the point's surface. Real
patches are neither: a patch on a fence post may extend past the post's
edge onto the wall behind it, a patch on a sculpture is curved, and a branch
in front of a wall may hide part of the square in some photographs and not
in others. Version 18 stores, for each patch, which texels of its square are
the surface and at what height above the flat square each one lies, and, for
each observation, which of those texels its photograph shows. A consumer can
then render a view along the surface instead of the flat square, and leave
out what is not the surface or is hidden from that view.

The data is expensive to obtain: it comes from comparing several aligned
views of the patch, which needs the photographs and many renders. The colour
of a patch bitmap, by contrast, is one render of one photograph. So the
patch surface is kept wherever the patch frame is kept, including in a
minimal file, and it is part of what the file's content hash identifies.

## What a file holds

Version 18 adds two entries and two `points3d/metadata.json` keys (names
proposed):

| Entry | Shape, type | Meaning |
|---|---|---|
| `points3d/patch_heights_y_x.{N}.{R}.{R}.int8.zst` | `(N, R, R)` `int8` | Per point, one code per texel of its patch square: `−128` excluded, otherwise a height ([The height field](#the-height-field)) |
| `tracks/patch_visibility_y_x_bits.{M}.{B}.uint8.zst` | `(M, B)` `uint8`, `B = ⌈R² / 8⌉` | Per observation, one bit per texel of its point's patch square, packed: `1` where the observation's photograph shows the surface ([The visibility bits](#the-visibility-bits)) |

`N` is the point count, `M` the observation count and `R` the
`patch_surface_resolution` key below. The file-structure tree of the format
spec gains two lines:

```
├── points3d/
│   ├── patch_heights_y_x.{N}.{R}.{R}.int8.zst         # (Optional, version 18+, with the patch frame) per-texel height codes, −128 excluded
├── tracks/
│   ├── patch_visibility_y_x_bits.{M}.{B}.uint8.zst    # (Optional, version 18+, with the height field) per-texel visibility bits, packed
```

`int8` is an element type the container already defines; the list of types a
`.sfmr` file uses gains it.

## The height field

### Texels

A patch's square is cut into an `R × R` grid of **texels**, the same grid the
patch bitmap uses. Texel `(y, x)`, row `y` and column `x`, both from `0` to
`R − 1`, has its centre at the patch coordinates

```
s = (2x + 1) / R − 1        t = 1 − (2y + 1) / R
```

so columns step along `+u` and rows along `−v`, as the bitmap's do, and the
texel covers the square of side `2 / R` around that centre. On the flat
square, the centre of texel `(y, x)` is the world point
`center + s·u + t·v`, with `center` the point's position.

### What a code says

Each texel holds one `int8` code:

- **`−128`: excluded.** The texel is not part of the patch.
- **`−127` to `127`: included, at height `h(code)`.** The texel is part of
  the patch, displaced from the flat square along the patch frame's own
  normal by `h(code)` half-extents.

The patch is its included texels, each at its height. The included texels
form one surface with a single height at each texel. The definition reads
nothing outside the patch frame: no camera, no photograph and no viewing
direction.

For a finite point (`w ≠ 0`), the surface point of an included texel is

```
X(y, x) = center + s·u + t·v + h(code) · e · n
n = normalize(u × v)         e = sqrt(|u × v|)
```

`n` is the outward normal the frame defines, computed as the format spec's
derived normal is, and positive heights lie on the side `n` points to, the
side a front-facing patch shows its observers. `e`, the **half-extent**, is
the square root of the area the two half-vectors span (proposed); for a
square frame, with `u ⊥ v` and `|u| = |v|`, it is `|u|`.

A point with no patch (its `u` is zero) or with a degenerate frame (`u × v`
gives no normal) stores a zero row, and its row is not read (proposed; a zero
row is "every texel included at height 0", the same row a point with a flat,
fully included patch stores).

For a point at infinity (`w = 0`) the patch is a region of the sphere of
directions and its normal is fixed at `−d`, so a displacement along the
normal changes the length of a direction rather than where it points, and
has no meaning for the scene. A writer stores height `0` at every included
texel of such a point; only which texels are excluded carries meaning there.
A reader and a verifier refuse a file where a point at infinity has a code
other than `0` or `−128` (proposed: refusing rather than ignoring keeps one
set of bytes for one meaning, as the rule on visibility bits at excluded
texels does, and the check reads only the rows of points at infinity).

### The curve

```
h(code) = code · (32 + |code|) / 20193        for code in −127 … 127
```

`h(±127) = ±1` exactly, since `127 · 159 = 20193`. The step between
neighbouring codes is `(33 + 2|code|) / 20193` half-extents, from the smaller
code's magnitude: `33 / 20193 ≈ 0.00163` between `0` and `1`, and
`285 / 20193 ≈ 0.0141` between `126` and `127`. The curve is a polynomial,
fine near zero and coarser further out, and a decoder evaluates it exactly,
with no transcendental function; in practice it is a 256-entry table indexed
by the byte.

The continuous inverse is

```
c(h) = sign(h) · (−16 + sqrt(256 + 20193 · |h|))
```

### Encoding

The stored bytes are what the hash covers, so the same height encodes to the
same byte on every platform. The code of a height `h` is the code whose
decoded height is nearest `h`, with a tie going to the code of smaller
magnitude. It is computed exactly from integer midpoints, because the
midpoint between `h(k)` and `h(k + 1)`, for `k ≥ 0`, is
`(2k² + 66k + 33) / 40386`:

1. Refuse `h` that is not finite, or whose magnitude is over `1`
   (proposed: an encoder does not clamp; what a writer that edits does with
   a height out of range is in [Rules for writers that edit](#rules-for-writers-that-edit)).
2. Compute `a = 40386 · |h|` in IEEE binary64, from `h` converted exactly to
   binary64. The product is correctly rounded, so it is the same on every
   platform.
3. The code's magnitude `m` is the number of integers `k` in `0 … 126` with
   `2k² + 66k + 33 < a`. Each `2k² + 66k + 33` is an integer below `2^53`, so
   the comparison is exact.
4. The code is `m` with the sign of `h` (`0` for `m = 0`).

The magnitude is also `⌈(−33 + sqrt(1023 + 2a)) / 2⌉`, kept within `0 … 127`,
which an encoder may compute first and then correct by step 3's comparison
against the two neighbouring midpoints; step 3 defines the answer. Over `10^5`
random heights in `[−1, 1]` the count, the nearest code with ties to the
smaller magnitude, and the closed form agree.

No midpoint is a binary64 value, so the rule gives the nearest code exactly
only when the product of step 2 is exact. It is for a `float32` height (24
bits of significand times a 16-bit integer). For a `binary64` height just
above a midpoint, within half a unit in the last place of `a`, the product
can round onto the midpoint's integer and step 3 then gives the smaller
code; this happens at the `binary64` value nearest many of the midpoints. The result is still the same on every platform.

### Why a curve, and why these numbers

These are estimates from the geometry, not measurements.

- **Precision near zero.** A height error `δ` half-extents moves a texel's
  render in a photograph by about `δ · E · sin θ` pixels, `E` the patch's
  half-extent in that photograph's pixels across the line of sight and `θ`
  the angle between the view's ray and the normal. For a 20-pixel
  half-extent seen at 45°, an error of 0.005 half-extents is 0.07 pixel. The heights of a nearly flat patch, the common case, lie near zero,
  where the curve's step is 0.00163 half-extents, so its rounding error is
  under 0.0009. A linear code over `±1` would have a step of
  `2 / 254 ≈ 0.0079` everywhere.
- **Range.** `±1` half-extent covers surface relief and moderate curvature: a
  sphere whose radius is two half-extents lies `2 − √2 ≈ 0.59` half-extents
  below the tangent plane at the patch's corner. A larger height is far from
  the plane the patch frame describes, and a patch that needs one has a
  frame that fits its surface badly.
- **Coarser far out.** A texel far off the plane is at a height whose own
  uncertainty is larger, so the 0.0141 step at the top of the range costs
  little.

### Gauge

The height is `0` at the patch centre, since the patch's plane passes through
the point.

**The centre texels (proposed).** The patch centre is `(s, t) = (0, 0)`. With
an even `R` it lies on the corner shared by four texels, rows and columns
`R/2 − 1` and `R/2`; with an odd `R` it is the centre of texel
`((R − 1)/2, (R − 1)/2)`, and that one texel is the centre texel. The point
lies on its patch, so in every stored patch that has any included texel at
least one centre texel is included. The **centre height** is the mean of the
decoded heights of the included centre texels, which is what the
[interpolation rule](#interpolation-proposed) gives at `(0, 0)`: bilinear
weights at the shared corner are equal, and the weights of excluded texels
are dropped and the rest renormalised. With an even `R` the centre is equally
near the four centre texels, and by that rule's handling of a point equally
near several texels the centre is on the surface when any centre texel is
included. After rounding, the centre height is
`0` to within the coding step, and a reader does not refuse a file over its
value. A reader and a verifier refuse a file in which a point with a stored,
non-degenerate patch has an included texel and no included centre texel. A
point whose every texel is excluded is accepted; it says the writer found no
surface around the point, and a consumer draws and scores no texel of it.

No rule constrains the tilt of the included texels: the heights may have a
net slope across the square. Which texels constrain the patch's normal is
the decision of whatever step sets the normal; a relief on a fence, for
example, is part of the surface but should not pull the fence's normal.

### What is excluded

- **A texel that could not be measured** is stored as included, at a height
  interpolated from its neighbours, or as excluded. No per-texel confidence
  is stored.
- **An occluder or another surface** in front of or behind the patch is
  excluded, even where its height is in range and it touches the included
  region in the grid, unless it is the same surface, continuous with the
  included region: it could hide the continuous surface that other views see
  around it. Where some views see the continuous surface behind an occluder,
  the field holds that surface's height there, and the visibility bits of the
  views the occluder hides are `0` there.
- **How a writer decides continuity** is its own choice, not a rule of the
  format. One such choice bounds the height jump between neighbouring
  texels so that the strip a jump hides, over the viewing angles of the
  point's observations, is narrower than a texel.

## The visibility bits

Each observation has one bit per texel of its point's patch square, on the
same `R × R` texel grid, not on the photograph's pixels:

- **`1`**: this observation's photograph shows the patch's surface at this
  texel.
- **`0`**: it does not. The surface is hidden by an occluder, lies outside the
  photograph, or the view is unusable there for any other reason.

The bit is `0` at every texel the height field excludes, so two files that
hold the same surface and the same visibility hold the same bytes. A new
observation's row is `1` at every included texel. A writer that has no
visibility information writes that row. A point with no patch stores zero
rows for its observations (proposed).

**Packing (proposed).** Row `j` holds observation `j`'s bits in texel order
`i = y · R + x`. Bit `i` is bit `i mod 8` of byte `⌊i / 8⌋`, bit 0 the least
significant. A row is `B = ⌈R² / 8⌉` bytes; when `R²` is not a multiple of 8
the bits after `R² − 1` in the last byte are padding and are `0`. At `R = 24`
and `R = 12`, `R²` is a multiple of 8 and there is no padding.

The rows are parallel to the other `tracks/*` columns: sorted by
`(point_indexes, image_indexes)`, and permuted with them by a writer that
sorts. Removing an observation removes its row.

## Presence, resolution and metadata

### Presence

The two entries are present together or not at all. Both need the patch
frame: a height or a visibility bit is defined on the square `u` and `v`
span.

Two keys in `points3d/metadata.json` (proposed):

```json
{
  "has_patch_surface": true,
  "patch_surface_resolution": 24
}
```

- **`has_patch_surface`**: whether `points3d/patch_heights_y_x` and
  `tracks/patch_visibility_y_x_bits` are present. One flag for the pair,
  since one without the other is not allowed. It lives in
  `points3d/metadata.json`, though one of the two entries is in `tracks/`,
  as `has_uv_frames` there already decides whether
  `tracks/reference_observations` is present.
- **`patch_surface_resolution`**: the field's `R`, or `null` when
  `has_patch_surface` is `false`. It is a key of its own because a file
  without bitmaps, such as a minimal file, has `patch_bitmap_resolution`
  `null` and still needs to say the field's `R`.

A writer writes both keys in every version 18 file (`false` and `null` when
the pair is absent), as it writes every other `points3d/metadata.json` flag. A
reader takes a missing flag as `false`.

The presence rules of the format spec's § "Per-point patch frame" gain one:
**the patch surface requires the patch frame**. A writer refuses to write,
and a reader and a verifier refuse a file whose flags state,
`has_patch_surface` without `has_uv_frames`. A reader and a verifier also
refuse a file where:

- the flag is `true` and either entry is missing, or the flag is `false` and
  either entry is present;
- with the flag `true`, `patch_surface_resolution` is missing, not a
  positive integer, or does not
  match the `R` in the height field's entry name, or `B` in the visibility
  entry's name is not `⌈R² / 8⌉`;
- with the flag `false` or missing, `patch_surface_resolution` is present
  and not `null` (proposed: a missing key is accepted there and read as
  `null`, as a missing flag is read as `false`);
- `has_patch_bitmaps` is `true` and `patch_surface_resolution` differs from
  `patch_bitmap_resolution`;
- a visibility bit is `1` at a texel the height field excludes, or a padding
  bit is `1` (proposed: these make the bytes canonical, so the check is
  cheap and keeps equal content equal).

### The resolution

The field's resolution is the bitmaps' resolution (decided): when a file
has patch bitmaps, `patch_surface_resolution` equals
`patch_bitmap_resolution`, and each texel of the field is a texel of the
bitmap. The field's cost at that resolution is in
[Measured size](#measured-size).
A file holds every point's field at the one `R`, as it holds every bitmap at
one `R`.

When bitmaps are added to a file that has the patch surface but no bitmaps
(proposed): a writer renders them at `patch_surface_resolution` by default,
so the two agree with nothing resampled. A writer asked for another
resolution resamples the height field to it by the
[interpolation rule](#interpolation-proposed), takes each new texel's
exclusion and visibility bits as
[Exclusion and bits from the old grid](#exclusion-and-bits-from-the-old-grid-proposed)
says, and writes the new `R` to both keys, with the
[fallback for a resampling edit](#fallback-for-a-resampling-edit)
where the result has an included texel but no included centre texel. The field's resolution is not tied to
`tracks/metadata.json`'s `observation_reading_options.resolution`, which
records the renders the readings were taken on.

## Hashes

Both entries participate in their section hashes when present, each in its
lexicographic slot (proposed names, so proposed slots):

- **`points3d_xxh128`**: `patch_heights_y_x` after `patch_bitmaps_y_x_rgba`
  (after `normal_confidence`, or `metadata.json` without it, when the bitmaps
  are absent; `normals_xyz` is never present beside the patch frame) and
  before `patch_u_halfvec_xyz`.
- **`tracks_xxh128`**: `patch_visibility_y_x_bits` after `observation_counts`
  and before `plain_bitmap_zncc_deficit` (before `point_indexes` when the
  readings are absent).

`points3d/metadata.json`, which carries the two keys, is already hashed, so a
file with the pair and one without it hash differently even where the pair
holds the flat, fully visible default. A writer stores the pair as it is
handed and does not drop a pair that holds only the default (proposed).

## Minimal files

A minimal file keeps the patch surface. It drops the patch bitmaps, which a
later render rebuilds from the photographs at the field's resolution, and
keeps the field and its resolution key. Like the patch frame, the field is
part of the reconstruction.

## Older versions and `sfm ws upgrade`

The current version becomes 18, and the oldest version read stays 16. A
version 16 or 17 file has no patch surface: it reads with
`has_patch_surface` `false`, and a consumer treats each patch as the flat
default, every texel included at height `0` and every visibility bit `1`. A
reader and a verifier refuse a version 16 or 17 file that carries either
entry or either key, since no writer of those versions wrote them.

`sfm ws upgrade` rewrites a version 16 or 17 file by loading and saving it,
which writes version 18 with `has_patch_surface` `false` and
`patch_surface_resolution` `null`; nothing else changes. That follows from
the reader and the writer.

Version 17 has not been released (sfmtool 0.4.1 writes version 16), so no
release's read window contains it, and the format spec's § "Version 16 →
Version 17" changed it in place twice for that reason. This change is a new
version all the same: one checked-in file,
`seattle_backyard_ground_truth_v01.sfmr`, is version 17 (the others are
version 16), and a change in place would leave that file and the development
builds that wrote version 17 reading the pair as absent and dropping it on a
re-save.

## Rules for writers that edit

The field and the bits are stated in the patch frame's coordinates, so an
edit of the frame changes what each texel's code means. These rules keep
them true (proposed, except where marked decided):

- **Moving the point with its frame** (a similarity transform, a bundle
  adjustment that moves the point but not the frame's shape) changes nothing:
  heights are fractions of the half-extent and follow the frame.
- **Resizing or sliding the patch in its plane** resamples the field onto the
  new texel centres by the interpolation rule and rescales each height by
  `e_old / e_new`, so each texel keeps its world height. Each new texel takes
  its exclusion and its bits as
  [Exclusion and bits from the old grid](#exclusion-and-bits-from-the-old-grid-proposed)
  says, and an included one its height by the interpolation rule, with the
  coordinates clamped to the old texel centres. Where the result has an
  included texel but no included centre texel, or a height that is not
  finite or whose magnitude is over `1`, the
  [fallback for a resampling edit](#fallback-for-a-resampling-edit)
  applies.
- **Restoring the gauge after a slide** (proposed). A resize keeps the centre
  where it was, but a slide moves it to a place on the stored surface whose
  height `h_c`, the centre height of the resampled field, is in general not
  `0`. The writer subtracts `h_c` from every included texel's height and
  moves the point by `h_c · e · n` along the normal, so the point stays on the
  stored surface and the field keeps its world shape. The move changes where
  the point projects, and the writer treats the keypoints as it does for any
  other move of the point. A patch with no included texel has no centre
  height; its texels stay excluded and the point does not move. Where the
  resampled field has an included texel but no included centre texel, or a
  height after the subtraction that is not finite or whose magnitude is over
  `1`, the
  [fallback for a resampling edit](#fallback-for-a-resampling-edit)
  applies.
- **Spinning the patch about its normal** turns the texel grid, and resamples
  the field and the bits the same way.
- **Reversing the normal** negates every height and leaves the excluded code.
  Since the normal is the frame's `u × v`, a reversal changes the frame's
  axes, and the texels move with them, so that each texel keeps its world
  position: negating `v` reverses the rows, for example.
- **Tilting the normal** resamples the field from the old surface along the
  new normal (decided), as [Turning the normal](#turning-the-normal) says,
  with the [fallback for a resampling edit](#fallback-for-a-resampling-edit)
  where the result has an included texel but no included centre texel, or a
  height that is not finite or whose magnitude is over `1`.
- **Converting a point between finite and infinity** sets every included
  texel's height to `0`, keeps the exclusions and keeps the bits.
- **Zeroing a point's patch frame** zeroes its rows in both arrays.
- **Adding an observation** gives it a row of `1` at every included texel
  (decided). **Removing an observation** removes its row.
  **Reordering** moves each row with its observation.
- **Removing a point** removes its height row and its observations' rows.
  **Merging two points** writes the flat default for the merged point unless
  the writer measures a new field.
- **Excluding a texel** clears that texel's bit in every observation of the
  point.
- **Setting texels directly** (proposed): an edit that excludes texels or
  writes heights, rather than resampling the field. The writer refuses an
  edit whose result excludes every centre texel while another texel stays
  included, or stores a height whose magnitude is over `1`. It refuses rather
  than writing the flat default, because replacing a deliberate exclusion
  with a fully included flat patch would store the opposite of what was
  asked. An edit that excludes every texel of a patch is allowed, since a
  reader accepts an all-excluded patch ([Gauge](#gauge)).

### Exclusion and bits from the old grid (proposed)

Every resampling edit gives each new texel its exclusion and its visibility
bits from the old texel nearest the new texel's centre, measured by the
distance between texel centres in the old patch coordinates `(s, t)`. This
holds also for a new texel whose centre lies outside the old square: it takes
its exclusion and its bits from the nearest old texel, which is one at the
old square's edge, and when it is included it takes its height by the
interpolation rule with the coordinates clamped to the old texel centres.

**Ties.** Where a new texel's centre is equally near several old texels, it
takes its exclusion and its bits from an included one among them if any is
included, and is excluded, with every bit `0`, otherwise. Among several
included candidates it takes an old centre texel ([Gauge](#gauge)) if one is
among them, and among candidates that are equally preferred the one with the
lowest row, then the lowest column, so that two writers produce the same
bytes. Ties occur, for example, where an even `R` becomes an odd one (the new
centre texel's centre is the corner of the four old centre texels), where
`R` is halved, where the half-extent doubles at an even `R`, and at an even
`R` under a spin of 45° plus a multiple of 90°.

### Fallback for a resampling edit

Decided. An edit that resamples the field can produce a patch the format cannot hold:
one with an included texel and no included centre texel, which a reader
refuses, or with an included height that is not finite or whose magnitude
is over `1`, which the [encoder](#encoding) refuses. Where it would, the writer stores the
flat default for that patch instead, every texel included at height `0`, and
the default visibility rows for its observations, `1` at every texel. Either
state says the resampled surface does not hold the point at the centre
within the field's range, so the field no longer describes the patch;
excluding only the offending texels would state that they are not the
surface, which nothing measured.

After every resampling edit (a slide, a resize, a spin, a change of `R`, a
tilt), the writer checks the result, and where it holds an included
texel but no included centre texel, or an included height that is not
finite or whose magnitude is over `1`, this fallback applies.

### Turning the normal

A tilt turns the patch frame about the point, so the normal changes. The
field is resampled from the surface it describes (decided): the old field is
formed into a surface, each included texel displaced along the old normal by
its height, and that surface is read again on the new frame's texel grid,
along the new normal. A new texel where the old surface gives no value is
excluded (decided). The details below are proposed.

**The old surface.** With the old frame `u`, `v`, normal `n` and half-extent
`e`, the old surface is the set of points `C + s·u + t·v + h(s, t) · e · n`,
`C` the point's position and `h` the old field read by the
[interpolation rule](#interpolation-proposed), defined where that rule puts
`(s, t)` on the surface and `|s|, |t| ≤ 1`. It holds one height for each
`(s, t)`.

**A new texel's line.** With the new frame `u′`, `v′`, normal `n′` and
half-extent `e′`, new texel `(y, x)` at `(s′, t′)` lies on the line
`L(λ) = C + s′·u′ + t′·v′ + λ · e′ · n′`, and its new height is the `λ` at
which the line meets the old surface. Written in the old frame,
`L(λ) − C = s(λ)·u + t(λ)·v + η(λ)·e·n`, where `s`, `t` and `η` are affine in
`λ` (a 3 × 3 solve, since `u`, `v`, `n` are independent for a frame that gives
a normal). The line meets the surface where `g(λ) = h(s(λ), t(λ)) − η(λ)` is
`0`.

**Finding the intersection.** The writer computes in binary64 and starts at
the flat intersection, the `λ₀` at which `η(λ₀) = 0`. It then iterates
`λ₍ₖ₊₁₎ = λₖ + g(λₖ) / η′`, `η′` the constant rate at which `η` grows along the
line, which is a fixed-point iteration on the height. It stops when
`|λ₍ₖ₊₁₎ − λₖ|` is under `10⁻⁶`, and after at most 32 steps. The iteration
converges where the line is steeper than the surface it crosses, which is
where a single intersection near the flat one is well defined. Two writers
produce the same bytes for a tilted patch only if they run this iteration as
written, with the same start, tolerance and step cap: another root finder
can stop at a slightly different height, which can round to another code,
or exclude a different set of texels.

**Excluded.** The new texel is excluded, with every bit `0`, where:

- the iteration does not converge within its steps, or a step leaves
  `(s, t)` outside the old square or off the old surface;
- the converged `(s, t)` is outside the old square, or not on the old surface
  by the interpolation rule;
- the line meets the surface more than once: the writer samples `g` along the
  line at the old texel spacing, over the part of the line inside the old
  square with `|η| ≤ 1`, and a second change of sign excludes the texel, since
  the surface is then not single-valued as seen along the new normal.

**Included.** Otherwise the new texel's height is `λ`, in the new
half-extents, and it takes its exclusion and its visibility bits from the old
texel under the intersection point `(s, t)`, by the
[nearest-texel rule and its ties](#exclusion-and-bits-from-the-old-grid-proposed).

**The gauge.** The line through the patch centre passes through the point,
`λ₀ = 0` there, and the old surface's height at the centre is `0` when the
old centre was on the surface, so the iteration stops at once: the centre
stays where it is. At an odd `R` that line is the centre texel's, whose
height stays `0` to within the old field's rounding. At an even `R` no
texel's line passes through the point; the new centre height, the mean of
the four centre texels' heights, is `0` for a plane and close to `0` for a
smooth surface, and is not restored afterwards. A patch with no
included texel stays all excluded. A patch whose resampled field has an
included texel and no included centre texel takes the
[fallback](#fallback-for-a-resampling-edit), as does one with a height that
is not finite or over `1` in magnitude. A tilt by an angle `a` that keeps
the half-extent changes the height of a texel `d` half-extents from the
centre, measured in the direction the normal tilts, by about `d · tan a`
half-extents (exactly that for a flat old field), so a large tilt can take
the corners past `1`.

**What a tilt leaves excluded.** A tilt excludes where the old surface gives
no value along the new normal: near the square's edge, where the turned grid
reaches past the old square, and beside steep parts of the surface. A writer
that measures the field again, such as a normal step run on the patch after
its normal has turned, may include those texels again; nothing in the field
records why a texel was excluded.

## Interpolation (proposed)

A consumer that needs the surface between texel centres, and its derivative,
reads it as follows:

- **Between included texels**, the height is bilinear in `(s, t)` over the
  four texel centres around the point.
- **Near the square's edge**, within half a texel of it, the coordinates are
  clamped to the outermost texel centres.
- **Beside an excluded texel**, the surface exists only within the included
  texels' own cells: a point whose nearest texel is excluded is not on the
  surface, and a point equally near several texels is on it when any of them
  is included, as the tie rule of
  [Exclusion and bits from the old grid](#exclusion-and-bits-from-the-old-grid-proposed)
  settles it. Elsewhere the bilinear weights of excluded texels in the
  `2 × 2` stencil are dropped and the others renormalised.
- **The derivative** is the derivative of that piecewise bilinear surface,
  which is constant along each axis within a stencil cell and jumps at the
  lines through texel centres.

## Intended consumers

These are uses, not rules of the format:

- A renderer of a patch onto a photograph's pixels moves each texel's
  sampling position, and the Jacobian it reads, by the heights, so that
  alignment and scoring compare views against a render that follows the
  surface, and leave out excluded texels.
- An alignment or score between an observation and the stored bitmap leaves
  out the texels whose visibility bit is `0`, so an occluder in one view does
  not lower its score.
- A renderer of the stored bitmap could fill the texels the reference
  observation does not see from an observation that does
  ([Open questions](#open-questions)).
- A viewer draws only the included texels of a patch.

## What the definition leads to: squares larger than their surface

This is a consequence of the definition, not a rule of the format and not a
plan. A patch is the included texels of its square, so a patch's square need
not fit inside its surface. A writer could later make squares larger and let
the excluded texels shape the patch within them, an oblong or an asymmetric
region of the surface, instead of fitting a square inside the surface. That
depends on generating masks and normals together well enough to produce such
shapes, which does not exist yet.

Nothing in the two arrays changes for it: the field already excludes any
texel of the square, and the visibility bits are already per texel. It puts
pressure on three things:

- **The half-extent no longer measures the patch's size.** A consumer that
  uses `e` as the patch's scale (to size a render, a search or a footprint)
  needs a size derived from the included texels instead.
- **Coarser texels and height steps.** A larger square at the same `R` has
  larger texels on the surface, and, since heights are in half-extents,
  coarser height steps in world units. The field's `R` is the bitmap's, so
  such a square stores its surface more coarsely; that is a consequence of
  the larger square, not a reason for the field to take another `R`.
- **The centre texels stay included.** The square stays centred on the point,
  so however the included region is shaped, it must contain a centre texel
  ([Gauge](#gauge)): an asymmetric region can reach far to one side of the
  point, but not leave the point out.

## Size

### Raw size

The raw sizes are `R²` bytes per point for the field and `⌈R² / 8⌉` bytes per
observation for the bits:

| `R` | Height field, per point | Visibility, per observation |
|---|---|---|
| 24 | 576 bytes | 72 bytes |
| 12 | 144 bytes | 18 bytes |

For scale, uncompressed:

| File | Size | Points | Observations | Raw pair at `R = 24` | Raw pair at `R = 12` |
|---|---|---|---|---|---|
| `seattle_backyard_ground_truth_v01.sfmr` | 84,935 bytes | 281 | 2,377 | 161,856 + 171,144 bytes | 40,464 + 42,786 bytes |
| `seoul_bull_sculpture_ground_truth_v02.sfmr` | 55,201 bytes | 275 | 1,220 | 158,400 + 87,840 bytes | 39,600 + 21,960 bytes |

Both files hold no bitmaps (`patch_bitmap_resolution` `null`) and record
their observation readings at resolution 24.

### Measured size

**Conditions.** zstd at level 3, each array compressed whole, at `R = 24`.
The fields are what one run of the
[masked-plane normal](../core/bench/masked-plane-normal.md) step wrote for
each point, mapped to texels by the class mapping in
[Open questions](#open-questions) § "How a cell-based normal step would
write the field", with the visibility bits `1` at every included texel. The
numbers describe what that step writes today, not a limit of the format. The
points are every point of four checked-in ground-truth files
(`seoul_bull_sculpture_ground_truth_v02`, `kerry_park_ground_truth_v02`,
`dino_dog_toy_ground_truth_v01` and `seattle_backyard_ground_truth_v01`), and a
300-point sample of a reconstruction of 38,853 points with patch bitmaps,
made from 4K photographs.

| | seoul_bull | kerry_park | dino_dog_toy | seattle_backyard | 38,853-point reconstruction |
|---|---|---|---|---|---|
| Height array, bytes per point | 289 | 317 | 407 | 390 | 340 |
| The current file, bytes per point | 201 (minimal) | 312 (minimal) | 496 (minimal) | 302 (minimal) | with bitmaps |
| The pair, as a share of the current file | +154% | +110% | +89% | +137% | about +20% |

- **Default patches.** A file whose every patch holds the flat default
  stores the height array in under 0.1 byte per point.
- **Exclusion alone.** With the measured exclusions and every height set to
  `0`, the height array takes 28 to 52 bytes per point.
- **Visibility.** With `1` at every included texel, the visibility array
  takes 1.7 to 8.7 bytes per observation.
- **Why the heights cost this much.** A patch that holds a measured field,
  rather than the flat default, takes 67% to 84% of its raw 576 bytes: the
  stored heights vary at the scale of a texel, so they compress little. A reversible filter that predicts each code
  from its neighbours, applied before zstd, made the array 17% to 26% smaller
  on the four ground truths and about 3% smaller on the large reconstruction;
  it is not proposed. A writer that stores smoother heights would pay less;
  that is not measured.
- **What the content did.** The fallback for a height out of range flattened
  0.7% to 20% of the patches, and the centre rule (no included centre texel)
  up to 18% on the large reconstruction. These shares come from mapping the
  step's heights into the field, not from tilting a stored field; how often a
  tilt reaches the fallback is not measured. The curve's round-trip error on the
  measured heights was at most 0.0069 half-extents, with an RMS of 0.0009 to
  0.0015.

At `R = 24` the pair roughly doubles a minimal file when every patch carries
a measured field.

## The observation readings

The format spec defines each observation's readings (its ZNCC
self-similarity ellipse, the angle, tilt and zoom of its render, and its plain
and blur-matched scores against the stored bitmap) on its own `R × R` render,
through the point's flat patch re-anchored on the observation's keypoint. It
says the stored bitmap's alpha is `0` on the samples that fall off the
reference observation's photograph, and it does not say which samples of an
observation's render a reading covers where part of the patch falls outside
that observation's photograph. The readings this repository writes leave out
samples without data (off the photograph, or alpha `0` in the bitmap): the
self-similarity reading reads only the samples with data, and the scores are
taken over the samples with data in both the render and the bitmap
([zncc-self-similarity-radius.md](../core/patch/zncc-self-similarity-radius.md),
[blur-matched-zncc.md](../core/patch/blur-matched-zncc.md) § "Scores against
the stored bitmap").

With a patch surface the readings are redefined (decided), as part of the
change that implements this version: each is taken over the included texels
the observation's visibility bits mark visible, on a render that follows the
surface. This draft does not design the new readings.

## What the implementing change owes

As [format-versions.md § What a version change consists of](../formats/format-versions.md#what-a-version-change-consists-of)
lists, landed together:

1. `SFMR_FORMAT_VERSION` becomes 18, with a gate constant of its own for the
   patch surface, as `MEASUREMENTS_FORMAT_VERSION` is for `measurements/`.
2. The writer writes version 18, the two keys always and the two entries when
   the pair is present, and refuses the combinations the presence rules
   refuse; the encoder of [Encoding](#encoding) lives in the format crate.
3. The reader accepts versions 16 to 18, reads a version 16 or 17 file with
   no patch surface, refuses a version 16 or 17 file carrying any of it, and
   validates a version 18 file's pair in the format crate; `verify_sfmr`
   checks the same.
4. `sfm ws upgrade` converts version 16 and 17 files by load and save.
5. Tests: reading a version 16 and a version 17 file; refusing version 19;
   each refusal of the presence rules, of a non-zero height at a point at
   infinity and of a patch with no included centre texel; the encoder's
   exact codes at the midpoints, at `±1` and at `0`, and its refusals; a
   round trip of the pair; the bit order and padding; each editing rule a writer in the
   repository applies.
6. The checked-in `.sfmr` files under `test-data/` rewritten at version 18,
   keeping their names, since a file with no patch surface holds the same
   reconstruction.
7. The format spec: the tree lines, the two entries, the two keys, the
   presence rule, the hash slots, the minimal-file rule, the current version
   in § "Format versions" and in the table of
   [format-versions.md § Where the versions are](../formats/format-versions.md#where-the-versions-are), a
   "Version 17 → Version 18" subsection, `int8` in the list of element types,
   and a Version History line:

   > **Version 18**: adds the optional patch surface, `points3d/patch_heights_y_x`
   > (per-texel height codes on the curve `h = code · (32 + |code|) / 20193`,
   > `−128` excluded) and `tracks/patch_visibility_y_x_bits` (per-observation,
   > per-texel visibility bits), present together, flagged by
   > `has_patch_surface` with `patch_surface_resolution` in
   > `points3d/metadata.json`.

8. The Python surface in `sfmtool.fileio` with the same I/O shape as the other
   columns, the in-memory reconstruction's columns and their read-only
   getters, `clone_with_changes`, and the writers' editing rules.
9. The observation readings redefined, in the format spec and in their
   writers, to be taken over the included, visible texels against the render
   that follows the surface, with the samples a reading covers stated in the
   format spec, including those off the photograph, and with what
   `observation_reading_options` records about the render
   ([The observation readings](#the-observation-readings)).
10. Glossary entries for **patch surface**, **height field**, **excluded
   texel** and **visibility bits**.
11. The release notes line.

## Open questions

- **The interpolation rule.** Bilinear with clamped edges and renormalised
  weights beside excluded texels is proposed. A renderer whose Jacobian reads
  the derivative may want a surface whose derivative is continuous
  (bicubic, or a smoothed bilinear), and the rule beside an excluded texel
  decides how a render behaves at an occlusion edge.
- **The gauge after a slide.** Subtracting the new centre height and moving
  the point along the normal is proposed; the alternative is to keep the
  field without restoring the gauge and accept a centre height that is not
  `0`. For an edit that sets texels directly, refusal is proposed.
- **Excluding out-of-range texels instead of flattening the patch.** A tilt
  by `a` changes a height `d` half-extents from the centre, in the direction
  of the tilt, by about `d · tan a`, so a tilt can take edge heights past
  `1`, and the decided fallback then makes the whole patch flat. Whether a
  texel whose resampled height is over `1` in magnitude should be excluded
  instead, keeping the rest of the field, is open. On the measured fields the
  fallback for a height out of range flattened 0.7% to 20% of the patches
  ([Measured size](#measured-size)); those shares come from mapping a normal
  step's heights into the field, not from tilts.
- **New texels outside the old square.** Under a tilt such a texel is
  excluded, since the old surface gives no value there
  ([Turning the normal](#turning-the-normal)); under a slide, a resize or a
  spin it takes its exclusion from the nearest old texel and, when that is
  included, a height clamped to the old texel centres
  ([Exclusion and bits from the old grid](#exclusion-and-bits-from-the-old-grid-proposed)).
  Whether the resampling edits should share one rule there is open.
- **No per-texel confidence.** A texel interpolated from its neighbours and a
  measured one look the same. Whether a consumer needs to tell them apart
  (to weight a fit, or to choose which texels to measure again) is open.
- **Only the patch's own square is stored.** The masked-plane normal reads a
  square three times as wide as the patch, so a later run of it gets back only the
  central ninth of what it read. Whether that makes repeated runs steadier is
  not measured.
- **How a cell-based normal step would write the field.** A step such as
  the [masked-plane normal](../core/bench/masked-plane-normal.md) writes a
  smooth field upsampled from its cells. Its read square is 48 to 240 samples
  a side by default, set from the finest view's pixels, and the patch square
  is the middle third of it, 16 to 80 samples; cells start every 4 samples
  (half the 8-sample cell side), so the patch square holds about 4 to 20 cell
  positions across, an estimate from the defaults rather than a measurement.
  A patch whose finest view shows a half-extent of about 13 photograph
  pixels gets a read square of 76 to 82 samples, and so about 6 or 7 cell
  positions across. Its classes map as follows: a member cell is included
  at its height; a cell off the plane but continuous in height with the
  included region is included at its height; a cell off the plane otherwise,
  or with no consistent height, is excluded; an unknown cell enclosed by
  included texels is included at an interpolated height, and otherwise
  excluded. Which class a cell the reference observation does not cover
  maps to is not settled; excluded is the reading that keeps the format's
  meaning. The step's classes are worked out again on each run and are not
  stored.
- **Visibility for the reference observation.** Such a step measures every
  shift against the reference observation, so it cannot tell a texel hidden
  in the reference from one with no consistent height, and so cannot yet
  write correct visibility bits for the reference.
- **Filling the stored bitmap.** Filling the texels of the bitmap that the
  reference does not see from an observation that does changes what the
  bitmap is: the format spec defines it as the render of the reference
  observation alone. A fill needs that definition changed, and perhaps a way
  to mark the filled texels (the alpha channel, or the reference's bits).
- **Rendering onto the stored surface.** A normal step could render the views
  onto the stored surface and measure only what remains. That is a change to
  the core steps, outside this format draft.
