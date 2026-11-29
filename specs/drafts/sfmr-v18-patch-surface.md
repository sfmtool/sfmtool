# `.sfmr` Version 18: Patch Surface

**Status:** Draft. An amendment to
[formats/sfmr-file-format.md § Patch surface](../formats/sfmr-file-format.md#patch-surface-optional-version-18),
which defines `.sfmr` version 18's optional patch surface and which the
format crate and `sfmtool.fileio` read, write and verify. This draft holds
what that version still owes and is not built. Decided:
- in a file that carries the pair, bitmap texel `(y, x)` is the colour of the
  patch's surface at field texel `(y, x)`: the reference observation's
  photograph where that texel's place on the surface projects. With every
  height `0` this is the bitmap the format defines today;
- the observation readings are redefined over the included, visible texels
  of a render that follows the surface;
- a writer that changes a patch frame in a file that carries the pair stores
  the new frame's patch, the default, or no pair;
- the in-memory reconstruction carries the pair, with read-only getters and
  `clone_with_changes`.

The bitmap's alpha at an excluded texel, the reader rule there, and the rules
marked proposed below are proposals. Open questions are at the end.

Amends: [formats/sfmr-file-format.md](../formats/sfmr-file-format.md)
(version 18), under [formats/format-versions.md](../formats/format-versions.md).
Related: [masked-plane-normal-open-questions.md](masked-plane-normal-open-questions.md)
§ "Storing the per-cell heights" asks whether a normal step's per-cell heights
should be stored; that step is one possible producer of this data.
[sharper-patch-bitmap.md](sharper-patch-bitmap.md) decides that the stored
bitmap is the reference observation's render.

## What is built and what is not

The format spec defines the two entries, the two keys, the texel grid, the
codes and their curve, the position of a texel in space, the visibility bits
and their packing, the validity rules, the hash slots and the minimal-file
rule, and `sfm ws upgrade` converts version 16 and 17 files by load and save.
The format crate and `sfmtool.fileio` read, write and verify the pair. What
remains:

1. **The in-memory reconstruction.** `SfmrReconstruction` does not carry the
   pair, and `SfmrReconstruction::from_sfmr_data` refuses a value that holds
   one (format spec § "Implementations"), so no command, no binding above
   `sfmtool.fileio` and no viewer path opens such a file. The change gives
   `PointSet` the two columns, `SfmrReconstruction.patch_heights_y_x` and
   `patch_visibility_y_x_bits` read-only getters that are views of the
   stored blocks (`specs/python-bindings.md` § "Reconstruction array
   getters"), `clone_with_changes(patch_heights_y_x=…,
   patch_visibility_y_x_bits=…)` given together, `None` dropping the pair,
   and `to_sfmr_data` writing them back, so a load and a save keep the pair,
   and `to_minimal` keeps it as the format spec's minimal-file rule says.
   It lifts the refusal in `from_sfmr_data`. If core needs the codec it
   re-exports it from the format crate.
2. **Writers that change a patch frame** ([The duty of frame-changing
   writers](#the-duty-of-frame-changing-writers)).
3. **The patch bitmap** ([The bitmap that follows the
   surface](#the-bitmap-that-follows-the-surface)): the format spec's
   § "`points3d/patch_bitmaps_y_x_rgba`" and § "`tracks/reference_observations`"
   redefined, with alpha `0` at an excluded texel. A version 16 or 17 file's
   bitmaps are unaffected, since its fields read as the default.
4. **The observation readings** ([The observation
   readings](#the-observation-readings)), redefined in the format spec and
   their writers over the included, visible texels against the render that
   follows the surface, with the samples a reading covers stated in the
   format spec, including those off the photograph, and what
   `observation_reading_options` records about the render.
5. **The viewer** ([A consumer: the viewer's point
   style](#a-consumer-the-viewers-point-style)).
6. **The release notes line**, in the release that ships version 18: the
   `.sfmr` format changed to version 18, adding the optional patch surface,
   and `sfm ws upgrade` converts version 16 and 17 files. The repository holds
   no release-notes file; the line goes in the release's notes when it is
   published.

## The duty of frame-changing writers

The field is stated in the patch frame's coordinates, so a change to the
frame (moving the point off its surface, resizing, turning or reversing the
frame) changes what every stored code means. In a file that carries the pair,
a writer that changes one point's frame stores, in that point's row and its
observations' rows, either what the new frame's patch is or the default
(every texel included at height `0`, every texel's bit `1`); a file that
carries no pair is unaffected. For example, reversing the normal negates
every height, keeps `−128`, and moves the texels with the reversed axes so
each keeps its place in space. How a writer computes new arrays is not part
of the format.

Every writer in the repository that changes a patch frame writes arrays that
hold the new frame's patch, the default, or no pair. A writer that adds an
observation gives it the default row (proposed); one that removes points or
observations removes their rows.

## The bitmap that follows the surface

Field texel `(y, x)` and bitmap texel `(y, x)` are the same texel of the same
surface. Bitmap texel `(y, x)` is the colour of the patch's surface there:
the reference observation's photograph sampled where the texel's place in
space projects, the position the format spec's § "Position in space" gives,
with its height, on the patch re-anchored on the reference's keypoint as the
format spec re-anchors the square; not where the flat square's point at
`(s, t)` projects. With every height `0` that is the bitmap the format spec
defines, so a file without the pair, or with default rows, holds the bitmaps
it holds today. A writer that fills the bitmap by rendering through the flat
square stores an approximation of it. At an excluded texel no colour is
defined: a writer stores alpha `0` there, the format's mark for a sample that
carries no data, and a reader reads no colour there whatever the bytes hold
(proposed); no file is refused for those bytes. This defines a bitmap that is
its reference observation's render; a bitmap beside a reference of `-1`,
which the format spec says is not the render of one of the point's
observations, keeps the meaning the format spec gives it.

The reference observation's visibility bits, like any observation's, say at
which texels its photograph shows the patch's surface, and so at which
texels the bitmap has a colour from it. What the bitmap holds at an included
texel whose bit is `0` is open ([Filling the stored bitmap](#open-questions)).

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
observation shows it ([The bitmap that follows the
surface](#the-bitmap-that-follows-the-surface)). This draft does not design
them.

## Measured size

zstd at level 3, each array compressed whole, `R = 24`. The fields are what
one run of the [masked-plane normal](../core/bench/masked-plane-normal.md)
step gave for each point, mapped to texels (cells on the plane, or
continuous with it, included at their heights; the rest excluded), with the
visibility bits `1` at every included texel, so the numbers describe that
step's output today, not a limit of the format. The points are all those of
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
