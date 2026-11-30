# Masked Plane Normal: Open Questions

**Status:** Draft. Questions about the behaviour and the settings of a built
step; nothing here changes the step until a question is settled.

Amends: [core/bench/masked-plane-normal.md](../core/bench/masked-plane-normal.md)
§ "Open questions".

## Purpose

`masked_plane_normal` runs the grown-plane normal and then fits the patch's
plane to only the cells of a square three patch half-extents wide that lie on
it, classing each cell by whether the views agree on one height for it near
zero. Its rules and defaults were set on a few hundred ground-truth points
and on one review of 48 points by eye, and some of its behaviour is known to
depend on choices the spec does not yet justify. This draft keeps those
questions in one place, with what is known about each, so that a later
measurement can settle them. A settled question is deleted here and its answer
folded into the spec.

## Questions

- **Sensitivity to where the cell grid lies.** On a fence point of a
  real capture, the answer moved by about 2.5° when only the in-plane
  orientation of the cell grid was rotated, and by about 2.8° between read
  squares of 76 and 82 samples a side over the same three half-extents. On
  well-determined points the effect is smaller, of the order of 1°. The cells
  fall on different samples of the texture, so the members and their
  information change, and the fit follows. Whether the grid's orientation and
  sampling should be fixed by a rule other than the reference camera's up
  direction and one photograph pixel per sample (up to twice the patch
  resolution), whether answers over a few offset or rotated grids should be
  combined, and whether the σ the step reports should include this spread,
  are open.
- **Weakly textured sky as members.** A cell with little texture has a large
  height σ, so it is never off the plane: it is unknown when the σ is over the
  bar and a member when it is just under it. Behind a treetop, sky passes as a
  member and joins the mask, although it is not the patch's surface. The mask
  then measures one plane to within a pixel, not one surface. Whether a cell
  should also need a minimum texture to be a member, or a colour or brightness
  test against the centre, is open.
- **The narrow capture range.** The masked fit refines within about 10° of
  its start, because the cells are classed at the start's plane and a far
  start makes most of them off. That is why the Grown Plane stage runs first
  by default. Whether the masked fit should widen its own range (a coarser
  first round, or a search over tilts in the first round) so that it no longer
  depends on the grown-plane normal's answer, and how it should behave where
  that answer is itself far off, are open.
- **Repeated calls that do not settle.** A call given the state an earlier
  call left skips the Grown Plane stage, so a run of calls on one patch is the
  masked fit alone, each from the last answer. On most points the answers then
  stay within a tenth of a degree of each other. In runs of six calls, each
  handed the last call's track and state, on about 60 points of each of the
  three ground truths, about a quarter of the points still move by more than a
  degree between later calls, and about a tenth by more than five; two-view
  tracks move about twice as often as the rest. On those points two calls in
  three end at a reversal (against one in eight on the points that settle),
  and the next call starts at the middle of the last swing, its hysteresis
  carried over, and swings again; others end with too few member cells.
  Whether a call that ends at a reversal should report the normal as not
  settled (as the pairwise-flow normal says unstable), take the mean of the
  calls' answers, or stop turning once the step falls under the reported σ, is
  open.
- **Storing the per-cell heights.** The per-cell state (the classes, the
  heights and the selected cells) is returned in the report and held in memory
  by a caller such as the viewer, and is not written to the `.sfmr` file. A
  second call on the same patch starts from it only within one session.
  Whether the heights, or the mask, should be stored with a point, as a new
  optional entry of the file format (which changes the format's version), is
  open; nothing reads them yet. A general per-texel height field and
  per-observation visibility bits, which the step could write and read, are
  `.sfmr` version 18's optional patch surface
  ([formats/sfmr-file-format.md § Patch surface](../formats/sfmr-file-format.md#patch-surface-optional-version-18));
  the in-memory reconstruction carries it, and what remains to build for it,
  such as the observation readings over it, is in
  [sfmr-v18-patch-surface.md](sfmr-v18-patch-surface.md).
- **The defaults.** The bars (`height_sigmas` 3, `max_chi2` 4,
  `max_height_sigma` 0.5, `off_parallax_px` 1, `hysteresis_sigmas` 1), the
  overlap divisor 4, the cell side 8 and reach 4, and the rounds' damping 0.6,
  cap 8° and stops were set together on the same points that score them, and
  have not been measured one at a time against other values.
