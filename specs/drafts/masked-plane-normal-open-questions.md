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
- **Drift of a continued masked fit.** A point holding a measured patch
  surface continues from its own frame, with no Grown Plane stage, so run
  after run the masked fit refines its last answer. Most runs move little,
  but nothing bounds the chain: on the roof scene of the bench tests single
  continued runs turned 14.6° to 22.7°, and on the kerry_park ground truth a
  point at the edge of a tree against the sky turned 33° and then 52° over
  two rounds of refit and masked plane. Whether such a run should fall back
  to the Grown Plane stage (past some turn, at the round limit, at a
  reversal, or where a fresh Grown Plane start reads back better), and how
  that fits with keeping a committed hand turn, is open.
- **Two member counts for one point.** On relief, masked fits started a few
  degrees apart on one patch can end on planes a degree or two apart whose
  member cells differ by a factor of two or more. The mask grows only through
  member cells 4-connected to the centre, and a plane fitted to a smaller
  region classes the cells beyond it off or with no height, which keeps them
  out: of the cells the larger count has and the smaller lacks, the smaller
  count's plane classes about a quarter to a half off, a fifth to a third with
  no height, a fifth to a third members cut off from the centre, and a tenth
  to a fifth unknown. Neither answer is wrong by itself, since a
  patch's frame is an average over a surface that is not one plane. On the
  checked-in ground truths, with starts 2° off in four directions, about a
  third of the points of the kerry_park capture end with member counts under
  0.6 of each other. Letting a reversal end the fit only from the third
  round, or reading the cells again after the fit ends and continuing while
  the member set grows, changed that share by a few points at most. Joining
  member regions across unknown and no-height cells roughly halved it, but
  by joining more cells: the included texels then varied between the starts
  more often, not less. Whether the mask should be grown another way, whether
  the answers from several starts should be combined, and how much the stored
  surface should depend on which region the plane was fitted to, are open.
- **Storing the per-cell heights.** The per-cell state (the classes, the
  heights and the selected cells) is returned in the report and held in memory
  by a caller such as the viewer, and is not written to the `.sfmr` file. A
  second call on the same patch starts from it only within one session. What
  the cells say of the surface is stored, as `.sfmr` version 18's optional
  patch surface, where the step runs over a reconstruction that holds patch
  surfaces, on a bench track or over the whole reconstruction
  ([core/bench/masked-plane-normal.md § The measured patch surface](../core/bench/masked-plane-normal.md#the-measured-patch-surface));
  what remains to build for it is in
  [sfmr-v18-patch-surface.md](sfmr-v18-patch-surface.md). Whether the
  step should read a stored surface back, as a start for its cells, is
  open.
- **The defaults.** The bars (`height_sigmas` 3, `max_chi2` 4,
  `max_height_sigma` 0.5, `off_parallax_px` 1, `hysteresis_sigmas` 1), the
  overlap divisor 4, the cell side 8 and reach 4, and the rounds' damping 0.6,
  cap 8° and stops were set together on the same points that score them, and
  have not been measured one at a time against other values.
- **Heights of the texels brought back by agreement.** A texel the
  membership brings back takes the extended cell surface's height or a
  membrane fill from its kept neighbours
  ([core/bench/masked-plane-normal.md § Which texels are the surface](../core/bench/masked-plane-normal.md#which-texels-are-the-surface)).
  On the four checked-in ground truths such a texel lies two to six times
  further from an overlapping patch's measured surface than a measured
  texel does at the same distance from the centre, where the views agree
  there and where it has no texture alike. A surface fitted over the whole
  patch, with an energy for its shape and the measured texels as its data,
  is the likely replacement for the fill; the agreement reading's best
  offsets are not, for the reasons in
  [core/patch/texel-agreement-reading.md § The offset search](../core/patch/texel-agreement-reading.md#the-offset-search).
