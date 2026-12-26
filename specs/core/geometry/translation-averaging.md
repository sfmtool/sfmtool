# Translation Averaging from Pairwise Baselines

In the usual global structure-from-motion pipeline, every camera's rotation is
found first and its position afterwards. This operation finds the positions:
it computes each frame's camera centre (a frame here is one camera pose, a node
of the graph whose edges join pairs of frames) from the unit direction between
the centres of each connected pair, and optionally a relative length per pair,
and it reports what the graph did and did not determine on the way. It needs
every frame's rotation already known, and for each connected pair the
direction of its baseline, the line from one centre to the other, which
[baseline-direction.md](baseline-direction.md) reads from the pair's
correspondences. With those, the camera centres of the whole graph are one
linear problem. A second operation reads the relative lengths off the
two-view depths the pairs imply, and a third reads the one bit the directions
cannot: which of the two mirror-image constellations (the arrangement of all
the centres, and its reflection through a point) has the structure in front
of the cameras.

The three are separate calls because they are consumed separately: a caller
that has lengths from elsewhere needs only the first; a caller that wants to
know whether a capture is colinear needs only the reading the first returns
with the length half empty.

## Centres from directions and lengths

### The objective

Over frames `i` and edges `(i, j)` with unit direction `d_ij`, direction
weight `w_ij`, and where stated a relative length `L_ij` with weight `a_ij`:

```
sum_ij  w_ij | P_ij (c_j - c_i) |^2  +  a_ij ( d_ij . (c_j - c_i) - s L_ij )^2
```

`P_ij = I - d_ij d_ij^T` is the projector onto the plane perpendicular to the
direction, so the first term charges the part of the baseline the direction
says should not be there, and the second charges the part along it against
the stated length. The lengths are RELATIVE (they share one unknown scale
`s`), so `s` is an unknown of the fit; it is eliminated in closed form, which
leaves a homogeneous quadratic form `B` in the centres alone.

Two freedoms are invisible to pairwise readings and are gauged, not solved:
the shift (`sum_j c_j = 0`) and the overall scale
(`sum_ij w_ij d_ij . (c_j - c_i) = sum_ij w_ij`, the centres are scaled so the
weighted mean baseline projects to one). Both sums run over the part of the
graph that is solved ([below](#which-frames-are-solved)), with the weights of
the round being solved, so after [reweighting](#reweighting) an edge that the
others contradict counts less in the scale as well. The shift gauge is
applied by lifting the three translation directions out of the spectrum of `B`
(adding `trace(B) / 3n` times the projector onto them), so that the null space
read below is never the trivial one.

Multiplying every `w_ij` and `a_ij` by one factor multiplies `B` by it and
leaves the centres where they are, so only the ratios of the weights matter. The
solve divides all of them by one power of two, that of the largest weight in the
part, and multiplies `lam_max` back by it. Without that, products of tiny or huge
weights would underflow or overflow. One factor serves both kinds of weight,
since dividing them separately would shift the balance between them. It is a
power of two because dividing by one rounds nothing unless the quotient is below
the normal range, so the solve gives the same bits as with the weights as given,
where nothing overflows or underflows in either. Lengths can be refused at the
divided weights that the weights as given would carry, as
[below](#what-is-refused).

### Which frames are solved

One part of the graph is solved, from its own edges, weights and lengths alone.
The part is chosen from the graph, before any arithmetic on the directions, and
the frames outside it are **loose**: they get no centre, and they cannot change
the part's.

Directions say nothing about how the scales of two groups of frames compare
where the groups have one frame in common, or one edge between them. So the
unit of the choice is the **biconnected block**, a largest set of frames that
stays connected when any one of them is taken away. A single edge between two
such sets is a block of its own two frames. Two blocks share at most one frame.
A length is relative to the one scale `s` of the whole graph, so two blocks
that share a frame have one scale where each of them states a length. The
candidates are therefore

- each block that states no length, and
- each set of blocks connected through shared frames that all state one,

and the part is the candidate with the most frames; of two of one size, the one
that comes first when their ascending frame lists are compared. With no lengths
that is the largest block. With a length on every edge it is the largest
connected piece. An edge that states no length and is the only connection
between two pieces separates them in either case. An edge without direction
weight does not connect frames, but takes part in the solve where both its
frames are in the part. The part has at least three frames, or is both frames
of a graph of two: any one edge fixes its own two frames up to shift and scale,
so in a larger graph a part of two says nothing.

Choosing from the graph makes the choice independent of the noise in the
directions. The scale between two blocks that share a frame costs nothing where
the directions agree exactly and little where they are noisy, so read from the
form alone it would be missed in the second case.

### The answer is the null space

When every direction agrees with the constellation, the first term is zero at
the true centres: the constellation is what the form sends to zero. The solve
is therefore `argmin x^T B x` under the scale gauge, read from the
eigendecomposition of `B`, and not a linear system posed against `B`. Where `B`
is positive definite the two coincide and the answer is `B^{-1} v` with `v` the
gauge vector; where `B` is singular the answer is the null vector, scaled to
meet the gauge, and the linear solve returns the component of
the answer orthogonal to the null space, which is the one part of the answer
the measurement does not carry. The null space is read at the numerical rank
tolerance, `eps * dim * lambda_max`, and nothing set by the caller.

The part has a solution where its null space has at most one dimension, which
is the scale of a constellation whose directions agree. A second one is a
motion that the graph leaves free, such as a spacing of a straight path.

One null dimension is not always the scale of the whole part. Where the
directions among some frames contradict each other and those among the others
agree, the one motion that costs nothing is the scale of the others, and it has
the contradicting frames at one place. An edge between two of those has two
marks in the null vector, and a part with an edge that has both, or with an
edge of no length at all, has no solution:

- it is short. A vector that is off by `e` costs at least `lambda_next e^2`,
  with `lambda_next` the second-smallest eigenvalue, so its error is at most
  `sqrt(cost / lambda_next)`, with the direction cost summed edge by edge, and
  two frames that should be at one place are at most `sqrt(2)` times that
  apart;
- it is turned from its direction, by more than 0.003 radians.

Neither mark is enough by itself. The bound on the error takes the noise of
every edge to be in one place, so on a long path with a little noise most edges
can be shorter than it, while the edges still lie along their directions and
the centres are right. And an edge with next to no weight can be turned far
from its direction without making the null vector inexact.

The limit on the angle was chosen between two measurements. In paths of up to
250 frames, each joined to the next three or eight, whose form has a null
vector and whose centres are right, no edge is turned by more than 0.0015.
Contradicting frames are usually turned by about as much as their directions
contradict each other: of 250 graphs with an exact part and one whose directions are off
by 0.01, one came back solved and wrong with a limit of 0.003, as with the
first mark alone, and 13 with a limit of 0.01. Contradictions of 0.003 are
missed in part, 12 of 250, and most of those of 0.001 or less.

Over 2600 random graphs of 2 to 17 frames, 200 of which have a part whose
directions are off by 0.03, 16 come back solved and wrong with directions that
are otherwise exact, and 72 without this check. With directions rounded to
`f32` it is 2, and 62 without. At a noise of 1e-6, the second mark raises the
count from 104 to 127, since noise already hides such motions there. A result counts as wrong where the centres of
the solved frames differ from the true ones, after the best shift and scale, by
more than 1e-5 of their size for exact directions, 0.003 for `f32`, and 0.1 for
the 200.

A part without a solution is not solved, and every frame is loose.

### What is not solved, and what noise hides

The rule leaves some frames unsolved that the graph does fix, because it solves
the whole part or nothing:

- a part in which a frame slides between two others, as on a side of a triangle
  that is split by a frame on it;
- a straight path on which only some edges state lengths, where those fix some
  of the frames;
- a part whose directions agree and that shares two or more frames, or lines
  between frames, with one whose directions contradict each other;
- a part with two frames so close together that noise turns the edge between
  them by more than 0.003 radians, which it does where the noise is more than
  about 0.003 of their distance over that of the other frames. In paths of 17
  and 50 frames with a tenth of the frames so placed, 6 of 24 were not solved
  at a noise of 1e-6 and a distance of 0.001 of a step, 15 of 24 at 0.0001, and
  with `f32` directions 3 of 22 at 0.00001. With more noise the form has no
  null vector, and the part is solved.

The null space holds only what costs nothing, so within the part noise still
hides a motion that needs directions to agree: the free spacing of a straight
path, the slide of a frame between two others, and, once the noise is above
round-off, the scale between directions that agree and directions that
contradict each other. Such a graph is solved, with wrong centres.

`lam2_rel`, the second-smallest eigenvalue relative to the largest, helps to
judge that. It is the least that a second arrangement of the centres costs, and
one that only noise charges costs about `sigma^2` for directions off by `sigma`
radians. A value far above that is good evidence that the graph fixes the part.
It was measured on 16616 solved random graphs of 2 to 17 frames, with normal
noise of `1e-4`, `1e-3` and `1e-2` added to each component of the directions,
with and without lengths, a result counting as wrong where the centres of the
`n` solved frames differ from the true ones by more than 0.1 of their size
after the best shift and scale. Of 11682 with `lam2_rel` above `10 n sigma^2`
none was wrong, leaving out graphs where the directions of three to five frames
also had an error of 0.03. With those, whose error is much more than `sigma`,
202 of 1122 above it were wrong. A low value is inconclusive: 519 of 1425 below
`0.1 n sigma^2` were right, and so are graphs that join each frame to its four
neighbours in the image order of `seattle_backyard` and `dino_dog_toy`: at
`sigma = 1e-3` they have about 0.03 and 0.0006 times `n sigma^2`, and a median
error of the centres over 20 draws of the noise of 0.7% and 2.2%.

### Reweighting

The solve runs for a fixed number of rounds on the one part. After each, the
direction residual of every edge (the perpendicular part of its baseline at the
current centres) and, where a length is stated, its length slip (how far its
projected baseline sits from `s L_ij` at the fitted `s`) reweight that edge's
two halves as `w / (1 + r / floor)`. The floor of each half is the median
residual of that half over the part, so an edge stops carrying the solve when
it is worse than the constellation's own typical edge, and nothing is set in
pixels or units. The base weights are the ones the caller passed; reweighting
never raises a weight above them. Where the weights of a later round leave more
free than the scale, the graph is not solved.

### What comes back

Per frame the centre, in the caller's rotation frame, at the gauge scale and
with the mean of the solved centres at the origin. Per edge the projected
baseline length `lambda_ij = d_ij . (c_j - c_i)` and the direction residual.
The centre of a loose frame, and both readings of an edge to one, are NaN.

A census:

- `lam_max`, `lam1_rel` and `lam2_rel`, the largest eigenvalue of the part's
  form and the two smallest relative to it, and `gap`, the ratio of those two;
- `n_null`, the null dimensions, and `n_free`, those beyond the one scale;
- `loose_frames`, the frames not solved, ascending, and `n_loose`, how many;
- `read_off_null`, whether the constellation is the null vector rather than the
  range solution;
- `n_lengths`, the edges of the whole graph that state a length;
- `solved`.

Where there is no part or it has no solution, `solved` is false, every frame is
in `loose_frames`, and the per-frame and per-edge arrays are empty. The census
still carries what the form of the part read; without a part its eigenvalues
are NaN, and `lam_max` and the counts of null dimensions zero.

A negative `lambda_ij` is an edge whose baseline the constellation placed
backwards; the count and fraction are what a caller reads to judge the graph,
and the operation does not act on them.

### The direction reading

The same census with the lengths left out, at the caller's weights, decomposed
once and not reweighted. It states what the graph's geometry determines on its
own, which is a property of the capture rather than of a solve. Its
`loose_frames` are the frames that the average would not solve without lengths,
which is every frame of a colinear path only where its directions agree to
round-off. Its `solved` is always false, since it solves nothing.

### Time and cancellation

Each round decomposes the dense matrix of the part, in time that grows with the
cube of its frames, and the direction reading does so once. Measured through
Python on a machine with other work on it, with ten edges per frame, one
decomposition took 0.3 s for 200 frames, 2.5 s for 400 and 28 s for 800, and the
default five rounds took 1.5 s for 200 frames and 12 s for 400.

Both functions therefore take a `&Progress`. `average_translations` reports the
count of finished rounds, from zero, in the unit `rounds`, and checks for
cancellation before each. `direction_reading` reports its one decomposition as
the phase `decompose` and checks before it. A decomposition that has started
cannot be stopped, so a cancel waits for the round to end, and one that arrives
in the last round or in the direction reading's decomposition comes too late:
the function returns its result. The binding raises the exception of a signal
handler such as Ctrl+C's in that case too.

## Relative lengths from two-view depths

A pair's direction fixes the pair's geometry up to how long its baseline is,
so the two-view depths that come out of the pair (each ray's depth at the
closest approach of the two rays, with `c_i` at the origin and `c_j` at
`+d_ij`) are in units of THAT baseline. A point two edges both see from the
same frame therefore has two depths for one world distance, and their ratio
is the ratio of the two baselines.

The whole graph is one fit of

```
log z(edge, frame, point) = D(frame, point) - x(edge)
```

with `x` the log baseline length and `D` the log world depth. The `D` are
eliminated rather than solved for: each is the weighted mean of its own rows,
so the operator in the edges alone is a pass over the rows (spread each edge's
value onto its rows, subtract the per-group mean, weight, gather back) and
never a matrix. The system is solved by preconditioned conjugate gradient with
the operator's diagonal as the preconditioner; the constant vector is its null
space, which is the one freedom a set of relative lengths does not have, and
the right-hand side is orthogonal to it so the iteration never leaves the
complement. The result is gauged to a median log length of zero.

A row is TIED when another edge saw the same point from the same frame; only
tied rows relate one baseline to another. An edge needs a minimum count of
tied rows (three, the baseline-direction operation's own floor: below three a
reading is the rows themselves rather than a fit of them) before it states a
length, and an edge without one comes back as NaN so that the centre solve
constrains its direction only.

Rows are reweighted by their own absolute residual against the graph's median
residual for a fixed number of rounds, so a wild depth stops carrying the fit.
Per edge the operation returns the length, the median absolute log residual
of that edge's own rows (its scatter) and its tied-row count.

Only rows with positive depth on both rays enter; the caller supplies the rows
already filtered.

## Orientation from cheirality

Pairwise directions determine the constellation only up to the point
reflection `c -> -c`: negating every centre negates every triangulated depth
and changes nothing else, because the form above is quadratic in the centres
and does not contain them. Structure in front of the cameras is the one
physical statement that separates the two.

For every point with two or more observations, the point is solved at the
current centres by the batch triangulation's least-squares midpoint (the
closest approach of its rays, and the minimum-norm point in the observable
subspace where those rays are exactly parallel, so no point drops out of the
vote for being degenerate), and each observation's depth along its own ray is
read. The reading is the parallax-weighted vote

```
angw = sum_points  theta_widest(point) * ( n_front - n_behind )
```

with `theta_widest` the point's widest ray-pair angle. A point's cheirality
statement is worth exactly the parallax it was measured with: a point inside
the caller's angular bound is a bearing whose depth sign is a coin toss, and
it contributes nothing beyond its own small angle. `angw < 0` says the
constellation should be reflected.

The reading is exactly antisymmetric under `c -> -c`, so one pass describes
both orientations. Beside `angw` the operation returns the unweighted vote
(`obs_front`, `obs_total`, the front fraction and its margin from one half)
and a census of the points it saw: inside the bound, behind at least one
camera, or in front of all.

## Determinism

Edges are processed in the order the caller gives them, and every reduction
over edges or rows is sequential in that order. The eigendecomposition is of
a symmetric matrix; the sign of an eigenvector is fixed by the gauge
projection, so the centres do not depend on the decomposition's sign
convention. Nothing samples and nothing reads a clock. The same inputs give
the same bytes.

## Binding

The operations live in
[translation_averaging.rs](../../../crates/sfmtool-core/src/geometry/translation_averaging.rs)
and are bound in the geometry module of the bindings, under
`sfmtool.geometry`, as four functions taking NumPy arrays and
returning NumPy arrays and a census dict:

- `average_translations(edges, directions, weights, lengths=None,
  length_weights=None, *, n_frames, rounds=..., progress=None)`: `edges` an
  `(m, 2)` frame index array, `directions` `(m, 3)` unit rows, `weights` `(m,)`, `lengths`
  `(m,)` with NaN for an edge that states none and `length_weights` `(m,)`,
  where NaN, zero or a negative value states no length.
  `n_frames` is keyword-only and has no default, because nothing in the edges
  says how many frames the graph addresses. Returns `(centres (n, 3),
  lambda (m,), residual (m,), census)`. The centres of loose frames, and
  `lambda` and `residual` of the edges to them, are NaN. All three arrays are
  empty and the census's `solved` false when the solve returns nothing.
- `direction_reading(edges, directions, weights, n_frames, *,
  progress=None)`: the census alone.
- `relative_lengths(edge_of_row, frame_of_row, point_of_row, depth_of_row,
  n_edges, rounds=..., min_tied=...)`: one row per `(edge, frame, point)`
  depth. Returns `(lengths (m,), scatter (m,), n_tied (m,))`.
- `orientation_reading(centres, rays_world, point_of_ray, frame_of_ray,
  angular_bound)`: the vote and its census.

Arrays are accepted in either memory order and returned C-contiguous.

### What is refused

Each Rust function returns a `TranslationAveragingError` for input it cannot
use, and the binding raises it as a `ValueError` with the same message. A
cancelled `Progress` is its `Cancelled`, which the binding raises as an
`InterruptedError`. The binding itself checks only what the Rust interface
cannot express: the column
count of a two-dimensional array, and an index that no `u32` holds.

- An array whose length does not match the edges, rows or rays; the message
  names the array and gives both lengths.
- For the two functions that build the form: an edge index outside `n_frames`,
  an edge joining a frame to itself (its block would land twice on one diagonal
  and once on nothing), a direction whose norm is more than `1e-9` from one, and
  a direction weight that is negative, NaN or infinite (a negative weight would
  lower the cost the more the edge disagrees; zero leaves the edge out). More
  than `MAX_AVERAGING_FRAMES` (4096) frames are refused, because the form is a
  dense `3n × 3n` matrix, 1.2 GB at that count, whose decomposition takes time
  in `n^3`. `average_translations` also refuses zero rounds, and a length that is
  negative or infinite with a positive length weight, since it is a distance. An
  edge whose length weight is NaN, zero or negative states no length, and its
  length is not checked.
- For the same two, magnitudes in the part solved that `f64` arithmetic cannot
  carry: a form that overflows, or whose largest eigenvalue does at the weights
  as given, and a decomposition that is not finite. The
  decomposition can give NaN eigenvalues for a finite form, so it is checked
  before the eigenvalues are ordered. `average_translations` also refuses
  lengths whose `a L^2` or `(a L)^2` leaves the range of a normal `f64`, with
  the weights divided as [the objective](#the-objective) says,
  because the elimination of `s` divides one by the other and would silently
  drop out of a form that is itself finite, and a centre, `lambda` or residual
  that is not finite.
- For `relative_lengths`: an edge index outside `n_edges`, a depth that is not
  finite and positive, and more than `MAX_LENGTH_EDGES` edges, which is every
  pair of 4096 frames, because it allocates per edge. Also an edge whose fitted
  length is not a finite positive `f64`. The fit is in logarithms, so depths near
  the two ends of the `f64` range can have a ratio that no `f64` holds.
- For `orientation_reading`: a frame index with no centre, an angular bound
  that is NaN, and, among the rays the reading uses, one whose norm is more
  than `1e-9` from one or whose centre is not finite. A ray that is its point's
  only one is not used, so neither it nor its frame's centre is checked.

A graph with no frames is not refused: it states no baseline, so `solved` is
false and the census is that of an empty form.

## Testing

- **Null-space parity.** On a graph whose directions are exactly consistent
  with a general (non-colinear) constellation, the centres equal the true ones
  up to shift and scale to round-off, and `read_off_null` is true.
- **Colinear path.** Six frames on a line with no lengths: `n_free` is four,
  every frame is loose and `solved` is false, and so it is with lengths on some
  edges only; with all lengths stated the spacing is recovered and `n_free` is
  zero. With noise the path is solved, and `lam2_rel` is below `10 n sigma^2`,
  where that of a general graph is above it.
- **Choice of the part.** Two rings that share a frame, or have an edge between
  them, are one part where every block states a length and two otherwise; ties,
  graphs of two frames, and graphs without a part. A frame whose edges state
  lengths and have no direction weight is loose.
- **Distant frame.** On exact graphs of 3, 4, 5 and 8 frames, one frame that
  holds more than half of the squared spread about the mean is solved with the
  others, and the centres are the true ones. Two frames lie along their one
  direction.
- **Loose frames.** Frames attached by one edge with no length, a frame with no
  edge, a second part that shares one frame, and a second part whose own
  lengths are on another scale leave the centres of the part bit for bit what
  they are without them, and are listed as loose with NaN centres.
- **Not solved.** A triangle with a frame that slides on one side, two parts
  joined by three lines on each of which a frame slides, and an exact part that
  meets one whose directions contradict each other, from `f64` directions and
  from ones rounded to `f32`: `solved` is false, the arrays are empty and every
  frame is loose.
- **Long path.** Arcs of 50 and 80 frames, each joined to the next three, are
  solved at a noise of 3e-6 and 1e-5; at 1e-5, two thirds of the edges of the
  longer one are shorter than the bound on the null vector's error. So are an
  arc with two frames close together and an exact arc with one edge of next to
  no weight that is turned far from its direction. A null vector with an edge of
  no length is refused.
- **Reflection.** Negating every centre negates `angw` exactly.
- **Wrong length.** One stated length of a colinear path that is half as long
  again moves the frames less than a fifth as far after the rounds of
  reweighting as after one round.
- **Reweighting.** One edge with a direction perpendicular to the truth comes
  back carrying the graph's largest direction residual, and the rest of the
  constellation is still recovered. The weights themselves are internal, so
  what the test reads is the outcome they produce.
- **Scale of the weights.** Weights of `2^-1000` and `2^1000` on every edge, with
  and without lengths, give the bits that weights of one give, with `lam_max`
  scaled, and weights from 1e-320 to 1e300 give the true centres. Heavy edges
  that cancel in the scale gauge do not make a graph one that states no baseline.
- **Scale gauge.** After several rounds on noisy directions, the mean of `lambda`
  at the weights of the last round is one, and two frames joined by one edge are
  one apart.
- **Progress.** The rounds are counted, and a cancel stops the call before the
  next round.
- **Relative lengths.** Two edges sharing tied rows at a known depth ratio
  recover that ratio; an edge with fewer tied rows than the floor returns NaN;
  a graph with no tied rows returns all NaN.
- **Refusals.** Each kind of input listed under [What is
  refused](#what-is-refused) returns its error, from Rust and from Python, and
  a graph with no frames states nothing.
- **Determinism.** Two runs on the same arrays are byte-identical.
