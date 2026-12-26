# Findings: fix-1220-22-translation-avg-errors

Findings made while changing translation averaging and the sphere-point
functions to return errors for bad input, on branch
`fix-1220-22-translation-avg-errors`, and outside that change.

## Hygiene

**Do not take a graph's one scale freedom for a loose frame in `average_translations`**
- Location: `crates/sfmtool-core/src/geometry/translation_averaging.rs`, `spectrum`, the test `own > 0.5` and `readable`; `specs/core/geometry/translation-averaging.md`, "A loose frame".
- Problem: with no lengths stated, a graph that fixes its constellation has one null dimension, which is the constellation itself. A frame's share of it is its share of the squared distances of the frames from their mean, so when one frame holds more than half of that, it is counted as loose, the centres are read from the rest of the spectrum instead, and they are wrong while `solved` is true. On exact graphs of random centres with every pair an edge and equal weights, the centres were wrong for 1210 of 2000 graphs of 3 frames, 576 of 2000 of 4, 256 of 2000 of 5, 119 of 2000 of 6, 13 of 1000 of 8 and 0 of 300 of 17. In every wrong case one frame held more than half and `n_loose` was 1, and in every right case none did. Two frames joined by one edge fail the same way, by rounding, since each holds half. The opposite case is wrong too: on exact directions with no lengths, a frame that really is loose adds a second null dimension, and the other frames' centres also come back wrong (over graphs of 7 connected frames and one loose one, the median of 1 minus their correlation with the true centres was 0.65), although the spec's Testing section says that a loose frame leaves the rest unchanged. Measured through Python; the rule is older than this branch.
- Proposed fix: count a frame as loose when it can move with the others held still, that is, when its own 3×3 diagonal block of the form, before the shift gauge is added, is singular; two frames on one edge need a case of their own, since either can slide. Do not decide by the null space having more than one dimension: with noisy directions, the slide of a loose frame is the only null dimension, and that rule placed the other 7 frames wrongly in 105 of 200 graphs where today's rule placed them all rightly. Test an exact graph with one distant frame, two frames, and a loose frame in an exact and in a noisy graph.
- Effort: medium: the rule for a loose frame has to be settled first, and the spec changes with it.
- Risk: medium, since it changes results.

> _Status (2026-12-23): **Done** — one part of the graph is chosen from its
> edges alone, the largest biconnected block or the connected blocks that state
> lengths, and solved from its own edges; the census lists the other frames in
> `loose_frames`, and a part that leaves more than its scale free is not solved,
> branch `fix-1220-44-translation-avg-loose-frame`._

**Give `average_translations` and `direction_reading` a `&Progress`**
- Location: `crates/sfmtool-core/src/geometry/translation_averaging.rs`, `average_translations` and `direction_reading`; their bindings in `crates/sfmtool-py/src/geometry/translation_averaging.rs`.
- Problem: each round decomposes a dense `3n × 3n` matrix, so the time grows with the cube of the frame count. Through Python, with ten edges per frame and the default five rounds, `average_translations` took 0.8 s for 200 frames and 6.9 s for 400 (best of two runs, on a machine with other work on it). Neither function takes a `Progress`, so a long call shows nothing and cannot be cancelled. [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- Proposed fix: `progress: &Progress` on both, `average_translations` counting `rounds` and checking for cancellation before each, a `Cancelled` variant of `TranslationAveragingError`, and `progress=None` on the bindings through `progress::run`. One decomposition cannot be interrupted, so a cancel waits for the round to end.
- Effort: low.
- Risk: low.

> _Status (2026-12-25): **Done** — both take a `&Progress`, and their
> bindings `progress=None`. `average_translations` counts its `rounds` and checks
> for cancellation before each; `direction_reading` reports the phase
> `decompose` and checks before it. A decomposition that has started runs to its
> end: 2.5 s for 400 frames and 28 s for 800, on a machine with other work on it,
> branch `fix-1220-56-translation-avg-leftovers`._

**Return an error from `SfmrReconstruction::demo` for a point count it cannot make** (low priority)
- Location: `crates/sfmtool-core/src/reconstruction/data/demo.rs`, `demo`.
- Problem: `demo` is public and takes any `num_points`. More than `MAX_SPHERE_POINTS` (2²⁴) panics in its `expect` on `evenly_distributed_sphere_points`; before that function returned an error, a count such as `1 << 62` panicked on the allocation instead. [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics). Only tests call it, with small counts; the viewer's demo menu builds a `DemoScene`. Worked out from the code, not run.
- Proposed fix: return the `SpherePointsError`, or move `demo` out of the public interface into test support shared by the crates that use it.
- Effort: medium — several hundred test call sites.
- Risk: low.

**Read the constellation of a graph whose direction weights are all tiny** (low priority)
- Location: `crates/sfmtool-core/src/geometry/translation_averaging.rs`, `average_translations`, the test `along == 0.0`.
- Problem: only the ratios of the direction weights matter, but `along` is a product of two quantities the size of the weights. On an exact graph of 8 frames and 28 edges, equal weights of `1e-160` solve and equal weights of `1e-165` underflow `along` to zero, so the call returns `solved` false, which means that the graph states no baseline. Equal weights of `1e160` overflow it, which is refused with an error. Measured through Python.
- Proposed fix: divide the direction weights and the length weights by the same power of two before the solve, and multiply the reported `lam_max` back by it. Dividing the direction weights alone would change results where lengths are stated, because it shifts the balance between the two.
- Effort: low.
- Risk: low.

> _Status (2026-12-25): **Done** — the direction weights and length
> weights of the part solved are divided by one power of two, that of the largest
> of them, and `lam_max` is multiplied back by it. The null vector is also no
> longer multiplied by its product with the scale gauge, whose square
> underflowed. Equal weights from `1e-320` to `1e300` give the true centres; at
> `1e308` the eigenvalue overflows, which is still refused,
> branch `fix-1220-56-translation-avg-leftovers`._

**Refuse a negative relative length in `average_translations`** (low priority)
- Location: `crates/sfmtool-core/src/geometry/translation_averaging.rs`, `TranslationGraph::stated_lengths`.
- Problem: a length is a distance, but a finite negative one with a positive weight is taken as stated. On the same exact graph, negating one of 28 correct lengths left a form with no null space (`n_null` 0 instead of 1) and centres that correlate 0.9987 with the true ones instead of 1, with `solved` true and nothing that names the edge. Measured through Python.
- Proposed fix: an error that names the edge, as a negative direction weight has.
- Effort: low.
- Risk: low.

> _Status (2026-12-25): **Done** — a negative or infinite length with a
> positive length weight is refused with an error that names the edge. An
> infinite one counted as stating no length before, which only NaN was
> documented to do,
> branch `fix-1220-56-translation-avg-leftovers`._

**Keep `relative_lengths` finite for depths at the ends of the `f64` range** (low priority)
- Location: `crates/sfmtool-core/src/geometry/translation_averaging.rs`, `relative_lengths`, `out.lengths[e] = x[e].exp()`.
- Problem: the fit is in logarithms and the length is their exponential, so depths far enough apart give a length that is infinite: two edges with depths of `1e-310` and `1.7e308` return lengths of `inf` and `7.7e-310`. The doc comment says a length is either a value or NaN. Measured through Python; depths of real pairs are many orders of magnitude from this.
- Proposed fix: return an error when a stated length is not finite and positive.
- Effort: low.
- Risk: low.

> _Status (2026-12-25): **Done** — an edge whose fitted length is not a
> finite positive `f64` is refused with an error that names it,
> branch `fix-1220-56-translation-avg-leftovers`._
