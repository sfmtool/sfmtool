# Medians, quantiles and the shared random-number step

Many parts of sfmtool summarize a population of numbers by its median or by a
quantile: a robust scale for reprojection residuals, a trim threshold that
drops the worst tenth of a set, the typical distance a point moved. This module
is the one place those statistics are computed, so that the same population
gives the same answer whichever part of the code asks, including when it
contains NaN or infinite values or is empty. The module also holds the one
random-number step that the deterministic samplers share, so that a seeded
sample is the same draw in every caller.

The rule that every median and quantile comes from here, and why, is
[STANDARDS.md § "Medians and quantiles come from one module"](../STANDARDS.md#medians-and-quantiles-come-from-one-module).
This spec gives the interface, the exact numbers it computes and the tests
that keep the rule.

## Rust API

The functions live in
[numeric.rs](../../crates/sfmtool-core/src/numeric.rs), as
`sfmtool_core::numeric`. The median and quantile functions are `pub`, so
`sfm-explorer` and the bindings in `sfmtool-py` reach the same code as the
kernels in `sfmtool-core`; `median_variance` and `splitmix64` are
`pub(crate)`, used only inside `sfmtool-core`.

```rust
/// `f32` and `f64`; sealed.
pub trait Float: sealed::FloatOps {}

pub fn median<T: Float>(values: &[T]) -> T;
pub fn median_in_place<T: Float>(values: &mut [T]) -> T;
pub fn leave_one_out_medians<T: Float>(values: &[T], order: &mut Vec<usize>, out: &mut [T]);

pub fn quantile<T: Float>(values: &[T], q: f64) -> T;
pub fn quantile_in_place<T: Float>(values: &mut [T], q: f64) -> T;
pub fn quantile_of_sorted<T: Float>(sorted: &[T], q: f64) -> T;
pub fn quantile_of_counts(counts: &[u64], q: f64) -> f64;

pub(crate) fn median_variance(m: usize) -> f32;
pub(crate) fn splitmix64(state: &mut u64) -> u64;
```

Which one to call:

| The caller holds | Call | The slice afterwards |
|------------------|------|----------------------|
| A shared slice it must not change | `median`, `quantile` | Unchanged; the function sorts a copy |
| A scratch buffer it owns, such as one reused across IRLS iterations | `median_in_place`, `quantile_in_place` | `median_in_place`: the same values in an unspecified order. `quantile_in_place`: sorted ascending by `total_cmp` |
| A slice already sorted ascending by `total_cmp`, for several quantiles of one population | `quantile_of_sorted` | Unchanged |
| A slice of which it wants, for each value, the median of the others | `leave_one_out_medians` | Unchanged; `order` holds the values' indexes ascending by value |
| Counts of whole numbers, `counts[v]` the number of times `v` occurs, too many to write out | `quantile_of_counts` | Unchanged |

The functions are generic over the value type, `f32` or `f64`, and compute
in it: each returns the type of its values, so a caller with `f32` values
passes them as they are rather than widening them into an `f64` buffer. This
is how `numpy.median` and `numpy.quantile` treat a `float32` array. The
trait `Float` is sealed: the functions use the type's `total_cmp`, its NaN
and its arithmetic, which only the two primitive float types are promised to
have. The quantile's `q` is `f64` for either type, as numpy's is.
`quantile_of_counts` is not generic: its values are whole numbers given by
their counts, and it returns `f64`, the type `numpy.quantile` returns for an
integer array.

The functions return the value type rather than an `Option` or a `Result`:
an empty population gives NaN, and the callers already test the result with
`is_finite()` or `is_nan()` and have a path for "no answer" (a floor value, a
rejected pair, a bar dropped to `−∞`).

Example, a median and a 90th percentile of one residual buffer:

```rust
use sfmtool_core::numeric::{median_in_place, quantile_of_sorted};

let mut residuals: Vec<f64> = vec![0.4, 2.0, 0.9, f64::NAN, 1.1];
let mut sorted = residuals.clone();
sorted.sort_unstable_by(f64::total_cmp);
// NaN: the NaN sorts last, at the upper neighbour of position 0.9 · 4 = 3.6.
let p90 = quantile_of_sorted(&sorted, 0.9);
// 1.1: the NaN minority stays out of the middle.
let med = median_in_place(&mut residuals);
```

## What the functions compute

### Ordering and NaN

Every function orders values with the type's `total_cmp` (`f32::total_cmp`
or `f64::total_cmp`). That is a total order, so
no comparison panics and the result does not depend on the input order. It
places a positive NaN above every other value, `+∞` included, and a negative
NaN (sign bit set) below every other value. A NaN therefore changes the result
only when it lands at the rank the statistic reads: a minority of positive NaNs
leaves the median finite. `+∞` and `−∞` are ordinary extreme values, so a NaN
result means either that a NaN reached that rank or that `−∞` and `+∞` are the
two values the statistic combines there, as in the median of `[−∞, +∞]`.

### Empty input

Every median and quantile function returns NaN for an empty slice. None
panics on any input.

### The median

For `n` values sorted ascending, the median is the mean of the values at
0-based indices `(n − 1) / 2` and `n / 2` (integer division), computed as
`0.5 · (lo + hi)` in the value type. For an odd `n` both indices are the
middle one; for an even `n` it is the mean of the two middle values, as
`numpy.median` gives. The sum rounds once and the halving is exact, so the
result is `(lo + hi) / 2` correctly rounded to the type, the number an `f64`
median of `f32` values gives once rounded back to `f32`. The one exception
is the sum's range: `lo + hi` beyond the type's largest finite value gives
`±∞`, in either type, as numpy's does, and no caller takes the median of
values near that limit.

### The leave-one-out medians

`leave_one_out_medians(values, order, out)` writes to `out[k]` the median of
`values` without element `k`: bit for bit the number `median` gives for that
shorter slice, and NaN for a single value, whose others are empty. It sorts
the values' indexes once, into the caller's scratch `order`, and reads each
result from the sorted order: with `m = n − 1` others, the two middle ranks
among them are `(m − 1) / 2` and `m / 2`, and a rank at or past the left-out
element's own rank is one further along in the sorted whole. So `n` values
cost one sort of `n`, where a median per element would cost `n` sorts of
`n − 1`. An `out` shorter than `values` takes the results it has room for.
The colour calibration reads one per texel, channel and view of a point
([reconstruction/colour-model.md](reconstruction/colour-model.md)).

### The quantile

The `q`-quantile, for `q` in `[0, 1]`, is the linear interpolation between
order statistics that `numpy.quantile` uses by default (method `"linear"`,
type 7 of Hyndman and Fan). With the values sorted ascending as `x[0..n]`:

- the position is `p = q · (n − 1)`;
- the lower index is `i = floor(p)`, capped at `n − 1`, and the upper is
  `min(i + 1, n − 1)`;
- with `a = x[i]`, `b` the upper value and `t = p − i`, the result is
  `a + (b − a)·t` when `t < 0.5` and `b − (b − a)·(1 − t)` when `t ≥ 0.5`.

The position, `t` and `1 − t` are computed in `f64`, and the branch is
chosen on that `t`; the two weights are then rounded to the value type and
the interpolation done in it. For `f64` values nothing is rounded; for
`f32` values this is what `numpy.quantile` does with a `float32` array and a
scalar `q`. Taking `1 − t` in `f32` from an already rounded `t` would round
twice and can give a different `f32`: the 0.92-quantile of
`[1392, 3576, 5312]` is numpy's `5034.24`, not `5034.2397`.

The two forms are numpy's own arithmetic (its `_lerp`). They are equal in real
arithmetic but round differently, and the second returns `b` exactly at
`t = 1`. Using numpy's choice makes the result equal to `numpy.quantile` bit
for bit whenever `b − a` is finite, in either type, so a threshold computed
here equals the one a numpy prototype computes. For example, the
0.95-quantile of `[1, 2, 3, 4]` in `f64` is `3.8499999999999996`, as numpy
gives, not `3.85`.

Where `b − a` is not finite, the result is decided directly instead of
through numpy's arithmetic, which would produce NaN from `∞ − ∞`. The first
row that matches applies:

| Case | Result |
|------|--------|
| `a` and `b` finite, `b − a` overflows | `a·(1 − t) + b·t`, which stays finite |
| `t = 0` | `a` |
| `a = b`, two equal infinities | that infinity |
| `a = −∞` below a finite `b` | `−∞` |
| A finite `a` below `b = +∞` | `+∞` |
| `a = −∞` below `b = +∞`, or a NaN at either rank | NaN |

A residual of `+∞` marks a point outside the camera's domain, so a trim bound
that falls between a finite residual and an infinite one is `+∞` and keeps
every residual.

The functions do not check `q`; callers pass a value in `[0, 1]`. Another
value, NaN included, does not panic.

### The quantile of counts

`quantile_of_counts(counts, q)` is the `q`-quantile of the population in
which the whole number `v` occurs `counts[v]` times, NaN when every count is
zero. It computes the position and the two ranks as above, from the total
count `n`, finds the value at each rank by summing the counts in order, and
interpolates between them by the same arithmetic, in `f64`. The result is
therefore bit for bit what `quantile_in_place` gives for the values written
out as `f64`, and what `numpy.quantile` gives for them as an integer array,
without writing out a population that can number in the tens of millions:
the colour calibration takes a quantile of the 8-bit values of every texel
it uses ([reconstruction/colour-model.md](reconstruction/colour-model.md)).
Its order statistics are whole numbers, held exactly in `f64` below `2^53`,
so the interpolation is the one rounding.

All the quantile functions read their two order statistics and then share
one private function, `interpolate_order_statistics(a, b, t)`, generic over
the value type, for the interpolation and the infinite-gap table above, so
they cannot differ in that arithmetic.

### `median_variance`

`median_variance(m)` is the variance of the median of `m` independent normal
values over the variance of one, the median of an even count being the mean of
the two middle values. It is a table of integrated values up to `m = 32` and
`(π/2 − c/m)/m` past it, with `c` 0.677 for an odd `m` and 2.12 for an even
one; `m = 0` is taken as 1. The colour model's calibration and the colour test
use it for the noise a median of a point's views holds.

### `splitmix64`

`splitmix64` is one step of the SplitMix64 generator of Steele, Lea and
Flood, with the constants of Vigna's reference `splitmix64.c`. It adds
`0x9e3779b97f4a7c15` to `*state` (wrapping), then returns that new state
mixed:

```text
z = state
z = (z ^ (z >> 30)) · 0xbf58476d1ce4e5b9
z = (z ^ (z >> 27)) · 0x94d049bb133111eb
return z ^ (z >> 31)
```

with wrapping multiplication. The caller owns the state and seeds it with any
`u64`; the `k`-th call (from 1) after seeding with `s` returns the mix of
`s + k·0x9e3779b97f4a7c15`. The mix is a bijection on `u64`. There is no
global generator and no hidden state, so a seeded caller draws the same
sequence on every platform, thread count and dependency version.

The callers are the RANSAC samplers in `geometry` (absolute pose, the finite
resection in `resect_images`, epipolar and homography estimation, the focal
vote's column scan, and the per-image seeds of reconstruction growth), the
covisibility sampler in `features::cluster_match`, the cluster-consistency
draws in `patch::cluster_refine`, and the random point keys in
`reconstruction::point_subset`. Each derives its own seed (from a fixed
constant, a user seed, an image or point index) and turns the 64-bit output
into a draw itself. Several tests draw their random inputs from it too.
Changing the step changes every sampled result in these callers.

## Implementation notes

`median_in_place` sorts the slice when it holds fewer than 32 values and uses
quickselect (`select_nth_unstable_by`) from 32 on. That threshold,
`SELECT_MIN_LEN`, sits at the top of the range of lengths where the two are
about as fast: measured on random `f64` with a warm cache, the full sort is
faster below about 16 values, and quickselect is faster from about 32, by
2.1× at 32, 2.6× at 128, 4.3× at 512 and 10× at 65536. Both paths matter:
the photometric IRLS loops take medians of a handful of views, while the
census, adjacency and growth medians scale with the reconstruction.
Because `total_cmp` is a total order, both paths select the same values, so
the result is bit-identical at every length. On the quickselect path an even
count takes the lower middle as the maximum of the lower partition under
`total_cmp`, not with `f64::max`, which would skip a NaN. The two paths leave
the slice in different states, sorted on one and only partitioned on the
other, so no caller may depend on its order afterwards.

## Testing

[numeric/tests.rs](../../crates/sfmtool-core/src/numeric/tests.rs) checks the
contract above, once for each value type, `f32` and `f64`, from one macro:
odd and even counts, empty input, a NaN minority and majority,
a negative NaN, infinities, input-order independence, both median paths against
a plain sort at every length from 1 to 67 and with NaN minorities at lengths
around the threshold, the quantile against numpy reference values for each
type on both sides of `t = 0.5`, each row of the infinite-gap table, and each
leave-one-out median against `median` of the slice without that element, at
lengths 0 to 9 with ties, a NaN and an infinity. A further test checks
`quantile_of_counts` bit for bit against `quantile_in_place` of the values
written out, at quantiles across `[0, 1]` and with zero counts, and that it
gives NaN when there are no values.

The same file holds three tests that keep the workspace to one median and one
quantile. They read the text of every `.rs` file under `crates/`, skipping
directories named `target` or `tests` and files named `tests.rs`:

- `the_workspace_has_one_median` fails on any `fn` whose name contains
  `median`, ignoring case, unless the pair (path, name) is in
  `MEDIAN_ALLOWLIST`.
- `the_workspace_has_one_quantile` does the same for names containing
  `quantile` or `percentile`, against `QUANTILE_ALLOWLIST`.
- `the_workspace_selects_no_order_statistic_by_hand` fails on any non-comment
  line outside `numeric.rs` that calls `select_nth_unstable`, indexes at half
  a length (`[n / 2]`, `[n / 2 - 1]`) or at an integer fraction of one
  (`[n * 9 / 10]`, `[(n * 95) / 100]`), unless the line's path and a fragment
  of its text are in `ORDER_STATISTIC_ALLOWLIST`.

Each allowlist entry carries the reason it is not a second copy. The name
allowlists hold the functions in `numeric.rs` themselves, helpers named for a
statistic that call the shared function (with the viewer's edit, wire tool
and menu entry named for the median one of them takes), operations that are not a median or
quantile of a population (a weighted median, the KD-forest split pivot, an
iteratively trimmed median), and the median in `sfmtool-sfmr-format`, a crate
that `sfmtool-core` depends on, so it cannot call this module. The line
allowlist holds top-k cuts, lines inside functions on `MEDIAN_ALLOWLIST`, and
the spread choice's split of a cell's points into halves of equal count, which
uses the two sets and not the coordinate between them.
A failing test is fixed by calling this module;
[STANDARDS.md § "Medians and quantiles come from one module"](../STANDARDS.md#medians-and-quantiles-come-from-one-module)
says when an entry is added instead, and what the scans cannot see.

## Non-goals

- Weighted medians and quantiles: the bundle adjuster's `weighted_median` in
  `geometry/bundle_adjust.rs` is a different operation with its own function.
- Value types other than `f32` and `f64`: `Float` is sealed, and an integer
  or `f16` population is converted by its caller, except that a population
  of whole numbers too large to write out is given as counts to
  `quantile_of_counts`.
- Python: Python code uses `numpy.median` and `numpy.quantile`, which these
  functions match.
