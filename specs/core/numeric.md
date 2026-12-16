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
kernels in `sfmtool-core`; `splitmix64` is `pub(crate)`, used only inside
`sfmtool-core`.

```rust
pub fn median(values: &[f64]) -> f64;
pub fn median_in_place(values: &mut [f64]) -> f64;
pub fn leave_one_out_medians(values: &[f64], order: &mut Vec<usize>, out: &mut [f64]);

pub fn quantile(values: &[f64], q: f64) -> f64;
pub fn quantile_in_place(values: &mut [f64], q: f64) -> f64;
pub fn quantile_of_sorted(sorted: &[f64], q: f64) -> f64;

pub(crate) fn splitmix64(state: &mut u64) -> u64;
```

Which one to call:

| The caller holds | Call | The slice afterwards |
|------------------|------|----------------------|
| A shared slice it must not change | `median`, `quantile` | Unchanged; the function sorts a copy |
| A scratch buffer it owns, such as one reused across IRLS iterations | `median_in_place`, `quantile_in_place` | `median_in_place`: the same values in an unspecified order. `quantile_in_place`: sorted ascending by `f64::total_cmp` |
| A slice already sorted ascending by `f64::total_cmp`, for several quantiles of one population | `quantile_of_sorted` | Unchanged |
| A slice of which it wants, for each value, the median of the others | `leave_one_out_medians` | Unchanged; `order` holds the values' indexes ascending by value |

The functions take `f64` only. A caller with `f32` values converts them into
an `f64` scratch buffer, which it can then pass to an `_in_place` form.

The functions return `f64` rather than `Option<f64>` or a `Result`: an empty
population gives NaN, and the callers already test the result with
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

Every function orders values with `f64::total_cmp`. That is a total order, so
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
`0.5 · (lo + hi)`. For an odd `n` both indices are the middle one; for an even
`n` it is the mean of the two middle values, as `numpy.median` gives.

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

The two forms are numpy's own arithmetic (its `_lerp`). They are equal in real
arithmetic but round differently, and the second returns `b` exactly at
`t = 1`. Using numpy's choice makes the result equal to `numpy.quantile` bit
for bit whenever `b − a` is finite, so a threshold computed here equals the
one a numpy prototype computes. For example,
the 0.95-quantile of `[1, 2, 3, 4]` is `3.8499999999999996`, as numpy gives,
not `3.85`.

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
draws in `patch::cluster_refine`, the random point keys in
`reconstruction::point_subset`, and the pairwise-flow normal's pair shuffle
and texture simulation in `bench::normal::pairwise_flow`. Each derives its own
seed (from a fixed constant, a user seed, an image or point index) and turns
the 64-bit output into a draw itself. Several tests draw their random inputs
from it too. Changing the step changes every sampled result in these callers.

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
contract above: odd and even counts, empty input, a NaN minority and majority,
a negative NaN, infinities, input-order independence, both median paths against
a plain sort at every length from 1 to 67 and with NaN minorities at lengths
around the threshold, the quantile against numpy reference values on both
sides of `t = 0.5`, each row of the infinite-gap table, and each
leave-one-out median against `median` of the slice without that element, at
lengths 0 to 9 with ties, a NaN and an infinity.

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
allowlist holds top-k cuts and lines inside functions on `MEDIAN_ALLOWLIST`.
A failing test is fixed by calling this module;
[STANDARDS.md § "Medians and quantiles come from one module"](../STANDARDS.md#medians-and-quantiles-come-from-one-module)
says when an entry is added instead, and what the scans cannot see.

## Non-goals

- Weighted medians and quantiles: the bundle adjuster's `weighted_median` in
  `geometry/bundle_adjust.rs` is a different operation with its own function.
- `f32` or generic inputs: the functions take `f64` slices.
- Python: Python code uses `numpy.median` and `numpy.quantile`, which these
  functions match.
