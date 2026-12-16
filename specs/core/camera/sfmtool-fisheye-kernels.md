# The `SFMTOOL_FISHEYE` kernels

## Summary

A fisheye camera whose radial map is a monotone cubic B-spline correction on top
of the equidistant base, so a real lens can be calibrated past 90° without a
polynomial that folds — these are the kernels that project, unproject and
differentiate it. The model itself — its parameter list and its serialization —
is defined in
[sfmtool-camera-models.md](../../formats/sfmtool-camera-models.md); this spec is
the computation behind it, and covers basis evaluation, forward projection, the inverse recovery of
the incidence angle, the analytic ray Jacobian, enforcement of the
monotonicity invariant, and the model's classification flags. The bundle
adjustment's `opt_bspline` release, which produces the coefficients, is
specified in [bundle-adjustment.md](../geometry/bundle-adjustment.md).

## Basis evaluation

The kernels live in
[kernels/sfmtool_fisheye.rs](../../../crates/sfmtool-core/src/camera/distortion/kernels/sfmtool_fisheye.rs)
(`distort_ray_sfmtool_fisheye`, `sfmtool_fisheye_to_ray`,
`recover_radial_bspline`, `sfmtool_fisheye_ray_jacobian`), with the B-spline
basis in
[bspline.rs](../../../crates/sfmtool-core/src/camera/distortion/bspline.rs);
dispatch is in
[distortion.rs](../../../crates/sfmtool-core/src/camera/distortion.rs) and the
classification arms in
[intrinsics.rs](../../../crates/sfmtool-core/src/camera/intrinsics.rs).

The basis is arithmetic on a scalar radial coordinate `d` over `[0, d_max]`,
so one implementation serves both sfmtool spline models; the fisheye hands it
`θ` on `[0, θ_max]`, and `SFMTOOL_PINHOLE`
([sfmtool-pinhole-kernels.md](sfmtool-pinhole-kernels.md)) hands it `ρ` on
`[0, ρ_max]`. Read below with `d = θ`.

`basis_at(n_coeffs, theta_max, theta)` returns the full-basis index of the
first active function together with the four values and four derivatives at
`θ`. At most `BSPLINE_SUPPORT = 4` functions are active at any `θ`; entries
whose full index is below 2 are the anchored pair and carry no coefficient
(coefficient `i` is full-basis function `i + 2`). A spline shorter than
`MIN_BSPLINE_COEFFS = 2` evaluates as the identity `δ ≡ 0`, as does a `θ_max`
that is not positive and finite.

The values come from the Cox–de Boor recurrence (Piegl & Tiller A2.2) and the
derivatives from the quadratic functions that the same recurrence passes
through on its way to the cubic ones, so one recurrence gives both. It runs
with the coordinate counted in interior knot spacings, `u = θ/h` with
`h = θ_max/(n_coeffs − 1)`. The knots are clamped and uniform, so in these units
every knot is a whole number, `clamp(i − 3, 0, n_coeffs − 1)`, and every knot
interval the recurrence and the derivative divide by is 0, 1, 2 or 3 spacings:
each division is a multiplication by a constant reciprocal, and the derivative
in `θ` takes one factor `1/h`. `delta` alone, on `[0, θ_max]`, sums the values
and skips the derivatives; past `θ_max` the continuation needs the end slope,
so it is `delta_and_deriv`'s. A test in
[bspline/tests.rs](../../../crates/sfmtool-core/src/camera/distortion/bspline/tests.rs)
compares the basis, `δ` and `δ'` against the same recurrence written on the
knot values with a division for every interval, at the knots, inside every
span, below 0 and past `θ_max`, for 2 to 20 coefficients; the two agree to a
few `ε·(n_coeffs − 1)`, the rounding of subtracting a knot from a coordinate of
up to `n_coeffs − 1` spacings.

`basis_at` clamps `θ` into `[0, θ_max]`, so on the linear tail it reports the
endpoint basis and its slope; `delta_and_deriv` reads both from that one
evaluation and continues the correction along its end tangent,
`δ(θ) = δ(θ_max) + δ'(θ_max)·(θ − θ_max)` with `δ'(θ) = δ'(θ_max)`. The pair is
therefore `C¹` at `θ_max`, and a coefficient derivative on the tail is
`Bᵢ(θ_max) + B'ᵢ(θ_max)·(θ − θ_max)` — both terms available from the same
clamped call.

## Forward projection

`distort_ray_sfmtool_fisheye` takes an optical-frame ray to `(x_d, y_d) =
θ_d·û`. A ray on the optical axis (`ρ < 1e-15`) maps to `(0, 0)`, the principal
point, the antipode included. The one domain restriction is the same **fold
gate** the polynomial fisheye family applies: a spline that drives `θ_d ≤ 0`
at a positive `θ` has left its principal monotonic branch, and the projection
is `None` there.

`distort_sfmtool_fisheye` / `undistort_sfmtool_fisheye` are the tangent-plane
forms (`r = tan θ` in, `r_d = θ_d` out and back), meaningful only for `θ < 90°`
where the tangent plane exists; the ray-space entry points are what the
projection pipeline calls.

## Reach

A ray's incidence angle runs from `0` on the axis to `π` at the antipode, so
the forward map takes every ray to a distorted radius no larger than
`θ_d(π) = π + δ(π)`, read on the linear tail when `θ_max < π`. That radius is
the map's **reach**: in pixels `f·θ_d(π)`, the farthest any ray lands from
the principal point. A monotone spline whose end slope is small reaches
little past `θ_max`, so a pixel of the image, a corner of a full-frame fisheye
or anything past the rim of a circular one, can lie past the reach; no ray
projects there. An inactive spline's reach is `EQUIDISTANT_FISHEYE`'s, `r_d =
π`, `f·π` in pixels. The bundle adjustment's spline release asks a released map to
reach the camera's observations
([bundle-adjustment.md](../geometry/bundle-adjustment.md) § "The solve", "The
trend regularization").

## Inverse

`sfmtool_fisheye_to_ray` recovers the unit ray from the distorted coordinate by
inverting `r_d = θ + δ(θ)` in `recover_radial_bspline`, then returning
`(x_d·sin θ/r_d, y_d·sin θ/r_d, cos θ)`. It returns `Option`: `None` where
the forward map reaches no ray to the radius, which is past the reach (the
recovered `θ` is above `π`) and wherever `recover_radial_bspline` reports no
preimage. `CameraModel::undistort_to_ray`, `CameraIntrinsics::pixel_to_ray`
and `pixel_to_ray_batch` carry that `None`, and the Python `pixel_to_ray`
returns `None` and `pixel_to_ray_batch` a `NaN` row for it, as
`ray_to_pixel_batch` does for a ray out of domain.

- `r_d ≤ 0` is `θ = 0`.
- On the **linear tail** (`r_d ≥ r_end = θ_max + δ(θ_max)`) the map is affine
  with the spline's end slope, so the inverse is closed form:
  `θ = θ_max + (r_d − r_end)/(1 + δ'(θ_max))`, no iteration. A non-positive end
  slope makes `r_end` the map's maximum instead, so a radius past it has no
  preimage and is reported as non-convergence; only a spline that violates the
  monotonicity invariant reaches that.
- Inside the spline's domain, a **bracket-safeguarded Newton** solves
  `g(θ) = θ + δ(θ) − r_d` over `[0, θ_max]`, where `g(0) = −r_d < 0` and
  `g(θ_max) > 0`. The start is the identity guess `min(r_d, θ_max)`; each
  iterate updates the bracket by the sign of `g`, and a Newton step landing
  outside the bracket (or non-finite, or on a non-positive `g'`) is replaced by
  a bisection. The bounds are inclusive: an underflowed step that reproduces
  `θ` is convergence, not a reason to bisect away from the root.
- Non-convergence is reported where the radius has no preimage at all —
  `θ_d(θ_max) ≤ 0` (a spline folded so far that nothing is representable), or a
  radius past `r_end` under a non-positive end slope — and the ray is `None`,
  since there is no inverse to return; the forward map's fold gate takes the
  same spline out of domain. Both need a spline that violates the
  monotonicity invariant.
- A radius past the reach recovers a `θ` above `π` on the linear tail, which
  no ray has, and the ray is `None`.
- An inactive spline's inverse is `checked_equidistant_to_ray`, the
  `EQUIDISTANT_FISHEYE` inverse `θ = r_d`, which is `None` past `r_d = π`
  for the same reason.

A caller drawing an image as a surface needs a vertex at every pixel.
`CameraIntrinsics::pixel_to_ray_within_reach` gives `pixel_to_ray`'s ray where
there is one, and otherwise the ray of the farthest pixel on the segment from
the principal point that has one, found by bisection: for a monotone spline
the rim of the reach, near `θ = π`. The viewer's camera frustums and its
undistorted background mesh, the web export's lens grid and the reported
field of view and off-axis angle read it, so a pixel past the reach is drawn
and measured on the rim of what the lens sees. A caller that triangulates,
resects or matches reads `pixel_to_ray` and leaves out a pixel with no ray.

There is **no wide-angle blend**: the map is monotone by construction, so the
recovery is the exact inverse at every angle. A blend would drop the spline
exactly at the periphery, which is where the spline is largest. This is the
inverse the bundle adjustment's retriangulation and direction re-estimation
read.

## Ray Jacobian

`CameraModel::supports_pixel_jacobian` is **true**, so pose refinement, patch
sizing and the bundle adjustment take the analytic path.
`sfmtool_fisheye_ray_jacobian` is the equidistant-family template of
[projection-jacobian.md](projection-jacobian.md) (same optical frame, same
`ρ`, `n² = ρ² + rz²`, `û` and shared off-diagonal factor
`c = θ_d'·rz/n² − θ_d/ρ`) with

```
θ_d = θ + δ(θ)        θ_d' = 1 + δ'(θ)
```

substituted for the polynomial pair (`θ·(1 + k1·θ²)`, `1 + 3·k1·θ²`). `δ` and
`δ'` come from one `basis_at` evaluation, so the derivative is closed form at
every `θ`.

The two limits are the family's:

- **On axis, in front**: `diag(1/rz, 1/rz)`, the pinhole small-angle Jacobian.
  The gauge is what makes this exact: `δ(0) = 0` and `δ'(0) = 0` give
  `θ_d/ρ → 1/rz` and `θ_d' → 1` just as `k1` does.
- **At the antipode** (`ρ → 0`, `rz < 0`): `None`, the one measure-zero
  direction where the derivative's domain is narrower than the projection's.

`None` also past the fold gate, so projection and derivative leave the domain
together.

## Monotonicity enforcement

`bspline_is_monotone` decides the model's invariant, `1 + δ'(θ) > 0` over
`[0, θ_max]` and over the linear tail past it.

The tail carries the constant slope `1 + δ'(θ_max)`, so its whole half-line is
decided by that single inequality, checked first and unconditionally. It has to
be unconditional because the caller may ask about a span shorter than `θ_max`:
a spline whose sampled prefix rises while its end slope is non-positive would
otherwise pass, and the Newton inverse of an extrapolated radius would lose the
bracket the invariant exists to guarantee. Stage 1 below implies the same
inequality whenever it passes, since `δ'(θ_max)` is the derivative spline's last
control point.

The domain itself is decided in two stages:

1. The **sufficient** condition on the derivative spline's control points. `δ'`
   is a quadratic B-spline whose control points are
   `3·(a_{i+1} − a_i)/(t_{i+4} − t_{i+1})` over the padded coefficients `a`
   (the anchored pair reading as zero), and a B-spline is a convex combination
   of its control points, so `1 + dᵢ > 0` for every `i` proves monotonicity
   outright over the whole domain (zero-width knot spans skipped).
2. When that conservative test fails, a dense sampling of `δ'` (64 samples per
   knot span, against a per-span quadratic) over the requested span decides.

Enforcement sites:

- **At solve time**: the bundle adjustment's `bspline_step_admissible`
  rejects, inside the damping ladder, any step whose candidate spline is
  non-finite or fails the check over `[0, θ_max]`. A released solve therefore
  cannot persist a folded spline.
- **At read time**: the Newton inverse's bracket `[0, θ_max]` contains exactly
  one root because of it. The iteration is bisection-safeguarded anyway, so a
  spline that violates the invariant still converges to *a* root of the folded
  map rather than diverging, and the forward map's fold gate keeps projection
  and derivative out of domain together, as the inverse's `None` keeps a
  radius with no preimage out.

## The zero-spline short-circuit

`bspline_is_identity` decides the coefficient half of the format spec's
zero-spline identity: the spline is shorter than `MIN_BSPLINE_COEFFS` (the
empty one included) or every coefficient is **exactly** `0.0`.
`bspline_is_inactive` widens it with the degenerate domain ends: identity
coefficients, or a `θ_max` that is not positive and finite. Every map
short-circuits on `bspline_is_inactive` to the corresponding
`EQUIDISTANT_FISHEYE` kernel:

| entry point | short-circuits to |
|-------------|-------------------|
| `distort_sfmtool_fisheye` | `distort_equidistant` |
| `undistort_sfmtool_fisheye` | `undistort_equidistant` |
| `distort_ray_sfmtool_fisheye` | `distort_ray_equidistant_exact` |
| `sfmtool_fisheye_to_ray` | `checked_equidistant_to_ray` |
| `sfmtool_fisheye_ray_jacobian` | `radial_fisheye_ray_jacobian(…, k1 = 0)` |

The result is **bit-identical arithmetic**, not agreement to a tolerance,
which is what delivers the promotion contract
([../../formats/sfmtool-camera-models.md § Implementations](../../formats/sfmtool-camera-models.md#implementations)).

## Classification

- `is_fisheye()` and therefore `needs_ray_path()` are **true**: everything
  keyed off them (frustum placement, warp maps, ray-grid projection, the GUI)
  takes the ray path.
- `supports_pixel_jacobian()` is **true**.
- `has_distortion()` is true when the spline is active (`bspline_is_inactive`
  is false) and any `|cᵢ| > 1e-12` (`DISTORTION_EPS`), the same threshold the
  polynomial models' coefficients use. The magnitude test is looser than the
  exact-zero identity check, which governs bit-identity rather than
  classification; the activity test keeps a camera that projects as the base
  model from reporting distortion.
- `focal_lengths()` reports `(f, f)`; `principal_point()` the pair.

## Testing requirements

- **Zero-spline bit-identity**: over a `θ` sweep past 90°, an empty spline and
  an all-zero spline reproduce the `EQUIDISTANT_FISHEYE` camera's projection,
  unprojection and Jacobian bit for bit; so do live coefficients on a `θ_max`
  that is not positive and finite (zero, negative, infinite, NaN), with no NaN
  ever produced.
- **Round trip with a live spline**: project → unproject returns the ray past
  90° and across the `θ_max` seam, exercising both the Newton branch and the
  closed-form tail.
- **The reach**: on a monotone spline whose map reaches `θ = π` inside the
  frame, a pixel past the reach has no ray in the scalar and the batch
  inverse, its within-reach ray is near `θ = π`, and a pixel just inside the
  reach round-trips. The same holds at `f·π` for an inactive spline,
  `EQUIDISTANT_FISHEYE` and `SIMPLE_RADIAL_FISHEYE` with `k1 = 0`.
- **Jacobian against a central difference** of the projection over a field
  sampled past 90°, and the on-axis Jacobian equal to the pinhole
  `diag(1/rz, 1/rz)` limit.
- **Shared domain**: a spline folded inside the sampled field takes projection
  and Jacobian out of domain together (`None` from both).
- **Basis unit tests**: `δ(0) = 0` and `δ'(0) = 0` (the gauge); the basis is a
  partition of unity; equal coefficients plateau once the anchored pair dies
  out; `δ'` matches a central difference of `δ`; `δ` is `C¹` across `θ_max` and
  grows linearly at `δ'(θ_max)` beyond it; the monotone check rejects a
  non-positive tail slope even when the requested span stops short of `θ_max`;
  a spline below the minimum length is the identity.
- **Classification**: the model reports fisheye, ray-path and analytic-Jacobian
  support, and reports no distortion for an empty or all-zero spline.
- **Python surface** (`tests/rust_bindings/`): batch projection round trip
  past 90°, the exact equidistant identity, copy/dict round trip, and
  `best_fit_inside_pinhole` behavior.
