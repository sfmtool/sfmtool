# The sfmtool camera models

`SFMTOOL_FISHEYE` and `SFMTOOL_PINHOLE` are two camera models, named by those
strings in a camera's `model` field in a `.sfmr` file. Each projects a
camera-frame ray to a pixel through a distortion-free base projection with one
focal length and square pixels (equidistant for the fisheye, pinhole for the
pinhole), plus a radially symmetric cubic B-spline correction whose number of
coefficients each camera chooses. They let a reconstruction describe a lens's
radial distortion with a spline instead of a fixed set of polynomial
coefficients, while the distorted radius stays strictly increasing so the
projection can be inverted exactly. This spec defines the projection, the
parameters and how a camera stores them. COLMAP has no equivalent model, so a
camera of either model cannot be exported to COLMAP.

## Radially symmetric distortion

The distortion is a monotonic spline correction: a **cubic B-spline** `δ` on
an **open-uniform (clamped) knot vector over `[0, d_max]`**, constrained to
keep the distorted radius strictly increasing. Both models share this one
correction machinery: the correction is added to the base model's radial
coordinate before the focal length scales it to pixels,

```
r(d) = f·(d + δ(d)),        δ(d) = Σᵢ cᵢ·Bᵢ(d)
```

where

- `d` is the radial coordinate the base model projects a ray to: the
  incidence angle `θ`, in radians, for the fisheye; the normalized
  image-plane radius `ρ` for the pinhole;
- `δ(d)` is the spline correction, in the units of `d`, not pixels;
- `cᵢ` are the `N` spline coefficients and `Bᵢ` the basis functions of the
  cubic B-spline;
- `f` is the focal length, a scalar: pixels per radian for the fisheye,
  pixels for the pinhole;
- `r(d)` is the pixel radius: the distance from the principal point to the
  projected pixel, along the unit image direction `û`.

Every quantity in the formula is a scalar, and `·` is plain multiplication.

The coefficients are **dimensionless**: units of the radial coordinate, not
pixels. The distorted coordinate `(d + δ(d))·û` therefore never reads `f`, and
`f` is a pure multiplier of it: the same property `SIMPLE_FISHEYE` and
`SIMPLE_RADIAL_FISHEYE` have. That is what makes `∂u/∂f = (u − cx)/f` exact
everywhere in the field (the bundle adjustment's focal column), and what makes
a resolution change a scaling of `f` alone.

### The spline basis and the center-anchored gauge

`d_max`, the end of the spline domain, is the model's domain-end parameter.
For `N` coefficients the full clamped basis has `m = N + 2` functions over the
knot vector of `m + 4` knots:
four at `0`, `m − 4` uniform interior knots, four at `d_max`, giving `m − 3`
knot spans. The **first two** functions of that basis are omitted (their
coefficients are pinned to zero), and coefficient `i` is full-basis function
`i + 2`.

The interior knots are evenly spaced, so every knot span has width
`d_max/(N − 1)` and the interior basis functions are one symmetric bump
translated span by span: identical shapes with evenly spaced peaks. The
repeated end knots reshape the three functions nearest each boundary,
shortening their support and pulling their peaks toward the end; the last
function rises to exactly `1` at `d_max`, so `δ(d_max) = c_{N−1}`.

Omitting exactly that pair pins

```
δ(0) = 0        δ'(0) = 0
```

which is the **center-anchored gauge**: the distorted radius `d + δ(d)` has
slope exactly `1` at the axis, so `r'(0) = f` and `f` is exactly the focal
length the base model would carry, the equidistant focal for the fisheye and
the pinhole focal for the pinhole. The spline can only express how the lens
departs from the base model *away* from the axis. Without the gauge `f` and
the spline would both scale the map near the axis and the pair would be
unidentifiable.

Consequences of the basis that the rest of the models rest on:

- **Local support.** At any `d` at most four basis functions are non-zero, so
  a coefficient derivative has at most four non-zero entries at any
  observation.
- **Minimum length.** A cubic basis needs four functions, so a defined spline
  needs at least two coefficients. A shorter spline (the empty one included)
  evaluates as the identity `δ ≡ 0`. A file cannot store exactly one
  coefficient (see [Serialization](#serialization)).
- **Linear tail.** Beyond `d_max` the correction continues along its end
  tangent, `δ(d) = δ(d_max) + δ'(d_max)·(d − d_max)` with
  `δ'(d) = δ'(d_max)`, so `δ` is `C¹` at the domain end and the radial
  distortion map continues linearly with slope `f·(1 + δ'(d_max))` — the
  trend the spline ends on, not a bend back to the base model's `f`.

`d_max` places the spline's resolution: the `N` coefficients are spent
uniformly on `[0, d_max]`, and beyond it the map carries only that end value
and end slope. Its intended placement is the radial extent of the imaged field,
the largest `d` any sensor pixel reaches: the incidence angle at the far
corner for the fisheye, the normalized image-plane radius at the far corner
for the pinhole. A smaller `d_max` leaves the outer field without shape
correction; a larger one widens every knot span over the field and leaves the
outer coefficients without observation support. The placement is not
validated: the field's extent in `d` moves with the other parameters during
fitting, so `d_max` is chosen once and held.

### The monotonicity invariant

`d + δ(d)` is required to be strictly increasing:

```
1 + δ'(d) > 0        for every d ∈ [0, d_max]
```

Beyond `d_max` the map's slope is the constant `1 + δ'(d_max)`, so the whole
linear tail is decided by that one number and the risk region is the spline's
own domain plus that single inequality. The invariant is what makes the radial
distortion map injective and therefore exactly invertible. It is a
**construction**
invariant: enforced where a spline is produced, and relied on where one is
read. A writer must not store a spline that violates it. A reader does not
check it: it validates the parameter list and accepts whatever coefficients
the file carries.

A spline that violates the invariant has folded: its distorted radius
`d + δ(d)` turns back down and can reach zero or below. Projection and its
derivative return nothing at any positive `d` where `d + δ(d) ≤ 0`. A file
holding such a spline therefore loads, projects only where `d + δ(d) > 0`, and
inverts a pixel to some root of the folded map rather than necessarily to the
radius that produced it. The decision procedure and the enforcement sites are
specified in
[../core/camera/sfmtool-fisheye-kernels.md](../core/camera/sfmtool-fisheye-kernels.md) and
[../core/camera/sfmtool-pinhole-kernels.md](../core/camera/sfmtool-pinhole-kernels.md).

### The zero-spline identity

A spline shorter than two coefficients, the empty one included, or one whose
coefficients are all **exactly** `0.0`, is the identity correction. The test
is exact, not an epsilon: the same convention `SIMPLE_RADIAL_FISHEYE` uses at
`k1 == 0`.

A file always carries a positive, finite `d_max`, since a reader rejects any
other value (see [Serialization](#serialization)). A camera built in memory
with a `d_max` that is not positive and finite evaluates as the identity
correction, whatever the coefficients.

With the identity spline each model is exactly its base model: a base-model
camera rewritten into its sfmtool model with a zero spline of any admissible
length and any positive `d_max` has the same projection, so a reconstruction
promoted before a spline is fitted describes the same cameras.

## Parameters

Each model's parameter list is a fixed-length head followed by the spline
coefficients:

```
focal_length, principal_point_x, principal_point_y,
<domain end>, bspline_coeff_count,
bspline_c0 … bspline_c{N−1}
```

- `focal_length`: the focal length `f`, one value for both axes. Pixels per
  radian for `SFMTOOL_FISHEYE`, pixels for `SFMTOOL_PINHOLE`.
- `principal_point_x`, `principal_point_y`: the principal point `(cx, cy)`,
  in pixels.
- The domain end `d_max`, named per model: `bspline_theta_max` for
  `SFMTOOL_FISHEYE`, in radians of incidence angle; `bspline_rho_max` for
  `SFMTOOL_PINHOLE`, in normalized image-plane radius. Beyond it the correction
  continues along its end tangent (the linear tail above).
- `bspline_coeff_count`: the number of spline coefficients `N`, a non-negative
  integer. The parameter count varies with the spline, so the count is itself
  a parameter: the five-parameter head has fixed length, and reading it yields
  the full parameter count, `5 + N`, against which a parameter list is
  validated.
- `bspline_c0 … bspline_c{N−1}`: the spline coefficients, dimensionless.

## `SFMTOOL_FISHEYE`

A camera-frame ray `(x, y, z)` is in the `.sfmr` camera convention: the camera
looks down −Z, with +X right and +Y up in the image. The model first takes it
to the optical frame, `(rx, ry, rz) = (x, −y, −z)` (the matrix
`S = diag(1, −1, −1)`), in which the camera looks down +Z and +Y points down,
the same way pixel `v` grows. With `ρ = √(rx² + ry²)`, unit image direction
`û = (rx, ry)/ρ` and incidence angle `θ = atan2(ρ, rz) ∈ [0, π]`, the model
projects

```
(u, v) = (cx, cy) + f·(θ + δ(θ))·û
```

There is no perspective divide and no in-front guard anywhere in the map: `θ`
comes from `atan2`, so the periphery past 90°, where a fisheye carries its
model information, is ordinary domain.

The zero-spline base is `SIMPLE_FISHEYE`.

## `SFMTOOL_PINHOLE`

In the same optical frame, restricted to rays in front of the camera
(`rz > 0`), the normalized image-plane radius is `ρ = √(rx² + ry²)/rz`, the
tangent of the incidence angle, and the model projects

```
(u, v) = (cx, cy) + f·(ρ + δ(ρ))·û
```

The domain is the base pinhole's: the map is defined for `θ < 90°` only, and
`ρ` grows without bound toward it, which is why the linear tail beyond
`bspline_rho_max` matters: past the calibrated field the map continues along
the tangent the spline ends on, monotone to the edge of the domain.

The zero-spline base is `SIMPLE_PINHOLE`, the one-focal pinhole.

## Per-image radial correction

An image of an `SFMTOOL_PINHOLE` camera may carry its own small change to the
camera's radial distortion, for a lens whose distortion changes from one
photograph to the next, as it does when the focus moves. The change is two
coefficients `e = (e_0, e_1)`, in units of `ρ`, stored per image in a `.sfmr`
file ([sfmr-file-format.md § Per-image intrinsic
adjustments](sfmr-file-format.md#per-image-intrinsic-adjustments-optional)).
Only an `SFMTOOL_PINHOLE` camera carries one.

The correction is a spline of the same centre-anchored cubic basis as the
camera's, on the camera's own domain `[0, ρ_max]` (`ρ_max` being
`bspline_rho_max`), with the minimum two coefficients. The clamped basis of two
coefficients has four functions and no interior knot, so it is the cubic
Bernstein basis in `τ = ρ/ρ_max`; omitting the anchored pair leaves

```
B0(ρ) = 3τ²(1 − τ),        B1(ρ) = τ³                         (0 ≤ ρ ≤ ρ_max)
Δδ(ρ) = e_0·B0(ρ) + e_1·B1(ρ)
```

Past `ρ_max` the correction continues along its end tangent, as the camera's
spline does:

```
Δδ(ρ) = e_1 + 3·(e_1 − e_0)·(ρ − ρ_max)/ρ_max                  (ρ > ρ_max)
```

`Δδ(0) = Δδ'(0) = 0`, so the correction has no constant and no linear part: it
does not overlap the image's focal scale, which is the linear part. Its value at
the domain end is `e_1`.

The correction is **added to the camera's `δ`** for that image, so the image
projects as

```
(u, v) = (cx_i, cy_i) + f_i·(ρ + δ(ρ) + Δδ(ρ))·û
```

with `f_i` and `(cx_i, cy_i)` the image's focal and principal point after its
focal scale and principal-point offset. Every clamped knot vector on `[0, ρ_max]`
refines the two-coefficient one, so `Δδ` is exactly a spline of the camera's
`N`-coefficient basis: the image's spline is the camera's with coefficients
`c + K·e`, where `K` is a fixed `N × 2` matrix that depends on `N` alone, and
`K` is the identity when `N = 2`. Row `j` of `K` (full-basis function `j + 2`,
whose knots are `t_{j+2} … t_{j+6}`) is the polynomial's blossom at the three
inner knots `(a, b, c) = (t_{j+3}, t_{j+4}, t_{j+5})/ρ_max`:

```
K_j = [ a·b + a·c + b·c − 3·a·b·c,   a·b·c ]
```

The two splines agree on the domain and have the same value and slope at its
end, so their linear tails agree too. A camera whose spline is empty reads the
correction as the two-coefficient spline `e` itself. An image with the
correction is therefore an ordinary `SFMTOOL_PINHOLE` camera, and every rule of
this spec applies to it unchanged.

**Monotonicity applies to the sum.** The invariant of
[The monotonicity invariant](#the-monotonicity-invariant) holds for each image's
whole correction:

```
1 + δ'(ρ) + Δδ'(ρ) > 0        for every ρ ∈ [0, ρ_max], and on the tail
```

which is the invariant of the image's spline `c + K·e`. A writer must not store
a correction that breaks it for its image, and a reader does not check it, as
for the camera's own spline.

## Serialization

A camera stores the parameters in its `parameters` map under the names listed
in [Parameters](#parameters).

The `.sfmr` and `.camrig` formats store that map and check it by the rules of
[sfmr-file-format.md § Cameras](sfmr-file-format.md#4-cameras-camerasmetadatajsonzst),
which for these two models are the ones [below](#reading-back).

Three cameras as they appear in the `cameras/metadata.json.zst` array of a
`.sfmr` file: an `SFMTOOL_FISHEYE` with an eight-coefficient spline, an
`SFMTOOL_PINHOLE` with the two-coefficient minimum, and a freshly promoted
camera whose spline is still empty.

```json
{
  "model": "SFMTOOL_FISHEYE",
  "width": 2880,
  "height": 2880,
  "parameters": {
    "focal_length": 1035.2,
    "principal_point_x": 1440.0,
    "principal_point_y": 1440.0,
    "bspline_theta_max": 2.0,
    "bspline_coeff_count": 8.0,
    "bspline_c0": -0.00041,
    "bspline_c1": -0.0018,
    "bspline_c2": -0.0064,
    "bspline_c3": -0.0135,
    "bspline_c4": -0.0247,
    "bspline_c5": -0.0395,
    "bspline_c6": -0.0563,
    "bspline_c7": -0.0721
  }
}
```

```json
{
  "model": "SFMTOOL_PINHOLE",
  "width": 1920,
  "height": 1080,
  "parameters": {
    "focal_length": 1210.4,
    "principal_point_x": 960.0,
    "principal_point_y": 540.0,
    "bspline_rho_max": 0.9,
    "bspline_coeff_count": 2.0,
    "bspline_c0": 0.0031,
    "bspline_c1": 0.0118
  }
}
```

```json
{
  "model": "SFMTOOL_FISHEYE",
  "width": 480,
  "height": 480,
  "parameters": {
    "focal_length": 130.0,
    "principal_point_x": 240.0,
    "principal_point_y": 240.0,
    "bspline_theta_max": 1.6,
    "bspline_coeff_count": 0.0
  }
}
```

The third camera carries no `bspline_c*` keys and, by the zero-spline
identity, is exactly the `SIMPLE_FISHEYE` camera with focal `130.0`.

### Reading back

`bspline_coeff_count` declares the spline's length: it must be
`0` or at least `2` (a defined spline needs at least two coefficients), every
coefficient index below it must be present (`bspline_c0..bspline_c{N−1}`), and
the domain end must be positive and finite. A coefficient key is `bspline_c`
followed by its index in decimal with no sign or leading zero; any other key
starting with `bspline_c`, other than `bspline_coeff_count` itself, and any
coefficient key at or beyond the declared length, is not allowed. A reader
rejects the camera when any of these rules is broken, or when
`bspline_coeff_count` is absent or is not a finite non-negative integer. An
empty spline round-trips as `bspline_coeff_count = 0` with no coefficient keys.

## Implementations

The two models are `CameraModel::SfmtoolFisheye` and
`CameraModel::SfmtoolPinhole` in
[intrinsics.rs](../../crates/sfmtool-core/src/camera/intrinsics.rs). The
spline basis, the linear tail and the monotonicity check are in
[bspline.rs](../../crates/sfmtool-core/src/camera/distortion/bspline.rs), and
the projection kernels are in
[sfmtool_fisheye.rs](../../crates/sfmtool-core/src/camera/distortion/kernels/sfmtool_fisheye.rs)
and
[sfmtool_pinhole.rs](../../crates/sfmtool-core/src/camera/distortion/kernels/sfmtool_pinhole.rs).

Reading and writing the parameter map is in
[registry.rs](../../crates/sfmtool-core/src/camera/intrinsics/registry.rs). The
rules in [Reading back](#reading-back) are applied by `check_camera_parameters`
in [camera_model.rs](../../crates/sfmtool-archive-io/src/camera_model.rs), which
reports a missing key as `CameraParameterError::MissingParameter`, a key that is
not allowed as `UnknownParameter`, and a bad value as `InvalidParameter`.
Because the parameter
list has variable length, both models are registered as `custom` in the camera
model registry, so their conversion is written by hand instead of generated
from the fixed-arity table; see
[../core/camera/camera-model-registry.md](../core/camera/camera-model-registry.md).

An image's radial correction is applied by `CameraIntrinsics::with_adjustment`
in [intrinsics.rs](../../crates/sfmtool-core/src/camera/intrinsics.rs), which
writes the image's coefficients `c + K·e`; `K` is `radial_bspline_insertion` in
[bspline.rs](../../crates/sfmtool-core/src/camera/distortion/bspline.rs). The
kernels and the per-image computation are in
[../core/camera/sfmtool-pinhole-kernels.md](../core/camera/sfmtool-pinhole-kernels.md#per-image-corrections).

`CameraModel::has_distortion`, which reports whether a camera distorts at all,
treats a coefficient whose magnitude is at most `1e-12` as zero, as it does for
every model. Projection does not use it: the identity test that projection
applies is the exact one in [The zero-spline identity](#the-zero-spline-identity).

With the identity spline the kernels run the base model's arithmetic, so they
reproduce its projection, unprojection and derivative **bit for bit**. That is
the promotion contract: a promoted camera projects, unprojects and
differentiates to the same bits as the base-model camera it replaced, so a
reconstruction promoted before a spline is fitted moves nothing. The contract
covers exactly those three maps; pixel-radius sizing helpers agree to
rounding, not bitwise. Each kernel spec's § "The zero-spline short-circuit"
says how its model's kernels keep it
([fisheye](../core/camera/sfmtool-fisheye-kernels.md#the-zero-spline-short-circuit),
[pinhole](../core/camera/sfmtool-pinhole-kernels.md#the-zero-spline-short-circuit)).

The serialization rules are tested in
[intrinsics/tests.rs](../../crates/sfmtool-core/src/camera/intrinsics/tests.rs),
the refusal of both COLMAP export paths in
[colmap_io/tests.rs](../../crates/sfmtool-colmap/src/colmap_io/tests.rs), and
the Python surface, including the models' absence from `CAMERA_MODEL_NAMES`,
in
[test_sfmtool_fisheye_rust_bindings.py](../../tests/rust_bindings/geometry/test_sfmtool_fisheye_rust_bindings.py)
and
[test_sfmtool_pinhole_rust_bindings.py](../../tests/rust_bindings/geometry/test_sfmtool_pinhole_rust_bindings.py).
