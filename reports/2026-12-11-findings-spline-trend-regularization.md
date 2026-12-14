# Findings: spline-trend-regularization

Findings made while adding the trend regularization of a released spline, its
fisheye reach rule and the out-of-domain fisheye inverse, on branch
`spline-trend-regularization`, outside that change.

## Spec

**The equidistant inverse returns a ray past `θ = π`**
- Location: `crates/sfmtool-core/src/camera/distortion/kernels/blend.rs` (`equidistant_to_ray`), read by `CameraModel::undistort_to_ray_optical`'s `EquidistantFisheye` arm in `crates/sfmtool-core/src/camera/distortion.rs`, and by the inactive-spline short-circuit of `sfmtool_fisheye_to_ray`.
- Problem: `equidistant_to_ray(uu, vv)` takes `θ = √(uu² + vv²)` and returns `(sin θ·û, cos θ)` for any `θ`. Past `θ = π` that is a ray at `2π − θ` on the other side of the axis, so a pixel farther than `f·π` from the principal point unprojects to a direction no ray projects back to, the defect this branch removes from `SFMTOOL_FISHEYE`'s live spline. A zero spline keeps it, since the short-circuit must stay bit-identical to `EQUIDISTANT_FISHEYE`. Confirmed by reading the code, not by running. The polynomial fisheye models' inverses blend toward the same identity ray past their trust radius and may share it.
- Proposed fix: return `None` from the equidistant inverse past `r_d = π`, in `EQUIDISTANT_FISHEYE` and the zero-spline short-circuit together, and decide the same for the polynomial fisheye family's blended inverse; the callers already handle `None` from this branch's change.
- Effort: small for the equidistant model; medium with the polynomial family.
- Risk: low — only pixels farther than `f·π` from the principal point change.

> _Status (2026-12-14): **Partially done** — `EQUIDISTANT_FISHEYE`, the `SIMPLE_RADIAL_FISHEYE { k1 = 0 }` convention and an inactive `SFMTOOL_FISHEYE` spline now return no ray past `r_d = π` (`checked_equidistant_to_ray` in `kernels/blend.rs`), which `pixel_to_ray_within_reach` reads on the rim; their doc comments and `sfmtool-fisheye-kernels.md`, `sfmr-file-format.md` and `image-warping.md` state the domain, branch `fix-1214-05-equidistant-inverse-past-pi`. Still open: the polynomial fisheye family (`OPENCV_FISHEYE`, `RADIAL_FISHEYE`, the two thin-prism fisheye models, and `SIMPLE_RADIAL_FISHEYE` with `k1 ≠ 0` past its fold or past `θ = π`) still hands back the identity ray `equidistant_to_ray(x_d, y_d)` past its trust radius, which wraps past `r_d = π`; whether that extrapolation becomes `None`, and from which radius, needs a maintainer's decision._

## GUI

**The viewer cannot turn the trend regularization off**
- Location: `crates/sfm-explorer/src/bundle_adjust_prompt.rs` (`BundleAdjustAnswer::options`) and the MCP `bundle_adjust` tool in `crates/sfm-explorer/src/mcp/mod.rs`, both of which take `BundleAdjustOptions::default()` for `bspline_trend`.
- Problem: the reconstruction-level adjustment runs the trend regularization by default, and `EditedReconstruction.bundle_adjust(bspline_trend=None)` and `sfm xform --bundle-adjust trend=off` turn it off, but the Bundle Adjust dialog and the MCP tool have no control for it, so a solve adjusted in the viewer always runs with it on. A lens whose thinly reached rim the observations fit exactly (the noise-free cases the measurements name) cannot be adjusted there without it.
- Proposed fix: a needs-decision item: a *Trend regularization* checkbox (ticked by default) in the dialog and a `bspline_trend` field on the MCP tool, or neither.
- Effort: small to medium (the checkbox, the wire field, their specs and the `ui_basic` menu listing if it changes).
- Risk: low.
