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

## GUI

**The viewer cannot ask for the trend regularization**
- Location: `crates/sfm-explorer/src/bundle_adjust_prompt.rs` (`BundleAdjustAnswer::options`) and the MCP `bundle_adjust` tool in `crates/sfm-explorer/src/mcp/mod.rs`, both of which take `BundleAdjustOptions::default()` for `bspline_trend`.
- Problem: the reconstruction-level adjustment takes `BundleAdjustOptions::bspline_trend`, and `EditedReconstruction.bundle_adjust(bspline_trend=True)` and `sfm xform --bundle-adjust trend=on` turn it on, but the Bundle Adjust dialog and the MCP tool have no control for it, so a solve adjusted in the viewer runs with it off. The measurements that motivate it (saturated relaxed fisheye solves, the `dino_dog_toy` tail) are of reconstructions a person adjusts in the viewer.
- Proposed fix: a needs-decision item: a *Trend regularization* checkbox in the dialog and a `bspline_trend` field on the MCP tool, or neither until the option is the default.
- Effort: small to medium (the checkbox, the wire field, their specs and the `ui_basic` menu listing if it changes).
- Risk: low — off by default.
