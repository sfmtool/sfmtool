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

**The reconstruction-level adjustment cannot ask for the trend regularization**
- Location: `crates/sfmtool-core/src/reconstruction/bundle_adjust.rs` (`Problem::run` passes `bspline_trend: None`), and so `EditedReconstruction.bundle_adjust`, the viewer's Bundle Adjust dialog, the MCP `bundle_adjust` tool and `sfm xform --bundle-adjust`.
- Problem: the kernel's `BaCameras::bspline_trend` is reachable only through the kernel and its binding. The measurements that motivate it (saturated relaxed fisheye solves, the `dino_dog_toy` tail) are of reconstructions a person adjusts through the reconstruction-level adjustment, which has no option to turn it on.
- Proposed fix: a needs-decision item: whether `BundleAdjustOptions` carries a `bspline_trend` (default `None`) through to the kernel, and whether the dialog, the MCP tool and the CLI expose it.
- Effort: medium (the option, the binding keyword, the dialog, the wire field and their specs).
- Risk: low — off by default.
