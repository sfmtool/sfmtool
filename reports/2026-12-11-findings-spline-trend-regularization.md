# Findings: spline-trend-regularization

Findings made while adding the trend regularization of a released spline, its
fisheye reach rule and the out-of-domain fisheye inverse, on branch
`spline-trend-regularization`, outside that change.

## GUI

**The viewer cannot turn the trend regularization off**
- Location: `crates/sfm-explorer/src/bundle_adjust_prompt.rs` (`BundleAdjustAnswer::options`) and the MCP `bundle_adjust` tool in `crates/sfm-explorer/src/mcp/mod.rs`, both of which take `BundleAdjustOptions::default()` for `bspline_trend`.
- Problem: the reconstruction-level adjustment runs the trend regularization by default, and `EditedReconstruction.bundle_adjust(bspline_trend=None)` and `sfm xform --bundle-adjust trend=off` turn it off, but the Bundle Adjust dialog and the MCP tool have no control for it, so a solve adjusted in the viewer always runs with it on. A lens whose thinly reached rim the observations fit exactly (the noise-free cases the measurements name) cannot be adjusted there without it.
- Proposed fix: a needs-decision item: a *Trend regularization* checkbox (ticked by default) in the dialog and a `bspline_trend` field on the MCP tool, or neither.
- Effort: small to medium (the checkbox, the wire field, their specs and the `ui_basic` menu listing if it changes).
- Risk: low.
