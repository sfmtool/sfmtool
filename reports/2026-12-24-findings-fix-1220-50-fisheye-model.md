# Findings: fix-1220-50-fisheye-model

Findings made while adding COLMAP's `FISHEYE` camera model, on branch
`fix-1220-50-fisheye-model`, and outside that change.

## Code

**A camera with a zero, negative or NaN focal length is accepted**

- **Location:** the conversion from a model name and parameters in
  [`crates/sfmtool-core/src/camera/intrinsics/registry.rs`](../crates/sfmtool-core/src/camera/intrinsics/registry.rs),
  which the Python `CameraIntrinsics` and the file readers use.
- **Problem:** `CameraIntrinsics` takes such a focal length for every model
  tried (`PINHOLE`, `SIMPLE_FISHEYE`, `FISHEYE`), and `sfm camrig create
  --params 130,-97,240,236` writes a `.camrig` that holds one. Nothing tried on
  such a camera panicked, but its projections are mirrored, NaN or a single
  pixel. Reported by the audit of this branch, which ran both.
- **Proposed fix:** Refuse a focal length that is not finite and positive where
  a camera is built from its parameters, naming the parameter, and state the
  rule in the `.sfmr` and `.camrig` specs, following `format-versions.md`
  § "Refusing a file that breaks a rule" for files a released command could
  write.
- **Effort:** Small to medium.
- **Risk:** Medium: a file that a release could write may hold one.
