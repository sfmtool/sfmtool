# Findings: fix-1226-22-sift-path-index

Findings made while giving the reconstruction's public functions that take an
image index an error for an index past the images, on branch
`fix-1226-22-sift-path-index`, outside that change.

## Hygiene

**`ImageSet::image_intrinsics` and `SfmrReconstruction::image_intrinsics` panic on an image index past the images**

- **Location:** `image_intrinsics` in
  [`data/image_set.rs`](../crates/sfmtool-core/src/reconstruction/data/image_set.rs),
  and the method of the same name in
  [`reconstruction/data.rs`](../crates/sfmtool-core/src/reconstruction/data.rs)
  that forwards to it.
- **Problem:** Both are public and index the images with the caller's index,
  and the first documents it in a `# Panics` section, which
  [STANDARDS.md § "Caller input never panics"](../specs/STANDARDS.md#caller-input-never-panics)
  forbids. The section names two more panics: an image whose camera index is
  past the cameras, and an adjustment its camera cannot take
  (`CameraIntrinsics::with_adjustment`). `image_set.images` and
  `image_set.cameras` are public fields, so a Rust caller can build both states.
  Callers guard the index themselves: the Python binding checks it before the
  call, `scene::image_intrinsics` in the viewer wraps the method to return
  `None`, and `observation_ray`, `patch_affine_shape` and `ImageSet::world_ray`
  each check the image and the camera first. `ImageSet::image_intrinsics_list`
  documents a panic for the camera index too. Read in the code, not run.
- **Proposed fix:** Return a `Result` with an error that names which of the
  three did not hold, and remove the guards around it. Give the loops over
  every image `all_image_intrinsics`, or a form that takes a set
  `check_image_intrinsics` has accepted, so that they need no `expect`.
- **Effort:** Medium: about 45 calls outside the tests, in `sfmtool-core`,
  `sfmtool-py` and `sfm-explorer`.
- **Risk:** Low to medium: no result changes for a valid index, but each caller
  needs a decision on what to do with the error.
