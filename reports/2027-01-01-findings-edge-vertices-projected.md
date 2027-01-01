# Findings from drawing an edge's vertices in every image

What the change that draws an edge's vertices in every image they project into
(branch `edge-vertices-projected`) found outside its scope.

## Hygiene

**A polynomial fisheye projects what is behind the camera into the picture**

- Location: `crates/sfmtool-core/src/camera/distortion/kernels/equidistant.rs`,
  `distort_ray_equidistant`, which `SIMPLE_RADIAL_FISHEYE`, `RADIAL_FISHEYE` and
  `OPENCV_FISHEYE` project with, and `distort_ray_equidistant_exact`, which
  `SIMPLE_FISHEYE` and `FISHEYE` do; `crates/sfmtool-core/src/camera/distortion.rs`,
  `CameraModel::distort_ray`, whose doc comment states the domain.
- Problem: two kinds of direction get a pixel that another direction has.
  - *Past the fold.* The distorted angle rises with the angle from the optical axis up
    to a peak (`camera::report::forward_fold_deg`) and then falls. The kernel refuses
    a ray only where it has fallen to zero, so between the two a ray lands nearer and
    nearer the middle. The perspective models refuse everything past their peak. With
    the `OPENCV_FISHEYE` of `kerry_park` (480 x 480, centre at 240), a ray 120° off
    the axis lands at x = 434.8 and one at 130° at x = 307.7; the peak is at 105.5°.
    With a `SIMPLE_RADIAL_FISHEYE` of focal length 200 and `k1 = -0.1`, whose peak is at
    104.6° and 243 px out, a ray at 170° lands 71 px from the centre.
  - *Straight behind.* A ray exactly opposite the viewing direction lands on the
    principal point in all five models. One 0.1° from it lands at the radius the model
    gives 179.9°. The test
    `equidistant_ray_at_the_exact_antipode_aliases_the_principal_point` pins this as
    known.

  `project_homogeneous` passes both on, and its callers take `None` as the only sign
  that a camera does not see a point. Image Detail's projected vertices check the fold
  and the cone straight behind themselves (`reach_of` in
  `crates/sfm-explorer/src/image_detail/edges/projected.rs`). The other callers do not;
  whether one of them shows or uses a wrong pixel on real data was not checked.
- Proposed fix: have `distort_ray` and its Jacobian return `None` past the first peak of
  the distorted angle and straight behind, as the perspective models do past theirs,
  with the peak found once per camera. Then drop the viewer's own check of the fold.
  The check near straight behind stays, since a line there is still cut in two.
- Effort: medium, because the peak must not be searched for on every ray. Risk: medium:
  a solve that now pulls back a point past the fold would lose its residual instead.
