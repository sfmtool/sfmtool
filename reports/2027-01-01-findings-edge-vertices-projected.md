# Findings from drawing an edge's vertices in every image

What the change that draws an edge's vertices in every image they project into
(branch `edge-vertices-projected`) found outside its scope.

## Hygiene

**A polynomial fisheye projects what is behind the camera into the picture**

- Location: `crates/sfmtool-core/src/camera/distortion/kernels/equidistant.rs`,
  `distort_ray_equidistant`, which `SIMPLE_RADIAL_FISHEYE`, `RADIAL_FISHEYE` and
  `OPENCV_FISHEYE` project with, and `distort_ray_equidistant_exact`, which
  `SIMPLE_FISHEYE` and `FISHEYE` do; `distort_ray_thin_prism_fisheye` and
  `distort_ray_rad_tan_thin_prism_fisheye`, and `distort_ray_sfmtool_fisheye`, in the
  same directory; `crates/sfmtool-core/src/camera/distortion.rs`,
  `CameraModel::distort_ray`, whose doc comment states the domain.
- Problem: two kinds of direction get a pixel that another direction has.
  - *Past the fold.* The distorted angle rises with the angle from the optical axis up
    to a peak (`camera::report::forward_fold_deg`) and then falls. The kernel refuses
    a ray only where it has fallen to zero, so between the two a ray lands nearer and
    nearer the middle, and the two thin-prism kernels refuse none. The perspective
    models refuse everything past their peak. With the `OPENCV_FISHEYE` of the
    viewer's tests (`kerry_camera` in
    `crates/sfm-explorer/src/camera_model_proposal/tests.rs`; 480 x 480, centre at
    240), a ray 120° off the axis lands at x = 434.8 and one at 130° at x = 307.7; the
    peak is at 105.5°. The `kerry_park` reconstructions in `test-data` have
    `SFMTOOL_FISHEYE` cameras, which do not fold. With a `SIMPLE_RADIAL_FISHEYE` of
    focal length 200 and `k1 = -0.1`, whose peak is at 104.6° and 243 px out, a ray at
    170° lands 71 px from the centre.
  - *Straight behind.* A ray exactly opposite the viewing direction lands on the
    principal point in all eight fisheye models. One 0.1° from it lands at the radius
    the model gives 179.9°. The test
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

**A rolling shutter projects what is beside the camera into the picture**

- Location: `crates/sfmtool-core/src/camera/distortion/rolling_shutter.rs`,
  `RollingShutterStep::forward`, and `CameraIntrinsics::ray_to_pixel` in
  `projection.rs`, which applies it to every ray in front of the camera.
- Problem: the step is the readout position times the image-plane velocity, which
  grows with the cube of the distance `ρ` from the principal point, and nothing bounds
  it. On one of the two diagonals it is against that distance, so at a large enough
  `ρ` the pixel comes back through the photograph. With an `SFMTOOL_PINHOLE` of focal
  length 500 on 640 x 480, no distortion and rates of `[0, 0.02, 0]`, the ray
  `[4, 3, -0.2]`, 87.7° off the axis, lands left of the principal point although it
  points to the right. With a rate of 0.003 the directions that do are within 2.3
  degrees of a right angle to the view. Image Detail's projected vertices check this
  themselves (`View::out_of_step` in
  `crates/sfm-explorer/src/image_detail/edges/projected.rs`). Whether another caller
  shows or uses such a pixel on real data was not checked.
- Proposed fix: have `ray_to_pixel` and its Jacobian return `None` where the
  determinant of the step's own Jacobian has changed sign between the principal point
  and the ray, or past a radius found once for each camera, and drop the viewer's own
  check.
- Effort: medium. Risk: low: no keypoint is there.
