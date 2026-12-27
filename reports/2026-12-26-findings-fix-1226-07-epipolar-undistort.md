# Findings: fix-1226-07-epipolar-undistort

Findings made while making `sfm epipolar --undistort` draw its pictures, on
branch `fix-1226-07-epipolar-undistort`, outside that change.

## Hygiene

**`sfm epipolar --rectify` refuses an `SFMTOOL_PINHOLE` camera**

- **Location:** `_read_and_undistort` in
  [`src/sfmtool/visualization/_epipolar_display.py`](../src/sfmtool/visualization/_epipolar_display.py),
  and [`src/sfmtool/visualization/_rectification.py`](../src/sfmtool/visualization/_rectification.py).
- **Problem:** `--rectify` undistorts through pycolmap, which has no spline
  model, so a pair with an `SFMTOOL_PINHOLE` camera gives "camera model
  'SFMTOOL_PINHOLE' has no COLMAP representation", although the camera has a
  rectifying homography once undistorted. Confirmed on the bull workspace with
  that camera. `--undistort` and the default mode draw the same pair.
- **Proposed fix:** Rectify the pictures and points of `_UndistortedView`, with
  the matrices of its pinhole cameras, and drop `_UndistortedPair` and the
  pycolmap cameras of `_rectification.py`. The rectified pictures of the COLMAP
  models then change, since COLMAP's undistorted picture has another size and
  focal length.
- **Effort:** Small.
- **Risk:** Low.

**`sfm epipolar` cannot draw an `embedded_patches` reconstruction**

- **Location:** `draw_epipolar_visualization` in
  [`src/sfmtool/visualization/_epipolar_display.py`](../src/sfmtool/visualization/_epipolar_display.py).
- **Problem:** The features are read from `.sift` files in every mode, and an
  `embedded_patches` reconstruction holds its keypoints itself. Confirmed on a
  copy of `seoul_bull_sculpture_ground_truth_v02.sfmr`: the command stops with
  "SIFT file not found", which does not say that the reconstruction has no
  `.sift` files by design. The spec does not mention it either.
- **Proposed fix:** Take the pixels of shared tracks from the reconstruction's
  `keypoints_xy`, and refuse only `--sweep-with-max-features`, naming the
  feature source.
- **Effort:** Small.
- **Risk:** Low.

**The default pictures of `sfm epipolar` are drawn half a pixel off**

- **Location:** `_draw_on_original` and `_draw_polyline` in
  [`src/sfmtool/visualization/_epipolar_display.py`](../src/sfmtool/visualization/_epipolar_display.py).
- **Problem:** A keypoint at (10.5, 10.5) is the centre of pixel (10, 10), but
  the marker and the curve's vertices are put at the rounded coordinates, so
  they are on average half a pixel to the right of and below their place.
  Read from the code, not measured in a picture. `--undistort` subtracts 0.5
  first, and `--rectify` truncates its markers, which gives the right pixel.
- **Proposed fix:** Subtract 0.5 before rounding in both functions.
- **Effort:** Small.
- **Risk:** Low.
