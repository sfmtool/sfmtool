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

> _Status (2026-12-28): **Done** — `--rectify` starts from the undistorted
> pictures, features and pinhole cameras that `--undistort` draws, for every
> perspective model and with the per-image adjustments. The two rectified
> pictures share a camera that keeps both whole pictures in view: OpenCV's left
> the pictures of bull images 1 and 9 out of view, so both were black. A pair
> that no rectified view shows is refused, where it was drawn as streaks or,
> with `--sweep-with-max-features`, as the default picture, branch
> `fix-1226-25-rectify-any-camera`._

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

> _Status (2026-12-27): **Done** — the shared tracks of an `embedded_patches`
> reconstruction are drawn at its `keypoints_xy` in every mode, points at
> infinity included, and also from a version 1 workspace, whose `.sift` files it
> does not read. `--sweep-with-max-features` is refused before anything is
> written, naming the feature source, branch `fix-1226-16-epipolar-drawing`._

**The default pictures of `sfm epipolar` are drawn half a pixel off**

- **Location:** `_draw_on_original` and `_draw_polyline` in
  [`src/sfmtool/visualization/_epipolar_display.py`](../src/sfmtool/visualization/_epipolar_display.py).
- **Problem:** A keypoint at (10.5, 10.5) is the centre of pixel (10, 10), but
  the marker and the curve's vertices are put at the rounded coordinates, so
  they are on average half a pixel to the right of and below their place.
  Measured in default-mode pictures of blank images, marker minus feature
  averages (+0.495, +0.481) px on the bull and (+0.469, +0.479) px on
  `kerry_park`. The curves were not measured. `--undistort` subtracts 0.5
  first, and `--rectify` truncates its markers, which gives the right pixel.
- **Proposed fix:** Subtract 0.5 before rounding in both functions.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-27): **Done** — markers and curve vertices are drawn at the
> pixel that covers them, `floor` of the position, which is the rounding of the
> position less 0.5. Marker minus feature now averages (-0.014, -0.014) px on
> the bull, where it was (+0.483, +0.496) px in the same measurement, and the
> curves are (-0.028, +0.004) px off, where they were (+0.004, +0.511) px. The
> `--rectify` markers were on the right pixel for their positions, but the
> rectified picture itself was drawn slightly off: marker minus feature as the
> picture shows it averaged (-0.193, -0.208) px and is now (-0.001, -0.058) px,
> branch `fix-1226-16-epipolar-drawing`._

**`sfm epipolar --rectify` draws a pair with one camera centre stretched or stops with an OpenCV error**

- **Location:** `compute_stereo_rectification` in
  [`src/sfmtool/visualization/_rectification.py`](../src/sfmtool/visualization/_rectification.py).
- **Problem:** Rectification turns both images so that the baseline is
  horizontal, and two images with the same camera centre have none. Confirmed
  on bull images 1 and 2 with image 2 moved to image 1's centre: with a
  baseline of 8e-16, rounding error, both pictures are stretched beyond
  recognition and the exit is normal; with a baseline of exactly 0 the error is
  OpenCV's assertion `nt > 0.0`.
- **Proposed fix:** Refuse a pair whose centres are closer than
  `_MIN_BASELINE`, saying that it has no baseline to rectify by.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-27): **Done** — `--rectify` refuses a pair with one camera
> centre, saying that it has no baseline to rectify by. `_MIN_BASELINE` in
> scene units did not suit every scale, so it is now a fraction of the median
> distance from the two images to the finite points they see, with an allowance
> for the rounding error of large coordinates. `--undistort` leaves out the
> lines of a pair by the same test, branch `fix-1226-16-epipolar-drawing`._

**Sort-and-sweep matching misses matches of a pair with one camera centre**

- **Location:** `_sweep_matches` in
  [`src/sfmtool/visualization/_epipolar_display.py`](../src/sfmtool/visualization/_epipolar_display.py),
  and the Rust `match_image_pair` it calls
  ([descriptor-matching.md](../specs/core/features/descriptor-matching.md)).
- **Problem:** Both sweeps sort the features by epipolar geometry, which two
  images with one centre do not have, so the order is that of rounding error.
  Confirmed with and without `--undistort`, with the second image of a pair
  moved to the first one's centre and the matches judged by the true poses: of
  800 features, bull images 1 and 2 keep 149 matches within 2 px of the
  epipolar plane, as angle times focal length, at a baseline of 8e-16 and 46 at
  exactly 0, against 290 at the true poses. Nothing says that the matches are
  unreliable.
- **Proposed fix:** Refuse such a pair in `match_image_pair`, or match it by
  the rotation between the images instead.
- **Effort:** Small to refuse, medium to match.
- **Risk:** Low.

**`sfm epipolar` draws a photograph whose size is not its camera's**

- **Location:** `draw_epipolar_visualization` in
  [`src/sfmtool/visualization/_epipolar_display.py`](../src/sfmtool/visualization/_epipolar_display.py).
- **Problem:** The size of the photograph is not compared with the camera's.
  Confirmed with one bull photograph replaced by a copy of half its size: the
  default mode, `--undistort` and `--rectify` all draw the pair and raise no
  error. In the default and `--undistort` pictures the markers keep their places
  for the full size, away from their features, and `--undistort` repeats the
  photograph's border pixels over the rest of the picture.
- **Proposed fix:** Refuse the photograph, giving both sizes.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-27): **Done** — such a photograph is refused in every mode
> with an error that gives both sizes, before anything is written for the pair.
> With `--pairs-dir` the pairs it is not in are still drawn, branch
> `fix-1226-16-epipolar-drawing`._
