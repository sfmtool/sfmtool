# Findings: fix-1226-16-epipolar-drawing

Findings made while correcting what `sfm epipolar` draws and which pairs it
refuses, on branch `fix-1226-16-epipolar-drawing`, outside that change.

## Hygiene

**`sfm epipolar --rectify` draws the dino_dog_toy photographs grey**

- **Location:** `_read_and_undistort` in
  [`src/sfmtool/visualization/_epipolar_display.py`](../src/sfmtool/visualization/_epipolar_display.py).
- **Problem:** `--rectify` reads the photographs with `pycolmap.Bitmap.read`,
  the one place in the Python package that does; everything else reads them
  with `read_image_rgb`. pycolmap 4.2.1 on Windows returns nearly all of a
  `dino_dog_toy` photograph as (128, 128, 128) and raises no error: of the 12
  photographs compared, all 12 differ from `read_image_rgb` (by 42 to 44 grey
  levels on average in the first two), while OpenCV and `read_image_rgb` agree
  to 0.04. None of the 30 photographs compared of the other three datasets
  differs by more than 3 levels on average. Confirmed in a picture: `--rectify` on images 62 and 63, with the
  ground truth's cameras changed to `PINHOLE`, shows two grey quadrilaterals.
  What in the files pycolmap cannot decode was not found.
- **Proposed fix:** Read the photographs with `read_image_rgb` and pass them on
  with `pycolmap.Bitmap.from_array`. The proposed fix of the finding that
  `--rectify` refuses an `SFMTOOL_PINHOLE` camera, in
  [2026-12-26-findings-fix-1226-07-epipolar-undistort.md](2026-12-26-findings-fix-1226-07-epipolar-undistort.md),
  removes the pycolmap read too.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-28): **Done** — `--rectify` reads the photographs with
> `read_image_rgb`, as every other mode does, and nothing in the package calls
> `pycolmap.Bitmap.read`. Images 62 and 63 of `dino_dog_toy` are drawn in
> their colours, branch `fix-1226-25-rectify-any-camera`._

**`sfm epipolar --rectify` draws rows as the epipolar lines of a pair with a vertical baseline**

- **Location:** `_draw_rectified` in
  [`src/sfmtool/visualization/_epipolar_display.py`](../src/sfmtool/visualization/_epipolar_display.py),
  and `compute_stereo_rectification` in
  [`src/sfmtool/visualization/_rectification.py`](../src/sfmtool/visualization/_rectification.py).
- **Problem:** `cv2.stereoRectify` makes the baseline vertical when its y
  component is the larger, and the epipolar lines are then columns, but
  `_draw_rectified` always draws a row, halfway between the two features' rows.
  Confirmed on images 62 and 63 of `dino_dog_toy`, with the ground truth's
  cameras changed to `PINHOLE`: the matching features differ by a median of
  214 px in row and 2.8 px in column, and no line passes through its features.
  Of the dino pairs up to five images apart, 179 of 410 have such a baseline,
  and 20 of 115 of `seattle_backyard`.
- **Proposed fix:** Draw columns when the second projection matrix has its
  baseline in y (`P2[1, 3] != 0`).
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-28): **Not done** — `compute_stereo_rectification` still takes
> its rotations from `cv2.stereoRectify` and now discards `P2`, so the fix has to
> return the direction of the baseline from there, branch
> `fix-1226-25-rectify-any-camera`._

**The default pictures of `sfm epipolar` judge one camera centre by a distance in scene units**

- **Location:** `MIN_BASELINE` in
  [`crates/sfmtool-core/src/camera/epipolar.rs`](../crates/sfmtool-core/src/camera/epipolar.rs)
  and its use in `plot_epipolar_curve`
  ([epipolar-curves.md](../specs/core/camera/epipolar-curves.md)).
- **Problem:** A baseline under 1e-9 units gives no curve, whatever the unit.
  Confirmed on bull images 1 and 2: the reconstruction scaled by 1e-10 has its
  curves left out, and with both images at one centre and every coordinate
  moved by about 4e7 units, the rounding error of the centres is above 1e-9 and
  curves that mean nothing are drawn. `--undistort` draws the lines of the
  first and none of the second.
- **Proposed fix:** Compare the baseline with the anchor depth and with the
  rounding error of the centres, as `_has_baseline` in `_epipolar_display.py`
  does.
- **Effort:** Small.
- **Risk:** Low.

**`sfm epipolar` ignores the keypoints of a `sift_files` reconstruction**

- **Location:** `_observed_pixels` in
  [`src/sfmtool/visualization/_epipolar_display.py`](../src/sfmtool/visualization/_epipolar_display.py).
- **Problem:** The format says that a consumer reads an observation's
  coordinate from `keypoints_xy` in preference to the `.sift` file
  ([sfmr-file-format.md](../specs/formats/sfmr-file-format.md#trackskeypoints_xym2float32zst)),
  since a producer may store a refined position. `sfm epipolar` does so only
  for an `embedded_patches` reconstruction. Confirmed: moving every keypoint of
  a `sift_files` bull reconstruction by 20 px changes nothing in the picture.
  The shared tracks also need the `.sift` files for no other reason.
- **Proposed fix:** Use `keypoints_xy` whenever the reconstruction has it, and
  the `.sift` file only for a version 16 file without the column.
- **Effort:** Small.
- **Risk:** Low.

**`sfm sift --draw` draws the features half a pixel off**

- **Location:** `draw_sift_features` in
  [`src/sfmtool/sift/draw.py`](../src/sfmtool/sift/draw.py).
- **Problem:** The centre and the ring are drawn at the rounded position, but a
  feature at (10.5, 10.5) is at the centre of pixel (10, 10). Measured on a
  black photograph over 100 features of bull image 1, the centre's marker minus
  the feature averages (+0.466, +0.451) px. The ring was not measured.
- **Proposed fix:** Draw both at the pixel that covers the position, as
  `_covering_pixel` in `_epipolar_display.py` does.
- **Effort:** Small.
- **Risk:** Low.

> _Status (2026-12-27): **Done** — the centre and the ring are drawn at the
> pixels that cover them, by `covering_pixels` of
> `src/sfmtool/visualization/_common.py`, which `sfm epipolar` uses too. Over 78
> features of bull image 1 on a black photograph, the mean offset of the centre
> was (+0.52, +0.45) px and is (+0.02, 0.00) px, and that of the ring was
> (+0.53, +0.50) px and is (+0.01, +0.02) px, branch
> `fix-1226-18-sift-files-checked`._
