# Findings: subset-spread-shared-views

Findings made while changing the spread choice of an image subset to count
shared views and to require a link of shared points, on the branch
`subset-spread-shared-views`. The figures are in
`specs/core/geometry/image-subset-adjustment-measurements.md` § "The spread
choice". The findings below are what that rule does not solve.

## Hygiene

**A spread subset of a large capture is no better than a random one**

- **Location:** `greedy` and `sighting_gain` in
  `crates/sfmtool-core/src/geometry/bundle_adjust/image_subset/spread.rs`.
- **Problem:** on a 12,310-image capture with a drift added, one run at 1,000
  images ends with a median rotation error of 0.30°, where random subsets of
  seeds 0 and 1 end at 0.28° and 0.24°, and 0.68° was measured for a rule that
  counted first sightings and required no link. The 90% error, 1.25°, is between
  the two random ones, 1.48° and 0.99°. Its images share more points, 341,490
  against 229,684 and 219,737, so a lack of shared points does not explain the
  difference. 305 of the images outside the subset have under 20 observations
  of the points it placed, against 18 and 72 with the random subsets, and 226
  end unconstrained against 1 and 27. The likely cause is that the 256 cells
  hold equal numbers of points, about 3,000 each on this capture, so a part of the
  scene that few images see is a small share of one cell. The cell then has its
  three views from images that see its other points, and nothing asks for an
  image of that part. This cause was not tested.
- **Proposed fix:** measure first whether the 305 images' points lie in cells
  that have many views. If so, let the number of cells grow with `size`, or
  count the views of points rather than of cells, so that a point none of the
  chosen images sees keeps its gain. Run both at 1,000 and 2,000 images with
  several random seeds, since the two seeds measured differ by 0.04°. No run at
  2,000 images was made with the present rule.
- **Effort:** medium, with the measurements.
- **Risk:** medium: a finer count of the scene's parts raises the share of the
  images that few others see, which the small captures leave badly placed.

**A spread subset leaves the images with few shared points unplaced**

- **Location:** `min_link` and `greedy` in
  `crates/sfmtool-core/src/geometry/bundle_adjust/image_subset/spread.rs`.
- **Problem:** on the seoul bull at 6 images and on seattle at 6, 10 and 16,
  fewer images are fitting than with a random subset: 12.1 against 13.3 of 17,
  and 20.2, 21.8 and 22.5 against 22.1, 23.9 and 25.9 of 26. None or few of its
  fitting images are badly placed, so the images are missing and reported, not
  wrong. Seattle's last eight images have 27 to 42 observations each, and an
  image is linked at 48 equations, so few of them qualify until late. With the
  link at 24 or less, seattle at 10 images has 25.8 fitting and 1.8 to 2.3 badly
  placed; at 48, 21.8 and none. The 48 follows from the solve's defaults, but
  these small captures change on both sides of it, the seoul bull at 10 images
  going from 1.5 to 12.3 badly placed between 48 and 60.
- **Proposed fix:** none in the choice was found that places these images
  rightly. Adding a second round to the run is the better place: after the
  other points are triangulated, refine the images that ended `Unconstrained`
  against them, which gives them points the subset did not place.
- **Effort:** medium.
- **Risk:** medium: an image refined against points triangulated from images
  that are themselves slightly off carries their error.

**Very small spread subsets still leave badly placed images that are fitting**

- **Location:** `sighting_gain` in
  `crates/sfmtool-core/src/geometry/bundle_adjust/image_subset/spread.rs`.
- **Problem:** at 2 frames of Kerry Park a spread subset leaves 6.2 fitting
  images badly placed per run and a random one 6.9, and at 3 images of the dino
  4.7 against 22.0. A rule that counted first sightings left 3.2 and 1.8 in the
  same starts, so preferring second views costs something where a subset of two
  or three has only one or two views of each part. At 10 images of the dino and
  10 frames of Kerry Park a spread subset leaves 0.08 of an image per run more
  than a random one, images 42 to 51 of the reference's σ off where the bound is
  40. Eight sets of weights changed neither consistently, and one that gives a
  first view half of a second one left none at Kerry Park and more in total.
- **Proposed fix:** measure on more captures before changing the weights: the
  differences between them are smaller than those between starts. A gain that
  weighs a second view by the angle between its rays and the first's, in place
  of the direction bin, is the form most likely to help at two and three
  images, where the depth of the shared points decides the result.
- **Effort:** medium.
- **Risk:** low: the choice at larger sizes changes little with the weights.
