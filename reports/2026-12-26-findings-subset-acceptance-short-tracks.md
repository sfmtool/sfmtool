# Findings: subset-acceptance-short-tracks

Findings made while judging the images outside an image subset at a noise level
corrected for the subset's short tracks, on the branch
`subset-acceptance-short-tracks`. The finding below is outside that change.

## Hygiene

**An image placed against a subset from little evidence can be wrong and reported fitting**

- **Location:** `refine_one` in
  `crates/sfmtool-core/src/geometry/bundle_adjust/pose_refinement.rs`, the
  `min_observations` test and the placement test, as
  `bundle_adjust_image_subset` calls them
  (`crates/sfmtool-core/src/geometry/bundle_adjust/image_subset.rs`).
- **Problem:** an image is refined from as few as 6 observations of adjusted
  points and is fitting where half of its observations are within the inlier
  bound. On a 12,310-image video capture, the wrongly placed images among those
  a wider bound admits were mostly ones with under about 50 observations of
  adjusted points, where the median image has about 880. On the four test-data
  captures the same holds, but a bound on the count does not carry over between
  them: under 50 observations refuses 219 of 300 badly placed images and 263
  of 604 others
  (`specs/core/geometry/image-subset-adjustment-measurements.md` § "The
  evidence an image is placed from"). No bound was added, because none was
  found whose value follows from something other than those captures and which
  keeps the rightly placed images.
- **Proposed fix:** the most promising measure is the displacement expected
  from the pose's own covariance, the inverse of the refinement's normal
  equations at the placement noise level, which is in pixels per noise level on
  every capture. Over 10 of the reference's σ it refuses 122 of the 300 and 19
  of the 604. Report it for each image from the refinement, measure it on large
  captures, and then decide whether a multiple of the noise level refuses an
  image or the consensus reads it as a weight. It would also refuse 163 of
  4,002 rightly placed images that fit at the subset's own σ, so a maintainer
  has to accept that cost or limit the bound to the images only the placement
  noise level admits.
- **Effort:** medium, with the measurements.
- **Risk:** medium: a bound set too tight removes images from the sparse parts
  of a capture, which have few observations and are rightly placed.
