# Findings: bundle-adjust-keep-points

Findings made while making a reconstruction's bundle adjustment keep every
point, on the branch `bundle-adjust-keep-points`. They are outside that change.

## Spec

**The bundle adjustment's default passes do not correct the cameras of an early solve whose misplaced groups disagree with the established points**

- Location: `BundleAdjustOptions::default` in
  [bundle_adjust.rs](../crates/sfmtool-core/src/reconstruction/bundle_adjust.rs)
  and `sfm xform --bundle-adjust`; the passes are described in
  [specs/core/geometry/bundle-adjustment.md](../specs/core/geometry/bundle-adjustment.md)
  § "The passes".
- Problem: the passes measure their noise level from the points that already
  fit, so where the cameras are misplaced they set aside the observations that
  show it. On an early solve of a 143-image capture with 16,218 observations,
  322 were more than 20 px off at the start. With the focal, the distortion and
  each image's principal point and rolling shutter released, the default passes,
  at a noise level of 0.32 px, left 331 more than 20 px off and set 1,390 aside; one solve
  over every observation left 10. On a later state of the same solve the counts
  are 245 at the start, 306 with the passes and 15 with one solve. The viewer
  now starts with the passes' decision steps off for this reason, but a caller
  of the library, the binding or `sfm xform` gets them by default, and nothing
  in the report tells it that the observations set aside agree on a different
  camera pose.
- Proposed fix: decide whether the library default should change, or whether
  the passes should report an image whose set-aside observations share one
  direction of error, which a misplaced camera gives and scattered bad matches
  do not. The four test datasets are near their answers and mostly do as well
  either way
  ([figures](../specs/gui/edits/bundle-adjust.md#the-checkbox-on-the-test-data)),
  so a decision needs early solves as well.
- Effort: medium. Risk: medium, since a changed default changes every caller
  that states no options.
