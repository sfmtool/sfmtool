# Findings: bundle-adjust-resect-stuck

Findings found while adding the resection of stuck images,
`resect_stuck_images`, step 2b of
[specs/drafts/bundle-adjustment-inclusion.md](../specs/drafts/bundle-adjustment-inclusion.md),
on the branch `bundle-adjust-resect-stuck`.

## Spec

**`gather_image_correspondences` gathers rows that `resect_pose` refuses**

- **Location:** `usable_for_resection` and `gather_image_correspondences` in
  [crates/sfmtool-core/src/geometry/reconstruction_growth/steps.rs](../crates/sfmtool-core/src/geometry/reconstruction_growth/steps.rs);
  `resect_pose` in
  [crates/sfmtool-core/src/geometry/resect_pose.rs](../crates/sfmtool-core/src/geometry/resect_pose.rs);
  [specs/core/geometry/growth-steps.md](../specs/core/geometry/growth-steps.md).
- **Problem:** `gather_image_correspondences` says its result's `uv` and
  `points` "are what `resect_pose` takes", and gathers every observation of a
  point whose row is placed, which `usable_for_resection` tests by the first
  coordinate alone (`row[0].is_finite()`), as the glossary's **placed**
  defines it. It passes each observation's pixel through unchecked.
  `resect_pose` refuses a point row with any non-finite coordinate
  (`ResectPoseError::NonFinitePoint`) and a pixel with one
  (`NonFiniteObservation`). So a row `[1, NaN, 2]`, or a `NaN` pixel, gathered
  as documented makes the documented next call an error, where growth's own
  path, which calls `resect_one` directly, reads such a row as it is and
  counts it against the inlier fraction. Found by reading the code, not
  confirmed by running. `resect_stuck_images` filters the rows itself before
  gathering, so it is not affected.
- **Proposed fix:** Either have the gathering leave out a row or a pixel with
  any non-finite coordinate, and say so in growth-steps.md, or have the
  documentation of `gather_image_correspondences` say that such a row passes
  and that `resect_pose` refuses it. The first keeps the two composable.
- **Effort:** Small.
- **Risk:** Low; a well-formed reconstruction has no such row.
