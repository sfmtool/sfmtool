# Findings: rotation-init-passes

Findings made while moving the rotation initialisation's finishing adjustment
to the adjustment in passes, on branch `rotation-init-passes` (PR #1778), outside that
change.

## Spec

**Step 3c-ii's clean far-field measurement does not reproduce**
- Location: `specs/core/geometry/bundle-adjustment-measurements.md`
  § "Growth and the rotation initialisation on the passes", the paragraph
  "The rotation initialisation", and § "The consensus start on the passes",
  the sentence "Without moved keypoints, on the six seeds of 10 and of 24
  images, the start moves the passes' median rotation error by at most
  0.0005° ... on 4 of those 12 scenes no round lowered σ and nothing
  changed".
- Problem: the first says the passes at their defaults matched the schedule
  to 0.0003° on those scenes, with every inlier fraction at 0.999 or 1. Run
  with the far field started from the growth's midpoints, as both
  measurements ran it, at `min_images` 2 and `max_images` 40 (the harness of
  the second), the passes with and without the consensus start left every
  posed image of 4 of the 12 clean scenes classed stuck, ended
  `Degenerate`, set aside 123 to 265 points and ended 0.011° to 0.31° off
  where the schedule ended 0.003° to 0.048° off; those 4 are the scenes
  where the second says no round lowered σ. The options step 3c-ii ran at
  are not recorded, so whether it measured other cores is not known. The
  section § "The rotation initialisation on the passes" now gives the
  measurement with the far field started at its rays' direction, which is
  what the rotation initialisation runs.
- Proposed fix: state the options of step 3c-ii's runs in its paragraph, or
  replace its clean-scene sentence with a pointer to the new section; add to
  the consensus start's sentence that the 4 scenes it left unchanged were
  ones the passes failed from the midpoint start.
- Effort: small.

**The passes set aside about a sixth of the points of clean 24-image far-field cores**
- Location: `crate::geometry::rotation_init` on
  `far_field_scene(24, 130, 160, 0.2, Lcg(12 | 13 | 16))`, `min_images` 2,
  `max_images` 40 (`specs/core/geometry/bundle-adjustment-measurements.md`
  § "The rotation initialisation on the passes").
- Problem: with every image posed and the rotations at the schedule's to
  0.001°, the passes with the consensus start leave 233 to 245 of about 280
  points placed, and without it 186 to 196; the schedule keeps every point.
  On these scenes the smallest inlier fraction is 0.62 to 0.64 under both, so
  about a third of some images' observations fit no pose, on a scene
  generated without mismatches. Whether the scene's generator gives these
  observations (a point near the image edge, or a near point the far-field
  homography takes in) or the passes' track test sets aside sound points is
  not known.
- Proposed fix: list the set-aside points of one scene with their
  observations' residuals at the true poses, and either change the scene or
  record why the passes set them aside.
- Effort: small to medium.
