# Findings: subset-stuck-image-pose

Findings made while changing the image subset adjustment to carry the images it
cannot refine with the subset's nearest images, on the branch
`subset-stuck-image-pose`. The rule is in
`specs/core/geometry/image-subset-adjustment.md` § "The carried poses", and its
figures in `specs/core/geometry/image-subset-adjustment-measurements.md` § "The
carried poses".

## Hygiene

**Images that are not placed keep a pose in another frame than the result's**

- **Location:** `bundle_adjust_image_subset_consensus` in
  `crates/sfmtool-core/src/geometry/bundle_adjust/image_subset_consensus.rs`,
  for an image flagged `ConsensusFlag::Unplaced`, and
  `bundle_adjust_image_subset` in
  `crates/sfmtool-core/src/geometry/bundle_adjust/image_subset.rs`, for an
  image of the subset that the passes class `Stuck` or `Unconstrained`.
- **Problem:** the adjustment of a subset fixes no gauge, so the images it
  places end in a frame other than the one the call was given its poses in. The
  consensus writes its poses in the reference run's frame and leaves an
  unplaced image at the pose it was given, so the two are not in one frame. An
  image of a subset with no observation the passes read keeps the pose it was
  given in the same way, and one they class stuck keeps the pose the last solve
  left it at. The reports name these images, and their specs say what pose they
  have. How far off they are was not measured.
- **Proposed fix:** apply `carry_poses` to them: in the consensus, carry the
  unplaced images from the start to the consensus poses by the images the runs
  agree on, and in one run carry the images of the subset that are not
  fitting by those that are. Measure both first on the starts the carried
  poses were measured on.
- **Effort:** small for the code, medium with the measurements.
- **Risk:** low: no point is placed from such an image.
