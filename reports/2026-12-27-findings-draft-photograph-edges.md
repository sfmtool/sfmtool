# Findings: draft-photograph-edges

Findings made while writing the draft `specs/drafts/geometric-annotations.md`
on the branch `draft-photograph-edges`, which changes no code. The finding
below was met while checking the draft's account of what happens to stored
measurements when an image is dropped.

## Hygiene

**An inline comment in `subset_by_image_indices` misstates which measurement rows are kept**

- **Location:** the comment above `let new_measurements = MeasurementsData {`
  in `SfmrReconstruction::subset_by_image_indices`,
  `crates/sfmtool-core/src/reconstruction/edit.rs` (near line 610).
- **Problem:** the comment says "keep only rows whose both observing images
  survive, remapping both image indexes". The function it calls,
  `subset_distance_measurements` in the same file, keeps a row whose present
  endpoints all lie in kept images, and an absent endpoint never drops its
  row: the loop visits only the endpoints that are present. Its doc comment
  says so. A reader of the inline comment would conclude that a row with one
  endpoint placed is dropped. It breaks no section of `specs/STANDARDS.md`;
  it is a comment that contradicts the code it describes.
- **Proposed fix:** reword the comment to "keep the rows whose present
  endpoints all lie in kept images, with their new image indexes", or drop it
  in favour of the doc comment of `subset_distance_measurements`.
- **Effort:** trivial.
- **Risk:** none: a comment only.
