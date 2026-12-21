# Findings on branch `operations-draft-spec`

Findings found while making a change on the branch `operations-draft-spec`
(PR #1786), outside that change's scope.

## Spec

### Calibrate Colour Model's values do not sort `ColourCalibration`'s fields

- **Location**: [specs/drafts/operations.md](../specs/drafts/operations.md)
  § "The colour steps' values", the **Calibrate Colour Model** paragraph.
- **Problem**: the paragraph names some fields of `ColourCalibration`
  ([`colour_model/calibrate.rs`](../crates/sfmtool-core/src/reconstruction/colour_model/calibrate.rs))
  as values ("among them" the held-out leftovers, the per-image record
  standard errors and `options`) but does not say what the others are.
  The struct also holds `model`, the fitted model, which is object state of
  the `Replaces` output rather than a value, and fields the paragraph does
  not mention: `state` (whether any image was calibrated),
  `image_connected_sets`,
  `image_observation_counts`, `point_count`, `observation_count`,
  `common_texel_count`, `clipped_texel_count`,
  `uncorrected_spread_stops_rgb`, the camera vignetting and response
  standard errors, statistics and reasons, `keep_passes`,
  `judged_fit_returned`, `rounds` and `converged`. The same gap was fixed for
  Clear Inconsistent Colour's report on this branch.
- **Proposed fix**: list which of `ColourCalibration`'s fields are values,
  keyed how (per image, per camera), and say that `model` is the output's
  object state, checking each against the code.
- **Effort**: small. **Risk**: none; a draft only.
