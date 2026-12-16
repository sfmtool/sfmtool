# Findings: colour-model-response-term

Findings made while writing the specs of the colour model's response term
(`.sfmr` version 20) on the branch `colour-model-response-term`, outside
what that change covers.

## Spec

**Figures measured with no response fitted**

- **Location:** [specs/core/reconstruction/colour-model.md](../specs/core/reconstruction/colour-model.md)
  § "What it reports" (the table of withheld images on `dino_dog_toy`), §
  "The held-out leftover" (the nested-split figures on `dino_dog_toy` and
  `kerry_park`), and [specs/gui/track-view.md](../specs/gui/track-view.md)
  § "Colour Correction" (the mapping time per tile and hover view).
- **Problem:** `dino_dog_toy` and `kerry_park` keep a response, and the
  Track View mapping now runs the response's decode and inverse; these
  figures were measured before the term and are labelled as from
  calibrations that fit no response, or not labelled (the Track View time).
- **Proposed fix:** Measure them again with the default calibration and
  replace the figures.
- **Effort:** an hour of runs. **Risk:** none.

> _Status (2026-12-15): **Not done** — under the keep rule as built (better
> held out in stored levels pooled over the channels, then `z` of at least
> 3), `dino_dog_toy` and both of `kerry_park`'s ground truths keep their
> responses, so all the figures
> named here are still those of calibrations that fit none; they and Track
> View's mapping time remain to be measured, branch
> `colour-model-response-term`._
