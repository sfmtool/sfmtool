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

> _Status (2026-12-15): **Partially done** — since the response's standard
> error is read by a jackknife over groups of photographs, `kerry_park`'s
> second ground truth keeps no response, so its nested-split figures are
> again those of the calibration it runs; the figures on `dino_dog_toy` and
> Track View's mapping time remain to be measured, branch
> `colour-model-response-term`._
>
> _Status (2026-12-15): **Not done** — with the response kept only where it
> is better held out in two channels and its `z` is at least 3,
> `kerry_park`'s second ground truth keeps both responses again, so its
> nested-split figures are again those of a calibration that fits none, as
> `dino_dog_toy`'s are; they and Track View's mapping time remain to be
> measured, branch `colour-model-response-term`._

## Code

**The reader names no missing entry of the version 19 colour model**

- **Location:** `read_colour_model_section` in
  [crates/sfmtool-sfmr-format/src/read.rs](../crates/sfmtool-sfmr-format/src/read.rs).
- **Problem:** A file of version 19 or later that lacks one of the seven
  entries version 19 added under `colour_model/` (other than
  `metadata.json`, which is named), such as
  `colour_model/image_exposure_offsets.{N}.float32.zst`, is refused with
  the ZIP reader's "specified file not found in archive", which does not
  say which entry is missing, while `verify_sfmr` names it ("the file has
  no …, which every file of version 19 or later carries"). The three
  response entries of version 20 are named by the reader since this
  change.
- **Proposed fix:** Check every entry of the section before reading, as
  the verifier does, and refuse the first missing one by name; extend the
  format test that removes each response entry to the seven.
- **Effort:** a few lines and a test loop. **Risk:** none.
