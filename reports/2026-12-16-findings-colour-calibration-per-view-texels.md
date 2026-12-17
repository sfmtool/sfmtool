# Findings: colour-calibration-per-view-texels

Findings made while changing the colour calibration to read each view over
its own texels, on branch `colour-calibration-per-view-texels`. That change
covered which texels `calibrate_colour_model` and
`calibrate_uncalibrated_images` read of a view; what follows was found
outside it.

## Spec

**The colour model spec's measured figures cannot be measured again from the tree**
- Location: `specs/core/reconstruction/colour-model.md`. The figures that
  were not measured again for this change are those of: § "The fit", the
  hold of the trimmed texels (the coefficients with and without the hold,
  −4.133 against −4.186 and −2.795 against −2.845, and the 11 and 13
  rounds); § "What is kept", the fall of the leftover with a curve
  (1.3 to 1.6 standard errors), the splits and coefficients under
  "Why the response is proposed with the vignetting in the model", the
  times under "What the passes cost", and the leftover with and without
  camera 1's curve on `kerry_park`; § "The held-out leftover", the response
  table's ranges of `z` under seven groupings and per photograph with its
  two footnotes, and `dino_dog_toy`'s leftover without the response; all of
  § "The limits of the response, as measured"; and § "Calibrating the
  images that are not calibrated", the table of withheld images and its
  times.
- Problem: these figures were read with temporary instrumentation (other
  hashes for the groups and the halves, a refit per photograph, a fit with
  a term left out, a calibration with the trimmed texels never held), none
  of which is in the tree, so a change to the calibration cannot run them
  again. This change measured again what the report of a calibration
  gives, and states in § "What is used" which figures those are. The
  others are of the calibration that read every view on the texels all the
  views of its point see; on the nine checked-in reconstructions the two
  calibrations' records differ by 0.0002 to 0.0014 stops rms. The spec
  says a standing spec describes what the code is
  (`AGENTS.md` § "Structure at a glance", `specs/`), and a figure nobody
  can reproduce drifts from it one change at a time.
- Proposed fix: a measurement program in the tree, for example
  `crates/sfmtool-core/examples/colour_model_figures.rs`, that prints every
  figure the spec quotes for the checked-in reconstructions, with the
  variants it needs behind the test hooks the calibration already has
  (`ResponseTerm`, `TrimHold`) and new ones for the group and half hashes;
  then measure the listed figures again.
- Effort: medium.
- Risk: low: it adds a program and changes figures in a spec.

**A camera's vignetting `p` can move threefold for a change of 0.06% in the texels read**
- Location: `crates/sfmtool-core/src/reconstruction/colour_model/calibrate.rs`,
  `VIGNETTING_MAX_P` and the passes in `calibrate_from_tiles_with`;
  `specs/core/reconstruction/colour-model.md` § "What is kept".
- Problem: measured on 2026-12-16 on `kerry_park`'s first ground truth,
  camera 0: `F` 5.84 and `p` 0.0435 with every view read on the texels all
  views see, `F` 9.58 and `p` 0.0163 with each view read on its own, which
  adds 1,138 texels to 1,853,494. The curve's three values at the covered
  radius differ by 0.0003 stops at most and their standard errors by
  0.0002, 0.0040 and 0.0004. With the tolerance of the fits at 0.00003
  stops in place of 0.003 the two readings are 0.0426 and 0.0154, so the
  difference is not where the fits stop. `F` is read from the inverse of a
  covariance of three values estimated from eight refits. Four of the
  eleven cameras of the checked-in reconstructions read a `p` from 0.026
  to 0.039 against a bar of 0.05, so a change of this size in the data
  could turn one of their verdicts. The spec already says this of the demo
  scene, with five groups; this shows it with eight. No test asserts one
  of these verdicts.
- Proposed fix: a maintainer's decision. Candidates: more groups where a
  camera has the photographs for them, a test per channel in place of the
  joint one, or a bar set with the spread of `p` under small changes of
  the data in view.
- Effort: medium, with measurements on the nine files.
- Risk: medium: it can change which cameras keep their vignetting.
