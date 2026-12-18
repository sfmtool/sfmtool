# Findings: masked-plane-colour-bit-rule

Findings found while making the colour test the masked-plane normal's bit
rule for a view of a calibrated image, on the branch
`masked-plane-colour-bit-rule`.

## Spec

**Two runs of clearing inconsistent colour on one file reported different bars**

- **Location:** `clear_inconsistent_colour_at_views` in
  [crates/sfmtool-core/src/reconstruction/inconsistent_colour.rs](../crates/sfmtool-core/src/reconstruction/inconsistent_colour.rs)
  and its binding `SfmrReconstruction.clear_inconsistent_colour`;
  [specs/core/bench/masked-plane-colour-rule-measurements.md](../specs/core/bench/masked-plane-colour-rule-measurements.md)
  and
  [specs/core/reconstruction/clear-inconsistent-colour-measurements.md](../specs/core/reconstruction/clear-inconsistent-colour-measurements.md),
  which give the bar of the maintainer's local
  `dino_dog_toy_solve_v01-with-surfaces.sfmr` as 11.53.
- **Problem:** The change's auditor ran the step from Python on that file,
  calibrated, and read a bar of 11.562 with 6,147 points kept, where the
  change's own runs read 11.530 with 6,146 kept. The cause is not known. It
  was not reproduced on the branch: there the binding gives a bar of
  11.530060768127441, a minimum region of 15 and 6,146 points kept, both on
  the file calibrated in memory by `calibrate_colour_model` at its defaults
  and on that result saved and loaded again, whose colour model is equal
  value for value; a call of the core through an in-crate test on the saved
  file reads the same bar. So the binding and the core do not differ in an
  option default or in how they read the file, as far as those runs show.
  What differed in the auditor's run was not recorded: a calibration at
  other options, another copy of the file, or a run whose photographs were
  read another way are each possible. The step's spec says a run's report
  is the same for every thread count; if the two bars came from the same
  input, that statement does not hold.
- **Proposed fix:** Run the step twice on the same calibrated file in two
  fresh processes, and once more with another thread count, and compare the
  whole reports. If they agree, the difference was in the input and nothing
  changes. If they differ, find the pass whose result depends on the run
  (the noise-floor fit's row sample and the null views' order are the
  places to look first) and make it deterministic.
- **Effort:** Small to check; unknown if a nondeterminism is found.
- **Risk:** Low. The bars are quantiles, so a small difference in the bar
  moves few flags, but a measurement that cannot be repeated cannot be
  compared between two builds.
