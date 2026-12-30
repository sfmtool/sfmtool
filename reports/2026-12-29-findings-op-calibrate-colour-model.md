# Findings: op-calibrate-colour-model

Findings made while making an op of Calibrate Colour Model, on branch
`op-calibrate-colour-model`, outside that change.

## Hygiene

**`sfm xform --calibrate-colour-model` runs through a transform of its own**
- Location: `src/sfmtool/xform/_colour_model.py` (`CalibrateColourModelTransform`, `_joint_summary`) and `crates/sfmtool-py/src/colour_model.rs` (the report of `SfmrReconstruction.calibrate_colour_model`).
- Problem: Calibrate Colour Model is an op, and this option does its edit without it. So the words for why a camera's vignetting or response is not kept are written once in Rust, in the op's text, and once in Python, in the summary. Every option whose edit is an op is to run through `OpTransform` ([operations.md § "Settled choices"](../specs/drafts/operations.md#settled-choices)). One thing is missing for this one: the option takes `images=uncalibrated`, which runs `SfmrReconstruction.calibrate_uncalibrated_images`, and that calibration is no op. It is the constant `CALIBRATE_IMAGES_NOT_CALIBRATED` of `crates/sfm-explorer/src/background/mod.rs`, with a job of its own in `state/edits/colour_model.rs`. `images` also chooses between two edits, where a row of `_TRANSFORM_OPTIONS` that runs an op names one.
- Proposed fix: make Calibrate Images Not Calibrated a registered op. Then have the parser of the option read `images` and give the `OpTransform` of the one op or of the other, with the rest of the option's value as that op's settings, and remove `CalibrateColourModelTransform`. The step then prints the op's sentence in place of the stages and the summary, its description becomes `Calibrate colour model`, and what the op refuses, a reconstruction with no posed image among it, exits with status 2; the release notes say so.
- Effort: medium.
- Risk: medium: scripts may read the printed lines or the exit status.

> _Status (2026-12-29): **Partially done** — Calibrate Images Not Calibrated is the op
> `calibrate_uncalibrated_images`, and its constant and job are gone. The option still runs
> `CalibrateColourModelTransform` for both, branch `op-calibrate-uncalibrated-images`._
