# Findings: bundle-adjust-callers-reconstruction

Findings made while switching the reconstruction-level bundle adjustment to
the passes (step 3a of `specs/drafts/bundle-adjustment-inclusion.md`), on the
branch `bundle-adjust-callers-reconstruction`. Each is outside that change.

## Hygiene

**`bundle_adjust_in_passes` leaves the bar short when the passes settle early**

- **Location:** `crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes.rs`,
  `bundle_adjust_in_passes`, the loop over `progress.split_evenly(options.max_passes)`.
- **Problem:** each pass takes an even share of the range up to `max_passes`
  (8), and passes that settle after 3 break out of the loop with the bar at
  3/8 of their range; nothing reports the rest. On the reconstruction-level
  adjustment's test fixture the last fraction reported was 0.42 of the whole
  call before the reconstruction-level code moved it to the end of the
  passes' share itself (`p_passes.set_fraction(1.0)`). A direct caller of the
  passes, `sfmtool.geometry.bundle_adjust_in_passes` among them, still sees the
  bar stop short and then jump.
- **Proposed fix:** set the fraction to 1 on `progress` when the passes end,
  in `bundle_adjust_in_passes` itself, and drop the reconstruction-level
  call's own `set_fraction`.
- **Effort:** small. **Risk:** low; a test reads the last fraction.

**`EditedReconstruction.bundle_adjust` takes no `progress` and cannot be stopped**

- **Location:** `crates/sfmtool-py/src/reconstruction/edited.rs`,
  `bundle_adjust`, which runs `core_bundle_adjust(&value, &options,
  &Progress::none())` under `py.detach`.
- **Problem:** the binding runs the whole adjustment, now several solves and
  each stuck image's resection on the rayon pool, with no `Progress`, so
  Ctrl+C does not reach it and a caller sees nothing until it returns. The
  other bindings that run on the pool take `progress` and are watched every
  50 ms ([specs/python-bindings.md § Signal handlers during a run](../specs/python-bindings.md#signal-handlers-during-a-run));
  `specs/STANDARDS.md` asks a function that can run longer than about a
  second to take a `&Progress`, which the core function does and the binding
  does not pass on.
- **Proposed fix:** take `progress=None` and run through `progress::run` with
  `Watch::Polled`, raising `InterruptedError` on a cancel, as
  `bundle_adjust_in_passes`' binding does.
- **Effort:** small. **Risk:** low.

## Spec

**The `--bundle-adjust` example output was measured under the schedule**

- **Location:** `specs/cli/reconstruction/xform/xform-command.md`
  § "Per-image releases", the `text` block after the per-image examples.
- **Problem:** its three lines (the focal change, the per-image widths and
  `rolling shutter on rows chosen: cost 1771.1 with rows, 1772.1 with columns
  over 1273 observations, both solves run to the end`) are the output of a run
  under the default schedule. Under the passes, the default since step 3a,
  the race on the seoul bull switched to `SFMTOOL_PINHOLE` stops its trailing
  solve early (`columns stopped at round 1, iteration 11 ... (gap 111.9 over
  1199 observations)` with the rates alone released), so the block no longer
  shows what the command prints. Not re-measured with both corrections
  released, as the block's release line says.
- **Proposed fix:** run the command the block describes and replace the three
  lines with its output.
- **Effort:** small. **Risk:** none.

**A rebuilt ranged point keeps the error of the position it was rebuilt from**

- **Location:** `rebuild_ranged_out_of_solve` in
  [crates/sfmtool-core/src/reconstruction/bundle_adjust.rs](../crates/sfmtool-core/src/reconstruction/bundle_adjust.rs).
- **Problem:** a ranged point that took no part in the final solve is moved
  back onto its distance from the final poses, but its stored
  `rms_reprojection_error`, and its share of `median_residual_after`, are the
  final solve's residuals at its position before the move. The stored error
  then belongs to a slightly different position from the one stored. The
  point's observations are all set aside as mismatches in this case, so the
  difference is small; found by reading the code in the third audit of step
  3a, not measured.
- **Proposed fix:** recompute the rebuilt points' residuals at their new
  positions before the errors and the median are written.
- **Effort:** small. **Risk:** low.
