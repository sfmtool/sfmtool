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
