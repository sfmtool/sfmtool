# Findings: bundle-adjust-drop-schedule-callers

Findings made while taking the schedule out of the bundle adjustment's
callers and bindings (step 4a of
[specs/drafts/bundle-adjustment-inclusion.md](../specs/drafts/bundle-adjustment-inclusion.md)),
on the branch `bundle-adjust-drop-schedule-callers`. They are outside that
change.

## Hygiene

**No Python test reads an unstopped race's report through `EditedReconstruction.bundle_adjust`**

- Location: `scanlines_race_to_py` (the race dict's `stop: None` and
  `stopped_early: False` branch) reached from
  [edited.rs](../crates/sfmtool-py/src/reconstruction/edited.rs);
  [test_edited_reconstruction_rust_bindings.py](../tests/rust_bindings/reconstruction/test_edited_reconstruction_rust_bindings.py).
- Problem: the Python test of the scanlines race read a race whose early stop
  did not fire only under the default schedule, which step 4a removed. Under
  the passes the fixture's race stops early, and the binding offers no setting
  of the early stop, so the `None` branch of the report's `stop` is reached
  from Rust (`the_winner_of_a_stopped_race_is_the_solve_it_would_be_alone`
  in corrections.rs, through `full_race`) but not through the binding. Not confirmed by a coverage run.
- Proposed fix: find a fixture whose race the rule does not stop under the
  passes (a near tie, as the seoul bull switched to `SFMTOOL_PINHOLE` was under
  the schedule), or bind `scanlines_early_stop` on
  `EditedReconstruction.bundle_adjust`, and assert the `None` stop there.
- Effort: small. Risk: low.
