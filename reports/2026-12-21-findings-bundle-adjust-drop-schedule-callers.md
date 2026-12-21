# Findings: bundle-adjust-drop-schedule-callers

Findings made while taking the schedule out of the bundle adjustment's
callers and bindings (step 4a of
[specs/drafts/bundle-adjustment-inclusion.md](../specs/drafts/bundle-adjustment-inclusion.md)),
on the branch `bundle-adjust-drop-schedule-callers`. They are outside that
change.

## Spec

**No test checks that a later scanlines race starts from the previous winner's state**

- Location: [specs/core/reconstruction/bundle-adjust.md](../specs/core/reconstruction/bundle-adjust.md)
  § "The rolling-shutter scanlines" ("Each later race starts from the state the
  previous winner reached"),
  `several_unknown_cameras_are_raced_in_order_each_picking_its_own` in
  [corrections.rs](../crates/sfmtool-core/src/reconstruction/bundle_adjust/tests/corrections.rs).
- Problem: the spec says each later race of several `Unknown` cameras starts
  from the poses, points, cameras and image adjustments the previous winner
  reached. The test that checked it compared one adjustment of two
  `Unknown` cameras, bit for bit, with two adjustments in sequence, the second
  started from the first's answer. That comparison held only under a
  schedule, where a second adjustment runs the same solves the first ran; it
  went with the schedule in step 4a, since under the passes a second call runs
  the passes again before its race. The two-camera test now checks the race
  order and each camera's choice, and nothing checks the starting state, so a
  stated behaviour has no test that could fail on it
  ([STANDARDS.md](../specs/STANDARDS.md#tests-assert-something-that-can-fail)).
- Proposed fix: record the state each race solve starts from (for example the
  first `start_cost` of each race's rounds in a recording `Progress`, or a
  test-only hook in `race.rs`) and assert that the second race's start equals
  the first race winner's end; or compare the second race's solves with
  `solve_over` run by hand from the first winner's state.
- Effort: small to medium. Risk: low; test only.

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
