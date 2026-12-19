# Findings: bundle-adjust-plain-solve

Findings found while adding the plain solve, `bundle_adjust_solve`, step 1 of
[specs/drafts/bundle-adjustment-inclusion.md](../specs/drafts/bundle-adjustment-inclusion.md),
on the branch `bundle-adjust-plain-solve`.

## Spec

**Observations outside the solved set still shape a round's anchors, in-front floor and spline reach**

- **Location:** `free_point_anchors`, `in_front_floor` and `reach_target` in
  [crates/sfmtool-core/src/geometry/bundle_adjust.rs](../crates/sfmtool-core/src/geometry/bundle_adjust.rs);
  [specs/drafts/bundle-adjustment-inclusion.md](../specs/drafts/bundle-adjustment-inclusion.md)
  § "The other decisions inside the solve".
- **Problem:** Three per-round quantities read every supplied observation, not
  only those the round solves over: each free point's inverse-depth anchor is
  the centroid of the cameras of all its observations, the in-front floor is a
  fraction of the median in-front measure over all observations of finite
  points, and a released spline's reach target is set by each camera's
  farthest supplied observation. Under the schedule a trimmed observation
  already counts toward them; under the plain solve an observation its caller
  left out does too. None of them changes which observations are solved over,
  and corrupting a left-out observation's pixel changes nothing the plain
  solve returns (`an_observation_left_out_does_not_move_the_solve`, which runs
  without a spline release), but a set-aside mismatch far out in the image
  raises its camera's reach target under the trend regularization, and an
  image whose observations of a point are all set aside still pulls that
  point's anchor. The draft's table of decisions inside the solve does not
  list them, so step 2 has no statement of whether they read the included set.
- **Proposed fix:** Decide in the draft, before step 2, whether the anchor and
  the reach read the included observations; if they do, pass the solve's set
  to `free_point_anchors` and `reach_target` under the plain solve only, so
  the schedule's answers stay bit for bit, and add the rows to the table.
- **Effort:** Small.
- **Risk:** Low; the schedule path is unchanged either way.

> _Status (2026-12-18): **Done** — decided and specified in bundle-adjustment.md § "The plain solve", with rows in the draft's table: a free point's anchor now reads the observations the plain solve is given less those its guard sets aside (the schedule's anchors and every parity are unchanged, and leaving an observation out is now bit for bit the solve with it removed wherever the floor and the reach below come out the same); the in-front floor's median and the spline's reach target keep reading every supplied observation, the floor because the set it is read over changes no verdict, the reach so that a set-aside observation's pixel stays within the map for the next pass to re-admit it. Branch `bundle-adjust-in-passes`._

## Hygiene

**The kernel does not check `protected_loss_scale`**

- **Location:** `bundle_adjust` and `bundle_adjust_solve` in
  [crates/sfmtool-core/src/geometry/bundle_adjust.rs](../crates/sfmtool-core/src/geometry/bundle_adjust.rs)
  and [bundle_adjust/inclusion.rs](../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion.rs);
  `solve_lm` multiplies it into the protected observations' loss scale.
- **Problem:** Every other numeric setting of the solve is checked
  (`SplineTrendWeight`, and the plain solve's `SolveSetting` and
  `GuardSigmas`), but `protected_loss_scale` is accepted as zero, negative or
  `NaN`, which makes the protected observations' soft-L1 scale zero or `NaN`.
  What the solve then returns is not confirmed by running.
  [STANDARDS.md § Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics)
  asks a public function to validate its input and return an error.
- **Proposed fix:** Refuse a `protected_loss_scale` that is not positive and
  finite where a protected mask is given, with a `BaInputError` variant, in
  the shared `check_inputs`.
- **Effort:** Small.
- **Risk:** Low; check the callers pass `DEFAULT_PROTECTED_LOSS_SCALE` or a
  positive value.
