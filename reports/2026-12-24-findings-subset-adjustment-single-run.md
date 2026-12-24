# Findings: subset-adjustment-single-run

Findings made while building one run of the subset pipeline,
`bundle_adjust_image_subset`, on the branch `subset-adjustment-single-run`.
The findings below are outside that change.

## Spec

**The passes report `Settled` when every solve stopped at its iteration budget**

- **Location:** `crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes.rs`,
  the `settled` test of `bundle_adjust_in_passes`, and
  `specs/core/geometry/bundle-adjustment.md` § "When the passes stop".
- **Problem:** the settle test reads the loss scale, the fall in σ, the
  resections, the newly stuck images and the changed share of the decisions,
  and not how the pass's solve ended. On an early solve of a 143-image
  capture (the one measured in
  `specs/core/geometry/image-subset-adjustment-measurements.md`), the passes
  at their defaults from its stored poses ran three passes whose solves each
  stopped at the 60-iteration budget (`round_end` `Stopped`), the last with a
  largest rotation step of 1.7°, and ended `Settled`. A caller reading
  `PassesEnd::Settled` as the minimum is told the passes settled where each
  solve was still moving. The spec says the decisions alone do not show the
  solve reached the noise, and adds the σ-fall rule for that, but σ fell by
  less than a tenth over each of these solves while they still moved.
- **Proposed fix:** decide whether a pass whose solve ended `Stopped` may
  settle the passes. Either it may not, so that the passes run on to
  `max_passes` and end `PassLimit`, or it may, and the spec says so and
  `PassesEnd::Settled` is documented as not implying a converged solve, with
  the last pass's `round_end` the field to read. Measure the first on the
  passes' measurement captures, where it could add passes.
- **Effort:** small for the documentation; small to medium for the rule,
  with the measurements.
- **Risk:** low for the documentation. Changing the rule changes how many
  passes some adjustments run, the growth loop's among them.
