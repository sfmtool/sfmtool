# Findings: bundle-adjust-drop-schedule-kernel

Findings made while taking the schedule out of the bundle adjustment kernel
(step 4b of
[specs/drafts/bundle-adjustment-inclusion.md](../specs/drafts/bundle-adjustment-inclusion.md)),
on the branch `bundle-adjust-drop-schedule-kernel`. They are outside that
change.

## Spec

**One derivation of a per-image correction's width does not reach the floor on corrections that do not vary**

- Location: [specs/core/geometry/bundle-adjustment.md](../specs/core/geometry/bundle-adjustment.md)
  § "Open questions" ("The per-image prior's floor and passes") and § "The
  per-image release" ("The widths are derived before the second round");
  `corrections_that_do_not_vary_derive_the_floor` in
  [corrections.rs](../crates/sfmtool-core/src/geometry/bundle_adjust/tests/per_image/corrections.rs).
- Problem: the plain solve derives its widths once, from its first round under
  the loose prior, and every solve, a pass's included, starts again from the
  loose prior. On the test's scene of 30 images whose radial corrections and
  rolling-shutter rates are all zero, at 0.3 px of pixel noise, the derived
  rolling-shutter width is 3.6e-4 after one plain solve (the radial
  width reaches the floor), 3.7e-4 after the passes and
  3.7e-4 after three plain solves in sequence, against the floor of 1e-4 that
  the default trim schedule's three rounds, deriving before each of its later
  rounds, reached. The test now runs at 0.02 px of noise, where one derivation
  reaches the floor. The spec states that deriving again on the same
  observations gives the same width "rather than ratcheting it down", and
  leaves open whether one derivation is enough; these figures bear on both and
  are not in the spec or the measurements.
- Proposed fix: measure the derived widths of the per-image corrections and of
  each image's focal and principal point after one derivation, after a
  derivation per pass and after repeated derivation within one solve, on the
  synthetic scenes and the dino candidate, and settle the open question with
  them; until then, record the figures above under the open question.
- Effort: medium (a measurement). Risk: low for the record; a change of when
  the widths are derived changes every solve with a per-image release.
