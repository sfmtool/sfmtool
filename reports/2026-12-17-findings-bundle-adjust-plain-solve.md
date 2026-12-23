# Findings: bundle-adjust-plain-solve

Findings found while adding the plain solve, `bundle_adjust_solve`, step 1 of
[specs/drafts/bundle-adjustment-inclusion.md](../specs/drafts/bundle-adjustment-inclusion.md),
on the branch `bundle-adjust-plain-solve`.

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
