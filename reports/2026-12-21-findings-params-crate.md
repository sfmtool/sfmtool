# Findings: params-crate

Findings made while building the `sfmtool-params` crate and its derive, on
branch `params-crate`, outside that change.

## Spec

**Core's reports write an unmeasured number as `NaN`, where the operations draft's values are null**
- Location: `crates/sfmtool-core/src/bench/normal.rs`
  (`NormalEstimate::GridPlane { off_plane, .. }`, "`NaN` when the centres fixed
  no plane"), `crates/sfmtool-core/src/bench/normal/grid_plane.rs`
  (`empty_render` fills `residual_px`, `sigma_px`, `normal_variance` and
  others with `f64::NAN`), `crates/sfmtool-core/src/bench/normal/pairwise_flow/support.rs`
  (a `Combination` with no normal has `sigma_deg` and `mean_chi2` `f64::NAN`), and
  `specs/drafts/operations.md` § "Values", which says a value that a run can
  leave null is marked optional in its schema.
- Problem: step 2 of the draft's migration plan places the `Params` derive
  on `NormalReport` and `RefineNormalsReport`. `sfmtool-params` refuses a
  non-finite float unless the field says `#[param(allow_non_finite)]`, and
  writes one as the string `"nan"` (`specs/params.md` § "Field types"), so
  a report field that holds `NaN` for "not measured" is either refused by
  `check` or published as a string, not as the `null` the draft's values
  and their binding rules ("A bound value that is missing") are written
  around. The draft does not say which of the two a report field becomes.
  No rule in [`specs/STANDARDS.md`](../specs/STANDARDS.md) covers it; it is
  a gap between the draft and the code it will be placed on.
- Proposed fix: decide in the draft, before step 2, that a value a run can
  leave unmeasured is an `Option<f64>` in the report struct (so `null` on the
  wire and optional in the schema), and convert the normal reports' `NaN`
  fields when the derive is placed on them; or that such a field takes
  `allow_non_finite` and the binding rules treat `"nan"` as missing.
- Effort: small to decide; medium to convert the normal reports' fields and
  their readers.
- Risk: low; the readers of those fields are the bench, the viewer's Track
  View and their tests.

> _Status (2026-12-21): **Done** — decided as the first proposal: a number a
> normal step leaves unmeasured is an `Option` in its report (`None` in
> Python, `null` on the wire), and the normal reports' fields and their
> readers are converted, with `specs/drafts/operations.md` § "Values" saying
> so; branch `normal-step-naming`._
