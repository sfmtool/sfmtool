# Findings: params-normal-options

Findings made while placing `#[derive(Params)]` on the five normal steps'
settings structs in `sfmtool-core`, on branch `params-normal-options`,
outside that change.

## Spec

**The MCP tool and the Python binding name and scale the pieces' overlap differently**
- Location: `crates/sfm-explorer/src/mcp/tools.rs` (`normal_step`, which reads
  `overlap_percent`), `crates/sfm-explorer/src/mcp/tools/catalog/bench.rs`
  (the `overlap_percent` schema, 0 to `MAX_OVERLAP * 100`),
  `crates/sfmtool-py/src/bench/normal.rs` (`finite_difference_normal`'s
  `overlap`, 0 to 0.9), and `FiniteDifferenceOptions::overlap` in
  `crates/sfmtool-core/src/bench/normal.rs`.
- Problem: the same setting is `overlap`, a fraction of a piece's side, in
  Rust and Python, and `overlap_percent`, a percent, on the wire. The schema
  keeps `overlap` (the Rust name, which Python already takes), so step 2 of
  `specs/drafts/operations.md` § "Migration plan" either renames the wire
  argument and changes its scale, which breaks callers of the
  `fit_bench_track_normal` tool, or keeps a per-tool translation, which
  is the per-surface code the draft sets out to remove. No rule in
  [`specs/STANDARDS.md`](../specs/STANDARDS.md) settles which surface's name
  wins.
- Proposed fix: decide in the draft whether the wire takes the schema's
  `overlap` (a fraction) from step 2 on, with the Track View box still
  showing percent.
- Effort: small to decide; small to change the tool and its tests.
- Risk: low; the MCP tool's callers are agents reading its schema.

> _Status (2026-12-21): **Done** — the maintainer chose a fraction named
> `overlap_fraction` everywhere: `FiniteDifferenceOptions::overlap_fraction`
> and its schema name, the Python keyword and the `fit_bench_track_normal`
> argument, with Track View's box still showing a percent over the fraction
> `SplitSettings` holds, branch `normal-step-naming`._

**"Grid plane" names two different steps**
- Location: `crates/sfm-explorer/src/bench.rs` (`NormalStep::GridPlane`, which
  runs `finite_difference_normal` with `PieceLayout::Grid`),
  `crates/sfm-explorer/src/mcp/tools.rs` (`method` `grid_plane`, the same),
  and `crates/sfmtool-py/src/bench/normal.rs` (`grid_plane_normal`, which runs
  `GridPlaneNormalOptions`' nine-cell step).
- Problem: Track View's *Grid Plane Normal* and the wire's `grid_plane` are the
  finite-difference step on a grid of pieces, while `sfmtool.bench`'s
  `grid_plane_normal` is the separate nine-cell step that no viewer surface
  runs. Step 2 makes each normal step an op with an id; whichever op takes the
  id `grid_plane_normal`, one surface changes what that name runs.
- Proposed fix: name the finite-difference grid layout and the nine-cell
  step apart before step 2 gives them op ids, and record the choice in
  `specs/GLOSSARY.md`.
- Effort: small to decide; medium to rename on the surfaces that change.
- Risk: medium; a renamed method changes what scripts and agents call.

> _Status (2026-12-21): **Done** — *grid plane* names the nine-cell step
> alone. Finite Difference with the grid layout is `finite_difference` with
> `layout` `"grid"` everywhere: Track View has one *Finite Diff Normal* button
> with a *Layout* choice and one background operation, the wire's `method`
> `grid_plane` is refused as unknown and `finite_difference` takes `layout`,
> the report variant is `NormalEstimate::FiniteDifferenceGrid`, and Python's
> `kind` is `"finite_difference"` with `layout`. The glossary row says so.
> Branch `normal-step-naming`._

**A normal step's own `check` refuses values its schema takes**
- Location: the `check` methods of `GrownPlaneNormalOptions`,
  `PairwiseFlowNormalOptions`, `MaskedPlaneNormalOptions` and
  `GridPlaneNormalOptions`, and `FitOptions::resolution_is_taken`, under
  `crates/sfmtool-core/src/bench/`.
- Problem: a field range in `sfmtool-params` has an inclusive start and holds
  for one field, so the schema states a superset of what some checks take:
  - a bound above 0 is written `range = 0.0..`, which takes 0:
    `zncc_tolerance`, `target_sigma_deg`, `window_fractions`,
    `min_stage_turn_cap_deg` and the low end of `stage_turn_cap_deg` (Grown
    Plane); `fallback_radius`, `radii`, `grid_tilt_step_deg`, `tukey_c`,
    `max_sigma_deg`, `max_mean_chi2`, `single_pair_radius` and the low ends
    of the two view angles, `grid_azimuth_step_deg`,
    `correlation_length_px` and `noise_false_alarm` (Pairwise Flow);
    `max_chi2`, `max_height_sigma`, `huber`, `converged_deg` and the low
    ends of `max_view_angle_deg`, `damping` and `max_step_deg` (Masked
    Plane); and `rung_ratio`, above 1 (Grown Plane), is written
    `range = 1.0..`, which takes 1;
  - a field with `allow_non_finite` takes NaN and minus infinity, which the
    checks of `weak_turn_deg`, `stage_turn_cap_deg`, `max_sigma_deg` and
    `max_mean_chi2` refuse;
  - rules across fields have no range: `first_rung_deg` within the rung's
    bounds, `first_rung_min_deg` at most `first_rung_max_deg`,
    `min_stage_turn_cap_deg` at most `stage_turn_cap_deg`,
    `min_samples_per_patch` at most `max_samples_per_patch`,
    `max_crop_samples` at least twice `min_samples_per_patch`, `radii`
    non-empty and ascending with the two radii among them, the grid of
    normals at most 4,096, `cell_side` even, `min_read_samples` at least two
    cells and at most `max_read_samples`;
  - `fit.refine.resolution` must be 2 to 1,024 in every normal step
    (`resolution_is_taken`), but `KeypointSubpixelParams` is shared with
    kernels that raise a smaller resolution to 2, so the range is the
    enclosing step's rule and not the field's;
  - `MaskedPlaneNormalOptions::check` checks `grown_plane` only under
    `MaskedPlaneStart::GrownPlaneFirst`, while `Params::check` checks it
    always.
  The steps still run their own `check`, so nothing is taken that was
  refused; but a property sheet built from the schema shows these values as
  valid until the step refuses them.
- Proposed fix: in step 2, have each normal op run the step's `check` after
  `Params::check` and attach its error to the field it names (the draft's
  `RefineNormalsStep::check()` becoming the op's `check`), and decide in
  `specs/params.md` whether a range takes an exclusive start.
- Effort: small for the op's check; medium for an exclusive start in the
  derive, the JSON Schema output and the sheet.
- Risk: low.

**One Python keyword sets three fields of the schema**
- Location: `crates/sfmtool-py/src/bench/normal.rs` (`GrownPlaneKeywords::options`)
  and `crates/sfmtool-py/src/bench/pairwise_flow_normal.rs`, which pass
  `resolution` to `FitOptions::at_resolution`.
- Problem: the bindings' `resolution` sets `fit.localize.resolution`,
  `fit.refine.resolution` and `fit.evaluate.localize.resolution` together, and
  `max_seed_offset_px`, `max_cache_bytes`, `sigma_px` and
  `depth_likelihood_ratio_threshold` set fields of `fit` and `fit.evaluate`
  by their own names, and the `flow_` keywords set `flow.*`. The schema has
  one path per field, so a binding built from it in step 2 takes nested
  dictionaries or dotted names, and `resolution` has no single field to map
  to. `refine_normals` with `method="masked_plane"` also routes the
  grown-plane keywords to `grown_plane.*` and the four fit keywords to both
  `fit` and `grown_plane.fit`.
- Proposed fix: decide in the draft how a binding generated from a schema
  spells nested settings, and whether `resolution` stays a keyword of its own
  or becomes the three paths.
- Effort: small to decide.
- Risk: low.

**A rustdoc link in a settings doc comment shows as markup in a tooltip**
- Location: for example `FiniteDifferenceOptions::pieces` ("from
  [`MIN_PIECES`] to [`MAX_PIECES`]") in `crates/sfmtool-core/src/bench/normal.rs`,
  and most fields of `GrownPlaneNormalOptions`, `KeypointLocalizeParams` and
  `ClusterRefineParams`.
- Problem: the schema takes a field's doc comment as its tooltip
  (`specs/params.md` § "Attributes"), and many of these doc comments link to
  Rust items with intra-doc links, which a property sheet would show as
  brackets and backticks around Rust names a person using the viewer does not
  know.
- Proposed fix: decide in `specs/params.md` whether the derive strips link
  targets to their text, or whether settings doc comments avoid intra-doc
  links.
- Effort: small for stripping in the derive.
- Risk: low.
