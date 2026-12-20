# Findings: robust-point-fit

Findings made while adding the consensus fit to the point fit
(`PointFit::Consensus`, `specs/core/reconstruction/triangulation-rules.md`
§ "The consensus fit"), on branch `robust-point-fit` (PR #1766), outside that change.

## Hygiene

**The array forms of the triangulation rules panic on caller input**
- Location: `crates/sfmtool-core/src/reconstruction/triangulation/points.rs`:
  `triangulate_points_from_rays` (the `assert_eq!` on `dirs` and `centres`, on
  `marks`' length, and the `assert!` refusing the likelihood rule),
  `check_distances` (the distance rule's length and the ray form's refusal), and
  `from_observations`, reached by `triangulate_points_from_observations` (the
  lengths of `obs_point` and `uv`, of `marks`, of `translations`, and
  `likelihood.sigma_px`), and `triangulate_points_through_cameras`'
  `image_camera` length.
- Problem: these are public functions of `sfmtool-core` that refuse bad input
  with `assert!` rather than an error, which
  [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics)
  forbids. The Python binding checks every one of these before the call, so no
  Python input reaches them; a Rust caller does. The consensus fit added on this
  branch adds no assertion: its bound is checked by `ConsensusOptions::new`, and
  the ray form reads every observation under it, as it ignores `bar_px`.
- Proposed fix: return `Result<TriangulatedPoints, TriangulatePointsError>`
  from the two public array forms, with a variant per refusal, and have the
  binding map it to `ValueError` instead of repeating the checks; update the
  callers (the bundle adjustment's re-estimation, growth, the bench, the
  retriangulation), which pass arrays they built and can `expect` the result.
- Effort: medium (about a dozen call sites, and the spec's Binding section).
- Risk: low.

**The array forms of the triangulation rules take no `Progress`**
- Location: `crates/sfmtool-core/src/reconstruction/triangulation/points.rs`
  (`triangulate_points_from_observations`, `triangulate_points_from_rays`);
  the binding `sfmtool.reconstruction.triangulate_points`
  (`crates/sfmtool-py/src/reconstruction/triangulate_points.rs`).
- Problem: on the dino ground truth's tracks repeated twenty times over
  (24 860 points, 468 640 observations), the observation form takes about 2 s
  through the binding, with either fit
  (`specs/core/reconstruction/triangulation-rules.md` § "The consensus fit",
  "Cost"), and a reconstruction of a few hundred thousand points is longer. A
  loop over every track of a reconstruction is above the threshold of
  [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress),
  and neither the functions nor the binding take one, so a caller cannot show
  where the call is or stop it. `retriangulate_points` names the solve as a
  stage of its own `Progress` but cannot pass it down.
- Proposed fix: give both array forms a `&Progress` that counts tracks through
  the decision pass and is checked for cancellation between chunks, pass the
  retriangulation's solve stage down to it, and give the binding a
  `progress=None` argument run through `progress::run`.
- Effort: medium (the signature reaches every caller of the array forms).
- Risk: low.

## Spec

**`retriangulate_points` has no Python binding**
- Location: `crates/sfmtool-core/src/reconstruction/triangulation/retriangulate.rs`
  (`retriangulate_points`); `crates/sfmtool-py/src/reconstruction/edited.rs`
  (`EditedReconstruction`'s methods).
- Problem: the reconstruction-level retriangulation, and with it the consensus
  fit's per-point report (`RetriangulateReport::disagreeing`), can be reached
  from Rust and the viewer but not from Python, where only the array form,
  `sfmtool.reconstruction.triangulate_points`, is bound. A Python caller that
  wants a reconstruction's points re-solved on their consensus has to gather
  the arrays, call the array form and write the answers back itself, which
  repeats the operation's gather and write in Python. Not a defect of the
  consensus fit, which is reachable through the array form's binding.
- Proposed fix: an `EditedReconstruction.retriangulate_points(which=None, *,
  floor_rad=None, likelihood_sigma_px=None, cheirality=True, prune_behind=True,
  bar_px=None, fit="all_observations", consensus_px=None, consensus_seed=0,
  progress=None)` method returning the new value, the point map and the report
  as a dict, with the binding's tests and a section in
  `specs/core/reconstruction/triangulation-rules.md` § "Binding".
- Effort: small to medium.
- Risk: low.
