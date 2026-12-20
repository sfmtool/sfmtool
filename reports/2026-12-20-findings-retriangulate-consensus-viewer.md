# Findings: retriangulate-consensus-viewer

Findings made while exposing the consensus point fit in SfM Explorer and over
MCP, on the branch `retriangulate-consensus-viewer` (PR #1784), outside that change.

## Hygiene

**The reprojection noise reads every observation, and `.sift` files, with no `Progress`**

- **Location:** [`crates/sfmtool-core/src/analysis/reprojection_noise.rs`](../crates/sfmtool-core/src/analysis/reprojection_noise.rs)
  (`SfmrReconstruction::reprojection_noise`, `reprojection_noise_px`), and
  `EditedReconstruction::base_reprojection_noise_px` in
  [`crates/sfmtool-core/src/reconstruction/edited.rs`](../crates/sfmtool-core/src/reconstruction/edited.rs).
- **Problem:** Each loops over every observation of the reconstruction and,
  where it carries no inline keypoints, reads the `.sift` file of every image
  that observes a finite point (`observation_pixels`), but takes no
  `&Progress`. A loop over every track of a reconstruction and the read of
  whole `.sift` files are both above the threshold
  [STANDARDS.md § "Long-running functions take a Progress"](../specs/STANDARDS.md#long-running-functions-take-a-progress)
  names. Found while auditing this branch, on `main` before it.
- **Proposed fix:** Take a `&Progress` in `reprojection_noise` and
  `reprojection_noise_px`, report the `.sift` reads and check for
  cancellation, and decide how the per-base cache keeps a cancelled
  measurement out of its `OnceLock`.
- **Effort:** Small to medium (the callers in the bench and the viewer pass
  one).
- **Risk:** Low.

## GUI

**A consensus run can select one of the observations it finds, not all of them**

- **Location:** [`crates/sfm-explorer/src/state/edits/retriangulate_fit.rs`](../crates/sfm-explorer/src/state/edits/retriangulate_fit.rs)
  (`AppState::select_consensus_found`), and the selection fields of `AppState`
  in [`crates/sfm-explorer/src/state.rs`](../crates/sfm-explorer/src/state.rs)
  (`selected_point`, `selected_image`).
- **Problem:** The maintainer's design for the consensus run is that the
  selection holds the disagreeing observations and the points with no
  consensus. The viewer's selection holds one point and one image, which
  together name one observation, and nothing in it holds a set of points or of
  observations (the bench's `BenchRows` holds observations of one focused
  track only). So the run selects the first disagreeing observation of the
  point with the most of them, and the rest are reached only through the Action
  Log's counts and the wire reply's lists. On the seoul_bull ground truth v02 a
  default run names 39 disagreeing observations and 3 points with no consensus;
  a reviewer in the window sees one of them selected.
- **Proposed fix:** A design decision first: either a selection of many points
  or observations, which the panels would have to draw and the selection rules
  G1–G13 would have to cover, or a list of a run's findings to step through,
  as `specs/drafts/fill-surface-gaps-amendment.md` proposes for Fill Surface
  Gaps' fill-ins, or a Track Table column counting each point's disagreeing
  observations at the last run.
- **Effort:** Medium to large, depending on the form chosen.
- **Risk:** Low for a list or a column; a multi-selection touches every panel
  that reads the selection.

> _Status (2026-12-20): **Not done** — postponed by the maintainer until the viewer's larger structural UX changes are in; the choice of form is revisited then._
