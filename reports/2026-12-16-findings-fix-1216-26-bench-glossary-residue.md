# Findings: fix-1216-26-bench-glossary-residue

Findings made while clearing the glossary residue in the bench and patch code
on branch `fix-1216-26-bench-glossary-residue`. That change covered
`crates/sfmtool-core/src/{bench,patch}/`, the bench bindings, the viewer's
bench code and shader, `scripts/track_at_pixel/` and the bench and patch
specs; what follows is the same residue outside that scope.

## Hygiene

**Clear "world units" and the other retired glossary words outside the bench and patch code**
- Location:
  - "world unit(s)" / "world-unit": 30 lines in code, in `crates/sfmtool-core/src/`
    `analysis/cluster_census*`, `analysis/infinity/convert*`,
    `camera/distortion/projection.rs`, `geometry/bundle_adjust/tests.rs`,
    `reconstruction/{bundle_adjust/tests.rs,data.rs,move_camera/tests.rs,triangulation/points.rs}`
    and `spatial*`; `crates/sfmtool-py/src/` `analysis/cluster_census.rs`,
    `flow/warp.rs`, `geometry/{bundle_adjust,camera_intrinsics}.rs` and
    `reconstruction/sfmr_reconstruction.rs`; `crates/sfmtool-sfmr-format/src/types.rs`;
    `crates/sfmtool-sfmr-patch-format/src/types.rs`; and the viewer's
    `scene_graph/tests.rs`, `state/edits/tests.rs` and `viewer_3d/tests.rs`.
    13 lines in specs: `specs/cli/reconstruction/xform/find-points-at-infinity.md`,
    `specs/core/geometry/bundle-adjustment.md`, `specs/core/README.md`,
    `specs/formats/sfmr-file-format.md`, and `specs/gui/` `camera-intrinsics.md`,
    `multi-panel-image-browser.md`, `point-cloud-rendering.md`, `saving.md` and
    `scene-graph.md`. `crates/sfmtool-py/src/bench/normal.rs:896` was changed by
    PR #1739.
  - "bitmap scores" for the rows' scores: `crates/sfmtool-py/src/fileio/sfmr.rs:116,854`
    and `specs/core/reconstruction/add-image-to-tracks.md:141` (the Version
    History line in `specs/formats/format-versions.md:85` records what a
    version changed and stays).
  - "descriptor index" for the SIFT index: `specs/core/features/randomized-kdtree-forest.md:561`
    and `specs/core/features/README.md:16`, and the heading "From the descriptor
    index" at `specs/drafts/sfm-explorer-track-editing.md:400`.
- Problem: `specs/GLOSSARY.md` names these *scene units* (row "world-space
  unit / scene units"), a row's *score* (row "reference view"), and the *SIFT
  index* (row "SIFT index / descriptor index"). Where a line means the
  `world_space_unit` field rather than a length's unit, the word is
  *world-space unit*.
- Proposed fix: replace each with the glossary word, as the bench and patch
  code now does.
- Effort: low.
- Risk: low: every line is a comment, a docstring or spec prose.

> _Status (2026-12-19): **Partially done** — "world unit(s)" / "world-unit" now read *scene units* in the comments, docstrings and specs listed, and "the world unit" where it means the field (`specs/gui/saving.md`, `specs/drafts/file-browser.md`) reads *world-space unit*, "bitmap scores" reads the two scores, plain and blur-matched, in `fileio/sfmr.rs` and the plain and blur-matched scores in `add-image-to-tracks.md`, and "descriptor index" reads *SIFT index*, the draft heading included; the same words where a line break splits them are replaced the same way in 13 more files, bench files among them; branch `fix-1219-13-glossary-residue`. Left for the bundle-adjustment work in progress: `crates/sfmtool-core/src/geometry/bundle_adjust/tests.rs:2214,5960`, `crates/sfmtool-core/src/reconstruction/bundle_adjust/tests.rs:76`, `crates/sfmtool-py/src/geometry/bundle_adjust.rs:584` and `specs/core/geometry/bundle-adjustment.md:376,389,397`. Kept as they are: the MCP catalog test and Track View test that assert the retired words are absent, the Version History lines in `format-versions.md` and `sfmr-file-format.md`, and two lines where "scores" is a verb (`crates/sfmtool-py/src/bench.rs:1907`, `specs/core/bench/editable-track.md:1604`). Private identifiers that still carry the words are recorded in `reports/2026-12-19-findings-fix-1219-13-glossary-residue.md`._
