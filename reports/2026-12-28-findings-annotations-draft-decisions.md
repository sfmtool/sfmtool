# Findings: annotations-draft-decisions

Findings made while changing the draft
`specs/drafts/geometric-annotations.md` on the branch
`annotations-draft-decisions`, which changes no code. The finding below was
met while listing, for the draft's step plan, the commands that write a
`.sfmr` from a loaded reconstruction.

## Spec

**`sfm densify` and `sfm undistort` write their output without the input's distance measurements and do not say so**

- **Location:** `densify_reconstruction` in `src/sfmtool/_densify.py`, which
  builds its result from the densified COLMAP reconstruction through
  `pycolmap_to_rust_sfmr` (`src/sfmtool/colmap/io.py`); and
  `src/sfmtool/_undistort_images.py`, which builds its output with
  `SfmrReconstruction.from_data` from a dict (near line 716). The specs are
  `specs/cli/reconstruction/densify-command.md` and
  `specs/cli/image-processing/undistort-command.md`.
- **Problem:** neither path passes the input's `measurements` on: the word
  does not occur in `_densify.py`, `colmap/io.py` or `_undistort_images.py`.
  So an input that stores distance measurements gives an output with none.
  Neither command prints that it left them out, and neither spec mentions
  measurements. For `sfm undistort` leaving them out is sound, since an
  endpoint's pixel in the old image is not that pixel of the undistorted
  one, but it is silent. For `sfm densify` the photographs are the input's,
  so the measurements could be carried. Read from the code; not confirmed by
  running either command on a file with measurements. It breaks no section
  of `specs/STANDARDS.md`; it is behaviour that no spec states.
- **Proposed fix:** `sfm densify` carries the input's measurements into its
  output where the output's images are the input's, with a test. `sfm
  undistort` prints how many distance measurements it left out, or maps each
  endpoint through the undistortion. Each command's spec says which.
- **Effort:** small for the printed line and the spec sentences; medium for
  carrying through `sfm densify`, which needs the output's image order
  checked against the input's.
- **Risk:** low.
