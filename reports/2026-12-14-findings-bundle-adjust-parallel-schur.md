# Findings: bundle-adjust-parallel-schur

Findings made while making the bundle adjustment's Schur elimination,
linearization, back-substitution and cost parallel, and adding cancellation
points inside its damping ladder, on the branch `bundle-adjust-parallel-schur`.
The findings below are outside that change.

## Hygiene

**`sfm xform --include-range` then `--bundle-adjust` fails in COLMAP on single-observation points**

- **Location:** `src/sfmtool/xform/_filter_by_image_range.py`,
  `_filter_images`, and `src/sfmtool/xform/_bundle_adjust.py`,
  `BundleAdjustFilter._apply_pycolmap`.
- **Problem:** `_filter_images` calls `subset_by_image_indices` with
  `drop_orphaned_points=True`, which drops only the points left with no
  observation. A point left with one observation stays. That is a routine
  outcome of an image filter, as the docstring of `RemoveShortTracksFilter` in
  `src/sfmtool/xform/_point_filters.py` says. The pycolmap path of
  `--bundle-adjust` exports every point to COLMAP and calls
  `pycolmap.bundle_adjustment`, which aborts with `Check failed:
  point3D.track.Length() > 1`. A user has to know to put
  `--remove-short-tracks 1` between the two steps. The sfmtool-native path
  does not fail this way: its `BundleAdjustOptions::min_track` drops a point
  with too few observations from its result. Confirmed in the code; the abort
  was observed earlier and was not run again on this branch.
- **Proposed fix:** have the pycolmap path drop every point with fewer than
  two observations before the export, as the native path drops them, and say
  how many it dropped. Alternatively, have the image filters drop points left
  with one observation and say how many they dropped.
- **Effort:** small. **Risk:** low.
