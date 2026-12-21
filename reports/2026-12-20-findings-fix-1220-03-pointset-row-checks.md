# Findings from branch `fix-1220-03-pointset-row-checks`

Findings made while making `PointSet::observations_for_point`,
`track_image_indices` and `observation_row` answer `None` for a point index
past the point set, on branch `fix-1220-03-pointset-row-checks`, outside that
change.

## Hygiene

**`SfmrReconstruction::inspect_point` panics on a point index past the point set**
- Location: `crates/sfmtool-core/src/analysis/point_inspect.rs`, `inspect_point` (`&self.point_set.points[point_idx]` and `self.point_set.observation_offsets[point_idx]`).
- Problem: the method is public and returns a `Result`, but its doc says "`point_idx` must be in range; callers should validate it first", and an index at or past `point_count()` panics on the first line of its body. The Python binding `inspect_point` in `crates/sfmtool-py/src/reconstruction/sfmr_reconstruction.rs` checks the index and raises `IndexError` first, so no Python call reaches the panic; a Rust caller does. [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
- Proposed fix: check the index at the top and return an error naming it and the point count. `ReconstructionError` has no variant for that today, so this adds one (or an `InspectPointError`), and the binding's own check then maps that error to `IndexError` rather than repeating it.
- Effort: small.
- Risk: low.
