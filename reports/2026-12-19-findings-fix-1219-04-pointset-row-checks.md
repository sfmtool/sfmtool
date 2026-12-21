# Findings from branch `fix-1219-04-pointset-row-checks`

Findings made while making `PointSet`'s row-list selections refuse a row past
the point set, on branch `fix-1219-04-pointset-row-checks`, outside that
change.

## Hygiene

**`PointSet::observations_for_point`, `track_image_indices` and `observation_row` panic on a point index past the point set**
- Location: `crates/sfmtool-core/src/reconstruction/data/point_set.rs`, `observations_for_point` (`self.observation_offsets[point_idx]` and `[point_idx + 1]`), `track_image_indices` (through `observations_for_point`) and `observation_row` (`self.observation_offsets[point_index as usize]`); the `SfmrReconstruction` methods of the same names in `crates/sfmtool-core/src/reconstruction/data.rs` pass the index straight through.
- Problem: all are public and index the observation offsets with the caller's point index unchecked, so an index at or past `point_count()` panics on an out-of-bounds index. None has a `# Panics` section, so the hygiene audit's survey of `# Panics` docs does not count them. The bindings in `sfmtool-py` call `observations_for_point` only with indexes they draw from the point set, so no Python call reaches the panic today; a Rust caller does. [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
- Proposed fix: return `None` (as `reference_observation_row` and `ImageSet::world_ray` do for an index past the set) or an error naming the index. About 38 files call these, so the change of return type touches each call site; most index with a point they just iterated and would take an `expect` on that invariant.
- Effort: medium.
- Risk: low.

> _Status (2026-12-20): **Done** — `PointSet::observations_for_point` returns `Option<&[TrackObservation]>` and `track_image_indices` returns `Option<Vec<usize>>`, each `None` for an index not below `point_count()`, and `observation_row` returns `None` for such an index, as `reference_observation_row` and `ImageSet::world_ray` do; the `SfmrReconstruction` forwarders follow, and each caller states in an `expect` why its index is in range. Branch `fix-1220-03-pointset-row-checks`._
