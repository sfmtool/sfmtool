# Findings from branch `fix-1216-12-panics-status-and-geometry`

Findings made while working through the geometry and reconstruction items of
the hygiene audit's `# Panics` survey, on branch
`fix-1216-12-panics-status-and-geometry`, outside that change.

## Hygiene

**`PointSet::select_reference_observations` and `select_display_only_references` panic on a row past the point set**
- Location: `crates/sfmtool-core/src/reconstruction/data/point_set.rs`, `select_reference_observations` (`new_point_of[p]`, `new_row_of[row]`, `references[p]`) and `select_display_only_references` (`marks[p]`).
- Problem: both are public and take the caller's `point_rows` (and, for the first, `observation_rows`) as indexes into the point set with no check, so an index past `points` or `tracks` panics on an out-of-bounds index. Neither has a `# Panics` section, so the survey of `# Panics` docs that the hygiene audit's "Panics reachable from Python …" finding lists did not count them. [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
- Proposed fix: return an error naming the argument and the index for a row past the point set or the tracks, or take the rows through a type that a pass builds and that cannot hold such an index; check the other public `PointSet` and `ImageSet` methods that take row lists for the same pattern.
- Effort: low.
- Risk: low.
