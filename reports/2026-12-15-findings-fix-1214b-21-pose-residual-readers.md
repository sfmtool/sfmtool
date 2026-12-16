# Findings from branch `fix-1214b-21-pose-residual-readers`

Found while making the change on branch `fix-1214b-21-pose-residual-readers`,
which reads the residuals of `reprojection_residuals`, the finite path of
`resect_images` and the rotation-only fit through
`crates/sfmtool-core/src/geometry/pose_residual.rs`. These findings are
outside that change.

## Hygiene

**`resect_images`' cluster residual judges "in front" by its own rule**
- Location: `crates/sfmtool-core/src/geometry/resect_images/clusters.rs:255` (`member_residual`, behind `worst_residual`, the self-consistency check of a triangulated cluster).
- Problem: it tests positive range along the observation's ray, `ray·c > 0`, for every camera model, where `geometry::pose_residual::in_front` uses that test only for a ray-path camera and the half-space `z < 0` for the perspective family. Its doc comment says it follows the triangulation's rule, so the difference is deliberate, but it is a fourth spelling of "the camera sees the point" beside the one `pose_residual` was written to hold. For a perspective camera the two tests differ only for a point whose projection lands far from the observation (more than 90° from its ray), where both residuals exceed any useful bound, so the outcome of the check does not change. Not confirmed by running on a case where they differ.
- Proposed fix: read it through `pose_residual::residual_norm`, keeping its frame-bounds test, or say in its doc comment why the cluster check keeps the triangulation's rule rather than the pose residual's.
- Effort: low.
- Risk: low; only an observation more than 90° from its ray can change between infinite and a large finite residual.
