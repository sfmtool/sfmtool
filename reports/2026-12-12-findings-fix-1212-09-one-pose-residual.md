# Findings from branch `fix-1212-09-one-pose-residual`

Found while making the change on branch `fix-1212-09-one-pose-residual`, which
gives growth, pose refinement and rotation-locked resection one pose residual
with one rule for "in front" (`crates/sfmtool-core/src/geometry/pose_residual.rs`).
These findings are outside that change.

## Hygiene

**Read the other pose residuals through `pose_residual` too**
- Location: `crates/sfmtool-core/src/geometry/reprojection.rs:185` (`reprojection_residuals`, behind the public `inlier_fraction`), `geometry/resect_images/finite.rs:323` (the pose fit of `resect_images`), `geometry/rotation_only.rs:1223` (the rotation-only fit's residual).
- Problem: each projects through `ray_to_pixel` with the model domain as its only test for a ray-path camera (`rotation_only.rs` adds the half-space for the perspective family, which is that family's domain). For an equidistant fisheye, a point on the axis behind the camera projects onto the principal point, so these residuals score it as a fit to an observation there, where `pose_inlier_fraction`, `refine_absolute_pose` and `resect_translation` now refuse it. `reprojection_residuals` and `pose_inlier_fraction` can therefore disagree on the same pose and correspondences. The difference is confined to a projection that maps a direction more than 90° from the observed ray onto the observation's pixel, as the equidistant family does at the antipode of its axis; on `kerry_park`'s ground truths no observation lies on the far side of its ray. `CameraIntrinsics::project_homogeneous` (`camera/distortion/projection.rs:205`) documents the model domain as the only test for a ray-path model, so the rule there is stated rather than overlooked; whether it should follow `pose_residual` is a choice. Not confirmed by running on a dataset where the cases differ.
- Proposed fix: read these residuals through `pose_residual::residual_norm` / `in_front` (with the rays computed once where a loop has them), or, where the domain-only test is meant, say so in the function's doc comment and its spec.
- Effort: low to medium.
- Risk: low on real data; `reprojection_residuals` results change only at such points.
