# Findings from the absolute pose estimation's scene unit

Findings recorded while auditing the change on the branch
`absolute-pose-scene-unit`, which makes the absolute pose estimation independent
of the scene's unit. They are outside that change.

## Hygiene

**The refit of `estimate_absolute_pose` depends on the scene's origin**
- Location: `crates/sfmtool-core/src/geometry/absolute_pose.rs`, `refine_pose`.
- Problem: the Gauss-Newton refit turns the camera by `R ← exp(δθ)·R` with the translation held, a rotation about the world origin. Where the points are far from the origin compared with their distance from the camera, a small turn moves them a long way, the translation has to cancel that motion, and the refit does not reach its optimum. Measured on 40 synthetic scenes of 100 points 1.5 to 9 units from the camera, 60% of them with a bearing noise of 0.002: the camera centre is off by a median of 0.0025 units with the origin near the points or 10³ units away, by 0.0087 at 10⁵ and by 0.021 at 10⁶, and by at most 0.0055 against 0.046. A hundred iterations in place of ten change nothing at 10⁵ and 10⁶. With the mean of the points subtracted first and the translation corrected after, the error is 0.0025 at every distance up to 10⁸. The base of the branch has the same errors up to 10⁶, so the change did not cause it. How much of it the pixel refinement of `resect_pose` removes was not measured.
- Proposed fix: in `estimate_absolute_pose`, subtract the mean of the points before the trials and add `−R·mean` to the translation returned. Test that a scene moved 10⁶ units gives the same camera to the rounding of its coordinates.
- Effort: low. Risk: low.

> _Status (2026-12-30): **Done** — the refit turns the camera about its own centre rather than about the world origin, `t ← exp(δθ)·t + δt`, so its normal equations do not read where the origin is and no point needs to be moved. The proposed shift by the mean of the points was not taken: a wrong match or a far point would move the mean, and the pixel refinements need the same correction. The pixel refinements had the fault too, and larger: on 40 synthetic scenes 10⁶ units from the origin, from a start 0.1 units and 0.05 rad off, `refine_absolute_pose` ended a median of 0.13 units from the true camera centre and `refine_image_poses` 0.22, against 0.0025 and 0.0024 near the origin. They and the refit of `resect_images` take the same step now, and a scene moved 10⁶ units gives the same cameras from each. The bundle solve still turns its cameras about the world origin; that is a finding of its own in [2026-12-30-findings-absolute-pose-scene-origin.md](2026-12-30-findings-absolute-pose-scene-origin.md). Branch `absolute-pose-scene-origin`._
