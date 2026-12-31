# Findings from the absolute pose estimation's scene origin

Findings recorded while making the change on the branch
`absolute-pose-scene-origin`, which makes the single-image pose refinements
independent of where the scene's origin is. They are outside that change.

## Hygiene

**The bundle solve depends on the scene's origin**
> _Status (2026-12-30): **Done** — the solve turns every camera about one world point, a weighted mean of the finite points, rather than about its own centre as proposed: about its own centre a solve from a rough start needs more iterations and stores points that have a depth as directions. An image that observes only points at infinity turns about its own centre. Branch `bundle-adjust-scene-origin`._

- Location: `crates/sfmtool-core/src/geometry/bundle_adjust.rs`, the rotation block of the camera Jacobian (`∂p_cam/∂δθ = −[R·X]ₓ`) and the pose step (`q_cand[c]`, `t_cand[c]`).
- Problem: the solve turns a camera by `R ← exp(δθ)·R` with the translation held, a rotation about the world origin. Far from the origin the rotation's entries of the normal equations grow as the squared distance, the damping, which is in proportion to them, holds back the turn of the camera about its own centre, and the solve stops short of its optimum, often reporting that it converged. Measured with `bundle_adjust_solve` on 8 synthetic scenes of 10 cameras about 7 units from 150 points, with uniform noise of 0.3 px and poses and points perturbed by up to 0.3°, 0.02 and 0.01 units, at σ 0.2 px and a loss scale of 5σ. The median over the scenes of the RMS residual norm at the end is 0.222 px with the scene at the origin and 10³ units away, 0.361 px at 10⁵ and 0.390 px at 10⁶. With every point held at its true position it is 0.241 px at the origin and 10³ units away, 0.301 px at 10⁵ and 0.407 px at 10⁶, and the camera centres are off by a median of 0.0026, 0.0026, 0.019 and 0.028 units. Coordinates of 10⁵ to 10⁶ are what a scene stated in a metric map projection has.
- Proposed fix: turn each camera about its own centre, as `step_pose` in `crates/sfmtool-core/src/geometry/pose_refine.rs` does: the rotation block is `−[x_cam]ₓ` and the step `t ← exp(δθ)·t + δt`. An image that observes only points at infinity then needs its translation turned with its rotation to keep its centre, where the solve now freezes the translation to the bit. The blocks of points held at a distance from reference cameras (`∂C/∂ω = −Rᵀ·[t]ₓ`) have to be derived again for the new step. Test that a scene moved 10⁶ units gives the same cameras.
- Effort: medium. Risk: medium, because every solve takes a different path to its optimum, so the end of a solve from a rough start can change.
