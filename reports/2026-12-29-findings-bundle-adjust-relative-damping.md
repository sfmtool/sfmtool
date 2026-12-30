# Findings from the bundle adjustment's relative damping floor

Findings recorded while making the change on the branch
`bundle-adjust-relative-damping`, which states the floor of the
Levenberg–Marquardt damping of a length by its own block rather than by a fixed
number. They are outside that change.

## Hygiene

**`p3p_solve` compares lengths with fixed numbers**
- Location: `crates/sfmtool-core/src/geometry/polynomial.rs:12` (`CUBIC_LEADING_EPS`), `crates/sfmtool-core/src/geometry/absolute_pose.rs:83` (the coincident-point test) and `:304` (`push_unique`).
- Problem: the result of the three-point resection depends on the unit the points are stated in. The leading coefficient of its cubic is `det D₂`, which scales as the sixth power of a length, and `solve_cubic` drops it under a fixed `1e-13`, so in a small enough unit the cubic is solved as a quadratic. Three points are refused as coincident where a squared distance is under a fixed `1e-18`, and two poses are taken as one where their translations differ by less than a fixed `1e-9`. `estimate_absolute_pose`, `resect_pose`, `resect_images` and the stuck resection all start from these poses.
- Proposed fix: divide the points by a length of the triple (for example its longest side) before the solve and multiply the translations by it after, so that every constant compares a dimensionless number. Test that a triple restated in units that are powers of two gives the same rotations to the bit.
- Effort: low. Risk: medium, because the poses the RANSAC draws change in their last bits, and with them some consensus sets.

> _Status (2026-12-29): **Done** — `p3p_solve` divides the points by a power of two of the triple's own size and multiplies the translations by it after, so every constant compares a number without a length; a triple restated in units that are powers of two gives the same rotations to the bit. The fixed bound also dropped poses of triples that are small in the unit they are stated in: of 2000 exact triples drawn from a box 0.02 units wide, seen from a few units away, the generating pose was among the solutions of 13 before and of 1984 after. Branch `absolute-pose-scene-unit`._

**`refine_pose` has a fixed ridge and a fixed step stop on the translation**
- Location: `crates/sfmtool-core/src/geometry/absolute_pose.rs:606` and `:614`.
- Problem: the Gauss-Newton refit of `estimate_absolute_pose` adds `1e-12` to every diagonal entry of its normal equations. Its residual is an angle's sine, so a translation entry is about one over the squared distance of the points: with the points about a million units away the ridge is as large as the entry, and the translation hardly moves in the ten iterations. It also stops when the translation step is under a fixed `1e-12` of a unit. At the distances of the test data the ridge changes only the path to the optimum, not the optimum, so the effect there is in the last bits.
- Proposed fix: take the ridge of the translation entries as a fraction of their trace, as `geometry::damping::length_floor` states it, and compare the translation step with the norm of the translation or with the points' distance. Do it with the finding above, since the estimator's result depends on the unit until both are fixed.
- Effort: low. Risk: low.

> _Status (2026-12-29): **Done** — the ridge is the floor of `geometry::damping`, the step stop compares the translation step with the distance to the nearest point, the normal equations are solved by Cholesky factorization, and the test for a point on the camera centre is relative to the translation. `estimate_absolute_pose` gives the same consensus, trial count and rotation, to the bit, in units a power of two apart. Branch `absolute-pose-scene-unit`._

**The reduced system's LU fallback pivots by the scene's unit**
- Location: `crates/sfmtool-core/src/geometry/bundle_adjust/reduced_system.rs`, `solve_reduced`.
- Problem: where the Cholesky factorization of the reduced system fails, `solve_reduced` runs LU with row pivoting. The rows of a translation and those of a rotation or a lens are in different units, so which row is the pivot depends on the scene's unit, and a step the fallback gives can differ in its last bits between units. A solve from a rough start can turn such a difference into a different end. Measured on the branch: the `seattle_backyard` solve file from 4° and 20% starts (seed 8), stated in units 1, 2¹⁰ and 2⁻¹⁰, takes the same iterations to the bit up to its first fallback, and the next cost differs in the 13th digit. Over 144 perturbed adjustments of the test data and one other capture, 31 reached the fallback, 231 times in 18,141 iterations.
- Proposed fix: scale the reduced system by the square roots of its diagonal, rounded to powers of two, before the factorization, and scale the step back.
- Effort: low. Risk: low.

**The point fit's damping floor mixes units**
- Location: `crates/sfmtool-core/src/reconstruction/triangulation/point_or_bearing.rs`, `refine` (`floor = 1e-12 * diag_max`) and `damped_step`.
- Problem: the fit over a direction and an inverse depth floors all three damped entries at `1e-12` of the largest of the three. The entry of the inverse depth is in squared scene units and the other two are not, so which entry sets the floor depends on the unit. The floor acts only where the entries differ by twelve orders of magnitude, a baseline of about a millionth of a unit or a million units, and `λ` starts at `1e-6`, so the effect is small.
- Proposed fix: damp the three entries by `geometry::damping::damp_point` with `PointSlots::InverseDepth`, whose `spread_sq` is that of the centres of the cameras the fit reads.
- Effort: low. Risk: low.
