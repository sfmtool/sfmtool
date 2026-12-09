# Geometry Specifications

Pose estimation, epipolar geometry, and optimization. Implemented in
`crates/sfmtool-core/src/geometry/`.

| Document | Description |
|----------|-------------|
| [absolute-pose.md](absolute-pose.md) | Camera pose from 2D-3D correspondences: P3P plus RANSAC, pose refinement, and `resect_pose`, which runs both and scores the pose. |
| [relative-pose.md](relative-pose.md) | Relative pose between two cameras from ray correspondences. |
| [baseline-direction.md](baseline-direction.md) | The direction between two centres from ray coplanarity, with the rotations held, batched over a graph. |
| [translation-averaging.md](translation-averaging.md) | Camera centres from pairwise baseline directions and relative lengths, read off the null space of the angular form; the orientation bit from cheirality. |
| [rotation-locked-resection.md](rotation-locked-resection.md) | Translation-only resection with the rotation held fixed. |
| [epipolar-estimation.md](epipolar-estimation.md) | Fundamental matrix from 2D-2D correspondences: 7-point with RANSAC, and Bougnoux focal recovery. |
| [focal-vote.md](focal-vote.md) | Structure-free shared-focal estimation, where image pairs vote independently through per-pair estimators. |
| [estimate-intrinsics.md](estimate-intrinsics.md) | One typed camera out of the focal vote: the model verdict, whether it is corroborated, the focal, and the votes behind them. |
| [rotation-init.md](rotation-init.md) | Far-field, parallax-free correspondences fixing rotations before any translation is known. |
| [reconstruction-growth.md](reconstruction-growth.md) | Registering the un-posed images of a cluster-track set against a seeded reconstruction: the steps a growth loop is written from, the adjustment step at several focal lengths, `grow_reconstruction`, and batch registration. |
| [bundle-adjustment.md](bundle-adjustment.md) | Staged bundle adjustment over one or more cameras, each with its own lens block, with free points solved in inverse depth and stored as a position or a direction on the point-or-bearing test at the end of the solve. |
| [bundle-adjustment-measurements.md](bundle-adjustment-measurements.md) | Measurements behind the free-point choices of the bundle adjustment: inverse depth against re-deciding a point between rounds, where the storage decision is read on an unconverged solve, the anchor, what `converged` reports, rough starts with the lenses released, and cost; a released spline's weakly supported tail, with and without its regularization and the held-distortion retry; and the per-image adjustments: the held-out evidence for each image's focal and principal point and for its radial correction and rolling-shutter rates, the alternatives measured beside them (a per-image shear, a continuous readout blend, a focus-tied correction), and the kernel's release of each on the `dino_dog_toy` candidate. |
| [reprojection-residuals.md](reprojection-residuals.md) | Batched reprojection residuals and inlier fractions. |
| [affine-factorization.md](affine-factorization.md) | Joint weak-perspective factorization over sparse, partly-junk cluster observations. |
| [pose-verification.md](pose-verification.md) | Displacement-neighbourhood check that flags — and repairs — poses the structure disagrees with. |
