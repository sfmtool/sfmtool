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
| [rotation-only-start.md](rotation-only-start.md) | The rotation-only start: the covisible pair table and two rules that pick the pairs to try, rotations between those pairs from conjugate homographies or from rays through any lens with their far and near fields, their average over the largest connected component, and the fit of one bearing per cluster at one shared centre with the observations it refuses. |
| [reconstruction-growth.md](reconstruction-growth.md) | Registering the un-posed images of a cluster-track set against a seeded reconstruction: the map of the pieces (the growth steps, the adjustment step and its form at several focal lengths, batch resection and `grow_reconstruction`), the state they share, how they compose into a loop, and which spec to read for each. |
| [growth-steps.md](growth-steps.md) | The four steps a growth loop is written from: count each image's observations of finite points, gather one image's 2D-3D correspondences, score a pose, triangulate the unplaced points. |
| [point-subset-adjustment.md](point-subset-adjustment.md) | The adjustment step of a growth loop, `bundle_adjust_point_subset`: a bundle adjustment over a point subset of the observations, scored against an inlier denominator that stays the same between adjustments; and `bundle_adjust_point_subset_at_focals`, the same step run from one set of poses at each of several focal lengths. |
| [most-correspondences-first-resection.md](most-correspondences-first-resection.md) | `resect_images_most_correspondences_first`: the registration of a growth loop between two adjustments, resecting the image with the most correspondences first, gated against the accepted inlier fractions, up to a limit. |
| [batch-resection.md](batch-resection.md) | `resect_images_batch`: pose-only resection of many images against fixed points, each image independent, in parallel. |
| [grow-reconstruction.md](grow-reconstruction.md) | `grow_reconstruction`, the growth loop built from the steps: next-best-view resection with deferral and verified force-accepts, bounded frontier and anchor adjustments, and a finishing adjustment that releases the focal. |
| [bundle-adjustment.md](bundle-adjustment.md) | Bundle adjustment over one or more cameras, the plain solve over the observations a caller includes, the decision steps that choose them between solves and the passes that compose the two, each with its own lens block, with free points solved in inverse depth and stored as a position or a direction on the point-or-bearing test at the end of the solve. |
| [bundle-adjustment-measurements.md](bundle-adjustment-measurements.md) | Measurements behind the free-point choices of the bundle adjustment: inverse depth against re-deciding a point between rounds, where the storage decision is read on an unconverged solve, the anchor, what `converged` reports, rough starts with the lenses released, and cost; a released spline's weakly supported tail, with and without its regularization and the held-distortion retry; and the per-image adjustments: the held-out evidence for each image's focal and principal point and for its radial correction and rolling-shutter rates, the alternatives measured beside them (a per-image shear, a continuous readout blend, a focus-tied correction), and the kernel's release of each on the `dino_dog_toy` candidate; and the defaults of the passes and the decision steps, varied one at a time on the test data and on captures not used to choose them. |
| [reprojection-residuals.md](reprojection-residuals.md) | Batched reprojection residuals and inlier fractions. |
| [affine-factorization.md](affine-factorization.md) | Joint weak-perspective factorization over sparse, partly-junk cluster observations. |
| [pose-verification.md](pose-verification.md) | Displacement-neighbourhood check that flags — and repairs — poses the structure disagrees with. |
