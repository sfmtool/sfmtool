# Findings: passes-report-misplaced-images

Findings made while adding the report of the poses each image's set-aside
observations agree on to the bundle adjustment's passes, on the branch
`passes-report-misplaced-images`.

## Spec

**Correcting the cameras from the set-aside poses needs evidence over groups of images, not one image at a time**
- Location: `bundle_adjust_in_passes` and `fit_set_aside_poses` in [crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes.rs](../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/passes.rs) and [resection.rs](../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/resection.rs); the measurements in [specs/core/geometry/bundle-adjustment-measurements.md](../specs/core/geometry/bundle-adjustment-measurements.md) § "The poses the set-aside observations agree on"; the finding "The bundle adjustment's default passes do not correct the cameras of an early solve whose misplaced groups disagree with the established points" in [2026-12-23-spec-audit.md](2026-12-23-spec-audit.md).
- Problem: the report is meant as the signal a later step uses to correct the reconstruction, and the measurements say what such a step has to handle. (1) Where a group of images and the points only they observe are displaced together, images on both sides of the group's boundary are flagged, 160 inside the group and 166 outside it over the test data's group starts, each naming the other side's pose, so a step that moved each flagged image to its reported pose would move the images that were right as well. (2) Images inside the group whose observations are almost all of the group's own points set nothing aside and are not flagged, so moving only flagged images would split the group. (3) On an early solve of a 143-image capture most observations over 20 px off are in images whose set-aside observations agree on no single pose (none of 24 and of 20, 12 of 78, in the three images not flagged that hold most of them), and one solve over every observation absorbs them only by moving points and cameras together, at a σ of 0.49 px against the passes' 0.32 px: a per-image rigid pose does not explain them. The report does not say which side of a disagreement moved, and no step reads it.
- Proposed fix: design the correcting step over groups: cluster the flagged images by the transform that takes their current pose to the reported one (on the test data the rotations the images of a group report are near the group's displacement, 1.95° to 2.51° from the 10th to the 90th percentile for groups turned 2°), choose the side by which one the images that are not flagged support, and re-admit the agreeing set-aside observations of that side's images so that they outweigh the established points in one solve, then let the passes decide again. Measure it on the group starts, where the answer is known, and on the early solve, where the check is the observations over 20 px off and σ.
- Effort: large (a design, then a measured change).
- Risk: medium — it would move cameras that the passes now hold.

**The passes' stuck-image resection and set-aside pose fit find their pose within growth's fixed pixel bounds**
- Location: `resect_pose` in [crates/sfmtool-core/src/geometry/resect_pose.rs](../crates/sfmtool-core/src/geometry/resect_pose.rs) (its RANSAC threshold `atan(4 px / f)` and 3 px refinement bound, from `resect_one` in `reconstruction_growth.rs`), read by `resect_stuck_images` and `fit_set_aside_poses` in [resection.rs](../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/resection.rs).
- Problem: the passes count a resected pose's inliers within `inlier_sigmas · σ`, but the pose they count at is found and refined within fixed pixel bounds. Where 5σ is well over 4 px, as on a capture whose keypoints are placed to several pixels, the RANSAC keeps fewer inliers than the passes' own count would, and where it is well under, it refines on observations the passes would call mismatches. [STANDARDS.md](../specs/STANDARDS.md) does not name this, but the passes' other bounds are all in units of σ. The finding "Growth's resection and acceptance bounds are fixed counts of pixels" in [2026-12-23-spec-audit.md](2026-12-23-spec-audit.md) names the same constants for growth and does not name the passes as their callers. Not measured: on the test data and the early solve measured here σ is 0.05 to 0.8 px, so 4 px is 5 to 80σ.
- Proposed fix: when that finding's bounds are decided, give `ResectPoseOptions` the RANSAC threshold and refinement bound as settings, and have the passes set them from σ.
- Effort: small once the form of the bounds is decided.
- Risk: low on the test data; it changes which stuck images are kept on a capture with large σ.

## Hygiene

**`sfm xform --bundle-adjust` runs the set-aside pose fit and prints nothing of it**
- Location: `_apply_sfmtool` in [src/sfmtool/xform/_bundle_adjust.py](../src/sfmtool/xform/_bundle_adjust.py), which calls `EditedReconstruction.bundle_adjust` with the passes at their defaults, where `set_aside_poses` is on.
- Problem: the command prints the passes' summary, the points set aside and each camera's releases, but not `report["passes"]["set_aside_poses"]`, so it spends the fit (the last 2% of the passes' progress range) on a report it discards, and a user of the command does not see an image whose set-aside observations agree on another pose. Growth and the rotation-only start, which also return no report, turn the fit off.
- Proposed fix: print one line per image with `other_pose` set (its name, the rotation and the counts), as the viewer's Action Log lists them; or pass `passes={"set_aside_poses": False}` if the command should not show it.
- Effort: small.
- Risk: low — the report moves nothing.

**The resection of stuck images and the set-aside pose fit can report a smaller count after a larger one**
- Location: `resect_stuck_images` and `fit_set_aside_poses` in [crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/resection.rs](../crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/resection.rs), each counting its images with `done.fetch_add(1)` and then `phase.count(d, Some(total), "image")` outside any lock.
- Problem: `Progress::count` in [crates/sfmtool-progress/src/lib.rs](../crates/sfmtool-progress/src/lib.rs) says that a loop whose items finish on several threads reports each count under one lock, so that a smaller count cannot reach the sink after a larger one. Here two rayon threads can take counts 3 and 4 and report them as 4 then 3, and the bar and the count a panel shows move back. Found by reading the code, not seen in a run. The set-aside pose fit copied the pattern from the resection.
- Proposed fix: take the count and report it under one `Mutex<u64>` in both loops.
- Effort: small.
- Risk: low — progress reporting only.
