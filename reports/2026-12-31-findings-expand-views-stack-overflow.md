# Findings from Expand All Track Views and the index's threads

Findings recorded while making the change on the branch
`expand-views-stack-overflow`, which takes the SIFT index's own thread pool away
and runs a search on the calling thread where the caller is a rayon worker, so
that a parallel loop over points does not stack one point inside another. They are
outside that change.

## Hygiene

**Three parallel loops can stack one item inside another**
- Location: `crates/sfmtool-core/src/bench/fill_surface_gaps.rs`, `fill_surface_gaps_in`; `crates/sfmtool-core/src/geometry/bundle_adjust/inclusion/resection.rs`, `resect_stuck_images_except` and `fit_set_aside_poses`; `crates/sfmtool-core/src/geometry/reconstruction_growth/point_subset_adjustment_at_focals.rs`, `bundle_adjust_point_subset_at_focals`.
- Problem: the maintainer's rule is that a rayon thread never stops to wait for other rayon threads without taking part in the task. Taking part is not enough where loops nest in one pool. A worker that waits for the stolen part of an inner loop runs any job it can steal (`WorkerThread::wait_until_cold` in rayon-core 1.13), and that can be another item of the outer loop. No limit but the number of items holds the depth.
  - *Fill Surface Gaps* loops over its sites with a plain `par_iter`, and each site's masked plane normal runs `read_views` and `render_crops`, which are parallel loops over views. With 32 threads, a count of the `fill_in` calls open on one thread reached 4 on a file of 1,500 points and 3 on one of 4,000, over 95 KB and 72 KB of stack, and one level took up to 39 KB. At that size about 50 levels fill a stack of 2 MB. The run on 4,000 points added 174 points.
  - *The two resections* loop over images, and `resect_pose` calls `CameraIntrinsics::pixel_to_ray_batch`, a parallel loop over the image's observations. Read in the code, not measured.
  - *The adjustment at several focals* loops over the focals, and each item is a whole bundle solve with parallel loops of its own. The depth is at most the number of focals, which is small. Read in the code, not measured.
- Proposed fix: run Fill Surface Gaps through `map_at_most` (`crates/sfmtool-core/src/bench/normal/working_memory.rs`) as Refine All Normals does, which holds the depth to the number of tasks, or run the inner loops serially on a worker, as `parallelize_rows` in `crates/sfmtool-core/src/camera/warp_map.rs` does. Have `resect_pose` map its pixels one by one, since its loop is short. Then state the rule in `specs/STANDARDS.md` for the whole tree. Refine All Normals keeps a nested loop on purpose, so that a limit on memory does not leave threads idle; the rule has to say that a loop that starts at most as many tasks as the pool has threads may do so.
- Effort: small. Risk: low, because no result depends on the order of the items; measure the time of Fill Surface Gaps.

**Each descriptor search takes the index's cache lock once per feature of the index**
- Location: `crates/sfmtool-kdf-format/src/read.rs`, `KdfFile::resolve_origins`; its caller `FeatureSources::image_feature_ids` in `crates/sfmtool-core/src/features/kdforest/constellation.rs`.
- Problem: `image_feature_ids` reads the whole origin table on every query to find one image's features, and `resolve_origins` asks the block cache for the block of each feature in turn, taking its lock each time. The callers of a parallel loop queue for that lock. On a file of 85 images and 16,423 points, Expand All Track Views with 32 threads took 804 s; with `resolve_origins` changed to hold a block while the features asked for stay in it, 246 s, with the same result to the bit. The first of those ran beside a compiler, so part of the difference is not the lock's. On the first 1,000 points it was 39.5 s and 23.8 s.
- Proposed fix: hold the block's pin across consecutive features of one block, one pin at a time, as the trial did. Better still, keep each image's feature IDs once read, within the cache's limits.
- Effort: small for the pin, medium for the kept IDs. Risk: low.
