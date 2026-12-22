# Findings from branch `fix-1220-14-nearby-sift-read-shared`

Findings made while giving the binding `NearbyTrackSources` and the viewer's
*Find Nearby Tracks* one read of the `.sift` files, on branch
`fix-1220-14-nearby-sift-read-shared`, outside that change.

## Hygiene

**`find_nearby_tracks` hands every source its whole range of the bar**
- Location: `crates/sfmtool-core/src/bench/nearby/find.rs`, `find_nearby_tracks`: `let phase = progress.phase(source.name())` for each source, and the `far-field sweep`, `depth layers` and `bench tracks` stages after them.
- Problem: a phase keeps the range of the `Progress` it is opened on, and no stage is given a share with `split`. Guided matching counts the other images to the end of that range, so with `.sift` files the bar is full once guided matching ends, while the constellation, the far-field sweep, the depth layers and the building of the bench tracks have still to run. `specs/gui/operation-progress.md` § "Nesting" says a caller carves a share of its own range for each child. The viewer's test `the_sift_reads_are_counted_and_leave_the_find_its_share_of_the_bar` sees guided matching report the end of the whole operation's range.
- Proposed fix: split the range over the sources to run, the far-field sweep, the depth layers and the bench tracks, and open each stage's phase on its share.
- Effort: low.
- Risk: low; only the bar changes. That test's last assertion states guided matching's place in the bar and changes with it.

**Create Track Here reads every image's keypoints without a count or a cancel between files**
- Location: `crates/sfm-explorer/src/bench/track_at_pixel.rs`, `run`, the `read keypoints` phase.
- Problem: the loop reads each image's `.sift` keypoints with `ImageKeypoints::read`, one after another, and neither counts the images nor checks for cancellation until the last is read. [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress) treats a loop over every image as long-running, to be reported and checked. Not measured on a large capture. `specs/gui/background-tasks.md` describes the poll on either side of the read.
- Proposed fix: check `progress.is_cancelled()` before each file and count the files on a share of the step's range, as `read_sift_files` does for *Find Nearby Tracks*, keeping the per-file warning for a file that cannot be read.
- Effort: low.
- Risk: low.
