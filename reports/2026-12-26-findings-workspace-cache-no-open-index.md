# Findings: workspace-cache-no-open-index

Findings made while removing the open and closed states of the SIFT index from the
viewer, on branch `workspace-cache-no-open-index`, and outside that change.

## GUI

**The first look for a SIFT index reads every `.sift` file's metadata on the GUI thread**
- Location: `AppState::refresh_sift_index` and `AppState::look_for_sift_index` in `crates/sfm-explorer/src/sift_index.rs`, which call `look`, which calls `SiftIndexKey::to_look_for` in `crates/sfmtool-core/src/bench/sift_index/key.rs`.
- Problem: where the workspace has a `.sfm-sift-indexes` directory, the first look at a node, and the first after any of its `.sift` files changed, computes the key from the metadata of every `.sift` file in the frame that asks, with no progress shown. Over 17,000 small `.sift` files that the system had cached, on the eight threads a look has of its own, that took about 0.35 s, and the stats of the files about 0.3 s more. Files that are not cached take longer; that was not measured. [`specs/STANDARDS.md`](../specs/STANDARDS.md) asks that work which can take longer than about a second reports through a `&Progress`, and `look` takes one, but its callers on the GUI thread have no task to show it in. The first look on the GUI thread is older than the branch. The stats at the start of each step, as a menu or a tooltip that goes by the index files opens, and for each reply on the wire are new with it. A run of an op is not affected in its own look, which is on a worker, though its start looks on the GUI thread first.
- Proposed fix: make the look that has to read metadata a quiet background task that the row shows as *looking...*, with the held outcome in use until it lands, and have the steps that read the index look on their own workers, as a run of an op does. Step 4 of [`specs/drafts/workspace-cache.md`](../specs/drafts/workspace-cache.md) § "Migration" moves an op run's look into the workspace cache, and is a natural place for it.
- Effort: medium.
- Risk: medium: the bench steps decide their refusals from the index in the caller's own hand today.
