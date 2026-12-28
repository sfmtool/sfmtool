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

> _Status (2026-12-26): **Partially done** — starting a run of an op no longer looks on the GUI thread: its worker asks the workspace cache for the index. The row, the menus, the wire's replies and the other steps still look on the GUI thread, and so does the look at the node when such a run ends, branch `workspace-cache-index-on-demand`._
>
> _Status (2026-12-27): **Partially done** — a descriptor search, *Create Track Here* and *Find Nearby Tracks* ask on their worker too. To choose the queue, their start stats every `.sift` file on the GUI thread, as that of *Resect Image* does, and reads the files' metadata there when one has changed. The row, the menus, the wire's replies and the look when a run ends are as before, branch `workspace-cache-viewer-steps-build`._

**An unreadable `.sift` file is reported as "invalid KDF format"**
- Location: `content_hash_of` in `crates/sfmtool-core/src/bench/sift_index/key.rs`, which turns every error of `read_sift_metadata` that is not an I/O error into `KdfError::InvalidFormat`.
- Problem: when a `.sift` file cannot be read for the key, the viewer's hover on the *SIFT Index* row, a run from Python and `sfm xform` say "invalid KDF format: ‹path›.sift: …". The file named is a `.sift` file and no `.kdf` file is at fault, so the first words of the message point at the wrong format. Seen in the viewer with one `.sift` file overwritten with other bytes. The message is older than the branch: it came with the key, in PR #1913.
- Proposed fix: give the look an error of its own with a variant for a `.sift` file that cannot be read, which carries the `SiftError`, in place of borrowing `KdfError`; or, as a smaller step, word the message "cannot read the SIFT file ‹path›: …".
- Effort: small.
- Risk: low: the error's text is asserted by a few tests.
