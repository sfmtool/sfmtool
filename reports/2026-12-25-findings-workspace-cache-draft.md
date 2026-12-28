# Findings: workspace-cache-draft

Findings made while writing the draft
[workspace-cache.md](../specs/drafts/workspace-cache.md) on branch
`workspace-cache-draft`, and outside that change.

## Spec

**Specs, doc comments and one op's text call the SIFT index the workspace's, and it is one reconstruction's**
- Location: `specs/ops.md` (three places), `specs/core/bench/expand-track-views.md` (two), `specs/gui/edits/expand-all-track-views.md` (one, quoting the op's doc), the **resource** row of `specs/GLOSSARY.md`, two doc comments in `crates/sfmtool-core/src/bench/expand_track_views.rs`, the doc comment of `SiftIndex` in `crates/sfmtool-ops/src/context.rs` ("the SIFT index of the workspace of the reconstruction"), and the doc text of the op in `crates/sfmtool-ops/src/expand.rs`, which the viewer's dialog, MCP and Python show.
- Problem: each says "the workspace's SIFT index", or the same in other words. The index is the file `<stem>-sift-index.kdf` beside one `.sfmr` (`sift_index_path` in `crates/sfmtool-core/src/bench/sift_index.rs`) and is current only for a reconstruction with exactly its images in its order. [`specs/gui/sift-index.md`](../specs/gui/sift-index.md) gives the reason that "a node carries one index rather than a workspace carrying one". A reader of the op's text can take one index to serve every reconstruction of the workspace. This breaks no standard in [`specs/STANDARDS.md`](../specs/STANDARDS.md); the specs contradict each other.
- Proposed fix: say "the reconstruction's SIFT index" in each place, unless the index moves to the workspace first, as [`specs/drafts/hand-driven-reconstruction.md`](../specs/drafts/hand-driven-reconstruction.md) § "The workspace's index files" proposes.
- Effort: small.
- Risk: low: text only, though a test that compares the op's doc text would change with it.

> _Status (2026-12-25): **Needs decision** — the maintainer has decided that the index becomes the workspace's ([`specs/drafts/workspace-cache.md`](../specs/drafts/workspace-cache.md) § "The SIFT index per workspace", PR #1893). Until that is built the sentences are still wrong about the code. The choice is whether to correct them now, or leave them until the index moves and check them then._
>
> _Status (2026-12-26): **Done** — the index is the workspace's: `find_sift_index` finds it in `.sfm-sift-indexes/` by a key of the reconstruction's images, and the sentences are right about the code, branch `workspace-cache-index-in-workspace`._

**`index-files.md` leaves *Find Nearby Tracks* out of the steps that read the index files**
- Location: `specs/gui/index-files.md` § "What reads them", "Three steps read the files".
- Problem: the list names the descriptor search, *Create Track Here* and *Resect Image*. *Find Nearby Tracks* reads both files too, each only while it is current (`crates/sfm-explorer/src/bench/nearby_tracks.rs`), as [`specs/gui/bench.md`](../specs/gui/bench.md) says.
- Proposed fix: add *Find Nearby Tracks* to the list, and say "Four steps".
- Effort: small.
- Risk: low: text only.

> _Status (2026-12-27): **Done** — the list has *Find Nearby Tracks* and says "Four steps", branch `workspace-cache-cluster-patches`._

**Two specs disagree on how long *Resect Image* takes**
- Location: `specs/gui/edits/resect-image.md` § "Performance" ("runs synchronously in tens of milliseconds on the reconstructions the viewer targets"), and `specs/gui/background-tasks.md` § "Why the work moves off the frame" ("a resection is 838 ms") and § "Which operations go to the background" ("The resection, at 838 ms, is the other bulk edit over the threshold that matters").
- Problem: the two figures differ by more than a factor of ten for the same step, and each spec draws a conclusion from its own: the first that the step can run on the GUI thread, the second that it is slow enough for a worker. Neither names the build, and the second only implies the reconstruction, `dino_dog_toy-embedded`, by the sentence before it. Both sentences are older than the step's read of the whole cluster-patches file on every run (#596), so neither figure is known to include it.
- Proposed fix: measure the step again on a named reconstruction in a release build, from its Action Log row, which gives `read cluster patches` and `resect` a row each, and give that figure in both specs, with the conclusion that follows from it.
- Effort: small.
- Risk: low: text only.
