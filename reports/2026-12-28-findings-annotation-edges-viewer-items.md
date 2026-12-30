# Findings made on the branch `annotation-edges-viewer-items`

Findings made outside the change while building the bench part of step 4 of
`specs/drafts/geometric-annotations.md` on the branch
`annotation-edges-viewer-items`: the annotation item on the viewer's bench,
its row map in the node's history, and the MCP tools
`put_annotation_on_bench`, `create_bench_edge`, `commit_bench_annotation` and
`delete_annotation`.

## Spec

**The Action Log's table of entries lists no row for a measurement commit or
a measurement delete, and calls the track commit the bench's one edit**

> _Status (2026-12-29): **Partially done** — the table has a row for a step on
> a measurement or an annotation item committed with Auto-Commit, branch
> `annotation-view-edge-auto-commit`. The rows for the measurement commit and
> delete, and the wording of the track commit's row, are open._

- **Location:** `specs/gui/action-log.md`, the table of entries, the `Edit`
  rows; `crates/sfm-explorer/src/bench/measurement.rs`,
  `AppState::commit_bench_measurement` and `AppState::delete_measurement`.
- **Problem:** `commit_bench_measurement` records an `Edit` row, `Committed
  distance #{n} in {label}` or `Added distance #{n} in {label}`, and
  `delete_measurement` records `Deleted distance #{n} in {label}`. The table
  lists neither, nor the rows of a step committed with Auto-Commit ticked
  (`Set the label of distance #2 to "paw width" and committed distance #2 in
  dino`), and its row for a track commit says it is "the bench's one edit".
  The table is therefore not every entry the viewer writes. The spec is wrong
  and the code is right. This change added the rows for the annotation commit
  and delete and left the track commit's wording as it was.
- **Proposed fix:** add the `Edit` rows for the measurement commit, the
  measurement delete and a step committed with Auto-Commit, and say "the
  track's commit" in place of "the bench's one edit".
- **Effort:** small, a spec edit.
- **Risk:** none.

**The count of bench tools in `bench.md` is not checked against the
catalog, and it was wrong before this change**

- **Location:** `specs/gui/bench.md` § "The wire", "through forty-three MCP
  tools", and § "Non-goals", "The forty-three tools for the steps that
  exist"; `crates/sfm-explorer/src/mcp/tests/catalog.rs`,
  `the_spec_s_counts_are_the_catalog_s_and_the_panels`.
- **Problem:** the test counts the bench family in the catalog (every tool
  whose name contains `bench`, with `create_track_at_pixel` and
  `find_nearby_tracks`) and requires `specs/gui/mcp-server.md` § "The bench
  family" to state that count in three places. It does not read `bench.md`.
  At the base of this branch (`d6e84c2ca`) the catalog and `mcp-server.md`
  said forty, and `bench.md` said forty-three in § "The wire" and forty in
  § "Non-goals". This change adds three tools to the family, so § "The wire"
  agrees with the catalog now, by coincidence, and the change's audit set
  the count in § "Non-goals" to forty-three; the next tool added to the
  family will make both sentences of `bench.md` wrong again with no test
  failing.
- **Proposed fix:** have `bench.md` cite the family without a number ("the
  bench family of MCP tools"), or have the test read `bench.md` too.
- **Effort:** small.
- **Risk:** none.

## Hygiene

**No test reads the hover lines of a track's or a measurement item's chip in
Track View's recent items strip**

- **Location:** `crates/sfm-explorer/src/track_view/recent.rs`,
  `hover_lines` and `measurement_lines`;
  `crates/sfm-explorer/src/track_view/tests.rs`.
- **Problem:** `hover_lines` builds a chip's hover text: for a track its
  stage, its verdict counts, its origin, its position or bearing and where
  its evaluation stands, and for a measurement item `A distance measurement`
  and each endpoint's image or `not placed`. Before this change no test
  called it, and the tests of the strip read only which chips are drawn.
  This change added a test of the annotation item's lines through a
  test-only reader, `recent::hover_lines_of_each`; the track's and the
  measurement item's lines still have no test, so a change to any of them
  passes the suite
  ([STANDARDS.md § "Tests assert something that can fail"](../specs/STANDARDS.md#tests-assert-something-that-can-fail)
  is the nearest standard; this is a gap in what is tested, not a test that
  cannot fail).
- **Proposed fix:** add tests in `track_view/tests.rs` that read
  `hover_lines_of_each` for a track at each stage, with and without an
  origin, and for a measurement item with one endpoint placed.
- **Effort:** small.
- **Risk:** none.
