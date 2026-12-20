# Findings: fix-1219-13-glossary-residue

Findings made while clearing the retired glossary words "world unit(s)",
"bitmap scores" and "descriptor index" from comments, docstrings and specs on
branch `fix-1219-13-glossary-residue`. That change left identifiers alone;
what follows are the private identifiers that still carry the words.

## Hygiene

**Private identifiers still named with "world unit" and "bitmap scores"**
- Location:
  - `world_unit`, a local or parameter holding `metadata.world_space_unit`:
    `crates/sfm-explorer/src/mcp/bench.rs:202,1932,2094` (and the doc comment
    at 2089 that names it), `crates/sfm-explorer/src/track_view/body/mod.rs:2261`
    and `crates/sfm-explorer/src/track_view/body/table.rs:2073`.
  - `bitmap_scores`, the private method that reads the plain and blur-matched
    scores in `crates/sfmtool-core/src/reconstruction/add_image_to_tracks.rs:1121`;
    `clear_bitmap_scores`, `pub(super)` in `crates/sfmtool-core/src/bench/evaluate.rs:1058`
    with its callers in `bench/steps.rs` and `bench/track.rs`; the test
    `the_bitmap_scores_refuse_a_bitmap_or_tile_of_the_wrong_size` in
    `crates/sfmtool-core/src/patch/input_tests.rs:757`; and `bitmap_scores` in
    the example `crates/sfmtool-core/examples/align_vs_congealing.rs:146`.
- Problem: `specs/GLOSSARY.md` retires *world units* (row "world-space unit /
  scene units") and `bitmap score` for a row's score (row "reference view").
  The variables hold the `world_space_unit` field, so *world-space unit* is
  the glossary's word for them. None of these names is public, so a rename
  changes no interface.
- Proposed fix: rename `world_unit` to `world_space_unit`; rename the score
  functions after what they do (for example `clear_scores`, `read_scores`) and
  the test after the scores it checks.
- Effort: low.
- Risk: low: private names only, checked by the compiler.
