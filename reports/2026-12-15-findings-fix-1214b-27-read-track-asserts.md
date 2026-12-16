# Findings from branch `fix-1214b-27-read-track-asserts`

Findings made while making `read_track` refuse its length and tile asserts as
errors, on branch `fix-1214b-27-read-track-asserts`, outside that change.

## Hygiene

**The bench's reference reading panics on views whose photographs differ in channel count**
- Location: `crates/sfmtool-core/src/bench/evaluate.rs`, `read_reference_view` (its `expect_photograph` after `read_track`).
- Problem: a view's tile has its photograph's channel count (`render_view_tile` sizes the samples by `view.source.channels()`), and `TiledPhotograph::from_image` and `TiledPhotograph::cut` are public and keep any channel count, so a Rust caller can pass views of a grey and a colour photograph. `read_track` refuses tiles of different channel counts with `PatchInputError::TileMismatch`, and `render_reference` passes that error on, but the bench's `read_reference_view` turns it into a panic through `expect_photograph`, as it panicked before through `pair_zncc_grid`'s assert. Photographs read from files are decoded to RGB, so the Python bindings that read from files do not reach it; confirmed by reading, not by running. [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics).
- Proposed fix: have the bench refuse such images where it checks every observation's image, or pass the input error on to its caller.
- Effort: low.
- Risk: low.
