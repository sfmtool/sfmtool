# Findings: colour-residual-track-view

Findings made while showing the colour residual in Track View, on branch
`colour-residual-track-view`, outside that change.

## Hygiene

**`ColourResidualReader::read` does not see a cancel while the photographs are in memory**
- Location: `crates/sfmtool-core/src/reconstruction/inconsistent_colour/colour_residual.rs` (`ColourResidualReader::read`).
- Problem: its doc comment says it returns `ColourResidualError::Cancelled` for a cancelled call. The function polls no cancel itself: it only passes its `Progress` to the reads of a photograph's tiles, so over photographs already decoded it runs to its end and returns the residuals. Seen by calling it, through the bench's `read_colour_residuals`, on the demo scene with the cancel flag set before the call: it returned `Ok`. The bench function now checks the flag before it calls the reader, so a cancel during the read is still not seen. For one track the read then takes about 1 ms a view (57 to 66 ms for the 55 views of the longest track of `dino_dog_toy`), so the cost is small; the doc comment is wrong about it, against [Long-running functions take a Progress](../specs/STANDARDS.md#long-running-functions-take-a-progress).
- Proposed fix: call `progress.check_cancel()?` before each view in the loop that reads the views, and test it with a flag set before the call.
- Effort: small.
- Risk: low.

> _Status (2026-12-28): **Done** — `ColourResidualReader::read` looks for a cancel before it reads each view, and `a_cancelled_read_of_one_point_reads_no_view` tests it, branch `colour-residuals-section`._
