# Findings: macos-surface-status-test

Findings made while making the test of a measured patch surface beside the
patch centre independent of the processor architecture, on branch
`macos-surface-status-test`, outside that change.

## Hygiene

**Which texels of a patch are its surface can change with rounding**
- Location: `members` in `crates/sfmtool-core/src/bench/normal/masked_plane/surface/membership.rs`; step 3 of [masked-plane-normal.md](../specs/core/bench/masked-plane-normal.md) § "Which texels are the surface".
- Problem: both bars of the membership test are extreme quantiles. The bar on `F` is about the 6th largest of 2,304 scrambled values, and the bar on the residual is the 99.73% quantile of the residuals at the texels where the views agree, which is close to the largest of them where the views agree at few texels. On `seoul_bull_sculpture_ground_truth_v02`, the views of point 159 agree at 27 texels, with a residual bar of 0.052. With every keypoint coordinate moved by at most one `f32` step they agree at 30, the bar is 0.111, and the members go from 132 to 240, so the point goes from unmeasured to measured with 193 texels. Moving one coordinate of one of its keypoints by one step is enough. Over eight such moves of all keypoints, 9 of the file's 275 points change between measured and unmeasured (or the reason they are unmeasured) in at least one, 42 of the 623 of `seoul_bull_sculpture_colmap_i_solve_subset_v01` and 44 of the 966 of `seattle_backyard_colmap_g_solve_subset_v01`. The result is the same on every run and for any thread count, so this is sensitivity, not nondeterminism.
- Proposed fix: a needs-decision item. Decide whether the residual bar needs a minimum count of agreeing texels, or a quantile that a single texel does not set, and what a patch is stored as where the views agree at fewer.
- Effort: medium.
- Risk: medium: it changes which texels are stored at points measured today, so the ground truths need comparing before and after.

**A JPEG decodes to different pixels on x86-64 and on Apple silicon**
- Location: `ImageU8::read_rgb` in `crates/sfmtool-core/src/camera/image.rs`, through `jpeg-decoder` 0.3.2; [reading-and-writing-images.md](../specs/core/camera/reading-and-writing-images.md) § "Which decoder reads a JPEG".
- Problem: `jpeg-decoder` uses SSSE3 code on x86-64 and scalar code on arm64, and the two round differently, so 3.4% of the channel values of the `seoul_bull_sculpture` photographs differ, by at most 3 grey levels. Every result computed from photographs can therefore differ between the platforms: with the masked-plane normal at its defaults, 7 of the 275 points of `seoul_bull_sculpture_ground_truth_v02`, 47 of the 623 of its solve file and 26 of the 966 of seattle_backyard's change between measured and unmeasured, or the reason they are unmeasured. A test that asserts an exact outcome on real photographs can pass on Linux and Windows and fail on macOS.
- Proposed fix: a needs-decision item. The crate's `platform_independent` feature makes every platform run the scalar code. Measure what it costs in decode time on x86-64 (not measured here) and decide whether equal pixels are worth it.
- Effort: small.
- Risk: medium: every x86-64 result computed from photographs changes slightly, and tests with pinned values may need new ones.
