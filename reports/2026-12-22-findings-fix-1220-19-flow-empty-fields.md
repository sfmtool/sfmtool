# Findings from `fix-1220-19-flow-empty-fields`

Findings made while making optical flow refuse an empty or mismatched image or
flow field, on branch `fix-1220-19-flow-empty-fields`, that are outside that
change.

## Hygiene

**Refuse an empty image or warp map instead of panicking in the remap functions**
> _Status (2026-12-25): **Done** — `ImageU8` and `WarpMap` refuse a side of 0, and a side past `i32`, in every constructor that takes a size, through one check, so no remap function is given one; the bindings raise `ValueError` naming the argument and read sides with `helpers::u32_size`, branch `fix-1220-53-remap-empty-images`._
- Location: `crates/sfmtool-core/src/camera/remap.rs` (`remap_rows`, which splits the output with `chunks_exact_mut(out_stride)`), `crates/sfmtool-core/src/camera/remap/texels.rs:126-129,157-160` (`clamp(0, w - 1)`); `WarpMap::new` in `crates/sfmtool-core/src/camera/warp_map.rs` and `ImageU8::new` in `crates/sfmtool-core/src/camera/image.rs`, which accept a width or height of 0; the bindings in `crates/sfmtool-py/src/flow/warp.rs`.
- Problem: [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics). Confirmed from Python: `WarpMap.remap_bilinear`, `WarpMap.remap_aniso` and `ImagePyramid.remap_aniso` raise `PanicException` for an image with no rows or no columns ("min > max. min = 0, max = -1"), and for an `(H, 0)` warp map ("chunk size must be non-zero"); a `(0, W)` map returns an empty image. `WarpMap.from_numpy` and `extract_image_u8` also cast each side with `as u32`, so an `(2**32 + 4, 0)` array gives a map of height 4.
- Proposed fix: decide whether `ImageU8` and `WarpMap` may be empty. If not, both constructors refuse a zero side, as `GrayImage` and `FlowField` do, and so do the paths that build either type without `new`, such as `ImageU8::from_channels`; if so, every remap function gives an empty output for an empty map and an error for an empty image. The bindings read their sides with `helpers::u32_size`.
- Effort: medium — both types have many callers across the camera, patch and bench modules.
- Risk: low.

**Build `sfmtool-core` without the `gpu` feature with no compiler warning**
> _Status (2026-12-25): **Done** — the two variables are read in both builds, and `cargo clippy -p sfmtool-core --no-default-features -- -D warnings` passes; no CI job compiles this build yet, branch `fix-1220-53-remap-empty-images`._
- Location: `crates/sfmtool-core/src/features/optical_flow/mod.rs`, `compute_optical_flow_timed` (`gpu_did_final_upsample`, `gpu_start`).
- Problem: `cargo clippy -p sfmtool-core --no-default-features -- -D warnings` fails on an unused `mut` and an unused variable, both read only by the code under `#[cfg(feature = "gpu")]`. `optical-flow.md` § "Dependencies and Cargo Features" offers this build, and no CI job compiles it.
- Proposed fix: gate the two variables with the GPU branch when the level loops are merged into one driver.
- Effort: low.
- Risk: low.

**Return an error from `ImageToGray::gray_row` for a row of the wrong length**
> _Status (2026-12-25): **Done** — the function and its scratch type are `pub(crate)`, since only code in the crate calls it, with rows of matching lengths, branch `fix-1220-53-remap-empty-images`._
- Location: `crates/sfmtool-core/src/features/sift/gray.rs`, `ImageToGray::gray_row`.
- Problem: [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics). The function is public and documents `# Panics` when `rgb` does not hold `3 * out.len()` bytes. Its callers in the crate pass matching rows, so it is reachable from Rust only.
- Proposed fix: make it `pub(crate)` if nothing outside the crate needs it, or return a `Result`.
- Effort: low.
- Risk: low.

**Decide whether `image_readings_from_rgb` refuses an empty image**
- Location: `image_readings_from_rgb` in `crates/sfmtool-core/src/features/sift/`, and its binding in `crates/sfmtool-py/src/sift/image_readings.rs`.
- Problem: it returns readings of 0 for an image with no pixels, as its spec says, where `gray_from_rgb` and `extract_sift` return an error for the same image.
- Proposed fix: refuse it with the same error, and update its spec.
- Effort: low.
- Risk: low.
