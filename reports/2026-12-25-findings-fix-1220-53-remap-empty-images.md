# Findings from `fix-1220-53-remap-empty-images`

Findings made while making `ImageU8` and `WarpMap` refuse a size with a side
of 0, on branch `fix-1220-53-remap-empty-images`, that are outside that change.

## Hygiene

**Return an error from `WarpMap::from_patch` for a resolution too large for a map**
- Location: `WarpMap::from_patch` and `WarpMap::from_patch_surface` in `crates/sfmtool-core/src/camera/warp_map.rs`, and the binding `WarpMap.from_patch` in `crates/sfmtool-py/src/flow/warp.rs`.
- Problem: [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics). Both functions allocate `2 * resolution * resolution` values with no check of `resolution`, so `2**31` panics with "capacity overflow". The other constructors refuse such a size with `WarpMapError::Size`.
- Proposed fix: check the resolution with `check_map_size` and return a `Result`, or check it where a caller supplies it (the binding, and each kernel's options) if the kernels' calls should stay infallible.
- Effort: medium — the kernels in `patch/`, `bench/` and the viewer call both functions.
- Risk: low.

**Return an error from `PerSphericalTileSourceStack::build_rotation_only` for a stack no memory holds**
- Location: `PerSphericalTileSourceStack::build_rotation_only` in `crates/sfmtool-core/src/spherical/per_tile_source_stack.rs`, "Pass 2: allocate per-level CSR buffers".
- Problem: [Caller input never panics](../specs/STANDARDS.md#caller-input-never-panics). The buffers' lengths are products with no overflow check. From Python, a 4-tile rig given `set_patch_size(2**31)` and one 8 x 4 equirectangular source raises `PanicException: capacity overflow`.
- Proposed fix: compute each length with `checked_mul`, allocate with `try_reserve_exact`, and return a new `BuildError` variant that names the patch size and the number of rows, as `render_consensus_atlas` does for its atlas (`SphericalTileRig::nan_atlas`).
- Effort: small.
- Risk: low.
