# GPU Compute Shaders for DIS Optical Flow

Optical flow gives, for every pixel of one image, where that pixel moved to in a
second image. sfmtool computes it between frames of an image sequence, usually a
video, to match SIFT keypoints from one frame to the next, to find frames where the
camera's motion changes abruptly, and to draw the motion between two images. The
method is DIS (Dense Inverse Search) followed by variational refinement, implemented
in `sfmtool-core` and specified in [optical-flow.md](optical-flow.md). This spec
covers running that computation on a GPU instead of the CPU. A caller turns this on
by passing a `GpuFlowContext` to `compute_optical_flow`. With the `high_quality`
preset, flow on large images is then several times faster than on the CPU (5.0x at
2040×1536, 7.9x at 3840×3840); with the default preset every pyramid level is below
the size at which the GPU is used, so the speed is unchanged.

The GPU runs each stage of the computation (Gaussian pyramid, DIS inverse search,
densification, variational refinement and 2x flow upsampling) as a wgpu compute
shader. Small pyramid levels gain nothing from the GPU, so levels below `gpu_min_pixels`
(50,000 pixels by default) run on the CPU, and the coarsest level at or above that
size and every finer level run on the GPU. With variational refinement on, the GPU
builds the whole pyramid and runs the GPU levels in one submission through inverse
search, densification, variational refinement and upsampling. With it off (the
`fast` preset), only DIS inverse search and densification run on the GPU, one level
at a time. A run from an initial flow is divided between the CPU and the GPU in the
same way. This spec covers the GPU-specific architecture.

## Performance

Measured on Laptop GPU, release build:

| Dataset | Preset | GPU | CPU | Speedup |
|---------|--------|-----|-----|---------|
| Seoul Bull 270×480 | default | 11ms | 10ms | ~1.0x |
| Seoul Bull 270×480 | high_quality | 15ms | 17ms | ~1.1x |
| Seattle Backyard 360×640 | default | 11ms | 10ms | ~1.0x |
| Seattle Backyard 360×640 | high_quality | 15ms | 24ms | **1.7x** |
| Dino Dog Toy 2040×1536 | default | 74ms | 72ms | ~1.0x |
| Dino Dog Toy 2040×1536 | high_quality | 59ms | 293ms | **5.0x** |
| Fisheye 3840×3840 | high_quality | 164ms | 1300ms | **7.9x** |

Default preset levels are all below the GPU threshold (~50K pixels), so GPU mode
effectively runs the same CPU code. Speedup scales with image size on the
high_quality preset, where finer pyramid levels have enough pixels to saturate
GPU parallelism.

## Pipeline Architecture

The pipelines and their shaders live in
[optical_flow/gpu/](../../../crates/sfmtool-core/src/features/optical_flow/gpu).

The DIS algorithm has 5 computational stages, running coarse-to-fine across
pyramid levels:

1. **Gaussian Pyramid** — separable 6-tap blur + 2x downsample
2. **Inverse Search** (DIS core) — per-patch gradient descent with precomputed Hessian
3. **Densification** — aggregate sparse patch flows to a dense field via photometric-error weighting
4. **Variational Refinement** — Jacobi iterations on intensity + gradient + smoothness energy
5. **Flow Upsampling** — bilinear 2x upsample between pyramid levels

The full GPU pipeline, for a run with refinement:

```
[CPU → GPU] Upload two full-resolution images (once)
[GPU] Build Gaussian pyramid (all levels)
[GPU → CPU] Read back one pyramid level (seed for CPU pyramid)
[CPU] Build CPU pyramid from seed (coarse levels only)
[CPU] Process coarse CPU levels (below gpu_min_pixels threshold)
[CPU → GPU] Upload transition flow (once, at CPU→GPU boundary)
[GPU] For each GPU-eligible level coarse-to-fine:
        Copy images from pyramid buffers → DIS buffers
        DIS inverse search → Densify → Variational refine → Upsample
[GPU] Final upsample(s) to full resolution (if finest_scale > 0)
[GPU → CPU] Read back final flow field at full resolution (once)
```

### Hybrid CPU/GPU Routing

The `gpu_min_pixels` field on `DisFlowParams` (default: 50,000, roughly 224×224)
controls per-level routing. Below the threshold, DIS and variational run on CPU;
above it, they run on GPU. The threshold is checked in two places:

- `GpuFlowContext::batch_start` picks the coarsest pyramid level that has at
  least `gpu_min_pixels` pixels and fits the device's limits (below). The driver
  every flow function runs, `solve_flow` in
  [`optical_flow/mod.rs`](../../../crates/sfmtool-core/src/features/optical_flow/mod.rs),
  asks for it when a GPU context is given, with or without an initial flow, and it
  answers `None` when `variational_refinement` is off or when the finest level or
  the full-resolution image does not fit the device. Levels coarser than the batch's
  start run on CPU; that level and every finer one run as one batch on the GPU
  through the pipeline above, with flow kept on the GPU between levels.
- `refine_flow_at_level` in
  [`optical_flow/dis.rs`](../../../crates/sfmtool-core/src/features/optical_flow/dis.rs)
  checks the threshold for each level it is given. `run_levels` in `mod.rs`, the
  one loop over levels outside the batch, calls it with the GPU context for each
  level. Without a batch, a level at or above the threshold that fits the device
  runs on the GPU by itself and copies its flow back to the CPU.

A level that would exceed the device's limits runs on the CPU whatever its size:
the inverse search's one-dimensional dispatch, one thread per patch in workgroups
of 64, must stay within `max_compute_workgroups_per_dimension` (65,535 under
wgpu's default limits, so about 4.2 million patches). The per-pixel stages'
dispatches, in workgroups of 16 pixels a side, must stay within the same limit
(1,048,560 pixels a side). A buffer of one `f32` per pixel, and the refinement's
coefficient buffer of four, must be within the storage-buffer binding and buffer
sizes; under the default 128 MiB binding, the coefficient buffer limits a
refined level to 8,388,608 pixels.
`GpuFlowContext::level_fits` checks a level, and the batch path above also needs
`GpuFlowContext::image_fits` for the full-resolution image, since it holds the
whole pyramid and the full-resolution flow on the GPU. The presets do not come
near the dispatch limit at the image sizes above; a `patch_stride` of 1 at full
resolution reaches it at about 2,050×2,050 pixels, and such a level then runs on
the CPU.

A level smaller than one patch also runs on the CPU, and `level_fits` refuses
it: it has no patch to dispatch. The CPU densification writes zero flow there
and refines that.

The GPU path reads every `DisFlowParams` field the CPU path reads: patch size,
stride, iteration count and patch normalization in the inverse search and
densification uniforms, and the variational weights and iteration counts in the
refinement's.

Per-level routing for fisheye 3840×3840 high_quality (7 pyramid levels):

| Level | Resolution | Pixels | Path | DIS | VAR |
|-------|-----------|--------|------|-----|-----|
| L7 | 30×30 | 900 | CPU | 0.6ms | 11.3ms |
| L6 | 60×60 | 3,600 | CPU | 1.2ms | 6.6ms |
| L5 | 120×120 | 14,400 | CPU | 2.7ms | 5.9ms |
| L4 | 240×240 | 57,600 | GPU | 4.7ms | 4.0ms |
| L3 | 480×480 | 230,400 | GPU | 5.2ms | 4.8ms |
| L2 | 960×960 | 921,600 | GPU | 11.3ms | 8.9ms |
| L1 | 1920×1920 | 3,686,400 | GPU | 38.7ms | 27.6ms |

### Minimizing CPU↔GPU Transfers

Several architectural decisions minimize data movement:

- **Merged DIS+variational submission.** Within a level, DIS and variational share
  a single GPU submission. Flow moves between them via `copy_buffer_to_buffer` (no
  CPU round-trip). When a level runs on its own through `refine_flow_at_level`
  (`GpuFlowContext::run_dis_and_variational`), the two images and the initial flow
  are uploaded once, DIS and variational refinement share one submission and one
  `device.poll` wait, and only the refined flow is read back.

- **GPU inter-level upsampling.** Between consecutive GPU levels, `upsample_flow.wgsl`
  keeps flow on GPU. Only the transition from the last CPU level to the first GPU
  level uses a CPU upload.

- **GPU pyramid construction.** `blur_downsample.wgsl` builds the pyramid on GPU.
  Images are copied to DIS buffers via `copy_buffer_to_buffer` (no per-level CPU
  upload). A single pyramid level is read back to seed the CPU pyramid for coarse
  levels.

- **GPU final upsample.** After the last variational refinement, the flow stays on
  GPU for the final upsample(s) to full resolution. Readback happens at the final
  size.

- **Single-submission encoding.** All GPU levels (plus final upsample steps) are
  encoded into a single `CommandEncoder` with one `queue.submit()` + `device.poll(Wait)`.
  Per-level uniform buffers and bind groups are allocated upfront (`LevelBindGroups`).

- **Zero-copy resize.** `resize_flow_to` takes `FlowField` by value and returns it
  directly when dimensions already match (the common case after GPU final upsample).

### Buffer Pools

What persists between frame pairs is the `GpuFlowContext`: the device, the queue, and
every compute pipeline and bind-group layout, compiled once. The buffers do not.
`GpuDisPipeline`, `GpuVariationalRefiner` and `GpuPyramidPipeline` each expose a
`create_pool(device, …)` that allocates one pool per run, sized upfront for the
*largest* level that run will touch, and every level and every outer iteration then
works out of that one pool — so no allocation happens inside the per-level loop, which
is where it would cost, and nothing needs interior mutability to be shared across
frames. Storage buffers carry `COPY_SRC | COPY_DST` so a level's output can feed the
next level's input without a round trip through the CPU; uniform parameter buffers
carry `COPY_DST` and are updated in place with `queue.write_buffer()`.

## Compute Shaders

### 1. Gaussian Pyramid (`blur_downsample.wgsl`)

One compute dispatch per pass (horizontal, then vertical), 16×16 workgroups, one
thread per output pixel reading its six taps straight from the input storage buffer.
The 2x downsample is free — stride the output coordinates by 2. Two entry points
(`horiz` and `vert`) share the same shader module, and it is the entry point, not a
uniform field, that selects the pass.

Kernel: 6-tap separable Gaussian `[0.017560, 0.129748, 0.352692, 0.352692, 0.129748, 0.017560]`
with between-pixel centering at offsets -2.5, -1.5, -0.5, +0.5, +1.5, +2.5.

### 2. Inverse Search (`inverse_search.wgsl`, `compute_gradients.wgsl`)

One thread per patch with a sequential loop over the patch's `patch_size²`
pixels (64 for the 8×8 patch of the `fast` and `default` presets, 144 for the
12×12 patch of `high_quality`).
Dispatched 1D with 64-thread workgroups. Gradient computation runs as a
separate dispatch in the same compute pass.

Per-level GPU DIS cost:

| Resolution | GPU DIS | CPU DIS | Speedup |
|-----------|---------|---------|---------|
| 240×240 | 4.7ms | 7.8ms | **1.7x** |
| 480×480 | 5.2ms | 30.5ms | **5.9x** |
| 960×960 | 11.3ms | 124.7ms | **11.0x** |
| 1920×1920 | 38.7ms | 502.9ms | **13.0x** |

### 3. Densification (`densify.wgsl`)

Gather-based: one thread per output pixel. For each pixel, loops over all patches
that could cover it (bounded by patch size and stride). Dispatched 2D with 16×16
workgroups.

The photometric weight `1 / max(1, |Δintensity|)` is evaluated on the 0–255 scale, so
the shader carries its own `INTENSITY_SCALE` constant matching `interp.rs`'s. WGSL
cannot import the Rust constant, so the two are held together by the CPU/GPU parity
tests in `gpu/tests.rs` rather than by the compiler — a silent divergence here changes
results without failing to build. See
[optical-flow.md](optical-flow.md) for why the scale is load-bearing.

### 4. Variational Refinement

Four compute shaders:

1. `warp_by_flow.wgsl` — bilinear warp of target image by current flow
2. `precompute_coefficients.wgsl` — fused gradient computation + coefficient
   precomputation (packed as `vec4(a11, a12, a22, b1)` + separate `b2`)
3. `jacobi_step.wgsl` — double-buffered Jacobi iteration (ping-pong), 16×16
   workgroups, 7 inner iterations per outer iteration
4. `apply_flow_update.wgsl` — apply accumulated du/dv to the flow field

All outer iterations are encoded into a single command buffer with
`encoder.clear_buffer()` between iterations (no CPU–GPU sync until the end).

Per-level GPU variational cost:

| Resolution | GPU VAR | CPU VAR | Speedup |
|-----------|---------|---------|---------|
| 240×240 | 4.0ms | 13.4ms | **3.4x** |
| 480×480 | 4.8ms | 32.7ms | **6.8x** |
| 960×960 | 8.9ms | 74.3ms | **8.3x** |
| 1920×1920 | 27.6ms | 211.7ms | **7.7x** |

The CPU baseline is already well-optimized with rayon parallel rows + SSE2 SIMD
(4-wide) for the Jacobi inner loop.

### 5. Flow Upsampling (`upsample_flow.wgsl`)

One thread per output pixel, bilinear-samples the coarser flow field with clamped
boundary conditions, multiplies by 2.0. Dispatched 2D with 16×16 workgroups.
Used for both inter-level upsampling and the final upsample to full resolution.

## Textures vs Storage Buffers

Storage buffers (`array<f32>`) are used throughout for both images and mutable
intermediate data (flow fields, Jacobi ping-pong buffers, coefficients). The
asymmetric kernel centering in the pyramid shader makes explicit compute cleaner
than hardware texture samplers.

## Buffer Layout

| Buffer | Format | Size | Usage |
|--------|--------|------|-------|
| pyr_ref[L], pyr_tgt[L] | `storage<f32>` | W/2^L × H/2^L per level | GPU pyramid levels |
| pyr_intermediate | `storage<f32>` | max(W/2 × H) | Horizontal pass output |
| img_ref, img_tgt | `storage<f32>` | W×H per level | DIS input images |
| grad_x, grad_y | `storage<f32>` | W×H | Reference image gradients |
| flow_u, flow_v | `storage<f32>` | W×H | Current flow estimate |
| patch_flow_u, patch_flow_v | `storage<f32>` | N_patches each | Inverse search's per-patch flow |
| coefficients, b2 | `storage<vec4<f32>>`, `storage<f32>` | W×H each | Variational coefficients, packed `vec4(a11, a12, a22, b1)` plus `b2` |
| du_0, dv_0, du_1, dv_1 | `storage<f32>` | W×H each | Jacobi ping-pong |
| warped + gradient images | `storage<f32>` | W×H each | Warped target + derivatives |

## GPU vs CPU Similarity

GPU and CPU produce functionally equivalent results.

| Preset | Condition | Endpoint Error |
|--------|-----------|----------------|
| fast (DIS only) | All frame gaps | **0.000 px** (bit-identical) |
| default (DIS + variational) | Gap 1 | 0.010 px (0.07% relative) |
| default | Gap 20 | 0.346 px (0.48% relative) |
| default | Gap 100 | 0.713 px (1.37% relative) |

The small variational differences arise from floating-point ordering differences
between GPU and CPU. These differences can cause DIS patches in later levels to
converge to different local minima in occluded regions, amplifying the error for
large frame gaps. In well-conditioned regions the error is negligible.

With `high_quality`, whose finer levels run on the GPU, the flow differs from the
CPU's by these amounts, from zero and from an initial flow of twice the flow to the
next frame:

| Pair | Initial flow | RMS per component | Median | Pixels over 0.5 px |
|------|--------------|-------------------|--------|--------------------|
| Seattle Backyard 10 to 12 | none | 0.034 px | 0.0001 px | 0.15% |
| Seattle Backyard 10 to 12 | given | 0.011 px | 0.00003 px | 0.002% |
| Seattle Backyard 20 to 22 | none | 0.30 px | 0.005 px | 4.4% |
| Seattle Backyard 20 to 22 | given | 0.33 px | 0.0001 px | 4.0% |
| Dino Dog Toy 42 to 44 | none | 3.7 px | 0.076 px | 30% |
| Dino Dog Toy 42 to 44 | given | 1.0 px | 0.017 px | 19% |

The two flows fit the images equally well: the median absolute difference between the
first image and the second warped by the flow agrees within 0.03 grey levels of 255
on every row.

## Testing

The GPU tests in
[`gpu/tests.rs`](../../../crates/sfmtool-core/src/features/optical_flow/gpu/tests.rs)
compare GPU and CPU output on synthetic and checked-in images. Those images are small
enough that the presets' `gpu_min_pixels` leaves every level of most of them to the CPU,
so most tests lower it. On a checked-in image a few patches end in another minimum (see
[GPU vs CPU Similarity](#gpu-vs-cpu-similarity)), so most of those tests limit the median
difference and the share of pixels that differ by more than 0.1 px rather than the root
mean square.

On a machine with no GPU adapter each test prints a skip message and passes without
running. Setting `SFMTOOL_REQUIRE_GPU` (to anything but empty or `0`) makes a
missing adapter a test failure instead. The Linux
`test-linux-rust (all-but-bench-and-geometry-bundle-adjust)` CI job, which
runs the tests under `features::`, installs `mesa-vulkan-drivers`, so the
tests run on lavapipe, Mesa's software Vulkan driver, and sets that variable
so the job cannot pass by skipping them. On a Linux machine without a GPU, installing the same package is enough
to run them.

## Jacobi Kernel — the binding contract

The kernel itself is
[`jacobi_step.wgsl`](../../../crates/sfmtool-core/src/features/optical_flow/gpu/shaders/jacobi_step.wgsl),
a transliteration of `jacobi_pixel_scalar_to_row` from `variational.rs`; read the two
side by side, since they must agree pixel for pixel or the parity tests in
`gpu/tests.rs` fail.

What the shader file cannot say for itself is why its bindings are shaped the way they
are. The entry point is `main`, at `@workgroup_size(16, 16)`, one thread per pixel, and
its single data bind group carries eight storage buffers — which is the *limit*, not a
coincidence. wgpu's default `max_storage_buffers_per_shader_stage` is 8, while the
natural layout wants eleven: the `du`/`dv` ping-pong pairs (4), the current flow (2),
and five scalar coefficient fields. So the coefficients are packed into one
`array<vec4<f32>>` of `(a11, a12, a22, b1)` plus a separate `b2` array, which lands
exactly on 8, and that packing is why `precompute_coefficients.wgsl` writes a `vec4`
rather than five planes. Anything added to this kernel's inputs has to find room inside
those eight or raise the device limit, which would narrow the set of GPUs the viewer
runs on.

Double buffering is the other invariant: the pass reads `du_old`/`dv_old` and writes
`du_new`/`dv_new`, and the caller swaps the two pairs between inner iterations, so a
sweep never reads a value that same sweep wrote — that is what makes it Jacobi rather
than Gauss–Seidel, and it is the property the CPU SOR path deliberately does not have.
The uniforms (`width`, `height`, `alpha`) sit in a second bind group so the data group
can be rebuilt without touching them.

The Jacobi shader reads every neighbour value from global storage buffers; it does
not cache tiles in workgroup shared memory. Caching them is proposed in
[../../drafts/gpu-optical-flow-jacobi-shared-memory-amendment.md](../../drafts/gpu-optical-flow-jacobi-shared-memory-amendment.md).

## Timing Profiles

**Fisheye 3840×3840 high_quality** (164ms GPU, 1300ms CPU = 7.9x):

| Stage | GPU | CPU | Notes |
|-------|-----|-----|-------|
| Pyramid | 23ms | 97ms | GPU builds + seed readback |
| CPU levels (L7–L5) DIS | 4ms | 4ms | Below threshold, same code |
| CPU levels (L7–L5) VAR | 18ms | 18ms | L7 alone is 10ms (8 outer iters) |
| GPU levels (L4–L1) batch | 65ms | 1153ms | Single command buffer, one submit |
| Upsample/resize | ~2ms | 178ms | GPU final upsample, zero-copy return |

**Dino Dog Toy 2040×1536 high_quality** (59ms GPU, 293ms CPU = 5.0x):

| Stage | GPU | CPU | Notes |
|-------|-----|-----|-------|
| Pyramid | 8ms | 19ms | GPU builds + seed readback |
| CPU levels (L6–L3) DIS | 11ms | 11ms | Below threshold, same code |
| CPU levels (L6–L3) VAR | 16ms | 16ms | Same |
| GPU levels (L2–L1) batch | 18ms | 244ms | Single command buffer, one submit |
| Upsample/resize | ~1ms | 37ms | Transition upsample only |

Note: CPU variational on coarse levels is surprisingly expensive — the fisheye L7
(30×30) takes 10ms because `outer_iterations = 1 × (7+1) = 8`. This is 14% of
total GPU time and runs entirely on CPU.

## References

- `crates/sfmtool-core/src/features/optical_flow/` — Rust optical flow implementation
- `crates/sfmtool-core/src/features/optical_flow/gpu/` — GPU compute shaders and pipeline code
