# Optical Flow

Optical flow estimates, for every pixel of one image, where that pixel moved to in a
second image. sfmtool uses dense flow between frames of an image sequence (usually
video) in three places:

- **Flow-based matching** (`sfm match --flow`, `sfm solve --flow-match`) moves each SIFT
  keypoint along the flow field into the next frame and matches it to the keypoints
  near where it lands, instead of comparing descriptors over every image pair. See
  [flow-based-matching.md](flow-based-matching.md) and
  [_flow_matching.py](../../../src/sfmtool/feature_match/_flow_matching.py).
- **Motion analysis** (`sfm motion` on images) computes frame-to-frame flow and flags
  frames where the motion changes abruptly. See
  [motion-command.md](../../cli/reconstruction/motion-command.md) and
  [image_sequence.py](../../../src/sfmtool/motion/image_sequence.py).
- **Flow visualization** (`sfm flow`) draws the flow between two images. See
  [flow-command.md](../../cli/image-processing/flow-command.md).

The flow itself is computed in Rust, in `sfmtool-core`, by an implementation of DIS
(Dense Inverse Search) with variational refinement. It runs in parallel on the CPU
with rayon, and can also run as wgpu compute shaders on a GPU
([gpu-optical-flow.md](gpu-optical-flow.md)). Python reaches it through the
`sfmtool.flow` bindings in `sfmtool-py`.

## Public Rust Interface

The implementation lives in
[optical_flow/](../../../crates/sfmtool-core/src/features/optical_flow). The two
main entry points are `compute_optical_flow` (zero initialization) and
`compute_optical_flow_with_init` (starts from a provided flow estimate). Both accept
an optional `GpuFlowContext` for GPU acceleration — see
[gpu-optical-flow.md](gpu-optical-flow.md).

```rust
pub fn compute_optical_flow(
    img_a: &GrayImage,
    img_b: &GrayImage,
    params: &DisFlowParams,
    gpu: Option<&gpu::GpuFlowContext>,
    progress: &Progress<'_>,
) -> Result<FlowField, OpticalFlowError>;

pub fn compute_optical_flow_with_init(
    img_a: &GrayImage,
    img_b: &GrayImage,
    params: &DisFlowParams,
    initial_flow: &FlowField,
    gpu: Option<&gpu::GpuFlowContext>,
    progress: &Progress<'_>,
) -> Result<FlowField, OpticalFlowError>;

pub fn compose_flow(
    flow_ab: &FlowField,
    flow_bc: &FlowField,
) -> Result<FlowField, OpticalFlowError>;
```

The image pair must have equal dimensions, and `initial_flow` must have those same
dimensions. Every field of `DisFlowParams` has a range, given under
[Parameters](#parameters), and the functions check the fields against the image
before any work. A mismatch or an out-of-range field returns an
`OpticalFlowError` that names it. For the `gpu` argument, `None` selects the CPU
path. A reusable GPU context can be passed when the crate's default `gpu` feature
is enabled.

After each pyramid level `progress` receives a count of the `pixels` solved so far,
of the sum of the pixels of every level the call solves. The levels of a
[GPU batch](gpu-optical-flow.md#hybrid-cpugpu-routing) run as one submission, so
they are counted together when it ends. The count is of pixels rather than levels
because a level has about four times the pixels of the next coarser one: with three
or more levels the finest has about three quarters of them. On the CPU it took 50 to
70% of the levels' time on Seoul Bull (270 × 480) and Dino Dog Toy (2040 × 1536)
pairs with the `default` and `high_quality` presets, so a count of levels would read
two of three with half of the work left. The pyramid build and the final upsample
are not counted. The functions open no phase, since one call may be one of
hundreds in a caller's loop; `compute_optical_flow_timed` returns the time of each
stage.

A cancelled call returns `OpticalFlowError::Cancelled`. On the CPU the cancel is
looked for before each patch and each variational iteration. It is also looked for
before and after each level, before a GPU batch, and once more before the flow is
returned, so a cancel made while the GPU batch or the final upsample runs is
answered too. Work already submitted to the GPU finishes first.

```rust
use sfmtool_core::features::optical_flow::{
    compose_flow, compute_optical_flow, compute_optical_flow_with_init,
    DisFlowParams, GrayImage,
};

let img_a = GrayImage::new_constant(64, 64, 0.5)?;
let img_b = GrayImage::new_constant(64, 64, 0.5)?;
let img_c = GrayImage::new_constant(64, 64, 0.5)?;
let params = DisFlowParams::default_quality();

let flow_ab = compute_optical_flow(&img_a, &img_b, &params, None, &Progress::none())?;
let flow_bc = compute_optical_flow(&img_b, &img_c, &params, None, &Progress::none())?;
let initial_ac = compose_flow(&flow_ab, &flow_bc)?;
let flow_ac =
    compute_optical_flow_with_init(&img_a, &img_c, &params, &initial_ac, None, &Progress::none())?;
assert_eq!((flow_ac.width(), flow_ac.height()), (64, 64));
```

`compose_flow` composes two flow fields: `result(x) = flow_ab(x) + flow_bc(x + flow_ab(x))`,
used for chaining adjacent-frame flows into long-range estimates. The two fields must
have equal dimensions.

An image or a flow field is at least one pixel and at most `MAX_SIDE` (2^29) pixels on
each side, and every constructor returns an `OpticalFlowError` for another size or for
data of another length, so no function that takes a `GrayImage` or a `FlowField` has an
empty one to handle. The upper limit keeps the kernels' `i32` pixel positions, and
SIFT's doubling of a `GrayImage`, from overflowing. A list of points to advect may be
empty: no points give no points.

Flow values and point coordinates are not checked. `advect_points` gives a NaN position
for a point with a NaN or infinite coordinate, `compose_flow` a NaN flow where `flow_ab`
is NaN or infinite, and a NaN or infinite initial flow can make the solved flow NaN. A
finite point outside the field takes the flow of the nearest edge pixel.

## Algorithm: Dense Inverse Search (DIS)

Reference: Till Kroeger, Radu Timofte, Dengxin Dai, and Luc Van Gool, "Fast Optical Flow
using Dense Inverse Search," ECCV 2016. [arXiv:1603.03590](https://arxiv.org/abs/1603.03590)

### Overview

DIS is a coarse-to-fine patch-based method with three stages:

1. **Inverse search** for patch correspondences
2. **Dense displacement field** creation via patch aggregation across scales
3. **Variational refinement** (optional post-processing)

The "inverse search" trick avoids searching the target image for each reference patch
(expensive) by precomputing the gradient structure of the reference patch and computing
a closed-form update. This makes each patch update O(patch_size^2) rather than
O(search_area^2).

**Inverse search update rule** (Supplementary Section A, Eq. 12):

DIS uses the inverse compositional image alignment of Baker and Matthews (2001) to
avoid recomputing the Hessian at each iteration. For a template patch T centered at x
with current displacement estimate u, the update is:

    S' = nabla(T) . (dW/du)    (steepest descent images, from template gradients)
    H' = sum_x S'^T S'         (Hessian, precomputed once per patch)
    du = H'^{-1} sum_x S'^T . [I_{t+1}(W(x; u)) - T(x)]
    u <- u - du                (minus sign from inverse compositional formulation)

Because S' and H' depend only on the template (reference) patch gradients, they are
precomputed once and reused across all iterations. Only the image difference and the
bilinear extraction of the warped query patch are recomputed per iteration. Since the
warp is a simple translation, dW/du is the identity, so S' = nabla(T).

**Mean normalization** (Section 2.1): Both the template and warped query patch have
their mean intensity subtracted before computing the SSD, providing robustness against
illumination changes.

### Algorithm Steps

1. Build Gaussian image pyramids for both images (scale factor 2)
2. At the coarsest level, initialize flow to zero, or to the initial flow
   downsampled by 2 per level
3. At each pyramid level (coarsest to finest):
   a. Upsample flow from coarser level (x2 spatially, x2 magnitude). A level
      an odd number of pixels wide or high is one pixel wider or higher than
      the upsampled flow, and that column or row repeats its neighbour
   b. For each patch on a regular grid: inverse search via gradient descent
   c. Reject outlier patches: reset if displacement update exceeds patch size
   d. Densify sparse patch updates via photometric-error-weighted averaging (Eq. 3)
   e. Optionally apply variational refinement
4. Upsample the finest level's flow by 2 per level to full resolution, repeating
   the last column and row where the image's width or height is not a multiple
   of `2^finest_scale`

### Parameters

| Symbol | Name | Description | Default | Range |
|--------|------|-------------|---------|-------|
| theta_ps | Patch size (`patch_size`) | Square patch edge length (pixels) | 8 | 1 to the image's width and height |
| | Patch stride (`patch_stride`) | Pixels between the top-left corners of neighbouring patches | 4 | at least 1 |
| theta_it | Iterations (`grad_descent_iterations`) | Gradient descent iterations per patch | 12 | at least 1 |
| theta_sd | Scale factor | Downscaling factor between pyramid levels | 2 | fixed |
| theta_ss | Coarsest scale (`coarsest_scale`) | Coarsest pyramid level | image-dependent | a level at least 1 pixel on each side |
| theta_sf | Finest scale (`finest_scale`) | Finest pyramid level (0 = full resolution) | theta_ss - 2 | as theta_ss, and at most theta_ss when both are given |

The paper sets the patch spacing by an overlap, theta_ov, the fraction of a patch
its neighbour shares, and derives the stride from it. `DisFlowParams` holds the
stride itself, as OpenCV's DIS does, so a caller asking for a stride gets exactly
that stride: theta_ov = 1 - `patch_stride` / `patch_size`. Patches start at
multiples of the stride and stop at the last one that fits the level, so when
`(width - patch_size)` is not a multiple of the stride, the last
`(width - patch_size) mod patch_stride` columns are covered by no patch (rows
likewise) and densification gives them zero flow; variational refinement, when
on, then pulls them toward their neighbours. A stride of 1 covers every pixel.

**Automatic coarsest scale:** `theta_ss = floor(log2(2 * width / (f * theta_ps)))`
where f = 5 (motions up to 1/5 of image width), lowered to the deepest level that
is at least one pixel on each side. An explicit `finest_scale` coarser than the
automatic theta_ss raises it to `finest_scale`.

Below the finest scale nothing is solved: the flow at `finest_scale` is upsampled
bilinearly to full resolution, so it carries no detail finer than
`2^finest_scale` pixels.

### Variational Refinement

The energy minimized is:

    E(U) = integral  delta * Psi(E_I) + gamma * Psi(E_G) + alpha * Psi(E_S) dx

where Psi(a^2) = sqrt(a^2 + epsilon^2) is a robust penalizer with epsilon = 0.001.

Two data terms (intensity constancy E_I and gradient constancy E_G) plus a smoothness
term E_S = ||nabla(u)||^2 + ||nabla(v)||^2.

**Solver:** Jacobi iteration (not the Gauss-Seidel SOR from the original paper). Jacobi
makes all pixels within an iteration independent, enabling SIMD, rayon parallelism, and
GPU compute shaders. It converges slower per iteration, so we use 7 inner iterations
(vs the paper's 5 for SOR).

| Symbol | Name | Default |
|--------|------|---------|
| delta | Intensity weight (`variational_delta`) | 5 |
| gamma | Gradient weight (`variational_gamma`) | 10 |
| alpha | Smoothness weight (`variational_alpha`) | 10 |
| theta_vo | Outer iterations per scale | `variational_outer_iterations_base` x (s + 1), s = scale index; base 1 |
| theta_vi | Inner Jacobi iterations (`variational_jacobi_iterations`) | 7 |

The weights are finite and at least 0, and both iteration counts at least 1.
`variational_refinement` turns the stage on or off.

### Presets

Three quality/speed presets correspond to the DIS paper's operating points:

| Preset | Patch | Stride | Iterations | Finest Scale | Variational |
|--------|-------|--------|------------|--------------|-------------|
| `fast` | 8 | 5 | 16 | 3 (fixed) | disabled |
| `default_quality` | 8 | 4 | 12 | theta_ss - 2 | enabled |
| `high_quality` | 12 | 3 | 16 | 1 (fixed) | enabled |

The strides are those the paper's overlaps give, floor(patch size x (1 - theta_ov))
for theta_ov 0.3, 0.4 and 0.75. No preset solves at full resolution:
`high_quality` stops at half resolution, and `default_quality` two levels finer
than its coarsest scale, so at full resolution only on images narrow enough that
theta_ss is 2 or less. A caller that needs full-resolution flow, for example
between small crops where theta_ss is 0 or 1, sets `finest_scale` to 0, and for
dense patches `patch_stride` to 1.

## Architecture

### Module Structure

```
sfmtool-core/src/features/optical_flow/
├── mod.rs          # Public functions and re-exports
├── dis.rs          # DIS algorithm core
├── flow_field.rs   # Owned and borrowed split-layout flow fields
├── image.rs        # Normalized grayscale image type
├── interp.rs       # Bilinear interpolation, image warping, flow densification
├── params.rs       # Parameters, presets, and timing results
├── pyramid.rs      # Gaussian image pyramid
├── variational.rs  # Variational refinement
├── tests.rs        # End-to-end and composition unit tests
└── gpu/            # GPU compute shader implementation (wgpu)
    ├── mod.rs
    ├── context.rs
    ├── dis_pipeline.rs
    ├── pyramid_pipeline.rs
    ├── tests.rs
    ├── variational.rs
    └── shaders/
        ├── apply_flow_update.wgsl
        ├── blur_downsample.wgsl
        ├── compute_gradients.wgsl
        ├── densify.wgsl
        ├── inverse_search.wgsl
        ├── jacobi_step.wgsl
        ├── precompute_coefficients.wgsl
        ├── upsample_flow.wgsl
        └── warp_by_flow.wgsl
```

The `dis`, `interp`, `pyramid`, and `variational` modules each keep their unit tests
in a colocated `tests.rs` submodule.

### Key Types

**`FlowField`** stores per-pixel (dx, dy) displacements in split layout — separate
`data_u` and `data_v` arrays (both `Vec<f32>`, row-major). The split layout makes
contiguous SIMD loads possible. Methods include `get`, which returns `None` past the
width or height, bilinear `sample` at fractional coordinates, and `advect_points` for
batch keypoint advection. A caller writes a field through `u_slice_mut` and
`v_slice_mut`; the per-pixel setter and the 2x resampling between pyramid levels are
private to the crate. **`FlowFieldRef`** is the same field over borrowed slices.

**`GrayImage`** is a simple f32 grayscale image (row-major, normalized to [0, 1]).
Its `get_pixel(col, row)` returns `None` past the width or height; the flow
kernels, which walk their own bounds, read through a crate-private accessor
without the check.
The grey the flow reads from a photograph is defined once, beside it in
[`image.rs`](../../../crates/sfmtool-core/src/features/optical_flow/image.rs):
`matcher_image_to_gray()`, BT.601 luma rounded to 8 bits
(`MATCHER_GRAY_FORMULA` with `quantize_bits` 8), and `matcher_gray_from_rgb`,
which applies it through `gray_from_rgb`, sfmtool's one RGB-to-grey
conversion. It is the 8-bit grey image the presets were tuned on (within one
level of OpenCV's `COLOR_RGB2GRAY`, and equal to it on all but 0.12% of the
8-bit colours), and Find nearby tracks' patch reads take the same grey.
Coordinate convention: pixel centers at (0.5, 0.5), matching the .sfmr/.sift format
and COLMAP convention. Sampling at (0.5, 0.5) returns the exact top-left pixel value.

**`DisFlowParams`** holds all algorithm parameters, with constructor methods for each
preset (`fast`, `default_quality`, `high_quality`). Includes `gpu_min_pixels` (default
50,000) to control the per-level CPU/GPU routing threshold. Its fields are public, so
a caller starts from a preset and changes the fields it needs
(`DisFlowParams { finest_scale: Some(0), ..DisFlowParams::high_quality() }`).

**`OpticalFlowError`** is what the flow functions and the constructors of `GrayImage`,
`FlowField` and `FlowFieldRef` return for input they refuse: a size with no pixels or
over `MAX_SIDE`, data of the wrong length, images of different sizes, flow fields of
different sizes, an initial flow of another size, or a `DisFlowParams` field out of
its range (a zero patch size, stride or iteration count, a patch larger than the image,
a negative or non-finite weight, a scale with no pixels, a finest scale above an
explicit coarsest scale). For a `DisFlowParams` field it names the field, which is
also the Python keyword of the flow functions.

**`ImagePyramid`** builds a Gaussian pyramid via fused 6-tap blur + 2x downsample at
each level (sigma = 1.0, separable, even tap count for between-pixel centering).

### Internal Modules

**`mod.rs`** runs the steps above in one driver, `solve_flow`, which the three flow
functions call with or without an initial flow. Its `run_levels` holds the loop over
pyramid levels, coarsest to finest, that every level goes through except those in a
[GPU batch](gpu-optical-flow.md#hybrid-cpugpu-routing), and records each level's timing
and counts its pixels.

**`dis.rs`** runs DIS at a single pyramid level: grid creation, patch inverse search
(parallelized via rayon), outlier rejection, densification, and optionally variational
refinement. Densification uses photometric-error-weighted averaging where each patch's
weight is `w = 1 / max(1, |intensity_difference|)`, with the difference on the paper's
0–255 intensity scale. That scale is load-bearing rather than cosmetic: `GrayImage`
stores [0, 1], on which the clamp would always bind, every weight would equal 1.0, and
densification would silently reduce to an unweighted box average over the 4 (default
preset) to 16 (`high_quality`) patches covering each pixel. `interp.rs`'s
`INTENSITY_SCALE` converts at the clamp, and `densify.wgsl` repeats the constant
because a shader cannot import it; `gpu/tests.rs` holds the two together.

Changes to flow accuracy are judged with
[`scripts/benchmark_flow_accuracy.py`](../../../scripts/benchmark_flow_accuracy.py),
which scores endpoint error against closed-form ground truth (affine warps of the
test-data images, plus a two-layer scene carrying a motion boundary) — the counterpart
to `benchmark_optical_flow.py`, which measures only time.

**`variational.rs`** minimizes the energy functional via Jacobi iteration with
double-buffered ping-pong. The Jacobi solver enables per-row parallelism (rayon) and
per-pixel SIMD (SSE2 4-wide for interior rows).

**`interp.rs`** provides bilinear sampling, image warping by flow fields, and flow
densification from sparse patch results.

### Python Bindings

The Python submodule `sfmtool.flow` exposes:

- `compute_optical_flow(img_a, img_b, preset, use_gpu, *, ...)` — returns
  `(flow_u, flow_v)` as two `(H, W)` float32 arrays
- `compute_optical_flow_timed(img_a, img_b, preset, use_gpu, *, ...)` — also
  returns a per-stage timing dictionary
- `compute_optical_flow_with_init(img_a, img_b, initial_flow_u, initial_flow_v, preset, use_gpu, *, ...)` — same with initial flow
- `compose_flow(flow_ab_u, flow_ab_v, flow_bc_u, flow_bc_v)` — returns composed `(flow_u, flow_v)`
- `advect_points(points, flow_u, flow_v)` — advects `(N, 2)` float32 points through a flow field
- `gpu_available()` — returns whether GPU acceleration is available
- `matcher_image_to_gray()` — the `ImageToGray` of the grey the flow reads;
  `sfmtool.sift.gray_from_rgb` with it, times 255 and rounded, makes the
  `uint8` input from an RGB photograph

Images accept two-dimensional `uint8` numpy arrays. Flow fields use separate u/v arrays
(not interleaved), matching the internal split layout. The Python `preset` strings are
`"fast"`, `"default"`, and `"high_quality"`; `"default"` selects the Rust
`DisFlowParams::default_quality()` preset.

The `...` in the three flow functions stands for their keyword-only overrides of
the preset, one for each `DisFlowParams` field and named as it: `patch_size`, `patch_stride`,
`grad_descent_iterations`, `finest_scale`, `coarsest_scale`,
`variational_refinement`, `variational_jacobi_iterations`,
`variational_outer_iterations_base`, `variational_alpha`, `variational_gamma`,
`variational_delta`, `normalize_patches` and `gpu_min_pixels`, and for `progress`,
described below. Each override defaults to
`None`, which keeps the preset's value; no keyword sets a scale back to
automatic, so a caller wanting an automatic scale picks a preset that has one.
They are keywords rather than a parameters object because a call then names only
what it changes, beside the preset it starts from:

```python
from sfmtool.flow import compute_optical_flow

flow_u, flow_v = compute_optical_flow(
    crop_a, crop_b, preset="high_quality", finest_scale=0, patch_stride=1
)
```

An image or flow field with no pixels, arrays whose shapes differ and a value out of
the range in [Parameters](#parameters) raise `ValueError`, the last with the core's
message, and a negative integer raises `OverflowError` before reaching it.

`progress`, default `None`, is a `sfmtool.progress.Progress`, which receives the
count of `pixels` described under [Public Rust Interface](#public-rust-interface)
and stops the call with `InterruptedError` when cancelled
([python-progress.md](../../python-progress.md)). With or without one, the GIL is
released and Ctrl+C stops a call made on the main thread. The flow of an image of
more than 512 × 512 pixels runs on a thread of its own while the calling thread
looks for signals every 50 ms. That of a smaller image, which usually takes less
than those 50 ms, runs on the calling thread and looks for them at each count:
starting a thread slowed the flow of a 64 × 64 crop with the `fast` preset from
0.09 ms to between 0.2 and 0.4 ms, and that of a 270 × 480 pair from 2.9 ms to
3.9 ms. Each such look takes the GIL, so a small flow takes longer while another
thread runs Python code: 53 ms instead of 27 ms for a 270 × 480 pair with the
`default` preset beside a thread that never releases it by itself. Flow-based
matching, whose main thread mostly runs Rust code, is not slower. A caller that runs many flows and reports a count of its own passes each flow
`progress.silenced()`, which passes on a cancel and drops the flow's counts.
`compose_flow` and `advect_points` take no `progress`: each is one pass over a field
or a list of points.

## Initial Flow Support

When computing flow between distant frames (e.g., 10-40 frames apart), large
displacements can exceed the coarse-to-fine pyramid's capture range. Adjacent-frame
flows are cheap and accurate, and can be chained via `compose_flow` to produce
approximate long-range estimates.

Given flow fields F_12 (frame 1 to 2) and F_23 (frame 2 to 3), the composed flow is:

    F_13(x) = F_12(x) + F_23(x + F_12(x))

Error accumulates as ~sqrt(N) * sigma for N chained frames with per-frame error sigma.
At sigma ~ 0.5px (default preset), 10 frames gives ~1.6px accumulated error — within
the DIS patch size, so the solver can refine from there.

`compute_optical_flow_with_init` downsamples the initial flow to the coarsest pyramid
level and starts refinement from there, rather than from zero. This lets the solver
compute the residual correction, converging faster for large displacements.

Chaining breaks down at occlusion boundaries (advected to garbage), out-of-frame points
(lost permanently), and systematic errors at texture boundaries (accumulate linearly).

## Performance

The implementation uses four layers of optimization:

**SIMD (SSE2).** The DIS inverse search inner loop processes 4 pixels per iteration
with vectorized bilinear sampling and Hessian accumulation. The Jacobi solver and
image gradient computation also have SSE2 paths for interior rows, with scalar
fallbacks for borders.

**Jacobi solver.** The variational refinement uses double-buffered Jacobi iteration
rather than the Gauss-Seidel SOR from the original paper. All pixels within an
iteration are independent, which is what makes SIMD, rayon, and GPU parallelism
possible. 7 inner iterations compensate for Jacobi's slower per-iteration convergence.

**Rayon parallelism.** Per-patch inverse search uses `par_iter` (each patch reads
shared images and writes its own result). Jacobi solver rows use `into_par_iter`
(each row writes only its own output slice, no cross-row dependencies thanks to
double-buffering).

**GPU compute shaders.** All five stages (pyramid, inverse search, densification,
variational refinement, flow upsampling) are mapped to wgpu compute shaders with
persistent buffer pools, merged submissions, and GPU-resident flow between levels.
See [gpu-optical-flow.md](gpu-optical-flow.md).

**Split FlowField layout.** `FlowField` uses separate `data_u`/`data_v` arrays rather
than interleaved storage. This makes flow component loads contiguous, benefiting SIMD
(4-wide loads), the Jacobi solver (operates on u and v independently), and the Python
bindings (return separate `(H, W)` arrays without reshaping).

## Benchmarks

Criterion benchmarks in `crates/sfmtool-core/benches/optical_flow.rs` on the test
datasets (dino_dog_toy 2040x1536, seattle_backyard 360x640):

| Group | What it measures |
|-------|-----------------|
| `optical_flow/end_to_end` | Full pipeline, fast + default presets |
| `optical_flow/pyramid` | Gaussian pyramid construction (8 levels) |
| `optical_flow/dis_refine` | Single-level DIS refinement at full resolution |
| `optical_flow/variational` | Variational refinement at full resolution |
| `optical_flow/bilinear` | 1M bilinear samples |

The [CPU tests](../../../crates/sfmtool-core/src/features/optical_flow/tests.rs) cover
identity and translated synthetic images, composition, initial-flow refinement, the
order of the pyramid levels, the scaling of an initial flow between levels, the
size, length and parameter checks, the counts reported and the answer to a cancel at
each of them, points and initial flows far outside the image,
odd image sizes and full-resolution dense patches;
the [GPU tests](../../../crates/sfmtool-core/src/features/optical_flow/gpu/tests.rs)
check CPU/GPU agreement. Accuracy changes are evaluated with the synthetic-ground-truth
benchmark linked in **Internal Modules**; there is no OpenCV DIS cross-validation suite.

## Dependencies and Cargo Features

The `gpu` Cargo feature is enabled by default and activates the optional `wgpu`,
`pollster`, and `bytemuck` dependencies. A `--no-default-features` build keeps the
same function signatures but supplies an unconstructable `GpuFlowContext` stub, so
callers use `None` and run on the CPU. The CPU implementation uses `rayon` for
parallelism. Benchmarks use the `image` and `criterion` dev-dependencies.
