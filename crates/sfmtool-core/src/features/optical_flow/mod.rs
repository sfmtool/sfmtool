// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Dense optical flow computation using the Dense Inverse Search (DIS) algorithm.
//!
//! Reference: Kroeger et al., "Fast Optical Flow using Dense Inverse Search," ECCV 2016.
//!
//! # Example
//! ```
//! use sfmtool_core::progress::Progress;
//! use sfmtool_core::features::optical_flow::{compute_optical_flow, DisFlowParams, GrayImage};
//!
//! let img_a = GrayImage::new_constant(64, 64, 0.5).unwrap();
//! let img_b = GrayImage::new_constant(64, 64, 0.5).unwrap();
//! let params = DisFlowParams::default_quality();
//! let flow = compute_optical_flow(&img_a, &img_b, &params, None, &Progress::none()).unwrap();
//! assert_eq!(flow.width(), img_a.width());
//! ```
//!
//! # Flow composition and initialization
//! ```
//! use sfmtool_core::progress::Progress;
//! use sfmtool_core::features::optical_flow::{
//!     compute_optical_flow, compute_optical_flow_with_init, compose_flow,
//!     DisFlowParams, GrayImage,
//! };
//!
//! let img_a = GrayImage::new_constant(64, 64, 0.5).unwrap();
//! let img_b = GrayImage::new_constant(64, 64, 0.5).unwrap();
//! let img_c = GrayImage::new_constant(64, 64, 0.5).unwrap();
//! let params = DisFlowParams::fast();
//!
//! let flow_ab = compute_optical_flow(&img_a, &img_b, &params, None, &Progress::none()).unwrap();
//! let flow_bc = compute_optical_flow(&img_b, &img_c, &params, None, &Progress::none()).unwrap();
//! let chained = compose_flow(&flow_ab, &flow_bc).unwrap();
//! let refined =
//!     compute_optical_flow_with_init(&img_a, &img_c, &params, &chained, None, &Progress::none()).unwrap();
//! assert_eq!(refined.width(), img_a.width());
//! ```

mod dis;
mod flow_field;
#[cfg(feature = "gpu")]
pub mod gpu;
mod image;
mod interp;
mod params;
mod pyramid;
mod variational;

// When the gpu feature is off, provide a stub type so the public API is consistent.
#[cfg(not(feature = "gpu"))]
pub mod gpu {
    /// Stub type when GPU support is not compiled in. Cannot be constructed.
    pub struct GpuFlowContext(());
}

// The container types live in their own modules but keep their original
// paths: `optical_flow::GrayImage` and friends are imported crate-wide and
// through the PyO3 bindings.
pub use flow_field::{FlowField, FlowFieldRef};
pub use image::{matcher_gray_from_rgb, matcher_image_to_gray, GrayImage, MATCHER_GRAY_FORMULA};
pub use params::{DisFlowParams, FlowTiming, OpticalFlowError, MAX_SIDE};

pub(crate) use params::check_data_length;

use crate::progress::Progress;
use std::ops::RangeInclusive;
use std::time::Instant;

use pyramid::ImagePyramid;

/// Internals exposed for benchmarking only. Not part of the public API.
#[doc(hidden)]
pub mod bench {
    pub use super::interp::sample_bilinear;
    pub use super::pyramid::ImagePyramid;

    use super::{DisFlowParams, FlowField, GrayImage};

    /// Build a Gaussian pyramid (for benchmarking pyramid construction).
    pub fn build_pyramid(img: &GrayImage, num_levels: u32) -> Vec<(u32, u32)> {
        let pyr = ImagePyramid::build(img, num_levels);
        (0..num_levels as usize)
            .map(|i| (pyr.level(i).width(), pyr.level(i).height()))
            .collect()
    }

    /// Run a single level of DIS refinement (for benchmarking the core loop).
    pub fn refine_flow_at_level(
        ref_image: &GrayImage,
        tgt_image: &GrayImage,
        flow: &mut FlowField,
        params: &DisFlowParams,
        scale_index: u32,
    ) {
        super::dis::refine_flow_at_level(
            ref_image,
            tgt_image,
            flow,
            params,
            scale_index,
            None,
            &super::Progress::none(),
        );
    }

    /// Run variational refinement (for benchmarking).
    pub fn variational_refine(
        ref_image: &GrayImage,
        tgt_image: &GrayImage,
        flow: &mut FlowField,
        params: &DisFlowParams,
    ) {
        super::variational::variational_refine(
            ref_image,
            tgt_image,
            flow,
            &super::variational::VariationalParams::for_level(params, 0),
            &super::Progress::none(),
        );
    }
}

/// Compute dense optical flow from image A to image B.
///
/// Input images are single-channel grayscale f32 normalized to [0, 1].
/// Returns a FlowField the same size as the input images, or an
/// [`OpticalFlowError`] when the images differ in size or a field of
/// `params` is out of its range for them.
///
/// `progress` receives a count of the `pixels` solved after each pyramid
/// level, of the sum of the pixels of every level that is solved. The levels
/// of a GPU batch are one submission and are counted together when it ends.
///
/// A cancel through `progress` is looked for at each iteration of a patch's
/// search, at each patch the dense field is made from and at each iteration of
/// the variational refinement on the CPU, before and after each pyramid level,
/// before a GPU batch and before the flow is returned, and gives
/// [`OpticalFlowError::Cancelled`]. Work already submitted to the GPU finishes
/// first.
///
/// Pass a [`gpu::GpuFlowContext`] to run the pyramid levels with at least
/// `gpu_min_pixels` pixels on the GPU, or `None` for the CPU path. Those levels
/// run DIS on the GPU; when variational refinement is on, the GPU also builds the
/// pyramid and runs the refinement and the flow upsampling.
pub fn compute_optical_flow(
    img_a: &GrayImage,
    img_b: &GrayImage,
    params: &DisFlowParams,
    gpu: Option<&gpu::GpuFlowContext>,
    progress: &Progress<'_>,
) -> Result<FlowField, OpticalFlowError> {
    compute_optical_flow_timed(img_a, img_b, params, gpu, progress).map(|(flow, _)| flow)
}

/// Compute dense optical flow with per-stage timing breakdown.
///
/// Returns `(flow, timing)` where `timing` contains precise measurements
/// of each pipeline stage, or the errors of [`compute_optical_flow`].
pub fn compute_optical_flow_timed(
    img_a: &GrayImage,
    img_b: &GrayImage,
    params: &DisFlowParams,
    gpu: Option<&gpu::GpuFlowContext>,
    progress: &Progress<'_>,
) -> Result<(FlowField, FlowTiming), OpticalFlowError> {
    solve_flow(img_a, img_b, params, None, gpu, progress)
}

/// Solve the flow from `img_a` to `img_b` from the coarsest pyramid level to
/// the finest, starting from `initial_flow`, or from zero without one, and
/// upsample it to full resolution. The flow functions all run this.
fn solve_flow(
    img_a: &GrayImage,
    img_b: &GrayImage,
    params: &DisFlowParams,
    initial_flow: Option<&FlowField>,
    gpu: Option<&gpu::GpuFlowContext>,
    progress: &Progress<'_>,
) -> Result<(FlowField, FlowTiming), OpticalFlowError> {
    let image = (img_a.width(), img_a.height());
    let size_b = (img_b.width(), img_b.height());
    if size_b != image {
        return Err(OpticalFlowError::ImageSizeMismatch {
            a: image,
            b: size_b,
        });
    }
    if let Some(flow) = initial_flow.map(|flow| (flow.width(), flow.height())) {
        if flow != image {
            return Err(OpticalFlowError::InitialFlowSizeMismatch { image, flow });
        }
    }
    let (finest, coarsest) = params.resolve_scales(image.0, image.1)?;

    let t_total = Instant::now();
    let mut timing = FlowTiming {
        levels_processed: coarsest - finest + 1,
        ..FlowTiming::default()
    };
    let level_dims: Vec<(u32, u32)> = (0..=coarsest)
        .map(|scale| (image.0 >> scale, image.1 >> scale))
        .collect();

    let mut solved = SolvedPixels {
        progress,
        done: 0,
        total: pixel_count(&level_dims[finest as usize..]),
    };

    let (coarsest_w, coarsest_h) = level_dims[coarsest as usize];
    let mut flow = match initial_flow {
        Some(initial_flow) => {
            let mut flow = initial_flow.clone();
            for _ in 0..coarsest {
                flow = flow.downsample_2x();
            }
            resize_flow_to(flow, coarsest_w, coarsest_h)
        }
        None => FlowField::zeros(coarsest_w, coarsest_h),
    };

    // The coarsest level of the GPU batch, which runs that level and every
    // finer one with the flow kept on the GPU between them.
    #[cfg(feature = "gpu")]
    let batch = gpu.and_then(|gpu| Some((gpu, gpu.batch_start(&level_dims, finest, params)?)));
    #[cfg(not(feature = "gpu"))]
    let batch: Option<(&gpu::GpuFlowContext, u32)> = None;

    let t_pyramid = Instant::now();
    let upsamples_left = match batch {
        #[cfg(feature = "gpu")]
        Some((gpu, start)) => {
            // The GPU builds the whole pyramid. Where levels coarser than the
            // batch run first, the finest of them is read back and the CPU
            // builds the rest from it.
            let seed_level = (start < coarsest).then(|| {
                let (w, h) = level_dims[start as usize + 1];
                (start as usize + 1, w, h)
            });
            let (gpu_pyramid, seed) =
                gpu.build_gpu_pyramid(img_a, img_b, level_dims.len(), seed_level);
            let pyramids = seed.map(|(seed_a, seed_b)| {
                [seed_a, seed_b].map(|seed| {
                    ImagePyramid::build_from_level(&seed, start + 1, coarsest - start - 1)
                })
            });
            timing.pyramid_build = t_pyramid.elapsed().as_secs_f64();

            if let Some(pyramids) = &pyramids {
                let scales = start + 1..=coarsest;
                flow = run_levels(
                    pyramids,
                    flow,
                    scales,
                    params,
                    Some(gpu),
                    &mut timing,
                    &mut solved,
                )?;
                flow = upsample_to(flow, level_dims[start as usize], &mut timing);
            }

            let gpu_scales: Vec<(u32, u32, u32)> = (finest..=start)
                .rev()
                .map(|scale| {
                    let (w, h) = level_dims[scale as usize];
                    (scale, w, h)
                })
                .collect();
            progress.check_cancel()?;
            let t_gpu = Instant::now();
            // The batch ends with the final upsamples.
            flow = gpu.run_gpu_levels_prebuilt(&gpu_pyramid, &gpu_scales, flow, params, finest);
            // One submission, so its time is not divided by stage or level.
            timing.dis_total += t_gpu.elapsed().as_secs_f64();
            timing
                .per_level
                .extend(gpu_scales.iter().map(|&(s, w, h)| (s, w, h, 0.0, 0.0)));
            solved.add(&level_dims[finest as usize..=start as usize]);
            0
        }
        _ => {
            let pyramids = [img_a, img_b].map(|img| ImagePyramid::build(img, coarsest + 1));
            timing.pyramid_build = t_pyramid.elapsed().as_secs_f64();
            let scales = finest..=coarsest;
            flow = run_levels(
                &pyramids,
                flow,
                scales,
                params,
                gpu,
                &mut timing,
                &mut solved,
            )?;
            finest
        }
    };

    let t_upsample = Instant::now();
    for _ in 0..upsamples_left {
        flow = flow.upsample_2x();
    }
    let flow = resize_flow_to(flow, image.0, image.1);
    timing.upsample_total += t_upsample.elapsed().as_secs_f64();
    timing.total = t_total.elapsed().as_secs_f64();

    // A cancel since the last level's check, such as one the last count's
    // receiver asked for or one made while the GPU batch ran.
    progress.check_cancel()?;
    Ok((flow, timing))
}

/// The number of pixels in levels of these sizes.
fn pixel_count(level_dims: &[(u32, u32)]) -> u64 {
    level_dims
        .iter()
        .map(|&(w, h)| u64::from(w) * u64::from(h))
        .sum()
}

/// How far a solve has got, in pixels rather than levels: a level has about
/// four times the pixels of the next coarser one, and the finest takes half or
/// more of the levels' time, so a count of levels would read as nearly done
/// with half of the work left.
struct SolvedPixels<'p, 'a> {
    progress: &'p Progress<'a>,
    /// The pixels of the levels solved so far.
    done: u64,
    /// The pixels of every level the solve runs.
    total: u64,
}

impl SolvedPixels<'_, '_> {
    /// Count the levels of these sizes as solved, and report the count.
    fn add(&mut self, level_dims: &[(u32, u32)]) {
        self.done += pixel_count(level_dims);
        self.progress.count(self.done, Some(self.total), "pixels");
    }
}

/// Refine `flow`, at the size of the coarsest level of `scales`, at each level
/// of `scales` from coarsest to finest, one level at a time, and return it at
/// the size of the finest. `pyramids` are those of image A and image B.
///
/// Each level runs on `gpu` or on the CPU, as
/// [`dis::refine_flow_at_level`] chooses, and is counted in `solved`. A cancel
/// through its `progress` is looked for before each level, and after each
/// before it is counted, since a cancelled level is left unfinished.
fn run_levels(
    pyramids: &[ImagePyramid; 2],
    mut flow: FlowField,
    scales: RangeInclusive<u32>,
    params: &DisFlowParams,
    gpu: Option<&gpu::GpuFlowContext>,
    timing: &mut FlowTiming,
    solved: &mut SolvedPixels<'_, '_>,
) -> Result<FlowField, OpticalFlowError> {
    let progress = solved.progress;
    let coarsest = *scales.end();
    for scale in scales.rev() {
        progress.check_cancel()?;
        let [ref_img, tgt_img] = pyramids.each_ref().map(|p| p.level(scale as usize));
        let (w, h) = (ref_img.width(), ref_img.height());
        if scale < coarsest {
            flow = upsample_to(flow, (w, h), timing);
        }
        let level =
            dis::refine_flow_at_level(ref_img, tgt_img, &mut flow, params, scale, gpu, progress);
        progress.check_cancel()?;
        timing.dis_total += level.dis_secs;
        timing.variational_total += level.var_secs;
        timing
            .per_level
            .push((scale, w, h, level.dis_secs, level.var_secs));
        solved.add(&[(w, h)]);
    }
    Ok(flow)
}

/// Upsample `flow` by 2 to the next finer level, `size` pixels.
fn upsample_to(flow: FlowField, size: (u32, u32), timing: &mut FlowTiming) -> FlowField {
    let t_upsample = Instant::now();
    let flow = resize_flow_to(flow.upsample_2x(), size.0, size.1);
    timing.upsample_total += t_upsample.elapsed().as_secs_f64();
    flow
}

/// Compose two flow fields: result(x) = flow_ab(x) + flow_bc(x + flow_ab(x)).
///
/// The composed field maps points from image A to image C via B.
/// `flow_bc` is sampled at the advected position using bilinear interpolation.
/// A NaN or infinite flow in `flow_ab` gives a NaN result at that pixel.
///
/// Rows are processed in parallel via Rayon.
///
/// # Errors
///
/// [`OpticalFlowError::FlowSizeMismatch`] when the two fields differ in size.
pub fn compose_flow(
    flow_ab: &FlowField,
    flow_bc: &FlowField,
) -> Result<FlowField, OpticalFlowError> {
    compose_flow_ref(&flow_ab.as_ref(), &flow_bc.as_ref())
}

/// Compose two flow fields from borrowed views. See [`compose_flow`], whose
/// errors it returns.
pub fn compose_flow_ref(
    flow_ab: &FlowFieldRef<'_>,
    flow_bc: &FlowFieldRef<'_>,
) -> Result<FlowField, OpticalFlowError> {
    use rayon::prelude::*;

    let ab = (flow_ab.width(), flow_ab.height());
    let bc = (flow_bc.width(), flow_bc.height());
    if ab != bc {
        return Err(OpticalFlowError::FlowSizeMismatch { ab, bc });
    }

    let (w, h) = ab;
    let ws = w as usize;
    let mut result = FlowField::zeros(w, h);

    result
        .data_u
        .par_chunks_mut(ws)
        .zip(result.data_v.par_chunks_mut(ws))
        .enumerate()
        .for_each(|(row, (row_u, row_v))| {
            let row = row as u32;
            for col in 0..w {
                let (dx_ab, dy_ab) = flow_ab.pixel(col, row);
                let mid_x = col as f32 + 0.5 + dx_ab;
                let mid_y = row as f32 + 0.5 + dy_ab;
                let (dx_bc, dy_bc) = flow_bc.sample(mid_x, mid_y);
                row_u[col as usize] = dx_ab + dx_bc;
                row_v[col as usize] = dy_ab + dy_bc;
            }
        });

    Ok(result)
}

/// Compute dense optical flow from image A to image B, starting from an initial
/// flow estimate instead of zero.
///
/// The initial flow is downsampled into the coarsest pyramid level, and the solver
/// refines from there. This is useful when a chained or approximate flow is available
/// as a starting point — the solver only needs to compute the residual correction.
///
/// A [`gpu::GpuFlowContext`] is used as [`compute_optical_flow`] uses it.
///
/// Input images are single-channel grayscale f32 normalized to [0, 1].
/// The initial flow must have the same dimensions as the input images; the
/// errors are those of [`compute_optical_flow`], and
/// [`OpticalFlowError::InitialFlowSizeMismatch`]. Its values are not checked:
/// a NaN or infinite one can make the result NaN.
pub fn compute_optical_flow_with_init(
    img_a: &GrayImage,
    img_b: &GrayImage,
    params: &DisFlowParams,
    initial_flow: &FlowField,
    gpu: Option<&gpu::GpuFlowContext>,
    progress: &Progress<'_>,
) -> Result<FlowField, OpticalFlowError> {
    solve_flow(img_a, img_b, params, Some(initial_flow), gpu, progress).map(|(flow, _)| flow)
}

/// Resize a flow field to target dimensions, cropping, or padding by repeating
/// the last column and row. Takes ownership to avoid cloning when dimensions
/// already match.
///
/// Padding is needed where a level is an odd number of pixels wide or high:
/// upsampling the next coarser level, `floor(n / 2)` pixels, by 2 gives one
/// pixel fewer than the level. Repeating the edge gives those pixels the flow
/// of their neighbours rather than none, as the GPU's upsample shader does by
/// clamping its reads.
fn resize_flow_to(flow: FlowField, target_w: u32, target_h: u32) -> FlowField {
    if flow.width() == target_w && flow.height() == target_h {
        return flow;
    }

    let mut result = FlowField::zeros(target_w, target_h);
    let src_w = flow.width() as usize;
    let src_h = flow.height() as usize;
    let dst_w = target_w as usize;
    let copy_w = src_w.min(dst_w);

    for row in 0..target_h as usize {
        let src_start = row.min(src_h - 1) * src_w;
        let dst_start = row * dst_w;
        for (src, dst) in [
            (&flow.data_u, &mut result.data_u),
            (&flow.data_v, &mut result.data_v),
        ] {
            let src_row = &src[src_start..src_start + src_w];
            let dst_row = &mut dst[dst_start..dst_start + dst_w];
            dst_row[..copy_w].copy_from_slice(&src_row[..copy_w]);
            dst_row[copy_w..].fill(src_row[src_w - 1]);
        }
    }

    result
}

#[cfg(test)]
mod tests;
