// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! [`DisFlowParams`] (algorithm parameters, following Kroeger et al.,
//! "Fast Optical Flow using Dense Inverse Search", ECCV 2016), the
//! [`OpticalFlowError`] their validation returns, and [`FlowTiming`]
//! (per-stage timing breakdown).

/// Algorithm parameters for DIS optical flow.
///
/// Notation follows Kroeger et al., "Fast Optical Flow using Dense Inverse Search," ECCV 2016.
/// The flow functions check every field against the image and return an
/// [`OpticalFlowError`] for a value outside the range its doc gives.
#[derive(Debug, Clone, PartialEq, sfmtool_params::Params)]
pub struct DisFlowParams {
    /// Side of the square patches that are matched, in pixels, no larger than
    /// the image's width or height.
    #[param(range = 1..=4096, unit = "px")]
    pub patch_size: u32,
    /// Spacing between the top-left corners of neighbouring patches on the
    /// grid, along both axes. The overlap of the paper is 1 less
    /// `patch_stride` over `patch_size`.
    #[param(range = 1.., unit = "px")]
    pub patch_stride: u32,
    /// Gradient descent iterations per patch.
    #[param(label = "Gradient descent iterations", range = 1..=256)]
    pub grad_descent_iterations: u32,
    /// The finest pyramid level the flow is solved at; 0 is full resolution.
    /// When unset, it is two levels finer than `coarsest_scale`, and at least
    /// 0. The flow is solved down to this level and then upsampled bilinearly
    /// to full resolution, so at level `s` it has no detail finer than `2^s`
    /// pixels.
    pub finest_scale: Option<u32>,
    /// The coarsest pyramid level the flow starts from. When unset, it is
    /// computed from the image's width and lowered to the deepest level that
    /// is at least one pixel on each side. It is raised to `finest_scale`
    /// where that is coarser.
    // See "Automatic coarsest scale" in `specs/core/features/optical-flow.md`.
    pub coarsest_scale: Option<u32>,
    /// Whether the variational refinement runs, which smooths the flow each
    /// level's patches give while keeping it consistent with the images.
    pub variational_refinement: bool,
    /// Inner iterations of the variational refinement's Jacobi solver.
    ///
    /// They are not directly comparable to the SOR iterations of the paper by
    /// Kroeger et al. or of OpenCV's DIS: Jacobi converges more slowly per
    /// iteration, but each iteration runs fully in parallel. About 4/3 as many
    /// as with SOR converge equally far.
    #[param(label = "Variational Jacobi iterations", range = 1..=256)]
    pub variational_jacobi_iterations: u32,
    /// How many outer iterations the variational refinement runs, as a
    /// multiplier: pyramid level `s` runs this many times `s + 1`.
    #[param(range = 1..=64)]
    pub variational_outer_iterations_base: u32,
    /// The variational refinement's weight on a smooth flow, alpha in the
    /// paper.
    #[param(label = "Variational smoothness weight", range = 0.0..)]
    pub variational_alpha: f32,
    /// The variational refinement's weight on matching image gradients, gamma
    /// in the paper.
    #[param(label = "Variational gradient weight", range = 0.0..)]
    pub variational_gamma: f32,
    /// The variational refinement's weight on matching intensities, delta in
    /// the paper.
    #[param(label = "Variational intensity weight", range = 0.0..)]
    pub variational_delta: f32,
    /// Whether each patch's mean is subtracted before it is matched.
    pub normalize_patches: bool,
    /// The least number of pixels, width times height, a pyramid level needs
    /// to be computed on the GPU. A smaller level runs on the CPU, which is
    /// faster on tiny images because it avoids the cost of dispatching the
    /// work. 50000 is about 224 × 224. 0 always uses the GPU when there is
    /// one.
    #[param(label = "GPU min pixels")]
    pub gpu_min_pixels: u32,
}

impl Default for DisFlowParams {
    /// [`Self::default_quality`], the recommended operating point.
    fn default() -> Self {
        Self::default_quality()
    }
}

impl DisFlowParams {
    /// Operating Point 2 (recommended default).
    pub fn default_quality() -> Self {
        Self {
            patch_size: 8,
            patch_stride: 4,
            grad_descent_iterations: 12,
            finest_scale: None,
            coarsest_scale: None,
            variational_refinement: true,
            variational_jacobi_iterations: 7,
            variational_outer_iterations_base: 1,
            variational_alpha: 10.0,
            variational_gamma: 10.0,
            variational_delta: 5.0,
            normalize_patches: true,
            gpu_min_pixels: 50_000,
        }
    }

    /// Operating Point 1 (fast, 600Hz): no variational refinement.
    pub fn fast() -> Self {
        Self {
            patch_size: 8,
            patch_stride: 5,
            grad_descent_iterations: 16,
            finest_scale: Some(3),
            coarsest_scale: None,
            variational_refinement: false,
            variational_jacobi_iterations: 7,
            variational_outer_iterations_base: 1,
            variational_alpha: 10.0,
            variational_gamma: 10.0,
            variational_delta: 5.0,
            normalize_patches: true,
            gpu_min_pixels: 50_000,
        }
    }

    /// Operating Point 3 (high quality, 10Hz): larger patches, more overlap.
    ///
    /// Its finest scale is 1, so the flow is solved at half resolution at
    /// most and upsampled to full resolution.
    pub fn high_quality() -> Self {
        Self {
            patch_size: 12,
            patch_stride: 3,
            grad_descent_iterations: 16,
            finest_scale: Some(1),
            coarsest_scale: None,
            variational_refinement: true,
            variational_jacobi_iterations: 7,
            variational_outer_iterations_base: 1,
            variational_alpha: 10.0,
            variational_gamma: 10.0,
            variational_delta: 5.0,
            normalize_patches: true,
            gpu_min_pixels: 50_000,
        }
    }

    /// Auto-compute coarsest scale from image width.
    pub(super) fn compute_coarsest_scale(&self, width: u32) -> u32 {
        let f = 5.0;
        let val = 2.0 * width as f64 / (f * self.patch_size as f64);
        val.log2().floor() as u32
    }

    /// Check the parameters against a `width` x `height` image and return the
    /// pyramid levels to process as `(finest, coarsest)`, with
    /// `finest <= coarsest` and the coarsest level at least one pixel on each
    /// side.
    pub(super) fn resolve_scales(
        &self,
        width: u32,
        height: u32,
    ) -> Result<(u32, u32), OpticalFlowError> {
        if self.patch_size == 0 {
            return Err(OpticalFlowError::PatchSizeZero);
        }
        if self.patch_stride == 0 {
            return Err(OpticalFlowError::PatchStrideZero);
        }
        if self.patch_size > width || self.patch_size > height {
            return Err(OpticalFlowError::PatchLargerThanImage {
                patch_size: self.patch_size,
                width,
                height,
            });
        }
        for (field, value) in [
            ("grad_descent_iterations", self.grad_descent_iterations),
            (
                "variational_jacobi_iterations",
                self.variational_jacobi_iterations,
            ),
            (
                "variational_outer_iterations_base",
                self.variational_outer_iterations_base,
            ),
        ] {
            if value == 0 {
                return Err(OpticalFlowError::ZeroIterations { field });
            }
        }
        for (field, value) in [
            ("variational_alpha", self.variational_alpha),
            ("variational_gamma", self.variational_gamma),
            ("variational_delta", self.variational_delta),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(OpticalFlowError::InvalidWeight { field, value });
            }
        }

        // Level `s` is `width >> s` by `height >> s` pixels, so the deepest
        // level that is at least one pixel on each side is floor(log2(min)).
        // The patch check above makes both sides at least 1.
        let max_scale = 31 - width.min(height).leading_zeros();
        for (field, scale) in [
            ("finest_scale", self.finest_scale),
            ("coarsest_scale", self.coarsest_scale),
        ] {
            if let Some(scale) = scale {
                if scale > max_scale {
                    return Err(OpticalFlowError::ScaleTooCoarse {
                        field,
                        scale,
                        max_scale,
                    });
                }
            }
        }
        if let (Some(finest), Some(coarsest)) = (self.finest_scale, self.coarsest_scale) {
            if finest > coarsest {
                return Err(OpticalFlowError::FinestAboveCoarsest { finest, coarsest });
            }
        }

        let coarsest = self
            .coarsest_scale
            .unwrap_or_else(|| self.compute_coarsest_scale(width).min(max_scale));
        let finest = self
            .finest_scale
            .unwrap_or_else(|| coarsest.saturating_sub(2));
        Ok((finest, coarsest.max(finest)))
    }

    /// The checks of [`Self::resolve_scales`] that no image passes: those it
    /// makes against the largest image a `u32` side can hold, so every refusal
    /// but [`OpticalFlowError::PatchLargerThanImage`] and a scale the image at
    /// hand is too small for. A caller that checks its settings before it has
    /// an image, such as a bench step's options, refuses with the errors the
    /// flow would.
    pub(crate) fn check_fields(&self) -> Result<(), OpticalFlowError> {
        self.resolve_scales(u32::MAX, u32::MAX).map(|_| ())
    }
}

/// The longest side, in pixels, of a [`GrayImage`](super::GrayImage) or a
/// [`FlowField`](super::FlowField): 2^29.
///
/// The kernels hold pixel positions as `i32`, SIFT doubles the image it is
/// given, and the filters step a few pixels past an edge before they clamp;
/// at this limit all of that stays inside an `i32`.
pub const MAX_SIDE: u32 = 1 << 29;

/// Check that a `width` x `height` image or flow field is at least one pixel
/// and at most [`MAX_SIDE`] on each side, and return its number of pixels.
pub(super) fn pixel_count(width: u32, height: u32) -> Result<usize, OpticalFlowError> {
    if width == 0 || height == 0 {
        return Err(OpticalFlowError::EmptySize { width, height });
    }
    let too_large = OpticalFlowError::SizeTooLarge { width, height };
    if width > MAX_SIDE || height > MAX_SIDE {
        return Err(too_large);
    }
    (width as usize)
        .checked_mul(height as usize)
        .ok_or(too_large)
}

/// Check that `len`, the length of the data named `what`, is `per_pixel`
/// values for each pixel of a `width` x `height` image or flow field, a size
/// [`pixel_count`] passes.
pub(crate) fn check_data_length(
    what: &'static str,
    len: usize,
    width: u32,
    height: u32,
    per_pixel: u32,
) -> Result<(), OpticalFlowError> {
    let expected = pixel_count(width, height)?.checked_mul(per_pixel as usize);
    if expected == Some(len) {
        Ok(())
    } else {
        Err(OpticalFlowError::DataLength {
            what,
            len,
            width,
            height,
            per_pixel,
        })
    }
}

/// Why an optical flow function, or the constructor of a
/// [`GrayImage`](super::GrayImage) or a [`FlowField`](super::FlowField),
/// refused its input.
///
/// A `field` names the [`DisFlowParams`] field at fault, which is also the
/// keyword argument the Python flow bindings take for it, and
/// `sfmtool.bench.pairwise_flow_normal` takes with a `flow_` prefix.
#[derive(Clone, Debug, PartialEq)]
pub enum OpticalFlowError {
    /// An image or a flow field has a width or a height of 0.
    EmptySize { width: u32, height: u32 },
    /// An image or a flow field has a side over [`MAX_SIDE`], or more pixels
    /// than a `usize` counts.
    SizeTooLarge { width: u32, height: u32 },
    /// The data named `what` is not `per_pixel` values for each pixel of the
    /// `width` x `height` image or flow field it is given for.
    DataLength {
        what: &'static str,
        len: usize,
        width: u32,
        height: u32,
        per_pixel: u32,
    },
    /// The two flow fields to compose differ in size; each is
    /// `(width, height)`.
    FlowSizeMismatch { ab: (u32, u32), bc: (u32, u32) },
    /// The two images differ in size; each is `(width, height)`.
    ImageSizeMismatch { a: (u32, u32), b: (u32, u32) },
    /// The initial flow differs in size from the images; each is
    /// `(width, height)`.
    InitialFlowSizeMismatch { image: (u32, u32), flow: (u32, u32) },
    /// `patch_size` is 0.
    PatchSizeZero,
    /// `patch_stride` is 0.
    PatchStrideZero,
    /// `patch_size` is larger than the image's width or height.
    PatchLargerThanImage {
        patch_size: u32,
        width: u32,
        height: u32,
    },
    /// An iteration count is 0.
    ZeroIterations { field: &'static str },
    /// A variational weight is negative, infinite or NaN.
    InvalidWeight { field: &'static str, value: f32 },
    /// `finest_scale` or `coarsest_scale` names a level smaller than one
    /// pixel on a side; `max_scale` is the deepest level that is not.
    ScaleTooCoarse {
        field: &'static str,
        scale: u32,
        max_scale: u32,
    },
    /// `finest_scale` and `coarsest_scale` are both given and `finest_scale`
    /// is the larger.
    FinestAboveCoarsest { finest: u32, coarsest: u32 },
    /// The caller asked the flow to stop.
    Cancelled,
}

impl From<crate::progress::Cancelled> for OpticalFlowError {
    fn from(_: crate::progress::Cancelled) -> Self {
        Self::Cancelled
    }
}

impl std::fmt::Display for OpticalFlowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptySize { width, height } => write!(
                f,
                "an image or flow field must be at least one pixel on each side, \
                 but this one is {width}x{height}"
            ),
            Self::SizeTooLarge { width, height } => write!(
                f,
                "an image or flow field must be at most {MAX_SIDE} pixels on each side, \
                 but this one is {width}x{height}"
            ),
            Self::DataLength {
                what,
                len,
                width,
                height,
                per_pixel,
            } => write!(
                f,
                "{what} has {len} values, but a size of {width}x{height} needs {}",
                u128::from(*width) * u128::from(*height) * u128::from(*per_pixel)
            ),
            Self::FlowSizeMismatch { ab, bc } => write!(
                f,
                "the two flow fields differ in size: {}x{} and {}x{}",
                ab.0, ab.1, bc.0, bc.1
            ),
            Self::ImageSizeMismatch { a, b } => write!(
                f,
                "the two images differ in size: {}x{} and {}x{}",
                a.0, a.1, b.0, b.1
            ),
            Self::InitialFlowSizeMismatch { image, flow } => write!(
                f,
                "the initial flow is {}x{} but the images are {}x{}",
                flow.0, flow.1, image.0, image.1
            ),
            Self::PatchSizeZero => write!(f, "patch_size must be at least 1"),
            Self::PatchStrideZero => write!(f, "patch_stride must be at least 1"),
            Self::PatchLargerThanImage {
                patch_size,
                width,
                height,
            } => write!(
                f,
                "patch_size {patch_size} is larger than the {width}x{height} image"
            ),
            Self::ZeroIterations { field } => write!(f, "{field} must be at least 1"),
            Self::InvalidWeight { field, value } => {
                write!(f, "{field} must be finite and at least 0, got {value}")
            }
            Self::ScaleTooCoarse {
                field,
                scale,
                max_scale,
            } => write!(
                f,
                "{field} {scale} is a pyramid level less than one pixel on a side; \
                 the deepest level of this image is {max_scale}"
            ),
            Self::FinestAboveCoarsest { finest, coarsest } => write!(
                f,
                "finest_scale {finest} is larger than coarsest_scale {coarsest}"
            ),
            Self::Cancelled => write!(f, "the flow was cancelled"),
        }
    }
}

impl std::error::Error for OpticalFlowError {}

/// Per-stage timing breakdown for optical flow computation.
///
/// All times are in seconds. Only populated when
/// [`compute_optical_flow_timed`](super::compute_optical_flow_timed) is used.
#[derive(Clone, Debug, Default)]
pub struct FlowTiming {
    /// Time to build both Gaussian pyramids.
    pub pyramid_build: f64,
    /// Total time spent in DIS inverse search + densification (all levels).
    pub dis_total: f64,
    /// Total time spent in variational refinement (all levels).
    pub variational_total: f64,
    /// Total time spent upsampling flow between levels.
    pub upsample_total: f64,
    /// Total wall-clock time (should ≈ sum of above + overhead).
    pub total: f64,
    /// Number of pyramid levels processed.
    pub levels_processed: u32,
    /// Per-level breakdown: (scale, width, height, dis_time, variational_time).
    pub per_level: Vec<(u32, u32, u32, f64, f64)>,
}
