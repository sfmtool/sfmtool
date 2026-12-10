// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The per-view [`ProjectedImage`], the [`PatchWindow`] scoring weight, the
//! [`Sampler`] / [`SamplerChoice`] re-exports, and the shared numeric
//! thresholds.

use crate::camera::{CameraIntrinsics, TiledPhotograph};
use crate::geometry::RigidTransform;

/// A source image together with the projection that maps world points into it:
/// the camera intrinsics, its world-to-camera pose, and the tiled photograph a
/// kernel reads its colour from. Everything a patch needs to be rendered from
/// one view. The photograph is made once and borrowed for every render, so a
/// kernel that renders a view many times allocates no photograph per render,
/// and one that reads through the render entry points of
/// [`sampler`](crate::camera::sampler) reads only the regions each render
/// needs.
#[derive(Clone, Copy)]
pub struct ProjectedImage<'a> {
    pub camera: &'a CameraIntrinsics,
    pub cam_from_world: &'a RigidTransform,
    pub source: &'a TiledPhotograph,
}

/// Per-pixel weight applied to the `R×R` patch when scoring (the NCC window).
///
/// `sigma` is expressed in normalized patch coordinates (the patch spans
/// `(s, t) ∈ [-1, 1]²`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PatchWindow {
    /// Uniform weight over the whole square grid (rotation-leaky; mainly a
    /// baseline).
    Uniform,
    /// Gaussian center weight over the square grid.
    Gaussian { sigma: f64 },
    /// Gaussian weight confined to the inscribed disk — radial, so in-plane
    /// rotation is exactly free and grazing corners don't leak in.
    /// Recommended default, for a point read on its flat square
    /// ([`Self::for_point`]).
    GaussianDisk { sigma: f64 },
}

impl PatchWindow {
    /// The window a score of one point's renders weights their samples by:
    /// `self` for a point read on its flat square, and [`Self::Uniform`] for
    /// a point whose patch surface is measured.
    ///
    /// A measured point's renders carry data only at the included texels each
    /// observation sees, so that mask already says which samples a score
    /// reads, and it replaces the window: every sample that carries data
    /// weighs the same, the corners of the square included. Every score of a
    /// point, its stored readings, its localization, its sub-pixel step, its
    /// member coherence and its view selection, takes its window from here, so
    /// they read the same samples with the same weights.
    ///
    /// ```
    /// use sfmtool_core::patch::normal_refine::PatchWindow;
    ///
    /// let disc = PatchWindow::GaussianDisk { sigma: 0.6 };
    /// assert_eq!(disc.for_point(false), disc);
    /// assert_eq!(disc.for_point(true), PatchWindow::Uniform);
    /// ```
    pub fn for_point(self, measured: bool) -> Self {
        if measured {
            Self::Uniform
        } else {
            self
        }
    }
}

pub use crate::camera::sampler::{Sampler, SamplerChoice};

/// Windowed norm² below which a colour channel counts as flat (no texture
/// signal); flat channels are dropped from a z-normalized stack so every inner
/// product stays well-defined.
pub(in crate::patch) const FLAT_NORM_SQ_EPS: f64 = 1e-6;

/// Minimum number of commonly-valid pixels for a support to be scoreable.
pub(in crate::patch) const MIN_MASK_PIXELS: usize = 8;
