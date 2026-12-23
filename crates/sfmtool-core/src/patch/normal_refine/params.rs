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
#[derive(Debug, Clone, Copy, PartialEq, sfmtool_params::Params)]
pub enum PatchWindow {
    /// Uniform weight over the whole square grid. A turn of the patch in its
    /// own plane changes the score; mainly a baseline to compare the others
    /// with.
    Uniform,
    /// A Gaussian weight about the centre, over the whole square grid.
    #[param(
        good_for = "Scoring the whole square while its centre counts most. The corners still \
                    count, so a turn of the patch in its own plane changes the score, and a \
                    view at a grazing angle stretches them the most. It reads more samples \
                    than gaussian_disk."
    )]
    Gaussian {
        /// The Gaussian's sigma, in units of the patch's half side: the patch
        /// spans -1 to 1 on each axis.
        #[param(default = 0.6)]
        sigma: f64,
    },
    /// A Gaussian weight inside the disc that fits in the square. It is
    /// radial, so a turn of the patch in its own plane does not change the
    /// score, and the corners a grazing view stretches do not enter it. The
    /// recommended choice for a score of renders on the flat square.
    // Renders through a measured surface take `Self::for_render`'s weights.
    #[param(
        good_for = "A score that a turn of the patch in its own plane leaves unchanged: it \
                    leaves out the corners, which are also what a view at a grazing angle \
                    stretches the most. The choice of every step by default. It does not see \
                    content that is only in the corners, and it reads the fewest samples of \
                    the three."
    )]
    GaussianDisk {
        /// The Gaussian's sigma, in units of the patch's half side: the patch
        /// spans -1 to 1 on each axis.
        #[param(default = 0.6)]
        sigma: f64,
    },
}

/// How the renders a score compares were made, which decides the weights the
/// score reads their samples with ([`PatchWindow::for_render`]).
///
/// A render **through the surface** follows a measured point's patch surface:
/// each sample sits at its texel's height, and only the included texels the
/// view sees carry data. A render **on the flat square** is the patch's plane
/// with data at every sample on the photograph. For a measured point whose
/// field is flat, every texel included at height `0`, the two renders place
/// every sample alike, and the render through the surface is still the one
/// that leaves out the texels the view does not see.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TileRender {
    /// On the flat square, whether or not the point is measured.
    FlatSquare,
    /// Through the point's measured patch surface.
    ThroughSurface,
}

impl TileRender {
    /// [`Self::ThroughSurface`] where `through_surface`, else
    /// [`Self::FlatSquare`].
    pub fn through(through_surface: bool) -> Self {
        if through_surface {
            Self::ThroughSurface
        } else {
            Self::FlatSquare
        }
    }

    /// The render a score that compares a render made as `self` with one made
    /// as `other` reads: through the surface where both are, and on the flat
    /// square where either is flat, since the surface's mask does not say
    /// which samples of a flat render the score should read.
    pub fn pair(self, other: Self) -> Self {
        Self::through(self == Self::ThroughSurface && other == Self::ThroughSurface)
    }

    /// [`Self::pair`] over every render a score compares under one set of
    /// weights: through the surface where there is at least one and each is
    /// through it.
    pub fn all(renders: impl IntoIterator<Item = Self>) -> Self {
        let mut renders = renders.into_iter().peekable();
        let any = renders.peek().is_some();
        Self::through(any && renders.all(|r| r == Self::ThroughSurface))
    }
}

impl TileRender {
    /// Check, in a debug build, that weights for renders made as `self` may
    /// score a render made as `render`: a render on the flat square is never
    /// scored with the weights of renders through the surface. Every reader
    /// that scores a render against weights it was given calls it.
    #[track_caller]
    pub(crate) fn debug_assert_weights(self, render: TileRender) {
        debug_assert!(
            self == TileRender::FlatSquare || render == TileRender::ThroughSurface,
            "a render on the flat square is scored with the weights of renders through a \
             measured surface"
        );
    }
}

impl PatchWindow {
    /// The weights a score of renders made as `render` reads their samples
    /// with: `self` for renders on the flat square, and [`Self::Uniform`]
    /// for renders through a measured point's surface.
    ///
    /// The window follows the render. A render through the surface carries
    /// data only at the included texels the view sees, so that mask already
    /// says which samples a score reads, and it takes the window's place:
    /// every sample that carries data weighs the same, the corners of the
    /// square included. A render on the flat square has data wherever it is
    /// on the photograph, including the corners where the flat square
    /// departs most from a measured surface, so it keeps the round window,
    /// whether or not the point is measured. A score that compares the two
    /// kinds reads the flat square's weights ([`TileRender::pair`]).
    ///
    /// ```
    /// use sfmtool_core::patch::normal_refine::{PatchWindow, TileRender};
    ///
    /// let disc = PatchWindow::GaussianDisk { sigma: 0.6 };
    /// assert_eq!(disc.for_render(TileRender::FlatSquare), disc);
    /// assert_eq!(disc.for_render(TileRender::ThroughSurface), PatchWindow::Uniform);
    /// let mixed = TileRender::ThroughSurface.pair(TileRender::FlatSquare);
    /// assert_eq!(disc.for_render(mixed), disc);
    /// ```
    pub fn for_render(self, render: TileRender) -> Self {
        match render {
            TileRender::ThroughSurface => Self::Uniform,
            TileRender::FlatSquare => self,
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
