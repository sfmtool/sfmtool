// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Patch clouds: point-patch storage and normal refinement, and the patch
//! normal a refined cluster's cell displacements give once poses exist.

pub mod blur_matched;
pub(crate) mod cell_plane_fit;
pub mod cell_plane_normals;
pub(crate) mod cell_registration;
pub mod cloud;
pub mod cluster_refine;
pub mod display_bitmaps;
pub mod keypoint_localize;
pub mod keypoint_subpixel;
pub mod member_coherence;
pub mod normal_refine;
pub mod observation_reading;
pub mod pair_sharpness;
pub mod reference_view;
pub mod self_similarity;
pub mod spawn;
pub mod stored_bitmap;
pub mod surface_render;
pub mod texel_agreement;
mod track_views;
pub mod view_selection;

#[cfg(test)]
mod batch_cancel_tests;
#[cfg(test)]
mod input_tests;
#[cfg(test)]
mod region_read_tests;
#[cfg(test)]
mod relief_scene;
#[cfg(test)]
mod sampler_rule_tests;
#[cfg(test)]
mod score_window_tests;

pub use cloud::{HalfvecArraysError, PatchCloud, PatchCloudError};
pub use track_views::{track_keypoints_from_reconstruction, track_views_from_reconstruction};

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use crate::camera::PhotographReadError;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Progress;

/// How a parallel batch reports the items it has finished: a count of `unit`
/// to `progress` about every hundredth of the way through, and at the last
/// item. The counts reported never decrease, whichever thread reaches a step
/// first, so a collector that keeps the latest count reads the batch's
/// progress.
pub(crate) struct PatchCounter<'a, 'p> {
    total: usize,
    step: usize,
    unit: &'static str,
    finished: AtomicUsize,
    /// The last count reported to `progress`, held while reporting so two
    /// threads' reports cannot arrive out of order.
    reported: Mutex<usize>,
    progress: &'a Progress<'p>,
}

impl<'a, 'p> PatchCounter<'a, 'p> {
    /// A counter for a batch of `total` items, reported in `unit`: `patches`
    /// for a batch over a patch cloud.
    pub(crate) fn new(total: usize, unit: &'static str, progress: &'a Progress<'p>) -> Self {
        Self {
            total,
            step: (total / 100).max(1),
            unit,
            finished: AtomicUsize::new(0),
            reported: Mutex::new(0),
            progress,
        }
    }

    /// One more item is finished.
    pub(crate) fn finished(&self) {
        let n = self.finished.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_multiple_of(self.step) || n == self.total {
            // A thread that reached a step after another thread reached a
            // later one reports nothing.
            let mut reported = self.reported.lock().unwrap_or_else(|e| e.into_inner());
            if n > *reported {
                *reported = n;
                self.progress
                    .count(n as u64, Some(self.total as u64), self.unit);
            }
        }
    }
}

/// Caller input a patch kernel refuses before it reads anything: an image
/// index past the views it was given, arguments that must be parallel and
/// are not, a bitmap or tile of the wrong size, tiles that are not one
/// shape, or views whose photographs differ in channel count. Each variant names the argument, as the caller spelled it, so a
/// binding can raise the message as it stands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchInputError {
    /// `argument` names image `view`, where `views` holds `views` images.
    ViewOutOfRange {
        argument: String,
        view: u32,
        views: usize,
    },
    /// `argument` has `len` entries where `parallel_to` has `expected`, and
    /// the two must be parallel.
    Length {
        argument: String,
        len: usize,
        parallel_to: String,
        expected: usize,
    },
    /// `argument` has `len` entries where a `members × members` matrix has
    /// `members²`.
    MatrixSize {
        argument: String,
        len: usize,
        members: usize,
    },
    /// `argument` is position `position`, where `of` has `len` entries.
    PositionOutOfRange {
        argument: String,
        position: usize,
        of: String,
        len: usize,
    },
    /// `argument` holds `len` values where a `resolution × resolution` RGBA
    /// bitmap holds `resolution² · 4`.
    BitmapSize {
        argument: String,
        len: usize,
        resolution: usize,
    },
    /// `argument` is a `side × side` tile where the bitmap it is scored
    /// against is `bitmap_side × bitmap_side`.
    TileSide {
        argument: String,
        side: usize,
        bitmap_side: usize,
    },
    /// `argument[position]` is not an `R × R` tile: its samples have shape
    /// `shape`, `(rows, columns, channels)`, and it holds `valid` flags, where
    /// a tile's rows and columns are both `R` and it holds one flag for each
    /// of its `R²` samples.
    MalformedTile {
        argument: String,
        position: usize,
        shape: [usize; 3],
        valid: usize,
    },
    /// `argument[position]` is an `R × R` tile of `resolution` and `channels`
    /// where `argument[0]` is of `expected_resolution` and
    /// `expected_channels`, and tiles read together must be of one
    /// resolution and channel count.
    TileMismatch {
        argument: String,
        position: usize,
        resolution: usize,
        channels: usize,
        expected_resolution: usize,
        expected_channels: usize,
    },
    /// `argument[position]` names image `image`, whose photograph has
    /// `channels` channels, where `argument[0]` names image `first_image`,
    /// whose photograph has `first_channels`, and the kernel compares the
    /// renders of those photographs, which needs one channel count.
    ChannelCounts {
        argument: String,
        position: usize,
        image: u32,
        channels: u32,
        first_image: u32,
        first_channels: u32,
    },
}

impl std::fmt::Display for PatchInputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ViewOutOfRange {
                argument,
                view,
                views,
            } => write!(
                f,
                "{argument} names image {view}, out of range for the {views} views given"
            ),
            Self::Length {
                argument,
                len,
                parallel_to,
                expected,
            } => write!(
                f,
                "{argument} has {len} entries but {parallel_to} has {expected}; \
                 they must be parallel"
            ),
            Self::MatrixSize {
                argument,
                len,
                members,
            } => write!(
                f,
                "{argument} has {len} entries, where a {members} x {members} matrix \
                 of the members has {}",
                members * members
            ),
            Self::PositionOutOfRange {
                argument,
                position,
                of,
                len,
            } => write!(
                f,
                "{argument} is {position}, out of range for the {len} entries of {of}"
            ),
            Self::BitmapSize {
                argument,
                len,
                resolution,
            } => write!(
                f,
                "{argument} holds {len} values, where a {resolution} x {resolution} RGBA \
                 bitmap holds {}",
                resolution.saturating_mul(*resolution).saturating_mul(4)
            ),
            Self::TileSide {
                argument,
                side,
                bitmap_side,
            } => write!(
                f,
                "{argument} is a {side} x {side} tile, where the bitmap is \
                 {bitmap_side} x {bitmap_side}"
            ),
            Self::MalformedTile {
                argument,
                position,
                shape,
                valid,
            } => write!(
                f,
                "{argument}[{position}] is not a square tile with one valid flag per \
                 sample: its samples have shape {shape:?} and it holds {valid} valid flags"
            ),
            Self::TileMismatch {
                argument,
                position,
                resolution,
                channels,
                expected_resolution,
                expected_channels,
            } => write!(
                f,
                "{argument}[{position}] is {resolution} x {resolution} with {channels} \
                 channels where {argument}[0] is {expected_resolution} x \
                 {expected_resolution} with {expected_channels}; the tiles must match"
            ),
            Self::ChannelCounts {
                argument,
                position,
                image,
                channels,
                first_image,
                first_channels,
            } => write!(
                f,
                "{argument}[{position}] names image {image}, whose photograph has {channels} \
                 channels, where {argument}[0] names image {first_image}, whose photograph \
                 has {first_channels}; the views' photographs must have one channel count"
            ),
        }
    }
}

impl std::error::Error for PatchInputError {}

impl PatchInputError {
    /// [`ViewOutOfRange`](Self::ViewOutOfRange) for the first of `images`
    /// that is not an index into `views` images, named `argument()`.
    pub(crate) fn check_views(
        images: impl IntoIterator<Item = u32>,
        views: usize,
        argument: impl FnOnce() -> String,
    ) -> Result<(), Self> {
        match images.into_iter().find(|&v| v as usize >= views) {
            Some(view) => Err(Self::ViewOutOfRange {
                argument: argument(),
                view,
                views,
            }),
            None => Ok(()),
        }
    }

    /// [`Length`](Self::Length) where `len`, the length of `argument()`, is
    /// not `expected`, the length of `parallel_to`.
    pub(crate) fn check_length(
        len: usize,
        expected: usize,
        argument: impl FnOnce() -> String,
        parallel_to: impl FnOnce() -> String,
    ) -> Result<(), Self> {
        if len == expected {
            Ok(())
        } else {
            Err(Self::Length {
                argument: argument(),
                len,
                parallel_to: parallel_to(),
                expected,
            })
        }
    }

    /// [`ChannelCounts`](Self::ChannelCounts) for the first of `images`,
    /// named `argument()`, whose photograph in `views` has a channel count
    /// other than the first's. Each of `images` indexes `views`, as
    /// [`check_views`](Self::check_views) checks first.
    pub(crate) fn check_channels(
        views: &[ProjectedImage<'_>],
        images: &[u32],
        argument: impl FnOnce() -> String,
    ) -> Result<(), Self> {
        let channels = |image: u32| views[image as usize].source.channels();
        let Some(&first_image) = images.first() else {
            return Ok(());
        };
        let first_channels = channels(first_image);
        match images
            .iter()
            .position(|&image| channels(image) != first_channels)
        {
            Some(position) => Err(Self::ChannelCounts {
                argument: argument(),
                position,
                image: images[position],
                channels: channels(images[position]),
                first_image,
                first_channels,
            }),
            None => Ok(()),
        }
    }

    /// [`MalformedTile`](Self::MalformedTile) for the first of `tiles`, named
    /// `argument()`, that is not square or does not hold one valid flag per
    /// sample, then [`TileMismatch`](Self::TileMismatch) for the first whose
    /// resolution or channel count differs from the first tile's.
    pub(crate) fn check_tiles(
        tiles: &[&reference_view::ViewTile],
        argument: impl Fn() -> String,
    ) -> Result<(), Self> {
        for (position, tile) in tiles.iter().enumerate() {
            let shape = tile.samples.shape();
            let r = shape[0];
            if shape[1] != r || tile.valid.len() != r * r {
                return Err(Self::MalformedTile {
                    argument: argument(),
                    position,
                    shape: [shape[0], shape[1], shape[2]],
                    valid: tile.valid.len(),
                });
            }
        }
        let Some(first) = tiles.first() else {
            return Ok(());
        };
        let (resolution, channels) = (first.resolution(), first.channels());
        match tiles
            .iter()
            .position(|t| t.resolution() != resolution || t.channels() != channels)
        {
            Some(position) => Err(Self::TileMismatch {
                argument: argument(),
                position,
                resolution: tiles[position].resolution(),
                channels: tiles[position].channels(),
                expected_resolution: resolution,
                expected_channels: channels,
            }),
            None => Ok(()),
        }
    }
}

/// Why a patch kernel that reads photographs returned no result: its caller's
/// input, refused before anything was read, or a read of a photograph that
/// failed, [`PhotographReadError::Cancelled`] where `progress` was cancelled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchKernelError {
    /// The caller's input, refused before anything was read.
    Input(PatchInputError),
    /// A read of a photograph failed, or `progress` was cancelled.
    Photograph(PhotographReadError),
}

impl std::fmt::Display for PatchKernelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Input(e) => write!(f, "{e}"),
            Self::Photograph(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for PatchKernelError {}

impl From<PatchInputError> for PatchKernelError {
    fn from(e: PatchInputError) -> Self {
        Self::Input(e)
    }
}

impl From<PhotographReadError> for PatchKernelError {
    fn from(e: PhotographReadError) -> Self {
        Self::Photograph(e)
    }
}

impl From<crate::progress::Cancelled> for PatchKernelError {
    fn from(_: crate::progress::Cancelled) -> Self {
        Self::Photograph(PhotographReadError::Cancelled)
    }
}

impl PatchKernelError {
    /// The read that failed, for a caller that built the kernel's input
    /// itself, so that the kernel cannot refuse it; `why` says why it
    /// cannot.
    ///
    /// # Panics
    ///
    /// Panics with `why` on [`PatchKernelError::Input`], which is a bug in
    /// the caller, not its caller's input.
    pub(crate) fn expect_photograph(self, why: &str) -> PhotographReadError {
        match self {
            Self::Photograph(e) => e,
            Self::Input(e) => panic!("{why}: {e}"),
        }
    }
}

/// Check one patch's view list against `views` images and its keypoints
/// against the list: every image of `patch_views` is in range, and
/// `keypoints`, the length of the keypoint list where one is given, is
/// `patch_views.len()`. The arguments are named `views_name` and
/// `keypoints_name`, followed by `[patch]` for a patch of a batch.
pub(crate) fn check_patch_views(
    views: usize,
    patch_views: &[u32],
    keypoints: Option<usize>,
    views_name: &str,
    keypoints_name: &str,
    patch: Option<usize>,
) -> Result<(), PatchInputError> {
    let name = |base: &str| match patch {
        Some(p) => format!("{base}[{p}]"),
        None => base.to_string(),
    };
    PatchInputError::check_views(patch_views.iter().copied(), views, || name(views_name))?;
    if let Some(len) = keypoints {
        PatchInputError::check_length(
            len,
            patch_views.len(),
            || name(keypoints_name),
            || name(views_name),
        )?;
    }
    Ok(())
}
