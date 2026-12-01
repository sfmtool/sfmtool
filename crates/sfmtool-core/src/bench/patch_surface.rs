// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The patch surface an editable track carries: the rows a commit writes for
//! it in a reconstruction that holds patch surfaces, stated against the patch
//! frame they were measured or read in.
//!
//! `specs/core/bench/editable-track.md` § "The patch surface" is the design.
//! The rows keep the frame they are stated against, so a step that moves the
//! track's patch changes nothing here: whoever reads the rows in the track's
//! frame as it now stands ([`TrackPatchSurface::in_frame`]) carries them from
//! their frame by the rule every edit of a reconstruction follows
//! ([`carry_patch_surface_rows`], [`carry_visibility_row`]).

use sfmtool_sfmr_format::{unpack_visibility_bits, visibility_row_bytes, PatchSurfaceStatus};

use crate::reconstruction::edited::{PointRecord, PointView};
use crate::reconstruction::{
    carry_patch_surface_rows, carry_visibility_row, OldPatchRows, PatchFrameEdit,
    PatchSurfaceCarry, StoredPatchFrame,
};

use super::track::TrackPayload;

/// A track's patch surface: its height field and status, and the visibility
/// bits of the images it has bits for, stated against [`Self::frame`].
///
/// A track carries one only in a reconstruction that holds patch surfaces:
/// [`track_of_point`](super::track_of_point) reads the point's rows, and
/// [`masked_plane_normal`](super::masked_plane_normal) puts the surface it
/// measures there. A commit writes it carried into the frame it commits
/// ([`Self::in_frame`]).
///
/// The bits are kept per image rather than per observation: a bit says what
/// that image's photograph shows of the surface, whichever sighting in it is
/// `in`. A point that observes one image twice is read with the first
/// observation's bits and committed with them for both. An image the track
/// holds no bits for, such as one a step added, takes the default row.
#[derive(Debug, Clone, PartialEq)]
pub struct TrackPatchSurface {
    /// The patch frame the rows are stated against, as a reconstruction
    /// stores it.
    pub frame: StoredPatchFrame,
    /// Whether the rows state a measured surface. An unmeasured surface has
    /// the default rows of its frame.
    pub status: PatchSurfaceStatus,
    /// Texels a side, `R`.
    pub resolution: usize,
    /// The `R²` height codes, in texel order `y · R + x`.
    pub height_codes_y_x: Vec<i8>,
    /// Per image, ascending, its packed visibility bits (`⌈R² / 8⌉` bytes).
    /// Empty for an unmeasured surface.
    pub visibility_y_x_bits: Vec<(u32, Vec<u8>)>,
}

impl TrackPatchSurface {
    /// A measured surface stated against `frame`: `height_codes_y_x` holds
    /// `R²` codes, and each image's bits are packed.
    pub(crate) fn measured(
        frame: StoredPatchFrame,
        resolution: usize,
        height_codes_y_x: Vec<i8>,
        mut visibility_y_x_bits: Vec<(u32, Vec<u8>)>,
    ) -> Self {
        visibility_y_x_bits.sort_by_key(|(image, _)| *image);
        Self {
            frame,
            status: PatchSurfaceStatus::Measured,
            resolution,
            height_codes_y_x,
            visibility_y_x_bits,
        }
    }

    /// The unmeasured surface of `frame`: every code `0`.
    pub(crate) fn unmeasured(frame: StoredPatchFrame, resolution: usize) -> Self {
        Self {
            frame,
            status: PatchSurfaceStatus::Unmeasured,
            resolution,
            height_codes_y_x: vec![0; resolution * resolution],
            visibility_y_x_bits: Vec::new(),
        }
    }

    /// The rows `view`, a point of a value that holds patch surfaces, stores,
    /// stated against its stored patch frame: its height row and status, and
    /// the bits of the first observation of each image. `None` in a value
    /// that holds none, or for a point with no stored patch frame.
    pub(crate) fn of_point(view: &PointView<'_>) -> Option<Self> {
        let frame = view.stored_patch_frame()?;
        let heights = view.patch_height_codes_y_x()?;
        let status = view
            .patch_surface_status()
            .unwrap_or(PatchSurfaceStatus::Unmeasured);
        let resolution = heights.nrows();
        let height_codes_y_x: Vec<i8> = heights.iter().copied().collect();
        if status != PatchSurfaceStatus::Measured {
            return Some(Self::unmeasured(frame, resolution));
        }
        let mut visibility_y_x_bits: Vec<(u32, Vec<u8>)> = Vec::new();
        for (k, observation) in view.observations().iter().enumerate() {
            let image = observation.image_index;
            if visibility_y_x_bits.iter().any(|(i, _)| *i == image) {
                continue;
            }
            if let Some(bits) = view.patch_visibility_y_x_bits(k) {
                visibility_y_x_bits.push((image, bits.to_vec()));
            }
        }
        Some(Self::measured(
            frame,
            resolution,
            height_codes_y_x,
            visibility_y_x_bits,
        ))
    }

    /// These rows read in `frame`: carried from [`Self::frame`] by the rule
    /// every edit of a reconstruction follows
    /// ([`carry_patch_surface_rows`] with [`PatchFrameEdit::Compared`], and
    /// [`carry_visibility_row`] for each image's bits). An unmeasured surface
    /// stays unmeasured; a measured one is kept where `frame` is its own or
    /// moved by less than the keep threshold, read again from `frame` where
    /// it moved further, and left unmeasured where too little of it, or no
    /// centre, is left.
    pub fn in_frame(&self, frame: &StoredPatchFrame) -> Self {
        let mut heights = vec![0i8; self.height_codes_y_x.len()];
        let carry = carry_patch_surface_rows(
            Some(OldPatchRows {
                frame: &self.frame,
                heights: &self.height_codes_y_x,
                status: self.status,
            }),
            frame,
            PatchFrameEdit::Compared,
            &mut heights,
        );
        let visibility_y_x_bits = match carry {
            PatchSurfaceCarry::Unmeasured => Vec::new(),
            _ => {
                let bytes = self.row_bytes();
                self.visibility_y_x_bits
                    .iter()
                    .map(|(image, old)| {
                        let mut row = vec![0u8; bytes];
                        carry_visibility_row(&carry, frame, &heights, Some(old), &mut row);
                        (*image, row)
                    })
                    .collect()
            }
        };
        Self {
            frame: *frame,
            status: carry.status(),
            resolution: self.resolution,
            height_codes_y_x: heights,
            visibility_y_x_bits,
        }
    }

    /// The visibility bits of `image`: its own, else the default row of these
    /// rows (`1` at every included texel, or zero where the frame gives the
    /// point no patch surface).
    pub fn visibility_row(&self, image: u32) -> Vec<u8> {
        if self.status == PatchSurfaceStatus::Measured {
            if let Some((_, bits)) = self.visibility_y_x_bits.iter().find(|(i, _)| *i == image) {
                return bits.clone();
            }
        }
        let mut row = vec![0u8; self.row_bytes()];
        carry_visibility_row(
            &PatchSurfaceCarry::Unmeasured,
            &self.frame,
            &self.height_codes_y_x,
            None,
            &mut row,
        );
        row
    }

    /// [`Self::visibility_row`] unpacked: whether `image` sees each texel, in
    /// texel order `y · R + x`.
    pub fn visible_texels(&self, image: u32) -> Vec<bool> {
        unpack_visibility_bits(
            &self.visibility_row(image),
            self.resolution * self.resolution,
        )
    }

    /// The included texels.
    pub fn included_texels(&self) -> usize {
        self.height_codes_y_x
            .iter()
            .filter(|&&c| c != sfmtool_sfmr_format::PATCH_HEIGHT_EXCLUDED)
            .count()
    }

    /// The bytes of one visibility row.
    fn row_bytes(&self) -> usize {
        visibility_row_bytes(self.resolution).unwrap_or(0)
    }

    /// The same rows with image `image` gone and every later image one lower,
    /// as [`EditableTrack::delete_image`](super::EditableTrack::delete_image)
    /// renumbers the observations.
    pub(crate) fn without_image(&self, image: u32) -> Self {
        let mut next = self.clone();
        next.visibility_y_x_bits.retain(|(i, _)| *i != image);
        for (i, _) in &mut next.visibility_y_x_bits {
            if *i > image {
                *i -= 1;
            }
        }
        next
    }

    /// State these rows in `record`, carried into the record's patch frame:
    /// its height row and status, and each observation's bits. A record with
    /// no patch frame is left as it was.
    pub(crate) fn state_in(&self, record: &mut PointRecord) {
        let (Some(u), Some(v)) = (record.patch_u_halfvec, record.patch_v_halfvec) else {
            return;
        };
        let p = record.point.position;
        let frame = StoredPatchFrame {
            position: [p.x, p.y, p.z],
            w: record.point.w,
            u,
            v,
        };
        let rows = self.in_frame(&frame);
        let r = rows.resolution;
        record.patch_height_codes_y_x =
            ndarray::Array2::from_shape_vec((r, r), rows.height_codes_y_x.clone()).ok();
        record.patch_surface_status = Some(rows.status);
        for observation in &mut record.observations {
            observation.patch_visibility_y_x_bits =
                Some(rows.visibility_row(observation.image_index));
        }
    }
}

/// The patch frame a commit of `payload` stores: its position, its `w` from
/// [`TrackPayload::at_infinity`], and its patch's half-vectors rounded to the
/// `f32` the columns hold. `None` without a position or a patch.
pub(crate) fn stored_frame(payload: &TrackPayload) -> Option<StoredPatchFrame> {
    let position = payload.position?;
    let [u, v] = payload.patch_frame.as_ref()?.stored_halfvecs();
    Some(StoredPatchFrame {
        position: [position.x, position.y, position.z],
        w: if payload.at_infinity { 0.0 } else { 1.0 },
        u,
        v,
    })
}
