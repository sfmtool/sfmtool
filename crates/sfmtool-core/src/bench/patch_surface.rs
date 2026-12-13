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
//! ([`carry_patch_surface_rows`], [`carry_visibility_row`]). Where those rows
//! are measured, the bench renders and reads the track's tiles through them
//! (`RenderSurface`), so the bitmap and the readings a commit writes are those
//! of the surface it writes.

use nalgebra::Point3;
use sfmtool_sfmr_format::{unpack_visibility_bits, visibility_row_bytes, PatchSurfaceStatus};

use crate::patch::cloud::OrientedPatch;
use crate::patch::stored_bitmap::BitmapSurface;
use crate::reconstruction::edited::{PointRecord, PointView};
use crate::reconstruction::{
    carry_patch_surface_rows, carry_visibility_row, OldPatchRows, PatchFrameEdit,
    PatchSurfaceCarry, PatchSurfaceHeights, StoredPatchFrame,
};

use super::track::{EditableTrack, TrackPayload};
use crate::SfmrReconstruction;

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

    /// These rows after the reconstruction's images are put in another order,
    /// `new_indexes[i]` being the index image `i` takes: each image's bits
    /// follow it, kept in ascending order. An image past `new_indexes` keeps
    /// its index.
    pub(crate) fn renumber_images(&self, new_indexes: &[u32]) -> Self {
        let mut next = self.clone();
        for (i, _) in &mut next.visibility_y_x_bits {
            *i = new_indexes.get(*i as usize).copied().unwrap_or(*i);
        }
        next.visibility_y_x_bits.sort_by_key(|(image, _)| *image);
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
    Some(stored_frame_of(
        position,
        payload.at_infinity,
        payload.patch_frame.as_ref()?,
    ))
}

/// The patch frame a commit stores for a track at `position` (a bearing where
/// `at_infinity`) on `patch`, as [`stored_frame`] reads it from a payload.
pub(super) fn stored_frame_of(
    position: Point3<f64>,
    at_infinity: bool,
    patch: &OrientedPatch,
) -> StoredPatchFrame {
    let [u, v] = patch.stored_halfvecs();
    StoredPatchFrame {
        position: [position.x, position.y, position.z],
        w: if at_infinity { 0.0 } else { 1.0 },
        u,
        v,
    }
}

/// The measured surface the bench renders a track's tiles through: the rows
/// a commit writes for the track, carried into the frame the tiles are
/// rendered in ([`TrackPatchSurface::in_frame`]), with their height field
/// decoded.
///
/// A track has one only where it carries a patch surface, the reconstruction
/// it is read against holds patch surfaces at the resolution the tiles are
/// rendered at, and the rows carried into that frame are measured: exactly
/// where a commit writes the track as a measured point whose bitmap and
/// readings the format defines as those of its surface's render
/// (`specs/formats/sfmr-file-format.md` § "A measured point"). Elsewhere the
/// tiles are the flat square's, as for an unmeasured point.
///
/// The bench's evaluation and fit render through it, and SfM Explorer's
/// Track View draws each row's tile through the same one, so the picture a
/// row shows follows the surface its readings were taken on.
///
/// ```no_run
/// # use sfmtool_core::bench::{EditableTrack, RenderSurface};
/// # use sfmtool_core::SfmrReconstruction;
/// # fn run(track: &EditableTrack, recon: &SfmrReconstruction) {
/// // At the reconstruction's patch resolution, 24 here.
/// match RenderSurface::of_track(track, recon, 24) {
///     Some(surface) => println!("image 3 follows {:?}", surface.of_image(3).heights),
///     None => println!("every tile is the flat square's"),
/// }
/// # }
/// ```
#[derive(Debug, Clone)]
pub struct RenderSurface {
    /// The carried rows' height field.
    heights: PatchSurfaceHeights,
    /// The carried rows, for each image's visibility bits.
    rows: TrackPatchSurface,
}

impl RenderSurface {
    /// The surface `track`'s tiles are rendered through in its own patch
    /// frame, as a commit stores it (`stored_frame`), at `resolution`
    /// texels a side over `recon` (an edited reconstruction's base); `None`
    /// where they are the flat square's.
    pub fn of_track(
        track: &EditableTrack,
        recon: &SfmrReconstruction,
        resolution: usize,
    ) -> Option<Self> {
        let payload = track.track()?;
        Self::in_frame(payload, stored_frame(payload)?, recon, resolution)
    }

    /// The surface the tiles of `payload`'s track are rendered through in
    /// `frame`, a patch frame a commit stores; `None` where they are the flat
    /// square's. A fit passes the frame it placed the patch in before the
    /// payload holds it.
    pub(super) fn in_frame(
        payload: &TrackPayload,
        frame: StoredPatchFrame,
        recon: &SfmrReconstruction,
        resolution: usize,
    ) -> Option<Self> {
        let held = recon.point_set.patch_surface()?.resolution;
        let rows = payload
            .patch_surface
            .as_deref()
            .filter(|rows| rows.resolution == resolution && held == resolution)?;
        if rows.status != PatchSurfaceStatus::Measured {
            return None;
        }
        let rows = rows.in_frame(&frame);
        if rows.status != PatchSurfaceStatus::Measured {
            return None;
        }
        let heights = PatchSurfaceHeights::from_codes(&rows.height_codes_y_x, resolution)?;
        Some(Self { heights, rows })
    }

    /// The carried rows' height field, which every image's tile follows
    /// ([`Self::of_image`]); a caller that culls views before a geometry
    /// search passes it to
    /// [`view_could_see_patch`](crate::patch::view_selection::view_could_see_patch).
    pub fn heights(&self) -> &PatchSurfaceHeights {
        &self.heights
    }

    /// What `image`'s tile follows: the height field and the image's
    /// visibility bits ([`TrackPatchSurface::visible_texels`]). A field
    /// included everywhere at height `0` that the image sees whole renders
    /// the flat render, and is still the measured surface, as
    /// [`BitmapSurface::of_observation`] says.
    pub fn of_image(&self, image: u32) -> BitmapSurface {
        BitmapSurface {
            heights: self.heights.clone(),
            visible: self.rows.visible_texels(image),
        }
    }
}

/// [`RenderSurface::of_image`] of `surface`, or `None` without one: the
/// surface `image`'s tile is rendered through.
pub(super) fn tile_surface(surface: Option<&RenderSurface>, image: u32) -> Option<BitmapSurface> {
    surface.map(|surface| surface.of_image(image))
}
