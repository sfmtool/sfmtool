// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The patch surface a reconstruction holds, and the one rule every edit
//! follows for it.
//!
//! [`PointSet::patch_surface`] is the `.sfmr` patch surface as the format crate
//! holds it ([`PatchSurfaceColumns`]): a height row and a status per point and
//! a row of visibility bits per observation, stated in each point's patch
//! frame. An edit that produces a reconstruction from another moves the rows
//! and the status with their points and observations, and decides for each
//! patch, in [`carry_patch_surface_rows`], what its rows become. An unmeasured
//! patch stays unmeasured in any frame. A measured patch is kept where its
//! frame is unchanged, where one similarity of positive scale maps every
//! frame, or where keeping it moves the surface by less than
//! [`PATCH_SURFACE_KEEP_TEXELS`]; otherwise the surface its rows describe is
//! read again from the new frame, and the patch becomes unmeasured where that
//! loses too much of it.
//! `specs/core/reconstruction/patch-surface.md` states the rule and lists the
//! edits.

use std::sync::Arc;

use ndarray::{Array2, Array3};
use rayon::prelude::*;

use sfmtool_sfmr_format::{
    point_has_patch_surface, validate_patch_surface, visibility_row_bytes, PatchSurfaceColumns,
    PatchSurfaceContext, PatchSurfaceStatus, PATCH_HEIGHT_EXCLUDED,
};

use super::PointSet;
use crate::patch::PatchCounter;
use crate::progress::{Cancelled, Progress};

mod heights;
mod march;
mod resample;
mod seen;

pub use heights::PatchSurfaceHeights;
pub use march::march_patch_surface;
pub(crate) use march::{mirrored_patch_codes, ray_box_entry, MARCH_BOX_PADDING};
pub(crate) use seen::{stored_surface_seen_texels, surface_seen_texels, texel_world};

/// The largest displacement, in texel widths of the new frame, at which a
/// patch whose frame changed keeps its rows unchanged rather than being
/// resampled. Keeping moves the surface by that displacement, while one
/// resample of a measured height field costs a fixed error from
/// interpolation and re-coding that repeated resamples accumulate; on the
/// height fields of the four checked-in ground truths, keeping is the smaller
/// error up to about this displacement.
pub const PATCH_SURFACE_KEEP_TEXELS: f64 = 0.05;

/// The share of a patch's included texels a resample must keep: a resample
/// that leaves fewer than this share of the old included count leaves the
/// patch unmeasured, since a patch that lost most of its surface describes
/// too little of it.
pub const PATCH_SURFACE_MIN_RESAMPLED_SHARE: f64 = 0.5;

/// A patch frame as a reconstruction stores it: its point's position and `w`,
/// which give the centre, and its two half-extent vectors.
///
/// Two of these are equal exactly when every stored number is; a `NaN`
/// anywhere makes a frame equal to no other.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StoredPatchFrame {
    /// The point's position: Euclidean for a finite point, a unit direction
    /// for a point at infinity.
    pub position: [f64; 3],
    /// The point's `w`: `1` finite, `0` at infinity.
    pub w: f64,
    /// `patch_u_halfvec_xyz`'s row.
    pub u: [f32; 3],
    /// `patch_v_halfvec_xyz`'s row.
    pub v: [f32; 3],
}

impl StoredPatchFrame {
    /// Whether the point has a patch surface: a stored patch whose frame
    /// gives a normal ([`point_has_patch_surface`]).
    pub fn has_patch_surface(&self) -> bool {
        point_has_patch_surface(self.u, self.v)
    }
}

/// How an edit that produces a reconstruction from another relates the new
/// patch frames to the old ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchFrameEdit {
    /// The old and new frames are in the same space, where each patch's
    /// surface stays: a measured patch keeps its rows where its frame is
    /// unchanged or moved by less than [`PATCH_SURFACE_KEEP_TEXELS`], and is
    /// resampled into its new frame otherwise.
    Compared,
    /// The old and new frames are in the same space, as for
    /// [`Self::Compared`], and the edit moved points and scaled the
    /// half-extents of each to keep the angular size its patch had, as a
    /// bundle adjustment does. The patch surface follows the rule of
    /// [`Self::Compared`]. A view-direction term is kept through the change
    /// of size, which follows the point's distance
    /// ([`carry_view_direction_term`](super::carry_view_direction_term)).
    MovedAtAngularSize,
    /// One similarity of positive scale maps every patch's centre, `u` and `v`
    /// alike, as [`SfmrReconstruction::apply_se3_transform`] does with a
    /// positive `scale`. A height is in half-extents along the frame's own
    /// normal, and such a map carries the frame's normal, its half-extent and
    /// every texel's place with it, so every patch keeps its rows.
    ///
    /// [`SfmrReconstruction::apply_se3_transform`]: super::SfmrReconstruction::apply_se3_transform
    PositiveSimilarity,
    /// One similarity of negative scale maps every patch's centre, `u` and `v`
    /// alike, as [`SfmrReconstruction::apply_se3_transform`] does with a
    /// negative `scale` `−k`: `C′ = −k·R·C + t`, `u′ = −k·R·u`, `v′ = −k·R·v`.
    /// The normal `u′ × v′ = k²·R·(u × v)` turns with `R` while every place is
    /// turned and negated, so texel `(s, t)` of the new frame is the image of
    /// texel `(s, t)` of the old one with its height negated: every included
    /// code is negated, `−128` stays, and every observation keeps its bits. A
    /// point at infinity, which the transform only turns (`d′ = R·d`,
    /// `u′ = R·u`, `v′ = R·v`), keeps its rows.
    ///
    /// [`SfmrReconstruction::apply_se3_transform`]: super::SfmrReconstruction::apply_se3_transform
    Reflection,
}

/// A patch's rows before an edit, as [`carry_patch_surface_rows`] reads them.
#[derive(Debug, Clone, Copy)]
pub struct OldPatchRows<'a> {
    /// The patch frame before the edit.
    pub frame: &'a StoredPatchFrame,
    /// Its height row, `R²` codes.
    pub heights: &'a [i8],
    /// Its status: whether the rows state a measured surface.
    pub status: PatchSurfaceStatus,
}

/// What [`carry_patch_surface_rows`] did with a patch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PatchSurfaceCarry {
    /// The old rows of a measured patch describe the new patch, and were kept.
    Keep,
    /// The patch was carried through a reflection
    /// ([`PatchFrameEdit::Reflection`]): every height negated, and every
    /// observation keeps its bits.
    Reflected,
    /// The old surface was read again from the new frame. `sources[i]` is the
    /// old texel whose visibility bits new texel `i` takes, `None` at an
    /// excluded texel.
    Resample {
        /// One entry per texel of the new row, in texel order.
        sources: Vec<Option<u32>>,
    },
    /// The patch is unmeasured after the edit: it was unmeasured, or it was
    /// measured and its surface could not be carried into the new frame. Its
    /// rows are the default rows, every texel included at height `0` and
    /// every bit of its observations `1`, or the zero rows of a point with no
    /// patch surface.
    Unmeasured,
}

impl PatchSurfaceCarry {
    /// The status the patch has after the edit: unmeasured for
    /// [`Self::Unmeasured`], measured for every other carry, which only a
    /// measured patch is given.
    pub fn status(&self) -> PatchSurfaceStatus {
        match self {
            Self::Unmeasured => PatchSurfaceStatus::Unmeasured,
            _ => PatchSurfaceStatus::Measured,
        }
    }
}

/// The height row of one patch after an edit, written into `heights` (`R²`
/// codes), and what was done to its old rows.
///
/// `old` is the patch's rows before the edit, at the same resolution, or
/// `None` where the edit cannot say which old patch the new one is (a new
/// point, or a resolution that changed). Where the old patch is measured, the
/// new patch has a patch surface, the old one had one, and both are finite or
/// both at infinity:
///
/// - for [`PatchFrameEdit::Reflection`] a finite patch's codes are negated
///   ([`PatchSurfaceCarry::Reflected`]) and a patch at infinity keeps them;
/// - the rows are kept where the frames are equal, where `edit` is
///   [`PatchFrameEdit::PositiveSimilarity`], or, for
///   [`PatchFrameEdit::Compared`] and [`PatchFrameEdit::MovedAtAngularSize`],
///   where the old codes read in the new frame
///   put every included texel less than [`PATCH_SURFACE_KEEP_TEXELS`] new
///   texel widths from its old place;
/// - otherwise, for [`PatchFrameEdit::Compared`] and
///   [`PatchFrameEdit::MovedAtAngularSize`], the surface the old rows
///   describe in space is read again from the new frame along its normal
///   (directions onto the old patch's tangent plane at infinity), a texel the
///   old surface does not cover excluded and the heights measured from the
///   new centre, whatever the old codes hold. The result is kept unless it
///   has fewer than [`PATCH_SURFACE_MIN_RESAMPLED_SHARE`] of the old included
///   texels or no included centre texel.
///
/// Each of those leaves the patch measured. Every other patch, an unmeasured
/// one among them, is unmeasured after the edit
/// ([`PatchSurfaceCarry::Unmeasured`]): every code `0`, which is every texel
/// included at height `0` for a point with a patch surface and the zero row
/// for a point with none.
///
/// This and [`carry_visibility_row`] are the one place that decides what an
/// edit does to a patch's surface; every edit that produces a reconstruction
/// from another reaches them through [`PointSet::carry_patch_surface`].
///
/// ```
/// use sfmtool_core::reconstruction::{
///     carry_patch_surface_rows, OldPatchRows, PatchFrameEdit, PatchSurfaceCarry,
///     StoredPatchFrame,
/// };
/// use sfmtool_sfmr_format::PatchSurfaceStatus;
/// let old = StoredPatchFrame {
///     position: [0.0, 0.0, 5.0],
///     w: 1.0,
///     u: [0.1, 0.0, 0.0],
///     v: [0.0, 0.1, 0.0],
/// };
/// let rows = [-128i8, 3, 5, 0];
/// let rows_of = |frame| OldPatchRows { frame, heights: &rows, status: PatchSurfaceStatus::Measured };
/// let mut heights = [0i8; 4];
/// // A move of a thousandth of a texel along `u` keeps the rows.
/// let nudged = StoredPatchFrame { position: [0.0001, 0.0, 5.0], ..old };
/// let carry = carry_patch_surface_rows(Some(rows_of(&old)), &nudged, PatchFrameEdit::Compared, &mut heights);
/// assert_eq!((carry, heights), (PatchSurfaceCarry::Keep, rows));
/// // A move off the patch's square leaves none of its surface: unmeasured.
/// let moved = StoredPatchFrame { position: [1.0, 0.0, 5.0], ..old };
/// let carry = carry_patch_surface_rows(Some(rows_of(&old)), &moved, PatchFrameEdit::Compared, &mut heights);
/// assert_eq!((carry, heights), (PatchSurfaceCarry::Unmeasured, [0; 4]));
/// ```
pub fn carry_patch_surface_rows(
    old: Option<OldPatchRows<'_>>,
    new: &StoredPatchFrame,
    edit: PatchFrameEdit,
    heights: &mut [i8],
) -> PatchSurfaceCarry {
    let comparable = old.filter(|old| {
        old.status == PatchSurfaceStatus::Measured
            && old.heights.len() == heights.len()
            && new.has_patch_surface()
            && old.frame.has_patch_surface()
            && (old.frame.w == 0.0) == (new.w == 0.0)
    });
    let Some(old) = comparable else {
        heights.fill(0);
        return PatchSurfaceCarry::Unmeasured;
    };
    let (frame, row) = (old.frame, old.heights);
    if edit == PatchFrameEdit::Reflection {
        if new.w == 0.0 {
            heights.copy_from_slice(row);
            return PatchSurfaceCarry::Keep;
        }
        for (code, &c) in heights.iter_mut().zip(row) {
            *code = if c == PATCH_HEIGHT_EXCLUDED { c } else { -c };
        }
        return PatchSurfaceCarry::Reflected;
    }
    if edit == PatchFrameEdit::PositiveSimilarity || frame == new {
        heights.copy_from_slice(row);
        return PatchSurfaceCarry::Keep;
    }
    if let Some(carry) = keep_or_resample(frame, row, new, heights) {
        return carry;
    }
    heights.fill(0);
    PatchSurfaceCarry::Unmeasured
}

/// [`carry_patch_surface_rows`] for a measured patch whose frame changed in
/// the same space: `Keep` or `Resample` with `heights` written, or `None`
/// where the patch becomes unmeasured.
fn keep_or_resample(
    old: &StoredPatchFrame,
    row: &[i8],
    new: &StoredPatchFrame,
    heights: &mut [i8],
) -> Option<PatchSurfaceCarry> {
    let r = row.len().isqrt();
    if r * r != row.len() || r == 0 {
        return None;
    }
    let (old_frame, new_frame) = (resample::Frame::new(old)?, resample::Frame::new(new)?);
    let displacement = resample::keep_displacement(&old_frame, &new_frame, row, r, new.w != 0.0);
    if displacement < PATCH_SURFACE_KEEP_TEXELS {
        heights.copy_from_slice(row);
        return Some(PatchSurfaceCarry::Keep);
    }
    let mut readings = vec![None; row.len()];
    if new.w == 0.0 {
        resample::resample_at_infinity(&old_frame, row, &new_frame, r, &mut readings);
    } else {
        resample::resample_finite(&old_frame, row, &new_frame, r, &mut readings);
    }
    let mut sources = vec![None; row.len()];
    if !resample::encode_readings(&readings, r, heights, &mut sources) {
        return None;
    }
    let old_included = row.iter().filter(|&&c| c != PATCH_HEIGHT_EXCLUDED).count();
    let new_included = sources.iter().filter(|s| s.is_some()).count();
    if (new_included as f64) < PATCH_SURFACE_MIN_RESAMPLED_SHARE * old_included as f64 {
        return None;
    }
    Some(PatchSurfaceCarry::Resample { sources })
}

/// The visibility row of one observation of a patch after an edit, written
/// into `row` (`⌈R² / 8⌉` bytes). Where the observation is one the patch had
/// (`old_row`): its old row where the patch was kept, and where it was
/// resampled, at each included texel the old bit of the texel its height was
/// read from ([`PatchSurfaceCarry::Resample`]) and `0` at every excluded one.
/// Otherwise the default row: `1` at every included texel of `heights`, the
/// patch's new height row, for a point with a patch surface (every texel, for
/// an unmeasured patch), and the zero row for an observation of a point with
/// none.
///
/// The observation half of [`carry_patch_surface_rows`]: `carry` is what that
/// returned for the observation's patch.
pub fn carry_visibility_row(
    carry: &PatchSurfaceCarry,
    new: &StoredPatchFrame,
    heights: &[i8],
    old_row: Option<&[u8]>,
    row: &mut [u8],
) {
    match (carry, old_row) {
        (PatchSurfaceCarry::Keep | PatchSurfaceCarry::Reflected, Some(old))
            if old.len() == row.len() =>
        {
            row.copy_from_slice(old);
        }
        (PatchSurfaceCarry::Resample { sources }, Some(old)) if old.len() == row.len() => {
            row.fill(0);
            for (i, source) in sources.iter().enumerate() {
                let Some(j) = source.map(|j| j as usize) else {
                    continue;
                };
                if i / 8 < row.len() && old.get(j / 8).is_some_and(|b| b >> (j % 8) & 1 == 1) {
                    row[i / 8] |= 1 << (i % 8);
                }
            }
        }
        _ => {
            row.fill(0);
            if new.has_patch_surface() {
                for (i, &code) in heights.iter().enumerate() {
                    if code != PATCH_HEIGHT_EXCLUDED && i / 8 < row.len() {
                        row[i / 8] |= 1 << (i % 8);
                    }
                }
            }
        }
    }
}

impl PointSet {
    /// The patch surface, or `None` where the reconstruction holds none.
    pub fn patch_surface(&self) -> Option<&PatchSurfaceColumns> {
        self.patch_surface.as_deref()
    }

    /// Whether point `p`'s patch surface is measured: the reconstruction
    /// holds a patch surface and `p`'s status there is
    /// [`PatchSurfaceStatus::Measured`]. `false` without a patch surface or
    /// where `p` is past it.
    pub fn patch_surface_is_measured(&self, p: usize) -> bool {
        self.patch_surface()
            .is_some_and(|columns| columns.status_of(p) == Some(PatchSurfaceStatus::Measured))
    }

    /// Point `p`'s patch frame as stored, or `None` without the patch frame
    /// columns or where `p` is past them.
    pub fn stored_patch_frame(&self, p: usize) -> Option<StoredPatchFrame> {
        let (u, v) = (
            self.patch_u_halfvec_xyz.as_ref()?,
            self.patch_v_halfvec_xyz.as_ref()?,
        );
        let point = self.points.get(p)?;
        if p >= u.nrows() || p >= v.nrows() || u.ncols() < 3 || v.ncols() < 3 {
            return None;
        }
        Some(StoredPatchFrame {
            position: [point.position.x, point.position.y, point.position.z],
            w: point.w,
            u: [u[[p, 0]], u[[p, 1]], u[[p, 2]]],
            v: [v[[p, 0]], v[[p, 1]], v[[p, 2]]],
        })
    }

    /// The `R` a render of this set's patch bitmaps uses where its caller
    /// names none: the patch surface's resolution where the set holds a patch
    /// surface, since a bitmap shares the height field's texel grid, and the
    /// render's own default (`KeypointSubpixelParams::default().resolution`,
    /// 24) otherwise. The display render, `PatchCloud.render_bitmaps` and
    /// `PatchCloud.refine_keypoints` all read it, so a render that names no
    /// resolution keeps the surface.
    pub fn default_bitmap_resolution(&self) -> u32 {
        self.patch_surface()
            .and_then(|s| u32::try_from(s.resolution).ok())
            .unwrap_or_else(|| {
                crate::patch::keypoint_subpixel::KeypointSubpixelParams::default().resolution
            })
    }

    /// The `R` of the patch bitmaps a save writes, or `None` where there are
    /// none or the column is rendered for display
    /// ([`Self::patch_bitmaps_for_display`]), which no save writes.
    pub fn saved_patch_bitmap_resolution(&self) -> Option<usize> {
        self.patch_bitmaps_y_x_rgba
            .as_ref()
            .filter(|_| !self.patch_bitmaps_for_display)
            .map(|b| b.shape()[1])
    }

    /// Give this set, which an edit built from `old`, the patch surface the
    /// edit leaves: `old`'s rows and statuses moved with their points and
    /// observations, and each patch kept, resampled or left unmeasured by
    /// [`carry_patch_surface_rows`]. The points' view-direction terms, which
    /// are stated in the same frames, go with them by the same `point_rows`
    /// and `edit` ([`Self::carry_view_direction_terms`]), and so do the
    /// patches' parents by the same `point_rows`
    /// ([`Self::carry_patch_parents`]), whether or not `old` holds a surface.
    ///
    /// `point_rows[q]` is the point of `old` that new point `q` is, `None` for
    /// a point the edit cannot trace to one, and `observation_rows[k]` the
    /// observation row of `old` that new observation `k` is, `None` for a new
    /// observation. An observation counts as its point's old one only where
    /// `old` gives it to the old point the new point is. Call this once the
    /// set's points, frames, tracks and bitmaps are final.
    ///
    /// Where `old` holds no surface, or this set has no patch frame, the set
    /// holds none. Where this set's saved bitmaps
    /// ([`Self::saved_patch_bitmap_resolution`]) are at another resolution than
    /// `old`'s surface, every patch is unmeasured at the bitmaps' resolution,
    /// since the field and the bitmap share one texel grid. Where every point
    /// and observation is the old one in its old place and every patch is
    /// kept, the set shares `old`'s columns.
    ///
    /// The patches are carried in parallel, and `progress` counts them. A
    /// resample costs a few dozen microseconds a patch, so a pass over a
    /// reconstruction of a million moved points runs for seconds; a cancelled
    /// `progress` stops the pass, which returns [`Cancelled`] and leaves the
    /// set with no surface.
    pub fn carry_patch_surface(
        &mut self,
        old: &PointSet,
        point_rows: &[Option<usize>],
        observation_rows: &[Option<usize>],
        edit: PatchFrameEdit,
        progress: &Progress<'_>,
    ) -> Result<(), Cancelled> {
        self.carry_view_direction_terms(old, point_rows, edit);
        self.carry_patch_parents(old, point_rows);
        self.patch_surface = None;
        let Some(old_surface) = old.patch_surface.as_ref() else {
            return Ok(());
        };
        let n = self.points.len();
        let m = self.tracks.len();
        let frames: Option<Vec<StoredPatchFrame>> =
            (0..n).map(|q| self.stored_patch_frame(q)).collect();
        let Some(frames) = frames else {
            return Ok(());
        };
        let old_r = old_surface.resolution;
        let r = self.saved_patch_bitmap_resolution().unwrap_or(old_r);
        let (Some(texels), Some(row_bytes)) = (r.checked_mul(r), visibility_row_bytes(r)) else {
            return Ok(());
        };
        let same_resolution = r == old_r;
        let old_heights = old_surface.height_codes_y_x.as_standard_layout();
        let old_heights = old_heights.as_slice().expect("standard layout");
        let old_bits = old_surface.visibility_y_x_bits.as_standard_layout();
        let old_bits = old_bits.as_slice().expect("standard layout");
        let old_status = |p: usize| {
            old_surface
                .status_of(p)
                .unwrap_or(PatchSurfaceStatus::Unmeasured)
        };
        let old_n = old_heights.len() / texels.max(1);
        let old_m = old_bits.len() / row_bytes.max(1);
        let point_row = |q: usize| point_rows.get(q).copied().flatten().filter(|&p| p < old_n);

        let mut heights = vec![0i8; n * texels];
        let counter = PatchCounter::new(n, "patches", progress);
        let carries: Option<Vec<PatchSurfaceCarry>> = heights
            .par_chunks_mut(texels.max(1))
            .zip(frames.par_iter())
            .enumerate()
            .map(|(q, (heights, frame))| {
                if progress.is_cancelled() {
                    return None;
                }
                let old_patch = point_row(q).filter(|_| same_resolution).and_then(|p| {
                    let row = &old_heights[p * texels..(p + 1) * texels];
                    old.stored_patch_frame(p).map(|f| (f, row, old_status(p)))
                });
                let carry = carry_patch_surface_rows(
                    old_patch
                        .as_ref()
                        .map(|(frame, heights, status)| OldPatchRows {
                            frame,
                            heights,
                            status: *status,
                        }),
                    frame,
                    edit,
                    heights,
                );
                counter.finished();
                Some(carry)
            })
            .collect();
        let carries = carries.ok_or(Cancelled)?;

        let mut bits = vec![0u8; m * row_bytes];
        let tracks = &self.tracks;
        bits.par_chunks_mut(row_bytes.max(1))
            .enumerate()
            .for_each(|(k, row)| {
                let q = tracks[k].point_index as usize;
                let Some(frame) = frames.get(q) else {
                    return;
                };
                let old_row = observation_rows
                    .get(k)
                    .copied()
                    .flatten()
                    .filter(|_| same_resolution)
                    .filter(|&j| {
                        j < old_m
                            && old.tracks.get(j).map(|t| t.point_index as usize) == point_row(q)
                    })
                    .map(|j| &old_bits[j * row_bytes..(j + 1) * row_bytes]);
                carry_visibility_row(
                    &carries[q],
                    frame,
                    &heights[q * texels..(q + 1) * texels],
                    old_row,
                    row,
                );
            });
        let status: Vec<u8> = carries.iter().map(|c| c.status().code()).collect();
        if same_resolution
            && heights == old_heights
            && bits == old_bits
            && old_surface.status.as_slice() == Some(&status[..])
        {
            self.patch_surface = Some(Arc::clone(old_surface));
            return Ok(());
        }
        self.patch_surface = Some(Arc::new(PatchSurfaceColumns {
            resolution: r,
            height_codes_y_x: Array3::from_shape_vec((n, r, r), heights)
                .expect("one row of R² codes per point"),
            visibility_y_x_bits: Array2::from_shape_vec((m, row_bytes), bits)
                .expect("one row of visibility bytes per observation"),
            status: status.into(),
        }));
        Ok(())
    }

    /// [`Self::carry_patch_surface`] for an edit that keeps every point and
    /// observation of `old` in its place, appending any new ones after them:
    /// point `q` is old point `q` and observation `k` old observation `k`
    /// wherever `old` has them.
    pub fn carry_patch_surface_in_place(
        &mut self,
        old: &PointSet,
        edit: PatchFrameEdit,
        progress: &Progress<'_>,
    ) -> Result<(), Cancelled> {
        let point_rows: Vec<Option<usize>> = (0..self.points.len())
            .map(|q| (q < old.points.len()).then_some(q))
            .collect();
        let observation_rows: Vec<Option<usize>> = (0..self.tracks.len())
            .map(|k| (k < old.tracks.len()).then_some(k))
            .collect();
        self.carry_patch_surface(old, &point_rows, &observation_rows, edit, progress)
    }

    /// Make every patch unmeasured at the resolution of the bitmaps a save
    /// writes ([`Self::saved_patch_bitmap_resolution`]), where that differs
    /// from the surface's: the field and the bitmap share one texel grid, and
    /// a grid of another size says nothing about the old field's texels. For
    /// a writer that replaces the bitmap column. Nothing changes where the
    /// resolutions agree, where there are no saved bitmaps, or where the set
    /// holds no surface.
    pub fn make_patch_surface_unmeasured_at_bitmap_resolution(&mut self) {
        let (Some(surface), Some(r)) = (
            self.patch_surface.as_deref(),
            self.saved_patch_bitmap_resolution(),
        ) else {
            return;
        };
        if surface.resolution == r {
            return;
        }
        let has_patch: Option<Vec<bool>> = (0..self.points.len())
            .map(|p| self.stored_patch_frame(p).map(|f| f.has_patch_surface()))
            .collect();
        let point_indexes: Vec<u32> = self.tracks.iter().map(|t| t.point_index).collect();
        self.patch_surface = has_patch
            .and_then(|has_patch| PatchSurfaceColumns::default_rows(r, &has_patch, &point_indexes))
            .map(Arc::new);
    }

    /// Check the patch surface against the rules of the format
    /// ([`validate_patch_surface`]) and this set's columns: its shape, the
    /// patch frame it requires, the bitmaps' resolution, and every rule on its
    /// rows. `Ok` where the set holds none.
    pub fn validate_patch_surface(&self) -> Result<(), String> {
        let Some(surface) = self.patch_surface.as_deref() else {
            return Ok(());
        };
        let (Some(u), Some(v)) = (&self.patch_u_halfvec_xyz, &self.patch_v_halfvec_xyz) else {
            return Err("the patch surface requires the patch frame".to_string());
        };
        let w: Vec<f64> = self.points.iter().map(|p| p.w).collect();
        let u = u.as_standard_layout();
        let v = v.as_standard_layout();
        let point_indexes: Vec<u32> = self.tracks.iter().map(|t| t.point_index).collect();
        validate_patch_surface(
            surface,
            &PatchSurfaceContext {
                w: &w,
                frame: u.as_slice().zip(v.as_slice()),
                point_indexes: &point_indexes,
                bitmap_resolution: self.saved_patch_bitmap_resolution(),
            },
        )
    }
}

/// What the tests of every edit build a patch surface with and check it by.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::reconstruction::SfmrReconstruction;

    /// Give `recon` patch frames where it has none (point 2, where there is
    /// one, with no patch) and a patch surface at resolution `r`. Every point
    /// with a patch surface is measured, except the last point of two or more,
    /// which is unmeasured with the default rows. Each measured
    /// patch excludes some texels and holds heights other than `0` (only `0`
    /// at infinity), and each of its observations has bits `0` at some
    /// included texels. Every value is set by hand from the point and
    /// observation index, so a row that moved to another point or
    /// observation, or was left unmeasured, reads differently. `r` is at
    /// least 2.
    pub(crate) fn with_test_patch_surface(recon: &mut SfmrReconstruction, r: usize) {
        let set = &mut recon.point_set;
        let n = set.points.len();
        if set.patch_u_halfvec_xyz.is_none() {
            set.patch_u_halfvec_xyz = Some(Array2::from_shape_fn((n, 3), |(p, c)| {
                if p == 2 {
                    0.0
                } else {
                    [0.05 + 0.001 * p as f32, 0.0, 0.0][c]
                }
            }));
            set.patch_v_halfvec_xyz = Some(Array2::from_shape_fn((n, 3), |(p, c)| {
                if p == 2 {
                    0.0
                } else {
                    [0.0, 0.05, 0.002][c]
                }
            }));
            set.reference_observations
                .get_or_insert_with(|| vec![sfmtool_sfmr_format::NO_REFERENCE_OBSERVATION; n]);
        }
        let texels = r * r;
        let row_bytes = visibility_row_bytes(r).expect("a small resolution");
        let centre: Vec<usize> = sfmtool_sfmr_format::centre_texels(r)
            .into_iter()
            .map(|(y, x)| y * r + x)
            .collect();
        let mut heights = vec![0i8; n * texels];
        let mut status = vec![PatchSurfaceStatus::Unmeasured.code(); n];
        for p in 0..n {
            let frame = set.stored_patch_frame(p).expect("the frame was just given");
            if !frame.has_patch_surface() || (n > 1 && p + 1 == n) {
                continue;
            }
            status[p] = PatchSurfaceStatus::Measured.code();
            for i in 0..texels {
                heights[p * texels + i] = if i % 4 == p % 4 && !centre.contains(&i) {
                    PATCH_HEIGHT_EXCLUDED
                } else if frame.w == 0.0 {
                    0
                } else {
                    ((p * 7 + i * 3) % 41) as i8 - 20
                };
            }
        }
        let mut bits = vec![0u8; set.tracks.len() * row_bytes];
        for (j, t) in set.tracks.iter().enumerate() {
            let p = t.point_index as usize;
            let measured = status[p] == PatchSurfaceStatus::Measured.code();
            for i in 0..texels {
                if heights[p * texels + i] != PATCH_HEIGHT_EXCLUDED
                    && set
                        .stored_patch_frame(p)
                        .is_some_and(|f| f.has_patch_surface())
                    && (!measured || (i + j) % 3 != 0)
                {
                    bits[j * row_bytes + i / 8] |= 1 << (i % 8);
                }
            }
        }
        set.patch_surface = Some(Arc::new(PatchSurfaceColumns {
            resolution: r,
            height_codes_y_x: Array3::from_shape_vec((n, r, r), heights).unwrap(),
            visibility_y_x_bits: Array2::from_shape_vec((set.tracks.len(), row_bytes), bits)
                .unwrap(),
            status: status.into(),
        }));
        set.validate_patch_surface()
            .expect("the test surface keeps the format's rules");
    }

    /// Point `p`'s status.
    pub(crate) fn surface_status(set: &PointSet, p: usize) -> PatchSurfaceStatus {
        set.patch_surface()
            .expect("a patch surface")
            .status_of(p)
            .expect("a status the format defines")
    }

    /// Point `p`'s height row and the bits of each of its observations, in
    /// track order.
    pub(crate) fn surface_rows(set: &PointSet, p: usize) -> (Vec<i8>, Vec<Vec<u8>>) {
        let s = set.patch_surface().expect("a patch surface");
        let heights = s
            .height_codes_y_x
            .index_axis(ndarray::Axis(0), p)
            .iter()
            .copied()
            .collect();
        let bits = (set.observation_offsets[p]..set.observation_offsets[p + 1])
            .map(|k| s.visibility_y_x_bits.row(k).to_vec())
            .collect();
        (heights, bits)
    }

    /// The rows of point `p` of `set` as an unmeasured point holds them, for
    /// its frame and its observation count: the default rows, or zero rows
    /// for a point with no patch surface.
    pub(crate) fn default_rows(set: &PointSet, p: usize) -> (Vec<i8>, Vec<Vec<u8>>) {
        let r = set.patch_surface().expect("a patch surface").resolution;
        let heights = vec![0i8; r * r];
        let frame = set.stored_patch_frame(p).expect("a frame");
        let row = if frame.has_patch_surface() {
            sfmtool_sfmr_format::default_visibility_row(&heights)
        } else {
            vec![0; visibility_row_bytes(r).unwrap()]
        };
        let count = set.observation_offsets[p + 1] - set.observation_offsets[p];
        (heights, vec![row; count])
    }

    /// How [`assert_carried_in_place`] found an edit's patches with a patch
    /// surface: `unchanged` with the same frame, and of the rest how many
    /// measured patches were kept, reflected, resampled and made unmeasured,
    /// and how many unmeasured patches stayed unmeasured.
    #[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
    pub(crate) struct CarryCounts {
        pub(crate) unchanged: usize,
        pub(crate) kept: usize,
        pub(crate) reflected: usize,
        pub(crate) resampled: usize,
        pub(crate) made_unmeasured: usize,
        pub(crate) stayed_unmeasured: usize,
    }

    /// For an edit that keeps every point and observation in its place: each
    /// point whose patch frame is unchanged (or every point, for `edit`
    /// [`PatchFrameEdit::PositiveSimilarity`]) holds exactly its old rows and
    /// status, and every other the rows and status
    /// [`carry_patch_surface_rows`] and [`carry_visibility_row`] give from its
    /// old frame, rows and status: its old rows where they were kept, the
    /// default rows where it is unmeasured; the surface keeps the format's
    /// rules. Returns what was done to the patches.
    pub(crate) fn assert_carried_in_place(
        before: &PointSet,
        after: &PointSet,
        edit: PatchFrameEdit,
    ) -> CarryCounts {
        after
            .validate_patch_surface()
            .expect("the surface keeps the format's rules");
        assert_eq!(after.points.len(), before.points.len(), "points in place");
        assert_eq!(
            after.tracks.len(),
            before.tracks.len(),
            "observations in place"
        );
        let mut counts = CarryCounts::default();
        for p in 0..before.points.len() {
            let old = before.stored_patch_frame(p).unwrap();
            let new = after.stored_patch_frame(p).unwrap();
            let (old_heights, old_bits) = surface_rows(before, p);
            let old_status = surface_status(before, p);
            let actual = surface_rows(after, p);
            let actual_status = surface_status(after, p);
            if edit == PatchFrameEdit::PositiveSimilarity
                || (old == new && edit != PatchFrameEdit::Reflection)
            {
                assert_eq!(actual, (old_heights, old_bits), "point {p}: unchanged");
                assert_eq!(actual_status, old_status, "point {p}: unchanged");
                if new.has_patch_surface() {
                    counts.unchanged += 1;
                }
                continue;
            }
            let mut heights = vec![0i8; old_heights.len()];
            let carry = carry_patch_surface_rows(
                Some(OldPatchRows {
                    frame: &old,
                    heights: &old_heights,
                    status: old_status,
                }),
                &new,
                edit,
                &mut heights,
            );
            let bits: Vec<Vec<u8>> = old_bits
                .iter()
                .map(|old_row| {
                    let mut row = vec![0u8; old_row.len()];
                    carry_visibility_row(&carry, &new, &heights, Some(old_row), &mut row);
                    row
                })
                .collect();
            let expected = match carry {
                PatchSurfaceCarry::Keep => (old_heights, old_bits),
                PatchSurfaceCarry::Reflected => (heights, old_bits),
                PatchSurfaceCarry::Unmeasured => default_rows(after, p),
                PatchSurfaceCarry::Resample { .. } => (heights, bits),
            };
            assert_eq!(actual, expected, "point {p}: {carry:?}");
            assert_eq!(actual_status, carry.status(), "point {p}: {carry:?}");
            if old_status == PatchSurfaceStatus::Unmeasured {
                assert_eq!(carry, PatchSurfaceCarry::Unmeasured, "point {p}");
            }
            if new.has_patch_surface() {
                match carry {
                    PatchSurfaceCarry::Keep => counts.kept += 1,
                    PatchSurfaceCarry::Reflected => counts.reflected += 1,
                    PatchSurfaceCarry::Resample { .. } => counts.resampled += 1,
                    PatchSurfaceCarry::Unmeasured if old_status == PatchSurfaceStatus::Measured => {
                        counts.made_unmeasured += 1
                    }
                    PatchSurfaceCarry::Unmeasured => counts.stayed_unmeasured += 1,
                }
            }
        }
        counts
    }
}

#[cfg(test)]
mod tests;
