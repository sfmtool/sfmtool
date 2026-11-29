// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The patch surface a reconstruction holds, and the one rule every edit
//! follows for it.
//!
//! [`PointSet::patch_surface`] is the `.sfmr` pair as the format crate holds
//! it ([`PatchSurfaceColumns`]): a height row per point and a row of visibility
//! bits per observation, stated in each point's patch frame. An edit that
//! produces a reconstruction from another moves the rows with their points and
//! observations, and decides for each patch, in
//! [`carry_patch_surface_rows`], whether the rows still describe the patch:
//! they do where its frame is unchanged, or where one similarity of positive
//! scale maps every frame; otherwise the patch is reset to the default
//! surface. `specs/core/reconstruction/patch-surface.md` states the rule and
//! lists the edits.

use std::sync::Arc;

use ndarray::{Array2, Array3};

use sfmtool_sfmr_format::{
    point_has_patch_surface, validate_patch_surface, visibility_row_bytes, PatchSurfaceColumns,
    PatchSurfaceContext, PATCH_HEIGHT_EXCLUDED,
};

use super::PointSet;

/// A patch frame as a reconstruction stores it: its point's position and `w`,
/// which give the centre, and its two half-extent vectors.
///
/// Two of these are equal exactly when every stored number is; a `NaN`
/// anywhere makes a frame equal to no other, which resets its patch.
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
    /// Each patch's new frame is compared with its old one, and the patch
    /// keeps its rows only where the two are the same.
    Compared,
    /// One similarity of positive scale maps every patch's centre, `u` and `v`
    /// alike, as [`SfmrReconstruction::apply_se3_transform`] does with a
    /// positive `scale`. A height is in half-extents along the frame's own
    /// normal, and such a map carries the frame's normal, its half-extent and
    /// every texel's place with it, so every patch keeps its rows.
    ///
    /// [`SfmrReconstruction::apply_se3_transform`]: super::SfmrReconstruction::apply_se3_transform
    PositiveSimilarity,
}

/// What [`carry_patch_surface_rows`] did with a patch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchSurfaceCarry {
    /// The old rows describe the new patch, and were kept.
    Keep,
    /// The patch was reset to the default surface: every texel included at
    /// height `0` and every bit of its observations `1`, or the zero rows of a
    /// point with no patch surface.
    Reset,
}

/// The height row of one patch after an edit, written into `heights` (`R²`
/// codes), and whether its old rows were kept.
///
/// `old` is the patch's frame and height row before the edit, at the same
/// resolution, or `None` where the edit cannot say which old patch the new one
/// is (a new point, or a resolution that changed). The old rows are kept when
/// the new patch has a patch surface, the old one had one, both are finite or
/// both at infinity, and `edit` is [`PatchFrameEdit::PositiveSimilarity`] or
/// the two frames are equal. Otherwise the patch is reset: every code `0`,
/// which is every texel included at height `0` for a point with a patch
/// surface and the zero row for a point with none.
///
/// This and [`carry_visibility_row`] are the one place that decides what an
/// edit does to a patch's surface; every edit that produces a reconstruction
/// from another reaches them through [`PointSet::carry_patch_surface`].
///
/// ```
/// use sfmtool_core::reconstruction::{
///     carry_patch_surface_rows, PatchFrameEdit, PatchSurfaceCarry, StoredPatchFrame,
/// };
/// let old = StoredPatchFrame {
///     position: [0.0, 0.0, 5.0],
///     w: 1.0,
///     u: [0.1, 0.0, 0.0],
///     v: [0.0, 0.1, 0.0],
/// };
/// let moved = StoredPatchFrame { position: [0.0, 0.0, 6.0], ..old };
/// let rows = [-128i8, 3, 5, 0];
/// let mut heights = [0i8; 4];
/// let carry = carry_patch_surface_rows(Some((&old, &rows)), &old, PatchFrameEdit::Compared, &mut heights);
/// assert_eq!((carry, heights), (PatchSurfaceCarry::Keep, rows));
/// let carry = carry_patch_surface_rows(Some((&old, &rows)), &moved, PatchFrameEdit::Compared, &mut heights);
/// assert_eq!((carry, heights), (PatchSurfaceCarry::Reset, [0; 4]));
/// ```
pub fn carry_patch_surface_rows(
    old: Option<(&StoredPatchFrame, &[i8])>,
    new: &StoredPatchFrame,
    edit: PatchFrameEdit,
    heights: &mut [i8],
) -> PatchSurfaceCarry {
    let kept = old.filter(|(frame, row)| {
        row.len() == heights.len()
            && new.has_patch_surface()
            && frame.has_patch_surface()
            && (frame.w == 0.0) == (new.w == 0.0)
            && (edit == PatchFrameEdit::PositiveSimilarity || *frame == new)
    });
    match kept {
        Some((_, row)) => {
            heights.copy_from_slice(row);
            PatchSurfaceCarry::Keep
        }
        None => {
            heights.fill(0);
            PatchSurfaceCarry::Reset
        }
    }
}

/// The visibility row of one observation of a patch after an edit, written
/// into `row` (`⌈R² / 8⌉` bytes): the observation's old row where the patch
/// was kept and the observation is one it had (`old_row`), the default row
/// otherwise. The default row is `1` at every included texel of `heights`, the
/// patch's new height row, for a point with a patch surface, and the zero row
/// for an observation of a point with none.
///
/// The observation half of [`carry_patch_surface_rows`]: `carry` is what that
/// returned for the observation's patch.
pub fn carry_visibility_row(
    carry: PatchSurfaceCarry,
    new: &StoredPatchFrame,
    heights: &[i8],
    old_row: Option<&[u8]>,
    row: &mut [u8],
) {
    match old_row {
        Some(old) if carry == PatchSurfaceCarry::Keep && old.len() == row.len() => {
            row.copy_from_slice(old);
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
    /// edit leaves: `old`'s rows moved with their points and observations,
    /// and each patch kept or reset by [`carry_patch_surface_rows`].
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
    /// `old`'s surface, every patch is reset at the bitmaps' resolution, since
    /// the field and the bitmap share one texel grid. Where every point and
    /// observation is the old one in its old place and every patch is kept,
    /// the set shares `old`'s columns.
    pub fn carry_patch_surface(
        &mut self,
        old: &PointSet,
        point_rows: &[Option<usize>],
        observation_rows: &[Option<usize>],
        edit: PatchFrameEdit,
    ) {
        self.patch_surface = None;
        let Some(old_surface) = old.patch_surface.as_ref() else {
            return;
        };
        let n = self.points.len();
        let m = self.tracks.len();
        let frames: Option<Vec<StoredPatchFrame>> =
            (0..n).map(|q| self.stored_patch_frame(q)).collect();
        let Some(frames) = frames else {
            return;
        };
        let old_r = old_surface.resolution;
        let r = self.saved_patch_bitmap_resolution().unwrap_or(old_r);
        let (Some(texels), Some(row_bytes)) = (r.checked_mul(r), visibility_row_bytes(r)) else {
            return;
        };
        let same_resolution = r == old_r;
        let old_heights = old_surface.heights_y_x.as_standard_layout();
        let old_heights = old_heights.as_slice().expect("standard layout");
        let old_bits = old_surface.visibility_y_x_bits.as_standard_layout();
        let old_bits = old_bits.as_slice().expect("standard layout");
        let old_n = old_heights.len() / texels.max(1);
        let old_m = old_bits.len() / row_bytes.max(1);
        let point_row = |q: usize| point_rows.get(q).copied().flatten().filter(|&p| p < old_n);

        let mut heights = vec![0i8; n * texels];
        let mut carries = Vec::with_capacity(n);
        for (q, frame) in frames.iter().enumerate() {
            let old_patch = point_row(q).filter(|_| same_resolution).and_then(|p| {
                let row = &old_heights[p * texels..(p + 1) * texels];
                old.stored_patch_frame(p).map(|f| (f, row))
            });
            carries.push(carry_patch_surface_rows(
                old_patch.as_ref().map(|(f, row)| (f, *row)),
                frame,
                edit,
                &mut heights[q * texels..(q + 1) * texels],
            ));
        }

        let mut bits = vec![0u8; m * row_bytes];
        for k in 0..m {
            let q = self.tracks[k].point_index as usize;
            let row = &mut bits[k * row_bytes..(k + 1) * row_bytes];
            let Some(frame) = frames.get(q) else {
                continue;
            };
            let old_row = observation_rows
                .get(k)
                .copied()
                .flatten()
                .filter(|_| same_resolution)
                .filter(|&j| {
                    j < old_m && old.tracks.get(j).map(|t| t.point_index as usize) == point_row(q)
                })
                .map(|j| &old_bits[j * row_bytes..(j + 1) * row_bytes]);
            carry_visibility_row(
                carries[q],
                frame,
                &heights[q * texels..(q + 1) * texels],
                old_row,
                row,
            );
        }
        if same_resolution && heights == old_heights && bits == old_bits {
            self.patch_surface = Some(Arc::clone(old_surface));
            return;
        }
        self.patch_surface = Some(Arc::new(PatchSurfaceColumns {
            resolution: r,
            heights_y_x: Array3::from_shape_vec((n, r, r), heights)
                .expect("one row of R² codes per point"),
            visibility_y_x_bits: Array2::from_shape_vec((m, row_bytes), bits)
                .expect("one row of visibility bytes per observation"),
        }));
    }

    /// [`Self::carry_patch_surface`] for an edit that keeps every point and
    /// observation of `old` in its place, appending any new ones after them:
    /// point `q` is old point `q` and observation `k` old observation `k`
    /// wherever `old` has them.
    pub fn carry_patch_surface_in_place(&mut self, old: &PointSet, edit: PatchFrameEdit) {
        let point_rows: Vec<Option<usize>> = (0..self.points.len())
            .map(|q| (q < old.points.len()).then_some(q))
            .collect();
        let observation_rows: Vec<Option<usize>> = (0..self.tracks.len())
            .map(|k| (k < old.tracks.len()).then_some(k))
            .collect();
        self.carry_patch_surface(old, &point_rows, &observation_rows, edit);
    }

    /// Reset every patch to the default surface at the resolution of the
    /// bitmaps a save writes ([`Self::saved_patch_bitmap_resolution`]), where
    /// that differs from the surface's: the field and the bitmap share one
    /// texel grid, and a grid of another size says nothing about the old
    /// field's texels. For a writer that replaces the bitmap column. Nothing
    /// changes where the resolutions agree, where there are no saved bitmaps,
    /// or where the set holds no surface.
    pub fn reset_patch_surface_to_bitmap_resolution(&mut self) {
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
    /// one, with no patch) and a patch surface at resolution `r` whose every
    /// row differs from the default: each patch with a patch surface excludes
    /// some texels and holds heights other than `0` (only `0` at infinity),
    /// and each of its observations has bits `0` at some included texels.
    /// Every value is set by hand from the point and observation index, so a
    /// row that moved to another point or observation, or was reset, reads
    /// differently. `r` is at least 2.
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
        for p in 0..n {
            let frame = set.stored_patch_frame(p).expect("the frame was just given");
            if !frame.has_patch_surface() {
                continue;
            }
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
            for i in 0..texels {
                if heights[p * texels + i] != PATCH_HEIGHT_EXCLUDED
                    && set
                        .stored_patch_frame(p)
                        .is_some_and(|f| f.has_patch_surface())
                    && (i + j) % 3 != 0
                {
                    bits[j * row_bytes + i / 8] |= 1 << (i % 8);
                }
            }
        }
        set.patch_surface = Some(Arc::new(PatchSurfaceColumns {
            resolution: r,
            heights_y_x: Array3::from_shape_vec((n, r, r), heights).unwrap(),
            visibility_y_x_bits: Array2::from_shape_vec((set.tracks.len(), row_bytes), bits)
                .unwrap(),
        }));
        set.validate_patch_surface()
            .expect("the test surface keeps the format's rules");
    }

    /// Point `p`'s height row and the bits of each of its observations, in
    /// track order.
    pub(crate) fn surface_rows(set: &PointSet, p: usize) -> (Vec<i8>, Vec<Vec<u8>>) {
        let s = set.patch_surface().expect("a patch surface");
        let heights = s
            .heights_y_x
            .index_axis(ndarray::Axis(0), p)
            .iter()
            .copied()
            .collect();
        let bits = (set.observation_offsets[p]..set.observation_offsets[p + 1])
            .map(|k| s.visibility_y_x_bits.row(k).to_vec())
            .collect();
        (heights, bits)
    }

    /// The default rows of point `p` of `set`, for its frame and its
    /// observation count.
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

    /// For an edit that keeps every point and observation in its place: each
    /// point whose patch frame is unchanged (or every point, for `edit`
    /// [`PatchFrameEdit::PositiveSimilarity`]) holds exactly its old rows, and
    /// every other the default rows; the surface keeps the format's rules.
    /// Returns how many patches with a patch surface were kept and how many
    /// reset.
    pub(crate) fn assert_kept_or_reset_in_place(
        before: &PointSet,
        after: &PointSet,
        edit: PatchFrameEdit,
    ) -> (usize, usize) {
        after
            .validate_patch_surface()
            .expect("the surface keeps the format's rules");
        assert_eq!(after.points.len(), before.points.len(), "points in place");
        assert_eq!(
            after.tracks.len(),
            before.tracks.len(),
            "observations in place"
        );
        let (mut kept, mut reset) = (0, 0);
        for p in 0..before.points.len() {
            let old = before.stored_patch_frame(p).unwrap();
            let new = after.stored_patch_frame(p).unwrap();
            let same = edit == PatchFrameEdit::PositiveSimilarity || old == new;
            let expected = if same {
                surface_rows(before, p)
            } else {
                default_rows(after, p)
            };
            assert_eq!(
                surface_rows(after, p),
                expected,
                "point {p}: {}",
                if same { "kept" } else { "reset" }
            );
            if new.has_patch_surface() {
                if same {
                    kept += 1;
                } else {
                    reset += 1;
                }
            }
        }
        (kept, reset)
    }
}

#[cfg(test)]
mod tests;
