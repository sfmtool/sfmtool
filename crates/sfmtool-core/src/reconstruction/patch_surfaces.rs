// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Converting a reconstruction to patch surfaces, and back.
//!
//! Holding patch surfaces is a mode of a reconstruction, as holding embedded
//! patches is: [`SfmrReconstruction::to_patch_surfaces`] enters it, giving
//! every point an unmeasured patch surface, and
//! [`SfmrReconstruction::drop_patch_surfaces`] leaves it, discarding every
//! measured surface. No other edit enters the mode or leaves it
//! (`specs/core/reconstruction/patch-surface.md`).

use std::sync::Arc;

use sfmtool_sfmr_format::PatchSurfaceColumns;

use super::data::ReconstructionError;
use super::SfmrReconstruction;

#[cfg(test)]
mod tests;

impl SfmrReconstruction {
    /// This reconstruction holding patch surfaces, every point unmeasured,
    /// as a new reconstruction (the input is unchanged).
    ///
    /// Each point with a patch surface (a stored patch whose frame gives a
    /// normal, finite or at infinity) gets the default rows: every texel
    /// included at height `0` and every visibility bit of its observations
    /// `1`. A point with no patch surface, and its observations, get zero
    /// rows, as the format says. The resolution is that of the stored patch
    /// bitmaps where the reconstruction stores bitmaps
    /// ([`PointSet::saved_patch_bitmap_resolution`]), since the height field
    /// and the bitmap share one texel grid, and otherwise the resolution a
    /// render that names none uses
    /// ([`PointSet::default_bitmap_resolution`]). Nothing else changes: the
    /// bitmaps and the observation readings of an unmeasured point are those
    /// of its flat square, which they already are.
    ///
    /// Errors with [`ReconstructionError::Unsupported`] where the
    /// reconstruction has no patch frames, which a patch surface is stated
    /// against (`sfm embed-patches`, `sfm xform --to-embedded-patches` or SfM
    /// Explorer's *Convert to Embedded Patches* gives it them), and where it
    /// already holds patch surfaces, as
    /// [`Self::to_embedded_patches`] refuses a reconstruction that already
    /// holds embedded patches.
    ///
    /// The work is one pass that fills the three columns, with no read of a
    /// file or a photograph, so it takes no `Progress`.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use sfmtool_core::progress::Progress;
    /// use sfmtool_core::SfmrReconstruction;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let recon = SfmrReconstruction::load("embedded.sfmr".as_ref(), &Progress::none())?;
    /// let surfaces = recon.to_patch_surfaces()?;
    /// assert!(surfaces.point_set.patch_surface().is_some());
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// [`PointSet::saved_patch_bitmap_resolution`]: super::PointSet::saved_patch_bitmap_resolution
    /// [`PointSet::default_bitmap_resolution`]: super::PointSet::default_bitmap_resolution
    pub fn to_patch_surfaces(&self) -> Result<Self, ReconstructionError> {
        let set = &self.point_set;
        if set.patch_surface().is_some() {
            return Err(ReconstructionError::Unsupported(
                "to_patch_surfaces: the reconstruction already holds patch surfaces".to_string(),
            ));
        }
        let has_patch: Option<Vec<bool>> = (0..set.points.len())
            .map(|p| set.stored_patch_frame(p).map(|f| f.has_patch_surface()))
            .collect();
        let Some(has_patch) = has_patch else {
            return Err(ReconstructionError::Unsupported(
                "to_patch_surfaces: the reconstruction has no patch frames, which a patch \
                 surface is stated against; embed its patches first (sfm embed-patches or \
                 sfm xform --to-embedded-patches)"
                    .to_string(),
            ));
        };
        let resolution = set
            .saved_patch_bitmap_resolution()
            .unwrap_or_else(|| set.default_bitmap_resolution() as usize);
        let point_indexes: Vec<u32> = set.tracks.iter().map(|t| t.point_index).collect();
        let columns = PatchSurfaceColumns::default_rows(resolution, &has_patch, &point_indexes)
            .ok_or_else(|| {
                ReconstructionError::Unsupported(format!(
                    "to_patch_surfaces: no patch surface at resolution {resolution} fits {} \
                     points and {} observations",
                    has_patch.len(),
                    point_indexes.len()
                ))
            })?;
        let mut out = self.clone_for_edit();
        out.point_set.patch_surface = Some(Arc::new(columns));
        out.point_set
            .validate_patch_surface()
            .map_err(|why| ReconstructionError::Unsupported(format!("to_patch_surfaces: {why}")))?;
        Ok(out)
    }

    /// This reconstruction holding no patch surfaces, as a new
    /// reconstruction (the input is unchanged): every point's height field
    /// and status and every observation's visibility bits are discarded,
    /// measured surfaces with them, and each patch is its flat square again.
    ///
    /// Everything else is kept, as an edit that leaves a measured patch
    /// unmeasured keeps it: a measured point's stored bitmap and its
    /// observations' readings stay the render through the surface it held
    /// when they were made, until a render or a reading writes them again
    /// (`sfm xform --add-patch-bitmaps`, `--refine-keypoints`).
    ///
    /// Errors with [`ReconstructionError::Unsupported`] where the
    /// reconstruction holds no patch surfaces, as [`Self::to_patch_surfaces`]
    /// refuses one that does.
    pub fn drop_patch_surfaces(&self) -> Result<Self, ReconstructionError> {
        if self.point_set.patch_surface().is_none() {
            return Err(ReconstructionError::Unsupported(
                "drop_patch_surfaces: the reconstruction holds no patch surfaces".to_string(),
            ));
        }
        let mut out = self.clone_for_edit();
        out.point_set.patch_surface = None;
        Ok(out)
    }
}
