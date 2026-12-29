// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Converting a reconstruction to patch surfaces, and back.
//!
//! Holding patch surfaces is a mode of a reconstruction, as holding embedded
//! patches is: [`SfmrReconstruction::to_patch_surfaces`] enters it, giving
//! every point an unmeasured patch surface, and
//! [`SfmrReconstruction::drop_patch_surfaces`] leaves it, discarding every
//! measured surface and rendering and reading those points again on the flat
//! square. No edit enters the mode
//! (`specs/core/reconstruction/patch-surface.md`).

use std::sync::Arc;

use sfmtool_sfmr_format::{PatchSurfaceColumns, PatchSurfaceStatus};

use super::data::ReconstructionError;
use super::{ObservationReading, SfmrReconstruction};
use crate::camera::sampler::RegionPool;
use crate::camera::PhotographReadError;
use crate::patch::keypoint_subpixel::KeypointSubpixelParams;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Progress;

#[cfg(test)]
mod tests;

/// How [`SfmrReconstruction::drop_patch_surfaces`] left the bitmaps and the
/// readings of the points whose measured surfaces it discarded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, sfmtool_params::Values)]
pub enum DroppedSurfaces {
    /// Nothing but the patch surfaces changed: no point was measured, or the
    /// value stores neither patch bitmaps nor observation readings to make
    /// again.
    NothingElse,
    /// Each measured point's stored bitmap, colour and observation readings
    /// were rendered and read again on its flat square.
    RenderedAgain,
    /// No photographs were at hand: the stored bitmap column was dropped, the
    /// reference observations kept, and each measured point's observation
    /// readings cleared to nothing measured.
    Cleared,
}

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
    /// `progress` names two stages, `patch frames` (a count over the points)
    /// and `rows` (the columns filled), and is polled between them and through
    /// the count; a cancelled call returns [`ReconstructionError::Cancelled`]
    /// with nothing built.
    ///
    /// Errors with [`ReconstructionError::Unsupported`] where the
    /// reconstruction has no patch frames, which a patch surface is stated
    /// against (`sfm embed-patches`, `sfm xform --to-embedded-patches` or SfM
    /// Explorer's *Convert to Embedded Patches* gives it them), and where it
    /// already holds patch surfaces, as
    /// [`Self::to_embedded_patches`] refuses a reconstruction that already
    /// holds embedded patches.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use sfmtool_core::progress::Progress;
    /// use sfmtool_core::SfmrReconstruction;
    ///
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let recon = SfmrReconstruction::load("embedded.sfmr".as_ref(), &Progress::none())?;
    /// let surfaces = recon.to_patch_surfaces(&Progress::none())?;
    /// assert!(surfaces.point_set.patch_surface().is_some());
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// [`PointSet::saved_patch_bitmap_resolution`]: super::PointSet::saved_patch_bitmap_resolution
    /// [`PointSet::default_bitmap_resolution`]: super::PointSet::default_bitmap_resolution
    pub fn to_patch_surfaces(&self, progress: &Progress<'_>) -> Result<Self, ReconstructionError> {
        progress.check_cancel()?;
        let set = &self.point_set;
        if set.patch_surface().is_some() {
            return Err(ReconstructionError::Unsupported(
                "to_patch_surfaces: the reconstruction already holds patch surfaces".to_string(),
            ));
        }
        if set.patch_u_halfvec_xyz.is_none() || set.patch_v_halfvec_xyz.is_none() {
            return Err(ReconstructionError::Unsupported(
                "to_patch_surfaces: the reconstruction has no patch frames, which a patch \
                 surface is stated against; embed its patches first (sfm embed-patches or \
                 sfm xform --to-embedded-patches)"
                    .to_string(),
            ));
        }
        let [framing, filling] = progress.split([0.5, 0.5]);
        let n = set.points.len();
        let step = (n / 100).max(1);
        let mut has_patch = Vec::with_capacity(n);
        {
            let _phase = framing.phase("patch frames");
            for p in 0..n {
                has_patch.push(
                    set.stored_patch_frame(p)
                        .is_some_and(|frame| frame.has_patch_surface()),
                );
                if (p + 1) % step == 0 || p + 1 == n {
                    framing.check_cancel()?;
                    framing.count((p + 1) as u64, Some(n as u64), "points");
                }
            }
        }
        progress.check_cancel()?;
        let resolution = set
            .saved_patch_bitmap_resolution()
            .unwrap_or_else(|| set.default_bitmap_resolution() as usize);
        let point_indexes: Vec<u32> = set.tracks.iter().map(|t| t.point_index).collect();
        let columns = {
            let _phase = filling.phase("rows");
            PatchSurfaceColumns::default_rows(resolution, &has_patch, &point_indexes)
        }
        .ok_or_else(|| {
            ReconstructionError::Unsupported(format!(
                "to_patch_surfaces: no patch surface at resolution {resolution} fits {n} \
                 points and {} observations",
                point_indexes.len()
            ))
        })?;
        filling.set_fraction(1.0);
        progress.check_cancel()?;
        let mut out = self.clone_for_edit();
        out.point_set.patch_surface = Some(Arc::new(columns));
        Ok(out)
    }

    /// This reconstruction holding no patch surfaces, as a new
    /// reconstruction (the input is unchanged): every point's height field
    /// and status and every observation's visibility bits are discarded,
    /// measured surfaces with them, and each patch is its flat square again.
    /// Returns the new value and what it did to the measured points' bitmaps
    /// and readings.
    ///
    /// A measured point's stored bitmap and observation readings were made
    /// through its surface, and a reconstruction without patch surfaces
    /// defines them as those of the flat square, so they are made again.
    /// With `photographs`, one view per image, each such point is rendered
    /// again on its flat square from its reference observation, its colour
    /// taken from the new bitmap's centre texel where it carries colour, and
    /// each of its observations read again, by the pass
    /// `--refine-normals` uses to make a written point follow its surface
    /// ([`DroppedSurfaces::RenderedAgain`]). Without photographs, or where
    /// the value has no inline keypoints to read them at, the stored bitmap
    /// column is dropped, keeping the reference observations, as
    /// [`Self::to_embedded_patches`] drops bitmaps rendered through frames it
    /// replaced, and each such point's readings are cleared to
    /// [`ObservationReading::NOT_MEASURED`] ([`DroppedSurfaces::Cleared`]).
    /// The unmeasured points' rows are those of their flat squares already
    /// and are kept, as is everything else; a value with neither bitmaps nor
    /// readings has nothing to make again ([`DroppedSurfaces::NothingElse`]).
    ///
    /// `progress` is where the render counts its points; a cancelled call
    /// returns [`ReconstructionError::Cancelled`] with nothing built.
    ///
    /// Errors with [`ReconstructionError::Unsupported`] where the
    /// reconstruction holds no patch surfaces, as [`Self::to_patch_surfaces`]
    /// refuses one that does, and with [`ReconstructionError::Photograph`]
    /// where a photograph could not be read.
    pub fn drop_patch_surfaces(
        &self,
        photographs: Option<&[ProjectedImage<'_>]>,
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<(Self, DroppedSurfaces), ReconstructionError> {
        progress.check_cancel()?;
        let Some(surface) = self.point_set.patch_surface() else {
            return Err(ReconstructionError::Unsupported(
                "drop_patch_surfaces: the reconstruction holds no patch surfaces".to_string(),
            ));
        };
        let measured: Vec<u32> = (0..surface.status.len())
            .filter(|&p| surface.status_of(p) == Some(PatchSurfaceStatus::Measured))
            .map(|p| p as u32)
            .collect();
        let mut out = self.clone_for_edit();
        out.point_set.patch_surface = None;
        let set = &out.point_set;
        if measured.is_empty()
            || (set.patch_bitmaps_y_x_rgba.is_none() && set.observation_readings.is_none())
        {
            return Ok((out, DroppedSurfaces::NothingElse));
        }
        if let Some(views) = photographs {
            let rendered = crate::patch::observation_reading::render_and_read_again(
                &mut out,
                measured.clone(),
                views,
                pool,
                KeypointSubpixelParams::default().sampler,
                progress,
            )
            .map_err(|e| match e {
                PhotographReadError::Cancelled => ReconstructionError::Cancelled,
                e => ReconstructionError::Photograph(e.to_string()),
            })?;
            if rendered {
                return Ok((out, DroppedSurfaces::RenderedAgain));
            }
        }
        let set = &mut out.point_set;
        set.drop_patch_bitmaps();
        if let Some(readings) = set.observation_readings.as_mut() {
            for &p in &measured {
                let range =
                    set.observation_offsets[p as usize]..set.observation_offsets[p as usize + 1];
                for row in &mut readings.rows[range] {
                    *row = ObservationReading::NOT_MEASURED;
                }
            }
        }
        Ok((out, DroppedSurfaces::Cleared))
    }
}
