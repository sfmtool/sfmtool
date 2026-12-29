// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Convert to Patch Surfaces and Drop Patch Surfaces as ops: the two edits
//! that make a reconstruction hold patch surfaces and take them away again.

use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::reconstruction::{DroppedSurfaces, ReconstructionError};
use sfmtool_core::workspace::cache::WorkspaceCacheError;
use sfmtool_core::{EditedReconstruction, PatchSurfaceStatus};
use sfmtool_params::{Params, Values};
use sfmtool_progress::Progress;

use crate::context::{OpContext, PhotographScope};
use crate::error::OpError;
use crate::op::{CostClass, Op, OpMeta};
use crate::output::Replaced;
use crate::photographs::{note_region_reads, read_views};
use crate::reconstruction::ReconstructionInput;
use crate::text::{OpText, VersionLabel};

/// The params of Convert to Patch Surfaces, which has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Params)]
pub struct ConvertToPatchSurfacesOptions {}

/// What Convert to Patch Surfaces did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Values)]
pub struct ConvertToPatchSurfacesReport {
    /// The points of the reconstruction, each of them unmeasured.
    pub points: usize,
    /// The width and height of every point's height field, in texels.
    pub resolution: usize,
}

/// Convert to Patch Surfaces:
/// [`SfmrReconstruction::to_patch_surfaces`](sfmtool_core::SfmrReconstruction::to_patch_surfaces)
/// on a reconstruction. It reads no photograph, and refuses a reconstruction
/// that already holds patch surfaces, so a run always gives a next version.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConvertToPatchSurfaces;

impl Op for ConvertToPatchSurfaces {
    const ID: &'static str = "convert_to_patch_surfaces";
    type Params = ConvertToPatchSurfacesOptions;
    type Inputs = ReconstructionInput;
    type Outputs = Replaced<EditedReconstruction>;
    type Values = ConvertToPatchSurfacesReport;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Convert to Patch Surfaces",
            task_name: "Convert to patch surfaces",
            doc: "Give every point a patch surface that is not yet measured. Each patch is \
                  still its flat square, and the masked-plane normal of Refine All Normals then \
                  stores the surface it measures for each point it turns. It reads no \
                  photograph. It needs a patch frame per point, and refuses a reconstruction \
                  that already holds patch surfaces.",
            good_for: "",
            // `to_patch_surfaces` polls the flag through its count over the
            // points and between its stages.
            cancellable: true,
            cost: CostClass::Slow,
        }
    }

    fn check_params(_params: &ConvertToPatchSurfacesOptions) -> Result<(), OpError> {
        Ok(())
    }

    fn check_inputs(
        inputs: &ReconstructionInput,
        _params: &ConvertToPatchSurfacesOptions,
    ) -> Result<(), OpError> {
        if inputs.reconstruction.has_patch_surface() {
            Err(OpError::HoldsPatchSurfaces)
        } else if !inputs.reconstruction.has_patch_frames() {
            Err(OpError::NoFramesForPatchSurfaces)
        } else {
            Ok(())
        }
    }

    fn run(
        inputs: ReconstructionInput,
        params: &ConvertToPatchSurfacesOptions,
        _ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Replaced<EditedReconstruction>, ConvertToPatchSurfacesReport), OpError> {
        <Self as Op>::check(&inputs, params)?;
        progress.check_cancel()?;
        let (recon, map) = inputs.merged(progress);
        let next = recon.to_patch_surfaces(progress).map_err(core_error)?;
        let surface = next.point_set.patch_surface();
        let report = ConvertToPatchSurfacesReport {
            points: next.point_count(),
            resolution: surface.map_or(0, |surface| surface.resolution),
        };
        Ok((Replaced::next(next, map), report))
    }

    fn text(
        _params: &ConvertToPatchSurfacesOptions,
        report: &ConvertToPatchSurfacesReport,
    ) -> OpText {
        let ConvertToPatchSurfacesReport { points, resolution } = report;
        OpText {
            label: VersionLabel::around("Converted", "to patch surfaces"),
            outcome: format!("{points} points unmeasured, {resolution}x{resolution} texels"),
            sentence: None,
        }
    }
}

/// The params of Drop Patch Surfaces, which has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Params)]
pub struct DropPatchSurfacesOptions {}

/// What Drop Patch Surfaces did.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Values)]
pub struct DropPatchSurfacesReport {
    /// The points of the reconstruction.
    pub points: usize,
    /// How many of them held a measured surface, which was discarded.
    pub measured: usize,
    /// What became of the measured points' bitmaps and observation readings.
    pub bitmaps_and_readings: DroppedSurfaces,
}

/// Drop Patch Surfaces:
/// [`SfmrReconstruction::drop_patch_surfaces`](sfmtool_core::SfmrReconstruction::drop_patch_surfaces)
/// on a reconstruction. It refuses a reconstruction that holds none, so a run
/// always gives a next version.
///
/// Where the reconstruction stores patch bitmaps or observation readings, the
/// run loads the photographs of the images that some point observes, from the
/// cache of its context, and the measured points are rendered and read again
/// on their flat squares. A photograph that cannot be read, or is not its
/// camera's size, does not fail the run: it goes on without photographs, which
/// drops the bitmaps and clears those points' readings
/// ([`DroppedSurfaces::Cleared`]). A cache that does not serve the
/// reconstruction fails it.
#[derive(Debug, Clone, Copy, Default)]
pub struct DropPatchSurfaces;

impl Op for DropPatchSurfaces {
    const ID: &'static str = "drop_patch_surfaces";
    type Params = DropPatchSurfacesOptions;
    type Inputs = ReconstructionInput;
    type Outputs = Replaced<EditedReconstruction>;
    type Values = DropPatchSurfacesReport;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Drop Patch Surfaces",
            task_name: "Drop patch surfaces",
            doc: "Discard every patch surface, measured surfaces included, so each patch is its \
                  flat square again. The measured points' patch bitmaps and observation readings \
                  are rendered and read again on the flat square from the photographs, or, where \
                  a photograph cannot be read, the bitmaps are dropped and those readings \
                  cleared. It refuses a reconstruction that holds no patch surfaces.",
            good_for: "",
            // The read of the photographs polls the flag between them, and
            // `drop_patch_surfaces` before it starts and through its render.
            cancellable: true,
            cost: CostClass::Slow,
        }
    }

    fn check_params(_params: &DropPatchSurfacesOptions) -> Result<(), OpError> {
        Ok(())
    }

    fn check_inputs(
        inputs: &ReconstructionInput,
        _params: &DropPatchSurfacesOptions,
    ) -> Result<(), OpError> {
        if inputs.reconstruction.has_patch_surface() {
            Ok(())
        } else {
            Err(OpError::NoPatchSurfaces)
        }
    }

    fn run(
        inputs: ReconstructionInput,
        params: &DropPatchSurfacesOptions,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Replaced<EditedReconstruction>, DropPatchSurfacesReport), OpError> {
        <Self as Op>::check(&inputs, params)?;
        progress.check_cancel()?;
        let [p_read, p_drop] = progress.split(READ_AND_DROP);
        let edited = &inputs.reconstruction;
        let set = &edited.base.point_set;
        let renders = set.patch_bitmaps_y_x_rgba.is_some() || set.observation_readings.is_some();
        let read = if renders {
            let images = PhotographScope::Observed.images(edited);
            match read_views(ctx, &edited.base, &images, &p_read) {
                Ok(read) => Some(read),
                Err(OpError::WorkspaceCache(
                    WorkspaceCacheError::Photograph { .. }
                    | WorkspaceCacheError::PhotographSize { .. },
                )) => None,
                Err(error) => return Err(error),
            }
        } else {
            None
        };
        progress.check_cancel()?;
        let (recon, map) = inputs.merged(&p_drop);
        let measured = recon.point_set.patch_surface().map_or(0, |surface| {
            (0..surface.status.len())
                .filter(|&p| surface.status_of(p) == Some(PatchSurfaceStatus::Measured))
                .count()
        });
        let views = read.as_ref().map(|read| read.views());
        let pool = RegionPool::for_kernel_call();
        let dropped = recon.drop_patch_surfaces(views.as_deref(), &pool, &p_drop);
        note_region_reads(&pool, &p_drop);
        let (next, bitmaps_and_readings) = dropped.map_err(core_error)?;
        let report = DropPatchSurfacesReport {
            points: next.point_count(),
            measured,
            bitmaps_and_readings,
        };
        Ok((Replaced::next(next, map), report))
    }

    fn text(_params: &DropPatchSurfacesOptions, report: &DropPatchSurfacesReport) -> OpText {
        let DropPatchSurfacesReport {
            points, measured, ..
        } = report;
        let rest = match report.bitmaps_and_readings {
            DroppedSurfaces::NothingElse => "",
            DroppedSurfaces::RenderedAgain => {
                "; those points' bitmaps and readings were rendered again on the flat square"
            }
            DroppedSurfaces::Cleared => {
                "; with no photographs to render from, the patch bitmaps were dropped and those \
                 points' readings cleared"
            }
        };
        OpText {
            label: VersionLabel::around("Dropped the patch surfaces of", ""),
            outcome: format!("{points} points, {measured} measured surfaces discarded{rest}"),
            sentence: Some(VersionLabel::exactly(
                format!("Dropped the patch surfaces of {points} points of "),
                format!(", discarding {measured} measured surfaces{rest}"),
            )),
        }
    }
}

/// How a drop's progress is divided between reading the photographs and the
/// drop, as weights for [`Progress::split`].
const READ_AND_DROP: [f32; 2] = [1.0, 4.0];

/// The error of a core call on a reconstruction the op's check took.
fn core_error(error: ReconstructionError) -> OpError {
    match error {
        ReconstructionError::Cancelled => OpError::Cancelled,
        error @ ReconstructionError::Photograph(_) => OpError::Photograph(error.to_string()),
        error => OpError::Unsupported(error.to_string()),
    }
}
