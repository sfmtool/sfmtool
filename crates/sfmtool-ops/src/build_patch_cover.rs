// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Build Patch Cover as an op: a reconstruction's points replaced by a few large
//! patches that together cover what they can of the photographs.

use sfmtool_core::bench::{
    build_patch_cover, build_patch_cover_preconditions, PatchCoverOptions, PatchCoverReport,
    PatchCoverStop, StartOutcomeCounts,
};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::reconstruction::{PointMap, RowMap};
use sfmtool_core::EditedReconstruction;
use sfmtool_progress::Progress;

use crate::context::{OpContext, PhotographScope};
use crate::error::OpError;
use crate::op::{CostClass, Op, OpMeta};
use crate::output::Replaced;
use crate::photographs::{note_region_reads, read_views};
use crate::reconstruction::ReconstructionInput;
use crate::text::{counted, reasons, OpText, VersionLabel};

/// Build Patch Cover: [`build_patch_cover()`] on a reconstruction.
///
/// A reconstruction with point edits not yet merged is materialised first. The
/// output has its cameras and images, and its points are the cover's patches: the
/// map leads no point of the input to one of them, and none of them back. A run
/// that keeps no patch gives the input with its pending edits merged, or leaves
/// it unchanged ([`Replaced::Unchanged`]) where it has none, rather than a
/// reconstruction with no points.
///
/// The run loads the photographs of the images that some live point observes from
/// the cache of its context as it starts.
#[derive(Debug, Clone, Copy, Default)]
pub struct BuildPatchCover;

impl Op for BuildPatchCover {
    const ID: &'static str = "build_patch_cover";
    type Params = PatchCoverOptions;
    type Inputs = ReconstructionInput;
    type Outputs = Replaced<EditedReconstruction>;
    type Values = PatchCoverReport;

    fn meta() -> OpMeta {
        OpMeta {
            title: "Build Patch Cover",
            task_name: "Build patch cover",
            doc: "Replace every point with a patch cover: a few patches, each as large as the \
                  photographs agree on one surface, that together cover what they can of the \
                  photographs. The patches start from the finite points, and the cameras and \
                  images stay as they are. Undo brings the points back. A run that keeps no \
                  patch leaves the reconstruction unchanged.",
            good_for: "",
            // The read of the photographs polls the flag between them, and
            // `build_patch_cover` in front of each stage and of each batch of
            // starts and inside the steps that measure one.
            cancellable: true,
            cost: CostClass::Slow,
        }
    }

    fn check_params(params: &PatchCoverOptions) -> Result<(), OpError> {
        Ok(params.check()?)
    }

    fn check_inputs(
        inputs: &ReconstructionInput,
        _params: &PatchCoverOptions,
    ) -> Result<(), OpError> {
        Ok(build_patch_cover_preconditions(&inputs.reconstruction)?)
    }

    fn run(
        inputs: ReconstructionInput,
        params: &PatchCoverOptions,
        ctx: &OpContext<'_>,
        progress: &Progress<'_>,
    ) -> Result<(Replaced<EditedReconstruction>, PatchCoverReport), OpError> {
        <Self as Op>::check(&inputs, params)?;
        progress.check_cancel()?;
        let [p_read, p_cover] = progress.split(READ_AND_COVER);
        let edited = &inputs.reconstruction;
        let images = PhotographScope::Observed.images(edited);
        let read = read_views(ctx, &edited.base, &images, &p_read)?;
        progress.check_cancel()?;
        let (recon, map) = inputs.merged(&p_cover);
        let pool = RegionPool::for_kernel_call();
        let built = build_patch_cover(&recon, &read.views(), &pool, params, &p_cover);
        note_region_reads(&pool, &p_cover);
        let (cover, report) = built?;
        let output = if report.patches == 0 {
            inputs.nothing_changed(recon, map)
        } else {
            let every: Vec<u32> = (0..recon.point_count() as u32).collect();
            let removed = PointMap::Rows(RowMap::by_removal(every.len() as u32, &every));
            let created = PointMap::Created((0..report.patches as u32).collect());
            Replaced::next(cover, PointMap::Chain(vec![map, removed, created]))
        };
        Ok((output, report))
    }

    fn text(_params: &PatchCoverOptions, report: &PatchCoverReport) -> OpText {
        let built = if report.patches == 0 {
            "Built no patch cover of"
        } else {
            "Built a patch cover of"
        };
        OpText {
            label: VersionLabel::around(built, ""),
            outcome: outcome(report),
            sentence: None,
        }
    }
}

/// How a run's progress is divided between reading the photographs and building
/// the cover, as weights for [`Progress::split`]. The cover measures a surface at
/// several sizes for each start, which is where most of the time goes.
const READ_AND_COVER: [f32; 2] = [1.0, 9.0];

/// What one run did. It opens with the patches, the share of the photographs they
/// cover and the points they replace, or with no patch kept and the points that
/// stay. The starts are counted by how they ended, each count left out where it is
/// zero. After them come the points that no patch starts from, by why, and that the
/// run stopped with starts left.
fn outcome(report: &PatchCoverReport) -> String {
    let StartOutcomeCounts {
        kept,
        covered,
        nothing_measured,
        little_kept,
        few_observations,
        little_new,
    } = report.outcomes;
    let ends = [
        (kept, "kept"),
        (covered, "covered already"),
        (nothing_measured, "with no surface measured"),
        (little_kept, "with too little of the patch kept"),
        (few_observations, "with too few observations"),
        (little_new, "with too little newly covered"),
    ];
    let mut starts = counted(report.starts.len(), "start", "starts");
    if !report.starts.is_empty() {
        starts.push_str(&format!(" ({})", reasons(ends)));
    }
    let points = counted(report.input_points(), "point", "points");
    let mut text = match report.patches {
        0 => format!("no patch was kept from {starts}, so the {points} stay"),
        patches => format!(
            "{} {:.1}% of the photographs, in the place of {points}, from {starts}",
            counted(patches, "patch covers", "patches cover"),
            100.0 * report.cover_share,
        ),
    };
    let skipped = [
        (report.points_at_infinity, "at infinity"),
        (
            report.unusable_points,
            "with no patch or fewer than two posed images",
        ),
    ];
    let count = report.points_at_infinity + report.unusable_points;
    if count > 0 {
        text.push_str(&format!(
            ", {} not started from ({})",
            counted(count, "point", "points"),
            reasons(skipped)
        ));
    }
    if report.stop == PatchCoverStop::LittleAdded {
        text.push_str(", stopped because the last starts added little");
    }
    text
}
