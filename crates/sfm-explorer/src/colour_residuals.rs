// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The colour residuals of a whole reconstruction: the cache that holds them
//! and the *Compute colour residuals* operation that fills it.
//!
//! See `specs/gui/colour-model-panel.md` § "Residuals" for the section that
//! shows them, `specs/gui/mcp-server.md` § "`get_colour_residuals`" for the
//! tool that reports them, and
//! `specs/core/reconstruction/colour-residual.md` for the residual itself.
//!
//! The residuals of a version depend only on its document half, so the cache
//! is keyed by `(node, document serial)` as the track table's is: a bench
//! step keeps them, and an edit moves to another key. A node holds the answer
//! that landed last and no other. An edit does not drop it, so an undo back to
//! the version it is of finds it again, and a close does.
//!
//! The answer also holds the largest magnitude of the level of each point's
//! views, taken once on the worker, which fills the Track Table's *Max. colour
//! res.* column ([`crate::track_table`]).
//!
//! *Compute colour residuals* ([`Operation::COMPUTE_COLOUR_RESIDUALS`]) is an
//! asked-for slow-queue task that locks nothing, since it pushes no version. A
//! run that lands after its node has moved on is kept under the version it
//! read, since it cost a read of every photograph and is right for that
//! version.

use std::ops::Range;
use std::sync::Arc;

use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::progress::Progress;
use sfmtool_core::reconstruction::image_adjustment_statistics::ComponentStatistics;
use sfmtool_core::reconstruction::inconsistent_colour::{
    can_read_colour_residuals, colour_residuals, ColourResidual, ColourResidualError,
    NoColourResidualReason,
};

use crate::background::panel::{bar, Bar};
use crate::background::{Finished, Job, Operation, TaskState};
use crate::document::VersionSerial;
use crate::histogram::Histogram;
use crate::scene::{ReconId, SceneNode};
use crate::state::AppState;

#[cfg(test)]
pub(crate) mod tests;

/// One view of a point with its colour residual.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ViewResidual {
    /// The point, by its index in the version.
    pub(crate) point: u32,
    /// The view's image.
    pub(crate) image: u32,
    /// The residual, or why the view has none.
    pub(crate) residual: Result<ColourResidual, NoColourResidualReason>,
}

/// The colour residuals of every view of one version, with their histograms.
/// A view is named by its place in [`Self::views`], which is what the
/// histograms' items are.
#[derive(Debug, PartialEq)]
pub(crate) struct ColourResiduals {
    /// By point, increasing, and each point's in track order.
    views: Vec<ViewResidual>,
    /// How many of them have none, by reason, the reasons that hold of none
    /// left out.
    without: Vec<(NoColourResidualReason, usize)>,
    /// Each point with a view that has a residual, increasing, with the
    /// largest magnitude of the level of those views, in stops.
    max_level_stops: Vec<(u32, f32)>,
    /// The histogram of the levels, in stops, `None` where no view has a
    /// residual.
    pub(crate) level: Option<Histogram>,
    /// The histogram of the chromas, in stops, likewise.
    pub(crate) chroma: Option<Histogram>,
}

impl ColourResiduals {
    /// The answer that holds `views`, whose points may come in any order while
    /// each point's views are in track order.
    fn new(mut views: Vec<ViewResidual>) -> Self {
        views.sort_by_key(|view| view.point);
        let histogram = |of: fn(&ColourResidual) -> f32, may_be_negative: bool| {
            let values: Vec<(usize, f64)> = (views.iter().enumerate())
                .filter_map(|(k, view)| Some((k, f64::from(of(view.residual.as_ref().ok()?)))))
                .collect();
            let plain: Vec<f64> = values.iter().map(|&(_, value)| value).collect();
            let s = ComponentStatistics::of(&plain)?;
            // A bound below zero says nothing of a value that never is, and
            // would lengthen the axis.
            let low = Some(s.mean - 2.0 * s.std).filter(|&low| may_be_negative || low >= 0.0);
            let two_sd = [low.unwrap_or(f64::NAN), s.mean + 2.0 * s.std];
            let mut histogram = Histogram::new(values, s.mean, two_sd);
            // The cache keeps it, so it keeps no room it does not use.
            histogram.bins.iter_mut().for_each(Vec::shrink_to_fit);
            Some(histogram)
        };
        let without = (NoColourResidualReason::ALL.into_iter())
            .map(|reason| {
                let holds = |view: &&ViewResidual| view.residual == Err(reason);
                (reason, views.iter().filter(holds).count())
            })
            .filter(|&(_, count)| count > 0)
            .collect();
        let max_level_stops = (views.chunk_by(|a, b| a.point == b.point))
            .filter_map(|views| {
                let levels = views.iter().filter_map(|view| view.residual.as_ref().ok());
                let largest = levels.map(|r| r.level_stops.abs()).reduce(f32::max)?;
                Some((views[0].point, largest))
            })
            .collect();
        Self {
            without,
            max_level_stops,
            level: histogram(|residual| residual.level_stops, true),
            chroma: histogram(|residual| residual.chroma_stops, false),
            views,
        }
    }

    /// Every view, those with no residual among them.
    pub(crate) fn views(&self) -> &[ViewResidual] {
        &self.views
    }

    /// Where the views of `point` are in [`Self::views`].
    pub(crate) fn of_point(&self, point: usize) -> Range<usize> {
        let start = self.views.partition_point(|v| (v.point as usize) < point);
        let count = self.views[start..].partition_point(|v| v.point as usize == point);
        start..start + count
    }

    /// The first view of `point` in `image`.
    pub(crate) fn view_of(&self, point: usize, image: usize) -> Option<usize> {
        self.of_point(point)
            .find(|&k| self.views[k].image as usize == image)
    }

    /// For each of `points`, which increase, the largest magnitude of the
    /// level residual of its views in stops, and NaN where none has one.
    pub(crate) fn max_level_stops_of(&self, points: &[u32]) -> Vec<f32> {
        let mut held = self.max_level_stops.iter().peekable();
        (points.iter())
            .map(|&point| {
                while held.next_if(|&&(of, _)| of < point).is_some() {}
                held.next_if(|&&(of, _)| of == point)
                    .map_or(f32::NAN, |&(_, largest)| largest)
            })
            .collect()
    }

    /// How many views have a residual.
    pub(crate) fn with_residual(&self) -> usize {
        let without: usize = self.without.iter().map(|&(_, count)| count).sum();
        self.views.len() - without
    }

    /// How many views have none for each reason, the reasons that hold of none
    /// left out.
    pub(crate) fn without_residual(&self) -> &[(NoColourResidualReason, usize)] {
        &self.without
    }
}

/// The colour residuals last computed for one node.
#[derive(Debug)]
struct Answer {
    node: ReconId,
    document: VersionSerial,
    residuals: Box<ColourResiduals>,
}

/// A run started, which may have ended since.
#[derive(Debug)]
struct Run {
    task: u64,
    node: ReconId,
    document: VersionSerial,
}

/// The colour residual cache: at most one answer per node, of one document
/// serial, and the runs that will bring the next.
#[derive(Debug, Default)]
pub(crate) struct ColourResidualCache {
    answers: Vec<Answer>,
    runs: Vec<Run>,
}

impl ColourResidualCache {
    /// The residuals last computed for `node`, with the document serial they
    /// are of.
    pub(crate) fn latest(&self, node: ReconId) -> Option<(VersionSerial, &ColourResiduals)> {
        let answer = self.answers.iter().find(|answer| answer.node == node)?;
        Some((answer.document, &*answer.residuals))
    }

    /// Keep `residuals` as the answer of `node`, in place of any it had.
    fn insert(&mut self, node: ReconId, document: VersionSerial, residuals: Box<ColourResiduals>) {
        self.forget_node(node);
        self.answers.push(Answer {
            node,
            document,
            residuals,
        });
    }

    /// Drop the residuals held for `node`: what closing the node does.
    pub(crate) fn forget_node(&mut self, node: ReconId) {
        self.answers.retain(|answer| answer.node != node);
    }

    /// Drop every answer: what closing every node does.
    pub(crate) fn clear(&mut self) {
        self.answers.clear();
    }
}

/// What a *Compute colour residuals* job hands back.
pub(crate) struct ColourResidualsRun {
    /// The document serial of the value the job read.
    document: VersionSerial,
    residuals: Box<ColourResiduals>,
}

/// A run for the version on show, as the Colour Model panel draws it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RunUnderWay {
    /// The task, which its *Cancel* stops.
    pub(crate) task: u64,
    /// How far along it is, or `None` while it waits for its queue.
    pub(crate) bar: Option<Bar>,
}

/// What the Colour Model panel's *Residuals* section shows of one node.
#[derive(Debug, Default)]
pub(crate) struct ResidualsState<'a> {
    /// Why the residuals of the version on show cannot be computed.
    pub(crate) refusal: Option<String>,
    /// The residuals last computed, with the document serial they are of.
    pub(crate) latest: Option<(VersionSerial, &'a ColourResiduals)>,
    /// The run under way for the version on show.
    pub(crate) run: Option<RunUnderWay>,
}

/// Why the colour residuals of `node` at its cursor cannot be computed, or
/// `None` where they can be.
pub(crate) fn colour_residuals_refusal(node: &SceneNode) -> Option<String> {
    let label = &node.label;
    match can_read_colour_residuals(node.recon(), None) {
        Ok(()) => None,
        Err(ColourResidualError::NotCalibrated) => Some(format!(
            "{label} has no colour residuals: no image is calibrated in its colour model. \
             Calibrate Colour Model fits one."
        )),
        Err(ColourResidualError::NoInlineKeypoints) => Some(format!(
            "{label} has no colour residuals: it stores no keypoints to read its views at. \
             Convert to Embedded Patches stores them."
        )),
        Err(error) => Some(format!("{label}: {error}")),
    }
}

/// Every view's residual in the value `edited`, its points named by their
/// indexes there.
fn read_views(
    edited: &sfmtool_core::EditedReconstruction,
    photographs: &sfmtool_core::camera::PhotographCache,
    progress: &Progress<'_>,
) -> Result<ColourResiduals, ColourResidualError> {
    let materialised = edited.has_edits().then(|| {
        let _phase = progress.phase("materialise");
        edited.materialize()
    });
    let recon = materialised
        .as_ref()
        .map_or(&*edited.base, |(value, _)| value);
    let pool = RegionPool::for_kernel_call();
    let read = colour_residuals(recon, photographs, None, &pool, progress);
    crate::state::edits::note_region_reads(progress, &pool);
    let read = read?;
    let _phase = progress.phase("bin the residuals");
    let indexes =
        (materialised.as_ref()).map(|(value, map)| map.inverse_dense(value.point_count() as u32));
    let views = read.iter().map(|view| ViewResidual {
        point: (indexes.as_ref()).map_or(view.point, |indexes| indexes[view.point as usize]),
        image: view.image,
        residual: view.residual,
    });
    Ok(ColourResiduals::new(views.collect()))
}

impl AppState {
    /// The colour residuals held for `node` at its cursor, or `None` where
    /// there are none for that version.
    pub(crate) fn colour_residuals(&self, node: ReconId) -> Option<&ColourResiduals> {
        let document = self.node(node)?.history.current_version().document_serial;
        let (of, residuals) = self.colour_residuals.latest(node)?;
        (of == document).then_some(residuals)
    }

    /// What the Colour Model panel's *Residuals* section shows of `node`.
    pub(crate) fn residuals_state(&self, node: ReconId) -> ResidualsState<'_> {
        let run = self.colour_residuals_run(node).map(|task| RunUnderWay {
            task,
            bar: (self.running_task(task))
                .map(|running| bar(&running.collector, &running.collector.live())),
        });
        ResidualsState {
            refusal: self.node(node).and_then(colour_residuals_refusal),
            latest: self.colour_residuals.latest(node),
            run,
        }
    }

    /// The task of the run under way for `node` at its cursor, running or
    /// waiting, and not one that has been asked to stop.
    pub(crate) fn colour_residuals_run(&self, node: ReconId) -> Option<u64> {
        let document = self.node(node)?.history.current_version().document_serial;
        let runs = self.colour_residuals.runs.iter();
        runs.filter(|run| run.node == node && run.document == document)
            .map(|run| run.task)
            .find(|&task| match self.task(task) {
                Some(TaskState::Running(running)) => !running.stopping(),
                Some(TaskState::Waiting(_)) => true,
                Some(TaskState::Finished(_)) | None => false,
            })
    }

    /// Queue *Compute colour residuals* on `node` for the version at its
    /// cursor, and answer with the task's id: that of the run under way for
    /// the version where there is one, since a second would read the same.
    ///
    /// Locks nothing and is not refused by a busy node, since it pushes no
    /// version. A busy slow queue makes it wait.
    pub(crate) fn start_colour_residuals(&mut self, node: ReconId) -> Result<u64, String> {
        if let Some(task) = self.colour_residuals_run(node) {
            return Ok(task);
        }
        let job = self.colour_residuals_job(node)?;
        let shown = self.node(node).expect("just read");
        let document = shown.history.current_version().document_serial;
        let label = shown.label.clone();
        let task = self.start_task(Operation::COMPUTE_COLOUR_RESIDUALS, Some(node), label, job)?;
        let mut runs = std::mem::take(&mut self.colour_residuals.runs);
        runs.retain(|run| {
            self.running_task(run.task).is_some() || self.waiting_task(run.task).is_some()
        });
        runs.push(Run {
            task,
            node,
            document,
        });
        self.colour_residuals.runs = runs;
        Ok(task)
    }

    /// The work *Compute colour residuals* does on `node`: the residuals of
    /// the value at its cursor now, from the photographs, handed back with
    /// that value's document serial. A photograph that cannot be read leaves
    /// its views without a residual rather than failing the run.
    pub(crate) fn colour_residuals_job(&self, node: ReconId) -> Result<Job, String> {
        let shown = self
            .node(node)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
        if let Some(why) = colour_residuals_refusal(shown) {
            return Err(why);
        }
        let document = shown.history.current_version().document_serial;
        let label = shown.label.clone();
        let edited = shown.edited().clone();
        let photographs = Arc::clone(&self.photographs);
        Ok(Box::new(move |progress: &Progress<'_>| {
            match read_views(&edited, &photographs, progress) {
                Ok(residuals) => Finished::ColourResiduals(Box::new(ColourResidualsRun {
                    document,
                    residuals: Box::new(residuals),
                })),
                Err(ColourResidualError::Cancelled) => Finished::Cancelled,
                Err(error) => Finished::Failed(format!(
                    "{} of {label}: {error}",
                    Operation::COMPUTE_COLOUR_RESIDUALS.name
                )),
            }
        }))
    }

    /// Land a *Compute colour residuals* run on the node at `index`: keep its
    /// answer, fill the track table's column with it, and give the row's
    /// sentence, which names the version where the
    /// cursor has left it.
    pub(crate) fn land_colour_residuals(
        &mut self,
        index: usize,
        run: ColourResidualsRun,
    ) -> String {
        let ColourResidualsRun {
            document,
            residuals,
        } = run;
        let node = &self.scene[index];
        let mut text = format!(
            "Computed the colour residuals of {}: {} of {} views",
            node.label,
            residuals.with_residual(),
            residuals.views().len()
        );
        if node.history.current_version().document_serial != document {
            text += &format!(", for {document}");
        }
        let id = node.id;
        self.colour_residuals.insert(id, document, residuals);
        self.supply_colour_residuals(id);
        text
    }
}
