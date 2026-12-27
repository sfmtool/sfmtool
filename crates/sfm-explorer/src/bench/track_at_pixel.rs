// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! *Create Track Here*: a track built at one pixel of a posed photograph, put
//! on the node's bench and committed, as one gesture.
//!
//! See `specs/gui/bench.md` section "Create Track Here". The track is core's
//! `sfmtool_core::bench::build_track_at_pixel` (`specs/core/bench/track-at-pixel.md`),
//! run on a worker through the background machinery. What this module adds is
//! what the viewer owns around it:
//!
//! - **the sources**: the node's index files, read only when they are
//!   `current`, so a member whose file is missing or stale refuses and names
//!   what it lacked;
//! - **the landing**: the track put on the bench as the focused item (one bench
//!   version), and then committed by [`AppState::commit_bench_track`], the step
//!   Track View's *Commit* button takes (one edit version), so an Undo takes
//!   back the point first and leaves the track on the bench;
//! - **the refusal**: one failed Action Log row in one sentence, the last
//!   member's stage and reason, with every member's refusal among the row's
//!   detail lines and the index files named when they were missing or stale.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use sfmtool_core::bench::{
    build_track_at_pixel, BenchItem, ClusterSeed, EditableTrack, MatchesClusters, MemberRefusal,
    StageRecord, TrackAtPixelError, TrackAtPixelOptions, TrackAtPixelReport, TrackAtPixelSources,
};
use sfmtool_core::features::kdforest::ImageKeypoints;
use sfmtool_core::progress::Progress;

use crate::action_log::{version_step_text, Actor, Kind};
use crate::background::{Finished, Job, Operation};
use crate::index_files::IndexFileState;
use crate::scene::{ImageRef, ReconId};
use crate::sift_index::{SiftIndex, SiftIndexHandle};
use crate::state::edits::{note_region_reads, DECODE_AND_STEP};
use crate::state::AppState;
use sfmtool_core::camera::sampler::RegionPool;

use super::Committed;

#[cfg(test)]
pub(crate) mod tests;

/// The Image Detail context-menu entry's label, which the tests aim at.
pub(crate) const CREATE_TRACK_HERE_LABEL: &str = "Create Track Here";

/// The pointer gesture that does the same at the clicked pixel, as the menu
/// entry shows it beside its label: the primary button with Control and Shift
/// held.
pub(crate) const CREATE_TRACK_HERE_SHORTCUT: &str = "Ctrl+Shift+Click";

/// Whether `modifiers` are the ones [`CREATE_TRACK_HERE_SHORTCUT`] names.
///
/// The physical Control key on every platform, `ctrl` rather than egui's
/// `command`, because the gesture is named for that key; Alt must be up, so a
/// chord with a third modifier is not read as this one.
pub(crate) fn is_create_track_chord(modifiers: egui::Modifiers) -> bool {
    modifiers.ctrl && modifiers.shift && !modifiers.alt
}

/// Why *Create Track Here* is greyed over an image with no pose.
pub(crate) const NOT_POSED: &str =
    "This image is not posed, so there is no ray through the pixel to build a track along.";

/// Why *Create Track Here* is greyed on a node whose observations are `.sift`
/// feature indexes: the commit it ends in writes keypoints inline, which only
/// an `embedded_patches` reconstruction stores.
pub(crate) const NOT_EMBEDDED_PATCHES: &str =
    "Creating a track commits it, and committing needs an embedded_patches reconstruction; \
     this one's observations are .sift features. Convert it to embedded patches first.";

/// One run's inputs and answer, carried home from the worker.
pub(crate) struct TrackAtPixelRun {
    /// The queried image, by its index in the node.
    pub(crate) image: u32,
    /// The queried pixel, in that image's own pixels.
    pub(crate) pixel: [f64; 2],
    /// The image's name, for the sentences.
    pub(crate) image_name: String,
    /// The image's name without its extension, which the label is minted
    /// from.
    pub(crate) image_stem: String,
    /// The label the caller named for the track, before the collision
    /// suffix, or `None` to mint one from the image stem and the pixel.
    pub(crate) label: Option<String>,
    /// What the node's index files lacked when the run started, or `None` when
    /// both were current.
    pub(crate) index_note: Option<String>,
    /// The track and how it was built, or every member's refusal in order.
    pub(crate) result: Result<(EditableTrack, TrackAtPixelReport), Vec<MemberRefusal>>,
}

/// What one *Create Track Here* left behind, which the wire answers with.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum CreatedTrack {
    /// Built, put on the bench as `item`, and committed.
    Committed {
        /// The bench item the track is, now seated on the point.
        item: String,
        /// The cascade member that built it.
        member: &'static str,
        /// The point the commit wrote.
        point: Committed,
    },
    /// Built and put on the bench as `item`, and the commit refused.
    NotCommitted {
        /// The bench item the track is.
        item: String,
        /// The cascade member that built it.
        member: &'static str,
        /// The failed row's sentence.
        why: String,
    },
    /// No member built a track.
    Refused {
        /// Each member's refusal, one line each, in the order they were tried.
        refusals: Vec<String>,
    },
}

/// One member's refusal as the detail line and the wire spell it.
fn refusal_line(refusal: &MemberRefusal) -> String {
    format!(
        "{} refused at {}: {}",
        refusal.member, refusal.stage, refusal.reason
    )
}

/// The in count, the median ZNCC with the stored bitmap the final gates judged and the
/// median middle ZNCC beside it, when the member got that far.
fn final_reading(stages: &[StageRecord]) -> Option<(usize, f64, f64)> {
    stages.iter().rev().find_map(|stage| match stage {
        StageRecord::Final {
            in_views,
            zncc_median,
            zncc_middle_median,
            ..
        } => Some((*in_views, *zncc_median, *zncc_middle_median)),
        _ => None,
    })
}

impl AppState {
    /// Why *Create Track Here* cannot run on `image`, or `None` when it can.
    ///
    /// What greys the Image Detail entry with its hover text and what the step
    /// and the wire refuse with, so the three say one thing. The index files
    /// are not asked about: two of the cascade's four members read neither
    /// file, so a node without them can still have a track built, and a run
    /// they would have helped says so in its own refusal.
    pub(crate) fn create_track_here_refusal(&self, image: ImageRef) -> Option<String> {
        if let Some(why) = self.posed_image_refusal(image) {
            return Some(why);
        }
        let node = self.node(image.recon)?;
        if node.edited().has_feature_indexes() {
            return Some(NOT_EMBEDDED_PATCHES.to_string());
        }
        None
    }

    /// Why a query at a pixel of `image` cannot run, or `None` when it can: the
    /// node busy or not loaded, no such image, or an image with no pose, which
    /// has no ray through the pixel.
    ///
    /// The part of [`Self::create_track_here_refusal`] that does not depend on
    /// committing, which *Find Nearby Tracks* shares
    /// ([`AppState::find_nearby_tracks_refusal`]).
    pub(crate) fn posed_image_refusal(&self, image: ImageRef) -> Option<String> {
        if let Some(why) = self.busy_refusal(image.recon) {
            return Some(why);
        }
        let Some(node) = self.node(image.recon) else {
            return Some(crate::state::NOT_LOADED.to_string());
        };
        let recon = node.recon();
        if image.index() >= recon.image_set.images.len() {
            return Some(format!(
                "{} has {} images; there is no image {}.",
                node.label,
                recon.image_set.images.len(),
                image.index()
            ));
        }
        if !recon.image_set.images[image.index()].is_posed() {
            return Some(NOT_POSED.to_string());
        }
        None
    }

    /// *Create Track Here* at `pixel` of `image`, from the Image Detail menu
    /// entry or its Control+Shift click: the job started, or one failed row in
    /// the refusal's words.
    pub(crate) fn create_track_here(&mut self, image: ImageRef, pixel: [f32; 2]) {
        let pixel = [f64::from(pixel[0]), f64::from(pixel[1])];
        // The refusal is already the log row `start_create_track_at_pixel`
        // writes, so there is nothing more to say here.
        let _ = self.start_create_track_at_pixel(image, pixel, None);
    }

    /// Build a track at `pixel` of `image` on a worker, then put it on the
    /// node's bench under `label` (or a label minted from the image and the
    /// pixel) and commit it when the worker comes home.
    ///
    /// What returns here is whether the run could **begin**. A refusal in
    /// front of the worker is one failed `Bench` row and no task; the run's own
    /// refusal, which is the cascade's, lands with the task.
    pub(crate) fn start_create_track_at_pixel(
        &mut self,
        image: ImageRef,
        pixel: [f64; 2],
        label: Option<&str>,
    ) -> Result<Option<u64>, String> {
        let lead = format!("Cannot create a track in {}: ", self.image_name(image));
        let outcome = self
            .create_track_at_pixel_job(image, pixel, label)
            .and_then(|job| {
                self.start_background_task(Operation::CREATE_TRACK_AT_PIXEL, image.recon, job)
                    .map(Some)
            })
            .map_err(|why| super::led(&lead, "Cannot create a track", why));
        if let Err(message) = &outcome {
            self.action_log.fail(Kind::Bench, message.clone());
        }
        outcome
    }

    /// The run as a closure that owns everything it reads.
    ///
    /// Crate-visible for the reason [`AppState::bench_evaluate_job`] is: the
    /// test that holds the operation's cancellable declaration to its claim
    /// runs the real work.
    ///
    /// **Only a `current` index file is handed over.** A file that is missing
    /// or stale is left out, so the member that reads it refuses and names what
    /// it lacked, and the note saying which files those were is taken now, as
    /// the run starts, for the refusal's sentence.
    pub(crate) fn create_track_at_pixel_job(
        &mut self,
        image: ImageRef,
        pixel: [f64; 2],
        label: Option<&str>,
    ) -> Result<Job, String> {
        if let Some(why) = self.create_track_here_refusal(image) {
            return Err(why);
        }
        let id = image.recon;
        let image_name = self.image_name(image);
        let camera = self
            .image_intrinsics(image)
            .ok_or_else(|| format!("{image_name} has no camera."))?;
        let (clamped, _) = sfmtool_core::bench::clamp_to_photograph(&camera, pixel);
        if clamped.is_some() {
            return Err(format!(
                "Cannot create a track at ({:.1}, {:.1}): that is not on the {}x{} photograph \
                 {image_name}.",
                pixel[0], pixel[1], camera.width, camera.height
            ));
        }
        // Looked for again as they are on disk now, so the states read below
        // are the node's as it stands.
        self.look_for_index_files(id);
        let index_note = self.index_files_note(id);
        let sift_index = (self.sift_index_state(id) == IndexFileState::Current)
            .then(|| self.sift_index(id).map(SiftIndex::handle))
            .flatten();
        let cluster_patches = (self.cluster_patches_state(id) == IndexFileState::Current)
            .then(|| self.cluster_patches(id).map(|file| file.path.clone()))
            .flatten();

        let node = self
            .node(id)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
        let recon = node.recon();
        let image_names: Vec<String> = recon
            .image_set
            .images
            .iter()
            .map(|row| row.name.clone())
            .collect();
        // Every image's `.sift` file, for the keypoints the constellation
        // member queries the index with; read on the worker, and only when
        // there is an index to query.
        let sift_files: Vec<PathBuf> = match sift_index {
            Some(_) => (0..image_names.len())
                .map(|i| recon.sift_path_for_image(i))
                .collect(),
            None => Vec::new(),
        };
        let edited = node.edited().clone();
        let image_stem = std::path::Path::new(&image_name)
            .file_stem()
            .map_or_else(|| image_name.clone(), |s| s.to_string_lossy().into_owned());
        let every: Vec<usize> = (0..image_names.len()).collect();
        let views = self.view_sources_for(id, &every)?;
        let plan = Plan {
            image: image.index() as u32,
            pixel,
            image_name,
            image_stem,
            label: label.map(str::to_string),
            index_note,
            sift_index,
            sift_files,
            cluster_patches,
            image_names,
        };
        Ok(Box::new(move |progress| {
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            let [p_decode, p_work] = progress.split(DECODE_AND_STEP);
            let decoded = match views.decode(&p_decode) {
                Ok(decoded) => decoded,
                Err(_) if progress.is_cancelled() => return Finished::Cancelled,
                Err(e) => {
                    return Finished::Failed(format!(
                        "Cannot create a track in {}: {e}",
                        plan.image_name
                    ))
                }
            };
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            run(plan, &edited, &decoded.views(), &p_work)
        }))
    }

    /// What the node's index files lack, as the clause a refusal carries, or
    /// `None` when both are current.
    ///
    /// Each file is named with the member that reads it, because that is why a
    /// person reading the refusal should care: the constellation member
    /// queries the SIFT index and the clusters member reads the cluster
    /// patches. It ends on what makes them, the first step missing
    /// ([`AppState::index_files_remedy`]).
    pub(crate) fn index_files_note(&self, id: ReconId) -> Option<String> {
        let index = match (self.sift_index(id), self.sift_index_look_error(id)) {
            (Some(_), _) => None,
            (None, Some(why)) => Some(format!(
                "{why}. The constellation member had no SIFT index to read."
            )),
            (None, None) => Some(
                "The workspace had no SIFT index of these images when the run started, so the \
                 constellation member had nothing to read."
                    .to_string(),
            ),
        };
        let patches = match self.cluster_patches_state(id) {
            IndexFileState::Current => None,
            IndexFileState::None => Some(
                "No cluster patches file is open, so the clusters member had nothing to read."
                    .to_string(),
            ),
            IndexFileState::Stale => Some(
                "The cluster patches file is out of date, so the clusters member did not read it."
                    .to_string(),
            ),
        };
        let mut sentences: Vec<String> = [index, patches].into_iter().flatten().collect();
        if sentences.is_empty() {
            return None;
        }
        sentences.push(self.index_files_remedy(id, "both"));
        Some(sentences.join(" "))
    }

    /// Land a finished run on the node at `index`: the track put on the bench
    /// and focused, one bench version, or the cascade's refusal.
    ///
    /// Gives back the row's outcome, what the wire will answer with, and, for
    /// a track that landed, the item to commit once the row is written: the
    /// commit is its own version and its own row, and it comes after this one
    /// because that is the order the two happened in.
    pub(crate) fn land_track_at_pixel(
        &mut self,
        index: usize,
        run: TrackAtPixelRun,
    ) -> (Result<String, String>, CreatedTrack, Option<String>) {
        let TrackAtPixelRun {
            image,
            pixel,
            image_name,
            image_stem,
            label,
            index_note,
            result,
        } = run;
        let at = format!("({:.1}, {:.1}) in {image_name}", pixel[0], pixel[1]);
        match result {
            Err(refusals) => {
                let last = refusals.last();
                let mut sentence = match last {
                    Some(last) => format!(
                        "Cannot create a track at {at}: every member refused; the last, {}, \
                         at {}: {}",
                        last.member, last.stage, last.reason
                    ),
                    None => format!("Cannot create a track at {at}: no member was asked"),
                };
                if let Some(note) = index_note {
                    sentence.push_str(". ");
                    sentence.push_str(&note);
                }
                let refusals = refusals.iter().map(refusal_line).collect();
                (Err(sentence), CreatedTrack::Refused { refusals }, None)
            }
            Ok((track, report)) => {
                let member = report.member.name();
                // The caller's label, or the one a cluster started at the same
                // pixel would take, so a person who knows one knows the other.
                let base = label.unwrap_or_else(|| {
                    ClusterSeed::from_pixel(image, image_stem, pixel, 1.0).label()
                });
                let bench = Arc::clone(self.scene[index].history.current_bench());
                let (next, item) = bench.put(&base, BenchItem::Track(Arc::new(track)));
                let version_label = format!("Created {item} at {at} with the {member} member");
                let mut text = version_label.clone();
                if let Some((in_views, zncc, middle)) = final_reading(&report.stages) {
                    let middle = Some(middle).filter(|m| m.is_finite());
                    text.push_str(&format!(
                        ": {in_views} observations in, median ZNCC {}",
                        crate::track_view::body::zncc_sentence(Some(zncc), middle)
                    ));
                }
                if !report.refusals.is_empty() {
                    let before: Vec<&str> =
                        report.refusals.iter().map(|r| r.member.name()).collect();
                    text.push_str(&format!(", after {} refused", before.join(", ")));
                }
                let node = &mut self.scene[index];
                let serial = node.history.push_bench(Arc::new(next), version_label);
                let parent = crate::state::edits::version_before(node, serial);
                let id = node.id;
                self.focus_put_item(id, &item);
                let placeholder = CreatedTrack::NotCommitted {
                    item: item.clone(),
                    member,
                    why: String::new(),
                };
                (
                    Ok(version_step_text(&text, parent, serial)),
                    placeholder,
                    Some(item),
                )
            }
        }
    }

    /// Commit the item a run just put on `id`'s bench, as `actor`, and say
    /// what became of it.
    ///
    /// Through [`AppState::commit_bench_track`], the step Track View's
    /// *Commit* takes, so the version, its `Edit` row, the selection of the
    /// written point and the item left seated on it are that step's own. A
    /// refusal is one failed `Edit` row and leaves the track on the bench.
    pub(crate) fn commit_created_track(
        &mut self,
        actor: Actor,
        id: ReconId,
        item: String,
        member: &'static str,
    ) -> CreatedTrack {
        let standing = self.action_log.actor();
        self.action_log.set_actor(actor);
        let created = match self.commit_bench_track(id, &item) {
            Ok(point) => CreatedTrack::Committed {
                item,
                member,
                point,
            },
            Err(why) => {
                let why = format!("{why}; it stays on the bench as {item}.");
                self.action_log.fail(Kind::Edit, why.clone());
                CreatedTrack::NotCommitted { item, member, why }
            }
        };
        self.action_log.set_actor(standing);
        created
    }
}

/// Everything the worker reads beside the views and the value, owned.
struct Plan {
    image: u32,
    pixel: [f64; 2],
    image_name: String,
    image_stem: String,
    label: Option<String>,
    index_note: Option<String>,
    /// The SIFT index, when it is current.
    sift_index: Option<SiftIndexHandle>,
    /// Every image's `.sift` path, in the node's order, when there is an index.
    sift_files: Vec<PathBuf>,
    /// The cluster-patches file, when it is current.
    cluster_patches: Option<PathBuf>,
    /// Every image's name, in the node's order, which the clusters are
    /// indexed onto.
    image_names: Vec<String>,
}

/// How the worker of this step and of *Find Nearby Tracks* divides what the
/// decode leaves of its bar, as weights for [`Progress::split`]: the reads of
/// the `.sift` files, the read of the cluster patches, and the cascade or the
/// find after them.
///
/// Which of the last two is the longer depends on the capture. On
/// `dino_dog_toy`'s 85 images with up to 2,500 features each, the dataset's
/// own setting, the read of the cluster patches took on average 12 percent of
/// the three stages' time in this step and 20 percent in *Find Nearby Tracks*
/// (a 4.5 MB file in 0.06 to 0.11 s), and with up to 30,000 features each 62
/// and 75 percent (36 MB in 1.0 to 1.4 s). Single runs vary widely around
/// these. The weights lie between the two inputs.
const READS_AND_STEP: [f32; 3] = [1.0, 4.0, 5.0];

/// The shares of `progress` for the reads of the `.sift` files, the read of
/// the cluster patches and the step after them ([`READS_AND_STEP`]). A read
/// that the run does not make gets no share, so the bar has no gap for it.
pub(super) fn split_reads_and_step<'a>(
    progress: &Progress<'a>,
    reads_sift: bool,
    reads_cluster_patches: bool,
) -> [Progress<'a>; 3] {
    let [sift, cluster_patches, step] = READS_AND_STEP;
    progress.split([
        if reads_sift { sift } else { 0.0 },
        if reads_cluster_patches {
            cluster_patches
        } else {
            0.0
        },
        step,
    ])
}

/// The clusters of the cluster-patches file at `path`, indexed onto the images
/// named `image_names`, or `None`, with a warning, when it does not read.
///
/// The reader reports nothing of its own, so the end of `progress`'s range is
/// reported here once the read is over.
pub(super) fn read_cluster_patches(
    path: &Path,
    image_names: &[String],
    progress: &Progress<'_>,
) -> Option<MatchesClusters> {
    let phase = progress.phase("read cluster patches");
    let names: Vec<&str> = image_names.iter().map(String::as_str).collect();
    let read = sfmtool_matches_format::read_matches(path)
        .map_err(|e| e.to_string())
        .and_then(|data| MatchesClusters::new(&data, &names).map_err(|e| e.to_string()));
    phase.set_fraction(1.0);
    match read {
        Ok(clusters) => Some(clusters),
        Err(e) => {
            sfmtool_core::progress_warn!(
                progress,
                "Cannot read the cluster patches {}: {e}",
                path.display()
            );
            None
        }
    }
}

/// Every image's `.sift` keypoints, in the order of `files`, or `None` when
/// `progress` was cancelled. A file that does not read is warned of and leaves
/// its image with no keypoints.
///
/// `progress` counts the files read, as `image`, over the whole of the range
/// it is given, and is checked for cancellation before each file. Core's
/// `read_sift_files`, which *Find Nearby Tracks* reads with, does not fit: it
/// stops at the first file that does not read, and reads the descriptors,
/// which the cascade has no use for.
fn read_keypoints(files: &[PathBuf], progress: &Progress<'_>) -> Option<Vec<ImageKeypoints>> {
    let total = files.len() as u64;
    let mut read = Vec::with_capacity(files.len());
    for path in files {
        progress.count(read.len() as u64, Some(total), "image");
        if progress.is_cancelled() {
            return None;
        }
        read.push(ImageKeypoints::read(path).unwrap_or_else(|e| {
            sfmtool_core::progress_warn!(
                progress,
                "{e}; that image has no keypoints to query with"
            );
            ImageKeypoints::default()
        }));
    }
    progress.count(total, Some(total), "image");
    Some(read)
}

/// The worker's half after the decode: read what the members need, run the
/// cascade, and hand back the track or every refusal.
fn run(
    plan: Plan,
    edited: &sfmtool_core::EditedReconstruction,
    views: &[sfmtool_core::patch::normal_refine::ProjectedImage<'_>],
    progress: &Progress<'_>,
) -> Finished {
    let [p_sift, p_clusters, p_build] = split_reads_and_step(
        progress,
        plan.sift_index.is_some(),
        plan.cluster_patches.is_some(),
    );
    let keypoints = if plan.sift_index.is_some() {
        let phase = p_sift.phase("read keypoints");
        read_keypoints(&plan.sift_files, &phase)
    } else {
        None
    };
    if progress.is_cancelled() {
        return Finished::Cancelled;
    }
    let clusters = plan
        .cluster_patches
        .as_ref()
        .and_then(|path| read_cluster_patches(path, &plan.image_names, &p_clusters));
    if progress.is_cancelled() {
        return Finished::Cancelled;
    }
    let sources = TrackAtPixelSources {
        sift_index: match (&plan.sift_index, &keypoints) {
            (Some(index), Some(keypoints)) => Some(index.source(keypoints)),
            _ => None,
        },
        clusters: clusters.as_ref(),
    };
    let pool = RegionPool::for_kernel_call();
    let result = build_track_at_pixel(
        edited,
        views,
        &pool,
        &sources,
        plan.image,
        plan.pixel,
        &TrackAtPixelOptions::default(),
        &p_build,
    );
    note_region_reads(progress, &pool);
    let result = match result {
        Ok(built) => Ok(built),
        Err(TrackAtPixelError::Cancelled) => return Finished::Cancelled,
        Err(TrackAtPixelError::Refused { refusals }) => {
            // Every member's refusal among the row's detail lines, which is
            // where a person expanding the failed row reads them.
            for refusal in &refusals {
                sfmtool_core::progress_warn!(progress, "{}", refusal_line(refusal));
            }
            Err(refusals)
        }
        Err(e) => {
            return Finished::Failed(format!(
                "Cannot create a track at ({:.1}, {:.1}) in {}: {e}",
                plan.pixel[0], plan.pixel[1], plan.image_name
            ))
        }
    };
    Finished::TrackAtPixel(Box::new(TrackAtPixelRun {
        image: plan.image,
        pixel: plan.pixel,
        image_name: plan.image_name,
        image_stem: plan.image_stem,
        label: plan.label,
        index_note: plan.index_note,
        result,
    }))
}
