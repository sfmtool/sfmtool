// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Opening a file: a background task that reads the `.sfmr`, fills in what it
//! does not carry for display, and hands the GUI thread a node to append.
//!
//! See `specs/gui/background-tasks.md` section "Opening a file". File > Open,
//! a file dropped on the window, a path on the command line and the MCP
//! `open_reconstruction` tool all start the same [`Operation::OPEN`] task.
//! For each file it runs, on the worker:
//!
//! - **the read**, `SfmrReconstruction::load`, whose `read`, `derive` and
//!   `keypoints` stages nest under the file's `open` phase;
//! - **`thumbnails`**, for a file that carries none: every row built at once
//!   ([`DisplayThumbnails::build`]), from the image's verified `.sift` first
//!   and its photograph second, held by the node and never by the value; the
//!   row of an out-of-core photograph whose mipmap is not current is the grey
//!   placeholder, awaiting its mipmap, and one whose mipmap the patch bitmaps
//!   below made is filled in after the `mipmaps` stage;
//! - **`patch bitmaps`**, for a file with patch frames and inline keypoints but
//!   no bitmaps: every photograph read through the viewer's photograph cache
//!   ([`AppState::photographs`], so the panels and later operations find them
//!   decoded), then every patch's bitmap rendered at its stored frame and
//!   keypoints by the render `sfm xform --add-patch-bitmaps` runs
//!   ([`render_patch_bitmap_column`], whose bitmaps `sfm web-export` also
//!   renders): each point from the reference observation the file stores for
//!   it, and a point the file stores at `-1` from the observation the
//!   reference-view rule picks. The column goes into the value marked
//!   [`sfmtool_core::PointSet::patch_bitmaps_for_display`], and each pick the
//!   render made for a point at `-1` goes into the value's references, marked
//!   [`sfmtool_core::PointSet::display_only_references`]. The bench, the edits
//!   and Track View read the bitmaps and references as they would a file's
//!   own, so each marks the row a display bitmap is the tile of, while no save
//!   writes the bitmaps or the display picks (a save writes the file's `-1`
//!   for those) and no content hash covers them;
//! - **`mipmaps`**, for a file with a photograph in a workspace whose file
//!   reads: each such photograph's layout read into the
//!   photograph cache ([`not_current`]), keeping the out-of-core ones whose
//!   mipmaps are not current.
//!
//! The GUI thread then appends one node per file, in the order asked for
//! ([`AppState::append_opened`]), and puts each node's photographs that need
//! mipmaps on *Build mipmaps*' list ([`AppState::queue_opened_mipmaps`]).

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use rayon::prelude::*;
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::camera::{PhotographCache, PhotographReadError};
use sfmtool_core::patch::display_bitmaps::render_patch_bitmap_column;
use sfmtool_core::patch::stored_bitmap::PatchBitmapColumn;
use sfmtool_core::progress::{Cancelled, Progress};
use sfmtool_core::progress_note;
use sfmtool_core::workspace::find_workspace_for_path;
use sfmtool_core::SfmrReconstruction;

use crate::action_log::{Actor, Kind};
use crate::background::{Finished, Job, Operation};
use crate::display_thumbnails::{filled_row, DisplayThumbnails};
use crate::scene::{ReconId, SceneNode};

use super::build_mipmaps::{in_mipmap_workspaces, not_current};
use super::AppState;

#[cfg(test)]
pub(crate) mod tests;

/// One file an open was asked for, and what became of it.
pub(crate) struct OpenedFile {
    /// The path as it was asked for.
    pub(crate) path: PathBuf,
    /// The value read and filled in, or the sentence saying why it was not.
    pub(crate) outcome: Result<Loaded, String>,
}

/// A file read and made ready to show.
pub(crate) struct Loaded {
    /// The value, carrying the file's own content hash. Its patch bitmap
    /// column, when the open rendered one, is marked for display.
    pub(crate) recon: SfmrReconstruction,
    /// The thumbnails the open built for a file that carries none. `None` for
    /// a file with its own, whose node shares that column, and for one where
    /// neither a `.sift` nor a photograph could supply a single row.
    pub(crate) display_thumbnails: Option<Arc<DisplayThumbnails>>,
    /// The out-of-core photographs whose mipmaps are not current, in image
    /// order, which *Build mipmaps* is to make once the node is appended.
    /// Empty when no photograph is out of core.
    pub(crate) mipmaps: Vec<PathBuf>,
}

/// Why a file's open stopped short of a value.
pub(crate) enum Stop {
    /// The task was asked to stop.
    Cancelled,
    /// The file could not be read, in the words the Action Log shows.
    Failed(String),
}

impl From<Cancelled> for Stop {
    fn from(_: Cancelled) -> Self {
        Stop::Cancelled
    }
}

impl AppState {
    /// Start opening `paths`, in order, as one background task.
    ///
    /// Answers with the task's id. An open runs from the fast queue, and one
    /// started while that queue runs another task waits behind it. Refused
    /// without starting anything when a path is not one an open can read
    /// ([`refused_before_read`]): a path that is missing, a directory, or a
    /// file that is neither named `.sfmr` nor a ZIP archive. **Nothing is
    /// logged here**: the caller phrases a refusal in its own vocabulary, and
    /// the task's own row is written when it lands.
    pub(crate) fn start_open(&mut self, paths: Vec<PathBuf>) -> Result<u64, String> {
        if paths.is_empty() {
            return Err("There is no file to open.".to_string());
        }
        if let Some(refusal) = paths.iter().find_map(|path| refused_before_read(path)) {
            return Err(refusal);
        }
        let label = match paths.as_slice() {
            [path] => crate::scene::label_for_path(path),
            many => format!("{} files", many.len()),
        };
        self.start_task(
            Operation::OPEN,
            None,
            label,
            open_job(paths, Arc::clone(&self.photographs)),
        )
    }

    /// Open `paths` for the File menu, a drop on the window and the command
    /// line: every path [`Self::start_open`] would refuse is a failed row of
    /// its own, and the rest open as one task.
    ///
    /// The difference from [`Self::start_open`] is only who writes the
    /// refusals. A person who picked five files, one of them since deleted,
    /// asked for the other four as well.
    pub(crate) fn open_files(&mut self, paths: Vec<PathBuf>) {
        let mut found = Vec::with_capacity(paths.len());
        for path in paths {
            match refused_before_read(&path) {
                Some(message) => self.action_log.fail(Kind::File, message),
                None => found.push(path),
            }
        }
        if found.is_empty() {
            return;
        }
        if let Err(message) = self.start_open(found) {
            self.action_log.fail(Kind::File, message);
        }
    }

    /// Open the files dropped on the window since the last frame, as File ▸
    /// Open opens the files picked in its dialog ([`Self::open_files`]), and
    /// empty `dropped`.
    ///
    /// Returns whether there was a drop to open. Each `.sfmr` file appends a
    /// node, and a photograph, a directory or a missing path is refused on a
    /// failed row of its own.
    pub(crate) fn open_dropped(&mut self, dropped: &mut Vec<PathBuf>) -> bool {
        if dropped.is_empty() {
            return false;
        }
        self.open_files(std::mem::take(dropped));
        true
    }

    /// Append each file an open read as a node, in order, and write a failed
    /// row, as `actor`, for each it could not.
    ///
    /// Returns the nodes made and, when no file was read, the last refusal,
    /// which the task ends with: a one-file open that failed is then one failed
    /// row rather than two.
    pub(crate) fn append_opened(
        &mut self,
        files: Vec<OpenedFile>,
        actor: Actor,
    ) -> (Vec<ReconId>, Option<String>) {
        let any_read = files.iter().any(|file| file.outcome.is_ok());
        let mut made = Vec::new();
        let mut refusals = Vec::new();
        for OpenedFile { path, outcome } in files {
            match outcome {
                Ok(Loaded {
                    recon,
                    display_thumbnails,
                    mipmaps,
                }) => {
                    log::info!(
                        "Loaded {} points, {} images from {}",
                        recon.point_count(),
                        recon.image_count(),
                        path.display()
                    );
                    let mut node = SceneNode::from_path(&path, recon);
                    if display_thumbnails.is_some() {
                        node.display_thumbnails = display_thumbnails;
                    }
                    made.push(self.append_node(node));
                    self.queue_opened_mipmaps(mipmaps);
                }
                Err(message) => {
                    log::error!("{message}");
                    refusals.push(message);
                }
            }
        }
        let last_refusal = if any_read { None } else { refusals.pop() };
        let standing = self.action_log.actor();
        self.action_log.set_actor(actor);
        for message in refusals {
            self.action_log.fail(Kind::File, message);
        }
        self.action_log.set_actor(standing);
        (made, last_refusal)
    }
}

/// The Action Log sentence of an open that made `made`: each node's label, as
/// the tree shows it once deduplicated, and the path it came from.
pub(crate) fn opened_sentence(state: &AppState, made: &[ReconId]) -> String {
    let parts: Vec<String> = made
        .iter()
        .filter_map(|&id| state.node(id))
        .map(|node| {
            let path = node
                .path
                .as_ref()
                .map(|path| path.display().to_string())
                .unwrap_or_default();
            format!("{} from {path}", node.label)
        })
        .collect();
    format!("Opened {}", parts.join("; "))
}

/// The refusal for a path an open is not to read, or `None` for one it is.
///
/// A missing path, a directory and anything else that is not a file are
/// refused, and so is a file that is neither named `.sfmr` nor starts as a ZIP
/// archive, such as a photograph, which the reader would refuse with a
/// ZIP error that says nothing of what the viewer opens. The refusal says that
/// the viewer opens `.sfmr` reconstruction files, and either names the ones a
/// directory holds or says how to make one from photographs. A file named
/// `.sfmr`, or one that starts as a ZIP archive, is left to the reader, so a
/// damaged reconstruction file is refused with the reader's own error.
fn refused_before_read(path: &Path) -> Option<String> {
    let shown = path.display();
    let meta = match std::fs::metadata(path) {
        Ok(meta) => meta,
        Err(e) => return Some(format!("Failed to load {shown}: {e}")),
    };
    if meta.is_dir() {
        let held = sfmr_files_in(path);
        let rest = if held.is_empty() {
            format!(
                "SfM Explorer opens .sfmr reconstruction files, and it holds none. {}",
                how_to_make_one(path)
            )
        } else {
            format!(
                "SfM Explorer opens .sfmr reconstruction files, and it holds {}: {}.",
                held.len(),
                listed(&held)
            )
        };
        return Some(format!("Failed to load {shown}: it is a directory. {rest}"));
    }
    if !meta.is_file() {
        return Some(format!("Failed to load {shown}: it is not a file"));
    }
    if has_sfmr_extension(path) || starts_as_zip(path) {
        return None;
    }
    Some(format!(
        "Failed to load {shown}: it is not a .sfmr reconstruction file, which is what \
         SfM Explorer opens. {}",
        how_to_make_one(photographs_beside(path))
    ))
}

/// The directory of the photograph at `path`, as a command run in the viewer's
/// current directory names it: `.` for a bare file name, whose parent is the
/// empty path.
fn photographs_beside(path: &Path) -> &Path {
    match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    }
}

/// The sentence saying how to make a reconstruction of the photographs in
/// `dir` with the command line: a solve, which extracts the features it needs,
/// after `sfm ws init` when `dir` is in no workspace. A workspace is found as
/// `sfm solve` finds it ([`find_workspace_for_path`]), and `sfm ws init`
/// refuses a directory that is in one, so it is not suggested there.
fn how_to_make_one(dir: &Path) -> String {
    let shown = dir.display();
    let arg = shell_word(&shown.to_string());
    let solve = format!("`sfm solve --incremental {arg}`");
    if find_workspace_for_path(dir).is_some() {
        format!("To make one from the photographs in {shown}, run {solve}.")
    } else {
        format!(
            "To make one from the photographs in {shown}, run `sfm ws init {arg}` and then \
             {solve}."
        )
    }
}

/// `text` as one word of a shell command: as it is when it holds only letters,
/// digits and `-_./:+,=@%`, and in double quotes otherwise, so a path with a
/// space or a backslash stays one word in bash, PowerShell and cmd. A Windows
/// path is always quoted, since Git Bash drops an unquoted backslash. Double
/// quotes do not stop bash or PowerShell from expanding `$` or a backtick, bash
/// from expanding `!`, or cmd from expanding `%NAME%`, so a path holding one of
/// those may still be expanded.
fn shell_word(text: &str) -> String {
    let plain = !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_alphanumeric() || "-_./:+,=@%".contains(c));
    if plain {
        text.to_string()
    } else {
        format!("\"{text}\"")
    }
}

/// Whether `path`'s extension is `sfmr`, in any case.
fn has_sfmr_extension(path: &Path) -> bool {
    path.extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("sfmr"))
}

/// Whether the file at `path` starts with a ZIP local file header, as every
/// `.sfmr` does. `true` when it cannot be read, so the reader reports why.
fn starts_as_zip(path: &Path) -> bool {
    use std::io::Read;
    let mut head = [0u8; 4];
    match std::fs::File::open(path).and_then(|mut file| file.read_exact(&mut head)) {
        Ok(()) => head == *b"PK\x03\x04",
        Err(e) => e.kind() != std::io::ErrorKind::UnexpectedEof,
    }
}

/// The names of the `.sfmr` files directly in `dir`, sorted. Empty when it
/// cannot be listed.
fn sfmr_files_in(dir: &Path) -> Vec<String> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut names: Vec<String> = entries
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|path| has_sfmr_extension(path) && path.is_file())
        .filter_map(|path| path.file_name().map(|n| n.to_string_lossy().into_owned()))
        .collect();
    names.sort();
    names
}

/// The first three of `names`, and how many more there are.
fn listed(names: &[String]) -> String {
    const SHOWN: usize = 3;
    let mut text = names[..names.len().min(SHOWN)].join(", ");
    if names.len() > SHOWN {
        text.push_str(&format!(" and {} more", names.len() - SHOWN));
    }
    text
}

/// The work of one open: each path read and filled in, in order, each under an
/// equal share of the bar. The photographs a patch bitmap render decodes go
/// into `photographs`.
pub(crate) fn open_job(paths: Vec<PathBuf>, photographs: Arc<PhotographCache>) -> Job {
    Box::new(move |progress| {
        let n = paths.len();
        let mut files = Vec::with_capacity(n);
        for (path, share) in paths.into_iter().zip(progress.split_evenly(n)) {
            if progress.is_cancelled() {
                return Finished::Cancelled;
            }
            let mut phase = share.phase("open");
            if n > 1 {
                progress_note!(phase, "{}", path.display());
            }
            match load_for_display(&path, &photographs, &phase) {
                Ok(loaded) => files.push(OpenedFile {
                    path,
                    outcome: Ok(loaded),
                }),
                Err(Stop::Cancelled) => return Finished::Cancelled,
                Err(Stop::Failed(message)) => files.push(OpenedFile {
                    path,
                    outcome: Err(message),
                }),
            }
        }
        Finished::Opened(files)
    })
}

/// Read `path` and fill in what it does not carry for display.
pub(crate) fn load_for_display(
    path: &Path,
    photographs: &PhotographCache,
    progress: &Progress<'_>,
) -> Result<Loaded, Stop> {
    let [read, rest] = progress.split([1.0, 9.0]);
    // The reader's error names the file.
    let mut recon =
        SfmrReconstruction::load(path, &read).map_err(|e| Stop::Failed(e.to_string()))?;
    read.set_fraction(1.0);
    progress.check_cancel()?;

    let wants_thumbnails = recon.image_set.thumbnails_y_x_rgb.is_none();
    let wants_bitmaps = recon.point_set.patch_u_halfvec_xyz.is_some()
        && recon.point_set.patch_bitmaps_y_x_rgba.is_none()
        && recon.keypoints_xy().is_some();
    // Only a photograph in a workspace can be out of core, so an open of a
    // reconstruction in none reads no photograph's header for it.
    let mipmap_candidates = in_mipmap_workspaces(&recon);
    // Weighed by what each costs: a thumbnail is mostly a `.sift` read, a
    // bitmap column is a decode of every photograph and a render per point,
    // and a mipmap check is a header and a small file read.
    let [thumbnails, bitmaps, mipmaps_share] = rest.split([
        if wants_thumbnails { 1.0 } else { 0.0 },
        if wants_bitmaps { 8.0 } else { 0.0 },
        if mipmap_candidates.is_empty() {
            0.0
        } else {
            0.5
        },
    ]);

    let mut display_thumbnails = None;
    if wants_thumbnails {
        let mut phase = thumbnails.phase("thumbnails");
        let (display, from) = DisplayThumbnails::build(&recon, photographs, &phase)?;
        let awaiting = if from.awaiting > 0 {
            format!(", {} awaiting their mipmaps", from.awaiting)
        } else {
            String::new()
        };
        progress_note!(
            phase,
            "{} from .sift files, {} from photographs, {} placeholders{awaiting}",
            from.sift,
            from.photographs,
            from.placeholders
        );
        display_thumbnails = display;
    }
    if wants_bitmaps {
        let phase = bitmaps.phase("patch bitmaps");
        let rendered = render_patch_bitmaps(&recon, photographs, &phase).map_err(|e| match e {
            PhotographReadError::Cancelled => Stop::Cancelled,
            e => Stop::Failed(format!(
                "Failed to render the patch bitmaps of {}: a photograph could not be read: {e}",
                path.display()
            )),
        })?;
        if let Some(column) = rendered {
            recon.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(column.bitmaps));
            recon.point_set.patch_bitmaps_for_display = true;
            // The render read the file's references, so a point with one
            // comes back with it unchanged. A point at -1 comes back with the
            // rule's pick, which the bench and Track View read so they mark
            // the row its display bitmap is the tile of; the mark keeps a save
            // writing -1 for it, as the display bitmaps are not saved either.
            let stored = recon.point_set.reference_observations.as_deref();
            let marks = column
                .reference_observations
                .iter()
                .enumerate()
                .map(|(p, &r)| r >= 0 && stored.is_none_or(|s| s[p] < 0))
                .collect();
            recon.point_set.display_only_references = Some(marks);
            recon.point_set.reference_observations = Some(column.reference_observations);
        }
    }
    // After the bitmaps, whose reads make the mipmaps they need.
    let mut mipmaps = Vec::new();
    if !mipmap_candidates.is_empty() {
        let mut phase = mipmaps_share.phase("mipmaps");
        mipmaps = not_current(&mipmap_candidates, photographs, &phase)?;
        progress_note!(
            phase,
            "{} of {} photographs need their mipmaps made",
            mipmaps.len(),
            mipmap_candidates.len()
        );
    }
    // A row the thumbnails left awaiting a mipmap that is current now (the
    // patch bitmaps' reads, or another task's, made it) is not on the list
    // *Build mipmaps* answers from, so it is filled in here.
    let filled = display_thumbnails.as_ref().and_then(|display| {
        let waiting: HashSet<&Path> = mipmaps.iter().map(PathBuf::as_path).collect();
        let made: Vec<PathBuf> = display
            .awaiting()
            .filter(|path| !waiting.contains(path))
            .map(Path::to_path_buf)
            .collect();
        let rows: Vec<_> = made
            .into_par_iter()
            .map(|path| {
                let row = filled_row(&path, photographs);
                (path, row)
            })
            .collect();
        display.with_rows(&rows)
    });
    if let Some(filled) = filled {
        display_thumbnails = Some(Arc::new(filled));
    }
    progress.set_fraction(1.0);
    Ok(Loaded {
        recon,
        display_thumbnails,
        mipmaps,
    })
}

/// Render `recon`'s patch bitmaps at its stored frames and keypoints, moving
/// nothing, with the reference observation each row is the render of
/// ([`render_patch_bitmap_column`]: the stored reference where there is one,
/// the rule's pick where it is `-1`), reading the photographs through
/// `photographs`. The open keeps the column for display only, marking the
/// picks as display-only, and the conversion worker keeps it as a stored
/// column with its references. `Ok(None)` when not one photograph could be
/// read, since a column of zero rows would draw nothing.
///
/// The first read of a photograph that failed is the error, and
/// [`PhotographReadError::Cancelled`] when `progress` was cancelled.
pub(super) fn render_patch_bitmaps(
    recon: &SfmrReconstruction,
    photographs: &PhotographCache,
    progress: &Progress<'_>,
) -> Result<Option<PatchBitmapColumn>, PhotographReadError> {
    render_patch_bitmap_column(recon, photographs, &RegionPool::for_kernel_call(), progress)
}

#[cfg(test)]
impl AppState {
    /// Open `path` and drive the task to its end, the way the frames would:
    /// the node it made, or the refusal it ended with.
    pub(crate) fn open_now(&mut self, path: &Path) -> Result<ReconId, String> {
        let task = self.start_open(vec![path.to_path_buf()])?;
        self.finish_background_task(task);
        let last = self.finished_task(task).expect("the open just finished");
        match &last.outcome {
            Ok(_) => last
                .opened
                .ok_or_else(|| "the open made no node".to_string()),
            Err(message) => Err(message.clone()),
        }
    }
}
