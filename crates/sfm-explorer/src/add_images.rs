// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A reconstruction row's `Add Images...`: the workspace's photographs the node
//! does not hold yet, listed with the camera each would be read through, and
//! the chosen ones appended as unposed images on a worker.
//!
//! The edit itself, and the rule that chooses each photograph's camera, are
//! [`sfmtool_core::reconstruction::add_images`]. What stays here is the
//! viewer's share: when the entry is greyed and why, which photographs the
//! dialog offers, the dialog and its state, the background job, and the
//! Action Log sentence. See `specs/gui/edits/add-images.md`.

use std::cmp::Ordering;
use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use eframe::egui;
use sfmtool_archive_io::{compare_image_names, validate_image_name};
use sfmtool_core::camera::image::image_dimensions;
use sfmtool_core::reconstruction::add_images::{
    add_images, choose_camera, AddImagesError, CameraChoice, ImageToAdd,
};
use sfmtool_core::workspace::{
    has_photograph_extension, is_photograph_file_name, PHOTOGRAPH_EXTENSIONS,
};
use sfmtool_core::{ObservationSource, SfmrReconstruction};

use crate::background::{Finished, Job, Operation};
use crate::document::PointMap;
use crate::measurement_scale_prompt::sentence;
use crate::scene::ReconId;
use crate::state::AppState;

#[cfg(test)]
pub(crate) mod tests;

/// What the entry is called, in the menu and in the tests that aim at it.
pub(crate) const ADD_IMAGES: &str = "Add Images...";

/// The extensions of [`PHOTOGRAPH_EXTENSIONS`], the files the dialog lists as
/// photographs, as a sentence names them: `.png, .jpg, .jpeg, .tif, .tiff or .bmp`.
fn photograph_extensions_text() -> String {
    match PHOTOGRAPH_EXTENSIONS.split_last() {
        Some((last, [])) => last.to_string(),
        Some((last, rest)) => format!("{} or {last}", rest.join(", ")),
        None => String::new(),
    }
}

/// Why `Add Images` is greyed when nothing is checked.
pub(crate) const NOTHING_CHECKED: &str = "Check the images to add.";

/// The most rows the dialog's list shows before it scrolls.
const LIST_MAX_HEIGHT: f32 = 320.0;

/// `error` as a sentence, as the dialog, the Action Log and the wire show it:
/// capitalised as [`sentence`] does, except where it begins with the image
/// name it is about, which keeps its spelling; a full stop at the end either
/// way.
pub(crate) fn error_sentence(error: &AddImagesError) -> String {
    let text = error.to_string();
    let name = match error {
        AddImagesError::AlreadyPresent { name }
        | AddImagesError::Repeated { name }
        | AddImagesError::Photograph { name, .. }
        | AddImagesError::UnknownCamera { name, .. }
        | AddImagesError::CameraSize { name, .. }
        | AddImagesError::AmbiguousCamera { name, .. }
        | AddImagesError::NoCameraOfSize { name, .. } => Some(name.as_str()),
        _ => None,
    };
    match name {
        Some(name) if text.starts_with(name) => match text.ends_with('.') {
            true => text,
            false => format!("{text}."),
        },
        _ => sentence(text),
    }
}

/// Why `recon` cannot take any image, or `None`: the core edit's refusals of
/// the whole reconstruction, asked before the gesture rather than after, in
/// the edit's own words.
pub(crate) fn node_refusal(recon: &SfmrReconstruction) -> Option<String> {
    let error = if recon.image_set.rig_frame_data.is_some() {
        AddImagesError::Rig
    } else if !matches!(
        recon.point_set.observations,
        ObservationSource::EmbeddedPatches { .. }
    ) {
        AddImagesError::SiftFiles
    } else if recon.workspace_dir.as_os_str().is_empty() {
        AddImagesError::NoWorkspace
    } else {
        return None;
    };
    Some(error_sentence(&error))
}

/// The directories, relative to the workspace, that `recon`'s image names are
/// in, each once and in order; `""` for the workspace directory itself.
pub(crate) fn image_directories(recon: &SfmrReconstruction) -> Vec<String> {
    recon
        .image_set
        .images
        .iter()
        .map(|image| match image.name.rsplit_once('/') {
            Some((directory, _)) => directory.to_string(),
            None => String::new(),
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// One photograph the dialog offers.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Candidate {
    /// Its image name, relative to the workspace.
    pub(crate) name: String,
    /// Its width and height from its header, or why the header could not be
    /// read.
    pub(crate) size: Result<(u32, u32), String>,
    /// The camera the rule chooses for it, `None` where its size is unknown.
    pub(crate) choice: Option<CameraChoice>,
}

impl Candidate {
    /// The photograph `name` in `recon`'s workspace, its header read and its
    /// camera chosen. Decodes no pixel.
    pub(crate) fn of(recon: &SfmrReconstruction, name: String) -> Self {
        let path = recon.workspace_dir.join(&name);
        let size = image_dimensions(&path)
            .map_err(|e| format!("The header of {} cannot be read: {e}.", path.display()));
        let choice = size
            .as_ref()
            .ok()
            .map(|&(w, h)| choose_camera(&recon.image_set, &name, w, h));
        Self { name, size, choice }
    }

    /// Why this photograph cannot be added at all, or `None`: its header
    /// cannot be read, or no camera of the reconstruction is its size.
    pub(crate) fn refusal(&self) -> Option<String> {
        match (&self.size, &self.choice) {
            (Err(why), _) => Some(why.clone()),
            (Ok((w, h)), Some(CameraChoice::NoCameraOfSize)) => {
                Some(error_sentence(&AddImagesError::NoCameraOfSize {
                    name: self.name.clone(),
                    photograph_size: (*w, *h),
                }))
            }
            _ => None,
        }
    }
}

/// The photographs in `recon`'s own image directories that it does not hold,
/// in the image name order: each file directly in one of those directories
/// whose name [`is_photograph_file_name`] accepts, which a drawing of `sfm
/// sift --draw` is not, and whose name is an image name. Reads each one's
/// header, and no pixel.
pub(crate) fn list_candidates(recon: &SfmrReconstruction) -> Vec<Candidate> {
    let present: HashSet<&str> = recon
        .image_set
        .images
        .iter()
        .map(|image| image.name.as_str())
        .collect();
    let mut names = Vec::new();
    for directory in image_directories(recon) {
        let Ok(entries) = std::fs::read_dir(recon.workspace_dir.join(&directory)) else {
            continue;
        };
        for entry in entries.flatten() {
            let Ok(file_name) = entry.file_name().into_string() else {
                continue;
            };
            if !is_photograph_file_name(&file_name) || !entry.path().is_file() {
                continue;
            }
            let name = if directory.is_empty() {
                file_name
            } else {
                format!("{directory}/{file_name}")
            };
            if !present.contains(name.as_str()) && validate_image_name(&name).is_ok() {
                names.push(name);
            }
        }
    }
    names.sort_by(|a, b| compare_image_names(a, b));
    names
        .into_iter()
        .map(|name| Candidate::of(recon, name))
        .collect()
}

/// The image name of the file at `path`, chosen with `Browse...`: its path
/// relative to `recon`'s workspace directory. Refused for a file outside the
/// workspace, one that is not a photograph by its extension, a name that is
/// not an image name, and an image the reconstruction already holds. A file
/// named like a drawing of `sfm sift --draw` is taken, since it was chosen.
pub(crate) fn browsed_name(recon: &SfmrReconstruction, path: &Path) -> Result<String, String> {
    let workspace = &recon.workspace_dir;
    let outside = || {
        format!(
            "{} is not inside the workspace directory {}, and an image is named by its path \
             inside it.",
            path.display(),
            workspace.display()
        )
    };
    let file = path
        .canonicalize()
        .map_err(|e| format!("{}: {e}.", path.display()))?;
    let root = workspace.canonicalize().map_err(|_| outside())?;
    let relative = file.strip_prefix(&root).map_err(|_| outside())?;
    let parts: Option<Vec<&str>> = relative
        .components()
        .map(|c| c.as_os_str().to_str())
        .collect();
    let name = parts
        .ok_or_else(|| format!("{} is not a UTF-8 path.", path.display()))?
        .join("/");
    if !has_photograph_extension(&name) {
        return Err(format!(
            "{} is not a {} file.",
            path.display(),
            photograph_extensions_text()
        ));
    }
    validate_image_name(&name).map_err(|reason| {
        error_sentence(&AddImagesError::InvalidName {
            name: name.clone(),
            reason,
        })
    })?;
    if recon
        .image_set
        .images
        .iter()
        .any(|image| image.name == name)
    {
        return Err(error_sentence(&AddImagesError::AlreadyPresent { name }));
    }
    Ok(name)
}

/// `Added 3 images to bull, without poses`: what one run did, as the Action
/// Log says it.
pub(crate) fn outcome_text(label: &str, count: usize) -> String {
    let images = if count == 1 { "image" } else { "images" };
    format!("Added {count} {images} to {label}, without poses")
}

/// The version's label in the Edit History panel.
pub(crate) fn version_label(count: usize) -> String {
    let images = if count == 1 { "image" } else { "images" };
    format!("Added {count} {images}")
}

/// One row of the dialog: a photograph, whether it is checked, and the camera
/// it will be read through.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Row {
    /// The photograph.
    pub(crate) candidate: Candidate,
    /// Whether it is to be added; never for a photograph that cannot be.
    pub(crate) checked: bool,
    /// The camera chosen: the rule's where it chose one, until another
    /// camera of the size is picked; `None` until one is picked where the
    /// rule found several.
    pub(crate) camera: Option<u32>,
}

impl Row {
    fn new(candidate: Candidate, checked: bool) -> Self {
        let camera = candidate.choice.as_ref().and_then(CameraChoice::camera);
        let checked = checked && candidate.refusal().is_none();
        Self {
            candidate,
            checked,
            camera,
        }
    }
}

/// What `Add` hands to the edit: the node and the images, each with the
/// camera the dialog shows for it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AddImagesAnswer {
    pub(crate) recon: ReconId,
    pub(crate) images: Vec<ImageToAdd>,
}

/// What one frame of the dialog asks the caller for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AddImagesReply {
    /// `Add` was pressed: run the edit.
    Add(AddImagesAnswer),
    /// `Browse...` was pressed: ask for files, starting in `directory`, and
    /// hand each to [`AppState::browse_add_images`].
    Browse { recon: ReconId, directory: PathBuf },
}

/// The dialog's state while it is up.
#[derive(Debug, Clone)]
pub(crate) struct Pending {
    /// The node the dialog is up for.
    pub(crate) recon: ReconId,
    /// Its label, which the title names.
    label: String,
    /// The node's image directories, which the opening sentence names.
    directories: Vec<String>,
    /// The workspace directory, where `Browse...` starts.
    workspace_dir: PathBuf,
    /// Each camera's width and height, by index, for the drop-downs.
    camera_sizes: Vec<(u32, u32)>,
    /// The node's image names, by index, for the hover text that names the
    /// sequence image a camera was taken from.
    image_names: Vec<String>,
    /// One per photograph listed, in the image name order.
    pub(crate) rows: Vec<Row>,
    /// Why the last file chosen with `Browse...` was not listed, until the
    /// next one is.
    pub(crate) message: Option<String>,
}

impl Pending {
    /// The dialog over `value`, the value node `recon` shows, listing
    /// `candidates` with none of them checked.
    pub(crate) fn new(
        recon: ReconId,
        label: String,
        value: &SfmrReconstruction,
        candidates: Vec<Candidate>,
    ) -> Self {
        Self {
            recon,
            label,
            directories: image_directories(value),
            workspace_dir: value.workspace_dir.clone(),
            camera_sizes: value
                .image_set
                .cameras
                .iter()
                .map(|c| (c.width, c.height))
                .collect(),
            image_names: value
                .image_set
                .images
                .iter()
                .map(|image| image.name.clone())
                .collect(),
            rows: candidates
                .into_iter()
                .map(|candidate| Row::new(candidate, false))
                .collect(),
            message: None,
        }
    }

    /// Why `Add` is greyed past a busy node, or `None`: nothing checked, or a
    /// checked row with no camera chosen.
    pub(crate) fn add_refusal(&self) -> Option<String> {
        if !self.rows.iter().any(|row| row.checked) {
            return Some(NOTHING_CHECKED.to_string());
        }
        if let Some(row) = self
            .rows
            .iter()
            .find(|row| row.checked && row.camera.is_none())
        {
            return Some(format!(
                "Choose a camera for {}: several cameras are its size and none of its sequence \
                 says which.",
                row.candidate.name
            ));
        }
        None
    }

    /// The cameras of `row`'s size, the ones its drop-down offers.
    fn cameras_of_size(&self, row: &Row) -> Vec<u32> {
        let Ok(size) = row.candidate.size else {
            return Vec::new();
        };
        (0..self.camera_sizes.len() as u32)
            .filter(|&c| self.camera_sizes[c as usize] == size)
            .collect()
    }

    fn answer(&self) -> AddImagesAnswer {
        AddImagesAnswer {
            recon: self.recon,
            images: self
                .rows
                .iter()
                .filter(|row| row.checked)
                .map(|row| ImageToAdd {
                    name: row.candidate.name.clone(),
                    camera: row.camera,
                })
                .collect(),
        }
    }

    /// List the photograph `candidate`, checked, in the image name order, or
    /// check it where it is listed already.
    pub(crate) fn add_browsed(&mut self, candidate: Candidate) {
        self.message = None;
        if let Some(row) = self
            .rows
            .iter_mut()
            .find(|row| row.candidate.name == candidate.name)
        {
            row.checked = row.candidate.refusal().is_none();
            return;
        }
        let at = self.rows.partition_point(|row| {
            compare_image_names(&row.candidate.name, &candidate.name) == Ordering::Less
        });
        self.rows.insert(at, Row::new(candidate, true));
    }
}

/// The dialog, and what it remembers while it is up.
#[derive(Debug, Default)]
pub(crate) struct AddImagesPrompt {
    pub(crate) pending: Option<Pending>,
}

impl AddImagesPrompt {
    /// Put `pending`'s question up.
    ///
    /// Idempotent while the dialog is already up, so a menu item racing itself
    /// cannot stack two of them.
    pub(crate) fn ask(&mut self, pending: Pending) {
        if self.pending.is_none() {
            self.pending = Some(pending);
        }
    }

    /// Draw one frame of the dialog, returning what it asks for on the frame
    /// `Add` or `Browse...` is pressed. `loaded` is whether the node it is up
    /// for is still loaded, and `busy` why an edit of it is refused right now.
    ///
    /// A node that is no longer loaded closes the dialog. Enter adds and
    /// Escape cancels, as in the Bundle Adjust dialog; Enter does nothing
    /// while `Add` is greyed.
    pub(crate) fn show(
        &mut self,
        ctx: &egui::Context,
        loaded: bool,
        busy: Option<String>,
    ) -> Option<AddImagesReply> {
        let pending = self.pending.as_mut()?;
        if !loaded {
            self.pending = None;
            return None;
        }
        let mut add = false;
        let mut browse = false;
        let mut cancel = false;
        let mut still_open = true;
        let mut refusal = None;

        egui::Window::new(format!("Add Images to {}", pending.label))
            .id(egui::Id::unique("add_images_prompt"))
            .open(&mut still_open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .show(ctx, |ui| {
                ui.label(opening_sentence(pending));
                ui.add_space(6.0);
                ui.horizontal(|ui| {
                    if ui
                        .button("Select All")
                        .on_hover_text("Check every photograph that can be added.")
                        .clicked()
                    {
                        for row in &mut pending.rows {
                            row.checked = row.candidate.refusal().is_none();
                        }
                    }
                    if ui.button("Select None").clicked() {
                        for row in &mut pending.rows {
                            row.checked = false;
                        }
                    }
                    if ui
                        .button("Browse...")
                        .on_hover_text(
                            "Choose photographs from anywhere in the workspace, and list them \
                             checked.",
                        )
                        .clicked()
                    {
                        browse = true;
                    }
                });
                ui.add_space(6.0);
                rows(ui, pending);
                if let Some(message) = &pending.message {
                    ui.add_space(6.0);
                    ui.label(egui::RichText::new(message).color(ui.visuals().warn_fg_color));
                }
                ui.add_space(8.0);
                refusal = busy.clone().or_else(|| pending.add_refusal());
                ui.horizontal(|ui| {
                    let button = ui
                        .add_enabled(refusal.is_none(), egui::Button::new("Add"))
                        .on_disabled_hover_text(refusal.clone().unwrap_or_default())
                        .on_hover_text(
                            "Append the checked photographs to this reconstruction as images \
                             without poses, as one version. Runs on a worker thread and can be \
                             cancelled; Undo (Ctrl+Z) takes them out again.",
                        );
                    if button.clicked() {
                        add = true;
                    }
                    if ui.button("Cancel").clicked() {
                        cancel = true;
                    }
                });
                add |= ui.input(|i| i.key_pressed(egui::Key::Enter));
                cancel |= ui.input(|i| i.key_pressed(egui::Key::Escape));
            });

        if browse {
            return Some(AddImagesReply::Browse {
                recon: pending.recon,
                directory: pending.workspace_dir.clone(),
            });
        }
        let answer = (add && refusal.is_none()).then(|| pending.answer());
        if answer.is_some() || cancel || !still_open {
            self.pending = None;
        }
        answer.map(AddImagesReply::Add)
    }
}

/// `Photographs in images/ that bull does not hold. ...`: what the list is.
fn opening_sentence(pending: &Pending) -> String {
    let directories: Vec<String> = pending
        .directories
        .iter()
        .map(|d| {
            if d.is_empty() {
                "the workspace directory".to_string()
            } else {
                format!("{d}/")
            }
        })
        .collect();
    let listed = if pending.rows.is_empty() {
        format!(
            "No photograph in {} is missing from {}.",
            directories.join(", "),
            pending.label
        )
    } else {
        format!(
            "Photographs in {} that {} does not hold.",
            directories.join(", "),
            pending.label
        )
    };
    format!(
        "{listed} Each is added without a pose, read through the camera shown. Browse... adds \
         one from elsewhere in the workspace."
    )
}

/// What the camera column says for `row`: the camera, and how it was chosen.
pub(crate) fn camera_text(row: &Row) -> String {
    let Some(camera) = row.camera else {
        return "Choose a camera".to_string();
    };
    match row.candidate.choice.as_ref() {
        Some(CameraChoice::Sequence { camera: chosen, .. }) if *chosen == camera => {
            format!("Camera {camera} (sequence neighbour)")
        }
        Some(CameraChoice::OnlyCameraOfSize { camera: chosen }) if *chosen == camera => {
            format!("Camera {camera} (only camera of its size)")
        }
        _ => format!("Camera {camera}"),
    }
}

/// The hover text of a row's camera, naming the sequence image the rule took
/// it from.
fn camera_hover(row: &Row, images: &[String]) -> String {
    match row.candidate.choice.as_ref() {
        Some(CameraChoice::Sequence { camera, image }) => format!(
            "Camera {camera} is the camera of {}, the nearest image of its sequence with a camera \
             of its size.",
            images.get(*image).map_or("an image", String::as_str)
        ),
        Some(CameraChoice::OnlyCameraOfSize { camera }) => format!(
            "No image of its sequence has a camera of its size, and camera {camera} is the only \
             one of the reconstruction that has it."
        ),
        Some(CameraChoice::Ambiguous { cameras }) => format!(
            "No image of its sequence has a camera of its size, and cameras {cameras:?} all have \
             it. Choose the one to read it through."
        ),
        _ => String::new(),
    }
}

/// The list: a checkbox, the name, the size and the camera per photograph.
fn rows(ui: &mut egui::Ui, pending: &mut Pending) {
    if pending.rows.is_empty() {
        return;
    }
    let images = std::mem::take(&mut pending.image_names);
    egui::ScrollArea::vertical()
        .max_height(LIST_MAX_HEIGHT)
        .show(ui, |ui| {
            egui::Grid::new("add_images_rows")
                .num_columns(4)
                .striped(true)
                .show(ui, |ui| {
                    for k in 0..pending.rows.len() {
                        let options = pending.cameras_of_size(&pending.rows[k]);
                        let row = &mut pending.rows[k];
                        let refusal = row.candidate.refusal();
                        let enabled = refusal.is_none();
                        ui.add_enabled(enabled, egui::Checkbox::without_text(&mut row.checked))
                            .on_disabled_hover_text(refusal.clone().unwrap_or_default());
                        ui.add_enabled(enabled, egui::Label::new(&row.candidate.name));
                        match row.candidate.size {
                            Ok((w, h)) => {
                                ui.add_enabled(enabled, egui::Label::new(format!("{w} x {h}")))
                            }
                            Err(_) => ui.add_enabled(false, egui::Label::new("unreadable")),
                        };
                        if let Some(why) = refusal {
                            ui.add_enabled(false, egui::Label::new("no camera"))
                                .on_disabled_hover_text(why);
                        } else {
                            let hover = camera_hover(row, &images);
                            egui::ComboBox::from_id_salt(("add_images_camera", k))
                                .selected_text(camera_text(row))
                                .show_ui(ui, |ui| {
                                    for camera in options {
                                        ui.selectable_value(
                                            &mut row.camera,
                                            Some(camera),
                                            format!("Camera {camera}"),
                                        );
                                    }
                                })
                                .response
                                .on_hover_text(hover);
                        }
                        ui.end_row();
                    }
                });
        });
    pending.image_names = images;
}

impl AppState {
    /// Why `Add Images` cannot run on `id`, or `None` when it can: the node
    /// busy or under a camera model proposal, then the core edit's refusals of
    /// the whole reconstruction ([`node_refusal`]).
    ///
    /// The one sentence the greyed entry's hover, the step and the wire all
    /// refuse with.
    pub(crate) fn add_images_refusal(&self, id: ReconId) -> Option<String> {
        let Some(node) = self.node(id) else {
            return Some(crate::state::NOT_LOADED.to_string());
        };
        self.edit_refusal(id).or_else(|| node_refusal(node.recon()))
    }

    /// Open the Add Images dialog on `id`, listing the photographs of the
    /// node's image directories it does not hold.
    ///
    /// The one entry point, so whatever opens the dialog lists the same
    /// photographs. A node that cannot take images opens nothing; its entry
    /// is greyed.
    pub(crate) fn open_add_images(&mut self, id: ReconId) {
        if self.add_images_refusal(id).is_some() {
            return;
        }
        let Some(node) = self.node(id) else { return };
        let recon = node.recon();
        let pending = Pending::new(id, node.label.clone(), recon, list_candidates(recon));
        self.add_images_prompt.ask(pending);
    }

    /// List the file at `path`, chosen with the dialog's `Browse...`, in the
    /// open dialog, checked; or say in the dialog why it cannot be listed.
    pub(crate) fn browse_add_images(&mut self, recon: ReconId, path: &Path) {
        let Some(node) = self.node(recon) else { return };
        let found = browsed_name(node.recon(), path).map(|name| Candidate::of(node.recon(), name));
        let Some(pending) = self
            .add_images_prompt
            .pending
            .as_mut()
            .filter(|p| p.recon == recon)
        else {
            return;
        };
        match found {
            Ok(candidate) => pending.add_browsed(candidate),
            Err(why) => pending.message = Some(why),
        }
    }

    /// Start appending `images` to `id` as unposed images on a worker thread.
    ///
    /// A bulk edit that renumbers nothing: every existing image and point
    /// keeps its index (pending point edits close up deleted slots first).
    /// Returns as soon as the worker is running, and **nothing is logged
    /// here** on success: the entry is the outcome's. An `Err` is a refusal to
    /// begin, logged as the synchronous edits log theirs.
    pub(crate) fn start_add_images(
        &mut self,
        id: ReconId,
        images: Vec<ImageToAdd>,
    ) -> Result<Option<u64>, String> {
        let outcome = match self.add_images_job(id, images) {
            Ok(job) => self
                .start_background_task(Operation::ADD_IMAGES, id, job)
                .map(Some),
            Err(message) => Err(message),
        };
        if let Err(message) = &outcome {
            self.action_log
                .fail(crate::action_log::Kind::Edit, message.clone());
        }
        outcome
    }

    /// The step itself, as a function of the
    /// [`Progress`](sfmtool_core::progress::Progress) it reports through.
    ///
    /// What crosses to the worker is a clone of the value at the cursor, whose
    /// `base` is the `Arc` the node goes on drawing. Each refusal of an image,
    /// which needs its header and so is found on the worker, fails the step
    /// with the core edit's sentence.
    pub(crate) fn add_images_job(
        &self,
        id: ReconId,
        images: Vec<ImageToAdd>,
    ) -> Result<Job, String> {
        let node = self
            .node(id)
            .ok_or_else(|| crate::state::NOT_LOADED.to_string())?;
        let label = node.label.clone();
        let refuse = move |why: String| format!("Add images to {label} refused: {why}");
        if let Some(why) = self.add_images_refusal(id) {
            return Err(refuse(why));
        }
        if images.is_empty() {
            return Err(refuse("there is no image to add.".to_string()));
        }
        let edited = node.history.current().clone();
        let label = node.label.clone();
        Ok(Box::new(move |progress| {
            // Materialise only when there is an overlay to fold in, as the
            // other bulk edits do.
            let (materialised, mat_map) = if !edited.has_edits() {
                (None, None)
            } else {
                let _phase = progress.phase("materialise");
                let (value, map) = edited.materialize();
                (Some(value), Some(PointMap::Rows(map)))
            };
            let source: &SfmrReconstruction = match materialised.as_ref() {
                Some(value) => value,
                None => &edited.base,
            };
            let value = match add_images(source, &images, progress) {
                Ok(value) => value,
                Err(AddImagesError::Cancelled) => return Finished::Cancelled,
                Err(e) => return Finished::Failed(refuse(error_sentence(&e))),
            };
            // Every point keeps its index: the identity, stated.
            let mut steps = Vec::new();
            steps.extend(mat_map);
            steps.push(PointMap::Removed(Vec::new()));
            Finished::Produced {
                value,
                map: PointMap::Chain(steps),
                version_label: version_label(images.len()),
                text: outcome_text(&label, images.len()),
            }
        }))
    }
}
