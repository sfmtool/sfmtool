// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `Add Images...` in the viewer: which photographs the dialog lists and in
//! what order, `Browse...`'s refusals, the dialog's state rules, the greyed
//! entry, the edit on a worker landing as one version that undo takes back
//! out, and the panels that meet the unposed images it appends.
//!
//! The fixture is the embedded demo with its camera made 32 x 24 and its eight
//! images named `frames/f_1.jpg` to `frames/f_8.jpg`, in a temporary
//! workspace holding a photograph for each and a few others around them.

use std::path::Path;

use eframe::egui;
use sfmtool_core::reconstruction::add_images::{CameraChoice, ImageToAdd};
use sfmtool_core::SfmrReconstruction;

use super::*;
use crate::scene::{ImageRef, ReconId, SceneNode};
use crate::state::edits::tests::embedded_demo;

const W: u32 = 32;
const H: u32 = 24;

/// A small photograph of `width` x `height` at `path`, its directory made.
fn photograph(path: &Path, width: u32, height: u32) {
    std::fs::create_dir_all(path.parent().expect("a directory")).expect("the directory is made");
    let picture = image::RgbImage::from_fn(width, height, |x, y| {
        image::Rgb([(x * 7) as u8, (y * 11) as u8, 128])
    });
    // Written in the format its lower-case extension names (a JPEG for
    // `.jpg` and `.jpeg`), then moved to the name asked for, whose extension
    // may be upper case.
    let lower = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    let ext = match lower.as_str() {
        "png" | "tif" | "tiff" | "bmp" => lower.as_str(),
        _ => "jpg",
    };
    let written = path.with_extension(format!("written.{ext}"));
    picture.save(&written).expect("the photograph is written");
    std::fs::rename(&written, path).expect("the photograph is moved into place");
}

/// The fixture's value, its workspace `dir`, and the files in it: a photograph
/// for each of its eight images and, around them, `frames/f_9.jpg`,
/// `frames/f_10.jpg`, `frames/f_13.JPEG` and `frames/big.png` (twice the
/// camera's size), `frames/notes.txt`, and photographs in `frames/sub/` and
/// `other/`, which are not the node's image directories.
pub(crate) fn workspace(dir: &Path) -> SfmrReconstruction {
    let mut recon = embedded_demo(12);
    recon.image_set.cameras[0].width = W;
    recon.image_set.cameras[0].height = H;
    for (i, image) in recon.image_set.images.iter_mut().enumerate() {
        image.name = format!("frames/f_{}.jpg", i + 1);
    }
    recon.workspace_dir = dir.to_path_buf();
    recon.rebuild_derived_fields();
    for image in &recon.image_set.images {
        photograph(&dir.join(&image.name), W, H);
    }
    for name in [
        "frames/f_9.jpg",
        "frames/f_10.jpg",
        "frames/f_13.JPEG",
        "frames/sub/f_11.jpg",
        "other/f_12.jpg",
    ] {
        photograph(&dir.join(name), W, H);
    }
    photograph(&dir.join("frames/big.png"), 2 * W, 2 * H);
    std::fs::write(dir.join("frames/notes.txt"), "not a photograph").expect("written");
    recon
}

/// A state holding the fixture as `run_a`, selected.
pub(crate) fn workspace_state(dir: &Path) -> (AppState, ReconId) {
    let mut state = AppState::new();
    state.append_node(SceneNode::from_path(
        &dir.join("run_a.sfmr"),
        workspace(dir),
    ));
    let id = state.scene[0].id;
    state.select_recon(id);
    (state, id)
}

fn names(candidates: &[Candidate]) -> Vec<&str> {
    candidates.iter().map(|c| c.name.as_str()).collect()
}

fn find<'a>(candidates: &'a [Candidate], name: &str) -> &'a Candidate {
    candidates
        .iter()
        .find(|c| c.name == name)
        .unwrap_or_else(|| panic!("{name} is not listed"))
}

fn newest(state: &AppState) -> &crate::action_log::Entry {
    state.action_log.entries().next_back().expect("an entry")
}

// ── The list ────────────────────────────────────────────────────────────

/// The list is the photographs directly in the node's own image directory
/// that it does not hold, by extension without regard to case and without the
/// drawings of `sfm sift --draw`, in the image name order (`f_9` before
/// `f_10`), each with the camera the rule chooses.
#[test]
fn the_list_is_the_own_directory_s_photographs_the_node_lacks_in_the_image_name_order() {
    let dir = tempfile::tempdir().unwrap();
    let recon = workspace(dir.path());
    assert_eq!(image_directories(&recon), ["frames"]);
    photograph(&dir.path().join("frames/scan.TIF"), W, H);
    photograph(&dir.path().join("frames/scan_b.bmp"), W, H);
    photograph(&dir.path().join("frames/f_9.sift.jpg"), W, H);

    let listed = list_candidates(&recon);
    let mut got = names(&listed);
    got.sort_unstable();
    assert_eq!(
        got,
        [
            "frames/big.png",
            "frames/f_10.jpg",
            "frames/f_13.JPEG",
            "frames/f_9.jpg",
            "frames/scan.TIF",
            "frames/scan_b.bmp",
        ],
        "neither a held image, a text file, a drawing, a subdirectory nor another directory \
         is listed"
    );
    let order = names(&listed);
    let at = |name: &str| order.iter().position(|n| *n == name).unwrap();
    assert!(at("frames/f_9.jpg") < at("frames/f_10.jpg"), "{order:?}");
    assert!(
        order
            .windows(2)
            .all(|w| compare_image_names(w[0], w[1]) == Ordering::Less),
        "{order:?}"
    );

    let f9 = find(&listed, "frames/f_9.jpg");
    assert_eq!(f9.size, Ok((W, H)));
    assert_eq!(
        f9.choice,
        Some(CameraChoice::Sequence {
            camera: 0,
            image: 7
        })
    );
    assert_eq!(f9.refusal(), None);
    // A TIFF's and a BMP's sizes are read from their headers.
    for name in ["frames/scan.TIF", "frames/scan_b.bmp"] {
        assert_eq!(find(&listed, name).size, Ok((W, H)), "{name}");
    }
    // `.JPEG` is not the suffix of the `.jpg` sequence.
    assert_eq!(
        find(&listed, "frames/f_13.JPEG").choice,
        Some(CameraChoice::OnlyCameraOfSize { camera: 0 })
    );
    let big = find(&listed, "frames/big.png");
    assert_eq!(big.choice, Some(CameraChoice::NoCameraOfSize));
    let why = big.refusal().expect("no camera is its size");
    // The name keeps its spelling: a sentence that begins with it is not
    // capitalised.
    assert_eq!(
        why,
        "frames/big.png: no camera of the reconstruction is 64 x 48 pixels, the \
         photograph's size."
    );
}

/// `Browse...` takes a photograph from anywhere in the workspace, one named
/// like a drawing of `sfm sift --draw` included, and refuses
/// one outside it, one the node holds, and a file that is not a photograph.
#[test]
fn browse_takes_a_photograph_inside_the_workspace_and_refuses_the_rest() {
    let dir = tempfile::tempdir().unwrap();
    let recon = workspace(dir.path());
    assert_eq!(
        browsed_name(&recon, &dir.path().join("other/f_12.jpg")),
        Ok("other/f_12.jpg".to_string())
    );
    assert_eq!(
        browsed_name(&recon, &dir.path().join("frames/sub/f_11.jpg")),
        Ok("frames/sub/f_11.jpg".to_string())
    );
    photograph(&dir.path().join("frames/f_9.sift.jpg"), W, H);
    assert_eq!(
        browsed_name(&recon, &dir.path().join("frames/f_9.sift.jpg")),
        Ok("frames/f_9.sift.jpg".to_string())
    );

    let elsewhere = tempfile::tempdir().unwrap();
    let outside = elsewhere.path().join("x.jpg");
    photograph(&outside, W, H);
    let why = browsed_name(&recon, &outside).expect_err("outside the workspace");
    assert!(
        why.contains("is not inside the workspace directory"),
        "{why}"
    );

    let why = browsed_name(&recon, &dir.path().join("frames/f_1.jpg")).expect_err("held");
    assert!(
        why.starts_with("frames/f_1.jpg is already an image"),
        "{why}"
    );
    let why = browsed_name(&recon, &dir.path().join("frames/notes.txt")).expect_err("text");
    assert!(
        why.contains("is not a .png, .jpg, .jpeg, .tif, .tiff or .bmp file"),
        "{why}"
    );
}

/// A file chosen with `Browse...` is listed checked in the image name order,
/// and a refused one leaves its sentence in the dialog.
#[test]
fn a_browsed_photograph_is_listed_checked_in_order_and_a_refusal_is_shown() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = workspace_state(dir.path());
    state.open_add_images(id);
    state.browse_add_images(id, &dir.path().join("other/f_12.jpg"));
    let pending = state.add_images_prompt.pending.as_ref().expect("up");
    let rows: Vec<(&str, bool)> = pending
        .rows
        .iter()
        .map(|r| (r.candidate.name.as_str(), r.checked))
        .collect();
    assert_eq!(rows.len(), 5, "{rows:?}");
    assert!(rows.contains(&("other/f_12.jpg", true)), "{rows:?}");
    assert_eq!(rows.iter().filter(|r| r.1).count(), 1, "{rows:?}");
    assert!(rows
        .windows(2)
        .all(|w| compare_image_names(w[0].0, w[1].0) == Ordering::Less));
    assert_eq!(pending.message, None);

    state.browse_add_images(id, &dir.path().join("frames/f_2.jpg"));
    let pending = state.add_images_prompt.pending.as_ref().expect("up");
    assert_eq!(pending.rows.len(), 5);
    let message = pending.message.as_deref().expect("a refusal");
    assert!(message.contains("already an image"), "{message}");
}

// ── The dialog ──────────────────────────────────────────────────────────

/// One frame of the dialog over an 800x600 screen with `events`, `loaded` and
/// `busy`, returning what it asked for and every string it painted.
fn frame(
    prompt: &mut AddImagesPrompt,
    ctx: &egui::Context,
    events: Vec<egui::Event>,
    loaded: bool,
    busy: Option<String>,
) -> (Option<AddImagesReply>, Vec<String>) {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::pos2(0.0, 0.0),
            egui::vec2(800.0, 600.0),
        )),
        events,
        ..Default::default()
    };
    let mut reply = None;
    let texts = crate::test_support::painted_texts(ctx, input, |ui| {
        reply = prompt.show(ui.ctx(), loaded, busy.clone());
    });
    (reply, texts)
}

fn press(key: egui::Key) -> Vec<egui::Event> {
    vec![egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    }]
}

/// The fixture's dialog with a second camera of the same size, so the
/// photograph outside every sequence, `f_13.JPEG`, has two to choose from.
fn ambiguous_prompt(dir: &Path) -> AddImagesPrompt {
    let mut recon = workspace(dir);
    let second = recon.image_set.cameras[0].clone();
    recon.image_set.cameras.push(second);
    let mut prompt = AddImagesPrompt::default();
    prompt.ask(Pending::new(
        ReconId::next(),
        "run_a".to_string(),
        &recon,
        list_candidates(&recon),
    ));
    prompt
}

fn row<'a>(prompt: &'a mut AddImagesPrompt, name: &str) -> &'a mut Row {
    prompt
        .pending
        .as_mut()
        .expect("up")
        .rows
        .iter_mut()
        .find(|r| r.candidate.name == name)
        .unwrap_or_else(|| panic!("no row {name}"))
}

/// Nothing is checked when the dialog opens, and `Add` (and Enter) does
/// nothing until something is; a checked row whose camera the rule could not
/// choose needs one chosen; a row no camera can read cannot be checked.
#[test]
fn add_waits_for_a_checked_row_with_a_camera_and_a_row_with_no_camera_cannot_be_checked() {
    let dir = tempfile::tempdir().unwrap();
    let mut prompt = ambiguous_prompt(dir.path());
    let ctx = egui::Context::default();
    {
        let pending = prompt.pending.as_ref().unwrap();
        assert!(pending.rows.iter().all(|r| !r.checked));
        assert_eq!(pending.add_refusal().as_deref(), Some(NOTHING_CHECKED));
    }
    // A window is laid out unseen on its first frame, and painted from the
    // second.
    frame(&mut prompt, &ctx, Vec::new(), true, None);
    let (reply, texts) = frame(&mut prompt, &ctx, press(egui::Key::Enter), true, None);
    assert_eq!(reply, None);
    assert!(
        prompt.pending.is_some(),
        "Enter closed a dialog with nothing checked"
    );
    for text in [
        "Camera 0 (sequence neighbour)",
        "Choose a camera",
        "no camera",
        "frames/big.png",
    ] {
        assert!(texts.iter().any(|t| t == text), "{text:?} in {texts:?}");
    }

    row(&mut prompt, "frames/f_13.JPEG").checked = true;
    let why = prompt
        .pending
        .as_ref()
        .unwrap()
        .add_refusal()
        .expect("no camera chosen");
    assert!(
        why.starts_with("Choose a camera for frames/f_13.JPEG"),
        "{why}"
    );
    let (reply, _) = frame(&mut prompt, &ctx, press(egui::Key::Enter), true, None);
    assert_eq!(reply, None);

    row(&mut prompt, "frames/f_13.JPEG").camera = Some(1);
    assert_eq!(prompt.pending.as_ref().unwrap().add_refusal(), None);

    // The no-camera row stays clear whichever way it is asked to be checked.
    let big = find(
        &prompt
            .pending
            .as_ref()
            .unwrap()
            .rows
            .iter()
            .map(|r| r.candidate.clone())
            .collect::<Vec<_>>(),
        "frames/big.png",
    )
    .clone();
    prompt.pending.as_mut().unwrap().add_browsed(big);
    assert!(!row(&mut prompt, "frames/big.png").checked);
}

/// Enter with rows checked answers the checked images, in the list's order,
/// each with the camera shown, and closes the dialog; a busy node holds it.
#[test]
fn enter_adds_the_checked_rows_with_their_cameras_unless_the_node_is_busy() {
    let dir = tempfile::tempdir().unwrap();
    let mut prompt = ambiguous_prompt(dir.path());
    let ctx = egui::Context::default();
    row(&mut prompt, "frames/f_10.jpg").checked = true;
    row(&mut prompt, "frames/f_9.jpg").checked = true;
    let recon = prompt.pending.as_ref().unwrap().recon;

    let (reply, _) = frame(
        &mut prompt,
        &ctx,
        press(egui::Key::Enter),
        true,
        Some("busy".to_string()),
    );
    assert_eq!(reply, None);
    assert!(prompt.pending.is_some());

    let (reply, _) = frame(&mut prompt, &ctx, press(egui::Key::Enter), true, None);
    assert_eq!(
        reply,
        Some(AddImagesReply::Add(AddImagesAnswer {
            recon,
            images: vec![
                ImageToAdd {
                    name: "frames/f_9.jpg".to_string(),
                    camera: Some(0)
                },
                ImageToAdd {
                    name: "frames/f_10.jpg".to_string(),
                    camera: Some(0)
                },
            ],
        }))
    );
    assert!(prompt.pending.is_none());
}

/// Escape cancels, and a node that is no longer loaded closes the dialog.
#[test]
fn escape_or_a_closed_node_closes_the_dialog() {
    let dir = tempfile::tempdir().unwrap();
    let ctx = egui::Context::default();
    let mut prompt = ambiguous_prompt(dir.path());
    assert_eq!(
        frame(&mut prompt, &ctx, press(egui::Key::Escape), true, None).0,
        None
    );
    assert!(prompt.pending.is_none());

    let mut prompt = ambiguous_prompt(dir.path());
    assert_eq!(frame(&mut prompt, &ctx, Vec::new(), false, None).0, None);
    assert!(prompt.pending.is_none());
}

// ── The entry and the edit ──────────────────────────────────────────────

/// The node's own refusals, in the core edit's words: a rig, a `sift_files`
/// node, a node with no workspace directory; and a busy node, in the busy
/// sentence.
#[test]
fn the_entry_is_refused_on_a_rig_a_sift_files_node_no_workspace_and_a_busy_node() {
    let rig = crate::intrinsics_detail::tests::rig_node();
    let why = node_refusal(rig.recon()).expect("a rig");
    assert!(why.contains("rig frames"), "{why}");

    let dir = tempfile::tempdir().unwrap();
    let mut sift = SfmrReconstruction::demo(8);
    sift.workspace_dir = dir.path().to_path_buf();
    let why = node_refusal(&sift).expect("sift_files");
    assert!(
        why.contains("convert it to embedded patches first"),
        "{why}"
    );

    let why = node_refusal(&embedded_demo(8)).expect("no workspace");
    assert!(why.contains("no workspace directory"), "{why}");

    let (mut state, id) = workspace_state(dir.path());
    assert_eq!(state.add_images_refusal(id), None);
    let (open, held) = std::sync::mpsc::channel::<()>();
    state
        .start_background_task(
            Operation::ADD_IMAGES,
            id,
            Box::new(move |_progress| {
                let _ = held.recv();
                Finished::Failed("nothing".to_string())
            }),
        )
        .expect("nothing else is running");
    let busy = state.add_images_refusal(id).expect("busy");
    assert_eq!(Some(busy), state.edit_refusal(id));
    open.send(()).expect("the worker is waiting");
    state.finish_background_tasks();
}

/// The edit runs on a worker, lands as one version that appends the images
/// unposed in the order given, with the Action Log's count, and undo takes
/// them back out.
#[test]
fn the_images_are_appended_unposed_as_one_version_and_undo_takes_them_out() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = workspace_state(dir.path());
    let versions = state.node(id).unwrap().history.versions().len();
    let points = state.node(id).unwrap().edited().point_count();

    state
        .start_add_images(
            id,
            vec![
                ImageToAdd {
                    name: "frames/f_10.jpg".to_string(),
                    camera: None,
                },
                ImageToAdd {
                    name: "other/f_12.jpg".to_string(),
                    camera: Some(0),
                },
            ],
        )
        .expect("the node can take images");
    assert_eq!(
        state.running_tasks().next().map(|task| task.operation.name),
        Some(Operation::ADD_IMAGES.name),
        "the step runs on a worker"
    );
    state.finish_background_tasks();

    let node = state.node(id).unwrap();
    assert_eq!(node.history.versions().len(), versions + 1, "one version");
    assert_eq!(node.edited().point_count(), points);
    let images = &node.recon().image_set.images;
    assert_eq!(images.len(), 10);
    assert_eq!(images[8].name, "frames/f_10.jpg");
    assert_eq!(images[9].name, "other/f_12.jpg");
    assert!(images[..8].iter().all(|image| image.is_posed()));
    assert!(images[8..].iter().all(|image| !image.is_posed()));
    assert_eq!(
        node.history.versions().last().map(|v| v.label.as_str()),
        Some("Added 2 images")
    );
    let entry = newest(&state);
    assert!(!entry.failed, "{}", entry.text);
    assert!(
        entry
            .text
            .starts_with("Added 2 images to run_a, without poses"),
        "{}",
        entry.text
    );

    state.undo(id).expect("a version to undo");
    assert_eq!(state.node(id).unwrap().recon().image_set.images.len(), 8);
}

/// A refusal to begin is a failed row and starts nothing; a refusal of one
/// image, found from its header on the worker, fails the step in the core
/// edit's words and pushes no version.
#[test]
fn a_refused_call_adds_nothing_and_says_why() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = workspace_state(dir.path());
    let versions = state.node(id).unwrap().history.versions().len();

    let why = state
        .start_add_images(id, Vec::new())
        .expect_err("nothing to add");
    assert!(why.contains("no image to add"), "{why}");
    assert!(newest(&state).failed);
    assert!(state.running_tasks().next().is_none());

    state
        .start_add_images(
            id,
            vec![ImageToAdd {
                name: "frames/big.png".to_string(),
                camera: None,
            }],
        )
        .expect("the refusal needs the header, read on the worker");
    state.finish_background_tasks();
    let entry = newest(&state);
    assert!(entry.failed, "{}", entry.text);
    assert!(
        entry
            .text
            .contains("refused: frames/big.png: no camera of the reconstruction is 64 x 48"),
        "{}",
        entry.text
    );
    assert_eq!(state.node(id).unwrap().history.versions().len(), versions);
}

// ── The menu entry ──────────────────────────────────────────────────────

/// Two frames of the Scene panel, so its widgets have rects to aim at.
fn settled(state: &mut AppState) -> (crate::scene_graph::SceneGraphPanel, egui::Context) {
    let mut panel = crate::scene_graph::SceneGraphPanel::new();
    let ctx = egui::Context::default();
    for _ in 0..2 {
        crate::scene_graph::tests::run_frame(&mut panel, &ctx, state, Vec::new());
    }
    (panel, ctx)
}

/// `Add Images...` sits directly under `Prune Covered Observations...`, reports
/// the node its menu was opened on, and opens the dialog on it; on a node with
/// no workspace it is drawn and dead.
#[test]
fn the_entry_reports_its_node_and_is_dead_on_a_node_with_no_workspace() {
    use crate::scene_graph::row_id;
    use crate::scene_graph::tests::{click, open_context_menu};

    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = workspace_state(dir.path());
    state.append_node(SceneNode::from_path(
        Path::new("/runs/run_b.sfmr"),
        embedded_demo(8),
    ));
    let other = state.scene[1].id;
    state.select_recon(other);
    let (mut panel, ctx) = settled(&mut state);

    open_context_menu(&mut panel, &ctx, &mut state, row_id(id, "node_label"));
    let entry = panel
        .hit_rect(row_id(id, "add_images"))
        .expect("the reconstruction row's menu offers Add Images");
    let above = panel
        .hit_rect(row_id(id, "prune_covered_observations"))
        .expect("the prune entry");
    assert!(
        entry.top() >= above.bottom() - 1.0 && entry.top() - above.bottom() < entry.height(),
        "{above:?} {entry:?}"
    );
    let response = click(&mut panel, &ctx, &mut state, row_id(id, "add_images"));
    assert_eq!(response.add_images, Some(id));
    state.open_add_images(id);
    assert_eq!(
        state
            .add_images_prompt
            .pending
            .as_ref()
            .map(|p| p.rows.len()),
        Some(4)
    );

    let (mut panel, ctx) = settled(&mut state);
    open_context_menu(&mut panel, &ctx, &mut state, row_id(other, "node_label"));
    assert!(panel.hit_rect(row_id(other, "add_images")).is_some());
    let response = click(&mut panel, &ctx, &mut state, row_id(other, "add_images"));
    assert_eq!(
        response.add_images, None,
        "the entry was live with no workspace"
    );
}

// ── Unposed images in the viewer ────────────────────────────────────────

/// The fixture with `frames/f_9.jpg` added, as the edit leaves it.
fn with_an_added_image(dir: &Path) -> (AppState, ReconId) {
    let (mut state, id) = workspace_state(dir);
    state
        .start_add_images(
            id,
            vec![ImageToAdd {
                name: "frames/f_9.jpg".to_string(),
                camera: None,
            }],
        )
        .expect("starts");
    state.finish_background_tasks();
    assert_eq!(state.node(id).unwrap().recon().image_set.images.len(), 9);
    (state, id)
}

/// The tree lists the added image under Camera Images with the others, and
/// framing its camera's images frames the posed ones only.
#[test]
fn the_tree_lists_an_added_image_and_its_camera_frames_the_posed_ones() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = with_an_added_image(dir.path());
    let (mut panel, ctx) = settled(&mut state);
    let group = crate::scene_graph::row_id(id, "camera_images");
    let mut open =
        egui::collapsing_header::CollapsingState::load_with_default_open(&ctx, group, false);
    open.set_open(true);
    open.store(&ctx);
    crate::scene_graph::tests::run_frame(&mut panel, &ctx, &mut state, Vec::new());
    assert!(panel
        .hit_rect(crate::scene_graph::row_id(id, "image_8"))
        .is_some());

    let centres = crate::scene::camera_world_centres(state.node(id).unwrap(), 0);
    assert_eq!(centres.len(), 8);
    assert!(centres
        .iter()
        .all(|c| c.coords.iter().all(|v| v.is_finite())));
}

/// One frame of the Image Browser strip over node `id` with its display
/// column, answering whether its minibar barcode is built. The strip is
/// narrow enough that the last images, the added one among them, are off
/// screen, where only the lazy loading reaches them.
fn browser_frame(
    browser: &mut crate::image_browser::ImageBrowser,
    ctx: &egui::Context,
    state: &AppState,
    id: ReconId,
) -> bool {
    let node = state.node(id).expect("loaded");
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(300.0, 260.0),
        )),
        ..Default::default()
    };
    let scroll = crate::platform::ScrollInput::default();
    let mut log = crate::action_log::ActionLog::default();
    crate::test_support::run_frame_headless(ctx, input, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            browser.show(
                ui,
                node.recon(),
                id,
                node.display_thumbnails.as_deref(),
                None,
                &[],
                &[],
                &[],
                None,
                None,
                false,
                &[],
                &scroll,
                None,
                &mut log,
            );
        });
    });
    browser.has_barcode()
}

/// In a node whose file carries no thumbnail column, the column built at
/// open has no row for an added image; one is read from its photograph
/// and appended, and the strip then loads its thumbnail, off screen, and
/// builds its barcode.
#[test]
fn an_added_image_gets_a_display_row_and_the_strip_builds_its_barcode() {
    use crate::display_thumbnails::{row_for, DisplayThumbnails, PLACEHOLDER_GREY};
    use sfmtool_core::progress::Progress;

    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = workspace_state(dir.path());
    let (requests, tasks) = crate::state::PhotographRequests::queued();
    state.photograph_requests = requests;
    assert!(state.scene[0]
        .recon()
        .image_set
        .thumbnails_y_x_rgb
        .is_none());
    let (display, _) = DisplayThumbnails::build(
        state.scene[0].recon(),
        &state.photographs,
        &Progress::none(),
    )
    .expect("not cancelled");
    assert!(display.is_some(), "the photographs give rows");
    state.scene[0].display_thumbnails = display;
    assert!(!state.drive_thumbnail_fills());
    assert_eq!(tasks.len(), 0, "the open's images all have rows");

    state
        .start_add_images(
            id,
            vec![ImageToAdd {
                name: "frames/f_9.jpg".to_string(),
                camera: None,
            }],
        )
        .expect("starts");
    state.finish_background_tasks();
    let node = state.node(id).unwrap();
    assert!(row_for(node.display_thumbnails.as_deref(), node.recon(), 8).is_none());
    let mut browser = crate::image_browser::ImageBrowser::new();
    let ctx = egui::Context::default();
    for _ in 0..3 {
        assert!(!browser_frame(&mut browser, &ctx, &state, id));
    }

    assert!(!state.drive_thumbnail_fills());
    assert_eq!(tasks.len(), 1, "one read, for the added image");
    assert!(!state.drive_thumbnail_fills());
    assert_eq!(tasks.len(), 1, "the names are looked for once a base");
    assert_eq!(tasks.run_off_this_thread(), 1);
    assert!(state.drive_thumbnail_fills(), "the row landed");

    let node = state.node(id).unwrap();
    let row = row_for(node.display_thumbnails.as_deref(), node.recon(), 8)
        .expect("the added image has a row");
    assert!(!crate::display_thumbnails::tests::is_flat(
        row,
        [PLACEHOLDER_GREY; 3]
    ));
    assert!((0..9).all(|i| row_for(node.display_thumbnails.as_deref(), node.recon(), i).is_some()));
    let built = (0..3).any(|_| browser_frame(&mut browser, &ctx, &state, id));
    assert!(built, "the strip never built its barcode");
}

/// One frame of the image step with `key` pressed, as the shortcuts run it.
fn step(viewer: &mut crate::viewer_3d::Viewer3D, state: &mut AppState, key: egui::Key) {
    let ctx = egui::Context::default();
    let input = egui::RawInput {
        events: press(key),
        ..Default::default()
    };
    crate::test_support::run_frame_headless(&ctx, input, |ui| {
        viewer.handle_image_step(ui, state);
    });
}

/// The last failed row of the Action Log, which a refused step writes.
fn last_failure(state: &AppState) -> String {
    let entry = state.action_log.entries().next_back().expect("a row");
    assert!(entry.failed, "{}", entry.text);
    entry.text.clone()
}

/// In camera view `.` onto the added image moves the selection to it and
/// leaves camera view with a failed row naming it; outside camera view the
/// next step goes on from the selection.
#[test]
fn stepping_in_camera_view_onto_an_unposed_image_leaves_camera_view() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, id) = with_an_added_image(dir.path());
    let mut viewer = crate::viewer_3d::Viewer3D::new();
    viewer.panel_size = [1280, 720];
    viewer
        .jump_to_camera_view(ImageRef::new(id, 7), state.node(id).unwrap())
        .expect("a posed image is looked through");
    state.select_image(Some(ImageRef::new(id, 7)));

    step(&mut viewer, &mut state, egui::Key::Period);
    assert_eq!(state.selected_image, Some(ImageRef::new(id, 8)));
    assert!(viewer.camera_view.is_none(), "camera view was kept");
    assert_eq!(
        last_failure(&state),
        "Cannot look through frames/f_9.jpg: it carries no pose. Left camera view."
    );

    step(&mut viewer, &mut state, egui::Key::Period);
    assert_eq!(state.selected_image, Some(ImageRef::new(id, 0)));
    assert!(viewer.camera_view.is_none());
}

/// `]` in camera view carries the selection to the same-named image of the
/// next node, and where that image has no pose the view leaves camera view
/// with a failed row naming it.
#[test]
fn stepping_to_another_node_onto_an_unposed_image_leaves_camera_view() {
    let dir = tempfile::tempdir().unwrap();
    let (mut state, added) = with_an_added_image(dir.path());
    let mut other = workspace(dir.path());
    other.image_set.images[7].name = "frames/f_9.jpg".to_string();
    other.rebuild_derived_fields();
    state.append_node(SceneNode::from_path(Path::new("/runs/run_0.sfmr"), other));
    let posed = state.scene[1].id;
    state.select_recon(posed);
    let mut viewer = crate::viewer_3d::Viewer3D::new();
    viewer.panel_size = [1280, 720];
    viewer
        .jump_to_camera_view(ImageRef::new(posed, 7), state.node(posed).unwrap())
        .expect("a posed image is looked through");
    state.select_image(Some(ImageRef::new(posed, 7)));

    let ctx = egui::Context::default();
    let input = egui::RawInput {
        events: press(egui::Key::CloseBracket),
        ..Default::default()
    };
    crate::test_support::run_frame_headless(&ctx, input, |ui| {
        viewer.handle_recon_step(ui, &mut state);
    });
    assert_eq!(state.selected_image, Some(ImageRef::new(added, 8)));
    assert!(viewer.camera_view.is_none());
    assert!(last_failure(&state).starts_with("Cannot look through frames/f_9.jpg"));
}
