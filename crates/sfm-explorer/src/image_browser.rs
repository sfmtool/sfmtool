// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Image browser panel: a horizontally-scrollable strip of the node's display
//! thumbnails ([`crate::display_thumbnails`]): the file's own, or the rows the
//! open built from the `.sift` files and the photographs.
//!
//! Uses manual offset-based panning instead of `ScrollArea` so that Windows
//! DirectManipulation gesture events can drive the horizontal scroll.
//!
//! A right click on a thumbnail opens the image menu ([`crate::image_menu`]),
//! the same menu the Scene tree shows on that image's row, for the image of the
//! node the strip is showing.
//!
//! Each thumbnail is labelled with its image's name less the start every name
//! shares ([`label`]), and hovering one names the image in full: its name, the
//! path it is read from, its index and its camera.
//!
//! The strip also plays the images in sequence, like video
//! (`specs/gui/image-animation.md`).

use std::collections::HashMap;

use eframe::egui::{self, Sense};
use sfmtool_core::SfmrReconstruction;

use crate::action_log::{ActionLog, Actor, Kind};
use crate::click::Click;
use crate::display_thumbnails::{row_for, DisplayThumbnails};
use crate::image_menu::{ImageMenu, ImageMenuAction};
use crate::platform::GestureEvent;
use crate::scene::ReconId;
use crate::texture::thumbnail_color_image;

mod label;

#[cfg(test)]
mod tests;

/// Response from the image browser (selection changes and hover state).
///
/// Every index here is local to the reconstruction the panel was shown with
/// (`recon_id`); `dock.rs` pairs them back into [`crate::scene::ImageRef`]s.
/// The strip is bound to exactly one reconstruction — the selected one — so
/// there is nothing for a ref to disambiguate inside the panel.
pub(crate) struct ImageBrowserResponse {
    /// If Some, the user clicked a thumbnail to select it.
    pub(crate) selection_changed: Option<Option<usize>>,
    /// Which of G1's clicks made `selection_changed`: a click or a
    /// Ctrl-click on a thumbnail or the minibar, and `Select` for every
    /// selection a key or the animation makes.
    pub(crate) click: Click,
    /// If Some, user double-clicked a thumbnail — request camera view mode.
    pub(crate) request_camera_view: Option<usize>,
    /// If Some, animation advanced to this image — request instant camera switch
    /// (only meaningful when camera view mode is already active).
    pub(crate) request_camera_switch: Option<usize>,
    /// Image index currently under the pointer (for cross-panel hover).
    pub(crate) hovered_image: Option<usize>,
    /// Whether the pointer is currently inside the browser panel.
    pub(crate) has_pointer: bool,
    /// An entry of the image menu chosen on a thumbnail: the image and the
    /// entry. Carried out by the dock through the same path as the Scene
    /// tree's image-row menu.
    pub(crate) menu_action: Option<(usize, ImageMenuAction)>,
    /// The image menu opened on this frame, so that the dock looks for the
    /// index files its entries go by.
    pub(crate) menu_opened: bool,
}

/// Where the image menu's entry `key` (one of [`crate::image_menu::ENTRIES`])
/// is recorded when the menu is open on thumbnail `index`.
#[cfg(test)]
pub(crate) fn menu_entry_id(key: &str, index: usize) -> egui::Id {
    egui::Id::unique(("image_browser_menu", key, index))
}

/// Where thumbnail `index` is recorded.
#[cfg(test)]
pub(crate) fn thumbnail_id(index: usize) -> egui::Id {
    egui::Id::unique(("image_browser_thumbnail", index))
}

/// The `.sfmr` name of one image, for an Action Log entry, or `no image` where
/// the sequence has none selected.
fn image_name(recon: &SfmrReconstruction, index: Option<usize>) -> String {
    index
        .and_then(|index| recon.image_set.images.get(index))
        .map(|image| image.name.clone())
        .unwrap_or_else(|| "no image".to_string())
}

/// The mark drawn in the corner of the thumbnail of an image with no pose.
pub(crate) const NO_POSE_MARK: &str = "no pose";

/// The colour of the words of a mark drawn over a picture, such as
/// [`NO_POSE_MARK`] on a thumbnail.
pub(crate) const MARK_COLOUR: egui::Color32 = egui::Color32::from_rgb(255, 210, 120);

/// The dark backing behind a mark drawn over a picture.
pub(crate) const MARK_BACKING: egui::Color32 = egui::Color32::from_black_alpha(180);

/// The lines of the tooltip on thumbnail `index`: the image's name as the
/// reconstruction stores it, the path it is read from (`workspace_dir` joined
/// with the name, as Image Detail reads it), and its index among the images,
/// marked `0-based` beside the number of images so it is not read as a count
/// from 1, its camera, `unposed` for an image with no pose, and `colour
/// calibrated` for an image the reconstruction's colour model holds as
/// calibrated.
fn hover_lines(recon: &SfmrReconstruction, index: usize) -> [String; 3] {
    let image = &recon.image_set.images[index];
    let mut about = format!(
        "image index {index} (0-based, {} images), camera {}",
        recon.image_set.images.len(),
        image.camera_index
    );
    if !image.is_posed() {
        about.push_str(", unposed");
    }
    let colour_model = recon.image_set.colour_model_in_step();
    if (colour_model.model().images().get(index)).is_some_and(|record| record.calibrated) {
        about.push_str(", colour calibrated");
    }
    [
        image.name.clone(),
        recon.workspace_dir.join(&image.name).display().to_string(),
        about,
    ]
}

/// Playback direction for image animation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) enum PlayDirection {
    Forward,
    Backward,
}

/// Animation playback state for the image browser.
struct AnimationState {
    /// Whether playback is currently active.
    playing: bool,
    /// Playback direction.
    direction: PlayDirection,
    /// Playback speed in frames per second.
    fps: f32,
    /// The time the last advance was due, on the clock of
    /// `ui.input(|i| i.time)`: the next one is due 1 / `fps` after it.
    last_time: f64,
    /// Whether an advance came due while the 3D view waited for a
    /// photograph, so the advance after the wait restarts the schedule.
    held: bool,
    /// Whether to loop at sequence boundaries.
    looping: bool,
}

impl AnimationState {
    fn new() -> Self {
        Self {
            playing: false,
            direction: PlayDirection::Forward,
            fps: 10.0,
            last_time: 0.0,
            held: false,
            looping: true,
        }
    }

    fn reset(&mut self) {
        self.playing = false;
        self.last_time = 0.0;
        self.held = false;
    }

    /// Starts the schedule at `now`, the time of the frame playback starts
    /// in: the first advance is due 1 / `fps` later.
    fn start(&mut self, now: f64) {
        self.last_time = now;
        self.held = false;
    }

    /// Whether the frame drawn at `now`, `frame_dt` seconds after the frame
    /// before it, steps one image, moving the schedule on when it does.
    /// `holding` is true while the 3D view waits for the photograph of the
    /// image the last advance stepped to.
    ///
    /// Each advance is due 1 / `fps` after the one before was due, not after
    /// the frame that made it, so the steps average the set rate whatever
    /// the window's frame rate. A frame steps when it is drawn no more than
    /// half a frame period, and no more than half an interval, before the
    /// due time, so the step lands in the drawn frame nearest that time and a
    /// frame drawn a little early does not wait one more frame. A frame steps
    /// at most once. The schedule restarts from `now` when the advance ends a
    /// hold, or when playback has fallen more than an interval behind, so a
    /// stall steps one image and not several.
    fn advance_due(&mut self, now: f64, frame_dt: f64, holding: bool) -> bool {
        let interval = 1.0 / self.fps as f64;
        let early = 0.5 * frame_dt.clamp(0.0, interval);
        let due = self.last_time + interval;
        if now < due - early {
            return false;
        }
        if holding {
            self.held = true;
            return false;
        }
        self.last_time = if self.held || now - due > interval {
            now
        } else {
            due
        };
        self.held = false;
        true
    }

    /// The image the next advance shows after `current` of `num_images`, or
    /// `None` when it stops there, at the end of the sequence without
    /// looping.
    fn step(&self, current: usize, num_images: usize) -> Option<usize> {
        match self.direction {
            PlayDirection::Forward if current + 1 >= num_images => self.looping.then_some(0),
            PlayDirection::Forward => Some(current + 1),
            PlayDirection::Backward if current == 0 => {
                self.looping.then(|| num_images.saturating_sub(1))
            }
            PlayDirection::Backward => Some(current - 1),
        }
    }
}

/// Navigation minibar state — thin bar below the thumbnail strip.
struct NavigationMinibar {
    /// Texture: width = num_images, height = 8, RGBA.
    /// Each column has 8 pixels representing the average color of each vertical eighth of the thumbnail.
    color_barcode: Option<egui::TextureHandle>,
    /// The barcode's pixels, `BARCODE_BANDS` rows of one pixel per image,
    /// kept so that a fill writes again only the columns of the rows it
    /// filled ([`ImageBrowser::patch_barcode`]).
    barcode_pixels: Vec<egui::Color32>,
    /// Number of images when the barcode was last built (for invalidation).
    cached_image_count: usize,
    /// Whether the minibar is currently being dragged.
    dragging: bool,
}

impl NavigationMinibar {
    fn new() -> Self {
        Self {
            color_barcode: None,
            barcode_pixels: Vec::new(),
            cached_image_count: 0,
            dragging: false,
        }
    }

    fn invalidate(&mut self) {
        self.color_barcode = None;
        self.barcode_pixels = Vec::new();
        self.cached_image_count = 0;
    }
}

/// How many horizontal bands of a thumbnail the barcode averages, one pixel
/// each, top to bottom.
const BARCODE_BANDS: usize = 8;

/// The barcode column of one thumbnail row: the average colour of each of its
/// [`BARCODE_BANDS`] horizontal bands, top to bottom.
fn barcode_column(rgb_slice: ndarray::ArrayView3<'_, u8>) -> [egui::Color32; BARCODE_BANDS] {
    // Both extents come from the row itself rather than from the 128×128 the
    // `.sfmr` format pins: `thumb_h` divides into bands and `thumb_w` bounds
    // the row scan. Proportional bounds, so a height that is not a multiple of
    // BARCODE_BANDS still covers every row, and every band still spans at
    // least one.
    let (thumb_h, thumb_w) = (rgb_slice.shape()[0], rgb_slice.shape()[1]);
    std::array::from_fn(|band| {
        let y_start = band * thumb_h / BARCODE_BANDS;
        let y_end = ((band + 1) * thumb_h / BARCODE_BANDS)
            .max(y_start + 1)
            .min(thumb_h);
        let (mut r_sum, mut g_sum, mut b_sum) = (0u64, 0u64, 0u64);
        let mut count = 0u64;
        for y in y_start..y_end {
            for x in 0..thumb_w {
                r_sum += rgb_slice[[y, x, 0]] as u64;
                g_sum += rgb_slice[[y, x, 1]] as u64;
                b_sum += rgb_slice[[y, x, 2]] as u64;
                count += 1;
            }
        }
        // Zero only for a height-0 thumbnail, which no valid file carries.
        let count = count.max(1);
        egui::Color32::from_rgb(
            (r_sum / count) as u8,
            (g_sum / count) as u8,
            (b_sum / count) as u8,
        )
    })
}

/// Image browser panel state.
pub(crate) struct ImageBrowser {
    /// Cached egui textures for thumbnails, keyed by image index within
    /// `cached_recon`.
    thumbnail_cache: HashMap<usize, egui::TextureHandle>,
    /// The reconstruction the cache was built from. Index keys alone were the
    /// bug the scene graph spec calls out: the cache was invalidated by image
    /// *count*, so two reconstructions with the same number of images shared
    /// each other's thumbnails. Keyed refs would be the other fix, but the
    /// strip only ever shows one reconstruction, so keeping the id here drops
    /// the stale textures instead of accumulating them.
    cached_recon: Option<ReconId>,
    /// Number of images when the cache was last built (for invalidation).
    cached_image_count: usize,
    /// How many times the node's display column had had rows filled in when
    /// the cache last caught up with it ([`DisplayThumbnails::fills`]): a
    /// column with more has rows whose textures are stale.
    cached_fills: u64,
    /// The display column the cache was built from, to tell a column built
    /// again, as one that gained rows for added images, from one with rows
    /// filled in ([`DisplayThumbnails::same_build`]).
    cached_build: Option<DisplayThumbnails>,
    /// How many leading characters of every image name the labels leave out
    /// ([`label::shared_prefix_chars`]). Dropped with the thumbnail cache, by a
    /// change of node or image count and by [`ImageBrowser::forget_recon`],
    /// which every image-set edit and cursor move calls, so it is computed
    /// again for each image set the strip shows.
    label_prefix: Option<usize>,
    /// The selected image index from the previous frame (for auto-scroll).
    prev_selected: Option<usize>,
    /// Index of the next thumbnail to lazily load.
    next_lazy_load: usize,
    /// Horizontal scroll offset in logical pixels.
    offset_x: f32,
    /// Previous frame's thumbnail height, for rescaling offset on resize.
    prev_img_height: f32,
    /// Navigation minibar below the thumbnail strip.
    minibar: NavigationMinibar,
    /// Animation playback state.
    animation: AnimationState,
    /// The thumbnail the image menu was opened on, by image index.
    menu_image: Option<usize>,
    /// Where the thumbnails and the image menu's entries landed on the last
    /// frame, for the headless tests to aim at.
    #[cfg(test)]
    hits: HashMap<egui::Id, egui::Rect>,
}

impl ImageBrowser {
    /// Creates a new image browser with empty cache.
    pub(crate) fn new() -> Self {
        Self {
            thumbnail_cache: HashMap::new(),
            cached_recon: None,
            cached_image_count: 0,
            cached_fills: 0,
            cached_build: None,
            label_prefix: None,
            prev_selected: None,
            next_lazy_load: 0,
            offset_x: 0.0,
            prev_img_height: 0.0,
            minibar: NavigationMinibar::new(),
            animation: AnimationState::new(),
            menu_image: None,
            #[cfg(test)]
            hits: HashMap::new(),
        }
    }

    /// The image animation playback shows next after `selected` of
    /// `num_images`, while it plays, for Image Detail to ask for that image's
    /// tiles a frame ahead; `None` while it is paused, for fewer than two
    /// images, and where it stops at `selected`.
    pub(crate) fn upcoming_image(
        &self,
        selected: Option<usize>,
        num_images: usize,
    ) -> Option<usize> {
        if !self.animation.playing || num_images < 2 {
            return None;
        }
        self.animation.step(selected.unwrap_or(0), num_images)
    }

    /// Where the element recorded under `id` landed on the last frame.
    #[cfg(test)]
    pub(crate) fn hit_rect(&self, id: egui::Id) -> Option<egui::Rect> {
        self.hits.get(&id).copied()
    }

    /// Drop everything cached for a reconstruction that has left the scene.
    ///
    /// The strip only ever shows one reconstruction, so this is normally
    /// handled by the `cached_recon` check in [`ImageBrowser::show`]; closing
    /// the node it was showing returns the textures without waiting for the
    /// next frame's switch.
    pub(crate) fn forget_recon(&mut self, id: ReconId) {
        if self.cached_recon == Some(id) {
            self.thumbnail_cache.clear();
            self.cached_recon = None;
            self.cached_image_count = 0;
            self.label_prefix = None;
            self.next_lazy_load = 0;
            self.prev_selected = None;
            self.offset_x = 0.0;
            self.minibar.invalidate();
            self.animation.reset();
            self.menu_image = None;
        }
    }

    /// Whether the minibar's colour barcode is built, for the tests: it is
    /// built only once every image's thumbnail is loaded.
    #[cfg(test)]
    pub(crate) fn has_barcode(&self) -> bool {
        self.minibar.color_barcode.is_some()
    }

    /// Show the image browser strip in the given UI region.
    ///
    /// Returns an [`ImageBrowserResponse`] indicating any selection changes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn show(
        &mut self,
        ui: &mut egui::Ui,
        recon: &SfmrReconstruction,
        recon_id: ReconId,
        // The node's display column: the file's thumbnails, or the rows the
        // open built from the .sift files and the photographs.
        display: Option<&DisplayThumbnails>,
        selected_image: Option<usize>,
        track_images: &[usize],
        hover_track_images: &[usize],
        sibling_images: &[usize],
        hovered_image: Option<usize>,
        camera_view_image: Option<usize>,
        // Whether a camera-view step waits for its photograph: playback holds
        // the image it shows until the step's photograph is drawn.
        camera_view_switching: bool,
        gesture_events: &[GestureEvent],
        scroll_input: &crate::platform::ScrollInput,
        // The image menu's view of the node, or `None` for no menu.
        menu: Option<&ImageMenu>,
        // Playback is a discrete command with a state of its own, so it
        // records; the per-frame selection advances it produces go through the
        // ordinary selection path and coalesce into one line under it.
        log: &mut ActionLog,
    ) -> ImageBrowserResponse {
        let mut response = ImageBrowserResponse {
            selection_changed: None,
            click: Click::Select,
            request_camera_view: None,
            request_camera_switch: None,
            hovered_image: None,
            has_pointer: false,
            menu_action: None,
            menu_opened: false,
        };
        #[cfg(test)]
        self.hits.clear();

        let num_images = recon.image_set.images.len();

        // Cache invalidation: if the reconstruction changed, clear everything.
        let rebuilt = match (&self.cached_build, display) {
            (Some(cached), Some(display)) => !cached.same_build(display),
            (None, None) => false,
            _ => true,
        };
        if self.cached_recon != Some(recon_id) || num_images != self.cached_image_count {
            self.cached_build = display.cloned();
            self.thumbnail_cache.clear();
            self.cached_recon = Some(recon_id);
            self.cached_image_count = num_images;
            self.label_prefix = None;
            self.next_lazy_load = 0;
            self.offset_x = 0.0;
            self.minibar.invalidate();
            self.animation.reset();
            self.menu_image = None;
            self.cached_fills = display.map_or(0, DisplayThumbnails::fills);
        }
        // A column built again, as one that gained rows for the images Add
        // Images appended: every texture and the barcode load again from it,
        // wherever the strip is scrolled, and the strip stays where it is. Its
        // count of fills starts again, so nothing kept from the old column
        // can be compared with it.
        else if rebuilt {
            self.cached_build = display.cloned();
            self.thumbnail_cache.clear();
            self.next_lazy_load = 0;
            self.minibar.invalidate();
            self.cached_fills = display.map_or(0, DisplayThumbnails::fills);
        }
        // Rows filled in since the textures were loaded, once their
        // photograph's mipmap was made: their textures go and load again
        // from the filled rows, and the barcode's columns for them are
        // written again, leaving the rest of it as it is.
        let fills = display.map_or(0, DisplayThumbnails::fills);
        if fills != self.cached_fills {
            if let Some(display) = display {
                let since = self.cached_fills;
                let filled: Vec<usize> = recon
                    .image_set
                    .images
                    .iter()
                    .enumerate()
                    .filter(|(_, image)| display.filled_after(since, &image.name))
                    .map(|(idx, _)| idx)
                    .collect();
                for idx in &filled {
                    self.thumbnail_cache.remove(idx);
                }
                self.patch_barcode(recon, Some(display), &filled);
            }
            self.cached_fills = fills;
            self.next_lazy_load = 0;
        }
        let label_prefix = *self.label_prefix.get_or_insert_with(|| {
            let names: Vec<&str> = recon
                .image_set
                .images
                .iter()
                .map(|image| image.name.as_str())
                .collect();
            label::shared_prefix_chars(&names)
        });

        // Lazy-load up to 8 thumbnails per frame (background loading). An image
        // with no picture is skipped rather than cached as a placeholder.
        let mut loaded_this_frame = 0;
        while loaded_this_frame < 8 && self.next_lazy_load < num_images {
            let idx = self.next_lazy_load;
            if !self.thumbnail_cache.contains_key(&idx)
                && self.load_thumbnail(ui.ctx(), recon, display, idx)
            {
                loaded_this_frame += 1;
            }
            self.next_lazy_load += 1;
        }
        // Request repaint if there are more thumbnails to load.
        if self.next_lazy_load < num_images {
            ui.ctx().request_repaint();
        }

        let spacing = 4.0_f32;
        let label_height = 18.0_f32;
        let minibar_height = 20.0_f32;
        let img_height = (ui.available_height() - label_height - minibar_height).max(16.0);

        // When the panel resizes, rescale offset_x so the viewport center stays anchored.
        if self.prev_img_height > 0.0 && img_height != self.prev_img_height {
            let panel_width = ui.available_width();
            let center = self.offset_x + panel_width / 2.0;
            let scale = img_height / self.prev_img_height;
            self.offset_x = (center * scale - panel_width / 2.0).max(0.0);
        }
        self.prev_img_height = img_height;

        // Compute layout: (x_start, width) for each thumbnail.
        let mut thumb_positions: Vec<(f32, f32)> = Vec::with_capacity(num_images);
        let mut x = 0.0_f32;
        for i in 0..num_images {
            // The shared camera's size, which is the image's: an intrinsic
            // adjustment leaves the size alone.
            let cam = &recon.image_set.cameras[recon.image_set.images[i].camera_index as usize];
            let aspect = cam.width as f32 / cam.height as f32;
            let w = img_height * aspect;
            thumb_positions.push((x, w));
            x += w + spacing;
        }
        let total_width = if num_images > 0 { x - spacing } else { 0.0 };

        // Allocate the full panel area for interaction.
        let (panel_response, painter) =
            ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
        let full_rect = panel_response.rect;

        // Split: thumbnail area on top, minibar at bottom.
        let minibar_rect = egui::Rect::from_min_max(
            egui::pos2(full_rect.left(), full_rect.bottom() - minibar_height),
            full_rect.max,
        );
        let panel_rect = egui::Rect::from_min_max(
            full_rect.min,
            egui::pos2(full_rect.right(), minibar_rect.top()),
        );

        // ── Input handling ─────────────────────────────────────────────

        // Check if the pointer is in the minibar for minibar-specific interaction.
        let pointer_pos = ui.input(|i| i.pointer.interact_pos());
        let pointer_in_minibar = pointer_pos
            .map(|p| minibar_rect.contains(p))
            .unwrap_or(false);

        // Play button rect on the left edge of the minibar (computed early for exclusion).
        let play_btn_size = minibar_height - 4.0;
        let play_btn_rect = egui::Rect::from_min_size(
            egui::pos2(minibar_rect.left() + 2.0, minibar_rect.top() + 2.0),
            egui::vec2(play_btn_size, play_btn_size),
        );
        let pointer_in_play_btn = pointer_pos
            .map(|p| play_btn_rect.contains(p))
            .unwrap_or(false);

        // Minibar: a left click or a left drag selects the image at that
        // position. egui's `drag_started()` and `dragged()` hold for any
        // button, so each drag here names the left one: a right or middle
        // drag on the minibar selects nothing. The play button is left out.
        let left = egui::PointerButton::Primary;
        if pointer_in_minibar && !pointer_in_play_btn && panel_response.drag_started_by(left) {
            self.minibar.dragging = true;
        }
        if !panel_response.dragged_by(left) {
            self.minibar.dragging = false;
        }

        let minibar_select = (self.minibar.dragging
            || (pointer_in_minibar && !pointer_in_play_btn && panel_response.clicked()))
            && num_images > 0;
        if minibar_select {
            if let Some(pos) = pointer_pos {
                let frac = ((pos.x - minibar_rect.left()) / minibar_rect.width()).clamp(0.0, 1.0);
                let idx = ((frac * num_images as f32) as usize).min(num_images - 1);
                response.selection_changed = Some(Some(idx));
                // A drag along the minibar selects as it goes; only a click
                // on it is a Ctrl-click.
                if !self.minibar.dragging {
                    response.click = Click::now(ui);
                }
            }
        }

        // ── Animation keyboard controls ──────────────────────────────
        // Read only while no text input or number box has the keyboard, the
        // arbitration every other window-wide key uses: a space typed into a
        // measurement's label is a space, and the arrows move its cursor.
        if num_images >= 2 && !ui.ctx().egui_wants_keyboard_input() {
            let space = ui.input(|i| i.key_pressed(egui::Key::Space));
            let left = ui.input(|i| i.key_pressed(egui::Key::ArrowLeft));
            let right = ui.input(|i| i.key_pressed(egui::Key::ArrowRight));
            let bracket_left = ui.input(|i| i.key_pressed(egui::Key::OpenBracket));
            let bracket_right = ui.input(|i| i.key_pressed(egui::Key::CloseBracket));

            if space {
                self.animation.playing = !self.animation.playing;
                if self.animation.playing {
                    self.animation.start(ui.input(|i| i.time));
                    // Auto-select first/last image if none selected.
                    if selected_image.is_none() {
                        let start = match self.animation.direction {
                            PlayDirection::Forward => 0,
                            PlayDirection::Backward => num_images - 1,
                        };
                        response.selection_changed = Some(Some(start));
                    }
                    log.record(
                        Kind::Animation,
                        format!("Animation playing at {} fps", self.animation.fps),
                    );
                } else {
                    log.record(
                        Kind::Animation,
                        format!("Animation paused at {}", image_name(recon, selected_image)),
                    );
                }
            }
            if left {
                if self.animation.playing {
                    log.record(
                        Kind::Animation,
                        format!("Animation paused at {}", image_name(recon, selected_image)),
                    );
                }
                self.animation.playing = false;
                let current = selected_image.unwrap_or(0);
                let prev = if current == 0 {
                    num_images - 1
                } else {
                    current - 1
                };
                response.selection_changed = Some(Some(prev));
                response.request_camera_switch = Some(prev);
            }
            if right {
                if self.animation.playing {
                    log.record(
                        Kind::Animation,
                        format!("Animation paused at {}", image_name(recon, selected_image)),
                    );
                }
                self.animation.playing = false;
                let current = selected_image.unwrap_or(0);
                let next = if current + 1 >= num_images {
                    0
                } else {
                    current + 1
                };
                response.selection_changed = Some(Some(next));
                response.request_camera_switch = Some(next);
            }
            if bracket_left {
                self.animation.fps = (self.animation.fps / 2.0).max(1.0);
            }
            if bracket_right {
                self.animation.fps = (self.animation.fps * 2.0).min(60.0);
            }
            if bracket_left || bracket_right {
                log.record(
                    Kind::Animation,
                    format!("Animation rate {} fps", self.animation.fps),
                );
            }
        }

        // ── Animation frame advance ──────────────────────────────────
        if self.animation.playing && num_images >= 2 {
            let (now, frame_dt) = ui.input(|i| (i.time, f64::from(i.unstable_dt)));

            // While the 3D view waits for the photograph of the image the
            // last frame stepped to, the animation holds on it rather than
            // step on, so every image is drawn with its own photograph and
            // the rate drops to the rate the photographs are read at.
            if self
                .animation
                .advance_due(now, frame_dt, camera_view_switching)
            {
                let current = selected_image.unwrap_or(0);
                let step = self.animation.step(current, num_images);
                let ended = step.is_none();
                if ended {
                    self.animation.playing = false;
                }
                let next = step.unwrap_or(current);
                if ended {
                    // The viewer's own doing, not the user's: nobody asked for
                    // this frame, the sequence simply ran out.
                    log.record_as(
                        Actor::Viewer,
                        Kind::Animation,
                        format!(
                            "Animation reached the end at {}",
                            image_name(recon, Some(current))
                        ),
                    );
                }
                if next != current {
                    response.selection_changed = Some(Some(next));
                    response.request_camera_switch = Some(next);
                }
            }
            ui.ctx().request_repaint();
        }

        // Pause animation on manual interaction (minibar click/drag).
        if minibar_select {
            if self.animation.playing {
                log.record(
                    Kind::Animation,
                    format!("Animation paused at {}", image_name(recon, selected_image)),
                );
            }
            self.animation.playing = false;
        }

        if !self.minibar.dragging {
            if crate::platform::pointer_in_rect(ui.ctx(), panel_rect) {
                // DirectManipulation gesture events → horizontal pan.
                for event in gesture_events {
                    if let GestureEvent::Pan { dx, .. } = event {
                        self.offset_x += *dx as f32;
                    }
                }

                // Scroll wheel / trackpad scroll → horizontal pan.
                // Uses pre-accumulated ScrollInput with DM-aware suppression.
                if scroll_input.has_trackpad_scroll() {
                    let delta = scroll_input.delta;
                    self.offset_x -= delta.x + delta.y;
                } else if scroll_input.has_mouse_wheel() {
                    let delta = scroll_input.delta;
                    let multiplier = if matches!(scroll_input.unit, egui::MouseWheelUnit::Line) {
                        50.0
                    } else {
                        200.0 // Page
                    };
                    self.offset_x -= (delta.x + delta.y) * multiplier;
                }
            }

            // Left-button drag → horizontal pan (grab the content). A right
            // or middle drag leaves the strip where it is.
            if panel_response.dragged_by(left) {
                self.offset_x -= panel_response.drag_delta().x;
            }
        }

        // Auto-scroll when the selection changes externally.
        let selection_changed_this_frame = selected_image != self.prev_selected;
        self.prev_selected = selected_image;

        if selection_changed_this_frame {
            if let Some(idx) = selected_image {
                if let Some(&(thumb_x, thumb_w)) = thumb_positions.get(idx) {
                    let visible_left = self.offset_x;
                    let visible_right = self.offset_x + panel_rect.width();
                    let thumb_center = thumb_x + thumb_w / 2.0;
                    if thumb_x < visible_left || thumb_x + thumb_w > visible_right {
                        self.offset_x = (thumb_center - panel_rect.width() / 2.0).max(0.0);
                    }
                }
            }
        }

        // Clamp offset to valid range.
        let max_offset = (total_width - panel_rect.width()).max(0.0);
        self.offset_x = self.offset_x.clamp(0.0, max_offset);

        // ── Rendering ──────────────────────────────────────────────────

        response.has_pointer = panel_response.hovered();
        let clicked = panel_response.clicked() && !pointer_in_minibar;
        let double_clicked = panel_response.double_clicked() && !pointer_in_minibar;
        let font = egui::FontId::proportional(11.0);

        for (i, &(pos_x, thumb_w)) in thumb_positions.iter().enumerate() {
            let screen_x = panel_rect.left() + pos_x - self.offset_x;

            // Cull thumbnails that are completely off-screen.
            if screen_x + thumb_w < panel_rect.left() || screen_x > panel_rect.right() {
                continue;
            }

            // Ensure thumbnail is loaded (may not have been lazy-loaded yet).
            if !self.thumbnail_cache.contains_key(&i) {
                self.load_thumbnail(ui.ctx(), recon, display, i);
            }

            let thumb_rect = egui::Rect::from_min_size(
                egui::pos2(screen_x, panel_rect.top()),
                egui::vec2(thumb_w, img_height),
            );

            // Draw thumbnail image or placeholder.
            if let Some(texture) = self.thumbnail_cache.get(&i) {
                let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
                let mut mesh = egui::Mesh::with_texture(texture.id());
                mesh.add_rect_with_uv(thumb_rect, uv, egui::Color32::WHITE);
                painter.add(egui::Shape::mesh(mesh));
            } else {
                painter.rect_filled(thumb_rect, 0.0, egui::Color32::from_gray(40));
            }

            // An image with no pose draws no frustum, so the strip is where it
            // says so: a mark in the thumbnail's corner, which the strip's
            // tooltip explains (`unposed`).
            if !recon.image_set.images[i].is_posed() {
                let galley = ui.ctx().fonts_mut(|fonts| {
                    fonts.layout_no_wrap(NO_POSE_MARK.to_owned(), font.clone(), MARK_COLOUR)
                });
                let at = thumb_rect.left_top() + egui::vec2(3.0, 3.0);
                let backing = egui::Rect::from_min_size(at, galley.size()).expand(2.0);
                painter.rect_filled(backing, 2.0, MARK_BACKING);
                painter.galley(at, galley, egui::Color32::WHITE);
            }

            // Hover-track border: soft semi-transparent orange when hovered
            // point observes this image. Larger and softer than the solid
            // selected-track border to feel transient rather than committed.
            let is_in_hover_track =
                !hover_track_images.is_empty() && hover_track_images.contains(&i);
            if is_in_hover_track && !track_images.contains(&i) {
                painter.rect_stroke(
                    thumb_rect.expand(5.0),
                    2.0,
                    egui::Stroke::new(
                        3.0_f32,
                        egui::Color32::from_rgba_unmultiplied(255, 165, 0, 120),
                    ),
                    egui::StrokeKind::Outside,
                );
            }

            // Hovered-image highlight from 3D viewer (bright white border,
            // matching the full-opacity white frustum hover in the 3D viewport).
            let is_hovered_from_3d = hovered_image == Some(i) && selected_image != Some(i);
            if is_hovered_from_3d {
                painter.rect_stroke(
                    thumb_rect.expand(1.0),
                    0.0,
                    egui::Stroke::new(2.0_f32, egui::Color32::WHITE),
                    egui::StrokeKind::Outside,
                );
            }

            // Concentric highlight borders (outermost to innermost):
            //   White  (6px) = camera view mode
            //   Orange (4px) = track membership
            //   Violet (3px) = taken through the selected camera
            //   Cyan   (2px) = image selection
            let is_camera_view = camera_view_image == Some(i);
            let is_in_track = track_images.contains(&i);
            let is_selected = selected_image == Some(i);
            // Ranked rather than mixed, matching the frustums: the selected
            // image and the selected point's track both outrank sharing a
            // lens, and an image is very often all three at once.
            let is_sibling = !is_selected && !is_in_track && sibling_images.contains(&i);
            if is_camera_view {
                painter.rect_stroke(
                    thumb_rect.expand(6.0),
                    0.0,
                    egui::Stroke::new(2.0_f32, egui::Color32::WHITE),
                    egui::StrokeKind::Outside,
                );
            }
            if is_in_track {
                painter.rect_stroke(
                    thumb_rect.expand(4.0),
                    0.0,
                    egui::Stroke::new(2.0_f32, egui::Color32::from_rgb(255, 165, 0)),
                    egui::StrokeKind::Outside,
                );
            }
            if is_sibling {
                // Thin: it marks a *set*, often a large one, and it is the
                // weakest of the three highlights.
                let [r, g, b] = crate::scene::SIBLING_HIGHLIGHT_RGB;
                painter.rect_stroke(
                    thumb_rect.expand(3.0),
                    0.0,
                    egui::Stroke::new(1.5_f32, egui::Color32::from_rgb(r, g, b)),
                    egui::StrokeKind::Outside,
                );
            }
            if is_selected {
                painter.rect_stroke(
                    thumb_rect.expand(2.0),
                    0.0,
                    egui::Stroke::new(2.0_f32, egui::Color32::CYAN),
                    egui::StrokeKind::Outside,
                );
            }

            // Label below the thumbnail: the name less the shared start, no
            // wider than the thumbnail, so it never reaches a neighbour's.
            let label_color = egui::Color32::from_gray(180);
            let text = label::label(
                &recon.image_set.images[i].name,
                label_prefix,
                thumb_w,
                |candidate| {
                    ui.ctx().fonts_mut(|fonts| {
                        fonts
                            .layout_no_wrap(candidate.to_owned(), font.clone(), label_color)
                            .rect
                            .width()
                    })
                },
            );
            painter.text(
                egui::pos2(
                    screen_x + thumb_w / 2.0,
                    panel_rect.top() + img_height + 2.0,
                ),
                egui::Align2::CENTER_TOP,
                text,
                font.clone(),
                label_color,
            );

            #[cfg(test)]
            self.hits.insert(thumbnail_id(i), thumb_rect);

            // Hit-test for click / double-click / hover on this thumbnail.
            if let Some(pos) = pointer_pos {
                if thumb_rect.contains(pos) {
                    // Report hover for cross-panel feedback.
                    response.hovered_image = Some(i);

                    // A Ctrl double-click is two Ctrl-clicks, and enters no
                    // camera view (G1).
                    let click = Click::now(ui);
                    if double_clicked && !click.toggles() {
                        self.animation.playing = false;
                        response.request_camera_view = Some(i);
                        response.selection_changed = Some(Some(i));
                    } else if clicked {
                        self.animation.playing = false;
                        response.selection_changed = Some(Some(i));
                        response.click = click;
                    }
                }
            }
        }

        // ── Hover tooltip ─────────────────────────────────────────────

        // On the strip's own response, so it is egui's ordinary tooltip: shown
        // after the hover delay, hidden by a click and while the image menu is
        // open, and placed beside the pointer so it does not cover the
        // thumbnail it names.
        if let Some(i) = response.hovered_image {
            let lines = hover_lines(recon, i);
            panel_response.clone().on_hover_ui_at_pointer(|ui| {
                for line in lines {
                    ui.add(egui::Label::new(line).wrap_mode(egui::TextWrapMode::Extend));
                }
            });
        }

        // ── Image menu ────────────────────────────────────────────────

        // A right click selects nothing, as it selects nothing on a Scene tree
        // image row: it opens the menu on the thumbnail under the pointer and
        // remembers which one, and a right click anywhere else closes it.
        let over = response.hovered_image.filter(|_| !pointer_in_minibar);
        if panel_response.clicked_by(egui::PointerButton::Secondary) {
            self.menu_image = over;
            response.menu_opened = over.is_some();
        }
        if let Some(menu) = menu {
            let index = self.menu_image;
            #[cfg(test)]
            let hits = &mut self.hits;
            crate::context_menu::on_secondary_click_where(&panel_response, over.is_some())
                .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                .show(|ui| {
                    let Some(index) = index else {
                        return;
                    };
                    let chosen = crate::image_menu::show(ui, index, menu, &mut |_key, _entry| {
                        #[cfg(test)]
                        hits.insert(menu_entry_id(_key, index), _entry.rect);
                    });
                    if let Some(action) = chosen {
                        response.menu_action = Some((index, action));
                    }
                });
        }

        // ── Navigation minibar ────────────────────────────────────────

        // Build barcode texture once every row is cached; an image with no
        // picture is never cached, and leaves the minibar without a barcode.
        if self.minibar.color_barcode.is_none()
            && self.thumbnail_cache.len() == num_images
            && num_images > 0
        {
            self.build_barcode(ui.ctx(), recon, display);
        }

        // Background: dark fill.
        painter.rect_filled(minibar_rect, 0.0, egui::Color32::from_gray(20));

        // Color barcode.
        if let Some(tex) = &self.minibar.color_barcode {
            let uv = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
            let mut mesh = egui::Mesh::with_texture(tex.id());
            mesh.add_rect_with_uv(minibar_rect, uv, egui::Color32::WHITE);
            painter.add(egui::Shape::mesh(mesh));
        }

        // Play controls overlay on left edge of minibar (uses pre-computed play_btn_rect).
        {
            let btn_center = play_btn_rect.center();
            let half = play_btn_size / 2.0 - 2.0;

            // Draw play or pause icon.
            if self.animation.playing {
                // Pause: two vertical bars.
                let bar_w = 2.0;
                let gap = 2.0;
                painter.rect_filled(
                    egui::Rect::from_min_size(
                        egui::pos2(btn_center.x - gap - bar_w, btn_center.y - half),
                        egui::vec2(bar_w, half * 2.0),
                    ),
                    0.0,
                    egui::Color32::WHITE,
                );
                painter.rect_filled(
                    egui::Rect::from_min_size(
                        egui::pos2(btn_center.x + gap, btn_center.y - half),
                        egui::vec2(bar_w, half * 2.0),
                    ),
                    0.0,
                    egui::Color32::WHITE,
                );
            } else {
                // Play: right-pointing triangle.
                let points = vec![
                    egui::pos2(btn_center.x - half * 0.6, btn_center.y - half),
                    egui::pos2(btn_center.x + half * 0.8, btn_center.y),
                    egui::pos2(btn_center.x - half * 0.6, btn_center.y + half),
                ];
                painter.add(egui::Shape::convex_polygon(
                    points,
                    egui::Color32::WHITE,
                    egui::Stroke::NONE,
                ));
            }

            // Click on play button toggles playback.
            if pointer_in_play_btn && panel_response.clicked() {
                self.animation.playing = !self.animation.playing;
                if self.animation.playing {
                    self.animation.start(ui.input(|i| i.time));
                    if selected_image.is_none() && num_images >= 2 {
                        response.selection_changed = Some(Some(0));
                    }
                }
            }

            // FPS label to the right of the button.
            let fps_text = if self.animation.fps == self.animation.fps.floor() {
                format!("{} fps", self.animation.fps as u32)
            } else {
                format!("{:.1} fps", self.animation.fps)
            };
            painter.text(
                egui::pos2(play_btn_rect.right() + 4.0, btn_center.y),
                egui::Align2::LEFT_CENTER,
                fps_text,
                egui::FontId::proportional(10.0),
                egui::Color32::from_gray(180),
            );
        }

        // Viewport indicator: semi-transparent overlay showing the visible portion.
        if total_width > 0.0 {
            let vis_frac_start = self.offset_x / total_width;
            let vis_frac_end = (self.offset_x + panel_rect.width()) / total_width;
            let ind_left = minibar_rect.left() + vis_frac_start * minibar_rect.width();
            let ind_right = minibar_rect.left() + vis_frac_end.min(1.0) * minibar_rect.width();
            let ind_rect = egui::Rect::from_min_max(
                egui::pos2(ind_left, minibar_rect.top()),
                egui::pos2(ind_right, minibar_rect.bottom()),
            );
            painter.rect_stroke(
                ind_rect,
                0.0,
                egui::Stroke::new(1.0_f32, egui::Color32::WHITE),
                egui::StrokeKind::Outside,
            );
        }

        // Selection ticks.
        if num_images > 0 {
            let tick_width = 2.0_f32;
            // Cyan tick for selected image.
            if let Some(idx) = selected_image {
                let frac = (idx as f32 + 0.5) / num_images as f32;
                let x = minibar_rect.left() + frac * minibar_rect.width();
                let tick_rect = egui::Rect::from_min_max(
                    egui::pos2(x - tick_width / 2.0, minibar_rect.top()),
                    egui::pos2(x + tick_width / 2.0, minibar_rect.bottom()),
                );
                painter.rect_filled(tick_rect, 0.0, egui::Color32::CYAN);
            }
            // Orange ticks for track images.
            let track_color = egui::Color32::from_rgb(255, 165, 0);
            for &idx in track_images {
                let frac = (idx as f32 + 0.5) / num_images as f32;
                let x = minibar_rect.left() + frac * minibar_rect.width();
                let tick_rect = egui::Rect::from_min_max(
                    egui::pos2(x - tick_width / 2.0, minibar_rect.top()),
                    egui::pos2(x + tick_width / 2.0, minibar_rect.bottom()),
                );
                painter.rect_filled(tick_rect, 0.0, track_color);
            }
        }

        response
    }

    /// Build the color barcode texture from thumbnail vertical band averages.
    ///
    /// Each image contributes a column of [`BARCODE_BANDS`] pixels, where each
    /// pixel is the average color of the corresponding horizontal band of the
    /// thumbnail ([`barcode_column`]).
    fn build_barcode(
        &mut self,
        ctx: &egui::Context,
        recon: &SfmrReconstruction,
        display: Option<&DisplayThumbnails>,
    ) {
        let num_images = recon.image_set.images.len();
        let rows: Option<Vec<_>> = (0..num_images)
            .map(|i| row_for(display, recon, i))
            .collect();
        let Some(rows) = rows else {
            return;
        };
        // Texture layout: width = num_images, height = BARCODE_BANDS,
        // row-major (top to bottom).
        let mut pixels = vec![egui::Color32::BLACK; num_images * BARCODE_BANDS];
        for (i, row) in rows.into_iter().enumerate() {
            for (band, colour) in barcode_column(row).into_iter().enumerate() {
                pixels[band * num_images + i] = colour;
            }
        }
        let image = egui::ColorImage::new([num_images, BARCODE_BANDS], pixels.clone());
        let texture = ctx.load_texture("minibar_barcode", image, egui::TextureOptions::LINEAR);
        self.minibar.color_barcode = Some(texture);
        self.minibar.barcode_pixels = pixels;
        self.minibar.cached_image_count = num_images;
    }

    /// Write again the barcode columns of the images `filled`, whose display
    /// rows a fill has just replaced, from their rows as they are now, and
    /// leave every other column as it is: the same pixels a build of the whole
    /// barcode would give, for the cost of the filled rows alone. Nothing to
    /// do before the barcode is built, which reads the rows as they are then.
    fn patch_barcode(
        &mut self,
        recon: &SfmrReconstruction,
        display: Option<&DisplayThumbnails>,
        filled: &[usize],
    ) {
        let num_images = recon.image_set.images.len();
        let minibar = &mut self.minibar;
        let Some(texture) = minibar.color_barcode.as_mut() else {
            return;
        };
        if minibar.barcode_pixels.len() != num_images * BARCODE_BANDS {
            minibar.invalidate();
            return;
        }
        for &i in filled {
            let Some(row) = row_for(display, recon, i) else {
                continue;
            };
            let column = barcode_column(row);
            for (band, &colour) in column.iter().enumerate() {
                minibar.barcode_pixels[band * num_images + i] = colour;
            }
            texture.set_partial(
                [i, 0],
                egui::ColorImage::new([1, BARCODE_BANDS], column.to_vec()),
                egui::TextureOptions::LINEAR,
            );
        }
    }

    /// Load a single thumbnail into the texture cache, when there is a picture.
    ///
    /// Returns whether it did: an image with no row is not cached, so its cell
    /// keeps the placeholder.
    fn load_thumbnail(
        &mut self,
        ctx: &egui::Context,
        recon: &SfmrReconstruction,
        display: Option<&DisplayThumbnails>,
        idx: usize,
    ) -> bool {
        let Some(row) = row_for(display, recon, idx) else {
            return false;
        };
        let image = thumbnail_color_image(row);
        let texture = ctx.load_texture(format!("thumb_{idx}"), image, egui::TextureOptions::LINEAR);
        self.thumbnail_cache.insert(idx, texture);
        true
    }
}
