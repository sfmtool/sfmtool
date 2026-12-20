// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The strip's labels, its hover tooltip and its animation keys,
//! drawn headless through whole egui frames, and the animation's schedule
//! of advances over given frame times.

use std::path::Path;

use eframe::egui;
use sfmtool_core::SfmrReconstruction;

use super::{thumbnail_id, ImageBrowser};
use crate::action_log::ActionLog;
use crate::click::Click;
use crate::elide::ELLIPSIS;
use crate::scene::ReconId;
use crate::test_support::PaintedText;

const SEOUL_BULL_V02: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v02.sfmr"
);
const KERRY_PARK_V01: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../test-data/images/kerry_park/kerry_park_ground_truth_v01.sfmr"
);

fn load(path: &str) -> SfmrReconstruction {
    SfmrReconstruction::load(Path::new(path), &sfmtool_core::progress::Progress::none())
        .expect("the ground truth loads")
}

/// One frame of the strip over `recon` in a window of `size`, with `events`
/// delivered; returns every string it painted.
fn frame(
    browser: &mut ImageBrowser,
    ctx: &egui::Context,
    recon: &SfmrReconstruction,
    id: ReconId,
    size: egui::Vec2,
    events: Vec<egui::Event>,
) -> Vec<PaintedText> {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
        events,
        ..Default::default()
    };
    let scroll = crate::platform::ScrollInput::default();
    let mut log = ActionLog::default();
    crate::test_support::painted_text_rects(ctx, input, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            browser.show(
                ui,
                recon,
                id,
                None,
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
    })
}

/// Each thumbnail's rect and the label drawn under it, for every thumbnail on
/// screen, in image order.
fn labels(recon: &SfmrReconstruction, size: egui::Vec2) -> Vec<(usize, egui::Rect, PaintedText)> {
    let mut browser = ImageBrowser::new();
    let ctx = egui::Context::default();
    let id = ReconId::next();
    frame(&mut browser, &ctx, recon, id, size, Vec::new());
    let texts = frame(&mut browser, &ctx, recon, id, size, Vec::new());
    let mut out = Vec::new();
    for i in 0..recon.image_set.images.len() {
        let Some(thumb) = browser.hit_rect(thumbnail_id(i)) else {
            continue;
        };
        let under: Vec<&PaintedText> = texts
            .iter()
            .filter(|t| {
                (t.rect.center().x - thumb.center().x).abs() < 0.5
                    && t.rect.top() >= thumb.bottom()
                    && t.rect.top() <= thumb.bottom() + 4.0
            })
            .collect();
        assert_eq!(under.len(), 1, "image {i}: {under:?}");
        out.push((i, thumb, under[0].clone()));
    }
    out
}

/// No label is wider than its thumbnail or reaches its neighbour's.
fn assert_fit(drawn: &[(usize, egui::Rect, PaintedText)]) {
    for (i, thumb, text) in drawn {
        assert!(
            text.rect.width() <= thumb.width() + 0.01,
            "image {i}: {:?} is {} wide in a {} thumbnail",
            text.text,
            text.rect.width(),
            thumb.width()
        );
    }
    for pair in drawn.windows(2) {
        let (a, b) = (&pair[0].2, &pair[1].2);
        assert!(
            a.rect.right() <= b.rect.left(),
            "{:?} overlaps {:?}",
            a.text,
            b.text
        );
    }
}

#[test]
fn seoul_bull_thumbnails_are_labelled_with_their_numbers() {
    let recon = load(SEOUL_BULL_V02);
    let drawn = labels(&recon, egui::vec2(3000.0, 260.0));
    assert_eq!(drawn.len(), 17, "every thumbnail fits on screen");
    for (i, _, text) in &drawn {
        assert_eq!(text.text, format!("{ELLIPSIS}{:02}.jpg", i + 1));
    }
    assert_fit(&drawn);
}

#[test]
fn kerry_park_thumbnails_are_labelled_with_their_sensor_and_frame() {
    let recon = load(KERRY_PARK_V01);
    let drawn = labels(&recon, egui::vec2(9000.0, 220.0));
    assert_eq!(drawn.len(), 48, "every thumbnail fits on screen");
    for (i, _, text) in &drawn {
        let name = &recon.image_set.images[*i].name;
        let sensor = name.strip_prefix("fisheye_").expect("a rig name");
        assert_eq!(text.text, format!("{ELLIPSIS}{sensor}"));
    }
    assert_eq!(drawn[0].2.text, "\u{2026}left/frame_01.jpg");
    assert_fit(&drawn);
}

/// A strip too short for the names shortens each in the middle, keeping the
/// mark, the sensor's start and the extension, and still fits.
#[test]
fn narrow_kerry_park_thumbnails_shorten_their_labels() {
    let recon = load(KERRY_PARK_V01);
    let drawn = labels(&recon, egui::vec2(3000.0, 120.0));
    assert!(drawn.len() > 2, "{} on screen", drawn.len());
    for (i, thumb, text) in &drawn {
        assert!(thumb.width() < 90.0, "image {i}: {} wide", thumb.width());
        assert!(
            text.text.starts_with(ELLIPSIS),
            "image {i}: {:?}",
            text.text
        );
        assert_eq!(
            text.text.matches(ELLIPSIS).count(),
            2,
            "image {i}: {:?}",
            text.text
        );
        assert!(text.text.ends_with(".jpg"), "image {i}: {:?}", text.text);
    }
    assert_fit(&drawn);
}

/// Hovering a thumbnail shows the image's stored name, the path it is read
/// from, and its index, camera and pose.
#[test]
fn hovering_a_thumbnail_names_the_image_in_full() {
    let mut recon = load(SEOUL_BULL_V02);
    recon.image_set.images[4].translation_xyz.x = f64::NAN;
    let size = egui::vec2(3000.0, 260.0);
    let mut browser = ImageBrowser::new();
    let ctx = egui::Context::default();
    ctx.all_styles_mut(|style| {
        style.interaction.tooltip_delay = 0.0;
        style.interaction.tooltip_grace_time = 0.0;
    });
    let id = ReconId::next();
    let hover = |browser: &mut ImageBrowser, i: usize| -> Vec<String> {
        frame(browser, &ctx, &recon, id, size, Vec::new());
        let at = browser
            .hit_rect(thumbnail_id(i))
            .expect("on screen")
            .center();
        frame(
            browser,
            &ctx,
            &recon,
            id,
            size,
            vec![egui::Event::PointerMoved(at)],
        );
        for _ in 0..4 {
            frame(browser, &ctx, &recon, id, size, Vec::new());
        }
        frame(browser, &ctx, &recon, id, size, Vec::new())
            .into_iter()
            .map(|t| t.text)
            .collect()
    };

    let texts = hover(&mut browser, 3);
    let path = recon
        .workspace_dir
        .join("seoul_bull_sculpture_04.jpg")
        .display()
        .to_string();
    for line in [
        "seoul_bull_sculpture_04.jpg",
        &path,
        "image index 3 (0-based, 17 images), camera 0",
    ] {
        assert!(texts.iter().any(|t| t == line), "{line:?} in {texts:?}");
    }

    let texts = hover(&mut browser, 4);
    assert!(
        texts
            .iter()
            .any(|t| t == "image index 4 (0-based, 17 images), camera 0, unposed"),
        "{texts:?}"
    );
}

/// The tooltip's third line ends with `colour calibrated` for an image the
/// colour model holds as calibrated, and says nothing of colour for one it
/// does not.
#[test]
fn the_tooltip_says_which_images_are_colour_calibrated() {
    use crate::state::edits::colour_model_tests::{calibrated_demo, with_images_not_calibrated};
    let recon = with_images_not_calibrated(calibrated_demo(), &[0]);
    assert_eq!(
        super::hover_lines(&recon, 0)[2],
        "image index 0 (0-based, 5 images), camera 0"
    );
    assert_eq!(
        super::hover_lines(&recon, 1)[2],
        "image index 1 (0-based, 5 images), camera 0, colour calibrated"
    );
}

/// An image with no pose, such as one Add Images appended after the posed
/// ones, is drawn with the `no pose` mark in its thumbnail's corner, and the
/// posed images are not.
#[test]
fn an_unposed_image_carries_the_no_pose_mark_on_its_thumbnail() {
    let mut recon = SfmrReconstruction::demo(16);
    let mut unposed = recon.image_set.images[7].clone();
    unposed.name = "image_008.jpg".to_string();
    unposed.translation_xyz.x = f64::NAN;
    recon.image_set.images.push(unposed);
    recon.metadata.image_count = recon.image_set.images.len() as u32;
    recon.rebuild_derived_fields();

    let size = egui::vec2(3000.0, 260.0);
    let mut browser = ImageBrowser::new();
    let ctx = egui::Context::default();
    let id = ReconId::next();
    frame(&mut browser, &ctx, &recon, id, size, Vec::new());
    let texts = frame(&mut browser, &ctx, &recon, id, size, Vec::new());
    let marks: Vec<&PaintedText> = texts
        .iter()
        .filter(|t| t.text == super::NO_POSE_MARK)
        .collect();
    assert_eq!(marks.len(), 1, "one unposed image, one mark: {texts:?}");
    let thumbnail = browser.hit_rect(thumbnail_id(8)).expect("on screen");
    assert!(
        thumbnail.contains(marks[0].rect.center()),
        "the mark {:?} is not on the unposed image's thumbnail {thumbnail:?}",
        marks[0].rect
    );
}

/// While animation plays, the image it shows next is the one after the
/// selection in its direction, wrapping round when it loops; paused, or at
/// the end of a sequence that does not loop, there is none.
#[test]
fn the_upcoming_image_is_the_one_animation_shows_next() {
    let mut browser = ImageBrowser::new();
    assert_eq!(browser.upcoming_image(Some(3), 17), None, "paused");
    browser.animation.playing = true;
    assert_eq!(browser.upcoming_image(Some(3), 17), Some(4));
    assert_eq!(browser.upcoming_image(None, 17), Some(1));
    assert_eq!(browser.upcoming_image(Some(16), 17), Some(0), "looping");
    assert_eq!(browser.upcoming_image(Some(0), 1), None, "one image");
    browser.animation.direction = super::PlayDirection::Backward;
    assert_eq!(browser.upcoming_image(Some(3), 17), Some(2));
    assert_eq!(browser.upcoming_image(Some(0), 17), Some(16), "looping");
    browser.animation.looping = false;
    assert_eq!(browser.upcoming_image(Some(0), 17), None, "the start");
    browser.animation.direction = super::PlayDirection::Forward;
    assert_eq!(browser.upcoming_image(Some(16), 17), None, "the end");
}

/// Rows of the node's display column filled in after the open, once their
/// photographs' mipmaps are made: the strip loads their textures again from
/// the filled rows and writes their barcode columns again, and keeps every other
/// texture.
#[test]
fn rows_filled_in_after_the_open_are_loaded_again() {
    use crate::display_thumbnails::tests::{column_awaiting, flat_row};
    use crate::display_thumbnails::DisplayThumbnails;

    let mut recon = SfmrReconstruction::demo(16);
    recon.workspace_dir = std::path::PathBuf::from("ws");
    let built = column_awaiting(&recon, &[2]);
    let mut browser = ImageBrowser::new();
    let ctx = egui::Context::default();
    let id = ReconId::next();
    let run = |browser: &mut ImageBrowser, display: &DisplayThumbnails| {
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(2400.0, 200.0),
            )),
            ..Default::default()
        };
        let scroll = crate::platform::ScrollInput::default();
        let mut log = ActionLog::default();
        let mut output = ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| {
                browser.show(
                    ui,
                    &recon,
                    id,
                    Some(display),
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
        // The textures the frame set, taken so the delta is not dropped unapplied.
        let set = std::mem::take(&mut output.textures_delta.set);
        output.textures_delta.clear();
        set
    };
    let ids = |browser: &ImageBrowser| -> Vec<Option<egui::TextureId>> {
        (0..recon.image_set.images.len())
            .map(|i| browser.thumbnail_cache.get(&i).map(egui::TextureHandle::id))
            .collect()
    };
    run(&mut browser, &built);
    run(&mut browser, &built);
    let before = ids(&browser);
    assert!(before.iter().all(Option::is_some), "every row is loaded");
    let barcode = browser
        .minibar
        .color_barcode
        .as_ref()
        .map(egui::TextureHandle::id);
    assert!(barcode.is_some());

    let path = recon.workspace_dir.join(&recon.image_set.images[2].name);
    let filled = built.with_rows(&[(path, flat_row([1, 2, 3]))]).unwrap();
    let output = run(&mut browser, &filled);
    let after = ids(&browser);
    for (i, (a, b)) in before.iter().zip(&after).enumerate() {
        assert_eq!(a == b, i != 2, "image {i}");
    }
    let new = after[2].unwrap();
    let delta = output
        .iter()
        .find(|entry| *entry.0 == new)
        .and_then(|entry| entry.1.first())
        .expect("the filled row's texture is uploaded");
    let egui::ImageData::Color(image) = &delta.image;
    assert_eq!(image.pixels()[0].to_array(), [1, 2, 3, 255]);
    // The barcode keeps its texture, and only image 2's column is written,
    // to what a build of the whole barcode over the filled column gives.
    let kept = browser
        .minibar
        .color_barcode
        .as_ref()
        .map(egui::TextureHandle::id);
    assert_eq!(kept, barcode, "the barcode is not built again");
    let writes: Vec<&egui::epaint::ImageDelta> = output
        .iter()
        .filter(|entry| Some(*entry.0) == barcode)
        .flat_map(|entry| entry.1.iter())
        .collect();
    assert_eq!(writes.len(), 1);
    assert_eq!(writes[0].pos, Some([2, 0]));
    assert_eq!(writes[0].image.resolution(), [1, 8]);
    let mut whole = ImageBrowser::new();
    run(&mut whole, &filled);
    run(&mut whole, &filled);
    assert!(whole.minibar.color_barcode.is_some());
    assert_eq!(browser.minibar.barcode_pixels, whole.minibar.barcode_pixels);
    let egui::ImageData::Color(column) = &writes[0].image;
    let n = recon.image_set.images.len();
    let expected: Vec<egui::Color32> = (0..8)
        .map(|band| whole.minibar.barcode_pixels[band * n + 2])
        .collect();
    assert_eq!(column.pixels(), expected);
    assert_eq!(expected[0].to_array(), [1, 2, 3, 255]);

    let output = run(&mut browser, &filled);
    assert_eq!(ids(&browser), after);
    assert!(output.is_empty(), "nothing loads again");
}

/// A column that gains a row for an added image is a new build, whose count
/// of fills starts again; a mipmap fill of another row landing on it in the
/// same frame must still reach the strip, whose thumbnails and barcode are
/// then loaded again from the new column rather than kept from the old one.
#[test]
fn a_column_that_gains_rows_is_loaded_again_with_a_fill_landed_on_it() {
    use crate::display_thumbnails::tests::{column_awaiting, flat_row};
    use crate::display_thumbnails::DisplayThumbnails;
    use crate::display_thumbnails::PLACEHOLDER_GREY;
    use std::collections::HashMap;

    let mut opened = SfmrReconstruction::demo(16);
    opened.workspace_dir = std::path::PathBuf::from("ws");
    let path = |i: usize| opened.workspace_dir.join(&opened.image_set.images[i].name);
    let mut added = opened.clone();
    let mut extra = added.image_set.images[7].clone();
    extra.name = "image_008.jpg".to_string();
    extra.translation_xyz.x = f64::NAN;
    added.image_set.images.push(extra);
    added.metadata.image_count = added.image_set.images.len() as u32;
    added.rebuild_derived_fields();

    let built = column_awaiting(&opened, &[2, 5]);
    let mut browser = ImageBrowser::new();
    let ctx = egui::Context::default();
    let id = ReconId::next();
    // Every texture a frame uploaded, by texture, so the pixels a thumbnail
    // ends up drawn with can be read back.
    let uploads: std::cell::RefCell<HashMap<egui::TextureId, [u8; 4]>> = Default::default();
    let run =
        |browser: &mut ImageBrowser, recon: &SfmrReconstruction, display: &DisplayThumbnails| {
            let input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(2400.0, 200.0),
                )),
                ..Default::default()
            };
            let scroll = crate::platform::ScrollInput::default();
            let mut log = ActionLog::default();
            let mut output = ctx.run_ui(input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| {
                    browser.show(
                        ui,
                        recon,
                        id,
                        Some(display),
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
            for (texture, deltas) in std::mem::take(&mut output.textures_delta.set) {
                for delta in deltas {
                    let egui::ImageData::Color(image) = &delta.image;
                    uploads
                        .borrow_mut()
                        .insert(texture, image.pixels()[0].to_array());
                }
            }
            output.textures_delta.clear();
        };
    let drawn = |browser: &ImageBrowser, i: usize| {
        let texture = browser.thumbnail_cache.get(&i).expect("loaded").id();
        uploads.borrow()[&texture]
    };

    // The open's column, then a fill of image 2, over the value as opened.
    let once = built.with_rows(&[(path(2), flat_row([1, 2, 3]))]).unwrap();
    for display in [&*built, &*built, &once, &once] {
        run(&mut browser, &opened, display);
    }
    assert_eq!(
        drawn(&browser, 5),
        [PLACEHOLDER_GREY, PLACEHOLDER_GREY, PLACEHOLDER_GREY, 255]
    );
    // Images added: the version lands first, its new image with no row in the
    // column yet.
    for _ in 0..3 {
        run(&mut browser, &added, &once);
    }
    assert!(!browser.has_barcode());
    // Then the column gains the row, and image 5's fill lands on the grown
    // column in the same frame.
    let grown = once
        .with_names(&[("image_008.jpg".to_string(), flat_row([7, 8, 9]))])
        .unwrap();
    let filled = grown.with_rows(&[(path(5), flat_row([4, 5, 6]))]).unwrap();
    for _ in 0..3 {
        run(&mut browser, &added, &filled);
    }
    assert!(browser.has_barcode());
    assert_eq!(drawn(&browser, 2), [1, 2, 3, 255]);
    assert_eq!(
        drawn(&browser, 5),
        [4, 5, 6, 255],
        "image 5 kept its placeholder"
    );
    assert_eq!(drawn(&browser, 8), [7, 8, 9, 255]);
}

/// One frame of the strip below a one-line text field, with `events`
/// delivered; `focus` asks for the field to take the keyboard. Returns the
/// strip's response.
fn frame_beside_field(
    browser: &mut ImageBrowser,
    ctx: &egui::Context,
    recon: &SfmrReconstruction,
    id: ReconId,
    text: &mut String,
    focus: bool,
    events: Vec<egui::Event>,
) -> super::ImageBrowserResponse {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1200.0, 300.0),
        )),
        events,
        ..Default::default()
    };
    let scroll = crate::platform::ScrollInput::default();
    let mut log = ActionLog::default();
    let mut response = None;
    crate::test_support::run_frame_headless(ctx, input, |ui| {
        egui::Panel::top("field").show(ui, |ui| {
            let field = ui.text_edit_singleline(text);
            if focus {
                field.request_focus();
            }
        });
        egui::CentralPanel::default().show(ui, |ui| {
            response = Some(browser.show(
                ui,
                recon,
                id,
                None,
                Some(3),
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
            ));
        });
    });
    response.expect("the strip was shown")
}

/// A press of `key`, with no modifier held.
fn key(key: egui::Key) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    }
}

/// Space, the arrows and the brackets drive animation only while no text
/// input has the keyboard: typed into a field they are the field's, and with
/// no field focused they still play, step and change the rate.
#[test]
fn animation_keys_leave_a_focused_text_field_alone() {
    let recon = SfmrReconstruction::demo(16);
    let ctx = egui::Context::default();
    let id = ReconId::next();
    let mut browser = ImageBrowser::new();
    let mut text = String::from("label");

    // The field takes the keyboard, then is typed into.
    frame_beside_field(&mut browser, &ctx, &recon, id, &mut text, true, Vec::new());
    assert!(
        ctx.egui_wants_keyboard_input(),
        "the field has the keyboard"
    );
    frame_beside_field(
        &mut browser,
        &ctx,
        &recon,
        id,
        &mut text,
        false,
        vec![key(egui::Key::Space), egui::Event::Text(" ".to_string())],
    );
    assert!(text.ends_with(' '), "the space reached the field: {text:?}");
    assert!(
        !browser.animation.playing,
        "a typed space played the animation"
    );
    let fps = browser.animation.fps;
    for k in [
        egui::Key::ArrowLeft,
        egui::Key::ArrowRight,
        egui::Key::OpenBracket,
        egui::Key::CloseBracket,
    ] {
        let response = frame_beside_field(
            &mut browser,
            &ctx,
            &recon,
            id,
            &mut text,
            false,
            vec![key(k)],
        );
        assert_eq!(response.selection_changed, None, "{k:?} stepped the strip");
        assert_eq!(browser.animation.fps, fps, "{k:?} changed the rate");
    }

    // With the keyboard free, the same keys are the animation's.
    ctx.memory_mut(|m| m.surrender_focus(m.focused().expect("still focused")));
    frame_beside_field(&mut browser, &ctx, &recon, id, &mut text, false, Vec::new());
    assert!(!ctx.egui_wants_keyboard_input(), "the field let go");
    let response = frame_beside_field(
        &mut browser,
        &ctx,
        &recon,
        id,
        &mut text,
        false,
        vec![key(egui::Key::ArrowRight)],
    );
    assert_eq!(response.selection_changed, Some(Some(4)));
    let response = frame_beside_field(
        &mut browser,
        &ctx,
        &recon,
        id,
        &mut text,
        false,
        vec![key(egui::Key::ArrowLeft)],
    );
    assert_eq!(response.selection_changed, Some(Some(2)));
    frame_beside_field(
        &mut browser,
        &ctx,
        &recon,
        id,
        &mut text,
        false,
        vec![key(egui::Key::CloseBracket)],
    );
    assert_eq!(browser.animation.fps, fps * 2.0);
    frame_beside_field(
        &mut browser,
        &ctx,
        &recon,
        id,
        &mut text,
        false,
        vec![key(egui::Key::Space)],
    );
    assert!(browser.animation.playing, "Space plays");
}

/// One frame of the strip over `recon` with `selected` the selected image and
/// `events` delivered; returns what the strip asked for.
fn respond(
    browser: &mut ImageBrowser,
    ctx: &egui::Context,
    recon: &SfmrReconstruction,
    id: ReconId,
    selected: Option<usize>,
    events: Vec<egui::Event>,
) -> super::ImageBrowserResponse {
    respond_in(
        browser,
        ctx,
        recon,
        id,
        selected,
        events,
        egui::vec2(3000.0, 260.0),
    )
}

/// [`respond`] in a window of `size`.
fn respond_in(
    browser: &mut ImageBrowser,
    ctx: &egui::Context,
    recon: &SfmrReconstruction,
    id: ReconId,
    selected: Option<usize>,
    events: Vec<egui::Event>,
    size: egui::Vec2,
) -> super::ImageBrowserResponse {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, size)),
        events,
        ..Default::default()
    };
    let scroll = crate::platform::ScrollInput::default();
    let mut log = ActionLog::default();
    let mut response = None;
    crate::test_support::run_frame_headless(ctx, input, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            response = Some(browser.show(
                ui,
                recon,
                id,
                None,
                selected,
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
            ));
        });
    });
    response.expect("the strip was drawn")
}

/// Click `times` times at `pos` with `modifiers` held, all in one frame.
fn clicks_at(pos: egui::Pos2, times: usize, modifiers: egui::Modifiers) -> Vec<egui::Event> {
    let mut events = vec![
        egui::Event::ModifiersChanged(modifiers),
        egui::Event::PointerMoved(pos),
    ];
    for _ in 0..times {
        for pressed in [true, false] {
            events.push(egui::Event::PointerButton {
                pos,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers,
            });
        }
    }
    events
}

/// A Ctrl-click on a thumbnail or on the minibar reports its image with the
/// Ctrl-click (G1), which the dock hands to `AppState::click_image`; a plain
/// click reports a click. A Ctrl double-click on a thumbnail is two
/// Ctrl-clicks and enters no camera view, where a double-click does.
#[test]
fn a_ctrl_click_on_a_thumbnail_or_the_minibar_reports_the_ctrl_click() {
    let recon = load(SEOUL_BULL_V02);
    let mut browser = ImageBrowser::new();
    let ctx = egui::Context::default();
    let id = ReconId::next();
    let ctrl = egui::Modifiers::CTRL | egui::Modifiers::COMMAND;
    let none = egui::Modifiers::NONE;
    respond(&mut browser, &ctx, &recon, id, Some(3), Vec::new());
    let at = browser
        .hit_rect(thumbnail_id(3))
        .expect("on screen")
        .center();

    let response = respond(
        &mut browser,
        &ctx,
        &recon,
        id,
        Some(3),
        clicks_at(at, 1, ctrl),
    );
    assert_eq!(response.selection_changed, Some(Some(3)));
    assert_eq!(response.click, Click::Toggle);
    let response = respond(
        &mut browser,
        &ctx,
        &recon,
        id,
        Some(3),
        clicks_at(at, 1, none),
    );
    assert_eq!(response.selection_changed, Some(Some(3)));
    assert_eq!(response.click, Click::Select);

    // Each double-click on a fresh context, so egui does not count it as the
    // third and fourth clicks of the run before it.
    let ctx = egui::Context::default();
    respond(&mut browser, &ctx, &recon, id, Some(3), Vec::new());
    let response = respond(
        &mut browser,
        &ctx,
        &recon,
        id,
        Some(3),
        clicks_at(at, 2, ctrl),
    );
    assert_eq!(response.click, Click::Toggle);
    assert_eq!(
        response.request_camera_view, None,
        "a Ctrl double-click looked through"
    );
    let ctx = egui::Context::default();
    respond(&mut browser, &ctx, &recon, id, Some(3), Vec::new());
    let response = respond(
        &mut browser,
        &ctx,
        &recon,
        id,
        Some(3),
        clicks_at(at, 2, none),
    );
    assert_eq!(response.request_camera_view, Some(3));

    // The minibar runs along the bottom 20 points of the strip, inside the
    // panel's margin, with the play button at its left end.
    let bar = egui::pos2(1500.0, 242.0);
    let response = respond(
        &mut browser,
        &ctx,
        &recon,
        id,
        Some(0),
        clicks_at(bar, 1, ctrl),
    );
    assert!(
        matches!(response.selection_changed, Some(Some(_))),
        "the minibar selected nothing"
    );
    assert_eq!(response.click, Click::Toggle);
    respond(
        &mut browser,
        &ctx,
        &recon,
        id,
        Some(0),
        vec![egui::Event::ModifiersChanged(none)],
    );
}

/// Drag `button` from `from` to `to` across the strip in a 600-point window,
/// one frame for the press, one for each of two moves and one for the
/// release; returns the image each frame asked to select, in frame order.
fn drag(
    browser: &mut ImageBrowser,
    ctx: &egui::Context,
    recon: &SfmrReconstruction,
    id: ReconId,
    button: egui::PointerButton,
    (from, to): (egui::Pos2, egui::Pos2),
) -> Vec<Option<usize>> {
    let size = egui::vec2(600.0, 260.0);
    let none = egui::Modifiers::NONE;
    let press = |pos, pressed| egui::Event::PointerButton {
        pos,
        button,
        pressed,
        modifiers: none,
    };
    let mid = from + (to - from) / 2.0;
    [
        vec![egui::Event::PointerMoved(from), press(from, true)],
        vec![egui::Event::PointerMoved(mid)],
        vec![egui::Event::PointerMoved(to)],
        vec![press(to, false)],
    ]
    .into_iter()
    .map(|events| {
        respond_in(browser, ctx, recon, id, Some(0), events, size)
            .selection_changed
            .flatten()
    })
    .collect()
}

/// Only a left drag drives the strip: on the minibar it selects the image
/// under the pointer as it goes, and over the thumbnails it pans them. A
/// right or middle drag does neither.
#[test]
fn only_a_left_drag_scrubs_the_minibar_or_pans_the_strip() {
    let recon = SfmrReconstruction::demo(4);
    let id = ReconId::next();
    let ctx = egui::Context::default();
    let mut browser = ImageBrowser::new();
    let size = egui::vec2(600.0, 260.0);
    respond_in(&mut browser, &ctx, &recon, id, Some(0), Vec::new(), size);
    assert_eq!(browser.offset_x, 0.0);

    // The minibar runs along the bottom 20 points, with the play button at
    // its left end; the drag runs from about the first eighth to the last.
    let on_bar = (egui::pos2(60.0, 242.0), egui::pos2(560.0, 242.0));
    // Over the thumbnails, right to left, which pans the strip forward.
    let on_strip = (egui::pos2(500.0, 100.0), egui::pos2(100.0, 100.0));
    for button in [egui::PointerButton::Secondary, egui::PointerButton::Middle] {
        let selected = drag(&mut browser, &ctx, &recon, id, button, on_bar);
        assert_eq!(
            selected,
            vec![None; 4],
            "a {button:?} drag on the minibar selected"
        );
        drag(&mut browser, &ctx, &recon, id, button, on_strip);
        assert_eq!(
            browser.offset_x, 0.0,
            "a {button:?} drag on the thumbnails panned"
        );
    }

    let left = egui::PointerButton::Primary;
    let selected = drag(&mut browser, &ctx, &recon, id, left, on_bar);
    let last = recon.image_set.images.len() - 1;
    assert_eq!(
        selected[2],
        Some(last),
        "a left drag to the minibar's right end did not reach the last image: {selected:?}"
    );
    drag(&mut browser, &ctx, &recon, id, left, on_strip);
    assert!(
        browser.offset_x > 0.0,
        "a left drag on the thumbnails did not pan"
    );
}

/// One frame of the strip at `time` seconds, playing, with `selected` the
/// selected image and `camera_view_switching` saying whether a camera-view
/// step waits for its photograph; returns what the strip asked for.
fn playback_frame(
    browser: &mut ImageBrowser,
    ctx: &egui::Context,
    recon: &SfmrReconstruction,
    id: ReconId,
    (selected, time): (usize, f64),
    camera_view_switching: bool,
) -> super::ImageBrowserResponse {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1200.0, 260.0),
        )),
        time: Some(time),
        ..Default::default()
    };
    let scroll = crate::platform::ScrollInput::default();
    let mut log = ActionLog::default();
    let mut response = None;
    crate::test_support::run_frame_headless(ctx, input, |ui| {
        egui::CentralPanel::default().show(ui, |ui| {
            response = Some(browser.show(
                ui,
                recon,
                id,
                None,
                Some(selected),
                &[],
                &[],
                &[],
                None,
                Some(selected),
                camera_view_switching,
                &[],
                &scroll,
                None,
                &mut log,
            ));
        });
    });
    response.expect("the strip was drawn")
}

/// Playback in camera view holds on the image it stepped to while the 3D
/// view waits for that image's photograph, however long past the frame
/// interval that takes, and steps on in the first frame after the switch has
/// landed, to the next image and not past it.
#[test]
fn playback_holds_while_a_camera_view_step_waits_for_its_photograph() {
    let recon = SfmrReconstruction::demo(4);
    let id = ReconId::next();
    let ctx = egui::Context::default();
    let mut browser = ImageBrowser::new();
    // The first frame over a reconstruction resets the animation, so play
    // after it.
    playback_frame(&mut browser, &ctx, &recon, id, (3, 0.0), false);
    browser.animation.playing = true;
    browser.animation.fps = 10.0;
    browser.animation.last_time = 0.0;

    // Several frame intervals pass while the switch to image 3 waits.
    for time in [0.2, 0.5, 1.0] {
        let held = playback_frame(&mut browser, &ctx, &recon, id, (3, time), true);
        assert_eq!(held.selection_changed, None, "stepped on at {time} s");
        assert_eq!(held.request_camera_switch, None, "switched at {time} s");
    }
    assert!(browser.animation.playing, "the hold paused playback");

    // Landed: the next frame steps to image 4, one image on.
    let stepped = playback_frame(&mut browser, &ctx, &recon, id, (3, 1.05), false);
    assert_eq!(stepped.selection_changed, Some(Some(4)));
    assert_eq!(stepped.request_camera_switch, Some(4));

    // And the frame interval is counted from that step.
    let early = playback_frame(&mut browser, &ctx, &recon, id, (4, 1.1), false);
    assert_eq!(early.selection_changed, None, "stepped before the interval");
}

/// Runs playback at `fps` over frames drawn at `times`, none of them
/// holding, and returns the times of the frames that stepped.
fn steps_at(fps: f32, times: &[f64]) -> Vec<f64> {
    let mut animation = super::AnimationState::new();
    animation.fps = fps;
    animation.start(times[0]);
    let mut stepped = Vec::new();
    for pair in times.windows(2) {
        if animation.advance_due(pair[1], pair[1] - pair[0], false) {
            stepped.push(pair[1]);
        }
    }
    stepped
}

/// Frame times of a 60 Hz display over `seconds`, each drawn up to a
/// quarter of a millisecond early or late, as a `Fifo` surface draws them.
fn display_frames_60hz(seconds: f64) -> Vec<f64> {
    let jitter = [0.0, -0.25e-3, 0.2e-3, -0.1e-3, 0.25e-3, -0.2e-3, 0.1e-3];
    (0..=(seconds * 60.0) as usize)
        .map(|k| k as f64 / 60.0 + jitter[k % jitter.len()])
        .collect()
}

/// With frames drawn at a 60 Hz display's rate, playback steps at the rate
/// it is set to, not at that rate rounded down to a whole divisor of the
/// display's: 40 fps steps 80 times in two seconds, alternating one and two
/// frames apart, and 60 fps steps in every frame even when some frames are
/// drawn a little early.
#[test]
fn playback_keeps_the_set_rate_at_the_display_rate() {
    let frames = display_frames_60hz(2.0);
    for (fps, expected) in [(40.0, 80), (60.0, 120), (32.0, 64), (10.0, 20)] {
        let steps = steps_at(fps, &frames);
        assert_eq!(steps.len(), expected, "steps in two seconds at {fps} fps");
        // Each step lands in the drawn frame nearest its due time.
        for (n, &t) in steps.iter().enumerate() {
            let due = frames[0] + (n + 1) as f64 / fps as f64;
            assert!(
                (t - due).abs() <= 0.5 / 60.0 + 0.5e-3,
                "step {n} at {fps} fps drawn at {t} s, due at {due} s"
            );
        }
    }
}

/// After a stall of many intervals, the next frame steps one image, not
/// one per interval missed, and the next step is a whole interval after
/// it.
#[test]
fn a_stall_steps_one_image_and_restarts_the_schedule() {
    let mut animation = super::AnimationState::new();
    animation.fps = 10.0;
    animation.start(0.0);
    assert!(animation.advance_due(0.1, 0.1, false));
    // A frame drawn a second later, nine intervals behind.
    assert!(
        animation.advance_due(1.1, 1.0, false),
        "the stall's end steps"
    );
    for t in [1.12, 1.14, 1.16] {
        assert!(!animation.advance_due(t, 0.02, false), "caught up at {t} s");
    }
    assert!(animation.advance_due(1.2, 0.02, false), "one interval on");
}

/// A hold for a photograph that ends less than an interval past the due
/// time restarts the schedule from the step that ends it, so the image
/// stepped to is shown for a whole interval rather than caught up early.
#[test]
fn a_hold_for_a_photograph_restarts_the_schedule() {
    let mut animation = super::AnimationState::new();
    animation.fps = 10.0;
    animation.start(0.0);
    assert!(
        !animation.advance_due(0.1, 0.02, true),
        "stepped while held"
    );
    assert!(
        animation.advance_due(0.15, 0.05, false),
        "the hold's end steps"
    );
    assert!(
        !animation.advance_due(0.21, 0.02, false),
        "caught up after hold"
    );
    assert!(animation.advance_due(0.25, 0.02, false), "one interval on");
}
