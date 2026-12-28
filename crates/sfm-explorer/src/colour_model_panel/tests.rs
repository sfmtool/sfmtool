// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Headless tests for the Colour Model panel and the figures it shares with
//! the MCP tools.

use sfmtool_core::reconstruction::colour_model::{
    ColourModel, ImageColourRecord, ImageRecordStandardErrors, StoredColourModel,
};
use sfmtool_core::SfmrReconstruction;

use super::figures::{connected_sets, image_figures};
use super::*;
use crate::scene::ImageRef;
use crate::state::edits::colour_model_tests::{calibrated_demo, colour_state_of};
use crate::test_support::{
    expected_bin_marks, output_bin_marks, output_rects, output_text_rects, PaintedText,
};

// -- Fixtures ----------------------------------------------------------------

/// One image's record: its exposure offset, its channel offsets and its
/// connected set, or `None` for one that is not calibrated.
type Record = Option<(f32, [f32; 3], u32)>;

/// The demo scene with one image per entry of `records`, named `img_<i>.jpg`,
/// and a colour model holding them. The exposure offsets' standard errors are
/// 0.004 and the channels' 0.002, but for image 1, whose are not known.
fn node_with(records: &[Record]) -> SceneNode {
    let mut recon = calibrated_demo().clone();
    let template = recon.image_set.images[0].clone();
    recon.image_set.images.resize(records.len(), template);
    for (i, image) in recon.image_set.images.iter_mut().enumerate() {
        image.name = format!("img_{i:03}.jpg");
    }
    recon.metadata.image_count = records.len() as u32;
    let stored = calibrated_demo().colour_model();
    let model = ColourModel::new(
        records
            .iter()
            .map(|record| {
                record.map_or(
                    ImageColourRecord::IDENTITY,
                    |(exposure_offset, channel_offsets, _)| ImageColourRecord {
                        exposure_offset,
                        channel_offsets,
                        calibrated: true,
                    },
                )
            })
            .collect(),
        stored.model().vignetting().to_vec(),
        stored.model().response().to_vec(),
    )
    .unwrap();
    let errors = records
        .iter()
        .enumerate()
        .map(|(i, record)| match record {
            Some(_) if i != 1 => ImageRecordStandardErrors {
                exposure_offset_stops: 0.004,
                channel_offset_stops: 0.002,
            },
            _ => ImageRecordStandardErrors::NAN,
        })
        .collect();
    let mut calibration = stored.calibration().expect("calibrated").clone();
    calibration.image_connected_sets = records
        .iter()
        .map(|record| record.map_or(0, |(.., set)| set))
        .collect();
    calibration.held_out_leftover_stops_rgb = [0.183, 0.151, 0.21];
    let stored = StoredColourModel::new(model, errors, Some(calibration)).unwrap();
    recon.set_colour_model(stored).unwrap();
    SceneNode::demo(recon)
}

/// Five images of one set, image 3 not calibrated. The mean exposure is 0.1,
/// so the images farthest from it are 4, 0, 2 and 1 in that order.
fn five() -> SceneNode {
    let channels = [0.03, -0.01, -0.02];
    node_with(&[
        Some((-0.4, channels, 0)),
        Some((0.1, channels, 0)),
        Some((-0.1, channels, 0)),
        None,
        Some((0.8, channels, 0)),
    ])
}

fn node(recon: SfmrReconstruction) -> SceneNode {
    SceneNode::demo(recon)
}

// -- Frames ------------------------------------------------------------------

/// A panel, the context it is drawn in and the node it shows.
struct Fixture {
    panel: ColourModelPanel,
    ctx: egui::Context,
    node: SceneNode,
    size: egui::Vec2,
    highlight: Highlight,
    menu: Option<ImageMenu>,
    time: f64,
}

impl Fixture {
    fn new(node: SceneNode) -> Self {
        Self::sized(node, vec2(700.0, 500.0))
    }

    fn sized(node: SceneNode, size: egui::Vec2) -> Self {
        let mut fixture = Self {
            panel: ColourModelPanel::new(),
            ctx: crate::test_support::viewer_context(),
            node,
            size,
            highlight: Highlight::default(),
            menu: None,
            time: 0.0,
        };
        fixture.frame(Vec::new());
        fixture.frame(Vec::new());
        fixture
    }

    fn frame(&mut self, events: Vec<egui::Event>) -> (Vec<PaintedText>, ColourModelResponse) {
        let (output, response) = self.output(events);
        (output_text_rects(&output), response)
    }

    /// One frame's whole output, and its response.
    fn output(&mut self, events: Vec<egui::Event>) -> (egui::FullOutput, ColourModelResponse) {
        self.time += 0.02;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(egui::Pos2::ZERO, self.size)),
            time: Some(self.time),
            events,
            ..Default::default()
        };
        let mut response = None;
        let mut output = self.ctx.run_ui(input, |ui| {
            let menu = || self.menu.clone();
            response = Some(self.panel.show(ui, &self.node, self.highlight, &menu));
        });
        output.textures_delta.clear();
        (output, response.expect("the panel ran"))
    }

    fn texts(&mut self) -> Vec<String> {
        self.frame(Vec::new())
            .0
            .into_iter()
            .map(|p| p.text)
            .collect()
    }

    /// The images of the rows drawn, from the top.
    fn rows(&mut self) -> Vec<usize> {
        self.frame(Vec::new());
        self.panel.drawn.iter().map(|(image, _)| *image).collect()
    }

    /// The middle of the row of `image`.
    fn row(&self, image: usize) -> egui::Pos2 {
        let row = self.panel.drawn.iter().find(|(i, _)| *i == image);
        let rect = row.unwrap_or_else(|| panic!("no row of {image}")).1;
        pos2(rect.left() + 60.0, rect.center().y)
    }

    /// The middle of the painted text `text`.
    fn text_at(&mut self, text: &str) -> egui::Pos2 {
        let painted = self.frame(Vec::new()).0;
        let found = painted.iter().find(|p| p.text == text);
        found
            .unwrap_or_else(|| panic!("{text} was not painted: {painted:?}"))
            .rect
            .center()
    }

    /// Click `count` times at `at` with `modifiers`, far enough after the last
    /// click to be no part of a double-click with it; the last frame's
    /// response.
    fn click(
        &mut self,
        at: egui::Pos2,
        modifiers: egui::Modifiers,
        count: usize,
    ) -> ColourModelResponse {
        self.time += 5.0;
        self.frame(vec![
            egui::Event::ModifiersChanged(modifiers),
            egui::Event::PointerMoved(at),
        ]);
        let mut last = ColourModelResponse::default();
        for _ in 0..count {
            for pressed in [true, false] {
                last = self
                    .frame(vec![egui::Event::PointerButton {
                        pos: at,
                        button: egui::PointerButton::Primary,
                        pressed,
                        modifiers,
                    }])
                    .1;
            }
        }
        last
    }

    fn click_heading(&mut self, title: &str) {
        let at = self.text_at(title);
        self.click(at, egui::Modifiers::default(), 1);
    }
}

// -- The figures -------------------------------------------------------------

/// An image that is not calibrated has no figure and is in no set, a standard
/// error that is not known is `None`, and the largest set comes first.
#[test]
fn the_figures_leave_out_what_the_model_does_not_hold() {
    let node = node_with(&[
        Some((0.5, [0.0; 3], 7)),
        Some((0.2, [0.1, 0.0, -0.1], 2)),
        None,
        Some((0.4, [0.3, 0.0, -0.3], 2)),
        Some((-0.5, [0.0; 3], 9)),
    ]);
    let figures = image_figures(&node.recon().image_set.colour_model_in_step());
    assert_eq!(figures[2], ImageFigures::NOT_CALIBRATED);
    assert_eq!(figures[1].exposure_error, None);
    assert_eq!(figures[3].exposure_error, Some(0.004));
    assert_eq!(figures[3].channel_error, Some(0.002));
    assert_eq!(figures[3].component(3), Some(-0.3));

    let sets = connected_sets(&figures);
    let found: Vec<(u32, &[usize])> = sets.iter().map(|s| (s.set, &s.images[..])).collect();
    assert_eq!(found, [(2, &[1, 3][..]), (7, &[0]), (9, &[4])]);
    assert!((sets[0].mean_exposure - 0.3).abs() < 1e-6);
    for (histogram, mean) in sets[0].histograms.iter().zip([0.3, 0.2, 0.0, -0.2]) {
        assert_eq!(histogram.counts().iter().sum::<usize>(), 2);
        assert!((histogram.mean - mean).abs() < 1e-6, "{histogram:?}");
    }
}

// -- What the panel says -----------------------------------------------------

/// The identity model has the header, how to calibrate, and no section.
#[test]
fn the_identity_model_has_no_section() {
    let mut fixture = Fixture::new(node(SfmrReconstruction::demo(8)));
    assert_eq!(
        fixture.texts(),
        ["No image is calibrated.", HOW_TO_CALIBRATE]
    );
    assert!(fixture.panel.drawn.is_empty());
}

/// The header counts the calibrated images and states the leftover, and the
/// row of an image that is not calibrated says so in place of its numbers.
#[test]
fn a_calibrated_model_shows_its_images() {
    let mut fixture = Fixture::new(five());
    let texts = fixture.texts();
    let label = fixture.node.label.clone();
    for expected in [
        format!("{label} \u{b7} 4 of 5 images calibrated").as_str(),
        "held-out leftover R 0.183, G 0.151, B 0.210 stops",
        "Exposure, stops",
        "img_003.jpg",
        "\u{2212}0.400 \u{b1} 0.004",
        "+0.100 \u{b1} -",
        "+0.030",
        "\u{2212}0.020",
        "0.002",
    ] {
        assert!(texts.iter().any(|t| t == expected), "{expected}: {texts:?}");
    }
    let count = |text: &str| texts.iter().filter(|t| *t == text).count();
    assert_eq!(count(NOT_CALIBRATED), 1);
    assert_eq!(count("+0.030"), 4, "one per calibrated image");
    assert_eq!(count("Set"), 0, "one connected set needs no column");
    assert_eq!(count("Connected set"), 0, "nor a chooser");
}

/// The table opens in index order. A first click on *Exposure* puts the image
/// farthest from the mean first, a second the nearest, and the image with no
/// record is last in both.
#[test]
fn exposure_sorts_by_the_distance_from_the_mean() {
    let mut fixture = Fixture::new(five());
    assert_eq!(fixture.rows(), [0, 1, 2, 3, 4]);
    fixture.click_heading("Exposure");
    assert_eq!(fixture.rows(), [4, 0, 2, 1, 3]);
    fixture.click_heading("Exposure");
    assert_eq!(fixture.rows(), [1, 2, 0, 4, 3]);
    fixture.click_heading("Name");
    fixture.click_heading("Name");
    assert_eq!(fixture.rows(), [4, 3, 2, 1, 0]);
}

/// With more than one connected set the table has the *Set* column and the
/// histograms are of one set at a time, the largest first; the chooser changes
/// which.
#[test]
fn the_histograms_are_of_one_connected_set() {
    let near = |v: f32, set| Some((v, [0.0; 3], set));
    let mut fixture = Fixture::new(node_with(&[
        near(5.0, 4),
        near(0.1, 1),
        near(0.2, 1),
        near(0.3, 1),
        near(5.1, 4),
    ]));
    let texts = fixture.texts();
    assert!(texts.iter().any(|t| t == "Set"), "{texts:?}");
    assert!(texts.iter().any(|t| t == "Set 1, 3 images"), "{texts:?}");
    let bins_hold = |fixture: &mut Fixture, image: usize| {
        // The bins the pointer is moved over, along the exposure histogram.
        let title = fixture.text_at("Exposure, stops");
        (0..90).any(|x| {
            let at = pos2(20.0 + 2.0 * x as f32, title.y + 25.0);
            fixture.frame(vec![egui::Event::PointerMoved(at)]);
            fixture.frame(Vec::new()).1.hovered_image == Some(image)
        })
    };
    assert!(bins_hold(&mut fixture, 1));
    assert!(!bins_hold(&mut fixture, 0), "an image of the other set");

    let chooser = fixture.text_at("Set 1, 3 images");
    fixture.click(chooser, egui::Modifiers::default(), 1);
    let other = fixture.text_at("Set 4, 2 images");
    fixture.click(other, egui::Modifiers::default(), 1);
    assert!(bins_hold(&mut fixture, 0));
    assert!(!bins_hold(&mut fixture, 1));
}

// -- What the pointer does ---------------------------------------------------

/// A click on a row selects its image and nothing more, a double-click also
/// asks for camera view, and a Ctrl double-click asks for none (G1, G2).
#[test]
fn a_rows_clicks_follow_the_interaction_rules() {
    let mut fixture = Fixture::new(five());
    let at = fixture.row(2);
    let plain = egui::Modifiers::default();
    let one = fixture.click(at, plain, 1);
    assert_eq!((one.select_image, one.click), (Some(2), Click::Select));
    assert_eq!(one.request_camera_view, None);
    assert_eq!((one.hovered_image, one.has_pointer), (Some(2), true));
    assert_eq!(fixture.click(at, plain, 2).request_camera_view, Some(2));

    let ctrl = egui::Modifiers::CTRL | egui::Modifiers::COMMAND;
    let two = fixture.click(at, ctrl, 2);
    assert_eq!((two.select_image, two.click), (Some(2), Click::Toggle));
    assert_eq!(two.request_camera_view, None);
}

/// A click on a histogram's bin selects one of its images, and the table does
/// not scroll away from under the pointer.
#[test]
fn a_click_on_a_bin_selects_and_keeps_the_scroll() {
    let records: Vec<Record> = (0..60)
        .map(|i| Some((i as f32 / 100.0, [0.0; 3], 0)))
        .collect();
    let mut fixture = Fixture::sized(node_with(&records), vec2(700.0, 260.0));
    let title = fixture.text_at("Exposure, stops");
    let hit = (0..90).find_map(|x| {
        let at = pos2(170.0 - 2.0 * x as f32, title.y + 25.0);
        fixture.frame(vec![egui::Event::PointerMoved(at)]);
        let hovered = fixture.frame(Vec::new()).1.hovered_image;
        hovered.filter(|&image| image > 30).map(|image| (at, image))
    });
    let (at, image) = hit.expect("a bin of the higher offsets");
    let first = fixture.rows();
    assert!(!first.contains(&image), "the row is off the panel");
    let clicked = fixture.click(at, egui::Modifiers::default(), 1);
    assert_eq!(clicked.select_image, Some(image));
    fixture.highlight.selected = clicked.select_image;
    for _ in 0..20 {
        fixture.frame(Vec::new());
    }
    assert_eq!(fixture.rows(), first);
}

/// A selection made in another panel scrolls its row into view, once: the
/// user's own scroll afterwards stands.
#[test]
fn a_selection_made_elsewhere_scrolls_to_its_row() {
    let records: Vec<Record> = (0..60).map(|_| Some((0.0, [0.0; 3], 0))).collect();
    let mut fixture = Fixture::sized(node_with(&records), vec2(700.0, 260.0));
    assert!(!fixture.rows().contains(&50));
    fixture.highlight.selected = Some(50);
    for _ in 0..60 {
        fixture.frame(Vec::new());
    }
    assert!(fixture.rows().contains(&50), "{:?}", fixture.rows());
    // The headings stay above the rows.
    let heading = fixture.text_at("Exposure");
    assert!(heading.y < ROW_HEIGHT, "{heading:?}");

    fixture.frame(vec![
        egui::Event::PointerMoved(pos2(100.0, 150.0)),
        egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: vec2(0.0, 5000.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    for _ in 0..60 {
        fixture.frame(Vec::new());
    }
    assert!(!fixture.rows().contains(&50), "{:?}", fixture.rows());
}

/// Turn a trackpad sideways over the middle of the panel until the table is at
/// the end of its sideways scroll.
fn scroll_to_the_last_column(fixture: &mut Fixture) {
    let over = (fixture.size / 2.0).to_pos2();
    fixture.frame(vec![
        egui::Event::PointerMoved(over),
        egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: vec2(-2000.0, 0.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    for _ in 0..60 {
        fixture.frame(Vec::new());
    }
}

/// The painted text `text`, and whether all of it is inside its clip.
fn painted(fixture: &mut Fixture, text: &str) -> (Rect, bool) {
    let texts = fixture.frame(Vec::new()).0;
    let found = texts.iter().find(|p| p.text == text);
    let p = found.unwrap_or_else(|| panic!("{text} was not painted: {texts:?}"));
    let clip = p
        .clip
        .intersect(Rect::from_min_size(egui::Pos2::ZERO, fixture.size));
    (p.rect, clip.contains_rect(p.rect))
}

/// In a panel narrower than the table, a sideways scroll brings the last
/// column into view and moves nothing but the columns right of *Name*, which
/// pass under it; a selection made elsewhere scrolls down to its row and
/// leaves the sideways scroll alone.
#[test]
fn a_sideways_scroll_moves_only_the_numbers() {
    // Two connected sets, so the chooser is on show, and 60 rows, so the panel
    // scrolls down as well.
    let records: Vec<Record> = (0..60)
        .map(|i| Some((i as f32 / 100.0, [0.0; 3], u32::from(i > 40))))
        .collect();
    let mut fixture = Fixture::sized(node_with(&records), vec2(341.0, 500.0));
    let header = format!("{} \u{b7} 60 of 60 images calibrated", fixture.node.label);
    let still = [
        header.as_str(),
        "held-out leftover R 0.183, G 0.151, B 0.210 stops",
        "Images",
        "Connected set",
        "Exposure, stops",
        "R, stops",
        "Img",
        "Name",
        "img_000.jpg",
    ];
    let before = still.map(|text| painted(&mut fixture, text).0);
    let (red, _) = painted(&mut fixture, "R");
    assert!(!painted(&mut fixture, "Set").1, "the table fits the panel");

    scroll_to_the_last_column(&mut fixture);
    for (text, before) in still.into_iter().zip(before) {
        assert_eq!(painted(&mut fixture, text), (before, true), "{text}");
    }
    let (set, in_view) = painted(&mut fixture, "Set");
    assert!(in_view, "{set:?}");
    let (moved, in_view) = painted(&mut fixture, "R");
    assert!(moved.left() < red.left() - 100.0 && !in_view);

    // *R* lies under *Name* now and takes no click there.
    fixture.click(moved.center(), egui::Modifiers::default(), 1);
    assert_eq!(fixture.panel.sort.column, Column::Name);
    fixture.click(set.center(), egui::Modifiers::default(), 1);
    assert_eq!(fixture.panel.sort.column, Column::Set);

    fixture.highlight.selected = Some(50);
    for _ in 0..60 {
        fixture.frame(Vec::new());
    }
    assert!(fixture.rows().contains(&50), "{:?}", fixture.rows());
    assert_eq!(painted(&mut fixture, "Set").0.left(), set.left());
}

/// Where *Name* would leave no room for the widest column of numbers beside
/// it, it scrolls with them and *Img* alone stays.
#[test]
fn a_very_narrow_panel_pins_the_index_alone() {
    let mut fixture = Fixture::sized(five(), vec2(250.0, 500.0));
    let (index, _) = painted(&mut fixture, "Img");
    let (name, _) = painted(&mut fixture, "Name");
    scroll_to_the_last_column(&mut fixture);
    assert_eq!(painted(&mut fixture, "Img"), (index, true));
    assert!(painted(&mut fixture, "Name").0.left() < name.left() - 100.0);
    assert!(painted(&mut fixture, "\u{b1}").1, "the last column");
}

/// A new version of the reconstruction shows its own figures.
#[test]
fn a_new_version_replaces_the_figures() {
    let (mut state, id) = colour_state_of(calibrated_demo().clone());
    let mut fixture = Fixture::new(node(SfmrReconstruction::demo(8)));
    std::mem::swap(&mut fixture.node, &mut state.scene[0]);
    let counts = |fixture: &mut Fixture, count: &str| {
        let texts = fixture.texts();
        assert!(texts.iter().any(|t| t.ends_with(count)), "{texts:?}");
    };
    counts(&mut fixture, "5 of 5 images calibrated");
    std::mem::swap(&mut fixture.node, &mut state.scene[0]);
    state.delete_image(ImageRef::new(id, 2)).expect("deleted");
    std::mem::swap(&mut fixture.node, &mut state.scene[0]);
    counts(&mut fixture, "4 of 4 images calibrated");
}

/// The selected image's bin is outlined in each histogram and its row has the
/// selection fill; the bin of an image hovered in another panel has a
/// brighter bar and its row the hover fill; and no other bin or row is
/// marked.
#[test]
fn the_selected_and_the_hovered_images_are_marked() {
    let mut fixture = Fixture::new(five());
    fixture.ctx.enable_accesskit();
    let (selected, hovered) = (0, 4);
    fixture.highlight = Highlight {
        selected: Some(selected),
        hovered: Some(hovered),
    };
    let (output, _) = fixture.output(Vec::new());

    let figures = image_figures(&fixture.node.recon().image_set.colour_model_in_step());
    let set = &connected_sets(&figures)[0];
    for (component, histogram) in COMPONENTS.iter().zip(&set.histograms) {
        assert_eq!(
            output_bin_marks(&output, &fixture.ctx, &format!("{component} ")),
            expected_bin_marks(histogram, selected, hovered),
            "{component}"
        );
    }

    let visuals = fixture.ctx.global_style().visuals.clone();
    let [selection, hover] = [
        visuals.selection.bg_fill,
        visuals.widgets.hovered.weak_bg_fill,
    ];
    assert_ne!(selection, hover);
    let rects = output_rects(&output);
    let filled = |color| -> Vec<usize> {
        let rows = fixture.panel.drawn.iter();
        rows.filter(|(_, row)| rects.iter().any(|r| r.rect == *row && r.fill == color))
            .map(|(image, _)| *image)
            .collect()
    };
    assert_eq!(filled(selection), [selected]);
    assert_eq!(filled(hover), [hovered]);
}

/// A right click on a row reports the image menu opening, on that frame alone,
/// and selects nothing.
#[test]
fn a_right_click_on_a_row_reports_the_menu_opening_once() {
    let mut fixture = Fixture::new(five());
    let at = fixture.row(2);
    let button = |pressed| egui::Event::PointerButton {
        pos: at,
        button: egui::PointerButton::Secondary,
        pressed,
        modifiers: egui::Modifiers::default(),
    };
    fixture.frame(vec![egui::Event::PointerMoved(at)]);
    let opened: Vec<bool> = [vec![button(true)], vec![button(false)], Vec::new()]
        .into_iter()
        .map(|events| {
            let response = fixture.frame(events).1;
            assert_eq!(response.select_image, None);
            response.menu_opened
        })
        .collect();
    assert_eq!(opened, [false, true, false]);
}

/// A click on a greyed entry of a row's image menu, made to read its reason,
/// does nothing and leaves the menu up; a click on a live one is reported with
/// the row's image and closes it.
#[test]
fn a_greyed_entry_of_the_image_menu_leaves_it_up() {
    let mut state = crate::state::AppState::new();
    state.append_node(five());
    let menu = state.image_menu(state.scene[0].id).expect("loaded");
    // The node has no cluster patches file to resect from.
    assert!(menu.resect_refusal(2).is_some());

    let mut fixture = Fixture::new(five());
    fixture.menu = Some(menu);
    let at = fixture.row(2);
    fixture.frame(vec![egui::Event::PointerMoved(at)]);
    for pressed in [true, false] {
        fixture.frame(vec![egui::Event::PointerButton {
            pos: at,
            button: egui::PointerButton::Secondary,
            pressed,
            modifiers: egui::Modifiers::default(),
        }]);
    }
    let label = |wanted| {
        let mut entries = crate::image_menu::ENTRIES.iter();
        entries.find(|(key, _)| *key == wanted).expect("listed").1
    };
    let (greyed, live) = (
        label(crate::image_menu::RESECT),
        label(crate::image_menu::DELETE_IMAGE),
    );

    let entry = fixture.text_at(greyed);
    let refused = fixture.click(entry, egui::Modifiers::default(), 1);
    assert_eq!(refused.menu_action, None);
    fixture.frame(Vec::new());
    let texts = fixture.texts();
    assert!(texts.iter().any(|t| t == greyed), "it closed: {texts:?}");

    let entry = fixture.text_at(live);
    let chosen = fixture.click(entry, egui::Modifiers::default(), 1);
    assert_eq!(chosen.menu_action, Some((2, ImageMenuAction::Delete)));
    fixture.frame(Vec::new());
    let texts = fixture.texts();
    assert!(!texts.iter().any(|t| t == live), "it stayed up: {texts:?}");
}
