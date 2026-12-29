// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Headless tests for the Colour Model panel and the figures it shares with
//! the MCP tools.

use sfmtool_core::reconstruction::colour_model::{
    CameraResponse, CameraVignetting, ColourModel, ImageColourRecord, ImageRecordStandardErrors,
    StoredColourModel,
};
use sfmtool_core::SfmrReconstruction;

use super::figures::{connected_sets, image_figures};
use super::*;
use crate::colour_residuals::{ColourResiduals, RunUnderWay};
use crate::scene::ImageRef;
use crate::state::edits::colour_model_tests::{
    calibrated_demo, colour_state_of, with_direction_terms, with_images_not_calibrated,
};
use crate::test_support::{
    expected_bin_marks, output_bin_marks, output_rects, output_text_rects, PaintedText,
};

mod points;
mod residuals;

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

/// A vignetting that darkens each channel by another amount, fitted to radius
/// 0.73.
const DARKENING: CameraVignetting = CameraVignetting {
    coefficients_rgb: [[-1.0, 0.0, 0.0], [-0.8, 0.0, 0.0], [-0.5, 0.0, 0.0]],
    covered_radius: 0.73,
};

/// A calibrated response fitted to stored level 236.
const SHOULDER: CameraResponse = CameraResponse {
    coefficient: -1.8,
    covered_level: 236.0,
    calibrated: true,
};

/// [`five`] with one camera per entry of `curves`, the images taken by them in
/// turn.
fn node_with_cameras(curves: &[(CameraVignetting, CameraResponse)]) -> SceneNode {
    let mut recon = five().recon().clone();
    let stored = recon.colour_model().clone();
    let template = recon.image_set.cameras[0].clone();
    recon.image_set.cameras.resize(curves.len(), template);
    for (i, image) in recon.image_set.images.iter_mut().enumerate() {
        image.camera_index = (i % curves.len()) as u32;
    }
    let model = ColourModel::new(
        stored.model().images().to_vec(),
        curves.iter().map(|(vignetting, _)| *vignetting).collect(),
        curves.iter().map(|(_, response)| *response).collect(),
    )
    .unwrap();
    let errors = stored.image_record_standard_errors().to_vec();
    let stored = StoredColourModel::new(model, errors, stored.calibration().cloned()).unwrap();
    recon.set_colour_model(stored).unwrap();
    SceneNode::demo(recon)
}

/// Two cameras, the first with both curves and the second with neither.
fn one_with_curves_and_one_without() -> SceneNode {
    node_with_cameras(&[(DARKENING, SHOULDER), Default::default()])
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
    points: Highlight,
    camera: Option<usize>,
    /// The parts of the [`ResidualsState`] shown.
    refusal: Option<String>,
    latest: Option<(VersionSerial, ColourResiduals)>,
    run: Option<RunUnderWay>,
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
            points: Highlight::default(),
            camera: None,
            refusal: None,
            latest: None,
            run: None,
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
            let (node, images, points) = (&self.node, self.highlight, self.points);
            let residuals = ResidualsState {
                refusal: self.refusal.clone(),
                latest: (self.latest.as_ref()).map(|(of, residuals)| (*of, residuals)),
                run: self.run.clone(),
            };
            let shown = self
                .panel
                .show(ui, node, images, points, self.camera, &residuals, &menu);
            response = Some(shown);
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

    /// What is painted once the pointer has rested at `at` for long enough for
    /// a tooltip.
    fn hovered(&mut self, at: egui::Pos2) -> Vec<String> {
        self.frame(vec![egui::Event::PointerMoved(at)]);
        self.time += 5.0;
        self.frame(Vec::new());
        self.texts()
    }

    fn click_heading(&mut self, title: &str) {
        let at = self.text_at(title);
        self.click(at, egui::Modifiers::default(), 1);
    }
}

/// The accessible names of the widgets drawn, with their rectangles.
fn named_widgets(fixture: &mut Fixture) -> Vec<(String, egui::accesskit::Rect)> {
    fixture.ctx.enable_accesskit();
    let (output, _) = fixture.output(Vec::new());
    let update = output.platform_output.accesskit_update.as_ref();
    let nodes = &update.expect("AccessKit is on").nodes;
    (nodes.iter())
        .filter_map(|(_, node)| Some((node.label()?.to_string(), node.bounds()?)))
        .collect()
}

fn widget_names(fixture: &mut Fixture) -> Vec<String> {
    let widgets = named_widgets(fixture).into_iter();
    widgets.map(|(name, _)| name).collect()
}

/// The middle of the widget whose name begins with `named`.
fn widget_at(fixture: &mut Fixture, named: &str) -> egui::Pos2 {
    let widgets = named_widgets(fixture);
    let (_, b) = (widgets.iter())
        .find(|(name, _)| name.starts_with(named))
        .unwrap_or_else(|| panic!("no widget {named}: {widgets:?}"));
    pos2((b.x0 + b.x1) as f32 / 2.0, (b.y0 + b.y1) as f32 / 2.0)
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

/// A right click on a row selects nothing, on the press, the release or the
/// frame after.
#[test]
fn a_right_click_on_a_row_selects_nothing() {
    let mut fixture = Fixture::new(five());
    let at = fixture.row(2);
    let button = |pressed| egui::Event::PointerButton {
        pos: at,
        button: egui::PointerButton::Secondary,
        pressed,
        modifiers: egui::Modifiers::default(),
    };
    fixture.frame(vec![egui::Event::PointerMoved(at)]);
    for events in [vec![button(true)], vec![button(false)], Vec::new()] {
        let response = fixture.frame(events).1;
        assert_eq!(response.select_image, None);
    }
}

/// A click on a greyed entry of a row's image menu, made to read its reason,
/// does nothing and leaves the menu up; a click on a live one is reported with
/// the row's image and closes it.
#[test]
fn a_greyed_entry_of_the_image_menu_leaves_it_up() {
    let mut state = crate::state::AppState::new();
    state.append_node(five());
    let menu = state.image_menu(state.scene[0].id).expect("loaded");
    // The demo scene has no patch frames to add an image's observations to.
    assert!(menu.add_to_tracks_refusal(2).is_some());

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
        label(crate::image_menu::ADD_TO_TRACKS),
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

// -- The cameras -------------------------------------------------------------

/// The open strokes a frame painted in `color`, each as its points.
fn strokes(output: &egui::FullOutput, color: egui::Color32) -> Vec<Vec<egui::Pos2>> {
    let paths = output.shapes.iter().filter_map(|clipped| {
        let egui::Shape::Path(path) = &clipped.shape else {
            return None;
        };
        let stroked = path.stroke.color == egui::epaint::ColorMode::Solid(color);
        (stroked && !path.closed).then(|| path.points.clone())
    });
    paths.collect()
}

/// The centres of the dots a frame painted in `color`.
fn dots(output: &egui::FullOutput, color: egui::Color32) -> Vec<egui::Pos2> {
    let circles = output.shapes.iter().filter_map(|clipped| {
        let egui::Shape::Circle(circle) = &clipped.shape else {
            return None;
        };
        (circle.fill == color).then_some(circle.center)
    });
    circles.collect()
}

fn palette(fixture: &Fixture) -> crate::plot::Palette {
    crate::plot::Palette::resolve(&fixture.ctx.global_style().visuals)
}

/// A camera with both curves says how far each was fitted and has a line per
/// channel and one for the response, solid as far as that and dotted level
/// past it, with the channels' names at their ends. A camera with neither says
/// so, and its plots have the zero line alone.
#[test]
fn the_cameras_curves_are_plotted_and_a_missing_one_said() {
    let mut fixture = Fixture::sized(one_with_curves_and_one_without(), vec2(700.0, 800.0));
    let (output, _) = fixture.output(Vec::new());
    let texts = output_text_rects(&output);
    let model = fixture.node.recon().image_set.cameras[0].model.model_name();
    let found = |text: &str| -> Vec<Rect> {
        let same = texts.iter().filter(|t| t.text == text);
        same.map(|t| t.rect).collect()
    };
    for (text, count) in [
        (format!("Camera #0 \u{b7} {model}").as_str(), 1),
        (format!("Camera #1 \u{b7} {model}").as_str(), 1),
        ("Vignetting: kept, to radius 0.73", 1),
        ("Response: calibrated, to stored level 236", 1),
        ("Vignetting: not kept", 1),
        ("Response: not calibrated", 1),
        ("covered 0.73", 1),
        ("start 128", 1),
        ("covered 236", 1),
        // Every plot has its axes, that of a curve that is not kept included.
        ("radius", 2),
        ("stored value", 2),
        ("stops", 4),
    ] {
        assert_eq!(found(text).len(), count, "{text}: {texts:?}");
    }

    let palette = palette(&fixture);
    let lines = palette.channels.map(|color| strokes(&output, color));
    // The response has the colour of the histograms' bars, and shares blue
    // with the B line of the vignetting.
    assert_eq!(palette.channels[2], palette.model);
    assert_eq!(lines.each_ref().map(Vec::len), [1, 1, 2]);
    let rule = |text: &str| found(text)[0];
    for (channel, name) in ["R", "G", "B"].into_iter().enumerate() {
        let (first, last) = (lines[channel][0][0], *lines[channel][0].last().unwrap());
        // The curve goes down from zero, and the darkest is the lowest.
        assert!(last.y > first.y + 20.0, "{name}: {first:?} {last:?}");
        // The rule's name begins 3 points right of the rule.
        let covered = rule("covered 0.73").left() - 3.0;
        assert!((last.x - covered).abs() < 0.6, "{name}: {last:?} {covered}");
        let past: Vec<egui::Pos2> = dots(&output, palette.channels[channel])
            .into_iter()
            .filter(|dot| dot.x < found("Response: calibrated, to stored level 236")[0].left())
            .collect();
        assert!(past.len() > 5, "{name}: {past:?}");
        for dot in &past {
            assert!(dot.x > covered - 0.6 && (dot.y - last.y).abs() < 0.1);
        }
        // Its name stands right of the plot, beside its end.
        let beside = found(name).into_iter().any(|name| {
            name.left() > past.last().unwrap().x && (name.center().y - last.y).abs() < 12.0
        });
        assert!(beside, "{name}: {:?}", found(name));
    }
    let ends = lines.each_ref().map(|line| line[0].last().unwrap().y);
    assert!(ends[0] > ends[1] && ends[1] > ends[2], "{ends:?}");

    // The response is level up to stored value 128 and falls from there.
    let response = &lines[2][1];
    let start = rule("start 128").left() - 3.0;
    let level = |p: &&egui::Pos2| (p.y - response[0].y).abs() < 0.01;
    let flat = response.iter().take_while(level).last().unwrap();
    assert!((flat.x - start).abs() < 4.0, "{flat:?} {start}");
    assert!(response.last().unwrap().y > response[0].y + 20.0);
}

/// In plots this wide the names of the rules are clear of the curves, their
/// dotted parts included, for a camera that darkens toward its corners and for
/// one that brightens. In a narrower plot a name can touch the start of the
/// response's fall.
#[test]
fn a_wide_plots_rule_names_are_clear_of_its_curves() {
    let brightening = CameraVignetting {
        coefficients_rgb: DARKENING
            .coefficients_rgb
            .map(|channel| channel.map(|a| -a)),
        ..DARKENING
    };
    let curves = [(DARKENING, SHOULDER), (brightening, SHOULDER)];
    let mut fixture = Fixture::sized(node_with_cameras(&curves), vec2(700.0, 800.0));
    let (output, _) = fixture.output(Vec::new());
    let palette = palette(&fixture);
    let lines = palette.channels.map(|color| strokes(&output, color));
    let mut points: Vec<egui::Pos2> = lines.into_iter().flatten().flatten().collect();
    // The vignetting's name is right of its rule, where the lines are dotted.
    points.extend(
        palette
            .channels
            .iter()
            .flat_map(|&color| dots(&output, color)),
    );
    let texts = output_text_rects(&output);
    let names: Vec<&PaintedText> = texts
        .iter()
        .filter(|t| t.text.starts_with("covered ") || t.text.starts_with("start "))
        .collect();
    assert_eq!(names.len(), 6, "{texts:?}");
    for name in names {
        // The zero line, on which a response starts, is at a plot's edge.
        let glyphs = name.rect.shrink(1.0);
        let under = points.iter().find(|&&point| glyphs.contains(point));
        assert_eq!(under, None, "{name:?}");
    }
}

/// A click on a camera's title selects the camera and nothing else, a
/// double-click also asks to frame its images, a Ctrl double-click does not,
/// and the pointer over the section hovers no image (G1, G2, G6).
#[test]
fn a_camera_titles_clicks_follow_the_interaction_rules() {
    let mut fixture = Fixture::sized(one_with_curves_and_one_without(), vec2(700.0, 800.0));
    let model = fixture.node.recon().image_set.cameras[0].model.model_name();
    let at = fixture.text_at(&format!("Camera #1 \u{b7} {model}"));
    let plain = egui::Modifiers::default();
    let one = fixture.click(at, plain, 1);
    assert_eq!((one.select_camera, one.click), (Some(1), Click::Select));
    assert_eq!((one.select_image, one.zoom_to_camera), (None, None));
    assert_eq!((one.hovered_image, one.has_pointer), (None, true));
    assert_eq!(fixture.click(at, plain, 2).zoom_to_camera, Some(1));

    let ctrl = egui::Modifiers::CTRL | egui::Modifiers::COMMAND;
    let two = fixture.click(at, ctrl, 2);
    assert_eq!((two.select_camera, two.click), (Some(1), Click::Toggle));
    assert_eq!(two.zoom_to_camera, None);
}

/// The lines above the plots are not part of the title over them, side by side
/// or stacked: at the top edge and at the middle of each, the pointer reads that
/// line's own text, with the curve's values, and a click selects no camera.
#[test]
fn a_status_line_reads_its_values_and_does_not_select() {
    let lines = [
        (
            "Vignetting: kept, to radius 0.73",
            "At radius 0.73, the covered radius: R \u{2212}0.533, G \u{2212}0.426, \
             B \u{2212}0.266 stops.",
        ),
        (
            "Response: calibrated, to stored level 236",
            "At 236, the covered level: \u{2212}1.302 stops.",
        ),
    ];
    for size in [vec2(700.0, 800.0), vec2(341.0, 1200.0)] {
        let mut fixture = Fixture::sized(one_with_curves_and_one_without(), size);
        for (line, values) in lines {
            let rect = painted(&mut fixture, line).0;
            for y in [rect.top() + 0.5, rect.center().y] {
                let at = pos2(rect.center().x, y);
                let click = fixture.click(at, egui::Modifiers::default(), 1);
                assert_eq!(click.select_camera, None, "{line} at {at:?}, {size:?}");

                // Away first, since a tooltip waits for a move after a click,
                // and then for the pointer to have been still.
                for to in [pos2(size.x - 2.0, 2.0), at] {
                    fixture.frame(vec![egui::Event::PointerMoved(to)]);
                    fixture.time += 5.0;
                    fixture.frame(Vec::new());
                }
                fixture.frame(Vec::new());
                let texts = fixture.texts();
                let read = texts.iter().any(|text| text.contains(values));
                assert!(read, "{line} at {at:?}, {size:?}: {texts:?}");
            }
        }
    }
}

/// In a panel too narrow for two plots side by side the response stands under
/// the vignetting, and the table's sideways scroll moves neither.
#[test]
fn a_narrow_panel_stacks_a_cameras_plots() {
    let status = ["Vignetting: not kept", "Response: not calibrated"];
    let mut wide = Fixture::sized(one_with_curves_and_one_without(), vec2(700.0, 900.0));
    let [vignetting, response] = status.map(|text| painted(&mut wide, text).0);
    assert_eq!(vignetting.top(), response.top());
    assert!(response.left() > vignetting.right());

    let mut fixture = Fixture::sized(one_with_curves_and_one_without(), vec2(341.0, 1200.0));
    let before = status.map(|text| painted(&mut fixture, text));
    assert_eq!(before[0].0.left(), before[1].0.left());
    assert!(before[1].0.top() > before[0].0.bottom() + 100.0);
    let (red, _) = painted(&mut fixture, "Exposure");
    scroll_to_the_last_column(&mut fixture);
    assert!(painted(&mut fixture, "Exposure").0.left() < red.left());
    assert_eq!(status.map(|text| painted(&mut fixture, text)), before);
}

/// Only the cameras on screen are laid out, as only the rows are, and the rest
/// can be scrolled to.
#[test]
fn only_the_cameras_on_screen_are_drawn() {
    let mut fixture = Fixture::sized(
        node_with_cameras(&[Default::default(); 60]),
        vec2(700.0, 900.0),
    );
    fixture.ctx.enable_accesskit();
    // egui paints no text off the screen, so what is laid out is read off the
    // widgets, which it reports wherever they are.
    let titles = |fixture: &mut Fixture| -> Vec<String> {
        let (output, _) = fixture.output(Vec::new());
        let update = output.platform_output.accesskit_update.as_ref();
        let nodes = update.expect("AccessKit is on").nodes.iter();
        let mut titles: Vec<String> = nodes
            .filter_map(|(_, node)| node.label().map(str::to_string))
            .filter(|label| label.starts_with("Camera #"))
            .collect();
        titles.sort_by_key(|title| title[8..].split(' ').next().unwrap().parse::<usize>().ok());
        titles
    };
    let first = titles(&mut fixture);
    assert!(first[0].starts_with("Camera #0 "), "{first:?}");
    assert!(first.len() < 8, "{first:?}");
    fixture.frame(vec![
        egui::Event::PointerMoved(pos2(300.0, 300.0)),
        egui::Event::MouseWheel {
            unit: egui::MouseWheelUnit::Point,
            delta: vec2(0.0, -50_000.0),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: egui::Modifiers::default(),
        },
    ]);
    for _ in 0..60 {
        fixture.frame(Vec::new());
    }
    let last = titles(&mut fixture);
    assert!(last.last().unwrap().starts_with("Camera #59 "), "{last:?}");
}
