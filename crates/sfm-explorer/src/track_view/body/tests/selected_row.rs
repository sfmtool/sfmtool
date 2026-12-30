// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Headless tests for the selected image's row: its outline, and the scroll
//! that brings it on screen after a selection made in another panel. The
//! gestures of the other panels are applied as the dock applies them.

use super::super::selected_row::OUTLINE_WIDTH;
use super::super::table::ROW_HEIGHT;
use super::super::TrackBody;
use super::cache_photographs;
use crate::click::Click;
use crate::scene::{ImageRef, PointRef, ReconId, SceneNode};
use crate::state::edits::tests::projected_embedded_demo_with_tracks;
use crate::state::AppState;

/// Every image of the demo, and the length of every track but [`SHORT`]'s.
const IMAGES: usize = 8;
/// The last image, whose row is below the panel while the table is at its top.
const LAST: usize = IMAGES - 1;
/// The point seen by the first four images alone.
const SHORT: usize = 3;

/// The panel in a window that shows a few of a long track's rows and is
/// narrower than the table.
struct Fixture {
    state: AppState,
    id: ReconId,
    panel: TrackBody,
    ctx: egui::Context,
}

/// The outline of the selected image's row as one frame drew it.
#[derive(Debug, Clone, Copy)]
struct Outlined {
    rect: egui::Rect,
    /// The rows' part of the panel, under the headings and the boxes.
    rows: egui::Rect,
}

impl Outlined {
    fn on_screen(self) -> bool {
        self.rows.contains_rect(self.rect)
    }
}

impl Fixture {
    fn new() -> Self {
        let length = |point| if point == SHORT { 4 } else { IMAGES };
        let recon = projected_embedded_demo_with_tracks(5, length);
        let mut state = AppState::new();
        state.append_node(SceneNode::demo(recon));
        let id = state.selected_recon.expect("a selected reconstruction");
        cache_photographs(&mut state, id);
        Self {
            state,
            id,
            panel: TrackBody::new(),
            ctx: crate::test_support::viewer_context(),
        }
    }

    /// [`Self::new`] with point 0 selected and drawn, and no image selected.
    fn showing_a_point() -> Self {
        let mut fixture = Self::new();
        fixture.select_point(0);
        fixture.frame();
        fixture
    }

    /// Point 0's track drawn with the last image selected in another panel,
    /// scrolled back to the top by hand.
    fn scrolled_away() -> Self {
        let mut fixture = Self::showing_a_point();
        fixture.pick(0, LAST);
        fixture.frame();
        fixture.scroll_by_hand(egui::vec2(0.0, 5000.0));
        assert_eq!(fixture.down(), 0.0);
        fixture
    }

    fn select_point(&mut self, point: usize) {
        self.state.select_point(PointRef::new(self.id, point));
    }

    fn select_image(&mut self, image: usize) {
        self.state.select_image(Some(ImageRef::new(self.id, image)));
    }

    /// A click on a bin of the Colour Model panel's *Residuals* histograms
    /// that gives the view of `point` in `image`.
    fn pick(&mut self, point: usize, image: usize) {
        let point = PointRef::new(self.id, point);
        let image = ImageRef::new(self.id, image);
        self.state.click_view(point, image, Click::Select);
    }

    /// Edit point 0's track on the bench.
    fn edit(&mut self) -> String {
        self.state
            .put_point_on_bench(PointRef::new(self.id, 0), None)
            .expect("a live point")
    }

    fn frame(&mut self) -> Option<Outlined> {
        self.frame_with(Vec::new()).0
    }

    /// One frame with `events`: the one outline it drew, if any, and what it
    /// reported.
    fn frame_with(
        &mut self,
        events: Vec<egui::Event>,
    ) -> (Option<Outlined>, super::TrackBodyResponse) {
        let (outlines, response) = self.outlines(events);
        assert!(outlines.len() <= 1, "{outlines:?}");
        (outlines.first().copied(), response)
    }

    /// One frame with `events`: every outline it drew, and what it reported.
    fn outlines(&mut self, events: Vec<egui::Event>) -> (Vec<Outlined>, super::TrackBodyResponse) {
        let (output, response) = self.output(events);
        (self.outlines_in(&output), response)
    }

    /// One frame with `events`: its output, and what it reported.
    fn output(&mut self, events: Vec<egui::Event>) -> (egui::FullOutput, super::TrackBodyResponse) {
        self.state.refresh_viewed_track();
        let input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(900.0, 560.0),
            )),
            events,
            ..Default::default()
        };
        let (panel, state) = (&mut self.panel, &self.state);
        let mut response = None;
        let mut output = self.ctx.run_ui(input, |ui| {
            response = Some(panel.show(ui, state));
        });
        output.textures_delta.clear();
        (output, response.expect("the panel ran"))
    }

    /// Every outline of a selected image's row in `output`.
    fn outlines_in(&self, output: &egui::FullOutput) -> Vec<Outlined> {
        let color = self.ctx.global_style().visuals.selection.stroke.color;
        let stroke = egui::Stroke::new(OUTLINE_WIDTH, color);
        output
            .shapes
            .iter()
            .filter_map(|shape| match &shape.shape {
                egui::Shape::Rect(rect) if rect.stroke == stroke => Some(Outlined {
                    rect: rect.rect,
                    rows: shape.clip_rect,
                }),
                _ => None,
            })
            .collect()
    }

    /// Turn a trackpad by `delta` over the rows, and let the table settle.
    fn scroll_by_hand(&mut self, delta: egui::Vec2) {
        self.frame_with(vec![
            egui::Event::PointerMoved(self.over_a_row()),
            egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta,
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: egui::Modifiers::NONE,
            },
        ]);
        self.settle();
    }

    fn settle(&mut self) {
        for _ in 0..60 {
            self.frame();
        }
    }

    /// A place near the bottom of the panel, in a row and off every control.
    fn over_a_row(&self) -> egui::Pos2 {
        egui::pos2(312.0, 540.0)
    }

    /// How far down the rows are scrolled.
    fn down(&self) -> f32 {
        self.panel.scroll_offset.y
    }

    /// The next frame draws the row of `image` outlined and whole on screen.
    fn assert_shows(&mut self, image: usize) {
        let drawn = self.frame().expect("the row is outlined");
        assert!(drawn.on_screen(), "{image}: {drawn:?}");
        assert_eq!(self.outlined_image(drawn), image);
        // And it stays there.
        self.settle();
        let later = self.frame().expect("the row is outlined");
        assert_eq!(later.rect, drawn.rect);
    }

    /// The image of the row `drawn` is around, by the rows' places from the
    /// top of the table, which is in order of image.
    fn outlined_image(&self, drawn: Outlined) -> usize {
        let top = drawn.rect.top() - drawn.rows.top() + self.down();
        let pitch = ROW_HEIGHT + self.ctx.global_style().spacing.item_spacing.y;
        let row = (top / pitch).round();
        assert!((top - row * pitch).abs() < 1.0, "{top}");
        row as usize
    }
}

/// A click on a bin of the residuals brings the row of its view on screen,
/// outlined, whether the next view is one of the same point or, in the same
/// image or another, of another point.
#[test]
fn a_view_picked_in_a_histogram_is_outlined_and_on_screen() {
    let mut fixture = Fixture::showing_a_point();
    assert!(fixture.frame().is_none(), "no image is selected");
    for (point, image) in [(0, LAST), (0, 0), (1, LAST), (2, 1), (2, LAST)] {
        fixture.pick(point, image);
        fixture.assert_shows(image);
    }
    // The same image's view of another point, its row scrolled off by hand.
    fixture.scroll_by_hand(egui::vec2(0.0, 5000.0));
    let away = fixture.frame().expect("drawn above or below the panel");
    assert!(!away.on_screen(), "{away:?}");
    fixture.pick(1, LAST);
    fixture.assert_shows(LAST);
}

/// Edited mode outlines the row and scrolls to it as Viewed mode does.
#[test]
fn an_edited_tracks_row_is_outlined_and_on_screen() {
    let mut fixture = Fixture::new();
    let label = fixture.edit();
    fixture.frame();
    fixture.pick(0, LAST);
    assert_eq!(
        fixture.state.focused_track_label(fixture.id),
        Some(label.as_str())
    );
    fixture.assert_shows(LAST);
    assert!(fixture
        .state
        .selected_bench_observations(fixture.id, &label)
        .is_empty());
}

/// With the table scrolled fully left, the image's index stands clear of the
/// outline around its row, and its heading and *Thresholds* start where it
/// does, in both modes.
#[test]
fn the_image_index_is_clear_of_the_outline() {
    let viewed = Fixture::showing_a_point();
    let mut edited = Fixture::new();
    edited.edit();
    for mut fixture in [viewed, edited] {
        fixture.select_image(LAST);
        fixture.settle();
        let (output, _) = fixture.output(Vec::new());
        assert_eq!(fixture.panel.scroll_offset.x, 0.0);
        let outline = fixture.outlines_in(&output)[0].rect;
        let texts = crate::test_support::output_text_rects(&output);
        let left_of = |text: &str, within: egui::Rect| {
            let mut found = texts
                .iter()
                .filter(|t| t.text == text && within.intersects(t.rect));
            let first = found.next().unwrap_or_else(|| panic!("no {text}")).rect;
            assert!(found.next().is_none(), "two of {text}");
            first.left()
        };
        let index = left_of(&LAST.to_string(), outline);
        let gap = index - (outline.left() + OUTLINE_WIDTH);
        assert!(gap >= 3.0, "{gap} points between the outline and the index");
        for above in ["Img", "Thresholds"] {
            assert_eq!(left_of(above, egui::Rect::EVERYTHING), index, "{above}");
        }
    }
}

/// A row already whole on screen is not moved, and one cut off is.
#[test]
fn a_row_on_screen_is_not_scrolled_to() {
    let mut fixture = Fixture::showing_a_point();
    fixture.select_image(0);
    fixture.assert_shows(0);
    assert_eq!(fixture.down(), 0.0);

    // One point of the first row is above the rows' part of the panel.
    fixture.scroll_by_hand(egui::vec2(0.0, -1.0));
    let down = fixture.down();
    assert!(down > 0.5 && down < ROW_HEIGHT, "{down}");
    fixture.select_image(1);
    fixture.assert_shows(1);
    assert_eq!(fixture.down(), down);
    fixture.select_image(0);
    fixture.assert_shows(0);
    assert_eq!(fixture.down(), 0.0);
}

/// The user's own scroll after the selection stands, on the same point put on
/// the bench, renamed and viewed again as well.
#[test]
fn a_scroll_by_hand_after_the_selection_stands() {
    let mut fixture = Fixture::scrolled_away();
    let label = fixture.edit();
    fixture.settle();
    assert_eq!(fixture.down(), 0.0, "ticking Edit scrolled");
    let id = fixture.id;
    fixture
        .state
        .rename_bench_item(id, &label, "renamed")
        .expect("a free label");
    fixture.settle();
    assert_eq!(fixture.down(), 0.0, "a rename scrolled");
    fixture.state.set_editing(id, false).expect("unfocused");
    fixture.settle();
    assert_eq!(fixture.down(), 0.0, "clearing Edit scrolled");
    // Another selection scrolls again.
    fixture.select_image(LAST - 1);
    fixture.assert_shows(LAST - 1);
}

/// A bench item with no point behind it is the same track after a rename.
#[test]
fn renaming_an_item_with_no_origin_does_not_scroll() {
    let mut fixture = Fixture::new();
    let id = fixture.id;
    let label = fixture.edit();
    fixture.frame();
    // Its origin deleted, the item is named by nothing but its ID.
    fixture
        .state
        .delete_point(PointRef::new(id, 0))
        .expect("deletable");
    fixture.state.focus_bench_item(id, &label).expect("there");
    fixture.select_image(LAST);
    fixture.assert_shows(LAST);
    let track = fixture.state.bench_track(id, &label).expect("there");
    assert_eq!(track.observations.len(), IMAGES);
    let node = fixture.state.node(id).expect("loaded");
    assert_eq!(fixture.state.resolved_origin(node, track), None);

    fixture.scroll_by_hand(egui::vec2(0.0, 5000.0));
    fixture
        .state
        .rename_bench_item(id, &label, "renamed")
        .expect("a free label");
    fixture.settle();
    assert_eq!(fixture.down(), 0.0);
}

/// A selection made while the panel is hidden scrolls on the first frame that
/// draws it, and only to the last of several.
#[test]
fn a_selection_made_while_hidden_scrolls_when_the_panel_is_drawn() {
    let mut fixture = Fixture::showing_a_point();
    // No frame between these: the panel is behind another tab.
    fixture.pick(1, 0);
    fixture.pick(2, LAST);
    fixture.assert_shows(LAST);

    // Likewise a panel that has never been drawn.
    let mut fixture = Fixture::new();
    fixture.pick(0, LAST);
    fixture.assert_shows(LAST);
}

/// A selected image with no row in the track leaves nothing waiting: neither
/// the frames after it nor a row the track gains later scrolls the table.
#[test]
fn an_image_with_no_row_leaves_no_scroll_behind() {
    let mut fixture = Fixture::new();
    let id = fixture.id;
    let label = fixture
        .state
        .put_point_on_bench(PointRef::new(id, SHORT), None)
        .expect("a live point");
    fixture.frame();
    fixture.select_image(LAST);
    assert!(fixture.frame().is_none(), "{LAST} has no row");
    fixture.settle();
    assert_eq!(fixture.down(), 0.0);

    let seed = crate::bench::Seed::Pixel {
        pixel: [124.0, 93.0],
        radius_px: None,
    };
    for image in [LAST - 1, LAST] {
        fixture
            .state
            .add_bench_observation(&label, ImageRef::new(id, image), &seed)
            .expect("a pixel on the sensor");
    }
    fixture.settle();
    let gained = fixture.frame().expect("the new row is outlined");
    assert!(!gained.on_screen(), "{gained:?}");
    assert_eq!(fixture.down(), 0.0);
}

/// A click on a row cut off by the panel's bottom edge selects its image and
/// leaves the table where it is.
#[test]
fn a_click_on_a_row_does_not_scroll_the_table() {
    let mut fixture = Fixture::showing_a_point();
    // Half of the row under the pointer is below the panel.
    fixture.scroll_by_hand(egui::vec2(0.0, -30.0));
    let down = fixture.down();
    let at = fixture.over_a_row();
    fixture.frame_with(vec![egui::Event::PointerMoved(at)]);
    let button = |pressed| egui::Event::PointerButton {
        pos: at,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::default(),
    };
    let (_, response) = fixture.frame_with(vec![button(true), button(false)]);
    let image = response.select_image.expect("a row was clicked");
    fixture.select_image(image);
    fixture.settle();
    let drawn = fixture.frame().expect("the row is outlined");
    assert!(!drawn.on_screen(), "the row is cut off: {drawn:?}");
    assert_eq!(fixture.outlined_image(drawn), image);
    assert_eq!(fixture.down(), down);
}

/// The scroll down to a row leaves the sideways scroll, and the headings, where
/// they are, and the outline spans what is on screen.
#[test]
fn the_scroll_to_a_row_keeps_the_sideways_scroll() {
    let mut fixture = Fixture::showing_a_point();
    fixture.scroll_by_hand(egui::vec2(-240.0, 0.0));
    let across = fixture.panel.scroll_offset.x;
    assert!(across > 100.0, "{across}");
    fixture.select_image(LAST);
    fixture.assert_shows(LAST);
    assert!(fixture.down() > 0.0);
    assert_eq!(fixture.panel.scroll_offset.x, across);
    let drawn = fixture.frame().expect("the row is outlined");
    assert_eq!(drawn.rect.x_range(), drawn.rows.x_range());
}

/// A table still coasting from a drag stops at the row.
#[test]
fn the_scroll_to_a_row_ends_an_earlier_drags_coasting() {
    let mut fixture = Fixture::showing_a_point();
    let from = fixture.over_a_row();
    for events in super::drag_frames(from, from - egui::vec2(0.0, 60.0)) {
        fixture.frame_with(events);
    }
    let before = fixture.down();
    fixture.frame();
    assert!(fixture.down() > before + 1.0, "the table coasts");
    fixture.select_image(0);
    fixture.assert_shows(0);
}

/// With two sightings in the selected image, both rows are outlined, and one of
/// them on screen is enough.
#[test]
fn either_of_two_sightings_in_the_image_is_enough() {
    let mut fixture = Fixture::new();
    let label = fixture.edit();
    let seed = crate::bench::Seed::Pixel {
        pixel: [124.0, 93.0],
        radius_px: None,
    };
    fixture
        .state
        .add_bench_observation(&label, ImageRef::new(fixture.id, 0), &seed)
        .expect("a second sighting in one image is allowed");
    fixture.select_image(0);
    fixture.outlines(Vec::new());
    assert_eq!(fixture.outlines(Vec::new()).0.len(), 2);

    // The first of the two above the panel and the second at its top.
    fixture.select_image(4);
    fixture.outlines(Vec::new());
    let pitch = ROW_HEIGHT + fixture.ctx.global_style().spacing.item_spacing.y;
    fixture.panel.scroll_offset.y = pitch;
    fixture.outlines(Vec::new());
    fixture.select_image(0);
    let (drawn, _) = fixture.outlines(Vec::new());
    let on_screen: Vec<bool> = drawn.iter().map(|row| row.on_screen()).collect();
    assert_eq!(on_screen, [false, true], "{drawn:?}");
    assert_eq!(fixture.down(), pitch);
}

/// A commit re-seats the track on another point, and neither it nor its undo
/// is another track.
#[test]
fn a_commit_and_its_undo_do_not_scroll() {
    let mut fixture = Fixture::scrolled_away();
    let id = fixture.id;
    let label = fixture.edit();
    fixture
        .state
        .set_bench_verdict(id, &label, 0, sfmtool_core::bench::Verdict::Out)
        .expect("a row to turn out");
    fixture.settle();
    let origin = |fixture: &Fixture| {
        let node = fixture.state.node(id).expect("loaded");
        let track = fixture.state.bench_track(id, &label).expect("there");
        fixture.state.resolved_origin(node, track)
    };
    let before = origin(&fixture);
    let written = fixture.state.commit_bench_track(id, &label);
    assert!(written.expect("a track stage").changed);
    fixture.panel.forget_recon(id);
    assert_ne!(origin(&fixture), before);
    fixture.settle();
    assert!(fixture.frame().is_some());
    assert_eq!(fixture.down(), 0.0, "the commit scrolled");
    fixture.state.undo(id).expect("an edit to undo");
    fixture.settle();
    assert_eq!(fixture.down(), 0.0, "the undo scrolled");
}
