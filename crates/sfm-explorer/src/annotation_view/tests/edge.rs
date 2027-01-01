// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Headless tests of what Annotation View shows of an edge, stored and on the
//! bench: the header, the count line, the vertex rows and their gestures, the
//! toolbar, and the empty state's links, on the fixtures in
//! [`crate::annotations::edge::fixture`].

use egui::accesskit::Role;
use sfmtool_core::bench::EdgeSides;
use sfmtool_core::{EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex};

use super::super::edge::ANNOTATION_RENAME_NAME;
use super::super::*;
use crate::annotations::edge::fixture::{
    cliff_state, edges, editable_edged_state, measured_and_edged_state,
};
use crate::annotations::EdgeRef;
use crate::bench::annotation::EdgeStep;
use crate::test_support::FormDriver;

/// The panel drawn frame after frame, with the state read anew each frame.
struct Driver {
    form: FormDriver,
    panel: AnnotationView,
}

impl Driver {
    /// The panel in a window of `size` points, laid out twice.
    fn new(state: &AppState, size: egui::Vec2) -> Self {
        let mut driver = Self {
            form: FormDriver::new(size),
            panel: AnnotationView::new(),
        };
        driver.frame(state, Vec::new());
        driver.frame(state, Vec::new());
        driver
    }

    fn frame(&mut self, state: &AppState, events: Vec<egui::Event>) -> AnnotationViewResponse {
        let mut response = None;
        let panel = &mut self.panel;
        self.form
            .frame(events, &mut |ui| response = Some(panel.show(ui, state)));
        response.expect("the panel ran")
    }

    /// Hover `pos` and press and release `which` there `times` times with
    /// `modifiers` held, giving the response of the hover and of each release.
    fn click_at(
        &mut self,
        state: &AppState,
        pos: Pos2,
        which: egui::PointerButton,
        modifiers: egui::Modifiers,
        times: usize,
    ) -> Vec<AnnotationViewResponse> {
        let over = vec![
            egui::Event::ModifiersChanged(modifiers),
            egui::Event::PointerMoved(pos),
        ];
        let mut out = vec![self.frame(state, over)];
        let button = |pressed| egui::Event::PointerButton {
            pos,
            button: which,
            pressed,
            modifiers,
        };
        for _ in 0..times {
            let held = vec![egui::Event::PointerMoved(pos), button(true)];
            self.frame(state, held);
            out.push(self.frame(state, vec![button(false)]));
        }
        out
    }

    /// Click the one button named `name`, giving the response of the release.
    #[track_caller]
    fn press_button(&mut self, state: &AppState, name: &str) -> AnnotationViewResponse {
        let pos = self.form.the(Role::Button, name).rect.center();
        self.click_at(
            state,
            pos,
            egui::PointerButton::Primary,
            egui::Modifiers::NONE,
            1,
        )
        .pop()
        .expect("a release")
    }

    fn paints(&self, text: &str) -> bool {
        self.form.texts.iter().any(|t| t == text)
    }

    /// Where the row of vertex `index` was drawn.
    #[track_caller]
    fn row(&self, index: usize) -> Rect {
        let rows = self.panel.vertex_rows();
        let found = rows.iter().find(|(vertex, _)| *vertex == index);
        found
            .unwrap_or_else(|| panic!("no row {index} in {rows:?}"))
            .1
    }

    /// A place on the first line of the row of vertex `index`, off its crop and
    /// its controls.
    #[track_caller]
    fn first_line(&self, index: usize) -> Pos2 {
        self.row(index).left_top() + egui::vec2(12.0, 12.0)
    }

    /// Click `pos` with the primary button and then type `text` over what the
    /// field there holds, giving every frame's response.
    fn type_at(&mut self, state: &AppState, pos: Pos2, text: &str) -> Vec<AnnotationViewResponse> {
        let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
        let mut out = self.click_at(state, pos, primary, none, 1);
        out.push(self.frame(state, vec![key(egui::Key::A, egui::Modifiers::COMMAND)]));
        out.push(self.frame(state, vec![egui::Event::Text(text.into())]));
        out
    }
}

/// `key` pressed with `modifiers` held.
fn key(key: egui::Key, modifiers: egui::Modifiers) -> egui::Event {
    egui::Event::Key {
        key,
        physical_key: None,
        pressed: true,
        repeat: false,
        modifiers,
    }
}

const SIZE: egui::Vec2 = egui::vec2(420.0, 700.0);

/// A window that shows every row of the fixtures' edges.
const TALL: egui::Vec2 = egui::vec2(420.0, 1500.0);

fn edge(id: ReconId, index: usize) -> EdgeRef {
    EdgeRef::new(id, index)
}

/// Node `id`'s one stored edge, replaced by hand with one the test makes.
fn state_storing(row: EdgeAnnotationRow) -> (AppState, ReconId) {
    let mut recon = crate::annotations::edge::fixture::editable_edged_reconstruction();
    recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&[row]));
    let mut state = AppState::new();
    let id = state.append_node(crate::scene::SceneNode::from_path(
        std::path::Path::new("made.sfmr"),
        recon,
    ));
    (state, id)
}

/// A vertex of image `image` at `x`, with a surface on the left.
fn vertex(image: u32, x: f32) -> EdgeVertex {
    EdgeVertex {
        image,
        xy: [x, 20.0],
        tangent_xy: [1.0, 0.0],
        surface_left: true,
        surface_right: false,
    }
}

/// The wheel turned down further than any list here is long.
fn wheel_down() -> egui::Event {
    egui::Event::MouseWheel {
        unit: egui::MouseWheelUnit::Point,
        delta: egui::vec2(0.0, -1.0e6),
        phase: egui::TouchPhase::Move,
        source: egui::MouseWheelSource::Unknown,
        modifiers: egui::Modifiers::NONE,
    }
}

/// With nothing selected the panel lists the edges under the distances as
/// the Scene tree lists them, and a click on one reports it. A
/// reconstruction that stores neither says so.
#[test]
fn the_empty_state_lists_the_edges_and_a_link_selects_one() {
    let (state, id) = measured_and_edged_state();
    let mut driver = Driver::new(&state, SIZE);
    for text in [
        NOTHING_SELECTED,
        "The distances measured stores:",
        "The edges measured stores:",
        "Edge #0  ridge  3 vertices in 3 images",
        "Edge #2  eave  3 vertices in 2 images",
    ] {
        assert!(driver.paints(text), "{text:?} in {:?}", driver.form.texts);
    }
    let links = driver.panel.annotation_link_rects().to_vec();
    assert_eq!(links.len(), 3);
    let last_measurement = driver.panel.link_rects().last().expect("a measurement");
    assert!(last_measurement.bottom() <= links[0].top());
    let clicked = driver.click_at(
        &state,
        links[1].center(),
        egui::PointerButton::Primary,
        egui::Modifiers::COMMAND,
        1,
    );
    assert_eq!(clicked[0].select_annotation, None);
    assert_eq!(clicked[1].select_annotation, Some(edge(id, 1).into()));
    assert_eq!(clicked[1].click, Click::Toggle);

    let (mut state, id) = editable_edged_state();
    for _ in 0..3 {
        let driver = Driver::new(&state, SIZE);
        assert!(!driver.paints("edged stores no annotations."));
        assert!(!driver.paints("The distances edged stores:"));
        state.delete_annotation(edge(id, 0)).unwrap();
    }
    let driver = Driver::new(&state, SIZE);
    assert!(driver.paints("edged stores no annotations."));
    assert!(!driver.paints("The edges edged stores:"));
}

/// A selected edge draws its title, its label, its count line and a row per
/// vertex with its image, pixel, tangent and flagged sides, and nothing that
/// edits it. The hover text gives the numbers as stored.
#[test]
fn a_selected_edge_draws_its_header_and_a_row_per_vertex() {
    let (mut state, id) = editable_edged_state();
    let expected = [
        "Label: sill",
        "2 vertices in 2 images",
        "Vertex 0  image_001.jpg",
        "(13.0, 20.0)  tangent (0.600, 0.800)",
        "Vertex 1  image_002.jpg",
        "surface on the right",
    ];
    state.select_annotation(edge(id, 0));
    let mut driver = Driver::new(&state, TALL);
    assert!(driver.paints("Edge #0"));
    assert_eq!(driver.panel.vertex_rows().len(), 3);
    assert!(driver.paints("surface on the left and right"));
    for text in expected {
        let shared = text == "Vertex 1  image_002.jpg";
        assert!(!driver.paints(text) || shared, "{text:?} of another edge");
    }
    state.select_annotation(edge(id, 1));
    driver.frame(&state, Vec::new());
    assert!(driver.paints("Edge #1"));
    for text in expected {
        assert!(driver.paints(text), "{text:?} in {:?}", driver.form.texts);
    }
    assert_eq!(driver.panel.vertex_rows().len(), 2);
    assert!(driver.panel.toolbar().is_empty());

    let over = driver.first_line(0);
    assert!(!driver.form.paints("0.6, 0.8"));
    driver.frame(&state, vec![egui::Event::PointerMoved(over)]);
    driver.frame(&state, Vec::new());
    driver.frame(&state, Vec::new());
    assert!(
        driver.form.paints("pixel (13, 20)\ntangent (0.6, 0.8)"),
        "{:?}",
        driver.form.texts
    );
}

/// The texts a row draws under its flagged sides, top to bottom.
fn reading_of(driver: &Driver, index: usize) -> Vec<String> {
    let button = driver
        .form
        .widgets
        .iter()
        .find(|widget| widget.name.starts_with(&format!("Vertex {index}  ")))
        .expect("the row's button");
    let lines: Vec<&str> = button.name.split("  ").collect();
    let sides = lines.iter().position(|l| l.starts_with("surface on"));
    lines[sides.expect("the sides' line") + 1..]
        .iter()
        .map(|l| l.to_string())
        .collect()
}

/// Each row gives its vertex's position under its flags, the patch that is on
/// and how far past its border, and with both sides flagged what the other
/// side has; or why there is no position and what would answer without the
/// flags. The hover text gives both sides.
#[test]
fn a_vertex_row_gives_its_position_and_what_each_side_has() {
    let (mut state, id) = cliff_state();
    state.select_annotation(edge(id, 0));
    let mut driver = Driver::new(&state, TALL);
    let point = |p: usize| crate::scene::point_id(&state.scene[0], p);
    let [zero, one, two] = [0, 1, 2].map(point);
    let past = "0.050 patch widths past the patch's border";

    let first = reading_of(&driver, 0);
    assert!(first[0].starts_with("Position: (0.2200, "), "{first:?}");
    assert!(first[0].ends_with(" m"), "{first:?}");
    assert_eq!(first[1..], [format!("From {zero}, {past}")]);
    let second = reading_of(&driver, 1);
    assert!(second[0].contains(", -1.000) m"), "{second:?}");
    assert_eq!(
        second[1..],
        [
            format!("From {one} on the right"),
            format!("Left: 1.01 m away, {zero}"),
        ]
    );
    assert_eq!(
        reading_of(&driver, 2),
        [
            "No position: no patch on the left reaches the pixel".to_string(),
            format!("Without the flags: a position from {two}, on the right"),
        ]
    );
    assert_eq!(
        reading_of(&driver, 3)[1..],
        [
            format!("From {two} on the right, {past}"),
            "Left: no patch reaches the pixel".to_string(),
        ]
    );
    // The last line of a row is inside the row.
    let mut panel = AnnotationView::new();
    let input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, TALL)),
        ..Default::default()
    };
    let texts = crate::test_support::painted_text_rects(&egui::Context::default(), input, |ui| {
        egui::CentralPanel::default().show(ui, |ui| panel.show(ui, &state));
    });
    let last = texts.iter().find(|t| t.text.starts_with("Left: 1.01 m"));
    let (last, (_, row)) = (last.expect("the other side's line"), panel.vertex_rows()[1]);
    assert!(row.contains_rect(last.rect), "{:?} in {row:?}", last.rect);

    let over = driver.first_line(1);
    let whole = "The vertex's position is the one on the right";
    assert!(!driver.form.paints(whole));
    driver.frame(&state, vec![egui::Event::PointerMoved(over)]);
    driver.frame(&state, Vec::new());
    driver.frame(&state, Vec::new());
    for text in [
        whole.to_string(),
        "\nLeft: (0.2200, ".to_string(),
        format!("\nFrom {zero}, {past}\nRight: ("),
        format!("\nFrom {one}, which holds the pixel"),
    ] {
        assert!(
            driver.form.paints(&text),
            "{text:?} in {:?}",
            driver.form.texts
        );
    }
}

/// A row is as high as what is in it: its crop, and five lines for a vertex with
/// one side flagged or none in reach and six for one with both. So the space from
/// the last line of a row to the first of the next is the same between any two
/// rows.
#[test]
fn the_space_between_vertex_rows_is_even() {
    let (mut state, id) = cliff_state();
    state.select_annotation(edge(id, 0));
    let mut panel = AnnotationView::new();
    let input = egui::RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, TALL)),
        ..Default::default()
    };
    let texts = crate::test_support::painted_text_rects(&egui::Context::default(), input, |ui| {
        egui::CentralPanel::default().show(ui, |ui| panel.show(ui, &state));
    });
    let rows = panel.vertex_rows();
    assert_eq!(rows.len(), 4);
    let mut below = Vec::new();
    let mut lines = Vec::new();
    for (_, row) in rows {
        let inside = texts.iter().filter(|t| row.contains(t.rect.center()));
        let bottoms: Vec<f32> = inside.map(|t| t.rect.bottom()).collect();
        lines.push(bottoms.len());
        below.push(row.bottom() - bottoms.into_iter().fold(f32::MIN, f32::max));
    }
    // The crop's own text is one: the fixture has no photographs.
    assert_eq!(lines, [6, 7, 6, 7]);
    assert!(
        below.iter().all(|space| (space - below[0]).abs() < 0.5),
        "{below:?}"
    );
    let apart = |pair: &[(usize, Rect)]| pair[1].1.top() - pair[0].1.bottom();
    let gap = apart(&rows[..2]);
    assert!(gap > 0.0);
    assert!(rows.windows(2).all(|pair| (apart(pair) - gap).abs() < 0.01));
}

/// An item's rows read the vertices as the item holds them: a step that
/// changes a vertex's flags changes what its row gives.
#[test]
fn an_items_row_reads_the_vertex_the_item_holds() {
    let (mut state, id) = cliff_state();
    state.annotation_auto_commit = false;
    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    let mut driver = Driver::new(&state, SIZE);
    assert!(reading_of(&driver, 0)[0].starts_with("Position: (0.2200, "));
    let step = EdgeStep::SetVertexSides {
        vertex: 0,
        sides: EdgeSides {
            left: false,
            right: true,
        },
    };
    state.step_bench_edge(id, "edge #0", &step).unwrap();
    driver.frame(&state, Vec::new());
    let reading = reading_of(&driver, 0);
    let one = crate::scene::point_id(&state.scene[0], 1);
    assert_eq!(reading[1..], [format!("From {one}")]);
}

/// A focused annotation item draws the toolbar, where it came from, its own
/// label and its own vertices, which a step changes while the stored edge
/// stays as it is, and *Rename*'s bench label is not the edge's label.
#[test]
fn an_annotation_item_draws_its_toolbar_header_and_vertices() {
    let (mut state, id) = editable_edged_state();
    // Auto-Commit cleared: each step stays on the bench until a commit.
    state.annotation_auto_commit = false;
    state.select_annotation(edge(id, 1));
    let mut driver = Driver::new(&state, TALL);
    assert!(driver.paints("Label: sill"));
    assert!(!driver.paints("From Edge #1: Commit replaces it"));
    state.put_annotation_on_bench(edge(id, 1)).unwrap();
    driver.frame(&state, Vec::new());
    assert_eq!(
        driver.panel.toolbar(),
        ["Commit", "Discard", "Rename"].map(|name| (name.to_string(), None))
    );
    // The label is in its field now, named beside it.
    for text in [
        "edge #1",
        "From Edge #1: Commit replaces it",
        "Label",
        "sill",
    ] {
        assert!(driver.paints(text), "{text:?} in {:?}", driver.form.texts);
    }
    assert!(!driver.paints("Label: sill"));
    assert!(!driver.paints("3 vertices in 3 images"));
    let step = EdgeStep::AddVertex {
        vertex: None,
        image: 4,
        pixel: [30.0, 40.0],
        tangent: Some([0.0, 1.0]),
        sides: None,
    };
    state.step_bench_edge(id, "edge #1", &step).unwrap();
    state.rename_bench_item(id, "edge #1", "my edge").unwrap();
    driver.frame(&state, Vec::new());
    for text in [
        "my edge",
        "sill",
        "3 vertices in 3 images",
        "Vertex 2",
        "image_004.jpg",
        "30",
        "40",
        "tangent (0.000, 1.000)",
    ] {
        assert!(driver.paints(text), "{text:?} in {:?}", driver.form.texts);
    }
    state.unfocus_bench_item();
    driver.frame(&state, Vec::new());
    assert!(driver.paints("2 vertices in 2 images"));
    assert!(driver.panel.toolbar().is_empty());
}

/// The names of the toolbar's buttons, in order.
fn buttons(driver: &Driver) -> Vec<&str> {
    let toolbar = driver.panel.toolbar();
    toolbar.iter().map(|(name, _)| name.as_str()).collect()
}

/// With Auto-Commit ticked the toolbar of an annotation item draws the box,
/// *Discard* and *Rename*, and no *Commit* while the row holds the item; a
/// click on the box asks for it to be cleared, and cleared, *Commit* is there
/// and a click on it names the item and a click on the box asks for the tick.
#[test]
fn auto_commit_hides_an_annotation_items_commit_while_its_row_holds_it() {
    let (mut state, id) = editable_edged_state();
    state.select_annotation(edge(id, 1));
    let mut driver = Driver::new(&state, SIZE);
    assert_eq!(driver.panel.auto_commit_box(), None);
    state.put_annotation_on_bench(edge(id, 1)).unwrap();
    driver.frame(&state, Vec::new());
    assert_eq!(buttons(&driver), ["Discard", "Rename"]);
    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
    let at = driver.panel.auto_commit_box().expect("the box").center();
    let ticked_hint = "Each change to this edge is written into the reconstruction with it. \
                       Clear to keep changes on the bench until Commit";
    let clear_hint = "Write each change to this edge into the reconstruction with it, and what \
                      the bench holds now at once";
    assert!(!driver.form.paints(ticked_hint));
    driver.frame(&state, vec![egui::Event::PointerMoved(at)]);
    driver.frame(&state, Vec::new());
    assert!(
        driver.form.paints(ticked_hint) && !driver.form.paints(clear_hint),
        "{:?}",
        driver.form.texts
    );
    let clicked = driver.click_at(&state, at, primary, none, 1);
    assert_eq!(clicked[0].set_auto_commit, None);
    assert_eq!(clicked[1].set_auto_commit, Some(false));

    state.set_annotation_auto_commit(false);
    let mut driver = Driver::new(&state, SIZE);
    for _ in 0..2 {
        driver.frame(&state, vec![egui::Event::PointerMoved(at)]);
    }
    assert_eq!(buttons(&driver), ["Commit", "Discard", "Rename"]);
    assert!(driver.form.paints(clear_hint), "{:?}", driver.form.texts);
    let commit = driver.press_button(&state, "Commit");
    assert_eq!(commit.commit, Some((id, "edge #1".to_string())));
    // Auto-Commit clear draws no line, whatever the item holds.
    let step = EdgeStep::RemoveVertex { vertex: 0 };
    state.step_bench_edge(id, "edge #1", &step).unwrap();
    driver.frame(&state, Vec::new());
    assert!(driver.panel.toolbar()[0].1.is_some());
    assert_eq!(driver.panel.refusal_line(), None);
    let at = driver.panel.auto_commit_box().expect("the box").center();
    let clicked = driver.click_at(&state, at, primary, none, 1);
    assert_eq!(clicked[1].set_auto_commit, Some(true));
}

/// With Auto-Commit ticked, a new edge of one vertex shows *Commit* greyed
/// with the sentence its commit refuses it with, and the line under the
/// toolbar says it in the ordinary text colour. A second vertex is committed,
/// and both are gone. A stored edge cut to one vertex, and a new edge whose
/// commit a proposal refuses, say so in the error colour.
#[test]
fn an_edge_of_one_vertex_says_why_it_is_not_committed() {
    use crate::camera_model_proposal::{Dropped, PROPOSAL_OPEN_HINT};
    let (mut state, id) = editable_edged_state();
    let left = EdgeSides {
        left: true,
        right: false,
    };
    let label = state
        .start_edge(ImageRef::new(id, 2), [14.0, 20.0], [1.0, 0.0], left)
        .unwrap()
        .label;
    let mut driver = Driver::new(&state, SIZE);
    let visuals = driver.form.ctx.global_style().visuals.clone();
    let (plain, error) = (visuals.text_color(), visuals.error_fg_color);
    assert_ne!(plain, error);
    assert!(driver.paints("From no stored row: Commit adds it as a new row"));
    assert!(driver.paints("1 vertex in 1 image"));
    assert_eq!(driver.panel.vertex_rows().len(), 1);
    assert_eq!(buttons(&driver), ["Commit", "Discard", "Rename"]);
    let refusal = driver.panel.toolbar()[0].1.clone().expect("greyed");
    assert_eq!(driver.press_button(&state, "Commit").commit, None);
    assert_eq!(
        state.commit_bench_annotation(id, &label).map(|_| ()),
        Err(refusal.clone())
    );
    let line = format!("Not committed: {refusal}");
    assert_eq!(driver.panel.refusal_line(), Some(line.as_str()));
    assert!(driver.form.paints(&line), "{:?}", driver.form.texts);
    assert_eq!(driver.panel.refusal_line_colour(), Some(plain));

    // A proposal refuses the commit whatever the edge holds.
    let camera = crate::scene::CameraRef::new(id, 0);
    state
        .open_camera_model_proposal(camera, None)
        .expect("opens");
    state.settle_camera_model_proposal_job();
    driver.frame(&state, Vec::new());
    let proposal = format!("Not committed: {PROPOSAL_OPEN_HINT}");
    assert_eq!(driver.panel.refusal_line(), Some(proposal.as_str()));
    assert_eq!(driver.panel.refusal_line_colour(), Some(error));
    assert!(state.drop_camera_model_proposal(id, Dropped::Cancelled));

    let step = EdgeStep::AddVertex {
        vertex: None,
        image: 2,
        pixel: [40.0, 20.0],
        tangent: None,
        sides: None,
    };
    state.step_bench_edge(id, &label, &step).unwrap();
    driver.frame(&state, Vec::new());
    assert_eq!(buttons(&driver), ["Discard", "Rename"]);
    assert_eq!(driver.panel.refusal_line(), None);
    assert!(driver.paints("From Edge #3: Commit replaces it"));

    let cut = EdgeStep::RemoveVertex { vertex: 1 };
    state.step_bench_edge(id, &label, &cut).unwrap();
    driver.frame(&state, Vec::new());
    assert_eq!(driver.panel.toolbar()[0].1, Some(refusal));
    assert_eq!(driver.panel.refusal_line(), Some(line.as_str()));
    assert_eq!(driver.panel.refusal_line_colour(), Some(error));
}

// ---- The label field -------------------------------------------------------

/// Click into the label field, select what it holds and type `text` over it.
fn type_label(driver: &mut Driver, state: &AppState, text: &str) -> Vec<AnnotationViewResponse> {
    let at = driver.panel.annotation_label_rect().expect("the field");
    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
    let mut out = driver.click_at(state, at.center(), primary, none, 1);
    let typed = vec![
        super::key(egui::Key::A, egui::Modifiers::COMMAND),
        egui::Event::Text(text.to_string()),
    ];
    out.push(driver.frame(state, typed));
    out
}

fn any_set(responses: &[AnnotationViewResponse]) -> Option<(ReconId, String, String)> {
    let mut set = responses.iter().filter_map(|r| r.set_label.clone());
    let first = set.next();
    assert_eq!(set.next(), None, "asked for twice");
    first
}

/// The label field of an annotation item asks for the label step once on
/// Enter and once when it loses the focus, and never while it is typed in;
/// Escape puts back what the item holds, and a field left with the text it
/// had asks for nothing.
#[test]
fn an_annotation_items_label_field_commits_as_a_measurements_does() {
    use egui::{Key, Modifiers, PointerButton};
    let (mut state, id) = editable_edged_state();
    state.put_annotation_on_bench(edge(id, 1)).unwrap();
    let mut driver = Driver::new(&state, SIZE);
    let field = |driver: &Driver| {
        driver.form.the(
            Role::TextInput,
            super::super::edge::ANNOTATION_LABEL_FIELD_NAME,
        )
    };
    assert!(field(&driver).enabled);
    let press = |driver: &mut Driver, state: &AppState, which| {
        let mut out = vec![driver.frame(state, vec![super::key(which, Modifiers::NONE)])];
        out.push(driver.frame(state, Vec::new()));
        out
    };
    let away = |driver: &mut Driver, state: &AppState| {
        let foot = Pos2::new(200.0, 690.0);
        driver.click_at(state, foot, PointerButton::Primary, Modifiers::NONE, 1)
    };
    let asked = |to: &str| Some((id, "edge #1".to_string(), to.to_string()));

    assert_eq!(any_set(&type_label(&mut driver, &state, "lintel")), None);
    driver.frame(&state, Vec::new());
    assert!(driver.paints("lintel"), "{:?}", driver.form.texts);
    let entered = press(&mut driver, &state, Key::Enter);
    assert_eq!(any_set(&entered), asked("lintel"));

    type_label(&mut driver, &state, "rim");
    assert_eq!(any_set(&away(&mut driver, &state)), asked("rim"));

    type_label(&mut driver, &state, "eave");
    assert_eq!(any_set(&press(&mut driver, &state, Key::Escape)), None);
    assert_eq!(any_set(&away(&mut driver, &state)), None);
    assert!(driver.paints("sill") && !driver.paints("eave"));

    type_label(&mut driver, &state, "sill");
    assert_eq!(any_set(&press(&mut driver, &state, Key::Enter)), None);
}

/// While a task holds the node, or on a view-only bench, the label field is
/// greyed and takes no typing, as the step would be refused.
#[test]
fn an_annotation_items_label_field_is_greyed_while_the_step_is_refused() {
    use crate::background::{Finished, Operation};
    let (mut held, id) = editable_edged_state();
    held.put_annotation_on_bench(edge(id, 1)).unwrap();
    let mut driver = Driver::new(&held, SIZE);
    type_label(&mut driver, &held, "lintel");
    driver.frame(&held, Vec::new());
    assert!(
        driver.paints("lintel"),
        "test setup: the field takes typing"
    );
    held.start_background_task(
        Operation::BENCH_FIT,
        id,
        Box::new(move |_| Finished::Cancelled),
    )
    .expect("nothing else is running");
    let (mut view_only, other) = crate::annotations::edge::fixture::edged_state();
    view_only.put_annotation_on_bench(edge(other, 1)).unwrap();
    for state in [&held, &view_only] {
        let mut driver = Driver::new(state, SIZE);
        let out = type_label(&mut driver, state, "lintel");
        assert_eq!(any_set(&out), None);
        driver.frame(state, Vec::new());
        assert!(driver.paints("sill") && !driver.paints("lintel"));
    }
}

/// Text being typed stays in the label field while the line under the toolbar
/// goes away, as it does when a call over MCP adds the second vertex, and is
/// dropped when another item is focused, also one of the same label on
/// another node's bench.
#[test]
fn a_label_being_typed_belongs_to_its_item() {
    let (mut state, id) = editable_edged_state();
    let other = state.append_node(crate::scene::SceneNode::from_path(
        std::path::Path::new("other.sfmr"),
        crate::annotations::edge::fixture::editable_edged_reconstruction(),
    ));
    for annotation in [edge(id, 1), edge(other, 1)] {
        state.put_annotation_on_bench(annotation).unwrap();
    }
    state
        .set_bench_annotation_label(other, "edge #1", "eave")
        .unwrap();
    state.focus_bench_item(id, "edge #1").unwrap();
    let cut = EdgeStep::RemoveVertex { vertex: 0 };
    state.step_bench_edge(id, "edge #1", &cut).unwrap();
    let mut driver = Driver::new(&state, SIZE);
    assert!(driver.panel.refusal_line().is_some());
    type_label(&mut driver, &state, "lin");
    let add = EdgeStep::AddVertex {
        vertex: None,
        image: 4,
        pixel: [30.0, 40.0],
        tangent: Some([0.0, 1.0]),
        sides: None,
    };
    state.step_bench_edge(id, "edge #1", &add).unwrap();
    let mut out = vec![driver.frame(&state, Vec::new())];
    assert_eq!(driver.panel.refusal_line(), None);
    out.push(driver.frame(&state, vec![egui::Event::Text("tel".to_string())]));
    out.push(driver.frame(&state, Vec::new()));
    assert_eq!(any_set(&out), None);
    assert!(driver.paints("lintel"), "{:?}", driver.form.texts);

    state.focus_bench_item(other, "edge #1").unwrap();
    let mut out = vec![driver.frame(&state, Vec::new())];
    out.push(driver.frame(
        &state,
        vec![super::key(egui::Key::Enter, egui::Modifiers::NONE)],
    ));
    out.push(driver.frame(&state, Vec::new()));
    assert_eq!(any_set(&out), None);
    assert!(driver.paints("eave") && !driver.paints("lintel"));
}

/// The label field takes the width a measurement's header field has in a
/// panel with room for it. `layout::an_edge_fits_every_width` covers the
/// narrower panels.
#[test]
fn an_annotation_items_label_field_is_as_wide_as_a_header_field() {
    let (mut state, id) = editable_edged_state();
    state.put_annotation_on_bench(edge(id, 1)).unwrap();
    let driver = Driver::new(&state, SIZE);
    let field = driver.panel.annotation_label_rect().expect("the field");
    assert_eq!(field.width(), super::super::HEADER_FIELD_WIDTH);
}

/// *Discard* and *Rename* report the item, *Rename* with the label typed in
/// its field, and a task holding the node greys all three buttons.
#[test]
fn an_annotation_items_discard_and_rename_name_the_item() {
    use crate::background::{Finished, Operation};
    let (mut state, id) = editable_edged_state();
    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    let item = "edge #0".to_string();
    let mut driver = Driver::new(&state, SIZE);
    let discarded = driver.press_button(&state, "Discard");
    assert_eq!(discarded.discard, Some((id, item.clone())));
    assert_eq!(discarded.rename, None);

    let field = |driver: &Driver| driver.form.all(Role::TextInput, ANNOTATION_RENAME_NAME);
    assert!(field(&driver).is_empty());
    driver.press_button(&state, "Rename");
    driver.frame(&state, Vec::new());
    let at = field(&driver).first().expect("the field").rect.center();
    let primary = egui::PointerButton::Primary;
    driver.click_at(&state, at, primary, egui::Modifiers::NONE, 1);
    driver.frame(
        &state,
        vec![
            super::key(egui::Key::A, egui::Modifiers::COMMAND),
            egui::Event::Text("gutter".to_string()),
        ],
    );
    let set = driver.press_button(&state, "Set");
    assert_eq!(set.rename, Some((id, item, "gutter".to_string())));
    assert_eq!(set.discard, None);
    driver.frame(&state, Vec::new());
    assert!(field(&driver).is_empty(), "the field stayed open");

    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::Cancelled),
        )
        .expect("nothing else is running");
    driver.frame(&state, Vec::new());
    let busy = state.busy_refusal(id);
    assert!(busy.is_some());
    for (name, refusal) in driver.panel.toolbar() {
        assert_eq!(refusal, &busy, "{name}");
    }
}

/// A click on a vertex row reports the edge, its vertex and the click, a
/// double-click also reports the look through the vertex's image at its pixel,
/// a Ctrl double-click does not, a secondary click reports nothing, and the pointer over a row
/// hovers its image.
#[test]
fn a_vertex_rows_gestures_are_an_endpoint_blocks() {
    let (mut state, id) = editable_edged_state();
    state.select_annotation(edge(id, 1));
    let mut driver = Driver::new(&state, SIZE);
    let quiet = driver.frame(
        &state,
        vec![egui::Event::PointerMoved(Pos2::new(5.0, 690.0))],
    );
    assert_eq!(quiet.hovered_image, None);
    let at = driver.row(1).center();
    let vertex = Some((AnnotationRef::Edge(edge(id, 1)), 1));
    let place = Some((ImageRef::new(id, 2), [14.0, 20.0]));
    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);

    let plain = driver.click_at(&state, at, primary, none, 2);
    assert_eq!(plain[0].hovered_image, Some(ImageRef::new(id, 2)));
    assert_eq!(plain[0].select_vertex, None);
    assert_eq!(
        (plain[1].select_vertex, plain[1].click),
        (vertex, Click::Select)
    );
    assert_eq!(plain[1].look_through_vertex, None);
    assert_eq!(plain[2].select_vertex, vertex);
    assert_eq!(plain[2].look_through_vertex, place);

    let mut driver = Driver::new(&state, SIZE);
    let toggled = driver.click_at(&state, at, primary, egui::Modifiers::COMMAND, 2);
    assert_eq!(
        (toggled[2].select_vertex, toggled[2].click),
        (vertex, Click::Toggle)
    );
    assert_eq!(toggled[2].look_through_vertex, None);

    let mut driver = Driver::new(&state, SIZE);
    for response in driver.click_at(&state, at, egui::PointerButton::Secondary, none, 2) {
        assert_eq!(response.select_vertex, None);
        assert_eq!(response.look_through_vertex, None);
    }
    assert!(!egui::Popup::is_any_open(&driver.form.ctx));
}

/// A click on a row of the item reports the item's vertex, and so does a
/// double-click beside the look through the image; and the selected vertex's
/// row, and no other, is drawn with the selection's outline, of the item and
/// of a stored edge.
#[test]
fn an_items_vertex_row_selects_its_vertex_and_shows_the_selected_one() {
    let (mut state, id) = editable_edged_state();
    state.put_annotation_on_bench(edge(id, 1)).unwrap();
    let mut driver = Driver::new(&state, SIZE);
    let at = driver.row(1).center();
    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
    let asked = driver.click_at(&state, at, primary, none, 2);
    assert_eq!(asked[1].select_item_vertex, Some((id, 1)));
    assert_eq!(
        (asked[1].select_vertex, asked[1].click),
        (None, Click::Select)
    );
    assert_eq!(asked[2].select_item_vertex, Some((id, 1)));
    let vertex = Some((ImageRef::new(id, 2), [14.0, 20.0]));
    assert_eq!(asked[2].look_through_vertex, vertex);

    let outlined = |driver: &mut Driver, state: &AppState| {
        let stroke = driver
            .form
            .ctx
            .style_of(driver.form.ctx.theme())
            .visuals
            .selection
            .stroke;
        let panel = &mut driver.panel;
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, driver.form.size)),
            ..Default::default()
        };
        let mut output = driver.form.ctx.run_ui(input, |ui| {
            egui::CentralPanel::default().show(ui, |ui| panel.show(ui, state));
        });
        output.textures_delta.clear();
        let shapes: Vec<egui::Shape> = output.shapes.into_iter().map(|s| s.shape).collect();
        let outlines: Vec<egui::Rect> = shapes
            .iter()
            .filter_map(|s| match s {
                egui::Shape::Rect(r) if r.stroke == stroke => Some(r.rect),
                _ => None,
            })
            .collect();
        [0, 1].map(|row| outlines.contains(&driver.row(row)))
    };
    assert_eq!(outlined(&mut driver, &state), [false, false]);
    state.click_item_vertex(id, 1, Click::Select);
    assert_eq!(outlined(&mut driver, &state), [false, true]);

    state.select_annotation(edge(id, 0));
    assert_eq!(outlined(&mut driver, &state), [false, false]);
    state.click_vertex(edge(id, 0), 0, Click::Select);
    assert_eq!(outlined(&mut driver, &state), [true, false]);
}

/// A vertex in an image past the image set, as a value built by hand can
/// have, is drawn by its index and takes no gesture, while the vertex beside
/// it does.
#[test]
fn a_vertex_of_an_image_the_reconstruction_lacks_takes_no_gesture() {
    let (mut state, id) = state_storing(EdgeAnnotationRow {
        vertices: vec![vertex(1, 10.0), vertex(99, 11.0)],
        label: "lost".into(),
    });
    state.select_annotation(edge(id, 0));
    let mut driver = Driver::new(&state, SIZE);
    assert!(driver.paints("Vertex 1  image #99"));
    let mut double_click = |index| {
        let at = driver.row(index).center();
        let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
        driver.click_at(&state, at, primary, none, 2)
    };
    let held = double_click(0);
    assert!(held[0].hovered_image.is_some());
    assert!(held[2].look_through_vertex.is_some());
    for response in double_click(1) {
        assert_eq!(response.hovered_image, None);
        assert_eq!(response.select_vertex, None);
        assert_eq!(response.look_through_vertex, None);
    }

    // On the bench the same row is drawn, and *Commit* says which vertex it
    // refuses.
    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    driver.frame(&state, Vec::new());
    assert!(driver.paints("Vertex 1") && driver.paints("image #99"));
    assert!(driver.panel.toolbar()[0].1.is_some());
}

/// An open *Rename* field belongs to the item it was opened on: it stays
/// while that item is focused under the same name, and is closed once another
/// is focused, a measurement or an edge, on this bench or on another node's
/// with the same label.
#[test]
fn a_rename_field_closes_when_another_item_is_focused() {
    let (mut state, id) = measured_and_edged_state();
    let other = state.append_node(crate::scene::SceneNode::from_path(
        std::path::Path::new("other.sfmr"),
        crate::annotations::edge::fixture::editable_edged_reconstruction(),
    ));
    for index in [0, 1] {
        state
            .put_annotation_on_bench(DistanceRef::new(id, index))
            .unwrap();
    }
    for annotation in [edge(id, 0), edge(id, 1), edge(other, 0)] {
        state.put_annotation_on_bench(annotation).unwrap();
    }
    let open = |driver: &Driver| {
        [RENAME_NAME, ANNOTATION_RENAME_NAME]
            .iter()
            .map(|name| driver.form.all(Role::TextInput, name).len())
            .sum::<usize>()
    };
    for ((from_node, from), (to_node, to)) in [
        ((id, "distance #0"), (id, "distance #1")),
        ((id, "distance #0"), (id, "edge #0")),
        ((id, "edge #0"), (id, "distance #0")),
        ((id, "edge #0"), (id, "edge #1")),
        ((id, "edge #0"), (other, "edge #0")),
    ] {
        state.focus_bench_item(from_node, from).unwrap();
        let mut driver = Driver::new(&state, SIZE);
        assert_eq!(open(&driver), 0);
        driver.press_button(&state, "Rename");
        driver.frame(&state, Vec::new());
        driver.frame(&state, Vec::new());
        assert_eq!(open(&driver), 1, "{from} did not open its field");
        state.focus_bench_item(to_node, to).unwrap();
        driver.frame(&state, Vec::new());
        assert_eq!(open(&driver), 0, "{to} shows the field of {from}");
        state.focus_bench_item(from_node, from).unwrap();
        driver.frame(&state, Vec::new());
        assert_eq!(open(&driver), 0, "{from} kept its field over {to}");
    }

    // A step on the item and its commit leave the field open; a new name for
    // the item, given elsewhere, closes it.
    state.annotation_auto_commit = false;
    state.focus_bench_item(other, "edge #0").unwrap();
    let mut driver = Driver::new(&state, SIZE);
    driver.press_button(&state, "Rename");
    state
        .set_bench_annotation_label(other, "edge #0", "lintel")
        .unwrap();
    driver.frame(&state, Vec::new());
    assert!(driver.paints("lintel"));
    assert_eq!(open(&driver), 1, "a step closed the field");
    let committed = state.commit_bench_annotation(other, "edge #0").unwrap();
    assert!(committed.changed);
    driver.frame(&state, Vec::new());
    assert_eq!(open(&driver), 1, "the commit closed the field");
    state.rename_bench_item(other, "edge #0", "eave").unwrap();
    driver.frame(&state, Vec::new());
    assert_eq!(open(&driver), 0, "the field outlived the item's name");
}

/// A vertex row's text is shortened to the row where the panel is narrow, and
/// is drawn whole where it is wide.
#[test]
fn a_vertex_rows_text_is_shortened_to_the_row() {
    let (mut state, id) = editable_edged_state();
    state.select_annotation(edge(id, 0));
    let first_line = |width: f32| {
        let mut panel = AnnotationView::new();
        let input = egui::RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(width, 700.0))),
            ..Default::default()
        };
        let texts =
            crate::test_support::painted_text_rects(&egui::Context::default(), input, |ui| {
                egui::CentralPanel::default().show(ui, |ui| panel.show(ui, &state));
            });
        let (_, row) = panel.vertex_rows()[0];
        let text = texts
            .into_iter()
            .find(|text| text.text.starts_with("Vertex 0  "))
            .expect("the row's first line");
        (text.rect, row)
    };
    let (whole, row) = first_line(420.0);
    assert!(whole.right() <= row.right());
    let (shortened, row) = first_line(120.0);
    assert!(
        whole.width() > row.width(),
        "the text fits without shortening"
    );
    assert!(
        shortened.right() <= row.right(),
        "the text reaches {} in a row that ends at {}",
        shortened.right(),
        row.right()
    );
}

/// The empty state's two lists scroll together: an edge listed below the
/// panel's bottom edge comes into view with the wheel, and its link selects it.
#[test]
fn the_empty_states_lists_scroll_to_the_last_edge() {
    let mut recon = crate::annotations::distance::fixture::measured_reconstruction(Some("m"));
    let rows = vec![crate::annotations::edge::fixture::edges_in_three_images().remove(0); 60];
    recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&rows));
    let mut state = AppState::new();
    let id = state.append_node(crate::scene::SceneNode::from_path(
        std::path::Path::new("many.sfmr"),
        recon,
    ));
    let mut driver = Driver::new(&state, SIZE);
    let last = |driver: &Driver| *driver.panel.annotation_link_rects().last().expect("a link");
    assert!(last(&driver).top() > SIZE.y, "the lists fit the panel");
    let over = driver.panel.link_rects()[0].center();
    driver.frame(&state, vec![egui::Event::PointerMoved(over)]);
    driver.frame(&state, vec![wheel_down()]);
    for _ in 0..60 {
        driver.frame(&state, Vec::new());
    }
    assert!(last(&driver).bottom() <= SIZE.y, "{:?}", last(&driver));
    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
    let clicked = driver.click_at(&state, last(&driver).center(), primary, none, 1);
    assert_eq!(clicked[1].select_annotation, Some(edge(id, 59).into()));
}

/// The own label takes one line whatever it holds: a line break is drawn as
/// a space, a long label is shortened to the panel, and an empty or blank
/// one reads as no label. The rows start at one height for all of them.
#[test]
fn any_label_takes_one_line_of_the_header() {
    let top = |label: &str| {
        let row = EdgeAnnotationRow {
            label: label.into(),
            ..edges().remove(0)
        };
        let (mut state, id) = state_storing(row);
        state.select_annotation(edge(id, 0));
        let driver = Driver::new(&state, SIZE);
        let shown = |t: &&String| t.starts_with("Label: ") || *t == "No label";
        let line = driver
            .form
            .texts
            .iter()
            .find(shown)
            .expect("a line")
            .clone();
        (driver.row(0).top(), line)
    };
    let (plain, line) = top("ridge");
    assert_eq!(line, "Label: ridge");
    let long = "ridge of the roof ".repeat(200);
    for (label, expected) in [
        ("", "No label"),
        (" \n ", "No label"),
        ("ridge\nof the roof", "Label: ridge of the roof"),
        (&long, "Label: ridge of the roof ridge"),
    ] {
        let (row_top, line) = top(label);
        assert!(line.starts_with(expected), "{line:?} for {label:?}");
        assert_eq!(row_top, plain, "{expected:?}");
    }
}

/// An edge of many vertices draws the rows the panel shows and no others,
/// and scrolls to its last, which takes a click as any row does.
#[test]
fn a_long_edge_draws_only_the_rows_in_view_and_scrolls_to_the_last() {
    const COUNT: usize = 600;
    let (mut state, id) = state_storing(EdgeAnnotationRow {
        vertices: (0..COUNT)
            .map(|k| vertex((k % 8) as u32, 10.0 + k as f32 / 10.0))
            .collect(),
        label: "gutter".into(),
    });
    state.select_annotation(edge(id, 0));
    let mut driver = Driver::new(&state, SIZE);
    assert!(driver.paints("600 vertices in 8 images"));
    let drawn = |driver: &Driver| -> Vec<usize> {
        driver.panel.vertex_rows().iter().map(|(k, _)| *k).collect()
    };
    let first = drawn(&driver);
    assert_eq!(first[0], 0);
    assert!((2..8).contains(&first.len()), "{first:?}");

    let over = driver.row(0).center();
    driver.frame(&state, vec![egui::Event::PointerMoved(over)]);
    driver.frame(&state, vec![wheel_down()]);
    for _ in 0..60 {
        driver.frame(&state, Vec::new());
    }
    let last = drawn(&driver);
    assert_eq!(last.last(), Some(&(COUNT - 1)));
    assert!(last.len() < 8 && last[0] + last.len() == COUNT, "{last:?}");
    let at = driver.row(COUNT - 1).center();
    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
    let clicked = driver.click_at(&state, at, primary, none, 1);
    assert_eq!(
        clicked[1].select_vertex,
        Some((edge(id, 0).into(), COUNT - 1))
    );
}

/// The *Edit* box is ticked for a focused annotation item, asks for the put
/// with a stored edge selected, and is greyed by a task only where the tick
/// would put the edge on the bench.
#[test]
fn the_edit_box_covers_an_annotation() {
    use crate::background::{Finished, Operation};
    let (mut state, id) = editable_edged_state();
    let boxed = |driver: &Driver| driver.form.the(Role::CheckBox, EDIT_LABEL);
    let mut driver = Driver::new(&state, SIZE);
    assert!(!boxed(&driver).enabled, "nothing to edit, and not greyed");
    state.select_annotation(edge(id, 1));
    driver.frame(&state, Vec::new());
    assert!(boxed(&driver).enabled);
    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
    let at = boxed(&driver).rect.left_center() + egui::vec2(6.0, 0.0);
    let hint = "Put the selected edge on the bench and edit it";
    assert!(!driver.form.paints(hint));
    driver.frame(&state, vec![egui::Event::PointerMoved(at)]);
    driver.frame(&state, Vec::new());
    assert!(driver.form.paints(hint), "{:?}", driver.form.texts);
    let ticked = driver.click_at(&state, at, primary, none, 1);
    assert_eq!(ticked[0].set_edit, None);
    assert_eq!(ticked[1].set_edit, Some((id, true)));

    state.put_annotation_on_bench(edge(id, 1)).unwrap();
    let cleared = driver.click_at(&state, at, primary, none, 1);
    assert_eq!(cleared[1].set_edit, Some((id, false)));
    state.unfocus_bench_item();
    state.select_annotation(edge(id, 0));
    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::Cancelled),
        )
        .expect("nothing else is running");
    driver.frame(&state, Vec::new());
    assert!(!boxed(&driver).enabled);
    state.select_annotation(edge(id, 1));
    driver.frame(&state, Vec::new());
    assert!(boxed(&driver).enabled);
}

/// The steps on the item `edge #0` that `responses` ask for.
fn steps(id: ReconId, responses: &[AnnotationViewResponse]) -> Vec<EdgeStep> {
    let asked = responses.iter().filter_map(|r| r.edit_edge.clone());
    asked
        .map(|(node, label, step)| {
            assert_eq!((node, label.as_str()), (id, "edge #0"));
            step
        })
        .collect()
}

/// An item's vertex is set by the controls of its own row, whichever vertex is
/// selected: a coordinate typed is one step that moves it in its image, text that
/// is no number is refused in a sentence that names the vertex, and another image
/// picked in the drop-down is one step that puts it there. None of them selects
/// the row's vertex.
#[test]
fn a_vertex_rows_fields_ask_for_steps_on_that_vertex() {
    let (mut state, id) = editable_edged_state();
    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    state.click_item_vertex(id, 0, Click::Select);
    let mut driver = Driver::new(&state, TALL);
    let fields = |driver: &Driver, index| {
        let fields = driver.panel.edge_field_rects(index);
        fields.expect("the row's fields")
    };
    let enter = || vec![key(egui::Key::Enter, egui::Modifiers::NONE)];

    let y = fields(&driver, 1).pixel[1].center();
    let mut typed = driver.type_at(&state, y, "31.5");
    assert_eq!(steps(id, &typed), [], "typing alone made a step");
    typed.push(driver.frame(&state, enter()));
    let moved = EdgeStep::MoveVertex {
        vertex: 1,
        image: 1,
        pixel: [11.0, 31.5],
        tangent: None,
    };
    assert_eq!(steps(id, &typed), [moved]);

    let mut typed = driver.type_at(&state, y, "abc");
    typed.push(driver.frame(&state, enter()));
    assert_eq!(steps(id, &typed), []);
    let refused: Vec<_> = typed
        .iter()
        .filter_map(|r| r.move_refused.clone())
        .collect();
    assert_eq!(
        refused,
        ["Cannot move vertex 1 of edge #0: \"abc\" is not a number."]
    );

    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
    let mut asked = typed;
    for image in [1, 5] {
        let at = fields(&driver, 1).image.center();
        asked.extend(driver.click_at(&state, at, primary, none, 1));
        driver.frame(&state, Vec::new());
        let choices = fields(&driver, 1).choices;
        assert_eq!(choices.len(), 8);
        let at = choices[image].0.center();
        asked.extend(driver.click_at(&state, at, primary, none, 1));
    }
    let put = EdgeStep::SetVertexImage {
        vertex: 1,
        image: 5,
    };
    assert_eq!(steps(id, &asked), [put], "picking its own image is no step");
    assert!(asked.iter().all(|r| r.select_item_vertex.is_none()));
    assert_eq!(state.selected_item_vertex(id), Some(0));
}

/// Each row of an item has its vertex's two side toggles, which set that vertex's
/// flags, selected or not, and say in their hover text what they show. The only
/// flag set is greyed with a text that says how to clear it. A task holding the
/// node greys every control of the row with its own sentence.
#[test]
fn a_vertex_rows_side_toggles_set_that_vertexs_flags() {
    use crate::background::{Finished, Operation};
    let (mut state, id) = editable_edged_state();
    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    state.click_item_vertex(id, 0, Click::Select);
    let mut driver = Driver::new(&state, TALL);
    let toggle = |driver: &Driver, index: usize, side: &str| {
        let name = format!("vertex {index} surface on {side}");
        let toggle = driver.form.the(Role::CheckBox, &name);
        (
            toggle.rect.left_center() + egui::vec2(6.0, 0.0),
            toggle.enabled,
        )
    };
    // In a panel of its own, since egui shows no tooltip after a click until the
    // pointer has left the widget.
    let shown = |state: &AppState, at: Pos2| {
        let mut driver = Driver::new(state, TALL);
        driver.frame(state, vec![egui::Event::PointerMoved(at)]);
        driver.frame(state, Vec::new());
        driver.frame(state, Vec::new());
        driver.form.texts
    };
    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
    // `ridge`: the left alone at vertices 0 and 1, both at vertex 2.
    for (index, enabled) in [(0, [false, true]), (1, [false, true]), (2, [true, true])] {
        let drawn = ["left", "right"].map(|side| toggle(&driver, index, side).1);
        assert_eq!(drawn, enabled, "vertex {index}");
    }
    let (at, _) = toggle(&driver, 1, "left");
    let why = "A vertex needs a surface on at least one side, and vertex 1 has one on the left \
               alone. To clear it, tick Surface on right first.";
    let texts = shown(&state, at);
    assert!(texts.iter().any(|t| t == why), "{texts:?}");
    assert_eq!(
        steps(id, &driver.click_at(&state, at, primary, none, 1)),
        []
    );

    let sides = |left, right| EdgeSides { left, right };
    for (index, side, want) in [
        (1, "right", sides(true, true)),
        (1, "left", sides(false, true)),
        (2, "right", sides(true, false)),
    ] {
        let (at, _) = toggle(&driver, index, side);
        let texts = shown(&state, at);
        let hover = format!(
            "Whether there is a surface on the {side} of edge #0 at vertex {index}, seen along \
             its arrow."
        );
        assert!(texts.contains(&hover), "{texts:?}");
        let asked = steps(id, &driver.click_at(&state, at, primary, none, 1));
        let step = EdgeStep::SetVertexSides {
            vertex: index,
            sides: want,
        };
        assert_eq!(asked, std::slice::from_ref(&step));
        state.edit_edge(id, "edge #0", &step);
        driver.frame(&state, Vec::new());
    }
    assert!(!toggle(&driver, 1, "right").1 && !toggle(&driver, 2, "left").1);

    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::Cancelled),
        )
        .expect("nothing else is running");
    driver.frame(&state, Vec::new());
    let (at, enabled) = toggle(&driver, 1, "left");
    assert!(!enabled);
    let busy = state.busy_refusal(id).expect("a task");
    let texts = shown(&state, at);
    assert!(texts.contains(&busy), "{texts:?}");
    for (role, name) in [
        (Role::ComboBox, "vertex 1 image"),
        (Role::TextInput, "vertex 1 pixel x"),
        (Role::TextInput, "vertex 1 pixel y"),
    ] {
        assert!(!driver.form.the(role, name).enabled, "{name}");
    }
}

/// A stored edge's rows have no controls.
#[test]
fn a_stored_edges_rows_are_read_only() {
    let (mut state, id) = editable_edged_state();
    state.select_annotation(edge(id, 0));
    let mut driver = Driver::new(&state, TALL);
    let controls = |driver: &Driver| {
        let named = |w: &&crate::test_support::NamedWidget| w.name.starts_with("vertex 1 ");
        driver.form.widgets.iter().filter(named).count()
    };
    assert_eq!(controls(&driver), 0);
    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    driver.frame(&state, Vec::new());
    assert_eq!(controls(&driver), 5);
}

/// What is typed in a row's field stays there while the row is scrolled out of
/// the panel, and is committed when the field loses the focus.
#[test]
fn a_field_being_typed_in_is_kept_out_of_view() {
    let (mut state, id) = state_storing(EdgeAnnotationRow {
        vertices: (0..40).map(|k| vertex(k % 8, 10.0 + k as f32)).collect(),
        label: "gutter".into(),
    });
    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    let mut driver = Driver::new(&state, SIZE);
    let x = driver.panel.edge_field_rects(0).expect("the fields").pixel[0];
    let mut asked = driver.type_at(&state, x.center(), "77");
    asked.push(driver.frame(&state, vec![wheel_down()]));
    for _ in 0..60 {
        asked.push(driver.frame(&state, Vec::new()));
    }
    let first = driver.panel.vertex_rows()[0].0;
    assert!(first > 30, "row {first} is the first in view");
    assert_eq!(steps(id, &asked), []);
    let enter = vec![key(egui::Key::Enter, egui::Modifiers::NONE)];
    let entered = driver.frame(&state, enter);
    let moved = EdgeStep::MoveVertex {
        vertex: 0,
        image: 0,
        pixel: [77.0, 20.0],
        tangent: None,
    };
    assert_eq!(steps(id, &[entered]), [moved]);
    // With nothing typed the row is no longer laid out.
    driver.frame(&state, Vec::new());
    driver.frame(&state, Vec::new());
    assert!(driver.panel.edge_field_rects(0).is_none());
}

/// Text typed in a row's field stays there through a step on another vertex, and is
/// dropped where a step gives the row another vertex, which Enter then leaves as it
/// is.
#[test]
fn text_typed_for_a_vertex_does_not_move_another() {
    let (mut state, id) = editable_edged_state();
    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    let sides = EdgeStep::SetVertexSides {
        vertex: 0,
        sides: EdgeSides::BOTH,
    };
    for (step, moves) in [(sides, true), (EdgeStep::RemoveVertex { vertex: 0 }, false)] {
        let mut driver = Driver::new(&state, TALL);
        let x = driver.panel.edge_field_rects(1).expect("the fields").pixel[0];
        driver.type_at(&state, x.center(), "77");
        state.edit_edge(id, "edge #0", &step);
        let mut asked = vec![driver.frame(&state, Vec::new())];
        let enter = vec![key(egui::Key::Enter, egui::Modifiers::NONE)];
        asked.push(driver.frame(&state, enter));
        let asked = steps(id, &asked);
        assert_eq!(asked.len(), usize::from(moves), "{step:?}: {asked:?}");
    }
}

/// Text typed in a row's x field is dropped also where the vertex that takes the row
/// is in the same image at the same x. A step on the row's own vertex that leaves its
/// x, such as the y field's or a turn of its arrow, and one on a vertex after it keep
/// the text.
#[test]
fn text_typed_for_a_vertex_does_not_move_another_at_the_same_x() {
    let upright = |y: f32, tangent_xy: [f32; 2]| EdgeVertex {
        xy: [40.0, y],
        tangent_xy,
        ..vertex(0, 40.0)
    };
    let y_moved = EdgeStep::MoveVertex {
        vertex: 1,
        image: 0,
        pixel: [40.0, 25.0],
        tangent: None,
    };
    let turned = EdgeStep::SetVertexTangent {
        vertex: 1,
        tangent: [0.6, 0.8],
    };
    for (step, moves) in [
        (EdgeStep::RemoveVertex { vertex: 0 }, false),
        (EdgeStep::Reverse, false),
        (EdgeStep::RemoveVertex { vertex: 3 }, true),
        (y_moved, true),
        (turned, true),
    ] {
        let (mut state, id) = state_storing(EdgeAnnotationRow {
            vertices: [10.0, 20.0, 30.0, 45.0]
                .map(|y| upright(y, [0.0, 1.0]))
                .into(),
            label: "post".into(),
        });
        state.put_annotation_on_bench(edge(id, 0)).unwrap();
        let mut driver = Driver::new(&state, egui::vec2(420.0, 2000.0));
        let x = driver.panel.edge_field_rects(1).expect("the fields").pixel[0];
        driver.type_at(&state, x.center(), "77");
        state.step_bench_edge(id, "edge #0", &step).unwrap();
        let mut asked = vec![driver.frame(&state, Vec::new())];
        let enter = vec![key(egui::Key::Enter, egui::Modifiers::NONE)];
        asked.push(driver.frame(&state, enter));
        let asked = steps(id, &asked);
        assert_eq!(asked.len(), usize::from(moves), "{step:?}: {asked:?}");
    }
}

/// Choose *Sides to All Vertices* in the menu a right-click at `at` opens, and
/// give the steps every response asks for.
fn sides_to_all(driver: &mut Driver, state: &AppState, id: ReconId, at: Pos2) -> Vec<EdgeStep> {
    let (primary, secondary) = (egui::PointerButton::Primary, egui::PointerButton::Secondary);
    let none = egui::Modifiers::NONE;
    let mut asked = driver.click_at(state, at, secondary, none, 1);
    driver.frame(state, Vec::new());
    let entry = driver.form.the(Role::Button, "Sides to All Vertices");
    asked.extend(driver.click_at(state, entry.rect.center(), primary, none, 1));
    assert!(asked.iter().all(|r| r.select_item_vertex.is_none()), "G3");
    steps(id, &asked)
}

/// The menu of an item's row, on its text and on its crop, has *Sides to All
/// Vertices*, which asks for that row's sides on every vertex, whichever vertex is
/// selected, and selects nothing. The entry is greyed while a task holds the node,
/// and a stored edge's row has no menu.
#[test]
fn a_rows_menu_gives_its_sides_to_every_vertex() {
    use crate::background::{Finished, Operation};
    let (mut state, id) = editable_edged_state();
    state.select_annotation(edge(id, 0));
    let mut driver = Driver::new(&state, TALL);
    let (secondary, none) = (egui::PointerButton::Secondary, egui::Modifiers::NONE);
    let at = driver.first_line(2);
    driver.click_at(&state, at, secondary, none, 1);
    driver.frame(&state, Vec::new());
    assert!(driver
        .form
        .all(Role::Button, "Sides to All Vertices")
        .is_empty());

    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    state.click_item_vertex(id, 0, Click::Select);
    // `ridge`: the left alone at vertex 1, both at vertex 2.
    for (index, right) in [(1, false), (2, true)] {
        let mut driver = Driver::new(&state, TALL);
        let text = driver.first_line(index);
        let crop = driver.row(index).center();
        let want = EdgeStep::SetSides(EdgeSides { left: true, right });
        for at in [text, crop] {
            let asked = sides_to_all(&mut driver, &state, id, at);
            assert_eq!(
                asked,
                std::slice::from_ref(&want),
                "vertex {index} at {at:?}"
            );
        }
    }

    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::Cancelled),
        )
        .expect("nothing else is running");
    let mut driver = Driver::new(&state, TALL);
    let at = driver.first_line(2);
    assert_eq!(sides_to_all(&mut driver, &state, id, at), []);
    assert!(!driver
        .form
        .all(Role::Button, "Sides to All Vertices")
        .iter()
        .any(|b| b.enabled));
}

/// *Sides to All Vertices* is a button on the row of the selected vertex alone, which
/// asks for that vertex's sides on every vertex and changes no row's height. It is
/// greyed where every vertex has them, as the menu's entry is, and by a task, each
/// with its own sentence.
#[test]
fn the_selected_vertexs_row_has_a_button_for_every_vertexs_sides() {
    use crate::background::{Finished, Operation};
    let (mut state, id) = editable_edged_state();
    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    let named = |index: usize| format!("vertex {index} sides to all vertices");
    let drawn = |driver: &Driver| {
        let of = |index: &usize| !driver.form.all(Role::Button, &named(*index)).is_empty();
        (0..3).filter(of).collect::<Vec<_>>()
    };
    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
    // Where the button is beside the checkboxes, and where it is under them.
    for width in [420.0, 300.0] {
        let size = egui::vec2(width, 1500.0);
        state.deselect_vertex();
        let driver = Driver::new(&state, size);
        assert_eq!(drawn(&driver), Vec::<usize>::new());
        let rows = driver.panel.vertex_rows().to_vec();
        // `ridge`: the left alone at vertex 1, both at vertex 2.
        for (index, right) in [(1, false), (2, true)] {
            state.click_item_vertex(id, index, Click::Select);
            let mut driver = Driver::new(&state, size);
            assert_eq!(drawn(&driver), [index]);
            assert_eq!(driver.panel.vertex_rows(), rows, "at {width}");
            let line = |role, name: &str| driver.form.the(role, name).rect.center().y;
            let button = line(Role::Button, &named(index));
            let checkbox = line(Role::CheckBox, &format!("vertex {index} surface on right"));
            assert_eq!((button - checkbox).abs() < 2.0, width > 400.0, "{width}");
            assert!(button > checkbox - 2.0);
            let asked = driver.press_button(&state, &named(index));
            assert!(asked.select_item_vertex.is_none());
            let want = EdgeStep::SetSides(EdgeSides { left: true, right });
            assert_eq!(steps(id, &[asked]), [want]);
        }
    }

    let hover = |state: &AppState| {
        let mut driver = Driver::new(state, TALL);
        let button = driver.form.the(Role::Button, &named(1));
        let over = egui::Event::PointerMoved(button.rect.center());
        driver.frame(state, vec![over]);
        driver.frame(state, Vec::new());
        driver.frame(state, Vec::new());
        (button.enabled, driver.form.texts)
    };
    state.click_item_vertex(id, 1, Click::Select);
    let (enabled, texts) = hover(&state);
    let does = "Give every vertex of edge #0 the sides vertex 1 has.".to_string();
    assert!(enabled && texts.contains(&does), "{texts:?}");

    let left = EdgeSides {
        left: true,
        right: false,
    };
    state.edit_edge(id, "edge #0", &EdgeStep::SetSides(left));
    let why = "Every vertex of edge #0 has the sides vertex 1 has already.".to_string();
    let (enabled, texts) = hover(&state);
    assert!(!enabled && texts.contains(&why), "{texts:?}");
    let mut driver = Driver::new(&state, TALL);
    let at = driver.first_line(2);
    assert_eq!(sides_to_all(&mut driver, &state, id, at), [], "the menu's");
    let button = driver.form.the(Role::Button, &named(1)).rect.center();
    let asked = driver.click_at(&state, button, primary, none, 1);
    assert_eq!(steps(id, &asked), []);

    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::Cancelled),
        )
        .expect("nothing else is running");
    let busy = state.busy_refusal(id).expect("a task");
    let (enabled, texts) = hover(&state);
    assert!(!enabled && texts.contains(&busy), "{texts:?}");
}

/// A double-click on a row, where its first click selects the vertex and so puts
/// *Sides to All Vertices* under the pointer, looks through the vertex's image as
/// elsewhere on the row, and gives no vertex another's sides.
#[test]
fn a_double_click_on_a_row_does_not_press_the_button_it_brings() {
    let (mut state, id) = editable_edged_state();
    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    state.click_item_vertex(id, 1, Click::Select);
    let driver = Driver::new(&state, TALL);
    let button = driver
        .form
        .the(Role::Button, "vertex 1 sides to all vertices");
    let at = button.rect.center();
    state.deselect_vertex();
    let mut driver = Driver::new(&state, TALL);
    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
    let mut asked = driver.click_at(&state, at, primary, none, 1);
    assert_eq!(asked[1].select_item_vertex, Some((id, 1)));
    state.click_item_vertex(id, 1, Click::Select);
    asked.extend(driver.click_at(&state, at, primary, none, 1));
    assert_eq!(steps(id, &asked), []);
    let last = asked.last().expect("the second release");
    assert_eq!(last.select_item_vertex, Some((id, 1)));
    let (image, _) = last.look_through_vertex.expect("a double-click");
    assert_eq!(image.recon, id);
}

/// A double-click on *Sides to All Vertices* itself is one step. Its first click greys
/// the button, and the second does not reach the row, which would look through the
/// vertex's image. A double-click on the row that selects another vertex then does.
#[test]
fn a_double_click_on_sides_to_all_vertices_looks_through_nothing() {
    let (mut state, id) = editable_edged_state();
    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    let mut driver = Driver::new(&state, TALL);
    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
    let looks =
        |asked: &[AnnotationViewResponse]| asked.iter().any(|r| r.look_through_vertex.is_some());
    let mut places = Vec::new();
    for index in [2, 1] {
        state.click_item_vertex(id, index, Click::Select);
        driver.frame(&state, Vec::new());
        let named = format!("vertex {index} sides to all vertices");
        places.push(driver.form.the(Role::Button, &named).rect.center());
    }
    let mut asked = driver.click_at(&state, places[1], primary, none, 1);
    for step in steps(id, &asked) {
        state.edit_edge(id, "edge #0", &step);
    }
    asked.extend(driver.click_at(&state, places[1], primary, none, 1));
    assert_eq!(steps(id, &asked).len(), 1);
    assert!(!looks(&asked));

    // Longer than a double-click takes, or the next one would count as three clicks.
    for _ in 0..30 {
        driver.frame(&state, Vec::new());
    }
    let first = driver.click_at(&state, places[0], primary, none, 1);
    assert_eq!(first[1].select_item_vertex, Some((id, 2)));
    state.click_item_vertex(id, 2, Click::Select);
    assert!(looks(&driver.click_at(&state, places[0], primary, none, 1)));
}

/// *Add vertices* is in the panel where an edge can be drawn: with nothing
/// selected, where a click on it starts a new edge, and with an edge item focused.
/// A selected stored edge and a measurement item have none. While a new edge has no
/// vertex the panel shows that, with the *Edit* box ticked, also with a stored edge
/// selected, and clearing the box ends it. It is greyed by a task, unless it is on.
#[test]
fn add_vertices_is_in_the_panel_where_an_edge_can_be_drawn() {
    use crate::background::{Finished, Operation};
    let (mut state, id) = editable_edged_state();
    let toggle = |driver: &Driver| driver.form.all(Role::CheckBox, "Add vertices");
    let on = |driver: &mut Driver, state: &AppState, name: &str| {
        let at = driver.form.the(Role::CheckBox, name).rect.left_center() + egui::vec2(6.0, 0.0);
        let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
        let asked = driver.click_at(state, at, primary, none, 1);
        assert!(asked.iter().all(|r| r.set_edit.is_none()));
        driver.panel.take_add_vertices()
    };
    let mut driver = Driver::new(&state, SIZE);
    assert!(!driver.paints("Next vertex:"));
    assert_eq!(on(&mut driver, &state, "Add vertices"), Some((id, true)));
    assert_eq!(driver.panel.take_add_vertices(), None, "taken once");

    for selected in [false, true] {
        if selected {
            state.select_annotation(edge(id, 1));
            driver.frame(&state, Vec::new());
            assert!(toggle(&driver).is_empty(), "a stored edge");
        }
        state.new_edge_here(ImageRef::new(id, 0), [40.0, 30.0]);
        driver.frame(&state, Vec::new());
        for text in ["New edge", "Next vertex:"] {
            assert!(driver.paints(text), "{text:?} in {:?}", driver.form.texts);
        }
        assert!(!driver.paints("No annotation selected") && !driver.paints("Label: sill"));
        assert_eq!(on(&mut driver, &state, "Add vertices"), Some((id, false)));
        assert_eq!(on(&mut driver, &state, EDIT_LABEL), Some((id, false)));
        state.set_adding_vertices(id, false);
    }

    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    driver.frame(&state, Vec::new());
    assert_eq!(on(&mut driver, &state, "Add vertices"), Some((id, true)));
    let busy = |state: &mut AppState| {
        state
            .start_background_task(
                Operation::BENCH_FIT,
                id,
                Box::new(move |_| Finished::Cancelled),
            )
            .expect("nothing else is running");
    };
    let (mut adding, other) = editable_edged_state();
    adding.put_annotation_on_bench(edge(other, 0)).unwrap();
    adding.set_adding_vertices(other, true);
    busy(&mut state);
    driver.frame(&state, Vec::new());
    assert!(!toggle(&driver)[0].enabled);
    let busy = adding.start_background_task(
        Operation::BENCH_FIT,
        other,
        Box::new(move |_| Finished::Cancelled),
    );
    busy.expect("nothing else is running");
    let driver = Driver::new(&adding, SIZE);
    assert!(toggle(&driver)[0].enabled, "cannot be turned off");
    let next = driver
        .form
        .the(Role::CheckBox, "next vertex surface on left");
    assert!(!next.enabled);

    let (mut state, id) = crate::annotations::distance::fixture::measured_state(Some("m"));
    let measurement = crate::annotations::DistanceRef::new(id, 0);
    state.put_annotation_on_bench(measurement).unwrap();
    assert!(
        toggle(&Driver::new(&state, SIZE)).is_empty(),
        "a measurement"
    );
}

/// While vertices are added the panel has the side flags of the next vertex: both
/// for a new edge, and the last vertex's for an edge, whichever vertex is selected.
/// A click on one asks for the next vertex's flags and for no step, and the rows'
/// toggles stay their own vertices'.
#[test]
fn while_adding_the_panel_sets_the_next_vertexs_sides() {
    let (mut state, id) = editable_edged_state();
    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
    let place = |driver: &Driver, side: &str| {
        let name = format!("next vertex surface on {side}");
        driver.form.the(Role::CheckBox, &name).rect.left_center() + egui::vec2(6.0, 0.0)
    };
    let sides = |left, right| EdgeSides { left, right };
    let click = |driver: &mut Driver, state: &AppState, side: &str| {
        let at = place(driver, side);
        let asked = driver.click_at(state, at, primary, none, 1);
        assert!(asked.iter().all(|r| r.edit_edge.is_none()));
        asked.iter().find_map(|r| r.next_vertex_sides)
    };
    state.new_edge_here(ImageRef::new(id, 0), [40.0, 30.0]);
    let mut driver = Driver::new(&state, SIZE);
    assert_eq!(click(&mut driver, &state, "left"), Some(sides(false, true)));

    // `ridge`: the left alone at vertex 0, both at its last.
    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    state.click_item_vertex(id, 0, Click::Select);
    state.set_adding_vertices(id, true);
    let mut driver = Driver::new(&state, TALL);
    let at = place(&driver, "right");
    driver.frame(&state, vec![egui::Event::PointerMoved(at)]);
    driver.frame(&state, Vec::new());
    let hover = "Whether there is a surface on the right of edge #0 at the next vertex to be \
                 added, vertex 3, seen along its arrow.";
    assert!(driver.paints(hover), "{:?}", driver.form.texts);
    assert_eq!(
        click(&mut driver, &state, "right"),
        Some(sides(true, false))
    );
    state.set_next_vertex_sides(sides(true, false));
    driver.frame(&state, Vec::new());
    assert_eq!(click(&mut driver, &state, "left"), None, "the only one set");
    assert_eq!(click(&mut driver, &state, "right"), Some(sides(true, true)));
    let own = |name: &str| driver.form.the(Role::CheckBox, name).enabled;
    assert!(!own("vertex 0 surface on left") && own("vertex 2 surface on left"));
}

/// The first edge of `cliff_state` on the bench, read from the same point in image
/// 1, with vertex 3 selected.
fn cliff_on_bench() -> (AppState, ReconId) {
    let (mut state, id) = crate::annotations::edge::fixture::cliff_state();
    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    state.click_item_vertex(id, 3, Click::Select);
    (state, id)
}

/// The vertex as core's `edge_vertex_views` has it in the first photograph it
/// offers for vertex `index` of the focused edge.
fn first_view(state: &AppState, id: ReconId, index: usize) -> EdgeVertex {
    use sfmtool_core::reconstruction::measurement_endpoint::{
        edge_vertex_views, MeasurementEndpointOptions,
    };
    let held = state
        .bench_edge(id, "edge #0")
        .unwrap()
        .as_edge()
        .unwrap()
        .vertices[index];
    let edited = state.node(id).unwrap().edited();
    let options = MeasurementEndpointOptions::default();
    let views = edge_vertex_views(edited, &EdgeVertex::from(&held), &options).unwrap();
    views[0].moved.expect("a direction")
}

/// *Switch image…* on a vertex's block opens the endpoint's popup with the
/// photographs that show the vertex's place, from the button and from the menu. A
/// click on a row asks for one step that puts that vertex there with its pixel, its
/// direction and its flags, and closes the popup; a click outside asks for none.
#[test]
fn a_vertexs_switch_popup_moves_it_to_the_photograph_clicked() {
    let (state, id) = cliff_on_bench();
    let (primary, secondary) = (egui::PointerButton::Primary, egui::PointerButton::Secondary);
    let none = egui::Modifiers::NONE;
    let want = first_view(&state, id, 0);
    assert_eq!(want.image, 1);
    for from_menu in [false, true] {
        for click_row in [true, false] {
            let mut driver = Driver::new(&state, TALL);
            if from_menu {
                let at = driver.first_line(0);
                driver.click_at(&state, at, secondary, none, 1);
                driver.frame(&state, Vec::new());
                let entry = driver.form.the(Role::Button, SWITCH_ENTRY).rect.center();
                driver.click_at(&state, entry, primary, none, 1);
            } else {
                let button = driver.form.all(Role::Button, SWITCH_LABEL)[0].rect.center();
                driver.click_at(&state, button, primary, none, 1);
            }
            driver.frame(&state, Vec::new());
            driver.frame(&state, Vec::new());
            for text in [
                "Switch vertex 0 to another image",
                "Each row is the same place, past the patch's border, seen in another \
                 photograph. Click one to move the vertex there.",
            ] {
                assert!(driver.paints(text), "{:?}", driver.form.texts);
            }
            let rows = driver.panel.offer_rows().to_vec();
            assert!(!rows.is_empty());
            assert_eq!(rows[0].1, want.image);
            let heading = driver
                .form
                .texts
                .iter()
                .any(|t| t.starts_with("Point ") && t.ends_with("the point the vertex reads"));
            assert!(heading, "{:?}", driver.form.texts);
            let at = if click_row {
                rows[0].0.center()
            } else {
                egui::pos2(TALL.x - 3.0, TALL.y - 3.0)
            };
            let asked = driver.click_at(&state, at, primary, none, 1);
            let want = EdgeStep::SwitchVertex {
                vertex: 0,
                to: want,
            };
            let want = if click_row { vec![want] } else { Vec::new() };
            assert_eq!(steps(id, &asked), want, "menu {from_menu}, row {click_row}");
            driver.frame(&state, Vec::new());
            assert!(
                driver.panel.offer_rows().is_empty(),
                "the popup stayed open"
            );
        }
    }
}

/// A step made while the popup is open, as over MCP, gives it the photographs of the
/// place the vertex is at now, and an undo those it had.
#[test]
fn an_open_switch_popup_follows_the_vertex() {
    let (mut state, id) = cliff_on_bench();
    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
    let mut driver = Driver::new(&state, TALL);
    let button = driver.form.all(Role::Button, SWITCH_LABEL)[0].rect.center();
    driver.click_at(&state, button, primary, none, 1);
    let offered = |driver: &mut Driver, state: &AppState| {
        driver.frame(state, Vec::new());
        driver.frame(state, Vec::new());
        driver.panel.offer_rows()[0].1
    };
    assert_eq!(offered(&mut driver, &state), 1);
    let to = first_view(&state, id, 0);
    state.edit_edge(id, "edge #0", &EdgeStep::SwitchVertex { vertex: 0, to });
    assert_eq!(offered(&mut driver, &state), 0);
    state.undo(id).unwrap();
    assert_eq!(offered(&mut driver, &state), 1);
}

/// A row whose photograph gives the edge no direction there says so and takes no
/// click; one where the vertex would read another point, or none, says that and is
/// taken, as an endpoint's is.
#[test]
fn a_vertexs_row_with_no_direction_is_refused() {
    let (state, id) = cliff_on_bench();
    let (primary, none) = (egui::PointerButton::Primary, egui::Modifiers::NONE);
    for direction in [false, true] {
        let mut driver = Driver::new(&state, TALL);
        let button = driver.form.all(Role::Button, SWITCH_LABEL)[0].rect.center();
        driver.click_at(&state, button, primary, none, 1);
        let held = driver.panel.offers.as_mut().expect("the popup is open");
        let offers = held.offers.as_mut().expect("the vertex has a position");
        offers.truncate(1);
        offers[0].view.resolves_to = None;
        if !direction {
            offers[0].to = super::super::OfferTo::NoDirection;
        }
        driver.frame(&state, Vec::new());
        driver.frame(&state, Vec::new());
        let marks = ["\u{26a0} no direction there", "\u{26a0} no position there"];
        assert!(
            driver.paints(marks[usize::from(direction)]),
            "{:?}",
            driver.form.texts
        );
        assert!(!driver.paints(marks[usize::from(!direction)]));
        let at = driver.panel.offer_rows()[0].0.center();
        let asked = driver.click_at(&state, at, primary, none, 1);
        assert_eq!(steps(id, &asked).len(), usize::from(direction));
        driver.frame(&state, Vec::new());
        assert_eq!(driver.panel.offer_rows().is_empty(), direction);
    }
}

/// *Switch image…* is greyed for a vertex with no position, in the sentence the
/// wire gives, and on every row while a task holds the node, in the menu too. A
/// stored edge's rows have none.
#[test]
fn a_vertexs_switch_is_greyed_with_its_reason() {
    use crate::background::{Finished, Operation};
    let (mut state, id) = editable_edged_state();
    state.select_annotation(edge(id, 0));
    let driver = Driver::new(&state, TALL);
    assert!(driver.form.all(Role::Button, SWITCH_LABEL).is_empty());

    // No patch reaches a corner of the photograph.
    state.put_annotation_on_bench(edge(id, 0)).unwrap();
    let away = EdgeStep::MoveVertex {
        vertex: 0,
        image: 0,
        pixel: [1.0, 1.0],
        tangent: None,
    };
    state.edit_edge(id, "edge #0", &away);
    let node = state.node(id).unwrap();
    let readings = node.edge_item_readings(state.bench_edge(id, "edge #0").unwrap());
    let why = vertex_switch_refusal(None, 0, &readings[0]).expect("no position");
    assert!(
        why.starts_with("Vertex 0 has no position, so no other image can be offered: "),
        "{why}"
    );
    let mut driver = Driver::new(&state, TALL);
    let buttons = driver.form.all(Role::Button, SWITCH_LABEL);
    for (button, reading) in buttons.iter().zip(&readings[..]) {
        assert_eq!(button.enabled, reading.is_ok());
    }
    let at = buttons[0].rect.center();
    driver.frame(&state, vec![egui::Event::PointerMoved(at)]);
    driver.frame(&state, Vec::new());
    assert!(driver.paints(&why), "{:?}", driver.form.texts);

    let (mut state, id) = cliff_on_bench();
    state
        .start_background_task(
            Operation::BENCH_FIT,
            id,
            Box::new(move |_| Finished::Cancelled),
        )
        .expect("nothing else is running");
    let mut driver = Driver::new(&state, TALL);
    let buttons = driver.form.all(Role::Button, SWITCH_LABEL);
    assert!(!buttons.is_empty() && buttons.iter().all(|b| !b.enabled));
    let (secondary, none) = (egui::PointerButton::Secondary, egui::Modifiers::NONE);
    let at = driver.first_line(0);
    driver.click_at(&state, at, secondary, none, 1);
    driver.frame(&state, Vec::new());
    assert!(!driver.form.the(Role::Button, SWITCH_ENTRY).enabled);
}
