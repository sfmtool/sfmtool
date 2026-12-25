// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The dialog driven headless: what `Run` answers with, when it is refused,
//! what the dialog remembers, how high it is, and that its buttons stay in
//! sight in a small window. The form's controls are tested in
//! [`crate::property_sheet`], and what every settings dialog does
//! ([`crate::settings_prompt`]) in the tests of the normal steps' dialog.

use egui::accesskit::Role;
use sfmtool_core::bench::GeometryViewSourceOptions;

use super::*;
use crate::scene::SceneNode;
use crate::scene_graph::tests::prunable_node;
use crate::test_support::FormDriver;

/// The section of the geometry's settings, closed until it is opened, and
/// its switch and its bar, as the form names them.
const GEOMETRY: &str = "Geometry";
const SIFT_INDEX: &str = "SIFT index";
const ENABLED: &str = "Enabled";
const BAR: &str = "Min relative zncc";

/// The dialog open on a node it can run on.
struct Open {
    driver: FormDriver,
    prompt: ExpandAllTrackViewsPrompt,
    node: SceneNode,
    busy: Option<String>,
    answer: Option<(ReconId, ExpandTrackViewsOptions)>,
}

impl Open {
    fn new(size: egui::Vec2) -> Self {
        Self::on(prunable_node("/runs/run_a.sfmr"), size)
    }

    fn on(node: SceneNode, size: egui::Vec2) -> Self {
        let mut open = Self {
            driver: FormDriver::new(size),
            prompt: ExpandAllTrackViewsPrompt::default(),
            node,
            busy: None,
            answer: None,
        };
        open.ask();
        open
    }

    fn ask(&mut self) {
        self.prompt.ask(self.node.id);
        self.settle();
    }

    fn with(&mut self, act: impl FnOnce(&mut FormDriver, &mut dyn FnMut(&mut egui::Ui))) {
        let Self {
            driver,
            prompt,
            node,
            busy,
            answer,
        } = self;
        let now = TargetNow {
            label: "run_a".to_string(),
            refusal: crate::state::edits::expand_refusal(node, busy.as_deref()),
        };
        act(driver, &mut |ui| {
            if let Some(got) = prompt.show(ui.ctx(), Some(&now)) {
                *answer = Some((node.id, got));
            }
        });
    }

    fn settle(&mut self) {
        self.with(|driver, draw| {
            for _ in 0..3 {
                driver.frame(Vec::new(), draw);
            }
        });
    }

    #[track_caller]
    fn click(&mut self, role: Role, name: &str) {
        self.with(|driver, draw| driver.click(role, name, draw));
    }

    #[track_caller]
    fn type_number(&mut self, name: &str, text: &str) {
        self.with(|driver, draw| driver.type_number(name, text, draw));
    }

    fn press(&mut self, key: egui::Key) {
        self.with(|driver, draw| driver.press(key, draw));
    }

    /// Opens the section of the geometry's settings.
    #[track_caller]
    fn open_geometry(&mut self) {
        self.click(Role::Label, GEOMETRY);
        self.settle();
    }

    /// Switches the SIFT index off: opens its section, clears its switch and
    /// closes the section again, so that the geometry's switch is the one
    /// `Enabled` on the form.
    #[track_caller]
    fn switch_sift_index_off(&mut self) {
        self.click(Role::Label, SIFT_INDEX);
        self.settle();
        self.click(Role::CheckBox, ENABLED);
        self.click(Role::Label, SIFT_INDEX);
        self.settle();
    }

    fn up(&self) -> bool {
        self.prompt.target().is_some()
    }
}

fn bar(min_relative_zncc: f64) -> ExpandTrackViewsOptions {
    ExpandTrackViewsOptions {
        geometry: GeometryViewSourceOptions {
            min_relative_zncc,
            ..Default::default()
        },
        ..Default::default()
    }
}

const LARGE: egui::Vec2 = egui::vec2(1200.0, 1000.0);

/// The form is the op's params: a section for the geometry and one for the
/// SIFT index, each closed until it is opened, with its switch and its
/// settings, each a control the property sheet draws. `Run` with nothing
/// changed asks for the op's defaults, and closes the dialog.
#[test]
fn run_at_the_defaults_gives_the_default_params() {
    let mut open = Open::new(LARGE);
    let id = open.node.id;
    assert!(open.driver.all(Role::CheckBox, ENABLED).is_empty());
    open.open_geometry();
    assert!(open.driver.the(Role::CheckBox, ENABLED).enabled);
    assert!(open.driver.the(Role::SpinButton, BAR).enabled);
    assert!(open.driver.paints("Add to every point of run_a"));
    // The SIFT index's section holds its switch and the descriptor search's
    // two settings.
    open.click(Role::Label, SIFT_INDEX);
    open.settle();
    assert_eq!(open.driver.all(Role::CheckBox, ENABLED).len(), 2);
    for setting in ["Constellation target", "Min inliers"] {
        assert!(open.driver.the(Role::SpinButton, setting).enabled);
    }
    open.click(Role::Button, "Run");
    assert_eq!(open.answer, Some((id, ExpandTrackViewsOptions::default())));
    assert!(!open.up());
}

/// The answer holds the settings made, which are kept after the dialog is
/// cancelled, and Enter runs as the button does.
#[test]
fn run_gives_the_settings_made_and_they_are_kept() {
    let mut open = Open::new(LARGE);
    let id = open.node.id;
    open.open_geometry();
    open.type_number(BAR, "0.5");
    open.click(Role::Button, "Cancel");
    assert!(!open.up());
    assert_eq!(open.answer, None);

    open.ask();
    open.press(egui::Key::Enter);
    assert_eq!(open.answer.take(), Some((id, bar(0.5))));
    assert!(!open.up());
}

/// With both sources of views switched off the op refuses its params, so
/// `Run` is refused, by its button and by Enter, and the dialog names the
/// first switch. The bar, which is the geometry's, is not on the form
/// meanwhile. With one source off the dialog runs, and switching the
/// geometry on again makes it run.
#[test]
fn run_is_refused_while_every_source_is_off() {
    let mut open = Open::new(LARGE);
    let id = open.node.id;
    open.switch_sift_index_off();
    assert!(!open.driver.paints("Cannot run."));
    assert!(open.driver.the(Role::Button, "Run").enabled);
    open.open_geometry();
    open.click(Role::CheckBox, ENABLED);
    assert!(
        open.driver
            .paints("Cannot run. geometry.enabled: No source of views is switched on"),
        "{:?}",
        open.driver.texts
    );
    assert!(open.driver.all(Role::SpinButton, BAR).is_empty());
    assert!(!open.driver.the(Role::Button, "Run").enabled);
    open.click(Role::Button, "Run");
    open.press(egui::Key::Enter);
    assert_eq!(open.answer, None);
    assert!(open.up());

    open.click(Role::CheckBox, ENABLED);
    assert!(!open.driver.paints("Cannot run."));
    open.click(Role::Button, "Run");
    let mut geometry_alone = ExpandTrackViewsOptions::default();
    geometry_alone.sift_index.enabled = false;
    assert_eq!(open.answer, Some((id, geometry_alone)));
}

/// `Run` is refused in the menu gate's words while the node takes no edit,
/// and on a node the run cannot start on.
#[test]
fn run_is_refused_in_the_gate_s_words() {
    let mut open = Open::new(LARGE);
    open.busy = Some("run_a is busy".to_string());
    open.settle();
    assert!(open.driver.paints("run_a is busy"));
    assert!(!open.driver.the(Role::Button, "Run").enabled);
    open.press(egui::Key::Enter);
    assert_eq!(open.answer, None);
    open.busy = None;
    open.settle();
    assert!(open.driver.the(Role::Button, "Run").enabled);

    // A node whose observations carry no inline keypoint.
    let node = SceneNode::demo(crate::test_support::without_inline_keypoints(
        sfmtool_core::SfmrReconstruction::demo(16),
    ));
    let mut open = Open::on(node, LARGE);
    assert!(open.driver.paints("Convert to Embedded Patches first."));
    assert!(!open.driver.the(Role::Button, "Run").enabled);
    open.click(Role::Button, "Run");
    assert_eq!(open.answer, None);
}

/// Enter and Escape in a box that is being typed into end the typing, and the
/// dialog stays up; with no box in use Escape closes it.
#[test]
fn enter_and_escape_in_a_box_are_the_boxs() {
    let mut open = Open::new(LARGE);
    open.open_geometry();
    open.type_number(BAR, "0.5");
    assert!(open.up());
    assert_eq!(open.answer, None);
    open.click(Role::SpinButton, BAR);
    open.press(egui::Key::Escape);
    assert!(open.up());
    open.press(egui::Key::Escape);
    assert!(!open.up());
    assert_eq!(open.answer, None);
}

/// The dialog closes when its node is closed.
#[test]
fn the_dialog_closes_with_its_node() {
    let mut open = Open::new(LARGE);
    let mut answer = None;
    open.driver.frame(Vec::new(), &mut |ui| {
        answer = open.prompt.show(ui.ctx(), None);
    });
    assert_eq!(answer, None);
    assert!(!open.up());
}

/// The dialog is as high as its settings need: the buttons are lower while the
/// geometry's section is open, and back where they were once it is closed.
#[test]
fn the_dialog_is_higher_while_the_section_is_open() {
    let mut open = Open::new(LARGE);
    let run_top = |open: &Open| open.driver.the(Role::Button, "Run").rect.top();
    let closed = run_top(&open);
    open.open_geometry();
    let opened = run_top(&open);
    assert!(opened > closed + 20.0, "{closed} then {opened}");
    open.open_geometry();
    assert_eq!(run_top(&open), closed);
}

/// There is one dialog: asked about another node while it is up, it moves to
/// that node, with the settings made.
#[test]
fn the_dialog_moves_to_another_node() {
    let mut open = Open::new(LARGE);
    open.open_geometry();
    open.type_number(BAR, "0.5");
    let other = prunable_node("/runs/run_b.sfmr");
    assert_ne!(other.id, open.node.id);
    open.node = other;
    open.ask();
    assert_eq!(open.prompt.target(), Some(open.node.id));
    open.click(Role::Button, "Run");
    assert_eq!(open.answer, Some((open.node.id, bar(0.5))));
}

/// In a window smaller than the dialog the buttons keep their place, inside
/// the window; the same holds with a problem's text above them.
#[test]
fn the_buttons_stay_in_sight_in_a_small_window() {
    let small = egui::vec2(420.0, 240.0);
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, small);
    let mut open = Open::new(small);
    let places = |open: &Open| {
        ["Run", "Cancel"].map(|name| {
            let rect = open.driver.the(Role::Button, name).rect;
            assert!(screen.contains_rect(rect), "{name} at {rect:?}");
            rect
        })
    };
    places(&open);
    open.switch_sift_index_off();
    open.open_geometry();
    open.click(Role::CheckBox, ENABLED);
    open.settle();
    assert!(open.driver.paints("Cannot run."));
    places(&open);
}
