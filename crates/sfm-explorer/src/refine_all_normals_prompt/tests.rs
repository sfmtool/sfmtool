// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The dialog driven headless: what `Run` answers with, when it is refused,
//! what the dialog remembers, and that its buttons stay in sight in a small
//! window. The form's controls are tested in [`crate::property_sheet`].

use egui::accesskit::Role;
use sfmtool_ops::TrackNormalFamily;
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::OpChoice;

use super::*;
use crate::scene_graph::tests::prunable_node;
use crate::test_support::FormDriver;

/// The dialog open on a node it can run on.
struct Open {
    driver: FormDriver,
    prompt: RefineAllNormalsPrompt,
    node: SceneNode,
    busy: Option<String>,
    answer: Option<(ReconId, NormalStep)>,
}

impl Open {
    fn new(size: egui::Vec2) -> Self {
        let mut open = Self {
            driver: FormDriver::new(size),
            prompt: RefineAllNormalsPrompt::default(),
            node: prunable_node("/runs/run_a.sfmr"),
            busy: None,
            answer: None,
        };
        open.ask();
        open
    }

    fn ask(&mut self) {
        self.prompt.ask(self.node.id, "run_a".to_string());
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
        act(driver, &mut |ui| {
            if let Some(got) = prompt.show(ui.ctx(), Some(node), busy.as_deref()) {
                *answer = Some(got);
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

    #[track_caller]
    fn choose(&mut self, name: &str, entry: &str) {
        self.click(Role::ComboBox, name);
        self.click(Role::Button, entry);
    }

    fn up(&self) -> bool {
        self.prompt.recon().is_some()
    }
}

fn step(op: &str, params: Value) -> NormalStep {
    let choice = OpChoice::<TrackNormalFamily>::new(op, params).expect("fits");
    NormalStep::from_choice(&choice).expect("a member")
}

const LARGE: egui::Vec2 = egui::vec2(1200.0, 1000.0);

/// `Run` with nothing changed asks for what the submenu's Masked Plane entry
/// does, with no param given.
#[test]
fn run_at_the_defaults_gives_no_param() {
    let mut open = Open::new(LARGE);
    let id = open.node.id;
    open.click(Role::Button, "Run");
    assert_eq!(open.answer, Some((id, NormalStep::masked_plane())));
    assert_eq!(
        open.answer.take().unwrap().1,
        step("masked_plane_normal", json!({}))
    );
    assert!(!open.up());
}

/// The answer holds only the params that were set, each op's own, kept while
/// another op is chosen and after the dialog is cancelled.
#[test]
fn run_gives_only_the_params_set_and_the_settings_are_kept() {
    let mut open = Open::new(LARGE);
    let id = open.node.id;
    open.type_number("Max views", "5");
    open.choose("Normal", "Grown Plane Normal");
    open.type_number("Weak turn", "20");
    open.choose("Normal", "Masked Plane Normal");
    open.click(Role::Button, "Cancel");
    assert!(!open.up());
    assert_eq!(open.answer, None);

    open.ask();
    open.click(Role::Button, "Run");
    assert_eq!(
        open.answer.take(),
        Some((id, step("masked_plane_normal", json!({ "max_views": 5 }))))
    );
    open.ask();
    open.choose("Normal", "Grown Plane Normal");
    open.press(egui::Key::Enter);
    assert_eq!(
        open.answer.take(),
        Some((
            id,
            step("grown_plane_normal", json!({ "weak_turn_deg": 20.0 }))
        ))
    );
}

/// `Run` is refused, by its button and by Enter, while the step refuses its
/// settings, and the dialog says which setting: one the step's own check
/// refuses, and one another setting leaves unread. Resetting the setting makes
/// it run again.
#[test]
fn run_is_refused_while_a_setting_has_a_problem() {
    let mut open = Open::new(LARGE);
    let refused = |open: &mut Open, says: &str| {
        assert!(open.driver.paints(says), "{:?}", open.driver.texts);
        assert!(!open.driver.the(Role::Button, "Run").enabled);
        open.click(Role::Button, "Run");
        open.press(egui::Key::Enter);
        assert_eq!(open.answer, None);
        assert!(open.up());
    };
    // An odd cell side is in the schema's range.
    open.type_number("Cell side", "9");
    refused(&mut open, "Cannot run. cell_side: ");
    open.click(Role::Button, "Reset Cell side");
    assert!(open.driver.the(Role::Button, "Run").enabled);

    open.click(Role::Label, "Grown plane");
    open.type_number("Spot window", "9");
    open.choose("Start", "Given");
    refused(&mut open, "Cannot run. grown_plane: not read");
    open.click(Role::Button, "Reset Start");
    open.click(Role::Button, "Run");
    assert_eq!(
        open.answer.take().expect("ran").1,
        step(
            "masked_plane_normal",
            json!({ "grown_plane": { "spot_window": 9 } })
        )
    );
}

/// The rows keep their place when a problem's text appears beside the buttons.
#[test]
fn the_form_does_not_move_when_a_problem_appears() {
    let mut open = Open::new(LARGE);
    let place = |open: &Open| open.driver.the(Role::ComboBox, "Normal").rect;
    let before = place(&open);
    open.type_number("Cell side", "9");
    assert!(open.driver.paints("Cannot run."));
    assert_eq!(place(&open), before);
}

/// `Run` is refused in the menu gate's words while the node takes no edit.
#[test]
fn run_is_refused_while_the_node_is_busy() {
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
}

/// Enter and Escape in a box that is being typed into end the typing, and the
/// dialog stays up; with no box in use Escape closes it.
#[test]
fn enter_and_escape_in_a_box_are_the_boxs() {
    let mut open = Open::new(LARGE);
    open.type_number("Max views", "5");
    assert!(open.up());
    assert_eq!(open.answer, None);
    open.click(Role::SpinButton, "Max views");
    open.press(egui::Key::Escape);
    assert!(open.up());
    open.click(Role::ComboBox, "Normal");
    open.press(egui::Key::Escape);
    assert!(open.up());
    open.press(egui::Key::Escape);
    assert!(!open.up());
}

/// The dialog closes when its node is closed.
#[test]
fn the_dialog_closes_with_its_node() {
    let mut open = Open::new(LARGE);
    let mut answer = None;
    open.driver.frame(Vec::new(), &mut |ui| {
        answer = open.prompt.show(ui.ctx(), None, None);
    });
    assert_eq!(answer, None);
    assert!(!open.up());
}

/// In a small window the form scrolls and the buttons keep their place, inside
/// the window; the same holds with a problem's text above them.
#[test]
fn the_buttons_stay_in_sight_in_a_small_window() {
    let small = egui::vec2(420.0, 300.0);
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, small);
    let mut open = Open::new(small);
    let last = |open: &Open| open.driver.the(Role::Label, "Fit").rect;
    let places = |open: &Open| {
        ["Run", "Cancel"].map(|name| {
            let rect = open.driver.the(Role::Button, name).rect;
            assert!(screen.contains_rect(rect), "{name} at {rect:?}");
            rect
        })
    };
    let before = places(&open);
    assert!(last(&open).top() > screen.bottom(), "the form fits");
    let scroll = |open: &mut Open| {
        open.with(|driver, draw| {
            let over = egui::Event::PointerMoved(screen.center());
            driver.frame(vec![over], draw);
            let wheel = egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(0.0, -20000.0),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: egui::Modifiers::NONE,
            };
            driver.frame(vec![wheel], draw);
            for _ in 0..30 {
                driver.frame(Vec::new(), draw);
            }
        });
    };
    scroll(&mut open);
    assert!(
        last(&open).bottom() < before[0].top(),
        "scrolled to the end"
    );
    assert_eq!(places(&open), before);

    let path = ParamPath::root()
        .key("normal")
        .key("params")
        .key("cell_side");
    let form = open.prompt.form.as_mut().expect("open");
    form.sheet.apply(&path, sfmtool_params::Edit::Set(json!(9)));
    form.step = step_of(&form.sheet);
    open.settle();
    assert!(open.driver.paints("Cannot run."));
    places(&open);
}
