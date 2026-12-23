// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The dialog driven headless: what `Run` answers with, when it is refused,
//! what the dialog remembers, and that its buttons stay in sight in a small
//! window. The form's controls are tested in [`crate::property_sheet`].

use egui::accesskit::Role;
use sfmtool_ops::TrackNormalFamily;
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{FieldType, Limit, OpChoice};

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

    /// The dialog on a form whose *Read half extents* has an end it does not
    /// take, 90, as no setting of a normal step has: a value past an end that is
    /// taken is held to it as it is typed, and one at 90 or past it is refused.
    fn with_an_open_end(size: egui::Vec2) -> Self {
        let mut schema = RefineAllNormalsOptions::schema();
        schema.fields.retain(|field| field.name == "normal");
        let FieldType::OpChoice(choice) = &mut schema.fields[0].field_type else {
            panic!("`normal` is an op choice");
        };
        let settings = choice.members.iter_mut().flat_map(|m| &mut m.params.fields);
        for field in settings.filter(|field| field.name == "read_half_extents") {
            let range = field.range.as_mut().expect("a range");
            (range.end, range.end_inclusive) = (Some(Limit::Float(90.0)), false);
        }
        let mut open = Self::new(size);
        let sheet = PropertySheet::new(schema);
        let step = step_of(&sheet);
        open.prompt.form = Some(Form { sheet, step });
        open.settle();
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

    /// Scrolls the form to its last row.
    fn scroll_to_end(&mut self) {
        self.scroll(-20000.0);
    }

    /// Scrolls the form by `points`, down to later rows where it is negative.
    fn scroll(&mut self, points: f32) {
        self.with(|driver, draw| {
            let over = egui::Event::PointerMoved((driver.size / 2.0).to_pos2());
            driver.frame(vec![over], draw);
            let wheel = egui::Event::MouseWheel {
                unit: egui::MouseWheelUnit::Point,
                delta: egui::vec2(0.0, points),
                phase: egui::TouchPhase::Move,
                source: egui::MouseWheelSource::Unknown,
                modifiers: egui::Modifiers::NONE,
            };
            driver.frame(vec![wheel], draw);
            for _ in 0..30 {
                driver.frame(Vec::new(), draw);
            }
        });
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
    open.type_number("Read half extents", "2.5");
    open.choose("Normal", "Grown Plane Normal");
    open.type_number("Resolution", "32");
    open.choose("Normal", "Masked Plane Normal");
    open.click(Role::Button, "Cancel");
    assert!(!open.up());
    assert_eq!(open.answer, None);

    open.ask();
    open.click(Role::Button, "Run");
    assert_eq!(
        open.answer.take(),
        Some((
            id,
            step("masked_plane_normal", json!({ "read_half_extents": 2.5 }))
        ))
    );
    open.ask();
    open.choose("Normal", "Grown Plane Normal");
    open.press(egui::Key::Enter);
    assert_eq!(
        open.answer.take(),
        Some((id, step("grown_plane_normal", json!({ "resolution": 32 }))))
    );
}

/// `Run` is refused, by its button and by Enter, while the step refuses its
/// settings, and the dialog says which setting. Resetting the setting makes
/// it run again.
#[test]
fn run_is_refused_while_a_setting_has_a_problem() {
    let mut open = Open::new(LARGE);
    // An odd cell side is in the schema's range.
    open.type_number("Cell side", "9");
    open.choose("Start", "Given");
    assert!(open.driver.paints("Cannot run. cell_side: "));
    assert!(!open.driver.the(Role::Button, "Run").enabled);
    open.click(Role::Button, "Run");
    open.press(egui::Key::Enter);
    assert_eq!(open.answer, None);
    assert!(open.up());
    open.click(Role::Button, "Reset Cell side");
    assert!(open.driver.the(Role::Button, "Run").enabled);

    open.click(Role::Button, "Run");
    assert_eq!(
        open.answer.take().expect("ran").1,
        step("masked_plane_normal", json!({ "start": "given" }))
    );
}

/// A drag past what the step takes, which puts a problem above the box, goes on
/// in that box and changes no other setting.
#[test]
fn a_drag_stays_in_its_box_when_a_problem_appears_above() {
    let mut open = Open::new(LARGE);
    let from = open.driver.the(Role::SpinButton, "Cell side").rect.center();
    open.with(|driver, draw| driver.drag(from, 10.0, 11, draw));
    assert!(open.driver.paints("Cannot run. cell_side: "));
    let params = &open.prompt.form.as_ref().unwrap().sheet.value()["normal"]["params"];
    assert_eq!(*params, json!({ "cell_side": 17 }));
}

/// Tab after a value that puts a problem above the box goes on to the next
/// control, here a check box, and the key pressed there is that control's.
#[test]
fn tab_goes_to_the_next_control_when_a_problem_appears_above() {
    let mut open = Open::new(LARGE);
    open.click(Role::SpinButton, "Cell side");
    open.with(|driver, draw| {
        driver.frame(vec![egui::Event::Text("9".to_string())], draw);
        driver.press(egui::Key::Tab, draw);
        driver.press(egui::Key::Space, draw);
    });
    assert!(open.driver.paints("Cannot run. cell_side: "));
    let params = &open.prompt.form.as_ref().unwrap().sheet.value()["normal"]["params"];
    assert_eq!(*params, json!({ "cell_side": 9, "colour_reading": true }));
}

/// An edit that is refused leaves the settings as they were, so they run; its
/// row says why until the dialog is opened again.
#[test]
fn a_refused_edit_does_not_block_run() {
    let mut open = Open::with_an_open_end(LARGE);
    let message = "90.0 is outside the range 1.0..90.0";
    open.type_number("Read half extents", "90");
    assert!(open.driver.texts.iter().any(|text| text == message));
    assert!(!open.driver.paints("Cannot run."));
    assert!(open.driver.the(Role::Button, "Run").enabled);
    // The strip of the buttons takes the height of the new line a frame later.
    open.settle();
    open.click(Role::Button, "Cancel");
    assert!(!open.up());
    open.ask();
    assert!(!open.driver.paints(message));
    open.type_number("Read half extents", "90");
    open.settle();
    open.click(Role::Button, "Run");
    assert_eq!(
        open.answer.take().expect("ran").1,
        NormalStep::masked_plane()
    );
}

/// A refused value is explained above the buttons while its row is out of sight,
/// also where the press that ended the typing made an edit, and `Run` stays
/// available.
#[test]
fn a_refusal_is_in_sight_when_its_row_is_not() {
    let mut open = Open::with_an_open_end(egui::vec2(1200.0, 330.0));
    let message = "90.0 is outside the range 1.0..90.0";
    let line = format!("Not set. read_half_extents: {message}");
    let painted = |open: &Open, text: &str| open.driver.texts.iter().any(|t| t == text);
    open.scroll_to_end();
    open.type_number("Cell side", "10");
    open.click(Role::SpinButton, "Read half extents");
    open.with(|driver, draw| driver.frame(vec![egui::Event::Text("90".to_string())], draw));
    open.click(Role::Button, "Reset Cell side");
    assert!(painted(&open, message) && painted(&open, &line));
    let params = &open.prompt.form.as_ref().unwrap().sheet.value()["normal"]["params"];
    assert_eq!(*params, json!({}));

    open.scroll(20000.0);
    assert!(!painted(&open, message), "its row is out of sight");
    assert!(painted(&open, &line));
    assert!(open.driver.the(Role::Button, "Run").enabled);
    open.scroll_to_end();
    open.type_number("Resolution", "32");
    assert!(!painted(&open, &line));
}

/// A `Run` that itself ends the typing does what the box then holds: it runs
/// with a value that is taken, and shows why one is refused, by the schema or
/// by the step, before it runs with anything else.
#[test]
fn run_ends_the_typing_first() {
    let mut open = Open::with_an_open_end(LARGE);
    open.click(Role::SpinButton, "Cell side");
    open.with(|driver, draw| driver.frame(vec![egui::Event::Text("9".to_string())], draw));
    open.click(Role::Button, "Run");
    assert_eq!(open.answer, None);
    assert!(open.driver.paints("Cannot run. cell_side: "));
    open.click(Role::Button, "Reset Cell side");

    let mut run_after = |name: &str, text: &str| {
        open.click(Role::SpinButton, name);
        open.with(|driver, draw| driver.frame(vec![egui::Event::Text(text.to_string())], draw));
        open.click(Role::Button, "Run");
        let up = open.up();
        if !up {
            open.ask();
        }
        (up, open.answer.take().map(|(_, step)| step))
    };
    assert_eq!(run_after("Read half extents", "90"), (true, None));
    let taken = step("masked_plane_normal", json!({ "read_half_extents": 2.0 }));
    assert_eq!(
        run_after("Read half extents", "2"),
        (false, Some(taken.clone()))
    );
    assert_eq!(run_after("Read half extents", "90"), (true, None));
    open.click(Role::Button, "Run");
    assert_eq!(open.answer.take().expect("ran").1, taken);
}

/// A press of `Cancel` is a press though the line above the buttons goes away
/// during it.
#[test]
fn a_press_outlives_the_line_above_the_buttons() {
    let mut open = Open::new(LARGE);
    open.busy = Some("run_a is busy".to_string());
    open.settle();
    let pos = open.driver.the(Role::Button, "Cancel").rect.center();
    let button = |pressed| egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    open.with(|driver, draw| {
        driver.frame(vec![egui::Event::PointerMoved(pos)], draw);
        driver.frame(vec![button(true)], draw);
    });
    open.busy = None;
    open.settle();
    open.with(|driver, draw| driver.frame(vec![button(false)], draw));
    assert!(!open.up());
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
    open.type_number("Resolution", "32");
    assert!(open.up());
    assert_eq!(open.answer, None);
    open.click(Role::SpinButton, "Resolution");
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
    let last = |open: &Open| open.driver.the(Role::Label, "Resolution").rect;
    let places = |open: &Open| {
        ["Run", "Cancel"].map(|name| {
            let rect = open.driver.the(Role::Button, name).rect;
            assert!(screen.contains_rect(rect), "{name} at {rect:?}");
            rect
        })
    };
    let before = places(&open);
    assert!(last(&open).top() > screen.bottom(), "the form fits");
    open.scroll_to_end();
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
