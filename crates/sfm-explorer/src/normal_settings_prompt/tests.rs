// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The dialog driven headless: what `Run` answers with, when it is refused,
//! what the dialog remembers, how high it is, that its buttons stay in sight in
//! a small window, and what it does on a bench track. The form's controls are
//! tested in [`crate::property_sheet`].

use egui::accesskit::Role;
use sfmtool_ops::TrackNormalFamily;
use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{FieldType, Limit, OpChoice};

use super::*;
use crate::scene::SceneNode;
use crate::scene_graph::tests::prunable_node;
use crate::test_support::FormDriver;

/// The dialog open on a node it can run on.
struct Open {
    driver: FormDriver,
    prompt: NormalSettingsPrompt,
    node: SceneNode,
    busy: Option<String>,
    answer: Option<NormalStep>,
}

impl Open {
    fn new(size: egui::Vec2) -> Self {
        let mut open = Self {
            driver: FormDriver::new(size),
            prompt: NormalSettingsPrompt::default(),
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
        open.prompt.form = Some(crate::settings_prompt::Form::new(&NormalSettings, schema));
        open.settle();
        open
    }

    fn ask(&mut self) {
        self.prompt.ask(NormalTarget::Recon(self.node.id));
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
            label: node.label.clone(),
            refusal: op_refusal(
                node,
                busy.as_deref(),
                &ConfiguredOp::at_defaults(&RefineAllNormals),
            ),
        };
        act(driver, &mut |ui| {
            if let Some(got) = prompt.show(ui.ctx(), Some(&now)) {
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
        self.prompt.target().is_some()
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
    open.click(Role::Button, "Run");
    assert_eq!(open.answer, Some(NormalStep::masked_plane()));
    assert_eq!(open.answer, Some(step("masked_plane_normal", json!({}))));
    assert!(!open.up());
}

/// The answer holds only the params that were set, each op's own, kept while
/// another op is chosen and after the dialog is cancelled.
#[test]
fn run_gives_only_the_params_set_and_the_settings_are_kept() {
    let mut open = Open::new(LARGE);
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
        Some(step(
            "masked_plane_normal",
            json!({ "read_half_extents": 2.5 })
        ))
    );
    open.ask();
    open.choose("Normal", "Grown Plane Normal");
    open.press(egui::Key::Enter);
    assert_eq!(
        open.answer.take(),
        Some(step("grown_plane_normal", json!({ "resolution": 32 })))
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
        open.answer.take().expect("ran"),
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
    assert_eq!(open.answer.take().expect("ran"), NormalStep::masked_plane());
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
        (up, open.answer.take())
    };
    assert_eq!(run_after("Read half extents", "90"), (true, None));
    let taken = step("masked_plane_normal", json!({ "read_half_extents": 2.0 }));
    assert_eq!(
        run_after("Read half extents", "2"),
        (false, Some(taken.clone()))
    );
    assert_eq!(run_after("Read half extents", "90"), (true, None));
    open.click(Role::Button, "Run");
    assert_eq!(open.answer.take().expect("ran"), taken);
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
        answer = open.prompt.show(ui.ctx(), None);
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
    form.made = step_of(&form.sheet);
    open.settle();
    assert!(open.driver.paints("Cannot run."));
    places(&open);
}

/// How far down the buttons are.
fn button_top(open: &Open) -> f32 {
    open.driver.the(Role::Button, "Run").rect.top()
}

/// The dialog is as high as the chosen step's settings need, with room for a
/// problem's text, and its rows stay where they are when another step is
/// chosen.
#[test]
fn the_dialog_fits_the_chosen_steps_settings() {
    let mut open = Open::new(LARGE);
    let gap = |open: &Open| {
        let last = open.driver.the(Role::Label, "Resolution").rect;
        button_top(open) - last.bottom()
    };
    let choice = |open: &Open| open.driver.the(Role::ComboBox, "Normal").rect.min;
    let at = choice(&open);
    let masked = button_top(&open);
    // Three spare lines, where the full height left more than 300 points.
    assert!((40.0..100.0).contains(&gap(&open)), "{}", gap(&open));

    open.choose("Normal", "Grown Plane Normal");
    let grown = button_top(&open);
    assert!(grown < masked - 50.0, "{grown} against {masked}");
    assert!((40.0..100.0).contains(&gap(&open)), "{}", gap(&open));
    assert_eq!(choice(&open), at);

    open.choose("Normal", "Masked Plane Normal");
    assert_eq!(button_top(&open), masked);
}

/// The buttons keep their place, and so take a second press where the first
/// was, when a problem's text or a refused value's comes or goes, and when a
/// setting is changed or reset.
#[test]
fn the_buttons_do_not_move_when_a_problem_appears() {
    let mut open = Open::with_an_open_end(LARGE);
    let top = button_top(&open);
    open.type_number("Cell side", "9");
    open.settle();
    assert!(open.driver.paints("Cannot run. cell_side: "));
    assert_eq!(button_top(&open), top);
    open.type_number("Read half extents", "90");
    open.settle();
    assert!(open.driver.paints("Not set. read_half_extents: "));
    assert_eq!(button_top(&open), top);
    open.click(Role::Button, "Reset Cell side");
    open.settle();
    assert!(!open.driver.paints("Cannot run."));
    assert_eq!(button_top(&open), top);
    open.busy = Some("run_a is busy".to_string());
    open.settle();
    assert!(open.driver.paints("run_a is busy"));
    assert_eq!(button_top(&open), top);
}

/// The height is the one the chosen step needs with nothing wrong, whatever is
/// wrong when it is chosen, so the buttons stay where they are, and a press
/// there reaches `Run`, once the node is free or the value is put right. Text
/// longer than the spare lines makes no difference.
#[test]
fn the_height_is_the_chosen_steps_whatever_is_wrong_when_it_is_chosen() {
    const STEPS: [&str; 2] = ["Grown Plane Normal", "Masked Plane Normal"];
    let mut clean = Open::new(LARGE);
    let tops = STEPS.map(|step| {
        clean.choose("Normal", step);
        clean.settle();
        button_top(&clean)
    });
    assert!(tops[0] < tops[1] - 50.0, "{tops:?}");

    // The gate's sentence, short and wrapped onto more lines than are spare.
    let long = "run_a is busy with another task. ".repeat(20);
    for why in ["run_a is busy", long.as_str()] {
        let mut open = Open::new(LARGE);
        open.busy = Some(why.to_string());
        open.settle();
        for (step, top) in STEPS.iter().zip(tops) {
            open.choose("Normal", step);
            open.settle();
            assert!(!open.driver.the(Role::Button, "Run").enabled);
            assert_eq!(button_top(&open), top, "{step}, busy");
        }
        open.choose("Normal", STEPS[0]);
        open.settle();
        let at = open.driver.the(Role::Button, "Run").rect.center();
        open.busy = None;
        open.settle();
        assert_eq!(button_top(&open), tops[0], "free");
        open.with(|driver, draw| driver.click_at(at, draw));
        assert_eq!(open.answer, Some(NormalStep::grown_plane()));
    }

    // A value the chosen step refuses, there as soon as the step is chosen.
    let mut open = Open::new(LARGE);
    open.type_number("Cell side", "9");
    open.settle();
    open.choose("Normal", STEPS[0]);
    open.settle();
    assert!(!open.driver.paints("Cannot run."));
    assert_eq!(button_top(&open), tops[0]);
    open.choose("Normal", STEPS[1]);
    open.settle();
    assert!(open.driver.paints("Cannot run. cell_side: "));
    assert_eq!(button_top(&open), tops[1], "with a problem");
    let at = open.driver.the(Role::Button, "Run").rect.center();
    open.click(Role::Button, "Reset Cell side");
    open.settle();
    assert_eq!(button_top(&open), tops[1], "put right");
    open.with(|driver, draw| driver.click_at(at, draw));
    assert_eq!(open.answer, Some(NormalStep::masked_plane()));
}

/// The buttons are in their place in every frame, the first with a changed
/// text included: a busy sentence that comes and goes, of one line and of more
/// than are spare, a value the step refuses, one the setting cannot hold, and a
/// reset.
#[test]
fn the_buttons_keep_their_place_in_every_frame() {
    let mut open = Open::with_an_open_end(LARGE);
    let place =
        |open: &Open| ["Run", "Cancel"].map(|name| open.driver.the(Role::Button, name).rect);
    let at = place(&open);
    // Delivers each of `frames` and compares the place after every one.
    let each = |open: &mut Open, frames: Vec<Vec<egui::Event>>, what: &str| {
        for (i, events) in frames.into_iter().enumerate() {
            open.with(|driver, draw| driver.frame(events, draw));
            assert_eq!(place(open), at, "{what}, frame {i}");
        }
    };
    let still = || vec![Vec::new(); 3];
    let key = |pressed| egui::Event::Key {
        key: egui::Key::Enter,
        physical_key: None,
        pressed,
        repeat: false,
        modifiers: egui::Modifiers::NONE,
    };
    let long = "run_a is busy with another task. ".repeat(20);

    for why in ["run_a is busy", long.as_str()] {
        open.busy = Some(why.to_string());
        each(&mut open, still(), "busy");
        assert!(open.driver.paints("run_a is busy"));
        open.busy = None;
        each(&mut open, still(), "free");
    }
    for (name, text, says) in [
        ("Cell side", "9", "Cannot run. cell_side: "),
        ("Read half extents", "90", "Not set. read_half_extents: "),
    ] {
        open.click(Role::SpinButton, name);
        let typed = vec![vec![egui::Event::Text(text.to_string())], vec![key(true)]];
        each(&mut open, typed, says);
        each(&mut open, still(), says);
        assert!(open.driver.paints(says));
    }
    open.busy = Some(long.clone());
    each(&mut open, still(), "all three");
    open.busy = None;
    each(&mut open, still(), "free with a problem");
    // Text taller than the dialog, which has no room for the buttons under it.
    open.busy = Some(long.repeat(5));
    open.settle();
    open.busy = None;
    each(&mut open, still(), "free after text taller than the dialog");

    let reset = open
        .driver
        .the(Role::Button, "Reset Cell side")
        .rect
        .center();
    each(&mut open, press_at(reset), "reset");
    each(&mut open, still(), "reset");
    assert!(!open.driver.paints("Cannot run.") && !open.driver.paints("Not set."));
}

/// The frames of a click at `pos` with the pointer moved there first.
fn press_at(pos: egui::Pos2) -> Vec<Vec<egui::Event>> {
    let button = |pressed| egui::Event::PointerButton {
        pos,
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    vec![
        vec![egui::Event::PointerMoved(pos)],
        vec![button(true)],
        vec![button(false)],
    ]
}

/// A press of `Run` right after the frame in which the node becomes free runs
/// the step.
#[test]
fn a_press_right_after_the_node_is_free_runs() {
    let mut open = Open::new(LARGE);
    open.busy = Some("run_a is busy".to_string());
    open.settle();
    let at = open.driver.the(Role::Button, "Run").rect.center();
    let mut frames = press_at(at).into_iter();
    let moved = frames.next().expect("the move");
    open.with(|driver, draw| driver.frame(moved, draw));
    open.settle();
    open.busy = None;
    open.with(|driver, draw| driver.frame(Vec::new(), draw));
    for events in frames {
        open.with(|driver, draw| driver.frame(events, draw));
    }
    assert_eq!(open.answer, Some(NormalStep::masked_plane()));
}

/// While a pointer button is down the dialog keeps its height, so nothing under
/// the pointer moves between a press and its release.
#[test]
fn the_dialog_keeps_its_height_during_a_press() {
    let mut open = Open::new(LARGE);
    let masked = button_top(&open);
    let button = |pressed| egui::Event::PointerButton {
        pos: egui::pos2(5.0, 5.0),
        button: egui::PointerButton::Primary,
        pressed,
        modifiers: egui::Modifiers::NONE,
    };
    let away = egui::Event::PointerMoved(egui::pos2(5.0, 5.0));
    open.with(|driver, draw| driver.frame(vec![away, button(true)], draw));
    let form = open.prompt.form.as_mut().expect("open");
    let normal = ParamPath::root().key("normal");
    let to = sfmtool_params::Edit::SelectOp("grown_plane_normal".to_string());
    form.sheet.apply(&normal, to);
    form.made = step_of(&form.sheet);
    open.settle();
    assert_eq!(button_top(&open), masked);
    open.with(|driver, draw| driver.frame(vec![button(false)], draw));
    open.settle();
    assert!(button_top(&open) < masked - 50.0);
}

/// The dialog open on a track of a bench, drawn as the app draws it.
struct OnTrack {
    driver: FormDriver,
    state: AppState,
    viewer: Viewer3D,
    moved: Option<ReconId>,
    id: ReconId,
    label: String,
}

impl OnTrack {
    /// On the track called `label`, the focused item of `id`'s bench.
    fn new(state: AppState, id: ReconId, label: String) -> Self {
        let mut on = Self {
            driver: FormDriver::new(LARGE),
            state,
            viewer: Viewer3D::new(),
            moved: None,
            id,
            label,
        };
        on.ask();
        on
    }

    /// On a track of a scene whose steps read no photograph here.
    fn small() -> Self {
        let (mut state, id) = crate::bench::tests::state();
        let label = crate::bench::tests::put_on_bench(&mut state, id);
        Self::new(state, id, label)
    }

    fn ask(&mut self) {
        self.state.open_bench_normal_settings(self.id, &self.label);
        self.settle();
    }

    fn with(&mut self, act: impl FnOnce(&mut FormDriver, &mut dyn FnMut(&mut egui::Ui))) {
        let Self {
            driver,
            state,
            viewer,
            moved,
            ..
        } = self;
        act(driver, &mut |ui| {
            *moved = state.show_normal_settings(ui.ctx(), viewer).or(*moved);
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

    fn up(&self) -> bool {
        self.state.normal_settings_prompt.target().is_some()
    }

    /// Presses `Run`, lets the step end, and returns the Action Log's last row.
    #[track_caller]
    fn run(&mut self) -> String {
        let versions = |on: &Self| on.state.node(on.id).unwrap().history.versions().len();
        let before = versions(self);
        self.click(Role::Button, "Run");
        assert!(!self.up());
        let running = self.state.running_tasks().next();
        assert_eq!(
            running.map(|task| task.operation.name),
            Some("Masked plane normal")
        );
        self.state.finish_background_tasks();
        assert_eq!(versions(self), before + 1);
        let version = self.state.node(self.id).unwrap().history.versions();
        let named = format!("Masked-plane normal of {}", self.label);
        assert_eq!(version.last().unwrap().label, named);
        let row = self.state.action_log.entries().last().expect("a row");
        assert!(row.text.starts_with(&named), "{}", row.text);
        row.text.clone()
    }
}

/// On a bench track `Run` runs the step on that track with the settings that
/// were set, as the toolbar's button for the step does with none. A run that
/// reads the cells with other settings than the run before does not continue
/// from the cells that one left, from the dialog or from the button, and one
/// with the same settings does.
#[test]
fn run_on_a_track_runs_the_step_with_the_settings_set() {
    use crate::bench::tests::{scene_bench_with_turned_normal, scene_ground_point};
    const CONTINUES: &str = "from the per-cell state given";
    const OTHER_SETTINGS: &str = "its cells were read with other settings";
    let (state, id, label, _) = scene_bench_with_turned_normal(scene_ground_point(), 15.0);
    let mut on = OnTrack::new(state, id, label);
    let reads = |on: &OnTrack| {
        let track = on
            .state
            .bench_track(on.id, &on.label)
            .expect("on the bench");
        let states = &on.state.masked_plane_states;
        let kept = states.for_track(on.id, &on.label, track).expect("kept");
        kept.reading.read_half_extents
    };
    on.with(|driver, draw| driver.type_number("Read half extents", "2.5", draw));
    let first = on.run();
    assert!(!first.contains(CONTINUES), "{first}");
    assert_eq!(reads(&on), 2.5);

    on.ask();
    let same = on.run();
    assert!(same.contains(CONTINUES), "{same}");

    on.state
        .start_bench_normal(on.id, &on.label, NormalStep::masked_plane())
        .expect("a framed finite track");
    on.state.finish_background_tasks();
    let button = &on.state.action_log.entries().last().expect("a row").text;
    assert!(
        button.contains(OTHER_SETTINGS) && !button.contains(CONTINUES),
        "{button}"
    );
    assert_eq!(reads(&on), 3.0);

    on.ask();
    let other = on.run();
    assert!(
        other.contains(OTHER_SETTINGS) && !other.contains(CONTINUES),
        "{other}"
    );
}

/// The dialog stays on the track it was opened on when that is renamed and when
/// it is no longer the focused item, names it, and closes when the track is
/// taken off the bench.
#[test]
fn the_dialog_stays_on_its_track_and_closes_with_it() {
    let mut on = OnTrack::small();
    let id = on.id;
    let target = on.state.normal_settings_prompt.target();
    assert!(on
        .driver
        .paints(&format!("Turn the patch of {} to", on.label)));
    on.state
        .rename_bench_item(id, &on.label, "bull-nose")
        .expect("a free label");
    on.state
        .duplicate_bench_item(id, "bull-nose")
        .expect("a track");
    assert_ne!(on.state.focused_track_label(id), Some("bull-nose"));
    on.settle();
    assert_eq!(on.state.normal_settings_prompt.target(), target);
    assert!(on.driver.paints("Turn the patch of bull-nose to"));
    on.click(Role::Button, "Run");
    let running = on.state.running_tasks().next().expect("it runs");
    assert_eq!(running.operation.name, "Masked plane normal");
    on.state.finish_background_tasks();

    on.label = "bull-nose".to_string();
    on.ask();
    assert!(on.up());
    on.state
        .discard_bench_item(id, "bull-nose")
        .expect("on the bench");
    on.settle();
    assert!(!on.up());
}

/// `Run` is greyed with the sentence the toolbar's normal entries are greyed
/// with, when the track is edited to one no step can run on.
#[test]
fn run_is_refused_on_a_track_no_step_can_turn() {
    let mut on = OnTrack::small();
    assert!(on.driver.the(Role::Button, "Run").enabled);
    on.state
        .start_bench_stage(on.id, &on.label, sfmtool_core::bench::StageKind::Cluster)
        .expect("a track with a patch frame downgrades");
    on.state.finish_background_tasks();
    on.settle();
    let track = on
        .state
        .bench_track(on.id, &on.label)
        .expect("on the bench");
    let why = sfmtool_core::bench::normal_preconditions(track)
        .expect_err("a cluster has no patch")
        .to_string();
    assert!(on.driver.paints(&why), "{why}: {:?}", on.driver.texts);
    assert!(!on.driver.the(Role::Button, "Run").enabled);
    on.with(|driver, draw| driver.press(egui::Key::Enter, draw));
    assert!(on.up() && on.state.running_tasks().next().is_none());
}

/// While a task holds the track's reconstruction the dialog stays up with `Run`
/// greyed, and it closes when the reconstruction does.
#[test]
fn a_track_dialog_waits_for_a_task_and_closes_with_the_reconstruction() {
    let mut on = OnTrack::small();
    on.state
        .start_bench_normal(on.id, &on.label, NormalStep::grown_plane())
        .expect("a framed finite track");
    on.settle();
    assert!(on.up());
    assert!(!on.driver.the(Role::Button, "Run").enabled);
    let busy = on.state.bench_edit_refusal(on.id, ViewOnlyStep::Track);
    let busy = busy.expect("a task holds it");
    assert!(on.driver.paints(&busy), "{busy}: {:?}", on.driver.texts);
    on.state.finish_background_tasks();
    on.settle();
    assert!(on.up());
    assert!(on.driver.the(Role::Button, "Run").enabled);
    on.state.close_node(on.id).expect("nothing holds it");
    on.settle();
    assert!(!on.up());
}

/// The settings are one set for tracks and reconstructions, and a dialog that
/// is up on one target moves to the other when that asks for it.
#[test]
fn the_two_targets_share_the_settings_and_the_dialog() {
    let mut on = OnTrack::small();
    on.with(|driver, draw| driver.type_number("Resolution", "32", draw));
    on.state.open_refine_all_normals(on.id);
    on.settle();
    let recon = Some(NormalTarget::Recon(on.id));
    assert_eq!(on.state.normal_settings_prompt.target(), recon);
    assert!(on.driver.paints("Turn every finite point's patch of "));
    let form = on.state.normal_settings_prompt.form.as_ref().unwrap();
    let set = step("masked_plane_normal", json!({ "resolution": 32 }));
    assert_eq!(form.made, Ok(set));
}

/// On a reconstruction `Run` ends a camera held in hand on it first, as `Run`
/// of every op's dialog does, and starts Refine All Normals on the version with
/// the pose the hand left.
#[test]
fn run_on_a_reconstruction_commits_a_camera_held_in_hand_first() {
    let mut state = AppState::new();
    state.append_node(crate::scene_graph::tests::prunable_node("/runs/run_a.sfmr"));
    let id = state.scene[0].id;
    let mut viewer = Viewer3D::new();
    viewer.panel_size = [1280, 720];
    let image = crate::scene::ImageRef::new(id, 1);
    state.select_image(Some(image));
    viewer
        .jump_to_camera_view(image, &state.scene[0])
        .expect("a posed image is looked through");
    crate::camera_lock::enter(&mut viewer, &mut state).expect("camera view of a posed image");
    viewer.camera.nodal_pan(50.0, 0.0);

    state.open_refine_all_normals(id);
    let mut driver = FormDriver::new(LARGE);
    let mut moved = None;
    let mut draw = |ui: &mut egui::Ui| {
        moved = state.show_normal_settings(ui.ctx(), &mut viewer).or(moved);
    };
    for _ in 0..3 {
        driver.frame(Vec::new(), &mut draw);
    }
    driver.click(Role::Button, "Run", &mut draw);

    assert_eq!(moved, Some(id));
    assert!(viewer.camera_lock.is_none(), "the lock survived");
    assert_eq!(state.scene[0].history.versions().len(), 2);
    let running = state.running_tasks().next();
    assert_eq!(
        running.map(|task| task.operation.name),
        Some("Refine all normals")
    );
    state.cancel_background_tasks();
    state.finish_background_tasks();
}
