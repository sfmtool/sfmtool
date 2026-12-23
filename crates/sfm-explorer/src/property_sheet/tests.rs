// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The form drawn headless on settings made for the test: a control of every
//! row type, pressed as a person does, and what the value then holds.

use egui::accesskit::Role;
use sfmtool_params::serde_json::json;
use sfmtool_params::{OpChoice, OpChoiceMember, OpChoiceType, OpFamily, Params};

use super::*;
use crate::test_support::FormDriver;

/// How a line is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Default, Params)]
enum Style {
    /// One stroke.
    #[default]
    Plain,
    /// Many short strokes.
    Dashed,
}

#[derive(Debug, Clone, PartialEq, Params)]
enum Brush {
    /// A round tip.
    #[param(good_for = "Soft edges.")]
    Round {
        /// Its width.
        #[param(default = 2.5)]
        width: f64,
    },
    /// A flat tip.
    #[param(good_for = "Hard edges.")]
    Flat { angle: f64 },
}

#[derive(Debug, Clone, PartialEq, Params)]
struct InkOptions {
    drops: u32,
    #[param(advanced)]
    seed: u32,
}

impl Default for InkOptions {
    fn default() -> Self {
        Self { drops: 4, seed: 9 }
    }
}

#[derive(Debug, Clone, PartialEq, Params)]
struct DrawOptions {
    /// Whether the line is closed, as `close_path` does.
    ///
    /// A second paragraph.
    closed: bool,
    #[param(range = 1..=64, unit = "px")]
    size: u32,
    #[param(range = 0.0..1.0)]
    share: f64,
    #[param(allow_non_finite)]
    limit: f64,
    #[param(log_scale, range = 1e-9..)]
    tolerance: f64,
    third: f64,
    title: String,
    style: Style,
    #[param(show_if = "style == dashed")]
    dash: u32,
    margin: Option<u32>,
    stops: Vec<f64>,
    brush: Brush,
    ink: InkOptions,
    spare: Option<InkOptions>,
}

impl Default for DrawOptions {
    fn default() -> Self {
        Self {
            closed: false,
            size: 24,
            share: 0.5,
            limit: 3.0,
            tolerance: 1e-6,
            third: 1.0 / 3.0,
            title: "line".to_string(),
            style: Style::Plain,
            dash: 7,
            margin: None,
            stops: vec![1.0, 2.0],
            brush: Brush::Round { width: 2.5 },
            ink: InkOptions::default(),
            spare: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Params)]
struct FillOptions {
    /// How dense the fill is.
    density: u32,
    ink: InkOptions,
}

impl Default for FillOptions {
    fn default() -> Self {
        Self {
            density: 3,
            ink: InkOptions::default(),
        }
    }
}

struct Tools;

impl OpFamily for Tools {
    fn choice_type() -> OpChoiceType {
        OpChoiceType {
            family: "tool",
            default: "fill",
            members: vec![
                OpChoiceMember {
                    id: "fill",
                    label: "Fill",
                    doc: "Fill the shape.",
                    good_for: "Large areas.",
                    params: FillOptions::schema(),
                },
                OpChoiceMember {
                    id: "draw",
                    label: "Draw",
                    doc: "Draw the outline.",
                    good_for: "Thin outlines.",
                    params: DrawOptions::schema(),
                },
            ],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Params)]
struct ToolOptions {
    tool: OpChoice<Tools>,
}

/// An op choice in an element of a list, and in a group.
#[derive(Debug, Clone, PartialEq, Default, Params)]
struct SlotOptions {
    tool: OpChoice<Tools>,
    notes: InkOptions,
}

#[derive(Debug, Clone, PartialEq, Default, Params)]
struct RackOptions {
    slots: Vec<SlotOptions>,
    main: SlotOptions,
}

/// A form on `schema`, drawn at a size every row fits in.
struct Page {
    driver: FormDriver,
    sheet: PropertySheet,
    problems: Vec<Problem>,
}

impl Page {
    fn new(schema: Schema) -> Self {
        let mut page = Self {
            driver: FormDriver::new(egui::vec2(700.0, 1600.0)),
            sheet: PropertySheet::new(schema),
            problems: Vec::new(),
        };
        page.settle();
        page
    }

    /// Runs `act` with the driver and the function that draws the form.
    fn with(&mut self, act: impl FnOnce(&mut FormDriver, &mut dyn FnMut(&mut egui::Ui))) {
        let Self {
            driver,
            sheet,
            problems,
        } = self;
        act(driver, &mut |ui| {
            sheet.show(ui, problems);
        });
    }

    fn settle(&mut self) {
        self.with(|driver, draw| {
            driver.frame(Vec::new(), draw);
            driver.frame(Vec::new(), draw);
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

    /// Opens the drop-down `name` and chooses `entry`.
    #[track_caller]
    fn choose(&mut self, name: &str, entry: &str) {
        self.click(Role::ComboBox, name);
        self.click(Role::Button, entry);
    }

    /// Whether a control or label of this name was drawn.
    fn has(&self, name: &str) -> bool {
        self.driver.widgets.iter().any(|w| w.name == name)
    }
}

/// A control of every row type is drawn, takes a press or a typed value, and
/// sets what it stands for.
#[test]
fn every_row_type_has_a_control_that_sets_its_value() {
    let mut page = Page::new(DrawOptions::schema());
    let defaults = DrawOptions::default().to_value();
    assert_eq!(*page.sheet.value(), defaults);

    page.click(Role::CheckBox, "Closed");
    page.type_number("Size", "48 px");
    page.type_number("Share", "0.25");
    page.type_number("Limit", "inf");
    page.type_number("Tolerance", "2e-7");
    page.with(|driver, draw| {
        let end = driver.the(Role::TextInput, "Title").rect.right_center();
        driver.click_at(end - egui::vec2(3.0, 0.0), draw);
        driver.frame(vec![egui::Event::Text("s".to_string())], draw);
        driver.frame(Vec::new(), draw);
    });
    page.choose("Style", "Dashed");
    page.type_number("Dash", "5");
    page.click(Role::CheckBox, "Set Margin");
    page.type_number("Margin", "11");
    // A list and a group are closed until their label is clicked.
    assert!(!page.has("Add to Stops"));
    page.click(Role::Label, "Stops");
    page.click(Role::Button, "Add to Stops");
    page.type_number("[1]", "4");
    page.click(Role::Button, "Remove Stops [0]");
    page.choose("Brush", "Flat");
    page.type_number("Angle", "30");
    page.click(Role::Label, "Ink");
    page.type_number("Drops", "6");
    page.click(Role::Label, "Advanced");
    page.type_number("Seed", "8");
    page.click(Role::CheckBox, "Set Spare");

    let expected = json!({
        "closed": true,
        "size": 48,
        "share": 0.25,
        "limit": "inf",
        "tolerance": 2e-7,
        "third": 1.0 / 3.0,
        "title": "lines",
        "style": "dashed",
        "dash": 5,
        "margin": 11,
        "stops": [4.0, 0.0],
        "brush": { "kind": "flat", "angle": 30.0 },
        "ink": { "drops": 6, "seed": 8 },
        "spare": { "drops": 4, "seed": 9 },
    });
    assert_eq!(*page.sheet.value(), expected);
    assert_eq!(page.sheet.problem(), None);

    // Everything that takes a value has a name.
    let unnamed: Vec<_> = page
        .driver
        .widgets
        .iter()
        .filter(|w| {
            let control = [
                Role::SpinButton,
                Role::ComboBox,
                Role::TextInput,
                Role::CheckBox,
                Role::Button,
            ];
            control.contains(&w.role) && w.name.is_empty()
        })
        .collect();
    assert!(unnamed.is_empty(), "{unnamed:?}");
}

/// A row whose condition does not hold is left out.
#[test]
fn a_hidden_row_is_not_drawn() {
    let mut page = Page::new(DrawOptions::schema());
    assert!(!page.has("Dash"));
    page.choose("Style", "Dashed");
    assert!(page.has("Dash"));
}

/// Only a changed row has a button that resets it, which gives it its default
/// back; a closed group says how many of its settings are changed.
#[test]
fn a_changed_row_is_reset_by_its_button() {
    let mut page = Page::new(DrawOptions::schema());
    let resets = |page: &Page| {
        let mut names: Vec<String> = page
            .driver
            .widgets
            .iter()
            .filter(|w| w.role == Role::Button && w.name.starts_with("Reset"))
            .map(|w| w.name.clone())
            .collect();
        names.sort();
        names
    };
    assert_eq!(resets(&page), Vec::<String>::new());
    page.type_number("Size", "48");
    page.click(Role::Label, "Ink");
    page.type_number("Drops", "6");
    page.click(Role::Label, "Ink");
    assert!(!page.has("Drops"), "the group is closed again");
    assert!(page.driver.paints("1 changed"));
    assert_eq!(resets(&page), ["Reset Ink", "Reset Size"]);

    page.click(Role::Button, "Reset Size");
    page.click(Role::Button, "Reset Ink");
    assert_eq!(*page.sheet.value(), DrawOptions::default().to_value());
    assert_eq!(resets(&page), Vec::<String>::new());
}

/// A typed value the schema refuses is not taken, and its row says why, though
/// nothing is wrong with the value, until the next edit or until its box is
/// taken up again and left; a value past a limit that is itself allowed is held
/// to it.
#[test]
fn a_refused_value_is_explained_at_its_row() {
    let mut page = Page::new(DrawOptions::schema());
    page.type_number("Share", "1");
    let message = "1.0 is outside the range 0.0..1.0";
    assert_eq!(page.sheet.value()["share"], json!(0.5));
    assert_eq!(page.sheet.problem(), None);
    page.settle();
    assert!(page.driver.texts.iter().any(|text| text == message));
    // Another box that is left as it was says nothing of this one.
    page.type_number("Size", "24");
    assert!(page.driver.paints(message));
    page.type_number("Share", "0.5");
    assert!(!page.driver.paints(message));
    page.type_number("Share", "1");
    assert!(page.driver.paints(message));
    page.click(Role::SpinButton, "Share");
    assert!(page.driver.paints(message), "while it is typed into");
    page.with(|driver, draw| driver.press(egui::Key::Escape, draw));
    assert!(!page.driver.paints(message));
    page.type_number("Share", "1");
    page.type_number("Size", "500");
    assert_eq!(page.sheet.value()["size"], json!(64));
    assert_eq!(page.sheet.problem(), None);
    assert!(!page.driver.paints(message));
}

/// A problem from outside the schema is shown at its row, counted on a closed
/// section that holds it, and written with its path where no row has it.
#[test]
fn a_callers_problem_is_shown_at_its_row() {
    let mut page = Page::new(DrawOptions::schema());
    let ink = ParamPath::root().key("ink");
    page.problems = vec![Problem {
        path: ink.key("drops"),
        message: "too many".to_string(),
    }];
    page.settle();
    assert!(page.driver.paints("1 problem"));
    assert!(!page.driver.paints("too many"));
    page.click(Role::Label, "Ink");
    assert!(page.driver.texts.iter().any(|text| text == "too many"));
    page.problems[0].path = ink.key("gone");
    page.settle();
    assert!(page
        .driver
        .texts
        .iter()
        .any(|text| text == "ink.gone: too many"));
}

/// Every control keeps its id when a line appears above it, on which a drag and
/// the keyboard depend, since egui knows the box in use by its id.
#[test]
fn a_line_that_appears_moves_no_control_to_another_id() {
    let mut page = Page::new(DrawOptions::schema());
    page.click(Role::CheckBox, "Set Margin");
    page.click(Role::CheckBox, "Set Spare");
    page.type_number("Third", "4");
    for section in ["Stops", "Ink", "Advanced"] {
        let label = page.driver.all(Role::Label, section)[0].rect.center();
        page.with(|driver, draw| driver.click_at(label, draw));
    }
    let ids = |page: &Page| {
        let mut ids: Vec<_> = page
            .driver
            .widgets
            .iter()
            .filter(|w| w.role != Role::Label || ["Stops", "Ink", "Size"].contains(&&*w.name))
            .filter(|w| w.role != Role::TextRun && !w.name.is_empty())
            .map(|w| (w.name.clone(), w.role, w.id))
            .collect();
        ids.sort_by(|a, b| (&a.0, a.2 .0).cmp(&(&b.0, b.2 .0)));
        ids
    };
    let before = ids(&page);
    for name in ["Size", "Margin", "[1]", "Drops", "Title", "Brush"] {
        assert!(
            before.iter().any(|(n, ..)| n == name),
            "{name} in {before:?}"
        );
    }
    for name in ["Remove Stops [1]", "Add to Stops", "Reset Third"] {
        assert!(
            before.iter().any(|(n, ..)| n == name),
            "{name} in {before:?}"
        );
    }
    page.problems = vec![Problem {
        path: ParamPath::root().key("closed"),
        message: "not now".to_string(),
    }];
    page.settle();
    assert!(page.driver.paints("not now"));
    assert_eq!(ids(&page), before);
}

/// A number typed into an element of a list goes to that element when the
/// typing ends by the press that removes an element before it.
#[test]
fn a_typed_element_is_set_before_another_is_removed() {
    let mut page = Page::new(DrawOptions::schema());
    page.click(Role::Label, "Stops");
    page.click(Role::Button, "Add to Stops");
    page.click(Role::SpinButton, "[1]");
    page.with(|driver, draw| driver.frame(vec![egui::Event::Text("7".to_string())], draw));
    page.click(Role::Button, "Remove Stops [0]");
    assert_eq!(page.sheet.value()["stops"], json!([7.0, 0.0]));
}

/// An open section stays open and a closed one closed when the element before it
/// is removed, also where the two are next to each other.
#[test]
fn a_removal_leaves_the_next_element_as_it_was() {
    for (opened, open_after) in [("[1]", true), ("[0]", false)] {
        let mut page = Page::new(RackOptions::schema());
        page.click(Role::Label, "Slots");
        page.click(Role::Button, "Add to Slots");
        page.click(Role::Button, "Add to Slots");
        page.click(Role::Label, opened);
        assert!(page.has("Notes"));
        page.click(Role::Button, "Remove Slots [0]");
        assert_eq!(page.has("Notes"), open_after, "{opened} was open");
    }
}

/// A value refused in the frame in which another edit is made, by the press that
/// ended the typing, is explained at its row, and the other edit is made. It is
/// explained where its row is after that edit, if the edit left it one.
#[test]
fn a_refusal_outlasts_the_edit_of_the_press_that_ended_the_typing() {
    let mut page = Page::new(DrawOptions::schema());
    let message = "1.0 is outside the range 0.0..1.0";
    let type_and_press = |page: &mut Page, role, name: &str| {
        page.click(Role::SpinButton, "Share");
        page.with(|driver, draw| driver.frame(vec![egui::Event::Text("1".to_string())], draw));
        page.click(role, name);
    };
    page.type_number("Size", "48");
    type_and_press(&mut page, Role::Button, "Reset Size");
    assert_eq!(page.sheet.value()["size"], json!(24));
    assert!(page.driver.paints(message));
    page.click(Role::CheckBox, "Closed");
    assert!(!page.driver.paints(message), "a later edit ends it");
    type_and_press(&mut page, Role::CheckBox, "Closed");
    assert_eq!(page.sheet.value()["closed"], json!(false));
    assert!(page.driver.paints(message));
    // Its own row's reset leaves nothing to explain.
    page.type_number("Share", "0.25");
    type_and_press(&mut page, Role::Button, "Reset Share");
    assert_eq!(page.sheet.value()["share"], json!(0.5));
    assert!(!page.driver.paints(message));

    let mut sheet = PropertySheet::new(RackOptions::schema());
    let slots = ParamPath::root().key("slots");
    sheet.apply(&slots, Edit::AddElement);
    sheet.apply(&slots, Edit::AddElement);
    let drops = |index| slots.index(index).key("notes").key("drops");
    sheet.apply(&drops(1), Edit::Set(json!("many")));
    sheet.apply(&slots, Edit::RemoveElement(0));
    assert_eq!(sheet.refusal().expect("not drawn yet").path, drops(0));
    sheet.apply(&slots, Edit::RemoveElement(0));
    assert_eq!(sheet.refusal(), None);
}

/// What the form remembers of an element of a list goes with it when an element
/// before it is removed: the settings of the op not chosen, and which of its
/// sections are open. An op choice set back with its group forgets both ops'.
#[test]
fn what_is_remembered_follows_its_element() {
    let mut page = Page::new(RackOptions::schema());
    page.click(Role::Label, "Slots");
    for _ in 0..3 {
        page.click(Role::Button, "Add to Slots");
    }
    let slots = ParamPath::root().key("slots");
    let select = |page: &mut Page, tool: &ParamPath, op: &str| {
        page.sheet.apply(tool, Edit::SelectOp(op.to_string()));
    };
    let set = |page: &mut Page, tool: &ParamPath, density: u32| {
        let density = Edit::Set(json!(density));
        page.sheet
            .apply(&tool.key("params").key("density"), density);
    };
    for (index, density) in [(1, 11), (2, 12)] {
        let tool = slots.index(index).key("tool");
        set(&mut page, &tool, density);
        select(&mut page, &tool, "draw");
    }
    page.click(Role::Label, "[2]");
    assert!(page.has("Notes"));

    page.click(Role::Button, "Remove Slots [0]");
    assert!(page.has("Notes"));
    page.click(Role::Label, "[1]");
    assert!(!page.has("Notes"), "the open element is [1] now");
    for (index, density) in [(0, 11), (1, 12)] {
        let tool = slots.index(index).key("tool");
        select(&mut page, &tool, "fill");
        let params = &page.sheet.value()["slots"][index]["tool"]["params"];
        assert_eq!(params, &json!({ "density": density }));
    }

    let main = ParamPath::root().key("main");
    set(&mut page, &main.key("tool"), 13);
    select(&mut page, &main.key("tool"), "draw");
    page.sheet.apply(&main, Edit::Reset);
    select(&mut page, &main.key("tool"), "draw");
    select(&mut page, &main.key("tool"), "fill");
    let tool = &page.sheet.value()["main"]["tool"];
    assert_eq!(*tool, json!({ "op": "fill", "params": {} }));
}

/// Leaving a box as it was changes nothing, though the box shows fewer digits
/// than the value has.
#[test]
fn an_untouched_number_keeps_its_digits() {
    let mut page = Page::new(DrawOptions::schema());
    assert!(page.driver.paints("0.333333"));
    page.click(Role::SpinButton, "Third");
    page.with(|driver, draw| driver.press(egui::Key::Enter, draw));
    assert_eq!(page.sheet.value()["third"], json!(1.0 / 3.0));
    for (value, shown) in [
        (0.0, "0"),
        (24.0, "24"),
        (-0.1, "-0.1"),
        (1234567.0, "1234570"),
        (1e-9, "1e-9"),
        (f64::MAX, "1.79769e308"),
        (f64::NEG_INFINITY, "-inf"),
        (f64::NAN, "nan"),
    ] {
        assert_eq!(float_text(value), shown);
    }
}

/// The list of alternatives says what each is good for, and the chosen one's
/// text stands under it.
#[test]
fn alternatives_say_what_they_are_good_for_before_one_is_chosen() {
    let mut page = Page::new(ToolOptions::schema());
    assert!(page.driver.paints("Good for: Large areas."));
    assert!(!page.driver.paints("Thin outlines."));
    page.click(Role::ComboBox, "Tool");
    assert!(page.driver.paints("Fill (default)\nGood for: Large areas."));
    assert!(page.driver.paints("Draw\nGood for: Thin outlines."));
    page.click(Role::Button, "Draw");
    assert!(page.driver.paints("Good for: Thin outlines."));
    assert!(!page.driver.paints("Large areas."));

    // A variant with settings of its own, and an enum's docs.
    assert!(page.driver.paints("Good for: Soft edges."));
    page.click(Role::ComboBox, "Brush");
    assert!(page.driver.paints("Flat\nGood for: Hard edges."));
    page.with(|driver, draw| driver.press(egui::Key::Escape, draw));
    page.click(Role::ComboBox, "Style");
    assert!(page.driver.paints("Dashed\nMany short strokes."));
}

/// The value holds only the params a person set, a param set to its default
/// among them; each op keeps its own while the other is chosen; and a reset
/// removes the key, one param's or all of them.
#[test]
fn an_op_choice_holds_only_the_params_set_and_keeps_them_per_op() {
    let mut page = Page::new(ToolOptions::schema());
    let value = |page: &Page| page.sheet.value()["tool"].clone();
    assert_eq!(value(&page), json!({ "op": "fill", "params": {} }));
    page.type_number("Density", "8");
    page.type_number("Density", "3");
    page.click(Role::Label, "Ink");
    page.type_number("Drops", "6");
    let fill = json!({ "op": "fill", "params": { "density": 3, "ink": { "drops": 6 } } });
    assert_eq!(value(&page), fill);
    assert!(page.driver.paints("2 settings changed."));

    page.choose("Tool", "Draw");
    assert_eq!(value(&page), json!({ "op": "draw", "params": {} }));
    page.type_number("Size", "48");
    let draw = json!({ "op": "draw", "params": { "size": 48 } });
    assert_eq!(value(&page), draw);
    page.choose("Tool", "Fill");
    assert_eq!(value(&page), fill);
    page.choose("Tool", "Draw");
    assert_eq!(value(&page), draw);
    // The op's own reset chooses the default op and discards nothing.
    page.click(Role::Button, "Reset Tool");
    assert_eq!(value(&page), fill);
    page.choose("Tool", "Draw");
    assert_eq!(value(&page), draw);
    page.choose("Tool", "Fill");

    page.click(Role::Button, "Reset Density");
    assert_eq!(
        value(&page),
        json!({ "op": "fill", "params": { "ink": { "drops": 6 } } })
    );
    page.click(Role::Button, "Reset All");
    assert_eq!(value(&page), json!({ "op": "fill", "params": {} }));
}

/// A label's tooltip holds the doc without its backticks, what the setting
/// takes, its default, and its key as a command line gives it: under the op
/// rather than from the root.
#[test]
fn a_labels_tooltip_says_what_the_setting_is() {
    let mut page = Page::new(ToolOptions::schema());
    page.choose("Tool", "Draw");
    let mut hover = |name: &str| {
        let pos = page.driver.the(Role::Label, name).rect.center();
        page.with(|driver, draw| {
            // A tooltip waits a tenth of a second after a click.
            for _ in 0..10 {
                driver.frame(Vec::new(), draw);
            }
            driver.frame(vec![egui::Event::PointerMoved(pos)], draw);
            driver.frame(Vec::new(), draw);
            driver.frame(Vec::new(), draw);
        });
        page.driver.texts.clone()
    };
    let texts = hover("Closed");
    let doc = "Whether the line is closed, as close_path does.\n\nA second paragraph.";
    assert!(texts.iter().any(|text| text == doc), "{texts:?}");
    let texts = hover("Size");
    for expected in ["Takes 1 to 64. Default: 24 px.", "size"] {
        assert!(texts.iter().any(|text| text == expected), "{texts:?}");
    }
    let texts = hover("Share");
    let expected = "Takes at least 0 and below 1. Default: 0.5.";
    assert!(texts.iter().any(|text| text == expected), "{texts:?}");
}
