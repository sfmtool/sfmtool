// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The property sheet model of derived settings structs: building a sheet,
//! its text, labels, show-if conditions and each edit.

use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{
    apply_edit, Edit, ParamPath, Params, ParamsErrorKind, Row, RowContent, Sheet,
};

/// How a sample is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Default, Params)]
enum Sampler {
    /// Bilinear between the four nearest pixels.
    #[default]
    Bilinear,
    /// The nearest pixel.
    Nearest,
    /// A Lanczos kernel.
    #[param(label = "Lanczos (3 lobes)")]
    Lanczos3,
}

/// Where a search starts.
#[derive(Debug, Clone, PartialEq, Params)]
enum Start {
    /// At the point's own pixel.
    Here,
    /// At a fixed pixel.
    #[param(label = "At a pixel")]
    AtPixel {
        /// Column, px.
        #[param(unit = "px", range = 0.0..)]
        x: f64,
        #[param(unit = "px")]
        y: f64,
    },
    /// On a ring around the point.
    Ring {
        #[param(range = 1..=16, default = 1)]
        count: u8,
        sampler: Sampler,
    },
}

/// How a point is localised.
#[derive(Debug, Clone, PartialEq, Params)]
struct LocalizeOptions {
    sampler: Sampler,
    /// Side of the window.
    #[param(range = 1..=2048, unit = "px")]
    window: u32,
    /// Lobes of the Lanczos kernel.
    #[param(show_if = "sampler == lanczos3", range = 1..=8)]
    lobes: u8,
}

impl Default for LocalizeOptions {
    fn default() -> Self {
        Self {
            sampler: Sampler::Bilinear,
            window: 7,
            lobes: 3,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Params)]
struct SheetOptions {
    localize: LocalizeOptions,
    /// Whether to refine.
    refine: bool,
    #[param(show_if = "refine", label = "Refinement rounds", range = 1..)]
    rounds: u32,
    #[param(show_if = "localize.sampler == nearest")]
    nearest_bias: f64,
    #[param(advanced, unit = "deg", range = 0.0..=90.0)]
    max_turn: f64,
    seed: Option<u64>,
    #[param(range = 0.0..=1.0)]
    weights: Vec<f64>,
    start: Start,
    #[param(advanced)]
    note: String,
}

impl Default for SheetOptions {
    fn default() -> Self {
        Self {
            localize: LocalizeOptions::default(),
            refine: false,
            rounds: 2,
            nearest_bias: 0.5,
            max_turn: 30.0,
            seed: None,
            weights: vec![0.5],
            start: Start::Here,
            note: String::new(),
        }
    }
}

fn path(text: &str) -> ParamPath {
    let mut out = ParamPath::root();
    for part in text.split('.').filter(|p| !p.is_empty()) {
        match part.split_once('[') {
            Some((key, index)) => {
                if !key.is_empty() {
                    out = out.key(key);
                }
                out = out.index(index.trim_end_matches(']').parse().unwrap());
            }
            None => out = out.key(part),
        }
    }
    out
}

/// The row at `at` in `sheet`, looked for through every group, element,
/// set optional and variant.
fn row<'a>(sheet: &'a Sheet, at: &str) -> &'a Row {
    fn find<'a>(rows: &mut dyn Iterator<Item = &'a Row>, at: &ParamPath) -> Option<&'a Row> {
        for row in rows {
            if row.path == *at {
                return Some(row);
            }
            let found = match &row.content {
                RowContent::Group(group) | RowContent::Variant { fields: group, .. } => {
                    find(&mut group.rows.iter().chain(&group.advanced), at)
                }
                RowContent::Optional { inner: Some(inner) } => {
                    find(&mut std::iter::once(&**inner), at)
                }
                RowContent::List { elements } => find(&mut elements.iter(), at),
                _ => None,
            };
            if found.is_some() {
                return found;
            }
        }
        None
    }
    let root = &sheet.root;
    find(&mut root.rows.iter().chain(&root.advanced), &path(at))
        .unwrap_or_else(|| panic!("no row at {at}"))
}

fn edit(value: &mut Value, at: &str, edit: Edit) {
    apply_edit(&SheetOptions::schema(), value, &path(at), edit)
        .unwrap_or_else(|e| panic!("edit at {at}: {e}"));
}

#[test]
fn the_sheet_of_the_default_value() {
    let schema = SheetOptions::schema();
    let sheet = Sheet::build(&schema, &SheetOptions::default().to_value());
    assert_eq!(
        sheet.to_text(),
        "\
Localize
  Sampler: bilinear
  Window: 7 px
  Lobes: 3 [hidden]
Refine: false
Refinement rounds: 2 [hidden]
Nearest bias: 0.5 [hidden]
Seed: not set
Weights: 1 element
  [0]: 0.5
Start: here
Advanced
  Max turn: 30.0 deg
  Note: \"\"
"
    );
    assert!(sheet.problems().is_empty());
}

#[test]
fn the_sheet_after_edits() {
    let schema = SheetOptions::schema();
    let mut value = SheetOptions::default().to_value();
    edit(&mut value, "localize.sampler", Edit::Set(json!("lanczos3")));
    edit(&mut value, "refine", Edit::Set(json!(true)));
    edit(&mut value, "seed", Edit::SetPresent(true));
    edit(&mut value, "weights", Edit::AddElement);
    edit(&mut value, "start", Edit::SelectVariant("ring".to_owned()));
    edit(&mut value, "max_turn", Edit::Set(json!(12)));
    let sheet = Sheet::build(&schema, &value);
    assert_eq!(
        sheet.to_text(),
        "\
Localize [changed]
  Sampler: lanczos3 [changed]
  Window: 7 px
  Lobes: 3
Refine: true [changed]
Refinement rounds: 2
Nearest bias: 0.5 [hidden]
Seed: 0 [changed]
Weights: 2 elements [changed]
  [0]: 0.5
  [1]: 0.0
Start: ring [changed]
  Count: 1
  Sampler: bilinear
Advanced
  Max turn: 12.0 deg [changed]
  Note: \"\"
"
    );
    // The switch gave the ring its fields' defaults, `count` its
    // `default = 1`, so the value fits.
    assert!(sheet.problems().is_empty());
    assert_eq!(
        SheetOptions::from_value(&value).unwrap().start,
        Start::Ring {
            count: 1,
            sampler: Sampler::Bilinear
        }
    );
    edit(&mut value, "start.count", Edit::Set(json!(6)));
    let options = SheetOptions::from_value(&value).unwrap();
    assert_eq!(
        options.start,
        Start::Ring {
            count: 6,
            sampler: Sampler::Bilinear
        }
    );
    assert_eq!(options.max_turn, 12.0);
    assert_eq!(options.seed, Some(0));
}

#[test]
fn a_sheet_reports_what_does_not_fit() {
    let schema = SheetOptions::schema();
    let mut value = SheetOptions::default().to_value();
    value["localize"]["window"] = json!(0);
    value["weights"] = json!([0.5, "far"]);
    value["start"] = json!({ "kind": "spiral" });
    value["extra"] = json!(1);
    let sheet = Sheet::build(&schema, &value);
    let problems: Vec<String> = sheet.problems().iter().map(|p| p.to_string()).collect();
    assert_eq!(
        problems,
        [
            "`localize.window`: 0 is outside the range 1..=2048",
            "`weights[1]`: expected a number, got the string \"far\"",
            "`start.kind`: unknown variant \"spiral\"; expected \"here\", \"at_pixel\" or \"ring\"",
            "`extra`: unknown key; the keys here are `localize`, `refine`, `rounds`, \
             `nearest_bias`, `max_turn`, `seed`, `weights`, `start`, `note`",
        ]
    );
    assert!(sheet.to_text().ends_with(
        "! `extra`: unknown key; the keys here are `localize`, `refine`, `rounds`, \
         `nearest_bias`, `max_turn`, `seed`, `weights`, `start`, `note`\n"
    ));
    let RowContent::Variant {
        selected, fields, ..
    } = &row(&sheet, "start").content
    else {
        panic!("expected a variant row");
    };
    assert_eq!(*selected, None);
    assert!(fields.rows.is_empty());
    // A value that is not an object at all.
    let sheet = Sheet::build(&schema, &json!([]));
    assert_eq!(
        sheet.unplaced_problems[0].to_string(),
        "the settings value: expected an object, got a list"
    );
}

#[test]
fn labels_come_from_the_attribute_or_the_wire_name() {
    let schema = SheetOptions::schema();
    assert_eq!(schema.field("rounds").unwrap().label, "Refinement rounds");
    assert_eq!(schema.field("nearest_bias").unwrap().label, "Nearest bias");
    let sheet = Sheet::build(&schema, &SheetOptions::default().to_value());
    assert_eq!(row(&sheet, "rounds").label, "Refinement rounds");
    assert_eq!(row(&sheet, "max_turn").label, "Max turn");
    assert_eq!(row(&sheet, "max_turn").doc, "");
    assert_eq!(row(&sheet, "refine").doc, "Whether to refine.");
    let RowContent::Enum { choices } = &row(&sheet, "localize.sampler").content else {
        panic!("expected an enum row");
    };
    let labels: Vec<&str> = choices.iter().map(|c| c.label).collect();
    assert_eq!(labels, ["Bilinear", "Nearest", "Lanczos (3 lobes)"]);
    let RowContent::Variant {
        choices, selected, ..
    } = &row(&sheet, "start").content
    else {
        panic!("expected a variant row");
    };
    let labels: Vec<&str> = choices.iter().map(|c| c.label).collect();
    assert_eq!(labels, ["Here", "At a pixel", "Ring"]);
    assert_eq!(*selected, Some(0));
}

#[test]
fn a_row_shows_its_field_s_attributes() {
    let schema = SheetOptions::schema();
    let sheet = Sheet::build(&schema, &SheetOptions::default().to_value());
    let window = row(&sheet, "localize.window");
    assert_eq!(window.unit, Some("px"));
    assert_eq!(window.range.unwrap().to_string(), "1..=2048");
    assert_eq!(
        window.content,
        RowContent::Integer {
            min: 0,
            max: u32::MAX as i128
        }
    );
    // A list element carries its list's range.
    assert_eq!(
        row(&sheet, "weights[0]").range.unwrap().to_string(),
        "0.0..=1.0"
    );
    assert_eq!(row(&sheet, "weights[0]").label, "[0]");
}

#[test]
fn show_if_hides_rows_until_their_condition_holds() {
    let schema = SheetOptions::schema();
    let mut value = SheetOptions::default().to_value();
    let hidden = |value: &Value, at: &str| row(&Sheet::build(&schema, value), at).hidden;
    assert!(hidden(&value, "rounds"));
    assert!(hidden(&value, "localize.lobes"));
    assert!(hidden(&value, "nearest_bias"));
    edit(&mut value, "refine", Edit::Set(json!(true)));
    assert!(!hidden(&value, "rounds"));
    // A dotted path reads a field inside a sibling struct.
    edit(&mut value, "localize.sampler", Edit::Set(json!("nearest")));
    assert!(!hidden(&value, "nearest_bias"));
    assert!(hidden(&value, "localize.lobes"));
    // A key the value lacks reads as its default.
    value.as_object_mut().unwrap().remove("refine");
    assert!(hidden(&value, "rounds"));
    // A hidden row is still in the value and still edited.
    edit(&mut value, "rounds", Edit::Set(json!(5)));
    assert_eq!(value["rounds"], json!(5));
    assert!(SheetOptions::schema().check_conditions().is_ok());
}

#[test]
fn is_default_follows_edits_and_resets() {
    let schema = SheetOptions::schema();
    let mut value = SheetOptions::default().to_value();
    let is_default =
        |value: &Value, at: &str| row(&Sheet::build(&schema, value), at).is_default == Some(true);
    assert!(is_default(&value, "localize.window"));
    assert!(is_default(&value, "localize"));
    edit(&mut value, "localize.window", Edit::Set(json!(9)));
    assert!(!is_default(&value, "localize.window"));
    assert!(!is_default(&value, "localize"));
    edit(&mut value, "localize.window", Edit::Reset);
    assert!(is_default(&value, "localize.window"));
    assert!(is_default(&value, "localize"));
    // Resetting a group resets every row in it.
    edit(&mut value, "localize.window", Edit::Set(json!(9)));
    edit(&mut value, "localize.sampler", Edit::Set(json!("nearest")));
    edit(&mut value, "localize", Edit::Reset);
    assert_eq!(value, SheetOptions::default().to_value());
    // A float given as an integer is stored as the float it is.
    edit(&mut value, "max_turn", Edit::Set(json!(30)));
    assert!(is_default(&value, "max_turn"));
    // Reset of the whole value.
    edit(&mut value, "refine", Edit::Set(json!(true)));
    edit(&mut value, "", Edit::Reset);
    assert_eq!(value, SheetOptions::default().to_value());
}

#[test]
fn set_merges_a_struct_and_replaces_the_rest() {
    let mut value = SheetOptions::default().to_value();
    edit(&mut value, "localize.window", Edit::Set(json!(9)));
    edit(
        &mut value,
        "localize",
        Edit::Set(json!({ "sampler": "nearest" })),
    );
    assert_eq!(
        value["localize"],
        json!({ "sampler": "nearest", "window": 9, "lobes": 3 })
    );
    edit(
        &mut value,
        "start",
        Edit::Set(json!({ "kind": "at_pixel", "y": 2 })),
    );
    assert_eq!(
        value["start"],
        json!({ "kind": "at_pixel", "x": 0.0, "y": 2.0 })
    );
    edit(&mut value, "start.x", Edit::Set(json!(1.5)));
    assert_eq!(value["start"]["x"], json!(1.5));
    edit(&mut value, "weights[0]", Edit::Set(json!(1)));
    assert_eq!(value["weights"], json!([1.0]));
    edit(&mut value, "", Edit::Set(json!({ "note": "n" })));
    assert_eq!(value["note"], json!("n"));
    assert_eq!(value["localize"]["window"], json!(9));
}

#[test]
fn a_refused_edit_leaves_the_value_unchanged() {
    let schema = SheetOptions::schema();
    let original = SheetOptions::default().to_value();
    let refused = |at: &str, edit: Edit| {
        let mut value = original.clone();
        let error = apply_edit(&schema, &mut value, &path(at), edit).unwrap_err();
        assert_eq!(value, original, "the edit at {at} changed the value");
        error.to_string()
    };
    assert_eq!(
        refused("localize.window", Edit::Set(json!(0))),
        "`localize.window`: 0 is outside the range 1..=2048"
    );
    assert_eq!(
        refused("localize.window", Edit::Set(json!("big"))),
        "`localize.window`: expected an integer, got the string \"big\""
    );
    assert_eq!(
        refused("max_turn", Edit::Set(json!("inf"))),
        "`max_turn`: inf is not finite, and this field takes only finite numbers"
    );
    assert_eq!(
        refused("localize.sampler", Edit::Set(json!("cubic"))),
        "`localize.sampler`: unknown variant \"cubic\"; expected \"bilinear\", \"nearest\" or \"lanczos3\""
    );
    // A struct's object is checked key by key, and nothing of it is applied.
    assert_eq!(
        refused(
            "localize",
            Edit::Set(json!({ "sampler": "nearest", "window": 5000 }))
        ),
        "`localize.window`: 5000 is outside the range 1..=2048"
    );
    assert_eq!(
        refused("weights", Edit::Set(json!([0.5, 2.0]))),
        "`weights[1]`: 2.0 is outside the range 0.0..=1.0"
    );
    assert_eq!(
        refused("start", Edit::Set(json!({ "kind": "ring", "radius": 2 }))),
        "`start.radius`: unknown key; the keys here are `kind`, `count`, `sampler`"
    );
    assert_eq!(
        refused("start", Edit::SelectVariant("spiral".to_owned())),
        "`start.kind`: unknown variant \"spiral\"; expected \"here\", \"at_pixel\" or \"ring\""
    );
    assert_eq!(
        refused("start.x", Edit::Set(json!(1.0))),
        "`start.x`: unknown key; the keys here are `kind`"
    );
    assert_eq!(
        refused("localize.size", Edit::Reset),
        "`localize.size`: unknown key; the keys here are `sampler`, `window`, `lobes`"
    );
    assert_eq!(
        refused("weights[3]", Edit::Set(json!(0.5))),
        "`weights`: the list has 1 element, so it has no element 3"
    );
    assert_eq!(
        refused("weights", Edit::RemoveElement(1)),
        "`weights`: the list has 1 element, so it has no element 1"
    );
    assert_eq!(
        refused("refine", Edit::AddElement),
        "`refine`: this field is not a list"
    );
    assert_eq!(
        refused("refine", Edit::SetPresent(true)),
        "`refine`: this field is not an optional value"
    );
    assert_eq!(
        refused("refine", Edit::SelectVariant("here".to_owned())),
        "`refine`: this field is not a tagged variant"
    );
    assert_eq!(
        refused("refine.x", Edit::Reset),
        "`refine.x`: the value here is not a struct or a tagged variant, so it has no fields"
    );
    assert_eq!(
        refused("refine[0]", Edit::Reset),
        "`refine[0]`: the value here is not a list, so it has no elements"
    );
}

#[test]
fn select_variant_switches_to_the_new_variant_s_defaults() {
    let mut value = SheetOptions::default().to_value();
    edit(
        &mut value,
        "start",
        Edit::SelectVariant("at_pixel".to_owned()),
    );
    assert_eq!(
        value["start"],
        json!({ "kind": "at_pixel", "x": 0.0, "y": 0.0 })
    );
    edit(&mut value, "start.y", Edit::Set(json!(4.0)));
    // Choosing the variant the value has keeps its fields.
    edit(
        &mut value,
        "start",
        Edit::SelectVariant("at_pixel".to_owned()),
    );
    assert_eq!(value["start"]["y"], json!(4.0));
    edit(&mut value, "start", Edit::SelectVariant("ring".to_owned()));
    assert_eq!(
        value["start"],
        json!({ "kind": "ring", "count": 1, "sampler": "bilinear" })
    );
    edit(&mut value, "start", Edit::SelectVariant("here".to_owned()));
    assert_eq!(value["start"], json!({ "kind": "here" }));
}

#[test]
fn optional_and_list_edits() {
    let schema = SheetOptions::schema();
    let mut value = SheetOptions::default().to_value();
    edit(&mut value, "seed", Edit::SetPresent(true));
    assert_eq!(value["seed"], json!(0));
    edit(&mut value, "seed", Edit::Set(json!(42)));
    // Setting a set optional keeps its value.
    edit(&mut value, "seed", Edit::SetPresent(true));
    assert_eq!(value["seed"], json!(42));
    let sheet = Sheet::build(&schema, &value);
    let RowContent::Optional { inner: Some(inner) } = &row(&sheet, "seed").content else {
        panic!("expected a set optional");
    };
    assert_eq!(inner.value, json!(42));
    assert_eq!(inner.path, path("seed"));
    edit(&mut value, "seed", Edit::SetPresent(false));
    assert_eq!(value["seed"], Value::Null);
    edit(&mut value, "seed", Edit::Set(json!(7)));
    assert_eq!(value["seed"], json!(7));
    edit(&mut value, "seed", Edit::Set(Value::Null));
    assert_eq!(value["seed"], Value::Null);

    edit(&mut value, "weights", Edit::AddElement);
    edit(&mut value, "weights[1]", Edit::Set(json!(0.75)));
    edit(&mut value, "weights", Edit::AddElement);
    assert_eq!(value["weights"], json!([0.5, 0.75, 0.0]));
    edit(&mut value, "weights", Edit::RemoveElement(0));
    assert_eq!(value["weights"], json!([0.75, 0.0]));
    // An element has no default, so it cannot be reset; its list can.
    let error = apply_edit(&schema, &mut value, &path("weights[1]"), Edit::Reset).unwrap_err();
    assert_eq!(
        error.to_string(),
        "`weights[1]`: a list element has no default; set it, or remove it from its list"
    );
    assert_eq!(value["weights"], json!([0.75, 0.0]));
    edit(&mut value, "weights", Edit::Reset);
    assert_eq!(value["weights"], json!([0.5]));
}

/// A condition whose path goes into a sibling struct that has no such
/// field: the derive sees only the first name, so `check_conditions` finds
/// the rest.
#[derive(Debug, Clone, Default, PartialEq, Params)]
struct BadCondition {
    localize: LocalizeOptions,
    #[param(show_if = "localize.nope == x")]
    a: u32,
}

/// A condition that tests a variant the enum does not have.
#[derive(Debug, Clone, Default, PartialEq, Params)]
struct BadVariantCondition {
    sampler: Sampler,
    #[param(show_if = "sampler == cubic")]
    a: u32,
}

/// A bool-form condition on a field inside a sibling struct that is not a
/// bool, which the derive cannot see.
#[derive(Debug, Clone, Default, PartialEq, Params)]
struct NotBoolCondition {
    localize: LocalizeOptions,
    #[param(show_if = "localize.window")]
    a: u32,
}

#[test]
fn check_conditions_refuses_a_condition_it_cannot_read() {
    let error = BadCondition::schema().check_conditions().unwrap_err();
    assert_eq!(error.path().to_string(), "a");
    assert_eq!(
        error.to_string(),
        "`a`: `show_if`: `localize.nope`: `nope` is not a field"
    );
    assert_eq!(
        BadVariantCondition::schema()
            .check_conditions()
            .unwrap_err()
            .to_string(),
        "`a`: `show_if`: `sampler` has no variant `cubic`; its variants are bilinear, nearest, lanczos3"
    );
    assert_eq!(
        NotBoolCondition::schema()
            .check_conditions()
            .unwrap_err()
            .to_string(),
        "`a`: `show_if`: `localize.window` is not a bool, so the condition needs `== value`"
    );
    // A condition nested in a struct field is checked too, with its path.
    #[derive(Debug, Clone, Default, PartialEq, Params)]
    struct Outer {
        inner: BadVariantCondition,
    }
    assert_eq!(
        Outer::schema()
            .check_conditions()
            .unwrap_err()
            .path()
            .to_string(),
        "inner.a"
    );
    // A row whose condition cannot be read is shown.
    let sheet = Sheet::build(&BadCondition::schema(), &BadCondition::default().to_value());
    assert!(!row(&sheet, "a").hidden);
}

#[test]
fn a_variant_field_is_optional_on_the_wire() {
    let options = SheetOptions::from_value(&json!({ "start": { "kind": "ring", "count": 3 } }));
    assert_eq!(
        options.unwrap().start,
        Start::Ring {
            count: 3,
            sampler: Sampler::Bilinear
        }
    );
    let schema = SheetOptions::schema().to_json_schema();
    let ring = &schema["properties"]["start"]["oneOf"][2];
    assert_eq!(ring["required"], json!(["kind"]));
    assert_eq!(ring["properties"]["sampler"]["default"], json!("bilinear"));
    let options = SheetOptions::from_value(&json!({ "start": { "kind": "ring" } })).unwrap();
    assert_eq!(
        options.start,
        Start::Ring {
            count: 1,
            sampler: Sampler::Bilinear
        }
    );
    assert_eq!(ring["properties"]["count"]["default"], json!(1));
}

#[test]
fn every_test_struct_s_defaults_fit_their_fields() {
    assert_eq!(SheetOptions::schema().check_defaults(), Ok(()));
    assert_eq!(LocalizeOptions::schema().check_defaults(), Ok(()));
    assert_eq!(BadCondition::schema().check_defaults(), Ok(()));
    assert_eq!(BadVariantCondition::schema().check_defaults(), Ok(()));
    assert_eq!(NotBoolCondition::schema().check_defaults(), Ok(()));
    assert_eq!(F32Options::schema().check_defaults(), Ok(()));
    assert_eq!(SheetOptions::schema().check_conditions(), Ok(()));
    assert_eq!(F32Options::schema().check_conditions(), Ok(()));
}

/// A tagged variant whose field's `Default`, 0, is outside its range.
#[derive(Debug, Clone, PartialEq, Params)]
enum Spread {
    Point,
    Ring {
        #[param(range = 1..=16)]
        count: u8,
    },
}

/// A struct whose `Default` breaks a range, and that holds `Spread` in a
/// list.
#[derive(Debug, Clone, Default, PartialEq, Params)]
struct BadDefaults {
    spreads: Vec<Spread>,
    #[param(range = 1..)]
    n: u32,
}

#[test]
fn check_defaults_refuses_a_default_outside_its_range() {
    let error = BadDefaults::schema().check_defaults().unwrap_err();
    assert_eq!(
        error.to_string(),
        "`spreads.count`: 0 is outside the range 1..=16"
    );
    // A struct field's default is checked too.
    #[derive(Debug, Clone, Default, PartialEq, Params)]
    struct StructDefault {
        #[param(range = 1..)]
        n: u32,
    }
    assert_eq!(
        StructDefault::schema()
            .check_defaults()
            .unwrap_err()
            .to_string(),
        "`n`: 0 is outside the range 1.."
    );
    // And a nested struct's, at its path.
    #[derive(Debug, Clone, Default, PartialEq, Params)]
    struct Outer {
        inner: StructDefault,
    }
    assert_eq!(
        Outer::schema()
            .check_defaults()
            .unwrap_err()
            .path()
            .to_string(),
        "inner.n"
    );
}

#[derive(Debug, Clone, PartialEq, Params)]
struct F32Options {
    gain: f32,
}

impl Default for F32Options {
    fn default() -> Self {
        Self { gain: 0.1 }
    }
}

#[test]
fn a_set_f32_is_stored_as_the_f32_it_reads_as() {
    let schema = F32Options::schema();
    let mut value = F32Options::default().to_value();
    let gain = path("gain");
    apply_edit(&schema, &mut value, &gain, Edit::Set(json!(0.1))).unwrap();
    assert_eq!(
        row(&Sheet::build(&schema, &value), "gain").is_default,
        Some(true)
    );
    apply_edit(&schema, &mut value, &gain, Edit::Set(json!(0.1234567891))).unwrap();
    assert_eq!(value["gain"], json!(0.12345679));
    // What the sheet stored is what the struct holds.
    let read_back = F32Options::from_value(&value).unwrap().to_value();
    assert_eq!(read_back, value);
    // A finite number past `f32`'s range is refused.
    let error = apply_edit(&schema, &mut value, &gain, Edit::Set(json!(1e39))).unwrap_err();
    assert!(matches!(error.kind(), ParamsErrorKind::OutOfRange { .. }));
}

/// A point in a list, whose fields have defaults of their own type.
#[derive(Debug, Clone, PartialEq, Params)]
struct Point {
    #[param(range = 0.0..)]
    x: f64,
}

impl Default for Point {
    fn default() -> Self {
        Self { x: 2.0 }
    }
}

/// A struct whose own `Default` breaks its field's range.
#[derive(Debug, Clone, Default, PartialEq, Params)]
struct BrokenDefault {
    #[param(range = 1..)]
    n: u32,
}

/// Lists and optionals whose ranges leave out zero.
#[derive(Debug, Clone, PartialEq, Params)]
struct RangedNew {
    #[param(range = 1..)]
    counts: Vec<u32>,
    #[param(range = 0.5..=1.0)]
    scale: Option<f64>,
    #[param(range = ..0)]
    below: Vec<i32>,
    #[param(range = ..-2.5)]
    far_below: Vec<f64>,
    #[param(range = -1.0..0.0)]
    negative: Option<f64>,
    #[param(range = 0.7..=1.0)]
    narrow: Vec<f32>,
    points: Vec<Point>,
    broken: Vec<BrokenDefault>,
}

impl Default for RangedNew {
    fn default() -> Self {
        Self {
            counts: vec![3],
            scale: None,
            below: Vec::new(),
            far_below: Vec::new(),
            negative: None,
            narrow: Vec::new(),
            points: Vec::new(),
            broken: Vec::new(),
        }
    }
}

#[test]
fn a_new_element_or_optional_value_starts_inside_the_field_s_range() {
    let schema = RangedNew::schema();
    let mut value = RangedNew::default().to_value();
    let mut apply = |at: &str, edit: Edit| apply_edit(&schema, &mut value, &path(at), edit);
    apply("counts", Edit::AddElement).unwrap();
    apply("scale", Edit::SetPresent(true)).unwrap();
    // An exclusive integer end: the largest integer below it.
    apply("below", Edit::AddElement).unwrap();
    // An exclusive float end with no start: one below the end.
    apply("far_below", Edit::AddElement).unwrap();
    // An exclusive float end with a start: the start.
    apply("negative", Edit::SetPresent(true)).unwrap();
    // An `f32` start between two `f32`s: the `f32` just above it.
    apply("narrow", Edit::AddElement).unwrap();
    assert_eq!(value["counts"], json!([3, 1]));
    assert_eq!(value["scale"], json!(0.5));
    assert_eq!(value["below"], json!([-1]));
    assert_eq!(value["far_below"], json!([-3.5]));
    assert_eq!(value["negative"], json!(-1.0));
    assert_eq!(value["narrow"], json!([0.70000005]));
    let options = RangedNew::from_value(&value).unwrap();
    assert_eq!(options.counts, [3, 1]);
    assert_eq!(options.check(), Ok(()));
}

#[test]
fn a_new_element_that_does_not_fit_is_refused() {
    let schema = RangedNew::schema();
    let original = RangedNew::default().to_value();
    let mut value = original.clone();
    let error = apply_edit(&schema, &mut value, &path("broken"), Edit::AddElement).unwrap_err();
    assert_eq!(
        error.to_string(),
        "`broken`: the new value would not fit its field: `broken.n`: 0 is outside the range 1.."
    );
    assert_eq!(value, original);
}

#[test]
fn a_list_element_and_the_rows_inside_it_have_no_default() {
    let schema = RangedNew::schema();
    let mut value = RangedNew::default().to_value();
    edit_in(&schema, &mut value, "points", Edit::AddElement);
    let sheet = Sheet::build(&schema, &value);
    for at in ["counts[0]", "points[0]", "points[0].x"] {
        let row = row(&sheet, at);
        assert_eq!((&row.default, row.is_default), (&None, None), "{at}");
    }
    // The list itself says whether it is at its default.
    assert_eq!(row(&sheet, "counts").is_default, Some(true));
    assert_eq!(row(&sheet, "points").is_default, Some(false));
    assert_eq!(value["points"], json!([{ "x": 2.0 }]));
    let error = apply_edit(&schema, &mut value, &path("points[0].x"), Edit::Reset).unwrap_err();
    assert!(matches!(error.kind(), ParamsErrorKind::CannotEdit { .. }));
    // `check_defaults` finds the element struct whose `AddElement` is refused.
    assert_eq!(
        schema.check_defaults().unwrap_err().path().to_string(),
        "broken.n"
    );
}

fn edit_in(schema: &sfmtool_params::Schema, value: &mut Value, at: &str, edit: Edit) {
    apply_edit(schema, value, &path(at), edit).unwrap_or_else(|e| panic!("edit at {at}: {e}"));
}

/// Float lists and optionals whose ranges test where a new value can land.
#[derive(Debug, Clone, Default, PartialEq, Params)]
struct FloatLimits {
    /// No `f32` is at or below -1e39, and the field takes only finite ones.
    #[param(range = ..=-1e39)]
    below_f32: Vec<f32>,
    /// Only infinity, which the field takes, is an `f32` at or above 1e39.
    #[param(range = 1e39.., allow_non_finite)]
    above_f32: Option<f32>,
    /// One below -1e20 rounds to -1e20, so the float just below it.
    #[param(range = ..-1e20)]
    far_below: Vec<f64>,
    /// -0.7 as an `f32` is above -0.7, so the `f32` just below it.
    #[param(range = -1.0..=-0.7)]
    nudged_down: Vec<f32>,
}

#[test]
fn a_new_float_is_written_as_its_field_type_writes_it() {
    let schema = FloatLimits::schema();
    assert_eq!(schema.check_defaults(), Ok(()));
    let mut value = FloatLimits::default().to_value();
    let original = value.clone();
    let error = apply_edit(&schema, &mut value, &path("below_f32"), Edit::AddElement).unwrap_err();
    assert_eq!(
        error.to_string(),
        "`below_f32`: the new value would not fit its field: `below_f32`: -1e39 is outside \
         the range -3.4028234663852886e38..=3.4028234663852886e38"
    );
    assert_eq!(value, original);
    edit_in(&schema, &mut value, "above_f32", Edit::SetPresent(true));
    edit_in(&schema, &mut value, "far_below", Edit::AddElement);
    edit_in(&schema, &mut value, "nudged_down", Edit::AddElement);
    assert_eq!(value["above_f32"], json!("inf"));
    assert_eq!(value["far_below"], json!([-1.0000000000000002e20]));
    assert_eq!(value["nudged_down"], json!([-0.70000005]));
    let options = FloatLimits::from_value(&value).unwrap();
    assert_eq!(options.above_f32, Some(f32::INFINITY));
    assert_eq!(options.nudged_down, [-0.70000005]);
}
