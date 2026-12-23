// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The op choice field type on a family of two members whose params derive
//! `Params`, as the registry of ops supplies a family: the schema, the round
//! trip through JSON, the errors by path, the JSON Schema, the defaults and
//! conditions checks, and the property sheet, its text and its edits.

use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{
    apply_edit, Edit, FieldType, OpChoice, OpChoiceMember, OpChoiceType, OpFamily, ParamPath,
    Params, ParamsErrorKind, RowContent, Sheet, ValueField,
};

/// How a plane is grown.
#[derive(Debug, Clone, PartialEq, Params)]
struct GrowOptions {
    /// Side of the first window.
    #[param(range = 1..=64, unit = "px")]
    window: u32,
    /// Report a wider plane.
    #[param(advanced)]
    wide: bool,
}

impl Default for GrowOptions {
    fn default() -> Self {
        Self {
            window: 7,
            wide: false,
        }
    }
}

/// How the flow is read.
#[derive(Debug, Clone, PartialEq, Params)]
struct FlowOptions {
    /// Rounds of the flow.
    #[param(range = 1..=8)]
    rounds: u32,
}

impl Default for FlowOptions {
    fn default() -> Self {
        Self { rounds: 3 }
    }
}

/// The family: two members, the second the default.
struct Normals;

impl OpFamily for Normals {
    fn choice_type() -> OpChoiceType {
        OpChoiceType {
            family: "normals",
            default: "flow",
            members: vec![
                OpChoiceMember {
                    id: "grow",
                    label: "Grow",
                    doc: "Grow a plane.",
                    good_for: "Far starts. Cheap.",
                    params: GrowOptions::schema(),
                },
                OpChoiceMember {
                    id: "flow",
                    label: "Flow",
                    doc: "Read the flow.",
                    good_for: "One point.",
                    params: FlowOptions::schema(),
                },
            ],
        }
    }
}

/// A settings struct with an op choice, as Refine All Normals holds one.
#[derive(Debug, Clone, PartialEq, Default, Params)]
struct RefineOptions {
    /// The step each point gets.
    normal: OpChoice<Normals>,
    /// Shown only for the grow member.
    #[param(show_if = "normal == grow")]
    keep_going: bool,
}

#[test]
fn the_default_is_the_family_s_default_member_at_its_defaults() {
    let options = RefineOptions::default();
    assert_eq!(options.normal.op(), "flow");
    assert_eq!(options.normal.params(), &json!({ "rounds": 3 }));
    assert_eq!(
        options.to_value(),
        json!({ "normal": { "op": "flow", "params": {} }, "keep_going": false })
    );
}

#[test]
fn the_schema_lists_the_members_with_their_schemas() {
    let schema = RefineOptions::schema();
    let field = schema.field("normal").unwrap();
    let FieldType::OpChoice(choice) = &field.field_type else {
        panic!("an op choice field");
    };
    assert_eq!(choice.family, "normals");
    assert_eq!(choice.default, "flow");
    assert_eq!(choice.ids(), ["grow", "flow"]);
    assert_eq!(choice.member("grow").unwrap().params, GrowOptions::schema());
    assert_eq!(field.default, json!({ "op": "flow", "params": {} }));
    schema.check_defaults().unwrap();
    schema.check_conditions().unwrap();
    assert_eq!(
        field.field_type.to_json()["members"][0],
        json!({
            "id": "grow",
            "label": "Grow",
            "doc": "Grow a plane.",
            "good_for": "Far starts. Cheap.",
            "fields": GrowOptions::schema().to_json(),
        })
    );
    assert_eq!(field.field_type.to_json()["type"], "op_choice");
}

#[test]
fn a_value_round_trips_and_missing_params_take_the_member_s_defaults() {
    let options = RefineOptions::from_value(&json!({
        "normal": { "op": "grow", "params": { "window": 9 } }
    }))
    .unwrap();
    assert_eq!(options.normal.op(), "grow");
    assert_eq!(
        options.normal.params(),
        &json!({ "window": 9, "wide": false })
    );
    assert_eq!(
        RefineOptions::from_value(&options.to_value()).unwrap(),
        options
    );
    let bare = RefineOptions::from_value(&json!({ "normal": { "op": "grow" } })).unwrap();
    assert_eq!(bare.normal.params(), &GrowOptions::default().to_value());
    // A Rust caller builds one with `new`, which checks it the same way.
    let built = OpChoice::<Normals>::new("grow", json!({ "window": 9 })).unwrap();
    assert_eq!(built, options.normal);
}

/// A param given at its default is told apart from one left out, also in the
/// value written and read back, for an op that does something else when a
/// param is given.
#[test]
fn a_param_given_at_its_default_is_kept_as_given() {
    let read = |params: Value| OpChoice::<Normals>::new("grow", params).unwrap();
    let (given, left_out) = (read(json!({ "window": 7 })), read(json!({})));
    assert_eq!(given.params(), left_out.params());
    assert_eq!(given.given(), &json!({ "window": 7 }));
    assert_eq!(left_out.given(), &json!({}));
    assert_ne!(given, left_out);
    let options = RefineOptions {
        normal: given,
        ..Default::default()
    };
    let again = RefineOptions::from_value(&options.to_value()).unwrap();
    assert_eq!(again, options);
    assert_eq!(again.normal.given(), &json!({ "window": 7 }));
}

#[test]
fn a_bad_op_choice_is_refused_with_its_path() {
    let error_of = |value: Value| RefineOptions::from_value(&value).unwrap_err();

    let error = error_of(json!({ "normal": { "op": "guess" } }));
    assert_eq!(error.path().to_string(), "normal.op");
    assert_eq!(
        error.to_string(),
        "`normal.op`: unknown op \"guess\"; expected \"grow\" or \"flow\""
    );

    let error = error_of(json!({ "normal": { "params": {} } }));
    assert_eq!(error.path().to_string(), "normal");
    assert!(matches!(error.kind(), ParamsErrorKind::MissingOp { .. }));

    let error = error_of(json!({ "normal": { "op": "grow", "params": { "window": 0 } } }));
    assert_eq!(error.path().to_string(), "normal.params.window");
    assert!(matches!(error.kind(), ParamsErrorKind::OutOfRange { .. }));

    // A param of the other member is not one of this member's.
    let error = error_of(json!({ "normal": { "op": "grow", "params": { "rounds": 2 } } }));
    assert_eq!(error.path().to_string(), "normal.params.rounds");
    assert!(matches!(error.kind(), ParamsErrorKind::UnknownKey { .. }));

    let error = error_of(json!({ "normal": { "op": "flow", "extra": 1 } }));
    assert_eq!(error.path().to_string(), "normal.extra");

    let error = OpChoice::<Normals>::new("flow", json!({ "rounds": 9 })).unwrap_err();
    assert_eq!(error.path().to_string(), "params.rounds");
}

/// The schema a caller loads whole lists the members with what each is good
/// for, and holds none of their settings.
#[test]
fn the_json_schema_lists_the_members_and_not_their_settings() {
    let schema = RefineOptions::schema().to_json_schema("Ask for them.");
    assert_eq!(
        schema["properties"]["normal"],
        json!({
            "type": "object",
            "properties": {
                "op": {
                    "type": "string",
                    "enum": ["grow", "flow"],
                    "description": "grow: Far starts. Cheap.\nflow: One point.",
                },
                "params": {
                    "type": "object",
                    "description": "The settings of op. One left out, or params itself, takes \
                                    the default of op. Ask for them.",
                },
            },
            "additionalProperties": false,
            "required": ["op"],
            "description": "The step each point gets.",
            "default": { "op": "flow", "params": {} },
        })
    );
}

#[test]
fn the_sheet_shows_the_member_s_params_under_the_choice() {
    let schema = RefineOptions::schema();
    let mut value = RefineOptions::default().to_value();
    let sheet = Sheet::build(&schema, &value);
    assert_eq!(
        sheet.to_text(),
        "\
Normal: flow
  Rounds: 3
Keep going: false [hidden]
"
    );
    let RowContent::OpChoice {
        choices, selected, ..
    } = &sheet.root.rows[0].content
    else {
        panic!("an op choice row");
    };
    assert_eq!(choices.len(), 2);
    assert_eq!((choices[0].name, choices[0].label), ("grow", "Grow"));
    assert_eq!(choices[1].good_for, "One point.");
    assert_eq!(*selected, Some(1));

    // Selecting a member resets the params to that member's defaults.
    let normal = ParamPath::root().key("normal");
    apply_edit(&schema, &mut value, &normal, Edit::SelectOp("grow".into())).unwrap();
    assert_eq!(value["normal"], json!({ "op": "grow", "params": {} }));
    // Editing a member's param, by its path under `params`.
    let window = normal.key("params").key("window");
    apply_edit(&schema, &mut value, &window, Edit::Set(json!(12))).unwrap();
    assert_eq!(
        Sheet::build(&schema, &value).to_text(),
        "\
Normal: grow [changed]
  Window: 12 px [changed]
  Advanced
    Wide: false
Keep going: false
"
    );
    // Selecting the member it names keeps its params; another resets them.
    apply_edit(&schema, &mut value, &normal, Edit::SelectOp("grow".into())).unwrap();
    assert_eq!(value["normal"]["params"]["window"], 12);
    apply_edit(&schema, &mut value, &normal, Edit::SelectOp("flow".into())).unwrap();
    apply_edit(&schema, &mut value, &normal, Edit::SelectOp("grow".into())).unwrap();
    assert_eq!(value["normal"]["params"], json!({}));

    // A param out of its range, an unknown member and an edit of `op` are
    // refused, and the value is left as it was.
    let before = value.clone();
    let error = apply_edit(&schema, &mut value, &window, Edit::Set(json!(65))).unwrap_err();
    assert_eq!(error.path().to_string(), "normal.params.window");
    let error = apply_edit(&schema, &mut value, &normal, Edit::SelectOp("x".into())).unwrap_err();
    assert_eq!(error.path().to_string(), "normal.op");
    let op = normal.key("op");
    let error = apply_edit(&schema, &mut value, &op, Edit::Set(json!("flow"))).unwrap_err();
    assert!(matches!(error.kind(), ParamsErrorKind::CannotEdit { .. }));
    assert_eq!(value, before);

    // A reset of the params gives the member's defaults.
    apply_edit(&schema, &mut value, &normal.key("params"), Edit::Reset).unwrap();
    assert_eq!(value["normal"]["params"], json!({}));
    // A reset of the whole field gives the family's default member.
    apply_edit(&schema, &mut value, &normal, Edit::Reset).unwrap();
    assert_eq!(value["normal"]["op"], "flow");
    assert_eq!(
        RefineOptions::from_value(&value).unwrap(),
        RefineOptions::default()
    );
}

#[test]
fn a_sheet_of_a_value_naming_no_member_says_so() {
    let schema = RefineOptions::schema();
    let value = json!({ "normal": { "op": "guess", "params": {} } });
    let sheet = Sheet::build(&schema, &value);
    let problems = sheet.problems();
    assert_eq!(problems.len(), 1);
    assert_eq!(problems[0].path().to_string(), "normal.op");
    assert!(sheet
        .to_text()
        .starts_with("Normal: ? [changed] [! `normal.op`: unknown op"));
}

#[test]
fn an_op_choice_writes_and_reads_through_its_field_traits() {
    let choice = OpChoice::<Normals>::new("flow", json!({ "rounds": 5 })).unwrap();
    let written = choice.to_field_value();
    assert_eq!(written, json!({ "op": "flow", "params": { "rounds": 5 } }));
    let FieldType::OpChoice(OpChoiceType { members, .. }) = OpChoice::<Normals>::field_type()
    else {
        panic!("an op choice");
    };
    assert_eq!(members.len(), 2);
}

/// How far a view is moved.
#[derive(Debug, Clone, PartialEq, Params)]
struct ReachOptions {
    #[param(range = 1..=64)]
    near: u32,
    far: u32,
}

impl Default for ReachOptions {
    fn default() -> Self {
        Self { near: 1, far: 9 }
    }
}

#[derive(Debug, Clone, PartialEq, Params)]
enum Shape {
    #[param(good_for = "Edges.")]
    Round {
        sigma: f64,
        width: f64,
    },
    Square,
}

#[derive(Debug, Clone, PartialEq, Params)]
struct WalkOptions {
    steps: u32,
    reach: ReachOptions,
    shape: Shape,
    pause: Option<ReachOptions>,
    radii: Vec<f64>,
}

impl Default for WalkOptions {
    fn default() -> Self {
        Self {
            steps: 4,
            reach: ReachOptions { near: 2, far: 9 },
            shape: Shape::Round {
                sigma: 0.5,
                width: 3.0,
            },
            pause: Some(ReachOptions::default()),
            radii: vec![1.0, 2.0],
        }
    }
}

struct Walks;

impl OpFamily for Walks {
    fn choice_type() -> OpChoiceType {
        OpChoiceType {
            family: "walk",
            default: "walk",
            members: vec![OpChoiceMember {
                id: "walk",
                label: "Walk",
                doc: "",
                good_for: "Everything.",
                params: WalkOptions::schema(),
            }],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Params)]
struct TripOptions {
    walk: OpChoice<Walks>,
}

/// The dotted path `at` under the params of `TripOptions`' op choice.
fn walk_path(at: &str) -> ParamPath {
    at.split('.')
        .fold(ParamPath::root().key("walk").key("params"), |path, key| {
            path.key(key)
        })
}

/// An edit of a param adds the one key it names, from the empty params: a
/// nested struct's object holds only the field edited, and what is read whole,
/// an optional value and a tagged variant, is written whole from the default it
/// stood at. A list grows from its default's elements.
#[test]
fn an_edit_of_a_param_gives_only_that_param() {
    let schema = TripOptions::schema();
    for (at, edit, expected) in [
        ("steps", Edit::Set(json!(4)), json!({ "steps": 4 })),
        (
            "reach.near",
            Edit::Set(json!(5)),
            json!({ "reach": { "near": 5 } }),
        ),
        (
            "reach",
            Edit::Set(json!({ "far": 5 })),
            json!({ "reach": { "far": 5 } }),
        ),
        (
            "shape.sigma",
            Edit::Set(json!(0.7)),
            json!({ "shape": { "kind": "round", "sigma": 0.7, "width": 3.0 } }),
        ),
        (
            "pause.near",
            Edit::Set(json!(5)),
            json!({ "pause": { "near": 5, "far": 9 } }),
        ),
        (
            "radii",
            Edit::AddElement,
            json!({ "radii": [1.0, 2.0, 0.0] }),
        ),
        ("radii", Edit::RemoveElement(0), json!({ "radii": [2.0] })),
    ] {
        let mut value = TripOptions::default().to_value();
        apply_edit(&schema, &mut value, &walk_path(at), edit).unwrap();
        assert_eq!(value["walk"]["params"], expected, "{at}");
        let read = TripOptions::from_value(&value).unwrap();
        assert_eq!(read.walk.given(), &expected, "{at}");
    }
    let mut value = TripOptions::default().to_value();
    let first = walk_path("radii").index(0);
    apply_edit(&schema, &mut value, &first, Edit::Set(json!(7))).unwrap();
    assert_eq!(value["walk"]["params"], json!({ "radii": [7.0, 2.0] }));
}

/// A reset of a param removes its key, and the group the removal empties; one
/// of a field inside a variant, which is written whole, sets the default. A
/// reset of a param that is not given changes nothing.
#[test]
fn a_reset_of_a_param_removes_its_key() {
    let schema = TripOptions::schema();
    let mut value = TripOptions::default().to_value();
    let untouched = value.clone();
    apply_edit(&schema, &mut value, &walk_path("reach.near"), Edit::Reset).unwrap();
    assert_eq!(value, untouched);

    let set = |value: &mut Value, at: &str, to: Value| {
        apply_edit(&schema, value, &walk_path(at), Edit::Set(to)).unwrap();
    };
    set(&mut value, "reach.near", json!(5));
    set(&mut value, "reach.far", json!(6));
    set(&mut value, "shape.sigma", json!(0.7));
    apply_edit(&schema, &mut value, &walk_path("reach.near"), Edit::Reset).unwrap();
    apply_edit(&schema, &mut value, &walk_path("shape.sigma"), Edit::Reset).unwrap();
    assert_eq!(
        value["walk"]["params"],
        json!({
            "reach": { "far": 6 },
            "shape": { "kind": "round", "sigma": 0.5, "width": 3.0 },
        })
    );
    apply_edit(&schema, &mut value, &walk_path("reach.far"), Edit::Reset).unwrap();
    apply_edit(&schema, &mut value, &walk_path("shape"), Edit::Reset).unwrap();
    assert_eq!(value, untouched);
}

/// A param given at its default is marked as changed, and one left out is not,
/// with the groups that hold them.
#[test]
fn a_row_of_a_param_says_whether_it_is_given() {
    let schema = TripOptions::schema();
    let mut value = TripOptions::default().to_value();
    assert_eq!(
        Sheet::build(&schema, &value)
            .to_text()
            .matches("[changed]")
            .count(),
        0
    );
    apply_edit(
        &schema,
        &mut value,
        &walk_path("reach.near"),
        Edit::Set(json!(2)),
    )
    .unwrap();
    assert_eq!(
        Sheet::build(&schema, &value).to_text(),
        "\
Walk: walk [changed]
  Steps: 4
  Reach [changed]
    Near: 2 [changed]
    Far: 9
  Shape: round
    Sigma: 0.5
    Width: 3.0
  Pause
    Near: 1
    Far: 9
  Radii: 2 elements
    [0]: 1.0
    [1]: 2.0
"
    );
}
