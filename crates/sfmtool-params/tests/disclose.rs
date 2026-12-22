// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The settings of one alternative of a choice: what the reply holds, how a
//! nested choice is opened from it, and what is refused.

use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{
    choice_settings, FieldType, OpChoiceMember, OpChoiceType, OpFamily, Params, ParamsError,
};

/// How a tile is weighted.
#[derive(Debug, Clone, PartialEq, Params)]
enum Window {
    /// Every sample the same.
    Uniform,
    /// A Gaussian.
    #[param(good_for = "A sharp centre.")]
    Gaussian {
        /// Its sigma.
        #[param(default = 0.5, range = 0.0..)]
        sigma: f64,
    },
}

#[derive(Debug, Clone, PartialEq, Params)]
struct Tile {
    /// Side, see [`Self::window`].
    #[param(range = 1..=64, unit = "px")]
    side: u32,
    window: Window,
}

impl Default for Tile {
    fn default() -> Self {
        Self {
            side: 7,
            window: Window::Gaussian { sigma: 0.75 },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Params)]
struct GrowOptions {
    /// The tile.
    tile: Tile,
    /// A second tile.
    second: Option<Tile>,
    windows: Vec<Window>,
}

struct Steps;

impl OpFamily for Steps {
    fn choice_type() -> OpChoiceType {
        OpChoiceType {
            family: "steps",
            default: "grow",
            members: vec![OpChoiceMember {
                id: "grow",
                label: "Grow",
                doc: "Grow a plane.",
                good_for: "Far starts.",
                params: GrowOptions::schema(),
            }],
        }
    }
}

fn open(setting: &str, choice: &str) -> Result<Value, ParamsError> {
    let step = FieldType::OpChoice(Steps::choice_type());
    choice_settings(&[("step", step)], setting, choice)
}

fn keys(reply: &Value) -> Vec<&str> {
    reply["settings"]
        .as_array()
        .expect("a list")
        .iter()
        .map(|row| row["key"].as_str().expect("a key"))
        .collect()
}

#[test]
fn an_alternative_s_settings_are_listed_with_what_each_takes() {
    let reply = open("step", "grow").expect("it opens");
    for (key, says) in [
        ("label", "Grow"),
        ("description", "Grow a plane."),
        ("good_for", "Far starts."),
        ("path", "step.params"),
    ] {
        assert_eq!(reply[key], json!(says), "{key}");
    }
    assert_eq!(
        keys(&reply),
        [
            "tile.side",
            "tile.window",
            "second",
            "second.side",
            "second.window",
            "windows",
        ]
    );
    let rows = &reply["settings"];
    assert_eq!(
        rows[0],
        json!({
            "key": "tile.side",
            "type": "integer",
            "minimum": 1,
            "maximum": 64,
            "description": "Side, see `window`.",
            "default": 7,
            "unit": "px",
        })
    );
    assert_eq!(rows[2]["default"], json!(null));
    assert_eq!(rows[3]["only_when"], json!("second is an object"));
    // A choice inside lists its alternatives and none of their settings.
    assert_eq!(
        rows[1]["default"],
        json!({ "kind": "gaussian", "sigma": 0.75 })
    );
    assert_eq!(
        rows[1]["alternatives"],
        json!([
            {
                "name": "uniform",
                "good_for": "Every sample the same.",
                "setting": "step.params.tile.window",
                "choice": "grow.uniform",
            },
            {
                "name": "gaussian",
                "good_for": "A sharp centre.",
                "setting": "step.params.tile.window",
                "choice": "grow.gaussian",
            },
        ])
    );
}

/// Every `setting` and `choice` a reply states opens that alternative, one in
/// a group that is off and one in a list among them.
#[test]
fn a_nested_choice_opens_with_the_words_the_reply_gives() {
    let reply = open("step", "grow").expect("it opens");
    let mut opened = 0;
    for row in reply["settings"].as_array().expect("a list") {
        for alternative in row["alternatives"].as_array().into_iter().flatten() {
            let word = |key: &str| alternative[key].as_str().expect("a string");
            let inner = open(word("setting"), word("choice")).expect("it opens");
            let expected: &[&str] = if word("name") == "gaussian" {
                &["sigma"]
            } else {
                &[]
            };
            assert_eq!(keys(&inner), expected);
            assert_eq!(inner["path"], alternative["setting"]);
            opened += 1;
        }
    }
    assert_eq!(opened, 6);
    // The defaults are those of the place: the tile's own sigma is 0.75, and a
    // list's new element has the variant's.
    let sigma = |setting| {
        open(setting, "grow.gaussian").expect("it opens")["settings"][0]["default"].clone()
    };
    assert_eq!(sigma("step.params.tile.window"), json!(0.75));
    assert_eq!(sigma("step.params.windows"), json!(0.5));
}

#[test]
fn a_group_of_an_alternative_is_opened_by_its_path() {
    let reply = open("step.params.tile", "grow").expect("it opens");
    assert_eq!(keys(&reply), ["side", "window"]);
    assert_eq!(reply["path"], json!("step.params.tile"));
    assert_eq!(reply["description"], json!("The tile."));
}

#[test]
fn a_name_that_is_none_is_refused_with_the_names_there_are() {
    for (setting, choice, says) in [
        ("", "grow", "the keys here are `step`"),
        (
            "stage",
            "grow",
            "`stage`: unknown key; the keys here are `step`",
        ),
        (
            "step",
            "shrink",
            "`step.op`: unknown op \"shrink\"; expected \"grow\"",
        ),
        (
            "step",
            "",
            "`step`: missing \"op\", which names the op: \"grow\"",
        ),
        (
            "step.tile",
            "grow",
            "`step.tile`: unknown key; the keys here are `params`",
        ),
        (
            "step.params.tiles",
            "grow",
            "`step.params.tiles`: unknown key; the keys here are `tile`, `second`, `windows`",
        ),
        (
            "step.params.tile.window",
            "grow",
            "`step.params.tile.window`: missing \"kind\", which names the variant: \"uniform\"",
        ),
        (
            "step.params.tile.window",
            "grow.disk",
            "`step.params.tile.window.kind`: unknown variant \"disk\"; expected \"uniform\"",
        ),
        (
            "step.params.tile.side",
            "grow",
            "`step.params.tile.side`: one setting",
        ),
        (
            "step",
            "grow.gaussian",
            "names \"gaussian\" past the last choice",
        ),
    ] {
        let refused = open(setting, choice).expect_err(setting).to_string();
        assert!(refused.contains(says), "{setting} {choice}: {refused}");
    }
}
