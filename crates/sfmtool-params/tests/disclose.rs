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
    /// The tile. Its side is in pixels.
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
    assert_eq!(keys(&reply), ["tile", "second", "windows",]);
    // A group is its name, the first sentence of its doc, how many settings it
    // holds and what opens it, and none of its settings.
    let rows = &reply["settings"];
    assert_eq!(
        rows[0],
        json!({
            "key": "tile",
            "type": "object",
            "description": "The tile.",
            "group": { "setting_count": 2, "setting": "step.params.tile", "choice": "grow" },
        })
    );
    assert_eq!(
        rows[1],
        json!({
            "key": "second",
            "type": ["object", "null"],
            "on_by_default": false,
            "description": "A second tile.",
            "group": { "setting_count": 2, "setting": "step.params.second", "choice": "grow" },
        })
    );
    assert_eq!(rows[2]["alternatives"][1]["choice"], json!("grow.gaussian"));
    // The group's own reply gives its settings in full.
    let tile = open("step.params.tile", "grow").expect("it opens");
    let rows = &tile["settings"];
    assert_eq!(
        rows[0],
        json!({
            "key": "side",
            "type": "integer",
            "minimum": 1,
            "maximum": 64,
            "description": "Side, see `window`.",
            "default": 7,
            "unit": "px",
        })
    );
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

/// Every setting and every alternative's settings are reached from the top by
/// the `setting` and `choice` the replies state, one in a group that is off
/// and one in a list among them, and none twice.
#[test]
fn every_setting_is_reached_by_the_words_the_replies_give() {
    let mut reached = Vec::new();
    let mut left = vec![("step".to_owned(), "grow".to_owned())];
    while let Some((setting, choice)) = left.pop() {
        let reply = open(&setting, &choice).expect("it opens");
        let path = reply["path"].as_str().expect("a path");
        for row in reply["settings"].as_array().expect("a list") {
            let key = row["key"].as_str().expect("a key");
            let opens = (row["alternatives"].as_array().into_iter().flatten())
                .chain(row["group"].is_object().then_some(&row["group"]));
            left.extend(opens.map(|opens| {
                let word = |key: &str| opens[key].as_str().expect("a string").to_owned();
                (word("setting"), word("choice"))
            }));
            if row["group"].is_null() {
                reached.push(format!("{choice} {path}.{key}"));
            }
        }
    }
    reached.sort();
    assert_eq!(
        reached,
        [
            "grow step.params.second.side",
            "grow step.params.second.window",
            "grow step.params.tile.side",
            "grow step.params.tile.window",
            "grow step.params.windows",
            "grow.gaussian step.params.second.window.sigma",
            "grow.gaussian step.params.tile.window.sigma",
            "grow.gaussian step.params.windows.sigma",
        ]
    );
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
    assert_eq!(
        reply["description"],
        json!("The tile. Its side is in pixels.")
    );
    assert!(reply["only_when"].is_null());
    // One that can be off says when its settings count, and so does what is
    // opened below it.
    let off = "step.params.second";
    for (setting, choice) in [
        (off.to_owned(), "grow"),
        (format!("{off}.window"), "grow.gaussian"),
    ] {
        let reply = open(&setting, choice).expect("it opens");
        assert_eq!(reply["only_when"], json!(format!("{off} is an object")));
    }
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
