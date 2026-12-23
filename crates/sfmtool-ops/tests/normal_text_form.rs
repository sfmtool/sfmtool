// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The text form of the `track_normal` op choice, which `sfm xform
//! --refine-normals` takes, read to the configured steps. The text form of
//! every field type is tested in `sfmtool-params`.

use sfmtool_core::bench::{
    GrownPlaneNormalOptions, MaskedPlaneNormalOptions, MaskedPlaneStart, PairwiseFlowNormalOptions,
    TrackNormal,
};
use sfmtool_ops::TrackNormalFamily;
use sfmtool_params::serde_json::Value;
use sfmtool_params::{OpChoice, OpFamily, ParamField, ParamPath};

fn choice_of(value: &Value) -> OpChoice<TrackNormalFamily> {
    OpChoice::from_field_value(value, &ParamPath::root()).unwrap_or_else(|e| panic!("{value}: {e}"))
}

/// The configured op `text` writes.
fn built(text: &str) -> Box<dyn TrackNormal> {
    let value = TrackNormalFamily::choice_type()
        .parse_text(text)
        .unwrap_or_else(|e| panic!("{text}: {e}"));
    TrackNormalFamily::build(&choice_of(&value)).expect("the params fit")
}

/// A member with nothing set is its step at the options struct's defaults,
/// and no text at all is the default member's.
#[test]
fn an_op_named_alone_runs_at_its_options_defaults() {
    let text = |options: &dyn TrackNormal| format!("{options:?}");
    for (id, options) in [
        ("", text(&MaskedPlaneNormalOptions::default())),
        (
            "masked_plane_normal",
            text(&MaskedPlaneNormalOptions::default()),
        ),
        (
            "grown_plane_normal",
            text(&GrownPlaneNormalOptions::default()),
        ),
        (
            "pairwise_flow_normal",
            text(&PairwiseFlowNormalOptions::default()),
        ),
    ] {
        assert_eq!(text(&*built(id)), options, "{id}");
    }
}

/// Every setting of a member is taken, and reaches the configured step; one
/// it does not have is refused by name with those it does.
#[test]
fn a_setting_reaches_the_configured_step_and_an_unknown_one_is_refused() {
    let step = built(
        "masked_plane_normal,start=given,read_half_extents=2,cell_side=6,colour_reading=on,\
         resolution=32",
    );
    let expected = MaskedPlaneNormalOptions {
        start: MaskedPlaneStart::Given,
        read_half_extents: 2.0,
        cell_side: 6,
        colour_reading: true,
        resolution: 32,
        warm_start: None,
    };
    assert_eq!(format!("{step:?}"), format!("{expected:?}"));
    assert!(step.colour_reading());
    assert!(!built("").colour_reading());
    let step = built("grown_plane_normal,resolution=32");
    let expected = GrownPlaneNormalOptions { resolution: 32 };
    assert_eq!(format!("{step:?}"), format!("{expected:?}"));

    let family = TrackNormalFamily::choice_type();
    for (text, why) in [
        (
            "grown_plane_normal,weak_turn_deg=20",
            "`weak_turn_deg`: unknown key; the keys here are `resolution`",
        ),
        (
            "masked_plane_normal,grown_plane={}",
            "`grown_plane`: unknown key; the keys here are `start`, `read_half_extents`, \
             `cell_side`, `colour_reading`, `resolution`",
        ),
    ] {
        assert_eq!(family.parse_text(text).unwrap_err().to_string(), why);
    }
}

/// A step's old name is no op, and the refusal lists the ops.
#[test]
fn an_unknown_op_is_refused_with_the_members() {
    let family = TrackNormalFamily::choice_type();
    for old in ["masked_plane", "grown_plane", "pairwise_flow"] {
        let refused = family.parse_text(old).unwrap_err().to_string();
        assert!(
            refused.starts_with(&format!("`op`: unknown op {old:?}")),
            "{refused}"
        );
        for id in family.ids() {
            assert!(refused.contains(&format!("{id:?}")), "{refused}");
        }
    }
}
