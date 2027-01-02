// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! `build_patch_cover` at the wire: the settings a call states and the ones it
//! refuses, the reply of a landed run, and the refusal of a reconstruction that
//! has no keypoints.
//!
//! What a run does to the node is tested in
//! `state/edits/run_op/tests/build_patch_cover.rs`, whose fixture these use.

use super::*;
use crate::state::edits::{gap_state, ConfiguredOp};

const TOOL: &str = "build_patch_cover";

fn parse(args: Value) -> Result<Command, ToolError> {
    tools::parse(TOOL, args.as_object())
}

/// A setting the call states reaches the op, and one out of its range, refused by
/// the op's own check or unknown is refused at the parse.
#[test]
fn a_call_s_settings_reach_the_op() {
    let params = json!({ "min_zncc": 0.7, "recentre": false, "stop_share": 0 });
    let mut args = params.clone();
    args["reconstruction_label"] = json!("demo");
    let expected = Command::RunOp {
        reconstruction_label: "demo".to_string(),
        op: ConfiguredOp::new(&sfmtool_ops::BuildPatchCover, params).expect("taken"),
    };
    assert_eq!(parse(args).expect("a well-formed call"), expected);
    for (name, bad, words) in [
        ("min_observations", json!(1), "min_observations"),
        ("min_zncc", json!(1.0), "above 0 and under 1"),
        ("report", json!("cover.json"), "report"),
    ] {
        let refused = parse(json!({ "reconstruction_label": "demo", name: bad }));
        let refused = refused.expect_err(name).to_string();
        assert!(refused.contains(words), "{refused}");
    }
}

/// The reply is the version the run made, the sentence and the counts, with the
/// count of the starts and not the starts. `get_op_values` gives the same values,
/// and `undo` brings the points back.
#[test]
fn the_reply_has_the_version_and_the_counts() {
    let (mut state, _) = gap_state();
    state.window = Some(FakeWindow::default().info());
    let mut viewer = Viewer3D::new();
    let node = json!({ "reconstruction_label": "demo" });
    let command = parse(node.clone()).expect("a well-formed call");
    let pending = match agent(&mut state, &mut viewer, command) {
        Outcome::Deferred(super::super::Deferred::Background(pending)) => pending,
        _ => panic!("the run must defer"),
    };
    assert_eq!(pending.operation_name, "Build patch cover");
    state.finish_background_tasks();
    let reply = super::super::edit::background_reply(&state, &pending);
    let Ok(ToolOutput::Json(reply)) = reply.expect("it finished") else {
        panic!("the run was refused");
    };

    let patches = state.scene[0].point_count();
    assert_eq!(reply["changed"], json!(true), "{reply}");
    assert_eq!(reply["label"], json!("Built a patch cover of demo"));
    let sentence = reply["report"].as_str().expect("the sentence");
    assert!(
        sentence.contains(" of the photographs, in the place of 3 points, from 3 starts ("),
        "{sentence}"
    );
    let values = &reply["values"];
    assert_eq!(values["patches"], json!(patches), "{reply}");
    assert_eq!(values["outcomes"]["kept"], json!(patches), "{reply}");
    assert_eq!(values["starts"], json!({ "count": 3 }), "{reply}");

    let kept = call(&mut state, &mut viewer, "get_op_values", node.clone());
    assert_eq!(kept["op"], json!(TOOL), "{kept}");
    assert_eq!(&kept["values"], values, "{kept}");

    call(&mut state, &mut viewer, "undo", node);
    assert_eq!(state.scene[0].point_count(), 3);
}

/// A reconstruction whose observations are `.sift` features is refused at once, in
/// words that say what to do, and nothing starts.
#[test]
fn a_sift_files_reconstruction_is_refused() {
    let recon = crate::test_support::without_inline_keypoints(SfmrReconstruction::demo(8));
    let mut state = AppState::new();
    state.append_node(SceneNode::demo(recon));
    state.window = Some(FakeWindow::default().info());
    let mut viewer = Viewer3D::new();
    let args = json!({ "reconstruction_label": "demo" });
    let refusal = refused_call(&mut state, &mut viewer, TOOL, args).to_string();
    assert!(
        refusal.contains("Build patch cover of demo refused: A patch cover needs an")
            && refusal.contains("convert it to embedded patches first"),
        "{refusal}"
    );
    assert!(state.running_tasks().next().is_none());
    assert_eq!(state.scene[0].history.versions().len(), 1);
}
