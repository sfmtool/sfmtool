// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use sfmtool_core::bench::MaskedPlaneNormalOptions;
use sfmtool_ops::{registry, MaskedPlaneNormal};
use sfmtool_params::serde_json::json;

use super::NormalStep;
use crate::bench::SplitSettings;

/// Every member of the family has its own names and its own operation, in the
/// words the Action Log and the version labels have used for the steps.
#[test]
fn every_member_of_the_family_has_its_names_and_its_operation() {
    let mut operations = Vec::new();
    for member in registry::TRACK_NORMAL {
        let step = NormalStep {
            op: member.op.id(),
            params: member.op.params_schema().default_value(),
        };
        let (noun, label, operation) = match member.op.id() {
            "grown_plane_normal" => (
                "grown-plane normal",
                "Grown-plane normal of a",
                "Grown plane normal",
            ),
            "pairwise_flow_normal" => (
                "pairwise-flow normal",
                "Pairwise-flow normal of a",
                "Pairwise flow normal",
            ),
            "masked_plane_normal" => (
                "masked-plane normal",
                "Masked-plane normal of a",
                "Masked plane normal",
            ),
            "grid_plane_normal" => (
                "grid-plane normal",
                "Grid-plane normal of a",
                "Grid plane normal",
            ),
            "finite_difference_normal" => (
                "finite-difference normal",
                "Finite-difference normal of a (2 pieces along each axis, 0% overlap)",
                "Finite difference normal",
            ),
            other => panic!("{other} has no names here; add them"),
        };
        assert_eq!(step.noun(), noun);
        assert_eq!(step.verb(), format!("take the {noun} of"));
        assert_eq!(step.version_label("a"), label);
        assert_eq!(step.operation().name, operation);
        step.configured().expect("the defaults are taken");
        operations.push(step.operation().name);
    }
    operations.dedup();
    assert_eq!(operations.len(), registry::TRACK_NORMAL.len());
}

/// The toolbar's and the menu's steps are the ops at their defaults.
#[test]
fn the_buttons_run_the_ops_at_their_defaults() {
    for step in [
        NormalStep::grown_plane(),
        NormalStep::pairwise_flow(),
        NormalStep::masked_plane(),
        NormalStep::finite_difference(SplitSettings::default()),
    ] {
        assert!(registry::op(step.op).is_some());
        assert_eq!(step.params, json!({}), "{}", step.op);
    }
}

/// A step made from options gives only the params that differ from their
/// defaults, so a gesture that sets nothing of the Grown Plane stage does not
/// make that stage run.
#[test]
fn a_step_gives_only_the_params_that_are_not_at_their_defaults() {
    let step = NormalStep::of::<MaskedPlaneNormal>(&MaskedPlaneNormalOptions {
        max_rounds: 3,
        ..Default::default()
    });
    assert_eq!(step.params, json!({ "max_rounds": 3 }));
    assert!(step.takes_masked_plane_state());
    assert!(!NormalStep::grown_plane().takes_masked_plane_state());
}
