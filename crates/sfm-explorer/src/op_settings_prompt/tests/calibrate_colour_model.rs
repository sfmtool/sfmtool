// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The dialog of Calibrate Colour Model: its settings as the form names them,
//! with their defaults and units, the run at the settings made, and a refusal
//! that a range cannot say.

use sfmtool_ops::CalibrateColourModel;

use super::*;

const CALIBRATE: &dyn DynOp = &CalibrateColourModel;

/// The dialog open over the demo scene, whose photographs differ in exposure.
fn open() -> Open {
    let (state, id) = crate::state::edits::colour_model_tests::colour_state();
    Open::in_state(CALIBRATE, state, id, LARGE)
}

/// The dialog has a row for each setting of the op, each showing its default with
/// its unit, and no other number but the threshold of the sampler chosen.
#[test]
fn every_setting_has_a_row_with_its_default_and_its_unit() {
    let open = open();
    assert!(open.driver.paints("Calibrate Colour Model"));
    assert!(open.driver.paints("Runs on demo, as one version."));
    let boxes = (open.driver.widgets.iter())
        .filter(|widget| widget.role == Role::SpinButton)
        .count();
    let numbers = [
        "Min observations3",
        "Min texels20",
        "Trim share0.8",
        "Max rounds20",
        "Tolerance0.003 stops",
    ];
    assert_eq!(boxes, numbers.len() + 1);
    let painted = open.driver.texts.concat();
    assert!(painted.contains(&numbers.concat()), "{painted}");
    for label in ["Sampler", "Anisotropic threshold"] {
        assert!(open.driver.paints(label), "{painted}");
    }
}

/// `Run` starts the op at the settings made: held to one round, the fit does not
/// meet its tolerance, which the entry says.
#[test]
fn run_calibrates_at_the_settings_made() {
    let mut open = open();
    open.type_number("Max rounds", "1");
    open.click("Run");
    assert!(!open.up());
    let running = open.state.running_tasks().next();
    let name = running.map(|task| task.operation.name);
    assert_eq!(name, Some("Calibrate colour model"));
    open.state.finish_background_tasks();
    assert_eq!(open.versions(), 2);
    let entry = open.state.action_log.entries().next_back().expect("a row");
    assert!(
        !entry.failed
            && entry
                .text
                .contains(" in 1 round, the most allowed, without meeting the tolerance; "),
        "{}",
        entry.text
    );
}

/// A trim share of 0 is refused at the setting, before `Run`.
#[test]
fn a_trim_share_of_zero_refuses_run() {
    let mut open = open();
    open.type_number("Trim share", "0");
    assert!(
        open.driver.paints(
            "Cannot run. trim_share: trim_share is 0; it must be greater than 0 and at most 1"
        ),
        "{:?}",
        open.driver.texts
    );
    assert!(!open.driver.the(Role::Button, "Run").enabled);
}
