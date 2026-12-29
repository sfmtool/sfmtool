// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The dialog of Fill Surface Gaps: its settings as the form names them, with
//! their defaults and units, the run at the settings made, and a refusal that
//! compares two of them.

use sfmtool_ops::FillSurfaceGaps;
use sfmtool_params::serde_json::json;

use super::*;

const FILL: &dyn DynOp = &FillSurfaceGaps;

/// Each setting as the form names it, and its default as its box shows it.
const SETTINGS: [(&str, &str); 11] = [
    ("Keypoint sigma", "0.1 px"),
    ("Noise bar", "3 sigma"),
    ("Max size ratio", "1.5"),
    ("Min separation", "1.5 half-extents"),
    ("Max separation", "3 half-extents"),
    ("Min shared share", "0.5"),
    ("Max slope difference", "0.39"),
    ("Min views", "3"),
    ("Min included share", "0.5"),
    ("Settled move", "0.05 half-extents"),
    ("Max fits", "8"),
];

/// The dialog open over a textured plane with one gap, whose neighbours' centres
/// are 2.4 half-extents apart.
fn open() -> Open {
    let (state, id) = crate::state::edits::gap_state();
    Open::in_state(FILL, state, id, LARGE)
}

/// The dialog has a row for each setting of the op and no other number, each
/// showing its default with its unit, and holds a typed number to the setting's
/// range.
#[test]
fn every_setting_has_a_row_with_its_default_its_unit_and_its_range() {
    let mut open = open();
    assert!(open.driver.paints("Fill Surface Gaps"));
    assert!(open.driver.paints("Runs on demo, as one version."));
    let boxes = (open.driver.widgets.iter())
        .filter(|widget| widget.role == Role::SpinButton)
        .count();
    assert_eq!(boxes, SETTINGS.len());
    // The rows follow the line that says what `Run` does, each its label, its
    // number and its unit.
    let rows = open
        .driver
        .texts
        .iter()
        .position(|text| text == SETTINGS[0].0);
    let rows = &open.driver.texts[rows.expect("the first row")..];
    let expected = SETTINGS.map(|(label, shown)| format!("{label}{shown}"));
    assert_eq!(rows.concat(), expected.concat());
    let mut params = FILL.params_schema().default_value();
    for (label, typed, name, held) in [
        ("Max size ratio", "0.5", "max_size_ratio", json!(1.0)),
        ("Min shared share", "2", "min_shared_share", json!(1.0)),
        ("Min views", "1", "min_views", json!(2)),
        ("Min included share", "7", "min_included_share", json!(1.0)),
        ("Max fits", "0", "max_fits", json!(1)),
    ] {
        open.type_number(label, typed);
        params[name] = held;
        let expected = ConfiguredOp::new(FILL, params.clone()).expect("taken");
        let made = open.state.op_settings_prompts[FILL.id()].made();
        assert_eq!(made, Some(&expected), "{label}");
    }
}

/// `Run` starts the op at the settings made: with the smallest separation over
/// the gap's 2.4 half-extents nothing is filled, and with it back at the default
/// the fill-in is written.
#[test]
fn run_fills_the_gaps_at_the_settings_made() {
    let mut open = open();
    let points = open.state.scene[0].point_count();
    open.type_number("Min separation", "2.5");
    open.click("Run");
    assert!(!open.up());
    let running = open.state.running_tasks().next();
    let name = running.map(|task| task.operation.name);
    assert_eq!(name, Some("Fill surface gaps"));
    open.state.finish_background_tasks();
    assert_eq!(open.versions(), 2);
    assert_eq!(open.state.scene[0].point_count(), points);
    let entry = open.state.action_log.entries().next_back().expect("a row");
    assert!(
        !entry.failed
            && entry.text.contains("0 fill-ins written")
            && entry.text.contains("1 too close"),
        "{}",
        entry.text
    );

    open.ask();
    open.type_number("Min separation", "1.5");
    open.click("Run");
    open.state.finish_background_tasks();
    assert_eq!(open.versions(), 3);
    assert_eq!(open.state.scene[0].point_count(), points + 1);
}

/// A largest separation under the smallest is refused at the setting, before
/// `Run`.
#[test]
fn a_largest_separation_under_the_smallest_refuses_run() {
    let mut open = open();
    open.type_number("Max separation", "1");
    assert!(
        open.driver.paints(
            "Cannot run. max_separation: max_separation is 1, and it must be min_separation or more"
        ),
        "{:?}",
        open.driver.texts
    );
    assert!(!open.driver.the(Role::Button, "Run").enabled);
}
