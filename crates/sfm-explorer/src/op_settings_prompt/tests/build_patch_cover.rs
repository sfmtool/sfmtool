// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The dialog of Build Patch Cover: its settings as the form names them, with
//! their defaults, and the run at a setting made there.

use sfmtool_ops::BuildPatchCover;

use super::*;

const COVER: &dyn DynOp = &BuildPatchCover;

/// Each number as the form names it, and its default as its box shows it.
const NUMBERS: [(&str, &str); 8] = [
    ("Min texel width", "1.5 px"),
    ("Max measuring views", "12"),
    ("Min ZNCC", "0.6"),
    ("Min kept share", "0.39"),
    ("Min observations", "3"),
    ("Min new share", "0.3"),
    ("Stop share", "0.005"),
    ("Stop starts", "40"),
];

/// The dialog has a number for each setting and a box to tick for the move at the
/// end, and `Run` starts the op at the settings made: the eight photographs of the
/// scene cannot give a patch nine observations, so its points stay.
#[test]
fn the_dialog_shows_the_settings_and_runs_at_them() {
    let (state, id) = crate::state::edits::gap_state();
    let mut open = Open::in_state(COVER, state, id, LARGE);
    assert!(open.driver.paints("Build Patch Cover"));
    assert!(open.driver.paints("Runs on demo, as one version."));
    let count = |role| {
        let widgets = open.driver.widgets.iter();
        widgets.filter(|widget| widget.role == role).count()
    };
    assert_eq!(count(Role::SpinButton), NUMBERS.len());
    assert_eq!(count(Role::CheckBox), 1);
    assert!(open.driver.paints("Recentre"));
    let painted = open.driver.texts.concat();
    for (label, shown) in NUMBERS {
        assert!(painted.contains(&format!("{label}{shown}")), "{painted}");
    }

    open.type_number("Min observations", "9");
    open.click("Run");
    assert!(!open.up());
    let running = open.state.running_tasks().next();
    let name = running.map(|task| task.operation.name);
    assert_eq!(name, Some("Build patch cover"));
    open.state.finish_background_tasks();
    assert_eq!(open.versions(), 2);
    assert_eq!(open.state.scene[0].point_count(), 3);
    let entry = open.state.action_log.entries().next_back().expect("a row");
    assert!(
        !entry.failed && entry.text.contains("no patch was kept"),
        "{}",
        entry.text
    );
}
