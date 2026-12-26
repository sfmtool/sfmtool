// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The dialog on an op whose settings are in sections and which reads
//! photographs, Expand All Track Views: the form's sections, the settings it
//! makes and keeps, a refusal by the path of a setting in the section, how high
//! the dialog is, and that its buttons stay in sight in a small window.

use sfmtool_ops::ExpandAllTrackViews;
use sfmtool_params::serde_json::json;

use super::*;

const EXPAND: &dyn DynOp = &ExpandAllTrackViews;

/// The section of the geometry's settings, closed until it is opened, and
/// its switch and its bar, as the form names them. The section of the SIFT
/// index has a switch of the same name.
const GEOMETRY: &str = "Geometry";
const SIFT_INDEX: &str = "SIFT index";
const ENABLED: &str = "Enabled";
const BAR: &str = "Min relative zncc";
const LONG_MOVE_BAR: &str = "Min relative zncc long move";

fn open(size: egui::Vec2) -> Open {
    Open::of(EXPAND, prunable_node("/runs/run_a.sfmr"), size)
}

impl Open {
    fn click_on(&mut self, role: Role, name: &str) {
        self.with(|driver, draw| driver.click(role, name, draw));
        self.settle();
    }

    fn open_geometry(&mut self) {
        self.click_on(Role::Label, GEOMETRY);
    }

    /// Switches the SIFT index off: opens its section, clears its switch and
    /// closes the section again, so that the geometry's switch is the one
    /// `Enabled` on the form.
    fn switch_sift_index_off(&mut self) {
        self.click_on(Role::Label, SIFT_INDEX);
        self.click_on(Role::CheckBox, ENABLED);
        self.click_on(Role::Label, SIFT_INDEX);
    }

    fn made(&self) -> Option<&ConfiguredOp> {
        self.state.op_settings_prompts[EXPAND.id()].made()
    }
}

/// The settings start at the op's defaults and in closed sections, one per
/// source of views with its switch and its settings, and the ones made are kept
/// through a cancel.
#[test]
fn the_section_s_settings_are_the_op_s_and_are_kept() {
    let mut open = open(LARGE);
    assert!(open.driver.paints("Expand All Track Views"));
    assert!(open.driver.paints("Runs on run_a, as one version."));
    let with_bars = |bar: f64, long_move: f64| {
        let mut params = EXPAND.params_schema().default_value();
        params["geometry"] = json!({
            "enabled": true,
            "min_relative_zncc": bar,
            "min_relative_zncc_long_move": long_move,
        });
        ConfiguredOp::new(EXPAND, params).expect("taken")
    };
    assert_eq!(open.made(), Some(&with_bars(0.7, 0.85)));
    assert!(open.driver.all(Role::CheckBox, ENABLED).is_empty());
    open.open_geometry();
    assert!(open.driver.the(Role::CheckBox, ENABLED).enabled);
    // The SIFT index's section holds its switch and the descriptor search's
    // two settings.
    open.click_on(Role::Label, SIFT_INDEX);
    assert_eq!(open.driver.all(Role::CheckBox, ENABLED).len(), 2);
    for setting in ["Constellation target", "Min inliers"] {
        assert!(open.driver.the(Role::SpinButton, setting).enabled);
    }
    open.type_number(BAR, "0.5");
    open.type_number(LONG_MOVE_BAR, "0.9");
    open.click("Cancel");
    assert!(!open.up());

    open.ask();
    assert_eq!(open.made(), Some(&with_bars(0.5, 0.9)));
}

/// `Run` starts the op, which reads the photographs and pushes a version.
#[test]
fn run_starts_an_op_that_reads_photographs() {
    let (state, id, _) = crate::state::edits::expand_state();
    let mut open = Open::in_state(EXPAND, state, id, LARGE);
    open.click("Run");
    assert!(!open.up());
    let running = open.state.running_tasks().next();
    let name = running.map(|task| task.operation.name);
    assert_eq!(name, Some("Expand all track views"));
    open.state.finish_background_tasks();
    assert_eq!(open.versions(), 2);
}

/// With both sources of views switched off the op refuses its params, so `Run`
/// is refused and the dialog names the first switch. The bar, which is the
/// geometry's, is not on the form meanwhile. With one source off the dialog
/// runs: switching the geometry on again starts the run of the geometry alone.
#[test]
fn run_is_refused_while_every_source_is_off() {
    let (state, id, _) = crate::state::edits::expand_state();
    let mut open = Open::in_state(EXPAND, state, id, LARGE);
    open.switch_sift_index_off();
    assert!(!open.driver.paints("Cannot run."));
    assert!(open.driver.the(Role::Button, "Run").enabled);
    open.open_geometry();
    open.click_on(Role::CheckBox, ENABLED);
    assert!(
        open.driver
            .paints("Cannot run. geometry.enabled: no source of views is switched on"),
        "{:?}",
        open.driver.texts
    );
    assert!(open.driver.all(Role::SpinButton, BAR).is_empty());
    assert!(!open.driver.the(Role::Button, "Run").enabled);

    open.click_on(Role::CheckBox, ENABLED);
    assert!(!open.driver.paints("Cannot run."));
    open.click("Run");
    open.state.finish_background_tasks();
    assert_eq!(open.versions(), 2);
    let entry = open.state.action_log.entries().next_back().expect("a row");
    assert!(
        entry.text.contains(", all from the geometry") && !entry.text.contains("SIFT index"),
        "{}",
        entry.text
    );
}

/// The dialog is as high as its settings need: the buttons are lower while the
/// geometry's section is open, and back where they were once it is closed.
#[test]
fn the_dialog_is_higher_while_the_section_is_open() {
    let mut open = open(LARGE);
    let run_top = |open: &Open| open.driver.the(Role::Button, "Run").rect.top();
    let closed = run_top(&open);
    open.open_geometry();
    let opened = run_top(&open);
    assert!(opened > closed + 20.0, "{closed} then {opened}");
    open.open_geometry();
    assert_eq!(run_top(&open), closed);
}

/// In a window smaller than the dialog the buttons keep their place, inside
/// the window; the same holds with a problem's text above them.
#[test]
fn the_buttons_stay_in_sight_in_a_small_window() {
    let small = egui::vec2(420.0, 240.0);
    let screen = egui::Rect::from_min_size(egui::Pos2::ZERO, small);
    let mut open = open(small);
    let in_sight = |open: &Open| {
        for name in ["Run", "Cancel"] {
            let rect = open.driver.the(Role::Button, name).rect;
            assert!(screen.contains_rect(rect), "{name} at {rect:?}");
        }
    };
    in_sight(&open);
    open.switch_sift_index_off();
    open.open_geometry();
    open.click_on(Role::CheckBox, ENABLED);
    assert!(open.driver.paints("Cannot run."));
    in_sight(&open);
}
