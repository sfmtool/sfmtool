// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The settings dialog of an op, driven headless on Prune Covered
//! Observations: what it says, what `Run` starts, how a setting the op refuses
//! is named, and when `Run` is refused. The form's controls are tested in
//! [`crate::property_sheet`], and what every settings dialog does
//! ([`crate::settings_prompt`]) in the tests of the normal steps' dialog.

mod build_patch_cover;
mod calibrate_colour_model;
mod calibrate_uncalibrated_images;
mod expand_all_track_views;
mod fill_surface_gaps;

use egui::accesskit::Role;
use sfmtool_core::progress::Progress;
use sfmtool_core::reconstruction::prune_covered::{
    prune_covered_observations, PruneCoveredOptions,
};
use sfmtool_ops::PruneCoveredObservations;

use super::*;
use crate::scene::SceneNode;
use crate::scene_graph::tests::{prunable_node, resectable_node};
use crate::test_support::FormDriver;

const PRUNE: &dyn DynOp = &PruneCoveredObservations;

/// The settings the tests set, as the form names them.
const FOOTPRINT: &str = "Footprint fraction";
const RATIO: &str = "Scale ratio";

const LARGE: egui::Vec2 = egui::vec2(1200.0, 1000.0);

/// The dialog open on the one node of a state.
struct Open {
    driver: FormDriver,
    state: AppState,
    viewer: Viewer3D,
    moved: Option<ReconId>,
    op: &'static dyn DynOp,
    id: ReconId,
}

impl Open {
    fn on(node: SceneNode) -> Self {
        Self::of(PRUNE, node, LARGE)
    }

    fn of(op: &'static dyn DynOp, node: SceneNode, size: egui::Vec2) -> Self {
        let mut state = AppState::new();
        state.append_node(node);
        let id = state.scene[0].id;
        Self::in_state(op, state, id, size)
    }

    fn in_state(op: &'static dyn DynOp, state: AppState, id: ReconId, size: egui::Vec2) -> Self {
        let mut open = Self {
            driver: FormDriver::new(size),
            state,
            viewer: Viewer3D::new(),
            moved: None,
            op,
            id,
        };
        open.ask();
        open
    }

    fn ask(&mut self) {
        self.state.open_op_settings(self.id, self.op);
        self.settle();
    }

    fn settle(&mut self) {
        self.with(|driver, draw| {
            for _ in 0..3 {
                driver.frame(Vec::new(), draw);
            }
        });
    }

    fn with(&mut self, act: impl FnOnce(&mut FormDriver, &mut dyn FnMut(&mut egui::Ui))) {
        let Self {
            driver,
            state,
            viewer,
            moved,
            ..
        } = self;
        act(driver, &mut |ui| {
            *moved = state.show_op_settings(ui.ctx(), viewer).or(*moved);
        });
    }

    #[track_caller]
    fn click(&mut self, name: &str) {
        self.with(|driver, draw| driver.click(Role::Button, name, draw));
    }

    #[track_caller]
    fn type_number(&mut self, name: &str, text: &str) {
        self.with(|driver, draw| driver.type_number(name, text, draw));
    }

    fn up(&self) -> bool {
        self.state.op_settings_prompts[self.op.id()]
            .target()
            .is_some()
    }

    fn versions(&self) -> usize {
        self.state.scene[0].history.versions().len()
    }
}

/// The dialog says what the op does and to what, and `Run` closes it and
/// starts the op at the settings made, which are kept through a cancel.
#[test]
fn run_starts_the_op_at_the_settings_made_and_they_are_kept() {
    let mut open = Open::on(prunable_node("/runs/run_a.sfmr"));
    assert!(open.driver.paints("Prune Covered Observations"));
    assert!(open.driver.paints("Retire every observation that a finer"));
    assert!(open.driver.paints("Runs on run_a, as one version."));
    let options = PruneCoveredOptions {
        ratio: 4.0,
        ..Default::default()
    };
    let edited = open.state.scene[0].edited();
    let (expected, _, _) = prune_covered_observations(edited, &options, &Progress::none())
        .expect("the fixture carries frames, pixels and poses");
    let (at_defaults, _, _) =
        prune_covered_observations(edited, &Default::default(), &Progress::none())
            .expect("the fixture carries frames, pixels and poses");
    assert!(expected != at_defaults, "the setting makes no difference");

    open.type_number(RATIO, "4");
    open.click("Cancel");
    assert!(!open.up());
    assert!(open.state.running_tasks().next().is_none());

    open.ask();
    open.click("Run");
    assert!(!open.up());
    open.state.finish_background_tasks();
    assert_eq!(open.versions(), 2);
    assert!(*open.state.scene[0].edited() == expected);
}

/// `Run` ends a camera held in hand on the node first, committing its move, so
/// the op runs on the version with the pose the hand left. Nothing before `Run`
/// ends it.
#[test]
fn run_commits_a_camera_held_in_hand_before_the_op_starts() {
    let mut open = Open::on(prunable_node("/runs/run_a.sfmr"));
    open.viewer.panel_size = [1280, 720];
    let image = crate::scene::ImageRef::new(open.id, 1);
    open.state.select_image(Some(image));
    open.viewer
        .jump_to_camera_view(image, &open.state.scene[0])
        .expect("a posed image is looked through");
    crate::camera_lock::enter(&mut open.viewer, &mut open.state)
        .expect("camera view of a posed image");
    open.viewer.camera.nodal_pan(50.0, 0.0);

    open.click("Cancel");
    open.ask();
    assert!(open.viewer.camera_lock.is_some(), "the dialog ended it");
    assert_eq!(open.moved, None);

    open.click("Run");
    assert!(open.viewer.camera_lock.is_none(), "the lock survived");
    assert_eq!(open.moved, Some(open.id));
    assert_eq!(open.versions(), 2, "the move was not committed");
    let (expected, _, _) = prune_covered_observations(
        open.state.scene[0].edited(),
        &Default::default(),
        &Progress::none(),
    )
    .expect("the fixture carries frames, pixels and poses");
    open.state.finish_background_tasks();
    assert_eq!(open.versions(), 3);
    assert!(*open.state.scene[0].edited() == expected);
}

/// A setting the op's own check refuses, which its schema takes, is named by
/// its path, and `Run` is refused until it is changed.
#[test]
fn a_setting_the_op_refuses_is_named_and_refuses_run() {
    let mut open = Open::on(prunable_node("/runs/run_a.sfmr"));
    open.type_number(FOOTPRINT, "0");
    assert!(
        open.driver
            .paints("Cannot run. footprint_fraction: the footprint fraction must be"),
        "{:?}",
        open.driver.texts
    );
    assert!(!open.driver.the(Role::Button, "Run").enabled);
    open.type_number(FOOTPRINT, "0.5");
    assert!(!open.driver.paints("Cannot run."));
    assert!(open.driver.the(Role::Button, "Run").enabled);
}

/// `Run` is refused in the words that grey the menu entry on a node the op
/// cannot run on, whatever the settings, and the dialog closes with the node.
#[test]
fn run_is_refused_in_the_op_s_words_and_the_dialog_closes_with_its_node() {
    let mut open = Open::on(resectable_node("/runs/run_a.sfmr"));
    let node = &open.state.scene[0];
    let why = op_refusal(node, None, &ConfiguredOp::at_defaults(PRUNE)).expect("refused");
    assert!(open.driver.paints(&why), "{:?}", open.driver.texts);
    assert!(!open.driver.the(Role::Button, "Run").enabled);
    open.type_number(FOOTPRINT, "0");
    assert!(open.driver.paints(&why), "{:?}", open.driver.texts);

    open.state.scene.clear();
    open.with(|driver, draw| driver.frame(Vec::new(), draw));
    assert!(!open.up());
}
