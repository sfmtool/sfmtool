// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The dialog of Calibrate Images Not Calibrated: its settings as the form names
//! them, with their defaults, and the run at the settings made.

use sfmtool_ops::CalibrateUncalibratedImages;

use super::*;
use crate::state::edits::colour_model_tests::{
    calibrated_demo, colour_state_of, with_images_not_calibrated,
};

/// The dialog open over the demo scene calibrated, one image of it reset. It has a
/// row for each setting of the op, and a run at the settings made calibrates the
/// image, or with more texels asked for than a tile has leaves it as it was.
#[test]
fn the_dialog_has_the_op_s_settings_and_runs_at_them() {
    for (texels, says) in [
        (None, "Calibrated 1 image of demo that was not calibrated: "),
        (Some("100000"), "Calibrated no image of demo: "),
    ] {
        let recon = with_images_not_calibrated(calibrated_demo(), &[2]);
        let (state, id) = colour_state_of(recon);
        let mut open = Open::in_state(&CalibrateUncalibratedImages, state, id, LARGE);
        assert!(open.driver.paints("Calibrate Images Not Calibrated"));
        let painted = open.driver.texts.concat();
        let numbers = "Min observations3Min texels20Trim share0.8Sampler";
        assert!(painted.contains(numbers), "{painted}");
        if let Some(texels) = texels {
            open.type_number("Min texels", texels);
        }
        open.click("Run");
        assert!(!open.up());
        open.state.finish_background_tasks();
        assert_eq!(open.versions(), 2);
        let entry = open.state.action_log.entries().next_back().expect("a row");
        assert!(
            !entry.failed && entry.text.starts_with(says),
            "{}",
            entry.text
        );
    }
}
