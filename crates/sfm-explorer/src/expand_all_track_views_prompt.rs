// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The dialog that `Expand All Track Views...` opens on a reconstruction:
//! the settings of the run.
//!
//! See `specs/gui/edits/expand-all-track-views.md` § "The settings dialog".
//! The dialog is the settings dialog ([`crate::settings_prompt`]) of the op's
//! own params, so no setting is named here and the window, `Run` and `Cancel`
//! are drawn there. What is here is what the dialog is of
//! ([`ExpandAllTrackViewsSettings`]): its words, and the check that greys
//! `Run`, which is the schema's, the op's own, and the gate the menu's entry
//! asks. The answer is the op's params, which go to the start function the
//! wire's tool goes to.

use sfmtool_core::bench::ExpandTrackViewsOptions;
use sfmtool_ops::{ExpandAllTrackViews, Op, OpError};
use sfmtool_params::{ParamPath, Params, Schema};

use crate::property_sheet::{Problem, PropertySheet};
use crate::scene::ReconId;
use crate::settings_prompt::{Settings, SettingsPrompt, TargetNow};
use crate::state::AppState;

#[cfg(test)]
mod tests;

/// The dialog's title.
pub(crate) const TITLE: &str = "Expand All Track Views";

/// The dialog, and the settings it opens on: one set for every
/// reconstruction, for this session.
pub(crate) type ExpandAllTrackViewsPrompt = SettingsPrompt<ExpandAllTrackViewsSettings>;

/// What the dialog is of: the op's params, run on a reconstruction.
#[derive(Default)]
pub(crate) struct ExpandAllTrackViewsSettings;

impl Settings for ExpandAllTrackViewsSettings {
    type Target = ReconId;
    type Run = ExpandTrackViewsOptions;

    fn id(&self) -> &'static str {
        "expand_all_track_views"
    }

    fn schema(&self) -> Schema {
        ExpandTrackViewsOptions::schema()
    }

    fn check(&self, sheet: &PropertySheet) -> Result<ExpandTrackViewsOptions, Problem> {
        params_of(sheet)
    }

    fn title(&self, _: ReconId) -> &'static str {
        TITLE
    }

    fn does(&self, _: ReconId, label: &str) -> String {
        format!(
            "Add to every point of {label} an observation in each image that sees its patch and \
             that its track's thresholds take in, with every observation kept, as one version."
        )
    }
}

/// The params the settings of `sheet` make, or the first thing wrong with
/// them: by the schema, then by the op's own check.
fn params_of(sheet: &PropertySheet) -> Result<ExpandTrackViewsOptions, Problem> {
    if let Some(problem) = sheet.problem() {
        return Err(problem);
    }
    let params =
        ExpandTrackViewsOptions::from_value(sheet.value()).map_err(|e| Problem::from(&e))?;
    match ExpandAllTrackViews::check_params(&params) {
        Ok(()) => Ok(params),
        Err(error) => Err(op_problem(error)),
    }
}

/// `error`, the op's refusal of its params, at the setting it names.
fn op_problem(error: OpError) -> Problem {
    match error {
        OpError::Params(error) => Problem::from(&error),
        OpError::NoViewSource { path } => Problem {
            path,
            message: "No source of views is switched on, so there is nothing to ask for views. \
                      Switch one on."
                .to_string(),
        },
        error => Problem {
            path: ParamPath::root(),
            message: error.to_string(),
        },
    }
}

impl AppState {
    /// Open the Expand All Track Views dialog on `id`, on the settings it was
    /// last left with this session.
    pub(crate) fn open_expand_all_track_views(&mut self, id: ReconId) {
        if self.node(id).is_some() {
            self.expand_all_track_views_prompt.ask(id);
        }
    }

    /// Draw the Expand All Track Views dialog where it is open. `Run` starts
    /// the edit on a worker through the function the wire's tool goes to,
    /// which writes a refusal to the Action Log itself.
    pub(crate) fn show_expand_all_track_views(&mut self, ctx: &egui::Context) {
        let Some(id) = self.expand_all_track_views_prompt.target() else {
            return;
        };
        // `None` once the reconstruction is closed, which closes the dialog.
        let now = self.node(id).map(|node| {
            let busy = self.edit_refusal(id);
            TargetNow {
                label: node.label.clone(),
                refusal: crate::state::edits::expand_refusal(node, busy.as_deref()),
            }
        });
        let answer = self.expand_all_track_views_prompt.show(ctx, now.as_ref());
        if let Some(params) = answer {
            let _ = self.start_expand_all_track_views(id, &params);
        }
    }
}
