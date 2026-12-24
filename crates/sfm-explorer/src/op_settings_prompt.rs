// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The settings dialog of an op of `sfmtool-ops` run on a reconstruction: one
//! type for every op the viewer runs through `AppState::start_op`.
//!
//! See `specs/gui/property-sheet.md` § "The settings dialog". The dialog is
//! [`crate::settings_prompt`]; its words, its form and the check that greys
//! `Run` all come from the op, so none is named here.

use std::collections::BTreeMap;

use sfmtool_ops::DynOp;
use sfmtool_params::{ParamPath, Schema};

use crate::property_sheet::{Problem, PropertySheet};
use crate::scene::ReconId;
use crate::settings_prompt::{Settings, SettingsPrompt, TargetNow};
use crate::state::edits::{op_refusal, ConfiguredOp};
use crate::state::AppState;
use crate::viewer_3d::Viewer3D;

#[cfg(test)]
mod tests;

/// The dialogs by their op's id, each made when it is first opened and keeping
/// its settings for this session.
pub(crate) type OpSettingsPrompts = BTreeMap<&'static str, SettingsPrompt<OpSettings>>;

/// What a dialog is of: the params of `op`, run on a reconstruction.
pub(crate) struct OpSettings {
    pub(crate) op: &'static dyn DynOp,
}

impl Settings for OpSettings {
    type Target = ReconId;
    type Run = ConfiguredOp;

    fn id(&self) -> &'static str {
        self.op.id()
    }

    fn schema(&self) -> Schema {
        self.op.params_schema()
    }

    fn check(&self, sheet: &PropertySheet) -> Result<ConfiguredOp, Problem> {
        if let Some(problem) = sheet.problem() {
            return Err(problem);
        }
        ConfiguredOp::new(self.op, sheet.value().clone()).map_err(|error| {
            let (path, message) = error
                .setting()
                .unwrap_or_else(|| (ParamPath::root(), error.to_string()));
            Problem { path, message }
        })
    }

    fn title(&self, _: ReconId) -> &'static str {
        self.op.meta().title
    }

    fn does(&self, _: ReconId, label: &str) -> String {
        format!(
            "{} Runs on {label}, as one version.",
            self.op.meta().summary()
        )
    }
}

impl AppState {
    /// Open the settings dialog of `op` on `id`, on the settings it was last
    /// left with this session.
    pub(crate) fn open_op_settings(&mut self, id: ReconId, op: &'static dyn DynOp) {
        if self.node(id).is_some() {
            let prompts = &mut self.op_settings_prompts;
            let prompt = prompts
                .entry(op.id())
                .or_insert_with(|| SettingsPrompt::new(OpSettings { op }));
            prompt.ask(id);
        }
    }

    /// Draw each op's settings dialog that is open. `Run` ends a camera held in
    /// hand on the node, as any edit of the node does, so the op reads the pose
    /// the hand left, and starts the op on a worker through
    /// [`AppState::start_op`], which writes a refusal to the Action Log itself.
    ///
    /// Gives the node the held camera's move was committed on, whose panel
    /// caches the caller drops.
    pub(crate) fn show_op_settings(
        &mut self,
        ctx: &egui::Context,
        viewer: &mut Viewer3D,
    ) -> Option<ReconId> {
        let mut moved = None;
        let mut prompts = std::mem::take(&mut self.op_settings_prompts);
        for prompt in prompts.values_mut() {
            let Some(id) = prompt.target() else { continue };
            // `None` once the reconstruction is closed, which closes the
            // dialog.
            let now = self.node(id).map(|node| {
                let defaults = ConfiguredOp::at_defaults(prompt.settings.op);
                let busy = self.edit_refusal(id);
                TargetNow {
                    label: node.label.clone(),
                    refusal: op_refusal(node, busy.as_deref(), prompt.made().unwrap_or(&defaults)),
                }
            });
            if let Some(op) = prompt.show(ctx, now.as_ref()) {
                moved = crate::camera_lock::exit_implicitly_for(viewer, self, id).or(moved);
                let _ = self.start_op(id, &op);
            }
        }
        self.op_settings_prompts = prompts;
        moved
    }
}
