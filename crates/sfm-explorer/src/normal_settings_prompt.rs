// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The dialog of a normal step's settings: which step to run, and with what.
//! `Refine All Normals ▸ With Settings...` opens it on a reconstruction, and
//! Track View's `Normal With Settings...` on a bench track.
//!
//! See `specs/gui/edits/refine-all-normals.md` § "The settings dialog". The
//! dialog is the settings dialog ([`crate::settings_prompt`]) of the op's own
//! params, so no setting is named here and the window, `Run` and `Cancel` are
//! drawn there. What is here is what the dialog is of ([`NormalSettings`]):
//! its two targets, and the check that greys `Run`, which is the schema's,
//! the chosen step's own, and the gate that the entries running the steps at
//! their defaults ask. The answer is a [`NormalStep`], which goes to the start
//! function those entries go to: on a reconstruction, as Refine All Normals
//! with that step, to [`AppState::start_op`].

use sfmtool_core::bench::NormalError;
use sfmtool_ops::{OpError, RefineAllNormals, RefineAllNormalsOptions};
use sfmtool_params::{ParamPath, Params, Schema};

use crate::bench::{FocusedItem, ViewOnlyStep};
use crate::normal_step::NormalStep;
use crate::property_sheet::{Problem, PropertySheet};
use crate::scene::ReconId;
use crate::settings_prompt::{Settings, SettingsPrompt, TargetNow};
use crate::state::edits::{op_refusal, ConfiguredOp};
use crate::state::AppState;
use crate::viewer_3d::Viewer3D;

#[cfg(test)]
mod tests;

/// What the chosen step runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NormalTarget {
    /// Every finite point of a reconstruction.
    Recon(ReconId),
    /// One track on a bench, whichever item is focused when it runs.
    Track(FocusedItem),
}

/// The dialog, and the settings it opens on: one set for every reconstruction
/// and every track, for this session.
pub(crate) type NormalSettingsPrompt = SettingsPrompt<NormalSettings>;

/// What the dialog is of: a normal step and its params, run on a
/// [`NormalTarget`].
#[derive(Default)]
pub(crate) struct NormalSettings;

impl Settings for NormalSettings {
    type Target = NormalTarget;
    type Run = NormalStep;

    fn id(&self) -> &'static str {
        "normal_settings"
    }

    fn schema(&self) -> Schema {
        let mut schema = RefineAllNormalsOptions::schema();
        // The dialog refines every point, as the menu's other entries do, or
        // one track, so the list of points to refine is not on the form.
        schema.fields.retain(|field| field.name == "normal");
        schema
    }

    fn check(&self, sheet: &PropertySheet) -> Result<NormalStep, Problem> {
        step_of(sheet)
    }

    /// The entry that opens the dialog, or the submenu it is in.
    fn title(&self, target: NormalTarget) -> &'static str {
        match target {
            NormalTarget::Recon(_) => "Refine All Normals",
            NormalTarget::Track(_) => "Normal With Settings",
        }
    }

    fn does(&self, target: NormalTarget, label: &str) -> String {
        match target {
            NormalTarget::Recon(_) => format!(
                "Turn every finite point's patch of {label} to the normal a step finds, with \
                 every observation kept, as one version."
            ),
            NormalTarget::Track(_) => format!(
                "Turn the patch of {label} to the normal a step finds, keeping its centre and \
                 every keypoint, as one version."
            ),
        }
    }

    /// The setting's key, where the schema's error does not name it.
    fn key(&self, problem: &Problem) -> String {
        let path = problem.path.to_string();
        let key = path.strip_prefix("normal.params.").unwrap_or(&path);
        key.to_string()
    }
}

/// The step the settings of `sheet` make, with only the params that were set,
/// or the first thing wrong with them: by the schema, then by the step's own
/// check.
fn step_of(sheet: &PropertySheet) -> Result<NormalStep, Problem> {
    if let Some(problem) = sheet.problem() {
        return Err(problem);
    }
    let options =
        RefineAllNormalsOptions::from_value(sheet.value()).map_err(|e| Problem::from(&e))?;
    let normal = ParamPath::root().key("normal");
    let step = NormalStep::from_choice(&options.normal).ok_or_else(|| Problem {
        path: normal.clone(),
        message: "This step is not known.".to_string(),
    })?;
    match step.configured() {
        Ok(_) => Ok(step),
        Err(error) => Err(step_problem(error, &normal.key("params"))),
    }
}

/// `error`, a step's refusal of its params, at the setting it names under
/// `params`.
fn step_problem(error: OpError, params: &ParamPath) -> Problem {
    let message = error.to_string();
    match error {
        OpError::Params(error) => Problem::from(&error.under(params)),
        OpError::Normal(
            NormalError::BadGrownPlaneOption(name) | NormalError::BadMaskedPlaneOption(name),
        ) => Problem {
            path: params.key(&name),
            // The step says which setting and not what it takes, which the
            // setting's own text does.
            message: "The step does not take this value. Point at the setting's name to read \
                      what it takes."
                .to_string(),
        },
        _ => Problem {
            path: params.clone(),
            message,
        },
    }
}

impl AppState {
    /// Open the settings dialog on every finite point of `id`, on the settings
    /// it was last left with this session.
    pub(crate) fn open_refine_all_normals(&mut self, id: ReconId) {
        if self.node(id).is_some() {
            self.normal_settings_prompt.ask(NormalTarget::Recon(id));
        }
    }

    /// Open the settings dialog on the track called `label` on `id`'s bench, on
    /// the settings it was last left with this session.
    ///
    /// The dialog holds the track by its item ID, so a rename keeps it, and it
    /// stays on that track when another item is focused.
    pub(crate) fn open_bench_normal_settings(&mut self, id: ReconId, label: &str) {
        let item = self.bench(id).and_then(|bench| bench.id(label));
        if let Some(item) = item {
            let track = FocusedItem { node: id, item };
            self.normal_settings_prompt.ask(NormalTarget::Track(track));
        }
    }

    /// The target of the settings dialog as it is now; `None` once the
    /// reconstruction is closed or the track is off its bench.
    fn normal_target_now(&self, target: NormalTarget) -> Option<TargetNow> {
        match target {
            NormalTarget::Recon(id) => {
                let node = self.node(id)?;
                let busy = self.edit_refusal(id);
                let made = self.normal_settings_prompt.made();
                let op = made
                    .and_then(|step| step.refine_all().ok())
                    .unwrap_or_else(|| ConfiguredOp::at_defaults(&RefineAllNormals));
                Some(TargetNow {
                    label: node.label.clone(),
                    refusal: op_refusal(node, busy.as_deref(), &op),
                })
            }
            NormalTarget::Track(FocusedItem { node: id, item }) => {
                let bench = self.bench(id)?;
                let label = bench.label_of(item)?.to_string();
                let track = bench.track(&label)?;
                let busy = self.bench_edit_refusal(id, ViewOnlyStep::Track);
                Some(TargetNow {
                    refusal: crate::bench::normal_refusal(busy.as_deref(), track),
                    label,
                })
            }
        }
    }

    /// Draw the settings dialog where it is open. `Run` starts the step on a
    /// worker, through the function that the entries running it at its defaults
    /// go to, which writes a refusal to the Action Log itself. On a
    /// reconstruction it first ends a camera held in hand on the node, as `Run`
    /// of every op's dialog does ([`AppState::show_op_settings`]).
    ///
    /// Gives the node the held camera's move was committed on, whose panel
    /// caches the caller drops.
    pub(crate) fn show_normal_settings(
        &mut self,
        ctx: &egui::Context,
        viewer: &mut Viewer3D,
    ) -> Option<ReconId> {
        let target = self.normal_settings_prompt.target()?;
        let now = self.normal_target_now(target);
        let step = self.normal_settings_prompt.show(ctx, now.as_ref())?;
        match target {
            NormalTarget::Recon(id) => {
                // The dialog checked the step, so its settings are taken.
                let op = step.refine_all().ok()?;
                let moved = crate::camera_lock::exit_implicitly_for(viewer, self, id);
                let _ = self.start_op(id, &op);
                moved
            }
            NormalTarget::Track(track) => {
                let _ = self.start_bench_normal(track.node, &now?.label, step);
                None
            }
        }
    }
}
