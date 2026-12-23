// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The dialog that `Refine All Normals ▸ With Settings...` opens on a
//! reconstruction: which normal step to run, and its settings.
//!
//! See `specs/gui/edits/refine-all-normals.md`. The form is the property sheet
//! of the op's own params ([`crate::property_sheet`]), so no setting is named
//! here. What the dialog adds is `Run` and `Cancel`, and the check that greys
//! `Run`: the schema's, the chosen step's own, and the gate the menu's entries
//! ask. The answer is a [`NormalStep`], which goes to the start function those
//! entries go to.

use sfmtool_core::bench::NormalError;
use sfmtool_ops::{OpError, RefineAllNormalsOptions};
use sfmtool_params::{ParamPath, Params};

use crate::normal_step::NormalStep;
use crate::property_sheet::{keyed, Problem, PropertySheet};
use crate::scene::{ReconId, SceneNode};

#[cfg(test)]
mod tests;

/// The dialog's title.
pub(crate) const TITLE: &str = "Refine All Normals";

/// The size the dialog takes where the window has room for it.
const SIZE: egui::Vec2 = egui::vec2(620.0, 680.0);

/// The least space between the dialog's contents and the window's edges, with
/// room for its title bar.
const MARGIN: egui::Vec2 = egui::vec2(40.0, 70.0);

/// The dialog, and the settings it opens on.
#[derive(Default)]
pub(crate) struct RefineAllNormalsPrompt {
    pending: Option<Pending>,
    /// The settings as they were last left, by `Run` or by `Cancel`, and the
    /// step they make; `None` until the dialog is first opened. One set for
    /// every reconstruction, for this session.
    form: Option<Form>,
}

struct Pending {
    recon: ReconId,
    label: String,
    /// Whether a control had the keyboard, or a drop-down was open, when the
    /// last frame ended. Enter and Escape are then the control's.
    keyboard_taken: bool,
}

struct Form {
    sheet: PropertySheet,
    /// What the settings make: a step to run, or what is wrong with them.
    step: Result<NormalStep, Problem>,
}

impl Form {
    fn new() -> Self {
        let mut schema = RefineAllNormalsOptions::schema();
        // The dialog refines every point, as the menu's other entries do, so
        // the list of points to refine is not on the form.
        schema.fields.retain(|field| field.name == "normal");
        let sheet = PropertySheet::new(schema);
        let step = step_of(&sheet);
        Self { sheet, step }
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
            NormalError::BadGrownPlaneOption(name)
            | NormalError::BadPairwiseFlowOption(name)
            | NormalError::BadMaskedPlaneOption(name),
        ) => Problem {
            path: name
                .split('.')
                .fold(params.clone(), |path, key| path.key(key)),
            // The step says which setting and not what it takes, which the
            // setting's own text does.
            message: "The step does not take this value. Point at the setting's name to read \
                      what it takes."
                .to_string(),
        },
        OpError::Normal(NormalError::Flow(_)) => Problem {
            path: params.key("flow"),
            message,
        },
        _ => Problem {
            path: params.clone(),
            message,
        },
    }
}

impl RefineAllNormalsPrompt {
    /// Ask about `recon`, on the settings as they were last left. Does nothing
    /// while the dialog is already up.
    pub(crate) fn ask(&mut self, recon: ReconId, label: String) {
        if self.pending.is_none() {
            let form = self.form.get_or_insert_with(Form::new);
            form.sheet.forget_refusal();
            self.pending = Some(Pending {
                recon,
                label,
                keyboard_taken: false,
            });
        }
    }

    /// The node the dialog is open on.
    pub(crate) fn recon(&self) -> Option<ReconId> {
        self.pending.as_ref().map(|pending| pending.recon)
    }

    /// Draw one frame, returning the node and the step on the frame `Run` is
    /// pressed. `node` is the node the dialog is open on as the scene holds it
    /// now, without which the dialog closes, and `busy` why it takes no edit
    /// now.
    ///
    /// Enter runs and Escape cancels, as in the other dialogs, unless a
    /// control of the form has the keyboard, which then takes them.
    pub(crate) fn show(
        &mut self,
        ctx: &egui::Context,
        node: Option<&SceneNode>,
        busy: Option<&str>,
    ) -> Option<(ReconId, NormalStep)> {
        let pending = self.pending.as_mut()?;
        let (Some(node), Some(form)) = (node, self.form.as_mut()) else {
            self.pending = None;
            return None;
        };
        let refusal = crate::state::edits::refine_refusal(node, busy);
        let mut run = false;
        let mut cancel = false;
        let mut still_open = true;
        let size = SIZE.min(ctx.content_rect().size() - MARGIN);

        egui::Window::new(TITLE)
            .open(&mut still_open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
            .fixed_size(size)
            .show(ctx, |ui| {
                // Everything is drawn in a place of the full size, so the
                // window keeps its size and its place when a problem's text
                // comes or goes.
                let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
                let ui = &mut ui.new_child(egui::UiBuilder::new().max_rect(rect));
                // The buttons take their place first, so the form scrolls in
                // what is left and they stay in sight.
                egui::Panel::bottom("refine_all_normals_buttons").show(ui, |ui| {
                    ui.add_space(6.0);
                    let why = match (&refusal, &form.step) {
                        (Some(refusal), _) => Some(refusal.clone()),
                        (None, Err(problem)) => {
                            Some(format!("Cannot run. {}", problem_text(problem)))
                        }
                        (None, Ok(_)) => None,
                    };
                    if let Some(why) = &why {
                        ui.colored_label(ui.visuals().error_fg_color, why);
                    }
                    // Said here too, since its row can be out of sight.
                    if let Some(refused) = form.sheet.refusal() {
                        let text = format!("Not set. {}", problem_text(refused));
                        ui.colored_label(ui.visuals().error_fg_color, text);
                    }
                    // The buttons' ids do not depend on whether a line above is
                    // there, so a press during which it comes or goes is one.
                    let id = egui::Id::unique("refine_all_normals_run");
                    keyed(ui, id, |ui| {
                        ui.horizontal(|ui| {
                            run = ui
                                .add_enabled(why.is_none(), egui::Button::new("Run"))
                                .on_disabled_hover_text(why.clone().unwrap_or_default())
                                .clicked();
                            cancel = ui.button("Cancel").clicked();
                        })
                    });
                    if !pending.keyboard_taken {
                        run |= why.is_none() && ui.input(|i| i.key_pressed(egui::Key::Enter));
                        cancel |= ui.input(|i| i.key_pressed(egui::Key::Escape));
                    }
                });
                ui.label(format!(
                    "Turn every finite point's patch of {} to the normal a step finds, with \
                     every observation kept, as one version.",
                    pending.label
                ));
                ui.add_space(6.0);
                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let problem = form.step.as_ref().err().cloned();
                        if form.sheet.show(ui, problem.as_slice()) {
                            form.step = step_of(&form.sheet);
                        }
                    });
            });
        pending.keyboard_taken =
            ctx.memory(|memory| memory.focused().is_some()) || egui::Popup::is_any_open(ctx);

        let answer = match &form.step {
            // A `Run` that ended the typing of a value the setting cannot hold
            // waits for another, or it would run with the value from before.
            Ok(step) if run && !form.sheet.just_refused() => Some((pending.recon, step.clone())),
            _ => None,
        };
        if answer.is_some() || cancel || !still_open {
            self.pending = None;
        }
        answer
    }
}

/// `problem` as a line above the buttons says it, with the setting's key
/// where the schema's error does not name it.
fn problem_text(problem: &Problem) -> String {
    let path = problem.path.to_string();
    let key = path.strip_prefix("normal.params.").unwrap_or(&path);
    format!("{key}: {}", problem.message)
}
