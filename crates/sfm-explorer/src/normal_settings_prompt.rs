// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The dialog of a normal step's settings: which step to run, and with what.
//! `Refine All Normals ▸ With Settings...` opens it on a reconstruction, and
//! Track View's `Normal With Settings...` on a bench track.
//!
//! See `specs/gui/edits/refine-all-normals.md` § "The settings dialog". The
//! form is the property sheet of the op's own params
//! ([`crate::property_sheet`]), so no setting is named here. What the dialog
//! adds is `Run` and `Cancel`, and the check that greys `Run`: the schema's,
//! the chosen step's own, and the gate that the entries running the steps at
//! their defaults ask. The answer is a [`NormalStep`], which goes to the start
//! function those entries go to.

use sfmtool_core::bench::NormalError;
use sfmtool_ops::{OpError, RefineAllNormalsOptions};
use sfmtool_params::{ParamPath, Params};

use crate::bench::{FocusedItem, ViewOnlyStep};
use crate::normal_step::NormalStep;
use crate::property_sheet::{keyed, Problem, PropertySheet};
use crate::scene::ReconId;
use crate::state::AppState;

#[cfg(test)]
mod tests;

/// The dialog's width, and the most height its contents take, where the window
/// has room for them.
const SIZE: egui::Vec2 = egui::vec2(620.0, 680.0);

/// The least space between the dialog's contents and the window's edges, with
/// room for its title bar.
const MARGIN: egui::Vec2 = egui::vec2(40.0, 70.0);

/// The height of the title bar and the frame around the contents, about.
const TITLE_BAR: f32 = 44.0;

/// How many lines of a problem's text the dialog has room for, at its row and
/// above the buttons.
const SPARE_LINES: f32 = 3.0;

/// The space above what is said over the buttons.
const BUTTONS_GAP: f32 = 6.0;

/// What the chosen step runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NormalTarget {
    /// Every finite point of a reconstruction.
    Recon(ReconId),
    /// One track on a bench, whichever item is focused when it runs.
    Track(FocusedItem),
}

impl NormalTarget {
    /// The dialog's title: the entry that opens it, or the submenu it is in.
    pub(crate) fn title(self) -> &'static str {
        match self {
            NormalTarget::Recon(_) => "Refine All Normals",
            NormalTarget::Track(_) => "Normal With Settings",
        }
    }

    /// What `Run` does to the target called `label`.
    fn does(self, label: &str) -> String {
        match self {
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
}

/// The target as the scene holds it on this frame.
pub(crate) struct TargetNow {
    /// What it is called.
    pub(crate) label: String,
    /// Why no normal step can run on it, in the words that grey the entries
    /// running one at its defaults.
    pub(crate) refusal: Option<String>,
}

/// The dialog, and the settings it opens on.
#[derive(Default)]
pub(crate) struct NormalSettingsPrompt {
    pending: Option<Pending>,
    /// The settings as they were last left, by `Run` or by `Cancel`, and the
    /// step they make; `None` until the dialog is first opened. One set for
    /// every reconstruction and every track, for this session.
    form: Option<Form>,
}

struct Pending {
    target: NormalTarget,
    /// Whether a control had the keyboard, or a drop-down was open, when the
    /// last frame ended. Enter and Escape are then the control's.
    keyboard_taken: bool,
}

struct Form {
    sheet: PropertySheet,
    /// What the settings make: a step to run, or what is wrong with them.
    step: Result<NormalStep, Problem>,
    /// The height the dialog's contents were last fitted to; `None` until they
    /// have been drawn.
    fitted: Option<f32>,
}

impl Form {
    fn new() -> Self {
        let mut schema = RefineAllNormalsOptions::schema();
        // The dialog refines every point, as the menu's other entries do, or
        // one track, so the list of points to refine is not on the form.
        schema.fields.retain(|field| field.name == "normal");
        let sheet = PropertySheet::new(schema);
        let step = step_of(&sheet);
        Self {
            sheet,
            step,
            fitted: None,
        }
    }

    /// Fits the dialog to contents that need `height`, from the next frame on,
    /// and not while a pointer button is down.
    fn fit(&mut self, ctx: &egui::Context, height: f32) {
        if self.fitted.is_some() && ctx.input(|i| i.pointer.any_down()) {
            return;
        }
        if self.fitted.replace(height) != Some(height) {
            ctx.request_repaint();
        }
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

impl NormalSettingsPrompt {
    /// Ask about `target`, on the settings as they were last left. A dialog
    /// that is up on another target moves to this one.
    pub(crate) fn ask(&mut self, target: NormalTarget) {
        if self.target() == Some(target) {
            return;
        }
        let form = self.form.get_or_insert_with(Form::new);
        form.sheet.forget_refusal();
        self.pending = Some(Pending {
            target,
            keyboard_taken: false,
        });
    }

    /// What the dialog is open on.
    pub(crate) fn target(&self) -> Option<NormalTarget> {
        self.pending.as_ref().map(|pending| pending.target)
    }

    /// Draw one frame, returning the step on the frame `Run` is pressed. `now`
    /// is the target as the scene holds it now, without which the dialog
    /// closes.
    ///
    /// Enter runs and Escape cancels, as in the other dialogs, unless a
    /// control of the form has the keyboard, which then takes them.
    pub(crate) fn show(
        &mut self,
        ctx: &egui::Context,
        now: Option<&TargetNow>,
    ) -> Option<NormalStep> {
        let pending = self.pending.as_mut()?;
        let (Some(now), Some(form)) = (now, self.form.as_mut()) else {
            self.pending = None;
            return None;
        };
        let refusal = &now.refusal;
        let mut run = false;
        let mut cancel = false;
        let mut still_open = true;
        let screen = ctx.content_rect().size();
        let most = SIZE.min(screen - MARGIN);
        let height = form.fitted.unwrap_or(most.y);
        let size = egui::vec2(most.x, height.min(most.y));
        // The top is where that of a dialog of the full height is, so a change
        // of height moves the buttons and none of the rows.
        let top = (screen.y - most.y - TITLE_BAR) / 2.0;

        egui::Window::new(pending.target.title())
            .open(&mut still_open)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_TOP, [0.0, top.max(0.0)])
            .fixed_size(size)
            .show(ctx, |ui| {
                // Everything is drawn in a place of the fitted size, so the
                // window keeps its size when a problem's text comes or goes.
                let (rect, _) = ui.allocate_exact_size(size, egui::Sense::hover());
                let ui = &mut ui.new_child(egui::UiBuilder::new().max_rect(rect));
                let why = match (refusal, &form.step) {
                    (Some(refusal), _) => Some(refusal.clone()),
                    (None, Err(problem)) => Some(format!("Cannot run. {}", problem_text(problem))),
                    (None, Ok(_)) => None,
                };
                let refused = form.sheet.refusal();
                let refused = refused.map(|refused| format!("Not set. {}", problem_text(refused)));
                // The refused value is said here too, since its row can be
                // out of sight.
                let wrong: Vec<&String> = why.iter().chain(&refused).collect();
                // The buttons take their place first, so the form scrolls in
                // what is left and they stay in sight. The height is measured
                // here because the panel would otherwise be placed by the
                // height it had in the last frame, which moves the buttons for
                // a frame when a line above them comes or goes.
                let frame = egui::Frame::side_top_panel(ui.style());
                let buttons_height = buttons_height(ui, &frame);
                let text_height = lines_height(ui, &wrong, frame.total_margin().sum().x);
                let panel = egui::Panel::bottom("normal_settings_buttons")
                    .frame(frame)
                    .resizable(false)
                    .exact_size(buttons_height + text_height);
                panel.show(ui, |ui| {
                    ui.add_space(BUTTONS_GAP);
                    for text in wrong {
                        ui.colored_label(ui.visuals().error_fg_color, text);
                    }
                    // The buttons' ids do not depend on whether a line above is
                    // there, so a press during which it comes or goes is one.
                    let id = egui::Id::unique("normal_settings_run");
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
                ui.label(pending.target.does(&now.label));
                ui.add_space(6.0);
                let above = ui.cursor().top() - rect.top();
                let rows = egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let problem = form.step.as_ref().err().cloned();
                        if form.sheet.show(ui, problem.as_slice()) {
                            form.step = step_of(&form.sheet);
                        }
                    });
                // The dialog's height leaves out what is said to be wrong: the
                // text goes into the spare lines, or the form scrolls, so the
                // buttons stay where they are when it comes or goes.
                let rows = rows.content_size.y - form.sheet.problem_height();
                let line = ui.text_style_height(&egui::TextStyle::Body);
                let spare = SPARE_LINES * (line + ui.spacing().item_spacing.y);
                form.fit(ctx, above + rows + buttons_height + spare);
            });
        pending.keyboard_taken =
            ctx.memory(|memory| memory.focused().is_some()) || egui::Popup::is_any_open(ctx);

        let answer = match &form.step {
            // A `Run` that ended the typing of a value the setting cannot hold
            // waits for another, or it would run with the value from before.
            Ok(step) if run && !form.sheet.just_refused() => Some(step.clone()),
            _ => None,
        };
        if answer.is_some() || cancel || !still_open {
            self.pending = None;
        }
        answer
    }
}

/// The height of the panel of `Run` and `Cancel` in `frame`, with nothing said
/// above them.
fn buttons_height(ui: &egui::Ui, frame: &egui::Frame) -> f32 {
    let separator = ui.visuals().widgets.noninteractive.bg_stroke.width.round();
    let spacing = ui.spacing();
    let button = ui.text_style_height(&egui::TextStyle::Button) + 2.0 * spacing.button_padding.y;
    let row = button.max(spacing.interact_size.y);
    frame.total_margin().sum().y + separator + BUTTONS_GAP + row
}

/// The height that `lines` add above the buttons, each wrapped to the width of
/// `ui` less `margin`.
fn lines_height(ui: &egui::Ui, lines: &[&String], margin: f32) -> f32 {
    let width = ui.available_width() - margin;
    let font = egui::TextStyle::Body.resolve(ui.style());
    let color = ui.visuals().error_fg_color;
    lines
        .iter()
        .map(|line| {
            let galley = ui
                .painter()
                .layout(line.to_string(), font.clone(), color, width);
            galley.size().y + ui.spacing().item_spacing.y
        })
        .sum()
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
                Some(TargetNow {
                    label: node.label.clone(),
                    refusal: crate::state::edits::refine_refusal(node, busy.as_deref()),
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
    /// go to, which writes a refusal to the Action Log itself.
    pub(crate) fn show_normal_settings(&mut self, ctx: &egui::Context) {
        let Some(target) = self.normal_settings_prompt.target() else {
            return;
        };
        let now = self.normal_target_now(target);
        let answer = self.normal_settings_prompt.show(ctx, now.as_ref());
        let (Some(step), Some(now)) = (answer, now) else {
            return;
        };
        let _ = match target {
            NormalTarget::Recon(id) => self.start_refine_all_normals(id, step),
            NormalTarget::Track(track) => self.start_bench_normal(track.node, &now.label, step),
        };
    }
}

/// `problem` as a line above the buttons says it, with the setting's key
/// where the schema's error does not name it.
fn problem_text(problem: &Problem) -> String {
    let path = problem.path.to_string();
    let key = path.strip_prefix("normal.params.").unwrap_or(&path);
    format!("{key}: {}", problem.message)
}
