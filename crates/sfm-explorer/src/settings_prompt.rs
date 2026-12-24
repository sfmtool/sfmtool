// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The settings dialog: the property sheet of an operation's params with `Run`
//! and `Cancel`, opened on a target such as a reconstruction.
//!
//! See `specs/gui/property-sheet.md` § "The settings dialog". The form is
//! [`crate::property_sheet`], so no setting is named here, and no operation
//! is either: a dialog says what differs in its [`Settings`], which are the
//! schema of the params, the check that turns the form into what `Run` answers
//! with, the title and the first line. [`SettingsPrompt`] is everything else:
//! the window and its height, the buttons and the lines above them, the keys,
//! and the settings kept while the dialog is closed.

use sfmtool_params::Schema;

use crate::property_sheet::{keyed, Problem, PropertySheet};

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

/// What one settings dialog is of: the params on its form, what they are run
/// on, and the dialog's words.
pub(crate) trait Settings {
    /// What the dialog is opened on.
    type Target: Copy + PartialEq;

    /// What `Run` answers with.
    type Run: Clone;

    /// The name the ids of the dialog's own widgets are made of: the buttons'
    /// panel is `<id>_buttons` and the buttons are keyed by `<id>_run`.
    fn id(&self) -> &'static str;

    /// The schema of the params on the form.
    fn schema(&self) -> Schema;

    /// What the settings of `sheet` make, or the first thing wrong with them.
    /// Runs when the dialog is first opened and after each edit.
    fn check(&self, sheet: &PropertySheet) -> Result<Self::Run, Problem>;

    /// The dialog's title on `target`.
    fn title(&self, target: Self::Target) -> &'static str;

    /// The dialog's first line: what `Run` does to the target called `label`.
    fn does(&self, target: Self::Target, label: &str) -> String;

    /// The setting `problem` is at, as a line above the buttons names it.
    fn key(&self, problem: &Problem) -> String {
        problem.path.to_string()
    }
}

/// The target as the scene holds it on this frame.
pub(crate) struct TargetNow {
    /// What it is called.
    pub(crate) label: String,
    /// Why the run cannot start on it, in the words that grey the entry
    /// opening the dialog.
    pub(crate) refusal: Option<String>,
}

/// The dialog of the settings `S`, and the settings it opens on.
pub(crate) struct SettingsPrompt<S: Settings> {
    pub(crate) settings: S,
    pending: Option<Pending<S::Target>>,
    /// The settings as they were last left, by `Run` or by `Cancel`, and what
    /// they make; `None` until the dialog is first opened. One set for every
    /// target, for this session.
    pub(crate) form: Option<Form<S>>,
}

impl<S: Settings + Default> Default for SettingsPrompt<S> {
    fn default() -> Self {
        Self::new(S::default())
    }
}

struct Pending<T> {
    target: T,
    /// Whether a control had the keyboard, or a drop-down was open, when the
    /// last frame ended. Enter and Escape are then the control's.
    keyboard_taken: bool,
}

/// The form of a settings dialog, which outlasts the dialog.
pub(crate) struct Form<S: Settings> {
    pub(crate) sheet: PropertySheet,
    /// What the settings make ([`Settings::check`]): what to run, or what is
    /// wrong with them.
    pub(crate) made: Result<S::Run, Problem>,
    /// The height the dialog's contents were last fitted to; `None` until they
    /// have been drawn.
    fitted: Option<f32>,
}

impl<S: Settings> Form<S> {
    /// The form of `schema`, at its defaults, checked as `settings` says.
    pub(crate) fn new(settings: &S, schema: Schema) -> Self {
        let sheet = PropertySheet::new(schema);
        let made = settings.check(&sheet);
        Self {
            sheet,
            made,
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

impl<S: Settings> SettingsPrompt<S> {
    /// The dialog of `settings`, closed and at their defaults.
    pub(crate) fn new(settings: S) -> Self {
        Self {
            settings,
            pending: None,
            form: None,
        }
    }

    /// What the settings make, where the dialog has been opened and nothing is
    /// wrong with them.
    pub(crate) fn made(&self) -> Option<&S::Run> {
        self.form.as_ref()?.made.as_ref().ok()
    }

    /// Ask about `target`, on the settings as they were last left. A dialog
    /// that is up on another target moves to this one.
    pub(crate) fn ask(&mut self, target: S::Target) {
        if self.target() == Some(target) {
            return;
        }
        let settings = &self.settings;
        let form = (self.form).get_or_insert_with(|| Form::new(settings, settings.schema()));
        form.sheet.forget_refusal();
        self.pending = Some(Pending {
            target,
            keyboard_taken: false,
        });
    }

    /// What the dialog is open on.
    pub(crate) fn target(&self) -> Option<S::Target> {
        self.pending.as_ref().map(|pending| pending.target)
    }

    /// Draw one frame, returning what the settings make on the frame `Run` is
    /// pressed. `now` is the target as the scene holds it now, without which
    /// the dialog closes.
    ///
    /// Enter runs and Escape cancels, as in the other dialogs, unless a
    /// control of the form has the keyboard, which then takes them.
    pub(crate) fn show(&mut self, ctx: &egui::Context, now: Option<&TargetNow>) -> Option<S::Run> {
        let pending = self.pending.as_mut()?;
        let (Some(now), Some(form)) = (now, self.form.as_mut()) else {
            self.pending = None;
            return None;
        };
        let settings = &self.settings;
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

        egui::Window::new(settings.title(pending.target))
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
                let why = match (refusal, &form.made) {
                    (Some(refusal), _) => Some(refusal.clone()),
                    (None, Err(problem)) => {
                        Some(format!("Cannot run. {}", problem_text(settings, problem)))
                    }
                    (None, Ok(_)) => None,
                };
                let refused = form.sheet.refusal();
                let refused =
                    refused.map(|refused| format!("Not set. {}", problem_text(settings, refused)));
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
                let panel = egui::Panel::bottom(format!("{}_buttons", settings.id()))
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
                    let id = egui::Id::unique(format!("{}_run", settings.id()));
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
                ui.label(settings.does(pending.target, &now.label));
                ui.add_space(6.0);
                let above = ui.cursor().top() - rect.top();
                let rows = egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let problem = form.made.as_ref().err().cloned();
                        if form.sheet.show(ui, problem.as_slice()) {
                            form.made = settings.check(&form.sheet);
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

        let answer = match &form.made {
            // A `Run` that ended the typing of a value the setting cannot hold
            // waits for another, or it would run with the value from before.
            Ok(made) if run && !form.sheet.just_refused() => Some(made.clone()),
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

/// `problem` as a line above the buttons says it, with the setting's key, or
/// alone where it is at no one setting.
fn problem_text<S: Settings>(settings: &S, problem: &Problem) -> String {
    if problem.path.is_root() {
        return problem.message.clone();
    }
    format!("{}: {}", settings.key(problem), problem.message)
}
