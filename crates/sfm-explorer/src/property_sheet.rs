// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! An egui form of any settings value: the property sheet of
//! [`sfmtool_params::Sheet`], drawn.
//!
//! See `specs/gui/property-sheet.md`. Everything the form says comes from the
//! settings' schema, so this module knows nothing of what the settings are
//! for. [`show_sheet`] draws a sheet and returns the edits a person made;
//! [`PropertySheet`] holds a schema and a value, applies those edits, and
//! keeps each op's settings while another op of an op choice is chosen. Both
//! draw into the `Ui` they are given, a dialog's or a panel's, and leave the
//! scrolling to it.

use std::collections::HashMap;
use std::ops::RangeInclusive;

use sfmtool_params::serde_json::{json, Value};
use sfmtool_params::{
    apply_edit, plain_text, Choice, Edit, Group, Limit, ParamPath, ParamsError, PathSegment, Range,
    Row, RowContent, Schema, Sheet,
};

use crate::widget_name::set_widget_name;

#[cfg(test)]
mod tests;

/// Something wrong with a settings value, at the row it is shown at.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Problem {
    /// Where the fault is in the whole value.
    pub(crate) path: ParamPath,
    /// What is wrong, without the path.
    pub(crate) message: String,
}

impl From<&ParamsError> for Problem {
    fn from(error: &ParamsError) -> Self {
        let text = error.to_string();
        // The error writes its path first, and the row it is shown at says it.
        let path = format!("`{}`: ", error.path());
        Self {
            path: error.path().clone(),
            message: text.strip_prefix(&path).unwrap_or(&text).to_string(),
        }
    }
}

/// A settings value a person edits: its schema, the value, and what the form
/// remembers about it.
pub(crate) struct PropertySheet {
    schema: Schema,
    value: Value,
    /// The params given to the ops that are not chosen now, by the op choice's
    /// path and the op's id, so that choosing one again brings its settings
    /// back.
    kept: HashMap<(ParamPath, String), Value>,
    refused: Option<Refusal>,
    problem_height: f32,
}

/// Why the last edit was refused. The value is as it was before the edit, so
/// this says nothing about the value, and it is shown only until an edit in a
/// later frame or until its box is taken up again and left.
struct Refusal {
    problem: Problem,
    /// Whether it was made in the last frame drawn, so that nobody has seen it.
    fresh: bool,
    /// Whether its box has had the keyboard since.
    taken_up: bool,
}

impl PropertySheet {
    /// The settings `schema` describes, at their defaults.
    pub(crate) fn new(schema: Schema) -> Self {
        Self {
            value: schema.default_value(),
            schema,
            kept: HashMap::new(),
            refused: None,
            problem_height: 0.0,
        }
    }

    /// The value as it stands: an op choice in it holds only the params that
    /// were set.
    pub(crate) fn value(&self) -> &Value {
        &self.value
    }

    /// The first thing wrong with the value by its own schema. An edit that was
    /// refused is not in the value, so it is not a problem of it.
    pub(crate) fn problem(&self) -> Option<Problem> {
        fn first(group: &Group) -> Option<Problem> {
            group
                .rows
                .iter()
                .chain(&group.advanced)
                .find_map(|row| match &row.problem {
                    Some(problem) => Some(problem.into()),
                    None => nested(row).into_iter().find_map(first_of),
                })
        }
        fn first_of(rows: Rows<'_>) -> Option<Problem> {
            match rows {
                Rows::Group(group) => first(group),
                Rows::Elements(elements) => elements.iter().find_map(|row| match &row.problem {
                    Some(problem) => Some(problem.into()),
                    None => nested(row).into_iter().find_map(first_of),
                }),
            }
        }
        let sheet = Sheet::build(&self.schema, &self.value);
        let unplaced = sheet.unplaced_problems.first().map(Problem::from);
        unplaced.or_else(|| first(&sheet.root))
    }

    /// Why the last edit was refused, while that is shown at its row, for a form
    /// that also says it where it cannot be scrolled out of sight.
    pub(crate) fn refusal(&self) -> Option<&Problem> {
        self.refused.as_ref().map(|refusal| &refusal.problem)
    }

    /// Whether an edit was refused in the last frame drawn. A press in that same
    /// frame, such as one that ended the typing, was made without knowing.
    pub(crate) fn just_refused(&self) -> bool {
        self.refused.as_ref().is_some_and(|refusal| refusal.fresh)
    }

    /// How much of the height of the last frame drawn was the text of problems
    /// and of a refusal, for a form whose size does not follow that text.
    pub(crate) fn problem_height(&self) -> f32 {
        self.problem_height
    }

    /// Stops showing why the last edit was refused, for a form that is opened
    /// again.
    pub(crate) fn forget_refusal(&mut self) {
        self.refused = None;
    }

    /// Makes one edit. A refused one leaves the value as it was and is shown
    /// at its row.
    ///
    /// Choosing another op keeps the params of the one before, and gives the
    /// new one the params it had when it was last chosen.
    pub(crate) fn apply(&mut self, path: &ParamPath, edit: Edit) {
        let before = match &edit {
            Edit::SelectOp(_) => value_at(&self.value, path).cloned(),
            _ => None,
        };
        let to = match &edit {
            Edit::SelectOp(op) => Some(op.clone()),
            _ => None,
        };
        let result = apply_edit(&self.schema, &mut self.value, path, edit.clone());
        if let Err(error) = &result {
            self.refused = Some(Refusal {
                problem: error.into(),
                fresh: true,
                taken_up: false,
            });
            return;
        }
        self.follow(path, &edit);
        let (Some(before), Some(to)) = (before, to) else {
            return;
        };
        let from = before["op"].as_str().unwrap_or_default().to_string();
        if from == to {
            return;
        }
        self.kept
            .insert((path.clone(), from), before["params"].clone());
        if let Some(params) = self.kept.remove(&(path.clone(), to.clone())) {
            let restored = Edit::Set(json!({ "op": to, "params": params }));
            // They fitted this op's schema when they were kept.
            let _ = apply_edit(&self.schema, &mut self.value, path, restored);
        }
    }

    /// Keeps what is remembered by a path with the row it is of, after `edit` at
    /// `path`: an element of a list that moved takes its own along, and that of a
    /// row that is gone, or was set back to its default, goes. It is the params
    /// in `kept`, and a refusal that has not been drawn yet, since the press that
    /// made this edit can have ended the typing of the refused value. A refusal
    /// that was drawn ends here.
    fn follow(&mut self, path: &ParamPath, edit: &Edit) {
        let to = |at: &ParamPath| match edit {
            Edit::RemoveElement(index) => after_removal(at, path, *index),
            Edit::Reset | Edit::SetPresent(_) | Edit::SelectVariant(_) => {
                (!is_under(at, path)).then(|| at.clone())
            }
            // An op choice among the params of the op that was chosen.
            Edit::SelectOp(_) => (at == path || !is_under(at, path)).then(|| at.clone()),
            _ => Some(at.clone()),
        };
        self.refused = self.refused.take().and_then(|mut refusal| {
            refusal.problem.path = to(&refusal.problem.path)?;
            refusal.fresh.then_some(refusal)
        });
        self.kept = std::mem::take(&mut self.kept)
            .into_iter()
            .filter_map(|((at, op), params)| Some(((to(&at)?, op), params)))
            .collect();
    }

    /// Draws the form and applies what the person changed, returning whether
    /// anything was. `problems` are faults the schema does not know of, such
    /// as an op's own check, shown at their rows beside the schema's.
    pub(crate) fn show(&mut self, ui: &mut egui::Ui, problems: &[Problem]) -> bool {
        let sheet = Sheet::build(&self.schema, &self.value);
        let refused = self.refused.iter().map(|refusal| &refusal.problem);
        let problems: Vec<Problem> = refused.chain(problems).cloned().collect();
        let SheetResponse {
            edits,
            focused,
            problem_height,
        } = show_sheet(ui, &sheet, &problems);
        self.problem_height = problem_height;
        if let Some(refusal) = &mut self.refused {
            refusal.fresh = false;
            if focused.as_ref() == Some(&refusal.problem.path) {
                refusal.taken_up = true;
            } else if refusal.taken_up {
                self.refused = None;
            }
        }
        let changed = !edits.is_empty();
        for (path, edit) in edits {
            self.apply(&path, edit);
        }
        changed
    }
}

/// The value at `path` in `value`.
fn value_at<'v>(value: &'v Value, path: &ParamPath) -> Option<&'v Value> {
    path.segments()
        .iter()
        .try_fold(value, |value, segment| match segment {
            PathSegment::Key(key) => value.get(key),
            PathSegment::Index(index) => value.get(index),
        })
}

/// The rows inside one row.
#[derive(Clone, Copy)]
enum Rows<'s> {
    Group(&'s Group),
    Elements(&'s [Row]),
}

/// The rows directly inside `row`, through the value of a set optional.
fn nested(row: &Row) -> Option<Rows<'_>> {
    match &row.content {
        RowContent::Group(group) => Some(Rows::Group(group)),
        RowContent::Variant { fields, .. } => Some(Rows::Group(fields)),
        RowContent::OpChoice { params, .. } => Some(Rows::Group(params)),
        RowContent::List { elements } => Some(Rows::Elements(elements)),
        RowContent::Optional { inner: Some(inner) } => nested(inner),
        _ => None,
    }
}

/// How many settings in `group` are changed: a nested group counts the ones
/// in it, and anything else that is set as one value counts once.
fn changed_in(group: &Group) -> usize {
    group.rows.iter().chain(&group.advanced).map(changed).sum()
}

fn changed(row: &Row) -> usize {
    match &row.content {
        RowContent::Group(group) => changed_in(group),
        _ => usize::from(row.is_changed()),
    }
}

/// Adds the sections `row` is drawn with to `out`: the path of each, and
/// whether it is the Advanced one there.
fn sections_of(row: &Row, out: &mut Vec<(ParamPath, bool)>) {
    if matches!(row.content, RowContent::Group(_) | RowContent::List { .. }) {
        out.push((row.path.clone(), false));
    }
    let at = match &row.content {
        RowContent::OpChoice { .. } => row.path.key("params"),
        _ => row.path.clone(),
    };
    match nested(row) {
        Some(Rows::Group(group)) => {
            if !group.advanced.is_empty() {
                out.push((at, true));
            }
            for row in group.rows.iter().chain(&group.advanced) {
                sections_of(row, out);
            }
        }
        Some(Rows::Elements(elements)) => elements.iter().for_each(|row| sections_of(row, out)),
        None => {}
    }
}

/// Whether `path` is `at` or inside it.
fn is_under(path: &ParamPath, at: &ParamPath) -> bool {
    path.segments().starts_with(at.segments())
}

/// Where `path` is after element `index` of `list` was removed: `None` in that
/// element, and one element on in a later one.
fn after_removal(path: &ParamPath, list: &ParamPath, index: usize) -> Option<ParamPath> {
    let depth = list.segments().len();
    let at = match path.segments().get(depth) {
        Some(PathSegment::Index(at)) if is_under(path, list) && *at >= index => *at,
        _ => return Some(path.clone()),
    };
    let element = (at > index).then(|| list.index(at - 1))?;
    Some(element.join(&path_of(&path.segments()[depth + 1..])))
}

fn path_of(segments: &[PathSegment]) -> ParamPath {
    segments
        .iter()
        .fold(ParamPath::root(), |path, segment| match segment {
            PathSegment::Key(key) => path.key(key),
            PathSegment::Index(index) => path.index(*index),
        })
}

/// What a person did to a sheet in one frame.
pub(crate) struct SheetResponse {
    /// The edits, in the order to apply them in: a typed value before the press
    /// of a button that ended the typing, since a removal renumbers the
    /// elements and a reset covers what was typed.
    pub(crate) edits: Vec<(ParamPath, Edit)>,
    /// The row whose box has the keyboard.
    pub(crate) focused: Option<ParamPath>,
    /// How much of the height drawn is the text of problems.
    pub(crate) problem_height: f32,
}

/// Draws `sheet` and returns the edits a person made in this frame, for the
/// caller to apply with [`apply_edit`] and build the sheet again. `problems`
/// are shown at the rows they name, beside the sheet's own, and above the
/// first row where no visible row has their path.
///
/// Takes the width `ui` has, and as much height as the rows need. A `ui` holds
/// one sheet, since the ids of a sheet's controls come from the `ui`'s scope and
/// the rows' paths.
pub(crate) fn show_sheet(ui: &mut egui::Ui, sheet: &Sheet, problems: &[Problem]) -> SheetResponse {
    let mut problems: Vec<Problem> = problems.to_vec();
    problems.extend(sheet.unplaced_problems.iter().map(Problem::from));
    collect_problems(&sheet.root, &mut problems);
    let width = ui.available_width();
    let mut form = Form {
        id: ui.scope_id().with("property_sheet"),
        controls_x: ui.cursor().left() + (width * 0.42).clamp(90.0, 260.0),
        problems,
        // The keys of a tooltip start at the whole value's.
        key_base: 0,
        edits: Vec::new(),
        focused: None,
        problem_height: 0.0,
    };
    let unplaced: Vec<Problem> = form
        .problems
        .iter()
        .filter(|problem| !has_row(&sheet.root, &problem.path))
        .cloned()
        .collect();
    for problem in &unplaced {
        let text = if problem.path.is_root() {
            problem.message.clone()
        } else {
            format!("{}: {}", problem.path, problem.message)
        };
        form.problem_height += show_problem(ui, &text);
    }
    form.group(ui, &sheet.root, &ParamPath::root());
    let mut edits = form.edits;
    edits.sort_by_key(|(_, edit)| !matches!(edit, Edit::Set(_)));
    SheetResponse {
        edits,
        focused: form.focused,
        problem_height: form.problem_height,
    }
}

/// Draws `text`, saying what is wrong, as a line of its own, and returns the
/// height it adds to `ui`, with the space between it and the next line.
pub(crate) fn show_problem(ui: &mut egui::Ui, text: &str) -> f32 {
    let top = ui.cursor().top();
    ui.colored_label(ui.visuals().error_fg_color, text);
    ui.cursor().top() - top
}

/// Adds the problem of every row of `group` to `out`.
fn collect_problems(group: &Group, out: &mut Vec<Problem>) {
    fn of_rows<'r>(rows: impl Iterator<Item = &'r Row>, out: &mut Vec<Problem>) {
        for row in rows {
            out.extend(row.problem.as_ref().map(Problem::from));
            match nested(row) {
                Some(Rows::Group(group)) => collect_problems(group, out),
                Some(Rows::Elements(elements)) => of_rows(elements.iter(), out),
                None => {}
            }
        }
    }
    of_rows(group.rows.iter().chain(&group.advanced), out);
}

/// Whether a row that is not hidden has `path`.
fn has_row(group: &Group, path: &ParamPath) -> bool {
    fn in_rows<'r>(mut rows: impl Iterator<Item = &'r Row>, path: &ParamPath) -> bool {
        rows.any(|row| {
            !row.hidden
                && is_under(path, &row.path)
                && (row.path == *path
                    || match nested(row) {
                        Some(Rows::Group(group)) => has_row(group, path),
                        Some(Rows::Elements(elements)) => in_rows(elements.iter(), path),
                        None => false,
                    })
        })
    }
    in_rows(group.rows.iter().chain(&group.advanced), path)
}

/// One frame of a form.
struct Form {
    id: egui::Id,
    /// Where every row's control starts, whatever the row's indentation.
    controls_x: f32,
    problems: Vec<Problem>,
    /// How many segments of a row's path a tooltip leaves out: those down to
    /// the params of the op choice the row is in, since a command line gives
    /// an op's settings by the keys under them.
    key_base: usize,
    edits: Vec<(ParamPath, Edit)>,
    focused: Option<ParamPath>,
    problem_height: f32,
}

/// Draws `contents` with ids that follow from `id` alone. egui numbers the
/// widgets of a `Ui` in the order they are drawn, so a line that appears above
/// a control would otherwise give its id, and with it the drag or the typing it
/// holds, to another control.
pub(crate) fn keyed<R>(
    ui: &mut egui::Ui,
    id: egui::Id,
    contents: impl FnOnce(&mut egui::Ui) -> R,
) -> R {
    ui.scope_builder(egui::UiBuilder::new().scope_id(id), contents)
        .inner
}

impl Form {
    /// The id of the control `part` of the row at `path`.
    fn part(&self, path: &ParamPath, part: &str) -> egui::Id {
        self.id.with((path.to_string(), part))
    }

    /// The id a section's open state is stored under.
    fn section_id(&self, path: &ParamPath, advanced: bool) -> egui::Id {
        if advanced {
            self.part(path, "advanced")
        } else {
            self.id.with(path.to_string())
        }
    }

    /// Lets each open section in the elements of `list` after `index` stay open
    /// when that element is removed and they move up by one.
    fn move_sections(&self, ctx: &egui::Context, list: &Row, index: usize) {
        use egui::collapsing_header::CollapsingState;
        let RowContent::List { elements } = &list.content else {
            return;
        };
        let mut sections = Vec::new();
        for element in &elements[index..] {
            sections_of(element, &mut sections);
        }
        let open: Vec<_> = sections
            .iter()
            .filter(|(path, advanced)| {
                CollapsingState::load(ctx, self.section_id(path, *advanced))
                    .is_some_and(|state| state.is_open())
            })
            .filter_map(|(path, advanced)| {
                Some((after_removal(path, &list.path, index)?, *advanced))
            })
            .collect();
        let set = |(path, advanced): &(ParamPath, bool), open| {
            let id = self.section_id(path, *advanced);
            let mut state = CollapsingState::load_with_default_open(ctx, id, false);
            state.set_open(open);
            state.store(ctx);
        };
        sections.iter().for_each(|section| set(section, false));
        open.iter().for_each(|section| set(section, true));
    }

    fn edit(&mut self, path: &ParamPath, edit: Edit) {
        self.edits.push((path.clone(), edit));
    }

    /// The rows of `group`, at `path`, then its advanced rows in a section of
    /// their own.
    fn group(&mut self, ui: &mut egui::Ui, group: &Group, path: &ParamPath) {
        for row in &group.rows {
            self.row(ui, row, None);
        }
        if group.advanced.iter().any(|row| !row.hidden) {
            let count = group.advanced.iter().map(changed).sum();
            let problems = self
                .problems
                .iter()
                .filter(|p| {
                    group
                        .advanced
                        .iter()
                        .any(|row| is_under(&p.path, &row.path))
                })
                .count();
            let id = self.section_id(path, true);
            self.section(
                ui,
                id,
                |_, ui| header_label(ui, "Advanced", count > 0),
                |_, ui| header_counts(ui, count, problems),
                |form, ui| {
                    for row in &group.advanced {
                        form.row(ui, row, None);
                    }
                },
            );
        }
    }

    /// A collapsible section, closed until it is opened: a triangle, the
    /// label `label` draws, whose click also opens it, what `after` draws on
    /// the same line, and `body` below, indented.
    fn section(
        &mut self,
        ui: &mut egui::Ui,
        id: egui::Id,
        label: impl FnOnce(&mut Self, &mut egui::Ui) -> egui::Response,
        after: impl FnOnce(&mut Self, &mut egui::Ui),
        body: impl FnOnce(&mut Self, &mut egui::Ui),
    ) {
        let mut state =
            egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, false);
        let header = ui.horizontal(|ui| {
            // The label names the section and toggles it; the triangle is its
            // picture, and one control is enough for a screen reader.
            let icon = state.show_toggle_button(ui, egui::collapsing_header::paint_default_icon);
            let label = keyed(ui, id.with("label"), |ui| label(self, ui));
            let clicked = label.clicked();
            let icon = icon.labelled_by(label.id);
            after(self, ui);
            (icon, clicked)
        });
        if header.inner.1 {
            state.toggle(ui);
        }
        state.show_body_indented(&header.response, ui, |ui| body(self, ui));
        state.store(ui.ctx());
    }

    /// One row, with what is wrong with it below. `remove` is the list and the
    /// index the row is an element of, which adds a button that removes it.
    fn row(&mut self, ui: &mut egui::Ui, row: &Row, remove: Option<(&Row, usize)>) {
        if row.hidden {
            return;
        }
        match &row.content {
            RowContent::Group(_) | RowContent::List { .. } => {
                let id = self.section_id(&row.path, false);
                self.section(
                    ui,
                    id,
                    |form, ui| {
                        let label = header_label(ui, &row.label, row.is_changed());
                        form.tooltip(label, row)
                    },
                    |form, ui| {
                        if let RowContent::List { elements } = &row.content {
                            let s = if elements.len() == 1 { "" } else { "s" };
                            ui.weak(format!("{} element{s}", elements.len()));
                        }
                        let problems = form
                            .problems
                            .iter()
                            .filter(|p| p.path != row.path && is_under(&p.path, &row.path))
                            .count();
                        let count = match &row.content {
                            RowContent::Group(group) => changed_in(group),
                            _ => 0,
                        };
                        header_counts(ui, count, problems);
                        form.reset_button(ui, row);
                        form.remove_button(ui, remove);
                    },
                    |form, ui| form.inside(ui, row),
                );
                self.problem_of(ui, row);
            }
            RowContent::Optional { inner } => {
                self.line(ui, row, remove, |form, ui, label| {
                    let mut set = inner.is_some();
                    let text = if set { "" } else { "not set" };
                    let id = form.part(&row.path, "present");
                    let present = keyed(ui, id, |ui| ui.checkbox(&mut set, text));
                    set_widget_name(&present, &format!("Set {}", row.label));
                    if present.changed() {
                        form.edit(&row.path, Edit::SetPresent(set));
                    }
                    if let Some(inner) = inner.as_deref().filter(|row| nested(row).is_none()) {
                        form.control(ui, inner, label);
                    }
                });
                self.problem_of(ui, row);
                if let Some(inner) = inner.as_deref().filter(|row| nested(row).is_some()) {
                    ui.indent(self.part(&row.path, "set"), |ui| {
                        self.inside(ui, inner);
                    });
                }
            }
            RowContent::Variant { .. } | RowContent::OpChoice { .. } => {
                self.line(ui, row, remove, |form, ui, label| {
                    form.control(ui, row, label);
                });
                self.problem_of(ui, row);
                self.inside(ui, row);
            }
            _ => {
                self.line(ui, row, remove, |form, ui, label| {
                    form.control(ui, row, label);
                });
                self.problem_of(ui, row);
            }
        }
    }

    /// What is inside a row, below its line: the rows of a group, the elements
    /// of a list, or what the chosen alternative is good for and its settings.
    fn inside(&mut self, ui: &mut egui::Ui, row: &Row) {
        match &row.content {
            RowContent::Group(group) => self.group(ui, group, &row.path),
            RowContent::List { elements } => {
                let drawn = self.edits.len();
                for (index, element) in elements.iter().enumerate() {
                    self.row(ui, element, Some((row, index)));
                }
                // After the elements, since each section stores its own state
                // when it has been drawn.
                let removed = self.edits[drawn..]
                    .iter()
                    .find_map(|(path, edit)| match edit {
                        Edit::RemoveElement(index) if *path == row.path => Some(*index),
                        _ => None,
                    });
                if let Some(index) = removed {
                    self.move_sections(ui.ctx(), row, index);
                }
                let id = self.part(&row.path, "add");
                let add = keyed(ui, id, |ui| ui.small_button("Add"));
                set_widget_name(&add, &format!("Add to {}", row.label));
                if add.clicked() {
                    self.edit(&row.path, Edit::AddElement);
                }
            }
            RowContent::Variant {
                choices,
                selected,
                fields,
            } => {
                let indent = self.part(&row.path, "variant");
                ui.indent(indent, |ui| {
                    good_for(ui, selected.map(|i| &choices[i]));
                    self.group(ui, fields, &row.path);
                });
            }
            RowContent::OpChoice {
                choices,
                selected,
                params,
            } => {
                good_for(ui, selected.map(|i| &choices[i]));
                let path = row.path.key("params");
                let count = changed_in(params);
                ui.horizontal(|ui| {
                    // As high with the button as without it.
                    ui.set_min_height(ui.spacing().interact_size.y);
                    if count == 0 {
                        ui.weak("Every setting is at its default.");
                        return;
                    }
                    let s = if count == 1 { "" } else { "s" };
                    ui.label(format!("{count} setting{s} changed."));
                    let id = self.part(&path, "reset");
                    let reset = keyed(ui, id, |ui| ui.small_button("Reset All"))
                        .on_hover_text("Set every setting of this op back to its default.");
                    if reset.clicked() {
                        self.edit(&path, Edit::Reset);
                    }
                });
                ui.add_space(4.0);
                let base = std::mem::replace(&mut self.key_base, path.segments().len());
                self.group(ui, params, &path);
                self.key_base = base;
            }
            _ => {}
        }
    }

    /// The line of a row that is not a section: its label, the control
    /// `control` draws, and the buttons that reset and remove it.
    fn line(
        &mut self,
        ui: &mut egui::Ui,
        row: &Row,
        remove: Option<(&Row, usize)>,
        control: impl FnOnce(&mut Self, &mut egui::Ui, egui::Id),
    ) {
        ui.horizontal(|ui| {
            let gap = ui.spacing().item_spacing.x;
            let width = (self.controls_x - ui.cursor().left() - gap).max(40.0);
            let size = egui::vec2(width, ui.spacing().interact_size.y);
            let label = ui
                .allocate_ui_with_layout(
                    size,
                    egui::Layout::left_to_right(egui::Align::Center),
                    |ui| {
                        ui.set_min_width(width);
                        let text = label_text(ui, &row.label, row.is_changed());
                        let label = egui::Label::new(text)
                            .truncate()
                            .show_tooltip_when_elided(false)
                            .sense(egui::Sense::hover());
                        keyed(ui, self.part(&row.path, "label"), |ui| ui.add(label))
                    },
                )
                .inner;
            let label = self.tooltip(label, row).id;
            control(self, ui, label);
            // An op choice's own reset is of the op alone, so it is drawn only
            // where that is not the default.
            let resets = match &row.content {
                RowContent::OpChoice { .. } => {
                    row.default.as_ref().map(|d| &d["op"]) != Some(&row.value["op"])
                }
                _ => true,
            };
            if resets {
                self.reset_button(ui, row);
            }
            self.remove_button(ui, remove);
        });
    }

    /// The button that sets a changed row back to its default. That of an op
    /// choice chooses the default op, as the drop-down does, so that each op's
    /// settings are kept.
    fn reset_button(&mut self, ui: &mut egui::Ui, row: &Row) {
        let Some(default) = row.default.as_ref().filter(|_| row.is_changed()) else {
            return;
        };
        let hover = match value_text(row, default) {
            Some(default) => format!("Set back to the default, {default}."),
            None => "Set back to the default.".to_string(),
        };
        let id = self.part(&row.path, "reset");
        let reset = keyed(ui, id, |ui| ui.small_button("Reset")).on_hover_text(hover);
        set_widget_name(&reset, &format!("Reset {}", row.label));
        if reset.clicked() {
            let edit = match (&row.content, default["op"].as_str()) {
                (RowContent::OpChoice { .. }, Some(op)) => Edit::SelectOp(op.to_string()),
                _ => Edit::Reset,
            };
            self.edit(&row.path, edit);
        }
    }

    /// The button that removes element `index` of `list`.
    fn remove_button(&mut self, ui: &mut egui::Ui, remove: Option<(&Row, usize)>) {
        let Some((list, index)) = remove else { return };
        let id = self.part(&list.path.index(index), "remove");
        let button = keyed(ui, id, |ui| ui.small_button("Remove"));
        set_widget_name(&button, &format!("Remove {} [{index}]", list.label));
        if button.clicked() {
            self.edit(&list.path, Edit::RemoveElement(index));
        }
    }

    /// What is wrong at `row` itself, under it.
    fn problem_of(&mut self, ui: &mut egui::Ui, row: &Row) {
        for problem in self.problems.iter().filter(|p| p.path == row.path) {
            self.problem_height += show_problem(ui, &problem.message);
        }
    }

    /// The control of a row that holds one value, or that chooses one
    /// alternative. `label` is the widget that names it.
    fn control(&mut self, ui: &mut egui::Ui, row: &Row, label: egui::Id) {
        let id = self.part(&row.path, "control");
        let edit = keyed(ui, id, |ui| self.control_edit(ui, row, label));
        if let Some(edit) = edit {
            self.edit(&row.path, edit);
        }
    }

    /// Draws the control, and returns the edit made with it.
    fn control_edit(&mut self, ui: &mut egui::Ui, row: &Row, label: egui::Id) -> Option<Edit> {
        match &row.content {
            RowContent::Bool => {
                let mut on = row.value == Value::Bool(true);
                let response = ui.checkbox(&mut on, "").labelled_by(label);
                response.changed().then(|| Edit::Set(Value::Bool(on)))
            }
            RowContent::Integer { min, max } => {
                let (new, focused) = integer(ui, row, *min, *max, label);
                self.focus(row, focused);
                new.map(Edit::Set)
            }
            RowContent::Float => {
                let (new, focused) = float(ui, row, label);
                self.focus(row, focused);
                new.map(Edit::Set)
            }
            RowContent::String => {
                let mut text = row.value.as_str().unwrap_or_default().to_string();
                let response = ui
                    .add(egui::TextEdit::singleline(&mut text).desired_width(160.0))
                    .labelled_by(label);
                self.focus(row, response.has_focus());
                response.changed().then(|| Edit::Set(Value::String(text)))
            }
            RowContent::Enum { choices } => {
                let selected = choices
                    .iter()
                    .position(|c| row.value.as_str() == Some(c.name));
                let default = row.default.as_ref().and_then(Value::as_str);
                self.choice(ui, row, choices, selected, default, label)
                    .map(|name| Edit::Set(Value::String(name)))
            }
            RowContent::Variant {
                choices, selected, ..
            } => {
                let default = row.default.as_ref().and_then(|d| d["kind"].as_str());
                self.choice(ui, row, choices, *selected, default, label)
                    .map(Edit::SelectVariant)
            }
            RowContent::OpChoice {
                choices, selected, ..
            } => {
                let default = row.default.as_ref().and_then(|d| d["op"].as_str());
                self.choice(ui, row, choices, *selected, default, label)
                    .map(Edit::SelectOp)
            }
            // The kinds with rows inside them have no control of their own,
            // and a kind added to the model later shows its value.
            _ => {
                ui.weak(row.value.to_string());
                None
            }
        }
    }

    /// Notes that the box of `row` has the keyboard, where it does.
    fn focus(&mut self, row: &Row, focused: bool) {
        if focused {
            self.focused = Some(row.path.clone());
        }
    }

    /// The drop-down of `choices`, whose list says under each name what the
    /// alternative is good for, so that a person can read about all of them
    /// before choosing one. Returns the name of the one chosen.
    fn choice(
        &self,
        ui: &mut egui::Ui,
        row: &Row,
        choices: &[Choice],
        selected: Option<usize>,
        default: Option<&str>,
        label: egui::Id,
    ) -> Option<String> {
        let mut chosen = None;
        let shown = selected.map_or("(none)", |i| choices[i].label);
        let screen = ui.ctx().content_rect();
        let width = (screen.width() - 60.0).clamp(160.0, 580.0);
        let response = egui::ComboBox::from_id_salt(self.part(&row.path, "choice"))
            .selected_text(shown)
            .height((screen.height() * 0.75).max(120.0))
            .show_ui(ui, |ui| {
                ui.set_width(width);
                for (i, choice) in choices.iter().enumerate() {
                    let text = alternative_text(
                        ui,
                        choice,
                        selected == Some(i),
                        default == Some(choice.name),
                    );
                    let entry = ui.add(egui::Button::selectable(selected == Some(i), text).wrap());
                    set_widget_name(&entry, choice.label);
                    if entry.clicked() && selected != Some(i) {
                        chosen = Some(choice.name.to_string());
                    }
                }
            })
            .response
            .labelled_by(label);
        if let Some(choice) = selected.map(|i| &choices[i]).filter(|c| !c.doc.is_empty()) {
            response.on_hover_ui(|ui| {
                ui.label(doc_text(ui, &plain_text(choice.doc)));
            });
        }
        chosen
    }

    /// Puts what a person needs to know about `row` in the tooltip of its
    /// label: its doc, its default, what it takes and its key.
    fn tooltip(&self, label: egui::Response, row: &Row) -> egui::Response {
        let key = path_of(row.path.segments().get(self.key_base..).unwrap_or_default());
        label.on_hover_ui(|ui| {
            ui.strong(&row.label);
            if !row.doc.is_empty() {
                ui.label(doc_text(ui, &plain_text(row.doc)));
            }
            let mut facts = Vec::new();
            if let Some(range) = row.range.as_ref().and_then(range_words) {
                facts.push(format!("Takes {range}."));
            }
            if let Some(default) = row.default.as_ref().and_then(|d| value_text(row, d)) {
                facts.push(format!("Default: {default}."));
            }
            if !facts.is_empty() {
                ui.label(facts.join(" "));
            }
            ui.weak(egui::RichText::new(key.to_string()).monospace());
        })
    }
}

/// A row's label, stronger where the row is changed.
fn label_text(ui: &egui::Ui, label: &str, changed: bool) -> egui::RichText {
    let text = egui::RichText::new(label);
    if changed {
        text.color(ui.visuals().strong_text_color()).strong()
    } else {
        // Set, since a label that takes a click is otherwise drawn brighter.
        text.color(ui.visuals().text_color())
    }
}

/// The label of a section, which a click opens and closes.
fn header_label(ui: &mut egui::Ui, label: &str, changed: bool) -> egui::Response {
    let text = label_text(ui, label, changed);
    ui.add(
        egui::Label::new(text)
            .selectable(false)
            .sense(egui::Sense::click()),
    )
}

/// How many settings inside a section are changed and how many have a
/// problem, so that a closed section does not hide either.
fn header_counts(ui: &mut egui::Ui, changed: usize, problems: usize) {
    if changed > 0 {
        ui.weak(format!("{changed} changed"));
    }
    if problems > 0 {
        let s = if problems == 1 { "" } else { "s" };
        ui.colored_label(
            ui.visuals().error_fg_color,
            format!("{problems} problem{s}"),
        );
    }
}

/// What the chosen alternative is good for, where the schema says.
fn good_for(ui: &mut egui::Ui, choice: Option<&Choice>) {
    if let Some(choice) = choice.filter(|choice| !choice.good_for.is_empty()) {
        let text = format!("Good for: {}", plain_text(choice.good_for));
        ui.label(doc_text(ui, &text));
    }
}

/// One entry of a choice's list: its name, and below it what it is good for,
/// or what it is where the schema does not say what for.
fn alternative_text(
    ui: &egui::Ui,
    choice: &Choice,
    selected: bool,
    default: bool,
) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    let style = ui.style();
    let mut name = choice.label.to_string();
    if default {
        name.push_str(" (default)");
    }
    let visuals = ui.visuals();
    // On the selected entry's background both take the colour made for it.
    let (strong, body) = if selected {
        let on_selection = visuals.selection.stroke.color;
        (on_selection, on_selection)
    } else {
        (visuals.strong_text_color(), visuals.text_color())
    };
    egui::RichText::new(name).color(strong).append_to(
        &mut job,
        style,
        egui::FontSelection::Default,
        egui::Align::Min,
    );
    let text = if choice.good_for.is_empty() {
        plain_text(choice.doc)
    } else {
        format!("Good for: {}", plain_text(choice.good_for))
    };
    if !text.is_empty() {
        append_doc(ui, &mut job, &format!("\n{text}"), Some(body));
    }
    job
}

/// A schema text laid out: what it quotes in backticks, such as a key, in the
/// code style and without them.
fn doc_text(ui: &egui::Ui, text: &str) -> egui::text::LayoutJob {
    let mut job = egui::text::LayoutJob::default();
    append_doc(ui, &mut job, text, None);
    job
}

fn append_doc(
    ui: &egui::Ui,
    job: &mut egui::text::LayoutJob,
    text: &str,
    color: Option<egui::Color32>,
) {
    for (i, part) in text.split('`').enumerate() {
        let part = egui::RichText::new(part);
        let part = match color {
            Some(color) => part.color(color),
            None => part,
        };
        // Every second part was between two backticks.
        let part = if i % 2 == 1 { part.code() } else { part };
        part.append_to(
            job,
            ui.style(),
            egui::FontSelection::Default,
            egui::Align::Min,
        );
    }
}

/// The numbers `range` holds, in words; `None` where it has no limit.
fn range_words(range: &Range) -> Option<String> {
    // A whole float is written as its box shows it, "0" rather than "0.0".
    let words = |limit: Limit| {
        let text = limit.to_string();
        text.strip_suffix(".0").unwrap_or(&text).to_string()
    };
    match (range.start.map(words), range.end.map(words)) {
        (None, None) => None,
        (Some(start), None) => Some(format!("at least {start}")),
        (None, Some(end)) if range.end_inclusive => Some(format!("at most {end}")),
        (None, Some(end)) => Some(format!("below {end}")),
        (Some(start), Some(end)) if range.end_inclusive => Some(format!("{start} to {end}")),
        (Some(start), Some(end)) => Some(format!("at least {start} and below {end}")),
    }
}

/// A value of `row` in the words of its control; `None` for a value of more
/// than one part.
fn value_text(row: &Row, value: &Value) -> Option<String> {
    let of_choices = |choices: &[Choice], name: Option<&str>| {
        let name = name?;
        let choice = choices.iter().find(|choice| choice.name == name)?;
        Some(choice.label.to_string())
    };
    let unit = row.unit.map_or(String::new(), |unit| format!(" {unit}"));
    match (&row.content, value) {
        (_, Value::Null) => Some("not set".to_string()),
        (RowContent::Bool, Value::Bool(on)) => Some(if *on { "on" } else { "off" }.to_string()),
        (RowContent::Enum { choices }, _) => of_choices(choices, value.as_str()),
        (RowContent::Variant { choices, .. }, _) => of_choices(choices, value["kind"].as_str()),
        (RowContent::OpChoice { choices, .. }, _) => of_choices(choices, value["op"].as_str()),
        (RowContent::String, Value::String(text)) => Some(format!("{text:?}")),
        (RowContent::Integer { .. }, Value::Number(n)) => Some(format!("{n}{unit}")),
        (RowContent::Float, _) => Some(format!("{}{unit}", float_text(float_of(value)?))),
        (RowContent::Optional { inner: Some(inner) }, _) => value_text(inner, value),
        _ => None,
    }
}

/// The float a JSON value holds, where a non-finite one is a string.
fn float_of(value: &Value) -> Option<f64> {
    match value.as_str() {
        Some("inf") => Some(f64::INFINITY),
        Some("-inf") => Some(f64::NEG_INFINITY),
        Some("nan") => Some(f64::NAN),
        _ => value.as_f64(),
    }
}

/// A float as its box shows it: six significant digits at most, with an
/// exponent where the digits would not say the size at a glance.
fn float_text(value: f64) -> String {
    if value.is_nan() {
        return "nan".to_string();
    }
    if value == 0.0 || !value.is_finite() {
        return value.to_string();
    }
    let short: f64 = format!("{value:.5e}").parse().unwrap_or(value);
    if (1e-4..1e7).contains(&short.abs()) {
        short.to_string()
    } else {
        format!("{short:e}")
    }
}

/// Text typed into the box of a number that showed `shown`, without the unit
/// a person may type after it.
fn typed<'t>(text: &'t str, unit: Option<&str>) -> &'t str {
    let text = text.trim();
    let bare = unit.and_then(|unit| text.strip_suffix(unit));
    bare.unwrap_or(text).trim()
}

/// The box of a number at `value`: dragged, or clicked and typed into, which
/// takes the value on Enter or when the focus leaves it. `shown` is what it
/// shows for `value`; typing that same text changes nothing, though it can
/// have fewer digits than the value. Returns the number, and whether the box has
/// the keyboard.
fn number_box(
    ui: &mut egui::Ui,
    row: &Row,
    value: f64,
    limits: RangeInclusive<f64>,
    speed: f64,
    show: fn(f64) -> String,
    label: egui::Id,
) -> (f64, bool) {
    let mut new = value;
    let shown = show(value);
    let unit = row.unit;
    let mut widget = egui::DragValue::new(&mut new)
        .speed(speed)
        .range(limits)
        // A value outside the range is a problem to show, not one to change
        // without being asked.
        .clamp_existing_to_range(false)
        .update_while_editing(false)
        .custom_formatter(move |value, _| show(value))
        .custom_parser(move |text| {
            let text = typed(text, unit);
            if text == shown {
                return Some(value);
            }
            text.replace('\u{2212}', "-").parse().ok()
        });
    if let Some(unit) = row.unit {
        widget = widget.suffix(format!(" {unit}"));
    }
    let focused = ui.add(widget).labelled_by(label).has_focus();
    (new, focused)
}

/// The limits a box holds a number between: the ends of `range` that are
/// themselves allowed. A value past an end that is not is refused by the edit,
/// which says so.
fn box_limits(range: Option<&Range>) -> (f64, f64) {
    let start = range.and_then(|range| range.start);
    let end = range.filter(|range| range.end_inclusive);
    (
        start.map_or(f64::NEG_INFINITY, |start| start.as_f64()),
        end.and_then(|range| range.end)
            .map_or(f64::INFINITY, |end| end.as_f64()),
    )
}

/// How large a row's numbers are, which a drag's speed follows.
fn magnitude(row: &Row, value: f64) -> f64 {
    let default = row.default.as_ref().and_then(float_of).unwrap_or(0.0);
    // On a logarithmic scale a drag multiplies, so it follows the value.
    let size = if row.log_scale { value } else { default };
    [size, value]
        .into_iter()
        .map(f64::abs)
        .find(|size| size.is_finite() && *size > 0.0)
        .unwrap_or(1.0)
}

/// The box of a float row: its new value where it changed, and whether it has
/// the keyboard.
fn float(ui: &mut egui::Ui, row: &Row, label: egui::Id) -> (Option<Value>, bool) {
    let value = float_of(&row.value).unwrap_or(f64::NAN);
    let (low, high) = if row.allow_non_finite {
        // A box that held the number to its range would not take "inf".
        (f64::NEG_INFINITY, f64::INFINITY)
    } else {
        box_limits(row.range.as_ref())
    };
    let speed = magnitude(row, value).min(1e6) * 0.01;
    let (new, focused) = number_box(ui, row, value, low..=high, speed, float_text, label);
    // A NaN is not equal to itself, but leaving it is no change.
    if new == value || (new.is_nan() && value.is_nan()) {
        return (None, focused);
    }
    let new = if new.is_finite() {
        json!(new)
    } else {
        Value::String(float_text(new))
    };
    (Some(new), focused)
}

/// The box of an integer row: its new value where it changed, and whether it has
/// the keyboard.
fn integer(
    ui: &mut egui::Ui,
    row: &Row,
    min: i128,
    max: i128,
    label: egui::Id,
) -> (Option<Value>, bool) {
    fn show(value: f64) -> String {
        format!("{}", value.round() as i128)
    }
    let value = row
        .value
        .as_i64()
        .map(i128::from)
        .or(row.value.as_u64().map(i128::from));
    let value = value.unwrap_or(0);
    let (low, high) = box_limits(row.range.as_ref());
    let limits = low.max(min as f64)..=high.min(max as f64);
    let speed = (magnitude(row, value as f64) * 0.01).clamp(0.05, 1e6);
    let (new, focused) = number_box(ui, row, value as f64, limits, speed, show, label);
    if new == value as f64 {
        return (None, focused);
    }
    let new = (new.round() as i128).clamp(min, max);
    if new == value {
        return (None, focused);
    }
    let new = i64::try_from(new)
        .map(Value::from)
        .or_else(|_| u64::try_from(new).map(Value::from));
    (new.ok(), focused)
}
