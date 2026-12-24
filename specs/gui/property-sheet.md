# Property sheet

The property sheet is a form in the viewer that edits the settings of an
operation, such as the step that finds a patch's normal. It is drawn from a
description of those settings, their *schema*: each setting's name, its type,
its default, the values it takes and a text that says what it does. The form
therefore has a row for every setting with no code written for it, and it says
what the settings say about themselves. Where a setting chooses between
alternatives, such as one step or another, the form explains what each
alternative is good for before one is chosen.

The model behind the form, its rows, their problems and the edits a row takes,
is [params.md § The property sheet model](../params.md#the-property-sheet-model).
It names no widget. This spec is its egui renderer, which names no operation.
The forms in the viewer are the dialog of the normal steps' settings, which
`Refine All Normals ▸ With Settings...` opens over a reconstruction and Track
View's *Normal With Settings...* over one bench track
([edits/refine-all-normals.md](edits/refine-all-normals.md) § "The settings
dialog") and the Expand All Track Views dialog
([edits/expand-all-track-views.md](edits/expand-all-track-views.md) § "The
settings dialog").

## Interface

The renderer is
[`property_sheet.rs`](../../crates/sfm-explorer/src/property_sheet.rs).

```rust
pub(crate) struct Problem { pub(crate) path: ParamPath, pub(crate) message: String }

/// The edits, in the order to apply them in, and the row whose box has the
/// keyboard.
pub(crate) struct SheetResponse {
    pub(crate) edits: Vec<(ParamPath, Edit)>,
    pub(crate) focused: Option<ParamPath>,
}

/// Draws any sheet and returns what a person did in this frame.
pub(crate) fn show_sheet(ui: &mut egui::Ui, sheet: &Sheet, problems: &[Problem])
    -> SheetResponse;

pub(crate) struct PropertySheet { /* schema, value, each op's kept params */ }
impl PropertySheet {
    pub(crate) fn new(schema: Schema) -> Self;
    pub(crate) fn value(&self) -> &Value;
    pub(crate) fn problem(&self) -> Option<Problem>;
    pub(crate) fn refusal(&self) -> Option<&Problem>;
    pub(crate) fn just_refused(&self) -> bool;
    pub(crate) fn forget_refusal(&mut self);
    pub(crate) fn apply(&mut self, path: &ParamPath, edit: Edit);
    pub(crate) fn show(&mut self, ui: &mut egui::Ui, problems: &[Problem]) -> bool;
}
```

`show_sheet` changes nothing: the caller applies the edits with `apply_edit`
and builds the sheet again. `PropertySheet` is the caller most forms want. It
holds the value, applies the edits, and remembers two things a value cannot
hold: why the last edit was refused, and the params of each op that is not
chosen now. `show` returns whether anything changed, so that a check that
costs more than the schema's, such as an op's own, runs only then. Its result
goes back in as `problems`.

```rust
let mut sheet = PropertySheet::new(Options::schema());
// Each frame, in a dialog or a panel:
egui::ScrollArea::vertical().show(ui, |ui| {
    if sheet.show(ui, &problems) {
        problems = check(sheet.value());
    }
});
```

Both draw into the `Ui` they are given, at its width, and take the height the
rows need. The scroll area is the caller's, so one form serves a dialog of
fixed size and a dock panel. A `Ui` holds one sheet, since the ids of a sheet's
controls come from the `Ui`'s scope and the rows' paths.

`problem` is what is wrong with the value held. A refused edit is not in the
value, so it is not a problem, and what the value makes can still be run. A form
that is closed and opened again calls `forget_refusal`. The press of a button
can itself end the typing of the value that is refused, so a button that runs the
settings asks `just_refused` and lets that one press only show the refusal.
`refusal` is the text the row shows, for a form that also says it outside the
scroll area, where it stays in sight. `problem_height` is how much of the height
drawn was such text and the text of problems, for a form that keeps its size when
the text comes or goes.

## The rows

A row is a line with the setting's label on the left and its control on the
right. Every control of a form starts at the same distance from the left,
however deep its row is nested, so a column of values can be read down. A label
too long for its column is cut off with an ellipsis.

| Row | Control |
|---|---|
| bool | a checkbox |
| integer, float | a number box with the unit after the number: dragged, or clicked and typed into |
| string | a text field |
| enum, tagged variant, op choice | a drop-down of the alternatives |
| optional | a checkbox that sets or clears the value, reading *not set* while it is clear, then the value's own control, or its rows below |
| group | a section, closed until it is opened |
| list | a section with its count of elements, a row and a `Remove` button per element, and an `Add` button |

Rows marked `advanced` are in a section named *Advanced* after the other rows
of their group. A row whose `show_if` condition does not hold is not drawn. A
section opens and closes by a click on its label or its triangle, and a closed
one says how many of its settings are changed and how many have a problem.

**The tooltip of a label** holds the setting's whole text, the values it takes,
its default, and the key it has on a command line, such as
`part.side` for the setting `side` of the group `part`. The key starts under the op's params where the row
is in an op choice, as [the text form](../params.md#the-text-form) writes it.

**A changed row** has a strong label and a `Reset` button, whose hover text
names the default it goes back to. Under an op choice a row is changed when its
setting was set, at its default or not, since only settings that were set are in
the value ([params.md](../params.md#the-property-sheet-model)); there `Reset`
takes the setting out of the value. An op choice has its own `Reset` only where
the op is not the default one, which chooses the default op as the drop-down
does, so that each op's settings are kept, and it says below how many settings
are changed, with a `Reset All` button for them.

**A problem** is written under its row, in the error colour: what the schema
finds wrong with the value, why an edit was refused, or what the caller passed
in. A refused edit leaves the value as it was, and its text goes away with the
next edit, or when its box is clicked into again and left as it was. An edit
made by the press that ended the typing is not the next one, and the text stays.
A problem at a path no row has is written above the first row, with the path.

## Choosing between alternatives

The list a drop-down opens has an entry per alternative: its name, *(default)*
after the one that is, and below the name what the alternative is good for, from
its **good for** text, or its doc where it has none, as an enum's names can. A
person can read about all of them before choosing. The form then shows the
chosen one's good for text above its settings, and its doc is the hover text of
the drop-down.

Choosing another op of an op choice keeps the params of the one before, and
choosing that one again brings them back. The value holds one op's params, so
this memory is `PropertySheet`'s, and lasts as long as it does. It follows an op
choice in a list to its new index when an element before it is removed, and it
is dropped when the group or the optional value that holds the op choice is
reset or cleared. A tagged variant's fields are not kept: another variant starts
at its defaults, as `SelectVariant` gives them.

## Numbers

- A box shows at most six significant digits, and an exponent for a very large
  or very small number. Clicking a box and leaving it, or typing the text it
  showed, changes nothing, so the digits that are not shown are kept.
- A range whose limit is itself allowed holds the box to it: a typed 5000 in a
  setting that takes at most 1024 becomes 1024. A limit that is not allowed,
  the 1 of *at least 0 and below 1*, does not hold the box, since there is no
  nearest number to go to: the edit is refused, and the row says so.
- A setting that takes non-finite numbers takes `inf`, `-inf` and `nan` as typed
  text. Its box is held to no limit, so an ordinary number outside the range is
  refused instead.
- A drag changes a number by about a hundredth of its default per point, and of
  its current value where the setting has a logarithmic scale, so that a drag
  there multiplies.
- A value already outside its range is shown as it is, with the problem, and is
  not changed until a person changes it.

## Names

Each control is named in the accessibility tree by its row's label, through
`Response::labelled_by`, and a button by what it does to which row: `Reset Cell
side`, `Set Count` for an optional value, `Remove Radii [0]` for a list's
element. `get_widgets` lists them
under those names ([mcp-server.md](mcp-server.md) § "`get_widgets`"), so an
agent can fill in a form as a person does. The gestures are those of rule G10 of
[interaction-rules.md](interaction-rules.md).

## Implementation notes

- A section's open state is stored under the form's `Ui` id and the row's path,
  not under the position of the row, so rows that appear or go do not open or
  close others. When an element of a list is removed, the open states of the
  elements after it move with them. They are moved after every element is drawn,
  since a section stores its state at the end of its own drawing.
- Every control, button and label that senses the pointer is drawn in a `Ui`
  whose id is made of the form's id, the row's path and the control's part in
  the row (`keyed`). egui gives a widget without an id one from its position
  among the widgets drawn, and it knows the box that is dragged or typed into
  by that id. An edit can put a problem's line or a `Reset` button above the
  box in use, and with ids by position the drag or the next typed number would
  then go to another setting. The dialog's `Run` and `Cancel` are keyed for the
  same reason, since the line that says why `Run` is greyed is above them.
- The press of a button can end the typing in a box, so one frame can hold both
  edits. `show_sheet` puts the typed value first: its path is the one drawn,
  which a removal before it would make another element's. Where the typed value
  is refused, the refusal outlasts the other edit and follows its row, as it has
  not been drawn yet; a reset of that row itself ends it.
- `PropertySheet` puts the params it kept back by a `Set` of the whole op
  choice. A `Set` of the params alone would merge them into what is there.
- The number box is egui's `DragValue` with `update_while_editing(false)`, so
  half-typed text is never an edit and is never refused.

## Testing

[`property_sheet/tests.rs`](../../crates/sfm-explorer/src/property_sheet/tests.rs)
draws the form headless, on settings structs made for the test, and finds each
control by its accessible name: every row type takes a press or a typed value
and sets it; a hidden row is left out; a changed row is reset; a refused value
is explained and not taken, and is no problem of the value; every control keeps
its id when a line appears above it; a value typed into an element is set before
another is removed; a refusal outlasts the other edit of its frame; what is
remembered of an element follows it, and one next to a removed element stays
open or closed; a caller's problem is shown at its row, counted on a closed
section, or written with its path; an untouched number keeps its digits; the
alternatives are explained before one is chosen; an op choice holds only the
params set and keeps them per op; and a tooltip holds the text, the range, the
default and the key.

## Non-goals

- **Picking a value from the scene.** No field type that is picked, such as a
  point or an image, exists yet
  ([params.md](../params.md#the-property-sheet-model)).
- **Undo inside the form.** A setting goes back by its `Reset`.
- **Saving the settings.** They last as long as the `PropertySheet`.
