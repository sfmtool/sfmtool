# Findings: expand-track-views-viewer

Findings made while giving the op Expand All Track Views its viewer surfaces
(the background task, the Scene panel entry and its settings dialog, and the
MCP tool `expand_all_track_views`), on branch `expand-track-views-viewer`,
and outside that change.

## GUI

**The Expand All Track Views dialog opens with its only section closed, so it shows no setting**
- Location: `crates/sfm-explorer/src/property_sheet.rs`, `section` (`CollapsingState::load_with_default_open(…, false)`); `specs/gui/property-sheet.md`, the row "group: a section, closed until it is opened"; `crates/sfm-explorer/src/expand_all_track_views_prompt.rs`, whose form `crates/sfm-explorer/src/settings_prompt.rs` draws.
- Problem: the property sheet draws every group as a section that is closed until it is opened. The params of Expand All Track Views are one group per source of views and nothing else, and the geometry is the one source, so the dialog opens on a line that names the node, the one label *Geometry* and the buttons, and is only as high as those need, since a settings dialog fits its rows. A person has to open the section to see the switch and the bar, which are all the dialog is for. The Refine All Normals dialog does not have this, because its top row is a choice, whose settings are drawn under it. This follows the property sheet's spec and breaks none of the interaction rules G1–G13; it is a usability gap of the sheet's default for a form whose top level is only groups. Read from the code and from the dialog's test `run_at_the_defaults_gives_the_default_params`, which finds no *Enabled* checkbox until the section is opened; not confirmed by running the viewer.
- Proposed fix: have the sheet draw a group at the top level of a form open until it is closed, or only where the form's top level holds a single group, and say so in `specs/gui/property-sheet.md`; the dialog's tests and `the_dialogs_name_their_fields` then find the settings without opening the section.
- Effort: low.
- Risk: low: no other form in the viewer has a group at its top level.

**Expand All Track Views' sentence says "of 1 points" where one point was searched**
- Location: `crates/sfmtool-ops/src/expand.rs`, `outcome`, whose format string writes `report.searched` and then the word `points`; the viewer's Action Log entry and the `report` of the MCP tool `expand_all_track_views` carry that sentence (`crates/sfm-explorer/src/state/edits/expand_all_track_views.rs`).
- Problem: the sentence counts its observations and candidates through `counted`, which writes the singular for one, but writes the points searched as a bare number followed by `points`. A run over a reconstruction with one searched point reads "added 1 observation to 1 of 1 points (1 candidate)". Not confirmed by running: read from the format string. The viewer's own sentence, which this branch removed for the op's, wrote "1 of 1 point searched".
- Proposed fix: write the searched points with `counted(report.searched, "point", "points")` in `outcome`, and pin the singular in `crates/sfmtool-ops/tests/run_contract.rs`.
- Effort: low.
- Risk: low: the words of one sentence, which `run_contract.rs` pins.

**The reconstruction row's menu does not scroll to an entry that Tab focuses below the window's edge**
- Location: `crates/sfm-explorer/src/context_menu.rs`, `scroll_to_fit`; `crates/sfm-explorer/src/scene_graph/mod.rs`, `show_node_header`, which draws the row's menu through it.
- Problem: in a window too short for the menu, the wheel, a trackpad and the scroll bar bring every entry into the window, but the keyboard does not. Tab moves the focus onto an entry outside the scroll area's visible part, and Enter presses it there, while the menu stays where it was scrolled, so the focused entry is not drawn. Seen in a headless run of the Scene panel in a window 400 points high: after 17 presses of Tab, Enter pressed `Close` while its rectangle was still 247 points below the window's bottom edge. egui scrolls a scroll area to a widget only when asked (`Response::scroll_to_me`), not when the widget gains focus. Before the menu scrolled, such an entry was clipped at the window's edge and focused the same way, so this is not a regression.
- Proposed fix: have the menu's entries ask for the scroll when they gain focus (`response.gained_focus()` then `response.scroll_to_me(None)`), in one helper the entries are drawn through or in `scroll_to_fit` by the focused widget's rectangle, with a headless test that tabs to `Close` in a short window and finds it inside the window.
- Effort: low.
- Risk: low: it changes nothing in a window the menu fits.

## Spec

**The Scene panel spec's list of the reconstruction row's menu entries omits `Clear Inconsistent Colour`**
- Location: `specs/gui/scene-graph.md`, the bullet "Context menu (G3)" under the reconstruction row, whose list ends "`Drop Colour Model`, `Close`", and the list in the same bullet of the entries greyed while a camera model proposal is open, which ends "`Drop Colour Model`"; `crates/sfm-explorer/src/scene_graph/menus.rs`, `show_colour_model_entries`, which draws `Clear Inconsistent Colour` directly under `Drop Colour Model`.
- Problem: the menu holds 26 entries and the bullet names 25. `Clear Inconsistent Colour` is drawn between `Drop Colour Model` and `Close`, as the same spec's own bullet "**`Clear Inconsistent Colour`**, directly under `Drop Colour Model`" and the `ui_basic` test `the_reconstruction_rows_context_menu_lists_every_entry` both say, so the bullet's list has drifted from the code. Whether the entry is greyed while a camera model proposal is open was read from `state::edits::clear_inconsistent_colour_refusal` taking the node's edit refusal as its `edit` argument; not confirmed by running the viewer.
- Proposed fix: add `Clear Inconsistent Colour` after `Drop Colour Model` in the bullet's list of entries, and in its list of the entries a proposal greys once that is confirmed.
- Effort: low.
- Risk: low: a spec sentence only.
