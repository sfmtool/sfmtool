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
