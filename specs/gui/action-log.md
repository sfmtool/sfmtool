# Action Log

## Purpose

The Action Log is a dock panel in SfM Explorer that lists the actions taken in
the viewer, one timestamped line each, oldest first: opening and closing files,
changing the scene graph, moving the selection, framing the view, playing the
image animation, editing a reconstruction, undoing or redoing the edits and
saving it, arranging the panels and the window, and every call the MCP
endpoint applies. Each entry names which of three actors took it: the user at the
window, an agent over MCP, or the viewer itself. A person and an agent can
drive the same window, and the log is how either one finds out afterwards who
did what and when; it can be scrolled back and copied into a bug report or an
agent transcript. By default it is docked as a tab beside the Image Browser
strip, behind it. The one-line status message on the 3D viewport shows the
log's most recent entry other than a successful read-only query, prefixed
`MCP:` when an agent took it.

The log records outcomes, not intentions. An action that changed nothing
(selecting the image already selected) writes no entry. A request that failed
writes an entry marked as failed with the reason. Continuous manipulation —
orbiting the camera, dragging a slider, scrubbing through images, an agent
polling for a screenshot — is held to a reasonable granularity by folding a run
of like entries into one, so the log stays readable during exactly the periods
when it would otherwise scroll fastest.

## What the user sees

### Placement

The panel is one of the viewer's dock tabs, `Tab::ActionLog`, titled **Action
Log**. In the default layout it joins the bottom node beside the Image Browser
as the second, non-active tab, ahead of Edit History, so the viewer still opens
on the image strip:

```
┌─────────────────┬─────────────────────────────┬────────────────────────────────┐
│                 │ 3D Viewer │ Image Detail    │ Track View │ Camera Intrinsics │
│      Scene      │                             │                                │
│                 │                             │                                │
├─────────────────┼─────────────────────────────┴────────────────────────────────┤
│ Background Tasks│ Image Browser │ Action Log │ Edit History                    │  ← tab group, Image Browser active
└─────────────────┴──────────────────────────────────────────────────────────────┘
```

The user can drag it anywhere `egui_dock` allows, and close it, as with every
other tab. **Panels ▸ Action Log** ticks it while it is open and re-opens it
behind the Image Browser when it is not
([panel-layout.md](panel-layout.md) § "Home positions").

### The list

The body is a vertical scroll area of one-line, fixed-height rows in the
monospace font, oldest at the top, newest at the bottom:

```
14:03:07  Viewer          SfM Explorer 0.2.0 started
14:03:07  Viewer          MCP endpoint listening on http://127.0.0.1:8787/mcp
14:03:08  User      1.8 s Opened seoul_bull from C:\data\seoul_bull.sfmr
14:03:41  User      <1 ms Selected image IMG_0007.jpg in seoul_bull
14:04:02  MCP       <1 ms get_scene
14:04:02  MCP       1.2 s Opened global from C:\data\global.sfmr
14:04:03  MCP      412 ms Aligned global → seoul_bull: 15/17 cameras, RMS 0.031
14:04:05  MCP       38 ms screenshot viewer_3d 1280×720
14:04:19  MCP       <1 ms select_camera_image failed: No loaded reconstruction is labelled `globl` — loaded: `seoul_bull`, `global`.
14:05:10  User      67 ms Closed all (2)
```

Four columns: the local time of day to the second, the actor, what the action
cost, and the text. Hovering a row shows the full timestamp with date and UTC
offset, the entry's kind (`Kind::label`, which for a query is the tool's name),
and the text. A text longer than the row is truncated with an ellipsis and shown
whole in that same tooltip; rows never wrap, because the list is virtualized on a
uniform row height. The kind rides on the tooltip rather than in a column of its
own: it is what a row is *about*, which the text usually says already, and the
one time it is worth asking is the one time a hover costs nothing.

Colour carries the rest of the entry's shape, so the columns stay clean:

| Entry | Time | Actor | Cost | Text |
|-------|------|-------|------|------|
| Action by the user | weak | default | weak | default |
| Action over MCP | weak | hyperlink colour | weak | default |
| Action by the viewer | weak | weak | weak | default |
| Query over MCP (a read-only tool) | weak | weak | weak | weak |
| Failed, any actor | weak | as above | weak | `error_fg_color` |

The actor column is what makes an MCP row visually distinct — there is no
`MCP:` prefix in the text, because the text of an action never depends on who
took it (§ "One text per action, whoever took it").

### Following the tail

The list sticks to the bottom: while the view is scrolled to the newest entry
it stays there as entries arrive, and the moment the user scrolls up it stops
following and holds still, so an entry can be read while an agent keeps
working. This is `egui::ScrollArea::stick_to_bottom` — the panel keeps no
follow state of its own. A **Latest** button in the toolbar scrolls back to the
end.

### Toolbar

A single row above the list:

- The entry count, `n entries`, and `(m dropped)` once the capacity has been
  hit.
- **Latest** — scroll to the newest entry.
- **Copy** — put the whole log on the clipboard as plain text, one entry per
  line, with the full date in the timestamp so a pasted excerpt stands alone:
  `2026-09-01 14:04:03  MCP     Aligned global → seoul_bull: …`. Failed entries
  carry a `!` between the actor and the text, since colour does not survive
  the clipboard.
- **Clear** — empty the log. This also clears the viewport status line, which
  is derived from the log. Not confirmed; the log is a convenience, not data.

### The viewport status line

The status message painted under the scene stats in the 3D viewport, and in
red in the empty-state panel when nothing is loaded, is **the text of the
most recent entry that is not a successful query**, prefixed `MCP: ` when that entry's actor is the
agent. That is the whole contract: the status line is a one-row window onto
the log and has no state of its own. It follows that:

- A selection change shows in the status line, whoever made it, an MCP
  selection tool included.
- The status line shows a refused MCP action as a failed entry, as it shows
  its success.
- A successful action leaves no stale error on screen, because the new entry
  replaces it.
- MCP queries — `get_scene`, `screenshot`, and the rest — are logged but, when
  they succeed, never reach the status line, so an agent polling `get_scene`
  does not read its own polling back as the viewer's status. A refused query
  does reach it, like any other failure.

**Hiding the agent's entries.** The HUD's Debug > **MCP status line** checkbox
(`AppState::show_mcp_status_line`, `show_mcp_status_line` on
`set_viewer_3d_display`) is on by default. Cleared, the line is empty whenever
the entry it would show was the agent's, refusals included, and it does not
fall back to an older entry, which would put a past outcome on screen as if it
were the latest; the next entry a person takes shows as before. It is there so
an agent can take a screenshot of the window as a person would see it, without
its own calls written across the 3D view. The log itself is unchanged, and
`get_scene`'s `status_message` reports what the line shows.

### Surfacing a refusal

A refusal the person at the window walked into is only an answer if they can
read it, and the panel holding it is closeable. So an entry recorded as
**failed** whose actor is the user brings the Action Log forward on the next
frame: closed, it opens at its home position; docked behind another tab, it is
raised to the front of its group; already in front, nothing moves. The move is
`AppState::show_panel`, the same operation the Panels menu and the MCP
`show_panel` tool run ([panel-layout.md](panel-layout.md) § "Home positions"),
so the panel arrives where the user last put it rather than somewhere of the
log's choosing.

Three things bound it:

- **Only the user's refusals surface.** An agent's refusal is already the reply
  to its call, and the viewer's own is nobody's question, so a failed `MCP` or
  `Viewer` row leaves the dock alone.
- **The raise is not itself an action.** It records no `Raised Action Log
  panel` row; the failed row the user is being shown is the frame's only entry.
- **It moves the dock and nothing else.** A text field being typed into keeps
  its cursor and its keyboard focus, `egui_dock`'s focused leaf being a
  highlight rather than egui's focus.

A frame that writes several refusals brings the panel forward once, not once
per row.

## What gets logged

The catalogue, by kind. **Kind** is what the row is about, and what the
tooltip and the MCP wire name it; **run** is the one thing the entry is a
successive value *of* — a control, a selection slot, a poll — and decides
whether a burst of entries folds into one line (§ "Coalescing"): entries with
the same run replace one another, and an entry with no run (`—`) is a discrete
act that always gets its own line. **Actor** is whoever applied the action.
Texts are the exact strings, with `{…}` for the values that vary.

| Kind | Run | Actor | Text |
|------|-----|-------|------|
| Session | — | Viewer | `SfM Explorer {version} started` |
| Session | — | Viewer | `MCP endpoint listening on {url}` |
| File | — | User / MCP | `Opened {label} from {path}` |
| File | — | User / MCP | `Failed to load {path}: {why}` for a path refused before the read, or the reader's error, which names the file, such as `Failed to read '{path}': {what is wrong}` — **failed** |
| File | — | User / MCP | `Closed {label}` |
| File | — | User / MCP | `Closed all ({n})` — one entry, not one per node |
| File | — | User | `Loaded demo data: {kept} points, for {asked} asked for, from {path}` -- the row the *Load demo data* task lands with ([background-tasks.md](background-tasks.md) § "Loading demo data") |
| File | — | User | `Failed to load demo data: {why}` -- **failed** |
| File | — | User / MCP | `Saved {label} at {serial} to {path}` -- one entry per save, the serial being the version that reached the disk ([saving.md](saving.md)) |
| File | — | User / MCP | the reason a save was refused -- **failed**: the node is not loaded, the node came from no file (Save), the version at the cursor was released to keep the node inside the history budget, or the write itself failed |
| Scene | — | User / MCP | `Soloed {label}` / `Ended the solo` |
| Scene | — | User / MCP | `{label} hidden` / `{label} shown` |
| Scene | — | User / MCP | `{Points|Camera images|Patches|Points at infinity} of {label} hidden/shown` |
| Scene | — | User / MCP | `{label} made non-interactive` / `interactive` |
| Scene | — | User / MCP | `Tint of {label}: {Red|Green|…|None}` |
| Scene | — | User / MCP | `Reset transform of {label} ({from} → {to})`, a reframe and so a version ([scene-graph.md](scene-graph.md) § "The transform") |
| Scene | — | MCP | `Set transform of {label}: {deg} deg, {d} scene units ({from} → {to})`, with `, x{scale}` before the transition when the scale is not `1` |
| Scene | — | User | `Aligned {src} → {tgt}: {i}/{n} {cameras|points}, RMS {rms:.3}; images paired: {h} by file hash, {m} by name ({from} → {to})`, with `, {k} of them different files` before the transition when there are any ([scene-graph.md](scene-graph.md) § "Align to…") |
| Scene | — | User | `Align {src} → {tgt} failed: {reason}` — **failed** |
| Scene | — | User / MCP | `Set {label} to patch {item}'s coordinate system` / `Aligned {label}'s patch {item} normal to +Z` / `Translated {label}'s patch {item} to the origin` / `Translated {label}'s patch {item} to the XY plane`, each with ` ({from} → {to})` ([viewer-3d-bench-layer.md](viewer-3d-bench-layer.md) § "The patch menu") |
| Scene | — | User / MCP | the reason a reframe was refused, **failed**, whether a busy node, nothing active on the bench, a cluster, a track with no patch or at infinity, or a reset of a node already in its own frame |
| Edit | — | User / MCP | `Baked transform of {label}: {deg} deg, {d} scene units ({from} → {to})`, with `, x{scale}` before the transition when the scale is not `1` ([edits/bake-transform.md](edits/bake-transform.md)) |
| Edit | — | User / MCP | `Deleted point {index} in {label} ({from} → {to})` |
| Edit | — | MCP | `Deleted {n} points in {label} ({from} → {to})`, when a list of more than one point is deleted as one version |
| Edit | — | User / MCP | `Deleted image {name} from {label} ({from} → {to})`, with, after the label, `; distances: {m} endpoints moved to other images, {d} of {D} distances dropped` when the delete moved an endpoint of the reconstruction's stored distances or dropped one, and then `; edges: {m} of {V} vertices moved to other images, {v} dropped, {e} of {E} edges dropped` (`moved to another image` for one) when the delete moved or dropped a vertex of the reconstruction's stored edges, each part only where its count is not zero and the first naming `of {V} vertices` ([stored-annotations.md](../core/reconstruction/stored-annotations.md#what-each-operation-does-to-the-edges)), and then what it did to the bench ([bench.md](bench.md)) |
| Edit | — | User / MCP | `Added observation of point {index} in {image} ({label}): ZNCC {z}, {d} px from the click ({from} → {to})` |
| Edit | — | User / MCP | `Created point in {image} ({label}), radius {r} px ({from} → {to})` |
| Edit | — | User / MCP | `Removed observation of point {index} in {image} ({label}): {n} observations left ({from} → {to})` — or `one observation left, so the point is a bearing at infinity`, or `the point had no other observation and is deleted` |
| Edit | — | User / MCP | `Resected {image} ({label}): {n} pts, inliers {k}/{n} ({f}), rotation {deg}°, translation {d} (scene-scale), {m} re-triangulated ({from} → {to})`, or `Resect image of {label} refused: {reason}` — **failed** — or `Resect image of {label} cancelled` |
| Edit | — | User / MCP | `Bundle adjusted {label}: {i} images, {p} points, {o} observations, median residual {before} → {after} px ({from} → {to})`, then the passes' clause, `, settled after {k} passes at a noise level of {σ} px` and the counts of what they set aside and the stuck and unconstrained images, after the residuals, and `, focal {f0} → {f1}` when the focal was released; the breakdown lists the set-aside observations and points and the stuck and unconstrained images ([edits/bundle-adjust.md](edits/bundle-adjust.md) § "The Action Log") |
| Edit | — | User / MCP | `Moved camera {image} ({label}): {deg} deg, {translation}`, the translation in scene units where the value has a scale for them, with `, {n} points re-solved` when any were and `, residual {before} → {after} px` when the value carries keypoints, then ` ({from} → {to})` |
| Edit | — | User / MCP | `Undo: {what the version was labelled} ({from} → {to})` |
| Edit | — | User / MCP | `Redo: {what the version was labelled} ({from} → {to})` |
| Edit | — | User / MCP | `Go to: {what the version was labelled} ({from} → {to})` -- an Edit History panel jump |
| Edit | — | User / MCP | `Committed track: {n} observations in {label}, replacing point {index} ({from} → {to})` -- the bench's one edit ([edits/commit-track.md](edits/commit-track.md)) |
| Edit | — | User / MCP | `Committed {distance or edge} #{n} in {label} ({from} → {to})`, or `Added {distance or edge} #{n} in {label} ({from} → {to})` where the commit appended the row: an annotation item written into the reconstruction ([bench.md](bench.md#annotation-items)) |
| Edit | — | User / MCP | a bench step on an annotation item, a measurement or an edge, that Annotation View's Auto-Commit committed with it: the step's own words, then ` and committed {distance or edge} #{n} in {label}`, or ` and added …` where the commit appended the row, then ` ({from} → {to})`, such as `Reversed edge #2 and committed edge #2 in dino (v4 → v5)` ([annotation-view.md](annotation-view.md#auto-commit)) |
| Edit | — | User / MCP | `Deleted {distance or edge} #{n} in {label} ({from} → {to})`: *Delete* in an Annotations row's menu, and `delete_annotation` |
| Edit | — | User / MCP | the reason an edit, undo, redo or jump was refused — **failed** |
| Bench | — | User / MCP | one row per bench step that Auto-Commit did not commit with it, in that step's own words: `Put point {index} on the bench as {item}`, `Turned {image} out of {item}`, `Fitted {item}: …`, `Set {item} to the {stage} stage`, `Put edge #{n} on the bench`, `Put edge from {image stem}@{x},{y} on the bench`, the eight steps on an annotation item (`Added vertex {v} of {item} at {image} ({x}, {y})`, with `, its tangent worked out from the vertex before it` and its two other forms where the tangent was not given, `Moved vertex {v} of {item} to {image} ({x}, {y})`, `Set the tangent of vertex {v} of {item} to ({tx}, {ty})`, `Set the sides of vertex {v} of {item} to {left|right|left and right}`, `Set the sides of {item} to {…}`, `Reversed {item}`, `Removed vertex {v} of {item}`, `Set the label of {item} to "{label}"`; [bench.md](bench.md#annotation-items)), `Discarded {item} from the bench`, each with ` ({from} → {to})` ([bench.md](bench.md)). The evaluation that follows each step writes no row: it runs on its own after every change and pushes no version ([bench.md](bench.md) § "Live evaluation") |
| Bench | — | User / MCP | the reason a bench step was refused, and a report that came home to a bench its item had left — **failed** |
| Selection | `reconstruction` | User / MCP | `Selected reconstruction {label}` |
| Selection | `image` | User / MCP | `Selected image {name} in {label}` |
| Selection | `camera intrinsics` | User / MCP | `Selected camera intrinsics #{k} in {label}` |
| Selection | `point` | User / MCP | `Selected point {pt3d_id}` |
| Selection | `annotation` | User / MCP | `Selected distance #{n} in {label}` or `Selected edge #{n} in {label}`, from a click on an Annotations row of the Scene tree ([scene-graph.md](scene-graph.md#tree-rows)) or on its link in Annotation View ([annotation-view.md](annotation-view.md#what-the-panel-shows)), from the `select_annotation` tool, and from putting that annotation on the bench or committing an item onto it where it was not selected ([bench.md](bench.md#annotation-items)). One selected in place of another, of either kind, writes this one row and no `Deselected …` row |
| Selection | `edge vertex` | User / MCP | `Selected vertex {v} of {item}`, from a click on a vertex of an edge in Image Detail or on its row in Annotation View and from `select_annotation` naming a vertex, with ` in {label}` after a stored edge ([bench.md](bench.md#the-selected-vertex)) |
| Selection | — | User / MCP | `Cleared selection` / `Deselected image` / `Deselected camera intrinsics` / `Deselected point` / `Deselected distance` / `Deselected endpoint` / `Deselected edge` / `Deselected vertex`, the last four from a Ctrl-click alone (G1 of [interaction-rules.md](interaction-rules.md)) |
| View | — | User / MCP | `Framed the scene` / `Framed {label}` / `Framed camera #{k} of {label}` |
| View | — | User / MCP | `Looking through {name}` / `Left camera view` |
| View | — | User | `Levelled the horizon` / `Reset the view` |
| View | — | User | `Moving the camera of {image} ({label})` / `Cancelled the camera move of {image} ({label})` / `{image} ({label}) was not moved`: taking a camera in hand, putting it back, and letting go without having moved it ([edits/move-camera.md](edits/move-camera.md)) |
| View | — | User | `Home is refused while a camera is being moved; M or Enter commits, Esc cancels.` / `Zoom to Fit is refused while a camera is being moved; M or Enter commits, Esc cancels.` / `Z is refused while a camera is being moved; M or Enter commits, Esc cancels.` (**failed**) |
| View | `camera` | MCP | `Camera placed` / `Camera restored` |
| View | `field of view` | MCP | `Field of view {fov:.1}°` |
| Display | the control's label | User / MCP | `{Control} {on|off}` for HUD checkboxes, e.g. `Grid off`, `Target indicator on`; the same text when `set_viewer_3d_display` changes the field, one entry per field it changed, from `viewer_3d::display::Field::record` ([mcp-server.md](mcp-server.md) § "`get_viewer_3d_display` / `set_viewer_3d_display`") |
| Display | the control's label | User / MCP | `{Control} {value}` for HUD sliders, e.g. `Point size 3.0`, `Scene scale 0.031`, at the decimals the slider shows; the same from `set_viewer_3d_display` |
| Display | `Track Table` | MCP | `Track Table: {control} {value}` when `set_track_table_query` changes the Track Table panel's query, one entry per control it changed, in the words of the panel's controls: `Track Table: minimum Error (px) 1.5`, `Track Table: sorted by point`, `Track Table: Filter the 3D view on, Hide` ([mcp-server.md](mcp-server.md) § "`get_track_table_query` / `set_track_table_query`"). The panel's own controls write no entry |
| Display | `Tool` | User / MCP | `Navigate tool` / `Eraser brush tool` when the 3D viewport's tool strip, or `set_viewer_3d_display`'s `tool`, changes the tool ([edits/eraser-brush.md](edits/eraser-brush.md)) |
| Display | the control's label | User / MCP | The Image Detail panel's controls, in the same two shapes: `Overlay {label}` / `Max features {n|all}` / `Feature size {min:.1}–{max:.1} px` / `Feature size filter off` / `Tracked only {on|off}` / `Show all measurements in Image Detail {on|off}` / `Show all edges in Image Detail {on|off}` / `Edge vertex annotations in Image Detail {on|off}` / `Intrinsics {on|off}` / `Intrinsics {axes|rings|distortion} {on|off}` / `Distortion scale {×n|auto}` / `Grid density {n}` — one entry per field that changed, from one differ both the toolbar and `set_image_detail_display` call ([mcp-server.md](mcp-server.md) § "`get_image_detail_display` / `set_image_detail_display`"). The run is the control: `Feature size` for both of its texts, `Intrinsics axes` and `Intrinsics rings` two different runs |
| Display | `Add vertices` | User | `Add vertices {on|off}`: the toggle in Image Detail's toolbar, turned on by *New Edge from Here* too, and off by whatever ends it ([annotation-view.md](annotation-view.md) § "Adding vertices") |
| Animation | — | User | `Animation playing at {fps} fps` / `Animation paused at {name}` |
| Animation | — | Viewer | `Animation reached the end at {name}` |
| Animation | — | User | `Animation rate {fps} fps` |
| Layout | — | User / MCP | `Opened {Panel} panel` / `Closed {Panel} panel` / `Raised {Panel} panel` |
| Layout | — | User / MCP | `Reset layout` |
| Layout | — | User | `Saved layout to {path}` / `Loaded layout from {path}` — the menu, and the startup load of the default file |
| Layout | — | User | `Save layout to {path}: {error}` / `Load layout from {path}: {reason}` — **failed** |
| Layout | — | MCP | `Set layout` / `Reset layout` — the panel portion of a `set_window_layout`, which `apply_window_layout` leaves to its caller to word |
| Window | — | MCP | The window portion of a `set_window_layout`, from the pieces it carried in application order joined with `; `: `Moved window to ({x}, {y})` / `Resized window to {w}×{h}` / `Maximized window` / `Minimized window` / `Restored window` / `Made window fullscreen` / `Focused window`, with `, fitted from a {w}×{h} monitor` on the rectangle when the viewer fitted it |
| Input | — | MCP | What an input tool delivered, written in the frame that delivers it and before whatever the input then does, which the viewer records as a person's: `click {target} {x},{y}`, with ` right` or ` middle` after `click` for another button, ` twice` for a double click, ` with {modifiers}` and ` on "{name}"` for the name at the point (`click right scene 46,53 on "demo"`); `hover {target} {x},{y}` with the same ` on "{name}"`; `drag {target} {x},{y} to {x},{y} through {n} points` for its first and last points, with the same ` right` or ` middle` after `drag`, ` on "{name}"` after the first point and ` with {modifiers}` at the end; `scroll {target} {x},{y} by {dx},{dy} lines` (`line` for one line, `px` for a trackpad delta), with the same ` on "{name}"` after the point and ` with {modifiers}` at the end (`scroll viewer_3d 340,240 by 0,1 line with Ctrl`); `press_key {modifiers}+{key}`, with ` over {panel}` when the pointer was moved there first (`press_key Ctrl+Z`, `press_key I over image_detail`); `type_text {n} characters into the text input "{name}" in {dialog or panel}` (`the number box` for a number box, and no `"{name}"` for a field with no name), never the text. `{target}` is a panel's wire name or `window` ([mcp-server.md](mcp-server.md) § "`click` / `hover`", § "`drag`", § "`scroll`", § "`press_key` / `type_text`") |
| Query | the tool's name | MCP | `get_scene` / `list_camera_images {label} {offset}..{end}` / `get_camera_image {label} {name}` / `get_camera_intrinsics {label} #{k}` / `get_point {pt3d_id}` / `find_points {label} {offset}..{end}` / `get_action_log since {n}` / `get_window_layout` / `get_image_detail_display` / `get_reconstruction_history {label}` / `get_widgets {target}`, with ` crop {x},{y} {w}×{h}` for a crop |
| Query | — | MCP | `screenshot {target} {w}×{h}`, with ` crop {x},{y} {w}×{h}` after the target for a crop, ` without HUD` where the picture is the 3D render target and ` with widgets` for a listing — every picture taken is its own line |
| Query | — | MCP | `Found {matched} of {live} points in {label}`, when the *Find points* a `find_points` call queued lands, and `Find points of {label} cancelled`, `Find points of {label} cancelled before it started` or `Find points of {label} finished, but {label} has changed since it started, so its answer was dropped; call find_points again.` or `Find points of {label} finished, but a run for another version of {label} replaced the values it needed, so its answer was dropped; call find_points again.` — **failed** ([mcp-server.md](mcp-server.md) § "`find_points`"). A run is a task, so its row is written when it lands, as every asked-for task's is, and does not fold |
| Query | — | whoever asked | `Computed the colour residuals of {label}: {n} of {m} views`, with `, for v4` after it where the version at the cursor has moved, when a *Compute colour residuals* lands, and `Compute colour residuals of {label} cancelled` or `Compute colour residuals of {label} cancelled before it started`; and why the *Compute Residuals* button could not start one — **failed** ([colour-model-panel.md](colour-model-panel.md#computing-them)) |
| any | — | MCP | `{tool} failed: {reason}` — **failed**, for any MCP tool the viewer refuses, except where the `AppState` method it called worded its own refusal (the resection, the adjustment, and the bench steps that run on a worker, which lead a shared gate's sentence with their own opening, as `Cannot fit {item}: {label} is busy: …` -- [bench.md](bench.md) § "What a step writes"): the drain stands down there rather than writing a second row saying the same thing |

Rules that the table implies:

- **Only a change is logged.** Selecting the already-selected image, hiding a
  hidden node, or `set_solo` on the current solo writes nothing. The `AppState`
  method that owns the change is the one that knows, so it is the one that
  logs.
- **Composite actions log once.** `Closed all (3)` is one entry, not three;
  `Cleared selection` is one entry even though it deselects the image, the
  point and the intrinsics; a load logs the file it opened, not the selection
  change the arrival ends with. Inner calls are muted while the outer method runs
  (§ "Rust API"). The one exception is deliberate: a
  `set_reconstruction_display` naming several fields records **one entry per
  field it changed**, because each of those fields has its own row above and is
  its own thing to the person watching the window — the call is a batch, not an
  action.
- **`Looking through {name}` marks a deliberate entry into camera view** — a
  double-click, `Z`, a Scene-tree or track-panel double-click, MCP
  `set_view {look_through}`. The *instant* switch that `,` / `.` and animation
  playback make while already in camera view records nothing: it follows a
  selection step whose own `Selected image …` entry already names the image, and
  a `Looking through …` between every two of those would break the coalescing
  that keeps a scrub to one line.
- **Holding a camera is a `View` entry and moving it is an `Edit` one.** The
  Move Camera lock is viewport state, so entering it, cancelling it and letting
  go of it without having moved anything are three `View` lines and the value
  never changes; only the commit is an edit, and only a commit past the dead
  band writes one. Nothing is logged for the navigation in between, by the rule
  below that continuous navigation is not logged.
- **The go-to-point dialog, the viewport click, the browser strip, the scene
  tree and the `,` / `.` keys all log the same `Selected image …` text**,
  because all of them end in `AppState::select_image`. Which control was used
  is not recorded.
- **A dismissed file dialog writes nothing and logs nothing.** Cancelling
  `Save As...` is a change of mind, not a refused action, so it is neither a
  `Saved …` entry nor a failed one.
- **A failed entry is never coalesced away**, whatever its kind.

Not logged, by design:

- Continuous navigation: drag-orbit, pan, scroll-zoom, pinch, WASD fly, and
  Alt-click to set the orbit target. These are how the user looks, not what
  they did; the discrete framing commands are logged instead.
- Hover, anywhere.
- Per-frame selection advances during animation playback are logged through
  the ordinary selection path, so they *are* entries — but they coalesce into
  a single `Selected image …` line that keeps updating under the
  `Animation playing` entry, which is the granularity wanted.
- Dock rearrangements the user makes with the mouse: dragging a tab, resizing a
  split, floating a node. `egui_dock` owns these and reports none of them. What
  the menu *asks for* is logged (the `Layout` rows above); the arrangement
  itself is read back from the dock at any moment. See
  [panel-layout.md](panel-layout.md) § "In the Action Log".
- MCP requests the viewer never sees: a call whose arguments fail the schema is
  refused on the HTTP thread as a protocol error, and a request that times out
  or is dropped is reported to the client only. The log records what the
  viewer did; a request that never reached it is in the agent's own transcript.

## Coalescing

A burst of successive values of one thing folds into one line. When a new
entry arrives, it **replaces** the newest existing entry — text and timestamp
both — instead of being appended if all of these hold:

1. both entries have a run, and it is the same run (the catalogue's **Run**
   column: the same control, the same selection slot, the same query tool);
2. they have the same kind;
3. they have the same actor;
4. neither is a failed entry;
5. the new entry's time is within `COALESCE_WINDOW` (1 s) of the existing
   entry's time.

The window is measured from the *replaced* entry's timestamp, which is itself
the time of the last replacement, so an unbroken run coalesces indefinitely: a
17-image scrub with the arrow keys is one line, a slider drag is one line, an
animation playing at 4 fps is one line, and an agent polling `get_scene` every
200 ms is one line. The run breaks on any pause longer than the window, on a
different run, on a change of actor (the user clicking during an agent's
selection run), or on a failure. The user's own scrub and the agent's
selection therefore never merge into each other.

**The run is finer than the kind, on purpose.** Folding by kind alone — the
rule the log started with — took every `Display` entry within a second to be
the same gesture, so a `set_image_detail_display` that changed three fields
kept only the third field's row, and a human who ticked `Grid` and then
`Axes` inside a second saw one line say `Axes on` and nothing say `Grid`. The
thing a fold is *for* is a widget or a slot being dragged through
intermediate values, where only the value it was let go at matters; two
different controls are two acts, however close together, and each keeps its
line. So the run names the control, not the category, and the same
distinction gives every kind its answer:

- **Selection** folds per slot: a scrub through images is one `Selected image`
  line, but selecting an image and then a point within a second is two lines,
  since they are two selections that both still hold. `Cleared selection` and
  the `Deselected …` texts have no run — a deselection is a discrete act, and
  folding one into the selection it undid would show a selection that no
  longer exists.
- **View** folds only the two things an agent drives through values: the
  camera's placement (`Camera placed` / `Camera restored`, an agent animating a
  path) and the field of view. `Framed …`, `Looking through …`, `Levelled the
  horizon` and `Reset the view` are each one deliberate act and never fold.
- **Display** folds per control, the control being the word in front of the
  value: a `Point size` drag is one line; `Point size` followed by `Grid` is
  two. The Image Detail differ's fields are each their own control, so a call
  that changes three of them leaves three rows, and a `Feature size` filter
  set and then cleared is one row that ends `filter off`.
- **Query** folds per tool, so a poll is one row however often it asks —
  **except `screenshot`, which never folds.** A screenshot is not a value
  being scrubbed through; it is a picture the agent took and presumably
  looked at, and the human reading the log wants to know how many were taken
  and of what. Ten screenshots in a second are ten lines.
- Everything else — Session, File, Scene, Edit, Bench, Animation, Layout, Window
  — is discrete, as before.

Coalescing is decided at record time and is not reversible; the entries it
replaces are gone. This is deliberate — the log is a readable record, not an
audit trail — and is the reason failures are exempt.

**A fold takes a fresh revision.** The log keeps a counter that goes up by one
on every write, appended or folded, and stamps the entry it wrote
(`Entry::revision`). A replacement therefore lifts the surviving entry above
every other, because a fold is a *change* to a line a reader may already have
read: its text and its time are both the newest of the run, and a reader asking
for what it has not seen must be told. Nothing else touches the counter —
`clear` included, so a revision an agent is holding stays comparable for the
life of the session. This is what `get_action_log`'s `since_revision` is
measured against ([mcp-server.md](mcp-server.md) § "get_action_log"); a
timestamp could not serve, because two entries can share an instant.

## Timestamps

Each entry carries a `jiff::Timestamp`, the instant it was recorded, and the
panel formats it in the system's local time zone, resolved once when the log is
constructed. The list shows `HH:MM:SS`; the tooltip and the clipboard copy show
`YYYY-MM-DD HH:MM:SS` with the UTC offset in the tooltip. Sub-second precision
is kept in the timestamp but not shown: it is what the coalescing window is
measured against, not something the reader needs.

Wall-clock time rather than time-since-launch, because the log's main job is to
be read *next to* something else — an agent's transcript, a CI log, a screen
recording — and only wall-clock time lines those up. Local rather than UTC
because a human at the window reads it.

This is the crate's first date/time dependency (`jiff`, default features).
Chosen over `chrono` for a smaller dependency graph and over `time` because
`time`'s local-offset lookup is unsound on Unix without an opt-in flag. `jiff` 1
declares rust-version 1.85, below the workspace MSRV. On Windows and macOS
the zone comes from the OS; on Linux from `/etc/localtime` or `TZ`, falling back to UTC with a
one-time `log::warn!` if neither resolves, which is `jiff`'s own behaviour.

## What an action cost

Every entry also carries `took`, the wall time the viewer spent between
recording the action and putting the frame that shows its result on the screen.
It is the wait the person who took the action actually sits through, which is
not the same as the cost of the state change: an edit's visible cost is mostly
the GPU uploads and the draw that follow it, and a number that measured only the
handler would say an edit was instant while the window sat still for a second.

The frame loop divides the two cases at its upload phase. An entry written
*before* that phase began has had its uploads run and its pixels drawn by the
end of the same frame, so that frame times it; this is every command an agent
sent, which the drain applies in phase 0. An entry written *after* it — anything
the egui pass handled, so every click, key and menu item — has not, and the next
frame times it instead. `ActionLog::settle` is called once per frame with the
instant the upload phase began, and stamps exactly the entries that instant is
past.

An entry that has not been drawn yet has no cost rather than a zero one: the
column is blank, and `took_ms` is absent from the wire row. A run that folds
mints a new revision, so the surviving row is timed and the value it replaced
drops out untimed — a slider drag reports the cost of the frame that showed
where it ended up, which is the only one of its values anyone waited for.

The reader's units are milliseconds up to a second and seconds past it, and
`<1 ms` below a millisecond rather than `0 ms`: the action did happen, and a
rounded zero reads like a measurement that failed. Seconds carry **one**
decimal, because this is the spelling a running operation is read in as well:
the Background Tasks panel
([background-tasks.md](background-tasks.md))
redraws ten times a second, and a hundredths digit there is a digit that only
ever spins. The column is right-aligned
so a slow row stands out of a column of fast ones without the numbers being
read, and weak, because it is the one column that is about the viewer rather
than about the action.

An entry also carries an account of that number. A row whose operation reported
stages gains a toggle before its time, and expanding it lists them with their
costs in this same column, an `elsewhere` line that makes them reconcile with
it, and the overhead of putting the result on screen under a rule below. What
reports, what a stage is named after and how it reaches the wire are
[operation-progress.md](operation-progress.md).

## Rust API

`crates/sfm-explorer/src/action_log/`: `mod.rs` owns the buffer and the
recording rules, `panel.rs` the egui view, `tests.rs` the tests. The buffer is
a field of `AppState`, `pub action_log: ActionLog`, so every place that already
has the state to mutate has the log to write.

```rust
/// Who took an action.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Actor {
    /// Someone at the window: a click, a key, a menu item, the command line.
    User,
    /// An agent, through the `--mcp` endpoint.
    Mcp,
    /// The viewer on its own: startup, an animation reaching its end.
    Viewer,
}

/// What an entry is about: the panel's tooltip word and the wire's `kind`.
/// Says nothing about folding — that is [`Run`]'s.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Session,
    File,
    Scene,
    /// An edit to a reconstruction, and the undo or redo of one. See
    /// `specs/gui/document-model.md`.
    Edit,
    /// A step on the bench beside a reconstruction. A kind of its own because
    /// nothing here touches the file: the bench step that does is the
    /// commit, whose row is an `Edit`, as is the row of a step on an
    /// annotation item that Auto-Commit commits with it. See `specs/gui/bench.md`.
    Bench,
    Selection,
    View,
    Display,
    Animation,
    /// Which panels are docked where. See `specs/gui/panel-layout.md`.
    Layout,
    /// The window itself: the state, size and placement one window layout
    /// changed. See `specs/gui/panel-layout.md`.
    Window,
    /// Pointer and keyboard input an agent sent into the window. What that
    /// input then does is recorded under its own kind, as a person's is.
    Input,
    /// A read-only MCP tool, by name.
    Query(&'static str),
}

/// The one thing an entry is a successive value of — a control's label, a
/// selection slot, a query tool — or `None` for a discrete act. Two entries
/// with the same run, kind and actor inside `COALESCE_WINDOW` fold into one
/// line; an entry with no run never folds (§ "Coalescing", and the catalogue's
/// Run column). A `&'static str` because every run is a literal at its call
/// site — the HUD's control labels, the selection slots, the tool table's
/// names — and the log compares them, never composes them.
pub(crate) type Run = Option<&'static str>;

impl Kind {
    /// The word the row tooltip shows; for a query, the tool's name.
    pub(crate) fn label(self) -> &'static str;
    /// The word the MCP wire uses: `label` lower-cased, every query under the
    /// one word `query`, with the tool travelling beside it.
    pub(crate) fn wire_name(self) -> &'static str;
}

impl Actor {
    pub(crate) const ALL: [Actor; 3];
    pub(crate) fn label(self) -> &'static str;
    /// `user`, `mcp`, `viewer` — what the MCP `actors` filter takes.
    pub(crate) fn wire_name(self) -> &'static str;
    pub(crate) fn from_wire_name(name: &str) -> Option<Actor>;
    pub(crate) fn all_wire_names() -> String;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Entry {
    /// The revision at which this entry was written or last replaced.
    pub revision: u64,
    pub at: jiff::Timestamp,
    pub actor: Actor,
    pub kind: Kind,
    /// What this entry folds with. Not on the wire: an agent reads rows, and
    /// which rows folded is already visible in the revisions it did not see.
    pub run: Run,
    pub failed: bool,
    pub text: String,
}

pub(crate) struct ActionLog { /* VecDeque<Entry>, the current actor, a mute depth, the zone, a dropped count, the revision counter */ }

impl ActionLog {
    pub(crate) const CAPACITY: usize = 10_000;
    pub(crate) const COALESCE_WINDOW: jiff::SignedDuration = jiff::SignedDuration::from_secs(1);

    /// A log formatting in the system's local time zone.
    pub(crate) fn new() -> Self;
    /// A log formatting in `zone`. The tests use a fixed one.
    pub(crate) fn with_zone(zone: jiff::tz::TimeZone) -> Self;

    /// Record a discrete action as the current actor, now. Never folds.
    pub(crate) fn record(&mut self, kind: Kind, text: impl Into<String>);
    /// Record one value of `run` as the current actor, now: folds into the
    /// newest entry when that entry is the same run (§ "Coalescing").
    pub(crate) fn record_run(&mut self, kind: Kind, run: &'static str, text: impl Into<String>);
    /// Record a failed action as the current actor, now. Never folds.
    pub(crate) fn fail(&mut self, kind: Kind, text: impl Into<String>);
    /// Record one discrete entry as `actor`, restoring the standing one afterwards.
    pub(crate) fn record_as(&mut self, actor: Actor, kind: Kind, text: impl Into<String>);
    /// Record a read-only MCP tool call: `Kind::Query(tool)` with `tool` as
    /// its run, so a poll folds. `screenshot` does not come through here — it
    /// is recorded with `record`, as the discrete act it is.
    pub(crate) fn query(&mut self, tool: &'static str, text: impl Into<String>);
    /// Record `response.changed()` as one value of `run` — the control's
    /// label — building the text only then.
    pub(crate) fn changed(&mut self, response: &egui::Response, kind: Kind, run: &'static str,
                          text: impl FnOnce() -> String);
    /// The `record` / `record_run` / `fail` primitive with an explicit instant, for tests.
    pub(crate) fn record_at(&mut self, at: jiff::Timestamp, kind: Kind, run: Run, failed: bool,
                            text: impl Into<String>);

    /// Who subsequent entries are attributed to. `User` by default.
    pub(crate) fn set_actor(&mut self, actor: Actor);
    pub(crate) fn actor(&self) -> Actor;

    /// Suppress recording until the matching `unmute`. Nests.
    pub(crate) fn mute(&mut self);
    pub(crate) fn unmute(&mut self);

    /// Every entry, oldest first. Reversible, for `status_line`.
    pub(crate) fn entries(&self) -> impl ExactSizeIterator<Item = &Entry> + DoubleEndedIterator;
    /// One entry by position — what the virtualized list asks for, since it
    /// lays out a slice of the rows rather than all of them.
    pub(crate) fn get(&self, index: usize) -> Option<&Entry>;
    pub(crate) fn len(&self) -> usize;
    pub(crate) fn dropped(&self) -> usize;
    /// Empty the buffer. The revision counter is left alone.
    pub(crate) fn clear(&mut self);

    /// The counter now: the revision of the newest write.
    pub(crate) fn revision(&self) -> u64;
    /// Entries with `revision > since`, oldest first.
    pub(crate) fn since(&self, since: u64) -> impl ExactSizeIterator<Item = &Entry>;
    /// The revision of the oldest entry held, or `revision()` when empty.
    pub(crate) fn oldest_revision(&self) -> u64;

    /// The most recent entry that is not a successful query, as the status line shows it:
    /// prefixed `MCP: ` when its actor is `Mcp`, or `None` for an `Mcp` entry
    /// when `show_agent` is false.
    pub(crate) fn status_line(&self, show_agent: bool) -> Option<String>;

    /// The whole log as clipboard text, one line per entry.
    pub(crate) fn to_clipboard_text(&self) -> String;
    /// One entry in that same form — also the `log::info!` mirror's line.
    pub(crate) fn line(&self, entry: &Entry) -> String;
    /// `at` in this log's zone, through `jiff`'s `strftime`.
    pub(crate) fn format(&self, at: jiff::Timestamp, fmt: &str) -> String;
    /// `at` as RFC 3339 in this log's zone, to the millisecond — what the MCP
    /// read puts on the wire, in the zone the panel formats in.
    pub(crate) fn format_rfc3339(&self, at: jiff::Timestamp) -> String;
}

/// The panel body. Draws the toolbar and the virtualized list into `ui`.
pub(crate) fn show(ui: &mut egui::Ui, log: &mut ActionLog);
```

The module also owns the **texts a scene-graph change produces**, because the
Scene panel and the MCP `set_reconstruction_display` tool both produce them and
two rows that read the same must have done the same thing:

```rust
/// Which of a node's layers a visibility toggle governs.
pub(crate) enum Layer { Node, Points, CameraImages, Patches, PointsAtInfinity }

pub(crate) fn visibility_text(label: &str, layer: Layer, shown: bool) -> String;
pub(crate) fn interactive_text(label: &str, interactive: bool) -> String;
pub(crate) fn tint_text(label: &str, tint: crate::scene::NodeTint) -> String;
```

And on `AppState`, replacing the `status_message: Option<String>` field:

```rust
impl AppState {
    /// What the viewport status line shows: `ActionLog::status_line` with
    /// `show_agent` from `AppState::show_mcp_status_line`.
    pub fn status_message(&self) -> Option<String>;

    /// The scene and the log at once — a split borrow, for the two callers
    /// that write a node's display state and record what they wrote in the
    /// same breath (the Scene panel's toggles, and the MCP display tool).
    pub fn scene_and_log(&mut self) -> (&mut [SceneNode], &mut ActionLog);
}
```

Four `AppState` methods are new or changed shape, all so that an action has one
owner that knows it happened:

| Method | Why |
|--------|-----|
| `start_open(Vec<PathBuf>) -> Result<(), String>` | A refusal to begin is returned, not written, so the caller words it (§ "Threading and the MCP seam"); the open's own row is written when its task lands |
| `set_solo(Option<ReconId>)` | The set form the MCP tool needs, with `toggle_solo` resolving a click into it — so one method owns the entry |
| `clear_selection()` / `deselect_point()` | So that "drop everything" is one entry rather than the three deselects it is made of |

### Why it is shaped this way

**An ambient actor, not an actor argument.** The alternative — every mutating
`AppState` method taking an `Actor` — would touch a dozen signatures and every
GUI call site for the benefit of exactly one caller that is not the user. The
MCP drain is the only place an agent's action enters the viewer, and it is one
function called once per frame, so it sets the actor to `Mcp` before applying
the frame's commands and restores `User` after (§ "Threading and the MCP
seam"). Nothing else ever changes it except the viewer's own startup and
animation-end entries, which use `record_as(Actor::Viewer, …)` — one entry with
the standing actor restored, rather than a set the caller has to remember to
undo. A `debug_assert!` that the actor is `User` at the top of the batch catches
an unbalanced set.

**Mute as a depth counter, not a flag.** Composite actions nest — `close_all`
over `close_node`, `append_node` over `select_recon`, `clear_selection` over
three deselects — and each layer only knows about itself.

**One text per action, whoever took it.** The MCP `write` and `view` modules
compose no messages of their own and no `announce` helper exists. They call
the same `AppState` and `Viewer3D` methods the GUI calls, and those methods
log. That is what makes the actor column trustworthy: two rows with the same
text did the same thing. An MCP selection tool cannot fail to announce itself,
because the logging is in `select_image`, not in the tool.

**`status_line` returns a fresh `String`.** It is called once per frame and
prefixes at most eight bytes; storing the prefixed form would mean two copies
of every text. `get_scene` renders it into its reply as `status_message`,
unchanged in shape.

**`Kind::Query(&'static str)`** rather than a `Query` variant plus a text
match: the row's tooltip word and the query's run are both the tool's name,
and the tool table already holds every name as a `&'static str`.

**`record_at` exists for tests only.** `record` is `record_at(Timestamp::now(),
…)`; the coalescing window and the local-time formatting are both tested with
fixed instants and a fixed zone, never with the wall clock.

### Example

```rust
// In AppState::toggle_solo, after the state change is known to be a change:
let text = match self.solo {
    Some(id) => format!("Soloed {}", self.scene.label(id)),
    None => "Ended the solo".to_owned(),
};
self.action_log.record(Kind::Scene, text);

// In `mcp::apply_as_agent`, once per frame:
state.action_log.set_actor(Actor::Mcp);
for command in commands {
    let outcome = mcp::apply(state, viewer_3d, command);
    // … reads and refusals are logged here, see below …
}
state.action_log.set_actor(Actor::User);
```

## Threading and the MCP seam

The log lives on the GUI thread and nothing else touches it. MCP commands are
already applied on the GUI thread, drained once per frame as Phase 0 of
`run_ui_and_paint` ([mcp-server.md](../gui/mcp-server.md) § "Threading"), so
an entry for an agent's action is written in the same call that applies it,
with no channel and no lock. The HTTP thread never logs; the events it alone
sees (schema refusals, timeouts) are deliberately outside the log's scope.

The drain splits into two: `mcp::apply_as_agent`, a plain function over
`(&mut AppState, &mut Viewer3D, Vec<Command>)` that moves the actor, applies
each command and writes the entries; and `App::drain_mcp`, which adds the
channel — collecting the requests, calling it, and handing each answer back
down its `oneshot`. The split is what puts the *attribution* under the same
headless test as the command vocabulary, since `App` needs a GPU and a window
and `apply_as_agent` needs neither.

Within that batch, each applied command yields exactly one entry before
coalescing, with the exceptions named above (a multi-field
`set_reconstruction_display`, `set_image_detail_display` or
`set_viewer_3d_display` records one per field it changed):

- A mutating tool's entry is written by the `AppState` / `Viewer3D` method it
  calls, with the text from the catalogue and actor `Mcp` because the drain
  set it. The tool itself writes nothing on success.
- A read-only tool's entry is written by the drain from the command, as a
  `Query` — `get_scene`, `screenshot window 1920×1080`, and so on — because
  there is no state method for a read to log through. A deferred screenshot logs
  when it is *applied* (the frame the request was drained), not when the pixels
  come back, so its line appears in order with the commands around it. A
  screenshot refused only at readback adds one failed
  `screenshot failed: {message}` row then, as the agent's, after the line
  that recorded the request ([mcp-server.md](mcp-server.md) § "`screenshot`").
- A refusal — `apply` returning a tool error — is written by the drain as a
  failed entry, `{tool} failed: {message}`, with the same message the agent
  receives. So that a failure is not logged twice, once by the method in its
  own words and once by the drain, **a method returns its failure rather than
  logging it, and the caller logs**: every `AppState` method the MCP layer
  calls that can fail returns a `Result`. `start_open` therefore returns
  `Result<(), String>` and writes no entry on `Err`; the File menu logs
  `Failed to load …` from that `Err`, and the drain logs
  `open_reconstruction failed: …` from the same `Err`. An open that starts
  writes its one row, success or failure, when its background task lands. One failure, one entry,
  in the vocabulary of whoever asked. This also removes the MCP writer's
  scrape of the status field to recover a load error. The catalogue's
  `Failed to load` row is the GUI caller's text;
  the `Align … failed` row is logged by the method itself because no MCP tool
  calls it, and the `Resect image of … refused` row because the state words the
  refusal of every op, which is why the drain writes no second row
  over it.

`get_scene` reports `status_message` from `AppState::status_message()`. Its
value is the newest entry that is not a successful query, so an agent reading it
back after its own mutating call sees that call.

**The log is also readable over MCP**, whole rather than one row at a time:
`get_action_log` returns the entries above a revision, filtered by actor, each
with its `revision`, its time as RFC 3339 in the panel's zone, its actor and
kind as wire names, whether it failed, and its text
([mcp-server.md](mcp-server.md) § "get_action_log"). It is itself a `Query`
entry, `get_action_log since {n}`, recorded after its reply is built — so a call
never reports itself and always reports the one before it. `get_scene` carries
`action_log_revision` beside `status_message`, so an agent that already polls it
knows whether anything has happened without a second call. Nothing about the log
changes for the read: it is `since`, `revision` and `oldest_revision` over the
same buffer the panel draws, on the same thread.

## Implementation notes

- **Where the `record` calls go** is the whole of the implementation, and the
  seams are these. `AppState` mutating methods: the open's `append_opened`,
  `close_node`, `close_all`, `select_recon`, `select_camera`, `select_image`,
  `select_point`, `clear_selection`, `deselect_point`, `set_solo`, `align_node`,
  `start_op`, `reset_node_transform`, plus the demo load's landing. `Viewer3D`'s
  two camera-view *entries*, `enter_camera_view` and
  `animated_switch_camera_view`, which take the log as an argument — the node
  and the scene are borrowed out of the same `AppState` for the whole call, so
  a `&mut AppState` alongside them would not typecheck; framing is recorded by
  the caller instead (`dock.rs::zoom_to_fit`, the `Z` key, MCP `set_view`),
  because only the caller knows whether it framed a node, a camera or the
  scene. The scene tree's eyes, cursor and tint radios and the HUD's checkboxes
  and sliders, which write straight into the node or state and record on
  `clicked()` / `changed()` — `ActionLog::changed` and the panel's own `logged`
  helper keep those to one line each. The image browser's play/pause/rate
  handling. Startup in `lib.rs` before the CLI paths load — which is why the
  CLI loads moved below `start_mcp`, so the log reads in the order the session
  happened — and the MCP server's listen report.
- **`response.changed()` alone does not mean somebody did something.** An
  `egui::Slider` clamps and rounds the value it was handed and reports *that*
  as a change, so the Scene slider — first drawn over a `length_scale` the
  upload phase had only just derived from the point cloud — announced
  `Scene scale 0.655` before the window had been touched. `ActionLog::changed`
  therefore also requires the pointer to be down on the widget, a click, a
  finished drag, or keyboard focus: an action needs an actor.
- **The viewport's background click** clears the image and the point together.
  Both inner calls are muted and one entry is recorded for the click:
  `Cleared selection` when it dropped both, `Deselected image` or
  `Deselected point` when it dropped one. A Ctrl-click on the background
  clears nothing and records nothing.
- **Ordering with `append_node`.** `append_node` writes nothing of its own and
  mutes the selection change it makes. The open records after it returns
  the label, since the text needs the deduplicated label (`global (2)`), not
  the file stem.
- **The status field is removed, not shadowed.** Every reader goes through
  `status_message()`; the overlay and the empty-state panel take the `String`
  by reference as they take the `&str` today. The four clearing sites are
  deleted, not converted.
- **`select_image(None)` during `close_node`** and similar cascades are inside
  the outer method's mute, so a close logs `Closed x` and not also
  `Deselected image`.
- **Virtualized rows** use `ScrollArea::show_rows` with the monospace row
  height, as the scene tree's image list does. The uniform height is what
  forbids wrapping and what makes 10 000 entries free to scroll. Truncation is
  `Label::truncate()`, and the tooltip carries the full text. The time and
  actor columns are **painted** into fixed-width allocated boxes rather than
  laid out as labels, so the three columns line up down the list however wide
  their contents are. **Latest** is a one-frame `vertical_scroll_offset` past
  the end, which the scroll area clamps — the panel keeps no follow state.
  A `Label` keeps its whole job text however few glyphs it drew, so a test
  asking whether a row was truncated has to read the galley's *width*, not its
  string.
- **`stick_to_bottom` and `show_rows` compose** as long as the total row count
  passed is the current count; the log grows monotonically between clears, so
  the scroll offset stays valid.
- **The surfacing is a flag, not a call into the dock.** A failed entry is
  usually written from inside a panel body, where the dock is out of reach: the
  frame takes it out of `AppState` for the duration of `DockArea::show_inside`
  and a tab that needs a layout operation reports it instead. So `write` raises
  a one-bit request on the log and `AppState::surface_failed_user_action` takes
  it once per frame, after the egui pass, muting the log around the
  `show_panel` it then runs and asking for a repaint so the moved panel is
  drawn. The early return on a panel that is already in front is what keeps
  `egui_dock`'s focused leaf from moving in the case where nothing needs to.
- **Entries are mirrored to `log::info!`** under the target
  `sfm_explorer::action_log`, one line each in the clipboard format, so a
  `RUST_LOG` capture of a session carries the same stream. The existing
  `log::debug!("MCP: applying {command:?}")` in the drain stays; it is the
  wire-level view, this is the outcome view.

## Parameters

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `ActionLog::CAPACITY` | `10_000` | Entries kept; the oldest is dropped past this and the toolbar reports the count dropped |
| `ActionLog::COALESCE_WINDOW` | `1 s` | Maximum gap between like entries for the newer to replace the older |
| bottom split fraction (`Layout::default`) | `0.8` | Unchanged; the log shares the Image Browser node rather than taking its own |
| time format, list | `%H:%M:%S` | Local time, `jiff::tz::TimeZone::system()` resolved once |
| time format, tooltip and clipboard | `%Y-%m-%d %H:%M:%S` | Tooltip adds the offset, `%:z` |

## Testing

`crates/sfm-explorer/src/action_log/tests.rs`, run with
`pixi run cargo test -p sfm-explorer --lib` (the crate is outside
`pixi run test-rust`). Headless throughout; the panel runs through
`test_support::run_frame_headless` and its output is read with
`test_support::painted_texts`.

Buffer rules, with `record_at` and fixed instants:

- Past `CAPACITY`, the oldest entry goes and `dropped()` counts it.
- Two `Selected image` entries 0.5 s apart become one, carrying the second
  text and the second time; 1.5 s apart they stay two. The window is measured
  from the replaced entry's time, so three entries at 0, 0.8 and 1.6 s are one.
- A `File` entry never coalesces. A failed `Selection` entry never coalesces,
  and a `Selection` after it does not replace it.
- Different actors do not coalesce; different query tools do not coalesce; the
  same query tool does. `screenshot` does not fold with itself: three in a
  second are three rows.
- **The run, not the kind, decides.** `Selected image` then `Selected point`
  inside the window are two rows; `Point size 2.0` then `Grid off` are two
  rows and `Point size 2.0` then `Point size 3.0` one; `Camera placed` then
  `Framed the scene` are two; a `record` with no run after a `record_run` of
  any run is never folded into it, and never folded over. Every catalogue row
  with a run folds with itself and with no other.
- **A multi-field `set_image_detail_display` keeps every field's row**: a call
  changing `overlay_mode`, `intrinsics.rings` and `intrinsics.distortion_scale`
  reads back as three `Display` rows, in field order, and a second call
  changing only `distortion_scale` folds into the third.
- `status_line()` is `None` when empty, skips `Query` entries, and prefixes
  `MCP: ` exactly when the actor is `Mcp`.
- `mute` nests: two `mute`s and one `unmute` still record nothing.
- `to_clipboard_text` renders a fixed zone (`TimeZone::fixed(-7 h)`) as
  `2026-09-01 14:04:03  MCP     text`, and a failed entry as `MCP   ! text`;
  `format_rfc3339` renders the same instant as
  `2026-09-01T14:04:03.250-07:00`.

Revisions, the clock the MCP read is measured against:

- Every record ticks the counter by one and stamps the entry, so revisions are
  strictly increasing along the buffer; a coalescing replacement takes a fresh
  revision, above every other, rather than keeping the replaced entry's.
- `since(n)` returns exactly the entries above `n`, oldest first, nothing for
  `since(revision())`, and the whole log for `since(0)`; an entry a run folded
  into comes back into view.
- `oldest_revision()` follows what is still held — the third entry's after two
  are dropped at `CAPACITY` — and `clear` empties the buffer while leaving the
  counter where it was, so the next entry continues the sequence.
- Every `Kind` and every `Actor` has a wire name, and no two share one;
  `from_wire_name` is exact, so `"User"` is not an actor.

Panel, headless:

- The rows paint in order, oldest first, each as time, actor and text.
- A text wider than the panel is laid out no wider than the panel — read from
  the galley's width, since the string survives truncation — and the frame does
  not panic.
- **Clear** empties the buffer and the next frame paints no rows.

Surfacing a refusal, over an `AppState` with the stock arrangement:

- A failed `User` row raises the Action Log from behind the Image Browser, and
  reopens it at its home position when it was closed. Neither raise records a
  row, and the request is spent: a second frame with no new refusal moves
  nothing.
- A failed `Mcp` or `Viewer` row, and a successful `User` row, leave the
  arrangement as it was.
- A failed `User` row while the panel is already in front reports that nothing
  moved, and `layout()` reads back unchanged.

Attribution, in `mcp/tests.rs` beside the existing status-line test. Every
helper there routes through `apply_as_agent` rather than bare `apply`, because
attribution is part of what an MCP call *is* and a test that skipped it would
exercise a path the viewer never takes:

- Applying each mutating `Command` records exactly one entry with actor `Mcp`,
  and the actor is `User` again afterwards.
- Applying each read-only `Command` records one `Query` entry that
  `status_line()` does not report.
- A deferred `screenshot` is logged when it is *applied*, naming what it will
  photograph and at the size the picture will come back at.
- `get_action_log` records itself as a `Query`, `get_action_log since {n}`,
  and a repeat of it coalesces into one row; its `actors` filter separates the
  human's rows from the agent's over a log that holds both.
- A refused command records one failed entry whose text is the refusal, and it
  reaches the status line.
- `open_reconstruction` on an unreadable path records exactly one failed entry.
- The existing `a_mutating_call_announces_itself_in_the_status_line` passes
  unchanged against `status_message()`.

The fixture those start from selects an image first and then clears the log:
only a change is logged, so a command that asked for the state the scene was
already in would record nothing and the test would be asserting the fixture.

Layout, in `dock/tests.rs`:

- `Layout::default()` has a bottom node holding `[ImageBrowser, ActionLog]`
  with `ImageBrowser` active.

Scene-graph tests that read `state.status_message` moved to
`status_message()` with no change in the strings they assert.

## Non-goals

- **Persistence.** The log is per session and lives in memory; **Copy** is the
  export. A file sink is the `log` crate's job, and the `log::info!` mirror
  gives it the same stream. Recording a session's edits and the actions around
  them to a file is proposed in
  [session-recording.md](../drafts/session-recording.md).
- **Filtering and search in the panel.** At 10 000 entries and one second of
  coalescing the list is scrollable; an actor filter is the obvious first
  addition if it stops being. The *wire* has one — `get_action_log`'s `actors`
  — because an agent reading the log is nearly always asking the one question
  the panel's reader is not: what did the human do, with none of my own rows in
  it. Scrolling past a row costs a human nothing and costs an agent tokens.
- **Recording which control was used.** `Selected image …` does not say
  whether it was the strip, the tree, the viewport or the keyboard.
- **An undo stack.** The entries are text; they are not replayable. Undo walks a
  node's own versions, which hold values -- see
  [edit-history.md](edit-history.md). The log records that a step was taken; it
  is not what takes it back.
- **Logging the HTTP thread.** Schema refusals and timeouts stay with the
  client that caused them.

## Open questions

- Whether CLI-argument loads should be marked, e.g. `Opened x from … (command
  line)`. They are logged as `User`, which is true, and the session start entry
  immediately above them makes the origin obvious; left unmarked until someone
  misses it.
- Whether a `Display` entry for a slider should record the value at the end of
  the drag only (`drag_stopped`) rather than coalescing every intermediate
  value. Coalescing gives the same final line and needs no extra widget
  plumbing, so it is what the implementation does.
- Whether a multi-field `set_reconstruction_display` should collapse to one
  entry after all. Per-field is right while the fields read as separate things
  in the tree; an agent that habitually sets four at once would make the case
  for a single `Display of {label} changed` line.
- **Whether a folded row should say how many it folded.** A `Selected image`
  line that stood in for a 40-image scrub, or a `get_camera_image` line for
  85 reads, reads as one act. A count on the entry (`×85`, in the tooltip or
  after the text) would keep that information at no cost to readability, and
  would answer the case for never folding `get_camera_image` across images.
  Not done: nothing has asked, and the revision clock already lets an agent
  see that a fold happened.
