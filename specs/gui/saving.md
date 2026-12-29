# Saving a reconstruction from the viewer

A reconstruction loaded into the viewer can be changed, and what has been
changed has to be able to reach the disk again. Saving writes the value the
viewer is showing back out as a reconstruction file: over the file the node came
from, or to a path the user picks. Because the viewer holds a node's value as a
sequence of versions with a cursor on one of them, a save is also a statement
about that sequence -- it says which version the file on disk now holds, and
everything the window shows about unsaved work is read off the distance between
that version and the cursor.

This spec describes the three save commands (Save, Save As and the minimal
copy Save As Minimal writes), what a save does to the node's
history, the marks that say a node has changes the disk does not, the prompt
that stands between unsaved changes and a close, and what the Action Log
records; *Save Patch...*, which writes one point of the node, or a bench
track from Track View, as a patch file rather than the whole reconstruction;
and *Load Patch...*, which reads a patch file onto the node's bench. What a
version is, and how the cursor walks, are
[document-model.md](document-model.md) and
[edit-history.md](edit-history.md).

## The commands

The saving code is
[state/save.rs](../../crates/sfm-explorer/src/state/save.rs), the menu items are
in [app.rs](../../crates/sfm-explorer/src/app.rs), and the close prompt is
[close_prompt.rs](../../crates/sfm-explorer/src/close_prompt.rs).

| Item | Shortcut | What it does |
|------|----------|--------------|
| `File > Save` | `Ctrl/Cmd+S` | Writes the selected node's value over the node's own path. |
| `File > Save As...` | `Ctrl/Cmd+Shift+S` | Asks for a path, writes there, and re-points the node at it. |
| `File > Save As Minimal...` | none | Asks for a path, then for the workspace path the copy records, and writes a minimal copy there; the node is left as it was. |

**Save is disabled for a node with no path**, with the hover text `The
selected reconstruction came from no file -- use Save As`. There is nothing to
write over, and the alternative is one menu item away, so the item says which
one rather than opening a dialog the user did not ask for. The viewer makes no
such node itself: every node is opened from a file, demo data included.

**Demo data saves as any other node does.** *Load Demo Data* writes the demo
scene as a workspace in the system temporary directory and opens its
`demo.sfmr` ([background-tasks.md](background-tasks.md) § "Loading demo
data"), so the node's path is that file. *Save* writes over it, and *Save As*
writes where the user chooses. A file saved inside the temporary workspace is
deleted with it when the viewer exits. A file saved elsewhere records the path
to the temporary workspace, as any *Save As* records its workspace, and once
that directory is deleted it opens without photographs, as an
`embedded_patches` file with thumbnails and bitmaps can.

**Save As asks for the path through the platform's native save dialog**, the
counterpart of the native open dialog `File > Open` uses, filtered to `.sfmr`.
It opens in the directory of the node's own file, the one the node was opened
from or last saved to (`AppState::save_dialog_directory`), and for a node with
no path, which only a test makes, wherever the platform's dialog last was. It
suggests the next version of the node's file name (§ "The suggested name"), so
accepting the dialog as it opens writes a new file beside the old one.
On a chosen path it writes, then sets the node's `path` to that path and the node's
`label` to the new file's stem, so the tree row, the window title and every
label-addressed operation name the file the node is now attached to. **A
dismissed dialog writes nothing and logs nothing**: cancelling a file picker is
not an action, and an Action Log row saying a save was refused would report the
user's own change of mind as a failure.

**Both shortcuts are live only while no text field holds the keyboard**, which
is the arbitration the Edit menu's shortcuts already use: a field being typed
into keeps its own editing keys, and the menu items stay reachable whatever has
focus.

### The suggested name

The name the Save As dialog suggests is built from the stem of the node's own
file, never from the node's label, which carries the ` (2)` the scene adds to a
second node of the same name ([scene-graph.md](scene-graph.md)). It is that
stem's next version (`next_version_file_name` in
[state/save.rs](../../crates/sfm-explorer/src/state/save.rs), through
`AppState::save_as_suggestion`):

- **The version is a `v` or `V` and the digits after it, at the end of the
  stem, following a `_` or a `-`.** That number goes up by one, keeping its
  number of digits: `bull_v03.sfmr` becomes `bull_v04.sfmr`, `bull-v7.sfmr`
  becomes `bull-v8.sfmr`, and `bull_v99.sfmr` becomes `bull_v100.sfmr`. Digits
  elsewhere in the name are not read: `bull_2024_v03.sfmr` becomes
  `bull_2024_v04.sfmr`.
- **A stem with no such ending gets `_v01`**: `bull.sfmr` becomes
  `bull_v01.sfmr`. Other digits at the end are part of the name, not a
  version, because the names `sfm solve` writes often end in the range of
  image numbers solved (`…_10-17.sfmr`), and raising that would name a range
  of images the file does not hold: `…_10-17.sfmr` becomes `…_10-17_v01.sfmr`,
  as `bull-003.sfmr` becomes `bull-003_v01.sfmr`.
- **The number skips files that exist.** It is one more than the highest of
  the stem's own number and the numbers of the `.sfmr` files in the directory
  whose names differ from the result only in that number, compared without
  regard to ASCII case, so the suggestion never names an existing file: from
  `bull_v03.sfmr` with `bull_v05.sfmr` beside it, the suggestion is
  `bull_v06.sfmr`.

A node with no path, which only a test makes, suggests `reconstruction.sfmr`.
The person can still edit the name before saving.

## Materialise on save

A version is a base plus the point edits made on it, and a file is always a
plain reconstruction. So **a save of a value whose overlay is not empty
materialises it first** -- anything deleted or anything added -- and what
reaches the disk is that materialisation.

The materialised base is **stamped with provenance before it becomes a
version**: `operation` `edit`, `tool` `sfm-explorer`, and `tool_version` the
crate's version. **The stamping precedes the hashing**, and that order is the
whole of why it is described here. A reconstruction's metadata is inside the
metadata section's digest and so inside its content hash, so a base stamped
after its hash was taken would leave the session holding a hash the file on disk
does not have -- and that hash is what a point id minted against the base
carries.

The stamped base is then **pushed onto the node's history as an ordinary
version**, labelled `Saved <label> to <file name>`, carrying the
materialisation's row map as its point map, and the selection follows that map
like any other step. So the value that reached the disk is a version the cursor
sits on, and it can be undone, jumped away from and returned to like every other
version.

**A value whose overlay is empty is written exactly as it stands**, provenance
and all, and mints no version, unless its save changes the recorded workspace
path or it lacks some image's readings (both below). It is already the content its hash names: a
second stamping would change the content the hash was taken over, and a version
identical to the one before it would say that something happened when nothing
did.

**Save As records the workspace path from where the file lands.** The
`workspace.relative_path` a value carries is the path from the file it was read
from to its workspace, so it is wrong from any other directory. Save As replaces
it with the path from the new file's directory to the value's workspace,
measured by `SfmrReconstruction::measured_workspace_path`, the measurement every
other save makes. Where that equals the path the value carries, as it does for a
file written beside the one it was read from, nothing changes; where there is
nothing to measure (a value built in memory, such as a test's, has no
workspace directory, and two paths on different drives have no path between
them) the value's path stays. Save writes
over the file the path was measured from, so it keeps the path the value
carries. Neither changes the recorded `workspace.absolute_path`, which names the
workspace rather than a path from the file.

**A changed workspace path materialises whatever the overlay holds.**
`AppState::save_node_as` also takes a `workspace_path`, which a caller states in
place of the measured one and which is recorded in POSIX form. A measured or
stated path that differs from the value's is a change to the metadata and so to
the content hash, which is the same reason the provenance is stamped before the
hash: there has to be a version carrying what the file says. So such a save
folds, pushes and marks a version even where there was nothing to fold, and a
save with an empty overlay that leaves the path as it was is still written as it
stands. The dialog's Save As states nothing, since it does not ask: measuring from
where the file lands is what it wants, and only the minimal copy has reason to
record a path for somewhere else. The callers that state one here are that copy's
prompt and the MCP surface ([mcp-server.md](mcp-server.md) §
"`save_reconstruction`"). A `.kdf` the viewer builds for the node afterwards is
written beside the new file and records the same path
([kdf-file-format.md](../formats/kdf-file-format.md)).

**A save never leaves a partial file at the node's path.** The write goes to a
temporary file in the target's directory and is renamed over the target only once
the whole archive is on disk, so the path holds either the previous
reconstruction or the new one and never a prefix of the new one
([archive-io-crate.md](../formats/archive-io-crate.md) § "Rust API"). Save over
the node's own path is exactly the case that needs it: the file being written is
the only copy of the one being replaced.

After the write, `History::set_disk_serial` names the version that reached the
disk, and the Edit History panel's disk mark follows it
([edit-history.md](edit-history.md) § "The Edit History panel").

## Save As Minimal

`File > Save As Minimal...` writes the file `sfm xform --minimal` writes, as an
export of the value at the cursor (`AppState::save_minimal_copy`). It asks for
the path through the same native save dialog, opened in the same directory as
Save As's and suggesting `{stem}-minimal.sfmr`, from the stem of the node's
file as Save As's suggestion is (`AppState::save_minimal_suggestion`), or
`reconstruction-minimal.sfmr` for a node with no path.

**One definition of minimal.** The copy is
`SfmrReconstruction::to_minimal`
([minimal.rs](../../crates/sfmtool-core/src/reconstruction/minimal.rs)), which
the binding's `save(minimal=True)` shares through `stamp_save` and
`clear_minimal_metadata`
([xform-command.md](../cli/reconstruction/xform/xform-command.md#--minimal)). It
carries no thumbnails and no patch bitmaps, whether the file's own or ones the
open rendered for display; an empty `workspace.absolute_path`;
`workspace.relative_path` computed from the chosen file's directory, with both
that directory and the workspace resolved to their real locations before the path
between them is measured; `operation`
`minimal`, `tool` `sfm-explorer` and `tool_version` the crate's; and empty
`tool_options`. The patch frames and normals stay.

`AppState::save_minimal_copy` takes a `workspace_path` too, recorded in place of
the measured one, for a copy whose home is not the directory it is written to. The
menu item is where a person states one, through the prompt below; Save As does
not ask, and the MCP surface states it as an argument
([mcp-server.md](mcp-server.md) § "`save_reconstruction`").

### The workspace path prompt

**A minimal copy asks what workspace path it should record**, in a small modal
that follows the file dialog
([save_minimal_prompt.rs](../../crates/sfm-explorer/src/save_minimal_prompt.rs),
held as `AppState::save_minimal_prompt` beside the other prompts and answered in
`app/modals.rs`). The reason it asks at all is that a minimal copy records no
absolute workspace path, so `workspace.relative_path` is the only thing in the
file that leads a reader back to the images and the features, and measuring it
from the directory the copy is written to is right only while the copy stays
there. A ground truth staged beside its candidate and then checked into its
workspace records `.`, which no measurement from the staging directory would
produce, and only the person saving knows which of the two cases this is.

The order is: the file dialog names the file, the refusals are checked, the prompt
asks, and the copy is written on the frame the prompt is answered. **The refusals
come before the prompt** (`AppState::minimal_copy_refusal`, the same set
`save_minimal_copy` applies), so nobody is made to confirm a workspace path for a
save that is then refused over the node's own file.

**The field starts at the path the save would have measured**
(`AppState::minimal_copy_workspace_path`, over
`SfmrReconstruction::measured_workspace_path`), so accepting it unread is the save
the viewer made before the prompt existed, and the measurement resolves both
directories first exactly as the stamp's own does. With nothing to measure, the
field starts at the path the value already records; with that empty too it starts
empty, and the field says so: its placeholder reads `(none recorded)` and the note
under it says that leaving it empty records no path, so an empty field does not
read as a mistake. The answer is the field trimmed of surrounding space.

Save writes and Enter is Save; **Cancel writes nothing and logs nothing**, and
neither does closing the window or pressing Escape. Nothing has been written when
the prompt is up, so backing out of it is backing out of the whole save, which is
what a dismissed file dialog already does. Asking twice while the prompt is up
keeps the first question, so a second trip through the menu cannot throw away a
half-typed path.

A value with an overlay is **materialised for the copy only**: nothing is pushed
onto the history, because nothing about the node changes. **The node keeps its
path, its label, its history and its disk serial**, so it is exactly as dirty or
as clean as before, and the Action Log row is what says where the copy went.

It is **refused over the node's own file**, with *"A minimal copy of {label}
cannot replace the file it came from; choose another path."*, since the node
would then claim a file that no longer holds what it shows. A running operation
does not refuse it: reading the value at the cursor changes nothing about the
node, and the worker reads the same allocation. A dismissed dialog writes and
logs nothing.

The row is kind `File`, with the stages `save minimal`, and under it
`materialise` when there was an overlay to fold, `minimal` and `write`:

```
Saved a minimal copy of run_a at v7 to D:\published\run_a.sfmr
```

## What a plain save writes

A Save or Save As writes the columns the file had, and the image readings
the current format version requires. A value that lacks some image's
readings, such as one a solve or an import built, has them gathered by the
save from each image's `.sift` file, or else from the image
itself, as every `.sfmr` save does
([sfmr-file-format.md § Where a writer gets the values](../formats/sfmr-file-format.md#where-a-writer-gets-the-values)),
and the save is refused, naming each image, when an image has neither. The
gathering is a phase `image readings` under the save's `materialise`, so the
Action Log row names it; the phase counts the images while it runs, and like
every count that is live progress only, not kept in the finished row. The rows
are gathered into the materialised value before it is pushed as a version, as a stated workspace path
is (`AppState::materialize_for_save`), so such a save folds, stamps and pushes a
version even with an empty overlay, and the version the node holds is the file
written and its content hash is the file's. The same holds for a `sift_files`
value without its inline keypoints, one read from a version 16 file whose
`.sift` files the open could not read: the save reads them from the `.sift`
files in a phase `keypoints` under `materialise`, and is refused, naming the
`.sift` file and saying to restore the `.sift` files, when they cannot supply
them. The display thumbnails the open builds for a file without thumbnails are the node's and never reach a
value, so no save writes them. The patch bitmaps the open renders for a file
without bitmaps are in the value, marked `PointSet::patch_bitmaps_for_display`,
and the mark keeps them out of the written file and out of the content hash: a
Save with nothing to fold writes the file's own content back under its own hash,
and a Save that folds an edit hashes the columns it writes
([background-tasks.md](background-tasks.md) § "Opening a file").

## The dirty marker

`SceneNode::is_dirty()` is true when the **document half** of the version at the
node's cursor is not the one `History::disk_serial()` names. It answers from
state the node already keeps rather than from a flag a write has to remember to
clear.

The document half, because a version is a pair: the reconstruction and the
node's bench ([bench.md](bench.md)). A run of bench steps over a saved value
leaves the cursor off the disk version and the node clean all the same, because
a save of any of them would write the same bytes and the bench is not written at
all; each version records which version it shares its document half with, and
that is what the two are compared by. A commit, the one bench step that writes
the reconstruction, makes the node dirty like any other edit, and so does a
step on a measurement or an edge that Annotation View's Auto-Commit commits in the same
version.

A node is **not** dirty until something is done to it: its disk serial starts
on its first version, and a file nobody has touched, demo data included, is not
unsaved work. The first edit moves the cursor off that version and the marker
appears; a save moves the disk serial to meet it.

**The Scene tree's node row** shows a leading `*` on the label while the node is
dirty ([scene-graph.md](scene-graph.md) § "Tree rows").

**The window title puts the `*` on the file name** rather than at the front:
`SfM Explorer - *foo.sfmr`, and `SfM Explorer - *foo.sfmr (+2)` with more files
loaded, so the title still starts with the application's name. A window showing
no file name keeps the bare base title.

## The close prompt

Closing a node whose cursor is not at its file, closing all with any dirty node
among them, or quitting with any dirty node, puts up **one modal titled
"Unsaved changes"** naming the dirty reconstructions, with **Save**, **Don't
Save** and **Cancel**.

- **Save** writes each dirty node first, a node with no file going through Save
  As. A failed write, or a dismissed dialog, **stops the close**: the nodes stay
  loaded and the user is where they were, because a close that proceeded past a
  refused write would discard exactly the work the prompt exists to protect.
- **Don't Save** closes without writing.
- **Cancel**, and Escape, do neither.

One modal for the whole gesture rather than one per node: closing all with three
dirty nodes is one thing the user asked for, and three prompts in a row is a
sequence they answer without reading.

An agent cannot answer a modal, so the MCP tools that close, `close_reconstruction`
and `quit`, refuse where the prompt would go up, naming the dirty
reconstructions in the prompt's sentence, and each takes a long-named argument
that is Don't Save given in advance, `force_close_no_confirmation_no_save` and
`force_quit_no_confirmation_no_save` ([mcp-server.md](mcp-server.md) §
"`open_reconstruction` / `close_reconstruction`", § "`quit`").

**Quitting is File ▸ Quit or a close request from the window system**: the
window's close button, Alt+F4, Close on the taskbar, and on macOS the
application menu's Quit item (Cmd+Q), each of which winit reports as
`WindowEvent::CloseRequested`. Both ask `AppState::request_quit`
([state/save.rs](../../crates/sfm-explorer/src/state/save.rs)): with no dirty
node the viewer ends, and with one the prompt goes up on a quit, so its Save or
Don't Save ends the viewer and its Cancel leaves it running. A close request
that puts the prompt up also restores the window if it is minimized and gives it
the focus, so the prompt can be seen. While the prompt is up, a second close
request or File ▸ Quit keeps the question already asked rather than stacking a
second prompt, and does not quit.

On macOS, winit adds an application menu whose Quit item sends `terminate:`,
which would end the application without a close request.
[platform/macos.rs](../../crates/sfm-explorer/src/platform/macos.rs) points
that item at the window's `performClose:` once the window exists, keeping its
title and Cmd+Q. `performClose:` is what the close button sends, so Cmd+Q asks
exactly what the close button asks. A quit that macOS sends as `terminate:`
without going through that item, such as Quit in the Dock's menu for the
application or logging out, still ends the viewer without asking.

## The Action Log

One entry per save, kind `File` ([action-log.md](action-log.md)):

```
Saved run_a at v7 to C:\data\run_a.sfmr
```

The serial is the version that reached the disk, which is the version the
materialisation minted when there was one and the version at the cursor when
there was not, so the row says exactly what `set_disk_serial` was given.

**A refusal is a failed entry carrying its reason**: the node is not loaded, the
node came from no file (Save), the version at the cursor was released to keep
the node inside the history budget, or the write itself failed.

## Save Patch

*Save Patch...* writes one point of a reconstruction, or one bench track, as
a **patch file**, a small `.sfmr-patch.json` file holding the point, its
patch frame, patch surface and stored bitmap, and for each photograph that
sees it the keypoint, the camera centre, the visibility bits and the pixel
each texel lands on
([formats/sfmr-patch-file-format.md](../formats/sfmr-patch-file-format.md),
[core/bench/patch-file.md](../core/bench/patch-file.md)).
It is the last entry of the 3D view's point menu
([viewport-navigation.md](viewport-navigation.md) § "The point context menu")
and of Image Detail's menu, where it names the point the feature under the
pointer observes ([multi-panel-image-browser.md](multi-panel-image-browser.md)
§ "Image Detail: the context menu"). `File > Save Patch...` saves the selected
point, as `Edit > Delete Point` deletes it, greyed with *"Select a point to save
its patch."* when none is selected (`AppState::selected_point_to_save`). The
Track Table's rows have no menu to carry it. Track View's toolbar carries it
in both modes, for the object it is showing: the viewed point in Viewed mode,
and the focused bench track with its current edits in Edited mode
([`track-view.md`](track-view.md) § "The toolbar"). The code is
[save_patch.rs](../../crates/sfm-explorer/src/save_patch.rs), and the dialog is
`save_patch_with_dialog` in
[app/save.rs](../../crates/sfm-explorer/src/app/save.rs).

**A point entry is drawn greyed, with the reason as hover text, where the
point has no patch to save** (G3): the reconstruction holds no patch frames,
the point's patch frame is zero, or the reconstruction holds no inline
keypoints to take the observations from (`save_patch_refusal`). Track View's
Viewed entry asks the same of the point shown, and its Edited entry is
greyed for the same kind of reason on the track shown: it is at the cluster
stage, has no position or patch frame, or the reconstruction holds no
keypoints (`track_patch_refusal`). A task running on the node does not grey
any of these entries, since saving reads the version shown and changes
nothing. What only the save finds out, such as an observation in an image
with no pose, is reported when the save is made.

Choosing it leaves a request to save the point or the track
(`SavePatchRequest::Point` or `SavePatchRequest::Track`), which the app takes
and answers with the platform's native save dialog once the dock has laid out
its panels, outside every panel. The two point menus leave a point request
through `PointGesture::SavePatch`, which first selects the point, as every
point gesture does; the File menu entry leaves it directly, since its point is
the selection already; and Track View leaves the request for the point or
track it showed. The dialog is filtered to `.json` and offers
`<stem>-point<index>.sfmr-patch.json` for a point, the stem the node's file's
(its label for a node from no file) and the index the point's in the version
shown. A bench track is offered the same name from its source's point index,
or its origin's, and `<stem>-patch.sfmr-patch.json` where it has neither. The
dialog opens in the directory a patch file was last saved into or loaded from
through these dialogs this session, else in the node's file's directory. A
dismissed dialog writes nothing and logs nothing, as Save As's does.

**What a point save writes is the version at the cursor**, the committed
reconstruction the 3D view draws: the bench holds proposals that are not yet
the reconstruction, and the point's committed version is what another
reconstruction of the same photographs can be compared with. The viewer calls
core's `bench::save_point_patch`, which reads the point with `track_of_point`
and writes that track through the same `bench::save_patch` a bench track is
saved with; there is no second reconstruction-level writer. A point the
version has not edited is written from the version's base, so the file's
`source` names the base's content hash and the point's index in it. A point an
edit added or rewrote is in the version's overlay only, so it is written from
the version materialised, which is what a save of the node would write: the
file's `point_index` is the index that save would give the point, and its
`content_xxh128` is `null`, since that value was read from no file. A base
itself carries the hash of the file the node was read from only while it is
that file's content: a base that Delete Image, Bake Transform or Scale to
Median Measurement builds carries none, so a point saved from it names no hash
either, rather than a file that does not hold it.

**What Track View's Edited save writes is the bench track as it stands**,
through core's `bench::save_patch` directly, without committing it. The
track's `in` observations are what a commit would write, so a verdict, a
moved keypoint or a fit that has not been committed reaches the file while
the reconstruction does not. The source is the track's `TrackSource`, or its
origin's index and the context's world-space unit where it has none. A track put on
from a point the version has not edited names the base's content hash and the
point's index in it, as that point's save does, so for such a point, put on
with the default bars and not changed since, the two saves write the same
file. A track put on from a point an edit added or rewrote names the point's index in the
version shown and no hash, where the point's own save names its index in the
version materialised. A track read from a patch file keeps that file's source
and writes it again. A bench save leaves the node as it was: no version, no
dirty mark, no commit and no re-pointing.

**The outcome is an Action Log row of kind `File`**, which the status line
shows:

```
Saved point 275 of seoul_bull at v7 as a patch file to C:\work\seoul_bull-point275.sfmr-patch.json
Saved patch_275 of seoul_bull at v7 as a patch file to C:\work\seoul_bull-point275.sfmr-patch.json
```

For a point saved from the version materialised whose index there differs, the
row names both: *"Saved point 312 of seoul_bull at v9 as a patch file, as point
274 of the version materialised, to …"*.

A refusal or a failed write is a failed row carrying the reason, *"Cannot
save point 2 of seoul_bull: Point 2 has no patch: its patch frame is zero."*,
*"Cannot save pt3d_a1b2c3d4_2 of seoul_bull: The track has no patch frame, so
it has no patch to save."*, or the format's own error for a write to a path,
*"Cannot save point 5 of seoul_bull: Failed to write file
'C:\work\p.sfmr-patch.json': …"*. A refusal made before the save is tried, as
the first two are, names no file. A row for an error of the save itself names
the file once: its lead names it, as *"… of seoul_bull to PATH: "*, only where
the error does not (`path_unless_named`).
Nothing in the save panics on what the file system or the reconstruction
gives it. The `save_point_patch` MCP tool makes the point save with a path of
its own ([mcp-server.md](mcp-server.md) § "`save_point_patch`").

## Load Patch

*Load Patch...* is a Track View toolbar action in both modes
([`track-view.md`](track-view.md) § "The toolbar"). It reads one
`.sfmr-patch.json` file onto the selected reconstruction's bench and focuses
the track, which puts Track View in Edited mode on it. The native open dialog
is filtered to `.json` and opens where the save dialog does: the directory a
patch file was last saved into or loaded from this session, else the node's
file's directory. A dismissed dialog reads nothing and logs nothing.

The load is `sfmtool_core::bench::load_patch_on_bench` over the bench and the
`EditedReconstruction` at the node's cursor, with default
`LoadPatchOptions`: the track has a `source` and no `origin`, so a later
*Commit* appends a point rather than replacing the target's point at the
source's index. It pushes one bench version and leaves the document half
shared with its parent: no point is added or changed, the point count is
unchanged, and the node's dirty mark does not move. Focusing the track
selects its node and clears the point selection, since it has no origin.

**The load's report is not dropped.** The core `LoadPatchReport` lists the
file's images the target lacks, how far the camera centres and projections
disagree, and what became of the patch surface, bitmap and frame. Each
warning is told to `progress`; the viewer keeps them as detail on the Action
Log row and counts them in its text, which the status line shows:

```
Loaded patch patch_275 from C:\work\seoul_bull-point275.sfmr-patch.json (2 warnings) (v7 → v8)
```

A load that cannot begin is one failed row of kind `Bench` and no version:
the file cannot be read, fewer than two of its images are in the target, it
is not a patch file, or it has another format error. The row names the file
once, in the format's error where that names it, *"Cannot load patch into
seoul_bull: Failed to read 'C:\work\p.sfmr-patch.json': JSON error: …"*, and
otherwise in its lead, *"Cannot load patch from PATH into seoul_bull: …"*. The
entry is greyed, with the reason as hover text, where there is no
reconstruction, a task holds the node, or the target identifies observations by `.sift` features
(`load_patch_refusal`), since a patch file names pixels and such a target
would need features. The remedy named is *Convert to Embedded Patches*.

## Testing

`crates/sfm-explorer/src/state/save/tests.rs` covers the save path headlessly:
that a loaded node starts clean and an edit makes it dirty, and that a node from
no file offers only Save As; that a save with an overlay
materialises into a version the cursor sits on and stamps the provenance it
hashed; that a point id minted
before a save still resolves after it through the version graph, while the id
the panels *show* moves onto the file just written; that a save with no overlay writes the value and mints nothing; that
Save As writes elsewhere and re-points the node; that a Save As to another
directory records the workspace path measured from the new file and mints the
version that carries it, and that the file still finds its workspace once the
whole tree has moved and its absolute path names nothing; that a Save As beside
the file it was read from measures the same path and mints nothing; that a Save
As stating a workspace path records it in place of the measured one and mints
the version that carries it, so the value the session holds hashes to the file;
that the Save As dialogs open in the directory of the node's file, follow it to
the directory a Save As wrote to, and name no directory for a node with no path;
that the next version of a name raises a `_v`/`-v` ending keeping its width,
appends `_v01` to any other stem, a solve's image range included, and skips the
versions in the directory; that Save As suggests the next version of the node's
file and of the file a Save As wrote, and both dialogs' suggestions for a file
opened twice carry no ` (2)`;
that a save of a value without image readings, or of a `sift_files` value
without inline keypoints, gathers them into the version it mints, whose hash
is the written file's; that a
save writes one log entry
naming the path and the version; that a failed write is refused with a reason and
changes nothing; and that the window title marks the first node while it is
dirty.

`crates/sfm-explorer/src/state/open/tests.rs` covers Save As Minimal: that it
writes a file with neither heavy column, no absolute path, a
relative path from its own directory and the viewer's provenance, while the node
keeps its path, label, versions, disk serial and dirty mark and the row names
the copy; that it is refused over the node's own file, which is left untouched;
and that a plain Save of a node whose open filled both columns in writes neither
and keeps the file's hash.

`crates/sfm-explorer/src/close_prompt/tests.rs` covers the modal itself: that
asking twice keeps the first question, that a prompt never asked draws nothing
and answers nothing, that a pending prompt stays up until it is answered, and
that Escape cancels and leaves nothing pending.

`crates/sfm-explorer/src/mcp/tests/input.rs` covers quitting through real egui
frames of the viewer's menu bar and dialogs: that a close request with nothing
unsaved quits and puts up no prompt, and that one with a dirty node puts up the
prompt instead, whose Cancel leaves the viewer running, a second request while
it is up does not quit, and Don't Save then quits.

`crates/sfm-explorer/src/save_minimal_prompt/tests.rs` covers the workspace path
prompt and the state on either side of it, running whole egui frames through
`Context::run_ui`: that the field starts at the path the save would measure, and
falls back to the recorded path and then to nothing; that the node's own file is
refused before the prompt goes up; that Enter answers with the field trimmed, and
an empty field answers with no path recorded; that the label, the placeholder and
the note about an empty field are all painted; that asking twice keeps the path
being typed; and that answering writes a copy carrying the stated path while
cancelling writes no file, mints no version and logs nothing. The native file
dialog that names the file cannot be driven from a test, so the item's presence in
the File menu is the windowed `ui_basic` suite's.

*Save Patch...* is tested in
[save_patch/tests.rs](../../crates/sfm-explorer/src/save_patch/tests.rs), over
core's [bench/patch_file/tests.rs](../../crates/sfmtool-core/src/bench/patch_file/tests.rs)
and the bindings' [test_patch_file_rust_bindings.py](../../tests/rust_bindings/bench/test_patch_file_rust_bindings.py):
the refusals and their sentences; that an unedited point is written from the base,
with the file's content hash, its index, its position and its track's images,
one `File` row the status line shows and the node untouched; that a point an
edit rewrote is written from the version materialised, at the index a save
gives it, with no content hash and a row naming both indexes; that after
Delete Image a point is written with no content hash and without the deleted
image's observation; the File menu entry's rule; that a refusal or a failed write writes no file and records nothing,
leaving that to the caller; the name and directory the dialog is offered; and
that the gesture selects the point and asks for the dialog once. The menu
entries are tested where the menus are: live and greyed in the 3D view's
point menu (`viewer_3d/tests.rs`), and Image Detail's rule
(`image_detail/tests.rs`); the windowed `ui_basic` suite lists the entry,
enabled, on a point of the seoul bull ground truth, in the point menu and then
in the File menu, and greyed in the File menu with nothing loaded.

Track View's own actions are tested in
[track_view/body/tests.rs](../../crates/sfm-explorer/src/track_view/body/tests.rs)
and
[track_view/body/tests/viewed.rs](../../crates/sfm-explorer/src/track_view/body/tests/viewed.rs),
which assert which object each mode's button names, and
[track_view/tests.rs](../../crates/sfm-explorer/src/track_view/tests.rs), which
checks that a loaded track is the one drawn in Edited mode. The same
`save_patch/tests.rs` covers the two save modes writing the same file, byte
for byte, for a point the version has not edited, the name a bench track's
save is offered and the directory the load dialog opens in, an edited
bench track writing its current verdicts without a commit, the load's
warnings and refusals reaching the Action Log, a failed load changing
nothing, the load leaving the reconstruction and its point count untouched,
and the no-target, busy-node and view-only refusals. The windowed `ui_basic` suite lists
*Save Patch...* and *Load Patch...*, enabled, in Track View in Viewed mode
and again once the point is put on the bench and *Edit* is ticked.

## Non-goals

- Saving several nodes with one command. Save and Save As act on the selected
  reconstruction; the close prompt is the one place that writes a set of nodes,
  and it does so because a close is about a set.
- Writing a version other than the one at the cursor. To save an earlier state,
  jump the cursor to it and save.
- Persisting the history. A file holds the value, not the versions, and an
  ancestor of that value contributes nothing to it.
- Point ids that outlive the session that minted them. See
  [what a saved file carries](#what-a-saved-file-carries).
- Autosave, and a backup of the file being overwritten.

## What a saved file carries

A saved file holds the reconstruction and the provenance stamped on it. It says
nothing about where its rows came from: no ancestor hash, and no mapping from an
earlier content onto its own rows.

That is a choice about what a point id is worth outside the session that made
it. Point identity is positional, a content hash and a row index in that content
([goto-point.md](goto-point.md)), so a save mints a new hash and renumbers every
row under it. Honouring an id taken against an earlier content therefore needs a
recorded map from that content to the new rows, and every such map has to stay
in the file for as long as the file exists. One entry per ancestor, forever: the
table grows with the length of the session rather than with the size of the
edit, and composing it walks the whole ancestry on every save.

**An id stays stable within a session**, which is where ids are quoted, clicked
and typed into Go to Point. An id minted before a save still names its point
afterwards because the session's version graph holds the version the save
materialised from, holds the hash of every point edit, and holds the
materialisation's own row map as an ordinary step. `point_ids::resolve` finds
the hash among those and walks to the cursor; a save is one more step on that
walk, not a break in it.

**An id does not carry into another session.** Quoting an id taken against a
content the reopened file is not gets the usual refusal, that the node has never
held content with that hash, because neither the file nor the fresh graph knows
where that content's rows went.

**No file records ancestry.** The `.sfmr` format defines no `lineage` key.
Versions 9 to 11 allowed one, and a file that carries it loads with the key skipped
([the format spec's retired `lineage` key](../formats/sfmr-file-format.md#the-retired-lineage-key)),
so an id that only that record could have resolved gets the same refusal.
