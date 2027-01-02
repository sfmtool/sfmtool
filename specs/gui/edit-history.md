# The edit history: versions, a cursor, and the maps between them

Every change made to a loaded reconstruction in the viewer can be taken back,
and taken back again, without the viewer having to know how to reverse anything.
It works because a change does not modify what was there: it produces the next
value beside it, and the node remembers both. Undo is then a cursor moving one
step back along a list of values, and redo is the same cursor moving forward.

The list is not only values. Every step between two versions also carries a
small record of **what it did to point indexes** -- which indexes stopped
resolving, and where the survivors went. That record is what lets something
holding an index across an edit follow it: a selected point stays selected
through an edit that renumbered the cloud around it, and comes back to the same
point when the edit is undone.

This spec describes the cursor's behaviour, the maps, what follows them, and the
Edit History panel the list is read and walked in. What
a version *is*, and how an edit is applied, is
[document-model.md](document-model.md).

A version has three halves, and everything below holds for all three: the
reconstruction value, the node's **bench** ([bench.md](bench.md)), and the
**display transform** the node is drawn under ([scene-graph.md](scene-graph.md)
§ "The transform"). A bench step is a version like any other: it appends, it
truncates a redo tail, undo and redo walk it, and its map is the identity
because point indexes are untouched. So is a **reframe**, a step that sets the
display transform and nothing else: `Align to…`, `Reset Transform`, the 3D
viewport's patch menu and the wire's two transform setters each push one, and
the panel lists it under the sentence the Action Log recorded. The one question
asked of the document half alone is whether the node is dirty, which is why a
reframe leaves the node clean.

**Undo, redo and the panel's jump restore the framing** of the version they land
on, in the step that moves the cursor: the node's transform is read off that
version, so an undo of a bake puts back the value and the frame it was drawn in
together, and the picture does not move.

**A reframe truncates the redo tail**, because every push does. Undoing an edit,
re-aiming the scene and then asking for a redo finds nothing to redo; a rule
under which some pushes truncated and others did not would be harder to predict
than this one. A nudge on the bench already spends a redo tail the same way.
The orbit, the pan and the zoom are the viewport camera's and are versions of
nothing.

## The cursor

A node's history is a list of versions, oldest first, and a cursor into it. The
node shows the version at the cursor.

- **An edit** appends a version after the cursor and moves the cursor onto it.
- **Undo** moves the cursor one version back; **redo** moves it one forward.
  Neither adds, removes or reorders a version: walking the cursor is not an
  edit, so undoing and redoing a step leaves the list exactly as it was.
- **A new edit at a cursor that is not at the end discards the versions after
  it.** The redo tail's values are dropped; their maps are not. This is the
  Photoshop rule, and a branching history is a non-goal: a second dimension to
  navigate costs more to explain than the branch is worth.
- **Undo and redo refuse at the ends,** and refuse rather than step onto a
  version whose value the budget has released.

The history is **per node**. Each loaded reconstruction carries its own versions
and cursor; the Edit menu and its shortcuts act on the selected reconstruction.
A scene-wide cursor would make undoing a change in one node silently undo the
last change in another.

## The maps

Each version but the first was made from exactly one other, and the step between
them carries a `PointMap`. The type is core's, described in
[`../core/reconstruction/edited-reconstruction.md`](../core/reconstruction/edited-reconstruction.md)
§ "The point map": `forward(before)` is where an index lands after the step and
`inverse(after)` is where it came from, over the five cases a step can be -- the
indexes a point edit removed, the pairs it moved, the indexes it created, a
whole-value edit's row map, and a chain of those.

**A version stores the map its edit handed back.** Every core edit reports the
map it made, so an added observation's pair, a removed observation's pair or
removal and a created point's index arrive already spelled this way; the
viewer's own bulk edits chain the row maps they read off their two values. There
is no second vocabulary in between, and one question -- `forward` -- is asked of
every step whatever kind of edit made it.

Each case is stored as what it is rather than as a pair of dense arrays, so a map
costs the size of the edit that made it: a list of the indexes one point edit
removed, a pair per point it modified, a row map that is a sorted list of holes
plus one entry per addition, or the two or three steps a bulk edit took. A point
deletion's map is one `u32`, and an added observation's is one pair, because
delete-and-re-add gives a modified point a new index while it stays the same
point and the selection has to follow it there. An
image deletion's is a materialisation's row map chained with the one scanned off
the image subset's input and output.

**The maps are kept for every version ever minted**, including versions a new
edit after an undo discarded. They are small enough that a node holds the whole
graph of its session even after the budget has released the values, and keeping
them is what lets an index taken at any version -- a copied point id, a
constraint written against an earlier state -- still be resolved against the
version on screen.

Every serial is minted once and never reused, so a map keyed on a pair of serials
names one step for the life of the session, and a discarded version's map can
never be mistaken for a later one's.

## The version graph

The maps are not a list beside the versions but a **graph over them**. The
history keeps a step list with one entry per version ever minted, holding the
version, the version it was made from, the point map between them, and the
points that step created:

```rust
/// What a point-creating edit records about itself.
pub struct CreatedPoints {
    /// The edit's content hash (`EditedReconstruction::point_edit_hash`).
    pub hash: String,
    /// The indexes it created in that version, in creation order. Position `k`
    /// in this list is the `k` a point id carries.
    pub indexes: Vec<u32>,
}

impl History {
    /// Push a version whose edit created points, recording them.
    pub fn push_creating(&mut self, value: EditedReconstruction, map: PointMap,
                         label: impl Into<String>, created: Option<CreatedPoints>)
        -> VersionSerial;

    /// Where index `index` of version `from` sits in version `to`. Walks back
    /// to the last version the two share, inverting each step's map, then
    /// forward. `Err` carries the version the walk stopped at.
    pub fn follow(&self, from: VersionSerial, to: VersionSerial, index: u32)
        -> Result<u32, VersionSerial>;

    pub fn ancestry(&self, serial: VersionSerial) -> Vec<VersionSerial>;
    pub fn parent_of(&self, serial: VersionSerial) -> Option<VersionSerial>;
    pub fn created_by(&self, serial: VersionSerial) -> Option<&CreatedPoints>;
    pub fn all_serials(&self) -> impl Iterator<Item = VersionSerial> + '_;
}
```

**The step list is never pruned** -- not by the budget, which releases values
and never steps, and not by the truncation a new edit after an undo performs. So
a discarded redo tail is still walkable, and an index taken on it still has a
graph to be followed through.

**Every base has a hash, and so does every point-creating edit.** A base's
content hash is computed from the value without writing a file and equals what a
save of it writes, and a point edit that creates points is hashed over the base's
hash plus the records it adds
([`../core/reconstruction/edited-reconstruction.md`](../core/reconstruction/edited-reconstruction.md)
§ "Hashes"). A value built in memory, with no file behind it, therefore
hashes exactly like a loaded file. A base that a whole-value edit builds, such
as Delete Image, Bake Transform or a materialisation, carries no stored hash,
because what it holds is not the file the node was read from; its hash is
computed from its own content. So an id minted against it names that base and
no other, while an id taken from the file still names the file's content, and
both resolve through this graph.
Those hashes plus this graph are what a point id is minted against and resolved
through ([goto-point.md](goto-point.md) § "The ID forms and the version graph").

The edit that records a `CreatedPoints` is
[`edits/commit-track.md`](edits/commit-track.md), where the committed track came
off no point: it puts a point in the value that no base holds a row for, so the
id it is shown under is the edit's own hash and its place among that edit's
creations, and the record of that has to outlive the cursor moving away from the
version. Every other edit modifies or removes points a base already has, and
pushes with no created list.

## What follows a map

**The selection.** A selected point is an index into the version it was chosen
in. Across an edit it is put through that step's map: a surviving point keeps
whatever index the map gives it, and a point the edit removed clears the
selection. Across an undo it goes through the same map backwards. So deleting a
point clears the selection (the point is gone), deleting a *different* point
leaves it exactly where it was (indexes are stable across a point edit), and
deleting an image moves it to wherever the renumbering put the same point --
which an undo then moves back.

An undo does not restore a selection the edit cleared. The map says where an
index went, not what the user was looking at, and inventing the second from the
first would be a guess.

**The image selection** follows no map, because there is not one for it -- but
it does follow the *photograph*. A cursor move is a step through the node's
history and not a statement about what the person is looking at, so the image on
screen stays on screen: the move reads the selected image's `.sfmr` name before
it steps, and puts the selection back on the image of that name in the version
it lands on. For every edit that leaves the image set alone -- a point edit, a
bench step, an adjustment -- that is the same index it started at; across an
edit that renumbered the image set it is the index the same photograph now holds;
and where the version it lands on has no image of that name, which only a
`delete_camera_image` can produce, the selection clears because there is nothing
left to show. The camera selection is re-derived from the image that was kept,
as `AppState::select_image` derives it; a lens selected on its own, with no
image, is kept while its index is still one the version has.

`delete_camera_image` itself carries the selection the same way, which is what
moves it down with its own renumbering rather than dropping it, and so does
*Sort Images by Name* ([edits/sort-images.md](edits/sort-images.md)), which
gives every image the index its name gives it. The caches keyed
by an image index *are* dropped, by all four
([document-model.md](document-model.md), "What a bulk edit owes the rest of the
viewer").

**Camera view** follows the photograph by the same rule. It names the image it
looks through by index and by name, and an undo, a redo or a jump, a sort of
the images and a `delete_camera_image` (the image menu's `Delete Image` as
well) put it back on the image of that name in the version at the cursor
(`camera_lock::follow_camera_view_image`). A reconstruction holds each image
name once ([sfmr-file-format.md § `images/names.json.zst`](../formats/sfmr-file-format.md#imagesnamesjsonzst)),
so the image of that name is the photograph itself. Where that version has no image of
the name, because the photograph looked through is the one deleted or the
cursor has moved back past the Add Images that brought it in, camera view ends
with the viewport where it stands, as the selection clears; an undo that
puts the image back does not enter it again, camera view not being part of a
version. A transition easing into camera view holds the image it will look
through by index and name too, and is moved the same way, landing with no
camera view where its photograph is gone. An edit of the node ends a camera
held in hand on it first ([edits/move-camera.md](edits/move-camera.md)); a
cursor move does not, and moves the held camera to its photograph's new index
with camera view, so a commit moves the photograph it was taken on. The lock
takes everything it measures against again from the version at the cursor: the
stored pose `Escape` puts back and the dead band measures from, and the
intrinsics, observations and stored residual the lock banner reads
([edits/move-camera.md](edits/move-camera.md) § "Undo"). Where the
version at the cursor has no image of that name, the lock is dropped with
nothing committed, since there is no image to commit the pose to, and camera
view ends.

An undo, a redo or a jump also puts the viewport at the pose the version at
the cursor gives that photograph, since a step across a Move Camera or a bundle
adjustment can change it. The Edit menu's Undo and Redo, the Edit History
panel's jump and the wire's `undo`, `redo` and `jump_to_version` all call
`camera_lock::resnap_camera_view` once the move has landed, which follows the
photograph by name and then snaps to its pose, so they cannot come to
differ. While a camera is held in hand it follows the photograph by name and
does not snap, a commit being what releases a lock.

## The Edit menu and its shortcuts

The menu bar's **Edit** menu, in
[app/menu.rs](../../crates/sfm-explorer/src/app/menu.rs), holds seven actions, each
greyed with a hover text saying why when it does not apply:

| Item | Shortcut | Enabled when |
|------|----------|--------------|
| Undo | `Ctrl/Cmd+Z` | the selected reconstruction has a version to step back to |
| Redo | `Ctrl/Cmd+Y`, also `Ctrl/Cmd+Shift+Z` | it has a version to step forward to |
| Delete Point | `Delete` | a 3D point is selected |
| Delete Image | -- | an image is selected |
| Move Camera | `M` | the viewport is looking through a posed image ([edits/move-camera.md](edits/move-camera.md)) |
| Cancel Camera Move | `Esc` | a camera is being moved |
| Switch Camera Model… | -- | a camera or an image is selected and a camera model proposal can open on its camera ([edits/switch-camera-model.md](edits/switch-camera-model.md#invocation)) |

`Move Camera` reads **Commit Camera Move** while a camera is in hand, because it
is the same key and the same gesture from the other end: `M` takes the camera and
`M` puts it down.

Only one redo spelling is written beside the menu item, because a menu that
lists two spellings of one action reads as two actions; both are live.

The shortcuts are gated on egui's own keyboard arbitration, so a text field or a
`DragValue` being typed into keeps `Delete` and `Ctrl+Z` for its own editing.

`Delete Image` and `Move Camera` are also on the **image row's context menu** in
the Scene Graph panel, beside the two `Resect Image` entries, which is where a
specific image is addressed. It asks for no confirmation: it is an edit with a history behind it,
and undo is the answer to a mis-click. The resections beside it are edits like
this one ([edits/resect-image.md](edits/resect-image.md)).

The edits of a whole reconstruction are on the **reconstruction row's context
menu** instead, and act on the row right-clicked rather than on the selection:
`Bundle Adjust...` ([edits/bundle-adjust.md](edits/bundle-adjust.md)),
`Retriangulate All Points ▸` ([edits/retriangulate-point.md](edits/retriangulate-point.md)),
`Refit All Points` ([edits/refit-all-points.md](edits/refit-all-points.md)), `Refine All
Normals ▸` ([edits/refine-all-normals.md](edits/refine-all-normals.md)),
`Fill Surface Gaps...`
([edits/fill-surface-gaps.md](edits/fill-surface-gaps.md)), `Expand All
Track Views...`
([edits/expand-all-track-views.md](edits/expand-all-track-views.md)), `Prune Covered
Observations...`
([edits/prune-covered-observations.md](edits/prune-covered-observations.md)), `Build Patch
Cover...` ([edits/build-patch-cover.md](edits/build-patch-cover.md)), `Sort Images by Name` ([edits/sort-images.md](edits/sort-images.md)),
`Convert to Embedded Patches`, `Convert to Patch Surfaces` and `Drop Patch
Surfaces` ([scene-graph.md](scene-graph.md)).

## The Edit History panel

A dock tab, **Edit History**, registered with the panel layout like every other
panel ([panel-layout.md](panel-layout.md)): it is in the Panels menu, in the
stock grid behind the Image Browser and the Action Log, and a layout file spells
it `edit_history`. It shows the **selected** node's history, since that is the
node the Edit menu and its shortcuts act on.

The panel is [edit_history_panel.rs](../../crates/sfm-explorer/src/edit_history_panel.rs),
one function over `&AppState` that reports what was clicked:

```rust
/// What the panel reports back to the dock.
pub(crate) struct EditHistoryResponse {
    /// The version a click asked for, and the node it belongs to.
    pub jump: Option<(ReconId, VersionSerial)>,
}

pub(crate) fn show(ui: &mut egui::Ui, state: &AppState) -> EditHistoryResponse;
```

It keeps no state of its own, so there is nothing of the panel's to lose when it
is closed, and it decides nothing: the dock hands the click to
`AppState::jump_to_version` ([state/edits.rs](../../crates/sfm-explorer/src/state/edits.rs))
and that is what moves the cursor.

**A row per version, oldest first**, with a compact **Version** column showing
the version's minted serial exactly as `vN`, separate from its description.
The serial is the row's `Version::serial`, never its position in the list: an
undo leaves it unchanged, and a new edit after an undo receives a new serial
after it discards the redo tail. The other columns carry the version's label
and its unshared bytes, written for a person to read (`2.00 KiB`, `165 MiB`).
A header above them names the node and counts its versions. The time it was
made remains in the row's hover text.

**Two marks.** The row at the cursor is marked with `▶` and drawn as the
selected row: it is what the node is showing. The row at the **disk state** --
the version the node's file on disk holds, which is the version it was loaded at
until a save moves it (`History::disk_serial`, [saving.md](saving.md)) -- is
marked with `●`. A cursor
mark anywhere but the disk mark says the node has moved off the version on disk.
Whether it is **dirty** is the finer question, asked of the document half alone:
a bench step above the disk mark is a row like any other and leaves the node
clean, because a save of it would write the same bytes ([bench.md](bench.md)).

**A row whose value the budget released still lists**, says `(released)`, and
refuses the jump with a hover text saying why: the maps are kept for every
version ever minted, so the history still knows what happened there, and only
the value it would return to is gone.

**Clicking a row jumps the cursor to it**, in either direction and in one step
(§ "Jumping to a version"): G11 of the interaction rules
([interaction-rules.md](interaction-rules.md)). The cursor's own row is not a jump and is disabled;
its hover says it is what the node shows.

**With no node selected**, or with a node whose history is the one version it
was loaded at, the panel says so rather than showing an empty list.

**Keyboard.** The panel adds no shortcut and holds no text field, so
`Ctrl/Cmd+Z` and `Ctrl/Cmd+Y` keep working with the focus in it: they are read
outside the dock, under egui's keyboard arbitration, and nothing here asks for
the keyboard. An undo or a redo moves the mark the panel draws, since the panel
reads the cursor rather than remembering it.

## Jumping to a version

`AppState::jump_to_version(id, serial)` moves a node's cursor straight to one
version:

```rust
pub fn jump_to_version(&mut self, id: ReconId, serial: VersionSerial) -> Result<(), String>;
```

**It is the run of undos or redos that separates the two versions.** The cursor
is walked one version at a time and the selection is put through each step's map
in turn, so a jump over three edits leaves the selection exactly where three
undos would have, including the case where one of the steps removed the point
and cleared it. Writing it as the composition rather than as a single map from
serial to serial is what keeps one rule for where a selection goes.

**It is refused as a whole** when the destination is not one of that node's
versions, when it is where the cursor already is, or when any version the walk
would pass through, the destination included, has had its value released: the
check runs over the whole span before the cursor moves, so a refusal leaves the
cursor where it was.

What a bulk edit owes the rest of the viewer is owed here too: the walk may pass
a version whose base renumbered the image set, so the caches keyed by an image
index are dropped, exactly as an undo drops them, and the image selection is
found again by name in the version the walk comes to rest on.

**Undo and redo are the same walk, one step long.** All three moves go through
one private `AppState::move_cursor`, which takes the move's own gate (a closure
that answers the target position or the refusal) and does the rest: the busy
refusal and the not-loaded refusal before the gate, then the walk, the selection
follow, the cache drop and the one log entry. So the three cannot come to differ
in the stages they report or in the order they refuse in.

## The Action Log

Every edit, undo and redo writes one `Edit` entry naming the node, what was done
and the step's serials
([action-log.md](action-log.md)):

```
Deleted point 12345 in run_a (v3 → v4)
Deleted image IMG_0007.jpg from run_a (v4 → v5)
Undo: Deleted image IMG_0007.jpg from run_a (v5 → v4)
Redo: Deleted image IMG_0007.jpg from run_a (v4 → v5)
Go to: Opened run_a (v5 → v3)
```

A jump is one entry however many versions it crossed, because it is one thing
the user asked for; its text is the label of the version it arrived at, and its
serials are where it started and where it stopped rather than every version in
between.

An undo's text is the label of the version it left, so the log says what was
undone rather than what is now showing. A refused edit writes a failed entry
carrying its reason.

The log and the history are not the same thing and neither is derived from the
other. The log is text, per session, and complete: it records selections,
display changes and view moves alongside the edits. The history is the replayable
record, per node, and holds values. The log's non-goal "an undo stack" stays true
of the log.

## Implementation notes

**Inverting a row map is core's problem, not this module's.** `RowMap::inverse`
is a binary search over a run rather than a point, for a reason its own spec
states; the history calls it and adds nothing.

**A chain inverts in reverse.** `Chain` applies its steps in order forward and in
reverse order backward, and both fold through `Option`, so a point that any step
removed resolves to nothing rather than to whatever the next step would have made
of a stale index.

## Testing

`crates/sfm-explorer/src/document/tests.rs` covers the cursor and the step list:
that undo and redo move the cursor without moving the versions, that an edit
after an undo truncates the tail and keeps its maps, that serials are not reused,
and that the budget releases values and never maps. The maps themselves are
covered in core, in `crates/sfmtool-core/src/reconstruction/edited/tests.rs`:
each case forward and inverse, over maps built the way the edits build them. The
scan a row map comes from is covered beside `RowMap`, in
`crates/sfmtool-core/src/reconstruction/edited/row_map/tests.rs`.

`crates/sfm-explorer/src/state/edits/tests.rs` covers what follows: a surviving
selection keeping its index across a point edit, a deleted selection clearing,
a selection following the renumbering of an image deletion onto the same point
and coming back through the undo, the photograph on screen staying on screen
across an undo, a redo and a jump, that photograph being found again by name
across the renumbering an image deletion makes and its undo, and a deleted
photograph clearing the selection, and the three log texts. Camera view
following its photograph across a `delete_camera_image` and its undo and redo,
and ending where that photograph is deleted, is covered over the wire in
`crates/sfm-explorer/src/mcp/tests/render.rs`, and through the image menu's
`Delete Image`, with a held camera ended first, in
`crates/sfm-explorer/src/dock/tests.rs`, which also covers the Edit History
panel's jump putting the viewport at the pose of the version it lands on.
`crates/sfm-explorer/src/state/edits/tests.rs` covers the jump itself: a jump
back landing where a run of undos would have, a jump forward returning to the
version it came from, the selection arriving at the same index a run of undos
leaves it at across a point edit and a renumbering, one log entry naming the
two serials, and the refusals -- a released version, a version behind
a released one, the cursor's own version, and a serial belonging to another
node -- each leaving the cursor and the log untouched. The three moves share one
walk, so the same file pins what they share: each one's exact log sentence, the
stage rows under `undo`, `redo` and `go to` (a jump in either direction counting
its steps), every refusal word for word with none of them writing an entry, and
a node closed since its id was taken refusing all three with the one
not-loaded sentence.

`crates/sfm-explorer/src/display_transform/tests.rs` covers the framing on the
timeline: an undo of a reframe returning the transform before it, two undos
across a reframe and a point deletion giving the reframed transform and then the
original, a reframe after an undo leaving nothing to redo and the node clean,
and an undo and a redo across a bake moving the value and the transform together
while the picture holds still.

`crates/sfm-explorer/src/edit_history_panel/tests.rs` runs the panel through
`Context::run_ui` and reads the strings it painted: the rows in oldest-first
order with their minted serials and the cursor and disk marks on the right
ones, the mark following an undo, serial identity across undo and a new edit
that truncates the redo tail, a released row listing and saying so, the two empty states, and a
synthesized click on a row reporting that version -- which the test then jumps
to, so what the panel offers and what the jump does are asserted together. The
sizes are checked against the strings a row states them in.

`crates/sfm-explorer/tests/ui_basic.rs` covers what no headless frame can: the
panel drawn in a real window, brought to the front by a layout file naming it
alone, listing the loaded node's one version.

## Non-goals

- A branching history. A new edit after an undo discards the redo tail.
- History across sessions. The versions live as long as the viewer. Recording
  a session to a file so that it can be replayed is proposed in
  [session-recording.md](../drafts/session-recording.md).
- Restoring a selection an edit removed.
- Editing a version from the panel: a row is a place to stand, not a thing to
  rename, delete or export.
