# Track View

Track View is the SfM Explorer panel that shows one **track**, the
observations of one point across the photographs, one row per observation with
the measurements of each: where it sits in its image, how far it lies from where
the point projects, and whether the patch of surface it shows looks like the
others. It draws one body in two modes. With its **Edit** box clear it shows the
selected 3D point read as a track, measured the way the bench measures a track,
and changes nothing. Ticking the box puts that point on the **bench**, where an
item is held beside the reconstruction and judged before it is committed to it
([`bench.md`](bench.md)), and makes the new track the focused item, the one item
the viewer is editing; a point already put on the bench has its existing track
focused instead, and with no point selected the tick focuses the item that was
focused most recently. With the box ticked the panel shows the focused item,
together with the controls that fit it, set which observations it keeps, and
commit it, and the measurements that are kept current as it changes. Clearing
the box stops the editing and leaves the item on the bench.

The panel has an explicit mode so that it always says which of the two things is
on screen, and it does not list the bench: the Scene tree already lists each
node's bench in two groups that say which stage each item is at, and a
double-click there is the way into editing an item. What the panel does keep,
beside the box, is a strip of the few items most recently edited, so the way
back to one of them is one click.

Related specs: [`bench.md`](bench.md) (the bench, the versions its steps push,
the viewed track and the Scene tree groups),
[`edits/commit-track.md`](edits/commit-track.md) (the Commit button's edit),
[`scene-graph.md`](scene-graph.md) (the Bench rows' gestures),
[`multi-panel-image-browser.md`](multi-panel-image-browser.md) (the Image Detail
panel, which carries the gestures that name a pixel and draws the focused item
as its bench layer), [`viewer-3d-bench-layer.md`](viewer-3d-bench-layer.md) (the
same track in the 3D viewer), [`../core/bench/bench.md`](../core/bench/bench.md)
and [`../core/bench/editable-track.md`](../core/bench/editable-track.md) (the
value the body shows and every step it calls), [`panel-layout.md`](panel-layout.md)
(its tab and its home), [`goto-point.md`](goto-point.md) (the dialog both modes
reach), [`background-tasks.md`](background-tasks.md) (where Fit, the stage
change and both searches run), and
[`sift-index.md`](sift-index.md) (the `.kdf` a search queries).

---

## The interface

The panel is [track_view/](../../crates/sfm-explorer/src/track_view/):
[mod.rs](../../crates/sfm-explorer/src/track_view/mod.rs) holds the checkbox,
the empty state and the choice between them and the body,
[recent.rs](../../crates/sfm-explorer/src/track_view/recent.rs) is the recent
items strip,
[header_buttons.rs](../../crates/sfm-explorer/src/track_view/header_buttons.rs)
holds the copy and go-to icon buttons the header draws beside a point ID in
either mode, and
[body/](../../crates/sfm-explorer/src/track_view/body/) is the one body that
draws both modes: `mod.rs` the header, the toolbar and the boxes, `table.rs` the
observation table, `tile.rs` the tile each row draws and its hover view, as
rendered and in the reference photograph's colours (§ "Colour Correction",
§ "View Direction"),
[`term_picture.rs`](../../crates/sfm-explorer/src/track_view/body/term_picture.rs)
the line and the picture of the track's view-direction term (§ "The picture of
the view-direction term"),
[`selected_row.rs`](../../crates/sfm-explorer/src/track_view/body/selected_row.rs)
the outline of the selected image's row and the scroll that brings it on screen
(§ "The observation table"),
`crop.rs` the values of a row's crop read off its track, `surface_plot.rs` the self-similarity surface plot,
[`patch_surface.rs`](../../crates/sfm-explorer/src/track_view/body/patch_surface.rs)
the pictures of the track's patch surface (§ "The patch surface"),
[`masked_plane_cells.rs`](../../crates/sfm-explorer/src/track_view/body/masked_plane_cells.rs)
the cells a *Masked Plane Normal* read, drawn in a row's *Heights* cell and
its hover view (§ "The masked-plane cells"), `reference.rs` the
*Reference* column's cells, hover text and sort key,
[`zncc_hover.rs`](../../crates/sfm-explorer/src/track_view/body/zncc_hover.rs)
the *ZNCC* cell's hover at the track stage, and `patch.rs` the warp a
track-stage tile is rendered through and the picture of a track's own patch,
which the header and the strip both draw. The crop itself and the marks
both hover views draw are in
[patch_pictures/](../../crates/sfm-explorer/src/patch_pictures/), which the
Track Table's picture columns use too: `crop.rs` cuts a photograph around a
patch's outline and draws it and its hover view, and `marks.rs` holds the
hover views' dot, ring and dashed line, the ring's caption bullet,
`CONTEXT_FACTOR` and the hover side. The
viewed track is [bench/viewed.rs](../../crates/sfm-explorer/src/bench/viewed.rs).
The bench steps the body reports are `AppState` methods in
[bench.rs](../../crates/sfm-explorer/src/bench.rs), and the dock applies them in
[dock.rs](../../crates/sfm-explorer/src/dock.rs).

```rust
pub(crate) struct TrackView {
    body: TrackBody,
    recent: RecentStrip, // the chips' uploaded patches, keyed by item and track Arc
}

impl TrackView {
    pub(crate) fn new() -> Self;
    pub(crate) fn show(&mut self, ui: &mut egui::Ui, state: &AppState) -> TrackViewResponse;
    pub(crate) fn forget_recon(&mut self, id: ReconId);
    /// Whether Edited mode's *Lock* box is ticked: what the dock hands Image
    /// Detail, whose track-stage dot slides the patch when it is and moves one
    /// sighting's keypoint when it is not.
    pub(crate) fn lock(&self) -> bool;
}

pub(crate) struct TrackViewResponse {
    /// The box ticked (`true`) or cleared (`false`).
    pub set_edit: Option<bool>,
    /// What the body reported, or the empty state in its place; `None` only
    /// with no reconstruction selected.
    pub body: Option<TrackBodyResponse>,
    /// A chip in the recent items strip clicked: its item's node and label.
    pub focus_item: Option<(ReconId, String)>,
}

pub(crate) enum BodyMode {
    Viewed, // the viewed track, Edit clear
    Edited, // the focused item, Edit ticked
}

pub struct TrackBodyResponse {
    pub mode: Option<BodyMode>,               // the mode drawn; None for the empty state
    pub viewed_thresholds: Option<Thresholds>, // Viewed: a box moved the read-only bars
    pub discard: Option<String>,
    pub rename: Option<(String, String)>,
    pub fit: bool,
    pub(crate) normal: Option<NormalStep>,    // one of the two normal buttons
    pub(crate) normal_with_settings: bool,    // Normal With Settings...
    pub set_stage: Option<StageKind>,
    pub apply_thresholds: Option<Thresholds>, // Edited: a threshold box released
    pub accept_walk: Option<usize>,           // a kept-at-seed row's Accept walk
    pub split: Option<Vec<usize>>,
    pub pick_row: Option<(usize, bool)>,      // Edited: a row click, and whether it extends
    pub duplicate: bool,
    pub commit: bool,
    pub surface_tiling_off: bool,          // the Surface Tiling Mode box cleared
    pub search_descriptors: Option<usize>,  // Find matches by SIFT query
    pub search_geometry: Option<usize>,     // Find matches by geometry; track stage only
    pub set_verdict: Option<(usize, Verdict)>, // a row's Keep switch, or its pin pinning
    pub unpin_verdicts: Option<Vec<usize>>,    // a pin, Unpin in a menu, or the Keep heading's pin
    pub pin_verdicts: Option<Vec<usize>>,      // the Keep heading's pin when no row is pinned
    pub request_goto_point: bool,              // the header's go-to button, or the empty state's
    pub save_patch: Option<SavePatchRequest>,  // Save Patch...: the shown point or bench track
    pub load_patch: Option<ReconId>,           // Load Patch... into this node's bench
    pub select_image: Option<usize>,
    pub request_camera_view: Option<usize>,
    pub reveal_feature: Option<[f32; 2]>,
    pub hovered_image: Option<usize>,
    pub has_pointer: bool,
}

impl AppState {
    /// What the Edit box asks: `true` puts the selected point on the bench
    /// (focusing the item already from it), or with no point selected focuses
    /// the most recent item; `false` unfocuses.
    pub(crate) fn set_editing(&mut self, id: ReconId, on: bool) -> Result<(), String>;
    /// The selected point's index on `id` when the version at the cursor holds
    /// it: the selection the box and `set_editing` both read, so a deleted or
    /// out-of-range point counts as no point selected.
    pub(crate) fn selected_point_held_in(&self, id: ReconId) -> Option<usize>;
    /// The item Track View or Annotation View edits, one for the viewer, and
    /// its node and origin selected; no version, one `Selection` row ([`bench.md`](bench.md)
    /// § "The focused item").
    pub(crate) fn focus_bench_item(&mut self, id: ReconId, label: &str) -> Result<(), String>;
    /// Leave no item focused, every item staying on its bench, and select the
    /// item's origin or clear the point selection. No version.
    pub(crate) fn unfocus_bench_item(&mut self);
    /// The focused item's label on `id`'s bench when it is a track, which the
    /// box reads.
    pub(crate) fn focused_track_label(&self, id: ReconId) -> Option<&str>;
    /// The focused item's origin followed to the cursor, which is the one
    /// point a selection may name while the item stays focused.
    pub(crate) fn focused_origin(&self) -> Option<PointRef>;
    /// The first entry of `recent_items` of `kind` on its node's bench at the
    /// cursor: with `ItemKind::Track`, what a tick with no point selected
    /// focuses.
    pub(crate) fn most_recent_item_of(&self, kind: ItemKind) -> Option<(ReconId, String)>;
    /// Build or take from its cache the viewed track for the selected point,
    /// which Viewed mode draws ([`bench.md`](bench.md) § "The viewed track").
    pub(crate) fn refresh_viewed_track(&mut self);
    /// The read-only bars Viewed mode's boxes hold, session state.
    pub(crate) fn set_viewed_thresholds(&mut self, bars: Thresholds);
    /// A Scene tree double-click on a Bench row: focus the item, which
    /// selects its node, and raise Track View.
    pub(crate) fn edit_bench_item_at(&mut self, id: ReconId, position: usize);
    /// Image Detail's *Start cluster on the bench here*, raising Track View.
    pub(crate) fn start_cluster_here(&mut self, image: ImageRef, pixel: [f32; 2]);
}
```

A frame in the dock asks for the viewed track, draws, and applies what came back
by the mode that was drawn:

```rust
state.refresh_viewed_track();
let response = track_view.show(ui, state);
if let Some(on) = response.set_edit {
    state.set_editing(id, on)?;         // a put is a bench step, refused in its own words
}
if let Some((node, label)) = &response.focus_item {
    state.focus_bench_item(*node, label)?; // a chip: no version, never busy-refused
}
match response.body.and_then(|b| b.mode) {
    Some(BodyMode::Edited) => { /* each step on the focused item */ }
    _ => { /* selection, hover, Go to Point, set_viewed_thresholds */ }
}
```

### Why it is shaped this way

**One body, drawn in two modes, rather than two bodies.** The two modes show the
same kind of thing, one track, and a person comparing a committed point with its
bench copy should be comparing two tracks, not two layouts. Reading the
committed point as an editable track also measures it the way the bench
measures a track, so its numbers mean what the same column means once the point
is put on. The differences between the modes are what can be changed, and they
are branches on the mode in one body.

**The mode is derived from the focused item, so nothing about it is stored in
the panel.** A panel flag would have to be set by each of the places that can
focus or unfocus an item, and an Undo that takes the item off the bench would
leave it disagreeing with the bench at the cursor. Reading the focused item's
label each frame costs one lookup on the bench.

**The panel decides nothing.** `show` takes `&AppState` and every gesture lands
in the response; the dock applies each through the `AppState` method that pushes
the version, as every other panel's response is applied, because the panel holds
the state immutably while it draws. The response carries the mode, and the dock
applies a Viewed frame's response by the few gestures that mode has, so a
field only Edited mode sets can never act on a track that is on no bench.

**The file chooser is the dock's, not the panel's.** An entry that needs a file's
path reports the gesture and nothing else. That keeps `show` a pure egui function a
headless frame can run, the same split the resection's `.matches` chooser
takes.

---

## Placement

A dock tab, `Tab::TrackView`, titled **Track View** and named `track_view` in
the layout file and on the wire. Its home is the top-right node, as the first
and active tab of that leaf with Annotation View and Camera Intrinsics behind
it, so the stock grid
is

```
+--------+--------------------------------------+---------------------------------------------------+
| Scene  |[3D Viewer][Image Detail][Track Table]| [Track View][Annotation View][Camera Intrinsics]  |
+--------+--------------------------------------+---------------------------------------------------+
|Backgr. |[Image Browser][Action Log][Edit History]                                                 |
+--------+------------------------------------------------------------------------------------------+
```

and the group the layout's placement rules call home is
`[TrackView, AnnotationView, IntrinsicsDetail]` ([`panel-layout.md`](panel-layout.md) § "Home
positions"). The narrow right-hand column suits the panel because it is a table
of rows about a selection rather than a picture of one, and reads beside the
picture rather than instead of it. It is a panel like any other: closeable,
ticked in the Panels menu, and saved in the layout file.

**A saved layout that names `point_track` or `track_edit` is refused whole.**
Those are unknown panel names like any other, and the refusal is the ordinary
one from [`panel-layout.md`](panel-layout.md) § "Validation", prefixed with the
path to the leaf and listing the twelve names that exist: `unknown panel
"point_track"; the panels are scene, background_tasks, viewer_3d, image_browser,
image_detail, track_view, annotation_view, camera_intrinsics, action_log, edit_history,
track_table, colour_model`. The
reader carries no alias for either, and the at-most-once rule applies to
`track_view` as to every other name. Reset Layout is the way back, and saving the
layout afterwards writes a file the viewer reads.

A default-layout file naming either takes the path every refused startup load
takes (§ "The default layout file" in the panel-layout spec): nothing of the file
is applied, the viewer comes up on the stock grid with Track View in it, and the
failed `Layout` entry `Load layout from <path>: <reason>` goes on the viewport
status line, so the person sees why their layout did not come back.
`LAYOUT_VERSION` is `2`: the version tags the document's shape, and a panel name
is a value a leaf holds, not a key or a node kind.

---

## The Edit checkbox

The first row of the panel is a checkbox, **Edit**, with the recent items strip
to its right on the same row (§ "The recent items strip"), and nothing else is
drawn above it in either mode.

**The box shows the focused item, not an independent setting.** It is checked
if and only if the focused item is a track on the selected node's bench
(`AppState::focused_track_label`, [`bench.md`](bench.md) § "The focused item").
A focused annotation leaves it clear: Annotation View's own *Edit* box is
ticked for that ([annotation-view.md](annotation-view.md) § "The Edit box"),
and focusing an annotation unfocuses a track and the reverse, there being one
focused item.
Every way the focused item can change therefore moves the box on the next frame
with no code keeping the two in step: a Scene tree double-click, a step that
puts an item on the bench, a wire call, and an Undo or Redo that lands on a
version without the item.

There is **one focused item for the viewer**, and a point track and a cluster
are not two kinds for that purpose. Both are editable tracks at different
stages, which is why the Scene tree draws them in two groups and still marks
one selected row across both ([`bench.md`](bench.md) § "The Bench groups in the
Scene tree"). So a ticked box names exactly one item, whether it sits under
*Bench Points* or *Bench Clusters*, and focusing a cluster while a track is
being edited leaves the track on the bench, unfocused.

### Transitions

The rules keep one invariant: **while an item is focused, the selected node is
the focused item's node, and the selected point is the item's origin followed
to the cursor, or no point.** An item with no origin (a cluster, a duplicate, a
split, a track whose origin was deleted) is focused with no point selected.

| From | Gesture | What happens | Then shown |
|---|---|---|---|
| Viewing a selected point | Tick Edit | `put_point_on_bench(selected point)`: a new item, focused, in one version; or, when an item on the bench already came from that point, that item is focused instead, with no version | Edited mode, on that item |
| Viewing, no point selected | Tick Edit | The most recently focused item still on a bench at the cursor is focused, with no version, and its node selected; with none, the box is greyed, its hover text naming the ways in | Edited mode, on that item |
| Editing | Clear Edit | `unfocus_bench_item`: the item stays on the bench and nothing is focused, with no version. Its origin is selected when it resolves at the cursor; otherwise the point selection is cleared. The node stays selected | Viewed mode, on the origin, or the empty state |
| Editing | Select another point: a click in the 3D viewer or Image Detail, *Go to Point*, the wire's `select_point` | The item is unfocused, with no version, and the new point is selected | Viewed mode, on that point |
| Editing | Select the item's own origin | Nothing changes | Edited mode, same item |
| Editing | Clear the point selection (a click on empty space) | The item stays focused | Edited mode, same item |
| Editing | Select an image or a camera of the focused item's node (a row click, a thumbnail, a frustum) | The item stays focused | Edited mode, same item |
| Editing | Select another node, or an image, camera or point of another node (a Scene tree click, the Image Browser, the 3D viewer, `[` and `]`, opening a file, the wire) | The item is unfocused, and the selection is what the gesture made it | Viewed mode, on the new selection |
| Either | Click a chip in the recent items strip | That item is focused, with no version, and its node and its origin are selected (or the point selection cleared) | Edited mode, on that item |
| Either | *Load Patch...* | The file's track is put on the selected node's bench in one bench version, with no origin and no change to the reconstruction, and focused; the point selection is cleared | Edited mode, on the loaded track |
| Either | Double-click a Bench row in the Scene tree | The same as a chip, and the panel is raised; the 3D viewport moves onto a track's point | Edited mode, on that item |
| Either | *Edit on Bench* in the 3D viewport or Image Detail, or a double-click on a point or a feature | The point is selected (which unfocuses any other item), then as the ticked box from that point, and the panel is raised, unless it shares a node with the panel the gesture was made in ([panel-layout.md](panel-layout.md) § "A raise from a gesture") | Edited mode |
| Either | *Start cluster on the bench here* in Image Detail | A cluster is put on the bench and focused, the point selection is cleared, and the panel is raised, unless it shares a node with Image Detail | Edited mode, on the cluster |
| Either | *Create Track Here* in Image Detail, or its Control+Shift click, once its worker lands a track | The track is put on the bench and focused, then committed; the point it wrote is the item's re-seated origin and is selected, so the item stays focused. No panel is raised | Edited mode, on the new item |
| Editing | *Duplicate*, *Split off N rows* | The new item is put on the bench and focused; it has no origin, so the point selection is cleared | Edited mode, on the new item |
| Editing | *Discard* | The item leaves the bench (a version) and is unfocused, and the selection is left as a cleared box leaves it, from the origin as it resolved before the discard | Viewed mode, on the origin, or the empty state |
| Editing | *Commit* | The origin is re-seated on the written point and that point selected, so the item stays on the bench and focused | Edited mode, on the same item |
| Either | Undo or Redo | The item stays focused while the version landed on holds it, and is unfocused, with the selection unchanged, when it does not | Edited mode on the item, or Viewed mode |

The box is greyed while a background task holds the node, with the node's own
busy sentence, only when ticking it would put a point on the bench, since that
is a bench step and a bench step is refused then. Clearing it, ticking it over
a point an item on the bench already came from, ticking it with no point
selected and clicking a chip push no version and are never greyed for a busy
node.

**Ticking Edit with no point selected** focuses the first entry of the recent
list whose item is a track on its node's bench at the cursor
(`AppState::most_recent_item_of`), on any loaded node, and selects that node. That
is the strip's first track chip when the row has room for one. The box's hover text
names it, so a panel too narrow to draw the chip still says what the tick does:
*"Tick to edit pt3d_a1b2c3d4_1207 again"* (`track_view::again_hint`). It is
greyed only when no entry is on a bench, and
its refusal is then one sentence naming the three ways in: *"Nothing to edit:
select a point, double-click a track in the Scene tree's Bench Points and Bench
Clusters groups, or right-click a pixel in Image Detail and choose "Start
cluster on the bench here"."*, the last quoted from that entry's own constant
(`track_view::nothing_to_edit`). It names the groups that hold tracks and not
Bench Measurements or Bench Annotations, since their items are shown in
Annotation View
([annotation-view.md](annotation-view.md)).

**The recent list** is `AppState::recent_items`: every item focused this
session, most recently focused first and each once. Every focus, whether a
gesture, a wire call or a step that put the item on, moves the item to the
front. An entry is dropped when its node is closed, and the list is emptied by
*Close All*. An entry whose item is not on its node's bench at the cursor is
skipped by a reader rather than dropped, so an undo of a discard brings it back.
The list is not cut to any length: the strip draws the first entries that are on
a bench, so skipped entries do not leave it short. It is session state: not in a
version, not saved with the layout, and not on the wire.

### Why each transition is the one it is

**Clearing Edit only unfocuses.** The box stands for "being edited", not for
being on the bench, and a discard already has its own toolbar button and
Scene tree menu entry. An Edit-clear that discarded would make looking at the
committed point cost the person their verdicts and their fit.

**An unfocus is not a version**, and neither is a focus: each writes one
`Selection` row (`Stopped editing IMG_0042@142,198`, `Editing
IMG_0042@142,198`) and leaves the history alone. A person who turns an
observation out, clears Edit to look at the committed point and presses Ctrl+Z
gets the verdict back, rather than spending the undo on the change of what was
being edited; and flipping Edit to compare a track with its committed point
pushes nothing.

**Ticking Edit on a point already on the bench reuses its item**: the item whose
origin, followed to the cursor, is that point is focused rather than a second
one put on, which is what `put_point_on_bench` does for every way in. Two items
for one point are two answers to one question, and with no list of items in the
panel a second one would be easy not to notice.

**Selecting another point leaves Edited mode.** A click on a point in the 3D
viewer is a request to look at that point, and a panel that went on showing a
different track would answer another question. Because focusing and unfocusing
push no version, the exit costs nothing: an undo after it takes back the last
step on the bench, not the exit. The rule lives in `AppState::select_point`,
which every point selection gesture goes through, so none of them needs one of
its own. The selection that follows the point maps after an edit assigns the
selected point directly rather than through `select_point`, so an edit that
moves the selection (a deletion of the origin, a commit's undo) leaves the item
focused.

**Selecting the item's origin, clearing the point, or selecting an image or a
camera of its node keeps it focused.** None of these names another track. An
image of the node is how a person moves between the photographs an item is
being worked on in, and a row click in the table is one.

**Anything on another node unfocuses.** There is one focused item for the
viewer, and the selected node is its node while it is focused, so a selection
on another node is a selection away from it.

**Focusing selects the item's node and origin**, or clears the point selection
when it has none, and **clearing Edit selects the origin**, or clears the point
selection. Either way the invariant holds after the gesture, and the panel
shows next what the person was just working on: the committed point the item
came from, or the empty state for an item with no point. The item is focused
before its origin is selected, so the exit rule sees the origin as the focused
item's.

**Discarding the focused item unfocuses it**, so the panel leaves Edited
mode. Focusing a neighbour instead would switch the panel to an item the person
did not ask for, and nothing on screen would say which one arrived. The
selection is what a cleared box leaves, with the origin resolved before the
discard. An undo of the discard puts the item back without focusing it.

**Commit leaves Edited mode on**, the item on the bench and focused and the written
point selected. The commit re-seats the item's origin on the point it wrote
before it selects it, so the selection is the origin and the item stays focused,
including an item that had no origin before. A person commonly commits and keeps
going, the written point is one Edit-clear away, and clearing on commit would
make Commit two bench steps. An undo of the commit takes the point and the
origin back; the selection follows the map to no point, and the item stays
focused.

**An undo or redo that unfocuses leaves the selection alone.** The item left
because the version no longer holds it, not because of a gesture about the
selection, and the selection has already followed the version's map.

**With no point selected, the tick goes back to the most recent item** rather
than being greyed. The Scene tree names every item, but the one a person has
just left is the one most often wanted, and the hover text names it before the
tick.

**Start cluster on the bench here raises Track View.** It turns Edited mode on,
which makes it the same kind of gesture as *Edit on Bench*, and that one raises
because a track staged into a panel that is not on screen gives the person
no sign of what the gesture did.
Neither raise covers the panel the gesture was made in: when Track View is a
tab in that panel's node, it stays behind it, and the bench layer there shows
the focused item ([panel-layout.md](panel-layout.md) § "A raise from a
gesture").

---

## The recent items strip

To the right of the *Edit* box, on the same row, the panel draws the items most
recently focused, most recent first, leaving out the focused item
([recent.rs](../../crates/sfm-explorer/src/track_view/recent.rs)). They are the
entries of the recent list (§ "Transitions") whose item is on its node's bench
at the cursor, from any loaded node, annotation items beside tracks. The strip
is drawn in both modes and in the empty state, so after the box is cleared its
first chip is the item just left.

**What a chip shows.** The item's patch at 24 points square, the same picture
the header's patch slot draws for that item (the patch bitmap at the track
stage, the template at the cluster stage, an empty frame when there is neither,
through `body::track_patch_image`, and an empty frame for an annotation item),
drawn with nearest filtering, and the label
beside it, shortened by a cut out of the middle so that the start and the end
both survive (`pt3d_…_1207`, `IMG_0…@142,198`), by the same middle elision the
table's *Name* column uses (`crate::elide::middle`), to at most 72 points.

**How many.** As many as fit whole in the width left on the row, up to eight. A
chip that would not fit whole is not drawn, and neither is any chip after it, so
the chips drawn are always the most recent ones. On a narrow panel there may be
none, and the box's hover text still names the item a tick focuses.

**Hover** shows the patch at 64 points, then one line each: the whole label; the
node's name (`On bull`) when more than one reconstruction is loaded; the stage
(`The track stage`); `N kept · K out · P pinned`; the origin (`Point
pt3d_a1b2c3d4_1207` when it resolves at the cursor, `From point 1207, which is
gone` when it does not, `New: read from no point` for an item that never had
one); at the track stage `Position (x, y, z)` or `Bearing (x, y, z), at
infinity`, as the Edited headline writes them (`body::position_text`); where the
item's evaluation stands (*Evaluated*, *Evaluating…*, or the refusal or failure
sentence); and *Click to edit*. A measurement item's hover gives, after its
label and node, `A distance measurement` and the image of each endpoint
(`Endpoint A: IMG_0004.jpg`, or `not placed`). An annotation item's gives `An
edge annotation` and its number of vertices (`3 vertices`).

**Click** reports the item in `TrackViewResponse::focus_item`, and the dock
focuses it through `AppState::focus_bench_item`, which selects the item's node
first when it is on another one, then its origin, or clears the point selection
for an item with no origin. A measurement item focused from its chip is shown
in Annotation View, and Track View's box is then clear; an annotation item
focused from its chip is shown there too. A focus is no
version, so a chip is never greyed while a background task holds the node.

**Double-click** is a click: the chip is a control (G10 of
[interaction-rules.md](interaction-rules.md)), and the strip takes only the
first click of a double- or triple-click. The focus that click makes takes the
chip's item out of the strip and puts the item just left first, so the chips
move under the pointer, and a second click taken at the same place would focus
the item whose chip is now drawn there.

**The patches are uploaded once.** Each chip's texture is cached against the
item and the track's `Arc`, so a chip does not upload its patch again every
frame; a step on the item gives it a new `Arc`, and the next frame uploads the
new picture. An entry the frame did not draw is dropped.

**It is not a list of the bench.** The Scene tree's Bench groups remain the full
list, per node; the strip is only the way back to the last few, which are the
ones most often wanted after a point click has left Edited mode.

---

## The selection and the focused item

The **selection** is the viewer's selected point, image and camera, which every
panel reads and which clicking in the 3D viewer or Image Detail moves. The
**focused item** is held beside it, outside every version, and the box decides
which one Track View shows: Viewed mode shows the selection, Edited mode shows the
focused item.

**The two cannot disagree about the point.** While an item is focused the
selected point is its origin or no point (§ "Transitions"), so Edited mode never
shows one track while the 3D viewer's track rays, the Image Browser's borders
and Image Detail's highlighted feature show another. A selection that would
name another point unfocuses the item first, and the panel shows that point in
Viewed mode.

**Go to Point** selects the point and raises Track View. It goes through
`AppState::select_point`, so a point other than the focused item's origin
unfocuses the item by the ordinary rule, and the panel shows the point jumped
to. The jump pushes no version.

**A click on a bench-layer handle is the handle's.** In Image Detail and in the
3D viewer, a press a handle of the focused item's figure takes owns the whole
gesture: its release selects no point under the handle and stages none, so a
click on the item's own outline, corner, edge, normal or ghost cannot pick a
feature of another point and so unfocus the item
([`multi-panel-image-browser.md`](multi-panel-image-browser.md) § "The bench
layer", [`viewer-3d-bench-layer.md`](viewer-3d-bench-layer.md)).

---

## What the panel shows

### No reconstruction selected

`No reconstruction loaded`, centred, and no checkbox.

### No point selected

With *Edit* clear and no point selected on the selected node, the panel draws
its empty state: `No point selected` above a **Go to Point...** button, which is
where a person who has an ID and does not know where to enter it looks
([goto-point.md](goto-point.md)). Under the button one line names the item a
tick of *Edit* goes back to when there is one, *"Tick Edit to edit
pt3d_a1b2c3d4_1207 again, click a recent item beside it, or double-click a track
in the Scene tree's Bench Points and Bench Clusters groups."*; otherwise it says
how many tracks the bench holds when it holds any, *"3 tracks on the bench:
double-click one in the Scene tree's Bench Points and Bench Clusters groups to
edit it."*, and otherwise names the pixel gesture: *"To work on a track from a
pixel: right-click it in the Image Detail panel and choose "Start cluster on
the bench here"."*. The count leaves out measurement items, which
Annotation View edits, so a bench holding only measurements takes the pixel
gesture's line.

A selected index the version at the cursor does not hold -- a point an edit
deleted, or an index past the end of the points -- is no selection here, and
the panel takes the same empty state, even though the base may still have a row
at that index ([document-model.md](document-model.md)).

### One body in two modes

Below the box the panel draws one body, `TrackBody`, in one of two modes
(`BodyMode`):

- **Viewed**, with *Edit* clear and a point selected: the **viewed track**, the
  selected point read as an editable track and held off every bench. Nothing
  about it can be changed.
- **Edited**, with *Edit* ticked: the focused item, and every step that acts on
  it.

Every column, tile, crop, reading and hover view is drawn the same way in both,
so a committed point and its copy on the bench are read in one layout with one
set of numbers. The differences are these:

| Part | Edited (the focused item) | Viewed (the viewed track) |
|---|---|---|
| Header label | the item's label, then the point ID when it differs | the point's portable ID, with copy and *Go to Point* |
| Header summary | stage, `N kept · K out · P pinned`; at the track stage error, track length, max pair angle, depth z and cond from the track's own position | the point's colour swatch, `xyzw` with *Copy coordinates*, error, track length, max pair angle, depth z, cond |
| Under the header | the stage's headline | how to change the track, or the item on the bench from this point |
| Toolbar | evaluation state; *Fit*, *Stage*, *Split*, *Duplicate*, *Commit*, *Discard*, *Save Patch...*, *Load Patch...*; *Lock*, *Rename* | evaluation state; *Save Patch...*, *Load Patch...* |
| Threshold boxes | the item's bars; a release applies them as one version | the session's read-only bars; they judge the readings and the *Verdict* column and change nothing |
| Verdict column | *Keep*: switch and pin, tinted by what the bars propose | *Verdict*: `in` or `out`, with how many bars an `out` row fails, in a cell tinted green or red, the verdict the bars give the row |
| Heading pin | on the *Keep* heading | absent |
| Row click | select image, reveal, pick into the split selection; a Ctrl-click, Shift-click or Ctrl+Shift-click changes the selection as G12 says, along the rows as drawn | select image, reveal; a Ctrl-click on the selected image's row clears the image (G1) |
| Row double-click | camera view toward the observation | same, except that a Ctrl double-click is two Ctrl-clicks and enters no camera view (G1) |
| Row context menu | searches, *Accept walk*, unpin | absent |
| *Heights* column | the cells the track's last *Masked Plane Normal* read (§ "The masked-plane cells") | absent: the cells are kept for a bench track |
| *From* column | provenance | absent: every row came from the point |

**The viewed track** is core's `create_track` applied to the selected point in
the version at the cursor, held in `AppState` rather than on the bench
([`bench.md`](bench.md) § "The viewed track"). It is built as a put builds a
bench track, labelled with the point's portable ID, so its rows arrive `in` and
pinned and the score against the bitmap (`blur_matched_zncc`) is read back from the point's stored
confidence column, and the live evaluation keeps it evaluated as it keeps a
bench track, so every number in the table means the same thing in both modes.
It is never written anywhere: it is in no version, the Scene tree does not list
it, the bench layers do not draw it, and no step accepts it. Ticking *Edit* over
it puts the same point on the bench, and the bench track starts from what the
panel was showing. The panel is handed `&AppState` and cannot build it, so the
dock asks for it before drawing the panel (`AppState::refresh_viewed_track`).

**What Viewed mode reads.** Everything about the point, including its position,
colour and error, its whole track, each observation's keypoint, its patch frame
and stored bitmap, and its triangulation diagnostics, is read through the
version's overlay accessor rather than off the base, so a point an edit modified
shows the track it holds now.

**A cluster and a track are the same body at two stages** in Edited mode: the
header's headline, the table's cells and the row menu follow the stage, and
there is no separate cluster layout. What differs is outside the panel: a
cluster has no geometry, so the 3D viewer's bench layer draws nothing for it and
Image Detail draws its parallelograms rather than an outline, and no ghost
outline in the images it has no sighting in. A cluster has no committed point
behind it and so no Viewed mode, and the way back to a cluster after Edit has
been cleared is its chip in the recent items strip, a tick of *Edit* while no
point is selected, or its row under *Bench Clusters*. A gesture in Edited mode that
names no item means the focused item, and the panel shows the focused item and
nothing else on the bench: the bench as a list is the Scene tree's.

**Almost no state lives in the body.** The bench is the node's, at its cursor,
and the viewed track and its bars are `AppState`'s, so a step taken anywhere, in
this panel, in the Scene tree or by an undo, shows here on the next frame. What
the body owns is about looking rather than about the track: where the boxes
stand during a drag, whether *Lock*, *Colour Correction* and *View Direction* are
ticked, whether the picture of the view-direction term is open, the tiles and
crops it has rendered, the header's summary, the track's view-direction term as
last read, and the bars' judgement of each row.

#### The header

In **Viewed mode** the header is a compact bar of the point's summary:

```
[RGB] pt3d_a1b2c3d4_12345 [copy][->] | xyzw: (1.234, -0.567, 2.891, 1) [copy] | error: 0.42px | track: 7 obs | max pair angle: 12.3° | depth z: 41.0 | cond: 12
```

| Field | Description |
|-------|-------------|
| Colour | A swatch of the point's RGB. |
| Infinity mark | ∞, left of the ID, for a point at infinity (`w` is `0`); absent otherwise. Its hover text says the point is a direction and its numbers a unit bearing. |
| Point ID | The copyable `pt3d_{hash}_{index}` ID, in monospace, with *Copy Point ID* and the *Go to Point* arrow beside it. |
| Position | `xyzw`, with *Copy coordinates*; *at infinity* follows the track length when `w` is `0`. |
| Error | The point's stored RMS reprojection error in pixels. |
| Track length | The number of observing images. |
| Max pair angle | The largest angle between any pair of observation rays, the main indicator of triangulation quality; shown when greater than zero. |
| Depth z | The inverse-depth z-score `depth / σ_depth`, a scale-free observability diagnostic that stays correct near infinity; shown when finite. |
| Cond | The condition number of the triangulation's normal matrix; shown when finite. |

In **Edited mode** the header is the focused item's label, its stage as a word,
and `N kept · K out · P pinned`. When the point the track was read from is
still in the version at the cursor, its portable Point ID follows the label with
the same two icon buttons, copy it and open *Go to Point*, so an ID copied here
is one that dialog takes back. A track put on from a point is labelled with
that ID until it is renamed, and the ID is then printed once, as the label. A
track whose point is gone says `from point N`, the index it had, and a track
with no origin says `new`. At the track stage the same summary follows, from the
error on, read from the track's own position and its `in` observations, so the
header reads the same either way: the error is the root mean square of the kept
rows' measured reprojection errors, `error: -` before a reading has measured
one, since a bench track carries no stored error; the track length counts the
kept rows; and the angle and the two diagnostics are computed from the rays of
the kept rows' cameras to the position, and left out where the track has no
position yet. A cluster has no position and shows none of them.

The toolbar is below this header, and an evaluation changes the counts and the
readings, so in Edited mode each keeps a fixed width: the counts and the track
length that of the track's row count in every number, the error that of
`000.00px`, the angle that of `000.0°`, `depth z` that of `00000.0` and `cond`
that of `00000`. A short value is therefore followed by a gap, and on a finite
track a diagnostic that is not defined leaves its place empty. A value longer
than its place takes the width it needs. The Viewed header's readings are the
point's own, which no evaluation changes, and take only the width they need.

The metrics are [metrics.rs](../../crates/sfm-explorer/src/metrics.rs), at the
crate root, because the Image Detail overlay and `get_point` read the same numbers.
The summary is computed once per key and cached on the body, since the
diagnostics triangulate: for the viewed track per point and document serial,
for a bench track per track `Arc` and version.

**The Point ID** uniquely references the point across `.sfmr` files and
sessions, which a raw index cannot. It uses only `[a-zA-Z0-9_]`, so it selects
with one double-click in a terminal or a browser. It is minted over the node's
version graph by the rule **disk state first, earliest otherwise**: the hash is
the content the point sits in on disk when its identity reaches that version,
and the oldest content its identity reaches otherwise ([goto-point.md](goto-point.md)
§ "The ID forms and the version graph"), so in the ordinary case the ID copied
out of this header is one a reader of the file on disk resolves as it stands.
The body mints it through `crate::scene::point_id` **every frame**: an edit, an
undo or a save can change which content the ID names without the selection
moving. The format is the
[sfmr file format spec's](../formats/sfmr-file-format.md#point-id-portable-3d-point-references).
The copy button and the Go to Point arrow sit together because they are the two
halves of one round trip: copy an ID out of this header, paste it back here, in a
later session, or after `sfm xform` produced a new file.

**Under the Viewed header one line says how to change the track**: *"Tick Edit
to work on this track."* When an item on the bench came from this point (an item
whose origin, followed to the cursor, is this point; `AppState::bench_item_from_point`),
the line names it instead: *"On the bench as pt3d_a1b2c3d4_1207. Tick Edit to
open it."* The two can differ, and this is the only place a person looking at a
point learns that a changed copy of it is waiting.

**Under the Edited header is the stage's own headline**: at the cluster stage
the reference observation and whether a template has been cut, and at the track
stage the coordinate with the last triangulation's condition number, or the
sentence saying nothing has triangulated it yet. A track at infinity shows its
bearing without the condition number: that number measures the finite
triangulation, whose failure is what put the track on a bearing, so beside the
bearing it would read as a fit that failed its bar.

**The word in front of the coordinate says which coordinate it is.** A track at
infinity carries a unit direction where a finite one carries a place
([`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "Finite
points and bearings"), and the same three numbers under the wrong rule read as a
point a metre from the world origin. So the line is `Bearing (x, y, z), at
infinity` for a bearing and `Position (x, y, z)` otherwise, *at infinity* being
the Viewed header's word for the same thing. It comes from the track's own
`at_infinity` and not from its patch's `w`, so a point put on the bench from a
reconstruction with no patch frames reads as the bearing it is. A fit that
crosses the boundary changes the headline's first word, which is how a person
sees that it crossed. The same flag puts **an infinity mark** (∞, U+221E, which
egui's bundled fonts draw) left of the label, as the Viewed header puts one left
of its Point ID (`track_view::infinity_mark`), so the header's first glyph says
a direction before any number is read.

**The track's own patch stands at the left, under the header** and the line of
the view-direction term (§ "The picture of the view-direction term"), 64 points
square (`STORED_PATCH_SIZE`) with nearest filtering and no label, since the
picture says what it is, with the *Colour Correction* box under it (§
"Colour Correction") and the *View Direction* box under that (§ "View
Direction"). The line under the header, the toolbar and the
two geometry search boxes stand to its right, and the table's separator runs directly
under it. At the track stage it is the patch bitmap
(`TrackPayload::bitmap`): for the viewed track that is the point's stored patch,
and for a bench track the bitmap a commit writes as the point's stored patch,
so a *Fit* that re-renders the track's bitmap changes it and a person sees what the commit
would store before committing. At the cluster stage it is the template every
member registers onto, once an evaluation has cut one. With neither -- a point
that stores no patch, a track with no bitmap rendered yet, or a cluster with no template --
the slot is an empty frame of the same size, so the controls beside it do not
move when a step fills it. Its hover text (`track_patch_hover`) says which it
is, or what would fill it; for a track-stage bitmap, that it is the render of
the reference observation, the row the *Reference* column marks, or, where an
older file stores none, a mean of the views. Two bitmaps a bench track can hold are not
that (`patch::BitmapKind`):

- **A bitmap for judging** (`TrackPayload::bitmap_for_judging`), which the
  live evaluation renders where the `in` rows give no patch (fewer than two
  carry a keypoint, or the rule finds none of them eligible), is
  drawn at a third of its brightness, in the slot and in the track's chip in
  the recent items strip alike (`patch::track_patch_image`). Its hover says it
  is not the track's patch: it was rendered from the rows with a keypoint, `in`
  or `out`, only for the bars to score the rows against, no row is its
  reference, a commit does not write it, and the first evaluation whose `in`
  rows give a patch renders the patch.
- **A patch an unpin left pending its render** (`EditableTrack::bitmap_pending`)
  is drawn as it is, and its hover says it is kept only until the next render
  replaces it, that no row is scored against it meanwhile, and that a commit
  before that render writes it.

The bitmap is converted by `stored_patch_image`, in
[patch_pictures.rs](../../crates/sfm-explorer/src/patch_pictures.rs), which the
Track Table's *Patch* column draws its pictures with too
([track-table.md](track-table.md) § "The Patch column"): one channel repeated
across RGB, three as RGB, and with two or four channels the last is the alpha.
A texel whose alpha is `0` carries no colour, whatever its colour bytes hold
([formats/sfmr-file-format.md § `points3d/patch_bitmaps_y_x_rgba`](../formats/sfmr-file-format.md#points3dpatch_bitmaps_y_x_rgbanrr4uint8zst-optional)),
and is drawn transparent, so the panel shows through it as it does through a
crop's texels off the photograph; every other texel is drawn opaque. An
all-zero bitmap, which is how a point with no stored patch is written, is not
drawn. The viewed point's hover text over it is the one the
Track Table's *Patch* cell shows (`patch_pictures::STORED_PATCH_HOVER`). The
upload is kept against the track's `Arc` and dropped with the tiles.

#### The patch surface

On a node that holds patch surfaces
([`../formats/sfmr-file-format.md`](../formats/sfmr-file-format.md#patch-surface-optional-version-18)),
a track-stage track carries the rows a commit writes for its point: the
height field and its status, and the visibility bits of each image. The panel
draws them in both modes, in two places: the **height field** in the header,
beside the track's own patch, and each view's **visibility bits** over that
row's tile. On a node with no patch surfaces, at the cluster stage, and for a
track that carries no surface, neither is drawn and the header is as above.

**The rows drawn are the ones a commit would write**: the track's rows carried
into its patch frame as it now stands (`TrackPayload::patch_surface_in_frame`,
[`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "The
patch surface"), and only where the node holds patch surfaces at their
resolution (`patch_surface::shown_surface`). These are the rows
`get_bench_track`'s `stage_data.patch_surface` describes. The track keeps its
rows in the frame they were measured in, and a step that moves the patch
moves where they lie on it, so a picture of the rows in that frame would not
be what *Commit* writes. The panel already shows the bitmap a commit writes in
the patch slot, and the surface follows the same rule. For the viewed track
the carried rows are the point's stored rows, since its frame is the point's.

**The height field** is a slot of the patch slot's size, 64 points square, to
the right of it. Each included texel is coloured by its height on a diverging
ramp (`colormap::DIVERGING_COLORMAP`): pale grey at `0`, the flat patch square,
running to red above it and to blue below it, along the patch's normal. The
ramp is scaled symmetrically to the largest height of the included texels, so
the deepest colour is the tallest bump on this patch, and a surface whose
included texels are all at `0` is pale grey throughout. An **excluded texel**
is hatched: grey diagonal stripes with the panel showing between them, the
same hatch the tiles use. The picture is built at a whole number of pixels per
texel, at least 64 across (`patch_surface::picture_scale`), so the stripes
have room. Under the slot are a thin strip of the ramp, blue to red, and the
scale its ends stand for in half-extents, `±0.97`, in the panel's ordinary
text. The slot's hover says what the picture is, the scale in half-extents (a
half-extent is half the patch's side), that hatched texels are not part of the
patch, and how many of the `R × R` texels are.

An **unmeasured** surface, the flat square of its frame, draws the slot as an
empty frame with the word `unmeasured` in it, and its hover says that every
view counts as seeing all of the patch and that *Masked Plane Normal* measures
it. It has no visibility bits to draw, so it has no *Visibility* box.

**The *Visibility* box**, under the scale and only for a measured surface,
draws each view's visibility bits over its row's tile, and is ticked when the
viewer starts. The tile is the patch's square seen from that view, so the
texels line up with the tile's: an included texel the view does not see is
tinted cyan at about half opacity (`patch_surface::UNSEEN_TINT`), an excluded
texel is hatched in black stripes, and a texel the view sees is left clear. An
image the track holds no bits for, such as one a search added, takes the
default row and sees every included texel. Cyan reads over the warm, green and
grey of most photographs and over the black where a tile runs off its
photograph, which a darkening would not, and nothing else in the panel is
cyan: the outlines are magenta and purple-grey, the projection ring amber, the
bars green and red, and the ramp's blue is dark. It is ticked by default
because the bits are what a person looks at a measured surface for, and the
tint leaves the photograph readable under it. Like *Lock*, the box is a tool
setting of the body: kept for the session, not in a version, not saved with
the layout and not on the wire. The tile's hover view ends with a line saying
how many of the patch's included texels the view sees.

The height picture and the carried rows are built once per track `Arc` and
dropped with the tiles, and each row's overlay is built the first time its row
draws with the box ticked and dropped with them too.

**The tiles follow the surface, as the readings do.** For a measured surface
the bench's evaluation reads each row on its view of the surface, over the
texels it sees, and renders the bitmap through the surface from the reference
([`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "The
patch surface"). So the patch slot shows the bitmap a commit writes, with no
colour at the texels the reference does not see or that are excluded, and
the *ZNCC*, *Self-similarity* and *Reference* columns are read on the rows'
views of the surface. A row's coverage, which the *Reference* column's
`partial` term and floor read, is then the share of its tile's samples at
included texels that carry data: an excluded texel counts against no row,
and an included texel the row's image does not see, or sees off its
photograph, counts against it. Each row's tile is drawn through the same surface: the
panel asks core's `RenderSurface::of_track` which surface the track's tiles
follow, at the node's patch resolution `R` (`crate::bench::patch_resolution`),
the rule and the resolution the evaluation renders the rows by, so a row's
tile follows the surface exactly where its readings do. It is built once per
track `Arc` and dropped with the tiles (`TrackBody::render_surface`). The tile
is still drawn at its display resolution of 64 texels, not at `R`: each of its
texels is the photograph where its place on the surface projects
(`WarpMap::from_patch_surface`), which between texel centres reads the
surface's height as the format defines it there, interpolated between the
neighbouring included texels (`PatchSurfaceHeights::height_at`), and a texel
the view does not show of the surface, under an excluded texel or one whose
visibility bit is `0`, has no colour and is transparent
(`BitmapSurface::shows_sample`, the texel nearest it deciding, as in core's
`render_observation_tile`). So the tile is core's render of the row at 64
texels, sample for sample, but for a sample off the photograph, which is
black and opaque as on a flat tile, and the *Visibility* overlay's tint and hatch lie
over exactly the texels the tile leaves without colour. A track whose surface
is unmeasured in its frame, one that carries none, a node with no patch
surfaces or one that holds them at another resolution than `R` draw the flat
square's tile, `WarpMap::from_patch`, opaque throughout, as the tile of a
track with no surface. A view of a measured surface whose render is the flat
render (a field included everywhere at height `0` that the view sees whole)
draws the same picture, but its tile still follows the measured surface, as
its readings do, so its hover view says the box shows the patch surface.

#### Colour Correction

A reconstruction holds a colour model, one colour record per photograph
([`../core/reconstruction/colour-model.md`](../core/reconstruction/colour-model.md)),
and the **Colour Correction** box draws each row's tile through it, in the
colours of the track's reference photograph, so a person can judge a
calibration by eye: where the model is right, every tile of the point looks
like the track's own patch in brightness and colour, however differently its
photograph was exposed. Track View reads every row against the reference, so
the rows are drawn in its colours rather than in the common colour space,
where they would agree with each other but not with the patch beside them
unless the reference photograph sat at the mean exposure. The box stands
under the track's own patch, in both modes, as the *Visibility* box stands
under the patch surface beside it. It is clear when the viewer starts. Its
hover text, in its own words rather than these, says what it draws and what
it is for, that the reference's own row is drawn as rendered, that a value
brighter than white is drawn white, that a row whose image is not calibrated
keeps its tile as rendered and is marked, and that only the drawing changes:
every reading, bar and verdict is taken on the tiles as rendered, and the
track's own patch is drawn as stored.

**It changes what is drawn and nothing else.** Every reading, bar, verdict,
score and cell of the table is taken on the tiles as rendered, as the colour
model is applied by no reading at this stage
([`../drafts/image-photometric-model.md`](../drafts/image-photometric-model.md)),
and toggling the box pushes no version and writes no Action Log row. It is a
control (G10 of [`interaction-rules.md`](interaction-rules.md)) and a tool
setting of the body for the reason *Lock* is: kept for the session, not in a
version, not saved with the layout, and, like *Visibility*, not on the wire;
an agent reads it from `get_widgets`, where it is the check box named
`Colour Correction`, and ticks it with `click`, and a `screenshot` of the
panel shows the tiles it draws. It is not a selection target, and a tile it
draws takes the clicks and hovers the tile as rendered takes.

**The reference** is the track's reference observation as the *Reference*
column marks it (§ "The observation table"): the row the track's patch
bitmap is rendered from (`crate::bench::reference_in_use`), in both modes.
For the viewed point that is the row the point's bitmap is the render of,
and for a bench track the reference in use, which *Set as reference*, an
unpin that hands the reference on, or an evaluation that renders from the
rule's pick can change. *Set as reference* drops the track's patch until the
evaluation after it renders the patch from the new row, so from that step
until the render lands the track has no reference and the box is greyed,
with the header saying there is no patch yet. While an unpin leaves the
patch pending its render, the
reference is still the row the pending patch was rendered from, which is the
picture in the header. A track whose bitmap is the render of no row, or that
has no bitmap, has no reference, and the box is greyed for it (below).

**What it draws.** With the box ticked, each track-stage row of an image the
colour model holds as calibrated, other than the reference's own row, draws
two pictures in the reference photograph's colours: its tile in the *Patch*
column, and that tile's hover view. Each is the picture the box clear draws,
taken into the common colour space through the colour record of the row's
photograph and out of it through the reference photograph's. Per texel `k`,
on its three channels together, with `S_rgb` the stored colour the box clear
draws,

```text
stored = from_common_linear_ref(to_common_linear_row(S_rgb, p_k), q_k)
level  = clamp(round(stored), 0, 255)            per channel
```

where `to_common_linear_row` is the row's photograph's record
(`PhotographColourRecord::to_common_linear`, through
`ColourModel::photograph_record` at its camera's width and height): the
sRGB decode, divided by the photograph's gain at `p_k` and by the response
of the row's camera at the texel's brightest stored value. `p_k` is the
photograph position the row's warp read the texel at
(`view_tile_sample_positions` of the same patch frame, surface, keypoint and
resolution). `from_common_linear_ref` is the reference photograph's record
(`PhotographColourRecord::from_common_linear`), its inverse: the colour
times the reference photograph's gain at `q_k`, encoded through the response
of the **reference photograph's camera**, not clamped. `q_k` is the position
the reference view reads the same texel at: `view_tile_sample_positions` of
the same patch frame and resolution in the reference view, through the
reference's own view of the surface and anchored on the reference's
keypoint, so the texel of the reference's own tile with the same index. A
texel the reference view cannot place, as one it does not see of a measured
patch surface, or that it reads off its photograph, takes the reference's
record at the reference's keypoint instead. So the vignetting of both
photographs is applied at each texel's own place on each, and each camera's
response at the values of its own photograph. The first step is core's
`tile_in_common_colour`; the second is the viewer's, through core's
`from_common_linear`
([`tile::corrected_image`](../../crates/sfm-explorer/src/track_view/body/tile.rs),
`tile::in_reference_colour`). The positions the reference view reads at are
geometry alone, so no photograph of the reference is decoded for them.

**Why out through the reference camera's response.** The row is drawn as the
reference photograph would have stored that surface, light for light, which
is what makes it match the track's patch, the reference's own render. With
one camera the row's camera and the reference's are the same, and a row
whose photograph's gain and the reference photograph's are both zero at
the texel's two places (image records of zero and no vignetting) is drawn
byte for byte as rendered whatever that camera's response, since the decode
and the encode through one curve cancel. With two cameras whose responses
differ, such a row is not drawn as rendered: its values are read through
its own camera's curve and stored again through the reference camera's,
which differ in the highlights, so the row shows how the reference camera
would have stored the light the row's camera recorded. That is the picture
to compare with the patch; drawing each row through its own camera's
response would keep that difference out of the comparison.

The hover view maps its picture around the tile at that picture's own
positions in the row's view and at the positions the reference view reads the
same widened patch frame at, anchored on the reference's keypoint, and the
tile in its middle at the tile's, so its middle is the mapped tile texel for
texel and the picture around it is as exact as the tile
(`tile::corrected_context`). The surround is the patch's plane continued, a
picture with no counterpart in the reference's tile, so a texel of it that the
reference view reads off its photograph, which is commoner there than in the
tile, takes the reference's gain at its keypoint, which differs from the gain
it would have had by the reference photograph's vignetting between the two
places. A texel without colour, one the view does not show of a measured patch
surface, stays transparent, and a texel off the row's photograph stays black.
A value the correction lifts past white is drawn white, and nothing marks a
tile that was clamped: no picture of the panel marks a display clamp, and the
hover text says it happens.

**The reference's own row is drawn as rendered**, its tile and its hover view:
its photograph is the reference photograph, so its record taken in and taken
out again is the identity, and the row draws the very picture the track's
patch was rendered from.

**What it does not draw through the model**, and why:

- **The crop.** It is the photograph as it is around the patch's outline, the
  pixels Image Detail draws, and Image Detail draws no photograph through the
  model.
- **The *ZNCC* cell's hover**, which shows the stored bitmap, the bitmap as
  blurred and the row's tile as rendered: they are the pictures the score
  was read on.
- **The track's own patch**, in the header and in its chip in the recent items
  strip, is drawn as stored. It is the render of the reference observation,
  in the reference photograph's colours already, so it is what the corrected
  rows are drawn to match.

**A row of an image that is not calibrated** has no colour record (it is
treated as having no colour information,
[`../drafts/image-photometric-model.md`](../drafts/image-photometric-model.md#images-that-are-not-calibrated)),
so its tile and the tile's hover view are drawn as rendered, and the tile
carries the mark `not calibrated` in its top-left corner: amber words on a dark
backing, as the Image Browser draws its `no pose` mark on a thumbnail
([`multi-panel-image-browser.md`](multi-panel-image-browser.md)), in the small
text style and wrapped to the tile's width, on two lines. The rows the box
did not change are the marked ones and the reference's. The tile's hover view
ends with a line saying which: `Colour: in the reference photograph's
colours, through this photograph's colour record and the reference's, so
that where the colour model is right it matches the track's patch`;
`Colour: as rendered, since this is the reference photograph, the one the
track's patch is rendered from and the other rows are drawn in the colours
of`; or `Colour: as rendered, since this image is not calibrated in the
colour model and has no colour record to draw it through`.

**The box is greyed where it has nothing to draw**, with its hover text
saying why, and keeps its tick while greyed, as *Lock* is at the cluster
stage. A box that drew every row as rendered while ticked would do nothing,
and the toolbar's entries are greyed with their reason in the same way,
rather than drawn enabled and doing nothing. Where several reasons hold, the
hover text gives the first of these:

- **At the cluster stage**, whose tiles are the grid the refinement kernel
  samples rather than renders of the patch, so they have no warp to read the
  positions from: *"At the cluster stage a row's tile is the grid the
  refinement kernel samples, not the patch rendered from its photograph, so
  it is drawn as read. Move the track to the track stage to see its tiles in
  the reference photograph's colours."*
- **Where no image is calibrated**, as in a file with the identity model or
  after *Drop Colour Model*: *"No image of this reconstruction is calibrated
  in its colour model, so every tile would be drawn as rendered. To
  calibrate it, choose Calibrate Colour Model... in the reconstruction's
  context menu in the Scene tree."*
- **Where the track has no reference**, a bitmap that is the render of no row
  or no bitmap: *"The track's patch is not the render of one row: it has none
  yet, or it is a mean of the views an older file stores, or a bitmap for
  judging. So there is no reference photograph to draw the rows in the
  colours of."*
- **Where the reference's image is not calibrated**, which has no colour
  record, as no image that is not calibrated has, so there are no reference
  colours to take the rows into: *"The image of the reference row, the row
  the track's patch is rendered from, is not calibrated in the colour model,
  so it has no colour record and there are no reference colours to draw the
  rows in."* The other rows are not drawn in the common colour space instead,
  since that is not what the box draws, and they would not match the patch.

**The mapped pictures are cached beside the tiles.** Each row's mapped tile
and its hover view are rendered the first time they are asked for and kept by
observation index (`TrackBody::corrected_tiles`, `corrected_contexts`), apart
from the tiles as rendered, so clearing the box draws the kept tiles as
rendered and ticking it again draws the kept mapped ones without mapping
again. The reference's row keeps none, since it draws its tile as rendered.
They are dropped with the tiles, when the track's `Arc` or label changes, and
also whenever the colour model the node holds at its cursor, or the track's
reference, is not the one they were mapped through. The body holds that
model itself (`corrected_for`, a copy of its one record per image and one
vignetting curve and one response per camera, with the reference's
observation index), not an address or the version it came from, as the tiles' key holds the track's `Arc`, and
records it when it keeps the first mapped picture after holding none. It
compares that model and reference with the node's and the track's on every
frame it holds a mapped picture, whether the box is ticked or not, before
anything is drawn (`recolour_if_stale`): a click ticks the box partway
through its frame, after that point, and the rows below the box draw on that
same frame from what is kept. So a calibration, a drop, an undo, a redo or a
change of reference draws the node's model in the track's reference's colours
on the frame it lands or on the frame that ticks the box after it, with no
frame of the old one, even where the step keeps the bench track's `Arc`, and
an edit that leaves the model and the reference as they were keeps the mapped
pictures. With no mapped picture kept there is nothing to compare; with some
kept, the comparison is of one record per image and one curve and one
response per camera, which is linear in the image count, and of one index: measured in a release
build at about 0.3 ms per frame for a model of 100,000 images. The mapping is
done where the tile is rendered, on the GUI thread from photograph tiles
decoded off it (§ "The observation table"), and is
per-texel arithmetic on the rendered picture: a position per texel from the
row's warp and one from the reference view's, and a decode, two gains per
channel and an encode per texel, the decode through the row's camera's
response and the encode through the reference's.
Measured in the test build on the demo scene, with its camera given
`dino_dog_toy`'s response (a coefficient of −1.765 up to stored level
236), it adds about 1.7 ms to a tile's 0.9 ms render at 64 texels a side,
and about 14 ms to its hover view's 2.4 ms at 192, once per row, model and
reference; with the identity response, about 1.3 ms and 11 ms (measured on
2026-12-16).

#### View Direction

A point can have a **view-direction term**, three coefficients `b` that say how
the brightness of its patch changes with the direction it is seen from: `b · d`
stops from the unit direction `d`, along the patch's `u`, `v` and normal
([`../core/reconstruction/colour-model.md`](../core/reconstruction/colour-model.md#the-view-direction-terms)).
*Colour Correction* does not apply it, so a shiny patch's tiles still differ in
brightness with that box ticked. The **View Direction** box, under it, applies
the term as well: it brings each tile from the brightness the term predicts from
the row's direction to the one it predicts from the reference's, so where the
model is right for the point every tile matches the track's patch.

**What it draws.** Each picture *Colour Correction* draws in the reference
photograph's colours, a row's tile and that tile's hover view, has its light
multiplied by

```text
2^(b · (d_ref − d_j))
```

with `d_j` the row's direction and `d_ref` the reference row's. The gain is
applied where the two steps of § "Colour Correction" meet: to the linear light
in the common colour space, after the row's photograph's record is applied and
before the reference photograph's is taken out again, so a value brighter than
white is held and drawn white as it is there (`tile::Correction::light_gain`,
`TermView::tile_gain`). It is not held within the range of the term over the
views, as the 3D view's box holds it
([`patch-rendering.md`](patch-rendering.md#view-direction)), since every
direction it is evaluated at is one a photograph was taken from. The reference's
own row, whose gain is 1, and a row of an image that is not calibrated are drawn
as *Colour Correction* draws them. The hover view's line on the colour ends, for
a row it changes, `and at the brightness the point's view-direction term predicts
from the reference's direction, so that where the colour model is right it
matches the track's patch`. A *Heights* cell draws no photograph, so neither
*Colour Correction* nor *View Direction* changes its marks, whose colours are
heights and not light. Its hover view is the tile's (§ "The masked-plane cells"),
so the photograph under the marks there is drawn as the tile is.

**The term and the directions** are those of the picture below: the term a
commit of the track would write, and for each row the direction from its patch,
slid onto the row's keypoint, to the camera.

**It changes what is drawn and nothing else**, and is a control and a tool
setting exactly as *Colour Correction* is: clear when the viewer starts, kept for
the session, in no version, and the check box named `View Direction` in
`get_widgets`, which `click` ticks.

**The box is live while *Colour Correction* is ticked and in effect and the
track has a term**, and is greyed otherwise, keeping its tick. Its hover text
then says which is missing: that it changes only the tiles *Colour Correction*
draws, or that the track has no term, whose reason the line under the header
gives.

**Both pictures of a row are kept**, with the term and without it, beside the
tiles as rendered (`TrackBody::corrected_tiles`, keyed by the observation and
whether the term was applied), since a click ticks the box partway through its
frame and the rows below it draw on that same frame. They are dropped as
§ "Colour Correction" says, and also when the term is not the one they were
mapped through, which `corrected_for` holds with the model and the reference.

#### The picture of the view-direction term

Under the header, above the track's patch and the toolbar, one line states the
view-direction term of the track drawn, at the track stage and in both modes:

```
▶ View direction: 0.41 stops, 0.28 over the views
```

The first number is the term's size and the second its range over the views,
core's two numbers for a term, which the Track Table's *Dir. term* and *Dir.
range* columns show. Without a view of a calibrated image there is no range, and
the line states the size alone. It is one line whatever the panel's width: a
longer one is cut short with an ellipsis, and its hover text is the whole.

**A click on the line opens the picture**, and another closes it. It is closed
when the viewer starts, and stays as it was left for the session, across tracks
and modes.

**A track with no term** has the line `View direction: no term`, followed by the
first of these that holds, where what the version stores says so:

| The line goes on | When |
|---|---|
| `, a point at infinity` | the track is a direction, which every view shares |
| `, no patch normal` | the track has no patch frame |
| `, no calibrated image` | the colour model holds no image as calibrated |
| `, a track that is not a point yet` | the track has no origin that is a live point, so a commit writes a new point |
| `, a commit of the edited track drops it` | the track's point has a term and a commit of the track as it stands leaves none |
| `, a constraint holds the point` | the point is held or ranged, and a calibration fits no term to one |
| `, the stored point is at infinity` | the edited track is finite, as after a *Fit* that brought it in, and the point it was read from is not |
| `, the stored point has no patch normal` | the edited track has a patch frame, and the point it was read from has none |
| `, 3 views of calibrated images, where a calibration asks 4` | the `in` views of calibrated images are fewer than the number the calibration record states |

The picture still opens, with the marks on a disc of no shade, but for a point
at infinity and a track with no patch frame, which have no directions to mark:
their line is plain text and opens nothing. A cluster has no patch and no line.

**While a track is edited the term is the one a commit would write**
(`bench::committed_view_direction_term`,
[`../core/bench/editable-track.md`](../core/bench/editable-track.md#the-commit)):
the stored coefficients carried into the patch frame as it stands, and none after
a change that drops it, such as a change of the patch's size or taking another
point's sighting. The directions are of the track's patch and keypoints as they
stand too. For the viewed track, which nothing changes, it is the stored term.

**The picture** is 160 points square, with its scale beside it. It is a disc: the
hemisphere of directions in front of the patch, seen along its normal. Each of
the scale's three texts is on one line at every width of the panel: where the
panel has no room for them beside the picture, the whole scale is below it, and
is then no wider than the picture.

- **Position.** The centre is the patch's normal, and the distance from it is the
  viewing angle, linearly, with rings at 30° and 60° and the rim at 90°. `+u`
  points right and `+v` up, as in the track's patch picture and its tiles, so a
  photograph taken from the right of the patch is marked on the right. A small
  pair of axes in the corner names the two.
- **Shade.** The colour at a direction `d` is `b · d` less its mean over the
  track's `in` views of calibrated images, in stops
  (`view_direction_term_mean_stops`; the mean is 0 with no such view): the
  predicted change from what the views show on average. It is on the ramp the
  patch surface's heights are drawn on (`colormap::DIVERGING_COLORMAP`), blue
  where the patch is predicted darker, pale grey at the mean and red where it is
  brighter. With no such view the pale grey is the term's own zero: the scale
  and a mark's hover text say so, and the picture's hover text says that the
  track has no view of a calibrated image. The ramp's ends are equal and opposite,
  at the largest magnitude the shade takes anywhere on the disc, so the whole
  ramp is used and nothing is clamped; the scale prints both and the zero.
- **Strength.** The shade is opaque within the convex hull of the marks of the
  `in` views of calibrated images, as they are placed on the disc, and at 35%
  over the panel's background outside it, since the model says nothing of
  directions the point was not photographed from. Fewer than three such marks, or
  marks on one line, enclose nothing, and the whole disc is then faint.
- **Marks.** One per observation, at its direction `d_j`: from the centre of the
  patch slid onto the view's keypoint, the direction a calibration fits the term
  by (`view_direction_in_patch_frame`), to the camera. A mark is a
  circle with a dark edge, and a view from behind the patch a triangle on the
  rim, pointing outward. Either is empty, a yellow line, for an image that is not
  calibrated. An observation whose image has no pose has no mark. Where two marks
  overlap, the later row's is on top and takes the pointer. In Edited
  mode a row that is not `in` keeps its mark, drawn fainter: it is not in the
  mean, the range or the hull.
- **Fill.** A mark is filled in the disc's ramp by what its view shows: the
  term's value from its direction plus the level of its colour residual (the
  *Colour* column of § "The observation table"), less the same mean the shade
  subtracts. So a mark the colour of the disc around it agrees with the
  prediction and one that stands out does not. The scale stays the disc's: a
  mark past either end has the colour of that end, and its hover text the
  number. A mark is yellow, a colour the ramp does not have, where there is
  nothing to fill it by: its view has no residual or has not been read yet, or
  the track has no term and the disc no shade to compare it with. While an
  evaluation of the track's current inputs is on its way every mark of a
  calibrated image is yellow too, and its hover text and its name say that the
  residual is being evaluated: the residuals the rows carry are of the inputs
  before the edit, and added to the prediction of the track as it stands they
  would be the brightness of neither. The table greys its previous numbers
  instead, but a fainter mark already means a row that is not `in`. Where the
  evaluation was refused or failed those marks are yellow as well, and neither the
  hover text nor the name says anything of a residual, as the *Colour* cells then
  print `-`. Only the marks of this picture are filled so; those of the *Heights*
  column keep their own colours.
- **Hover.** A mark stands for its view's row. The pointer on it is on the row's
  image (G6), which highlights the row, and its hover text gives the image's
  name, the viewing angle, what the term predicts against the mean of the views
  (or, with no mean, against the term's zero), then the level and the chroma of its
  colour residual with their uncertainties, or why it has none,
  and that the image is not calibrated or the row not in the track where it is
  so. The pointer on a row, or on the image in another panel, enlarges the mark.
- **Click.** A click on a mark is a click on its row, by the same code (G8,
  `table::take_row_clicks`): in Viewed mode G1's click, Ctrl-click and G2's
  double-click, and in Edited mode the click and the Ctrl-click a mark takes
  under G12, with the same double-click. It has no menu of its own.

The disc is drawn once per track and version, into a texture, and the marks on
every frame (`term_picture::TermView`, `DrawnDisc`).

The line, the picture (`View direction picture`) and each mark (`View direction
of image 12 IMG_0012.jpg: 34.2°, +0.12 stops, residual +0.05 ± 0.04`) are named
widgets, so an agent reads the numbers from `get_widgets`, opens the picture and presses a mark with
`click`, and sees it in a `screenshot` of the panel. The picture and the marks
are listed only while it is open, which is how the listing says that it is.

#### The masked-plane cells

*Masked Plane Normal* reads a square three patch widths across in small
overlapping cells, and gives each cell a class, a height off the plane it
fitted and, in each view of the fit, the place that view's photograph shows
the cell at
([`../core/bench/masked-plane-normal.md`](../core/bench/masked-plane-normal.md)
§ "The classes and the mask", § "The cells' positions in the photographs").
The step's Action Log row gives only counts and shares of them. After the step
runs on a bench track, Track View draws the cells in each row's *Heights*
cell, beside the row's *Patch* tile, and in that cell's hover view, so a
person can see which cells the fit took as the surface, where the surface
leaves the plane, and where a view did not match a cell, with the patch
beside them.

**What is kept, and where.** The viewer keeps, per bench track and for the
session, what the track's last *Masked Plane Normal* read: the per-cell state
(the grid, and each cell's class and height) and one row of cell positions per
view of the fit, with the image the row is of and the keypoint that view was
read at (`MaskedPlaneStates`,
[bench/masked_plane_states.rs](../../crates/sfm-explorer/src/bench/masked_plane_states.rs),
beside the state the next press starts from, under § "The toolbar"). It is
kept beside the track and not in it: an `EditableTrack` holds what a commit and
a patch file write of a track, and the cells are written to neither
([`../core/bench/masked-plane-normal.md`](../core/bench/masked-plane-normal.md)
§ "Non-goals"). So they are not part of any version, are not saved, and a
closed or replaced reconstruction's are forgotten. The viewer asks every
*Masked Plane Normal* of a bench track for the positions, from a toolbar
entry, the settings dialog, Surface Tiling Mode or `fit_bench_track_normal`.
They cost nothing that can be measured: on three points of
`seoul_bull_sculpture_ground_truth_v02.sfmr`, the step took 60 to 228 ms
without them and the same to within 3 ms with them, the median of seven runs
of each (measured on 2026-12-27), and they are 8 bytes per cell and view, 3 to
22 KB for those tracks. *Refine All Normals* asks for none.

**The *Heights* column** stands beside *Patch*, between it and *Keep*, in
Edited mode, whether or not the focused track has cells to draw: a column is
drawn by the mode and never by what a track holds, as *From* is, so no column
moves when a step leaves cells or an Undo takes them away. Viewed mode has no
*Heights* column, since the cells are kept for a bench track, and its columns
after *Patch* stand one tile cell (52 points) further left than Edited mode's
(§ "The observation table"). The column is named for what its colours show,
each cell's height off the fitted plane. Its heading orders nothing, as the
other picture columns' do not, and no bar stands under it in the threshold
row. Its hover text says what each mark is, when a row's cell is empty, and
what the cell's hover view adds.

A row's *Heights* cell is a square the size of its tile (48 points) on the
table's faint ground, the empty frame a tile or a crop with nothing to render
draws, with the row's marks over it and no photograph under them: the marks
are packed closely at this size, so the patch under them would show only in
the gaps, and the *Patch* tile beside the cell shows it whole. A row that
draws no cells (the cases under "When a row draws them") keeps the empty frame
and has no hover view. No check box turns the marks off: they cover no
other picture, and the *Patch* tile beside them is drawn without them.
`get_bench_track`'s
`masked_plane_cells` says whether the track has cells to draw and which rows
draw them ([`mcp-server.md`](mcp-server.md)), and a `screenshot` of the panel
shows them.

**When a row draws them.** The cells describe the patch as the step left it and
each view as the step read it, so:

- A row draws cells only in Edited mode, for the focused bench track, and only
  while the track has the patch frame the step left it at, the rule the next
  press's start follows (§ "The toolbar"). Any change that places the patch
  elsewhere, such as *Grown Plane Normal*, *Fit*, or a drag of the outline or
  the normal, ends it. An Undo of the step, or to any version
  where the patch stands elsewhere, draws none, and a Redo back onto a version
  with the step's frame draws them again. A second *Masked Plane Normal*
  replaces them with its own.
- A row draws its cells only while its observation sits at the keypoint its
  view was read at. Moving one sighting and leaving the patch (a dot drag
  with *Lock* cleared, `sight_bench_observation`) takes that row's cells away
  and leaves the other rows'; an Undo of the move brings them back.
- A row of an image the fit has no row of draws nothing: an observation that
  was `out` when the step ran, one added since, and a view the fit left out. A
  row is matched to the fit's row by its image.
- Viewed mode draws none: the cells are kept for a bench track.

**Where a cell is drawn.** Each cell a view matched is drawn at the
photograph position the fit reported for it in that view, read into the row's
hover view as that view's dot and ring are (§ "The observation table"): the
position's ray met with the plane of the picture, or, inside the box of a tile
that follows a measured patch surface, with the surface
(`tile::context_places`). So a mark lies on the part of the photograph the fit
matched the cell to, and not where the pose projects the cell: under a pose
that projects the point off its keypoint the marks stay on the content, and a
cell off the plane is drawn where its content is, displaced from the regular
grid by its parallax. A cell with no match in a view (`[NaN, NaN]`) is not
drawn in that view's row.

Hovering a *Heights* cell that holds marks shows the hover view of the row's
*Patch* tile (§ "The observation table", "Hovering a tile shows it in
context") with the marks over its picture, under the photograph's name
(`TrackBody::tile_hover`). That view is three patch widths across
(`CONTEXT_FACTOR`), which is the
read square at the step's default *Read half extents*, so it shows every cell;
with a wider read square the cells past its edge are clipped. The *Heights*
cell is the patch's own square, as the tile beside it is, the middle third of
that picture, and the marks in it
are the same marks clipped to the cell: mostly the cells of the patch's own
square, with any other cell whose content the photograph shows inside the
square. So a mark in the cell and the texel at the same place in the row's
*Patch* tile are the same part of the photograph. The *Patch* tile and its
hover view draw no cells.

**What a mark says.** The mark's shape is the cell's class, and for the two
classes that have a height its colour is the height
(`masked_plane_cells::RowMarks::paint`):

| Class | Mark |
|---|---|
| `member` | a disc in the height's colour, outlined dark |
| `off` | a square in the height's colour, outlined white |
| `no_height` | a white cross over a dark one |
| `unknown` | a grey ring over a dark one |
| `unseen` | not drawn: the reference's photograph does not hold the cell, so no view matched it |

The height's colour is on the ramp of the header's height field
(`colormap::DIVERGING_COLORMAP`, § "The patch surface"): pale grey on the plane,
red above it, along the patch's normal, and blue below it. The ramp is full
at the largest height, above or below, of the `member` cells
(`MaskedPlaneCells::height_scale`), and a height beyond that is drawn in the
full colour of its side. The member cells are the ones the fit took as on the
plane, so the ramp shows how far the fitted surface stands off the
plane, and an `off` cell, which is further from the plane than the members
beside it, usually shows the full colour of its side. With no member cell
that has a height the scale is `0` and every height is drawn pale grey. The
heights are those of the round the cells were classed in, on that round's
plane, in patch half-extents. A cell of the patch's own square, one whose
centre is within one half-extent of the read square's centre along both axes
(`MaskedPlaneState::cell_centre_half_extents`), is drawn at 0.42 of the
distance between neighbouring cells in radius, and a cell of the rest of the
read square at 0.26, so the patch's cells are the larger marks; the hover
view's box still marks the patch's square as the row's keypoint places it.

The *Heights* cell's hover view adds, under the picture's own bullets, a
bullet that says what each mark is, the
height the colours are full at (`full at ±0.012 half-extents`) and how many of
the fit's cells this view matched, and after it the bullet *Colour
Correction* gives the tile's hover view, where it gives one. No
reading, bar or verdict is taken from
the marks, and nothing is clicked on them: the cell's hover region takes no
click, so a click on a *Heights* cell is the row's.

#### The toolbar

In Edited mode, two rows. The first opens with where the focused item's evaluation stands, and
then acts on the track: *Fit*, *Grown Plane Normal*, *Masked Plane Normal*,
*Normal With Settings...*, the *Stage* toggle (which names the stage it would
move to), *Split off N rows*, *Duplicate*, *Commit*, *Discard*, *Save Patch...*
and *Load Patch...*. The second is the *Lock* box, the *Surface Tiling Mode*
box (§ "Surface Tiling Mode") and *Rename*, which opens a field in place and
commits on Enter. In a narrow panel each row wraps onto further lines, every
button and each box moving to the next line whole and on its own, and every
line keeps one height. Below a panel width of about 270 px, where the longest
button labels no longer fit on a line, those labels wrap inside their buttons.

**The entries do not move when an evaluation lands**, at any panel width. That
happens at any moment after an edit, and an entry that moved then would leave a
click aimed at it to its neighbour. *Evaluated* and *Evaluating…* are drawn in
a slot of one size, the wider state's in the current font; the header's
readings keep their widths (§ "The header"); and the cluster stage's headline
keeps the height of its longest form, *no template cut yet*, when the evaluation
cuts the template. No entry's label or presence depends on the evaluation. A
sentence saying why the track cannot be evaluated, or why the evaluation
failed, takes the width it needs, and a reading too long for its place can
still wrap the header onto another line.

Each track step is enabled, or greyed with a hover text naming what is missing, and
the refusal is the core step's own sentence asked of the very track the button
would act on, so the button and the step cannot disagree. The patch-file
entries are greyed by their own checks, described below. *Commit* asks the core
commit; *Fit*, the two normal entries with *Normal With Settings...*, and the
*Stage* toggle ask `fit_preconditions`, `normal_preconditions` and
`set_stage_preconditions`, the halves of those steps' validation that read no
photograph. A track with no patch therefore greys both with *"this track has no
patch yet; fit it first"* rather than offering buttons whose only act would be
to decode a dozen images and fail. The commit refusal is cached against the
track's `Arc` and the node's version, since asking it builds a point record.
*Fit* followed by *Commit*, with every observation kept, has a
whole-reconstruction form: `Refit All Points` on the Scene Graph's
reconstruction menu ([edits/refit-all-points.md](edits/refit-all-points.md)).
So do *Grown Plane Normal* and *Masked Plane Normal* followed by *Commit*:
`Refine All Normals ▸`, on the same menu
([edits/refine-all-normals.md](edits/refine-all-normals.md)).

In **Viewed mode** the toolbar is the evaluation state and the two
patch-file actions. The viewed track is on no bench, so there is nothing for
*Fit*, *Stage*, *Split*, *Duplicate*, *Commit*, *Discard*, *Lock*, *Surface
Tiling Mode* or *Rename* to act on, and ticking *Edit* is the way to them.

**The patch-file actions are panel actions, with no global shortcut.**
*Save Patch...* writes what the toolbar is on: in Viewed mode the point shown,
through the same `save_point_patch` path and source semantics as the point
menus and File menu; in Edited mode the focused track with its current edits,
through the bench's `save_patch`, without committing it. Both use the one
native save dialog, suggested name, remembered directory
and Action Log reporting described in
[`saving.md`](saving.md#save-patch). The Viewed entry is greyed where the point
menus' entry is (`save_patch_refusal`), and the Edited entry where the shown
item has no patch to save: a cluster, a track with no position or patch
frame, or a reconstruction with no keypoints (`track_patch_refusal`).

*Load Patch...* reads a `.sfmr-patch.json` through the native open dialog
onto the selected reconstruction's bench with
`sfmtool_core::bench::load_patch_on_bench`, then focuses the loaded track.
It is greyed with a reason when there is no reconstruction, a task holds it,
or it identifies observations by `.sift` features (`load_patch_refusal`).
The load adds no point and changes no reconstruction column: the new track
has a source and no origin, so the later *Commit* appends a point rather than
replacing whatever the target holds at the source's index. The load's
warnings -- missing images, moved camera centres, projection disagreement,
a surface or bitmap the target cannot hold -- are kept in the Action Log
row's detail and counted in its text, and the report is the core's
`LoadPatchReport`; a refused or unreadable file is one failed row and no
version. See [`saving.md`](saving.md#load-patch) and
[`bench.md`](bench.md#what-a-step-writes).

**There is no *Evaluate* button, because evaluation is live.** Every change to
an input of the evaluation evaluates the track again on a worker; the viewed
track is evaluated first while *Edit* is clear, and the focused item first while
it is ticked ([`bench.md`](bench.md) § "Live evaluation"). What the panel owes
the person is which state the numbers below are in, in either mode, and the
head of the toolbar says it: *Evaluated* when they are the
evaluation of the track as it stands; a spinner and *Evaluating…* while an
evaluation of the current inputs is running or waiting to start; and, when core's
`evaluate_preconditions` refuses the track or the evaluation failed, that
sentence in the warning colour -- *"Cannot evaluate bull-nose: the track carries
no patch to read against, as a point put on the bench from a sift_files
reconstruction has none; convert the reconstruction to embedded patches and put
the point on the bench again"* -- in place of any state.

**Commit leaves the point it wrote selected.** The write is
[`edits/commit-track.md`](edits/commit-track.md)'s; the panel's part is that the
point the commit produced becomes the selection, whether it replaced a point or
created one, so the viewport's track rays and the observing frustums look at what
was just written. A commit that pushes a version also makes the dock drop
what the panels cached about the node's points, since that describes a value
the node no longer holds. **A commit of a track the point already
holds writes nothing**, and the button is not greyed for it: the press pushes no
version and records the no-effect row *"Committed bull-nose: no effect, point
4211 already holds this track"*, with that point selected.

**Duplicate is how a second patch over neighbouring ground is started.** It puts
a copy of the focused item on the bench and focuses the copy, so a patch
fitted to one piece of surface can be slid to the piece beside it rather than
built again from a pixel
([`../core/bench/editable-track.md`](../core/bench/editable-track.md) §
"Duplicating"). The copy drops only the origin, which makes its commit create a
point, so its header reads *new*. Ctrl+D (Cmd+D on macOS) does the same from
anywhere in the window while an item on the selected node's bench is focused;
with none focused the key is left alone. With Surface Tiling Mode on, both also
unpin the copy's verdicts and then drop the rows the thresholds leave `out`
(§ "Surface Tiling Mode").

**Evaluating and fitting are two things because they are two questions.** The
evaluation measures every observation where it sits and **moves nothing**, so a
person asking whether a track is right gets an answer that does not change the
thing asked about, and no kernel's gate drops a row; that is why it can run on
its own after every change. *Fit* moves the track: localize, re-triangulate,
re-render the bitmap, and read the result back, and it stays a button because it replaces
what the person placed. *Fit* greys with `fit_preconditions`' sentence for a
track stage with fewer than two `in` observations, while the evaluation still
runs for it, because one sighting is something to report.

**The two normal entries turn the patch and leave its centre.** *Fit* moves the
patch along the sightings' rays and keeps the way it faces; *Grown Plane
Normal* and *Masked Plane Normal* do the opposite, each estimating a normal and
turning the patch to it by the same least rotation the 3D viewer's arrowhead
drag makes, then reading the track back, rendering its stored bitmap and
scoring every row against it, as a fit does
([`../core/bench/editable-track.md`](../core/bench/editable-track.md) §
"Estimating the normal").

*Grown Plane Normal* runs `grown_plane_normal`
([`../core/bench/grown-plane-normal.md`](../core/bench/grown-plane-normal.md)) at
its default options. It fits one plane to
the photographs: for each of a few `in` views it picks, a window grows from
the view's keypoint to the whole patch, the views' planes are combined, and
the patch is turned to the combined plane whenever a view joined, unless the
turn is large on weak evidence. It trusts the keypoints it is given, so on a
track whose keypoints may be off, *Fit* comes first. It
turns the patch about its centre and moves no sighting: the image shift it
fits for each view is its own unknown and is not written, so every keypoint
stays where it was, and a *Fit* after it relocalizes them on the turned
patch. Its version is
`Grown-plane normal of <label>`, and its Action Log row adds the step's own
report: how many views joined and how many were left out or fitted by shift
alone, how many pairs were kept, the plane's σ along its weakest and strongest
directions in degrees, *low confidence* when the weakest σ with each view
counted once is over the step's bar (3.67° by default), and *normal left
unchanged* with the reason where it kept the normal, then the turn and the
reading, as in `Grown-plane normal of bull-nose: 2 of 3 views joined, 1 left
out, 7 shift only; σ 4.20° weakest, 1.10° strongest, low confidence, turned
8.4°, …`.

*Masked Plane Normal* runs `masked_plane_normal`
([`../core/bench/masked-plane-normal.md`](../core/bench/masked-plane-normal.md))
at its default options. It runs Grown Plane
Normal first, then renders every chosen `in` view on that plane over a square
three patch widths across, classes small cells of the square by whether the
views agree on one height for them near the plane, and fits the plane to the
member cells connected to the centre, round by round, turning the patch to
where the rounds end. It reads each view at its keypoint, as *Grown Plane
Normal* does, and moves no sighting. Its version is
`Masked-plane normal of <label>`, and its Action Log row adds the step's own
report: what the Grown Plane stage did (or that it was skipped for the per-cell
state given or for the measured patch surface), how the masked fit ended and after how
many rounds, *from the per-cell state given* when it started from one, its σ
along its weakest and strongest directions, the member cells, the mask's share
of the patch and the share of it off the plane, and the masked fit's own turn;
then the turn and the reading, as in `Masked-plane normal of bull-nose: Grown
Plane turned 4.9°, then masked fit converged after 6 rounds; σ 0.58° weakest,
0.53° strongest; 297 member cells, mask 86% of the patch, 8% of it off the
plane, masked turn 8.6°, turned 3.7°, …`.

**In a reconstruction that holds patch surfaces it measures the patch's
surface.** On a node converted with *Convert to Patch Surfaces*, the step
measures the surface its plane ends on, as *Refine All Normals ▸ Masked
Plane* does for every point, turns the patch to that surface's plane at the
centre where its slope there is significant, and the track carries the
surface to *Commit*, which writes it as the point's measured patch surface
([`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "The
patch surface"). The 3D view's Patches style then draws the committed point
as that surface. The Action Log row's report ends with what it measured:
`; with a measured patch surface of 512 texels`, or `; with no measured patch
surface, as the masked fit found too few member cells` (or *no cells were
read*, *no centre texel is included*, *no texel is included*, *the surface's
largest piece lies to one side of the centre*). *Grown Plane
Normal* measures no surface: wherever it answers on a track that carries a
measured surface, turned or with the normal left as it was, it leaves the track
the flat square of its frame, unmeasured, so the height-field slot reads
`unmeasured`, every tile is the flat square's, and the 3D view's Patches style
draws the committed point as its square; its Action Log row's report ends `;
measured patch surface discarded, the patch is its flat square`
([`../core/bench/editable-track.md`](../core/bench/editable-track.md) §
"Estimating the normal"). A refused step changes nothing. Every other step
that moves the patch (*Fit*, a drag) keeps the surface, stated against the
frame it was measured in, and the commit carries it into the frame it writes
by the rule every edit follows, which can leave it unmeasured where the patch
moved off it. Undo of a normal entry brings a discarded surface back with the
track. On a
node with no patch surfaces the step measures none and its row says nothing
of one. An Undo or Redo of the step takes its surface back or brings it
back with the track, and an Undo of the *Commit* takes it out of the node.

**The press decides the surface's visibility bits by colour where the
node's colour model stores its colour test, and by cell shift where it
does not.** Over a node whose colour model calibrates images the
masked-plane normal decides a calibrated image's bits by colour where it
has the node's colour test
([`../core/bench/masked-plane-normal.md`](../core/bench/masked-plane-normal.md)
§ "The colour rule"). A calibration of the colour model stores that test in
the model, and the press takes it from there, though it decodes the
photographs of the track's own images alone: it decides by colour as
*Refine All Normals ▸ Masked Plane* does, the point committed from the
bench holds the bits that run stores for it, and its Action Log row's
report says nothing of the cell shift. A node whose model stores no test (a
file older than `.sfmr` version 21 not calibrated since, or a calibration
that read none) needs the photograph of every image a point observes to
read it, so there the press reads none, decides every row's bits by the
row's cell shift, and its Action Log row's report ends `, its visibility
bits decided by cell shift, as the colour test was not read and needs the
photograph of every image a point observes`; *Refine All Normals ▸ Masked
Plane* decodes those photographs, reads the test and decides by colour, so
on such a node a point committed from the bench can hold other bits than
that run stores for it. The press and that run both run the step with its
colour reading off, its default, so both read every point by ZNCC
([`../core/bench/masked-plane-normal.md`](../core/bench/masked-plane-normal.md)
§ "The colour reading").

**The *Normal With Settings...* entry runs either of the two with other
settings.** The two entries run at the default settings and open nothing. This
one opens a dialog in which the reviewer chooses the step, reads what each is
good for, changes its settings and presses `Run`, which runs the step on the
track the dialog was opened on through the function the two entries go to, with
the version label, the Action Log row and the background task of that step's
entry. Only the settings that were set are passed. It is the dialog of `Refine
All Normals ▸ With Settings...` on one track, and the two share the settings
they keep for the session
([edits/refine-all-normals.md](edits/refine-all-normals.md) § "The settings
dialog", which also says what happens when the track is edited, unfocused,
renamed or discarded while the dialog is up). The entry is greyed where the two
normal entries are, with the same sentence.

**A second *Masked Plane Normal* starts from the cells the first left.** The
step returns a per-cell state (each cell's class and height and the cells its
last round fitted), and the viewer keeps the last one per bench track for the
session, beside the patch frame the step left the track at. The next press on
that track passes it back, so the Grown Plane stage is skipped, the masked
fit starts from where the last press left the patch, the classes continue
where they were and the first round fits the cells the last one did. Run
again from a masked fit's answer, the Grown Plane stage can turn the patch
outside the masked fit's reach, and the presses would not settle. A run with
another *Read half extents*, *Cell side*, *Colour reading* or *Resolution* than
the run that left the state does not use it, whether it comes from the dialog or
from the entry: it reads the cells afresh, and its Action Log row says `the
per-cell state given not used as its cells were read with other settings`. The
state is passed
only while the track still carries that patch frame: any other change that
places the patch, such as *Grown Plane Normal*, *Fit*, a drag of the outline
or the normal, or an Undo or Redo to a version where the patch stands elsewhere, leaves the state
unused, and the press starts afresh. A Redo back onto the step's own version
finds the frame again and uses the state. Closing or replacing the
reconstruction forgets its states. The state is not part of any version and is
not saved. With the state the viewer keeps where each view of the fit shows
each cell in its photograph, which Track View draws in the rows' *Heights*
cells (§ "The masked-plane cells"); asking the step for them changes nothing else it
does or reports. On a node with patch surfaces, a press on a track that carries a
measured surface stated in the patch's own frame skips the Grown Plane stage
with no state, whatever produced the surface: after *Fit*, which keeps the
surface in the patch's frame, and on a point whose turn by hand was committed
and that is put on the bench again, the masked fit starts from the patch's
frame and reads the cells afresh. A turn or a slide out of the patch's square
on the bench, not yet committed, leaves the surface stated against the frame
before it, and the press runs the Grown Plane stage
([`../core/bench/masked-plane-normal.md`](../core/bench/masked-plane-normal.md)
§ "Why it is shaped this way").

The two normal steps run on a worker like *Fit*, push one version, and grey
with `normal_preconditions`' sentence at the cluster stage, at infinity, and
with fewer than two `in` observations; the boxes grey with them. The boxes are
tool settings, as *Lock* is: changing one is no step, and they keep their values
for the session.

***Lock* says what Image Detail's handles do at the track stage.** Ticked, which
is how the panel starts, dragging a sighting's dot there slides the patch and
every sighting follows it, and the patch-wide handles are all live: the
outline's edges and corners, the normal's segment and arrowhead, and the ghost
outline in an image the track has no sighting in, which then takes the same
edits read against the patch as it stands. Cleared, the dot moves that one
sighting's keypoint and the patch and every other sighting stay where they are,
which is how a keypoint that settled on the wrong detail is fixed; the edges,
the corners, the normal's two handles and the whole ghost take no drag while it
is cleared, a track-stage sighting having no size, turn, depth or facing of its
own and the ghost no keypoint to move
([`multi-panel-image-browser.md`](multi-panel-image-browser.md) § "The
handles"). At the cluster stage the box is drawn and greyed, its hover
text saying that every sighting there already moves on its own. It keeps its
state across the greyed stretch, so a track taken to the cluster stage and back
is edited with the lock it had. **Surface Tiling Mode holds it on**: ticking
the mode ticks *Lock*, and while the mode is on the box is drawn ticked and
greyed, its hover text saying the mode holds it (§ "Surface Tiling Mode").

**The lock is a tool setting, not bench state.** It says what the next drag will
mean and nothing about the track, so toggling it is no step: no version, no
Action Log row, nothing for Undo to walk, and it is not greyed by a busy node,
whose drags are refused on their own. It is panel state for the session and is
not saved with the layout, since a lock left cleared by one session would make
the next session's first drag an edit of one sighting that nobody asked for.
The wire has no copy of it: an agent says which it means by calling
`translate_bench_patch` or `sight_bench_observation`.

**The row selection is the bench's selected observations**, held in the state
rather than in the panel ([bench.md](bench.md) § "The selected observations"),
so a click on a mark in either bench layer and the wire's
`select_bench_observations` set the rows the panel highlights, and
`get_bench_track` reports the rows a person clicked. A row click reports itself
as `TrackBodyResponse::pick_row` and the dock applies it through
`AppState::pick_bench_observation`. It is not a version: undo, redo, a jump and
a change of focused item clear it; a rename keeps it. *Split off N rows* takes it; a split names its
observations explicitly, because `out` says a sighting does not belong here and
cannot say which of two tracks it belongs to.

#### Surface Tiling Mode

**Surface Tiling Mode is for covering a surface with patches**, one beside the
next, by pressing *Duplicate* (or Ctrl+D) and moving the copy with the handles
of the 3D viewer or Image Detail, over and over. *Tiling* here means covering
the surface, not a row's tile. Without the mode, each patch takes much the same
run of steps by hand, starting from the track just committed: *Discard* and
*Edit* to take the `out` rows off it (*Discard* abandons the bench item, and
*Edit* puts the committed point back on the bench, and the point holds only the
`in` observations the commit wrote), the *Keep* heading's pin to hand every
verdict back to the thresholds, *Duplicate*, the move, *Fit*, *Masked Plane
Normal*, *Fit*, the row menu's *Find matches by geometry*, *Masked Plane
Normal*, *Fit* and *Commit*. The
mode takes all of them but the duplicate and the move, and it drops the copy's
`out` rows after handing its verdicts back rather than before. It is the
*Surface Tiling Mode* box on the toolbar's second row, after *Lock*, and the
steps it takes are
[bench/surface_tiling.rs](../../crates/sfm-explorer/src/bench/surface_tiling.rs).
Its *Masked Plane Normal* steps are Track View's own, so on a node that
holds patch surfaces each of them measures the copy's patch surface, or
leaves it unmeasured where it measures none, and *Commit* writes the surface
the track carries after the last *Fit* (*Masked Plane Normal* under § "The
toolbar", § "The patch surface").

```rust
impl TrackView {
    /// Whether the box is ticked: what the dock and Ctrl+D read.
    pub(crate) fn surface_tiling(&self) -> bool;
}

impl AppState {
    /// *Duplicate* in the mode: duplicate, unpin the copy's pinned rows, and
    /// start the sequence that drops its `out` rows once its evaluation has
    /// settled; the copy's label.
    pub(crate) fn duplicate_for_surface_tiling(&mut self, id: ReconId, label: &str)
        -> Result<String, String>;
    /// A released handle gesture of the 3D viewer or Image Detail, and, with
    /// `tiling` true and the patch moved, the sequence after it.
    pub(crate) fn edit_bench_patch_by_gesture(&mut self, id: ReconId, label: &str,
        edit: &PatchEdit, tiling: bool) -> Result<(), String>;
    /// Once per frame, after the background task is polled and the live
    /// evaluation driven: start the sequence's next step when it is due.
    pub(crate) fn drive_surface_tiling(&mut self) -> TilingDriven;
    /// End the sequence under way with a failed row saying `why`.
    pub(crate) fn stop_surface_tiling(&mut self, why: &str);
    /// "Step 4 of 7: Find matches by geometry", for the item the sequence is on.
    pub(crate) fn surface_tiling_status(&self, id: ReconId, label: &str) -> Option<String>;
}
```

**With the mode on, *Duplicate* also clears the copy's judgements.** The button
and Ctrl+D duplicate the focused item, then hand every verdict pinned on the
copy back to the thresholds through the same `unpin_bench_verdicts` the *Keep*
heading's pin calls, then drop the observations that are `out` once the
thresholds have judged them (`EditableTrack::drop_out_observations`,
[`../core/bench/editable-track.md`](../core/bench/editable-track.md) §
"Dropping the out observations"). Each is its own version and Action Log row,
as by hand: `Duplicated bull-nose as bull-nose copy`, `Handed 7 verdicts back
to the thresholds in bull-nose copy: 2 turned out, leaving 5 in, 2 out`,
`Dropped 2 out observations of bull-nose copy, leaving 5 in`. A step with
nothing to do (no row pinned, no row `out`) is skipped. The `out` rows are
dropped rather than kept because they are refusals about the ground the
original covers; the copy is about to cover other ground, and the geometry
search after the move proposes the images that see it. The verdicts are
unpinned **before** the drop, so a row a person pinned `in` that the bars
refuse is dropped too, and a row pinned `out` that the bars take back `in` is
kept. The original is left as it was.

**The drop waits for the copy's evaluation to settle.** The unpin repaints the
verdicts from the scores the copy carries, but that is not always the last
word: where the unpin hands the reference to the reference-view rule's pick on
another row, the scores are cleared and only the evaluation that renders the
new bitmap judges the rows ([`bench.md`](bench.md) § "Live evaluation"), and
an evaluation whose repaint moves a verdict reads the track once more. The
evaluation runs on a worker over the next frames. So the duplicate and the
unpin are taken at once, and the drop is a one-step sequence on the copy,
`Drop the out observations`, which `drive_surface_tiling` takes under the same
rule as every step of a move's sequence: once the copy's evaluation is no
longer *Evaluating*. It reads the verdicts as that evaluation left them, so it
cannot drop by verdicts that are about to change. While it waits, `Step 1 of 1:
Drop the out observations` stands after the box. An evaluation that is refused
or fails does not hold it back; it then drops what the unpin's own repaint
left `out`. It stops, as a sequence does, on a version it did not push, on a
change of focused item and on the box cleared, leaving the `out` rows on the
copy. A move of the copy by a handle while it waits ends it with the row
`... stopped at Drop the out observations (step 1 of 1): the patch was moved
before its evaluation settled, so its out observations were left on it`, and
then starts the move's sequence: the verdicts after the move are about the new
ground, not the ground the original covers. Where the thresholds leave every
row `out`, the drop is refused, since a track needs an observation: the
refusal (`Cannot drop the out observations of bull-nose copy: every one of its
3 observations is out, ...`) and the sequence's stop row are each a failed row,
and the copy is left on the bench with its rows, unpinned and `out`.

**With the mode on, a move of the patch runs the rest.** Each released gesture
of a handle over the 3D viewer's bench figure or over Image Detail's bench
layer that changes the patch (a slide, a move along the normal, a resize, a
spin or a tilt) is applied as it always is, one version through
`edit_bench_patch`, and then starts a **tiling sequence** on the focused item:
*Fit*, *Masked Plane Normal*, *Fit*, *Find matches by geometry*, *Masked
Plane Normal*, *Fit*, *Commit*. Both panels' handles reach the dock's one call,
`edit_bench_patch_by_gesture`, so a drag over a photograph and a drag out in
the world start the same sequence, once per released gesture. A row `Surface
tiling bull-nose after the move: Fit, Masked Plane Normal, Fit, Find matches
by geometry, Masked Plane Normal, Fit, Commit` says it started. A release
that changed nothing starts none, and neither does an edit that leaves the patch
where it is: a sighting placed on its own or a cluster sighting's shape set or
turned (`PatchEdit::moves_patch`). The wire's patch tools do not start one.
The mode
is a tool setting that says what a person's gesture means, as *Lock* is, and
the wire reads neither: each patch tool is one named step, one version and one
reply ([`bench.md`](bench.md) § "The wire"), so an agent that wants Fit, the
search, the normal and the commit after a move calls them, and a tool call
never writes the reconstruction it did not name.

Each step is the call its button makes (`start_bench_fit`,
`start_bench_geometry_search`, `start_bench_normal` with
`NormalStep::masked_plane()`, `commit_bench_track`), so each is refused, runs on a
worker, pushes its version and writes its row exactly as a press would.
`AppState::drive_surface_tiling` runs once per frame, after the background task
is polled and the live evaluation driven. It starts
the next step once the step before it has finished **and** the focused item's
evaluation is no longer *Evaluating*, which is the moment a person pressing the
buttons in turn would see *Evaluated* and press the next. The wait matters most
after the search: its candidates join `out` and unmeasured, and the evaluation
is what lets the bars take them in before the *Masked Plane Normal* after
it, which renders only the `in` sightings.

**The geometry search starts from the reference row**: the row the track's
stored bitmap is the render of (the *Reference* column's mark), else the row
the reference-view rule picked at the last evaluation, else the first `in` row
with a place in its photograph. The search builds its reference appearance from
the named row first and then from every `in` row, so the named row is the one
whose appearance leads. The reference is the sighting the Fit just before
rendered the patch from, which the rule chose as the best view of the patch, so
it is the row a person would right-click.

**The normal step is *Masked Plane Normal*, at its default options, and it
runs twice.** Its Grown Plane stage grows each view's window from the
view's keypoint, so it comes after the first *Fit*, which has triangulated
the point where the sightings agree and placed each sighting on the moved
patch; its masked fit then renders the chosen `in` sightings on the plane
over a square three patch widths across. It turns the patch about its centre
and moves no sighting (*Masked Plane Normal* under § "The toolbar"), and the
*Fit* after it localizes each sighting from where it is, so it relocalizes
every sighting on the turned patch. The first run comes before the search,
so the search projects a patch that already faces the way the views agree
on. The second comes after it, with the cameras the search added that the
evaluation took in among its views. Each run is the button's, so it passes
the per-cell state the track's last *Masked Plane Normal* left only where
the track still has the patch frame that run left it at (the paragraph
on a second *Masked Plane Normal* under § "The toolbar"). The order is
for reliability: each step starts from a better patch, so a move leaves less
to correct by hand afterwards, at the cost of two masked-plane runs per
move, each a Grown Plane Normal and then a render of every chosen view per
round, which the sequence waits on as it waits on any step. Where neither
stage finds a plane, the step leaves the normal as it was; that is a
finished step, not a failed one, so the sequence goes on from the normal the
patch had, as a person pressing the buttons would. The sequence takes each run as one version and one row, as it
does every other step.

**A sequence stops rather than guesses.** It ends with a failed Bench row,
`Surface tiling of bull-nose stopped at Find matches by geometry (step 4 of 7):
<why>`, when a step is refused or its task fails or is cancelled (the step's own
row says why first), when the item is no longer the focused item or no longer on
the bench, when a version the sequence did not push lands on the node between
its steps (an undo, a verdict, a threshold), and when the box is cleared. A
second move while a sequence waits between steps starts it again from the first
Fit, the row saying `again, from the start`. A move while one of its tasks runs
is refused as busy, as any edit then is, and the sequence goes on. While a
sequence is on the focused item, a spinner and `Step 4 of 7: Find matches by
geometry` stand after the box.

**The commit is the Commit button's.** A duplicate has no origin, so its first
sequence's commit creates a point and seats the track on it. Every later
sequence on the same item, after the next move, replaces that point, as a
second press of *Commit* does (*"... replacing point 4211"*), and a commit with
nothing to write is the usual no-effect row. The point written is selected and
the item stays focused, so the next Ctrl+D copies the patch just committed.

**The mode is a tool setting, like *Lock*.** The box starts clear, is never
greyed, and toggling it is no step: no version, no row.

**The mode holds *Lock* on.** Ticking the box ticks *Lock*, and while the mode
is on *Lock* is drawn ticked and greyed, with the hover text `Surface Tiling
Mode holds Lock on: ...`. With *Lock* ticked, every drag of Image Detail's
handles at the track stage moves the patch, and so starts the sequence, where a
cleared *Lock* would make the dot's drag a sighting placed on its own, which
starts none, and would leave the patch-wide handles taking no drag at all. A
person tiling a surface means each drag as a move of the patch. *Lock* reaches
nothing else: it is read only by Image Detail's handles, so the 3D viewer's
gestures, *Duplicate*, the sequence's steps, the focus and the commit's
selection are as they were. Clearing the mode leaves *Lock* ticked, and the
person can clear it again. The viewer does not restore the value *Lock* had
before the mode: that value would have to be kept beside the box for as long
as the mode is on, and a box that changes when another box is cleared is
harder to read than one that stays as it is shown. It is panel state for
the session, one for the viewer, and is not saved with the layout. A sequence
is session state on `AppState` (`surface_tiling`), not part of any version. The
wire has no copy of the box, as it has none of *Lock*: an agent calls
`duplicate_bench_item`, `set_bench_observation_verdict`, the patch tools,
`fit_bench_track`, `search_bench_track_geometry`, `fit_bench_track_normal` and
`commit_bench_track` in the order it chooses, and can tick the box with `click`
like any other widget. Dropping a copy's `out` rows is the one step of the mode
with no tool of its own.

#### The thresholds

Seven boxes for the nine bars of `Thresholds`, so every bar the stage the
track is in judges has a box. The two ZNCC boxes edit the bars of that stage
(`Thresholds::zncc_bars`): `min_zncc` and `min_zncc_middle` at the track
stage, `cluster_min_zncc` and `cluster_min_zncc_middle` at the cluster stage,
which judges another score; the other stage's pair has no box while the
track is not at that stage, and only the wire moves it then. Five of them judge the table's readings, and they stand in **a threshold
row directly under the column headings**, each in the column of the readings it
judges and followed by the unit and name those readings print with:

```
Img  Crop  Patch  Keep  ZNCC          Self-similarity           Proj. err  Shift     Zoom  Reference  Status  ...  Name
Thresholds              [65]% whole         [2.5] px whole      [3.0] px   [6.0] px
                        [0]% mid
```

The row is drawn above the scroll area with the headings, so a bar stays beside
the heading of what it judges however far the table is scrolled, and the
columns no bar judges leave room for the word *Thresholds* at its left. The
minimum ZNCC and minimum middle ZNCC boxes stack in the *ZNCC* column, whole
over mid, as its cell stacks the two readings. They read and take percent in
whole steps, as that column reads, so on a new track they show 70 and 50 at
the track stage while the track and the wire hold 0.70 and 0.50, and 70 and 70
at the cluster stage; a typed value may end in `%`. At the track stage both
judge the blur-matched score against the stored bitmap, and at the cluster stage the
achieved template ZNCC. A middle bar of 0 turns it off, and a row with no
middle reading clears it.
The self-similarity box, `px whole`, is the largest self-similarity radius, in
patch-grid px, 2.5 on a new track, and takes `0` to `3` to one decimal. It
judges the whole tile's radius, the upper reading in the *Self-similarity*
column; `3`, the largest radius read, turns nothing out, and a row with no
reading clears it.
The shift box, `px`, is the maximum shift, in patch-grid px, the unit of the
self-similarity radius, and 6 on a new track. It is three things at once, since
they are one question -- how far from where a sighting is the correlation may
put it: the bar the *Shift* column is judged by, the radius the evaluation
looks for each peak within, so moving it evaluates the track again, and the
bound on how far a *Fit* may move a sighting
([`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "The
fit's walk is bounded by the person's bar"). There is no separate search radius.
The projection error box, `px`, is the largest reprojection error, in the
photograph's pixels, 3 on a new track, and takes `0` to `100` to one decimal.
It judges the px line of the *Proj. err* cell, at the track stage only, and `0`
turns it off; a track made by *Create Track Here* arrives with it off. Unlike
the other four it judges the point as much as the sighting: a mis-triangulated
point fails it on every row, so a track whose rows fail this bar alone has a
point that is off rather than bad sightings.
The text after each box has hover text saying what the bar is and what a row
past it is.

**The boxes' names.** The text after a box is a unit and a reading's name,
which does not say what the box sets, so each box carries a name of its own in
the accessibility tree, the name `get_widgets` lists it under
([mcp-server.md](mcp-server.md) § "`get_widgets`"): the bound, the column's
words and the unit. They are `minimum ZNCC whole (%)`, `minimum ZNCC mid (%)`,
`maximum Self-similarity whole (px)`, `maximum Shift (px)` and `maximum Proj.
err (px)`, the same at either stage. The geometry search boxes are named by the
labels before them, `geometry search min relative ZNCC (%)` and `geometry
search min relative ZNCC, long move (%)`. Outside the
thresholds, the field
*Rename* opens is `item name`; and the header's icon buttons are named
`Copy Point ID` and `Go to Point`, after their hover text and the dialog the
second opens, with the Viewed header's copy button for the coordinates named
`Copy coordinates`, its hover text.

The sixth box, *geometry search min relative ZNCC (%)*, is
`geometry_search_min_relative_zncc`: the fraction of the track's own
self-agreement a photograph's ZNCC has to reach for *Find matches by geometry*
to add it. It judges no reading and no verdict, so it has no column; it stands
above the table, to the right of the track's patch, after the toolbar in Edited
mode and after the evaluation line in Viewed mode, as its label and a box. It
reads in percent, 70 on a new track.

The seventh box, *geometry search min relative ZNCC, long move (%)*, stands on a
line of its own under the sixth and is
`geometry_search_min_relative_zncc_long_move`: the bar the search asks as well
of a photograph in which it found the patch further from its projection than
half of *Shift*'s bar, which is how far it looks. It judges no reading either,
and reads in percent, 85 on a new track.

Each box is a number box: dragging it left or right changes the bar (half a
percent per point for the ZNCC bars, 0.05 grid px per point for the shift, 0.02
grid px per point for the self-similarity radius, 0.05 px per point for the
projection error), and clicking it takes a
typed value. There is no slider rail beside it, since a rail would say nothing
the box does not.

**A box applies to the focused item when it is let go.** Dragging one
recolours the table live; releasing it sets the track's bars to where the seven
boxes stand and turns the painting into verdicts, one version carrying both,
with the row `Applied the thresholds to …` in the Action Log, and Undo reverses
it. A typed value is the same gesture, applied when the field is left rather
than per keystroke, and an arrow key on a focused box is one step each. No
intermediate drag position pushes a version, and a release that leaves the bars
where the track has them pushes nothing. There is no separate *Apply* button:
a box that coloured the table while the track kept its old bar would let a
*Fit* run on a bar the person had already moved away from. The boxes are
greyed with the busy sentence while the node is busy, since a release there
would be refused.

**The colours are the core's judgement run over a copy** carrying the boxes'
bars: `bar_checks` for each reading and `verdicts_if_unpinned` for each row's
verdict cell ([`../core/bench/editable-track.md`](../core/bench/editable-track.md)
§ "Growing and judging"). For an unpinned row the proposal is what `apply_thresholds`, the
step a release applies, gives it, so a row can never be shown one way and turned
the other way when the box is released; for a pinned row it is what unpinning
it would give, which a release does not apply, since the painting leaves a
pinned verdict unchanged. Every row of the viewed track is pinned, so its
proposals are what unpinning each row would give, which is the verdict the
bench's own evaluation would give the row once the point is on the bench and
the row unpinned. The judgement is kept on the body against the mode, the
track's `Arc` and the bars, and recomputed when one of them moves rather than
per frame, because a copy of a track carries its patch bitmap. An
evaluation of the viewed track landing gives it a new `Arc`, which is one such
move.

**The boxes show the focused item's own bars** in Edited mode, copied from it
on every frame no box is being dragged, so whatever moved them -- a release
here, `apply_bench_track_thresholds` over the wire, an undo or redo of either,
another item focused -- the boxes follow. Only during a drag do they hold a
value the track does not.

**In Viewed mode the boxes are drawn and editable, and change only what is
drawn.** They hold the **read-only bars**, `AppState::viewed_thresholds`, which
are session state: they start at the bench's default bars, keep their values
across selection changes, and are not saved. Dragging a box or typing into it
moves the bar, and every judged reading and every *Verdict* cell is recoloured
live, as a drag recolours the table in Edited mode. The body reports the new
bars on every frame a box moves them (`TrackBodyResponse::viewed_thresholds`)
and the dock sets them (`AppState::set_viewed_thresholds`). Nothing else
happens, on the drag or on its release: the viewed track's verdicts stay `in`,
no version is pushed and no Action Log row is written, and the busy state does
not grey the boxes. So a person can set a strict bar and click through points
to see which observations each one would lose. Their hover text says that they
judge and change nothing, and that a point put on the bench from here takes
them: a put of the viewed point carries the read-only bars onto the new track
when they differ from the defaults ([`bench.md`](bench.md) § "The viewed
track").

#### The observation table

One row per observation, with the headings above the scroll area.

**The rows are ordered by a column**, increasing by *Img* when the panel opens.
Clicking a heading orders the rows by that column, worst first where a bar
judges the column and increasing where none does, but for *Colour*, and clicking
the same heading again reverses the order. Worst first is decreasing for *Keep* and
*Verdict* (the most bars failed), *Self-similarity*, *Proj. err* and *Shift*,
and increasing for *ZNCC*. *Colour*, which no bar judges, starts decreasing too:
its largest values are the views least like what the colour model predicts, the
ones a person looks for. *Img*, *Zoom*, *Reference*, *Status* and *Name* start
increasing, *Zoom* and *Reference* among them because no bar judges them. The
heading the rows are ordered by carries a small triangle after its word,
pointing up for increasing and down for decreasing, and a heading that orders
the rows is drawn in the plain text colour under the pointer. Its hover text
ends by saying what a click does with the order as it stands, and its accessible
name is *Sort by* and the heading's text, *Sort by Proj. err*. The keys are what the rows print:

| Heading | Ordered by |
|---|---|
| Img | the image's index |
| Keep, Verdict | how many bars the row fails; among rows that fail the same number, the ones the bars propose `in` come first, so a row that fails none and is `out` because another sighting holds its image comes after the `in` rows |
| ZNCC | the whole patch's ZNCC, at the track stage the blur-matched score against the stored bitmap |
| Self-similarity | the whole tile's radius |
| Colour | the size of the level residual over its uncertainty, whatever its sign |
| Proj. err | the reprojection error in px |
| Shift | the shift in px |
| Zoom | the geometric mean of the two zooms, `1 / sqrt(abs(det J))` |
| Reference | the reference in use first, then the rule's pick, then the rows by their cost over the pick's, so the rows nearest to being picked come first, and last the rows the rule left out; an `out` row that is not the reference has no key |
| Status | the Status cell's text, compared character by character |
| Name | the image's file name, compared character by character |

*Crop*, *Patch* and *Heights* are pictures and *From* is provenance, so they
order nothing. A row with no key in the column -- a reading that is not there or is
`NaN`, a row nothing has measured, or every reading of a viewed track whose
evaluation was refused -- sorts after every row with one, whichever way the
order runs. Rows that tie stay in increasing order of image, then of
observation index. The order is a tool setting on the body, as *Lock* is: it
moves nothing on the track, pushes no version, is kept for the session across
tracks and modes, and is not saved with the layout. Selecting rows does not
depend on it, since a Shift- or Ctrl-click adds or removes one row.

**The table scrolls both ways.** The rows scroll up and down under the
headings and the threshold row, which stay in place. The table is wider than a
narrow dock cell, so it also scrolls sideways, and the headings and the
threshold row move sideways with the rows, placed from the left edge the rows
are drawn from on the same frame. The controls above the table, the header,
the toolbar and the geometry search boxes, fit the panel's width and do not
scroll. A trackpad, a wheel (with Shift for sideways) and the scroll bars move
the table, and so does a drag with the left or the middle button begun
anywhere on the rows, the headings or the threshold row except on a control.
The *Keep* switches and the pins take a drag begun on them, which does
nothing, so a drag that starts on a switch does not scroll the table and
cannot toggle a switch it passes over. A drag on the rows keeps moving briefly
after the button is released, as egui's scroll area does on a touch screen,
and stops at the table's ends, since no scroll area of the viewer
rubber-bands past them ([architecture.md](architecture.md) § "Style").
The scroll area drags on a touch screen only unless it is asked to drag always
(`ScrollSource::ALL`), and the headings and the threshold row are outside it,
so a drag of either is added to its offset by the panel.

**The selected image's row is outlined**, in both modes, in the visuals'
selection stroke colour, 2 points wide, over the part of the row that is on
screen sideways. Where a cluster has several sightings in the image, each of
their rows is. It is an outline because a fill marks the rows of the split
selection in Edited mode, which the selected image's row need not be one of: a
click on a row makes it both, and an image selected in another panel changes
the split selection of no track. The *Img* column's text, its heading and
*Thresholds* start 6 points in from the table's left edge, so the index is clear
of the outline.

**A selection made in another panel scrolls to that row once**, on the first
frame that draws the table with another image selected or another track on show.
A click on a view elsewhere, such as one on a bin of the Colour Model panel's
residuals ([colour-model-panel.md](colour-model-panel.md#gestures)), therefore
has the view's row on screen whether it changes the image, the point or both,
and selecting another point alone brings the row of the image still selected on
screen. The row is put in the middle of the rows' part of the panel, or as near
to it as the table's ends allow. A table with a row of the image already whole
on screen does not move, and the sideways scroll is kept. A point viewed and then
edited is the same track, and so is a bench item renamed or committed, so none
of these scrolls (`selected_row::SeenSelection`).

- A selection made while the panel is hidden scrolls when it is next drawn.
- An image with no row in the track scrolls nothing, then or when the track
  gains one.
- The user's own scroll afterwards stands, and a coasting drag begun before the
  selection ends at it.
- A click on a row, or on a mark of the view-direction term's picture, never
  scrolls the table.

The image's index is the first column, under *Img*; the crop of the
photograph around the patch's outline is the second, under *Crop*; the
rendered tile is the third, under *Patch*; in Edited mode
the cells the track's last *Masked Plane Normal* read are the fourth, under
*Heights* (§ "The masked-plane cells"); and the verdict
column follows them, *Keep* in Edited mode and *Verdict* in Viewed mode. The
crop comes before the tile because it is the photograph as it is, and the tile
beside it is that patch warped square, so the eye reads from the raw pixels to
the picture the numbers are read from. The two photometric columns come
straight after the verdict, *ZNCC* and then *Self-similarity*, since they are
the readings the verdict is most often decided by, and *Colour*, the third
reading of the photograph, after them; the reprojection error, the
shift, the patch's zoom, the *Reference* column, the status and, in Edited
mode, the provenance follow them. The image's name is the last column, 220 points wide: hovering it or the
*Img* cell shows the name whole, so the room in the middle of the table goes to
the readings. The columns up to *Patch* stand at the same offsets in both
modes. Viewed mode has no *Heights* column, since the cells are kept for a
bench track, so each of its later columns stands 52 points, one tile cell,
left of its place in Edited mode; and it has no *From* column, since every row
of a committed point came from the
point, so *Name* moves left into the room *From* leaves as well
(`table::ColumnLayout`). To the end of *Name* the table is 1656 points wide
in Edited mode and 1494 in Viewed mode, and in a narrower panel it scrolls
sideways (above). The headings are drawn at
the cells' own body size, in the weak text colour so they still read as
headings. Each heading has hover text over the width of its
column, running to where the next heading starts, saying what the column holds:
the *Crop* heading's says what the crop shows and what its hover view adds, the
*Patch* heading's what the tile is at each stage and that the numbers are read
from it, the *Heights* heading's what each mark is, when a row's cell is
empty and what its hover view adds, the *Keep* heading's says
what a kept observation is used for, when the thresholds set the switch, what a
click on the switch, on the pin and on the heading's own pin does, and what the
cell's colour means, and the *Verdict* heading's says what the column shows,
that nothing here changes a verdict of the point, and that ticking *Edit* is the
way to work on it. The *ZNCC* heading's says that at the track stage the
numbers are the row's tile against the stored patch bitmap, read blur-matched
(the bitmap alone blurred to the view's sharpness where it is sharper along
every direction), that these are the scores the bars judge, and that the
cell's hover shows the plain scores beside them.

**The *Keep* heading carries a pin**, in Edited mode, over the rows' pin column, and it
toggles. While any row of the focused item is pinned, clicking it unpins every
pinned row in one step (`AppState::unpin_bench_verdicts`, core's
`unpin_verdicts`). While none is, clicking it pins every row at the verdict it
has now (`AppState::pin_bench_verdicts`, core's `pin_verdicts`), moving no
verdict, so a person can fix what the bars decided and undo an *Unpin all*.
Either is one version and one `Bench` row, such as *Pinned 12 verdicts in
{label}: 5 in, 7 out*. It is drawn solid while any row is pinned and as an
outline when none is, its accessible name is *Unpin all* or *Pin all* to
match, and its hover text says what a click does with the count: *Unpin all 12
pinned verdicts and let the bars decide*, or *Pin all 12 verdicts as they
stand*. It is greyed on a track with no observations, and while the node is
busy with the same busy sentence the threshold boxes carry, since the step
would be refused. The *ZNCC* heading's says what a ZNCC is, that `whole` is over the
whole patch and `mid` over its middle half, what the two apart mean, and how
the grid beside them is coloured. The *Self-similarity* heading's
says what the radius is and what its two readings, its colours and its lines
mean, and ends by saying that the box under the heading is the bar that judges
the whole tile's radius. The *Colour* heading's says what the level and the
chroma are, that a residual is smaller at few views, that no bar judges it, when
a cell prints `-` and what the column orders by. The *Proj. err* heading's says what the error is measured to before and
after the track is triangulated, and that the degrees are the same residual as
an angle, and ends by saying that the box under the heading is the bar that
judges the px.
The *Zoom* heading's says which side of `1×` enlarges, that the zoom does not
wait for the photograph, what the two numbers of a range are, when the cell
prints `-` and what the column orders by.

**A cell with two readings prints them on two lines**, each with its unit, and
the whole patch's and the middle's each with its name: `93% whole` over
`89% mid`, `0.4 px whole` over `1.4 px mid`, and `0.65 px` over `0.08°` for
the reprojection error. The rows are tall enough for the tile, so the second
line costs no height, and a reading that names its own part and unit needs no
explanation in the heading, which carries the column's name alone. A reading
that is not there prints a bare `-`, with no unit.

| Column | Cluster stage | Track stage |
|---|---|---|
| Crop | the photograph around the observation's parallelogram, with the parallelogram over it; hovering it shows it in context, with the patch's two axes in pixels | the photograph around the patch's outline as Image Detail draws it, with the outline over it; hovering it shows it in context, with the projection and the patch's two axes in pixels |
| Patch (the tile) | the `R x R` grid the refinement kernel samples where the observation sits, at its shape; hovering it shows it in context | the patch re-rendered from this observation, re-anchored where it sits, through `patch::patch_color_image`, following a measured patch surface (§ "The patch surface"); hovering it shows it in context, with the projection; with *Colour Correction* ticked, in the reference photograph's colours where the row's image is calibrated, as rendered on the reference's own row, and marked `not calibrated` where the row's image is not calibrated (§ "Colour Correction"), and with *View Direction* ticked too, at the brightness the view-direction term predicts from the reference's direction (§ "View Direction") |
| Heights (Edited) | the empty frame: no *Masked Plane Normal* runs on a cluster | the cells the track's last *Masked Plane Normal* read, each where this photograph shows it, on the table's faint ground; hovering a cell that holds marks shows them over the tile's hover view; the empty frame on a row that draws none (§ "The masked-plane cells") |
| Keep (Edited) | a switch, on for `in` and off for `out`, then a pushpin, solid on a verdict set by hand and a faint outline otherwise; each takes clicks over the whole height of the row; the cell is tinted by what the bars propose | same |
| Verdict (Viewed) | absent: a cluster has no Viewed mode | `in` or `out`, the verdict the read-only bars give the row, with the number of bars an `out` row fails in brackets (`out (2)`), in a cell tinted green or red by it; `-` untinted where nothing has measured the row, or on the pinned reference row the bars cannot judge until the bitmap is rendered again |
| Img | the image's index; hovering it shows the file name whole, as hovering *Name* does | the same |
| ZNCC | against the reference template, over the middle ZNCC: `92% whole` over `61% mid`, then the ZNCC grid | against the stored patch bitmap, read blur-matched, the scores the bars judge: `53% whole` over `61% mid`, then the ZNCC grid; the reference's own row reads `100%`; `-` where the row has no score, the Status cell saying why; hovering the numbers shows the stored bitmap, the bitmap as blurred for the row and the row's tile side by side, with the plain and blur-matched scores under them, and a note where the localizer could not read the row |
| Self-similarity | the surface plot, then the tile's ZNCC self-similarity radius over its middle square's: `0.4 px whole` over `3+ px mid`, `3+` for the largest, then the self-similarity grid | the same |
| Colour | `-` | the view's colour residual, the level over the chroma, each with its uncertainty, in stops: `+0.12 ± 0.07 level` over `0.03 ± 0.05 chroma`; `-` for a view with none; hovering it shows the values per channel and the number of views, or why there is none |
| Proj. err | absent | the reprojection error: how far the keypoint sits from the point's projection, or, before the track is triangulated, from its patch's centre's, over the same residual as the ray angle, comparable across lenses and depths: `0.65 px` over `0.08°` |
| Shift | how far the refinement moved the member off its seed, in patch-grid px: `1.20 px` | how far the correlation peak against the render of the track's reference, looked for within the shift bar, sits from the observation's own keypoint, in patch-grid px on the patch's plane; `0` on the reference's own row |
| Zoom | `-` | patch-grid px, at the reconstruction's patch resolution `R`, per photograph pixel at the patch's centre, the reciprocals of the two singular values of the Jacobian there of the warp from the patch grid to the photograph, least over most, each to two significant digits: `0.71/1.3×`, and both numbers even where the two print the same, `0.19/0.19×`; `-` for a track with no patch yet, an observation with nothing saying where it sits, a patch whose centre is behind the camera or outside the camera model's domain, and a patch seen edge on |
| Reference | `-` | `reference` over the viewing angle and pair ZNCC (`24°, 87%`) on the reference in use, on a green cell where the reference-view rule picks it too, a red one where the rule picks another row, and a cell with no fill where the rule picks no row; `pick` on a grey cell for the rule's pick where it is not the reference; on any other row its cost over the pick's and the word for its costliest term, `×1.25 oblique`, the word one of `less sharp`, `capped radius`, `oblique`, `agrees less`, `ninth differs`, `partial` or `clipped`, or for a row the rule left out `partial`, `no tile` or `back facing`; an `out` row, which the rule does not consider, prints `-` over its angle; hovering the cell says what the mark means and how to accept the pick, then the decision, the cost's terms beside their bands and scales, and every reading |
| Status | the kernel's `member_status` | `walked 19 grid px (ZNCC 87% / 41% there), kept at seed` where the last fit refused to move it, the ZNCC being the blur-matched score against the stored bitmap of the tile at the walked peak (left out where there is none); `moved to the reach of the step through its surface` where the last fit took the keypoint the step through the track's measured surface held at its reach (`clamped_at_reach`) and the row has a score; the reason's own sentence where the localizer could not read the row or the row has no score against the bitmap (`there is no bitmap to score it against`, or `the bitmap is to be rendered again before the row is scored` while an unpin leaves it pending its render); `localized` where the evaluation read it; `not evaluated` where nothing has been read |
| From (Edited) | the provenance | the provenance |
| Name | the image's file name elided in its middle to fit, the start of the path and the end of the file name both kept; hovering the name shows it whole | the same |

A cell with nothing measured behind it reads `-`, which says the difference
between a number a round produced and a round that has not been run.

**The ZNCC cell holds two readings of the same samples.** `whole` is the
whole-patch ZNCC, the number the *min ZNCC* bar judges. `mid` is the
middle ZNCC: the same samples, at the same peak and against the same reference,
correlated over only the centred square half the grid's width (the middle
`12 x 12` of a `24 x 24` grid). A whole-patch ZNCC can be high because of the
parts of the patch away from its centre: a small near object whose patch is
mostly the background behind it, a pixel at a depth edge, a texture that
repeats along the epipolar line. The middle reading is low in each of those
cases, so the pair shows whether a match is carried by the pixel's own
neighbourhood or by its surroundings. Both print in percent, `92%` for a
ZNCC of `0.92`, which says the same two digits in fewer characters and keeps
the column narrow. A sentence that quotes a pair, such as the walk's Status
cell, writes it on one line (`87% / 41%`). The bars and the wire keep ZNCC on
its own `0 .. 1` scale. A row with a ZNCC and no middle reading prints `- mid`
under it, as on a track read back from a committed point before its first
evaluation, since `.sfmr` stores the whole-patch score alone. Ordering by the *ZNCC*
column orders by the whole reading.

**Beside the two readings is the ZNCC grid**, drawn as three rows of three
boxes with a border: the same samples correlated over each ninth of the patch's
whole square, corners included, with every pixel weighted equally (see
[`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "The
ZNCC grid"). The boxes are laid out as the tile is, so each sits over the part
of the tile it read, and a whole-patch match with one red corner points at the
corner that disagrees. A box is red at a ZNCC of `0.5` and below, green at
`1`, and yellow halfway, and grey where the patch is flat over it. The grid is
absent where the cell prints `-`. Hovering it shows its nine numbers in
percent, in the same layout.

**The Self-similarity cell holds the ZNCC self-similarity radius** (see
[`../core/patch/zncc-self-similarity-radius.md`](../core/patch/zncc-self-similarity-radius.md)
and § "The ZNCC self-similarity radius" of
[`../core/bench/editable-track.md`](../core/bench/editable-track.md)): how far,
in patch-grid pixels, the tile can slide over itself and still match
itself as well as a true match between two views would: the semi-major axis of
the ellipse fitted to the shifts where its ZNCC against itself, interpolated
between whole-pixel shifts, is at or above that level. `whole` is the whole tile's and `mid` its middle square's, each to one
decimal (`0.4 px`, `1.4 px`), and `3+ px` for the largest radius searched,
which reads "3 or more". Beside them is the grid of each ninth of the tile read
alone: a box is green under `1`, yellow from `1` to `2`, orange from `2` to
`3` and red at `3` or more, and carries a dark
line along its ellipse's major axis where the ellipse is long and thin, its
minor axis at most 0.71 of the major (`(minor / major)² ≤ 0.5`), an elongation
of at least `√2`, so the ninth's matching shifts line up along one direction,
as on an edge. Hovering it shows
its nine numbers as the cell prints them. The self-similarity bar judges
`whole`; the middle and the grid are shown and judged by no bar.

**Hovering the two numbers shows the ellipses they are the semi-major axes
of**, in three units, under a sentence saying what the table is. The
measurement's `zncc_self_similarity_ellipse` and `_middle` carry them, measured
in sfmtool-core
([`../core/patch/zncc-self-similarity-radius.md`](../core/patch/zncc-self-similarity-radius.md)
§ "The ellipse in other units"), and the hover only prints them, a column for
`whole` and one for `mid`:

```
           whole                  mid
grid px    0.42 × 0.31 at 35°     3+ × 0.80 at 0°
image px   0.85 × 0.60 at 41°     5.6+ × 1.6 at 2°
world      3.1 × 2.2 mm at 145°   29+ × 7.8 mm at 0°
```

The table is built only while the cell is hovered; the row keeps the two
ellipses, not the text. Each cell is the semi-major axis × the semi-minor axis
and the angle of the major axis in whole degrees, `0°` to `179°`; a circle has
no direction and prints no angle.

- **grid px** is the ellipse in patch-grid px, whose semi-major axis is the
  radius the cell prints, its angle from the grid's `x` (right) towards its `y`
  (down).
- **image px** is the ellipse in the photograph's pixels, through the Jacobian
  of the patch grid at its centre at the reconstruction's patch resolution `R`
  (the edge of its patch bitmaps, else the evaluation's 24), the grid the
  reading was taken on, not the 64-texel display tile; its angle runs from the
  photograph's `x` towards its `y` (down).
- **world** is the ellipse along the patch, its angle from `u` towards `v`, in
  world space from the reconstruction's `metadata.world_space_unit`, with the
  unit after the two lengths. Every length in the row, both axes for both parts,
  prints in one unit, chosen from the largest of them so they compare directly.
  A metric scene (`mm`, `cm`, `m`) keeps its own unit where that puts the
  largest in [1, 1000), and otherwise takes whichever of `µm`, `mm` and `m`
  does, so `0.0031 m` prints `3.1 mm` and `cm` appears only in a scene in
  `cm`; a length over 1000 m or under 1 µm takes the nearer end, `m` or `µm`.
  A scene in `ft` prints in `in` while the largest is under 1 ft, and a scene
  in `in` stays in `in`. Where the file names no unit the row is labelled
  **scene units** and the numbers are bare and not converted; where the
  largest is under 0.001, every number prints in scientific form to two
  significant digits (`5.4e-4`). Only the hover text is scaled: the ellipses
  the table row keeps, and the MCP and Python readings, stay in the scene's own
  unit. A patch at infinity has no length, so the row is labelled **angle** and
  each semi-axis reads in degrees.

Numbers carry two significant digits, chosen after rounding. A `+` after a
number marks a lower bound, as the cell's `3+` does: the region at the level ran
off the square the reading searched, met a shift with no reading that could hide
more of it, or reached the largest radius searched, so the true length may be
larger (the rule is § "Lower bounds" of the self-similarity spec). A grid length
at the largest radius prints `3+` as the cell does. A value that cannot be
computed prints `-`: the world row at the cluster stage, which has no patch (its
image row is read through the seed shape), and the image row where a point
beside the tile's centre does not project. A row whose evaluation is refused or
failed, or that has no reading, has no hover. The hover adds to the cell and
changes nothing about it: its text, its colours, its bar and the column's
ordering are the radius's.

**The column opens with the tile's surface plot**, before the two readings:
the whole tile's ZNCC against
itself at every whole-pixel shift the radius searches, interpolated between
the shifts (Catmull-Rom, repeating the edge value past the square's edge)
and drawn over the whole square of shifts, with the contour at `1 - τ`, the
level the region is read at, over it. The colour ramp is keyed to that level so
the region inside the contour reads as one shape: below the level a muted ramp
from dark to mid slate, and at it a jump to bright amber that lightens towards
pale yellow at `1`. A dot marks each whole-pixel shift inside the contour and a
ring marks the centre, and the radius is the semi-major axis of the ellipse
fitted to the region inside the contour, read up to `r`. A
small ring round the centre is a patch that locks; a long region is a patch
that slides along it; a region that runs to the edge of the square is one that
may slide further than the radius looks. Hovering the plot draws it large
with a sentence giving the contour's level, the tolerance and the radius. The
picture and the contour are computed once per reading and kept until the row's
surface or tolerance changes.

All three grids and the surface plot fade with the numbers while an evaluation is on its way.

**The Colour cell holds the view's colour residual** (see
[`../core/reconstruction/colour-residual.md`](../core/reconstruction/colour-residual.md)):
what the photograph shows of the patch less what the reconstruction's colour
model predicts for it, in stops, positive where the view is brighter. The first
line is the level, the mean over the three channels, always with its sign but where it
rounds to zero, and the second the chroma, how far the channels depart from the level, which has
none. After each `±` is the size expected of it in a view the model describes.
Every number has two decimals. No bar judges it and it changes no verdict, so it
is in the plain text colour.

It is a reading of the track as the table shows it: the live evaluation reads
it after everything else, through the track's patch and any measured surface,
at the rows' keypoints as they stand and against the term a commit would write
([bench.md](bench.md) § "Live evaluation"). The level a view is compared with
and the medians under it are taken over the `in` rows, and an `out` row is
compared with those.

Its hover text prints the two values again, the value of each channel, and the
number of views the level was taken over, saying whether this one is among them.
A residual is smaller at a track of few views than the same error gives at one
of many, and the text says that too.

A row with no residual prints `-`, and its hover text says why, one sentence for
each of core's reasons (`NoColourResidualReason`): the image is not calibrated,
which every row says where the colour model has no calibrated image; it has no
photograph to hand; the track has no patch; fewer than two `in` rows are of
calibrated images; or no texel of the patch could be compared. A row nothing has
read says that its colour has not been read yet. A cluster's rows, and those of
a track whose evaluation was refused or failed, print `-` with no hover.

**The cells follow where the evaluation stands.** While an evaluation of the
track's current inputs is on its way, the numbers are the previous
evaluation's: they are drawn greyed and every Status cell reads *Evaluating…*,
so a number is never presented as the track's when it was measured on inputs
the track has left. When the track cannot be evaluated or its evaluation
failed, every number cell reads `-` and every Status cell `not evaluated`, and
the toolbar says why.

**The two distances are two columns because they are two questions.** *Shift*
is the sighting's own evidence, where the correlation would rather sit, and is
what the shift bar paints on. *Proj. err* is a statement about
the point: a mis-triangulated track shows a column of large errors beside a
column of near-zero shifts, the picture that says the position is wrong and the
sightings are not. The projection error bar judges it all the same, so such a
track is painted red down the *Proj. err* column, and its rows proposed `out`,
by that bar alone.

**One column holds the reprojection error.** The measurement carries it twice:
`projection_offset_px`, to where the patch's centre projects, and
`reprojection_error`, to where the triangulated point projects. The patch's
centre is kept on the point once there is one, so wherever both are measured
they are one number, and the column shows the error to the point, or to the
patch's centre before the track is triangulated. Both fields stay on the wire
and in the Python dicts. The same residual as an angle, `ray_angle_deg`, is the
cell's second line, so the error reads in pixels and in degrees together.

**The Status cell names the refusal.** An evaluation drops nothing, so a row without
a ZNCC has one of core's `Unmeasured` reasons behind it, and the cell prints that
sentence (`it sits off the photograph`, `its ray grazes the patch`, `its seed
sits 2,483 px from the projection, beyond the 64 px bound`) elided to its
column. **It also names the walk a fit refused**: a sighting the fit's kernels
wanted to carry further than the shift bar kept its seed
([`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "The
fit's walk is bounded by the person's bar"), which a person reading `localized`
would get wrong, so the walk comes first among a scored row's answers. The
row's own *ZNCC* cell beside it is the evaluation's, taken with the sighting at its
seed, so the two numbers a person weighs the walk by sit on one row.

**The *Zoom* column says how much the patch magnifies the photograph.** It
sits after *Shift*. A patch that samples a few photograph pixels many times
over reads interpolation rather than detail, and one that spans a large
stretch of the photograph with few samples averages away detail the
photograph has, so the zoom says how much of what the patch holds is the
photograph's own detail. It is the Jacobian of the warp from the patch grid to
the photograph, through the patch frame the row's tile is rendered through, the
patch re-anchored where the observation sits (`patch::render_patch_frame`), so it
describes the warp the tile shows and not a separately derived patch frame.
Where the row's tile follows the track's measured patch surface, the warp is
the one through the surface, and the Jacobian is that warp's: the zoom the
bench's evaluation reads for the row's readings.

**The zoom is in patch-grid px at the reconstruction's patch resolution `R`**,
per photograph pixel: the grid the bench's shift and self-similarity readings
are in, so the zoom, the shift and the ellipse beside it are in one unit. `R` is
`crate::bench::patch_resolution`, core's `EvaluateOptions::patch_resolution`:
the edge of the reconstruction's patch bitmaps, which an `.sfmr` declares as
`patch_bitmap_resolution`, and where it stores none the evaluation's own
resolution, 24. The tile is drawn at 64 texels a side (`patch::PATCH_RES`) only
so that it looks crisp in its cell; no number in the table, a hover or a reply
is read at that resolution.

The zoom is pure geometry: the patch, the observation's image intrinsics (its
camera with the image's intrinsic adjustment applied) and pose, and where the
observation sits. The tile, its hover view and the crop's outline are warped
and projected through the same image intrinsics, so an adjusted image's row
shows the photograph as that image's lens took it. `tile::patch_jacobian` reads
it with core's `camera::warp_map::patch_surface_grid_jacobian` at `R` grid px a
side, through the row's view of the track's surface (`tile::render_surface`,
the surface the row's tile is drawn through) and through no surface where the
tile is the flat square's, when it is `patch_grid_jacobian`'s. It reads no
photograph, and the body caches the answer per row beside the tiles,
dropping it whenever it drops them (a step on the track, or the reconstruction
leaving the scene). So a row whose photograph is still decoding, or cannot be
read, prints its zoom all the same and keeps its place when the rows are
ordered by *Zoom*, and the table
and the wire, which has no photograph to warp, always give the same numbers. A
patch whose centre projects has a zoom even where the middle of its tile is off
the photograph: what the zoom describes is the warp, which extends past the
photograph's edge.

When `R` is even the grid's centre is the corner the four middle grid px
share rather than a grid px. `patch_grid_jacobian` reads the Jacobian there as
the finite difference across the four points half a grid px either side of the
centre, the four middle grid px centres, each projected with no test against the image's
bounds (`CameraIntrinsics::project_homogeneous`): each of its columns is the
mean of the two differences along that axis, which is the derivative at the
centre of the bilinear interpolation through the four. The per-texel Jacobians
`WarpMap::compute_svd` stores for the mip selection are not used, for two
reasons: they are central differences about a texel, so none of them is at the
centre, which lies between texels; and they fall back to the identity where a
neighbour has no source pixel, which would print as a `1×` zoom.

There is no Jacobian, and the cell prints `-`, in each case where there is no
warp: a row at the cluster stage, whose tile is the refinement kernel's grid
rather than a warp map; a track-stage track with no patch yet; an observation
with nothing saying where it sits; and a patch whose centre is behind the camera
or outside the camera model's domain. A Jacobian whose smaller singular value is
at most `1e-9` of the larger, a patch seen edge on, has no zoom either: its
plane holds the camera, so the four points project onto one line and the finite
difference leaves a rounding residue across it rather than an exact zero, which
would print as a zoom of about `10¹³`. A real oblique view stays far above that
ratio; a patch at 89.9 degrees to the line of sight reads about `2e-3`.

*Zoom* is `1 / s` for each singular value `s` of the Jacobian, the least zoom
over the most, so over `1×` the patch samples the photograph more finely than
its pixels and under `1×` more coarsely, and two different numbers say the warp
stretches one direction more than the other, as on a patch seen at a slant. The
cell prints both numbers even where they print the same, `0.19/0.19×`, so every
row reads in one format. Each
number carries two significant digits, judged after rounding, as the
self-similarity hover's do: `0.031` prints `0.031`, `9.96` prints `10`, `0.996`
prints `1.0`, and a zoom of 10 or more prints whole, keeping every whole digit
from 100 up, so `123.4` prints `123`. The cell is geometry rather than a reading
of the evaluation, so it is drawn in the plain text colour whatever the
evaluation stands at, as the tile is, and no bar judges it. Ordering by *Zoom*
orders by the geometric mean of the two zooms, `1 / sqrt(abs(det J))`; a row
with no zoom sorts last either way, as a row with no key does in any column.
`get_bench_track` and `get_point`'s evaluation block report the zoom for each
row as `patch_zoom`, and the Jacobian it is read from as `patch_jacobian`, a
diagnostic the table does not print; `get_bench_track`'s `stage_data` reports
`R` as `patch_resolution`.

**The zoom also decides which sampler draws the tile.** The bench evaluation's
sampler choice (`crate::bench::sampler_choice`), the sampler rule by default
([image-warping.md](../core/camera/image-warping.md) § "Choosing the sampler
per view"), reads the same Jacobian at `R` and renders the row's tile and its
hover view with the anisotropic sampler where one mip level for both axes would
read the less compressed axis at least 1.5 times too coarsely
(`PatchJacobian::sampler`, `tile::tile_sampler`), and with `bilinear_mip`
otherwise, so a view is drawn with the sampler the bench's evaluation and the
stored bitmap's render use. Through a measured surface the Jacobian is the one
through the surface, so the tile is drawn with the sampler chosen from the map
it is rendered through, as core's tile through the surface is; the hover
view's flat picture around it is chosen through no surface, as it is
rendered on the flat plane. Hovering a *Zoom* cell names the sampler and why the
choice picked it (`table::zoom_sampler_text`): under the rule, the loss against
the rule's threshold, or that the view is compressed less than √2 along both
axes; under a fixed choice, that the bench renders every view with that
sampler. The *Zoom* heading's hover describes the same choice
(`table::zoom_tip`). `get_bench_track` and `get_point`'s evaluation
block report each row's `sampler` (`anisotropic` or `bilinear_mip`) and
`sampler_minor_axis_loss`, both null where `patch_jacobian` is, and the loss
null as well where it is not finite.

**The *Reference* column marks the reference and the reference-view rule's
view of it.** The reference is the row the track's patch bitmap is rendered
from (`TrackPayload::reference`, where the track has a bitmap;
`crate::bench::reference_in_use`), and the rule's pick is the row the
reference-view rule picks from the current readings
(`crate::bench::reference_view_pick`). While the reference's row is pinned
every render keeps it, so the two can differ ([`bench.md`](bench.md) § "The
reference"); they also differ on an unpinned reference row between an unpin
that hands the reference on and the render, and where the live evaluation's
pick alternated between rows. The marks (`reference::ReferenceRows`,
`ReferenceMark`):

- **The reference is the rule's pick:** its cell reads `reference` on a green
  fill.
- **The rule picks no row:** no `in` row is eligible, and the reference's cell
  reads `reference` with no fill (`ReferenceMark::ReferenceWithoutPick`),
  since there is no pick to accept in its place; the bitmap stands, since no
  render would replace it.
- **It is not:** the reference's cell reads `reference` on a red fill, and the
  pick's own cell reads `pick` on a grey fill. Unpinning the reference's row,
  or *Set as reference* on the pick, makes the pick the reference, and the
  hover of each of the two cells says so, naming the other row by its image.
  Where the reference's row is already unpinned, the hovers say instead that
  the pick becomes the reference at the next evaluation after a step (an
  evaluation that stopped because the pick alternated between rows leaves it
  until the next step), and the reference's hover that pinning its row keeps it.
- **No reference:** where the bitmap is the render of no row (a mean of the
  views an older file stores), is a bitmap for judging, or the track has no
  bitmap yet, only the pick is marked, `pick` on a grey fill. The pick's hover
  says which: for a bitmap for judging, that fewer than two `in` rows carry a
  keypoint and the bitmap is rendered from the rows with one, in or out, and
  never committed; for a bitmap that names no row, that the next evaluation
  that renders renders the bitmap from the pick and makes it the reference,
  and that *Set as
  reference* on the pick renders the bitmap from it. So on a point stored at
  `-1` the pick is grey only until the first evaluation that renders, and from
  then on it is the green reference
  ([`../core/bench/editable-track.md`](../core/bench/editable-track.md) §
  "The stored bitmap's reference"). The same holds for the viewed point's
  evaluation, which renders the same way.

A track-stage evaluation runs the reference-view rule over the `in`
rows ([`../core/patch/reference-view.md`](../core/patch/reference-view.md)): it
gives each row a cost in grid px, the row's self-similarity radius, times
`1.5` where that radius reads at the largest radius searched (`3+`, a lower
bound), times an
angle factor that grows with the tangent of the viewing angle (`1` facing the
patch, `1.25` at 45°), times four penalties,
each 1 inside its band: agreement, for a pair ZNCC (the median of the row's
ZNCCs with the other `in` rows) more than 15 points below the best; the
ninths, for a ninth where the row agrees with the other rows more than 0.3
below the track's **typical agreement** there, the median over the `in` rows;
coverage, for less than 99% of its tile on the photograph; and clipping, for
more than 5% of the photograph under the tile clipped past the track's
**clipping allowance**, the excess of the median row's clipped share over 5%,
in full once that median reaches 15% and scaled down below it. It picks the
lowest
cost. A row with no tile, less than 90% of it on the photograph, or a viewing
angle of 90° or more (edge on or from behind, where no patch is drawn) is never
picked. The agreements are read plain. Every other row's first line is its
cost over the pick's and the word for its **costliest term**, the term that adds most to its cost over the
pick's: `less sharp`, `capped radius`, `oblique`, `agrees less`, `ninth
differs`, `partial` or `clipped`, as in `×1.25 oblique` (`×∞` for an infinite ratio). A row
the rule left out reads `partial` for the coverage floor, `no tile` or `back
facing`. The column says *ninth* for a cell of the ZNCC grid, since a *cell* in
the table is one row's entry in one column. Its second line is the viewing
angle, the angle between the patch's normal and the direction to the camera at
the keypoint, and the pair ZNCC the rule read, in percent.
Hovering the cell gives, on a marked row, what the mark means and how to
change it, and then (`reference::reference_hover`) the decision in a sentence,
naming the costliest term or why the row was left out; the cost, the radius
(and, where it is not the row's own, that it is the largest any row has or the
default), the step on a radius at the cap beside its factor and the cap, the
angle factor beside its weight, and each penalty beside its band and scale,
the clipping penalty also beside the track's clipping allowance where it has
one;
for a
back-facing row, its viewing angle and that no patch is drawn on it; and every
reading: the viewing angle
and the tilt direction (the direction in the patch's plane the ray from the
camera leans along, from `u` towards `v`), the coverage, the clipped share,
the pair ZNCC, the cell deficit, and the pair ZNCC of each ninth. Sorting by
the column puts the reference first, then the pick, then the rows by their
cost over the pick's, and last the rows the rule left out. The cell
prints `-` at the cluster stage, before the track is evaluated, and where it
could not be evaluated. Where the rule picks no row, no render the rule
decides gives a bitmap
([`../core/patch/reference-view.md`](../core/patch/reference-view.md) § "The
stored bitmap"). On a file with patch frames but no stored bitmaps, the bitmap
is the one SfM Explorer rendered for display when it opened the file, and the
reference is the row it was rendered from: the file's reference observation,
or the display render's own pick for a point the file stores at `-1`, held by
its row's pin like any other.

**The *ZNCC* column reads the stored bitmap at the track stage, blur-matched.**
A row's ZNCC is its tile's windowed ZNCC with the track's stored patch bitmap
over the samples both have, the bitmap alone blurred to the row's sharpness
where it is sharper than the row's tile along every direction by the ratio of
1.25 (`TrackMeasurement::blur_matched_zncc`), and the middle reading and the
ZNCC grid are read against the same bitmap (`blur_matched_zncc_middle`,
`blur_matched_zncc_grid`)
([`../core/patch/blur-matched-zncc.md`](../core/patch/blur-matched-zncc.md)
§ "Scores against the stored bitmap"). Where the bitmap is not blurred for the
row these are the plain readings. The column prints only these numbers; the
plain ones are in the hover. The reference's own row reads `100%`, which is
not computed. The bars judge these scores, the cell and the grid are coloured
by them, and the column sorts by the whole one. The bars are not meant to turn
away an out-of-focus view: a blurred view of the right place is one to keep,
and the blur-matched score is the one the bars were measured on
([`../core/bench/editable-track.md`](../core/bench/editable-track.md)
§ "Parameters"). A row with no score prints `-`, its Status
cell says why, and the bars leave its verdict where it is, except a row found
off its photograph or whose ray grazes the patch plane, which they propose
`out`.
A row the localizer could not read but that has a score is judged by that
score and its other readings; with no shift, the shift bar does not judge it. At the cluster
stage the ZNCC is the member's against the reference's template.

**Hovering the numbers shows the comparison behind the score**
([`zncc_hover.rs`](../../crates/sfm-explorer/src/track_view/body/zncc_hover.rs)),
at the track stage. A line says these are scores against the stored patch
bitmap and that the min ZNCC bars judge the blur-matched ones. Under it are three
tiles side by side, each 96 points across, the size the tile's own hover view
draws the tile at: a third of its 288-point picture, which spans three times
the patch's width:

1. the stored bitmap, the reference's render, captioned *Stored bitmap*. It
   is drawn at full brightness, as the score reads it, even where the header
   dims a bitmap kept only for judging, so it and the blurred bitmap beside it
   compare;
2. the bitmap as blurred for this row, captioned with the blur's width in grid
   px (*Blurred by σ 0.83 grid px*). It is blurred by the row's
   `bitmap_blur_sigma` with core's kernel (`TilePlanes::blurred`), the one the
   blur-matched score was read on, so the picture is the bitmap the score
   compared. Where the pair was read unblurred, a note takes its place and
   says why, as far as the row's own readings tell: the row's tile is sharper
   than the bitmap along every direction, so it could replace the reference;
   this row has no sharpness reading (no self-similarity ellipse); or,
   otherwise, that the bitmap was not blurred for the row
   because it is not sharper than the row's tile along every direction by the
   ratio of 1.25 or the bitmap's own sharpness could not be read. The row does not
   carry the bitmap's sharpness reading, so the last note names both;
3. the row's own tile, captioned *This row*: the tile the row draws, which for
   a measured surface follows the surface and has no colour at the texels the
   row does not see, as the tile the score read does (§ "The patch surface").

In each a texel with no colour (alpha `0`) is transparent, as the header slot
draws it (§ "The header").

Under the tiles a monospace table sets the plain and the blur-matched scores
side by side for the whole tile and the middle, in percent to one decimal, and
then each ninth as two 3×3 grids of whole-percent numbers side by side
(*ninths, plain* and *ninths, blur-matched*). The reference's own row shows the
bitmap alone and says its score is 1 (100%) and is not computed. A row with no
score shows no pictures and gives the reason in a sentence (*No score against
the stored patch bitmap: there is no bitmap to score it against.* before the
first render, *the bitmap is to be rendered again before the row is scored*
between an unpin that hands the reference on and the render). Where the
localizer could not align the row to the reference's render (no
`seed_shift_px`), the hover ends with the sentence that it could not, so it
has no shift for the max shift bar to judge; the other bars judge its score.
The blurred bitmaps are uploaded the first time a
row's hover needs one, cached per row, and dropped when the track moves, as
the tiles are.

**The tile is the column the numbers are about.** A ZNCC is a number; the
picture that produced it is what a person can judge. So each row draws what its
stage registers, through the code that registers it: at the track stage the
patch warped into this view and re-anchored where the observation sits
(`patch::patch_color_image`, `WarpMap::from_patch` and the sampler the rule
picks for the row, at
64 by 64, shown at 48 points with nearest filtering; the 64 is a display
resolution, `patch::PATCH_RES`, and no reading is taken from the tile), or,
for a measured patch surface, the same warp through the surface
(`WarpMap::from_patch_surface`, § "The patch surface"); at the
cluster stage the
grid the refinement kernel samples
(`sfmtool_core::patch::cluster_refine::sample_member_grid`, read through
`sample_source_member_grid`) at that place and shape, over the cluster's own radius
([`../core/bench/editable-track.md`](../core/bench/editable-track.md) § "The
cluster stage's units"), on the template's resolution once one has been cut. A
row with nothing to render draws an empty frame of the same size, so the columns
beside it never shift. A patch not visible in a view warps to an all-black tile,
which is drawn as such.

**Under `bilinear_mip` a track-stage tile is one bilinear sample per texel from
the mip level the warp picks there.** This is how every row the sampler rule
does not move is drawn. The warp map's SVD is computed (`WarpMap::compute_svd`), and
each texel reads the level `round(log2(s_major))` of the photograph's pyramid,
`s_major` being the larger singular value of the warp's Jacobian at that texel,
clamped to the pyramid's levels (`remap_bilinear_mip`). The pyramid is the one
the photograph cache builds at the decode. The level is chosen texel by texel,
and it is above 0 only where a texel shrinks the photograph by more than about
1.4 times (`s_major` of `sqrt(2)` or more). Such a texel reads a level averaged
down towards its own sampling instead of picking scattered full-resolution
pixels, which would alias a fine texture into a pattern the photograph does not
have. Where no texel spans more than about 1.4 photograph pixels every texel
reads level 0, and the tile is exactly plain bilinear. A row the rule moves is
drawn with the anisotropic sampler instead, whose level follows the smaller
singular value and which averages several samples along the more compressed
direction. The choice is made at `R`, not at the display resolution, so it is
the bench's choice for the same observation. The hover view renders
its wider patch the same way, with the row's sampler and at the tile's
sampling, so each texel picks the level the tile's own texel there does and the
tile is still the middle of the picture texel for texel.

**The track-stage tile's patch frame is re-anchored on the observation's keypoint**
(`OrientedPatch::anchored_at_keypoint`, [patch-cloud.md](../core/patch/patch-cloud.md)):
the patch centre slides across its line of sight from this observation's
camera, on its tangent sphere for a point at infinity, until it projects onto
the keypoint this observation carries. The
tile is a photometric comparison, so it is anchored where the keypoint localizer
aligned the pixels rather than at the point's geometric projection. The tiles of
a well-localized track then match each other whatever discrepancy the geometry
carries, and that discrepancy is what the *Proj. err* column reports: a column
of matching tiles beside a large error is a well-aligned patch whose position or
pose is off, not a bad match. The stored patch frame is used as it is when the
observation has no keypoint or the keypoint's ray cannot meet the patch
(`patch::render_patch_frame`).

**Where the observation sits is one rule** at either stage: the track-stage
keypoint, else the refined cluster position, else the seed it was proposed
at (`crate::bench::observation_site`, which the marks, the reveal and the wire
read too). A row a search has just added carries only that seed, and its
tile is cut around it, so nothing has to be evaluated for a fresh row to show its
patch. The rendered tiles are kept against the track's `Arc` and rebuilt when a
step moves it.

**The photographs** come from `AppState::photographs`, the viewer's photograph
cache ([../core/camera/photograph-cache.md](../core/camera/photograph-cache.md)),
shared with the Image Detail panel and read by the evaluations, so no image is
decoded more than once while the cache holds it. An entry is the
`ImageU8Pyramid` built when the image was decoded, whose level 0 is the
photograph: the tiles, their hover views and the photometric readers sample the
lower levels where a warp shrinks the photograph. A failed decode is
remembered so a missing file is not reopened every frame. Each picture asks
for what it reads itself, as it is drawn (`state::read_peeked`): the
photograph's layout, and then the photograph tiles its render needs, all of
them together, from the cache or, for those it does not hold, from one decode
of them on the rayon pool (`try_decode_tiles`), which repaints when it lands
([core/camera/photograph-cache.md](../core/camera/photograph-cache.md) § "In
the viewer"). The GUI thread never decodes, at any budget, and a row whose
tiles are not all there yet keeps no tile or crop, rather than a remembered
empty one, and draws the empty cell, its loading state, so they appear on the
frame after the read's repaint. A hover view whose tiles are not all there yet
says *Loading the photograph…* in its place. A row whose photograph is an
out-of-core one waiting for its mipmap (`PeekedRead::Building`) keeps nothing
either, and its tile and crop cells draw a spinner with *Building mipmap…*
under it where the cell has room for it, and on the cell's hover
(`TrackBody::building`, `patch_pictures::paint_building_mipmap`), as does
a hover view in that state; no photograph tile is asked for, and the read
queues the photograph for *Build mipmaps*
([background-tasks.md](background-tasks.md) § "Build mipmaps"), whose run
that makes the mipmap ends with a repaint. The spinner asks for the frames it
turns in, so the panel repaints every frame only while it draws one. A
picture learns the tiles it needs from a
render on the coarsest level's first tile alone, which is refused naming
them, so a photograph the cache holds is drawn on the frame that asks for it
and one it does not hold on the frame after its tiles land. The pictures of
the rows drawn are the ones asked for, so a row drawn for the first time asks
for its photograph then. The photograph cache is bounded by its byte budget,
which drops the least recently used photographs first.

**Each picture reads only the region of the photograph it samples.** The body
renders each picture from a photograph made of exactly the photograph tiles
it peeked, `TiledPhotograph::from_tiles`, which holds them for the render, so
a tile the cache evicts after the peek is still read and the render never
decodes ([view-region-pyramids.md](../core/camera/view-region-pyramids.md)),
and every
tile, crop and hover view it draws reserves its region from one region pool
the panel owns, `patch_pictures::PanelRegionPool`, of 3.1 MB
(`REGION_POOL_BYTES_PER_THREAD`). A track-stage tile and its hover view render
through `render_source_tile`, which assembles the view-region pyramid of the
warp's taps and renders it as `render_tile` renders the whole pyramid; a
cluster-stage tile and its hover view sample through
`sample_source_member_grid`, the member grid over the region its grid's cells
take; a crop and its hover view read the level they sample, and of it the
bounding box of the bilinear tap pairs of the texel centres that fall on the
photograph (`read_source_samples`). Each picture gives its region back to the
pool once it is cut, since the body keeps the picture and not the region, and
a region the pool cannot hold is read through the photograph's tiles. The
pixels are the whole pyramid's either way, so the pictures are those the whole
pyramids gave. A read that fails, or a photograph that cannot be read or
decoded, is cached as a picture that could not be drawn, with why
(`TrackBody::read_failures`): the tile or crop cell says *unreadable* in
place of its picture (`table::READ_FAILURE_CELL`), and its hover, and the
hover of a hover view that failed, says why. A photograph that cannot be
read is the one answer not kept: the next frame drops the pictures it left
empty and asks again (`TrackBody::unreadable`), so a row draws its pictures
once its photograph can be read, as when the photograph lands in the cache
after its header read found no file. Each picture
is read once and kept, so its `ViewRegions` keeps nothing past the read: a
view is not read again until the track moves, which moves its regions. A
tile read so costs little more than one from the whole pyramid: on a
6000 x 4000 photograph 0.30 to 0.44 ms against 0.22 to 0.31 ms, and a
192 x 192 hover view 0.8 to 1.3 ms against 0.5 to 0.7 ms
([view-region-pyramids.md](../core/camera/view-region-pyramids.md) §
"What a read costs").

**Hovering a tile shows it in context.** The tooltip draws the same picture
over three times the patch's width (`patch_pictures::marks::CONTEXT_FACTOR`), 288 points across,
so a person can see what surrounds the patch and whether it sits on the surface
they meant. The wider picture is rendered at the tile's own sampling, so the
tile is its middle third texel for texel: at the track stage the tile's patch frame,
re-anchored where the observation sits, is widened three times about its centre
and warped at three times the tile's resolution; at the cluster stage the kernel's
sampler reads the member grid over three times the cluster's radius at three
times its resolution, which keeps the step between samples and the mip level it
reads.

Where the row's tile follows a measured patch surface (§ "The patch
surface"), the box holds that tile, texel for texel and without colour where
the tile has none, and around it the picture is the widened frame's plane,
warped flat as for a track with no surface. The surface's heights cover only
the patch's square, so the picture outside it has no surface to follow; the
plane it continues is the one the heights are stated against, the patch's
own frame, so the photograph around the box is read where the patch would lie
if it were flat, and where the surface's edge stands off that plane the
picture steps at the box, which the box's outline marks. A bullet under the
picture says that the box shows the patch surface as this view sees it and
the plane around it. Over the picture are drawn:

- the patch's box, the part of the picture the row's tile shows;
- a dot where the observation sits: the box's centre, or inside the box of a
  tile that follows a surface, where that tile shows the keypoint;
- at the track stage, a ring where the track's point projects into this
  photograph, or, before the track is triangulated, where its patch's centre
  projects: the other end of the distance the *Proj. err* cell reports. The
  projected pixel is read onto the widened patch frame's plane
  (`OrientedPatch::keypoint_plane_offset`, the reading that anchors the tile),
  so the ring sits on the part of the photograph the picture shows at that
  pixel. Inside the box of a tile that follows a surface, the dot's and the
  ring's pixels are read onto the surface instead (`tile::surface_place`):
  the place where the pixel's ray first meets the surface from above, by
  core's `OrientedPatch::meet_surface`, the march the Patches point style
  draws the surface with and a measurement endpoint reads a pixel onto it
  with ([../core/reconstruction/measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md)).
  Where the ray meets no included part of the surface from above, the mark
  keeps its place on the plane;
- a dashed line from the dot to the ring.

The marks are egui shapes over the picture rather than pixels written into it,
each a light stroke over a wider dark one so that it reads over bright and dark
photographs alike, the ring in amber. They are clipped to the picture, so a
projection outside it shows as the line leaving the edge towards it. The
tooltip opens with the photograph's full name, the text the *Name* column's
hover shows, and under the picture short bullets say what each mark is and how
far the projection is, in the photograph's pixels, or that a cluster has no
point to project. At the cluster stage there is no ring and no line.

The wider picture is rendered the first time the pointer rests on a tile and
kept per row beside the tiles, dropped with them when a step moves the track,
since it goes stale exactly when the tile does. The tooltip's hover region
takes no click, so a click or a double-click on the tile is still the row's.
The picture itself is `tile::context`, a pure function of the track, the
observation, the surface the track's tiles follow and the photograph, which
returns the picture with the box, the
keypoint and the projection in its own texels, so the tests check the geometry
rather than the pixels on screen.

**The crop beside the tile shows the patch as the photograph holds it.** The
tile is the patch warped square, which hides how the lens and the view bend
it. The crop is the photograph itself, cut around the outline Image Detail's
bench layer strokes for the row, with that outline over it in the row's
verdict colour and none of the layer's other marks: no dot, no normal, no SIFT
features. At the track stage the outline is the boundary of the patch slid
across its line of sight onto the ray of where the observation sits, projected through
the camera's own model (`crate::bench::geometry::SeenSquare::outline`, the
function Image Detail strokes), so on a fisheye the edges show as the curves
they are. The tile beside it is cut through the same slid patch
(`OrientedPatch::seen_at_keypoint`), so the crop's outline is the tile's square
([`multi-panel-image-browser.md`](multi-panel-image-browser.md) § "The
handles"). For a measured patch surface the outline stays that square, the
one the surface's heights are stated against: the crop is the photograph and
renders nothing through the patch, so it has nothing to draw through the
surface. At the cluster stage it is the
observation's parallelogram (`geometry::parallelogram`). The crop is the
outline's bounding box widened by one photograph pixel on every side
(`patch_pictures::crop::CROP_MARGIN_PX`) and rounded out to whole pixels, so the whole outline
is in it with its stroke clear of the edge, and then widened on its shorter
side, evenly on either side, until it is square. The photograph is not
stretched: the extra is more of the photograph around the outline, which stays
in the middle, and the square crop fills the square cell. It is read one texel
per photograph pixel up to 128 texels a side, and past that from the pyramid
level nearest the step, so a patch that spans half a photograph costs a small
texture; texels off the photograph are transparent. It is magnified with
nearest filtering as the tile is, so the photograph's own resolution shows.

**Hovering the crop shows it in context**, as hovering the tile does: the same
crop centred in three times its width and height of the photograph
(`marks::CONTEXT_FACTOR`), at the crop's own sampling, so the crop is its middle
third texel for texel, drawn at 288 points with the outline over it. Over the
outline are the tile's hover view's marks, drawn by the same code
(`marks::paint_marks`): a dot where the observation sits and, at the track
stage, the amber ring where the track's point projects, or before the track is
triangulated its patch's centre, with a dashed line from the dot to the ring.
The picture is the photograph itself, so each mark sits at its own pixel. The
crop is not boxed: the outline already shows where it is. As on the tile,
the tooltip opens with the photograph's full name, and short bullets under the
picture say what the outline and the view are, with the crop's size in
photograph pixels, what the marks are and how far the projection is, in the
bullet the tile's hover view uses (`marks::projection_bullet`), and the patch's
two axes, the one across the tile and the one up it, as lengths in the
photograph's pixels. At the track stage each axis is measured
along its projection through the lens, from one edge's midpoint through the
centre to the opposite edge's, so a bent axis is measured along its bend; at
the cluster stage it is the shape's column times the template's width. Two
last bullets give the pixel the observation sits at and its feature index
(`crop_caption`): the `.sift` feature a row put on by index names, or, for a
row read from the point the track came from, that point's feature in the same
image; on a reconstruction that stores its keypoints there is no `.sift` feature
behind them, and the index given is the observation's place in the point's
track. A row a search, the view sweep or a hand placed has no feature index,
and the line says which of them placed it. The
crop and its hover view are cached per row beside the tiles and dropped with
them; like a tile, a crop whose photograph tiles are not all there yet is not
cached, so it appears once they land. The hover view is rendered the first time the pointer rests on the
crop. Its hover region takes no click, so a click on the crop is the row's.

**The crop is drawn from values, not from the track.** The functions that cut
it (`patch_pictures::crop`) take what the outline is made of: at the track
stage `patch_outline` takes the patch frame with its `w`, the camera and its
pose, the observation's keypoint, and what to project, the track's point or
before it is triangulated its patch's centre; at the cluster stage
`cluster_outline` takes the keypoint, its affine shape and the cluster's
radius. `image` and `context` then cut the crop and its hover view from an
outline and the photograph, and `DrawnCrop` uploads and draws either, its
outline stroked in the colour it is given, here the row's verdict colour. The
row's own `crop.rs` reads those values off the track and the observation and
passes them, so the Track Table's *Crop* cell, which reads the same values
off a point of the reconstruction, draws that point's crop without building a
track ([track-table.md](track-table.md) § "The Crop column"). A patch frame of a
point at infinity carries `w = 0`, and both the outline and the projection are
homogeneous, so a bearing's crop is cut as any other.

**Each judged reading is coloured by its bar.** Five readings are judged, one
per bar: the *whole* line of the ZNCC cell by the minimum ZNCC, its *mid* line
by the minimum middle ZNCC, the Shift cell by the shift bar, the *whole*
line of the Self-similarity cell by the self-similarity bar, and the px line of
the Proj. err cell by the projection error bar. A reading that clears its bar is drawn
green and one that does not red, in a green and a red chosen for each of the
dark and light visuals so they read as text on the panel's background. Each line
of a two-line cell takes its own colour, so a whole ZNCC can be green over a red
middle one. Everything no bar judges keeps the plain text colour: the degrees of
*Proj. err*, the self-similarity *mid* line, Status, From, the *mid* ZNCC while its bar is
off at 0, a reading that is not there (`-`, though it clears its bar), and every
reading of a row nothing at this stage has measured or whose evaluation was
refused. A `NaN` reading fails its bar and is red. While an evaluation is on its
way the colours fade with the numbers, as the grids do, so a stale number does
not read as judged. The colours follow the boxes live during a drag.

**The *Keep* cell's colour is what the bars say, and the switch is what the
person decided.** The switch-and-pin cell, the full height of the row, is
tinted green where the bars propose `in` and red where they propose `out`, and
left untinted for a row nothing has measured, and for the pinned row holding
the reference where unpinning it would render the bitmap again from another
row: that row scores 1 against its own render, which says nothing, and the
bars can judge it only against the bitmap the unpin leads to, so its hover
says that rather than that nothing has measured it; the rest of the row carries only
the selection and hover highlights. For an unpinned row the proposal is what
applying the bars makes it. For a pinned row it is what unpinning it would
make it: its bars, and whether its image is free -- not already held by a
pinned `in` sighting of the same image, or by an unpinned one the painting
takes because it scores better. A switch that is on in a red cell, or off in a
green one, is a verdict set by hand against what the bars propose. The switch's hover text says what
the switch and the pin say, then why the bars propose what they do: that the
row clears every bar, or which bars it fails, named as the headings name the
readings (`ZNCC whole is under the bar`, `ZNCC mid is under the bar`, `Shift is
over the bar`, `Self-similarity whole is over the bar`, `Proj. err is over the
bar`), that its ray grazes the patch plane, so its view cannot read the patch
(the bars propose such a row `out` whatever its readings, and name any bar it
also fails after that), or, for a row that
clears every bar and is still proposed `out`, that another sighting in the same
image is kept, naming the image.

**In Viewed mode the *Verdict* column takes the *Keep* column's place.** A
committed point's observations are all in its track, so a switch there would
say the same thing on every row, and nothing in Viewed mode could change it.
The column shows instead what the read-only bars say about each observation:
the word `in` in a green cell where the row clears every bar and holds its
image, `out` in a red cell where it does not, and an untinted `-` where nothing
has measured the row yet, where the viewed track's evaluation was refused or
failed, or on the pinned row holding the reference where unpinning it would
render the bitmap again from another row (its hover says the bars cannot judge
it until that render). It is the proposal the *Keep* cell is tinted by, in the same green and
red, which for the viewed track's pinned rows is the verdict the bench's own
evaluation would give each row once the point is on the bench and the row
unpinned. Its hover text is the *Keep* switch's second half: that the row
clears every bar, which bars it fails, named as above, that its ray grazes
the patch plane, or which other sighting
holds its image. An `out` row that fails bars says how many after the word,
`out (2)`, which is the number the column is ordered by; an `out` row that
fails none says `out` alone, since what turned it out is another sighting of
its image or its ray grazing the patch plane. The cell takes the pointer for its hover text and no click, so
a click on it is the row's. There is no switch, no pin and no heading pin.
*Keep* has no room for the count beside its switch and pin; the red readings
and the switch's hover text say which bars a row fails.

**The Keep switch is the verdict.** On is `in`: the evaluation and a fit read
the track by the observation, and a commit writes it. Off is `out`. The
thresholds set it for every unpinned row when a threshold box is let go and on
every evaluation, so an unpinned row's switch follows its latest reading in
both directions: a row added by a search or a pixel gesture joins `out` and is
switched on by the evaluation that first measures it when it clears the bars, a
row moved past a bar is switched off, and one a *Fit* moves back within the bars
is switched on again
([`../core/bench/editable-track.md`](../core/bench/editable-track.md) §
"Evaluating"). The switch and the cell's colour then agree on an unpinned row.
The one exception is the reading that follows a repaint, which does not repaint
again so the table settles; a row it leaves out of step shows as a switch
disagreeing with its colour until the next step. A track put on the bench from
a point arrives with every row pinned `in`, so its verdicts stand until they are
unpinned. A click sets the other verdict by hand and pins it. The switch's
part of the cell, the whole height of the row, takes the click, since a
switch's own few points are a small target. There is no third state: a row
nobody has ruled on is an unpinned `out`. While the node is busy or its bench
is view-only, the switch and the pin are drawn greyed, at the opacity of a
disabled widget and with a switch that is on filled grey rather than green, and
a click on them does nothing.

**The pin beside the switch says whether a hand set the verdict**, and is the
control for it: a solid pushpin on a pinned verdict, which the thresholds leave
alone, and a faint outline on one they set. Clicking a solid pin unpins the
verdict and gives the row the one the bars propose; clicking an outline pins
the verdict as it stands. A pushpin says "pinned" where a dot said only that
something was marked, and the control sits where the state is shown.

#### Row gestures

The row gestures follow the interaction rules
([interaction-rules.md](interaction-rules.md)); each bullet names the rule and
says what the rule leaves to this panel. In both modes:

- **Click a row**: G1, select its image, which the 3D viewer, the Image Browser
  and Image Detail follow, and **reveal** the observation: its pixel, where the
  Image Detail bench layer draws its mark, rides along in `reveal_feature`, and
  Image Detail reveals it under G5
  ([multi-panel-image-browser.md](multi-panel-image-browser.md) §
  "Revealing a feature named by another panel"). In Edited mode the click also
  takes the row into the split selection, and a Ctrl-click, Shift-click or
  Ctrl+Shift-click changes the selection as G12 says, its range running along
  the rows in the order they are drawn. The viewed track has no row selection,
  since there is no step it could be taken to, so in Viewed mode a Ctrl-click
  is G1's: on the row of the selected image it clears the image, and a Ctrl
  double-click enters no camera view.
- **Double-click a row**: G2 for a pixel of an image, camera view for its image
  turned toward the observation (`Viewer3D::look_through_toward_feature`), in
  one animated transition. An observation nothing has placed yet has no pixel,
  and its double-click enters camera view without the turn.
- **Hover a row**: G6, set the cross-panel image hover, which brightens the
  frustum and outlines the thumbnail. The body produces no point hover, since
  every row is about the one track, so owning the pointer clears it.
- **A mark of the view-direction term's picture** stands for its row and takes
  the row's click, Ctrl-click, double-click and hover (§ "The picture of the
  view-direction term").
- **Copy Point ID**, **Copy coordinates** and **Go to Point**, in the header,
  and in the empty state *Go to Point...*: copy the ID or the coordinates
  (`1.234, -0.567, 2.891, 1`), or open the dialog.

In Edited mode only:

- **Click the Keep switch**: a control (G10). Turn the observation `in` or
  `out` by hand, which pins it (`AppState::set_bench_verdict`). The row rect is registered first and
  the switch after it, so the switch keeps its own click. Turning a row `in`
  while another row of its image is `in` is refused with core's sentence.
- **Click the pin**: a control (G10). On a pinned row, clear the pin and give
  the row the verdict the bars propose (`AppState::unpin_bench_verdicts`, core's
  `unpin_verdicts`); on an unpinned row, pin the verdict it carries
  (`AppState::set_bench_verdict` with that verdict). One version and one
  `Bench` row either way.
- **Right-click the Keep switch**, or the row (G3):
  *Unpin, let the thresholds decide*, the same unpinning as a click on a solid pin, on a pinned row only
  (greyed on the others). On a row that is one of several selected, the row's
  menu acts on the selection instead: *Unpin 4 verdicts, let the thresholds
  decide* unpins every pinned row among the selected in one step, so the bars
  decide them together, and is greyed when none of them is pinned. The *Keep*
  switch's own menu stays with its row.
- **Right-click a row**: the searches the stage offers. *Find matches by SIFT
  query* runs the descriptor search from that observation
  ([`../core/bench/editable-track.md`](../core/bench/editable-track.md) §
  "Searching the SIFT index") and adds what it finds, unpinned and `out`, at
  the track stage where a search of each photograph finds the patch,
  with `search (N)` in *From*; it is a row gesture because what a search searches
  from is one sighting's patch. With no index of the node's images in the workspace
  the search builds one first
  ([`sift-index.md`](sift-index.md) § "The search entry"). At the track stage
  the menu also carries *Find matches by geometry*, which projects the patch into
  every camera, looks for it in each photograph around that place and appends each
  newly admitted image where it was found, unpinned and `out`, with
  `sweep` provenance, reading the patch through the track's surface where it
  carries a measured one
  ([`../core/bench/editable-track.md`](../core/bench/editable-track.md) §
  "Searching by geometry"); it is absent at the cluster stage, which has no
  geometry to project, and reads no index. Both searches run as cancellable
  background tasks, push one version labelled by their report sentence and write
  one `Bench` row.
- **Accept walk**, in the same menu on a track-stage row the last fit kept at
  its seed and on no other row: put the sighting where the fit's walk would have
  taken it (`walked_to`). Its hover text gives the distance, the pixel, and the
  blur-matched ZNCC pair against the stored bitmap (whole, then middle), the
  score the bars judge, at the seed (`blur_matched_zncc`) and at the walked
  peak (`walked_blur_matched_zncc`), two readings against the same
  bitmap that compare. The step is core's
  `sight_observation` at that pixel (`AppState::accept_bench_walk`), so the
  observation is pinned and the measurements read at the seed are dropped, the
  walk's among them; one version, labelled `Accepted the walk of observation 3
  of pt3d_a1b2c3d4_1207: moved 11.2 px to (1050.8, 1702.4) in IMG_0042.jpg`,
  and one `Bench` row. Greyed with the busy sentence while the node is busy. The
  wire's form is `sight_bench_observation` with `walked_to` as its pixel.
- **Set as reference**, in the same menu on a track-stage row that is `in` and
  has a keypoint, the rows core's `set_reference` accepts, and on no other row
  (`table::set_reference_offer`): make the row the track's reference, the row
  its patch bitmap is rendered from, and pin it, so it stays the reference
  whichever row the reference-view rule picks. The step is
  `AppState::set_bench_reference`, one version and one `Bench` row (`Set
  IMG_0042.jpg as the reference of pt3d_a1b2c3d4_1207, in place of
  IMG_0040.jpg`); it drops the bitmap, and the live evaluation that follows
  renders the bitmap from the row and scores every row against it
  ([bench.md](bench.md) § "The reference"). Greyed on the reference the track
  holds on a pinned row, with a hover that says so, and with the busy sentence
  while the node is busy. The wire's form is `set_bench_track_reference`.

A row is also selected from **outside** the panel: a click on a mark of Image
Detail's bench layer or on an observation circle of the 3D viewer's selects that
observation's row, replacing the selection as a plain click does
([`multi-panel-image-browser.md`](multi-panel-image-browser.md) § "The bench
layer", [`viewer-3d-bench-layer.md`](viewer-3d-bench-layer.md)). The 3D viewer
draws the circle of the one selected row larger.

Track View asks the node to look for its index files, the SIFT index and the
cluster patches ([`index-files.md`](index-files.md)), whenever it draws, in
either mode, which reads them again only when a file or the node's image set has
moved. A session so finds the
files the last one built without anyone asking, and a look that found nothing
is remembered, so a node with neither file is not checked on every frame.

#### A point with no patch frame

A reconstruction whose points carry no patch frame, which is the usual case for
a `sift_files` reconstruction imported from COLMAP, is drawn as any other, and
what that shows is less than the rest of this section describes. `create_track`
builds a track-stage track with no patch frame, and core's `evaluate_preconditions`
refuses it, so the toolbar shows the refusal sentence (*"Cannot evaluate
pt3d_…: the track carries no patch to read against; …"*) and every
number cell reads `-`, the reprojection error and ray angle included, and every
*Verdict* cell `-`. The *Crop* and *Patch* cells are empty frames, and there is
no crop hover view to carry the pixel and the feature index. The header still
carries the point's summary (its colour, `xyzw`, error, track length, max pair
angle, depth z and cond), which reads the point and needs no patch frame. So for
such a point the panel shows its header and no per-observation readings. Which
readings an evaluation without a patch frame should produce and what the *Crop*
cell would show without one are not decided here (§ "Non-goals").

**Such an item is not edited here.** A `sift_files` reconstruction's bench is
view-only ([`bench.md`](bench.md) § "A view-only bench"): every toolbar button
but *Discard* and *Rename*, the threshold boxes, the *Keep* switches and pins
and the row menus' editing entries are greyed and take no click, with the
sentence that names Convert to Embedded Patches as their hover. After the
conversion, putting the point on the bench again (*Edit*, *Edit on Bench* or a
double-click) rebuilds the item with the point's new patch frame, and from
then on it is edited like any other.

#### The gestures that name a pixel

Starting a cluster and adding a sighting act at a pixel, and the
viewer's way to name a pixel is a right-click in **Image Detail**, so both are
entries in that panel's context menu, *Start cluster on the bench here* and
*Add observation to bench track here*
([`multi-panel-image-browser.md`](multi-panel-image-browser.md) § "Image Detail:
the context menu"). The right-click follows G3 of
[interaction-rules.md](interaction-rules.md), so it can name a pixel on another
point's feature without changing the focused item. *Start cluster* puts the cluster on the bench focused and
raises Track View on it (`AppState::start_cluster_here`); its radius is the
node's own default patch radius in that image (`AppState::default_patch_radius`),
converted to the cluster stage's keypoint-frame units. *Add observation* adds
an unpinned `out` sighting at the clicked pixel, which its first evaluation
switches on when it clears the bars; on a track-stage track that pixel is its
keypoint, so the row reads from it and, once `in`, commits at it without a
*Fit* first, while on a cluster it is a seed. It greys while nothing is focused,
with *"No track is being edited: tick Edit in Track View, click a recent item
beside it, or double-click a Bench item in the Scene tree."*

---

## The Scene tree's Bench rows

The Bench group rows are one per item, by label with its `in` count, the focused
item drawn as a selected row, *Discard* on the secondary click
([`scene-graph.md`](scene-graph.md)).

- **Single click**: G1 of the interaction rules
  ([interaction-rules.md](interaction-rules.md)). It selects the node the row
  is under and does nothing to the bench, the node row's own pattern (click to select, double-click to act), so a
  pass of clicks down the tree pushes no versions.
- **Double-click** focuses the item, selects its node and brings Track View
  to the front, reopening it at its home when it is closed
  (`AppState::edit_bench_item_at`), with no version. The node is selected
  because Track View shows the selected node's bench. On an item already
  focused it writes no row: the gesture asked for the panel, and the panel is
  what it gets. On a track-stage item it also moves the 3D viewport onto the
  track's own point, the centre of its patch
  ([`scene-graph.md`](scene-graph.md) § "Tree rows").

**Every raise is applied after the dock is back in the state.** The frame swaps
the dock out of `AppState` while a tab body draws, so a raise from inside one
would land on the placeholder and be thrown away. The Scene tree keeps a
double-click for `SceneGraphPanel::take_bench_edit` and Image Detail keeps
*Start cluster* for `ImageDetail::take_cluster_start`, and `app.rs` drains both
after the `DockArea` call, beside the point gestures that carry *Edit on Bench*.
The Action Log's layout rows read `Raised Track View panel`, `Opened Track View
panel` and `Closed Track View panel`.

---

## Other panels

**The bench layers follow the box.** Image Detail's bench layer and the 3D
viewer's draw the focused item and nothing else, so with Edit clear neither draws
anything and none of their handles can be grabbed. That is what "no item is
being edited" means in the rest of the window. Image Detail's layer also
reads *Lock*, which the dock hands it beside the focused item; the 3D viewer's
does not, its handles being the patch's own.

---

## The wire

- `track_view` is the name `show_panel`, `hide_panel`, `screenshot` and
  `get_window_layout` use; `point_track` and `track_edit` are refused with the
  unknown-panel sentence, which lists the names that exist. The wire name is the
  title lower-cased by the panel-layout rule, and an alias would be a second name
  for one panel on a surface whose error message lists the names.
- **`unfocus_bench_item`** `{}` is the Edit box cleared. It pushes no version
  and names no reconstruction, since there is one focused item for the viewer;
  it answers with the item it unfocused and `changed`, and with nothing focused
  it is a no-effect reply, `changed: false`, and one row. It sits beside
  `focus_bench_item` in a listing.
- **`get_bench`'s `focused_item` can be `null` on a bench that has items.**
- **A track tool that names no track, with no item on that bench focused**, is
  refused with *"No item on bull's bench is focused. Name one with track, focus
  one with focus_bench_item, or put one on with create_bench_track or
  create_bench_cluster."*
- `create_bench_track` on a point already on the bench focuses that item,
  which is the Edit box's own rule, and pushes no version; a `label` other
  than the one the item has is refused, naming it.

The whole bench family is [`bench.md`](bench.md) § "The wire" and
[`mcp-server.md`](mcp-server.md).

---

## Testing

The panel is tested headless. A test draws it through egui's
`Context::run_ui` with no window, asks for the viewed track before each frame as
the dock does, and applies what the panel reports through the `AppState`
methods the dock calls, so one test covers a gesture and the step it leads to.
The body records what the table drew on every frame, not only under test, so an
assertion about a row reads the table the app draws. The hover views are pure
functions of the track, the observation and the photograph (`tile::context`)
that return the box, the keypoint and the projection in the picture's own
texels, so their geometry is checked without reading pixels off the screen.

- **The box, the empty state and the recent items strip**:
  [track_view/tests.rs](../../crates/sfm-explorer/src/track_view/tests.rs).
  These tests establish the rules of § "The Edit checkbox" and § "Transitions"
  that the box itself carries out: the mode follows the focused item, including
  a focus or an unfocus made outside the panel with no call into it in between;
  a tick over a point puts it on the bench in one version, and a second tick
  after a clear focuses the same item with no version; a clear writes one
  `Selection` row and no version, and the next frame shows the point in Viewed
  mode; a tick with no point selected goes back to the most recent item on any
  node, passing over a discarded one, and the hover text and the empty state
  name that item first; with nothing to go back to the box is greyed, its
  refusal names the three ways in, and a click on it reports nothing; and a busy node greys the box only over a point
  not on the bench. They also cover the three forms of the empty state's line
  and its *Go to Point...* button (§ "No point selected"), a deleted and an
  out-of-range point taking the empty state, a discard leaving Edited mode, a
  cluster drawn with the cluster headline, another point selected while editing
  drawn in Viewed mode with no version, and no box with no reconstruction. For
  the strip (§ "The recent items strip") they cover the order, the label cut in
  its middle, how many chips a width holds, a click focusing the item and
  selecting its node and origin with no version while a background task holds
  the node, a double-click on a chip focusing only the item its first click
  was on, every line of the hover text, a discarded item's chip hidden and
  brought back by the undo, and a chip keeping its place under its new label
  after a rename. A chip's patch is uploaded once and drawn from the same
  texture on the next frame, and a cluster with no template draws an empty
  slot and its hover text says the item is new. That `set_editing` reads a
  selected point the version at the cursor no longer holds as no point
  selected, as the box does, so that a tick goes back to the most recent item
  with no version rather than putting the missing point on the bench, is
  tested in [bench/tests.rs](../../crates/sfm-explorer/src/bench/tests.rs)
  § "The focused item".
- **The patch-file actions** (§ "The toolbar"): the Edited toolbar offers
  *Save Patch...* for the focused track and *Load Patch...* for the node, and
  the Viewed toolbar offers the same two for the shown point, in
  [track_view/body/tests.rs](../../crates/sfm-explorer/src/track_view/body/tests.rs)
  and
  [track_view/body/tests/viewed.rs](../../crates/sfm-explorer/src/track_view/body/tests/viewed.rs);
  a load into a bench is focused and is what the panel draws in Edited mode,
  in [track_view/tests.rs](../../crates/sfm-explorer/src/track_view/tests.rs).
  The files the two save modes write, the absence of a commit, the load's
  warnings and refusals, and the no-target, busy-node and view-only refusals are in
  [save_patch/tests.rs](../../crates/sfm-explorer/src/save_patch/tests.rs).
  The windowed `ui_basic` suite lists both buttons, enabled, in each mode.
- **The selection rules**:
  [bench/tests.rs](../../crates/sfm-explorer/src/bench/tests.rs) § "The
  selection rules". These tests establish the invariant of § "Transitions" for
  every gesture `AppState` decides rather than the panel: which selections keep
  the item focused and which unfocus it, with one `Stopped editing` row and no
  version; that a focus, every put, a clear and a discard select what § "Why each
  transition is the one it is" says they select, a focus of an item with no
  origin clearing the point and keeping a selected image of that node; that an item stays focused
  through the deletion of its origin, through a commit, which gives a duplicate
  its origin, and through the undo of that commit, with no point selected; that
  an undo past the put unfocuses and leaves the selection as it was; and the
  recent list's order, skipping and pruning. The same rules over the wire are
  in [mcp/tests/bench.rs](../../crates/sfm-explorer/src/mcp/tests/bench.rs).
  That a press on a bench-layer handle selects no point (§ "The selection and
  the focused item") is tested in
  [image_detail/tests.rs](../../crates/sfm-explorer/src/image_detail/tests.rs),
  for the ghost's centre over a feature of another point, and in
  [viewer_3d/tests.rs](../../crates/sfm-explorer/src/viewer_3d/tests.rs), for
  the dot, a corner and an edge.
- **Viewed mode**:
  [body/tests/viewed.rs](../../crates/sfm-explorer/src/track_view/body/tests/viewed.rs).
  These tests establish what § "One body in two modes" gives Viewed mode and
  withholds from it: the headings of Edited mode with *Verdict* in place of
  *Keep* and no *From*, no toolbar button and no *Lock*, and a click on a
  *Verdict* cell belonging to the row and stepping no verdict. They establish
  that each *Verdict* cell is the verdict the read-only bars give the row,
  tinted to match and naming the failing bar in its hover text, and `-`
  untinted on a row nothing has measured; that a drag of any of the five boxes
  recolours the readings and the *Verdict* cells and changes nothing else, with
  no version and no Action Log row; and that the bars survive a change of
  selection. They also cover the header and its summary, which a bench item
  shows at the track stage and not at the cluster stage, the go-to button, the
  infinity mark,
  the line under the header in both forms, the crop's pixel and feature index
  for a row put on by index, the evaluation state, a point with no patch
  patch frame (§ "A point with no patch frame"), a row click, which selects
  and reveals with no row selection, and a double-click, which asks for
  camera view.
- **The patch surface** (§ "The patch surface"):
  [track_view/body/tests/patch_surface.rs](../../crates/sfm-explorer/src/track_view/body/tests/patch_surface.rs).
  The pictures are built headless from hand-made rows: an included texel at
  the largest height is the ramp's red end, at minus that its blue end and at
  `0` its pale middle, with the scale that largest height; a flat measured
  surface is the middle throughout with a scale of `0`; an excluded texel is
  grey on the hatch's stripes and transparent between them. A view's overlay
  tints the included texels its bits leave out, leaves the others clear and
  hatches the excluded ones in black, and an image with no bits of its own
  sees every included texel. Whole frames on the demo node with a measured
  surface paint the scale and the *Visibility* box and give each drawn tile
  an overlay, none with the box cleared; with an unmeasured surface they paint
  `unmeasured` and no box; and on a node with no patch surfaces neither.
- **The masked-plane cells** (§ "The masked-plane cells"):
  [track_view/body/tests/masked_plane_cells.rs](../../crates/sfm-explorer/src/track_view/body/tests/masked_plane_cells.rs).
  A row's marks are built headless from hand-made cells of three a side: the
  keypoint's own pixel is drawn at the middle of the hover view's picture and
  positions on either side of it on opposite sides of the middle; the cell
  with no match and the `unseen` cell are not drawn; the classes give the
  marks; a member at the largest member height is the ramp's red end, at
  minus that its blue end and on the plane its pale middle, and an `off` cell
  beyond the scale is drawn at the end of its side; only the middle cell is
  of the patch's own square; the caption gives the scale and the matched
  count; and an observation with no row, or whose keypoint is not the row's,
  has no marks. Whole frames on a bench track of the demo scene draw the
  *Heights* heading and four empty cells before a step; after *Masked Plane
  Normal* they build marks for all four rows and each row draws its own in
  its *Heights* cell, the reference's each as far from the middle of its
  picture as its cell's centre is from the middle of the read square;
  hovering a row's *Heights* cell shows the tile's hover view with the
  cells' bullet, hovering its *Patch* tile shows that view without it, and a
  click on the *Heights* cell picks the row; in
  Viewed mode, with the item no longer
  focused, there is no *Heights* heading and no marks; after one sighting is
  moved that row alone draws none, and its empty cell has no hover view; and
  after *Grown Plane Normal* the heading stays and every cell is empty with no
  marks. [bench/tests.rs](../../crates/sfm-explorer/src/bench/tests.rs)
  checks what is kept and when it is handed out: one row per view of the fit
  with the keypoint it was read at, none after an Undo of the step, the same
  cells after the Redo, a moved sighting's row not given and given again
  after its Undo, and none after another step turns the patch; and
  [mcp/tests/bench.rs](../../crates/sfm-explorer/src/mcp/tests/bench.rs) the
  `masked_plane_cells` block of `get_bench_track`.
- **The view-direction term** (§ "View Direction", § "The picture of the
  view-direction term"):
  [track_view/body/term_picture/tests.rs](../../crates/sfm-explorer/src/track_view/body/term_picture/tests.rs)
  checks the picture's geometry at values computed by hand: where a direction is
  placed and which one is shaded there, the end of the scale, the hull, the
  colours and the strength of the disc, a tile's gain and a mark's text.
  [track_view/body/tests/view_direction.rs](../../crates/sfm-explorer/src/track_view/body/tests/view_direction.rs)
  draws the panel over the calibrated demo scene: the line against core's two
  numbers, each reason for no term, the whole line in the hover of a cut one,
  the marks placed by the rows' keypoints, the edited track's term against the
  one a commit would write, the picture opened by a click and kept open across
  tracks, the marks' shapes counted among the painted shapes, a mark's hover and
  clicks against its row's, the box greyed without *Colour Correction* or a term,
  each tile against the light *Colour Correction* maps times the gain of
  core's values, and a *Heights* cell whose marks are the same with both boxes
  ticked and whose hover view is the tile's as drawn. [mcp/tests/names.rs](../../crates/sfm-explorer/src/mcp/tests/names.rs)
  reads and presses all of it as widgets.
- **Colour Correction** (§ "Colour Correction"):
  [track_view/body/tests/colour_correction.rs](../../crates/sfm-explorer/src/track_view/body/tests/colour_correction.rs),
  on a bench track of the demo scene, whose photographs are given an
  exposure each, with the model a joint calibration of them finds, so the
  reference's record is far from the identity. The box starts clear and a
  click ticks it; then the reference's row uploads its tile as rendered, each
  other row of a calibrated image uploads the tile core's
  `tile_in_common_colour` maps at the positions of
  `view_tile_sample_positions` with each texel taken out through the
  reference photograph's `from_common_linear` where the reference view reads
  it, computed apart from the panel, which is neither the tile as rendered
  nor the tile in the common colour space, and the row of the image reset to not calibrated uploads the
  tile as rendered and carries the one `not calibrated` mark painted. Three
  pictures of one uniform surface whose photographs differ only by their
  records, with a vignetting that varies across them, come out within a
  level of each other and of the reference's picture once drawn in its
  colours. Ticking the box leaves every row's cells, checks, grids, verdict
  and hover texts and the panel's response as they were with it clear, on an
  evaluated track. With no image calibrated, and with only the reference's
  image not calibrated, it is greyed with its sentence, a click leaves it
  clear, and a tick held from before draws every tile as rendered and
  unmarked; a track whose bitmap is the render of no row, or that has none,
  gets the no-reference sentence. A model whose records are the identity on
  calibrated images draws every tile as rendered, and so does one whose
  camera also holds a calibrated response with a strong shoulder
  (coefficient `-2` to covered level 230), with no vignetting, on tiles
  with texels the response moves. With every camera's response the
  identity, each mapped tile is bit for bit what the arithmetic the panel
  used before the model had a response gives, the sRGB encode of each
  texel times the reference's gain, and `tile::in_reference_colour` gives
  that arithmetic's levels exactly on a picture read across two photographs
  with vignetting. Given a row of one camera and a reference photograph of
  another camera whose response differs, with records of zero and no
  vignetting, `tile::in_reference_colour` gives each texel decoded through
  the row's camera's response and encoded through the reference camera's,
  which is not the picture as rendered, where either camera's response on
  both sides gives the picture as rendered. With the shouldered response on the camera and the
  calibrated records, each other row uploads the tile computed apart from
  the panel through the row's record and the reference's
  `from_common_linear`, which differs from the sRGB-only mapping and from
  the mapping with the response left out on either side, and the
  reference's row uploads its tile as rendered; a version that changes only
  the camera's response, keeping the bench track's `Arc`, maps every tile
  again, into new textures, through the new response. On a bench track
  whose `Arc` each step keeps, starting from a model whose exposures are raised
  half a stop and the reference's a stop, clearing the box draws the tiles
  as rendered and ticking it again the same mapped textures; *Calibrate
  Colour Model* draws every row through the new records and none as before;
  *Drop Colour Model* draws every tile as rendered; and its undo the
  calibrated model's tiles again. *Set as reference* on another row draws,
  on the first frame after it, the new reference's row as rendered and every
  other row in its colours, and the check before drawing keeps the mapped
  tiles for the track they were mapped on and drops them for the same track
  with another reference. With the box ticked by a click, cleared by a
  click, the model calibrated again while it is clear and the box ticked by
  a third click, the frame of that click itself draws every row through the
  new model.
- **Edited mode and the table**:
  [body/tests.rs](../../crates/sfm-explorer/src/track_view/body/tests.rs).
  These tests establish the rest of § "One body in two modes", section by
  section:
  - § "The toolbar": no *Evaluate* button, and the evaluation state in the
    toolbar and the Status cells as the evaluation runs, lands and runs again,
    with core's refusal sentence for a bearing that has no patch frame; each
    normal entry asking for its own step and *Normal With Settings...*, after
    them, for the dialog and no step, all four greyed at the cluster stage;
    every entry of both rows at the same place, with the same widget id, before
    and after an evaluation lands, at both stages and at panel widths from 280
    to 1300 points; no item
    tabs, other items on the bench appearing nowhere in what the panel drew;
    *Lock* starting ticked and toggling with no version and no gesture
    reported, greyed at the cluster stage, where a click leaves it as it was;
    and held on by Surface Tiling Mode: ticked when the mode is ticked, left
    ticked by a click while the mode is on with a hover saying so, and left
    ticked, and clearable again, when the mode is cleared.
    With no item focused, Edited mode draws nothing.
  - § "The header": the summary's height the same for a bench track's short,
    absent and long readings at every width; the counts of kept, `out` and
    pinned rows, the Point ID
    printed once beside a renamed label, the index of a point that is gone,
    the ID the copy button copies, the `Bearing (...)` and `Position (` lines
    with the infinity mark on a bearing alone, and the track's own patch slot:
    empty before a fit, filled after it with the toolbar to its right,
    following the template at the cluster stage, opaque for a bitmap of one,
    three or four channels but transparent at a texel whose alpha is `0`, and
    not drawn for an all-zero bitmap; a bitmap
    kept only for judging drawn dimmed, its hover saying it is not the track's
    patch and a commit does not write it, and the hover of a bitmap the next
    render replaces saying so.
  - § "The thresholds": each box under the heading of what it judges and the
    two geometry search boxes above the table; the boxes showing the track's bars
    outside a drag and following a step, an undo, a redo and another item
    focused; a release pushing exactly one version and one row, with the bar
    where it was let go, which an undo takes back; no *Apply thresholds*
    button; each judged line coloured by its own bar, so a whole ZNCC can pass
    while its middle fails and the reverse; the readings no bar judges drawn
    plain (the degrees of *Proj. err*, the self-similarity middle, the status,
    the middle ZNCC with its bar off, a missing reading, an unmeasured row and
    a refused evaluation); the *Keep* tint matching what applying the bars
    gives an unpinned row, a drag leaving a pinned verdict as it was, a pinned
    `in` row against the bars tinted `out` with the failing bar in its hover
    text and turning `out` when unpinned, and of two sightings of one image that clear every bar, the one that
    loses the image tinted `out` with the image named; and the row that holds
    the reference, where unpinning it would move the bitmap, given no proposal,
    its hover saying the bars cannot yet say what they would propose, rather
    than that nothing has measured it.
  - The *Keep* column and § "Row gestures": the switch taking a click the row
    behind it does not, turning a kept row `out` and pinning the verdict it
    sets; the pin pinning and unpinning; *Unpin* in the switch's menu and the
    row's, where unpinning a row that is no longer pinned has no effect; the row menu unpinning every
    pinned row of a selection with the count in its label, while the switch's
    menu acts on its own row; the heading pin unpinning all, or pinning every
    row at its verdict as one version and one row that one undo takes back,
    with its hover text and accessible name in both states; the searches and
    their remedies in the row menu; *Accept walk* offered on exactly the rows a
    fit kept at their seeds and moving that keypoint to the walked pixel,
    pinned, in one version; *Set as reference* in the row menu on an `in` row
    with a keypoint, greyed on the held reference and absent on an `out` row,
    making the row the reference, from which the live evaluation after it
    renders the bitmap; unpinning the row that holds the reference, where the
    rule picks another row, logging that the verdicts wait for the new bitmap,
    after which the live evaluation renders from the pick and the pick is the
    reference; and a row click and double-click reporting the image and the
    pixel.
  - § "The observation table": the order of the columns, with *Heights*
    beside *Patch* in Edited mode, Viewed mode's headings being Edited
    mode's without *Heights* and *From*, each later column moved left into
    the room they leave, no heading's word running into the next heading's,
    and the heading size;
    one row per observation, in index order, a verdict set on a row staying
    under that observation's index, pinned; the cells following the stage; the
    ZNCC cell's `whole` and `mid` percent form and `-` for a missing middle; the
    Status cell's sentences, including the walk with and without its ZNCC; the
    *Reference* cell's pick, its cost ratio and word for each costliest term,
    the words for a row left out, the back-facing row's angle in its hover,
    an infinite cost and a radius not the row's own, the angle and pair ZNCC
    on every row, its
    hover readings with each penalty's band and scale, and `-` at the
    cluster stage and for a refused evaluation; the column's two marks,
    `reference` on the reference and `pick` on a pick that is not the
    reference, green for a reference the rule picks, red for one it does not
    with the pick grey, the pick alone for a track whose bitmap names no row
    or that has none, and the hover naming the other row and how to accept the
    pick; the track-stage *ZNCC* cell's blur-matched score against the stored
    bitmap, the plain one in the hover only, `100%` on the reference, `-` with the reason in
    the Status cell and the hover for a row with no score; the *ZNCC* hover
    drawing three tiles for a blurred row at the tile hover's third, the note
    in place of the blurred bitmap for an unblurred row, the bitmap alone on
    the reference, no picture on a row with no score, both scores in its
    table, and the blurred bitmap equal to the bitmap through core's kernel
    ([`tests/zncc_hover.rs`](../../crates/sfm-explorer/src/track_view/body/tests/zncc_hover.rs));
    after a fit, no
    *Bitmap* heading, exactly one row marked as the reference, the one the
    stored bitmap names, reading `100%`, and every other row scored; `out (2)`
    and `out` in the *Verdict* text; the *Zoom* cell's
    two significant digits, chosen after rounding, with both numbers printed
    where they agree; the self-similarity hover's table in its three units,
    each ellipse as major × minor axis and angle with no angle on a circle,
    the unit chosen, bare numbers under *scene units*, the `+` kept, scientific form under 0.001, degrees at infinity and
    `-` in the world row at the cluster stage, and the hover carrying exactly
    the ellipses of the row's measurement; and a long name cut in its middle,
    shown whole on hover while the row stays hovered.
  - The *Colour* column
    ([`tests/colour_residual.rs`](../../crates/sfm-explorer/src/track_view/body/tests/colour_residual.rs)):
    a photograph made a stop brighter read as about a stop above the prediction
    once the evaluation lands, and a row turned `out` no longer among the views
    counted; the cell's text and hover, inside its column; each reason for a `-`
    in the hover, one of them as the tooltip under the pointer; `-` on every
    row of a colour model with no calibrated image; and the order by the level
    over its uncertainty. There too, the fill of each mark of the picture of
    the view-direction term against core's values, a row that is `out` fainter,
    and yellow marks with no residual or no term; and, while an evaluation is
    on its way over rows that carry earlier residuals, a yellow mark whose name
    and hover say the residual is being evaluated, and which stop saying so in
    the same panel once it has failed. `term_picture/tests.rs`
    holds the fill's zero, its ends and the marks' texts.
  - The tiles and the crops: a tile on every row at both stages, a fresh row's
    cut around its seed; the track-stage tile re-anchored on each
    observation's keypoint, and kept as stored with no keypoint or where the
    keypoint's ray cannot meet the patch; a shrinking tile read from its mip
    level throughout and one that shrinks nothing identical to plain bilinear;
    the hover view holding the tile, or the crop, texel for texel in its middle
    third, with the dot on the observation's pixel and the projection mark at
    the row's reprojection error, which the crop's caption states, no mark at
    the cluster stage, and resting on
    one row showing that row's view alone while the row keeps its hover and its
    click; the crop square, every sample of the outline at least one pixel
    inside it, centred to within the rounding so the outline is less than two
    pixels from both edges along the longer side, its texels the photograph's
    own pixels, and its caption's two axes matching the projected edge
    midpoints at the track stage and the shape's columns at the cluster stage.
  - The reads through regions (`tests/region_reads.rs`): at the track stage,
    for the patch as it is, grown twelve times so that every row reads coarser
    levels, and grown and turned towards edge-on so that rows are drawn with
    the anisotropic sampler, and at the cluster stage, for the sightings'
    own shapes and for shapes grown and stretched so that their grids read
    coarser levels, each case first shown to differ from what level 0 alone
    or the bilinear sampler gives: over photographs of hashed pixels, every
    row's tile, crop and their hover views as whole frames upload them, through the
    panel's region pool and through a pool that holds nothing so that every
    read takes the photograph's tiles, equal the pictures `render_tile`,
    `sample_member_grid` and `sample_bilinear_u8` give from the whole
    pyramid, byte for byte, with four reads a row by the path the pool allows
    and nothing left in the pool; a row whose photograph has left the cache
    and whose header read finds no file draws *unreadable* in its tile and
    crop cells, with why on hover, while the other rows draw their pictures; a row whose
    photograph the cache does not hold draws its cells empty, with no failure,
    over three frames that ask for its layout once and decode nothing, and
    draws its pictures on the frame after the photograph lands, asking for
    nothing more; and a row whose photograph file cannot be read draws
    *unreadable* once its header read has run; and the hover views of a row
    whose photograph the cache has dropped since its tile and crop were drawn
    say *Loading the photograph…*, ask for its layout once, and are drawn
    once it is back. Each of these three takes about 0.2 s. Rows whose
    out-of-core photographs wait for their mipmaps, under a budget smaller
    than a photograph and one of 0, draw a spinner with *Building mipmap…*
    in their tile and crop cells and on the cell's hover, ask for no
    photograph tile and queue each photograph once, and once *Build
    mipmaps* has made the mipmaps draw no spinner and read their pictures
    with a few reads (0.1 s). In `tests.rs`,
    rows that say *unreadable* once their photograph's header read found no
    file, the read stepped by hand, draw their tiles and crops on the frame
    after the photograph lands (0.15 s). The crops
    themselves are held to the whole pyramid's in `patch_pictures/tests.rs`,
    at 1, 3 and 40 photograph pixels per texel, over outlines across photograph
    tile edges and the image's edges and corners, through the pool and through
    tiles.
  - The zoom (§ "The *Zoom* column says how much the patch magnifies the
    photograph"): the centre Jacobian of a fronto-parallel patch is diagonal at
    its width over `R`, the fallback 24 and not the tile's 64 texels; a patch
    turned in its plane carries the turn in the Jacobian's off-diagonal
    entries, signs included, and changes no zoom; a slanted patch gives a range
    of zooms; a tile whose middle is off the photograph has the zoom it has on
    it; a patch behind the camera or seen edge on has none; a keypoint moved
    off the projection gives exactly the re-anchored patch frame's Jacobian; 48
    px patch bitmaps give a Jacobian half the size and zooms twice as large as
    no bitmaps; and the cell prints the zoom with no photograph decoded.
  - The order of the rows (§ "The rows are ordered by a column"): increasing
    by image at the start; each heading's first click worst first or
    increasing as the table there says and a second click reversing it;
    *Keep* by the number of bars failed, *Colour* by the level over its
    uncertainty, *Zoom* by the mean zoom and
    *Reference* with the reference first and the pick next; a row with
    no key last both ways and ties in increasing order of image; and *Crop*,
    *Patch* and *From* ordering nothing.
  - The scrolling (§ "The table scrolls both ways"): a sideways wheel, in both
    the point and the line units egui reports, moving the rows, the headings
    and the threshold row together; a middle and a left drag over the rows and
    over the headings; and a drag begun on a switch moving nothing.
  - The selected image's row (§ "The selected image's row is outlined"), in
    [`tests/selected_row.rs`](../../crates/sfm-explorer/src/track_view/body/tests/selected_row.rs),
    over tracks of eight rows in a panel that shows a few of them: the outline
    and the scroll after a view is picked of the same point, of another and in
    the same image, in both modes; a row cut off, which is scrolled to, and one
    on screen, which is not; a scroll by hand that stands, over a put, a rename,
    a commit, its undo and *Edit* cleared too; a selection made while the panel
    is hidden; an image with no row, also once the track gains one; a click on a
    row cut off (and in `tests/view_direction.rs` one on a mark whose row is off
    screen); the sideways scroll kept; coasting ended; two sightings in one
    image; and the *Img* text clear of the outline, in line with its heading
    and *Thresholds*, in both modes.
    [dock/tests.rs](../../crates/sfm-explorer/src/dock/tests.rs) picks a view
    in the Colour Model tab while Track View is behind another tab.
- **Surface Tiling Mode**:
  [bench/surface_tiling/tests.rs](../../crates/sfm-explorer/src/bench/surface_tiling/tests.rs).
  These tests establish § "Surface Tiling Mode" over the real steps on the
  bench fixture, ending each step's task and settling the evaluation after it
  as the frames between would: the mode's duplicate is three versions and
  three rows in the order duplicate, unpin, drop, the drop waiting while the
  copy's evaluation is unsettled and then dropping the rows the thresholds
  turned `out`, the copy keeping only its `in` rows with none pinned and the
  original left as it was, and a step with nothing to do skipped; a duplicate
  whose thresholds turn every row `out` keeps them, with the refusal and the
  stop each a failed row; a move while the drop waits ends it and starts the
  move's sequence; dropping no row is a no-effect row and dropping every row
  is refused; a 3D viewer move
  starts a sequence only with the mode on and only when it changed the patch;
  a sequence runs Fit, Masked Plane Normal, Fit, the geometry search,
  Masked Plane Normal, Fit and Commit in that order with each step's own
  row and no failed row, the item still focused and seated on the point
  written; a second sequence on a duplicate replaces the point its first
  created; the search starts from the
  row the Fit rendered the bitmap from; a step waits while the evaluation is
  unsettled and starts once it lands; and a failed task, a refused starter, a
  refused commit, an unfocus, a version the sequence did not push and a second
  move each stop or restart it with the row saying so. The box itself, clear
  at start, no step when ticked and reporting the clear, and holding *Lock*
  on (ticking it, keeping it ticked, leaving it ticked when cleared), is in
  [body/tests.rs](../../crates/sfm-explorer/src/track_view/body/tests.rs); the
  dock applying the *Duplicate* button in the mode, a row the thresholds turn
  `out` dropped, an Image Detail patch edit starting the sequence in the mode
  and not with it off, an Image Detail edit of one sighting starting none,
  and the cleared box, in
  [dock/tests.rs](../../crates/sfm-explorer/src/dock/tests.rs); and Ctrl+D in
  the mode, with the same drop, in
  [app/tests.rs](../../crates/sfm-explorer/src/app/tests.rs).
- **The Scene tree**:
  [scene_graph/tests.rs](../../crates/sfm-explorer/src/scene_graph/tests.rs).
  These tests establish § "The Scene tree's Bench rows": a single click selects
  the node with no version; a double-click from either group focuses the item,
  selects the node and raises the panel with no version and one `Editing ...`
  row, and on the focused item writes no row; and the raise survives a
  double-click made while the dock is swapped out.
- **Layout and wire**: [`panel-layout.md`](panel-layout.md) § "Testing" (the
  stock grid, the retired names refused, the startup load of an old default
  file) and [`mcp-server.md`](mcp-server.md) § "Testing" (the panel name,
  `unfocus_bench_item`, the null `focused_item`). That the stock grid holds the
  tab exactly once is tested in
  [layout/tests.rs](../../crates/sfm-explorer/src/layout/tests.rs).
- **The windowed suite**,
  [tests/ui_basic.rs](../../crates/sfm-explorer/tests/ui_basic.rs): a real
  viewer refuses a `screenshot` of `camera_intrinsics`, which the stock grid
  keeps behind Track View, with a message naming "Track View". It does not test
  the box, since what the box decides is covered headlessly. On seoul_bull's
  ground truth, whose colour model is the identity, it finds *Save Patch...*
  and *Load Patch...* enabled and the *Colour Correction* box greyed and clear in
  both modes, and a click on *Normal With Settings...* opens its dialog.

---

## Non-goals

- **Showing a committed track and its bench copy side by side.** The panel shows
  one or the other in one layout; clearing and ticking Edit flips between them,
  and no flip is a version. A second Track View is not possible, since a panel is a
  singleton.
- **Listing the bench in the panel.** The Scene tree's two Bench groups are the
  list, per node, with the stage each item is at; the recent items strip holds
  only the last few items focused.
- **Acting on the track from a number beyond its verdicts.** The bars set the
  verdict of every unpinned row (§ "The Keep switch is the verdict"), and a
  pinned verdict stands against them; every other step on the track, a fit, a
  normal, a stage change, a split, a search or a commit, is made only when the
  person asks for it, by its own control or by turning Surface Tiling Mode on,
  whose sequence is those steps taken in a fixed order after a move the person
  made (§ "Surface Tiling Mode").
- **A second tile beside the first**, the cluster template and each member warped
  onto it side by side, and **the remaining searches**, both proposed in
  [`../drafts/sfm-explorer-track-editing.md`](../drafts/sfm-explorer-track-editing.md).
- **Keeping the SIFT index in step with the workspace.** An index is built when a step
  reads it or a person asks for it; the viewer does not watch the `.sift` files.
- **Editing the patch by hand in this panel.** The hand edits that move it are
  the two bench layers' handles and the wire's patch tools
  ([`bench.md`](bench.md) § "The wire").
- **Per-observation readings for a point with no patch frame** (§ "A point
  with no patch frame"); a projected outline of the viewed track in Image Detail or
  a figure of it in the 3D viewer, which would need its own way of reading as
  not editable; the stored bitmap's alpha channel as a tile; a per-row highlight of
  the track ray in the 3D viewer; and a positional uncertainty display.
