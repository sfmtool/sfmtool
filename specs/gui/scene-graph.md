# Scene Graph and Multi-Reconstruction Support

The viewer holds more than one reconstruction at a time. Several `.sfmr` files
load together as nodes of a scene graph, and a **Scene Graph panel** — a tree
view — is where they are browsed, toggled, transformed and selected. The point
is comparison: two or more reconstructions of the same scene sharing one 3D
space, each with its own transform, tint and visibility, so a reviewer can see
where they agree and where they do not.

Related specs: [architecture.md](architecture.md) (rendering pipeline
this extends), [cross-panel-hover.md](cross-panel-hover.md) (selection
and hover model this generalizes),
[camera-views.md](camera-views.md) (pick buffer),
[viewport-hud.md](viewport-hud.md) (global display controls).

---

## Motivation

Today the viewer holds exactly one reconstruction
(`AppState.reconstruction: Option<SfmrReconstruction>`, `state.rs`), and that
assumption runs through every layer:

- Selection and hover are bare `usize` indices into "the" reconstruction.
- The pick buffer encodes `8-bit entity tag | 24-bit index` with no
  reconstruction identity and a 16.7M index ceiling.
- `SceneRenderer` owns one point instance buffer, one frustum edge buffer, one
  thumbnail atlas, and single-valued derived scalars (`auto_point_size`,
  `scene_center`, `scene_radius`).
- A long tail of caches key by bare image index: `AppState::sift_cache` and
  the decoded photographs, `ImageBrowser::thumbnail_cache` (invalidated only by image
  *count*), `ImageDetail::loaded_image`, Track View's texture maps, and
  `SceneRenderer::bg_image_loaded_index`.
- `File > Open` replaces the loaded file wholesale.

Comparing solver runs, incremental vs. global solves, or pre/post-transform
outputs requires several reconstructions in one viewport at once — with a way
to see what is loaded, hide and show each one, and tell entities apart. That
structure is a scene graph, and it needs a panel of its own.

**Scale requirement:** the design must hold at the existing performance targets
*per reconstruction* — millions of points and tens of thousands of cameras —
multiplied by a modest number of simultaneously loaded files (design point:
2–8 typical, tens as the upper bound).

---

## Concepts and Data Model

### The scene graph

The scene is a two-level tree (with fixed group nodes one level below each
reconstruction):

```
Scene (root, implicit)
├── Reconstruction "run_a"        ← one node per loaded .sfmr
│   ├── Camera Intrinsics (2)     ← fixed group node, no eye
│   │   └── #0  OPENCV_FISHEYE  480×480  f 240.1  26 images
│   ├── Colour Model  243 of 243 images · leftover 0.21 stops  ← one row, no eye
│   ├── Camera Images (243)       ← fixed group node
│   │   ├── IMG_0001.jpg          ← per-image rows (virtualized)
│   │   └── …
│   ├── Points (1,204,551 · 12 at ∞)  ← fixed group node
│   │     Style [Dots|Squares|Patches]  ← the point style selector, only with patch data
│   │   └── ▸ selected: pt3d_a1b2c3_88231   ← the selection row only
│   ├── Annotations (6)            ← the stored annotations, when there are any
│   │   ├── Distance #0  ear to ear  12 cm  → 11.94 cm  −0.5%   ← the distances, then
│   │   └── Edge #0  ridge  3 vertices in 2 images              ← the edges
│   ├── Bench Points (2)           ← the bench's track-stage items, when it has any
│   │   └── pt3d_a1b2c3_88231  5 in   ← one row per item, the focused one marked
│   ├── Bench Clusters (1)         ← its cluster-stage items, likewise
│   │   └── IMG_0004@120,90  3 in
│   ├── Bench Annotations (2)      ← its annotation items, of either kind, likewise
│   │   ├── edge #0                ← in the bench's own order
│   │   └── distance #0
│   └── Index Files  1 of 2 current  ← the files that a bench search reads
│       ├── SIFT Index  1.2M descriptors  ← there or absent
│       └── Cluster Patches  3,412 clusters  ← likewise
├── Reconstruction "run_b"
│   └── …
```

This is deliberately *not* a general transform hierarchy — there is no
user-created nesting, grouping, or reparenting. Each reconstruction is a node;
its cameras and points are its children. A deeper hierarchy (rig groups, image
sequences, user folders) can be added later without changing the model below.

### Identity

```rust
/// Identity of one loaded reconstruction. Monotonically assigned per session,
/// never reused — so stale cache entries can never alias a new load.
pub struct ReconId(u32);

/// A camera/image within a specific reconstruction.
pub struct ImageRef { pub recon: ReconId, pub image: u32 }

/// A 3D point within a specific reconstruction.
pub struct PointRef { pub recon: ReconId, pub point: u32 }

/// A camera intrinsics record within a specific reconstruction.
pub struct CameraRef { pub recon: ReconId, pub camera: u32 }
```

All selection and hover state moves from `Option<usize>` to these typed refs:

```rust
pub selected_image:  Option<ImageRef>,
pub selected_camera: Option<CameraRef>,
pub selected_point:  Option<PointRef>,
pub hovered_image:   Option<ImageRef>,
pub hovered_point:   Option<PointRef>,
```

`selected_camera` is coupled to `selected_image` rather than independent of it:
selecting an image selects the camera it was taken through, and both fields are
written only through `AppState::select_image` and `AppState::select_camera`, so
no panel can leave one of them naming another image's lens. The rule is stated
exhaustively in [camera-intrinsics.md](camera-intrinsics.md) § "The
selection coupling", which owns it. Everything the recon-scoping rules below say
about the image and point selections holds for the camera selection too — it is
filtered by `ReconId` in exactly the same places.

There is still exactly **one** selected image and **one** selected point
globally — the cross-panel selection model of
[cross-panel-hover.md](cross-panel-hover.md) is unchanged; only the
key type widens.

### The node

```rust
pub struct SceneNode {
    pub id: ReconId,
    /// Display label: file stem, disambiguated with " (2)", " (3)"… on
    /// collision; "demo" for demo data, from its `demo.sfmr`.
    pub label: String,
    /// Source path. Every node the viewer makes has one, demo data included;
    /// None only for a test's node of a value built in memory.
    pub path: Option<PathBuf>,
    /// The reconstruction as a sequence of values with a cursor: the versions
    /// this node has been through and which one it shows. Reached through
    /// `edited()` (the value) and `recon()` (its base) -- see
    /// [document-model.md](document-model.md).
    pub history: History,

    // Per-node display state
    pub visible: bool,               // master eye for the whole node
    /// Whether pointer interaction (hover + click pick) reaches this node in
    /// the 3D viewport. Off = the node is display-only: overlay it as a
    /// reference without it stealing hovers and clicks from the node you are
    /// working with. Explicit selection from the Scene panel still works.
    pub interactive: bool,
    pub show_points: bool,           // group eyes
    pub show_camera_images: bool,
    pub show_points_at_infinity: bool,
    pub point_style: PointStyle,     // Dots | Squares | Patches; see "Point style"
    pub tint: NodeTint,              // Original | Tint(&'static TintColor)
}

impl SceneNode {
    /// The display transform: the similarity (uniform scale · rotation ·
    /// translation) mapping this node's native coordinates into the shared
    /// world space. Identity on load. Held on the version at the history's
    /// cursor and read-only here; see "Node Transforms and Alignment" below.
    pub fn transform(&self) -> &Se3Transform;
}
```

The renderer does not read `SceneNode` directly: each frame `app.rs` mirrors the
node's display state onto its GPU bundle as a `NodeDisplay`
(`NodeDisplay::of`): effective visibility, the three eyes under it, whether
its points with a surfel are drawn as surfels (`points_as_patches`, see "Point
style"), `interactive` and `tint`, and the display transform alongside them;
the draw loop and per-recon uniform write consult only the bundle.

`AppState` replaces its single slot with:

```rust
pub scene: Vec<SceneNode>,           // tree order = load order (reorderable later)
pub selected_recon: Option<ReconId>, // see "The selected reconstruction" below
pub solo: Option<ReconId>,           // see "Comparison Affordances" below
```

A node's GPU buffers are refreshed when the **base** of the value it shows is a
different one from the base they were built from, compared by pointer against
what the node's bundle recorded -- see
[document-model.md](document-model.md), "Change detection by identity". Closing
a node additionally enqueues a resource-release for its `ReconId` (see
Rendering).

**Effective visibility** of a layer in node *n* is the AND of four switches:
the global HUD Layers toggle (unchanged, now acting as a master switch across
all nodes), the node's `visible` eye, the scene's solo override (nothing soloed,
or *n* is what is soloed — see "Comparison Affordances"), and the node's
per-group eye. The Grid stays global-only.

The middle two are one question — *is this node drawn at all?* — and are
composed in exactly one place, `scene::is_visible(node, solo)`. `app.rs` folds
it into the `NodeDisplay::visible` it mirrors onto the bundle each frame, so the
draw loop and the bounds union read a single flag; the stats overlay calls the
same function. Nothing else is allowed to spell the rule out again.

### Point style

Dots, squares and patches are three ways of drawing the same 3D points, so a
node has one **point style**, `PointStyle::Dots`, `PointStyle::Squares` or
`PointStyle::Patches`, rather than a layer for each. The Points eye, and the
HUD's Points checkbox over every node, decide whether the points are drawn;
the style decides how. There is no style that draws a point twice.

- **Dots** draws every point as a round splat
  ([point-cloud-rendering.md](point-cloud-rendering.md)).
- **Squares** draws each point that has a patch as its flat, textured square,
  its surfel ([patch-rendering.md](patch-rendering.md)), and every point
  without one as a dot. A point has a patch when the node's patch atlas packed
  a surfel for it: a nonzero row of `patch_u_halfvec_xyz` and a bitmap row
  with a texel that carries colour, its alpha above `0` (an all-zero bitmap
  row is how a point with no stored patch is written; see
  [patch-rendering.md](patch-rendering.md)).
- **Patches** draws each point that has a patch as its patch: a finite point
  whose [patch surface](../formats/sfmr-file-format.md#patch-surface-optional-version-18)
  is measured as that surface, ray-marched
  ([patch-rendering.md § Measured patch surfaces](patch-rendering.md#measured-patch-surfaces)),
  and every other patch as its square, as Squares draws it; every point without
  a patch as a dot. On a node with no measured patch surface Squares and
  Patches draw the same.
- Under Squares and Patches, a node with no patch data, such as one an edit has
  removed it from, draws every point as a dot, and so does every node while
  the HUD's patch opacity is 0, because a surfel at no opacity would show
  nothing yet still write depth and pick ids.
- **A node starts in the style its file draws best**: Patches when the file
  carries patch frames and bitmaps (`SceneNode::has_patch_data`), Dots
  otherwise (`PointStyle::for_reconstruction`, when the node is made). An edit
  never changes the style: a conversion that adds patch data leaves the node in
  Dots until the style is chosen.
- **The names on the wire** are `"dots"`, `"squares"` and `"patches"`
  (`PointStyle::wire_name`). `"patches"` names the style that draws each patch
  as fully as the node's data describes it, so a file with no measured surface
  still opens as `"patches"`, and a caller that set `"patches"` to see textured
  patches sees them, with any measured surface drawn as that surface; a caller
  that wants every patch flat asks for `"squares"`.
- **The Scene panel's Dots/Squares/Patches selector, under the Points row,**
  shows on a node with patch data, the only kind on which the styles draw
  differently, and on no other; the wire's `set_reconstruction_display` takes
  `point_style` on any node. A change is logged as `Point style of <label>:
  Squares`, with the selector's word.
- **The HUD's Patches section** (opacity, size, edge cutoff) is drawn while
  some node draws patches, its style Squares or Patches and its patch data
  present (`SceneNode::draws_patches`), since its sliders govern nothing
  otherwise. It governs the measured surfaces as it governs the squares.

A point drawn as its surfel is still the point: a click on the surfel picks it,
the Track Table filter's dimmed draw dims it, and the eraser brush's reds tint
it. Selection, hover and the viewport's call-out (the points a camera being
moved observes) show as an outline the surfel draws along its edge in the
highlight colour, the selection's yellow or the hover's cyan, and the point has
no dot in any of those states either. Seen from behind, a highlighted surfel
draws the outline alone, and where other geometry hides the outline it is drawn
over that geometry at reduced opacity
([patch-rendering.md](patch-rendering.md#picking-hover-selection)).

The two passes agree through two values. `NodeDisplay::points_as_patches` is
the style (Squares or Patches) composed with the opacity in one place
(`NodeDisplay::of`): the patch
pass draws a node only while it is on (`ReconResources::draws_surfels`, with the
Points eye), and it reaches the point shader as the per-recon uniform of the
same name. Which points have a surfel is a bit in the point buffer's mask word,
`MASK_HAS_SURFEL`, set from the atlas's own slot map
(`SceneRenderer::mark_points_with_surfels` after the patch upload, and the mask
writer on every entry it writes after that), so a point whose patch the upload
could not pack, past the GPU's atlas limit, keeps its dot. The point shader
leaves out the splat of a point whose word carries the bit while the uniform is
on. Which of the two patch styles is in force is a third value,
`NodeDisplay::patch_surfaces` (Patches), which reaches the patch shader as the
per-recon uniform of the same name: it decides whether a measured patch is
drawn by the march or as its square, and nothing about which points have a
dot.

**Interactivity** is a separate per-node switch (`interactive`, default on),
following the Blender-outliner eye/cursor pairing. With it off, the node's
entities stop producing pick results in the 3D viewport — no hover highlight,
no hover overlay text, no click selection, no accidental double-click into its
cameras — while remaining fully rendered. The scope is deliberately
*pick-based interaction only*:

- **Explicit selection still works**: clicking the node's rows in the Scene
  panel, and `[` / `]` stepping, can still select the node and its images —
  the tree is the control surface, so a display-only node can always be
  deliberately inspected.
- **Alt+click depth targeting still works** on its geometry: the orbit target
  comes from the depth readback, not the pick ID, so a reference node remains
  navigable "terrain" even when non-interactive.
- Outbound highlights (e.g. a browser-thumbnail hover brightening one of its
  frustums) are unaffected — the toggle gates what the node *captures*, not
  what it displays.

The intended workflow: overlay a reference reconstruction, switch its cursor
off, and work with the primary one without the reference stealing picks.

### The selected reconstruction

Selection gains a third, coarsest level: alongside the selected image and the
selected point there is a **selected reconstruction**
(`selected_recon: Option<ReconId>`). UI that is inherently sequence- or
file-shaped and cannot meaningfully show several reconstructions at once — the
Image Browser strip, animation playback, `,` / `.` camera stepping — follows
it, exactly as Image Detail follows the selected image and Track View follows
the selected point. This matters most when the loaded reconstructions have
*different image sets*: the strip shows the selected reconstruction's own
sequence, never a merge.

Rules:

- Selecting an image or point anywhere selects its owning reconstruction.
- Clicking a reconstruction row in the Scene panel selects it directly. If the
  current image/point selection belongs to a different node, it is cleared —
  the invariant is that **all finer selection state lives inside the selected
  reconstruction**, so no two panels ever show different files' selections.
  Hover is exempt: it is transient and may touch any visible node.
- The selected reconstruction is marked in the Scene panel (bold label +
  accent bar) and named in the Image Browser's header.
- `[` / `]` step the selected reconstruction back/forward in tree order — the
  reconstruction analogue of `,` / `.` for images (handled alongside them in
  `viewer_3d/input.rs`). When an image is selected — and especially in camera
  view — stepping carries the selection to the **same-named image** in the new
  reconstruction when one exists (selection, and camera view, follow it;
  camera view is left when that image has no pose,
  [camera-views.md](camera-views.md) § "Viewing camera N (common operation)");
  otherwise the finer selection clears per the invariant above. Flipping
  `[` / `]` while looking through a camera is the core comparison move: same
  photo, two solves. An active **solo** travels with the step (see "Comparison
  Affordances"), which sharpens the same move to one reconstruction on screen at
  a time.
- Closing the selected node falls back to selecting the first remaining node;
  an empty scene means no selection (panels show their existing empty-state
  text).

`compare_track_images` and frustum track-highlighting operate within the
reconstruction that owns the selected/hovered point; tracks never span
reconstructions.

---

## Scene Graph Panel

A fifth dock tab, `Tab::SceneGraph`, title **"Scene"**. Default layout: a new
left split of the root (~18% width), with the existing 3D Viewer / Image
Detail / Track View / Image Browser arrangement to its right. Like the other
tabs it can be re-docked freely and closed, and **Panels ▸ Scene** brings it
back ([panel-layout.md](panel-layout.md)).

### Tree rows

The tree is drawn with `egui::collapsing_header::CollapsingState` with
explicit IDs (the viewport HUD's pattern, `viewer_3d/hud.rs`) — *not*
`CollapsingHeader` — so expansion state is addressable and testable. Rows are
fixed-height for virtualization.

**Reconstruction row** — `[▸] [👁] [S] [🖱] ▪ run_a 1.2M pts · 243 imgs · 2 cams`
- Expand triangle, visibility eye (node master), solo toggle, interaction cursor
  toggle (`interactive` — greyed when off), tint swatch, label, compact counts.
- All three glyph toggles carry **explicit ids** rather than egui's auto ids: an
  auto id is a count of what was allocated before the widget, so anything added
  to the row ahead of it would move the hover/click state of everything after.
- A **leading `*` on the label while the node is dirty** -- `*run_a` -- which is
  true when its cursor is not at the version the disk holds
  (`SceneNode::is_dirty`, [saving.md](saving.md)). It rides on
  the label rather than taking a column, since it is a fact about the value the
  label names.
- Bold + accent bar when selected. The row's gestures follow the interaction
  rules ([interaction-rules.md](interaction-rules.md)). Click: G1, select this
  reconstruction. Double-click: G2 for a set of things and G4, zoom-to-fit this node.
- Everything past the two toggles is **one click target spanning the row** —
  the name, the gap, the counts — carrying select, zoom-to-fit and the context
  menu alike, under an explicit id rather than an auto-generated one (egui keys
  a popup's open state on the widget id, and an auto id shifts with whatever
  was laid out before it). Its contents are drawn non-interactive on top:
  `Label::selectable(false)` on both texts, because egui's default
  `selectable_labels` gives a bare label `Sense::click_and_drag()` for text
  selection, and a label drawn after the row would win every pointer hit that
  landed on a glyph — leaving the name the one part of the row that answered
  nothing. The accent bar's width is reserved on every row whether it is
  painted or not, so the name does not shift as the selection moves.
- **Hover text: the `.sfmr` the node came from**, spelled in full, on that
  row-wide target so it comes up over the name as well as over the gap. The
  label is the file's stem and the window title is its name, and neither says
  which directory, the question that arises the moment two runs of one capture
  are loaded together. A node that came from no file says
  *"This reconstruction came from no file."*, the vocabulary `File > Save`'s own
  refusal uses ([saving.md](saving.md)).
- Context menu (G3): `Select`, `Zoom to Fit`, `Align to ▸` (one entry per other
  loaded node — see "Node Transforms and Alignment"), `Reset Transform`,
  `Bake Transform`, `Scale to Median Measurement...`, `Tint ▸` (Original /
  palette of distinguishable colors),
  `Bundle Adjust...`, `Retriangulate All Points ▸` (All Observations /
  Consensus), `Refit All Points`, `Refine All Normals ▸` (Grown Plane / Masked
  Plane / With Settings...), `Fill Surface Gaps...`, `Expand All Track Views...`,
  `Prune Covered Observations...`, `Build Patch Cover...`, `Add Images...`,
  `Sort Images by Name`,
  `Switch SIFT Extraction to sfmtool` (only on a node that records another feature tool),
  `Convert to Embedded Patches`, `Convert to Patch Surfaces`, `Drop Patch Surfaces`,
  `Calibrate Colour Model...`, `Calibrate Images Not Calibrated...`, `Drop Colour Model`,
  `Close`. The menu is the viewer's longest, about 670 points high, which is more than the
  window's minimum height of 600. In a window it does not fit, it is as high as the window
  and its entries scroll, under a wheel, a trackpad or the scroll bar at its right edge,
  so every entry can be reached; in a window it fits, it is drawn whole with no
  scroll bar (`context_menu::scroll_to_fit`). While a camera model proposal is
  open on the node ([edits/switch-camera-model.md](edits/switch-camera-model.md)),
  the entries that edit it (`Reset Transform`, `Bake Transform`,
  `Scale to Median Measurement...`, `Bundle Adjust...`,
  `Retriangulate All Points`, `Refit All Points`, `Refine All Normals`,
  `Fill Surface Gaps...`, `Expand All Track Views...`,
  `Prune Covered Observations...`, `Build Patch Cover...`, `Add Images...`,
  `Sort Images by Name`,
  `Convert to Embedded Patches`,
  `Convert to Patch Surfaces`, `Drop Patch Surfaces`, `Calibrate Colour Model...`,
  `Calibrate Images Not Calibrated...`, `Drop
  Colour Model`) are greyed with *"Apply or cancel the camera
  model proposal first."*, after a busy node's sentence; `Close` applies the
  proposal first.
  **`Solo` is not in the menu** — it is the row's `S` (see "Comparison
  Affordances").
- **`Scale to Median Measurement...`** scales the node to a physical unit by
  the median of the factors its stored distance measurements imply, as the
  node's next version, and declares the unit
  ([edits/scale-to-median-measurement.md](edits/scale-to-median-measurement.md)).
  It acts on the node the menu was opened on, not on the selection, and opens a
  dialog that asks for the unit and shows how well the measurements agree, so
  the panel reports it as `SceneGraphResponse::scale_to_median_measurement` and
  `dock.rs` answers with `AppState::open_measurement_scale`. It sits directly
  under `Bake Transform` because, like the bake, it writes a similarity into
  the node's own numbers as one version: the four entries of that group set where
  a reconstruction is and how large. Unlike the bake it leaves the 3D view where
  it is, so the scene is drawn larger or smaller and `Z` frames it again. It is
  greyed with the reason on a busy node, under a camera model proposal, on a
  version that stores no distance measurement, and where no measurement gives
  a factor in any unit; past the busy and proposal sentences, the gate is
  `measurement_scale_prompt::refusal`, which the edit and the wire ask too.
- **`Bundle Adjust...`** refines every pose and point of the node against its
  observations, as the node's next version and on a worker thread
  ([edits/bundle-adjust.md](edits/bundle-adjust.md)). It acts on the node the
  menu was opened on, not on the selection, and opens the dialog that asks,
  camera by camera, whether its focal length and lens distortion are released
  before anything runs, so the panel reports it as
  `SceneGraphResponse::bundle_adjust` and `dock.rs` answers with
  `AppState::open_bundle_adjust`. It heads the whole-reconstruction edits
  because it is the widest of them: it moves the cameras as well as the points
  the entries under it re-read. It is **live only on a node whose observations
  carry a pixel, some of whose images carry a pose, and that nothing is running
  on**, and greyed with the reason otherwise. How many cameras the posed images
  use is not a reason, since the adjustment solves each of them. Past the busy
  sentence, the gate is `bundle_adjust_prompt::refusal`, which the operation
  itself also asks, so the entry and the edit cannot disagree about when the
  adjustment can run.
- **`Retriangulate All Points ▸`** re-solves every point of the node from its own
  observations, at the poses and the lenses the value already holds, as the
  node's next version and on a worker thread
  ([background-tasks.md](background-tasks.md),
  [edits/retriangulate-point.md](edits/retriangulate-point.md)). A submenu of
  the two fits: `All Observations` reads every observation of each point, and
  `Consensus` reads those a majority of its track agree on, keeps every
  observation and selects one that disagrees
  ([edits/retriangulate-point.md](edits/retriangulate-point.md) § "The
  consensus fit"). It moves no
  camera and no lens, deletes no point and creates none, so every index still
  means what it meant unless a point edit is pending, whose deleted slots close
  up first ([document-model.md](document-model.md) § "Two kinds of edit"). It
  is **live only on a node whose observations carry a
  pixel, some of whose images carry a pose, and that nothing is running on**,
  and greyed with the reason otherwise, as a plain item rather than a
  submenu, as `Refine All Normals ▸` is. Images taken through different cameras
  are not a reason, since each observation is solved through its own image's
  camera. The gate is `state::edits::retriangulate_refusal`, which the wire's
  `retriangulate_all_points` and the operation itself also ask, so the greyed
  entry and a call that asks anyway give one answer.
- **`Refit All Points`** fits every point of the node to the render of its
  reference observation, as Track View's *Fit* does for one track with every
  observation kept, and commits it, as the node's next version and on a worker
  thread ([background-tasks.md](background-tasks.md),
  [edits/refit-all-points.md](edits/refit-all-points.md)). Where
  `Retriangulate All Points` re-solves each point from the keypoints it has,
  this reads the keypoints again from the photographs first, so it sits
  directly under it. It acts on the node the menu was opened on, moves no
  camera and no lens, deletes no point and creates none, and reads every
  photograph the points observe. It is **live only on a node whose
  observations carry inline keypoints, whose points carry a patch frame, some
  of whose images carry a pose, and that nothing is running on**, and greyed
  with the reason otherwise; the sentence for a `sift_files` node names
  `Convert to Embedded Patches`. The gate is `state::edits::refit_refusal`,
  which the wire's `refit_all_points` and the operation itself also ask.
  Whether every photograph can be read and whether the noise level can be
  measured are not asked by the gate, which runs every frame the menu is open;
  the operation refuses both on the worker.
- **`Refine All Normals ▸`** turns the patch of every finite point of the node
  to its grown-plane normal (the `Grown Plane` entry) or its masked-plane
  normal (`Masked Plane`), or by the step and the settings chosen in a dialog
  (`With Settings...`), as Track View's *Grown Plane Normal* or *Masked Plane
  Normal* does for one track with every observation kept, and commits it,
  as the node's next version and on a worker thread
  ([background-tasks.md](background-tasks.md),
  [edits/refine-all-normals.md](edits/refine-all-normals.md)). It renders each
  patch bitmap again, moves no camera, no lens, no point's centre and no
  keypoint, skips points at infinity,
  deletes no point and creates none, and reads every photograph the points
  observe. It sits directly under `Refit All Points`, which moves each point
  and keeps the way it faces where this turns each patch and keeps its centre.
  It is greyed for the refit's reasons in the refit's order, in the op's
  sentences, as a plain entry rather than a submenu, as `Align to` is;
  the gate is `state::edits::op_refusal`, which the dialog, the wire's
  `refine_all_normals` and the start of the run also ask. Whether every
  photograph can be read is not asked by the gate; the operation refuses it on
  the worker. A run that writes no point makes a version that holds the same
  reconstruction, labelled with what the run found.
- **`Fill Surface Gaps...`** adds a measured patch, a fill-in, between each pair
  of the node's neighbouring patch surfaces that look like one surface and
  overlap little, as new points after the node's own, as the node's next
  version and on a worker thread
  ([background-tasks.md](background-tasks.md),
  [edits/fill-surface-gaps.md](edits/fill-surface-gaps.md)). It moves and
  removes nothing, skips points at infinity, and reads every photograph the
  points observe. The entry opens a dialog of the run's settings, the property
  sheet of the params of the op Fill Surface Gaps ([../ops.md](../ops.md)), whose
  `Run` starts the run. It sits
  directly under `Refine All Normals`, whose `Masked Plane` measures the
  patch surfaces it reads. `show_op_entry` draws it, so its name and hover text
  are the op's. It is greyed for the refit's reasons in the
  refit's order and then on a node that holds no patch surfaces, in the op's
  sentences, the last of which says to convert the reconstruction and refine its
  normals first; the gate is `state::edits::op_refusal`, which the dialog,
  the wire's `fill_surface_gaps` and the start of the run also ask. A run that
  writes no fill-in makes a version that holds the same reconstruction,
  labelled with what the run found. The run's report stays with the version it
  makes, and the Action Log's entry names the fill-ins that agree worst with
  their neighbours.
- **`Expand All Track Views...`** adds to every point of the node an
  observation in each image that sees its patch and that its track's
  thresholds take in, as Track View's *Geometry Search*, descriptor search
  and *Commit* do for one track with every observation kept, as the node's
  next version and on a
  worker thread ([background-tasks.md](background-tasks.md),
  [edits/expand-all-track-views.md](edits/expand-all-track-views.md)). It
  removes and moves no observation and moves no point and no camera, and
  reads the photograph of every image and, where that source is switched on,
  the SIFT index the workspace has of the node's images. The entry opens a dialog of
  the run's settings, the property sheet of the params of the op Expand All Track
  Views ([../ops.md](../ops.md)), whose `Run` starts the run. It sits directly under
  `Fill Surface Gaps...`, which adds points where this adds observations. It is the entry
  `show_op_entry` draws for an op, as the ones above and below it are, so its name and hover text are
  the op's. It is greyed for the refit's reasons in the refit's order, in the op's
  sentences; the gate is `state::edits::op_refusal`, which the dialog, the wire's
  `expand_all_track_views` and the start of the run also ask. A run that adds no
  observation makes a version that holds the same reconstruction, with its pending
  edits merged where it has any, labelled with what the run found.
- **`Prune Covered Observations...`** retires every observation of the node a
  finer tracked one covers in the same photograph, and drops the points left
  with too few, as the node's next version and on a worker thread
  ([background-tasks.md](background-tasks.md),
  [edits/prune-covered-observations.md](edits/prune-covered-observations.md)),
  at the settings of the dialog it opens. It re-solves nothing and moves
  nothing; the surviving points are renumbered,
  so the panel caches for the node are dropped when the version lands. It sits
  directly under `Expand All Track Views...`, after the three entries that
  re-read the points and the two that add to them, because it is what a
  reviewer uses after them. It is the entry `show_op_entry` draws for
  an op that `AppState::start_op` runs ([../ops.md](../ops.md) § "The
  surfaces"), so its name and hover text are the op's. It is **live only
  on a node whose points carry a patch frame, whose observations carry a pixel,
  that has a posed image, and that nothing is running on**, and greyed with the
  reason otherwise. The reason is the op's own, asked by
  `state::edits::op_refusal`, which the dialog, the wire's
  `prune_covered_observations` and the start of the run also ask, so the greyed
  entry and a call that asks anyway give one answer. A prune that finds nothing
  covered makes a version that holds the same reconstruction, with its pending
  edits merged where it has any, labelled with what the run found.
- **`Build Patch Cover...`** replaces every point of the node with the patches of a patch
  cover, a few patches, each as large as the photographs agree on one surface, that
  together cover what they can of the photographs, as the node's next version and on a
  worker thread ([background-tasks.md](background-tasks.md),
  [edits/build-patch-cover.md](edits/build-patch-cover.md)), at the settings of the
  dialog it opens. The cameras and images stay as they are, and Undo brings the points
  back. It is the entry `show_op_entry` draws for the op Build Patch Cover
  ([../ops.md](../ops.md)), and sits directly under `Prune Covered Observations...`, the
  last of the entries that read the points, since it replaces every one. It is greyed for
  the refit's reasons in the refit's order, in the op's sentences.
- **`Add Images...`** adds photographs of the node's workspace to it as images
  without poses, as the node's next version and on a worker thread
  ([edits/add-images.md](edits/add-images.md)). It acts on the node the menu
  was opened on, and opens a dialog that lists the photographs in the node's
  image directories it does not hold, each with the camera it would be read
  through, so the panel reports it as `SceneGraphResponse::add_images` and
  `dock.rs` answers with `AppState::open_add_images`. It sits above
  `Sort Images by Name`, since it appends the images it adds. It is greyed with the reason on a
  busy node, under a camera model proposal, and on a rig node, a `sift_files`
  node and a node with no workspace directory, in the core edit's words; past
  the busy and proposal sentences, the gate is `add_images::node_refusal`,
  which the wire's `add_camera_images` and the step itself also ask.
- **`Sort Images by Name`** puts the node's images in the image name order, as
  the node's next version and on the GUI thread, every image keeping what it
  carries and taking the index its name gives it
  ([edits/sort-images.md](edits/sort-images.md)). It acts on the node the
  menu was opened on, so the panel reports it as
  `SceneGraphResponse::sort_images_by_name` and `dock.rs` answers with
  `AppState::sort_images_by_name`. It sits directly under `Add Images...`,
  which appends the images it adds after the others. It is greyed
  with the reason on a busy node, under a camera model proposal, on a rig node
  in the core edit's words, and on a node whose images are in that order
  already; the gate is `state::edits::sort_images_refusal`, which the wire's
  `sort_camera_images_by_name` and the edit itself also ask.
- **`Switch SIFT Extraction to sfmtool`** names the `sfmtool` feature tool, with its
  default options, in the workspace definition the node holds, as the node's next
  version and on the GUI thread
  ([index-files.md](index-files.md) § "Switching the SIFT extraction"). It is drawn
  **only on a node that records another feature tool**, whose features no step of the
  viewer extracts, and it extracts nothing itself: the first step that needs the `.sift`
  files makes them. The panel reports it as `SceneGraphResponse::switch_sift_extraction`
  and `dock.rs` answers with `AppState::switch_sift_extraction`. It is greyed with the
  reason on a busy node, under a camera model proposal, and on a node whose
  observations are `.sift` feature indexes; the gate is
  `sift_files::switch_sift_extraction_refusal`, which the wire's
  `switch_sift_extraction_to_sfmtool` and the edit itself also ask.
- **`Convert to Embedded Patches`** runs the `sift_files` → `embedded_patches`
  conversion as the node's next version, on a worker thread
  ([background-tasks.md](background-tasks.md)): a `(u, v)` frame per point from
  its mean viewing direction, 15 feature sizes edge to edge as in
  `sfm xform --to-embedded-patches`, each observation's `.sift` keypoint carried
  inline, each image's identity hash read from the `.sift` metadata, and a
  render-only pass that renders the patch bitmaps from readable photographs, with no photometric
  adaptation
  ([sift-to-patch-reconstruction.md](../core/patch/sift-to-patch-reconstruction.md)).
  It is **live only on a node whose observations are `sift_files` and that
  nothing is running on**, and
  greyed with the reason otherwise: *"‹label› is already an embedded_patches
  reconstruction."*, or the busy sentence every other edit of a locked node is
  refused with. The gate is `state::edits::convert_refusal`, which the wire's
  `convert_to_embedded_patches` and the operation itself also ask, so the greyed
  entry and a call that asks anyway give one answer. The test is the observation
  source and not `SceneNode::has_patch_data`: that answers the narrower question
  of whether the node also carries the reference bitmaps the surfel renderer
  textures a patch with. The conversion produces them when photographs are
  available, so the point style selector under the Points row appears after one in that
  case, with the node still in the Dots style.
- **`Convert to Patch Surfaces`** and **`Drop Patch Surfaces`**, directly under
  `Convert to Embedded Patches`, put the node into the patch surface mode and
  take it out, each as the node's next version on a worker thread
  ([background-tasks.md](background-tasks.md)), since each is a pass over every
  point and the drop renders
  ([../core/reconstruction/patch-surface.md](../core/reconstruction/patch-surface.md)).
  The conversion (`SfmrReconstruction::to_patch_surfaces`) gives every point an
  unmeasured patch surface at the stored bitmaps' resolution, or 24 without
  them: each patch is still its flat square, and `Refine All Normals ▸ Masked
  Plane` then stores the surface it measures for each point it turns. The drop
  (`drop_patch_surfaces`) discards every patch surface, measured ones
  included, and renders each measured point's bitmap and colour and reads its
  observation readings again on its flat square, from the photographs of the
  images the node's points observe, which it reads only where the node stores
  bitmaps or readings. Where one of those photographs cannot be read, it drops
  the bitmap column, keeping the reference observations, and clears those
  points' readings instead, as Convert to Embedded Patches keeps no bitmaps
  where it can read no photograph. Both can be cancelled. Every point keeps its
  index, so the row map is the identity after any pending point edits are
  folded in, and the bench is carried along; an undo puts back the surfaces,
  bitmaps and readings the version before held. The Action Log rows read
  *"Converted ‹label› to patch surfaces: 280 points unmeasured, 24x24 texels"*
  and *"Dropped the patch surfaces of 280 points of ‹label›, discarding 31
  measured surfaces; those points' bitmaps and readings were rendered again on
  the flat square"*, the last clause reading *"; with no photographs to render
  from, the patch bitmaps were dropped and those points' readings cleared"*
  when they were cleared, and absent when nothing was measured or the node
  stores neither bitmaps nor readings. The conversion is **live only on a node
  with patch frames and no patch surfaces**, greyed otherwise with *"‹label›
  has no patch frames for a patch surface to be stated against. Convert it with
  Convert to Embedded Patches first."* or *"‹label› already holds patch
  surfaces."*; the drop is **live only on a node that holds patch surfaces**,
  greyed otherwise with *"‹label› holds no patch surfaces."*; both after the
  busy and proposal sentences. So the pair shows which mode the node is in.
  Both are ops of `sfmtool-ops` ([../ops.md](../ops.md#the-ops)), which the
  entries and the wire's `convert_to_patch_surfaces` and `drop_patch_surfaces`
  run through `AppState::start_op`, and the gate is `op_refusal`, which each of
  them and the start ask. `get_scene`'s `patch_surfaces` reports the mode
  ([mcp-server.md](mcp-server.md)).
- **`Calibrate Colour Model...`**, **`Calibrate Images Not Calibrated...`** and
  **`Drop Colour Model`**, directly under `Drop Patch Surfaces`, replace the
  node's colour model, each as the node's next version on a worker thread
  ([edits/calibrate-colour-model.md](edits/calibrate-colour-model.md),
  [edits/drop-colour-model.md](edits/drop-colour-model.md)). The first two each open a dialog of
  their settings. The first calibrates it jointly from every photograph the points observe, the second
  calibrates only the images the model holds as not calibrated against its
  calibrated records, and the third resets it to the identity model. No point
  moves, so the row map is the identity after any pending point edits are
  folded in. The calibrations are greyed on observations with no inline keypoint, points
  with no patch frame and no posed image, and the second also on a
  model with no calibrated image and on one whose
  every image is calibrated; the drop on a node that holds the identity model,
  and its hover text ends with what the model holds, the images calibrated and
  the last joint calibration's held-out leftover. All three are
  ops, started and gated as the ops above are.
- **`Clear Inconsistent Colour`**, directly under `Drop Colour Model`, judges
  every view of every point by colour through the node's colour model and
  retires the views that differ from their point's other views over too much
  of their patch, as the node's next version on a worker thread
  ([edits/clear-inconsistent-colour.md](edits/clear-inconsistent-colour.md)).
  It reads every photograph the points observe. It is a bulk edit that drops
  the points left with fewer than two observations, so the surviving points
  are renumbered where one is dropped. It is greyed on the busy and proposal
  sentences, on a colour model that calibrates no image, naming Calibrate
  Colour Model, whose entry is above it, and on observations with no inline
  keypoint, naming `Convert to Embedded Patches`. The gate is
  `state::edits::clear_inconsistent_colour_refusal`, which the wire's
  `clear_inconsistent_colour` and the edit itself also ask.
- Expanded by default: with one file loaded the node's groups are the whole
  panel, and with a handful the tree is still what answers "what is in here".
  Its Camera Images and Points groups start *collapsed* — the image list is the
  Image Browser's job, and an expanded 50K-row list would bury every node below
  it.
- Both eyes and the cursor are drawn as dimmable glyph buttons (U+1F441 EYE,
  U+1F5B1 TRACKBALL, U+221E INFINITY — all in egui's bundled proportional
  fonts); solo is the letter `S`, dimmed the
  same way, because no bundled pictograph says "only this one" and a mixer's
  solo button has said `S` for fifty years. Each is named in the
  accessibility tree, and so in `get_widgets`, by its glyph and then what it
  controls, the same whichever state it is in: `👁 Show reconstruction`,
  `👁 Show camera images`, `👁 Show points`,
  `∞ Show points at infinity`, `S Solo` and `🖱 Interactive`. The point style
  selector's three buttons are words, and are named by them, `Dots`,
  `Squares` and `Patches`. The selection
  accent bar and the tint swatch are *painted* rather than written: no bundled proportional glyph
  is a vertical bar, and a painted rect answers no pointer hit — which is what
  keeps it from competing with the row-wide click target.
- The master eye is lit from **effective** visibility, so a node another node's
  solo is hiding reads as dark without its own flag having moved; clicking it
  still writes `visible`, which takes effect the moment the solo ends.
- The compact counts are `1.2M` / `12.3K` / `999`; the exact figure, with
  thousands separators, is one row down on the group rows. Three counts —
  points, images, cameras — make this the longest row in a panel that defaults
  to 18% of the window, so it **elides** rather than truncating or wrapping:
  when the row cannot fit all three the camera count goes first (it is also on
  the Camera Images group row, one line down), then the image count, leaving
  the point count, which has no other home in the tree, last to go. The
  measurement is against the width actually left after the label, so widening
  the panel brings the counts back.

**Camera Intrinsics row** — `#0  OPENCV_FISHEYE  480×480  f 129.1/129.3  24 images`
- Click, double-click and tooltip as
  [camera-intrinsics.md](camera-intrinsics.md) § "Scene Graph: the Camera
  Intrinsics group" says, as is the tag a camera that varies parameters per
  image carries after its image count, `per image: f, pp`.
- Context menu: one entry, `Switch Camera Model…`, which opens a camera model
  proposal on the row's camera and brings the Camera Intrinsics panel to the
  front ([edits/switch-camera-model.md](edits/switch-camera-model.md)). Greyed,
  with the reason as its hover text, on a busy node, on another camera of a
  node with a proposal open, and on a node with no posed image. The tree keeps
  the request for `app.rs` (`SceneGraphPanel::take_switch_camera_model`),
  since the raise is a layout operation.

**Colour Model row** — `Colour Model  48 of 48 images · leftover 0.18 stops`
- How many of the images are calibrated in the colour model, and the largest of
  the three channels' held-out leftovers. The leftover is left out where the
  panel is too narrow for both, and with no image calibrated the row reads
  `Colour Model  not calibrated` in the weak text colour. The count alone and
  `not calibrated` are drawn at every width, cut off at the panel's edge where
  they do not fit, as the Index Files row's status is. The row's click target is
  a `button` whose accessible name is the row's name and its status with the
  leftover, the same at every width (`Colour Model not calibrated`). The row is
  always there, since every reconstruction holds a colour model, and it has no
  eye, since it draws nothing in the 3D view. A row rather than a group: its
  images are the Camera Images rows and its cameras the Camera Intrinsics rows
  already.
- Tooltip: what the model holds, as one sentence (`colour_model_state`).
- Click: G1, selects the reconstruction, which the Colour Model panel follows,
  and raises nothing. Double-click: G2, also raises that panel
  ([colour-model-panel.md](colour-model-panel.md)) beside this one. The tree
  keeps the request for `app.rs` (`SceneGraphPanel::take_colour_model_open`),
  since the raise is a layout operation.
- Context menu: `Calibrate Colour Model...`, `Calibrate Images Not Calibrated...` and
  `Drop Colour Model`, the reconstruction row's three entries laid out by the
  same code (G8;
  [edits/calibrate-colour-model.md](edits/calibrate-colour-model.md)).

**Camera Images group row** — `[▸] [👁] Camera Images (243)`
- Eye drives `show_camera_images` for the node.
- Named for what it counts: `recon.images.len()`, one row per *posed view*. In
  `.sfmr` — COLMAP's vocabulary — a camera is an intrinsics record that any
  number of images can share, so a group labelled `Cameras` and counting images
  was mislabelled rather than merely terse. The intrinsics themselves get their
  own group above this one; see
  [camera-intrinsics.md](camera-intrinsics.md) § "Terminology" and
  § "Scene Graph: the Camera Intrinsics group", which own that definition.
- Expands to one row per image, **in image order, virtualized** via
  `ScrollArea::show_rows` — only visible rows are laid out, so 50K images
  cost tens of rows per frame.

**Camera image row** — `IMG_0001.jpg`
- Click: G1, `select_image(Some(ImageRef))`, which also selects the camera
  that image was taken through (the coupling above). Double-click: G2, enter
  or switch camera view.
- Hover: sets `hovered_image` (participates in cross-panel hover exactly like
  a browser thumbnail; the row highlights when the same image is hovered
  elsewhere, e.g. from the 3D viewport pick).
- Context menu: the **image menu** (below), the one menu an image has, which a
  thumbnail of the Image Browser strip and a frustum in the 3D view open too
  (G8). A right click opens it
  (G3).
- Selected row: highlight + auto-scroll into view when the selection changes
  from another panel (scroll-to happens only on selection *change*, so the
  user's manual scrolling isn't fought).

**Image menu** — the context menu of one image, shown in four places: a
camera image row here, a thumbnail of the Image Browser strip
([multi-panel-image-browser.md](multi-panel-image-browser.md)), a camera
frustum in the 3D view ([viewport-navigation.md](viewport-navigation.md)
§ "The image menu on a frustum") and a row of the Colour Model panel's table
([colour-model-panel.md](colour-model-panel.md)). The four are one menu: all
four call
`image_menu::show` in
[image_menu.rs](../../crates/sfm-explorer/src/image_menu.rs), which lays out the
entries and gives back the one chosen, so the entries, their order, their greyed
states and their hover reasons cannot differ between the places; and the dock
carries the chosen entry out through one function
(`TabContext::apply_image_menu_action` in
[dock.rs](../../crates/sfm-explorer/src/dock.rs)) whichever place it came from.
What a place adds is only where it records the entries' rects. The entries, in
order:

1. `Resect Image` re-estimates this one image's pose against the rest of its
   reconstruction, from the tracks and the clusters of the workspace's
   cluster patches of its images, and keeps the answer as a version of it -- see
   [edits/resect-image.md](edits/resect-image.md), which owns it. On an
   unposed image it gives the image a pose. It runs on the background worker, which
   builds the cluster patches and the files they are made from where they are missing.
   Greyed, with the reason as its
   hover text, for a node an operation is running on, or one with fewer than three posed
   images besides this one.
2. `Add Image to Tracks` looks for every point this image does not observe in
   its photograph and adds the sightings that agree with the point's other
   observations, as a version of the reconstruction, on the background worker
   -- see [edits/add-image-to-tracks.md](edits/add-image-to-tracks.md), which
   owns it. Greyed, with the reason as its hover text, for an unposed image, a
   node an operation is running on, a node with no points, a `sift_files` node,
   a node with no patch frames, or an image whose photograph cannot be found.
3. `Move Camera` looks through this image and hands its camera to the
   reviewer, so that every navigation input moves it -- see
   [edits/move-camera.md](edits/move-camera.md), which owns it. Greyed, with
   the reason as its hover text, for an unposed image, which has no camera to
   look through.
4. `Delete Image` removes this image from the reconstruction as one version of
   it -- see [edit-history.md](edit-history.md), which owns it.

While a camera model proposal is open on the node, all four are greyed with
*"Apply or cancel the camera model proposal first."*

`Add Image to Tracks` sits directly below `Resect Image` because it is what a
re-posed image wants next: the pose is new, and the tracks it now sees are not
yet its own. `Move Camera` sits between those and the deletion because it is the
third answer to "this pose is wrong": re-estimate it from correspondences, place
it by hand, or take the image out. The menu's view of a node (which images are
posed, how many, and the operation running on it) is
`AppState::image_menu`, read once per node and frame before any place draws.

**Points group row** — `[▸] [👁] Points (1,204,551 · 12 at ∞) [∞]`, then on a
node with patch data the line `Style [Dots|Squares|Patches]`
- Eye drives `show_points`, the node's points in whichever style they are
  drawn; an inline `∞` mini-toggle drives `show_points_at_infinity` when the
  recon has infinity points. A point at infinity follows the style like any
  other, and the mini-toggle hides it in either, its surfel with its dot
  ([patch-rendering.md](patch-rendering.md#points-at-infinity)).
- On a node with patch data, the **point style selector** is a line of its own
  under the row, indented as the row's children are: a weak `Style` and three
  selectable buttons, `Dots`, `Squares` and `Patches`, the node's own style
  lit, a click on another choosing it (see "Point style"). The line's items sit
  3 px apart rather than at the panel's usual spacing, so the three buttons fit
  the panel's default width whole. It is drawn directly under the
  row whether or not the group is expanded, so when it is, the selection row
  comes after it: the selector is a control of the row, not a row of the
  selection list. The group is built from `CollapsingState`'s toggle button
  and `show_body_indented` rather than `show_header(..).body(..)`, which leaves
  no place between the header and the body. The selector has its own line
  because the word `Points`, the `∞` toggle and the buttons do not fit one
  line of the panel's default width (227 px in a 1280 x 720 window) without
  eliding the word. There is no separate Patches row.
- The `∞` mini-toggle sits at the row's visible right edge (the clip rect, since
  a wider row elsewhere in the tree widens the layout past the panel), and the
  label takes the width left between it and the eye. The label drops counts
  rather than letters, as the reconstruction row's counts do: the `· N at ∞`
  part first, since the toggle already shows there are such points, then the
  point count, and the word `Points` always stays whole.
- Expands to **the selection row only**, not a full listing:
  `selected: pt3d_<hash>_<index>`, the same copyable ID Track View shows,
  while a point of this recon is selected, and `No point selected` otherwise.
  A click on the row re-selects the point (useful after selecting elsewhere),
  and the row doubles as where selection is *visible* in the tree. A
  double-click on it is G2 for a point, as a double-click on the point's
  feature in Image Detail: the point's track goes on the bench, or the item
  already there from it is focused, Track View is raised beside the tree, and
  the 3D view moves onto the point under G4. It travels in the response as
  `open_point`, and the
  panel keeps it for `take_point_open`, which `app.rs` drains once the dock is
  back in the state and applies through `app::apply_point_open`, for the
  reason the Bench rows' double-click is applied there. A Ctrl double-click is
  two Ctrl-clicks (G1) and opens nothing.

  There is no row for the hovered point. The point hover comes from another
  panel, and under [G6](interaction-rules.md) the tree clears it as the
  pointer enters the tree, so a `hovered:` row would disappear before the
  pointer reached it and could never be clicked.

  A full per-point listing is deliberately out: millions of rows are not
  navigable, and beyond ~16.7M row-pixels egui's `f32` scroll coordinates lose
  integer precision, so a virtualized list of that size would misbehave
  mechanically as well as ergonomically. If per-point browsing is ever wanted,
  it should arrive as a filtered/query view (e.g. "worst reprojection error",
  "longest tracks"), not a raw list.

**Annotations group row** — `[▸] Annotations (5)` — no eye, between the
Points group and the Bench groups, drawn only on a node whose version on screen
stores annotations, distances or edges. The count is of both kinds. It expands,
open by default, to one row per annotation, directly under the group, the
distances first and then the edges, each kind in stored order:

```
Distance #0  ear to ear  12 cm  → 11.94 cm  −0.5%
Distance #1  4.2 cm  ⚠ endpoint B: no patch reaches the pixel
Distance #2  8 cm  → 0.317 su
Edge #0  ridge  3 vertices in 2 images
Edge #1  sill  2 vertices in 1 image
```

Each row names its kind and its index among those of its kind, as the file
numbers them, then its label where it has one. A distance's row goes on with its
stated distance and the reconstruction's reading of it, from the node's cached
readings (`annotations::distance::readings`,
[annotation-view.md](annotation-view.md) § "The Scene tree's Annotations
group"). An edge states no quantity, so its row has no reading and says how many
vertices the edge has in how many different images
(`annotations::edge::row_text`), and its hover text lists each vertex with its
image, pixel, tangent and flagged sides, as the file stores them
([stored-annotations.md](../core/reconstruction/stored-annotations.md)). Every
row's hover text ends with the row's gestures. The group has no eye: a view
draws an annotation while it is selected, or while its *Show all measurements*
or *Show all edges* is on, and the node's own eye hides them all
([annotation-view.md](annotation-view.md) § "Drawing measurements", § "Drawing
edges", § "Edges in the 3D view").

One annotation is selected in the whole viewer. It is
`AppState::selected_annotation`, an `AnnotationRef`, which holds a
`DistanceRef` or an `EdgeRef`, each naming its node and its row within its kind;
`AppState::selected_distance()` and `AppState::selected_edge()` read it as the
selected distance or the selected edge, or none where the other kind is
selected ([annotation-view.md](annotation-view.md) § "The selection"). The
gestures are one set for both kinds of row:

- A **click** (G1) selects the annotation and its reconstruction, and nothing
  more: no image of a vertex and no point. It replaces the selected annotation
  of either kind, so that row is drawn unselected, and, with *Show all
  measurements* and *Show all edges* off, the views stop drawing the one that was selected. The
  Action Log takes one row, `Selected edge #1 in run_a`, and none for the
  annotation deselected. A focused track stays focused; a focused annotation
  item stays focused when the annotation is its origin and is unfocused
  otherwise ([bench.md](bench.md) § "The focused item"). The selected
  annotation's row is drawn selected. A **Ctrl-click** on that row deselects it
  (`Deselected edge`, `Deselected distance`). Both clicks go through
  `AppState::click_annotation`, which the dock calls with `select_annotation`
  from the panel's response.
- A **double-click** (G2, a stored annotation) puts the annotation on the bench
  and focuses it, or focuses its item where it is on the bench already, which
  selects it (`AppState::put_annotation_on_bench`, [bench.md](bench.md)
  § "Measurement items", § "Annotation items"), and raises Annotation View on it
  beside the tree, through `show_panel_beside` (G9). It frames a distance's
  finite endpoints, or an edge's vertices that have a finite position, in the 3D
  view, keeping its orientation
  ([annotation-view.md](annotation-view.md) § "The Scene tree's Annotations
  group"). The raise is a layout operation, so the response's
  `open_annotation` is kept for `SceneGraphPanel::take_annotation_open` and
  `app.rs` applies it once the dock is back in the state
  (`app::apply_annotation_open`), as the Bench rows' double-click is applied
  (below); a put refused while a background task holds the node is one failed
  row, and nothing is raised or framed.
- A **secondary click** (G3) opens the row's menu: *Edit on Bench*, which is the
  double-click, and *Delete*, which deletes the stored annotation as a direct
  edit (`AppState::delete_annotation`), greyed while a background task or a
  camera model proposal holds the node. *Delete* travels in the response, as
  `delete_annotation`, and the dock applies it. Its hover text says that each
  later annotation of the same kind takes the index one lower.

The selection stays inside the selected reconstruction, as every other
selection does: selecting another reconstruction, or an image, a camera or a
point of one, clears it, and so do `clear_selection` and closing its node.
Selecting a stored measurement of any reconstruction replaces it. When an
edit renumbers the edges' rows, a selected edge is followed, and a selected
measurement is moved only by the measurements'
rows:

- **Deleting an image** moves each vertex in it to another image that sees the
  same place, or drops it, and drops each edge left with fewer
  than two vertices, and the edges after a dropped one take lower indexes. The
  selected edge moves to its new row, or the selection is cleared where its
  edge was dropped (core's `EdgeSubsetReport::edge_rows`, and
  `DistanceSubsetReport::rows` for a measurement,
  `AppState::follow_annotation_step`). The delete's Action Log row says how
  many vertices it moved and how many vertices and edges it dropped, and the same of
  the distances and their endpoints.
- **Sort Images by Name** keeps every edge at its row and gives each vertex
  its image's new index, so the selection stays where it is.
- **Deleting an annotation** moves each row after it down by one. The
  selected annotation moves with its row, or the selection is cleared where
  it was the one deleted.
- **An undo or a redo** carries the selection through the annotation row map
  of each step it crosses, as it carries the selected measurement
  ([document-model.md](document-model.md)): the selection moves with its
  annotation across a step that renumbered the rows and is cleared across a
  step that dropped its annotation (`AppState::follow_annotation_step`).
  While an annotation item is focused and its origin is the selected
  annotation, the selection after the move is the item's origin at the new
  cursor.
- A selection on a row the version on screen does not hold is cleared before
  the panels draw (`AppState::prune_selected_annotation`).

The group is drawn by
[scene_graph/annotations.rs](../../crates/sfm-explorer/src/scene_graph/annotations.rs),
and the rows' text and the row map of an image delete are in
[annotations.rs](../../crates/sfm-explorer/src/annotations.rs). Over MCP,
`get_scene` gives each reconstruction's `annotation_counts` and the selected
annotation in its `selection` block, `select_annotation` selects a row as a
click does ([mcp-server.md](mcp-server.md#the-six-selection-tools)),
`list_annotations` and
`get_annotation` read the rows
([mcp-server.md](mcp-server.md#list_annotations--get_annotation)), and
`put_annotation_on_bench` and `delete_annotation` are the row's double-click
and its *Delete*
([mcp-server.md](mcp-server.md#put_annotation_on_bench--create_bench_edge--commit_bench_annotation--delete_annotation)).

**Bench group rows** — `[▸] Bench Points (2)`, `[▸] Bench Clusters (1)`
and `[▸] Bench Annotations (2)` — no eye: one
per **stage** of the node's bench's
tracks ([bench.md](bench.md)), the track-stage items, which stand at a
position, and the cluster-stage ones, which are image patches with no geometry
behind them, and one for its annotation items, distances and edges together. The split is the tree saying
which an item is, rather than leaving it to a row's hover text, and a track
taken up or down moves between its two groups. A group with nothing in it is
not drawn, which is what the single bench group did with an empty bench, so a
node whose bench holds only tracks shows only *Bench Points*; each remembers its
own expansion, and all open by default.

Each expands to one row per item of its group, in the bench's own order, by
label, a track's row with its `in` count, a measurement's hover text naming
each endpoint's image and an annotation's giving its kind, its own label and
its vertex count; the focused item
([`bench.md`](bench.md) § "The focused item") is drawn as the selected row, in
whichever group holds it. A **click** on a row (G1) selects the node it is
under and does nothing to the bench, the pair the node row follows (click to select,
double-click to act), so a pass of clicks down the tree pushes no versions. A
**Ctrl-click** on the focused item's row unfocuses it, as clearing *Edit* does,
since that is the row drawn selected, and on any other row is a click. A
**double-click** focuses the item, which is not a step of the node's history and
pushes no version, selects the node, and raises the panel that edits it on it,
Track View for a track and Annotation View for an annotation;
on the item
that is focused already it writes no row. On a track-stage item it also moves
the 3D viewport onto the item's point (below). A secondary click
offers *Discard* (G3). An item is named by its position in the whole bench, so every
group's rows reach the same list.

A secondary click on any group's own header offers **Clear the Bench**,
which takes every item off the bench, every group's, since they are one bench
(`AppState::clear_bench`, reported as `clear_bench` and applied by the dock).
Like a discard it asks for no confirmation and is one version, so one undo puts
every item back; the focused item, when it was on this bench, is unfocused and
the undo does not focus it again. Clearing an empty bench writes
a row saying it had no effect and pushes no version.

The raise is a layout operation, and the tree is drawn inside a tab body, where
the dock is swapped out of the state and a raise would land on the placeholder.
So the double-click travels in the response as `edit_bench_item`, the panel
keeps it for `SceneGraphPanel::take_bench_edit`, and `app.rs` applies it through
`AppState::edit_bench_item_at` after the dock is back, the path Image Detail's
*Edit on Bench* takes. The click's node selection is the ordinary
`select_recon`, applied by the dock with the rest of the response.

**The double-click also moves the 3D viewport onto a track-stage item**, as a
double-click on a point in the viewport moves onto that point
([viewport-navigation.md](viewport-navigation.md) § "The point context menu"):
the orbit target lands on the item's point over the viewport's ~200ms eased
transition, and camera view is left (for a track at infinity, see below).
`app.rs` applies the move beside the raise, in `apply_bench_edit`.

- **The point is the track's own** (`TrackPayload::position`, the centre of its
  patch), not the stored point the track came from. Until a hand edit moves the
  patch the two are the same point; after one, the track's own is what Track View
  edits and where the 3D viewport draws the focused item's patch
  ([viewer-3d-bench-layer.md](viewer-3d-bench-layer.md)), so it is the one the
  person is looking for. An item that started as a cluster has no stored point
  at all.
- **It is put through the node's transform**, the whole transform for a place
  and the rotation alone for a bearing, as the viewport's double-click puts a
  stored point through it (`scene::bench_world_point` beside
  `scene::world_point`), so the view lands where the point is drawn.
- **The move may turn the camera.** A row can name a point anywhere in the
  scene, off screen or behind the camera, where a pan alone would carry the
  camera far or do nothing. So the move is G4's, the one Image Detail's
  double-click on a tracked feature makes (`Viewer3D::turn_and_move_target_to`,
  or `Viewer3D::turn_toward_bearing` for a track at infinity, which keeps
  camera view).
- **Nothing moves** for a cluster-stage item, which has no place in the world,
  or for a track whose observations have not been triangulated.

Only the double-click moves the view. The other ways to focus an item -- a chip
in Track View's recent items strip, its *Edit* box, and the wire's
`focus_bench_item` -- leave the viewport where it is.

The rows have no eye, since there is no row to show or hide: the 3D viewport
draws the focused item and no other bench item, whatever the tree shows. The
groups are per node because an item names that node's images and poses. The panel that edits a track on it is [track-view.md](track-view.md).

**Index Files group** — `▾ Index Files  1 of 2 current` — last among the
group rows, open by default, with one child row per file:

```
▾   Index Files     1 of 2 current
      SIFT Index       1.2M descriptors
      Cluster Patches  none
```

Each child says whether the workspace has that file of this reconstruction's images:
its size when it has (descriptors for the index,
clusters for the cluster patches), and `none` dimmed when there is no file. The group row
counts how many of the two are current, dimmed when
neither is there, so the answer reads with the group folded. No eye, because nothing here is
drawn in the viewport, and clicking a row selects nothing. Each row is **one hover
target spanning the row** with its texts drawn non-interactive on top, so the hover comes
up over the name and not
only over the status text. A child's hover carries the file and its counts;
with no file it says so and names the directory the first step that needs one builds it
in, or says why the look could not tell. The three rows have **no menu**, and a right-click
on one opens none: a file is built by the step that reads it, and neither is opened or
closed. The rows and everything behind them are
[index-files.md](index-files.md) and [sift-index.md](sift-index.md).

### Panel plumbing

Following the existing per-panel response pattern threaded through `dock.rs`:

```rust
pub struct SceneGraphResponse {
    pub select_image: Option<ImageRef>,
    // The two camera-row requests; see camera-intrinsics.md, which owns
    // them.
    pub select_camera: Option<CameraRef>,
    pub zoom_to_camera: Option<CameraRef>,
    pub select_point: Option<PointRef>,
    /// The `selected:` row's double-click; the panel also keeps it for
    /// `take_point_open`.
    pub open_point: Option<PointRef>,
    pub request_camera_view: Option<ImageRef>,
    pub hovered_image: Option<ImageRef>,
    pub has_pointer: bool,
    pub select_recon: Option<ReconId>,
    pub align_node: Option<(ReconId, ReconId, AlignOptions)>, // source, target
    pub reset_transform: Option<ReconId>,
    pub bake_transform: Option<ReconId>,
    pub zoom_to_node: Option<ReconId>,
    pub toggle_solo: Option<ReconId>,
    pub close_node: Option<ReconId>,
    pub delete_image: Option<ImageRef>,
    /// A Bench row's double-click, named by its position so the response
    /// stays `Copy`; the panel also keeps it for `take_bench_edit`.
    pub edit_bench_item: Option<(ReconId, usize)>,
    pub discard_bench_item: Option<(ReconId, usize)>,
    pub switch_sift_extraction: Option<ReconId>,
}
```

Note what is *not* in the response: the tint. A tint is per-node display state,
like the eyes beside it in the same tree, so `Tint ▸` writes it straight into
the `SceneNode` and the next frame's display mirror carries it to the GPU —
there is nothing for `dock.rs` to arbitrate. Solo is app-level view state, so it
travels through the response like every other request the panel makes.

The reconstruction row's menu is built from `context_menu::on_secondary_click`
(see below) with `PopupCloseBehavior::CloseOnClickOutside` rather than from
`Response::context_menu`, whose default closes the menu on **any** click inside
it — which would tear the whole thing down the moment the user set one of the
`Align to` radio buttons. Closing is therefore explicit: each item that acts
calls `ui.close()`, and picking an alignment target calls `Popup::close_all`,
since `ui.close()` inside the submenu would leave the row's own menu standing.

On Windows the left mouse button reaches egui as a touch, so a long left press
would open a menu built from `egui::Popup::context_menu`, and **every** context
menu in this window is built from `context_menu::on_secondary_click` instead;
the module documentation of
[`context_menu.rs`](../../crates/sfm-explorer/src/context_menu.rs) says why, and
how `platform::windows::restore_mouse_button` lets the right button reach egui
as a right button.

Nothing above the window can observe how the operating system's input reaches
egui (the panel behaves correctly under `Context::run_ui`), so a windowed test
presses the right mouse button through `SendInput` (`ui_basic.rs`,
`a_real_right_click_opens_the_reconstruction_rows_context_menu`).

`has_pointer` ownership of hover state follows
[cross-panel-hover.md](cross-panel-hover.md) unchanged: when the
pointer is over the Scene panel, it owns both hover fields. It produces only
`hovered_image`, from an image row, so while it has the pointer `dock.rs`
clears `hovered_point`.

`dock.rs` applies the response coarsest-first — `select_recon`, then
`select_camera`, then `select_image` / `select_point` — so a finer selection
reported in the same frame wins over the coarser click that would otherwise
have cleared it.

The panel additionally records the screen rect of every row and toggle it drew,
keyed by the same explicit ids as the expansion state. A collapsible,
virtualized tree has no geometry an outside caller can predict, so this is how
anything that needs to point *at* a row finds it: the panel tests today (which
click through it rather than guessing pixel offsets), keyboard navigation later.

---

## Rendering: Per-Reconstruction GPU Resources

### Resource bundles

`SceneRenderer`'s per-reconstruction buffers move into a bundle, keyed by
`ReconId`:

```rust
struct ReconResources {
    // points
    point_instance_buffer: wgpu::Buffer,
    point_count: u32,
    // frustums + image quads
    frustum_edge_buffer: wgpu::Buffer,
    frustum_edge_count: u32,
    frustum_color_buffer: wgpu::Buffer,      // per-image ABGR, cheap write path
    image_quad_instance_buffer: wgpu::Buffer,
    distorted_quad_vertex_buffer: wgpu::Buffer,
    distorted_quad_index_buffer: wgpu::Buffer,
    // thumbnails: per-recon atlas + bind group
    thumbnail_texture: wgpu::Texture,
    // patches (optional)
    patch: Option<PatchResources>,
    // per-recon derived scalars (formerly singletons on SceneRenderer)
    auto_point_size: f32,
    camera_nn_scale: f32,
    bounds: (Vector3<f64>, f64),             // center, radius (pre-transform)
    // pick bases, see Picking
    point_pick_base: u32,
    image_pick_base: u32,
}

// SceneRenderer
recons: HashMap<ReconId, ReconResources>,
```

The bundle also owns the **bind groups** built from those resources, and the
uniform buffers whose contents are per-recon (the block below, plus the
thumbnail- and patch-atlas grid blocks) — a bind group naming a node's atlas
and color buffer cannot outlive them, so it belongs to the same lifetime.

Shared and unchanged: pipelines, render targets, samplers, the unit quad
vertex buffer, EDL/target-indicator/overlay-ribbon/bg-image resources (all
singletons by nature — track rays and bg image serve *the* selection, which is
single). The atlas samplers are singletons too: every node's atlas is sampled
identically, so only the textures are per-recon.

Loading a node uploads one bundle; closing a node drops one bundle. No other
node's GPU data is touched — this is the reason for per-recon buffers rather
than one concatenated buffer that would need rebuilding on every membership
change.

### Draw loop

Each scene pass (points, frustum wireframes, image quads, patches) becomes a
loop over visible nodes: bind the per-recon uniform slice + per-recon bind
group (thumbnail atlas, patch atlas), then the existing instanced draw. At the
design-point scale this is a handful of draw calls per pass — tens of draws
total per frame, negligible.

Pass order, blending, and depth behavior are unchanged; all nodes share the
one depth buffer, so mutual occlusion between reconstructions is automatic.

### Per-recon uniforms

A new per-recon uniform block:

```
model: mat4x4<f32>        // node.transform as a matrix
point_size: f32           // per-recon auto size × global 2^point_size_log2
point_pick_base: u32
image_pick_base: u32
pickable: u32             // 0 → emit PICK_TAG_NONE (node.interactive off)
tint_color: vec4<f32>     // rgb = tint in linear light, a = strength; a = 0 → original colors
show_infinity: f32        // global HUD ∞ toggle AND node.show_points_at_infinity
preview_s: f32            // the camera model proposal's preview blend
filter_mode: u32          // FILTER_DIM | FILTER_HIDE, for the Track Table filter
points_as_patches: u32    // style Squares or Patches AND patch opacity above 0
patch_surfaces: u32       // style Patches: measured patch surfaces are marched
```

`show_infinity` is per-recon rather than global (where it started) because the
∞ mini-toggle is per node, and points at infinity are not a separate draw — they
ride in the same instance buffer, culled in the vertex shader so instance
indices, and therefore pick ids, stay unfiltered. `points_as_patches` is a
uniform for the same reason: the dots a node's surfels replace are left out in
the point shader ("Point style"). The whole-layer toggles *are* separate draws,
so effective visibility for them is resolved on the CPU by skipping that node in
that pass, and the patch pass skips a node whose `points_as_patches` is off; the
patch surface draw also skips a node whose `patch_surfaces` is off.

**Binding mechanism (implemented): one small uniform buffer per node, bound in
a per-recon bind group** — not one buffer sliced by dynamic offsets. Three of
the four scene pipelines need a per-recon bind group regardless (frustum
colors, thumbnail atlas, patch atlas), so the bundle owns bind groups either
way; a dynamic-offset buffer would have added a second mechanism, plus
256-byte alignment padding, for nothing. The block is appended as an extra
binding on each pipeline's existing group 0. The WGSL `struct ReconUniforms` is
declared once, in
[`shaders/common.wgsl`](../../crates/sfm-explorer/src/shaders/common.wgsl),
which the scene pipelines prepend to their shader source; each shader declares
only its own `var<uniform> recon` binding, since the binding index differs
between pipelines.

The atlas-grid uniform blocks move into the bundle for the same reason:
`ImageQuadUniforms` and `PatchUniforms` carry per-recon grid dimensions, so
each node allocates its own and the per-frame write loops over nodes. What
stays global is what is genuinely one per frame: the camera/selection block,
EDL, target indicator, track rays, background image.

Vertex shaders apply `model` before `view_proj`. Homogeneous points at
infinity need no special-casing: a direction transforms as
`(model × vec4(dir, 0)).xyz` — the linear part rotates it, translation drops
out, and uniform scale is irrelevant to a direction.

Point splats are billboarded *after* the model transform, in world space, at the
node's own `point_size` — so the transform's scale is folded into `point_size`
on the CPU (`uniforms.rs`), and a magnified node's points grow with it instead
of shrinking to pinpricks.

**Frustum geometry works the other way.** Frustum stubs and image quads are
built in the node's own coordinates and *then* scaled by `model`, so `app.rs`
divides the global `length_scale` by the node's scale before uploading them.
What reaches the screen is `length_scale` in scene units whatever frame the node
was solved in — which is the other half of what makes the shared-frustum-size
compromise below dissolve on alignment.

The existing global uniforms keep working with one change of meaning:
`selected_point_index` / `hovered_point_index` / `hovered_image_index` become
**global pick indices** (base + local, see below), so the shader compare
`instance_index + pick_base == selected_point_index` stays a single u32
comparison. Sentinel remains `0xFFFFFFFF`.

### Derived scalars and framing

- `auto_point_size`, `camera_nn_scale`: computed **per recon** at upload, as
  today's functions already do — they just stop being singletons. Point splat
  world size is per-recon; the HUD size slider is a global multiplier on top.
  The EDL pass is the one consumer that cannot be per-recon (it shades the
  whole frame in a single fullscreen draw); it takes the **maximum**
  `auto_point_size` across loaded nodes, the value that covers the largest
  splats it has to smooth over.
- **Scene bounds** (adaptive clip planes, `Z` zoom-to-fit, supernova/grid
  scaling): the union of the *effectively* visible nodes' bounding spheres
  (eye AND solo, the one flag on the bundle), each transformed by
  its node transform — the smallest sphere enclosing them, not a bounding box.
  Recomputed when the visible set, a node transform, or a node's data changes.
  A node contributes bounds only once its points are uploaded, so an empty
  bundle cannot drag the union toward the origin. With *every* node hidden the
  union falls back to all loaded nodes rather than collapsing to a unit sphere
  at the origin, so switching the last eye off does not fling the camera.
- `length_scale` (drives frustum stub depth, target indicator): re-derived
  from the visible union whenever the node set **or any node transform**
  changes, exactly as it is re-derived on load today; still one global, still
  user-adjustable. The union rule is the **minimum** of each node's own seed
  (`min(10 × auto_point_size, camera_nn_scale)`, times that node's transform
  scale, since both inputs are measured in the node's own units) — the finest
  scale present,
  so the smallest reconstruction's frustums stay legible. This is a known
  compromise — two reconstructions at wildly different scales will share one
  frustum size until they're aligned (see "Node Transforms and Alignment").
- Per-node `Zoom to Fit` frames that node's transformed bounds.

### Track rays and background image

Track rays are CPU-built per selection from the owning recon, as the
overlay ribbon store's `TrackRays` region, which has no per-recon `model`
matrix; the builder additionally applies `node.transform` to their ends. A
camera centre and a finite ray end are places and go through the whole
similarity (a similarity is affine, so mapping the two ends maps the whole
segment). A ray to a point at infinity ends at a direction (`w = 0`), which goes
through the similarity's rotation only, as the `model` matrix turns a point at
infinity. They are rebuilt when the selection changes *or* when a transform
does ([architecture.md](architecture.md) § "Track Ray Visualization").
The background image (camera view mode) is keyed by `ImageRef` instead of
bare index, fixing the latent "same index, wrong reconstruction" aliasing.

---

## Picking

The current encoding — `8-bit tag | 24-bit index` — has no reconstruction
field and caps points at 16.7M. New scheme, still a single `R32Uint` target:

```
bits 31..30  tag: 0 = none, 1 = frustum/camera, 2 = point   (3 reserved)
bits 29..0   global index: recon pick base + local index    (2^30 ≈ 1.07B)
```

- Each `ReconResources` is assigned contiguous ranges `point_pick_base` and
  `image_pick_base` in two global index spaces (points and images allocated
  independently). Shaders emit `tag << 30 | (base + instance_index)` — the
  base arrives via the per-recon uniform block, so **instance buffers store
  nothing new** and never need rewriting when bases move.
- Bases are (re)assigned whenever a node is added or removed, **or its entity
  counts change** (an upload of new data re-cuts the space) — in `ReconId`
  order, which is also load order. Nothing is rewritten but the tables; the
  bases reach the GPU on the next frame's per-recon uniform write, which
  happens unconditionally anyway. Reassignment therefore costs one walk over
  the nodes and no buffer traffic at all.
- CPU decode: binary search a sorted `(base, ReconId)` table per entity kind →
  `(ReconId, local index)` → `ImageRef` / `PointRef`. All decode sites
  (`app.rs` pick dispatch, hover overlay text) go through one helper; the
  readback returns an already-decoded ref rather than a raw id. An index
  outside every assigned range decodes to "nothing", which is what makes a
  readback from a node released one frame earlier harmless.
- The two index spaces are allocated independently, so exceeding 2^30 in
  either is possible in principle; it is logged rather than clamped, being
  three orders of magnitude past the design point.
- The tag values are defined twice: as `PICK_TAG_*` in
  [`scene_renderer/picking.rs`](../../crates/sfm-explorer/src/scene_renderer/picking.rs),
  which decodes them, and in
  [`shaders/common.wgsl`](../../crates/sfm-explorer/src/shaders/common.wgsl),
  which the pipelines prepend to every scene shader that writes a pick ID.
  `the_wgsl_pick_tags_match_the_rust_ones` in
  [`scene_renderer/pipelines/tests.rs`](../../crates/sfm-explorer/src/scene_renderer/pipelines/tests.rs)
  parses the WGSL values and fails if they differ from the Rust ones.
- `pick_id == 0` remains "nothing"; tag 1 with base 0, local 0 encodes as
  `1 << 30`, so there is no collision with the none value.
- **Non-interactive nodes** (`interactive` off): the per-recon `pickable`
  uniform makes the node's shaders emit `PICK_TAG_NONE` instead of a pick ID.
  Depth and color output are unchanged, so the node still renders and still
  occludes — and where it occludes an interactive node, the pick reads as
  background rather than passing through to hidden geometry (consistent with
  what the user sees). The depth readback is untouched, which is what keeps
  Alt+click orbit targeting working on non-interactive geometry.

Total capacity: ~1.07B points and ~1.07B images summed across loaded
reconstructions — comfortably beyond the design point (tens of files × 10M+
points).

The hover overlay gains recon context when more than one file is loaded:
`Camera: run_a / IMG_0001.jpg`, `Point3D run_a #88231`.

---

## Node Transforms and Alignment

Comparing reconstructions usually means putting them into one frame first.
Every node therefore carries a similarity transform, its **display transform**,
and the Scene panel exposes an **Align to…** operation that computes it. The 3D
viewport's patch menu sets it from a surface in the scene instead
([viewer-3d-bench-layer.md](viewer-3d-bench-layer.md) § "The patch menu"), and
**Bake Transform** writes it into the reconstruction.

### The transform

`SceneNode::transform()` is an `Se3Transform`
(`sfmtool-core::geometry::se3_transform`, applied as
`p' = scale · (R · p) + t`) — the same type the core alignment estimator
returns. It maps the node's native coordinates into the shared world space,
and is identity on load.

Where it applies:

- **GPU**: converted to the per-recon `model` matrix in the uniform block
  above — every pass, every entity of the node.
- **CPU world-space paths** of the owning node: track-ray construction, node
  bounds (union framing and per-node zoom-to-fit), and camera-view entry —
  `enter_camera_view` composes the node transform into the viewport pose so
  "look through this camera" shows the transformed scene from the transformed
  camera. Camera-view entry composes three things: the camera centre through
  the transform, the world-to-camera rotation losing the transform's rotation
  (`q' = q · conj(q_world)`, as `Se3Transform::apply_to_camera_pose` derives
  it), and the median-depth start distance scaled by the transform's scale. The
  same composition serves `,` / `.` camera switching, so flipping between
  cameras of an aligned node stays in its displayed frame.
  Two further CPU consumers the list above does not name explicitly but which
  need it for the same reason: the viewport's **first-show framing** and the
  `Z` **zoom-to-fit** key, both of which frame point positions rather than GPU
  geometry (`scene::FitPoints`).
- **The camera-view background image**: its mesh is ray directions in the
  node's own coordinates, so it reaches world space through the same `model`
  matrix, written into the BG uniform block from the viewed camera's node (see
  [camera-views.md](camera-views.md), "Background mesh shader"). It is
  the one geometry that would otherwise be left behind by an alignment while
  the viewpoint moved with it.
- **Points at infinity**: directions rotate; translation drops out and uniform
  scale is irrelevant to a direction. The `model × vec4(dir, 0)` path already
  handles this with no special-casing.
- **Picking** is unaffected — pick IDs are index-based, not position-based.

**A display transform is view state until a bake is asked for, and the bake is
the one door between the two.** Nothing that sets a transform touches the
reconstruction or the disk. A transform is nonetheless part of the node's
timeline: every version records the transform in force as its third half, beside
the value and the bench ([document-model.md](document-model.md)), so undo and
redo put the framing back along with the geometry. `Bake Transform` is the single
operation that crosses, and it crosses by making a version like any other edit:
listed in the Edit History panel, undone by `Ctrl+Z`, and written only by a
save ([edits/bake-transform.md](edits/bake-transform.md)).

Setting a transform, by any of the ways there are to set one, is a **reframe**:
one version whose value half is `None`, so it shares its predecessor's document
serial and the node does not go dirty. `Align to…`, `Reset Transform`, the four
patch entries and the wire's `set_reconstruction_transform` all push one, so
each is stepped back by `Ctrl+Z` and listed in the Edit History panel. The
transform stays out of the dirty marker, out of the content hash and out of
every save: reopening a file starts at the identity.

| | Reframing | Baking |
|---|---|---|
| What moves | where the node is drawn | the reconstruction's own numbers |
| Version pushed | one | one |
| The value half of that version | none: shares its predecessor's document serial | a whole new base |
| Dirty marker | untouched | set |
| Stepped back by | `Ctrl+Z` | `Ctrl+Z` |
| Reaches a save | no | yes |
| Content hash | unaffected | recomputed by the save |
| Action Log kind | `Scene` | `Edit` |

The third row and the sixth carry the distinction; everything else about the two
is the same, because the timeline is one timeline. The Action Log kind of a
reframe stays `Scene` for the reason a bench step's is `Bench`: pushing a
version does not make a step an edit.

The field lives on the history rather than on the node, and the node offers it
read-only. An assignment that skipped the push would be invisible until someone
pressed `Ctrl+Z`, so there is none to make: `History::push_transform` is the
reframe, `History::push_pair` with a transform is the bake, and nothing else
changes one. Scale to Median Measurement pushes its version through
`History::push_pair` too, stating the transform the node already has, unchanged
([edits/scale-to-median-measurement.md](edits/scale-to-median-measurement.md)).

### Align to…

Context menu on a reconstruction row: `Align to ▸ <other loaded node>`.
Computes the similarity mapping this node (source) onto the chosen node
(target), then reframes the source to `target.transform ∘ T_fit` — the fit
lands in the target's *currently displayed* frame, so aligning C→B after B→A
chains as expected. The target node is never modified, and a source a background
task holds is refused, since a version cannot be pushed onto it.

The whole fit lives in
`sfmtool-core::analysis::alignment::reconstructions::align_reconstructions` —
correspondence gathering included — so the GUI adds only the popup and the
status line, and any other caller aligning two loaded reconstructions gets the
same answer. See
[reconstruction-alignment.md](../core/analysis/reconstruction-alignment.md). What that
fit does:

- **Image pairs**: both modes start from the two nodes' images paired by
  the hash of the image file first, and then by name, as
  `sfm align` pairs them
  ([reconstruction-alignment.md](../core/analysis/reconstruction-alignment.md#pairing-the-images-image_pairingrs)).
  A `sift_files` node's hashes are read from its `.sift` files' metadata, one
  file per image, on the UI thread with the rest of the fit.
- **Correspondences by cameras** (default): the paired images' camera centers
  feed the fit. Works whenever the
  reconstructions were solved from overlapping image sets — the typical
  comparison case (two solver runs over the same shoot) — and mirrors
  `sfm align`'s by-cameras mode. Only the shared subset matters; disjoint
  extra images on either side are simply not correspondences.
  Fewer than 3 shared images is refused rather than fitted: two points leave
  the rotation about the line joining them free.
  Note the deviation from `sfm align`'s by-cameras mode, which averages
  per-image *orientations* (`estimate_similarity_with_orientations`) as well as
  positions. Here the fit is over camera **centres** only, per this spec.
- **Correspondences by points**: each node's tracks are triangulated again
  through the other node's cameras, through each image's own intrinsics, so
  every finite point seen in two or more shared images is a correspondence
  both ways; a track seen in only one shared image is placed on the other
  node's patch squares there, as a measurement endpoint is resolved, which
  lets two nodes that share a single image align when they have patch frames.
  The keypoints are a node's inline keypoints, or else the positions its
  `.sift` files give; a `sift_files` node with neither fails with a reason
  saying so. Points at infinity give no correspondence (their stored position
  is a bearing, not a location).
- **Estimation**: camera-mode fits use `estimate_alignment` with trimmed
  refit (`AlignmentParams { rounds: 3, keep_fraction: 0.8, estimate_scale }`).
  Point-mode fits weight each correspondence by how precisely its two places
  are triangulated, and fit a robust similarity with a scale symmetric in the
  two nodes (least median of squares over samples of three, then reweighted
  least squares), so aligning A to B and B to A give inverse transforms. A
  Rigid / Similarity choice maps to `estimate_scale`. Full detail in
  [reconstruction-alignment.md](../core/analysis/reconstruction-alignment.md).

Options are deliberately few (a small popup): correspondence source
(Camera Poses / Points) and Similarity vs Rigid. Defaults: camera poses,
similarity. The first is spelled `Camera Poses` rather than `Cameras` because
it fits the two clouds' *poses* onto one another, which under the tree's
vocabulary a bare "Cameras" — an intrinsics record — no longer says. They
live on the panel and persist between opens, and they sit *above* the target
list in the one `Align to ▸` submenu rather than in a popup per target — two
radio pairs do not earn a third level of nesting. Both modes and every target
are always enabled, and a pair the point mode cannot fit fails with the reason
in the status line. The fit runs synchronously: by-cameras is trivially small,
and by-points over the 85 images and about 19,000 correspondences of
`dino_dog_toy` takes about 0.13 s in a release build. Pairing the images reads
the metadata of one `.sift` file per image of each `sift_files` node on that
thread, about a millisecond per file (some 0.4 s for a 370-image
reconstruction), and a `sift_files` node without inline keypoints also reads
its `.sift` files for the point mode's keypoints. If datasets outgrow that, the
fit moves to a background thread without UI change.

Outcome feedback is recorded in the Action Log and shown in the status line,
with correspondence count, inliers, post-fit residual and how the
images were paired:
`Aligned run_b → run_a: 214/243 cameras, RMS 0.031; images paired: 243 by
file hash, 0 by name`. Images paired by name whose files are known to differ
are counted after the pairing (`, 3 of them different files`), as `sfm align`
prints them. A point fit gives two residuals in place of the RMS, and
follows the pairing with each of its warnings, a sign that the two nodes
differ by more than a similarity, as `; warning: <sentence>`:
`Aligned bull_v02_disturbed → seoul_bull_sculpture_ground_truth_v02: 323/530
points, weighted RMS 0.016, normalised RMS 0.89; images paired: 17 by file
hash, 0 by name; warning: only 61% of the point correspondences fit the
transform (warning below 85%): part of one reconstruction may be placed
wrongly or its poses may not have converged, and the transform may describe
only the rest`. On
failure (no shared images, too few correspondences, keypoints that cannot be
read, correspondences on one line) the
transform is left untouched and the reason recorded as a **failed** entry:
`Align run_b → run_a failed: <reason>`. The status line is the most recent
non-query entry (see [action-log.md](action-log.md)), painted in the viewport
overlay under the scene stats — `dock.rs`'s empty-state text only shows it when
*nothing* is loaded, and an alignment by definition happens with two files open.
Unlike a fit's outcome, the per-node eyes, the interaction cursor, the tint and
the solo record entries of their own too, so a comparison session reads back as
a list of what was toggled and when.

"Inliers" means the correspondences within the robust fit's inlier bar in
point mode and the trimmed refit's kept count in camera mode; the RMS is over
that same subset, under the final transform, in the **target's** units. In
point mode it is the RMS weighted by each correspondence's precision, as the
fit weights it, and the normalised RMS beside it is each residual in units of
the spread one pixel of noise gives it, about 1 or less for two nodes that
agree up to a similarity
([reconstruction-alignment.md](../core/analysis/reconstruction-alignment.md#aligning-two-reconstructions-reconstructionsrs)).

`Reset Transform` returns a node to identity, as a reframe, and
`Bake Transform`, immediately below it, writes the transform into the
reconstruction and returns the node to identity as one edit
([edits/bake-transform.md](edits/bake-transform.md)): compute a transform,
discard it, keep it. Both are greyed out, on the hover text *"This
reconstruction is already in its own frame"*, for a node that is already in its
own frame (`SceneNode::has_transform`, which compares exactly), and a busy node
greys both first on its own sentence. The reset records
`Reset transform of run_b (v3 → v4)`; the bake records
`Baked transform of run_b: 37.4 deg, 1.284 scene units (v3 → v4)`, with
`, x0.982` before the transition when the scale is not `1`.

Setting or resetting a transform recomputes the
union scene bounds, re-derives `length_scale`, re-uploads frustum geometry at
the new per-node scale, and rebuilds the track rays — which also dissolves the
shared-frustum-size compromise noted under Rendering once the nodes' scales
agree. The upload phase notices by comparing: mirroring a node's transform onto
its GPU bundle reports whether it differs from the one the bundle held, so what
was last drawn is what is compared against and no counter has to be kept in step
with the field it describes. A transform restored by an undo or a redo is
noticed by the same comparison and needs no signalling of its own. The viewport
camera is left where it is across all of this.

---

## Comparison Affordances

Aligning two reconstructions puts them in one space; these two make that space
readable. Both are **display-only**: neither touches picking, selection,
alignment, the `SfmrReconstruction` in memory, or anything on disk.

### Per-node tint

`SceneNode::tint` is `Original | Tint(&'static TintColor)`, set from the
reconstruction row's `Tint ▸` submenu: `Original`, then a fixed palette, each
entry written in its own color so the choice is visible while making it.

**The palette is the Okabe–Ito colorblind-safe qualitative set** (Okabe & Ito,
*Color Universal Design*, 2002), minus its eighth entry, black: a black tint is
not an identity color but a way to make a node vanish into this viewer's dark
background, which the eye toggle already does honestly. A *fixed* set rather
than a free color picker (resolving the draft's open question): the job of a
tint is telling two nodes apart, which a pre-vetted mutually-distinguishable set
does by construction and a picker leaves to a user who can, and eventually will,
pick two blues.

**Composition rule.** `tint_color` is the palette color in `rgb`, decoded from
its sRGB bytes into linear light by `NodeTint::to_uniform`, and a strength in
`a`, and every scene shader composites the same way, in linear light
([architecture.md](architecture.md) § "Colour spaces"):

```wgsl
color = mix(color, tint_color.rgb, tint_color.a)
```

so `a = 0` is the identity — the block's stated "original colors" convention —
and `a = 1` would flatten the node to one flat color. The strength is a constant
0.7: far enough that a node reads as "the orange one" at a glance, short enough
that photo-derived point colors keep the shading that says what you are looking
at. Points, frustum wireframes, image quads, distorted image quads and patch
surfels all apply it, so a tinted node is tinted everywhere.

**What the tint must not swallow.** The highlight colors exist to be
distinguishable; a tint that could drag them toward itself would cost exactly
the legibility they are for. So they are exempt, by two different mechanisms:

- **Point selection (yellow) and hover (cyan), and frustum hover (white)** are
  applied in the *fragment* stage, after the vertex stage has tinted the base
  color, and they replace it outright rather than mixing with it. Nothing extra
  is needed — the ordering is the exemption.
- **Frustum selection (cyan) and the track orange** arrive through the per-image
  color storage buffer, which the vertex shader cannot otherwise tell apart from
  the ordinary frustum white. The convention that separates them: **the default
  frustum color is semi-transparent (alpha 180) and every highlight is written
  at full alpha**, so `a < 1` means "this is the node's own color" and is the
  tint's gate. That is a contract with the CPU-side writer
  (`scene_renderer::upload::frustums`), stated in named constants on that side
  and asserted by a test.
- Track rays are not tinted either: like the background image they are a
  singleton serving *the* selection, not a node's own geometry.

**In the tree**, a tinted node's row carries a small painted swatch in its tint
color — otherwise the only way to find out which node is the orange one would be
to hide the others. Its space is reserved on every row, painted or not, for the
same reason the selection accent bar's is.

### Solo

`AppState::solo: Option<ReconId>` — while `Some`, only that node is drawn.

**Placement (resolving the draft's open question): the row, not the context
menu.** Solo is a transient view mode used over and over while comparing — solo
A, look, solo B, look, off — and a context menu would cost two clicks and a
popup over the viewport every single time. Tint, set once per node, stays in the
menu. Clicking `S` on the soloed node ends the solo.

**State model: an overlay on the eyes, never an edit of them.** Soloing writes
one `Option<ReconId>` and never touches any `SceneNode::visible`, so:

- Un-soloing restores *exactly* the visibility the user had, including nodes
  they had already hidden by hand. The alternative — hide the others and
  remember what to restore — is lossy in that case and needs a saved copy that
  any other path touching `visible` can desync from. One `Option` cannot desync
  with anything.
- Soloing B while A is soloed *moves* the solo: "show only this one" has one
  answer, so the field is a single id rather than a set.
- An eye toggled while soloed changes nothing on screen and everything the
  moment the solo ends, which is the honest reading of "solo hides the others".
  The soloed node's own eye still applies: solo says *hide the others*, not
  *force this one on*, and switching it off leaves an empty viewport (with the
  all-hidden bounds fallback keeping the camera where it was).
- Closing the soloed node ends the solo rather than promoting the next one: a
  solo naming a node that is gone would hide the whole scene with nothing left
  on screen to explain why. **Opening a file** ends it — you opened that
  file to look at it.

Solo is not selection: it neither selects the node nor is cleared by selecting
another. The one place they meet is `[` / `]`, which **carries an active solo
to the node it lands on** (a solo left behind would leave the viewport showing a
reconstruction no panel is talking about, and the next `]` would appear to do
nothing). Soloed stepping is A/B comparison in its sharpest form: one
reconstruction on screen at a time, the same photo, one keystroke apart.

---

## Loading, CLI, Window Title

- **File > Open…** uses `rfd`'s `pick_files()` (multi-select) and **appends**
  one node per chosen file, all of them read by one background open
  ([background-tasks.md](background-tasks.md) § "Opening a file"). Opening a path that is already loaded appends a
  second node for it, with a history of its own: a node's value changes only
  through that history, so nothing re-reads a node in place. Two nodes over one
  file are two independent documents, told apart in the tree by the `" (2)"`
  their labels are disambiguated with.
- **Dropping `.sfmr` files on the window** opens them as File > Open… opens
  the files picked in its dialog, through the same `AppState::open_files`:
  one node appended per file, in one background open, and a photograph or a
  directory dropped with them refused on a row of its own
  ([background-tasks.md](background-tasks.md) § "Opening a file").
- Arriving is also a selection change: an appended node becomes the selected
  reconstruction, which by the invariant below clears the image and point
  selection. You opened the file to look at it, and no panel should be left
  showing another file's row.
- **File > Close All** clears the scene. Individual close lives in the Scene
  panel.
- **Demo data** is written as a workspace in a temporary directory and its
  `demo.sfmr` opened as any file is, so it becomes a node labeled `demo`, with
  that file as its path, through the same `append_node` and its cache and
  selection resets ([background-tasks.md](background-tasks.md) § "Loading demo
  data").
- **CLI**: `sfm explorer` accepts multiple paths
  (`@click.argument("sfmr_files", nargs=-1)`), and `lib.rs` opens every
  trailing argument, in order, as one background open
  ([background-tasks.md](background-tasks.md) § "Opening a file").
- **Window title**: `SfM Explorer` with nothing loaded,
  `SfM Explorer - run_a.sfmr` with one file, and
  `SfM Explorer - run_a.sfmr (+2)` with three, and `SfM Explorer - demo.sfmr`
  with demo data. A *nameless* first node, one with no path, which only a test
  makes, leaves the title at `SfM Explorer` however many files follow it, since
  there is no name to put the count after. A dirty node puts a `*` **on the
  file name**: `SfM Explorer - *run_a.sfmr`, `SfM Explorer - *run_a.sfmr (+2)`.
  The marker sits on the name, and the MCP port is a suffix
  ([mcp-server.md](mcp-server.md)), so every title starts with the
  application's name. A window showing no file name keeps the bare base title,
  marker or not. See [saving.md](saving.md).

The scene-stats overlay (top-left) sums across the effectively visible nodes
(the same eye-AND-solo rule the draw loop uses) and leads with the file count
when more than one is contributing:
`2 reconstructions | 1.4M points (12 at ∞) | 421 images | 60 fps`.

---

## Panel-by-Panel Impact

| Panel | Change |
|-------|--------|
| **3D Viewer** | Renders all visible nodes (per-recon draws). Camera view mode stores an `ImageRef`; `,` / `.` step within that recon's images, `[` / `]` step across reconstructions with same-named-image carry-over. Hover text gains the recon label. |
| **Scene Graph** | New (this spec). |
| **Image Browser** | Bound to the **selected** reconstruction; a small header names it, shown only once more than one file is loaded (with a single one it would be chrome in an already-short panel). Thumbnail cache guarded by the owning `ReconId` (fixing the count-only invalidation bug; index keys stay local since the strip only ever shows one reconstruction, so a recon switch drops the old textures instead of accumulating them). Animation and the color barcode are per-selected-recon. A thumbnail's right click opens the image menu for that image of the selected reconstruction. |
| **Image Detail** | Selection-driven — works via `ImageRef` naturally. Its photograph tiles and overlay state are keyed by `ImageRef`. |
| **Colour Model** | Follows the selected reconstruction ([colour-model-panel.md](colour-model-panel.md)). |
| **Annotation View** | Follows the selected reconstruction and `AppState::selected_annotation`, an `AnnotationRef` that names its node, and shows the focused annotation item while its *Edit* box is ticked ([annotation-view.md](annotation-view.md)). |
| **Track View** | Selection-driven via `PointRef` in Viewed mode, and through the focused item, which names its node, in Edited mode. Its `pt3d_<hash>_<index>` IDs already embed the per-recon content hash, so displayed IDs are already unambiguous across files. Texture maps re-keyed by `ImageRef`. |

Cross-panel selection semantics are otherwise untouched: clicking a frustum in
the 3D view selects that image, which selects its reconstruction (switching
the browser's strip if needed), loads in Image Detail, and highlights both the
reconstruction row and the camera row in the Scene panel.

### Caches

Every image/point-keyed cache re-keys by ref:

- `AppState::sift_cache: HashMap<ImageRef, CachedSiftFeatures>`
- panel-local texture caches as listed above
- `SceneRenderer` bg image: `Option<ImageRef>`

The decoded photographs are the exception. `AppState::photographs` is a
`PhotographCache` keyed by the path each photograph is read from, not by
`ImageRef`, so two nodes over one workspace share their decodes and a
renumbering edit leaves them in place
([../core/camera/photograph-cache.md](../core/camera/photograph-cache.md)).
Closing a node or the whole scene does not purge it: reopening the same file
reuses the pixels, and the cache's byte budget bounds the memory, dropping the
least recently used photographs first.

Closing a node purges its entries from every `ImageRef`-keyed cache (a `retain` on
`ref.recon != id`), releases its `ReconResources`, clears any
selection/hover/camera-view state pointing into it, reassigns pick bases, and
recomputes union bounds. The camera-view rule holds for *any* way a node
leaves the scene, not just explicit close — replacing the scene by opening a
file drops a camera view whose node is gone, rather than letting it point at
the same raw index in an unrelated reconstruction. Because `ReconId` is never
reused, a missed purge can go stale but can never alias.

The purge runs in three places, which is what the split of ownership costs:
`AppState` drops its own caches and selection, `dock.rs` asks each panel to drop
its private texture caches (`forget_recon`), and the renderer releases the GPU
bundle from `retain_nodes` on the next frame.

---

## Performance

- **Draw calls**: passes × visible nodes ≈ 4 × N. Trivial for N ≤ tens.
- **Uploads**: unchanged per node (one-time on load); membership changes touch
  only the affected node's buffers plus one small uniform write per node for
  pick bases. The existing cheap paths survive per node: frustum *color*
  writes on selection change, geometry re-upload only on
  `length_scale`/frustum-size change (now per affected node).
- **GPU memory**: linear in loaded data, same per-item budget as
  [architecture.md](architecture.md). Thumbnail atlases dominate
  (~6.25 KB × 128² × … — 625 MB at 10K cameras). Each node has an atlas of
  its own that holds all of its thumbnails while it is loaded, with no
  eviction, so N large reconstructions multiply that figure; at the 2–8 file
  design point that is acceptable.
- **Scene panel**: camera lists are virtualized (`show_rows`); per-frame cost
  is proportional to visible rows, not camera count. Point listings are
  bounded (selection/hover rows only) by design.
- **Pick decode**: binary search over ≤ tens of ranges, per readback — noise.

---

## Testing

- **Scene panel** lib tests run whole egui frames via `Context::run_ui`
  (the `track_view/body/tests.rs` pattern): tree structure, expansion
  state via explicit `CollapsingState` IDs, row click → response mapping,
  selection auto-scroll, eye and interaction-cursor toggles,
  selected-reconstruction marking, `Align to` menu gating (point mode
  disabled without feature indexes).
- **The Annotations group** (`scene_graph/tests.rs`): it is drawn only on a
  node that stores annotations, of either kind, counting both, with one row per
  annotation reading as its row text, the distances and then the edges in one
  group, before the Index Files group; a
  click reports the annotation and nothing else, the second click of a double-click
  also asks for it to be put on the bench, which the panel keeps once, and a
  Ctrl double-click does not; `app/tests.rs` has that request putting the annotation
  on the bench and raising Annotation View, never over the tree, framing a
  distance's endpoints and an edge's vertices, and raising
  nothing where the put is refused;
  the row of the selected edge is the one painted with the selection
  fill; a right-click selects nothing and opens the row's menu, whose *Edit
  on Bench* and *Delete* report the edge, *Delete* greyed while a task holds
  the node; a Ctrl-click reports
  the Ctrl-click; an annotation item is listed under Bench Annotations
  with its hover text; and items of both kinds are listed in that one group in
  the bench's own order, each row reporting its position on the whole bench. `annotations/edge/tests.rs` covers the rows' text, that
  selecting an edge leaves the image and the point selected and logs one row,
  the Ctrl-click, that selecting another reconstruction or an image, a camera
  or a point of one clears the selected edge, the selection following its
  edge through an image delete or cleared with it, the delete's row map on
  columns of mismatched lengths, undo and redo carrying the selection through
  each step's row map, the prune, and an
  image sort keeping each edge at its row with each vertex in the same
  photograph. `annotations/tests.rs` covers the one selection
  an edge shares with a measurement ([bench.md](bench.md) § "Testing").
  `ui_basic` opens a copy of the seoul_bull ground truth that
  stores two edges, finds the group and its two rows in the Scene tree, and
  checks that a click on a row selects that edge, that a Ctrl-click deselects
  it, and what `list_annotations` and `get_annotation` answer; a second test
  double-clicks a row and finds its item under Bench Annotations, focused,
  with Annotation View raised on it, then deletes the stored edge from the
  row's menu and commits the item back.
- **The point style**: a node made from a file with patch frames and bitmaps
  starts in Patches, and one with neither or with frames alone in Dots; the
  Dots/Squares/Patches selector is drawn under the Points row on a node with
  patch data and on no other; at the panel's default width (227 px) all three
  of its buttons and the `∞` toggle lie inside the panel and the word `Points`
  is drawn whole, left of the toggle; with the group expanded and a point
  selected, the selector's line lies between the Points row and the
  `selected:` row; a click on another style sets it and logs `Point style of
  <label>: Squares` or `: Dots`, and a click on the style in force logs
  nothing (`scene_graph/tests.rs`). In the renderer, exactly the points the
  atlas packed a surfel for carry `MASK_HAS_SURFEL` after a fresh upload, after
  a kept atlas and under a mark the mask writer writes over them, a deleted
  point's word is the deleted word alone, and an addition with a patch is
  marked by the additions' atlas; a node with no patch data, frames without
  bitmaps, or patch data an edit removed marks no point; the uniform and the
  patch pass follow `points_as_patches`, which `NodeDisplay::of` turns off at
  patch opacity 0 and in the Dots style (`scene_renderer/upload/tests.rs`).
- **The Colour Model row**, through the same whole frames: its text on a
  calibrated and on the identity model, without the leftover in a narrow panel;
  its button's name, the same in a panel 181, 227 and 400 points wide, and its
  status, drawn at 181 though it runs past the edge;
  its name on the same x as the groups above and below it; a click that selects
  the reconstruction, a double-click that also asks `take_colour_model_open` for
  the panel, a Ctrl double-click that does not; and its menu of three entries, which a
  click on a greyed one leaves up and on a live one closes.
- **The image menu**, through the same whole frames: `Resect Image` sits on
  image rows and not on the reconstruction row, reports the image it was chosen
  on, and is greyed -- with the refusal as its hover text -- for too few posed
  images and on a busy node, while live on a node without cluster patches, on an
  embedded-patches node and on an unposed image. The same menu
  opened on an Image Browser thumbnail lays out the same entries in the same
  order, an entry chosen there reports the action the tree reports, its greyed
  `Resect Image` hovers the tree's reason, `Add Image to Tracks` sits between
  `Resect Image` and `Move Camera` and is greyed with the step's own reason, a right click on a thumbnail selects
  nothing, and one off the thumbnails opens no menu (`image_menu/tests.rs`).
- **The Bench rows**, through the same whole frames: a click on a row of a
  node that is not selected reports `select_recon` for it, no `edit_bench_item`
  and nothing to `take_bench_edit`, and pushes no version; a double-click on a
  row of either group reports the item by its position in the whole bench and
  hands the request to `take_bench_edit`, and applied it selects the node,
  focuses the item with no version and raises Track View; applied over the item
  that is focused it pushes no version and writes no `Bench` or `Selection`
  row; and a
  double-click made while the dock is swapped out for the placeholder still
  raises the panel once the request is drained against the real dock. The
  view move is tested in
  [app/tests.rs](../../crates/sfm-explorer/src/app/tests.rs), on a node drawn
  under a similarity with a scale of 2: a double-click on a staged point's row
  ends the 3D view where the viewport's double-click on that point ends it, with
  the same position, orientation and orbit target, and still focuses the item
  and raises Track View; after a hand edit moves the patch, the orbit target
  lands on the moved patch's centre and not on the stored point; and a
  double-click on a cluster's row focuses it and leaves the view where it was.
- **The `selected:` row**, through the same whole frames: a double-click
  reports `open_point` for the selected point and hands it to
  `take_point_open` once, and a single click or a Ctrl double-click reports
  and keeps nothing. In
  [app/tests.rs](../../crates/sfm-explorer/src/app/tests.rs), the request
  applied from either the tree or the Track Table selects the point, puts its
  track on the bench, focuses it and raises Track View, ends the 3D view where
  the viewport's double-click on that point ends it, and moves nothing while a
  camera is held for Move Camera.
- **The Index Files rows**, through the same whole frames: the group row and
  both children are drawn, saying `0 of 2 current` and `none` twice on a node
  with neither file, `2 of 2 current` with the descriptor and cluster counts
  once both are built, and `none` twice once the features changed; a right-click
  on any of the three opens no menu, with both files there and with neither;
  hovering the SIFT Index row's **name** raises each of the three hover texts,
  aimed at the left end of the row rather than at its centre, which is where a
  label that sensed the pointer itself would swallow it; and a node with no
  workspace directory names none in the hover. What the states themselves mean is
  tested in the modules of [index-files.md](index-files.md) and
  [sift-index.md](sift-index.md).
- **The reconstruction row's `Switch SIFT Extraction to sfmtool`**, through the
  same whole frames: drawn **above** `Convert to Embedded Patches` on a node that
  records another feature tool, asking the dock for the switch; not drawn on a
  node that records `sfmtool`; and drawn and dead on a node whose observations are
  `.sift` feature indexes.
- **The reconstruction row's `Scale to Median Measurement...`**, through the
  same whole frames: live on the measurement fixture, drawn directly **under**
  `Bake Transform`, and reporting the node the menu was opened on while another
  node is selected; drawn and dead, with its reason as hover text, on a node
  with no measurement, on one none of whose measurements gives a factor, on a
  busy one and under a camera model proposal
  ([edits/scale-to-median-measurement.md](edits/scale-to-median-measurement.md)
  § "Testing").
- **The reconstruction row's `Add Images...`**, in
  [add_images/tests.rs](../../crates/sfm-explorer/src/add_images/tests.rs):
  drawn directly **under** `Build Patch Cover...`, reporting the node the
  menu was opened on while another node is selected, and drawn and dead on a
  node with no workspace directory ([edits/add-images.md](edits/add-images.md)
  § "Testing").
- **The reconstruction row's `Sort Images by Name`**, in
  [sort_images/tests.rs](../../crates/sfm-explorer/src/state/edits/sort_images/tests.rs):
  drawn directly **under** `Add Images...`, reporting the node the menu was
  opened on while another node is selected, and drawn and dead on a node whose
  images are in order ([edits/sort-images.md](edits/sort-images.md) §
  "Testing").
- **The reconstruction row's `Bundle Adjust...`**, through the same whole
  frames: live on an adjustable node, drawn **above**
  `Retriangulate All Points`, and reporting the node the menu was opened on
  while another node is selected; drawn and dead on a node with no inline keypoints and
  on a busy one.
- **The reconstruction row's `Refit All Points`**, through the same whole
  frames: live on an embedded_patches node with patch frames, drawn directly
  **under** `Retriangulate All Points` and **above** `Refine All Normals`, and
  reporting the node the menu was opened on while another
  node is selected; drawn and dead, with the gate's sentence, on a `sift_files`
  node, on a node with no patch frames and on a busy one.
- **The reconstruction row's `Refine All Normals ▸`**, through the same whole
  frames: a live submenu on an embedded_patches node with patch frames, drawn
  directly **under** `Refit All Points` and **above** `Fill Surface Gaps...`,
  holding `Grown Plane` and `Masked Plane` in that order and `With Settings...`
  last, each entry reporting the node the menu was opened on while another node
  is selected, with its own step; drawn and dead, with the gate's sentence, on
  a `sift_files` node, on a node with no patch frames and on a busy one.
- **The reconstruction row's `Fill Surface Gaps...`**, through the same whole
  frames: live on a node that holds patch surfaces, drawn directly **under**
  `Refine All Normals` and **above** `Expand All Track Views...`,
  reporting the node the menu was opened on while another node is selected, and
  opening its dialog on that node with nothing started;
  drawn and dead, with the gate's sentence, on a node that holds no patch
  surfaces, on a `sift_files` node, on a node with no patch frames and on a
  busy one.
- **The reconstruction row's `Expand All Track Views...`**, through the same
  whole frames: live on an embedded_patches node with patch frames, drawn
  directly **under** `Fill Surface Gaps...` and **above** `Prune Covered
  Observations...`, reporting the node the menu was opened on while another node
  is selected, and opening its dialog on that node with nothing started;
  drawn and dead, with the gate's sentence, on a `sift_files` node, on a node
  with no patch frames and on a busy one.
- **The reconstruction row's `Build Patch Cover...`**, through the same whole frames:
  drawn directly **under** `Prune Covered Observations...`, live on a node with patch
  frames, reporting the node the menu was opened on while another node is selected, and
  drawn and dead on a `sift_files` node, with a reason that names the conversion.
- **The reconstruction row's `Convert to Patch Surfaces` and `Drop Patch
  Surfaces`**, through the same whole frames: drawn directly **under**
  `Convert to Embedded Patches`, in that order; on a node with patch frames and
  no patch surfaces the conversion live and the drop dead, the reverse once the
  node is converted, and both dead on a node with no patch frames. The edits
  themselves (`state/edits/run_op/tests/patch_surfaces.rs`): the version each pushes,
  its Action Log sentence, undo and redo; a drop that renders the measured
  points' bitmaps again with the photographs at hand and keeps every other
  row, whose undo restores the bitmaps and the surface exactly; a drop with no
  photograph readable, which drops the bitmap column; and each refusal in the
  gate's sentence, logged as a failure with nothing pushed. Each is cancelled
  in `background/tests.rs` with every other cancellable operation.
- **The reconstruction row's colour model entries**, through the same whole
  frames: drawn directly **under** `Drop Patch Surfaces`, in order; on the
  demo scene's identity model only `Calibrate Colour Model...` live, which opens its
  dialog, on a calibrated model `Calibrate Images Not Calibrated...` dead and `Drop Colour
  Model` live with the model's state in its hover text, all three live on one with an image
  not calibrated, the second opening its dialog too, and all three dead on
  a node with no patch frames. The edits themselves are tested in
  `state/edits/colour_model/tests.rs`
  ([edits/calibrate-colour-model.md](edits/calibrate-colour-model.md)
  § "Testing").
- **The reconstruction row's `Clear Inconsistent Colour`**, through the same
  whole frames: drawn directly under `Drop Colour Model`; dead on the demo
  scene's identity model with the gate's sentence as its hover text, and live
  on a calibrated model, reporting the node it was opened on. The edit itself
  is tested in `state/edits/inconsistent_colour/tests.rs`
  ([edits/clear-inconsistent-colour.md](edits/clear-inconsistent-colour.md)
  § "Testing").
- **The reconstruction row's hover** names the node's file, and says the node
  came from none where it has no path; both hover the **name**, the part of the
  row the tooltip has to reach.
- **Upload tests** on the `noop` wgpu backend
  (`scene_renderer/upload/tests.rs` pattern): two-node upload produces two
  bundles; close releases one; pick bases are contiguous, non-overlapping,
  and stable under add/remove churn.
- **Pick encode/decode** round-trip unit tests, incl. boundary values
  (`base + count - 1`, sentinel, none) and the non-interactive case: a
  node with `interactive` off produces no hover/selection from readback
  dispatch, while Scene-panel selection of the same node still works.
- **State tests**: cache purge on close, selection clearing when the owning
  node closes, selected-reconstruction fallback and the
  finer-selection-clears-on-recon-switch invariant, `[` / `]` stepping with
  same-named-image carry-over (and clearing when the name is absent), label
  disambiguation.
- **Alignment round-trip**: node B built as node A under a known similarity
  (points *and* camera poses); `Align to` recovers it (camera and point modes),
  asserted on where B's points land rather than on the transform's components,
  which sidesteps the quaternion sign ambiguity. The composed
  `target.transform ∘ T_fit` chaining is verified with a pre-transformed
  target, and the same fixture checks that Rigid refuses to absorb a scale,
  that points at infinity are left out, that every failure path leaves the
  transform untouched, and that an aligned node's camera pose (what
  `enter_camera_view` builds from) lands on the target's.
- **Transform plumbing**: the `model` matrix read back the way a vertex shader
  would (noop backend), splat size scaling with a scaled node, union bounds and
  the `length_scale` seed following a transform and returning on reset, track
  rays built through it, and the transform carried onto a node that replaces
  another.
- **A reframe is a version and not a change**: after `Align to…` or a set, the
  node can undo, is not dirty, and its new version shares its predecessor's
  document serial; `Reset Transform` is undone back to the fit and the fit back
  to the identity. Every version records the framing: reframe, delete a point,
  and two undos give the reframed transform and then the original. A reframe
  after an undo truncates the redo tail, as every push does. The patch menu's
  four reframes and the bake are tested in the `display_transform` module
  ([edits/bake-transform.md](edits/bake-transform.md) § "Testing").
- **`Bake Transform` availability**: greyed on a node at identity, live once it
  carries a transform, greyed again after the bake, beside `Reset Transform`
  under the same rule.
- **Tint**: the `Tint ▸` submenu offers `Original` plus every palette entry;
  picking one writes it to that node and no other, and the menu survives the
  pick so a second color is one click away; the swatch appears on the tinted row
  only and takes no room from the others; working the menu moves no selection;
  the tint survives a node being replaced; an untinted node writes the
  all-zero `a = 0`
  uniform and a tinted one writes its color at the strength constant; the
  palette entries are mutually distinguishable and none is near-black. On the
  renderer side the tint reaches that node's `ReconUniforms` and nobody else's,
  and `frustum_colors` is asserted to write every highlight at full alpha and
  the default below it — the invariant `frustum.wgsl` gates the tint on.
- **Solo**: the row's toggle reports the node (and reports it again to switch
  off) without writing any eye, and is not swallowed by the row-wide target nor
  a source of its context menu; soloing hides every other node while leaving
  their eyes alone, and un-soloing restores them *including* one hidden before
  the solo; soloing a second node moves the solo; an eye toggled while soloed
  applies when the solo ends; closing the soloed node ends the solo, closing
  another leaves it; opening a file ends it; `[` / `]` carry it. On the renderer
  side, a node that is not effectively visible drops out of every pass and out
  of the bounds union, the all-hidden fallback still frames the loaded nodes,
  and the stats overlay counts the soloed node alone.
- `ui_basic` checks that the Scene panel's rows reach a real window,
  including the row's solo toggle: a third glyph button on a row can lay out
  under `Context::run_ui` and not in a window. It checks the context menu
  twice. After a real right-click on Windows, it checks that a context menu
  owned by the Scene row opened where the cursor was and holds a few of its
  entries (read over MCP). After a synthetic right-click over MCP on all three
  platforms, it checks every entry in order with its enabled state, `Tint`,
  `Retriangulate All Points` and `Refine All Normals` as the entries that open
  a submenu, `Align to` and `Bake Transform`
  greyed on the demo, `Scale to Median Measurement...` enabled on it, since it
  stores a distance measurement, and `Bundle Adjust...` and `Retriangulate All Points`
  enabled on it, since its observations carry their inline keypoints. The demo
  is the demo scene, an `embedded_patches` file with patch frames and
  photographs, so `Refit All Points`, `Refine All Normals`, `Expand All Track
  Views...`, `Prune Covered
  Observations...`, `Build Patch Cover...` and `Add
  Images...` are enabled, `Sort Images by
  Name` is greyed since the demo's images are in order, `Convert to Embedded
  Patches` is greyed, `Fill Surface Gaps...` is greyed since the demo holds no
  patch surfaces, `Calibrate Colour Model...` is enabled and `Calibrate Images
  Not Calibrated...`, `Drop Colour Model` and `Clear Inconsistent Colour` greyed
  since the demo holds the identity colour model, and there is no `Switch SIFT
  Extraction to sfmtool` since the demo records `sfmtool`. On a display too short for the menu, as CI's macOS runner's is, a
  listing holds the entries in the window, so the test turns the wheel over
  the menu until a listing holds nothing new and checks the entries of all
  the listings together. A
  submenu's contents exist only once it is opened, and are covered
  headlessly, as is the scrolling: in a window 400 points high `Close` starts
  below the window's bottom edge, comes into the window under the wheel and
  is pressed there, and in a window that fits the menu `Close` is pressed
  with no scrolling. The window title is covered by lib tests only:
  `window_title` decides the string on its own, and a windowed test of the
  multi-file case would need two `.sfmr` fixtures on disk.

---

## Open Questions

- Should the Image Browser optionally show *all* reconstructions as grouped
  sections instead of only the selected one? (Deferred: playback and stepping
  are per-sequence concepts; grouped display complicates both for unclear
  benefit at N ≤ 8.)
- Per-node opacity (ghosting a reference reconstruction) — cheap to add to the
  per-recon uniform block; UI slider placement is the only question.
- Should soloing more than one node at a time be possible (a set rather than an
  `Option`)? Deferred: "show only this one" has one answer, and per-node eyes
  already express "show these three". Worth revisiting only if comparing three
  or more aligned nodes turns out to be common.
