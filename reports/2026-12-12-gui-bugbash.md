# SfM Explorer bug bash — 2026-12-12: the pipeline from the GUI

Findings from driving SfM Explorer through its MCP endpoint on a release build
of `main` at 3995f890, with a viewer started by
`skills/gui-bug-bash/viewer.py launch` on random ports (23600, 45777, 27779)
and called with `sfm explorer-call`. The scope is not recent PRs but the
high-level path a person takes from photographs to a finished reconstruction,
compared with the plan for doing it by pointing and clicking:
[`specs/drafts/hand-driven-reconstruction.md`](../specs/drafts/hand-driven-reconstruction.md)
(workspaces in the scene graph, clusters files, unposed images, the growth
steps) and [`specs/drafts/file-browser.md`](../specs/drafts/file-browser.md)
(the in-viewer file browser and *Save As Next Version*). Each step was tried
in the viewer first; where the viewer had no way to do it, the CLI did it and
that is recorded in § "The pipeline today, step by step". The areas exercised
were opening files, *Build SIFT Files* and *Build Index Files*, *Resect Image*,
*Bundle Adjust*, *Retriangulate All Points*, *Convert to Embedded Patches*,
Save As, closing and quitting with unsaved changes, Undo across several
reconstructions, the Image Detail and image menus on a fresh `sfm solve`, and
a reconstruction with an unposed image, which the plan says the reader
already accepts.

## Files

The four `.sfmr` sources are `test-data/images/seoul_bull_sculpture` files and
one fresh solve, all in scratch workspaces outside the repository, so nothing
under `test-data` was written.

| label in the viewer | file | properties |
|---|---|---|
| `solve` | `seoul_bull_sculpture_colmap_i_solve_subset_v01.sfmr`, copied with its images and `.sfm-workspace.json` into a scratch workspace | 17 images, 623 points, `embedded_patches`, no `.sift` files until *Build SIFT Files* wrote them |
| `gt`, `gt2` | `seoul_bull_sculpture_ground_truth_v02.sfmr`, same scratch workspace | 17 images, 275 points (1 at infinity), `embedded_patches`, `SFMTOOL_PINHOLE` with per-image adjustments |
| `raw`, `raw2` | a fresh `sfm ws init .`, `sfm sift --extract images`, `sfm solve -i images --seed 42` of the 17 seoul_bull images in a second scratch workspace, no matching step: `sfmr/20261212-00-solve-seoul_bull_sculpture_10-17.sfmr` | 8 of 17 images registered, 336 points, `sift_files`, `SIMPLE_RADIAL`, no world unit |
| `unposed` | `gt2` written again through `SfmrReconstruction.clone_with_changes` with image 5's quaternion and translation set to NaN | 17 images, one unposed (`seoul_bull_sculpture_06.jpg`, 78 observations) |

Copies are in `bugbash-2026-12-12-23600/` and `bugbash-2026-12-12-45777/`
beside each source in the scratch workspaces.

Severity: **high** loses or corrupts data or ends the viewer, **medium**
blocks a feature or gives a wrong answer, **low** is a wrong message, display
or schema detail. Findings marked **UX** are patterns that follow from
behaviour each spec allows on its own, reported because the combination
misleads a person working through the pipeline.

## Summary

| # | Severity | Area | Finding |
|--:|---|---|---|
| 1 | high | 3D view, image menu | Looking through an unposed image sets the 3D camera to NaN, and the next fit panics and ends the viewer |
| 2 | high | MCP `close_reconstruction` | Closing a reconstruction with unsaved changes discards them with no refusal, where `quit` refuses and the GUI's Close asks |
| 3 | medium, UX | Undo, node menus | Ctrl+Z after an edit chosen from a reconstruction's right-click menu undoes a different reconstruction's edit |
| 4 | medium, UX | Index files, Save As | A reconstruction saved under a new name loses its index files when it is next opened, so each version needs *Build Index Files* again |
| 5 | medium, UX | Pipeline hand-off | A fresh `sfm solve` opens nearly read-only: every Image Detail action is greyed, and two separate conversions stand between it and editing |
| 6 | low | Resect Image | The refusal names *Build Index Files* as the remedy when that entry is itself greyed for want of `.sift` files |
| 7 | low | Measurements | Refusing a new measurement on a `sift_files` reconstruction says "then put the point on the bench again" |
| 8 | low | Index files | `open_index_files` reports paths with `/`, `build_index_files` with `\`, for the same field |
| 9 | low | Open | Opening a photograph reports "ZIP error: invalid Zip archive: Could not find EOCD" |
| 10 | low | Save As | Save As suggests the node's label as the file name, which is the file being saved over, or `solve_v02 (2).sfmr` for a file opened twice |
| 11 | low, UX | File menu | No drag-and-drop of `.sfmr` files and no recent-files list |

## 1. Looking through an unposed image sets the 3D camera to NaN, and the next fit ends the viewer

An image whose rotation and translation are NaN has no pose, and
`hand-driven-reconstruction.md` § "What already exists" says such a file reads,
writes and loads, and that "the image menu greys the entries that need a
pose". The look-through gesture does not check for a pose. The 3D camera takes
the NaN pose, the viewport goes blank with `Pos: [NaN, NaN, NaN]`, and a
following fit panics.

Steps, on the `unposed` copy:

1. `open_reconstruction {"path": ".../unposed.sfmr"}`; `get_camera_image
   {"camera_image": 5}` gives `quaternion_wxyz: [null, null, null, null]`,
   `center: [null, null, null]`, `observations: 78`.
2. In the Image Browser, `click` with `count: 2` on the thumbnail of
   `…06.jpg` (G2's look-through). `get_scene` then gives `view.position: [null,
   null, null]`, `world_up: [null, null, null]`, `looking_through: {…
   "camera_image_index": 5}`, and the status line reads *Looking through
   seoul_bull_sculpture_06.jpg*. The screenshot is an empty viewport.
3. `set_view {"exit_camera_view": true}` and `press_key Z` leave the
   position at NaN.
4. `set_view {"fit": null}`: the reply is *The viewer dropped the request
   without answering*, and the process has ended. `viewer.log`:
   `panicked at crates\sfm-explorer\src\viewer_3d\camera.rs:268:58: called
   Option::unwrap() on a None value`.

Two more ways into the same state:

- The image menu on the unposed thumbnail lists *Resect Image* and *Add Image
  to Tracks* greyed but *Move Camera* live. Choosing it enters camera view
  through the NaN pose first, and only then writes *Cannot move the camera:
  That image carries no pose to move.* The wire's `move_camera_image` refuses
  the same image up front (*image 5 carries no pose to move*).
- Pressing M with the image selected says *Look through a camera first --
  select an image and press Z*, and Z on this image is step 2.

Looking through a posed image afterwards (`set_view {"look_through":
{"camera_image": 2}}`) gives the view a finite pose again, if it is done
before anything asks for a fit.

**Expected:** look-through, Z and Move Camera are refused on an image with no
pose, and the menu greys *Move Camera* with the reason, as it greys *Resect
Image*. The fit should not panic on a non-finite camera either: `fit_points`
sorts with `partial_cmp(...).unwrap()` at
[`viewer_3d/camera.rs:268`](../crates/sfm-explorer/src/viewer_3d/camera.rs),
and its 20th and 80th percentiles are taken by hand rather than through
`sfmtool_core::numeric` (STANDARDS.md). The unposed image is a state the plan
makes common (§ 3, *New Reconstruction* creates a reconstruction in which
every image is unposed), so this blocks that work as well.

> _Status (2026-12-12): **Done** — every look-through entry on `Viewer3D` now
> asks one check, `viewer_3d::look_through_refusal`, before it computes a pose:
> a double-click, Z, a Scene tree row, a Camera Intrinsics link, a Track View
> row, a measurement endpoint and *Move Camera* write a failed Action Log row
> naming the image; a `,`/`.`, `[`/`]` or playback step onto the image leaves
> camera view; `set_view`'s `look_through` and `bench_observation` forms refuse
> the call naming the image. The image menu greys *Move Camera* on an unposed
> image with the reason as hover text. The fit takes its percentiles through
> `sfmtool_core::numeric`, leaves non-finite points out, frames a non-finite
> camera from the starting camera, and a camera row's Zoom to Fit leaves
> unposed images out; branch `bugbash-fix-01-unposed-look-through`._

## 2. `close_reconstruction` discards unsaved changes without a refusal

`saving.md` § "The close prompt": "Closing a node whose cursor is not at its
file … puts up one modal titled "Unsaved changes"". The `quit` tool refuses in
the same state and offers `force_quit_no_confirmation_no_save`. The
`close_reconstruction` tool has no such check: it closes a dirty node at once
and the edits are gone, with no undo since the node no longer exists.

Steps:

1. `convert_to_embedded_patches {"reconstruction_label": "raw"}` and
   `create_bench_measurement {…}`: the replies say `"dirty": true` (cursor v8,
   disk serial v0).
2. `close_reconstruction {"reconstruction_label": "raw"}` replies
   `{"closed": ["raw"]}`. Nothing asked.
3. `quit` then replies `"discarded": []`, because the dirty node is already
   gone.

For comparison, on `raw2` after `delete_point`, the reconstruction's
right-click menu *Close* puts up *Unsaved changes — raw2 has changes that are
not on disk* with Save / Don't Save / Cancel.

The tool's description says only "This removes it from the viewer; it does not
delete or modify any file", and it is annotated `destructiveHint: false`
([`mcp-server.md`](../specs/gui/mcp-server.md) § annotations), so an agent has
no reason to expect it to lose work. The handler,
`close_reconstruction` in
[`mcp/write.rs`](../crates/sfm-explorer/src/mcp/write.rs), calls
`close_node` / `close_all` directly.

**Expected:** refused while the node (or, with `all`, any node) is dirty,
naming it, with a long-named override like `quit`'s.

> _Status (2026-12-12): **Done** — `close_reconstruction` is refused while a node it would close is dirty, naming the dirty reconstructions in the close prompt's sentence as `quit` does, and takes `force_close_no_confirmation_no_save` to close and lose the changes, its reply's `discarded` naming them. The tool has its own `ToolKind::Close` (kind `close` in the catalog) and is annotated `destructiveHint: true`, as `quit` is for the same reason; `mcp-server.md`, `saving.md` § "The close prompt" and the glossary say so, branch `bugbash-fix-02-close-unsaved`._

## 3. Ctrl+Z after a right-click edit undoes a different reconstruction

Two rules that each hold on their own combine badly. G3 says a right-click
"selects nothing", so an edit chosen from a reconstruction's right-click menu
leaves the selection where it was. `edit-history.md` says "the Edit menu and
its shortcuts act on the selected reconstruction". So after running an edit
from one node's menu, Ctrl+Z steps back a *different* node, and neither the
Edit menu nor the shortcut names the node or the step it will undo.

Steps, with `raw2` and `gt2` open and `gt2` selected (the last file opened is
selected):

1. `delete_point {"reconstruction_label": "gt2", "point": 10}`: gt2 v1 → v4.
2. Right-click the `raw2` row in the Scene tree and choose *Retriangulate All
   Points*: *Retriangulated raw2: 335 of 335 points moved* (v3 → v5). The
   selection is still `gt2`.
3. `press_key Z` with `control` over the 3D viewer. The Action Log reads
   *Undo: Deleted point 10 in gt2 (v4 → v1)*; raw2's cursor stays at v5.

Opened over the same state, the Edit menu shows *Undo Ctrl+Z* greyed when the
selected node has nothing to undo, even though the node just edited does,
again without saying which node it is about.

The same split applies to File ▸ Save and Ctrl+S, which act on the selection,
while the reconstruction's right-click menu, where every pipeline step is
offered, has no *Save*. A person working through the pipeline from that menu
has to remember to left-click the row before saving or undoing.

**Suggested direction:** label the Edit menu's entries with their target
(*Undo Retriangulate All Points in raw2*), and either have an edit from a node
menu make that node the one the Edit menu acts on, or add *Save* and *Undo* to
the node menu. Either is a design change to G3 or `edit-history.md`, so this
is reported for a decision rather than as a defect.

## 4. Index files do not follow a reconstruction to a new file name

Index files are `<stem>-sift-index.kdf` and `<stem>-cluster-patches.matches`
beside the `.sfmr` ([`index-files.md`](../specs/gui/index-files.md) § "Where the
files live"), so every Save As to a new name leaves them behind under the old
stem. In the session they stay open, so nothing looks wrong until the new file
is opened again.

Steps:

1. On `solve`: `build_sift_files`, `build_index_files` (37,162 descriptors,
   5,103 clusters), `resect_camera_image {"camera_image": 3}`.
2. `save_reconstruction {"path": ".../solve_v02.sfmr"}`; the node becomes
   `solve_v02` and `index_files` still says `current` for both, at the
   `solve-…` paths.
3. `open_reconstruction` on `solve_v02.sfmr`: the new node `solve_v02 (2)`
   has both index files `none`, looking for `solve_v02-sift-index.kdf`.
   *Resect Image* is greyed on it.
4. `open_index_files` with the old `solve-…` paths makes both `current` again,
   but only for the session.

This is the first item of `hand-driven-reconstruction.md` § "Order of work"
(the workspace's index files under `<workspace>/indexes/`), which says it
"fixes the index lost on every new version of a `.sfmr`". It is reported here
because the versioning workflow the file-browser draft builds on (*Save As
Next Version*) makes it happen on every save. Related: two reconstructions of
one workspace (`solve` and `gt`) each need their own build of the same `.sift`
files, and the index of `raw2` covers only its 8 registered images, not the
workspace's 17, so the planned *Resect Image* on unposed images would have no
clusters for the images not yet in the reconstruction until the workspace index
lands.

> _Status (2026-12-26): **Partially done** — the SIFT index is the workspace's, in `.sfm-sift-indexes/` under a key of its images, so a reconstruction saved under another name finds it. The cluster patches are still `<stem>-cluster-patches.matches` beside the `.sfmr` ([`drafts/workspace-cache.md`](../specs/drafts/workspace-cache.md) § "Migration" plans their move), branch `workspace-cache-index-in-workspace`._
>
> _Status (2026-12-27): **Done** — the cluster patches are the workspace's too, in `.sfm-cluster-patches/` under a key of the index's key and the build's settings, so a reconstruction saved under another name finds both files, branch `workspace-cache-cluster-patches`._

## 5. A fresh `sfm solve` opens nearly read-only

The hand-off from the CLI pipeline to the viewer is where a person meets the
viewer first, and a fresh `sfm solve` output is the case the viewer supports
least. On `raw` (`sift_files`, `SIMPLE_RADIAL`):

- **Image Detail's right-click menu is entirely greyed**: *Create Track Here*,
  *Edit on Bench*, *Find Nearby Tracks*, *Start cluster on the bench here*,
  *Add observation to bench track here*, *New Measurement from Here*, *Save
  Patch...*. The refusals behind them all name the same prerequisite:
  *Bench editing needs embedded patches, and raw keeps its patches in .sift
  files (sift_files) … Convert it with Convert to Embedded Patches (the
  reconstruction's menu in the Scene panel …)*. The entry that removes the
  block is in a different panel's menu, two-thirds of the way down a list of 19.
- **Bundle Adjust cannot refine the camera**: the dialog greys *Release focal
  length* and *Release lens distortion* (and the per-image focal, radial and
  rolling-shutter boxes) for `SIMPLE_RADIAL`, by design
  ([`edits/bundle-adjust.md`](../specs/gui/edits/bundle-adjust.md)), until the
  camera goes through Camera Intrinsics' *Switch Model…* to `SFMTOOL_PINHOLE`.
  The dialog has no way to start that switch.
- **Nothing shows that the solve registered 8 of 17 images.** The Image
  Browser lists the 8, and nothing in the viewer refers to the other 9; there
  is no way to add them (the plan's *Add Images*, § 3).

Each piece is specified, so this is a pattern rather than a defect: the CLI
writes the form the viewer edits least, and the conversions are found by
reading refusals. Options: offer the conversions where the block is met (a
button in the refusal, or an entry in the Image Detail menu), have `sfm solve`
write a reconstruction the viewer can edit, or open a `sift_files` file with a
one-line banner naming *Convert to Embedded Patches*.

## 6. Resect Image's refusal names a remedy that is greyed

On `solve`, an `embedded_patches` file with no `.sift` files yet,
`resect_camera_image {"camera_image": 3}` is refused with *Resect Image reads
this reconstruction's cluster patches file, and none is open. Build Index
Files (the Index Files row in the Scene tree) makes it.* Following that,
`build_index_files` is refused with *No .sift file of solve could be found,
so there are no descriptors to index*, and the menu entry is greyed. *Build
SIFT Files*, the step actually missing, is named by neither. After
`build_sift_files` (17 written) both steps work. A refusal at the end of a
chain of prerequisites should name the first missing step.

> _Status (2026-12-12): **Done** — every refusal that wants the index files
> (Resect Image, Create Track Here's all-members refusal, the descriptor
> search) now ends on one sentence, `AppState::index_files_remedy`, that
> names the first missing step: save first, then *Build SIFT Files and then
> Build Index Files* on a node with no `.sift` file (or why its `.sift` files
> cannot be built), then the build alone. *Build Index Files*' own refusal for
> want of `.sift` files ends naming *Build SIFT Files* in the Scene tree,
> Track View and on the wire. Specified in `index-files.md` § "Naming the
> first missing step", branch `bugbash-fix-03-resect-refusal-remedy`._

## 7. A refused measurement is told to put the point on the bench again

On a `sift_files` reconstruction, `create_bench_measurement {"camera_image":
3, "pixel": [81, 221]}` (Image Detail's *New Measurement from Here*) is
refused with the bench-track message, ending *…then put the point on the
bench again.* No point was involved; the remedy for a measurement is to
convert and then start the measurement again.

> _Status (2026-12-12): **Done** — the view-only sentence now ends in what to do after the conversion for the step refused (`bench::ViewOnlyStep`): *then put the point on the bench again.* for a step on a track, *then start the cluster again.* for starting a cluster, *then start the measurement again.* for `create_bench_measurement` and *New Measurement from Here* (its disabled-entry hover in Image Detail's menu and the 3D view's point menu too), *then edit the measurement again.* for a measurement's label, stated distance and endpoints, and *then commit the measurement again.* for its commit; specs updated and each caller's text pinned by tests, branch `bugbash-fix-04-measurement-refusal-text`._

## 8. The same index path field uses two separators

`index-files.md` § "Where the files live" says both paths "are spelled in the
platform's own separator". After `build_index_files`, `get_scene` reports
`index_files.sift_index.path` with backslashes on Windows. After
`open_index_files {"sift_index_path": "C:/…/solve-sift-index.kdf", …}`, the
reply and `get_scene` report the path with forward slashes, as given. A
caller comparing paths, or a person reading the Scene tree's hover text, sees
two spellings of one file.

> _Status (2026-12-12): **Done** — `open_sift_index` and `open_cluster_patches` rebuild a path they are given from its components, as the build's paths are, so an opened index file is kept, shown on the wire and in the Scene tree, and logged in the platform's own spelling; the same split in a node's own `path` is recorded in `2026-12-12-findings-bugbash-fix-05-index-path-separators.md`, branch `bugbash-fix-05-index-path-separators`._
>
> _Status (2026-12-15): **Done** — a node's own `path` is now rebuilt from its components where it is opened and where a Save As re-points it, so `get_scene` gives the node and its index files one spelling, and `specs/gui/mcp-server.md` § "`get_scene`" states it; the findings file is retired, branch `fix-1214b-09-recon-path-spelling`._

## 9. Opening a photograph reports a ZIP error

`open_reconstruction` on `…/images/seoul_bull_sculpture_01.jpg` is refused
with *Failed to load …jpg: ZIP error: invalid Zip archive: Could not find
EOCD*, and on the images directory with *it is not a file*. File ▸ Open filters
to `.sfmr`, but the command line (`sfm-explorer FILE`) and the wire do not. A
person who tries to start from photographs, which is what the plan's *New
Workspace...* is for, should be told that the viewer opens `.sfmr` files and
how to make one, not that a ZIP footer is missing.

> _Status (2026-12-12): **Done** — an open now refuses, before the read, a
> directory and a file neither named `.sfmr` nor starting as a ZIP archive,
> saying that SfM Explorer opens `.sfmr` reconstruction files and naming the
> ones a directory holds or giving the `sfm solve --incremental` command
> that makes one, after `sfm ws init` when the photographs are in no
> workspace; a damaged `.sfmr` keeps the reader's
> error, and File ▸ Open and the command line still open the other files
> given (`refused_before_read` in `state/open.rs`), branch
> `bugbash-fix-06-open-non-sfmr-message`._

## 10. Save As suggests the open file's own name

`save_as_with_dialog` in [`app/save.rs`](../crates/sfm-explorer/src/app/save.rs)
suggests `format!("{}.sfmr", node.label)`. For an ordinary node that is the
file being edited, so accepting the dialog writes over it (after the
platform's overwrite question). For a file opened twice the label carries the
display suffix the scene adds, so the suggestion is `solve_v02 (2).sfmr`
(label observed in `get_scene` after a second `open_reconstruction` of
`solve_v02.sfmr`; suggestion read from the code). The file-browser draft's
*Version+* is the planned answer for the first case; the second should strip
the suffix.

> _Status (2026-12-12): **Done** — Save As now suggests the next version of
> the node's file, built from its stem and never its label: a `_vNN`/`-vNN`
> ending goes up by one keeping its width, any other stem, a solve's
> `…_10-17` included, gets `_v01`, and the number skips the versions already
> in the directory (`next_version_file_name`, `AppState::save_as_suggestion`);
> Save As Minimal suggests `<stem>-minimal.sfmr`. The rule is in
> `specs/gui/saving.md` § "The suggested name", which the file-browser
> draft's *Version+* now cites in place of its own digits-before-the-extension
> rule, branch `bugbash-fix-07-save-as-suggested-name`._

## 11. No drag-and-drop and no recent files

The File menu has *Open...*, *Save*, *Save As...*, *Save As Minimal...*, *Save
Patch...*, *Close All*, *Load Demo Data...* and *Quit*. There is no recent-files
list, and the viewer does not handle a file dropped on its window (no
`DroppedFile` handling anywhere under `crates/sfm-explorer/src`). Both are the
usual ways back into the last piece of work, and the CLI-first pipeline
produces dated file names (`20261212-00-solve-…_10-17.sfmr`) that are
awkward to find again in a native dialog. Read from the code and the menu.

> _Status (2026-12-13): **Partially done** — `.sfmr` files dropped on the window open as File ▸ Open opens the files picked in its dialog: the event loop keeps each `WindowEvent::DroppedFile`, and the next frame hands the drop to `AppState::open_dropped`, which calls `AppState::open_files`, so the files of one drop are one background open and a photograph or a directory is refused on a row of its own (`background-tasks.md` § "Opening a file", `scene-graph.md` § "Loading, CLI, Window Title"). *Open Recent* is still open: the viewer keeps nothing per user that it writes itself (it reads `~/.sfm-explorer-default-layout.json` only when a person saved it, and `panel-layout.md` says it never restores its last state), so the list needs a maintainer to choose where a store the viewer writes lives on each platform, its format and versioning, and whether keeping the paths of opened files on disk is acceptable, branch `bugbash-fix-10-drag-drop-recent-files`._

## The pipeline today, step by step

What a person can and cannot do from the viewer, step by step from photographs
to a finished file, against the two drafts. "CLI" means the step was done on
the command line because the viewer has no way to do it.

| Step | Today | Plan |
|---|---|---|
| Make a workspace from a folder of photographs | CLI (`sfm ws init`) | *File › New Workspace...* (hand-driven § 1, order of work item 9, last) |
| Extract SIFT | In the viewer only once a reconstruction exists: *Build SIFT Files* on a node. Otherwise CLI | *New Workspace...* runs it |
| Match / cluster | CLI (`sfm match`); the viewer's *Build Index Files* clusters the node's own images only (finding 4) | Workspace index files, then *Build Cluster Patches* and *Load Clusters File...* (§ 2) |
| Create a reconstruction | CLI (`sfm solve`). Opening a photograph or folder is refused (finding 9) | *New Reconstruction*, *Add Images* (§ 3) |
| Estimate intrinsics | CLI only (`sfm estimate-intrinsics`); the viewer's *Switch Camera Model…* refits an existing camera | *Estimate Intrinsics*, *Set Camera* (§ 4) |
| Seed: two views or affine | Not available | *Start from Two Images*, *Start from Images (Affine)* |
| Register images | *Resect Image* on posed images only; the image menu greys it on an unposed one. Images the solve did not register are not in the file at all (finding 5) | *Resect Image* on unposed images, *Resect Next Images*, next-best-view badges |
| Triangulate | *Retriangulate All Points*, *Create Track Here*, the bench | *Triangulate Clusters*, the cluster table |
| Bundle adjust | *Bundle Adjust...*, focal and distortion only on `SFMTOOL_PINHOLE` / fisheye models (finding 5) | Point-subset options and the focal plot added |
| Fix scale | *New Measurement from Here*, stated distance, *Scale to Median Measurement...* (needs embedded patches) | unchanged |
| Save a version | *Save As...* with a hand-typed name; index files left behind (findings 4, 10) | *Save As Next Version*, Version+ (file-browser draft) |
| Export (COLMAP, nerfstudio) | CLI only | not in either draft |
| Undo any step | Yes, per reconstruction, but by selection (finding 3) | "Every step is an edit" |

Two things the drafts may want to account for:

- **Version+ and the CLI's file names.** The file-browser draft takes "the run
  of digits just before the extension" as the version. `sfm solve` writes
  `20261212-00-solve-seoul_bull_sculpture_10-17.sfmr`, whose last digits are
  the image range, so Version+ would propose `…_10-18.sfmr`, a name that reads
  as a different image range. Either `sfm solve` names its output in the
  `_vNN` form, or Version+ treats a name not already ending in `_vNN` as
  having no version and appends `_v02`.
- **A modal native dialog stops the MCP endpoint.** File ▸ Open, Save As, and
  the index-file and layout choosers are `rfd` dialogs, so while a person has
  one open an agent's calls wait. The file-browser draft replaces the Open and
  Save As ones; the index-file choosers (carried finding below) and the layout
  dialogs stay native under it.

## Carried from findings files

From `reports/2026-12-11-findings-save-as-dialog-directory.md`, § GUI:

**The SIFT index and cluster patches choosers open wherever the platform's dialog last was**

- **Location:** [`crates/sfm-explorer/src/dock.rs`](../crates/sfm-explorer/src/dock.rs),
  the `open_sift_index` (`.kdf`) and `open_cluster_patches` (`.matches`)
  handlers, each an `rfd::FileDialog` with a filter and no `set_directory`.
- **Problem:** Both pick a file that belongs to the node's workspace, yet the
  dialog opens in whatever directory the platform last used, so the user
  browses to the workspace by hand each time. Every other node-scoped dialog
  in the viewer now opens beside the node's file or a directory the session
  remembers (Save As, Save As Minimal, Save Patch, Load Patch). Not confirmed
  by running; read from the code.
- **Proposed fix:** Open both in the node's workspace directory
  (`SfmrReconstruction::workspace_dir`, the tree the feature and
  index files are written under), else the node's file's directory (`SceneNode::file_directory`), in a
  small `AppState` helper with a headless test, as `save_dialog_directory`
  does.
- **Effort:** Small.
- **Risk:** Low; only where a native dialog starts.

> _Status (2026-12-12): **Done** — each *Open...* dialog now opens in the directory of the file of its kind open beside the node, else in the node's `.sfmr` directory, through `AppState::sift_index_dialog_directory` and `AppState::cluster_patches_dialog_directory`, with a headless test in `index_files/tests.rs`; `index-files.md` and `sift-index.md` say so. Not the workspace directory the proposed fix names: a build writes both files beside the `.sfmr` (`index-files.md` § "Where the files live"), not under the workspace, branch `bugbash-fix-08-index-chooser-directory`._

## Ruled out as by design

- The window title shows `*` only for the first-opened reconstruction, so a
  dirty second node does not mark the title (`scene-graph.md` § "Loading, CLI,
  Window Title").
- A file opened a second time becomes a second node, `solve_v02 (2)`, with
  `already_open: true` (`mcp-server.md`, `open_reconstruction`).
- Save As relabels the node to the new file's stem (`saving.md`).
- Bench steps (`create_bench_track` on a `sift_files` node) push a version
  without making the node dirty (`bench.md`).
- Bundle Adjust greys focal and distortion releases on `SIMPLE_RADIAL`
  (`edits/bundle-adjust.md`); listed in finding 5 as part of a pattern.
- A right-click selects nothing (G3) and the Edit menu acts on the selection
  (`edit-history.md`); their combination is finding 3.
- `get_widgets` and `click` name panels by id (`scene`, `image_browser`), not
  by tab title.

## Checked and found working

- `build_sift_files` on an `embedded_patches` node with no `.sift` files (17
  written), then `build_index_files` (background task with phases), and the
  index state reaching `current`.
- `resect_camera_image` on `embedded_patches` and on `sift_files` nodes, with
  the report in the reply and the Action Log.
- `bundle_adjust` with defaults on a `sift_files` node, and the Bundle Adjust
  dialog's layout and its *Cancel*.
- `convert_to_embedded_patches` on a fresh `sfm solve`, after which
  `create_bench_measurement` is accepted and auto-commits.
- `save_reconstruction` with a path on a `sift_files` node, minting a version
  for the gathered keypoints.
- The right-click *Close* on a dirty node puts up *Unsaved changes* with Save,
  Don't Save and Cancel, and Cancel keeps the node.
- `quit` without the force flag on a clean scene.
- `open_index_files` adopting another node's files for the session.
- The image menu greys *Resect Image* and *Add Image to Tracks* on an unposed
  image; `move_camera_image` refuses it.
- Looking through a posed image after the NaN view of finding 1 restores a
  finite view.
- Track View's empty-state hint names *Start cluster on the bench here*, which
  is the entry's name in Image Detail's menu.
- `probes/schema_lint.py`: 0 findings over 126 tools.
