# Add Images

An action of a reconstruction row's menu that adds photographs of the
workspace to the reconstruction as images **without poses**, and installs the
answer as the reconstruction's next **version**, which an undo steps back out
of. It is how a person brings in frames a solve left out, or photographs taken
later of the same place, before posing them. A dialog lists the photographs in
the reconstruction's own image directories that it does not hold, with the
camera each would be read through, and the person checks the ones to add. The
new images are appended after the existing ones, so no image or point index
moves; each observes no point and draws no frustum until something gives it a
pose.

The mechanism, the camera rule and what a new image row holds are
[../../core/reconstruction/add-images.md](../../core/reconstruction/add-images.md).
This spec is the viewer's share: the entry, the dialog, the background step,
the version and the log, and how the viewer shows an image with no pose.

Related specs: [../scene-graph.md](../scene-graph.md) § "Tree rows" (the
reconstruction row's menu), [../background-tasks.md](../background-tasks.md)
(the worker it runs on), [../document-model.md](../document-model.md) and
[../edit-history.md](../edit-history.md) (the version it pushes),
[../mcp-server.md](../mcp-server.md) (`add_camera_images` and
`list_camera_image_candidates`), [README.md](README.md) (the other edit
families). It is the first step of
[../../drafts/hand-driven-reconstruction.md](../../drafts/hand-driven-reconstruction.md)
§ 3 to be built.

## Invocation

`Add Images...` is an entry of the **reconstruction row's context menu** in
the Scene tree (G3 of [../interaction-rules.md](../interaction-rules.md)),
directly under `Prune Covered Observations...` and above `Build SIFT Files`, the
step that follows it: an added image has no `.sift` file until that entry
builds one. *Sort Images by Name* is the one entry between them. It acts on
the node the menu was opened on, not on the selection.
Over MCP the same step is `add_camera_images`, and the dialog's list is
`list_camera_image_candidates` ([../mcp-server.md](../mcp-server.md)).

The entry is greyed out, with the reason as its hover text, for the first of
these that holds:

1. an operation is running on the node (the background task's busy sentence);
2. a camera model proposal is open on the node;
3. the node groups its images into rig frames;
4. the node's observations are `.sift` feature indexes, with the hint to
   *Convert to Embedded Patches* first;
5. the node has no workspace directory to find photographs in.

The last three are the core edit's refusals of the whole reconstruction, in its
words (`add_images::node_refusal` in
[add_images.rs](../../../crates/sfm-explorer/src/add_images.rs)). The entry,
the step and the MCP tools refuse with the same sentence
(`AppState::add_images_refusal`).

## The dialog

Choosing the entry opens the **Add Images** dialog
(`AppState::open_add_images`, `AddImagesPrompt`), a window over the dock in the
shape of the Bundle Adjust dialog: Enter adds and Escape cancels, and Enter
does nothing while `Add` is greyed. It closes when its node is closed.

**What it lists.** The node's **image directories** are the directories its
image names are in, relative to the workspace. The dialog lists every file
directly in one of them whose extension is `.png`, `.jpg`, `.jpeg`, `.tif`,
`.tiff` or `.bmp` in any case (the extensions `sfm sift` and `sfm solve` take
from a directory,
`sfmtool_core::workspace::PHOTOGRAPH_EXTENSIONS`, read by
`is_photograph_file_name`, which leaves the drawings out; see
[workspace.md § Which files are photographs](../../workspace/workspace.md#which-files-are-photographs)),
which is not a [drawing](../../cli/image-feature/sift-command.md#drawings) that
`sfm sift --draw` writes (`f_9.sift.jpg`), whose name is an
image name, and which the node does not hold, in the image name order
(`compare_image_names`, so `f_9.jpg` comes before `f_10.jpg`). Subdirectories
and other directories are not walked, so a photograph of a
[nested workspace](../../workspace/workspace.md#nested-workspaces) is listed only
when the node already holds an image from its directory. The dialog does not say which files it
leaves out. Listing reads each file's header for its
size (`image_dimensions`) and decodes no pixel; the list is made when the
dialog opens.

**One row per photograph**, with a checkbox, the image name, its size and its
camera. No row is checked when the dialog opens. `Select All` checks every row
that can be added and `Select None` clears them.

- **The camera** is the one `choose_camera` gives, shown with how it was
  chosen: *Camera 0 (sequence neighbour)* when it is the camera of the nearest
  image of the photograph's numbered sequence, whose name the hover text
  gives, and *Camera 0 (only camera of its size)* when no sequence image has a
  camera of its size and one camera of the reconstruction does. A drop-down
  offers every camera of the photograph's size, and a camera picked there
  reads *Camera 1*.
- **Several cameras of its size and no sequence to choose by**
  (`CameraChoice::Ambiguous`): the row reads *Choose a camera* until one is
  picked from the drop-down.
- **No camera of its size** (`NoCameraOfSize`), or a header that cannot be
  read: the row is greyed, its checkbox cannot be checked, and its hover text
  gives the reason, in the core edit's words for the first. No camera is
  fitted here.

**`Browse...`** opens the native file dialog in the workspace directory, for
any number of photographs from anywhere inside the workspace. Each is listed
checked, in the image name order, or checked where it is listed already. A file
outside the workspace, one that is not a `.png`, `.jpg`, `.jpeg`, `.tif`,
`.tiff` or `.bmp` (`has_photograph_extension`, so a photograph that is named
like a drawing can be added here), one whose
path is not an image name, and an image the node holds are refused, the
sentence shown in the dialog under the list (`add_images::browsed_name`).

**`Add`** is greyed with the reason when the node is busy, when no row is
checked, and when a checked row has no camera chosen; otherwise it starts the
step with the checked photographs, in the list's order, each with the camera
its row shows, and closes the dialog. `Cancel` closes it.

## What runs

The step is a **background operation**, `Add images` (`Operation::ADD_IMAGES`,
slow queue, locks its node), since it decodes every photograph it adds; the
Background panel shows its progress, one count per photograph, and offers
Cancel. What crosses to the worker is a clone of the value at the cursor and
the list of images. The overlay is folded in when there is one, and the core
edit runs (`AppState::add_images_job`). A refusal of one image, which needs its
photograph's header or pixels and so is found on the worker (a name already in
the reconstruction since the dialog opened, a photograph that cannot be read,
a camera that is not its size), fails the step with the core edit's sentence,
and nothing is added. A refusal to begin, a busy node or an empty list, is a
failed Action Log row and starts nothing.

A cancelled run pushes no version and logs `... cancelled`.

## The version and the log

The answer lands as one version labelled `Added <n> images`, under the
identity point map: every image and point keeps its index, the new images being
the last ones. The Action Log row reads *"Added 2 images to dino, without
poses"*. The frame that installs it drops the panels' caches for the node, as
for every background bulk edit. `Ctrl+Z` takes the images back out. An image
that belongs in the middle of its sequence is left after the last one;
*Sort Images by Name*, the entry under this one, puts every image in the image
name order ([sort-images.md](sort-images.md)).

The node's index files then describe another set of images, and the viewer
says so: once an added image has a `.sift` file, the workspace has no SIFT index of
the node's images until one is built, and the cluster patches are stale
([../../core/reconstruction/add-images.md § What else goes
stale](../../core/reconstruction/add-images.md#what-else-goes-stale)).

## An image with no pose in the viewer

An added image has no pose until a later step gives it one, and the panels
show it as such:

- **The Scene tree** lists it under *Camera Images* with the others, and its
  camera's row frames the posed images only (`camera_world_centres`).
- **The Image Browser** draws a `no pose` mark in the corner of its
  thumbnail, and the strip's tooltip ends the image's line with `, unposed`
  ([../multi-panel-image-browser.md](../multi-panel-image-browser.md) § "Image
  Browser"). The thumbnail is the one the edit stored where the file carries
  thumbnails. Where it carries none, the node's display column, built when it
  opened, has no row for the new name, and `AppState::drive_thumbnail_fills`
  reads one (the image's `.sift` thumbnail, else its photograph, decoded
  whole where it has no current mipmap, a decode the open leaves to *Build
  mipmaps* for an out-of-core photograph) and appends it
  (`DisplayThumbnails::with_names`). That is a new build of the column, so the
  strip reloads its thumbnails and its minibar barcode from it, the new row
  included, wherever it is scrolled.
  Until the row lands the cell is the empty dark fill.
- **The 3D view** draws no frustum for it, so it cannot be picked there
  (`frustum_geometry`), and does not look through it: a double-click on its
  thumbnail (G2 of [../interaction-rules.md](../interaction-rules.md)) or
  `Z` is refused, and a step onto it in camera view leaves camera view, as
  for any image with no pose ([../camera-views.md](../camera-views.md)
  § "Viewing camera N (common operation)").
- **The image menu** greys the entries that need a pose, as for any unposed
  image ([../scene-graph.md](../scene-graph.md) § "Image menu"). Resect Image
  is not one of them: it gives the image its pose
  ([resect-image.md](resect-image.md) § "An unposed target").

## Testing

Lib tests in
[add_images/tests.rs](../../../crates/sfm-explorer/src/add_images/tests.rs),
over the embedded demo with a 32 x 24 camera and its images named
`frames/f_1.jpg` to `frames/f_8.jpg`, in a temporary workspace holding their
photographs and a few others: the list is the own directory's photographs the
node lacks, by extension in any case and without the drawings of `sfm sift
--draw`, in the image name order, each with the
camera the rule chooses, and a photograph of no camera's size refused;
`Browse...` takes a photograph from another directory of the workspace and one
named like a drawing, and refuses one outside it, one the node holds and a text
file, lists the one it takes checked and in order, and shows the refusal; through headless frames of
the dialog, nothing is checked at first and Enter then adds nothing, an
ambiguous row needs a camera, a no-camera row cannot be checked, Enter adds the
checked rows with their cameras unless the node is busy, and Escape or a
closed node closes it; the entry's refusals on a rig, a `sift_files` node, a
node with no workspace and a busy node; the step on a worker landing as one
version that appends the images unposed in the order given, with its row, and
an undo taking them out; a refusal of an image on the worker adding nothing;
the entry drawn under `Prune Covered Observations...`, reporting its node, and
dead on a node with no workspace; the tree listing an added image and its
camera framing the posed images; in camera view `.` onto the added image
selecting it and leaving camera view with a failed row naming it, and `.`
outside it then moving on to image 0; `]` onto a same-named image with no
pose leaving camera view with that row; and, in a node opened without a thumbnail
column, the added image getting a display row read once for its base and the
strip building its barcode once the row lands.
`image_browser/tests.rs` checks the `no pose` mark and that a column which
gains a row is loaded again with a mipmap fill that landed on it,
`upload/tests.rs` that an unposed image builds no frustum,
`background/tests.rs` the operation's declared values and its `cancellable`
claim, and `mcp/tests/edit.rs` the two tools, their refusals in the entry's
words and the parse.

## Non-goals

It fits no camera: a photograph no camera of the reconstruction can read is
not offered. It does not pose the images, observe anything in them or build
their `.sift` files; those are later steps. It does not add a rig frame.
