# Sort Images by Name

An action of a reconstruction row's menu that puts the reconstruction's images
in the **image name order** and installs the answer as the reconstruction's
next **version**, which an undo steps back out of. *Add Images...* appends the
images it adds after the existing ones, so a person who adds frames from the
middle of a capture ends up with them last, out of their sequence in the Image
Browser, the Scene tree and the `,` / `.` steps; this puts each back in its
place. Every image keeps its name, its pose and everything else it carries,
and takes the index its name gives it; no point moves.

The mechanism, the order and what moves with an image are
[../../core/reconstruction/sort-images.md](../../core/reconstruction/sort-images.md).
This spec is the viewer's share: the entry, the version and the log, and the
viewer state that follows the images.

Related specs: [../scene-graph.md](../scene-graph.md) § "Tree rows" (the
reconstruction row's menu), [../document-model.md](../document-model.md) and
[../edit-history.md](../edit-history.md) (the version it pushes, and what
follows a cursor move), [../mcp-server.md](../mcp-server.md)
(`sort_camera_images_by_name`), [add-images.md](add-images.md) (the edit that
leaves images out of order), [README.md](README.md) (the other edit families).

## Invocation

`Sort Images by Name` is an entry of the **reconstruction row's context menu**
in the Scene tree (G3 of [../interaction-rules.md](../interaction-rules.md)),
directly under `Add Images...`, the edit that leaves images out of order, and
above `Build SIFT Files` and `Build Index Files`, whose index files list the
images in the node's order, so that sorting before building them builds them
once. It acts on the node the menu was opened on, not on the selection. Over
MCP the same step is `sort_camera_images_by_name`
([../mcp-server.md](../mcp-server.md)).

The entry is greyed out, with the reason as its hover text, for the first of
these that holds:

1. an operation is running on the node (the background task's busy sentence);
2. a camera model proposal is open on the node;
3. the node groups its images into rig frames, in the core edit's words;
4. the node's images are already in the image name order: *"The images are
   already in the image name order."*

The last two are `sort_images::node_refusal` in
[sort_images.rs](../../../crates/sfm-explorer/src/state/edits/sort_images.rs),
and the four are `state::edits::sort_images_refusal`, which the entry, the
edit and the MCP tool all ask, so they refuse with one sentence. The fourth is
one name comparison per image, cheap enough to ask every frame the menu is
open.

## What runs

The edit runs **on the GUI thread** (`AppState::sort_images_by_name`): it is a
copy of the value's columns in another order and reads no file. On the
`dino_dog_toy` ground truth, 85 images, 1,243 points and 23,432 observations,
with its images turned out of order, the sort takes about 2 ms in a release
build. A camera
held in hand on the node is ended first, as any edit of the node ends it. The
overlay is folded in when there is one, and the core edit runs on the result.

## The version and the log

The answer lands as one version labelled `Sorted images by name`, under the
identity point map, since no point moves. The bench moves in the same version
(`Bench::renumber_images`): each track's observations and each measurement's
endpoints follow their photographs, each keeping its place in its item's list,
so an observation index into a bench item means what it meant. The Action Log
row reads *"Sorted the 17 images of seoul_bull by name: 9 moved"*.

## What follows the images

The edit renumbers the image set, so what the viewer holds about an image by
index follows its photograph, by its name:

- **The image selection**, and with it the Image Detail panel's image and the
  Image Browser's current thumbnail, is carried to the photograph's new index,
  as a cursor move carries it ([../edit-history.md](../edit-history.md) §
  "What follows a map"); the camera selection is re-derived from it. The
  selected point keeps its index.
- **Camera view** moves to the photograph's new index and the viewport stays
  where it is (`camera_lock::follow_camera_view_image`). An undo, a redo or a
  jump that crosses the sort moves it back the same way.
- **The caches keyed by an image index** go: the node's SIFT cache and its
  hover state, and the panels' textures, as after every bulk edit
  ([../document-model.md](../document-model.md) § "What a bulk edit owes the
  rest of the viewer"). The display thumbnails are keyed by image name and
  stay.

`Ctrl+Z` puts the old order back, with the old bench, and the selection and
camera view follow their photographs back.

The node keeps its SIFT index, whose rows are matched to the images by name. Its
cluster patches list the images in the old order, row for row, so they read stale
until *Build Index Files* builds them again
([../../core/reconstruction/sort-images.md § What else goes
stale](../../core/reconstruction/sort-images.md#what-else-goes-stale)).

## Testing

Lib tests in
[sort_images/tests.rs](../../../crates/sfm-explorer/src/state/edits/sort_images/tests.rs),
over the projected embedded demo with its eight images in the reverse of the image
name order: the entry's refusals on a rig, on images in order and on a busy node,
and a busy node's edit pushing nothing and leaving a failed row; one version with
its label and its row that puts the images in order, the bench track observing the
same photographs under their new indexes, the selected image and camera view on
the same photograph at its new index, the selected point kept, and an undo putting
the order, the bench, the selection and camera view back; a pending point deletion
folded in first; the entry drawn under `Add Images...`, reporting the node its
menu was opened on, and dead on a node in order; and, over the SIFT index's
workspace fixture with its images reversed and its index files built over that
order, the same index open after the sort with its rows matched to the new order,
the cluster patches stale, and both current again after an undo.
`mcp/tests/edit.rs` checks the tool's version, `images_moved` and camera view, and
its refusal on images in order.

## Non-goals

It sorts by name only; no other order is offered. It does not sort a rig's
images, which would have to keep each rig frame's images together. It does not
rebuild the cluster patches it leaves stale.
