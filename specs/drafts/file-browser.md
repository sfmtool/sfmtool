**Status:** Draft

# The file browser in SfM Explorer

SfM Explorer opens and saves reconstructions through a file browser it draws
itself, in place of the operating system's file dialog. Two things need it.
Opening a file shows a preview of the selected file, with its counts and
details, before it loads. Saving a new version of a file is one button, which
fills in the file's name with its version number increased. The browser is a
panel of the viewer, so the window keeps drawing and the MCP endpoint keeps
answering while it is open, which a native dialog does not allow.

Amends [../gui/saving.md](../gui/saving.md),
[../gui/architecture.md](../gui/architecture.md) (the `rfd` row) and
[../gui/mcp-server.md](../gui/mcp-server.md). Pairs with
[hand-driven-reconstruction.md](hand-driven-reconstruction.md), whose
workspaces and clusters files it lists.

## Why not the native dialog

The viewer opens and saves through `rfd`, which shows the platform's own
dialog. That dialog takes file filters and a starting directory and nothing
more: no button of ours, no preview pane. It is also modal, so the viewer
draws no frames while it is open, and the MCP endpoint cannot answer
([../gui/mcp-server.md](../gui/mcp-server.md) names this). A browser drawn in
egui has neither limit.

## Where it is used

- *File › Open...* for `.sfmr` files, and *Load Clusters File...* for
  `.matches` files.
- *File › Save As...*, *File › Save As Minimal...* and *Save Clusters File
  As...*.

Every other file dialog stays native: the layout files, the point patch file,
the image directory *New Workspace...* asks for. They pick files of no kind
the browser previews.

## What it shows

- **Where it starts.** In the selected node's directory, or the workspace's
  directory when no node is selected, or the last directory it showed.
- **The listing.** Directories, then the files of the kind being opened or
  saved. Files that differ only in the number just before their extension
  (§ "Version+ on Save As") are grouped under one row for the rest of the
  name, highest number first, and the group opens to show
  each version. Columns: name, version, modified time and size, each sortable.
- **Navigation.** A path field that accepts a typed or pasted path, a parent
  button, the workspace's directory as a shortcut, and the directories of the
  files open in the viewer. The keyboard moves the selection and opens
  directories; Enter confirms.
- **The system dialog stays reachable.** A *System Dialog...* button opens the
  native dialog for what the browser does not cover, such as network shares
  and the platform's favourites. Its answer is used as if picked in the
  browser.

## The preview on Open

Selecting a file reads its header on a worker and shows it in a pane beside
the listing. Nothing is loaded into the scene until *Open* is pressed, and a
slow disk or a large file never holds up the panel.

For a `.sfmr` file:

- **Counts:** images, posed images, points, points at infinity, observations,
  cameras, and rigs, sensors and frames when present.
- **Provenance:** the operation, tool and tool version that wrote it, the
  timestamp, the world unit, the feature source (`sift_files` or
  `embedded_patches`), and the workspace it records, with a note when that is
  not the workspace of the nodes already open.
- **Quality:** the median reprojection error over its observations.
- **Pictures:** a strip of its thumbnails when the file has them, and a small
  3D view of its camera frustums and a subsample of its points, which reads
  only the positions and poses.

For a `.matches` file:

- **Kind:** its backbone (pairs or clusters), and whether it has cluster
  patches. A file that cannot be loaded as a clusters file says why here, before
  *Open* is pressed.
- **Counts:** images, clusters and members, with the member status counts from
  the cluster-patches metadata.
- **Provenance:** the matcher and its options, and the index it was made from.
- **Currency:** whether it is current for the selected reconstruction by the
  `.sift` content-hash rule
  ([hand-driven-reconstruction.md](hand-driven-reconstruction.md) § "2. A
  reconstruction's clusters file"), naming the first image that differs.

`read_sfmr_metadata` and `read_matches_metadata` already read the metadata
without the arrays. The median error, thumbnails, positions and poses read one
array entry each.

## Version+ on Save As

The Save As browser has a **Version+** button beside the name field. It fills
the name field with the current file's name and its version increased:

- **The version is the run of digits just before the extension**, whatever
  comes before it, so any naming convention works. That number goes up by
  one, keeping its number of digits: `bull_v03.sfmr` becomes `bull_v04.sfmr`,
  `bull-003.sfmr` becomes `bull-004.sfmr`, `scan9.sfmr` becomes
  `scan10.sfmr`, and `bull_v99.sfmr` becomes `bull_v100.sfmr`. Digits
  elsewhere in the name are not read: `bull_2024_v03.sfmr` becomes
  `bull_2024_v04.sfmr`.
- **A name with no digits just before the extension** gets `_v01` there:
  `bull.sfmr` becomes `bull_v01.sfmr`.
- **The number skips files that exist.** The new number is one more than the
  highest number among the files in the directory whose names differ from it
  only in that number, so Version+ never names an existing file: from `bull_v03.sfmr` with `bull_v05.sfmr` beside it, the
  name is `bull_v06.sfmr`.

The person can still edit the name before saving.

*File › Save As Next Version* (`Ctrl/Cmd+Alt+S`) saves under the Version+ name
with no browser, since that is the common case, and writes one Action Log row
naming the file. Over MCP, `save_reconstruction` takes `next_version: true` in
place of a path, with the same rule.

## MCP

The MCP tools that open and save keep taking paths, so an agent does not need
the browser. What changes for them is that the browser does not stop the
frame loop, so the endpoint answers while a person has it open.

## Order of work

1. *Save As Next Version* and its MCP form. It needs no browser and gives the
   versioning workflow at once.
2. The browser for Open and Save As, with Version+ and the native fallback.
3. The preview pane for `.sfmr` files.
4. The preview pane for `.matches` files, with the clusters file from
   [hand-driven-reconstruction.md](hand-driven-reconstruction.md).

## Non-goals

- Replacing every file dialog. The ones that pick files the browser does not
  preview stay native.
- Previewing `.sift`, `.kdf` or `.camrig` files.
- File management: renaming, deleting or moving files from the browser.

## Open questions

- **The clusters file on Version+.** When a reconstruction's clusters file sits
  beside it under the `<stem>-cluster-patches.matches` name, should *Save As
  Next Version* also write a copy under the new stem, so the pair stays
  together?
- **How many points the preview draws,** and whether it reads a random subset
  or the first points stored.
