# CLI Specifications

One spec per `sfm` subcommand, in the directory matching the category the
command is registered under in `src/sfmtool/cli.py` — the same grouping
`sfm --help` prints. Implementations live in `src/sfmtool/_commands/`.

## How `sfm` loads its commands

`sfm` imports a command's module only when that command is looked up: when it
runs, or when its own `--help` is printed. `COMMANDS` in
[cli.py](../../src/sfmtool/cli.py) lists every top-level command but `version`
with its name, its `--help` category, the module in `sfmtool._commands` and the
attribute that define it, and its one-line help, the first sentence of the
command's docstring. `CategoryGroup` in
[_cli_group.py](../../src/sfmtool/_cli_group.py) lists the commands by
category from that table, so `sfm --help` imports no command module, and
`sfm explorer` does not import the modules of the commands that need numpy,
OpenCV or pycolmap. The package root works the same way:
[`sfmtool/__init__.py`](../../src/sfmtool/__init__.py) binds the extension's
three root-level names on import, which takes about 10 ms, and the names of its
Python submodules and the binding modules such as `sfmtool.fileio` on first use,
through a module `__getattr__`. For an unknown
command name `CategoryGroup` suggests the close matches among every command
name (`sfm solv` gives "Did you mean 'solve'?"), not only among the commands
loaded so far.

So a command module does no work at import time beyond defining its command,
and `sfmtool._commands/__init__.py` imports none of them. A new command is a
row in `COMMANDS`, with the first sentence of its docstring as the one-line
help; [test_lazy_loading.py](../../tests/test_lazy_loading.py) checks that each
row names a command defined where the row says, under that name, with that
help and category, that every command defined in a `sfmtool._commands`
module has a row, that a `sfmtool._commands` module calls nothing at import
outside the decorators that define its commands, and that `import sfmtool`
and `sfm --help` import none of numpy, OpenCV, pycolmap and the command
modules.

A helper that several commands share is a `_`-named module in
`sfmtool._commands`, so it has no row in `COMMANDS`.
[`_range_options.py`](../../src/sfmtool/_commands/_range_options.py) holds
the `-r/--range` option that ten commands share
([below](#the-shared--r--range-option)), and the `--filter-points` option of
`sfm to-colmap-bin` and `sfm to-nerfstudio`.
[`_sfmr_path.py`](../../src/sfmtool/_commands/_sfmr_path.py) provides
`check_sfmr_path`, which raises a `click.UsageError` reading "<label> must be
a .sfmr file, got: <path>" when a path argument does not end in `.sfmr`
(compared case-insensitively), so a wrong argument fails as a usage error
rather than inside a reader or writer.
`sfm align`, `analyze`, `compare`, `densify`, `embed-patches`, `epipolar`,
`flow` (for its optional reconstruction), `from-colmap-bin`, `heatmap`,
`merge`, `panorama`, `render-patches`, `to-colmap-bin`, `to-nerfstudio`,
`undistort`, `web-export` and `xform` call it on their `.sfmr` arguments, so
they all report that mistake in the same words.

## Output paths that cannot be written

[`_output_path.py`](../../src/sfmtool/_commands/_output_path.py) holds the
Click types `OutputFile`, `OutputImage`, `OutputDirectory` and
`PictureDirectory` of an output path that a command writes after long work. A
path that is certain to fail is a usage error while the command line is read,
before the command does anything, and the message ends with "Nothing was
written." An empty value is not checked: each command says what it means, which
for most is that no path is given.

An empty value means no output for `compare --strips`, `flow --draw`,
`motion --json` and `pick-images --json`, and the default name for
`inspect --output`. `panorama --output` and `epipolar --draw` need a path, so an
empty one is a usage error.

For a file, the paths refused are a directory, a path below a file or below a
link to nothing, a name the system refuses (too long or, on Windows, with a
character such as `*`) and, on Windows, a read-only file. A link to a directory
is refused too, by choice: a writer that moves its finished file into place
could replace the link, but who names one means the directory. Any other link
at the path itself is accepted, whatever it names. For a directory, the
paths refused are a file or a link to nothing, a path below one, and a name the
system refuses.

A path that may still fail is accepted, such as one in a directory the user may
not write in. So is a name a few characters shorter than the longest the system
takes, though the write then fails, since it goes to a temporary file with a
longer name: the `.sfmr`, `.matches` and `.camrig` writers add 28 characters,
and the image writer adds fewer.

`OutputFile` is the type of the output path of `sfm cluster-patches`,
`densify`, `embed-patches`, `from-colmap-bin`, `match`, `merge`, `solve` and
`xform`, of `estimate-intrinsics --write-camrig`, `motion --json` and
`pick-images --json`. `PictureDirectory`, an `OutputDirectory` that also
refuses a directory holding files and no `.sfm-not-photographs`, is that of
`heatmap`, `render-patches`, `sift --draw` and `motion --save-flow-dir`, which
[mark the directory](../workspace/workspace.md#directories-a-search-leaves-out).
`sfm solve` checks `--sfmr-dir` in the same way in its own code, and only
without `--output`, which leaves the directory unused.

`OutputImage` is the type of the path of an image, written in the format its
extension names: that of `sfm panorama`, `compare --strips`,
`epipolar --draw`, `inspect --output` and `flow --draw`. It refuses what
`OutputFile` refuses, and an extension that names no format
`write_image_rgb` writes, or none at all, with a message that lists extensions
that work. The binding `image_extension_problem` decides, by asking the
encoder ([reading-and-writing-images.md](../core/camera/reading-and-writing-images.md#interface)),
so no command holds a list of extensions. `sfm flow --draw` writes other files
than its path, so it checks each file it writes. The commands that write
images into a directory choose their extensions themselves, or keep that of
the photograph, and have none to check.

The commands with these types make the missing parent directories of the path
when they write it. The checks of the path itself are `output_file_problem`,
`output_directory_path_problem` and `picture_directory_problem` in
[`_output_directory.py`](../../src/sfmtool/_output_directory.py), beside those
of the commands that write only to a new or empty directory.

## The shared `-r/--range` option

Ten commands take `-r/--range`:

- On image directories, matched against each file's number by
  `number_from_filename`: `sfm sift`, `sfm match`, `sfm motion`,
  `sfm pick-images` and `sfm solve`.
- On a reconstruction's images: `sfm analyze` (with `--metrics`),
  `sfm panorama`, `sfm to-colmap-bin` and `sfm to-nerfstudio`.
- On a `.matches` file's images: `sfm estimate-intrinsics`, as `sfm solve`
  does when given a `.matches` file.

Its value is either a range expression of file numbers or the name of one of
the workspace's named image lists
([`../workspace/named-image-lists.md`](../workspace/named-image-lists.md)),
optionally followed by a slice. Each of the ten commands handles it the same
way:

- **A range expression** is file numbers and spans `START-END`, separated by
  commas, and a span may take a step as `START-END:STEP`, which applies to that
  span alone: `7`, `1-100`, `1-10,20,30-40`, `1-100:10` (1, 11, …, 91) and
  `1-10,20-30:5`. A span whose end is below its start needs a negative step
  (`10-1:-1`), a step of zero is an error, and there is no open-ended span. Every command's `-r` help gives this syntax with the
  examples `'7'`, `'1-100'`, `'1-10,20,30-40'` and `'1-100:10'`, in one
  sentence that [`_range_options.py`](../../src/sfmtool/_commands/_range_options.py)
  adds after the command's own text, which therefore carries no examples of
  its own. The sentence avoids words joined by a hyphen, such as `START-END`,
  because Click wraps help text at such a hyphen.
- **A value with a letter or a `[` in it is a list name; any other value is a
  range.** A range expression contains only digits, `-`, `:` and `,` (and
  whitespace), so the two cannot be confused. A value with a letter that is
  not a valid name (`walk 1`, say) is an error saying what a name may contain,
  followed by the note on reading a value as a list described below. Any
  other value must parse as a range expression before the command does
  anything else; one that does not is a usage error giving the parser's
  message and the range syntax with its examples. A range given alone reaches
  the command as the string it was given, so each command's handling of a
  range is its own. After the range syntax, the `-r` help says that a value
  with a letter is a list name, what a list does in the command and which
  workspace's lists file defines it (one sentence each for the image-directory,
  the reconstruction and the `.matches` commands below, which `sfm solve`
  extends for a `.matches` file), and then how a name and a range combine and
  what a slice takes.
- **A slice after the name takes part of the list by position**, with Python's
  list slice syntax and rules: `-r 'walk1[:30]'` is the list's first 30
  images, `-r 'walk1[-30:]'` its last 30 and `-r 'walk1[::3]'` every third
  one. An item is one image file, not one frame, counted from 0 in the list's
  order among the images the command would take from the list without a
  slice, and a slice never looks at frame numbers. Negative indexes and a
  negative step count from the end, and a bound beyond either end is clamped
  to it. A single index (`walk1[5]`) and a step of 0 are errors, as is a
  malformed slice or one with no valid name before it, before any file is
  read; a slice that keeps no image is an error naming the lists file, the
  list, the slice and how many images there were. `[` and `]` are glob
  characters in bash and zsh, so a value with a slice is quoted. The rules in
  full are in
  [named-image-lists.md § Slices](../workspace/named-image-lists.md#slices).
- **One name and one range may be given together**, as two `-r` options, in
  either order. The images are then the list's members
  whose frame number the range also selects: the range narrows every entry of
  the list, by the number the entry's frame field captures. An entry with no
  frame field has no frame number to narrow, so narrowing a list with such an
  entry is an error naming the entry, and a range that leaves no members is
  an error naming the list and the range. A slice given with a range indexes
  the narrowed list: `-r 'walk1[:30]' -r 100-900` is the first 30 of the
  members whose frame number is in 100-900. Two names, or two ranges, are an
  error.
- **An unknown name** is an error that names the lists file and lists the
  names it defines, or says the workspace has no lists file. A list name given
  where no workspace is found is an error saying that no workspace was found
  and so no named image lists are defined.
- **The note on reading a value as a list.** Each of those errors, the error
  for a list given with image paths and `sfm pick-images`' error for a list
  given with `--new-workspace` end with a note saying that the value was read
  as a named image list, not a range, because it has a letter in it, and that
  a range holds only digits, `-`, `:` and `,`, with the examples above. So does the error for a `-r`
  value with no `[` that is not a valid name. A value with a slice was meant
  as a list, so its errors carry no note.
- **A span with a mistyped step.** A value that is a span followed by `x`,
  `by`, `step`, `every` or `/` and a number, in any case and with or without
  spaces between the parts (`1-10389x10`, `1-100 step 10`, `1-100/10`), is
  still an error, read as a list name or, for `/`, as a range that does not
  parse. Its error adds the suggestion of the same numbers as a stepped span:
  "A span with a step is written START-END:STEP; did you mean '1-10389:10'?"
  for a list name, and "Did you mean '1-100:10'?" for a range. No other shape
  of value gets a suggestion, and the command never runs on the suggested
  value. A workspace that defines a list called `1-10389x10` still gets that
  list.

**The image-directory commands.** For `sift`, `match`, `motion`, `pick-images`
and `solve`, a list replaces the image path arguments: the command takes either
paths (or, for `motion`, a `.sfmr` file) or a list, and giving both is an
error. `solve` given a single `.matches` file takes a list as a filter instead,
described below. The workspace is the one the upward search from the current
directory finds, and the images are the list's members, in the list's order, as
absolute paths. Only the members that are image files are used, by the same
extension test the command's own directory expansion applies (`.png`, `.jpg`,
`.jpeg`, `.tif`, `.tiff` and `.bmp`, compared without regard to case, the rule
of
[workspace.md § Which files are photographs](../workspace/workspace.md#which-files-are-photographs)),
so a pattern such as `images/**` does not hand a command a `.sift` or `.json`
file. The others are skipped without a message, as a directory listing skips
them, and a list none of whose members is an image file is an error naming the
list. The images of the
[directories a search leaves out](../workspace/workspace.md#directories-a-search-leaves-out),
nested workspaces and directories of pictures, are left out unless the list
names the directory, and the command prints how many. A slice indexes the image
files that are left, and the command takes them in the slice's order. `match`,
`pick-images` and `solve` use the list's workspace as theirs.

**`solve` with a `.matches` file.** A list given with a single `.matches` file
keeps the file's images that are among the list's images, and the pairs between
them; no matching runs again. The list is resolved in the workspace the
`.matches` file resolves to, with the extension test, the directories a search
leaves out, the range and the slice applied as for image paths, so a slice
counts positions in the list, not among the file's images. The images of the
list the file does not hold are ignored, and the command prints how many; when
the file holds none of them, it is an error naming the lists file, the list and
the `.matches` file. The kept images stay in the file's order. A range given
alone keeps the file's images whose file number it holds. `estimate-intrinsics`
selects the images of its `.matches` file the same way, through the same
function, and prints the count of the list's images the file does not hold on
stderr, so its `--json` output stays parseable
([estimate-intrinsics-command.md](reconstruction/estimate-intrinsics-command.md#selecting-images)).

**The reconstruction commands.** For `analyze --metrics`, `panorama`,
`to-colmap-bin` and `to-nerfstudio`, the list is resolved in the
reconstruction's workspace (the one its `.sfmr` resolves to on load),
matched against the reconstruction's image names rather than the filesystem,
so it works where the image files are absent; only the files that make a
directory one a search leaves out are looked up. It selects the reconstruction's
images that are members, in the reconstruction's order; members the
reconstruction does not hold are ignored, and it is an error, naming the list,
when none are left. The images of a directory a search leaves out are not
members unless the list names it, and the command prints how many it left out.
A slice indexes the members the reconstruction holds, in
the list's order, and the images it keeps are then used in the
reconstruction's order. `--filter-points` keeps its meaning, and accepts a list in
place of a range. `analyze --metrics` reports which list it used and how many
images it kept, and takes its reconstruction-wide figures and flag thresholds
over every image, as it does for a range.

A `.sfmr` that `sfm solve` writes from a list records nothing about the list,
as it records nothing about a range.

```bash
sfm solve -i -r walk1_sharp            # the list's images
sfm sift --extract -r rig_sharp -r 10-20   # the list, narrowed to frames 10-20
sfm solve -i -r 'walk1_sharp[:30]'     # the list's first 30 images
sfm solve -g pairs.matches -r 'walk1_sharp[:30]'  # the same 30, from the pairs file
sfm to-colmap-bin result.sfmr out/ -r hero_shots
```

## Writing a `.sfmr`

Every command that writes a `.sfmr` (`solve`, `xform`, `merge`, `align`,
`densify`, `embed-patches`, `from-colmap-bin`, `undistort`, and SfM
Explorer's Save) writes the current format version, 18, which stores every
image's sharpness and gradient structure tensor
([sfmr-file-format.md § Image readings](../formats/sfmr-file-format.md#image-readings)).
A command whose input already holds them carries them with the images. One
that writes from `.sift` files copies them from the version 2 files, and a
reconstruction a solve or an import built without them has them gathered when
it is saved: from each
image's `.sift` file, and otherwise from the image itself, decoded and checked
against the reconstruction's record of its hash
([§ Where a writer gets the values](../formats/sfmr-file-format.md#where-a-writer-gets-the-values)).
So saving such a reconstruction needs its `.sift` files or its images. When an
image has neither, the command fails before it writes anything, with an error
naming each such image, the `.sift` path tried and the image path tried.

## Workspace

| Command | Spec |
|---------|------|
| `sfm ws init` | [ws-init-command.md](workspace/ws-init-command.md) |
| `sfm ws upgrade` | [ws-upgrade-command.md](workspace/ws-upgrade-command.md) |
| `sfm ws mipmaps` | [ws-mipmaps-command.md](workspace/ws-mipmaps-command.md) |
| `sfm ws clean` | [ws-clean-command.md](workspace/ws-clean-command.md) |
| `sfm camrig` (`create`, `cp`, `spherical-tiles`) | [camrig-command.md](workspace/camrig-command.md) |
| `sfm pano2rig` | [pano2rig-command.md](workspace/pano2rig-command.md) |
| `sfm insv2rig` | [insv2rig-command.md](workspace/insv2rig-command.md) |
| `sfm extract-frames` | [extract-frames-command.md](workspace/extract-frames-command.md) |

## Image Feature

| Command | Spec |
|---------|------|
| `sfm sift` | [sift-command.md](image-feature/sift-command.md) |
| `sfm match` | [match-command.md](image-feature/match-command.md) |
| `sfm pick-images` | [pick-images-command.md](image-feature/pick-images-command.md) |
| `sfm cluster-patches` | [cluster-patches-command.md](image-feature/cluster-patches-command.md) |

## Reconstruction

| Command | Spec |
|---------|------|
| `sfm solve` | [solve-command.md](reconstruction/solve-command.md) |
| `sfm inspect` | [inspect-command.md](reconstruction/inspect-command.md) |
| `sfm analyze` | [analyze-command.md](reconstruction/analyze-command.md) |
| `sfm compare` | [compare-command.md](reconstruction/compare-command.md) |
| `sfm align` | [align-command.md](reconstruction/align-command.md) |
| `sfm merge` | [merge-command.md](reconstruction/merge-command.md) |
| `sfm densify` | [densify-command.md](reconstruction/densify-command.md) |
| `sfm motion` | [motion-command.md](reconstruction/motion-command.md) |
| `sfm embed-patches` | [embed-patches-command.md](reconstruction/embed-patches-command.md) |
| `sfm estimate-intrinsics` | [estimate-intrinsics-command.md](reconstruction/estimate-intrinsics-command.md) |
| `sfm xform` | [xform/](reconstruction/xform/) — see below |

### `sfm xform` sub-commands

| Sub-command | Spec |
|-------------|------|
| the command and its shared transforms | [xform-command.md](reconstruction/xform/xform-command.md) |
| `--refine-normals` | [refine-normals-command.md](reconstruction/xform/refine-normals-command.md) |
| `--refine-keypoints` | [refine-keypoints-command.md](reconstruction/xform/refine-keypoints-command.md) |
| `--localize-keypoints` | [localize-keypoints-command.md](reconstruction/xform/localize-keypoints-command.md) |
| `--include-by-distribution` | [select-by-distribution-command.md](reconstruction/xform/select-by-distribution-command.md) |
| `--select-points` | [select-points-command.md](reconstruction/xform/select-points-command.md) |
| `--prune-covered-observations` | [prune-covered-observations-command.md](reconstruction/xform/prune-covered-observations-command.md) |
| `--fill-surface-gaps` | [fill-surface-gaps-command.md](reconstruction/xform/fill-surface-gaps-command.md) |
| `--expand-track-views` | [expand-track-views-command.md](reconstruction/xform/expand-track-views-command.md) |
| `--find-points-at-infinity` | [find-points-at-infinity.md](reconstruction/xform/find-points-at-infinity.md) |
| `--scale-to-median-measurement` | [scale-to-median-measurement-command.md](reconstruction/xform/scale-to-median-measurement-command.md) |
| `--calibrate-colour-model` | [calibrate-colour-model-command.md](reconstruction/xform/calibrate-colour-model-command.md) |
| `--drop-colour-model` | [drop-colour-model-command.md](reconstruction/xform/drop-colour-model-command.md) |
| `--clear-inconsistent-colour` | [clear-inconsistent-colour-command.md](reconstruction/xform/clear-inconsistent-colour-command.md) |

## Visualization

| Command | Spec |
|---------|------|
| `sfm epipolar` | [epipolar-command.md](visualization/epipolar-command.md) |
| `sfm explorer` | [explorer-command.md](visualization/explorer-command.md) — launches the viewer specced under [../gui/](../gui/README.md) |
| `sfm heatmap` | [heatmap-command.md](visualization/heatmap-command.md) |
| `sfm render-patches` | [render-patches-command.md](visualization/render-patches-command.md) |
| `sfm panorama` | [panorama-command.md](visualization/panorama-command.md) |
| `sfm web-export` | [web-export-command.md](visualization/web-export-command.md) |

## Automation

Commands that let a script or agent drive a running program.

| Command | Spec |
|---------|------|
| `sfm explorer-call` | [explorer-call-command.md](automation/explorer-call-command.md) — calls one tool on a running SfM Explorer's MCP endpoint |

## Image Processing

| Command | Spec |
|---------|------|
| `sfm flow` | [flow-command.md](image-processing/flow-command.md) |
| `sfm undistort` | [undistort-command.md](image-processing/undistort-command.md) |

## COLMAP Interop

The COLMAP file reading and writing these commands share is described in
[../formats/colmap-interop.md](../formats/colmap-interop.md).

| Command | Spec |
|---------|------|
| `sfm to-colmap-bin` | [to-colmap-bin-command.md](colmap-interop/to-colmap-bin-command.md) |
| `sfm to-colmap-db` | [to-colmap-db-command.md](colmap-interop/to-colmap-db-command.md) |
| `sfm from-colmap-bin` | [from-colmap-bin-command.md](colmap-interop/from-colmap-bin-command.md) |
| `sfm to-nerfstudio` | [to-nerfstudio-command.md](colmap-interop/to-nerfstudio-command.md) |

## Other

`sfm version` is the one command not in `COMMANDS`; `sfm --help` lists it
under this heading.

| Command | Spec |
|---------|------|
| `sfm version` | [version-command.md](other/version-command.md) |
