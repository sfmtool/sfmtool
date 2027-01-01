# `sfm ws upgrade` Command

`sfm ws upgrade` brings the files of a version 2 workspace to the current file
versions. It rewrites each `.sfmr`, `.matches`, `.camrig` and `.kdf` file
below the current version that the current reader reads, at its own path as
the current version, so that a later release that stops reading that version
reads every file in the workspace. Today the `.sfmr` reader reads versions 16
to 23, so the command rewrites version 16, 17, 18, 19, 20, 21 and 22 `.sfmr`
files as version 23, which gives every patch of a file with patch frames no
parent
([§ Version 22 → Version 23](../../formats/sfmr-file-format.md#version-22--version-23)),
stores the distances of a version 17 to 21 file under
`annotations/distance/`, where that file has them under
`measurements/distance/`
([sfmr-file-format.md § Version 21 → Version 22](../../formats/sfmr-file-format.md#version-21--version-22)),
stores no patch surface for a version 16 or 17 file,
stores the identity colour model, with no image calibrated, for a version
16, 17 or 18 file, stores a version 19 file's colour model with every
camera's response the identity and the calibration's leftover in stored
levels `null`, and stores no colour test (`colour_test` `null`) in the
calibration of a version 19 or 20 file: the test is read from the
photographs, which the upgrade does not read, and a file gets one when its
colour model is calibrated again; the
`.kdf` reader reads versions 3 and 4, so it rewrites version 3 `.kdf` indexes
as version 4; the `.camrig` reader reads versions 2 and 3, so it rewrites
version 2 `.camrig` files as version 3; the `.matches` reader reads only its
current version, 10, so no `.matches` file is rewritten until that format next
changes version. In a file below `.sfmr` version 21 or `.camrig` version 3, the
camera model stored as `EQUIDISTANT_FISHEYE` is written as `SIMPLE_FISHEYE`,
its name from those versions on, and an `EQUIRECTANGULAR` camera whose four
values describe the full panorama of its image size is written with none. One
that describes part of the sphere has no form in those versions: its file is left
as it is and listed as not converted, with a message that names the camera and
says that partial panoramas are no longer supported. A `.sfmr` file below
version 16, a `.matches` file below version 10 or a `.camrig` file below version
2 is one the reader refuses, and the run lists it with the reader's message,
which names sfmtool 0.4.1 as the release to upgrade it with ([What is not
converted](#what-is-not-converted)). When it rewrites files it does so in place,
which cannot be undone: **back up the workspace first** ([Backing
up](#backing-up)).

A workspace sfmtool 0.3 or a development build made holds a version 1
`.sfm-workspace.json` and `.sift`, `.sfmr`, `.matches` and `.camrig` files of
versions this release does not read. The command refuses such a workspace
before it reads anything else: sfmtool 0.4.1 is the last release that reads
those versions, and its `sfm ws upgrade` converts the workspace to version 2.
Every other command that uses a workspace refuses a version 1 one the same way
([workspace.md § A command that uses a workspace requires version 2](../../workspace/workspace.md#a-command-that-uses-a-workspace-requires-version-2)).
The versions of the workspace file are in
[workspace.md § Versions](../../workspace/workspace.md#versions), and those of
each file format in
[format-versions.md](../../formats/format-versions.md).

## Command Syntax

```bash
sfm ws upgrade [PATH] [--dry-run]
```

The workspace is found by the usual upward search for `.sfm-workspace.json`
from `PATH`, or from the current directory when `PATH` is omitted. The run
upgrades the **tree** of that workspace: the workspace itself, the tree's
root, and every workspace nested in it, so that one run brings every file
below the root to the current versions. A workspace that encloses the root is
not part of the tree.

`--dry-run` finds the files and decides what to do with each (phases 1 and 2
below), prints the same report a run would, and writes nothing.

When no file needs rewriting, the command says "Nothing to do" and changes
nothing.

## Backing up

The command rewrites `.sfmr`, `.matches`, `.camrig` and `.kdf` files in
place, so it cannot be undone. Its help, this spec, and the first line it
prints before rewriting anything say to back up the workspace first. Saving
changes each `.sfmr` file's `content_xxh128`, so a point ID (`pt3d_<hash>_<index>`) written
down from a `.sfmr` before the upgrade no longer resolves; the report says so
when it rewrote a `.sfmr`.

## What it does

Before anything else, the command reads the root's workspace file and refuses
it when it is version 1, or cannot be read, or is of a version other than 2.

The command then runs these phases in order.

1. **Find the files.** It walks the tree for `.sfmr`, `.matches`, `.camrig`
   and `.kdf` files, entering nested workspaces. It reads each nested
   workspace's file and refuses the run, before reading any other file, when
   one is version 1, cannot be read or is of a version other than 2. It does
   not enter a symbolic link or junction to a directory, whose target may lie
   outside the tree or lead back into it; the report lists each one. It does not
   enter a directory named `.sfm-sift-indexes`
   ([sift-index.md](../../gui/sift-index.md#where-the-file-lives)) or
   `.sfm-cluster-patches`
   ([index-files.md](../../gui/index-files.md#where-the-files-live)): the name of a
   file there holds the format version it was written at, so a rewritten one would
   not be found, and SfM Explorer builds another.
2. **Decide what to do with each file.** It reads the metadata and the image
   names of a `.sfmr` or `.matches` file, a `.camrig` file whole, and of a
   `.kdf` index what opening it reads. A file at the current version is left as
   it is, so its hashes do not change, and is reported as already current, or
   as refused when the reader refuses what was read of it. A fault in another
   part of a `.sfmr`, `.matches` or `.kdf` file at the current version is not
   found.
   A file below the current version is read whole, as phase 3 will read it: a
   `.sfmr` by `SfmrReconstruction::load`, which checks what the format reader
   leaves to it, such as each camera's parameters, and finds the workspace the
   file records; a `.matches` or `.camrig` file by its format reader. A
   `.kdf` index's version is read by `read_kdf_version`, which checks the
   file as opening it does, and that is all phase 3 reads of it. This
   happens in a dry run too, so the report tells a file the run rewrites from
   one the current reader refuses. A file the file system will not give up
   (locked, or it cannot be opened or read) **fails**; one whose content the
   current reader refuses is left as it is ([What is not
   converted](#what-is-not-converted)). A version 16 `sift_files` `.sfmr`
   file without `tracks/keypoints_xy` whose `.sift` files cannot supply the
   column, as phase 3 describes, **fails** here with the reason phase 3's
   save would give, so a dry run reports it as a run does.
3. **Rewrite the files**, each atomically at its own path (a temporary file
   beside the target, renamed over it):
   - a `.sfmr` file below version 23 (version 16, 17, 18, 19, 20, 21 or 22)
     is loaded and saved as version 23. A version 16 `sift_files` file without `tracks/keypoints_xy`
     gets the column from its `.sift` files, which have to match the file's
     `sift_content_hashes`; when one is missing or is another extraction the
     file **fails**, with a reason that names that `.sift` file and says to
     restore the `.sift` files the reconstruction was made with;
   - a `.matches` file is read and written as the current version (none
     today, since the reader reads only version 10);
   - a `.camrig` file is read and written as the current version, 3
     (version 2 is the one older version the reader reads);
   - a `.kdf` index below version 4 (version 3) is rewritten as version 4 by
     `upgrade_kdf`, which writes `metadata.json.zst` with the `chunk_layout`
     legend and `content_hash.json.zst` with the digests that cover it, and
     copies every other entry's stored bytes unchanged
     ([kdf-file-format.md § Version 3 → Version 4](../../formats/kdf-file-format.md#version-3--version-4)).

The workspace files, the `.sift` files, the named image lists file and every
other file are left as they are: the readers read every version of them that a
version 2 workspace holds. A workspace file without `mipmap_options` is left
without it, since such a workspace has the default settings, and one with it
keeps it as it is, without a `gamma` if it has none, the retired
`out_of_core_long_side` key included, which is read with no effect
([workspace.md § File Format](../../workspace/workspace.md#file-format)).

### What is not converted

These files are listed in the report with the reason, and left unchanged:

- a `.sfmr` file below version 16, a `.matches` file below version 10 or a
  `.camrig` file below version 2, which the reader refuses; the reason is
  `the current reader refuses it, so it is left as it is: ` followed by the
  reader's message, which names the file, its version and sfmtool 0.4.1 as
  the last release that reads it, to install and run `sfm ws upgrade` with
  ([sfmr-file-format.md § Format versions](../../formats/sfmr-file-format.md#format-versions),
  [matches-file-format.md § Format versions](../../formats/matches-file-format.md#format-versions),
  [camrig-file-format.md § Format versions](../../formats/camrig-file-format.md#format-versions)).
  The run does not fail for it;
- a file of any version that breaks a rule of its format, where the run reads
  the part that does, such as a `.sfmr`, `.matches` or `.kdf` file in which an
  image name repeats another or breaks the image name rule, or a `.camrig` file
  with a sensor pose that is not finite. A released sfmtool could write some of
  these;
  [format-versions.md § Refusing a file that breaks a rule](../../formats/format-versions.md#refusing-a-file-that-breaks-a-rule)
  says why it is refused and links what to do with it;
- a `.sfmr` file below version 21 or a `.camrig` file below version 3 with an
  `EQUIRECTANGULAR` camera that describes part of the sphere. The reason names
  the camera and says that partial panoramas are no longer supported; no sfmtool
  converts it, and sfmtool 0.4.1 still reads it;
- any other `.sfmr`, `.matches`, `.camrig` or `.kdf` file the current reader
  refuses, such as a `.sfmr` below the current version whose camera has a
  parameter its model does not define, a `.kdf` index of a version no release
  wrote, whose reason says to rebuild it, or a file that is not an archive. The
  report gives the file's path beside the reason, so the reason is the reader's
  message without the path, and files that share one are grouped.

A file the file system will not give up, or a version 16 `sift_files` file
whose `.sift` files cannot supply its inline keypoints, is not one of these:
it **fails**, and the command exits with status 1 after printing the report.

### A run that stops part way

A run stopped in phase 3, by Ctrl+C, leaves some files rewritten and the rest
as they were. Each file is rewritten atomically, so none is left half
written. Running the command again finishes it: the rewritten files are at the
current version and are left as they are.

## Output

`sfm ws upgrade` prints, in order: the back-up line (not on `--dry-run`, where
it says instead that nothing was written); the tree's root; the nested
workspaces, when there are any; for each kind of file, how many were
converted, already current, not converted or failed; every file not converted
and every file that failed with its reason, files that share a reason grouped
under it; the linked directories the walk did not enter; the report's notes;
and "Nothing to do" when there was nothing to do. Paths in the tree are
relative to its root. While the run goes, a line every ten seconds says how
far its current step has got.

The command exits with status 1 when any file failed, after printing the
report, and when the run is refused or stopped.

A version 2 workspace with a current `.camrig` file and a version 1 one,
which the reader refuses:

```
$ sfm ws upgrade KerryPark --dry-run
Dry run: nothing was written. Each outcome below is what the upgrade would do.
Workspace tree: /home/user/KerryPark
Files:
  .camrig: 1 already current, 1 not converted
Not converted:
  rigs/old.camrig: the current reader refuses it, so it is left as it is: rigs/old.camrig is a version 1 .camrig file, and this sfmtool reads .camrig files of version 2 or later. sfmtool 0.4.1 is the last release that reads version 1: install it, run `sfm ws upgrade` on the workspace, then use the file with this release.
Nothing to do: no file is left to convert.

$ sfm ws upgrade KerryPark
Back up the workspace before upgrading it: this rewrites .sfmr, .matches, .camrig and .kdf files in place, which cannot be undone.
Workspace tree: /home/user/KerryPark
Files:
  .camrig: 1 already current, 1 not converted
Not converted:
  rigs/old.camrig: the current reader refuses it, so it is left as it is: rigs/old.camrig is a version 1 .camrig file, and this sfmtool reads .camrig files of version 2 or later. sfmtool 0.4.1 is the last release that reads version 1: install it, run `sfm ws upgrade` on the workspace, then use the file with this release.
Nothing to do: no file is left to convert.
```

## Errors

Each of these stops the run with exit status 1. All but the last are found
before anything is written, so `--dry-run` gives them too.

| Case | What it says |
|------|--------------|
| No `.sfm-workspace.json` in `PATH` or above it | no workspace file was found |
| A workspace file of the tree is version 1 (`Version1Workspace`) | names the workspace file, says it is version 1 and that this sfmtool upgrades a version 2 workspace, and that sfmtool 0.4.1 is the last release that reads the older `.sift`, `.sfmr`, `.matches` and `.camrig` versions a version 1 workspace holds: install it, run `sfm ws upgrade` on the workspace, then use the workspace with this release |
| A workspace file that cannot be read, or is of a version other than 1 or 2 (`WorkspaceFile`) | names the file and what is wrong |
| A directory of the tree cannot be listed (`ListFolder`) | names it |
| Ctrl+C | that the upgrade was stopped, and to run it again to finish |

The refusal of a version 1 workspace reads, for example:

```
the workspace file /home/user/SeoulBull/.sfm-workspace.json is version 1, and
this sfmtool upgrades a version 2 workspace. sfmtool 0.4.1 is the last release
that reads the older .sift, .sfmr, .matches and .camrig versions a version 1
workspace holds: install it, run `sfm ws upgrade` on the workspace, then use
the workspace with this release.
```

A file that fails does not stop the run: the report lists it, and the command
exits with status 1 after printing it.

## Interface

The command is `upgrade` in
[`_commands/ws.py`](../../../src/sfmtool/_commands/ws.py), which calls the
binding `sfmtool.workspace.upgrade_workspace` with a
`sfmtool.progress.Progress`, from which a thread prints the newest count every
10 s when it has changed, and prints the report it returns through
`report_lines`. The work is one Rust
function,
[`sfmtool_core::workspace::upgrade_workspace`](../../../crates/sfmtool-core/src/workspace/upgrade.rs),
which plans and writes in one call:

```rust
pub fn upgrade_workspace(
    path: &Path,                       // a directory or file in the tree's root workspace
    options: &UpgradeWorkspaceOptions, // { dry_run: bool }
    progress: &Progress<'_>,
) -> Result<UpgradeWorkspaceReport, UpgradeWorkspaceError>
```

```rust
use sfmtool_core::workspace::{upgrade_workspace, UpgradeWorkspaceOptions};

let report = upgrade_workspace(path, &UpgradeWorkspaceOptions { dry_run: true }, &progress)?;
if report.nothing_to_do() {
    println!("nothing to do");
}
```

It takes a `&Progress`, since it runs for minutes on a large workspace: it
opens the phases `find files`, `plan` and `rewrite files`, each counting what
it works through, and checks for cancellation between files; a cancelled run
is the stopped run above.

`UpgradeWorkspaceReport` holds the tree's root (`workspace_dir`); the
workspaces of the tree (`workspaces`, the root first); the dry-run flag; one
`UpgradedFile` per `.sfmr`, `.matches`, `.camrig` and `.kdf` file the walk
found, in that order of kinds and each kind sorted by path, with its
`UpgradeFileKind` and `UpgradeOutcome`: `Converted`, `AlreadyCurrent`, `NotConverted(reason)`
(one of [What is not converted](#what-is-not-converted)) or `Failed(reason)`
(could not be read or written); the linked directories the walk did not
enter; and notes for the user, the point-ID note among them. `nothing_to_do`
holds when no file is converted or failed. A dry run fills the same report
with the outcomes the run would have. The report serializes with `serde`.

`UpgradeWorkspaceError` is what stops a run, each case in [Errors](#errors):
`NoWorkspace`, `Version1Workspace`, `WorkspaceFile`, `ListFolder` and
`Cancelled`. The release the version 1 refusal names is
`WORKSPACE_LAST_RELEASE_READING_VERSION_1` in
[`sfmtool_core::workspace`](../../../crates/sfmtool-core/src/workspace/feature_options.rs).

The binding,
[`sfmtool.workspace.upgrade_workspace(path, *, dry_run=False, progress=None)`](../../../crates/sfmtool-py/src/workspace.rs),
returns the report as a dict, with `nothing_to_do` added as a key, and raises
`FileNotFoundError` for no workspace, `OSError` for a directory that cannot be
listed, the exception a signal handler or the `Progress`'s `on_event` raised
while it ran (`KeyboardInterrupt` for Ctrl+C), `InterruptedError` for a
cancelled `Progress`, and `ValueError` for a workspace file it refuses. The
`Progress` receives the phases `find files`, counting each `folder` listed,
`plan` and `rewrite files`, counting each `file`. The run goes on the calling
thread (`Watch::AtEvents`) and runs the signal handlers at each event.

The `.sfmr` rewrite is in Rust, `SfmrReconstruction::load` then `save`, which
checks what the format reader leaves to it and gathers any image readings and
inline keypoints the value lacks. The `.kdf` rewrite is
[`sfmtool_kdf_format::upgrade_kdf`](../../../crates/sfmtool-kdf-format/src/upgrade.rs),
which reports the entries it copies through the run's `Progress` and stops
between entries when the run is cancelled.
