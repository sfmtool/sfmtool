# `sfm ws clean` Command

sfmtool keeps files in a workspace that it can make again at any time: search
indexes over the images' features, patches made from those features, and reduced
copies of the photographs. A run makes the ones it needs and never removes the ones it
made before. `sfm ws clean` deletes those that nothing in the workspace uses any more,
to free the disk space they take.

The three kinds of file are in three directories at the workspace's root:

| Directory | Holds | A file is in use when |
|-----------|-------|-----------------------|
| `.sfm-sift-indexes/` | [SIFT indexes](../../gui/sift-index.md), `<key>.kdf` | a `.sfmr` file in the tree has its key |
| `.sfm-cluster-patches/` | [cluster patches](../../gui/index-files.md), `<key>.matches` | a `.sfmr` file in the tree has its key |
| `.sfm-mipmaps/` | [mip level files](../../core/camera/mipmaps.md#the-mipmap-directory) | its photograph would read it |

The first two accumulate the most. Each is of an exact set of images, so a person who
adds images to a reconstruction in ten steps, and runs a step that reads the index after
each, has ten indexes, each with every descriptor of its images. Nine of them are not in
use, although no image has changed.

## Command Syntax

```bash
sfm ws clean [PATH] [--dry-run]
```

The workspace is found by the usual upward search for `.sfm-workspace.json` from `PATH`,
or from the current directory when `PATH` is omitted. The run cleans the **tree** of that
workspace, which is the workspace and every workspace nested in it, as
[`sfm ws upgrade`](ws-upgrade-command.md) upgrades it. It enters no symbolic link or
junction to a directory, and lists each it met.

| Option | Default | Meaning |
|--------|---------|---------|
| `--dry-run` | off | Print the report of the run and delete nothing. |

```bash
sfm ws clean --dry-run          # what a run would delete
sfm ws clean my_workspace       # delete it
```

## What it deletes

### SIFT indexes and cluster patches

The name of each such file is a key: a hash of what the file is made from
([the index's key](../../gui/sift-index.md#the-key),
[the cluster patches'](../../gui/index-files.md#the-key-of-the-cluster-patches)). The run
computes the keys of every `.sfmr` file in the tree from the workspace's files as they
are now, and deletes each file whose name is none of them. So it deletes:

- a file of a set of images that no `.sfmr` file has;
- a file of an older format version, whose version is part of the key;
- a file made from a `.sift` file that was extracted again since, or before an image got
  its `.sift` file;
- cluster patches made under other `mipmap_options` than the workspace has.

A key belongs to the workspace that the `.sfmr` file records, wherever in the tree the
file is saved. A `.sfmr` file that records a workspace outside the tree uses nothing in it. Neither
does one that the run reaches only through a link: a `.sfmr` file that is a symbolic link,
or one in a linked directory, is not read.

**The run loads no reconstruction and opens neither kind of file.** It reads the metadata
and the image names of each `.sfmr` file and the metadata of each `.sift` file those
images have, and judges an index or a cluster-patches file by its name alone. Where the
two directories hold nothing to judge, it reads no `.sfmr` file.

**A file that is deleted can still be wanted**, where the reconstruction that uses it is
not a `.sfmr` file in the tree: one that was never saved, one whose images were changed
since the save, or one saved somewhere else. The next run that needs the file builds it
again, so no work of a person is lost.

### Mipmaps

The run deletes the **orphans** of each workspace's `.sfm-mipmaps/`, as
[`sfm ws mipmaps --prune`](ws-mipmaps-command.md#orphans) defines them and with the same
function. An orphan is judged by its photograph, and whether a reconstruction uses the
photograph plays no part. `sfm ws mipmaps --prune` prunes part of a workspace, and does
not enter a nested workspace that it is not given.

### Temporary files

A build writes a file under a temporary name and renames it when it is whole. A build that
is killed leaves the temporary file, and the run deletes one that is over an hour old, by
its modification time. A newer one may be of a build that is running, and is kept.

## What it keeps

The run changes no `.sift` file, no reconstruction and no other file outside the three
directories. In them it leaves each file whose name is not a key with the directory's
extension, a mip level file's name or a temporary file's, such as `CACHEDIR.TAG`. It
deletes no link and no directory. The `<stem>-sift-index.kdf` and
`<stem>-cluster-patches.matches` files that earlier releases wrote beside a `.sfmr` file
stay too; nothing reads them, and a person can delete them.

What the run cannot judge it keeps, with a warning that names the file it could not read:

| What the run meets | What is kept |
|--------------------|--------------|
| A `.sfmr` file that the file system will not give up, such as one another program holds locked | Every index and cluster-patches file of the tree, with their temporary files. The file could have any key, and which workspace it records is not known. |
| A `.sift` file that the file system will not give up | The same, of that file's workspace |
| Invalid `mipmap_options` in a workspace file | That workspace's cluster patches, whose key depends on them |

A `.sfmr` file that the reader refuses, as one that is damaged or of an older version,
uses nothing, because nothing can open it. A `.sift` file that the reader refuses gives no
key, so the reconstructions with that image use nothing either: a step that needs their
index fails until the file is extracted again. It is not taken as a missing file, whose
image is left out of the key. The report lists these files, and they are no warnings.

A `.sift` file that reads and is not the one a reconstruction was built from
([its content hash](../../formats/sfmr-file-format.md#imagessift_content_hashesnuint128zst-sift_files-only)
is another) is no such case. A request for the index takes the files on disk as they are,
and so does the run.

## Output

```
Workspace tree: /home/user/project
Nested workspaces:
  undistorted
Deleted 3 file(s):
  .sfm-sift-indexes/5d1f0c27a3e94b6d8f20c41b7e6a9d53.kdf: no .sfmr file in the tree uses it
  .sfm-cluster-patches/b81e6f02d47c4a95a3d06e1f98c27b34.matches: no .sfmr file in the tree uses it
  .sfm-mipmaps/images/IMG_0003.JPG-mip1-q95-gsRGB.jpg: its photograph images/IMG_0003.JPG no longer exists
Kept:
  SIFT indexes: 1 file(s)
  Cluster patches: 1 file(s)
  Mipmaps: 24 file(s)
```

A dry run prints `Dry run: nothing was deleted.` first and `Would delete 3 file(s):` in
place of `Deleted`, and otherwise the same. With nothing to delete the run says `Nothing
to delete.` It then lists, each only when there is one, the files that the reader refuses
and the links it did not enter. Paths in the tree are relative to its root.

A file that could not be read, judged or deleted is a `Warning:` line on standard error.
The run does the rest of its work and then exits with status 1. Every other finished run,
a dry run included, exits with status 0.

While the run goes, a line every ten seconds gives the newest count. Ctrl+C stops the run
between two files, and what it deleted before that stays deleted.

## Errors

Each of these stops the run before it deletes anything, with exit status 1:

| Case | Message |
|------|---------|
| No workspace at or above `PATH` | names the path searched from |
| A workspace file of the tree is version 1 | names the file, and sfmtool 0.4.1 as the last release that upgrades one |
| A workspace file of the tree cannot be read, is not JSON, or is of another version | names the file and what is wrong |
| A directory of the tree cannot be listed | names the directory. A `.sfmr` file in it, and what it uses, could be missed. |

## Interface

The command is `clean` in [`_commands/ws.py`](../../../src/sfmtool/_commands/ws.py), which
calls the binding `sfmtool.workspace.clean_workspace` and prints the report it returns
through `clean_lines`. The work is one Rust function,
[`sfmtool_core::workspace::clean_workspace`](../../../crates/sfmtool-core/src/workspace/clean.rs):

```rust
pub fn clean_workspace(
    path: &Path,                     // a directory or file in the tree's root workspace
    options: &CleanWorkspaceOptions, // { dry_run: bool }
    progress: &Progress<'_>,
) -> Result<CleanWorkspaceReport, CleanWorkspaceError>;

pub struct CleanWorkspaceReport {
    pub workspace_dir: PathBuf,     // the tree's root
    pub workspaces: Vec<PathBuf>,   // the root, then each nested one
    pub dry_run: bool,
    pub files: Vec<CleanedFile>,    // every file judged, with its kind and outcome
    pub refused: Vec<FileProblem>,  // .sfmr and .sift files the reader refuses
    pub failed: Vec<FileProblem>,   // what could not be read, judged or deleted
    pub links: Vec<PathBuf>,
}
// A reason does not name the file again: "it is a version 15 .sfmr file, …".
pub struct FileProblem { pub path: PathBuf, pub reason: String }
pub struct CleanedFile { pub path: PathBuf, pub kind: CacheFileKind, pub outcome: CleanOutcome }
pub enum CacheFileKind { SiftIndex, ClusterPatches, MipLevel }
pub enum CleanOutcome { Deleted(String), Kept }
```

```rust
use sfmtool_core::workspace::{clean_workspace, CleanOutcome, CleanWorkspaceOptions};

let report = clean_workspace(path, &CleanWorkspaceOptions { dry_run: true }, &progress)?;
for file in &report.files {
    if let CleanOutcome::Deleted(why) = &file.outcome {
        println!("{}: {why}", file.path.display());
    }
}
```

A dry run is a field of the options, as `sfm ws upgrade`'s and the mipmap prune's are, so
that it is the same run up to the deletion and its report has the outcome each file would
have. A file that could not be deleted is in `failed` and not in `files`, and no such file
is an error of the call: one locked file does not keep the others from being cleaned.
`CleanWorkspaceError` has the cases of [Errors](#errors), `NoWorkspace`,
`Version1Workspace`, `WorkspaceFile` and `ListFolder`, and `Cancelled`.

The function takes a `&Progress`, since a workspace can have thousands of `.sift` files. It
opens the phases `find files`, `read reconstructions`, `read .sift files`, `delete unused
files` and `prune mipmaps`, the three in the middle only when an index, a cluster-patches
file or a temporary file is there to judge.

The binding,
[`sfmtool.workspace.clean_workspace(path, *, dry_run=False, progress=None)`](../../../crates/sfmtool-py/src/workspace.rs),
returns the report as a dict. It raises `FileNotFoundError` for no workspace, `OSError`
for a directory that cannot be listed, `ValueError` for a workspace file it refuses,
`InterruptedError` for a cancelled `Progress`, and the exception a signal handler or the
`Progress`'s `on_event` raised while it ran.

## Implementation notes

- **The keys are those of a request.** `SiftIndexKey::of_images` and
  `ClusterPatchesKey::of` make the keys here and in the
  [workspace cache](../../core/workspace/workspace-cache.md), and one function gives the
  path of an image's `.sift` file to both. A second spelling of any of them would delete
  files that are in use.
- **The deletion is the mipmap prune's.** Just before it deletes a file, it checks again
  that the cache directory is not a link, that the file is a regular file, and that its
  directory on disk is inside the cache directory.
- **The tree is `sfm ws upgrade`'s.** Both commands find its root and its files in
  [tree.rs](../../../crates/sfmtool-core/src/workspace/tree.rs).

## Testing

[clean/tests.rs](../../../crates/sfmtool-core/src/workspace/clean/tests.rs) cleans a
workspace with another nested in it. A run opens no index, so an entry in these tests is a
few bytes under the name that a request looks for.

- The entries of each `.sfmr` file stay, in the workspace it records. Entries of another
  workspace's images, an index of an older format version, temporary files over an hour
  old and orphan mip level files go. Every other file under the directory that holds the
  tree has the same bytes after the run, and a dry run changes none and reports the same.
- An entry goes when a `.sift` file is extracted again or added, and the cluster patches
  alone when `mipmap_options` change.
- A `.sfmr` file that cannot be read keeps the entries of the whole tree, and a `.sift`
  file those of its workspace. Each is named, and the mipmaps are pruned all the same.
- A `.sfmr` or `.sift` file the reader refuses, as one that is damaged, of an older
  version or without a readable content hash, is named once and uses nothing. A refused
  `.sift` file is not taken as a missing one.
- The entries of a reconstruction whose `.sift` file is of another extraction stay, since
  a request finds them.
- Invalid `mipmap_options` keep the cluster patches and not the indexes.
- A cache directory that is a link, and a link in one, are not entered, and a directory
  with an entry's name stays.
- A tree in no workspace, or with a workspace of another version, is refused with nothing
  deleted, and a cancelled run keeps what it has not reached.

[test_ws_clean.py](../../../tests/test_ws_clean.py) checks the output, the exit status and
the binding's dict and exceptions, that a line names its file once, and that the index
and the cluster patches that *Resect Image* built stay while the reconstruction is in the
workspace and go after it is deleted.

## Non-goals

- **No limit on a directory's size.** It would need an order in which to delete, and
  nothing records when a file was last used.
- **Nothing is reported as missing.** A missing index or mipmap is made by the next run
  that needs it. [`sfm ws mipmaps --check`](ws-mipmaps-command.md#checking) reports
  missing mipmaps.
- **`.sift` files are not cleaned.** No run removes the feature folder that old extraction
  settings left.
