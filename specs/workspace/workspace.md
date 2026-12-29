# Workspace Specification

## Overview

An sfmtool workspace is a directory that serves as the root of a Structure from Motion
(SfM) project. It ties together images, extracted features, and reconstructions into a coherent unit. The
workspace supports iterative, interactive exploration of 3D structure: it lets
you rerun a stage without repeating options or paths.

A workspace is identified by the presence of a `.sfm-workspace.json` file at its root.

## Interactive Structure from Motion Pipelines

SfM works across multiple stages, starting from a set of images and
discovering the 3D relationships between them over time. The result is an estimate
of a point cloud of surface points and the poses and parameters of all the image cameras.
Random sampling and consensus (RANSAC) is used at multiple stages of the pipeline,
and a spurious solution can be accepted at any of them.

SfM pipelines have a large number of tweakable steps and parameter values. The results
you get depend heavily on the input dataset, there isn't a single fixed pipeline that
will give great results across the board. This means that your process can look like

1. Set or adjust the options and parameter values for the pipeline.
2. Run the pipeline on your images.
3. Evaluate the output. If it's not good enough, go back to 1.

Instead of trying to design a highly reliable pipeline, the purpose of the workspace is to make
it easier to inspect and wire together the stages of the pipeline reactively. If you've computed
part of the pipeline and it goes off course, don't restart from the beginning. Instead, keep the
partial results to inspect and as inputs to build on. If you've got a rough approximation
of camera positions, you should be able to start from that, not begin afresh from the images.

## Data Files in a Workspace

A workspace holds data files for an SfM pipeline, with the goal that no data file spans
multiple steps, and different pipelines or runs through the pipeline can overlap and reuse
data. Some examples of this include:

1. The only pipeline step for video files is to convert them to images. That way, images
   are always individually referenceable as file paths relative in the workspace.
2. A feature, match or reconstruction file is written whole by the step that makes it,
   and no step updates part of one. A file is written again only as a whole:
   [`sfm ws upgrade`](../cli/workspace/ws-upgrade-command.md) rewrites one to bring it
   to the current file version, and the viewer's *Save* writes an edited
   reconstruction over its own file ([saving.md](../gui/saving.md)). There are no
   mutable database files to incrementally update.
3. Every data format is inspectable by CLI commands (e.g. `sfm inspect`)
   and by the SfM Tool GUI.
4. We've defined file formats for SIFT features (`.sift`), feature matches (`.matches`),
   and SfM reconstructions (`.sfmr`).

## The `.sfm-workspace.json` File

### Creating a Workspace

```bash
# Initialize the current directory as a workspace
sfm ws init

# Initialize a new directory as a workspace
sfm ws init my_project

# Initialize with specific feature extraction settings
sfm ws init --feature-tool colmap --dsp my_project
sfm ws init --feature-tool opencv my_project
sfm ws init --feature-tool sfmtool my_project   # sfmtool's own Rust SIFT
sfm ws init --image-to-gray G --quantize-bits 8 my_project

# Bring every file in a workspace to the current file versions
sfm ws upgrade my_project
```

The `sfm ws init` command creates the directory (if needed) and writes `.sfm-workspace.json`.
When `--feature-tool` is omitted, the default is `sfmtool` (its own Rust SIFT), so a
bare `sfm ws init` produces a sfmtool-shaped `feature_options` block — not the
COLMAP-shaped one shown in the File Format example below.

### File Format

```json
{
  "version": 2,
  "feature_tool": "colmap",
  "feature_type": "sift-colmap",
  "feature_options": {
    "max_image_size": 4096,
    "max_num_features": null,
    "domain_size_pooling": false,
    "estimate_affine_shape": false,
    "peak_threshold": 0.006666666666666667,
    "edge_threshold": 10.0,
    "upright": false,
    "normalization": "L1_ROOT",
    "use_gpu": true,
    "image_to_gray": {
      "formula": "0.2126*R + 0.7152*G + 0.0722*B",
      "quantize_bits": 8
    }
  },
  "feature_prefix_dir": "features/sift-colmap-c2405a72d0875a97223cbeccadab3291"
}
```

The example shows the `colmap` option shape. Each tool defines its own
`feature_options` keys: `opencv` uses the OpenCV SIFT parameter names
(`nfeatures`, `nOctaveLayers`, `contrastThreshold`, `edgeThreshold`, `sigma`),
and `sfmtool` uses the Rust SIFT's parameters (`octave_layers`,
`contrast_threshold`, `edge_threshold`, `max_num_features`, `double_image`,
`double_image_below_long_side`, descriptor and orientation settings, etc.).
`sfm ws init` writes `double_image_below_long_side: 4096` for `sfmtool`, so a
new workspace does not double an image whose width or height is 4096 or more; a
workspace without the key has no such limit, and keeps its folder and its
`.sift` files
([SIFT § 1. Scale-space pyramid](../core/features/sift.md#1-scale-space-pyramid)).
`use_gpu` (COLMAP only) is excluded from the feature-cache hash since it does
not affect feature output. In version 2 every tool's `feature_options` also
carry the `image_to_gray` object
([Version 2: `image_to_gray`](#version-2-image_to_gray)).

**Fields:**

| Field | Type | Description |
|-------|------|-------------|
| `version` | integer | Format version of the workspace config file, `1` or `2`; a writer writes `2` ([Versions](#versions)) |
| `feature_tool` | string | Feature extraction tool: `"colmap"`, `"opencv"`, or `"sfmtool"` (the Rust SIFT in `sfmtool-core`; the default when `--feature-tool` is omitted) |
| `feature_type` | string | Feature type, which names the tool and any option that changes the output: `"sift-sfmtool"`, `"sift-opencv"`, or `"sift-colmap"` with `-dsp` for domain-size pooling and `-max<N>` for a feature cap other than 8192, as in `"sift-colmap-dsp-max4096"`; a workspace `sfm undistort` writes has `"sift-sfmtool-undistort"`. It is the start of the last component of `feature_prefix_dir` |
| `feature_options` | object | All parameters that affect feature output. Keys are tool-defined. See the `.sift` format spec for details |
| `feature_prefix_dir` | string | Relative path to the features subdirectory, including a content hash of the tool configuration |

The file `sfm ws init` writes has one more key, after `feature_prefix_dir`: a
`mipmap_options` object: the JPEG qualities of the workspace's mipmaps, the
stored reduced copies of its photographs with a side over 1536 px and no side
of 1 px, and the gamma the reduced levels of every photograph are averaged
through, `"sRGB"` or a number from 1 to 3 for a power law. It is read and
validated by `read_mipmap_options`
([mipmaps.md](../core/camera/mipmaps.md#the-workspace-setting)):

```json
"mipmap_options": {
  "jpeg_quality": 95,
  "full_resolution_jpeg_quality": 95,
  "gamma": "sRGB"
}
```

`sfm ws init` writes it with these values for every feature tool, so the
settings a workspace's mip level files are made at are stated in its file.
The key is optional: a file without it, such as one made before `sfm ws init`
wrote it, has these same settings, and its out-of-core photographs are read
from mipmaps as every workspace's are; `sfm ws upgrade` leaves it absent. An
object holds both qualities; one without `gamma` has `"sRGB"`, and
`sfm ws upgrade` leaves that key absent too.
`sfm undistort` writes the source workspace's settings, the default ones when
the source has no object, into the workspace it writes
([undistort-command.md](../cli/image-processing/undistort-command.md#workspace-config-sfm-workspacejson)).

A file written by a development build may also hold `out_of_core_long_side`
in the object, the out-of-core threshold that development builds wrote
(always 1536 when `sfm ws init` wrote it). The key is read without error and
has no effect, whatever its value: the threshold is the constant 1536, so a
workspace whose file holds another value has its photographs read under 1536
([mipmaps.md § Which photographs are out of core](../core/camera/mipmaps.md#which-photographs-are-out-of-core)).
Nothing writes the key, and `sfm ws upgrade` leaves a file that holds it as it
is.

The object and its retired key are part of version 2
([Versions](#versions)).
`sfm ws mipmaps` makes, checks and prunes the files under the workspace's
`.sfm-mipmaps/`
([ws-mipmaps-command.md](../cli/workspace/ws-mipmaps-command.md)).
An optional second file beside it in the workspace
root, `.sfm-named-image-lists.json`, names sets of the workspace's images by
pattern and frame range; it is described in
[`named-image-lists.md`](named-image-lists.md). The commands that take
`-r/--range` accept a set's name there
([`../cli/README.md`](../cli/README.md#the-shared--r--range-option)).

### Feature Prefix Directory

The `feature_prefix_dir` encodes both the feature type and the exact tool configuration into the
path. For example:

```
features/sift-colmap-d1245b460906df27ee4730273e0aba41
```

This is structured as `features/{feature_type}-{feature_cache_hash}`, where:

- `feature_type` identifies the descriptor format (e.g., `sift-colmap`, `sift-opencv`, `sift-sfmtool`)
- `feature_cache_hash` is a hash derived from `feature_tool`, `feature_type`, and
  `feature_options`, computed once when the folder is created
  ([The recorded folder name is authoritative](#the-recorded-folder-name-is-authoritative)).
  It is the XXH3-128, as 32 lowercase hex digits, of the compact JSON of the
  three with every object's keys sorted and without the top-level `use_gpu`,
  written as Python's `json.dumps(..., sort_keys=True, separators=(",", ":"))`
  writes it (a float in `repr` form such as `1e-05` or `3.0`, and every
  character outside printable ASCII as a `\uXXXX` escape). One function
  computes it, `feature_prefix_dir` in
  [`sfmtool_core::workspace`](../../crates/sfmtool-core/src/workspace/feature_options.rs),
  bound as `sfmtool.workspace.feature_prefix_dir`, so every writer, in Rust or
  Python, names the same folder for the same settings, and reinitializing a
  workspace with the same settings reuses its cached features. Options that a
  JSON record cannot hold as they are name no folder, since they could not be
  told apart from other options: a NaN or an infinite float, an integer outside
  the 64-bit range (below `-2**63` or above `2**64 - 1`), and a dict key that is
  not a string. The Rust function's `serde_json::Value` cannot hold any of
  them, and the binding raises `ValueError` for them, naming where the value
  is. It also raises `ValueError` for a list or dict nested more than 128
  levels deep, which includes one that holds itself: `serde_json` stops
  reading JSON at the 128th nested list or object, so no record holding it
  could be read back. It is a
  different value from the `feature_tool_xxh128` field stored inside each `.sift` file, which is
  the hash of that file's `feature_tool_metadata.json` bytes (see
  [Feature tool hash computation](../formats/sift-file-format.md#feature-tool-hash-computation)).

This design means that if you change feature extraction settings (e.g., enable domain size pooling
or change `max_num_features`), the hash changes and features are stored in a separate directory.
Previously extracted features are not overwritten or invalidated — they remain available if you
switch back.

### Versions

`.sfm-workspace.json` is at version 2. A writer writes version 2, and every
command that uses a workspace requires it
([A command that uses a workspace requires version 2](#a-command-that-uses-a-workspace-requires-version-2)).
`sfm ws upgrade` refuses a version 1 file too: sfmtool 0.4.1 is the last
release that reads it, and its `sfm ws upgrade` converts it to version 2. The
commands that only open the files they are given, and those that use neither
the workspace's settings nor its `.sift` files, work in a version 1 workspace;
the same section lists them.

- **Version 2**: every tool's `feature_options` carry the `image_to_gray`
  object at their top level, and no `gray_formula`
  ([below](#version-2-image_to_gray)).
- **Version 1**: the first version, which sfmtool 0.3 and earlier wrote. The
  `sfmtool` tool records its grey conversion as a `gray_formula` string in
  `feature_options`, and `colmap` and `opencv` do not state theirs. sfmtool
  0.4.1 is the last release that reads it.

`mipmap_options` needs no version of its own: no release reads or writes
it. sfmtool 0.4.1 ignores the whole object, so it reads a version 2 file this
build writes, and one holding the retired `out_of_core_long_side`, as any
other; this build reads every version 2 file a release or a development build
wrote, the retired key with no effect
([`mipmap_options`](#file-format)).

The version says which spelling a file uses without guessing from its keys, and
keeps one spelling per version rather than carrying `gray_formula` forward
beside the object.

#### Version 2: `image_to_gray`

A version 2 file's `feature_options` carry the same `image_to_gray` object a
version 2 `.sift` file records
([sift-file-format.md § `feature_options.image_to_gray`](../formats/sift-file-format.md#feature_optionsimage_to_gray)),
at their top level, for every feature tool, and each `.sift` file's
`feature_options` are a copy of the workspace's. The object is
`{"formula": …, "quantize_bits": …}`: a formula over the colour samples `R`, `G`
and `B` on `[0, 1]`, and an optional bit depth from 1 to 16 its value is rounded
to.

| `feature_tool` | `feature_options.image_to_gray` |
|----------------|---------------------------------|
| `sfmtool` | `{"formula": "0.2126*R + 0.7152*G + 0.0722*B"}` by default; a setting, which the `sfmtool` extractor honours for any formula and any `quantize_bits`, chosen with `sfm ws init --image-to-gray` and `--quantize-bits` |
| `colmap` | `{"formula": "0.2126*R + 0.7152*G + 0.0722*B", "quantize_bits": 8}`, fixed by the tool |
| `opencv` | `{"formula": "0.299*R + 0.587*G + 0.114*B", "quantize_bits": 8}`, fixed by the tool |
| `sfmtool-undistort` | its source's conversion ([`sfm undistort`](#sfm-undistort)); recorded, not settable |

For `colmap` and `opencv` the object records what the tool does rather than
choosing it, and extraction refuses one that differs.

#### Loading checks

`load_workspace_config`, the one reader of the file for the commands, refuses
at load, naming the file and what is wrong:

- a file that is not valid JSON, or whose top level is not a JSON object;
- a file with no `feature_tool` or no `feature_options` key;
- a file with no `version` key;
- a `version` other than `1` or `2`;
- a version 1 file, with the refusal of a version 1 workspace
  ([below](#a-command-that-uses-a-workspace-requires-version-2));
- a version 2 file with no `feature_prefix_dir`, or one that is not a string;
- a version 2 file whose `feature_options` are not a JSON object, carry
  `gray_formula` at the top level, carry no top-level `image_to_gray`, or carry
  one that does not parse.

The version 2 rules apply to the top level of `feature_options` only;
`sfmtool-undistort`'s nested `source_feature_options` is a copy of its source's
record and may hold a version 1 `gray_formula`.

#### The recorded folder name is authoritative

`feature_prefix_dir` is stored in the file so that nothing downstream has to
compute it: every command, the viewer and every `.sfmr` use the recorded name as
it is, and `load_workspace_config` requires it and returns it without computing
it again. A
folder name is computed only when a folder is created: by `sfm ws init`,
`sfm undistort`, `sfm sift --extract --tool` outside a workspace, and the
viewer's switch of another tool's record to the `sfmtool` defaults. Because `image_to_gray` is part
of the options a folder is named from, every folder created under version 2 is
new, for every tool, even with otherwise identical settings.

What this gives up: a hand edit of `feature_options` does not move the folder,
so it can put `.sift` files made under different settings into one folder. Each
`.sift` file records its own `feature_tool_metadata`, so that is detectable
afterwards. To change the options, run `sfm ws init --force`, which creates a
new folder.

#### No `.sift` file is written from version 1 settings

**No `.sift` file is written from version 1 settings.** Version 1 settings are
a record whose `feature_options` carry no `image_to_gray`, such as the record of
a `.sfmr` made in a version 1 workspace that sfmtool 0.4.1's `sfm ws upgrade`
did not rewrite; a version 1 workspace file is refused before its settings are
used
([A command that uses a workspace requires version 2](#a-command-that-uses-a-workspace-requires-version-2)).
The refusal says that sfmtool 0.4.1 is the last release that converts version 1
settings, and to run its `sfm ws upgrade` on the workspace.

Every `.sift` file is written by one of these, and the rule is checked in each:

| Writer | Reached from | Reads its settings from | Writes into | Refuses when |
|--------|--------------|-------------------------|-------------|--------------|
| `image_files_to_sift_files`, which writes each `.sift` that is missing or older than its image | `sfm sift --extract`, and implicitly `sfm solve`, `sfm match` and `sfm to-colmap-db` | the options and folder its caller passes: the workspace file's, read through `load_workspace_config`; for `sfm to-colmap-db`, the reconstruction's record; with `sfm sift --extract --tool` outside a workspace, the tool's defaults | the recorded `feature_prefix_dir`; with `--tool`, a folder named from the tool's defaults | the tool is `sfmtool-undistort`; the options carry no `image_to_gray`; a `colmap` or `opencv` object differs from its tool's row |
| `build_sift_files` in `sfmtool-core` | its Python binding | the options and folder it is handed; it never reads the workspace file | the folder it is handed | the options carry no `image_to_gray` |
| the workspace cache, through `build_sift_files`, which writes each `.sift` that is missing | a run that reads the SIFT index or the cluster patches, in the viewer, `sfm xform` or Python | the reconstruction's `.sfmr` record, not the workspace file, so the files go where the reconstruction looks for them | the recorded folder | the record names another tool than `sfmtool`, or carries no `image_to_gray` ([workspace-cache.md](../core/workspace/workspace-cache.md#the-sift-index)) |
| `sfm undistort` | `sfm undistort` | the input `.sfmr`'s record and the undistorted images | a new folder in its output | never, for version reasons |

Each writer checks only when it has something to write, so with every file up
to date a record of version 1 settings reads the files that are there; the
readers refuse a version 1 `.sift` file
([sift-file-format.md § Format versions](../formats/sift-file-format.md#format-versions)).

**`sfm to-colmap-db`** reads its settings from the `.sfmr`, not the workspace
file, and a `.sfmr` made in a version 1 workspace can still record version 1
settings. When some `.sift` file of such a record is missing or older than its
image, the extraction refuses the record's settings, and nothing is written.

<a id="sfm-undistort"></a>**`sfm undistort`** writes its own workspace
(`feature_tool` `sfmtool-undistort`, `feature_options` holding the source's
`source_feature_tool` and `source_feature_options` and the warp's `fit` and
`filter`) as version 2, with a top-level `image_to_gray` converted from the
source as its record states it (`recorded_image_to_gray`): the source's own
top-level object, else its `gray_formula` as `{"formula": …}`, else the source
tool's row, a version 1 `sfmtool-undistort` source being read from its own
nested record the same way. Its `.sift` files are version 2 with that object, and their readings are
computed by decoding the undistorted image files it wrote, so they describe
those images. Its folder, `features/sift-sfmtool-undistort-{hash}`, is named over
its whole `feature_options`. It writes only to a new or empty directory, so
undistorting again needs another output directory or the earlier one deleted
([undistort-command.md](../cli/image-processing/undistort-command.md#the-output-directory-is-new-or-empty)).

#### A command that uses a workspace requires version 2

**A command that does work with a workspace's settings or with the features in
its feature folders requires a version 2 workspace, and refuses a version 1
one before it does any work**, whether or not the `.sift` files it needs are
there. That work is extracting, matching, solving, transforming or refining a
reconstruction, and drawing or measuring from its `.sift` features. Opening a
file the user gives is not such work: it reads what the file records, at any
version its reader reads and in any workspace. `SfmrReconstruction.load` fills
in an older `.sfmr`'s keypoints from the `.sift` files it records, and a
reconstruction with no thumbnails takes them from those files, as the viewer
and `sfm web-export` do; a version 1 `.sift` file it would read there is
refused by the reader
([sift-file-format.md § Format versions](../formats/sift-file-format.md#format-versions)).

The refusal is one message: it names the workspace file, says it is version 1
and that sfmtool works only in a version 2 workspace, and says that sfmtool
0.4.1 is the last release that upgrades a version 1 workspace: to install it,
run `sfm ws upgrade` on the workspace, then use the workspace with this
release.

```
The workspace file /home/user/SeoulBull/.sfm-workspace.json is version 1, and
sfmtool works only in a version 2 workspace. sfmtool 0.4.1 is the last release
that upgrades a version 1 workspace: install it, run `sfm ws upgrade` on the
workspace, then use the workspace with this release.
```

Version 1 settings cannot write a `.sift` file
([No `.sift` file is written from version 1 settings](#no-sift-file-is-written-from-version-1-settings)),
and the readers refuse a version 1 `.sift` file, so a command could do such
work in a version 1 workspace only with version 2 files a hand put there;
requiring version 2 gives one answer for every command. `sfm ws upgrade`
refuses a version 1 workspace too, with a message of its own
([ws-upgrade-command.md § Errors](../cli/workspace/ws-upgrade-command.md#errors)),
and so does `sfm ws clean`
([ws-clean-command.md § Errors](../cli/workspace/ws-clean-command.md#errors)).

The check is made in two places, both in
[`_workspace.py`](../../src/sfmtool/_workspace.py), with the same message:

- **`load_workspace_config`**, the one reader of the workspace file's settings,
  raises `Version1WorkspaceError` for a version 1 file. Every command that
  reads the settings reads them through it before any work, so a command that
  loads them gets the refusal with no code of its own: `sfm sift`, every mode
  of `sfm match`, `sfm solve` from images and from a `.matches` file,
  `sfm to-colmap-db` and `sfm match --derive-pairs` from a `.matches` file,
  `sfm pick-images`, `sfm from-colmap-bin`, and `sfm sift --draw` and, without
  `--reconstruction`, `sfm flow`, which find `.sift` files through the settings.
- **`require_version_2_workspace`** refuses a version 1 workspace for a command
  that does such work from a `.sfmr`'s `.sift` files, which it finds through
  the `.sfmr`'s own record rather than the workspace's settings. Each calls it
  before any work: `sfm densify`, `sfm merge`, whose save reads image readings
  from them, `sfm to-colmap-db` from a `.sfmr`, `sfm undistort`,
  `sfm embed-patches` and `sfm flow --reconstruction`; `sfm epipolar`, in both
  its modes, `sfm heatmap`, `sfm inspect --strips`, `sfm xform` and `sfm align`
  for a `sift_files` input, `sfm xform` whatever its steps, since several steps
  and the save read its `.sift` files; `sfm xform` also for a `sift_files`
  `--align-to` reference, whose `.sift` files it reads for the keypoints when
  the reference carries no inline keypoints; `sfm align` with either method,
  since it transforms and saves the reconstructions as `sfm xform` does; and
  `sfm compare` for a `sift_files` input when it draws `--strips` or matches
  points by coordinate, which it does with `--by-coordinate` and by default
  when the inputs share no `.sift` file. It makes that choice before any work;
  matching by feature index, its default when the inputs share their `.sift`
  files, reads none of them. `sfm heatmap` and matching by coordinate read the
  `.sift` files only for a reconstruction without inline keypoints, and refuse
  the workspace either way.

The commands that open the files they are given and write them out or report
on them work in a version 1 workspace: `sfm inspect` of a `.sfmr`, `.matches`
or `.sift` file, `sfm analyze`, `sfm explorer`, `sfm web-export`,
`sfm to-colmap-bin` and `sfm to-nerfstudio` (which write a `sift_files`
reconstruction's keypoints from the `.sift` files it records, `sfm to-nerfstudio`
only with `--include-colmap`),
`sfm estimate-intrinsics` (which reads a `.matches` file's image sizes) and
`sfm cluster-patches` (which reads a `.matches` file and the photographs).
`sfm panorama`, `sfm render-patches` and `sfm motion` use neither the
workspace's settings nor its `.sift` files: they read the photographs and
a `.sfmr`, an `embedded_patches` one for `sfm render-patches` and only when
given one for `sfm motion`, so they work too. `sfm inspect` of an image reports
its readings as unavailable, with the refusal, since they are taken through the
workspace's conversion. sfmtool 0.4.1's `sfm ws upgrade` and `sfm ws init
--force` are what move a version 1 workspace to version 2.

#### Refusals

| Refusal | Raised by | Its message |
|---------|-----------|-------------|
| Version 1 workspace | `load_workspace_config`, `require_version_2_workspace` | names the workspace file, says it is version 1 and that sfmtool works only in a version 2 workspace, and says that sfmtool 0.4.1 is the last release that upgrades one: install it, run `sfm ws upgrade` on the workspace, then use the workspace with this release |
| Version 1 settings | `image_files_to_sift_files`, `build_sift_files`, for options their caller passes, since no command passes a version 1 workspace's | says the feature options carry no `image_to_gray`, so they are version 1 settings, from which no `.sift` file is written, and that sfmtool 0.4.1 is the last release that converts them: install it and run `sfm ws upgrade` on the workspace |
| An `sfmtool-undistort` tool | `image_files_to_sift_files` | says the files of an undistorted workspace are made by `sfm undistort` and cannot be extracted, and to run `sfm undistort` again, into a new or empty directory |
| `colmap` or `opencv` conversion differs | `image_files_to_sift_files` | names the tool and the one conversion it makes |
| Version 1 `sfmtool` record | the viewer | says the node records version 1 `sfmtool` settings, from which no `.sift` file is written, and that sfmtool 0.4.1 is the last release that converts them |
| Invalid workspace file at load | `load_workspace_config` | names the file and what is wrong, each case in [Loading checks](#loading-checks) |
| `sfm ws upgrade` cannot upgrade | `sfm ws upgrade` | each case in [ws-upgrade-command.md § Errors](../cli/workspace/ws-upgrade-command.md#errors): no workspace file, a version 1 workspace file of the tree (naming sfmtool 0.4.1, the last release that upgrades one), a workspace file it cannot read, and a directory it cannot list; all are found before anything is written |

#### Migration

No command rewrites the workspace file unless the user runs one of these:

- **sfmtool 0.4.1's `sfm ws upgrade`** is the one that moves a version 1
  workspace to version 2: it converts its `.sift` files to version 2 in new
  folders and rewrites the workspace file and every file that names them,
  keeping every option. This release's
  [`sfm ws upgrade`](../cli/workspace/ws-upgrade-command.md) rewrites the
  files of a version 2 workspace that are below their format's current
  version and that the current reader reads, lists those the reader refuses,
  never writes the workspace file, and refuses a version 1 one. That command's
  spec says which files and versions it rewrites, and
  [format-versions.md](../formats/format-versions.md#where-the-versions-are)
  gives each format's current version and the oldest version read.
- **`sfm ws init` and `sfm ws init --force`** write version 2 with fresh
  options from the tool's defaults and the flags, the tool's `image_to_gray`
  row, and a new folder named from them. `--force` drops any hand-edited option,
  which is why the refusal of a version 1 workspace points at sfmtool 0.4.1's
  `sfm ws upgrade`. The old folder stays on
  disk, and the named image lists file is not touched.
- **`sfm ws init --image-to-gray FORMULA --quantize-bits B`** sets the
  `sfmtool` tool's conversion before the folder is named. The formula is checked
  against the grammar and `B` must be an integer from 1 to 16; with
  `--feature-tool colmap` or `opencv` either flag is an error.

**`.sfmr` files.** `workspace.contents` copies the workspace's `feature_tool`,
`feature_type`, `feature_options` and `feature_prefix_dir`, so a `.sfmr` written
from a version 2 workspace holds the object in
`workspace.contents.feature_options`, and one written from a version 1 workspace
holds that file's version 1 settings. For a workspace file without a
`feature_type`, the `.sfmr` and `.matches` writers record the type
`feature_type_for_tool` names for its `feature_tool` and `feature_options`.
A `.sfmr` or `.matches` file finds its
`.sift` files through its own record.

A `.sfmr` carries each image's sharpness and gradient structure
tensor under one `image_to_gray`. A writer takes the conversion from the value
it writes, or else from `workspace.contents.feature_options.image_to_gray`, and
copies each image's readings from its version 2 `.sift` file when that file
records the same conversion; see
[`../formats/sfmr-file-format.md` § Where a writer gets the values](../formats/sfmr-file-format.md#where-a-writer-gets-the-values).

### Protection Against Nesting

`sfm ws init` prevents creating a workspace inside an existing workspace, since nested workspaces
create ambiguity about which workspace a file belongs to. Use `--force` to override this check
if you have a specific reason to nest. `sfm undistort` writes its output as a workspace beside the
reconstruction by default, which is inside the source workspace. A file belongs to the nearest
workspace above it, so a search for photographs leaves a nested workspace's images out
([Directories a search leaves out](#directories-a-search-leaves-out)).

## Workspace Directory Layout

A workspace has no mandatory internal structure beyond the `.sfm-workspace.json` file. Images can
live in any subdirectory. The one directory that holds files derived from its
images as a cache is `.sfm-mipmaps/` at the root, the
[mipmap directory](../core/camera/mipmaps.md#the-mipmap-directory): reduced
copies of its photographs with a side over 1536 px and no side of 1 px and a
full-resolution copy of those whose originals cannot be read by region. It
holds a `CACHEDIR.TAG`, can be deleted at any time, and every search for the
workspace's images skips it.
A typical workspace looks like this:

```
my_project/
├── .sfm-workspace.json
├── frames/                              # Images from video extraction
│   ├── scene_0001.jpg
│   ├── scene_0002.jpg
│   └── ...
├── photos/                              # Images from a camera
│   ├── DSC_0001.JPG
│   └── ...
├── frames/features/sift-colmap-d124.../  # Extracted features (auto-created)
│   ├── scene_0001.jpg.sift
│   ├── scene_0002.jpg.sift
│   └── ...
├── photos/features/sift-colmap-d124.../  # Features for photos (auto-created)
│   ├── DSC_0001.JPG.sift
│   └── ...
├── matches/                             # Default matches output directory
│   └── 20250115-00-sequential_1-50.matches
├── .sfm-sift-indexes/                   # SIFT indexes (built when needed)
│   ├── CACHEDIR.TAG
│   └── 5d1f0c27a3e94b6d8f20c41b7e6a9d53.kdf
├── .sfm-cluster-patches/                # Cluster patches (built when needed)
│   ├── CACHEDIR.TAG
│   └── b81e6f02d47c4a95a3d06e1f98c27b34.matches
├── tvg-matches/                         # Matches with two-view geometries
│   └── 20250115-01-sequential_1-50-verified.matches
└── sfmr/                               # Default reconstruction output directory
    ├── 20250115-00-frames_1-50.sfmr
    ├── 20250115-01-frames_1-100.sfmr
    └── 20250116-00-photos_1-88.sfmr
```

### Which files are photographs

A file is taken for a photograph by the extension of its name, compared
without regard to case, so `DSC_0001.JPG` is one. The extensions are `.png`,
`.jpg`, `.jpeg`, `.tif`, `.tiff` and `.bmp`, one rule stated in
[`workspace/photograph_files.rs`](../../crates/sfmtool-core/src/workspace/photograph_files.rs)
as `PHOTOGRAPH_EXTENSIONS`, with `is_photograph_file_name` to test a name, and
bound to Python as `sfmtool.workspace.PHOTOGRAPH_EXTENSIONS`, a tuple of
lower-case extensions with their leading `.`.

Every command and the viewer choose photographs by it. These are the files
`sfm sift`, `sfm match`, `sfm solve`, `sfm pick-images`,
`sfm estimate-intrinsics` and `sfm ws mipmaps` take for images when they
expand a directory or a named image list, the files `sfm camrig cp` assigns
to a `rig_config.json` sensor, the image files `sfm inspect` summarizes, the
files the viewer's [*Add Images...*](../gui/edits/add-images.md) dialog
lists, the image sequence `sfm motion` reads, the files a sensor's pattern may
match in `sfm camrig create` and in the `.camrig` `sfm estimate-intrinsics`
writes, the panoramas `sfm pano2rig` reads, and the files
`sfm extract-frames` and `sfm pick-images` refuse as a video because ffmpeg
would open them as a one-frame video.

Each of the six formats is read by every image reader that takes
photographs: the Rust readers (`ImageU8::read_rgb` and `image_dimensions`,
bound as `sfmtool.fileio.read_image_rgb` and `image_dimensions`; the `image`
crate with its default formats, see
[reading-and-writing-images.md](../core/camera/reading-and-writing-images.md)),
which the `sfmtool` and `opencv` SIFT backends, the `.sift` thumbnails, the
mipmaps and the viewer decode through, and COLMAP's own reader, which the
`colmap` SIFT backend extracts through.

The commands that expand a directory use a file named directly on the command
line, rather than found in a directory or a list, whatever its extension.
The searches leave out whole directories too, as the next section says.

### Directories a search leaves out

A search for photographs leaves out every file below two kinds of directory:

- **A nested workspace**: a directory that holds a `.sfm-workspace.json`. The
  upward search ([Workspace Discovery](#workspace-discovery)) gives its files
  that workspace, not the one searched, so an output of `sfm undistort` inside
  its source workspace adds no image to a search of the source.
- **A marked directory**: one that holds a file named `.sfm-not-photographs`.
  Its files are pictures made from photographs, such as heatmaps, or copies of
  photographs.

Only the presence of either file counts. The directory searched is always
searched, whether or not it is of one of the kinds or below one, so naming such
a directory, or a directory in it, uses its images. Of several directories
given, each is searched by itself: `ws ws/pin_undistorted` takes the images of
both. A file given by name is used wherever it is. A wildcard argument that a
shell or `sfm` expands names each file and directory it gives.

An **image pattern** names its searched directory by its leading segments
without a wildcard or a frame field. `**/*.jpg` and `*/images/*.jpg` take no
file of the nested workspace `pin`; `pin/images/*.jpg` and `pin/**/*.jpg` do.

What this means for each search:

| Search | The images of such a directory |
|---|---|
| A directory given to `sift`, `match`, `solve`, `motion`, `pick-images` or `ws mipmaps` | left out and counted |
| A [named image list](named-image-lists.md) | left out and counted unless an entry's pattern names the directory, on disk and in the image names of a `.sfmr` file alike |
| The pattern of `sfm camrig create` | left out and counted unless it names the directory |
| A `.camrig` pattern applied to a run's images | covered when they are among the run's images, given by name or held by its `.matches` file; otherwise as for `camrig create`, without a count |
| `sfm camrig cp` of a `rig_config.json` | left out and counted when they are below the folder a sensor's `image_prefix` names; a prefix that names a folder in the directory takes them |
| `sfm ws mipmaps --prune` | a nested workspace's mipmap directory is not searched, and the command lists the workspace; the mipmaps of a marked directory's images are kept while the images exist |
| `sfm pano2rig`, and *Add Images...* with `list_camera_image_candidates` | none is reached: `pano2rig` reads only the files directly in the directory it is given, and the viewer only those directly in the directories the reconstruction's image names name |

A command that leaves images out prints how many, where and why:

```
Left out 51 image(s): 34 in viz (marked .sfm-not-photographs), 17 in pin_undistorted (a nested workspace). To use a directory's images, name it.
```

It names the three directories with the most images and counts the rest
together. When nothing else was found it stops with an error that gives the
same directories. The count is of images, not of files of other kinds. The error
for a named image list whose every match is left out gives the first directory
only, and counts files of every kind.

The searches for other files are not affected: the ones for `.camrig` and
`.sfmr` files, `sfm ws upgrade` and `sfm ws clean` enter these directories.

**Which commands mark a directory.** `sfm sift --draw`, `sfm epipolar
--pairs-dir`, `sfm heatmap`, `sfm render-patches`, `sfm motion
--save-flow-dir` and `sfm to-nerfstudio` write `.sfm-not-photographs` in their output directory before
the first picture, with two lines of text that say what the file does; a marker
already there is kept as it is. A mark hides every photograph in the directory
from later searches, so these commands write only to a directory that is new,
empty or already marked. They refuse any other before they do any work:

```
Error: Invalid value for '-o' / '--output': images is not empty: it holds f_01.jpg, f_02.jpg, f_03.jpg and 14 more, and no .sfm-not-photographs. That file marks a directory of pictures, which searches for photographs leave out. Give a new or empty directory or, if this one holds no photograph, put an empty file of that name in it. Nothing was written.
```

`sfm epipolar --pairs-dir` and `sfm to-nerfstudio` are stricter and take only a
[new or empty](../cli/visualization/epipolar-command.md#the-output-directory-is-new-or-empty)
directory. A command that writes one picture to a path it is given marks
nothing, and neither do the commands whose output is photographs, such as
`sfm undistort` and `sfm extract-frames`. `sfm web-export` does not mark its
output either, since that is a site to publish and `--overwrite` accepts a
directory that holds other files. A user can put the marker in any
directory of their own.

The rule is in
[`workspace/search_boundary.rs`](../../crates/sfmtool-core/src/workspace/search_boundary.rs):
`search_boundary_of` for a directory and `search_boundary_of_match` for a file
that a pattern matches give the nearest such directory and its kind, and
`NOT_PHOTOGRAPHS_MARKER` is the marker's name. All three are bound in
`sfmtool.workspace`, and each search asks once per directory it found a file
in, not once per file. `make_picture_directory` in
[`_output_directory.py`](../../src/sfmtool/_output_directory.py) marks an
output directory.

### Reconstruction Output

`.sfmr` reconstruction files can be placed anywhere within the workspace. When `sfm solve` is
run without an explicit output path, it writes to the `sfmr/` directory at the workspace root.
This is a default convention, not a requirement — commands that consume `.sfmr` files locate
the workspace through the embedded workspace reference, not by assuming a fixed output location.

### Feature Storage Convention

Features are stored alongside their source images, not in a single flat directory. The
`feature_prefix_dir` is appended to each image's parent directory:

```
{workspace}/{image_parent}/{feature_prefix_dir}/{image_basename}.sift
```

For an image at `frames/scene_0001.jpg` with `feature_prefix_dir` of
`features/sift-colmap-d1245b460906df27ee4730273e0aba41`, the `.sift` file is at:

```
frames/features/sift-colmap-d1245b460906df27ee4730273e0aba41/scene_0001.jpg.sift
```

This convention means:
- Multiple image directories within one workspace each get their own feature subdirectory
- Features stay close to their source images in the filesystem
- Different feature configurations coexist without conflict

### The SIFT Index

A reconstruction's descriptors can be indexed into one
[`.kdf` file](../formats/kdf-file-format.md), so that a patch of one photograph
can be looked for in every other one
([the constellation query](../core/features/kdf-constellation-query.md)). The
workspace's indexes are in its directory **`.sfm-sift-indexes/`**, one file for each
set of images and features that one was built of, named by a key of the
reconstruction's `feature_prefix_dir`, the images' names, the content hashes of
their `.sift` files and the `.kdf` format version:

```
.sfm-sift-indexes/5d1f0c27a3e94b6d8f20c41b7e6a9d53.kdf
```

[`../gui/sift-index.md § The key`](../gui/sift-index.md#the-key) states the key's
exact contents. Every reconstruction with the same images and features uses the same
file, whatever it is called and wherever in the workspace it is saved, and one whose
images span several image directories still has one index.

It is a cache directory: it holds a `CACHEDIR.TAG` and can be deleted at any time.
`sfm ws upgrade` does not enter it, and
[`sfm ws clean`](../cli/workspace/ws-clean-command.md) deletes the indexes in it that no
`.sfmr` file in the workspace uses. The files are optional and nothing creates one
as part of `sfm ws init` or `sfm sift`. A run of an op that reads the index, from the SfM
Explorer, Python or `sfm xform`, or of a step of SfM Explorer that does, finds the one
of its reconstruction's images, and builds it where it is missing, with the `.sift`
files that the images lack
([`../core/workspace/workspace-cache.md`](../core/workspace/workspace-cache.md#the-sift-index)).
The SfM Explorer says on the node's Scene tree row whether there is one
([`../gui/sift-index.md`](../gui/sift-index.md)).

### The Cluster Patches

The features of a SIFT index can be clustered into candidate tracks and each cluster
refined into a patch, as `sfm match --cluster` and `sfm cluster-patches` do. The
workspace's directory **`.sfm-cluster-patches/`** holds such `.matches` files, one for
each index and each set of build settings, named by a key of the index's key, the
settings, the workspace's `mipmap_options` and the `.matches` format version
([`../gui/index-files.md`](../gui/index-files.md#the-key-of-the-cluster-patches)):

```
.sfm-cluster-patches/b81e6f02d47c4a95a3d06e1f98c27b34.matches
```

It is a cache directory as the SIFT index's is: it holds a `CACHEDIR.TAG`, can be
deleted at any time, is not entered by `sfm ws upgrade`, and is cleaned by `sfm ws
clean`. A run that reads a file there and finds none writes it: of
*Resect Image*, there or from Python, and of SfM Explorer's *Create Track Here* and *Find
Nearby Tracks*. `sfm cluster-patches` writes its output where it is told to and
neither reads nor writes this directory.

## Workspace Discovery

Many commands need to find the workspace without being told explicitly. sfmtool uses upward
directory search: starting from the directory containing the input files, it walks up the
directory tree until it finds a `.sfm-workspace.json` file.

```
/home/user/my_project/.sfm-workspace.json    <-- found
/home/user/my_project/frames/scene_0001.jpg  <-- starting from here
```

This is analogous to how `git` finds the `.git` directory.

The search walks up the path as given, made absolute against the current directory, so a
relative path such as a bare file name is searched above the current directory too. A `..` is
kept as written, so the walk goes up the path's text (the parent of `ws/colmap/..` is
`ws/colmap`), and links are not resolved: a directory reached through a link belongs to the
workspace around the link, not to one around its target, so a workspace whose image folder
links to storage outside it is the workspace of those images, and the directory found is an
ancestor of the path as given. The search starts at the path itself, which may be a directory,
a file or a path that does not exist yet; a file or a missing path holds no marker, so the
search finds the directory a search from its parent would. The rule is
`find_workspace_for_path` in `sfmtool-archive-io`
([archive-io-crate.md](../formats/archive-io-crate.md)), which Python calls as
`sfmtool.workspace.find_workspace_for_path`.

### Discovery in Commands

Different commands discover the workspace in different ways depending on their inputs:

- **`sfm sift --extract`**: Finds the workspace from the common parent of the provided image
  paths. If no workspace is found and `--tool` is not specified, the command fails with a
  helpful message suggesting `sfm ws init`.

- **`sfm solve`**: Finds the workspace from the common parent of the image directories being
  solved. The workspace provides feature tool settings needed to locate `.sift` files.

- **`sfm flow`**: Finds the workspace of each of its two images, and fails unless both are in
  the same one. With `--reconstruction` it uses the `.sfmr` file's workspace instead.

- **Commands that take `.sfmr` files** (e.g., `sfm inspect`, `sfm xform`, the GUI viewer):
  Resolve the workspace from metadata embedded in the `.sfmr` file itself (see next section).

## Workspace References in `.sfmr` Files

Every `.sfmr` file embeds workspace information in its `metadata.json.zst` under the `workspace`
key:

```json
{
  "workspace": {
    "absolute_path": "/home/user/my_project",
    "relative_path": "../..",
    "contents": {
      "feature_tool": "colmap",
      "feature_type": "sift-colmap",
      "feature_options": { ... },
      "feature_prefix_dir": "features/sift-colmap-d1245b460906df27ee4730273e0aba41"
    }
  }
}
```

This embeds a snapshot of the workspace configuration at the time the `.sfmr` file was written,
plus path information for relocating the workspace later.

### Path Resolution Strategy

When a `.sfmr`, `.matches` or `.kdf` file is opened, the workspace it records
is resolved by the rule
[sfmr-file-format.md § Workspace Concept and Path Resolution](../formats/sfmr-file-format.md#workspace-concept-and-path-resolution)
states: the recorded relative path, then the recorded absolute path, then the
upward search [Workspace Discovery](#workspace-discovery) describes, from the
file's path.

### Why Both Relative and Absolute Paths?

Each step finds the workspace in a different case:

| Scenario | Which step finds the workspace |
|----------|-----------------|
| `.sfmr` is inside the workspace, nothing moved | Relative path |
| Whole workspace, with the `.sfmr` inside it, moved or copied to another machine | Relative path |
| `.sfmr` copied out of the workspace | Absolute path |
| `.sfmr` moved to a directory at another depth in its workspace, which has moved too or whose absolute path the file does not record | Upward search |

### Image Path Resolution

All image paths stored in the `.sfmr` file (`images/names.json.zst`) are relative to the
workspace directory, not relative to the `.sfmr` file. Once the workspace is resolved, an
image path like `frames/scene_0001.jpg` resolves to
`{resolved_workspace}/frames/scene_0001.jpg`. Each is an image name, and a reader and a
writer of the format refuse to hold anything else, so it always names a file inside the
workspace
([sfmr-file-format.md § `images/names.json.zst`](../formats/sfmr-file-format.md#imagesnamesjsonzst)).

This separation between "where is the workspace" and "where are images within the workspace"
is what makes `.sfmr` files portable. The workspace location can change, but the internal
structure stays consistent.

### Feature File Resolution

Similarly, `.sift` feature files are located by combining the workspace directory, the image's
parent directory, the `feature_prefix_dir`, and the image basename:

```
{workspace}/{image_parent}/{feature_prefix_dir}/{image_basename}.sift
```

The `feature_prefix_dir` is stored in the `.sfmr` metadata, so a reconstruction always knows
which specific feature configuration was used, even if the workspace has since been
reinitialized with different settings.

## How Commands Use the Workspace

The workspace eliminates repetition across commands. Here's what a session looks like:

```bash
# One-time setup: COLMAP's SIFT with domain size pooling
sfm ws init --feature-tool colmap --dsp my_project

# Extract features — workspace provides the tool and options
sfm sift --extract my_project/frames/

# Solve — workspace provides feature locations
sfm solve -i my_project/frames/

# Try again with fewer features — workspace still provides the base config
sfm solve -i --max-features 500 my_project/frames/

# Try global SfM
sfm solve -g my_project/frames/

# Inspect a result — workspace resolved from the .sfmr file
sfm inspect my_project/sfmr/20260101-00-solve.sfmr

# View in the GUI — workspace resolved from the .sfmr file
sfm explorer my_project/sfmr/*.sfmr
```

Without the workspace, `sfm sift` would need `--tool colmap --dsp` every time. `sfm solve`
would need to know where features are stored. The GUI would need to be told where images live.
The workspace makes all of this implicit.

## Workspace Lifecycle

### Changing Feature Settings

The workspace config points to one feature configuration at a time, but the hash-based feature
directories mean you can freely switch between configurations without losing previous work.

```bash
# Start with COLMAP's default settings
sfm ws init --feature-tool colmap my_project
sfm sift --extract my_project/frames/
sfm solve -i my_project/frames/
# Features are in frames/features/sift-colmap-a1b2c3d4...

# Try domain size pooling — reinitialize the workspace
sfm ws init --feature-tool colmap --dsp --force my_project
sfm sift --extract my_project/frames/
sfm solve -i my_project/frames/
# Features are in frames/features/sift-colmap-dsp-e5f6a7b8... (different type and hash)

# Switch back to the original settings
sfm ws init --feature-tool colmap --force my_project
# The original features in frames/features/sift-colmap-a1b2c3d4... are still there
# No need to re-extract — sfm sift will find them cached
sfm sift --extract my_project/frames/
```

A version 1 workspace's folder cannot be returned to this way: `sfm ws init`
writes version 2, whose options carry `image_to_gray`, so its folder name is
always a new one.

Each configuration produces a different `feature_prefix_dir` hash, so its features are stored
in a separate directory. Reinitializing the workspace changes which configuration is active
but does not touch any existing feature directories. This makes it cheap to experiment: try
different settings, compare the resulting reconstructions, and switch back without re-extracting.

### Existing `.sfmr` Files After Reinitializing

Each `.sfmr` file embeds a snapshot of the workspace configuration at the time it was created,
including the `feature_prefix_dir`. This means existing `.sfmr` files continue to resolve their
feature files correctly even after the workspace is reinitialized with different settings. The
`.sfmr` file doesn't depend on the current workspace config — it carries its own copy.

### Recovering Previous Settings

Since every `.sfmr` file embeds the full workspace configuration from when it was created
(the `workspace` key in `metadata.json.zst`), you can inspect any previous reconstruction to
recover the exact feature tool, options, and prefix directory that produced it. This acts as
an implicit history of workspace configurations — even if you've reinitialized the workspace
many times, each `.sfmr` file records what settings were active when it was built.

### Cleanup

Old feature directories are never deleted automatically. This is by design — they may be
referenced by existing `.sfmr` files, or you may want to switch back to that configuration
later. If you're sure a feature directory is no longer needed, delete it manually.

## Camera Intrinsics

A workspace can commit known-good camera intrinsics through optional
`camera_config.json` files. Resolution is closest-ancestor-wins from the image's
parent directory up to the workspace root. When present, the file is the sole
source of camera setup for those images, and `--camera-model` on the command
line refits the file's camera to the model it names. See
[`camera-config.md`](camera-config.md) for the file format and semantics.

Multi-sensor rigs are described by `.camrig` files
([`../formats/camrig-file-format.md`](../formats/camrig-file-format.md)). The
commands refuse a workspace whose root holds a `rig_config.json`, COLMAP's rig
config, and name the `sfm camrig cp` command that converts it to a `.camrig`;
see [`rig-config.md`](rig-config.md).

## Design Principles

1. **Convention over configuration**: Sensible defaults mean most projects need only `sfm ws init`
   with no options.

2. **Don't repeat yourself**: Settings that apply to the whole project are stored once in the
   workspace, not passed on every command.

3. **Non-destructive iteration**: Changing feature settings creates a new feature directory
   rather than overwriting the old one. Multiple reconstructions coexist as separate `.sfmr`
   files.

4. **Portability**: Workspace-relative paths in `.sfmr` files mean reconstructions work across
   machines and operating systems.

5. **Discoverable**: Upward directory search means you don't need to be in the workspace root
   to run commands — any subdirectory works.

6. **Minimal footprint**: The workspace is marked by one JSON file, `.sfm-workspace.json`.
   There's no database and no lock file. Beside it at the root are, optionally, the named
   image lists file `.sfm-named-image-lists.json` and the `.sfm-mipmaps/` cache; the cache
   can be deleted at any time ([Workspace Directory Layout](#workspace-directory-layout)).
