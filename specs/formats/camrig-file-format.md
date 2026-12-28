# The camera rig file format

A `.camrig` file stores a **camera rig**: a set of cameras (called *sensors*)
held in fixed relative poses. It is deliberately one format for the whole
range of rigs sfmtool produces:

- a single free-floating camera (1 sensor),
- a back-to-back fisheye pair such as the one `sfm insv2rig` extracts (2 sensors),
- a six-face cubemap from `sfm pano2rig` (6 sensors),
- a spherical tile rig — the "sphere discretised as a rig of pinhole patches"
  of `specs/core/spherical/spherical-tiles-rig.md` — from a few dozen up to ~100 000
  sensors.

Having one format means every rig sfmtool builds can be saved and restored
the same way, and tooling that consumes rigs does not branch on rig type.

## Format design principles

A `.camrig` file is an archive-container file, like `.sift`, `.matches` and
`.sfmr`: a ZIP archive of individually zstd-compressed members, compact JSON for
metadata, little-endian columnar binary for tables, and XXH128 hashes over the
uncompressed bytes so a reference to a `.camrig` file can use the content hash
held inside it. [archive-container.md](archive-container.md) specifies that
container — the member layout, the shape-and-type naming of data members, and
how the hashes are composed. Only what is specific to `.camrig` is below.

The format is designed so that a 100 000-sensor rig stays small: sensors
that share intrinsics reference a single shared camera (see *Cameras* below),
and a co-centric rig, where every sensor has the same optical center, will
have all zero translations — both compress to almost nothing under zstd.

## Format versions

`metadata.version` records the format version. The current version, which a
conforming writer writes, is `3`, and the oldest version a reader reads is
`2`. A reader refuses a file of any other version:

- **Version 1**, which only development builds between sfmtool 0.2 and 0.3
  wrote, with a message that names the file, its version, the oldest version
  read and the last release that reads it, so the user can upgrade the
  workspace with that release:

  ```
  <path> is a version 1 .camrig file, and this sfmtool reads .camrig files of
  version 2 or later. sfmtool 0.4.1 is the last release that reads version 1:
  install it, run `sfm ws upgrade` on the workspace, then use the file with
  this release.
  ```

- **Version 0**, which no version of the format has used, and a version newer
  than the current one, whose layout it cannot know, as an unsupported
  version: `unsupported .camrig format version V (this build reads versions
  2 to 3)`.

A reader refuses such a file before it parses anything else, and a verifier
reports the refusal as the file's one error. A writer always writes the
current version. How the version changes, which older versions a reader keeps
reading, and how one stops being read are in
[format-versions.md](format-versions.md)
([Dropping a version](format-versions.md#dropping-a-version)).
[Version History](#version-history) at the end of this spec lists what each
version changed.

### Version 2 → Version 3

| Area | Version 2 | Version 3 |
|------|-----------|-----------|
| A camera's `model` in `cameras/metadata.json.zst` | The distortion-free equidistant fisheye model is named `EQUIDISTANT_FISHEYE` | The same model is named `SIMPLE_FISHEYE`, the name COLMAP 4.0 gave it |
| The `parameters` of an `EQUIRECTANGULAR` camera | `focal_length_x`, `focal_length_y`, `principal_point_x` and `principal_point_y`, which can describe a panorama of part of the sphere | Empty: the camera is the full 360° × 180° panorama of its image size, as COLMAP's model of that name is |
| The camera models | No `FISHEYE` | COLMAP's `FISHEYE`, `SIMPLE_FISHEYE` with a focal length for each axis |

A reader reads a version 2 file's `EQUIDISTANT_FISHEYE` camera as a
`SIMPLE_FISHEYE` one, with its image size and `parameters` as stored: the two
names stand for the same projection with the same parameters, `focal_length`,
`principal_point_x` and `principal_point_y`.

An `EQUIRECTANGULAR` camera of a version 2 file whose four values describe the
full sphere of its image size, which is `focal_length_x = width / (2π)`,
`focal_length_y = height / π`, `principal_point_x = width / 2` and
`principal_point_y = height / 2`, reads with an empty `parameters`: the same
camera. The values may differ from those by as much as moves a pixel of the image
by 0.01 px, which allows for rounding and is far below any difference that means
another panorama. One that covers part of the sphere, or more than it, has no
counterpart in version 3, so a reader refuses the file, naming the camera and
saying that partial panoramas are no longer supported. No command of a release
wrote one; a file holds one only if it was made through the Python or Rust API or
by hand.

A version 2 file's camera named `FISHEYE` reads as a camera of that model, as
stored. No command of a release wrote one; a file holds one only if it was made
through the Python or Rust API or by hand. The name has never stood for another
projection, so there is nothing to misread and the file is not refused.

Every other camera, and everything
else in the file, reads as stored. A read followed by a write rewrites the file
at version 3, with a new `content_xxh128`, since that hash covers the version and
the cameras; a verifier checks a version 2 file's hashes over the bytes it
stores, the old name and parameters included.

A version 3 file does not use the old name: a reader and a verifier refuse a
version 3 file whose camera `model` is `EQUIDISTANT_FISHEYE`, and a writer
refuses to write one, naming the camera and `SIMPLE_FISHEYE`. Nor does its
`EQUIRECTANGULAR` camera hold any parameter: the three refuse one that does,
naming the camera and the parameter.

The version changed because a version 2 reader does not know the name
`SIMPLE_FISHEYE`, and expects four values of an `EQUIRECTANGULAR` camera:
without a new version it would accept the file and then fail
on the camera, where now it refuses the file as newer than it reads. The model
`FISHEYE` is a name it does not know either. The three
changes share the version, since no release wrote version 3 between them and no
file under `test-data/` holds a camera of any of these models
([format-versions.md](format-versions.md#when-a-formats-version-changes)).

## Concepts

A **rig** is an ordered list of `sensor_count` **sensors**. A rig always has
at least one sensor.

Each sensor has:

- **Intrinsics** — a camera model, image dimensions, and parameters. Many
  sensors typically share intrinsics (all tiles of a spherical tile rig are
  identical; the two halves of an insv2 rig are identical), so intrinsics are
  stored once in a shared *camera pool* and each sensor references one by
  index.
- **Extrinsics** — the sensor's pose within the rig, `sensor_from_rig`: the
  rigid transform that takes a point from rig coordinates to that sensor's
  camera coordinates, `p_sensor = R · p_rig + t`. Sensor camera frames are
  canonical −Z-forward frames (see *Coordinate and quaternion conventions*).

The rig has its own coordinate frame, chosen by the producer. For a
co-centric rig the frame is conventionally placed with its origin at the
shared optical centre. Sensor `sensor_from_rig` poses are arbitrary —
**no sensor is required to sit at the identity pose**, and the rig frame
need not coincide with any sensor's frame.

**Sensor 0 is the primary sensor** — the canonical sensor of the rig, by
convention placed first in sensor order: the left camera of a stereo pair,
the front face of a cubemap, tile 0 of a spherical tile rig. It carries no
pose constraint; it is the sensor that becomes COLMAP's identity-posed
reference when exporting to the COLMAP rig format (see *Relationship to the
COLMAP rig format*). Sensor order is otherwise unconstrained — the per-sensor
tables are parallel, so a producer is free to choose whatever order makes
sensor 0 the canonical one.

Placing the whole rig in a world or reconstruction frame is out of scope for
this format — a consumer that needs that supplies the placement separately.
(Type-specific placement may be recorded in `rig_attributes`; a spherical
tile rig records its optical centre there, as
[`spherical_tiles` rigs](#spherical_tiles-rigs) requires.)

### Coordinate and quaternion conventions

- **Sensor frames follow the canonical `.sfmr` camera convention.** Each
  sensor's frame is right-handed with the sensor **looking down −Z**: the
  sensor's optical axis is its local **−Z**, and in the image plane **+X
  points right** and **+Y points up** — the opposite of COLMAP/OpenCV, where
  the camera looks down +Z with Y down. `sensor_from_rig` poses (and any
  pose derived from them) map into frames of this convention. See the
  "Coordinate System Conventions" section of
  [`sfmr-file-format.md`](sfmr-file-format.md) for the full statement;
  `.camrig` sensor poses and `.sfmr` rig sensor poses share it, so they are
  interchangeable without conversion.
- **Quaternions are WXYZ** — stored `[w, x, y, z]`, scalar first. This
  matches `.sfmr` and the COLMAP rig format. Quaternions are unit
  quaternions.
- **`sensor_from_rig`** is the rig→sensor transform. The sensor's optical
  centre expressed in rig coordinates is `-Rᵀt`. For a co-centric rig (every
  sensor shares one optical centre, e.g. a cubemap or a spherical tile rig)
  the rig frame origin is placed at that centre, so every translation is
  `[0,0,0]` and only the rotation varies per sensor.
- Camera-model parameter conventions (image-plane vs pixel coordinates,
  principal-point origin, distortion model) follow COLMAP, as documented for
  `.sfmr` cameras — only the camera-space axes differ.

## Specification

A `.camrig` file is an [archive-container](archive-container.md) file containing
exactly the following members. `{S}` denotes `sensor_count`.

```
metadata.json.zst
cameras/metadata.json.zst
sensors/image_file_patterns.json.zst
sensors/camera_indexes.{S}.uint32.zst
sensors/quaternions_wxyz.{S}.4.float64.zst
sensors/translations_xyz.{S}.3.float64.zst
content_hash.json.zst
```

### `metadata.json.zst`

JSON. Fields (consumers ignore unknown fields, for forward-compatible
extension):

* `version`: (integer) Format version, `3` (see
  [Format versions](#format-versions)).
* `name`: (string) A human-readable name for the rig, e.g. `"insv2_x5"`,
  `"cubemap"`, `"spherical_tiles_n1280"`. May be empty.
* `sensor_count`: (integer) Number of sensors, `S ≥ 1`.
* `camera_count`: (integer) Number of distinct cameras in the pool, `≥ 1`.
* `rig_type`: (string) A hint describing how the rig was generated. See
  *Rig type and attributes*. Use `"generic"` when nothing more specific
  applies.
* `rig_attributes`: (object) `rig_type`-specific key/value data. The generic
  sensor/camera tables fully describe the rig geometry without it, so a
  consumer that reads only those tables ignores it. A `rig_type` may define
  keys that a consumer of that type requires; `spherical_tiles` does (see
  [`spherical_tiles` rigs](#spherical_tiles-rigs)). May be `{}`.

### `cameras/metadata.json.zst`

A JSON **array** of exactly `camera_count` camera objects. Each object has the same shape as a `.sfmr` camera:

* `model`: (string) Camera model name: a COLMAP model such as `"PINHOLE"`,
  `"OPENCV_FISHEYE"`, `"SIMPLE_FISHEYE"`, `"FISHEYE"` or `"EQUIRECTANGULAR"`, or one of
  sfmtool's own models such as `"SFMTOOL_FISHEYE"`. A version 2 file names
  `"SIMPLE_FISHEYE"` differently
  ([Version 2 → Version 3](#version-2--version-3)).
* `width`: (integer) Image width in pixels.
* `height`: (integer) Image height in pixels.
* `parameters`: (object) Named model parameters as a string→number map. The
  key set is determined by `model` and follows the `.sfmr` naming convention
  (see [`sfmr-file-format.md`](sfmr-file-format.md)) —
  `focal_length_x`, `principal_point_x`, `radial_distortion_k1`, …. It is `{}`
  for `"EQUIRECTANGULAR"`, which `width` and `height` describe whole; a version 2
  file holds four values for it
  ([Version 2 → Version 3](#version-2--version-3)).

Unlike COLMAP's `rig_config.json`, intrinsics here carry `width`/`height`:
a `.camrig` file is self-contained and does not assume the source images are
available.

### `sensors/image_file_patterns.json.zst`

A JSON **array** of strings.

* If the array has `sensor_count` entries, entry `i` is sensor `i`'s image
  file pattern — the path pattern identifying that sensor's images in a
  workspace (see *How `.camrig` files fit into workspaces*). The format
  treats each entry as an opaque string and leaves pattern syntax to
  workspace tooling, with one exception: it checks each pattern's frame-field
  count — at most one in any pattern, and exactly one per pattern in a
  multi-sensor rig (see *Data ordering and constraints*).
* If the array is **empty** (`[]`), the rig is not backed by workspace
  images — it describes pure geometry, and sensors are referred to by index.
  This is the expected case for large generated rigs (a 100 000-tile
  spherical tile rig has no per-tile image files).

A non-empty array of the wrong length is invalid.

### `sensors/camera_indexes.{S}.uint32.zst`

A `uint32` array of length `S`. Entry `i` is the index in `[0, camera_count)`
of sensor `i`'s camera in the pool.

### `sensors/quaternions_wxyz.{S}.4.float64.zst`

A `float64` array of shape `(S, 4)`. Row `i` is the WXYZ unit quaternion of sensor `i`'s `sensor_from_rig` rotation.

### `sensors/translations_xyz.{S}.3.float64.zst`

A `float64` array of shape `(S, 3)`. Row `i` is the XYZ translation of sensor `i`'s `sensor_from_rig`.

### `content_hash.json.zst`

JSON. Fields:

* `metadata_xxh128`: digest of the uncompressed `metadata.json` bytes.
* `content_xxh128`: the whole-file digest. Every member is its own one-member
  section, and the sections contribute in this order:
  1. `metadata.json`
  2. `cameras/metadata.json`
  3. `sensors/image_file_patterns.json`
  4. `sensors/camera_indexes.{S}.uint32`
  5. `sensors/quaternions_wxyz.{S}.4.float64`
  6. `sensors/translations_xyz.{S}.3.float64`

See [archive-container.md](archive-container.md) for how those digests are taken
and combined, and for the hex encoding.

## Data ordering and constraints

- `version` is a version the reader reads (`2` or `3` — see
  [Format versions](#format-versions)).
- `sensor_count ≥ 1`, `camera_count ≥ 1`.
- `rig_attributes` is present and is a JSON object; `null` or any other JSON
  value is invalid.
- `sensor_count` equals the length of every per-sensor table
  (`camera_indexes`, `quaternions_wxyz`, `translations_xyz`, and
  `image_file_patterns` unless that one is empty); `camera_count` equals the
  `cameras` array length.
- Every entry of `camera_indexes` is in `[0, camera_count)`.
- Every camera's `width` and `height` are at least 1.
- Every camera's `model`, `parameters` and their values follow the rules a
  `.sfmr` camera follows
  ([sfmr-file-format.md § Cameras](sfmr-file-format.md#4-cameras-camerasmetadatajsonzst)):
  a model of that list, exactly its parameters, every value finite and every
  focal length greater than 0.
- In a version 3 file, no camera's `model` is `EQUIDISTANT_FISHEYE`, the
  version 2 name of `SIMPLE_FISHEYE`, and no `EQUIRECTANGULAR` camera's
  `parameters` has a key
  ([Version 2 → Version 3](#version-2--version-3)).
- Every component of every quaternion and translation is finite, and every
  quaternion is unit length: its Euclidean norm differs from 1 by at most
  `1e-6`.
- Every image pattern is a non-empty relative forward-slash path: no leading
  `/`, no `:` as its second byte (a drive prefix such as `C:`), no `..`
  component, and every `**` stands alone as a whole path segment.
- Every image pattern contains at most one frame field (`%d` or `%0Nd`), and
  no frame field with a width greater than 1 but no `0` flag (`%4d`) — see
  *How `.camrig` files fit into workspaces*.
- If `sensor_count > 1` and the rig is image-backed (non-empty
  `image_file_patterns`), every pattern contains exactly one frame field. A
  frame-field-less pattern is permitted only in a single-sensor rig.
- If `rig_type` is `spherical_tiles`, `rig_attributes` holds the four keys
  [`spherical_tiles` rigs](#spherical_tiles-rigs) requires, with the types it
  gives.

A reader must reject a file that violates any of these constraints, rather
than passing it through to a consumer — a file can be byte-intact (its
content hashes verify) yet structurally invalid.

- The pool should contain only *distinct* cameras; a writer is expected to
  deduplicate intrinsics so that, e.g., a 100 000-tile rig stores one camera.
  This is a recommendation, not a hard validity rule — duplicate pool entries
  are tolerated on read.

## Rig type and attributes

`rig_type` and `rig_attributes` let a producer record how a rig was built
without changing the generic representation. A consumer that does not
recognise a `rig_type` still reads the rig correctly from the sensor and
camera tables. Defined values so far:

| `rig_type` | Meaning | `rig_attributes` |
|---|---|---|
| `generic` | No specific structure asserted. | `{}` |
| `stereo_pair` | Two side-by-side sensors with near-parallel optical axes, in a stereo-vision configuration. | Suggested: `{ "baseline_m": <float> }` |
| `fisheye_360` | Two fisheye sensors facing opposite directions for full 360° coverage, such as the two lenses of an Insta360 X-series camera. | Suggested: `{ "baseline_m": <float> }` |
| `cubemap` | Six co-centric pinhole faces, such as the faces of a cube a 360° panorama is projected onto. | `{}` |
| `spherical_tiles` | Co-centric pinhole tiles discretising the sphere (see [spherical-tiles-rig.md](../core/spherical/spherical-tiles-rig.md)). | Required: `centre`, `measured_max_nn_angle`, `measured_max_coverage_angle`, `atlas_cols`. Informational: `half_fov_rad`, `patch_size` |

### `spherical_tiles` rigs

A `spherical_tiles` rig has `S ≥ 2` sensors, the tiles, and one camera, which
every tile uses: a square `PINHOLE` camera of `patch_size` × `patch_size`
pixels with equal focal lengths `f` and its principal point at the image
centre `(patch_size / 2, patch_size / 2)`, both to a relative tolerance of
10⁻⁶. Every translation is `[0, 0, 0]`,
so the rig is co-centric, and each tile's `sensor_from_rig` rotation gives
its look direction (the sensor's −Z axis in rig coordinates) and its tangent
basis (the sensor's +X and +Y axes). Each tile's half field of view is
`half_fov_rad = atan((patch_size / 2) / f)`.

The generic tables hold every tile's geometry. `rig_attributes` holds the
values that the tables do not, and a `spherical_tiles` rig carries these
four keys:

| Key | Type | Meaning |
|---|---|---|
| `centre` | array of 3 numbers | The rig's optical centre `[x, y, z]` in the world frame the rig is used in. It places the rig, as described in [Concepts](#concepts); the tile geometry does not depend on it. |
| `measured_max_nn_angle` | number, radians | The largest angle from a tile's look direction to the nearest other tile's look direction: the widest gap between neighbouring tiles. It describes the layout; nothing about the rig is derived from it. |
| `measured_max_coverage_angle` | number, radians | The largest angle from any direction on the sphere to the nearest tile look direction: the radius of the largest cell when the sphere is divided among the tiles by nearest look direction. |
| `atlas_cols` | integer, `1 ≤ atlas_cols ≤ 2³² − 1` | The number of columns of the atlas, the single image that holds every tile's `patch_size` × `patch_size` image side by side. Tile `i` (zero-based, in sensor order) occupies the slot in column `i mod atlas_cols` and row `⌊i / atlas_cols⌋`, counted from the atlas's top-left corner, so its top-left pixel is `((i mod atlas_cols) · patch_size, ⌊i / atlas_cols⌋ · patch_size)`. The atlas is `atlas_cols · patch_size` pixels wide and `⌈S / atlas_cols⌉ · patch_size` pixels tall; when `atlas_cols` does not divide `S`, the slots after the last tile hold no tile. |

The two angles are measured on the unit sphere between unit directions. Both
are finite, as every number in JSON is. A writer may estimate
`measured_max_coverage_angle` by sampling directions on the sphere, so the
stored value may fall short of the exact maximum by a small amount.

**A `spherical_tiles` file that lacks one of the four keys, or holds one of
the wrong type, is invalid**, and a reader refuses it, as it refuses a file
that breaks any rule of
[Data ordering and constraints](#data-ordering-and-constraints). The rig
shape the first paragraph describes is checked by the reader that rebuilds the
tile rig rather than by every `.camrig` reader; that reader refuses a rig that
breaks it.

`rig_attributes` may also hold `half_fov_rad` and `patch_size`. They are
copies of values the shared camera already gives, and a reader takes those
values from the camera, not from these keys. A reader ignores any other key.
The values a writer used to construct the layout, such as its random seed,
are not stored: the tile directions are stored, so a reader does not repeat
the construction.

## How `.camrig` files fit into workspaces

A `.camrig` file may be placed anywhere in a workspace. The directory that
contains it is the rig's **root directory**, and every image the rig refers
to lives in that directory or one of its subdirectories. A rig is therefore
self-locating: put the `.camrig` file at the top of the image subtree it
describes and nothing else needs to point at it. Several `.camrig` files can
coexist in one workspace, each scoped to its own subtree.

A sensor that is backed by image files carries an **image pattern** — a
path, relative to the root directory, that identifies its images:

```
left/image_%04d.jpg
right/image_%04d.jpg
```

or, for a single-camera rig dropped alongside a directory of images:

```
*.jpg
```

The pattern is the sensor's entry in `sensors/image_file_patterns.json.zst`.
It is a forward-slash relative path (no leading `/`, no `..`) that may
descend into subdirectories. A pattern is built from literal text plus two
kinds of special token: **glob wildcards**, which broaden which files match,
and an optional **frame field**, which assigns frame indices.

**Glob wildcards** match path text but capture nothing. A pattern may
contain any number of them:

- `*` — matches zero or more characters within a single path segment; it
  does **not** match `/`.
- `**` — matches zero or more whole path segments, separators included
  (`a/**/b.jpg`, `**/img.png`). It must occupy a full path segment.

`*` and `**` are always wildcards — there is no escape for a literal `*`.

The **frame field** is optional and may appear **at most once**:

- `%0Nd` — an integer zero-padded to `N` digits.
- `%d` — an integer without padding.

A frame field matches a number exactly when the text equals that number
written as printf writes it with the field. printf writes the number's digits
with no leading zero (`0` itself is one digit), then, when that is shorter
than `N`, pads it on the left with zeros to `N` digits; a number of `N` or
more digits is written whole. So:

- `%04d` matches `0007`, `0000`, `9999` and `12345`, and not `007`, `7` or
  `00007`. A sequence numbered `0001` to `9999` and then `10000` on, as a
  video frame extractor writes it with `%04d`, is all matched by `%04d`.
- `%d` matches `7`, `0` and `120`, and not `07` or `00`.

A frame field is written `%`, an optional `0` flag, an optional decimal
width, then `d`. `%0d`, `%01d` and `%1d` write what `%d` writes, and match
what it matches. A width greater than 1 without the `0` flag, such as `%4d`,
pads with spaces, and a pattern holding one is invalid: the error names the
pattern and the field, and says to use `%04d` or `%d`. Outside a frame
field, `%%` is a literal `%`.

The pattern does two things:

1. **Membership.** The images whose paths match the pattern — glob wildcards
   and frame field included — are exactly that sensor's images. Patterns for
   different sensors must not match the same file. Which files of the root
   directory are images at all is the workspace's rule and not the pattern's:
   a workspace also holds files that are named like images and are not ones,
   such as reduced copies of its photographs, and directories whose images a
   wildcard does not reach
   ([workspace.md § Directories a search leaves out](../workspace/workspace.md#directories-a-search-leaves-out)).
2. **Frame grouping.** Images from different sensors captured at the same
   instant make up one rig **frame**; their relative pose is fixed by the
   rig. Each image's **frame index** is what assigns it to a frame:
   - If the pattern has a frame field, the integer it captures is the frame
     index: the value of the number it matched, so `0007` captures 7. Glob
     wildcards capture nothing and never contribute to it.
   - If the pattern has no frame field, the sensor's matched files are
     sorted by relative path and assigned frame indices `0, 1, 2, …` by
     position. A pattern with neither a frame field nor a wildcard matches a
     single file — a single-frame sensor — as the degenerate case of this
     rule.

A frame-field-less pattern is only valid in a **single-sensor** rig. With
more than one sensor, frames are paired across sensors by frame index, so
every pattern must carry a frame field; a rig with `sensor_count > 1` whose
patterns omit the frame field is invalid.

This is the `.camrig` equivalent of COLMAP's frame grouping by stripped
`image_prefix` (see *Relationship to the COLMAP rig format*), stated as an
explicit pattern rather than inferred from a prefix.

A rig whose sensors are not backed by workspace images — a spherical tile
rig, for instance — has an empty `sensors/image_file_patterns.json.zst`,
defines no patterns, and describes pure geometry.

## Relationship to the COLMAP rig format

The [**COLMAP rig-configurator format**](https://colmap.github.io/rigs.html)
is a JSON array of rigs, each a list of camera entries with `image_prefix`,
`ref_sensor`, `cam_from_rig_rotation`,
`cam_from_rig_translation`, `camera_model_name`, `camera_params`. sfmtool
describes a workspace's rigs only by `.camrig` files and reads a COLMAP rig
file only to convert one of its rigs to a `.camrig` (`sfm camrig cp`).

Structural differences:

- A COLMAP rig file holds **one or more** rigs; a `.camrig` file holds
  exactly one. A multi-rig COLMAP file maps to multiple `.camrig` files.
- A COLMAP entry stores intrinsics positionally (`camera_params` in COLMAP's
  parameter order); `.camrig` stores them as a named `parameters` map. The
  positional↔named mapping is the one already used for `.sfmr` cameras.
- A COLMAP rig file has no image dimensions; `.camrig` cameras carry
  `width`/`height`. `.camrig` → COLMAP drops them; COLMAP → `.camrig`
  supplies them from the images.

Field correspondences:

- Both store a rig→sensor transform with WXYZ quaternions, but in
  **different camera-frame conventions**: COLMAP poses map into
  +Z-forward / Y-down camera frames, `.camrig` poses into canonical
  −Z-forward / +Y-up frames (see *Coordinate and quaternion conventions*).
  Conversion conjugates each pose with the camera-frame flip
  `S = diag(1, −1, −1)`: `R_colmap = S · R · S`, `t_colmap = S · t`
  (`S` is involutive, so the reverse direction is the same formula).
- COLMAP defines its rig frame by the reference sensor, whose `cam_from_rig`
  is the identity; `.camrig` does not constrain any pose. `.camrig` → COLMAP
  therefore does two things: **rebase** so sensor 0 (the primary sensor) is
  the reference, and **S-conjugate** each sensor's canonical camera frame to
  COLMAP's. Rebasing is the sensor-0→sensor-i relative transform (the rig
  frame cancels), `sensor_from_rig[i] · sensor_from_rig[0]⁻¹`; S-conjugation
  re-expresses that transform's two endpoint camera frames in COLMAP
  convention. Composed:

  ```
  cam_from_rig[i] = S · sensor_from_rig[i] · sensor_from_rig[0]⁻¹ · S
  ```

  The order of the two operations does not matter: `X ↦ S · X · S` is an
  automorphism (`S · S = I`), so conjugating each pose first
  (`S · sensor_from_rig[k] · S`) and then rebasing yields the same result —
  the inner `S · S` on the reference term cancels, leaving exactly the
  expression above. COLMAP → `.camrig` inverts it: S-conjugate the COLMAP
  poses back (`sensor_from_rig[i] = S · cam_from_rig[i] · S`); no rebasing is
  needed, since `.camrig` does not require sensor 0 at identity.
- A COLMAP sensor's `image_prefix` corresponds to a `.camrig` sensor image
  file pattern.

## Using CLI tools to inspect a `.camrig` file

```bash
$ unzip spherical_tiles_n1280.camrig
Archive:  spherical_tiles_n1280.camrig
 extracting: metadata.json.zst
 extracting: cameras/metadata.json.zst
 extracting: sensors/image_file_patterns.json.zst
 extracting: sensors/camera_indexes.1280.uint32.zst
 extracting: sensors/quaternions_wxyz.1280.4.float64.zst
 extracting: sensors/translations_xyz.1280.3.float64.zst
 extracting: content_hash.json.zst

$ zstd -d --rm *.zst cameras/*.zst sensors/*.zst

$ jq . metadata.json
{
  "version": 3,
  "name": "spherical_tiles_n1280",
  "sensor_count": 1280,
  "camera_count": 1,
  "rig_type": "spherical_tiles",
  "rig_attributes": {
    "atlas_cols": 36,
    "centre": [0.0, 0.0, 0.0],
    "half_fov_rad": 0.0654,
    "measured_max_coverage_angle": 0.0569,
    "measured_max_nn_angle": 0.1138,
    "patch_size": 21
  }
}

$ jq . cameras/metadata.json
[
  {
    "model": "PINHOLE",
    "width": 21,
    "height": 21,
    "parameters": {
      "focal_length_x": 160.2,
      "focal_length_y": 160.2,
      "principal_point_x": 10.5,
      "principal_point_y": 10.5
    }
  }
]
```

## Implementations

The code that reads, writes and verifies `.camrig` files is:

- Rust: `read_camrig`, `read_camrig_metadata`, `write_camrig` and
  `verify_camrig` in
  [`sfmtool-camrig-format`](../../crates/sfmtool-camrig-format/src/lib.rs),
  whose `CamRigData::validate` checks
  [Data ordering and constraints](#data-ordering-and-constraints) on read,
  write and verify. `read_camrig_metadata` reads only `metadata.json` and
  `content_hash.json`, and checks the rules that concern `metadata.json`
  alone through `CamRigMetadata::validate`: the version, the two counts at
  least 1, `rig_attributes` an object and a `spherical_tiles` rig's four keys.
  The crate reads the four required keys of a `spherical_tiles` rig through
  `SphericalTilesAttributes::from_rig_attributes`, and holds every other key
  of `rig_attributes` as an opaque JSON value.
- Python: the same four functions in `sfmtool.fileio`
  ([bindings](../../crates/sfmtool-py/src/fileio/camrig.rs)).

The format crate holds the current version as `CAMRIG_FORMAT_VERSION`, the
first version whose cameras follow COLMAP's `SIMPLE_FISHEYE` and
`EQUIRECTANGULAR` as `COLMAP_CAMERA_MODELS_FORMAT_VERSION`,
the oldest version read as `CAMRIG_OLDEST_READ_VERSION` and the release the
version 1 refusal names as `CAMRIG_LAST_RELEASE_READING_OLDER_VERSIONS`
([`types.rs`](../../crates/sfmtool-camrig-format/src/types.rs)). `read_camrig`
converts a version 2 file's cameras; `CamRigData::validate` refuses the old
name, the old parameters and any other camera that breaks the rules of [Data
ordering and constraints](#data-ordering-and-constraints), on write and on
verify too, by the check the `.sfmr` crate also makes
([archive-io-crate.md § Camera models](archive-io-crate.md#camera-models-and-their-parameters)). Both
readers return the version 1 refusal as
`CamRigError::VersionNoLongerRead`, and the refusal of version 0 or a newer
version as `CamRigError::InvalidFormat`, in the `CamRigError::InFile` that
names the file, with the message
`unsupported .camrig format version V (this build reads versions 2 to 3)`;
the Python bindings raise either as `OSError`, as
`SphericalTileRig.read_camrig` does. For either, `verify_camrig` returns
`false` with the refusal's text as its one message, and checks nothing else.

Every error of a reader and of `verify_camrig` names the file once. A failed
filesystem call is `CamRigError::IoPath`, and any other error but
`VersionNoLongerRead`, such as a missing entry or a broken rule, is the
`source` of a `CamRigError::InFile` with the path
([archive-io-crate.md § Naming the file in an error](archive-io-crate.md#naming-the-file-in-an-error)).
`SphericalTileRig::read_camrig` also names a file that reads but is no
spherical tile rig.

A `spherical_tiles` rig is converted to and from `SphericalTileRig` in
`sfmtool-core` by `SphericalTileRig::to_camrig` and
`SphericalTileRig::from_camrig`
([source](../../crates/sfmtool-core/src/spherical/tile_rig/camrig.rs)), with
`write_camrig` and `read_camrig` methods beside them that Python sees on
`sfmtool.spherical.SphericalTileRig`. `from_camrig` is the reader that
rebuilds the tile rig: it checks the rig shape, takes the four required keys
from `SphericalTilesAttributes`, and hands them to
`SphericalTileRig::from_parts`. It thereby skips
`evenly_distributed_sphere_points`, the repulsion relaxation that places the
tile directions when a rig is built
([spherical-tiles-rig.md § Tile layout](../core/spherical/spherical-tiles-rig.md#tile-layout)).
`SphericalTileRig::new` estimates `measured_max_coverage_angle` from 50 000
uniformly random probe directions (`COVERAGE_PROBE_N`) and sets the tile
half field of view to that angle times its `overlap_factor`, a construction
input the file does not store; `resample_atlas` uses the angle as the radius
inside which a direction is taken from a single tile. `measured_max_nn_angle`
is exposed by `measured_max_nn_angle()` and used by no algorithm.

### Files with a refused sensor pose

A file in which a sensor's quaternion is not of unit length, or its quaternion
or translation holds NaN or an infinite number, breaks a rule of [Data ordering
and constraints](#data-ordering-and-constraints) and is refused
([format-versions.md § Refusing a file that breaks a
rule](format-versions.md#refusing-a-file-that-breaks-a-rule)). `sfm camrig cp`
of sfmtool 0.4 and 0.4.1 could write one from two kinds of source:

- **A `rig_config.json`** whose `cam_from_rig_rotation` holds NaN, an infinite
  number or numbers so small that the length computed from them is 0, or whose
  `cam_from_rig_translation` holds NaN or an infinite number. Correct the pose
  in `rig_config.json` and convert the rig again.
- **A `.camrig` or `.sfmr` file** that held such a pose, which the command
  copied. Make the source file again, then copy the rig again.

### Files with a refused camera

A file with a camera whose model is unknown, whose parameters are not exactly
its model's, or that holds a value its model cannot use breaks a rule of [Data
ordering and constraints](#data-ordering-and-constraints) and is refused
([format-versions.md § Refusing a file that breaks a
rule](format-versions.md#refusing-a-file-that-breaks-a-rule)). These commands
of sfmtool 0.4 and 0.4.1 could write one:

- **`sfm camrig create`**, given a focal length that is zero or negative in
  `--params` or a `--focal-length` option. Run it again with the focal length
  that was meant.
- **`sfm camrig cp`**, from a `rig_config.json` whose `camera_params` hold such
  a focal length, or from a `.camrig` or `.sfmr` file that held a refused
  camera, which the command copied. Correct `rig_config.json`, or make the
  source file again, then copy the rig again.

## Version History

One line per version, newest first. sfmtool 0.4.1 is the last release that
reads version 1; a reader reads versions 2 and 3
([Format versions](#format-versions)).

- **Version 3**: the current version. The camera model `EQUIDISTANT_FISHEYE` is
  named `SIMPLE_FISHEYE`, with the same parameters and the same projection. A
  version 2 file's camera of the old name reads under the new one. An
  `EQUIRECTANGULAR` camera has no parameters and is always the full panorama of
  its image size; a version 2 one reads so when its four values describe that,
  and is refused when they describe part of the sphere. Adds the camera model
  `FISHEYE`.
- **Version 2**: The stored `sensor_from_rig` poses are
  in the canonical camera convention, sensors looking down −Z with +Y up, as
  in `.sfmr`. No member was added, removed or renamed.
- **Version 1**: the stored `sensor_from_rig` poses are in the COLMAP camera
  convention, sensors looking down +Z with Y down. Written only by development
  builds between sfmtool 0.2 and 0.3, never by a release.
