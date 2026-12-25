# COLMAP Interop Crate

The `sfmtool-colmap` crate reads and writes the two file formats of
[COLMAP](https://colmap.github.io/), the Structure-from-Motion program that
sfmtool's solvers run on: the binary reconstruction model (`cameras.bin`,
`images.bin`, `points3D.bin`, `rigs.bin`, `frames.bin` in one directory) and the
SQLite database that holds cameras, images, features, matches and two-view
geometries before a solve. It exists so that sfmtool can hand its data to COLMAP
and take COLMAP's results back without depending on COLMAP's own I/O code. The
crate translates between COLMAP's IDs and sfmtool's 0-based indexes and between
COLMAP's positional camera parameters and sfmtool's named ones. It does **not**
convert poses or points between COLMAP's camera convention and sfmtool's
canonical one, with the single exception of two-view relative poses exchanged
through a `.matches` structure (see [Coordinate conventions](#coordinate-conventions)).

Unlike the other specs in this directory, this one does not define a format.
COLMAP defines both formats; this spec describes how the crate maps them onto
sfmtool's data.

## Rust API

The crate has two public modules, and each re-exports its items at the module
root.

[`colmap_io`](../../crates/sfmtool-colmap/src/colmap_io/mod.rs), the binary
model:

| Item | What it does |
|------|--------------|
| `read_colmap_binary(dir) -> ColmapReconstruction` | Reads the three required files, plus `rigs.bin` and `frames.bin` when present. |
| `write_colmap_binary(dir, &ColmapWriteData)` | Writes all five files, creating `dir` if needed. |
| `write_rigs_bin`, `write_frames_bin` | Write one of the two rig files on its own. |
| `colmap_model_id`, `camera_params_to_array`, `colmap_camera_model_names`, `colmap_unsupported_camera_model_names` | Camera-model translation, shared with the database writer. |
| `ColmapRig`, `ColmapFrame`, `ColmapSensor`, `ColmapRigSensor`, `ColmapDataId`, `ColmapSensorType`, `Keypoint2D` | The records the reader returns and the writer takes. |
| `ColmapIoError` | Every failure: I/O, unsupported model, unknown model ID or name, truncated file, inconsistent data. |

[`colmap_db`](../../crates/sfmtool-colmap/src/colmap_db/mod.rs), the SQLite
database:

| Item | What it does |
|------|--------------|
| `write_colmap_db(path, &ColmapDbWriteData) -> Vec<i64>` | Creates a database with cameras, images, keypoints, descriptors, and optionally pose priors, two-view geometries, rigs and frames. Returns the database image ID of each input image. |
| `write_colmap_db_features(path, &ColmapDbFeatureData) -> ImageIdMap` | The same without two-view geometries, returning the index-to-ID map that `write_colmap_db_matches` needs. |
| `write_colmap_db_matches(path, &MatchesData, &ImageIdMap)` | Adds the `matches` and `two_view_geometries` tables to a database made by `write_colmap_db_features`. |
| `read_colmap_db_matches(path, include_tvg) -> MatchesData` | Reads the `matches` table, and the `two_view_geometries` table when asked, into a `.matches` structure, with each image's dimensions those of its camera in the `cameras` table; an image whose camera the table does not hold is an error. |
| `PosePrior`, `TwoViewGeometry`, `TwoViewGeometryConfig`, `DbRig`, `DbRigSensor`, `DbSensor`, `DbSensorType`, `DbFrame`, `DbFrameDataId` | The rows these functions write. |
| `ColmapDbError` | Every failure: SQLite, I/O, unknown camera model, invalid pair ID, inconsistent data (including a missing camera parameter). |

The input structs (`ColmapWriteData`, `ColmapDbWriteData`,
`ColmapDbFeatureData`) borrow parallel slices rather than taking a
reconstruction type, which keeps the crate independent of `sfmtool-core`: it
depends only on the `.sfmr` and `.matches` format crates.

### Callers

The only caller in the workspace is the Python binding layer,
[`sfmtool-py/src/fileio/colmap_binary.rs`](../../crates/sfmtool-py/src/fileio/colmap_binary.rs)
and [`sfmtool-py/src/fileio/colmap_db.rs`](../../crates/sfmtool-py/src/fileio/colmap_db.rs),
which expose `read_colmap_binary`, `write_colmap_binary`, `write_colmap_db` and
`read_colmap_db_matches` on `sfmtool.fileio`. From Python these back
[`sfm from-colmap-bin`](../cli/colmap-interop/from-colmap-bin-command.md),
[`sfm to-colmap-bin`](../cli/colmap-interop/to-colmap-bin-command.md),
[`sfm to-colmap-db`](../cli/colmap-interop/to-colmap-db-command.md) and
[`sfm to-nerfstudio`](../cli/colmap-interop/to-nerfstudio-command.md), the
incremental solve (which reads COLMAP's binary output), `sfm match` (which reads
COLMAP's matches back out of the database), and the bundle-adjust and densify
steps (which write a binary model for COLMAP to work on).
`write_colmap_db_features` and `write_colmap_db_matches` are not bound to
Python and are called only from the crate's tests.

## IDs and ordering

COLMAP numbers cameras, images and 3D points with IDs that start at 1 and need
not be contiguous. sfmtool uses 0-based indexes into arrays.

- **Reading a binary model.** Cameras are indexed in file order. Images are
  put in the [image name order](archive-io-crate.md#image-name-order) and
  indexed in that order, whatever their COLMAP IDs, so frames whose numbers
  outgrow their zero padding (`frame_9999.jpg`, `frame_10000.jpg`) keep their
  sequence. 3D points are indexed in file order, and each keypoint's point
  reference and each track entry are remapped to those indexes. A track entry
  that names an image not in `images.bin` is dropped. Rig sensor IDs and frame data IDs are remapped to
  camera and image indexes the same way.
- **Writing a binary model.** Camera, image and point IDs are the index plus 1;
  feature indexes inside a track stay 0-based, as COLMAP stores them. Rigs and
  frames passed in are written as given, so their sensor and data IDs must
  already be COLMAP camera and image IDs (the Python binding adds 1); the
  implicit rigs and frames the writer creates itself use the camera and image
  IDs above.
- **The database.** Camera and image IDs are assigned by SQLite in input order
  (so they are also index plus 1 in a fresh database). An image pair is stored
  under COLMAP's pair ID, `(2³¹ − 1) · smaller_id + larger_id`; the writer
  refuses image IDs that are not positive or are not below `2³¹ − 1`. The reader
  puts images in the image name order whatever their IDs, decodes each pair ID,
  and returns pairs sorted by `(index_i, index_j)` with `index_i < index_j`,
  swapping the two feature columns when it has to swap the images.

## Camera models

The crate translates the COLMAP models with IDs 0–6, 8–11, 14, 15 and 17
(`SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, `OPENCV`,
`OPENCV_FISHEYE`, `FULL_OPENCV`, `SIMPLE_RADIAL_FISHEYE`, `RADIAL_FISHEYE`,
`THIN_PRISM_FISHEYE`, `RAD_TAN_THIN_PRISM_FISHEYE`, `SIMPLE_FISHEYE`,
`FISHEYE`, `EQUIRECTANGULAR`), mapping
each positional parameter list to the named parameters of an `SfmrCamera`. A
camera crosses in both directions under its own model name with its parameters
unchanged, but for `EQUIRECTANGULAR`, below. COLMAP 4.2.1 has four models that the
crate does not translate: `FOV` (ID 7); from COLMAP 4.0, `SIMPLE_DIVISION` (12)
and `DIVISION` (13); and from COLMAP 4.1, `EUCM` (16).

Reading a binary model refuses any other camera, with an error that names the
camera by its COLMAP ID:

- One of those four models is `UnsupportedModel`, whose message gives the
  model's name and ID and lists the models that are read.
- An ID COLMAP 4.2.1 does not define is `UnknownModelId`, whose message gives the
  ID.

It also refuses, naming the camera by its COLMAP ID and the parameter, a camera
of a model it reads whose focal length is not positive or that has a parameter
that is NaN or infinite, since no `.sfmr` file can hold it
([sfmr-file-format.md § Cameras](sfmr-file-format.md#4-cameras-camerasmetadatajsonzst)).
Reading a database's matches reads no camera parameters, so it checks none.

In Python, `pycolmap_camera_to_intrinsics`
([`cameras.py`](../../src/sfmtool/camera/cameras.py)) refuses a pycolmap camera
of one of the four with the same message, without the model ID. It refuses a
model in neither list, such as one a later COLMAP adds, as an unknown COLMAP
camera model. The names are
`sfmtool.fileio.COLMAP_CAMERA_MODEL_NAMES`, the models that are read, and
`COLMAP_UNSUPPORTED_CAMERA_MODEL_NAMES`, the four.

**`EQUIRECTANGULAR`** is a panorama of the full 360° × 180° sphere in both.
COLMAP gives it two parameters, `w` and `h`, the size in pixels the sphere is
spread over. sfmtool's camera has no parameters, since the image size, which
every camera holds, is that size ([sfmr-file-format.md §
Cameras](sfmr-file-format.md#4-cameras-camerasmetadatajsonzst)). So:

- On write, `w` and `h` are the camera's image width and height.
- On read, `w` and `h` must be the image width and height to within 0.01 px, and
  the camera reads with no parameters. The tolerance is there because COLMAP
  multiplies the two by a scale factor when it resizes a camera, which can leave
  them a rounding error away from the whole numbers it stores as the size.
- COLMAP does not require the two to be equal: it accepts a camera whose `w` and
  `h` differ from its image size, and projects onto `w × h` whatever the size
  says. sfmtool has no camera for that, so it is refused on read with an error
  that names the camera and gives both sizes. Set the camera's `width` and
  `height`, or its parameters, in COLMAP so that they agree.

pycolmap solves and bundle-adjusts such cameras, and changes neither value, since
COLMAP counts them as metadata, not as a focal length, principal point or extra
parameter.
So the model is accepted wherever a COLMAP camera model is chosen to solve or
match with: `--camera-model`, `camera_config.json` and `sfm camrig create`.

COLMAP before 4.1 does not have `EQUIRECTANGULAR`, and cannot read a binary model
or a database that holds such a camera. sfmtool requires pycolmap 4.1.1 or later.

**COLMAP before 4.0 has neither `SIMPLE_FISHEYE` nor `FISHEYE`**, and cannot
read a binary model or a database that holds a camera of either. For such a
COLMAP, switch a `SIMPLE_FISHEYE` camera to `SIMPLE_RADIAL_FISHEYE` before the
export: with `radial_distortion_k1 = 0`, which is what the switch gives, it is
the same projection. For a reconstruction,
`sfm xform in.sfmr out.sfmr --camera-model SIMPLE_RADIAL_FISHEYE`
([xform-command.md](../cli/reconstruction/xform/xform-command.md)) does it, and
for a database made from a `.matches` file,
`sfm to-colmap-db --camera-model SIMPLE_RADIAL_FISHEYE`
([to-colmap-db-command.md](../cli/colmap-interop/to-colmap-db-command.md)).
A `SIMPLE_RADIAL_FISHEYE` camera whose `k1` is 0 reads back as
`SIMPLE_RADIAL_FISHEYE`. Switch a `FISHEYE` camera to `OPENCV_FISHEYE` in the
same way: it has the two focal lengths too, and with its four coefficients 0 it
is the same projection.

A model name that is not in the table is refused on write with
`UnknownModelName`: [`SFMTOOL_PINHOLE` and
`SFMTOOL_FISHEYE`](sfmtool-camera-models.md), whose spline no COLMAP model holds.

## Coordinate conventions

COLMAP cameras look down +Z with +Y down; a `.sfmr` file stores the canonical
convention defined in
[sfmr-file-format.md § Coordinate System Conventions](sfmr-file-format.md#coordinate-system-conventions),
which requires that conversion happen at the I/O boundary.

The binary reader and writer and `write_colmap_db` copy poses, rig sensor poses
and point positions verbatim, in COLMAP's convention. The conversion is done by
their Python callers, in
[`src/sfmtool/colmap/io.py`](../../src/sfmtool/colmap/io.py) and
[`src/sfmtool/colmap/db_export.py`](../../src/sfmtool/colmap/db_export.py), via
the helpers in [`src/sfmtool/colmap/convention.py`](../../src/sfmtool/colmap/convention.py).
They own it because the same binary files are used for more than one purpose:
an external import or export applies both the camera-frame flip and the world
rotation, while a pipeline step that writes a model for COLMAP and reads the
result back within one operation applies only the camera-frame flip.
`sfm to-nerfstudio` also applies only the camera-frame flip to the COLMAP model
it writes, so that the model shares the world frame of its `transforms.json`.

The exception is the `.matches` path. A `MatchesData` structure always holds
canonical relative poses, so `write_colmap_db_matches` and
`read_colmap_db_matches` conjugate each two-view relative pose by
`S = diag(1, −1, −1)` on the way out and on the way in. Fundamental, essential
and homography matrices relate pixels, which do not change between conventions,
and cross unchanged. Keypoint coordinates are also copied unchanged.

## What each direction stores and drops

- **Binary write** checks that every camera's model can be written as a COLMAP
  model (see [Camera models](#camera-models)) and that the camera holds the
  parameters it is written with, that the per-image, per-point and per-observation
  slices have matching lengths, that every camera index and track image index
  is in range, that every track point index is less than the number of points,
  and that every track feature index is less than its image's keypoint count,
  and refuses the call otherwise, before creating the directory or writing
  any file. Each observation is
  written twice, in its point's track in `points3D.bin` and as its keypoint's
  point ID in `images.bin`, so these checks keep the two files in agreement.
  When the caller passes neither rigs nor frames, it writes the implicit rigs
  and frames that the `.sfmr` format defines (one single-sensor rig per
  camera, one frame per image, see
  [sfmr-file-format.md § Implicit Rig and Frame Values](sfmr-file-format.md#implicit-rig-and-frame-values)),
  so `rigs.bin` and `frames.bin` are always present.
- **Binary read** keeps camera sensors only: IMU sensors are dropped from rigs
  and from frame data. `rigs` and `frames` are `None` when their file is absent.
- **Database write** first checks that the per-image slices (camera indexes,
  poses, keypoints, descriptors and pose priors) each hold one entry per
  image, and that every camera index, two-view-geometry image index, frame
  rig index and frame image index is in range, and refuses the call otherwise,
  leaving any existing file as it was. It then replaces any existing file.
  Keypoints are stored as two `f32` columns (x, y); descriptors must have
  `keypoints × descriptor_dim` bytes per image or the call is refused.
  `prior_focal_length` is always 0. COLMAP's `images` table has no pose
  columns, so the per-image poses in `ColmapDbWriteData` are not stored.
  Frames are written only when rigs are. `write_colmap_db_matches` refuses a
  `MatchesData` without an image-pairs section (a cluster-only `.matches`
  must be expanded to pairs first), and stores an all-zero F, E or H matrix,
  an identity rotation and a zero translation as SQL `NULL`.
- **Database read** takes only the image size from a camera, so it reads the
  matches of a database whose cameras have any model. It skips pairs with no
  match rows and pairs that name an image missing from the `images` table, and
  refuses a match blob whose length does not equal `rows × 8` bytes. COLMAP does
  not store descriptor distances, SIFT hashes or workspace metadata, so the
  returned `MatchesData` holds zero distances, zero hashes and placeholder
  metadata (mostly empty strings; `matching_method` is `"unknown"` and `matching_tool` is
  `"colmap"`); the caller fills these in from the `.sift` files before writing
  a `.matches` file.
