# SfM Reconstruction File Format Specification

## Overview

The `.sfmr` file format provides a portable, self-contained format for storing Structure from Motion (SfM) reconstructions. It is tool agnostic — any SfM solver (COLMAP, GLOMAP, OpenMVG, …) can produce one — and it holds a whole reconstruction, from camera intrinsics and poses through the 3D points to the observations that link them, in a single file.

## Design Principles

A `.sfmr` file is an [archive-container](archive-container.md) file, like `.sift`,
`.matches` and `.camrig`: a ZIP archive of individually zstd-compressed entries,
compact JSON for metadata, little-endian columnar binary for the tables — one
entry per field, its shape and data type in its name — and XXH128 hashes over the
uncompressed bytes for integrity and identity. That spec covers the container:
the entry layout, the naming convention, and how a section digest and the
whole-file digest are composed. Everything below is what `.sfmr` puts in it.

This format largely adopts the semantics of the [COLMAP Output Format](https://colmap.github.io/format.html)
as the basis for a reconstruction. It uses indexes that are always a
contiguous range from 0 to N-1, different from the potentially non-contiguous IDs in a 
COLMAP binary file starting from 1. One deliberate divergence is the coordinate
system: `.sfmr` data is stored in the canonical right-handed, Z-up world /
−Z-forward camera convention described below, **not** in COLMAP's
+Z-forward, Y-down convention.

## Format versions

`metadata.version` records the format version. The current version, which a
conforming writer writes, is `23`, and the oldest version a reader reads is
`16`: every entry and key below is that of version 23, with entries added in
version 17 tagged `(Optional, version 17+)`, those added in version 18
tagged `(Optional, version 18+)`, the section added in version 19 tagged
`(version 19+)`, the entries and keys added to it in version 20 tagged
`(version 20+)`, the entries and keys added to it in version 21 tagged
`(version 21+)`, the optional entries added in version 21 tagged
`(Optional, version 21+)` and the entry added in version 23 tagged
`(version 23+, with the patch frame)`. The distances, which version 17 added, have other
names in versions 17 to 21, given in
[Version 21 → Version 22](#version-21--version-22). A reader refuses a file of any other version:

- **Versions 1 to 15**, which releases before sfmtool 0.4 wrote, with a
  message that names the file, its version, the oldest version read and the
  last release that reads it, so the user can upgrade the workspace with that
  release:

  ```
  <path> is a version 12 .sfmr file, and this sfmtool reads .sfmr files of
  version 16 or later. sfmtool 0.4.1 is the last release that reads version 12:
  install it, run `sfm ws upgrade` on the workspace, then use the file with
  this release.
  ```

  Every reader refuses it with this message, and a verifier reports it as
  the file's one error. The version is checked before any entry whose layout
  depends on it is parsed, so a file of an older version is refused for its
  version rather than for a key or entry it lacks.
- **Version 0**, which no version of the format has used, and a version newer
  than the current one, whose layout it cannot know, as an unsupported
  version: `unsupported .sfmr format version V (this build reads versions 16
  to 23)`.

A writer always writes the current version, whatever optional columns a
file carries.
How the version changes, which older versions a reader keeps reading, and how
one stops being read are in [format-versions.md](format-versions.md)
([Dropping a version](format-versions.md#dropping-a-version)).
[Version History](#version-history) at the end of this spec lists what each
version changed.

### Version 16 → Version 17

| Area | Version 16 | Version 17 |
|------|------------|------------|
| `measurements/` section | Not defined | Optional section with one subdirectory per kind of measurement; the one kind is physical distance measurements, under `measurements/distance/` (`distances`, `endpoints_xy`, `image_indexes`, `labels.json`, `metadata.json`, `units`) |
| `metadata.json.zst` | No `distance_measurement_count` key | Optional `distance_measurement_count` (`u32`, `>= 1`), present iff `measurements/distance/` is present |
| `content_hash.json.zst` | No `measurements_xxh128` key | Optional `measurements_xxh128`, present iff `measurements/` is present and folded into `content_xxh128` after `tracks_xxh128` |
| `tracks/keypoints_xy` | Optional in a `sift_files` file, flagged by `has_keypoints_xy` | Required in a `sift_files` file, as in an `embedded_patches` one, with `has_keypoints_xy` `true` |

A version 16 file has no `measurements/` section and reads with no
measurements. A reader and a verifier refuse a version 16 file that carries
any `measurements/` entry, a top-level `distance_measurement_count` key or a
`measurements_xxh128` hash, since no version 16 writer wrote them.
The version changed because a version 16 reader does not know `measurements/`:
without a new version it would silently ignore stored measurements and drop
them on re-save, and its `content_xxh128` check would fail because
`measurements_xxh128` participates in the whole-file digest. Version 22 stores
the same distances under other names
([Version 21 → Version 22](#version-21--version-22)).

A version 16 `sift_files` file without `tracks/keypoints_xy` reads with the
column absent, and is written back at the current version only once the
column is supplied: a consumer that has the `.sift` files supplies the column
from them, when they match the file's `sift_content_hashes`, and a writer
refuses to write without it. The column became required while version 17 was the
current version, after the last release, sfmtool 0.4.1, which writes version
16. No released build writes version 17, so version 17 changed in place,
with no new version.

The distance kind changed in place the same way: a row's stated distance and
each of its endpoints became optional, stored as `NaN` and as `0xFFFFFFFF`
with `NaN` coordinates, and its label became required, neither empty nor only
white space. The rest of the rule for a label ([Labels](#labels)) came later,
with no new version either. A version 17 file written before a change that has
a label the rule refuses is refused; the one checked-in file that stores
measurements, `seattle_backyard_ground_truth_v01.sfmr`, labels every distance,
and its labels follow the rule.

### Version 17 → Version 18

| Area | Version 17 | Version 18 |
|------|------------|------------|
| `points3d/patch_height_codes_y_x` | Not defined | Optional, with the other two entries of the patch surface: per point, one `int8` code per texel of its patch square, `−128` excluded, otherwise a height along the patch frame's normal ([Patch surface](#patch-surface-optional-version-18)) |
| `points3d/patch_surface_status` | Not defined | Optional, with the other two: per point, a code into the `patch_surface_status_names` legend, `unmeasured` or `measured` |
| `tracks/patch_visibility_y_x_bits` | Not defined | Optional, with the other two: per observation, one bit per texel, packed |
| `points3d/metadata.json.zst` | No `has_patch_surface`, `patch_surface_resolution`, `patch_surface_status_names` or `patch_height_coding` key | `has_patch_surface` and `patch_surface_resolution` in every file, `false` and `null` without the patch surface; the legend and the coding with it |
| `tracks/metadata.json.zst` | No `patch_visibility_coding` key | `patch_visibility_coding` with the patch surface |
| `points3d_xxh128`, `tracks_xxh128` | | Each covers its entries of the patch surface, in their lexicographic slots |
| `points3d/patch_bitmaps_y_x_rgba` | The render through the flat square | In a file with the patch surface, a measured point's row is the colour of its surface as its reference observation shows it, alpha `0` at its excluded texels and at the texels the reference does not see |
| The observation readings (`tracks/zncc_self_similarity_*`, `tracks/*_bitmap_zncc_deficit`) | Each read on the observation's render through the flat square, over its samples on the photograph, the scores weighted by the score window | In a file with the patch surface, a measured point's observations are read on their renders through its surface, over the included texels each one's bits mark seen, the scores weighting every such sample equally; every other observation as in version 17 ([The samples a reading covers](#the-samples-a-reading-covers)) |

A version 16 or 17 file has no patch surface: it reads with none, and a
consumer treats each of its patches as unmeasured, the flat square of its
frame, every texel included at height `0` and every texel's visibility bit
`1`. A read followed by a write rewrites it at version 18 without the patch
surface. A reader and a verifier refuse a version 16 or
17 file that carries any of the three entries, or any of the patch surface's
keys in `points3d/metadata.json` or `tracks/metadata.json` (even `false` or
`null`), since no writer of those
versions wrote them; every reader refuses the entries, which their names
show, and every reader of the section metadata, and a verifier, the keys. The version changed
because a version 17 reader does not know the entries: it would read a file
with a patch surface as one without, and drop the surface on a re-save. Version 17 is unreleased (sfmtool 0.4.1 writes
version 16), but the checked-in `seattle_backyard_ground_truth_v01.sfmr` and
the development builds that wrote it are at version 17, so the change took a
new version rather than changing version 17 in place.

The meaning of a measured point's bitmap changed in place while version 18
was current: before, every stored bitmap was the render through the flat
square. No release writes version 18 and no file under `test-data/` holds a
patch surface, so no checked-in bitmap changed meaning; a version 18 file a
development build wrote before the change, with a measured point and a
bitmap, holds that point's flat render.

The observation readings of a measured point changed in place the same way:
before, every row was read on the render through the flat square. The
readings of an unmeasured point, and of every observation of a version 16 or
17 file, are defined as those versions define them: the render through the
flat square, over the samples on the photograph, which is the sample rule of
[The samples a reading covers](#the-samples-a-reading-covers) and the one
every writer of the readings has followed since they were first stored. So
the two definitions give the same row for every observation an older writer
could have read, a read followed by a write carries a version 16 or 17
file's rows as they are, under the `observation_reading_options` they were
read with, and the checked-in files' readings, the version 17
`seattle_backyard_ground_truth_v01.sfmr`'s among them, keep their meaning. A
version 18 file a development build wrote before the change with a measured
point and readings holds that point's flat readings.

The weights of a measured point's two scores changed in place the same way:
before, they weighted its samples that carry data by `score_window`, as every
other point's, which with `gaussian_disk` gives the corners of the patch
square no weight; now they weight each of those samples equally ([The score
window](#the-score-window)). The included texels and the visibility bits
already say which samples a measured point's scores read, so the window no
longer applies to them. The scores of an unmeasured point, and every score of
a version 16 or 17 file, keep the score window, so the change reaches no row
an older writer could have written. No release writes version 18 and no file
under `test-data/` holds a patch surface, so the change keeps version 18
([format-versions.md](format-versions.md#when-a-formats-version-changes)); a
version 18 file a development build wrote before the change, with a measured
point and its scores, holds that point's scores weighted by the score window.
A writer with the photographs that reads the point again
([Keeping the readings true](#observation-readings-optional)) replaces them.

### Version 18 → Version 19

| Area | Version 18 | Version 19 |
|------|------------|------------|
| `colour_model/` section | Not defined | In every file: the colour model's metadata and seven columns, per image an exposure offset, three channel offsets, a status and the standard errors of the exposure offset and of the channel offsets, per camera a vignetting curve per channel and its covered radius ([Colour model](#11-colour-model-version-19)) |
| `content_hash.json.zst` | No `colour_model_xxh128` key | `colour_model_xxh128` in every file, folded into `content_xxh128` last, after `measurements_xxh128` where the file has one |

A version 16, 17 or 18 file has no `colour_model/` section and reads as a
file that holds the identity model: every image not calibrated, no camera
with a curve or a response, and no calibration. A read followed by a write
rewrites it at the current version with that model stored. A reader and a verifier refuse a file
older than version 19 that carries an entry under `colour_model/` or a
`colour_model_xxh128` hash, since no writer of those versions wrote them,
and a version 19 file that lacks the section or the hash. The version
changed because a version 18 reader does not know the section: it would
read a file with a fitted colour model as one without, and drop the model
on a re-save, and its `content_xxh128` check would fail, because
`colour_model_xxh128` is part of the whole-file digest. Version 18 is
unreleased (sfmtool 0.4.1 writes version 16), but the three checked-in
`*_solve_subset_v01.sfmr` files are at version 18 and hold no
`colour_model/` section, as the version 18 files that development builds
wrote hold none. A version that requires the section could not be version
18 without making those files ones a reader refuses, and a version 18
reader built before the change would drop the section from a file that
claims a version it reads. So the change took a new version rather than
changing version 18 in place. The checked-in files are not rewritten: each
stays at the version it holds, which a reader accepts
([format-versions.md](format-versions.md#what-a-version-change-consists-of)).

### Version 19 → Version 20

| Area | Version 19 | Version 20 |
|------|------------|------------|
| `colour_model/camera_response_q2`, `colour_model/camera_response_covered_levels`, `colour_model/camera_response_status` | Not defined | In every file: per camera, the response coefficient, the covered level and a status code ([The response](#the-response)) |
| `colour_model/metadata.json.zst` | Six keys; `model.apply` without the response; three `model.stages` | Seven keys, with the `camera_response_status_names` legend; `model.apply` with `log2_response`; a fourth stage, `response` |
| `colour_model/metadata.json.zst`'s `calibration` | Eight keys in the state `calibrated` | Nine: `held_out_leftover_levels_rgb`, the held-out leftover in stored levels, or `null` |
| `colour_model_xxh128` | Over seven entries | Over ten, the three new entries first in lexicographic path order |

A version 19 file reads with every camera's response the identity: a
coefficient of `0`, a covered level of `0` and the status `not_calibrated`;
its `calibration`, where it has one, reads with `held_out_leftover_levels_rgb`
`null`; everything else reads as stored. No value of a version 19 file
changes meaning: its records were fitted with the sRGB decode, and the
identity response is the sRGB decode. A read followed by a write rewrites it
at version 20, with a new `content_xxh128`, as any file brought to a newer
version gets. A reader and a verifier refuse a file older than version 20
that carries an entry whose name starts `colour_model/camera_response_`,
since no writer of those versions wrote one, and a version 20 file that
lacks one of the three. A version 19 file's `model` is the version 19 text,
its metadata has the six keys and its `calibration` the eight, and a reader
refuses one that states the version 20 text or keys.

The version changed although no checked-in file is at version 19: every
`.sfmr` file under `test-data/` is at version 16, 17 or 18, so
[format-versions.md](format-versions.md#when-a-formats-version-changes)
would have let version 19 change in place. Three things decided for a new
version:

- the rule permits a change in place and does not require one;
- development builds have written version 19 files with fitted colour
  models, and a change in place would make a reader refuse each of them for
  its `model` text and its missing entries, with nothing in the file to say
  it is the older layout;
- a version 19 reader built before the change, given a file written after
  it, would at best refuse the `model` text. A reader that did not check the
  text would apply records fitted through a response as if they were fitted
  through the sRGB decode, an error of more than a stop in the highlights
  of a camera with a strong shoulder, and
  version 19 already says that a model with another term or another formula
  is a change of format version.

### Version 20 → Version 21

| Area | Version 20 | Version 21 |
|------|------------|------------|
| `colour_model/` | Eleven entries | Thirteen: `point_view_direction_coefficients` and `point_view_direction_status`, each point's [view-direction term](#the-view-direction-term), with the legend `point_view_direction_status_names` in `metadata.json` |
| `colour_model/metadata.json.zst`'s `calibration` | Nine keys in the state `calibrated` | Fifteen: `view_direction_term`, the figures the view-direction terms were fitted under, or `null`; `colour_test`, the colour test the calibration read from the reconstruction, or `null` ([The colour test](#the-colour-test)); `held_out_view_spread_common_stops` and `held_out_view_spread_chromatic_stops`, the spread of one view's own error, each a number or `null`; and `held_out_record_variance_ratio_common` and `held_out_record_variance_ratio_chromatic`, the variance the errors of the image records add to each part of a held-out residual over the rest of it, each a number or `null` |
| A camera's `model` in `cameras/metadata.json.zst` | The distortion-free equidistant fisheye model is named `EQUIDISTANT_FISHEYE` in every version from 16 to 20 | The same model is named `SIMPLE_FISHEYE`, the name COLMAP 4.0 gave it |
| The `parameters` of an `EQUIRECTANGULAR` camera | `focal_length_x`, `focal_length_y`, `principal_point_x` and `principal_point_y` in every version from 16 to 20, which can describe a panorama of part of the sphere | Empty: the camera is the full 360° × 180° panorama of its image size, as COLMAP's model of that name is |
| The camera models | No `FISHEYE` | COLMAP's `FISHEYE`, `SIMPLE_FISHEYE` with a focal length for each axis |
| `annotations/` | No such section | The optional [annotations](#10-annotations-optional-version-17) section, with one kind in this version, edges drawn in the photographs, under `annotations/edge/`; top-level `annotation_edge_count`; and `annotations_xxh128`, folded into `content_xxh128` after `measurements_xxh128` |

A version 20 file reads with every point's view-direction term
`not_fitted`. Its `calibration`, where it has one, reads with
the two view spreads and
the two record variance ratios `null`, not measured, with
`view_direction_term` `null`, no point having a term, and with
`colour_test` `null`: no colour test stored, which is what a calibration
that read none stores. Apart from the two camera models below, nothing else
changes, and every other value reads as stored. A read followed by a write
rewrites it at the current version with
all six `null`, and a new `content_xxh128`; the photographs the test is
read from are not in the file, so neither a reader nor `sfm ws upgrade`
can supply it, and a file gets a test when its colour model is calibrated
again. A reader and a verifier refuse a version 20 file whose `calibration`
holds any of the six keys, `null` or not, or that holds either of the two
entries or their legend, since no writer of version 20
wrote one, and a version 21 file that lacks an entry or the legend, or whose
`calibration` in the state `calibrated` lacks any of the keys.

The version changed because a version 20 reader refuses a `calibration`
key it does not define, so a version 21 file it read under version 20's
rules would be refused for its key rather than as a newer file; and a
version 20 reader that skipped the key would drop the test on a re-save.

The `clipped` text of the `model` object changed in place while version 21
was current: before, it named a photograph pixel of `0` as well as one of
`255`. A reader compares the text with the one it knows, so it refuses a
version 19, 20 or 21 file that holds the earlier text. No release writes
those versions and no file under `test-data/` holds a `colour_model/`
section, so the change keeps version 21
([format-versions.md](format-versions.md#when-a-formats-version-changes));
the refused files are ones development builds wrote. `sfm ws upgrade` does
not convert such a file and counts it as already current; calibrate its
reconstruction again from a copy without the colour model.

The record variance ratio, and after it the two view spreads, were
added in place while version 21 was
current, for the same reason: no release writes the version and no file
under `test-data/` holds a `calibration` in the state `calibrated`. A
version 21 file with a calibrated image that a development build wrote
before lacks one or more of the keys and is refused for it, with an error that says to
calibrate its reconstruction again from a copy without the colour model.

The record variance ratio was one key, `held_out_record_variance_ratio`,
until a calibration could fit view-direction terms, which enter the common part
of a residual and not the chromatic part. It became the two keys in place, for
the same reason. A version 21 file with a calibrated image that a development
build wrote with the one key lacks the two and is refused with the same error.

The view-direction terms (the two entries, their legend, the figures in
`calibration` and the `view_direction_term` option of `colour_test`) were
added in place while version 21 was current too, for the same reason: no
release writes the version and no file under `test-data/` holds a
`colour_model/` section. A version 21 file that a development build wrote
before lacks the two entries, whether or not an image is calibrated, and is
refused for it, with an error that says to write the reconstruction again
from the file it was made from and to calibrate its colour again. `sfm ws
upgrade` does not convert such a file.

A camera of a version 16 to 20 file whose `model` is `EQUIDISTANT_FISHEYE`
reads as a `SIMPLE_FISHEYE` camera, with everything else about it as stored: the
two names stand for the same projection with the same parameters,
`focal_length`, `principal_point_x` and `principal_point_y`. A read followed by a
write stores the new name, so `cameras_xxh128` changes with `content_xxh128`; a
verifier checks an older file's hashes over the bytes it stores, the old name
included. A file of version 21 or later does not use the old name: a reader and a
verifier refuse such a file with a camera of that name, and a writer refuses to
write one, naming the camera and `SIMPLE_FISHEYE`.

The name changed in place while version 21 was current: no release writes the
version and no file under `test-data/` holds a camera of the model, so the
change keeps version 21. sfmtool 0.4.1, whose version 16 files hold the old
name, refuses a version 21 file as newer than it reads. The refused files are
version 21 files that development builds wrote with the old name; a build from
before the change can switch such a file's camera to `SIMPLE_RADIAL_FISHEYE`,
which with a `k1` of 0 is the same projection
(`sfm xform --camera-model SIMPLE_RADIAL_FISHEYE`). The result no longer holds
the old name, but a build from before that change also wrote no view-direction
entries, so a reader refuses the result for those, as the paragraph above
says. `sfm ws upgrade` does not convert such a file and counts it as already
current.

An `EQUIRECTANGULAR` camera of a version 16 to 20 file whose four values describe
the full sphere of its image size, which is `focal_length_x = width / (2π)`,
`focal_length_y = height / π`, `principal_point_x = width / 2` and
`principal_point_y = height / 2`, reads with an empty `parameters`: the same
camera. The values may differ from those by as much as moves a pixel of the image
by 0.01 px, which allows for rounding and is far below any difference that means
another panorama. One that covers part of the sphere, or more than it, has no
counterpart in version 21, so a reader refuses the file, naming the camera and
saying that partial panoramas are no longer supported, and `sfm ws upgrade` lists
it as not converted with that reason and leaves it as it is. A file holds one if
it was made through the Python or Rust API or by hand, or if sfmtool 0.4.1's own
bundle adjustment, in the viewer or through
`EditedReconstruction.bundle_adjust`, released each image's principal point on a
full panorama, as described next. In a file of version 21 or later an `EQUIRECTANGULAR`
camera with any parameter is refused by a reader, a verifier and a writer.

An `EQUIRECTANGULAR` camera has no focal length or principal point for its images
to adjust, so a file of any version whose camera of that model lists `"focal"` or
`"principal_point"` in `per_image_adjustments` is refused. sfmtool 0.4.1's bundle
adjustment writes such a file, at version 16, when it releases the principal
point of each image of a panorama (it refuses to release the focal), which also
moves the shared one off the image centre, so that the camera is no longer the
full sphere. Such a file is not converted: adjust the original reconstruction
again without that release.

This changed in place while version 21 was current, for the reason the name did:
no release writes the version and no file under `test-data/` holds a camera of
the model. The refused files are version 21 files that development builds wrote
with the four values; for a full panorama, empty the camera's `parameters`.

The model `FISHEYE` joined version 21 in place too: a new camera model is a new
value of an enumeration, which changes the version, and no release writes this
one ([format-versions.md](format-versions.md#when-a-formats-version-changes)).
sfmtool 0.4.1, which does not know the model, refuses a version 21 file as newer
than it reads. A camera of that name in a version 16 to 20 file reads as a
`FISHEYE` camera, as stored. No command of a release wrote one, nor did its
Python API. The name has never stood for another projection, so there is nothing
to misread and the file is not refused.

The `annotations/` section joined version 21 in place as well: a new optional
section and a change to what `content_xxh128` covers each change the version,
and no release writes this one and no file under `test-data/` holds an
annotation
([format-versions.md](format-versions.md#when-a-formats-version-changes)).
sfmtool 0.4.1 refuses a version 21 file as newer than it reads, so it drops
no edge on a re-save. A file of version 16 to 20 has no annotations: a reader
and a verifier refuse one that carries `annotation_edge_count`,
`annotations_xxh128` or any entry under `annotations/`, since no writer of
those versions wrote one. A version 21 file without the section is valid, and
its metadata and its `content_hash.json` then carry no annotation key, so a
version 21 file written before the section joined reads as it did. A
development build from before the change does not know the section and would
not keep it on a re-save, so a file that holds one is for builds from the
change on.

### Version 21 → Version 22

A distance is a kind of [annotation](#10-annotations-optional-version-17), and
version 22 stores it as one, beside the edges.

| Area | Versions 17 to 21 | Version 22 |
|------|-------------------|------------|
| The distances' directory | `measurements/distance/` | `annotations/distance/`; there is no `measurements/` section |
| Their number, in the top-level `metadata.json` and in the kind's own | `distance_measurement_count` | `annotation_distance_count` |
| Their hash in `content_hash.json` | `measurements_xxh128`, a section hash of its own over the entries of `measurements/`, folded into `content_xxh128` after `tracks_xxh128` and before `annotations_xxh128` | `annotations_xxh128`, over the entries of both kinds, the distances' and then the edges' in lexicographic path order; there is no `measurements_xxh128` |

The six entries of the distances keep their file names, shapes, data types,
sentinels and rules, and `metadata.json` its other key, `unit_names`. Nothing
else changes: a file without distances differs from a version 21 one only in
the version its `metadata.json` states and in the hashes that cover it,
`metadata_xxh128` and `content_xxh128`.

A file of version 17 to 21 reads with the same distances, and a verifier
checks it against the hashes it stores and names its entries as it does. The
rules of [Distances](#distances-annotationsdistance) and
[Presence and validity of the annotations](#presence-and-validity-of-the-annotations)
hold for it with the names of the left column, its `measurements/` section and
its `annotations/` section (version 21) each with the hash of its own. A read
followed by a write rewrites it at version 22 in the new layout, with a new
`content_xxh128`, as for every version change.

No version holds any part of the other layout. A reader and a verifier refuse
a file of version 22 or later that carries `distance_measurement_count`,
`measurements_xxh128` or any entry under `measurements/`, and a file of
version 16 to 21 that carries `annotation_distance_count` or any entry under
`annotations/distance/`, since no writer of those versions wrote them.

The version changed because entry names, a key and what a hash covers did. A
version 21 reader does not know `annotations/distance/`: under the old number
it would read the file without its distances, drop them on a re-save, and find
a hash that does not match. Version 21 is one that no release writes, but it
could not change in place, since a file under `test-data/`,
`seattle_backyard_ground_truth_v01.sfmr`, stores distances the former way
([format-versions.md](format-versions.md#when-a-formats-version-changes)).

### Version 22 → Version 23

Version 23 records, for each patch, the larger patch whose surface it is a
part of.

| Entry | Version 22 | Version 23 |
|-------|------------|------------|
| `points3d/patch_parent_point_indexes` | Not defined | Present exactly when `has_uv_frames` is `true`: per point, one `uint32`, the index of the point whose patch is the parent of this point's patch, or `0xFFFFFFFF` ([the column](#points3dpatch_parent_point_indexesnuint32zst-version-23-with-the-patch-frame)) |

Nothing else changes. A file without the patch frame differs from a version 22
one only in the version its `metadata.json` states and in the hashes that
cover it, `metadata_xxh128` and `content_xxh128`; with the frame,
`points3d_xxh128` covers the column too.

A file of version 16 to 22 reads with every row `0xFFFFFFFF` where it has the
patch frame, and with no column where it has none. A read followed by a write
rewrites it at version 23. A reader and a verifier refuse a version 23 file
that has the patch frame and not the column, a file that has the column and no
patch frame, and a file of an older version that has the column, since no
writer of those versions wrote it.

The version changed because the column is required with the patch frame, and
the version is what tells a reader whether a file with a frame must have it.
Version 22 is one that no release writes, but changing it in place would make
a reader refuse the version 22 files that development builds have written.

## Coordinate System Conventions

All geometric data in a `.sfmr` file — camera poses, 3D point positions,
points-at-infinity directions, normals, and patch frames — is expressed in one
canonical coordinate convention. There are no per-file alternatives and no
convention flag: a conforming `.sfmr` file is always in this convention.

### World space

- **Right-handed, Z-up.** The world frame is a right-handed Cartesian frame
  whose **+Z axis points up** (against gravity, when gravity is known). The
  **X-Y plane is the ground plane**.
- SfM cannot always observe gravity, so the world orientation of a freshly
  solved reconstruction is a best-effort canonicalization (see
  [Conversions happen at the I/O boundary](#conversions-happen-at-the-io-boundary)).
  The convention states what the axes *mean*; a later rotation of the
  reconstruction can refine the orientation. Regardless of how well
  "up" was recovered, the frame is always right-handed.
- `points3d/positions_xyzw` are world coordinates. A `w = 0` row is a unit
  direction in this frame, pointing **from each camera centre toward the
  observed content**.
- The optional `world_space_unit` (see [World-Space Unit](#world-space-unit))
  gives this frame's physical unit.

### Camera space

- Each camera (and each rig sensor) has a right-handed local frame in which
  the camera **looks down −Z**: the optical axis is **−Z**, and in the image
  plane **+X points right** and **+Y points up**. This is the OpenGL /
  Blender-style camera convention — the opposite of COLMAP/OpenCV, where the
  camera looks down +Z with Y down.
- The stored per-image pose (`images/quaternions_wxyz`,
  `images/translations_xyz`) is world-to-camera into this frame:
  `p_cam = R · p_world + t`, camera center `C = −Rᵀ · t`.
- A point is **in front of a camera iff its camera-space `z < 0`**, and its
  **depth is `−z`** (positive in front). All depth statistics
  ([Depth Statistics](#depth-statistics)) use this depth.
- Rig `sensor_from_rig` poses map rig-frame coordinates into a sensor's
  camera frame; both frames follow this camera convention (the rig frame is
  the reference sensor's camera frame).

### Pixel space

Pixel coordinates are unchanged by the camera-axis convention and follow the
usual raster layout: origin at the image **top-left**, `x`/`u` increasing
right, `y`/`v` increasing **down**, half-pixel centers (the pixel in column
`x`, row `y` has its centre at `(x + 0.5, y + 0.5)`).

Because pixel `v` grows downward while camera **+Y** points up, projecting a
camera-space point `p` (with `z < 0`) reads:

```
x_n =  p.x / (−p.z)                # normalized image coords, y up
y_n =  p.y / (−p.z)
(x_d, y_d) = distort(x_n, −y_n)    # distortion models operate in y-down coords
u = fx · x_d + cx
v = fy · y_d + cy
```

Equivalently: convert the camera-space point to the OpenCV optical frame with
`S = diag(1, −1, −1)` (a 180° rotation about X) and apply the classic
COLMAP/OpenCV projection. The camera models and parameters in
[Cameras](#4-cameras-camerasmetadatajsonzst) are exactly COLMAP's; only the
camera-space axes differ.

### Rationale

- **Z-up world**: the SfM Explorer viewport, ground grid, and navigation are
  already right-handed Z-up, and geospatial, CAD, and Blender conventions
  agree. Making the format match means a reconstruction loads "right side up"
  with a meaningful X-Y ground plane.
- **−Z-forward, Y-up cameras**: the standard rendering-side (OpenGL, Blender,
  Nerfstudio) camera frame. Camera "up" is +Y instead of −Y, and the camera
  frames and the Z-up world are both right-handed, so a pose maps one into
  the other with no change of handedness.
- **One canonical convention, converted at the boundary**: mixing conventions
  per file or per field is the classic source of silent mirror-image and
  upside-down bugs. Keeping every in-memory and on-disk `.sfmr` in a single
  convention makes all internal geometry code unambiguous.

### Conversions happen at the I/O boundary

All conversion to and from other conventions **MUST** happen at the I/O
boundary, so that in-memory and on-disk `.sfmr` data is always canonical. In
particular, COLMAP interop (binary models, databases, pycolmap objects) must
convert on import and on export; a COLMAP pose or point must never be copied
verbatim into a `.sfmr`.

A reader therefore loads a file's geometry without converting it, and a
writer stores geometry without converting it: data held in memory is already
in the canonical convention.

For COLMAP (+Z-forward, Y-down cameras; arbitrary world orientation), with the
camera-frame flip `S = diag(1, −1, −1)` and the fixed world rotation
`W : (x, y, z) → (x, z, −y)` — i.e. `W = [[1,0,0],[0,0,1],[0,−1,0]]`, the same
rotation Nerfstudio applies as its `applied_transform`, mapping COLMAP's
typical −Y-up worlds to +Z-up:

```
poses:            R_sfmr = S · R_colmap · Wᵀ        t_sfmr = S · t_colmap
world data:       X_sfmr = W · X_colmap             (finite points, with w carried
                                                     through; infinity directions,
                                                     normals, and patch u/v
                                                     half-vectors rotate the same way)
sensor_from_rig:  R_sfmr = S · R_colmap · S         t_sfmr = S · t_colmap
relative pose:    R_sfmr = S · R_colmap · S         t_sfmr = S · t_colmap   (cam2_from_cam1)
```

The camera-frame flip `S` is exact and unconditional. The world rotation `W`
is a canonicalization heuristic (COLMAP does not define gravity): importers
apply it so that the common upright-camera case lands roughly Z-up, and
exporters apply its inverse, keeping import/export round trips stable.

**Export (canonical → COLMAP)** inverts the import (`Sᵀ = S`):

```
poses:            R_colmap = S · R_sfmr · W          t_colmap = S · t_sfmr
world data:       X_colmap = Wᵀ · X_sfmr
sensor / relative: R_colmap = S · R_sfmr · S         t_colmap = S · t_sfmr   (W cancels)
```

**Pixel-space epipolar geometry is unchanged.** Fundamental / essential /
homography matrices stored in `.matches` files and COLMAP databases relate
*pixels*, which do not move, so they cross the boundary verbatim. Only code
that *derives* `E`/`F` from stored poses plus `K` must first map the poses
back to the OpenCV optical frame — equivalently, conjugate by `S`, since
`E' = S · E · S` (`S` is a rotation, so `[S·t]× = S·[t]×·S`).

## Labels

A **label** is text that a person gives a row of the file, or that a program
gives it in the same place, for people to read: `ruler edge` for a
distance, `roof ridge` for an edge. One rule holds for every label the file
stores, now those of
[`annotations/distance/labels.json.zst`](#annotationsdistancelabelsjsonzst)
and [`annotations/edge/labels.json.zst`](#annotationsedgelabelsjsonzst), and
for the labels of any kind of row the format gains later. A label:

- is Unicode text, stored as a JSON string in UTF-8. A string that spells a
  surrogate with no partner (`"\ud800"`) is not Unicode text;
- is not empty and not only white space (characters with the Unicode property
  `White_Space`);
- has at most **512 characters**, counted as Unicode code points, not bytes;
- holds no control character (Unicode category `Cc`: U+0000 to U+001F and
  U+007F to U+009F), which includes NUL, tab, carriage return, newline and
  U+0085;
- holds no U+2028 (line separator) and no U+2029 (paragraph separator).

Any other text is a label, in any script. A label is **stored as given**: a
writer and a reader do not trim, normalise or shorten it, so white space at
its ends stays, and two spellings of one text, such as `é` as one code point
and as `e` with a combining accent, are different labels. Labels need not be
unique, so a label does not identify a row.

Each part has a reason. A blank label reads as a missing one. The limit lets a
reader show a label in a list, a message or a log without one label filling
it; 512 characters is far more than a name or a short description needs, and
longer text does not belong in a label. Characters are counted rather than
bytes so that the limit is the same in every script. A label is drawn on one
line, and a newline, U+0085, U+2028 or U+2029 would break it into several. A
NUL ends a string early in some programs, and the other control characters
have no agreed appearance, so a person could not see what the label holds.

The writer refuses a value, and the reader and the verifier a file, that holds
a label which breaks the rule. The error names the entry and the row, quotes
no more than the start of the label, with the characters that do not print
escaped, and says which part is broken, with the length or with the
character's code point and place:

```
annotations/distance/labels row 1 is "ear\nto ear", and a label must not hold
a control character, and this one holds U+000A at index 3, counting characters
from 0
```

A string that is not Unicode text is refused as an entry that does not parse.

The rule does not cover the other strings of the file. An image name names a
file, and has [a rule of its own](#imagesnamesjsonzst). The names of rigs and
sensors, the names in a legend and the values of the metadata follow what
their own entries say.

The rule took no version change. Versions 17, which added the distances,
and 21, which added the edges, are ones no release wrote: sfmtool 0.4.1,
the last release, writes version 16. Such a version changes in place where no
file under `test-data/` holds what the change affects
([format-versions.md § When a format's version changes](format-versions.md#when-a-formats-version-changes)).
The one file there that holds labels, `seattle_backyard_ground_truth_v01.sfmr`,
follows the rule and reads as before. So only a file that a development build
wrote can hold a refused label. To keep such a file, give the row another
label with a build from before the rule, or make the file again.

## File Structure

The `.sfmr` file is a ZIP archive (using STORE method) with the following structure:

```
reconstruction.sfmr (ZIP archive)
├── metadata.json.zst                          # Top-level reconstruction metadata
├── content_hash.json.zst                      # Integrity verification hashes
├── written.json.zst                           # When the file was written
├── cameras/
│   └── metadata.json.zst                      # Camera intrinsics and parameters
├── rigs/                                      # (Optional) Camera rig definitions
│   ├── metadata.json.zst                      # Rig metadata
│   ├── sensor_camera_indexes.{S}.uint32.zst   # Camera index per sensor
│   ├── sensor_quaternions_wxyz.{S}.4.float64.zst  # Sensor-from-rig rotations
│   └── sensor_translations_xyz.{S}.3.float64.zst  # Sensor-from-rig translations
├── frames/                                    # (Optional) Frame groupings
│   ├── metadata.json.zst                      # Frame metadata
│   ├── rig_indexes.{F}.uint32.zst             # Which rig each frame uses
│   ├── image_sensor_indexes.{N}.uint32.zst    # Which sensor captured each image
│   └── image_frame_indexes.{N}.uint32.zst     # Which frame each image belongs to
├── images/
│   ├── names.json.zst                         # Image file paths
│   ├── camera_indexes.{N}.uint32.zst          # Camera assignment per image
│   ├── quaternions_wxyz.{N}.4.float64.zst     # Camera rotations (WXYZ format)
│   ├── translations_xyz.{N}.3.float64.zst     # Camera translations (XYZ format)
│   ├── feature_tool_hashes.{N}.uint128.zst    # (sift_files only) feature extraction tool identification
│   ├── sift_content_hashes.{N}.uint128.zst    # (sift_files only) feature file content verification
│   ├── image_file_hashes.{N}.uint128.zst      # (embedded_patches only) source image identity
│   ├── thumbnails_y_x_rgb.{N}.128.128.3.uint8.zst # (Optional) 128x128 image thumbnails (RGB)
│   ├── focal_adjustments.{N}.float64.zst      # (Optional) per-image focal scale
│   ├── principal_point_adjustments_xy.{N}.2.float64.zst # (Optional) per-image principal-point offset, short-side unit
│   ├── radial_bspline_adjustments.{N}.2.float64.zst # (Optional) per-image radial B-spline correction, units of ρ
│   ├── rolling_shutter_rates_xyz.{N}.3.float64.zst  # (Optional) per-image rolling-shutter rates, rad per short side of readout
│   ├── sharpness.{N}.float16.zst              # per-image sharpness
│   ├── gradient_structure_tensors_xx_yy_xy.{N}.3.float32.zst # per-image gradient structure tensor
│   └── metadata.json.zst                      # Image metadata, with the readings' image_to_gray
├── derived/                                   # Recomputable from the sections above
│   ├── depth_statistics.json.zst              # Per-image depth stats
│   └── observed_depth_histogram_counts.{N}.128.uint32.zst  # Observed depth histograms
├── points3d/
│   ├── positions_xyzw.{N}.4.float64.zst       # Homogeneous 3D point coordinates (w=0 = point at infinity)
│   ├── colors_rgb.{N}.3.uint8.zst             # RGB colors (0-255)
│   ├── reprojection_errors.{N}.float32.zst    # Reprojection errors
│   ├── underived_normals_xyz.{K}.3.float32.zst # (Optional, with normals and the patch frame) normals of the K finite points the frame gives none
│   ├── metadata.json.zst                      # Points metadata
│   ├── normals_xyz.{N}.3.float32.zst          # (Optional) per-point surface normals, in a file without the patch frame
│   ├── normal_confidence.{N}.uint8.zst        # (Optional) per-point normal confidence
│   ├── point_constraints.{N}.uint8.zst        # (Optional) per-point solve constraint
│   ├── constraint_distances.{N}.float64.zst   # (Optional) a ranged point's distance
│   ├── constraint_reference_images.{N}.uint32.zst # (Optional) the image a finite distance is measured from
│   ├── patch_u_halfvec_xyz.{N}.3.float32.zst          # (Optional) in-plane half-extent vector u
│   ├── patch_v_halfvec_xyz.{N}.3.float32.zst          # (Optional) in-plane half-extent vector v
│   ├── patch_bitmaps_y_x_rgba.{N}.{R}.{R}.4.uint8.zst # (Optional) R×R RGBA patch textures, alpha = confidence
│   ├── patch_height_codes_y_x.{N}.{R}.{R}.int8.zst         # (Optional, version 18+, with the patch frame) per-texel height codes, −128 excluded
│   ├── patch_parent_point_indexes.{N}.uint32.zst      # (version 23+, with the patch frame) point whose patch is the parent of this one's (0xFFFFFFFF for none)
│   └── patch_surface_status.{N}.uint8.zst             # (Optional, version 18+, with the height codes) code into patch_surface_status_names
├── tracks/
│   ├── blur_matched_bitmap_zncc_deficit.{M}.float16.zst  # (Optional, readings) 1 − the blur-matched ZNCC against the stored bitmap
│   ├── image_indexes.{M}.uint32.zst           # Image index per observation
│   ├── feature_indexes.{M}.uint32.zst         # (sift_files only) feature index per observation
│   ├── keypoints_xy.{M}.2.float32.zst         # inline 2D keypoint per observation (both modes)
│   ├── observation_confidence.{M}.uint8.zst   # (Optional) per-observation blur-matched ZNCC against the patch bitmap
│   ├── plain_bitmap_zncc_deficit.{M}.float16.zst      # (Optional, readings) 1 − the plain ZNCC against the stored bitmap
│   ├── point_indexes.{M}.uint32.zst           # Point index per observation
│   ├── observation_counts.{N}.uint32.zst      # Observations per point
│   ├── patch_visibility_y_x_bits.{M}.{B}.uint8.zst    # (Optional, version 18+, with the height field) per-texel visibility bits, packed
│   ├── reference_observations.{N}.int32.zst   # (with the patch frame) observation the bitmap is, or is to be, rendered from
│   ├── zncc_self_similarity_cos_view_angle.{M}.float16.zst          # (Optional, readings) cos θ of the render
│   ├── zncc_self_similarity_ellipse_axes.{M}.2.float16.zst          # (Optional, readings) self-similarity semi-axes, grid px
│   ├── zncc_self_similarity_ellipse_axes_is_at_least.{M}.2.uint8.zst # (Optional, readings) 1 where an axis may be longer
│   ├── zncc_self_similarity_ellipse_major_angle.{M}.float16.zst     # (Optional, readings) major axis angle, radians
│   ├── zncc_self_similarity_tilt_angle.{M}.float16.zst              # (Optional, readings) tilt direction of the render, radians
│   ├── zncc_self_similarity_zoom.{M}.2.float16.zst                  # (Optional, readings) [least, most] zoom of the render
│   └── metadata.json.zst                      # Tracks metadata
├── annotations/                               # (Optional, version 17+) One subdirectory per kind of annotation
│   ├── distance/                              # (Optional) Physical distances, under measurements/distance/ before version 22
│   │   ├── distances.{N}.float32.zst          # Stated physical distance per row (NaN for none)
│   │   ├── endpoints_xy.{N}.2.2.float32.zst   # Sub-pixel (x, y) coordinates of the two endpoints (NaN for an absent one)
│   │   ├── image_indexes.{N}.2.uint32.zst     # Observing image index pair per row (0xFFFFFFFF for an absent endpoint)
│   │   ├── labels.json.zst                    # Human-readable label per distance
│   │   ├── metadata.json.zst                  # Distance count and unit_names legend
│   │   └── units.{N}.uint8.zst                # Length unit code per distance, indexing unit_names
│   └── edge/                                  # (Optional, version 21+) Edges drawn in the photographs
│       ├── image_indexes.{V}.uint32.zst       # Per vertex, the image its pixel is in
│       ├── labels.json.zst                    # Human-readable label per edge
│       ├── metadata.json.zst                  # Edge count and vertex count
│       ├── vertex_counts.{N}.uint32.zst       # Number of vertices per edge
│       ├── vertex_sides_left_right.{V}.2.uint8.zst  # Per vertex, 1 where a surface is to the left, and to the right
│       ├── vertex_tangents_xy.{V}.2.float32.zst     # Per vertex, the edge's unit tangent in the vertex's image
│       └── vertices_xy.{V}.2.float32.zst      # Sub-pixel (x, y) of every edge's vertices, edge by edge
└── colour_model/                              # (version 19+) The colour model
    ├── camera_response_covered_levels.{C}.float32.zst     # (version 20+) Covered level per camera, stored scale 0 to 255
    ├── camera_response_q2.{C}.float32.zst                 # (version 20+) Response coefficient per camera, stops
    ├── camera_response_status.{C}.uint8.zst               # (version 20+) Response status code per camera, indexing camera_response_status_names
    ├── camera_vignetting_covered_radii.{C}.float32.zst    # Covered radius per camera
    ├── camera_vignetting_rgb_r2_r4_r6.{C}.3.3.float32.zst # Vignetting coefficients per camera and channel
    ├── image_channel_offset_standard_errors.{N}.float32.zst # Standard error of each image's channel offsets, stops (NaN where not known)
    ├── image_channel_offsets_rgb.{N}.3.float32.zst        # Channel offsets per image, stops
    ├── image_exposure_offset_standard_errors.{N}.float32.zst # Standard error of each image's exposure offset, stops (NaN where not known)
    ├── image_exposure_offsets.{N}.float32.zst             # Exposure offset per image, stops
    ├── image_status.{N}.uint8.zst                         # Status code per image, indexing image_status_names
    ├── metadata.json.zst                                  # The model's definition, the status legends, the calibration record
    ├── point_view_direction_coefficients.{P}.3.float16.zst # (version 21+) View-direction coefficients per point, stops
    └── point_view_direction_status.{P}.uint8.zst          # (version 21+) Status code per point, indexing point_view_direction_status_names
```

**Observation source.** A file declares, at the top level, a
`feature_source ∈ {"sift_files", "embedded_patches"}` selecting how each
observation's 2D coordinate is carried; there is **no mixing** within a file. The
two modes differ only in the per-observation and per-image columns above (marked
*sift_files only* / *embedded_patches only*). A `sift_files` file is the classic
model; an `embedded_patches` file stores the
2D coordinate inline, based on patches. A `sift_files` file also carries
`tracks/keypoints_xy`, stating its observation coordinates inline as well as
by reference. See
[Observation source](#observation-source) below.

**An entry is absent where its presence rule says so.** Many entries above
are present exactly when a flag, the `feature_source` or another section says
they are: an optional column with its `has_*` flag, the `sift_files` and
`embedded_patches` entries with their mode, the `rigs/` columns with
`rigs/metadata.json.zst`, a per-image adjustment column with a camera that
lists it, `tracks/reference_observations`,
`points3d/patch_parent_point_indexes` and the patch
frame with `has_uv_frames`, the patch surface's three entries with
`has_patch_surface`. A section's hash covers only the entries its rules call
for, so a file holding such an entry where its rule says the file holds none
is refused by a reader and reported by a verifier, the message naming
the entry and the flag, mode or section it is tied to. An entry is known by
its stem, its path up to the first `.` of its last component, so the rule
covers an entry of that stem whatever counts and dtype its name carries. An
entry whose stem the version does not define is an unknown entry: a reader
reads the file as if it were absent, and no hash covers it
([format-versions.md](format-versions.md#when-a-formats-version-changes)).

**An entry the format defines appears once, under the name the metadata
gives.** Each entry's name is fixed: its counts are those the metadata states
(the top-level `image_count`, `point_count`, `observation_count` and
`camera_count`, or a
section's own count, such as `rigs/metadata.json`'s `sensor_count`,
`derived/depth_statistics.json`'s `num_histogram_buckets` or
`points3d/metadata.json`'s `patch_bitmap_resolution`), and its shape and dtype
are those this spec gives it. The `colour_model/` columns take theirs from the top-level
`image_count`, `camera_count` and `point_count`. `points3d/underived_normals_xyz` takes its count
from the patch frame instead ([Derived normals](#derived-normals)). A
section's hash covers an entry under that name only, so a file holding an
entry of a stem the version defines under any other name, whether a second
entry beside the one the metadata gives or the only entry of its stem, with
another count, shape or dtype, is refused by a reader and reported by a
verifier, the message naming the entry and the name the metadata gives. Only
the entry names are compared, so the outcome does not depend on the bytes the
entry holds.

Where:
- `{N}` = number of items (images, points, distances, etc.)
- `{C}` = number of cameras
- `{S}` = total number of sensors across all rigs
- `{F}` = number of frames (temporal instants)
- `{M}` = number of observations (track elements)
- `{R}` = patch bitmap resolution (square), and the patch surface's
  resolution, which equals it where both are stored
- `{B}` = bytes per row of the visibility bits, `⌈R² / 8⌉`

## File Format Details

### 1. Top-Level Metadata (`metadata.json.zst`)

JSON structure describing the reconstruction:

```json
{
  "version": 19,
  "feature_source": "sift_files",
  "operation": "sfm_solve",
  "tool": "colmap",
  "tool_version": "3.10",
  "tool_options": {
    "Mapper.ba_refine_focal_length": true,
    "Mapper.ba_refine_extra_params": true
  },
  "workspace": {
    "absolute_path": "/absolute/path/to/workspace",
    "relative_path": "../workspace",
    "contents": {
      "feature_tool": "colmap",
      "feature_type": "sift-colmap",
      "feature_options": {
        "domain_size_pooling": false,
        "max_num_features": null,
        "max_image_size": 4096,
        "estimate_affine_shape": false
      },
      "feature_prefix_dir": "features/sift-colmap-d1245b460906df27ee4730273e0aba41"
    }
  },
  "image_count": 18,
  "point_count": 2107,
  "infinity_point_count": 12,
  "observation_count": 9427,
  "camera_count": 1,
  "rig_count": 1,
  "sensor_count": 6,
  "frame_count": 3,
  "annotation_distance_count": 2
}
```

**Field descriptions:**
- `version`: Format version number, `22` (see [Format versions](#format-versions)).
- `feature_source`: (required) How each observation's 2D coordinate is carried
  — `"sift_files"` (a reference into a per-image `.sift` file) or
  `"embedded_patches"` (an inline patch-derived keypoint). A file is wholly one
  mode, though a `sift_files` file carries its coordinates inline in
  `tracks/keypoints_xy` alongside the reference. Any other value is refused. See
  [Observation source](#observation-source).
- `operation`: Type of operation that created this reconstruction
  - `"sfm_solve"`: Structure-from-Motion reconstruction
  - `"transform"`: Geometric transformation of an existing reconstruction
  - `"subset"`: Extracted subset of images from an existing reconstruction
  - `"merge"`: Merged multiple reconstructions into one
  - `"import"`: Imported from an external reconstruction format
- `tool`: Tool that performed the operation
  - For SfM operations: `"colmap"`, `"glomap"`, `"alicevision"`, `"openmvg"`, etc.
  - For manipulation operations: `"sfmtool"`
  - For imports: name of original tool, or `"unknown"`
- `tool_version`: Version string of the tool
- `tool_options`: Tool-specific configuration (key-value pairs, required, use empty object `{}` if none)
- `workspace`: SfM workspace information (embeds `.sfm-workspace.json` content)
  - `absolute_path`: Absolute path to workspace directory (at time of save), or
    empty when none was recorded
  - `relative_path`: Path from `.sfmr` file's directory to workspace (POSIX
    format), or empty when none was recorded. A file in the workspace
    directory itself records `"."`
  - `contents`: Embedded workspace configuration (mirrors `.sfm-workspace.json` content)
    - `feature_tool`: Feature extraction tool used in workspace (e.g. `"colmap"`, `"opencv"`)
    - `feature_type`: The workspace's feature type, which names the tool and any option that changes the output (e.g. `"sift-colmap"`, `"sift-sfmtool"`; see [`../workspace/workspace.md` § File Format](../workspace/workspace.md#file-format)). It is the start of the last component of `feature_prefix_dir`
    - `feature_options`: Feature extraction options (see `.sift` format spec for details)
    - `feature_prefix_dir`: Relative path from each image's parent directory to the features subdirectory (e.g., `"features/sift-colmap-d1245b460906df27ee4730273e0aba41"`). Used to locate `.sift` files.
- There is no `timestamp` key: the write timestamp is stored in
  [`written.json.zst`](#3-write-record-writtenjsonzst), outside the content
  digest.
- `image_count`: Number of registered images in reconstruction
- `point_count`: Number of points (finite points and points at infinity combined)
- `infinity_point_count`: (required) Number of
  points at infinity (rows of `positions_xyzw` with `w = 0`). Derivable from
  the points array, but stored here so a consumer can read the finite/infinity
  split without decompressing that array. Must be
  `0` when no points are at infinity.
- `observation_count`: Total number of 2D-3D correspondences
- `camera_count`: Number of unique camera intrinsics
- `rig_count`: (Optional) Number of rig definitions. Present only when rig data exists.
- `sensor_count`: (Optional) Total sensors across all rigs. Present only when rig data exists.
- `frame_count`: (Optional) Number of frames (temporal instants). Present only when rig data exists.
- `annotation_distance_count`: (Optional, version 17+) Number of physical distances (`>= 1`), named `distance_measurement_count` before version 22. Present if and only if the `annotations/distance/` kind exists. Each kind of [annotation](#10-annotations-optional-version-17) has its own `annotation_<kind>_count` key, present if and only if the kind is.
- `annotation_edge_count`: (Optional, version 21+) Number of edges drawn in the photographs (`>= 1`). Present if and only if the `annotations/edge/` kind exists.

#### The retired `lineage` key

A file may also carry a top-level `lineage` key, an array that version 9 of the
format defined as a record of which earlier contents the file's point rows
came from, and that the format no longer defines. No writer writes it. A file
that carries one is still a valid file:

- **It reads.** A reader skips the key, as it skips any top-level key the
  format does not define, and applies none of its maps. A Point ID whose hash
  only the key named resolves to nothing in that file.
- **It verifies.** `metadata_xxh128` is the digest of the stored
  `metadata.json` bytes, not of metadata parsed and serialised again, so the
  key is inside the stored digest and the file verifies exactly as written.
- **Saving it drops the key.** A writer writes only the keys the format
  defines, so a save of what was read has no `lineage`. Its `metadata_xxh128`
  and `content_xxh128` differ from the original's, and equal those of the same
  reconstruction written with no key.

Retiring the key needed no version change: it was optional from the version
that introduced it, and a current reader treats it the same in every file, by
skipping it ([format-versions.md](format-versions.md#when-a-formats-version-changes)).

**Important**: All paths in the `.sfmr` file (image paths in `images/names.json.zst`, etc.) are **relative to the workspace directory**, not relative to the `.sfmr` file itself. This ensures consistent path resolution regardless of where the `.sfmr` file is located.

#### Workspace Concept and Path Resolution

The workspace is the root directory for an SfM project, containing:
- Images or image directories
- Feature extraction configuration (`.sfm-workspace.json`)
- Optionally, the `.sfmr` reconstruction file(s)

**Why workspace-relative paths?**
1. **Portability**: The `.sfmr` file can be moved or shared independently
2. **Consistency**: All paths resolve the same way regardless of `.sfmr` file location
3. **Workspace context**: Embeds feature extraction settings used for reconstruction

**Path resolution:**
1. When reading a `.sfmr` file, first resolve the workspace location:
   - Try `workspace.relative_path` from `.sfmr` file's directory
   - Fall back to `workspace.absolute_path` if relative path fails
   - Fall back to the nearest directory at or above the `.sfmr` file's
     directory that holds `.sfm-workspace.json` if both fail

   A recorded path fails when the directory it names does not hold
   `.sfm-workspace.json`, whether or not the directory exists.
2. All image paths are then resolved relative to the workspace directory

This is the one statement of the rule: the `.matches` and `.kdf` formats record
a workspace in the same `relative_path` / `absolute_path` shape and find it by
this rule, with their own file in place of the `.sfmr` file. **A reader that
finds no workspace still reads the file**, since a file whose workspace cannot
be found is still a valid file; a consumer that needs the workspace, to open an
image or a `.sift` file, reports its absence.

**An empty `absolute_path` means none was recorded**, and resolution skips that
step; the same holds for an empty `relative_path`. A file meant to travel
between machines, such as one checked into a repository, records
`relative_path` and an empty `absolute_path`, so that its hashed metadata holds
nothing about the machine it was written on.

**Example**:
```
/projects/
├── my_workspace/
│   ├── .sfm-workspace.json
│   ├── frames/
│   │   ├── DSC_0001.JPG
│   │   └── DSC_0002.JPG
│   └── results/
│       └── reconstruction.sfmr
```

If `reconstruction.sfmr` has:
- `workspace.relative_path = ".."`
- `images/names.json.zst = ["frames/DSC_0001.JPG", ...]`

Then image path resolves to: `/projects/my_workspace/frames/DSC_0001.JPG`

If you copy the whole workspace to a different operating system, e.g. Linux to Windows,
the relative paths within the workspace will work. Similarly, if you move a `.sfmr` file within
the workspace, it will still work either falling back to the absolute path or the containing workspace directory.
If you move `reconstruction.sfmr` to `/home/user/reconstruction.sfmr`, which is outside the workspace,
it still finds the workspace because it first fails to resolve the relative path and then uses the absolute path.

### 2. Content Hash (`content_hash.json.zst`)

XXH128 hashes for integrity verification:

```json
{
  "metadata_xxh128": "1234567890abcdef1234567890abcdef",
  "cameras_xxh128": "...",
  "rigs_xxh128": "...",
  "frames_xxh128": "...",
  "images_xxh128": "...",
  "points3d_xxh128": "...",
  "tracks_xxh128": "...",
  "annotations_xxh128": "...",
  "colour_model_xxh128": "...",
  "derived_xxh128": "...",
  "content_xxh128": "..."
}
```

**Field descriptions.** Each section hash covers that section's data files in
lexicographic path order; see [archive-container.md](archive-container.md) for how
a section digest is taken and how the digests combine into `content_xxh128`.
A verifier checks each section hash, then compares the overall digest. The
order in which the section hashes combine into `content_xxh128` is stated once,
in the `content_xxh128` entry below.

- `metadata_xxh128`: Hash of the uncompressed JSON content of `metadata.json.zst`
- `cameras_xxh128`: Hash of the uncompressed JSON content of `cameras/metadata.json.zst`, so it covers each camera's `per_image_adjustments` and `rolling_shutter_scanlines` keys
- `rigs_xxh128`: (Optional) The `rigs/` section hash. Present only when the `rigs/` section exists.
- `frames_xxh128`: (Optional) The `frames/` section hash. Present only when the `frames/` section exists.
- `images_xxh128`: The `images/` section hash. It does not cover the depth statistics and histogram files, which are the `derived/` section. The mode-dependent per-image hash files are included as present: `feature_tool_hashes` + `sift_content_hashes` for a `sift_files` file, or `image_file_hashes` for an `embedded_patches` file. The optional `thumbnails_y_x_rgb` participates only when present, in its lexicographic slot (after `sift_content_hashes`, before `translations_xyz`). The optional per-image intrinsic adjustment columns participate only when present, each in its lexicographic slot: `focal_adjustments` after `feature_tool_hashes` (in an `embedded_patches` file, after `camera_indexes`) and before `image_file_hashes` and `metadata.json`; `principal_point_adjustments_xy` after `names.json` and before `quaternions_wxyz`. The optional per-image radial B-spline correction and rolling-shutter rates participate the same way, `radial_bspline_adjustments` then `rolling_shutter_rates_xyz`, after `quaternions_wxyz` and before `sift_content_hashes` (in an `embedded_patches` file, before `thumbnails_y_x_rgb` and `translations_xyz`). The two image-reading columns (required) take their lexicographic slots: `gradient_structure_tensors_xx_yy_xy` after `focal_adjustments` (after `feature_tool_hashes` in a file without focal adjustments, after `camera_indexes` in an `embedded_patches` file without them) and before `image_file_hashes` and `metadata.json`; `sharpness` after `rolling_shutter_rates_xyz` (after `radial_bspline_adjustments` or `quaternions_wxyz` when those are absent) and before `sift_content_hashes` (in an `embedded_patches` file, before `thumbnails_y_x_rgb` and `translations_xyz`). The `images/metadata.json` bytes, which carry the `has_thumbnails` flag and the readings' `image_to_gray`, are always included, so two files that differ only in whether they carry thumbnails hash differently.
- `points3d_xxh128`: The `points3d/` section hash. Includes the optional per-point arrays — `normals_xyz`, or in a file with the patch frame `underived_normals_xyz` (in its lexicographic slot, after `reprojection_errors`, the last), `normal_confidence`, the constraint triple `point_constraints` / `constraint_distances` / `constraint_reference_images` (in their lexicographic slots: `constraint_distances` and `constraint_reference_images` after `colors_rgb` and before `metadata.json`, `point_constraints` after the patch-frame files and before `positions_xyzw`), the patch-frame files `patch_u_halfvec_xyz`, `patch_v_halfvec_xyz`, `patch_bitmaps_y_x_rgba`, the patch surface's `patch_height_codes_y_x` and `patch_surface_status` (version 18+; in that order, after `patch_bitmaps_y_x_rgba`, or after `normal_confidence` or `metadata.json` when the bitmaps are absent, and before `patch_u_halfvec_xyz`), and `patch_parent_point_indexes` (version 23+; after `patch_height_codes_y_x`, or where that would be, and before `patch_surface_status`) — only when they are present.
- `tracks_xxh128`: The `tracks/` section hash. `feature_indexes` is present for a `sift_files` file and absent for an `embedded_patches` one. `keypoints_xy` participates in either mode (only a version 16 `sift_files` file may lack it) in its lexicographic slot (after `image_indexes`, before `metadata.json`). The optional `observation_confidence` column participates when present, in its lexicographic slot (after `metadata.json`, before `observation_counts`). `reference_observations` participates when present (exactly when `points3d/metadata.json` has `has_uv_frames`), in its lexicographic slot, after `point_indexes`. The patch surface's `patch_visibility_y_x_bits` (version 18+) participates when present, after `observation_counts` and before `plain_bitmap_zncc_deficit` (before `point_indexes` without the observation readings). The eight observation-reading columns participate when `has_observation_readings` is set, each in its lexicographic slot: `blur_matched_bitmap_zncc_deficit` first, before `feature_indexes`; `plain_bitmap_zncc_deficit` after `observation_counts`, before `point_indexes`; and the six `zncc_self_similarity_*` columns last, after `reference_observations`, in the order `cos_view_angle`, `ellipse_axes`, `ellipse_axes_is_at_least`, `ellipse_major_angle`, `tilt_angle`, `zoom`.
- `annotations_xxh128`: (Optional, version 21+) The `annotations/` section hash, over the entries of every kind present in lexicographic path order: `annotations/distance/distances`, `annotations/distance/endpoints_xy`, `annotations/distance/image_indexes`, `annotations/distance/labels.json`, `annotations/distance/metadata.json` and `annotations/distance/units` for the distance kind, then `annotations/edge/image_indexes`, `annotations/edge/labels.json`, `annotations/edge/metadata.json`, `annotations/edge/vertex_counts`, `annotations/edge/vertex_sides_left_right`, `annotations/edge/vertex_tangents_xy` and `annotations/edge/vertices_xy` for the edge kind. Present if and only if the `annotations/` section exists, that is, if at least one kind is present. In a file of version 17 to 21 the distances have a hash of their own instead, `measurements_xxh128` ([Version 21 → Version 22](#version-21--version-22)). It is part of `content_xxh128`: an annotation is stated by the file's author and derived from nothing else in the file, so drawing an edge or adding a distance changes `content_xxh128` and with it the hash prefix of every [Point ID](#point-id-portable-3d-point-references) of the file.
- `colour_model_xxh128`: (version 19+) The `colour_model/` section hash, over its entries in lexicographic path order, thirteen in a file of version 21 or later: `camera_response_covered_levels`, `camera_response_q2`, `camera_response_status`, `camera_vignetting_covered_radii`, `camera_vignetting_rgb_r2_r4_r6`, `image_channel_offset_standard_errors`, `image_channel_offsets_rgb`, `image_exposure_offset_standard_errors`, `image_exposure_offsets`, `image_status`, `metadata.json`, `point_view_direction_coefficients` and `point_view_direction_status`; in a version 20 file, the eleven of them that do not start `point_view_direction_`, and in a version 19 file, the eight of those that do not start `camera_response_`. Present in every file of version 19 or later, and in no older one. It is part of `content_xxh128`: the colour model is fitted from the photographs, which the file does not hold, so the rest of the file does not determine it, and two files that agree in every other section can hold different colour models.
- `derived_xxh128`: (required) The `derived/` section hash, over `depth_statistics.json.zst` then `observed_depth_histogram_counts`. Verified like every other section hash, and **not** part of `content_xxh128`. A file without it is refused.
- `content_xxh128`: The whole-file digest over the section hashes that say what the reconstruction *is*, in the order metadata, cameras, rigs (if present), frames (if present), images, points3d, tracks, annotations (if present), colour model (version 19+). The `derived/` section is excluded (see "Derived data is verified but not identifying").

**Note**: The two top-level entries `content_hash.json.zst` and
`written.json.zst` are outside every section hash and so outside
`content_xxh128`. One of them is the digest itself and the other records the
act of writing; neither is content the digest describes.

#### Derived data is verified but not identifying

The `derived/` section is hashed into `derived_xxh128` and left
out of `content_xxh128`. The two are different questions and the format answers
both:

- **Is this file intact?** Every byte of every section, `derived/` included, is
  covered by a stored section hash that a verifier recomputes and compares.
  A corrupted statistic fails verification exactly as a corrupted pose does.
- **Which reconstruction is this?** `content_xxh128`, over the sections that
  carry the reconstruction itself.

`derived/` holds values computed from the poses, the positions and the tracks,
all of which are hashed elsewhere in the file. They therefore add nothing to the
first question's answer and would distort the second: two files whose other
sections agree hold the same reconstruction whatever their statistics say, and
while the statistics were part of the identity, improving how one of them is
computed renamed every file it touched. Since a point id is
`pt3d_<content hash>_<index>`, that renamed every point id with it.

This also makes the identity cheap to compute for a value in memory, because it
no longer requires redoing the derivation: see
[core/reconstruction](../core/reconstruction/README.md) for what it costs a caller.

**Note**: Per-section metadata files (`images/metadata.json.zst`, `points3d/metadata.json.zst`, `tracks/metadata.json.zst`) are included in their respective section hashes.

**Note**: The `metadata_xxh128` includes the workspace configuration, so changing workspace paths will invalidate the hash. This is intentional - the workspace context is part of the reconstruction's identity.

### 3. Write Record (`written.json.zst`)

(Required.) What is true of the act of writing the file, as against what the
file says about the reconstruction:

```json
{
  "timestamp": "2025-12-21T14:32:15.123456+00:00"
}
```

**Field descriptions:**
- `timestamp`: When the file was written, ISO 8601 with a timezone offset.

Like `content_hash.json.zst`, this entry is **outside every section hash** and
so contributes nothing to `content_xxh128`. That is why it exists. A
reconstruction's hash names the reconstruction, so two saves of one unchanged
value agree on it however far apart they happen, and a value held in memory has
the hash its file will have before anyone decides to write it. Only facts about
the writing belong here; anything the reconstruction asserts about itself,
including `operation`, `tool` and the workspace configuration, stays in
`metadata.json.zst` and stays hashed.

### 4. Cameras (`cameras/metadata.json.zst`)

Array of camera intrinsic parameters:

```json
[
  {
    "model": "PINHOLE",
    "width": 4624,
    "height": 3472,
    "parameters": {
      "focal_length_x": 3454.12,
      "focal_length_y": 3454.12,
      "principal_point_x": 2312.0,
      "principal_point_y": 1736.0
    },
    "per_image_adjustments": ["focal", "principal_point"]
  },
  {
    "model": "OPENCV",
    "width": 1920,
    "height": 1080,
    "parameters": {
      "focal_length_x": 1200.5,
      "focal_length_y": 1200.5,
      "principal_point_x": 960.0,
      "principal_point_y": 540.0,
      "radial_distortion_k1": -0.123,
      "radial_distortion_k2": 0.045,
      "tangential_distortion_p1": 0.001,
      "tangential_distortion_p2": -0.002
    }
  }
]
```

**`per_image_adjustments`** (optional) lists the parts of the
camera's intrinsics that vary per image: `"focal"` when each of its images has
its own focal scale in
[`images/focal_adjustments`](#imagesfocal_adjustmentsnfloat64zst-optional),
`"principal_point"` when each has its own principal-point offset in
[`images/principal_point_adjustments_xy`](#imagesprincipal_point_adjustments_xyn2float64zst-optional),
`"radial_bspline"` when each has its own radial
B-spline correction in
[`images/radial_bspline_adjustments`](#imagesradial_bspline_adjustmentsn2float64zst-optional)
(only on an `SFMTOOL_PINHOLE` camera) and `"rolling_shutter"` when each has its
own rolling-shutter rates in
[`images/rolling_shutter_rates_xyz`](#imagesrolling_shutter_rates_xyzn3float64zst-optional).
It names only those four, each at most once, in that order. An
`EQUIRECTANGULAR` camera lists neither `"focal"` nor `"principal_point"`, since
it has neither. A camera that
varies none has no key. The key is what tells a zero adjustment
that was solved for apart from one that was never enabled; every other
parameter stays the camera's for all its images.

**`rolling_shutter_scanlines`** (optional) is `"ROWS"` or
`"COLUMNS"`: whether the camera's sensor reads its image one row at a time,
the rows one after another down the image, or one column at a time across it.
It is the axis the readout position of the
[rolling-shutter rates](#imagesrolling_shutter_rates_xyzn3float64zst-optional)
is measured along. It is required on a camera that lists `"rolling_shutter"`
and allowed on any other, so that a known setting can be recorded before any
rates are solved. An absent key means the scanlines are not known; it does not
mean `"ROWS"`. Only rows against columns is stored, not the direction the scan
advances in: a scan that advances the other way fits with every rate negated.

**Supported camera models and parameter names:**

| Model | JSON `parameters` keys (in order) | pycolmap |
|-------|-----------------------------------|----------|
| `SIMPLE_PINHOLE` | `focal_length`, `principal_point_x`, `principal_point_y` | f, cx, cy |
| `PINHOLE` | `focal_length_x`, `focal_length_y`, `principal_point_x`, `principal_point_y` | fx, fy, cx, cy |
| `SIMPLE_RADIAL` | `focal_length`, `principal_point_x`, `principal_point_y`, `radial_distortion_k1` | f, cx, cy, k |
| `RADIAL` | `focal_length`, `principal_point_x`, `principal_point_y`, `radial_distortion_k1`, `radial_distortion_k2` | f, cx, cy, k1, k2 |
| `OPENCV` | `focal_length_x`, `focal_length_y`, `principal_point_x`, `principal_point_y`, `radial_distortion_k1`, `radial_distortion_k2`, `tangential_distortion_p1`, `tangential_distortion_p2` | fx, fy, cx, cy, k1, k2, p1, p2 |
| `FULL_OPENCV` | `focal_length_x`, `focal_length_y`, `principal_point_x`, `principal_point_y`, `radial_distortion_k1`, `radial_distortion_k2`, `tangential_distortion_p1`, `tangential_distortion_p2`, `radial_distortion_k3`, `radial_distortion_k4`, `radial_distortion_k5`, `radial_distortion_k6` | fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6 |
| `OPENCV_FISHEYE` | `focal_length_x`, `focal_length_y`, `principal_point_x`, `principal_point_y`, `radial_distortion_k1`, `radial_distortion_k2`, `radial_distortion_k3`, `radial_distortion_k4` | fx, fy, cx, cy, k1, k2, k3, k4 |
| `SIMPLE_RADIAL_FISHEYE` | `focal_length`, `principal_point_x`, `principal_point_y`, `radial_distortion_k1` | f, cx, cy, k |
| `RADIAL_FISHEYE` | `focal_length`, `principal_point_x`, `principal_point_y`, `radial_distortion_k1`, `radial_distortion_k2` | f, cx, cy, k1, k2 |
| `THIN_PRISM_FISHEYE` | `focal_length_x`, `focal_length_y`, `principal_point_x`, `principal_point_y`, `radial_distortion_k1`, `radial_distortion_k2`, `tangential_distortion_p1`, `tangential_distortion_p2`, `radial_distortion_k3`, `radial_distortion_k4`, `thin_prism_sx1`, `thin_prism_sy1` | fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1 |
| `RAD_TAN_THIN_PRISM_FISHEYE` | `focal_length_x`, `focal_length_y`, `principal_point_x`, `principal_point_y`, `radial_distortion_k0`, `radial_distortion_k1`, `radial_distortion_k2`, `radial_distortion_k3`, `radial_distortion_k4`, `radial_distortion_k5`, `tangential_distortion_p0`, `tangential_distortion_p1`, `thin_prism_s0`, `thin_prism_s1`, `thin_prism_s2`, `thin_prism_s3` | fx, fy, cx, cy, k0, k1, k2, k3, k4, k5, p0, p1, s0, s1, s2, s3 |
| `SIMPLE_FISHEYE` | `focal_length`, `principal_point_x`, `principal_point_y` | f, cx, cy |
| `FISHEYE` | `focal_length_x`, `focal_length_y`, `principal_point_x`, `principal_point_y` | fx, fy, cx, cy |
| `EQUIRECTANGULAR` | none: `{}` | w, h: the image width and height |
| `SFMTOOL_FISHEYE` | `focal_length`, `principal_point_x`, `principal_point_y`, `bspline_theta_max`, `bspline_coeff_count`, `bspline_c0` … `bspline_c{N−1}` | — (sfmtool model) |
| `SFMTOOL_PINHOLE` | `focal_length`, `principal_point_x`, `principal_point_y`, `bspline_rho_max`, `bspline_coeff_count`, `bspline_c0` … `bspline_c{N−1}` | — (sfmtool model) |

The "pycolmap" column shows the corresponding short parameter names from COLMAP/pycolmap for reference. The parameter order in the JSON `parameters` object matches the pycolmap parameter array order. Models with a single `focal_length` use the same value for both fx and fy. All fisheye models use equidistant projection.

This table is the authoritative list of models and their parameter keys.

A reader, a writer and a verifier refuse a file with a camera that breaks one
of these rules, naming the camera by its index and the parameter:

- `model` is a name in the table.
- `parameters` holds exactly the model's keys: none is missing, and none is
  added. A spline model's `bspline_c*` keys are the `bspline_coeff_count` ones
  from `bspline_c0` on.
- Every value is finite.
- `focal_length`, `focal_length_x` and `focal_length_y` are greater than 0, as
  is the end of a spline's domain (`bspline_theta_max`, `bspline_rho_max`).
- `bspline_coeff_count` is 0 or a whole number of at least 2.
- An `EQUIRECTANGULAR` camera's `width` and `height` are greater than 0.

A principal point may lie anywhere, outside the image included. A reader
applies the rules to a camera of an older version once it is converted. Of the
files a released sfmtool wrote, those with a focal length that is not positive
break one ([Files with a refused camera](#files-with-a-refused-camera)).

`EQUIRECTANGULAR` is COLMAP's model of that name, which COLMAP has from 4.1: a
panorama of the full 360° × 180° sphere. Longitude, 0 straight ahead and positive
to the right, maps linearly to `x`, `−π` at `0` and `π` at `width`, and
latitude, positive up, to `y`, `π/2` at `0` and `−π/2` at `height`. `width`
and `height` describe the camera whole, so `parameters` is `{}`; no camera of the
model covers part of the sphere. Files of versions 16 to 20 store four values for
it ([Version 20 → Version 21](#version-20--version-21)). COLMAP's two parameters
are the image size
([colmap-interop.md § Camera models](colmap-interop.md#camera-models)).

`SIMPLE_FISHEYE` is COLMAP's model of that name, which COLMAP has from 4.0: the
distortion-free equidistant map `θ = r / f`, carrying `SIMPLE_PINHOLE`'s
parameter list — one focal length in pixels per radian and a principal point,
no distortion coefficients. Both directions of the projection are closed form
and exact at every `θ` up to π. A ray at `θ = π` lands `f·π` from the
principal point, so a point farther than that has no ray. Files of versions 16
to 20 name it `EQUIDISTANT_FISHEYE`
([Version 20 → Version 21](#version-20--version-21)).

`FISHEYE` is COLMAP's model of that name, also from 4.0: `SIMPLE_FISHEYE` with
`PINHOLE`'s parameter list, one focal length for each axis. A ray at incidence
angle `θ` and image azimuth `φ` lands at
`(cx + fx·θ·cos φ, cy + fy·θ·sin φ)`, exact at every `θ` up to π in both
directions. The rays at one angle land on an ellipse, so a point has no ray where
it is outside the one of half-axes `fx·π` and `fy·π`. With `fx = fy` it is the
`SIMPLE_FISHEYE` map, bit for bit. The model is new in version 21
([Version 20 → Version 21](#version-20--version-21)).

`SIMPLE_RADIAL_FISHEYE` with `radial_distortion_k1 = 0` is the map of
`SIMPLE_FISHEYE`.
How a camera crosses to COLMAP and back, and what to do for a COLMAP
before 4.0, is in
[colmap-interop.md § Camera models](colmap-interop.md#camera-models).

`SFMTOOL_FISHEYE` is an sfmtool model: the equidistant
map with a monotone radial spline, `r(θ) = f·(θ + δ(θ))` with
`δ(θ) = Σ cᵢ·Bᵢ(θ)` over a cubic B-spline basis on `[0, bspline_theta_max]`
(see [sfmtool-camera-models.md](sfmtool-camera-models.md)). Its parameter list
is `SIMPLE_FISHEYE`'s plus the spline domain end `bspline_theta_max` in
radians, the coefficient count `bspline_coeff_count`, and a **variable-length**
dimensionless coefficient list `bspline_c0 … bspline_c{N−1}`: the only model
here whose parameter count is not fixed. `bspline_coeff_count` declares `N`, so the
fixed-length head determines the full parameter count; every coefficient index
below the declared count must be present and none at or beyond it, and a
violation is a corrupt parameter map, not a shorter spline. An all-zero (or
absent) spline is exactly the `SIMPLE_FISHEYE` map, bit for bit.

`SFMTOOL_PINHOLE` is that model's perspective sibling: the same
variable-length spline head and the same rules, on a `SIMPLE_PINHOLE` base and
the normalized image-plane radius `ρ = tan θ`, so its domain end is named
`bspline_rho_max` and an all-zero (or absent) spline is exactly the
`SIMPLE_PINHOLE` map, bit for bit.

### 5. Rigs (Optional)

The `rigs/` section stores camera rig definitions — abstract templates describing which sensors
exist and their relative poses. This section is optional; when absent, every camera is treated as
a trivial single-sensor rig with identity `sensor_from_rig` pose (see "Implicit Rig and Frame
Values" below).

The `rigs/` and `frames/` sections must both be present or both be absent. A
reader and a verifier refuse a file that has a `frames/` section and no `rigs/`
section.

Like every other pose in the file, the sensor poses are in the canonical
convention ([Coordinate System Conventions](#coordinate-system-conventions)).

#### `rigs/metadata.json.zst`

```json
{
  "rig_count": 1,
  "sensor_count": 6,
  "rigs": [
    {
      "name": "cubemap_rig",
      "sensor_count": 6,
      "sensor_offset": 0,
      "ref_sensor_name": "front",
      "sensor_names": ["front", "right", "back", "left", "top", "bottom"]
    }
  ]
}
```

**Field descriptions:**
- `rig_count`: Number of rig definitions
- `sensor_count`: Total sensors across all rigs (sum of per-rig sensor counts)
- `rigs`: Array of rig definitions
  - `name`: Human-readable rig name (informational only)
  - `sensor_count`: Number of sensors in this rig
  - `sensor_offset`: Starting index into the sensor arrays for this rig's sensors
  - `ref_sensor_name`: Name of the reference sensor (must match an entry in `sensor_names`).
    The reference sensor has an identity `sensor_from_rig` pose.
  - `sensor_names`: Array of human-readable sensor names (one per sensor in this rig).
    When no meaningful names exist, use `"sensor0"`, `"sensor1"`, etc.

#### `rigs/sensor_camera_indexes.{S}.uint32.zst`

- **Shape**: `(S,)` where S = total sensor_count across all rigs
- **Data type**: `uint32` (little-endian)
- Maps each sensor to a camera intrinsics index (into `cameras/metadata.json.zst`).
  Multiple sensors can share the same camera intrinsics.

#### `rigs/sensor_quaternions_wxyz.{S}.4.float64.zst`

- **Shape**: `(S, 4)` where S = sensor_count
- **Data type**: `float64` (little-endian)
- `sensor_from_rig` rotation for each sensor as a WXYZ unit quaternion.
  The rig coordinate frame is defined by the reference sensor, so this rotation
  expresses each sensor's orientation relative to the reference sensor.
  The reference sensor has quaternion `[1, 0, 0, 0]` (identity).
  Both the rig frame and each sensor frame are camera frames in the canonical
  convention (−Z forward, +Y up); see
  [Coordinate System Conventions](#coordinate-system-conventions).
- **Constraint**: every component is finite, and each quaternion's Euclidean
  norm differs from 1 by at most `1e-6`.

#### `rigs/sensor_translations_xyz.{S}.3.float64.zst`

- **Shape**: `(S, 3)` where S = sensor_count
- **Data type**: `float64` (little-endian)
- `sensor_from_rig` translation for each sensor, expressing each sensor's
  position relative to the reference sensor in the rig coordinate frame.
  The reference sensor has translation `[0, 0, 0]`.
- **Constraint**: every component is finite.

### 6. Frames (Optional)

The `frames/` section stores frame instances — temporal groupings that say "these images were
captured at the same instant by this rig." This section is optional and must be present if and
only if the `rigs/` section is present.

#### `frames/metadata.json.zst`

```json
{
  "frame_count": 17
}
```

#### `frames/rig_indexes.{F}.uint32.zst`

- **Shape**: `(F,)` where F = frame_count
- **Data type**: `uint32` (little-endian)
- Maps each frame to a rig definition index (into `rigs/metadata.json.zst` rigs array)

#### `frames/image_sensor_indexes.{N}.uint32.zst`

- **Shape**: `(N,)` where N = image_count
- **Data type**: `uint32` (little-endian)
- For each image, the global sensor index that captured it.
  This determines both the camera intrinsics (via `sensor_camera_indexes`)
  and the relative pose within the rig (via `sensor_quaternions_wxyz`/`sensor_translations_xyz`).

#### `frames/image_frame_indexes.{N}.uint32.zst`

- **Shape**: `(N,)` where N = image_count
- **Data type**: `uint32` (little-endian)
- For each image, the frame index it belongs to. All images in the same frame were captured
  simultaneously by the same rig instance.

#### Partial Frames

A frame must contain at least one image but may have fewer images than the rig has sensors.
This arises naturally in practice — for example, blurry images removed during preprocessing, or
images that the SfM solver failed to register. The per-image mapping handles this without sentinel
values: missing sensors simply have no image entry for that frame.

#### Pose Semantics with Rigs

When rigs are present, individual image poses stored in `images/quaternions_wxyz` and
`images/translations_xyz` continue to represent the full `sensor_from_world` transformation.
The rig-from-world pose for a frame can be derived:

```
sensor_from_world = sensor_from_rig * rig_from_world
rig_from_world = inverse(sensor_from_rig) * sensor_from_world
```

This means:
- **Readers that don't understand rigs** can still use per-image poses directly (backward compatible)
- **Rig-aware readers** can recover frame poses and verify rig constraints
- The reference sensor always has identity `sensor_from_rig`, so the frame's `rig_from_world`
  equals the per-image pose of the reference sensor's image in that frame

#### Implicit Rig and Frame Values

The `rigs/` and `frames/` sections are **optional**. When absent, the implicit equivalent values
are well-defined so readers can treat every `.sfmr` file uniformly:

For a reconstruction with `C` cameras and `N` images, omitting `rigs/` and `frames/` is
equivalent to writing:

- **`rig_count`** = `C`, **`sensor_count`** = `C`
- Rig `i` (for `i` in `0..C`) has `sensor_count=1`, `sensor_offset=i`, `ref_sensor_name="sensor0"`, `sensor_names=["sensor0"]`
- `sensor_camera_indexes[i]` = `i`
- `sensor_quaternions_wxyz[i]` = `[1, 0, 0, 0]` (identity)
- `sensor_translations_xyz[i]` = `[0, 0, 0]`
- **`frame_count`** = `N`
- `rig_indexes[j]` = `camera_indexes[j]` (for `j` in `0..N`)
- `image_sensor_indexes[j]` = `camera_indexes[j]`
- `image_frame_indexes[j]` = `j`

When both sections are present, `images/camera_indexes` and `rigs/sensor_camera_indexes`
must be consistent (i.e., `camera_indexes[j]` = `sensor_camera_indexes[image_sensor_indexes[j]]`).

### 7. Images

#### `images/metadata.json.zst`

```json
{
  "image_count": 18,
  "has_thumbnails": true,
  "thumbnail_size": 128,
  "image_to_gray": { "formula": "0.2126*R + 0.7152*G + 0.0722*B", "quantize_bits": 8 }
}
```

- `image_count`: The number of images, which must equal the top-level
  `image_count`.
- `has_thumbnails`: (required) Whether
  `images/thumbnails_y_x_rgb.{N}.128.128.3.uint8.zst` is present, `true` or
  `false`. A reader and a verifier refuse a file without the key, unlike the
  flags in `points3d/metadata.json`, where a missing flag means absent.
- `thumbnail_size`: `128` when `has_thumbnails` is `true`, and `null` when it is
  `false`. It restates the edge fixed by the entry name rather than
  parameterising it (see below).
- `image_to_gray`: (required) The grey conversion the image readings were
  computed through, defined in [`image_to_gray`](#image_to_gray).

#### `images/names.json.zst`

Array of image names, one per image: each image's path **relative to the
workspace directory**, with `/` between its components. An image appears in
a file once, so no two entries are the same name:

```json
[
  "frames/DSC_0001.JPG",
  "frames/DSC_0002.JPG",
  "frames/DSC_0003.JPG"
]
```

**Note**: All image paths are relative to the workspace directory specified in `metadata.workspace.absolute_path` or `metadata.workspace.relative_path`, not relative to the `.sfmr` file location.

**Every entry is an image name**, and the writer refuses a value, and the
reader and the verifier a file, that holds anything else, with an error naming
the entry's index and the entry. An image name:

- is not empty;
- separates its components with `/` and holds no `\`;
- does not start with `/`, so it is not absolute and has no UNC prefix
  (`//server/share`);
- does not start with an ASCII letter followed by `:`, a Windows drive prefix
  (`C:`, `C:/x.jpg`, `C:x.jpg`);
- has no empty component, so no leading, trailing or doubled `/`, and no
  component that is `.` or `..`;
- holds no control character (Unicode category `Cc`: U+0000 to U+001F and
  U+007F to U+009F).

The rule is what lets a reader join a name to the workspace directory on any
platform and know the result names a file inside the workspace: a `..`
component or an absolute or drive-prefixed name would name a file outside it,
and a `\` is a separator on Windows and a file-name character elsewhere, so it
would name different files on different platforms. A control character is
refused because an operating system ends a path at U+0000 and Windows refuses
U+0001 to U+001F in a file name. Nothing else is refused: a colon after the
start, a space or a non-ASCII character is part of a valid file name on at
least one platform and stays inside the workspace on all of them. Win32 path
handling drops the trailing dots and spaces of a component, so `a./x.jpg` and
`a/x.jpg` name one file on Windows, but it never turns a component such as
`.. ` or `...` into a parent reference, so such names are not refused either.
The rule checks a name and does not change it; a writer that builds names from
platform paths writes them with `/` itself.

**No entry repeats another.** The writer refuses a value, and the reader and
the verifier a file, in which two entries are the same name, with an error
naming the later entry's index, the name, and the index of the earlier one.
Names compare as they are stored, so `A.jpg` and `a.jpg`, or `f_1.jpg` and
`f_01.jpg`, are different names. Each image is one photograph, and a reader
finds an image by its name, as the viewer follows a photograph across a
renumbering by it and a merge or an alignment pairs the images of two
reconstructions by it; two images of one name would leave that lookup two
answers. The rule took no version change, as the image name rule above took
none: a reader of an earlier version reads a file that follows it unchanged
([format-versions.md § Refusing a file that breaks a rule](format-versions.md#refusing-a-file-that-breaks-a-rule)).
[Files with refused image names](#files-with-refused-image-names) says which
releases could write such a file, and what to do with one.

The [`.matches`](matches-file-format.md#imagesnamesjsonzst) and
[`.kdf`](kdf-file-format.md#sift-references-and-descriptor-origins) formats
apply both rules to their own image lists.

#### `images/camera_indexes.{N}.uint32.zst`

Binary array mapping each image to its camera:

- **Shape**: `(N,)` where N = image_count
- **Data type**: `uint32` (little-endian)
- **Format**: Index into cameras array
- **Example**: `[0, 0, 0, 1, 1, 1]` (first 3 images use camera 0, next 3 use camera 1)

An image is read through its camera's intrinsics, with the image's
**intrinsic adjustment** applied where its camera lists a parameter in
`per_image_adjustments`: the columns below. An image whose
camera lists nothing is read through the camera exactly.

#### Per-image intrinsic adjustments (Optional)

An image `i` taken through camera `c` (width `w`, height `h`, focal `f`, or `fx`
and `fy` on a two-focal model, principal point `(cx, cy)`) is read through the
camera's model and distortion with

```
f_i  = f  · (1 + s_i)          (fx and fy both, on a two-focal model)
cx_i = cx + a_x,i · m
cy_i = cy + a_y,i · m          where m = min(w, h)
```

and nothing else changed. `s_i` is the image's focal scale and `[a_x,i, a_y,i]`
its principal-point offset, both stored relative so that they mean the same
after a camera is resized: the offset is in the **short-side unit** `m`, the
image's shorter side in pixels, on both axes, so that one offset means the same
number of pixels in x and in y. In every model the distortion is applied in
normalised coordinates before the focal and principal point are, so the
distortion centre moves with the principal point. The adjustments exist for a
lens whose focal and principal point move a little between photographs: a phone
camera's autofocus changes its focal with the focus distance, and its optical
image stabilisation shifts the lens sideways
([bundle-adjustment-measurements.md](../core/geometry/bundle-adjustment-measurements.md#per-image-intrinsic-adjustments)).
A camera lists a parameter in its
[`per_image_adjustments`](#4-cameras-camerasmetadatajsonzst) when its images
carry their own values of it; every image of a camera that does not list it
reads the camera's own value.

**Why a relative focal scale.** The scale is dimensionless, so it means the
same at any resolution: a camera resized by a factor `k` has its focal
multiplied by `k`, and `f_i` follows with `s_i` unchanged. A proxy workflow can
therefore solve on low-resolution copies of the photographs, switch to the
originals by resizing the shared camera, and keep every adjustment as it is.
`(1 + s)` was chosen over `exp(s)` because the stored number then reads directly
as "this image's focal is 1.3% longer", and because over the 1 to 2% range the
adjustments take the two differ by less than `s²/2`, 0.02% at most. The one
thing `exp(s)` gives that `(1 + s)` does not, a focal that cannot reach zero, is
the rule below that a focal adjustment is above `−1`. On a two-focal model
the one scale moves `fx` and `fy` together, which keeps the aspect ratio the shared camera holds.

**Why a fraction of the short side, on both axes.** A resize maps a pixel
coordinate as `x' = x·w'/w` and `y' = y·h'/h`, exactly under the pixel
convention ([Pixel space](#pixel-space)). Under a uniform resize by `k`, which
is what a proxy workflow does, `m` becomes `k·m` and every offset `a·m` scales
with the image, so the stored fractions carry over unchanged. A resize whose
rounding changes the aspect ratio slightly (2040×1536 to 408×307, a fifth with
the height rounded) scales x by 0.2 and y by 307/1536 ≈ 0.1999, and an offset in
the short-side unit is then off by that difference, under 0.1% of itself;
fractions of the width in x and of the height in y would have been exact there.
The short-side unit is chosen anyway because it is the same length in x and y: a
stabilised lens that shifts sideways by some distance on the sensor moves the
principal point by the same number of pixels whichever way it moves, and the
stored offset says the same number on both axes, so one isotropic prior width
in the stored unit is one isotropic width in pixels. It is not a fraction of the
focal, because the focal can itself be released, per camera and per image, and
an offset that changed in pixels whenever the focal moved would couple two
parameters a solve should keep apart. Not the diagonal or the long side either,
which would make the offsets of a wide image look smaller than those of a
square one with the same sensor height.

**Rejected: one camera entry per image.** A reconstruction can give every image its own camera entry, which also lets
each image's focal and principal point differ. But each image would then carry
its own unshared copy of the distortion, and a bundle adjustment releasing the
distortion would solve one spline per image, each from that image's
observations alone. The distortion is the part of the lens the images do share,
and the part that needs observations from many images to reach the edge of the
field. The adjustment keeps it shared and lets only the parameters that do
vary move per image.

**The radial B-spline correction and the rolling shutter.** An
`SFMTOOL_PINHOLE` camera's images can also each have their own change to the
radial distortion, for distortion that changes with the focus distance, and
each image of any camera its own rolling-shutter rates, for the image
distortion a sensor that reads its scanlines one after another records when the
camera turns during the readout. With `(x, y) = (Px, Py)/(−Pz)` a point's
normalised coordinates in the camera frame (+X right, +Y up), in **focal
units** (a pixel offset from the principal point divided by the focal, the
tangent of the angle off the axis), `ρ = √(x² + y²)`,
and `f_i`, `(cx_i, cy_i)` the image's focal and principal point after its focal
scale and principal-point offset, image `i` maps a point to a pixel in three
steps. The map is that of an `SFMTOOL_PINHOLE` camera. The format lets a camera
of any model list `"rolling_shutter"`, but this format defines what the rates
mean on `SFMTOOL_PINHOLE` alone: the tangent-plane velocity below does not
carry over to a camera whose field reaches 90°, such as an `SFMTOOL_FISHEYE`
one. So only the images of an `SFMTOOL_PINHOLE` camera carry non-zero rates,
one of the validity rules below: a camera of another model may list
`"rolling_shutter"` and carry a scanlines setting, but its images' rates are
zero. Whether the fisheye gets a form of its own is an open question
([../core/camera/sfmtool-pinhole-kernels.md § Open
questions](../core/camera/sfmtool-pinhole-kernels.md#open-questions)).

```
1. radial:   (x_d, y_d) = (x, y) · (ρ + δ(ρ) + Δδ_i(ρ)) / ρ
             Δδ_i(ρ)    = e_0·B0(ρ) + e_1·B1(ρ)
             B0 = 3τ²(1 − τ),  B1 = τ³,  τ = ρ/ρ_max          (0 ≤ ρ ≤ ρ_max)
             Δδ_i(ρ)    = e_1 + 3(e_1 − e_0)·(ρ − ρ_max)/ρ_max (ρ > ρ_max)
2. rolling:  t = −f_i·y_d/m  (ROWS)      t = f_i·x_d/m  (COLUMNS),   m = min(w, h)
             x_r = x_d + t·( ωy·(1 + x²) − ωx·x·y + ωz·y)
             y_r = y_d + t·(−ωx·(1 + y²) + ωy·x·y − ωz·x)
3. pixels:   u = cx_i + f_i·x_r,   v = cy_i − f_i·y_r
```

`δ` is the camera's own radial spline on `[0, ρ_max]`, `ρ_max` being its
`bspline_rho_max`. `B0` and `B1` are its centre-anchored cubic basis with the
minimum two coefficients, so the correction `[e_0, e_1]` has no constant and no
linear part and does not overlap the focal scale; `e_1` is its value at
`ρ_max`, and past `ρ_max` it continues along its end tangent as the camera's
spline does. The readout position `t` is the pixel distance of the point's
scanline from the principal point's scanline, in short-side units, measured
before the rolling-shutter step, and the scanlines are the camera's
`rolling_shutter_scanlines`. The rates `[ωx, ωy, ωz]` are the camera's angular
velocity in the camera frame times the time to read one short side of
scanlines: radians of rotation per short side of readout, not radians per
second, since the images cannot tell the readout time apart from the rotation.
The image's stored pose is the camera's pose when the principal point's
scanline was read. With both fields zero each step is the identity and the map
is the one above.

The rolling-shutter step adds `t·ṗ`, where `ṗ = (ẋ, ẏ)` is the image-plane
velocity of a fixed point under a rotation of the camera with angular velocity
`ω`: the point's camera coordinates change as `Ṗ = −ω × P`, and differentiating
`(Px, Py)/(−Pz)` gives the two bracketed terms of step 2. With `τ` the time
between two scanlines, a pixel at readout position `t` is read `t·m·τ` after the
principal point's scanline, so its displacement is `t·m·τ·ṗ(ω_true)` for the
camera's true angular velocity `ω_true`; `ṗ` is linear in `ω`, so the stored
rates are `ω = ω_true·m·τ`. For `ROWS` on a landscape sensor the short side is
the frame's height, so `ω` is the camera's rotation, in radians, during the
readout of one frame: an `ωx` of 2·10⁻³ is about 2 mrad (0.11°), and a known
frame readout time `T` converts it to radians per second as `ω/T`, so
`T = 20 ms` gives 0.1 rad/s. A uniform resize by `k` multiplies `m` by `k` and
divides `τ` by `k`, so it leaves the rates unchanged, and the readout position
counts pixels, so an image's own focal scale does not change what its rates
mean. Only whether the scanlines are rows or columns is stored, not the
direction the scan advances in: a scan that advances the other way (rows read
bottom to top, columns right to left) is the same map with every rate negated.
The velocity is read at the undistorted point and `t` at the distorted one, as
step 2 writes them, which leaves out only second-order terms of the physical
readout, and the stored values mean the map exactly as written. Translation of
the camera during the readout is not part of the map, since the image motion it
causes depends on each point's depth.

A writer keeps each image's rolling-shutter step injective over its image, as
it keeps the radial map monotone, and a reader does not check either: for rates
of the size a real readout gives, about 10⁻³, the step's Jacobian
`I + ∂(t·ṗ)/∂(x_d, y_d)` is within about 10⁻³ of the identity.

**Units of the per-image adjustments.** Each per-image adjustment is stored in a
unit that means the same at any resolution, so a uniform camera resize (which
scales the camera's focal and principal point with the image) leaves every
stored value unchanged. The four units are not the same, on purpose:

| Term | Unit | Why |
|---|---|---|
| focal scale `s` | dimensionless: the image's focal is its camera's times `1 + s` | a scale of the focal is a ratio, so it is the same at any resolution and reads directly as "this image's focal is 1.3% longer" |
| principal-point offset `a` | a fraction of the image's short side, `min(width, height)`, the same unit on both axes: the image's principal point is its camera's plus `a·min(width, height)` | it moves the pixel grid after the focal is applied, so it is measured across the image; the short side is one length in x and y, so one offset means the same number of pixels whichever way the lens shifts; it is not a fraction of the focal, which the solve can release, so that an offset does not change in pixels when the focal moves |
| radial B-spline correction `e` | units of `ρ`, the radius in focal units, on the spline's domain `[0, bspline_rho_max]` | it is added to the camera's `δ`, which is in units of `ρ`, before the focal is applied; `e_1` is the correction's value at `ρ_max` |
| rolling-shutter rates `ω` | radians of rotation per short side of readout: the camera's angular velocity in the `.sfmr` camera frame times the time to read `min(width, height)` scanlines; the readout position `t` is the pixel distance from the principal point's scanline in short-side units | a sensor reads its scanlines, which are pixel rows or columns, at a fixed time per scanline, so the time a pixel is read follows its pixel distance, and the readout position is measured across the image like the principal-point offset; the focal then drops out of the rates, and a uniform resize scales the scanline count and the time per scanline inversely; with `t` in focal units the stored rate would be the angular velocity times `f_i` times the time per scanline, so each image's own focal scale (focus breathing) would change what its stored rates mean. The rates are not radians per second: the images cannot tell the readout time apart from the rotation |

The units mean that values of different terms cannot be compared as
numbers. On a 2040×1536 image with a 1447.8 px focal read by rows, a rate `ωx`
of 2·10⁻³ moves the centre of the bottom edge by about 1.9 px (`t ≈ 0.5`,
`y ≈ −0.53`, so `t·ωx·(1 + y²)·f ≈ 0.5 × 2·10⁻³ × 1.28 × 1447.8`), while a
principal-point offset of 0.0131 of the short side is about 20 px.

The columns are each present exactly when at least one camera lists its
parameter in [`per_image_adjustments`](#4-cameras-camerasmetadatajsonzst), and
a reader refuses a file that breaks any of these rules:

- a column is present exactly when some camera lists its parameter;
- a row whose image's camera does not list the parameter holds exactly `0` (a
  writer writes `+0.0`);
- every value is finite, and every focal adjustment is above `−1`;
- `per_image_adjustments` names only `"focal"`, `"principal_point"`,
  `"radial_bspline"` and `"rolling_shutter"`, each at most once, in that order;
- only an `SFMTOOL_PINHOLE` camera lists `"radial_bspline"`, and a camera that
  lists `"rolling_shutter"` has a `rolling_shutter_scanlines` setting, which is
  `"ROWS"` or `"COLUMNS"`;
- a rolling-shutter row of an image whose camera is not `SFMTOOL_PINHOLE`
  holds exactly `0`.

The last rule came with no version change. Since the rates were added in
version 14, every writer that builds the file from a reconstruction has
refused rates on any other model, so only a file built column by column can
break the rule, and a reader that does not check it misreads no file that
keeps it.

A consumer of the file holds to two rules:

- **Apply the formulas.** A reader that maps points through an image's camera
  maps them through the camera with the image's adjustments applied as the
  formulas above give them: its focal scale and principal-point offset, and,
  on an `SFMTOOL_PINHOLE` camera, its radial correction and rolling-shutter
  rates. The camera without them is the camera of an image only where every
  adjustment of that image is zero.
- **Convert without dropping them.** A writer that converts the file to
  another format writes each image's focal and principal point with the
  image's adjustments applied. Where the target format has no per-image
  intrinsics, it writes a camera of its own for each image of a camera whose
  images carry a non-zero focal scale or principal-point offset, that image's
  camera with its adjustments applied, and writes every other camera once.
  Where the target format cannot hold an image's adjustments, such as a
  radial correction or rolling-shutter rates, or a camera written once per
  image where the target needs one camera, the writer refuses the file before
  it writes anything, naming the camera and what the target cannot hold,
  rather than drop them.

##### `images/focal_adjustments.{N}.float64.zst` (Optional)

- **Shape**: `(N,)` where N = image_count
- **Data type**: `float64` (little-endian), the type of the poses, so a solved
  adjustment round-trips exactly
- **Format**: `s_i`, the image's focal scale: its focal is its camera's times
  `1 + s_i`. Above `−1`.

##### `images/principal_point_adjustments_xy.{N}.2.float64.zst` (Optional)

- **Shape**: `(N, 2)` where N = image_count
- **Data type**: `float64` (little-endian)
- **Format**: `[a_x,i, a_y,i]` in the short-side unit: the image's principal
  point is its camera's plus `a_x,i·m` in x and `a_y,i·m` in y, where
  `m = min(width, height)` of the image's camera

##### `images/radial_bspline_adjustments.{N}.2.float64.zst` (Optional)

- **Shape**: `(N, 2)` where N = image_count
- **Data type**: `float64` (little-endian)
- **Format**: `[e_0, e_1]`, the image's radial correction's coefficients in its
  camera's two-coefficient B-spline basis, in units of `ρ`; added to the
  camera's spline for that image. Only an `SFMTOOL_PINHOLE` camera lists
  `"radial_bspline"`.

##### `images/rolling_shutter_rates_xyz.{N}.3.float64.zst` (Optional)

- **Shape**: `(N, 3)` where N = image_count
- **Data type**: `float64` (little-endian)
- **Format**: `[ωx, ωy, ωz]`, the camera's angular velocity in the `.sfmr`
  camera frame (+X right, +Y up, looking down −Z) times the time to read one
  short side of scanlines, in radians of rotation per short side of readout,
  along the axis its camera's `rolling_shutter_scanlines` names

#### `images/quaternions_wxyz.{N}.4.float64.zst`

Camera rotation quaternions in WXYZ format:

- **Shape**: `(N, 4)` where N = image_count
- **Data type**: `float64` (little-endian)
- **Format**: [w, x, y, z] quaternion components (unit quaternions)
- **Convention**: World-to-camera rotation (world point → camera point). The
  camera frame follows the
  [Coordinate System Conventions](#coordinate-system-conventions): the camera
  looks down **−Z** with **+X right, +Y up**.

#### `images/translations_xyz.{N}.3.float64.zst`

Camera translation vectors:

- **Shape**: `(N, 3)` where N = image_count
- **Data type**: `float64` (little-endian)
- **Format**: [x, y, z] translation vector
- **Convention**: World-to-camera translation (from world coordinates to
  camera coordinates): `p_cam = R · p_world + t`, so the camera center in
  world space is `C = −Rᵀ · t`.

#### `images/feature_tool_hashes.{N}.uint128.zst` (sift_files only)

XXH128 hashes identifying feature extraction tool:

- **Shape**: `(N,)` where N = image_count
- **Data type**: `uint128` (16 bytes per hash, [most significant byte first](archive-container.md#entry-names-encode-shape-and-type))
- **Format**: Hash of feature tool metadata (tool name + options)
- **Purpose**: Links to specific .sift file version
- **Presence**: present in `sift_files` files; **absent** in `embedded_patches`
  files (there is no `.sift` to link to).

#### `images/sift_content_hashes.{N}.uint128.zst` (sift_files only)

XXH128 hashes of feature file contents:

- **Shape**: `(N,)` where N = image_count
- **Data type**: `uint128` (16 bytes per hash, [most significant byte first](archive-container.md#entry-names-encode-shape-and-type))
- **Format**: Hash of .sift file content
- **Purpose**: Tells whether a `.sift` file is the one the reconstruction was
  built from
- **Presence**: present in `sift_files` files; **absent** in `embedded_patches`
  files.

The feature indexes of the tracks are rows of the `.sift` files these hashes
name. In another extraction of the same photograph they are other features. So
a reader that looks a feature up by its index first compares the content hash
stored in the `.sift` file with the image's entry here. A file with another
hash is not the one the reconstruction was built from, and is treated as a
missing one: a command that needs it stops with an error that names it, and a
reader that can do without it leaves its features out. No value is exempt: an
all-zero entry matches no file. In `sfmtool-core` the check is
`SfmrReconstruction::checked_sift_path`
([`reconstruction/data.rs`](../../crates/sfmtool-core/src/reconstruction/data.rs)),
in Python `checked_sift_path`
([`sift/file.py`](../../src/sfmtool/sift/file.py)). Each reads the file's
stored hash and does not hash its content. A reader that takes the keypoints
from `tracks/keypoints_xy` opens no `.sift` file.

#### `images/image_file_hashes.{N}.uint128.zst` (embedded_patches only)

XXH128 hashes of the source image file bytes — the direct image-identity hash
that substitutes for the `.sift`-mediated link when there is no `.sift`:

- **Shape**: `(N,)` where N = image_count
- **Data type**: `uint128` (16 bytes per hash, [most significant byte first](archive-container.md#entry-names-encode-shape-and-type))
- **Format**: XXH128 of the source image file bytes for `images[i]`, encoded as
  16 bytes most significant first — the same encoding as `sift_content_hashes`. This is
  the same value the image's `.sift` records in its `image_file_xxh128` metadata
  field (see `specs/formats/sift-file-format.md`), where it is a hex string; a
  producer converting from `.sift` files decodes that hex to the 16-byte form,
  while one working directly from images computes the XXH128 over the image bytes.
- **Purpose**: verifies that an `images/names[i]` path still resolves to the same
  image the reconstruction was built from, with no `.sift` companion required.
- **Presence**: present only in `embedded_patches` files. In `sift_files` files
  the hash remains reachable through `sift_content_hashes` → `.sift` →
  `image_file_xxh128`, so it is absent there.

#### `images/thumbnails_y_x_rgb.{N}.128.128.3.uint8.zst` (Optional)

Downscaled preview thumbnails for each image, embedded directly in the file.
Present exactly when `images/metadata.json`'s `has_thumbnails` is `true`:

- **Shape**: `(N, 128, 128, 3)` where N = image_count
- **Data type**: `uint8` (little-endian)
- **Format**: Row-major RGB data. For each image, 128 rows of 128 pixels, each pixel 3 bytes [R, G, B] in range [0, 255]
- **Dimension order**: `(image_index, y, x, channel)` — y is the row (top-to-bottom), x is the column (left-to-right)
- **Size**: Fixed 128×128 square, regardless of the source image aspect ratio. Source images are resized to fill the square (stretching if non-square). Consumers restore the correct aspect ratio at display time using the camera intrinsics width/height
- **Resize method**: Area averaging, each output pixel the coverage-weighted
  mean of the source pixels under it. A conforming writer resizes by area
  averaging, never by bilinear interpolation, so a reader that compares a row
  against its own resize must use area averaging.
- **Purpose**: In a file that carries the column, enables instant thumbnail display in viewers without requiring access to the workspace source images. A file that omits it has traded that convenience for size.
- **Source**: In a file that carries the column, a producer that reads `.sift` files copies each image's `thumbnail_y_x_rgb.128.128.3.uint8.zst` during `.sfmr` creation, avoiding re-reading and re-downscaling the source images. A producer that builds the rows from the photographs decodes each one without applying its orientation tag and resizes it by the method above; with the same resize implementation the `.sift` writer used, that gives the same bytes the `.sift` holds.

What the column's presence asserts:

- **The column is whole or absent.** There is no per-image presence. A writer
  either stores a row for every image or stores no entry at all.
- **A present row is a downscale of the image it names.** Row `i` is the source
  photograph `images[i]` resized to 128 x 128 by area averaging, stretched to
  the square. A writer that cannot produce that row for some image (the
  photograph is missing, or cannot be decoded) writes no entry. It never stores
  a placeholder, because a flat or zero row in a present column would assert
  that the photograph looks like that.
- **Absence asserts nothing about the images.** A file without thumbnails is a
  complete reconstruction. A consumer that wants previews builds them from the
  photographs, which the workspace-relative `images/names` locate.

The thumbnails are part of the reconstruction's identity (`content_xxh128`),
not of the unidentifying `derived/` section: `derived/` holds values
recomputable from the other sections of the file, and thumbnails are
recomputable only from files outside it.

The thumbnail edge is **fixed by the format at 128**, not a per-file parameter.
It is part of the entry's own name
(`images/thumbnails_y_x_rgb.{N}.128.128.3.uint8.zst`), so a reader locates the
entry by a string that already embeds the size; there is no way to store a
different edge and still be found. Changing it would be an on-disk format
change that makes existing files unreadable, and would have to be versioned as
one.

The `thumbnail_size` field in `images/metadata.json.zst` therefore restates the
fixed value rather than parameterising it. A reader may cross-check it, but must
not treat a different value as a description of the data it is about to read —
the entry name is authoritative.

A producer that copies thumbnails from `.sift` files relies on the `.sift`
thumbnail edge being the same 128; the two formats fix the same value.

#### Image readings

Some frames of a hand-held capture are blurred, by focus or by the camera
moving during the exposure. A file records two readings of
every image that let a reader rank its images by blur without the images: a
**sharpness**, the variance of the Laplacian of a grey copy of the image
reduced to a long side of 480 pixels, and a **gradient structure tensor**, the
mean products of that copy's horizontal and vertical gradients. They are two
required columns, and the grey conversion both were computed through is the
required `image_to_gray` key of `images/metadata.json`.

The readings are for comparing the images of one reconstruction with each
other. They depend on what the scene holds (a frame that is mostly plain wall
has a low sharpness however well it is focused), so they are not comparable
between reconstructions of different scenes, and the format gives no threshold
for either. A `.sfmr` file records no choice of images made by these readings
and no named image list.

##### `images/sharpness.{N}.float16.zst`

- **Shape**: `(N,)` where N = image_count
- **Data type**: `float16` (little-endian)
- **Format**: image `i`'s sharpness, the population variance of the Laplacian
  over the interior of its [reading image](#the-reading-image), in grey units
  squared ([Sharpness](#sharpness)). Finite and not negative.
- **Required**, in both feature sources.

##### `images/gradient_structure_tensors_xx_yy_xy.{N}.3.float32.zst`

- **Shape**: `(N, 3)` where N = image_count
- **Data type**: `float32` (little-endian)
- **Format**: image `i`'s `[Exx, Eyy, Exy]`, the means over the interior of its
  reading image of `Gx²`, `Gy²` and `Gx·Gy`, with `Gx` and `Gy` the 3 × 3
  Sobel derivatives divided by 8, `x` to the right and `y` down
  ([Gradient structure tensor](#gradient-structure-tensor)). Not normalised.
  Finite; `Exx` and `Eyy` not negative.
- **Required**, in both feature sources.

Each value is computed in single precision, as the sections below define. A
writer stores the tensor as it is, a `float32`, and stores the sharpness
rounded to the nearest `float16`, ties to even; it refuses a sharpness above
65,504, the largest `float16`, which the definition's bound of 16 rules out.

##### `image_to_gray`

`images/metadata.json`'s `image_to_gray` key holds the conversion from an
image's colour samples to the grey samples both columns were computed from:

```json
"image_to_gray": { "formula": "0.2126*R + 0.7152*G + 0.0722*B", "quantize_bits": 8 }
```

* `formula` (string, required): an arithmetic expression whose value is the
  grey sample, before any rounding.
* `quantize_bits` (integer from 1 to 16, optional): when present, the formula's
  value is rounded to this many bits over `[0, 1]`. When absent, the formula's
  value is the grey sample as it is.

No other key is defined. One conversion covers every row of the file, because
readings computed through different conversions are in different grey units
and do not compare. The key is stored in `images/metadata.json`, which
`images_xxh128` covers.

**Inputs.** `R`, `G` and `B` are the image's red, green and blue samples, each
normalised to `[0, 1]` by dividing the stored sample by its full-scale value,
`2^d − 1` for `d`-bit samples (255 for 8-bit, 65535 for 16-bit), so a full-scale
sample is exactly `1`. For a single-channel image, `R = G = B`. An alpha
channel is ignored. The pixels are the image's stored pixels in their stored
order: an EXIF orientation tag is **not** applied.

**Grammar.** The formula is an expression over the variables `R`, `G`, `B` and
decimal numeric literals (digits with at most one decimal point, no exponent),
with three operators and parentheses for grouping:

| Operator | Meaning | Precedence | Associativity |
|----------|---------|------------|---------------|
| `**` | power | highest | right |
| `*` | multiply | middle | left |
| `+` | add | lowest | left |

Whitespace is insignificant. A leading `-` on a numeric literal makes a
negative coefficient; there is no subtraction or division operator. A formula
has at most 1000 tokens, each variable, literal, operator and parenthesis
counting as one, and a reader may refuse a longer one.

**Precision.** The formula is evaluated in IEEE-754 single precision
(binary32, `f32`), with every rounding to nearest, ties to even: each input is
the `f32` nearest the normalised sample, each literal is the `f32` nearest its
decimal text, and the result of each operation in the expression's tree is
rounded to `f32`. `**` is the single-precision power function, which math
libraries do not all round correctly, so for a formula that uses `**` two
implementations can differ in the last bit of a sample; every other operation
gives the same bits in every implementation that follows these rules.

**Output.** Without `quantize_bits`, the grey sample is the formula's value `v`,
not clamped. With `quantize_bits = b`, it is

```
q(v) = round(clamp(v, 0, 1) · (2^b − 1)) / (2^b − 1)
```

where `clamp(v, 0, 1)` is `v` limited to `[0, 1]` and `round` takes the nearest
integer, with an exact half rounded up. `q` is evaluated in single precision
too: `2^b − 1` is exact, and the product and the quotient are each rounded to
`f32`.

| `formula` | `quantize_bits` | Effect |
|-----------|-----------------|--------|
| `0.2126*R + 0.7152*G + 0.0722*B` | absent | BT.709 luma, unrounded |
| `0.2126*R + 0.7152*G + 0.0722*B` | `8` | BT.709 luma rounded to 8 bits |
| `0.299*R + 0.587*G + 0.114*B` | `8` | BT.601 luma rounded to 8 bits |
| `G` | absent | the green channel |

##### The reading image

Both readings are taken on one grey image, the **reading image**, built from the
decoded image of width `W` and height `H` in stored pixel order:

1. **Grey.** Each pixel's grey sample is `image_to_gray` applied to it: the
   formula, then `q` when `quantize_bits` is present, in single precision as
   above. Every value from here on is an `f32`, and every product, sum and
   difference below is rounded to `f32`, in the order written.
2. **Size.** Let `L = max(W, H)` and `S = min(W, H)`. If `L ≤ 480`, the grey
   image is used at its own size; it is never enlarged. Otherwise the long side
   becomes `480` and the short side becomes
   `S' = max(1, floor((2 · S · 480 + L) / (2 · L)))`, which is `S · 480 / L`
   rounded to the nearest integer with an exact half rounded up, computed in
   integers. Which side is long is kept.
3. **Resize.** Each pixel of the `W' × H'` reading image is the area average of
   the grey image over its footprint: treating the grey image as constant over
   each unit pixel square, output pixel `(i, j)` covers
   `[i · W / W', (i + 1) · W / W') × [j · H / H', (j + 1) · H / H')` of it, and
   its value is the integral of the grey image over that rectangle divided by
   the rectangle's area. It is computed one axis at a time. Along an axis of
   `n` samples reduced to `m`, in units of `1 / m` of a source pixel, output
   `d` covers `[d · n, (d + 1) · n)` and source `s` covers
   `[s · m, (s + 1) · m)`; the weight of source `s` in output `d` is their
   overlap, an integer, divided by `n`, rounded to the nearest `f32`. Each
   grey row is first reduced across, each of its `W'` outputs being
   `Σ w · g` over its sources in increasing order, added to `0`; then output
   pixel `(i, j)` is `Σ w · a` over the reduced rows `a` under row `j`, in
   increasing order, at column `i`. When the image is used at its own size,
   every weight is `1` and the reading image is the grey image.

Write `I(x, y)` for the reading image's sample at column `x` (left to right) and
row `y` (top to bottom). The **interior** is the pixels with
`1 ≤ x ≤ W' − 2` and `1 ≤ y ≤ H' − 2`; there are `n = (W' − 2)(H' − 2)` of
them. Both readings are means over the interior; no border pixel is padded,
reflected or counted. If `W' < 3` or `H' < 3`, the interior is empty, and the
sharpness and all three tensor values are `0`.

A **mean over the interior** of a quantity `t(x, y)` is taken in single
precision in a fixed order: each interior row's `t` is summed from `x = 1` to
`x = W' − 2`, starting from `0`; those row sums are summed from `y = 1` to
`y = H' − 2`, starting from `0`; and the total is divided by `n`. An
implementation that computes these steps in double precision, or sums in
another order, gets readings that differ from these in the last digits: on
photographs, by under `10^-5` of each value (for `Exy`, of `Exx + Eyy`), or
`10^-12` absolute for a reading near `0`. The readings' use, comparing the
images of one reconstruction, needs about three significant digits.

##### Sharpness

The Laplacian at an interior pixel is the 3 × 3 kernel
`[[0, 1, 0], [1, −4, 1], [0, 1, 0]]`:

```
Λ(x, y) = I(x − 1, y) + I(x + 1, y) + I(x, y − 1) + I(x, y + 1) − 4 · I(x, y)
```

with the additions taken left to right, and the sharpness is its population
variance over the interior, in two passes:

```
μ = (1/n) Σ Λ(x, y)
sharpness = (1/n) Σ (Λ(x, y) − μ)²
```

where both are means over the interior as defined above, and the second pass
computes `Λ − μ` and its square in `f32`. The units are grey units squared,
the grey unit being the `[0, 1]` scale of `image_to_gray`.

##### Gradient structure tensor

The derivatives at an interior pixel are the 3 × 3 Sobel kernels divided by 8,
so that on a linear ramp of slope `s` grey units per pixel the derivative is
`s`:

```
Gx(x, y) = ( I(x+1, y−1) + 2·I(x+1, y) + I(x+1, y+1)
           − I(x−1, y−1) − 2·I(x−1, y) − I(x−1, y+1) ) / 8

Gy(x, y) = ( I(x−1, y+1) + 2·I(x, y+1) + I(x+1, y+1)
           − I(x−1, y−1) − 2·I(x, y−1) − I(x+1, y−1) ) / 8
```

with the additions and subtractions taken left to right and the division by
8 exact. `Gx` increases to the right and `Gy` increases downward. The three
stored values are means over the interior of the `f32` products:

```
Exx = (1/n) Σ Gx²      Eyy = (1/n) Σ Gy²      Exy = (1/n) Σ Gx·Gy
```

in grey units squared per pixel squared of the reading image. They are stored
as they are, not divided by the gradient energy `Exx + Eyy`. A reader derives
from them the gradient energy `E = Exx + Eyy`; the coherence
`sqrt((Exx − Eyy)² + 4·Exy²) / E`, from `0` (gradients equally strong in every
direction) to `1` (all gradients along one direction), taken as `0` when
`E = 0`; the dominant gradient direction `½ · atan2(2·Exy, Exx − Eyy)` from
the `+x` axis toward `+y`, meaningful modulo `π`; and the axis ratio
`|log(Exx / Eyy)|`. Motion blur weakens the gradients along the direction of
motion, so a frame whose axis ratio or coherence is far from the
reconstruction's median is a candidate for motion blur, which the sharpness
alone can miss.

##### Where a writer gets the values

A writer stores a row for every image, so it needs each image's two readings
under the file's one `image_to_gray`. It takes them, image by image,
from the first of these that applies:

1. **The reconstruction it is writing**, when that already holds the image's
   row under the same `image_to_gray`, as a value read from a file does. A
   subset, a transform or a merge moves rows with their images.
2. **The image's version 2 `.sift` file**, when its
   `feature_options.image_to_gray` equals the file's and it is verifiably that
   image's: in a `sift_files` file, the `.sift` whose content hash
   `sift_content_hashes[i]` records; in an `embedded_patches` file, a `.sift`
   at the workspace's `feature_prefix_dir` whose `image_file_xxh128` equals
   `image_file_hashes[i]`. The two readings are copied from its
   `metadata.json`, the same way its thumbnail is copied. A `.sift` stores each
   as a JSON number equal to the `float32`, so the row copied and the row
   computed from the image are the same values, and the writer rounds both
   the same way.
3. **The image file**, decoded in stored pixel order, verified against the
   reconstruction's record of it (the matching `.sift`'s `image_file_xxh128`
   in a `sift_files` file, `image_file_hashes[i]` in an `embedded_patches`
   file), with the readings computed by the definitions above through the
   file's `image_to_gray`. This is the path for a version 1 `.sift`, an
   `embedded_patches` file with no `.sift`, a `.sift` recorded under a
   different conversion, and a reconstruction a solve or an import built. In a
   `sift_files` file the image's record is in its `.sift`, so an image whose
   `.sift` is missing or is another extraction cannot be verified and takes no
   row from its image file.

When none applies, because the image file is missing, cannot be decoded or no
longer matches the recorded hash, the writer **fails** and writes nothing. Its
error names each such image and says what it looked for: the `.sift` path it
tried and why that file was not used, and the image path with the reason it
could not be read. It never stores a placeholder, because a row in a required
column asserts that the image looks that sharp. A row recorded under a
different conversion than the file's is computed again from the `.sift` or the
image, never converted.

The file's `image_to_gray` is the reconstruction's own when it records one;
otherwise `workspace.contents.feature_options.image_to_gray` when the workspace
record holds one; otherwise the one recorded by the first image whose `.sift`
is a version 2 file; otherwise the conversion a version 1 record states for its
feature tool (its `gray_formula` string, unrounded, for `sfmtool`, or BT.709
luma unrounded without one; BT.709 luma rounded to 8 bits for `colmap`; BT.601
luma rounded to 8 bits for `opencv`); and otherwise BT.709 luma unrounded,
`{"formula": "0.2126*R + 0.7152*G + 0.0722*B"}`.

##### Why the readings are stored this way

- **Identifying, not derived.** The readings are part of `content_xxh128`, as
  the thumbnails are, rather than of the unidentifying `derived/` section:
  `derived/` holds values recomputable from the file's other sections, and
  these are recomputable only from files outside it. Two writers whose resize
  or arithmetic differs in the last bits can therefore write files with
  different content hashes, as two thumbnail implementations would.
- **The digits the readings need.** The readings are only compared within one
  reconstruction, as ranks, ratios to the median and z-scores, for which about
  three significant digits suffice. With grey samples in `[0, 1]` the Laplacian
  lies in `[−4, 4]`, so the sharpness is at most 16, and each tensor term is at
  most 1/4 in magnitude; on phone video the sharpness at long side 480 has
  medians between `10^-2` and `5 · 10^-2`, and dark or low-texture captures
  read 10 to 100 times lower.
- **A `float16` sharpness.** `float16` holds 11 significant bits, a relative
  rounding error of at most `2^-11 ≈ 4.9 · 10^-4`, down to its smallest normal
  value, `2^-14 ≈ 6.1 · 10^-5`. That is 160 times below the lowest phone median
  of `10^-2`, and below the `10^-4` of a capture 100 times darker than that.
  Under it the values are subnormal, with an absolute spacing of
  `2^-24 ≈ 6 · 10^-8`, and the sharpness rounds to 0 only for an image flat to
  within about `3 · 10^-8`. Its largest value, 16, is far below 65,504, the
  largest `float16`. On a reconstruction of `kerry_park`'s 48 images
  the sharpness lies between 0.017 and 0.030 and the largest relative rounding
  error is `3.5 · 10^-4`. It is stored as `float16`, half the bytes of a
  `float32`, like the observation readings whose use
  needs no more digits.
- **A `float32` tensor.** The tensor terms are smaller than the sharpness:
  on that reconstruction `Exx` and `Eyy` lie between `8 · 10^-4` and
  `1.7 · 10^-3`, about 15 times below the sharpness, and `Exy` between
  `3.5 · 10^-7` and `1.1 · 10^-4` in magnitude. A dark or low-texture capture
  reading 10 to 100 times lower puts `Exx` and `Eyy` below `6.1 · 10^-5`, into
  `float16`'s subnormals, where the absolute spacing of `6 · 10^-8` leaves
  about 2 significant digits at `10^-5`; 36 of Kerry's 48 `Exy` values are
  subnormal in `float16` already, with relative rounding errors up to 2%. The
  coherence `sqrt((Exx − Eyy)² + 4·Exy²) / (Exx + Eyy)` takes the difference
  of near-equal terms, which loses those digits first (the coherence is
  defined in
  [sift.md § 0. Image-to-gray conversion](../core/features/sift.md#0-image-to-gray-conversion),
  and a consumer reads it beside the sharpness, as the blur rule of
  [pick-images.md § Blur](../core/analysis/pick-images.md#blur) does).
  `float32` keeps about 7 significant digits down to `1.2 · 10^-38`, and the
  column is 586 bytes of the Kerry file's 182 KB compressed, so size gives no
  reason to change it.
- **The names.** `sharpness` names what the column is for and has no natural
  plural, like `normal_confidence`. The tensor column takes the plural, as
  `quaternions_wxyz` does, and its suffix names the component order, as
  `principal_point_adjustments_xy` does, since three numbers named only
  "tensor" do not say which is the cross term.
- **Kept by a minimal file.** A minimal file drops the
  thumbnails and the patch bitmaps but keeps both reading columns: they are 14
  bytes per image of the reconstruction's identity, where a thumbnail row is
  49,152 bytes and optional.

The measurements behind the reading image's size, the sharpness and the tensor
are in [sift-file-format-measurements.md](sift-file-format-measurements.md).

#### Depth Statistics

Per-image depth statistics and histograms computed from the 3D structure.
Throughout this section, the "z"/"depth" of a point in an image is its
distance along the camera's viewing direction — **`−z` in camera space**
(cameras look down −Z; see
[Coordinate System Conventions](#coordinate-system-conventions)) — which is
positive for points in front of the camera.

#### `derived/depth_statistics.json.zst`

Per-image depth statistics and histogram
parameters for observed points only, computed from the poses, the positions and
the tracks:

```json
{
  "num_histogram_buckets": 128,
  "images": [
    {
      "histogram_min_z": 2.939,
      "histogram_max_z": 38.148,
      "observed": {
        "count": 239,
        "infinity_count": 4,
        "min_z": 2.939,
        "max_z": 38.148,
        "median_z": 5.606,
        "mean_z": 7.284
      }
    }
  ]
}
```

**Field descriptions:**
- `num_histogram_buckets`: Number of histogram buckets (fixed at 128)
- `images`: Array of per-image statistics, indexed by image order
  - `histogram_min_z`: Minimum Z depth for histogram bucket edges (`null` if no observed points)
  - `histogram_max_z`: Maximum Z depth for histogram bucket edges (`null` if no observed points)
  - `observed`: Statistics for points with actual track observations in this image
    - `count`: Number of observed finite points with positive depth (0 if none)
    - `infinity_count`: Number of observed points at infinity (`w == 0`). Points at infinity have no finite depth, so they are excluded from `count`, the depth range, and the histogram.
    - `min_z`, `max_z`: Depth range of observed finite points (`null` if count is 0)
    - `median_z`, `mean_z`: Central tendency statistics (`null` if count is 0)

**Null handling**: When an image has no observed finite points with positive depth, all depth values are `null` and `count` is 0 (`infinity_count` may still be nonzero). The corresponding row in the histogram counts array is all zeros.

**Histogram bucket edges** can be reconstructed as:
```python
bucket_edges = np.linspace(histogram_min_z, histogram_max_z, num_histogram_buckets + 1)
```

#### `derived/observed_depth_histogram_counts.{N}.128.uint32.zst`

Histogram counts for observed points (points with track observations):

- **Shape**: `(N, 128)` where N = image_count
- **Data type**: `uint32` (little-endian)
- **Format**: Row `i` contains 128 bucket counts for image `i`
- **Bucket edges**: Defined by `histogram_min_z` and `histogram_max_z` in `derived/depth_statistics.json.zst`

### 8. Points3D

Every point — finite or at infinity — is one homogeneous coordinate
`(x, y, z, w)`:

- `w ≠ 0` — a finite point at Euclidean position `(x/w, y/w, z/w)`.
- `w = 0` — a point at infinity; `(x, y, z)` is a direction in the world
  frame, pointing from each camera centre toward the observed content.

`w` is the representation: it is self-describing, with no separate flag.
A point at infinity is the `w → 0` limit, not a special case bolted on.
A point at infinity is a feature track whose observation rays are parallel to
within feature-localisation noise — distant content (a skyline, a far building)
whose depth the SfM solve cannot pin down. Storing it as a finite `(x, y, z)`
would be lossy and misleading; the homogeneous model represents it faithfully.

The same `w = 0` model also captures a track seen from a **single viewpoint**:
if the camera stops and pans around from one optical centre, a point seen only
during that motion has no depth cue — every frame sees it in the same
direction, so a finite point looks exactly like an infinite one. (A solver can
also collapse a run of frames onto one centre, with much the same effect.)
When a track's observing cameras all sit at essentially the same centre, the
point-or-bearing test finds no gain from a depth, and a producer that applies
it stores the track as `w = 0` at the bearing fitted to its keypoints' rays.
For a real pan the rays agree on one direction and the bearing fits them. A
solver's collapse can leave them diverging, since the poses kept their
rotations; then no bearing fits them well, but nothing else
does either, and the producer still stores the bearing (see
[batch-triangulation-api.md](../core/reconstruction/batch-triangulation-api.md)
§ "Consumers"). This is the correct model — the depth genuinely
cannot be known — and it lets distance-free operations (angular patch sizing,
bearing reprojection) proceed where a degenerate finite position could not.

#### `w` normalisation

`w` is a homogeneous coordinate, so `(x, y, z, w)` and `(λx, λy, λz, λw)` denote
the same point for any `λ ≠ 0`. The format permits any such scale; it does
**not** mandate a canonical one.

The **recommended normalised form** sets two conventions:

- finite points (`w ≠ 0`) are divided through by their own `w`, so `w = 1`;
- infinity points (`w = 0`) store a unit-length direction in `(x, y, z)`.

The first compresses well: a `w` column that is all `1`s and `0`s is a
near-constant run that zstd collapses to almost nothing. The second is the
natural canonical form for a direction.

Because the format does not *require* the normalised form, a consumer that
relies on `w ∈ {0, 1}` (or on unit-length directions) must normalise on read.
It cannot assume an arbitrary v2 file, possibly produced by other tooling, is
already normalised.

#### `points3d/metadata.json.zst`

```json
{
  "point_count": 2107,
  "has_normals": true,
  "has_normal_confidence": false,
  "has_point_constraints": false,
  "has_uv_frames": true,
  "has_patch_bitmaps": true,
  "patch_bitmap_resolution": 24,
  "has_patch_surface": true,
  "patch_surface_resolution": 24,
  "patch_surface_status_names": ["unmeasured", "measured"],
  "patch_height_coding": {
    "excluded_code": -128,
    "excluded": "a texel holding excluded_code is not part of the patch and has no height",
    "formula": "height = code * (32 + abs(code)) / 20193 as a real number, for each code from -127 to 127",
    "unit": "patch half-extents sqrt(|cross(u, v)|), measured from the flat patch square along the patch normal normalize(cross(u, v)), where u and v are the point's rows of patch_u_halfvec_xyz and patch_v_halfvec_xyz"
  }
}
```

A file that does carry constraints states the legend their codes index beside
the flag:

```json
{
  "has_point_constraints": true,
  "point_constraint_names": ["free", "ranged", "held"]
}
```

**Field descriptions:**
- `point_count`: Number of 3D points.
- `has_normals`: Whether the file has normals. Without the patch
  frame they are the `normals_xyz` array. See
  [Normals](#points3dnormals_xyzn3float32zst-optional). With
  `has_uv_frames` also `true`, the normals of finite points whose frame gives
  one are derived from it and the rest are in `underived_normals_xyz`, which
  is absent when there are none, so this flag, not an entry, says that the
  file has normals ([Derived normals](#derived-normals)); with
  `has_uv_frames` alone the file has no normals.
- `has_normal_confidence`: Whether the optional
  `normal_confidence` array is present. See
  [Normal confidence](#points3dnormal_confidencenuint8zst-optional).
- `has_point_constraints`: Whether the optional per-point
  constraint triple (`point_constraints`, `constraint_distances`,
  `constraint_reference_images`) is present -- one flag for
  all three, which appear together. See
  [Per-point constraints](#per-point-constraints-optional).
- `point_constraint_names`: The legend `point_constraints` indexes,
  one name per code in code order. Present exactly when `has_point_constraints`
  is `true`. A writer always states the whole list in the canonical order
  `["free", "ranged", "held"]`; a reader accepts any legend and normalises the
  column onto that order. See
  [Per-point constraints](#per-point-constraints-optional).
- `has_uv_frames`: Whether the optional per-point patch
  frame (`patch_u_halfvec_xyz`, `patch_v_halfvec_xyz`) is present, and with
  it, in a file of version 23 or later,
  `patch_parent_point_indexes`. See
  [Per-point patch frame](#per-point-patch-frame-optional).
- `has_patch_bitmaps`: Whether `patch_bitmaps_y_x_rgba` is present.
- `patch_bitmap_resolution`: The `R` dimension of the square patch
  bitmaps, or `null` when `has_patch_bitmaps` is `false`. A file holds every
  point's bitmap at this one `R`; a coarse and a fine resolution over the same
  patch extent are proposed in [two-tier-patch-density.md](../drafts/two-tier-patch-density.md).
- `has_patch_surface`: (version 18+) Whether the patch surface's three
  entries, `points3d/patch_height_codes_y_x`, `points3d/patch_surface_status` and
  `tracks/patch_visibility_y_x_bits`, are present: one flag for the three,
  here, as `has_uv_frames` here decides whether
  `patch_parent_point_indexes` and `tracks/reference_observations` are
  present. See
  [Patch surface](#patch-surface-optional-version-18).
- `patch_surface_resolution`: (version 18+) The patch surface's `R`, or `null`
  when `has_patch_surface` is `false`. It is a key of its own because a file
  without bitmaps, such as a minimal file, has `patch_bitmap_resolution`
  `null`; where both are set they are equal.
- `patch_surface_status_names`: (version 18+) The legend
  `points3d/patch_surface_status` indexes, one name per code in code order.
  Present exactly when `has_patch_surface` is `true`. A writer states the
  whole list in the canonical order `["unmeasured", "measured"]`; a reader
  accepts any legend of defined names, each once, and normalises the column
  onto that order ([The status](#the-status)).
- `patch_height_coding`: (version 18+) What the height codes stand for,
  stated in the file. Present exactly when `has_patch_surface` is `true`, and
  then exactly the object [Codes](#codes) gives, every key with its value.

A writer writes every flag (`false` / `null` when the data is absent),
`point_constraint_names` whenever `has_point_constraints` is `true`, and
`patch_surface_status_names` and `patch_height_coding` whenever
`has_patch_surface` is `true`. A reader takes a missing flag as `false` (a
missing `has_normals` means no normals), and a missing
`patch_surface_resolution` as `null`. A version 16 or 17 file carries none of
the patch surface keys.

#### `points3d/positions_xyzw.{N}.4.float64.zst`

Homogeneous 3D point coordinates:

- **Shape**: `(N, 4)` where N = point_count
- **Data type**: `float64` (little-endian)
- **Format**: `[x, y, z, w]` in the world coordinate system. `w ≠ 0` is a finite
  point at `(x/w, y/w, z/w)`; `w = 0` is a point at infinity whose direction is
  `(x, y, z)`.
- **Constraint**: No coordinate may be `NaN` or infinite. A `w = 0` row must
  have a non-zero `(x, y, z)` direction.

#### `points3d/colors_rgb.{N}.3.uint8.zst`

RGB colors:

- **Shape**: `(N, 3)` where N = point_count
- **Data type**: `uint8` (little-endian)
- **Format**: [R, G, B] values in range [0, 255]

#### `points3d/reprojection_errors.{N}.float32.zst`

Reprojection errors:

- **Shape**: `(N,)` where N = point_count
- **Data type**: `float32` (little-endian)
- **Format**: RMS reprojection error in pixels: the square root of the mean of
  the squared pixel distances between each observation's keypoint and the
  point's projection into that image. A point with no observation that
  projects stores `0.0`. A `w = 0` point still projects
  (rotation + intrinsics only), so its reprojection error stays well-defined —
  a reader can judge points at infinity by it like any finite point.

The value is the RMS for the keypoints, tracks, cameras and poses the file
holds. A writer that changes any of those for a point scores that point again;
one that changes none of them for a point keeps its stored value.

An observation the camera cannot image, such as a point behind it, is left
out of its point's RMS, and a point with no observation left stores `0.0`.

Every writer that scores a point stores the RMS, and a writer keeps the
stored value of every point it does not score. A file saved from a file of an
older version can therefore still hold, for a point no writer has scored
since, what an older writer stored, which for most writers before version 13
was the mean of the per-observation errors rather than the RMS; a reader cannot
rule out a mean on such a point. A reader does not recompute the errors on
open.

#### `points3d/normals_xyz.{N}.3.float32.zst` (Optional)

Per-point surface normals.

- **Shape**: `(N, 3)` where N = point_count
- **Data type**: `float32` (little-endian)
- **Format**: [x, y, z] unit normal vectors in world coordinate system. Rows for
  `w = 0` points are `(0, 0, 0)`. A row for a finite point is a unit vector,
  or `(0, 0, 0)` when the file has no normal for that point, for example when
  the directions from the point to the cameras that observe it cancel out.
  The zero row is the only marker of a missing normal: a reader treats it as
  "no normal", never as a direction. A writer may replace a zero row of a
  finite point with a normal it derives from the geometry, and keeps every
  unit-vector row as it was given.
- **Optional**: present only when `points3d/metadata.json`'s
  `has_normals` is `true`. A reconstruction may carry no normals, in which case
  this array is absent.
- This full column is stored only by a file without the patch frame
  (`has_uv_frames` `false`), where no normal can be derived and every row is
  stored. A file with the patch frame stores its normals as
  [derived normals](#derived-normals) and the `underived_normals_xyz` entry
  instead, and a file with `has_uv_frames` that holds `normals_xyz` is
  invalid. A finite point whose frame gives a normal has no "no normal" state:
  its normal is its frame's.

**Use cases**:
- Visibility testing (front-facing check)
- Frustum-based covisibility estimation
- Surface orientation analysis

#### `points3d/normal_confidence.{N}.uint8.zst` (Optional)

Per-point confidence in the stored normal.

- **Shape**: `(N,)` where N = point_count
- **Data type**: `uint8` (little-endian)
- **Format**: `0` means the point's normal carries **no data-derived
  support** — the writer's estimator could not fit a normal for this point and
  either substituted a placeholder (for example a view-direction fallback) or
  copied a value of unknown provenance. `255` means fully data-derived.
  Intermediate values are reserved as a graded scale for future writers;
  current writers emit only `{0, 255}`. Consumers must treat the value
  monotonically (higher = more trustworthy), never switch on exact codes.
- Rows for `w = 0` points are `0` (their `normals_xyz` rows are zero).
- A row for a point whose normal is derived from its frame is kept as
  stored. The normal is always the frame's there, and the confidence
  still says whether that orientation has data-derived support: `0` still
  marks a placeholder, a frame turned to a fallback direction.
- **Optional**: present only when `points3d/metadata.json`'s
  `has_normal_confidence` is `true`. An absent array means **no confidence
  information** — not "all confident".
- **Writer responsibility**: a writer that synthesizes or replaces normals
  and also writes this array is responsible for keeping the two coherent.

**Why it exists**: a placeholder normal is bit-indistinguishable from a fitted
one in `normals_xyz`. Downstream passes that re-fit, filter, or render normals
need to know which rows are claims and which are placeholders.

#### Per-point constraints (Optional)

Three parallel columns stating, for each point, which part of its coordinate
is a fixed statement by whoever wrote the file and which part a consumer that
re-estimates the reconstruction is free to change. They annotate
`positions_xyzw` without changing its meaning: `w = 0` is still a direction and
`w != 0` still a finite point, whatever the constraint.

##### `points3d/point_constraints.{N}.uint8.zst`

- **Shape**: `(N,)` where N = point_count
- **Data type**: `uint8`
- **Format**: an index into `points3d/metadata.json`'s `point_constraint_names`,
  which is the file's own legend for this column. A code past the end of that
  list is invalid; nothing else about the numbering is fixed by this format, so
  a reader resolves every code through the list the file carries.
- **Names**: these are the only names this format defines, and each is a
  statement about the point's row of `positions_xyzw`:
  - `free` -- the stored coordinate is an estimate and nothing about it is
    fixed. A consumer may move the point and may change its representation
    between finite and direction.
  - `ranged` -- the point's distance from a reference is fixed at the value in
    `constraint_distances`, measured from the camera centre of the image in
    `constraint_reference_images`; only its direction from that reference is an
    estimate. The point is `X = C + r * d` with `C` that camera centre, `r` the
    stored distance and `d` a unit vector, and a consumer may change `d` but
    not `r`. An infinite distance makes the point a direction (`w = 0`) that is
    measured from no image, so it names no reference image.
  - `held` -- the whole stored coordinate, finite or direction, is fixed. A
    consumer may not move the point or change its representation.
- **Canonical order**: a writer always states the whole legend in the order
  `["free", "ranged", "held"]`, so a conforming writer stores `0` free, `1`
  ranged, `2` held. A reader accepts any legend, in any order and naming any
  non-empty subset of the defined names, each once (a file with no ranged
  point may carry `["held", "free"]`), and **normalises the column onto the
  canonical order as it loads**, so a caller of the reader never sees the
  file's own numbering, only the canonical one.

##### `points3d/constraint_distances.{N}.float64.zst`

- **Shape**: `(N,)` where N = point_count
- **Data type**: `float64` (little-endian)
- **Format**: a ranged point's distance from its reference, in scene units: a
  strictly positive value, or `+inf` where the point is a direction. `NaN` on
  every free and held row.

##### `points3d/constraint_reference_images.{N}.uint32.zst`

- **Shape**: `(N,)` where N = point_count
- **Data type**: `uint32` (little-endian)
- **Format**: the index into the `images/` section of the image a finite
  distance is measured from. The distance runs from that image's camera centre
  at whatever pose the file holds for it, so the statement stays true of the
  scene when a consumer moves the cameras. `0xFFFFFFFF` marks a row that names
  no image: every free and held point, and a ranged point at an infinite
  distance, which is measured from no image.

  The reference is always a **single image**. A distance measured from the
  mean of several camera centres is not representable in this format.

**Presence and validity.** The three columns appear together or not at all, all
flagged by `has_point_constraints`, and that same flag promises the
`point_constraint_names` legend beside them. A set in which every point is free
says exactly what carrying no set says, so a writer emits nothing in that case
and a reader of an absent set treats every point as free. Beyond the
per-column formats above, a valid set satisfies:

- the legend is present, is a list of names, and names at least one constraint
  (it need not name all three);
- every name in the legend is one this format defines (`free`, `ranged`,
  `held`), and no name appears twice -- a repeat would give one constraint two
  codes;
- every `point_constraints` row is below the legend's length, and so names one
  of its entries;
- a free or held row has `constraint_distances = NaN` and
  `constraint_reference_images = 0xFFFFFFFF`;
- a ranged row has a strictly positive `constraint_distances`, and a finite one
  names a `constraint_reference_images` below `image_count` while an infinite
  one names none;
- a ranged row's `w` in `positions_xyzw` is `0` exactly when its
  `constraint_distances` is
  infinite -- a ranged point is a direction precisely at an infinite distance.

A reader and a writer both enforce all of these, and a verifier checks them off
the archive bytes. The legend is stored in `points3d/metadata.json`, which is
already hashed into `points3d_xxh128` in its own lexicographic slot, so it needs
no hash slot of its own: an edited legend changes the section digest exactly as
an edited column does.

**A legend-indexed column is how this format enumerates.** The camera model is a
string on disk (`"model": "PINHOLE"` in `cameras/metadata.json`) because a
one-per-file field costs nothing to spell out; a per-element enumeration cannot
afford that, since a million points would carry a million strings. So it is
stored the other way round: the elements carry small integers and the section's
`metadata.json` carries the legend those integers index, which is one string per
name for the whole file. `point_constraints` and `point_constraint_names` are
the first pair shaped this way, `points3d/patch_surface_status` and
`patch_surface_status_names` another, and any per-element enumeration added
later follows them: a numeric column, a `*_names` legend in the same section's
metadata, present exactly when the column is, every code resolved through the
file's own list rather than a numbering a reader assumes, and the column
normalised onto the canonical order at load so one numbering reaches consumers.

**What an edit does to them.** The columns are per-point state, so a consumer
that reshapes a reconstruction and writes it back has to carry them, and the
rules follow from what each column claims:

- **Dropping or reordering points** selects the three rows the same way it
  selects `colors_rgb` and `normal_confidence`. A constraint describes its own
  point, so a surviving row is copied unchanged.
- **Dropping or reindexing images** moves every `constraint_reference_images`
  row onto the new
  image indices. A point whose reference image is gone becomes **free** --
  the `free` constraint, `NaN` distance, `0xFFFFFFFF` reference: the distance
  was a statement about that
  image's camera centre, and a reconstruction that no longer holds the image
  cannot
  honour it. Keeping a distance measured from nothing would hand the next
  consumer a constraint it cannot resolve. A held point names no image, so the
  same edit leaves it held.
- **A similarity transform** scales every finite distance by the transform's
  scale
  and leaves the reference alone. The distance is in the scene's own units, so
  scaling it is what keeps the constraint saying the same thing about the scene.
  An infinite distance is unaffected.
- **Rewriting a point's representation** (promoting a direction to a position or
  demoting a position to a direction) releases that point's constraint. A ranged
  point's distance described a coordinate the pass has just replaced, and a held
  coordinate has been overwritten, so neither statement still holds.
- **Rebuilding the point set from scratch** -- a merge, a COLMAP import, an
  in-place replacement that changes the point count -- carries no constraints,
  which is every point free. There is no mapping from the old point set to the
  new one for the columns to follow.

**Why an image and not a world point**: a reconstruction's frame is arbitrary
up to a similarity, so a distance measured from a fixed world coordinate says
nothing that survives a consumer moving the cameras away from it. A camera
centre moves with the cameras, so the statement "this landmark is 1045 m from
where the photograph was taken" stays true of the scene in every frame.

**Why `w` and the constraint are separate**: `w = 0` states that the stored
coordinate is a direction; a constraint states which part of it is fixed. A
free point can be either representation and a consumer may change it between
them, and a held point can be either and stays as it is.

#### Per-point patch frame (Optional)

A **patch** is an oriented surface element (surfel) centred on a 3D point. Only
its in-plane frame is stored here — two **half-extent vectors** `u` and `v` —
because the centre is the point's own position and the outward normal is
`normalize(u × v)`. The patch spans `center + s·u + t·v` for `(s, t) ∈ [-1, 1]²`,
each vector carrying both its in-plane orientation and half-size (no separate unit
axes or extents). Without a [patch surface](#patch-surface-optional-version-18)
the patch is flat and the whole square is the patch; a file with one states,
for each patch, which texels of its square are the surface and how far each
lies above or below the flat square, and, for each observation, which of them
its photograph shows.

The frame is right-handed (`u × v` is the outward normal, pointing back toward
the observers for a front-facing patch), but a render's row index increases
downward, so it steps its column axis along `+u` and its row axis along `−v`.
That reversal renders the front face un-mirrored; stepping the row along `+v`
would render the back face (a mirror image). The normal is unaffected — only the
raster's row direction reverses.

The corner offset is **homogeneous**: with the point's coordinate `(center, w)`,
a patch corner is `(center + s·u + t·v, w)`, so a patch is well-defined for finite
and infinity points alike:

- **Finite point** (`w = 1`): a planar surfel at the Euclidean position
  `center`. Its outward normal `normalize(u × v)` is the point's normal (a
  unit vector; `u × v` itself is only parallel to it, scaled by the
  half-extents). A file with normals stores none for such a point, and a
  reader derives it ([Derived normals](#derived-normals)).
- **Point at infinity** (`w = 0`, direction `d`): the corner `d + s·u + t·v` is
  again a direction, so the patch is a small oriented region of the sphere of
  directions around `d`. Its outward normal is **not** free: every viewing ray to
  a point at infinity is parallel to `d`, so the visible side faces back toward
  the observers and the normal is fixed at `normalize(-d)`. Accordingly `u` and
  `v` are tangent to the unit sphere (`⊥ d`) — carrying only the in-plane rotation
  and the angular half-sizes — and `u × v` points along `-d`. The point's
  normal is `(0, 0, 0)` here (and not stored), so unlike a finite point the patch's
  `normalize(u × v)` is implied by the direction rather than read as a
  normal.

A producer that converts a point between finite and infinity carries its
patch frame across preserving apparent size: demotion divides the half-vectors
by the demotion-time distance from the camera-cloud centroid (the mean of the
posed images' camera centres; an unposed image has none) and projects them
onto the tangent plane of `d` (enforcing `u × v` along `-d`; a degenerate
projection, or a demotion whose finite position was meaningless, clears the
patch and its bitmap row); promotion and materialisation multiply the angular
half-vectors by the new point's distance from the same centroid, yielding a
fronto-parallel world surfel.

These arrays are **optional** (present only when
`points3d/metadata.json`'s `has_uv_frames` is `true`) and **per 3D point**,
parallel to the other `points3d/` arrays. A point with **no patch** stores
**all-zero rows** (a row is present iff its `u` is non-zero). Presence is
independent of finiteness: a finite point may lack a patch, and a point at
infinity may carry one.

These are **producer conventions, not format-enforced invariants**: the
format constrains only array shapes — not handedness, or that unpatched rows
are exactly zero. A consumer relying on these must not assume an arbitrary
file honours them. The normal of a finite point with a patch is its frame's by
construction, since the file does not store it.

##### Derived normals

In a file whose `points3d/metadata.json` has both
`has_normals` and `has_uv_frames`, the normal of a point is **derived** when
the point is finite (`w ≠ 0`), its `u` is non-zero, and `u × v` gives a
normal: it is `normalize(u × v)` computed in `f32`, the cross product
`(uy·vz − uz·vy, uz·vx − ux·vz, ux·vy − uy·vx)`, its length
`sqrt(nx² + ny² + nz²)` summed in that order, and each component divided by
the length. `u × v` gives no normal where that length is zero or not finite,
or a component of the result is not finite. A derived normal is not stored.

The **underived** points are the other finite points: those without a patch
(`u` zero) and those whose frame is degenerate (`u` non-zero and `u × v`
giving no normal). Their normals, `K` of them, are stored in point order, the
`k`-th row the normal of the `k`-th underived point, in

##### `points3d/underived_normals_xyz.{K}.3.float32.zst` (Optional)

- **Shape**: `(K, 3)`, K = the number of underived points
- **Data type**: `float32` (little-endian)
- **Format**: each underived point's normal as `normals_xyz` defines a row of
  a finite point: a unit vector, or `(0, 0, 0)` for a point with no normal.
- **Present** exactly when the file has both `has_normals` and
  `has_uv_frames` and `K > 0`. When every finite point's normal is derived the
  entry is absent, not stored with zero rows; `has_normals` is what says the
  file has normals, so a file with `has_normals` and no normals entry has
  every normal derived, and a file without `has_normals` has none.

A point at infinity is neither derived nor stored: its normal is `(0, 0, 0)`,
fixed through `-d`. A reader rebuilds the full `(N, 3)` normals: the derived
normal for each derived point, the stored rows for the underived points in
order, and `(0, 0, 0)` for each point at infinity.

- **Writer.** A writer sets the normal of each derived point in the value it
  is handed to `normalize(u × v)`, and each point at infinity's to
  `(0, 0, 0)`, before writing, so after a write the value is what a reader of
  the file gets back, and the normals it held before for those points play no
  part in the file or in `content_xxh128`. A caller that changes a finite
  patched point's normal turns its frame to match, or the change is lost when
  the value is saved. A degenerate frame is kept rather than refused, since
  the format does not otherwise constrain a frame; its point's normal is
  stored.
- **Refused.** A reader and a verifier refuse a file with both flags that
  holds the full `normals_xyz` column, an `underived_normals_xyz` entry whose
  `K` is not the file's number of underived points (or whose bytes do not hold
  `K` rows), or no such entry where `K > 0`; and a file that holds
  `underived_normals_xyz` without both flags.
- **Only with both flags.** A file with the patch frame and no normals stays
  without normals; nothing is derived for it. A file with normals and no
  patch frame stores the full `normals_xyz` column.
- **Normal confidence** is stored and read as it is, for every point.
- **Why.** The frame already states the normal, so storing it twice let the
  two disagree, and a reader could not tell which to trust. A shorter column
  under the old name would read as a malformed `normals_xyz`, so the stored
  rows take their own name, which says whose normals they are. In the five
  ground-truth files every finite point has a patch whose frame gives its
  normal, so a save of each stores no normals entry at all: with
  zstd at level 3, `normals_xyz` took 3,841 bytes in
  `kerry_park_ground_truth_v02` (387 points) and 13,769 in
  `dino_dog_toy_ground_truth_v01` (1,243 points), and both files store none.

Optional per-point data has five independent pieces, each flagged in
`points3d/metadata.json`:

- **Normals** (`has_normals`) — the normals, in `normals_xyz` or, with the
  patch frame, derived and in `underived_normals_xyz`.
- **Normal confidence** (`has_normal_confidence`) — the
  `normal_confidence` array.
- **Constraints** (`has_point_constraints`) — `point_constraints`,
  `constraint_distances` and `constraint_reference_images` (all three appear
  together; one alone is half a statement), plus the `point_constraint_names`
  legend the first of them indexes.
- **Patch frame** (`has_uv_frames`) — `patch_u_halfvec_xyz` and
  `patch_v_halfvec_xyz` (the two always appear together; one without the other
  is not a frame).
- **Patch bitmaps** (`has_patch_bitmaps`) — `patch_bitmaps_y_x_rgba`.
- **Patch surface** (`has_patch_surface`, version 18+) — `patch_height_codes_y_x`,
  `patch_surface_status` and, in `tracks/`, `patch_visibility_y_x_bits` (the
  three always appear together).

The **only** presence rules between them are: **patch bitmaps require the patch
frame** (a texture is meaningless without the `u`/`v` it is parameterised over),
**the patch surface requires the patch frame** (its heights are along the
frame's normal, in its half-extents), and **normal confidence requires
normals** (a confidence rates a stored claim; without `normals_xyz` there is
nothing for it to rate). Every other combination is valid — normals without a
frame, a frame without normals, constraints without either, a patch surface
with or without bitmaps, or none of them. A writer refuses to write a
combination that breaks one of these rules, and a reader and a verifier refuse
a file whose `points3d/metadata.json` flags state one: `has_patch_bitmaps` or
`has_patch_surface` without `has_uv_frames`, or `has_normal_confidence`
without `has_normals`. The flags
decide what a reader and a verifier look at: an optional entry whose flag is
`false` or absent is not read, so these rules are checked on the flags alone.

##### `points3d/patch_u_halfvec_xyz.{N}.3.float32.zst` and `points3d/patch_v_halfvec_xyz.{N}.3.float32.zst`

- **Shape**: `(N, 3)` each, where N = point_count
- **Data type**: `float32` (little-endian)
- **Format**: The in-plane half-extent vectors `u` and `v`. The patch covers
  world points `center + s·u + t·v` for `(s, t) ∈ [-1, 1]²`, where `center` is
  the point's position. Rows for points with no patch are `(0, 0, 0)`; a
  non-zero `u` is what marks a row as present, whatever `v` holds; a zero `v`
  beside it makes
  the frame degenerate, not absent.

##### `points3d/patch_bitmaps_y_x_rgba.{N}.{R}.{R}.4.uint8.zst` (Optional)

- **Shape**: `(N, R, R, 4)` where N = point_count and `R` =
  `patch_bitmap_resolution` (both spatial dimensions are the same `R` — bitmaps
  are square)
- **Data type**: `uint8` (little-endian)
- **Format**: Row-major RGBA data, one `R×R` texture per point. Dimension order
  `(point_index, y, x, channel)` — the RGB layout used for image thumbnails plus
  a fourth **alpha** channel carrying a per-pixel confidence (`0`–`255`), where
  `0` marks a sample that carries no data. Rows for points with no patch are
  zero. Present only when `has_patch_bitmaps` is `true`.
- **What it holds**: a point's bitmap is the render of its reference
  observation, which `tracks/reference_observations` names: its colour as
  rendered, alpha `255` on the samples on the photograph and `0` on the rest.
  In a file that carries the [patch surface](#patch-surface-optional-version-18),
  texel `(y, x)` of a **measured** point's bitmap is the colour of the patch's
  surface at that texel as the reference observation shows it: the photograph
  sampled where the texel's place in space ([Position in
  space](#position-in-space)) projects, on the patch re-anchored on the
  reference's keypoint, not where the flat square's point at that texel
  projects. A texel whose alpha is `0` carries no colour: in such a bitmap
  that is an excluded texel, an included texel whose visibility bit in the
  reference observation's row is `0` (the reference's photograph does not
  show the patch's surface there), and a texel whose place is off the
  photograph. A writer may store any value in the colour bytes of a texel
  whose alpha is `0`, and no reader or verifier checks them, as the bitmap's
  bytes are not checked against the patch surface. A bitmap written by rendering a measured
  point through the flat square is an approximation of its surface's colour,
  and may carry colour (alpha above `0`) at texels the surface excludes or the
  reference observation does not see: the height codes and the visibility
  bits, not the bitmap's alpha, say which texels are part of the patch and
  which the reference observation sees. The bitmap of an unmeasured point,
  and every bitmap of a file without the patch surface, is the render through
  the flat square, which is the same render with every height `0` and every
  texel seen. A point whose
  reference is `-1` has no
  reference observation in use, so its bitmap is not the render of one of its
  observations, and none of this applies to it. It is a fused mean of its
  views, alpha their agreement and coverage, which a file converted from one
  written before the stored bitmap stopped being a mean can hold, and which a
  reader treats as any bitmap beside `-1`; or the render of an observation that
  a later edit removed from the point, which keeps the bitmap (§ 9, "Keeping it
  true"); or a zero row. A writer that renders the bitmaps and finds no
  observation of a point that it can render writes a zero row and `-1`.

##### `points3d/patch_parent_point_indexes.{N}.uint32.zst` (version 23+, with the patch frame)

- **Shape**: `(N,)` where N = point_count
- **Data type**: `uint32` (little-endian)
- **Format**: The index into the `points3d/` arrays of the point whose patch
  is the **parent** of this point's patch. `0xFFFFFFFF` marks a **top-level**
  patch, which has no parent, and a point that has no patch.

A patch belongs to one point and has that point's index, so a patch's index is
a point index.

Patches differ in size, and a small one can be a part of the surface that a
larger one covers. A parent states that one thing: the child's patch is a part
of the surface that the parent's patch covers. Two patches that only overlap in
a photograph, one in front of the other, are not parent and child. Both are
patches in full. Each has its own row in every `points3d/` array and its own
observations in `tracks/`, and one image may observe both. The column fixes
nothing: a consumer that re-estimates the reconstruction may move either.

The links form a forest. A patch has at most one parent and any number of
children, a child may be a parent in turn, and the depth is not limited. The
children of a patch and the number of its ancestors are read from the column
and are not stored.

**Presence and validity.** The column is present exactly when
`points3d/metadata.json` has `has_uv_frames: true`, and absent otherwise, as
`tracks/reference_observations` is, so it needs no flag of its own. A file
without a patch frame has no patches to link. In a file with patches and no
links every row is `0xFFFFFFFF`. A valid column satisfies:

- every row is `0xFFFFFFFF` or below `point_count`;
- a point that has a parent has a patch (its `u` is non-zero), and so has the
  parent;
- following the parents from any point reaches a top-level patch. No patch is
  its own ancestor.

A reader and a writer both enforce these, and a verifier checks them off the
archive bytes. All three refuse the column missing beside a patch frame, and
present without one.

That a parent is the larger of the two, that the child lies within its extent
and near its surface, and that the two are both finite or both at infinity
are **producer conventions, not format-enforced invariants**. They depend on
positions and frames that a consumer may re-estimate, and a file does not
become invalid because an estimate moved. Rows are in no order: a parent may
come before or after its children.

**What an edit does to them.** A consumer that reshapes a reconstruction and
writes it back keeps the links true:

- **Dropping or reordering points** rewrites every row to the new indexes. A
  child whose parent is dropped takes the nearest ancestor that is kept, and
  is top-level where there is none: a part of a part of a surface is a part of
  that surface.
- **Clearing a point's patch**, with the point kept, does the same to its
  children and makes the point's own row `0xFFFFFFFF`.
- **Joining two points into one** gives the children of both to the joined
  point. Its parent is the nearest ancestor of the point whose patch it keeps
  that is neither of the two points nor a descendant of either, or none.
- **Dropping or reordering images**, and **a similarity transform**, leave the
  column as it is, except where they drop points.
- **Adding the patch frame** to a file without one adds the column, with every
  patch top-level, and **dropping the patch frame** drops it.
- **Rebuilding the point set from scratch**, where no mapping leads from the
  old points to the new ones, carries no links, and every patch is top-level.

#### Patch surface (Optional, version 18+)

Without a **patch surface**, a patch's square is taken as flat and wholly part
of the point's surface. Real patches are often neither: a patch on a
fence post may extend past the post's edge onto the wall behind it, a patch on
a sculpture is curved, and a branch in front of a wall may hide part of the
square in some photographs. The patch surface stores, for each patch, which
texels of its square are the surface and how far each lies above or below the
flat square, the **height field**, and, for each observation, which of those
texels its photograph shows, the **visibility bits**. The data is expensive
to obtain and cannot be regenerated cheaply from the photographs, so it is
kept wherever the patch frame is kept and is part of what `content_xxh128`
identifies. A per-point **status** says whether a patch's rows state a
measured surface or the patch is unmeasured. The data is defined on the
patch's own texel grid, with no reference to how a producer measures it.

Three entries, four `points3d/metadata.json` keys and one
`tracks/metadata.json` key, all present in a file with the patch surface; in
one without, the three entries, the legend and the two codings are absent and
`has_patch_surface` and `patch_surface_resolution` are `false` and `null`:

| Entry | Shape, type | Meaning |
|---|---|---|
| `points3d/patch_height_codes_y_x.{N}.{R}.{R}.int8.zst` | `(N, R, R)` `int8` | Per point, one code per texel of its patch square ([Codes](#codes)) |
| `points3d/patch_surface_status.{N}.uint8.zst` | `(N,)` `uint8` | Per point, a code into `patch_surface_status_names`, `unmeasured` or `measured` ([The status](#the-status)) |
| `tracks/patch_visibility_y_x_bits.{M}.{B}.uint8.zst` | `(M, B)` `uint8`, `B = ⌈R² / 8⌉` | Per observation, one bit per texel of its point's patch square, packed ([The visibility bits](#the-visibility-bits)) |

`N` is the point count, `M` the observation count and `R` the
`patch_surface_resolution` key; `has_patch_surface` flags the three
([`points3d/metadata.json.zst`](#points3dmetadatajsonzst)). The metadata keys
that state how the entries are read are `patch_surface_status_names`
([The status](#the-status)), `patch_height_coding` ([Codes](#codes)) and, in
`tracks/metadata.json`, `patch_visibility_coding` ([The visibility
bits](#the-visibility-bits)). They are part of the metadata entries, which
are hashed into `points3d_xxh128` and `tracks_xxh128` in their own
lexicographic slots, so they need no hash slot of their own: an edited legend
or coding changes the section digest as an edited column does.

##### The status

Each point's `patch_surface_status` says what its rows state. A stored code
is an index into `points3d/metadata.json`'s `patch_surface_status_names`, the
file's own legend for the column, as `point_constraints` indexes
`point_constraint_names`: a code past the end of that list is invalid, and a
reader resolves every code through the list the file carries and hands back
the canonical numbering below. A writer states the canonical legend
`["unmeasured", "measured"]`, so in a file it wrote the stored code is the
canonical one. The names are:

- **`0`, `unmeasured`.** No measurement of this patch's surface is stored: the
  patch is the flat square of its frame, every texel part of the surface and
  seen by every observation. Its height row and the visibility rows of its
  observations are the **default rows**: every code `0`, and every texel's
  bit `1` with the padding `0`. For a point with no patch surface the rows
  are zero instead ([Points at infinity and points with no patch
  surface](#points-at-infinity-and-points-with-no-patch-surface)).
- **`1`, `measured`.** The height row and the visibility rows state a surface,
  under every rule below. A measured point's rows may equal the default rows:
  a producer that measures a flat patch every observation sees whole states
  it as measured.

These are the only names the format defines; a legend that names another,
names one twice or is empty is refused, and so is a canonical code other than
`0` or `1` handed to a writer. A later state would be a new name. The status is
data, not a reading of the rows: an unmeasured and a measured point can hold
the same bytes, and only the status says whether the patch was measured. A
point with no patch surface is unmeasured. A point at infinity may be
measured: its codes are only `0` and `−128`, so a measured patch at infinity
states which directions are part of the patch and which of them each
observation sees. The rows of an unmeasured point are fixed so that equal
content has equal bytes.

##### Texels

A patch's square is cut into an `R × R` grid of **texels**, the grid of the
patch bitmap. Texel `(y, x)`, row `y` and column `x` from `0` to `R − 1`, has
its centre at the patch coordinates

```
s = (2x + 1) / R − 1        t = 1 − (2y + 1) / R
```

so columns step along `+u` and rows along `−v`, as the bitmap's do, and the
texel covers the square of side `2 / R` around that centre. Field texel
`(y, x)` and bitmap texel `(y, x)` are the same texel of the same square, so
where a file stores both, `patch_surface_resolution` equals
`patch_bitmap_resolution`.

##### Codes

- **`−128`: excluded.** The texel is not part of the patch, an **excluded
  texel**.
- **`−127` to `127`: included**, at height `h(code)` half-extents along the
  patch frame's normal, where

  ```
  h(code) = code · (32 + |code|) / 20193
  ```

`h(±127) = ±1` exactly (`127 · 159 = 20193`). The step between neighbouring
codes is `(33 + 2|code|) / 20193` half-extents, from the smaller code's
magnitude: about `0.00163` between `0` and `1`, and `0.0141` between `126`
and `127`. A decoder evaluates the formula, or a 256-entry table of it.

`points3d/metadata.json` states this coding in the file as
`patch_height_coding`, an object whose keys and values are exactly:

```json
{
  "excluded_code": -128,
  "excluded": "a texel holding excluded_code is not part of the patch and has no height",
  "formula": "height = code * (32 + abs(code)) / 20193 as a real number, for each code from -127 to 127",
  "unit": "patch half-extents sqrt(|cross(u, v)|), measured from the flat patch square along the patch normal normalize(cross(u, v)), where u and v are the point's rows of patch_u_halfvec_xyz and patch_v_halfvec_xyz"
}
```

It is documentation a reader checks, not a parameter: a file whose object
holds another value, lacks a key or holds another key is refused, so a file
read by eye says what its height bytes are. The half-extent and the normal
are those of [Position in space](#position-in-space).

The patch is its included texels, each displaced from the flat square by its
height. They form one surface with one height at each texel. The height is
measured along the frame's own normal and refers to nothing else: no camera,
no photograph and no viewing direction.

**Encoding a height.** A writer stores the nearest code to the height it
means, a tie going to the smaller magnitude; a height outside `[−1, 1]`, or
one that is not finite, cannot be stored. The midpoint between `h(k)` and
`h(k + 1)`, `k ≥ 0`, is `(2k² + 66k + 33) / 40386`, so the magnitude of the
code of `h` is the number of `k` in `0 … 126` with
`2k² + 66k + 33 < 40386 · |h|`, and its sign is the sign of `h`. The
comparison is made on the product `40386 · |h|` taken in binary64, so for a
height within an ulp of a midpoint the code can be the neighbour of the one
exact arithmetic would give, and it is the same code on every platform.

**Why this curve.** A height error `δ` moves a texel's render by about
`δ · E · sin θ` pixels, `E` the half-extent in the photograph's pixels and `θ`
the angle between the ray and the normal: 0.07 pixel for `δ = 0.005`,
`E = 20` and 45°. Near zero, where a nearly flat patch's heights lie, the
curve's step is 0.00163 half-extents, against 0.0079 for a linear code over
`±1`. The range `±1` covers relief and moderate curvature: a sphere of radius
two half-extents lies `2 − √2 ≈ 0.59` below the tangent plane at the patch's
corner.

##### Position in space

For a finite point, with `C` its Euclidean position (`(x, y, z) / w` of
`points3d/positions_xyzw`), and `u` and `v` its `patch_u_halfvec_xyz` and
`patch_v_halfvec_xyz` rows, the centre of included texel `(y, x)` is

```
X(y, x) = C + s·u + t·v + h(code) · e · n
n = normalize(u × v)        e = sqrt(|u × v|)
```

`n` is the outward normal the frame defines, computed as
[Derived normals](#derived-normals) computes it, so positive heights lie on
the side a front-facing patch shows its observers. `e`, the **half-extent**,
is the square root of the area the half-vectors span; for a square frame,
`u ⊥ v` and `|u| = |v|`, it is `|u|`.

##### Between texel centres

The codes are samples of the surface at the texel centres, and the surface
between them is interpolated. Bilinear interpolation in `(s, t)` is the
default reading; a consumer may sample with another reconstruction filter
where that suits it, as it may when it samples the bitmap's colour. A point
whose nearest texel is excluded is not on the surface.

##### Which texels are included

- **The centre.** The point is on its surface, so the height at the patch
  centre `(s, t) = (0, 0)` is `0`, to within the coding step. The **centre
  texels** are the four texels around the centre at an even `R` (rows and
  columns `R/2 − 1` and `R/2`) and the middle texel at an odd `R`; at least
  one is included in any patch that has an included texel, and the centre
  height is the mean of the included centre texels' heights, which is what
  bilinear interpolation gives there.
- **An occluder or another surface** in front of or behind the patch is
  excluded, even where its height is in range and it touches the included
  region in the grid, unless it is the same surface, continuous with the
  included region: it could hide the continuous surface that other views see
  around it. Where some views see the continuous surface behind an occluder,
  the field holds that surface's height there, and the visibility bits of the
  views the occluder hides are `0` there.
- **A texel that could not be measured** is stored as included, at a height
  that continues its neighbours', or as excluded. No per-texel confidence is
  stored.
- **A patch whose every texel is excluded** says that no surface around the
  point is known. A consumer draws and scores no texel of it.

How a producer decides any of these, continuity among them, is its own
choice.

##### The visibility bits

Each observation has one bit per texel of its point's patch square, on the
same texel grid:

- **`1`**: this observation's photograph shows the patch's surface at this
  texel.
- **`0`**: it does not: an occluder hides it, it falls outside the photograph,
  or the view is unusable there for any other reason.

The bit is `0` at every excluded texel. The **default row**, which every
observation of an unmeasured point holds and a writer with no visibility
information for a new observation of a measured point writes, is `1` at
every included texel of a point with a patch surface, and the zero row for
an observation of a point with no patch surface. For an unmeasured point,
whose every texel is included, it is `1` at every texel.

**Packing.** Row `j` holds observation `j`'s bits in texel order
`i = y · R + x`; bit `i` is bit `i mod 8` of byte `⌊i / 8⌋`, bit 0 the least
significant. When `R²` is not a multiple of 8 the bits after `R² − 1` are
padding and are `0`. `tracks/metadata.json` states the packing in the file as
`patch_visibility_coding`, an object whose keys and values are exactly:

```json
{
  "bit_index": "bit i of an observation's row is texel (y, x) of its point's patch, i = y * patch_surface_resolution + x",
  "bit_order": "bit i is bit (i mod 8) of byte floor(i / 8) of the row, bit 0 the least significant",
  "padding": "the bits of the last byte of a row after the last texel are 0",
  "meaning": "1 where the observation's photograph shows the patch's surface at the texel, 0 elsewhere and at every excluded texel"
}
```

It is checked as `patch_height_coding` is: another value, a missing key or
another key is refused. The rows are parallel to the other `tracks/*` columns,
sorted by `(point_indexes, image_indexes)`, and a writer that sorts the
tracks it was handed moves each row with its observation.

##### Points at infinity and points with no patch surface

- **Points at infinity.** For `w = 0` the patch is a region of the sphere of
  directions with its normal fixed at `−d`, texel `(y, x)` the direction
  `d + s·u + t·v` with `d` the point's `(x, y, z)`; a displacement along the
  normal has no meaning, so only exclusion carries meaning and every included
  texel holds `0`. Unmeasured, it holds the same default rows as a finite
  point: every texel included at height `0`, every bit `1`.
- **Points with no patch surface.** A **point with no patch surface** is a
  point that stores no patch (a zero `u`), or whose patch frame is degenerate
  and so gives no normal ([Derived normals](#derived-normals)); every other
  point, finite or at infinity, has a patch surface. It is unmeasured, and its
  height row and the visibility rows of its observations are all zero, and
  are not read. The rows are fixed so that equal content has equal bytes.
  So the rows of an unmeasured point are the default rows where it has a
  patch surface and zero rows where it has none.

##### Beside the rest of the file

- **No patch surface.** A file without the patch surface, and a version 16
  or 17 file, means what a file whose every point is unmeasured means: every
  texel of a point with a patch surface included at height `0` and every bit
  of its observations `1`, and zero rows for a point with no patch surface
  and its observations. A writer stores the three entries it is handed as it
  is handed them, a patch surface whose every point is unmeasured included;
  it does not leave them out because no point is measured.
- **The point and its frame.** The field is stated in the patch frame's
  coordinates, so a change to the frame (moving the point off its surface,
  resizing, turning or reversing the frame) changes what every stored code
  means. Presence is a property of the file: it carries the three entries
  for every point, or none of them. A writer that changes one point's frame in a file that
  carries the patch surface stores, in that point's rows and status, either
  the measured surface the new frame's patch is or the point unmeasured, with
  its default rows.
- **The patch bitmap.** A measured point's stored bitmap is the colour of its
  surface as its reference observation shows it, and an unmeasured point's
  the render through the flat square, as
  [`patch_bitmaps_y_x_rgba`](#points3dpatch_bitmaps_y_x_rgbanrr4uint8zst-optional)
  defines. Like any bitmap beside a reference `≥ 0`, it is the render as of
  the last render (§ 9, "Keeping it true"): a writer that changes a patch's
  frame without rendering keeps the bitmap, so after an edit that resampled a
  measured patch's rows or left it unmeasured, the bitmap is the colour of the
  surface the point held when it was rendered, until a later render replaces
  it. The bitmap's bytes are not checked against the field.
- **Keypoints.** An observation's keypoint is where the patch centre is seen
  in its photograph. The centre is on the surface at height `0`, so the
  keypoint's meaning is unchanged.
- **The observation readings** of a measured point's observations are taken
  on each one's render through the surface, over the included texels its
  visibility bits mark seen, and their scores against the stored bitmap,
  which follows the surface; an unmeasured point's on the render through the
  flat square ([A measured point](#a-measured-point)).
- **Minimal files.** A minimal file keeps the three entries and the
  resolution key, and drops the bitmaps, which a later render rebuilds at the
  field's resolution.
- **Checked-in files.** The patch surface is part of the reconstruction a
  file holds, so a checked-in ground truth whose patch surface, status
  included, changes is written as a new `_vNN` file, while rewriting a file at
  version 18 with no patch surface keeps its name, since the `_vNN` versions
  the reconstruction, not the format
  ([format-versions.md § What a version change consists of](format-versions.md#what-a-version-change-consists-of),
  [CONTRIBUTING.md § Test data](../../CONTRIBUTING.md#test-data)).

##### Validity

A writer refuses to write, and a reader and a verifier refuse, a file where:

- `has_patch_surface` is `true` without `has_uv_frames`;
- the flag is `true` and any of the three entries is missing, or `false` and
  any of them is present;
- `has_patch_surface` is present and not a boolean; with the flag `true`,
  `patch_surface_resolution` is not a positive integer equal to the `R` of the
  height entry's name, the height entry's or the status entry's `N` is not
  the point count, or the visibility entry's `M` is not the observation count
  or its `B` is not `⌈R² / 8⌉`; with the flag `false`,
  `patch_surface_resolution` is present and not `null`;
- with the flag `true`, `patch_surface_status_names` is missing, not a list
  of names, empty, names a status the format does not define or names one
  twice, or `patch_height_coding` or `tracks/metadata.json`'s
  `patch_visibility_coding` is missing or not exactly the object the format
  states; with the flag `false`, any of the three is present;
- `has_patch_bitmaps` is `true` and `patch_surface_resolution` differs from
  `patch_bitmap_resolution`;
- a stored status code is past the end of the legend, or a canonical status
  handed to a writer is not `0` or `1`;
- a visibility bit is `1` at an excluded texel of its observation's point, or
  a padding bit is `1`, so that equal content has equal bytes;
- a point with no patch surface is measured, or holds a height code other
  than `0`, or one of its observations a visibility bit `1`: it is unmeasured
  and its rows are zero;
- an unmeasured point with a patch surface holds a height code other than
  `0`, or one of its observations a visibility bit `0` at a texel: its rows
  are the default rows;
- a point with a patch surface has an included texel and no included centre
  texel, since the point would not lie on its surface;
- a point at infinity holds a code other than `0` or `−128`, which has no
  meaning.

The rules on the statuses read the status each code resolves to. A version
16 or 17 file that carries any of the three entries or any of the patch
surface's keys is refused
([Version 17 → Version 18](#version-17--version-18)). The bitmap's bytes are
not checked against the field.

##### Size

Raw, `R² + 1` bytes per point and `⌈R² / 8⌉` per observation: 577 and 72 at
`R = 24`, 145 and 18 at `R = 12`. A file whose every point is unmeasured
stores the height array, with zstd at level 3, in under 0.1 byte per point;
measured fields take far more, about 290 to 410 bytes per point at `R = 24`,
which roughly doubles a minimal file
([sfmr-v18-patch-surface.md § Measured size](../drafts/sfmr-v18-patch-surface.md#measured-size)).

### 9. Tracks

Tracks link 2D feature observations to 3D points. Each observation has three components stored in separate columnar files.

The tracks section can also store each observation's **readings** on its own
`R×R` render: its ZNCC self-similarity ellipse, the angle, tilt and zoom of that
render, and its plain and blur-matched scores against the point's stored bitmap
([Observation readings](#observation-readings-optional)). `points3d/`
stores no blur assessment of a point's bitmap: it is a function of the bitmap
alone, which the file holds.

#### `tracks/metadata.json.zst`

```json
{
  "observation_count": 9427,
  "has_feature_indexes": true,
  "has_keypoints_xy": true,
  "has_observation_confidence": false,
  "patch_visibility_coding": {
    "bit_index": "bit i of an observation's row is texel (y, x) of its point's patch, i = y * patch_surface_resolution + x",
    "bit_order": "bit i is bit (i mod 8) of byte floor(i / 8) of the row, bit 0 the least significant",
    "padding": "the bits of the last byte of a row after the last texel are 0",
    "meaning": "1 where the observation's photograph shows the patch's surface at the texel, 0 elsewhere and at every excluded texel"
  },
  "has_observation_readings": true,
  "observation_reading_options": {
    "resolution": 24,
    "sampler": "per_view",
    "score_window": "gaussian_disk",
    "score_window_sigma": 0.6,
    "max_radius": 3,
    "flat_floor": 0.5,
    "noise": 2.0,
    "relative_tolerance": 0.05,
    "anisotropic_threshold": 1.5
  }
}
```

- `observation_count`: number of observations `M`.
- `has_feature_indexes`: `true` in a `sift_files` file, `false` in
  an `embedded_patches` one. Redundant with the top-level `feature_source` but
  kept local to the section so a reader that loads `tracks/metadata.json` alone
  knows which column to expect (mirroring the `points3d/metadata.json` `has_*`
  flags). The top-level `feature_source` decides what a reader reads, and a
  verifier checks the two agree.
- `has_keypoints_xy`: whether the `keypoints_xy` column below is
  present. It is a presence flag, not a mode flag: `true` in every
  file of version 17 or later, of either mode. A version 16 `sift_files` file sets it
  exactly when that file carries the column, and a missing flag is `false`
  there. An `embedded_patches` file of any version carries the column, since
  it is that mode's observation coordinate, and a reader and a verifier refuse
  one whose flag is `false`.
- `has_observation_confidence`: whether the optional
  `observation_confidence` column below is present. Independent of the two flags
  above — it rates observations, which exist in either mode. A missing flag is
  `false`.
- `patch_visibility_coding`: (version 18+) How the patch surface's visibility
  bits are packed, stated in the file. Present exactly when
  `points3d/metadata.json`'s `has_patch_surface` is `true`, and then exactly
  the object [The visibility bits](#the-visibility-bits) gives.
- `has_observation_readings`: (optional) whether the eight
  observation-reading columns are present. Written only when they are. A
  missing flag is `false`.
- `observation_reading_options`: present exactly with `has_observation_readings`
  and required with it, every key required: what the readings were taken
  with, so a reader can tell whether the stored readings are comparable with
  its own. `resolution` is the patch resolution `R` of the renders, in grid
  px; `sampler` the sampler they were made with, `per_view` for the per-view
  rule or `bilinear`, `bilinear_mip` or `anisotropic` for one sampler for
  every view ([The sampler of a render](#the-sampler-of-a-render));
  `score_window` (`uniform`, `gaussian` or `gaussian_disk`) and
  `score_window_sigma` (`null` for `uniform`) the window the scores of an
  unmeasured point were read over, a measured point's scores weighting every
  sample that carries data equally ([The score window](#the-score-window)). `max_radius` is
  the self-similarity reading's `r` in grid px, the largest shift searched and
  the largest radius read; `flat_floor` the template spread, in grey levels,
  under which a channel carries no texture; `noise` the noise `n` between two
  views, in grey levels; `relative_tolerance` the deficit `ε` two views of the
  same surface show
  ([The self-similarity ellipse](#the-self-similarity-ellipse)).
  `anisotropic_threshold` is the threshold `a` of the per-view rule the renders
  were made under, from which a reader works out each render's sampler from
  its stored zoom ([The sampler of a render](#the-sampler-of-a-render));
  `null` where every render used one sampler whatever its zoom.
  `tool_options` records `anisotropic_threshold` for one tool run only, so the
  readings carry their own record.

#### `tracks/image_indexes.{M}.uint32.zst`

Image index for each observation:

- **Shape**: `(M,)` where M = observation_count
- **Data type**: `uint32` (little-endian)
- **Format**: Index into images arrays for each observation
- **Constraint**: MUST be sorted lexicographically by `(point_indexes[i], image_indexes[i])`

#### `tracks/feature_indexes.{M}.uint32.zst` (sift_files only)

Feature index for each observation:

- **Shape**: `(M,)` where M = observation_count
- **Data type**: `uint32` (little-endian)
- **Format**: Index into the per-image `.sift` file; the observation's 2D
  coordinate is `sift[feature_indexes[j]]` for image `image_indexes[j]`.
- **Constraint**: MUST be sorted lexicographically by `(point_indexes[i], image_indexes[i])`
- **Presence**: present in `sift_files` files (`has_feature_indexes = true`);
  **absent** in `embedded_patches` files, where `keypoints_xy` carries the
  coordinate directly.

#### `tracks/keypoints_xy.{M}.2.float32.zst`

The inline 2D keypoint for each observation:

- **Shape**: `(M, 2)` where M = observation_count
- **Data type**: `float32` (little-endian)
- **Format**: `(u, v)` in image pixel coordinates of `images[image_indexes[j]]`,
  origin = image top-left, half-pixel-center convention (the pixel in column `x`,
  row `y` has its centre at `(x+0.5, y+0.5)`). Sub-pixel values are expected.
- **Constraint**: finite, and within `[0, width) × [0, height)` of the image's
  camera intrinsics (the in-frame test used for a projected point). MUST be
  sorted lexicographically by `(point_indexes[j], image_indexes[j])`, parallel to
  the other `tracks/*` arrays.
- **Meaning**: the observation's 2D coordinate. In an `embedded_patches` file it
  additionally anchors that observation's patch — see
  [Observation source](#observation-source). In a `sift_files` file it
  is the file's own statement of where observation `j` sits, so a consumer that
  has the `.sfmr` alone still reads every observation's coordinate. A consumer
  resolving that coordinate reads this column in preference to
  `sift[feature_indexes[j]]`, and the two need not agree: a producer may write a
  refined position that no `.sift` file holds. The `.sift` files stay the
  referenced source of the feature itself (descriptor, scale, affine shape).
- **Presence**: `has_keypoints_xy = true`. Required in every file of version
  17 or later, of either mode: a writer refuses a `sift_files` file without it, and
  a reader and a verifier refuse a `sift_files` file of version 17 or later whose
  `has_keypoints_xy` is `false` or absent, or that lacks the entry. A version
  16 `sift_files` file may lack it. A reader MAY build the column for such a
  file from `sift[feature_indexes[j]]`, but only when every `.sift` it reads
  matches the file's `sift_content_hashes` entry for that image, since a
  `.sift` with another hash is a different extraction whose feature indexes
  name other features. The column is one row per observation, so a reader
  that cannot resolve every row leaves it absent, and such a file cannot be
  written at the current version until the column is supplied.

The writer rejects a `sift_files` file that also carries the `embedded_patches`
image-identity column (`images/image_file_hashes`), and an `embedded_patches`
file that carries any of the `.sift`-link columns: no file states both ways of
identifying an observation. `keypoints_xy` is outside that exclusivity — it
identifies nothing on its own, so it may accompany `feature_indexes`.

#### `tracks/observation_confidence.{M}.uint8.zst` (Optional)

Per-observation confidence in how well the observation agrees with its point's
appearance: the observation's **blur-matched ZNCC against the point's stored
patch bitmap**, the render of its reference observation
(`reference_observations` below), read at the observation's keypoint, the
bitmap alone blurred to the observation's sharpness where it is sharper along
every direction, as [The samples a reading
covers](#the-samples-a-reading-covers) defines the score. The reference
observation itself scores `1.0`.

A writer that does not score an observation carries its row unchanged. A
file saved from a file of an older version can therefore still hold, in a row
no writer has scored since, a score an older writer stored: before version 13
the writers of this column stored other scores (a leave-one-out ZNCC against
the mean of the track's other views, or a ZNCC against the template a search
used), and nothing in the file tells them apart.

- **Shape**: `(M,)` where M = observation_count
- **Data type**: `uint8` (little-endian)
- **Format**: `0` means the observation carries **no data-derived support** — no
  writer measured it. It is *not* a claim that the observation is poor, and a
  reader must not treat it as the bottom of the scale. A measured ZNCC `z` is
  stored as `round(255 · clamp(z, 0, 1))`, so measured values occupy
  `1..=255`, with `255` for the reference observation. A writer stores `0`
  for a row it has no score for, and stores a measured score that would round
  to `0` as `1`; a reader reads a `0` as a row with no score. Consumers must
  treat the value monotonically (higher = agrees better), never switch on
  exact codes.
- **Constraint**: parallel to the other `tracks/*` arrays, so it follows the same
  lexicographic `(point_indexes[j], image_indexes[j])` order and is permuted in
  lockstep when the writer sorts.
- **Presence**: independent of `feature_source` — an observation has a score
  whether a `.sift` feature index or an inline keypoint backs it. Present only when
  `has_observation_confidence` is `true`. An absent array means **no information**,
  which is not "every observation agrees".
- **Writer responsibility**: the array passes through the writer untouched. A
  writer that appends observations and also supplies this column is responsible for
  extending it — a newly created observation nothing has measured takes `0`.

- **Beside the readings**: the blur-matched score of the
  [observation readings](#observation-readings-optional)
  (`tracks/blur_matched_bitmap_zncc_deficit`, `1 −` the score in `float16`)
  holds the same score, except on a row whose writer scored the observation
  against the render of the point's reference observation, which it searched
  with, rather than against the stored bitmap: there this column holds the
  score against that render and the reading the score against the stored
  bitmap. A reader that has both reads the reading's score; this column
  stays, since it is present without the readings.

**Why it exists**: an observation that matches its point's appearance well and
one that matches it poorly are indistinguishable in `keypoints_xy`, which records
where the observation is and nothing about how well it agrees. A reader that
wants to **select the observations of a track that agree best** — to render
from, to measure against, or to compare a track's images by — has otherwise to
re-derive that from the source images.

#### `tracks/point_indexes.{M}.uint32.zst`

Point index for each observation:

- **Shape**: `(M,)` where M = observation_count
- **Data type**: `uint32` (little-endian)
- **Format**: Index into the points3d arrays for each observation. A track is a
  track regardless of the referenced point's `w`; the finite/infinity
  distinction is a property of the point, never of the observation.
- **Constraint**: MUST be sorted lexicographically by `(point_indexes[i], image_indexes[i])`

#### `tracks/observation_counts.{N}.uint32.zst`

Observations per point:

- **Shape**: `(N,)` where N = point_count
- **Data type**: `uint32` (little-endian)
- **Format**: Number of observations for each 3D point
- **Constraints**:
  - Sum must equal observation_count
  - Every value must be >= 1 (every 3D point must have at least one observation)

#### `tracks/patch_visibility_y_x_bits.{M}.{B}.uint8.zst` (Optional, version 18+)

Per observation, its visibility bits, one per texel of its point's patch
square, packed `B = ⌈R² / 8⌉` bytes a row: the per-observation part of the
[patch surface](#patch-surface-optional-version-18), present exactly with
`points3d/patch_height_codes_y_x` and `points3d/patch_surface_status`, where
§ "The visibility bits" defines it.

#### `tracks/reference_observations.{N}.int32.zst` (with the patch frame)

Which observation each point's patch bitmap is, or is to be, rendered from:

- **Shape**: `(N,)` where N = point_count
- **Data type**: `int32` (little-endian)
- **Format**: Per point, the index of its **reference observation** among the
  point's own observations, `0` to `observation_counts[i] − 1`, counting from
  the start of the point's run in the tracks (which are sorted by
  `(point_indexes, image_indexes)`, so a point's observations are one
  contiguous run). It names the observation the point's bitmap is, or is to
  be, rendered from. Where the file stores `patch_bitmaps_y_x_rgba`, the
  point's row is that observation's `R×R` render: through the point's patch
  re-anchored on that observation's keypoint ([The embedded-patch feature
  relationship](#the-embedded-patch-feature-relationship)), and, for a point
  the [patch surface](#patch-surface-optional-version-18) states measured,
  through its surface, with no colour at the texels that observation's
  visibility bits mark unseen
  ([`patch_bitmaps_y_x_rgba`](#points3dpatch_bitmaps_y_x_rgbanrr4uint8zst-optional)),
  at `R`, with the sampler [The sampler of a render](#the-sampler-of-a-render)
  gives for that view. Where the file stores no bitmaps, a writer that later
  renders them renders the point from this observation, so dropping the
  bitmaps and adding them again gives the same bitmaps. A writer picks a
  point's reference observation, where it has to pick one, by a rule of its
  choosing; a reader needs only the index. `-1` where the point has no
  reference observation in use: none in its track, or, after a writer that
  aligns keypoints and renders bitmaps, a stored one that writer could no
  longer render usefully and no observation to replace it (see "Keeping it
  true"). A stored bitmap is then not the render of one of its observations
  -- a fused mean, or the render of an observation that has since been
  removed from the point -- and a writer that later renders the point picks
  one of its observations and records it here.
- **Presence**: required in a file whose `points3d/metadata.json` has
  `has_uv_frames: true`, and absent otherwise, so it needs no flag of its own.
  It is present with the patch frame, not with the bitmaps: a file without
  bitmaps keeps the column and its references. A reader and a verifier refuse the
  column present without the patch frame
  ([File Structure](#file-structure)), and a
  value that is neither `-1` nor within its point's run; a writer refuses the
  column missing beside a patch frame, present without one, or out of range. All
  three accept a reference other than `-1` in a file without bitmaps.
- **Keeping it true**: where a stored bitmap and a reference `≥ 0` are both
  present, the bitmap is that observation's render as of the last render.
  - A writer that removes a point removes its row, so a point filter leaves
    every surviving point's index unchanged.
  - A writer that removes or reorders a point's observations moves the index
    with the reference observation, and writes `-1` where it removes the
    reference observation itself; it keeps the point's bitmap, which is then
    the render of an observation the point no longer has, until a later
    render replaces it. A writer that replaces a point's track moves the index
    to the observation of the same image in the new track, where it has one.
  - A writer that moves geometry (the poses, a similarity, the keypoints, a
    normal or the patch frame) keeps the index, so the bitmap rendered after
    it is rendered from the same observation. That includes a writer that
    zeroes a point's patch frame: the point then has no patch and a zero
    bitmap row, and keeps its reference, since the observation is still in
    its track, so a later render that gives it a frame again renders from it.
  - A writer that renders the bitmaps renders each point that has a reference
    from that observation. For a point at `-1` it picks an observation and
    records it, or, where it finds none it can render, writes a zero row and
    keeps `-1`.
  - The exception is a writer that aligns the keypoints of a point's
    observations to one of them and renders the bitmaps from them: it records
    the observation the views were aligned to, so the keypoints, the bitmap
    and the reference name the same observation. Where the stored reference
    can no longer be rendered usefully (the centre of its render does not
    land on its photograph at its keypoint, or it sees the patch more
    obliquely than the writer's limit), the writer replaces it with another
    observation, or with `-1` and a zero bitmap row where it finds none; the
    stored observation can stay in the track.
  - A writer that drops the bitmaps, or writes none, keeps each stored
    reference `≥ 0`, even one it could not align to, since no bitmap is
    written for it to disagree with. Where a point is at `-1`, or its
    reference observation left its track, it may record the observation it
    aligned the point's views to.

#### The sampler of a render

A render of an observation, a stored bitmap or the tile the [observation
readings](#observation-readings-optional) are read on, samples the photograph
where the map from the patch grid lands. Let `σ_major ≥ σ_minor` be the
singular values of that map's Jacobian, in photograph px per grid px. The
photograph's **pyramid** has the photograph as level 0, and each level above
is the one below halved, each pixel the rounded mean of a 2×2 block, with an
odd last row or column dropped. The file names three samplers, each of which
reads, at each grid sample, the singular values of the Jacobian at that
sample:

- `bilinear`: one bilinear sample of level 0 per grid sample.
- `bilinear_mip`: one bilinear sample of level
  `l = round(log2 max(σ_major, 1))`, capped at the pyramid's top level, per
  grid sample, so the level is chosen by the more compressed axis.
- `anisotropic`: the mean of `N = ceil(σ_major / max(σ_minor, 1))` bilinear
  samples, at most 16, spread over one grid px along the more compressed
  direction, each blended between the two levels around
  `log2 max(σ_minor, 1)`, so the level is chosen by the less compressed axis.

The **per-view rule** with threshold `a` (`per_view` in
`observation_reading_options`, with `a` its `anisotropic_threshold`) picks
one sampler for the whole render from the singular values at the patch
centre alone, which are the reciprocals of the render's zoom as
`tracks/zncc_self_similarity_zoom` stores it, `σ_major = 1/least` and
`σ_minor = 1/most`. It renders a view with `anisotropic` when
`σ_major ≥ √2` and

```
L = 2^l / max(σ_minor, 1) ≥ a,    l = round(log2 max(σ_major, 1)), not capped
```

and with `bilinear_mip` otherwise, which includes a view whose Jacobian has
no value because its patch centre does not project. `L` is how many times
coarser `bilinear_mip` reads the less compressed axis than that axis's own
compression needs. So a reader that has a render's stored zoom and `a` knows
the render's sampler, except within the `float16` rounding of the stored zoom
of a boundary of the rule.

#### Observation readings (Optional)

Each observation's readings on its own `R×R` render: the render through the
point's patch re-anchored on the observation's keypoint, at the point's patch
resolution `R` (`points3d/metadata.json`'s `patch_bitmap_resolution`, or the
writer's resolution where the file stores no bitmaps), with the sampler
`observation_reading_options` names, by the per-view rule or one for every
view ([The sampler of a render](#the-sampler-of-a-render)). For a point whose [patch
surface](#patch-surface-optional-version-18) is measured the render follows
its surface ([A measured point](#a-measured-point)). That render is the tile
the stored bitmap is rendered as, and it is never stored, so reading it again
needs the photograph; the file stores the readings so that a consumer without
the photographs can use them.

Eight columns, parallel to the other `tracks/*` arrays (sorted by
`(point_indexes, image_indexes)` and permuted in lockstep by a writer that
sorts), present or absent together, flagged by `has_observation_readings`.
The entries:

| Column | Shape, type | Meaning |
|---|---|---|
| `tracks/zncc_self_similarity_ellipse_axes.{M}.2.float16.zst` | `(M, 2)` `float16` | Semi-major and semi-minor axis lengths of the whole render's ZNCC self-similarity ellipse ([The self-similarity ellipse](#the-self-similarity-ellipse)), grid px. The semi-major axis is the ZNCC self-similarity radius, each axis capped at `max_radius` |
| `tracks/zncc_self_similarity_ellipse_axes_is_at_least.{M}.2.uint8.zst` | `(M, 2)` `uint8` | `1` per axis where the true length may be larger, `0` otherwise, by the rules of [The self-similarity ellipse](#the-self-similarity-ellipse) |
| `tracks/zncc_self_similarity_ellipse_major_angle.{M}.float16.zst` | `(M,)` `float16` | Angle of the major axis from the patch's `u` axis towards its `v` axis, radians in `[0, π)`; `NaN` where the ellipse is a circle and has no direction |
| `tracks/zncc_self_similarity_cos_view_angle.{M}.float16.zst` | `(M,)` `float16` | `cos θ = −n · d̂` of the render: `n` the re-anchored patch's outward normal, `d̂` the unit ray from the camera centre through the observation's keypoint. Positive where the patch faces the camera |
| `tracks/zncc_self_similarity_tilt_angle.{M}.float16.zst` | `(M,)` `float16` | `α`, the angle of the render's tilt direction (`d̂` projected into the patch plane) from the patch's `u` axis towards its `v` axis, radians in `[0, π)`; `NaN` where the view faces the patch head on (within 0.1°) |
| `tracks/zncc_self_similarity_zoom.{M}.2.float16.zst` | `(M, 2)` `float16` | `[least, most]` zoom of the render: `[1/σ_major, 1/σ_minor]` of the Jacobian of the patch grid into the photograph at the patch centre, grid px per photograph px; `∞` for a zoom of 65,520 or more |
| `tracks/plain_bitmap_zncc_deficit.{M}.float16.zst` | `(M,)` `float16` | The ZNCC deficit `1 − z` of `z`, the render's plain ZNCC against the point's stored bitmap. `0` for the reference observation, whose score is `1` and not computed |
| `tracks/blur_matched_bitmap_zncc_deficit.{M}.float16.zst` | `(M,)` `float16` | The ZNCC deficit `1 − z` of `z`, the render's blur-matched ZNCC against the point's stored bitmap ([blur-matched-zncc.md](../core/patch/blur-matched-zncc.md) § "Scores against the stored bitmap"). `0` for the reference observation |

- **A record of a render.** The angle, tilt and zoom columns record the
  geometry of the render the readings were taken on, not the file's current
  geometry. Bundle adjustment moves the poses and a refit moves a normal; the
  row stays the record of the render it names, as a keypoint stays the
  measurement it was. No reader applies a tolerance to treat a row as a
  reading of another render. A consumer that needs the current render's
  reading and has the photographs compares the row's angle, tilt and zoom
  with the current geometry and reads again where they differ.
- **The fallback render.** Where the observation has no anchor (its
  keypoint's ray is at or past a right angle to the line of sight to the
  point, [The embedded-patch feature relationship](#the-embedded-patch-feature-relationship)),
  the render uses the stored patch without re-anchoring, and `d̂` is the ray
  to the patch's centre.
- **Not measured.** `NaN` in the axes means the observation was not measured:
  its angles and zoom are then `NaN` and its flags `0`. `NaN` in a score means
  the score was not read, as where the point has no stored bitmap: such a row
  has axes and no scores. A row can be `NaN` throughout.
- **What is not stored.** No ratio to the track's shortest radius, no weight,
  no covariance: those depend on the rest of the track and on constants still
  being tuned. Nor the middle-square and per-cell readings, nor the stored
  bitmap's own readings and blur assessment, which are read from the bitmap.
- **Units.** The grid px are those of the point's `R`, so the axes convert to
  scene units through the point's patch half-extents.
- **Size.** 20 bytes an observation before compression, against 38 with
  `float32` columns. The float columns compress little, the flags column to
  almost nothing. With zstd at level 3, the seven float columns of a
  reconstruction of `kerry_park` (3,602 observations) take 111,776 bytes as
  `float32` and 54,268 bytes as the file stores them; those of
  `dino_dog_toy_ground_truth_v01` (23,432 observations) 728,861 and 344,563.
  The two scores alone take 22,754 and 12,063 bytes on Kerry, 151,187 and
  77,893 on dino.
- **Why `float16` for the five self-similarity columns.** Each needs about
  three significant digits, and `float16` keeps a relative rounding error of
  at most `2^-11 ≈ 4.9 · 10^-4` over its normal range, which is the largest
  error measured in each of the five columns of both files above. The angles
  lie in `[0, π)`, where the spacing of `float16` is at most `2^-9`, a
  resolution of about 0.002 rad (0.11°); rounding keeps an angle below `π`,
  since the largest `float32` below `π` rounds down to 3.140625. The axes are
  at most `max_radius`, a few grid px, and the zoom is a ratio of pixel sizes
  near 1 (0.075 to 33 in both files). `cos θ` is read as the foreshortening
  factor, where an absolute error of at most `2^-12 ≈ 2.4 · 10^-4` is
  negligible. The angle it implies is coarse near head on: the stored values
  below 1 start at `1 − 2^-11`, about 1.8°, so a view within about 1.3° of
  head on reads back as 0°. The sign, which says whether the patch faces the
  camera, survives rounding, and the tilt column, not `cos θ`, says whether
  the view faces the patch head on.
  `NaN` and `±∞` are `float16` values, so a row with nothing measured and an
  ellipse or a view with no direction keep their `NaN`. A writer rounds a zoom
  of 65,520 or more to `∞`, as IEEE 754 rounding does, rather than refuse the
  file: such a render squeezes the patch to under 1/65,504 of a photograph px
  along one axis, and `∞` still says that the zoom is more than any stored
  value.
- **Why the scores are stored as their deficits.** A covariance reads
  `1 − ZNCC`, the score's [ZNCC deficit](../GLOSSARY.md), and near a good
  match that difference is small: at a score of 0.98 one step of the `uint8`
  `observation_confidence` is a fifth of it, and the score itself in
  `float16` would be no better, since `float16`'s spacing just below 1 is
  `2^-11 ≈ 4.9 · 10^-4`, 2.5% of the 0.02 that `1 − ZNCC` is at 0.98. Stored
  as the deficit, the value keeps `float16`'s relative precision, a rounding
  error of at most `2^-11` of `1 − ZNCC`, all the way to a perfect match,
  which meets the covariance's need. Scores lie in `[−1, 1]`, so the deficit
  lies in `[0, 2]`, inside `float16`'s range; the reference observation's
  score of exactly 1 stores 0, and a score not read stays `NaN`. The smallest
  non-zero deficit in the ground-truth files is `4.75 · 10^-3`
  (`kerry_park`), a normal `float16`, and the largest relative rounding error
  of a deficit there and in the dino file is `4.86 · 10^-4`. The deficit
  columns take `_deficit` after the names of the scores, so no column named
  for the score holds anything else. Both scores are stored because each needs
  the photograph to read again.
- **Rounded by the writer.** The rows are computed and held in memory as `f32`,
  the scores as the scores. A writer rounds each value of the five
  self-similarity columns to the nearest `float16`, ties to even, and stores
  the deficit `w = 1 − z` of each score, computed in `f32` and rounded the same
  way; it folds the stored bytes into `tracks_xxh128`. A reader widens each
  value back to `f32`, which is exact, and reads each score as `1 − w` in
  `f32`. Once `w` is a `float16` in `[0, 2]`, `1 − w` and `1 − (1 − w)` are
  exact in `f32`, so a score read back is stored again as the same `w`, and a
  file read and written again stores the same bytes and the same content
  hash. The same holds for the sharpness.
- **Keeping the readings true.** A writer that renders an observation's tile
  reads it again and writes the row; a writer without the photographs carries
  each row with its observation; a writer that replaces an observation's
  photograph clears the row; a writer that changes a point's reference
  observation reads its observations' scores against the new bitmap, or clears
  them (`NaN`) where it does not render them. Writers that write a bitmap
  rendered again from the same reference, at the same resolution with the
  same sampler, keep the scores as records.
- **One set of options per column.** Every row stands under
  `observation_reading_options`. Readings taken at another resolution, with
  another sampler or score window, or with other reading settings are not
  comparable, so a writer whose rows would stand under other options than the
  stored ones writes those rows with nothing measured rather than mix them,
  and a writer that reads every observation again carries a row it did not
  read (a point without a patch, a photograph not to hand) only where the
  stored options are its own. **Bitmaps at another resolution or from another
  sampler drop the readings**: once the file's bitmaps are renders at another
  `R`, or made with another sampler, than the readings record, no row
  describes a render the file names, scores or radii, so the columns go. A
  bitmap column states its `R`, so the resolution half of that rule can be
  checked wherever bitmaps are set; nothing in the file records which sampler
  made a bitmap, so the writer that renders the bitmaps is responsible for the
  sampler half. A writer that only reads rows under other options than the stored
  ones marks its own rows as not measured and leaves the others.
- **Absent.** A file without the flag reads with no readings.

##### The self-similarity ellipse

The first three columns record the render's **ZNCC self-similarity
ellipse**: how far the render can slide over itself, by whole grid px, and
still look as much like itself as a true match between two views would. A
writer computes it from the render's `R×R` samples alone, the whole render
as the template, under the `max_radius` `r`, `flat_floor`, `noise` `n` and
`relative_tolerance` `ε` of `observation_reading_options`. Shifts are in the
render's grid, `x` column-right and `y` row-down.

1. **The channels.** Each colour channel of the render is read on its own,
   in its 8-bit sample values, the grey levels `0` to `255`: the one channel
   of a grey render, or red, green and blue. Alpha is never read as a colour.
   Which samples carry data is
   [The samples a reading covers](#the-samples-a-reading-covers).
2. **The surface.** For each whole-pixel shift `d = (dx, dy)` with
   `|dx|, |dy| ≤ r`, the overlap `O_d` is the samples `k` where `k` and
   `k + d` both lie in the render and both carry data. In channel `c`,
   `z_c(d)` is the ZNCC of the samples at `k` with the samples at `k + d`
   over `O_d`, every sample weighted equally and each side centred by its own
   mean over `O_d`. A standard deviation here is the root mean square of the
   centred values, dividing by the sample count. A channel is **textured**
   where its standard deviation `s_c` over `O_0`, the samples that carry
   data, is at least `flat_floor`.
   `z(d)` is the mean of `z_c(d)` over the textured channels, leaving out at
   that shift a channel whose samples at `k` have a standard deviation over
   `O_d` under `flat_floor`. A channel whose samples at `k + d` have a
   centred sum of squares under `1e-6` takes part with `z_c(d) = 0`, and a
   shift whose overlap is empty or leaves no channel has `z(d) = 0`.
   `z(0) = 1`.
3. **The level.** `τ = ε + mean_c (n / s_c)²`, the mean over the textured
   channels: the deficit a true match of the render between two views shows.
4. **The region.** Every shift `d`, whole or fractional, of the square
   `|dx|, |dy| ≤ r` where the surface, taken as bilinear between the
   whole-pixel shifts, is at or above `1 − τ`. All of the square counts, so a
   second lobe, where the texture matches itself again, is part of the region
   as the lobe about `d = 0` is.
5. **The ellipse.** With `A` the region's area and
   `M = (1/A) ∫_region d dᵀ dd` its second moments about `d = 0`, not about
   its centroid, the ellipse is `dᵀ E⁻¹ d = 1` with `E = 4M`: its semi-axes
   are `2√λ₁ ≥ 2√λ₂` for the eigenvalues `λ₁ ≥ λ₂` of `M`, each capped at
   `r`, and its major axis is the eigenvector of `λ₁`. In the grid the major
   axis lies at `½·atan2(2·M_xy, M_xx − M_yy)` from `x` towards `y`, taken
   into `[0, π)`; it has no direction where `λ₁ − λ₂` is at most
   `1e-12·(λ₁ + λ₂)`. The grid's `x` runs along the patch's `u` and its `y`
   along `−v`, so the stored angle, from `u` towards `v`, is the grid angle
   negated and taken into `[0, π)`.
6. **No texture, no data.** A render with no textured channel matches itself
   at every shift: its ellipse is a circle of radius `r`, both axes flagged
   and no angle. A render with no sample that carries data has no ellipse,
   and its row is not measured.
7. **When an axis is "at least".** An axis is flagged where the true length
   may be larger than the stored one:
   - **The cap.** An axis that reaches `r` is capped and flagged.
   - **A run-off.** The region runs off the square where a whole shift at or
     above the level on the square's border has a neighbour one step along
     `x` or `y` outside the square. Any run-off flags the major axis.
   - **The minor axis of a run-off** stays unflagged only where every
     run-off is along the same grid axis `j`, each holds its width along the
     other axis `k`, and `2·√max(M_kk, m_k)` is at most the minor axis plus
     `1e-4`. A run-off at border shift `c` holds its width when the run
     `a ..= b` of whole shifts at or above the level along `k` through `c`
     on the border line has a neighbour inside the square past each end;
     every shift `a ..= b` of the line one step inside is at or above the
     level; the inner line's run through `a` also has a neighbour inside the
     square past each end; and the border run's end crossings `low` and
     `high` lie within the end crossings of the inner line's run, to within
     `1e-4`. Each
     crossing is interpolated linearly along the edge past the run's end,
     `low = a − (z_a − (1 − τ)) / (z_a − z_{a−1})` and
     `high = b + (z_b − (1 − τ)) / (z_b − z_{b+1})`. `m_k` is the largest
     over the run-offs of `(high³ − low³) / (3·(high − low))`, the border
     run's mean square along `k`, or `low²` where `high = low`.

   The surface has a value at every shift of the square, so these are the
   only reasons an axis is flagged: without a run-off, only the cap flags
   one.

[zncc-self-similarity-radius.md](../core/patch/zncc-self-similarity-radius.md)
explains the reading: why the level is `τ`, why an ellipse of the whole
region and not a curvature at its peak, and why the run-off rules bound the
true lengths as they do.

##### The score window

`score_window` weights each sample of the `R×R` render, at row `i` and
column `j`, by its place `s = (j + ½)·2/R − 1`, `t = (i + ½)·2/R − 1` on the
patch square, which spans `[−1, 1]²`:

- `uniform`: `1` at every sample.
- `gaussian`: `exp(−(s² + t²) / (2σ²))`.
- `gaussian_disk`: the same inside the square's inscribed disc,
  `s² + t² ≤ 1`, and `0` outside it.

`σ` is `score_window_sigma`, in the units of `s` and `t`, so a `σ` of `1` is
half the side of the patch square.

**The window follows the render.** A score of renders on the flat square
weights its samples by the window. A score of renders through a measured
point's surface weights every sample `1`: which of its samples carry data,
the included texels each observation sees and the reference sees, is what
the surface measured, and that mask takes the window's place, so a corner
the surface includes counts as much as the centre. A score that compares a
render through the surface with one on the flat square weights its samples
by the window, since the mask does not say which samples of the flat render
to read. A measured point's stored bitmap and its observations' renders are
all through its surface, so its stored scores weight every sample `1`; an
unmeasured point's, and every point's of a file without the patch surface,
are on the flat square and take the window. A writer's own scores of a
point follow the same rule, render by render.

A score is the windowed ZNCC of the render and the bitmap over the samples
with weight above `0` that carry data in both ([The samples a reading
covers](#the-samples-a-reading-covers)): in each colour channel, the ZNCC
with every sum weighted by these weights and each side centred by its
weighted mean, a channel left out where either side's weighted centred sum
of squares is at most `1e-6`, and the channels' ZNCCs averaged.

##### The samples a reading covers

A sample of an observation's render **carries data** where its place lands
on the observation's photograph, and, for a measured point, where its texel
is included and the observation's visibility bit is `1` there ([A measured
point](#a-measured-point)). A sample that carries no data is left out of
every reading, so no reading depends on what a writer puts in it:

- **The ellipse** is the overlap reading of the render: at each shift, the
  template is correlated with the moved window over only the samples where
  both the sample and the moved sample carry data
  ([The self-similarity ellipse](#the-self-similarity-ellipse)). A render whose ellipse has no reading, as one
  with no sample that carries data has none, is not measured: its row has `NaN` axes, angles, zoom and scores and `0` flags.
- **The angle, tilt and zoom** are those of the render's mapping at the
  patch centre, the patch re-anchored on the keypoint; they read no sample.
- **The scores** are the windowed ZNCC of the render and the stored bitmap
  over the samples that carry data in the render and colour in the bitmap
  (alpha above `0`), weighted by the score window, or each weighted equally
  for a measured point ([The score window](#the-score-window)), and `NaN`
  where fewer than eight such samples have weight or no colour channel is
  textured over them. The **blur-matched** score is the same ZNCC with the
  bitmap alone blurred first where it is the sharper of the two, and the
  plain score elsewhere. With `M_b` the semi-major axis of the bitmap's
  self-similarity ellipse and `m_o` the semi-minor axis of the render's, each
  read as [The self-similarity ellipse](#the-self-similarity-ellipse) reads a
  render, over its own samples that carry data (the bitmap's: those with
  colour) and under the same options, the bitmap is blurred when `M_b < m_o` and the target
  `t = min(m_o, 2)` grid px is at least `1.25 · max(M_b, 0.05)`. The blur is
  an isotropic Gaussian applied by normalized convolution over the bitmap's
  samples with colour, so a sample without colour neither gives nor receives
  a value; its `σ`, at most 3 grid px, is the width at which the bitmap's
  semi-major axis reaches `t`, with `M_b²` read again on the bitmap blurred by
  `σ` = 0.4 and 1 grid px and taken as piecewise linear in `σ²` through
  those readings, a reading shorter than the one before it passed over, and
  extended past the last along its last piece that grew
  ([blur-matched-zncc.md](../core/patch/blur-matched-zncc.md) § "Scores
  against the stored bitmap" says why). Where either ellipse has no reading,
  or the blurred readings do not grow, the blur-matched score is the plain
  one.

These are the samples every writer of the readings has
read since the readings were first stored, so the rule holds for the readings
of a version 16 or 17 file as for those of a later one.

##### A measured point

An observation of a point whose patch surface is measured is read on its
render through the surface: each sample the photograph where its texel's
place on the surface ([Position in space](#position-in-space)) projects, the
surface stated on the patch re-anchored on the observation's keypoint, as the
square is re-anchored, so the patch centre, at height `0`, stays on the
keypoint's ray. The samples that carry data are those of the included texels
the observation's visibility bits mark `1`, on the photograph; at a render
resolution other than the surface's, a sample takes the height the format's
default reading gives at its place ([Between texel centres](#between-texel-centres))
and the inclusion and bit of its nearest texel. The viewing angle and the
tilt are those of the re-anchored patch frame's normal, as their columns
define them, not of the surface's tangent at the centre. The zoom is that of
the displaced mapping: the Jacobian at the patch centre of the map from the
patch grid, through the surface's heights, into the photograph. The scores are against the stored bitmap, which for such a point
is its surface as the reference observation shows it, alpha `0` at the texels
the reference does not see, so a score covers the included texels both the
observation and the reference see, each weighted equally ([The score
window](#the-score-window)). An unmeasured point, and every point of a
file without the patch surface, are read on the render through the flat
square, which is the same render with every height `0` and every bit `1`. A
measured point at infinity has no heights, so only its excluded texels and
its observations' bits change its render.

So the readings are those of the patch the point holds: a measured point's
rows are the readings of its render through the surface, and an unmeasured
point's the readings of its render through the flat square. The point's
status says which. A writer that carries a row across a change of the patch's
surface without reading it again breaks this rule;
[sfmr-v18-patch-surface.md](../drafts/sfmr-v18-patch-surface.md#what-is-built-and-what-is-not)
tracks them.

### 10. Annotations (Optional, version 17+)

The `annotations/` section stores **annotations**: what a person marked in the
photographs, by the places that say where something of the scene is. It has
one subdirectory per **kind** of annotation, each with its own
`metadata.json.zst` and columns. There are two kinds: the
[distance](#distances-annotationsdistance), a stated length between two
places, under `annotations/distance/` (version 17+, under
`measurements/distance/` before version 22), and the
[edge](#edges-annotationsedge), a polyline drawn along an edge of the scene,
under `annotations/edge/` (version 21+). An annotation whose kind states a
quantity, as a distance does, is a **measurement**; an edge states none.

- A kind is present if and only if its `metadata.json.zst` is, and has at
  least one row then. Its count is a top-level `metadata.json.zst` key named
  for the kind, `annotation_<kind>_count` (`annotation_distance_count`,
  `annotation_edge_count`), present if and only if the kind is, and the
  kind's own metadata holds it under the same name.
- The section is present if and only if at least one kind is, and absent when
  there are no annotations.
- One section hash, `annotations_xxh128`, covers the entries of every kind
  present, in lexicographic path order, and is folded into `content_xxh128`
  ([Content Hash](#2-content-hash-content_hashjsonzst)).
- An entry under `annotations/` that is not an entry of a kind this version
  defines, such as one in another subdirectory, is an unknown entry: a reader
  reads the file as if the entry were absent, and no hash covers it, as for
  an unknown entry anywhere in the file
  ([format-versions.md](format-versions.md#when-a-formats-version-changes)).
  A new kind is a new optional entry and so changes the version.

A row's label follows the rule for [labels](#labels). A place a kind marks in
a photograph, a distance's present **endpoint** or an edge's **vertex**, is an
index into `images/` and an `(x, y)` pixel of that image, in one form and
under one validity rule.

#### Distances (`annotations/distance/`)

The distance kind stores physical distances between pairs of points observed
in images of the reconstruction, each measured independently of the
reconstruction. In a file of version 17 to 21 its entries are under
`measurements/distance/` and its count is `distance_measurement_count`
([Version 21 → Version 22](#version-21--version-22)). Each row records a stated
length, its physical unit, the pair of images in which the two endpoints were
observed, the sub-pixel image coordinates of both endpoints, and a
human-readable label.

The stated length and each endpoint are optional, so a row can be stored
while it is still being placed, or kept as a ruler that only reads the
reconstruction's distance between two places. An absent value is stored as a
sentinel, as the [per-point constraints](#per-point-constraints-optional) store
an unconstrained point (`NaN` in `points3d/constraint_distances`, `0xFFFFFFFF`
in `points3d/constraint_reference_images`): a row that states no length
stores `NaN` in `distances`, and an absent endpoint stores `0xFFFFFFFF` in
`image_indexes` and `NaN` for both of its coordinates in `endpoints_xy`. The
unit and the label are required on every row.

**Why image observations rather than 3D point indexes.** Each endpoint is
stored as an image index and pixel coordinate `(x, y)` rather than an index
into `points3d/` because a distance may join 3D points that have no
clear definition in the reconstruction yet. Once the square of an observation
in that image, in a patch-based `.sfmr`, covers the coordinate, the point's
patch maps the coordinate to a 3D point
([core/reconstruction/measurement-endpoint.md](../core/reconstruction/measurement-endpoint.md)).

##### `annotations/distance/metadata.json.zst`

```json
{
  "annotation_distance_count": 2,
  "unit_names": ["mm", "cm", "m", "in", "ft"]
}
```

**Field descriptions:**
- `annotation_distance_count`: Number of distances (`>= 1`). Must
  match the top-level `annotation_distance_count` in `metadata.json.zst`, and
  has the same name, as `rigs/metadata.json.zst`'s `rig_count` does.
- `unit_names`: The legend `annotations/distance/units` indexes, one unit name per code
  in code order. The five defined unit names and their metre conversion factors
  are those of [World-Space Unit](#world-space-unit): `"mm"`, `"cm"`, `"m"`,
  `"in"` and `"ft"`. Following the format's legend-indexed enumeration rule
  ([Per-point constraints](#per-point-constraints-optional)), a writer always
  writes the full canonical legend `["mm", "cm", "m", "in", "ft"]` (codes
  `0..=4`), and a reader accepts any non-empty legend of unique defined unit
  names in any order, validates every code against it, and normalises the
  column onto the canonical order at the I/O boundary.

##### `annotations/distance/distances.{N}.float32.zst`

Stated physical distance of each row:

- **Shape**: `(N,)` where `N = annotation_distance_count`
- **Data type**: `float32` (little-endian)
- **Format**: Strictly positive, finite distance (`> 0.0` and finite), in the
  unit named by the matching row of `annotations/distance/units`, or `NaN`
  for a row that states no distance. Infinity, zero and negative
  values are invalid.
- **Precision**: Physical distance measurements (tape measures, laser
  rangefinders, calibrated scale bars) carry at most four to five significant
  digits. IEEE-754 `float32` has a 24-bit significand (relative rounding error
  at most `2^-24 ≈ 6.0 · 10^-8`, roughly seven decimal digits) over positive
  lengths from micrometres to kilometres, which exceeds the accuracy of
  physical measurements by orders of magnitude at half the storage of
  `float64`.

##### `annotations/distance/units.{N}.uint8.zst`

Physical length unit of each row:

- **Shape**: `(N,)` where `N = annotation_distance_count`
- **Data type**: `uint8`
- **Format**: An index into `annotations/distance/metadata.json`'s `unit_names` legend.
  A writer emits the canonical codes (`0` = `"mm"`, `1` = `"cm"`, `2` = `"m"`,
  `3` = `"in"`, `4` = `"ft"`). A reader resolves every code through the file's
  `unit_names` legend and hands back the canonical numbering, so a caller of
  the reader never sees the file's own numbering. Required on every row: on a row that
  states no distance it is the unit the distance is to be given in, so a
  writer that later states one keeps the row's unit.

##### `annotations/distance/image_indexes.{N}.2.uint32.zst`

Observing image pair of each row:

- **Shape**: `(N, 2)` where `N = annotation_distance_count`
- **Data type**: `uint32` (little-endian)
- **Format**: Row `i` holds `[img_0, img_1]`, the indexes into `images/` of the
  images in which endpoint `0` and endpoint `1` are observed, or `0xFFFFFFFF`
  (the `uint32` form of `-1`) for an absent endpoint. Each other
  index must be `< image_count`. Both endpoints may lie in the same image
  (`img_0 == img_1`), and both may be absent.

##### `annotations/distance/endpoints_xy.{N}.2.2.float32.zst`

Sub-pixel image coordinates of the two endpoints of each row:

- **Shape**: `(N, 2, 2)` where `N = annotation_distance_count`
- **Data type**: `float32` (little-endian)
- **Format**: Element `[i, k, 0..2]` is `(x, y)` in pixel coordinates of
  `images[image_indexes[i, k]]` for endpoint `k ∈ {0, 1}`, following the same
  top-left origin, half-pixel-centre convention as
  [`tracks/keypoints_xy`](#trackskeypoints_xym2float32zst). A present
  endpoint's coordinates must be finite and lie within
  `[0, width) × [0, height)` of that image's camera intrinsics. An absent
  endpoint, one whose `image_indexes` entry is `0xFFFFFFFF`, stores `NaN` for
  both coordinates.
- **Precision**: `float32` matches `tracks/keypoints_xy`: sub-pixel coordinates
  on images up to tens of thousands of pixels wide need far fewer than seven
  significant digits.

##### `annotations/distance/labels.json.zst`

Human-readable label or description for each distance:

```json
[
  "ruler edge",
  "distance 2"
]
```

- **Format**: JSON array of `N` UTF-8 strings (`N = annotation_distance_count`),
  mirroring `images/names.json.zst`. Every distance has a label, and each
  follows the rule for [labels](#labels).

#### Edges (`annotations/edge/`)

An edge is a polyline a person drew along an edge of the scene: a list of
two or more vertices in the order the polyline is parametrised, each with
its own image, and a label. Each vertex also stores the direction of the
edge there and on which sides of the edge there is a surface. The vertices
of one edge may name different images, in any order and with an image named
again after another, and may all name one. Two vertices in different images
are a valid edge: its one segment joins two places of the scene and is a
line in neither photograph.

The edge a person marks is a line fixed on the object, the same in every
photograph that sees it: a table's border, a building's corner, the rim of a base.
The outline of a rounded surface is not one. It is where one photograph stops
seeing the surface, so it is a different line of the surface from every camera.

An edge has a variable number of vertices, so the kind is stored as the
[tracks](#9-tracks) are: flat per-vertex columns and a per-edge count. With
`N` the number of edges and `V` the total number of vertices, edge `i`'s
vertices are the next `vertex_counts[i]` rows of `image_indexes`,
`vertices_xy`, `vertex_tangents_xy` and `vertex_sides_left_right`, row `j`
of each being the same vertex.

An edge has no absent vertex and no absent value: a vertex that is not
placed is not in the row, and every vertex has its image, pixel, tangent and
side flags. The format does not say whether a polyline is closed.

##### `annotations/edge/metadata.json.zst`

```json
{
  "annotation_edge_count": 2,
  "edge_vertex_count": 9
}
```

**Field descriptions:**
- `annotation_edge_count`: Number of edges, `N` (`>= 1`). Must match the
  top-level `annotation_edge_count` in `metadata.json.zst`.
- `edge_vertex_count`: Total number of vertices of all the edges, `V`. Must
  equal the sum of `vertex_counts`, as `observation_count` equals the sum of
  `tracks/observation_counts`.

##### `annotations/edge/vertex_counts.{N}.uint32.zst`

Number of vertices of each edge:

- **Shape**: `(N,)` where `N = annotation_edge_count`
- **Data type**: `uint32` (little-endian)
- **Format**: Each value is at least `2`, so every stored edge has a
  segment. The values sum to `edge_vertex_count`.

##### `annotations/edge/image_indexes.{V}.uint32.zst`

The image each vertex is a pixel of:

- **Shape**: `(V,)` where `V = edge_vertex_count`
- **Data type**: `uint32` (little-endian)
- **Format**: Row `j` is the index into `images/` of the image that row `j`
  of `vertices_xy` is a pixel of, and must be `< image_count`. The column has
  no value for an absent vertex: `0xFFFFFFFF`, which
  `annotations/distance/image_indexes` stores for an absent endpoint, is
  refused here as any other index that is not below `image_count` is.

##### `annotations/edge/vertices_xy.{V}.2.float32.zst`

Sub-pixel image coordinates of every edge's vertices, edge by edge:

- **Shape**: `(V, 2)` where `V = edge_vertex_count`
- **Data type**: `float32` (little-endian)
- **Format**: Row `j` is `(x, y)` in pixel coordinates of
  `images[image_indexes[j]]`, following the same top-left origin,
  half-pixel-centre convention as
  [`tracks/keypoints_xy`](#trackskeypoints_xym2float32zst). The coordinates
  must be finite and lie within `[0, width) × [0, height)` of that image's
  camera intrinsics. Two neighbouring vertices of an edge may be at the same
  pixel of the same image.
- **Precision**: `float32` matches `tracks/keypoints_xy`.

##### `annotations/edge/vertex_tangents_xy.{V}.2.float32.zst`

The direction of the edge at each vertex:

- **Shape**: `(V, 2)` where `V = edge_vertex_count`
- **Data type**: `float32` (little-endian)
- **Format**: Row `j` is `(tx, ty)`, a unit vector along the edge at vertex
  `j` in the pixel axes of the vertex's own image, `x` to the right and `y`
  downward ([Pixel space](#pixel-space)), pointing the way the vertex index
  increases. Both components are finite, and the vector's Euclidean length
  differs from `1` by at most `1e-5`. A `float32` vector normalised in
  `float32` is within a few `10^-7` of unit length, so the tolerance refuses
  nothing a writer normalised and refuses a vector that was not. A reader
  does not normalise a row: one of another length is refused, the zero vector
  included, so the column has no value for a tangent that is not stated.
- **Precision**: `float32` is the type of the pixel the tangent is a
  direction at and of the stored normals. It holds a direction to about
  `10^-7` of a radian, far finer than a person sets one.

No rule compares a tangent with the neighbouring vertices: a file whose
tangent points against the order of its edge's vertices is valid.

##### `annotations/edge/vertex_sides_left_right.{V}.2.uint8.zst`

On which sides of the edge there is a surface, at each vertex:

- **Shape**: `(V, 2)` where `V = edge_vertex_count`
- **Data type**: `uint8`
- **Format**: Column `0` is `1` where there is a surface to the left of the
  edge at that vertex and `0` where there is not, and column `1` is the same
  for the right. Left and right are those of someone looking at the
  vertex's image as it is displayed and facing along the vertex's tangent:
  with the tangent `(tx, ty)`, the left side is the side of `(ty, −tx)` and
  the right side that of `(−ty, tx)`. Any other value than `0` and `1` is
  refused, and so is a row with both columns `0`: a vertex with a surface on
  neither side marks no edge. So a row holds one of `(1, 0)`, `(0, 1)` and
  `(1, 1)`.

##### `annotations/edge/labels.json.zst`

Human-readable label for each edge:

```json
[
  "roof ridge",
  "door frame"
]
```

- **Format**: JSON array of `N` UTF-8 strings (`N = annotation_edge_count`),
  mirroring `images/names.json.zst`. Every edge has a label, and each follows
  the rule for [labels](#labels).

#### Presence and validity of the annotations

A valid `annotations/` section satisfies all of the following; the writer,
reader and verifier all enforce them, and a refusal of a vertex names the
entry, the vertex and its edge, as in `annotations/edge/vertex_sides_left_right:
vertex 2 of edge 0 (row 5) has neither side flag set; at least one of left
and right must be 1`:

- the section is present, and `content_hash.annotations_xxh128` with it, if
  and only if at least one kind is present; a file with `annotations_xxh128`
  and no kind, or a kind and no `annotations_xxh128`, is refused.

The distance kind:

- the distance kind is present if and only if
  `annotations/distance/metadata.json.zst` and top-level
  `metadata.annotation_distance_count` are; a file with any
  `annotations/distance/` entry without
  `annotations/distance/metadata.json.zst`, or with the top-level key without
  the kind, is refused;
- `annotation_distance_count` in `annotations/distance/metadata.json.zst` is
  `>= 1` and equals top-level `metadata.annotation_distance_count`;
- `unit_names` is a non-empty list of unique names from `["mm", "cm", "m",
  "in", "ft"]`;
- every `units` code is below `unit_names.len()`;
- every `distances` value is `NaN` (no stated distance) or finite and
  strictly positive (`> 0.0`);
- every `image_indexes` value is `0xFFFFFFFF` (an absent endpoint) or
  `< image_count`;
- `image_indexes[i, k]` is `0xFFFFFFFF` if and only if both coordinates of
  `endpoints_xy[i, k]` are `NaN`: a `NaN` in one coordinate only, `NaN`
  coordinates with a present image index, and `0xFFFFFFFF` with a
  coordinate that is not `NaN` are each refused;
- every present endpoint's coordinate `(x, y)` is finite and within
  `[0, width) × [0, height)` of the camera assigned to
  `images[image_indexes[i, k]]`;
- `labels.json.zst` is a JSON array of exactly `annotation_distance_count`
  strings, each a valid [label](#labels).

The edge kind:

- the edge kind is present if and only if
  `annotations/edge/metadata.json.zst` and top-level
  `metadata.annotation_edge_count` are; a file with any `annotations/edge/`
  entry without `annotations/edge/metadata.json.zst`, or with the top-level
  key without the kind, is refused;
- `annotation_edge_count` in `annotations/edge/metadata.json.zst` is `>= 1`
  and equals top-level `metadata.annotation_edge_count`;
- every `vertex_counts` value is `>= 2`, and the values sum to
  `edge_vertex_count`;
- every `image_indexes` value is `< image_count`;
- every vertex's coordinate `(x, y)` is finite and within
  `[0, width) × [0, height)` of the camera assigned to
  `images[image_indexes[j]]`;
- every tangent has finite components and a Euclidean length that differs
  from `1` by at most `1e-5`;
- every `vertex_sides_left_right` value is `0` or `1`, and no row is
  `(0, 0)`;
- `labels.json.zst` is a JSON array of exactly `annotation_edge_count`
  strings, each a valid [label](#labels).

### 11. Colour model (version 19+)

The `colour_model/` section stores the reconstruction's **colour model**: a
few numbers per image and per camera, and three per point
([The view-direction term](#the-view-direction-term)). Those per image and
per camera say how the photographs differ in
overall brightness and in colour balance, how each camera's lens darkens
the picture away from its centre, and how the curve each camera stores
light through differs from the sRGB curve in the bright half of its values.
Dividing a photograph's pixel values by what the model says of that
photograph maps them into one colour space that the photographs of the
reconstruction share, the **common colour space**, in which a surface that
looks the same from every direction has the same value in every photograph
that shows it.

Every file of version 19 or later holds the section, with all of its
entries: eight in a version 19 file, eleven in a version 20 file, which adds
the three per-camera entries of the response, and thirteen from version 21,
which adds the two per-point entries of the view-direction term. A file for which no model was
fitted holds the **identity model**: every image not calibrated, with an
exposure offset and channel offsets of `0`, and every camera with zero
vignetting coefficients, a covered radius of `0`, a response coefficient of
`0`, a covered level of `0` and its response not calibrated; and every
point's view-direction term is not fitted. Applying the
identity model changes no value. The section is required
rather than optional so that a reconstruction with no fitted model has one
spelling, and so one `content_xxh128`: were the section optional, a file
without it and a file holding the identity model would say the same thing
under two hashes.

`N` is the image count, `C` the camera count and `P` the point count, the
top-level `image_count`, `camera_count` and `point_count`. Row `i` of a
per-image entry belongs to image `i`, row `k` of a per-camera entry to
camera `k` and row `p` of a per-point entry to point `p`.

| Entry | Shape, type | Meaning |
|---|---|---|
| `colour_model/metadata.json.zst` | JSON | The model's definition, the status legends, the record of the calibration and the `applied_to` flags ([below](#colour_modelmetadatajsonzst)) |
| `colour_model/image_exposure_offsets.{N}.float32.zst` | `(N,)` `float32` | Per image, its exposure offset `Δt`, in stops |
| `colour_model/image_channel_offsets_rgb.{N}.3.float32.zst` | `(N, 3)` `float32` | Per image, its channel offsets `c_R`, `c_G`, `c_B`, in stops, summing to `0` |
| `colour_model/image_status.{N}.uint8.zst` | `(N,)` `uint8` | Per image, a code into the metadata's `image_status_names` legend: `not_calibrated` or `calibrated` |
| `colour_model/image_exposure_offset_standard_errors.{N}.float32.zst` | `(N,)` `float32` | Per image, the standard error of its exposure offset, in stops; `NaN` where it is not known |
| `colour_model/image_channel_offset_standard_errors.{N}.float32.zst` | `(N,)` `float32` | Per image, the standard error of each of its channel offsets, in stops; `NaN` where it is not known |
| `colour_model/camera_vignetting_rgb_r2_r4_r6.{C}.3.3.float32.zst` | `(C, 3, 3)` `float32` | Per camera and channel (R, G, B), the vignetting coefficients `a_1`, `a_2`, `a_3` |
| `colour_model/camera_vignetting_covered_radii.{C}.float32.zst` | `(C,)` `float32` | Per camera, its covered radius `R`, in units of the centre-to-corner distance |
| `colour_model/camera_response_q2.{C}.float32.zst` (version 20+) | `(C,)` `float32` | Per camera, its response coefficient `b`, in stops |
| `colour_model/camera_response_covered_levels.{C}.float32.zst` (version 20+) | `(C,)` `float32` | Per camera, its covered level `M`, on the stored scale `0` to `255` |
| `colour_model/camera_response_status.{C}.uint8.zst` (version 20+) | `(C,)` `uint8` | Per camera, a code into the metadata's `camera_response_status_names` legend: `not_calibrated` or `calibrated` |
| `colour_model/point_view_direction_coefficients.{P}.3.float16.zst` (version 21+) | `(P, 3)` `float16` | Per point, its view-direction coefficients `b_u`, `b_v`, `b_n`, in stops ([The view-direction term](#the-view-direction-term)) |
| `colour_model/point_view_direction_status.{P}.uint8.zst` (version 21+) | `(P,)` `uint8` | Per point, a code into the metadata's `point_view_direction_status_names` legend: `not_fitted` or `fitted` |

#### The model

A stop is a factor of two: an offset of `1` stop is twice as bright. A
photograph's stored 8-bit values `S_R`, `S_G`, `S_B` at pixel position `x`,
in image `i` taken with camera `k`, are mapped into the common colour space
in linear light, per channel `ch` (R, G or B):

```
v           = S_ch / 255
L           = v / 12.92                      where v <= 0.04045
L           = ((v + 0.055) / 1.055)^2.4      otherwise
m           = max(S_R, S_G, S_B)
q           = max(min(m, M_k) − 128, 0) / 127
log2 w_k(m) = b_k · q²
log2 g      = Δt_i + c_i,ch + log2 v_k,ch(r(x)) + log2 w_k(m)
L_common    = L / 2^(log2 g)
```

- **The decode** from `S` to `L` is the sRGB decode of IEC 61966-2-1. The
  model is applied to the decoded, linear value, not to the stored one.
- **`Δt_i`**, the **exposure offset** of image `i`, is how many stops
  brighter the photograph is than the common colour space, in all three
  channels alike: the effect of its exposure time, aperture, gain and the
  camera's own tone processing together.
- **`c_i,ch`**, the **channel offsets** of image `i`, are the photograph's
  colour balance as one offset per channel, in stops. The three sum to `0`,
  so they hold no overall brightness.
- **`log2 v_k,ch(r)`**, the **vignetting** of camera `k`, is
  `a_1 ρ² + a_2 ρ⁴ + a_3 ρ⁶` with `ρ = min(r, R_k)`, where `a_1`, `a_2`,
  `a_3` are the camera's coefficients for the channel and `R_k` its covered
  radius. It is `0` at the centre, so the curve holds no overall brightness
  either.
- **The radius** `r(x)` is the distance of `x` from the image centre,
  `(width / 2, height / 2)` of the camera, divided by the distance from the
  centre to a corner, so it is `0` at the centre and `1` at a corner. A
  position is in pixels, with the centre of the pixel in column `x` and row
  `y` at `(x + 0.5, y + 0.5)`.
- **The covered radius** `R_k` is the largest radius the curve was fitted on
  data for. At every larger radius the curve keeps the value it has at
  `R_k`: a polynomial fitted to observations says nothing beyond them, and
  left to run on it can reach stops of gain at a corner no observation is
  near. A covered radius of `1` or more holds nothing inside the photograph.
  A covered radius of `0` holds the curve at its centre value, so the camera
  has no vignetting whatever its coefficients; a camera with no curve stores
  zero coefficients and a covered radius of `0`.
- **`log2 w_k(m)`**, the **response** of camera `k` (version 20+), says how
  the curve the camera stores light through differs from the sRGB curve the
  decode assumes ([The response](#the-response)).
- **A photograph with fewer than three channels** is read as grey: its
  first channel is taken for R, G and B, and `m` is that channel's value.

The values are `float32`. The differences the model describes are judged
against a held-out leftover of hundredths of a stop
([below](#colour_modelmetadatajsonzst)), and a `float32` near `1` resolves
`1.2 · 10⁻⁷`, so a narrower type would save seven values per image and
twelve per camera at the cost of a rounding rule, and a wider one would
store digits no fit determines.

#### The response

A camera does not store the light it records: it passes the light through
a tone curve and stores the result. The decode is the sRGB curve's inverse,
and the **response** of camera `k` is a gain on the decoded light that
corrects it for the camera's own curve, per camera and the same for every
photograph of the camera. A version 19 file holds no response, and reads as
a file whose every camera has the identity response below.

- **`log2 w_k(m)`** is how many stops brighter the sRGB decode of a pixel
  is than the light the camera recorded, as a function of `m`, the largest
  of the pixel's three stored values. The three channels of a pixel are
  divided by the same `w_k(m)`, so the response changes a pixel's
  brightness and not the ratios between its channels. A camera that
  compresses its highlights, so that a bright pixel holds more light than
  the sRGB decode of its stored value says, has `b_k < 0`.
- **`b_k`**, the **response coefficient**, is `log2 w_k` at stored value
  `255`, were the curve to run that far, in stops. The curve is `0` at and
  below stored value `128` and grows as the square of the distance above
  it: `q` is `0` at `128` and `1` at `255`. `128` is a constant of the
  format, the same for every camera. At and below it the model is the sRGB
  decode with no correction, which also fixes the response's own gauge:
  adding a constant to the curve, or rescaling what a stop is, would move
  it below `128`.
- **`M_k`**, the **covered level**, is the largest brightest-channel value
  the curve was fitted on data for, on the stored scale. Above it the curve
  keeps its value at `M_k`: a curve fitted to observations says nothing
  beyond them. A covered level is finite and in `0 ..= 255`. A covered
  level at or below `128` leaves the curve no range, so the camera's
  response is the sRGB decode whatever its coefficient, and so does a
  coefficient of `0` whatever the covered level.
- **The curve is strictly increasing.** `Λ_k(m) = decode(m / 255) /
  2^(log2 w_k(m))` is the light camera `k` stores as `m` in a pixel's
  brightest channel. As a function of a real stored value `m` it is
  strictly increasing over the whole scale `0 ..= 255`, between whole
  values as well as at them, so that two stored values never stand for one
  light and the curve can be inverted. A response meets this rule exactly
  when its coefficient `b_k` and covered level are finite, a positive `b_k`
  is under the bound below, and the 32-bit float value of `Λ_k` at each
  whole stored value `0, 1, …, 255`, and at `M_k` where `M_k` is not a
  whole number, is finite and greater than the one before it. The bound:
  `Λ_k` is the decode up to `128` and the decode times a constant past
  `M_k`, both increasing, and on `[128, M_k]` its slope in stops is
  `2.4 / ((m + 14.025) ln 2) − 2 b_k (m − 128) / 127²`. For `b_k ≤ 0` that
  is positive, so any coefficient of `0` or below that keeps `Λ_k` finite
  passes. For `b_k > 0` the first term falls and the second rises with
  `m`, so the slope is least at `M_k`, and the curve is strictly increasing
  exactly when `b_k < 127² · 2.4 / (2 (M_k − 128)(M_k + 14.025) ln 2)`, with
  `M_k` taken as at most `255`: about `0.817` for a covered level of `255`,
  and larger the nearer the covered level is to `128`.
- **The inverse**, what photograph `i` stores for a colour of the common
  colour space, takes each channel `E_ch = L_common,ch · 2^(Δt_i + c_i,ch +
  log2 v_k,ch(r(x)))`, finds the stored value `m` at which `Λ_k(m)` is the
  largest of the three `E_ch`, and stores `255 · encode(E_ch ·
  2^(log2 w_k(m)))` per channel, `encode` the inverse of the decode. Past
  `255` it follows the held curve and is not clamped.

**The status of a camera's response** is stored as a code into the
`camera_response_status_names` legend of the metadata, as an image's status
is into its own:

- **`not_calibrated`**: the camera has no fitted response. Its coefficient
  is `0`, so its curve is the sRGB decode. Its covered level is what the
  calibration read from the camera's data, or `0`.
- **`calibrated`**: the camera's coefficient was fitted, whether or not it
  differs from `0`. A response fitted at zero and a response never fitted
  are two different statements, as they are for an image.

A writer states the legend `["not_calibrated", "calibrated"]`. A reader
resolves each stored code through the legend the file states, which names at
least one status, only these two, and each at most once.

Where a camera's response is calibrated, every figure of the file in stops
(the exposure offsets, the standard errors and the held-out leftover in
stops) is in the stops of that camera's decode, which differ from those of
the sRGB decode in the highlights. Such figures compare between two files
only where both hold the same decode; the held-out leftover in stored levels
compares between any two.

#### The status of an image

Each image is in one of two states, stored as a code into the
`image_status_names` legend of the metadata, as a per-point constraint is a
code into its own legend:

- **`not_calibrated`**: the image has no record. Its exposure offset and
  channel offsets are `0` and its standard errors are `NaN`. The zeros are
  not a measurement that the photograph matches the common colour space;
  they say nothing about it. A consumer that compares colours through the
  model treats the photograph as not in the common colour space.
- **`calibrated`**: the image's record was fitted, and the photograph
  divided by it is in the common colour space of the image's connected set
  ([below](#recentring-and-connected-sets)).

There is no state for how a record was obtained. An image added to a
reconstruction after a calibration is not calibrated.

A writer states the legend `["not_calibrated", "calibrated"]`. A reader
resolves each stored code through the legend the file states, which names at
least one status, only these two, and each at most once.

#### The standard errors of a record

`image_exposure_offset_standard_errors[i]` is the standard error `σ_t`, in
stops, of the exposure offset `Δt_i` of image `i`, and
`image_channel_offset_standard_errors[i]` the standard error `σ_x` of each
of its channel offsets `c_i,ch`, as the calibration that fitted the record
reported them. Each is the spread of what the record is a mean of, over the
square root of how many: for a record a joint calibration fitted, the spread
of the image's views' own errors, common to the channels for `σ_t` and
chromatic for `σ_x`, over the square root of the views' weight. The own errors
are those the view spread is read from
([`held_out_view_spread_common_stops`](#colour_modelmetadatajsonzst)), without the
part the errors of the half fits' records add to them, and the image's
spread is never taken below that of every image's views together. A view of a
point with `n` views counts `1 − 1/n` in the weight, since the brightness of
the point itself is read from the same `n` views. Where the calibration fitted
view-direction terms, `σ_t` is that of a fit with them: a view's own error is
that about its point's level and term, and its weight is less by the share of
the view that its point's three coefficients take. For a record fitted on its
own against the calibrated ones, it is the spread of what the image's views
measure the record as, their points' terms divided out, never taken below the
held-out leftover over the
square root of one plus the record variance ratio, the common part first
multiplied by the share of it the terms of those points leave, over the square root of
the number of views. The views are taken as independent, which nearby patches
of one photograph are not quite, so the figures are somewhat small. The
channel offsets sum to zero, so their errors do too,
and those errors are independent of the exposure offset's: the error of
the record `Δt_i + c_i,ch` in the three channels has the covariance

```
Σ_i = σ_t² 11ᵀ + (3/2) σ_x² (I − 11ᵀ/3)
```

which gives each channel the variance `σ_t² + σ_x²`. An exposure error
moves the three channels together, and an error of the channel offsets
moves no channel's sum with the others. The two say how well the record is
known: a consumer that judges a colour difference through the record of an
image adds `vᵀ Σ_i v` to what it expects the difference to be, for a
difference that moves by `v_ch` per stop of gain in channel `ch`. An
image's two values are both finite and not negative, or both `NaN` where
they are not known. Both are `NaN` for an image that is not calibrated.

#### Recentring and connected sets

Adding one constant to the exposure offset of every image, or to one
channel's offset of every image, changes no comparison between two
photographs, so the photographs alone do not fix those constants. A **joint
calibration**, one that fits every image's record and every camera's
vignetting and response together, fixes them by **recentring**: over the calibrated
images of each connected set, it leaves the mean exposure offset `0` and
the mean channel offset `0` in each channel. No image is taken as the
reference.

A **connected set** is a set of images whose records are in one common
colour space: the images a joint calibration joined, directly or through
other images, by points seen in more than one of them. The exposure of an
image of one set relative to an image of another is not known.
`calibration.image_connected_sets` in the metadata gives each image's set.

The means are `0` straight after a joint calibration and need not be `0`
afterwards. A writer that calibrates an image on its own
against the records already there, that adds an image or that removes one
changes no other record, so that everything computed through the other
records stays valid; the means over the calibrated images the file then
holds are whatever those changes leave. A reader does not check the means.
What holds for every image of every file is that its three channel offsets
sum to `0`, within `10⁻⁴` stops.

#### `colour_model/metadata.json.zst`

The metadata states the model in the file itself, so that a reader with the
file alone can apply it, and records the calibration that fitted it. In a
file of version 21 or later it has exactly these eight keys:

```json
{
  "image_count": 17,
  "camera_count": 1,
  "model": {
    "decode": "L = v / 12.92 where v <= 0.04045, else ((v + 0.055) / 1.055)^2.4, with v = S / 255 and S the stored 8-bit value, per channel",
    "apply": "L_common = L / 2^(exposure_offset + channel_offset + log2_vignetting + log2_response), per channel, with the exposure_offset and channel_offset of the pixel's image, the log2_vignetting of that image's camera at the pixel and the log2_response of that camera at the pixel's three stored values",
    "stages": [
      { "name": "exposure", "scope": "image",
        "definition": "exposure_offset: stops by which the image is brighter than the common colour space" },
      { "name": "channel_offsets", "scope": "image",
        "definition": "channel_offset per R, G, B, in stops, summing to 0 over the three channels" },
      { "name": "vignetting", "scope": "camera",
        "definition": "log2_vignetting = a1*p^2 + a2*p^4 + a3*p^6 per channel, p = min(r, covered_radius), r the distance of the pixel position from the image centre (width / 2, height / 2) divided by the centre-to-corner distance, the centre of the pixel at column x and row y at (x + 0.5, y + 0.5), covered_radius per camera" },
      { "name": "response", "scope": "camera",
        "definition": "log2_response = b*q^2, the same for R, G and B, q = max(min(m, covered_level) - 128, 0) / 127, m the largest of the pixel's three stored 8-bit values, covered_level per camera" }
    ],
    "recentring": "a joint calibration leaves the mean exposure_offset 0 and the mean channel_offset 0 per channel over the calibrated images of each connected set; a later change that calibrates, adds or removes images changes no other record, so the means over the calibrated images of a file need not be 0",
    "clipped": "a calibration leaves out of its fit every sample with a photograph pixel of 255 in any channel under the sample's footprint"
  },
  "image_status_names": ["not_calibrated", "calibrated"],
  "camera_response_status_names": ["not_calibrated", "calibrated"],
  "point_view_direction_status_names": ["not_fitted", "fitted"],
  "calibration": {
    "state": "calibrated",
    "point_count": 259,
    "observation_count": 1235,
    "image_connected_sets": [0, 0, 0],
    "held_out_leftover_stops_rgb": [0.086, 0.075, 0.113],
    "held_out_leftover_common_stops": 0.084,
    "held_out_leftover_chromatic_stops": 0.048,
    "held_out_leftover_levels_rgb": [3.06, 2.52, 3.15],
    "held_out_view_spread_common_stops": 0.081,
    "held_out_view_spread_chromatic_stops": 0.041,
    "held_out_record_variance_ratio_common": 0.013,
    "held_out_record_variance_ratio_chromatic": 0.036,
    "options": {
      "min_observations": 3,
      "min_texels": 20,
      "trim_share": 0.8,
      "max_rounds": 20,
      "tolerance_stops": 0.003,
      "sampler": "per_view",
      "anisotropic_threshold": 1.5
    },
    "colour_test": {
      "resolution": 24,
      "noise_floor_variances_levels2": [[32.94, 44.7], [6.3, 0.0], [2.02, 0.0]],
      "noise_floors_fitted": true,
      "bar": 61.66,
      "min_region_texels": 14,
      "null_source": "near_identical_pairs",
      "null_pair_count": 303,
      "null_view_count": 303,
      "options": {
        "texel_quantile": 0.9973,
        "view_quantile": 0.99,
        "min_null_pairs": 100,
        "pair_max_angle_deg": 5.0,
        "pair_max_scale_ratio": 1.15,
        "sampler": "per_view",
        "anisotropic_threshold": 1.5,
        "view_direction_term": false
      }
    },
    "view_direction_term": {
      "leftover_stops": 0.068,
      "leftover_without_term_stops": 0.085,
      "coefficient_spread_stops": 0.21,
      "gain_noise_factor": 1.6,
      "min_views": 4,
      "point_count": 180
    }
  },
  "applied_to": {
    "patch_bitmaps": false,
    "observation_readings": false,
    "visibility_bits": false,
    "keypoints": false
  }
}
```

(`image_connected_sets` has one entry per image; three are shown. The
`colour_test` shown is that of `seoul_bull_sculpture`'s second ground
truth, and the numbers of `view_direction_term` are an illustration. The
metadata is stored with its keys sorted, as every JSON entry is. A number
that holds a `float32` value is written as that value exactly, so a file
shows `0.0860000029206276` where the value is the `float32` nearest `0.086`,
and a reader takes the nearest `float32` of the number it reads.)

- **`image_count`**, **`camera_count`**: the top-level counts, repeated.
- **`model`** is the definition of [the model](#the-model) in words and
  formulas: the decode, the formula that applies a record, one entry per
  term with its name, whether it is stored per image or per camera and its
  definition, the recentring statement, and which samples a calibration
  leaves out. It is checked documentation, not a set of parameters: a file
  holds exactly the object above, and a reader refuses a `model` that
  differs from it in any key or value. A model with another term or another
  formula is therefore a change of format version. A version 19 file holds
  the object of version 19, which differs from the one above in two places:
  its `apply` is `L_common = L / 2^(exposure_offset + channel_offset +
  log2_vignetting), per channel, with the exposure_offset and
  channel_offset of the pixel's image and the log2_vignetting of that
  image's camera at the pixel`, and its `stages` end with `vignetting`.
- **`image_status_names`**: the legend
  [the status of an image](#the-status-of-an-image) is read through.
- **`camera_response_status_names`** (version 20+): the legend the status
  of a camera's response ([The response](#the-response)) is read through.
  A version 19 file has no such key.
- **`point_view_direction_status_names`** (version 21+): the legend the
  status of a point's [view-direction term](#the-view-direction-term) is
  read through. A version 20 file has no such key and holds the other seven;
  a version 19 file holds the six that are neither legend.
- **`calibration`** records the last joint calibration of the model. Its
  `state` is `calibrated` exactly when at least one image is calibrated, and
  `not_calibrated` otherwise.
  - With the state `not_calibrated` the object holds `state` alone.
  - With the state `calibrated` it holds exactly the fifteen keys above; in a
    version 20 file the nine that are not `colour_test`,
    `view_direction_term`,
    `held_out_view_spread_common_stops`,
    `held_out_view_spread_chromatic_stops`,
    `held_out_record_variance_ratio_common` or
    `held_out_record_variance_ratio_chromatic`, and in a version
    19 file the eight that are none of those or
    `held_out_leftover_levels_rgb`.
    `point_count` and `observation_count` are the points and the
    observations that calibration used. `image_connected_sets` gives, per
    image, its [connected set](#recentring-and-connected-sets): two images
    with the same number are in one set, any numbering does, and the entry
    of an image that is not calibrated says nothing about a record, since
    the image has none. `held_out_leftover_stops_rgb` is the **held-out
    leftover** per channel: what the model leaves unexplained, measured as
    the robust standard deviation, in stops, of the brightness of each
    view of a point against the point's other views, about the point's
    median, on points the fit did not use.
    `held_out_leftover_common_stops` is the same statistic of each view's
    mean over the three channels and `held_out_leftover_chromatic_stops`
    that of each channel's difference from that mean. These three are in
    the stops of the file's own decode, its cameras' responses included.
    The brightness is read through the records and the curves alone: what a
    point's [view-direction term](#the-view-direction-term) says of a view is
    in the leftover per channel and in its common part, and in the view spread
    below.
    `held_out_leftover_levels_rgb` (version 20+) is the **held-out leftover
    in stored levels** per channel, the same reading on the photographs'
    own scale, in steps of the stored 8-bit value: for each view of a point
    the fit did not use, the mean over the texels the view was read on of
    what the view stores less what the model predicts it stores, from the
    point's other views, through its image's record, its camera's
    vignetting and its
    camera's response ([the inverse](#the-response)); then the robust
    standard deviation, per channel, of each view's mean about the point's
    median. It compares between files whatever their decodes. It is a list
    of three, or `null` in place of the list where the calibration that
    fitted the records did not measure it, as in a file brought from
    version 19. Each leftover is finite and not negative.
    `held_out_view_spread_common_stops` and
    `held_out_view_spread_chromatic_stops` (version 21+) are the **view
    spread**, the spread of one view's own error in stops, common to the
    three channels and chromatic. A held-out leftover also holds the noise
    of the views each view was read against; the view spread does not. It is
    read from the same brightnesses as the leftover in stops: per channel,
    each view's of a point with `n` such views, against the median of the
    other views, less the mean of the middle ones of the point's `n`
    brightnesses in order (the two middle ones for an even `n`, the three
    for an odd one), over the square root of `f(n − 1)`, the variance of one
    value less the median of `n − 1` others over the variance of one value
    ([The colour test](#the-colour-test) gives `f`). Its two parts are the
    robust standard deviations of each view's mean over the channels and of
    each channel's difference from that mean. Each is a finite number that is
    not negative, or `null` where the calibration did not measure it, as in a
    file brought from version 19 or 20.
    `held_out_record_variance_ratio_common` and
    `held_out_record_variance_ratio_chromatic` (version 21+) are the part of
    the leftover in stops, and of the view spread, that the errors of the image
    records are: each view was read through records fitted to other points, and
    the error of the record of its image adds a variance to the view's. Each
    ratio is the mean of that variance, over the views the leftover was read on
    whose image had such a record, over the variance of one view without it, for
    the part common to the channels and for the chromatic part. For the
    chromatic part, and for both where no point has a view-direction term, the
    record of an image fitted to views of the weight `w` adds `1/w` of the
    variance of one view's own error, a view of a point
    with `n` views counting `1 − 1/n` in `w`
    ([The standard errors of a record](#the-standard-errors-of-a-record)), and
    the ratio is the mean of `1/w`. Each part of
    either figure over the square root of one plus its ratio is what it is
    without those errors. Each is a finite number that is not negative,
    or `null` where the calibration did not measure it, as in a file
    brought from version 19 or 20. `options` are the
    settings of the fit: the
    fewest views a point needed (`min_observations`, at least `2`), the
    fewest texels the fit read of a point in a view
    (`min_texels`, at least `1`), the share of a tile's texels a view's
    brightness was fitted on (`trim_share`, in `(0, 1]`), the most rounds a
    fit ran (`max_rounds`, at least `1`), the change in stops under which a
    fit stopped (`tolerance_stops`, finite and not negative), and the
    `sampler` the views were rendered with, with its
    `anisotropic_threshold`, as
    [The sampler of a render](#the-sampler-of-a-render) defines them:
    `per_view` with a finite threshold, or `bilinear`, `bilinear_mip` or
    `anisotropic` with `null`. `colour_test` (version 21+) is the
    [colour test](#the-colour-test) that calibration read from the
    reconstruction through the model it fitted, or `null` where it read
    none.
  - The counts, the leftover and the options are those of that calibration
    as it ran. A writer that later adds, removes or reorders images, or
    calibrates an image on its own against the records already there,
    leaves them as they are and changes only `image_connected_sets`, which
    always has one entry per image of the file. So `point_count` and
    `observation_count` can exceed what the file holds, and the leftover is
    the figure every calibrated record of the file was judged against: a
    record is kept where the spread of its image's views, read as the
    leftover is and never taken below it, is less than the leftover times
    the square root of the number of views, both in the part common to the
    channels and in the chromatic part.
  - A file whose last calibrated image was removed holds the state
    `not_calibrated` and no figures, since it holds no record that
    calibration fitted. Its cameras keep their curves and responses.
- **`applied_to`** names the four kinds of content of a file that are
  computed from the photographs and could be computed through the colour
  model: the patch bitmaps, the observation readings, the visibility bits
  and the keypoints. In versions 19 to 22 each flag is `false`: nothing a file
  holds is computed through its colour model, and every value in the other
  sections means what it means in a file with the identity model. A reader
  refuses a flag that is not `false`, so a file cannot make a claim this
  version does not define; a version that computes content through the
  model defines what its `true` covers
  ([drafts/image-photometric-model.md](../drafts/image-photometric-model.md#the-metadata-object)
  proposes it).

#### The colour test

The **colour test** (version 21+) says when one view of a point differs in
colour from what the point's other views agree on by more than the
reconstruction's own photographs differ between two views that show the
same thing. A view that differs there does not show the point's surface
there: something stands in front of it, or a highlight or a moved shadow
lies on it. A joint calibration reads the test from the reconstruction
through the model it fitted, from the same photographs, and stores it in
`calibration.colour_test`, so a reader judges a view by the stored figures
without reading every photograph again.

**What is compared.** Each view of a point with a [patch
frame](#per-point-patch-frame-optional), in a calibrated image, is rendered
at its stored keypoint (`tracks/keypoints_xy`) on a tile of `resolution` by
`resolution` texels over the patch, through the point's [patch
surface](#patch-surface-optional-version-18) where it is measured and on
the flat patch square otherwise, with the `sampler` of `options`. Each
texel is taken into the common colour space through the model, then
encoded back to stored levels with the sRGB encode (the inverse of the
decode), not clamped. A texel is read where the tile holds data, no
photograph pixel under it is 255 in any channel, and, on a measured
surface, the camera sees it. Differences are taken in three planes of the
colour `(R, G, B)` in stored levels: the level `Y = (R + G + B) / √3` and
the chroma planes `C1 = (R − B) / √2` and `C2 = (R − 2G + B) / √6`.

**`q`.** The view and the point's other views are first compared at one
blur. A view's own blur is half a texel where its photograph has at least
one pixel per texel and half a photograph pixel where it has fewer, taken
to the nearest, by ratio, of `0.5`, `0.75`, `1`, `1.5`, `2`, `3`, `4` and
`6` texels; the comparison's blur is the larger of the view's own and the
median of the other views', taken to the nearest of those levels, and each
view sharper than it is blurred up to it with a Gaussian. Per texel of a view, per plane, the difference is then the part
of the view's value outside the range that the per-texel median of the
point's other views takes over the texel and its eight neighbours: `0`
inside the range, the distance to it outside. `q` is the sum over the three planes of
that difference squared over its expected variance

```
σ_p² = f(m) · [ (n_a,p + n_b,p · min(1, 1/s²)) · J²  +  κ_c² · A_p  +  κ_x² · B_p ]  +  S_p
```

where `n_a,p` and `n_b,p` are the plane's two **noise floors**,
`noise_floor_variances_levels2[p]`, as variances in squared stored levels:
`n_a` does not depend on the view's scale, and `n_b` falls as the sampler
averages more photograph pixels, `s` being the view's photograph pixels per
grid pixel. `J²` is the squared slope of the encoded common colour against
the stored value at the texel; `κ_c` and `κ_x` are this calibration's
`held_out_view_spread_common_stops` and
`held_out_view_spread_chromatic_stops`, the spread of one view's own error,
since `f(m)` adds the noise of the other views (for `null`,
`held_out_leftover_common_stops` and `held_out_leftover_chromatic_stops` in
their place),
each over the square root of one plus its record variance ratio,
`held_out_record_variance_ratio_common` for `κ_c` and
`held_out_record_variance_ratio_chromatic` for `κ_x`
(`0` for `null`), which takes the errors of the records out of them, since
`S_p` holds those,
with `A_p` and `B_p` the squared changes of plane `p`, in levels, for a
stop of gain at the median's colour, common to the three channels and per
channel; `S_p` is the record error of the difference carried the same way,
`vᵀ Σ v` for the plane's `v_ch = u_p,ch a_ch`, `u_p` its row of the
level-and-chroma basis and `a_ch` the stored levels per stop of channel
`ch` at the median's colour, with `Σ` the covariance of the view's image's
record plus `f(m) − 1` times the mean of those of the images of the `m`
views the median is taken over, each image's from its two standard errors
([The standard errors of a record](#the-standard-errors-of-a-record)); and
`f(m)` is one plus the variance of the median
of `m` independent normal values over the variance of one, for `m` other views read at the
texel, the median of an even count being the mean of the two middle values:
`2`, `1.5`, `2 − √3/π ≈ 1.449`, `1.298`, `1.287`, `1.215` for `m = 1` to `6`,
and toward `1 + π/(2m)` as `m` grows. The floors are fitted to the
reconstruction's own differences between each view and the median of its
point's other views, with each view's light first divided by a gain common
to its three channels. A view's own gain is the median over its texels of
the base-2 logarithm of its light over the median light of its point's
views there; the gain divided out is its photograph's median own gain, plus
the view's deviation from that times the share of the deviation's variance
that the spread of its photograph's deviations accounts for, the rest being
the noise of the view's own reading. A brightness shared by a whole tile is
then not counted in the floors, which hold what differs from texel to
texel. The fit takes the `κ_x² · B_p` term off each difference but not
`κ_c² · A_p`, the brightness spread that the gain has already divided out.
Of `S_p` it takes the part the gain leaves: the gain is read from the light
summed over the channels, so a record error of `e_c` stops in channel `c`
moves it by `Σ_c ℓ_c e_c`, `ℓ_c` the channel's share of the linear light at
the median's colour, and `e_c − Σ_d ℓ_d e_d` is left in each channel, for
the view and for each view the median is taken over: `v_ch` becomes
`u_p,ch a_ch − ℓ_ch Σ_d u_p,d a_d`, which sums to zero over the channels, so
an exposure error leaves nothing. The bar and the minimum
region are read from the views with no gain divided out, with the whole of
`S_p`.
`noise_floors_fitted` is `false` where there were too few of those
differences to fit, and each plane's floors are then `1` and `0`.

**The bar and the minimum region.** The **null** is a set of views whose
differences hold no occluder or highlight: from each pair of views of one
point whose viewing directions are within `options.pair_max_angle_deg` and
whose scales are within the ratio `options.pair_max_scale_ratio`, each the
other's nearest such view (a **near-identical pair**), the first view
compared with the second alone. `null_pair_count` is the number of such
pairs. Where they give at least `options.min_null_pairs` null views,
`null_source` is `near_identical_pairs`; otherwise every view, compared
with the median of all its point's other views, is a null view, and
`null_source` is `all_views`. `null_view_count` is the null views read. The
**bar** is the `options.texel_quantile` quantile of `q` over the null views'
read texels, and the **minimum region** (`min_region_texels`) is one more
than the `options.view_quantile` quantile, over the null views, of the
largest 4-connected region of a null view's texels with `q` over the bar.
Where the null views hold no read texel, `bar` is `null`, no texel is over
it, and `min_region_texels` is `resolution² + 1`.

**What a view is judged by.** A texel of a view is **flagged** where `q` is
over `bar` and it lies in a 4-connected region of at least
`min_region_texels` such texels. A writer that judges views by the stored
test at the settings it was read at, and at the file's patch resolution,
judges by `bar`, `min_region_texels` and the floors as stored; a writer
that judges at other settings or another resolution reads its own. The
test is that of the reconstruction as the calibration saw it, and a writer
that adds, removes or moves observations or points afterwards keeps it as
it is: the bar is a far quantile over every point's views, which a few
changed points do not move. A writer that calibrates the colour model
again reads it again, since the records and curves the test is read
through have changed.

`colour_test` is `null` where the calibration read no test: where some
calibrated image's photograph was not to hand, so that a test read from the
rest would be another reconstruction's; and in a file brought from version
20, whose photographs the reader does not have.

**The object.** `colour_test` holds exactly the nine keys of the example
above:

| Key | Type | Meaning |
|---|---|---|
| `resolution` | integer, at least `2` | Texels a side of the tiles the test was read on: the file's patch resolution when it was read |
| `noise_floor_variances_levels2` | three lists of two numbers, each a `float32` that is finite and not negative | Per plane (`Y`, `C1`, `C2`), the floors `n_a` and `n_b`, in squared stored levels |
| `noise_floors_fitted` | `true` or `false` | Whether the floors were fitted; where not, each plane's are `1` and `0` |
| `bar` | a `float32` that is finite and not negative, or `null` | The bar on `q`; `null` where the null views held no read texel |
| `min_region_texels` | integer from `1` to `resolution² + 1` | The fewest texels of a flagged region; `resolution² + 1` where `bar` is `null` |
| `null_source` | `"near_identical_pairs"` or `"all_views"` | What the null was read from |
| `null_pair_count` | integer, at least `0` | The near-identical pairs the views formed |
| `null_view_count` | integer, at least `0`, and at least `options.min_null_pairs` with `near_identical_pairs` | The null views the bar and the minimum region were read from |
| `options` | object | The settings the test was read at, below |

`options` holds exactly eight keys: `texel_quantile` and `view_quantile`,
each in `(0, 1)`; `min_null_pairs`, an integer at least `0`;
`pair_max_angle_deg`, in `(0, 180]`; `pair_max_scale_ratio`, finite and at
least `1`; and `sampler` with its `anisotropic_threshold`, as
[The sampler of a render](#the-sampler-of-a-render) defines them:
`per_view` with a finite threshold, or `bilinear`, `bilinear_mip` or
`anisotropic` with `null`; and `view_direction_term`, `true` or `false`:
whether the views the test was read from were compared through their
points' [view-direction terms](#the-view-direction-term), the difference
those predict between two directions taken off before the views are
compared. With `true`, at a point whose status is `fitted`, the
light of each other view is multiplied by `2^(b · (d − d'))` for the
direction `d` of the view judged and `d'` of the other, before the level
plane's median is taken, with `b` solved from the point's other views under
the figures of `calibration.view_direction_term`; and in the level plane
`κ_c² · A_p` is multiplied by `η²/η₀²` (`leftover_stops` over
`leftover_without_term_stops`, squared) and the variance of the error of `b`
is added
([core/reconstruction/clear-inconsistent-colour.md § The view-direction term](../core/reconstruction/clear-inconsistent-colour.md#the-view-direction-term)).
A test read with `true` is not the one a writer that compares the
views as they are judges by, nor the reverse. The `float32` values follow
[One spelling per value](#one-spelling-per-value): a zero floor or bar is
`+0`.

#### The view-direction term

A patch of a surface does not look equally bright from every side: a wall
seen along it, or towards the light, is darker or brighter than the same
wall seen from the front. A point's **view-direction term** (version 21+)
says how the brightness of its patch varies with the direction it is seen
from. It is three **view-direction coefficients** `b = (b_u, b_v, b_n)`, a
row of `point_view_direction_coefficients`, and a status, a row of
`point_view_direction_status`: `fitted`, or `not_fitted` for a point that
has no term.

A point's patch is seen from the unit direction `d = (d_u, d_v, d_n)`, from
the patch centre to the camera centre, along the unit vectors of the
point's stored half-extents `u` (`points3d/patch_u_halfvec_xyz`) and `v`
(`points3d/patch_v_halfvec_xyz`) and along its outward normal
`n = normalize(u × v)`:

```
d_u = d · u / |u|        d_v = d · v / |v|        d_n = d · n
light seen from d = 2^(b_u d_u + b_v d_v + b_n d_n) · light without direction
```

The light of the patch in a calibrated photograph, taken into the common
colour space (`L_common` of [the model](#the-model)), is modelled as that
power of two times a light that is the same from every direction, equally in
the three channels. The coefficients are in stops. To compare what two
cameras at directions `d_1` and `d_2` see, a reader multiplies the light
seen from `d_1` by `2^(b · (d_2 − d_1))`. A patch with
`b = (0, 0, −0.25)` is a quarter of a stop darker seen from the front than
seen along its surface. The model is a fit to the directions the point was
photographed from; it says nothing of others, and it names no cause.

The term is not part of `L_common`: that formula depends on the photograph,
and the term on the point.

- **The status is a column of its own.** A term fitted at zero and a point
  with no term are different statements. The coefficients of a point that is
  `not_fitted` are `0`.
- **Points that have no term.** All views of a point at infinity (`w = 0`)
  share one direction, and a point without a patch frame, or whose `u` and
  `v` give no normal, has no axes to state the coefficients along. Both are
  `not_fitted`, and so is every point of a file without the patch frame
  columns.
- **Why `float16`.** Its rounding changes a coefficient below 0.5 stops by
  at most 0.00012 stops and one below 2 stops by at most 0.0005, and so a
  predicted brightness by at most 0.0009 stops (`√3` times the largest
  rounding, since `d` has unit length). What a term leaves unexplained of a
  view's brightness is some hundredths of a stop, at least fifty times that.
- **No level is stored.** The light without direction is relative to the
  views a reader compares, which give it.
- **Why it is in the colour model.** The coefficients are fitted to
  brightness read through the images' records, and part of the brightness
  that varies with the direction can stand in the records or in the
  coefficients without changing any comparison. So a set of coefficients
  belongs to the records it was fitted with.

`calibration.view_direction_term` holds the figures the terms were fitted
under. It is an object with exactly the six keys below where at least one
point is `fitted`, and `null` where none is:

| Key | Type | Meaning |
|---|---|---|
| `leftover_stops` | a `float32` that is finite and not negative, at most `leftover_without_term_stops` | `η`: the standard deviation of a view's brightness about its point's level and term, beyond the noise of its reading |
| `leftover_without_term_stops` | a `float32` that is finite and greater than `0` | `η₀`: the same about the point's level alone |
| `coefficient_spread_stops` | a `float32` that is finite and not negative | `τ`: the standard deviation of a coefficient between points, about zero |
| `gain_noise_factor` | a `float32` that is finite and not negative | `k`: the variance of the reading of a view's brightness is `k s²/n`, for the median of `n` texels whose base-2 logarithms of light have the standard deviation `s` |
| `min_views` | integer, at least `1` | The fewest views a point needed to be given a term |
| `point_count` | integer, at least `1` | The points that had a term when the figures were read |

They are outputs of a fit over the photographs of the whole reconstruction.
With them, a writer that has the photographs of one point can fit that
point's term again, or give the error of a brightness the term predicts.
`min_views` belongs to the file's own terms and can differ between files: a
reader that fits a term again asks for the file's count.
`point_count` is a record of that fit: the points that are `fitted` now can
be fewer. A file whose calibration's `state` is `not_calibrated` holds no
figures, so no point of it is `fitted`.

**What a writer does when a patch or its observations change.** A reader
cannot tell from the columns that the coefficients are stated along axes the
patch no longer has, so a writer keeps them true:

- **The frame turns**, the length of `u` and of `v` staying: the
  coefficients are turned with it. `b · d` is the dot product of two
  vectors, whatever axes both are stated along, so with `R` the matrix whose
  columns are the unit `u`, the unit `v` and `n`, and `R′` that of the new
  frame, `b′ = R′ᵀ R b` states the same function of the direction (`R′⁻¹ R b`
  for a frame whose `u` and `v` are not perpendicular). A row left as it was
  under a turned frame is wrong. Where a turned coefficient is 65,520 or more
  in magnitude, which has no finite `float16`, the point becomes
  `not_fitted`.
- **The whole scene is rotated, translated or scaled**: the row stays, since
  the directions turn with the frame. Under a reflection through a point,
  which negates the directions and turns the normal without negating it,
  `b_n` changes sign.
- **The patch's size changes** while its centre stays: the point becomes
  `not_fitted`, since the patch covers another piece of surface.
- **The centre moves**, as a triangulation or a bundle adjustment moves it:
  the term is kept, turned with the frame where that turned. A half-extent
  that the same change scales with the point's distance from its cameras, so
  that the patch keeps its angular size, does not drop it. A writer that
  cannot tell that scaling from another change of size makes the point
  `not_fitted`.
- **An observation is added or removed, or the patch surface or its texels
  change**: the term is kept. It describes the patch, not the views.
- **The point becomes a point at infinity or loses its frame**: the point
  becomes `not_fitted`.
- **The point is new, or stands for several points merged**: it is
  `not_fitted`.
- **Points are removed or reordered**: each row moves with its point.
- **The records the terms were fitted with go**: a joint calibration of the
  colour model makes every point `not_fitted` unless it fits terms of its
  own, and so does a change after which no image is calibrated. Removing an
  image, adding one, or calibrating one that was not calibrated changes no
  other record, and keeps the terms.
- **No point is `fitted` any more**: `calibration.view_direction_term` is
  `null`.

#### Keeping the model true

The records and curves describe photographs, so they change only with them. A
writer that moves poses or points, or adds or removes tracks, keeps the
per-image and per-camera entries and the metadata as they are; the per-point
entries follow the rules of
[The view-direction term](#the-view-direction-term). A writer that changes the images or the cameras keeps the section in
step:

- one that removes an image or a camera removes its row, and one that
  reorders them reorders the rows, with each image's entry of
  `image_connected_sets`;
- one that adds an image adds a row at the identity, not calibrated, with
  `NaN` standard errors and a connected set of its own, and one that adds a
  camera adds a row of zero coefficients and a covered radius of `0`, and a
  response coefficient of `0`, a covered level of `0` and the response
  status `not_calibrated`;
- one that replaces an image's photograph resets the image's row to the
  identity, not calibrated;
- a calibrated image stays with the curves its record was fitted with,
  since its correction is its record, its camera's vignetting and its
  camera's response together: a writer that renumbers the cameras moves
  each camera's rows with its images, and one that pairs an image with a
  camera holding another curve, or gives a camera another width or height,
  resets the image's row, and resets a camera's rows where its images were
  fitted with more than one curve. A camera's response is carried and
  reset with its vignetting, so that a camera has all of its curves or
  none, although a response does not depend on the camera's width and
  height;
- none of these changes the record of another image or recentres, and none
  changes the counts, the leftover, the options or the colour test of
  `calibration`, which goes to the state `not_calibrated` only when no
  calibrated image is left;
- one that calibrates images that were not calibrated against the records
  already there reads the [colour test](#the-colour-test) again, through
  the model with the new records, where it has every calibrated image's
  photograph, and stores `null` for it otherwise; where it calibrates no
  image it keeps the test as it is.

#### One spelling per value

Two files that hold the same colour model hold the same bytes, and so the
same `colour_model_xxh128` and `content_xxh128`. A number has one spelling
except for zero and `NaN`, so the format fixes those two:

- **zero is `+0`**, bits `0x00000000`, in every column and in the
  metadata's numbers, `camera_response_q2` and
  `camera_response_covered_levels` among them. `-0` compares equal to it
  and has other bits. So a camera with no response has one spelling for its
  coefficient, `+0`, and its status says whether that zero was fitted. In
  `point_view_direction_coefficients` the same holds of the `float16`
  spellings, `0x0000` and `0x8000`;
- **`NaN` is the one bit pattern `0x7FC00000`**, in
  `image_exposure_offset_standard_errors` and
  `image_channel_offset_standard_errors`, the only columns that hold one,
  whether the row is that of an image that is not calibrated or of a
  calibrated image whose standard errors are not known.

The identity model of a version 20 file is the version 19 identity model
with every response coefficient and covered level `+0` and every camera's
response status `not_calibrated`, and that of a file of version 21 or
later the version 20 one with every view-direction coefficient `+0` and every
point's status `not_fitted`.

A writer brings the values it is handed to this spelling before it writes
and hashes them, as it sorts the tracks it is handed. A reader refuses a
file that stores `-0` or another `NaN`, and a verifier reports it, as each
does for a `per_image_adjustments` list out of its one order: the file was
not written by a conforming writer.

#### Presence and validity of the colour model

A valid `colour_model/` section satisfies all of the following; the writer,
the reader and the verifier all enforce them:

- a file of version 21 or later holds all thirteen entries and
  `content_hash.colour_model_xxh128`; a file of version 20 holds the eleven
  that do not start `colour_model/point_view_direction_`, none that does,
  and the hash key; a file of version 19 holds the eight of those eleven
  entries that do not start `colour_model/camera_response_`, none that
  does, and the hash key; a file of an older version holds neither an entry
  under `colour_model/` nor the hash key;
- each entry has the shape its name gives for the file's `image_count`,
  `camera_count` and `point_count`;
- `metadata.json.zst` holds exactly the eight keys in a file of version 21 or
  later, the seven in a version 20 file and the six in a version 19 file, its
  counts equal the top-level ones, and its `model` and `applied_to` are exactly
  the objects the file's version states;
- `image_status_names` is a non-empty list of unique names from
  `["not_calibrated", "calibrated"]`, and every `image_status` code is below
  its length; from version 20 `camera_response_status_names` is
  the same, for every `camera_response_status` code; and in a file of version 21
  or later `point_view_direction_status_names` is a non-empty list of unique
  names from `["not_fitted", "fitted"]`, and every
  `point_view_direction_status` code is below its length;
- every view-direction coefficient is finite, and those of a point that is
  `not_fitted` are `0`;
- a point that is `fitted` is finite (`w ≠ 0`) and has a patch frame whose
  `u` and `v` give a normal;
- every exposure offset, channel offset, vignetting coefficient and
  response coefficient is finite, each image's three channel offsets sum to
  `0` within `10⁻⁴`, every covered radius is finite and not negative, and
  every covered level is finite and in `0 ..= 255`;
- every camera's response is strictly increasing
  ([The response](#the-response)), and a camera whose response is not
  calibrated has a coefficient of `0`;
- every value has its one spelling
  ([One spelling per value](#one-spelling-per-value)): no value is `-0`,
  and every `NaN` has the bit pattern `0x7FC00000`;
- an image that is not calibrated has an exposure offset of `0`, channel
  offsets of `0` and standard errors of `NaN`;
- a calibrated image's two standard errors are finite values that are not
  negative, or both `NaN`;
- `calibration.state` is `calibrated` exactly when some image is calibrated,
  and the object holds exactly the keys of its state and the file's
  version, with `image_connected_sets` one entry per image, each leftover
  finite and not negative (`held_out_leftover_levels_rgb` three such
  numbers or `null`), each option in its range, and, from version 21, a
  `held_out_view_spread_common_stops`, a
  `held_out_view_spread_chromatic_stops`, a
  `held_out_record_variance_ratio_common` and a
  `held_out_record_variance_ratio_chromatic` that are each `null` or finite and not
  negative, and a
  `colour_test` that is `null` or an object whose keys and values are
  those [The colour test](#the-colour-test) defines;
- in a file of version 21 or later `calibration.view_direction_term` is an
  object whose keys and values are those
  [The view-direction term](#the-view-direction-term) defines where some point
  is `fitted`, and `null`, or absent with the state `not_calibrated`, where none is.

### Observation source

A file declares at the top level which kind of observation it carries —
`feature_source ∈ {"sift_files", "embedded_patches"}` — and there is **no
mixing** within a file. The two modes differ only in the `tracks/` and `images/`
columns:

| | `sift_files` | `embedded_patches` |
|---|---|---|
| `tracks/feature_indexes` | **present** (index into `.sift`) | **absent** |
| `tracks/keypoints_xy` | **present** (the coordinate, alongside the reference) | **present** (the coordinate) |
| `images/feature_tool_hashes` | **present** | **absent** |
| `images/sift_content_hashes` | **present** | **absent** |
| `images/image_file_hashes` | **absent** (image hash reachable via the `.sift`) | **present** (direct image identity) |
| 2D coordinate source | `keypoints_xy[j]`, read in preference to `.sift[feature_indexes[j]]` | `keypoints_xy[j]` directly |

An `embedded_patches` file is self-contained — it needs no `.sift` companion, and
its workspace `feature_prefix_dir` is optional.

**Image identity.** A `sift_files` file pins each source image *indirectly*:
`.sfmr` → `sift_content_hashes[i]` → the `.sift` file → its `image_file_xxh128`.
With the `.sift` link gone, an `embedded_patches` file stores that same image hash
directly in `images/image_file_hashes`, so the reconstruction still verifies
which image each observation came from.

#### The embedded-patch feature relationship

`keypoints_xy[j]` is the 2D image coordinate of observation `j` — where point
`point_indexes[j]` is observed in image `image_indexes[j]`. It is the
`embedded_patches` counterpart of the SIFT detection a `sift_files` file reaches
through `feature_indexes`: the coordinate a consumer triangulates and
bundle-adjusts against. How a producer arrives at it — a patch-registration
pipeline today, a learned detector later — does not change its meaning.

Because the observed point also carries an oriented patch (the `(u, v)`
frame, [Per-point patch frame](#per-point-patch-frame-optional)), the
keypoint additionally fixes that observation's patch geometrically: the patch is
the point's surfel moved across the line of sight from this view's camera so that
its centre projects to the keypoint in this view. An `embedded_patches` file therefore requires the
patch frame (`has_uv_frames = true`). A writer refuses to write an
`embedded_patches` file without it, and a reader and a verifier refuse one whose
`has_uv_frames` is `false` or absent.

For observation `j` with `i = image_indexes[j]`, `p = point_indexes[j]`,
`k = keypoints_xy[j]`, point `X_p`, frame `u = patch_u_halfvec_xyz[p]`,
`v = patch_v_halfvec_xyz[p]`, `n = normalize(u × v)`, and camera `i`'s
intrinsics + world→camera pose `(R_i, t_i)`:

1. The surfel lies in the **patch plane** `Π_p` through `X_p` with normal `n`.
2. The keypoint selects the per-view **anchor** `A_j` — the point that projects
   to `k` on the plane through `X_p` perpendicular to the line of sight
   `X_p − o`. Unproject `k` to a world ray (camera centre `o = −R_iᵀ t_i`,
   direction `d = R_iᵀ · pixel_to_ray(k)`, which inverts distortion for all
   camera models), then intersect with that plane:
   `λ = |X_p − o|² / (d · (X_p − o))`, `A_j = o + λd`.
3. The observation's patch is the surfel centred at `A_j` carrying the point's
   frame, `{ A_j + s·u + t·v : (s, t) ∈ [−1, 1]² }`, rendered into image `i` by
   projecting each grid sample through the camera model.

Setting `k = project_i(X_p)` gives `A_j = X_p` — the patch centred on the point,
the implicit `sift_files`/v3 behaviour — so a keypoint is exactly a per-view
shift of the surfel centre across the line of sight, `δ_j = k − project_i(X_p)`,
and the observation's patch is the surfel translated by `A_j − X_p`, parallel to
`Π_p`. The patch
**bitmaps** (`patch_bitmaps_y_x_rgba`, if present) live in the surfel's own
`(s, t)` frame and are unaffected by the anchor.

Edge cases: there is no anchor when `d · (X_p − o) <= 0`, a ray at or past a
right angle to the line of sight, which only a field of view wider than a right
angle or a point behind camera `i` can produce — a
consumer needing the anchor MAY fall back to `A_j = X_p`; the keypoint itself
stays a valid 2D observation. For a **point at infinity** (`w = 0`) the
patch is a region of the direction sphere rather than a plane (see the patch-frame
section), and the anchor is defined analogously on that frame.

**Files anchored on the patch plane.** A file's writer may have derived each
observation's square from the anchor where the keypoint's ray meets the patch
plane `Π_p` (`λ = ((X_p − o) · n) / (d · n)`). Such a file's keypoints mean the
same thing, the pixel where the photograph sees the point, and its patch frames
and bitmaps are stored the same way; only the square a reader derives at an
observation (its anchor, the affine shape below, and any render through it,
such as the reference observation's render the bitmap was taken from) can
differ. The two anchors lie on the same ray and coincide where the keypoint is
the point's projection, and the two squares part further as the keypoint's
distance from that projection and the angle between `Π_p` and the plane facing
the camera grow. No field and no stored value records which anchor a writer
used, and none changes meaning: a reader reads every file by the anchor
defined above, and the version is unchanged. A consumer that needs the
patch-plane anchor computes it from the same stored values.

##### Deriving keypoint shape, scale, and orientation

The keypoint is stored as a bare 2D coordinate, but its local **affine shape**
— the `sift_files` counterpart being the `.sift` affine frame — is not lost: it
is the image-space projection of the point's patch frame, evaluated at the
observation's anchor. No shape data is stored per observation because it is
fully determined by `(u, v)`, the anchor `A_j`, and the camera model.

For observation `j` with anchor `A_j` (from the construction above), point
frame `u = patch_u_halfvec_xyz[p]`, `v = patch_v_halfvec_xyz[p]`, and camera
`i`'s projection `project_i(·)` (intrinsics ∘ distortion ∘ world→camera):

1. `k  = project_i(A_j)` — the keypoint (≈ `keypoints_xy[j]` by construction).
2. `pu = project_i(A_j + u)`, `pv = project_i(A_j + v)` — the projected tips of
   the two half-axes.
3. The local affine matrix is `A = [ pu − k | pv − k ]` (2×2, columns are the
   projected half-axes). It maps the unit square `(s, t) ∈ [−1, 1]²` to the
   patch's image footprint, so it is the linearization (Jacobian) of the
   projection restricted to the patch plane, scaled by the half-extents.

From `A` a consumer recovers the usual keypoint attributes: **scale** from the
column norms (or `√|det A|` for the area-equivalent radius), **orientation**
from `atan2` of a chosen column, and **anisotropy** from the ratio of the two
singular values. An overlay that draws oriented ellipses (an SVD of `A` gives
the semi-axes and rotation) can therefore treat an `embedded_patches`
observation exactly like a `sift_files` one.

This is an approximation valid over the patch footprint: for wide-baseline or
strongly distorted views the true footprint is not an exact ellipse. Where
there is **no anchor** (a ray at or past a right angle to the line of sight)
the anchor falls back to `A_j = X_p`, so the shape degrades to
the frame projected at the point centre. For a **point at infinity** (`w = 0`)
there is no anchor plane: the frame is tangent to the direction sphere, so `A_j`
and the two half-axis tips are projected as *directions* (`w = 0` folds out the
camera translation), giving a roughly circular footprint. Because the patch
frame is per point (not per observation), two views of the same point share
`(u, v)` in the world but generally yield **different** `A` matrices, since
`project_i` differs per camera.

## Data Ordering and Constraints

### Critical Ordering Requirements

1. **Tracks must be sorted lexicographically**:
   - The track arrays (`image_indexes`, `point_indexes`, and whichever per-observation column the mode carries — `feature_indexes` for `sift_files` or `keypoints_xy` for `embedded_patches`) MUST be sorted lexicographically by `(point_indexes[i], image_indexes[i])` and remain parallel under that order
   - Primary sort: by point index (all observations of point 0, then point 1, etc.)
   - Secondary sort: by image index within each point's observations
   - This provides deterministic ordering and enables efficient extraction of observations per point
   - Example: `[(0,5), (0,12), (0,15), (1,3), (1,8), (2,1), ...]` where tuples are `(point_index, image_index)`

2. **Observation counts must align**:
   - `observation_counts[i]` = number of entries in track arrays where `point_indexes == i`
   - `sum(observation_counts)` must equal `observation_count`

3. **A reference observation counts in the sorted run**:
   - `reference_observations[i]` indexes point `i`'s run in that sorted order;
     a writer that sorts the tracks it was handed moves each index with the
     observation it named.

### Index Relationships

- `camera_indexes[i]` → index into `cameras` array
- `image_indexes[j]` → index into `images` arrays
- `feature_indexes[j]` (sift_files) → index into feature file for `images[image_indexes[j]]`; in `embedded_patches`, `keypoints_xy[j]` carries the 2D coordinate directly
- `point_indexes[j]` → index into `points3d` arrays
- `points3d/patch_parent_point_indexes[i]` → index into `points3d` arrays, the point whose patch is the parent of point `i`'s, or `0xFFFFFFFF` for none
- `annotations/distance/image_indexes[i, k]` → index into `images` arrays (for endpoint `k ∈ {0, 1}` of distance `i`), or `0xFFFFFFFF` for an absent endpoint
- `annotations/distance/units[i]` → index into `annotations/distance/metadata.json`'s `unit_names` legend
- `annotations/edge/image_indexes[j]` → index into `images` arrays (for vertex `j` of the edges)
- `colour_model/image_status[i]` → index into `colour_model/metadata.json`'s `image_status_names` legend
- `colour_model/metadata.json`'s `calibration.image_connected_sets[i]` → the connected set of image `i`, a number with no meaning beyond which images share it

## Compression Details

Every entry of a `.sfmr` file is written at the same zstandard level. The
writer's default level is 3. The rest is the container's;
see [archive-container.md](archive-container.md).

## File Naming Convention

Binary entry names follow the container's
`{field_name}.{dim1}.{dim2}...{dtype}.zst` convention:

- `positions_xyzw.2107.4.float64.zst` → 2107 points, 4 homogeneous coordinates, float64
- `camera_indexes.18.uint32.zst` → 18 images, uint32 indices
- `quaternions_wxyz.18.4.float64.zst` → 18 images, 4 components, float64

A `.sfmr` file uses `int8`, `uint8`, `uint32`, `int32`, `float16`, `float32`, `float64`, and `uint128` (a raw
16-byte XXH128 digest per element).

## Integrity Verification

### Hash Computation

The hashes, which files each covers, and the order they combine in are given
once, under [Content Hash](#2-content-hash-content_hashjsonzst).

### Verification Process

A verifier checks both the hashes and the structural rules a hash cannot see.
For the hashes:

1. Decompress each file and hash the raw uncompressed bytes (do NOT re-serialize JSON)
2. Recompute section and overall hashes as described above
3. Compare with stored values in `content_hash.json.zst`, which must store
   `derived_xxh128`.
4. If any hash mismatches, file is corrupted

For the structure, a file fails verification when:

- its `version` is one the readers refuse, below 16, 0 or newer than the
  verifier knows (it reports the readers' message as the one error and checks
  nothing more; see [Format versions](#format-versions)), `feature_source` is
  not one of its two values, or `world_space_unit` is not one of the five
  units;
- a `frames/` section is present without a `rigs/` section;
- a camera breaks a rule of [Cameras](#4-cameras-camerasmetadatajsonzst) on its
  model, its parameters or their values;
- a sensor pose in `rigs/` is not finite, a sensor's quaternion is not of unit
  length, or either column does not hold one row per sensor;
- the archive holds an entry where its flag, `feature_source` or section says
  the file holds none ([File Structure](#file-structure)), one error per
  entry;
- a camera's `per_image_adjustments` or an image's intrinsic adjustment breaks
  a rule of
  [Per-image intrinsic adjustments](#per-image-intrinsic-adjustments-optional)
  (a non-zero adjustment is valid), or `cameras/metadata.json` does not
  parse;
- `images/metadata.json` has no boolean `has_thumbnails`, or the archive has
  no `written.json.zst`;
- the `has_*` flags in `points3d/metadata.json` break a presence rule between
  the optional per-point columns and `feature_source`;
- `positions_xyzw` is not `point_count` rows of 32 bytes,
  a row holds a NaN or infinite value, a `w = 0` row has a zero direction, or
  the number of `w = 0` rows differs from `infinity_point_count`;
- `has_point_constraints` is set without a readable `point_constraint_names`
  legend, or the constraint triple has a column that is not `point_count` rows
  long or breaks a rule of
  [Per-point constraints](#per-point-constraints-optional);
- a `camera_indexes` entry is not below `camera_count`;
- the tracks are not sorted by `(point_indexes, image_indexes)`, an
  `observation_counts` entry is below `1`, the counts do not sum to
  `observation_count`, or an entry is not the number of track rows that name
  its point;
- with `has_uv_frames` set, `reference_observations` is
  not `point_count` rows of 4 bytes, or a row is neither `-1` nor an index from
  `0` to `observation_counts[i] − 1` into its point's observations, the
  constraint
  [`tracks/reference_observations`](#tracksreference_observationsnint32zst-with-the-patch-frame)
  states;
- with `has_uv_frames` set in a file of version 23 or later,
  `patch_parent_point_indexes` is missing, is not `point_count` rows of 4
  bytes, or breaks one of the three rules
  [its section](#points3dpatch_parent_point_indexesnuint32zst-version-23-with-the-patch-frame)
  states: a row that is neither `0xFFFFFFFF` nor below `point_count`, a parent
  or a child with no patch, or a patch that is its own ancestor;
- `has_feature_indexes` in `tracks/metadata.json` disagrees with
  `feature_source`, an `embedded_patches` file sets `has_keypoints_xy` to
  `false`, or a `sift_files` file of version 17 or later does not set it to `true`;
- `keypoints_xy` is not `observation_count` rows of 8 bytes, or a row is not
  finite or lies outside `[0, width) × [0, height)` of its image's camera, the
  constraint [`tracks/keypoints_xy`](#trackskeypoints_xym2float32zst) states;
- `has_observation_readings` is set without a readable
  `observation_reading_options`, an observation-reading column is not
  `observation_count` rows of its shape, or
  `zncc_self_similarity_ellipse_axes_is_at_least` holds a value other than `0`
  or `1`;
- either image-reading column or the `image_to_gray` key is missing, a column is
  not `N` rows of its shape, a reading is not finite, a sharpness, `Exx` or
  `Eyy` is negative, or `image_to_gray` is not an object with a non-empty string
  `formula`, an optional integer `quantize_bits` from 1 to 16 and no other key.
  Whether `formula` follows the [grammar](#image_to_gray) is checked by the
  reader that parses it, not by the verifier;
- with both `has_normals` and `has_uv_frames`, the
  full `normals_xyz` column is present, or `underived_normals_xyz` is missing,
  extra or holds another number of rows than the file has underived points,
  or the entry appears in a file that may not hold it
  ([Derived normals](#derived-normals));
- a file carries a part of the annotations that its version does not define
  ([Version 21 → Version 22](#version-21--version-22)):
  `distance_measurement_count`, `measurements_xxh128` or any `measurements/`
  entry in version 16 or from version 22; `annotation_edge_count`,
  `annotations_xxh128` or any `annotations/` entry before version 21; or
  `annotation_distance_count` or any `annotations/distance/` entry before
  version 22;
- the patch surface's keys or entries break a rule of
  [Validity](#validity), or its rows do: a version 16 or 17 file carries
  any of the patch surface's keys or entries, `has_patch_surface` is set without
  `has_uv_frames`, an entry is missing, unflagged or named with another `N`,
  `R`, `M` or `B`, the resolution is not a positive integer or differs from
  the bitmaps', the status legend is missing or names a status twice or one
  the format does not define, a coding object is missing or not exactly the
  format's, a stored status code is past the legend's end, a visibility bit is `1` at an
  excluded texel or in the padding, a point with no patch surface is
  measured or it or one of its observations holds a non-zero row, an
  unmeasured point with a patch surface holds a row other than the default,
  a point with a patch surface has included texels and no included centre
  texel, or a point at infinity holds a height;
- `annotations_xxh128`, or in a version 17 to 21 file `measurements_xxh128`,
  disagrees with whether any kind of annotation it covers is present; a kind's
  entries appear without its `metadata.json.zst`, its top-level count
  disagrees with its presence, or its own metadata lacks the count, states
  one below 1 or disagrees with the top-level one; the distance kind's lacks
  a valid `unit_names` legend, or the edge kind's lacks `edge_vertex_count`;
  or a column of either has the wrong byte length or breaks a rule of
  [Annotations](#10-annotations-optional-version-17);
- a file older than version 19 carries `colour_model_xxh128` or any
  `colour_model/` entry, a file older than version 20 carries an entry
  whose name starts `colour_model/camera_response_`, a file older than
  version 21 carries one whose name starts
  `colour_model/point_view_direction_`, a file of version 19
  or later lacks the hash or one of the entries of its version (eight in
  version 19, eleven in version 20, thirteen from version 21), or the section
  breaks a rule of
  [Presence and validity of the colour model](#presence-and-validity-of-the-colour-model).

A verifier reports every failure it finds rather than stopping at the first; a
file whose entries it cannot read at all is an error, not a list of failures.

## Implementations

The code that reads, writes and verifies `.sfmr` files is:

- Rust: `read_sfmr`, `read_sfmr_metadata`, `write_sfmr` and `verify_sfmr` in
  [`sfmtool-sfmr-format`](../../crates/sfmtool-sfmr-format/src/lib.rs).
  The workspace rule of
  [Workspace Concept and Path Resolution](#workspace-concept-and-path-resolution)
  is `sfmtool_archive_io::resolve_workspace_dir`
  ([source](../../crates/sfmtool-archive-io/src/workspace.rs)), which the
  `.sfmr`, `.matches` and `.kdf` crates all call. This crate's
  `resolve_workspace_dir` applies it to a file's metadata; `read_sfmr` puts
  what it finds in `SfmrData::workspace_dir`, `None` when it finds nothing, and
  `SfmrReconstruction::load` in `sfmtool-core`, which needs the workspace,
  fails with an error naming the file and the three lookups it tried.
- Python: the same four functions in `sfmtool.fileio`, which take and
  return a dict of NumPy arrays and metadata
  ([bindings](../../crates/sfmtool-py/src/fileio/sfmr.rs)), and
  `sfmtool.reconstruction.SfmrReconstruction`, whose `load` and `save`
  most of the Python package uses
  ([bindings](../../crates/sfmtool-py/src/reconstruction/sfmr_reconstruction.rs)).
  `write_sfmr` and `SfmrReconstruction.from_data` take the keys that
  `read_sfmr` returns and refuse any other with `ValueError`, which names it
  and the keys taken, so a misspelled optional key is not lost. They check each
  dict in it that has fixed keys in the same way: `metadata`, its `workspace`
  and the workspace's `contents`; `depth_statistics`, its `images` and their
  `observed`, where `write_sfmr` keeps the statistics it is given;
  `rig_frame_data`, its `rigs_metadata`, the `rigs` in that and its
  `frames_metadata`; `observation_readings` and its `options`;
  `image_to_gray`; `annotations` and each kind; and `colour_model` with the
  dicts in its `calibration`. The keys of `tool_options` and of the workspace's
  `feature_options` are free, and are stored as given. `workspace_dir` and
  `content_hash` are taken and not read, and neither are `depth_statistics` and
  `observed_depth_histogram_counts` where the statistics are computed.
  `SfmrReconstruction.clone_with_changes` refuses an unknown key of the
  dicts it takes under these names in the same way, and
  `EditedReconstruction` one of the `observation_readings` in a point
  record.

Every error of a reader and of `verify_sfmr` names the file once. A failed
filesystem call is `SfmrError::IoPath`, a version no longer read is
`SfmrError::VersionNoLongerRead`, and any other error, such as a missing entry
or a broken rule, is the `source` of a `SfmrError::InFile` with the path
([archive-io-crate.md § Naming the file in an error](archive-io-crate.md#naming-the-file-in-an-error)).
The errors of `SfmrReconstruction::load` do too. `SfmrError::reason` gives what is
wrong without the path, for a report that lists the path beside it.

A file of a version no longer read
([Format versions](#format-versions)) is refused by `read_sfmr`,
`read_sfmr_metadata`, `read_sfmr_image_names` and `read_sfmr_content_hash`
with `SfmrError::VersionNoLongerRead`, which the Python bindings raise as
`OSError`, and `verify_sfmr` reports it as the file's one error. The
format crate holds the current version as `SFMR_FORMAT_VERSION`, the
gate of the distances as `MEASUREMENTS_FORMAT_VERSION` (`17`), that of the
`annotations/` section as `ANNOTATIONS_FORMAT_VERSION` (`21`), the version from
which it holds the distances as `ANNOTATION_DISTANCE_FORMAT_VERSION` (`22`), the
patch surface gate as `PATCH_SURFACE_FORMAT_VERSION` (`18`), the colour model
gate as
`COLOUR_MODEL_FORMAT_VERSION` (`19`), the camera response gate as
`COLOUR_RESPONSE_FORMAT_VERSION` (`20`), the colour test gate as
`COLOUR_TEST_FORMAT_VERSION` (`21`), the view-direction term gate as
`VIEW_DIRECTION_TERM_FORMAT_VERSION` (`21`), the gate of the camera models
`SIMPLE_FISHEYE` and `EQUIRECTANGULAR` as they are now as
`COLMAP_CAMERA_MODELS_FORMAT_VERSION` (`21`), the version from which a
`sift_files` file must carry `tracks/keypoints_xy` as
`SIFT_FILES_KEYPOINTS_FORMAT_VERSION` (`17`), the oldest version read as
`SFMR_OLDEST_READ_VERSION` and the release the refusal names as
`SFMR_LAST_RELEASE_READING_OLDER_VERSIONS`
([`types.rs`](../../crates/sfmtool-sfmr-format/src/types.rs)). A version 16
`sift_files` file without `tracks/keypoints_xy` gets the column from
`SfmrReconstruction::load`, which builds it from the `.sift` files when they
match the file's `sift_content_hashes`, or from `SfmrReconstruction::save`,
which reads it from them for a value that still lacks it and refuses to write
when they cannot supply it. `sfm ws upgrade` rewrites an older file by
loading and saving it.

`verify_sfmr` returns `(is_valid, error_messages)`. The zstandard level is
`WriteOptions::zstd_level` in Rust and the `zstd_level` argument of the
`write_sfmr` binding, both defaulting to 3.

In memory, a file's contents are held by
[`SfmrReconstruction`](../../crates/sfmtool-core/src/reconstruction/data.rs) in
`sfmtool-core`, as nalgebra geometric types. Its
[`conversion`](../../crates/sfmtool-core/src/reconstruction/data/conversion.rs)
child module converts between that and the columnar entries this spec
describes. Other parts of this spec are implemented by:

- The camera models table: the camera model registry declares each row once,
  and both directions of the conversion between the JSON `parameters` object
  and the in-memory `SfmrCamera` are generated from it — see
  [camera-model-registry.md](../core/camera/camera-model-registry.md).
- The image name rule of [`images/names.json.zst`](#imagesnamesjsonzst):
  [`sfmtool_archive_io::validate_image_name`](../../crates/sfmtool-archive-io/src/image_name.rs),
  applied to a whole list by `validate_image_names`, which the `.matches` and
  `.kdf` format crates call too. The rule that no name repeats is
  `sfmtool_archive_io::validate_unique_image_names`; in memory,
  `SfmrReconstruction::from_sfmr_data` and `ImageSet::check_unique_image_names`
  apply it to a value the reader did not check, and `add_images` refuses a
  name the reconstruction already holds.
- The rule for [labels](#labels):
  [`sfmtool_sfmr_format::validate_stored_label`](../../crates/sfmtool-sfmr-format/src/label.rs),
  with the limit as `STORED_LABEL_MAX_CHARACTERS` and the broken part as
  `StoredLabelError`. `validate_distance_annotations` and
  `validate_edge_annotations` ask it of every row, and the steps that set a
  label in `sfmtool-core`, `set_measurement_label` and `set_annotation_label`,
  and the two commits ask it too, so a label is refused where it is given
  rather than on save. In Python each refusal is a `ValueError`, also for a
  `str` that holds a surrogate.
- The image readings' coherence: `ImageReadings::coherence`, which
  `sfm pick-images` reports beside the sharpness.
- Minimal files: `sfm xform --minimal` writes one.
- The patch frame: `sfmtool_sfmr_format::patch_frame_is_stored` is the test
  that a row of `patch_u_halfvec_xyz` is present. In memory, and to Python,
  the normals are `(N, 3)`, the rows a reader rebuilds
  ([`points3d/underived_normals_xyz`](#points3dunderived_normals_xyzk3float32zst-optional)).
- The thumbnail edge: `sfmtool_sfmr_format::THUMBNAIL_SIZE` is its single
  declaration, from which the entry name, the read and write paths and the
  section metadata are derived. The format crate asserts at compile time that
  it equals `sfmtool_sift_format::THUMBNAIL_SIZE`, and Python sees it as
  `sfmtool.THUMBNAIL_SIZE`, because the SIFT extractors produce the pixels.
- The patch surface: the columns are `PatchSurfaceColumns`
  (`SfmrData::patch_surface`), the status codes `PatchSurfaceStatus`, whose
  `from_code` and `TryFrom<u8>` refuse a code the format does not define, and
  the codec is `decode_patch_height`,
  `encode_patch_height`, `PATCH_HEIGHT_EXCLUDED`, `pack_visibility_bits`,
  `unpack_visibility_bits`, `visibility_row_bytes` and `centre_texels`, with
  `point_has_patch_surface` and `points_with_a_patch_surface` for which points
  have a patch, `PatchSurfaceColumns::default_rows` for a surface whose every
  point is unmeasured and `default_visibility_row` for one observation's
  default row, in
  [`patch_surface.rs`](../../crates/sfmtool-sfmr-format/src/patch_surface.rs),
  whose one validation, `validate_patch_surface` with the columns beside the
  patch surface as a `PatchSurfaceContext`, read, write and verify all call,
  and so does the in-memory reconstruction. Python's `read_sfmr` and
  `write_sfmr` carry the patch surface as three flat keys, the `(N, R, R)`
  `int8` `patch_height_codes_y_x`, the `(M, B)` `uint8`
  `patch_visibility_y_x_bits` and the `(N,)` `uint8` `patch_surface_status`,
  given together or all `None`, as stored. `SfmrReconstruction` holds them as
  `PointSet::patch_surface`, and `SfmrReconstruction.patch_height_codes_y_x`,
  `patch_visibility_y_x_bits` and `patch_surface_status` read them in Python.
- The patch parents: the column is `SfmrData::patch_parent_point_indexes`, and
  `validate_patch_parents` in
  [`patch_parents.rs`](../../crates/sfmtool-sfmr-format/src/patch_parents.rs)
  is the one check of its rows that read, write and verify call, and so does
  the in-memory reconstruction. It marks the chain it follows from each point
  and passes each point once, so its time is linear in the point count
  whatever the depth, and it does not recurse. How an edit moves the links is
  [core/reconstruction/patch-parents.md](../core/reconstruction/patch-parents.md).
- The image readings: the columns are `ImageReadingColumns` and their rules
  `validate_image_readings`, which read, write and verify all call
  ([source](../../crates/sfmtool-sfmr-format/src/image_readings.rs)); the
  shape check of the `image_to_gray` object is the `.sift` format crate's
  `validate_image_to_gray`, and the grammar is parsed by
  `ImageToGray::from_json` in `sfmtool-core`, which
  `SfmrReconstruction::from_sfmr_data` calls. In memory each image carries its
  row as `SfmrImage::readings`, an `ImageReadings`, and the conversion is
  `ImageSet::image_to_gray`. The readings are computed by
  `image_readings_from_rgb`, the function every `.sift` writer calls.
  [Where a writer gets the values](#where-a-writer-gets-the-values) is
  `SfmrReconstruction::gather_image_readings`, which
  `SfmrReconstruction::save(path, progress)` calls for a value that lacks a
  row, reporting the images it gathers through `progress` and stopping when it
  is cancelled, and `fill_image_readings(progress)` stores in the value, as SfM
  Explorer does before it records the version a save writes
  ([source](../../crates/sfmtool-core/src/reconstruction/image_readings.rs));
  `write_sfmr` refuses a value without them and computes nothing. The Python
  `SfmrReconstruction.save` takes an optional `sfmtool.progress.Progress` as
  `progress`, which receives the phase `image readings` and its count of
  `image`, and gathers with the GIL released, on a thread of its own while
  the calling thread runs Python's signal handlers every 50 ms. Ctrl+C
  pressed before or during the gather stops the save within about 50 ms and
  nothing is written: the photographs being decoded then finish, and the
  save checks for cancellation once more before it writes. A save that reads `.sift` files costs one small read per
  image; one that decodes images costs about one decode per
  image (a 1920-pixel JPEG decodes to grey in about 6 ms on one thread).
  The gather runs in two passes on the rayon pool. The first takes every
  row that needs no decode, from the value or a `.sift` file, all in
  parallel, and reads the size of each photograph left from its header
  (`image_dimensions`). The second decodes those photographs with at most `K`
  at once: the core count capped so that `K` photographs fit in half of
  physical memory at 16 bytes per pixel of the largest of them, at least 1,
  which is the rule and the function (`concurrent_images_in_memory`) `.sift`
  building sizes its images in flight by
  ([core/features/sift.md § Building `.sift` files](../core/features/sift.md#building-sift-files)).
  So a 64 GiB machine decodes 10 photographs of 200 megapixels at once
  rather than one per rayon thread, and 12-megapixel ones on every core.
  There is no environment variable to set `K`: a decode's footprint does not
  depend on the extraction settings as SIFT's does, so the measured figure
  and the memory are all that size it, and the second pass is short beside
  a SIFT extraction of the same photographs. The bound is
  on jobs, not threads: `K` jobs are spawned in one `rayon::scope` and each
  decodes the next photograph until none is left, so a thread that steals a
  second job while it waits inside a decode's rayon work still leaves at most
  `K` decodes in flight. Nothing blocks but the scope, which a rayon thread
  waits on by running the pool's work, so a gather called from inside the
  rayon pool, even one of a single thread, neither deadlocks nor adds
  threads. The 16 bytes per pixel are what one photograph holds while it is
  read: the decoded RGB frame, 3 bytes, and the decoder's buffers beside it,
  with the readings adding only their 480-pixel reading image, not a grey
  copy of the frame. Each figure is the rise in the process's
  `PeakPagefileUsage` (private commit) over its level just before, in a fresh
  process after a warm-up on a 64×64 JPEG, for one photograph decoded with
  `ImageU8::read_rgb` and read by `image_readings_from_rgb`, on a 32-core
  Windows machine. Baseline JPEGs, centre crops of a 16320×12240 phone
  photograph written at quality 95, and two of the originals:

  | Photograph | Megapixels | Bytes per pixel |
  |---|---|---|
  | 2048×1536 JPEG | 3.1 | 5.4 |
  | 4000×3000 JPEG | 12 | 4.9 |
  | 8000×6000 JPEG | 48 | 4.7 |
  | 12000×9000 JPEG | 108 | 4.8 |
  | 16320×12240 JPEG (2 photographs) | 200 | 4.7, 4.9 |
  | 4000×3000 progressive JPEG | 12 | 8.0 |
  | 4000×3000 PNG, RGB / RGBA | 12 | 4.0 / 7.1 |
  | 4000×3000 PNG, 16-bit RGB / RGBA | 12 | 9.1 / 11.1 |
  | 4000×3000 TIFF | 12 | 6.1 |

  The constant rounds the largest, 11.1, up to 16, since guessing high only
  gives up some concurrent decodes, while guessing low risks running out of
  memory. A 200-megapixel JPEG's decode and readings took under 0.9 s and a
  12-megapixel one's under 0.09 s, the process's start included. The Python
  writers that copy thumbnails from `.sift` files (`sfm solve` and
  `sfm from-colmap-bin`, through
  [`sfmtool.colmap.io`](../../src/sfmtool/colmap/io.py)) copy the readings
  beside them, `sfm undistort` passes the readings of the images it writes,
  and `sfm merge` passes its inputs' rows. The `read_sfmr` / `write_sfmr`
  dicts carry them as `image_to_gray`, `sharpness` and
  `gradient_structure_tensors_xx_yy_xy` (present in every dict read from a
  file, and required in one written), and the
  Python `SfmrReconstruction` has read-only getters of the same names and
  accepts them in `clone_with_changes` and `from_data`.
- The per-image intrinsic adjustments: in memory each image carries its own
  as `SfmrImage::intrinsic_adjustment`, an
  [`IntrinsicAdjustment`](../../crates/sfmtool-core/src/camera/intrinsics.rs)
  that is zero by default, and the cameras' keys are
  `ImageSet::per_image_adjustments`, one `PerImageAdjustments` per camera or
  empty when no camera varies anything
  ([image_set.rs](../../crates/sfmtool-core/src/reconstruction/data/image_set.rs)).
  `ImageSet::image_intrinsics(i)` (and `SfmrReconstruction::image_intrinsics`,
  and `image_intrinsics(i)` on the Python `SfmrReconstruction`) returns the
  intrinsics image `i` was taken with, borrowed when its adjustment is zero;
  `CameraIntrinsics::with_adjustment` applies one. The shared rules are
  `validate_per_image_adjustments` in the format crate's
  [types.rs](../../crates/sfmtool-sfmr-format/src/types.rs), which read, write
  and verify all call. The `read_sfmr` / `write_sfmr` dicts carry the columns
  as `focal_adjustments`, `principal_point_adjustments_xy`,
  `radial_bspline_adjustments` and `rolling_shutter_rates_xyz`, the
  `per_image_adjustments` keys as one list of names per camera, and the
  scanlines settings as `rolling_shutter_scanlines`, one `"ROWS"`, `"COLUMNS"`
  or `None` per camera. The scanlines setting is `SfmrCamera::rolling_shutter_scanlines`,
  a `RollingShutterScanlines`. `SfmrReconstruction::from_sfmr_data` in
  [conversion.rs](../../crates/sfmtool-core/src/reconstruction/data/conversion.rs)
  reads the corrections and the scanlines settings. Every adjustment a
  camera cannot take breaks a rule of the format or of the camera model, so
  `validate_per_image_adjustments` (in read, write and verify) or the
  camera's conversion refuses it, and `from_sfmr_data` returns
  `SfmrError::InvalidFormat`; its own check that each camera can take its
  images' adjustments (`CameraIntrinsics::check_adjustment`) is a guard
  behind those. `read_sfmr` and `write_sfmr_with_options` read
  and write all four columns and the scanlines settings as stored, bit for
  bit. Every consumer in the core library, SfM Explorer
  ([../gui/camera-views.md](../gui/camera-views.md)) and the Python package
  reads one image's camera through `image_intrinsics(i)`, with the image's
  adjustment applied
  ([../core/camera/sfmtool-pinhole-kernels.md § Per-image
  corrections](../core/camera/sfmtool-pinhole-kernels.md#per-image-corrections)).
  Among the reconstruction edits, the bundle adjustment lists a parameter in
  a camera's `per_image_adjustments` when it solves it, under a prior centred
  on the mean of the camera's images
  ([../core/reconstruction/bundle-adjust.md](../core/reconstruction/bundle-adjust.md),
  [../core/geometry/bundle-adjustment.md § The per-image
  corrections](../core/geometry/bundle-adjustment.md#the-per-image-corrections),
  and for the choice of a camera's scanlines
  [../core/reconstruction/bundle-adjust.md § The rolling-shutter
  scanlines](../core/reconstruction/bundle-adjust.md#the-rolling-shutter-scanlines)),
  and `drop_image_adjustments` removes one, folding the images' mean into the
  camera and keeping its scanlines setting
  ([../core/reconstruction/drop-image-adjustments.md](../core/reconstruction/drop-image-adjustments.md)).
  The converters: each COLMAP export writes a camera with a non-zero
  adjustment on any of its images as one COLMAP camera per image of it
  ([to-colmap-bin-command.md](../cli/colmap-interop/to-colmap-bin-command.md)),
  and the binary export refuses such a camera where it is a rig sensor's,
  since a COLMAP rig sensor holds one camera. `sfm to-nerfstudio` writes each
  frame's own intrinsics. Each COLMAP export and `sfm to-nerfstudio` refuse a
  reconstruction whose images carry a radial correction or rolling-shutter
  rates, which neither COLMAP nor nerfstudio holds; `sfm undistort` removes
  both with the distortion
  ([undistort-command.md](../cli/image-processing/undistort-command.md)).
- The reprojection errors: how the library computes a point's value
  (`SfmrReconstruction::recompute_point_errors` and the per-point rescoring
  the edits share) and which writer scores which points are in
  [../core/reconstruction/reprojection-errors.md](../core/reconstruction/reprojection-errors.md).

  The names the column goes by outside the file. The entry's name, and the
  keys that copy it field for field, stay `reprojection_errors`, because the
  format already says which statistic the column holds. The names a caller
  reads one point's value by carry `rms_`, because nothing beside them does:

  - `reprojection_errors`: `SfmrData::reprojection_errors` in
    `sfmtool-sfmr-format`, the key of the dict `read_sfmr` returns and
    `write_sfmr` takes, and the key of the dict `SfmrReconstruction.from_data`
    takes.
  - `Point3D::rms_reprojection_error`, one per entry of `PointSet::points` in
    `sfmtool-core`.
  - In Python, `SfmrReconstruction.rms_reprojection_errors`, the
    `clone_with_changes(rms_reprojection_errors=...)` keyword, and the
    `rms_reprojection_error` key of an `EditedReconstruction` point record.
  - `rms_error_px` in the viewer's MCP `get_point` reply.

  `analysis::inspect_point` copies the value into `PointInspection::error`, and
  `SfmrReconstruction.inspect_point` returns it under the dict key `error`; those
  keep the bare name.
- Points at infinity: `SfmrReconstruction::classify_points_at_infinity` applies
  the point-or-bearing test and stores each scored point as finite or at
  `w = 0` as the test decides, and `materialize_points_at_infinity` places
  every point at infinity at a finite point along its direction, at a distance
  it computes from the cameras so the point's parallax stays under one pixel;
  both carry patch frames as
  [Per-point patch frame](#per-point-patch-frame-optional) describes ([source](../../crates/sfmtool-core/src/analysis/infinity/convert.rs)).
- The keypoint affine shape of an `embedded_patches` observation:
  `SfmrReconstruction::observation_affine_shape`
  ([source](../../crates/sfmtool-core/src/reconstruction/data/affine_shape.rs)).
- Thumbnails: the colmap, opencv and sfmtool SIFT extractors and
  `sfm undistort` all resize with OpenCV's `INTER_AREA`, and a `.sfmr` writer
  that reads `.sift` files copies their rows. `sfm xform --add-thumbnails`
  builds rows from the photographs through the extractors' own resize, so they
  match the `.sift` rows byte for byte. In Rust,
  `reconstruction::thumbnail::thumbnail_from_rgb`
  ([source](../../crates/sfmtool-core/src/reconstruction/thumbnail.rs)) follows
  `INTER_AREA`'s arithmetic and gives the same rows for a photograph at least
  128 pixels on each side; it is the resize of the Rust `.sift` writer
  `build_sift_files` and of the viewer's display thumbnails. `resize_area`, the
  area resize for any size, averages the same way but does not match
  `INTER_AREA` bit for bit.
- Observation readings: the columns are `ObservationReadingColumns` and a row
  is `ObservationReading`, with the options in `ObservationReadingOptions`
  ([source](../../crates/sfmtool-sfmr-format/src/observation_readings.rs)); in
  memory, `PointSet::observation_readings` holds the rows, and
  [`patch::observation_reading`](../../crates/sfmtool-core/src/patch/observation_reading.rs)
  builds a row from a render's readings (`observation_reading`), reads a
  rendered tile (`read_view_tile`) and renders and reads every observation of
  a reconstruction (`read_cloud_observations`, Python
  `PatchCloud.read_observations`), each observation of a measured point on
  its tile through the surface (`render_observation_tile`,
  [`stored_bitmap.rs`](../../crates/sfmtool-core/src/patch/stored_bitmap.rs)).
  Python sees the columns as a dict under
  their column names with an `"options"` dict: `read_sfmr`'s
  `observation_readings`, `SfmrReconstruction.observation_readings` and
  `clone_with_changes(observation_readings=...)`.
- The observation confidence: the bench's commit and Add Image to Tracks fill
  `tracks/observation_confidence` for the observations they write, where the
  file has the column, and every other writer carries it. It is the score the
  bench's bars judge an observation by, and the bench reads a `0` back as a
  row with no score and reads the column back into a track put on the bench
  where the readings are absent. Add Image to Tracks is the writer that can
  store, in this column, the score against the render of the point's
  reference observation it searched with.
- The reference observations: the pick a writer makes is the reference-view
  rule's, and how each writer keeps the column true is in
  [../core/patch/reference-view.md § How each writer keeps the reference
  column true](../core/patch/reference-view.md#how-each-writer-keeps-the-reference-column-true).
- The sampler of a render: `Sampler`, `SamplerChoice` (the per-view rule is
  `SamplerChoice::PerView`, its default threshold
  `DEFAULT_ANISOTROPIC_THRESHOLD`, 1.5), `rule_sampler`, `minor_axis_loss` and
  `bilinear_mip_level` in
  [`camera/sampler.rs`](../../crates/sfmtool-core/src/camera/sampler.rs),
  with `MAX_ANISOTROPY` the anisotropic sampler's cap of 16 samples; why the
  rule has its two tests, and how `a = 1.5` was set, is in
  [image-warping.md § Choosing the sampler per
  view](../core/camera/image-warping.md#choosing-the-sampler-per-view). The
  blur-matched score is `BitmapScorer` and `score_against_bitmap`
  ([blur-matched-zncc.md](../core/patch/blur-matched-zncc.md)).
- Who writes and reads the observation readings. The bench reads the tile
  the readings are taken on, and the operations that work without the
  photographs read the stored rows: bundle adjustment's per-observation
  weight, the self-similarity culls, the ellipse as a bound on the point on
  its patch, and Track View before a committed track's first evaluation. Of
  the readers, only the bench turns the stored `cos θ` into an angle
  (`stored_measurement`), to show in Track View and over MCP, and a commit of
  the untouched row writes the same `float16` back; the Python bindings and
  MCP `get_point` pass `cos θ` on as it is. No decision reads the stored
  angle: the reference-view rule reads the angle of the tile it renders. The
  writer rounds the value it is handed in place, a score `z` to `1 − w`, so
  the hash of a value computed before it is written (`content_hash_of`) is
  the one the write stores; a reconstruction that saves a copy of itself
  (`SfmrReconstruction::save` in `sfmtool-core`) keeps its unrounded values,
  and its `content_xxh128` is still the hash of the file a save writes, since
  that hash runs the same rounding. Passing readings to `clone_with_changes`
  at another resolution than the stored bitmaps' is refused, and since
  nothing in the file records which sampler made a bitmap,
  `clone_with_changes` cannot check the sampler. The writers, each linked to
  the spec of its operation where one says what it writes:
  - the bench's commit, and so Track at Pixel's tracks, which reach a file
    through a commit:
    [../core/bench/editable-track.md § The commit](../core/bench/editable-track.md#the-commit);
  - `sfm xform --refine-normals`, Refine All Normals and `refit_points`:
    [../core/bench/refit-points.md § Writing the answers](../core/bench/refit-points.md#writing-the-answers);
  - Add Image to Tracks:
    [../core/reconstruction/add-image-to-tracks.md § What happens to one point](../core/reconstruction/add-image-to-tracks.md#what-happens-to-one-point);
  - `sfm embed-patches`:
    [../cli/reconstruction/embed-patches-command.md § Behaviour Notes](../cli/reconstruction/embed-patches-command.md#behaviour-notes);
  - `sfm xform --localize-keypoints`:
    [../cli/reconstruction/xform/localize-keypoints-command.md § What it does](../cli/reconstruction/xform/localize-keypoints-command.md#what-it-does);
  - `sfm xform --refine-keypoints`:
    [../cli/reconstruction/xform/refine-keypoints-command.md § Write-back semantics](../cli/reconstruction/xform/refine-keypoints-command.md#write-back-semantics);
  - `sfm xform --add-patch-bitmaps`:
    [../cli/reconstruction/xform/xform-command.md § Heavy Columns](../cli/reconstruction/xform/xform-command.md#heavy-columns);
  - `sfm merge`:
    [../cli/reconstruction/merge-command.md § Merge Process](../cli/reconstruction/merge-command.md#merge-process);
  - bundle adjustment (Rust and Python), the similarity transforms, point and
    image filters, the covered-observation prune, the viewer's edits and every
    other writer that copies, removes or reorders observations carry the rows,
    and a discovered bearing's new observations are not measured;
  - `clone_with_changes` clears the scores of each point whose reference
    observation is another observation than before (compared by image name,
    whether or not the tracks were replaced), and drops the columns where the
    bitmaps it leaves are at another resolution than the readings;
  - `sfm undistort`, the one writer that replaces the photographs, writes a
    new reconstruction with no readings.
- Normals and their confidence: `write_sfmr` sets the normal of each finite
  point with a patch whose frame gives one to `normalize(u × v)`
  ([Derived normals](#derived-normals)), and, in a file with the
  patch frame, each point at infinity's to zero, fills each other zero row of the normals from
  mean-viewing normals it recomputes from the geometry,
  and passes `normal_confidence` through untouched. It never invents or adjusts a
  confidence value, not even for a normal it fills in, so a caller that
  supplies both keeps them coherent. The Python `write_sfmr` treats the
  dict's `normals_xyz` the same way whether or not `skip_recompute_depth_stats`
  is set, since that flag chooses only where the depth statistics come from:
  an array is written as given, apart from those derived and filled rows; an
  explicit `None` writes no normals; and a missing key stands for an all-zero
  array, so every finite point gets its frame's normal or a mean-viewing one
  (a point at infinity has none, so its row stays zero). A dict from `read_sfmr`
  therefore writes back the normals it was read with. A caller that moves or
  rotates the points in the dict updates `normals_xyz` with them, or deletes
  the key to have them computed again. `SfmrReconstruction.from_data` builds
  its normals from the same dict by the same rule, since the in-memory
  `SfmrReconstruction::recompute_depth_statistics` it runs fills only the
  missing rows too
  ([source](../../crates/sfmtool-core/src/reconstruction/data/recompute.rs)),
  with the writer's test for a missing row, `is_missing_normal`. It fills a
  missing row as a write stores it: a finite point with a patch whose frame
  gives a normal takes `normalize(u × v)`, through the format crate's
  `patch_normal`, the function the writer and reader derive it with, and any
  other finite point the mean-viewing normal.
- World orientation: `sfm xform --rotate` and `--align-to` refine it after a
  solve.
- `world_space_unit`: `sfm xform --scale-to-median-measurement` scales a
  reconstruction and sets the field. The five units and their lengths in
  metres are `sfmtool_sfmr_format::WORLD_SPACE_UNITS`, re-exported by
  `sfmtool-core`, with `world_space_unit_in_metres` to look one up.
- The colour model: the columns are `ColourModelColumns`, with the record
  of the last joint calibration as `ColourCalibrationRecord` and its options
  as `StoredColourCalibrationOptions`, and the status codes are
  `ColourImageStatus` and `ColourResponseStatus`, in
  [`colour_model.rs`](../../crates/sfmtool-sfmr-format/src/colour_model.rs).
  `validate_colour_model` checks the columns and the record against the
  image and camera counts, and read, write and verify all route through it;
  the metadata's keys, its `model` and `applied_to` objects and its legends
  are checked by the parser in the same file, which read and verify share,
  against the file's version.
  `COLOUR_RESPONSE_FORMAT_VERSION` (20) is the version the response entries
  start at, which the reader and the verifier gate on; a version 19 file's
  columns read through `ColourModelColumns::with_identity_response`. The
  response's definitions are functions of the same file, which the format's
  rules and `sfmtool-core`'s model both call: `COLOUR_RESPONSE_START_LEVEL`
  (128), `colour_srgb_decode`, `colour_response_log2_gain`,
  `colour_response_light` and `colour_response_is_increasing`, the
  increasing rule.
  `ColourModelColumns::canonicalize` brings a value to
  [one spelling](#one-spelling-per-value), and `write_sfmr` calls it on the
  value it is handed.
  `ColourModelColumns::identity` is the identity model, which `read_sfmr`
  returns for a file older than version 19 and `write_sfmr` stores for a
  value whose `SfmrData::colour_model` is `None`. `write_sfmr` stores it
  too for a value that holds an identity model of other counts
  (`ColourModelColumns::is_identity`: each column of its shape for some
  image count and some camera count, with nothing fitted), as a value whose images or cameras
  were replaced after it was read does, since an identity model of any
  counts says only that nothing was fitted; a model with a fitted value
  and other counts is refused. The strings of the `model`
  object are the constants `COLOUR_MODEL_DECODE`, `COLOUR_MODEL_APPLY`,
  `COLOUR_MODEL_EXPOSURE`, `COLOUR_MODEL_CHANNEL_OFFSETS`,
  `COLOUR_MODEL_VIGNETTING`, `COLOUR_MODEL_RESPONSE`,
  `COLOUR_MODEL_RECENTRING` and `COLOUR_MODEL_CLIPPED`, and the tolerance on the sum of an image's channel
  offsets is `COLOUR_CHANNEL_OFFSET_SUM_TOLERANCE`. In memory,
  `SfmrReconstruction::colour_model` gives a `StoredColourModel`, which
  holds the model as `sfmtool-core`'s `ColourModel` with the standard errors
  and the calibration record, and which every operation that changes the
  images carries
  ([core/reconstruction/colour-model.md](../core/reconstruction/colour-model.md#the-colour-model-of-a-reconstruction)).
  Python sees the section in the dict `read_sfmr` returns and `write_sfmr`
  and `SfmrReconstruction.from_data` take, as `colour_model`: a dict of the ten columns under the names of
  their entries and `calibration`, the record as a dict with
  `image_connected_sets` as a `uint32` array and `held_out_leftover_levels_rgb`
  three numbers or `None` and `held_out_view_spread_common_stops`,
  `held_out_view_spread_chromatic_stops`,
  `held_out_record_variance_ratio_common` and
  `held_out_record_variance_ratio_chromatic` each a number or
  `None`, or `None` where no image is
  calibrated; `SfmrReconstruction.colour_model` gives a dict of that form for a
  reconstruction in memory, and a `load` followed by a `save` writes the
  section as it was read.
- The view-direction term: the two per-point columns are
  `ViewDirectionTermColumns`, the status codes `ViewDirectionStatus` and the
  rules on them `validate_view_direction_terms`, in
  [`view_direction_terms.rs`](../../crates/sfmtool-sfmr-format/src/view_direction_terms.rs),
  held in `SfmrData::view_direction_terms`; `None` there, and columns of any
  point count with no point fitted, are written as every point `not_fitted`.
  The figures are `ViewDirectionTermFigures` in the calibration record. In
  memory `PointSet::view_direction_terms` holds the coefficients beside the
  other per-point columns, as `float32`, so that successive turns do not add
  up the coarser rounding, and `carry_view_direction_term` is the rule of a
  changed patch
  ([core/reconstruction/colour-model.md § The view-direction terms](../core/reconstruction/colour-model.md#the-view-direction-terms)).
  Python sees the columns as `point_view_direction_coefficients` and
  `point_view_direction_status` in the dict `read_sfmr` returns and as
  properties of `SfmrReconstruction`, and the figures as
  `view_direction_term` in the `calibration` dict.
- Annotations: `AnnotationsData`, the section with one `Option` field per
  kind (`distance: Option<DistanceAnnotationsData>` and
  `edge: Option<EdgeAnnotationsData>`; the default, every kind `None`, means
  no annotations), and `validate_annotations`, which validates each kind
  present, live in
  [`annotations.rs`](../../crates/sfmtool-sfmr-format/src/annotations.rs).
  Read, write and verify all route through one validation function per kind,
  and every writer of the top-level counts sets them from the data through
  `AnnotationsData::set_metadata_counts`. In memory, `ImageSet::annotations`
  holds an `AnnotationsData` (read through `SfmrReconstruction::annotations`,
  `annotation_distance_count`, `annotation_edge_count` and
  `edge_vertex_count`), which each operation on a reconstruction carries as
  [core/reconstruction/stored-annotations.md](../core/reconstruction/stored-annotations.md)
  says. Python sees the section as a dict with one key per kind present,
  `{"distance": {...}, "edge": {...}}`, or `None` when there are no
  annotations; a kind that is absent has no key, and a dict naming no kind or
  an unknown kind is refused. The form is taken by `read_sfmr` /
  `write_sfmr`, `SfmrReconstruction.from_data`,
  `SfmrReconstruction.annotations` and `clone_with_changes(annotations=...)`,
  which replaces every kind at once, and
  `SfmrReconstruction.annotation_distance_count`, `annotation_edge_count` and
  `edge_vertex_count` give the counts.
  - The distance kind: `DistanceAnnotationsData`,
    `DistanceAnnotationsMetadata`, `LengthUnit` and
    `validate_distance_annotations` live in
    [`annotations/distance.rs`](../../crates/sfmtool-sfmr-format/src/annotations/distance.rs).
    `LengthUnit` derives its names and metre factors directly from
    `WORLD_SPACE_UNITS`. The columns stay flat arrays in their on-disk shapes,
    sentinels included; `DistanceAnnotationsData::row`, `rows`,
    `stated_distance` and `endpoint` read a row as a `DistanceAnnotationRow`
    whose absent stated distance and endpoints (`DistanceEndpoint`) are `None`,
    and `from_rows` writes the sentinels back (`ABSENT_ENDPOINT_IMAGE`,
    `NaN`), so a Rust reader outside the crate tests no sentinel. Its dict
    has five columns (`distances`, `units`, `image_indexes`, `endpoints_xy`,
    `labels`), whose arrays carry the file's sentinels as they are: `NaN` in
    `distances` for no stated distance, and `4294967295` (`0xFFFFFFFF`) in
    `image_indexes` with `NaN` in both of its `endpoints_xy` coordinates for
    an absent endpoint. `sfmtool.fileio.LENGTH_UNIT_NAMES` names the canonical
    unit codes.
  - The edge kind: `EdgeAnnotationsData`, `EdgeAnnotationsMetadata` and
    `validate_edge_annotations`, with the tolerance on a tangent's length as
    `EDGE_TANGENT_LENGTH_TOLERANCE` and the least number of vertices as
    `EDGE_MIN_VERTEX_COUNT`. The columns stay flat arrays in their on-disk
    shapes; `EdgeAnnotationsData::rows` reads them as one `EdgeAnnotationRow`
    per edge, each a label and its `EdgeVertex` values with the side flags as
    booleans, and `from_rows` writes the columns back. Its dict has six
    columns (`vertex_counts`, `image_indexes`, `vertices_xy`,
    `vertex_tangents_xy`, `vertex_sides_left_right`, `labels`).
  - The two layouts of the distances: `DistanceNames` in
    [`entries.rs`](../../crates/sfmtool-sfmr-format/src/entries.rs) holds
    what they are called in a file of each version, the directory and the
    count key, and the reader, the verifier and the entry-name checks take
    the names of the file's version, so one path reads, validates and names
    the distances of every version. The top-level count is renamed as
    `metadata.json` is parsed, and `AnnotationSection` in
    [`read.rs`](../../crates/sfmtool-sfmr-format/src/read.rs) gives the
    sections and hashes a file of each version has, in the order they fold
    into `content_xxh128`. `ContentHash` has no field for
    `measurements_xxh128`: the reader and `verify_sfmr` check an older file's
    key, and a value read from the file does not carry it.
- The presence rules between the optional per-point pieces and
  `feature_source`: `write_sfmr`, `read_sfmr` and `verify_sfmr` apply the one
  predicate in [`types.rs`](../../crates/sfmtool-sfmr-format/src/types.rs)
  (`OptionalPresence`), the writer to the columns it is handed and the reader
  and verifier to the `has_*` flags. The writer and reader stop at the first
  broken rule; the verifier lists each one. `read_sfmr_metadata` reads the
  top-level metadata only and checks neither these rules nor
  `world_space_unit`.
- The rule that an entry is absent where its presence rule says so
  ([File Structure](#file-structure)): `read_sfmr` and `verify_sfmr` ask the
  one table of tied entries in
  [`tied_entries.rs`](../../crates/sfmtool-sfmr-format/src/tied_entries.rs),
  except for the entries whose rules carry more than presence, which are
  checked with those rules: the underived normals, the patch surface, and the
  `frames/` and `annotations/` sections, with an older file's
  `measurements/`. A per-image adjustment column named
  for the file's image count is read wherever it is stored, so the rules of
  [Per-image intrinsic adjustments](#per-image-intrinsic-adjustments-optional)
  refuse one that no camera lists; the table refuses one named otherwise.
- The rule that an entry the format defines appears once, under the name the
  metadata gives ([File Structure](#file-structure)): the same module lists
  the name the metadata gives each entry and `read_sfmr` and `verify_sfmr`
  pass it, with the archive's names, to `sfmtool_archive_io::misnamed_entries`,
  leaving out an entry the tied-entry table reports, so that no entry is
  reported twice. Both run this check once the section metadata is read and
  before any data entry is, since each looks an entry up by the name the
  metadata gives and would otherwise report the only entry of a stem under
  another name as the expected entry missing; the verifier reports such a
  file and checks it no further. The tied-entry table runs after the
  sections, so that a section's own rule on its flags is reported first. The
  module reads the six counts a section's own metadata gives
  (`sensor_count`, `frame_count`, `num_histogram_buckets`, the
  distances' `annotation_distance_count` and the edges'
  `annotation_edge_count` and `edge_vertex_count`) from their JSON entries, and
  leaves the normals to the derived-normals check, which names the expected
  `points3d/underived_normals_xyz` entry and refuses a full `normals_xyz`
  column in a file with the patch frame, and the patch surface's three
  entries to its own entry check
  ([Patch surface](#patch-surface-optional-version-18)), which refuses one
  of their stems under any name but the one its keys give, so that no entry
  is reported twice.
- The fill-in of missing normals: `write_sfmr` replaces each `normals_xyz` row
  whose squared length is at most `1e-6` with the unit vector from the point
  toward the mean of its observing camera centres, leaving the row zero when
  the point lies at that mean or is at infinity. A derived normal
  ([Derived normals](#derived-normals)) is set first, so the fill-in
  reaches only points without a patch, or with a degenerate frame. The tolerance treats a
  near-zero row as the zero row, which a conforming file does not hold.

The conversions between the canonical convention and COLMAP's, given in
[Conversions happen at the I/O boundary](#conversions-happen-at-the-io-boundary),
are implemented once, in
[`sfmtool-core/src/geometry/convention.rs`](../../crates/sfmtool-core/src/geometry/convention.rs),
and bound for Python as `sfmtool.geometry`
([bindings](../../crates/sfmtool-py/src/geometry/convention.rs)), with wrappers in
[`sfmtool.colmap.convention`](../../src/sfmtool/colmap/convention.py).

Operations that export to pycolmap/COLMAP and re-import their own output within
one call (bundle adjust, densify, merge PnP, DB-mediated solves) apply only `S`
on the camera frames both ways and leave the world frame untouched, which is
self-consistent; `W` is applied only on *external* import and export, so those
round trips stay stable. World-space geometry that never touches a camera axis
(camera centres `C = −Rᵀ·t`, triangulation, least-squares alignment, kd-trees,
patch `u × v` normals) is invariant under `W` and needs no per-site change.

The viewer accepts a pasted [Point ID](#point-id-portable-3d-point-references)
in `Go ▸ Go to Point…` (Ctrl/Cmd+G) and selects that point, switching to the
reconstruction the hash names when several are loaded
([goto-point.md](../gui/goto-point.md)).

### Files with refused image names

A file that breaks either rule for
[`images/names.json.zst`](#imagesnamesjsonzst) is refused at every version
read, though a released sfmtool could write one:

- **A repeated name**: `sfm from-colmap-bin` of sfmtool 0.4 and 0.4.1, from a
  COLMAP reconstruction whose `images.bin` lists one image twice, by the same
  name or by two paths to one file, and their Python
  `SfmrReconstruction.from_data`, `clone_with_changes` and `write_sfmr`, given
  a repeated name. Take the repeat out of the COLMAP reconstruction, or out of
  the values given, and make the file again.
- **An entry that is not an image name**: `sfm solve` and `sfm
  from-colmap-bin` of sfmtool 0.4, for a photograph whose file name breaks the
  rule, such as one holding a control character, and the same Python functions
  of that release. sfmtool 0.4.1 refuses such a file too. Rename the
  photograph, and in a COLMAP reconstruction the image's name in `images.bin`
  too, and make the file again.

A file that a command or the viewer of those releases made from such a file,
such as an `sfm xform` output or an edited reconstruction, has the same fault
and the same remedy.

### Files with a refused sensor pose

A file whose rig has a sensor pose that is not finite, or a sensor quaternion
that is not of unit length, breaks the constraint of
[`rigs/sensor_quaternions_wxyz`](#rigssensor_quaternions_wxyzs4float64zst) or
[`rigs/sensor_translations_xyz`](#rigssensor_translations_xyzs3float64zst) and
is refused at every version read
([format-versions.md § Refusing a file that breaks a
rule](format-versions.md#refusing-a-file-that-breaks-a-rule)). These commands
of sfmtool 0.4 and 0.4.1 could write one:

- **`sfm from-colmap-bin`**, from a COLMAP reconstruction whose `rigs.bin`
  holds a sensor pose with NaN or an infinite number, or a sensor rotation
  whose squared length is 0, or too small or too large for a double to hold
  accurately. Correct the pose in the COLMAP reconstruction and import it
  again.
- **`sfm solve`**, with a `.camrig` file that holds a sensor pose that is not
  finite
  ([camrig-file-format.md § Files with a refused sensor pose](camrig-file-format.md#files-with-a-refused-sensor-pose)).
  Make the `.camrig` file again as that section says, then solve again.
- **`sfm xform --scale`** and **`sfm xform --scale-by-measurements`** on a
  reconstruction with a rig, with a scale factor that is infinite, or so large
  that a scaled sensor translation becomes infinite. Run `sfm xform` again on
  its input with the scale that was meant.

A file that a command or the viewer of those releases made from such a file
has the same fault and the same remedy.

### Files with a refused camera

A file with a camera that breaks a rule of
[Cameras](#4-cameras-camerasmetadatajsonzst) is refused at every version read
([format-versions.md § Refusing a file that breaks a
rule](format-versions.md#refusing-a-file-that-breaks-a-rule)). These commands
of sfmtool 0.4 and 0.4.1 could write one, with a focal length that is zero or
negative:

- **`sfm solve`**, with a `camera_config.json` or `.camrig` file that holds such
  a focal length for some of the images. Correct the value in
  `camera_config.json`, or make the `.camrig` file again
  ([camrig-file-format.md § Files with a refused
  camera](camrig-file-format.md#files-with-a-refused-camera)), then solve again.
- **`sfm from-colmap-bin`**, from a COLMAP reconstruction whose `cameras.bin`
  holds such a focal length. Correct it in the COLMAP reconstruction and import
  it again.
- **`sfm xform --bundle-adjust`**, **`sfm densify`** and **`sfm solve`**, when
  COLMAP's bundle adjustment, which does not keep a focal length positive, ended
  with such a value. With `sfm solve --incremental` that needs a model of fewer
  than 20 frames, since COLMAP removes the images of such a camera from a larger
  one. It can happen when the adjustment starts far from the right cameras and
  points, and the poses and points of the file are then wrong too. The input of
  `sfm xform` and `sfm densify` is unchanged: use it, or run the command again
  after removing its bad points or images. For `sfm solve`, solve again with
  other images or matches, or with the other mapper.

A file that a command or the viewer of those releases made from such a file
has the same fault and the same remedy.

## Point ID: Portable 3D Point References

A **Point ID** is a compact, copy-pastable string that uniquely identifies a 3D
point across `.sfmr` files and sessions. Raw point indices (e.g., `#12345`) are
meaningless without knowing which reconstruction they came from. A Point ID
bundles a reconstruction fingerprint with the index, making the reference
self-contained.

The intended workflow: a user clicks to select a 3D point in the GUI viewer,
copies its Point ID from the panel header, and pastes it into a file or CLI
command alongside other Point IDs and annotations. For example, a ground-truth
constraints file might list pairs of points with known real-world distances
between them:

```
# Scale constraints for reconstruction alignment
# point_a  point_b  distance_m  description
pt3d_a1b2c3d4_4821  pt3d_a1b2c3d4_9107  0.38   "ruler endpoints"
pt3d_a1b2c3d4_331   pt3d_a1b2c3d4_12040  0.305  "tile edge"
```

Because each ID embeds a reconstruction hash, a tool processing this file can
verify that all points come from the expected reconstruction and report a clear
error if the `.sfmr` file has changed since the constraints were written. The
double-click-selectable format makes it easy to pick out individual IDs when
editing these files in a text editor or terminal.

### Format

```
pt3d_{hash}_{index}
```

| Part | Content | Example |
|------|---------|---------|
| `pt3d` | Literal prefix | `pt3d` |
| `{hash}` | First 8 hex characters of `content_xxh128` | `a1b2c3d4` |
| `{index}` | Decimal point index | `12345` |

**Example**: `pt3d_a1b2c3d4_12345`

**An index out of range names a point the file does not contain.** The index is
a row number in the points arrays, so an index at or past the file's
`point_count` is not a point of that file at all -- it is a reference to
something that lived only in the producer's memory, or in a file the reference
outlived. A reader **detects** that case and reports it, rather than reading
another point: the number is in range for no row, and silently clamping it or
wrapping it would answer a question about one point with the coordinates of
another.

Two ordinary sources of such an ID, both of which a reader meets rather than
produces. An ID minted against a base with more points than the file it was
eventually written as: the base is content that was never a file, and a row past
this file's end is one the write dropped. And an ID whose `{hash}` names not a
reconstruction but the set of points a single edit created, numbered from zero,
in which case the index is a position in that numbering and no `content_xxh128`
anywhere carries the hash. The file records nothing that maps either kind onto
its own rows, so a reader of the file cannot resolve them, and an index past
`point_count` is reported as out of range.

### Why `content_xxh128`

The `content_xxh128` is the reconstruction's identity hash, computed from the
section hashes that describe the reconstruction (listed under
[Content Hash](#2-content-hash-content_hashjsonzst)). It leaves
out the `derived/` section, as described under
[Derived data is verified but not identifying](#derived-data-is-verified-but-not-identifying).
It identifies the reconstruction a file holds: two saves of one unchanged
value write the same `content_xxh128`.

Each SfM solve, filter, or transform produces a new reconstruction with its own
content hash. A Point ID therefore identifies both the reconstruction and the
point within it, and any file holding that reconstruction resolves it.

### Hash Prefix Length

8 hex characters = 32 bits of hash entropy. Among a user's collection of
`.sfmr` files (realistically <1000), the birthday-problem collision probability
is approximately `n^2 / (2 * 2^32)` ≈ 1 in 10 million for n=1000. This keeps
the ID compact while being practically unique.

If programmatic disambiguation is needed, the full 32-character
`content_xxh128` is available in `content_hash.json.zst` for exact matching.

### Double-Click Selectability

The ID uses only characters in the `[a-zA-Z0-9_]` word-character class.
Terminals (Windows Terminal, iTerm2, gnome-terminal), web browsers, and most
text editors treat this class as a single "word" for double-click selection. The
entire ID is selected with one double-click in any common environment.

### Resolving a Point ID to a `.sfmr` File

Given a Point ID and a workspace directory, a program can locate the source
`.sfmr` file by matching the hash prefix against `content_xxh128` values in
available `.sfmr` files. Reading the hash requires only decompressing
`content_hash.json.zst` — a small JSON entry near the start of the ZIP archive
— not the full reconstruction data.

**Search strategy** to find `.sfmr` whose content hash has matching prefix:

1. **`sfmr/` subdirectory** — The conventional location for reconstruction
   files within a workspace. Scan all `.sfmr` files in this directory first.
   This covers the common case with minimal I/O.

2. **Workspace root** — Check any `.sfmr` files directly in the workspace
   directory. Some workflows place reconstructions alongside images.

3. **Breadth-first directory traversal** — Walk the remaining workspace tree
   breadth-first, skipping hidden directories and common non-project directories.

## World-Space Unit

The top-level `metadata.json.zst` may include an optional `world_space_unit` field that declares
the physical unit of 3D coordinates (point positions and camera translations) in the reconstruction.

```json
{
  "operation": "transform",
  "tool": "sfmtool",
  ...
  "world_space_unit": "mm"
}
```

**Field definition:**

| Field | Required | Type | Description |
|-------|----------|------|-------------|
| `world_space_unit` | No | string | Physical unit of 3D world-space coordinates. One of: `"mm"`, `"cm"`, `"m"`, `"in"`, `"ft"`. |

These five strings are the only values the field takes. A writer refuses any
other value, and a reader and a verifier refuse a file that carries one.

When absent, the reconstruction is in arbitrary (unscaled) units — the default state after an SfM
solve.

The length of one unit in metres (the authoritative unit table shared by
`world_space_unit` and `annotations/distance/units`):

| `world_space_unit` | Metres |
|--------------------|--------|
| `"mm"` | 0.001 |
| `"cm"` | 0.01 |
| `"m"` | 1 |
| `"in"` | 0.0254 |
| `"ft"` | 0.3048 |

**Semantics:**

- All 3D point positions (`points3d/positions_xyzw`) are in this unit. The unit
  applies to a finite point's Euclidean position `(x/w, y/w, z/w)`; a `w = 0`
  point is a direction and is unitless.
- All camera translations (`images/translations_xyz`) are in this unit.
- Camera intrinsics (focal length, principal point) remain in pixel units and are unaffected.
- Rotations (quaternions) are dimensionless and are unaffected.

**Propagation:** When a reconstruction with `world_space_unit` set is transformed by operations
that preserve scale (rotation, translation, filtering, bundle adjustment), the output should
preserve `world_space_unit`. Operations that change scale should clear the field unless the
caller explicitly sets it. A transform that scales the reconstruction to match known measurements
both scales it and sets the field.

**Display:** The GUI and CLI inspection tools can use this field to display coordinates with
appropriate units (e.g., "xyz: (1234.0, -567.0, 2891.0) mm" instead of bare numbers).

## Version History

One line per version, newest first. sfmtool 0.4.1 is the last release that
reads versions 1 to 15; this build reads versions 16 to 23
([Format versions](#format-versions)).

- **Version 23**: the current version. Adds
  `points3d/patch_parent_point_indexes`, required with the patch frame and
  absent without it: per point, the index of the point whose patch is the
  parent of its patch, or `0xFFFFFFFF`. A file of version 16 to 22 with the
  frame reads with every patch top-level.
- **Version 22**: Stores the distances as a kind of
  annotation, beside the edges: the six entries of `measurements/distance/`
  move to `annotations/distance/`, unchanged but for the count key in their
  `metadata.json`; `distance_measurement_count` becomes
  `annotation_distance_count` there and at the top level; and
  `annotations_xxh128` covers both kinds, `measurements_xxh128` being gone. A
  file of version 17 to 21 reads with the same distances.
- **Version 21**: Adds `colour_test` to the colour
  model's `calibration` object: the noise floors, the bar and the minimum
  region of the colour test the calibration read from the reconstruction,
  the null they were read from, and the settings, or `null` where it read
  none; `held_out_view_spread_common_stops` and
  `held_out_view_spread_chromatic_stops`, the spread of one view's own error,
  or `null` for each; and `held_out_record_variance_ratio_common` and
  `held_out_record_variance_ratio_chromatic`, the part of the
  held-out leftover that the errors of the image records are, or `null` for each.
  Adds each point's view-direction term, two entries in the `colour_model/`
  section of every file: three coefficients in stops along the patch
  frame's axes (`point_view_direction_coefficients`) and a status
  (`point_view_direction_status`, `not_fitted` or `fitted`), with its legend
  `point_view_direction_status_names`; the figures they were fitted under,
  `calibration.view_direction_term`, or `null`; and the
  `view_direction_term` option of `colour_test`. `colour_model_xxh128` is
  over thirteen entries. A version 20 file reads with every point
  `not_fitted` and the six keys of `calibration` `null`. The camera model
  `EQUIDISTANT_FISHEYE` is named `SIMPLE_FISHEYE`, with the same parameters and
  the same projection; an older file's camera of the old name reads under the
  new one. An `EQUIRECTANGULAR` camera has no parameters and is always the full
  panorama of its image size; an older file's reads so when its four values
  describe that, and is refused when they describe part of the sphere. Adds the
  camera model `FISHEYE`. Adds the optional `annotations/` section, one
  subdirectory per kind of annotation, with one kind, edges
  drawn in the photographs, under `annotations/edge/` (`image_indexes`,
  `labels.json`, `metadata.json`, `vertex_counts`,
  `vertex_sides_left_right`, `vertex_tangents_xy`, `vertices_xy`), top-level
  optional `annotation_edge_count`, and optional `annotations_xxh128` folded
  into `content_xxh128` after `measurements_xxh128`.
- **Version 20**: Adds each camera's response to the
  colour model, three entries in the `colour_model/` section of every file:
  per camera a response coefficient (`camera_response_q2`), the covered
  level above which the curve is held (`camera_response_covered_levels`)
  and a status (`camera_response_status`, `not_calibrated` or
  `calibrated`), with its legend `camera_response_status_names`; the
  response in the `model` text, in `apply` and as a fourth stage; and the
  calibration's held-out leftover in stored levels,
  `held_out_leftover_levels_rgb`, or `null`. `colour_model_xxh128` is over
  eleven entries. A version 19 file reads with the identity response on every
  camera and that leftover `null`.
- **Version 19**: Adds the `colour_model/` section,
  in every file: per image an exposure offset, three channel offsets
  summing to zero, a status (`not_calibrated` or `calibrated`) and the
  standard errors of the exposure offset and of the channel offsets, per camera three vignetting coefficients
  per channel and a covered radius past which the curve is held, all in
  stops, and a metadata object that states the model, the record of the
  last joint calibration (its connected sets, counts, held-out leftover and
  options) and four `applied_to` flags, each `false`. Its hash,
  `colour_model_xxh128`, is part of `content_xxh128`. A file with no fitted
  model holds the identity model, which is what an older file reads as.
- **Version 18**: adds the optional patch surface,
  `points3d/patch_height_codes_y_x` (per-texel height codes on the curve
  `h = code · (32 + |code|) / 20193`, `−128` excluded),
  `points3d/patch_surface_status` (per point, `0` unmeasured or `1`
  measured) and `tracks/patch_visibility_y_x_bits` (per-observation,
  per-texel visibility bits), present together, flagged by
  `has_patch_surface` with `patch_surface_resolution`, the status legend
  `patch_surface_status_names` and the `patch_height_coding` object in
  `points3d/metadata.json`, and the `patch_visibility_coding` object in
  `tracks/metadata.json`. In a file with the patch surface a measured point's
  patch bitmap is the colour of its surface as its reference observation
  shows it, with alpha `0` at its excluded texels and at the texels the
  reference does not see, and its observations' readings are read on their
  renders through its surface, over the included texels each one sees,
  its scores weighting each of those samples equally rather than by the
  score window.
- **Version 17**: adds the optional `measurements/`
  section, one subdirectory per kind of measurement, with its one kind,
  physical distance measurements between pairs of points observed in images,
  under `measurements/distance/` (`distances`, `endpoints_xy`,
  `image_indexes`, `labels.json`, `metadata.json` with `unit_names` legend,
  `units`), top-level optional `distance_measurement_count`, and optional
  `measurements_xxh128` folded into `content_xxh128` after `tracks_xxh128`.
  A distance measurement's stated distance (`NaN`) and each endpoint
  (`0xFFFFFFFF` with `NaN` coordinates) may be absent, and its
  [label](#labels) is required. A `sift_files` file must carry `tracks/keypoints_xy`, optional in
  it before.
- **Version 16**: the sharpness and five of the
  observation-reading columns are stored as `float16`, and the two bitmap
  scores as their ZNCC deficits `1 − z` in `float16` under names ending
  `_zncc_deficit`. In a file with both normals and the patch frame, the
  normal of a finite point whose frame gives one is derived from the frame,
  and only the other finite points' normals are stored, in
  `points3d/underived_normals_xyz`.
- **Version 15**: each image's sharpness and gradient structure tensor, the
  required `images/sharpness` (then `float32`) and
  `images/gradient_structure_tensors_xx_yy_xy` columns, and the required
  `image_to_gray` key of `images/metadata.json`.
- **Version 14**: the optional per-image radial B-spline correction and
  rolling-shutter rates, the `images/radial_bspline_adjustments` and
  `images/rolling_shutter_rates_xyz` columns and their names in
  `per_image_adjustments`, and the cameras' `rolling_shutter_scanlines` key.
- **Version 13**: optional per-image intrinsic adjustments, the
  `images/focal_adjustments` and `images/principal_point_adjustments_xy`
  columns and the cameras' `per_image_adjustments` key. While version 12 was
  current, `points3d/reprojection_errors` changed from the mean of the
  observation errors to their RMS and `tracks/observation_confidence` from a
  leave-one-out ZNCC to the blur-matched ZNCC, with no change of layout.
- **Version 12**: `tracks/reference_observations`, required with the patch
  frame; stored patch bitmaps become the reference observation's render
  rather than a fused mean; and the optional per-observation readings (then
  `float32`, the scores under the names `tracks/plain_bitmap_zncc` and
  `tracks/blur_matched_bitmap_zncc`).
- **Version 11**: `images/thumbnails_y_x_rgb` becomes optional, flagged by
  the `has_thumbnails` key of `images/metadata.json`.
- **Version 10**: the depth statistics move from `images/` into a `derived/`
  section, hashed into `derived_xxh128` and left out of `content_xxh128`.
- **Version 9**: an optional top-level `lineage` key, since retired with no
  version change ([The retired `lineage` key](#the-retired-lineage-key)).
- **Version 8**: the write timestamp moves from `metadata.json` into
  `written.json`, outside every section hash.
- **Version 7**: the optional per-point constraint triple
  `points3d/point_constraints`, `points3d/constraint_distances` and
  `points3d/constraint_reference_images`, with the `point_constraint_names`
  legend.
- **Version 6**: the optional per-observation
  `tracks/observation_confidence` column.
- **Version 5**: the canonical coordinate convention becomes normative
  (earlier versions stored COLMAP-convention poses and world data), and the
  optional per-point `points3d/normal_confidence` column is added.
- **Version 4**: the top-level `feature_source` key and the `embedded_patches`
  observation mode, with `tracks/keypoints_xy` and `images/image_file_hashes`.
- **Version 3**: the normals array renamed from `estimated_normals_xyz` to
  `normals_xyz` and made optional, and the optional per-point patch frame.
- **Version 2**: the homogeneous point model, with points at infinity:
  `points3d/positions_xyzw` in place of `positions_xyz`,
  `tracks/point_indexes` in place of `points3d_indexes`, and the
  `infinity_point_count` metadata key.
- **Version 1**: the first version.
