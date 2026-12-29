# Saving and loading one patch

A reconstruction can hold patches worth keeping on their own: a point on a
curved surface, one at a depth edge, one whose visibility bits are wrong. A
**patch file** keeps one of them, the point, its patch frame, its patch
surface and bitmap, and for each photograph that sees it the keypoint, the
camera centre, the visibility bits and the pixel each texel lands on, in a
small `.sfmr-patch.json` file
([formats/sfmr-patch-file-format.md](../../formats/sfmr-patch-file-format.md)),
without the rest of the reconstruction. Saving writes that file from a point
of a version or from a track on the bench. Loading reads it as an editable
track, matching the photographs by name, and reports how well the two agree
about where the cameras are, without refusing when they disagree. A caller
that wants the file's patch as a point composes the load with the ordinary
bench `commit`.

The semantic conversion lives in the bench because the patch is a track-stage
value. The format is implemented in
[`sfmtool-sfmr-patch-format`](../../../crates/sfmtool-sfmr-patch-format/), and
its I/O is in `sfmtool.fileio` as `read_sfmr_patch`,
`read_sfmr_patch_metadata`, `write_sfmr_patch` and `verify_sfmr_patch`.
`SfmrReconstruction` has no patch-file methods: a patch file is the serialized
form of one patch/track, not a reconstruction-level transaction.

## Rust API

The functions are in
[patch_file.rs](../../../crates/sfmtool-core/src/bench/patch_file.rs), and the
track's provenance is [`TrackSource`](editable-track.md)
in [track.rs](../../../crates/sfmtool-core/src/bench/track.rs). `save_patch`,
`save_point_patch`, `load_patch` and `load_patch_on_bench` are bound in
`sfmtool.bench`
([patch_file.rs](../../../crates/sfmtool-py/src/bench/patch_file.rs));
`patch_file_data` and `track_from_patch` are not bound.

```rust
pub struct LoadPatchOptions {
    pub label: Option<String>,          // for load_patch_on_bench
    pub origin_version: Option<u64>,    // None: no origin
}

pub struct SavePatchReport {
    pub point_index: u64,               // source.point_index written
    pub content_xxh128: Option<String>, // source.content_xxh128 written
}

/// The file's contents for a track, read against a version.
pub fn patch_file_data(
    edited: &EditedReconstruction,
    track: &EditableTrack,
) -> Result<SfmrPatchData, PatchFileError>;

/// Write a track's patch, without committing the track.
pub fn save_patch(
    edited: &EditedReconstruction,
    track: &EditableTrack,
    path: &Path,
) -> Result<SavePatchReport, PatchFileError>;

/// Write a point of a version as a patch file.
pub fn save_point_patch(
    edited: &EditedReconstruction,
    point: u32,
    path: &Path,
) -> Result<SavePatchReport, PatchFileError>;

/// Read a patch file as an editable track and a match report.
pub fn load_patch(
    edited: &EditedReconstruction,
    path: &Path,
    options: &LoadPatchOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, LoadPatchReport), PatchFileError>;

/// The same conversion for data already read.
pub fn track_from_patch(
    edited: &EditedReconstruction,
    data: &SfmrPatchData,
    options: &LoadPatchOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, LoadPatchReport), PatchFileError>;

/// Load a patch file and put its track on a bench.
pub fn load_patch_on_bench(
    bench: &Bench,
    edited: &EditedReconstruction,
    path: &Path,
    options: &LoadPatchOptions,
    progress: &Progress<'_>,
) -> Result<(Bench, EditableTrack, LoadPatchReport), PatchFileError>;
```

`patch_file_data` builds the file's contents from a track and the version's
context, so a caller can inspect or change them before writing; `save_patch`
writes them and works for a track that is only on the bench. `save_point_patch`
is the point form: it reads the point with `track_of_point` and writes that
track, so saving an existing point goes through the same representation. A
point the version has not edited is read from the version's base and the file
names the base's content hash and the point's index in it; a point an edit
added or rewrote is read from the version materialised, the file's index is
the one a save of the version gives it, and the file names no content hash.
The reference observation is the one a save of that value writes, with a
display-only pick written as no reference (the reconstruction's `-1`).

Loading returns an `EditableTrack` and the `LoadPatchReport` and adds nothing
to the version. Where the file's patch surface is kept, the track also
carries the file's per-observation visibility bits as
`TrackPayload::patch_file_rows` ([Implementation notes](#implementation-notes)
says why, and when a save or a commit writes them). The track's observations
are the file's observations whose image the target holds, each `in` and
pinned, and the report says which images were left off, what became of the
surface, bitmap and frame, and how far the cameras and projections disagree. Its `point_index` is `None`, since a load
adds no point; a caller that commits reads the new index from the commit's
report. `load_patch_on_bench` puts that track on a bench under `label` or
`patch_<source point index>`; `Bench::put` is the same operation for a caller
that already has the track.

A loaded track's `source` is the file's `source`: its content hash, point
index and world-space unit, kept as provenance for saving it again. Its
`origin` is `None` unless `LoadPatchOptions::origin_version` names the version the file
came from. The source point index is not an origin: a commit of the default
load appends a point rather than replacing whatever point the target happens
to hold at that index. A caller that can identify the version can set
`origin_version`, or set an origin itself with `EditableTrack::with_origin`,
and then the commit replaces that point.

`PatchFileError` says why a save or load was refused: `NoSuchPoint`,
`NoPatch` (a point has no patch frame, a zero `u` or a frame with no normal),
`NoTrackPatch` (the track has none), `NoPosition`, `NoKeypoints`, `NoKeypoint`
(an `in` observation carries none), `ImageOutOfRange`, `UnposedImage` (an
observation of an image with no pose, which has no camera centre),
`SiftFilesTarget`, `TooFewObservations`, `SourcePointIndex`, `Label`, and
`Format` (the file cannot be read or written or breaks a rule of the format).
An error of reading or writing the file names it and no other refusal does;
`PatchFileError::names_file` says which an error is, so that a caller that
names the file itself, as the viewer does, names it once.
The binding raises `IndexError` for `NoSuchPoint`, the format bindings'
exception for `Format`, and `ValueError` for the rest.

## Saving

The file's grids share the resolution `R` of the context's patch surface
where it holds one, else that of its saved bitmaps, else the default bitmap
resolution. Each observation's texel pixels are the warp map of the patch
slid onto that observation's keypoint, the square its tile is cut through
(`OrientedPatch::seen_at_keypoint`), through the patch's height field where
the track is measured (`WarpMap::from_patch_surface`), and through the flat
square where it is unmeasured or the context holds no surface. Through the
flat square, a fisheye or equirectangular camera's map at 16 texels a side or
more is interpolated on a coarse grid, within `0.02` px of the exact
projection, as the tile render's is; through a measured surface every texel is
projected exactly. The file therefore holds the pixels a render of that
observation's tile samples, and someone with the photograph draws the same
tile from it. The bitmap is written only where the context holds saved
bitmaps and the track's bitmap stores a patch: a bitmap rendered for display,
and an all-zero row, are not. The reference observation is the track's
reference mapped into the `in` observations, or none where the track has no
reference, its reference is `out`, or the context holds no reference column.
A reference only the display render picked is written as none until the
track's reference moves to another row, as a save of the reconstruction
writes a display-only pick as `-1`. Saving writes the track's
`normal_confidence` where the context holds the column, and `null` otherwise.

The observations are the track's `in` observations in track order, so saving
a bench track writes the track a commit would write, without committing it.
The RMS error the file stores is measured when it is written, over those
observations through whose camera the point projects, rather than copied from
the point's stored error, which an edit may have left stale; loading compares
against it. The source is the track's `TrackSource` where it has one, and
otherwise a value read from no file at the origin's point index, or `0` with
no origin; the world-space unit is the source's, or the context's where the
track has no source.

## Loading

Each of the file's observations whose `image_name` the target holds becomes an
observation of that image at the file's keypoint; the others are left off and
named. A load left with fewer than two observations is refused, since a point
needs two. A target that identifies its observations by `.sift` features is
refused: a file's observation names a pixel, and the target would need a
feature for it.

The track takes the file's position, colour and patch frame, its observations
`in` and pinned, and its source. Its normal is the frame's for a finite point
where the target holds normals, and zero otherwise, as it is for a point at
infinity and for a target with no normals column. The RMS error a commit
writes is measured against the target's cameras.
Where the target holds normal confidences, the track takes the file's, and
`0`, no support from the data, where the file states none or the point is at
infinity, whose normal is zero. The columns the file says nothing about take
their "nothing measured" value on a commit: a free constraint, observation
confidences of zero, and no observation readings.

**The patch surface.** Where the target holds patch surfaces at the file's
resolution, the track carries the file's height field, status and visibility
bits, and the file's per-observation rows as `PatchFileRows`
([Implementation notes](#implementation-notes)). Where the target holds
surfaces at another resolution, or the file holds no surface, the track
carries an unmeasured surface at the target's resolution: resampling a height field onto another
grid would state a measurement nobody made at that grid. Where the target
holds no patch surfaces, the track carries none, and the target is not
converted into patch surfaces: that is a change to every point, which
loading one point does not ask for. Each of these is reported as `kept`,
`unmeasured` or `not_held`, with a warning where a measured surface was left
off.

**The bitmap.** Where the target holds bitmaps at the file's resolution, the
track carries the file's; where it holds them at another, or the file has
none, the track carries an all-zero row, which stores no patch; and where it
holds none, the track carries none: `kept`, `blank` or `not_held`, with a
warning where the file's bitmap was left off. The reference observation is the
file's, renumbered past the observations left off, or none where it was left
off or the target holds no reference-observations column. The track's colour
is the file's even where the bitmap's centre differs, since a patch file
states it.

**The patch frame.** A target without patch frames gets a track without a
patch frame, and a warning.

The load itself changes nothing else. A caller that wants the file's patch
as a point of the target composes the load with `commit`; the commit writes
the track as an appended point, or replaces the origin's point where the
caller established one.

## How well the file matches

Loading never refuses because the file's world coordinates are not the
target's, which is what happens whenever the target is a later solve of the
same photographs, a transformed copy, or a scaled one. It measures and
reports instead. The report holds:

- per loaded observation, the distance between the file's camera centre and
  the target's (`None` where the target's image has no pose), and the largest
  of them;
- per loaded observation, the pixel distance between the file's keypoint and
  where the file's patch centre projects through the target's camera (`None`
  where the image has no pose, or the patch centre is behind the camera or
  outside its lens model's domain), with their median and maximum;
- the image names the target lacks.

Each warning is told to `progress` and listed in the report's `warnings`; the
Python binding raises each as a `UserWarning`. Loading warns where:

- some of the file's images are not in the target, naming them;
- the largest camera-centre distance passes its tolerance;
- some of the target's images that see the patch have no pose, naming them,
  since nothing was measured in them;
- the median or the largest pixel distance passes its tolerance;
- the patch centre does not project into some posed images that see it;
- the target holds no patch frames, so the track has no patch frame;
- the file's patch surface is measured and the track does not carry it
  ([Loading](#loading));
- the file holds a bitmap and the track does not carry it.

The tolerances are derived as follows.

**Camera centres.** A camera centre moved by `δ` at a distance `d` from the
point moves the point's projection by at most `f·δ/d` pixels, `f` the focal
length in pixels. The tolerance is `10⁻⁴` of the median distance from the
file's camera centres to its patch centre (`CAMERA_CENTER_TOLERANCE_SHARE`),
so a camera of focal length up to 5000 px moves the projection by at most
half a pixel, below the reprojection tolerance's floor. A point at infinity
has no camera-centre tolerance (`None`): no camera centre moves where a
direction projects, and the reprojection measure covers the cameras'
rotations.

**Reprojection.** The file stores the RMS error `ρ` of its `N` observations in
the source. In a target that agrees with the source, the errors are the
source's. An error is at most `√N·ρ`, since its square is at most the sum
of the `N` squares; the maximum's tolerance is twice that, `2√N·ρ`. For the
median, at least half of the `K` errors loaded are at least their median `m`,
so `(K/2)·m² ≤ N·ρ²` and `m ≤ √(2N/K)·ρ`: `√2·ρ` with every observation
loaded, and at most `2ρ` while at least half of them are. The median's
tolerance is that `2ρ`. Both have a floor of one pixel
(`MIN_REPROJECTION_TOLERANCE_PX`) so that a point whose stored error is near
zero does not warn on rounding. A target that lacks more than half of the
file's images can pass the median's tolerance while agreeing with the source;
the missing images are warned about in any case.

## In SfM Explorer

Track View's *Save Patch...* writes the object it shows through these
functions: the viewed point through `save_point_patch` in Viewed mode, and the
focused bench track through `save_patch` in Edited mode, without committing it
([`../../gui/track-view.md`](../../gui/track-view.md) § "The toolbar"). The
two point menu entries and the File menu keep the point path. Track View's
*Load Patch...* calls `load_patch_on_bench` against the selected
reconstruction's current version with default options, pushes the returned
bench as one bench version and focuses the new track; the document half is
untouched, and a later *Commit* appends a point. The load's warnings are kept
in the Action Log row's detail. The viewer side is
[`../../gui/saving.md`](../../gui/saving.md) § "Save Patch" and § "Load Patch".

## Implementation notes

The track is built against an `EditedReconstruction`'s base. A commit
validates the record it builds from that track as it validates every record:
its columns are exactly the base's, its observations name the base's images,
and its stated surface rows keep the format's rules for its frame. So a file
the format accepts cannot leave the target holding a point its own writer
would refuse.

A track read from a patch file carries `color_is_explicit`, so a commit writes
the file's colour rather than reading the bitmap's centre, which may be a
fused mean or transparent. Its observation `reprojection_error` fields are
the measured target errors, so a commit writes the RMS measured against the
target's cameras.

A patch file stores visibility bits per observation, while the bench's
`TrackPatchSurface` is per image, and a point that observes one image twice
can have different bits in each row. So a track can carry
`TrackPayload::patch_file_rows`, a `PatchFileRows`: per track observation its
packed row, or none, and the patch frame the rows are stated against. A save
writes those rows directly. A track loaded with the file's surface kept
carries them with `apply_on_commit` set, so a commit of it writes the rows
back per observation. A track read from a point that has visibility bits
carries its rows for a save, with `apply_on_commit` clear, so a bench commit
of it writes visibility per image.

The track's `source` is kept separate from its `origin`, so provenance
survives a save while the commit's append-versus-replace choice stays the
caller's.

The texel pixels are rounded to a hundredth of a pixel only when written, so
`patch_file_data` holds the warp map's own values.
