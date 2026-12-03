# Saving and loading one point's patch

A reconstruction can hold patches worth keeping on their own: a point on a
curved surface, one at a depth edge, one whose visibility bits are wrong. A
**patch file** keeps one of them, the point, its patch frame, its patch
surface and bitmap, and for each photograph that sees it the keypoint, the
camera centre, the visibility bits and the pixel each texel lands on, in a
small `.sfmr-patch.json` file
([formats/sfmr-patch-file-format.md](../../formats/sfmr-patch-file-format.md)),
without the rest of the reconstruction. Saving writes that file from a point
of a reconstruction. Loading adds the file's patch to a reconstruction of the
same photographs as a new point, matching the photographs by name, and reports
how well the two agree about where the cameras are, without refusing when they
disagree.

## Rust API

The functions are in
[patch_file.rs](../../../crates/sfmtool-core/src/reconstruction/patch_file.rs),
bound as `SfmrReconstruction.save_patch` and `SfmrReconstruction.load_patch`
([patch_file.rs](../../../crates/sfmtool-py/src/reconstruction/patch_file.rs)).
The format's reader, writer and rules are in the
[`sfmtool-sfmr-patch-format`](../../../crates/sfmtool-sfmr-patch-format/) crate.

```rust
impl SfmrReconstruction {
    pub fn patch_file_data(&self, point: usize) -> Result<SfmrPatchData, PatchFileError>;
    pub fn save_patch(&self, point: usize, path: &Path) -> Result<(), PatchFileError>;
    pub fn load_patch(&self, path: &Path, progress: &Progress<'_>)
        -> Result<(SfmrReconstruction, LoadPatchReport), PatchFileError>;
    pub fn with_patch(&self, data: &SfmrPatchData, progress: &Progress<'_>)
        -> Result<(SfmrReconstruction, LoadPatchReport), PatchFileError>;
}

pub fn patch_point_record(
    target: &EditedReconstruction,
    data: &SfmrPatchData,
    progress: &Progress<'_>,
) -> Result<(PointRecord, LoadPatchReport), PatchFileError>;
```

Saving is split into building the file's contents
(`patch_file_data`) and writing them, so a caller can inspect or change a
patch before it is written. Loading is built on `patch_point_record`, which
makes the record a point edit adds
([edited-reconstruction.md](edited-reconstruction.md)) and the report, and adds
nothing: a caller holding an `EditedReconstruction`, such as the viewer, adds
the record itself and keeps its own version history; `with_patch` adds it to a
plain value and materialises the result. Mismatches are warnings rather than
errors, so they go to the `Progress` as warnings and into the report's
`warnings`, which the binding raises as Python `UserWarning`s.

```rust
use std::path::Path;
use sfmtool_core::progress::Progress;
use sfmtool_core::SfmrReconstruction;

fn keep(recon: &SfmrReconstruction, other: &SfmrReconstruction) {
    recon.save_patch(50, Path::new("bull-50.sfmr-patch.json")).unwrap();
    let (with_it, report) = other
        .load_patch(Path::new("bull-50.sfmr-patch.json"), &Progress::none())
        .unwrap();
    println!(
        "point {:?}: {} images missing, median {:?} px from the keypoints",
        report.point_index,
        report.missing_image_names.len(),
        report.median_reprojection_error_px,
    );
    drop(with_it);
}
```

`PatchFileError` says why a save or load was refused: `NoSuchPoint`,
`NoPatch` (no patch frame, a zero `u` or a frame with no normal),
`NoKeypoints`, `UnposedImage` (an observation of an image with no pose, which
has no camera centre), `SiftFilesTarget`, `TooFewObservations`, `Format` (the
file cannot be read or written or breaks a rule of the format) and `Edit`. The
binding raises `IndexError` for `NoSuchPoint`, the format bindings' exception
for `Format`, and `ValueError` for the rest.

## Saving

The file's grids share the resolution `R` of the reconstruction's patch
surface where it holds one, else that of its saved bitmaps, else the default
bitmap resolution. Each observation's texel pixels are the warp map of the
patch slid onto that observation's keypoint, the square its tile is cut
through (`OrientedPatch::seen_at_keypoint`), through the patch's height field
where the point is measured (`WarpMap::from_patch_surface`), and through the
flat square where it is unmeasured or the reconstruction holds no surface.
Through the flat square, a fisheye or equirectangular camera's map at 16
texels a side or more is interpolated on a coarse grid, within `0.02` px of
the exact projection, as the tile render's is; through a measured surface
every texel is projected exactly. The
file therefore holds the pixels a render of that observation's tile samples,
and someone with the photograph draws the same tile from it. The bitmap is
written only where it is saved with the reconstruction and stores a patch:
a bitmap rendered for display, and an all-zero row, are not. The reference
observation is the one a save of the reconstruction would write.

The RMS error the file stores is measured when it is written, over the
observations through whose camera the point projects, rather than copied
from the point's stored error, which an edit may have left stale; loading
compares against it.

## Loading

Each of the file's observations whose `image_name` the target holds becomes an
observation of that image at the file's keypoint; the others are left off and
named. A load left with fewer than two observations is refused, since a point
needs two. A target that identifies its observations by `.sift` features is
refused: a file's observation names a pixel, and the target would need a
feature for it.

The point takes the file's position, colour and patch frame. Its normal is the
frame's for a finite point where the target holds normals, and zero
otherwise, as a point at infinity's normal is. Its RMS error is measured
against the target's cameras. Where the target holds normal confidences, the
point takes the file's, and `0`, no support from the data, where the file
states none or the point is at infinity, whose normal is zero. The columns
the file says nothing about take their "nothing measured" value: a free
constraint, observation confidences of zero, and no observation readings.
Saving writes the point's normal confidence where the reconstruction holds
the column, and `null` otherwise.

**The patch surface.** Where the target holds patch surfaces at the file's
resolution, the point keeps the file's height field, status and visibility
bits. Where it holds them at another resolution, or the file holds no
surface, the point is unmeasured: resampling a height field onto another grid
would state a measurement nobody made at that grid. Where the target holds no
patch surfaces, the point gets none, and the target is not converted into
patch surfaces: that is a change to every point, which loading one point does
not ask for. Each of these is reported as `kept`, `unmeasured` or `not_held`,
with a warning where a measured surface was left off.

**The bitmap.** Where the target holds bitmaps at the file's resolution, the
point keeps the file's; where it holds them at another, or the file has none,
the point's row is all zero, which stores no patch; and where it holds none,
the point gets none: `kept`, `blank` or `not_held`. The reference observation
is the file's, renumbered past the observations left off, or none where it was
left off.

**The patch frame.** A target without patch frames gets the point without its
patch, and a warning.

Every other point, track and column of the target is kept as it is: the point
is added through the point-edit overlay and the overlay materialised, which
appends the new point after the target's last.

## How well the file matches

Loading never refuses because the file's world coordinates are not the
target's, which is what happens whenever the target is a later solve of the
same photographs, a transformed copy, or a scaled one. It measures and
reports instead:

- per loaded observation, the distance between the file's camera centre and
  the target's (`None` where the target's image has no pose), and the largest
  of them;
- per loaded observation, the pixel distance between the file's keypoint and
  where the file's patch centre projects through the target's camera, with
  their median and maximum;
- the image names the target lacks.

It warns where a measure passes its tolerance, derived as follows.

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

## Implementation notes

The record is built against an `EditedReconstruction`'s base, and the point
edit validates it as it validates every record: its columns are exactly the
base's, its observations name the base's images, and its stated surface rows
keep the format's rules for its frame. So a file the format accepts cannot
leave the target holding a point its own writer would refuse.

The texel pixels are rounded to a hundredth of a pixel only when written, so
`patch_file_data` holds the warp map's own values.
