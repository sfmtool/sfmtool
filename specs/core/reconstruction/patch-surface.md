# The Patch Surface of a Reconstruction

A reconstruction can hold, beside each point's patch, a **patch surface**: for
every point a height field over the texels of its patch square, and for every
observation the visibility bits that say which of those texels its photograph
shows. The `.sfmr` format defines the data
([formats/sfmr-file-format.md § Patch surface](../../formats/sfmr-file-format.md#patch-surface-optional-version-18)).
This spec says how the in-memory reconstruction holds it, how Rust and Python
read and replace it, and the one rule every edit follows so that the surface a
reconstruction holds always describes the patches it holds: a patch keeps its
rows where the edit leaves its patch frame as it was, or moves every frame by
one similarity of positive scale, and is reset to the default surface
otherwise.

## Interface

**The columns.** [`PointSet::patch_surface`](../../../crates/sfmtool-core/src/reconstruction/data/point_set.rs)
is an `Option<Arc<PatchSurfaceColumns>>`, the format crate's own value: the
resolution `R`, the `(N, R, R)` `int8` height codes and the `(M, ⌈R² / 8⌉)`
`uint8` packed visibility bits, parallel to `points` and `tracks`. It is held
as stored, with no decoded heights, because the codes are the smallest form of
the data and every consumer so far moves rows rather than reading heights; the
`Arc` lets two values that agree on the surface share one copy, as the patch
bitmaps do. `PointSet::patch_surface()` reads it.
`SfmrReconstruction::from_sfmr_data` loads it from
`SfmrData::patch_surface`, checked against the format's rules, and
`to_sfmr_data` writes it, so a load and a save keep its content and its
content hash. `to_minimal` keeps it, as the format's minimal-file rule says.

The value it holds is always within the format's rules for the columns beside
it, so a save never fails because of it:

- present only with the patch frame, and absent where the value was built
  without one;
- at the resolution of the bitmaps a save writes, where there are any
  (`PointSet::saved_patch_bitmap_resolution`, which leaves out bitmaps
  rendered for display);
- every rule of `sfmtool_sfmr_format::validate_patch_surface`, which
  `PointSet::validate_patch_surface` runs against the value's own columns.
  `PointSet::validate_patch_columns` and `validate_observation_columns` check
  the row counts, as they check every other column's.

**The rule**, in
[`patch_surface.rs`](../../../crates/sfmtool-core/src/reconstruction/data/patch_surface.rs):

```rust
pub struct StoredPatchFrame { pub position: [f64; 3], pub w: f64, pub u: [f32; 3], pub v: [f32; 3] }
pub enum PatchFrameEdit { Compared, PositiveSimilarity }
pub enum PatchSurfaceCarry { Keep, Reset }

pub fn carry_patch_surface_rows(
    old: Option<(&StoredPatchFrame, &[i8])>,
    new: &StoredPatchFrame,
    edit: PatchFrameEdit,
    heights: &mut [i8],
) -> PatchSurfaceCarry;
pub fn carry_visibility_row(
    carry: PatchSurfaceCarry,
    new: &StoredPatchFrame,
    heights: &[i8],
    old_row: Option<&[u8]>,
    row: &mut [u8],
);

impl PointSet {
    pub fn carry_patch_surface(
        &mut self,
        old: &PointSet,
        point_rows: &[Option<usize>],
        observation_rows: &[Option<usize>],
        edit: PatchFrameEdit,
    );
    pub fn carry_patch_surface_in_place(&mut self, old: &PointSet, edit: PatchFrameEdit);
    pub fn reset_patch_surface_to_bitmap_resolution(&mut self);
}
```

`carry_patch_surface_rows` and `carry_visibility_row` are the one place that
decides what an edit does to a patch, given its frame before and after the
edit and its old rows; everything else moves rows. They take the old and new
frame rather than a flag because resampling the old rows into a frame that
changed a little, which
[drafts/sfmr-v18-patch-surface.md § Resampling the rows of a moved patch](../../drafts/sfmr-v18-patch-surface.md#resampling-the-rows-of-a-moved-patch)
proposes, needs the frames. An edit that produces a reconstruction from another builds its new
point set, then calls `carry_patch_surface` with the old point each new point
is and the old observation each new observation is (`None` for one the edit
made), and the point set holds the surface the rule leaves. An edit that keeps
every point and observation in its place, appending any new ones after them,
calls `carry_patch_surface_in_place`:

```rust
let mut out = recon.clone_for_edit();
// ... move points, rescale patch frames ...
out.point_set
    .carry_patch_surface_in_place(&recon.point_set, PatchFrameEdit::Compared);
```

Where the old value holds no surface, or the new one has no patch frame, the
new one holds none, so an edit never gives a value a surface it did not hold.
Where every row comes out as it was, the new value shares the old one's
columns.

## The rule

A height is stated in half-extents along the patch frame's own normal, and a
texel's place in its frame's coordinates, so the rows mean what they meant
only while the frame is the one they were stated against, or one a map of
space carries it to along with the surface:

- **Keep.** A patch keeps its height row, and each of its observations its
  bits, where its new patch frame (its point's position and `w`, and its `u`
  and `v`) equals the old one exactly, or where the edit maps every patch
  frame by one similarity with positive scale applied to the centre, `u` and
  `v` alike (`PatchFrameEdit::PositiveSimilarity`). Such a map scales `u`, `v`
  and the half-extent `e = sqrt(|u × v|)` by one factor `s > 0` and turns them
  by one rotation, so `n = normalize(u × v)` turns with them and the place
  `C + s·u + t·v + h·e·n` of every texel moves with the map; the heights `h`
  are unchanged. A point at infinity holds only `0` and excluded codes, which
  no map changes.
- **Reset.** Any other patch is reset to the default surface: every texel
  included at height `0` and every bit of its observations `1`, or the zero
  rows of a point with no patch surface (no patch, or a degenerate frame).
  That covers a moved centre, a resized, turned or reversed frame, a point
  that crossed between finite and infinite, a patch that gained or lost its
  frame, a reflection (a transform with negative scale reverses the frame's
  normal against the surface it describes), and a point the edit cannot trace
  to an old one. The comparison is exact, so a frame that differs in its last
  bit is another frame.
- **Observations.** Each observation keeps its own bits where its patch is
  kept; a new observation of a kept patch gets the default row, `1` at every
  included texel and `0` at every excluded one. A removed observation's row
  goes with it, and a removed point's rows with it. An observation counts as
  its point's old one only where the old value gives it to the old point its
  new point is.
- **Resolution.** The field and the bitmap share one texel grid, so a writer
  that replaces the bitmaps a save writes with ones at another resolution
  calls `reset_patch_surface_to_bitmap_resolution`, which resets every patch
  at the bitmaps' resolution. `carry_patch_surface` applies the same reset
  when the new value's saved bitmaps are at another resolution than the old
  surface. The display render that fills a value with frames and no bitmaps
  renders at the surface's resolution
  ([`display_bitmaps.rs`](../../../crates/sfmtool-core/src/patch/display_bitmaps.rs)),
  so a bitmap column it makes and an edit saves fits the surface: the viewer's
  open and its Convert to Embedded Patches, and `sfm web-export`, render a
  file that holds a surface at the surface's resolution rather than 24, and the
  bench, which runs at the resolution of the value's bitmaps, then runs at it.
  `PointSet::default_bitmap_resolution` is that rule, and the
  `PatchCloud.render_bitmaps` and `refine_keypoints` bindings, and so
  `sfm xform --add-patch-bitmaps` and `--refine-keypoints`, default to it.

## The edits

Every edit that produces a reconstruction from another follows the rule:

| Edit | Rows |
|---|---|
| `filter_points_by_mask`, `subset_by_image_indices`, `select_rows` (and through it `drop_repeat_observations` and `prune_covered_observations`) | moved with their points and observations, every patch kept |
| `apply_se3_transform`, and so `sfm xform --scale`, `--rotate`, `--translate`, `--align-to` and `sfm align` | every patch kept for a positive scale; for a negative or zero scale every changed patch reset |
| `bundle_adjust`, `move_camera`, `resect_images`, the whole-value `retriangulate_points` | each point it moved or whose frame it rescaled reset, the rest kept, before any filter moves the rows |
| `classify_points_at_infinity`, `materialize_points_at_infinity` | each point that crossed reset |
| `find_points_at_infinity` | every existing patch kept; an appended bearing and its observations default |
| `to_embedded_patches` | each patch whose frame the conversion built again as it was kept, every other reset |
| `refit_points`, `refine_normals` (and so Refine All Normals) | each point the run wrote with another frame reset, the rest kept |
| Add Image to Tracks | every patch kept; each added observation the default row |
| `EditedReconstruction::replace_point` (every bench commit, after Fit or a normal step, the overlay retriangulation, every viewer point edit) | rows the record states stored as stated; omitted rows kept where the record's frame is the replaced point's, else reset ([edited-reconstruction.md](edited-reconstruction.md#the-patch-surface)) |
| `EditedReconstruction::add_point` | rows the record states stored as stated; omitted rows the default, since nothing names the patch it continues |
| `EditedReconstruction::materialize` | moved with their points and observations |
| `drop_image_adjustments`, `switch_camera_model`, `recompute_*`, `to_minimal`, `fill_keypoints_from_sift` | untouched: no patch frame moves |
| `clone_with_changes` from Python | as [python-bindings.md](../../python-bindings.md#the-patch-surface) says; a call that drops or reorders points names each new point's source with `source_point_indexes` |
| `sfm xform --localize-keypoints`, and the compaction `sfm embed-patches` runs | survivors named by `source_point_indexes`: each keeps its rows where its patch frame is unchanged, its observations matched by image |
| `sfm xform --add-patch-bitmaps`, `--refine-keypoints` | render at the surface's resolution unless `resolution` is given, so every patch keeps its rows (`--refine-keypoints` moves keypoints, not frames); a given `resolution` other than the surface's resets every patch at it |
| `sfm xform --drop-patch-bitmaps`, `--minimal` | kept |

`sfm merge` writes no patch frame, so a merged reconstruction holds no patch
surface, whatever its inputs hold.

## Implementation notes

- An edit that writes points in place, as the bundle adjustment does, keeps
  the old value until the write is done, so `carry_patch_surface_in_place`
  compares every point's frame after the edit with its frame before; a point
  that did not move compares equal and keeps its rows without the edit saying
  which points it wrote.
- `carry_patch_surface` checks an observation's old row against the old
  value's tracks, so a caller that maps an observation to a row of another
  point gets the default row rather than another point's bits.
