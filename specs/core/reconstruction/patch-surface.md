# The Patch Surface of a Reconstruction

A reconstruction can hold, beside each point's patch, a **patch surface**: for
every point a height field over the texels of its patch square and a status,
measured or unmeasured, and for every observation the visibility bits that say
which of those texels its photograph shows. The `.sfmr` format defines the
data
([formats/sfmr-file-format.md § Patch surface](../../formats/sfmr-file-format.md#patch-surface-optional-version-18)).
This spec says how the in-memory reconstruction holds it, how Rust and Python
read and replace it, and the one rule every edit follows so that the surface a
reconstruction holds always describes the patches it holds. An unmeasured
patch stays unmeasured whatever the edit does to its frame. A measured patch
keeps its rows where the edit leaves its patch frame as it was, moves every
frame by one similarity of positive scale, or moves the patch by less than a
twentieth of a texel; otherwise the surface its old rows describe is read
again from its new frame, and the patch becomes unmeasured only where that
leaves less than half of it or no centre.

## Interface

**The columns.** [`PointSet::patch_surface`](../../../crates/sfmtool-core/src/reconstruction/data/point_set.rs)
is an `Option<Arc<PatchSurfaceColumns>>`, the format crate's own value: the
resolution `R`, the `(N, R, R)` `int8` height codes, the `(N,)` `uint8`
statuses and the `(M, ⌈R² / 8⌉)` `uint8` packed visibility bits, parallel to
`points` and `tracks`. A status is read as a `PatchSurfaceStatus`
(`Unmeasured`, `Measured`) through `PatchSurfaceColumns::status_of`, which
gives `None` for a code the format does not define rather than panicking.
It is held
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
pub enum PatchFrameEdit { Compared, MovedAtAngularSize, PositiveSimilarity, Reflection }
pub struct OldPatchRows<'a> { pub frame: &'a StoredPatchFrame, pub heights: &'a [i8], pub status: PatchSurfaceStatus }
pub enum PatchSurfaceCarry { Keep, Reflected, Resample { sources: Vec<Option<u32>> }, Unmeasured }
impl PatchSurfaceCarry { pub fn status(&self) -> PatchSurfaceStatus; }
pub const PATCH_SURFACE_KEEP_TEXELS: f64 = 0.05;
pub const PATCH_SURFACE_MIN_RESAMPLED_SHARE: f64 = 0.5;

pub fn carry_patch_surface_rows(
    old: Option<OldPatchRows<'_>>,
    new: &StoredPatchFrame,
    edit: PatchFrameEdit,
    heights: &mut [i8],
) -> PatchSurfaceCarry;
pub fn carry_visibility_row(
    carry: &PatchSurfaceCarry,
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
        progress: &Progress<'_>,
    ) -> Result<(), Cancelled>;
    pub fn carry_patch_surface_in_place(
        &mut self,
        old: &PointSet,
        edit: PatchFrameEdit,
        progress: &Progress<'_>,
    ) -> Result<(), Cancelled>;
    pub fn make_patch_surface_unmeasured_at_bitmap_resolution(&mut self);
}
```

`carry_patch_surface_rows` and `carry_visibility_row` are the one place that
decides what an edit does to a patch, given its frame before and after the
edit and its old rows and status (`OldPatchRows`); everything else moves rows
and statuses. They take the old and new frame rather than a flag because a
frame that changed is resampled from the two frames alone ([Resampling a
moved patch](#resampling-a-moved-patch)), so every edit that moves points,
whatever moved them, is treated alike. `PatchSurfaceCarry::Resample` carries,
for each new texel, the old texel whose visibility bits it takes, which
`carry_visibility_row` reads, and `PatchSurfaceCarry::status` is the patch's
status after the edit: unmeasured for `Unmeasured`, measured for every other
carry. An edit that
produces a reconstruction from another builds its new point set, then calls `carry_patch_surface` with the old point each new point
is and the old observation each new observation is (`None` for one the edit
made), and the point set holds the surface the rule leaves. An edit that keeps
every point and observation in its place, appending any new ones after them,
calls `carry_patch_surface_in_place`:

```rust
let mut out = recon.clone_for_edit();
// ... move points, rescale patch frames ...
out.point_set
    .carry_patch_surface_in_place(&recon.point_set, PatchFrameEdit::Compared, progress)?;
```

The pass runs over every point in parallel and counts them through
`progress`; a cancelled `progress` stops it with `Cancelled` and leaves the
set with no surface, so a caller that can be cancelled returns its own
cancellation. An edit that takes no `Progress` passes `Progress::none()`,
which is never cancelled.

`carry_patch_surface` also gives the new set the points' view-direction
terms, which are stated along the same frames and follow the same points
([colour-model.md § The view-direction terms](colour-model.md#the-view-direction-terms)),
whether or not the old value holds a surface.

Where the old value holds no surface, or the new one has no patch frame, the
new one holds none, so an edit never gives a value a surface it did not hold.
Holding patch surfaces is a mode of the value, which no edit enters and which
the conversion below puts a value into and the drop below takes it out of.
The masked-plane normal measures a surface in a value that holds patch
surfaces only, in a frame the surface's plane at the centre lies flat in: the
patch is turned to that plane's normal where the plane's slope is significant
against its noise, and otherwise keeps the step's answer with the slope taken
out of the surface
([../bench/masked-plane-normal.md § The measured patch surface](../bench/masked-plane-normal.md#the-measured-patch-surface)).
`bench::refine_normals` with it as its step writes each surface it measures
after this carry, and a bench track it measured carries the surface to its
commit, which states it in the record
([../bench/editable-track.md § The patch surface](../bench/editable-track.md#the-patch-surface)).
The other normal step, the grown plane normal, measures no surface, and the
heights a measured surface holds are stated against the plane it replaces. So
wherever it answers, on the bench or in `bench::refine_normals`, it leaves a
measured point unmeasured, the flat square of the frame it answered with, also
where it leaves the normal as it was, and the bitmap and readings are rendered
and read on that square ([../bench/editable-track.md § Estimating the
normal](../bench/editable-track.md#estimating-the-normal),
[../bench/refine-normals.md § Writing the answers](../bench/refine-normals.md#writing-the-answers)).
A step that refuses leaves the point as it was.
Where every row and status comes out as it was, the new value shares the old
one's columns.

**The conversion and the drop**, in
[`patch_surfaces.rs`](../../../crates/sfmtool-core/src/reconstruction/patch_surfaces.rs),
put a value into the mode and take it out, as `to_embedded_patches` puts one
into embedded patches:

```rust
pub enum DroppedSurfaces { NothingElse, RenderedAgain, Cleared }

impl SfmrReconstruction {
    pub fn to_patch_surfaces(&self, progress: &Progress<'_>) -> Result<Self, ReconstructionError>;
    pub fn drop_patch_surfaces(
        &self,
        photographs: Option<&[ProjectedImage<'_>]>,
        pool: &RegionPool,
        progress: &Progress<'_>,
    ) -> Result<(Self, DroppedSurfaces), ReconstructionError>;
}
```

`to_patch_surfaces` gives every point an unmeasured patch surface: the default
rows for a point with a patch surface, finite or at infinity, and zero rows for
a point with none and its observations
(`PatchSurfaceColumns::default_rows`), so every value it returns keeps the
format's rules and the viewer and the readers treat it as the flat squares it
held. Its resolution is that of the bitmaps a save writes
(`PointSet::saved_patch_bitmap_resolution`), since the height field and the
bitmap share one texel grid, and otherwise `default_bitmap_resolution`'s 24.
Nothing else changes: the bitmaps and readings of an unmeasured point are
those of its flat square, which they already are. It refuses, with
`ReconstructionError::Unsupported`, a value with no patch frame, which a
surface is stated against, in a sentence that names `sfm embed-patches` and
`sfm xform --to-embedded-patches`, and a value that already holds patch
surfaces, as `to_embedded_patches` refuses a value that already holds embedded
patches. It requires the patch frame and not the `embedded_patches` feature
source because that is the format's own presence rule for the surface. It is
a pass over every point, so it takes a `Progress`: it counts the points under
a `patch frames` stage and fills the columns under a `rows` stage, polls the
cancel flag through the count and between the stages, and a cancelled call
returns `ReconstructionError::Cancelled` with nothing built.

`drop_patch_surfaces` discards the three columns, measured surfaces with them,
so each patch is its flat square again, and refuses a value that holds none.
A value without patch surfaces defines a point's stored bitmap and its
observation readings as those of its flat square
([formats/sfmr-file-format.md § A measured point](../../formats/sfmr-file-format.md#a-measured-point)),
and a measured point's were made through its surface, so the drop makes them
again for each point it leaves unmeasured that was measured:

- **With photographs**, one view per image, it renders each such point's
  bitmap again on its flat square from its reference observation, takes the
  point's colour from the new bitmap's centre texel where that texel carries
  colour, and reads each of its observations again, by the pass that makes
  a point `--refine-normals` writes follow its surface (`render_and_read_again`
  in [`observation_reading.rs`](../../../crates/sfmtool-core/src/patch/observation_reading.rs),
  the body of `follow_measured_surfaces`), run once the surface is gone
  (`DroppedSurfaces::RenderedAgain`).
- **Without photographs**, or in a value with no inline keypoints to read
  them at, it drops the bitmap column, keeping the reference observations,
  as `to_embedded_patches` drops bitmaps rendered through frames it
  replaced, and clears each such point's observation readings to
  `ObservationReading::NOT_MEASURED`, the row of an observation nothing has
  read (`DroppedSurfaces::Cleared`).
- Where no point was measured, or the value stores neither bitmaps nor
  readings, nothing else changes (`DroppedSurfaces::NothingElse`).

The unmeasured points' rows are those of their flat squares already and are
kept. The render counts its points through `progress` and polls its cancel
flag, and a cancelled drop returns `ReconstructionError::Cancelled` with
nothing built; a photograph that cannot be read is
`ReconstructionError::Photograph`. Both return a new value from
`clone_for_edit`, so neither carries the input's content hash. The Python
bindings `SfmrReconstruction.to_patch_surfaces(progress=None)` and
`drop_patch_surfaces(images=None, progress=None)` raise a refusal as
`ValueError`, an unreadable photograph as `OSError` and a stop as
`InterruptedError`; `sfm xform --to-patch-surfaces` and
`--drop-patch-surfaces`
([../../cli/reconstruction/xform/xform-command.md § Representation](../../cli/reconstruction/xform/xform-command.md#representation)),
SfM Explorer's `Convert to Patch Surfaces` and `Drop Patch Surfaces`
([../../gui/scene-graph.md](../../gui/scene-graph.md)) and the wire's
`convert_to_patch_surfaces` and `drop_patch_surfaces`
([../../gui/mcp-server.md](../../gui/mcp-server.md)) call them, the last two and
`sfmtool.ops.run` through the ops `convert_to_patch_surfaces` and
`drop_patch_surfaces` ([../../ops.md](../../ops.md#the-ops)).

## The rule

A height is stated in half-extents along the patch frame's own normal, and a
texel's place in its frame's coordinates, so the rows mean what they meant
only while the frame is the one they were stated against, or one a map of
space carries it to along with the surface. A patch whose old and new frames
are compared (`PatchFrameEdit::Compared` and
`PatchFrameEdit::MovedAtAngularSize`, every edit but a whole-value
transform; the two differ only for the point's view-direction term) has both frames in one space, where its surface stays, so its new
rows are the old surface read from the new frame. The status decides which
patches have a surface to carry; the rule never reads a patch's codes or bits
to decide that:

- **Unmeasured.** An unmeasured patch stays unmeasured under any edit,
  whatever it does to the frame, with the default rows of its new frame:
  every code `0` and every bit of its observations `1`, a new observation's
  as well, or the zero rows of a point with no patch surface. It describes
  no measured surface, so there is nothing to carry.
- **Keep.** A measured patch keeps its height row, and each of its
  observations its bits, where its new patch frame (its point's position and
  `w`, and its `u` and `v`) equals the old one exactly; where the edit maps
  every patch frame by one similarity with positive scale applied to the
  centre, `u` and `v` alike (`PatchFrameEdit::PositiveSimilarity`); or, for a
  compared frame, where keeping the rows moves the patch by less than
  `PATCH_SURFACE_KEEP_TEXELS`, a twentieth of a texel ([Resampling a moved
  patch](#resampling-a-moved-patch)). It stays measured. A similarity scales
  `u`, `v` and the half-extent `e = sqrt(|u × v|)` by one factor `s > 0` and
  turns them by one rotation, so `n = normalize(u × v)` turns with them and
  the place `C + s·u + t·v + h·e·n` of every texel moves with the map; the
  heights `h` are unchanged. A point at infinity holds only `0` and excluded
  codes, which no map changes.
- **Reflect.** Under `PatchFrameEdit::Reflection`, which `apply_se3_transform`
  uses for a negative scale `−k`, every measured patch is carried exactly and
  stays measured. The
  transform maps `C`, `u` and `v` to `−k·R·C + t`, `−k·R·u` and `−k·R·v`, so
  `n′ = R·n` turns with the rotation while every place is turned and negated:
  texel `(s, t)` of the new frame is the image of texel `(s, t)` of the old
  one at the negated height. Every included code is negated (`h(−c) =
  −h(c)`, so `±127` stay valid), `−128` stays, and every observation keeps
  its bits. A point at infinity, which the transform only turns, keeps its
  rows. A zero or non-finite scale leaves frames with no patch surface and is
  compared, which leaves them unmeasured.
- **Resample.** A compared measured patch whose frame moved further has the
  surface its old rows describe read again from its new frame: each new
  texel's height is where the line along the new normal through its place on
  the new square meets the old surface, and a texel whose line meets no
  included part of it is excluded. Every measured patch is read this way,
  whatever its codes hold: a measured flat patch, even one whose rows are the
  default rows, is a measured plane, and under a turn it becomes the tilted
  plane its old rows describe. It stays measured.
- **Becomes unmeasured.** A measured patch becomes unmeasured, with the
  default rows (every texel included at height `0` and every bit of its
  observations `1`) or the zero rows of a point with no patch surface (no
  patch, or a degenerate frame), where the resample keeps fewer than half of
  the old included texels (`PATCH_SURFACE_MIN_RESAMPLED_SHARE`, counted
  against the old row's included texels, not the square's) or no centre
  texel, which the format refuses beside any other included texel. So does a
  point that crossed between finite and infinite, a patch that gained or lost
  its frame, a frame with a number that is not finite, and a point the edit
  cannot trace to an old one.
- **Observations.** Each observation keeps its own bits where its measured
  patch is kept or reflected. Where its patch is resampled, its bit at each
  included new texel is its old bit at the old texel nearest where that
  texel's line met the old surface, and `0` at every excluded texel. A new
  observation of a kept or resampled patch gets the default row, `1` at every
  included texel and `0` at every excluded one. Every observation of an
  unmeasured patch has the default row. A removed observation's row goes with
  it, and a removed point's rows and status with it. An observation counts as
  its point's old one only where the old value gives it to the old point its
  new point is.
- **Resolution.** The field and the bitmap share one texel grid, so a writer
  that replaces the bitmaps a save writes with ones at another resolution
  calls `make_patch_surface_unmeasured_at_bitmap_resolution`, which leaves
  every patch unmeasured at the bitmaps' resolution. `carry_patch_surface` does the same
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

## Resampling a moved patch

[`patch_surface/resample.rs`](../../../crates/sfmtool-core/src/reconstruction/data/patch_surface/resample.rs)
holds the geometry; `carry_patch_surface_rows` makes the decision. It reads
the old surface through
[`PatchSurfaceHeights`](../../../crates/sfmtool-core/src/reconstruction/data/patch_surface/heights.rs),
the decoded heights of a row and the surface between their centres, which the
render that follows a surface reads too
([../patch/patch-cloud.md § Through a patch surface](../patch/patch-cloud.md#through-a-patch-surface)).

**The surface stays where it is.** A bundle adjustment, a retriangulation, a
camera move and a refit all leave a point with a new patch
frame and give no account of why it moved, and the routine sees only the old
frame, the new frame and the old rows. It treats every such edit alike: the
surface the old rows describe, each included texel at `C + s·u + t·v + h·e·n`
of the old frame, is where the surface is, and the new frame is a new way of
looking at it. The one exception is the height of the centre: the format
states that the point lies on its surface, so the new heights are measured
from the mean of the new centre texels' heights, and a move of the point along
its new normal moves the surface with it. Without that, a point the solve
moved by more than a half-extent along its normal would lose its whole
surface out of the `±1` range, and keeping and resampling would disagree about
the same move.

**The keep test.** Reading the old codes unchanged in the new frame puts each
included texel at `C′ + s·u′ + t·v′ + h·e′·n′`. The routine measures the
largest distance between that place and the texel's old place, over the old
row's included texels, with the part of the centre's move along `n′` left
out, in the new frame's texel widths `2e′ / R`. Below
`PATCH_SURFACE_KEEP_TEXELS = 0.05` the rows are kept bit for bit. Keeping
costs an error that grows with that distance, while one resample costs a
fixed error from interpolation and re-coding, and on the height fields of the
four checked-in ground truths keeping stays within a tenth of one resample's
error up to between a fiftieth and a twentieth of a texel, by the kind of
move. A whole-value similarity of positive scale keeps every measured row without
the test, and an unchanged frame keeps it before the test.

**The resample.** For each new texel `(s′, t′)` the line
`C′ + s′·u′ + t′·v′ + λ·e′·n′` is written in the old frame's coordinates, where
its old `(s, t)` and its height above the old flat square are affine in `λ`,
and `λ` is found where that height equals the old surface's height at
`(s, t)`. The line can meet the surface only where it lies over the old square
and between the lowest and highest included heights, so the search is
clipped to that stretch of `λ`. The stretch is cut wherever it crosses a texel edge
or a texel centre (at most `4R + 3` pieces) and each piece sampled four
times, samples off the surface skipped, and a change of sides between two neighbouring samples is refined by
regula falsi (the Illinois form, at most 40 steps) to within `10⁻⁶` old
half-extents of the surface, about a sixteen-hundredth of the finest code
step. A texel is excluded only where no such meeting lies on included
surface. Where the line meets the surface more than once, as it does over an
overhang seen along the new normal, the meeting farthest along the old normal
is taken: the first surface met coming from the side the surface faces,
where its observers are. The old surface is the reading the format calls the default
([formats/sfmr-file-format.md § Between texel centres](../../formats/sfmr-file-format.md#between-texel-centres)):
a point is on it only where it lies inside the old square and its nearest old
texel is included, and its height there is the bilinear interpolation of the
four texel centres around it, an excluded corner's weight dropped and the rest
renormalised (the nearest corner weighs at least a quarter). In the half texel
between the outermost texel centres and the square's edge the interpolation is
clamped to those centres, so the nearest texel's height holds out to the edge.
The new height is `λ` less the mean `λ` of the included new centre texels,
stored by the format's encoder, and a texel whose height lies outside `±1`
after that is excluded. Where that excludes a centre texel, the mean is taken
again over the centre texels that stay included, at most once per centre
texel, and a centre texel once dropped stays excluded even where the new mean
would bring it back in range, so the stored centre height is `0`. The new texel takes its visibility bits from the old
texel nearest where its line met the surface. The result is kept unless fewer
than half the old included texels remain or no centre texel does, in which
case the patch becomes unmeasured; a patch that a resample would leave with
no included texel at all is a patch with fewer than half. A later normal step
decides again what is included; the resample fills no hole.

**Points at infinity.** A patch at infinity is a region of directions, and
the format gives its codes only `0` and excluded, since a height along its
normal has no meaning, so only its inclusion and bits can be carried. Its keep
test measures the directions `d + s·u + t·v`, and its resample carries each
new texel's direction along its ray onto the old patch's tangent plane, where
the old texel nearest its landing place gives its inclusion and its bits;
every included code stays `0`. This is the resample of every patch at
infinity, whatever its mask.

**Numerical hazards.**

- The search is bounded and never extrapolates: a stretch clipped to the
  square and the height range, a capped number of samples, and a capped
  refinement whose evaluations all lie between two samples on the surface.
  A crossing that enters and leaves the surface within a quarter texel can be
  missed; a refinement that steps over an excluded texel is given up, and the
  next lower crossing is tried.
- A new normal nearly in the old plane needs no guard: its lines cross the
  square in a short stretch of `λ` and meet the surface or not like any other,
  and the loss rule leaves a patch that keeps too little unmeasured.
- The arithmetic is `f64`: a centre is an `f64` world position and the keep
  test compares a difference of two nearby positions against a twentieth of a
  texel.
- The codes are quantised, so a change smaller than half a code step reads
  back as the same code. Successive small edits therefore move a surface with
  its frame whether they keep or resample it: twenty steps that each move a
  patch by a fortieth of a texel leave the codes as one keep would. Only a
  change large enough to move the codes is followed.

## Marching a ray through the surface

[`march_patch_surface`](../../../crates/sfmtool-core/src/reconstruction/data/patch_surface/march.rs)
finds where a ray first meets a patch's surface from above, the side its
normal points to, and `PatchSurfaceHeights::slope_at` gives the surface's
slope there, from which a caller takes the surface's normal:

```rust
pub fn march_patch_surface(
    codes: &[i8],
    resolution: usize,
    origin: [f32; 3],
    direction: [f32; 3],
    height_range: (f32, f32),
) -> Option<f32>;

impl PatchSurfaceHeights {
    pub fn slope_at(&self, s: f64, t: f64) -> Option<[f64; 2]>;
}
```

The march works in patch coordinates `(s, t, h)`, `s` along `u`, `t` along
`v`, `h` in half-extents along `n`, on the ray `origin + σ · direction`, and
returns the `σ` of the hit, never below `0`. It searches the box
`[−1, 1]² × height_range`, so the caller gives the lowest and highest
included height padded by a little (`10⁻³` half-extents, as the viewer pads),
which gives a field of one height a segment to be crossed in. A texel coded
`−128` is a hole the ray passes through; a caller that draws colour passes
the codes with every texel whose bitmap alpha is `0` set to `−128`, as SfM
Explorer's height atlas stores them. Codes that are not `R²` long, `R = 0`, a
coordinate that is not finite or an empty range give `None`.

The surface it finds is the one `PatchSurfaceHeights::height_at` reads, the
format's default reading. The march walks the cells between texel centres
that the ray crosses, in order, and in each solves for the crossing in closed
form: where all four corners are included the reading is bilinear and the
crossing a quadratic in `σ`; where one is excluded the reading is a ratio of
bilinear sums and the crossing a cubic, cut at its turning points and
bisected 20 times, in each included texel's quarter of the cell only. A ray
that meets the surface from below passes through it, and one that then meets
it from above hits there.

It is the CPU copy of SfM Explorer's `fs_surface`, in that shader's `f32`
arithmetic step for step
([gui/patch-rendering.md § Measured patch surfaces](../../gui/patch-rendering.md#measured-patch-surfaces)),
so a render on the CPU and the viewer draw the same surface; the viewer's
`march_tests.rs` pins the shader's lines it follows. The march runs in `f32`
from the box: a caller on the CPU takes the ray into patch coordinates in
`f64` and moves its origin to where it enters the box
`[−1, 1]² × height_range`, padded, in `f64` (the crate-private
`ray_box_entry`), as the shader starts the ray on the box's face, so a hit's
precision does not depend on how far the camera is. With a unit direction,
`σ` is a distance in half-extents from that entry. This split may be
revisited when tuning performance.
Core's tests check it against `height_at` walked in steps of `10⁻⁴` along
hundreds of rays over random fields, with and without excluded texels.

`slope_at` is `[∂h/∂s, ∂h/∂t]` of that same reading: of the renormalised
bilinear interpolation within a cell, and `0` across the half texel past the
outermost centres, where the reading is clamped. On a line between two cells,
where the reading has a kink, it takes the cell on the side of the higher `s`
and the lower `t`. A surface point is `C + s·u + t·v + h·e·n`, so its tangents
are `u + ∂h/∂s · e·n` and `v + ∂h/∂t · e·n`, and their cross product is the
surface's normal on the side `n` points to.
`sfm render-patches` draws measured surfaces with both
([../patch/patch-cloud.md § Rendering measured surfaces into a photograph](../patch/patch-cloud.md#rendering-measured-surfaces-into-a-photograph)).

A caller with a ray in world coordinates meets a patch's surface through
`OrientedPatch` ([`cloud/surface.rs`](../../../crates/sfmtool-core/src/patch/cloud/surface.rs)):

```rust
pub enum SurfaceSide { Above, Below }
pub struct SurfaceMeeting { pub distance: f64, pub patch_coords: [f64; 2], pub height: f64 }
impl OrientedPatch {
    pub fn surface_point(&self, s: f64, t: f64, h: f64) -> Option<Point3<f64>>;
    pub fn meet_surface(
        &self,
        heights: &PatchSurfaceHeights,
        origin: &Point3<f64>,
        direction: &Vector3<f64>,
        side: SurfaceSide,
    ) -> Option<SurfaceMeeting>;
}
```

`surface_point` is `C + s·u + t·v + h·e·n`. `meet_surface` takes the ray into
the patch's coordinates in `f64`, moves it to the box entry and marches it
from there with `march_patch_surface`, as `sfm render-patches` does; `Below` marches the
surface mirrored through `h = 0`. Both answer `None` for a point at infinity, whose surface has no
height. A measurement endpoint reads a pixel onto a measured surface with it
([measurement-endpoint.md § On a measured patch surface](measurement-endpoint.md#on-a-measured-patch-surface)),
and so do SfM Explorer's 3D view, for the spot under the pointer on a drawn
surface, and Track View's hover view, for the marks inside a tile that
follows a surface ([../../gui/track-view.md](../../gui/track-view.md)).

## The edits

Every edit that produces a reconstruction from another follows the rule. In
the table, *carried by the rule* means an unmeasured patch stays unmeasured
and a measured one is kept, resampled or made unmeasured; every status moves
with its point:

| Edit | Rows and status |
|---|---|
| `filter_points_by_mask`, `subset_by_image_indices`, `select_rows` (and through it `drop_repeat_observations` and `prune_covered_observations`) | moved with their points and observations, every patch kept with its status |
| `apply_se3_transform`, and so `sfm xform --scale`, `--rotate`, `--translate`, `--align-to` and `sfm align` | every patch kept with its status for a positive scale; for a negative scale every measured finite patch reflected, its codes negated, and every other patch kept with its status (`PatchFrameEdit::Reflection`); for a zero scale every patch unmeasured |
| `bundle_adjust`, `move_camera`, `resect_images`, the whole-value `retriangulate_points` | each point it moved or whose frame it rescaled carried by the rule, the rest kept, before any filter moves the rows |
| `classify_points_at_infinity`, `materialize_points_at_infinity` | each point that crossed unmeasured |
| `find_points_at_infinity` | every existing patch kept; an appended bearing unmeasured, with the default rows for it and its observations |
| `to_embedded_patches` | each patch whose frame the conversion built again as it was kept, every other carried by the rule |
| `refit_points` | each point the run wrote with another frame carried by the rule, the rest kept |
| `refine_normals` (and so Refine All Normals and `--refine-normals`) | each point the masked-plane normal turned as it measured it, measured or unmeasured; each measured point another normal step answered for, turned or not, unmeasured; every other point the run wrote with another frame carried by the rule, the rest kept |
| Add Image to Tracks | every patch kept; each added observation the default row |
| `EditedReconstruction::replace_point` (every bench commit, after Fit or a normal step, the overlay retriangulation, every viewer point edit) | rows the record states stored as stated, with the status it states ([edited-reconstruction.md](edited-reconstruction.md#the-patch-surface)); omitted rows carried by the rule from the replaced point's. A bench commit states the patch surface its track carries, carried by the rule from the frame it was read or measured in ([../bench/editable-track.md § The patch surface](../bench/editable-track.md#the-patch-surface)), and states none for a track that carries none |
| `EditedReconstruction::add_point` | rows the record states stored as stated, with the status it states; omitted rows unmeasured, since nothing names the patch it continues. A bench commit of a new point states the surface its track carries, as above |
| `EditedReconstruction::materialize` | moved with their points and observations |
| `drop_image_adjustments`, `switch_camera_model`, `recompute_*`, `to_minimal`, `fill_keypoints_from_sift` | untouched: no patch frame moves |
| `clone_with_changes` from Python | as [python-bindings.md](../../python-bindings.md#the-patch-surface) says; a call that drops or reorders points names each new point's source with `source_point_indexes`, and one that changes the point count without it leaves every patch unmeasured |
| `sfm merge` | dropped with the patch frames: the merge writes none |
| `sfm xform --localize-keypoints`, and the compaction `sfm embed-patches` runs | survivors named by `source_point_indexes`: each carried by the rule from its source, its observations matched by image |
| `sfm xform --add-patch-bitmaps`, `--refine-keypoints` | render at the surface's resolution unless `resolution` is given, so every patch keeps its rows and status (`--refine-keypoints` moves keypoints, not frames); a given `resolution` other than the surface's leaves every patch unmeasured at it |
| `sfm xform --drop-patch-bitmaps`, `--minimal` | kept |
| `to_patch_surfaces`, and so `sfm xform --to-patch-surfaces` and Convert to Patch Surfaces | a value with none given every point unmeasured |
| `drop_patch_surfaces`, and so `sfm xform --drop-patch-surfaces` and Drop Patch Surfaces | dropped, measured rows included; each measured point's bitmap and readings made again on its flat square, or cleared without photographs |

`sfm merge` writes no patch frame, so a merged reconstruction holds no patch
surface, whatever its inputs hold.

## The stored bitmap

A measured point's stored bitmap follows its surface
([formats/sfmr-file-format.md § `points3d/patch_bitmaps_y_x_rgba`](../../formats/sfmr-file-format.md#points3dpatch_bitmaps_y_x_rgbanrr4uint8zst-optional)),
and the edits treat a bitmap as they treat one without a surface, so a
surface adds no case of its own:

- **Rendered again**, through the surface the edit leaves: `sfm xform
  --add-patch-bitmaps`, `--refine-keypoints` with `bitmaps` and `sfm
  embed-patches` (each through `render_patch_cloud_bitmaps`), and the viewer's
  display bitmaps, its Convert to Embedded Patches and `sfm web-export` of a
  file with frames and no bitmaps (through `render_patch_bitmap_column`)
  ([../patch/reference-view.md § The stored bitmap](../patch/reference-view.md#the-stored-bitmap)).
  `drop_patch_surfaces` renders each point it leaves unmeasured that was
  measured again on its flat square.
- **Rendered by the bench**, through the surface the commit writes: a commit
  from the bench (a fit or a normal step, then *Commit*, Track at Pixel,
  Surface Tiling) writes the bitmap its evaluation rendered, which, for a
  track whose surface read in its frame is measured, is the reference's tile
  through that surface
  ([../bench/editable-track.md § The patch surface](../bench/editable-track.md#the-patch-surface)).
  `--refine-normals`, Refine All Normals and `refit_points` write the same
  bitmap from the same steps, and then render each point the carry rule
  leaves measured again through its surface in its new frame, which gives
  that bitmap again ([The stored readings](#the-stored-readings)), and
  `--refine-normals` and Refine All Normals render each point whose measured
  surface the grown-plane normal discarded again on its flat
  square.
- **Kept**: every edit in the table above that moves patch frames without
  rendering keeps the bitmaps (`apply_se3_transform`, `bundle_adjust`,
  `move_camera`, `resect_images`, `retriangulate_points`, the conversions
  between points and points at infinity, `clone_with_changes` with new
  positions or frames, the filters and subsets). Each kept bitmap is the
  render as of the last render: where the edit resampled a measured patch's
  rows or left it unmeasured, the bitmap is still the colour of the surface
  the point held when it was rendered, as a flat bitmap is still the render
  of the frame it was rendered through. A whole-value similarity of positive
  scale keeps the rows too, so the two still agree.
- **Dropped**, as without a surface: `to_embedded_patches`,
  `--localize-keypoints`, `--refine-keypoints bitmaps=false`,
  `--drop-patch-bitmaps`, `--minimal`, and `drop_patch_surfaces` without
  photographs; and the
  bitmap row of a patch a conversion to a point at infinity clears is zero.

## The stored readings

A measured point's observation readings are read on each observation's tile
through the surface, over the included texels its visibility bits mark seen
([formats/sfmr-file-format.md § A measured point](../../formats/sfmr-file-format.md#a-measured-point)).
`BitmapSurface::of_observation` reads what that tile follows, the point's
height row and the observation's bits, and is `None` for an unmeasured point,
a reconstruction without a surface and a measured point with the default
rows, whose tile is the flat one byte for byte;
`BitmapSurface::of_new_observation` gives the surface a new observation sees,
every included texel, and `render_observation_tile` renders the tile
([../patch/reference-view.md § The stored bitmap](../patch/reference-view.md#the-stored-bitmap)).
The edits treat the readings as they treat them without a surface, so a
surface adds no case of its own:

- **Read again**, every observation through the surface the edit leaves:
  `sfm embed-patches`, `sfm xform --localize-keypoints` and
  `--refine-keypoints` (through `read_cloud_observations`); Add Image to
  Tracks, for the observations it adds, each over the default visibility row;
  and `--refine-normals`, Refine All Normals and `refit_points`, for each
  point they write that the carry rule leaves measured, with its bitmap
  (`follow_measured_surfaces`); and `drop_patch_surfaces`, for each point it
  leaves unmeasured that was measured, on its flat tile. Each of these reads an
  unmeasured point on the flat tile, as without a surface. Clearing
  inconsistent colour reads again, with its bitmap, each point whose
  reference observation it changed
  ([clear-inconsistent-colour.md § What is written](clear-inconsistent-colour.md#what-is-written)).
- **Written from the bench's evaluation**: a commit from the bench writes the
  rows its evaluation read, through the track's surface where that surface,
  read in the track's frame, is measured and through the flat square where it
  is not, so they are the point's readings whether it is measured or not
  ([../bench/editable-track.md § The patch surface](../bench/editable-track.md#the-patch-surface));
  so do `--refine-normals`, Refine All Normals and `refit_points` for a
  point the carry leaves unmeasured. For a point it leaves measured, their
  reading again gives the same rows to within float rounding: the bench reads
  the whole tile's ellipse from the sums of its nine cells, and
  `read_cloud_observations` from the whole tile's sums, and a flat tile read
  both ways differs by the same rounding.
- **Carried**: every edit in the table above that moves patch frames, points
  or observations without rendering carries each row with its observation.
  Where the edit resampled a measured patch's rows or left it unmeasured, a
  carried row is still the reading of the surface the point held when it was
  read.
- **Scores cleared or columns dropped**, as without a surface: a change of
  reference observation through `clone_with_changes` clears the point's
  scores, `sfm merge` clears every score, bitmaps at another resolution or
  from another sampler drop the columns, and `sfm undistort` writes none;
  `drop_patch_surfaces` without photographs clears the rows of the points it
  leaves unmeasured that were measured.

The readings are those of the patch the point holds, its surface's render
where it is measured and the flat square's where it is not
([formats/sfmr-file-format.md § A measured point](../../formats/sfmr-file-format.md#a-measured-point)).
A row carried across a change of the patch's surface does not yet keep to
that; the draft
[sfmr-v18-patch-surface.md](../../drafts/sfmr-v18-patch-surface.md#what-is-built-and-what-is-not)
lists it as remaining work.

## Implementation notes

- An edit that writes points in place, as the bundle adjustment does, keeps
  the old value until the write is done, so `carry_patch_surface_in_place`
  compares every point's frame after the edit with its frame before; a point
  that did not move compares equal and keeps its rows without the edit saying
  which points it wrote.
- The keep test costs `R²` operations a patch and a resample `R²` bounded
  searches, both run in parallel over the points: at `R = 24`, about 3.5 µs
  and 160 µs a patch on one thread. A pass over the 1,243 points of
  `dino_dog_toy_ground_truth_v01` with every patch resampled takes about
  0.2 s on one thread; a million moved points take minutes on one thread and
  seconds on many, so the pass takes a `Progress`.
- `carry_patch_surface` checks an observation's old row against the old
  value's tracks, so a caller that maps an observation to a row of another
  point gets the default row rather than another point's bits.
- A status the old value holds that `status_of` cannot read is taken as
  unmeasured; the value's own validation refuses such a code where it
  enters, so the pass never meets one.
