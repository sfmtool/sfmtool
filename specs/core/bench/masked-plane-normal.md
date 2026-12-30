# Masked Plane Normal

A patch in a patch-based reconstruction is a small oriented square standing in
the world at a 3D point, and its normal says which way the square faces. The
masked-plane normal estimates that normal from a wider area than the patch
covers, using only the parts of that area that lie on the patch's plane. It
first runs the grown-plane normal, which fits one plane to the photographs over
the patch itself. It then renders every photograph that sees the point onto
that plane over a square three times as wide as the patch, each photograph
about the point's keypoint in it, the place where that photograph sees the
patch's centre, cuts the square into
small overlapping cells, and measures in each cell how far each photograph's
render is displaced from a reference photograph's. A cell whose displacements
fit one height above the plane, and whose height is near zero, is a **member**
of the plane; a cell at another height, or with no consistent height, is left
out. The plane's tilt is fitted to the member cells connected to the patch's
centre, the plane is turned by part of that tilt, and the reading is repeated
on the turned plane until the tilt left is small. Moving neither the patch's
centre nor any of the point's keypoints, it turns the patch to the plane
it ends on. It reads the keypoints, as the grown-plane normal does: a
photograph is read where its keypoint says it shows the point, not where its
camera's pose projects the point, so the step needs the keypoints to be right
and does not need the poses to put the point on them
(§ [Where a view is read](#where-a-view-is-read)).

It is a bench step, `sfmtool_core::bench::masked_plane_normal`: it takes an
editable track at the track stage, as the bench's other normal step does
([editable-track.md](editable-track.md) § "Estimating the normal"), and gives
the track back turned, with a report of both stages. Python runs it through
`sfmtool.bench.masked_plane_normal`; Track View's *Masked Plane Normal* and the
wire's `fit_bench_track_normal` with the op `masked_plane_normal` run it, the
button at its default options and the wire at the settings the call gives ([../../gui/track-view.md](../../gui/track-view.md) § "The
toolbar", [../../gui/mcp-server.md](../../gui/mcp-server.md)); and
it is the default step of `bench::refine_normals`, which runs it on every
finite point of a reconstruction ([refine-normals.md](refine-normals.md) §
"Choosing the step") for the viewer's *Refine All Normals ▸ Masked Plane*,
the wire's `refine_all_normals` with no `normal` and `sfm xform
--refine-normals`; and it is the normal step of Surface Tiling Mode's sequence
([../../gui/track-view.md](../../gui/track-view.md) § "Surface Tiling
Mode"). Over a reconstruction
that holds patch surfaces, on the bench and in that run alike, it also
measures the turned patch's **patch surface**, the heights, exclusions and
visibility bits of `.sfmr` version 18: the track it returns carries it, and
the point a commit or the run writes holds it. A view's visibility bits are
decided by its colour where the reconstruction's colour model calibrates
its image, and by its cells' shifts where it does not (§ "Visibility
bits"). Over one that holds none, it measures none (§ "The measured patch
surface"). Under the colour reading, a setting that is off by default,
where the colour model calibrates every view the step reads of a point,
the masked fit and the texels' membership read that point by colour too:
the views are compared as they are in the common colour space, in units of
the error the colour test expects, with no mean or contrast taken out of a
tile (§ "The colour reading"); every other point, and every point with the
setting off, is read by ZNCC. The questions about it
that are still open are collected in
[masked-plane-normal-open-questions.md](../../drafts/masked-plane-normal-open-questions.md).

Builds on: [grown-plane-normal.md](grown-plane-normal.md), its first stage;
[../camera/image-warping.md](../camera/image-warping.md) § "Choosing the
sampler per view", the sampler its renders are drawn with.

## Why a second stage

The grown-plane normal fits exactly the patch. Its support is whatever size the
patch was given, often a few photograph pixels across, and its answer can
depend on the start and the reference view it picks. A wider support carries
more parallax and more texture, so it fixes the tilt more precisely, but only
where the wider area is one plane: a patch beside an edge, on a curved object
or in front of another surface sees other surfaces within three half-extents.
This step widens the support and decides, cell by cell, which parts of it are
on the plane, so that the other surfaces are left out of the fit rather than
pulling it. The decision is read from the photographs alone: a cell is a member
when the views agree on one height for it and that height is within its noise
of zero, or moves the widest view by less than a pixel.

The masked fit refines; it does not search. It usually moves within about 10°
of its start, though a run can turn further, so a far start needs the
grown-plane stage to bring it within reach, which is why that stage runs first
by default. Two things make a call continue from the patch's own frame and skip
that stage. One is the per-cell state an earlier call left at the same
placement, handed back: the frame is then a masked fit's answer, and run from
there the grown-plane normal can turn the patch outside the masked fit's reach
again, so that repeated calls do not return to one normal. The other is a
measured patch surface stated in the patch's own frame: a frame of the patch's
normal whose centre lies within the patch's own square. Where that surface
came from does not matter, whether a masked fit measured it, a hand turn was
committed over it, or another edit carried it into the point's frame: the
frame it is stated in is the one to continue from, so a committed hand turn is
kept rather than searched away. It needs no state, so it holds also over a
whole reconstruction, whose points keep none (§ "Why it is shaped this way").

## Rust API

In [bench/normal/masked_plane.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane.rs),
with its pieces under
[bench/normal/masked_plane/](../../../crates/sfmtool-core/src/bench/normal/masked_plane/),
re-exported from `sfmtool_core::bench`, with the signature every bench normal
step has ([bench/normal.rs](../../../crates/sfmtool-core/src/bench/normal.rs)).

```rust
pub fn masked_plane_normal(
    track: &EditableTrack,
    edited: &EditedReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &MaskedPlaneNormalOptions,
    progress: &Progress<'_>,
) -> Result<(EditableTrack, NormalReport), NormalError>;

/// The step's name, as Track View's entry shows it.
pub const MASKED_PLANE_NORMAL: &str = "Masked Plane Normal";

/// Where the step starts, what it reads and at what size. Everything else it
/// reads, classes and fits with is a constant, § Constants of the masked fit.
pub struct MaskedPlaneNormalOptions {
    pub start: MaskedPlaneStart,               // GrownPlaneFirst
    pub read_half_extents: f64,                // 3; at least 1
    pub cell_side: u32,                        // 8 samples; even, 2..=24
    pub colour_reading: bool,                  // false: every point read by ZNCC
    pub resolution: u32,                       // 24; 2..=1024
    pub warm_start: Option<MaskedPlaneState>,  // None; per-track state, not in the schema
    pub report_cell_positions: bool,           // false; fills MaskedPlaneFit::cell_positions, not in the schema
}

impl MaskedPlaneNormalOptions {
    pub fn check(&self) -> Result<(), NormalError>;   // BadMaskedPlaneOption(key)
    pub fn reading(&self) -> MaskedPlaneReading;      // what a state's cells depend on
}

pub enum MaskedPlaneStart { GrownPlaneFirst, Given }

pub enum MaskedPlaneCellClass { Member, Off, NoHeight, Unknown, Unseen }

pub enum MaskedPlaneOutcome {
    Converged, ConvergedReversal, ConvergedReadBack, // MaskedPlaneOutcome::converged()
    MaxRounds, TooFewCells, NoReference,
}

/// The per-cell state a call leaves, for a later call on the same patch.
pub struct MaskedPlaneState {
    pub half_extent: f64,
    pub spacing: f64,
    pub side: u32,
    pub cells_per_side: u32,
    pub classes: Vec<MaskedPlaneCellClass>,  // row-major
    pub heights: Vec<f64>,                   // half-extents, NaN unmeasured; reported only
    pub selected: Vec<bool>,                 // the cells the last round fitted
    pub reading: MaskedPlaneReading,         // the settings the cells were read with
}

impl MaskedPlaneState {
    /// The centre of cell `k`, row-major, on the read square, in patch
    /// half-extents from its centre: the patch's own square is -1 ..= 1.
    pub fn cell_centre_half_extents(&self, k: usize) -> Option<[f64; 2]>;
    /// The distance between neighbouring cells' centres, patch half-extents.
    pub fn cell_step_half_extents(&self) -> Option<f64>;
}

/// The settings that decide the grid and each cell's shift, height and class.
pub struct MaskedPlaneReading {
    pub read_half_extents: f64,
    pub cell_side: u32,
    pub colour_reading: bool,
    pub resolution: u32,
}

pub enum MaskedPlaneWarmStart { NotGiven, Used, Ignored(&'static str) }

/// Why the Grown Plane stage was skipped under GrownPlaneFirst.
pub enum MaskedPlaneSkipReason { PerCellState, MeasuredSurface }

/// What the step did, carried by NormalEstimate::MaskedPlane(Box<_>).
pub struct MaskedPlaneFit {
    pub start: MaskedPlaneStart,
    pub grown_plane: Option<Box<GrownPlaneSequence>>,  // the first stage's report
    pub grown_plane_skipped: Option<MaskedPlaneSkipReason>,  // None: it ran, or Given
    pub start_normal: [f64; 3],      // where the masked fit started
    pub reference: Option<usize>,    // observation the cells are cut from
    pub views: Vec<usize>,           // the observations read against it
    pub side: u32,                   // samples a side of the read square
    pub spacing: Option<f64>,        // scene units per sample; None: no view saw the plane
    pub cells_per_side: u32,
    pub outcome: MaskedPlaneOutcome,
    pub rounds: u32,                 // rounds that fitted a tilt
    pub steps_deg: Vec<f64>,         // the angle each of them stepped
    pub normal: [f64; 3],            // the answer, facing as the given normal
    pub masked_turn_deg: f64,        // from start_normal to normal
    pub sigma_weak_deg: Option<f64>, // the last fit's σ, weakest and strongest; None with no fit
    pub sigma_strong_deg: Option<f64>,
    pub chi2_per_dof: Option<f64>,   // None with no fit
    pub noise_scale: Option<f64>,    // None with no fit
    pub fit_views: usize,
    pub member_cells: usize,
    pub patch: Option<MaskedPlaneShares>, // class shares over the patch's square; None: the reference sees none of it
    pub read: Option<MaskedPlaneShares>,  // and over the read square
    pub renders: u32,
    pub samples: u64,
    pub warm_start: MaskedPlaneWarmStart,
    pub state: Option<MaskedPlaneState>,
    pub cell_positions: Option<Vec<Vec<[f32; 2]>>>,  // per view and cell, photograph px; None unless asked for
    pub cell_position_images: Option<Vec<u32>>,      // the image each of those rows is of; None where they are
    pub surface: Option<MaskedPlaneSurface>,         // what it measured of the patch surface
    pub colour_test: Option<MaskedPlaneColourTest>,  // how that surface's bits were decided
    pub read_by_colour: bool,          // the masked fit read the views by colour
    pub left_out: Vec<usize>,          // observations left out of the fit, flagged over the limit
    pub over_colour_limit: Vec<usize>, // observations flagged over the limit and not left out
}

/// Whether the value's colour test decided a measured surface's visibility bits.
pub enum MaskedPlaneColourTest { Applied, NotAvailable, PhotographsMissing }

pub struct MaskedPlaneShares { pub member: f64, pub off: f64, pub no_height: f64,
                               pub unknown: f64, pub mask: f64 }

/// A fit's cell positions, with what says which photographs and which grid
/// they are of. Borrowed from a fit, or stated by a caller that holds one
/// in another form.
pub struct MaskedPlaneCellPositions<'a> {
    pub images: &'a [u32],          // MaskedPlaneFit::cell_position_images
    pub cell_side: u32,             // the state's reading.cell_side
    pub cells_per_side: u32,        // MaskedPlaneFit::cells_per_side
    pub rows: &'a [Vec<[f32; 2]>],  // MaskedPlaneFit::cell_positions
}

impl MaskedPlaneFit {
    /// None for a fit that reported no cell positions.
    pub fn cell_positions_view(&self) -> Option<MaskedPlaneCellPositions<'_>>;
}

impl MaskedPlaneCellPositions<'_> {
    /// Where each view's photograph shows the place of the surface that row
    /// `row`'s photograph shows at `pixel`: one entry per row.
    pub fn at_pixel(&self, row: usize, pixel: [f64; 2]) -> Option<Vec<Option<[f64; 2]>>>;
}
```

`MaskedPlaneCellPositions` is in
[bench/normal/masked_plane/positions.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/positions.rs).

### Why it is shaped this way

- **The signature is every normal step's**, so the bench, the viewer's
  background task, the wire and `refine_normals` call it as they call the
  others, and its refusals are `NormalError`'s: a track at the cluster stage,
  one with no patch, a point at infinity (`NormalError::AtInfinity`, before any
  photograph is read, as every normal step refuses it, since a direction has
  no plane through it to read), fewer than two `in` observations, too few
  views, an observation whose image has no view, and settings
  `MaskedPlaneNormalOptions::check` refuses, named as
  `NormalError::BadMaskedPlaneOption` with the setting's key: one outside the
  range its schema states, or an odd `cell_side`.
- **The settings are where to start, what to read and at what size**, which a
  caller can choose from the patch it has: a normal that is already near, a
  square kept inside a narrow surface, cells for its texture's scale, the
  colour reading, and the size of the bitmap it wants.
  `MaskedPlaneNormalOptions` derives `Params`, which gives it a schema, JSON
  conversion and range checks ([params.md](../../params.md)).
- **One resolution serves both stages.** `resolution` is the samples along one
  side of the patch where the reconstruction stores no patch bitmaps. It sets
  the Grown Plane stage's patch resolution, the bitmap the step closes with and
  the tiles each view is read back on, and the cap on the read square's side
  (§ [The read square and its cells](#the-read-square-and-its-cells)). A
  reconstruction that stores patch bitmaps is rendered and read back at their
  resolution, and the cap still follows the setting.
- **The Grown Plane stage is inside the step**, not a call the caller makes
  first, so one press, one version and one Action Log row cover both, and the
  track is turned once, from the normal it was given to the answer. Its whole
  report is kept in `grown_plane`. `MaskedPlaneStart::Given` runs the masked fit
  alone from the patch's own normal, for a caller whose normal is already near,
  or was found by another step: the stage runs Grown Plane Normal at its own
  constants, so a caller that wants another start runs a step of its choice
  first and then this one at `Given`.
- **Where each photograph shows each cell is reported only when asked for.**
  `MaskedPlaneNormalOptions::report_cell_positions` fills
  `MaskedPlaneFit::cell_positions`
  (§ [The cells' positions in the photographs](#the-cells-positions-in-the-photographs)),
  for a caller that places something beside the patch from what the views
  matched there, or draws the cells where the photographs show them, as the
  viewer's Track View does for a bench track
  ([../../gui/track-view.md](../../gui/track-view.md) § "The masked-plane
  cells"). It is off by default because of its size: two `f32` per cell
  and view, 78 KB for the 35 × 35 cells of the defaults' largest read square
  in eight views, six times the per-cell state, and up to 4 MB at the
  largest grid the settings allow, which a caller that runs the step over
  every point of a reconstruction would hold for each. Like `warm_start` it
  is not in the schema, so no form, wire tool or text form of the step sets
  it, and through `DynOp` it is always `false`: the positions are an array a
  caller's code reads, and the viewer's Action Log and the wire's results,
  which carry a report's values, carry neither it nor the state. A typed
  caller and the Python binding set it. It changes nothing else the step
  does or reports.
- **The positions are read at a place through a borrowed type of their
  own.** `MaskedPlaneCellPositions` holds the rows and the fields of the fit
  that say which images and which grid they are of, and
  `MaskedPlaneFit::cell_positions_view` borrows it from a fit. The steps
  that place keypoints from the positions, `translate_patch` and
  `translate_patch_to_pixel`
  ([editable-track.md](editable-track.md#placing-sizing-and-turning-by-hand)),
  take it and not the whole `MaskedPlaneFit`, because a caller can hold a
  fit in another form: the Python binding holds the report as a dict and
  states this type from four of its entries, where it could not state the
  Grown Plane stage's report and the rest of the fit. A place is named by a
  pixel of one view's photograph, `at_pixel(row, pixel)`, because that is
  what a caller has without the fit's geometry: a step that moves a patch
  has the pixel one observation's keypoint is carried to. The cells' grid
  lies on the plane of the last fitted round, which the report does not
  give and which after most endings is not the answer's plane
  (§ [The cells' positions in the photographs](#the-cells-positions-in-the-photographs)),
  so a place is not brought to the grid by projecting it onto a plane. It is
  found through the row of the view that names it
  (§ [Reading the positions at a place](#reading-the-positions-at-a-place)).
- **A row of positions is of an image, not of an observation's index.**
  `MaskedPlaneFit::cell_position_images` records the image of each row, and
  a reader matches a row to the observation in that image. `reference` and
  `views` are indexes into the track's observations as the step read it,
  and they stop naming the same photographs once an observation is removed
  or two are exchanged: a row read by its index would then be read for
  another photograph, and place a keypoint there that no check of the
  keypoints could reliably tell from a right one. A bench track holds at
  most one `in` observation in an image (`TrackEditError::ImageAlreadyIn`),
  and the fit reads only `in` observations, so an image names the
  observation a row is of. The images are their own field, set with the
  positions and left out of the schema as they are, and not a value of the
  report, so the op's values, the wire and the text form are unchanged.
- **The per-cell state is a value the caller holds**, not state in core.
  `MaskedPlaneState` is in the report, and `MaskedPlaneNormalOptions::warm_start`
  takes it back. A state is used only when it was laid for the patch's
  half-extent, its cells were read with the call's own settings and its grid is
  one the step lays; otherwise it is ignored and `MaskedPlaneWarmStart::Ignored`
  says why. The settings compared are `MaskedPlaneReading`, which the state
  carries: those that decide how the grid is laid and what shift, height and
  class a cell gets. `start` decides none of them and is not compared. Used, it fixes the grid, its
  classes continue the hysteresis in the first round, and its selected cells
  (less any the reference no longer sees) are the first round's fit; and under
  `GrownPlaneFirst` the Grown Plane stage is skipped, the masked fit starting
  from the given normal (`MaskedPlaneFit::grown_plane_skipped` is
  `MaskedPlaneSkipReason::PerCellState`, and the report sentence opens *Grown
  Plane skipped for the per-cell state given*). The step
  does not check that the state was read on this patch's placement; a caller
  that keeps states keeps that rule (the viewer hands a state out only while
  the track carries the patch frame the step left it at, § "The toolbar"
  of [../../gui/track-view.md](../../gui/track-view.md)). The placement
  includes the keypoints: a state's cells were read with each view at its
  keypoint (§ [Where a view is read](#where-a-view-is-read)), and the state
  records no keypoint, as it records no centre, pose or view, so the step
  cannot tell a state read at other keypoints from one read at these. Given
  such a state, the first round continues the hysteresis from classes read
  at the earlier keypoints and fits the cells selected then, and each later
  round classes the cells from its own reading. The state is held in
  memory only: no file format stores it, so no state read by a build that
  placed the views by projection is ever given to this one.
- **A measured patch surface in its own frame is continued from.** Under
  `GrownPlaneFirst`, with no state the step can use, the Grown Plane stage is
  also skipped where the track carries a measured patch surface stated against
  a frame whose normal is the patch's (within `SAME_NORMAL_RAD`, 10⁻⁵ radians:
  the stored frame's half-vectors are `f32`, whose rounding turns its normal
  by well under 10⁻⁶, and a step that turns the patch turns it by far more)
  and whose centre lies within the patch's own square of the patch's centre,
  along each of the patch's in-plane axes (`MaskedPlaneSkipReason::MeasuredSurface`;
  the report sentence opens *Grown Plane skipped for the measured patch
  surface*). The rule asks only that the surface be stated in the patch's own
  frame, not what produced it. A reconstruction states every point's surface
  in the point's own frame: a masked fit's, a hand turn's that was committed,
  or one an edit such as a refit, a bundle adjustment or new half-vectors
  carried into the new frame. Every normal step but this one leaves the flat
  square, unmeasured, so such a point continues from its frame. On the bench,
  a step that turns the patch, or slides it out of its own square, leaves the
  surface stated against the frame before it until a commit carries it into
  the new one, so until then the patch runs the Grown Plane stage first; a Fit,
  which keeps the axes and moves the centre a little, keeps the surface in the
  patch's own frame. A centre within the patch's own square keeps that square
  within the read square three half-extents to a side-half. The masked fit
  then starts from the patch's frame with no state: its first round reads the
  cells afresh, with no hysteresis, on a grid laid for the patch as it now
  stands. A patch holding an unmeasured surface runs the Grown Plane stage
  first. The rule is the step's own, so a viewer press, a Python call and
  `refine_normals` over a reconstruction whose points hold measured surfaces
  follow it alike.
- **The colour reading is a setting, off by default.**
  `MaskedPlaneNormalOptions::colour_reading` turns it on (§ "The colour
  reading"). Measured on calibrated copies of four inputs, it measured 6% to
  20% fewer surfaces than the ZNCC reading (with a pixel at `0` clipped; 3% to
  19% on four ground truths without that), explained held-out views about
  as well on the points both measure, was less stable when a view was
  taken out, and took 1.8 to 3 times the step's time
  ([masked-plane-colour-rule-measurements.md § The fit read by colour](masked-plane-colour-rule-measurements.md#the-fit-read-by-colour)).
  So the step reads by ZNCC by default, and the colour reading is there to
  be studied. The setting chooses the masked fit's reading, the texels'
  membership and the rule for a view over the limit, which go together; it
  does not choose the visibility bits' rule, and the colour rule decides a
  calibrated view's bits with the setting on or off (§ "The colour rule").
  Off, the step gives what it gave before the colour reading was built, to
  the bit. `refine_normals` and `fill_surface_gaps` take it in the
  `MaskedPlaneNormalOptions` they carry. It is the op's param
  `colour_reading`, which Python's `refine_normals`, `sfm xform
  --refine-normals` and the wire's `refine_all_normals` and
  `fit_bench_track_normal` take with the op's others; `fill_surface_gaps`'
  binding and `--fill-surface-gaps` take it as `colour_reading`. The viewer
  runs the step at its defaults
  (Track View's press, *Refine All Normals ▸ Masked Plane*, *Fill Surface
  Gaps* and its wire tool), so there it reads by ZNCC.
- **The colour test is the value's, not an option.** Where the step
  measures a surface it decides a calibrated image's visibility bits by
  colour, against a bar read from the whole reconstruction (§ "The colour
  rule"), and under the colour reading it reads a point by colour with the
  same test where the test judges every view it reads of it (§ "The colour
  reading"). The step takes one track, so it reads that bar from the base of
  the `EditedReconstruction` it is given and the base keeps it
  (`EditedReconstruction::base_colour_test`, in
  [reconstruction/edited.rs](../../../crates/sfmtool-core/src/reconstruction/edited.rs),
  as the base keeps its reprojection noise level). No caller passes it and
  the signature stays every normal step's. Where the base's colour model
  stores the test its calibration read, the step takes it from there and
  reads no photograph for it, so a caller that decodes only the track's own
  images reads the point and applies the test as a run over the
  reconstruction does. Where it stores none (a file older than `.sfmr`
  version 21, or a calibration that read none), reading it takes the
  photograph of every image a point of the base observes, which such a
  caller does not give; the step then reads the point by ZNCC, decides every
  view's bits by cell shift, and its report says so
  (`MaskedPlaneFit::read_by_colour` is `false`, and `colour_test` is
  `MaskedPlaneColourTest::PhotographsMissing`), so the plane, the surface
  and the bits of one point can differ between such a call and a run over
  the reconstruction.
- **The report says what the mask found**, not only the normal: the class
  shares over the patch's own square and over the whole read square. A mask
  share of the patch well under one says the patch holds more than one plane;
  a large `off` share says it holds several surfaces or curves.

### Example

```rust
use sfmtool_core::bench::{masked_plane_normal, MaskedPlaneNormalOptions};
use sfmtool_core::camera::sampler::RegionPool;
use sfmtool_core::progress::Progress;

let (turned, report) = masked_plane_normal(
    &track,
    &edited,
    &views,
    &RegionPool::for_kernel_call(),
    &MaskedPlaneNormalOptions::default(),
    &Progress::none(),
)?;
// "Grown Plane turned 4.9°, then masked fit converged after 6 rounds;
//  σ 0.58° weakest, 0.53° strongest; 297 member cells, mask 86% of the patch,
//  8% of it off the plane, masked turn 8.6°, turned 3.7°, …"
println!("{report}");
```

### Python binding

`sfmtool.bench.masked_plane_normal(track, edited, images, *, start="grown_plane",
warm_start=None, …)` takes every option above as a keyword of the same name
(`start` as `"grown_plane"` or `"given"`). Settings are checked before the photographs are decoded. It returns `(EditableTrack,
report)`, the report's `estimate` with `kind` `"masked_plane"` and every field
of `MaskedPlaneFit`, the Grown Plane stage's estimate dict under `grown_plane`,
the classes as words (`"member"`, `"off"`, `"no_height"`, `"unknown"`,
`"unseen"`), `grown_plane_skipped` as `"per_cell_state"`, `"measured_surface"`
or `None`, and `state` as a dict that `warm_start` takes back, whose `reading`
dict holds the settings its cells were read with. A refusal raises
`ValueError`. `report_cell_positions=True` adds `cell_positions` to the
estimate, a `float32` array of shape `(1 + len(views), cells_per_side ** 2,
2)` with `[nan, nan]` for a cell with no match in a view
(§ [The cells' positions in the photographs](#the-cells-positions-in-the-photographs)),
and `cell_position_images`, the list of the image each row is of;
both are `None` otherwise. An estimate that holds the positions is what
`sfmtool.bench.translate_patch` and `translate_patch_to_pixel` take back as
`masked_plane_fit`, to place the moved patch's keypoints from
([editable-track.md](editable-track.md#python-bindings)); they read its
`cell_positions`, `cell_position_images` and `cells_per_side`, and
the `cell_side` of its `state`'s `reading`. The report's `surface` and
`included_texels` say what the step
measured of the patch surface (§ "The measured patch surface"), both `None`
over a reconstruction that holds none, and the returned track's
`patch_surface` holds it. `colour_reading=True` sets the colour reading,
`False` by default. No keyword sets the colour rule: it follows the colour
model of `edited`'s base, the first call over a base whose model calibrates
an image and stores no colour test, that measures a surface or reads by
colour, reads that base's colour test before it returns, and the report's
`colour_test` is `"applied"`, `"not_available"` or `"photographs_missing"`,
or `None` where no surface was measured (§ "The colour rule").
`read_by_colour` is `True` where the masked fit read the point by colour,
and `left_out` and `over_colour_limit` list observation indexes (§ "The
colour reading"); with `colour_reading=False` they are `False` and empty.
See
[crates/sfmtool-py/src/bench/masked_plane_normal.rs](../../../crates/sfmtool-py/src/bench/masked_plane_normal.rs).

## Theory

### The views

The views read are the track's `in` observations, the first of each image, any
other row left unread. Up to `MAX_VIEWS` are chosen: first the
one nearest the mean viewing direction from the patch's centre, which is the
**reference**, then repeatedly the one farthest in angle from those chosen,
ties to the earlier observation. Spreading the views apart in angle spreads
their parallax directions, which is what fixes a height. A view more than
`MAX_VIEW_ANGLE_DEG` from a round's plane is not rendered in that round; a
round whose reference is not rendered ends the fit (`NoReference`).

### Where a view is read

A keypoint marks where its photograph sees the patch's centre
([editable-track.md](editable-track.md) § "Placing, sizing and turning by
hand", and the **keypoint** entry of [../../GLOSSARY.md](../../GLOSSARY.md)). Where a view's keypoint is
not at the projection of the centre, that photograph sees the patch slid
across its line of sight until its centre is on the keypoint's ray, at `q_k`,
the point where that ray meets the plane through the centre that faces the
camera. Every view the step reads is read on that **slid patch**
(`OrientedPatch::seen_at_keypoint`): the round's read square, moved so that
its centre is at `q_k`, is the square view `k` is rendered through. The
reference view has a keypoint and is read at it like the others. The slide
moves the centre alone, by an amount that depends on the centre, the camera
and the keypoint and not on the plane, so `q_k` is one point through every
round, each round turns view `k`'s square about `q_k`, and the slid squares
are parallel copies of one square with one normal, one pair of axes and one
sample spacing. A keypoint any distance from the projection is carried into
the fit this way; nothing has to find the view's content again.

The keypoints are the track's as the step is given it: the Grown Plane
stage moves none, and neither does the masked fit.

What is read at the slid patch of each view:

- **its crop** of the read square, by ZNCC and by colour alike (the colour
  reading takes the same render into the common colour space), in the
  rounds and in the surface's reading over every `in` view;
- **its angle to the round's plane**, which `MAX_VIEW_ANGLE_DEG` and the
  surface's continuity rule read, and whether the plane projects into its
  camera there: both are taken from the camera's centre to `q_k`;
- **its pixel size on the patch**, from which the read square's sample
  spacing is laid (§ [The read square and its cells](#the-read-square-and-its-cells)):
  the square facing the view is put at `q_k`;
- **its parallax**: the ray slope of view `k` at a cell is taken at the
  cell's place on view `k`'s slid square (§ [One cell in one view](#one-cell-in-one-view)).

The Grown Plane stage, the texel renders that decide the surface's
membership, the colour rule's renders and the reading the step ends with
read each view at its keypoint by the same slid patch
([grown-plane-normal.md](grown-plane-normal.md), § "Which texels are the
surface", § "The colour rule"), so from its first stage to the rows it
writes the step reads one square per view.

What is not read there:

- **The choice of views and of the reference**, and the mean viewing
  direction that says which way the plane faces, read each camera's
  direction from the patch's centre. They decide which views are read and
  not where a view is read, a direction a few degrees off chooses views as
  well spread, and directions taken from the slid patches would let the
  keypoints' noise decide between two views at equal angles.
- **The read square's axes** come from the reference camera's up direction,
  which is a direction and has no place.
- **The first two visibility rules** (§ "Visibility bits") test the stored
  surface where the frame puts it, through each camera's pose, as
  `surface_seen_texels` does for every reader of a stored surface.

**A view with no keypoint**, or whose keypoint's ray gives no slid patch (a
ray at or past a right angle to the line of sight, or a camera at the
centre), is read on the square as it stands, at the centre's projection.
That is what `seen_at_keypoint` gives such a view everywhere a tile is cut,
the surface's texel renders included, so the fit and the surface read the
view through one square. The view stays in `MaskedPlaneFit::views`, and its
offset search (§ [One cell in one view](#one-cell-in-one-view)) finds its
content where the pose puts it within that search's reach. Where the pose is
further off, its cells are not measured and it gives the fit nothing. The
Grown Plane stage leaves such a view out instead
([grown-plane-normal.md](grown-plane-normal.md)), because it has no search
to find the view's shift with.

**Where every keypoint is at the projection of the centre** the slid
squares are the square as it stands, and the fit is what it is with the
views read at the projections.

**What the poses decide.** A keypoint says where a photograph shows the
point, and the poses say how the views stand to one another. The normal the
step gives is the one that fits both as they are, so it is estimated against
the poses the reconstruction holds and changes as they do: a keypoint
localization places the keypoints against the patch as the step turned it
([patch-keypoint-localization.md](../patch/patch-keypoint-localization.md)),
a later pose refinement fits the poses to those keypoints, the next normal
is estimated through the refined poses, and the normals and the poses
improve each other in turns. The step moves no camera (§ "Non-goals"). The
poses are read in three places:

- The slid square stands at the centre's distance from the camera, in the
  plane facing it. Where the photograph was taken from a camera displaced
  across its line of sight from its pose, the photographed surface is nearer
  along the keypoint's ray by `tan² α` of that distance, `α` the angle at the
  camera between the keypoint's ray and the line to the centre. The view's
  render differs in scale by that share: 0.2% for a keypoint 70 px from the
  projection at a focal length of 1,600 px, 9% for 60 px at 200 px.
- A pose whose camera is turned by `θ` from the one the photograph was taken
  with renders the plane as the true camera would render a plane turned by
  `θ` about the camera, so that view's render differs from the reference's
  by more than a shift, and the view moves the tilt fit: the normal is the
  one that fits the turned pose.
- The parallax of a cell is computed from the poses' camera centres
  (§ [One cell in one view](#one-cell-in-one-view)), so the baseline between
  two poses scales the heights the cells are given and decides which cells
  are off the plane.

So a pose that puts its camera in the wrong place across its line of sight
leaves the normal where right poses put it, to the scale above (the
wrong-pose test, § "Testing"), and a pose that is turned, or that changes
the directions between the cameras, changes the normal.

**A keypoint that is not where its photograph shows the point.** The step
takes the keypoints as right. It cannot tell a keypoint that is off from a
pose that projects the point in the wrong place: either way the view is read
at the keypoint. Where the pose is right and view `k`'s keypoint is off by
the angle `α` at the camera, the slid square stands off the round's plane by
`a_k · n`, with `a_k = q_k − c` and `n` the plane's normal, so the view's
render of the plane differs in scale by at most `tan α · tan θ`, `θ` the
view's angle to the normal, to first order in `α`, and the fit's normal
turns with it. On the plane of the tests through right poses, with the
patch 25 px wide at a
focal length of 200 px, every keypoint 1 px from its projection, each in
another direction, leaves the fit 0.11° off the plane, where keypoints at
the projections leave 0.03° (§ "Testing"). The fit's σ does not include a
keypoint's error. Before the step read keypoints, a keypoint's error did
not reach the fit.

### The read square and its cells

The read square is centred on the patch's centre, `read_half_extents` patch
half-extents to a side-half, and each view reads it slid onto that view's
keypoint (§ [Where a view is read](#where-a-view-is-read)). Its sample spacing is set once per call, at about
one photograph pixel of the finest view: `finest` is the largest half-size of
the patch over every `in` view, each measured on a square of the patch's
half-extent facing that view at the centre of its slid patch (the square root of the area its half-vectors span
in the photograph), and the square is `2 · read_half_extents · finest` samples a
side, made even and kept between `MIN_READ_SAMPLES` and a cap. The cap is twice
the patch resolution over the read square: a patch of `resolution` samples a
side, read over `read_half_extents` patch widths, gives `2 · resolution ·
read_half_extents`, rounded and made even, which is `2 · 24 · 3 = 144` at the
defaults. It is held between `MIN_READ_SAMPLES` (48) and the lesser of 1,024
samples (`MAX_READ_SAMPLES`), which bounds the memory of the views' crops, and
128 cells' sides (`MAX_CELL_SIDES_READ`), which bounds the cells at 255 a side.
A patch the finest view sees at more photograph pixels than the cap is read at
it, coarser than the photograph but at no more than twice the patch's own
resolution; a smaller one is read at the photograph's resolution, never finer,
save at the least side of `MIN_READ_SAMPLES`. A square too wide for the two
upper bounds is not refused: the photographs are read more coarsely, below
`resolution` samples a patch width once `read_half_extents` is over 1,024 /
`resolution` (about 43 at the default), or over 128 · `cell_side` / `resolution`
for a cell under 8 samples. Fewer cells then lie on the patch, and past some
width none that can be fitted does: the fit stops before its first step, the
patch is left at the Grown Plane stage's normal, and the report says so. The
widest `cell_side`, 24, still gives the smallest square two cells' sides. In a
reconstruction that stores patch bitmaps the cap follows the setting, not the
bitmaps' resolution. The square's axes on each round's plane are the reference
camera's up direction projected onto the plane and that direction crossed with
the normal, so that every round reads the same cells of the plane's own frame
whatever the start's in-plane turn.

Each view is rendered onto the round's plane as an oriented patch with the
square's frame, slid onto the view's keypoint, through the view's camera model
([camera/warp_map.rs](../../../crates/sfmtool-core/src/camera/warp_map.rs)), so
lens distortion, a fisheye's included, is taken out and each render shows the
photograph as it would look on that plane. All the views share one grid, so a
shift is in one unit across them, and a sample of the grid is the same place
of the patch in every view: so many samples from the centre, which each view
puts at its own keypoint. Where the plane is right, the views' renders
of the surface on it line up, and what displacement is left measures a height
off the plane.

The square is cut into cells of `cell_side` samples, half a cell apart, so
each cell shares half its samples with each neighbour. Each view is rendered
over the square and a margin wide enough for its own offset search and the
cells' search.

### One cell in one view

Each view is first moved by its own offset: the central third of the
reference's patch square is searched for in the view's render, and its best
whole shift refined along each axis by a parabola. Both renders are at their
views' keypoints, so the offset is only what the keypoints leave: how far
the view's keypoint is from the place in its photograph that shows what the
reference's keypoint marks, with what the slid square's distance from the
camera leaves at the centre (§ [Where a view is read](#where-a-view-is-read)).
The search reaches `max(side / 12, 3)` samples, a quarter of the patch's
width at the default read square. That is a bound on how far apart two
keypoints may put the same surface, not on how far a pose may project the
centre from a keypoint: a view whose keypoint is off its content by more
has few cells measured, as the grown-plane normal leaves out a view whose
keypoint is off by more than its growth recovers. Then
each cell's template from the reference is searched for in the moved render,
every whole shift within `CELL_REACH` samples scored by zero-normalised cross
correlation (ZNCC) from summed-area tables, the best refined along each axis on
its own by a parabola through it and its two neighbours on that axis. A peak
elongated along an edge has an ill-conditioned joint quadratic whose solution,
clamped, leaves the edge; the per-axis parabola across the edge stays on it. A
cell is measured in a view where the best whole shift is inside the search
bound and its ZNCC is at least `MIN_VIEW_ZNCC`.

A measured cell's **information** about its shift is the reference's structure
tensor over the cell (the sum of `∇I ∇Iᵀ` over its samples, `∇I` the grey's
central differences) with the noise's share taken out, divided by the residual
variance of the match, `max(2 (1 − ZNCC) · var, σ_ref² + σ_view²)`, where `var`
is the reference's grey variance over the cell and each σ a render's noise by
Immerkaer's estimator. The information is floored so that no direction claims a
shift more precise than `SHIFT_FLOOR_SAMPLES`: each eigenvalue `λ` becomes `λ /
(1 + f² λ)`, `f` the floor, which adds `f²` to the variance along every
direction. The noise's share is a threshold taken from both eigenvalues of the
tensor, and an eigenvalue below zero is set to zero. A texture of stripes
informs the cell's shift across the stripes and not along them, so a cell over
stripes constrains its height only through the views whose parallax crosses the
stripes.

The **parallax** of a cell in a view is how far its content moves in that
view's render, relative to the reference's, per scene unit of height above the
plane: the difference of the two cameras' in-plane ray slopes at the cell,
each slope taken where its view reads the cell, at the cell's place on that
view's slid square. With `a_k = q_k − c` the move of view `k`'s slid square
from the centre `c`, the ray of view `k` at the cell whose place on the
round's plane is `p` runs from `p + a_k` to the camera's centre `C_k`, which
is the ray from `p` to `C_k − a_k`; the code keeps `C_k − a_k` per view.
Where the keypoints are at the projections every `a_k` is zero and the
slopes are those at `p`.

### One height per cell

Each view's measured shifts are first recentred on their median over the
patch's own cells (at least three), since the plane predicts the same shift
everywhere on it and the median takes out what remains of the view's offset
after its keypoint and its offset search.
Each cell's height `h` is then the weighted least-squares fit of
`e_k = h · b_k` over the views `k` that measured it, `e_k` the recentred shift,
`b_k` the parallax and the weight the information; its σ is `1 / √(Σ bᵀ W b)`,
and its χ² per degree of freedom reads how well one height fits every view.
The χ² of the patch's own central cells sets a noise scale, the square root of
their median, at least 1, by which every cell's σ is inflated and its χ²
deflated: renders carry more correlated error than white noise, and the
central cells, on the patch, measure how much.

### The classes and the mask

Each cell is in one class:

- **unseen**: less than `MIN_CELL_COVERAGE` of the reference's render over it is
  on the photograph;
- **unknown**: no view gave it information, or its height's σ is over
  `MAX_HEIGHT_SIGMA` half-extents: too little texture or baseline to say;
- **no height**: its χ² per degree of freedom is over `MAX_CHI2`;
- **off**: its height is over `HEIGHT_SIGMAS` σ from zero and moves the widest
  view by more than `OFF_PARALLAX_PX` photograph pixels;
- **member**: otherwise.

Each bar is moved by the cell's class at the round before, by
`HYSTERESIS_SIGMAS`: a member stays a member until its height clears the bar by
that many σ, an off cell stays off until it falls that far under it, and the χ²
bar is scaled by `(HEIGHT_SIGMAS + HYSTERESIS_SIGMAS) / HEIGHT_SIGMAS` either
way. Without it a cell near a bar flips at every round and the fit chases it.

The **mask** is the member cells 4-connected to a member in the central half of
the patch's square (or, with none there, to the member nearest the centre within
one half-extent), and the unknown cells they enclose: those in a hole of that
region that touches no edge of the read square. A member cut off from the
centre is another surface at the plane's height, and an unknown cell inside
the region is taken as on it.

### The tilt fit

The tilt `g` is a height gradient along the square's axes: the plane's normal
`n` becomes `n − g_x x − g_y y`, normalised. Each view `k` and each member cell
of the mask at in-plane position `p` gives two equations,
`e_k(p) = o_k + (g · p) b_k(p)`: the recentred shift is the view's remaining
offset `o_k` plus the parallax of the height the tilted plane puts the cell at.
`p` is the cell's position from the read square's centre, which each view
reads at its own slid centre `q_k`. A tilt turns every view's slid square
about its own `q_k`, so it puts the cell at the height `g · p` in every view,
and the slide adds no term to the model: a track whose keypoints are at the
projections is fitted as it is at the projections, and one whose keypoints
are off them is fitted with the same equations about each view's `q_k`.
The unknowns are `g` and every view's offset. Each row is weighted by the
cell's information over `OVERLAP` times the noise scale squared (neighbouring
cells share samples, so their information is not independent) and reweighted
by Huber's rule on its whitened residual with constant `HUBER`, for
`FIT_ITERATIONS` passes. The tilt's covariance is the inverse of the Schur
complement of the normal matrix with the offsets eliminated, the grown-plane
normal's `schur_tilt`, inflated by the fit's χ² per degree of freedom where
that is over 1. Fewer than four member cells in the mask fit nothing
(`TooFewCells`).

### The rounds

Each round reads the current plane, classes the cells, fits the tilt and takes
a step of `DAMPING` of the fitted tilt, shortened to `MAX_STEP_DEG` where it is
longer. A damped step is taken because the classes change with the plane: a
full step onto a plane fitted to the last round's mask can land where another
mask holds.

- **The read-back.** The next round first reads the cells the step was fitted
  to at the new plane. Where their mean match at the plane, their ZNCC at
  zero shift, falls by more than
  `READ_BACK_DROP`, the step is halved, up to `MAX_STEP_HALVINGS` times, and
  then the plane before the step is kept (`ConvergedReadBack`).
- **Converged.** A round whose fitted tilt is under `CONVERGED_DEG` takes that
  whole tilt and ends (`Converged`).
- **A reversal.** A step that turns back against the one before and is under
  `REVERSAL_SIGMAS` times the tilt's σ along it ends at the middle of the swing
  (`ConvergedReversal`): the fit is oscillating within its own precision.
- **The round limit.** After `MAX_ROUNDS` rounds the fit ends where the last
  step left it (`MaxRounds`).

`TooFewCells` and `NoReference` keep the start of the round, which in the first
round is the Grown Plane stage's answer. A track of two views is read as any
other, with one view against the reference: the tilt is fixed by the height
varying across the square along that view's parallax and both axes, so it
converges, or stops with one of these reasons and keeps Grown Plane's answer.

### The cells' positions in the photographs

With `MaskedPlaneNormalOptions::report_cell_positions`, the report's
`cell_positions` says where each view of the fit shows each cell of the read
square in its photograph. It holds one row per view, the reference's first
and then those of `MaskedPlaneFit::views` in their order, and in each row one
`[x, y]` per cell, row-major as the state's classes are, in photograph pixels
in the convention of the track's keypoints.

- **Which round.** The positions are read in the last round that fitted a
  tilt, which is the round the report's `state` takes its classes and heights
  from, on that round's plane. After `ConvergedReadBack` that plane is the
  answer's; after every other ending the answer is that plane moved by the
  ending's last step, which is at most that round's fitted tilt (a damped or
  halved step, the whole tilt after `Converged`, half the damped step after
  `ConvergedReversal`). A fit that fitted no round reports no positions, as
  it reports no state.
- **Which views.** The views the masked fit chose (§ [The views](#the-views)),
  in the last pass where a pass left a view out
  (§ [The colour reading](#the-colour-reading)). The surface's reading of
  every `in` view gives no positions.
- **The reference's position of a cell** is where the cell's centre projects
  through the reference's camera: the centre's place on the round's read
  square slid onto the reference's keypoint
  (§ [Where a view is read](#where-a-view-is-read)). It is given for every
  cell whose centre projects into the camera's model, on the photograph or
  off it; the class `unseen` says which cells the reference's photograph does
  not hold.
- **Another view's position of a cell** is where that view's photograph
  holds what the reference's holds at the cell. The cell's centre is moved,
  on the view's crop, by the view's offset and by the cell's shift beyond
  it (§ [One cell in one view](#one-cell-in-one-view)), each as it was
  measured, before the recentring on a median that the heights use. That
  place on the read square slid onto the view's keypoint is projected through
  the view's camera, which gives the pixel the view's render read there (to
  within the 0.02 px by which a fisheye's or a panorama's render grid is
  interpolated). The slide puts the square where the view's keypoint says its
  photograph shows the centre, the offset moves it to where the reference's
  content was found, and the shift moves each cell to where its own content
  was found. So a position is a place in the photograph that was matched,
  and it does not depend on the pose projecting that place rightly: under a
  pose that projects the point 60 px from its keypoint, the positions are
  still where the photograph shows the cells. A cell off the plane has its
  shift in its position, so its positions follow the surface and not the
  plane.
- **A view with no keypoint**, or whose keypoint's ray gives no slid patch,
  has its positions on the square as it stands, at the centre's projection,
  moved by its offset and the cells' shifts
  (§ [Where a view is read](#where-a-view-is-read)).
- **No match** is `[NaN, NaN]`. A cell has no match in a view where its
  shift was not measured there in that round (the reference's cell has a
  sample off the photograph or no texture, the best shift lies on the search
  bound, or its match is under `MIN_VIEW_ZNCC`, or under the colour test's
  bar where the point is read by colour), where the view was not rendered in
  that round (`MAX_VIEW_ANGLE_DEG`), which leaves its whole row without a
  match, and where the place does not project into the camera's model. A
  match is one cell's, of `cell_side` samples: among cells of repeating
  texture some match at a wrong shift within the search's reach, as they do
  in the fit, and a reader that needs one place per view from many cells
  takes a robust summary of them.

A cell's positions across the views that matched it are sightings of one
place of the surface, the one the reference's photograph shows at the cell.
The step only reports them: it writes no keypoint from them. A translation
of the patch that is given them writes the moved patch's keypoints from them
([editable-track.md](editable-track.md#placing-sizing-and-turning-by-hand)),
by the reading below.

### Reading the positions at a place

`MaskedPlaneCellPositions::at_pixel(row, pixel)` answers, for each view of
the fit, where its photograph shows the place of the surface that the
photograph of row `row` shows at `pixel`. The answer has one entry per row,
in photograph pixels as a keypoint is, and row `row`'s own entry is `pixel`.

**A row is a map from the grid to a photograph.** A place of the grid is
counted in cell steps, the half cell from one cell to the next, along the
grid's columns and its rows from the first cell. The reference's row is the
projection of the cells' centres, and has every cell whose centre projects
into its camera's model. Another view's row is
that view's matches: it has gaps, and among cells of repeating texture some
of its matches are at a wrong shift.

**No plane is assumed.** The place is found on the grid through the row of
the view that names it, and every other row is read at that grid place. The
reading uses no camera, no pose and no plane: not the plane the cells were
laid on, which the report does not give, and not the answer's. What the
reference's photograph shows at a cell is one place of the surface whatever
plane the cell was laid on, so two rows read at one grid place are two
sightings of one place of the surface.

**A row's estimate at a place** is a straight-line fit, by least squares, of
photograph position against grid place, to the cells that row matched
within `WINDOW_STEPS` cell steps of the place along each axis: at most the
25 cells of a five by five block, which at the default cell is 16 samples
between its outer cells' centres, a third of a patch's width at the cap on
the read square. Over that span a surface a patch can be laid on is near a
plane and a camera's projection near a straight-line map, and the fit gives
both the position at the place, between cells, and the position's change
per cell step, which finding the place uses. Where a crease of the surface
crosses the block, the straight fit rounds it, and a place within the block
of a crease is read less well than a keypoint is carried there on the
crease's near side, where the surface is still the patch's plane: on a fold
of 8 degrees, at a place 0.1 patch half-extents short of the fold, the
placed keypoints are up to 0.26 px from where the photographs show the
place and the carried ones up to 0.04 px. Past the fold the carried ones
are 1 to 1.5 px off and the placed ones under 0.1 px.

**A cell matched in the wrong place is left out.** After a fit, each cell
of the block is given its distance from the fit, in pixels. A cell is left
out where that distance is over `REJECT_MEDIANS` times the median distance
of the cells in the fit (the median of
[`sfmtool_core::numeric`](../numeric.md)) and over `REJECT_FLOOR_SAMPLES`
of a sample, taken in the row's own pixels from the fit's change per step.
The fit is then repeated on the cells kept, up to `REJECT_PASSES` times and
until the set no longer changes; every cell of the block is judged at each
pass, so a cell that a first fit left out because a wrong match pulled that
fit can come back. Right matches scatter about the fit by some hundredths
to tenths of a sample, and a cell matched at a wrong shift is off by a
sample or more, up to `CELL_REACH`. Three medians is 3.5 σ of the right
matches' scatter along one axis (the median distance of noise of σ along
each of two axes is 1.18 σ), and the floor keeps positions that fit to
rounding, as the reference's do, from leaving one another out. One wrong
cell among eight or more moves the first fit by a share of its own error,
so it stays the cell furthest from that fit.

**A row has no estimate at a place** where:

- fewer than `MIN_CELLS` cells are in the fit. Eight cells of a five by
  five block cannot lie on one line, so the fit has a change per step along
  both axes, and their 16 equations over the fit's six numbers leave ten
  to find a wrong match by;
- the mean grid place of the cells in the fit is over `MAX_MEAN_STEPS` cell
  steps from the place. The cells then lie to one side of the place, and
  the estimate would be the fit carried beyond its cells;
- the fit's change per cell step spans under `MIN_STEP_PX` of the
  photograph, as the square root of the area that one step along each axis
  of the grid spans. The cells about the place then lie on one point or on
  one line of the photograph, to within what a shift is measured to, and
  say nothing of where the place is. The step's own rows do not do this: a
  view's matched cells are spread as its photograph shows the square. Rows
  a caller states can, and a row of one repeated value would otherwise put
  every keypoint read from it at that value.

So a place outside the read square has no estimate in any row: past the
outer cells' centres by more than half a cell step where the place lies
midway between two cells along the edge, and by more than 0.37 of a step
where it lies just beside a cell's centre along the edge, the cells within
two steps of it lie to one side. A place in a part of the square where a
view matched too few cells has none in that view's row, and a view that was
not rendered in the round, whose row is all `[NaN, NaN]`, has none anywhere.

**Finding the place.** The search starts at the cell of row `row` whose
position is nearest `pixel`, or, where that cell is on the grid's edge, at
the cell one in from it, since the cells about an edge cell lie to one
side of it. The row is estimated there, and the place is
moved by the grid step that, by the estimate's change per step, takes the
estimate onto `pixel`. That is repeated, at most `LOCATE_ITERATIONS` times,
until a step is under `LOCATED_STEPS` of a cell step. The whole answer is
`None` where row `row` has no estimate at a place the search reaches, or
the steps do not settle: `pixel` is then
not a place that row shows inside the read square with enough matched cells
about it. It is also `None` for a `row` past the last, a `pixel` that is
not finite, and rows that are not one per image, and at least one, of
`cells_per_side` squared cells with at least two cells a side. No input panics.

The reference's row has the cells of the whole read square, so it names any
place of it. Another view's row names a place only where that view matched the
cells about it, so a place named through such a row can have no answer where
the same place named through the reference's row has one.

**Cost and precision.** One call scans the naming row once and makes at most
`LOCATE_ITERATIONS` fits of that row and one of each other row, each of at
most 25 cells and three passes. The
arithmetic is `f64` over the stored `f32` positions: a fit solves from
differences of thousandths of a pixel between coordinates of hundreds or
thousands, which sums in `f32` would round away, and the fits are too few
for the wider type to cost anything.

| Constant | Value | Meaning |
|----------|-------|---------|
| `WINDOW_STEPS` | 2 cell steps | how far from a place a cell is read for it, along each axis |
| `MIN_CELLS` | 8 | the fewest cells an estimate is fitted to |
| `REJECT_MEDIANS` | 3 | a cell further from the fit than this many median distances is left out |
| `REJECT_FLOOR_SAMPLES` | 0.1 samples | and only where it is also this far from the fit |
| `REJECT_PASSES` | 3 | how many times the fit is repeated after leaving cells out |
| `MAX_MEAN_STEPS` | 1 cell step | the furthest the fitted cells' mean place may be from the place |
| `LOCATE_ITERATIONS` | 8 | the most steps taken to find a pixel's place on the grid; a limit that ends a search that does not settle, which no test needs at this value: the rows tested settle in two or three steps |
| `LOCATED_STEPS` | 0.001 cell steps | a place is found once a step is shorter than this |
| `MIN_STEP_PX` | 0.01 px | the least a row's positions may spread per cell step for the row to have an estimate |

The constants are in
[positions.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/positions.rs).

**Reading the positions for a track.** A step that places keypoints from
the positions first finds the observation each row is of
(`MaskedPlaneCellPositions::of_track`, which the bench's steps call): the
observation of the track in the row's image. A track can hold several
observations in one image, at most one of them `in`
([editable-track.md](editable-track.md)): the row is of the `in` one, as
the fit reads only `in` observations, or of the only one there where none
is `in`. A row whose image the track does not observe, or holds several
observations in with none `in`, is of no observation and places nothing.
So the track's
observations may have been reordered, removed or added since the fit, and
each observation left is still read from its own photograph's row.

The positions cannot be read for a track, and the step ignores them with
the reason, where:

- the rows are not one per image, each of `cells_per_side` squared cells,
  with at least two cells a side;
- two rows are of one image;
- two `in` observations of the track are in one image that a row names. A
  bench step does not make such a track, but a track is a value a caller
  can state, and the row is then of one of the two with nothing to say
  which.

**Which row names the place** is the step's to choose, among the rows that
are of an `in` observation with a keypoint. An `out` observation does not
name it: the bars or a person turned it `out`, so the track does not take
its keypoint for a sighting of the patch. It is still given its row and
placed, its verdict kept, since what its row says of the place does not
depend on its own keypoint. A translation takes the first row, the fit's
reference, where its observation can name the place, and otherwise chooses
among the other rows' observations by the rule of § [The views](#the-views)
for the reference, applied to those observations
([editable-track.md](editable-track.md#placing-sizing-and-turning-by-hand)
states the choice). Where no row's observation can name the place, the
translation ignores the positions, with a reason of its own.

The place is named by a keypoint, so the keypoints a step places are only
as right as the naming observation's carried keypoint: each is where its
photograph shows the place that one names, so an error of the naming
keypoint is an error of the same place in every placed keypoint. Only a
keypoint names it. An observation that has never been localized has
no keypoint, and what a move carries for it is the projection of the moved
centre through its pose, a pixel that is only as right as that pose. A
translation does not read the positions at that pixel, and an observation
the move leaves with no keypoint names no place either.

Nothing else of the track is compared. A position is a place in a
photograph, and the place a caller names is a pixel, so the positions stay
right however the track is changed after the fit: its patch turned, spun or
resized, its keypoints moved by a fit of the centre or by hand, the patch
moved. A patch moved far has its place outside the read square, where the
positions have no answer. The positions of one patch can so be read for a
patch beside it that observes the same images.

What the positions cannot say is whether an image index still names the
photograph it named. The images are indexes into the reconstruction the fit
read, so a caller that keeps positions across a step that renumbers that
reconstruction's images, as deleting an image does, keeps that rule, as it
does for a per-cell state.

### The colour reading

The sections above describe a point read by ZNCC, which is how the step
reads every point by default. Under
`MaskedPlaneNormalOptions::colour_reading`, where the reconstruction's
colour model calibrates the views, the step reads the point through the
colour model instead. The setting is off by default, for the figures
§ "Why it is shaped this way" gives. A diffuse surface has one colour
in every calibrated photograph, so the views are compared as they are:
each crop is taken into the common colour space and the two colours are
subtracted, with no mean, gain or contrast taken out of either crop, in
units of the error the colour test expects of two views of one surface
([../reconstruction/clear-inconsistent-colour.md § The statistic](../reconstruction/clear-inconsistent-colour.md#the-statistic)).
The normalisation of ZNCC exists to compensate for photographs whose
colours are not consistent, and the colour model is what makes them so.

- **Which points.** Under the setting, a point is read by colour where the
  value's colour test is to hand (§ "The colour rule", the answer
  `Applied`) and judges the image of every view the step reads of the
  point: the `in`
  observations, the first of each image, less the views left out (below),
  where there are at least two. One view of an image the test does not
  judge, and every reading of the point is by ZNCC: a point is read one
  way throughout, and no reading compares a colour difference with a
  ZNCC. A value whose colour model calibrates no image has no such point,
  and the step is, to the bit, what it is over a value with no colour
  model. With the setting off no point is read by colour, the colour test
  is read only where a surface's bits are decided, and the step is, to the
  bit, what it was before the colour reading was built.
  `MaskedPlaneFit::read_by_colour` says which way the masked fit read the
  point.
- **The crops.** Each view's crop of the read square is taken into the
  common colour space sample by sample, by its image's colour record at
  the sample's place in the photograph, encoded to stored levels and not
  clamped, as that step takes a tile. A sample is **read** where it is on
  the photograph. A sample under which a photograph pixel is clipped (a
  channel at `255`) is read too, and compared as it is: with every
  such sample left out, most cells of some views had nothing to search when
  a channel at `0` clipped a pixel too
  ([masked-plane-colour-rule-measurements.md § What the colour reading changes in a run](masked-plane-colour-rule-measurements.md#what-the-colour-reading-changes-in-a-run)).
  The cell's test below does not count such a sample, as the colour test
  reads no clipped texel. The two crops of a pair are matched in blur before they are
  compared, each at the larger of the two views' blurs, as that step
  matches a view and its consensus.
- **The misfit.** The misfit of a window of the reference against a window
  of a view is the mean, over the samples both read and the three planes
  of the level-and-chroma basis, of the squared difference over its
  expected variance. The variance is the colour test's for a view read
  against one other view (the two noise floors, the calibration's spread of
  one view's own error and the standard errors of the records of the view's
  image and the reference's), taken at the reference's colour and encoding slope,
  so it does not change with the displacement searched. A misfit of `1` is a difference as large as the
  test expects. It is read where at least `MIN_READ_SHARE` of the window's
  samples are read by both.
- **Offsets and shifts.** A view's offset and each cell's shift are the
  whole displacements of least misfit, over the windows and reaches the
  ZNCC reading searches, refined along each axis by a parabola through the
  misfit. Of several shifts at the least misfit the one nearest zero is
  taken: a texture that does not change along a direction ties along it,
  and a tie is no evidence of a shift. The search reads no position
  tolerance: a position is what it looks for.
- **Whether a cell's shift is measured.** In place of `MIN_VIEW_ZNCC`: at
  the best whole shift, each sample of the cell that is clipped in neither
  photograph is read as the colour test reads a texel, `q` being the part of the view's colour outside the range
  the reference takes within one sample, over the expected variance. The
  cell's shift in the view is not measured where more of its samples than
  the limit (below) lie over the test's bar: the view shows something else
  over the cell. Its shift is also not measured on the search bound, as by
  ZNCC, or where the reference's texture locks no direction.
- **No view-direction term.** The crops are compared as they are also at a
  point the reconstruction stores a
  [view-direction term](../reconstruction/clear-inconsistent-colour.md#the-view-direction-term)
  for, so a difference in brightness that the viewing direction explains
  counts in the misfit and against the bar. The bar is the colour test's,
  which is read from views compared through their terms where the
  reconstruction stores some (§ "Visibility bits").
  [view-direction-term-stored.md](../../drafts/view-direction-term-stored.md#who-reads-it)
  proposes reading the terms here.
- **The information** of a measured shift is the reference's structure
  tensor over the cell, summed over the three planes with each gradient
  weighted by one over its expected variance, with the noise's share taken
  out, over the misfit left at the best shift. The expected variance has
  two parts: the photographs' noise, which is independent from sample to
  sample, and the calibration's leftover with the record error, which
  neighbouring samples share. With `ν` the mean share of the noise over
  the cell, the tensor's threshold is
  `GRADIENT_NOISE_GAIN · REFERENCE_NOISE_SHARE · ν` per sample and plane,
  and the misfit left is the best misfit less `1 − ν`, at least `ν`: the
  shared part moves the place of least misfit and does not blur it, so it
  is taken out at its expected size before the misfit sizes the
  information. The information is floored by `SHIFT_FLOOR_SAMPLES` as by
  ZNCC. Then the shift the shared part is expected to cause is taken in.
  A colour error `b` common to a cell moves the place of least misfit by
  `H⁻¹ · Σ_p b_p G_p`, with `H` the whole tensor and `G_p` the weighted
  sum of plane `p`'s gradients over the cell, so the shift's covariance
  gains `H⁺ (Σ_p s_p² G_p G_pᵀ) H⁺`, `s_p²` being the variance of the
  shared part, and the information is the inverse of the sum. A cell
  whose gradients sum to nothing, as fine texture's do, keeps its
  information. A cell over a smooth change of brightness, whose gradients
  all point one way, is weighted by the shift that error is expected to
  cause: an as-is match there follows the colour error more than the
  surface. This is where the calibration's leftover is carried: in the
  expected error of every shift, not in a mean taken out of a tile.
- **The match at the plane**, which the read-back compares between two
  rounds, is `1 − m₀ / (2 c)`, with `m₀` the cell's misfit at zero shift
  and `c` the reference's variance over the cell in the same units. That
  is what ZNCC is of two windows that differ by that misfit, so
  `READ_BACK_DROP` keeps its meaning. The difference is the colours' as
  they are, and the reference's variance only scales it. It is read with
  no position tolerance, since it reads whether the cells register worse.
- **Heights, classes, the mask, the tilt fit and the rounds** read the
  shifts and their information and nothing of the photographs, so they are
  the same by either reading, with the same bars.
- **The texels' membership** (§ "Which texels are the surface") is decided
  by the colour test's flags of the views rendered through the candidate
  surface, in place of the shared-structure statistic: a texel that at
  least two views were compared on is a member where the test flags fewer
  than half of them there. Where most of the views that read a texel
  differ from the others in colour, they have no colour in common and do
  not show one surface. With two views, a texel the test flags in either
  is not a member. Where no view was compared at any texel, the measured
  texels are the members. Which of the members are the surface, and whether
  they give one, is then decided as at any other point: a point whose main
  piece lies to one side of the centre is not measured.
- **A view over the limit.** This rule belongs to the colour reading: with
  the setting off no view is left out of the fit, and a view the colour
  test flags over the limit has its flagged texels cleared by the colour
  rule, as any judged view's are. Under it, a view the colour test flags
  over the limit of clearing inconsistent colour
  (`MAX_FLAGGED_SHARE_SURFACE` of the texels it was compared on, on the
  surface the step measured) is not a view of the surface as far as this
  step can tell. The step does not
  clear its bits by colour: the view keeps the bits the geometry gives it
  (rules 1 and 2 of § "Visibility bits"). And it does not count in the
  fit: the step runs the masked fit and the surface again from the same
  start without that view, which then gives no crop to the rounds, no
  cells to the surface, no render to the membership and no colour to the
  other views' consensus. The passes repeat until one flags no further
  view over the limit. Where leaving the flagged views out would leave
  fewer than two views to fit, none is left out, and they keep their
  geometric bits. Retiring such a view is the decision of clearing
  inconsistent colour, which reads the same limit. A view flagged under
  the limit has its flagged texels cleared (§ "The colour rule") and stays
  in the fit, where each of its cells is measured or not by the rule
  above. `MaskedPlaneFit::left_out` lists the observations left out, and
  `over_colour_limit` those over the limit in the last pass that were not.
  Under the setting the rule holds wherever the colour test judges a view,
  also at a point read by ZNCC because another of its views is not
  calibrated.
- **A pass that measures no surface**, under the setting (the masked fit
  found too few member cells, the surface has no centre texel or lies to one
  side of the centre, or the value holds no patch surface), reads the colour
  test once on the flat square of the frame it turned the patch to, against
  `MAX_FLAGGED_SHARE_FLAT`, the limit that step has for a flat point, and
  leaves the views over it out of the next pass. So a view that shows something
  else is found also where it kept the pass from measuring a surface, as a
  reference view under a wide highlight does.
- **What still reads ZNCC at such a point.** The Grown Plane stage, which
  runs before the masked fit, fits its plane by ZNCC
  ([grown-plane-normal.md](grown-plane-normal.md)); the reading the step
  ends with scores each row against the stored bitmap by ZNCC and
  localizes by ZNCC, which are the readings Track View shows and the file
  stores; and the reference-view rule chooses the stored bitmap's
  reference by them. None of the three is read back by the masked fit.
  [The amendment draft](../../drafts/image-photometric-model.md#stage-2-masking-and-judging-through-the-colour-model)
  holds what a Grown Plane stage read by colour needs.

### Output

The answer is turned to face as the given normal did, and the track is turned
once, from the normal it was given to the answer, by the bench's tilt with its
tilt cap, and read back, its bitmap rendered, as every normal step ends. The
keypoints are read, as where each view is rendered
(§ [Where a view is read](#where-a-view-is-read)); none is written, and the
centre does not move.

## The measured patch surface

Patch surfaces are a mode of a reconstruction: a reconstruction holds them,
every point measured or unmeasured, or holds none
([../../formats/sfmr-file-format.md § Patch surface](../../formats/sfmr-file-format.md#patch-surface-optional-version-18)).
Over a reconstruction that holds patch surfaces, the step measures the
surface its plane ends on, at the resolution of the reconstruction's surface,
and puts it on the track it returns as the track's patch surface
(`TrackPayload::patch_surface`, a `TrackPatchSurface` stated against the
turned frame; [editable-track.md](editable-track.md) § "The patch surface"):
measured, or unmeasured with the default rows where it measures none. A
commit of that track writes it, and `bench::refine_normals`, which runs the
step on each point's track, stores it as the point's patch surface
([refine-normals.md](refine-normals.md) § "Writing the answers"), so a point
measured on the bench and committed holds the rows the run would store for
it wherever both decide the visibility bits by the same rule, which they do
but where the bench call cannot read the colour test (§ "The colour
rule"). Its Grown Plane stage, unlike `grown_plane_normal` called on its own,
keeps the surface the track carries rather than leaving the flat square
([editable-track.md](editable-track.md) § "Estimating the normal"), since the
surface this step states replaces it. Over a reconstruction that holds none, it measures none, reads no view
beyond the masked fit's, leaves the track's patch surface as it was, and
turns the patch to the masked fit's answer. A reconstruction enters the mode
by being given patch surface columns with every point unmeasured, which
`SfmrReconstruction::to_patch_surfaces` does, and so `sfm xform
--to-patch-surfaces` and the viewer's *Convert to Patch Surfaces*, and leaves
it through `drop_patch_surfaces`
([../reconstruction/patch-surface.md](../reconstruction/patch-surface.md)):
`sfm xform --to-patch-surfaces --refine-normals` measures
the surfaces in one command. The callers are Track View's *Masked Plane
Normal*, the wire's `fit_bench_track_normal` with the op `masked_plane_normal` and
`sfmtool.bench.masked_plane_normal` on the bench, and the viewer's *Refine
All Normals ▸ Masked Plane*, the wire's `refine_all_normals`,
`sfmtool.ops.run` with the op `refine_all_normals` and `sfm xform
--refine-normals`, each at its
default op, over a whole
reconstruction. `MaskedPlaneFit::surface` says what the step measured
(`MaskedPlaneSurface`: `Measured` with its included texels, `NoCellReading`,
`NoCentreTexel`, `NoIncludedTexel`, `CentreNotSurrounded` or `TooFewCells`),
`None` over a reconstruction that holds none, and the report's sentence ends
with it: `with a measured patch surface of 512 texels`, or `with no measured
patch surface, as the masked fit found too few member cells`.

The cells-to-rows rules are in
[masked_plane/surface.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/surface.rs).

### The reading

The plane the masked fit ends on is read once more, on the last round's grid
with that round's classes as the hysteresis, against every `in` view with a
direction (the first observation of each image), the masked fit's own
reference first. The heights are therefore read against the view nearest the
mean viewing direction, whichever observation the stored bitmap is rendered
from. Read against an oblique view instead, a face of the surface steep to the
read plane is foreshortened in that view differently from the others within
each cell, and the per-cell shift comes out biased toward zero height. The
reading costs one more round of renders, over every view rather than the
`MAX_VIEWS` the masked fit chooses. Where the masked fit ended with too few
member cells (`MaskedPlaneOutcome::TooFewCells`), whether before or after a
step, its last round had fewer than four member cells to fit, and a surface
read at its plane would be the few cells left on it: it is not read, and the
point is stored unmeasured, turned to the masked fit's answer
(`MaskedPlaneSurface::TooFewCells` in the run's report). Otherwise, where the
masked fit fitted no round (no per-cell state) or its reference does not see
the plane, there are no cells, and the point is stored unmeasured
(`MaskedPlaneSurface::NoCellReading`).

### Which cells are the surface

The whole read square, three patch widths to a side, is used to decide
which cells are the patch's surface, so that a part of the patch's square
reached around an occluder through the square's outer cells counts as the
same surface; only the patch's own square is sampled into texels.

1. **The mask.** The masked fit's mask (§ "The classes and the mask") is
   included, the unknown cells it encloses taking their neighbours' heights by
   repeated averaging.
2. **Continuity.** A member or off cell 4-adjacent to an included cell joins
   where its height step from that cell is at most
   `stride · cot θ + 2 · √(σ₁² + σ₂²)` half-extents: `stride` the cell step in
   half-extents and `θ` the largest angle of a rendered view from the plane's
   normal, held within 1° to `CONTINUITY_MAX_ANGLE_DEG` (85°), so the first
   term is the steepest slope every view still sees from in front; the second
   is the two heights' noise (`CONTINUITY_SIGMAS` σ), so that noise alone does
   not cut the surface. Repeated from every cell that joins.
3. **Heights within their noise.** Each included cell with a measured height
   `h` and σ is moved toward `p`, the height at it of a plane fitted to the
   other included measured cells within `3 · LOCAL_PLANE_SIGMA` half-extents,
   each weighted by a Gaussian of `LOCAL_PLANE_SIGMA` (0.5 half-extents) and
   its inverse variance, with five Huber reweightings at 2σ (the read plane,
   height 0, where it has no neighbour). With `d = h − p` and `t =
   SHRINK_SIGMAS · σ` (2σ), the stored height is `p` where `|d| ≤ t`, and
   `p + d · (1 − (t / d)²)` beyond: continuous at the bar, and close to `h`
   for relief well past the noise. On a weakly textured or narrow-baseline
   surface the measured heights are mostly noise, and this keeps them from
   being stored as relief. The included cells with no measured height then
   take their neighbours' heights.
4. **Enclosed regions.** A 4-connected region of excluded cells that touches
   no edge of the read square, so that the included cells enclose it, is
   included with heights filled from its neighbours, unless it holds strong
   evidence of an occluder: a cell classed off, its shift measured in
   `OCCLUDER_MIN_VIEWS` (2) views or more, whose height is more than
   `OCCLUDER_SIGMAS` (5) σ from the filled height there. A cell with no height,
   or an unknown one, is no such evidence, so an isolated cell that failed to
   measure does not leave a single excluded texel inside the surface.

Every other cell (with no height, unseen, unknown and not enclosed, cut off
from the centre, or on another surface or an occluder) is excluded.

### The frame

The format's readings of the frame's normal expect a measured surface whose
plane at the centre lies flat in the frame. That plane is
`h = a + b·x + c·y`, fitted to the included measured cells within
`3 · CENTRE_PLANE_SIGMA` half-extents of the centre, each weighted by a
Gaussian of `CENTRE_PLANE_SIGMA` (0.5 half-extents) and its inverse variance,
with five Huber reweightings at 2σ, in half-extents on the read plane's axes
`x`, `y`. It gives the normal `n − b·x − c·y`, faced as the given normal, and
the height `a` at the centre that the texels are zeroed on. With fewer than
four such cells or a singular fit there is no such plane, and the masked
fit's answer is the frame's normal.

Whether the patch is turned to that normal depends on whether the slope
`s = (b, c)` is significant against its noise. Its covariance `C` is the
`(b, c)` block of the inverse of `Σ wₖ fₖ fₖᵀ`, with `fₖ = (1, xₖ, yₖ)` and
`wₖ` each cell's final weight in the fit (its Gaussian times its Huber weight
over its σ²), scaled by `OVERLAP` (the cells share samples, as in the tilt
fit) and by the fit's χ² per degree of freedom,
`Σ wₖ rₖ² / (n − 3)`, where that is over 1 (the cells scatter more than
their σ says). The significance is `q = sᵀ C⁻¹ s`, infinite where `C` is
singular, and:

- **Past `CENTRE_SLOPE_SIGNIFICANCE`** (11.83, the χ² of two degrees of
  freedom that a slope of pure noise stays under with probability 99.73%,
  the coverage of 3σ), the patch is turned to the plane's normal. Where a
  part of a surface curves, its slope at the centre differs from the masked
  fit's plane over the whole square by more than the noise, and the frame
  follows it.
- **Otherwise** the patch keeps the masked fit's answer, and `b·x + c·y` is
  taken out of every included cell's height (`x`, `y` its centre) before
  the texels are read, so that the plane at the centre lies flat in that
  frame with its height `a` at the centre kept. The stored surface and its
  visibility bits are those of the flattened cells. A slope within the noise
  would otherwise turn the patch by an amount the noise chose, and stored as
  relief it would be read back as a slope the next time the step runs.

The turn is the bench's tilt with its cap, and the step reads the track back
as every normal step ends, at the turned frame. Where the surface then has no
included centre texel, or its main piece lies to one side of the centre
(§ "Which texels are the surface"), the patch is turned to the masked fit's
answer instead and stored unmeasured.

### Texels

Each texel centre of the turned frame is followed onto the cell surface: its
place on the frame's square is projected onto the read plane, the surface's
height there is read bilinearly over the included cell centres (an excluded
cell's weight dropped), and the place is moved within the frame's plane so
that the surface point lies over the texel, four times. A texel whose nearest
cell is excluded, or that leaves the cell grid, is excluded. Its height is the
surface point's distance along the frame's normal, in half-extents, less the
centre plane's height at the patch centre measured along the same normal (the
included centre texels' mean where no centre plane was fitted). What the
centre texels' mean still holds, which the format requires to be 0, is then
taken out by a smooth bump: a Gaussian about the centre one cell stride wide
(at least a texel), scaled to 1 over the centre texels, so one cell at the
centre does not offset the whole patch and no step forms around it. A height
the codes cannot hold excludes the texel. A surface with no included centre
texel (`NoCentreTexel` in the run's report), or none at all
(`NoIncludedTexel`), is not stored. These are the **measured texels**: the
texels whose heights the cells measured, which the next step starts from.

The same is done once more on the **extended cell surface**: the included
cells with every other cell that carries a measured height (a member or off
cell with a finite height) added at that height, flattened as the included
cells were. Its texels give the heights the cells measured outside the
included cells, which a texel the next step brings back takes.

### Which texels are the surface

The cells decide which texels have a measured height, not which texels belong
to the surface. A cell is left out of the included cells where it has no
height the views agree on (unknown or no height), which on weak texture is a
texture cut rather than evidence that the texel is off the surface, and an
excluded region comes back only where the included cells enclose it inside
the read square. So the texels are decided again, by whether the views agree
there, in the frame the texels are read in:

1. **The candidate surface.** The 4-component of the measured texels that
   holds a measured centre texel keeps its heights; every other texel takes
   the extended cell surface's height where it has one, and the rest are
   filled by a membrane: each takes the mean of its four neighbours, solved
   to convergence by successive over-relaxation with the texels that have a
   height held.
2. **Rendering.** Every image of the track's `in` observations is rendered
   through the candidate surface, re-anchored on its keypoint, by the texel
   agreement reading's render
   ([../patch/texel-agreement-reading.md § Rendering](../patch/texel-agreement-reading.md#rendering)),
   over the texels it sees: those that project inside its photograph and
   that the candidate surface does not hide from its camera (§ "Visibility
   bits", rules 1 and 2). A texel fewer than two views see is not read, and
   is not a member.
3. **Membership by agreement.** At a point read by colour, the colour
   test's flags decide (§ "The colour reading"), and the rest of this item
   is the reading of every other point. At each texel read, over its `3 × 3` window,
   the residual `W` is the views' variance about their mean pooled over the
   window's samples (the texel agreement reading's residual), and `B` is the
   between-sample mean square of the views' means over the window: one-way
   analysis of variance with the window's samples as groups. Where the views
   share texture that varies over the window, `F = B / W` is large. Where
   they disagree it is about 1 for texture that varies over the window, and
   below 1 for texture smooth over it, whose means change little across the
   window while the views still differ; with no texture, only noise, it is
   about 1. So the bar on `F` comes from the patch itself. Each view's
   render is shifted cyclically to a slot of a `g × g` lattice of the grid,
   `g = ⌈√K⌉` for `K` views, each view to its own slot, by `round(i · R / g)`
   texels along each axis for slot `i`. Two views in different slots then
   show at every texel parts of their renders at least `⌊R / g⌋ − 1` texels
   apart along one axis (`R / g` less the rounding to whole texels), and in
   fact at least the least gap between two of the lattice's rounded shifts.
   At `R = 24` that is 12 texels for two views, 6 for up to 16 and 3 from 37
   views on, where the `3 × 3` windows of two views' sources only just do not
   overlap. At a small `R` with many views the sources come closer than a
   window: at `R = 12`, 2 texels apart from 17 views and 1 from 37, and at
   `R = 8`, 2 from 5 views and 1 from 17 (such resolutions come from
   `--add-patch-bitmaps resolution=<R>`), and the `3 × 3` windows of two
   views' sources overlap. A shift
   keeps each view's texture and spatial correlation. One view, in the slot
   at the origin, is not shifted; what matters is that no two views are
   shifted alike, where a turn or flip of the square would leave its centre
   lines in place in every view. The shifted views share structure only by
   chance, where their textures happen to match. Up to `NULL_DRAWS` (4) such
   scrambles are drawn, each placing the views in other slots, chosen so that
   the views' shifts relative to one another differ from every other
   scramble's and none is a translation of another; two views have only
   three such placings. The bar is the `AGREEMENT_QUANTILE` (0.9973)
   quantile of `F` over the patch's scrambled texels of all of them, about
   the 6th largest of 2,304 values at
   `R = 24`. A texel is a **member** where its `F` reaches the bar (the
   views agree), or where its residual is at most the `AGREEMENT_QUANTILE`
   quantile of the residuals at the texels where they agree (the views
   differ there no more than at nearly every texel where they agree). The
   second clause keeps a texel with no texture, where nothing can disagree,
   and a texel the views agree on with too little texture for `F` to show
   it. A texel read is left out only where the views differ there by more
   than at all but 0.27% of the texels where they agree, and share no more
   structure than scrambled views do: the views see different things. Where
   no texel is read, or the views agree at none, the reading says nothing,
   and the measured texels are the members.
4. **Anchoring and the main piece.** The measured centre texels count as
   members, and a centre texel that was not measured never does. A member is
   anchored where its nearest measured member, by 4-steps through members,
   lies in the measured component that holds the centre. So a texel brought
   back by agreement cannot join a measured piece cut off from the centre to
   the surface: that piece, and what lies nearer it, stays out. The surface
   is the **main piece** of the anchored members: their largest 4-component,
   of two of equal size the one that holds a centre texel, and otherwise the
   first in texel order.
5. **Necks.** Links narrower than `R / NECK_SQUARE_FRACTION` texels (at
   least 2; a link one texel wide at `R = 24`) are cut from the main piece by
   an opening by reconstruction: the union of the squares of that side that
   lie inside the piece, the largest part of that union, and every texel of
   the piece within half that side of the part by 4-steps through the piece,
   which keeps the rim and the corners. The largest part is chosen by the rule
   of step 4, a tie going to the one that holds a centre texel. The width is a
   share of the patch, so the cut is the same at every `R`. The centre has no
   say here but in a tie: a small part around the centre that only a thin link
   joins to the rest is cut away, and so is the centre where it lies on such a
   link and no square inside the piece holds a centre texel. Kept for the
   centre's sake, either would put a few texels, or a surface that reaches the
   point only through a link the step otherwise cuts, in place of the piece
   the views agree on. Where no such square lies inside the piece at all,
   nothing is cut: the piece is thin everywhere, and there is no wider part to
   cut it from.
6. **The centre.** Where the neck cut leaves a centre texel, every measured
   centre texel is kept, also where it meets the rest only at a corner or by
   a link one texel wide, so that the stored centre texels keep the heights
   whose mean is `0`. Where it leaves none, whether or not the main piece held
   one, what it leaves must surround the patch centre: the directions from the
   centre to its texel centres leave no gap of half a turn or more, a gap of
   exactly half a turn being too wide. Then the patch lies on a surface
   measured all around the point, and the measured centre texels are kept as an
   **island**, since the format needs an included centre texel and the height
   at the centre is `0`. Otherwise the views agree only on something to one
   side of the point, and the point has no measured surface
   (`CentreNotSurrounded` in the run's report).
7. **Small holes.** An excluded region that touches no edge of the patch
   square and holds no centre texel is included where it holds at most
   `SMALL_HOLE_TEXELS_AT_24` (4) texels at `R = 24`, scaled by `R²`: at that
   size the views' split over a hole is the residual's own noise over one
   window, so size decides rather than the views. The hole around an island
   is read as one region with the island in it, so it holds a centre texel
   and stays excluded whatever its size: the views were read there and
   differ, or do not see it.

A measured texel kept keeps its height. A texel brought back takes the
extended cell surface's height where it has one, and is otherwise filled by
the membrane from the kept texels with a height, within the kept texels; a
fill is a mean of heights the codes hold, so it is one they hold too. A piece
around an island that holds no texel with a height keeps the candidate
surface's heights, at which the views were found to agree there. No
view measures a height at a texel with no texture, so its fill is not a
measurement of the surface there.

The stored surface can therefore be two pieces, or more where the centre
texels of an island do not touch each other. No reader takes the included
texels to be one piece. A render, a march, the visibility bits, a score over a
tile and the resample that carries a surface into a new frame each decide
sample by sample, from the inclusion of the texels around the sample. But a
patch whose point moves within it, so that every texel at the new centre lies
in the hole, becomes unmeasured by the rule every surface is carried by, where
one joined at the centre would be resampled; at an even `R` that takes a move
of a texel and a half
([../reconstruction/patch-surface.md](../reconstruction/patch-surface.md)
§ "Resampling a moved patch").

Bringing a texel back changes which views see the others, so the visibility
bits are read on the surface the step stores, not on the candidate surface.

### Visibility bits

Each image of the track's `in` observations gets one row, which every
observation of that image takes. Its bit at an included texel of the stored
surface is `1` where all three hold:

1. the texel's place on the surface (its centre on the frame's square,
   raised by its stored height along the frame's normal) projects inside the
   photograph;
2. the stored surface does not hide the texel from the camera: the ray from
   the texel's place to the camera centre, marched across the square in steps
   of half a texel, never passes more than `HIDDEN_TOLERANCE` (0.02)
   half-extents under the surface, read bilinearly over the included texels;
   a ray that leaves the surface downward, toward a camera behind the frame,
   is hidden;
3. the view's photograph does not disagree with the surface there. Which
   test says so depends on the view:
   - **by colour**, for a view the colour test judges (§ "The colour
     rule"): the colour test of clearing inconsistent colour does not flag
     the texel, and the view's cell shift decides nothing;
   - **by cell shift**, for every other view: the view's measured shift at
     the texel's cell (the cell it was followed onto, or for a texel brought
     back the cell nearest its place on the read plane) is not strong
     evidence against the surface: its whitened residual from the cell's
     height has a χ² per degree of freedom of at most
     `STRONGLY_AGAINST_FACTOR` (4) times `MAX_CHI2`. A cell where the view
     found no match, or that is not in the included cells, is no evidence.

Two views are judged on the first two rules alone, whichever test the third
would be for them. One is the reading's reference, the view the cells are
cut from, which has no shift of its own. The other is the observation the
stored bitmap is rendered from, the turned track's reference, so its bits
are its photograph's geometric coverage of the surface and the bitmap is not
holed by a test against another view. An excluded texel's bit is `0` in
every row.

The first two rules are geometry alone, and are one function,
`surface_seen_texels` in
[patch_surface/seen.rs](../../../crates/sfmtool-core/src/reconstruction/data/patch_surface/seen.rs),
which holds `HIDDEN_TOLERANCE`. Clearing inconsistent colour computes them
again from a stored surface to decide which texels of a view it reads, and
writes no bit
([../reconstruction/clear-inconsistent-colour.md § What is written](../reconstruction/clear-inconsistent-colour.md#what-is-written)).

### The colour rule

Where the reconstruction's colour model calibrates images, a view's colour
says whether its photograph shows the surface at a texel: a diffuse surface
has one colour in every calibrated photograph, and a texel where one view
differs is occluded, under a highlight or in a shadow that moved in that
view. The test is the one clearing inconsistent colour applies to a view of
a measured point
([../reconstruction/clear-inconsistent-colour.md § The statistic](../reconstruction/clear-inconsistent-colour.md#the-statistic),
[§ The region rule](../reconstruction/clear-inconsistent-colour.md#the-region-rule)),
with nothing changed, and it has one implementation,
`ColourTest` in
[inconsistent_colour/colour_test.rs](../../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/colour_test.rs),
which that step and this one both call. The rule decides the bits with the
colour reading on or off: the setting chooses the fit's reading, not the
bits' rule.

- **Which views it judges.** Among the views the rows are written for (the
  track's `in` observations, the first of each image), a view of an image
  the colour model calibrates that was not left out of the fit, where the
  point has at least two such views and the view reads a texel another of
  them reads. Every other view is judged by
  its cell shift: a view of an image that is not calibrated, the only
  calibrated view of its point, and every view where the call applies no
  colour test (below). A point held or ranged by a constraint is judged
  like any other: the rule clears bits and retires no observation, which is
  what clearing inconsistent colour leaves such a point alone for.
- **What it reads.** Each judged view is rendered at its keypoint, with no
  search for a position, through the surface the step stores, at the texels
  the first two rules keep and under which no photograph pixel is clipped,
  and taken into the common colour space by the colour model. The stored
  surface is the one the bits are a statement about, and it is the surface
  a later run of clearing inconsistent colour renders the same views
  through. The two reference views are read and count in the others'
  consensus; only their own bits are left to the geometry. Where the bar
  below was read with the views compared through their points'
  view-direction terms, as it is at the default options in a reconstruction
  that stores terms, the views of a point the reconstruction stores a term
  for are compared through one here too, solved from the views judged here
  ([../reconstruction/clear-inconsistent-colour.md § The view-direction term](../reconstruction/clear-inconsistent-colour.md#the-view-direction-term)).
  The track says whether its point has one
  (`TrackPayload::has_view_direction_term`, read off the point when the track
  is put on the bench).
- **What it flags.** A view's `q` at a texel is the part of its colour
  outside the range the leave-one-out median of the point's other judged
  views takes within one texel, over the expected error. Its flagged texels
  are the 4-connected regions of at least the minimum region of texels with
  `q` over the bar, found in that step's order: the strongest views first,
  the consensus rebuilt without their flagged texels, and two last readings
  against the consensus of the texels that are not flagged. With exactly two
  judged views nothing says which one differs, and every flag of either goes
  to the view that is not the stored bitmap's reference. Under the colour
  reading, a view flagged over the limit of clearing inconsistent colour
  has no bit cleared by colour: it keeps the bits the geometry gives it and
  is left out of the fit (§ "The colour reading"); with the reading off,
  its flagged texels are cleared as any judged view's are. Retiring such a
  view is clearing inconsistent colour's decision, not this step's
  ([../reconstruction/clear-inconsistent-colour.md § What is written](../reconstruction/clear-inconsistent-colour.md#what-is-written)).
- **The bar.** The expected error's noise floors, the bar on `q` and the
  minimum region are the reconstruction's own: what clearing inconsistent
  colour judges by at its default options. They belong to the value the
  step runs on, the base of the `EditedReconstruction` it is given, and are
  taken once per base (`EditedReconstruction::base_colour_test` in
  [reconstruction/edited.rs](../../../crates/sfmtool-core/src/reconstruction/edited.rs))
  and kept for every version that shares the base. Where the base's colour
  model stores the test its calibration read at those options and at the
  base's patch resolution
  ([../reconstruction/colour-model.md § The colour test of a calibration](../reconstruction/colour-model.md#the-colour-test-of-a-calibration)),
  the step takes it from there; it is the test that reading it from the
  base's photographs gives, to the bit, where the base's observations are
  those it was calibrated with. Otherwise the step reads it from the base,
  as clearing inconsistent colour reads it before it judges a view. They
  are the base's and not the edited version's because the bar is a far
  quantile over the near-identical view pairs of every point, which the few
  points an edit changed do not move. Reading them renders every view of
  every point of the base twice, or three times where the base has few
  near-identical pairs (6.9 s on the 6,156 points of the `dino_dog_toy` file
  with surfaces, on a machine running other jobs); taking them from the
  model reads no photograph.
- **Which calls read the bar.** A base whose model stores the test needs no
  photograph for it, so every call applies it whatever views it was given.
  Otherwise the bar is read from every view of every point, so reading it
  takes the photograph of every image some point of the base observes. The
  step is given a view per image whether or not its caller decoded that
  image, so a view counts as a photograph only where its source is the size
  its camera says, the test clearing inconsistent colour makes of a
  photograph; a one-pixel placeholder in the place of an image the caller
  did not decode fails it. A view that fails it is left out, as that step
  leaves such a photograph out, and the bar is read where no point of the
  base observes an image left out. An image no point observes has no view
  to read and needs no photograph. `MaskedPlaneFit::colour_test` says which
  of three things a call that measured a surface did:
  - `Applied`: the base holds its test, stored in its colour model, read by
    this call or kept from an earlier one, and the test decided the bits of
    the views it judges. A call that finds the test stored or kept reads no
    other image's photograph, so it applies the test whatever views it was
    given.
  - `NotAvailable`: no test can be read from the base (its colour model
    calibrates no image, it has no inline keypoints, or its patch frames or
    colour records cannot be read). Every view is judged by its cell shift.
    The base keeps that answer too.
  - `PhotographsMissing`: the base could give a test, its model stores none,
    it holds none, and the views lack the photograph of an image some point
    observes. Nothing is read and nothing is kept, every view is judged by
    its cell shift, as with no image calibrated, and the report's sentence
    ends *its visibility bits decided by cell shift, as the colour test was
    not read and needs the photograph of every image a point observes*.

  A run over a whole reconstruction (`refine_normals` where it measures
  surfaces or reads by colour, and `fill_surface_gaps`) takes the bar
  before its first point, in a phase `colour test` where it reads it, and
  its report holds the same answer for the whole run
  (`RefineNormalsReport::colour_test`, `FillSurfaceGapsReport::colour_test`),
  so a run that fell back to the cell shift says so. The Python bindings
  are given every image's photograph. The viewer's *Refine All Normals* and
  *Fill Surface Gaps* decode the photograph of every image some point
  observes and give a placeholder for the rest, which is all the bar needs,
  so they read it where the model stores none. The viewer's bench decodes
  the photographs of the track's own images alone
  ([../../gui/bench.md](../../gui/bench.md)), and a node's base holds no test
  read on an earlier call, since a run over the node gives a new value with
  a new base; so a *Masked Plane Normal* press there applies the test where
  the node's colour model stores one, and otherwise decides by cell
  shift, when a point measured on the bench can hold other
  bits than *Refine All Normals* stores for it on a node whose colour model
  calibrates images. Fewer views than the base has images is the caller's
  error, refused as the step's other readings refuse it, and not kept.
- **What it does not decide.** A texel that the membership leaves out of
  the surface (§ "Which texels are the surface") is excluded for every
  view before any bit is decided, so the colour rule clears a bit only
  where the surface kept the texel. At a point read by colour that is
  where fewer than half of the views that read it are flagged. At a point
  read by ZNCC, which is every point with the colour reading off, and one
  of its views not calibrated otherwise, the masked fit, the cells'
  classes, the heights and the texels' membership read no colour: the
  plane, the frame, the included texels and their heights are the same
  whether or not an image is calibrated, a flagged texel leaves one view's
  bits and not the fit, and the rule decides the calibrated views' bits
  alone. With many views that is where a few of them differ; with few
  views, where they differ in colour and not in the grey structure the
  membership reads.

The two tests find different texels. On the `dino_dog_toy` file with
surfaces, with every point read by ZNCC, the colour rule cleared 83,009
texels in 582 views where the cell-shift rule cleared 61,888 in 6,990
views of the same surfaces, and 1,151 texels were cleared by both
([masked-plane-colour-rule-measurements.md](masked-plane-colour-rule-measurements.md)).

### Status

A patch with rows is measured. Every other patch the step turns is
unmeasured with the default rows, whatever it held before. The step reads the
track back, and renders its bitmap, through the surface the track carried
when it started, read in the turned frame; once it has put the new surface on
the track, where that differs from the old one read in the same frame, it
drops the bitmap, keeping its reference, and reads the track again with
`evaluate_rendering_bitmap`, which renders the bitmap and reads every row
through the new surface ([editable-track.md § The patch
surface](editable-track.md#the-patch-surface)). The report's evaluation is
that second reading. So a commit from the bench writes the bitmap and the
readings of the surface it writes. The cells the surface is measured from
are read through the plane, not through any surface the track carried. Over
a whole reconstruction a point stored measured has its bitmap rendered and
its readings read again through the surface, and a point the run leaves as
it was keeps its rows ([../reconstruction/patch-surface.md § The stored
bitmap](../reconstruction/patch-surface.md#the-stored-bitmap)). A point at
infinity is refused by the step, so it is never measured here.

### Constants

The surface's constants are in
[masked_plane/surface.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/surface.rs)
and, for the texels' membership,
[masked_plane/surface/membership.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/surface/membership.rs). The colour rule and the colour
reading read their bar, minimum region, noise floors and the two limits on
a view's flagged share from clearing inconsistent colour
(`ClearInconsistentColourOptions::default()`, `MAX_FLAGGED_SHARE_SURFACE`,
`MAX_FLAGGED_SHARE_FLAT`); the colour reading's own two constants are in
[masked_plane/colour.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/colour.rs). `CENTRE_SLOPE_SIGNIFICANCE` and
`AGREEMENT_QUANTILE` are conventional significance levels; the bars the
membership compares against are read from each patch's own renders at that
level, not set on any data. `SMALL_HOLE_TEXELS_AT_24` and
`NECK_SQUARE_FRACTION` are stated as shares of the patch. Every other value
is a first choice, set on the synthetic plane and roof and on real points by
the agreement of the renders through the surface with the flat patch, and
none has been varied one at a time.

| Constant | Value | Meaning |
|---|---|---|
| `SHRINK_SIGMAS` | 2 | a measured height within this many σ of its local plane is taken onto it |
| `LOCAL_PLANE_SIGMA` | 0.5 half-extents | the Gaussian weighting the cells of a cell's local plane |
| `CENTRE_PLANE_SIGMA` | 0.5 half-extents | the Gaussian weighting the cells of the plane at the centre |
| `CENTRE_SLOPE_SIGNIFICANCE` | 11.83 | the significance the plane's slope at the centre must exceed for the patch to be turned to its normal: the conventional 3σ for two degrees of freedom, not set on any data |
| `OCCLUDER_SIGMAS` | 5 | how far from its filled height a cell of an enclosed region is evidence of an occluder |
| `OCCLUDER_MIN_VIEWS` | 2 | the views that must have measured such a cell |
| `CONTINUITY_SIGMAS` | 2 | the noise a height step between neighbours may hold beyond its geometric part |
| `CONTINUITY_MAX_ANGLE_DEG` | 85° | the widest view angle the geometric part is read at |
| `HIDDEN_TOLERANCE` | 0.02 half-extents | how far under the surface a ray may pass before the surface hides its texel; it lives with the function that reads it, in `patch_surface/seen.rs` |
| `STRONGLY_AGAINST_FACTOR` | 4 | how many times `MAX_CHI2` a view's χ² per degree of freedom must exceed to count against the surface, for a view the colour test does not judge |
| `AGREEMENT_QUANTILE` | 0.9973 | the quantile of the scrambled renders' `F` a texel's `F` must reach for the views to agree there, and of the agreeing texels' residuals a texel's residual may reach: the coverage of 3σ in one dimension, not set on any data |
| `NULL_DRAWS` | 4 | the most scrambles the bar on `F` is read over, each placing the views in other slots of the lattice (three for two views) |
| `NECK_SQUARE_FRACTION` | 12 | the patch side over the side of the square the neck cut opens with (at least 2 texels) |
| `SMALL_HOLE_TEXELS_AT_24` | 4 | the largest enclosed hole filled whatever the views say, at `R = 24`, scaled by `R²` |
| `MIN_READ_SHARE` | 0.5 | the least share of a window's samples the reference and a view must both read for the window's misfit to be read, by colour: a majority, not set on any data |
| `REFERENCE_NOISE_SHARE` | 0.5 | the reference's share of the noise of a difference of two views, by colour: the two views' noise taken as equal |

## Implementation notes

- **What is shared.** The cell search is the cell registration's
  (`search_window`, the `score_shifts` it searches and `window_zncc_at`, for a
  window the caller places, of which the nine-cell layout's `read_cell` is one
  case; `CellTemplate::from_window`); the tilt's covariance is the grown-plane
  normal's `schur_tilt`; the `in` views and the mean viewing direction are the
  normal steps' shared helpers in `bench/normal.rs`; the slid patch a view
  is read on is `OrientedPatch::seen_at_keypoint`, the function every tile
  on the bench is cut through, called in `crops` on the round's read square
  and on the probe a view's angle is measured at, and in `half_px` on the
  patch. What is the step's own is
  in its submodules: `crops` (each round's grid and the views' renders on it),
  `common_plane` (the round's plane and its axes), `texture` (the structure
  tensors, the noise threshold, the information floor and Immerkaer's noise
  estimator), `cells` (the cells, each view's reading, the heights, the classes
  and the mask), `fit` (the tilt fit), `report` and `positions` (the cell
  positions read at a place), beside `colour` and `surface`.
- **What reads the photographs, and how.** Every place the step compares
  views, from its entry to the rows it writes, with what the place decides
  and what it reads at a point read by colour (§ "The colour reading"):

  | Reading | What it decides | By ZNCC | By colour | Constant, and its unit |
  |---|---|---|---|---|
  | A view's offset (`view_offset`; `colour::offset_of`) | the shift of the whole view taken out before its cells are read | greatest ZNCC of the central third, parabola per axis | least misfit of the same window, parabola per axis | none |
  | A cell's shift (`read_view_at` in `cells` and in `colour`) | the cell's displacement in a view, which the heights are fitted to | greatest ZNCC within `CELL_REACH`, parabola per axis | least misfit within `CELL_REACH`, parabola per axis | `CELL_REACH`, samples, either way |
  | Whether a cell's shift is measured | which views give a cell a height | best whole shift's ZNCC at least `MIN_VIEW_ZNCC` | at most the limit of the cell's samples over the colour test's bar at the best whole shift, with the one-sample tolerance | `MIN_VIEW_ZNCC`, ZNCC, is not read; the bar is the reconstruction's, in `q`, and the limit `MAX_FLAGGED_SHARE_SURFACE`, a share |
  | A shift's information | the weight of a cell in its height and in the tilt fit | structure tensor of the grey, less the noise by Immerkaer's estimate, over `max(2 (1 − ZNCC) · var, σ_ref² + σ_view²)` | structure tensor of the three planes over their expected variance, less the noise's share, over the misfit left at the best shift, with the variance of the shift a colour error shared by the cell causes taken in | `SHIFT_FLOOR_SAMPLES`, samples, either way; `REFERENCE_NOISE_SHARE` |
  | The match at the plane, for the read-back | whether a step is kept, halved or refused | the fitted cells' mean ZNCC at zero shift | their mean of `1 − m₀ / (2 c)` | `READ_BACK_DROP`, a fall of that match, either way |
  | The texels' membership (`members`; `members_by_colour`) | which texels are the surface | shared structure `F` of the normalised renders against its scrambled null, or a residual within that of the agreeing texels | fewer than half of the views compared at the texel flagged by the colour test | `AGREEMENT_QUANTILE` and `NULL_DRAWS` are not read; the test's bar and minimum region |
  | The third bit rule | a view's visibility bits | cell shift strongly against the surface, for a view the colour test does not judge | the colour test's flags (§ "The colour rule") | `STRONGLY_AGAINST_FACTOR`; the test's bar and minimum region |
  | A view over the limit | whether a view counts in the fit, and whether its bits are cleared by colour | not read | flagged share over `MAX_FLAGGED_SHARE_SURFACE` on the measured surface, or `MAX_FLAGGED_SHARE_FLAT` on the flat square | both limits, shares |
  | The Grown Plane stage | the plane the masked fit starts from | ZNCC throughout ([grown-plane-normal.md](grown-plane-normal.md)) | ZNCC: not read by colour | its own constants |
  | The reading the step ends with (`turn_and_read`, `evaluate_rendering_bitmap`) | the rows' scores, shifts and self-similarity that Track View shows and the file stores, and the stored bitmap's reference | ZNCC | ZNCC: stored readings keep their meaning, and the fit reads none of them back | none |

  The heights, the classes, the noise scale, the mask, the tilt fit, the
  rounds' convergence and reversal rules, the cell surface and the frame
  read shifts and information alone, so their bars (`HEIGHT_SIGMAS`,
  `MAX_CHI2`, `MAX_HEIGHT_SIGMA`, `OFF_PARALLAX_PX`, `HYSTERESIS_SIGMAS`,
  `REVERSAL_SIGMAS` and the surface's constants) are in σ of a shift or in
  half-extents by either reading.
- **One policy for a flagged view.** What the run does with what the
  colour test flags (the bar a sample is flagged over, and the flagged
  share over which a view is left out of the fit with its geometric bits)
  is read from one value, `FlaggedViewPolicy` in
  [masked_plane/colour.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/colour.rs),
  which `masked_plane` sets once to `FlaggedViewPolicy::STRICT` under the
  colour reading and hands to the cells' reading and to the rows. With the
  reading off it sets none, and the rows put no view over the limit.
- **When the colour test is read.** `ValueColourTest` reads the base's
  test once per call and keeps it for the call's later readings. Under the
  colour reading `masked_plane` reads it before the Grown Plane stage, for
  the fit; with the reading off a pass reads it only where it decides a
  measured surface's bits, after the turn, so a call that measures no
  surface reads none, as before the reading was built.
- **The colour reading shares the colour test's arithmetic.** A crop is
  taken into the common colour space and a pair's expected variance read
  by `ColourTest::crop` and `ColourTest::pair` in
  [inconsistent_colour/crop.rs](../../../crates/sfmtool-core/src/reconstruction/inconsistent_colour/crop.rs),
  which call the functions that step's statistic reads a view against one
  other view with (the blur levels and the blur, the level-and-chroma
  basis, the expected variance, the part of a value outside a range), so
  the two cannot differ in the expected error. What is the step's own is
  the search, in `colour`.
- **The passes.** `masked_plane` runs the Grown Plane stage once and then
  `masked_pass` until a pass flags no further view over the limit, which
  with the colour reading off is after one pass. A pass
  is the masked fit, the surface and the turn. Each pass after the first
  starts from the plane the first started from and lays its views, its
  reference and its grid from the views that are left, so its answer is
  that of the same track without the observations left out.
- **The rounds are a function of a reading.** `rounds` takes a closure that
  reads a plane, so the loop's rules (the damping, the cap, the read-back
  halving, the reversal, the round limit, the warm start's first round) are
  tested on synthetic readings with no render.
- **Order of work.** Each round renders every chosen view in parallel, then
  reads each other view against the reference in parallel; a view's reading
  depends on its own render and the reference's alone, and the heights, the
  mask and the fit are taken in cell and view order, so the result does not
  depend on the thread count. The progress is cancelled between rounds, inside
  the renders and inside the Grown Plane stage.
- **Phases.** The step opens the overview phase `masked plane normal` over
  everything after its settings are checked, the surface's write and the
  reading through it included, and under it `rounds`, which counts the rounds.
  The Grown Plane stage's phases (`grown plane normal` and those under it)
  nest under the step, and the evaluation's (`localize`, `reference view`,
  `scores` and the rest) under `turn` and `read again`. A detailed
  `Progress` adds, under the step, `setup` (the views' directions, the views
  chosen and the reader with its kept regions), then, in a value that holds
  patch surfaces, `surface cells` (the last plane read once more against every
  `in` view), `cell surface` (the cell surface, the extended cells and the
  centre's plane and normal), `heights` (the frame turned to that normal and
  the texels' heights in it), `turn` (`turn_and_read`, also where no surface
  is measured), `texels` with `agreement renders` (the candidate surface and
  every observed view rendered through it), `membership` (the members by
  agreement, those kept and their heights) and `visibility bits`, `surface
  write` (the rows into the track's patch surface) and, where the surface
  moved, `read again`. The call that reads the base's colour test (§ "The
  colour rule") reports that step's phases `read noise floors` and `read
  null views` under the step, before the Grown Plane stage, with detail on
  or off; a call that finds the test read, or a base it cannot be read
  from, reports neither. A pass that measures no surface adds `colour
  test`, its reading of the test on the flat square, and each further pass
  opens `setup`, `rounds` and the phases after them again. Under `rounds`, and under `surface cells` for its one
  reading, it adds per reading `crops` (the read square laid on the plane and
  every view rendered, in parallel, with no phase per view),
  `reference cells` (the reference's templates, structure and noise), `view
  offsets` (each view's offset search), `cell shifts` (each view's cells
  searched for at that offset) and `classes` (the heights, the classes and the
  mask), and under `rounds` a `tilt fit` per round that fits one. These are
  stages of a reading, each opened once per reading on the calling thread
  around the parallel work over the views, never inside a view's task or a
  cell's loop: a phase per view would be opened from several threads at one
  depth, which a collector that keeps one open phase per depth cannot hold
  apart, and a phase per cell would cost more than the cell's search. With
  detail on, each view's offset is searched for in one parallel pass over the
  views and its cells in a second, so the two searches are timed apart; with
  it off they run in one task per view. A view's reading is the same either
  way, so the step's track and report are the same with detail on and off.
- **The margin.** Each view is rendered one sample wider than the larger of
  its offset reach and the cells' reach, so the four neighbours a parabola reads
  around a shift on the offset search's bound are inside the render. A cell's
  shift on its search bound is not measured, so its neighbours past the bound
  are never read.
- **Cost.** A round costs its renders: the cell search is summed-area-table
  ZNCC per cell within four samples, and the fit is a normal matrix of at most
  16 unknowns (the tilt's two and two offsets for each of up to seven views
  besides the reference). On real points the step costs several times the grown-plane
  normal's time per point (a few tenths of a second of one thread at the
  median). Over a reconstruction that holds patch surfaces, the texels'
  membership renders every `in` view once more, an `R × R` tile each, and the
  colour rule renders each view of a calibrated image once more at the same
  size and applies the colour test's rule to the point's views. On the
  `dino_dog_toy` ground truth, whose points have 19 views each, the `visibility
  bits` stage summed over the points is 52 s of processor time with the colour
  rule and 2.8 s without it, of about 1,130 s for the step, and the colour test
  is read from the value once in 4 to 6 s
  ([masked-plane-colour-rule-measurements.md § Wall time](masked-plane-colour-rule-measurements.md#wall-time)).
  Those figures are of a point read by ZNCC. A point read by colour costs
  1.8 to 3 times as much, more with more views: each crop is taken into the
  common colour space, the search sums three planes with a weight per
  sample where the ZNCC search reads one plane from summed-area tables,
  and a point is run again for each pass that leaves a view out
  ([§ The fit read by colour](masked-plane-colour-rule-measurements.md#the-fit-read-by-colour)).

## Determinism and precision

The renders, the moved render's bilinear interpolation and the noise estimate
are `f32`, as the crops are: grey values in `[0, 1]` from 8-bit photographs.
The noise estimate sums its Laplacian responses in `f32`, each row and then
the row sums, whose rounding is about `(rows + columns) · 2⁻²⁴` of the total,
under `10⁻⁴` for the largest render, against the two digits the noise bars
need. The cell templates and their ZNCC are the cell registration's `f64`.
Every per-cell quantity (a shift, its information, a height, its χ²) and the
tilt fit are `f64`: there are a few hundred cells per view, so the precision
costs nothing measurable, and the per-cell heights and the tilt fit solve
normal equations whose conditioning falls with the baseline. The texels'
membership sums its windows in `f32`, as the texel agreement reading does, a
window being at most nine samples of each view; the membrane fill and the
heights are `f64`. By colour, the crops in the common colour space, the
weights and a window's misfit are `f32`, as the colour test's statistic
is: their inputs are 8-bit stored values and a misfit is compared with
other misfits of the same arithmetic, a window's sum being of at most a
few thousand terms of like size. The misfit is summed row by row in four
lanes, the same way for every shift. The cell's texture, its information
and the shared error's covariance are `f64`, as the ZNCC reading's
per-cell quantities are. A reported cell position is `f32`, computed in
`f64` and stored narrowed: a coordinate of a photograph up to 16,384 px wide
keeps 0.001 px, against a cell's shift measured to some hundredths of a
sample, and the array is half the size. The answer is the same for any
thread count.

## Constants of the masked fit

The settings' defaults are `MaskedPlaneNormalOptions::default()`, and the
constants are beside them in
[masked_plane.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane.rs).

| Constant | Value | Meaning |
|----------|-------|---------|
| `MIN_READ_SAMPLES`, `MAX_READ_SAMPLES` | 48, 1,024 | the bounds on the read square's side at any settings (§ [The read square and its cells](#the-read-square-and-its-cells)) |
| `READ_SAMPLES_PER_PATCH_SAMPLE` | 2 | the most read samples per patch sample along the read square |
| `MAX_CELL_SIDES_READ` | 128 | the most cells' sides the read square may be, 7 times the defaults' 18 |
| `MAX_VIEWS` | 8 | the most views read, the reference among them |
| `MAX_VIEW_ANGLE_DEG` | 85° | a view farther than this from a round's plane is not read in it |
| `CELL_REACH` | 4 samples | how far a cell's shift is searched for: half a cell |
| `MIN_VIEW_ZNCC` | 0.5 | a cell's shift in a view is measured only where its best whole shift scores this; not read at a point read by colour, where the colour test's bar decides (§ "The colour reading") |
| `SHIFT_FLOOR_SAMPLES` | 0.05 | the floor on the precision of one cell's shift |
| `MIN_CELL_COVERAGE` | 0.95 | under this share of the reference's render on the photograph, a cell is unseen |
| `HEIGHT_SIGMAS` | 3 | a height this many σ off the plane (and past `OFF_PARALLAX_PX`) is off it |
| `MAX_CHI2` | 4 | over this χ² per degree of freedom, a cell has no one height |
| `MAX_HEIGHT_SIGMA` | 0.5 half-extents | over this height σ, a cell is unknown |
| `OFF_PARALLAX_PX` | 1 px | a height is off only where it moves the widest view this far |
| `HYSTERESIS_SIGMAS` | 1 | how far past a bar a cell must go to change class |
| `OVERLAP` | 4 | the cells' information is divided by this, for shared samples |
| `HUBER` | 2 | Huber's constant on a row's whitened residual |
| `FIT_ITERATIONS` | 5 | the tilt fit's reweighting passes |
| `MAX_ROUNDS` | 25 | the most rounds |
| `DAMPING` | 0.6 | the share of the fitted tilt each step takes |
| `MAX_STEP_DEG` | 8° | the longest step |
| `CONVERGED_DEG` | 0.15° | a fitted tilt under this ends the fit, taken whole |
| `REVERSAL_SIGMAS` | 2 | a reversing step under this many σ ends at the middle of the swing |
| `READ_BACK_DROP` | 0.01 | a fall in the fitted cells' mean match at the plane over this halves the step: their ZNCC there, or by colour one less their misfit there over twice the reference's variance |
| `MAX_STEP_HALVINGS` | 3 | halvings before the plane before the step is kept |

## Testing

The pieces are tested on synthetic readings in
[bench/normal/masked_plane/tests.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/tests.rs):
the cap on the read square's side is twice the patch resolution over the read
square, 144 at the defaults, within its bounds; a patch larger than the cap in
photograph pixels is read at the cap, a smaller one at one sample per
photograph pixel made even, and a tiny one at the floor; a corner of cells
on another plane is classed off and left out of the mask; a height under the parallax bar stays a member; an untextured cell is unknown
and joins the mask only where members enclose it; a ring of off cells cuts the
members outside it off from the centre; a texture of stripes informs only the
direction across them; a cell near a bar keeps its class at the reading
before (a member 3.5 σ off stays a member and an off cell 2.5 σ off stays
off, and a χ² of 4.5 or 3.5 keeps a member or a no-height cell), while with
no reading before the plain bars class it; the tilt fit recovers a tilt with
each view's offset free, and from one other view; and, with a reader that renders nothing, the
rounds converge with each step shorter than the last, a step the read-back
refuses is halved three times and the plane before it kept, the round limit
ends the fit after its steps, a round with no textured cell ends `TooFewCells`
and one with no reference `NoReference` with the start kept, a round with no
textured cell after a step ends `TooFewCells` where the step left the plane,
and a warm start's first round fits the cells it carries; the state a fit
leaves gives each cell the centre its grid classed it at, half a cell from
the next, and none for a cell past the last or a half-extent of zero. The cell search
by ZNCC is pinned to the last bit on a view whose content moves from cell
to cell, so a change to the ZNCC reading fails there. The colour reading is
tested in the same file on crops of stated colours, read through the demo
scene's colour test: a view that shows the reference's content two samples
right and one up has that offset found within a tenth of a sample and no
shift left in any cell, and read with no offset taken every cell's own
search finds the displacement within a quarter of a sample; a view 75
levels brighter in every channel, twice that test's bar, is measured by
ZNCC in the cells an identical view is, with the same match at the plane,
and by colour in no cell, with a match at the plane lower by more than ten
times `READ_BACK_DROP`; a view clipped under every sample has its offset
found and its cells measured as an unclipped view's are, and the same
brighter view clipped everywhere is measured in the cells the cell's test
refuses it in unclipped, since that test counts no clipped sample; a
shared colour error of a stated variance over
gradients of a stated sum takes the information along that sum to the
value its formula gives and leaves the other direction, takes none where
the gradients sum to nothing, turns with the cell, and gives none to a
cell that had none; a ramp, whose gradients all point one way, is read
with under two thirds of the information of a wave of the cell's width
with smaller gradients, in every cell; and the strict policy's two limits
are those of clearing inconsistent colour, a view at the limit being under
it and one texel more over it. Reading the positions at a place is tested
in the same file on rows that are straight-line maps of a grid of 11 cells
a side: a place between cells named through either row has the other row's
answer where that row's map puts the place, within 10⁻⁶ px, and the naming
row's entry is the pixel given; a place 0.3 cell steps past the outer
cells' centres, and one 0.4 steps in from a corner of them, has an answer
and one 0.7 steps past, or far outside, has none; a view with eight
matched cells about a place has an answer there and with seven has none,
while the reference still names the place and the view itself cannot; two
cells put 3 px and 2 px from their places leave the answer beside them
where it was, within 10⁻⁶ px; three cells put 300 px, 10 px and half a
pixel from their places, each hidden by the one before until that one is
left out, leave it there too, which takes the three passes (two leave it
0.03 px off and one 0.9 px); on a reference row that bends by 0.3 px times
the square of the column, a pixel that row shows at a place gives back the
other row's position of that place within 10⁻⁶ px, where a search stopped
at its first step shorter than a cell is 0.06 to 0.09 px off; a row whose
cells lie on one point or on one line of its photograph has no answer and
names no place, while a row shrunk until a cell step spans 0.017 px still
answers and one shrunk to 0.007 px a step does not; and a row past the
last, a pixel that is not
finite, rows that are not one per image of every cell, no rows, and a grid
of fewer than two cells a side have no answer.

The step is tested end to end in
[bench/tests/masked_plane_normal.rs](../../../crates/sfmtool-core/src/bench/tests/masked_plane_normal.rs)
on synthetic scenes, four pinholes 25° around a textured plane with noise of 2
grey levels: the masked fit alone from 6° off settles within half a degree with
the patch's square on the plane; from 40° off, Grown Plane brings the start
within 10° and the fit finishes within half a degree, the track turned once;
from starts 6° off on three sides it returns to one normal within 0.3°; a
second surface beside the patch, stepped back and turned 40°, is left out of
the mask and the fit stays within a degree; two views converge within a degree;
a second call from the first's state uses it and stays put, and a state for
another half-extent or a wider grid, or read with another value of any setting
of `MaskedPlaneReading`, is ignored with its reason; at the default start a
usable state skips the Grown Plane stage and the patch stays within 0.2°, while
an unusable one leaves the stage to run; a start 89° off, which puts every view
past the view-angle bar, ends `NoReference` with the start kept; and a bearing,
bad options and a cancel are refused or stop the step. Reading at the
keypoints is tested there on the same plane, under a texture of smooth noise
that repeats nowhere, photographed by four cameras of
a focal length of 1,600 px, each pose then given a camera centre moved
across its line of sight so that it projects the point 55 to 70 px, more
than two patch widths and more than eight times the offset search's reach,
from where the photograph shows it, with every keypoint where its
photograph shows the point: from 6° off, the masked fit reads all three
views against the reference and settles within half a degree, the bar of
the same plane through right poses, since the slid squares' distance changes
a render's scale by at most 0.2% there, and moves no keypoint; the same
track with its keypoints removed, which is read at the projections, ends
more than 1.5° off the plane, three times that bar (13° where the test was
written, further off than it started, turned by cells that match by chance
at a ZNCC over `MIN_VIEW_ZNCC`). The texture is noise because a sum of
plane waves, which the other scenes' texture is, still correlates with
itself 60 px away in the waves whose phases happen to agree there, and a
fit read at the projections then follows those waves to the plane. And on
the scene of right
poses, where every keypoint is within 10⁻⁴ px of its projection, the fit of
the track is the fit of the same track with one keypoint removed and with
all of them removed, each view with no keypoint being read at the
projection, within 10⁻⁶ degrees and with the same reference, views, outcome,
rounds, member cells and classes; a view left out for having no keypoint
would give the fit of two views against the reference, not of three. And
with every keypoint 1 px from its projection, each in another direction,
the fit reads all three views against the reference and ends within 0.3°
of the plane (§ [Where a view is read](#where-a-view-is-read)).

The cells' positions are tested there against the photographs: the place
of the surface that the reference's photograph shows at its position of a
cell is found by casting that pixel's ray from the camera the photograph was
taken with, and each other view's position of the cell is compared with
where the camera its photograph was taken with projects that place. On the
textured plane through right poses, with the keypoints where the photographs
show the point and again with each 1.5 px from there in another direction
(so that each view's offset is over a pixel), more than three quarters of
the cells are matched in the three views and every matched cell is within
half a pixel, half of them within 0.15 px (0.26 and 0.06 where the test was
written, every cell matched), and the track and the rest of the report are
those of the step run without the positions, which reports none. Through
the poses of the wrong-pose test, which project the point 55 to 70 px from
where the photographs show it, the same bars hold against the cameras the
photographs were taken with (0.30 and 0.09). And on a plane that folds 8°
away from the cameras 1.1 half-extents from the centre, about a line along
neither axis of the read square, every matched cell is within 0.6 px of
where the photograph shows the folded surface (0.38, the median 0.06), more
than a hundred of them (119) cells past the fold that the view shows over
1.2 px, and up to 3.9 px, from where it would show the plane on the
reference's ray. That test also checks which cell each position belongs to,
in two ways. The height the state gives each cell is within 0.1
half-extents of the folded surface's height where the reference's
photograph shows it at that cell's position (0.05). And each position in
the reference's row is within half a pixel (0.06) of where the reference's
camera shows the centre of the cell of that index, laid out from the
state's `side`, `spacing`, `cells_per_side` and `reading.cell_side` on the
answer's plane. When
the test was written, positions with the cells transposed, with the rows or
the columns reversed, or moved along the row-major order by one cell or by
one grid row with wrapping, failed both checks (heights 0.35 to 0.41 off,
places 61 to 91 px off). Positions one cell along the rows or the columns
from their own, in either direction, failed the second by 4.2 to 4.3 px and
passed the first, so the second check is the one that catches those.
The Python test, on a point of seoul_bull, checks
that the binding returns the array only when asked, of the stated shape and
type, the reference's row about its keypoint and each other view's matched
cells within the read square's reach of its own. The translations that
place keypoints from the positions are tested in
[bench/tests/keypoints_from_cells.rs](../../../crates/sfmtool-core/src/bench/tests/keypoints_from_cells.rs)
([editable-track.md](editable-track.md#benchtestskeypoints_from_cellsrs)),
and their bindings by a Python test on the same point: a translation by
half a patch width given the estimate back reports `used`, places some of
the estimate's views and only those, each within 3 px of where it is
carried, with the centre and the frame those of the carried move; a drag
through a view of the fit leaves that sighting on the pixel; an estimate
whose `cell_position_images` name one image twice is `ignored` with the
reason and gives the carried keypoints; and an estimate with no positions,
with no `cell_position_images`, or with an entry of the wrong type or a
count that is negative or too large, raises `ValueError`. The positions
test checks that each row's image is its observation's.

The renders are tested in
[masked_plane/crops/tests.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/crops/tests.rs):
a view too oblique to the plane or centred at the point is left out, the grid's
axes come from the patch's, and the renders of a photographed plane line up;
and a view whose pose holds its camera 0.2 scene units across its line of
sight from where the photograph was taken, 10 px of the point's projection,
lines up read at its keypoint as it does through the right pose, with its
camera standing against the grid within the slide's second order of where
the photograph was taken from, and read with no keypoint differs from the
first view's crop by more than three quarters of what a crop moved two
samples does.
The structure tensor of a ramp, the noise threshold, the information floor and
the Immerkaer estimate, on white noise over a slope, are tested in
[masked_plane/texture/tests.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/texture/tests.rs).

The measured surface's rules are tested on synthetic readings in
[masked_plane/surface/tests.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/surface/tests.rs):
an enclosed region with no height is filled and included, one off the plane
past the continuity bound and measured by two views is left out as an
occluder, the same region measured by one view is included, and one on the
read square's edge stays out; a member within 2σ of its local plane reads
0 and one further keeps its height less the garrote's shrink; an occluder
over the centre gives no centre texel and no cell at all no texel; a plane
reads 0 everywhere from a frame raised off it; a cell raised 10σ at the
centre leaves the centre texels' mean at 0 and the square's corners near the
centre plane; a plane sloping far past its noise turns the frame to its
normal, where every texel lies on the plane and reads 0; the same slope
under a checkerboard scatter of 7.5σ is not significant, keeps the frame,
and is taken out of every cell height and nothing else, so a second fit reads
no slope, and the stored surface plus the removed plane is the measured one
in the world; the significance of an exactly fitted slope is the one its
weighted normal matrix and the overlap give, and the frame turns at 1.001
times the slope at the bar and not at 0.999 times it; a cell raised 25σ on a
sloping plane counts in the slope's noise at the weight Huber's reweighting
left it; a step in the surface hides
the texels below its line of sight from a low camera on its side and none
from the other side or from above, a camera behind the frame sees nothing,
and no excluded texel has a bit; a shift of 4.5 χ² per degree of freedom is
no evidence against the surface and one of 18 is, but not where the view
found no match; such a shift unsets a view's bits but not those of the
stored bitmap's reference; and a view the colour test judges loses the bits
the test flags and none for its cell shift, while a view beside it that the
test does not judge is cleared by its cell shift, and the stored bitmap's
reference and the view the cells are cut from each keep every bit the
geometry gives them though the test flags them. The texels' membership is tested on stated masks
in
[masked_plane/surface/membership/tests.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/surface/membership/tests.rs):
the membrane fill between two held edges is linear and leaves a texel no held
texel reaches unset; a block joined to the body by a link one texel wide is
cut and one joined by a link two wide is not, the link's first texel staying;
a surface too thin for the square is left as it is; a measured piece cut off
from the centre stays out with the members nearer it, while members nearer
the centre's component are kept; at `R` of 12, 13, 24 and 25, a main piece
around an unjoined centre is kept with the centre texels as an island and no
texel between them included, for a wide hole and for the least one, whose
excluded texels beside the island would each be a small hole of their own; a
main piece to one side gives no surface, nor does one that leaves a gap of
exactly half a turn, while one more texel past the half turn gives one; of two
equal pieces the one that holds the centre is kept, one texel more on the
other gives no surface and one fewer drops it; the neck cut of a main piece
without the centre keeps its largest part, and one that closes around the
centre only by a link one texel wide gives no surface; a large main piece
joined to a small part around the centre by a link one texel wide is kept with
the centre texels as an island where it surrounds the centre, and gives no
surface where it lies to one side, also with the centre on the link itself; of
two equal parts joined by such a link the one that holds the centre is kept; a
kept piece with no held height keeps the candidate's; an enclosed hole of 4
texels is filled while one of 5, or one on the square's edge, is not; a
measured centre texel that meets the rest only at a corner, or by a spur one
texel wide, is kept through the neck cut; by colour, a texel one of three
compared views is flagged at is a member, one two of three are flagged at is
not, one a single view reads is not, a view the test does not judge counts for
nothing, two views that differ at a texel leave it out, and with no view
compared anywhere the measured texels are the members; a view flagged at
193 of 576 compared texels is named as over the limit of a measured
surface and one at 190 is not, the limit of a flat square is a half, and
such a view, the stored bitmap's reference and a view left out of the fit
are judged on the geometry alone; and for 2 to 64 views at `R` of 8, 12 and 24,
every scramble keeps any two views' sources at every texel at least the least
gap between two of the lattice's rounded shifts apart, a gap of at least
`⌊R / g⌋ − 1` and at least 1, two views get three scrambles and more get
four, and no scramble is a translation of another. End to end, through
`refine_normals`, in
[bench/tests/masked_plane_surface.rs](../../../crates/sfmtool-core/src/bench/tests/masked_plane_surface.rs)
on the four-view scenes: a textured plane from 5° off is measured flat within
a tenth of a half-extent, over 95% of the square included, the centre at 0,
every observation seeing every included texel, the saved file valid, the
readings read with no scores in a value with no bitmaps, and the bitmap
carrying colour at every included texel in one with them; a plane with a
corner over which each view sees the texture shifted by its own amount, and a
band with no texture, is measured with the corner left out (under 30% of its
texels included, the window of a texel at its inner edge reaching onto the
surface the views agree on), more than 90% of the band kept, which the cells
alone leave out in part, and more than 95% of the rest included; a textured
plane with a square around the point the views disagree over is measured as the
piece around it with the four centre texels as an island, in a file the
format's verifier accepts; a roof the views agree on only to one side of the
point is not measured, says why, and is turned to the masked fit's answer, on
the bench and in a run alike; a 15° ramp half a half-extent long on either side
of the point, with flat ground beyond, is measured and turned more than 1° away
from the masked fit's answer to the slope of its cells, and with one of the four
views showing something else over a strip that holds the point it is not
measured and faces the answer; and a roof of 15° faces through the point, with each of its four observations
as the stored bitmap's reference, is turned to within 7.5° of the ridge's
bisector, its heights falling away from the ridge at 0.8 to 1.2 of the true
slope, and its reference sees every included texel. On the bench, the
roof's measured track, fitted or slid 0.9 half-extents, starts its next masked
fit from its own frame with the Grown Plane stage skipped for the measured
surface, while slid 1.1 half-extents, tilted 2° or put on the bench unmeasured
it runs the stage; tilted 20°, committed and put on the bench again, it
continues from the turned frame. Each run there is over a value given patch
surfaces, every point unmeasured. A masked fit made to end with too few member
cells measures no surface and turns the patch to the masked fit's answer, both
before its first step (a per-cell state that selects no cell) and after a step
(one that selects every cell, with a bar on a height's σ that
no later round's cell clears)
([bench/tests/refine_normals.rs](../../../crates/sfmtool-core/src/bench/tests/refine_normals.rs)).
From Python, on the `seoul_bull` photographs with noise painted over a part of
a point's patch, its own in each view, a patch with all but its left or its
right side painted is not measured and keeps the normal a run without patch
surfaces gives it, and one with a square about the point painted is measured
with the centre texels as an island
([test_refine_all_normals_rust_bindings.py](../../../tests/rust_bindings/ops/test_refine_all_normals_rust_bindings.py)).
The parts are painted because which texels the views of a real point agree at,
where they agree on only part of its patch, changes with the few grey levels by
which a decoded JPEG differs from one processor architecture to another
([../camera/reading-and-writing-images.md](../camera/reading-and-writing-images.md#which-decoder-reads-a-jpeg)).
On the bench, in the same file as the run's: the step on the roof's track,
committed, stores exactly the status, height codes, visibility bits and patch
frame the run stores for the point; over a value with no patch surface it
measures none, its report names none and the commit adds none; a measured
track tilted 6°, or slid three half-extents, commits the rows
`replace_point` carries from the committed surface (resampled after the tilt,
unmeasured after the slide), a fit leaves the rows as they were stated, and
the committed point put on the bench again carries the same rows; and an
observation turned `out` takes its bits with it, one turned `in` after the
step gets the default row, and deleting an image renumbers the later images'
bits.

The colour reading and the colour rule are tested end to end in
[bench/tests/masked_plane_colour.rs](../../../crates/sfmtool-core/src/bench/tests/masked_plane_colour.rs)
on the demo scene's 79 five-view points, calibrated with no colour test
stored, in a value given patch surfaces, with a square of one photograph
tinted red at a corner of one point's tile. With the colour reading off,
its default: the view under the tint loses between 30 and 140 of its 576
bits, the block covering about 80 texels, and no other view loses one,
while with no image calibrated the same photographs clear under a quarter
of those texels; with every image but the tinted one calibrated, that view
has exactly the bits of a value with no image calibrated, the codes are
that value's, and a second tinted view of a calibrated image is cleared; a
model with a vignetting curve that calibrates no image gives the normal,
codes and bits of the same value with no model, reads no point by colour,
and neither reads a colour test, with the reading off and on; a wide tint
in the photograph of the stored bitmap's reference view, and in that of the
view the cells are cut from, leaves that view every bit while a tinted view
that is neither loses its own, and the same wide tint in a view that is
neither reference clears at least 100 of its bits and leaves it in the fit;
and a photograph tinted everywhere leaves the calibrated value's normal and
codes exactly those of the value with no image calibrated, with no view
left out. With the colour reading on: with every image but the tinted one
calibrated the point is read by ZNCC, its normal and codes those of a value
with no image calibrated, and with every image calibrated it is read by
colour and says so; a tint over the middle of the tile in either reference
view's photograph leaves that view every bit and no view left out, and in a
view that is neither reference puts that view over the limit; a view under
a wider tint is left out of the fit, keeps every bit the geometry gives it,
and from one start the normal, the codes and the other views' bits are
exactly those of the same track without that view's observation, while a
view under the corner tint stays in the fit with its bits under the tint
cleared, and with the reading off the view under the wider tint stays in
the fit with at least 100 of its bits cleared; on a track of two views, one
of a photograph tinted everywhere, the tinted view is flagged over the
limit and named, and is not left out, since a fit needs two views, while
with a third view it is left out; and a photograph tinted everywhere
changes the normal of a value with no image calibrated by under a tenth of
a degree and leaves the included texels as they were, while over the
calibrated value, with the colour test read from the photographs as they
were, its view is left out of the fit and the normal is another than the
ZNCC reading's. The bar and the
minimum region one point on the bench reads are those clearing inconsistent
colour reports for the same value at its defaults, a version cloned from
the value holds the same test and a cancelled call still gets it, a
cancelled call on a value whose test is not read keeps none, and
`refine_normals` over the value stores for the point the codes and bits the
bench measured. With views built as the viewer's bench builds them, a
photograph for each image of a track that has no observation in one image
and a one-pixel placeholder for that image, a call on a base with no test
reads none and keeps none, reports `PhotographsMissing` with its sentence,
and writes exactly the codes and bits of the same call over a value with
no image calibrated; fewer views than images is refused and not kept; and
once the base holds the test read from every photograph, the same call
with the same views reports `Applied`, writes the same codes and clears the
tinted view's bits. With the colour reading on, such a call on a base with
no test reads the point by ZNCC, and one on the base that holds the test
reads it by colour and says so in its sentence. Over the
same value with every observation in one image taken out, and a placeholder
for that image as the viewer's whole-value runs give one, the test is read
with the bar and minimum region read from all five photographs, a call
reports `Applied` and clears the tinted view's bits, and `refine_normals`
reports `Applied` and stores those bits; with a placeholder for an image
the points do observe, `refine_normals` and `fill_surface_gaps` report
`PhotographsMissing`, and a run of the grown-plane normal reports no colour
test. Over the same value with the test its calibration would read from
the tinted photographs stored in its colour model, the base's test is the
stored one, equal to the test read from every photograph of the value that
stores none, with no photograph read; a call with the bench's views and a
placeholder reports `Applied`, clears the tinted view's bits and writes
exactly the bits the value that stores none writes once its test is read;
and a call on the whole track writes the codes and bits `refine_normals`
stores for the point.

The phases are tested in the same file, on the textured plane from 5° off in a
value given patch surfaces, every point unmeasured, which runs every stage
(Grown Plane, rounds that step, the surface measured and moved, so it is read
again): the track and report are the same with detail on and off; the
overview reports `masked plane normal` and none of the detail phases; the
detailed run reports `rounds`, `grown plane normal` and `read again` one depth
under `masked plane normal`, and each detail phase (§ "Implementation notes") one depth under the phase it
belongs to, the reading's stages more times than the fit had rounds and once
under `surface cells`, and a `tilt fit` per round. Through `refine_normals`
on the same value, a detailed run sends under `refine normals` the step's
phases summed by path, `masked plane normal` noted `1 run`, `rounds` under it,
one `crops` row for each of its two paths with its count of runs, and the
message that the stages are summed, and the value and report are those of an
overview run, which sends none of them. The tally's arithmetic is tested in
[refine_normals/stage_totals.rs](../../../crates/sfmtool-core/src/bench/refine_normals/stage_totals.rs):
two points' phases, one with a child phase the other lacks, are summed by path
and sent nested, in the order they first opened, with their runs.

The binding is tested in
[test_bench_normal_rust_bindings.py](../../../tests/rust_bindings/bench/test_bench_normal_rust_bindings.py)
on a ground-truth point: the report carries both stages and the masked fit
starts where Grown Plane leaves the patch, `start="given"` starts from the given
normal, a returned state is taken back and one for another half-extent is
ignored, on a four-view point the two calls after a first, each handed the
track and state the call before returned, skip the Grown Plane stage and turn
the patch less than half a degree each, and bad settings, a bad class word and
a cluster are refused. Over that ground truth the step measures no surface and
the track carries none; converted to patch surfaces, the track carries the
point's unmeasured surface, the step measures one, and its commit stores the
status, height codes and visibility bits `refine_normals` stores for the
point, and run again on the track it turned, the step skips its Grown Plane
stage for the measured surface. Calibrated, the same point is read by ZNCC
with no view left out by default, and by colour with
`colour_reading=True`, its report listing the views left out and those over
the colour limit as observation indexes.

## Non-goals

- **The Grown Plane stage read by colour.** The stage fits its plane by
  ZNCC at every point, also where the masked fit reads by colour
  (§ "The colour reading").
- **Stored readings in colour.** The rows' scores, shifts and
  self-similarity are ZNCC readings at every point, as the file's columns
  say.
- **Moving the centre or the keypoints.** It turns the patch about its centre
  and moves neither, like the grown-plane normal. It reads the keypoints and
  takes them as right.
- **Correcting a pose.** The step moves no camera. It reads each view at
  its keypoint, so a pose that projects the point in the wrong place does
  not misplace the view, and it estimates the normal against the poses as
  they stand: the direction and the distance each pose reads its view from
  are part of the estimate
  (§ [Where a view is read](#where-a-view-is-read)), and the normal improves
  as the poses do.
- **A curved surface model.** It fits one plane to the cells on it and leaves
  out the rest; it does not fit curvature.
- **Storing the per-cell state.** The state lives in memory, in the caller's
  hands; the `.sfmr` file stores the normal the step turned the patch to and,
  over a reconstruction that holds patch surfaces, the patch surface measured
  from its cells (§ "The measured patch surface"), not the cells themselves.
- **Refining the surface texel by texel.** The heights are the cells'
  interpolated to the texels, or a membrane fill where no cell measured one;
  nothing fits a texel's height to the photographs. The agreement that
  decides a texel's membership is read at those heights and moves none.
- **Membership per view.** Which texels are the surface is decided once,
  from every view's agreement, and a texel left out is out for every view.
  Where most views agree over a region and a few see something else, the
  region is kept, and the views that differ lose their bits there by the
  third rule; nothing includes a texel for some views and excludes it for
  others.
## Open questions

The questions still open about the step (the answer's sensitivity to where the
cell grid lies, weakly textured sky passing as members, the narrow capture
range that needs the Grown Plane stage first, the heights of the texels the
membership brings back) are collected, with what is
known of each, in
[masked-plane-normal-open-questions.md](../../drafts/masked-plane-normal-open-questions.md).
