# Masked Plane Normal

A patch in a patch-based reconstruction is a small oriented square standing in
the world at a 3D point, and its normal says which way the square faces. The
masked-plane normal estimates that normal from a wider area than the patch
covers, using only the parts of that area that lie on the patch's plane. It
first runs the grown-plane normal, which fits one plane to the photographs over
the patch itself. It then renders every photograph that sees the point onto
that plane over a square three times as wide as the patch, cuts the square into
small overlapping cells, and measures in each cell how far each photograph's
render is displaced from a reference photograph's. A cell whose displacements
fit one height above the plane, and whose height is near zero, is a **member**
of the plane; a cell at another height, or with no consistent height, is left
out. The plane's tilt is fitted to the member cells connected to the patch's
centre, the plane is turned by part of that tilt, and the reading is repeated
on the turned plane until the tilt left is small. Moving neither the patch's
centre nor any of the point's image positions, it turns the patch to the plane
it ends on.

It is a bench step, `sfmtool_core::bench::masked_plane_normal`: it takes an
editable track at the track stage, as the bench's other normal steps do
([editable-track.md](editable-track.md) § "Estimating the normal"), and gives
the track back turned, with a report of both stages. Python runs it through
`sfmtool.bench.masked_plane_normal`; Track View's *Masked Plane Normal* and the
wire's `fit_bench_track_normal` with `method` `masked_plane` run it at its
default options ([../../gui/track-view.md](../../gui/track-view.md) § "The
toolbar", [../../gui/mcp-server.md](../../gui/mcp-server.md)); and
it is the default step of `bench::refine_normals`, which runs it on every
finite point of a reconstruction ([refine-normals.md](refine-normals.md) §
"Choosing the step") for the viewer's *Refine All Normals ▸ Masked Plane*,
the wire's `refine_all_normals` with no `method` and `sfm xform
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
surface"). The questions about it
that are still open are collected in
[masked-plane-normal-open-questions.md](../../drafts/masked-plane-normal-open-questions.md).

Builds on: [grown-plane-normal.md](grown-plane-normal.md), its first stage;
[pairwise-flow-normal.md](pairwise-flow-normal.md) § "Crops on a common plane",
whose renders, structure tensors and noise significance it reads;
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

/// How the step reads, classes and fits. Defaults in § Parameters.
pub struct MaskedPlaneNormalOptions {
    pub start: MaskedPlaneStart,               // GrownPlaneFirst
    pub grown_plane: GrownPlaneNormalOptions,  // the first stage's options
    pub max_views: usize,
    pub max_view_angle_deg: f64,
    pub read_half_extents: f64,
    pub min_read_samples: u32,
    pub max_read_samples: u32,                 // twice the patch resolution over the read square
    pub cell_side: u32,
    pub cell_reach: u32,
    pub min_view_zncc: f64,
    pub shift_floor_samples: f64,
    pub min_cell_coverage: f64,
    pub height_sigmas: f64,
    pub max_chi2: f64,
    pub max_height_sigma: f64,
    pub off_parallax_px: f64,
    pub hysteresis_sigmas: f64,
    pub overlap: f64,
    pub huber: f64,
    pub fit_iterations: u32,
    pub max_rounds: u32,
    pub damping: f64,
    pub max_step_deg: f64,
    pub converged_deg: f64,
    pub reversal_sigmas: f64,
    pub read_back_drop: f64,
    pub max_step_halvings: u32,
    pub warm_start: Option<MaskedPlaneState>,  // None
    pub fit: FitOptions,                       // the reading the step ends with
}

impl MaskedPlaneNormalOptions {
    pub fn check(&self) -> Result<(), NormalError>;   // BadMaskedPlaneOption(name)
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
    pub spacing: f64,                // scene units per sample
    pub cells_per_side: u32,
    pub outcome: MaskedPlaneOutcome,
    pub rounds: u32,                 // rounds that fitted a tilt
    pub steps_deg: Vec<f64>,         // the angle each of them stepped
    pub normal: [f64; 3],            // the answer, facing as the given normal
    pub masked_turn_deg: f64,        // from start_normal to normal
    pub sigma_weak_deg: f64,         // the last fit's σ, weakest and strongest
    pub sigma_strong_deg: f64,
    pub chi2_per_dof: f64,
    pub noise_scale: f64,
    pub fit_views: usize,
    pub member_cells: usize,
    pub patch: MaskedPlaneShares,    // class shares over the patch's square
    pub read: MaskedPlaneShares,     // and over the read square
    pub renders: u32,
    pub samples: u64,
    pub warm_start: MaskedPlaneWarmStart,
    pub state: Option<MaskedPlaneState>,
    pub surface: Option<MaskedPlaneSurface>,         // what it measured of the patch surface
    pub colour_test: Option<MaskedPlaneColourTest>,  // how that surface's bits were decided
}

/// Whether the value's colour test decided a measured surface's visibility bits.
pub enum MaskedPlaneColourTest { Applied, NotAvailable, PhotographsMissing }

pub struct MaskedPlaneShares { pub member: f64, pub off: f64, pub no_height: f64,
                               pub unknown: f64, pub mask: f64 }
```

### Why it is shaped this way

- **The signature is every normal step's**, so the bench, the viewer's
  background task, the wire and `refine_normals` call it as they call the
  others, and its refusals are `NormalError`'s: a track at the cluster stage,
  one with no patch, a point at infinity (`NormalError::AtInfinity`, before any
  photograph is read, as every normal step refuses it, since a direction has
  no plane through it to read), fewer than two `in` observations, too few
  views, an observation whose image has no view, and settings
  `MaskedPlaneNormalOptions::check` refuses, named as
  `NormalError::BadMaskedPlaneOption`, with the Grown Plane stage's own check
  (`BadGrownPlaneOption`) under `GrownPlaneFirst`.
- **The Grown Plane stage is inside the step**, not a call the caller makes
  first, so one press, one version and one Action Log row cover both, and the
  track is turned once, from the normal it was given to the answer. Its whole
  report is kept in `grown_plane`. `MaskedPlaneStart::Given` runs the masked fit
  alone from the patch's own normal, for a caller whose normal is already near.
- **The per-cell state is a value the caller holds**, not state in core.
  `MaskedPlaneState` is in the report, and `MaskedPlaneNormalOptions::warm_start`
  takes it back. A state is used only when it was laid for the patch's
  half-extent and its grid is one the step lays; otherwise it is ignored and
  `MaskedPlaneWarmStart::Ignored` says why. Used, it fixes the grid, its
  classes continue the hysteresis in the first round, and its selected cells
  (less any the reference no longer sees) are the first round's fit; and under
  `GrownPlaneFirst` the Grown Plane stage is skipped, the masked fit starting
  from the given normal (`MaskedPlaneFit::grown_plane_skipped` is
  `MaskedPlaneSkipReason::PerCellState`, and the report sentence opens *Grown
  Plane skipped for the per-cell state given*). The step
  does not check that the state was read on this patch's placement; a caller
  that keeps states keeps that rule (the viewer hands a state out only while
  the track carries the patch frame the step left it at, § "The toolbar"
  of [../../gui/track-view.md](../../gui/track-view.md)). The state is held in
  memory only: no file format stores it.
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
- **The colour test is the value's, not an option.** Where the step
  measures a surface it decides a calibrated image's visibility bits by
  colour, against a bar read from the whole reconstruction (§ "The colour
  rule"). The step takes one track, so it reads that bar from the base of
  the `EditedReconstruction` it is given and the base keeps it
  (`EditedReconstruction::base_colour_test`, in
  [reconstruction/edited.rs](../../../crates/sfmtool-core/src/reconstruction/edited.rs),
  as the base keeps its reprojection noise level). No caller passes it and
  the signature stays every normal step's. Where the base's colour model
  stores the test its calibration read, the step takes it from there and
  reads no photograph for it, so a caller that decodes only the track's own
  images applies the same test as a run over the reconstruction. Where it
  stores none (a file older than `.sfmr` version 21, or a calibration that
  read none), reading it takes the photograph of every image a point of the
  base observes, which such a caller does not give; the step then decides
  every view's bits by cell shift and its report says so
  (`MaskedPlaneFit::colour_test` is
  `MaskedPlaneColourTest::PhotographsMissing`), so the bits of one point can
  differ between such a call and a run over the reconstruction.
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
(`start` as `"grown_plane"` or `"given"`), and `fit`'s four keywords for the
reading the step ends with; the Grown Plane stage runs at its defaults. Settings
are checked before the photographs are decoded. It returns `(EditableTrack,
report)`, the report's `estimate` with `kind` `"masked_plane"` and every field
of `MaskedPlaneFit`, the Grown Plane stage's estimate dict under `grown_plane`,
the classes as words (`"member"`, `"off"`, `"no_height"`, `"unknown"`,
`"unseen"`), `grown_plane_skipped` as `"per_cell_state"`, `"measured_surface"`
or `None`, and `state` as a dict that `warm_start` takes back. A refusal raises
`ValueError`. The report's `surface` and `included_texels` say what the step
measured of the patch surface (§ "The measured patch surface"), both `None`
over a reconstruction that holds none, and the returned track's
`patch_surface` holds it. No keyword sets the colour rule: the bits follow
the colour model of `edited`'s base, the first call over a base whose model
calibrates an image and stores no colour test reads that base's colour test
before it returns, and
the report's `colour_test` is `"applied"`, `"not_available"` or
`"photographs_missing"`, or `None` where no surface was measured (§ "The
colour rule"). See
[crates/sfmtool-py/src/bench/masked_plane_normal.rs](../../../crates/sfmtool-py/src/bench/masked_plane_normal.rs).

## Theory

### The views

The views read are the track's `in` observations, the first of each image,
as the pairwise-flow normal reads them. Up to `max_views` are chosen: first the
one nearest the mean viewing direction from the patch's centre, which is the
**reference**, then repeatedly the one farthest in angle from those chosen,
ties to the earlier observation. Spreading the views apart in angle spreads
their parallax directions, which is what fixes a height. A view more than
`max_view_angle_deg` from a round's plane is not rendered in that round; a
round whose reference is not rendered ends the fit (`NoReference`).

### The read square and its cells

The read square is centred on the patch's centre, `read_half_extents` patch
half-extents to a side-half. Its sample spacing is set once per call, at about
one photograph pixel of the finest view: `finest` is the largest half-size of
the patch over every `in` view, each measured on a square of the patch's
half-extent facing that view (the square root of the area its half-vectors
span in the photograph), and the square is `2 · read_half_extents · finest`
samples a side, made even and kept within `min_read_samples` to
`max_read_samples`. The default `max_read_samples` is twice the patch
resolution over the read square: the default fit renders a patch at 24
samples a side (`fit.refine.resolution`), the read square is
`read_half_extents` = 3 patch widths a side, and `2 · 24 · 3 = 144`. A patch
the finest view sees at more photograph pixels than that is read at the cap,
coarser than the photograph but at no more than twice the patch's own
resolution; a smaller one is read at the photograph's resolution, never
finer. The default is set from the default fit and read extent; a caller that
changes `read_half_extents` or `fit` keeps the cap at 144 unless it sets
`max_read_samples` too, and so does a reconstruction that stores patch
bitmaps at another resolution. The square's axes on each round's plane are
the reference camera's up direction projected onto the plane and that direction crossed with the
normal, so that every round reads the same cells of the plane's own frame
whatever the start's in-plane turn.

The square is cut into cells of `cell_side` samples, half a cell apart, so
each cell shares half its samples with each neighbour. Each view is rendered
over the square and a margin wide enough for its own offset search and the
cells' search.

### One cell in one view

Each view is first moved by its own offset: the central third of the
reference's patch square is searched for in the view's render, and its best
whole shift refined along each axis by a parabola. That offset takes up the
point's own error along the view's ray, which the plane does not model. Then
each cell's template from the reference is searched for in the moved render,
every whole shift within `cell_reach` samples scored by zero-normalised cross
correlation (ZNCC) from summed-area tables, the best refined along each axis on
its own by a parabola through it and its two neighbours on that axis. A peak
elongated along an edge has an ill-conditioned joint quadratic whose solution,
clamped, leaves the edge; the per-axis parabola across the edge stays on it. A
cell is measured in a view where the best whole shift is inside the search
bound and its ZNCC is at least `min_view_zncc`.

A measured cell's **information** about its shift is the reference's structure
tensor over the cell with the noise's share taken out (the pairwise-flow
normal's significance test), divided by the residual variance of the match,
`max(2 (1 − ZNCC) · var, σ_ref² + σ_view²)`, where `var` is the reference's grey
variance over the cell and each σ a render's noise by Immerkaer's estimator.
The information is floored so that no direction claims a shift more precise
than `shift_floor_samples`. A texture of stripes informs the cell's shift
across the stripes and not along them, so a cell over stripes constrains its
height only through the views whose parallax crosses the stripes.

The **parallax** of a cell in a view is how far its content moves in that
view's render, relative to the reference's, per scene unit of height above the
plane: the difference of the two cameras' in-plane ray slopes at the cell.

### One height per cell

Each view's measured shifts are first recentred on their median over the
patch's own cells (at least three), since the plane predicts the same shift
everywhere on it and the median takes out what remains of the view's offset.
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

- **unseen**: less than `min_cell_coverage` of the reference's render over it is
  on the photograph;
- **unknown**: no view gave it information, or its height's σ is over
  `max_height_sigma` half-extents: too little texture or baseline to say;
- **no height**: its χ² per degree of freedom is over `max_chi2`;
- **off**: its height is over `height_sigmas` σ from zero and moves the widest
  view by more than `off_parallax_px` photograph pixels;
- **member**: otherwise.

Each bar is moved by the cell's class at the round before, by
`hysteresis_sigmas`: a member stays a member until its height clears the bar by
that many σ, an off cell stays off until it falls that far under it, and the χ²
bar is scaled by `(height_sigmas + hysteresis_sigmas) / height_sigmas` either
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
The unknowns are `g` and every view's offset. Each row is weighted by the
cell's information over `overlap` times the noise scale squared (neighbouring
cells share samples, so their information is not independent) and reweighted
by Huber's rule on its whitened residual with constant `huber`, for
`fit_iterations` passes. The tilt's covariance is the inverse of the Schur
complement of the normal matrix with the offsets eliminated, the grown-plane
normal's `schur_tilt`, inflated by the fit's χ² per degree of freedom where
that is over 1. Fewer than four member cells in the mask fit nothing
(`TooFewCells`).

### The rounds

Each round reads the current plane, classes the cells, fits the tilt and takes
a step of `damping` of the fitted tilt, shortened to `max_step_deg` where it is
longer. A damped step is taken because the classes change with the plane: a
full step onto a plane fitted to the last round's mask can land where another
mask holds.

- **The read-back.** The next round first reads the cells the step was fitted
  to at the new plane. Where their mean ZNCC at zero shift falls by more than
  `read_back_drop`, the step is halved, up to `max_step_halvings` times, and
  then the plane before the step is kept (`ConvergedReadBack`).
- **Converged.** A round whose fitted tilt is under `converged_deg` takes that
  whole tilt and ends (`Converged`).
- **A reversal.** A step that turns back against the one before and is under
  `reversal_sigmas` times the tilt's σ along it ends at the middle of the swing
  (`ConvergedReversal`): the fit is oscillating within its own precision.
- **The round limit.** After `max_rounds` rounds the fit ends where the last
  step left it (`MaxRounds`).

`TooFewCells` and `NoReference` keep the start of the round, which in the first
round is the Grown Plane stage's answer. A track of two views is read as any
other, with one view against the reference: the tilt is fixed by the height
varying across the square along that view's parallax and both axes, so it
converges, or stops with one of these reasons and keeps Grown Plane's answer.

### Output

The answer is turned to face as the given normal did, and the track is turned
once, from the normal it was given to the answer, by the bench's tilt with its
tilt cap, and read back, its bitmap rendered, as every normal step ends. No
keypoint is read or written and the centre does not move.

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
`sfm xform --to-patch-surfaces --refine-normals method=masked_plane` measures
the surfaces in one command. The callers are Track View's *Masked Plane
Normal*, the wire's `fit_bench_track_normal` with `method` `masked_plane` and
`sfmtool.bench.masked_plane_normal` on the bench, and the viewer's *Refine
All Normals ▸ Masked Plane*, the wire's `refine_all_normals` with `method`
`masked_plane`, `sfmtool.bench.refine_normals(method="masked_plane")` and
`sfm xform --refine-normals method=masked_plane` over a whole
reconstruction. `MaskedPlaneFit::surface` says what the step measured
(`MaskedPlaneSurface`: `Measured` with its included texels, `NoCellReading`,
`NoCentreTexel`, `NoIncludedTexel` or `TooFewCells`), `None` over a
reconstruction that holds none, and the report's sentence ends with it: `with
a measured patch surface of 512 texels`, or `with no measured patch surface,
as the masked fit found too few member cells`.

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
`max_views` the masked fit chooses. Where the masked fit ended with too few
member cells (`MaskedPlaneOutcome::TooFewCells`), whether before or after a
step, its last round had fewer than four member cells to fit, and a surface
read at its plane would be the few cells left on it: it is not read, and the
point is stored unmeasured, turned to the masked fit's answer
(`MaskedPlaneSurface::TooFewCells` in the run's report). Otherwise, where the
masked fit fitted no round (no per-cell state) or its reference does not see
the plane, there are no cells, and the point is stored unmeasured
(`MaskedPlaneSurface::NoCellReading`).

### Which cells are the surface

The whole read square, three patch half-extents to a side, is used to decide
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
over its σ²), scaled by `overlap` (the cells share samples, as in the tilt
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
included centre texel, the patch is turned to the masked fit's answer instead
and stored unmeasured.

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
3. **Membership by agreement.** At each texel read, over its `3 × 3` window,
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
   it. A texel is left out only where the views differ there by more than at
   all but 0.27% of the texels where they agree, and share no more structure
   than scrambled views do: the views see different things. Where no texel
   is read, or the views agree at none, the reading says nothing, and the
   measured texels are the members.
4. **Anchoring.** The measured centre texels are members, and a centre texel
   that was not measured never is. A member is kept where its nearest
   measured member, by 4-steps through members, lies in the measured
   component that holds the centre. So a texel brought back by agreement
   cannot join a measured piece cut off from the centre to the surface:
   that piece, and what lies nearer it, stays out. The kept members are then
   the 4-component of the centre.
5. **Necks.** Links narrower than `R / NECK_SQUARE_FRACTION` texels (at
   least 2; a link one texel wide at `R = 24`) are cut by an opening by
   reconstruction: the union of the squares of that side that lie inside the
   kept texels, its piece that holds a centre texel, and every kept texel
   within half that side of it by 4-steps through the kept texels, which
   keeps the rim and the corners. The width is a share of the patch, so the
   cut is the same at every `R`. Where no such square holds a centre texel
   nothing is cut. A measured centre texel is kept through the cut, also
   where it meets the rest only at a corner or by a link one texel wide, so
   that the stored centre texels keep the heights whose mean is `0`.
6. **Small holes.** An excluded region that touches no edge of the patch
   square and holds no centre texel is included where it holds at most
   `SMALL_HOLE_TEXELS_AT_24` (4) texels at `R = 24`, scaled by `R²`: at that
   size the views' split over a hole is the residual's own noise over one
   window, so size decides rather than the views.

A measured texel kept keeps its height. A texel brought back takes the
extended cell surface's height where it has one, and is otherwise filled by
the membrane from the kept texels with a height, within the kept texels; a
fill is a mean of heights the codes hold, so it is one they hold too. No
view measures a height at a texel with no texture, so its fill is not a
measurement of the surface there.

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
     `STRONGLY_AGAINST_FACTOR` (4) times `max_chi2`. A cell where the view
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
which that step and this one both call.

- **Which views it judges.** Among the views the rows are written for (the
  track's `in` observations, the first of each image), a view of an image
  the colour model calibrates, where the point has at least two views of
  such images and the view reads a texel another of them reads. Every other view is judged by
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
  consensus; only their own bits are left to the geometry.
- **What it flags.** A view's `q` at a texel is the part of its colour
  outside the range the leave-one-out median of the point's other judged
  views takes within one texel, over the expected error. Its flagged texels
  are the 4-connected regions of at least the minimum region of texels with
  `q` over the bar, found in that step's order: the strongest views first,
  the consensus rebuilt without their flagged texels, and two last readings
  against the consensus of the texels that are not flagged. With exactly two
  judged views nothing says which one differs, and every flag of either goes
  to the view that is not the stored bitmap's reference. The rule has no
  limit on how much of a view it clears: a view flagged at every texel it
  sees keeps its observation with no bit set. Retiring a view flagged over
  much of its patch is clearing inconsistent colour's decision, not this
  step's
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
  ([../reconstruction/colour-model.md Â§ The colour test of a calibration](../reconstruction/colour-model.md#the-colour-test-of-a-calibration)),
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

  A run over a whole reconstruction (`refine_normals`, `fill_surface_gaps`)
  takes the bar before its first point, in a phase `colour test` where it
  reads it, and its report holds the same answer for the whole run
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
  the node's colour model stores one, and otherwise decides by cell shift,
  when a point measured on the bench can hold other bits than *Refine All
  Normals* stores for it on a node whose colour model calibrates images.
  Fewer views than the base has images is the caller's error, refused as
  the step's other readings refuse it, and not kept.
- **What it does not change.** The masked fit, the cells' classes, the
  heights and the texels' membership read neither the bits nor the colour
  test: the plane, the frame, the included texels and their heights are the
  same whether or not an image is calibrated, and a flagged texel leaves one
  view's bits, not the fit. A texel that the views' pooled agreement leaves
  out of the surface (§ "Which texels are the surface") is excluded for
  every view before any bit is decided, so the colour rule clears a bit only
  where the surface kept the texel: with many views, where a few of them
  differ; with few views, where they differ in colour and not in the grey
  structure the agreement reads.

The two tests find different texels. On the `dino_dog_toy` file with
surfaces, the colour rule clears 83,009 texels in 582 views where the
cell-shift rule cleared 61,888 in 6,990 views of the same surfaces, and
1,151 texels are cleared by both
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

The surface's settings are constants in
[masked_plane/surface.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/surface.rs)
and, for the texels' membership,
[masked_plane/surface/membership.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/surface/membership.rs),
not options: no caller chooses them yet. The colour rule has no constant of
its own: its quantiles and pair limits are the defaults of clearing
inconsistent colour (`ClearInconsistentColourOptions::default()`). `CENTRE_SLOPE_SIGNIFICANCE` and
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
| `STRONGLY_AGAINST_FACTOR` | 4 | how many times `max_chi2` a view's χ² per degree of freedom must exceed to count against the surface, for a view the colour test does not judge |
| `AGREEMENT_QUANTILE` | 0.9973 | the quantile of the scrambled renders' `F` a texel's `F` must reach for the views to agree there, and of the agreeing texels' residuals a texel's residual may reach: the coverage of 3σ in one dimension, not set on any data |
| `NULL_DRAWS` | 4 | the most scrambles the bar on `F` is read over, each placing the views in other slots of the lattice (three for two views) |
| `NECK_SQUARE_FRACTION` | 12 | the patch side over the side of the square the neck cut opens with (at least 2 texels) |
| `SMALL_HOLE_TEXELS_AT_24` | 4 | the largest enclosed hole filled whatever the views say, at `R = 24`, scaled by `R²` |

## Implementation notes

- **What is shared.** The renders are the pairwise-flow normal's crops
  (`CropGrid::fixed` lays a grid of a given spacing, half-width and axes, the
  pairwise-flow step's `CropGrid::new` sharing the sights check with it) and
  its structure tensors, significance test, information floor and Immerkaer
  noise estimator; the cell search is the cell registration's
  (`search_window`, the `score_shifts` it searches and `window_zncc_at`, for a
  window the caller places, of which the nine-cell layout's `read_cell` is one
  case; `CellTemplate::from_window`); the tilt's covariance is the grown-plane
  normal's `schur_tilt`; the `in` views and the mean viewing direction are the
  normal steps' shared helpers in `bench/normal.rs`. What is the step's own is
  in its three pieces: `cells` (the cells, each view's reading, the heights,
  the classes and the mask), `fit` (the tilt fit) and `report`.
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
  null views` under the step, before `texels`, with detail on or off; a call
  that finds the test read, or a base it cannot be read from, reports
  neither. Under `rounds`, and under `surface cells` for its one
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
  median) and about a tenth of the pairwise-flow normal's; its masked fit reads
  about as many render samples as the pairwise-flow normal. Over a
  reconstruction that holds patch surfaces, the texels' membership renders
  every `in` view once more, an `R × R` tile each, and the colour rule
  renders each view of a calibrated image once more at the same size and
  applies the colour test's rule to the point's views. On the `dino_dog_toy`
  ground truth, whose points have 19 views each, the `visibility bits` stage
  summed over the points is 52 s of processor time with the colour rule and
  2.8 s without it, of about 1,130 s for the step, and the colour test is
  read from the value once in 4 to 6 s
  ([masked-plane-colour-rule-measurements.md § Wall time](masked-plane-colour-rule-measurements.md#wall-time)).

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
heights are `f64`. The answer is the same for any thread count.

## Parameters

Defaults are `MaskedPlaneNormalOptions::default()` in
[masked_plane.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane.rs).

| Option | Default | Meaning |
|--------|---------|---------|
| `start` | `GrownPlaneFirst` | Grown Plane Normal first, at `grown_plane`; `Given` reads the patch's own normal |
| `grown_plane` | `GrownPlaneNormalOptions::default()` | the first stage's options |
| `max_views` | 8 | the most views read, the reference among them |
| `max_view_angle_deg` | 85° | a view farther than this from a round's plane is not read in it |
| `read_half_extents` | 3 | the read square's half side, in patch half-extents |
| `min_read_samples`, `max_read_samples` | 48, 144 | the bounds on the read square's side; at most 1,024; 144 is twice the default fit's patch resolution (24) over the read square (3 patch widths) |
| `cell_side` | 8 samples | a cell's side, even; cells are half a cell apart |
| `cell_reach` | 4 samples | how far a cell's shift is searched for: half a cell |
| `min_view_zncc` | 0.5 | a cell's shift in a view is measured only where its best whole shift scores this |
| `shift_floor_samples` | 0.05 | the floor on the precision of one cell's shift |
| `min_cell_coverage` | 0.95 | under this share of the reference's render on the photograph, a cell is unseen |
| `height_sigmas` | 3 | a height this many σ off the plane (and past `off_parallax_px`) is off it |
| `max_chi2` | 4 | over this χ² per degree of freedom, a cell has no one height |
| `max_height_sigma` | 0.5 half-extents | over this height σ, a cell is unknown |
| `off_parallax_px` | 1 px | a height is off only where it moves the widest view this far |
| `hysteresis_sigmas` | 1 | how far past a bar a cell must go to change class |
| `overlap` | 4 | the cells' information is divided by this, for shared samples |
| `huber` | 2 | Huber's constant on a row's whitened residual |
| `fit_iterations` | 5 | the tilt fit's reweighting passes |
| `max_rounds` | 25 | the most rounds |
| `damping` | 0.6 | the share of the fitted tilt each step takes |
| `max_step_deg` | 8° | the longest step |
| `converged_deg` | 0.15° | a fitted tilt under this ends the fit, taken whole |
| `reversal_sigmas` | 2 | a reversing step under this many σ ends at the middle of the swing |
| `read_back_drop` | 0.01 | a fall in the fitted cells' mean ZNCC at the plane over this halves the step |
| `max_step_halvings` | 3 | halvings before the plane before the step is kept |
| `warm_start` | `None` | a state a call on the same patch left |
| `fit` | `FitOptions::default()` | the reading the step ends with |

## Testing

The pieces are tested on synthetic readings in
[bench/normal/masked_plane/tests.rs](../../../crates/sfmtool-core/src/bench/normal/masked_plane/tests.rs):
the default cap on the read square's side is twice the default fit's patch
resolution over the read square, 144; a patch larger than the cap in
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
and a warm start's first round fits the cells it carries.

The step is tested end to end in
[bench/tests/masked_plane_normal.rs](../../../crates/sfmtool-core/src/bench/tests/masked_plane_normal.rs)
on the pairwise-flow normal's synthetic scenes, four pinholes 25° around a
textured plane with noise of 2 grey levels: the masked fit alone from 6° off
settles within half a degree with the patch's square on the plane; from 40°
off, Grown Plane brings the start within 10° and the fit finishes within half a
degree, the track turned once; from starts 6° off on three sides it returns to
one normal within 0.3°; a second surface beside the patch, stepped back and
turned 40°, is left out of the mask and the fit stays within a degree; two
views converge within a degree; a second call from the first's state uses it
and stays put, and a state for another half-extent or a wider grid is ignored
with its reason; at the default start a usable state skips the Grown Plane
stage and the patch stays within 0.2°, while an unusable one leaves the stage
to run; a view-angle bar under every camera's angle ends
`NoReference` with the start kept; and a bearing, bad options and a cancel
are refused or stop the step. The Immerkaer estimate is tested in the
pairwise-flow normal's texture tests on white noise over a slope.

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
the centre's component are kept; an enclosed hole of 4 texels is filled
while one of 5, or one on the square's edge, is not; a measured centre
texel that meets the rest only at a corner, or by a spur one texel wide, is
kept through the neck cut; and for 2 to 64 views at `R` of 8, 12 and 24,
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
alone leave out in part, and more than 95% of the rest included; and a roof of 15°
faces through the point, with each of its four observations as the stored
bitmap's reference, is turned to within 7.5° of the ridge's bisector, its
heights falling away from the ridge at 0.8 to 1.2 of the true slope, and its
reference sees every included texel. On the bench, the roof's measured track,
fitted or slid 0.9 half-extents, starts its next masked fit from its own
frame with the Grown Plane stage skipped for the measured surface, while
slid 1.1 half-extents, tilted 2° or put on the bench unmeasured it runs the
stage; tilted 20°, committed and put on the bench again, it continues from
the turned frame. Each run there is over a value given
patch surfaces, every point unmeasured. A masked fit made to end with too few
member cells measures no surface and turns the patch to the masked fit's
answer, both before its first step (a per-cell state that selects no cell)
and after a step (one that selects every cell, with a bar on a height's σ
that no later round's cell clears)
([bench/tests/refine_normals.rs](../../../crates/sfmtool-core/src/bench/tests/refine_normals.rs)).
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

The colour rule is tested end to end in
[bench/tests/masked_plane_colour.rs](../../../crates/sfmtool-core/src/bench/tests/masked_plane_colour.rs)
on the demo scene's 79 five-view points, calibrated with no colour test
stored, in a value given patch surfaces, with a square of one photograph tinted red at a corner of one
point's tile. A tint, which keeps the grey values, leaves the texels under
it in the surface, where a grey square in one view of five leaves them out
of it for every view. The view under the tint loses between 30 and 140 of
its 576 bits, the block covering about 80 texels, and no other view loses
one, while with no image calibrated the same photographs clear under a
quarter of those texels; with every image but the tinted one calibrated,
that view has exactly the bits of a value with no image calibrated, and a
second tinted view of a calibrated image is cleared; a model with a
vignetting curve that calibrates no image gives the codes and bits of the
same value with no model, and neither reads a colour test; a wide tint in
the photograph of the stored bitmap's reference view, and one in that of
the view the cells are cut from, leaves that view every bit while a tinted
view that is neither loses its own, and the same wide tint in a view that
is neither reference clears at least 100 of its bits; and the bar and the
minimum region one point on the bench reads are those clearing inconsistent
colour reports for the same value at its defaults, a version cloned from
the value holds the same test and a cancelled call still gets it, a
cancelled call on a value whose test is not read keeps none, and
`refine_normals` over the value stores for the point the codes and bits the
bench measured. With views built as the viewer's bench builds them, a
photograph for each image of a track that has no observation in one image
and a one-pixel placeholder for that image, a call on a base with no test
reads none and keeps none, reports `PhotographsMissing` with its sentence,
and writes exactly the bits of the same call over a value with no image
calibrated; fewer views than images is refused and not kept; and once the
base holds the test read from every photograph, the same call with the
same views reports `Applied` and clears the tinted view's bits. Over the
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
stage for the measured surface.

## Non-goals

- **Moving the centre or the keypoints.** It turns the patch about its centre
  and moves neither, like the other normal steps.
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
- **A colour test that feeds the fit.** The colour rule decides bits on the
  surface the step stores. It does not take a flagged view out of the
  cells' heights, the tilt fit or the texels' membership.

## Open questions

The questions still open about the step (the answer's sensitivity to where the
cell grid lies, weakly textured sky passing as members, the narrow capture
range that needs the Grown Plane stage first, the heights of the texels the
membership brings back) are collected, with what is
known of each, in
[masked-plane-normal-open-questions.md](../../drafts/masked-plane-normal-open-questions.md).
