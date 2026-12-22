# Refining every point's normal

Each point of a reconstruction can carry a patch: a small square centred on the
point, standing for the piece of surface the photographs show there, whose
picture each photograph that sees the point is compared against. A patch
tilted away from its surface is drawn differently from what the photographs
show there, so those comparisons score lower than they should. The direction a
patch faces is its point's normal. Refining the normals turns each point's
patch about its centre so that it faces along the surface it sits on, wherever
the photographs that see the point show which way that surface faces, and
moves nothing else: no point's centre, no keypoint, no camera and no lens.
`bench::refine_normals` runs it on every finite point of a reconstruction, or
on the finite points of a list, and returns a new reconstruction with a report
of what it did to each point.

For each point it does what the bench, the place in the viewer where a
point's track is held and judged before it is committed
([`bench.md`](bench.md)), does when a person puts the
point on it, presses *Masked Plane Normal* and presses *Commit*, with every
observation kept: one plane is fitted to the photographs the point is seen in,
then fitted again to only the parts of a wider square that lie on it, the
point's patch is turned about its centre to face along that plane's normal,
the stored bitmap is rendered again from the reference observation and each
observation's readings are taken again. The returned reconstruction holds the
answers, with every point at the index it had, and the report has one status
per point and, for each point turned, what the step found. Points at infinity
and points not on the list are left as they are. An option runs another of
the bench's normal steps as the per-point step instead
(§ "Choosing the step"); in a reconstruction that holds patch surfaces, the
masked-plane normal also measures each turned point's patch surface, which
the point then holds, while the others measure none and leave a measured
point they answer for unmeasured, its patch the flat square of its frame.

It is what a reviewer wants when the patches of a reconstruction face the wrong
way, for instance after a solve that stored each patch facing its cameras
rather than along its surface. The viewer runs it as **Refine All Normals** on a
reconstruction row's context menu
([`../../gui/edits/refine-all-normals.md`](../../gui/edits/refine-all-normals.md)),
and Python calls it as `sfmtool.bench.refine_normals` (§ "Python binding").
The commands that turn patch normals call that binding: `sfm xform
--refine-normals` with the step and settings it is given, and `inspect --strips`, `compare
--strips` and each round of `sfm embed-patches`
([`../../cli/reconstruction/embed-patches-command.md`](../../cli/reconstruction/embed-patches-command.md)
§ "Behaviour Notes") with the grown-plane normal, which they name.
The per-point step is the bench's `masked_plane_normal`
([`masked-plane-normal.md`](masked-plane-normal.md)), or, where the options
ask for it, `grown_plane_normal`
([`editable-track.md`](editable-track.md) § "Estimating the normal",
specified in [`grown-plane-normal.md`](grown-plane-normal.md)) or
`pairwise_flow_normal` ([`pairwise-flow-normal.md`](pairwise-flow-normal.md)),
and the run is built as [`refit-points.md`](refit-points.md)'s refit of every
point is, sharing its preconditions and its writer.

## Rust API

The function, its options, its report and its error are in
[`bench/refine_normals.rs`](../../../crates/sfmtool-core/src/bench/refine_normals.rs)
and re-exported from `sfmtool_core::bench`.

```rust
/// How a whole-reconstruction normal refinement runs.
#[derive(Debug, Clone, Default)]
pub struct RefineNormalsOptions {
    /// The step each point gets, with its options; the masked plane by default.
    pub step: RefineNormalsStep,
    /// The points to refine; None, the default, refines every finite point.
    pub point_indexes: Option<Vec<u32>>,
}

pub enum RefineNormalsStep {
    GrownPlane(GrownPlaneNormalOptions),
    PairwiseFlow(PairwiseFlowNormalOptions),
    // The default, at its defaults; boxed: twice the others' size.
    MaskedPlane(Box<MaskedPlaneNormalOptions>),
}

impl RefineNormalsStep {
    pub fn check(&self) -> Result<(), NormalError>; // the step's own check
    pub fn as_track_normal(&self) -> &dyn TrackNormal;
}

pub fn refine_normals(
    recon: &SfmrReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    options: &RefineNormalsOptions,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, RefineNormalsReport), RefineNormalsError>;

// Any of the five normal steps, configured; `refine_normals` is this call
// with its options' step.
pub fn refine_normals_by(
    recon: &SfmrReconstruction,
    images: &[ProjectedImage<'_>],
    pool: &RegionPool,
    step: &dyn TrackNormal,
    point_indexes: Option<&[u32]>,
    progress: &Progress<'_>,
) -> Result<(SfmrReconstruction, RefineNormalsReport), RefineNormalsError>;

// In bench/normal.rs; each step's options struct implements it.
pub trait TrackNormal: Debug + Send + Sync {
    fn run(&self, track: &EditableTrack, edited: &EditedReconstruction,
        images: &[ProjectedImage<'_>], pool: &RegionPool, progress: &Progress<'_>)
        -> Result<(EditableTrack, NormalReport), NormalError>;
    fn check(&self) -> Result<(), NormalError>;
    fn check_for_run(&self) -> Result<(), NormalError>; // check, less what a run does not read
    fn fit(&self) -> &FitOptions;
    fn working_memory(&self, sizes: WorkingSizes) -> WorkingMemory; // § Memory
    fn measures_patch_surfaces(&self) -> bool; // the masked plane only
    fn colour_reading(&self) -> bool;          // the masked plane's setting
}

pub struct RefineNormalsReport {
    pub points: Vec<RefinedNormal>, // one per point, in index order
    // Whether the value's colour test decided the measured surfaces'
    // visibility bits; None for a run that measures no surface.
    pub colour_test: Option<MaskedPlaneColourTest>,
}

pub struct RefinedNormal {
    pub index: u32, // in the input and in the returned value alike
    pub outcome: RefineNormalsOutcome,
    pub surface_discarded: bool, // a measured patch surface the run discarded
}

pub enum RefineNormalsOutcome {
    Turned {
        turn_deg: f64,
        unchanged: bool,
        by: NormalTurned,
    },
    LeftUnchanged(NormalLeftUnchanged),
    NotRefined(NormalError),
    NoBitmap,
    AtInfinity,
    NotAsked,
}

pub enum NormalTurned {
    GrownPlane { joined: usize, low_confidence: bool, agreement: Option<f64> },
    PairwiseFlow { single_pair: bool, chosen_radius: Option<f64>, sigma_deg: Option<f64> },
    MaskedPlane {
        grown_plane_turned: bool,
        outcome: MaskedPlaneOutcome,
        masked_rounds: u32, // the masked fit's rounds that stepped
        member_cells: usize,
        sigma_deg: Option<f64>, // None with no masked fit
        surface: Option<MaskedPlaneSurface>, // None: the value holds no patch surface
        read_by_colour: bool, // the masked fit read the point by colour
    },
    GridPlane { iterations: u8, score_after: Option<f64>, normal_precision_deg: Option<f64> },
    FiniteDifference { both_axes: bool, off_plane: Option<f64> },
}

// The masked-plane normal's own (`MaskedPlaneFit::surface`), in
// bench/normal/masked_plane/report.rs.
pub enum MaskedPlaneSurface {
    Measured { included_texels: u32 },
    NoCellReading,
    NoCentreTexel,
    NoIncludedTexel,
    TooFewCells,
}

impl MaskedPlaneSurface {
    pub fn name(&self) -> &'static str; // "measured", "no_cell_reading", ...
}

pub enum NormalLeftUnchanged {
    NoneJoined,                                 // the grown plane's
    WeakTurn { turn_deg: Option<f64>, agreement: Option<f64> }, // the grown plane's
    Undetermined,                // the pairwise-flow and grid-plane normals'
    Unstable,                    // the pairwise-flow and grid-plane normals'
    NoMaskedFit,                                // the masked-plane normal's
}

pub enum RefineNormalsError {
    NoKeypoints,
    NoPatchFrames,
    NoPosedImage,
    ViewsMissing { got: usize, expected: usize },
    ImageOutOfRange { point: u32, image: u32, image_count: usize },
    BadOption(NormalError),
    TooLarge { cause: WorkingCause, bytes: u64, budget: u64 }, // one point is over the budget
    PointOutOfRange { point: u32, point_count: usize },
    Cancelled,
}
```

### Why it is shaped this way

It is shaped as `refit_points` is, for the reasons
[`refit-points.md`](refit-points.md) § "Why it is shaped this way" gives: it
takes the photographs decoded, one `ProjectedImage` per image, and reads no
file; it takes a plain `SfmrReconstruction`, so a caller holding an overlay
folds it first and no `PointMap` comes back; it borrows the value and writes
its answers into one copy, wrapped once for every point's steps. Unlike the
refit, it takes a list of the points to refine (below).

- **The options hold the step's own options** rather than repeating their
  fields, so the refinement of a point is that step on that point. The step
  is an enum, `RefineNormalsStep`, each variant carrying the options of the
  step it names, so a run carries only the settings of the step it runs and
  no setting of the other step can be set and then ignored. The default is
  the masked plane at its defaults, which is what Track View's *Masked Plane
  Normal* runs on a track with no per-cell state. The options are checked once, up front
  (`RefineNormalsStep::check`, the step's own check), so a setting the step
  does not take refuses the run as `BadOption`, carrying the step's
  `NormalError`, rather than every point.
- **Any normal step runs through `refine_normals_by`.** The five bench
  normal steps share one signature, and each one's options struct implements
  `TrackNormal`, an object-safe trait that runs the step with those options,
  checks them, and says which fit it renders with, whether it measures patch
  surfaces and whether it reads by colour. The run reads the step only
  through that trait, so the grid-plane and finite-difference normals, which
  `RefineNormalsStep` does not name, run as the other three do, and Refine All
  Normals as an op ([`../../ops.md`](../../ops.md)) chooses any of the five.
  The Python binding, `sfm xform` and the viewer all call `refine_normals_by`
  with a member of that op's family; `RefineNormalsStep` is the choice a
  typed Rust caller of `refine_normals` makes.
  `TrackNormal::run` on the masked-plane options ignores `warm_start`, which
  belongs to one patch. The grid-plane normal's undetermined and unstable
  outcomes keep the point as the pairwise-flow normal's do, and the
  finite-difference normal turns a point or refuses it.
- **A list of points is an option, not a second function.** A caller that
  refines the points a command names (`inspect --strips`, `compare --strips`)
  gets the same answers for them as a run over every point, since no point's
  step reads another point's answer, and the report keeps one status per point
  of the value, so an index means the same point in the input, the output and
  the report. A point not listed is `NotAsked` and keeps every column it had.
  An index past the last point refuses the run (`PointOutOfRange`) before
  anything is copied, rather than being dropped, since a caller that names a
  point it does not hold has its indexes wrong. A point listed more than once
  is refined once.
- **No noise level is measured.** The step and the reading it ends with weight
  no rays, so there is no `measure noise` stage and no `NoNoiseLevel` refusal,
  which the refit has.
- **It is a sibling of `refit_points`, not a mode of it.** The two share the
  whole-run refusals and the write, and differ in what runs on each point and
  in the rules for constrained points and points at infinity. One function with
  a switch would carry a report whose fields half apply to each mode.
- **`NormalLeftUnchanged` is its own enum** because each step reports two ways
  of running to its end and keeping the normal, and a reviewer reads them
  differently: for the grown plane, no view joined says the photographs gave
  no plane, a large turn on weak evidence says they gave one the step would
  not trust; for the pairwise-flow normal, undetermined says the photographs
  carry too little evidence about the tilt, unstable that the evidence does
  not settle (the glossary's **turned** / **undetermined** / **unstable**).
- **`surface_discarded` is a field of the status, not an outcome.** Whether
  a step that measures no surface discarded a measured patch surface is a
  question about the point's data, which a `Turned` point and a
  `LeftUnchanged` one can both answer yes to, so it sits beside the outcome
  rather than doubling every outcome that can carry it.
- **`NormalTurned` carries what each step found** where it turned the patch.
  The turn and whether the record was rewritten mean the same for either
  step, so they are `Turned`'s own fields; the views that joined, the low
  confidence flag and the agreement are the grown plane's numbers, and the
  single pair, the chosen radius and the `σ` the pairwise-flow normal's, so
  each sits under its step rather than being filled with a placeholder for
  the other. A single pair is a turn, not an outcome of its own here: it
  moves the normal and writes the record as a turn does, so it is counted
  among the turned points, with `single_pair` saying which. The grid-plane
  normal's turn carries its renders, its score after and its predicted
  precision, and the finite-difference normal's whether both axes were fixed
  and, in a grid layout, the off-plane distance.
- **The report derives `Values`** ([`../../params.md`](../../params.md)), so
  its schema and its JSON come from the struct: an outcome is a tagged
  variant on `kind`, a number the step left unmeasured is `null`, and a
  refusal is its sentence.

### Example

```rust
use sfmtool_core::bench::{refine_normals, RefineNormalsOptions};
use sfmtool_core::progress::Progress;

let (next, report) =
    refine_normals(&recon, &views, &RefineNormalsOptions::default(), &Progress::none())?;
println!(
    "{} of {} finite points turned, {} at infinity skipped",
    report.turned(),
    report.read(),
    report.at_infinity(),
);
```

### Choosing the step

`RefineNormalsOptions::step` is `RefineNormalsStep::MaskedPlane` by default,
at `MaskedPlaneNormalOptions::default()`. It runs `masked_plane_normal` on
each point, with the options it carries, the grown-plane normal and then the
masked fit over a square three patch widths across. Each point starts with no
per-cell state: `MaskedPlaneNormalOptions::warm_start` is not read, since a
state belongs to one patch and no point's step reads another's. A point that
holds a measured patch surface, which the reconstruction states in the
point's own frame, skips the grown-plane stage and starts the masked fit from
that frame, whatever produced the surface (a masked fit, a committed hand
turn, or a carry through another edit)
([`masked-plane-normal.md`](masked-plane-normal.md) § "Why it is shaped this
way"): a second run over the value, after `refit_points` or none, continues
from the first one's answers rather than starting each point afresh. Its cost per
point is several times the grown plane's and about a tenth of the
pairwise-flow normal's
([`masked-plane-normal.md`](masked-plane-normal.md) § "Implementation
notes"). The viewer's submenu offers it as *Masked Plane*, at its default options. The
wire's `refine_all_normals`, the Python binding and `sfm xform` run it as the
op `masked_plane_normal`, their default, with any of its settings. Its colour
reading is the setting `colour_reading` (off by default), and the viewer's
entry keeps it off
([`masked-plane-normal.md`](masked-plane-normal.md) § "Why it is shaped
this way"). Patch surfaces are a mode
of the value: where the value holds them, for each point it turns it also
measures the patch surface its plane ends on, reading the plane once more
against every view, and turns the patch to that surface's normal at its
centre rather than to the masked fit's answer where the surface's slope there
is significant against its noise, taking that slope out of the surface where
it is not ([`masked-plane-normal.md`](masked-plane-normal.md) § "The measured
patch surface"); the point then holds that surface (§ "Writing the answers"). That
reading adds one round of renders over every view of the point to its cost.
Where the value holds no patch surface, it measures none and adds none: each
point is turned to the masked fit's answer and written as the bench's Masked
Plane Normal and Commit write it.

`RefineNormalsStep::GrownPlane` runs `grown_plane_normal` on each point
instead, and `RefineNormalsStep::PairwiseFlow` runs `pairwise_flow_normal`,
each with the options it carries; the rest of the run is the same: the
track, the record, the skip of points at infinity, the constraints, the
write, the stages and the cancellation. The grown plane is the cheapest, 6 to
8 ms of one thread per observation (§ "Run time"). The pairwise-flow normal
costs far more per point, a dense optical flow per pair of views per round: a
median of 1.3 s of one thread per point on kerry_park and 4.4 s on
dino_dog_toy ([`pairwise-flow-normal.md`](pairwise-flow-normal.md) §
"Implementation notes"). The viewer's *Refine All Normals* submenu offers
these two steps at their default options, as its *Grown Plane* and *Pairwise
Flow* entries
([`../../gui/edits/refine-all-normals.md`](../../gui/edits/refine-all-normals.md)).
The wire, the Python binding and `sfm xform --refine-normals` run any of the
five normal ops with any of its settings: `grown_plane_normal`,
`pairwise_flow_normal`, `masked_plane_normal`, `grid_plane_normal` and
`finite_difference_normal`
([`../../cli/reconstruction/xform/refine-normals-command.md`](../../cli/reconstruction/xform/refine-normals-command.md)).

Every step but the masked-plane normal measures no patch surface. In a
value that holds patch surfaces, a measured point such a step answers for,
turned or left unchanged, is written unmeasured, its patch the flat square of
the frame the step answered with (§ "Writing the answers"), as the bench's
step leaves it ([editable-track.md](editable-track.md) § "Estimating the
normal"). An unmeasured point stays unmeasured, and a point the step refuses
keeps its surface with every other column.

### The report

`RefineNormalsOutcome` says what the run did to one point:

- `Turned { .. }`: the step turned the patch, and the record is the answer.
  `turn_deg` is the turn the patch was given (the tilt the step reached, which
  a view's tilt cap can stop short of the normal it found). `unchanged` says
  the record agrees with the stored one (`PointRecord::agrees_with`) and the
  stored reference is not one only the display render picked, so the point
  was not rewritten. `by` is what the step found:
  - `NormalTurned::GrownPlane`: `joined` the views that joined the plane,
    `low_confidence` the step's flag that the plane's weakest `σ`, with each
    view counted once, is over its bar, and `agreement` how well the views
    agree at the plane (below).
  - `NormalTurned::PairwiseFlow`: `single_pair` says the point has one pair,
    read with no agreement to test (`PairwiseFlowOutcome::SinglePair`; a
    `Turned` outcome otherwise), `chosen_radius` the radius the answer was
    read at, in patch half-extents, and `sigma_deg` its `σ` along its largest
    axis.
  - `NormalTurned::MaskedPlane`: `grown_plane_turned` says the Grown Plane
    stage turned the patch, `outcome` is how the masked fit ended,
    `masked_rounds` how many of its rounds fitted a tilt and stepped (with
    none the answer is the Grown Plane stage's; a fit can stop with
    `TooFewCells` or `NoReference` after it has stepped, and then keeps where
    its steps left the plane), `member_cells` the cells the last fitted
    round read, `sigma_deg` the masked fit's `σ` along its weakest
    direction, `read_by_colour` whether its masked fit read the point by
    colour, which it does only under its colour reading, and `surface` what
    it measured of the patch surface, `None` in a value that holds no patch
    surface:
    `MaskedPlaneSurface::Measured` with the surface's included texels, or why
    it measured none, `NoCellReading` (the masked fit fitted no round, or its
    reference does not see the plane it ends on), `NoCentreTexel`,
    `NoIncludedTexel` or `TooFewCells` (the masked fit ended with too few
    member cells, so no surface is read at its plane).
- `LeftUnchanged(NoneJoined)`: no view joined the plane, or the reference-view
  rule found no reference, so there is no plane and no agreement. The point
  keeps every column it had, unless its measured patch surface was discarded
  (below).
- `LeftUnchanged(WeakTurn { turn_deg, agreement })`: a view joined, but the
  turn to the plane is large on weak evidence, so the step kept the normal.
  `agreement` is the joined views' at the plane found and not turned to, so it
  says how well they agree on that plane, not on the normal the point keeps.
  The point keeps every column it had, unless its measured patch surface was
  discarded.
- `LeftUnchanged(Undetermined)`: the pairwise-flow normal found too little
  evidence about the tilt (`PairwiseFlowOutcome::Undetermined`). The point
  keeps every column it had, unless its measured patch surface was discarded.
- `LeftUnchanged(Unstable)`: the pairwise-flow normal's pairs are precise but
  disagree at every radius, or its answer is too far from the mean viewing
  direction (`PairwiseFlowOutcome::Unstable`). The point keeps every column
  it had, unless its measured patch surface was discarded.
- `LeftUnchanged(NoMaskedFit)`: the masked-plane normal found no plane: its
  Grown Plane stage left the normal as it was and its masked fit stopped
  before its first step, with too few member cells or no reference view. The
  point keeps every column it had.
- `NotRefined(NormalError)`: the step refused the point (fewer than two
  observations, for one), and it keeps every column it had.
- `NoBitmap`: the step turned the patch but rendered no bitmap, in a value that
  stores one per point, so there is no record to write and the point keeps
  every column it had.
- `AtInfinity`: the point is stored with `w = 0`, and was skipped.
- `NotAsked`: the run was given a list of points
  (`RefineNormalsOptions::point_indexes`) and the point is not on it. The run
  did not look at it, and it keeps every column it had. A point at infinity
  not on the list is `NotAsked`.

`RefinedNormal::surface_discarded` says the run discarded a measured patch
surface the point held: the grown-plane or pairwise-flow normal answered for
it, `Turned` or `LeftUnchanged`, and the point was written unmeasured. It is
`false` for every other status and for the masked-plane normal, whose
`surface` says what it measured.

The counts are read off the statuses: `read` (every status but `AtInfinity`
and `NotAsked`), `turned`, `unchanged`, `low_confidence` (of the points the
grown plane turned), `single_pair` (of the points the pairwise-flow normal
turned), `grown_plane_only` (of the points the masked-plane normal turned,
those whose masked fit took no step), `measured_surfaces` (of the points the
masked-plane normal turned, those it gave a measured patch surface; 0 in a
value that holds no patch surface), `discarded_surfaces` (the points whose
`surface_discarded` is set), `none_joined`, `weak_turn`,
`undetermined`, `unstable`, `no_masked_fit`, `kept`
(`NotRefined` and `NoBitmap`), `at_infinity`, `not_asked`, `with_error(is)`,
`median_turn_deg` (over every turned point, whichever step turned it; `None` where none
was turned) and `mean_agreement`.

**The agreement** of a point is the mean robust grid ZNCC (`grid_zncc`) of
the views that joined the plane (`GrownPlaneView::Joined`) or had their shift
alone fitted at it (`GrownPlaneView::ShiftOnly`), each read against the
reference at the final plane, as `GrownPlaneSequence::agreement` computes it.
A view with no score is left out, and the agreement is `None` when no view
has a score. The reference view has no `grid_zncc` of its own, since it
is what every other view is scored against, so it does not count; a view left
out does not count either, since it is not in the plane. A shift-only view
does count, its score under the floor or not: it is a view of the point the
plane has to explain, and leaving the ones that agree badly out would flatter
the plane. The step computes no score at the starting normal, so there is no
before-and-after difference. Under `WeakTurn` no view has its shift fitted,
so the agreement is the joined views' alone.

`mean_agreement` is the mean of the turned points' agreements, a point with
none left out, and `None` where no turned point has one. A `WeakTurn` point does
not count: its agreement is at a plane the run did not write, and the mean is
meant to describe the normals the run wrote. The pairwise-flow normal scores
no agreement, so a run of it has no mean (`None`).

`RefineNormalsError` refuses the run as a whole, before anything is copied:
`NoKeypoints`, `NoPatchFrames`, `NoPosedImage`, `ViewsMissing` and
`ImageOutOfRange` are the refit's own checks, run by the same function
([`refit-points.md`](refit-points.md) § "The report"); `BadOption` carries the
step's check's `NormalError`, which names the setting the step does not take
(`BadGrownPlaneOption`, `BadPairwiseFlowOption`, `BadMaskedPlaneOption`, or
`Flow` for the pairwise-flow normal's flow settings); `PointOutOfRange` names an index of
the list past the last point; `Cancelled` says the run was asked to stop.

## What one point's refinement is

For each point the run does what the bench does when the point is put on the
bench, the step's entry (*Masked Plane Normal* by default) is pressed and
*Commit* is pressed, and nothing else. Step 2 below is written for the
grown-plane normal. With the masked-plane normal, the default, step 2 is
`masked_plane_normal`, which runs `grown_plane_normal` as its first stage and
then the masked fit, and ends as `grown_plane_normal` does: it turns the
patch about its centre, renders the bitmap again and reads the track back,
writing no keypoint ([`masked-plane-normal.md`](masked-plane-normal.md)), or,
in a value that holds patch surfaces, it measures the point's patch surface,
does the same at the normal of that surface at the centre and hands back the
surface's rows ([`masked-plane-normal.md`](masked-plane-normal.md) § "The
measured patch surface"). With the pairwise-flow normal it is
`pairwise_flow_normal`, which also ends that way
([`pairwise-flow-normal.md`](pairwise-flow-normal.md)):

1. **The track.** `bench::track_of_point` builds the point's track-stage
   `EditableTrack` as for the refit: its own patch frame, bitmap, colour,
   keypoints and stored readings, its stored reference observation as the
   track's reference, and every observation `in` and pinned.
2. **The step.** With the grown plane, `grown_plane_normal` with the run's options
   ([`editable-track.md`](editable-track.md) § "Estimating the normal"). It
   fits one plane through the patch's centre to the photographs, view by view,
   and when a view joined and the turn is not large on weak evidence it turns
   the patch to that plane by the least rotation about its centre, renders the
   stored bitmap again from the reference observation, and reads the track
   back: every row's tile, its readings and its score against the new bitmap.
   The bitmap is the render of the turned frame as the value stores it
   ([reference-view.md](../patch/reference-view.md#the-stored-bitmap)
   § "The stored bitmap").
   It writes no keypoint: the turn keeps each keypoint's gap from the centre's
   projection, and the image shifts the plane fit solves for are reported, not
   written. It trusts the keypoints it is given, so on a reconstruction whose
   keypoints may be off, a refit comes first; a refit after the run
   (`refit_points`, the viewer's *Refit All Points*) relocalizes the keypoints
   against the turned patches.
3. **The record.** `bench::commit::point_record` builds the `PointRecord` the
   commit writes for the turned track, as for the refit: the stored position,
   the turned frame, the new bitmap and its reference observation, the colour
   at the bitmap's centre where that texel carries colour (the track's own
   colour otherwise), the root mean square of the evaluated reprojection
   errors, the normal the frame states, and per observation, in image order,
   the keypoint, its blur-matched score and its readings. The record's
   constraint is free, as the commit writes it, and the run replaces it with
   the point's own (§ "Constraints").

Where the step ran and kept the normal (`LeftUnchanged`), the run writes
nothing for the point, although the step read its track back (the
pairwise-flow normal reads it back at the normal it was given under
`Undetermined` and `Unstable`): the readings it took at the stored normal
are not what was asked for, and a point the run did not turn keeps its
columns as a point the refit cannot place keeps its own. The one exception is
a measured point the grown-plane or pairwise-flow normal answered for: the
step left its track the flat square of its frame, so the run writes the
record step 3 builds from it, the frame and keypoints as stored and the point
unmeasured (§ "Writing the answers").

### Points at infinity

A point stored with `w = 0` is skipped before its track is built, counted as
`AtInfinity`, and keeps every column it had, whichever the step. Its patch
frame is tangent to the direction sphere and faces along its own bearing,
which every normal step refuses (`NormalError::AtInfinity`), so there is no
plane to fit; the run says so per point rather than reporting a refusal for
each. Nothing in the run divides by `w`, and the one number it derives,
`turn_deg`, is the step's.

### Constraints

**Every finite point asked for is refined, held and ranged points included,
and keeps its constraint.** The refit leaves a held point out because the
fit places the point where its keypoints say and a held point's coordinate is
the reviewer's; it reads a ranged point's direction at its distance for the
same reason ([`refit-points.md`](refit-points.md) § "Constraints"). Neither
step moves a centre: the position written is the stored one, bit
for bit, so a held coordinate and a ranged distance both still describe the
point. The record carries the point's stored constraint triple, so the point
is written held or ranged as it was. The step writes no keypoint either, so
the point's rays say what they said before the run.

A ranged point at an infinite distance is stored with `w = 0`, so it is
skipped as a point at infinity.

## Writing the answers

The run writes every record with `refit_points`' writer, into the copy it took
at its start, once every point's step has run
([`refit-points.md`](refit-points.md) § "Writing the answers"): each record at
its own row, the observations over the stored rows they came from, the columns
the value has and the readings, a readings column added under the options of
the first record that brings a measured reading, a display-marked bitmap
column kept marked, and nothing written for a point not rewritten. No point and
no observation row is added, removed or renumbered. A written point whose
patch surface the carry into its turned frame leaves measured has its bitmap
and readings rendered and read again through its surface, as there; the
sampler of the step's `fit.refine` renders the bitmap where the value has no
readings column, and the column's own sampler where it has one.

**The surfaces the other steps discard.** In a value that holds patch
surfaces, each point whose measured surface the grown-plane or pairwise-flow
normal discarded (`surface_discarded`) holds the unmeasured surface its turned
track carries: the default rows, every code 0 and every bit 1, and the status
unmeasured. Its bitmap and readings are then rendered and read again on its
flat square, with the same samplers, so they are what every writer with the
photographs gives an unmeasured point; the step's evaluation had already read
the track on that square. Every other point those steps write keeps the rows
the carry gives it, which for an unmeasured point are the default rows of its
new frame.

**The masked-plane normal's surfaces.** In a value that holds patch
surfaces, after the carry, each point the masked-plane normal turned holds
the patch surface the step put on its turned track
([editable-track.md](editable-track.md) § "The patch surface"), at the
value's surface resolution, read in the frame written: its height row, each
observation's row of visibility bits (the row of its image, or the default
row for an image the step measured none for) and the status measured; or,
where it measured none, the default rows (every code 0 and every bit 1) and
the status unmeasured, whatever the point held before. A commit of the same
track from the bench writes the same rows.
The written points whose surface is measured then have their bitmap
and readings rendered and read again through it, as above. A value that
holds no patch surface is given none. In a value with no
patch bitmaps, a minimal file, those readings carry no scores, since the
scores are against the point's stored bitmap and there is none
([`../../formats/sfmr-file-format.md` § Observation
readings](../../formats/sfmr-file-format.md#observation-readings-optional)),
as every turned point's readings in such a value carry none. Whether a
measured point is rewritten is decided with its surface: a point whose record
agrees with the stored one is rewritten all the same where its stored
surface's rows or status differ from what the step measured.

## The run

### Stages and progress

```text
colour test          the masked-plane normal over a calibrated value whose colour model stores no colour test, with patch surfaces or under the colour reading, only
refine normals       counts "k of n points" and sets its fraction
write back           counts the "patches" it renders and reads again
```

`colour test` is the stage in which the masked-plane normal reads the
value's colour test (its noise floors, bar and minimum region), once,
before the first point, where the value's colour model does not store it;
where it stores it the run takes it from the model, reads no photograph for
it and has no such stage. The colour rule decides a measured surface's
visibility bits with it
([masked-plane-normal.md § The colour rule](masked-plane-normal.md#the-colour-rule)),
and under the colour reading the masked fit reads a point by colour with it
([§ The colour reading](masked-plane-normal.md#the-colour-reading)).
Under it are that reading's own phases, `read noise floors` and `read null
views`. A run with another step, a run of the masked-plane normal with its
colour reading off over a value that holds no patch surface, and a run over
a value the test cannot be read from (no calibrated image, no inline
keypoints) have no such stage.
`RefineNormalsReport::colour_test` says how the run's measured surfaces had
their bits decided, by what that reading answered: `Applied`,
`NotAvailable`, or `PhotographsMissing` where the views lacked the
photograph of an image some point observes, when every point is read by
ZNCC and its bits are decided by cell shift; `None` for a run that measures
no surface.

Each point's step is called with a `Progress` that carries the run's cancel
flag and reports nothing (`Progress::silenced`): a step opens phases, and
per-point phases from a parallel loop are what the refit keeps out of its
report for the reason
[`refit-points.md`](refit-points.md) § "Stages and progress" gives.

Where `progress` is detailed, each point's step reports instead through a
detailed `Progress::tapped` copy of the loop's phase whose tap keeps, for each
path of phase names the step opened (`masked plane normal` › `rounds` ›
`crops`), how many times the phase closed and its summed wall time, and drops
the step's other events. After the step that point's totals are added to the
run's under one lock, and after the loop the run sends the totals on under
`refine normals`: an `Info` message saying the stages below it are the steps'
wall times summed over its points on every worker thread, then each path as a
phase that has closed, nested as the steps nested it, in the order its first
phase opened, with the summed time and a note of how many times it ran
(`2472 runs`). The step's phases, and the masked-plane normal's detail phases
([masked-plane-normal.md](masked-plane-normal.md#implementation-notes)), are
those totals. They are sums of wall time, not of CPU time, since `std` reads no
per-thread CPU clock: with the points running on every thread, a stage's total
exceeds the loop's own time by up to the thread count, and a phase that waits
on a nested parallel loop counts whatever the waiting thread ran meanwhile,
another point's work included. The Action Log draws them as any detail rows,
under `refine normals`, and Python's `Collected.phases()` lists them in that
order, each one's `start_s` the time it was sent rather than a time it ran.
Without detail nothing is tapped or kept, and the steps report nothing.

`write back` carries the patch surfaces to the turned frames and renders and
reads the written points again (§ "Writing the answers"), and those calls report
under it: their counts move the bar within its share of the range. They
render each view of each written point in parallel loops, a `render …` detail
phase for each render, so a detailed run sums their phases the same way,
through one tap that keeps the phases and passes every other event on, and
sends the sums under `write back` after an `Info` message saying they are the
wall times of writing the points back, summed on every worker thread: one row
for each phase name, with its summed time and how many times it ran, where
there would otherwise be a row for each render. Two calls open their renders
at the same depth from every worker thread, which the tap holds apart only
because no render opens a phase inside it.

A detailed run that is started by the viewer or through the Python binding
also reports what its reads of the photographs cost, `photograph reads` and
`photograph cache`, after `write back`
([../camera/photograph-cache.md](../camera/photograph-cache.md) § "What an
operation's reads cost").

The
loop's phase reports the count and the fraction through `PatchCounter`, the
counter the patch batches share, about every hundredth of the way and at the
last point, under a lock so that the counts arrive in order whichever worker
finishes first. With
a list of points, `n` is the number of points on it, each counted once, and a
point not on it is not counted.

### Cancellation

The flag is read in front of every stage and in front of every point's step,
and the step reads it too, at points inside its work (the pairwise-flow
normal before each pair's flow and each radius of a pair's fits). A step that
stops returns `NormalError::Cancelled`, which the run takes
as its own cancellation, not as a refusal of the point. A cancel therefore
lands within a part of one point's step per worker thread rather than after
a whole step, which for the pairwise-flow normal takes seconds. A cancelled run
returns `RefineNormalsError::Cancelled` and writes nothing, the refit's
rule.

### Parallelism and determinism

The points are refined in parallel over the rayon pool, one point per task,
taken in the bulk kernels' point order, by reference image and then by the
reference keypoint's row and column
([camera/view-region-pyramids.md](../camera/view-region-pyramids.md#rust-api)),
with the results collected by point index, for every step. The
pairwise-flow normal's own parallel work, its crops over views and its pairs,
runs on the same pool inside the point's task, and its answer does not depend
on the thread count either. Every point's step reads only the
value the run was handed and the photographs, never another point's answer, so
the same value and photographs give the same output bit for bit for any thread
count.

A refinement is not idempotent: a second run starts each step from the normal
the first wrote. It starts from the same keypoints, since no run moves one.
The grown-plane step's turned support, which lays its working grid at each
stage's plane, makes a second pass turn less: on seoul_bull v02 point 255,
passes that turned 15.6° and 3.9° on one grid turn 4.4° and 0.3°
([grown-plane-normal-measurements.md](grown-plane-normal-measurements.md#a-working-grid-turned-with-the-plane-2026-11-10)).

### Memory

A run works on one point per thread only while the points' buffers together
stay within a budget. Before it starts, it asks the step for an upper bound on
the memory one point holds at the step's settings
(`TrackNormal::working_memory`), given the resolutions of the value's stored
patch bitmaps and patch surfaces, the photographs' channels and the largest
number of observations of a point:

```rust
pub struct WorkingSizes {
    pub stored_resolution: Option<u32>, pub surface_resolution: Option<u32>,
    pub channels: usize, pub views: usize,
}
pub struct WorkingMemory {
    pub per_point: u64, pub per_part: u64, pub parts: usize, pub cause: WorkingCause,
}
pub enum WorkingCause {
    Setting(String),
    StoredBitmaps { resolution: u32, instead: Option<String> },
}
impl WorkingMemory {
    pub fn held(&self, points: usize, threads: usize) -> u64;
    pub fn one_point(&self) -> u64;               // with at most 32 parts in progress
    pub fn fits(&self) -> bool;                   // within MAX_POINT_WORKING_BYTES, 4 GiB
    pub fn points_at_once(&self, threads: usize) -> usize; // 1..=threads
}
```

`per_part` is what a thread holds while it reads a part of a point, and
`parts` the most parts one point has in progress: the pairwise flow's pairs and
the masked plane's views. `points` points hold together `points · per_point`
and `per_part` for each part in progress, of which there are no more than
threads and no more than the points have. The budget is 4 GiB, or 128 MiB a
thread where that is more, and a run works on as many points at once as it
holds, at least one and at most a point per thread. The pairwise flow reads no
more pairs of a point at a time than hold 2 GiB, 29 at the default crop and 7
at the largest.

At its default settings, a point of 11 observations takes a point per thread at
every step on any number of threads. A point of many more can take fewer: the
pairwise flow holds a crop of every view its pairs read, and the masked plane,
where the value holds patch surfaces, reads every view of the point once more.

The bound follows every setting and size that a buffer of the grown plane, the
pairwise flow or the masked plane grows with. For the masked plane those are
the samples of each view's crop, with the margin `cell_reach` adds and more for
the colour reading, and the cells, of which a small `cell_side` lays many: at a
`cell_side` of 2 the cells hold more than the crops.

A run whose single point could hold more than 4 GiB is refused before it
starts any (`RefineNormalsError::TooLarge`), naming what most of the bytes
follow. That figure is fixed, so whether a run is refused does not depend
on the machine. `fit.refine.resolution` of 1024 is refused this way for the
grown plane, whose grid would then be up to 2048 samples a side. Where the
resolution is that of the value's stored patch bitmaps, which is no setting,
the message says that the bitmaps are the cause, and names `working_resolution`
where that sets a grid in place of theirs.

The number of points at once does not change the answer, since no point reads
another's. The points are divided by starting that many tasks, each taking the
next point until none is left, and no task waits for another: a thread that
waited for memory could be one that another point's own parallel loop needs.
The run divides them so at a point per thread too. In a plain parallel loop
over the points, a thread that waits in one point's own loop starts another
point, and more points than threads are then in progress.
The copied photograph regions are bounded separately, by the call's
`RegionPool`. A bench button works on one point and has only the limits below.

[`normal_working_memory.rs`](../../../crates/sfmtool-ops/tests/normal_working_memory.rs)
counts what each step allocates for a point of 11 observations, at its
defaults and at larger sizes, with small cells, by colour and with patch
surfaces, and checks that it is within the bound.

### The limits of the settings

A caller of any surface can give any of a step's settings, so a setting that
sizes a buffer or counts the passes of a loop has an upper limit, stated as the
range of its field in the options struct. Every surface's schema shows the
range, and the step's `check` applies it to a Rust caller too, before any
photograph is read, naming the setting by its full key
(`fit.evaluate.localize.resolution`). Each limit is well above every value the
repository's defaults, specs, scripts and tests use, and is chosen by what a
step does at it:

| Setting | Limit | Default | Why this limit |
|---|---|---|---|
| `fit.*.resolution`, the patch grid's side of the reading each step ends with | 1024 | 24, 25 | a view's tile is then about 20 MB; stored bitmaps are tens of samples a side |
| `working_resolution`, `spot_window` | 512 | footprint, 7 | over ten times the 48 the default rule reaches at the default resolution. A grid finer than the photograph adds nothing to read: at 2048, one point of 11 observations took 134 s and held 4 GB |
| `max_crop_samples` | 1024 | 512 | twice the default; the flow of each pair a thread reads is then up to 64 MB |
| `max_read_samples` | 1024 | 144 | seven times the default side; every view's render is held at once |
| `cell_side`, `cell_reach` | 64, 32 | 8, 4 | eight times the default; a cell's search costs `(2 · cell_reach + 1)²` reads per sample |
| `search`, `max_offset_px` | 64 | 6, 2 | a margin rendered around every view's tile |
| `evaluate.max_seed_offset_px` | 256 | 64 | four times the default, a margin as above |
| `cell_shift_bound_px` | 32 | 2 | a margin as above, 16 times the default |
| `evaluate.max_cache_bytes` | 4 GiB | 256 MiB | the budget one evaluation may reserve |
| `flow.patch_size` | 4096 | 12 | the flow's own limit, which holds for whole photographs too; a patch wider than the crop, at most 1024 samples, has no flow |
| `flow.grad_descent_iterations`, `flow.variational_jacobi_iterations` | 256 | 16, 7 | the loops settle in tens of passes |
| `flow.variational_outer_iterations_base` | 64 | 1 | each pass warps the whole crop |
| `rounds`, `max_rounds`, `max_grid_rounds`, `fit_iterations`, `max_iterations` of the grown plane, `plane.irls_iters`, `max_gn_steps` | 1000 | 3 to 25 | each loop has a stop of its own, and 1000 passes is far past where it stops |
| `evaluate.cluster.max_iters`, `rotation_starts` | 10000, 360 | 120, 12 | far past where the loop stops; one start a degree |
| `line_search_max`, `max_step_halvings` | 64 | 8, 3 | 64 halvings take a step below the precision of an `f64` |
| `window_fractions`, `radii` | 64 entries | 4, 10 | a stage or a set of fits per entry |

Three pairs of settings are each in range and too large together, so `check`
refuses them together: `max_read_samples` is at most 128 times `cell_side`,
which is 255 cells a side of the read square and leaves the default cell every
`max_read_samples` in range; a search of `±m` px over a patch grid of side `R` reads
`(2m + 1)² · R²` samples a view, and `(2m + 1) · R` is at most 2^18, which
takes the 64 px reach at every resolution; and a pair's flow is held to 10^11
sample reads, about 40 times the default flow's on a crop of 1024 samples a
side. An integer setting with no limit is one that selects among the
views, pairs or cells a track has, is held to another setting, or counts the
passes of a loop that ends by itself.
[`normal_setting_limits.rs`](../../../crates/sfmtool-ops/tests/normal_setting_limits.rs)
goes through every numeric setting of the five ops' schemas: each integer has a
limit or is on the test's list of those that need none, a value past a limit is
refused at its key, and each setting a buffer follows runs at its limit.

The limits hold for one point. How many points a run works on at once follows
from what they hold (§ [Memory](#memory)).

The three normals that estimate a plane from whole views, the grown plane, the
pairwise flow and the masked plane, look for a cancel inside each of their
loops whose time grows with a setting: at every view
whose tile is rendered or read for the reference view, at every step of the
grown plane's plane fits, at every 16,384 samples of its renders and at every
step of the sub-pixel refinement, at every
iteration of the masked plane's tilt fit, at every cell it reads and every row
of a cell's shift search, at every normal and step a pair's fit tries, and in
the optical flow at every patch and every iteration ([optical-flow.md](../features/optical-flow.md)).
Measured on a seoul_bull track of three observations in an optimised build,
with a cancel sent 0.3 or 1.5 s into the run and one setting at its limit, the
step returned within 0.1 s for `fit_iterations`, `rounds` and the three
iteration counts of the flow, and 0.3 s for a `flow.patch_size` of 64. The
other loop counts at their limits end by themselves in under 0.4 s.

The settings that size a grid take longest on a track of many observations.
On the point of seoul_bull's v01 ground truth that most photographs
show, 11 of them, in an optimised build on a machine of 32 threads, the
longest time between one look and the next was 0.4 s, over whole runs of the
masked plane at a read side of 1024, alone, with a `cell_reach` of 32 and by
`colour_reading`, each with and without patch surfaces, and 0.3 s for the
pairwise flow on crops of up to 1024 samples. It was under 0.25 s for the
grown plane at a `working_resolution` and a `spot_window` of 512. The runs
themselves took 2 to 48 s. With a cancel sent 0.5, 1.5 or 4 s into the run,
the call returned within 0.3 s for the read side of 1024 with either
`cell_reach`, the `spot_window` of 512 and the pairwise flow's crops, where it
had not already ended. A run over all 280 points, cancelled after 6 s, returned
within 0.1 s for the pairwise flow's crops, and for the masked plane at the
read side of 1024 with a `cell_reach` of 32 and at one of 256 with a
`cell_side` of 2.

### Run time

Measured with the grown plane as the step, in a release build with the
default options of the time, before
the grown-plane step laid its working grid again at each stage's plane (the
step as `turned_support = false` runs it; the turned support's cost is in
[grown-plane-normal-measurements.md](grown-plane-normal-measurements.md#a-working-grid-turned-with-the-plane-2026-11-10)), on an Intel Core
i9-14900HX (32 logical processors), on copies of the two checked-in ground
truths with embedded patches, by a test that loaded each file, decoded its
photographs through `PhotographCache` and called `refine_normals` on the
decoded views. The 32-thread time is the median of three runs; the one-thread
time (a one-thread rayon pool) is one run.

| | seoul_bull ground truth | kerry_park ground truth |
|---|---|---|
| Images | 17 at 270 × 480 | 48 at 480 × 480 |
| Points (at infinity) | 280 (14) | 391 (9) |
| Observations | 1277 | 3767 |
| Decode | 0.02 s | 0.02 s |
| Refinement, 32 threads | 0.44 s | 2.01 s |
| Refinement, 1 thread | 7.95 s | 30.0 s |
| Points turned, of the finite points; with low confidence | 258 of 266; 168 | 360 of 382; 172 |
| Normals left unchanged: no view joined; large turn on weak evidence | 2; 6 | 4; 18 |
| Median turn | 17.0° | 5.2° |

A refinement costs about 6 to 8 ms of one thread per observation, about six
times a refit's, and runs about 15 to 18 times faster on the 32-thread pool. A
capture of 250 000 observations would take on the order of two minutes on this
machine, on top of decoding its photographs; that figure is an extrapolation,
since no checked-in reconstruction that size carries embedded patches.

The masked-plane normal, the default step, was measured later, through the
Python binding in a release build on a 32-thread machine, on the seoul_bull
ground truth (v01) with its photographs decoded once: 5.8 s for the whole run
against 1.4 s for the grown plane with the turned support, each the median
of three alternating runs; with a one-thread rayon pool over every eighth
point (32 finite points), 0.17 s per point against 0.045 s.

## Python binding

`sfmtool.bench.refine_normals(recon, images, *, point_indexes=None,
normal=None, progress=None)`
([`bench/refine_normals.rs`](../../../crates/sfmtool-py/src/bench/refine_normals.rs))
takes an `sfmtool.reconstruction.SfmrReconstruction` and `images` as
`sfmtool.bench.refit_points` does (one decoded image per image, or an
`ImagePyramidSet`), `point_indexes` as `RefineNormalsOptions::point_indexes`,
and `normal`, the normal op and its settings (below). A caller
holding an `EditedReconstruction` folds it first with its `materialize`. A
setting the step does not take is refused before the photographs are
decoded. It runs with the GIL released and raises `ValueError` with the
refusal's sentence. A read of a photograph that fails, which a photograph in memory never
does, raises `RuntimeError` with the step's sentence, which names the
photograph, or says it is one in memory and carries the read's message.

The run goes on a thread of its own while the calling thread waits for it,
taking the GIL every 50 ms to run Python's signal handlers, as
`sfmtool.analysis.pick_images` does from its waits: the points are refined on
the rayon pool, whose workers cannot run them. A handler that raises
(`KeyboardInterrupt` for Ctrl-C) sets the run's cancel flag, and the binding
raises that exception once the run has stopped (§ "Cancellation"), even when
the handler raised after the run's last check of the flag and the run
finished
([python-bindings.md § Signal handlers during a run](../../python-bindings.md#signal-handlers-during-a-run));
a run cancelled otherwise raises `InterruptedError`. So Ctrl-C stops
`sfm xform --refine-normals`, the rounds of `sfm embed-patches` and the
refinement of `inspect --strips` and `compare --strips`.
`progress`, a `sfmtool.progress.Progress`, receives the run's events: the
`refine normals` stage's count of `points` climbs, never backwards, to that
stage's `n` (§ "Stages and progress"): the points listed, each counted once,
or every point, those at infinity included. The run goes through
`progress::run` with `Watch::Polled`, so the handlers run every 50 ms with or
without a `Progress`.

`normal` is a value of the `track_normal` op choice
([`../../ops.md`](../../ops.md)): an op id, `"grown_plane_normal"`, or a dict
of the op and its params:

```python
out, report = refine_normals(
    recon,
    images,
    normal={
        "op": "grown_plane_normal",
        "params": {"weak_turn_deg": 20.0, "fit": {"localize": {"resolution": 32}}},
    },
)
```

A param left out, or `params` left out, is the step's default, and `None`, the
default, is `"masked_plane_normal"`. The keys are the fields of the step's
options struct, nested as the struct is, and are read by its schema
([`../../params.md`](../../params.md)), with numpy scalars and arrays taken as
their Python values. The patch resolution `R` is three settings,
`fit.localize.resolution`, `fit.refine.resolution` and
`fit.evaluate.localize.resolution`, which count only where `recon` stores no
patch bitmaps; `sfm embed-patches` sets all three. An op that is no member, a
key the op does not have and a value it does not take raise `ValueError` with
the setting's path, such as `normal.params.fit.localize.resolution`; a value
with no JSON form raises `TypeError`. Settings the step refuses together, or
a non-finite number it does not take, raise `ValueError` in the step's own
words, which name the setting.

Three more names serve `sfm xform --refine-normals`, so that Python keeps no
list of ops or settings: `sfmtool.bench.NORMAL_OPS`, the tuple of the five op
ids, the default first; `parse_normal_text(text)`, the `normal` dict that the
text form `[OP][,KEY=VALUE]...` writes
([`../../params.md` § "The text form"](../../params.md#the-text-form)), with
the settings checked as a run checks them, its `params` holding only the
settings the text gives ([`../../ops.md` § "Params that are
given"](../../ops.md#params-that-are-given)); and `normal_op_help(op=None)`, a
text for a person: without an op, a paragraph per op with what it is good for,
and with one, that op's title, what it does and is good for, and all of its
settings, those of the nested groups included.

It returns the new `SfmrReconstruction` and a report dict, as `refit_points`'
binding does ([`refit-points.md`](refit-points.md) § "Python binding"), with
the counts `read`, `turned`, `unchanged`, `low_confidence`, `single_pair`,
`none_joined`, `weak_turn`, `undetermined`, `unstable`, `grown_plane_only`,
`no_masked_fit`, `measured_surfaces` (0 in a value that holds no patch
surface), `discarded_surfaces`, `kept`, `at_infinity`
and `not_asked`, `median_turn_deg`, `mean_agreement`, and `points`, one dict
per point in index order with its `index`, its `surface_discarded` and its
`outcome`: `"turned"`,
`"none_joined"`, `"weak_turn"`, `"undetermined"`, `"unstable"`,
`"no_masked_fit"`, `"not_refined"`, `"no_bitmap"`, `"at_infinity"` or `"not_asked"`. The kinds
of `LeftUnchanged` are outcomes of their own, named as each step's report
names its outcomes. A turned point's dict adds `turn_deg` and `unchanged`,
and `joined`, `low_confidence` and `agreement` where the grown plane turned
it, `single_pair`, `chosen_radius` and `sigma_deg` where the pairwise-flow
normal did, `iterations`, `score_after` and `normal_precision_deg` where the
grid-plane normal did, `both_axes` and `off_plane` where the
finite-difference normal did, or `grown_plane_turned`, `masked_outcome` (the masked fit's
outcome word), `masked_rounds`, `member_cells`, `sigma_deg`,
`read_by_colour` and `surface`
(`MaskedPlaneSurface::name`; left out in a value that holds no patch
surface), with `included_texels` beside a `"measured"`
one, where the masked-plane normal
did; a `"weak_turn"` one adds `turn_deg` and `agreement`; a refused
one adds `error`, the `NormalError`'s name in snake case, and `reason`, its
sentence. There is no point map, since no index moves.

## Testing

[`bench/tests/refine_normals.rs`](../../../crates/sfmtool-core/src/bench/tests/refine_normals.rs),
on the grown plane normal's synthetic textured plane seen from six views out to
50 degrees, with the grown plane as the step unless a test names another:

- **The default options** are the masked-plane normal at
  `MaskedPlaneNormalOptions::default()` over every finite point.
- **A refinement of one point equals the bench's**: three points whose patches
  start 25 degrees off the plane are each turned to within 2 degrees of it,
  their centres unchanged bit for bit, and each record written agrees with the
  one `create_track`, `grown_plane_normal` and `commit` write for that point
  alone, the keypoints and the rendered bitmap included; no index moves, and
  every keypoint is the input's.
- **Keypoints off their content stay put**: with every keypoint but each
  point's first pushed 0.6 px and −0.4 px off its content, the three points
  are still turned more than 20 degrees, every keypoint comes back as given,
  and a second run on the first run's output moves none of them either.
- **A point at infinity** is skipped, counted, and comes back as it was.
- **Held and ranged points** are turned and keep their constraint triple and
  their position.
- **A flat wall** joins no view, so every point is left unchanged, comes back
  as it was, its keypoints included, and no readings column is added.
- **A point with one observation** is refused with `TooFewObservations` and
  comes back as it was.
- **The run's stages** are `refine normals` and `write back`, and the count
  reaches every point, arriving in order from three workers through a sink
  that holds an earlier count longer than a later one; **cancel** before the loop and part way through returns
  `Cancelled` and leaves the input untouched.
- **The summed stages** of a detailed run, and their absence from an overview
  run, are tested with the masked-plane normal's phases
  ([`masked-plane-normal.md`](masked-plane-normal.md) § "Testing").
- **The write back's summed renders**: a detailed run over a value two of
  whose three points hold a measured surface, which the grown plane normal
  discards, reports `refine normals` and `write back` at the top and no
  render there; under `write back` each phase name is one row, and the
  `render …` rows' runs add up to at least the twelve renders of the two
  points' readings, after the message that says what the sums are. Run under
  `report_photograph_reads`, it ends with `photograph reads`, whose reads are
  at least those renders. The same run without detail reports its two stages
  alone and writes a value with the same content hash.
- **One thread and the default pool** give the same value.
- **The refusals**: `sift_files`, no frames, no posed image, too few views, an
  option the step does not take, a listed index past the last point.
- **A list of points**: with point 1 at infinity, the list `[2, 1, 2]` refines
  point 2 once, to the record and status a run over every point gives it,
  reports point 1 `AtInfinity` and point 0 `NotAsked`, and point 0 keeps its
  record bit for bit, its patch frame unturned, apart from the readings column
  the write added, which holds no reading for it. An empty list refines
  nothing and returns the value unchanged.
- **The pairwise-flow normal as the step** turns a point listed alone onto
  the textured plane to within 2 degrees, its record the one the bench's
  `pairwise_flow_normal` and `commit` write for that point alone, with no
  single pair, a chosen radius among the step's radii and a `σ` under its
  bar, no low confidence count and no mean agreement; a setting the step
  does not take refuses the run with the step's `NormalError`.
- **Undetermined and unstable points**: with the pairwise-flow normal on the
  flat wall every point asked for is `Undetermined`, and on the textured
  plane, with the bar on the mean viewing direction lowered to 1 degree,
  `Unstable`; each keeps its record and no readings column is added.
- **The masked-plane normal as the step** turns a point listed alone onto the
  textured plane to within 2 degrees by both stages, its masked fit
  converged; in a value with no patch surface its record is the one the
  bench's `masked_plane_normal` and `commit` write for that point alone and
  the value gains no surface, and in one given patch surfaces it is within a
  degree of that normal and measured; a per-cell state in the options, which
  would end the fit with too few cells were it read, is not passed on; and on
  the flat wall the point is `NoMaskedFit` and keeps its record. A masked fit
  made to end with too few cells, before its first step or after one,
  measures no surface and turns the patch to the masked fit's answer. In a
  value given patch surfaces with a point at
  infinity among three, the two finite points are measured and the point at
  infinity is skipped and unmeasured with every code 0; a run cancelled part
  way returns `Cancelled`. The surfaces written: a point measured holds its
  rows and the status measured, one the step measured none of is unmeasured
  with the default rows though it was measured before, and a point not
  written keeps its rows; a value with no surface is given none. The
  surface itself is tested in
  [`masked-plane-normal.md`](masked-plane-normal.md) § "Testing". Whether a
  masked-plane report is a turn is read from the rounds its masked fit
  stepped: a fit that stepped and then stopped with too few cells or no
  reference is the masked fit's turn without the Grown Plane stage, one that
  stopped before its first step is `NoMaskedFit` without it and a turn by
  Grown Plane alone with it, and `grown_plane_only` counts only the last.
- **The surfaces the other steps discard**: in a value with test surfaces
  (two points measured, one unmeasured) whose first point keeps one
  observation, the grown plane refuses point 0, which keeps its measured rows
  and its record, turns point 1, which comes back unmeasured with the default
  rows and the bitmap and readings `render_patch_cloud_bitmaps` and
  `read_cloud_observations` give its flat square, and leaves point 2
  unmeasured; the pairwise-flow normal does the same to point 1. On the flat
  wall the grown plane turns nothing and each measured point still comes back
  unmeasured on its flat square in the frame it had, with its keypoints, while
  the unmeasured point keeps its record; the bench's step there reports
  `NoneJoined` with the surface discarded. A value whose every point is
  unmeasured is refined as one with no patch surface: the same report, frames,
  bitmaps, colours, keypoints and readings.
- **The agreement**: each of the three points turned on the textured plane has
  an agreement over 0.5 and at most 1, and `mean_agreement` is their mean; on
  the flat wall no point is turned and `mean_agreement` is `None`.
  `GrownPlaneSequence::agreement`'s own tests, in
  [`bench/tests/grown_plane_normal.rs`](../../../crates/sfmtool-core/src/bench/tests/grown_plane_normal.rs),
  check that it averages the joined and shift-only views, the reference, the
  views left out and a view with no score not counted, that it is `None` with
  no score,
  and that it is the joined views' alone under `WeakTurn`.

[`tests/rust_bindings/bench/test_refine_normals_rust_bindings.py`](../../../tests/rust_bindings/bench/test_refine_normals_rust_bindings.py)
checks the binding on the seoul_bull ground truth, with
`normal="grown_plane_normal"` unless a test names another op or none. On every eighth point, a
sample with turned, low-confidence, no-view-joined and at-infinity points: no
position, keypoint or index moves, only the rewritten points' normals change,
and the input is unchanged; the report's statuses and counts; each turned
point's agreement is finite and `mean_agreement` is their mean; with
`weak_turn_deg` 10 and a `min_turn_sigma_ratio` no σ reaches, a point that
turns about 56° is a weak turn and keeps its normal; a list of points gets
the statuses a run over every point gives them, and the other points keep
their normals and are `"not_asked"`. On all of its points: the refusals; a
refused point's `error` and `reason`; the progress counter; that a detailed
masked-plane run over twenty points of the value with patch surfaces, its
photographs read through a cache, collects `refine normals`, `write back`,
`photograph reads` and `photograph cache` at the top and no render there,
with the renders of the written points as `render …` rows under `write back`
whose runs add up to at least twenty, the reads' rows adding up to the row
above them, every tile read answered from the tiles the read of the photographs
kept (which reported the whole decodes, one for each image) and one message
saying what the sums are, while a run without detail collects its two stages
alone and saves a value with the same content hash; that a SIGINT raised from another thread 0.3 s into a
pairwise-flow run over every point stops it within seconds, before every
point is counted, and raises what the test's own handler raised; and `"pairwise_flow_normal"` on seoul_bull v02, where
point 2 is turned with the step's numbers and, with the bar on the mean
viewing direction lowered to 20 degrees, about half its normal's angle from
that direction, is `"unstable"` and keeps its normal; no op, the
default masked-plane normal,
on the same point, turned with the masked fit's numbers, no surface measured
or added, and no other point touched, and on the same file given patch
surfaces, with a measured patch surface from `"masked_plane_normal"`, which the returned value holds and a
saved file of it verifies, and which the grown plane run on that value then
discards, leaving the point unmeasured with every code 0; on that file
calibrated, point 2 read by ZNCC by default and by colour with
its setting `colour_reading` on, its `read_by_colour` saying so and its normal
another; the grid-plane and finite-difference normals on point 2, with each
step's own numbers in its status; that an op alone, with no params and with
every param written out give one normal, and a nested setting another; a flow
setting reaching the step (a flow patch wider than every crop makes point 2
`"undetermined"`); the old method names refused with the five ops listed, and
an unknown key, a wrong type, a value out of range, a value with no JSON form
and the step's own refusals raised with the setting's path; that the old
keywords are gone; and that the lines of an op's help, but for those of a group
that is off, read back through the text form as the op's defaults.

## Non-goals

- **Moving a point, a camera or a lens.** The centre is kept and the poses and
  the cameras are the input; moving the points is
  [`refit-points.md`](refit-points.md)'s refit.
- **Changing which observations a point has.** Every verdict is pinned `in`.
