# Triangulation Rules

One batched operation that reads every point of a track set from its own
observations at one geometry and decides, per track, what the observations
support: a finite position, a bearing, or nothing. It is the decision layer
over the batch triangulation solve
([batch-triangulation-api.md](batch-triangulation-api.md)), and it is the
one implementation behind the bundle adjustment's inter-round re-estimation
and any caller that holds poses and a camera and wants the structure those
poses imply. On top of it sits one reconstruction-level operation, for the
caller that holds a whole value rather than arrays, and that one is a
**re**-triangulation: it solves points a value already holds.

## What the solve leaves undecided

The midpoint solve answers one question, where the rays come closest, and
reports how well the depth was observed. It does not say whether that answer
should be used. Whether a track with parallel rays is a bearing or a defect,
whether its rays ask for a depth at all at the noise level they were measured
at, whether a point behind a camera is kept for a later trim or demoted now,
whether a single observation still carries a direction, and whether a fresh
estimate has to reproject inside a bound before it counts: these are the
caller's rules, and every caller in the codebase had written its own copy of
them. This operation holds the rules once, as options, so that a caller states
its policy and the arithmetic is shared.

## Inputs

Two forms, both CSR over tracks in the order the caller supplies:

- **Rays.** Unit world rays and camera centres per observation, track offsets.
  This is the batch triangulation's own input and the form a caller uses when
  it has already built rays.
- **Observations.** Pixel positions, an image index and a track index per
  observation, the camera, and the poses (world-to-camera rotation and
  translation per image). The operation builds the world rays through the
  camera's `pixel_to_ray` and the inverse rotation, and the centres as
  `-Rᵀ t`, in observation order. An observation whose ray is not finite (a
  pixel outside the model's domain) is dropped from its track before any
  rule is read.

  The camera comes in one of two shapes.
  `triangulate_points_from_observations` takes one camera that every image was
  taken through. `triangulate_points_through_cameras` (crate-internal) takes a
  list of cameras and, per image, the index of the camera that took it, so each
  observation's ray is cast, its reprojection read by the `bar` and
  `distance` rules, and its `likelihood` noise weight taken, through its own
  image's camera. Both are one body: the one-camera form is the list form
  with a list of one and every image on it, so the arithmetic, and the
  bytes, are the same. A caller holding a reconstruction passes
  `ImageSet::image_intrinsics_list`, whose list holds one adjusted copy per
  image with a non-zero intrinsic adjustment, so each observation is read
  through its image's intrinsics: the edits' retriangulation, the bench's
  point fit and the bundle adjustment's re-estimation all do.

Per track the caller may also pass an incoming state: a position and a flag
saying the point is currently a direction. The state is read only by the
`marks` rule below and is never modified; the result is a new array. The
`distance` rule carries its own per-track state, a distance and an origin, and
it too is only read.

## Rules

Each rule is an option with an off position. With every option off, the
operation is the batch triangulation solve with a finite point per track and
nothing else.

| rule | option | what it decides |
|---|---|---|
| **few** | `bearing` or `absent` | a track with fewer than two usable observations. `bearing`: its single ray is its direction, or the fixed fallback direction when it has none. `absent` (the off position): the estimate is NaN, the track is not observed at this geometry. |
| **fit** | `all_observations` or `consensus` at a pixel bound | which of a track's observations every rule under it reads. `all_observations` (the off position): every usable one. `consensus`: the ones a strict majority of the track's usable observations, at least two, agree on within the bound; the others are reported as DISAGREEING, and a track no such majority agrees on has NO CONSENSUS and is absent. See "The consensus fit" below. Requires the observation form. |
| **distance** | a distance and an origin per track | a track the caller holds at a known distance from a known world point keeps that distance: only its direction is read from the observations, and the estimate is that direction carried at that distance. `+∞` is a direction. Off, and per track where the distance is not strictly positive, nothing is held. |
| **marks** | incoming direction flags | a track flagged as a direction is not solved: its estimate is the normalized mean of its rays. Off, every track is solved. |
| **floor** | an angle | a track whose widest ray pair subtends less than the floor is THIN and becomes a bearing (the normalized mean ray). The pair angle is the minimum cosine over every ray pair of the track, read as a pairwise statistic and not from the solve's spectrum, so that a track's verdict depends on its rays alone and not on the count of them. Off, no track is thin. |
| **likelihood** | a pixel noise level and a threshold | a track whose rays the point-or-bearing test finds no depth in at that noise level has NO DEPTH and becomes the bearing the test fits, where that bearing is in front of every camera observing the track. See "The likelihood rule" below. Requires the observation form. Off, no track is decided on the test. |
| **cheirality** | on / off | a solved point that lands behind any camera that observes it (non-positive depth along that camera's ray) is BEHIND and becomes a bearing. Off, the point is kept and the flag is reported. |
| **prune** | on / off | how the cheirality failure is read: per observation rather than per track. See below. Off, one observation behind the point decides the whole track. |
| **bar** | a pixel bound | a solved point that survives the rules above is reprojected through the camera at the same geometry; when the median finite residual over its observations exceeds the bound the track is OVER THE BAR and becomes a bearing. Requires the observation form. Off, no reprojection is read. |

The `likelihood` rule is what reconstruction-level retriangulation reads when a
caller states a noise level; the `floor` stays for callers that want a pure
geometric cut, such as demotion in a stored reconstruction and the admission of
new tracks. Bundle adjustment reads neither: under its crossing it solves free
points in inverse depth and decides their representation by the test itself at
the end of the solve.

Bearings are unit vectors with the point flagged as a direction. The
fallback for a track with no usable ray at all, and for a mean ray whose norm
is zero or not finite, is the camera convention's forward direction.

The rules are read in the order of the table. A track leaves at the first
rule that decides it, so a thin track is never scored, a track with no depth is
never solved, and a behind track is never reprojected.

`few` heads the order because every rule under it needs at least two rays to
say anything: the floor needs a pair, cheirality and the bar need a solve, and
the mean of one ray is that ray, which is what `few = bearing` already returns.
The one case where the order is visible is a MARKED track with one observation:
under `few = absent` it is absent, not a bearing, which is what an adjustment's
own re-estimation does with it. A ranged track of one observation reads the
same way: its direction is determined by that one pixel, but `few` is the rule
that has already decided it.

`fit` sits directly under `few` because it decides which observations every
rule under it reads: the distance rule's direction, the mark's mean ray, the
floor's widest pair, the likelihood rule's score, the solve, cheirality and its
prune, and the bar all read the observations the fit kept. It needs two rays
to find an agreement among, which is what `few` has already guaranteed.

`distance` sits directly under `fit` because a caller's distance is a statement
about the track that outranks both the representation it currently carries and
what its own rays would say: a ranged track is neither marked nor thin, and it
reaches the rules under it only through the solve its start direction is read
from.

## A direction read at a held distance

A ranged track is `X = O + r · d`: the caller owns `O` and `r`, the operation
owns `d`. At `r = ∞` there is nothing to own but the direction, and the estimate
is the normalized mean of the track's rays -- the same bytes the `marks` rule
returns for the same track, so a caller can express a marked direction either
way. At a finite `r` the estimate is the unit `d` that minimizes the sum of
squared reprojection residuals over the track's observations at this geometry,
found by Gauss-Newton on the sphere: `d ← normalize(d + B(d) · δ)` with the
tangent basis rebuilt at each step, the row block `J_uv · R_i · r · B(d)`, and a
damped step taken only when it lowers the cost. An observation the camera model
refuses to project charges a fixed large cost and contributes no row, so a step
that pushes the point out of the imaged field is never the cheaper one.

The minimization starts from the free solve of the track's own rays where that
lands finite and in front of every observing camera, and from the mean ray
otherwise. The free point is the best statement the rays alone make about where
the track is, and its direction from `O` is inside the basin of the constrained
optimum whenever the distance and the rays agree at all; the operation holds no
incoming direction of its own, so this is the whole start rule. That is also why
a ranged track is solved rather than decided early -- the solve is where its
start comes from.

`O` is a world position, read once per call. A caller whose origin is a camera
centre resolves that centre from its own poses first, so this operation reads
one geometry and nothing about how the origin was arrived at; an adjustment that
moves its cameras re-resolves the origin each time it re-estimates.

Two callers apply this rule to a reconstruction's ranged points: the
retriangulation (§ "Retriangulating a reconstruction") and the refit of every
point ([../bench/refit-points.md](../bench/refit-points.md) § "Constraints"),
which runs it over a point's fitted keypoints in place of the point-or-bearing
classification. Both resolve a finite distance's origin by one rule,
`reference_camera_center` in
[`retriangulate.rs`](../../../crates/sfmtool-core/src/reconstruction/triangulation/retriangulate.rs):
the reference image's camera centre at the value's poses, or no origin where the
image is out of range or carries no pose, in which case the point is solved
free.

The rule reads pixels, so it needs the observation form. Asking for it on a ray
set is refused rather than accepted and ignored, the way `prune_behind` with
`cheirality` off is.

## The likelihood rule

The `floor` asks whether a track's rays open past an angle. The `likelihood`
rule asks the question the angle stands in for: does giving the track a depth
explain where it was seen better than a direction alone does, by more than the
measurement noise could explain? That is the point-or-bearing test of
[batch-triangulation-api.md](batch-triangulation-api.md) § "Point or bearing",
and the rule is that test read at the caller's noise level.

```rust
pub struct LikelihoodRule {
    pub sigma_px: f64,  // per-axis pixel noise the rays are weighted by
    pub threshold: f64, // the score a track has to reach to be finite
}
impl LikelihoodRule {
    /// At DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD.
    pub fn at(sigma_px: f64) -> Self;
}

let rules = PointRules {
    likelihood: Some(LikelihoodRule::at(0.4)),
    cheirality: true,
    ..Default::default()
};
```

Per track, each usable observation's ray and its 2×3 noise weight come from
`observed_ray` through the camera of the observing image, its rotation and its
pixel, at `sigma_px`, and the track is scored with `bearing_score` over those
rays and the observing images' centres. Where `is_finite` at `threshold` says
no, and the score's bearing lies in front of every camera observing the track,
the track's verdict is NO DEPTH and its estimate is that bearing: the
eigenvector bearing the test fits, which weights each ray by its noise, rather
than the plain mean ray the `floor` and `marks` return. Otherwise the rule says
nothing and the track goes on to the solve, so a finite verdict is placed by
the midpoint solve and read by the rules under it like any track.

Two cases the rule leaves to those rules:

- **A bearing behind a camera.** The sine residual cannot tell a ray from its
  opposite, so a bearing can fit rays some of which point away from it. Such a
  bearing describes no sighting from those cameras, and the rule does not store
  it: the track goes to the solve, where `cheirality` reads the solved point as
  it would with the rule off (BEHIND, and the mean ray, where the point is
  behind a camera; finite where it is not). Reclassification makes the same
  choice for a stored point
  ([batch-triangulation-api.md](batch-triangulation-api.md) § "Consumers").
- **Fewer than two weighted rays.** `observed_ray` declines a pixel outside the
  camera model's domain, and a track left with fewer than two weighted rays has
  no score. It goes to the solve, as with the rule off.

The weight needs a pixel and a camera, which only the observation form
carries: asking for the rule on a ray set is refused, as the `distance` rule
is. The prune re-reads the rule over a rescued track's survivors, so a rescue
whose surviving rays ask for no depth is refused like one inside the floor.

The rule takes the noise level as given and does not measure it, because what
it should be measured over depends on the caller: a stored reconstruction's
own residuals (`SfmrReconstruction::reprojection_noise_px`), or whatever level
the caller has measured for the geometry it hands over.

## A cheirality failure read per observation

The cheirality rule as written is a statement about the track: one observation
that sees the solved point behind it demotes every observation with it. The
prune reads the same failure as a statement about observations.

After the solve, the FAILING SET is the observations whose depth along their own
ray is non-positive, which is the test the solve already reports as the track's
in-front flag, taken one observation at a time. Where that set is a strict
minority of the track's usable observations, the failing observations are
dropped, the survivors are solved again, and the rules are read once more over
the reduced track: the floor over the surviving pair angles, the likelihood rule
over the surviving rays, cheirality over the new solve, and the bar over the
surviving observations. A reduced track that
clears all three is FINITE PRUNED, and the observations that were dropped are
reported. Where any of them refuses, the track is the bearing the whole-track
rule would have made it, with nothing dropped and nothing recorded, so a refused
rescue leaves the same bytes as the prune off.

A minority is what makes the drop readable: the observations that survive are
the ones that agree on a point, and the ones dropped are the ones that do not.
At a tie there is no majority to solve on, so a tie is not a minority. A track
of two therefore never prunes, since half of two is not fewer than half, and a
rescue never leaves fewer than two rays behind.

The failing set is read once. The reduced solve's own cheirality is a rule the
reduced track has to clear, not a second round of dropping: an estimate that
still lands behind one of its survivors is refused rather than trimmed again.

The prune is a reading of the cheirality rule and does nothing with that rule
off. It is stated as its own option so that the whole-track reading stays the
default and a caller asks for the other one.

The floor is not read this way. A minority of rays that sit far off the track's
own angle while still in front of every camera is not a cheirality failure, and
the prune does not decide it; the
[member-coherence](../patch/member-coherence-validation.md) primitive decides
membership from a pairwise agreement matrix rather than from rays, so it does
not decide it either. The consensus fit, below, decides it where a caller asks
for it: such rays do not reproject near the place the rest agree on.

## The consensus fit

The fit over every observation is the least-squares answer, and one
observation of a point that is not that point -- a mismatched keypoint, a
pixel of another feature -- pulls the answer toward it by as much as its
residual allows. The consensus fit finds the place most of a track's
observations agree on, solves the track on those, and names the others, so a
caller can see which observations a track's place rests on and which it does
not.

Its first caller is the bundle adjustment in passes, which reads its noise
level at the start, over the observations it is given; where many of them are
mismatches, as in a growth refill that places each point through every
observation of its cluster, that level reads many times the keypoints' own
noise. The passes' consensus start places their points again with this fit and
sets aside the observations it names before the first solve reads σ
([core/geometry/bundle-adjustment.md § The passes](../geometry/bundle-adjustment.md#the-passes)).
The fit is a primitive of its own, an alternative to the fit over every
observation, as the normal refinement offers several steps.

### Interface

```rust
pub enum PointFit {
    AllObservations,              // the default and the off position
    Consensus(ConsensusOptions),
}

pub struct ConsensusOptions { /* bound_px, seed */ }
impl ConsensusOptions {
    /// Refused unless `bound_px` is finite and positive; seed 0.
    pub fn new(bound_px: f64) -> Result<Self, ConsensusOptionsError>;
    pub fn with_seed(self, seed: u64) -> Self;
    pub fn bound_px(&self) -> f64;
    pub fn seed(&self) -> u64;
}

let rules = PointRules {
    fit: PointFit::Consensus(ConsensusOptions::new(2.0)?),
    cheirality: true,
    prune_behind: true,
    ..Default::default()
};
let out = triangulate_points_from_observations(&camera, observations, None, rules);
// out.disagreeing[k] is true where observation k disagrees with its track;
// out.verdicts[t] is PointVerdict::NoConsensus where track t has no majority.
```

The choice is a field of `PointRules`, and of `RetriangulateOptions`
(§ "Retriangulating a reconstruction"), rather than a function of its own,
because what it changes is which observations the same rules read: every rule
keeps its meaning and its order, and a caller states the fit beside the rest of
its policy. It is an enum, like `FewObservations`, so a third fit is a variant
rather than a second flag. `ConsensusOptions` checks its bound when it is made
and keeps its fields private, so no call that reads it can be handed a bound it
would have to refuse, and the array forms, which return no `Result`, have
nothing to refuse. The implementation is
[points/consensus.rs](../../../crates/sfmtool-core/src/reconstruction/triangulation/points/consensus.rs).

### The search

The fit draws places from minimal samples of the track's own usable
observations and scores each by how many of the track's observations agree with
it. An observation AGREES with a place when the place lies ahead of its camera
along its ray, the test cheirality reads, and projects through its image's
camera within the bound of its pixel. Which sample a place is drawn from depends
on what the track is:

- **A free track**, unmarked and unranged: a pair of rays. The place is the
  midpoint of their closest approach where that lies ahead of both cameras,
  and otherwise the direction half way between them, which is what two rays
  that do not meet ahead of their cameras agree on -- a point far enough out
  that its rays are parallel at the noise. A track of up to
  `CONSENSUS_EXHAUSTIVE_OBSERVATIONS` (20) observations tries every pair, at
  most 190; a longer one draws `CONSENSUS_SAMPLED_PAIRS` (200) pairs. With a
  fraction `m` of a track's observations mismatched, all 200 draws miss a pair
  of agreeing observations with probability about `(1 − (1 − m)²)²⁰⁰`:
  about `10⁻³⁹` at `m = 0.4` and `6·10⁻⁹` at `m = 0.7`.
- **A direction**, a marked track or one ranged at an infinite distance: one
  ray, whose direction is the place, so the search runs over bearings. Every
  ray is tried.
- **A ranged track** at a finite distance from its origin: one ray, the place
  the points on it ahead of its camera at that distance from the origin, none,
  one or two of them. Every ray is tried.

The best place is the one the most observations agree with; between two that
the same number agree with, the one whose residuals, each capped at the bound,
have the smaller sum of squares; between two equal in both, the one drawn
first, in the order above (pairs `(a, b)` with `a < b` ascending, or the order
of the draws). Its agreeing observations are a CONSENSUS when there are at least
two of them and they are more than half of the track's usable observations.

The consensus is then fitted as the track would be: the midpoint solve, or the
mean ray where that solve lands behind one of its cameras, for a free track; the
mean ray for a direction; the distance rule's direction refinement, from the
place's own direction from the origin, for a ranged track. The agreement is read
again at that fit, and the set it gives replaces the consensus while it is still
a consensus and differs from it, at most three times. So the observations
named as disagreeing are the ones the fit over the rest does not explain within
the bound, rather than the ones one sampled place happened not to.

**The bound is in pixels, stated by the caller.** The observation arrays carry
a pixel per observation and nothing else about it, so a bound in pixels is the
one the array forms can read, and it is the unit the `bar` reads and the bundle
adjustment's guard is applied in. A caller whose bound is a multiple of a noise
level states the product: the passes state their mismatch bound, five times σ,
read first at the start and then, round by round, at the σ the fit's own
answer leaves, each time at the residuals' median or their lower quartile,
whichever reads the lower σ, so the bound falls from the contaminated start's
σ to a few times the noise. The keypoint's
own scale is not read: the observation arrays carry none, and a reconstruction
carries one only where its observations came with an affine shape. A bound
that grew with each keypoint's scale would be one bound per observation, which
this fit does not take.

**A track with no consensus is absent**, whatever `few` says, with the verdict
`no_consensus`, and none of its observations is named: there is no place for
them to disagree with. The fit over every observation would place it through
observations that contradict one another, which is the answer this fit is asked
for instead of; `few = bearing` gives a track one ray's direction because one
ray says nothing against it, and a track whose rays contradict each other is
not that case. The retriangulation keeps such a point's geometry and says so
(§ "Retriangulating a reconstruction"), so a caller can set it aside.

**The rules under it read the consensus.** The kept observations go on to the
rules exactly as a track of only those observations would: the mark's mean ray,
the distance rule, the floor over their pair angles, the likelihood rule over
their rays, the solve, cheirality and its prune, which can drop observations of
the consensus that see the solved point behind them, and the bar over their
residuals. A disagreeing observation is not pruned, and a pruned one is not
disagreeing: the two flags name the two rules' drops apart. A track every
observation agrees with reaches the rules with the same rays in the same order,
so its answer, its verdict and its flags are bit for bit those of the fit over
every observation. An observation of a clean track further than the bound from
the fit over the rest is named, which is what the bound says; at a bound of a
few times the keypoints' noise that is rare (at 2 px the measurements below
name none of three ground truths' clean observations, and 0.03% to 0.12% of
Kerry Park's).

**A held point** is not in the array forms' vocabulary: the retriangulation never
hands one to the solve, so its observations are neither read nor named. **A
ranged point** keeps its distance: its places are drawn at that distance, and
its consensus is fitted by the distance rule.

The ray form carries no pixels, so it cannot measure agreement, and reads every
observation whatever `fit` says, as it ignores `bar_px`. The binding refuses the
consensus fit on a ray set rather than accepting and ignoring it.

**Cost.** A free track of `n ≤ 20` observations scores `n(n − 1)/2` places
over `n` observations each, a longer one 200 places, and a direction or a
ranged track `n` or `2n`; each score is a projection per observation. Tracks
run in parallel. On the dino ground truth's tracks repeated twenty times over
(24 860 points, 468 640 observations, 8 920 tracks longer than 20, 30% of the
observations mismatched), the array form with cheirality and its prune took
2.0 s over every observation and 2.3 s under the consensus fit, best of three
through the binding, in each of two runs, so here the consensus search is a
small part of the call. The retriangulation
reports the solve as its own stage of its `Progress`; the array forms take
none, with either fit.

### Measurements

Measured by
[scripts/consensus_point_fit_measurements.py](../../../scripts/consensus_point_fit_measurements.py)
on each ground truth's finite points with two or more observations. Every pixel
is carried through its own image's intrinsics to a ray and back through image
0's, so the one-camera binding reads each observation through the lens that
made it; then a share of the observations, drawn at random, is moved to a pixel
drawn uniformly over the frame. Both fits run with cheirality and its prune on,
the consensus fit at 2 px. The position error is relative: the distance from the
ground truth's point over that point's mean distance from the cameras that see
it, given in thousandths for the median and as a fraction for the worst
point. *Residual* is the median pixel residual over the placed points' kept
observations -- every one under the fit over every observation, those neither
disagreeing nor pruned under the consensus fit -- which is the noise level the
passes would read at a start made by each. *Named* is the share of the moved
observations, those more than 2 px from where they were, that the consensus fit
names, over the tracks it gives a consensus and over every track; *clean named*
is the share of the unmoved observations it names.

| ground truth | moved | every: placed | rel. error, median (10⁻³) | rel. error, worst | residual (px) | consensus: placed | no consensus | rel. error, median (10⁻³) | rel. error, worst | residual (px) | named, tracks with a consensus | named, all | clean named |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| seoul_bull_sculpture | 0% | 274 | 0.08 | 0.04 | 0.10 | 274 | 0 | 0.08 | 0.04 | 0.10 | n/a | n/a | 0.00% |
| seoul_bull_sculpture | 10% | 268 | 0.25 | 0.99 | 0.18 | 266 | 8 | 0.14 | 0.08 | 0.10 | 100.0% | 88.8% | 0.00% |
| seoul_bull_sculpture | 20% | 256 | 200.13 | 1.00 | 31.57 | 233 | 41 | 0.24 | 0.13 | 0.09 | 100.0% | 67.7% | 0.00% |
| seoul_bull_sculpture | 30% | 254 | 310.17 | 1.00 | 48.13 | 207 | 67 | 0.27 | 0.13 | 0.09 | 100.0% | 52.2% | 0.00% |
| seoul_bull_sculpture | 40% | 251 | 490.18 | 1.00 | 81.42 | 160 | 114 | 0.34 | 0.12 | 0.09 | 100.0% | 37.2% | 0.00% |
| dino_dog_toy | 0% | 1243 | 0.03 | 0.00 | 0.11 | 1243 | 0 | 0.03 | 0.00 | 0.11 | n/a | n/a | 0.00% |
| dino_dog_toy | 10% | 1221 | 76.31 | 1.03 | 62.90 | 1233 | 10 | 0.03 | 0.00 | 0.11 | 100.0% | 99.0% | 0.00% |
| dino_dog_toy | 20% | 1189 | 190.52 | 1.04 | 167.05 | 1198 | 45 | 0.04 | 0.01 | 0.11 | 100.0% | 97.0% | 0.00% |
| dino_dog_toy | 30% | 1171 | 281.92 | 1.00 | 302.85 | 1121 | 122 | 0.04 | 0.00 | 0.11 | 100.0% | 92.2% | 0.00% |
| dino_dog_toy | 40% | 1143 | 353.36 | 1.03 | 454.49 | 915 | 328 | 0.04 | 0.00 | 0.11 | 100.0% | 75.5% | 0.00% |
| seattle_backyard | 0% | 281 | 0.29 | 0.00 | 0.06 | 281 | 0 | 0.29 | 0.00 | 0.06 | n/a | n/a | 0.00% |
| seattle_backyard | 10% | 188 | 0.49 | 0.97 | 0.11 | 274 | 7 | 0.32 | 0.03 | 0.06 | 100.0% | 94.0% | 0.00% |
| seattle_backyard | 20% | 127 | 1.60 | 0.99 | 11.94 | 255 | 26 | 0.36 | 0.03 | 0.06 | 100.0% | 85.4% | 0.00% |
| seattle_backyard | 30% | 104 | 131.35 | 0.99 | 26.25 | 241 | 40 | 0.40 | 0.01 | 0.06 | 100.0% | 80.7% | 0.00% |
| seattle_backyard | 40% | 84 | 568.02 | 1.00 | 54.23 | 176 | 105 | 0.52 | 0.08 | 0.06 | 100.0% | 50.9% | 0.00% |
| kerry_park | 0% | 387 | 0.57 | 0.52 | 0.16 | 387 | 0 | 0.57 | 0.52 | 0.16 | n/a | n/a | 0.11% |
| kerry_park | 10% | 340 | 0.94 | 1.00 | 0.31 | 380 | 7 | 0.69 | 0.54 | 0.15 | 100.0% | 96.0% | 0.12% |
| kerry_park | 20% | 302 | 90.42 | 1.06 | 14.07 | 359 | 28 | 0.80 | 0.52 | 0.15 | 99.8% | 91.3% | 0.03% |
| kerry_park | 30% | 263 | 248.19 | 1.17 | 24.95 | 324 | 63 | 0.92 | 0.92 | 0.15 | 99.9% | 80.4% | 0.04% |
| kerry_park | 40% | 244 | 320.12 | 1.16 | 38.68 | 266 | 121 | 0.98 | 0.51 | 0.15 | 100.0% | 62.9% | 0.05% |

With nothing moved the two fits give the same points, except on Kerry Park,
where 0.11% of the clean observations lie more than 2 px from the fit over the
rest of their track and are named. With observations moved, the fit over every
observation puts the median point 0.25 to 568 thousandths of its distance off,
its worst about one whole distance off, and its residual reads 12 to 454 px from
20% moved on, where the clean reconstructions' is 0.06 to 0.16 px. The consensus
fit keeps the median error at 1.0 to 4.3 times the clean one, its worst at 0.00
to 0.13 of the distance on the seoul bull, dino and seattle backyard (0.00 to
0.04 clean) and 0.51 to 0.92 on Kerry Park, whose far points are poorly placed
even clean (0.52), and its residual at the clean level. On every track it gives
a consensus it names at least 99.8% of the moved observations. Over every track
it names fewer as the share moved grows, 37% to 99%, because a track whose moved
observations leave no majority is left with no
consensus rather than placed, 7 to 328 of them, and its observations are not
named; a caller can set those points aside whole.
On the ground truths themselves the consensus fit took 3 to 305 ms against 2 to
134 ms, best of three each, times that varied by up to a factor of three
between runs on this machine.

## Verdict and census

Per track the operation returns the estimate, the direction flag, and one
verdict: `finite`, `marked`, `thin`, `behind`, `over_bar`, `few`,
`finite_pruned`, `ranged`, `no_depth`, `no_consensus`. A `ranged` track's estimate is a position where its
distance is finite and a bearing where it is infinite, which is the one verdict
that does not fix the flag on its own. Alongside, a census of the counts per verdict, the number of
tracks seen, and the median triangulation angle (the widest pair angle) over the
tracks that came out finite. The census is what a caller records; the verdicts
are what it filters on. Every track carries exactly one verdict, so the counts
sum to the tracks seen; `finite` and `finite_pruned` are disjoint and the finite
population is the two together.

Per observation the operation returns one prune flag, in the caller's own
observation order, true where the prune dropped that observation from its
track, and the census carries their total as `pruned_obs`. A caller that removes
those observations from its own arrays holds a track set whose every remaining
observation the estimate was solved on. An observation whose ray was not usable
at all is not flagged: it was dropped before any rule was read, and the flags
report this rule's drops.

Beside them, one disagreeing flag per observation, true where the consensus
fit found that observation disagreeing with the place the rest of its track
agrees on, and the census carries their total as `disagreeing_obs` and the
tracks with no consensus as `no_consensus`. Under the fit over every observation
every flag is false.

The angle a rescued track contributes to the median is its SURVIVORS' widest
pair, not the full track's, so the statistic reads the rays the estimate rests
on.

The median angle is reported only where the `floor` is on. It is that rule's
own statistic, read once in the same pass; a caller with the floor off has not
asked for the `O(K²)` pass it costs, and gets no angle rather than paying for
one.

## Callers and their settings

- **Bundle adjustment, re-estimation of set-aside points between solves.**
  `marks` on with the points' direction mask, `few = absent`, every other
  rule off: a direction is the mean back-rotated ray, a finite track is the
  midpoint, and a track with one observation is NaN in either family. The
  adjustment's decision steps, not this operation, decide what a behind point
  means.

  With the adjustment's free points solved in inverse depth, the call turns
  `cheirality` on and runs twice, once with every free point unmarked and once
  with every free point marked, so each free track has a midpoint (its mean ray
  where the midpoint lands behind an observing camera) and a mean ray. The
  adjustment starts the next solve from whichever of those two and the state
  the last solve left fits the track best, the squared residuals capped at the
  passes' mismatch bound; a state in the other representation is taken only
  when at least the track test's `min_track` of the track's observations
  reproject under that bound from it. A track with no estimate takes its
  midpoint, or its mean ray where that costs less, with no such condition.
  That is a starting value: the next solve moves the point's inverse depth
  from there, and its representation is decided at the end of that solve. The
  adjustment carries a ranged point through the `distance` rule at the origin
  its reference resolves to at the current poses, and holds a held point's estimate back. See
  "Free points: inverse depth and the storage decision" in
  [bundle-adjustment.md](../geometry/bundle-adjustment.md).

  The adjustment holds no copy of the arithmetic: its re-estimation is this call. The
  grouping the call builds is a STABLE sort of the track index, so a track
  accumulates its observations in the order the caller listed them, and the
  adjustment's re-estimation is defined by the observation order it was handed
  rather than by a sort's tie-breaking.
- **The passes' consensus start.** The inter-round re-estimation's rules,
  `marks` from the start's representations, `few = absent`, `cheirality` with
  the crossing, the `distance` rule for ranged points at their reference's
  origin at the start's poses, under `fit = consensus` at the mismatch bound,
  over the included observations in fitting images of every point that is not
  held, once per round of the start. The passes set aside what it names
  ([bundle-adjustment.md § The passes](../geometry/bundle-adjustment.md#the-passes)).
- **Admitting new tracks at a settled geometry.** `floor` at the caller's
  angular bound, `cheirality` on, `bar` at the adjustment's final pixel
  bound, `few = bearing`, `marks` off. Every candidate track is estimated
  from scratch at the current poses and lenses.
- **Re-estimating every point after an adjustment.** As the previous setting
  with `bar` off: the adjustment has already trimmed the observations the
  bound would cut.
- **Admitting and re-estimating into a released file.** As the two settings
  above with `prune` on. The caller writes what it estimates, and it removes
  the pruned observations from the arrays it writes, so the file carries no
  observation the estimate refused.
- **Demoting unconstrained points in a stored reconstruction.** `floor` on,
  everything else off: finite points whose rays do not cross become
  bearings, nothing else moves.

## Retriangulating a reconstruction

The array forms know nothing about a reconstruction. `retriangulate_points`
does: it takes an [`EditedReconstruction`](edited-reconstruction.md), says which
of its points to re-solve, and hands back the value that holds the answers, the
map from its indexes to that value's, and a report that says what happened to
each point. It gathers the pixels, the poses, the camera each image was taken
through and the constraint columns the observation form takes, runs the
list-of-cameras form once, and writes each point's answer back. Each observation is read through its own image's camera, so a value
whose images are taken through several cameras -- a rig with one camera per
sensor -- is solved in one call, and a track seen through two of them is
solved from rays cast through both. It is pure, and it moves no camera and no
lens: what a point's observations support at *this* geometry is the whole of
what it decides.

```rust
pub fn retriangulate_points(
    edited: &EditedReconstruction,
    which: RetriangulateWhich<'_>,
    options: &RetriangulateOptions,
    progress: &Progress<'_>,
) -> Result<(EditedReconstruction, PointMap, RetriangulateReport), RetriangulateError>;
```

`RetriangulateWhich` names the points and the shape of the edit, and the shapes
are the two a point edit takes, which is not a coincidence. `All` rewrites the
whole point list, which is a new base: the overlay is folded in first and the
map is the materialisation's. `These(&[index])` is a delete-and-re-add of each
named point's whole record, which is an overlay edit over the same base: each
point whose geometry changes takes a new index and the map is a
`PointMap::Replaced`. `These` costs a rebuild of the addition set's derived
indexes per point, so it is for a handful. `TheseInBulk(&[index])` is the bulk
path for a long list, such as every track one camera observes: it writes as
`All` does, with the overlay folded in first, the named points solved in one
pass and written into the new base at their own rows, every other point carried
over as it stands, and the derived indexes rebuilt once. A caller states which
points it means and the shape it wants, and every case judges a point by the
same rules and writes it the same answer: a point's status, geometry and patch
frame under `TheseInBulk` are bit for bit what `These` and `All` give it, since
each track is solved from its own observations alone.

`RetriangulateOptions` is the per-track rules minus the two a reconstruction
answers for itself: the incoming direction mark is the point's own `w`, and the
distance rule is the value's own constraint columns. Its default is the floor
and the likelihood rule off, cheirality and its per-observation prune on, no
reprojection bar, and the fit over every observation -- with the floor and the
likelihood rule off no free point crosses between a position and a direction on
the rays' account alone, and a caller that wants that crossing states the angle,
or the noise level, it means. A caller that wants each point solved on the
observations most of it agree on states `fit: PointFit::Consensus(...)`.

**A point's constraint is honoured.** A held point is never read: the value owns
its coordinate, so it is not in the solve and not in the answer, and a call over
held points alone is refused rather than answered with nothing. A ranged point
keeps its distance and only its direction is re-read, measured from its
reference image's camera centre at these poses; a ranged point whose reference
the value does not name, or does not pose, carries no origin to measure from, so
the rule says nothing about it and it is solved free. Where that free answer
stays a position, the point keeps its constraint triple, so the distance applies
again once its reference is posed. Where the answer makes it a direction, its
constraint is **released**, written free: the format allows a ranged point to be
a direction only at an infinite distance, and it releases the constraint of any
point whose representation an edit rewrites
([`sfmr-file-format.md`](../../formats/sfmr-file-format.md) § "Per-point
constraints", "What an edit does to them"). The in-place and the overlay
writes both apply this. Only such a point can be released, since a held point
is never read, a ranged point solved at its distance keeps its representation,
and a direction stays one.

**A point the operation cannot speak for keeps the geometry it has.** That is a
point fewer than two of whose observations state a usable ray, which comes back
absent: its status says it was kept rather than a `NaN` being written, because
saying nothing is not the same as saying a point is nowhere. Under the consensus
fit a point no majority of whose observations agree on a place comes back
absent too, and keeps its geometry under its own status, `NoConsensus`, so a
caller can tell observations that contradict each other from too few of them. Every other
verdict is written. A point the floor calls thin, or cheirality refuses, or the
bar turns down, becomes the direction its rays agree on; a point the likelihood
rule finds no depth in becomes the bearing the point-or-bearing test fits; and
the patch frame of a point that moved is rescaled so the patch keeps the angular
size it had, by the same ratio the adjustment and the camera move resize theirs
by. A point that moved stores the RMS of its reprojection errors at its new
geometry, from the inline keypoints.

### The report

The report holds one status per point the call was asked about, held points
included, in ascending order of the point's index in the value given. Under
`All` that is every live point; under `These` and `TheseInBulk` it is each index
named, once.

```rust
pub struct RetriangulateReport {
    pub points: Vec<RetriangulatedPoint>,
    pub observations: usize,
    pub census: PointCensus,
    pub disagreeing: Vec<DisagreeingObservation>,
}

pub struct RetriangulatedPoint {
    pub index: u32,       // in the value the call was given
    pub new_index: u32,   // in the value it returned
    pub outcome: RetriangulateOutcome,
    pub released: bool,   // its constraint was written free
    pub disagreeing: u32, // observations the consensus fit left out
}

pub enum RetriangulateOutcome {
    Held,
    Kept,
    NoConsensus,
    Solved { verdict: PointVerdict, pruned: u32, change: GeometryChange },
}

pub struct DisagreeingObservation {
    pub point: u32,       // in the value the call was given
    pub observation: u32, // its position in that point's track
    pub image_index: u32,
}

pub enum GeometryChange {
    Unchanged,
    Moved { shift: Option<f64> },
    Crossed,
}
```

A status is shaped by what the operation decides about a point, which happens
in three places. The gather decides whether the point is read at all: a held
point is not, and its outcome is `Held`. The array solve decides the verdict: a
point it answers with `few` comes back absent and is `Kept`, one it answers
with `no_consensus` comes back absent and is `NoConsensus`, and every other
verdict is `Solved` under that verdict, so `Solved` never carries either. The
write decides what the answer does to the stored geometry: `Unchanged` where it
is the stored geometry bit for bit, which writes nothing; `Moved` where a
position stays a position or a direction stays a direction, with the distance a
position travelled (a direction's change is a turn and carries none); and
`Crossed` where a position becomes a direction or a direction a position. The
verdict says what the answer is: `finite`, `finite_pruned` and `ranged` at a
finite distance are positions, and `marked`, `thin`, `no_depth`, `behind`,
`over_bar` and `ranged` at an infinite distance are directions; a `no_depth`
direction is the bearing the likelihood rule's test fits. `pruned` is how many of the
point's observations the cheirality prune left out of its solve, nonzero only
under `finite_pruned`; the observations stay on the track, since leaving them
out of a solve is not deleting them. `released` is set where the point crossed
and was constrained, so the write released its constraint; `released()` counts
those statuses. `disagreeing` is how many of the point's observations the
consensus fit found disagreeing and left out of its solve, zero under the fit
over every observation and for every status but `Solved`. The report lists each
of them in `disagreeing`, ascending by point and then by observation, naming
the point in the caller's indexing and the observation by its position in that
point's track, so a caller can set it aside; like a pruned observation it stays
on the track.

`index` and `new_index` name the point in the two values, and the returned map
forwards the one to the other. A point `These` rewrites takes a new index, as
every delete-and-re-add does; a point it does not rewrite -- held, kept or
unchanged -- keeps its index. Under `All` and `TheseInBulk` the statuses are
written in the materialisation's indexing and read back through the fold, so
`index` is the
caller's and `new_index` the point's row in the new base, and the two differ
wherever the overlay deleted a point before it or put a rewritten point back in
its base row.

Every count is read off the statuses, as a method of the report: `read` (every
status but `Held`), `held`, `moved` (a `Solved` whose change is `Moved` or
`Crossed`), `crossed`, `kept`, `with_verdict`, and `median_shift`, the median of
the distances `Moved` positions travelled, `NaN` where none did. A crossing has
no distance, since subtracting a direction from a place is not a distance in the
scene. The census is the array solve's own over the points read, and it agrees
with the statuses: its `seen` is `read`, its `few` is `kept`, each other bucket
is `with_verdict` of its verdict, its `pruned_obs` is the sum of `pruned`, and
its `disagreeing_obs` is the sum of the statuses' `disagreeing` and the length
of the report's list.
`point(index)` finds one point's status by binary search. An outcome displays
as the tail of a sentence about its point -- the verdict's label, then how many
observations the prune left out, then `unchanged` -- so every reader that shows
one point's status shows the same words.

### Refusals and cancellation

The preconditions are read before anything is gathered, and each is its own
refusal: the observations have to carry a pixel (a `sift_files` value without
the inline keypoint column, read from a version 16 file whose `.sift` files
cannot be read, carries none), and some image has to be
posed. How many cameras the posed images are taken through is not a
precondition, as it is not for the reconstruction-level bundle adjustment
([bundle-adjust.md](bundle-adjust.md)), which also projects each observation
through its own image's camera.

The refusals are read off the value the caller holds, before an overlay is
folded, so an index naming no live point is refused in the caller's own
indexing under every case.

`progress` names the three stages -- gathering the arrays, the solve, writing the
answer back -- and is how the call is asked to stop. The cancel is read between
stages: the array form runs to its end once entered, so a stopped call is one
that broke off at a stage boundary, and it returns `Cancelled` and writes
nothing. A value whose points were half re-solved is not an answer anybody asked
for.

The implementation is
[retriangulate.rs](../../../crates/sfmtool-core/src/reconstruction/triangulation/retriangulate.rs),
the one submodule of `reconstruction::triangulation` whose name carries the
"re": the module root and [points.rs](../../../crates/sfmtool-core/src/reconstruction/triangulation/points.rs)
triangulate whatever rays they are handed and have no opinion about whether
those tracks have been triangulated before.

## Determinism

Tracks are independent and may be solved in parallel; the output order is the
input order and the per-track arithmetic is sequential over that track's
observations in their given order, so the result does not depend on the
scheduling. Nothing reads a clock. The one rule that samples is the consensus
fit, for a free track of more than 20 observations, and its stream is seeded by
the options' seed mixed with the track's own observations -- each one's image
and the bits of its pixel -- so a track draws the same pairs wherever it stands
among the tracks of a call, and the retriangulation's `These`, `TheseInBulk` and
`All` give a point the same answer. The same inputs give the same bytes.

## Binding

`triangulate_points(...)` in the reconstruction module of the bindings, taking
either form (rays and centres, or pixels with images, points, camera and
poses) as NumPy arrays, the incoming state as optional arrays, and the rules
as keyword arguments with the off position as each default. It returns the
positions as an `(n, 4)` xyzw array (w = 1 finite, w = 0 bearing, NaN rows
for `absent`), the verdict codes as an integer array with the code table
exposed as a constant, the per-observation prune flags as a bool array over the
observations given, and the census as a dict. Arrays are accepted in
either memory order and returned C-contiguous.

`prune_behind` with `cheirality` off is refused rather than accepted and
ignored: it names a reading of a rule the call has turned off. The `distance`
rule on a ray set is refused the same way, since it reads pixels the ray form
does not carry, and so is the `likelihood` rule.

The `likelihood` rule is two keywords, `likelihood_sigma_px` (`None`, the
default, is the rule off; otherwise finite and positive) and
`likelihood_threshold` (`DEFAULT_DEPTH_LIKELIHOOD_RATIO_THRESHOLD`, 25, by
default): two rather than one tuple, because a caller changes the noise level
far more often than the threshold.

The `distance` keyword is an `(n_track, 4)` float64 array whose rows are
`(distance, ox, oy, oz)`, with an all-`NaN` row for a track the rule says
nothing about. One array rather than two keeps a distance and the origin it is
measured from in one shape, which is how a caller builds them; the Rust
interface
([points.rs](../../../crates/sfmtool-core/src/reconstruction/triangulation/points.rs))
carries the same thing as one `PointDistance` per track on the rules. The
`ranged` verdict appears in the exposed code table and its count in the census
alongside every other rule's.

The observation form takes the poses as world-to-camera quaternions and
translations, and the track count, since the observation indices alone do not
say how many tracks the result indexes. The quaternions are used as given
rather than renormalized, so a caller holding a unit quaternion gets its own
rotation back; the binding refuses one whose norm is not unit.

The in-front flag comes back beside the verdicts, which is what makes
`cheirality` off a reading rather than a silence.

The fit is the keyword `fit`, `"all_observations"` (the default) or
`"consensus"`, with `consensus_px`, the bound, and `consensus_seed` (0 by
default) beside it: the wire's spelling of `PointFit`, as `few` is of
`FewObservations`. `fit="consensus"` without `consensus_px`, `consensus_px`
without it, a bound that is not finite and positive, and the consensus fit on
the ray form are each refused. The result carries `disagreeing`, a bool array
over the observations given, beside `pruned`, and the census carries
`no_consensus` and `disagreeing_obs`; `no_consensus` is in the code table.

## Testing

- **Solve parity.** With every rule off, the estimate of a track with two or
  more usable rays equals the batch triangulation's point bit for bit on the
  same rays. A shorter track is decided by `few`, whose off position is
  `absent`, so the solve has nothing to compare against there.
- **Adjustment parity.** The bundle adjustment's re-estimation is this call
  with the adjustment's settings, so its outputs between solves are a
  function of the observation arrays it is given: two runs on the same arrays
  agree bit for bit, and a track's estimate reads its own observations in the
  listed order whatever else the list holds.
- **Rule order.** A track that is both thin and behind reads `thin`; a track
  under the bar with a behind camera reads `behind`; a marked track is never
  solved even when its rays cross.
- **Likelihood.** On tracks near and far, with pixel noise, the verdict and
  the bearing are those of `bearing_score` and `is_finite` called by hand on the
  rays `observed_ray` builds; a threshold of 0 finds a depth in every track and
  an infinite one in none; a marked track and a thin one are decided before the
  rule; the rule on a ray set is refused. Two cameras facing each other whose
  nearly opposite rays cross behind one of them give a bearing verdict whose
  bearing is behind a camera: the track is not `no_depth` but goes to the solve
  and is `behind`. A track whose third ray crosses the other two behind its
  camera is rescued by the prune with the rule off, and with it on the two
  survivors, 0.01 apart and 50 units out, have no depth, so the rescue is
  refused and nothing is pruned.
- **Few.** One usable ray: `bearing` returns that ray; `absent` returns NaN.
  No usable ray: the fallback direction.
- **Floor edge.** A pair exactly at the floor is not thin (strict comparison
  on the cosine), and the verdict is the same whether the track has two rays
  or twenty at that angle.
- **Bar.** The median is over finite residuals only; a track whose
  reprojections are all non-finite is over the bar.
- **Prune.** A minority behind the point is dropped and the reduced solve is
  admitted, with the dropped rows named in the caller's own observation order; a
  majority behind is the bearing the whole-track rule gives, byte for byte; half
  the track behind is not a minority and nothing is dropped. A rescue whose
  survivors fall inside the floor, or whose reduced solve lands past the bar, is
  refused and leaves the whole-track verdict. The prune with `cheirality` off is
  the same result as the prune off.
- **Distance.** A ranged track comes back at exactly its distance from its
  origin and, on noiseless observations, at the position that distance and its
  own pixels imply; a far track whose rays barely cross recovers its bearing to
  rounding where its free depth does not survive. An infinite distance is the
  marked bearing bit for bit. The rule outranks both the mark and the floor, a
  track it says nothing about is decided as if it were off, and a ranged track
  of one observation reads `few`. The rule on a ray set is refused.
- **Determinism.** Two runs on the same arrays are byte-identical, with and
  without parallelism.
- **The consensus fit.** On ten cameras around forty points, each track with
  one to four of its ten observations moved 30 px or more off (10% to 40%),
  the consensus fit gives every track the bits the fit over every observation
  gives once the mismatches are removed by hand -- the truth to `1e-9` without
  noise -- where the fit over every observation is more than ten times as far
  off; its flags are exactly the moved observations, with and without half a
  pixel of noise. Clean tracks give the bits, census and flags of the fit over
  every observation, with the rules off and on. Two of four, one of two and one
  of three agreeing have no consensus and are absent under either `few`, and
  name nothing; three of five are placed. A marked track and a free one whose
  parallel rays the floor calls thin are searched over bearings and land on
  their direction; a ranged track keeps its distance and lands on the truth, and
  one ranged at infinity on its direction, where the fit over every observation
  misses each. Ranged half as far again as its truth, a track whose
  observations agree on the truth has no consensus at the caller's distance and
  names nothing; ranged 0.2% off, it keeps that distance and names its
  mismatches. Four of ten moved puts every track over a one-pixel bar under
  the fit over every observation and none under the consensus. Tracks of up to
  32 observations, sampled, are recovered with their mismatches named; one and
  four threads give the same bytes, and a long track solved alone gives the bits
  it gets among others. A bound of 0, below 0, `NaN` or infinite is refused, and
  the ray form reads every observation under either fit. Over a reconstruction,
  a point with two of eight observations moved lands on the truth and the report
  names those two in the caller's indexing, through a fold that deleted the
  point before it as well; a point with half moved keeps its geometry as
  `NoConsensus`; a held point is not read and nothing of it is named; `These`
  and `TheseInBulk` name what `All` names and write the same geometry.
- **The reconstruction.** Over a synthetic scene whose truth is known -- cameras
  on a short arc, every observation the exact projection -- points nudged off
  that truth land back on it to the precision an `f32` keypoint column carries,
  and the input is left exactly as it was. A held point is neither read nor
  moved and a call over one alone is refused; a ranged point comes back at
  exactly its distance from its reference's camera centre, keeps its
  constraint, and one naming no reference is solved free. A ranged point whose
  reference has no pose is solved free: where it stays a position it keeps its
  constraint, and where the floor makes it a direction its constraint is
  released and its status says so, under `All`, `TheseInBulk` and `These`. A
  point one sighting is left of keeps the geometry it had and is counted as
  kept. A floor wider than the arc turns every point
  into a direction and reports the crossings, and no distance, since a crossing
  has none. A direction goes in marked and comes back one. One point is an
  overlay edit over the very same base under a `Replaced` map, a second pass
  over it moves nothing and takes no new index, and an overlay edit under
  `All` is folded in first. An unposed value and an index naming no live point
  are each their own refusal, and a `Progress` already cancelled stops the call
  before it writes.
- **Statuses.** Every status kind is reached: `Held`, `Kept`, and `Solved` under
  `finite`, `finite_pruned`, `marked`, `ranged`, `thin`, `no_depth`, `behind`
  and `over_bar`, with each of `Unchanged`, `Moved` with and without a distance, and
  `Crossed`. The `finite_pruned` and `behind` cases add a fourth image beyond
  the points, looking away from them, whose one sighting of a point lies on the
  backward extension of a ray through its truth: with the prune on that
  sighting is left out and counted, with it off the point becomes a direction.
  In every case the statuses are one per index and ascending, every count
  equals the number of statuses of its kind, and the census agrees with them.
  The map forwards each status's `index` to its `new_index`, and a point whose
  geometry did not change stands at `new_index` with the geometry it had. Over
  an overlay in which a point was already rewritten, `These` gives the two
  points it rewrites new indexes and leaves the settled one at its own; `All`
  over an overlay that also deletes a point and holds another reports each
  status in the caller's indexing and names the row the fold put it in.
- **The bulk path.** `TheseInBulk` over a held point and two others, one named
  twice, writes a new base with nothing over it, gives one status per index
  named with each point at its own row, and reaches for each point the outcome,
  the geometry and the patch frame that `These` and `All` reach, bit for bit,
  with the same census; a point not named is carried over as it stands. Over
  an overlay that rewrote one point and deleted another, it refuses the deleted
  index in the caller's own indexing, and otherwise reports each status in the
  caller's indexing at the row the fold put it in, as `All` over the same
  overlay does.
- **Image intrinsics.** Over the same arc with every image carrying its own
  intrinsic adjustment and its keypoints made through it, every point lands on
  the truth and stores an error under a hundredth of a pixel, and every
  adjustment comes back unchanged.
- **Several cameras.** Over the same arc with images alternating between a
  pinhole and an equidistant fisheye of a different focal and principal point,
  tracks seen through one camera only, and a track seen through both, land on
  the truth under a reprojection bar of a hundredth of a pixel. The same pixels
  with the image set saying every image is the pinhole still put the pinhole-only
  tracks on the truth and every track with a fisheye observation off it.
  A ranged point seen through the fisheye keeps its distance and lands on the
  truth, and under the all-pinhole image set it keeps its distance and misses.
  Under the `likelihood` rule at a fifth of a pixel, a track seen through both
  cameras from far beyond the arc has no depth and becomes a bearing within
  `1e-5` rad of its true direction, while the near tracks stay finite on the
  truth; its status is `Solved` under `no_depth` with the change `Crossed`, the
  near ones' are `finite` and `Moved`, and the census and the counts agree with
  them. Named alone under `These`, the far track is rewritten to the same
  bearing, takes a new index, and reports the same status. Under the
  all-pinhole image set that bearing is lost. A track seen
  through the fisheye alone, far enough out that its verdict changes between
  0.15 and 0.25 px, is finite at the first and a direction at the second,
  which holds only when each ray's noise weight is taken through the fisheye
  that took it: weighted through the pinhole's larger focal, its rays claim
  about 2.8 times the depth evidence and it stays finite. A camera the image set
  holds but no image names changes no point and no field of the report.
