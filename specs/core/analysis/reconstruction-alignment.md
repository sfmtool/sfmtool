# Reconstruction alignment

Two reconstructions of the same photographs, solved separately, sit in
different coordinate frames: each has its own origin, orientation and scale.
Aligning one to the other means finding the **similarity transform** (rotation
`R`, translation `t`, uniform scale `s`, together an `Se3Transform`) that
carries the source's frame onto the target's. This module decides which
images of the two are the same photograph, builds correspondences between the
two from those images, either the images' camera centres or 3D places found by
triangulating each reconstruction's tracks again through the other's cameras,
and fits the transform to them. `sfm align`, `sfm xform --align-to` and the SfM
Explorer's `Align to ▸` all align through it.

The point mode is built so that the answer is the same whichever
reconstruction is the source: the fit of the target onto the source is exactly
the inverse of the fit of the source onto the target. It weights every
correspondence by how precisely its two places are known, so that a far
background, triangulated loosely and often warped, does not set the scale
against a near object triangulated tightly. And it warns, without refusing,
when the two reconstructions do not look like one scene up to a similarity.

Camera-based alignment in `sfm align --method cameras` does **not** use this
module. It estimates the similarity from matched camera poses in Python
(`align/core.py::estimate_similarity_with_orientations`, weighted quaternion
averaging per Markley et al., then a least-squares scale and translation of
the camera centres under that rotation), and refuses with
`NonPositiveScaleError`, a `ValueError`, when the scale it fits is zero or
negative: under the averaged rotation the cameras of one reconstruction run
against those of the other, which no similarity can map. That is a *second*
implementation of reconstruction-level alignment, parallel to
`reconstructions.rs` below and answering the same question differently;
retargeting `sfm align` at the shared Rust one is open work.

## Pairing the images (`image_pairing.rs`)

Every alignment of two reconstructions starts by deciding which image of one
is which image of the other. The name, the image's path relative to its
workspace, decides most of it, but a folder copied into another workspace
layout, or frames renamed after extraction, give a photograph another name.
The hash of the image file pairs those, so images are paired by that hash
first and then by name. A name pairs whatever the hashes say: two
reconstructions of the same photographs at another resolution, or
re-encoded, have different files under the same names, and they pair by name.
`sfm align`, `sfm compare`, `sfm xform --align-to` and the SfM Explorer's
`Align to` all pair images this way.

The pairing is in
[image_pairing.rs](../../../crates/sfmtool-core/src/analysis/alignment/image_pairing.rs):

```rust
pub struct ImageIdentity<'a> { pub name: &'a str, pub file_hash: Option<[u8; 16]> }

pub struct ImagePairing {
    pub pairs: Vec<(u32, u32)>,                    // (source, target), by source index
    pub by_file_hash: usize,
    pub by_name: usize,
    pub by_name_different_files: Vec<(u32, u32)>, // a subset of pairs
}

pub fn pair_images(source: &[ImageIdentity], target: &[ImageIdentity]) -> ImagePairing;
pub fn pair_reconstruction_images(
    source: &SfmrReconstruction,
    target: &SfmrReconstruction,
    progress: &Progress,
) -> Result<ImagePairing, Cancelled>;
```

`pair_images` takes names and hashes rather than reconstructions so that a
caller pairing many reconstructions reads each one's hashes once (`sfm align`
pairs every two of its inputs). `pair_reconstruction_images` reads both
reconstructions' hashes and pairs them; `align_reconstructions` calls it. Python
reaches the pairing as `sfmtool.analysis.pair_images(source_names,
source_file_hashes, target_names, target_file_hashes)`, which returns a dict of
the same fields as `uint32` `(k, 2)` arrays and counts, plus the `summary`
line.

```rust
let pairing = pair_reconstruction_images(&source, &target, &Progress::none())?;
println!("{}", pairing.summary()); // images paired: 15 by file hash, 2 by name
```

**The rule**, in order:

1. **By file hash.** Images whose file hashes are known and equal pair,
   whatever their names. A hash held by exactly one image on each side pairs
   those two. A hash held by more than one image on a side is the same file
   under several names; among the images holding it, only images of the same
   name pair, the first image of a name on each side, and an image of that
   group with no same-named partner in the other side's group is left to
   step 2. These pairs are counted in `by_file_hash`.
2. **By name.** Each image still unpaired pairs with the still-unpaired image
   of the same name on the other side, whether or not their hashes are known
   or equal. A repeated name pairs once, its first unpaired image on each
   side. These pairs are counted in `by_name`.

Every pair that pairing by name alone (the first image of a name on each side)
makes is therefore still made, unless one of its two images was paired in
step 1 with another image of the same file. A name pair is only ever given up
for a pair by file hash.

Beside the counts, `by_name_different_files` lists the pairs made by name
whose two file hashes are both known and differ: the same photograph at
another resolution or re-encoded, or the frames of two videos, which share a
name and are different photographs. Pairing cannot tell these apart, so the
list is information for a reader and changes no pair.
`ImagePairing::summary` reads `images paired: 15 by file hash, 2 by name`,
followed by `, 2 of them different files` when the list is not empty. The CLI
and the viewer print this line as it is.

**Where the hashes come from.**
`SfmrReconstruction::find_image_file_hashes(progress)` returns one
`Option<[u8; 16]>` per image, the XXH128 of the image file's bytes:

- `embedded_patches`: the stored `image_file_hashes` column, so every hash is
  known.
- `sift_files`: the `image_file_xxh128` that image's `.sift` file records in
  its metadata, read from the feature folder the `.sfmr` records
  (`sift_path_for_image`). Only the file's metadata is read; no photograph is
  read or hashed. An image's hash is `None` when its `.sift` file is missing or
  cannot be read, when the file's content hash is not the image's
  `sift_content_hashes` entry (another extraction, perhaps of another
  photograph), or when its `image_file_xxh128` is not a hash; every hash is
  `None` for a reconstruction with no workspace directory. None of these is an
  error: the image pairs by name.

Reading a `sift_files` reconstruction's hashes opens one `.sift` file per
image, which is why it takes a `Progress`. It reads only what the given `.sfmr`
records, which opening that file may always do, so it needs no version 2
workspace ([workspace.md](../../workspace/workspace.md#a-command-that-uses-a-workspace-requires-version-2)).
Python reaches it as `SfmrReconstruction.find_image_file_hashes(progress=None)`,
a list of 16-byte `bytes` or `None`.

## Aligning two reconstructions (`reconstructions.rs`)

The entry points are in
[reconstructions.rs](../../../crates/sfmtool-core/src/analysis/alignment/reconstructions.rs):

```rust
pub enum AlignSource { Cameras /* default */, Points }
pub struct AlignOptions { pub source: AlignSource, pub estimate_scale: bool } // default: Cameras, true

pub struct AlignFit {
    pub transform: Se3Transform,      // source's native coordinates → target's
    pub correspondences: usize,
    pub inliers: usize,
    pub rms: f64,                     // over the inliers, in the target's units;
                                      // weighted by precision for the point mode
    pub source: AlignSource,
    pub points: Option<PointsReport>, // the point mode's account; None for cameras
    pub images: ImagePairing,
}
pub fn align_reconstructions(
    source: &SfmrReconstruction,
    target: &SfmrReconstruction,
    options: AlignOptions,
    progress: &Progress,
) -> Result<AlignFit, String>;

pub struct PointsAlignment {
    pub transform: Se3Transform,
    pub correspondences: usize,
    pub inliers: usize,
    pub rms: f64,                            // weighted by precision, targets' units
    pub report: PointsReport,
}
pub struct PointsReport {
    pub targets: Vec<TargetCorrespondences>, // one per target, in order
    pub inlier_share: f64,
    pub normalised_rms: f64,                 // what the fit minimises
    pub warnings: Vec<AlignWarning>,
}
pub fn align_by_points(
    source: &SfmrReconstruction,
    targets: &[(&SfmrReconstruction, &[(u32, u32)])], // (target, image pairs)
    estimate_scale: bool,
    progress: &Progress,
) -> Result<PointsAlignment, String>;
```

`align_reconstructions` aligns one loaded reconstruction to another: it pairs
their images ([Pairing the images](#pairing-the-images-image_pairingrs)), then fits by the
chosen mode. It is what the SfM Explorer's `Align to ▸` calls (see
[scene-graph.md](../../gui/scene-graph.md), "Node Transforms and Alignment"),
and the entry point any other Rust caller aligning two loaded
`SfmrReconstruction`s should use. `align_by_points` is the point mode alone,
over **several targets in one frame**, each with the image pairs it shares with
the source: `sfm align` aligns an input to all of its aligned neighbours at
once this way. Its binding is the one `sfm align --method points` and
`sfm xform --align-to` reach ([Python surface](#python-surface-and-cli-parameterization)).

```rust
let fit = align_reconstructions(&source, &target, AlignOptions {
    source: AlignSource::Points,
    estimate_scale: true,
}, &Progress::none())?;
for warning in &fit.points.as_ref().unwrap().warnings {
    println!("warning: {warning}");
}
```

The transform maps the **source's native coordinates into the target's native
coordinates**; composing it into a frame either reconstruction is *displayed*
in is the caller's job. Every failure (no shared images, too few
correspondences, correspondences on one line, keypoints that cannot be read, a
cancelled progress) comes back as an `Err` string a caller can show verbatim,
leaving the source where it was. The two that are about the images end with
the pairing's summary in parentheses: `the two reconstructions share no images
(images paired: 0 by file hash, 0 by name)`. `progress` is split between
pairing the images, which reads a `sift_files` reconstruction's `.sift`
metadata, one file per image, and the fit.

`AlignFit` carries the transform, the correspondence count, the inlier count,
the RMS residual `‖s·R·a + t − b‖` over the inliers, the mode, the
`ImagePairing` the fit started from, and for the point mode `points`: per
target, what each side's tracks gave (`TargetCorrespondences`, with a
`CarriedTracks` per side and the two signals below), the inlier share, the
normalised RMS, and the warnings.

**The residual of a point fit** is reported as two numbers, both over the
inliers. With `rᵢ = ‖s·R·aᵢ + t − bᵢ‖` and `vᵢ = s²·σ_a,ᵢ² + σ_b,ᵢ²`:

- `rms`, the **weighted RMS**, `sqrt(Σ rᵢ²/vᵢ / Σ 1/vᵢ)`, in the target's
  units. Each residual counts as much as the fit counts it, so a far place
  triangulated loosely, which may lie metres from the other reconstruction's
  without moving the fit, hardly moves this either: it reads how closely the
  structure that sets the fit agrees. The plain RMS does not: on the bull's two
  ground truths, whose sculpture agrees to about a centimetre and whose
  background to about a metre, it is metres.
- `normalised_rms`, `sqrt(mean rᵢ²/vᵢ)`, without units: each residual in units
  of the spread one pixel of noise per ray gives it, which is what the fit
  minimises. Two reconstructions that agree up to a similarity read about 1 or
  less, less where their keypoints are better than a pixel, and two that
  differ by a little more than their noise read a little above: 1.4 for the
  bull's two ground truths. It is over the inliers, whose residuals are within
  a few spreads by definition, so a reconstruction with a broken part or poses
  that have not converged shows in the inlier share and the warnings rather
  than here.

The camera mode's `rms` is the plain RMS over its kept centres.

### Correspondences by cameras

The paired images' camera *centres* feed `estimate_alignment` with a trimmed
refit, `AlignmentParams { rounds: 3, keep_fraction: 0.8, estimate_scale }`; the
inliers are the kept fraction under the final transform. Fewer than 3 shared
images is refused rather than fitted: two points leave the rotation about the
line joining them free. No consensus sampling: a few hundred centres are too
few for one to beat fitting them all and trimming the worst away.

## Correspondences by points (`cross_triangulation.rs`)

```rust
pub fn cross_triangulate(
    source: &SfmrReconstruction,
    target: &SfmrReconstruction,
    pairs: &[(u32, u32)],             // (source image, target image)
    progress: &Progress,
) -> Result<CrossTriangulation, CrossTriangulationError>;

pub struct CrossTriangulation {
    pub correspondences: Vec<CrossCorrespondence>, // source tracks, then target tracks
    pub source_tracks: CarriedTracks,  // the source's tracks carried into the target
    pub target_tracks: CarriedTracks,  // the target's tracks carried into the source
    pub source_own_residual_px: Option<f64>,
    pub target_own_residual_px: Option<f64>,
    pub keypoint_resolution_px: f64,
    pub pairs_used: usize,
    pub pairs_of_different_size: usize,
}
impl CrossTriangulation {
    pub fn residual_ratio(&self) -> Option<f64>;
    pub fn triangulated_share(&self) -> Option<f64>;
}
pub struct CarriedTracks {
    pub tracks: usize,             // finite points seen in two or more shared images
    pub triangulated: usize,       // of those, in front of every camera, σ finite
    pub kept: usize,               // of those, within the residual gate
    pub median_residual_px: Option<f64>,
    pub one_image_tracks: usize,   // finite points seen in exactly one shared image
    pub one_image_resolved: usize, // of those, placed on the other's patches
    pub one_image_without_patch_frames: bool,
}
pub struct CrossCorrespondence {
    pub places: WeightedCorrespondence, // source place and σ, target place and σ
    pub track_of: TrackSide,            // Source | Target
    pub carried_by: CarriedBy,          // Triangulation | Surface
    pub point: u32,                     // the track's point in its own reconstruction
}
```

**Cross-triangulation.** Take a track of the source, a finite point seen in two
or more of the shared images. Each of its keypoints in a shared image is read
as a pixel of the paired target image, put through that image's own
intrinsics (`ImageSet::image_intrinsics`: its camera with the image's focal,
principal-point, radial and rolling-shutter adjustments applied, for any
camera model) to a ray, and turned into the target's frame by the target's
pose. The rays are triangulated by `triangulate_batch`. The source's stored
point and that triangulation are one place in the two frames: one
correspondence. The target's tracks are carried through the source's cameras
the same way, so the correspondences are the same set whichever reconstruction
is the source. A track counts an image once however many of its observations
are in it. The keypoints are each reconstruction's inline `keypoints_xy`, or,
for a `sift_files` reconstruction without the column, the positions its
`.sift` files give; no descriptor is matched and no feature index is compared.

**What is left out.** A point at infinity (`w = 0`) stores a direction, not a
place, and gives no correspondence. A pixel where the camera model has no ray
is dropped. A pair whose two images differ in size is skipped and counted in
`pairs_of_different_size`, since a keypoint of one is then not a pixel of the
other (the same photographs at another resolution pair by name). A track whose
triangulation is behind one of the other's cameras, or whose own point did not
triangulate in front of its own cameras, gives nothing. Of the rest, a track
whose rays miss the triangulated point by an RMS angle above
`max(RESIDUAL_GATE_FLOOR_PX, RESIDUAL_GATE_FACTOR × median)` (1 px and 4, the
median over the direction's tracks) is dropped: a gate that follows the data,
dropping the tail of tracks the other reconstruction's cameras cannot make
meet. The RMS angle is in pixels, each ray's angle divided by its pixel angle
below.

**The uncertainty of a triangulated place.** Every correspondence carries a
1-σ length on each side, in that side's units, the uncertainty of its place at
one pixel of noise per ray. For a track of rays `dᵢ` from centres `cᵢ`, with
range `ρᵢ` to the point and pixel angle `σθᵢ` (the angle between the ray of the
keypoint and the ray of the pixel one to its right, read through the same
intrinsics), the point's information matrix is

```
J = Σᵢ (I − dᵢ dᵢᵀ) / (ρᵢ² σθᵢ²)
```

and its 1-σ length is `1 / sqrt(λ_min(J))`, along its least-constrained
direction, which for an ordinary track is the depth. A far point seen over a
short baseline gets a large σ, a near one seen widely a small σ. Each side's
σ is computed this way: the stored point's from its own track through its own
cameras, the cross-triangulated place's from the same keypoints through the
other's. Only the ratios of the weights matter to the fit, so a noise level
other than one pixel would change nothing as long as it were the same for
every ray.

**A track seen in one shared image.** One ray fixes no depth, so such a track
is not triangulated. Its place in the other reconstruction is found the way a
measurement endpoint's is
([measurement-endpoint.md](../reconstruction/measurement-endpoint.md)): its
keypoint is resolved, as a pixel of the paired image, against the other
reconstruction's patch squares in that image, or its measured patch surfaces
where it holds them, by `resolve_measurement_endpoints` with the default
`MeasurementEndpointOptions` but `max_past_border_patch_widths` at `0`, so no
square or surface is extended to a keypoint it does not hold. The resolver picks among the squares that hold
the pixel with its occlusion and cost rules, and the position it returns, the
texel's place on the chosen point's own patch, is the correspondence's other
side. A pixel no square holds, or one the resolver refuses, gives nothing; one
that resolves to a point at infinity gives nothing. This needs patch frames on
the other side: a reconstruction without them (a `sift_files` reconstruction
usually) places no such track, and `one_image_without_patch_frames` says so.
The resolver reads a reconstruction through an `EditedReconstruction`, which
holds it behind an `Arc`, so `cross_triangulate` copies the other
reconstruction once for each direction that has such a track to place and
patch frames to place it on, and not otherwise. The copy shares the patch
bitmaps, the largest column; the whole fit of the `dino_dog_toy` halves that
share one image, copies included, takes 19 ms. Taking the reconstructions as
`Arc`s would save the copy, at the cost of the binding, which holds its
reconstruction by value, copying it instead.

The place's 1-σ length is its depth uncertainty along the ray, from the
patch's placement:

```
σ = σ_q · (1 + w·ρ²) / |n · d|
```

`σ_q` is the chosen point's own σ: its 1-σ length along its least-constrained
direction, usually its depth along its own rays. It stands in for the
uncertainty of where the patch plane lies along its normal, which nothing
measures per point; the two agree where the point is seen roughly along its
normal, and `σ_q` is the larger elsewhere. `ρ = max(|s|, |t|)` is the texel's distance from the
patch centre in half-sizes, and `w` the resolver's `offset_weight` (times its
`placeholder_normal_factor` where the point's normal is a placeholder): a patch
is a plane fitted to the surface about its centre, and an error in its normal
moves the plane most at its edge, which is the same factor the resolver ranks
squares by. `|n · d|` is the cosine between the ray and the patch normal: an
offset of the plane along its normal moves the meeting along an oblique ray by
that much more. The patch's size enters through `ρ`, which measures the
texel's offset in units of it. The track's own side has its own σ as for a
triangulated track.

**One shared image.** When two reconstructions share exactly one image, every
correspondence comes from tracks seen in that image, placed on the other's
patches in both directions. A similarity is then fixed by the one camera's
rays, which place each correspondence across the line of sight, and the
patches' depths along them, which fix the scale; it is well posed when the
places on each side do not lie on one line, nor so close to one that their
spread across it is only their noise, as for any set of correspondences, and
the fit refuses otherwise (below).

**The two signals.** `residual_ratio` is, over the two directions, the larger
of a direction's median RMS angle divided by the larger of the two
reconstructions' own median RMS angles (each reconstruction's tracks through
its own cameras, by the same construction); every residual is read as at
least `keypoint_resolution_px` (the `f32` keypoint resolution of either
reconstruction, `analysis::reprojection_noise::keypoint_resolution_px`), so
that two reconstructions whose tracks meet to within round-off read 1.
`triangulated_share` is, over the two directions, the smaller share of the
tracks seen in two or more shared images that triangulated. Two reconstructions
that agree up to a similarity read a ratio near 1 and a share near 1; a
reconstruction with a part solved wrongly, but consistent in itself, makes the
other's tracks miss through its cameras and land behind them. A reconstruction
that is not consistent in itself, such as one whose poses have not converged,
reads a ratio near 1, since its own tracks miss as much.

`cross_triangulate` refuses with `CrossTriangulationError::Keypoints` when a
reconstruction's keypoints cannot be read (no inline column and no readable
`.sift` files), `PairOutOfRange` when a pair names an image that does not
exist, and `Cancelled`. It reports three phases through `progress`.

## The robust fit (`robust_similarity.rs`)

```rust
pub struct WeightedCorrespondence {
    pub source: Point3<f64>,
    pub target: Point3<f64>,
    pub source_sigma: f64, // in the source's units
    pub target_sigma: f64, // in the target's units
}
pub struct RobustSimilarity {
    pub transform: Se3Transform,
    pub inliers: Vec<bool>,   // per correspondence, in the order given
    pub residual_spread: f64, // 1.4826 · median(e)
}
pub fn fit_robust_similarity(
    correspondences: &[WeightedCorrespondence],
    estimate_scale: bool,
) -> Result<RobustSimilarity, RobustFitError>;
```

Under a similarity `x ↦ s·R·x + t`, a correspondence's **normalised residual**
is

```
e = ‖s·R·a + t − b‖ / sqrt(s²·σ_a² + σ_b²)
```

its residual in units of its expected spread. The fit has two stages.

1. **Least median of squares.** `LMEDS_SAMPLES` (500) samples of three
   correspondences, drawn with a fixed seed, are each fitted exactly (uniform
   weights, symmetric scale); a sample whose places lie on one line, on
   either side, so that a sample skipped one way is skipped the other, or
   that fits no positive scale, is skipped. The fit whose median `e` over every
   correspondence is smallest is kept. The median needs no threshold. With an
   inlier share `ε` the chance that no sample is all inliers is
   `(1 − ε³)^500`, below `10⁻¹⁰` at `ε = 0.4`.
2. **Iteratively reweighted least squares.** From that fit, each round weights
   every correspondence by `w = c(e) / (s²·σ_a² + σ_b²)`, with the Cauchy weight
   `c(e) = 1 / (1 + (e/k)²)` at `k = 2.3849 · 1.4826 · median(e)`, and refits by
   `estimate_weighted_alignment` (below), until the scale changes by less than
   `10⁻¹²` relatively and no source place moves by more than `10⁻¹²` of the
   target's extent, or 100 rounds.

A correspondence is an **inlier** of the final fit when `e ≤ 3 · max(1, 1.4826
· median(e))`. The floor at 1 is the spread one pixel of noise per ray gives:
a residual that noise explains is never an outlier, and a pair that fits to
within rounding does not call the tail of its rounding errors outliers.

**Why the weights.** A reconstruction's far background is triangulated over a
short baseline and is often placed differently by two solves; a near object is
seen widely and placed tightly. With every correspondence weighted alike, the
far places, which have the most leverage on the scale, set it, and a solve
whose background is warped against the ground truth's gets a scale tens of
percent off though its near structure agrees closely. Weighted by `1/σ²` the
near structure sets it. The fit therefore answers "the similarity that best
carries the well-triangulated structure", not "the similarity that best
carries the cameras": on a solve that is not similar to the target, the camera
centres land farther than under the camera mode, which fits them directly.

**Symmetry.** The normalised residual of the inverse transform on the swapped
correspondence is the same number, the reweighting's weights change by the
constant `s²` (which a weighted fit ignores), and the weighted fit's scale is
Horn's symmetric one. Before sampling, the correspondences are put in an order
that depends only on their two places (a hash of each place's coordinates,
the smaller first), not on which is the source, so both directions draw the
same samples. The fit of the target onto the source is the inverse of the fit
of the source onto the target, to rounding.

`RobustFitError` refuses fewer than three correspondences (`TooFew`), a place
or σ that is not finite or a σ that is not positive (`NotFinite`), places on
either side that lie on one line (`Collinear`), and a set in
which every sample lies on a line (`NoSample`). Each sentence names the reason.

A side's `n` places count as on one line when their second principal spread
is under `10⁻⁹` of the largest, or when they do not stand out from one beyond
their own noise. With `dᵢ` each place's distance from the places'
best-fitting line and `σᵢ` its 1-σ length, `χ² = Σ dᵢ²/σᵢ²` is about `2n`,
with a standard deviation of about `2√n`, when the places lie on a line and
only their noise spreads them across it (noise in the two directions across
the line); what they hold beyond that, `χ² − 2n`, fixes the rotation about the
line to within about `1/√(χ² − 2n)` radians. The side is refused when

```
χ² < 2n + 2·k·√n + k²,   k = COLLINEAR_SIGMAS = 3
```

that is, unless its spread across the line exceeds pure noise by three of that
noise's standard deviations and what remains fixes the rotation to a third of
a radian. The factor is a judgement. The test reads each place's own σ, and
it holds only as far as those σ describe the places' noise: a σ larger than a
place's real noise across the line, as the depth uncertainty of a place on a
patch is, makes the test stricter, and a σ smaller than it makes the test
pass a line it should refuse. The correspondences of the bull's one-image
pair, 31 of them, read `χ²` of 2,041.5 and 6,612.5 on their two sides against a
bar of 104; full-overlap pairs read in the millions.

## Warnings on a point fit

`align_by_points` reads each signal on the worst target and adds an
`AlignWarning`, whose `Display` is a sentence naming the signal, its value,
its bar and what it suggests, when it passes its bar:

| Warning | Signal | Bar | Healthy pairs measured | Broken pair measured |
|---|---|---|---|---|
| `ResidualRatio { ratio }` | `residual_ratio` | above `RESIDUAL_RATIO_WARNING`, 5 | 0.83 to 1.65 | 20.9 |
| `TriangulatedShare { share }` | `triangulated_share` | below `TRIANGULATED_SHARE_WARNING`, 0.9 | 0.96 to 1.00 | 0.76 |
| `InlierShare { share }` | the fit's inlier share | below `INLIER_SHARE_WARNING`, 0.85 | 0.97 to 1.00 | 0.79 |

The bars are a judgement, set between the healthy pairs and the one broken pair
these were measured on, and they rest on that one broken pair. The healthy
pairs are fourteen: the two ground truths of each of `seoul_bull_sculpture` and
`kerry_park` against each other, and uncorrected solves of the four `test-data`
captures against their ground truths. The broken pair is a `kerry_park` solve
with eight of its 48 cameras placed 14 m to 166 m wrong, against its ground
truth. Copies of the ground truths with every pose disturbed (about 0.5° and
2 % of the camera spread), as an unconverged solve's are, read an inlier share
of 0.87 to 0.95, close to its bar, and a residual ratio of 1, since their own
tracks miss as much as the other's do. A warning does not refuse the fit: a
reconstruction with a broken part still has a part that aligns, and the warning
says the transform may describe only that part.

## Least-squares fit (`least_squares.rs`)

`estimate_alignment(source_points, target_points, n_points, params) ->
Result<Se3Transform, AlignmentError>` computes the least-squares similarity aligning
`n` uniformly-weighted source points to target points. Points are flat
`&[f64]` slices of length `3 * n` (row-major `x0, y0, z0, x1, …`). `params`
is an `AlignmentParams { rounds, keep_fraction, estimate_scale }`; its
`Default` (`rounds = 1`, `keep_fraction = 1.0`, `estimate_scale = true`) is the
single-shot similarity fit described here — see [Trimming and rigid
fits](#trimming-and-rigid-fits) for the other knobs.

The classical SVD construction (the Kabsch/Umeyama solution):

1. **Centroids** of both sets; both sets are centered.
2. **Cross-covariance** `H = Σ w · (sᵢ − s̄)(tᵢ − t̄)ᵀ` with uniform
   `w = 1/n`.
3. **SVD** `H = U Σ Vᵀ`, then `R = V Uᵀ`.
4. **Proper-rotation correction:** if `det(R) < 0`, the third row of `Vᵀ` is
   negated before recomputing `R` (reflection → rotation).
5. **Scale** `s = Σ w · tᵢ' · (R sᵢ') / Σ w · sᵢ' · sᵢ'` (primes are the
   centered points). When the source points have zero variance (single point
   or all coincident), scale is undetermined and defaults to `1.0`.
6. **Translation** `t = t̄ − s · R · s̄`.

### The weighted fit with a symmetric scale

`estimate_weighted_alignment(source_points, target_points, weights,
estimate_scale) -> Result<Se3Transform, AlignmentError>` is the same
construction with a weight per correspondence (`n` is `weights.len()`): the
centroids and `H` are weighted, `w = wᵢ / Σ wⱼ`, and the scale is Horn's

```
s = sqrt(Σ wᵢ ‖tᵢ'‖² / Σ wᵢ ‖sᵢ'‖²)
```

rather than Umeyama's. Umeyama's scale fits the target as a function of the
source, so swapping the two sets does not give the inverse; Horn's is the
ratio of the two sets' weighted spreads, the same either way, and since `H` of
the swapped sets is `Hᵀ`, whose rotation is `Rᵀ`, the fit of the target onto
the source is exactly the inverse of this one. The scale is never negative.
The robust fit ([The robust fit](#the-robust-fit-robust_similarityrs)) fits
through it.

### The fit at a given rotation

`estimate_alignment_at_rotation(source_points, target_points, n_points,
rotation, params) -> Result<Se3Transform, AlignmentError>` is the fit of
`estimate_alignment` with `R` given rather than fitted, for a caller that has
the rotation from elsewhere: steps 2 to 4 are left out, and the centroids,
Umeyama's scale, the translation, the trimming and the errors are the same. It
is internal to `sfmtool-core`. The scale is the least-squares one at that
rotation, so it is zero or negative where the points do not correspond under
it, which the caller checks. The [image subset
consensus](../geometry/image-subset-consensus.md#the-consensus) brings one
run's cameras into another's frame with it, at the mean rotation between their
orientations.

### Rank-deficient input

For degenerate configurations the SVD's nullspace columns are arbitrary
orthonormal completions, so the raw `V Uᵀ` could contain an arbitrary
rotation about the unconstrained axes. The implementation fixes only the
genuinely unconstrained cases, keyed off the numerical rank of `H`
(singular values relative to the largest, threshold `1e-10`):

- **Rank 0** (single point / all coincident): `R = I`.
- **Rank 1** (collinear points): the two nullspace columns of `V` are forced
  to match `U`'s, so the rotation about the constrained axis is identity.
- **Rank 2+**: fully determined by SVD + the det correction (the third axis
  is fixed by orthonormality); left untouched.

### Errors

`estimate_alignment` returns `AlignmentError::NoPoints` when `n_points` is 0
and `AlignmentError::PointsLength` when either slice does not hold
`n_points * 3` values; the binding raises each as `ValueError`.
`estimate_weighted_alignment` returns the same two, and
`AlignmentError::Weights` when a weight is negative or not finite or every
weight is zero. One point is accepted, and gives `R = I`, `s = 1` and the
translation between the two.

### Trimming and rigid fits

`params.rounds > 1` enables trimmed refitting: after the first fit over all
correspondences, each subsequent round re-selects the `keep_fraction` of
correspondences with the smallest residual `‖s·R·src + t − tgt‖` under the
previous fit and refits on that subset, discarding gross mismatches.
`params.estimate_scale = false` fixes the scale at `1.0` (a rigid fit) by
skipping the scale step. With the default `rounds = 1` the trimming loop does
not run, so the result is identical to the single-shot fit above.

## Python surface and CLI parameterization

`sfmtool.analysis.align_by_points(source, targets, estimate_scale=True,
progress=None)` is the binding of `align_by_points`
([analysis/align_by_points.rs](../../../crates/sfmtool-py/src/analysis/align_by_points.rs)):
`targets` is a list of `(target, pairs)` rows, `pairs` the
`(source image, target image)` index pairs `pair_images` returns. It returns a
dict of `transform` (an `Se3Transform`), `correspondences`, `inliers`,
`inlier_share`, `rms` (the weighted RMS), `normalised_rms`, `warnings` (the
sentences) and `targets`, one dict per
target with `correspondences`, `pairs_used`, `pairs_of_different_size`,
`residual_ratio`, `triangulated_share`, `none_reason` (why a target gave no
correspondence, else `None`), and `source_tracks` and `target_tracks`, dicts of
`CarriedTracks`' fields. A refusal raises `ValueError` with the reason, and a
cancelled progress `InterruptedError`.

`sfm align --method points` and the `sfm xform` operations `--align-to` and
`--align-to-input` call it through
`align/by_points.py::estimate_alignment_from_points`, which hands the result
back as an `AlignmentResult` with the binding's fields beside the transform.
`sfm align` passes every aligned neighbour of the input being aligned as a
target; `--align-to` passes its one target. A target that gives no
correspondence adds none; when no target gives one, the alignment fails with
each target's reason. The fit has no option on the command line: the
correspondences, the weights and the robust fit choose no threshold a person
could tune.

`sfmtool.analysis.estimate_alignment(source_points, target_points, rounds=1,
keep_fraction=1.0, estimate_scale=True)` binds the uniform least-squares fit.

See [`specs/cli/reconstruction/align-command.md`](../../cli/reconstruction/align-command.md) for the CLI
surface and multi-reconstruction ordering.

## Testing

Sibling `tests.rs` files under `analysis/alignment/least_squares/` cover exact
recovery of known transforms, rank-deficient inputs (identical points,
collinear points), reflection avoidance and scale recovery, and the weighted
fit's symmetric scale: weights that leave one correspondence out fit as if it
were absent, and the fit of the swapped sets is the inverse.

`analysis/alignment/robust_similarity/tests.rs` covers, on synthetic
correspondences of a known similarity: exact correspondences fitted exactly
and all inliers; a third of wrong correspondences rejected; the weights
holding the scale to within 2 % where the same correspondences with one σ for
all are more than 10 % off (an object before a background whose warp grows
with distance); the fit of the swapped correspondences being the inverse; the
fit of the swapped correspondences in eight other orders being the inverse too,
on a set fitted equally well by two transforms, where the least-median stage's
start decides which one the fit lands on; residuals within one pixel of noise
never being called outliers, however tightly the rest fit; a line 0.005 wide
with σ 0.01 refused as collinear and the same line 2 wide fitted; lines 10⁻⁵
to 10⁻³ wide whose 20 to 200 places carry noise of their declared σ on both
sides refused; a rigid fit;
three correspondences being enough; and each refusal.

`analysis/alignment/cross_triangulation/tests.rs` covers each correspondence
pairing a point with its own place in the other frame, with σ in proportion to
the frames' scales; the correspondences being the same set whichever side is
the source; a pair of images of different sizes skipped; a pair past the end
refused; a cancelled progress; a track in one shared image counted and left
out without patch frames; and the σ of a two-ray track matching its closed
form, `(1 + z²) σθ / √2` for a baseline of 2 at distance `z`.

`analysis/alignment/image_pairing/tests.rs` covers each step of the pairing
rule: images of one file paired across different names, the same name on two
files left unpaired and reported, a name pairing where a hash is missing, an
image paired by hash not paired again by name, a hash held by several images
on one or both sides, a repeated name, and the summary.
`reconstruction/image_file_hashes/tests.rs` covers where the hashes come from:
the stored column, a `.sift` file whose content hash matches, one that is
another extraction, one with no hash, a missing file, no workspace, and a
cancelled read.

`analysis/alignment/reconstructions/tests.rs` works one level up, on a fixture
pair built the way the GUI spec asks for: reconstruction B is reconstruction A
put through a *known* similarity, so the assertions are about where B's points
and cameras land rather than about the transform's components (which sidesteps
the quaternion sign ambiguity). It covers both modes' round trips, an
`embedded_patches` pair, a `sift_files` side without keypoints, the checked-in
Seoul bull ground truth against a moved copy of itself with no warning, the
fit of the bull's two ground truths each onto the other being inverse, two
halves of the bull sharing one image aligning on its patch squares (and
refused, with the reason, without patch frames), a bull with a broken part
aligned with an inlier-share warning, each warning against its bar, that the
landed cameras face the way the target's do, rigid vs similarity, the
exclusion of points at infinity, renamed images of the same files aligning by
their hashes in both modes, same-named images of different files pairing by
name, and each refusal path.
