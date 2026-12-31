# Measurement Endpoint

A distance measurement in an `.sfmr` file is a real-world distance between two
**endpoints**, and each endpoint is a pixel in one image of the reconstruction
rather than a 3D point ([formats/sfmr-file-format.md](../../formats/sfmr-file-format.md#distances-annotationsdistance)
§ 10 "Annotations", the distance kind). Comparing the measurement with the
reconstruction, which is how its scale is set and how its distortion is
checked, needs each endpoint as a 3D position, and this operation gives it. An
observation of a point in a patch-based reconstruction carries a **square**:
the point's patch, slid across the line of sight so that its centre lies on the
keypoint's ray, and projected into the photograph. When the endpoint's pixel
lies inside the square of an observation in its image, the pixel is a known
position `(s, t)` on that point's patch, a texel of every render of the patch,
and the patch says where it is in 3D. The operation finds the observations
whose squares hold the pixel, picks one, and returns the texel and the 3D point
it stands for. Where the reconstruction holds a measured patch surface for
the point, the square carries that surface, and the pixel is the place where
its ray meets the surface (§ "On a measured patch surface"). When no
observation's square holds the pixel, the flat square that ends nearest it
answers, its patch's plane continued a little past the border, and the answer
says that it was **extrapolated** and by how much (§ "Past a square's border").
When none is near enough, it refuses and
gives the reason in a sentence a person can act on; in SfM Explorer the usual
remedy is **Create Track Here** at the endpoint's pixel, which builds a track
with an observation centred on it. The same mapping run backwards gives, for
each candidate, the pixels in the point's other photographs that show the same
texel, where the endpoint can move to without moving on the surface (§ "The
views of an endpoint").

The candidates are only the observations in the endpoint's own image. Patches
with no observation in the image are not candidates. Usually exactly one
square holds the pixel, and that observation is the answer with no ranking: no
stored reading is read and no cost is computed. Where several hold it, each
candidate in the front layer gets a cost in the manner of the reference-view
rule ([core/patch/reference-view.md](../patch/reference-view.md)), read from
the observation's own stored readings, which prefers smaller patches with
finer resolution and sharper texture holding the pixel near their centre.
Everything is read from stored data, with no photograph, so the operation is
cheap enough to run again after every edit. The form of the cost and its
constants are still to be measured, with the questions that remain open, in
[drafts/measurement-endpoints.md](../../drafts/measurement-endpoints.md).

## Rust API

In [`reconstruction::measurement_endpoint`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint.rs),
with its tests in
[`measurement_endpoint/tests.rs`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/tests.rs).
It takes an `EditedReconstruction`, as the bench's operations do, so that SfM
Explorer can resolve endpoints against the reconstruction it is editing
without materialising it; the bindings wrap an `SfmrReconstruction` in one
(`EditedReconstruction::new`).

```rust
pub enum EndpointPosition {
    Finite { position: [f64; 3] },      // scene units
    AtInfinity { direction: [f64; 3] }, // a unit direction; no distance to it
}
impl EndpointPosition { pub fn finite(&self) -> Option<[f64; 3]>; }

/// One observation in the endpoint's image whose square holds the pixel, or,
/// where none does, one whose square extended within the limit reaches it.
pub struct EndpointCandidate {
    pub point: u32,                 // live index in the edited reconstruction
    pub observation: usize,         // index within the point's own track
    pub patch_coords: [f64; 2],     // (s, t) on the point's patch, in [-1, 1]²
                                    // unless extrapolated
    pub past_border_patch_widths: f64, // of the patch's full width; 0 inside
    pub position: EndpointPosition, // the 3D point that texel stands for
    pub depth: f64,                 // along the pixel's unit ray; ∞ at infinity
    pub standing: CandidateStanding,
}
impl EndpointCandidate { pub fn is_extrapolated(&self) -> bool; }

pub enum CandidateStanding {
    Alone,                          // the only square: no ranking was made
    Ranked(EndpointCost),           // one of several, in the front layer, or
                                    // one of several extended equally little
    Nearest,                        // no square holds the pixel; this one ends
                                    // nearest it: no ranking was made
    Excluded(EndpointExclusion),    // not eligible
}

pub struct EndpointCost {
    pub localization: f64,      // ℓ: scene units, or degrees at infinity
    pub localization_read: bool,// whether ℓ is the observation's own reading
    pub capped_radius: f64,     // the step on a reading at its cap
    pub offset: f64,            // O
    pub angle: f64,             // A
    pub agreement: f64,         // Z
    pub cost: f64,              // the product
}
impl EndpointCost { pub fn ln_parts(&self) -> [(EndpointTerm, f64); 5]; }
pub enum EndpointTerm { Localization, CappedRadius, Offset, Angle, Agreement }
pub enum EndpointExclusion { BackFacing, BehindFrontLayer, NotNearest }

pub struct EndpointResolution {
    pub chosen: usize,                      // into `candidates`
    pub candidates: Vec<EndpointCandidate>, // ascending point, then observation
}
impl EndpointResolution {
    pub fn chosen(&self) -> &EndpointCandidate;
    pub fn position(&self) -> EndpointPosition;
}

pub enum EndpointRefusal {                  // Display: a sentence naming the remedy
    NotPlaced,                              // only from the two distance calls
    NoSuchImage { image: u32, image_count: usize },
    NoPose { image: u32 },
    PixelOutsideImage { image: u32, pixel: [f64; 2] },
    NoPatchFrames,
    NoObservations { image: u32 },
    NoSquareInReach { image: u32, pixel: [f64; 2], nearest: Option<NearestSquare> },
    AllExcluded { candidates: Vec<EndpointCandidate> },
    InvalidPastBorderLimit { max_past_border_patch_widths: f64 },
}
/// The observation whose square ends nearest a pixel none reaches.
pub struct NearestSquare {
    pub point: u32,
    pub observation: usize,
    pub past_border_patch_widths: f64,
}

pub struct MeasurementEndpointOptions {     // impl Default: § "Parameters"
    pub max_past_border_patch_widths: f64,  // of the patch's full width
    pub layer_depth_factor: f64,
    pub offset_weight: f64,
    pub placeholder_normal_factor: f64,
    pub reference_view: ReferenceViewOptions,
}
impl MeasurementEndpointOptions { pub fn validate(&self) -> Result<(), EndpointRefusal>; }

pub fn resolve_measurement_endpoint(
    edited: &EditedReconstruction,
    image: u32,
    pixel: [f64; 2],
    options: &MeasurementEndpointOptions,
) -> Result<EndpointResolution, EndpointRefusal>;
/// The same for many endpoints, each `(image, pixel)`, in the order given.
pub fn resolve_measurement_endpoints(
    edited: &EditedReconstruction,
    endpoints: &[(u32, [f64; 2])],
    options: &MeasurementEndpointOptions,
) -> Vec<Result<EndpointResolution, EndpointRefusal>>;

pub struct ResolvedDistanceMeasurement {
    pub endpoints: [Result<EndpointResolution, EndpointRefusal>; 2],
    pub scene_distance: Option<f64>, // both endpoints finite
}
pub fn resolve_distance_measurements(
    edited: &EditedReconstruction,
    options: &MeasurementEndpointOptions,
) -> Vec<ResolvedDistanceMeasurement>;
/// One distance's two endpoints, each an image and a pixel or `None` for one
/// not placed, resolved as `resolve_distance_measurements` resolves each
/// stored row.
pub fn resolve_distance_endpoints(
    edited: &EditedReconstruction,
    endpoints: [Option<(u32, [f64; 2])>; 2],
    options: &MeasurementEndpointOptions,
) -> ResolvedDistanceMeasurement;

/// Another observation of a candidate's point, at the pixel where its square
/// holds the candidate's texel.
pub struct EndpointView {
    pub point: u32,
    pub observation: usize,             // within the point's track
    pub image: u32,
    pub pixel: [f64; 2],
    pub patch_coords: [f64; 2],         // the candidate's (s, t)
    pub localization: Option<f64>,      // the observation's stored ℓ; None unread
    pub viewing_angle_deg: Option<f64>,
    pub resolves_to: Option<u32>,       // the resolver's pick at that pixel
}
impl EndpointView { pub fn resolves_elsewhere(&self) -> bool; }
/// The pixels in other images that hold the same texel of each candidate's
/// patch as `(image, pixel)` does.
pub fn endpoint_views(
    edited: &EditedReconstruction,
    image: u32,
    pixel: [f64; 2],
    options: &MeasurementEndpointOptions,
) -> Result<Vec<EndpointView>, EndpointRefusal>;
/// The pixel of observation `observation`'s image where its square holds
/// texel `patch_coords` of point `point`'s patch; `None` where a view of it
/// would be dropped.
pub fn texel_pixel(
    edited: &EditedReconstruction,
    point: u32,
    observation: usize,
    patch_coords: [f64; 2],
) -> Option<[f64; 2]>;
```

`resolve_distance_measurements` reads the value's measurements
(`EditedReconstruction::measurements`), which are its own where an edit set
them. `resolve_distance_endpoints` is the same reading of a distance that is not
stored, such as a measurement item on the bench
([../bench/editable-measurement.md](../bench/editable-measurement.md)), so an
item and the row it came from read alike until one of them changes.

**An endpoint not placed reads as `NotPlaced`.** A stored row may leave an
endpoint absent, and a bench item may have one that is not placed yet
([formats/sfmr-file-format.md](../../formats/sfmr-file-format.md#distances-annotationsdistance)).
Both distance calls give such an endpoint `Err(EndpointRefusal::NotPlaced)`,
whose sentence says it is not placed rather than naming an image or a pixel,
and the measurement no `scene_distance`; the other endpoint is resolved as
usual. It is a refusal because it answers the same question the others do, why
the endpoint has no position, so a caller that reports refusals reports it with
them. `resolve_measurement_endpoint` is always given an image and a pixel, and
never gives it.

**Why the whole-file call names the distance kind.** A file's annotations
come in kinds ([`AnnotationsData`](../../formats/sfmr-file-format.md#10-annotations-optional-version-17)),
and `resolve_distance_measurements` reads only the distance kind and returns
a distance between its two endpoints, which another kind need not have. One
endpoint is a pixel whatever kind it belongs to, so
`resolve_measurement_endpoint` and its options keep the general name.

**Why every candidate is returned.** Where the pick is wrong, the person
correcting it needs to see which other squares held the pixel and why each one
lost. With one candidate the list has one entry, `Alone`. This is what the
reference-view rule's `ReferenceChoice` does for views, and `ln_parts` splits
a cost so that a caller can name the term that cost a candidate most against
the pick, as `ReferenceStanding::costliest_term` does.

**Why a refusal is an error and not an empty resolution.** Every caller has to
say something to the person when an endpoint has no position, and each refusal
says something different: an unposed image is fixed by resecting it, a
reconstruction with no patch frames by converting it with
`sfm xform --to-embedded-patches`, a pixel no square reaches by Create Track
Here. The refusal's sentence names the remedy. `NoSquareInReach` also names the
observation whose square ends nearest the pixel and how far past its border the
pixel is, so a caller can say how much nearer the endpoint has to be, and
`InvalidPastBorderLimit` refuses a limit that is negative or not finite,
whatever the endpoint.

**At infinity is a position, not a refusal.** A pixel on the sky can lie in the
square of a point at infinity; that is a real answer, and it says the
measurement cannot be compared with anything. `resolve_distance_measurements`
gives such a measurement no `scene_distance` and does not refuse its endpoint.

**One candidate is not ranked.** Most pixels on a surface lie in exactly one
observation's square, since the squares of one image's observations rarely
overlap. Then that observation is the answer and its standing is `Alone`: the
front layer is not formed, no stored reading is read and no cost is computed.
The only test it still passes is the back-facing one, a single dot product, so
that a square seen from behind is refused (`AllExcluded`) rather than used.

**Cost of a call.** One endpoint visits every live point's observations once
to find those in its image, a few dozen floating-point operations for each in
the image, and reads the stored readings only where two or more squares hold
the pixel, or end equally near it: well under a second on the largest
reconstructions in `test-data`,
so it takes no `&Progress`. A file holds a handful of measurements.
`resolve_measurement_endpoints` gathers every image's observations in one pass
and resolves each endpoint against its own image's, in parallel, so many
endpoints cost one pass over the reconstruction rather than one each.
Alignment by points resolves the keypoints of the tracks one reconstruction
sees in only one image it shares with another this way, with
`max_past_border_patch_widths` at `0`, so it takes no extrapolated answer
([../analysis/reconstruction-alignment.md](../analysis/reconstruction-alignment.md#correspondences-by-points-cross_triangulationrs)).

An example call, from the viewer after an edit:

```rust
let opts = MeasurementEndpointOptions::default();
for (i, m) in resolve_distance_measurements(&edited, &opts).iter().enumerate() {
    match (&m.endpoints[0], &m.endpoints[1], m.scene_distance) {
        (Ok(_), Ok(_), Some(d)) => println!("measurement {i}: {d:.4} scene units"),
        (Err(e), _, _) | (_, Err(e), _) => println!("measurement {i}: {e}"),
        _ => println!("measurement {i}: an endpoint is at infinity"),
    }
}
```

## From the pixel to a texel

An observation `j` of point `p` in image `i` fixes its square exactly
([formats/sfmr-file-format.md](../../formats/sfmr-file-format.md) § "The
embedded-patch feature relationship"): the point's frame `u`, `v`, outward
normal `n = normalize(u × v)`, centred on the **anchor** `A_j`, the point on
the keypoint's ray at the point's distance across the line of sight. The
square is `{ A_j + s·u + t·v : (s, t) ∈ [−1, 1]² }`, the patch as
`OrientedPatch::seen_at_keypoint` gives it through the image's own intrinsics
(`ImageSet::image_intrinsics`). This is the square every render of the
observation draws, and the one its stored readings were taken on.

With the pixel's ray `x = o + λ d` (`o` the camera centre, `d` the unit ray
`ImageSet::world_ray` casts), the operation solves

```
λ d − s u − t v = A_j − o
```

for `(λ, s, t)`. The square holds the pixel where `λ > 0` and
`(s, t) ∈ [−1, 1]²`, its border included. Since the square's projection into
image `i` is the
observation's render, `(s, t)` is exactly the texel of that render that shows
the pixel, in the grid every reading of the observation is in. Where the
observation has no anchor (a keypoint ray at or past a right angle to the line
of sight), or no inline keypoint (a `sift_files` reconstruction), the square
is centred on the point itself, `A_j = X_p`, the fallback the format names and
the renders use. For a point at infinity the square is the set of directions
`p + s u + t v`, with `p` the anchored unit direction, and the same system is
solved with `o = 0`: the pixel's direction is a positive multiple of one of
them.

**The texel names a 3D point.** `(s, t)` is a position on the point's patch,
the same in every view of it. The endpoint's position is that place on the
point's own patch, `X_p + s·u + t·v`: the patch as triangulated from all its
views, not shifted by this view's keypoint. It is not the place on this
observation's square, `A_j + s·u + t·v`, which lies on the pixel's own ray.
The two differ by `A_j − X_p`, this observation's reprojection residual
carried across the line of sight. That residual is a property of one view's
keypoint, not of the surface, and two endpoints resolved through observations
in different images would otherwise each carry their own view's residual into
the distance between them. For a point at infinity the position is the unit
direction of `p + s·u + t·v` on the point's own patch.

### Past a square's border

The system above gives `(s, t)` for every pixel whose ray meets the square's
plane in front of the camera. Where **no** square in the image holds the pixel,
the rule reads how far past its border each flat square is met, as a fraction of
the patch's full width, the whole square's from side to side:

```
past = (max(|s|, |t|) − 1) / 2
```

A square is `2` wide in `(s, t)`, so `past = 1/8` is `0.25` past the border
there, and 3 texels at the patch resolution 24. A fraction of the width means the
same on every patch, whatever resolution its bitmap is stored at or whether one
is stored. For a patch whose two sides differ in length it is the fraction of
the side the place lies past.

- **The nearest answers.** The observation with the least `past` is the answer,
  if that is at most `max_past_border_patch_widths`: one number says both which
  is nearest and whether it is near enough. One observation answers, and no
  positions are combined, so a person can see which patch the position came
  from. Its standing is `Nearest`, with no cost computed. Where several are
  exactly equally near, they are `Ranked` by the cost (§ "The cost") and picked
  as there, but without the front layer's limit on depth; a finite one goes
  before one at infinity.
- **Depth is not compared.** A patch counts by its own width, so where a large
  far patch and a small near one are both in reach, the far one answers if it
  ends nearer in its own widths, and a square at infinity can answer beside a
  finite one in the same way. The front layer (§ "Occlusion at an edge") decides
  only among squares that hold the pixel.
- **The position is the same expression**, `X_p + s·u + t·v`, now with `|s|` or
  `|t|` over `1`: the point's own patch plane continued. So the position does
  not step as a pixel crosses a square's border. A square of directions, at
  infinity, extends across its directions and its answer stays a direction.
- **Every square in reach is reported**, in ascending order as ever, those that
  are not the nearest excluded with `NotNearest`.
- **Seen from behind.** An extended square that faces away (`n · d ≥ 0`) is
  excluded with `BackFacing`, and is not the nearest. Where only such squares
  are in reach, the endpoint is refused with `AllExcluded`.
- **At a grazing angle.** The limit bounds the place in space and not only in
  `(s, t)`: a place in reach is within `(1 + 2·limit)·(|u| + |v|)` of the
  square's centre, and its depth is within that of the centre's. On a plane
  seen nearly edge-on, one pixel of the image past the border is many patch
  widths along the plane, so that pixel is past the limit however near the
  square is drawn to it; and past the plane's horizon the ray meets it only
  behind the camera (`λ ≤ 0`), which is no meeting. There is no limit on the
  angle itself, as there is none for a square that holds the pixel.
- **Out of reach.** The refusal is `NoSquareInReach`, with the nearest
  observation that faces the camera and its `past`, or none where the image has
  no such observation.

**A pixel some square holds is not extrapolated.** It is resolved by the rest
of this spec with no extended square considered, so the limit changes no answer
that a limit of `0` gives. Beside an occluding edge that means a far surface's
square that holds the pixel answers although a near one ends just short of it.
What an edge annotation's vertex reads there is a proposal in
[drafts/geometric-annotations.md](../../drafts/geometric-annotations.md#what-a-vertex-reads-with-its-side-flags).

**A measured surface is not extended.** An observation of a point with a
measured patch surface (§ "On a measured patch surface") is a candidate only
where the pixel's ray meets that surface at a texel it sees. A pixel past its
border, or in a hole of it, is refused unless another observation's flat square
holds it or reaches it. How such a surface would be continued is a proposal in
[drafts/geometric-annotations.md](../../drafts/geometric-annotations.md#how-a-measured-surface-is-continued).

**How far off an extrapolated position is.** Measured on the four `_v01` ground
truths in `test-data`: half of a reconstruction's points, picked at random, were
taken out, a pixel that one of their squares holds was read from the squares
left, with the limit raised to `0.5`, and the position compared with the one
the full reconstruction gives. The error is in widths of the patch that
answered, the median and in brackets the 90th percentile:

| Dataset | Held by a square left | Up to `1/16` past | `1/16` to `1/8` | `1/8` to `1/4` | `1/4` to `1/2` |
|---|---|---|---|---|---|
| `seoul_bull_sculpture` | 0.076 (0.26) | 0.087 (0.43) | 0.084 (0.48) | 0.102 (0.53) | 0.175 (1.18) |
| `dino_dog_toy` | 0.014 (0.06) | 0.016 (0.07) | 0.021 (0.09) | 0.026 (0.12) | 0.034 (0.18) |
| `seattle_backyard` | 0.033 (0.12) | 0.036 (0.19) | 0.040 (0.25) | 0.053 (0.34) | 0.072 (0.50) |
| `kerry_park` | 0.033 (0.12) | 0.047 (0.19) | 0.060 (0.36) | 0.056 (0.39) | 0.116 (3.39) |

Between `1/16` and `1/8` the median is 1.1 to 1.8 times that of a pixel another
square holds, and the 90th percentile 1.5 to 3 times. The 90th percentile rises
faster because the nearest square can lie on another surface than the pixel
does. The comparison is with the position another patch gives, which has an
error of its own, not with a surveyed surface, and the pixels are those within
`1/80` of the image width of a keypoint, not places where no patch was ever fitted.

### On a measured patch surface

A reconstruction that holds patch surfaces
([patch-surface.md](patch-surface.md)) gives a measured point a surface: its
square displaced along the normal by the point's heights, texel `(s, t)` at
height `h` lying at `C + s·u + t·v + h·e·n`, with `e = sqrt(|u × v|)` the
half-extent the heights are measured in. Every render of the observation is
drawn through that surface, so the pixel stands for the place where its ray
meets it, not where it meets the flat square. The observation's square
`A_j + s·u + t·v` carries the surface at its own keypoint, as the renders
draw it, and the ray is met with it by `OrientedPatch::meet_surface`, the
march of [patch-surface.md § Marching a ray through the surface](patch-surface.md#marching-a-ray-through-the-surface)
that SfM Explorer's Patches point style and `sfm render-patches` draw the
surface with, so the resolver puts a pixel on the place a person sees there.

- **The texel and the position.** `(s, t)` are the texel coordinates of the
  meeting and `h` its height; the depth is the distance along the ray to it.
  The position is the same texel at the same height on the point's own
  surface, `X_p + s·u + t·v + h·e·n`, for the reason the flat case uses
  `X_p` rather than `A_j`.
- **A miss is not a candidate.** An excluded texel is not part of the
  surface, so a ray that passes through excluded texels, or passes only
  under the surface, does not make the observation a candidate, as a pixel
  outside a flat square does not; the resolver goes on with the other
  squares, and refuses with `NoSquareInReach` where none holds the pixel and no
  flat one reaches it (§ "Past a square's border").
  It does not fall back to the flat square, whose texel there would name a
  place that is not on the surface.
- **A texel the observation does not see is a miss.** Where the ray meets
  the surface from above at a texel whose visibility bit the observation has
  at `0`, the photograph shows something else at the pixel, which is what the
  bit records, and the observation is not a candidate. The ray does not pass
  on to a farther part of the same surface: whatever hides the texel hides
  what lies behind it along the same ray.
- **Seen from behind.** The back-facing test reads the square's normal, as
  for a flat square. For a square seen from behind the ray is met with the
  surface's underside, so the candidate still appears, excluded with
  `BackFacing`, and the refusal `AllExcluded` names the remedy as before.
- **What stays flat.** An unmeasured point is its flat square by definition,
  and resolves exactly as in a reconstruction without patch surfaces, byte for
  byte. A measured point is met through its surface also where its field is
  flat (`BitmapSurface::of_point_view`), and so is not extended past its border.
  A point at infinity has no surface,
  since a height along its normal has no meaning, and resolves on its flat
  square of directions as before.

A point with no patch frame has no square and is not a candidate. A
reconstruction with no patch frames at all is refused with `NoPatchFrames`,
and an image no live point is observed in with `NoObservations`, rather than
`NoSquareInReach`, since each remedy differs.

## Occlusion at an edge

This section and the next apply only where two or more squares hold the pixel,
but that the cost also decides between squares extended equally little.

A square reaches past its keypoint by the patch's half-size, so near an
occluding edge the square of a point on the far surface, observed beside the
edge, can reach behind the near surface the person clicked on. Only the
surface nearest the camera is seen at the pixel, so the ranking is made within
the **front layer**: the candidates whose depth along the pixel's ray is within
`layer_depth_factor` times the nearest candidate's patch half-size
(`max(|u|, |v|)`) of the nearest depth. A candidate behind it is excluded with
`BehindFrontLayer`. A finite square whose normal faces away from the camera
(`n · d ≥ 0`) is excluded with `BackFacing` and does not set the layer; the
square of a point at infinity is never back-facing, as
`OrientedPatch::is_front_facing` reads it. A square of a point at infinity is
in the front layer only when no finite square that faces the camera holds the
pixel. Where every candidate is back-facing, the endpoint is refused with
`AllExcluded`.

## The cost

Within the front layer, each candidate gets a cost and the lowest is picked;
a tie goes to the nearer depth, then to the lower point index. As in the
reference-view rule ([core/patch/reference-view.md](../patch/reference-view.md)
§ "The rule"), the cost is one length multiplied by factors, each `1` where it
has nothing to say, so that a factor of `2` reads as "this candidate counts as
if it placed the endpoint twice as loosely":

```
cost = ℓ · S · O · A · Z
```

The terms read **the candidate observation's own stored reading**
([formats/sfmr-file-format.md](../../formats/sfmr-file-format.md) § "Observation
readings"), which was taken on exactly the square the pixel was mapped
through.

- **`ℓ`, the localization length.** How precisely this observation fixes its
  square on the surface. The square follows the keypoint, so an error in the
  keypoint moves the texel the pixel maps to by the same number of grid px.
  The observation's ZNCC self-similarity ellipse (`stored_ellipse` of its row)
  says how far its render can slide over itself and still match; `ℓ` is its
  semi-major axis mapped onto the patch (`SelfSimilarityEllipse::on_patch`),
  whose grid px are `2|u| / R` and `2|v| / R` in scene units, `R` the
  readings' resolution. This is the term that prefers a smaller patch with
  finer resolution: at the same `R`, a patch half the size has grid px half
  the size, so the same reading fixes the texel twice as closely. And it
  prefers the observation whose render holds sharper texture. An observation
  with no reading takes the reference-view rule's `unread_radius` grid px, a
  circle. Where the reconstruction stores no readings, `R` is the stored
  bitmaps' side, and where it stores neither, `1`, a grid px then being the
  patch's whole width; every candidate of a call is read at the same `R`. For
  a point at infinity `on_patch` reads the axis as an angle in degrees, so
  `ℓ` is an angle; such a candidate is only ever ranked against other points
  at infinity.
- **`S`, the step on a radius at the cap.** A semi-major axis at or above the
  readings' `max_radius` is a lower bound and takes the reference-view rule's
  `capped_radius_factor`, as there; otherwise `1`.
- **`O`, the offset factor.** `1 + offset_weight · ρ²`, with
  `ρ = max(|s|, |t|)` the texel's distance from the patch centre in
  half-sizes. A patch is a plane fitted to the surface around its centre, and
  how far the surface departs from that plane, through curvature or an error in
  the normal, grows with the distance from the centre. A small patch that holds
  the pixel near its edge can lose here to a larger one that holds it near its
  centre. Where the point's stored `normal_confidence` is `0`, a placeholder
  normal, the weight is multiplied by `placeholder_normal_factor`, since a
  guessed normal tilts the plane the texel is read from.
- **`A`, the angle factor.** `1 + angle_weight · tan θ`
  (`ReferenceViewOptions::angle_factor`), with `θ` the viewing angle of the
  square in the current geometry (`viewing_angle`). A square seen obliquely
  is foreshortened, so one image pixel spans more of the patch along its tilt,
  and the texel a pixel maps to is less certain.
- **`Z`, the agreement factor.** The reference-view rule's agreement penalty
  (`ReferenceViewOptions::agreement_penalty`) on the shortfall `1 − z` of the
  observation's blur-matched ZNCC `z` against the point's stored bitmap: `1`
  inside its band, growing below it, and `1` where the score was not read. An
  observation that does not look like its point is a poor witness of where
  the point's texels fall in this image. The shortfall is read below `1`
  rather than below the best candidate's score, as the rule does for views,
  because the candidates are different points scored against different
  bitmaps, and the blur-matched score already leaves a sharp view unpenalised
  for detail the bitmap lacks.

The cost has no term for how well the track fixes the point's own position,
which the texel's 3D point inherits; whether it needs one is open in
[drafts/measurement-endpoints.md](../../drafts/measurement-endpoints.md). Nor is
the observation's zoom (grid px per photograph px) a term: how many grid px one
photograph pixel covers is set by the camera, the surface and the angle, and
is the same for every square on one surface at one pixel; what differs between
candidates is the size of their grid px, which `ℓ` already reads.

## Parameters

Fields of `MeasurementEndpointOptions`. The values are starting values, to be
measured by the harness in
[drafts/measurement-endpoints.md](../../drafts/measurement-endpoints.md).

| Field | Default | Reason |
|---|---|---|
| `max_past_border_patch_widths` | `0.125` | How far past its border a flat square is extended to a pixel no square holds, as a fraction of the patch's full width, the whole square's; the limit itself is in reach, and `0` extends none. `1/8` is 3 texels at the patch resolution 24. § "Past a square's border" states what is measured of the error there. |
| `layer_depth_factor` | `1.0` | Patches of one surface agree in depth to within about their own size. |
| `offset_weight` | `1.0` | A texel at the patch edge counts as twice as loose as one at its centre. |
| `placeholder_normal_factor` | `4.0` | A placeholder normal can be off by tens of degrees. |
| `reference_view` | `ReferenceViewOptions::default()` | The cost reads its `angle_weight`, `capped_radius_factor`, `unread_radius`, `agreement_band` and `agreement_scale`: the same readings, read the same way as the rule reads them. Its other fields do not apply. |

## The views of an endpoint

`endpoint_views` runs the mapping of § "From the pixel to a texel" backwards,
so that an endpoint can move to another photograph without moving on the
surface. SfM Explorer's *Switch image…* popup lists what it returns
([../../gui/annotation-view.md](../../gui/annotation-view.md) § "Switching
an endpoint's image").

**Which observations are offered.** The resolver's candidates at `(image,
pixel)`, chosen or not, excluded or not, each a texel `(s, t)` of its point's
patch. For each, every other observation `k` of the point gives one view: its
square, the patch slid onto `k`'s keypoint and seen through `k`'s image's own
intrinsics (`seen_at_keypoint`, as § "From the pixel to a texel" builds it),
holds the texel at `A_k + s·u + t·v`, or on a measured surface at
`A_k + s·u + t·v + h(s, t)·e·n`, and the view's pixel is where that place
projects in `k`'s image. The resolver at that pixel solves the same system for
the same square and finds the same `(s, t)`, so a switch keeps the point and
the texel unless another square holds the pixel there and wins. For a point
at infinity the place is the direction `p_k + s·u + t·v`, projected as a ray.

**A view is dropped** where its image has no pose, where the place projects
outside `[0, width) × [0, height)` of the image or behind the camera, and
where the square faces away from that camera along the ray to the place
(`n · d ≥ 0`, the resolver's back-facing test), since the resolver would not
use that square there. On a measured surface a view is also dropped where
the texel is excluded, where `k`'s visibility bit for it is `0`, and where the
surface meets the ray from `k`'s camera before the texel's place (by more
than `10⁻³` half-extents in `s`, `t` or `h`): `k`'s photograph does not show
the texel, and the resolver at the pixel would not find it. Only views that
show the texel are offered, as only they let the endpoint move without moving
on the surface. The first two tests are the rule `BitmapSurface::shows_sample`
reads for the observation's tile; the third, that no other part of the
surface hides the texel from `k`'s camera, is the view's own, since the
visibility bits are stored data that need not record every such hiding.

**What each view carries.** The observation's own stored `ℓ`, read as the
cost reads it (§ "The cost"), or `None` where it has no reading; the viewing
angle of its square from its camera; and `resolves_to`, the point the
resolver picks at the view's pixel, `None` where it refuses the pixel there.
`resolves_elsewhere` is whether that is not the view's own point: another
square holds the pixel in that photograph and wins the ranking, or none is
eligible. The views of the chosen candidate's point come first, then the
others' in the resolver's order of candidates, each in the order of its
point's track.

**The views of an extrapolated endpoint.** The candidates are then the squares
in reach, and each view is the pixel where the other observation's square,
extended, holds the same `(s, t)`. That place is as far past that square's
border as past the endpoint's own, so the resolver at the view's pixel reaches
it within the same limit, and gives the same point and place there unless
another square holds the pixel or ends nearer it; `resolves_to` says which point.

**It shares the resolver's refusals.** Where the endpoint itself is refused
there is no texel to carry anywhere, and the caller shows the same sentence
for both.

**One observation and one texel.** `texel_pixel` is the same mapping for a
texel that did not come from a pixel: the pixel of observation `k`'s image
that shows texel `(s, t)` of the point's patch, `None` where a view of it would
be dropped, and also for a texel outside `[-1, 1]²` or not a number, which no
square holds. SfM Explorer's 3D view maps the texel under the pointer on a
point's drawn patch, or its drawn measured surface, into its reference image
with it, so an endpoint taken
there resolves to the spot clicked
([../../gui/annotation-view.md](../../gui/annotation-view.md) § "The spot
under the pointer"). `endpoint_views` builds each view through the same
private function, so the two cannot disagree.

**Cost of a call.** One pass over the live points gathers every image's
observations, as `(point, k)` lists in the order the resolver visits them.
The endpoint and each view are then resolved against their own image's list
alone, through the same private function the resolver calls with its one
image's list, so a view's `resolves_to` is exactly the resolver's answer at its
pixel. A call is therefore about one pass over the reconstruction plus, for
each view, a pass over the observations in its image, with the views resolved
in parallel: 4 ms on `dino_dog_toy`'s ground truth for an endpoint on its
longest track (54 views), well under a second on the largest reconstructions
in `test-data`, so it takes no `&Progress`. A caller computes the views when
they are asked for, not every frame.

## Python bindings

`SfmrReconstruction.resolve_measurement_endpoint(image, xy, **options)`,
`SfmrReconstruction.resolve_distance_measurements(**options)` and
`SfmrReconstruction.measurement_endpoint_views(image, xy, **options)`, in
[`reconstruction/measurement_endpoint.rs`](../../../crates/sfmtool-py/src/reconstruction/measurement_endpoint.rs).
The options are keywords named as the fields above, with the reference-view
fields flat (`angle_weight`, `capped_radius_factor`, `unread_radius`,
`agreement_band`, `agreement_scale`). A resolution is a dict of `chosen` and
`candidates`, each candidate a dict of its fields, with `position` and
`direction` (one of them `None`), `standing` as `"alone"`, `"ranked"`,
`"nearest"` or `"excluded"`, `exclusion` and `cost`. A
`max_past_border_patch_widths` that is negative or not finite raises
`ValueError` from all three. The single endpoint raises `ValueError`
with the refusal's sentence; the batch gives each measurement's `endpoints`
(`None` where refused), `refusals` (the sentence, `None` where resolved) and
`scene_distance`. The views are a list of dicts of `EndpointView`'s fields,
`pixel` and `patch_coords` as pairs, with `resolves_elsewhere` beside
`resolves_to`; a refusal raises `ValueError` with its sentence. Each call
wraps a copy of the reconstruction in an
`EditedReconstruction`. The logic stays in Rust.

## Testing

In [`measurement_endpoint/tests.rs`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/tests.rs),
on synthetic reconstructions of two posed cameras and a few patches:

- A pixel in exactly one square resolves to it as `Alone`, and resolves the
  same on the reconstruction with its readings stripped.
- An observation's own keypoint resolves to texel `(0, 0)`, and a pixel off it
  to the texel its render shows there, at `X_p + s·u + t·v` on the point's own
  patch and not on the slid square.
- A pixel held by squares of equal patches resolves to the one it is nearest
  the centre of.
- A small patch holding the pixel at its centre beats a large one; the large
  one wins once the pixel is near the small one's edge.
- Two observed squares on stacked surfaces: the far one is `BehindFrontLayer`
  though its cost is the lower, and wins once the layer reaches it.
- A patch whose point has no observation in the image is no candidate; a
  deleted point is no candidate.
- Each refusal, with its sentence, and a stored endpoint that is absent read
  as `NotPlaced` beside the other one resolved, with no `scene_distance`.
- A pixel in the square of a point at infinity resolves to `AtInfinity`, and a
  measurement with such an endpoint has no `scene_distance`.
- A similarity transform keeps every texel, moves every position with it, and
  scales `scene_distance` and every cost by its scale.
- The views of an endpoint on a known texel land at the pixels where the other
  observations' squares, slid onto their keypoints, hold that texel, each with
  its stored `ℓ`; the resolver at each finds the same point and texel.
- A view whose texel lands outside its image, and one whose square faces away
  from its camera, are dropped.
- `texel_pixel` lands where the square slid onto each observation's keypoint
  holds the texel, the centre texel on the keypoint, and the resolver there
  finds the same point and texel; it answers `None` for a texel outside the
  square or not a number, a point or observation that does not exist, a place
  off the image, and a square seen from behind.
- A view whose pixel another square holds and wins there resolves elsewhere.
- Every candidate is offered, the chosen one's views first; the views refuse as
  the resolver does.
- The views of a point at infinity seen in three images land where each
  square holds the texel's direction, resolve back to the same point and
  texel at infinity, and read `ℓ` in degrees.
- On a measured surface with known heights, a pixel resolves to the texel and
  height where its ray meets the surface, at `X_p + s·u + t·v + h·e·n`, away
  from the flat square's answer
  ([`measurement_endpoint/tests/surface.rs`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/tests/surface.rs)).
- A pixel whose ray passes through an excluded texel, or meets a texel the
  observation does not see, is refused where the flat square holds it.
- The views of an endpoint on a measured surface land where the other
  observations show its place on the surface, and resolve back to the same
  texel; a view that does not see the texel is not offered, and `texel_pixel`
  answers `None` for it and for an excluded texel.
- A view whose sight line to the texel crosses a ridge of the surface is not
  offered, though its visibility bits say it sees the texel, and a view that
  sees over the ridge is.
- A pixel past a square's border resolves on the patch's plane up to the default
  limit, on a large and a small patch alike, and past it is refused with the
  nearest observation and its distance; the limit itself is in reach and the
  next smaller number is not; `0` refuses every pixel no square holds
  ([`measurement_endpoint/tests/extrapolate.rs`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/tests/extrapolate.rs)).
- Of two squares in reach the one that ends nearer in its own widths answers; two
  equally near are picked by cost and then by point.
- An extended square seen from behind is excluded; on a patch seen nearly
  edge-on a pixel one pixel past the border is refused, what is answered lies
  within the bound stated above, and past the plane's horizon there is no nearest
  square; a square at infinity extends to a direction.
- A measured point is not extended past its border or into its hole, and a flat
  neighbour in reach answers there.
- An extrapolated endpoint's views land where the other squares, extended, hold
  the same place, and one another square holds is marked with that square's
  point.
- On a grid over every image of the seoul_bull ground truth, every pixel a
  square holds resolves the same as with a limit of `0`.
- A negative or unbounded limit is refused by every call.
- A measured square seen from behind is a `BackFacing` candidate, refused as
  `AllExcluded`.
- A measured point at infinity with an excluded and an unseen texel resolves,
  offers its views and maps its texels as its flat square does.
- A reconstruction whose points are all unmeasured resolves every pixel of a
  grid, and offers every view, exactly as without a surface.
- Over a grid of pixels of every image, a resolution against an image's entry
  of the observations gathered for all images at once is the resolver's own
  answer exactly, `resolve_measurement_endpoints` over the grid gives the same
  answers, and each view's `resolves_to` is the resolver's pick at its
  pixel.

[`tests/rust_bindings/reconstruction/test_measurement_endpoint_rust_bindings.py`](../../../tests/rust_bindings/reconstruction/test_measurement_endpoint_rust_bindings.py)
checks the bindings on the seoul_bull ground truth, the views of an
observation's keypoint landing on the other keypoints of its track, and an
extrapolated pixel's place on the patch's plane with its own distance as the
limit and with a smaller one.
