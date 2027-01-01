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
observation's square holds the pixel, the one that ends nearest it
answers, its patch's plane continued a little past the border, or its measured
surface a little past the texels it includes, and the answer
says that it was **extrapolated**, from which of the two and by how much
(§ "Past a square's border", § "Past a measured surface").
When none is near enough, it refuses and
gives the reason in a sentence a person can act on; in SfM Explorer the usual
remedy is **Create Track Here** at the endpoint's pixel, which builds a track
with an observation centred on it. The same mapping run backwards gives, for
each candidate, the pixels in the point's other photographs that show the same
texel, where the endpoint can move to without moving on the surface (§ "The
views of an endpoint"). The vertex of an edge annotation is a pixel too, and
says on which sides of the edge there is a surface; the same operation, run on
the observations of one side at a time, reads it (§ "An edge's vertex").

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
    pub extrapolated_from: Option<ExtrapolatedFrom>, // None where the square holds it
    pub position: EndpointPosition, // the 3D point that texel stands for
    pub depth: f64,                 // along the pixel's unit ray; ∞ at infinity
    pub standing: CandidateStanding,
}
impl EndpointCandidate { pub fn is_extrapolated(&self) -> bool; }

/// What was continued to a pixel no square holds.
pub enum ExtrapolatedFrom {
    PatchPlane,                       // a flat square's plane
    MeasuredSurface { texel: usize }, // the surface, at the height of this texel, the
                                      // nearest in the photograph; y·R + x
}
impl ExtrapolatedFrom {
    pub fn name(self) -> &'static str;      // "patch_plane", "measured_surface"
    pub fn texel(self) -> Option<usize>;
}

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

/// One side of an edge at a vertex: a driver's, driving along the tangent.
pub enum EdgeSide { Left, Right }
pub struct EdgeVertexResolution { /* private fields */ }
impl EdgeVertexResolution {
    /// The rule's answer from one side's observations; None: not flagged.
    pub fn side(&self, side: EdgeSide) -> Option<&Result<EndpointResolution, EndpointRefusal>>;
    pub fn pick(&self, side: EdgeSide) -> Option<&EndpointCandidate>;
    pub fn chosen_side(&self) -> EdgeSide;
    pub fn chosen(&self) -> &EndpointCandidate; // the vertex's
    pub fn position(&self) -> EndpointPosition;
    pub fn distance_between_sides(&self) -> Option<f64>; // both picks finite
}
pub enum EdgeVertexRefusal {
    TangentNotADirection { tangent: [f32; 2] },
    NoSideFlagged,
    Pixel(EndpointRefusal), // the image, the pixel, the settings, ...
    /// Each flagged side's refusal, and what answers with no flags.
    NoPatchOnFlaggedSides(Box<NoPatchOnFlaggedSides>),
}
/// The position of an edge's vertex, read under its side flags.
pub fn resolve_edge_vertex(
    edited: &EditedReconstruction,
    vertex: &EdgeVertex, // the file's: image, xy, tangent_xy, the two flags
    options: &MeasurementEndpointOptions,
) -> Result<EdgeVertexResolution, EdgeVertexRefusal>;
/// The same for many vertices, in one pass over the reconstruction.
pub fn resolve_edge_vertices(/* .., vertices: &[EdgeVertex], .. */)
    -> Vec<Result<EdgeVertexResolution, EdgeVertexRefusal>>;
/// Every vertex of every stored edge, a list per edge.
pub fn resolve_edge_annotations(/* edited, options */)
    -> Vec<Vec<Result<EdgeVertexResolution, EdgeVertexRefusal>>>;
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
Here. The refusal's sentence names the remedy and says how far off the nearest
patch ends (*no patch reaches the pixel (the nearest ends 0.200 patch widths from
it); use Create Track Here at the pixel to build a track observed there*). It
names neither the image, the pixel nor the point by number, since the caller
shows the sentence beside the endpoint; `NoSquareInReach` holds them, with the
nearest observation, and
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
the pixel, or end equally near it. Where nothing holds the pixel, the measured
surfaces that can be in reach are looked at too (§ "Past a measured surface",
which gives times): well under a second on the largest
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
the rule reads how far past its border each flat square is met (a measured one is
the subject of § "Past a measured surface"), as a fraction of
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
A vertex of an edge, whose side flags say which side its surface is on, reads
the near one there (§ "An edge's vertex").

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

### Past a measured surface

A measured patch surface (§ "On a measured patch surface") is continued to a
pixel whose ray meets no part of it: outside the square, past an edge the
measurement gave up at, and over a hole inside the square alike. The code is
[`measurement_endpoint/continued_surface.rs`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/continued_surface.rs).

- **The height comes from the nearest texel in the photograph.** Of the texels
  that are included and that the observation sees, the one whose drawn outline
  lies nearest the pixel in the image is the texel continued from, the lowest
  index among equals. A texel is drawn as the quadrilateral of its four corners,
  each at the mean height of the included texels that share it. An excluded texel
  or an unseen one is never continued from, and one with a corner the camera
  model does not project, behind the camera or outside the model's domain, is
  skipped. The outline is used and not the texel's centre: beside a foreshortened
  texel, long and narrow in the photograph, the centre of a texel further along
  can be the nearer one. In the measurement below the centre gives the same
  medians, but on three of the four files a 99th percentile a quarter to a half
  higher up to `1/32` past a side where the pixel's own patch answers, and 5 to 9
  points fewer of the views of § "The views of an endpoint".
- **At that texel's height.** The ray is met with the plane through that texel's
  height `h` parallel to the patch's own, on the square slid onto the keypoint,
  which gives `(s, t)`; the position is `X_p + s·u + t·v + h·e·n` on the point's
  own surface. The surface's slope is not used.
- **The distance is measured on the patch**, from `(s, t)` to the square, in the
  `(s, t)` grid, of the nearest texel *there* that is included and seen: the
  larger of the distances along `s` and `t`, as a fraction of the patch's full
  width. That texel need not be the one the height comes from. On a foreshortened
  patch the point of the border nearest the pixel in the photograph can lie
  further along the border than the place does, so measured from the height's
  texel the distance of a flat surface could exceed the flat square's. The limit
  is the same `max_past_border_patch_widths`, so it does not depend on the
  surface's resolution. For a surface that is flat with every texel included, the place, the
  depth and the distance are the flat square's, to within rounding.
- **It can be 0.** Where the surface has relief, the place on the texel's plane can
  lie over an included texel although the ray passed the surface beside it.
  `extrapolated_from`, not the distance, says that a candidate was extrapolated.
  The distance does not count a difference in height: beside a step in the surface
  the place can be at the height of one side over a texel of the other, at
  distance `0` and off the surface there by as much as the step.
- **A ray that meets an unseen texel stays a miss.** The photograph shows
  something else there, and a surface is not continued over it.
- **Flat squares and measured surfaces compete by one measure**, the least
  distance in widths, with the ties, the order, the standings and the exclusions
  of § "Past a square's border". Seen from behind, every included texel counts,
  and the candidate is excluded with `BackFacing`.
- **A pixel some square or surface holds resolves as with a limit of `0`**, and
  a limit of `0` continues no surface.
- **The position can step.** Between two pixels whose nearest texels differ, the
  height is that of another texel. It can also step where the ray leaves the
  surface, since the surface's height at a texel's edge, a mean over the texels
  that share it, is not the texel's own.

**What is looked at.** The place continued to lies on the part of the ray whose
height over the patch is one a surface can have, `[−1, 1]` half-extents, so the
least distance of that part past the square's border bounds every candidate's
distance from below. It takes one 3×3 inverse and decodes no surface. The observations
are visited in ascending order of it, and once it is past both the limit and
the nearest found so far the rest are left out; the bound changes no answer. A
surface looked at costs `(R + 1)²` projections through the camera model and one
comparison a texel. A hole has the bound `0`, so a surface whose square the pixel
is in is always looked at.

Times of a read with a release build, on the copies described below, for 300 pixels
spread evenly over the images: 8 to 31% of them were held and 2 to 8% extrapolated,
so most took the slow path. *No surface continued* is the rule that extends only
flat squares, on the same files:

| Dataset | One endpoint, median (90th percentile) | 300 in one call |
|---|---|---|
| `dino_dog_toy`, 85 images | 0.5 ms (0.9 ms) | 9 ms |
| the same, no surface continued | 0.4 ms (0.7 ms) | 6.5 ms |
| `kerry_park`, 48 images | 0.13 ms (0.3 ms) | 3.3 ms |
| the same, no surface continued | 0.04 ms (0.07 ms) | 0.8 ms |
| `seattle_backyard`, 26 images | 0.2 ms (0.4 ms) | 4 ms |
| the same, no surface continued | 0.13 ms (0.3 ms) | 2.5 ms |
| `seoul_bull_sculpture`, 17 images | 0.06 ms (0.15 ms) | 1.7 ms |
| the same, no surface continued | 0.03 ms (0.05 ms) | 0.6 ms |

The slowest single endpoint took 1.5 ms. A limit of `0` takes the same time, since
its refusal names the nearest patch too. A pixel that something holds looks at no
surface to continue.

**How far off a continued position is.** Measured on copies of ground truths in
`test-data` given measured surfaces by `sfm xform --to-patch-surfaces
--refine-normals`, since none of the files stores any: `dino_dog_toy`'s (1238
measured points, 99% of their texels included), `seattle_backyard`'s (279, 97%)
and `seoul_bull_sculpture`'s `_v01` (240, 93%), and `kerry_park`'s `_v02` (349,
95%), at resolution 24. Part of every measured surface's included texels was excluded: *past
a side*, all beyond a line across the patch at a random angle and offset; *over a
hole*, a disc 0.4 half-extents in radius inside the square; each four times over,
or eight for `kerry_park`. Pixels the whole
surface holds were then read from what was left with the limit raised to `1/4`,
and compared with the whole surface's position. The error is in widths of the
patch that answered, the median and in brackets the 90th percentile:

| Dataset, hidden | Held by another patch | Up to `1/32` past | `1/32` to `1/16` | `1/16` to `1/8` | `1/8` to `1/4` |
|---|---|---|---|---|---|
| `dino_dog_toy`, side | 0.007 (0.02) | 0.004 (0.02) | 0.005 (0.02) | 0.006 (0.03) | 0.006 (0.04) |
| `seattle_backyard`, side | 0.034 (0.17) | 0.011 (0.11) | 0.018 (0.14) | 0.029 (0.18) | 0.047 (0.23) |
| `seoul_bull_sculpture`, side | 0.054 (0.28) | 0.007 (0.12) | 0.014 (0.13) | 0.020 (0.14) | 0.033 (0.16) |
| `kerry_park`, side | 0.019 (0.09) | 0.006 (0.07) | 0.008 (0.07) | 0.013 (0.08) | 0.018 (0.11) |
| `dino_dog_toy`, hole | 0.007 (0.02) | 0.002 (0.01) | 0.004 (0.02) | 0.004 (0.02) | |
| `seattle_backyard`, hole | 0.029 (0.11) | 0.009 (0.05) | 0.014 (0.08) | 0.019 (0.08) | |
| `seoul_bull_sculpture`, hole | 0.052 (0.22) | 0.006 (0.09) | 0.010 (0.12) | 0.014 (0.07) | |
| `kerry_park`, hole | 0.016 (0.08) | 0.004 (0.05) | 0.006 (0.05) | 0.007 (0.04) | |

A cell has 394 to 2367 pixels; past `1/8` over a hole there were 13 to 30, too few
to state. A pixel on a texel that was left has the same position as before, so its error
is 0 by construction, and the first column is the comparison: a hidden pixel
that another patch holds, which is what answers with no extension. Up to `1/8`
the median past a side is 0.1 to 0.9 times that column's.

*The tail* is mostly pixels that another patch than their own answers, near a depth
edge, where that patch is at another depth. Of the places within the limit, an error
over one patch width was seen in none of 4519 on `dino_dog_toy`, 8 of 5844 on
`seattle_backyard`, 32 of 4101 on `seoul_bull_sculpture` and 29 of 5816 on
`kerry_park`. Another patch answered in all of them, at a depth more than 5% off.
A pixel another patch holds is as far off in 0, 0.08, 1.7 and 0.3% of cases,
against 0, 0.14, 0.8 and 0.5% here. The size of such an error is set by the depth
between the two surfaces, not by the extension, so no bound on it is stated. Where
the pixel's own patch answered, the 99th percentile between `1/16` and `1/8` past a
side is 0.05, 0.36, 0.30 and 0.20 widths, in the same order, over 547 to 1018
pixels, and the largest error within the limit was 0.9.

*Where the height's texel is not the nearest on the patch*, which is so of 12% of
the places within the limit on `dino_dog_toy` and 17 to 19% on the other three,
the height can be of a part of the surface further off than the distance
says: over `1/8` from the place in 3 to 5% of them, and at most 0.42. With relief that
costs a little: where the pixel's own patch answered, the median error of those
3 to 5% is 0.003, 0.033, 0.016 and 0.011 widths, against 0.002, 0.010, 0.006
and 0.004 where one texel gives both, and their 99th percentile 0.06, 0.43, 0.37 and 0.16,
against 0.04, 0.24, 0.17 and 0.16.

Not measured: a place where the masked-plane step itself gave a surface up, whose
true position no file holds, and which can be harder than a hidden part it did
measure; a crease or a cliff as such; and the tangent plane in place of the held
height.

### An edge's vertex

An edge annotation is a polyline along an edge of the scene
([formats/sfmr-file-format.md](../../formats/sfmr-file-format.md#10-annotations-optional-version-17)).
Each vertex is a pixel in one image with the edge's direction there, its
**tangent**, and two **side flags** saying on which sides of the edge there is a
surface, left and right being a driver's when driving along the tangent on the
image. An edge often has another surface behind it, so its vertex is where the
rule above goes wrong most: a square of the surface behind holds the pixel, and
the square of the surface that ends at the edge falls just short of it. The
flags say which of them is meant. `resolve_edge_vertex` runs the rule on the
observations of one side alone; the code is
[`measurement_endpoint/edge_vertex.rs`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/edge_vertex.rs).

- **Which side an observation is on.** By its keypoint `k`, the pixel its square
  is centred on, against the straight line through the vertex `v` along its
  tangent `(tx, ty)`: on the right where
  `tx · (k.y − v.y) − ty · (k.x − v.x) > 0`, on the left where it is negative,
  and on neither side exactly on the line. Where the square is centred on the
  point itself, for lack of a keypoint or of an anchor on its ray, `k` is the
  pixel the point projects to. On a panorama `k` is taken in the copy of the
  image nearest the vertex, so a side is read across the seam. Only the vertex's
  own image is used, and no other vertex.
- **One flag.** The position is the rule's pick among that side's observations,
  held or extrapolated, with the same options. A patch on the other side is not
  taken, also where it holds the pixel, so a patch of the flagged side can be
  extrapolated to a pixel some square holds.
- **Both flags.** Each side is resolved by itself, and both answers are in the
  result. The vertex's position is one of the two picks, the one the rule prefers
  when it is given those two observations alone: one whose square holds the pixel
  before an extrapolated one, then as among any squares. Where one side has no
  position it is the other's, and the result says so. `distance_between_sides` is
  how far apart the two are.
- **No position.** Where no flagged side has a patch in reach the vertex is
  refused, though a patch on the other side may hold the pixel. The refusal has
  each flagged side's own, and what the rule answers with no flags and on which
  side: *no patch on the left of the edge reaches the pixel (the nearest there ends
  0.500 patch widths from it); without the side flags a patch on the right would
  answer, which holds the pixel; check the vertex's tangent and sides, or use
  Create Track Here on the flagged side*.
- **A flag does not say how far away the surface is.** A flagged side can show a
  surface that meets the edge or one far behind it, and nothing here tries to tell
  them apart. With both flags the distance between the sides does: small where the
  two surfaces meet at the edge, and as large as the gap where they do not.

The rule itself takes no flags: an endpoint of a distance reads as it did, and
what is gathered for a side is gathered only for a vertex. A vertex costs one run
of the rule for each flagged side, a run on two observations where both have a
pick, and one more run for the refusal. The vertex is read as the file stores it,
its pixel a `float32`, so an edge on the bench and the row its commit writes read
alike.

**What the flags change, measured.** No reconstruction in `test-data` stores an
edge, so vertices were constructed at depth breaks: beside a patch whose neighbour in
the image is nearer to or farther from the camera by more than two of its widths, a
pixel its square holds, on the way to that neighbour's keypoint. The tangent runs
across the line from the mean keypoint of the near patches at its depth to that of
those at the neighbour's, and the flag is its own side. A tenth of the points,
the patch's among them, was taken out, and the pixel read with the flag and with none,
at the default limit, from surfaces measured with `sfm xform --to-patch-surfaces
--refine-normals`. The error is the distance from the place the patch taken out has
at the pixel, in that patch's widths: the median, in brackets the 90th percentile, and
the share over one width.

| Dataset | Vertices | No flags: read | Error | Over 1 | With the flag: read | Error | Over 1 |
|---|---|---|---|---|---|---|---|
| `seoul_bull_sculpture` `_v01` | 194 | 110 | 0.118 (0.51) | 5.5% | 62 | 0.095 (0.33) | 0 |
| `dino_dog_toy` `_v01` | 246 | 109 | 0.013 (0.05) | 0.9% | 63 | 0.015 (0.03) | 0 |
| `seattle_backyard` `_v01` | 251 | 116 | 0.025 (0.10) | 0 | 55 | 0.021 (0.10) | 0 |
| `kerry_park` `_v02` | 432 | 238 | 0.189 (3.14) | 24.8% | 135 | 0.096 (0.85) | 0 |

No position read with the flag was off by more than one patch width, where 66 of the
573 read without it were, 59 of them on `kerry_park`. The medians change little on the
other three. The flag does this mostly by refusing: of the 66, it gave 6 a position
within one width and refused 60, and it refused 198 more whose position without the
flag was within one width. Those were read from a patch whose keypoint is across the
line though its surface is the right one. In 152 of the 198 its square or surface holds
the pixel, so it lies across the line, and the other 46 were extrapolated to it. The
keypoint is a median of 0.19 of the patch's projected width past the line, and at most
half of it in 184. A refusal names what the rule would have answered, so a person can
judge it.

Counting a patch as on the flagged side also where its keypoint is past the line by up
to a fraction of its own projected width reads more vertices, and more of them wrongly.
The rule does not do this:

| Past the line by up to | Read | Over 1 | Of the 198, read |
|---|---|---|---|
| 0 (the rule) | 315 | 0 | 0 |
| 0.05 | 350 | 2 | 33 |
| 0.125 | 388 | 9 | 64 |
| 0.25 | 466 | 18 | 134 |
| 0.5 | 539 | 45 | 185 |

What this does not show: the tangents and flags come from the construction, which knows
the patch's depth and its neighbours', and not from a person looking at an edge in the
photograph. The line is placed to put the patches at the other depth across it, so a
wrong answer from the flagged side is rare by construction: at 23 of the 1123 vertices
the flagged side had a keypoint within 0.75 of its patch's width of the pixel whose
distance from the camera differs from the true place's by more than one width. That
no answer with the flag was off by over a width says little about an edge with a patch of another surface on its flagged
side. A drawn edge follows the line on the object, which can put more or fewer
patches on the right side than a line across the means of a dozen keypoints. The
breaks are where a reconstruction has patches on both sides, not where it has
patches on one side only. With the nearest patch taken out more vertices have nothing in reach
than beside a stored edge. The error is against another patch's place, not a surveyed
surface; and the vertices of one place in several images are counted each, so the
sample is smaller than the counts.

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
  squares, and only where none holds the pixel is the surface continued
  (§ "Past a measured surface").
  It does not fall back to the flat square, whose texel there would name a
  place that is not on the surface.
- **A texel the observation does not see is a miss.** Where the ray meets
  the surface from above at a texel whose visibility bit the observation has
  at `0`, the photograph shows something else at the pixel, which is what the
  bit records, and the observation is not a candidate. The ray does not pass
  on to a farther part of the same surface, and the surface is not continued
  there: whatever hides the texel hides
  what lies behind it along the same ray.
- **Seen from behind.** The back-facing test reads the square's normal, as
  for a flat square. For a square seen from behind the ray is met with the
  surface's underside, so the candidate still appears, excluded with
  `BackFacing`, and the refusal `AllExcluded` names the remedy as before.
- **What stays flat.** An unmeasured point is its flat square by definition,
  and resolves exactly as in a reconstruction without patch surfaces, byte for
  byte. A measured point is met through its surface also where its field is
  flat (`BitmapSurface::of_point_view`).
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
| `max_past_border_patch_widths` | `0.125` | How far a flat square is extended past its border, or a measured surface past its nearest texel on the patch, to a pixel no square holds, as a fraction of the patch's full width, the whole square's; the limit itself is in reach, and `0` extends none. `1/8` is 3 texels at the patch resolution 24. § "Past a square's border" and § "Past a measured surface" state what is measured of the error there. |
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
A place a measured surface was continued to projects at its height, and is
offered where the ray from the other camera meets no included texel and the other
observation's surface, continued to that pixel, gives the same place to within
`10⁻³` half-extents. It gives another where that photograph is nearest another
texel of another height, or where the observation does not see the texel; the
endpoint would then move on the surface. The distance there is measured from the
texels that observation sees, so it can differ, and past the limit `resolves_to`
is `None`. On the copies described under "How far off a continued position is",
continued places had such a view in 77 to 87% of the other observations of their
points.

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

## Moving an edge's vertex to another image

A command that drops images moves each edge vertex in one of them to a kept
image that sees the same place, and drops the vertex where there is none. A
vertex marked on the painted line of a road in one photograph is then at the same
spot of the line in another. `move_edge_vertices`, in
[`measurement_endpoint/moved_vertex.rs`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/moved_vertex.rs),
finds that image:

```rust
/// Entry `i` is `vertices[i]` as it was where its image is kept, the moved
/// vertex where another image was found, `None` where there is none.
pub fn move_edge_vertices(
    edited: &EditedReconstruction,
    vertices: &[EdgeVertex],
    kept: &[bool],              // by image index
    options: &MeasurementEndpointOptions,
) -> Vec<Option<EdgeVertex>>;
```

`SfmrReconstruction::subset_by_image_indices` calls it for the stored edges
([stored-annotations.md](stored-annotations.md#what-each-operation-does-to-the-edges))
and `Bench::delete_image` for the edges on the bench
([../bench/editable-annotation.md](../bench/editable-annotation.md#when-an-image-is-deleted)).
`edited` is the reconstruction before the drop: after it the vertex names no
image, and the point it is on may be gone. Images are named by their indexes there, in
the answer too, and the caller renumbers.

**Which image.** The vertex is read under its side flags
(§ "An edge's vertex"), and one with no position is dropped. The images it can
go to are the views of the point its position is on (§ "The views of an
endpoint"): the other observations of that point, each at the pixel where its
square holds the same texel. With both flags that is the point of the chosen
side. A view is taken only if its image is kept and the moved vertex, read there
under its flags, is at the same place, to within a hundredth of the width of the
patch it was read from before the move.

The place is enough: the position may be read there from another point, whose patch
can be of another width. A patch counts only where the vertex's flags let it, by the
side its keypoint is on in the new image, with no tolerance on the line: with one
flag a patch across the line is not read there, even one at the same place. The
place is compared with the one before this drop, so a vertex moved by several drops,
one after another, can end more than a hundredth of a width from where it was drawn.

With both flags the position may also be read from the other side, and one of the
two sides may have no patch in reach. The vertex keeps both flags, which say where
there is a surface and not what a photograph's patches show of it. A view where both
sides have a position is taken before any where one has none, whatever the angles.

Among the views that are otherwise equal, the one with the smallest viewing angle
is taken, and of equal angles the one with the lower image index, so the answer
does not depend on the order of the observations or on threads. A view that reads
the point the vertex was on is not preferred to one that reads another. A place read
past a patch's border or on a measured surface has views as an endpoint's does, and
so has one at infinity.

**The tangent and the flags.** The tangent is carried by the mapping that carries
the pixel. The rays half a pixel before and after the vertex along its tangent
meet the plane of the square it is read from in two places, on a measured
surface the plane at the height of the vertex's place. The two are projected
through the view's square into its image, and the direction from one to the other, made
a unit vector, is the tangent there. Each camera's own rays are used, so lens
distortion is accounted for. The driver's right is carried the same way. Where it
comes out on the left of the carried tangent the two flags are exchanged. That
happens only between two images of opposite handedness, such as a photograph and a
mirrored one: a camera held upside down turns the tangent and the right round
together, and an observation that sees the back of a patch is no view of it.

**What it is worth.** On two of the reconstructions in `test-data` and two
larger ones with measured surfaces, about 2,000 vertices were placed at random
in every image, 0.5 to 1.2 half-widths from the keypoint of a patch seen in at
least three images, with the keypoint on a flagged side. Each image was then
dropped in turn. The position each moved vertex reads in the result was compared
with the one it read before, in widths of the patch:

| Reconstruction | Flags | Read a position | Moved | Then read from another point | Median error | Largest error |
|---|---|---|---|---|---|---|
| `dino_dog_toy_ground_truth_v01` | one | 2040 | 2038 (99.9%) | 30 | 7e-7 | 0.0099 |
| | both | 2040 | 2024 (99.2%) | 127 | 7e-7 | 0.0099 |
| `seoul_bull_sculpture_ground_truth_v02` | one | 2005 | 1984 (99.0%) | 7 | 2e-7 | 0.0095 |
| | both | 2005 | 1959 (97.7%) | 32 | 2e-7 | 0.0098 |
| a tabletop, 62,376 observations | one | 1989 | 1858 (93.4%) | 158 | 6e-7 | 0.0099 |
| | both | 2006 | 1787 (89.1%) | 230 | 6e-7 | 0.0100 |
| a railing, 49,415 observations | one | 2060 | 1889 (91.7%) | 83 | 5e-7 | 0.0100 |
| | both | 2069 | 1857 (89.8%) | 143 | 5e-7 | 0.0100 |

The error is small because the pixel is worked out from the place, and a view that
reads another place is not taken. The largest errors, up to the hundredth of a
width allowed, are of vertices read from another point after the move, whose
median error is 0.005 to 0.006 widths; read from the same point, the largest with
one flag is 2e-5. Of the 278 read from another point with one flag, 179 also had a
view that reads the same point, at a larger viewing angle. The table shows that
the vertex stays on the reconstruction's own surface. It does not show that the
pixel is on the same mark of the object in the second photograph: that depends on
how well the patch, the poses and the keypoints fit, and no photograph is read.
One measure of that is how far the moved pixel is from the plain projection of the
position into the new image, which does not use the keypoint there: a median of
0.1 pixels on the two test reconstructions and 0.4 to 0.5 on the other two. The
vertices were also not drawn by a person on real edges, where fewer patches lie on
the flagged side, and no tangent was compared. The tests compare tangents, with a
line in space.

**Vertices with a patch on both sides.** These moved, beside those that would
have moved with the chosen side's flag alone:

| Reconstruction | Both sides had a patch | Moved | Of those, one side reads after | With one flag |
|---|---|---|---|---|
| `dino_dog_toy_ground_truth_v01` | 1182 | 1173 (99.2%) | 5 | 1181 (99.9%) |
| `seoul_bull_sculpture_ground_truth_v02` | 771 | 755 (97.9%) | 30 | 765 (99.2%) |
| the tabletop | 1288 | 1148 (89.1%) | 115 | 1211 (94.0%) |
| the railing | 1308 | 1179 (90.1%) | 113 | 1240 (94.8%) |

Of the vertices that one flag moves, 8, 12, 67 and 62, in the table's order, do
not move with both. In the view that the one flag takes, their position is read
from the other side at another place, which can be a surface far behind the edge.
Those stay refused, since the vertex would be put there. Another 0, 2, 4 and 1
move only with both flags: their position is then read from the other side, which
one flag leaves out. A vertex that one side reads after the move has lost the other
side's reading and the distance between the two in its new image.

About 1,430 of these vertices were also followed through a chain of drops, the
image each was in dropped again and again until it had nowhere to go. 47 of them were
at some time more than a hundredth of a width from where they began, and the
farthest was 0.04 widths away, in a chain of 44 drops. Of the 7,769 vertices of the
first table that moved with one flag, followed the same way, 45 were at some time
that far, and the farthest was 0.027 widths away.

**Cost of a call.** One pass over the reconstruction gathers the observations of
every image, whatever the number of vertices, and none is made where every
vertex's image is kept. Each vertex then costs its own reading and one per view
tried, in parallel. On a reconstruction of 368 images with 472,227 observations,
dropping the image with the most observations took 108 ms with no edges and 136
ms with 100 vertices to move, 11 ms of that the search and 9 ms the copy of the
reconstruction that the search reads (medians of 7 runs, 32 cores). On the
tabletop, whose surfaces are read for each vertex, the 100 took 0.07 s. So it
takes no `&Progress`.

### The photographs a person can choose from

SfM Explorer's *Switch image…* popup also moves an edge's vertex, to the photograph
a person picks. `edge_vertex_views`, in the same file, lists them:

```rust
pub fn edge_vertex_views(
    edited: &EditedReconstruction,
    vertex: &EdgeVertex,
    options: &MeasurementEndpointOptions,
) -> Result<Vec<EdgeVertexView>, EdgeVertexRefusal>;

pub struct EdgeVertexView {
    /// The observation that shows the place, as an endpoint's view.
    pub view: EndpointView,
    /// The vertex in the view's image, `None` where the edge has no direction there.
    pub moved: Option<EdgeVertex>,
}
```

It is `endpoint_views` (§ "The views of an endpoint") with three differences. The
candidates are those of the vertex's flagged sides: the one it reads first, then the
others on that side, then the other side's where both are flagged. Each view has the
vertex as it would be there, with the tangent and the flags `move_edge_vertices` gives
it. And `resolves_to` is the point the vertex would read there under those flags, so
a surface on the side that is not flagged does not count. Where the vertex has no
direction in an image it cannot be there, so that view's `moved` and `resolves_to`
are `None`.

Unlike `move_edge_vertices`, it passes over no view for reading another place: the
popup marks it, and the person decides. The refusal is `resolve_edge_vertex`'s, for
a vertex that is at no place.

### A direction in another image at the same pixel

A person can also put a vertex in another image before saying where in it the vertex
is. `edge_direction_in_image`, in the same file, gives the vertex its tangent there:

```rust
pub fn edge_direction_in_image(
    edited: &EditedReconstruction,
    vertex: &EdgeVertex,
    image: u32,
    options: &MeasurementEndpointOptions,
) -> Option<[f64; 2]>;
```

The edge's direction in space is the one from the first to the second of the two
places where the rays along the tangent meet the patch's plane, above. A line with
that direction through a given pixel of the new image runs the same way there
however far from the camera it is, so the answer does not depend on what that pixel
shows. It is the direction between the projections of two rays, one a small step
along the direction from the pixel's own ray and one a step against it, so lens
distortion is accounted for. At the pixel where the image shows the vertex's place
it is the tangent `move_edge_vertices` gives. There is no answer for a vertex with
no position, an image with no pose, or an edge within about half a degree of the
pixel's ray, whose direction in the image a small error would turn by a large angle.

## Moving a distance's endpoint to another image

A command that drops images moves each endpoint of a distance in one of them to a
kept image that sees the same place. `move_measurement_endpoints`, beside
`move_edge_vertices` in
[`measurement_endpoint/moved_vertex.rs`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/moved_vertex.rs),
finds that image:

```rust
/// Entry `i` is `endpoints[i]`, an image and a pixel in it, as it was where its
/// image is kept, the moved endpoint where another image was found, `None` where
/// there is none.
pub fn move_measurement_endpoints(
    edited: &EditedReconstruction,
    endpoints: &[(u32, [f64; 2])],
    kept: &[bool],              // by image index
    options: &MeasurementEndpointOptions,
) -> Vec<Option<(u32, [f64; 2])>>;
```

`SfmrReconstruction::subset_by_image_indices` calls it for the stored distances
([stored-annotations.md](stored-annotations.md#what-each-operation-does-to-the-edges))
and `Bench::delete_image` for the distances on the bench
([../bench/editable-measurement.md](../bench/editable-measurement.md#when-an-image-is-deleted)).
What becomes of a distance whose endpoint has no other image is theirs to say.

**The search is the one an edge's vertex has** (§ "Moving an edge's vertex to
another image"), in the same code: the views of the point the endpoint is read
from, in kept images, where the moved pixel is at the same place to within a
hundredth of a patch's width, whichever point it is then read from, the smallest
viewing angle first and of equal angles the lower image index. An endpoint has no
tangent and no flags, so there is no side to test and nothing else to carry. The
pixel is rounded to the `float32` the file stores before it is read, so what is
tested is what is stored.

**An endpoint that is read without extension stays so where it can.** Alignment by
points and the artificial measurements read a distance with
`max_past_border_patch_widths` at zero, which refuses a pixel no square holds. The
rule extends a patch only to such a pixel, and a view's pixel is where its own
square holds the same texel, so a moved endpoint is held there too, but at the very
border of a square, where rounding the pixel can put it outside. Of the views of
an endpoint that a square holds, one where a square still holds it is therefore
taken before any where none does, whatever the angles. Where every view is of the
second kind the smallest angle is taken: the endpoint is still read at the default
limit, and the distance would be lost otherwise.

**What it is worth.** On the same four reconstructions as for the vertices, about
2,000 endpoints were placed at random, spread over all the images, evenly over a square 1.2 times
as wide as the patch of a point seen in at least three images, and each was moved with
its image alone dropped:

| Reconstruction | Read a position | Moved | Then read from another point | Median error | Largest error |
|---|---|---|---|---|---|
| `dino_dog_toy_ground_truth_v01` | 2040 | 2031 (99.6%) | 96 | 7e-7 | 0.0100 |
| `seoul_bull_sculpture_ground_truth_v02` | 2002 | 1953 (97.6%) | 27 | 2e-7 | 0.0098 |
| the tabletop | 1995 | 1798 (90.1%) | 219 | 6e-7 | 0.0100 |
| the railing | 2073 | 1887 (91.0%) | 157 | 5e-7 | 0.0100 |

The error is the change of place in widths of the patch. Then 1,000 distances were
made, each between two of those endpoints in different images, and the image of the
first was dropped, or the images of both at once. The change is that of the distance
between the two places in the reconstruction, as a fraction of it:

| Reconstruction | Dropped | Distances kept | Median change | 99th percentile | Largest |
|---|---|---|---|---|---|
| `dino_dog_toy_ground_truth_v01` | one image | 99.7% | 2e-8 | 0.04% | 0.55% |
| | both | 99.3% | 3e-8 | 0.05% | 0.55% |
| `seoul_bull_sculpture_ground_truth_v02` | one image | 98.0% | 5e-9 | 0.004% | 0.29% |
| | both | 95.0% | 1e-8 | 0.07% | 0.29% |
| the tabletop | one image | 90.5% | 3e-8 | 0.04% | 0.08% |
| | both | 80.9% | 5e-8 | 0.07% | 0.77% |
| the railing | one image | 90.9% | 1e-8 | 0.05% | 0.26% |
| | both | 82.2% | 2e-8 | 0.06% | 0.55% |

The change of place is at most a hundredth of a patch's width, so the change is large
only for a distance that is short beside the patches of its ends. A scale set from a
kept distance therefore hardly depends on the drop. The figures do not show that the
new pixel is on the same mark of the object: no photograph was read, and that depends
on how well the patches, poses and keypoints fit, as for a vertex. The endpoints were
placed at random on patches with three images or more, and a person places one on a
mark, where there may be no such patch, so the share of real distances that is kept can
be smaller. Nor do they measure a series of drops one after another, where the changes
can add up. Of the 6,779 moved endpoints that a square held before, all were still
held by one after. The case at the border is too rare for such a sample, and a test
makes it.

**Cost of a call** is that of the vertices' search. On the reconstruction of 368 images
with 472,227 observations, dropping the image with the most observations took 94 ms
with no annotations and 120 ms with 100 distances whose endpoints were all in it, 15
ms of that the search and 8 ms the copy. On the tabletop, whose surfaces are read for
each endpoint, it took 30 ms and 96 ms (medians of 7 runs, 32 cores).

## Python bindings

`SfmrReconstruction.resolve_measurement_endpoint(image, xy, **options)`,
`SfmrReconstruction.resolve_distance_measurements(**options)`,
`SfmrReconstruction.measurement_endpoint_views(image, xy, **options)`,
`SfmrReconstruction.resolve_edge_vertex(image, xy, tangent, *, surface_left,
surface_right, **options)` and
`SfmrReconstruction.resolve_edge_annotations(**options)`, in
[`reconstruction/measurement_endpoint.rs`](../../../crates/sfmtool-py/src/reconstruction/measurement_endpoint.rs).
The options are keywords named as the fields above, with the reference-view
fields flat (`angle_weight`, `capped_radius_factor`, `unread_radius`,
`agreement_band`, `agreement_scale`). A resolution is a dict of `chosen` and
`candidates`, each candidate a dict of its fields, with `position` and
`direction` (one of them `None`), `standing` as `"alone"`, `"ranked"`,
`"nearest"` or `"excluded"`, `extrapolated_from` as `"patch_plane"`,
`"measured_surface"` or `None`, with `extrapolated_from_texel`, `exclusion` and
`cost`. A
`max_past_border_patch_widths` that is negative or not finite raises
`ValueError` from all of them. The single endpoint raises `ValueError`
with the refusal's sentence; the batch gives each measurement's `endpoints`
(`None` where refused), `refusals` (the sentence, `None` where resolved) and
`scene_distance`. The views are a list of dicts of `EndpointView`'s fields,
`pixel` and `patch_coords` as pairs, with `resolves_elsewhere` beside
`resolves_to`; a refusal raises `ValueError` with its sentence. A vertex's
resolution is a dict of `chosen_side` (`"left"` or `"right"`), `chosen` (a
candidate), `left` and `right` (each a resolution, `None` where the side is not
flagged or has no position), `refusals` (the sentences of `left` and `right`) and
`distance_between_sides`; the edges are a list of dicts of `vertices` and
`refusals`, as the distances are. Each call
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
- A flat surface with every texel included gives the flat square's answers past
  every side and corner, to within rounding, on a patch facing the camera and on
  oblique ones of several tilts, turns and unequal sides, on which the texel
  nearest in the photograph is often not the one nearest on the patch
  ([`measurement_endpoint/tests/continued.rs`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/tests/continued.rs)).
- Past the square's side and over a hole, a surface with relief is continued at the
  nearest texel's height with its distance from the surface's edge, up to the
  limit; an unseen texel is passed over for the next one, and a ray that meets an
  unseen texel names no nearest patch.
- A flat square and a measured surface compete by one distance, either winning.
- The views of a continued place are at the same place, and none is offered in an
  image that does not see the texel.
- Over a grid of pixels on rough, holed, oblique and flat patches, a pixel something
  holds resolves as with a limit of `0`, and the answer within the limit is the one
  found with every observation in reach.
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
- A vertex on a cliff, a near patch ending just short of its pixel and a far one
  holding it: each single flag reads its own side, the near one extrapolated; both
  flags read both, take the one that holds the pixel, or the nearer where both do,
  and give the distance between them; with one side empty the other's is the
  position
  ([`measurement_endpoint/tests/edge_vertex.rs`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/tests/edge_vertex.rs)).
- A flagged side with nothing in reach is refused in a sentence naming the side
  and the patch that answers without the flags. A keypoint exactly on the line is
  on neither side.
- A reversed vertex, its tangent negated and its flags exchanged, reads the same
  place. A side is read from the point's projection where there is no keypoint, and
  across a panorama's seam; a side at infinity has a direction and no distance.
- A tangent that is no direction, no flag, and a pixel or setting the rule itself
  refuses are refused as such, and the stored edges read as their vertices do one
  by one.
- A vertex moved to another image is where a line in space projects there, with
  the line's direction and its flags, for one flag and both, for a camera rolled
  upside down, a mirrored one, whose flags are exchanged, and one with lens
  distortion; the view with the smallest angle is taken; with one flag another
  point, and with both the other side, is read within a hundredth of a width and no
  farther; with one flag a patch across the line is not read in the new image; with
  both a view where both sides read is taken before one where one does; a
  vertex with no other view, no position or no patch frames is dropped; an edge
  across several dropped images keeps what moves and goes whole with one vertex
  left; places past a border, on a measured surface and at infinity move too
  ([`measurement_endpoint/tests/moved_vertex.rs`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/tests/moved_vertex.rs)).
- One endpoint of a distance or both move to where the place projects in the new
  image, with the length, unit, label and order of the distances kept; a distance
  with an end that no kept image sees, or that reads no position, is dropped, and one
  with an endpoint not placed is not; with several images dropped the endpoint goes to
  a kept one; another point is read within a hundredth of a width and no farther; and
  an endpoint a square holds goes to a view where one holds it before a nearer one
  where rounding puts it outside
  ([`measurement_endpoint/tests/moved_endpoint.rs`](../../../crates/sfmtool-core/src/reconstruction/measurement_endpoint/tests/moved_endpoint.rs)).

[`tests/rust_bindings/reconstruction/test_measurement_endpoint_rust_bindings.py`](../../../tests/rust_bindings/reconstruction/test_measurement_endpoint_rust_bindings.py)
checks the bindings on the seoul_bull ground truth, the views of an
observation's keypoint landing on the other keypoints of its track, and an
extrapolated pixel's place on the patch's plane with its own distance as the
limit and with a smaller one, and the same places from flat measured surfaces,
and an edge's vertex beside a keypoint read from the keypoint's side, given alone
and as a stored edge.
