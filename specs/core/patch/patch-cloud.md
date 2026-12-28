# Patch Cloud and Patch-Projected Warp Maps

Every image that observes a reconstructed 3D point sees the same little planar
piece of surface, foreshortened, distorted and sampled differently in each view.
A patch cloud carries that piece of surface explicitly — an oriented surface
element in world space, one per point — and a warp map renders it from any
camera onto a fixed square grid in the patch's own frame. A track's observations
then become geometrically consistent views of one world patch rather than
independently normalized crops.

## Motivation

Given a reconstructed 3D point with a surface normal, every image that observes
it sees the same little planar surface patch — foreshortened, distorted, and
sampled differently per view. To compare or visualize those observations we want,
for each observing camera, the **canonical patch image**: a fixed `R×R` grid
aligned to the patch's own frame, filled by sampling that camera's source image.

Today `patch_crossval.py` builds this per-image from the keypoint's 2D affine
shape. That has three limitations the 3D formulation removes:

1. **Consistency.** Two views of the same point are normalized independently (each
   from its own affine shape), so the patches are only approximately aligned. A
   single 3D patch projected into both cameras aligns them by construction.
2. **Geometry.** The affine shape is a local linearization; the true mapping for a
   planar patch is the full perspective projection (a homography for a pinhole
   camera, and the distorted/fisheye projection in general). `ray_to_pixel`
   already models every camera model, so projecting the patch is exact.
3. **Reuse.** The patch lives in world space, independent of any one image, so the
   same patch cloud drives cross-validation, track visualization, multi-view
   patch extraction, and (later) photometric refinement.

## Coordinate conventions

- World, camera, and pixel conventions follow the canonical `.sfmr`
  convention (see the "Coordinate System Conventions" section of
  [`sfmr-file-format.md`](../../formats/sfmr-file-format.md)): pixel centers at
  `(col + 0.5, row + 0.5)` (see `image-warping.md`), right-handed Z-up
  world, camera looks down **−Z** with **+X right, +Y up**, extrinsics are
  **camera-from-world** (matching `SfmrReconstruction.quaternions_wxyz` /
  `translations`, constructible via `RigidTransform::from_wxyz_translation`).
- A patch has a local 2D frame `(s, t) ∈ [-1, 1]²`. The `R×R` patch grid samples
  it at pixel centers: grid pixel `(col, row)` maps to
  `s = 2·(col + 0.5)/R − 1`, `t = 2·(row + 0.5)/R − 1`.

## `OrientedPatch`

A planar surface element (surfel) in world space. It and everything else in this
section live in [cloud.rs](../../../crates/sfmtool-core/src/patch/cloud.rs) —
`PatchCloud` with its `from_reconstruction` / `from_tracks` constructors, the
`PatchNormal` and `PatchExtent` policies, and the free `mean_viewing_normal` /
`pca_plane_normal` helpers the policies are built from — except
`WarpMap::from_patch`, which sits with the rest of the warp-map constructors in
[warp_map.rs](../../../crates/sfmtool-core/src/camera/warp_map.rs).
`OrientedPatch`, `PatchCloud` and `WarpMap.from_patch` are all exposed to Python,
as `sfmtool.patches.{OrientedPatch, PatchCloud}` and
`sfmtool.flow.WarpMap.from_patch`
([patches/](../../../crates/sfmtool-py/src/patches/),
[flow/warp.rs](../../../crates/sfmtool-py/src/flow/warp.rs)). The rendering
machinery underneath — `WarpMap`, `remap_bilinear`, `remap_aniso`,
`ImageU8Pyramid` — is [image-warping.md](../camera/image-warping.md)'s, and the
projection itself is the `CameraIntrinsics` ray API.

```rust
/// An oriented planar patch (surfel) in world space.
///
/// The patch plane is spanned by two orthonormal in-plane axes; `u_axis` and
/// `v_axis` define both the plane and its in-plane rotation. The frame is
/// right-handed with outward normal `u_axis × v_axis`. `half_extent` is the
/// world-space half-size along each axis, so the patch covers the world points
/// `center + s·half_extent[0]·u_axis + t·half_extent[1]·v_axis` for
/// `(s, t) ∈ [-1, 1]²`.
///
/// The frame is right-handed (`u × v` is the geometric outward normal), but the
/// image raster increases its row index downward, so a `(col, row)` render (see
/// `WarpMap::from_patch`) steps `col` along `+u_axis` and `row` along `−v_axis`.
/// That reversal is what renders the front face un-mirrored — the same chirality
/// the camera sees; stepping `row` along `+v_axis` would render the back face
/// (a mirror image). So `v_axis` points "up" in the patch plane while the raster
/// counts pixel rows downward from it, and the normal is unaffected.
///
/// `w` is the homogeneous weight of the anchor: `1.0` for a finite point
/// (`center` is a Euclidean position) and `0.0` for a point at infinity
/// (`center` is a direction `d`, the patch is tangent to the unit sphere around
/// `d`, and the corners are themselves directions). Rendering and visibility
/// branch on it.
pub struct OrientedPatch {
    pub center: Point3<f64>,
    pub u_axis: Vector3<f64>,     // unit, in-plane
    pub v_axis: Vector3<f64>,     // unit, in-plane, ⟂ u_axis
    pub half_extent: [f64; 2],    // scene units (or angular at infinity), along (u, v)
    pub w: f64,                   // 1.0 finite, 0.0 at infinity
}

impl OrientedPatch {
    /// Outward normal (`u_axis × v_axis`).
    pub fn normal(&self) -> Vector3<f64>;

    /// World point for a normalized patch coordinate `(s, t) ∈ [-1, 1]²`
    /// (Euclidean; meaningful for a finite patch only).
    pub fn to_world(&self, s: f64, t: f64) -> Point3<f64>;

    /// The patch corner for `(s, t)` as a homogeneous world point `(xyz, w)`:
    /// `(center + s·u + t·v, w)`. Finite (`w = 1`) gives a Euclidean point; at
    /// infinity (`w = 0`) `center` is a direction and the corner is again a
    /// direction. This is what rendering projects (see `WarpMap::from_patch`).
    pub fn corner_homogeneous(&self, s: f64, t: f64) -> (Vector3<f64>, f64);

    /// The square boundary, walked once counter-clockwise in `(s, t)` from the
    /// `(-1, -1)` corner, with `samples_per_edge` points per edge (clamped to at
    /// least 1, which gives the four corners). The points are homogeneous with
    /// the patch's own `w`, exactly as `corner_homogeneous` returns them, and
    /// each edge contributes its start corner and the samples after it but not
    /// the corner it ends on, so the result is a closed polyline of
    /// `4 · samples_per_edge` points that a caller joins back to its first.
    /// Sampling the edges rather than drawing the corners is what makes a
    /// projected outline true: the square is planar in the world, and the
    /// projection of a straight edge is a curve under any model with distortion
    /// in it. The viewer's bench layer draws with it
    /// (`specs/gui/multi-panel-image-browser.md` § "The bench layer").
    pub fn boundary(&self, samples_per_edge: usize) -> Vec<Point3<f64>>;

    /// Build a **finite** patch (`w = 1`) from a center, a normal, and an
    /// `up_hint` used to pin the in-plane rotation: `v_axis` (the "up" axis) is
    /// `up_hint` projected onto the plane (Gram-Schmidt) and normalized, and
    /// `u_axis = v_axis × normal` is the in-plane "right" axis (so `u × v` is the
    /// outward normal and the render is upright — `up_hint` maps to the top of
    /// the patch, see the raster convention above). `half_extent` may be a scalar
    /// (square) or per-axis.
    pub fn from_center_normal(
        center: Point3<f64>,
        normal: Vector3<f64>,
        up_hint: Vector3<f64>,
        half_extent: [f64; 2],
    ) -> Self;

    /// Build the tangent-sphere frame for a **point at infinity** (`w = 0`) with
    /// direction `d`: outward normal `normalize(-d)`, `u, v ⊥ d`, in-plane
    /// rotation pinned by `up_hint`. `center` stores `d`.
    pub fn from_infinity_direction(
        direction: Point3<f64>,
        up_hint: Vector3<f64>,
        half_extent: [f64; 2],
    ) -> Self;

    /// Build a **finite** patch (`w = 1`) from one observation: the keypoint's
    /// ray at `depth` (a range along the unit bearing, not a camera-frame `z`),
    /// framed fronto-parallel, with the in-plane axes and half-extents the
    /// keypoint's 2x2 `affine_shape` unprojects to on that plane. Column 0 of
    /// the shape becomes `u`, column 1 becomes `v`; a shape of positive
    /// determinant (a `.sift`-style scaled rotation) has its second column
    /// negated so the patch faces the camera. `None` when the depth is not a
    /// positive finite distance, the model has no ray for the keypoint or a tip
    /// pixel, a tip's ray grazes or leaves the plane, or the frame comes out
    /// degenerate.
    pub fn from_affine_shape_at_depth(
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        keypoint: [f64; 2],
        affine_shape: [[f64; 2]; 2],
        depth: f64,
    ) -> Option<OrientedPatch>;

    /// Whether `cam_from_world` looks at the front face. A point at infinity is
    /// always front-facing (its normal `normalize(-d)` faces every observer;
    /// cheirality is enforced by the projection).
    pub fn is_front_facing(&self, cam_from_world: &RigidTransform) -> bool;

    /// This patch moved so that its centre lies on `keypoint`'s ray and
    /// projects exactly onto `keypoint` in the given view. A finite patch's
    /// centre `c` moves within the plane through `c` that faces the camera
    /// centre `C`, to `q = C + r·((c − C)·v)/(r·v)` with `v = (c − C)/|c − C|`
    /// and `r` the keypoint's ray; at infinity it moves on the tangent sphere
    /// to the re-normalized direction `normalize(d + a·û + b·v̂)`, which keeps
    /// `center` the unit direction rendering reads it as. `w`, both axes and
    /// both half-extents are preserved. `None` when `r·v <= 0` (the ray is at
    /// or past a right angle to the line of sight), or the ray points away from
    /// a direction patch.
    pub fn anchored_at_keypoint(
        &self,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        keypoint: [f64; 2],
    ) -> Option<OrientedPatch>;

    /// The move `anchored_at_keypoint` makes, `q − c`, in scene units.
    pub fn keypoint_slide_offset(
        &self,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        keypoint: [f64; 2],
    ) -> Option<Vector3<f64>>;

    /// Where `pixel`'s ray meets this patch's own plane, less the centre: how
    /// a pointer is read against a square. `None` when the ray is parallel to
    /// the plane or meets it behind the camera.
    pub fn keypoint_plane_offset(
        &self,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        pixel: [f64; 2],
    ) -> Option<Vector3<f64>>;

    /// The centre of the square the view sees once this patch's centre has
    /// moved by `displacement`, carrying the slide `keypoint` names: the
    /// slide's move kept with the patch, less its part along the new line of
    /// sight, so the moved patch slid onto the carried point's projection is
    /// centred on it exactly. What a patch step carries each sighting by.
    pub fn carried_slide_center(
        &self,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        keypoint: [f64; 2],
        displacement: Vector3<f64>,
    ) -> Option<Point3<f64>>;

    /// The patch as the view sees it: `anchored_at_keypoint` where that gives
    /// a patch, and the patch itself where there is no keypoint or
    /// `anchored_at_keypoint` refuses. The square a view's tile is cut through
    /// and the outline the Explorer draws over the photograph.
    pub fn seen_at_keypoint(
        &self,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        keypoint: Option<[f64; 2]>,
    ) -> OrientedPatch;
}
```

The `up_hint` resolves the one remaining degree of freedom (rotation about the
normal). For visualization a stable, view-independent choice (e.g. world up, or
the first observing camera's up axis) keeps a track's patches mutually aligned.

`anchored_at_keypoint` is stated in scene units, with no grid resolution in the
signature, because the callers that need it are otherwise unrelated: keypoint
localization renders each view's search through the frame it returns
(`seed_frame`) and states its offsets from that frame's centre, while the
Explorer's per-observation patch tiles ([track-view.md](../../gui/track-view.md))
warp straight through the returned frame so a track's tiles show the pixels that
were aligned rather than the point's geometric projection. Both use one slide,
so a seed and a rendered tile cannot disagree about where a keypoint puts the
patch:

```rust
// Render an observation's tile through the frame that view sees the patch in,
// falling back to the stored geometry when the ray cannot meet the patch.
let seen = patch.seen_at_keypoint(camera, &cam_from_world, Some([1024.3, 512.7]));
let map = WarpMap::from_patch(&seen, camera, &cam_from_world, 64);
```

A keypoint marks where its photograph sees the patch's centre, so the anchored
frame is the patch slid until its centre sits on the keypoint's ray: the square
that photograph sees. The slide crosses the line of sight from the camera to the
centre, so the centre keeps its depth along that line and moves as little as the
gap asks, whatever the patch's obliquity; the slid square is a parallel copy of
the patch, off its plane wherever the move has a part along the normal. Because
the move is stated against the line of sight and not against the plane, it does
not depend on the normal: turning the patch about its centre leaves every slid
centre where it was.
`seen_at_keypoint` is that square with the fallback. A view's tile render
(`render_view_tile`, which the bench's evaluation scores) and the Explorer's
outline both read it, and every other render that anchors on a keypoint makes
the same fallback, so the tile and the outline drawn over the photograph are one
square.
The bench's hand edits ([editable-track.md](../bench/editable-track.md) §
"Placing, sizing and turning by hand") read the same square through
`anchored_at_keypoint` itself, and refuse rather than fall back: a pointer read
against the patch as it stands would not be read against the square the
photograph shows.

One rule decides where there is a slid square: the keypoint's ray points less
than a right angle from the line of sight to the centre (`r·v > 0`), under every
lens model (for a direction patch, the ray points toward `d`). Seeing past that
angle takes a field of view wider than a right angle, as a fisheye or an
equirectangular lens has, or a centre behind the camera, and a ray there never
meets the facing plane in front of the camera. A ray that meets the
patch's own plane behind the camera, as happens when a keypoint is read against
a patch that has been turned nearly edge on since it was measured, is slid like
any other. So where the hand edits refuse a sighting, its tile and its outline
are the unslid patch, and where they accept one, the tile, the outline and the
reading are the same slid patch. A pointer is then read against that square's
own plane, parallel to the patch's, through `keypoint_plane_offset`, which
refuses a pointer whose ray meets the square's plane behind the camera.

The slide being off the patch's plane has one cost to the kernels that search
for a keypoint (keypoint localization, sub-pixel refinement): each renders a
view once, wider than the patch, through the frame slid onto its starting
keypoint, and reads every shift it tries as a sub-window of that render, which
is the frame moved within its own plane. The patch slid onto the shifted
keypoint sits on the same ray at the depth of the plane facing the camera, so a
sub-window at a shift of `d` departs from it by about `|d|·sin θ / depth` of
the depth (`θ` the viewing angle). The departure grows with the shift, and
somewhat with the keypoint's gap; its measured size is in
[patch-keypoint-localization.md](patch-keypoint-localization.md) and
[keypoint-subpixel-refinement.md](keypoint-subpixel-refinement.md), up to
0.28 px at the tile's corners at the 95th percentile for shifts from 1 to 3
grid px and 0.76 px from 3 to 10. So the
localizer renders a view again through the patch slid onto the keypoint its
search found when the shift is over 1 grid px, and searches again within 2 grid
px of it; the sub-pixel refiner does the same past half a grid px of offset,
solving again from the new render within what is left of its offset bound.
A shift or offset under those bounds leaves a departure of a few hundredths of
a pixel.

`from_affine_shape_at_depth` is the one place the correspondence between a
keypoint's local **affine shape** and a patch frame is stated in the
frame-building direction. The other direction is the `.sfmr` format's
([sfmr-file-format.md](../../formats/sfmr-file-format.md), "Deriving keypoint
shape, scale, and orientation"): project the anchor and the two half-axis tips,
and the pixel differences are the shape's columns. So this one back-projects the
two tip pixels `keypoint + column` onto the plane and takes the world differences
as the half-axes, and a shape carried through the two comes back unchanged,
distortion included, because both sides go through the camera model rather than a
focal-length approximation. Two things the round trip does not say. The frame is
fronto-parallel, which is all one observation can state about a surface's tilt, so
the normal is a starting point for refinement rather than a measurement. And a
patch frame's `v` points *up* in the image while pixel rows count *down*, so a
front-facing patch projects to a shape of negative determinant: a `.sift` shape
has the opposite chirality, hence the negated column, and such an input comes back
with that column's sign flipped and nothing else changed.

```rust
// The surfel a triangulated cluster member implies: its own pixel, its own
// shape, at the depth the triangulation put it.
let patch = OrientedPatch::from_affine_shape_at_depth(
    camera, &cam_from_world, [142.0, 197.5], [[7.1, -0.4], [0.4, -7.1]], 5.25);
```

The half-extent it yields is the exact unprojection of the shape, which agrees
with `PatchExtent::FeatureSize`'s `sigma / sigma_min(J)` sizing on axis and
departs from it off axis, where the sizing rule linearizes and this does not.

## `PatchCloud`

A collection of oriented patches, stored struct-of-arrays to mirror the point
cloud representation and to batch well.

```rust
pub struct PatchCloud {
    pub patches: Vec<OrientedPatch>,
    /// Source reconstruction 3D-point index for each patch (parallel to
    /// `patches`).
    pub point_indexes: Vec<u32>,
}

impl PatchCloud {
    pub fn len(&self) -> usize;
    pub fn patch(&self, i: usize) -> &OrientedPatch;

    /// One patch per finite 3D point: center = position, in-plane up from the
    /// first observing camera, normal and half-size per the given policies.
    /// Errors with `PatchCloudError::MissingFeatureScale` under
    /// `PatchExtent::FeatureSize` when no observation of a point yields a usable
    /// size. The error counts the point's observations by cause:
    /// `missing_sift_file` (no `.sift` file exists at the path resolved from the
    /// workspace's `feature_prefix_dir` and the image name; the first such path
    /// is `missing_sift_example`), `unreadable_scale` (the file exists but the
    /// keypoint's scale cannot be read from it or it is not the one the
    /// reconstruction was built from, the observation has no feature
    /// index, or a `from_tracks` scale is NaN), and `coincident_with_camera`
    /// (finite points only: the point sits on the camera centre, so the
    /// distance-scaled world size vanishes at `‖p_cam‖ ≈ 0`, which happens when
    /// the frames' poses collapsed onto the point). When every observation's
    /// file is missing, the message says the `.sift` files were not found,
    /// names the example path, and points at the image-name/feature-layout
    /// match; it mentions collapsed poses only when `coincident_with_camera` is
    /// nonzero. No silent size fallback.
    ///
    /// When `exclude_points_at_infinity` is `false` (the binding default — every
    /// patch operation handles infinity patches), each point at infinity also gets
    /// a tangent-sphere frame (`w = 0`) around its direction `d` — outward normal
    /// `normalize(-d)`, `u, v ⊥ d`, with an angular half-size from the
    /// range-free form of `extent` (`FeatureSize`/`PixelRadius`: `pixels /
    /// (R·σ_min)` per view, reduced across views; `Fixed`/`RelativeToSpacing`:
    /// their scalar as the tangent magnitude). Pass `true` to emit finite points only —
    /// needed by an operation that scatters per-point results back and must leave
    /// infinity points untouched, or that
    /// wants the historical finite-only behavior (e.g. the strips viz).
    ///
    /// `progress` is where the build names its passes, moves the bar and hears
    /// that it should stop; see "What a build reports" below. A caller with
    /// nothing to report passes `&Progress::none()`.
    pub fn from_reconstruction(
        recon: &SfmrReconstruction,
        normal: PatchNormal,
        extent: PatchExtent,
        exclude_points_at_infinity: bool,
        progress: &Progress<'_>,
    ) -> Result<Self, PatchCloudError>;
}

/// How to choose each patch's surface normal.
pub enum PatchNormal {
    /// Use the reconstruction's stored estimated normal (whatever is in the
    /// `.sfmr`, not necessarily the mean viewing direction); falls back to the
    /// mean viewing direction if zero/degenerate. On the COLMAP-solved
    /// reconstructions measured here the stored normals happened to coincide
    /// with the mean viewing direction (`|cos| = 1.0` at every point) — an
    /// observation about that solver, not a property of `Stored`.
    Stored,
    /// Normalized mean of the unit directions from the point to each observing
    /// camera centre.
    MeanViewing,
    /// Local plane fit (PCA) over the `k_neighbors` nearest 3D points, oriented
    /// toward the mean viewing direction.
    Geometric { k_neighbors: usize },
}

/// How to choose each patch's world-space half-size.
pub enum PatchExtent {
    /// Same world half-size for every patch.
    Fixed(f64),
    /// `factor` × the median nearest-neighbor spacing (denser regions -> smaller
    /// patches).
    RelativeToSpacing(f64),
    /// Back-project `radius_px` pixels to a world half-size in each observing
    /// view, reduced across views by `across`. `Min` keeps the patch within the
    /// pixel budget in every view (sized to it in the view where the point
    /// appears largest); `Max`/`Median`/`Mean` trade that off. The per-view size
    /// is `radius_px / σ_min` — see "Back-projecting a pixel radius" below.
    PixelRadius { radius_px: f64, across: ViewReduce },
    /// `factor` × the projected world feature size — each observation's keypoint
    /// scale `sigma_i` back-projected to world through that view's own camera
    /// (`sigma_i / σ_min`; see "Back-projecting a pixel radius"), reduced across
    /// views by `across` (`Median` recommended; the scales are consistent across
    /// a track's views). This is `PixelRadius`'s rule with a per-observation
    /// pixel budget instead of one global radius, so both view-dependent
    /// policies state the same thing and neither branches on projection family:
    /// it reduces to `sigma_i·|z_i|/f_i` for a pinhole and `sigma_i·R_i/f_i`
    /// under the equidistant map, and picks up local distortion magnification
    /// for every other model. Reads the workspace `.sift` files, and none that
    /// is not the one the reconstruction was built from. A point with no
    /// readable scale in any view (its `.sift` files not found, or found but
    /// without a readable scale), or a finite point coincident with every
    /// observing camera centre, where the distance-scaled size vanishes, is an
    /// error (`PatchCloudError::MissingFeatureScale`); there is no silent size
    /// fallback.
    FeatureSize { factor: f64, across: ViewReduce },
}

// PatchExtent::default() == FeatureSize { factor: 7.5, across: Median }, the
// embedded-patch size every sift_files -> embedded_patches conversion uses by
// default. `factor` is a HALF-extent multiplier, so the full patch edge is 15x
// the projected feature size; the CLI's `extent_value` states that full size and
// halves it before the call. The `PatchCloud.from_reconstruction` and
// `from_tracks` bindings, which build a working cloud rather than an embedded
// one, default `extent` to "feature_size" and `extent_value` to 2.5 (a full
// edge of 5 feature sizes).

/// How to reduce a per-view quantity across a point's observing views.
pub enum ViewReduce { Min, Max, Median, Mean }
```

`SfmrReconstruction` exposes `positions`, `normals`, cameras and poses, so
`from_reconstruction` is the bridge from a solved model to a patch cloud.

### What a build reports

A build over a million points is minutes of a viewer's wait, so it takes a
`Progress` ([operation-progress.md](../../gui/operation-progress.md)) and names
each pass it makes as a phase. A pass that the chosen policies do not ask for
opens no phase and takes no share of the bar, so the bar never waits on a stage
that is not there:

| Phase | When it runs | What it covers | What it notes |
|---|---|---|---|
| `read feature scales` | `FeatureSize` only, and only from `from_reconstruction` | the `.sift` walk, one file per image, and the per-observation scale lookup that follows it | the image count, plus one `Count` per image |
| `patch spatial index` | `Geometric` normals or `RelativeToSpacing` extent | the `PointCloud` build, the nearest-neighbour spacing and the k-nearest-neighbour lists | |
| `patch sizes` | `FeatureSize` only | the per-finite-point world half-size, reduced across the observing views | the finite point count |
| `finite patch frames` | always | one surfel frame per finite point | the finite point count |
| `infinity patch frames` | any point at infinity, with `exclude_points_at_infinity = false` | one tangent-sphere frame per point at infinity | the infinity point count |

The shares follow what each pass costs when it runs. The `.sift` walk dominates
wherever it happens at all: on a 4054-image, 1.07M-point, 16.3M-observation
capture it is 3.4 s of a 4.5 s build, against 0.77 s of sizing and 0.18 s of
framing. It reads each file's keypoint columns and leaves the descriptors
compressed, which is what keeps one file's read to a fraction of the bytes it
holds. The spatial index is a k-nearest-neighbour pass over every finite point
and is weighted above the sizing and the framing.

**A pass reports on a boundary rather than per point.** The unit of progress is
one point, of which a large capture has a million and more, and a report apiece
would be a million events through the caller's sink; so each pass divides itself
into two hundred boundaries and reports its fraction at those, ending with its
own range full. The `.sift` walk is the exception and counts per image, because
an image is already a coarse enough unit and the count is worth reading in
words.

**Cancellation is polled at those same boundaries**, and between the images of
the walk, where one file's read is one call. A build that is asked to stop
returns `PatchCloudError::Cancelled` with nothing built; `to_embedded_patches`
turns that into `ReconstructionError::Cancelled` rather than into a refusal, and
every other failure into `Unsupported`.

`from_tracks` takes the same parameter and opens the same phases bar
`read feature scales`, which has no files to walk. `&Progress::none()` reports
nothing and never stops. Both PyO3 bindings take `progress=None`, a
`sfmtool.progress.Progress` that receives these phases and whose cancellation
stops the build with `InterruptedError`; Ctrl+C stops it at the next of its
reports ([python-bindings.md § "Signal handlers during a run"](../../python-bindings.md#signal-handlers-during-a-run)).

### Back-projecting a pixel radius

The two view-dependent extent policies — `PatchExtent::PixelRadius` and
`PatchExtent::FeatureSize` — are **one rule at two pixel budgets**: `PixelRadius`
applies the caller's single `radius_px` in every view, `FeatureSize` applies each
observation's own keypoint scale `σ_i`. Everything below therefore describes both;
nothing in either branches on projection family.

`PatchExtent::PixelRadius` sizes a patch in a view through that view's camera
Jacobian. Let `J = ∂(u, v)/∂p_cam` be the 2×3 pixel Jacobian at the point in
camera space and `σ_min` its smaller singular value — the local pixel scale, in
pixels per scene unit. The per-view world half-size is

```text
half = radius_px / σ_min
```

Every camera model projects by direction alone, so `J·p_cam = 0`: the null space
of `J` is the viewing ray, and its two singular values are the
pixels-per-scene-unit along the two tangent directions at the point (both
`∝ 1/‖p_cam‖`). `σ_min` is the smaller of them, so a tangent offset `δ` moves the
projection by at least `σ_min·‖δ‖` pixels whichever way it points, and
`radius_px / σ_min` is the world size that meets the pixel budget however the
surface is oriented.

`CameraIntrinsics::min_pixel_scale(p_cam)` computes `σ_min` — from the analytic
`ray_to_pixel_with_jacobian` where the model has one, and from a central
difference of `ray_to_pixel` otherwise — and
`CameraIntrinsics::pixel_radius_to_world(p_cam, radius_px)` applies the rule.
Two projections have an exact closed form for `σ_min` and use it directly; both are
algebraic identities of the rule at every `θ`, writing `R = ‖p_cam‖` for the ray
range and `θ` for the angle off the optical axis:

- **Pinhole with `fx == fy == f`.** The tangent scales are `f·sec²θ/R` (radial)
  and `f·secθ/R` (azimuthal), so `σ_min = f·secθ/R = f/|z|` and the half-size is
  `radius_px·|z|/f`.
- **`SimpleFisheye`, and `Fisheye` with `fx == fy == f`.** The tangent scales are `f·(θ/sin θ)/R` (azimuthal)
  and `f/R` (radial), so `σ_min = f/R` and the half-size is `radius_px·R/f`,
  finite past 90° where `|z|` goes to zero and inverts beyond.

Every other model evaluates `σ_min` itself, which carries what neither closed
form does: the local distortion magnification of a distorted perspective model,
and `dr_d/dθ ≠ f` in the polynomial fisheye family. A camera with `fx ≠ fy` also
goes through `σ_min`, which reads the smaller focal rather than `fx`.

Where the Jacobian is undefined — the ray is outside the model's domain, so that
view does not image the point — the half-size falls back to `radius_px·R/f`,
finite at every angle. The distance is floored at `1e-6`, so a point sitting on a
camera centre still gets a size rather than zero.

#### The angular form, for a patch anchored to a direction

A point at infinity has no range, and its patch extent is an **angle** (the
tangent-vector magnitude of a frame tangent to the unit sphere). The rule is the
same `σ_min`, with the range factored out. `σ_min ∝ 1/‖p_cam‖`, so `‖p_cam‖·σ_min`
depends only on the bearing: it is the local **pixels per radian** in the
least-magnified tangent direction — equivalently `σ_min` of the projection
restricted to the unit sphere's tangent plane. The per-view angular half-size is

```text
half_angle = radius_px / (‖p_cam‖ · σ_min)
```

`CameraIntrinsics::pixel_radius_to_angle(ray, radius_px)` applies it, taking only
the direction of `ray`. The bearing is the point's direction rotated into each
observing camera's frame — a `w = 0` anchor does not translate — and the results
reduce across views exactly as the finite sizes do. The same two closed forms:

- **Pinhole with `fx == fy == f`.** `‖p_cam‖·σ_min = f·secθ`, so the angle is
  `radius_px·cosθ/f`. A pixel budget buys **less angle off axis**, because the
  image plane magnifies there.
- **`SimpleFisheye`, and `Fisheye` with `fx == fy == f`.** `‖p_cam‖·σ_min = f` at every `θ`, so the angle is
  `radius_px/f` outright — the one projection for which that reading is exact, since
  the map is angle-linear by construction.

`FeatureSize` sizes an infinity patch the same way, with the observation's
keypoint scale `σ_i` in place of `radius_px`.

All three of `min_pixel_scale`, `pixel_radius_to_world` and
`pixel_radius_to_angle` are `CameraIntrinsics` methods living in
`camera/distortion/projection.rs`, and the cloud builder reaches for them there
rather than carrying a closed form of its own: `build_patch_cloud` calls the
first pair for finite sizes, `push_infinity_patches` the angular one, and both
`PixelRadius` and `FeatureSize` route through the same code. That is why the
internal `PatchScene` carries a whole `CameraIntrinsics` per image and never a
bare focal — a focal alone cannot say how a lens magnifies, so a family flag
beside it would only approximate what the model already knows. The two applied
rules are also exposed to Python as
`CameraIntrinsics.pixel_radius_to_world_batch` / `.pixel_radius_to_angle_batch`,
so a caller outside the patch cloud that needs this sizing gets the camera's own
implementation.

**Points at infinity across patch operations.** `from_reconstruction` builds the
tangent-sphere frame for points at infinity when asked
(`exclude_points_at_infinity = false`), and every patch operation handles them per
its nature — a `w = 0` patch is first-class throughout:
- **Rendering.** `WarpMap::from_patch` projects each homogeneous corner
  ([`OrientedPatch::corner_homogeneous`]) — a finite corner translates and
  projects normally, a direction (`w = 0`) rotates without translating, then
  projects as a ray — so an infinity patch renders correctly (its projection is
  translation-invariant). The `recon.patches` getter re-flags the reloaded
  infinity rows (`w = 0`) so this survives a save/load round-trip.
- **Normal refinement leaves infinity-point frames untouched.** A point at
  infinity has a *fixed* outward normal (`normalize(-d)`), so there is nothing to
  refine: the normal refinement (`bench::refine_normals`) reports
  such a point `AtInfinity` and keeps its frame ([refine-normals.md](../bench/refine-normals.md)).
- **View selection** handles them: the cheirality gate (`is_in_front`) and
  front-facing test use the homogeneous direction (a `w = 0` patch is always
  front-facing; cheirality is `R·d` forward), and vetting renders through the
  homogeneous `WarpMap` path.
- **Keypoint localization** handles them: `project`, the grazing pre-filter,
  `render_context`, and the keypoint unprojection (`anchored_at_keypoint`, which
  `seed_offset` scales into grid steps) all branch on `w`. For `w = 0` the
  keypoint is the projection of the direction, the keypoint→offset inversion is
  angular, solved exactly as `ray = λ·(d + a·û + b·v̂)` for `(λ, a, b)` rather
  than by projecting the ray onto the axes, since a stored tangent frame is not
  always exactly perpendicular to its bearing and `a`, `b` are of the size of
  that error; re-centring shifts the direction within its tangent frame,
  re-normalizing so the centre stays a unit direction.
- **Included by default.** Since every operation handles them, the binding
  defaults `exclude_points_at_infinity = false`, so a cloud built from a
  reconstruction carries its points at infinity. Operations that are finite by
  nature opt out with `exclude_points_at_infinity = true`, such as the **strips
  viz**.

### Serialization

A `PatchCloud` round-trips to the per-point patch frame in the `.sfmr`
`points3d/` section via
`PatchCloud::to_halfvec_arrays(point_count)` /
`PatchCloud::from_halfvec_arrays(half_u_xyz, half_v_xyz, centers_xyzw)`.
`to_halfvec_arrays` scatters the cloud's patches into per-point rows by
`point_indexes`, folding each unit axis and half-extent into one vector and leaving
zero rows elsewhere; `from_halfvec_arrays` takes the points' homogeneous
positions (`positions_xyzw`, `(N, 4)`) as `centers_xyzw`, keeps the present rows
(non-zero `u`), and recovers their point indices. The half-vector arrays don't
encode the homogeneous weight, so each patch takes its centre and `w` from its
`centers_xyzw` row, normalized as `clone_with_changes(positions=...)` normalizes
an `(N, 4)` array: a row with `w ≠ 0` gives a finite patch (`w = 1`) at
`(x/w, y/w, z/w)`, and a row with `w = 0` a patch at infinity (`w = 0`) centred
on the unit direction. It returns an error (a `ValueError` from the binding)
for arrays that are not `(N, 3)`, `(N, 3)` and `(N, 4)` with one `N`, for a
NaN or infinite `centers_xyzw` value, and for a `w = 0` row with a zero
direction.
`PatchCloud::from_stored_patch_frames(recon)` is the cloud a reconstruction stores:
the same rows built over its frame columns and its points, so the patches of
points at infinity have `w = 0`, and `Ok(None)` when the reconstruction carries
no frame. It returns `HalfvecArraysError::StoredFrameColumns`, naming the
column, its shape and the point count, when one of `patch_u_halfvec_xyz` and
`patch_v_halfvec_xyz` is present without the other or is not shaped `(N, 3)`
for `N` points (`PointSet::validate_patch_frame_columns`, the frame half of the
check `validate_point_columns` runs). A reconstruction read from a file or made
by `clone_with_changes` always passes; one whose columns a Rust caller set by
hand may not. The `recon.patches` getter returns it, raising `ValueError` on
that error, and the viewer's open renders the display patch bitmaps over it;
`render_patch_bitmap_column` treats a cloud it cannot build as no frame.

The two arrays (`patch_u_halfvec_xyz`, `patch_v_halfvec_xyz`) and the optional
`patch_bitmaps_y_x_rgba` are stored on `SfmrData`/`SfmrReconstruction` as plain
`Option` fields beside `normals_xyz` — there is no separate patch struct, and the
centre is not stored (it is the point's position). See
`specs/formats/sfmr-file-format.md` for the on-disk layout. On the Python side,
`recon.clone_with_changes(patches=cloud)` attaches a cloud and `recon.patches`
reads it back; `recon.save` writes the `patch_*` arrays beside the normals. Patch
bitmaps are attached separately via
`recon.clone_with_changes(patch_bitmaps=<(N, R, R, 4) uint8>)` (the frame must be
present, so pass `patches=` in the same call unless one is already attached);
`PatchCloud.render_bitmaps` and `PatchCloud.refine_keypoints(render_bitmaps=True)`
render them. The commands that turn patch normals run the op
`refine_all_normals` through `sfmtool.ops.run`, `sfm xform --refine-normals`
with the masked-plane normal by default and `sfm embed-patches`, `inspect
--strips` and `compare --strips` with the grown-plane normal; it returns a new
reconstruction carrying the turned frames
([refine-normals.md](../bench/refine-normals.md)).

The per-point patch frame rides along with the reconstruction's editing
operations rather than being discarded: image subsetting and point-mask filtering
keep the rows of the surviving points, and an SE(3) similarity (`--rotate` /
`--translate` / `--scale`) reorients and rescales the half-vectors with the
geometry (rotation only for a point at infinity, whose patch is angular) while the
bitmaps — parameterised in the patch's own `(s, t)` frame — are carried unchanged.
The per-point `normal` rotates in step, so `normalize(u × v)` stays consistent
with it.

## Patch operations without a reconstruction

Every patch kernel binding (`PatchCloud.select_views`,
`localize_keypoints`, `refine_keypoints`, `validate_member_coherence`) and
`ImagePyramidSet` takes a
reconstruction as its first argument, but consumes only three things from it:
the per-image camera intrinsics, the per-image `cam_from_world` pose, and — as
defaults — the per-point track view lists. The core kernels are already
reconstruction-free: they operate on `ProjectedImage` (camera + pose + pyramid)
plus explicit per-patch view lists. A caller holding in-memory geometry — poses
and points as arrays, nothing saved — can therefore drive the whole patch stack
without assembling a full `SfmrReconstruction` (workspace resolution, content
hashes, thumbnails, metadata), none of which the kernels read.

### `CameraViews`

A binding-layer value object: the posed views of an in-memory scene. Lives in
`sfmtool-py` only — the core already consumes cameras and poses directly.

```python
views = CameraViews(
    cameras,               # list[CameraIntrinsics]
    quaternions_wxyz,      # float64 (N, 4), unit cam_from_world rotations
    translations_xyz,      # float64 (N, 3), cam_from_world translations
    camera_indexes=None,   # uint32 (N,); None -> every view uses cameras[0]
)
```

Construction validates shapes, camera indexes, and quaternion norms; the object
is frozen once built, and `len(views)` is the view count `N`.

A `CameraViews` is accepted anywhere the patch kernel methods take `recon`:

- `ImagePyramidSet(views, images)` — the same per-image camera-dimension check.
  `ImagePyramidSet.read(recon_or_paths, workspace_dir=None, cache=None,
  progress=None)`, which reads the photographs from their files through a
  photograph cache rather than taking arrays, refuses a `CameraViews` with a
  `TypeError`, since it names no photographs; it takes a reconstruction, whose
  image names it reads under `workspace_dir` (the reconstruction's own
  workspace when omitted) with the same check, or a list of photograph paths,
  read in that order with no check (a kernel checks the set against its
  scene). Its set holds no pixel: each photograph reads its tiles through the
  cache, which keeps them under its budget and decodes an in-core photograph
  again for a tile it has evicted, and makes an out-of-core photograph's
  missing or stale mipmap first, so its levels are the stored ones
  ([python-bindings.md](../../python-bindings.md), and the photograph cache's
  [§ "Reads through the cache"](../camera/photograph-cache.md#reads-through-the-cache)).
  `cache=None` makes a cache of the default budgets that lives as long as the
  set. `sfmtool.matching.refine_cluster_patches` takes a set in place of its
  `images` list too.
- `PatchCloud.localize_keypoints(views, images, patch_views=..., ...)` and
  `refine_keypoints`, `refine_normals`, `select_views` likewise.

Because a `CameraViews` carries no tracks, the track-derived per-point view
defaults do not exist in this mode: `patch_views` (`localize_keypoints`,
`refine_keypoints`, `refine_normals`, `validate_member_coherence`) is
**required** (a `ValueError` names the missing argument), and so is the
`track_views` mapping of `select_views` (`point_index -> [image_index, ...]`,
shaped like the `patch_views` maps), which with a reconstruction overrides the
track-derived lists. It plays the track's role (the always-admitted views the
reference is fused from), not the role of the candidates that `select_views`
vets. The reconstruction-mode point-range
validation (cloud `point_indexes` against `recon.points`) does not apply; image
indexes in the supplied view lists are still validated against `N`.

### `PatchCloud.from_tracks`

`from_reconstruction`'s normal and extent policies, fed by arrays instead of a
reconstruction. The one on-disk dependency in `from_reconstruction` is the
`FeatureSize` extent, which reads keypoint scales from the workspace `.sift`
files; here the caller passes the scales.

```python
cloud = PatchCloud.from_tracks(
    views,                    # CameraViews
    positions_xyzw,           # float64 (P, 4); w = 0 rows are points at infinity
    track_point_indexes,      # uint32 (M,), grouped by point (nondecreasing)
    track_image_indexes,      # uint32 (M,)
    keypoint_scales=None,     # float64 (M,) keypoint scale σ per observation;
                              #   required for extent="feature_size"
    normals=None,             # float64 (P, 3); required for normal="stored"
    normal="mean_viewing",    # "stored" | "mean_viewing" | "geometric"
    # ... the same extent/k_neighbors/reduce/exclude_points_at_infinity/progress
    # parameters as from_reconstruction, with the same defaults ...
)
```

The core entry point takes a trailing `progress: &Progress<'_>` as
`from_reconstruction` does, and opens the same phases bar `read feature scales`
(see "What a build reports"); the binding's `progress` reaches it.

The core entry point takes the observations already grouped, as prefix-sum
`obs_offsets` (`P + 1`) over the flat `obs_images` (`M`), and checks its arrays
before building anything: `PatchCloudError::InputLength` when a per-point,
per-observation or per-image array has the wrong length,
`PatchCloudError::ObservationOffsets` when the offsets do not run from `0` to
`M` without falling, and `PatchCloudError::ImageIndexOutOfRange` when an
observation names an image past the cameras. It allows a point with no
observation. The binding groups `track_point_indexes` into those offsets,
checking the grouping and the point ids as it goes, and raises each core error
as a `ValueError` with its message.

Semantics match `from_reconstruction` exactly, sourced from the arrays:

- **Observations.** One `(point, image)` observation per row of the two track
  arrays, grouped by point (`track_point_indexes` nondecreasing — the same
  ordering `recon.tracks` guarantees; a violation is a `ValueError`). Every
  point needs at least one observation: the in-plane up hint comes from the
  first observing camera, and `MeanViewing` / view-dependent extents reduce over
  the observing views.
- **`FeatureSize`.** The world half-size is `factor · σ_i / σ_min` reduced
  across views — the `PixelRadius` rule at a per-observation pixel budget — with
  `σ_i` read from `keypoint_scales` instead of the `.sift` affine shapes. A NaN
  scale entry counts as an unreadable scale in the `MissingFeatureScale` error;
  `missing_sift_file` is always `0` here, since no `.sift` file is read.
- **`normal="stored"`** reads the supplied `normals` rows (zero/degenerate rows
  fall back to the mean viewing direction, as in `from_reconstruction`); omitting
  `normals` with `normal="stored"` is a `ValueError`. The default is
  `"mean_viewing"` since there is usually no stored normal to prefer.
- **`PixelRadius`.** The world half-size is `radius_px / σ_min` reduced across
  views, with `σ_min` the view camera's local pixel scale (see "Back-projecting
  a pixel radius"). The `CameraViews` the binding takes carries whole cameras,
  and the core entry point takes the per-image cameras in place of bare focals,
  so the model comes through on both. A focal alone cannot say how a lens
  magnifies, so anything less would make this entry point disagree with
  `from_reconstruction` on the same geometry.
- **Points at infinity** (`w = 0` rows) get the tangent-sphere frame under
  `exclude_points_at_infinity=False`, exactly as from a reconstruction.
- `point_indexes` of the resulting cloud are row indexes into `positions_xyzw`,
  so the kernels' `patch_views` / `point_indexes` arguments key the same way as in
  reconstruction mode.

In core there is one implementation. Both `from_reconstruction` and
`from_tracks` pack their inputs into an internal `PatchScene` — positions and
homogeneous weights, grouped observation indexes, per-image poses and cameras,
a per-observation keypoint-scale source, and the stored normals — and hand it to
the shared `build_patch_cloud` (with `push_infinity_patches` for the `w = 0`
rows). The only thing that differs is where the scales come from:
`from_reconstruction` reads the workspace `.sift` files, `from_tracks` takes the
caller's array with `NaN` meaning unreadable. So the sizing policies, the
patch frames at infinity and the error taxonomy exist once. `patch/cloud/tests.rs` pins
that down patch-for-patch: `from_tracks` ≡ `from_reconstruction` under
`FeatureSize` (against written `.sift` files) and under `PixelRadius` + `Stored`,
plus NaN-scale-as-unreadable and the patch frames at infinity.

On the Python side `sfmtool-py/src/patches/views.rs` holds the frozen
`CameraViews` (which validates array shapes, camera-index range and unit
quaternions, and reports `__len__`), `PatchCloud.from_tracks`, and the internal
`PosedViews` that both a reconstruction and a `CameraViews` reduce to — the
reason every scene-taking binding (`ImagePyramidSet`, `localize_keypoints`,
`refine_keypoints`, `refine_normals`, `select_views`,
`validate_member_coherence` and
`spawn_candidate_tracks`) accepts either as its first argument. That parameter keeps
the public name `recon` even though its type is wider than that, so `recon=`-keyword
callers keep working. In views mode the per-patch view lists have no track to
come from, so `patch_views` and `select_views(track_views=…)` become required,
and each overrides the track-derived lists in reconstruction mode too. Python coverage is in
`tests/rust_bindings/patches/test_camera_views_rust_bindings.py`.

## Routine: project an image onto a patch

The core operation. It fits the existing `WarpMap::from_*` constructor family
(`from_cameras`, `from_cameras_with_pose`), and produces a `WarpMap` whose
**destination is the patch grid** and whose source coordinates are where each
patch pixel lands in the given image.

```rust
impl WarpMap {
    /// Build an `resolution × resolution` warp map that samples `camera`'s image
    /// over `patch`. For each patch-grid pixel `(col, row)`:
    ///   1. `(s, t)`  -> world point `patch.to_world(s, t)`
    ///   2. world -> camera: `p_cam = cam_from_world · world`
    ///   3. `camera.ray_to_pixel(p_cam)` -> source `(x, y)`, or NaN
    ///
    /// A pixel is NaN (invalid) when the point is behind the camera or outside
    /// the camera model's domain (`ray_to_pixel` returns `None`) or projects
    /// outside the image bounds — identical to the other constructors.
    pub fn from_patch(
        patch: &OrientedPatch,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        resolution: u32,
    ) -> Self;
}
```

Notes:

- **Generalizes `from_cameras_with_pose`.** That constructor traces each
  destination ray to a fronto-parallel surface at a fixed `depth`;
  `from_patch` replaces that surface with an arbitrary oriented plane and the
  destination raster with the patch's own frame. A patch placed fronto-parallel
  to the camera at distance `d` reproduces a centered crop.
- **All camera models.** Because projection goes through `ray_to_pixel`,
  distortion and fisheye/equirectangular models are handled with no special
  casing — the same reason the patch beats the 2D affine approximation.
- **Anti-aliasing.** The projection's per-pixel Jacobian varies (perspective
  foreshortening + distortion), so oblique patches compress the source. Callers
  that want clean samples call `compute_svd()` then `remap_aniso` (see
  `image-warping.md`); `from_patch` returns `svd: None` (lazy), matching the
  other constructors.
- **Back-facing patches.** A helper
  `OrientedPatch::is_front_facing(cam_from_world) -> bool` (camera sees the
  outward normal) lets visualizers skip or flag views that observe the back of
  the surfel. `from_patch` itself does not cull — it has no occlusion model and
  renders whatever projects into frame.

### Through a patch surface

A patch whose `.sfmr` [patch
surface](../../formats/sfmr-file-format.md#patch-surface-optional-version-18)
is measured is not the flat square: each texel lies at a height along the
patch normal, or is excluded from the patch. A render that follows the surface
samples the photograph where each texel's place on the surface projects. It is
the same render as `from_patch` with one change, where each pixel's sample
position is computed, so the samplers, the regions they read and the tile
readings all take it as they take any map:

```rust
impl WarpMap {
    pub fn from_patch_surface(
        patch: &OrientedPatch,
        surface: Option<&PatchSurfaceHeights>,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        resolution: u32,
    ) -> Self;
}
pub fn patch_surface_grid_jacobian(
    patch_frame: &OrientedPatch,
    surface: Option<&PatchSurfaceHeights>,
    camera: &CameraIntrinsics,
    cam_from_world: &RigidTransform,
    resolution: usize,
) -> Option<[[f64; 2]; 2]>;
pub fn render_view_tile_on_surface(
    patch: &OrientedPatch,
    surface: Option<&PatchSurfaceHeights>,
    view: &ProjectedImage<'_>,
    regions: &mut ViewRegions<'_>,
    keypoint: Option<[f64; 2]>,
    resolution: usize,
    sampler: SamplerChoice,
    progress: &Progress<'_>,
) -> Result<ViewTile, PhotographReadError>;
```

[`from_patch_surface`](../../../crates/sfmtool-core/src/camera/warp_map.rs)
and `patch_surface_grid_jacobian` are in `camera::warp_map`;
[`render_view_tile_on_surface`](../../../crates/sfmtool-core/src/patch/reference_view/tile.rs)
is `render_view_tile` with the surface, which `render_view_tile` calls with
`None`. The surface is a
[`PatchSurfaceHeights`](../../../crates/sfmtool-core/src/reconstruction/data/patch_surface/heights.rs),
the decoded heights of one patch's codes and the surface between their
centres, which the resample that carries a moved patch reads too
([../reconstruction/patch-surface.md](../reconstruction/patch-surface.md#resampling-a-moved-patch)),
so the two agree on where the surface is. The surface is an `Option` so one
call serves both kinds of patch, and `None`, or a flat surface (every texel
included at height `0`), returns `from_patch`'s map and `patch_grid_jacobian`'s
Jacobian themselves: an unmeasured patch, a patch of a reconstruction with no
surface, and a measured patch with the default rows render byte for byte as
they did before the surface existed. A stored bitmap is rendered through this
([reference-view.md § The stored bitmap](reference-view.md#the-stored-bitmap)):

```rust
let heights = PatchSurfaceHeights::from_codes(&codes, r).unwrap();
let tile = render_view_tile_on_surface(
    &patch, Some(&heights), &view, &mut regions, Some(keypoint), r, SamplerChoice::per_view(),
    &Progress::none(),
)?;
```

Python reaches the same renders through the `surface=` keyword of
`OrientedPatch.render_view_tile` and `WarpMap.from_patch`, which takes a
`sfmtool.patches.BitmapSurface`: the point's height field and one
observation's visibility bits, looked up in a reconstruction by
`BitmapSurface.of_observation(recon, point_index, observation)`, the
observation counted within the point's own track, or by
`BitmapSurface.of_new_observation(recon, point_index)` for a view that is not
one of its observations, every included texel seen. Each returns `None` where
the render is the flat one, as for an unmeasured point, so a caller passes
the result on as it is, and Python decodes no height code or visibility bit.
`render_view_tile` with a surface is `render_observation_tile`, the tile a
measured point's stored bitmap and observation readings are taken on
([reference-view.md § The stored bitmap](reference-view.md#the-stored-bitmap)):
with the stored patch frame and the reference observation's keypoint, its
colour and validity are the stored bitmap.
`WarpMap.from_patch` with a surface is `from_patch_surface`, which leaves the
excluded texels `NaN` and applies no visibility bit, so a caller that samples
it masks with `BitmapSurface.shows_samples(resolution)`, the samples whose
texel is included and seen ([`BitmapSurface::shows_sample`](../../../crates/sfmtool-core/src/patch/stored_bitmap.rs)):

```python
from sfmtool.patches import BitmapSurface

surface = BitmapSurface.of_observation(recon, point_index, observation)
tile = frame.render_view_tile(
    camera, cam_from_world, images, image_index=image, keypoint=keypoint,
    resolution=recon.patch_surface_resolution, surface=surface,
)
warp = WarpMap.from_patch(frame, camera, cam_from_world, 24, surface=surface)
seen = surface.shows_samples(24) if surface is not None else None
```

**The mapping.** With `u = u_axis·half_extent[0]`, `v = v_axis·half_extent[1]`,
`n = normalize(u × v)` and `e = sqrt(|u × v|)`, pixel `(col, row)` of an
`r × r` grid samples the place `C + s·u + t·v + h(s, t)·e·n` at its centre
`s = (col + 0.5)·2/r − 1`, `t = 1 − (row + 0.5)·2/r`, `C` the centre of the
patch frame passed in. For a bitmap that is the patch re-anchored on the
keypoint, so the surface slides with the square, as the format spec defines.
With `r` equal to the surface's `R` the pixel is texel `(row, col)` and `h` is
that texel's decoded height. At another `r`, `h` is the format's default
reading between texel centres, the bilinear interpolation of the four centres
around `(s, t)` with an excluded corner's weight dropped, and a pixel whose
nearest texel is excluded is off the surface
([sfmr-file-format.md § Between texel centres](../../formats/sfmr-file-format.md#between-texel-centres)).
In the camera frame the place is the flat square's ray, computed as the exact
path of `ray_to_pixel_grid` computes it, plus `h` times the camera-frame
`e·n`, and it is projected through the camera model, distortion, per-image
adjustments and rolling shutter included, and tested against the image's
bounds, as every grid node is. A pixel off the surface, behind the camera,
outside the model's domain or off the photograph is `(NaN, NaN)` and carries
no image data. A patch at infinity has no height along its normal, so only
its excluded texels change its map.

**The Jacobian.** The samplers' footprint comes from the map's per-pixel
Jacobian, central differences of the sample positions
([../camera/image-warping.md § Jacobian / SVD Data](../camera/image-warping.md#jacobian--svd-data)),
so taking it from the displaced positions makes it the Jacobian of the
displaced mapping: a surface turned away from a view reads compressed along
its turn, and the mip level and anisotropic walk follow it. The map records
which pixels are off the surface, and a neighbour of one is differenced
one-sided toward its other neighbour, as at the grid's edge, rather than
taking the identity a NaN neighbour gives elsewhere; a pixel with no
neighbour on the surface along an axis gets the identity. The sampler rule
reads the Jacobian at the tile's centre, which `patch_surface_grid_jacobian`
takes over the four points half a grid px around it, each moved by the
surface's height there before it is projected, so the rule picks the sampler
for the displaced mapping too; a point of the four off the surface is taken at
height `0`, the centre's.

**Numerical hazards.**

- Each pixel is projected exactly. For a perspective model `from_patch`'s
  grid also projects exactly, by the same arithmetic, so a pixel at height `0`
  is the same pixel bit for bit. For a fisheye or equirectangular model a
  grid of 16 or more pixels a side is interpolated by `from_patch` on a coarse
  grid within `0.02` px of the exact projection, so a height-`0` pixel of a
  surface map differs from it by at most that. A flat surface never takes
  this path.
- The heights are quantised, so a texel's place is within half a code step of
  the surface its producer meant, `0.0008` half-extents near height `0`
  (`0.0016` per step, [sfmr-file-format.md § Codes](../../formats/sfmr-file-format.md#codes)).
- The one-sided difference beside an excluded texel is first-order: on a
  smooth surface seen in perspective it is within a few percent of the
  central one. An isolated included texel reads the identity footprint, as a
  pixel beside the photograph's edge does, and is sampled as a single
  bilinear tap.
- A surface whose heights carry a texel behind the camera leaves that texel
  without data; nothing extrapolates.

### Rendering measured surfaces into a photograph

The renders above go from a patch to a photograph: each texel's place is
projected and the photograph sampled there. Drawing patches *onto* a
photograph goes the other way, from each pixel to the surface its ray meets,
which is what
[`render_patch_surfaces`](../../../crates/sfmtool-core/src/patch/surface_render.rs)
does for a reconstruction's measured patch surfaces:

```rust
pub struct PatchSurfaceRenderOptions {
    pub width: usize,       // the canvas, in pixels
    pub height: usize,
    pub pixel_scale: f64,   // canvas pixels per photograph pixel
    pub patch_scale: f64,   // factor on each patch's half-extent vectors
    pub color: bool,        // read the stored bitmap at each hit
    pub both_sides: bool,   // also count hits from below
}
pub struct PatchSurfaceRender {
    pub surface_points: Vec<usize>,
    pub pixels: Vec<usize>,     // y · width + x, ascending
    pub distances: Vec<f32>,
    pub points: Vec<usize>,
    pub normals: Vec<[f32; 3]>,
    pub colors: Vec<[f32; 3]>,  // RGB 0..255; empty without color
    pub alphas: Vec<f32>,       // 0..1; empty without color
}
pub fn render_patch_surfaces(
    recon: &SfmrReconstruction,
    image_index: usize,
    options: &PatchSurfaceRenderOptions,
    progress: &Progress<'_>,
) -> Result<PatchSurfaceRender, PatchSurfaceRenderError>;

// recon: a reconstruction with measured patch surfaces; a 2× canvas over image 3.
let render = render_patch_surfaces(&recon, 3, &PatchSurfaceRenderOptions {
    width: 2 * 640, height: 2 * 480, pixel_scale: 2.0, ..Default::default()
}, &Progress::none())?;
```

It returns, for each canvas pixel whose ray meets a surface, the nearest hit
only, in parallel columns rather than full canvases, since most pixels of a
photograph show no patch. `surface_points` names the patches it draws, so a
caller drawing the rest as flat squares leaves these out, whether or not any
pixel shows them.

- **Which patches.** A finite point whose patch surface is measured and whose
  height field is not flat, every texel included at height `0`. A flat field
  is the flat square, an unmeasured patch is the flat square by definition,
  and a patch at infinity, whose heights mean nothing, is drawn flat. Where
  the reconstruction stores bitmaps at another resolution than its surface,
  every patch is flat. These are the rules of SfM Explorer's Patches point
  style
  ([gui/patch-rendering.md § Measured patch surfaces](../../gui/patch-rendering.md#measured-patch-surfaces)).
- **The rays.** Canvas pixel `(x, y)` is the ray through the photograph's
  point `((x + ½) / pixel_scale, (y + ½) / pixel_scale)` in its pixel
  coordinates, whose pixel centres are at `½`, unprojected through the image's
  own intrinsics (`pixel_to_ray`), so a distorted or fisheye camera is
  followed pixel by pixel. A pixel whose ray does not project back to it
  within a hundredth of a pixel is outside the lens model's domain, as past
  the edge of a fisheye's image where the model folds back, and draws
  nothing. Each patch's box, its square extruded over its
  padded height range, is projected at nine points along each edge to find the
  pixels it may cover. A patch none of whose box projects is not drawn. One
  whose box projects only in part (part of it behind a perspective camera, or
  outside a lens model's range), or whose box reaches over the whole canvas,
  may be seen at any pixel, so every such patch is marched in one pass over
  the canvas that unprojects each pixel's ray once for all of them.
- **The march.** Each ray is taken into the patch's coordinates by the inverse
  of the frame `[u, v, e·n]`, scaled by `patch_scale`, and moved to where it
  enters the box, both in `f64`, and marched from there with
  [`march_patch_surface`](../reconstruction/patch-surface.md#marching-a-ray-through-the-surface)
  in `f32`, its direction a unit vector.
  With `color`, a texel whose bitmap alpha is `0` is a hole the ray passes
  through, as it is in the viewer; without it only the excluded texels are.
  With `both_sides`, the surface mirrored through `h = 0` is marched too, and
  the nearer of the two hits kept, so the surface is seen from behind as a
  flat square is.
- **What a hit carries.** The distance from the camera centre, which orders
  hits along one ray in any camera model; the surface's unit normal from
  `PatchSurfaceHeights::slope_at`, on the side the frame's normal points to;
  and with `color` the bitmap at the hit, read as the viewer's `patch_texel`
  reads it: the bilinear blend of the four texels around the hit that carry
  colour, divided by their weight, alpha blended the same way. That blend is
  `f32`: four 8-bit samples need under three significant digits.
- **Ties and threads.** The patches are marched in parallel and the hits of
  each pixel sorted by distance, then point, so the result does not depend on
  the thread count.

An image whose pose is not finite shows nothing. The render reports the count
of patches marched to `progress` and stops with `Cancelled` when cancelled;
on the four ground truths with their points measured by the masked-plane
normal, on 32 threads, the median of the first eight photographs at their own
size takes 0.02 s on kerry_park (480 × 480) and seoul_bull, 0.05 s on
seattle_backyard and 0.4 s on dino_dog_toy (2040 × 1536), and at a
`pixel_scale` of 3 from 0.17 s to 3.5 s. `PatchSurfaceRenderError` refuses an
image past the images, an empty canvas or one with more pixels than an index
holds, a scale that is not finite and above `0`, `color` with no stored
bitmaps, and inconsistent patch frame columns. Python calls it as `SfmrReconstruction.render_patch_surfaces`,
which returns a dict of read-only arrays, and
[`sfm render-patches`](../../cli/visualization/render-patches-command.md#measured-patch-surfaces)
composites it.

### One patch across many views

Rendering a patch across the cameras that observe it is the common case, and it
is a loop over `WarpMap::from_patch` — one map per (camera, pose), each paired
with `remap_bilinear` or `remap_aniso`. There is no batch helper: the per-view
map is small and the loop is where a caller wants to make its own decisions
about which views to skip (`OrientedPatch::is_front_facing`), which resolution
to use, and whether to pay for `compute_svd`. The kernels that sweep a whole
cloud — view selection, keypoint localization, member coherence — do this
inside `sfmtool-core` and never hand the maps back.

## Python bindings

The bindings mirror the Rust API, in
[flow/warp.rs](../../../crates/sfmtool-py/src/flow/warp.rs) and the
[patches/](../../../crates/sfmtool-py/src/patches/) modules:

- `OrientedPatch(center, u_axis, v_axis, half_extent)`,
  `OrientedPatch.from_center_normal(center, normal, up_hint, half_extent)`,
  `OrientedPatch.from_infinity_direction(direction, up_hint, half_extent)` and
  `OrientedPatch.from_affine_shape_at_depth(camera, cam_from_world, keypoint,
  affine_shape, depth)`, which returns `None` on the refusals above.
- `OrientedPatch.with_half_extent(half_extent)`, the same patch with another
  half-extent, its centre, axes and `w` kept. A render of the copy with `k`
  times the half-extent at `k` times the resolution, where the added samples
  split evenly between the two sides, holds the original's render in its
  middle, sample for sample, with the plane continued around it, which is how the strip montages draw their context tiles
  ([inspect-command.md § Tiles](../../cli/reconstruction/inspect-command.md#tiles)).
  A half-extent that is not positive and finite raises `ValueError`.
- `WarpMap.from_patch(patch, camera, cam_from_world, resolution, *,
  surface=None)` returning a `WarpMap` (then `remap_bilinear` /
  `remap_aniso` as today), through a measured patch's surface with a
  `BitmapSurface` ([§ Through a patch surface](#through-a-patch-surface)).
- `PatchCloud.from_reconstruction(recon, extent)` and indexing to `OrientedPatch`.

This collapses the visualization to: build one `OrientedPatch` per track point,
and for each observing image call `WarpMap.from_patch(...).remap_bilinear(image)`
— removing the bespoke 2D affine warp in `patch_crossval.py` and making every
patch in a strip the same world surfel.

## Non-goals

- **Choosing a size per track.** Every patch in a build is sized by the one
  `PatchExtent` policy and factor the caller passes; the build does not try
  several sizes for a track and keep the smallest one its readings support.
  A per-track floor on the half-extent, the smallest footprint at which the
  patch's nine cells localise, is proposed in
  [patch-footprint-selection.md](../../drafts/patch-footprint-selection.md).
- **Two resolutions.** A cloud is rendered at the one grid resolution its
  caller passes; it carries no coarse and fine resolution over the same
  half-extent. Two such tiers are proposed in [two-tier-patch-density.md](../../drafts/two-tier-patch-density.md).

## Open questions

- **Normal source and quality.** `normals` may be noisy or absent for
  some points. Fallbacks: orient the patch fronto-parallel to a reference view,
  or to the mean viewing direction of the observing cameras. Worth a quality flag
  per patch.
- **Extent selection.** `PatchExtent` lists four policies. `FeatureSize` is the
  default — it sizes each patch from the observing keypoints' scales, which keeps
  the patch tied to the real feature support. `PixelRadius` reproduces a
  "constant pixels" behavior; `RelativeToSpacing` is scene-adaptive; `Fixed` is a
  uniform world size. Whether `FeatureSize` is also the right default for
  matching (vs. visualization) is still open.
- **In-plane rotation default.** `up_hint` = world up is simple but degenerate for
  near-horizontal patches; per-track consistency may prefer the reference
  camera's up. Pick one default, allow override.
- **Occlusion.** `from_patch` ignores visibility. A patch may project into a view
  where it is actually occluded; consumers that care (e.g. photometric checks)
  must filter separately.
- **GPU / batching.** Building one small `R×R` map per (patch, view) is cheap, but
  a whole `PatchCloud × views` sweep could be batched; deferred until a caller
  needs it.
