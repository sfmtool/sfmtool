# Image Warping for Distortion and Undistortion

Image warping resamples a whole image from one camera into another through a
precomputed per-pixel map: for each output pixel, the map holds the position in
the input image to sample. `sfm undistort` uses it to convert each photograph
from its own distorted perspective camera model (such as OPENCV; fisheye and
equirectangular cameras are rejected) to a pinhole camera with square pixels.
The same map, built from the rotation between two cameras or from an oriented
patch instead of from the two cameras' intrinsics alone, renders the panorama
tiles and the small image patches that patch refinement and strip montages
compare and the viewer displays. A third constructor builds it from two poses
and a depth.

This spec describes three parts of the Rust `sfmtool-core` crate:

1. **Warp map generation** — from two cameras' intrinsics, from intrinsics and the
   rotation or the poses and a depth between them, or from an oriented patch, a
   dense map of where each output pixel samples the input.
2. **Image resampling** — apply a warp map to an image: bilinear for general use,
   a single bilinear tap from the mip level the warp's compression picks, or
   anisotropic sampling along the direction the warp compresses most.
3. **The sampler rule** — for patch tiles, the per-view rule that picks between
   the single-tap mip sampler and the anisotropic one (§ "Choosing the sampler
   per view").

Together these give undistortion, re-distortion and camera-model conversion as
operations entirely within Rust. Because the warp map built by `from_cameras` depends
only on camera intrinsics — not on image content — it can be generated once and
reused for all images sharing the same camera. In a typical SfM reconstruction where
dozens or hundreds of images share one camera model, this amortizes the map
generation cost to near zero.

## Coordinate Convention

All pixel coordinates use the sfmtool convention: pixel centers at
`(col + 0.5, row + 0.5)`. This matches the optical flow module, the
`.sfmr`/`.sift` formats, and COLMAP.

Camera-space rays (`pixel_to_ray` output, `ray_to_pixel` input) are in the
canonical `.sfmr` camera frame: the camera looks down **−Z** with **+X
right, +Y up**, so a ray through the image has negative z. The distortion
kernels themselves operate internally in COLMAP's y-down / +Z-forward
optical frame, reached through the involutive camera-frame flip
`S = diag(1, −1, −1)` at the camera-model boundary. See the "Coordinate
System Conventions" section of
[`sfmr-file-format.md`](../../formats/sfmr-file-format.md).

## Warp Map

The map and its SVD data live in
[warp_map.rs](../../../crates/sfmtool-core/src/camera/warp_map.rs) (`WarpMap`,
`WarpMapSvd`, `from_cameras` and the pose-aware constructors below) and the
resamplers in [remap.rs](../../../crates/sfmtool-core/src/camera/remap.rs)
(`remap_bilinear`, `remap_aniso` and their variants), which read and write the
image types in [image.rs](../../../crates/sfmtool-core/src/camera/image.rs)
(`ImageU8`, `ImageU8Pyramid`, `ImageF32WithGrad`, also re-exported from
`camera::remap`), with `CameraIntrinsics::ray_to_pixel[_batch]` in
[distortion/projection.rs](../../../crates/sfmtool-core/src/camera/distortion/projection.rs)
and the `Equirectangular` camera model in
[distortion.rs](../../../crates/sfmtool-core/src/camera/distortion.rs); the
PyO3 bindings are in
[warp.rs](../../../crates/sfmtool-py/src/flow/warp.rs).

### Data Structure

```rust
/// A dense 2D map of source coordinates for each destination pixel.
///
/// For each pixel (col, row) in the destination image, stores the (x, y)
/// coordinates in the source image to sample from. Coordinates use the
/// pixel-center-at-0.5 convention.
pub struct WarpMap {
    width: u32,
    height: u32,
    /// Interleaved (x, y) pairs, row-major. Length = 2 * width * height.
    data: Vec<f32>,
    /// Optional precomputed SVD of the Jacobian at each pixel, for anisotropic
    /// resampling. Computed lazily via `compute_svd()`. See [`WarpMapSvd`].
    svd: Option<WarpMapSvd>,
    /// Optional per-pixel 2×2 Jacobian, interleaved `[dx/dcol, dx/drow,
    /// dy/dcol, dy/drow]`. Filled by `compute_jacobians()`, and by
    /// `compute_svd()` from the same differences.
    jacobians: Option<Vec<f32>>,
    /// The period, in source px, at which the source image's x wraps:
    /// `Some(width)` for an equirectangular source camera, `None` otherwise.
    /// See "Jacobian / SVD Data".
    x_period: Option<f64>,
    /// Per pixel, whether it is off the patch surface a map built by
    /// `from_patch_surface` follows; `None` for every other map.
    off_surface: Option<Vec<bool>>,
}
```

Using `f32` is sufficient — sub-pixel precision of ~1/16384 pixel at 4K resolution
is well beyond what interpolation can resolve. This matches the optical flow module's
use of `f32` for coordinates and keeps memory usage at 8 bytes/pixel (vs 16 for `f64`).

**Out-of-bounds pixels** are stored as `(NaN, NaN)`. A destination pixel gets NaN
coordinates when:
- `ray_to_pixel` returns `None` (ray behind camera or outside model domain)
- The computed source coordinates fall outside the source image bounds

NaN propagates naturally through interpolation arithmetic, so the resampler only
needs a single `is_nan()` check per pixel to detect invalid entries — no separate
validity mask needed. Invalid pixels in the output are written as zero (black).

**A map is at least 1 pixel and at most `MAX_IMAGE_SIDE` (`2^31 − 1`) on each
side, and so is an `ImageU8`.** Every constructor of either type that takes a
size refuses any other with an `ImageSizeError`, `Empty` or `TooLarge`,
through one check (`check_image_size` in `image.rs`). A bilinear tap is clamped
to `0 ..= side − 1` in `i32`, which has no answer for a side of 0 or past
`i32`, and the output of a remap is an image of the map's size. Refusing such
a size where the image or map is made leaves the remaps and samplers, which
only borrow them, no size to check and no such error to return. The patch
constructors take one `resolution` for both sides instead of a size, and read
0 as 1.

The `WarpMap` exposes a pixel's source coordinates and their validity. Each
accessor answers a pixel past the map's width or height with `None` (or
`false`), so a caller's out-of-range `(col, row)` never reads another pixel's
entry or panics; the remaps, which walk their own `0..width` and
`0..height`, read through crate-private accessors without the check.

```rust
impl WarpMap {
    /// The source `(x, y)` at (col, row), `(NaN, NaN)` where it is invalid;
    /// `None` past the map.
    pub fn get(&self, col: u32, row: u32) -> Option<(f32, f32)>;
    /// Whether (col, row) is in the map with valid (not NaN) coordinates.
    pub fn is_valid(&self, col: u32, row: u32) -> bool;
}
```

### Jacobian / SVD Data

For anisotropic resampling, each pixel needs the SVD of the local 2x2 Jacobian.
This is precomputed and stored on the `WarpMap` rather than recomputed during
resampling, so it can be generated once and reused across multiple remap calls
(e.g. remapping many images with the same camera).

```rust
/// Precomputed SVD of the warp map Jacobian at each pixel.
///
/// For each pixel, stores the two singular values and the major axis
/// direction — the minimum information needed by the anisotropic resampler.
pub struct WarpMapSvd {
    /// Major singular value per pixel. Length = width * height.
    sigma_major: Vec<f32>,
    /// Minor singular value per pixel. Length = width * height.
    sigma_minor: Vec<f32>,
    /// Major axis direction in the source image, as (dx, dy) unit vectors,
    /// interleaved. Length = 2 * width * height.
    source_major_dir: Vec<f32>,
}
```

The Jacobian at each pixel is estimated from the warp map using central
differences, then decomposed via 2x2 SVD (closed-form, no iteration needed).
At the edge of the map the difference is one-sided; where a neighbour it needs
is NaN, values are set to `(1, 1, (1, 0))` — the identity, causing the
resampler to fall back to a single bilinear sample. A map built through a
patch surface (`WarpMap::from_patch_surface`) also marks the pixels off the
surface, its excluded texels; a neighbour of one is differenced one-sided
toward the pixel on its other side, as at the edge of the map, and only a
pixel with no neighbour on the surface along an axis gets the identity
([../patch/patch-cloud.md § Through a patch surface](../patch/patch-cloud.md#through-a-patch-surface)).

With `J = U·S·Vᵀ`, the stored direction is `u`, the column of `U` for
`sigma_major`: the direction in the **source** image along which one
destination pixel's footprint is longest. The matching column `v` of `V` is a
direction in the destination grid, and a destination step along it moves the
source position by `J·v = sigma_major·u`. The anisotropic sampler adds its
offsets to a source position, so it needs `u`; adding `v` there instead walks
a direction turned from the footprint by the angle between the destination
grid and the source image, which at the middle of the patch tiles the sampler
rule moves is a median of 3–28° on most samples, 82° on one, and up to 88° at
the 90th percentile (§ "How `a = 1.5` was set").
`u` is taken as the eigenvector of `J·Jᵀ` for its larger eigenvalue, from
whichever of the two closed forms adds terms of the same sign, so it is well
defined wherever the singular values differ, including where the rows or the
columns of `J` are perpendicular. Where they are equal every direction is a
major direction and `(1, 0)` is stored; where they nearly are, the footprint is
nearly round, and any direction describes it.

An equirectangular source image's x wraps at the longitude ±180°, a period of
the image width. A destination texel beside that seam has neighbours near `x =
0` and near `x = width`, so a plain difference would give it a singular value
about the panorama's width, and `remap_bilinear_mip` would read the coarsest
pyramid level there, a blurred stripe down the tile. The constructors whose
source camera is equirectangular (`from_cameras`, `from_cameras_with_rotation`,
`from_cameras_with_pose`, `from_patch`) record that period in `x_period`, and
each x difference is brought into `±period/2` before it is divided, the same
rule `patch_grid_jacobian` applies to its four points and
`CameraIntrinsics::pixel_offset` to a reprojection residual (one private
`wrap_difference` serves all three). `WarpMap::new` and every other source
camera leave `x_period` at `None`, which takes the unchanged `f32` difference,
so their Jacobians and SVDs are the plain differences. The wrap is what samples
the texels beside the seam at their own level wherever a mip or anisotropic
remap, or a reader of `get_jacobian`, uses a map with an equirectangular source:
the Track View tile and its hover view, the bench's `render_bitmap`, and the
patch kernels that render tiles through `from_patch`.

```rust
impl WarpMap {
    /// Compute the SVD of the Jacobian at each pixel and store it.
    /// Subsequent calls to `remap_aniso` will use the precomputed data.
    pub fn compute_svd(&mut self);

    /// Compute and store the per-pixel Jacobian alone, by the same
    /// differences, for a caller that needs `J` and not its SVD.
    pub fn compute_jacobians(&mut self);
    pub fn has_jacobians(&self) -> bool;
    /// `[[dx/dcol, dx/drow], [dy/dcol, dy/drow]]` at one pixel; `None`
    /// before `compute_jacobians` or `compute_svd`, or past the map.
    pub fn get_jacobian(&self, col: u32, row: u32) -> Option<[[f32; 2]; 2]>;

    /// Returns true if SVD data has been computed.
    pub fn has_svd(&self) -> bool;
    /// `(sigma_major, sigma_minor, major_dx, major_dy)` at one pixel; `None`
    /// before `compute_svd`, or past the map.
    pub fn get_svd(&self, col: u32, row: u32) -> Option<(f32, f32, f32, f32)>;
}
```

`remap_aniso` and the other remaps that read the SVD (§ "Anisotropic
Filtering" and § "Single-Tap Mip Sampling") require it to be precomputed, and
return `RemapError::NoSvd` when it is not. This keeps the responsibility
clear: the caller decides when to pay the SVD computation cost. `render_tile`
computes it for the sampler it is given.

### Construction API

```rust
impl WarpMap {
    /// Create a warp map that undistorts: maps each pixel in the undistorted
    /// (output) image to the corresponding location in the distorted (input) image.
    ///
    /// For each output pixel center (u_out, v_out):
    ///   1. Unproject through dst_camera to get image-plane coords (x, y)
    ///   2. Project through src_camera to get source pixel coords (u_src, v_src)
    ///
    /// This is the "inverse map" convention: for each destination pixel, we
    /// compute where to read from in the source. This is what resampling needs.
    ///
    /// `WarpMapError::Size` when `dst_camera`'s image has a side of 0 or is
    /// too large.
    pub fn from_cameras(
        src_camera: &CameraIntrinsics,
        dst_camera: &CameraIntrinsics,
    ) -> Result<Self, WarpMapError>;

    /// A map from raw interleaved `(x, y)` source coordinates, row-major;
    /// `WarpMapError::Size` for a side of 0 or a size too large, and
    /// `WarpMapError::DataLength` unless `data` holds `2 * width * height`.
    pub fn new(width: u32, height: u32, data: Vec<f32>) -> Result<Self, WarpMapError>;
}
```

The key insight is that to **undistort** an image, we need to know where each output
(undistorted) pixel came from in the distorted input. So we unproject through the
output camera model and project through the input camera model:

| Goal | src_camera | dst_camera |
|------|-----------|-----------|
| Undistort | Distorted camera (e.g. OPENCV) | Pinhole camera (no distortion) |
| Re-distort | Pinhole camera | Distorted camera |
| Convert model | Camera model A | Camera model B |

#### Output Camera Construction

For undistortion, the caller constructs a PINHOLE `CameraIntrinsics` as the
destination camera. `sfm undistort` gets it from
`CameraIntrinsics::best_fit_inside_pinhole` or `best_fit_outside_pinhole`
([pinhole_fit.rs](../../../crates/sfmtool-core/src/camera/distortion/pinhole_fit.rs)):
the principal point is the image centre, `fx = fy`, and the focal length is
found by binary search so that the pinhole frame fits inside, or encloses, the
distorted image. Both return an error for fisheye and equirectangular cameras.

### Parallelization

`from_cameras` is embarrassingly parallel — each output pixel is independent. The
implementation uses `rayon` to parallelize over rows, as the batch operations in
`camera/distortion.rs` do.

A row pass goes to the pool only when the caller is not itself a rayon worker
and the destination has more pixels than that pass's threshold
(`parallelize_rows` and the `REMAP_PAR_MIN_PIXELS`, `SVD_PAR_MIN_PIXELS` and
`MAP_PAR_MIN_PIXELS` constants in
[warp_map.rs](../../../crates/sfmtool-core/src/camera/warp_map.rs)). Both
conditions are needed:

- **Enough work to pay for the pool.** The threshold is per pass because the
  cost of waking the pool, about 200 µs before the first row runs when its
  threads have gone to sleep, is the same for every pass while the per-pixel
  work differs about tenfold (table below).
- **No nesting.** Every patch kernel (normal refinement, keypoint localization,
  sub-pixel refinement, view selection) renders its tiles from inside a
  `par_iter` over patches that already keeps the pool busy, so a nested
  `par_iter` over a tile's short rows competes for the same threads rather than
  adding throughput. The pixel threshold alone does not catch this: the
  localizer's search cache, `48×48 = 2304` px at the defaults, is over the
  remap threshold. Before this check (#241), that tile's `compute_svd` took
  about 9900 µs a call against about 130 µs of serial work.

| Pass | Serial cost per pixel | Parallel above |
|------|-----------------------|----------------|
| Coordinate rows (`from_cameras` and the pose constructors) and `compute_jacobians` | about 0.006 µs for a perspective pair | 65536 px (`256²`) |
| `compute_svd` (a central-difference Jacobian and a closed-form 2×2 SVD per pixel) | about 0.016 µs | 16384 px (`128²`) |
| Remaps (`remap_bilinear`, `_mip`, `_aniso` and the gradient forms; several source texels per pixel) | about 0.03–0.05 µs | 2048 px |

The SVD and coordinate-row thresholds were measured for #1017 (2026-10-22;
the machine is not recorded), calling from a plain thread with the pool idle
between calls, and each is set where the parallel pass starts to pay. The
parallel SVD is slower than the serial loop at 16384 px and faster from about
25600 px (`160²`) on; at 2500 px, the localizer's context tile under the
bench's widened search, it takes about 230 µs against 45 µs serially. The
parallel coordinate rows and Jacobians are slower or no faster up to about
65536 px. The remap threshold is older and was kept at 2048 px: a remap's
per-pixel work pays for the pool from a few thousand pixels on, while for the
`R×R` tiles of patch-normal refinement the pool costs about ten times the row
work itself.

Each parallel pass writes each row's slots of buffers allocated up front, with
the same per-pixel work as the serial loop, so the two give bit-identical
results. `from_patch` projects its grid serially in every case.

### Fisheye and the `ray_to_pixel` Gap

For fisheye undistortion, pixels near the image boundary may map to very large
image-plane coordinates (approaching infinity at 90° incidence). `project(x, y)`
takes canonical image-plane coordinates `x = X/(−Z)`, `y = Y/(−Z)`, and
`|(x, y)|` is `tan(theta)` — infinite at 90° and undefined beyond. Similarly,
`unproject` returns image-plane coords that blow up for wide-angle fisheye.

`pixel_to_ray` avoids this in the inverse direction: it recovers the incidence
angle `theta` directly and builds a canonical unit ray as
`[sin(theta) * x/r, −sin(theta) * y/r, −cos(theta)]` (where `(x, y)` are the
y-down image-plane coordinates), sidestepping `tan(theta)`.

The forward direction — ray to pixel — is what the warp map needs: for each
destination pixel, we call `pixel_to_ray` on the destination camera to get a
ray, then project that ray into the source camera to get the source pixel
coordinates. `pixel_to_ray` returns `None` for a pixel no ray projects to,
past the reach of an `SFMTOOL_FISHEYE` spline
([sfmtool-fisheye-kernels.md](sfmtool-fisheye-kernels.md#reach)),
`f·π` from the principal point of a `SIMPLE_FISHEYE` camera, or outside the
ellipse of half-axes `fx·π` and `fy·π` around that of a `FISHEYE` one, and the
warp map leaves such a destination pixel `NaN`, as it does one whose ray the
source does not see.

**The `ray_to_pixel` method**

```rust
impl CameraIntrinsics {
    /// Project a unit ray direction in (canonical, −Z-forward) camera space
    /// to pixel coordinates.
    ///
    /// For perspective models, equivalent to `project(rx/−rz, ry/−rz)`
    /// (`project` takes canonical y-up image-plane coordinates and makes the
    /// S-flip into the kernels' y-down optical frame itself), but
    /// for fisheye models computes the distorted coordinates directly from
    /// the incidence angle `theta = atan2(sqrt(rx² + ry²), −rz)` off the −Z
    /// optical axis, avoiding the `tan(theta)` singularity. This is the true
    /// inverse of `pixel_to_ray`.
    ///
    /// Returns `None` if the ray falls outside the model's domain (below).
    pub fn ray_to_pixel(&self, ray: [f64; 3]) -> Option<(f64, f64)>;

    /// Batch version.
    pub fn ray_to_pixel_batch(&self, rays: &[[f64; 3]]) -> Vec<Option<[f64; 2]>>;

    /// Grid version: project an affine grid of camera-frame rays
    /// (`origin + col·col_step + row·row_step`) to interleaved (sx, sy), with
    /// `(NaN, NaN)` for invalid nodes. Exact for perspective models; bounded
    /// coarse-grid interpolation for fisheye/equirectangular. See
    /// [ray-grid-projection.md](ray-grid-projection.md).
    pub fn ray_to_pixel_grid(
        &self,
        origin: [f64; 3], col_step: [f64; 3], row_step: [f64; 3],
        cols: u32, rows: u32, out: &mut [f32],
    );

    /// Project the homogeneous world point `(xyz, w)` at `cam_from_world`
    /// with no test against the image's bounds: `w = 1` a finite point,
    /// `w = 0` a direction, rotated into the camera frame without the
    /// translation. `None` for a perspective model where the camera-frame
    /// `z >= 0` (the camera looks along −Z), and for a ray-path model only
    /// outside its domain, since it images past 90° off the axis.
    pub fn project_homogeneous(
        &self,
        cam_from_world: &RigidTransform,
        xyz: Vector3<f64>,
        w: f64,
    ) -> Option<[f64; 2]>;
}
```

`project_homogeneous` is the world-to-pixel projection that the keypoint
localizer, the bench's steps, the patch-tile Jacobian
(`warp_map::patch_grid_jacobian`) and the viewer share. It skips the frame test
because a reprojection a pixel outside the frame is a small error, not a missing
measurement, and a tile partly off the photograph still has a geometry.

```rust
impl WarpMap {
    /// A `resolution × resolution` map over an oriented patch: each pixel is
    /// where its point on the patch's square projects into `camera`.
    pub fn from_patch(
        patch: &OrientedPatch,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        resolution: u32,
    ) -> Self;

    /// The same through a measured patch surface: each point moved along the
    /// patch normal by the surface's height there, and `(NaN, NaN)` off the
    /// surface. `None`, or a flat surface, gives `from_patch`'s map.
    pub fn from_patch_surface(
        patch: &OrientedPatch,
        surface: Option<&PatchSurfaceHeights>,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        resolution: u32,
    ) -> Self;
}
```

See [../patch/patch-cloud.md](../patch/patch-cloud.md) for the patch frame
and the surface.

`WarpMap::from_patch` builds its grid through `ray_to_pixel_grid`: it forms the
affine ray basis from the patch plane + pose (model-free, infinity-aware) and the
camera owns the projection. See
[ray-grid-projection.md](ray-grid-projection.md) for the seam and the bound on the
coarse-grid path.

For perspective models, `ray_to_pixel` maps the canonical ray through `S`
into the optical frame, divides by the (positive) forward component and
applies the model's `distort()` and the focal length and principal point. For
fisheye models, it computes:

```
theta = atan2(sqrt(rx² + ry²), -rz)   // incidence angle off the −Z optical axis
r_xy = sqrt(rx² + ry²)
(dx, dy) = (rx / r_xy, -ry / r_xy)    // unit direction in the y-down image plane
```

Then applies the fisheye distortion polynomial in theta-space to get `theta_d`,
and produces distorted image-plane coords as `(theta_d * dx, theta_d * dy)` before
applying focal length and principal point. This is the forward path of
`distort_*_fisheye()`, entered from `theta` directly instead of from
`tan(theta)`, so angles beyond 90° project too.

**The domain.** `ray_to_pixel` returns `None` (`CameraModel::distort_ray` in
[distortion.rs](../../../crates/sfmtool-core/src/camera/distortion.rs)):

- for a perspective model (PINHOLE, SIMPLE_PINHOLE, SIMPLE_RADIAL, RADIAL,
  OPENCV, FULL_OPENCV, SFMTOOL_PINHOLE), where the ray is not in front of the
  camera (`theta >= pi/2`), and where its image-plane point lies past the
  distortion's principal monotonic branch, beyond which the forward map folds
  and would put the ray at a second, wrong pixel inside the image;
- for OPENCV_FISHEYE, SIMPLE_RADIAL_FISHEYE, RADIAL_FISHEYE and a live
  SFMTOOL_FISHEYE spline, only where `theta_d <= 0` at a positive `theta`, the
  fold of the polynomial or spline, which for a wide-angle lens may be well
  beyond 90°;
- never for SIMPLE_FISHEYE, FISHEYE, an inactive SFMTOOL_FISHEYE spline, the two
  thin-prism fisheye models and EQUIRECTANGULAR.

A camera with a rolling-shutter step (SFMTOOL_PINHOLE only) applies the step
after the model's projection and has the same domain.

### Equirectangular Camera Model

The `Equirectangular` variant of the `CameraModel` enum provides a natural
target for panoramic output and a lossless representation of full-sphere imagery.
Unlike pinhole projection, equirectangular can represent the full 360° x 180°
field of view without singularities — making it the right output format when
undistorting wide-angle fisheye cameras.

Equirectangular projection maps longitude and latitude linearly to pixel
coordinates. It fits the same `pixel_to_ray` / `ray_to_pixel` framework as
fisheye models. The variant has no parameters: a camera of it is always the full
360° x 180° sphere, and the image size that `CameraIntrinsics` holds sets its
scale and centre. No camera of it covers part of the sphere, so no value can
disagree with the image size. It is COLMAP's `EQUIRECTANGULAR`
([colmap-interop.md](../../formats/colmap-interop.md#camera-models)).

`CameraIntrinsics::focal_lengths()` gives its angular scales in pixels per radian
and `principal_point()` the image centre, which is where the ray straight ahead
lands:

```
fx = width / (2 * pi)     cx = width / 2
fy = height / pi          cy = height / 2
```

A caller that asks a camera for its scale, such as the bench's pixel-to-angle
readings, so needs no case for it. Because those values follow from the size, a
camera of the model has nothing to release or adjust: `with_focal`,
`with_principal_point` and `scaled` change none of them but through the size,
`check_adjustment` refuses a focal scale or principal-point offset, and the
bundle adjustment holds the camera. Code that needs a lens refuses it: a refit
in either direction, a view frustum, a fundamental matrix, a best-fit pinhole.

**`ray_to_pixel`:**
```
longitude = atan2(rx, -rz)           # 0 straight ahead (along −Z)
latitude  = asin(clamp(ry / |ray|, -1, 1))   # positive = up (+Y)
u = fx * longitude + cx
v = fy * (-latitude) + cy
```

Note the negated latitude: `v` increases downward while latitude increases upward.
The forward direction (`ray_to_pixel`) is always valid — every ray maps to a pixel
(returns `Some` for all non-zero rays). This makes equirectangular ideal as an
output format: no pixels are wasted on out-of-bounds regions.

At a pole, straight up or down, the longitude is undefined and every pixel of the
top or bottom row is the same direction: the projection gives the row exactly and
some column in it. The left and right edges are both longitude ±180°, the
**seam** straight behind the camera, so two pixels beside it can be nearly the
image width apart and nearly the same direction. `CameraIntrinsics::pixel_offset`
is the offset between two pixels that takes `x` the shorter way round, which
every reprojection residual outside the bundle adjustment and every size of a
projected patch uses. `CameraIntrinsics::pixel_beside` is a pixel on the same side
of the seam as another, up to a width outside the image, which keeps an outline or
a box across the seam in one piece.

**`pixel_to_ray`:**
```
longitude = (u - cx) / fx
latitude  = -(v - cy) / fy
ray = [sin(longitude) * cos(latitude), sin(latitude), -cos(longitude) * cos(latitude)]
```

**Distortion:** `distort()` and `undistort()` are identity operations (no
distortion coefficients). `has_distortion()` returns false.

### Warp Map Pipeline

The warp map construction chooses between two code paths based on whether either
camera is a fisheye model:

**Perspective-to-perspective (both cameras are non-fisheye):**

```
For each destination pixel (u_dst, v_dst):
  (x, y) = dst_camera.unproject(u_dst, v_dst)
  (u_src, v_src) = src_camera.project(x, y)
```

This is the fast path. `unproject` removes the destination distortion to get
image-plane coordinates, and `project` applies the source distortion directly.
No trigonometry beyond what the distortion models themselves need. This covers
the common case of converting between perspective camera models (PINHOLE, OPENCV,
RADIAL, etc.).

**Any fisheye or equirectangular camera involved:**

```
For each destination pixel (u_dst, v_dst):
  ray = dst_camera.pixel_to_ray(u_dst, v_dst)
  (u_src, v_src) = src_camera.ray_to_pixel(ray)  // None → NaN in map
```

The ray path avoids the `tan(theta)` singularity that makes image-plane coordinates
unusable at wide angles. It adds an `atan2` → `tan` round-trip compared to the
direct path, but this is necessary for correctness when either camera has FOV
approaching or exceeding 180°.

The path is selected by checking whether either camera uses a non-perspective
projection (fisheye or equirectangular). Source coordinates that fall outside the source image bounds or where
`ray_to_pixel` returns `None` are stored as NaN so the resampler can skip them.

## Image Resampling

### Bilinear Interpolation

The optical flow module's `sample_bilinear` reads a `GrayImage` (f32, single
channel). Image warping reads the multi-channel `u8` images the rest of the
pipeline uses.

```rust
/// A multi-channel image stored as packed u8 values.
///
/// Supports 1 (gray), 3 (RGB), or 4 (RGBA) channels. At least 1 pixel on each
/// side and at least 1 channel.
pub struct ImageU8 {
    width: u32,
    height: u32,
    channels: u32,
    /// Row-major, channels interleaved. Length = width * height * channels.
    data: Vec<u8>,
}
```

The resampling function:

```rust
/// Apply a warp map to an image using bilinear interpolation.
///
/// For each pixel (col, row) in the output:
///   1. Look up source coordinates (sx, sy) from the warp map
///   2. If (sx, sy) is valid (not NaN), bilinearly interpolate from the source image
///   3. If invalid, write zero (black)
///
/// The output image has the same dimensions as the warp map and the same
/// number of channels as the input image.
pub fn remap_bilinear(src: &ImageU8, map: &WarpMap) -> ImageU8;
```

Bilinear interpolation on `u8` data:
- Computes in `f32` and rounds to the nearest `u8` at the end
- Parallelizes over rows with `rayon` (§ "Parallelization")
- Clamps each of the four taps to the image (as `sample_bilinear` in the
  optical flow module does)
- **Computes the corner geometry once per pixel, not once per channel.** The
  half-pixel offset, `floor`/`clamp` edge handling, and stride index depend only
  on `(sx, sy)`, so for a 3-channel (RGB) source they are identical across
  channels. A per-channel sampler re-derives them 3× per pixel; a channel-batched
  gather (`bilinear_all`: the four corner base indices and blend weights, then
  `data[idx[k] + ch]` per channel) does the address math once and only varies the
  fetch. The batched gather keeps the per-channel path's multiply/add order, so
  its output is **bit-identical** to it (tests
  `sample_bilinear_u8_all_matches_per_channel` and
  `sample_bilinear_with_grad_u8_all_matches_per_channel`). The single cell
  helper (`bilinear_cell`, the `x − 0.5` convention, the `floor` and the
  fractions) and the level's tap read (`LevelTexels::with_cell`, the clamp and
  the stride) also back the value+gradient sampler used by keypoint-subpixel
  refinement (`remap_bilinear_with_grad`), so both the value and gradient
  batched gathers stay in lockstep with the per-channel path.
- **Reads any pyramid at full-level coordinates.** A pyramid may hold only a
  rectangle of a level (`ImageU8Pyramid::from_regions`), with its origin in the
  full level; every sampler, the AVX2 anisotropic kernel included, subtracts
  the origin from its integer tap addresses after the `floor` and reads the
  held rectangle, so where the rectangle holds every tap the values are the
  whole level's, bit for bit. The same per-pixel code also reads a
  photograph's tiles. See [view-region-pyramids.md](view-region-pyramids.md).

Opt-in sampler counters live in `camera::remap::prof` (gated on
[`SFMTOOL_PROFILE`](../README.md#phase-timing-with-sfmtool_profile)).

### Anisotropic Filtering

When the distortion field compresses regions of the source image — common at the
periphery of barrel-distorted images being undistorted — bilinear interpolation
undersamples and produces aliasing. The compression is often anisotropic: fisheye
undistortion compresses heavily in the radial direction while the tangential direction
stays close to 1:1. An isotropic approach (e.g. selecting a pyramid level
based on `sqrt(|det(J)|)`) would over-blur the tangential direction to adequately
filter the radial direction.

#### GPU-Style Anisotropic Filtering

The sampling strategy follows the same principle as GPU hardware anisotropic texture
filtering, using the precomputed SVD data from `WarpMapSvd`:

1. **Look up the precomputed SVD** — `sigma_major`, `sigma_minor`, and
   `source_major_dir`, a direction in the source image, for this pixel.
2. **Select the pyramid level** based on `sigma_minor` (the minor singular value).
   This is the pre-filtering level that prevents aliasing along the *narrow* axis
   of the elliptical footprint: `level = log2(sigma_minor)`, clamped to `[0, max_level]`.
3. **Sample multiple points along the major axis.** The number of samples is the
   anisotropy ratio `N = ceil(sigma_major / sigma_minor)`, capped at a maximum
   (e.g. 16). The samples are evenly spaced over one destination pixel along
   the destination direction `v` that compresses most, which in source
   coordinates is a line of length `sigma_major` along `source_major_dir`
   (`J·v = sigma_major·u`), and bilinearly sampled from the selected pyramid
   level.
4. **Average the samples.** The output pixel value is the mean of the N samples.

When `sigma_major <= 1` (no compression in any direction), this reduces to a single
bilinear sample from the base level — the same as `remap_bilinear`.

```
For each destination pixel (col, row):
  (sigma_major, sigma_minor, source_major_dir) = svd.get(col, row)

  level_f = log2(max(1, sigma_minor))
  level_lo = floor(level_f)
  level_hi = level_lo + 1
  frac = level_f - level_lo                // fractional part for trilinear blend

  N = min(max_aniso, ceil(sigma_major / max(1, sigma_minor)))

  sum_lo = 0, sum_hi = 0
  for i in 0..N:
    t = (i + 0.5) / N - 0.5               // offset along major axis [-0.5, 0.5)
    (sx, sy) = map.get(col, row) + t * sigma_major * source_major_dir
    sum_lo += sample_bilinear(pyramid[level_lo], sx / 2^level_lo, sy / 2^level_lo)
    sum_hi += sample_bilinear(pyramid[level_hi], sx / 2^level_hi, sy / 2^level_hi)

  output[col, row] = lerp(sum_lo / N, sum_hi / N, frac)
```

This correctly handles the common distortion pattern: at the periphery of a fisheye
undistortion, the radial direction (major axis) may compress 4-8x while the tangential
direction (minor axis) stays near 1:1. The pyramid pre-filters at roughly 1:1 scale
(level 0), and 4-8 samples along the radial direction integrate over the compressed
region — no tangential over-blur.

#### API

```rust
/// Apply a warp map with anisotropic filtering.
///
/// Builds a box-filtered pyramid of the source image. For each output pixel,
/// reads the precomputed SVD, selects the pyramid level from the minor
/// singular value, and takes multiple trilinearly-blended samples along
/// the major axis direction. Falls back to a single bilinear sample where
/// the mapping is non-compressive.
///
/// `max_anisotropy` caps the number of samples along the major axis (default 16).
/// `gamma` is the transfer function the pyramid's levels are averaged through.
pub fn remap_aniso(src: &ImageU8, map: &WarpMap, max_anisotropy: u32, gamma: Gamma)
    -> Result<ImageU8, RemapError>;

pub enum RemapError {
    NoSvd,             // `map.compute_svd()` has not been called
    ZeroMaxAnisotropy, // a cap of 0 allows no sample; the fewest is 1
}
```

`remap_aniso_with_pyramid`, which takes a prebuilt pyramid, and the
value+gradient twins `remap_aniso_with_grad[_into]` return the same errors.
`max_anisotropy` is a count of samples, so 0 is refused rather than read as 1:
the Python binding raises it as `ValueError`.

#### Single-Tap Mip Sampling

`remap_bilinear_mip(pyramid, map)` (and its value+gradient twin
`remap_bilinear_mip_with_grad[_into]`) is the middle point between
`remap_bilinear` and the anisotropic path: per output pixel it selects the
pyramid level nearest the warp's local compression —
`level = round(log2(max(sigma_major, 1)))`, clamped to the built levels — and
takes a single bilinear sample there at `(x / 2^level, y / 2^level)`. The
level comes from `sampler::bilinear_mip_level`, the same function the sampler
rule in § "Choosing the sampler per view" predicts the level with, evaluated
in `f64` on the map's `f32` singular value; in `f64` the rounding is exact for
every `f32` input, where an `f32` `log2` would round up at a few values just
below each boundary `2^(k + ½)`. Using
`sigma_major` (the larger singular value, the GL texture-LOD convention) means
the chosen level never aliases in any direction; on anisotropic footprints it
over-blurs the minor axis, which remains `remap_aniso`'s job. Use it where a
warp compresses the source (e.g. cross-scale patch renders) but the multi-tap
anisotropic cost is not warranted: aliasing stays bounded at ≈ bilinear cost.
Like the anisotropic path it requires `map.compute_svd()` first, and returns
`RemapError::NoSvd` without it; on a
non-compressive map the output is bit-identical to `remap_bilinear`. The
gradient twin returns `(∂I/∂x, ∂I/∂y)` rescaled to full-resolution source-pixel
coords (a level-`l` bilinear gradient is per level-pixel, so it is divided by
`2^l`).

The patch kernels choose between this path and the anisotropic one per view,
by the rule in § "Choosing the sampler per view".

#### Pyramid Construction

The pyramid for `ImageU8` (`ImageU8Pyramid`) is built by repeated 2×2
box-filter downsample-by-2 (`ImageU8::downsample_2x`): each pixel of a level is
the mean light of four pixels of the level below, channel by channel (§
"Averaging in linear light"), and an odd last row or column is dropped. There
is no Gaussian blur. This is a separate implementation from the optical flow
`ImagePyramid` (which operates on `GrayImage`, f32 single-channel). A
photograph's pyramid has `ImageU8Pyramid::full_levels(width, height)` levels,
`floor(log2(min(width, height))) + 1`, every level with both sides at least one
pixel, down to one pixel on the short side: 12 for 3840×2160, 9 for 270×480,
and 1 for a photograph one pixel wide or high. Every pyramid built
from a photograph for the kernels has that depth, whether the photograph cache
built it (SfM Explorer, `sfm web-export`) or a command or binding did, so a
kernel clamps its level at the top only where a view shrinks the whole
photograph to about one pixel.

`ImageU8Pyramid::build(image, num_levels, gamma)` copies the image to level 0, and
`ImageU8Pyramid::from_image(image, num_levels, gamma)` takes it over as level 0; both
stop early where a level would be less than one pixel on a side, and both
return `ImageU8PyramidError::NoLevels` for `num_levels` 0, since a pyramid
holds at least the image itself.

This filtering is primarily useful for undistorting fisheye images where the
periphery represents a much larger field of view per pixel than the center. For
standard perspective cameras with mild radial distortion, `remap_bilinear` alone
is usually sufficient.

#### Averaging in linear light

A stored 8-bit value is not proportional to light: it is the light through a
transfer function, which gives dark tones more of the 256 codes. A camera
farther away averages the light a surface sends to one of its pixels, so a
reduced level that stands for that view is averaged the same way. The mean of
the stored values is darker wherever the four differ, since the transfer
function from light to stored value is concave: four pixels, two black and two
white, hold half the light of white, which sRGB stores as 188, where the mean
of the stored values is 128. A comparison of a near view's reduced level with
a far view's sharp one would read that difference as a change in the surface.

```rust
/// sRGB, or the power law `light = stored^power`.
pub struct Gamma(/* … */);
impl Gamma {
    pub const SRGB: Self;
    pub const MIN_POWER: f64; // 1
    pub const MAX_POWER: f64; // 3
    /// `None` for a power outside `MIN_POWER ..= MAX_POWER`.
    pub fn power(power: f64) -> Option<Self>;
    pub fn as_power(&self) -> Option<f64>; // None for sRGB
}
impl Display for Gamma; // "sRGB", "2.2", "2": one spelling for each gamma

impl ImageU8 {
    /// `None` for an image 1 pixel wide or high.
    pub fn downsample_2x(&self, gamma: Gamma) -> Option<Self>;
}
```

```rust
let half = checkerboard.downsample_2x(Gamma::SRGB).unwrap();
```

[camera/image/gamma.rs](../../../crates/sfmtool-core/src/camera/image/gamma.rs)
holds the type and the average. Every function that makes a level takes the
gamma as an argument with no default, so a caller has to say which one its
image is stored through. A photograph of a workspace has the `gamma` of the
workspace's `mipmap_options`
([mipmaps.md § "The workspace setting"](mipmaps.md#the-workspace-setting)),
in core and out of core, and when `sfm undistort` warps it; a photograph in no
workspace is averaged through sRGB. An array a Python binding is handed names
no workspace: `WarpMap.remap_aniso` takes its `gamma`, `"sRGB"` by default, and
the other bindings average it through sRGB.

- **The powers accepted are 1 to 3.** 1 averages the stored values as they
  are. No image is stored through a power below 1, and such a number is most
  likely the inverse, 0.45 for 1/2.2. The largest a video standard names is
  2.8, in ITU-R BT.470.
- **Alpha is averaged as stored.** The fourth channel of a 4-channel image is
  a coverage, not light, so its reduced value is the rounded mean of the four.
  Every other channel, the one of a grey image included, is light.
- **Rounding.** The result is the stored value nearest the mean light, "near"
  measured in stored values: the code changes at the light of `code + 1/2`.
  So four equal pixels give their own value at every gamma, and an area of one
  value keeps it at every level. At power 1 the average is the integer mean
  with an exact half rounded up.
- **The cost is table lookups.** The light of each of the 256 stored values is
  a table, and the sum of four is stored through a table indexed by the
  exponent and the first 8 mantissa bits of the sum, then one comparison with
  the next code's threshold. A table indexed evenly in light would need far
  more entries, since sRGB's darkest codes are 1/3295 of the light apart. A
  bucket of the floating-point index is 1/256 of its value wide at most, and
  consecutive thresholds are farther apart than that for sRGB and for every
  power accepted, so one comparison is enough.
- **The sum is exact.** The light of a value is computed to `f32` precision,
  far finer than the 4e-3 of itself between thresholds, and four of them are
  summed in `f64`, which holds the sum without rounding. A sum in `f32` rounds
  by the order of its terms, and a sum beside a threshold would then give a
  photograph and its copy turned by 90° levels one grey level apart.

### Choosing the sampler per view

A patch kernel renders each view of a point into the point's `R×R` grid, and
the sampler decides how much of the photograph's detail reaches the tile.
`BilinearMip` reads one mip level for both axes, chosen by the more compressed
one, so a view that sees the patch at an angle, or through a distorting lens,
loses the detail it holds along its less compressed axis before anything reads
the tile. The anisotropic sampler keeps that detail. The **sampler rule**
renders each view with the anisotropic sampler where the single level would
read the less compressed axis too coarsely, and with `BilinearMip` everywhere
else, so every kernel that renders the same observation renders it with the
same sampler.

#### Interface

[camera/sampler.rs](../../../crates/sfmtool-core/src/camera/sampler.rs) holds
the `Sampler` enum (`Bilinear`, `BilinearMip`, `Anisotropic`), the rule and
the one render dispatch every patch kernel goes through.

```rust
pub enum SamplerChoice {
    Fixed(Sampler),                              // every view, one sampler
    PerView { anisotropic_threshold: f64 },      // the rule, with its threshold `a`
}
impl Default for SamplerChoice { /* PerView at DEFAULT_ANISOTROPIC_THRESHOLD = 1.5 */ }

impl SamplerChoice {
    pub fn for_observation(self, patch: &OrientedPatch, camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform, keypoint: Option<[f64; 2]>, resolution: u32) -> Sampler;
    // the same, for a render through a measured patch surface
    pub fn for_observation_on_surface(self, patch: &OrientedPatch,
        surface: Option<&PatchSurfaceHeights>, /* camera, pose, keypoint, resolution */) -> Sampler;
    pub fn for_patch_frame(self, patch_frame: &OrientedPatch, /* camera, pose, resolution */) -> Sampler;
    pub fn for_jacobian(self, jacobian: Option<[[f64; 2]; 2]>) -> Sampler;
    pub fn for_singular_values(self, singular_values: Option<[f64; 2]>) -> Sampler;
}

pub fn rule_sampler(singular_values: [f64; 2], threshold: f64) -> Sampler;
pub fn minor_axis_loss(singular_values: [f64; 2]) -> f64;      // L
pub fn render_tile(pyramid: &ImageU8Pyramid, map: &mut WarpMap, sampler: Sampler) -> ImageU8;
pub fn render_tile_with_grad_into(/* … */);
pub fn render_tiles(pyramids: &[&ImageU8Pyramid], maps: &mut [WarpMap],
    samplers: &[Sampler], progress: &Progress<'_>) -> Vec<ImageU8>;
```

```rust
let choice = SamplerChoice::default();
let sampler = choice.for_observation(&patch, view.camera, view.cam_from_world, Some(keypoint), 24);
// The tile itself, rendered through the patch re-anchored on the keypoint.
let anchored = patch
    .anchored_at_keypoint(view.camera, view.cam_from_world, keypoint)
    .unwrap_or_else(|| patch.clone());
let mut map = WarpMap::from_patch(&anchored, view.camera, view.cam_from_world, 24);
let tile = render_tile(view.pyramid, &mut map, sampler);
```

Every sampler reads the pyramid it is given. A kernel reads a photograph
through the render entry points, which hand the samplers a view-region
pyramid holding only the region of each level the render reads, or read its
taps through the photograph's tiles, with the same values
([view-region-pyramids.md](view-region-pyramids.md)).

- **Why a choice rather than a sampler.** Every patch kernel's parameters
  (`ViewSelectParams`, `KeypointLocalizeParams`,
  `KeypointSubpixelParams`, `MemberCoherenceParams`) carry a `SamplerChoice`,
  the rule by default. `Fixed` keeps one sampler for every view, for comparison
  runs and for a caller that needs one; `Sampler::X.into()` gives it. The
  bindings and the command line spell the rule `per_view` beside the three
  sampler names.
- **Why one patch frame.** `for_observation` reads the rule from the patch
  re-anchored on the observation's keypoint
  (`OrientedPatch::anchored_at_keypoint`), at the patch resolution `R`, as the
  stored frame has it. The kernels render through frames of their own: the
  localizer a context tile wider than `R` and centred on the projection, the
  sub-pixel refiner a tile padded for its drift, and the refiners an
  orthonormal frame rebuilt around the stored `v` axis, which differs from the
  stored one where the stored axes are not perpendicular. Reading the rule from
  any of those would let two kernels choose differently for one observation,
  so none of them does. The bench's evaluation, Track View
  (`PatchJacobian::sampler`) and the MCP fields read the same Jacobian
  (`patch_grid_jacobian` of the anchored patch at `R`), and Track View and the
  MCP fields apply the bench evaluation's own `SamplerChoice`
  (`EvaluateOptions::localize.sampler`), so they show the sampler the bench
  used.
- **Through a measured patch surface.** A render through a measured patch
  surface (`WarpMap::from_patch_surface`) chooses with
  `for_observation_on_surface`, which reads the Jacobian of the map through
  the surface at the tile's centre (`patch_surface_grid_jacobian`) on the same
  anchored patch, so the choice is read from the map the tile is rendered
  through. The tiles through a surface do: an observation's tile and the
  stored bitmap (`render_view_tile_on_surface`), member coherence's renders of
  a measured track's members, which give the reference-view rule its pair
  ZNCCs, the sub-pixel refiner's renders of a view it fits through the
  surface, and Track View's tile of a row that follows the surface, whose
  *Zoom* column and the MCP fields then read the Jacobian through the surface
  too. With no surface, or a flat one, the Jacobian is `patch_grid_jacobian`'s
  and the choice is `for_observation`'s, so a flat or unmeasured point
  chooses as it does without surfaces. The localizer renders flat and
  chooses flat
  ([../patch/keypoint-subpixel-refinement.md § The split with the localizer](../patch/keypoint-subpixel-refinement.md#the-split-with-the-localizer)).
- **Which keypoint.** Each kernel reads the rule at the keypoint it starts
  from: the stored bitmap's render, the member gates and view selection's track views at the
  stored keypoint, the bench and the localizer at the seed of the round, the
  sub-pixel refiner at the seed the localizer hands it, and view selection's
  candidates, which have no keypoint, at the projection. Within one pipeline
  run these differ by the localizer's and the refiner's shifts, a few pixels,
  which change the Jacobian by a small fraction. Two kernels can therefore
  choose differently for one observation only when its `L` lies within that
  fraction of `a`, or its `σ_major` within it of a level boundary
  `2^(l + 0.5)`, where `L` doubles. Reading every kernel's choice at one
  keypoint would mean carrying that keypoint through each kernel beside the one
  it renders at, and a kernel that has moved a view should render it as it now
  sits, so the choice is read where each kernel starts.
- **Why a kernel that iterates chooses once.** The localizer and the
  sub-pixel refiner choose once per view, at its seed keypoint, since their
  tiles only slide in the patch's plane.
- **Timing.** `render_tiles` renders a multi-view stack grouped by sampler, and
  each group runs in a `Progress::detail_phase` named `render bilinear`,
  `render bilinear_mip` or `render anisotropic` whose note gives the number of
  views; the single-view kernels open the same phases per render
  (`render_phase`). The phases record only under `Progress::detailed(true)`.
  The batches that render views
  (`select_patch_cloud_views`, `localize_patch_cloud_keypoints`,
  `refine_patch_cloud_keypoints`, `validate_patch_cloud_member_coherence` and
  `render_patch_cloud_bitmaps`) take a `&Progress`, count `patches`, poll for
  cancellation before each patch and return their cancelled error when it is
  set (`PhotographReadError::Cancelled`, or `CloudRenderError::Cancelled` for
  the bitmaps), rather than the patches they finished. The bench's `evaluate` and `fit` work on one track; they take a
  `&Progress` too, open the same detail phases and return
  `EvaluateError::Cancelled` / `FitError::Cancelled`.

#### The footprint, and what `BilinearMip` loses

The Jacobian of the patch grid's map into the photograph at the tile's centre
has singular values `σ_major ≥ σ_minor`, in photograph px per grid px.
`BilinearMip` reads level `l = round(log2 max(σ_major, 1))`, whose pixels are
`2^l` photograph pixels wide, so one sample spans `φ_a = max(2^l, 1) / σ_a`
grid px along each singular direction. The view's **footprint**
`φ_v = max(φ_major, φ_minor, 1)` is the scale in grid px below which its tile
holds no detail. A view that shrinks the photograph equally on both axes is
read at the level that matches, so its footprint stays between 1 and √2
however far away it is; a view that magnifies the photograph has a footprint
equal to its zoom. Under the anisotropic sampler the footprint is close to
`max(1, 1/σ_a)` per axis, since it takes the level from `σ_minor` and several
samples along the major axis.

The loss along the minor axis is

```
L = 2^l / max(σ_minor, 1)
```

how much coarser `BilinearMip` reads that axis than its own compression needs.
A minor axis that magnifies the photograph (`σ_minor < 1`) can only lose detail
down to one photograph pixel, hence the floor.

`l` here is not clamped to the pyramid's depth, although `BilinearMip` clamps
it to the top level `K` it has. Past `σ_major = 2^(K − 0.5)` the minor axis is
read at `2^K / max(σ_minor, 1)`, less than `L`, and the major axis aliases by
`σ_major / 2^K` instead. The rule reads `L` unclamped: the anisotropic sampler
is the better of the two there too, since its samples along the major axis
reduce that aliasing, and the rule judges a view by its Jacobian alone, so it
chooses the same sampler for one observation in every kernel and caller
whatever pyramid it is handed. An infinite `σ_major`
gives an infinite `L`.

#### The rule

A view renders with `Anisotropic` when **`σ_major ≥ √2` and `L ≥ a`**, and with
`BilinearMip` otherwise (`rule_sampler`).

- Below `σ_major = √2` `BilinearMip` reads level 0 for both axes, and a view
  whose lower zoom is above about 0.71× loses nothing to it.
- `L` above 1 also arises from the level rounding alone: a view compressed
  alike on both axes reads `L` up to √2 just under a level boundary. `a` is
  above √2 so that those views stay on `BilinearMip`.
- A view with no Jacobian (its centre does not project) stays on `BilinearMip`.
- The cause of the anisotropy does not enter. A view near the edge of a fisheye
  image and a pinhole view of a patch at 70° with the same Jacobian render the
  same way.

#### How `a = 1.5` was set

The rule was compared against `BilinearMip` everywhere on eleven samples, with
a measurement harness that was written for this comparison and is not in the
repository: up to 400 points per sample, all their views, and 40 tracks of
each on the bench. The bench read pyramids of six levels for these
measurements. A pyramid of `full_levels` depth renders the same views except
where one shrinks the photograph past level 5: `BilinearMip` where
`σ_major ≥ 2^5.5`, about 45, and `Anisotropic` where `σ_minor > 32`. Two
samples are in the repository, the seoul_bull and
kerry_park ground truths in `test-data/images/`. The other nine are local
datasets that are not: a seed reconstruction of dino_dog_toy, two museum
captures (masks, a tree stump exhibit), a gallery sculpture, a mossy railing,
a distant badlands panorama, a 48-image fisheye rig (KerryPark480) and two
12-camera 360° rigs (OmniCoast, OmniTemple1). The 48-image fisheye rig's lenses carry extreme `k2`/`k3` terms and its data near
the edge of the image circle is unreliable, so its views near that edge say
little about the rule; the kerry_park ground truth is the fisheye sample to
read.

| Sample | views | moved at `a = 1.5` | self-similarity semi-major axis, moved views, p50 `BilinearMip` → `Anisotropic` (grid px) | moved view's ZNCC against the track's other views, mean change |
|---|---|---|---|---|
| seoul_bull | 1277 | 15.0% | 0.90 → 0.49 | −0.009 |
| kerry_park | 3767 | 6.6% | 0.86 → 0.47 | −0.005 |
| dino_dog_toy | 2371 | 31.2% | 1.32 → 1.09 | +0.012 |
| museum masks | 3325 | 19.9% | 1.71 → 1.57 | −0.002 |
| gallery sculpture | 1948 | 51.5% | 0.82 → 0.52 | −0.001 |
| tree stump | 3013 | 24.0% | 1.24 → 1.04 | −0.005 |
| fisheye rig | 4931 | 5.3% | 1.27 → 0.96 | −0.011 |
| 360° rig, coast | 4698 | 14.9% | 0.78 → 0.52 | −0.006 |
| 360° rig, temple | 6915 | 9.9% | 0.96 → 0.74 | −0.001 |
| badlands | 3398 | 31.2% | 1.48 → 0.75 | +0.059 |
| mossy railing | 2032 | 4.9% | 1.14 → 1.02 | −0.002 |

- **Every band of `L` above √2 sharpens the moved views.** Split by the views
  each step of the threshold adds, the mean shortening of the semi-major axis
  is 0.23–0.72 grid px for `L ≥ 2` (leaving out the mossy railing's three such views), 0.19–0.45 for `1.75 ≤ L < 2`, 0.11–0.33 for
  `1.5 ≤ L < 1.75` and 0.08–0.25 for `1.42 ≤ L < 1.5`, with the moved view's
  ZNCC against the others changing by under 0.015 on average in the two lower
  bands. `1.5` keeps the bands down to 1.5 and leaves a margin above the √2
  that rounding alone gives a view compressed alike on both axes.
- **The ZNCC drops slightly where the gain is largest.** A sharper tile carries
  detail the other views' tiles lack, which normalized correlation charges for
  (sharper-patch-bitmap draft, § "Why the mean is blurry"); for `L ≥ 2` the mean change of a
  moved view's ZNCC is between −0.018 and +0.014 on the other samples, and
  close to 0 below. On the badlands
  sample, whose far views compress the photograph 10 to 50 times along one
  axis, `BilinearMip` reads a level clamped at the top of the pyramid and
  aliases, and the anisotropic sampler raises the ZNCC by 0.059.
- **A view the rule leaves on `BilinearMip` renders the same tile, bit for
  bit**, so a point none of whose views moves keeps its bitmap. Measured on the
  fused mean the files stored when the rule was chosen, none of the 2,549 such points across
  the samples changed, and the fused bitmaps of the points with a moved view
  changed by a median mean absolute difference of 0.3–4.0 grey levels.
- **No bench verdict changes at the current bars** (in 0, out 0 over 3,828
  observations), at any of the thresholds 1.42, 1.5, 1.75 and 2. The number
  of points member coherence does not keep whole changes by 0 to 6 of 400 per
  sample, and view selection admits 0–3% fewer views.
- **The walk's direction matters to the tiles, little to the scores.** The
  samples along the major axis lie along `u`, the direction in the photograph
  the map compresses most. Walking along `v`, the grid direction that
  compresses most, read as a direction in the photograph, turns the walk from
  the footprint by the angle between the grid and the photograph: at the
  middle of the moved views' tiles a median of 3–28° per sample, 82° on the
  tree stump, and up to 88° at the 90th percentile. Rendered that way, the
  moved views' tiles differ from these by a median mean absolute difference of
  0.01–0.72 grey levels per sample (1.70 on the badlands), their
  self-similarity semi-major axis is longer by 0.00–0.02 grid px on average
  (0.06 on the badlands), and the mean ZNCC of a moved view against the
  track's other views, each rendered the same way, changes by under 0.001.
  The bands above read the same either way to within 0.09 grid px and 0.02
  ZNCC, and no bench verdict changes either way, so the choice of `a` does
  not depend on the direction.

#### Cost, and the AVX2 kernel

`remap_aniso_with_pyramid` has an AVX2 kernel
([camera/remap/aniso_avx2.rs](../../../crates/sfmtool-core/src/camera/remap/aniso_avx2.rs)),
chosen at run time with `is_x86_feature_detected!("avx2")`: eight output
pixels of a row at a time wherever they read the same two pyramid levels, each
lane with its own position, direction, sample count and level blend, and the
corners fetched with one 32-bit gather per corner for all channels. It does the
scalar path's `f32` operations in the same order, with no fused multiply-add,
so its output is identical to the scalar path's bit for bit
(`aniso_avx2_matches_scalar_bit_for_bit`, which also checks that the kernel
rendered groups), and the scalar path, which computes a sample's corner
geometry once for all channels, is identical to the per-channel algorithm for
any channel count (`aniso_scalar_matches_the_per_channel_reference`). The
kernel takes 1 to 4 channels; an image of more goes through the scalar path.
The value+gradient anisotropic sampler the sub-pixel refiner's tile reads has
no AVX2 kernel.

**Per render.** Each `R×R` tile was rendered on one thread, one render after
another, with a second local harness that is not in the repository either, at every view of every point of two
local samples (the gallery sculpture, 2,631 points, 12,844 views, and the
badlands panorama, 1,171 points, 9,951 views; `R = 24`, three renders per view
and sampler, the warp map built outside the timed call and its SVD inside it).
The process was held to one logical processor of a performance core: the
machine's CPU also has efficiency cores, on which the same renders take about
twice as long, and an unpinned thread can land on either. Mean µs per render,
averaged over two runs that agreed to within 8%:

| Render | gallery sculpture, moved views | badlands, moved views | badlands, unmoved views |
|---|---|---|---|
| `Bilinear` | 11 | 19 | 12 |
| `BilinearMip` | 31 | 29 | 31 |
| `Anisotropic`, AVX2 kernel | 20 | 45 | 21 |
| `Anisotropic`, scalar path | 56 | 120 | 56 |
| value+gradient `BilinearMip` | 32 | 30 | 31 |
| value+gradient `Anisotropic` (scalar) | 88 | 210 | 89 |

The SVD is about 8 µs of each render that reads it. With the AVX2 kernel an
anisotropic render costs 0.65 to 1.55 times a `BilinearMip` one: 0.65 on the
gallery sculpture's moved views, which take few samples, and 1.55 on the
badlands sample's, which compress the photograph 10 to 50 times along one axis
and take up to the full 16 samples.
On the scalar path it costs 1.8 to 4 times a `BilinearMip` render, and the
value+gradient anisotropic render 2.8 to 7 times. Timings taken inside the
batches' parallel loops, through detail phases reported to a shared sink, read
longer than these, because they include the contention of the loop and the
sink.

**Per batch.** Each batch ran on all 32 threads over the same points, five
times under `Fixed(BilinearMip)` and five times under the rule, alternating
which went first, after one run to warm up; the table gives the best time
under the rule over the best under `BilinearMip`. The rule moves 57% of the
gallery sculpture's views and 37% of the badlands panorama's over these whole
reconstructions, more than the 51.5% and 31.2% of the 400-point subsets in the
table above.

| Batch | gallery sculpture (two runs) | badlands |
|---|---|---|
| view selection | 1.06, 1.05 | 1.22 |
| localizer | 0.99, 1.00 | 1.08 |
| member coherence | 1.02, 1.00 | 1.19 |
| fuse (the fused-mean bitmap the files then stored) | 0.98, 0.82 | 1.24 |

The table leaves out a sixth batch measured then, a photometric normal
refinement the code no longer has (1.00 and 1.02 on the gallery sculpture,
1.03 on the badlands). The times of one batch spread by 2–42% over its five
runs, by 30% or more for the gallery sculpture's localizer and that normal
refinement in one run each, its fuse in the second run and the badlands'
normal refinement under the rule. The fuse's 0.82 therefore says only that the
two samplers are close there, since both do the same evaluations and renders per point. Run one after another on one
thread, view selection over the gallery sculpture takes 3.93 s and 4.11 s
under `BilinearMip` and 4.18 s and 4.24 s under the rule (best of five, two
runs; spread 8–21% within a run, since that thread was not held to one kind
of core). On the badlands sample the moved views' renders take most of their
samples, and every batch in the table is 8–24% slower there under the rule.
View selection scores the views the rule moves through its affine fast path
too ([patch-view-selection.md](../patch/patch-view-selection.md) § "Affine
candidate scoring").

**The bench's evaluation.** The bench evaluated the 40 tracks of each of the
eleven samples on one logical processor of a performance core, nine times
under each choice, alternating which went first. The best time under the rule
is 0.92 to 1.02 times the best under `BilinearMip`. One sample's runs spread
by 4% to several times their best, so the ratios say that the two are close,
not which is faster.

#### Storing what a render was made under

The rule reads only the zoom and `a`, so a stored reading needs no record of
its sampler: `sfm embed-patches` records `anisotropic_threshold` beside
`sampler` in the file's `tool_options`, and a reader that knows a render's zoom
works out its sampler. A `.sfmr` file that stores per-observation readings
records `a` the same way, as `anisotropic_threshold` in its
`observation_reading_options`
([sfmr-file-format.md § Observation readings](../../formats/sfmr-file-format.md#observation-readings-optional)).

## Python Bindings

`sfmtool.flow` binds the warp map as `WarpMap` and a prebuilt pyramid as
`ImagePyramid`:

```python
from sfmtool.flow import ImagePyramid, WarpMap

# Build a warp map that undistorts one camera's images
camera = reconstruction.cameras[0]
pinhole = camera.best_fit_inside_pinhole(camera.width, camera.height)
warp = WarpMap.from_cameras(src=camera, dst=pinhole)

# Access the raw map data as numpy arrays
map_x, map_y = warp.to_numpy()  # Each is (height, width) float32
same = WarpMap.from_numpy(map_x, map_y)

# Apply to an image (numpy u8 array, HxW or HxWxC)
undistorted = warp.remap_bilinear(image)
undistorted = warp.remap_aniso(image, max_anisotropy=16, gamma="sRGB")

# Many maps through one source image, without rebuilding its pyramid
pyramid = ImagePyramid(image)
tile = pyramid.remap_aniso(warp, max_anisotropy=16)

# Properties
warp.width   # int
warp.height  # int
```

| Python | Rust |
|---|---|
| `WarpMap.from_cameras(src, dst)` | `WarpMap::from_cameras` |
| `WarpMap.from_cameras_with_rotation(src, dst, rot_src_from_dst)` | `WarpMap::from_cameras_with_rotation` |
| `WarpMap.from_cameras_with_pose(src, dst, src_from_world, dst_from_world, depth)` | `WarpMap::from_cameras_with_pose` |
| `WarpMap.from_patch(patch, camera, cam_from_world, resolution, *, surface=None)` | `WarpMap::from_patch_surface`, which without a surface builds `from_patch`'s map |
| `WarpMap.from_numpy(map_x, map_y)` | `WarpMap::new` |
| `warp.to_numpy()` | the map's `(x, y)` pairs, split |
| `warp.remap_bilinear(image, *, image_index=None)` | `remap_bilinear`, or `render_source_tile` for an `ImagePyramidSet` |
| `warp.remap_aniso(image, max_anisotropy=16, *, gamma="sRGB")` | `remap_aniso`; `gamma` is `"sRGB"` or a number from 1 to 3, read as the key of `mipmap_options` is, and any other value raises `ValueError` |
| `ImagePyramid(image)`, `.num_levels` | `ImageU8Pyramid::build` at `full_levels` with `Gamma::SRGB` |
| `pyramid.remap_aniso(warp_map, max_anisotropy=16)` | `remap_aniso_with_pyramid` |

Every argument but `surface`, `image_index` and `gamma` may be passed by
position or by keyword. The SVD has no binding of its own: both `remap_aniso`
methods compute the map's SVD on their first call and keep it on the map.

The `to_numpy()` method returns two separate arrays matching OpenCV's `cv2.remap`
convention, so a caller can resample with `cv2.remap()` instead of the Rust
resampler; `from_numpy` takes such a pair back, with `(NaN, NaN)` marking a
pixel with no source, and raises `ValueError` when the two shapes differ.

An array with no rows or no columns raises `ValueError` naming the argument,
`image` or `map_x and map_y`, and so does a `dst` camera whose width or height
is 0, in every function here that takes one.

The `remap_bilinear` and `remap_aniso` methods accept a numpy `uint8` array
of shape H×W, H×W×1, H×W×3 or H×W×4. The result has the map's height and
width and the image's channel count, and a single-channel result is H×W, for
an H×W×1 input too.

`remap_bilinear(pyramids, image_index=i)` samples photograph `i` of an
`ImagePyramidSet` instead, at full resolution, through
[`render_source_tile`](../../../crates/sfmtool-core/src/camera/sampler/source.rs)
with the bilinear sampler: from the tiles of a photograph in core, which give
the values its array gives, bit for bit, or, for one out of core, from regions
of its original or its full-resolution mip level file. `image_index` is
required with a set and refused with an array (`ValueError`), an index past
the set raises `IndexError`, and a read of the
photograph that fails, such as a file that changed after the set was read,
raises `RuntimeError` naming the file.

## Module Organization

In `sfmtool-core`:

```
crates/sfmtool-core/src/camera/
├── warp_map.rs          # WarpMap struct, its constructors, Jacobian estimation
├── image.rs             # ImageU8, ImageU8Pyramid, ImageF32WithGrad
├── image/gamma.rs       # Gamma, the average of a pyramid's levels in linear light
├── remap.rs             # remap_bilinear(), remap_aniso() and variants
├── remap/aniso_avx2.rs  # the AVX2 kernel of remap_aniso_with_pyramid()
├── remap/texels.rs      # how a sampler reads a level: whole, a held rectangle, or tiles
├── sampler.rs           # Sampler, SamplerChoice, the sampler rule, render_tile()
├── sampler/             # regions, the region pool, the tile path, the render entry points
├── tiled_photograph.rs  # TiledPhotograph, PhotographTile, PhotographReadError
```

In `sfmtool-py`:

```
crates/sfmtool-py/src/
├── flow/warp.rs       # WarpMap and ImagePyramid bindings
```

`ray_to_pixel` is a method on `CameraIntrinsics` in
`crates/sfmtool-core/src/camera/distortion/projection.rs`, and `distort_ray` a
method on `CameraModel` in `crates/sfmtool-core/src/camera/distortion.rs`.

## Testing

### Rust

`camera/distortion/tests.rs` tests the projection:

- **`ray_to_pixel` round trip**: `ray_to_pixel(pixel_to_ray(u, v))` recovers
  `(u, v)` near the principal point for thirteen camera models
  (`ray_to_pixel_round_trip_all_models`), and the ray back for an
  OPENCV_FISHEYE camera out to 85° (`ray_to_pixel_fisheye_round_trip_wide_angle`).
- **Wide angles**: an OPENCV_FISHEYE camera projects rays at 80° and 89°
  (`ray_to_pixel_fisheye_wide_angle`); an equidistant camera projects rays from
  0° to 179° to `r = f·θ` exactly (`equidistant_seed_is_exactly_theta_over_f`);
  a live SFMTOOL_FISHEYE spline round-trips past 90°
  (`sfmtool_fisheye_round_trips_with_a_live_bspline_past_90_degrees`).
- **The domain**: `None` behind a perspective camera
  (`ray_to_pixel_returns_none_behind_camera_perspective`) and past the fold of
  SIMPLE_RADIAL, RADIAL and the two spline models
  (`ray_to_pixel_rejects_folded_simple_radial`,
  `ray_to_pixel_rejects_folded_radial`,
  `sfmtool_pinhole_folded_bspline_projects_none_past_the_fold`,
  `sfmtool_fisheye_folded_bspline_projects_none_past_the_fold`), and `Some`
  for a pinhole ray far off the axis (`ray_to_pixel_pinhole_accepts_wide_rays`)
  and every direction of an equirectangular camera
  (`equirectangular_ray_to_pixel_always_valid`).
- **Equirectangular**: `pixel_to_ray` → `ray_to_pixel` recovers the pixel
  (`equirectangular_round_trip`).

`camera/image/gamma/tests.rs` tests the average of a pyramid's levels: a black
and white checkerboard at every level for sRGB and powers 1, 2 and 2.2; four
equal pixels of each of the 256 values keeping it at eight gammas; means of
every pair of values against the nearest stored value computed in `f64`; power
1 equal to the rounded integer mean; the same mean for the four in any of five
orders; alpha averaged as stored; and the one written form of each gamma.

`camera/warp_map/tests.rs` tests the map:

- **Identity map**: `from_cameras(pinhole, pinhole)` gives the pixel centres
  (`identity_map_produces_pixel_centers`).
- **Round trip**: `from_cameras(distorted, pinhole)` composed with
  `from_cameras(pinhole, distorted)` recovers the coordinates near the centre
  (`round_trip_undistort_redistort`).
- **Equirectangular target**: `from_cameras(fisheye, equirectangular)` is
  valid around the panorama's centre (`equirectangular_target_center_valid`).
  It is not valid everywhere: a direction the fisheye does not image lands
  outside its image and is NaN.
- **Pose constructors**: the identity rotation gives `from_cameras`'s map, an
  infinite depth the rotation-only one, and a known depth the synthetic
  sphere's projection (`from_cameras_with_rotation_*`, `from_cameras_with_pose_*`).
- **Jacobian and SVD**: the SVD of the identity and of a scaled map
  (`identity_svd_values_near_one`, `svd_of_scaled_map`), one-sided differences
  at the boundary (`get_jacobian_boundary_uses_one_sided_differences`), the
  left singular vector (`svd_2x2_direction_is_the_left_singular_vector`) and
  the equirectangular seam (`from_patch_svd_wraps_across_the_equirectangular_seam`).
- **Refusals**: `new` refuses data of another length
  (`new_refuses_data_of_another_length`), and `get`, `get_svd` and
  `get_jacobian` answer `None` past the map or before their data is computed
  (`accessors_answer_none_past_the_map_or_without_their_data`).
- **Serial and parallel** row passes give the same bits
  (`serial_and_parallel_paths_are_bit_identical`).

`camera/remap/tests.rs` tests the resamplers:

- **Bilinear**: a sample between pixel centres is the weighted mean of the
  four around it (`test_sample_bilinear_*`); an identity map preserves the
  image, a one-pixel shift moves it with the last column clamped, NaN gives
  black, and RGB channels remap independently (`test_remap_bilinear_*`); the
  channel-batched gather matches the per-channel one
  (`sample_bilinear_u8_all_matches_per_channel`).
- **Mip**: on an uncompressed map it matches bilinear, it selects the level
  from the compression and clamps at the last level
  (`remap_bilinear_mip_*`), and its level rounds exactly at every boundary
  (`mip_level_for_sigma_rounds_exactly_at_every_level_boundary`).
- **Anisotropic**: on an isotropic map it matches bilinear
  (`test_remap_aniso_isotropic_matches_bilinear`); the scalar path matches a
  per-channel reference for any channel count and the AVX2 kernel matches the
  scalar path bit for bit (`aniso_scalar_matches_the_per_channel_reference`,
  `aniso_renders_more_than_four_channels`, `aniso_avx2_matches_scalar_bit_for_bit`).
- **Walk direction**: every anisotropic path (the scalar remap, the AVX2
  kernel, the value+gradient render and view selection's affine fast path)
  walks along the source direction the map compresses most. Over stripes that
  run along that direction, a map compressed along it and turned from the
  destination grid renders the same as a single bilinear tap to within the
  interpolation (`aniso_walks_along_the_image_axis_the_map_compresses`,
  and, in view selection's tests,
  `affine_aniso_walks_along_the_image_axis_the_map_compresses`), and turning
  the photograph and the map together by 90° leaves the tile unchanged to
  within a rounding (`aniso_tile_is_unchanged_when_photograph_and_map_turn_together`).
- **Gradients**: each value+gradient remap's value matches its value-only twin,
  and its gradient a finite difference (`remap_*_with_grad_*`).

No test checks the anisotropic sampler's cap on samples or its level choice
directly; the AVX2 and per-channel comparisons cover both only as agreement
between paths.

### Python

`tests/patch/test_warp_map_from_numpy.py` checks `from_numpy` against
`to_numpy` and `ImagePyramid.remap_aniso` against `WarpMap.remap_aniso`;
`tests/rust_bindings/flow/test_warp_map_empty_sizes.py` checks that every
function here that takes an image, a map's arrays or a `dst` refuses one with a
side of 0;
`tests/patch/test_warp_map_pose.py` checks the pose constructors, against real
seoul_bull geometry among others;
`tests/rust_bindings/flow/test_warp_map_remap_bilinear_rust_bindings.py` checks
`remap_bilinear` over an `ImagePyramidSet`; and `tests/test_undistort.py` runs
`sfm undistort`, which warps every image through `from_cameras`.

## Pose-Aware Construction

`WarpMap::from_cameras(src, dst)` assumes both cameras observe the same ray
through the world — correct when they share a world-space pose (the canonical
undistortion / re-projection use case), but wrong whenever the two cameras have
different poses and the map should reflect the scene that lives between them.
Two further construction paths cover that case:

1. **Rotation-aware (at infinity).** "For every destination pixel, take its ray
   in dst-space, rotate it into src-space, call `src.ray_to_pixel(ray)`."
   Models the limit where the scene is infinitely far and only the rotation
   between the two cameras matters.

2. **Pose-and-depth-aware.** "For every destination pixel, take its ray in
   dst-space, trace it to a point at radial distance `r` from the dst camera
   center (expressed in world coordinates), transform that point into
   src-camera coordinates, project." Models a sphere of radius `r` around the
   dst camera — pixels on that sphere land exactly where the pose-aware map
   says they do.

Both paths project through `ray_to_pixel` and take poses as
`RigidTransform`s, with no camera-model arithmetic of their own. They
generalize `from_cameras`.

### API

Rotations are `RotQuaternion`s and world-to-camera poses `RigidTransform`s,
matching the convention in `SfmrImage::{quaternion_wxyz, translation_xyz}`.

```rust
impl WarpMap {
    /// Rotation-only construction. For each dst pixel center,
    ///   d_dst = dst.pixel_to_ray(u, v)
    ///   d_src = rot_src_from_dst * d_dst
    ///   (sx, sy) = src.ray_to_pixel(d_src)
    ///
    /// Equivalent to assuming the scene is infinitely far: only the relative
    /// rotation between the two cameras affects the projection.
    pub fn from_cameras_with_rotation(
        src: &CameraIntrinsics,
        dst: &CameraIntrinsics,
        rot_src_from_dst: &RotQuaternion,
    ) -> Result<Self, WarpMapError>;

    /// Full pose + depth construction.
    ///
    /// Implemented as a single 3x3 matrix multiply and vector add per dst
    /// pixel:
    ///   d_dst = dst.pixel_to_ray(u, v)                    // unit, dst-cam frame
    ///   p_src = R_sd * (depth * d_dst) + T_sd             // src-cam frame
    ///   (sx, sy) = src.ray_to_pixel(p_src)
    /// where `R_sd = R_sw * R_dw^T` and `T_sd = t_sw - R_sd * t_dw`. This is
    /// the exact formulation, not a small-angle approximation.
    ///
    /// `src_from_world` and `dst_from_world` are world-to-camera extrinsics,
    /// matching `SfmrImage::{quaternion_wxyz, translation_xyz}`.
    ///
    /// `depth` is the radial distance from the dst camera center along the
    /// dst ray. Passing `f64::INFINITY` short-circuits to the
    /// `from_cameras_with_rotation` path (the only pose component that still
    /// matters is the relative rotation).
    pub fn from_cameras_with_pose(
        src: &CameraIntrinsics,
        dst: &CameraIntrinsics,
        src_from_world: &RigidTransform,
        dst_from_world: &RigidTransform,
        depth: f64,
    ) -> Result<Self, WarpMapError>;
}
```

Both constructors refuse the destination sizes `from_cameras` refuses, and
share one implementation, parallel over rows as `from_cameras` is (§
"Parallelization"). It uses the collapsed `p_src = R_sd * p_dst + T_sd` form,
with no small-angle approximation, so it is exact at every baseline.

### Why depth is radial, not Z

A "Z-depth" plane only makes sense for perspective cameras with a well-defined
optical axis. This method must also work when `dst` is equirectangular or
fisheye, where no single Z direction applies — so depth is expressed as radial
distance from the dst camera center along each dst ray (a sphere, not a plane).
For perspective dst the two agree up to a per-pixel `cos(theta)` factor, and
callers who want a fronto-parallel plane can convert.

### Python bindings

Both constructors are bound in `flow/warp.rs` (§ "Python Bindings").
Rotations are a `RotQuaternion`; poses a `RigidTransform` built from a
reconstruction image's `(quaternion_wxyz, translation_xyz)`:

```python
from sfmtool.geometry import RigidTransform
from sfmtool.flow import WarpMap

src_from_world = RigidTransform.from_wxyz_translation(
    recon.quaternions_wxyz[src_idx].tolist(),
    recon.translations[src_idx].tolist(),
)
dst_from_world = RigidTransform.from_wxyz_translation(
    recon.quaternions_wxyz[dst_idx].tolist(),
    recon.translations[dst_idx].tolist(),
)
warp = WarpMap.from_cameras_with_pose(
    src=src_camera, dst=dst_camera,
    src_from_world=src_from_world,
    dst_from_world=dst_from_world,
    depth=scene_radius,
)
```

Their arguments may be passed by position or by keyword. `remap_bilinear()`,
`remap_aniso()` and `to_numpy()` work on a map from either constructor as on
any other: the Jacobian is estimated from the map's own coordinates, whatever
built it.

### Implementation notes

- For `depth = INFINITY` the implementation detects the non-finite depth
  and dispatches to the rotation-only path with the precomputed `R_sd`,
  instead of relying on IEEE arithmetic to cancel the translation cleanly
  (which wouldn't happen — `inf * 0 = NaN`).
- Each source position is checked against the **source** image's bounds,
  `[0, src_w) × [0, src_h)`, after `ray_to_pixel`, as in `from_cameras`; a
  position outside, or a ray `ray_to_pixel` refuses (one behind a
  perspective source camera), is `NaN` in the map.
- `pixel_to_ray` (not `unproject`) is used on the dst side so
  equirectangular and fisheye destinations work correctly: both constructors
  always use the ray path (a superset of the image-plane path `from_cameras`
  selects via `needs_ray_path`).
- Tested by Rust unit tests in the `warp_map` tests module (identity / INF /
  coincident-pose / known-depth / equirect cases) and
  `tests/patch/test_warp_map_pose.py`, whose `TestRealReconstruction` cases validate
  the full world-coordinate chain end-to-end against real seoul_bull geometry.

### Non-goals

- No constructor takes a reconstruction image: the caller builds the two
  `RigidTransform`s from the images' quaternions and translations, as in the
  example above.
- No per-dst-pixel depth map. For varying-per-pixel depths the caller
  rebuilds the map or uses a depth-aware resampler (future work).

## Open Questions

1. **GPU acceleration**: The optical flow module has a GPU (wgpu) code path. Should
   warp map resampling also have one? Deferred: CPU with rayon parallelization has
   been fast enough so far. The warp map + remap pattern is
   naturally GPU-friendly if needed later.
