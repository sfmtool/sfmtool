// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Warp map for image distortion and undistortion.
//!
//! A [`WarpMap`] stores a per-pixel mapping from destination image coordinates
//! to source image coordinates, enabling efficient image resampling for
//! distortion, undistortion, or re-projection between camera models.
//!
//! [`WarpMapSvd`] stores the singular value decomposition of the local Jacobian
//! at each pixel, useful for adaptive filtering during resampling.

use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;

use crate::camera::CameraIntrinsics;
use crate::geometry::RigidTransform;
use crate::geometry::RotQuaternion;
use crate::patch::cloud::OrientedPatch;
use crate::reconstruction::PatchSurfaceHeights;

/// A dense pixel-to-pixel warp map from a destination image to a source image.
///
/// Coordinates are stored as interleaved `(x, y)` f32 pairs in row-major order.
/// The total length of the internal buffer is `2 * width * height`.
/// Out-of-bounds or invalid pixels are stored as `(NaN, NaN)`.
pub struct WarpMap {
    width: u32,
    height: u32,
    /// Interleaved (x, y) pairs, row-major. Length = 2 * width * height.
    data: Vec<f32>,
    /// Optional SVD of the local Jacobian at each pixel.
    svd: Option<WarpMapSvd>,
    /// Optional raw per-pixel 2×2 Jacobian `J = [[dx/dcol, dx/drow], [dy/dcol,
    /// dy/drow]]`. Populated by [`WarpMap::compute_svd`] (as a free
    /// by-product of the SVD's central differences) and also by
    /// [`WarpMap::compute_jacobians`] (when the caller wants `J` without
    /// paying for the SVD, e.g. the bilinear photometric refiner path).
    /// Length = 4 * width * height, interleaved
    /// `[a, b, c, d]` per pixel (`a = dx/dcol`, `b = dx/drow`,
    /// `c = dy/dcol`, `d = dy/drow`).
    jacobians: Option<Vec<f32>>,
    /// The period, in source px, at which the source image's `x` wraps, when
    /// it does: `2π·fx` for an equirectangular source camera, whose `x` wraps
    /// at the longitude `±π`. `jacobian_at` brings each `x` difference into
    /// `±period/2` so the texels either side of the seam read the local
    /// Jacobian rather than one the panorama's width across. `None` for every
    /// other source and for [`WarpMap::new`].
    x_period: Option<f64>,
    /// Per pixel, row-major, whether it is off the patch's surface: an
    /// excluded texel of a map built through a patch surface
    /// ([`WarpMap::from_patch_surface`]). Such a pixel is `(NaN, NaN)` like
    /// one off the photograph, but `jacobian_at` reads a neighbour of it as
    /// at the edge of the grid, differencing one-sided across the surface
    /// that is there, rather than falling back to the identity. `None` for
    /// every other map.
    off_surface: Option<Vec<bool>>,
}

/// The source `x` period of `camera`'s image, if it wraps: `2π·fx` for an
/// equirectangular camera, whose `x` wraps at the longitude `±π`.
pub(crate) fn source_x_period(camera: &CameraIntrinsics) -> Option<f64> {
    camera
        .model
        .is_equirectangular()
        .then(|| 2.0 * std::f64::consts::PI * camera.focal_lengths().0)
}

/// `d` brought into `±period/2` by whole periods: the shorter way round a
/// coordinate that wraps with that period.
pub(crate) fn wrap_difference(d: f64, period: f64) -> f64 {
    d - period * (d / period).round()
}

/// Destination-pixel count at or below which a remap's row loop runs serially.
/// A remap reads several source texels per pixel (about 0.03 to 0.05 µs per
/// pixel serially), so its rows pay for the rayon pool from a few thousand
/// pixels on. For small destinations (e.g. the `R×R` patch grids of
/// patch-normal refinement) the pool costs an order of magnitude more than the
/// row work itself.
pub(crate) const REMAP_PAR_MIN_PIXELS: usize = 2048;

/// Destination-pixel count at or below which [`WarpMap::compute_svd`] runs
/// serially. Its per-pixel work, a central-difference Jacobian and a
/// closed-form 2×2 SVD, takes about 0.016 µs per pixel serially, and handing
/// rows to a pool whose threads have gone to sleep costs about 200 µs before
/// the first row runs. Measured from a plain thread with the pool idle
/// between calls, the parallel pass is slower at 16384 px (`128²`) and faster
/// from about 25600 px (`160²`) on: at 2500 px, the localizer's context tile
/// under the bench's widened search, it costs about 230 µs against 45 µs
/// serially.
pub(crate) const SVD_PAR_MIN_PIXELS: usize = 16384;

/// Destination-pixel count at or below which a warp map's coordinate rows
/// (built by [`WarpMap::from_cameras`] and the constructors that share its
/// row loop; [`WarpMap::from_patch`] is always serial) and
/// [`WarpMap::compute_jacobians`] run serially. Both take
/// about 0.006 µs per pixel serially for a perspective pair, cheaper again
/// than the SVD, and measured as for [`SVD_PAR_MIN_PIXELS`] the parallel pass
/// is slower or no faster up to about 65536 px (`256²`).
pub(crate) const MAP_PAR_MIN_PIXELS: usize = 65536;

/// Whether a row loop over a `pixels`-pixel destination should be handed to
/// rayon, given the pass's `min_pixels` ([`REMAP_PAR_MIN_PIXELS`],
/// [`SVD_PAR_MIN_PIXELS`] or [`MAP_PAR_MIN_PIXELS`]). Two independent
/// conditions, both necessary:
///
/// 1. **Enough work to amortize the pool** — `pixels > min_pixels`. The
///    threshold is per pass because the per-pixel work differs by about ten
///    times between a coordinate row and a remap, while the cost of waking
///    the pool does not.
/// 2. **Idle parallelism to exploit** — the caller is not already running on a
///    rayon worker thread. Every patch kernel (normal refinement, keypoint
///    localization, sub-pixel refinement, view selection) renders its tiles
///    from inside an already-saturated `par_iter` over patches, so a nested
///    `par_iter` over the tile's ~R-long rows contends for the very pool it
///    runs in rather than adding throughput. The pixel threshold alone does not
///    catch this: a remap of the localizer's search cache at `48×48 = 2304` px
///    is over [`REMAP_PAR_MIN_PIXELS`].
///
/// Purely an execution-strategy switch: every parallel path here writes each
/// row's slots of a buffer allocated up front, or collects rows in index
/// order, with the same per-pixel work as the serial loop, so serial and
/// parallel results are bit-identical (asserted by
/// `serial_and_parallel_paths_are_bit_identical` in `tests`).
pub(crate) fn parallelize_rows(pixels: usize, min_pixels: usize) -> bool {
    pixels > min_pixels && rayon::current_thread_index().is_none()
}

/// Build the concatenated interleaved-`(x, y)` `f32` buffer of a
/// `cols × rows` warp map by invoking `fill_row(row, row_slice)` per
/// destination row (each slice `2 · cols` long), serially or via rayon per
/// [`parallelize_rows`]. Rows are emitted in index order either way, so the two
/// paths produce bit-identical buffers.
fn build_rows(cols: u32, rows: u32, fill_row: impl Fn(u32, &mut [f32]) + Sync) -> Vec<f32> {
    let row_len = 2 * cols as usize;
    let mut data = vec![0.0f32; row_len * rows as usize];
    if row_len == 0 {
        return data;
    }
    if !parallelize_rows(cols as usize * rows as usize, MAP_PAR_MIN_PIXELS) {
        for (row, row_data) in data.chunks_exact_mut(row_len).enumerate() {
            fill_row(row as u32, row_data);
        }
    } else {
        data.par_chunks_exact_mut(row_len)
            .enumerate()
            .for_each(|(row, row_data)| fill_row(row as u32, row_data));
    }
    data
}

/// Singular value decomposition of the 2x2 Jacobian at each warp map pixel.
///
/// For each pixel the Jacobian of the warp is decomposed as `J = U * S * V^T`
/// where `S = diag(sigma_major, sigma_minor)` with `sigma_major >= sigma_minor`.
/// `source_major_dir` stores the column of `U` corresponding to `sigma_major`:
/// the unit direction **in the source image** along which the warp's footprint
/// is longest. A destination step along the matching right singular vector `v`
/// moves the source position by `J·v = sigma_major·u`, so an anisotropic
/// sampler walks the footprint by adding multiples of `sigma_major·u` to the
/// source position. `v` itself is not stored: it is a direction in the
/// destination grid, and adding it to a source position walks the wrong way
/// wherever the destination is turned relative to the source.
pub struct WarpMapSvd {
    /// Major singular value per pixel. Length = width * height.
    pub sigma_major: Vec<f32>,
    /// Minor singular value per pixel. Length = width * height.
    pub sigma_minor: Vec<f32>,
    /// Interleaved `(dx, dy)` unit direction, in source pixels, of the left
    /// singular vector for `sigma_major`. Length = 2 * width * height.
    pub source_major_dir: Vec<f32>,
}

/// Why [`WarpMap::new`] refused its data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WarpMapError {
    /// `data` does not hold one `(x, y)` pair per pixel of a `width` x
    /// `height` map.
    DataLength {
        /// The map's width, in px.
        width: u32,
        /// The map's height, in px.
        height: u32,
        /// How many values `data` holds.
        len: usize,
    },
}

impl std::fmt::Display for WarpMapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DataLength { width, height, len } => write!(
                f,
                "a {width} x {height} warp map holds 2 * {width} * {height} values, but {len} were given"
            ),
        }
    }
}

impl std::error::Error for WarpMapError {}

impl WarpMap {
    /// Create a warp map from raw data: interleaved `(x, y)` source
    /// coordinates, row-major. [`WarpMapError::DataLength`] unless `data`
    /// holds `2 * width * height` values.
    pub fn new(width: u32, height: u32, data: Vec<f32>) -> Result<Self, WarpMapError> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(2));
        if expected != Some(data.len()) {
            return Err(WarpMapError::DataLength {
                width,
                height,
                len: data.len(),
            });
        }
        Ok(Self {
            width,
            height,
            data,
            svd: None,
            jacobians: None,
            x_period: None,
            off_surface: None,
        })
    }

    /// Build a warp map that maps every pixel in `dst_camera` to its
    /// corresponding location in `src_camera`.
    ///
    /// For each destination pixel center `(col + 0.5, row + 0.5)`:
    /// - If either camera [`needs_ray_path`](crate::camera::CameraModel::needs_ray_path)
    ///   (fisheye or equirectangular), the ray-based path is used:
    ///   `dst_camera.pixel_to_ray()` then `src_camera.ray_to_pixel()`.
    /// - Otherwise both cameras are perspective and the image-plane path is
    ///   used: `dst_camera.unproject()` then `src_camera.project()`.
    /// - Source coordinates outside `[0, src_width) x [0, src_height)` are
    ///   stored as `(NaN, NaN)`.
    ///
    /// Rows go to rayon only when the destination is large enough AND the
    /// caller is not itself a rayon worker (see `parallelize_rows`); either way
    /// the result is the same buffer.
    pub fn from_cameras(src_camera: &CameraIntrinsics, dst_camera: &CameraIntrinsics) -> Self {
        let dst_w = dst_camera.width;
        let dst_h = dst_camera.height;
        let src_w = src_camera.width as f64;
        let src_h = src_camera.height as f64;
        let use_ray_path = src_camera.model.needs_ray_path() || dst_camera.model.needs_ray_path();

        // Each row produces 2 * dst_w f32 values.
        let data: Vec<f32> = build_rows(dst_w, dst_h, |row, row_data| {
            {
                let v = row as f64 + 0.5;
                for col in 0..dst_w {
                    let u = col as f64 + 0.5;
                    let (sx, sy) = if use_ray_path {
                        let ray = dst_camera.pixel_to_ray(u, v);
                        match src_camera.ray_to_pixel(ray) {
                            Some((px, py)) => (px, py),
                            None => (f64::NAN, f64::NAN),
                        }
                    } else {
                        let (x, y) = dst_camera.unproject(u, v);
                        src_camera.project(x, y)
                    };

                    // Bounds check against source image.
                    let (sx, sy) = if sx >= 0.0 && sy >= 0.0 && sx < src_w && sy < src_h {
                        (sx, sy)
                    } else {
                        (f64::NAN, f64::NAN)
                    };

                    let idx = 2 * col as usize;
                    row_data[idx] = sx as f32;
                    row_data[idx + 1] = sy as f32;
                }
            }
        });

        WarpMap {
            width: dst_w,
            height: dst_h,
            data,
            svd: None,
            jacobians: None,
            x_period: source_x_period(src_camera),
            off_surface: None,
        }
    }

    /// Build a warp map that assumes the scene is infinitely far away — only
    /// the relative rotation between the two cameras affects the projection.
    ///
    /// For each destination pixel center `(col + 0.5, row + 0.5)`:
    /// - `d_dst = dst_camera.pixel_to_ray(u, v)` (unit ray in dst-camera frame)
    /// - `d_src = rot_src_from_dst * d_dst` (rotate into src-camera frame)
    /// - `(sx, sy) = src_camera.ray_to_pixel(d_src)`
    /// - Source coordinates outside `[0, src_w) x [0, src_h)` are stored as `(NaN, NaN)`.
    ///
    /// Passing the identity rotation recovers [`Self::from_cameras`] (both code
    /// paths project the same ray through the src camera).
    ///
    /// Rows go to rayon only when the destination is large enough AND the
    /// caller is not itself a rayon worker (see `parallelize_rows`); either way
    /// the result is the same buffer.
    pub fn from_cameras_with_rotation(
        src_camera: &CameraIntrinsics,
        dst_camera: &CameraIntrinsics,
        rot_src_from_dst: &RotQuaternion,
    ) -> Self {
        let r = rot_src_from_dst.to_rotation_matrix();
        Self::build_with_pose_impl(src_camera, dst_camera, &r, None, f64::INFINITY)
    }

    /// Build a warp map under the assumption that every dst ray hits a point
    /// at radial distance `depth` from the dst camera center.
    ///
    /// For each destination pixel center `(col + 0.5, row + 0.5)`:
    /// - `d_dst = dst_camera.pixel_to_ray(u, v)` (unit ray in dst-camera frame)
    /// - `p_dst = depth * d_dst` (point in dst-camera frame)
    /// - `p_world = dst_from_world.inverse().transform(p_dst)`
    /// - `p_src = src_from_world.transform(p_world)`
    /// - `(sx, sy) = src_camera.ray_to_pixel(p_src)`
    /// - Source coordinates outside `[0, src_w) x [0, src_h)`, or behind a
    ///   perspective src camera, are stored as `(NaN, NaN)`.
    ///
    /// Passing `depth = f64::INFINITY` short-circuits to the
    /// [`Self::from_cameras_with_rotation`] path using only the relative rotation
    /// `R_src * R_dst^T`.
    ///
    /// The formulation is collapsed to
    /// `p_src = R_sd * p_dst + T_sd` where
    /// `R_sd = R_sw * R_dw^T` and `T_sd = t_sw - R_sd * t_dw`,
    /// so the math involves exactly one 3x3 matrix multiply and one vector
    /// add per dst pixel — no inverse, no small-angle approximation.
    ///
    /// Rows go to rayon only when the destination is large enough AND the
    /// caller is not itself a rayon worker (see `parallelize_rows`); either way
    /// the result is the same buffer.
    pub fn from_cameras_with_pose(
        src_camera: &CameraIntrinsics,
        dst_camera: &CameraIntrinsics,
        src_from_world: &RigidTransform,
        dst_from_world: &RigidTransform,
        depth: f64,
    ) -> Self {
        let r_sw = src_from_world.to_rotation_matrix();
        let r_dw = dst_from_world.to_rotation_matrix();
        let r_sd = r_sw * r_dw.transpose();

        if !depth.is_finite() {
            return Self::build_with_pose_impl(src_camera, dst_camera, &r_sd, None, depth);
        }

        let t_sd = src_from_world.translation - r_sd * dst_from_world.translation;
        Self::build_with_pose_impl(src_camera, dst_camera, &r_sd, Some(t_sd), depth)
    }

    /// Shared implementation for the pose-aware constructors.
    ///
    /// When `t_sd` is `None` the map is built from rays only (the depth is
    /// either infinite or irrelevant). When `t_sd` is `Some`, each dst ray is
    /// traced to `depth * d_dst` in dst-camera frame, then transformed to
    /// src-camera frame as `R_sd * p_dst + t_sd`.
    fn build_with_pose_impl(
        src_camera: &CameraIntrinsics,
        dst_camera: &CameraIntrinsics,
        r_sd: &Matrix3<f64>,
        t_sd: Option<Vector3<f64>>,
        depth: f64,
    ) -> Self {
        let dst_w = dst_camera.width;
        let dst_h = dst_camera.height;
        let src_w = src_camera.width as f64;
        let src_h = src_camera.height as f64;
        let data: Vec<f32> = build_rows(dst_w, dst_h, |row, row_data| {
            let v = row as f64 + 0.5;
            for col in 0..dst_w {
                let u = col as f64 + 0.5;
                let d_dst = dst_camera.pixel_to_ray(u, v);
                let d_dst_vec = Vector3::new(d_dst[0], d_dst[1], d_dst[2]);

                let p_src_vec = match t_sd {
                    Some(t) => r_sd * (depth * d_dst_vec) + t,
                    None => r_sd * d_dst_vec,
                };
                let ray_src = [p_src_vec.x, p_src_vec.y, p_src_vec.z];

                let (sx, sy) = match src_camera.ray_to_pixel(ray_src) {
                    Some((px, py)) => (px, py),
                    None => (f64::NAN, f64::NAN),
                };

                let (sx, sy) = if sx >= 0.0 && sy >= 0.0 && sx < src_w && sy < src_h {
                    (sx, sy)
                } else {
                    (f64::NAN, f64::NAN)
                };

                let idx = 2 * col as usize;
                row_data[idx] = sx as f32;
                row_data[idx + 1] = sy as f32;
            }
        });

        WarpMap {
            width: dst_w,
            height: dst_h,
            data,
            svd: None,
            jacobians: None,
            x_period: source_x_period(src_camera),
            off_surface: None,
        }
    }

    /// Build a `resolution × resolution` warp map sampling `camera`'s image over
    /// an oriented 3D `patch`.
    ///
    /// The destination is the patch's canonical `(s, t) ∈ [-1, 1]²` grid (pixel
    /// centers at `(col + 0.5, row + 0.5)`), with `col` stepping along `+u_axis`
    /// and `row` along `−v_axis` — the row index counts downward, so the frame's
    /// `v_axis` ("up") is reversed to render the front face un-mirrored (see
    /// [`OrientedPatch`]). Each entry is the source-image `(x, y)` where that
    /// patch pixel projects: the homogeneous corner is mapped to the camera frame
    /// via `cam_from_world` and projected with `ray_to_pixel`, so all camera models
    /// (including distortion / fisheye) are handled. This works for a finite
    /// patch (`w = 1`, a planar surfel) and a point at infinity (`w = 0`, a
    /// region of the sphere of directions — the corner is a direction, rotated
    /// without translation, then projected as a ray). Pixels are `(NaN, NaN)`
    /// when behind the camera, outside the model domain, or outside the image
    /// bounds — matching the other constructors.
    ///
    /// Generalizes [`Self::from_cameras_with_pose`] from a fronto-parallel depth
    /// plane to an arbitrary oriented plane. See `specs/core/patch/patch-cloud.md`.
    pub fn from_patch(
        patch: &OrientedPatch,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        resolution: u32,
    ) -> Self {
        let r = resolution.max(1);
        let [origin, col_step, row_step] = patch_grid_rays(patch, cam_from_world, r);

        // Stage 2 — projection (camera-owned; exact for perspective, bounded
        // coarse-grid interpolation for fisheye/equirectangular). Invalid pixels
        // come back as `(NaN, NaN)`, matching the other constructors.
        let mut data = vec![0.0f32; 2 * r as usize * r as usize];
        camera.ray_to_pixel_grid(
            [origin.x, origin.y, origin.z],
            [col_step.x, col_step.y, col_step.z],
            [row_step.x, row_step.y, row_step.z],
            r,
            r,
            &mut data,
        );

        WarpMap {
            width: r,
            height: r,
            data,
            svd: None,
            jacobians: None,
            x_period: source_x_period(camera),
            off_surface: None,
        }
    }

    /// [`Self::from_patch`] through the patch's surface: each pixel is where
    /// its place on `surface` projects, the flat square's point at its
    /// `(s, t)` moved along the patch normal by the surface's height there,
    /// rather than where the flat point projects.
    ///
    /// The surface's heights are in half-extents `e = sqrt(|u × v|)` along the
    /// normal `normalize(u × v)`, as an `.sfmr` patch surface states them
    /// ([`PatchSurfaceHeights`]), so pixel `(col, row)` samples
    /// `C + s·u + t·v + h(s, t)·e·n` (`u` and `v` the half-extent vectors).
    /// With `resolution` equal to the surface's `R` each pixel is texel
    /// `(row, col)` and takes that texel's height; at another resolution it
    /// takes the surface's height at its `(s, t)`, read as
    /// [`PatchSurfaceHeights::height_at`] reads it. A pixel off the surface
    /// (an excluded texel, or nearest one) is `(NaN, NaN)`, as a pixel off the
    /// photograph is, and the per-pixel Jacobian of its neighbours is
    /// differenced across the surface on their other side
    /// ([`Self::compute_svd`]). A point at infinity (`w = 0`) has no height
    /// along its normal, so only the pixels off its surface differ from
    /// [`Self::from_patch`].
    ///
    /// Each pixel is projected exactly, with the same ray arithmetic as the
    /// exact path of [`CameraIntrinsics::ray_to_pixel_grid`]; a perspective
    /// model's grid takes that path too, so at height `0` a pixel here is the
    /// same pixel [`Self::from_patch`] gives, bit for bit. A fisheye or
    /// equirectangular grid of 16 pixels or more a side is interpolated on a
    /// coarse grid there, within `0.02` px of the exact projection, so the two
    /// differ by at most that at height `0`. `None`, or a flat surface (every
    /// texel included at height `0`, [`PatchSurfaceHeights::is_flat`]),
    /// returns [`Self::from_patch`]'s map itself, as does a patch whose frame
    /// gives no normal.
    ///
    /// ```
    /// use nalgebra::{Point3, Vector3};
    /// use sfmtool_core::camera::{CameraIntrinsics, CameraModel, WarpMap};
    /// use sfmtool_core::geometry::RigidTransform;
    /// use sfmtool_core::patch::cloud::OrientedPatch;
    /// use sfmtool_core::reconstruction::PatchSurfaceHeights;
    ///
    /// let camera = CameraIntrinsics {
    ///     model: CameraModel::Pinhole {
    ///         focal_length_x: 100.0,
    ///         focal_length_y: 100.0,
    ///         principal_point_x: 50.0,
    ///         principal_point_y: 50.0,
    ///     },
    ///     width: 100,
    ///     height: 100,
    ///     rolling_shutter: None,
    /// };
    /// // A camera at the origin looking down +z, and a patch at z = 5 facing it.
    /// let pose = RigidTransform::from_wxyz_translation([0.0, 1.0, 0.0, 0.0], [0.0; 3]);
    /// let patch = OrientedPatch::new(
    ///     Point3::new(0.0, 0.0, 5.0),
    ///     Vector3::x(),
    ///     -Vector3::y(),
    ///     [0.5, 0.5],
    /// );
    /// // A 2 x 2 field: the left column raised a quarter half-extent toward
    /// // the camera, the right column excluded.
    /// let surface = PatchSurfaceHeights::from_codes(&[54, -128, 54, -128], 2).unwrap();
    /// let flat = WarpMap::from_patch(&patch, &camera, &pose, 2);
    /// let map = WarpMap::from_patch_surface(&patch, Some(&surface), &camera, &pose, 2);
    /// assert!(!map.is_valid(1, 0));
    /// // Nearer the camera, the raised texel lands farther from the centre.
    /// let (x, flat_x) = (map.get(0, 0).unwrap().0, flat.get(0, 0).unwrap().0);
    /// assert!(x < flat_x && flat_x < 50.0);
    /// ```
    pub fn from_patch_surface(
        patch: &OrientedPatch,
        surface: Option<&PatchSurfaceHeights>,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        resolution: u32,
    ) -> Self {
        let surface = surface.filter(|surface| !surface.is_flat());
        // A point at infinity has no height along its normal; only its
        // excluded texels change the map.
        let normal_step = if patch.w == 0.0 {
            Some(Vector3::zeros())
        } else {
            surface_normal_step(patch, cam_from_world)
        };
        let (Some(surface), Some(normal_step)) = (surface, normal_step) else {
            return Self::from_patch(patch, camera, cam_from_world, resolution);
        };
        let r = resolution.max(1);
        let same_grid = surface.resolution() == r as usize;
        let step = 2.0 / r as f64;
        Self::displaced(patch, normal_step, camera, cam_from_world, r, |row, col| {
            if same_grid {
                surface.texel_height(row * r as usize + col)
            } else {
                let s = (col as f64 + 0.5) * step - 1.0;
                let t = 1.0 - (row as f64 + 0.5) * step;
                surface.height_at(s, t).map(|(h, _)| h)
            }
        })
    }

    /// [`Self::from_patch_surface`] at given heights: an `r × r` map whose
    /// pixel `(col, row)` samples `C + s·u + t·v + h·e·n` with `h` the height
    /// `heights[row · r + col]` holds, in half-extents along the normal, and
    /// is off the surface where that height is `NaN`. `r` is the square root
    /// of `heights.len()`; heights need not lie in the `.sfmr` codes' range,
    /// so a reading can render a texel at its stored height plus any offset.
    /// A point at infinity has no height along its normal, so its map
    /// differs from [`Self::from_patch`]'s only off the surface; a patch whose
    /// frame gives no normal, or `heights` whose length is not a square,
    /// returns `None`.
    pub(crate) fn from_patch_texel_heights(
        patch: &OrientedPatch,
        heights: &[f64],
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
    ) -> Option<Self> {
        let r = heights.len().isqrt();
        if r == 0 || r * r != heights.len() {
            return None;
        }
        let normal_step = if patch.w == 0.0 {
            Vector3::zeros()
        } else {
            surface_normal_step(patch, cam_from_world)?
        };
        Some(Self::displaced(
            patch,
            normal_step,
            camera,
            cam_from_world,
            r as u32,
            |row, col| Some(heights[row * r + col]).filter(|h| !h.is_nan()),
        ))
    }

    /// The `r × r` map whose pixel `(row, col)` samples the patch's point at
    /// its `(s, t)` moved by `height(row, col)` steps of `normal_step`, the
    /// camera-frame displacement of one half-extent along the normal; off the
    /// surface where `height` is `None`.
    fn displaced(
        patch: &OrientedPatch,
        normal_step: Vector3<f64>,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        r: u32,
        height: impl Fn(usize, usize) -> Option<f64>,
    ) -> Self {
        let [origin, col_step, row_step] = patch_grid_rays(patch, cam_from_world, r);
        let n = r as usize * r as usize;
        let mut data = vec![f32::NAN; 2 * n];
        let mut off_surface = vec![false; n];
        let project = camera.ray_to_pixel_in_image();
        for row in 0..r as usize {
            let row_origin = origin + row_step * row as f64;
            for col in 0..r as usize {
                let k = row * r as usize + col;
                let Some(height) = height(row, col) else {
                    off_surface[k] = true;
                    continue;
                };
                let ray = row_origin + col_step * col as f64 + normal_step * height;
                let [x, y] = project([ray.x, ray.y, ray.z]);
                data[2 * k] = x;
                data[2 * k + 1] = y;
            }
        }
        WarpMap {
            width: r,
            height: r,
            data,
            svd: None,
            jacobians: None,
            x_period: source_x_period(camera),
            off_surface: Some(off_surface),
        }
    }

    /// Returns the width of the destination image.
    #[inline]
    pub fn width(&self) -> u32 {
        self.width
    }

    /// Returns the height of the destination image.
    #[inline]
    pub fn height(&self) -> u32 {
        self.height
    }

    /// Whether `(col, row)` is a pixel of the map with a valid (non-NaN)
    /// mapping; `false` past the map's width or height.
    #[inline]
    pub fn is_valid(&self, col: u32, row: u32) -> bool {
        self.get(col, row).is_some_and(|(x, _)| !x.is_nan())
    }

    /// The source `(x, y)` coordinates for the destination pixel at
    /// `(col, row)`, `(NaN, NaN)` where the pixel is invalid, or `None` past
    /// the map's width or height.
    #[inline]
    pub fn get(&self, col: u32, row: u32) -> Option<(f32, f32)> {
        self.in_bounds(col, row).then(|| self.source_xy(col, row))
    }

    /// Whether `(col, row)` is a pixel of the map.
    #[inline]
    fn in_bounds(&self, col: u32, row: u32) -> bool {
        col < self.width && row < self.height
    }

    /// [`get`](Self::get) for a pixel the caller knows is in the map: the
    /// per-pixel loops over `0..width` and `0..height` read through this,
    /// without the bounds check.
    #[inline]
    pub(crate) fn source_xy(&self, col: u32, row: u32) -> (f32, f32) {
        let idx = 2 * (row as usize * self.width as usize + col as usize);
        (self.data[idx], self.data[idx + 1])
    }

    /// Returns `true` if [`compute_svd`](Self::compute_svd) has been called.
    pub fn has_svd(&self) -> bool {
        self.svd.is_some()
    }

    /// Returns a reference to the SVD data, if computed.
    pub fn svd(&self) -> Option<&WarpMapSvd> {
        self.svd.as_ref()
    }

    /// Look up the precomputed SVD at a single pixel.
    ///
    /// Returns `(sigma_major, sigma_minor, major_dx, major_dy)`, where
    /// `(major_dx, major_dy)` is [`WarpMapSvd::source_major_dir`], a unit
    /// direction in source pixels; `None` before
    /// [`compute_svd`](Self::compute_svd) or past the map's width or height.
    pub fn get_svd(&self, col: u32, row: u32) -> Option<(f32, f32, f32, f32)> {
        let svd = self.svd.as_ref()?;
        self.in_bounds(col, row)
            .then(|| Self::svd_entry(svd, self.width, col, row))
    }

    /// [`get_svd`](Self::get_svd) for a pixel the caller knows is in the
    /// map, of a map it knows has its SVD: the remaps, which refuse a map
    /// without one before their per-pixel loops, read through this.
    #[inline]
    pub(crate) fn svd_at(&self, col: u32, row: u32) -> (f32, f32, f32, f32) {
        let svd = self
            .svd
            .as_ref()
            .expect("the caller checked has_svd before its per-pixel loop");
        Self::svd_entry(svd, self.width, col, row)
    }

    /// The SVD of the pixel at `(col, row)` of a `width`-wide map.
    #[inline]
    fn svd_entry(svd: &WarpMapSvd, width: u32, col: u32, row: u32) -> (f32, f32, f32, f32) {
        let idx = row as usize * width as usize + col as usize;
        let dir_idx = 2 * idx;
        (
            svd.sigma_major[idx],
            svd.sigma_minor[idx],
            svd.source_major_dir[dir_idx],
            svd.source_major_dir[dir_idx + 1],
        )
    }

    /// Compute the SVD of the local 2x2 Jacobian at each pixel using central
    /// differences, and store the result internally. Also stores the raw
    /// per-pixel Jacobian (as a by-product of the same central differences) so
    /// [`get_jacobian`](Self::get_jacobian) is callable afterwards without an
    /// extra pass.
    ///
    /// The Jacobian `J` maps a unit displacement in destination pixel space to
    /// the corresponding displacement in source pixel space. It is estimated
    /// via central differences:
    ///
    /// ```text
    /// J = [[dx/dcol, dx/drow],
    ///      [dy/dcol, dy/drow]]
    /// ```
    ///
    /// At image boundaries the gradient falls back to a one-sided central
    /// difference (so a non-identity warp still gets its actual scale at the
    /// frame edge, not a wrong identity); where any required neighbour is NaN,
    /// the identity Jacobian is used (`sigma_major = sigma_minor = 1`,
    /// `source_major_dir = (1, 0)`) — see `jacobian_at`. A map whose source camera is
    /// equirectangular takes each `x` difference the short way round the
    /// `±180°` seam, so the texels beside it are not read as one panorama
    /// width wide. Idempotent:
    /// a second call is a no-op (mirrors
    /// [`compute_jacobians`](Self::compute_jacobians)). The guard checks `svd`
    /// only because `compute_svd` always populates both `svd` and `jacobians`
    /// in one pass — the two stay in lockstep on this path.
    pub fn compute_svd(&mut self) {
        if self.svd.is_some() {
            return;
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let n = w * h;

        // Every pass writes its row's slots of the four buffers, so the serial
        // loop and the rayon pass over row chunks fill identical buffers.
        let mut sigma_major = vec![0.0f32; n];
        let mut sigma_minor = vec![0.0f32; n];
        let mut source_major_dir = vec![0.0f32; 2 * n];
        let mut jacobians = vec![0.0f32; 4 * n];
        let fill_row =
            |row: usize, major: &mut [f32], minor: &mut [f32], dir: &mut [f32], jac: &mut [f32]| {
                for col in 0..w {
                    let j = self.jacobian_at(col, row, w, h);
                    let (s_maj, s_min, dx, dy) = svd_2x2(j[0], j[1], j[2], j[3]);
                    major[col] = s_maj;
                    minor[col] = s_min;
                    dir[2 * col] = dx;
                    dir[2 * col + 1] = dy;
                    jac[4 * col..4 * col + 4].copy_from_slice(&j);
                }
            };
        if n > 0 {
            if !parallelize_rows(n, SVD_PAR_MIN_PIXELS) {
                for (row, (((major, minor), dir), jac)) in sigma_major
                    .chunks_exact_mut(w)
                    .zip(sigma_minor.chunks_exact_mut(w))
                    .zip(source_major_dir.chunks_exact_mut(2 * w))
                    .zip(jacobians.chunks_exact_mut(4 * w))
                    .enumerate()
                {
                    fill_row(row, major, minor, dir, jac);
                }
            } else {
                sigma_major
                    .par_chunks_exact_mut(w)
                    .zip(sigma_minor.par_chunks_exact_mut(w))
                    .zip(source_major_dir.par_chunks_exact_mut(2 * w))
                    .zip(jacobians.par_chunks_exact_mut(4 * w))
                    .enumerate()
                    .for_each(|(row, (((major, minor), dir), jac))| {
                        fill_row(row, major, minor, dir, jac);
                    });
            }
        }

        self.svd = Some(WarpMapSvd {
            sigma_major,
            sigma_minor,
            source_major_dir,
        });
        self.jacobians = Some(jacobians);
    }

    /// Compute and store the raw per-pixel 2×2 Jacobian without the SVD.
    /// Cheaper than [`Self::compute_svd`] when the caller only needs `J`
    /// (e.g. the bilinear photometric subpixel refiner path).
    ///
    /// Same difference scheme as `compute_svd`: central in the interior,
    /// one-sided at the map's boundary and beside a pixel off a patch
    /// surface, and the identity where a neighbour it needs is NaN or an axis
    /// has no neighbour on the grid and the surface.
    pub fn compute_jacobians(&mut self) {
        if self.jacobians.is_some() {
            return;
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let n = w * h;

        let mut jacobians = vec![0.0f32; 4 * n];
        let fill_row = |row: usize, jac: &mut [f32]| {
            for col in 0..w {
                jac[4 * col..4 * col + 4].copy_from_slice(&self.jacobian_at(col, row, w, h));
            }
        };
        if n > 0 {
            if !parallelize_rows(n, MAP_PAR_MIN_PIXELS) {
                for (row, jac) in jacobians.chunks_exact_mut(4 * w).enumerate() {
                    fill_row(row, jac);
                }
            } else {
                jacobians
                    .par_chunks_exact_mut(4 * w)
                    .enumerate()
                    .for_each(|(row, jac)| fill_row(row, jac));
            }
        }

        self.jacobians = Some(jacobians);
    }

    /// Returns `true` if [`compute_jacobians`](Self::compute_jacobians) (or
    /// [`compute_svd`](Self::compute_svd), which populates it as a by-product)
    /// has been called.
    pub fn has_jacobians(&self) -> bool {
        self.jacobians.is_some()
    }

    /// Look up the raw per-pixel 2×2 Jacobian at a single pixel:
    /// `[[dx/dcol, dx/drow], [dy/dcol, dy/drow]]`.
    ///
    /// Composing `∇_src I · J` gives `∂I/∂δ`, the image Jacobian against
    /// patch-grid displacements `δ = (δ_col, δ_row)` — the photometric subpixel
    /// refiner's GN inner step.
    ///
    /// `None` before [`compute_jacobians`](Self::compute_jacobians) or
    /// [`compute_svd`](Self::compute_svd), or past the map's width or height.
    pub fn get_jacobian(&self, col: u32, row: u32) -> Option<[[f32; 2]; 2]> {
        let jac = self.jacobians.as_ref()?;
        self.in_bounds(col, row)
            .then(|| Self::jacobian_entry(jac, self.width, col, row))
    }

    /// [`get_jacobian`](Self::get_jacobian) for a pixel the caller knows is
    /// in the map, of a map whose Jacobians it computed itself: the
    /// photometric subpixel refiner's per-pixel loops read through this.
    #[inline]
    pub(crate) fn stored_jacobian(&self, col: u32, row: u32) -> [[f32; 2]; 2] {
        let jac = self
            .jacobians
            .as_ref()
            .expect("the caller computed the Jacobians before its per-pixel loop");
        Self::jacobian_entry(jac, self.width, col, row)
    }

    /// The Jacobian of the pixel at `(col, row)` of a `width`-wide map.
    #[inline]
    fn jacobian_entry(jac: &[f32], width: u32, col: u32, row: u32) -> [[f32; 2]; 2] {
        let idx = 4 * (row as usize * width as usize + col as usize);
        [[jac[idx], jac[idx + 1]], [jac[idx + 2], jac[idx + 3]]]
    }

    /// Estimate the 2×2 Jacobian at a single pixel from the warp coords.
    /// Returns `[a, b, c, d]` with `a = dx/dcol`, `b = dx/drow`, `c = dy/dcol`,
    /// `d = dy/drow`.
    ///
    /// Uses central differences in the interior; **one-sided** (forward at col/row 0,
    /// backward at col/row w-1/h-1) at the image boundary so a non-identity warp
    /// still gets its actual scale at the frame edge — the previous identity-Jacobian
    /// fallback there silently biased downstream uses (e.g. the photometric
    /// subpixel refiner's GN normal equations) on the boundary ring of support
    /// pixels with non-zero window weight. Only when an axis collapses
    /// (`w < 2` or `h < 2`, no neighbour at all on that axis) or any required
    /// neighbour is NaN does it fall back to the identity Jacobian.
    ///
    /// When the source's `x` wraps (`x_period`, an equirectangular source),
    /// each `x` difference is brought into `±period/2`, as
    /// [`patch_grid_jacobian`] does, so a texel beside the seam reads the same
    /// Jacobian as its neighbours rather than one the panorama's width across.
    fn jacobian_at(&self, col: usize, row: usize, w: usize, h: usize) -> [f32; 4] {
        let identity = [1.0f32, 0.0, 0.0, 1.0];

        // An axis with width/height < 2 has no neighbour to difference against —
        // fall back to identity wholesale for that case.
        if w < 2 || h < 2 {
            return identity;
        }

        let idx = |c: usize, r: usize| -> usize { 2 * (r * w + c) };
        let off = |c: usize, r: usize| {
            self.off_surface
                .as_ref()
                .is_some_and(|off_surface| off_surface[r * w + c])
        };

        // Per-axis difference: central where both neighbours are on the grid
        // and on the surface, one-sided toward the one that is where only one
        // is (the grid's boundary, or the edge of a patch surface), and none
        // where neither is. (Denominator: 2 for the central case, 1 for the
        // one-sided case.)
        let axis = |at: usize, len: usize, is_off: &dyn Fn(usize) -> bool| {
            let before = at > 0 && !is_off(at - 1);
            let after = at + 1 < len && !is_off(at + 1);
            match (before, after) {
                (true, true) => Some((at - 1, at + 1, 2.0f32)),
                (false, true) => Some((at, at + 1, 1.0)),
                (true, false) => Some((at - 1, at, 1.0)),
                (false, false) => None,
            }
        };
        let (Some((xl_col, xr_col, col_denom)), Some((xt_row, xb_row, row_denom))) = (
            axis(col, w, &|c| off(c, row)),
            axis(row, h, &|r| off(col, r)),
        ) else {
            return identity;
        };

        let xl = self.data[idx(xl_col, row)];
        let xr = self.data[idx(xr_col, row)];
        let yl = self.data[idx(xl_col, row) + 1];
        let yr = self.data[idx(xr_col, row) + 1];

        let xt = self.data[idx(col, xt_row)];
        let xb = self.data[idx(col, xb_row)];
        let yt = self.data[idx(col, xt_row) + 1];
        let yb = self.data[idx(col, xb_row) + 1];

        if xl.is_nan()
            || xr.is_nan()
            || yl.is_nan()
            || yr.is_nan()
            || xt.is_nan()
            || xb.is_nan()
            || yt.is_nan()
            || yb.is_nan()
        {
            return identity;
        }

        // An `x` difference that crosses the source's seam is brought into
        // `±period/2`. With no period the `f32` arithmetic is unchanged.
        let x_difference = |to: f32, from: f32| match self.x_period {
            Some(period) => wrap_difference(f64::from(to - from), period) as f32,
            None => to - from,
        };
        let a = x_difference(xr, xl) / col_denom; // dx/dcol
        let b = x_difference(xb, xt) / row_denom; // dx/drow
        let c = (yr - yl) / col_denom; // dy/dcol
        let d = (yb - yt) / row_denom; // dy/drow
        [a, b, c, d]
    }
}

/// The camera-frame rays of a `r × r` grid over `patch`: the ray at grid
/// pixel `(col, row)` is `origin + col·col_step + row·row_step`, its centre at
/// `s = (col + 0.5)·2/r − 1` along `+u` and `t` along `−v` as
/// [`WarpMap::from_patch`] steps them. Returns `[origin, col_step, row_step]`.
fn patch_grid_rays(
    patch: &OrientedPatch,
    cam_from_world: &RigidTransform,
    r: u32,
) -> [Vector3<f64>; 3] {
    // Stage 1 — geometry (no camera model). The patch → camera-frame map is
    // affine in `(s, t)`: `Q(s, t) = q0 + s·qu + t·qv`. A finite patch
    // (`w = 1`) gets `R·x + t`; a point at infinity (`w = 0`) is rotated only
    // — the weight is folded into `q0` exactly as
    // [`RigidTransform::transform_point_homogeneous`] would. Building the
    // affine basis once replaces the per-pixel corner build + pose multiply.
    let rot = cam_from_world.rotation.to_rotation_matrix();
    let q0 = rot * patch.center.coords + cam_from_world.translation * patch.w;
    let qu = (rot * patch.u_axis) * patch.half_extent[0];
    // The row index increases *downward*, so we step along `−v_axis`: the
    // patch frame is right-handed (outward normal `u × v`), and walking
    // `−v` for the raster row is what renders the front face un-mirrored —
    // walking `+v` would bake a mirror image. See `OrientedPatch`.
    let qv = (rot * patch.v_axis) * (-patch.half_extent[1]);

    // Re-express on the integer `(col, row)` grid: pixel centers sit at
    // `s = (col + 0.5)·step − 1`, `step = 2/r`, so the ray at `(col, row)` is
    // `origin + col·col_step + row·row_step`.
    let step = 2.0 / r as f64;
    let s0 = 0.5 * step - 1.0;
    let origin = q0 + (qu + qv) * s0;
    let col_step = qu * step;
    let row_step = qv * step;
    [origin, col_step, row_step]
}

/// The Jacobian of the map from a tile rendered through `patch_frame` at
/// `resolution` texels a side to the source image, at the tile's centre, in
/// image px per grid px: `[[dx/dcol, dx/drow], [dy/dcol, dy/drow]]`, `col`
/// along `+u` and `row` along `−v` as [`WarpMap::from_patch`] steps them.
///
/// The centre is read as a finite difference across the four points half a
/// grid px either side of it along each axis, which for an even `resolution`
/// are the four middle texel centres the warp map samples. Each point is
/// projected with no test against the image's bounds
/// ([`CameraIntrinsics::project_homogeneous`]), so a tile partly or wholly off
/// the photograph still has a Jacobian. `None` where one of them does not
/// project: behind a perspective camera, or outside the camera model's domain.
///
/// An equirectangular camera's `x` wraps at the longitude `±π`, a period of
/// `2π·fx` px, so each `x` difference is brought into `±π·fx` before the
/// differences are averaged; a patch straddling the seam behind the camera
/// reads the same Jacobian as one in front of it.
pub fn patch_grid_jacobian(
    patch_frame: &OrientedPatch,
    camera: &CameraIntrinsics,
    cam_from_world: &RigidTransform,
    resolution: usize,
) -> Option<[[f64; 2]; 2]> {
    if resolution == 0 {
        return None;
    }
    let step = 2.0 / resolution as f64;
    let at = |gx: f64, gy: f64| -> Option<[f64; 2]> {
        let (xyz, w) = patch_frame.corner_homogeneous(gx * step, -gy * step);
        let [x, y] = camera.project_homogeneous(cam_from_world, xyz, w)?;
        (x.is_finite() && y.is_finite()).then_some([x, y])
    };
    centre_differences(camera, at)
}

/// [`patch_grid_jacobian`] with each of the four points moved by
/// `displacement(s, t)` before it is projected.
fn grid_jacobian(
    patch_frame: &OrientedPatch,
    camera: &CameraIntrinsics,
    cam_from_world: &RigidTransform,
    resolution: usize,
    displacement: impl Fn(f64, f64) -> Vector3<f64>,
) -> Option<[[f64; 2]; 2]> {
    if resolution == 0 {
        return None;
    }
    let step = 2.0 / resolution as f64;
    let at = |gx: f64, gy: f64| -> Option<[f64; 2]> {
        let (s, t) = (gx * step, -gy * step);
        let (xyz, w) = patch_frame.corner_homogeneous(s, t);
        let [x, y] = camera.project_homogeneous(cam_from_world, xyz + displacement(s, t), w)?;
        (x.is_finite() && y.is_finite()).then_some([x, y])
    };
    centre_differences(camera, at)
}

/// The Jacobian at a tile's centre from `at`, the projections of the points
/// half a grid px either side of it, as [`patch_grid_jacobian`] reads it.
fn centre_differences(
    camera: &CameraIntrinsics,
    at: impl Fn(f64, f64) -> Option<[f64; 2]>,
) -> Option<[[f64; 2]; 2]> {
    let (p00, p10, p01, p11) = (
        at(-0.5, -0.5)?,
        at(0.5, -0.5)?,
        at(-0.5, 0.5)?,
        at(0.5, 0.5)?,
    );
    let x_period = source_x_period(camera);
    let difference = |to: [f64; 2], from: [f64; 2], k: usize| {
        let d = to[k] - from[k];
        match x_period {
            Some(period) if k == 0 => wrap_difference(d, period),
            _ => d,
        }
    };
    let by_col = |k: usize| (difference(p10, p00, k) + difference(p11, p01, k)) / 2.0;
    let by_row = |k: usize| (difference(p01, p00, k) + difference(p11, p10, k)) / 2.0;
    Some([[by_col(0), by_row(0)], [by_col(1), by_row(1)]])
}

/// [`patch_grid_jacobian`] through the patch's surface: the four points
/// half a grid px either side of the tile's centre are each moved along the
/// patch normal by the surface's height there
/// ([`PatchSurfaceHeights::height_at`]) before they are projected, so the
/// Jacobian is that of the map [`WarpMap::from_patch_surface`] builds. A point
/// off the surface is taken at height `0`, the height of the patch centre. A
/// point at infinity has no height along its normal. `None` for the surface,
/// a flat surface, or a patch whose frame gives no normal returns
/// [`patch_grid_jacobian`] itself.
pub fn patch_surface_grid_jacobian(
    patch_frame: &OrientedPatch,
    surface: Option<&PatchSurfaceHeights>,
    camera: &CameraIntrinsics,
    cam_from_world: &RigidTransform,
    resolution: usize,
) -> Option<[[f64; 2]; 2]> {
    let surface = surface.filter(|surface| !surface.is_flat());
    let (Some(surface), Some(displacement)) = (surface, surface_displacement(patch_frame)) else {
        return patch_grid_jacobian(patch_frame, camera, cam_from_world, resolution);
    };
    grid_jacobian(patch_frame, camera, cam_from_world, resolution, |s, t| {
        displacement * surface.height_at(s, t).map_or(0.0, |(h, _)| h)
    })
}

/// The world displacement of one half-extent of height along the patch
/// normal, `e·n` with `e = sqrt(|u × v|)` and `n = normalize(u × v)`, for a
/// finite patch whose frame gives a normal; `None` for a point at infinity,
/// whose heights have no meaning, and for a degenerate frame.
pub(crate) fn surface_displacement(patch: &OrientedPatch) -> Option<Vector3<f64>> {
    if patch.w == 0.0 {
        return None;
    }
    let uv = (patch.u_axis * patch.half_extent[0]).cross(&(patch.v_axis * patch.half_extent[1]));
    let area = uv.norm();
    (area > 0.0 && area.is_finite()).then(|| uv / area.sqrt())
}

/// [`surface_displacement`] in the camera frame of `cam_from_world`.
pub(crate) fn surface_normal_step(
    patch: &OrientedPatch,
    cam_from_world: &RigidTransform,
) -> Option<Vector3<f64>> {
    let rot = cam_from_world.rotation.to_rotation_matrix();
    surface_displacement(patch).map(|d| rot * d)
}

/// The two singular values of a 2×2 matrix `[[a, b], [c, d]]`, larger first:
/// for a Jacobian such as [`patch_grid_jacobian`]'s, the most and the fewest
/// image px one grid px spans over the directions in the grid.
///
/// For a 2×2 matrix `s1² + s2²` is the squared Frobenius norm and `s1·s2` is
/// `|det|`, so `s1 + s2` and `s1 − s2` are the square roots of that norm plus
/// and minus `2·|det|`.
///
/// The per-pixel SVD [`WarpMap::compute_svd`] stores is computed by a private
/// `f32` routine that also returns the major direction, and
/// `patch::view_selection` reads the larger singular value of an affine map
/// by its own closed form in `f32`. Both are the same quantity; they keep
/// their own arithmetic so their results do not change by a rounding.
pub fn singular_values_2x2(m: [[f64; 2]; 2]) -> [f64; 2] {
    let [[a, b], [c, d]] = m;
    let norm2 = a * a + b * b + c * c + d * d;
    let det = (a * d - b * c).abs();
    let sum = (norm2 + 2.0 * det).max(0.0).sqrt();
    let difference = (norm2 - 2.0 * det).max(0.0).sqrt();
    [0.5 * (sum + difference), 0.5 * (sum - difference)]
}

/// Closed-form SVD of a 2x2 matrix `[[a, b], [c, d]]`.
///
/// Returns `(sigma_major, sigma_minor, u_major_x, u_major_y)` where
/// `sigma_major >= sigma_minor >= 0` and `(u_major_x, u_major_y)` is the unit
/// **left** singular vector for `sigma_major`: for a warp Jacobian, the
/// direction in the source image along which one destination pixel's
/// footprint is longest.
///
/// The direction is the eigenvector of `M·Mᵀ = [[p, q], [q, r]]` for its
/// larger eigenvalue, taken from whichever of the two equivalent closed forms
/// `(p − r + root, 2q)` and `(2q, r − p + root)`, with
/// `root = √((p − r)² + 4q²)`, adds two terms of the same sign, so neither
/// form subtracts nearly equal numbers. It is well defined wherever the
/// singular values differ, including where the rows or the columns of `M` are
/// perpendicular. Where they are equal (`p = r` and `q = 0`), every direction
/// is a major direction and the function returns `(1, 0)`; where they nearly
/// are, the direction follows the rounding of `p − r` and `q`, which does not
/// matter, because the footprint is then nearly round and any direction
/// describes it.
///
/// The singular values alone, in `f64`, are the public
/// [`singular_values_2x2`]; this one keeps its own `f32` arithmetic, which the
/// stored per-pixel SVD uses. `pub(crate)` so view selection's
/// affine fast path takes the anisotropic footprint of its constant Jacobian
/// with the same arithmetic as [`WarpMap::compute_svd`].
pub(crate) fn svd_2x2(a: f32, b: f32, c: f32, d: f32) -> (f32, f32, f32, f32) {
    // Using the standard closed-form for 2x2 SVD via the quantities:
    //   s1 = a^2 + b^2 + c^2 + d^2  (= ||M||_F^2)
    //   s2 = sqrt((a^2 + b^2 - c^2 - d^2)^2 + 4*(a*c + b*d)^2)
    // Then sigma_major = sqrt((s1 + s2) / 2), sigma_minor = sqrt((s1 - s2) / 2).

    let s1 = (a * a + b * b + c * c + d * d) as f64;
    let diff = (a * a + b * b - c * c - d * d) as f64;
    let cross = (a * c + b * d) as f64;
    let s2 = (diff * diff + 4.0 * cross * cross).sqrt();

    let sigma_major = (((s1 + s2) * 0.5).max(0.0)).sqrt() as f32;
    let sigma_minor = (((s1 - s2) * 0.5).max(0.0)).sqrt() as f32;

    // The left singular vector for sigma_major, from M·Mᵀ in f64, where the
    // product of two f32 values is exact.
    let (a, b, c, d) = (a as f64, b as f64, c as f64, d as f64);
    let p_minus_r = (a * a + b * b) - (c * c + d * d);
    let q = a * c + b * d;
    let root = (p_minus_r * p_minus_r + 4.0 * q * q).sqrt();
    let (ux, uy) = if p_minus_r >= 0.0 {
        (p_minus_r + root, 2.0 * q)
    } else {
        (2.0 * q, root - p_minus_r)
    };

    let len = (ux * ux + uy * uy).sqrt();
    if len > 0.0 && len.is_finite() {
        (
            sigma_major,
            sigma_minor,
            (ux / len) as f32,
            (uy / len) as f32,
        )
    } else {
        (sigma_major, sigma_minor, 1.0, 0.0)
    }
}

#[cfg(test)]
mod surface_tests;
#[cfg(test)]
mod tests;
