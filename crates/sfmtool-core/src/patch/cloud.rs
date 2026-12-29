// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Oriented 3D patches (surfels) and patch clouds.
//!
//! See `specs/core/patch/patch-cloud.md`. An [`OrientedPatch`] is a small planar
//! surface element in world space; [`crate::camera::WarpMap::from_patch`]
//! projects a camera's image onto one to render its canonical appearance.

use std::path::{Path, PathBuf};

use nalgebra::{Matrix3, Point3, UnitQuaternion, Vector3};
use ndarray::{Array2, ArrayView2};

use crate::camera::CameraIntrinsics;
use crate::geometry::RigidTransform;
use crate::numeric::median_in_place;
use crate::progress::{Cancelled, Progress};
use crate::progress_note;
use crate::reconstruction::SfmrReconstruction;
use crate::spatial::PointCloud;

mod surface;
pub use surface::{SurfaceMeeting, SurfaceSide};

/// Errors from [`PatchCloud::from_reconstruction`] and
/// [`PatchCloud::from_tracks`].
#[derive(Debug)]
pub enum PatchCloudError {
    /// The caller asked the build to stop, and it did, with nothing built.
    Cancelled,
    /// An array given to [`PatchCloud::from_tracks`] does not have the length
    /// the others set: `what` names it, `expected` is the length it must have
    /// and `got` the length it has.
    InputLength {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    /// The observation offsets given to [`PatchCloud::from_tracks`] are not a
    /// prefix sum over the observations: they do not start at `0`, fall from
    /// one point to the next, or do not end at the observation count.
    /// `point_index` is the first point whose range `start..end` is wrong.
    ObservationOffsets {
        point_index: usize,
        start: usize,
        end: usize,
        observations: usize,
    },
    /// Observation `observation` given to [`PatchCloud::from_tracks`] names
    /// image `image_index`, past the `images` the cameras and poses describe.
    ImageIndexOutOfRange {
        observation: usize,
        image_index: u32,
        images: usize,
    },
    /// [`PatchExtent::FeatureSize`] could not derive a world size for point
    /// `point_index` because none of its observations yielded a usable keypoint
    /// scale. The counts break the `observations` down by cause so the message
    /// can name the actual failure:
    ///
    /// - `missing_sift_file` — the observing image's `.sift` file does not exist
    ///   at the path resolved from the workspace's `feature_prefix_dir` and the
    ///   image name. `missing_sift_example` holds the first such path. This
    ///   usually means the reconstruction's image names do not match the
    ///   workspace's feature layout, or the features were never extracted.
    /// - `unreadable_scale` — the observation's keypoint scale could not be
    ///   read although its `.sift` file exists (the file is damaged or is not
    ///   the one the reconstruction was built from, or
    ///   the observation carries no feature index), or, from
    ///   [`PatchCloud::from_tracks`], its supplied scale is `NaN`.
    /// - `coincident_with_camera` — the observation's viewing distance
    ///   `d = ‖X − C‖` is ~0, i.e. the point sits on top of the camera centre.
    ///   A pixel scale `σ` maps to a world size `σ·d/f`, which vanishes at
    ///   `d ≈ 0`, so the size is undefined. This is a degenerate *reconstruction*
    ///   (e.g. a run of frames whose poses collapsed to one point), not an I/O
    ///   problem — the scales are perfectly readable. Only the finite-point path
    ///   scales by `d`, so this is always `0` for a point at infinity.
    MissingFeatureScale {
        point_index: u32,
        observations: usize,
        missing_sift_file: usize,
        missing_sift_example: Option<PathBuf>,
        unreadable_scale: usize,
        coincident_with_camera: usize,
    },
}

impl std::fmt::Display for PatchCloudError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PatchCloudError::Cancelled => f.write_str(
                "building the patch frames was asked to stop before it had an answer, so \
                 nothing was built",
            ),
            PatchCloudError::InputLength {
                what,
                expected,
                got,
            } => write!(
                f,
                "the {what} have {got} entries, but there must be {expected}"
            ),
            PatchCloudError::ObservationOffsets {
                point_index,
                start,
                end,
                observations,
            } => write!(
                f,
                "the observation offsets give point {point_index} the observations \
                 {start}..{end}, which is not a range of the {observations} observations \
                 in order: the offsets must start at 0, never fall, and end at the \
                 observation count"
            ),
            PatchCloudError::ImageIndexOutOfRange {
                observation,
                image_index,
                images,
            } => write!(
                f,
                "observation {observation} names image {image_index}, which is out of \
                 range for {images} views"
            ),
            PatchCloudError::MissingFeatureScale {
                point_index,
                observations,
                missing_sift_file,
                missing_sift_example,
                unreadable_scale,
                coincident_with_camera,
            } => {
                let example = missing_sift_example
                    .as_deref()
                    .map(|path| format!(" (for example {})", path.display()))
                    .unwrap_or_default();
                let layout_hint = "Features are resolved from the workspace's \
                                   feature_prefix_dir and the image name; check that the \
                                   image names match the workspace layout.";
                if *missing_sift_file == *observations {
                    return write!(
                        f,
                        "cannot size point {point_index}'s patch from FeatureSize: the .sift \
                         files of its {observations} observation(s) were not found{example}. \
                         {layout_hint}"
                    );
                }
                write!(
                    f,
                    "cannot size point {point_index}'s patch from FeatureSize: none of its \
                     {observations} observation(s) gave a usable keypoint scale"
                )?;
                let mut causes: Vec<String> = Vec::new();
                if *missing_sift_file > 0 {
                    causes.push(format!(
                        "{missing_sift_file} with a .sift file that was not found{example}"
                    ));
                }
                if *unreadable_scale > 0 {
                    causes.push(format!(
                        "{unreadable_scale} with a keypoint scale that could not be read"
                    ));
                }
                if *coincident_with_camera > 0 {
                    causes.push(format!(
                        "{coincident_with_camera} at zero distance from the camera centre"
                    ));
                }
                if !causes.is_empty() {
                    write!(f, " ({})", causes.join(", "))?;
                }
                f.write_str(".")?;
                if *missing_sift_file > 0 {
                    write!(f, " {layout_hint}")?;
                }
                if *unreadable_scale > 0 {
                    f.write_str(
                        " A scale that cannot be read means the observation's .sift file is \
                         damaged or is not the one the reconstruction was built from, the \
                         observation has no feature index, or its supplied scale is NaN.",
                    )?;
                }
                if *coincident_with_camera > 0 {
                    f.write_str(
                        " A point at zero distance from its cameras means those frames' \
                         poses have collapsed onto the point, which is a defect of the \
                         reconstruction.",
                    )?;
                }
                Ok(())
            }
        }
    }
}

impl std::error::Error for PatchCloudError {}

impl From<Cancelled> for PatchCloudError {
    fn from(_: Cancelled) -> Self {
        PatchCloudError::Cancelled
    }
}

/// Errors from [`PatchCloud::from_halfvec_arrays`] and
/// [`PatchCloud::from_stored_patch_frames`].
#[derive(Debug, Clone, PartialEq)]
pub enum HalfvecArraysError {
    /// A reconstruction's patch frame columns are not parallel to its points,
    /// as [`PointSet::validate_patch_frame_columns`](crate::reconstruction::PointSet::validate_patch_frame_columns)
    /// checks: the message names the column, its shape and the point count.
    StoredFrameColumns(String),
    /// `half_u_xyz` and `half_v_xyz` must be `(N, 3)` and `centers_xyzw`
    /// `(N, 4)`, all with the same `N`; these are the shapes passed.
    Shape {
        half_u_xyz: [usize; 2],
        half_v_xyz: [usize; 2],
        centers_xyzw: [usize; 2],
    },
    /// `centers_xyzw` row `row` holds a NaN or infinite value.
    NonFinite { row: usize },
    /// `centers_xyzw` row `row` has `w = 0` and a zero direction, the
    /// homogeneous `(0, 0, 0, 0)` that denotes no point.
    ZeroDirection { row: usize },
}

impl std::fmt::Display for HalfvecArraysError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HalfvecArraysError::StoredFrameColumns(message) => write!(
                f,
                "the reconstruction's patch frame does not fit its points: {message}"
            ),
            HalfvecArraysError::Shape {
                half_u_xyz,
                half_v_xyz,
                centers_xyzw,
            } => write!(
                f,
                "half_u_xyz and half_v_xyz must have shape (N, 3) and centers_xyzw shape \
                 (N, 4), with the same N; got half_u_xyz {half_u_xyz:?}, half_v_xyz \
                 {half_v_xyz:?}, centers_xyzw {centers_xyzw:?}"
            ),
            HalfvecArraysError::NonFinite { row } => {
                write!(f, "centers_xyzw row {row} contains a NaN or infinite value")
            }
            HalfvecArraysError::ZeroDirection { row } => write!(
                f,
                "centers_xyzw row {row} is the all-zero homogeneous coordinate \
                 (0, 0, 0, 0), which denotes no point; a point at infinity (w = 0) needs a \
                 non-zero direction"
            ),
        }
    }
}

impl std::error::Error for HalfvecArraysError {}

/// An oriented planar patch (surfel) in world space.
///
/// The plane is spanned by orthonormal in-plane axes `u_axis` and `v_axis`; the
/// frame is right-handed with the outward normal `u_axis × v_axis`. The patch
/// covers the world points
/// `center + s·half_extent[0]·u_axis + t·half_extent[1]·v_axis` for
/// `(s, t) ∈ [-1, 1]²`.
///
/// The frame is right-handed (`u × v` is the geometric outward normal), but the
/// image raster increases its row index *downward*, so [`WarpMap::from_patch`]
/// steps `col` along `+u_axis` and `row` along **`−v_axis`**. That reversal is
/// what makes the baked bitmap un-mirrored — the same chirality the camera sees:
/// walking `+v` for the raster row (as if `v` were "screen-down") would render
/// the back face, i.e. a mirror image. So `v_axis` points "up" in the patch
/// plane while patch pixel rows count downward from it.
///
/// [`WarpMap::from_patch`]: crate::camera::WarpMap::from_patch
///
/// `w` is the homogeneous weight of the patch's anchor, mirroring the source 3D
/// point: `1.0` for a finite point (`center` is a Euclidean position) and `0.0`
/// for a point at infinity (`center` is a direction `d`, the patch is tangent to
/// the unit sphere around `d`, and corners are themselves directions). Rendering
/// and visibility branch on it; see [`Self::corner_homogeneous`].
#[derive(Debug, Clone, PartialEq)]
pub struct OrientedPatch {
    pub center: Point3<f64>,
    /// Unit, in-plane.
    pub u_axis: Vector3<f64>,
    /// Unit, in-plane, perpendicular to `u_axis`.
    pub v_axis: Vector3<f64>,
    /// World-space half-size along `(u, v)`.
    pub half_extent: [f64; 2],
    /// Homogeneous weight of the anchor: `1.0` finite, `0.0` at infinity.
    pub w: f64,
}

impl OrientedPatch {
    pub fn new(
        center: Point3<f64>,
        u_axis: Vector3<f64>,
        v_axis: Vector3<f64>,
        half_extent: [f64; 2],
    ) -> Self {
        Self {
            center,
            u_axis,
            v_axis,
            half_extent,
            w: 1.0,
        }
    }

    /// The same patch made square: both half-extents set to their geometric
    /// mean, so the patch keeps its area, its centre, its axes and its `w`.
    ///
    /// A patch's two half-lengths come apart when a square in a photograph is
    /// unprojected axis by axis through a lens that is not locally uniform: a
    /// fisheye far off its axis packs more angle into a radial pixel than into a
    /// tangential one. The surface is not stretched along either axis, so that
    /// difference belongs to the projection, not to the patch.
    ///
    /// ```
    /// use nalgebra::{Point3, Vector3};
    /// use sfmtool_core::patch::cloud::OrientedPatch;
    ///
    /// let patch = OrientedPatch::new(Point3::origin(), Vector3::x(), Vector3::y(), [2.0, 8.0]);
    /// assert_eq!(patch.squared().half_extent, [4.0, 4.0]);
    /// ```
    pub fn squared(&self) -> Self {
        let side = (self.half_extent[0] * self.half_extent[1]).sqrt();
        Self {
            half_extent: [side, side],
            ..self.clone()
        }
    }

    /// The patch's two half-vectors, `u_axis·half_extent[0]` and
    /// `v_axis·half_extent[1]`, as the `f32` triples the
    /// `patch_u_halfvec_xyz` / `patch_v_halfvec_xyz` columns store.
    pub fn stored_halfvecs(&self) -> [[f32; 3]; 2] {
        let triple = |v: Vector3<f64>| [v.x as f32, v.y as f32, v.z as f32];
        [
            triple(self.u_axis * self.half_extent[0]),
            triple(self.v_axis * self.half_extent[1]),
        ]
    }

    /// The patch as a reconstruction stores it: its half-vectors rounded to
    /// the `f32` the columns hold ([`Self::stored_halfvecs`]) and split back
    /// into a unit axis and a half-size the way every reader of the columns
    /// splits them (`split_halfvec`). The centre and `w` are kept, since the
    /// centre is the point's own `f64` position. An axis whose half-vector is
    /// zero has no direction to read back and is kept as it was.
    ///
    /// A step that builds a new frame in `f64` and renders the bitmap the
    /// point will store renders from this, so the bitmap is the one a later
    /// render of the stored frame makes (`--drop-patch-bitmaps` then
    /// `--add-patch-bitmaps`), byte for byte. Rendering from the unrounded
    /// frame moves each sample by up to half an `f32` step of the frame,
    /// which is enough to put a sample on the other side of an 8-bit
    /// rounding or of a sampler's level or tap-count step. Storing this patch
    /// gives back the same `f32` half-vectors, so the rounding is done once.
    ///
    /// ```
    /// use nalgebra::{Point3, Vector3};
    /// use sfmtool_core::patch::cloud::OrientedPatch;
    ///
    /// let turn = nalgebra::Rotation3::from_axis_angle(&Vector3::z_axis(), 0.3);
    /// let patch = OrientedPatch::new(
    ///     Point3::new(1.0, 2.0, 3.0),
    ///     turn * Vector3::x(),
    ///     turn * Vector3::y(),
    ///     [0.01, 0.01],
    /// );
    /// let stored = patch.at_stored_precision();
    /// assert_eq!(stored.stored_halfvecs(), patch.stored_halfvecs());
    /// assert_eq!(stored.at_stored_precision(), stored);
    /// assert_eq!(stored.center, patch.center);
    /// ```
    pub fn at_stored_precision(&self) -> Self {
        let [u, v] = self.stored_halfvecs();
        let read = |h: [f32; 3], was: Vector3<f64>| {
            let (axis, half) = split_halfvec(h);
            (if half > 0.0 { axis } else { was }, half)
        };
        let (u_axis, hu) = read(u, self.u_axis);
        let (v_axis, hv) = read(v, self.v_axis);
        Self {
            u_axis,
            v_axis,
            half_extent: [hu, hv],
            ..self.clone()
        }
    }

    /// Outward normal (`u_axis × v_axis`, normalized). The frame is right-handed;
    /// see the type docs for how the raster reverses `v` (not the normal) to
    /// render un-mirrored.
    pub fn normal(&self) -> Vector3<f64> {
        self.u_axis.cross(&self.v_axis).normalize()
    }

    /// World point for a normalized patch coordinate `(s, t) ∈ [-1, 1]²`.
    ///
    /// This is the **Euclidean** corner and is only meaningful for a finite
    /// patch (`w == 1`); for the homogeneous corner that also covers points at
    /// infinity, use [`Self::corner_homogeneous`].
    pub fn to_world(&self, s: f64, t: f64) -> Point3<f64> {
        self.center
            + self.u_axis * (s * self.half_extent[0])
            + self.v_axis * (t * self.half_extent[1])
    }

    /// The patch corner for `(s, t) ∈ [-1, 1]²` as a homogeneous world point
    /// `(xyz, w)`. For a finite patch (`w == 1`) `xyz` is the Euclidean point
    /// `center + s·u + t·v`; for a point at infinity (`w == 0`) `center` is a
    /// direction `d` and the corner `d + s·u + t·v` is again a direction. Project
    /// it by transforming with [`RigidTransform::transform_point_homogeneous`]
    /// (which applies the translation only when `w == 1`) and calling
    /// `ray_to_pixel`.
    pub fn corner_homogeneous(&self, s: f64, t: f64) -> (Vector3<f64>, f64) {
        let xyz = self.center.coords
            + self.u_axis * (s * self.half_extent[0])
            + self.v_axis * (t * self.half_extent[1]);
        (xyz, self.w)
    }

    /// The patch's square boundary, walked once counter-clockwise in `(s, t)`
    /// from the `(-1, -1)` corner, with `samples_per_edge` points per edge.
    ///
    /// The points are homogeneous with the patch's own `w`, exactly as
    /// [`Self::corner_homogeneous`] returns them: for a finite patch they are
    /// world points, and for a point at infinity (`w == 0`) they are
    /// directions, to be transformed with
    /// [`RigidTransform::transform_point_homogeneous`] and projected as rays.
    ///
    /// Each edge contributes its own start corner and the interior samples
    /// after it, and not the corner it ends on, so the result is a closed
    /// polyline of exactly `4 * samples_per_edge` points that a caller joins
    /// back to its first. Sampling the edges rather than drawing the four
    /// corners is what makes the outline true under a lens: the square is
    /// planar in the world and the projection of a straight edge is a curve
    /// under any model with distortion in it.
    ///
    /// `samples_per_edge` is clamped to at least 1, which gives the four
    /// corners.
    ///
    /// ```
    /// use nalgebra::{Point3, Vector3};
    /// use sfmtool_core::patch::cloud::OrientedPatch;
    ///
    /// let patch = OrientedPatch::new(
    ///     Point3::origin(),
    ///     Vector3::x(),
    ///     Vector3::y(),
    ///     [2.0, 3.0],
    /// );
    /// let outline = patch.boundary(4);
    /// assert_eq!(outline.len(), 16);
    /// assert_eq!(outline[0], Point3::new(-2.0, -3.0, 0.0));
    /// ```
    ///
    /// [`RigidTransform::transform_point_homogeneous`]: crate::geometry::RigidTransform::transform_point_homogeneous
    pub fn boundary(&self, samples_per_edge: usize) -> Vec<Point3<f64>> {
        let n = samples_per_edge.max(1);
        // The corners in order, so consecutive pairs are the four edges.
        let corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
        let mut out = Vec::with_capacity(4 * n);
        for edge in 0..4 {
            let (s0, t0) = corners[edge];
            let (s1, t1) = corners[(edge + 1) % 4];
            for i in 0..n {
                let f = i as f64 / n as f64;
                let (xyz, _) = self.corner_homogeneous(s0 + (s1 - s0) * f, t0 + (t1 - t0) * f);
                out.push(Point3::from(xyz));
            }
        }
        out
    }

    /// Build from a center, a normal, and an `up_hint` that pins the in-plane
    /// rotation about the normal. The result is a **finite** patch (`w == 1`).
    ///
    /// `v_axis` is `up_hint` projected onto the plane and normalized (the "up"
    /// axis — [`WarpMap::from_patch`] steps the raster row along `−v_axis`, so
    /// `up_hint` maps to the top of the rendered patch); if `up_hint` is
    /// (near-)parallel to the normal, an arbitrary in-plane axis is chosen
    /// instead. `u_axis = v_axis × normal` is the in-plane "right" axis (the
    /// raster steps `col` along `+u_axis`), and `u_axis × v_axis` recovers the
    /// (normalized) normal — a right-handed frame that renders un-mirrored and
    /// un-rotated (see the type docs).
    ///
    /// [`WarpMap::from_patch`]: crate::camera::WarpMap::from_patch
    pub fn from_center_normal(
        center: Point3<f64>,
        normal: Vector3<f64>,
        up_hint: Vector3<f64>,
        half_extent: [f64; 2],
    ) -> Self {
        let n = normalize_or(normal, Vector3::z());
        let proj = up_hint - n * up_hint.dot(&n);
        let v = if proj.norm() > 1e-9 {
            proj.normalize()
        } else {
            any_orthonormal(&n)
        };
        // "Right" axis; `u × v = n` keeps the outward normal, and the renderer
        // draws `col` along `+u` / `row` along `−v`, so `up_hint` → tile up.
        let u = v.cross(&n);
        Self {
            center,
            u_axis: u,
            v_axis: v,
            half_extent,
            w: 1.0,
        }
    }

    /// Build the tangent-sphere frame for a **point at infinity** with direction
    /// `d` (`w == 0`): outward normal `normalize(-d)`, `u, v ⊥ d` with `u × v`
    /// along `-d`, the in-plane rotation pinned by `up_hint`. `center` stores the
    /// direction `d` itself. Per the `.sfmr` format's infinity-patch convention
    /// (see `specs/formats/sfmr-file-format.md`).
    pub fn from_infinity_direction(
        direction: Point3<f64>,
        up_hint: Vector3<f64>,
        half_extent: [f64; 2],
    ) -> Self {
        let mut p = Self::from_center_normal(direction, -direction.coords, up_hint, half_extent);
        p.w = 0.0;
        p
    }

    /// Build a **finite** patch (`w == 1`) from one observation: the keypoint's
    /// ray at `depth`, framed fronto-parallel, carrying the in-plane axes and
    /// half-extents that the keypoint's 2x2 `affine_shape` unprojects to.
    ///
    /// This is the inverse of the rule the `.sfmr` format states for reading a
    /// keypoint's shape off a patch frame
    /// (`specs/formats/sfmr-file-format.md`, "Deriving keypoint shape, scale, and
    /// orientation", implemented by `patch_affine_shape` and
    /// [`SfmrReconstruction::observation_affine_shape`]):
    /// that rule projects the anchor and the two half-axis tips and takes the
    /// pixel differences as the shape's columns, so this one back-projects the
    /// two tip pixels `keypoint + column` onto the patch plane and takes the
    /// world differences as the half-axes. Round-tripping a shape through the two
    /// returns it, distortion included, because both sides go through the camera
    /// model rather than a focal-length approximation.
    ///
    /// - `cam_from_world` is the observing view's pose, the crate's convention
    ///   (`p_cam = R·p_world + t`).
    /// - `keypoint` is the observation's pixel.
    /// - `affine_shape` is `[[a11, a12], [a21, a22]]`, columns first: column 0
    ///   `(a11, a21)` becomes `u`, column 1 `(a12, a22)` becomes `v`. This is the
    ///   `.sift` layout and the layout the format's rule produces.
    /// - `depth` is the distance from the camera centre along the pixel's **unit
    ///   bearing** -- a range, not a camera-frame `z`, so the statement holds
    ///   unchanged for a fisheye.
    ///
    /// The normal is the viewing direction (the patch faces the camera squarely),
    /// which is what a single observation can say about orientation. A frame from
    /// one observation is a starting point for a normal that refinement or
    /// several views will fix, not a measurement of the surface's tilt.
    ///
    /// **Chirality.** A patch frame's `v` points *up* in the image while pixel
    /// rows count *down*, so a front-facing patch projects to a shape of negative
    /// determinant -- which is what the format's rule yields, and what round-trips
    /// exactly. A `.sift`-style scaled rotation has positive determinant, so its
    /// second column is negated here to keep the patch facing the camera; the
    /// recovered shape then differs from such an input in that column's sign, and
    /// nothing else.
    ///
    /// `None` when `depth` is not positive and finite, when the camera model has
    /// no ray for the keypoint or a tip pixel, when a tip's ray runs parallel to
    /// (or away from) the patch plane, or when the shape unprojects to a
    /// degenerate frame.
    ///
    /// ```
    /// # use sfmtool_core::camera::CameraIntrinsics;
    /// # use sfmtool_core::geometry::RigidTransform;
    /// # use sfmtool_core::patch::cloud::OrientedPatch;
    /// # fn frame_a_cluster_member(
    /// #     camera: &CameraIntrinsics,
    /// #     cam_from_world: &RigidTransform,
    /// #     keypoint: [f64; 2],
    /// #     affine_shape: [[f64; 2]; 2],
    /// #     depth: f64,
    /// # ) {
    /// // The surfel a triangulated cluster member implies: its own pixel, its
    /// // own shape, at the depth the triangulation put it.
    /// let patch = OrientedPatch::from_affine_shape_at_depth(
    ///     camera,
    ///     cam_from_world,
    ///     keypoint,
    ///     affine_shape,
    ///     depth,
    /// );
    /// # let _ = patch;
    /// # }
    /// ```
    pub fn from_affine_shape_at_depth(
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        keypoint: [f64; 2],
        affine_shape: [[f64; 2]; 2],
        depth: f64,
    ) -> Option<Self> {
        if !(depth.is_finite() && depth > 0.0) {
            return None;
        }
        let rotation = cam_from_world.to_rotation_matrix();
        // The pixel's bearing in world, and the plane it anchors: centred at the
        // ray point, normal back along the ray toward the camera centre.
        let bearing = |pixel: [f64; 2]| -> Option<Vector3<f64>> {
            let ray = camera.pixel_to_ray(pixel[0], pixel[1])?;
            let cam = Vector3::new(ray[0], ray[1], ray[2]);
            let norm = cam.norm();
            if !norm.is_finite() || norm <= 0.0 {
                return None;
            }
            let world = rotation.transpose() * (cam / norm);
            world.iter().all(|c| c.is_finite()).then_some(world)
        };
        let center_dir = bearing(keypoint)?;
        let cam_center = cam_from_world.inverse_translation_origin();
        let center = cam_center + center_dir * depth;
        let normal = -center_dir;

        // Each shape column names a tip pixel; the half-axis is where that
        // pixel's ray meets the plane, relative to the centre. `ray·normal` is
        // `-1` for the centre ray itself and falls off with the angle between
        // them, so the guard only bites on a tip that grazes or leaves the plane.
        let half_axis = |column: [f64; 2]| -> Option<Vector3<f64>> {
            let dir = bearing([keypoint[0] + column[0], keypoint[1] + column[1]])?;
            let denom = dir.dot(&normal);
            if !denom.is_finite() || denom > -1e-12 {
                return None;
            }
            let lambda = -depth / denom;
            Some((cam_center + dir * lambda) - center)
        };
        let u = half_axis([affine_shape[0][0], affine_shape[1][0]])?;
        let mut v = half_axis([affine_shape[0][1], affine_shape[1][1]])?;

        // Keep the frame facing the camera (see "Chirality" above).
        if u.cross(&v).dot(&normal) < 0.0 {
            v = -v;
        }

        let (hu, hv) = (u.norm(), v.norm());
        if !(hu.is_finite() && hu > 0.0 && hv.is_finite() && hv > 0.0) {
            return None;
        }
        Some(Self {
            center,
            u_axis: u / hu,
            v_axis: v / hv,
            half_extent: [hu, hv],
            w: 1.0,
        })
    }

    /// Whether the `cam_from_world` camera looks at the patch's front face — its
    /// outward normal points toward the camera centre.
    ///
    /// A point at infinity (`w == 0`) is always front-facing: its outward normal
    /// is `normalize(-d)` and every viewing ray is parallel to `d`, so the front
    /// face faces every observer. Whether the camera actually looks toward `+d`
    /// (cheirality) is enforced by the projection (`ray_to_pixel`), not here.
    pub fn is_front_facing(&self, cam_from_world: &RigidTransform) -> bool {
        if self.w == 0.0 {
            return true;
        }
        let cam_center = cam_from_world.inverse_translation_origin();
        (cam_center - self.center).dot(&self.normal()) > 0.0
    }

    /// This patch moved, keeping its axes and size, so that its centre lies on
    /// `keypoint`'s ray in the view described by `camera` and `cam_from_world`
    /// and projects exactly onto `keypoint`.
    ///
    /// For a finite patch the centre `c` moves within the plane through `c`
    /// that faces the camera centre `C`: with `v = (c − C)/|c − C|` and `r` the
    /// keypoint's ray, the moved centre is `q = C + r·((c − C)·v)/(r·v)`. The
    /// move `q − c` is perpendicular to the line of sight to the centre, so it
    /// is as short as the gap allows whatever the patch's obliquity, and the
    /// moved patch is a parallel copy of the patch, off its plane wherever the
    /// move has a part along the normal. For a point at infinity the centre
    /// moves on the tangent sphere to the re-normalized direction
    /// `normalize(d + a·û + b·v̂)`, which keeps `center` the unit direction that
    /// rendering and projection read it as. Only [`center`](Self::center)
    /// moves; `w`, both axes and both half-extents are preserved.
    ///
    /// The offset is world-space ([`Self::keypoint_slide_offset`]), with no grid
    /// resolution in the signature, so any caller holding a view and a measured
    /// keypoint gets the frame that view actually sees the patch content in.
    ///
    /// `None` when the keypoint's ray points away from the facing plane
    /// (`r·v <= 0`, a ray at or past a right angle to the line of sight), when
    /// the camera centre is the patch centre, or when the ray points away from
    /// a direction patch.
    ///
    /// ```
    /// # use sfmtool_core::camera::CameraIntrinsics;
    /// # use sfmtool_core::geometry::RigidTransform;
    /// # use sfmtool_core::patch::cloud::OrientedPatch;
    /// # fn render_tile(
    /// #     patch: &OrientedPatch,
    /// #     camera: &CameraIntrinsics,
    /// #     cam_from_world: &RigidTransform,
    /// #     keypoint: [f64; 2],
    /// # ) {
    /// // Render this observation's tile through the keypoint-anchored frame,
    /// // falling back to the geometric one when the ray cannot be followed.
    /// let anchored = patch.anchored_at_keypoint(camera, cam_from_world, keypoint);
    /// let frame = anchored.as_ref().unwrap_or(patch);
    /// # let _ = frame;
    /// # }
    /// ```
    pub fn anchored_at_keypoint(
        &self,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        keypoint: [f64; 2],
    ) -> Option<Self> {
        let offset = self.keypoint_slide_offset(camera, cam_from_world, keypoint)?;
        let mut out = self.clone();
        out.center = self.center + offset;
        if self.w == 0.0 {
            // `center` is a *direction*, and `d + a·û + b·v̂` is that direction
            // scaled by `1/(ray·d)`. Rendering (`WarpMap::from_patch`) and the
            // half-extents are stated against a unit `d`, so restore the norm;
            // the pixel it projects to is unchanged, since scaling a bearing
            // does not move its ray.
            let norm = out.center.coords.norm();
            if norm <= 1e-12 {
                return None;
            }
            out.center = Point3::from(out.center.coords / norm);
        }
        Some(out)
    }

    /// The patch as the view described by `camera` and `cam_from_world` sees it,
    /// given that view's keypoint: [`Self::anchored_at_keypoint`] where the
    /// keypoint's ray meets the patch in front of the camera, and the patch
    /// itself where there is no keypoint or `anchored_at_keypoint` refuses.
    ///
    /// A keypoint marks where its photograph sees the patch's centre, so a gap
    /// between the keypoint and the centre's projection means that photograph
    /// sees the patch slid across its line of sight until its centre sits on
    /// the keypoint's ray. This is that slid patch. It is the one square a view's
    /// tile is cut through and the outline a viewer draws over the photograph,
    /// so the two come from this function and cannot differ. The bench's hand
    /// edits read a pointer on that outline against the same slid patch through
    /// [`Self::anchored_at_keypoint`] directly, and refuse where this falls
    /// back, so a sighting whose outline is the unslid patch refuses a drag.
    ///
    /// ```
    /// # use sfmtool_core::camera::CameraIntrinsics;
    /// # use sfmtool_core::geometry::RigidTransform;
    /// # use sfmtool_core::patch::cloud::OrientedPatch;
    /// # fn cut(patch: &OrientedPatch, camera: &CameraIntrinsics, pose: &RigidTransform) {
    /// let seen = patch.seen_at_keypoint(camera, pose, Some([412.0, 230.5]));
    /// # let _ = seen;
    /// # }
    /// ```
    pub fn seen_at_keypoint(
        &self,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        keypoint: Option<[f64; 2]>,
    ) -> Self {
        keypoint
            .and_then(|kp| self.anchored_at_keypoint(camera, cam_from_world, kp))
            .unwrap_or_else(|| self.clone())
    }

    /// The centre of the square the view sees once this patch's centre has
    /// moved by `displacement`, carrying the slide its `keypoint` names: the
    /// slide's move `o` ([`Self::keypoint_slide_offset`]) kept with the
    /// patch, less its part along the new line of sight `v'` from the camera
    /// to the moved centre `c'`, so `c' + o − v'·(o·v')`.
    ///
    /// That point lies in the plane through `c'` facing the camera, so the
    /// moved patch slid onto the keypoint it projects to is centred exactly
    /// there: carrying a keypoint as the projection of this point and sliding
    /// again give the same square. Carrying `q + d` instead, the slid centre
    /// moved by the displacement, would not, since `q + d` is off that plane
    /// by `o·v'`. For a direction patch (`w == 0`) the slid direction moved
    /// by the displacement, `q + d`, which a renormalized centre makes the
    /// same direction. `None` where the slide refuses the keypoint.
    pub fn carried_slide_center(
        &self,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        keypoint: [f64; 2],
        displacement: Vector3<f64>,
    ) -> Option<Point3<f64>> {
        if self.w == 0.0 {
            let slid = self.anchored_at_keypoint(camera, cam_from_world, keypoint)?;
            return Some(slid.center + displacement);
        }
        let offset = self.keypoint_slide_offset(camera, cam_from_world, keypoint)?;
        let moved = self.center + displacement;
        let sight = (moved - cam_from_world.inverse_translation_origin()).try_normalize(1e-12)?;
        Some(moved + offset - sight * offset.dot(&sight))
    }

    /// The world-space offset from `center` to the centre of the patch slid onto
    /// `keypoint`'s ray, the move [`Self::anchored_at_keypoint`] makes.
    ///
    /// For a finite patch it is `q − c` with `q = C + r·((c − C)·v)/(r·v)`, `C`
    /// the camera centre, `r` the keypoint's world ray and `v` the unit
    /// direction from `C` to the centre `c`: the point where the ray meets the
    /// plane through `c` facing the camera. The offset is perpendicular to `v`,
    /// and in general it is **not** in the patch's plane. For a direction patch
    /// (`w == 0`) it is [`Self::keypoint_plane_offset`], whose tangent plane
    /// already faces every camera.
    ///
    /// `None` when `r·v <= 0`, when the camera centre is the patch centre, when
    /// the meeting is not finite, or, for a direction patch, on
    /// [`Self::keypoint_plane_offset`]'s refusal.
    pub fn keypoint_slide_offset(
        &self,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        keypoint: [f64; 2],
    ) -> Option<Vector3<f64>> {
        if self.w == 0.0 {
            return self.keypoint_plane_offset(camera, cam_from_world, keypoint);
        }
        let ray_cam = camera.pixel_to_ray(keypoint[0], keypoint[1])?;
        let dir = cam_from_world.to_rotation_matrix().transpose()
            * Vector3::new(ray_cam[0], ray_cam[1], ray_cam[2]);
        let eye = cam_from_world.inverse_translation_origin();
        let sight = self.center - eye;
        let depth = sight.norm();
        if !(depth.is_finite() && depth > 0.0) {
            return None;
        }
        let along = dir.dot(&(sight / depth));
        if !(along.is_finite() && along > 0.0) {
            return None;
        }
        let offset = (eye + dir * (depth / along)) - self.center;
        offset.iter().all(|c| c.is_finite()).then_some(offset)
    }

    /// The world-space offset from `center` to where `pixel`'s back-projected
    /// ray meets this patch: the in-plane hit point for a finite patch, and
    /// `a·û + b·v̂` with `a = (ray·û)/(ray·d)`, `b = (ray·v̂)/(ray·d)` for a
    /// direction patch (`w == 0`), whose sum with `d` is the ray's own bearing.
    /// `None` when the ray is parallel to the plane, meets it behind the camera,
    /// or points away from a direction patch.
    ///
    /// This is how a **pointer** is read against a square: a viewer dragging a
    /// projected outline unprojects the pointer onto that square's own plane
    /// and reads the offset on its axes. Called on the slid patch
    /// ([`Self::anchored_at_keypoint`]) it reads a pixel against the square a
    /// photograph shows, in that square's own plane, which is parallel to the
    /// patch's. Stating the unprojection once keeps the outline a person drags
    /// and the frame the drag produces exactly consistent.
    pub fn keypoint_plane_offset(
        &self,
        camera: &CameraIntrinsics,
        cam_from_world: &RigidTransform,
        pixel: [f64; 2],
    ) -> Option<Vector3<f64>> {
        let ray_cam = camera.pixel_to_ray(pixel[0], pixel[1])?;
        let r = cam_from_world.to_rotation_matrix();
        // World ray direction: R^T · ray_cam (camera-to-world rotation).
        let dir = r.transpose() * Vector3::new(ray_cam[0], ray_cam[1], ray_cam[2]);
        if self.w == 0.0 {
            // Point at infinity: `center` is the unit direction `d`, the patch
            // corner `d + a·û + b·v̂` is a direction, and the observed ray is
            // parallel to it: `dir = λ·(d + a·û + b·v̂)`. Solved as the 3x3
            // system `[d û v̂]·(λ, λa, λb) = dir` rather than by projecting
            // `dir` onto the axes, because a stored tangent frame is not
            // always exactly perpendicular to its bearing (a bundle adjustment
            // that moved the direction leaves the half-vectors where they
            // were), and with `a`, `b` a few thousandths the perpendicular
            // assumption's error is of their own size. `λ ≤ 0` means the ray
            // points away from `d`; a singular frame has no answer.
            let d = self.center.coords;
            let basis = Matrix3::from_columns(&[d, self.u_axis, self.v_axis]);
            let solved = basis.lu().solve(&dir)?;
            let lambda = solved[0];
            if !lambda.is_finite() || lambda <= 1e-12 {
                return None;
            }
            Some(self.u_axis * (solved[1] / lambda) + self.v_axis * (solved[2] / lambda))
        } else {
            // Finite point: intersect the ray with the patch plane and offset
            // from the centre.
            let cam_c = cam_from_world.inverse_translation_origin();
            let n = self.normal();
            let denom = dir.dot(&n);
            if denom.abs() < 1e-12 {
                return None;
            }
            let s = (self.center - cam_c).dot(&n) / denom;
            // The plane must be hit FORWARD along the bearing, under every lens
            // model. A hit behind the camera centre is a mirrored "hit" that is
            // not an observation of this patch at all: a ray-path periphery
            // bearing can make one, and so can a perspective keypoint read
            // against a patch that has been moved or turned since it was
            // measured, or one a descriptor search placed.
            if s <= 0.0 {
                return None;
            }
            let hit = cam_c + dir * s;
            Some(hit - self.center)
        }
    }
}

/// A stored half-vector split into its unit axis and its length, in `f64`:
/// the one split every reader of the `patch_u_halfvec_xyz` /
/// `patch_v_halfvec_xyz` columns makes, so a frame read from the columns and
/// one passed through [`OrientedPatch::at_stored_precision`] are the same
/// `f64` values. The axis is not finite where the length is zero; the caller
/// decides what a zero half-vector means.
pub(crate) fn split_halfvec(h: [f32; 3]) -> (Vector3<f64>, f64) {
    let h = Vector3::new(f64::from(h[0]), f64::from(h[1]), f64::from(h[2]));
    let n = h.norm();
    (h / n, n)
}

fn normalize_or(v: Vector3<f64>, fallback: Vector3<f64>) -> Vector3<f64> {
    let n = v.norm();
    if n > 1e-12 {
        v / n
    } else {
        fallback
    }
}

/// An arbitrary unit vector orthogonal to the (unit) vector `n`.
fn any_orthonormal(n: &Vector3<f64>) -> Vector3<f64> {
    let a = if n.x.abs() < 0.9 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    (a - n * a.dot(n)).normalize()
}

/// A collection of oriented patches, optionally linked to reconstruction points.
#[derive(Debug, Clone, Default)]
pub struct PatchCloud {
    pub patches: Vec<OrientedPatch>,
    /// Optional per-patch link back to a reconstruction 3D-point id (empty if
    /// unused). When present, parallel to `patches`.
    pub point_indexes: Vec<u32>,
}

impl PatchCloud {
    pub fn len(&self) -> usize {
        self.patches.len()
    }

    pub fn is_empty(&self) -> bool {
        self.patches.is_empty()
    }

    pub fn patch(&self, i: usize) -> &OrientedPatch {
        &self.patches[i]
    }

    /// Build a patch cloud from a reconstruction's 3D points.
    ///
    /// One patch per finite point: center = position, in-plane up from the
    /// first observing camera, normal and half-size per the given policies.
    /// `point_indexes` records the source point index for each patch.
    ///
    /// When `exclude_points_at_infinity` is `false`, each point at infinity
    /// (`w = 0`) additionally gets a tangent-sphere frame (`w = 0` patch) around
    /// its direction `d` — outward normal `normalize(-d)`, `u, v ⊥ d`, with an
    /// angular half-size from `extent` (the range-free form of each policy);
    /// see the format's infinity-patch convention. Every patch operation handles
    /// these, so `false` is the default at the binding layer. Pass `true` to emit
    /// finite points only — needed by an operation that scatters per-point results
    /// back and must leave infinity points untouched (e.g. normal refinement's
    /// normal write-back), or that wants the historical finite-only behavior.
    ///
    /// Errors with [`PatchCloudError::MissingFeatureScale`] under
    /// [`PatchExtent::FeatureSize`] if a point (finite, or at infinity when
    /// included) has no observation that yields a usable size — either its
    /// keypoint scale is unreadable in every view, or (finite points only) it
    /// coincides with every observing camera centre so the distance-scaled size
    /// vanishes. The error carries the per-cause breakdown.
    ///
    /// `progress` is where this build names its stages and hears that it should
    /// stop. [`PatchExtent::FeatureSize`] opens `read feature scales` over the
    /// `.sift` walk and the per-observation scale lookup that follows it, and
    /// every policy opens the stages [`Self::from_tracks`] names after it. The
    /// flag is polled between the images of the walk and at intervals through
    /// each pass over the points, and a build that is asked to stop returns
    /// [`PatchCloudError::Cancelled`] with nothing built. Pass
    /// `&Progress::none()` to report nothing and never stop.
    pub fn from_reconstruction(
        recon: &SfmrReconstruction,
        normal: PatchNormal,
        extent: PatchExtent,
        exclude_points_at_infinity: bool,
        progress: &Progress<'_>,
    ) -> Result<Self, PatchCloudError> {
        // Per-point geometry.
        let positions: Vec<Point3<f64>> =
            recon.point_set.points.iter().map(|p| p.position).collect();
        let weights: Vec<f64> = recon.point_set.points.iter().map(|p| p.w).collect();
        let stored_normals: Vec<Vector3<f64>> = recon
            .point_set
            .points
            .iter()
            .map(|p| Vector3::new(p.normal.x as f64, p.normal.y as f64, p.normal.z as f64))
            .collect();

        // Per-observation image index (flat, grouped by point — `recon.tracks` is
        // sorted by point then image, so `observation_offsets` groups it).
        let obs_images: Vec<u32> = recon
            .point_set
            .tracks
            .iter()
            .map(|o| o.image_index)
            .collect();

        // Per-image pose and intrinsics (the image's camera with its adjustment
        // applied, one per image so the shared routine indexes everything by
        // image).
        let cam_quats: Vec<UnitQuaternion<f64>> = recon
            .image_set
            .images
            .iter()
            .map(|im| im.quaternion_wxyz)
            .collect();
        let cam_translations: Vec<Vector3<f64>> = recon
            .image_set
            .images
            .iter()
            .map(|im| im.translation_xyz)
            .collect();
        let cam_intrinsics: Vec<CameraIntrinsics> = (0..recon.image_set.images.len())
            .map(|i| recon.image_intrinsics(i).into_owned())
            .collect();

        // FeatureSize is the one policy that reads the workspace `.sift` files:
        // resolve every observation's keypoint scale (σ = column-0 norm of the
        // affine shape) into a per-observation `Option` (`None` = unreadable),
        // exactly as the historical inline lookup did — the `.sift` files are read
        // once per image and shared across the finite and infinity paths. Feature
        // scales index `.sift` files, so FeatureSize applies to sift_files
        // reconstructions; an embedded_patches recon has no scales, so every
        // observation resolves to `None` and the "no readable scale" error fires.
        //
        // A σ-pixel keypoint is back-projected to world through the observing
        // view's own pixel Jacobian (`pixel_radius_to_world` at `radius_px = σ`),
        // the same rule `PixelRadius` uses — see `PatchExtent::FeatureSize`. That
        // is camera-agnostic by construction: a fisheye (FoV > 180°) sees points
        // past 90° off axis at z ≤ 0, where a pinhole `σ·z/f` gated on z > 0 could
        // not size them at all, while a perspective view's own `σ·|z|/f` keeps the
        // `sec θ` magnification of its image plane that a bare range reading drops.
        //
        // That walk is what this call costs whenever it happens at all: on a
        // 4054-image, 1.07M-point, 16.3M-observation capture it is 3.4 s of a
        // 4.5 s build, against 0.95 s to size and frame every point, which is
        // the 25/32 below. Written as exact thirty-seconds because the weights
        // are normalised in `f32` and two that sum to one only approximately
        // leave the finished bar a hair short of its end. A policy that reads
        // no scales skips the walk entirely, so it is given no share of the bar
        // rather than a share nothing would ever move.
        let reads_scales = matches!(extent, PatchExtent::FeatureSize { .. });
        let [scales, framing] = if reads_scales {
            progress.split([0.78125, 0.21875])
        } else {
            progress.split([0.0, 1.0])
        };

        // Per image, the `.sift` path that was tried and not found, so a sizing
        // failure can say which files are absent. Empty when no scales are read.
        let mut missing_sift: Vec<Option<PathBuf>> = Vec::new();
        let obs_scales: Vec<Option<f64>> = if reads_scales {
            let n_images = recon.image_set.images.len();
            let n_obs = recon.point_set.tracks.len();
            let mut phase = scales.phase("read feature scales");
            progress_note!(phase, "{n_images} images");
            // Reading the files is all but the last hundredth of the stage;
            // turning what was read into one scale per observation is the rest.
            let [reading, mapping] = phase.split([0.98, 0.02]);
            let mut img_scales: Vec<Option<Vec<f64>>> = Vec::with_capacity(n_images);
            for i in 0..n_images {
                // Between the images rather than inside one file's read: a
                // `.sift` read is one call, so this is where a cancel lands.
                reading.check_cancel()?;
                match read_image_scales(recon, i) {
                    ImageScales::Read(scales) => {
                        img_scales.push(Some(scales));
                        missing_sift.push(None);
                    }
                    ImageScales::FileNotFound(path) => {
                        img_scales.push(None);
                        missing_sift.push(Some(path));
                    }
                    ImageScales::Unreadable => {
                        img_scales.push(None);
                        missing_sift.push(None);
                    }
                }
                reading.count(i as u64 + 1, Some(n_images as u64), "image");
            }
            let feature_indexes = recon.feature_indexes();
            let pass = PassProgress::new(&mapping, n_obs);
            let mut resolved = Vec::with_capacity(n_obs);
            for j in 0..n_obs {
                pass.at(j)?;
                let img = recon.point_set.tracks[j].image_index as usize;
                resolved.push(feature_indexes.map(|f| f[j]).and_then(|feature_index| {
                    img_scales
                        .get(img)
                        .and_then(|s| s.as_ref())
                        .and_then(|scales| scales.get(feature_index as usize).copied())
                }));
            }
            pass.done();
            resolved
        } else {
            Vec::new()
        };

        let scene = PatchScene {
            positions: &positions,
            weights: &weights,
            stored_normals: &stored_normals,
            obs_offsets: &recon.point_set.observation_offsets,
            obs_images: &obs_images,
            obs_scales: &obs_scales,
            missing_sift: &missing_sift,
            cam_quats: &cam_quats,
            cam_translations: &cam_translations,
            cam_intrinsics: &cam_intrinsics,
        };
        build_patch_cloud(&scene, normal, extent, exclude_points_at_infinity, &framing)
    }

    /// Build a patch cloud from in-memory arrays instead of a reconstruction.
    ///
    /// The array counterpart of [`Self::from_reconstruction`]: the same normal and
    /// extent policies, up-hint (first observing camera), infinity tangent-sphere
    /// frames, sizing, and error taxonomy — one shared routine, fed by
    /// caller-supplied geometry rather than a solved `SfmrReconstruction`.
    ///
    /// - `positions` / `weights` are per point (`P`): `weights[i] == 0.0` marks a
    ///   point at infinity (its `positions[i]` is a direction).
    /// - `obs_offsets` (`P + 1`, prefix sum) groups the flat per-observation
    ///   `obs_images` (`M`) by point; point `p`'s observations are
    ///   `obs_images[obs_offsets[p]..obs_offsets[p + 1]]`.
    /// - `cam_quats` / `cam_translations` / `cam_intrinsics` (`N`) give each
    ///   image's `cam_from_world` rotation, translation, and **camera model** —
    ///   one entry per image, so a camera shared by several images is repeated.
    ///   Both view-dependent extent policies ([`PatchExtent::PixelRadius`] and
    ///   [`PatchExtent::FeatureSize`]) differentiate the model
    ///   ([`CameraIntrinsics::pixel_radius_to_world`]); the scalar policies read
    ///   it not at all. Taking the whole camera rather than a bare focal is what
    ///   makes this entry point agree with [`Self::from_reconstruction`] on the
    ///   same geometry — a focal alone cannot say how the lens magnifies.
    /// - `stored_normals` (`P`) is read only by [`PatchNormal::Stored`]; a
    ///   zero/missing row falls back to the mean viewing direction.
    /// - `obs_scales` (`M`, `NaN` = unreadable) supplies the keypoint scale that
    ///   [`PatchExtent::FeatureSize`] otherwise reads from `.sift`; a `NaN` entry
    ///   counts as an unreadable scale, so the [`PatchCloudError::MissingFeatureScale`]
    ///   error and its per-cause breakdown are unchanged.
    ///
    /// The resulting patches' `point_indexes` are row indexes into `positions`.
    ///
    /// Errors with [`PatchCloudError::InputLength`] when an array's length
    /// disagrees with the counts above, [`PatchCloudError::ObservationOffsets`]
    /// when `obs_offsets` is not a prefix sum from `0` to `M`, and
    /// [`PatchCloudError::ImageIndexOutOfRange`] when an entry of `obs_images`
    /// is not below `N`. A point with no observation is allowed: its patch takes
    /// world `+y` as its in-plane up.
    ///
    /// `progress` covers the passes this makes over the arrays: `patch spatial
    /// index` (built only for [`PatchNormal::Geometric`] and
    /// [`PatchExtent::RelativeToSpacing`]), `patch sizes` (only for
    /// [`PatchExtent::FeatureSize`]), `finite patch frames`, and `infinity patch frames`
    /// where any point is at infinity. Each reports within a share
    /// proportional to what it costs when it runs. The cancel flag is polled at
    /// intervals through each pass, and a build that is asked to stop returns
    /// [`PatchCloudError::Cancelled`]. Pass `&Progress::none()` to report
    /// nothing and never stop.
    #[allow(clippy::too_many_arguments)]
    pub fn from_tracks(
        positions: &[Point3<f64>],
        weights: &[f64],
        stored_normals: Option<&[Vector3<f64>]>,
        obs_offsets: &[usize],
        obs_images: &[u32],
        obs_scales: Option<&[f64]>,
        cam_quats: &[UnitQuaternion<f64>],
        cam_translations: &[Vector3<f64>],
        cam_intrinsics: &[CameraIntrinsics],
        normal: PatchNormal,
        extent: PatchExtent,
        exclude_points_at_infinity: bool,
        progress: &Progress<'_>,
    ) -> Result<Self, PatchCloudError> {
        check_tracks_input(
            positions.len(),
            weights.len(),
            stored_normals.map(<[_]>::len),
            obs_offsets,
            obs_images,
            obs_scales.map(<[_]>::len),
            cam_quats.len(),
            cam_translations.len(),
            cam_intrinsics.len(),
        )?;
        // A NaN scale counts as an unreadable scale, mirroring the `.sift` path's
        // "missing scale" so the MissingFeatureScale taxonomy is unchanged.
        let obs_scales_opt: Vec<Option<f64>> = obs_scales
            .map(|s| {
                s.iter()
                    .map(|&v| if v.is_nan() { None } else { Some(v) })
                    .collect()
            })
            .unwrap_or_default();
        let scene = PatchScene {
            positions,
            weights,
            stored_normals: stored_normals.unwrap_or(&[]),
            obs_offsets,
            obs_images,
            obs_scales: &obs_scales_opt,
            missing_sift: &[],
            cam_quats,
            cam_translations,
            cam_intrinsics,
        };
        build_patch_cloud(&scene, normal, extent, exclude_points_at_infinity, progress)
    }

    /// Serialize to the per-point in-plane half-extent vector arrays
    /// (`patch_u_halfvec_xyz`, `patch_v_halfvec_xyz`) stored beside the other
    /// `points3d/` arrays.
    ///
    /// The arrays are **per 3D point** (parallel to the points arrays), so the
    /// patches are scattered into `point_count` rows by their `point_indexes`; every
    /// row this cloud has no patch for is left as a zero row (a row is "present"
    /// iff its `u` is non-zero). The center is not stored (it is the point's own
    /// position — a Euclidean point for a finite point, a direction for a point
    /// at infinity); each unit axis and its half-extent are folded into one
    /// half-extent vector (`u = u_axis · half_extent[0]`). Bitmaps are not
    /// produced here.
    pub fn to_halfvec_arrays(&self, point_count: usize) -> (Array2<f32>, Array2<f32>) {
        let mut u_xyz = Array2::<f32>::zeros((point_count, 3));
        let mut v_xyz = Array2::<f32>::zeros((point_count, 3));
        for (k, patch) in self.patches.iter().enumerate() {
            let i = self.point_indexes.get(k).copied().unwrap_or(k as u32) as usize;
            if i >= point_count {
                continue;
            }
            let [u, v] = patch.stored_halfvecs();
            for c in 0..3 {
                u_xyz[[i, c]] = u[c];
                v_xyz[[i, c]] = v[c];
            }
        }
        (u_xyz, v_xyz)
    }

    /// Reconstruct a patch cloud from the per-point half-extent vector arrays,
    /// keeping only the present rows (non-zero `u`) and recording each one's
    /// point index in `point_indexes`. `centers_xyzw[i]` is point `i`'s
    /// homogeneous position, which supplies its patch's centre and `w`: a row
    /// with `w != 0` is the finite point `(x/w, y/w, z/w)` and gives a finite
    /// patch (`w = 1`); a row with `w = 0` is a point at infinity whose
    /// direction `(x, y, z)` is normalized to the unit centre of a patch with
    /// `w = 0`. The half-extent vectors are split back into a unit axis and a
    /// half-size.
    ///
    /// Errors when an array is not three (`half_u_xyz`, `half_v_xyz`) or four
    /// (`centers_xyzw`) columns wide, when the row counts differ, when a
    /// `centers_xyzw` row holds a NaN or infinite value, or when a `w = 0` row
    /// has a zero direction.
    ///
    /// ```
    /// use ndarray::array;
    /// use sfmtool_core::patch::PatchCloud;
    ///
    /// let u = array![[0.5f32, 0.0, 0.0], [0.0, 0.1, 0.0]];
    /// let v = array![[0.0f32, 0.5, 0.0], [0.0, 0.0, 0.1]];
    /// // Point 0 is finite at (2, 4, 6); point 1 is at infinity along +x.
    /// let centers_xyzw = array![[4.0, 8.0, 12.0, 2.0], [3.0, 0.0, 0.0, 0.0]];
    /// let cloud =
    ///     PatchCloud::from_halfvec_arrays(u.view(), v.view(), centers_xyzw.view()).unwrap();
    /// assert_eq!(cloud.patches[0].w, 1.0);
    /// assert_eq!(cloud.patches[0].center.coords.as_slice(), &[2.0, 4.0, 6.0]);
    /// assert_eq!(cloud.patches[1].w, 0.0);
    /// assert_eq!(cloud.patches[1].center.coords.as_slice(), &[1.0, 0.0, 0.0]);
    /// ```
    pub fn from_halfvec_arrays(
        half_u_xyz: ArrayView2<'_, f32>,
        half_v_xyz: ArrayView2<'_, f32>,
        centers_xyzw: ArrayView2<'_, f64>,
    ) -> Result<Self, HalfvecArraysError> {
        let shape = |a: &[usize]| [a[0], a[1]];
        let (u_shape, v_shape, c_shape) = (
            shape(half_u_xyz.shape()),
            shape(half_v_xyz.shape()),
            shape(centers_xyzw.shape()),
        );
        if u_shape[1] != 3
            || v_shape[1] != 3
            || c_shape[1] != 4
            || v_shape[0] != u_shape[0]
            || c_shape[0] != u_shape[0]
        {
            return Err(HalfvecArraysError::Shape {
                half_u_xyz: u_shape,
                half_v_xyz: v_shape,
                centers_xyzw: c_shape,
            });
        }
        let mut centers = Vec::with_capacity(c_shape[0]);
        let mut weights = Vec::with_capacity(c_shape[0]);
        for (row, c) in centers_xyzw.outer_iter().enumerate() {
            let (x, y, z, w) = (c[0], c[1], c[2], c[3]);
            if !(x.is_finite() && y.is_finite() && z.is_finite() && w.is_finite()) {
                return Err(HalfvecArraysError::NonFinite { row });
            }
            if w != 0.0 {
                centers.push(Point3::new(x / w, y / w, z / w));
                weights.push(1.0);
            } else {
                let dir = Vector3::new(x, y, z);
                let norm = dir.norm();
                if norm == 0.0 {
                    return Err(HalfvecArraysError::ZeroDirection { row });
                }
                centers.push(Point3::from(dir / norm));
                weights.push(0.0);
            }
        }
        Ok(Self::from_halfvec_rows(
            half_u_xyz, half_v_xyz, &centers, &weights,
        ))
    }

    /// [`Self::from_halfvec_arrays`] over arrays already known to agree: `u`
    /// and `v` with one row per point, and each point's centre (Euclidean
    /// position, or unit direction) and weight (`1` finite, `0` at infinity).
    fn from_halfvec_rows(
        half_u_xyz: ArrayView2<'_, f32>,
        half_v_xyz: ArrayView2<'_, f32>,
        centers: &[Point3<f64>],
        weights: &[f64],
    ) -> Self {
        let mut patches = Vec::new();
        let mut point_indexes = Vec::new();
        for i in 0..half_u_xyz.shape()[0] {
            let row = |a: &ArrayView2<'_, f32>| [a[[i, 0]], a[[i, 1]], a[[i, 2]]];
            let u = row(&half_u_xyz);
            if !crate::reconstruction::patch_frame_is_stored(u) {
                continue;
            }
            let (u_axis, hu) = split_halfvec(u);
            let v = row(&half_v_xyz);
            let (v_unit, hv) = split_halfvec(v);
            let v_axis = if hv > 1e-12 {
                v_unit
            } else {
                Vector3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2]))
            };
            let mut patch = OrientedPatch::new(centers[i], u_axis, v_axis, [hu, hv]);
            patch.w = weights[i];
            patches.push(patch);
            point_indexes.push(i as u32);
        }
        PatchCloud {
            patches,
            point_indexes,
        }
    }

    /// The patch cloud a reconstruction stores: one patch per point whose
    /// stored frame is present, built as [`Self::from_halfvec_arrays`] builds
    /// it from the `patch_u_halfvec_xyz` / `patch_v_halfvec_xyz` columns and
    /// the point positions, so the patches of points at infinity have `w = 0`.
    /// `Ok(None)` when the reconstruction carries no patch frame. Geometry
    /// only: bitmaps are not loaded into the cloud.
    ///
    /// Errors with [`HalfvecArraysError::StoredFrameColumns`] when one of the
    /// two columns is present without the other or does not have one `(3,)`
    /// row per point
    /// ([`PointSet::validate_patch_frame_columns`](crate::reconstruction::PointSet::validate_patch_frame_columns)).
    /// A value read from a file or made by the reconstruction's own edits
    /// always passes; the check is for a value whose columns were set by hand.
    pub fn from_stored_patch_frames(
        recon: &crate::SfmrReconstruction,
    ) -> Result<Option<Self>, HalfvecArraysError> {
        recon
            .point_set
            .validate_patch_frame_columns()
            .map_err(HalfvecArraysError::StoredFrameColumns)?;
        let (Some(u), Some(v)) = (
            &recon.point_set.patch_u_halfvec_xyz,
            &recon.point_set.patch_v_halfvec_xyz,
        ) else {
            return Ok(None);
        };
        let points = &recon.point_set.points;
        let centers: Vec<Point3<f64>> = points.iter().map(|p| p.position).collect();
        let weights: Vec<f64> = points
            .iter()
            .map(|p| if p.is_at_infinity() { 0.0 } else { 1.0 })
            .collect();
        Ok(Some(Self::from_halfvec_rows(
            u.view(),
            v.view(),
            &centers,
            &weights,
        )))
    }
}

/// Check that the arrays given to [`PatchCloud::from_tracks`] agree, so the
/// shared build can index them without checking: the per-point arrays have one
/// entry per position, the offsets are a prefix sum over the observations, the
/// per-observation arrays have one entry per observation, the per-image arrays
/// have one entry per image, and every observation names one of those images.
#[allow(clippy::too_many_arguments)]
fn check_tracks_input(
    points: usize,
    weights: usize,
    stored_normals: Option<usize>,
    obs_offsets: &[usize],
    obs_images: &[u32],
    obs_scales: Option<usize>,
    cam_quats: usize,
    cam_translations: usize,
    cam_intrinsics: usize,
) -> Result<(), PatchCloudError> {
    let length = |what, expected, got| {
        if got == expected {
            Ok(())
        } else {
            Err(PatchCloudError::InputLength {
                what,
                expected,
                got,
            })
        }
    };
    length("per-point weights", points, weights)?;
    if let Some(got) = stored_normals {
        length("per-point stored normals", points, got)?;
    }
    length("observation offsets", points + 1, obs_offsets.len())?;
    let observations = obs_images.len();
    for p in 0..points {
        let (start, end) = (obs_offsets[p], obs_offsets[p + 1]);
        let first_wrong = p == 0 && start != 0;
        let last_wrong = p + 1 == points && end != observations;
        if first_wrong || end < start || last_wrong {
            return Err(PatchCloudError::ObservationOffsets {
                point_index: p,
                start,
                end,
                observations,
            });
        }
    }
    if points == 0 && observations != 0 {
        return Err(PatchCloudError::InputLength {
            what: "per-observation image indexes",
            expected: 0,
            got: observations,
        });
    }
    if let Some(got) = obs_scales {
        length("per-observation keypoint scales", observations, got)?;
    }
    length("per-image camera translations", cam_quats, cam_translations)?;
    length("per-image cameras", cam_quats, cam_intrinsics)?;
    if let Some((observation, &image_index)) = obs_images
        .iter()
        .enumerate()
        .find(|&(_, &img)| img as usize >= cam_quats)
    {
        return Err(PatchCloudError::ImageIndexOutOfRange {
            observation,
            image_index,
            images: cam_quats,
        });
    }
    Ok(())
}

/// The reconstruction-independent inputs shared by
/// [`PatchCloud::from_reconstruction`] and [`PatchCloud::from_tracks`]: per-point
/// geometry, grouped observations, per-image poses/focal lengths, and a
/// per-observation keypoint-scale source. One routine ([`build_patch_cloud`])
/// implements the sizing policies, up-hint, patch frames at infinity, and error taxonomy
/// over it, so both entry points share a single implementation.
struct PatchScene<'a> {
    /// Per-point position (finite) or direction (at infinity). `P` entries.
    positions: &'a [Point3<f64>],
    /// Per-point homogeneous weight (`1.0` finite, `0.0` at infinity). `P` entries.
    weights: &'a [f64],
    /// Per-point stored normal (read only by [`PatchNormal::Stored`]; a zero or
    /// missing row falls back to the mean viewing direction). `P` entries or empty.
    stored_normals: &'a [Vector3<f64>],
    /// Prefix-sum offsets into the flat observation arrays. `P + 1` entries.
    obs_offsets: &'a [usize],
    /// Per-observation image index (flat, grouped by point). `M` entries.
    obs_images: &'a [u32],
    /// Per-observation keypoint scale `σ` (`None` = unreadable), or empty when the
    /// extent policy reads no scales. `M` entries or empty.
    obs_scales: &'a [Option<f64>],
    /// Per-image `.sift` path that was tried and not found (`None` when the file
    /// exists or was not looked for). `N` entries, or empty when the scales did
    /// not come from `.sift` files. Read only to explain a sizing failure.
    missing_sift: &'a [Option<PathBuf>],
    /// Per-image `cam_from_world` rotation. `N` entries.
    cam_quats: &'a [UnitQuaternion<f64>],
    /// Per-image `cam_from_world` translation. `N` entries.
    cam_translations: &'a [Vector3<f64>],
    /// Per-image camera model. `N` entries — one per *image*, so a camera shared
    /// by several images is repeated. Both view-dependent extent policies
    /// ([`PatchExtent::PixelRadius`] and [`PatchExtent::FeatureSize`])
    /// differentiate it through [`CameraIntrinsics::pixel_radius_to_world`] /
    /// [`CameraIntrinsics::pixel_radius_to_angle`]; the scalar policies
    /// ([`PatchExtent::Fixed`], [`PatchExtent::RelativeToSpacing`]) do not read it
    /// at all.
    cam_intrinsics: &'a [CameraIntrinsics],
}

impl PatchScene<'_> {
    /// The `.sift` path that was tried and not found for image `img`, if any.
    fn missing_sift_path(&self, img: usize) -> Option<&Path> {
        self.missing_sift.get(img).and_then(|p| p.as_deref())
    }

    /// In-plane "up" hint: the first observing camera's up axis (canonical camera
    /// `+y` — image up) rotated into world, or world `+y` when the point has no
    /// observation. Pins the in-plane rotation identically for finite and infinity
    /// patches.
    fn up_hint(&self, first_image_index: Option<u32>) -> Vector3<f64> {
        match first_image_index {
            Some(idx) => self.cam_quats[idx as usize].inverse() * Vector3::new(0.0, 1.0, 0.0),
            None => Vector3::y(),
        }
    }

    /// The stored normal for point `p`, or the zero vector when none is supplied.
    fn stored_normal(&self, p: usize) -> Vector3<f64> {
        self.stored_normals
            .get(p)
            .copied()
            .unwrap_or_else(Vector3::zeros)
    }
}

/// The shared body of [`PatchCloud::from_reconstruction`] /
/// [`PatchCloud::from_tracks`]: one finite patch per finite point (center =
/// position, in-plane up from the first observing camera, normal and half-size
/// per the given policies) plus, when `exclude_points_at_infinity` is `false`, one
/// tangent-sphere frame per point at infinity.
fn build_patch_cloud(
    scene: &PatchScene<'_>,
    normal: PatchNormal,
    extent: PatchExtent,
    exclude_points_at_infinity: bool,
    progress: &Progress<'_>,
) -> Result<PatchCloud, PatchCloudError> {
    let n_points = scene.positions.len();
    let finite: Vec<usize> = (0..n_points).filter(|&i| scene.weights[i] != 0.0).collect();

    // Camera centres in world (`C = -R^T · t`).
    let cam_centers: Vec<Point3<f64>> = (0..scene.cam_quats.len())
        .map(|i| {
            let r = scene.cam_quats[i].to_rotation_matrix();
            Point3::from(-(r.transpose() * scene.cam_translations[i]))
        })
        .collect();

    // Spatial index over finite positions, needed for geometric normals and
    // spacing-relative extent.
    let need_spatial = matches!(normal, PatchNormal::Geometric { .. })
        || matches!(extent, PatchExtent::RelativeToSpacing(_));
    // Each pass gets a share of what it costs when it runs, and nothing at all
    // when the policies do not ask for it, so the bar never waits on a stage
    // that is not there. Sizing touches every observation where framing touches
    // every point, which on a 1.07M-point, 16.3M-observation capture is 0.66 s
    // against 0.15 s. The index is a k-nearest-neighbours pass over every
    // finite point, which is heavier than either of them wherever a policy asks
    // for one, so it is weighted well above both rather than from a number
    // measured on that capture, where no policy wanted it.
    let [indexing, sizing, framing] = progress.split([
        if need_spatial { 20.0 } else { 0.0 },
        if matches!(extent, PatchExtent::FeatureSize { .. }) {
            4.4
        } else {
            0.0
        },
        1.0,
    ]);

    let (spacing_half, geo_k, geo_neighbors) = {
        // Opened only where there is an index to build: a stage that did not
        // run is not a row reading zero.
        let _phase = need_spatial.then(|| indexing.phase("patch spatial index"));
        indexing.check_cancel()?;
        let cloud = if need_spatial && !finite.is_empty() {
            let mut flat = Vec::with_capacity(finite.len() * 3);
            for &i in &finite {
                let p = scene.positions[i];
                flat.extend_from_slice(&[p.x, p.y, p.z]);
            }
            Some(PointCloud::<f64, 3>::new(&flat, finite.len()))
        } else {
            None
        };

        let spacing_half = if let PatchExtent::RelativeToSpacing(factor) = extent {
            let mut d: Vec<f64> = cloud
                .as_ref()
                .map(|c| c.nearest_neighbor_distances())
                .unwrap_or_default()
                .into_iter()
                .filter(|x| x.is_finite())
                .collect();
            let median = if d.is_empty() {
                1.0
            } else {
                median_in_place(&mut d)
            };
            median * factor
        } else {
            0.0
        };

        let geo_k = match normal {
            PatchNormal::Geometric { k_neighbors } => k_neighbors,
            _ => 0,
        };
        let geo_neighbors = if geo_k > 0 {
            cloud.as_ref().map(|c| c.self_nearest_k(geo_k))
        } else {
            None
        };
        indexing.set_fraction(1.0);
        (spacing_half, geo_k, geo_neighbors)
    };

    // FeatureSize: per-finite-point world half-size from the observing keypoints'
    // scales, back-projected through each view's own pixel Jacobian. A point with
    // no readable scale in any view — or coincident with every camera centre
    // (`‖p_cam‖ ≈ 0`) — is an error.
    let feature_half: Vec<f64> = if let PatchExtent::FeatureSize { factor, across } = extent {
        let mut phase = sizing.phase("patch sizes");
        progress_note!(phase, "{} points", finite.len());
        let pass = PassProgress::new(&sizing, finite.len());
        let mut halves = vec![f64::NAN; finite.len()];
        for (fi, &p) in finite.iter().enumerate() {
            pass.at(fi)?;
            let center = scene.positions[p];
            let start = scene.obs_offsets[p];
            let end = scene.obs_offsets[p + 1];
            let mut sizes: Vec<f64> = Vec::new();
            // Per-cause tallies so a failure can name why every observation was
            // rejected (missing `.sift` file, unreadable scale, or zero viewing
            // distance).
            let mut no_scale = NoScaleTally::default();
            let mut coincident_with_camera = 0usize;
            for obs in start..end {
                let img = scene.obs_images[obs] as usize;
                let Some(sigma) = scene.obs_scales.get(obs).copied().flatten() else {
                    no_scale.add(scene.missing_sift_path(img));
                    continue;
                };
                let p_cam = scene.cam_quats[img] * center.coords + scene.cam_translations[img];
                if p_cam.norm() > 1e-6 {
                    // The same rule `PixelRadius` uses, with the observation's own
                    // keypoint scale as the pixel budget: the world size that
                    // subtends `sigma` px in this view's least-magnified direction.
                    // The camera's Jacobian carries the projection family, so this
                    // is `sigma·|z|/f` for a pinhole and `sigma·‖p_cam‖/f` under the
                    // equidistant map — one statement, no branch here.
                    sizes.push(
                        scene.cam_intrinsics[img]
                            .pixel_radius_to_world([p_cam.x, p_cam.y, p_cam.z], sigma),
                    );
                } else {
                    coincident_with_camera += 1;
                }
            }
            if sizes.is_empty() {
                return Err(PatchCloudError::MissingFeatureScale {
                    point_index: p as u32,
                    observations: end - start,
                    missing_sift_file: no_scale.missing_sift_file,
                    missing_sift_example: no_scale.missing_sift_example,
                    unreadable_scale: no_scale.unreadable_scale,
                    coincident_with_camera,
                });
            }
            halves[fi] = factor * reduce(&mut sizes, across);
        }
        pass.done();
        halves
    } else {
        Vec::new()
    };

    // The two framing passes share the last stage in proportion to how many
    // points each of them frames, so a cloud of one kind alone leaves the other
    // no share to sit in.
    let n_infinity = n_points - finite.len();
    let [finite_framing, infinity_framing] =
        framing.split([finite.len() as f32, n_infinity as f32]);

    let mut patches = Vec::with_capacity(finite.len());
    let mut point_indexes = Vec::with_capacity(finite.len());

    let mut phase = finite_framing.phase("finite patch frames");
    progress_note!(phase, "{} points", finite.len());
    let pass = PassProgress::new(&finite_framing, finite.len());
    for (fi, &p) in finite.iter().enumerate() {
        pass.at(fi)?;
        let center = scene.positions[p];
        let start = scene.obs_offsets[p];
        let end = scene.obs_offsets[p + 1];
        let view_centers: Vec<Point3<f64>> = (start..end)
            .map(|o| cam_centers[scene.obs_images[o] as usize])
            .collect();
        let mean_view = mean_viewing_normal(&center, &view_centers);

        let n = match normal {
            PatchNormal::Stored => {
                let v = scene.stored_normal(p);
                if v.norm() > 1e-6 {
                    v.normalize()
                } else {
                    mean_view
                }
            }
            PatchNormal::MeanViewing => mean_view,
            PatchNormal::Geometric { .. } => {
                let mut pts = vec![center];
                if let Some(neigh) = &geo_neighbors {
                    for j in 0..geo_k {
                        let idx = neigh[fi * geo_k + j];
                        if idx != u32::MAX {
                            pts.push(scene.positions[finite[idx as usize]]);
                        }
                    }
                }
                let g = pca_plane_normal(&pts);
                if g.dot(&mean_view) < 0.0 {
                    -g
                } else {
                    g
                }
            }
        };

        let up = scene.up_hint((start < end).then(|| scene.obs_images[start]));

        let half = match extent {
            PatchExtent::Fixed(w) => w,
            PatchExtent::RelativeToSpacing(_) => spacing_half,
            PatchExtent::FeatureSize { .. } => feature_half[fi],
            PatchExtent::PixelRadius { radius_px, across } => {
                // World half-size that projects to `radius_px` px in each observing
                // view, reduced across views.
                if start == end {
                    radius_px
                } else {
                    let mut hs: Vec<f64> = (start..end)
                        .map(|o| {
                            let img = scene.obs_images[o] as usize;
                            let p_cam =
                                scene.cam_quats[img] * center.coords + scene.cam_translations[img];
                            // One rule for every model: the world size that
                            // subtends `radius_px` in the view's least-magnified
                            // direction, `radius_px / σ_min(∂(u,v)/∂p_cam)`. The
                            // camera's own Jacobian carries the projection family
                            // and the distortion, so nothing branches here.
                            scene.cam_intrinsics[img]
                                .pixel_radius_to_world([p_cam.x, p_cam.y, p_cam.z], radius_px)
                        })
                        .collect();
                    reduce(&mut hs, across)
                }
            }
        };

        patches.push(OrientedPatch::from_center_normal(
            center,
            n,
            up,
            [half, half],
        ));
        point_indexes.push(p as u32);
    }
    pass.done();
    drop(phase);

    let mut cloud_out = PatchCloud {
        patches,
        point_indexes,
    };
    if !exclude_points_at_infinity {
        push_infinity_patches(
            &mut cloud_out,
            scene,
            extent,
            spacing_half,
            &infinity_framing,
        )?;
    }
    Ok(cloud_out)
}

/// Push a tangent-sphere patch for each point at infinity (`w = 0`), the
/// counterpart to the finite patches [`build_patch_cloud`] emits (it calls this
/// when `exclude_points_at_infinity` is `false`).
///
/// Per the `.sfmr` format's infinity-patch convention (see
/// `specs/formats/sfmr-file-format.md`, "Per-point patch frame"): a point at
/// infinity with direction `d` gets a frame tangent to the unit sphere around `d`
/// — `u` and `v` are `⊥ d` and `u × v` points along `-d`, so the implied normal
/// `normalize(u × v)` is `normalize(-d)`. The in-plane rotation is pinned by the
/// first observing camera's up, matching the finite path. The patch's `w` is `0`.
///
/// The angular half-size (the tangent vectors' magnitude) follows `extent`:
/// [`PatchExtent::FeatureSize`] and [`PatchExtent::PixelRadius`] are the finite
/// rule with the range factored out — `pixels / (‖p_cam‖·σ_min)`, the local
/// **pixels per radian** in the least-magnified tangent direction, per view and
/// reduced across views ([`CameraIntrinsics::pixel_radius_to_angle`]) — while
/// [`PatchExtent::Fixed`] and [`PatchExtent::RelativeToSpacing`] reuse their world
/// half-size as the tangent magnitude. The bearing is the point's direction
/// rotated into each observing camera's frame (a `w = 0` anchor does not
/// translate). Errors with [`PatchCloudError::MissingFeatureScale`] under
/// [`PatchExtent::FeatureSize`] if an infinity point has no readable keypoint
/// scale in any view (the angular size needs no viewing distance, so the
/// coincident-camera cause never applies here).
fn push_infinity_patches(
    cloud: &mut PatchCloud,
    scene: &PatchScene<'_>,
    extent: PatchExtent,
    spacing_half: f64,
    progress: &Progress<'_>,
) -> Result<(), PatchCloudError> {
    let infinity: Vec<usize> = (0..scene.positions.len())
        .filter(|&i| scene.weights[i] == 0.0)
        .collect();
    if infinity.is_empty() {
        return Ok(());
    }
    let mut phase = progress.phase("infinity patch frames");
    progress_note!(phase, "{} points", infinity.len());
    let pass = PassProgress::new(progress, infinity.len());
    cloud.patches.reserve(infinity.len());
    cloud.point_indexes.reserve(infinity.len());
    for (ii, &p) in infinity.iter().enumerate() {
        pass.at(ii)?;
        let dir = scene.positions[p];
        let start = scene.obs_offsets[p];
        let end = scene.obs_offsets[p + 1];

        // The anchor is a direction, so it rotates into each camera's frame
        // without translating; the angular pixel scale reads off that bearing.
        let bearing = |img: usize| {
            let d = scene.cam_quats[img] * dir.coords;
            [d.x, d.y, d.z]
        };

        let half = match extent {
            PatchExtent::Fixed(w) => w,
            PatchExtent::RelativeToSpacing(_) => spacing_half,
            PatchExtent::PixelRadius { radius_px, across } => {
                if start == end {
                    radius_px
                } else {
                    let mut angles: Vec<f64> = (start..end)
                        .map(|o| {
                            let img = scene.obs_images[o] as usize;
                            scene.cam_intrinsics[img].pixel_radius_to_angle(bearing(img), radius_px)
                        })
                        .collect();
                    reduce(&mut angles, across)
                }
            }
            PatchExtent::FeatureSize { factor, across } => {
                let mut angles: Vec<f64> = Vec::new();
                let mut no_scale = NoScaleTally::default();
                for obs in start..end {
                    let img = scene.obs_images[obs] as usize;
                    if let Some(sigma) = scene.obs_scales.get(obs).copied().flatten() {
                        angles.push(
                            scene.cam_intrinsics[img].pixel_radius_to_angle(bearing(img), sigma),
                        );
                    } else {
                        no_scale.add(scene.missing_sift_path(img));
                    }
                }
                if angles.is_empty() {
                    // An infinity patch's angular size needs no viewing distance,
                    // so the only failure causes are a missing `.sift` file and an
                    // unreadable scale — `coincident_with_camera` never applies here.
                    return Err(PatchCloudError::MissingFeatureScale {
                        point_index: p as u32,
                        observations: end - start,
                        missing_sift_file: no_scale.missing_sift_file,
                        missing_sift_example: no_scale.missing_sift_example,
                        unreadable_scale: no_scale.unreadable_scale,
                        coincident_with_camera: 0,
                    });
                }
                factor * reduce(&mut angles, across)
            }
        };

        // Implied normal `normalize(-d)`; the in-plane rotation follows the first
        // observing camera's up. `center` is the direction itself.
        let up = scene.up_hint((start < end).then(|| scene.obs_images[start]));
        cloud.patches.push(OrientedPatch::from_infinity_direction(
            dir,
            up,
            [half, half],
        ));
        cloud.point_indexes.push(p as u32);
    }
    pass.done();
    Ok(())
}

/// How many times a pass over the points or the observations says where it has
/// got to, at most.
///
/// The unit of progress is one point, of which a large capture has a million
/// and more; a report apiece would be a million events through the caller's
/// sink, and a cancel poll apiece a million atomic loads. So a pass reports
/// only where its index crosses a boundary, and asks whether to stop at the
/// same boundaries: a pass half a second long then answers a Cancel within a
/// couple of milliseconds, which is sooner than the button can be released.
const REPORTS_PER_PASS: usize = 200;

/// A serial pass over the points, reporting at most [`REPORTS_PER_PASS`] times
/// within the range it was given.
///
/// One per pass rather than one shared counter, which is what
/// `KdForestU8::build` needs and this does not: these loops are serial, so the
/// index *is* the count, and nothing can arrive out of order for a collector to
/// put back in order.
struct PassProgress<'p, 'a> {
    progress: &'p Progress<'a>,
    /// What the index runs up to, floored at 1 so an empty pass divides.
    total: usize,
    /// How many items pass between two reports.
    step: usize,
}

impl<'p, 'a> PassProgress<'p, 'a> {
    /// The reporter for a pass over `total` items.
    fn new(progress: &'p Progress<'a>, total: usize) -> Self {
        Self {
            progress,
            total: total.max(1),
            step: (total / REPORTS_PER_PASS).max(1),
        }
    }

    /// Entering item `index`, counted from 0. One remainder off a boundary, and
    /// a report plus a cancel poll on one.
    ///
    /// # Errors
    ///
    /// [`Cancelled`] when the caller has asked the build to stop.
    fn at(&self, index: usize) -> Result<(), Cancelled> {
        if !index.is_multiple_of(self.step) {
            return Ok(());
        }
        self.progress.check_cancel()?;
        self.progress.set_fraction(index as f32 / self.total as f32);
        Ok(())
    }

    /// The pass is over, so its range is full. Said explicitly because the last
    /// boundary is up to `step` items short of the end.
    fn done(&self) {
        self.progress.set_fraction(1.0);
    }
}

/// How to choose each patch's surface normal in [`PatchCloud::from_reconstruction`].
#[derive(Debug, Clone, Copy)]
pub enum PatchNormal {
    /// Use the reconstruction's stored estimated normal (whatever is in the
    /// `.sfmr`, not necessarily the mean viewing direction). Falls back to the
    /// mean viewing direction if the stored value is zero/degenerate.
    Stored,
    /// Normalized mean of the unit directions from the point to each observing
    /// camera centre.
    MeanViewing,
    /// Local plane fit (PCA) over the `k_neighbors` nearest 3D points, oriented
    /// toward the mean viewing direction.
    Geometric { k_neighbors: usize },
}

/// How to choose each patch's world-space half-size in
/// [`PatchCloud::from_reconstruction`].
#[derive(Debug, Clone, Copy)]
pub enum PatchExtent {
    /// Same world half-size for every patch.
    Fixed(f64),
    /// `factor` × the median nearest-neighbor spacing of the point cloud.
    RelativeToSpacing(f64),
    /// Back-project `radius_px` pixels to a world half-size in each observing
    /// view, then reduce across views by `across`. `Min` (the default choice)
    /// keeps the patch within the pixel budget in *every* view — it is sized to
    /// `radius_px` in the view where the point appears largest and smaller in the
    /// rest; `Max` is sized to the smallest-appearing view, so the patch can be
    /// much larger in close views.
    ///
    /// The per-view size is `radius_px / σ_min`, where `σ_min` is the smaller
    /// singular value of that camera's pixel Jacobian `∂(u, v)/∂p_cam` at the
    /// point — the pixels-per-scene-unit in the view's least-magnified tangent
    /// direction. One rule for every camera model; see
    /// [`CameraIntrinsics::pixel_radius_to_world`], which also gives the exact
    /// closed forms it reduces to for a pinhole (`radius_px·|z|/f`) and an
    /// equidistant fisheye (`radius_px·‖p_cam‖/f`).
    PixelRadius { radius_px: f64, across: ViewReduce },
    /// `factor` × the projected world feature size: each observation's keypoint
    /// scale `sigma_i` back-projected to world through that view's own camera
    /// ([`CameraIntrinsics::pixel_radius_to_world`] at `radius_px = sigma_i`),
    /// reduced across views by `across` (`Median` recommended — the scales are
    /// consistent across views).
    ///
    /// This is [`PatchExtent::PixelRadius`]'s rule with a per-observation pixel
    /// budget rather than one global radius, so both policies state the same
    /// thing: `pixels / σ_min` at the point, in the view's least-magnified
    /// direction. It reduces to `sigma_i·|z_i|/f_i` for a pinhole and
    /// `sigma_i·‖p_cam‖/f_i` under the equidistant map — the two closed forms
    /// documented on `pixel_radius_to_world` — and picks up local distortion
    /// magnification for every other model.
    ///
    /// Reads the workspace `.sift` files; a point whose scale can't be read in
    /// any view yields a [`PatchCloudError::MissingFeatureScale`], which tells
    /// a `.sift` file that was not found apart from one whose scale could not
    /// be read.
    FeatureSize { factor: f64, across: ViewReduce },
}

impl Default for PatchExtent {
    /// `FeatureSize { factor: 7.5, across: Median }` — size each patch from the
    /// observing keypoints' scales (the default sizing policy). `factor` is a
    /// half-extent multiplier, so the full patch edge is `15 ×` the projected
    /// feature size, the embedded-patch size every conversion uses by default.
    fn default() -> Self {
        PatchExtent::FeatureSize {
            factor: 7.5,
            across: ViewReduce::Median,
        }
    }
}

/// Counts the observations of one point that have no keypoint scale, split by
/// whether the observing image's `.sift` file was not found.
#[derive(Default)]
struct NoScaleTally {
    missing_sift_file: usize,
    missing_sift_example: Option<PathBuf>,
    unreadable_scale: usize,
}

impl NoScaleTally {
    /// Count one observation without a scale; `missing` is the `.sift` path that
    /// was tried and not found for its image, if that is the cause.
    fn add(&mut self, missing: Option<&Path>) {
        match missing {
            Some(path) => {
                self.missing_sift_file += 1;
                if self.missing_sift_example.is_none() {
                    self.missing_sift_example = Some(path.to_path_buf());
                }
            }
            None => self.unreadable_scale += 1,
        }
    }
}

/// What reading one image's keypoint scales from its `.sift` file produced.
enum ImageScales {
    /// Per-feature keypoint scales, indexed by feature.
    Read(Vec<f64>),
    /// No file exists at the resolved `.sift` path.
    FileNotFound(PathBuf),
    /// The file exists but could not be read or is not the one the
    /// reconstruction was built from, or the image has no tracks.
    Unreadable,
}

/// Per-feature keypoint scales (column-0 norm of the affine shape) read from an
/// image's `.sift` file, or why they could not be read.
///
/// Reads the keypoint columns and leaves the descriptors and the thumbnail
/// compressed: a scale is the affine shape's first column, and the descriptors
/// beside it are a hundred times the bytes.
fn read_image_scales(recon: &SfmrReconstruction, image_index: usize) -> ImageScales {
    let Some(&max_feature) = recon.point_set.max_track_feature_index.get(image_index) else {
        return ImageScales::Unreadable;
    };
    let read_count = max_feature as usize + 1;
    let Ok(path) = recon.sift_path_for_image(image_index) else {
        return ImageScales::Unreadable;
    };
    if recon.checked_sift_path(image_index).is_err() {
        return if path.exists() {
            ImageScales::Unreadable
        } else {
            ImageScales::FileNotFound(path)
        };
    }
    let Ok((_, shapes)) = sfmtool_sift_format::read_sift_keypoints(&path, read_count) else {
        return ImageScales::Unreadable;
    };
    ImageScales::Read(
        shapes
            .iter()
            .map(|shape| {
                let a00 = shape[0][0] as f64;
                let a10 = shape[1][0] as f64;
                (a00 * a00 + a10 * a10).sqrt()
            })
            .collect(),
    )
}

/// How to reduce a per-view quantity to one value across a point's observing
/// views.
#[derive(Debug, Clone, Copy)]
pub enum ViewReduce {
    Min,
    Max,
    Median,
    Mean,
}

fn reduce(values: &mut [f64], how: ViewReduce) -> f64 {
    match how {
        ViewReduce::Min => values.iter().copied().fold(f64::INFINITY, f64::min),
        ViewReduce::Max => values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ViewReduce::Mean => values.iter().sum::<f64>() / values.len().max(1) as f64,
        ViewReduce::Median => median_in_place(values),
    }
}

/// Normalized mean of the unit directions from `center` to each camera centre.
pub fn mean_viewing_normal(center: &Point3<f64>, camera_centers: &[Point3<f64>]) -> Vector3<f64> {
    let mut acc = Vector3::zeros();
    for c in camera_centers {
        let d = c - center;
        let n = d.norm();
        if n > 1e-12 {
            acc += d / n;
        }
    }
    normalize_or(acc, Vector3::z())
}

/// Plane normal (smallest-variance PCA direction) of a set of points.
pub fn pca_plane_normal(points: &[Point3<f64>]) -> Vector3<f64> {
    let n = points.len();
    if n < 3 {
        return Vector3::z();
    }
    let mut centroid = Vector3::zeros();
    for p in points {
        centroid += p.coords;
    }
    centroid /= n as f64;
    let mut cov = Matrix3::zeros();
    for p in points {
        let d = p.coords - centroid;
        cov += d * d.transpose();
    }
    let eig = cov.symmetric_eigen();
    let mut min_i = 0;
    for i in 1..3 {
        if eig.eigenvalues[i] < eig.eigenvalues[min_i] {
            min_i = i;
        }
    }
    eig.eigenvectors.column(min_i).into_owned().normalize()
}

#[cfg(test)]
mod tests;
