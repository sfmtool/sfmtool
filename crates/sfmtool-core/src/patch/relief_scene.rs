// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! A synthetic relief for the keypoint kernels' tests through a measured
//! patch surface: four pinhole cameras over a textured bowl whose true height
//! field is known, ray-cast into their photographs, with the patch centre on
//! its frame's plane so each view's true keypoint is the centre's projection.

use nalgebra::{Point3, Vector3};

use crate::camera::image::{Gamma, ImageU8, ImageU8Pyramid};
use crate::camera::{CameraIntrinsics, CameraModel, TiledPhotograph};
use crate::geometry::RigidTransform;
use crate::patch::cloud::OrientedPatch;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::stored_bitmap::BitmapSurface;
use crate::reconstruction::PatchSurfaceHeights;
use sfmtool_sfmr_format::encode_patch_height;

const PLANE_Z: f64 = 4.0;
pub(in crate::patch) const IMG_W: u32 = 320;
pub(in crate::patch) const IMG_H: u32 = 240;
const FOCAL: f64 = 260.0;
pub(in crate::patch) const HALF: f64 = 0.4;
/// Fine enough that the patch grid samples the photographs at about one grid
/// px per source px, so a view on the flat square gets a render-once tile.
pub(in crate::patch) const RES: u32 = 48;

/// The relief, in half-extents toward the cameras, at patch coordinates
/// `(s, t)`: a bowl off the centre, `0` at the centre itself, so the patch
/// centre lies on its frame's plane and its true keypoint in every view is
/// that centre's projection.
fn relief(s: f64, _t: f64) -> f64 {
    0.5 * ((s + 0.3) * (s + 0.3) - 0.09)
}

/// The surface's texture at world `(x, y)`.
fn texture(x: f64, y: f64) -> f64 {
    127.5 + 55.0 * (x * 17.0).sin() + 45.0 * (y * 23.0).cos() + 25.0 * ((x + y) * 31.0).sin()
}

pub(in crate::patch) fn pinhole() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: FOCAL,
            focal_length_y: FOCAL,
            principal_point_x: IMG_W as f64 / 2.0,
            principal_point_y: IMG_H as f64 / 2.0,
        },
        width: IMG_W,
        height: IMG_H,
        rolling_shutter: None,
    }
}

/// A camera at `c` looking down world `+z`.
pub(in crate::patch) fn pose(c: [f64; 3]) -> RigidTransform {
    RigidTransform::from_wxyz_translation([0.0, 1.0, 0.0, 0.0], [-c[0], c[1], c[2]])
}

/// The patch: centred at `(0, 0, PLANE_Z)` on that plane, its normal toward
/// the cameras (`−z`), `u` along `+x` and `v` along `−y`.
pub(in crate::patch) fn patch() -> OrientedPatch {
    OrientedPatch::new(
        Point3::new(0.0, 0.0, PLANE_Z),
        Vector3::x(),
        -Vector3::y(),
        [HALF, HALF],
    )
}

/// The world height of the relief toward the cameras (`−z`) at world
/// `(x, y)`, from [`relief`] at the patch coordinates there.
fn world_height(x: f64, y: f64) -> f64 {
    HALF * relief(x / HALF, -y / HALF)
}

/// What a camera at `c` sees: each pixel's ray cast onto the relief
/// `z = PLANE_Z − world_height(x, y)` by fixed-point iteration, and the
/// texture read there.
pub(in crate::patch) fn render_relief(c: [f64; 3]) -> ImageU8 {
    let (cx, cy) = (IMG_W as f64 / 2.0, IMG_H as f64 / 2.0);
    let mut data = Vec::with_capacity((IMG_W * IMG_H) as usize);
    for row in 0..IMG_H {
        for col in 0..IMG_W {
            let dx = (col as f64 + 0.5 - cx) / FOCAL;
            let dy = (row as f64 + 0.5 - cy) / FOCAL;
            let mut lambda = PLANE_Z - c[2];
            for _ in 0..40 {
                let (x, y) = (c[0] + lambda * dx, c[1] + lambda * dy);
                lambda = PLANE_Z - world_height(x, y) - c[2];
            }
            let (x, y) = (c[0] + lambda * dx, c[1] + lambda * dy);
            data.push(texture(x, y).clamp(0.0, 255.0).round() as u8);
        }
    }
    ImageU8::new(IMG_W, IMG_H, 1, data).expect("the data holds one byte per channel of every pixel")
}

/// What a camera at `c` sees of the flat plane `z = PLANE_Z` with no relief:
/// the texture plus `extra(x, y)` at the world point each pixel's ray meets.
pub(in crate::patch) fn render_plane(c: [f64; 3], extra: impl Fn(f64, f64) -> f64) -> ImageU8 {
    let (cx, cy) = (IMG_W as f64 / 2.0, IMG_H as f64 / 2.0);
    let lambda = PLANE_Z - c[2];
    let mut data = Vec::with_capacity((IMG_W * IMG_H) as usize);
    for row in 0..IMG_H {
        for col in 0..IMG_W {
            let x = c[0] + lambda * (col as f64 + 0.5 - cx) / FOCAL;
            let y = c[1] + lambda * (row as f64 + 0.5 - cy) / FOCAL;
            data.push((texture(x, y) + extra(x, y)).clamp(0.0, 255.0).round() as u8);
        }
    }
    ImageU8::new(IMG_W, IMG_H, 1, data).expect("the data holds one byte per channel of every pixel")
}

/// [`relief`] at the `RES × RES` texel centres, as height codes, every texel
/// included.
pub(in crate::patch) fn heights() -> PatchSurfaceHeights {
    let r = RES as usize;
    let step = 2.0 / RES as f64;
    let codes: Vec<i8> = (0..r * r)
        .map(|k| {
            let s = ((k % r) as f64 + 0.5) * step - 1.0;
            let t = 1.0 - ((k / r) as f64 + 0.5) * step;
            encode_patch_height(relief(s, t)).expect("in the code's range")
        })
        .collect();
    PatchSurfaceHeights::from_codes(&codes, r).expect("a field")
}

/// The surface every texel of which a view sees, or, with `unseen`, every
/// texel but those `unseen` accepts (`(col, row)`).
pub(in crate::patch) fn surface(unseen: impl Fn(usize, usize) -> bool) -> BitmapSurface {
    let r = RES as usize;
    BitmapSurface {
        heights: heights(),
        visible: (0..r * r).map(|k| !unseen(k % r, k / r)).collect(),
    }
}

pub(in crate::patch) struct Scene {
    pub(in crate::patch) cams: Vec<CameraIntrinsics>,
    pub(in crate::patch) poses: Vec<RigidTransform>,
    pub(in crate::patch) sources: Vec<TiledPhotograph>,
}

impl Scene {
    /// Four cameras at depth `PLANE_Z` from the plane: one on the axis and
    /// three about a fifth of the depth off it.
    pub(in crate::patch) fn new() -> Self {
        let centers = [
            [0.0, 0.0, 0.0],
            [-0.8, 0.0, 0.0],
            [0.8, 0.1, 0.0],
            [0.1, 0.8, 0.0],
        ];
        Self {
            cams: centers.iter().map(|_| pinhole()).collect(),
            poses: centers.iter().map(|&c| pose(c)).collect(),
            sources: centers
                .iter()
                .map(|&c| {
                    TiledPhotograph::cut(
                        &ImageU8Pyramid::build(&render_relief(c), 5, Gamma::SRGB)
                            .expect("5 levels is at least 1"),
                        crate::camera::PHOTOGRAPH_TILE_SIZE,
                    )
                })
                .collect(),
        }
    }

    pub(in crate::patch) fn views(&self) -> Vec<ProjectedImage<'_>> {
        self.cams
            .iter()
            .zip(&self.poses)
            .zip(&self.sources)
            .map(|((camera, cam_from_world), source)| ProjectedImage {
                camera,
                cam_from_world,
                source,
            })
            .collect()
    }
}

/// Each view's true keypoint: the patch centre's projection.
pub(in crate::patch) fn truth(views: &[ProjectedImage<'_>]) -> Vec<[f64; 2]> {
    let c = patch().center;
    views
        .iter()
        .map(|v| {
            let [x, y] = v
                .camera
                .project_homogeneous(v.cam_from_world, c.coords, 1.0)
                .expect("in front");
            [x, y]
        })
        .collect()
}
