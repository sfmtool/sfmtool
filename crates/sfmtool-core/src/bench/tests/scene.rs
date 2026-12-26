// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The synthetic capture the bench tests are decided against.
//!
//! The scene is the one the localization kernel's own tests use -- pinhole
//! cameras looking down world `+z` at a textured plane -- wrapped in an
//! `embedded_patches` reconstruction whose stored keypoints are the exact
//! projections, so what a step should have written is known to the pixel.

use std::path::PathBuf;
use std::sync::Arc;

use nalgebra::{Point3, Quaternion, UnitQuaternion, Vector3};
use ndarray::{Array2, Array4};

use crate::camera::image::{Gamma, ImageU8, ImageU8Pyramid};
use crate::camera::{CameraIntrinsics, CameraModel, TiledPhotograph, PHOTOGRAPH_TILE_SIZE};
use crate::geometry::RigidTransform;
use crate::patch::cloud::OrientedPatch;
use crate::patch::keypoint_subpixel::KeypointSubpixelParams;
use crate::patch::normal_refine::ProjectedImage;
use crate::patch::stored_bitmap::render_patch_bitmap;
use crate::progress::Progress;
use crate::reconstruction::data::{
    ObservationSource, Point3D, SfmrImage, SfmrReconstruction, TrackObservation,
};
use crate::reconstruction::edited::EditedReconstruction;

pub(in crate::bench) const IMG_W: u32 = 128;
pub(in crate::bench) const IMG_H: u32 = 128;
const FOCAL: f64 = 160.0;
/// The width of [`Scene::panoramas`]' photographs, which gives them about
/// [`FOCAL`] px per radian.
pub(in crate::bench) const PANORAMA_W: u32 = 1024;
pub(in crate::bench) const PLANE_Z: f64 = 4.0;
const HALF_EXTENT: f64 = 0.12;
/// The camera centres, in world space. The first two observe the point; the
/// third is the one an observation is added in.
pub(in crate::bench) const CENTERS: [[f64; 3]; 3] =
    [[-0.5, -0.3, 0.0], [0.45, 0.25, 0.0], [0.1, -0.55, 0.0]];

/// The pyramid of four levels of `image`, which the tests that compare a
/// read with the whole pyramid read, and the tiled photograph a kernel reads,
/// cut from it.
fn in_memory(image: &ImageU8) -> (ImageU8Pyramid, TiledPhotograph) {
    let pyramid = ImageU8Pyramid::build(image, 4, Gamma::SRGB).unwrap();
    let source = TiledPhotograph::cut(&pyramid, PHOTOGRAPH_TILE_SIZE);
    (pyramid, source)
}

fn pinhole() -> CameraIntrinsics {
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

/// The plane's texture, in scene units, at a frequency scaled for a plane
/// `depth` away.
///
/// The frequencies are divided by the depth so that one period always spans the
/// same number of *pixels*, whatever distance the plane is put at: a scene built
/// two hundred units out shows a photograph of the same detail as one built four
/// units out, rather than an aliased mess.
pub(in crate::bench) fn texture(x: f64, y: f64, depth: f64) -> f64 {
    let s = PLANE_Z / depth;
    127.5
        + 55.0 * (x * 17.0 * s).sin()
        + 45.0 * (y * 23.0 * s).cos()
        + 25.0 * ((x + y) * 31.0 * s).sin()
}

/// What a pinhole at `center` looking down world `+z` sees of the textured
/// plane `z = depth`.
fn render_plane_view(center: [f64; 3], depth: f64) -> ImageU8 {
    let (cx, cy) = (IMG_W as f64 / 2.0, IMG_H as f64 / 2.0);
    let mut data = Vec::with_capacity((IMG_W * IMG_H) as usize);
    for row in 0..IMG_H {
        for col in 0..IMG_W {
            let dx = (col as f64 + 0.5 - cx) / FOCAL;
            let dy = (row as f64 + 0.5 - cy) / FOCAL;
            let lambda = depth - center[2];
            let x = center[0] + lambda * dx;
            let y = center[1] + lambda * dy;
            data.push(texture(x, y, depth).clamp(0.0, 255.0).round() as u8);
        }
    }
    ImageU8::new(IMG_W, IMG_H, 1, data).unwrap()
}

/// The pose of a camera at `center` looking at `target`: its `-z` axis
/// along the line of sight, its `y` axis world `-y` made perpendicular to it
/// (world `-x` where the sight is along `y`), and `x = y × z`.
fn look_at(center: [f64; 3], target: Point3<f64>) -> RigidTransform {
    let c = Vector3::from(center);
    let forward = (target.coords - c).normalize();
    let hint = if forward.y.abs() > 0.99 {
        Vector3::new(-1.0, 0.0, 0.0)
    } else {
        Vector3::new(0.0, -1.0, 0.0)
    };
    let up = (hint - forward * hint.dot(&forward)).normalize();
    let back = -forward;
    let right = up.cross(&back);
    let r = nalgebra::Matrix3::from_rows(&[right.transpose(), up.transpose(), back.transpose()]);
    let rotation = crate::geometry::RotQuaternion::from_rotation_matrix(r);
    let translation = -(r * c);
    RigidTransform {
        rotation,
        translation,
    }
}

/// The pose of a camera at `center`: a half-turn about `x`, which puts the
/// canonical `-z` camera axis along world `+z`.
fn pose(center: [f64; 3]) -> RigidTransform {
    RigidTransform::from_wxyz_translation([0.0, 1.0, 0.0, 0.0], [-center[0], center[1], center[2]])
}

/// The decoded views, held so the borrows in [`views`] have something to point
/// at.
pub(in crate::bench) struct Scene {
    centers: Vec<[f64; 3]>,
    cameras: Vec<CameraIntrinsics>,
    poses: Vec<RigidTransform>,
    pyramids: Vec<ImageU8Pyramid>,
    sources: Vec<TiledPhotograph>,
}

impl Scene {
    pub(in crate::bench) fn new() -> Self {
        Self::from_centers(&CENTERS, PLANE_Z)
    }

    /// A capture of the textured plane `z = depth` from a pinhole at each of
    /// `centers`, all looking down world `+z`.
    ///
    /// What the baseline and the depth are together is what decides whether a
    /// track of this scene has an observable depth at all, so the two are the
    /// knobs a test turns: the near scene [`Scene::new`] builds resolves a
    /// depth, and one whose cameras step by centimetres at a plane hundreds of
    /// units out resolves only a bearing.
    pub(in crate::bench) fn from_centers(centers: &[[f64; 3]], depth: f64) -> Self {
        let (pyramids, sources) = centers
            .iter()
            .map(|&c| in_memory(&render_plane_view(c, depth)))
            .unzip();
        Self {
            centers: centers.to_vec(),
            cameras: centers.iter().map(|_| pinhole()).collect(),
            poses: centers.iter().map(|&c| pose(c)).collect(),
            pyramids,
            sources,
        }
    }

    /// A capture from a pinhole at each of `centers`, all looking down world
    /// `+z`, of whatever `surface` returns for the ray from a camera centre
    /// along an unnormalized direction `(dx, dy, 1)`: the grey level that ray
    /// sees.
    ///
    /// For a test whose scene is not one textured plane: a plane with a flat
    /// part, a step between two depths.
    pub(in crate::bench) fn from_surface(
        centers: &[[f64; 3]],
        surface: impl Fn([f64; 3], [f64; 3]) -> f64,
    ) -> Self {
        let (cx, cy) = (IMG_W as f64 / 2.0, IMG_H as f64 / 2.0);
        let render = |center: [f64; 3]| {
            let mut data = Vec::with_capacity((IMG_W * IMG_H) as usize);
            for row in 0..IMG_H {
                for col in 0..IMG_W {
                    let dx = (col as f64 + 0.5 - cx) / FOCAL;
                    let dy = (row as f64 + 0.5 - cy) / FOCAL;
                    let v = surface(center, [dx, dy, 1.0]);
                    data.push(v.clamp(0.0, 255.0).round() as u8);
                }
            }
            ImageU8::new(IMG_W, IMG_H, 1, data).unwrap()
        };
        let (pyramids, sources) = centers.iter().map(|&c| in_memory(&render(c))).unzip();
        Self {
            centers: centers.to_vec(),
            cameras: centers.iter().map(|_| pinhole()).collect(),
            poses: centers.iter().map(|&c| pose(c)).collect(),
            pyramids,
            sources,
        }
    }

    /// A capture of whatever `surface` returns for the ray from a camera
    /// centre along a unit direction, from a camera at each of `centers`
    /// looking at `target`, every camera `camera`.
    ///
    /// For a test that needs views at wide angles to a surface: each camera's
    /// `-z` axis points at `target`, and its `y` (up) axis is world `-y`
    /// made perpendicular to that, as [`Scene::new`]'s cameras have it.
    pub(in crate::bench) fn looking_at(
        centers: &[[f64; 3]],
        target: Point3<f64>,
        camera: CameraIntrinsics,
        surface: impl Fn([f64; 3], [f64; 3]) -> f64,
    ) -> Self {
        let poses: Vec<RigidTransform> = centers.iter().map(|&c| look_at(c, target)).collect();
        let (pyramids, sources) = centers
            .iter()
            .zip(&poses)
            .map(|(&c, pose)| {
                let world_from_cam = pose.rotation.to_rotation_matrix().transpose();
                let mut data = Vec::with_capacity((camera.width * camera.height) as usize);
                for row in 0..camera.height {
                    for col in 0..camera.width {
                        let ray = camera
                            .pixel_to_ray(col as f64 + 0.5, row as f64 + 0.5)
                            .unwrap();
                        let d = world_from_cam * Vector3::from(ray);
                        let v = surface(c, [d.x, d.y, d.z]);
                        data.push(v.clamp(0.0, 255.0).round() as u8);
                    }
                }
                let image = ImageU8::new(camera.width, camera.height, 1, data).unwrap();
                in_memory(&image)
            })
            .unzip();
        Self {
            centers: centers.to_vec(),
            cameras: centers.iter().map(|_| camera.clone()).collect(),
            poses,
            pyramids,
            sources,
        }
    }

    /// A capture of the textured plane `z = depth` from a full panorama at each
    /// of `centers`, whose forward axis is world `+z` turned by `turn` radians
    /// about the camera's up axis; what is not the plane is a flat grey.
    ///
    /// At a `turn` of zero the plane is ahead, round the middle of every
    /// photograph, and at half a turn it is straight behind, across the seam
    /// where the left and right edges meet. The two hold the same pixels moved
    /// by half a width, so what a step reads must be the same in both.
    pub(in crate::bench) fn panoramas(centers: &[[f64; 3]], depth: f64, turn: f64) -> Self {
        let camera = CameraIntrinsics {
            model: CameraModel::Equirectangular,
            width: PANORAMA_W,
            height: PANORAMA_W / 2,
            rolling_shutter: None,
        };
        let turned = nalgebra::Rotation3::from_axis_angle(&Vector3::y_axis(), turn);
        let poses: Vec<RigidTransform> = centers
            .iter()
            .map(|&c| {
                let ahead = pose(c);
                RigidTransform {
                    rotation: crate::geometry::RotQuaternion::from_rotation_matrix(
                        turned.matrix() * ahead.rotation.to_rotation_matrix(),
                    ),
                    translation: turned * ahead.translation,
                }
            })
            .collect();
        let (pyramids, sources) = centers
            .iter()
            .zip(&poses)
            .map(|(&c, pose)| {
                let world_from_cam = pose.rotation.to_rotation_matrix().transpose();
                let mut data = Vec::with_capacity((camera.width * camera.height) as usize);
                for row in 0..camera.height {
                    for col in 0..camera.width {
                        let ray = camera
                            .pixel_to_ray(f64::from(col) + 0.5, f64::from(row) + 0.5)
                            .expect("a panorama maps every pixel to a ray");
                        let d = world_from_cam * Vector3::from(ray);
                        let v = if d.z > 0.5 {
                            let t = (depth - c[2]) / d.z;
                            texture(c[0] + t * d.x, c[1] + t * d.y, depth)
                        } else {
                            128.0
                        };
                        data.push(v.clamp(0.0, 255.0).round() as u8);
                    }
                }
                in_memory(&ImageU8::new(camera.width, camera.height, 1, data).unwrap())
            })
            .unzip();
        Self {
            centers: centers.to_vec(),
            cameras: centers.iter().map(|_| camera.clone()).collect(),
            poses,
            pyramids,
            sources,
        }
    }

    /// Turn camera `i`'s pose by `yaw` about its own `y` axis and `pitch`
    /// about its own `x` axis, radians, without rendering it again: the
    /// reconstruction then holds a pose the photograph was not taken from,
    /// and the photograph's content sits about `f · angle` px from where the
    /// pose projects it.
    pub(in crate::bench) fn misplace_camera(&mut self, i: usize, yaw: f64, pitch: f64) {
        let turn = nalgebra::Rotation3::from_axis_angle(&Vector3::y_axis(), yaw)
            * nalgebra::Rotation3::from_axis_angle(&Vector3::x_axis(), pitch);
        let m = turn.matrix();
        let pose = &self.poses[i];
        self.poses[i] = RigidTransform {
            rotation: crate::geometry::RotQuaternion::from_rotation_matrix(
                m * pose.rotation.to_rotation_matrix(),
            ),
            translation: m * pose.translation,
        };
    }

    /// Move camera `i`'s centre by `by`, in world space, keeping its
    /// rotation and without rendering it again: the reconstruction then holds
    /// a pose the photograph was not taken from, and the photograph's content
    /// at a distance `d` sits about `f · |by| / d` px from where the pose
    /// projects it, for a `by` across the line of sight.
    pub(in crate::bench) fn displace_camera(&mut self, i: usize, by: Vector3<f64>) {
        let centre = Vector3::from(self.centers[i]) + by;
        self.centers[i] = [centre.x, centre.y, centre.z];
        let rotation = self.poses[i].rotation.to_rotation_matrix();
        self.poses[i].translation = -(rotation * centre);
    }

    /// The same scene with its photographs cut into tiles of `tile_size` px,
    /// so that a render crosses many of them and one through a small region
    /// pool reads through them.
    pub(in crate::bench) fn with_tile_size(mut self, tile_size: u32) -> Self {
        self.sources = self
            .sources
            .into_iter()
            .map(|source| source.with_tile_size(tile_size))
            .collect();
        self
    }

    /// The whole pyramid photograph `i` is cut from, for the tests that
    /// compare a read with it.
    pub(in crate::bench) fn pyramid(&self, i: usize) -> &ImageU8Pyramid {
        &self.pyramids[i]
    }

    pub(in crate::bench) fn views(&self) -> Vec<ProjectedImage<'_>> {
        self.cameras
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

    /// The ray image `i` reads at `pixel`, in source-image px: its camera's
    /// centre and the ray's unit direction, in world space, as the surface
    /// of [`Scene::looking_at`] is given them.
    pub(in crate::bench) fn ray(&self, i: usize, pixel: [f64; 2]) -> (Vector3<f64>, Vector3<f64>) {
        let ray = self.cameras[i]
            .pixel_to_ray(pixel[0], pixel[1])
            .expect("the pixel is one the camera's model reads");
        let world_from_cam = self.poses[i].rotation.to_rotation_matrix().transpose();
        (
            Vector3::from(self.centers[i]),
            (world_from_cam * Vector3::from(ray)).normalize(),
        )
    }

    /// Where `world` lands in image `i`, in source-image px.
    pub(in crate::bench) fn project(&self, i: usize, world: Point3<f64>) -> [f64; 2] {
        self.project_homogeneous(i, world, 1.0)
    }

    /// Where the homogeneous world point `(coords, w)` lands in image `i`, in
    /// source-image px: a place at `w == 1`, a direction at `w == 0`.
    pub(in crate::bench) fn project_homogeneous(
        &self,
        i: usize,
        coords: Point3<f64>,
        w: f64,
    ) -> [f64; 2] {
        let cam = self.poses[i].transform_point_homogeneous(coords.coords, w);
        let (u, v) = self.cameras[i]
            .ray_to_pixel([cam.x, cam.y, cam.z])
            .expect("the point is in front of every camera of this scene");
        [u, v]
    }

    /// Write each photograph's level 0 to `dir` as a grey PNG, `image_{i}.png`,
    /// for a test that reads the photographs through a
    /// [`PhotographCache`](crate::camera::PhotographCache); answers the paths,
    /// in image order.
    pub(in crate::bench) fn write_photographs(&self, dir: &std::path::Path) -> Vec<PathBuf> {
        self.pyramids
            .iter()
            .enumerate()
            .map(|(i, pyramid)| {
                let level = pyramid.level(0);
                let path = dir.join(format!("image_{i}.png"));
                image::GrayImage::from_raw(level.width(), level.height(), level.data().to_vec())
                    .expect("a grey level 0")
                    .save(&path)
                    .expect("the photograph is written");
                path
            })
            .collect()
    }

    /// The scene's views read from `sources`, one per image in image order,
    /// in place of the scene's own photographs.
    pub(in crate::bench) fn views_of<'a>(
        &'a self,
        sources: &'a [Arc<TiledPhotograph>],
    ) -> Vec<ProjectedImage<'a>> {
        self.cameras
            .iter()
            .zip(&self.poses)
            .zip(sources)
            .map(|((camera, cam_from_world), source)| ProjectedImage {
                camera,
                cam_from_world,
                source,
            })
            .collect()
    }

    /// How many images the scene holds.
    pub(in crate::bench) fn len(&self) -> usize {
        self.centers.len()
    }
}

/// The patch the point carries: on the plane, facing the cameras.
fn plane_patch(center: Point3<f64>) -> OrientedPatch {
    OrientedPatch::from_center_normal(
        center,
        Vector3::new(0.0, 0.0, -1.0),
        Vector3::new(0.0, 1.0, 0.0),
        [HALF_EXTENT, HALF_EXTENT],
    )
}

/// An `embedded_patches` reconstruction over [`Scene`] holding one point on the
/// plane, observed by images 0 and 1 at their exact projections. Image 2 does
/// not observe it, and is where an observation is added.
fn fixture(scene: &Scene, world: Point3<f64>) -> SfmrReconstruction {
    fixture_of(scene, world, 1.0, &[0, 1], &plane_patch(world))
}

/// An `embedded_patches` reconstruction over `scene` holding one point at the
/// homogeneous coordinate `(coordinate, w)`, standing on `patch`, observed by
/// `observing` at its exact projections in each.
///
/// `w` is `1.0` for a place and `0.0` for a bearing, in which case `coordinate`
/// is the unit direction and `patch` the tangent patch frame the format states for
/// such a row. Everything else is the same fixture either way, which is the
/// point: a test of the finite/infinity boundary needs the two sides built the
/// same way apart from that one number.
pub(in crate::bench) fn fixture_of(
    scene: &Scene,
    coordinate: Point3<f64>,
    w: f64,
    observing: &[u32],
    patch: &OrientedPatch,
) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(1);
    let n = scene.len();

    recon.image_set.cameras = vec![scene.cameras[0].clone()];
    recon.image_set.images = (0..n)
        .map(|i| {
            let [w, x, y, z] = scene.poses[i].rotation.to_wxyz_array();
            SfmrImage {
                name: format!("image_{i}.jpg"),
                camera_index: 0,
                quaternion_wxyz: UnitQuaternion::from_quaternion(Quaternion::new(w, x, y, z)),
                translation_xyz: scene.poses[i].translation,
                intrinsic_adjustment: Default::default(),
                // Invented, under the demo value's conversion, so the fixture
                // saves as the format requires.
                readings: Some(crate::features::sift::ImageReadings {
                    sharpness: 0.01,
                    gradient_structure_tensor_xx_yy_xy: [0.004, 0.003, 0.0],
                }),
            }
        })
        .collect();
    // One row per image either way: `resize` covers a scene with fewer cameras
    // than the demo value it is built on and one with more.
    let stats_row = recon.image_set.depth_statistics.images[0].clone();
    recon.image_set.depth_statistics.images.resize(n, stats_row);
    let histogram_row = recon.image_set.depth_histogram_counts[0].clone();
    recon
        .image_set
        .depth_histogram_counts
        .resize(n, histogram_row);

    let set = &mut recon.point_set;
    set.points = vec![Point3D {
        position: coordinate,
        w,
        color: [120, 130, 140],
        rms_reprojection_error: 0.5,
        // A `w = 0` row carries a zero normal, which is what the format states
        // and what the demotion pass leaves.
        normal: if w == 0.0 {
            Vector3::zeros()
        } else {
            Vector3::new(0.0, 0.0, -1.0)
        },
    }];
    set.tracks = observing
        .iter()
        .map(|&image_index| TrackObservation {
            image_index,
            point_index: 0,
        })
        .collect();
    set.observation_counts = vec![observing.len() as u32];
    let mut keypoints = Array2::<f32>::zeros((observing.len(), 2));
    for (k, &image) in observing.iter().enumerate() {
        let p = scene.project_homogeneous(image as usize, coordinate, w);
        keypoints[[k, 0]] = p[0] as f32;
        keypoints[[k, 1]] = p[1] as f32;
    }
    set.keypoints_xy = Some(keypoints);
    set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; n],
    };
    let halfvec = |axis: Vector3<f64>, half: f64| {
        let v = axis * half;
        [v.x as f32, v.y as f32, v.z as f32]
    };
    let u = halfvec(patch.u_axis, patch.half_extent[0]);
    let v = halfvec(patch.v_axis, patch.half_extent[1]);
    set.patch_u_halfvec_xyz = Some(Array2::from_shape_vec((1, 3), u.to_vec()).unwrap());
    set.patch_v_halfvec_xyz = Some(Array2::from_shape_vec((1, 3), v.to_vec()).unwrap());
    recon.metadata.feature_source =
        sfmtool_sfmr_format::FEATURE_SOURCE_EMBEDDED_PATCHES.to_string();
    recon.rebuild_derived_fields();
    recon
}

/// `recon` holding patch surfaces at resolution `r`, every point unmeasured
/// with the default rows: the mode in which the masked-plane normal's run
/// measures surfaces.
pub(in crate::bench) fn with_unmeasured_surfaces(
    mut recon: SfmrReconstruction,
    r: usize,
) -> SfmrReconstruction {
    let set = &mut recon.point_set;
    let has_patch: Vec<bool> = (0..set.points.len())
        .map(|p| {
            set.stored_patch_frame(p)
                .is_some_and(|f| f.has_patch_surface())
        })
        .collect();
    let point_indexes: Vec<u32> = set.tracks.iter().map(|t| t.point_index).collect();
    set.patch_surface = Some(Arc::new(
        sfmtool_sfmr_format::PatchSurfaceColumns::default_rows(r, &has_patch, &point_indexes)
            .expect("a small resolution"),
    ));
    set.validate_patch_surface()
        .expect("the default rows keep the format's rules");
    recon
}

/// A reconstruction carrying the optional per-observation and per-point columns
/// a created point has to fill in: an `(P, r, r, 4)` bitmap column, an
/// observation confidence and a normal confidence.
pub(in crate::bench) fn with_columns(
    mut recon: SfmrReconstruction,
    r: usize,
) -> SfmrReconstruction {
    let set = &mut recon.point_set;
    set.patch_bitmaps_y_x_rgba = Some(Arc::new(Array4::zeros((set.points.len(), r, r, 4))));
    set.observation_confidence = Some(vec![200; set.tracks.len()]);
    set.normal_confidence = Some(vec![180; set.points.len()]);
    recon.rebuild_derived_fields();
    recon
}

/// [`fixture`] carrying the optional per-observation and per-point columns a
/// created point has to fill in: an `(P, r, r, 4)` bitmap column, an
/// observation confidence and a normal confidence.
///
/// The bitmaps are real, as `sfm embed-patches` writes them: each point's
/// reference view's render ([`render_patch_bitmap`]), with that observation
/// recorded as the point's reference, so a track put on the bench from the
/// fixture has a bitmap to score its rows against.
pub(in crate::bench) fn fixture_with_columns(
    scene: &Scene,
    world: Point3<f64>,
    r: usize,
) -> SfmrReconstruction {
    with_rendered_columns(fixture(scene, world), scene, r)
}

/// `recon`, a value over `scene`, carrying the columns [`with_columns`] adds
/// with the real bitmaps [`fixture_with_columns`] describes, each point's
/// reference recorded.
pub(in crate::bench) fn with_rendered_columns(
    recon: SfmrReconstruction,
    scene: &Scene,
    r: usize,
) -> SfmrReconstruction {
    let mut recon = with_columns(recon, r);
    let edited = EditedReconstruction::new(Arc::new(recon.clone()));
    let views = scene.views();
    let params = KeypointSubpixelParams {
        resolution: r as u32,
        ..KeypointSubpixelParams::default()
    };
    let n = recon.point_set.points.len();
    let mut bitmaps = Array4::<u8>::zeros((n, r, r, 4));
    let mut references = vec![-1i32; n];
    for (i, reference) in references.iter_mut().enumerate() {
        let Some(point) = edited.point(i as u32) else {
            continue;
        };
        let Some(patch) = point.patch_frame() else {
            continue;
        };
        let patch_views: Vec<u32> = point.observations().iter().map(|o| o.image_index).collect();
        let Some(keypoints) = (0..patch_views.len())
            .map(|k| {
                point
                    .keypoint_xy(k)
                    .map(|p| [f64::from(p[0]), f64::from(p[1])])
            })
            .collect::<Option<Vec<_>>>()
        else {
            continue;
        };
        let Some(rendered) = render_patch_bitmap(
            &patch,
            &views,
            crate::camera::sampler::test_pool(),
            &patch_views,
            &keypoints,
            |_| None,
            &params,
            &Progress::none(),
        )
        .unwrap() else {
            continue;
        };
        for (k, value) in rendered.rgba.iter().enumerate() {
            bitmaps[[i, k / (4 * r), (k / 4) % r, k % 4]] = *value;
        }
        *reference = rendered.reference as i32;
    }
    recon.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(bitmaps));
    recon.point_set.reference_observations = Some(references);
    recon.rebuild_derived_fields();
    recon
}

/// The fixture wrapped as a version with no edits.
pub(in crate::bench) fn edited(scene: &Scene, world: Point3<f64>) -> EditedReconstruction {
    EditedReconstruction::new(Arc::new(fixture(scene, world)))
}

pub(in crate::bench) const WORLD: Point3<f64> = Point3::new(0.0, 0.0, PLANE_Z);

/// An `embedded_patches` reconstruction over `scene` holding one point on the
/// plane at each of `points`, every one observed by every image at its exact
/// projection and standing on a patch that faces the cameras.
///
/// What the track-at-pixel tests hold one point out of: the points around it
/// are its neighbourhood, and each one's keypoints are the pairs a local map
/// between two photographs is fitted to.
pub(in crate::bench) fn fixture_points(
    scene: &Scene,
    points: &[Point3<f64>],
) -> SfmrReconstruction {
    let n = scene.len();
    let mut recon = fixture_of(scene, points[0], 1.0, &[0], &plane_patch(points[0]));
    let set = &mut recon.point_set;
    set.points = points
        .iter()
        .map(|&position| Point3D {
            position,
            w: 1.0,
            color: [120, 130, 140],
            rms_reprojection_error: 0.5,
            normal: Vector3::new(0.0, 0.0, -1.0),
        })
        .collect();
    set.tracks = (0..points.len() as u32)
        .flat_map(|point_index| {
            (0..n as u32).map(move |image_index| TrackObservation {
                image_index,
                point_index,
            })
        })
        .collect();
    set.observation_counts = vec![n as u32; points.len()];
    let mut keypoints = Array2::<f32>::zeros((points.len() * n, 2));
    for (p, &world) in points.iter().enumerate() {
        for image in 0..n {
            let px = scene.project(image, world);
            keypoints[[p * n + image, 0]] = px[0] as f32;
            keypoints[[p * n + image, 1]] = px[1] as f32;
        }
    }
    set.keypoints_xy = Some(keypoints);
    set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; n],
    };
    let patch = plane_patch(points[0]);
    let halfvec = |axis: Vector3<f64>| {
        let v = axis * HALF_EXTENT;
        [v.x as f32, v.y as f32, v.z as f32]
    };
    let rows = |v: [f32; 3]| {
        Array2::from_shape_vec((points.len(), 3), v.repeat(points.len())).expect("(P, 3)")
    };
    set.patch_u_halfvec_xyz = Some(rows(halfvec(patch.u_axis)));
    set.patch_v_halfvec_xyz = Some(rows(halfvec(patch.v_axis)));
    recon.rebuild_derived_fields();
    recon
}
