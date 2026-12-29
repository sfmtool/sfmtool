// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The smallest scene in which Fill Surface Gaps finds a site, and a report of
//! more fill-ins than that scene gives: a textured plane seen by eight pinholes,
//! with a measured patch far from the others and two more 2.4 half-extents apart.
//!
//! The tests of the op here and those of its viewer surfaces read this one file.

use std::sync::{Arc, OnceLock};

use nalgebra::{Point3, UnitQuaternion, Vector3};
use ndarray::Array2;

use sfmtool_core::bench::{
    FillIn, FillInDrop, FillOutcome, FillSite, FillSurfaceGapsReport, SiteRefusals,
    SurfaceAgreement,
};
use sfmtool_core::camera::{CameraIntrinsics, CameraModel};
use sfmtool_core::patch::cloud::OrientedPatch;
use sfmtool_core::progress::Progress;
use sfmtool_core::{ObservationSource, SfmrReconstruction, TrackObservation};

/// The photographs' edge, in pixels.
pub(crate) const SIZE: u32 = 256;
/// The pinholes' focal length, in pixels.
const FOCAL: f64 = 200.0;
/// The plane's depth along world `+z`, which every camera looks down.
pub(crate) const DEPTH: f64 = 4.0;
/// The patches' half-extent: 12.5 px in every photograph.
const HALF: f64 = 0.25;
/// The camera centres, on the plane `z = 0`.
const CENTRES: [[f64; 2]; 8] = [
    [1.2, 0.0],
    [-1.2, 0.0],
    [0.0, 1.2],
    [0.0, -1.2],
    [0.85, 0.85],
    [-0.85, 0.85],
    [0.85, -0.85],
    [-0.85, -0.85],
];
/// The patches' centres on the plane: the last two are a site, 2.4
/// half-extents apart, and the first is more than `max_separation` from both.
const TILES: [[f64; 2]; 3] = [[0.2, 1.1], [-0.3, 0.0], [0.3, 0.0]];

/// The plane's grey level at world `(x, y)`: three sinusoids whose periods
/// are 10 to 18 px in the photographs.
fn texture(x: f64, y: f64) -> f64 {
    127.5 + 55.0 * (x * 17.0).sin() + 45.0 * (y * 23.0).cos() + 25.0 * ((x + y) * 31.0).sin()
}

/// The fixture's reconstruction: [`SfmrReconstruction::demo`]'s eight images
/// re-posed at [`CENTRES`], all looking down world `+z` through one pinhole,
/// and [`TILES`] as its points, each observed by every image at its exact
/// projection, with a patch frame facing the cameras and a flat patch
/// surface, measured where `measured`.
pub(crate) fn gap_recon(measured: bool) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(TILES.len());
    recon.image_set.cameras = vec![CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: FOCAL,
            focal_length_y: FOCAL,
            principal_point_x: f64::from(SIZE) / 2.0,
            principal_point_y: f64::from(SIZE) / 2.0,
        },
        width: SIZE,
        height: SIZE,
        rolling_shutter: None,
    }];
    assert_eq!(recon.image_set.images.len(), CENTRES.len());
    // A half-turn about x puts the camera's -z axis along world +z.
    let rotation = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI);
    for (image, centre) in recon.image_set.images.iter_mut().zip(CENTRES) {
        image.camera_index = 0;
        image.quaternion_wxyz = rotation;
        image.translation_xyz = -(rotation * Vector3::new(centre[0], centre[1], 0.0));
    }

    let normal = Vector3::new(0.0, 0.0, -1.0);
    let set = &mut recon.point_set;
    let images = CENTRES.len();
    for (point, tile) in set.points.iter_mut().zip(TILES) {
        point.position = Point3::new(tile[0], tile[1], DEPTH);
        point.w = 1.0;
        point.normal = normal.cast();
    }
    set.tracks = (0..TILES.len())
        .flat_map(|p| {
            (0..images).map(move |image| TrackObservation {
                image_index: image as u32,
                point_index: p as u32,
            })
        })
        .collect();
    set.observation_counts = vec![images as u32; TILES.len()];
    let mut keypoints = Array2::<f32>::zeros((set.tracks.len(), 2));
    for (row, track) in set.tracks.iter().enumerate() {
        let image = &recon.image_set.images[track.image_index as usize];
        let point = set.points[track.point_index as usize].position;
        let cam = image.quaternion_wxyz * point.coords + image.translation_xyz;
        let (x, y) = recon.image_set.cameras[0]
            .ray_to_pixel([cam.x, cam.y, cam.z])
            .expect("every camera sees every patch");
        keypoints[[row, 0]] = x as f32;
        keypoints[[row, 1]] = y as f32;
    }
    set.keypoints_xy = Some(keypoints);
    let mut u = Array2::<f32>::zeros((TILES.len(), 3));
    let mut v = Array2::<f32>::zeros((TILES.len(), 3));
    for (p, point) in set.points.iter().enumerate() {
        let patch =
            OrientedPatch::from_center_normal(point.position, normal, Vector3::y(), [HALF, HALF]);
        for c in 0..3 {
            u[[p, c]] = (patch.u_axis[c] * HALF) as f32;
            v[[p, c]] = (patch.v_axis[c] * HALF) as f32;
        }
    }
    set.patch_u_halfvec_xyz = Some(u);
    set.patch_v_halfvec_xyz = Some(v);
    set.observations = ObservationSource::EmbeddedPatches {
        image_file_hashes: vec![[0u8; 16]; images],
    };
    recon.metadata.feature_source = "embedded_patches".to_string();
    recon.rebuild_derived_fields();

    let mut recon = recon
        .to_patch_surfaces(&Progress::none())
        .expect("every point has a frame");
    if measured {
        let mut surface = recon
            .point_set
            .patch_surface()
            .expect("just converted")
            .clone();
        surface.status.fill(1);
        recon.point_set.patch_surface = Some(Arc::new(surface));
        recon
            .point_set
            .validate_patch_surface()
            .expect("default rows may be measured");
    }
    recon
}

/// What each camera of [`gap_recon`] sees of the textured plane, as the RGB
/// bytes of a [`SIZE`] by [`SIZE`] photograph.
pub(crate) fn photographs() -> &'static Vec<Vec<u8>> {
    static PHOTOGRAPHS: OnceLock<Vec<Vec<u8>>> = OnceLock::new();
    PHOTOGRAPHS.get_or_init(|| {
        let recon = gap_recon(true);
        let camera = &recon.image_set.cameras[0];
        recon
            .image_set
            .images
            .iter()
            .map(|image| {
                let world_from_cam = image.quaternion_wxyz.inverse();
                let centre = image.camera_center();
                let mut data = Vec::with_capacity((SIZE * SIZE * 3) as usize);
                for row in 0..SIZE {
                    for col in 0..SIZE {
                        let ray = camera
                            .pixel_to_ray(f64::from(col) + 0.5, f64::from(row) + 0.5)
                            .unwrap();
                        let d = world_from_cam * Vector3::from(ray);
                        let t = (DEPTH - centre.z) / d.z;
                        let grey = texture(centre.x + t * d.x, centre.y + t * d.y)
                            .clamp(0.0, 255.0)
                            .round() as u8;
                        data.extend([grey; 3]);
                    }
                }
                data
            })
            .collect()
    })
}

/// A site between `a` and `b`, accepted as `point` with agreements `z`, or
/// dropped.
fn site(a: u32, b: u32, outcome: Result<(u32, [Option<f32>; 2]), FillInDrop>) -> FillSite {
    FillSite {
        neighbours: [a, b],
        centre: [0.0; 3],
        half_extent: 0.25,
        gap_px: 0.1,
        outcome: match outcome {
            Ok((point, z)) => FillOutcome::Accepted(FillIn {
                point,
                views: 4,
                added_by_search: 0,
                included_share: 0.9,
                moved_half_extents: 0.1,
                agreement: z.map(|z| {
                    z.map(|z| SurfaceAgreement {
                        parallax_px: z * 0.15,
                        z,
                        texels: 100,
                    })
                }),
            }),
            Err(drop) => FillOutcome::Dropped(drop),
        },
    }
}

/// A report of four fill-ins and three dropped sites, with refusals of three
/// kinds, of a run whose bar is `noise_bar_sigmas`.
pub(crate) fn mixed_report(noise_bar_sigmas: f64) -> FillSurfaceGapsReport {
    let sites = vec![
        site(0, 1, Ok((10, [Some(0.5), Some(-1.0)]))),
        site(
            1,
            2,
            Err(FillInDrop::NotConverged {
                moved_half_extents: 0.2,
            }),
        ),
        site(2, 3, Ok((11, [Some(-4.3), Some(0.2)]))),
        site(3, 4, Ok((12, [None, None]))),
        site(
            4,
            5,
            Err(FillInDrop::TooFewViews {
                views: 2,
                needed: 3,
            }),
        ),
        site(5, 6, Ok((13, [None, Some(2.0)]))),
        site(
            6,
            7,
            Err(FillInDrop::NotConverged {
                moved_half_extents: 0.3,
            }),
        ),
    ];
    FillSurfaceGapsReport {
        points_at_infinity: 2,
        unmeasured_points: 1,
        candidate_pairs: 16,
        refusals: SiteRefusals {
            too_close: 5,
            depth_edge: 3,
            crease: 1,
            ..Default::default()
        },
        ..FillSurfaceGapsReport::of_sites(sites, noise_bar_sigmas)
    }
}
