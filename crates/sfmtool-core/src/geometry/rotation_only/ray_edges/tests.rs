// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::AtomicBool;
use std::sync::Mutex;

use nalgebra::Matrix3;

use super::super::test_scenes::{far_field_scene, rx, ry, test_cam, Lcg, Scene, H, W};
use super::super::{
    average_rotations, covisible_image_pairs, fit_rotation_only,
    rotation_edge_candidates_by_shared_clusters,
};
use super::*;
use crate::camera::CameraModel;
use crate::geometry::rotation::rotation_angle;

fn angle_deg(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
    rotation_angle(&(a * b.transpose())).to_degrees()
}

fn pinhole_scene() -> Scene {
    far_field_scene(10, 130, 160, 0.2, &mut Lcg(11))
}

/// Every covisible pair of a scene, in the table's order.
fn all_pairs(cluster: &[u32], image: &[u32], pos: &[[f64; 2]]) -> Vec<[u32; 2]> {
    covisible_image_pairs(cluster, image, pos, &Progress::none())
        .unwrap()
        .iter()
        .map(|p| [p.image_a, p.image_b])
        .collect()
}

fn fisheye() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::EquidistantFisheye {
            focal_length: 300.0,
            principal_point_x: W as f64 / 2.0,
            principal_point_y: H as f64 / 2.0,
        },
        width: W,
        height: H,
        rolling_shutter: None,
    }
}

/// A fisheye capture that sees past 90° off axis: images turned 35° apart
/// about the vertical with centres 0.3 apart, far directions all round the
/// sphere and a near cloud a few units away, every point seen in at least two
/// images one cluster. Returns the observations, the true rotations, and the
/// first far cluster id.
struct FisheyeScene {
    cluster: Vec<u32>,
    image: Vec<u32>,
    pos: Vec<[f64; 2]>,
    rotations: Vec<Matrix3<f64>>,
    far_cid_start: u32,
}

fn fisheye_scene(n_img: usize) -> FisheyeScene {
    let cam = fisheye();
    let mut rng = Lcg(5);
    let rotations: Vec<Matrix3<f64>> = (0..n_img)
        .map(|i| rx(rng.uniform(-0.05, 0.05)) * ry(35f64.to_radians() * i as f64))
        .collect();
    let centres: Vec<Vector3<f64>> = (0..n_img)
        .map(|i| Vector3::new(0.3 * i as f64, 0.0, 0.0))
        .collect();
    let mut world: Vec<(Vector3<f64>, bool)> = Vec::new();
    for _ in 0..400 {
        let p = Vector3::new(
            rng.uniform(-6.0, 6.0),
            rng.uniform(-2.0, 2.0),
            rng.uniform(-6.0, 6.0),
        );
        if p.norm() > 2.0 {
            world.push((p, false));
        }
    }
    for _ in 0..600 {
        let d = Vector3::new(rng.gaussian(), rng.gaussian() * 0.3, rng.gaussian()).normalize();
        world.push((d * 1.0e6, true));
    }
    world.sort_by_key(|w| w.1);
    let mut scene = FisheyeScene {
        cluster: Vec::new(),
        image: Vec::new(),
        pos: Vec::new(),
        rotations: rotations.clone(),
        far_cid_start: 0,
    };
    let mut cid = 0u32;
    for (x, far) in world {
        let mut members = Vec::new();
        for i in 0..n_img {
            let pc = rotations[i] * (x - centres[i]);
            let Some((u, v)) = cam.ray_to_pixel([pc.x, pc.y, pc.z]) else {
                continue;
            };
            if (0.0..W as f64).contains(&u) && (0.0..H as f64).contains(&v) {
                members.push((
                    i as u32,
                    [u + 0.2 * rng.gaussian(), v + 0.2 * rng.gaussian()],
                ));
            }
        }
        if members.len() < 2 {
            continue;
        }
        if far && scene.far_cid_start == 0 {
            scene.far_cid_start = cid;
        }
        for (i, p) in members {
            scene.cluster.push(cid);
            scene.image.push(i);
            scene.pos.push(p);
        }
        cid += 1;
    }
    scene
}

/// A numpy stride: `linspace(0, n - 1, cap).astype(int64)`.
#[test]
fn stride_indexes_match_numpy_linspace() {
    assert_eq!(stride_indexes(10, 4), vec![0, 3, 6, 9]);
    assert_eq!(stride_indexes(11, 4), vec![0, 3, 6, 10]);
    assert_eq!(stride_indexes(5, 2), vec![0, 4]);
    assert_eq!(stride_indexes(5, 1), vec![0]);
    // 599 · (614 / 599) rounds below 614, and numpy sets the last entry to
    // the end.
    let long = stride_indexes(615, 600);
    assert_eq!(long.len(), 600);
    assert_eq!(long[597..], [611, 612, 614]);
}

/// On a pinhole capture each ray edge is the pair's true relative rotation,
/// its far field the far cloud and its near field the near cloud, and with
/// every correspondence read the inlier count is the far field's size.
#[test]
fn ray_edges_recover_pair_rotations_and_far_field() {
    let scene = pinhole_scene();
    let pairs = all_pairs(&scene.cluster, &scene.image, &scene.pos);
    let out = ray_rotation_edges(
        &[test_cam()],
        &[0; 10],
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &pairs,
        &RayRotationEdgesOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert!(out.edges.len() >= 30, "{} edges", out.edges.len());
    assert_eq!(out.inlier_counts.len(), out.edges.len());
    let (mut far_far, mut far_total, mut near_near, mut near_total) = (0, 0, 0, 0);
    for ((e, c), &n) in out
        .edges
        .iter()
        .zip(&out.correspondences)
        .zip(&out.inlier_counts)
    {
        let (pa, pb) = (
            &scene.poses[e.image_a as usize],
            &scene.poses[e.image_b as usize],
        );
        let err = angle_deg(&e.rotation, &(pb.r * pa.r.transpose()));
        assert!(
            err < 0.3,
            "edge {}-{} off by {err} deg",
            e.image_a,
            e.image_b
        );
        assert!(c.cluster_indexes.len() <= 600);
        assert_eq!(c.far_field.iter().filter(|&&f| f).count(), n);
        for (&cid, &far) in c.cluster_indexes.iter().zip(&c.far_field) {
            let is_far_cloud = cid >= scene.far_cid_start;
            if far {
                far_total += 1;
                far_far += is_far_cloud as usize;
            } else {
                near_total += 1;
                near_near += !is_far_cloud as usize;
            }
        }
    }
    assert!(
        far_far * 10 >= far_total * 9,
        "far field {far_far}/{far_total}"
    );
    assert!(
        near_near * 10 >= near_total * 9,
        "near field {near_near}/{near_total}"
    );
}

/// Above the correspondence cap the fit reads an even stride of them: the
/// inlier count is at most the cap while the far field, judged over every
/// correspondence, holds more.
#[test]
fn ray_edges_fit_a_stride_above_the_cap() {
    let scene = pinhole_scene();
    let pairs = all_pairs(&scene.cluster, &scene.image, &scene.pos);
    let options = RayRotationEdgesOptions {
        max_correspondences: 40,
        ..Default::default()
    };
    let out = ray_rotation_edges(
        &[test_cam()],
        &[0; 10],
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &pairs,
        &options,
        &Progress::none(),
    )
    .unwrap();
    assert!(!out.edges.is_empty());
    let mut wider = 0;
    for (c, &n) in out.correspondences.iter().zip(&out.inlier_counts) {
        assert!(n <= 40, "{n} inliers");
        wider += (c.far_field.iter().filter(|&&f| f).count() > 40) as usize;
    }
    assert!(wider > 0);
}

/// On a fisheye capture whose images are turned 35° apart, the ray edges
/// give the true relative rotations, their far fields include rays past 90°
/// off axis, and the composition — candidates by shared clusters, ray edges,
/// averaging weighted by inlier counts, the rotation-only fit — poses every
/// image and keeps the far field while refusing most of the near.
#[test]
fn ray_edges_compose_into_a_fisheye_rotation_only_start() {
    let n_img = 6;
    let scene = fisheye_scene(n_img);
    let cams = [fisheye()];
    let cam_idx = vec![0u32; n_img];
    let none = Progress::none();
    let covisible = covisible_image_pairs(&scene.cluster, &scene.image, &scene.pos, &none).unwrap();
    let candidates =
        rotation_edge_candidates_by_shared_clusters(&covisible, n_img, &Default::default())
            .unwrap();
    let edges = ray_rotation_edges(
        &cams,
        &cam_idx,
        &scene.cluster,
        &scene.image,
        &scene.pos,
        &candidates.image_pairs(),
        &RayRotationEdgesOptions::default(),
        &none,
    )
    .unwrap();
    assert!(
        edges.edges.len() >= n_img - 1,
        "{} edges",
        edges.edges.len()
    );
    let cam = &cams[0];
    let mut past_90 = 0;
    for (e, c) in edges.edges.iter().zip(&edges.correspondences) {
        let want =
            scene.rotations[e.image_b as usize] * scene.rotations[e.image_a as usize].transpose();
        let err = angle_deg(&e.rotation, &want);
        assert!(
            err < 0.2,
            "edge {}-{} off by {err} deg",
            e.image_a,
            e.image_b
        );
        for (p, &far) in c.positions_a.iter().zip(&c.far_field) {
            past_90 += (far && cam.pixel_to_ray(p[0], p[1]).unwrap()[2] > 0.0) as usize;
        }
    }
    assert!(past_90 > 0);

    let weights: Vec<f64> = edges.inlier_counts.iter().map(|&n| n as f64).collect();
    let averaged = average_rotations(&edges.edges, Some(&weights), &none).unwrap();
    assert_eq!(
        averaged.image_indexes,
        (0..n_img as u32).collect::<Vec<_>>()
    );
    let errs =
        super::super::test_scenes::aligned_rotation_errors(&scene.rotations, &averaged.rotations);
    assert!(errs.iter().all(|&e| e < 0.2), "errors (deg) {errs:?}");

    let fit = fit_rotation_only(
        &cams,
        &cam_idx,
        &averaged.image_indexes,
        &averaged.rotations,
        &scene.cluster,
        &scene.image,
        &scene.pos,
        2.0,
        &none,
    )
    .unwrap();
    let (mut far_kept, mut far_total, mut near_refused, mut near_total) = (0, 0, 0, 0);
    for (k, &cid) in scene.cluster.iter().enumerate() {
        if cid >= scene.far_cid_start {
            far_total += 1;
            far_kept += !fit.refused[k] as usize;
        } else {
            near_total += 1;
            near_refused += fit.refused[k] as usize;
        }
    }
    assert!(
        far_kept * 100 >= far_total * 95,
        "far kept {far_kept}/{far_total}"
    );
    assert!(
        near_refused * 10 >= near_total * 8,
        "near refused {near_refused}/{near_total}"
    );
}

/// Two cameras, a pinhole and the fisheye: each image's rays go through its
/// own camera, so a pair that mixes them still gives its rotation.
#[test]
fn ray_edges_read_each_image_through_its_own_camera() {
    let scene = fisheye_scene(3);
    // Image 1 re-observed through a pinhole of focal 250: the same rays, at
    // the pixels the pinhole gives, where it sees them.
    let (fish, pin) = (
        fisheye(),
        CameraIntrinsics {
            model: CameraModel::SimplePinhole {
                focal_length: 250.0,
                principal_point_x: W as f64 / 2.0,
                principal_point_y: H as f64 / 2.0,
            },
            width: W,
            height: H,
            rolling_shutter: None,
        },
    );
    let (mut c, mut i, mut p) = (Vec::new(), Vec::new(), Vec::new());
    for k in 0..scene.cluster.len() {
        let mut pos = scene.pos[k];
        if scene.image[k] == 1 {
            let ray = fish.pixel_to_ray(pos[0], pos[1]).unwrap();
            if ray[2] >= 0.0 {
                continue;
            }
            let Some((u, v)) = pin.ray_to_pixel(ray) else {
                continue;
            };
            pos = [u, v];
        }
        c.push(scene.cluster[k]);
        i.push(scene.image[k]);
        p.push(pos);
    }
    let out = ray_rotation_edges(
        &[fish, pin],
        &[0, 1, 0],
        &c,
        &i,
        &p,
        &[[1, 0], [1, 2]],
        &RayRotationEdgesOptions::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(out.edges.len(), 2);
    for e in &out.edges {
        assert_eq!(e.image_a, 1);
        let want = scene.rotations[e.image_b as usize] * scene.rotations[1].transpose();
        let err = angle_deg(&e.rotation, &want);
        assert!(
            err < 0.2,
            "edge {}-{} off by {err} deg",
            e.image_a,
            e.image_b
        );
    }
}

#[test]
fn ray_edges_are_deterministic_report_progress_and_stop_when_cancelled() {
    let scene = pinhole_scene();
    let pairs = all_pairs(&scene.cluster, &scene.image, &scene.pos);
    let run = |progress: &Progress| {
        ray_rotation_edges(
            &[test_cam()],
            &[0; 10],
            &scene.cluster,
            &scene.image,
            &scene.pos,
            &pairs,
            &RayRotationEdgesOptions::default(),
            progress,
        )
    };
    let a = run(&Progress::none()).unwrap();
    let counts = Mutex::new(Vec::new());
    let sink = |event: crate::progress::Event<'_>| {
        if let crate::progress::Event::Count { done, total, unit } = event {
            assert_eq!(unit, "pair");
            counts.lock().unwrap().push((done, total));
        }
    };
    assert_eq!(run(&Progress::to(&sink)).unwrap(), a);
    let total = Some(pairs.len() as u64);
    let want: Vec<(u64, Option<u64>)> = (0..=pairs.len() as u64).map(|d| (d, total)).collect();
    assert_eq!(counts.into_inner().unwrap(), want);
    let flag = AtomicBool::new(true);
    assert_eq!(
        run(&Progress::none().cancelled_by(&flag)),
        Err(RotationOnlyError::Cancelled)
    );
}

#[test]
fn ray_edges_refuse_bad_input() {
    let cam = test_cam();
    let none = Progress::none();
    let opts = RayRotationEdgesOptions::default();
    let p = [[500.0, 500.0]; 2];
    let call = |cams: &[CameraIntrinsics],
                cam_idx: &[u32],
                c: &[u32],
                i: &[u32],
                pos: &[[f64; 2]],
                pairs: &[[u32; 2]],
                opts: &RayRotationEdgesOptions| {
        ray_rotation_edges(cams, cam_idx, c, i, pos, pairs, opts, &none)
    };
    let cams = std::slice::from_ref(&cam);
    assert!(matches!(
        call(cams, &[0, 0], &[0, 0], &[0], &p, &[], &opts),
        Err(RotationOnlyError::Length {
            array: "image_indexes",
            ..
        })
    ));
    assert_eq!(
        call(cams, &[0, 0], &[1, 0], &[0, 1], &p, &[], &opts),
        Err(RotationOnlyError::ClusterIndexesDecrease { index: 1 })
    );
    assert_eq!(
        call(
            cams,
            &[0, 0],
            &[0, 0],
            &[0, 1],
            &[[0.0; 2], [f64::NAN, 0.0]],
            &[],
            &opts
        ),
        Err(RotationOnlyError::NonFinitePosition { index: 1 })
    );
    assert!(matches!(
        call(cams, &[0, 1], &[0, 0], &[0, 1], &p, &[], &opts),
        Err(RotationOnlyError::CameraIndex { image: 1, .. })
    ));
    assert!(matches!(
        call(cams, &[0, 0], &[0, 0], &[0, 2], &p, &[], &opts),
        Err(RotationOnlyError::ImageIndex {
            array: "image_indexes",
            index: 1,
            ..
        })
    ));
    assert!(matches!(
        call(
            cams,
            &[0, 0],
            &[0, 0],
            &[0, 1],
            &p,
            &[[0, 1], [2, 0]],
            &opts
        ),
        Err(RotationOnlyError::ImageIndex {
            array: "image_pairs",
            index: 1,
            image: 2,
            ..
        })
    ));
    assert_eq!(
        call(cams, &[0, 0], &[0, 0], &[0, 1], &p, &[[1, 1]], &opts),
        Err(RotationOnlyError::SelfPair {
            array: "image_pairs",
            index: 0
        })
    );
    assert_eq!(
        call(
            cams,
            &[0, 0, 0],
            &[0, 0],
            &[0, 1],
            &p,
            &[[0, 1], [1, 2], [1, 0]],
            &opts
        ),
        Err(RotationOnlyError::RepeatedPair {
            array: "image_pairs",
            index: 2
        })
    );
    let mut flat = cam.clone();
    flat.model = CameraModel::SimplePinhole {
        focal_length: 0.0,
        principal_point_x: 500.0,
        principal_point_y: 500.0,
    };
    assert!(matches!(
        call(
            &[cam.clone(), flat],
            &[0, 0],
            &[0, 0],
            &[0, 1],
            &p,
            &[],
            &opts
        ),
        Err(RotationOnlyError::Camera { camera: 1, .. })
    ));
    let mut shutter = cam.clone();
    shutter.rolling_shutter = Some(crate::camera::intrinsics::RollingShutter {
        scanlines: crate::camera::intrinsics::RollingShutterScanlines::Rows,
        rates: [f64::NAN, 0.0, 0.0],
    });
    assert!(matches!(
        call(
            std::slice::from_ref(&shutter),
            &[0, 0],
            &[0, 0],
            &[0, 1],
            &p,
            &[],
            &opts
        ),
        Err(RotationOnlyError::Camera { camera: 0, .. })
    ));
    let with = |o: RayRotationEdgesOptions| call(cams, &[0, 0], &[0, 0], &[0, 1], &p, &[], &o);
    for bad in [0.0, -1.0, f64::NAN] {
        assert!(matches!(
            with(RayRotationEdgesOptions {
                max_error_px: bad,
                ..Default::default()
            }),
            Err(RotationOnlyError::MaxError { .. })
        ));
    }
    assert!(matches!(
        with(RayRotationEdgesOptions {
            max_correspondences: 0,
            ..Default::default()
        }),
        Err(RotationOnlyError::Setting {
            name: "max_correspondences",
            ..
        })
    ));
    for samples in [0, MAX_RAY_SAMPLES + 1] {
        assert!(matches!(
            with(RayRotationEdgesOptions {
                samples,
                ..Default::default()
            }),
            Err(RotationOnlyError::Setting {
                name: "samples",
                ..
            })
        ));
    }
    // No pairs is not an error: there are no edges.
    assert!(with(RayRotationEdgesOptions::default())
        .unwrap()
        .edges
        .is_empty());
}
