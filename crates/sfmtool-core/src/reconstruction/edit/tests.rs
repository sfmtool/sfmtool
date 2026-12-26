// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Editing a reconstruction that carries per-point patch frames: the frames
//! have to survive the same transforms, filters and merges the points do.

use std::sync::Arc;

use super::*;
use crate::geometry::RotQuaternion;
use crate::progress::Progress;
use crate::Se3Transform;
use nalgebra::{UnitQuaternion, Vector3 as V3};
use ndarray::{Array2, Array4, Axis};
use sfmtool_sfmr_format::{
    NO_REFERENCE_IMAGE, POINT_CONSTRAINT_FREE, POINT_CONSTRAINT_HELD, POINT_CONSTRAINT_RANGED,
};

/// A demo reconstruction with a per-point patch frame attached: `u` along
/// +x and `v` along +y (so `u × v` is +z), plus distinct-per-cell bitmaps.
fn demo_with_patches() -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(4);
    let p = recon.point_set.points.len();
    let mut u = Array2::<f32>::zeros((p, 3));
    let mut v = Array2::<f32>::zeros((p, 3));
    for i in 0..p {
        u[[i, 0]] = 0.1 * (i + 1) as f32;
        v[[i, 1]] = 0.2 * (i + 1) as f32;
    }
    let bitmaps = Array4::<u8>::from_shape_fn((p, 2, 2, 4), |(i, y, x, c)| {
        ((i * 13 + y * 5 + x * 3 + c) % 256) as u8
    });
    recon.point_set.patch_u_halfvec_xyz = Some(u);
    recon.point_set.patch_v_halfvec_xyz = Some(v);
    recon.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(bitmaps));
    recon
}

fn approx(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-5, "{a} != {b}");
}

#[test]
fn se3_transform_rotates_and_scales_patch_frame_and_normals() {
    let recon = demo_with_patches();
    let u0 = recon.point_set.patch_u_halfvec_xyz.clone().unwrap();
    let v0 = recon.point_set.patch_v_halfvec_xyz.clone().unwrap();
    let bitmaps0 = recon.point_set.patch_bitmaps_y_x_rgba.clone().unwrap();
    let n0: Vec<_> = recon.point_set.points.iter().map(|p| p.normal).collect();

    // 90° about +z, uniform scale 2, arbitrary translation.
    let rot = RotQuaternion::from_nalgebra(UnitQuaternion::from_axis_angle(
        &V3::z_axis(),
        std::f64::consts::FRAC_PI_2,
    ));
    let t = Se3Transform::new(rot.clone(), V3::new(1.0, 2.0, 3.0), 2.0);
    let out = recon.apply_se3_transform(&t);

    // Bitmaps are pose-invariant: carried byte-for-byte.
    assert_eq!(
        out.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap(),
        &bitmaps0
    );

    let u1 = out.point_set.patch_u_halfvec_xyz.as_ref().unwrap();
    let v1 = out.point_set.patch_v_halfvec_xyz.as_ref().unwrap();
    for i in 0..recon.point_set.points.len() {
        // Half-vectors: rotated by R and scaled by s.
        for (a0, a1) in [(&u0, u1), (&v0, v1)] {
            let src = V3::new(a0[[i, 0]] as f64, a0[[i, 1]] as f64, a0[[i, 2]] as f64);
            let want = rot.rotate_vector(&src) * t.scale;
            approx(a1[[i, 0]] as f64, want.x);
            approx(a1[[i, 1]] as f64, want.y);
            approx(a1[[i, 2]] as f64, want.z);
        }
        // Normal: a direction, rotated by R (no scale, stays unit).
        let nn = V3::new(n0[i].x as f64, n0[i].y as f64, n0[i].z as f64);
        let want_n = rot.rotate_vector(&nn);
        approx(out.point_set.points[i].normal.x as f64, want_n.x);
        approx(out.point_set.points[i].normal.y as f64, want_n.y);
        approx(out.point_set.points[i].normal.z as f64, want_n.z);
    }

    // The frame stays rigid: normalize(u × v) just rotates by R. Check pt 0,
    // whose pre-transform u × v is +z.
    let u1v = V3::new(u1[[0, 0]] as f64, u1[[0, 1]] as f64, u1[[0, 2]] as f64);
    let v1v = V3::new(v1[[0, 0]] as f64, v1[[0, 1]] as f64, v1[[0, 2]] as f64);
    let n_patch = u1v.cross(&v1v).normalize();
    let want = rot.rotate_vector(&V3::z());
    approx(n_patch.x, want.x);
    approx(n_patch.y, want.y);
    approx(n_patch.z, want.z);
}

#[test]
fn filter_keeps_patch_rows_for_surviving_points() {
    let recon = demo_with_patches();
    let u0 = recon.point_set.patch_u_halfvec_xyz.clone().unwrap();
    let mask = vec![true, false, true, false];
    let out = recon.filter_points_by_mask(&mask);

    assert_eq!(out.point_count(), 2);
    let u1 = out.point_set.patch_u_halfvec_xyz.as_ref().unwrap();
    assert_eq!(u1.shape(), &[2, 3]);
    // Kept rows are the source rows 0 and 2, unchanged.
    approx(u1[[0, 0]] as f64, u0[[0, 0]] as f64);
    approx(u1[[1, 0]] as f64, u0[[2, 0]] as f64);
    assert_eq!(
        out.point_set
            .patch_bitmaps_y_x_rgba
            .as_ref()
            .unwrap()
            .shape()[0],
        2
    );
}

/// A four-point demo whose points 1 and 3 are constrained: point 1 held, point
/// 3 ranged at 10 m from image 5. The reference is a late image so an image
/// subset that keeps only the early ones drops it.
fn demo_with_constraints() -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(4);
    let mut constraints = PointConstraintColumns::all_free(recon.point_set.points.len());
    constraints.point_constraints[1] = POINT_CONSTRAINT_HELD;
    constraints.point_constraints[3] = POINT_CONSTRAINT_RANGED;
    constraints.constraint_distances[3] = 10.0;
    constraints.constraint_reference_images[3] = 5;
    recon.point_set.point_constraints = Some(constraints);
    recon
}

#[test]
fn filter_keeps_constraint_rows_for_surviving_points() {
    let recon = demo_with_constraints();
    let out = recon.filter_points_by_mask(&[false, true, false, true]);

    let c = out.point_set.point_constraints.as_ref().unwrap();
    assert_eq!(c.len(), 2);
    // The source's points 1 and 3, in order and unchanged.
    assert_eq!(
        c.point_constraints,
        vec![POINT_CONSTRAINT_HELD, POINT_CONSTRAINT_RANGED]
    );
    assert!(c.constraint_distances[0].is_nan());
    assert_eq!(c.constraint_distances[1], 10.0);
    assert_eq!(c.constraint_reference_images, vec![NO_REFERENCE_IMAGE, 5]);
    out.validate_point_columns().unwrap();
}

#[test]
fn subset_remaps_a_distance_reference_onto_the_kept_images() {
    let recon = demo_with_constraints();
    // Keep images 5, 0 and 2, in that order: the reference image survives at a
    // new index, which is what the distance has to follow.
    let out = recon.subset_by_image_indices(&[5, 0, 2], false).unwrap();

    let c = out.point_set.point_constraints.as_ref().unwrap();
    assert_eq!(c.point_constraints[3], POINT_CONSTRAINT_RANGED);
    assert_eq!(c.constraint_distances[3], 10.0);
    assert_eq!(c.constraint_reference_images[3], 0);
    out.validate_point_columns().unwrap();
}

#[test]
fn subset_frees_a_point_whose_reference_image_is_dropped() {
    let recon = demo_with_constraints();
    // Image 5 is gone, so nothing is left to measure the distance from.
    let out = recon.subset_by_image_indices(&[0, 1, 2], false).unwrap();

    let c = out.point_set.point_constraints.as_ref().unwrap();
    assert_eq!(c.point_constraints[3], POINT_CONSTRAINT_FREE);
    assert!(c.constraint_distances[3].is_nan());
    assert_eq!(c.constraint_reference_images[3], NO_REFERENCE_IMAGE);
    // A held point names no image, so the same subset leaves it held.
    assert_eq!(c.point_constraints[1], POINT_CONSTRAINT_HELD);
    out.validate_point_columns().unwrap();
}

#[test]
fn se3_transform_scales_a_distance_with_the_scene() {
    let recon = demo_with_constraints();
    let rot = RotQuaternion::from_nalgebra(UnitQuaternion::from_axis_angle(
        &V3::z_axis(),
        std::f64::consts::FRAC_PI_2,
    ));
    let out = recon.apply_se3_transform(&Se3Transform::new(rot, V3::new(1.0, 2.0, 3.0), 2.0));

    let c = out.point_set.point_constraints.as_ref().unwrap();
    // The distance is in the solve's own units, which the similarity rescales.
    approx(c.constraint_distances[3], 20.0);
    assert_eq!(c.constraint_reference_images[3], 5);
    assert!(c.constraint_distances[1].is_nan());
}

/// A demo reconstruction whose depth statistics are real rather than the
/// demo's empty placeholders, with every normal then set to one direction the
/// statistics pass would never produce, so a transform that rotated anything
/// else into the normals would be caught.
fn demo_with_depth_statistics() -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(64);
    recon.recompute_depth_statistics(&Progress::none()).unwrap();
    let odd = nalgebra::Vector3::new(0.48f32, -0.6, 0.64);
    for point in recon.point_set.points.iter_mut() {
        point.normal = odd;
    }
    recon
}

/// The six length fields of one image's depth statistics, in a fixed order.
fn depth_lengths(recon: &SfmrReconstruction, image: usize) -> [Option<f64>; 6] {
    let stats = &recon.image_set.depth_statistics.images[image];
    [
        stats.histogram_min_z,
        stats.histogram_max_z,
        stats.observed.min_z,
        stats.observed.max_z,
        stats.observed.median_z,
        stats.observed.mean_z,
    ]
}

#[test]
fn se3_transform_scales_the_depth_statistics_and_keeps_the_counts() {
    let recon = demo_with_depth_statistics();
    let scale = 2.5;
    let rot = RotQuaternion::from_nalgebra(UnitQuaternion::from_axis_angle(
        &nalgebra::Unit::new_normalize(V3::new(1.0, 2.0, -0.5)),
        0.7,
    ));
    let out = recon.apply_se3_transform(&Se3Transform::new(
        rot.clone(),
        V3::new(-3.0, 0.5, 4.0),
        scale,
    ));

    assert!(
        (0..recon.image_set.images.len()).any(|i| depth_lengths(&recon, i)[2].is_some()),
        "the fixture has depths to scale"
    );
    for i in 0..recon.image_set.images.len() {
        for (before, after) in depth_lengths(&recon, i)
            .into_iter()
            .zip(depth_lengths(&out, i))
        {
            assert_eq!(before.map(|z| z * scale), after);
        }
        let (a, b) = (
            &recon.image_set.depth_statistics.images[i].observed,
            &out.image_set.depth_statistics.images[i].observed,
        );
        assert_eq!((a.count, a.infinity_count), (b.count, b.infinity_count));
    }
    assert_eq!(
        recon.image_set.depth_histogram_counts,
        out.image_set.depth_histogram_counts
    );

    // The multiplication is the answer a re-derivation from the transformed
    // poses and points gives.
    let mut rederived = out.clone();
    rederived
        .recompute_depth_statistics(&Progress::none())
        .unwrap();
    for i in 0..out.image_set.images.len() {
        for (ours, theirs) in depth_lengths(&out, i)
            .into_iter()
            .zip(depth_lengths(&rederived, i))
        {
            match (ours, theirs) {
                (Some(ours), Some(theirs)) => assert!(
                    (ours - theirs).abs() <= 1e-9 * theirs.abs().max(1.0),
                    "image {i}: {ours} vs re-derived {theirs}"
                ),
                (ours, theirs) => assert_eq!(ours, theirs),
            }
        }
    }

    // The normals were rotated and nothing else.
    let want = rot.rotate_vector(&V3::new(0.48, -0.6, 0.64));
    for point in &out.point_set.points {
        approx(point.normal.x as f64, want.x);
        approx(point.normal.y as f64, want.y);
        approx(point.normal.z as f64, want.z);
    }
}

#[test]
fn se3_transform_without_a_scale_leaves_the_depth_statistics_alone() {
    let recon = demo_with_depth_statistics();
    let rot = RotQuaternion::from_nalgebra(UnitQuaternion::from_axis_angle(&V3::y_axis(), 1.1));
    for transform in [
        Se3Transform::new(rot, V3::zeros(), 1.0),
        Se3Transform::new(RotQuaternion::identity(), V3::new(5.0, -2.0, 1.0), 1.0),
    ] {
        let out = recon.apply_se3_transform(&transform);
        for i in 0..recon.image_set.images.len() {
            assert_eq!(depth_lengths(&recon, i), depth_lengths(&out, i));
        }
        assert_eq!(
            recon.image_set.depth_histogram_counts,
            out.image_set.depth_histogram_counts
        );
    }
}

/// `demo_with_patches` with reference observations: points 0..4 see images
/// `(i, i + 1)`, and name their second, first, second and no observation.
fn demo_with_references() -> SfmrReconstruction {
    let mut recon = demo_with_patches();
    recon.point_set.reference_observations = Some(vec![1, 0, 1, -1]);
    recon
}

/// The image each point's reference observation is in, `None` for none.
fn reference_images(recon: &SfmrReconstruction) -> Vec<Option<u32>> {
    let set = &recon.point_set;
    (0..set.point_count())
        .map(|p| {
            set.reference_observation_row(p)
                .map(|row| set.tracks[row].image_index)
        })
        .collect()
}

#[test]
fn a_point_filter_keeps_each_survivor_s_reference() {
    let recon = demo_with_references();
    let before = reference_images(&recon);
    let out = recon.filter_points_by_mask(&[true, false, true, true]);
    assert_eq!(out.point_set.reference_observations, Some(vec![1, 1, -1]));
    assert_eq!(
        reference_images(&out),
        vec![before[0], before[2], before[3]]
    );
}

#[test]
fn an_image_subset_moves_each_reference_with_its_observation_or_drops_it() {
    let recon = demo_with_references();
    // Drop image 1, and reverse the rest, so every image is renumbered and
    // point 1's observations change places.
    let keep: Vec<u32> = (0..8u32).rev().filter(|&i| i != 1).collect();
    let new_of = |old: u32| keep.iter().position(|&k| k == old).map(|n| n as u32);
    let before = reference_images(&recon);
    for drop_orphans in [false, true] {
        let out = recon.subset_by_image_indices(&keep, drop_orphans).unwrap();
        out.validate_point_columns().unwrap();
        let after = reference_images(&out);
        // Point 0's reference was in image 1, and point 1's too: both are
        // gone. Points 2 and 3 keep theirs, renumbered.
        let expected: Vec<Option<u32>> =
            before.iter().map(|image| image.and_then(new_of)).collect();
        assert_eq!(after, expected, "drop_orphans {drop_orphans}");
    }
    // A point whose reference observation went keeps its bitmap, the render
    // of an observation it no longer has, beside `-1`.
    let out = recon.subset_by_image_indices(&keep, false).unwrap();
    let refs = out.point_set.reference_observations.as_ref().unwrap();
    let (old, new) = (
        recon.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap(),
        out.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap(),
    );
    for p in [0, 1] {
        assert_eq!(refs[p], -1, "point {p}");
        assert_eq!(new.index_axis(Axis(0), p), old.index_axis(Axis(0), p));
    }
}

#[test]
fn a_reordered_track_keeps_its_reference_through_a_save() {
    let recon = demo_with_references();
    let keep: Vec<u32> = (0..8u32).rev().collect();
    let out = recon.subset_by_image_indices(&keep, true).unwrap();
    let images_before = reference_images(&out);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let path = dir.join("r.sfmr");
    let mut data = out.to_sfmr_data();
    sfmtool_sfmr_format::write_sfmr(&path, &mut data).unwrap();
    let loaded =
        SfmrReconstruction::from_sfmr_data(sfmtool_sfmr_format::read_sfmr(&path).unwrap()).unwrap();
    assert_eq!(reference_images(&loaded), images_before);
}

#[test]
fn subset_keeping_all_images_carries_the_patch_frame() {
    let recon = demo_with_patches();
    let u0 = recon.point_set.patch_u_halfvec_xyz.clone().unwrap();
    let all: Vec<u32> = (0..recon.image_set.images.len() as u32).collect();
    let out = recon.subset_by_image_indices(&all, true).unwrap();

    assert_eq!(out.point_count(), recon.point_count());
    assert_eq!(out.point_set.patch_u_halfvec_xyz.as_ref().unwrap(), &u0);
    assert_eq!(
        out.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap(),
        recon.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap()
    );
}

#[test]
fn subset_of_a_value_without_thumbnails_has_none() {
    let recon = SfmrReconstruction::demo(4);
    assert!(recon.image_set.thumbnails_y_x_rgb.is_none());
    let out = recon.subset_by_image_indices(&[2, 0], false).unwrap();
    assert!(out.image_set.thumbnails_y_x_rgb.is_none());
}

#[test]
fn subset_keeps_the_thumbnail_rows_of_the_kept_images_in_order() {
    let mut recon = SfmrReconstruction::demo(4);
    let n = recon.image_set.images.len();
    let edge = crate::THUMBNAIL_SIZE;
    recon.image_set.thumbnails_y_x_rgb = Some(Arc::new(Array4::<u8>::from_shape_fn(
        (n, edge, edge, 3),
        |(i, y, x, c)| ((i * 41 + y + x * 2 + c) % 256) as u8,
    )));
    let out = recon.subset_by_image_indices(&[2, 0], false).unwrap();
    let before = recon.image_set.thumbnails_y_x_rgb.as_ref().unwrap();
    let after = out.image_set.thumbnails_y_x_rgb.as_ref().unwrap();
    assert_eq!(after.shape(), [2, edge, edge, 3]);
    assert_eq!(
        after.index_axis(ndarray::Axis(0), 0),
        before.index_axis(ndarray::Axis(0), 2)
    );
    assert_eq!(
        after.index_axis(ndarray::Axis(0), 1),
        before.index_axis(ndarray::Axis(0), 0)
    );
}

/// `demo_with_references` with every per-observation column filled with a
/// value that names its row: the feature index, the inline keypoint, the
/// confidence and the reading's view angle.
fn demo_with_observation_columns() -> SfmrReconstruction {
    use crate::camera::sampler::{Sampler, SamplerChoice};
    use crate::patch::normal_refine::PatchWindow;
    use crate::reconstruction::{ObservationReading, ObservationReadings};

    let mut recon = demo_with_references();
    let n = recon.point_set.tracks.len();
    if let ObservationSource::SiftFiles {
        feature_indexes, ..
    } = &mut recon.point_set.observations
    {
        *feature_indexes = (0..n as u32).map(|k| 100 + k).collect();
        recon.point_set.keypoints_xy =
            Some(Array2::from_shape_fn((n, 2), |(k, c)| (10 * k + c) as f32));
    } else {
        panic!("the demo is sift_files");
    }
    recon.point_set.observation_confidence = Some((0..n as u8).map(|k| 1 + k).collect());
    let options = crate::reconstruction::observation_reading_options(
        SamplerChoice::Fixed(Sampler::Bilinear),
        8,
        PatchWindow::Uniform,
    );
    let mut readings = ObservationReadings::not_measured(n, options);
    for (k, row) in readings.rows.iter_mut().enumerate() {
        *row = ObservationReading {
            cos_view_angle: k as f32,
            ..ObservationReading::NOT_MEASURED
        };
    }
    recon.point_set.observation_readings = Some(readings);
    recon.rebuild_derived_fields();
    recon
}

/// Every per-observation value of row `row`: its image, its feature index, its
/// keypoint, its confidence and its reading's view angle.
fn observation_row(recon: &SfmrReconstruction, row: usize) -> (u32, u32, [f32; 2], u8, f32) {
    let set = &recon.point_set;
    let (
        ObservationSource::SiftFiles {
            feature_indexes, ..
        },
        Some(kp),
    ) = (&set.observations, &set.keypoints_xy)
    else {
        panic!("sift_files with inline keypoints");
    };
    (
        set.tracks[row].image_index,
        feature_indexes[row],
        [kp[[row, 0]], kp[[row, 1]]],
        set.observation_confidence.as_ref().unwrap()[row],
        set.observation_readings.as_ref().unwrap().rows[row].cos_view_angle,
    )
}

#[test]
fn an_image_reorder_keeps_each_track_in_image_order_with_its_columns() {
    let recon = demo_with_observation_columns();
    let before_refs = reference_images(&recon);
    // Reverse the images, so every two-observation track would come out
    // backwards if its rows kept their input order, and drop image 2.
    let keep: Vec<u32> = (0..8u32).rev().filter(|&i| i != 2).collect();
    let new_of = |old: u32| keep.iter().position(|&k| k == old).map(|n| n as u32);
    for drop_orphans in [false, true] {
        let out = recon.subset_by_image_indices(&keep, drop_orphans).unwrap();
        out.validate_observation_columns().unwrap();
        out.validate_point_columns().unwrap();
        let set = &out.point_set;

        // Each point's rows are in image order.
        for p in 0..set.point_count() {
            let run = &set.tracks[set.observation_offsets[p]..set.observation_offsets[p + 1]];
            assert!(
                run.windows(2).all(|w| w[0].image_index <= w[1].image_index),
                "drop_orphans {drop_orphans}: point {p}'s rows {run:?}"
            );
        }

        // Each kept row carries the columns of the input row it came from:
        // the same point (by the points it kept) in the renumbered image.
        let kept_points: Vec<usize> = (0..recon.point_count())
            .filter(|&p| {
                !drop_orphans
                    || recon.point_set.tracks[recon.point_set.observation_offsets[p]
                        ..recon.point_set.observation_offsets[p + 1]]
                        .iter()
                        .any(|t| new_of(t.image_index).is_some())
            })
            .collect();
        let mut expected = Vec::new();
        for &p in &kept_points {
            let mut rows: Vec<_> = (recon.point_set.observation_offsets[p]
                ..recon.point_set.observation_offsets[p + 1])
                .filter_map(|row| {
                    let (image, f, kp, c, r) = observation_row(&recon, row);
                    new_of(image).map(|image| (image, f, kp, c, r))
                })
                .collect();
            rows.sort_by_key(|row| row.0);
            expected.extend(rows);
        }
        let got: Vec<_> = (0..set.tracks.len())
            .map(|row| observation_row(&out, row))
            .collect();
        assert_eq!(got, expected, "drop_orphans {drop_orphans}");

        // Each reference follows its observation to its sorted place.
        let want_refs: Vec<Option<u32>> = kept_points
            .iter()
            .map(|&p| before_refs[p].and_then(new_of))
            .collect();
        assert_eq!(
            reference_images(&out),
            want_refs,
            "drop_orphans {drop_orphans}"
        );
    }
}

/// `SfmrReconstruction::demo(8)` with an inline keypoint column whose row `k`
/// sits `k + 1` px to the right of its point's projection, so observation
/// row `k` has a reprojection error of `k + 1` px.
fn demo_with_offset_keypoints() -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(8);
    let set = &recon.point_set;
    let mut column = Array2::<f32>::zeros((set.tracks.len(), 2));
    for (k, obs) in set.tracks.iter().enumerate() {
        let image = &recon.image_set.images[obs.image_index as usize];
        let camera = &recon.image_set.cameras[image.camera_index as usize];
        let point = &set.points[obs.point_index as usize];
        let p_cam = image.quaternion_wxyz * point.position.coords + image.translation_xyz;
        let (u, v) = camera.ray_to_pixel([p_cam.x, p_cam.y, p_cam.z]).unwrap();
        column[[k, 0]] = (u + (k + 1) as f64) as f32;
        column[[k, 1]] = v as f32;
    }
    recon.point_set.keypoints_xy = Some(column);
    recon
}

#[test]
fn an_image_subset_scores_again_each_point_that_loses_an_observation() {
    let recon = demo_with_offset_keypoints();
    let stored: Vec<f32> = recon
        .point_set
        .points
        .iter()
        .map(|p| p.rms_reprojection_error)
        .collect();
    // Point p sees images p and p + 1 (point 7 sees 0 and 7), at rows 2p and
    // 2p + 1. Dropping image 1 leaves point 0 with its image-0 row (row 0,
    // 1 px) and point 1 with its image-2 row (row 3, 4 px).
    let keep: Vec<u32> = (0..8u32).filter(|&i| i != 1).collect();
    let out = recon.subset_by_image_indices(&keep, true).unwrap();
    let got: Vec<f32> = out
        .point_set
        .points
        .iter()
        .map(|p| p.rms_reprojection_error)
        .collect();
    assert!((got[0] - 1.0).abs() < 1e-3, "point 0: {}", got[0]);
    assert!((got[1] - 4.0).abs() < 1e-3, "point 1: {}", got[1]);
    // The points that keep both observations keep the error they stored.
    assert_eq!(&got[2..], &stored[2..]);

    // Dropping images 0 and 1 leaves point 0 no observation: kept as an
    // orphan, it stores 0.0.
    let keep: Vec<u32> = (2..8u32).collect();
    let out = recon.subset_by_image_indices(&keep, false).unwrap();
    assert_eq!(out.point_set.points[0].rms_reprojection_error, 0.0);
    // Point 7 keeps its image-7 row (row 15, 16 px).
    assert!((out.point_set.points[7].rms_reprojection_error - 16.0).abs() < 1e-3);
}

#[test]
fn an_image_subset_without_inline_keypoints_keeps_the_stored_errors() {
    let recon = SfmrReconstruction::demo_without_keypoints(8);
    let keep: Vec<u32> = (0..8u32).filter(|&i| i != 1).collect();
    let out = recon.subset_by_image_indices(&keep, true).unwrap();
    for (a, b) in out.point_set.points.iter().zip(&recon.point_set.points) {
        assert_eq!(a.rms_reprojection_error, b.rms_reprojection_error);
    }
}

/// An image subset of a value built by hand whose measurement columns
/// disagree in length does not panic: a row with no image index reads as one
/// whose endpoints are absent, which every subset keeps, and a kept row's
/// missing columns read as not a number, metres and an empty label.
#[test]
fn a_subset_of_measurement_columns_of_different_lengths_does_not_panic() {
    use ndarray::{Array1, Array2, Array3};
    let mut recon = SfmrReconstruction::demo(10);
    recon.image_set.measurements = crate::MeasurementsData {
        distance: Some(crate::DistanceMeasurementsData {
            distances: Array1::from(vec![1.0, 2.0, 3.0]),
            units: Array1::from(vec![crate::LengthUnit::Inch.code()]),
            image_indexes: Array2::from_shape_vec((2, 2), vec![0, 2, 3, 4]).unwrap(),
            endpoints_xy: Array3::from_shape_vec((1, 2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            labels: vec!["only".into()],
        }),
    };
    let keep: Vec<u32> = (0..recon.image_count() as u32)
        .filter(|&i| i != 1)
        .collect();
    let subset = recon
        .subset_by_image_indices(&keep, true)
        .expect("the subset runs");
    let m = subset
        .image_set
        .measurements
        .distance
        .as_ref()
        .expect("every row survives");
    // Row 2 has no image index, so its endpoints are absent and it is kept.
    assert_eq!(m.len(), 3);
    assert_eq!(m.image_indexes.row(0).to_vec(), vec![0, 1]);
    assert_eq!(m.image_indexes.row(1).to_vec(), vec![2, 3]);
    assert_eq!(m.row(2).endpoints, [None, None]);
    assert_eq!(
        m.units.to_vec(),
        vec![
            crate::LengthUnit::Inch.code(),
            crate::LengthUnit::Metre.code(),
            crate::LengthUnit::Metre.code()
        ]
    );
    assert!(m.endpoints_xy[[1, 0, 0]].is_nan());
    assert_eq!(
        m.labels,
        vec!["only".to_string(), String::new(), String::new()]
    );
}

/// An absent endpoint lies in no image, so no image subset drops its row: the
/// present endpoint is remapped and the absent one stays absent. A present
/// endpoint in a dropped image still drops the row.
#[test]
fn a_subset_keeps_an_absent_endpoint_absent() {
    use crate::{DistanceMeasurementEndpoint, DistanceMeasurementRow, DistanceMeasurementsData};
    let mut recon = SfmrReconstruction::demo(10);
    let row = |endpoints, label: &str| DistanceMeasurementRow {
        endpoints,
        distance: None,
        unit: crate::LengthUnit::Metre,
        label: label.into(),
    };
    let at = |image| {
        Some(DistanceMeasurementEndpoint {
            image,
            xy: [5.0, 6.0],
        })
    };
    recon.image_set.measurements = crate::MeasurementsData {
        distance: Some(DistanceMeasurementsData::from_rows(&[
            row([None, at(3)], "half"),
            row([None, None], "bare"),
            row([at(1), None], "in the dropped image"),
        ])),
    };
    let keep: Vec<u32> = (0..recon.image_count() as u32)
        .filter(|&i| i != 1)
        .collect();
    let subset = recon.subset_by_image_indices(&keep, true).unwrap();
    let m = subset.image_set.measurements.distance.as_ref().unwrap();
    assert_eq!(
        m.rows(),
        vec![row([None, at(2)], "half"), row([None, None], "bare")]
    );
}

/// Each of the three edits that build a changed reconstruction from this one
/// returns a value that carries no file's hashes: what it holds is no longer
/// the file the source was read from, which is the rule `content_hash` states.
/// A copy that kept them would be named, by a patch file, a point id or a
/// reader of `base_content_hash`, as the file it no longer is.
#[test]
fn edits_that_change_the_content_drop_the_files_hashes() {
    let mut recon = SfmrReconstruction::demo(12);
    recon.content_hash.content_xxh128 = "ab".repeat(16);
    let n = recon.point_count();
    let images = recon.image_count() as u32;

    let rot = RotQuaternion::from_nalgebra(UnitQuaternion::from_euler_angles(0.1, 0.0, 0.0));
    let moved = recon.apply_se3_transform(&Se3Transform::new(rot, V3::new(1.0, 0.0, 0.0), 2.0));
    assert_eq!(moved.content_hash.content_xxh128, "");

    let kept: Vec<u32> = (1..images).collect();
    let subset = recon.subset_by_image_indices(&kept, true).unwrap();
    assert_eq!(subset.content_hash.content_xxh128, "");

    let mask: Vec<bool> = (0..n).map(|p| p != 0).collect();
    let filtered = recon.filter_points_by_mask(&mask);
    assert_eq!(filtered.content_hash.content_xxh128, "");

    // The source keeps its own.
    assert_eq!(recon.content_hash.content_xxh128, "ab".repeat(16));
}
