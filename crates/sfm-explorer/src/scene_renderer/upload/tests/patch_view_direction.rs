// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What each surfel's instance holds of its point's view-direction term: the
//! coefficients, the term at the reference and the ends of its range, from
//! cameras placed by hand, and all zero where the gain is 1.
//!
//! The instance buffer is not a copy source, so the instances are read from
//! `PatchResources::built_instances`.

use std::sync::Arc;

use nalgebra::{UnitQuaternion, Vector3};
use sfmtool_core::{EditedReconstruction, SfmrReconstruction};

use super::super::super::recon::PatchResources;
use super::super::super::SceneRenderer;
use super::super::Uploaded;
use super::{bundle, device, sync, RECON, SILENT};
use crate::state::edits::colour_model_tests::{
    calibrated_demo, with_direction_terms, with_images_not_calibrated,
};

/// The term given to [`Scene::point`].
const TERM: [f32; 3] = [0.5, -0.25, 1.0];

/// Where the cameras of the point's first four observations stand from it.
/// [`TERM`] from them is `1`, `-1`, `1.1` and `0.4`.
const CAMERAS: [[f64; 3]; 4] = [
    [0.0, 0.0, 2.0],
    [0.0, 0.0, -2.0],
    [3.0, 0.0, 4.0],
    [0.0, 4.0, 3.0],
];

/// The calibrated demo scene with one point whose frame is the world's axes,
/// whose four or more cameras are at [`CAMERAS`] (those after the fourth at
/// the first's place), whose second observation's image is not calibrated,
/// and which alone has a term, [`TERM`]. No observation has a keypoint, so
/// each is read at the patch centre.
struct Scene {
    recon: SfmrReconstruction,
    point: usize,
}

fn scene() -> Scene {
    let demo = calibrated_demo();
    let set = &demo.point_set;
    let point = (0..set.points.len())
        .find(|&p| set.observation_counts[p] >= 4 && set.can_have_view_direction_term(p))
        .expect("a finite point with four views");
    let images: Vec<usize> = set
        .observations_for_point(point)
        .unwrap()
        .iter()
        .map(|observation| observation.image_index as usize)
        .collect();
    let mut recon = with_images_not_calibrated(demo, &images[1..2]);
    let centre = recon.point_set.points[point].position.coords;
    for (k, &image) in images.iter().enumerate() {
        let camera = centre + Vector3::from(*CAMERAS.get(k).unwrap_or(&CAMERAS[0]));
        let image = &mut recon.image_set.images[image];
        image.quaternion_wxyz = UnitQuaternion::identity();
        image.translation_xyz = -camera;
    }
    recon.point_set.keypoints_xy = None;
    let (u, v) = (
        recon.point_set.patch_u_halfvec_xyz.as_mut().unwrap(),
        recon.point_set.patch_v_halfvec_xyz.as_mut().unwrap(),
    );
    u.row_mut(point).assign(&ndarray::arr1(&[0.25, 0.0, 0.0]));
    v.row_mut(point).assign(&ndarray::arr1(&[0.0, 0.25, 0.0]));
    let mut recon = with_direction_terms(&recon, &[(point, TERM)]);
    let points = recon.point_set.points.len();
    recon.point_set.reference_observations = Some(vec![0; points]);
    Scene { recon, point }
}

/// What the instance of the point `point_index` holds, the term with its
/// reference value and the bounds.
fn term_of(patch: &PatchResources, point_index: usize) -> ([f32; 4], [f32; 2]) {
    let slot = patch.slot_of_point[&(point_index as u32)] as usize;
    let instance = patch.built_instances[slot];
    assert_eq!(instance.point_index as usize, point_index);
    (instance.view_direction_term, instance.view_direction_bounds)
}

/// The instance value of `point` in the base's atlas after an upload of
/// `recon` into an empty renderer.
fn uploaded(recon: &SfmrReconstruction, point: usize) -> ([f32; 4], [f32; 2]) {
    let (device, queue) = device();
    let mut renderer = SceneRenderer::new();
    renderer.upload_patches(&device, &queue, RECON, recon, &SILENT);
    term_of(bundle(&renderer).patch.as_ref().expect("an atlas"), point)
}

fn assert_term(got: ([f32; 4], [f32; 2]), reference: f32, bounds: [f32; 2]) {
    let expected = [TERM[0], TERM[1], TERM[2], reference, bounds[0], bounds[1]];
    let ([a, b, c, r], [lo, hi]) = got;
    let near = [a, b, c, r, lo, hi]
        .iter()
        .zip(expected)
        .all(|(got, expected)| (got - expected).abs() < 1e-5);
    assert!(near, "{got:?}, not {expected:?}");
}

/// The instance of a patch with a term holds the coefficients, the term from
/// its reference's direction, and its range over the calibrated views and the
/// reference; every other patch's holds zeros.
#[test]
fn a_patchs_instance_holds_its_points_term_its_reference_value_and_its_range() {
    let Scene { mut recon, point } = scene();
    // The view from behind, which is not calibrated, is outside the range.
    assert_term(uploaded(&recon, point), 1.0, [0.4, 1.1]);

    let (device, queue) = device();
    let mut renderer = SceneRenderer::new();
    renderer.upload_patches(&device, &queue, RECON, &recon, &SILENT);
    let patch = bundle(&renderer).patch.as_ref().unwrap();
    assert!(patch.built_instances.len() > 1);
    for other in &patch.built_instances {
        if other.point_index as usize != point {
            assert_eq!(other.view_direction_term, [0.0; 4]);
            assert_eq!(other.view_direction_bounds, [0.0; 2]);
        }
    }

    // As the reference it is in it, calibrated or not.
    let references = recon.point_set.reference_observations.as_mut().unwrap();
    references[point] = 1;
    assert_term(uploaded(&recon, point), -1.0, [-1.0, 1.1]);
}

/// A patch whose bitmap is not the render of one observation, a point at
/// infinity, one whose term is not fitted, one whose coefficients are not
/// numbers, one whose reference image has no pose and one with no reference
/// column hold zeros, which the shader reads as a gain of 1.
#[test]
fn a_patch_whose_gain_is_one_holds_zeros() {
    let Scene { recon, point } = scene();
    type Change = fn(&mut SfmrReconstruction, usize);
    let changes: [(&str, Change); 7] = [
        ("reference -1", |recon, p| {
            recon.point_set.reference_observations.as_mut().unwrap()[p] = -1;
        }),
        ("reference past the observations", |recon, p| {
            recon.point_set.reference_observations.as_mut().unwrap()[p] = 1000;
        }),
        ("no reference column", |recon, _| {
            recon.point_set.reference_observations = None;
        }),
        ("at infinity", |recon, p| {
            recon.point_set.points[p].w = 0.0;
        }),
        ("not fitted", |recon, p| {
            recon.point_set.view_direction_terms.as_mut().unwrap()[p] = None;
        }),
        ("not a number", |recon, p| {
            recon.point_set.view_direction_terms.as_mut().unwrap()[p] = Some([f32::NAN, 0.0, 1.0]);
        }),
        ("reference with no pose", |recon, p| {
            let image = recon.point_set.observations_for_point(p).unwrap()[0].image_index;
            recon.image_set.images[image as usize].translation_xyz = Vector3::repeat(f64::NAN);
        }),
    ];
    for (what, change) in changes {
        let mut changed = recon.clone();
        change(&mut changed, point);
        assert_eq!(uploaded(&changed, point), ([0.0; 4], [0.0; 2]), "{what}");
    }
}

/// A new base with the same bitmaps and other terms, as a calibration or a
/// drop of the model gives, writes the instances again and keeps the atlas,
/// and a point an edit replaced carries its own term in the additions' atlas.
#[test]
fn the_instances_follow_a_new_base_and_an_edited_point() {
    let (device, queue) = device();
    let Scene { recon, point } = scene();
    let mut renderer = SceneRenderer::new();
    let first = EditedReconstruction::new(Arc::new(recon.clone()));
    sync(&mut renderer, &device, &queue, RECON, &first);
    let of_base =
        |renderer: &SceneRenderer| term_of(bundle(renderer).patch.as_ref().unwrap(), point);
    assert_term(of_base(&renderer), 1.0, [0.4, 1.1]);

    // A move of the point by its own camera's height keeps its term, and the
    // reference still sees it squarely.
    let mut edited = first.clone();
    let mut record = edited.point(point as u32).unwrap().to_record();
    record.point.position.z += 1.0;
    let added = edited.replace_point(point as u32, record).unwrap();
    sync(&mut renderer, &device, &queue, RECON, &edited);
    let additions = bundle(&renderer).additions.as_ref().unwrap();
    let (term, [lo, hi]) = term_of(additions.patch.as_ref().unwrap(), added as usize);
    assert_eq!(term[..3], TERM);
    assert!((term[3] - 1.0).abs() < 1e-5, "{term:?}");
    // From 1 lower the camera at (3, 0, 4) is at (3, 0, 3), and the one at
    // (0, 4, 3) at (0, 4, 2).
    let expected = [(-1.0 + 2.0) / 20f32.sqrt(), 1.5 / 2f32.sqrt()];
    assert!((lo - expected[0]).abs() < 1e-5, "{lo}, not {expected:?}");
    assert!((hi - expected[1]).abs() < 1e-5, "{hi}, not {expected:?}");

    // Half the term, and then none.
    let halved = with_direction_terms(&recon, &[(point, TERM.map(|b| b / 2.0))]);
    let mut none = recon.clone();
    none.point_set.view_direction_terms = None;
    for (recon, expected) in [
        (halved, ([0.25, -0.125, 0.5, 0.5], [0.2, 0.55])),
        (none, ([0.0; 4], [0.0; 2])),
    ] {
        assert_eq!(
            renderer.upload_patches(&device, &queue, RECON, &recon, &SILENT),
            Uploaded::Reused
        );
        let (term, bounds) = of_base(&renderer);
        assert_eq!(term[..3], expected.0[..3]);
        assert!((term[3] - expected.0[3]).abs() < 1e-5, "{term:?}");
        for (got, expected) in bounds.iter().zip(expected.1) {
            assert!((got - expected).abs() < 1e-5, "{bounds:?}");
        }
    }
}
