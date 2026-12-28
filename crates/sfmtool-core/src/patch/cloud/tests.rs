// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::camera::WarpMap;
use crate::camera::{CameraIntrinsics, CameraModel};
use crate::reconstruction::data::patch_affine_shape;
use crate::reconstruction::{ImageSet, Point3D, SfmrImage};
use nalgebra::{Point3, UnitQuaternion, Vector3};
use sfmtool_sfmr_format::DepthStatistics;

fn pinhole(f: f64, cx: f64, cy: f64, w: u32, h: u32) -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: f,
            focal_length_y: f,
            principal_point_x: cx,
            principal_point_y: cy,
        },
        width: w,
        height: h,
        rolling_shutter: None,
    }
}

/// Source→grid Jacobian at the centre pixel of an `r×r` warp, from the
/// 4-neighbours of pixel `(1, 1)`: `[dx_dcol, dy_dcol, dx_drow, dy_drow]`.
fn center_jacobian(wm: &WarpMap) -> [f64; 4] {
    let (xl, yl) = wm.get(0, 1).unwrap();
    let (xr, yr) = wm.get(2, 1).unwrap();
    let (xt, yt) = wm.get(1, 0).unwrap();
    let (xb, yb) = wm.get(1, 2).unwrap();
    [
        (xr - xl) as f64, // dx_dcol
        (yr - yl) as f64, // dy_dcol
        (xb - xt) as f64, // dx_drow
        (yb - yt) as f64, // dy_drow
    ]
}

#[test]
fn from_center_normal_render_is_upright() {
    // Regression (patch orientation): a patch built via `from_center_normal`
    // with the observing camera's up as `up_hint` must render UPRIGHT, not
    // rotated 90°. Canonical camera at origin looking down −Z (identity pose);
    // a patch in front sits at −Z, facing the camera. camera up = +Y, right = +X.
    // Upright means +col → +source_x (right) and +row → +source_y (down), i.e.
    // the Jacobian is a positive diagonal with ~zero off-diagonals.
    let (f, cx, cy) = (500.0, 320.0, 240.0);
    let cam = pinhole(f, cx, cy, 640, 480);
    let pose = RigidTransform::from_wxyz_translation([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let patch = OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, -4.0),
        Vector3::new(0.0, 0.0, 1.0), // outward normal toward the camera (+Z)
        Vector3::new(0.0, 1.0, 0.0), // up_hint = camera up (+Y)
        [0.5, 0.5],
    );
    let wm = WarpMap::from_patch(&patch, &cam, &pose, 3);
    let [dx_dcol, dy_dcol, dx_drow, dy_drow] = center_jacobian(&wm);
    assert!(
        dx_dcol > 0.0 && dy_drow > 0.0 && dx_drow.abs() < 1.0 && dy_dcol.abs() < 1.0,
        "expected upright render; J = [[{dx_dcol:.2}, {dx_drow:.2}], [{dy_dcol:.2}, {dy_drow:.2}]]"
    );
}

#[test]
fn repose_preserves_upright_orientation() {
    // Reposing a patch onto a new (still camera-facing) normal must keep it
    // upright — the in-plane orientation is preserved across the normal change,
    // it does not accumulate a 90° turn per repose. Rebuilds the frame on the
    // new normal from the patch's own `v_axis` with `from_center_normal`.
    let (f, cx, cy) = (500.0, 320.0, 240.0);
    let cam = pinhole(f, cx, cy, 640, 480);
    let pose = RigidTransform::from_wxyz_translation([1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let base = OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, -4.0),
        Vector3::new(0.0, 0.0, 1.0),
        Vector3::new(0.0, 1.0, 0.0),
        [0.5, 0.5],
    );
    // A slightly tilted, still camera-facing normal.
    let tilted = Vector3::new(0.1, -0.05, 1.0).normalize();
    let reposed =
        OrientedPatch::from_center_normal(base.center, tilted, base.v_axis, base.half_extent);
    let wm = WarpMap::from_patch(&reposed, &cam, &pose, 3);
    let [dx_dcol, dy_dcol, dx_drow, dy_drow] = center_jacobian(&wm);
    assert!(
        dx_dcol > 0.0 && dy_drow > 0.0 && dx_drow.abs() < dx_dcol && dy_dcol.abs() < dy_drow,
        "reposed patch must stay upright; J = [[{dx_dcol:.2}, {dx_drow:.2}], [{dy_dcol:.2}, {dy_drow:.2}]]"
    );
}

#[test]
fn to_world_and_normal() {
    let p = OrientedPatch::new(
        Point3::new(1.0, 2.0, 3.0),
        Vector3::x(),
        Vector3::y(),
        [2.0, 4.0],
    );
    assert!((p.to_world(0.0, 0.0) - Point3::new(1.0, 2.0, 3.0)).norm() < 1e-12);
    assert!((p.to_world(1.0, 1.0) - Point3::new(3.0, 6.0, 3.0)).norm() < 1e-12);
    // normal = u_axis × v_axis = x̂ × ŷ = ẑ (right-handed frame).
    assert!((p.normal() - Vector3::z()).norm() < 1e-12);
}

#[test]
fn boundary_walks_the_square_once_and_closes() {
    let p = OrientedPatch::new(
        Point3::new(1.0, 2.0, 3.0),
        Vector3::x(),
        Vector3::y(),
        [2.0, 4.0],
    );
    // One sample per edge is the four corners, in `(s, t)` order.
    let corners = p.boundary(1);
    assert_eq!(corners.len(), 4);
    for (point, (s, t)) in corners
        .iter()
        .zip([(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)])
    {
        assert!((point - p.to_world(s, t)).norm() < 1e-12, "{point:?}");
    }

    // Denser: every sample is on the square's boundary, the corners are still
    // in it, and no sample repeats the one before it.
    let outline = p.boundary(5);
    assert_eq!(outline.len(), 20);
    for point in &outline {
        let d = point - p.center;
        let (s, t) = (d.dot(&p.u_axis) / 2.0, d.dot(&p.v_axis) / 4.0);
        assert!(
            (s.abs() - 1.0).abs() < 1e-12 || (t.abs() - 1.0).abs() < 1e-12,
            "({s}, {t}) is not on the boundary",
        );
        assert!(s.abs() <= 1.0 + 1e-12 && t.abs() <= 1.0 + 1e-12);
    }
    for (a, b) in outline.iter().zip(outline.iter().skip(1)) {
        assert!((a - b).norm() > 1e-9, "a sample repeated");
    }
    for corner in corners {
        assert!(outline.iter().any(|p| (p - corner).norm() < 1e-12));
    }

    // Zero is read as one: the four corners rather than nothing to draw.
    assert_eq!(p.boundary(0).len(), 4);
}

#[test]
fn boundary_of_a_point_at_infinity_is_the_direction_plus_the_in_plane_offsets() {
    let direction = Point3::new(0.0, 0.0, -1.0);
    let p = OrientedPatch::from_infinity_direction(direction, Vector3::y(), [0.1, 0.2]);
    assert_eq!(p.w, 0.0);
    for (point, (s, t)) in
        p.boundary(1)
            .iter()
            .zip([(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)])
    {
        let (xyz, w) = p.corner_homogeneous(s, t);
        assert_eq!(w, 0.0);
        assert!((point.coords - xyz).norm() < 1e-12);
    }
}

#[test]
fn from_center_normal_is_orthonormal_and_preserves_normal() {
    let normal = Vector3::new(0.3, -0.5, 0.8).normalize();
    let p = OrientedPatch::from_center_normal(Point3::origin(), normal, Vector3::y(), [1.0, 1.0]);
    assert!((p.u_axis.norm() - 1.0).abs() < 1e-9);
    assert!((p.v_axis.norm() - 1.0).abs() < 1e-9);
    assert!(p.u_axis.dot(&p.v_axis).abs() < 1e-9);
    assert!((p.normal() - normal).norm() < 1e-9);
}

#[test]
fn from_center_normal_handles_up_hint_parallel_to_normal() {
    let normal = Vector3::z();
    let p = OrientedPatch::from_center_normal(Point3::origin(), normal, Vector3::z(), [1.0, 1.0]);
    assert!(p.u_axis.dot(&p.v_axis).abs() < 1e-9);
    assert!((p.normal() - normal).norm() < 1e-9);
}

#[test]
fn is_front_facing_uses_outward_normal() {
    // Camera at origin looking down world +Z: the canonical (−Z-forward)
    // camera rotated 180° about X.
    let pose = RigidTransform::from_wxyz_translation([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let front = OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, 5.0),
        Vector3::new(0.0, 0.0, -1.0),
        Vector3::y(),
        [1.0, 1.0],
    );
    assert!(front.is_front_facing(&pose));
    let back = OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, 5.0),
        Vector3::z(),
        Vector3::y(),
        [1.0, 1.0],
    );
    assert!(!back.is_front_facing(&pose));
}

#[test]
fn from_patch_projects_fronto_parallel_plane() {
    let (f, cx, cy) = (500.0, 320.0, 240.0);
    let cam = pinhole(f, cx, cy, 640, 480);
    // Camera at origin looking down world +Z (canonical camera rotated 180°
    // about X), so the plane at +z is in front.
    let pose = RigidTransform::from_wxyz_translation([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let (d, h) = (4.0, 0.5);
    let patch = OrientedPatch::new(Point3::new(0.0, 0.0, d), Vector3::x(), Vector3::y(), [h, h]);
    let r = 2u32;
    let wm = WarpMap::from_patch(&patch, &cam, &pose, r);

    let step = 2.0 / r as f64;
    for col in 0..r {
        for row in 0..r {
            let s = (col as f64 + 0.5) * step - 1.0;
            let t = (row as f64 + 0.5) * step - 1.0;
            // Columns run with +u_axis (+x); rows run with −v_axis (−y), since
            // the raster reverses `v` to render un-mirrored.
            let exp_x = f * (s * h) / d + cx;
            let exp_y = f * (-t * h) / d + cy;
            let (gx, gy) = wm.get(col, row).unwrap();
            assert!((gx as f64 - exp_x).abs() < 1e-3, "x {gx} vs {exp_x}");
            assert!((gy as f64 - exp_y).abs() < 1e-3, "y {gy} vs {exp_y}");
        }
    }
}

#[test]
fn from_center_normal_render_is_not_mirrored() {
    // Regression: a fronto-parallel patch built via `from_center_normal` (normal
    // toward the camera) must render un-mirrored — the source→grid map must be a
    // proper (orientation-preserving) map, i.e. its Jacobian determinant is
    // positive. The frame is right-handed (`u = v × n`, outward normal `u × v`),
    // so `WarpMap::from_patch` reverses `v` for the raster row; walking `+v`
    // instead would reflect (negative determinant) and bake mirror-imaged
    // `inspect --strips` tiles and patch bitmaps.
    let (f, cx, cy) = (500.0, 320.0, 240.0);
    let cam = pinhole(f, cx, cy, 640, 480);
    // Camera at origin looking down world +Z (canonical camera rotated 180°
    // about X).
    let pose = RigidTransform::from_wxyz_translation([0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0]);
    let patch = OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, 4.0),
        Vector3::new(0.0, 0.0, -1.0), // outward normal toward the camera
        Vector3::new(0.0, -1.0, 0.0), // world "up on screen"
        [0.5, 0.5],
    );
    // The outward normal is preserved regardless of the in-plane handedness.
    assert!((patch.normal() - Vector3::new(0.0, 0.0, -1.0)).norm() < 1e-9);

    let r = 3u32;
    let wm = WarpMap::from_patch(&patch, &cam, &pose, r);
    // Discrete source→grid Jacobian at the centre pixel from its 4-neighbours.
    let (xl, yl) = wm.get(0, 1).unwrap();
    let (xr, yr) = wm.get(2, 1).unwrap();
    let (xt, yt) = wm.get(1, 0).unwrap();
    let (xb, yb) = wm.get(1, 2).unwrap();
    let dx_dcol = (xr - xl) as f64;
    let dy_dcol = (yr - yl) as f64;
    let dx_drow = (xb - xt) as f64;
    let dy_drow = (yb - yt) as f64;
    let det = dx_dcol * dy_drow - dx_drow * dy_dcol;
    assert!(
        det > 0.0,
        "render must be orientation-preserving (not mirrored); det = {det}",
    );
}

#[test]
fn mean_viewing_normal_points_at_camera_cluster() {
    let center = Point3::origin();
    // Cameras symmetric about the +Z axis -> mean viewing direction is +Z.
    let cams = [
        Point3::new(1.0, 0.0, 2.0),
        Point3::new(-1.0, 0.0, 2.0),
        Point3::new(0.0, 1.0, 2.0),
        Point3::new(0.0, -1.0, 2.0),
    ];
    let n = mean_viewing_normal(&center, &cams);
    assert!((n - Vector3::z()).norm() < 1e-9);
}

#[test]
fn pca_plane_normal_of_coplanar_points() {
    // Points spread in the z = 3 plane -> normal is +/- Z.
    let pts = [
        Point3::new(0.0, 0.0, 3.0),
        Point3::new(1.0, 0.0, 3.0),
        Point3::new(0.0, 1.0, 3.0),
        Point3::new(1.0, 1.0, 3.0),
        Point3::new(-1.0, 0.5, 3.0),
    ];
    let n = pca_plane_normal(&pts);
    assert!(n.z.abs() > 1.0 - 1e-6);
    assert!(n.x.abs() < 1e-6 && n.y.abs() < 1e-6);
}

#[test]
fn reduce_across_views() {
    let base = [2.0, 5.0, 3.0, 9.0];
    assert_eq!(reduce(&mut base.to_vec(), ViewReduce::Min), 2.0);
    assert_eq!(reduce(&mut base.to_vec(), ViewReduce::Max), 9.0);
    assert!((reduce(&mut base.to_vec(), ViewReduce::Mean) - 4.75).abs() < 1e-12);
    // even count -> average of the two middle values ([2,3,5,9] -> (3+5)/2)
    assert_eq!(reduce(&mut base.to_vec(), ViewReduce::Median), 4.0);
    assert_eq!(reduce(&mut [3.0, 1.0, 2.0], ViewReduce::Median), 2.0);
}

#[test]
fn feature_size_without_sift_is_an_error() {
    // The demo reconstruction has no workspace `.sift` files, so no keypoint
    // scale is readable for any point. FeatureSize must error rather than fall
    // back to a substitute size; the other extent policies still succeed.
    let recon = SfmrReconstruction::demo(12);

    let err = PatchCloud::from_reconstruction(
        &recon,
        PatchNormal::MeanViewing,
        PatchExtent::FeatureSize {
            factor: 5.0,
            across: ViewReduce::Median,
        },
        true,
        &Progress::none(),
    )
    .unwrap_err();
    // Every observation fails because its image's `.sift` file was not found;
    // none for an unreadable scale or the coincident-camera reason, since the
    // demo points are not on top of their cameras.
    let message = err.to_string();
    let PatchCloudError::MissingFeatureScale {
        point_index,
        observations,
        missing_sift_file,
        missing_sift_example,
        unreadable_scale,
        coincident_with_camera,
    } = err
    else {
        panic!("{err} is not a missing-scale refusal")
    };
    assert!(observations > 0);
    assert_eq!(missing_sift_file, observations);
    assert_eq!(unreadable_scale, 0);
    assert_eq!(coincident_with_camera, 0);
    // The example is the path tried for the point's first observing image.
    let first_obs = recon.point_set.observation_offsets[point_index as usize];
    let first_image = recon.point_set.tracks[first_obs].image_index as usize;
    let example = missing_sift_example.expect("a missing file names its path");
    assert_eq!(example, recon.sift_path_for_image(first_image).unwrap());
    assert!(!example.exists());
    // The message states the fact with the path, and says nothing about poses.
    assert!(message.contains("not found"), "{message}");
    assert!(
        message.contains(&example.display().to_string()),
        "{message}"
    );
    assert!(message.contains("feature_prefix_dir"), "{message}");
    assert!(!message.contains("collapsed"), "{message}");

    let cloud = PatchCloud::from_reconstruction(
        &recon,
        PatchNormal::MeanViewing,
        PatchExtent::Fixed(0.1),
        true,
        &Progress::none(),
    )
    .expect("Fixed extent needs no sift files");
    assert_eq!(cloud.len(), 12);
}

#[test]
fn from_patch_behind_camera_is_invalid() {
    let cam = pinhole(500.0, 320.0, 240.0, 640, 480);
    // Identity pose: the canonical camera looks down −Z, so a patch at +z is
    // behind it.
    let pose = RigidTransform::identity();
    let patch = OrientedPatch::new(
        Point3::new(0.0, 0.0, 4.0),
        Vector3::x(),
        Vector3::y(),
        [0.5, 0.5],
    );
    let wm = WarpMap::from_patch(&patch, &cam, &pose, 4);
    assert!(!wm.is_valid(0, 0));
}

#[test]
fn from_patch_infinity_ignores_camera_translation() {
    // A point at infinity in the −Z direction (in front of identity-pose
    // canonical cameras); its corners are directions, so its projection is
    // translation-invariant (every viewing ray is parallel to d). Rendering it
    // must rotate the corners without translating.
    let cam = pinhole(500.0, 320.0, 240.0, 640, 480);
    let patch = OrientedPatch::from_infinity_direction(
        Point3::new(0.0, 0.0, -1.0),
        Vector3::new(0.0, 1.0, 0.0),
        [0.02, 0.02],
    );
    assert_eq!(patch.w, 0.0);
    // Outward normal faces back toward the observers: normalize(-d).
    assert!((patch.normal() - Vector3::new(0.0, 0.0, 1.0)).norm() < 1e-9);

    let at_origin = RigidTransform::identity();
    let translated = RigidTransform::from_wxyz_translation([1.0, 0.0, 0.0, 0.0], [12.0, -7.0, 4.0]);
    let a = WarpMap::from_patch(&patch, &cam, &at_origin, 6);
    let b = WarpMap::from_patch(&patch, &cam, &translated, 6);
    for row in 0..6 {
        for col in 0..6 {
            assert_eq!(a.is_valid(col, row), b.is_valid(col, row));
            if a.is_valid(col, row) {
                let (ax, ay) = a.get(col, row).unwrap();
                let (bx, by) = b.get(col, row).unwrap();
                assert!((ax - bx).abs() < 1e-3 && (ay - by).abs() < 1e-3);
            }
        }
    }
    // The patch is in view and lands near the principal point.
    assert!(a.is_valid(3, 3));
    let (px, py) = a.get(3, 3).unwrap();
    assert!((px - 320.0).abs() < 5.0 && (py - 240.0).abs() < 5.0);
}

// ---------------------------------------------------------------------------
// `OrientedPatch::anchored_at_keypoint`
// ---------------------------------------------------------------------------

/// A pose that is neither axis-aligned nor at the origin, so no anchoring test
/// can pass on a symmetry of the canonical frame.
fn tilted_pose() -> RigidTransform {
    let q = UnitQuaternion::from_euler_angles(0.12, -0.2, 0.07);
    RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [0.35, -0.22, 0.4])
}

/// Where a patch's centre lands in a view — the anchor these tests displace
/// from, and what they re-measure after anchoring.
fn project_center(
    patch: &OrientedPatch,
    cam: &CameraIntrinsics,
    pose: &RigidTransform,
) -> [f64; 2] {
    let p = pose.transform_point_homogeneous(patch.center.coords, patch.w);
    let (x, y) = cam
        .ray_to_pixel([p.x, p.y, p.z])
        .expect("the patch centre projects into the view");
    [x, y]
}

/// A finite patch tilted away from fronto-parallel, in front of [`tilted_pose`].
fn oblique_patch() -> OrientedPatch {
    OrientedPatch::from_center_normal(
        Point3::new(0.1, -0.05, -5.0),
        Vector3::new(0.15, 0.2, 1.0),
        Vector3::new(0.0, 1.0, 0.0),
        [0.4, 0.4],
    )
}

#[test]
fn anchoring_at_the_centres_own_projection_is_a_no_op() {
    let cam = pinhole(600.0, 320.0, 240.0, 640, 480);
    let pose = tilted_pose();
    let patch = oblique_patch();
    let keypoint = project_center(&patch, &cam, &pose);

    let anchored = patch
        .anchored_at_keypoint(&cam, &pose, keypoint)
        .expect("the centre's own ray meets the patch");

    assert!(
        (anchored.center - patch.center).norm() < 1e-9,
        "centre moved by {}",
        (anchored.center - patch.center).norm()
    );
    // Only the centre may move: the frame the tile is rendered in is otherwise
    // the stored one.
    assert_eq!(anchored.u_axis, patch.u_axis);
    assert_eq!(anchored.v_axis, patch.v_axis);
    assert_eq!(anchored.half_extent, patch.half_extent);
    assert_eq!(anchored.w, patch.w);
}

#[test]
fn anchoring_a_finite_patch_re_projects_onto_the_keypoint() {
    let cam = pinhole(600.0, 320.0, 240.0, 640, 480);
    let pose = tilted_pose();
    let patch = oblique_patch();
    let projection = project_center(&patch, &cam, &pose);
    let keypoint = [projection[0] + 7.0, projection[1] - 3.0];

    let anchored = patch
        .anchored_at_keypoint(&cam, &pose, keypoint)
        .expect("the displaced ray is followed");

    // The centre moved across the line of sight: the move is perpendicular to
    // the direction from the camera to the centre, so the centre keeps its
    // depth along that line, and it is not in the patch's plane.
    let shift = anchored.center - patch.center;
    let sight = (patch.center - pose.inverse_translation_origin()).normalize();
    assert!(shift.norm() > 1e-6, "the centre did not move: {shift:?}");
    assert!(
        shift.dot(&sight).abs() < 1e-12,
        "the move has {} along the line of sight",
        shift.dot(&sight)
    );
    assert!(
        shift.dot(&patch.normal()).abs() > 1e-6,
        "an oblique patch's slid centre leaves its plane"
    );
    // It is the shortest move onto the ray: no longer than the move along the
    // patch's own plane.
    let along_plane = patch
        .keypoint_plane_offset(&cam, &pose, keypoint)
        .expect("the ray meets the plane in front");
    assert!(shift.norm() <= along_plane.norm() + 1e-12);
    assert_eq!(
        patch.keypoint_slide_offset(&cam, &pose, keypoint),
        Some(shift),
        "anchored_at_keypoint moves the centre by keypoint_slide_offset"
    );

    let re = project_center(&anchored, &cam, &pose);
    assert!(
        (re[0] - keypoint[0]).abs() < 1e-6 && (re[1] - keypoint[1]).abs() < 1e-6,
        "re-projected to {re:?}, expected {keypoint:?}"
    );
    assert_eq!(anchored.u_axis, patch.u_axis);
    assert_eq!(anchored.v_axis, patch.v_axis);
    assert_eq!(anchored.half_extent, patch.half_extent);
}

/// The slide is stated against the line of sight and not against the patch's
/// plane, so turning the patch about its centre does not move the centre a
/// keypoint slides it to.
#[test]
fn the_slid_centre_does_not_depend_on_the_normal() {
    let cam = pinhole(600.0, 320.0, 240.0, 640, 480);
    let pose = tilted_pose();
    let patch = oblique_patch();
    let turned = OrientedPatch::from_center_normal(
        patch.center,
        Vector3::new(-0.6, 0.1, 1.0),
        Vector3::new(0.0, 1.0, 0.0),
        patch.half_extent,
    );
    let projection = project_center(&patch, &cam, &pose);
    let keypoint = [projection[0] - 11.0, projection[1] + 4.0];
    let a = patch.anchored_at_keypoint(&cam, &pose, keypoint).unwrap();
    let b = turned.anchored_at_keypoint(&cam, &pose, keypoint).unwrap();
    assert!((a.center - b.center).norm() < 1e-12);
    assert_eq!(b.u_axis, turned.u_axis);
}

#[test]
fn anchoring_a_direction_patch_re_projects_and_stays_a_unit_direction() {
    let cam = pinhole(600.0, 320.0, 240.0, 640, 480);
    let pose = tilted_pose();
    let patch = OrientedPatch::from_infinity_direction(
        Point3::new(0.0, 0.0, -1.0),
        Vector3::new(0.0, 1.0, 0.0),
        [0.02, 0.02],
    );
    let projection = project_center(&patch, &cam, &pose);
    let keypoint = [projection[0] + 7.0, projection[1] - 3.0];

    let anchored = patch
        .anchored_at_keypoint(&cam, &pose, keypoint)
        .expect("the displaced ray still points along the patch direction");

    assert_eq!(anchored.w, 0.0);
    // The centre of a direction patch *is* the bearing, and rendering reads it
    // as a unit one — the tangent-sphere shift must not rescale it.
    assert!(
        (anchored.center.coords.norm() - 1.0).abs() < 1e-12,
        "direction norm is {}",
        anchored.center.coords.norm()
    );
    assert!((anchored.center - patch.center).norm() > 1e-6);

    let re = project_center(&anchored, &cam, &pose);
    assert!(
        (re[0] - keypoint[0]).abs() < 1e-6 && (re[1] - keypoint[1]).abs() < 1e-6,
        "re-projected to {re:?}, expected {keypoint:?}"
    );
}

#[test]
fn a_ray_pointing_away_from_a_direction_patch_refuses_to_anchor() {
    let cam = pinhole(600.0, 320.0, 240.0, 640, 480);
    // `d = +Z` sits behind an identity-pose canonical camera (which looks down
    // −Z), so every pixel's ray points away from it: there is no tangent-sphere
    // offset that would put this patch under the keypoint.
    let pose = RigidTransform::identity();
    let patch = OrientedPatch::from_infinity_direction(
        Point3::new(0.0, 0.0, 1.0),
        Vector3::new(0.0, 1.0, 0.0),
        [0.02, 0.02],
    );

    assert!(patch
        .anchored_at_keypoint(&cam, &pose, [320.0, 240.0])
        .is_none());
    assert!(patch
        .anchored_at_keypoint(&cam, &pose, [10.0, 470.0])
        .is_none());
}

/// A stored tangent frame is not always exactly perpendicular to its bearing:
/// a bundle adjustment that moved the direction leaves the half-vectors where
/// they were. The anchoring must still put the centre on the keypoint, since
/// the offsets are a few thousandths and a perpendicular assumption is wrong by
/// that much.
#[test]
fn anchoring_a_direction_patch_whose_axes_lean_off_its_bearing_lands_on_the_keypoint() {
    let cam = pinhole(2800.0, 2040.0, 1536.0, 4080, 3072);
    let pose = tilted_pose();
    let mut patch = OrientedPatch::from_infinity_direction(
        Point3::new(0.2, -0.1, -1.0),
        Vector3::new(0.0, 1.0, 0.0),
        [0.0055, 0.0055],
    );
    // Lean both axes a fraction of a degree toward the bearing, as the file
    // that showed this held them.
    let d = patch.center.coords;
    patch.u_axis = (patch.u_axis - d * 0.0017).normalize();
    patch.v_axis = (patch.v_axis - d * 0.0043).normalize();
    let keypoint = {
        let [x, y] = project_center(&patch, &cam, &pose);
        [x + 7.3, y - 1.0]
    };

    let anchored = patch
        .anchored_at_keypoint(&cam, &pose, keypoint)
        .expect("the keypoint's ray meets the tangent plane");
    let landed = project_center(&anchored, &cam, &pose);
    assert!(
        (landed[0] - keypoint[0]).abs() < 1e-6 && (landed[1] - keypoint[1]).abs() < 1e-6,
        "anchored centre projects to {landed:?}, keypoint {keypoint:?}"
    );
    assert_eq!(anchored.w, 0.0);
    assert!((anchored.center.coords.norm() - 1.0).abs() < 1e-12);
}

/// A steep patch seen by a perspective camera, and a keypoint whose ray meets
/// the patch's plane behind that camera: the keypoint is 150 px to one side of
/// the centre's projection, where the plane, nearly edge on, crosses behind the
/// camera centre. Returns the camera, the pose, the patch and that keypoint.
fn a_perspective_keypoint_behind_the_camera(
) -> (CameraIntrinsics, RigidTransform, OrientedPatch, [f64; 2]) {
    let cam = pinhole(600.0, 320.0, 240.0, 640, 480);
    let pose = RigidTransform::identity();
    let patch = OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, -5.0),
        Vector3::new(1.0, 0.0, 0.1),
        Vector3::new(0.0, 1.0, 0.0),
        [0.4, 0.4],
    );
    assert!(patch.is_front_facing(&pose));
    let [cx, cy] = project_center(&patch, &cam, &pose);
    let eye = pose.inverse_translation_origin();
    let n = patch.normal();
    let keypoint = [[cx + 150.0, cy], [cx - 150.0, cy]]
        .into_iter()
        .find(|kp| {
            let r = cam.pixel_to_ray(kp[0], kp[1]).unwrap();
            let dir = pose.to_rotation_matrix().transpose() * Vector3::new(r[0], r[1], r[2]);
            (patch.center - eye).dot(&n) / dir.dot(&n) < 0.0
        })
        .expect("one side's ray meets the plane behind the camera");
    (cam, pose, patch, keypoint)
}

/// A keypoint whose ray meets the patch's plane behind a perspective camera is
/// still slid: the slide follows the ray to the plane through the centre that
/// faces the camera, which a ray in front of the camera always meets, at the
/// centre's own depth along the line of sight. Reading a pixel against the
/// patch's plane (`keypoint_plane_offset`, how a pointer is read) still refuses
/// it.
#[test]
fn a_perspective_keypoint_whose_ray_meets_the_plane_behind_the_camera_is_slid() {
    let (cam, pose, patch, keypoint) = a_perspective_keypoint_behind_the_camera();

    assert!(patch.keypoint_plane_offset(&cam, &pose, keypoint).is_none());
    let seen = patch.seen_at_keypoint(&cam, &pose, Some(keypoint));
    assert_eq!(
        Some(&seen),
        patch.anchored_at_keypoint(&cam, &pose, keypoint).as_ref(),
        "the view sees the slid patch"
    );
    let eye = pose.inverse_translation_origin();
    let sight = (patch.center - eye).normalize();
    assert!(((seen.center - eye).dot(&sight) - (patch.center - eye).norm()).abs() < 1e-9);
    let re = project_center(&seen, &cam, &pose);
    assert!((re[0] - keypoint[0]).abs() < 1e-6 && (re[1] - keypoint[1]).abs() < 1e-6);

    // A real tile: every texel of the warp lands on the photograph's plane in
    // front of the camera.
    let map = WarpMap::from_patch(&seen, &cam, &pose, 16);
    for row in 0..map.height() {
        for col in 0..map.width() {
            assert!(map.is_valid(col, row), "texel ({col}, {row}) is blank");
        }
    }
    // A real outline: all four corners project.
    for (s, t) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] {
        let (corner, w) = seen.corner_homogeneous(s, t);
        assert!(
            cam.project_homogeneous(&pose, corner, w).is_some(),
            "corner ({s}, {t}) does not project"
        );
    }
}

/// A slide carried with a moved patch is the one the moved patch shows: the
/// moved patch slid onto the carried centre's projection is centred on it, to
/// the arithmetic's last bits, where the slid centre moved by the displacement
/// would be off it by the change of the line of sight.
#[test]
fn a_carried_slide_is_the_slide_the_moved_patch_shows() {
    let cam = pinhole(600.0, 320.0, 240.0, 640, 480);
    let pose = tilted_pose();
    let patch = oblique_patch();
    let projection = project_center(&patch, &cam, &pose);
    let keypoint = [projection[0] + 40.0, projection[1] - 25.0];
    let displacement = patch.u_axis * 0.8 - patch.v_axis * 0.5;
    let carried = patch
        .carried_slide_center(&cam, &pose, keypoint, displacement)
        .expect("the slide follows the keypoint");
    let mut moved = patch.clone();
    moved.center = patch.center + displacement;
    let landed = {
        let p = pose.transform_point(&carried);
        let (x, y) = cam.ray_to_pixel([p.x, p.y, p.z]).expect("in front");
        [x, y]
    };
    let again = moved
        .anchored_at_keypoint(&cam, &pose, landed)
        .expect("the moved patch is slid onto it");
    assert!(
        (again.center - carried).norm() < 1e-9,
        "{:?} vs {carried:?}",
        again.center
    );
    let naive = patch
        .anchored_at_keypoint(&cam, &pose, keypoint)
        .unwrap()
        .center
        + displacement;
    assert!(
        (naive - carried).norm() > 1e-6,
        "the naive carry differs here"
    );
}

/// Under a fisheye a keypoint's ray can point more than a right angle from the
/// line of sight to the centre. It never meets the plane facing the camera in
/// front of it, so the slide refuses it and the view sees the patch as it
/// stands.
#[test]
fn a_fisheye_keypoint_past_a_right_angle_from_the_line_of_sight_is_not_slid() {
    let cam = CameraIntrinsics {
        model: CameraModel::SimpleFisheye {
            focal_length: 100.0,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    };
    let pose = RigidTransform::identity();
    let patch = OrientedPatch::from_center_normal(
        Point3::new(0.0, 0.0, -5.0),
        Vector3::new(0.0, 0.0, 1.0),
        Vector3::new(0.0, 1.0, 0.0),
        [0.4, 0.4],
    );
    // 100 degrees off the axis, which is the line of sight here.
    let past = [240.0 + 100.0 * 100f64.to_radians(), 240.0];
    // 80 degrees off it, which the slide follows.
    let short = [240.0 + 100.0 * 80f64.to_radians(), 240.0];

    assert!(patch.keypoint_slide_offset(&cam, &pose, past).is_none());
    assert!(patch.anchored_at_keypoint(&cam, &pose, past).is_none());
    assert_eq!(patch.seen_at_keypoint(&cam, &pose, Some(past)), patch);
    let slid = patch
        .anchored_at_keypoint(&cam, &pose, short)
        .expect("a ray short of a right angle is followed");
    assert!(
        (slid.center.z + 5.0).abs() < 1e-9,
        "the slid centre keeps its depth"
    );
}

// ---------------------------------------------------------------------------
// `PatchCloud::from_tracks` (the array-fed counterpart of `from_reconstruction`)
// ---------------------------------------------------------------------------

/// The per-image `cam_from_world` quaternions / translations / cameras of a
/// reconstruction, in the layout `from_tracks` consumes.
fn scene_arrays(
    recon: &SfmrReconstruction,
) -> (
    Vec<UnitQuaternion<f64>>,
    Vec<Vector3<f64>>,
    Vec<CameraIntrinsics>,
) {
    let quats = recon
        .image_set
        .images
        .iter()
        .map(|im| im.quaternion_wxyz)
        .collect();
    let trans = recon
        .image_set
        .images
        .iter()
        .map(|im| im.translation_xyz)
        .collect();
    let cams = recon
        .image_set
        .images
        .iter()
        .map(|im| recon.image_set.cameras[im.camera_index as usize].clone())
        .collect();
    (quats, trans, cams)
}

/// Assert two clouds are patch-for-patch identical (point ids + frames + weight).
fn assert_clouds_equal(a: &PatchCloud, b: &PatchCloud) {
    assert_eq!(a.len(), b.len(), "patch counts differ");
    assert_eq!(a.point_indexes, b.point_indexes, "point_indexes differ");
    for i in 0..a.len() {
        let (pa, pb) = (a.patch(i), b.patch(i));
        assert!((pa.center - pb.center).norm() < 1e-12, "center {i}");
        assert!((pa.u_axis - pb.u_axis).norm() < 1e-12, "u_axis {i}");
        assert!((pa.v_axis - pb.v_axis).norm() < 1e-12, "v_axis {i}");
        assert!(
            (pa.half_extent[0] - pb.half_extent[0]).abs() < 1e-12,
            "half_u {i}"
        );
        assert!(
            (pa.half_extent[1] - pb.half_extent[1]).abs() < 1e-12,
            "half_v {i}"
        );
        assert_eq!(pa.w, pb.w, "w {i}");
    }
}

/// Write a `.sift` file per image of the demo recon under a fresh workspace, with
/// each feature's affine column-0 norm set to a distinct `σ(image, feature)`, and
/// point the recon's workspace/prefix at it. Returns the per-observation scale
/// vector (parallel to `recon.tracks`) that `from_reconstruction` will read back,
/// ready to hand to `from_tracks`, and the workspace's temporary directory,
/// which the caller keeps alive while it reads the `.sift` files.
fn write_demo_sift(recon: &mut SfmrReconstruction) -> (Vec<f64>, tempfile::TempDir) {
    use ndarray::{Array2, Array3};

    // Distinct, positive per-observation scale.
    let sigma = |img: usize, feat: usize| 2.0 + 0.37 * img as f64 + 0.11 * feat as f64;

    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    let features_dir = dir.join("features");
    std::fs::create_dir_all(&features_dir).unwrap();
    recon.workspace_dir = dir.clone();
    recon.metadata.workspace.contents.feature_prefix_dir = "features".into();

    for img in 0..recon.image_set.images.len() {
        let count = recon.point_set.max_track_feature_index[img] as usize + 1;
        let mut affine = Array3::<f32>::zeros((count, 2, 2));
        for f in 0..count {
            let s = sigma(img, f) as f32;
            affine[[f, 0, 0]] = s; // column-0 norm = s (a10 = 0)
            affine[[f, 1, 1]] = s;
        }
        let data = sfmtool_sift_format::SiftData {
            feature_tool_metadata: sfmtool_sift_format::FeatureToolMetadata {
                feature_tool: "test".into(),
                feature_type: "sift".into(),
                feature_options: serde_json::json!({"image_to_gray": {"formula": "G"}}),
            },
            metadata: sfmtool_sift_format::SiftMetadata {
                version: sfmtool_sift_format::SIFT_FORMAT_VERSION,
                image_name: recon.image_set.images[img].name.clone(),
                image_file_xxh128: "0".repeat(32),
                image_file_size: 1,
                image_width: recon.image_set.cameras[0].width,
                image_height: recon.image_set.cameras[0].height,
                feature_count: count as u32,
                sharpness: 0.0,
                gradient_structure_tensor_xx_yy_xy: [0.0; 3],
            },
            content_hash: sfmtool_sift_format::SiftContentHash::default(),
            positions_xy: Array2::<f32>::zeros((count, 2)),
            affine_shapes: affine,
            descriptors: Array2::<u8>::zeros((count, 128)),
            thumbnail_y_x_rgb: Array3::<u8>::zeros((128, 128, 3)),
        };
        sfmtool_sift_format::write_sift(
            &recon.sift_path_for_image(img).unwrap(),
            &data,
            3,
            &crate::progress::Progress::none(),
        )
        .unwrap();
    }
    recon.record_sift_content_hashes();

    // Per-observation scale in track order, matching what `from_reconstruction`
    // resolves through feature_index → image `.sift`.
    // The scale is stored (and read back) as f32, so round-trip through f32 to
    // match exactly what `read_image_scales` recovers (`a00 as f64`).
    let feats = recon.feature_indexes().unwrap().to_vec();
    let scales = recon
        .point_set
        .tracks
        .iter()
        .enumerate()
        .map(|(j, o)| sigma(o.image_index as usize, feats[j] as usize) as f32 as f64)
        .collect();
    (scales, tmp)
}

#[test]
fn from_tracks_reproduces_from_reconstruction_feature_size() {
    // The headline equivalence: `from_tracks` fed the same scales the `.sift`
    // files carry reproduces `from_reconstruction` patch-for-patch under the
    // scale-reading FeatureSize policy.
    let mut recon = SfmrReconstruction::demo(12);
    let (obs_scales, _workspace) = write_demo_sift(&mut recon);

    let extent = PatchExtent::FeatureSize {
        factor: 5.0,
        across: ViewReduce::Median,
    };
    let from_recon = PatchCloud::from_reconstruction(
        &recon,
        PatchNormal::MeanViewing,
        extent,
        false,
        &Progress::none(),
    )
    .unwrap();

    let positions: Vec<Point3<f64>> = recon.point_set.points.iter().map(|p| p.position).collect();
    let weights: Vec<f64> = recon.point_set.points.iter().map(|p| p.w).collect();
    let obs_images: Vec<u32> = recon
        .point_set
        .tracks
        .iter()
        .map(|o| o.image_index)
        .collect();
    let (quats, trans, cams) = scene_arrays(&recon);
    let from_arrays = PatchCloud::from_tracks(
        &positions,
        &weights,
        None,
        &recon.point_set.observation_offsets,
        &obs_images,
        Some(&obs_scales),
        &quats,
        &trans,
        &cams,
        PatchNormal::MeanViewing,
        extent,
        false,
        &Progress::none(),
    )
    .unwrap();

    assert_clouds_equal(&from_recon, &from_arrays);
    // FeatureSize actually sized the patches (non-trivial equivalence).
    assert!(from_arrays.len() == 12 && from_arrays.patch(0).half_extent[0] > 0.0);
}

#[test]
fn from_tracks_matches_reconstruction_pixel_radius_and_stored_normal() {
    // The non-`.sift` policies match too: PixelRadius extent + Stored normals
    // (fed as an array) reproduce `from_reconstruction` on the same geometry.
    let recon = SfmrReconstruction::demo(9);
    let extent = PatchExtent::PixelRadius {
        radius_px: 4.0,
        across: ViewReduce::Min,
    };
    let from_recon = PatchCloud::from_reconstruction(
        &recon,
        PatchNormal::Stored,
        extent,
        false,
        &Progress::none(),
    )
    .unwrap();

    let positions: Vec<Point3<f64>> = recon.point_set.points.iter().map(|p| p.position).collect();
    let weights: Vec<f64> = recon.point_set.points.iter().map(|p| p.w).collect();
    let stored: Vec<Vector3<f64>> = recon
        .point_set
        .points
        .iter()
        .map(|p| Vector3::new(p.normal.x as f64, p.normal.y as f64, p.normal.z as f64))
        .collect();
    let obs_images: Vec<u32> = recon
        .point_set
        .tracks
        .iter()
        .map(|o| o.image_index)
        .collect();
    let (quats, trans, cams) = scene_arrays(&recon);
    let from_arrays = PatchCloud::from_tracks(
        &positions,
        &weights,
        Some(&stored),
        &recon.point_set.observation_offsets,
        &obs_images,
        None,
        &quats,
        &trans,
        &cams,
        PatchNormal::Stored,
        extent,
        false,
        &Progress::none(),
    )
    .unwrap();
    assert_clouds_equal(&from_recon, &from_arrays);
}

#[test]
fn feature_size_with_unreadable_sift_is_not_a_missing_file() {
    // Each image's `.sift` file exists at its resolved path but is not a valid
    // `.sift` archive. The refusal counts every observation as an unreadable
    // scale and none as a missing file.
    let mut recon = SfmrReconstruction::demo(12);
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path().to_path_buf();
    std::fs::create_dir_all(dir.join("features")).unwrap();
    recon.workspace_dir = dir.clone();
    recon.metadata.workspace.contents.feature_prefix_dir = "features".into();
    for img in 0..recon.image_set.images.len() {
        let path = recon.sift_path_for_image(img).unwrap();
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, b"not a sift file").unwrap();
    }

    let err = PatchCloud::from_reconstruction(
        &recon,
        PatchNormal::MeanViewing,
        PatchExtent::FeatureSize {
            factor: 5.0,
            across: ViewReduce::Median,
        },
        true,
        &Progress::none(),
    )
    .unwrap_err();
    let message = err.to_string();
    let PatchCloudError::MissingFeatureScale {
        observations,
        missing_sift_file,
        missing_sift_example,
        unreadable_scale,
        coincident_with_camera,
        ..
    } = err
    else {
        panic!("{err} is not a missing-scale refusal")
    };
    assert!(observations > 0);
    assert_eq!(missing_sift_file, 0);
    assert!(missing_sift_example.is_none());
    assert_eq!(unreadable_scale, observations);
    assert_eq!(coincident_with_camera, 0);
    assert!(!message.contains("not found"), "{message}");
}

#[test]
fn from_tracks_nan_scale_counts_as_unreadable() {
    // Two points, each with one observation. A NaN scale entry is treated exactly
    // like an unreadable `.sift` scale, so FeatureSize errors with the same
    // MissingFeatureScale taxonomy (all observations unreadable, none coincident).
    let positions = vec![Point3::new(0.0, 0.0, 3.0), Point3::new(1.0, 0.0, 3.0)];
    let weights = vec![1.0, 1.0];
    let obs_offsets = vec![0usize, 1, 2];
    let obs_images = vec![0u32, 0];
    let obs_scales = vec![f64::NAN, f64::NAN];
    let quats = vec![UnitQuaternion::identity()];
    // Camera at origin looking down −Z; points at +z=3 are a distance 3 away.
    let trans = vec![Vector3::zeros()];
    let cams = vec![pinhole(500.0, 320.0, 240.0, 640, 480)];

    let err = PatchCloud::from_tracks(
        &positions,
        &weights,
        None,
        &obs_offsets,
        &obs_images,
        Some(&obs_scales),
        &quats,
        &trans,
        &cams,
        PatchNormal::MeanViewing,
        PatchExtent::FeatureSize {
            factor: 5.0,
            across: ViewReduce::Median,
        },
        false,
        &Progress::none(),
    )
    .unwrap_err();
    let message = err.to_string();
    let PatchCloudError::MissingFeatureScale {
        point_index,
        observations,
        missing_sift_file,
        missing_sift_example,
        unreadable_scale,
        coincident_with_camera,
    } = err
    else {
        panic!("{err} is not a missing-scale refusal")
    };
    assert_eq!(point_index, 0);
    assert_eq!(observations, 1);
    assert_eq!(missing_sift_file, 0);
    assert!(missing_sift_example.is_none());
    assert_eq!(unreadable_scale, 1);
    assert_eq!(coincident_with_camera, 0);
    assert!(message.contains("could not be read"), "{message}");
    assert!(!message.contains("not found"), "{message}");
    assert!(!message.contains("collapsed"), "{message}");

    // A readable (finite) scale for the same geometry sizes the patch fine.
    let ok = PatchCloud::from_tracks(
        &positions,
        &weights,
        None,
        &obs_offsets,
        &obs_images,
        Some(&[3.0, 3.0]),
        &quats,
        &trans,
        &cams,
        PatchNormal::MeanViewing,
        PatchExtent::FeatureSize {
            factor: 5.0,
            across: ViewReduce::Median,
        },
        false,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(ok.len(), 2);
    // half = factor * σ * d / f = 5 * 3 * 3 / 500.
    assert!((ok.patch(0).half_extent[0] - 5.0 * 3.0 * 3.0 / 500.0).abs() < 1e-9);
}

/// The default sizing is the embedded-patch size every conversion uses: a
/// half-extent of 7.5 feature sizes, a full edge of 15.
#[test]
fn default_extent_is_a_full_edge_of_fifteen_feature_sizes() {
    let positions = vec![Point3::new(0.0, 0.0, 3.0)];
    let quats = vec![UnitQuaternion::identity()];
    // Camera at origin looking down −Z; the point is a distance 3 away.
    let trans = vec![Vector3::zeros()];
    let cams = vec![pinhole(500.0, 320.0, 240.0, 640, 480)];
    let cloud = PatchCloud::from_tracks(
        &positions,
        &[1.0],
        None,
        &[0usize, 1],
        &[0u32],
        Some(&[3.0]),
        &quats,
        &trans,
        &cams,
        PatchNormal::MeanViewing,
        PatchExtent::default(),
        false,
        &Progress::none(),
    )
    .unwrap();
    // half = factor * σ * d / f = 7.5 * 3 * 3 / 500.
    let half = cloud.patch(0).half_extent;
    assert!((half[0] - 7.5 * 3.0 * 3.0 / 500.0).abs() < 1e-9, "{half:?}");
    assert!((half[1] - 7.5 * 3.0 * 3.0 / 500.0).abs() < 1e-9, "{half:?}");
}

#[test]
fn from_tracks_builds_infinity_tangent_frames() {
    // A finite point and a point at infinity (w = 0). Under
    // exclude_points_at_infinity = false the infinity row gets a tangent-sphere
    // frame (w = 0, normal = normalize(-d)); the finite one stays w = 1. Fixed
    // extent needs no scales.
    let positions = vec![
        Point3::new(0.0, 0.0, -3.0), // finite, in front of the camera
        Point3::new(0.0, 0.0, -1.0), // direction (at infinity)
    ];
    let weights = vec![1.0, 0.0];
    let obs_offsets = vec![0usize, 1, 2];
    let obs_images = vec![0u32, 0];
    let quats = vec![UnitQuaternion::identity()];
    let trans = vec![Vector3::zeros()];
    let cams = vec![pinhole(500.0, 320.0, 240.0, 640, 480)];

    let cloud = PatchCloud::from_tracks(
        &positions,
        &weights,
        None,
        &obs_offsets,
        &obs_images,
        None,
        &quats,
        &trans,
        &cams,
        PatchNormal::MeanViewing,
        PatchExtent::Fixed(0.1),
        false,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(cloud.len(), 2);
    // Finite patch first (point 0), then the infinity patch (point 1).
    assert_eq!(cloud.point_indexes, vec![0, 1]);
    assert_eq!(cloud.patch(0).w, 1.0);
    assert_eq!(cloud.patch(1).w, 0.0);
    // Infinity normal faces back toward the observers: normalize(-d) with d = -Z.
    assert!((cloud.patch(1).normal() - Vector3::new(0.0, 0.0, 1.0)).norm() < 1e-9);

    // exclude_points_at_infinity = true drops the infinity row.
    let finite_only = PatchCloud::from_tracks(
        &positions,
        &weights,
        None,
        &obs_offsets,
        &obs_images,
        None,
        &quats,
        &trans,
        &cams,
        PatchNormal::MeanViewing,
        PatchExtent::Fixed(0.1),
        true,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(finite_only.len(), 1);
    assert_eq!(finite_only.point_indexes, vec![0]);
}

/// Each array that disagrees with the others is refused with the error that
/// names it, rather than indexed past its end.
#[test]
fn from_tracks_refuses_arrays_that_disagree() {
    let positions = vec![Point3::new(0.0, 0.0, -3.0), Point3::new(0.5, 0.0, -3.0)];
    let weights = vec![1.0, 1.0];
    let normals = vec![Vector3::z(); 2];
    let obs_offsets = vec![0usize, 1, 2];
    let obs_images = vec![0u32, 0];
    let scales = vec![2.0; 2];
    let quats = vec![UnitQuaternion::identity()];
    let trans = vec![Vector3::zeros()];
    let cams = vec![pinhole(500.0, 320.0, 240.0, 640, 480)];
    struct Input<'a> {
        weights: &'a [f64],
        normals: &'a [Vector3<f64>],
        obs_offsets: &'a [usize],
        obs_images: &'a [u32],
        scales: &'a [f64],
        trans: &'a [Vector3<f64>],
        cams: &'a [CameraIntrinsics],
    }
    let valid = Input {
        weights: &weights,
        normals: &normals,
        obs_offsets: &obs_offsets,
        obs_images: &obs_images,
        scales: &scales,
        trans: &trans,
        cams: &cams,
    };
    let build = |input: Input<'_>| {
        PatchCloud::from_tracks(
            &positions,
            input.weights,
            Some(input.normals),
            input.obs_offsets,
            input.obs_images,
            Some(input.scales),
            &quats,
            input.trans,
            input.cams,
            PatchNormal::Stored,
            PatchExtent::FeatureSize {
                factor: 1.0,
                across: ViewReduce::Median,
            },
            false,
            &Progress::none(),
        )
    };
    let length = |input: Input<'_>| match build(input) {
        Err(PatchCloudError::InputLength {
            what,
            expected,
            got,
        }) => (what, expected, got),
        other => panic!("expected an InputLength error, got {other:?}"),
    };
    let offsets = |input: Input<'_>| match build(input) {
        Err(PatchCloudError::ObservationOffsets { point_index, .. }) => point_index,
        other => panic!("expected an ObservationOffsets error, got {other:?}"),
    };

    assert_eq!(
        build(Input { ..valid })
            .expect("the valid arrays build")
            .len(),
        2
    );
    let one_weight = [1.0];
    assert_eq!(
        length(Input {
            weights: &one_weight,
            ..valid
        }),
        ("per-point weights", 2, 1)
    );
    let three_normals = [Vector3::z(); 3];
    assert_eq!(
        length(Input {
            normals: &three_normals,
            ..valid
        }),
        ("per-point stored normals", 2, 3)
    );
    let short_offsets = [0usize, 2];
    assert_eq!(
        length(Input {
            obs_offsets: &short_offsets,
            ..valid
        }),
        ("observation offsets", 3, 2)
    );
    let one_scale = [2.0];
    assert_eq!(
        length(Input {
            scales: &one_scale,
            ..valid
        }),
        ("per-observation keypoint scales", 2, 1)
    );
    let two_trans = [Vector3::zeros(); 2];
    assert_eq!(
        length(Input {
            trans: &two_trans,
            ..valid
        }),
        ("per-image camera translations", 1, 2)
    );
    let no_cams: [CameraIntrinsics; 0] = [];
    assert_eq!(
        length(Input {
            cams: &no_cams,
            ..valid
        }),
        ("per-image cameras", 1, 0)
    );
    let late_start = [1usize, 1, 2];
    assert_eq!(
        offsets(Input {
            obs_offsets: &late_start,
            ..valid
        }),
        0
    );
    let falling = [0usize, 2, 1];
    assert_eq!(
        offsets(Input {
            obs_offsets: &falling,
            ..valid
        }),
        1
    );
    let short_end = [0usize, 1, 1];
    assert_eq!(
        offsets(Input {
            obs_offsets: &short_end,
            ..valid
        }),
        1
    );
    let past_the_views = [0u32, 1];
    match build(Input {
        obs_images: &past_the_views,
        ..valid
    }) {
        Err(PatchCloudError::ImageIndexOutOfRange {
            observation,
            image_index,
            images,
        }) => assert_eq!((observation, image_index, images), (1, 1, 1)),
        other => panic!("expected an ImageIndexOutOfRange error, got {other:?}"),
    }
}

#[test]
fn from_tracks_pixel_radius_reads_the_view_camera_model() {
    // `PixelRadius` sizes a finite patch so it subtends `radius_px` at the
    // viewing camera, through that camera's own pixel scale `σ_min`. For a
    // pinhole that is `f/|z|`; for an equidistant fisheye it is `f/R`, which is
    // what carries a point past 90° off axis — `|z|` collapses to zero at 90°
    // and inverts beyond. `from_tracks` takes whole cameras, so the model comes
    // with them.
    let theta: f64 = 100f64.to_radians();
    let range = 4.0;
    let positions = vec![Point3::new(
        range * theta.sin(),
        0.0,
        -range * theta.cos(), // canonical z > 0: past the 90 deg horizon
    )];
    let weights = vec![1.0];
    let obs_offsets = vec![0usize, 1];
    let obs_images = vec![0u32];
    let quats = vec![UnitQuaternion::identity()];
    let trans = vec![Vector3::zeros()];
    let extent = PatchExtent::PixelRadius {
        radius_px: 6.0,
        across: ViewReduce::Min,
    };
    let build = |cam: CameraIntrinsics| {
        PatchCloud::from_tracks(
            &positions,
            &weights,
            None,
            &obs_offsets,
            &obs_images,
            None,
            &quats,
            &trans,
            &[cam],
            PatchNormal::MeanViewing,
            extent,
            false,
            &Progress::none(),
        )
        .unwrap()
    };

    // Equidistant fisheye: half-extent = radius_px * range / f, exactly.
    let fisheye = CameraIntrinsics {
        model: CameraModel::SimpleFisheye {
            focal_length: 138.0,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    };
    let ray = build(fisheye);
    assert!(
        (ray.patch(0).half_extent[0] - 6.0 * range / 138.0).abs() < 1e-12,
        "ray-path extent {}",
        ray.patch(0).half_extent[0]
    );

    // The same geometry read as a pinhole: `|z|` instead of the range, i.e. the
    // range times |cos theta| — 17% of the fisheye size here, zero at 90 deg.
    let persp = build(pinhole(138.0, 240.0, 240.0, 480, 480));
    let expect_persp = 6.0 * range * theta.cos().abs() / 138.0;
    assert!(
        (persp.patch(0).half_extent[0] - expect_persp).abs() < 1e-12,
        "perspective extent {}",
        persp.patch(0).half_extent[0]
    );
    assert!(ray.patch(0).half_extent[0] > 5.0 * persp.patch(0).half_extent[0]);
}

#[test]
fn from_tracks_feature_size_reads_the_view_camera_model() {
    // `FeatureSize` is `PixelRadius`'s rule with the observation's own keypoint
    // scale as the pixel budget, so it differentiates the camera model the same
    // way: `σ·|z|/f` for a pinhole (the image plane magnifies off axis by
    // `sec θ`, so a pixel budget buys LESS world there) and `σ·R/f` under the
    // equidistant map. Two views of one point at 55° off axis, where both models
    // are in domain, so the reading is a genuine model difference and not a
    // domain artifact.
    let theta: f64 = 55f64.to_radians();
    let range = 4.0;
    let positions = vec![Point3::new(
        range * theta.sin(),
        0.0,
        -range * theta.cos(), // canonical: -Z is in front
    )];
    let weights = vec![1.0];
    let obs_offsets = vec![0usize, 1];
    let obs_images = vec![0u32];
    let obs_scales = vec![3.0];
    let quats = vec![UnitQuaternion::identity()];
    let trans = vec![Vector3::zeros()];
    let extent = PatchExtent::FeatureSize {
        factor: 2.5,
        across: ViewReduce::Median,
    };
    let build = |cam: CameraIntrinsics| {
        PatchCloud::from_tracks(
            &positions,
            &weights,
            None,
            &obs_offsets,
            &obs_images,
            Some(&obs_scales),
            &quats,
            &trans,
            &[cam],
            PatchNormal::MeanViewing,
            extent,
            false,
            &Progress::none(),
        )
        .unwrap()
    };

    let fisheye = CameraIntrinsics {
        model: CameraModel::SimpleFisheye {
            focal_length: 138.0,
            principal_point_x: 240.0,
            principal_point_y: 240.0,
        },
        width: 480,
        height: 480,
        rolling_shutter: None,
    };
    let ray = build(fisheye);
    assert!(
        (ray.patch(0).half_extent[0] - 2.5 * 3.0 * range / 138.0).abs() < 1e-12,
        "ray-path feature extent {}",
        ray.patch(0).half_extent[0]
    );

    let persp = build(pinhole(138.0, 240.0, 240.0, 480, 480));
    let expect_persp = 2.5 * 3.0 * range * theta.cos() / 138.0;
    assert!(
        (persp.patch(0).half_extent[0] - expect_persp).abs() < 1e-12,
        "perspective feature extent {}",
        persp.patch(0).half_extent[0]
    );
    // cos 55° = 0.574: the perspective reading is materially smaller, and the
    // pre-uniform-Jacobian rule (`σ·R/f` for every model) is the fisheye value.
    assert!(persp.patch(0).half_extent[0] < 0.6 * ray.patch(0).half_extent[0]);
}

// ── from_affine_shape_at_depth ────────────────────────────────────────────

/// A one-image `ImageSet` carrying `camera` at `pose`, so the format's own
/// frame-to-shape rule ([`patch_affine_shape`]) can be run against a patch built
/// here. The columns a shape read does not touch are left empty.
fn one_image_set(camera: CameraIntrinsics, pose: &RigidTransform) -> ImageSet {
    ImageSet {
        cameras: vec![camera],
        per_image_adjustments: Vec::new(),
        images: vec![SfmrImage {
            name: "view.jpg".to_string(),
            camera_index: 0,
            quaternion_wxyz: *pose.rotation.as_nalgebra(),
            translation_xyz: pose.translation,
            intrinsic_adjustment: Default::default(),
            readings: None,
        }],
        thumbnails_y_x_rgb: None,
        image_to_gray: None,
        depth_statistics: DepthStatistics {
            num_histogram_buckets: 0,
            images: Vec::new(),
        },
        depth_histogram_counts: Vec::new(),
        rig_frame_data: None,
        measurements: Default::default(),
        annotations: Default::default(),
        colour_model: crate::reconstruction::colour_model::StoredColourModel::identity(1, 1),
    }
}

/// The format's frame-to-shape rule applied to `patch` as seen from `camera` at
/// `pose` with the keypoint `keypoint`: the inverse of the constructor under
/// test, run through the shipped implementation rather than restated here.
fn project_shape_back(
    patch: &OrientedPatch,
    camera: CameraIntrinsics,
    pose: &RigidTransform,
    keypoint: [f64; 2],
) -> [[f32; 2]; 2] {
    let point = Point3D {
        position: patch.center,
        w: patch.w,
        color: [0, 0, 0],
        rms_reprojection_error: 0.0,
        normal: Vector3::zeros(),
    };
    let image_set = one_image_set(camera, pose);
    patch_affine_shape(
        &point,
        patch.u_axis * patch.half_extent[0],
        patch.v_axis * patch.half_extent[1],
        &image_set,
        0,
        [keypoint[0] as f32, keypoint[1] as f32],
    )
    .expect("the patch frame projects in the view it was built from")
}

/// A pose that is not the identity, so the round trip exercises the world/camera
/// rotation and translation rather than cancelling them.
fn shape_test_pose() -> RigidTransform {
    let rotation = UnitQuaternion::from_euler_angles(0.12, -0.31, 0.07);
    RigidTransform::from_wxyz_translation(
        [rotation.w, rotation.i, rotation.j, rotation.k],
        [0.4, -0.9, 2.3],
    )
}

/// Build a frame from a shape at a depth, project it back with the format's own
/// rule, and get the shape again -- for a pinhole and for a radially distorted
/// camera. Both sides go through the camera model, so the distortion cancels
/// instead of accumulating.
#[test]
fn from_affine_shape_at_depth_round_trips_the_shape() {
    let pose = shape_test_pose();
    let keypoint = [412.0, 173.0];
    // A patch-convention shape: `v` points image-UP while pixel rows count down,
    // so a front-facing frame projects to a negative determinant (see the
    // constructor's "Chirality"). Skewed and anisotropic on purpose -- the
    // constructor must not quietly orthogonalize it.
    let shape = [[7.5, 1.2], [1.9, -6.1]];
    let depth = 5.25;

    let distorted = CameraIntrinsics {
        model: CameraModel::SimpleRadial {
            focal_length: 520.0,
            principal_point_x: 320.0,
            principal_point_y: 240.0,
            radial_distortion_k1: -0.11,
        },
        width: 640,
        height: 480,
        rolling_shutter: None,
    };
    for (name, camera) in [
        ("pinhole", pinhole(520.0, 320.0, 240.0, 640, 480)),
        ("simple radial", distorted),
    ] {
        let patch =
            OrientedPatch::from_affine_shape_at_depth(&camera, &pose, keypoint, shape, depth)
                .expect("the shape unprojects");

        // The centre is the keypoint's ray at `depth`, and the normal looks back
        // down that ray.
        let to_camera = (pose.inverse_translation_origin() - patch.center).normalize();
        assert!(
            ((patch.center - pose.inverse_translation_origin()).norm() - depth).abs() < 1e-9,
            "{name}: centre must sit `depth` along the bearing"
        );
        assert!(
            (patch.normal().dot(&to_camera) - 1.0).abs() < 1e-9,
            "{name}: fronto-parallel normal, got {}",
            patch.normal().dot(&to_camera)
        );
        assert!(patch.is_front_facing(&pose), "{name}: faces the camera");

        let back = project_shape_back(&patch, camera, &pose, keypoint);
        for r in 0..2 {
            for c in 0..2 {
                assert!(
                    (back[r][c] as f64 - shape[r][c]).abs() < 1e-3,
                    "{name}: shape[{r}][{c}] came back as {} (wanted {})",
                    back[r][c],
                    shape[r][c]
                );
            }
        }
    }
}

/// A `.sift`-style scaled rotation has the opposite chirality to a patch frame,
/// so its second column is negated to keep the patch facing the camera. The
/// recovered shape differs in exactly that column's sign.
#[test]
fn from_affine_shape_at_depth_flips_a_sift_shape_to_face_the_camera() {
    let camera = pinhole(520.0, 320.0, 240.0, 640, 480);
    let pose = shape_test_pose();
    let keypoint = [290.0, 260.0];
    // [[s*cos, -s*sin], [s*sin, s*cos]] -- determinant +s^2.
    let (sin, cos) = 0.6f64.sin_cos();
    let s = 8.0;
    let shape = [[s * cos, -s * sin], [s * sin, s * cos]];

    let patch = OrientedPatch::from_affine_shape_at_depth(&camera, &pose, keypoint, shape, 4.0)
        .expect("the shape unprojects");
    assert!(
        patch.is_front_facing(&pose),
        "a flipped frame still faces us"
    );

    // The first column round-trips exactly; the negated one comes back to within
    // the projection's second-order term, because the tip it unprojects from is
    // on the other side of the centre and a camera is not linear across the
    // patch. A few thousandths of a pixel on an 8 px column.
    let back = project_shape_back(&patch, camera, &pose, keypoint);
    let expected = [[shape[0][0], -shape[0][1]], [shape[1][0], -shape[1][1]]];
    for r in 0..2 {
        assert!(
            (back[r][0] as f64 - expected[r][0]).abs() < 1e-3,
            "shape[{r}][0] came back as {} (wanted {})",
            back[r][0],
            expected[r][0]
        );
        assert!(
            (back[r][1] as f64 - expected[r][1]).abs() < 0.02,
            "shape[{r}][1] came back as {} (wanted about {})",
            back[r][1],
            expected[r][1]
        );
    }
}

/// At the principal point an isotropic shape of radius `sigma` gives the same
/// world half-size as the `FeatureSize` / `PixelRadius` sizing rule, which is
/// the one the reconstruction's own patches are built with. Off axis the two
/// differ (the unprojection is exact where the sizing rule linearizes), which is
/// why this pins the on-axis agreement only.
#[test]
fn from_affine_shape_at_depth_agrees_with_the_pixel_radius_rule_on_axis() {
    let camera = pinhole(520.0, 320.0, 240.0, 640, 480);
    let pose = RigidTransform::identity();
    let sigma = 6.0;
    let depth = 3.5;
    let patch = OrientedPatch::from_affine_shape_at_depth(
        &camera,
        &pose,
        [320.0, 240.0],
        [[sigma, 0.0], [0.0, -sigma]],
        depth,
    )
    .expect("the shape unprojects");

    // Canonical cameras look down -Z, so the centre sits at z = -depth.
    let expected = camera.pixel_radius_to_world([0.0, 0.0, -depth], sigma);
    for (axis, half) in patch.half_extent.iter().enumerate() {
        assert!(
            (half - expected).abs() < 1e-9,
            "half-extent {axis} is {half}, the sizing rule says {expected}"
        );
    }
}

/// The refusals: a depth that is not a positive, finite distance, and a shape
/// with no size.
#[test]
fn from_affine_shape_at_depth_refuses_a_bad_depth_or_shape() {
    let camera = pinhole(520.0, 320.0, 240.0, 640, 480);
    let pose = RigidTransform::identity();
    let keypoint = [320.0, 240.0];
    let shape = [[6.0, 0.0], [0.0, -6.0]];
    for depth in [0.0, -2.0, f64::NAN, f64::INFINITY] {
        assert!(
            OrientedPatch::from_affine_shape_at_depth(&camera, &pose, keypoint, shape, depth)
                .is_none(),
            "depth {depth} must be refused"
        );
    }
    assert!(
        OrientedPatch::from_affine_shape_at_depth(
            &camera,
            &pose,
            keypoint,
            [[0.0, 0.0], [0.0, 0.0]],
            3.0
        )
        .is_none(),
        "a zero shape has no frame"
    );
}

// ── Reporting and cancellation ──────────────────────────────────────────

/// Every phase a build left, and every fraction it reported, in the order the
/// sink saw them.
fn reported_by_a_build(recon: &SfmrReconstruction) -> (Vec<String>, Vec<f32>) {
    use crate::progress::Event;
    use std::sync::Mutex;

    let left = Mutex::new(Vec::new());
    let fractions = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| match event {
        Event::Leave { phase, .. } => left.lock().unwrap().push(phase.to_string()),
        Event::Fraction { of_whole } => fractions.lock().unwrap().push(of_whole),
        _ => {}
    };
    PatchCloud::from_reconstruction(
        recon,
        PatchNormal::MeanViewing,
        PatchExtent::FeatureSize {
            factor: 5.0,
            across: ViewReduce::Median,
        },
        false,
        &Progress::to(&sink),
    )
    .expect("the fixture has a .sift file per image");
    (left.into_inner().unwrap(), fractions.into_inner().unwrap())
}

/// A build names the passes it makes and moves the bar through all of them:
/// the `.sift` walk is nearly the whole of it, so a bar that only moved once
/// the frames were built would sit still for the part that takes the time.
#[test]
fn a_build_names_its_passes_and_climbs_to_the_end() {
    let mut recon = SfmrReconstruction::demo(12);
    let (_, _workspace) = write_demo_sift(&mut recon);

    let (left, fractions) = reported_by_a_build(&recon);
    // No point is at infinity and `MeanViewing` wants no spatial index, so
    // those two passes leave no row at all.
    assert_eq!(
        left,
        ["read feature scales", "patch sizes", "finite patch frames"]
    );

    assert!(!fractions.is_empty(), "a build that said nothing");
    assert!(
        fractions.iter().all(|f| (0.0..=1.0).contains(f)),
        "{fractions:?}"
    );
    // Within a float's width of ascending. Exact monotonicity is the
    // collector's guarantee rather than a kernel's, and the only dips here are
    // the last rounding bit of one stage's end against the next stage's start.
    assert!(
        fractions.windows(2).all(|w| w[1] >= w[0] - 1e-6),
        "the fractions ran backwards: {fractions:?}"
    );
    assert_eq!(
        fractions.last().copied(),
        Some(1.0),
        "a finished build ends at its end"
    );
    // The `.sift` walk owns nearly the whole bar, and it reports inside it:
    // something arrives well before the frames are reached.
    assert!(
        fractions.iter().any(|&f| (0.0..0.5).contains(&f)),
        "nothing was reported while the scales were read: {fractions:?}"
    );
}

/// A build that is asked to stop stops, and hands back nothing: a cloud
/// missing the points that had not been framed is not the cloud anybody asked
/// for.
#[test]
fn a_build_that_is_asked_to_stop_hands_back_nothing() {
    use std::sync::atomic::{AtomicBool, Ordering};

    let positions = vec![Point3::new(0.0, 0.0, 3.0), Point3::new(0.5, 0.0, 3.0)];
    let weights = vec![1.0, 1.0];
    let obs_offsets = vec![0usize, 1, 2];
    let obs_images = vec![0u32, 0];
    let quats = vec![UnitQuaternion::identity()];
    let trans = vec![Vector3::zeros()];
    let cams = vec![pinhole(500.0, 320.0, 240.0, 640, 480)];

    let flag = AtomicBool::new(true);
    let build = |progress: &Progress<'_>| {
        PatchCloud::from_tracks(
            &positions,
            &weights,
            None,
            &obs_offsets,
            &obs_images,
            None,
            &quats,
            &trans,
            &cams,
            PatchNormal::MeanViewing,
            PatchExtent::Fixed(0.1),
            false,
            progress,
        )
    };
    let stopped = build(&Progress::none().cancelled_by(&flag));
    assert!(
        matches!(stopped, Err(PatchCloudError::Cancelled)),
        "a raised flag did not stop the build"
    );

    // The same flag unset builds the cloud, so what stopped it was the flag
    // rather than the arguments.
    flag.store(false, Ordering::Relaxed);
    assert_eq!(
        build(&Progress::none().cancelled_by(&flag))
            .expect("nothing asked it to stop")
            .len(),
        2
    );
}

/// The `.sift` walk hears a cancel between the images, which is where a read
/// of one file begins and ends.
#[test]
fn a_cancel_between_the_images_stops_the_scale_read() {
    use crate::progress::Event;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Mutex;

    let mut recon = SfmrReconstruction::demo(12);
    let (_, _workspace) = write_demo_sift(&mut recon);

    let flag = AtomicBool::new(false);
    let read = Mutex::new(0u64);
    // Raised by the very count that says one image is behind it, so the next
    // poll is the loop's own, one iteration later.
    let sink = |event: Event<'_>| {
        if let Event::Count { done, unit, .. } = event {
            if unit == "image" {
                *read.lock().unwrap() = done;
                flag.store(true, Ordering::Relaxed);
            }
        }
    };
    let stopped = PatchCloud::from_reconstruction(
        &recon,
        PatchNormal::MeanViewing,
        PatchExtent::default(),
        false,
        &Progress::to(&sink).cancelled_by(&flag),
    );
    assert!(
        matches!(stopped, Err(PatchCloudError::Cancelled)),
        "the walk ran on past the cancel"
    );
    assert_eq!(*read.lock().unwrap(), 1);
}

/// A reconstruction whose patch frame columns are not one row per point, or
/// are not both present, is refused with an error naming the column rather
/// than indexed past a column's end; one with no frame is `Ok(None)`, and one
/// whose columns fit builds a patch per row with a nonzero `u`.
#[test]
fn from_stored_patch_frames_refuses_columns_that_do_not_fit_the_points() {
    use ndarray::Array2;
    let framed = || {
        let mut recon = SfmrReconstruction::demo(4);
        let mut u = Array2::<f32>::zeros((4, 3));
        let mut v = Array2::<f32>::zeros((4, 3));
        for p in 0..3 {
            u[[p, 0]] = 0.01;
            v[[p, 1]] = 0.01;
        }
        recon.point_set.patch_u_halfvec_xyz = Some(u);
        recon.point_set.patch_v_halfvec_xyz = Some(v);
        recon
    };
    let cloud = PatchCloud::from_stored_patch_frames(&framed())
        .unwrap()
        .expect("a frame");
    assert_eq!(cloud.point_indexes, [0, 1, 2]);
    let mut bare = framed();
    bare.point_set.patch_u_halfvec_xyz = None;
    bare.point_set.patch_v_halfvec_xyz = None;
    assert!(PatchCloud::from_stored_patch_frames(&bare)
        .unwrap()
        .is_none());

    type Spoil = fn(&mut SfmrReconstruction);
    let cases: [(&str, Spoil, &str); 6] = [
        (
            "short u",
            |r| r.point_set.patch_u_halfvec_xyz = Some(Array2::from_elem((2, 3), 0.01)),
            "patch_u_halfvec_xyz has shape [2, 3], not [4, 3]",
        ),
        (
            "short v",
            |r| r.point_set.patch_v_halfvec_xyz = Some(Array2::from_elem((3, 3), 0.01)),
            "patch_v_halfvec_xyz has shape [3, 3], not [4, 3]",
        ),
        (
            "long u and v",
            |r| {
                r.point_set.patch_u_halfvec_xyz = Some(Array2::from_elem((6, 3), 0.01));
                r.point_set.patch_v_halfvec_xyz = Some(Array2::from_elem((6, 3), 0.01));
            },
            "patch_u_halfvec_xyz has shape [6, 3], not [4, 3]",
        ),
        (
            "narrow u",
            |r| r.point_set.patch_u_halfvec_xyz = Some(Array2::from_elem((4, 2), 0.01)),
            "patch_u_halfvec_xyz has shape [4, 2], not [4, 3]",
        ),
        (
            "u without v",
            |r| r.point_set.patch_v_halfvec_xyz = None,
            "patch_u_halfvec_xyz and patch_v_halfvec_xyz must be present together",
        ),
        (
            "v without u",
            |r| r.point_set.patch_u_halfvec_xyz = None,
            "patch_u_halfvec_xyz and patch_v_halfvec_xyz must be present together",
        ),
    ];
    for (what, spoil, message) in cases {
        let mut recon = framed();
        spoil(&mut recon);
        match PatchCloud::from_stored_patch_frames(&recon) {
            Err(HalfvecArraysError::StoredFrameColumns(m)) => {
                assert!(m.starts_with(message), "{what}: {m}");
            }
            other => panic!("{what}: {:?}", other.map(|c| c.map(|c| c.point_indexes))),
        }
    }
}
