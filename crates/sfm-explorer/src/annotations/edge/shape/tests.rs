// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The arrow and the flagged sides' surfaces of vertices whose positions and
//! patches are known by construction ([`cliff_state`]): image 0's camera is
//! about 8 metres from the patches, looking down `-Z` with `+Y` up and `+X` to
//! its right.

use nalgebra::{Point3, UnitQuaternion, Vector3};
use sfmtool_core::{EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex, SfmrReconstruction};

use super::{VertexShape, SIDE_WIDTH};
use crate::annotations::distance::fixture::{measured_reconstruction, project};
use crate::annotations::edge::fixture::cliff_state;
use crate::scene::SceneNode;

/// The shape of each vertex of edge 0 of `node`, `None` for one with no
/// position, in the reconstruction's own coordinates.
fn shapes(node: &SceneNode) -> Vec<Option<VertexShape>> {
    let edges = node.recon().image_set.annotations.edge.as_ref();
    let row = edges.expect("an edge").rows().swap_remove(0);
    let readings = node.edge_readings();
    let identity = Default::default();
    row.vertices
        .iter()
        .zip(&readings[0])
        .map(|(v, reading)| {
            Some(VertexShape::of(
                node.edited(),
                v.image,
                v.xy.map(f64::from),
                v.tangent_xy.map(f64::from),
                reading.as_ref().ok()?,
                &identity,
            ))
        })
        .collect()
}

/// The shape of one vertex at the pixel of image 0 that shows `(s, t)` of point
/// 0's patch, with both sides flagged, on the measured fixture as `change`
/// leaves it. Point 0 is on one side of the edge, which is the side that has a
/// position; `(0, 0)` would be on neither.
fn shape_at(
    [s, t]: [f64; 2],
    tangent_xy: [f32; 2],
    change: impl FnOnce(&mut SfmrReconstruction),
) -> (SceneNode, [f32; 2], VertexShape) {
    let mut recon = measured_reconstruction(Some("m"));
    change(&mut recon);
    let set = &recon.point_set;
    let half = |columns: &Option<ndarray::Array2<f32>>| {
        let columns = columns.as_ref().expect("the fixture stores patch frames");
        Vector3::from_fn(|c, _| f64::from(columns[[0, c]]))
    };
    let place = half(&set.patch_u_halfvec_xyz) * s + half(&set.patch_v_halfvec_xyz) * t;
    let xy = project(&recon, 0, place, 1.0);
    let vertex = EdgeVertex {
        image: 0,
        xy,
        tangent_xy,
        surface_left: true,
        surface_right: true,
    };
    let row = EdgeAnnotationRow {
        vertices: vec![vertex, vertex],
        label: String::new(),
    };
    recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&[row]));
    let node = SceneNode::from_path(std::path::Path::new("shape.sfmr"), recon);
    let shape = shapes(&node)[0].expect("a position");
    (node, xy, shape)
}

/// Point 0's patch turned by `degrees` about the vertical.
fn turn_patch(recon: &mut SfmrReconstruction, degrees: f64) {
    let u = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), degrees.to_radians())
        * Vector3::new(0.2, 0.0, 0.0);
    let columns = recon.point_set.patch_u_halfvec_xyz.as_mut().unwrap();
    for c in 0..3 {
        columns[[0, c]] = u[c] as f32;
    }
}

#[track_caller]
fn assert_close(got: Vector3<f64>, want: [f64; 3], tolerance: f64) {
    let want = Vector3::from(want);
    assert!((got - want).norm() < tolerance, "{got:?}, not {want:?}");
}

/// Up in the image is up in the scene, and a driver going up has the right of
/// the image on the right: each flagged side's surface reaches out that way,
/// from its own side's position, on its own side's patch. A side not flagged
/// has none, and neither has one with no patch in reach.
#[test]
fn each_flagged_side_has_a_surface_on_its_own_patch() {
    let (state, _) = cliff_state();
    let shapes = shapes(&state.scene[0]);
    // Vertex 0: the left alone, on point 0's patch, 0.2 m to a half-extent.
    let one = shapes[0].expect("a position");
    let [start, tip] = one.arrow.expect("an arrow");
    assert_close(start.coords, [0.22, 0.0, 0.0], 1e-4);
    assert_close(tip - start, [0.0, 0.2, 0.0], 1e-3);
    let [left, right] = one.sides;
    let left = left.expect("the flagged side");
    assert_eq!(left.corner, start);
    assert_close(left.along, [0.0, 0.2, 0.0], 1e-3);
    assert_close(left.out, [-0.2 * SIDE_WIDTH, 0.0, 0.0], 1e-3);
    assert_eq!(right, None);

    // Vertex 1: both, a metre apart. The arrow is the right side's.
    let both = shapes[1].expect("a position");
    let [left, right] = both.sides.map(|side| side.expect("both sides"));
    let [start, _] = both.arrow.expect("an arrow");
    assert_eq!(start, right.corner);
    assert!((right.corner.z + 1.0).abs() < 1e-5, "{right:?}");
    assert!(left.corner.z.abs() < 1e-5, "{left:?}");
    assert!(right.out.x > 0.1 && left.out.x < -0.1, "{both:?}");
    for side in [left, right] {
        assert!(side.along.y > 0.1 && side.along.z.abs() < 1e-5, "{side:?}");
        assert!(side.out.z.abs() < 1e-5, "in the patch's plane: {side:?}");
    }

    assert_eq!(shapes[2], None, "no patch in reach, so no position");
    let half = shapes[3].expect("a position");
    assert_eq!(half.sides[0], None, "no patch on the left");
    let right = half.sides[1].expect("the right side's surface");
    assert_close(right.out, [0.2 * SIDE_WIDTH, 0.0, 0.0], 1e-3);
}

/// On a patch turned away from the camera, the arrow is in the patch's plane
/// and projects into the image along the tangent, and each side's surface
/// projects to the driver's own side of it.
#[test]
fn the_arrow_projects_back_along_the_tangent_on_a_turned_patch() {
    for tangent in [[0.6_f32, 0.8_f32], [-0.8, 0.6], [1.0, 0.0]] {
        for degrees in [50.0, -40.0] {
            let mut seen = [false; 2];
            // Point 0 is on one side of the edge through the first place, and on
            // the other of the edge through the second.
            for st in [[0.5, 0.3], [-0.5, -0.3]] {
                let turn = |recon: &mut SfmrReconstruction| turn_patch(recon, degrees);
                let (node, xy, shape) = shape_at(st, tangent, turn);
                let [start, tip] = shape.arrow.expect("an arrow");
                let along = tip - start;
                let patch = node.edited().point(0).unwrap().patch_frame().unwrap();
                assert!(along.dot(&patch.normal()).abs() < 1e-6, "off the plane");
                let step = |to: Vector3<f64>| {
                    let [x, y] = project(node.recon(), 0, start.coords + to * 0.05, 1.0);
                    [f64::from(x - xy[0]), f64::from(y - xy[1])]
                };
                let [tx, ty] = tangent.map(f64::from);
                let rightward = |[x, y]: [f64; 2]| -x * ty + y * tx;
                let on_screen @ [dx, dy] = step(along);
                let forward = dx * tx + dy * ty;
                assert!(forward > 0.0, "{tangent:?}: {on_screen:?}");
                let across = rightward(on_screen).abs();
                assert!(across < 0.02 * forward, "{tangent:?}: {on_screen:?}");
                for (k, side) in shape.sides.iter().enumerate() {
                    if let Some(side) = side {
                        let toward_right = rightward(step(side.out)) > 0.0;
                        assert_eq!(toward_right, k == 1, "{tangent:?}: {side:?}");
                        seen[k] = true;
                    }
                }
            }
            assert_eq!(seen, [true; 2], "a surface on each side");
        }
    }
}

/// Under a fisheye lens the tangent is carried by the lens's own rays: far from
/// the image's centre, a step along the arrow is seen along the tangent, which
/// it is not when the lens is taken for a pinhole.
#[test]
fn the_arrow_projects_back_along_the_tangent_under_a_fisheye_lens() {
    use sfmtool_core::{CameraIntrinsics, CameraModel};
    let fisheye = |recon: &mut SfmrReconstruction| {
        let set = &mut recon.image_set;
        let CameraIntrinsics { width, height, .. } = set.cameras[0];
        set.cameras[0].model = CameraModel::SimpleRadialFisheye {
            focal_length: 200.0,
            principal_point_x: f64::from(width) / 2.0,
            principal_point_y: f64::from(height) / 2.0,
            radial_distortion_k1: 0.0,
        };
        // Turned about its own centre, so that the patch is a radian off its axis.
        let image = &mut set.images[0];
        let turn = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 1.0);
        image.quaternion_wxyz = turn * image.quaternion_wxyz;
        image.translation_xyz = turn * image.translation_xyz;
        let keypoint = project(recon, 0, Vector3::zeros(), 1.0);
        let keypoints = recon.point_set.keypoints_xy.as_mut().unwrap();
        for c in 0..2 {
            keypoints[[0, c]] = keypoint[c];
        }
    };
    let (node, xy, shape) = shape_at([0.5, 0.3], [0.6, 0.8], fisheye);
    let [start, tip] = shape.arrow.expect("an arrow");
    let [x, y] = project(node.recon(), 0, start.coords + (tip - start) * 0.05, 1.0);
    let [dx, dy] = [f64::from(x - xy[0]), f64::from(y - xy[1])];
    let (forward, across) = (dx * 0.6 + dy * 0.8, (dy * 0.6 - dx * 0.8).abs());
    assert!(forward > 0.0 && across < 0.02 * forward, "[{dx}, {dy}]");
}

/// A patch seen at 8 degrees has an arrow, and one seen at 3 degrees has
/// neither an arrow nor a surface.
#[test]
fn a_patch_seen_nearly_edge_on_has_no_arrow_and_no_surface() {
    // Image 0's camera is 0.1 rad off the patches' normal.
    let square = 0.1_f64.to_degrees();
    let seen_at = |degrees: f64| {
        let turn = |recon: &mut SfmrReconstruction| turn_patch(recon, 90.0 - square - degrees);
        shape_at([0.2, 0.2], [0.0, -1.0], turn).2
    };
    let seen = seen_at(8.0);
    assert!(seen.arrow.is_some() && seen.sides.iter().any(Option::is_some));
    assert_eq!(seen_at(3.0), VertexShape::default());
}

/// The arrow is a patch's half-extent long, and on a patch of 30 metres a
/// twentieth of the distance to the camera.
#[test]
fn a_huge_patch_does_not_give_a_huge_arrow() {
    let length = |half: f32| {
        let grow = |recon: &mut SfmrReconstruction| {
            let set = &mut recon.point_set;
            set.patch_u_halfvec_xyz.as_mut().unwrap()[[0, 0]] = half;
            set.patch_v_halfvec_xyz.as_mut().unwrap()[[0, 1]] = half;
        };
        let [start, tip] = shape_at([0.01 / f64::from(half); 2], [0.0, -1.0], grow)
            .2
            .arrow
            .unwrap();
        (tip - start).norm()
    };
    assert!((length(0.05) - 0.05).abs() < 1e-6);
    assert!((length(30.0) - 8.0 / 20.0).abs() < 0.01);
}

/// On a measured surface the vertex is on the surface and its arrow lies as
/// the patch does, whatever the surface's own slope there.
#[test]
fn a_measured_surface_takes_its_patch_s_plane() {
    use sfmtool_core::{PatchSurfaceColumns, PatchSurfaceStatus};
    use sfmtool_sfmr_format::{pack_visibility_bits, visibility_row_bytes};
    const R: usize = 4;
    let raise = |recon: &mut SfmrReconstruction| {
        let set = &mut recon.point_set;
        let n = set.points.len();
        let mut codes = ndarray::Array3::<i8>::zeros((n, R, R));
        for (r, mut row) in codes
            .index_axis_mut(ndarray::Axis(0), 0)
            .rows_mut()
            .into_iter()
            .enumerate()
        {
            row.fill(20 + 15 * r as i8);
        }
        let mut status = ndarray::Array1::from_elem(n, PatchSurfaceStatus::Unmeasured.code());
        status[0] = PatchSurfaceStatus::Measured.code();
        let row_bytes = visibility_row_bytes(R).expect("a resolution");
        let mut bits = ndarray::Array2::<u8>::zeros((set.tracks.len(), row_bytes));
        for mut row in bits.rows_mut() {
            for (byte, packed) in row.iter_mut().zip(pack_visibility_bits(&[true; R * R])) {
                *byte = packed;
            }
        }
        set.patch_surface = Some(std::sync::Arc::new(PatchSurfaceColumns {
            resolution: R,
            height_codes_y_x: codes,
            visibility_y_x_bits: bits,
            status,
        }));
        set.validate_patch_surface().expect("a valid surface");
    };
    let shape = shape_at([0.2, 0.2], [0.0, -1.0], raise).2;
    let [start, tip]: [Point3<f64>; 2] = shape.arrow.expect("an arrow");
    assert!(start.z.abs() > 1e-3, "raised off the patch: {start:?}");
    assert!((tip.z - start.z).abs() < 1e-6, "level: {start:?} {tip:?}");
}
