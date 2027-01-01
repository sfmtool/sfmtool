// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! An edge's vertex in a dropped image, moved to another image by
//! `SfmrReconstruction::subset_by_image_indices`.
//!
//! The scene is a line fixed on the object, through [`ON_LINE`] along
//! [`ALONG`], where two coplanar patches meet: [`LEFT`] and [`RIGHT`]. Each of
//! the three images is on an arc about the origin, with a camera and a roll of
//! its own. What a vertex should be in an image is worked out from the line in
//! space, by projecting it there ([`Rig::vertex`]), and not from the code under
//! test.

use super::surface::{ramp, surface_place, with_surface, SR};
use super::*;
use crate::reconstruction::EdgeSubsetReport;
use crate::{EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex};

const LEFT: u32 = 0;
const RIGHT: u32 = 1;
/// A place on the line, off the middle of every photograph.
const ON_LINE: [f64; 3] = [0.9, 0.7, 0.0];
/// The direction of the line.
const ALONG: [f64; 3] = [0.28, 0.96, 0.0];

/// One image: its angle round the arc, its roll about its axis, its camera.
type Shot = (f64, f64, CameraModel);

fn plain() -> CameraModel {
    pinhole().model
}

/// The two patches that meet at the line, seen in `images`. The line is nearer
/// the middle of the left one, so a vertex with both flags is read from it in
/// every image.
fn two_sides(images: &[usize]) -> Vec<Pt> {
    [-0.1, 0.17]
        .map(|off| Pt {
            images: images.to_vec(),
            ..pt(ON_LINE[0] + off, ON_LINE[1], 0.0, 0.2)
        })
        .into()
}

pub(super) struct Rig {
    pub(super) recon: SfmrReconstruction,
}

impl Rig {
    fn new(points: &[Pt], shots: [Shot; IMAGES]) -> Self {
        let mut recon = scene(points);
        for (i, (angle, roll, model)) in shots.into_iter().enumerate() {
            let centre = Vector3::new(8.0 * angle.sin(), 0.0, 8.0 * angle.cos());
            let level = UnitQuaternion::face_towards(&centre, &Vector3::y()).inverse();
            let rotation = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), roll) * level;
            let camera = CameraIntrinsics { model, ..pinhole() };
            recon.image_set.cameras.truncate(i);
            recon.image_set.cameras.push(camera);
            let image = &mut recon.image_set.images[i];
            image.camera_index = i as u32;
            image.quaternion_wxyz = rotation;
            image.translation_xyz = -(rotation * centre);
        }
        let mut rig = Self { recon };
        for row in 0..rig.recon.point_set.tracks.len() {
            let track = rig.recon.point_set.tracks[row];
            let point = &rig.recon.point_set.points[track.point_index as usize];
            let (xyz, w) = (point.position.coords, point.w);
            let xy = rig.pixel(track.image_index as usize, xyz, w);
            let keypoints = rig.recon.point_set.keypoints_xy.as_mut().unwrap();
            keypoints[[row, 0]] = xy[0] as f32;
            keypoints[[row, 1]] = xy[1] as f32;
        }
        rig.recon.rebuild_derived_fields();
        rig
    }

    /// Three pinhole images at these angles, not rolled.
    pub(super) fn level(points: &[Pt], angles: [f64; IMAGES]) -> Self {
        Self::new(points, angles.map(|angle| (angle, 0.0, plain())))
    }

    pub(super) fn pixel(&self, i: usize, xyz: Vector3<f64>, w: f64) -> [f64; 2] {
        let image = &self.recon.image_set.images[i];
        let local = image.quaternion_wxyz * xyz + image.translation_xyz * w;
        let (x, y) = self.recon.image_set.cameras[i]
            .ray_to_pixel([local.x, local.y, local.z])
            .expect("in front of the camera");
        [x, y]
    }

    /// The vertex of image `i` at `(at, w)` on a line along `along`, with a
    /// surface on the side each of `toward` is seen on.
    fn vertex_on(
        &self,
        i: usize,
        (at, w): (Vector3<f64>, f64),
        along: Vector3<f64>,
        toward: &[Vector3<f64>],
    ) -> EdgeVertex {
        let xy = self.pixel(i, at, w);
        let [a, b] = [-1e-4, 1e-4].map(|step| self.pixel(i, at + along * step, w));
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let (tx, ty) = (dx / dx.hypot(dy), dy / dx.hypot(dy));
        let mut sides = [false; 2];
        for &place in toward {
            let [x, y] = self.pixel(i, place, w);
            let right = tx * (y - xy[1]) - ty * (x - xy[0]) > 0.0;
            sides[usize::from(right)] = true;
        }
        EdgeVertex {
            image: i as u32,
            xy: xy.map(|c| c as f32),
            tangent_xy: [tx as f32, ty as f32],
            surface_left: sides[0],
            surface_right: sides[1],
        }
    }

    /// The vertex of image `i` at [`ON_LINE`], with a surface on the side of
    /// each of the points `beside`.
    fn vertex(&self, i: usize, beside: &[u32]) -> EdgeVertex {
        let toward: Vec<Vector3<f64>> = beside
            .iter()
            .map(|&p| self.recon.point_set.points[p as usize].position.coords)
            .collect();
        self.vertex_on(i, (ON_LINE.into(), 1.0), ALONG.into(), &toward)
    }

    /// The edges `rows` on the subset that keeps `keep`, with the report.
    fn subset(
        &self,
        rows: &[Vec<EdgeVertex>],
        keep: &[u32],
    ) -> (Vec<Vec<EdgeVertex>>, EdgeSubsetReport, SfmrReconstruction) {
        let mut recon = self.recon.clone();
        let rows: Vec<EdgeAnnotationRow> = rows
            .iter()
            .map(|vertices| EdgeAnnotationRow {
                vertices: vertices.clone(),
                label: "seam".into(),
            })
            .collect();
        recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&rows));
        let (subset, report) = recon
            .subset_by_image_indices_with_report(keep, true)
            .unwrap();
        let kept = subset.annotations().edge.as_ref();
        let kept = kept.map_or_else(Vec::new, |e| {
            e.rows().into_iter().map(|row| row.vertices).collect()
        });
        (kept, report.edges, subset)
    }

    /// `vertex` on the subset that keeps `keep`, or `None` where it was
    /// dropped: the last vertex of an edge whose first two are in image
    /// `keep[0]`.
    fn moved(&self, vertex: EdgeVertex, keep: &[u32]) -> Option<EdgeVertex> {
        let anchor = EdgeVertex {
            image: keep[0],
            ..vertex
        };
        let (rows, report, subset) = self.subset(&[vec![anchor, anchor, vertex]], keep);
        let moved = rows[0].get(2).copied();
        assert_eq!(report.vertices_moved, usize::from(moved.is_some()));
        assert_eq!(report.vertices_dropped, usize::from(moved.is_none()));
        if let Some(moved) = &moved {
            // It reads the place it was at, in the reconstruction it is now in.
            let options = MeasurementEndpointOptions::default();
            let before = resolve_edge_vertex(&edited(self.recon.clone()), &vertex, &options);
            let after = resolve_edge_vertex(&edited(subset), moved, &options);
            let (before, after) = (before.unwrap().position(), after.unwrap().position());
            let place = |p| match p {
                EndpointPosition::Finite { position } => Vector3::from(position),
                EndpointPosition::AtInfinity { direction } => Vector3::from(direction),
            };
            let apart = (place(before) - place(after)).norm();
            assert!(apart < 1e-5, "{apart}");
        }
        moved
    }
}

/// `found` is `expected`, but for the index of its image, which the subset
/// changes to `image`.
fn assert_vertex(found: &EdgeVertex, expected: &EdgeVertex, image: u32) {
    assert_eq!(found.image, image);
    for c in 0..2 {
        let (a, b) = (found.xy[c], expected.xy[c]);
        assert_close(a.into(), b.into(), 1e-3, "pixel");
        let (a, b) = (found.tangent_xy[c], expected.tangent_xy[c]);
        assert_close(a.into(), b.into(), 1e-4, "tangent");
    }
    assert_eq!(
        (found.surface_left, found.surface_right),
        (expected.surface_left, expected.surface_right)
    );
    let [tx, ty] = found.tangent_xy.map(f64::from);
    assert_close(tx.hypot(ty), 1.0, 1e-6, "length");
}

/// With one flag and with both, a vertex goes to where the line is in the other
/// image, with the line's direction there.
#[test]
fn a_vertex_moves_to_the_same_place_of_the_line() {
    let rig = Rig::level(&two_sides(&[0, 1]), [-0.3, 0.2, 0.5]);
    for beside in [&[LEFT][..], &[RIGHT], &[LEFT, RIGHT]] {
        let moved = rig.moved(rig.vertex(0, beside), &[1, 2]).unwrap();
        assert_vertex(&moved, &rig.vertex(1, beside), 0);
    }
    // The two photographs show the line in different directions.
    let [a, b] = [0, 1].map(|i| rig.vertex(i, &[LEFT]).tangent_xy);
    assert!((a[0] - b[0]).abs() > 0.01, "{a:?} {b:?}");
}

/// A camera held upside down shows the line running the other way, with the
/// surface still on the same hand: the tangent turns and the flags stay. In a
/// mirrored photograph the surface is on the other hand, and they are exchanged.
#[test]
fn a_turned_view_turns_the_tangent_and_a_mirrored_one_exchanges_the_flags() {
    let mirrored = CameraModel::Pinhole {
        focal_length_x: -500.0,
        focal_length_y: 500.0,
        principal_point_x: IMG_W as f64 / 2.0,
        principal_point_y: IMG_H as f64 / 2.0,
    };
    let upside_down = std::f64::consts::PI;
    for (roll, model, exchanged) in [(upside_down, plain(), false), (0.0, mirrored, true)] {
        let shots = [
            (-0.3, 0.0, plain()),
            (0.2, roll, model),
            (0.5, 0.0, plain()),
        ];
        let rig = Rig::new(&two_sides(&[0, 1]), shots);
        for beside in [&[LEFT][..], &[RIGHT], &[LEFT, RIGHT]] {
            let vertex = rig.vertex(0, beside);
            let moved = rig.moved(vertex, &[1, 2]).unwrap();
            assert_vertex(&moved, &rig.vertex(1, beside), 0);
            if beside.len() == 1 {
                assert_eq!(moved.surface_left != vertex.surface_left, exchanged);
            }
            let along = |v: EdgeVertex| v.tangent_xy[1] > 0.0;
            assert_eq!(along(moved) == along(vertex), exchanged);
        }
    }
}

/// Through a lens that bends the line, the tangent is the bent line's.
#[test]
fn the_tangent_is_carried_through_a_distorted_camera() {
    let bent = |k1: f64| CameraModel::OpenCV {
        focal_length_x: 500.0,
        focal_length_y: 480.0,
        principal_point_x: 330.0,
        principal_point_y: 235.0,
        radial_distortion_k1: k1,
        radial_distortion_k2: 0.0,
        tangential_distortion_p1: 0.02,
        tangential_distortion_p2: -0.01,
    };
    let shots = |a, b| [(-0.3, 0.4, a), (0.2, -0.3, b), (0.5, 0.0, plain())];
    let rig = Rig::new(&two_sides(&[0, 1]), shots(bent(-2.0), bent(2.5)));
    let moved = rig.moved(rig.vertex(0, &[LEFT]), &[1, 2]).unwrap();
    assert_vertex(&moved, &rig.vertex(1, &[LEFT]), 0);
    // The bending turns the line by more than the comparison allows.
    let straight = Rig::new(&two_sides(&[0, 1]), shots(plain(), plain()));
    let [a, b] = [&rig, &straight].map(|r| r.vertex(1, &[LEFT]).tangent_xy);
    assert!((a[0] - b[0]).hypot(a[1] - b[1]) > 5e-3, "{a:?} {b:?}");
}

/// Put in another image at any pixel, a vertex has the direction a line parallel
/// to the edge has there, whatever its distance: through a bent lens, in an image
/// that observes neither patch, and on a patch at infinity. At the pixel that
/// shows the vertex's place that is the direction it is moved with.
#[test]
fn a_vertex_put_in_another_image_has_the_edges_direction_there() {
    let bent = CameraModel::OpenCV {
        focal_length_x: 500.0,
        focal_length_y: 480.0,
        principal_point_x: 330.0,
        principal_point_y: 235.0,
        radial_distortion_k1: 0.4,
        radial_distortion_k2: 0.0,
        tangential_distortion_p1: 0.02,
        tangential_distortion_p2: -0.01,
    };
    let shots = [(-0.3, 0.4, plain()), (0.2, 1.9, bent), (0.5, 0.0, plain())];
    let options = MeasurementEndpointOptions::default();
    let direction = |rig: &Rig, vertex: &EdgeVertex, image| {
        edge_direction_in_image(&edited(rig.recon.clone()), vertex, image, &options)
    };
    let assert_direction = |found: Option<[f64; 2]>, expected: [f32; 2]| {
        let found = found.expect("a direction");
        for c in 0..2 {
            assert_close(found[c], expected[c].into(), 1e-4, "direction");
        }
    };
    let rig = Rig::new(&two_sides(&[0]), shots.clone());
    let vertex = rig.vertex(0, &[LEFT]);
    for image in [1_u32, 2] {
        let i = image as usize;
        // Two places on the ray of the kept pixel, one near and one far.
        let pixel = vertex.xy.map(f64::from);
        let ray = rig.recon.image_set.world_ray(i, pixel).unwrap();
        let centre = rig.recon.image_set.images[i].camera_center().coords;
        for far in [2.0, 40.0] {
            let expected = rig.vertex_on(i, (centre + ray * far, 1.0), ALONG.into(), &[]);
            assert_close(expected.xy[0].into(), pixel[0], 1e-2, "the kept pixel");
            assert_direction(direction(&rig, &vertex, image), expected.tangent_xy);
        }
    }

    // The place at the vertex's own pixel: a camera turned about its centre.
    let mut turned = Rig::level(&two_sides(&[0, 1]), [-0.3, -0.3, 0.5]);
    let on = turned.recon.image_set.images[0].quaternion_wxyz * Vector3::from(ON_LINE)
        + turned.recon.image_set.images[0].translation_xyz;
    let about = UnitQuaternion::from_axis_angle(&nalgebra::Unit::new_normalize(on), 0.7);
    let image = &mut turned.recon.image_set.images[1];
    image.quaternion_wxyz = about * image.quaternion_wxyz;
    image.translation_xyz = about * image.translation_xyz;
    let expected = turned.vertex(1, &[LEFT]);
    let vertex = turned.vertex(0, &[LEFT]);
    assert_close(
        expected.xy[0].into(),
        vertex.xy[0].into(),
        1e-2,
        "the same pixel",
    );
    assert_direction(direction(&turned, &vertex, 1), expected.tangent_xy);
    assert!((expected.tangent_xy[0] - vertex.tangent_xy[0]).abs() > 0.5);

    let sky = Vector3::new(0.05, 0.02, -1.0).normalize();
    let far = Pt {
        pos: sky.into(),
        w: 0.0,
        u: [0.05, 0.0, 0.0],
        v: [0.0, 0.05, 0.0],
        images: vec![0],
    };
    let rig = Rig::new(
        &[far],
        [(-0.1, 0.0, plain()), (0.1, 0.8, plain()), shots[2].clone()],
    );
    let at = sky + Vector3::new(0.02, 0.01, 0.0);
    let on_sky = rig.vertex_on(0, (at, 0.0), ALONG.into(), &[sky]);
    let ray = rig
        .recon
        .image_set
        .world_ray(1, on_sky.xy.map(f64::from))
        .unwrap();
    let expected = rig.vertex_on(1, (ray, 0.0), ALONG.into(), &[]);
    assert_direction(direction(&rig, &on_sky, 1), expected.tangent_xy);
}

/// No direction is given for a vertex with no position, in an image that is
/// missing or has no pose, or where the edge runs along the pixel's ray.
#[test]
fn an_edge_with_no_direction_in_an_image_is_given_none() {
    let mut rig = Rig::level(&two_sides(&[0]), [-0.3, 0.2, 0.5]);
    let options = MeasurementEndpointOptions::default();
    let vertex = rig.vertex(0, &[LEFT]);
    let direction = |rig: &Rig, vertex: &EdgeVertex, image| {
        edge_direction_in_image(&edited(rig.recon.clone()), vertex, image, &options)
    };
    assert!(direction(&rig, &vertex, 1).is_some());
    let nowhere = EdgeVertex {
        xy: [2.0, 2.0],
        ..vertex
    };
    assert_eq!(direction(&rig, &nowhere, 1), None);
    assert_eq!(direction(&rig, &vertex, 3), None);

    // Image 1 turned so that the kept pixel looks along the edge, and then a
    // degree away from it.
    let ray = rig
        .recon
        .image_set
        .world_ray(1, vertex.xy.map(f64::from))
        .unwrap();
    let level = rig.recon.image_set.images[1].quaternion_wxyz;
    let onto = UnitQuaternion::rotation_between(&Vector3::from(ALONG), &ray).unwrap();
    rig.recon.image_set.images[1].quaternion_wxyz = level * onto;
    assert_eq!(direction(&rig, &vertex, 1), None);
    let off = UnitQuaternion::from_axis_angle(&Vector3::z_axis(), 0.02);
    rig.recon.image_set.images[1].quaternion_wxyz = level * onto * off;
    assert!(direction(&rig, &vertex, 1).is_some());

    rig.recon.image_set.images[1].quaternion_wxyz = level;
    rig.recon.image_set.images[1].translation_xyz = Vector3::new(f64::NAN, f64::NAN, f64::NAN);
    assert_eq!(direction(&rig, &vertex, 1), None);
}

/// The views of `vertex` in `rig`.
fn views_of(rig: &Rig, vertex: &EdgeVertex) -> Result<Vec<EdgeVertexView>, EdgeVertexRefusal> {
    let options = MeasurementEndpointOptions::default();
    edge_vertex_views(&edited(rig.recon.clone()), vertex, &options)
}

/// The views a person chooses from are every other photograph that shows the place,
/// those of the point the vertex reads first, and each has the vertex as the line in
/// space is there: its pixel, its direction and its flags, exchanged in a mirrored
/// photograph. A vertex with no position has no views but its refusal.
#[test]
fn the_views_of_a_vertex_are_the_same_place_of_the_line() {
    let mirrored = CameraModel::Pinhole {
        focal_length_x: -500.0,
        focal_length_y: 500.0,
        principal_point_x: IMG_W as f64 / 2.0,
        principal_point_y: IMG_H as f64 / 2.0,
    };
    let shots = [
        (-0.3, 0.0, plain()),
        (0.2, 0.4, plain()),
        (0.5, 0.0, mirrored),
    ];
    let mut points = two_sides(&[0, 1, 2]);
    points[RIGHT as usize].images = vec![0, 1];
    let rig = Rig::new(&points, shots);
    for (beside, expected) in [
        (&[LEFT][..], &[(LEFT, 1), (LEFT, 2)][..]),
        (&[RIGHT], &[(RIGHT, 1)]),
        (&[LEFT, RIGHT], &[(LEFT, 1), (LEFT, 2), (RIGHT, 1)]),
    ] {
        let vertex = rig.vertex(0, beside);
        let views = views_of(&rig, &vertex).unwrap();
        let listed: Vec<(u32, u32)> = views.iter().map(|v| (v.view.point, v.view.image)).collect();
        assert_eq!(listed, expected, "{beside:?}");
        for EdgeVertexView { view, moved } in &views {
            let moved = moved.expect("the line has a direction in every image");
            assert_vertex(&moved, &rig.vertex(view.image as usize, beside), view.image);
            for c in 0..2 {
                assert_close(moved.xy[c].into(), view.pixel[c], 1e-3, "pixel");
            }
            if beside.len() == 1 {
                assert_eq!(moved.surface_left != vertex.surface_left, view.image == 2);
                assert_eq!(view.resolves_to, Some(view.point));
            }
        }
    }
    let nowhere = EdgeVertex {
        xy: [2.0, 2.0],
        ..rig.vertex(0, &[LEFT])
    };
    let refused = views_of(&rig, &nowhere).unwrap_err();
    let options = MeasurementEndpointOptions::default();
    let read = resolve_edge_vertex(&edited(rig.recon.clone()), &nowhere, &options);
    assert_eq!(refused, read.unwrap_err());
}

/// A view in which the vertex would read another surface is offered with that
/// point, judged under the vertex's flags: a surface in front on the side that is
/// not flagged changes nothing.
#[test]
fn a_view_says_which_point_the_vertex_reads_there() {
    let angles = [-0.3, 0.1, 0.5];
    let camera = Vector3::new(8.0 * f64::sin(0.1), 0.0, 8.0 * f64::cos(0.1));
    let [x, y, z] = ((Vector3::from(ON_LINE) + camera) / 2.0).into();
    for (toward, read_in_front) in [(-0.1, true), (0.1, false)] {
        let mut points = two_sides(&[0, 1, 2]);
        points.push(Pt {
            images: vec![1],
            ..pt(x + toward, y, z, 0.2)
        });
        let rig = Rig::level(&points, angles);
        let views = views_of(&rig, &rig.vertex(0, &[LEFT])).unwrap();
        let reads: Vec<Option<u32>> = views.iter().map(|v| v.view.resolves_to).collect();
        let in_front = if read_in_front { 2 } else { LEFT };
        assert_eq!(reads, [Some(in_front), Some(LEFT)], "{toward}");
    }
}

/// Of the kept images that see the place the one with the smallest viewing angle
/// is taken, and between two that see it alike the one with the lower index,
/// whatever order the images are listed in.
#[test]
fn the_view_with_the_smallest_angle_is_taken() {
    // Near the axis of the arc the angle is about the image's own.
    let near_axis: Vec<Pt> = [-0.15, 0.15]
        .map(|x| Pt {
            images: vec![0, 1, 2],
            ..pt(x, 0.0, 0.0, 0.2)
        })
        .into();
    let on_axis = |rig: &Rig, i| {
        let toward = [Vector3::new(-0.15, 0.0, 0.0)];
        rig.vertex_on(i, (Vector3::zeros(), 1.0), Vector3::y(), &toward)
    };
    let rig = Rig::level(&near_axis, [-0.3, 0.5, 0.1]);
    for (keep, now_at) in [([1, 2], 1), ([2, 1], 0)] {
        let moved = rig.moved(on_axis(&rig, 0), &keep).unwrap();
        assert_vertex(&moved, &on_axis(&rig, 2), now_at);
    }
    // Images 1 and 2 are one view twice.
    let rig = Rig::level(&near_axis, [-0.3, 0.2, 0.2]);
    for (keep, now_at) in [([1, 2], 0), ([2, 1], 1)] {
        let moved = rig.moved(on_axis(&rig, 0), &keep).unwrap();
        assert_vertex(&moved, &on_axis(&rig, 1), now_at);
    }
}

/// A view in which a nearer surface covers the place is passed over for one that
/// shows it, though its angle is smaller.
#[test]
fn a_view_that_reads_another_surface_is_not_taken() {
    let mut points = two_sides(&[0, 1, 2]);
    let angles = [-0.3, 0.1, 0.5];
    // Halfway from the place to image 1's camera, on the flagged side of the
    // line, and observed in that image alone.
    let camera = Vector3::new(8.0 * f64::sin(0.1), 0.0, 8.0 * f64::cos(0.1));
    let [x, y, z] = ((Vector3::from(ON_LINE) + camera) / 2.0).into();
    points.push(Pt {
        images: vec![1],
        ..pt(x - 0.1, y, z, 0.2)
    });
    let rig = Rig::level(&points, angles);
    let moved = rig.moved(rig.vertex(0, &[LEFT]), &[1, 2]).unwrap();
    assert_vertex(&moved, &rig.vertex(2, &[LEFT]), 1);
    // The covered view is the only other one: the vertex goes.
    let dropped = rig.moved(rig.vertex(2, &[LEFT]), &[1]);
    assert_eq!(dropped, None);
    // Without the surface in front, image 1 is the one taken.
    let rig = Rig::level(&points[..2], angles);
    let moved = rig.moved(rig.vertex(0, &[LEFT]), &[1, 2]).unwrap();
    assert_vertex(&moved, &rig.vertex(1, &[LEFT]), 0);
}

/// With both flags a view where both sides have a patch is taken before one where
/// only one has, though the angle is larger, and where there is no other the one is
/// taken. The vertex keeps both flags.
#[test]
fn a_view_where_both_sides_read_is_preferred() {
    let mut points = two_sides(&[0, 1, 2]);
    points[RIGHT as usize].images = vec![0, 2];
    let rig = Rig::level(&points, [-0.3, 0.1, 0.5]);
    // Image 1 is nearer face-on and lacks the right side's patch.
    let both = [LEFT, RIGHT];
    let moved = rig.moved(rig.vertex(0, &both), &[1, 2]).unwrap();
    assert_vertex(&moved, &rig.vertex(2, &both), 1);
    let moved = rig.moved(rig.vertex(0, &both), &[1]).unwrap();
    assert_vertex(&moved, &rig.vertex(1, &both), 0);
    let moved = rig.moved(rig.vertex(0, &[LEFT]), &[1, 2]).unwrap();
    assert_vertex(&moved, &rig.vertex(1, &[LEFT]), 0);
}

/// With one flag the vertex's position may be read from another point's patch in
/// the new image, where that is within a hundredth of a patch's width of the
/// place it was, and not where it is farther.
#[test]
fn another_point_is_read_only_at_the_same_place() {
    let options = MeasurementEndpointOptions::default();
    // The patches are 0.4 wide: 0, 0.005 and 0.03 of a width behind the first.
    for (by, taken) in [(0.0, true), (0.002, true), (0.012, false)] {
        let mut points = two_sides(&[0, 1]);
        points.truncate(1);
        points.push(Pt {
            images: vec![1, 2],
            ..pt(ON_LINE[0] - 0.02, ON_LINE[1], -by, 0.2)
        });
        let rig = Rig::level(&points, [-0.3, 0.2, 0.5]);
        let value = edited(rig.recon.clone());
        let read = |vertex: &EdgeVertex| {
            let read = resolve_edge_vertex(&value, vertex, &options).unwrap();
            read.chosen().point
        };
        let (before, there) = (rig.vertex(0, &[LEFT]), rig.vertex(1, &[LEFT]));
        assert_eq!([&before, &there].map(read), [0, 1], "test setup");
        let kept = [false, true, true];
        let moved = move_edge_vertices(&value, &[before], &kept, &options)[0];
        assert_eq!(moved.is_some(), taken, "behind by {by}");
        if let Some(moved) = moved {
            assert_vertex(&moved, &there, 1);
        }
    }

    // A view that reads the vertex's own point is not taken before a view with a
    // smaller angle that reads the other.
    let mut points = two_sides(&[0, 1, 2]);
    points.truncate(1);
    points.push(Pt {
        images: vec![1],
        ..pt(ON_LINE[0] - 0.02, ON_LINE[1], 0.0, 0.2)
    });
    let rig = Rig::level(&points, [-0.3, 0.2, 0.5]);
    let moved = rig.moved(rig.vertex(0, &[LEFT]), &[1, 2]).unwrap();
    assert_vertex(&moved, &rig.vertex(1, &[LEFT]), 0);
}

/// With one flag a patch across the line does not count in the new image, though
/// it is nearest the vertex and at the same place: the patch on the flagged side
/// is read there, and it is at another place.
#[test]
fn a_patch_across_the_line_is_not_read_in_the_new_image() {
    let options = MeasurementEndpointOptions::default();
    let across = Pt {
        images: vec![1],
        ..pt(ON_LINE[0] + 0.02, ON_LINE[1], 0.0, 0.2)
    };
    let behind = Pt {
        images: vec![1],
        ..pt(ON_LINE[0] - 0.05, ON_LINE[1], -0.012, 0.2)
    };
    let points = [two_sides(&[0, 1]).remove(0), across, behind];
    let rig = Rig::level(&points, [-0.3, 0.2, 0.5]);
    let value = edited(rig.recon.clone());
    let there = rig.vertex(1, &[LEFT]);
    let read = |vertex: &EdgeVertex| {
        let read = resolve_edge_vertex(&value, vertex, &options).unwrap();
        read.chosen().point
    };
    assert_eq!(read(&there), 2, "test setup");
    let both = EdgeVertex {
        surface_left: true,
        surface_right: true,
        ..there
    };
    assert_eq!(read(&both), 1, "test setup");
    assert_eq!(rig.moved(rig.vertex(0, &[LEFT]), &[1, 2]), None);
    // Without the one behind, the vertex's own patch is read there.
    let rig = Rig::level(&points[..2], [-0.3, 0.2, 0.5]);
    let moved = rig.moved(rig.vertex(0, &[LEFT]), &[1, 2]).unwrap();
    assert_vertex(&moved, &there, 0);
}

/// With both flags the vertex's position may be read from the other side in the
/// new image, where that is within a hundredth of a patch's width of the place it
/// was, and not where it is farther.
#[test]
fn the_other_side_is_read_only_at_the_same_place() {
    let options = MeasurementEndpointOptions::default();
    // A ridge along y: each patch slopes down from it, so that image 0 sees the
    // left one less obliquely and image 1 the right one.
    let (sin, cos) = 0.15f64.sin_cos();
    let ridge = |by: f64| {
        let mut points = two_sides(&[0, 1]);
        for (point, side) in points.iter_mut().zip([-1.0, 1.0]) {
            point.pos = [
                ON_LINE[0] + side * 0.15 * cos,
                ON_LINE[1],
                ON_LINE[2] - 0.15 * sin,
            ];
            point.u = [0.2 * cos, 0.0, -side * 0.2 * sin];
        }
        points[RIGHT as usize].pos[2] -= by;
        Rig::level(&points, [-0.4, 0.4, 0.5])
    };
    let vertex = |rig: &Rig, i, beside: &[u32]| {
        let toward: Vec<Vector3<f64>> = beside
            .iter()
            .map(|&p| rig.recon.point_set.points[p as usize].position.coords)
            .collect();
        rig.vertex_on(i, (ON_LINE.into(), 1.0), Vector3::y(), &toward)
    };
    let both = [LEFT, RIGHT];
    let level = ridge(0.0);
    let moved = level.moved(vertex(&level, 0, &both), &[1, 2]).unwrap();
    assert_vertex(&moved, &vertex(&level, 1, &both), 0);

    // The patches are 0.4 wide: 0.005 and 0.03 of a width.
    for (by, taken) in [(0.002, true), (0.012, false)] {
        let rig = ridge(by);
        let value = edited(rig.recon.clone());
        let read = |vertex: &EdgeVertex| {
            let read = resolve_edge_vertex(&value, vertex, &options).unwrap();
            read.chosen().point
        };
        let before = vertex(&rig, 0, &both);
        assert_eq!(read(&before), LEFT, "test setup");
        assert_eq!(read(&vertex(&rig, 1, &both)), RIGHT, "test setup");
        let kept = [false, true, true];
        let moved = move_edge_vertices(&value, &[before], &kept, &options)[0];
        assert_eq!(moved.is_some(), taken, "lowered by {by}");
        if let Some(moved) = moved {
            assert_eq!(read(&moved), RIGHT);
        }
        // The same view is taken with the left side's flag alone.
        assert!(rig.moved(vertex(&rig, 0, &[LEFT]), &[1, 2]).is_some());
    }
}

/// A vertex is dropped where its point has no other image, where the other
/// images see its patch from behind or not at all, and where it reads no
/// position to begin with. The others keep their order.
#[test]
fn a_vertex_with_nowhere_to_go_is_dropped() {
    let points = |images: &[usize]| two_sides(images);
    let alone = Rig::level(&points(&[0]), [-0.3, 0.2, 0.5]);
    assert_eq!(alone.moved(alone.vertex(0, &[LEFT]), &[1, 2]), None);

    let mut unposed = Rig::level(&points(&[0, 1]), [-0.3, 0.2, 0.5]);
    let vertex = unposed.vertex(0, &[LEFT]);
    unposed.recon.image_set.images[1].translation_xyz.x = f64::NAN;
    assert_eq!(unposed.moved(vertex, &[1, 2]), None);

    // Four widths off the patches, no patch reaches it.
    let rig = Rig::level(&points(&[0, 1]), [-0.3, 0.2, 0.5]);
    let away = Vector3::new(ON_LINE[0], ON_LINE[1] - 1.6, 0.0);
    let left = rig.recon.point_set.points[0].position.coords;
    let nowhere = rig.vertex_on(0, (away, 1.0), ALONG.into(), &[left]);
    assert_eq!(rig.moved(nowhere, &[1, 2]), None);

    // Among others: the first and the last stay on each side of the two moved.
    let still = EdgeVertex {
        xy: [3.0, 4.0],
        ..rig.vertex(2, &[LEFT])
    };
    let row = vec![
        still,
        rig.vertex(0, &[LEFT]),
        nowhere,
        rig.vertex(0, &[RIGHT]),
        still,
    ];
    let (rows, report, _) = rig.subset(&[row], &[1, 2]);
    assert_eq!(rows[0].len(), 4);
    assert_eq!(rows[0][0], EdgeVertex { image: 1, ..still });
    assert_vertex(&rows[0][1], &rig.vertex(1, &[LEFT]), 0);
    assert_vertex(&rows[0][2], &rig.vertex(1, &[RIGHT]), 0);
    assert_eq!(rows[0][3], rows[0][0]);
    assert_eq!((report.vertices_moved, report.vertices_dropped), (2, 1));
    assert_eq!(
        report.vertex_places,
        [Some(vec![Some(0), Some(1), None, Some(2), Some(3)])]
    );
}

/// An edge with vertices in two dropped images goes whole to the third, and one
/// left with a single vertex is dropped with it: the report counts that vertex
/// as dropped and not as moved.
#[test]
fn edges_across_dropped_images_move_or_go_whole() {
    let rig = Rig::level(&two_sides(&[0, 1, 2]), [-0.3, 0.2, 0.5]);
    let away = Vector3::new(ON_LINE[0], ON_LINE[1] - 1.6, 0.0);
    let left = rig.recon.point_set.points[0].position.coords;
    let nowhere = |i| rig.vertex_on(i, (away, 1.0), ALONG.into(), &[left]);
    let (a, b) = (rig.vertex(0, &[LEFT]), rig.vertex(1, &[LEFT]));
    let rows = [vec![a, nowhere(1)], vec![a, b, nowhere(0)]];
    let (kept, report, _) = rig.subset(&rows, &[2]);
    assert_eq!(kept.len(), 1);
    assert_eq!(kept[0].len(), 2);
    for vertex in &kept[0] {
        assert_vertex(vertex, &rig.vertex(2, &[LEFT]), 0);
    }
    let expected = EdgeSubsetReport {
        vertices_moved: 2,
        vertices_dropped: 3,
        edges_dropped: 1,
        vertex_places: vec![None, Some(vec![Some(0), Some(1), None])],
    };
    assert_eq!(report, expected);
    assert_eq!(report.edge_rows(), [None, Some(0)]);
    // Put in another order with every image kept, nothing is looked for.
    let (kept, report, _) = rig.subset(&rows, &[2, 1, 0]);
    assert_eq!(kept[0], [EdgeVertex { image: 2, ..a }, nowhere(1)]);
    assert_eq!((report.vertices_moved, report.vertices_dropped), (0, 0));
}

/// A vertex just past its patch's border, on a measured surface, or on a patch
/// at infinity moves to the same place in the other image, and the views a person
/// chooses from have it there alike.
#[test]
fn extrapolated_surface_and_infinite_places_move_too() {
    let offered = |rig: &Rig, vertex: &EdgeVertex, moved: EdgeVertex| {
        let views = views_of(rig, vertex).unwrap();
        let there = views.iter().find(|v| v.view.image == moved.image);
        assert_eq!(there.expect("a view of the place").moved, Some(moved));
    };
    // The left patch ends a twentieth of its width short of the line.
    let mut points = two_sides(&[0, 1]);
    points[0] = pt(ON_LINE[0] - 0.22, ON_LINE[1], 0.0, 0.2);
    let rig = Rig::level(&points, [-0.3, 0.2, 0.5]);
    let vertex = rig.vertex(0, &[LEFT]);
    let options = MeasurementEndpointOptions::default();
    let read = resolve_edge_vertex(&edited(rig.recon.clone()), &vertex, &options).unwrap();
    assert!(read.chosen().is_extrapolated());
    let moved = rig.moved(vertex, &[1, 2]).unwrap();
    assert_vertex(&moved, &rig.vertex(1, &[LEFT]), 0);
    offered(&rig, &vertex, EdgeVertex { image: 1, ..moved });

    // On the relief of a surface, at a texel's centre, where the height is known.
    let mut rig = Rig::level(&two_sides(&[0, 1])[..1], [-0.3, 0.2, 0.5]);
    rig.recon = with_surface(rig.recon, &[Some(ramp())], &[]);
    let (s, t) = (3.0 / 6.0, -1.0 / 6.0);
    let height = 0.14 * 1.5 + 0.1 * 0.5;
    let code = sfmtool_sfmr_format::encode_patch_height(height).unwrap();
    let height = f64::from(sfmtool_sfmr_format::decode_patch_height(code).unwrap());
    let place = surface_place(&rig.recon, 0, s, t, height).coords;
    let left = rig.recon.point_set.points[0].position.coords;
    let on = |i| rig.vertex_on(i, (place, 1.0), ALONG.into(), &[left]);
    let read = resolve_edge_vertex(&edited(rig.recon.clone()), &on(0), &options).unwrap();
    assert_close(read.position().finite().unwrap()[2], place.z, 1e-3, "z");
    assert!(place.z > 0.04, "off the patch's plane: {}", place.z);
    let moved = rig.moved(on(0), &[1, 2]).unwrap();
    offered(&rig, &on(0), EdgeVertex { image: 1, ..moved });
    let expected = on(1);
    assert_eq!(moved.surface_left, expected.surface_left);
    for c in 0..2 {
        assert_close(
            moved.xy[c].into(),
            expected.xy[c].into(),
            0.1,
            "pixel on the surface",
        );
        assert_close(
            moved.tangent_xy[c].into(),
            expected.tangent_xy[c].into(),
            1e-3,
            "tangent on the surface",
        );
    }

    // A raised flat surface seen from both sides: the tangent is the one its own
    // height gives, which the patch's plane does not.
    let raised = pt(0.0, 0.0, 0.0, 1.0);
    let mut rig = Rig::level(&[raised], [-0.6, 0.6, 0.5]);
    let code = sfmtool_sfmr_format::encode_patch_height(0.5).unwrap();
    let height = f64::from(sfmtool_sfmr_format::decode_patch_height(code).unwrap());
    rig.recon = with_surface(rig.recon, &[Some(vec![code; SR * SR])], &[]);
    let place = surface_place(&rig.recon, 0, 0.7, 0.2, height).coords;
    let on = |i| rig.vertex_on(i, (place, 1.0), ALONG.into(), &[place - Vector3::x()]);
    let moved = rig.moved(on(0), &[1, 2]).unwrap();
    offered(&rig, &on(0), EdgeVertex { image: 1, ..moved });
    assert_vertex(&moved, &on(1), 0);

    // The sky behind: the same direction in both.
    let sky = Vector3::new(0.05, 0.02, -1.0).normalize();
    let far = Pt {
        pos: sky.into(),
        w: 0.0,
        u: [0.05, 0.0, 0.0],
        v: [0.0, 0.05, 0.0],
        images: vec![0, 1],
    };
    let rig = Rig::level(&[far], [-0.1, 0.1, 0.5]);
    let on = |i| {
        let at = sky + Vector3::new(0.02, 0.01, 0.0);
        rig.vertex_on(i, (at, 0.0), ALONG.into(), &[sky])
    };
    let moved = rig.moved(on(0), &[1, 2]).unwrap();
    offered(&rig, &on(0), EdgeVertex { image: 1, ..moved });
    assert_vertex(&moved, &on(1), 0);
}
