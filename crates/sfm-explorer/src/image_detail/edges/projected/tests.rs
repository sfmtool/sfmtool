// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! What one image shows of an edge's vertices and lines of other images, on
//! positions given by hand, against each place on a line projected on its own.

use sfmtool_core::camera::{RollingShutter, RollingShutterScanlines};
use sfmtool_core::CameraModel;

use super::*;

/// The image the edges are seen in.
const HERE: u32 = 0;

/// A camera of `model`, 640 x 480, at the origin looking down -Z.
fn view(model: CameraModel, rates: Option<[f64; 3]>) -> View {
    let camera = CameraIntrinsics {
        model,
        width: 640,
        height: 480,
        rolling_shutter: rates.map(|rates| RollingShutter {
            scanlines: RollingShutterScanlines::Rows,
            rates,
        }),
    };
    View {
        image: HERE,
        reach: reach_of(&camera),
        camera,
        cam_from_world: RigidTransform::identity(),
        size: [640.0, 480.0],
    }
}

fn pinhole() -> CameraModel {
    CameraModel::SimplePinhole {
        focal_length: 500.0,
        principal_point_x: 320.0,
        principal_point_y: 240.0,
    }
}

/// The pinhole's lens in the model a rolling shutter is applied with.
fn spline_pinhole() -> CameraModel {
    CameraModel::SfmtoolPinhole {
        focal_length: 500.0,
        principal_point_x: 320.0,
        principal_point_y: 240.0,
        bspline_rho_max: 0.8,
        bspline: vec![0.0; 4],
    }
}

fn fisheye() -> CameraModel {
    CameraModel::SimpleRadialFisheye {
        focal_length: 200.0,
        principal_point_x: 320.0,
        principal_point_y: 240.0,
        radial_distortion_k1: -0.02,
    }
}

/// A vertex at `pixel` of `image` with the homogeneous position `(xyz, w)`.
fn placed(image: u32, pixel: [f64; 2], position: Option<([f64; 3], f64)>) -> PlacedVertex {
    PlacedVertex {
        vertex: EdgeVertex {
            image,
            xy: pixel.map(|v| v as f32),
            tangent_xy: [1.0, 0.0],
            surface_left: true,
            surface_right: false,
        },
        pixel,
        position: position.map(|(xyz, w)| (xyz.into(), w)),
    }
}

/// A vertex of another image at `xyz`.
fn other(xyz: [f64; 3]) -> PlacedVertex {
    placed(1, [0.0; 2], Some((xyz, 1.0)))
}

/// The whole of the edge with `vertices` in `view`.
fn all(view: &View, vertices: &[PlacedVertex]) -> ProjectedEdge {
    view.edge(0, vertices, 0..vertices.len())
        .expect("something is drawn")
}

/// Where the place a fraction `t` of the way from `a` to `b` lands in `view`.
fn place(view: &View, a: [f64; 3], b: [f64; 3], t: f64) -> Option<[f64; 2]> {
    let (a, b) = (Vector3::from(a), Vector3::from(b));
    view.project(a * (1.0 - t) + b * t)
}

/// How far `p` is from the nearest of `runs`.
fn distance_to(runs: &[Vec<[f64; 2]>], p: [f64; 2]) -> f64 {
    let chords = runs.iter().flat_map(|run| run.windows(2));
    chords
        .map(|c| distance_to_chord(p, c[0], c[1]))
        .fold(f64::INFINITY, f64::min)
}

/// Through a fisheye lens and through a rolling shutter the line is the curve
/// the segment is seen as, many pixels off the straight line between its ends;
/// through a pinhole it is that straight line, in two points.
#[test]
fn a_line_is_the_curve_the_lens_makes_of_the_segment() {
    let (a, b) = ([-3.0, 2.0, -2.0], [3.0, 1.0, -2.5]);
    // The pinhole's field is narrower, so its segment is nearer the axis.
    for (view, scale, least) in [
        (view(fisheye(), None), 1.0, 20.0),
        (view(spline_pinhole(), Some([0.0, 0.0, 0.3])), 0.35, 4.0),
        (view(pinhole(), None), 0.35, 0.0),
    ] {
        let [a, b] = [a, b].map(|[x, y, z]| [x * scale, y * scale, z]);
        let edge = all(&view, &[other(a), other(b)]);
        let runs = &edge.lines[0].runs;
        assert_eq!(runs.len(), 1);
        let ends = [edge.vertices[0].pixel, edge.vertices[1].pixel];
        assert_eq!([runs[0][0], *runs[0].last().unwrap()], ends);
        let mut off_chord = 0.0_f64;
        for i in 0..=400 {
            let p = place(&view, a, b, f64::from(i) / 400.0).unwrap();
            assert!(distance_to(runs, p) < 0.15, "{p:?} is off the line");
            off_chord = off_chord.max(distance_to_chord(p, ends[0], ends[1]));
        }
        if least == 0.0 {
            assert_eq!(runs[0].len(), 2);
            assert!(off_chord < 1e-6);
        } else {
            assert!(off_chord > least, "test setup: {off_chord}");
        }
    }
}

/// A line to a vertex behind the camera goes to the border of the photograph,
/// where the segment leaves it, and that vertex is not drawn; so does one to a
/// vertex in front and outside the photograph. One between two vertices outside
/// it crosses it from border to border, and one wholly outside is not drawn.
#[test]
fn a_line_is_cut_off_at_the_border_of_the_photograph() {
    let view = view(pinhole(), None);
    let seen = [0.0, 0.0, -5.0];
    for (hidden, projects) in [([4.0, 0.0, 5.0], false), ([9.0, 0.0, -5.0], true)] {
        let edge = all(&view, &[other(seen), other(hidden)]);
        assert_eq!(edge.vertices.len(), 1);
        assert_eq!(edge.vertices[0].index, 0);
        assert_eq!(edge.lines[0].ends[1].is_some(), projects);
        let run = edge.lines[0].runs.concat();
        assert_eq!(run[0], [320.0, 240.0]);
        let end = run.last().unwrap();
        assert!((end[0] - 640.0).abs() < 1e-9 && (end[1] - 240.0).abs() < 1e-9);
    }
    let across = all(&view, &[other([-9.0, 0.0, -5.0]), other([9.0, 0.0, -5.0])]);
    assert!(across.vertices.is_empty());
    assert_eq!(across.lines[0].runs, [[[0.0, 240.0], [640.0, 240.0]]]);
    let outside = [other([-9.0, 9.0, -5.0]), other([9.0, 9.0, -5.0])];
    assert_eq!(view.edge(0, &outside, 0..2), None);
}

/// A ray straight away from where a fisheye looks is at no place in the picture,
/// though the lens model gives the middle of it: a vertex there is not drawn, and a
/// line that runs through there or close by, between two vertices outside the
/// photograph, leaves no chord across it. So for a lens model that folds back: what
/// is past the fold is not drawn, and a line stops there.
#[test]
fn nothing_behind_a_fisheye_is_drawn_in_the_picture() {
    let behind = [0.0, 0.0, 5.0];
    let mut folded = fisheye();
    if let CameraModel::SimpleRadialFisheye {
        radial_distortion_k1: k1,
        ..
    } = &mut folded
    {
        *k1 = -0.1;
    }
    let (wide, folded) = (view(fisheye(), None), view(folded, None));
    assert_eq!(wide.edge(0, &[other(behind), other(behind)], 0..2), None);
    for off in [0.0, 1e-9, 1e-4, 1e-3, 3e-3, 1e-2, 0.1] {
        let ends = [other([-1.0, off, 5.0]), other([1.3, off, 5.0])];
        assert_eq!(wide.edge(0, &ends, 0..2), None, "{off} off the axis");
        assert_eq!(folded.edge(0, &ends, 0..2), None, "{off} off the axis");
    }
    // It folds at 104.6 degrees, 243 pixels out, and puts 150 degrees at 165.
    let [near, past] = [60.0_f64, 150.0].map(|deg| {
        let (sin, cos) = deg.to_radians().sin_cos();
        [sin, 0.0, -cos]
    });
    let edge = all(&folded, &[other(near), other(past)]);
    assert_eq!(edge.vertices.len(), 1);
    let end = edge.lines[0].runs.concat().last().unwrap()[0];
    assert!((end - (320.0 + 243.4)).abs() < 1.0, "ends at {end}");
}

/// A line that passes close by the camera turns through most of its angle in a
/// small part of its length, and is still the curve the segment is seen as: in
/// front it crosses the picture, and close to straight behind a fisheye it goes
/// round the outside of the picture and leaves nothing across it.
#[test]
fn a_line_close_by_the_camera_is_the_curve_it_is_seen_as() {
    // The corners of the picture are 176 degrees off the axis, so the line round
    // straight behind is just outside it and a chord of that curve is not.
    let wide = CameraModel::SimpleFisheye {
        focal_length: 130.0,
        principal_point_x: 320.0,
        principal_point_y: 240.0,
    };
    let view = view(wide, None);
    for (z, off) in [
        (-0.01, 0.0),
        (-0.01, 1e-3),
        (0.01, 0.0),
        (0.01, 1e-5),
        (0.01, 5e-5),
        (0.03, 1e-4),
        (0.1, 4e-4),
        (0.1, 2e-3),
        (0.0, 0.02),
    ] {
        let (a, b) = ([-1.0, 0.3 + off, z], [1.2, -0.36 + off, z]);
        let edge = all(&view, &[other(a), other(b)]);
        let (from, to) = (Vector3::from(a).normalize(), Vector3::from(b).normalize());
        // The curve, evenly spread over the angle between the two.
        let angle = from.angle(&to);
        let curve: Vec<_> = (0..=20_000)
            .filter_map(|i| {
                let s = f64::from(i) / 20_000.0 * angle;
                view.project(from * (angle - s).sin() + to * s.sin())
            })
            .collect();
        let runs = &edge.lines[0].runs;
        for chord in runs.iter().flat_map(|run| run.windows(2)) {
            let middle = [0, 1].map(|k| 0.5 * (chord[0][k] + chord[1][k]));
            let near = curve
                .iter()
                .map(|p| (p[0] - middle[0]).hypot(p[1] - middle[1]));
            let near = near.fold(f64::INFINITY, f64::min);
            assert!(near < 0.5, "{z}, {off}: {middle:?} is {near} off the curve");
        }
        for p in curve.iter().step_by(50).filter(|p| view.holds(**p)) {
            let near = distance_to(runs, *p);
            assert!(near < 1.0, "{z}, {off}: {p:?} is {near} off the line");
        }
    }
}

/// With a rolling shutter a line to a vertex behind the camera leaves the
/// photograph once and is not drawn again on the other side of the middle, where
/// the shutter's step puts what is nearly at a right angle to the view.
#[test]
fn a_rolling_shutter_brings_no_line_back_into_the_photograph() {
    for rate in [0.003, 0.02, 0.1] {
        let view = view(spline_pinhole(), Some([0.0, rate, 0.0]));
        // Along this diagonal the step is against the distance from the middle.
        let far = [4.0, 3.0, -0.2];
        let core = view.camera.ray_to_pixel(far).unwrap();
        assert!(rate < 0.02 || core.0 < 320.0, "test setup: {core:?}");
        assert!(view.edge(0, &[other(far), other(far)], 0..2).is_none());
        let edge = all(&view, &[other([0.1, 0.075, -5.0]), other([4.0, 3.0, 5.0])]);
        assert_eq!(edge.vertices.len(), 1);
        for pixel in edge.lines[0].runs.concat() {
            assert!(pixel[0] > 320.0, "{rate}: {pixel:?}");
        }
        let end = *edge.lines[0].runs.concat().last().unwrap();
        assert!(end[0] > 639.9 || end[1] < 0.1, "{rate}: ends at {end:?}");
    }
}

/// A vertex at infinity is drawn where its direction projects, and the line to
/// it is the one to a point very far along that direction. One behind the
/// camera is not drawn.
#[test]
fn a_vertex_at_infinity_is_drawn_where_its_direction_projects() {
    let view = view(fisheye(), None);
    let direction = [0.6, 0.1, -0.79];
    let near = [-1.0, -1.0, -3.0];
    let at_infinity = |xyz| placed(1, [0.0; 2], Some((xyz, 0.0)));
    let edge = all(&view, &[other(near), at_infinity(direction)]);
    assert_eq!(
        edge.vertices[1].pixel,
        view.project(direction.into()).unwrap()
    );
    let far = direction.map(|v| v * 1e7);
    for i in 0..=100 {
        // Evenly spread over the angle between the two.
        let t = f64::from(i) / 100.0;
        let p = place(&view, near, far, t / (t + (1.0 - t) * 1e7)).unwrap();
        assert!(distance_to(&edge.lines[0].runs, p) < 0.15, "{p:?}");
    }
    let behind = all(&view, &[other(near), at_infinity([0.3, 0.0, 1.0])]);
    assert_eq!(behind.vertices.len(), 1);
}

/// On a panorama a line across the seam is drawn at both borders and not across
/// the photograph.
#[test]
fn a_line_on_a_panorama_crosses_the_seam() {
    let view = View {
        size: [640.0, 320.0],
        camera: CameraIntrinsics {
            model: CameraModel::Equirectangular,
            width: 640,
            height: 320,
            rolling_shutter: None,
        },
        ..view(pinhole(), None)
    };
    let edge = all(&view, &[other([-0.5, 0.0, 2.0]), other([0.5, 1.0, 2.0])]);
    assert_eq!(edge.vertices.len(), 2);
    let runs = &edge.lines[0].runs;
    let xs = |want: f64| {
        let pixels = runs.iter().flatten();
        pixels.filter(move |p| (p[0] - want).abs() < 1e-6).count()
    };
    assert!(xs(0.0) > 0 && xs(640.0) > 0, "{runs:?}");
    for chord in runs.iter().flat_map(|run| run.windows(2)) {
        assert!((chord[0][0] - chord[1][0]).abs() < 100.0, "{chord:?}");
    }
}

/// A line ends on the mark of a vertex of the image itself, which is its pixel
/// and not where its position projects, and keeps the lens's curve; where that
/// vertex has no position the line is straight to where the other is drawn. A
/// vertex of another image with no position breaks the line on both sides, and a
/// line between two of the image's own is not this module's.
#[test]
fn a_line_ends_on_the_marks_it_joins() {
    let view = view(fisheye(), None);
    let (a, b) = ([-3.0, 2.0, -2.0], [3.0, 1.0, -2.5]);
    let projected = view.project(a.into()).unwrap();
    let pixel = [projected[0] + 3.0, projected[1] - 2.0];
    let edge = all(&view, &[placed(HERE, pixel, Some((a, 1.0))), other(b)]);
    assert_eq!(edge.vertices.len(), 1);
    let runs = &edge.lines[0].runs;
    assert!(distance_to_chord(pixel, runs[0][0], runs[0][0]) < 1e-9);
    assert_eq!(runs[0].last(), Some(&edge.vertices[0].pixel));
    let middle = place(&view, a, b, 0.5).unwrap();
    let off = distance_to(runs, middle);
    assert!(off < 3.7, "off the curve by {off}");

    let edge = all(&view, &[placed(HERE, pixel, None), other(b)]);
    assert_eq!(edge.lines[0].runs, [[pixel, edge.vertices[0].pixel]]);

    let lost = placed(1, [5.0, 5.0], None);
    let edge = all(&view, &[other(a), lost, other(b), other(a)]);
    let firsts: Vec<_> = edge.lines.iter().map(|line| line.first).collect();
    assert_eq!(firsts, [2]);
    let own = |xyz| placed(HERE, [9.0, 9.0], Some((xyz, 1.0)));
    assert_eq!(view.edge(0, &[own(a), own(b)], 0..2), None);
}

/// The rows of a file can hold anything finite: a position at the camera's
/// centre and one of no direction draw nothing and do not panic.
#[test]
fn a_position_with_no_ray_is_not_drawn() {
    let view = view(pinhole(), None);
    let none = placed(1, [0.0; 2], Some(([0.0; 3], 0.0)));
    assert_eq!(view.edge(0, &[other([0.0; 3]), none], 0..2), None);
}
