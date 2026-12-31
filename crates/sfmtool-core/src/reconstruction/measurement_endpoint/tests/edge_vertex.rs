// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The vertex of an edge, read under its side flags, on the fixture of the
//! parent module.
//!
//! The scene is a cliff seen in image 0: a near surface at `z = 0` on the left
//! of an edge through the origin, whose patch ends just short of it, and a far
//! one at `z = -1` on the right, whose patch reaches across it.

use super::*;
use crate::{EdgeAnnotationRow, EdgeAnnotationsData, EdgeVertex};

/// The near patch, ending `0.02` short of the origin: a twentieth of its
/// width.
const NEAR: u32 = 0;
/// The far patch, which holds the pixel of the origin.
const FAR: u32 = 1;

fn cliff() -> Vec<Pt> {
    vec![pt(-0.22, 0.0, 0.0, 0.2), pt(0.5, 0.0, -1.0, 0.5)]
}

/// The vertex of image 0 at the pixel of the origin, on an edge that runs up
/// the image, with a surface on the sides given.
fn vertex(recon: &SfmrReconstruction, left: bool, right: bool) -> EdgeVertex {
    let xy = project(recon, 0, Vector3::zeros(), 1.0).map(|c| c as f32);
    EdgeVertex {
        image: 0,
        xy,
        tangent_xy: [0.0, -1.0],
        surface_left: left,
        surface_right: right,
    }
}

fn read(
    recon: &SfmrReconstruction,
    vertex: &EdgeVertex,
) -> Result<EdgeVertexResolution, EdgeVertexRefusal> {
    let options = MeasurementEndpointOptions::default();
    resolve_edge_vertex(&edited(recon.clone()), vertex, &options)
}

fn picked(resolution: &EdgeVertexResolution, side: EdgeSide) -> Option<u32> {
    resolution.pick(side).map(|c| c.point)
}

/// The refusal of a vertex none of whose flagged sides has a position.
fn no_patch(refusal: EdgeVertexRefusal) -> NoPatchOnFlaggedSides {
    match refusal {
        EdgeVertexRefusal::NoPatchOnFlaggedSides(refused) => *refused,
        other => panic!("{other:?}"),
    }
}

/// A flag keeps the reading to its own side: the near patch, extended, where
/// the rule alone answers with the far one, which holds the pixel.
#[test]
fn one_flag_reads_its_own_side_though_the_other_holds_the_pixel() {
    let recon = scene(&cliff());
    let v = vertex(&recon, true, false);
    let keypoint = |p| pixel_of_texel(&recon, p, 0, 0.0, 0.0)[0];
    assert!(keypoint(NEAR) < f64::from(v.xy[0]) && f64::from(v.xy[0]) < keypoint(FAR));
    let alone = resolve(&edited(recon.clone()), 0, v.xy.map(f64::from)).unwrap();
    assert_eq!(alone.chosen().point, FAR);
    assert!(!alone.chosen().is_extrapolated());

    let found = read(&recon, &v).unwrap();
    assert_eq!(found.chosen_side(), EdgeSide::Left);
    assert_eq!(found.chosen().point, NEAR);
    assert_eq!(
        found.chosen().extrapolated_from,
        Some(ExtrapolatedFrom::PatchPlane)
    );
    assert_close(found.chosen().past_border_patch_widths, 0.05, 1e-4, "past");
    for c in found.position().finite().unwrap() {
        assert_close(c, 0.0, 1e-4, "the origin");
    }
    assert!(found.side(EdgeSide::Right).is_none());
    assert_eq!(found.distance_between_sides(), None);

    let found = read(&recon, &vertex(&recon, false, true)).unwrap();
    assert_eq!(found.chosen_side(), EdgeSide::Right);
    assert_eq!(found.chosen(), alone.chosen());
    assert!(found.side(EdgeSide::Left).is_none());
}

/// Both flags: each side's own pick, how far apart they are, and as the
/// position the one the rule prefers: a patch that holds the pixel before an
/// extended one, and of two that hold it the nearer surface.
#[test]
fn both_flags_read_each_side_and_take_the_one_the_rule_prefers() {
    let recon = scene(&cliff());
    let v = vertex(&recon, true, true);
    let found = read(&recon, &v).unwrap();
    assert_eq!(picked(&found, EdgeSide::Left), Some(NEAR));
    assert_eq!(picked(&found, EdgeSide::Right), Some(FAR));
    assert_eq!(found.chosen_side(), EdgeSide::Right);
    assert_eq!(found.chosen().point, FAR);
    // The ray from the camera at 8·(-sin 0.1, 0, cos 0.1) through the origin
    // goes on for 1 / cos 0.1 to z = -1.
    let behind = 1.0 / f64::cos(0.1);
    assert_close(
        found.distance_between_sides().unwrap(),
        behind,
        1e-3,
        "apart",
    );

    // Nearer the edge, the near patch holds the pixel too, and is in front.
    let mut patches = cliff();
    patches[0] = pt(-0.18, 0.0, 0.0, 0.2);
    let recon = scene(&patches);
    let found = read(&recon, &v).unwrap();
    assert!(found
        .pick(EdgeSide::Right)
        .is_some_and(|c| !c.is_extrapolated()));
    assert_eq!(found.chosen_side(), EdgeSide::Left);
    assert_eq!(found.chosen().point, NEAR);
}

/// With both flags and a patch on one side only, that side gives the position
/// and the other says it has none.
#[test]
fn both_flags_with_one_side_empty_read_the_other() {
    let recon = scene(&cliff()[..1]);
    let found = read(&recon, &vertex(&recon, true, true)).unwrap();
    assert_eq!(found.chosen_side(), EdgeSide::Left);
    assert_eq!(found.chosen().point, NEAR);
    assert!(matches!(
        found.side(EdgeSide::Right),
        Some(Err(EndpointRefusal::NoSquareInReach { nearest: None, .. }))
    ));
    assert_eq!(found.distance_between_sides(), None);
}

/// Where the flagged side has nothing in reach there is no position, and the
/// refusal names the side, how near its nearest patch ends, and what the rule
/// answers without the flags.
#[test]
fn an_empty_side_is_refused_and_names_the_patch_on_the_other() {
    let mut patches = cliff();
    // Ends 0.2 short of the origin: half its width.
    patches[0] = pt(-0.4, 0.0, 0.0, 0.2);
    let recon = scene(&patches);
    let refusal = read(&recon, &vertex(&recon, true, false)).unwrap_err();
    assert_eq!(
        refusal.to_string(),
        "no patch on the left of the edge reaches the pixel (the nearest there ends 0.500 patch \
         widths from it); without the side flags a patch on the right would answer, which holds \
         the pixel; check the vertex's tangent and sides, or use Create Track Here on the \
         flagged side"
    );
    let refused = no_patch(refusal);
    assert!(refused.side(EdgeSide::Right).is_none());
    let unrestricted = refused.unrestricted.unwrap();
    assert_eq!(unrestricted.side, Some(EdgeSide::Right));
    assert_eq!(unrestricted.resolution.chosen().point, FAR);

    // Neither side has one, with or without the flags.
    let recon = scene(&patches[..1]);
    let refusal = read(&recon, &vertex(&recon, true, true)).unwrap_err();
    let said = refusal.to_string();
    assert!(
        said.contains("from it), and no patch on the right of the edge reaches the pixel; check"),
        "{said}"
    );
    assert!(no_patch(refusal).unrestricted.is_err());
}

/// A patch whose keypoint is exactly on the line along the tangent is on
/// neither side, whichever flags are set.
#[test]
fn a_keypoint_on_the_line_is_on_neither_side() {
    let recon = scene(&[pt(0.0, 0.3, 0.0, 0.5)]);
    let keypoint = recon
        .point_set
        .keypoints_xy
        .as_ref()
        .unwrap()
        .row(0)
        .to_vec();
    let v = EdgeVertex {
        // Straight below the keypoint, inside the patch.
        xy: [keypoint[0], keypoint[1] + 8.0],
        ..vertex(&recon, true, true)
    };
    let refusal = read(&recon, &v).unwrap_err();
    assert!(
        refusal
            .to_string()
            .contains("a patch on the line along the tangent would answer"),
        "{refusal}"
    );
    let unrestricted = no_patch(refusal).unrestricted.unwrap();
    assert_eq!(unrestricted.side, None);
    // A line that passes beside the keypoint puts the patch on a side.
    let turned = EdgeVertex {
        tangent_xy: [0.6, -0.8],
        ..v
    };
    assert_eq!(read(&recon, &turned).unwrap().chosen_side(), EdgeSide::Left);
}

/// Reversed, the tangent negated and the flags exchanged, a vertex reads the
/// same place, from the same patch, on the side now named the other way.
#[test]
fn a_reversed_vertex_reads_the_same_place() {
    let recon = scene(&cliff());
    let v = vertex(&recon, true, false);
    let reversed = EdgeVertex {
        tangent_xy: v.tangent_xy.map(|c| -c),
        surface_left: v.surface_right,
        surface_right: v.surface_left,
        ..v
    };
    let (a, b) = (read(&recon, &v).unwrap(), read(&recon, &reversed).unwrap());
    assert_eq!(a.chosen(), b.chosen());
    assert_eq!(
        (a.chosen_side(), b.chosen_side()),
        (EdgeSide::Left, EdgeSide::Right)
    );
}

/// With no keypoint stored, a square is centred on its point, and the pixel
/// the point projects to gives its side.
#[test]
fn a_patch_with_no_keypoint_is_on_the_side_its_point_projects_to() {
    let mut recon = scene(&cliff());
    recon.point_set.keypoints_xy = None;
    let found = read(&recon, &vertex(&recon, true, true)).unwrap();
    assert_eq!(picked(&found, EdgeSide::Left), Some(NEAR));
    assert_eq!(picked(&found, EdgeSide::Right), Some(FAR));
}

/// On a panorama a side is read across the seam: a patch at the image's far
/// edge is beside a vertex at the near one.
#[test]
fn a_side_is_read_across_a_panoramas_seam() {
    let mut recon = scene(&cliff());
    recon.image_set.cameras[0].model = CameraModel::Equirectangular;
    // Image 0 turned about, so the origin is behind it, on the seam.
    let about = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), std::f64::consts::PI - 1e-3);
    let image = &mut recon.image_set.images[0];
    image.quaternion_wxyz = about * image.quaternion_wxyz;
    image.translation_xyz = about * image.translation_xyz;
    let keypoints: Vec<[f64; 2]> = [Vector3::new(-0.22, 0.0, 0.0), Vector3::new(0.5, 0.0, -1.0)]
        .into_iter()
        .map(|x| project(&recon, 0, x, 1.0))
        .collect();
    let stored = recon.point_set.keypoints_xy.as_mut().unwrap();
    for (p, xy) in keypoints.iter().enumerate() {
        stored[[2 * p, 0]] = xy[0] as f32;
        stored[[2 * p, 1]] = xy[1] as f32;
    }
    let apart = (keypoints[0][0] - keypoints[1][0]).abs();
    assert!(apart > f64::from(IMG_W) / 2.0, "the seam is between them");
    let found = read(&recon, &vertex(&recon, true, true)).unwrap();
    assert_eq!(picked(&found, EdgeSide::Left), Some(NEAR));
    assert_eq!(picked(&found, EdgeSide::Right), Some(FAR));
}

/// A side whose patch is at infinity reads a direction, and there is no
/// distance between it and the other side.
#[test]
fn a_side_at_infinity_has_a_direction_and_no_distance() {
    let recon = scene(&cliff());
    let v = vertex(&recon, true, true);
    let centre = recon.image_set.images[0].camera_center().coords;
    let ahead = (-centre).normalize();
    let sky = Pt {
        pos: (ahead + Vector3::new(0.02, 0.0, 0.0)).normalize().into(),
        w: 0.0,
        u: [0.05, 0.0, 0.0],
        v: [0.0, 0.05, 0.0],
        images: vec![0],
    };
    let mut patches = cliff();
    patches[1] = sky;
    let recon = scene(&patches);
    let found = read(&recon, &v).unwrap();
    assert_eq!(picked(&found, EdgeSide::Left), Some(NEAR));
    let far = found.pick(EdgeSide::Right).unwrap();
    assert!(matches!(far.position, EndpointPosition::AtInfinity { .. }));
    assert_eq!(found.distance_between_sides(), None);
}

/// A vertex that names no side, and a pixel the rule refuses whatever the
/// side, are refused as such.
#[test]
fn a_vertex_with_no_side_and_a_pixel_with_no_ray_are_refused() {
    let recon = scene(&cliff());
    let v = vertex(&recon, true, true);
    for tangent_xy in [[0.0, 0.0], [f32::NAN, 1.0], [f32::INFINITY, 0.0]] {
        let refusal = read(&recon, &EdgeVertex { tangent_xy, ..v }).unwrap_err();
        assert!(
            refusal.to_string().contains("is not a direction"),
            "{refusal}"
        );
    }
    let refusal = read(&recon, &vertex(&recon, false, false)).unwrap_err();
    assert_eq!(refusal, EdgeVertexRefusal::NoSideFlagged);

    let outside = read(
        &recon,
        &EdgeVertex {
            xy: [-1.0, 5.0],
            ..v
        },
    )
    .unwrap_err();
    let missing = read(&recon, &EdgeVertex { image: 9, ..v }).unwrap_err();
    let unobserved = read(&recon, &EdgeVertex { image: 2, ..v }).unwrap_err();
    let options = MeasurementEndpointOptions {
        max_past_border_patch_widths: -1.0,
        ..Default::default()
    };
    let limit = resolve_edge_vertex(&edited(recon), &v, &options).unwrap_err();
    use EdgeVertexRefusal::Pixel;
    use EndpointRefusal as E;
    assert!(
        matches!(outside, Pixel(E::PixelOutsideImage { .. })),
        "{outside:?}"
    );
    assert!(
        matches!(missing, Pixel(E::NoSuchImage { image: 9, .. })),
        "{missing:?}"
    );
    assert!(
        matches!(unobserved, Pixel(E::NoObservations { image: 2 })),
        "{unobserved:?}"
    );
    assert!(
        matches!(limit, Pixel(E::InvalidPastBorderLimit { .. })),
        "{limit:?}"
    );
}

/// The stored edges are read vertex by vertex in stored order, each as it is
/// by itself.
#[test]
fn the_stored_edges_read_as_their_vertices_do() {
    let mut recon = scene(&cliff());
    let options = MeasurementEndpointOptions::default();
    assert!(resolve_edge_annotations(&edited(recon.clone()), &options).is_empty());
    let [left, right, both] = [(true, false), (false, true), (true, true)]
        .map(|(left, right)| vertex(&recon, left, right));
    let elsewhere = EdgeVertex { image: 2, ..both };
    let rows = [vec![left, elsewhere], vec![right, both, left]].map(|vertices| EdgeAnnotationRow {
        vertices,
        label: "rim".into(),
    });
    recon.image_set.annotations.edge = Some(EdgeAnnotationsData::from_rows(&rows));
    let read_all = resolve_edge_annotations(&edited(recon.clone()), &options);
    let one_by_one: Vec<Vec<_>> = rows
        .iter()
        .map(|row| row.vertices.iter().map(|v| read(&recon, v)).collect())
        .collect();
    assert_eq!(read_all, one_by_one);
    assert!(read_all[0][1].is_err() && read_all[1][1].is_ok());
}
