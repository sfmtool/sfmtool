// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The cells-to-surface rules on synthetic readings, and the visibility bits
//! on a stated surface, with no render.

use nalgebra::{Matrix3, Point3};

use super::super::cells::mask_of;
use super::super::MaskedPlaneNormalOptions;
use super::*;
use crate::camera::image::ImageU8;
use crate::camera::{CameraIntrinsics, CameraModel, TiledPhotograph};
use crate::geometry::{RigidTransform, RotQuaternion};

/// The read square's samples a side: 11 cells of 8 samples, half a cell
/// apart.
const SIDE: usize = 48;

/// The cell grid of a patch of half-extent 1 read over 3 half-extents.
fn grid() -> CellGrid {
    CellGrid::new(
        SIDE,
        6.0 / SIDE as f64,
        1.0,
        1.0,
        &MaskedPlaneNormalOptions::default(),
    )
}

/// A reading whose cells hold `classes` at `heights` (half-extents), each
/// with height σ 0.02, its shift measured in the first `measuring[k]` of two
/// other views with information along both axes and no residual, read with
/// views at most 45° from the plane.
fn reading(classes: Vec<Class>, heights: Vec<f64>, measuring: Vec<usize>) -> SurfaceCells {
    let grid = grid();
    let n = grid.cells();
    let mask = mask_of(&classes, &grid);
    SurfaceCells {
        grid,
        plane: CommonPlane {
            point: Vector3::zeros(),
            normal: Vector3::z(),
            x_axis: Vector3::x(),
            y_axis: Vector3::y(),
            spacing: grid.spacing,
        },
        max_angle_deg: 45.0,
        slot_images: vec![1, 2],
        analysis: Analysis {
            ok: (0..2)
                .map(|slot| (0..n).map(|k| slot < measuring[k]).collect())
                .collect(),
            residual: vec![vec![[0.0; 2]; n]; 2],
            information: vec![vec![[1.0, 0.0, 1.0]; n]; 2],
            parallax: vec![vec![[0.0; 2]; n]; 2],
            scale: 1.0,
            height: heights,
            sigma: vec![0.02; n],
            classes,
            mask,
            in_patch: vec![false; n],
            zncc_at_plane: vec![f64::NAN; n],
        },
        max_chi2: 4.0,
    }
}

/// The cells of a region two cells wide inside the read square, enclosed by
/// the cells around it.
fn enclosed_region() -> Vec<usize> {
    let g = grid().per_side;
    vec![3 * g + 3, 3 * g + 4]
}

/// A plane of members at height 0 with the cells of `region` given `class`
/// at `height`.
fn plane_with(region: &[usize], class: Class, height: f64, measuring: usize) -> SurfaceCells {
    let n = grid().cells();
    let mut classes = vec![Class::Member; n];
    let mut heights = vec![0.0; n];
    let mut views = vec![2; n];
    for &k in region {
        classes[k] = class;
        heights[k] = height;
        views[k] = measuring;
    }
    reading(classes, heights, views)
}

#[test]
fn an_enclosed_region_is_included_unless_it_holds_an_occluder() {
    let region = enclosed_region();
    // Cells with no one height, which say nothing about an occluder: filled
    // from the plane around them and included.
    let cells = plane_with(&region, Class::NoHeight, f64::NAN, 2);
    let surface = cells.cell_surface();
    for &k in &region {
        assert!(!cells.analysis.mask[k], "the mask leaves the region out");
        assert!(surface.included[k], "cell {k} is filled and included");
        assert!(surface.height[k].abs() < 1e-9, "{}", surface.height[k]);
    }
    assert!(surface.included.iter().all(|&i| i));

    // Off the plane by 1.5 half-extents, past the continuity bound, and
    // measured by two views: an occluder, left out.
    let cells = plane_with(&region, Class::Off, 1.5, 2);
    let surface = cells.cell_surface();
    for &k in &region {
        assert!(!surface.included[k], "cell {k} is an occluder");
    }
    assert_eq!(
        surface.included.iter().filter(|&&i| !i).count(),
        region.len()
    );

    // The same cells measured by one view only are not evidence enough.
    let cells = plane_with(&region, Class::Off, 1.5, 1);
    let surface = cells.cell_surface();
    for &k in &region {
        assert!(surface.included[k], "cell {k} is filled and included");
        assert!(surface.height[k].abs() < 1e-9, "{}", surface.height[k]);
    }

    // A region on the read square's edge is not enclosed, and stays out.
    let g = grid().per_side;
    let edge = [5 * g, 5 * g + 1];
    let cells = plane_with(&edge, Class::NoHeight, f64::NAN, 2);
    let surface = cells.cell_surface();
    for k in edge {
        assert!(!surface.included[k], "cell {k} is on the edge");
    }
}

#[test]
fn a_member_within_its_noise_of_the_local_plane_is_taken_onto_it() {
    // One member 1.5σ off a plane of members, and one 10σ off it: the first
    // reads 0, the second keeps its height less the garrote's shrink.
    let n = grid().cells();
    let g = grid().per_side;
    let (near, far) = (2 * g + 2, 8 * g + 8);
    let mut heights = vec![0.0; n];
    heights[near] = 0.03;
    heights[far] = 0.2;
    let cells = reading(vec![Class::Member; n], heights, vec![2; n]);
    let surface = cells.cell_surface();
    assert!(
        surface.height[near].abs() < 1e-9,
        "{}",
        surface.height[near]
    );
    let t = SHRINK_SIGMAS * 0.02;
    let expected = 0.2 * (1.0 - (t / 0.2) * (t / 0.2));
    assert!(
        (surface.height[far] - expected).abs() < 1e-6,
        "{} against {expected}",
        surface.height[far]
    );
}

#[test]
fn a_surface_with_no_centre_texel_or_none_at_all_is_not_measured() {
    let n = grid().cells();
    let g = grid().per_side;
    let patch_frame = OrientedPatch::new(Point3::origin(), Vector3::x(), Vector3::y(), [1.0, 1.0]);
    // Off cells over the middle of the patch's square, more than the
    // continuity bound from the plane of members around them and measured
    // in two views, are an occluder over the centre.
    let mut classes = vec![Class::Member; n];
    let mut heights = vec![0.0; n];
    for row in 4..7 {
        for col in 4..7 {
            classes[row * g + col] = Class::Off;
            heights[row * g + col] = 1.5;
        }
    }
    let cells = reading(classes, heights, vec![2; n]);
    let surface = cells.cell_surface();
    let centre = cells.centre_plane(&surface);
    assert!(matches!(
        cells.heights(&surface, centre, &patch_frame, 8).err(),
        Some(NoSurface::CentreExcluded)
    ));
    // No member at all: no mask and nothing to fill from.
    let cells = reading(vec![Class::Unseen; n], vec![f64::NAN; n], vec![0; n]);
    let surface = cells.cell_surface();
    assert!(matches!(
        cells.heights(&surface, None, &patch_frame, 8).err(),
        Some(NoSurface::NothingIncluded)
    ));
}

#[test]
fn a_plane_reads_flat_with_its_centre_at_zero() {
    let n = grid().cells();
    let cells = reading(vec![Class::Member; n], vec![0.0; n], vec![2; n]);
    let surface = cells.cell_surface();
    let centre = cells.centre_plane(&surface).expect("a centre plane");
    assert!((centre.normal - Vector3::z()).norm() < 1e-9);
    // A frame raised 0.1 half-extents above the plane: the heights are zeroed
    // on the plane's centre, so they read 0, not -0.1.
    let patch_frame = OrientedPatch::new(
        Point3::new(0.0, 0.0, 0.1),
        Vector3::x(),
        Vector3::y(),
        [1.0, 1.0],
    );
    let heights = cells
        .heights(&surface, Some(centre), &patch_frame, 8)
        .expect("a measured surface");
    assert!(heights.codes.iter().all(|&c| c == 0), "{:?}", heights.codes);
}

#[test]
fn the_centre_texels_read_zero_where_the_centre_plane_passes_below_them() {
    // One member at the centre 0.2 half-extents (10σ) above a plane of
    // members: the robust centre plane barely follows it, so the centre
    // texels, read off the raised cell, hold far more than the plane's
    // height there. The bump takes that out at the centre and leaves the
    // square's corners on the plane.
    let n = grid().cells();
    let g = grid().per_side;
    let mut heights = vec![0.0; n];
    heights[5 * g + 5] = 0.2;
    let cells = reading(vec![Class::Member; n], heights, vec![2; n]);
    let surface = cells.cell_surface();
    let centre = cells.centre_plane(&surface).expect("a centre plane");
    assert!(centre.height.abs() < 0.05, "{}", centre.height);
    let patch_frame = OrientedPatch::new(Point3::origin(), Vector3::x(), Vector3::y(), [1.0, 1.0]);
    const R: usize = 8;
    let heights = cells
        .heights(&surface, Some(centre), &patch_frame, R)
        .expect("a measured surface");
    let at =
        |(y, x): (usize, usize)| f64::from(decode_patch_height(heights.codes[y * R + x]).unwrap());
    let centre_texels = centre_texels(R);
    let mean = centre_texels.iter().map(|&t| at(t)).sum::<f64>() / centre_texels.len() as f64;
    assert!(mean.abs() < 0.002, "the centre texels' mean is {mean}");
    for corner in [(0, 0), (0, R - 1), (R - 1, 0), (R - 1, R - 1)] {
        assert!(at(corner).abs() < 0.03, "{corner:?}: {}", at(corner));
    }
}

const PHOTO: u32 = 64;

/// A pinhole of 64 px with a field of view of about 116°.
fn camera() -> CameraIntrinsics {
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: 20.0,
            focal_length_y: 20.0,
            principal_point_x: f64::from(PHOTO) / 2.0,
            principal_point_y: f64::from(PHOTO) / 2.0,
        },
        width: PHOTO,
        height: PHOTO,
        rolling_shutter: None,
    }
}

/// The pose of a camera at `centre` looking at the origin.
fn looking_at_origin(centre: [f64; 3]) -> RigidTransform {
    let centre = Vector3::from(centre);
    let forward = -centre.normalize();
    let hint = if forward.y.abs() < 0.9 {
        -Vector3::y()
    } else {
        Vector3::x()
    };
    let up = (hint - forward * hint.dot(&forward)).normalize();
    let back = -forward;
    let right = up.cross(&back);
    let r = Matrix3::from_rows(&[right.transpose(), up.transpose(), back.transpose()]);
    RigidTransform {
        rotation: RotQuaternion::from_rotation_matrix(r),
        translation: -(r * centre),
    }
}

/// A patch of 8 texels a side on the plane `z = 0`, its normal `+z`, half
/// of it a step raised 0.9 half-extents (the texels of columns 5 to 7) and
/// its texel `(0, 0)` excluded.
fn stepped() -> SurfaceHeights {
    const R: usize = 8;
    let patch_frame = OrientedPatch::new(Point3::origin(), Vector3::x(), Vector3::y(), [1.0, 1.0]);
    let codes: Vec<i8> = (0..R * R)
        .map(|i| match (i % R, i / R) {
            (0, 0) => PATCH_HEIGHT_EXCLUDED,
            (x, _) if x >= 5 => encode_patch_height(0.9).unwrap(),
            _ => 0,
        })
        .collect();
    let world = codes
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let s = (2 * (i % R) + 1) as f64 / R as f64 - 1.0;
            let t = 1.0 - (2 * (i / R) + 1) as f64 / R as f64;
            let h = decode_patch_height(c).map_or(0.0, f64::from);
            Vector3::new(s, t, h)
        })
        .collect();
    SurfaceHeights {
        patch_frame,
        r: R,
        codes,
        world,
        cell: vec![0; R * R],
    }
}

#[test]
fn a_texel_the_surface_hides_from_a_camera_gets_no_bit_and_an_excluded_one_none() {
    let n = grid().cells();
    let cells = reading(vec![Class::Member; n], vec![0.0; n], vec![2; n]);
    let surface = cells.cell_surface();
    let heights = stepped();
    let r = heights.r;
    let photograph = TiledPhotograph::from_image(ImageU8::new(PHOTO, PHOTO, 1, vec![0; 4096]));
    let camera = camera();
    let row = |centre: [f64; 3]| {
        let pose = looking_at_origin(centre);
        let view = ProjectedImage {
            camera: &camera,
            cam_from_world: &pose,
            source: &photograph,
        };
        cells.visibility_row(&surface, &heights, &view, None)
    };
    let included: Vec<bool> = heights
        .codes
        .iter()
        .map(|&c| c != PATCH_HEIGHT_EXCLUDED)
        .collect();

    // From straight above, every included texel and no excluded one.
    assert_eq!(row([0.0, 0.0, 3.0]), included);
    // From low on the step's side, the step hides the low texels near it
    // and none of its own; from the other side it hides nothing.
    let low = row([3.0, 0.0, 1.0]);
    for i in 0..r * r {
        let x = i % r;
        if !included[i] {
            assert!(!low[i], "texel {i} is excluded");
        } else if x >= 5 {
            assert!(low[i], "texel {i} is on the step");
        } else if x >= 2 {
            assert!(!low[i], "texel {i} is under the step's line of sight");
        }
    }
    assert_eq!(row([-3.0, 0.0, 1.0]), included);
    // A camera behind the frame sees none of it.
    assert!(row([0.0, 0.0, -3.0]).iter().all(|&b| !b));
}

#[test]
fn a_view_strongly_against_a_cell_loses_its_bits_there_and_a_missing_match_does_not() {
    let n = grid().cells();
    let mut cells = reading(vec![Class::Member; n], vec![0.0; n], vec![2; n]);
    let k = 5 * grid().per_side + 5;
    // View 0 measured a shift of 3 samples at cell `k`, with unit
    // information along both axes: a χ² of 9 over two degrees of freedom,
    // 4.5, over the bar of 4 but under four times it.
    cells.analysis.residual[0][k] = [3.0, 0.0];
    let surface = cells.cell_surface();
    assert!(!cells.strongly_against(&surface, 0, k));
    // A shift of 6 samples: 36 over two, 18, over four times the bar.
    cells.analysis.residual[0][k] = [6.0, 0.0];
    assert!(cells.strongly_against(&surface, 0, k));
    // No match found there is no evidence, whatever the residual says.
    cells.analysis.ok[0][k] = false;
    assert!(!cells.strongly_against(&surface, 0, k));
}

#[test]
fn the_stored_bitmaps_reference_is_not_judged_by_its_measured_shift() {
    let n = grid().cells();
    let mut cells = reading(vec![Class::Member; n], vec![0.0; n], vec![2; n]);
    // The view of image 1 measured a shift strongly against the surface at
    // cell 0, the cell every texel of `stepped` is read at.
    cells.analysis.residual[0][0] = [6.0, 0.0];
    let surface = cells.cell_surface();
    let photograph = TiledPhotograph::from_image(ImageU8::new(PHOTO, PHOTO, 1, vec![0; 4096]));
    let camera = camera();
    let pose = looking_at_origin([0.0, 0.0, 3.0]);
    let views = vec![
        ProjectedImage {
            camera: &camera,
            cam_from_world: &pose,
            source: &photograph,
        };
        3
    ];
    let included: Vec<bool> = stepped()
        .codes
        .iter()
        .map(|&c| c != PATCH_HEIGHT_EXCLUDED)
        .collect();
    // Image 1 as an ordinary observation loses every bit; image 2's view
    // measured nothing against it and keeps them.
    let rows = cells.bits(&surface, stepped(), &[(1, false), (2, false)], &views);
    assert!(rows.bits[0].1.iter().all(|&b| !b));
    assert_eq!(rows.bits[1].1, included);
    // As the stored bitmap's reference it keeps every bit the geometry
    // gives it.
    let rows = cells.bits(&surface, stepped(), &[(1, true)], &views);
    assert_eq!(rows.bits[0].1, included);
}
