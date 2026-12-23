// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The cells-to-surface rules on synthetic readings, and the visibility bits
//! on a stated surface, with no render.

use nalgebra::{Matrix3, Point3};

use super::super::cells::mask_of;
use super::super::MaskedPlaneNormalOptions;
use super::*;
use crate::camera::image::{Gamma, ImageU8};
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
        reference_image: 0,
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
            match_at_plane: vec![f64::NAN; n],
        },
        max_chi2: 4.0,
        overlap: 4.0,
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
    let surface = cells.cell_surface(&Progress::none());
    for &k in &region {
        assert!(!cells.analysis.mask[k], "the mask leaves the region out");
        assert!(surface.included[k], "cell {k} is filled and included");
        assert!(surface.height[k].abs() < 1e-9, "{}", surface.height[k]);
    }
    assert!(surface.included.iter().all(|&i| i));

    // Off the plane by 1.5 half-extents, past the continuity bound, and
    // measured by two views: an occluder, left out.
    let cells = plane_with(&region, Class::Off, 1.5, 2);
    let surface = cells.cell_surface(&Progress::none());
    for &k in &region {
        assert!(!surface.included[k], "cell {k} is an occluder");
    }
    assert_eq!(
        surface.included.iter().filter(|&&i| !i).count(),
        region.len()
    );

    // The same cells measured by one view only are not evidence enough.
    let cells = plane_with(&region, Class::Off, 1.5, 1);
    let surface = cells.cell_surface(&Progress::none());
    for &k in &region {
        assert!(surface.included[k], "cell {k} is filled and included");
        assert!(surface.height[k].abs() < 1e-9, "{}", surface.height[k]);
    }

    // A region on the read square's edge is not enclosed, and stays out.
    let g = grid().per_side;
    let edge = [5 * g, 5 * g + 1];
    let cells = plane_with(&edge, Class::NoHeight, f64::NAN, 2);
    let surface = cells.cell_surface(&Progress::none());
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
    let surface = cells.cell_surface(&Progress::none());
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
    let surface = cells.cell_surface(&Progress::none());
    let centre = cells.centre_plane(&surface);
    assert!(matches!(
        cells.heights(&surface, centre, &patch_frame, 8).err(),
        Some(NoSurface::CentreExcluded)
    ));
    // No member at all: no mask and nothing to fill from.
    let cells = reading(vec![Class::Unseen; n], vec![f64::NAN; n], vec![0; n]);
    let surface = cells.cell_surface(&Progress::none());
    assert!(matches!(
        cells.heights(&surface, None, &patch_frame, 8).err(),
        Some(NoSurface::NothingIncluded)
    ));
}

#[test]
fn a_plane_reads_flat_with_its_centre_at_zero() {
    let n = grid().cells();
    let cells = reading(vec![Class::Member; n], vec![0.0; n], vec![2; n]);
    let surface = cells.cell_surface(&Progress::none());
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
    let surface = cells.cell_surface(&Progress::none());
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

/// A reading of members everywhere at heights `f(x, y)` of each cell's
/// centre, in half-extents.
fn members_at(f: impl Fn(f64, f64) -> f64) -> SurfaceCells {
    let grid = grid();
    let n = grid.cells();
    let heights = (0..n)
        .map(|k| {
            let [x, y] = grid.centre_half_extents(k);
            f(x, y)
        })
        .collect();
    reading(vec![Class::Member; n], heights, vec![2; n])
}

/// The texel coordinates `s`, `t` of texel `i` of `R` a side.
fn texel_st(i: usize, r: usize) -> (f64, f64) {
    (
        (2 * (i % r) + 1) as f64 / r as f64 - 1.0,
        1.0 - (2 * (i / r) + 1) as f64 / r as f64,
    )
}

/// The significance of slope `[b, c]` of a plane of members at height σ
/// 0.02 that it fits exactly: `sᵀ C⁻¹ s`, `C` the slope's block of the
/// inverse of the Gaussian- and inverse-variance-weighted normal matrix over
/// the cells within three `CENTRE_PLANE_SIGMA` of the centre, times the
/// overlap of 4 (a fit with no residual has χ² per degree of freedom 0, so
/// only the overlap scales it).
fn exact_plane_significance(slope: [f64; 2]) -> f64 {
    let grid = grid();
    let sigma = CENTRE_PLANE_SIGMA;
    let mut m = Matrix3::<f64>::zeros();
    for k in 0..grid.cells() {
        let [x, y] = grid.centre_half_extents(k);
        let r2 = x * x + y * y;
        if r2 <= (3.0 * sigma).powi(2) {
            let w = (-r2 / (2.0 * sigma * sigma)).exp() / (0.02 * 0.02);
            let row = Vector3::new(1.0, x, y);
            m += row * row.transpose() * w;
        }
    }
    let cov = m.try_inverse().expect("an invertible normal matrix") * 4.0;
    let block = nalgebra::Matrix2::new(cov[(1, 1)], cov[(1, 2)], cov[(2, 1)], cov[(2, 2)]);
    let s = nalgebra::Vector2::new(slope[0], slope[1]);
    (s.transpose() * block.try_inverse().expect("an invertible block") * s)[(0, 0)]
}

#[test]
fn a_significant_slope_turns_the_frame_to_the_surface_at_the_centre() {
    // A plane sloping 0.3 and -0.1 per half-extent, exactly fitted: far past
    // its noise, so the patch is turned to it and the surface is left as it
    // was.
    let (b, c) = (0.3, -0.1);
    let cells = members_at(|x, y| b * x + c * y);
    let mut surface = cells.cell_surface(&Progress::none());
    let before = surface.height.clone();
    let centre = cells.centre_plane(&surface).expect("a centre plane");
    assert!(
        centre.significance > CENTRE_SLOPE_SIGNIFICANCE,
        "{}",
        centre.significance
    );
    let normal = cells
        .centre_normal(&mut surface, Some(centre))
        .expect("a significant slope turns the frame");
    let expected = Vector3::new(-b, -c, 1.0).normalize();
    assert!((normal - expected).norm() < 1e-9, "{normal:?}");
    assert_eq!(surface.height, before);

    // In the turned frame the stored surface is the same plane in the world:
    // every texel's place lies on it and reads 0.
    let u = Vector3::new(1.0, 0.0, b).normalize();
    let v = normal.cross(&u);
    let patch_frame = OrientedPatch::new(Point3::origin(), u, v, [1.0, 1.0]);
    assert!((patch_frame.normal() - normal).norm() < 1e-9);
    const R: usize = 8;
    let heights = cells
        .heights(&surface, Some(centre), &patch_frame, R)
        .expect("a measured surface");
    for i in 0..R * R {
        let p = heights.world[i];
        assert!((p.z - (b * p.x + c * p.y)).abs() < 1e-6, "texel {i}: {p:?}");
        assert_eq!(heights.codes[i], 0, "texel {i}");
    }
}

#[test]
fn an_insignificant_slope_keeps_the_answer_and_is_taken_out_of_the_heights() {
    // The same slope that is significant on an exact plane is not where the
    // cells scatter 0.15 half-extents (7.5σ) in a checkerboard about it: the
    // fit's χ² says their σ understates their noise.
    let (b, c) = (0.2, -0.15);
    assert!(exact_plane_significance([b, c]) > CENTRE_SLOPE_SIGNIFICANCE);
    let grid = grid();
    let checker = |x: f64, y: f64| {
        let parity = ((x / 0.5).round() + (y / 0.5).round()) as i64;
        if parity.rem_euclid(2) == 0 {
            0.15
        } else {
            -0.15
        }
    };
    let cells = members_at(|x, y| b * x + c * y + checker(x, y));
    let measured = cells.cell_surface(&Progress::none());
    let centre = cells.centre_plane(&measured).expect("a centre plane");
    assert!(
        centre.significance < CENTRE_SLOPE_SIGNIFICANCE,
        "{}",
        centre.significance
    );
    let [fb, fc] = centre.slope;
    assert!((fb - b).abs() < 0.05 && (fc - c).abs() < 0.05, "{fb}, {fc}");

    let mut surface = cells.cell_surface(&Progress::none());
    assert!(cells.centre_normal(&mut surface, Some(centre)).is_none());
    // Every height lost the fitted slope, and nothing else.
    for k in 0..grid.cells() {
        let [x, y] = grid.centre_half_extents(k);
        let removed = measured.height[k] - surface.height[k];
        assert!((removed - (fb * x + fc * y)).abs() < 1e-12, "cell {k}");
    }
    // The surface's plane at the centre now lies flat in the frame, so a
    // second fit reads no slope back, and its height there stays.
    let again = cells.centre_plane(&surface).expect("a centre plane");
    assert!(again.slope[0].abs() < 1e-9 && again.slope[1].abs() < 1e-9);
    assert!((again.height - centre.height).abs() < 1e-9);

    // In the kept frame, the read plane's, the stored surface plus the
    // removed plane is the measured surface in the world, to the codes'
    // step.
    let patch_frame = OrientedPatch::new(Point3::origin(), Vector3::x(), Vector3::y(), [1.0, 1.0]);
    const R: usize = 8;
    let kept = cells
        .heights(&surface, Some(centre), &patch_frame, R)
        .expect("a measured surface");
    let as_measured = cells
        .heights(&measured, Some(centre), &patch_frame, R)
        .expect("a measured surface");
    let decode = |code: i8| f64::from(decode_patch_height(code).expect("an included texel"));
    for i in 0..R * R {
        let (s, t) = texel_st(i, R);
        let plane = fb * s + fc * t;
        let back = kept.world[i] + Vector3::z() * plane;
        assert!(
            (back - as_measured.world[i]).norm() < 1e-9,
            "texel {i}: {back:?} against {:?}",
            as_measured.world[i]
        );
        let code_gap = decode(kept.codes[i]) + plane - decode(as_measured.codes[i]);
        assert!(code_gap.abs() < 0.01, "texel {i}: {code_gap}");
    }

    // With no centre plane there is nothing to turn to or take out.
    let mut untouched = cells.cell_surface(&Progress::none());
    assert!(cells.centre_normal(&mut untouched, None).is_none());
    assert_eq!(untouched.height, measured.height);
}

#[test]
fn the_frame_turns_only_past_the_significance_bar() {
    // On an exact plane the significance grows with the slope's square; the
    // slope at the bar turns the frame just above it and not just below.
    // The bar is the χ² of two degrees of freedom at 3σ's coverage, 99.73%:
    // that χ²'s tail beyond `q` is `exp(−q / 2)`.
    let coverage_3_sigma = 0.997_300_2_f64;
    assert!((CENTRE_SLOPE_SIGNIFICANCE + 2.0 * (1.0 - coverage_3_sigma).ln()).abs() < 0.005);
    let direction = [0.6, 0.8];
    let edge = (CENTRE_SLOPE_SIGNIFICANCE / exact_plane_significance(direction)).sqrt();
    for (scale, turns) in [(1.001, true), (0.999, false)] {
        let slope = [direction[0] * edge * scale, direction[1] * edge * scale];
        let cells = members_at(|x, y| slope[0] * x + slope[1] * y);
        let mut surface = cells.cell_surface(&Progress::none());
        let centre = cells.centre_plane(&surface).expect("a centre plane");
        let expected = exact_plane_significance(slope);
        assert!(
            (centre.significance - expected).abs() < 1e-6 * expected,
            "{} against {expected}",
            centre.significance
        );
        assert_eq!(
            cells.centre_normal(&mut surface, Some(centre)).is_some(),
            turns,
            "at {scale} times the slope at the bar"
        );
    }
}

#[test]
fn the_slopes_noise_weights_each_cell_as_the_fit_did() {
    // A sloping plane with one cell raised 25σ: the fit's Huber reweighting
    // takes that cell down to 2 / 25 of its weight, and the slope's
    // covariance and χ² per degree of freedom are read at those weights. At
    // full weight the one cell would set the χ² nearly alone.
    let grid = grid();
    let (b, c) = (0.05, 0.02);
    let raised = (0..grid.cells())
        .find(|&k| {
            let [x, y] = grid.centre_half_extents(k);
            (x - 0.5).abs() < 1e-9 && y.abs() < 1e-9
        })
        .expect("a cell centred at (0.5, 0)");
    let cells = members_at(|x, y| {
        let lift = if (x - 0.5).abs() < 1e-9 && y.abs() < 1e-9 {
            0.5
        } else {
            0.0
        };
        b * x + c * y + lift
    });
    let surface = cells.cell_surface(&Progress::none());
    assert!(surface.included[raised]);
    let centre = cells.centre_plane(&surface).expect("a centre plane");
    let f = [centre.height, centre.slope[0], centre.slope[1]];

    // The significance from the fit's cells at weights with and without the
    // Huber factor.
    let significance = |huber: bool| {
        let sigma = CENTRE_PLANE_SIGMA;
        let (mut m, mut chi2, mut n) = (Matrix3::<f64>::zeros(), 0.0, 0usize);
        for k in 0..grid.cells() {
            let [x, y] = grid.centre_half_extents(k);
            let r2 = x * x + y * y;
            if r2 > (3.0 * sigma).powi(2) {
                continue;
            }
            let h = surface.height[k];
            let residual = h - f[0] - f[1] * x - f[2] * y;
            let z = residual.abs() / 0.02;
            let robust = if huber && z > HUBER { HUBER / z } else { 1.0 };
            let w = (-r2 / (2.0 * sigma * sigma)).exp() * robust / (0.02 * 0.02);
            let row = Vector3::new(1.0, x, y);
            m += row * row.transpose() * w;
            chi2 += w * residual * residual;
            n += 1;
        }
        let inflation = 4.0 * (chi2 / (n - 3) as f64).max(1.0);
        let cov = m.try_inverse().expect("an invertible normal matrix") * inflation;
        let block = nalgebra::Matrix2::new(cov[(1, 1)], cov[(1, 2)], cov[(2, 1)], cov[(2, 2)]);
        let s = nalgebra::Vector2::new(f[1], f[2]);
        (s.transpose() * block.try_inverse().expect("an invertible block") * s)[(0, 0)]
    };
    let (weighted, unweighted) = (significance(true), significance(false));
    assert!(
        (centre.significance - weighted).abs() < 1e-9 * weighted,
        "{} against {weighted}",
        centre.significance
    );
    assert!(
        weighted > 2.0 * unweighted,
        "{weighted} against {unweighted} at full weight"
    );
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
    let surface = cells.cell_surface(&Progress::none());
    let heights = stepped();
    let r = heights.r;
    let photograph = TiledPhotograph::from_image(
        ImageU8::new(PHOTO, PHOTO, 1, vec![0; 4096]).unwrap(),
        Gamma::SRGB,
    );
    let camera = camera();
    let row = |centre: [f64; 3]| {
        let pose = looking_at_origin(centre);
        let view = ProjectedImage {
            camera: &camera,
            cam_from_world: &pose,
            source: &photograph,
        };
        // As the stored bitmap's reference, a view is judged on the geometry
        // alone.
        let rows = cells.bits(&surface, stepped(), &[(0, true)], &[view], &[]);
        rows.bits[0].1.clone()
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
    let surface = cells.cell_surface(&Progress::none());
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
    let surface = cells.cell_surface(&Progress::none());
    let photograph = TiledPhotograph::from_image(
        ImageU8::new(PHOTO, PHOTO, 1, vec![0; 4096]).unwrap(),
        Gamma::SRGB,
    );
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
    let rows = cells.bits(&surface, stepped(), &[(1, false), (2, false)], &views, &[]);
    assert!(rows.bits[0].1.iter().all(|&b| !b));
    assert_eq!(rows.bits[1].1, included);
    // As the stored bitmap's reference it keeps every bit the geometry
    // gives it.
    let rows = cells.bits(&surface, stepped(), &[(1, true)], &views, &[]);
    assert_eq!(rows.bits[0].1, included);
}

#[test]
fn a_view_the_colour_test_judges_is_cleared_where_it_flags_and_not_by_its_cell_shift() {
    let n = grid().cells();
    let mut cells = reading(vec![Class::Member; n], vec![0.0; n], vec![2; n]);
    // The views of images 1 and 2 each measured a shift strongly against the
    // surface at cell 0, the cell every texel of `stepped` is read at.
    cells.analysis.residual[0][0] = [6.0, 0.0];
    cells.analysis.residual[1][0] = [6.0, 0.0];
    let surface = cells.cell_surface(&Progress::none());
    let photograph = TiledPhotograph::from_image(
        ImageU8::new(PHOTO, PHOTO, 1, vec![0; 4096]).unwrap(),
        Gamma::SRGB,
    );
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
    // The colour test flags the right half of the square in image 1's view
    // and does not judge image 2's.
    let r = stepped().r;
    let flagged: Vec<bool> = (0..r * r).map(|i| i % r >= r / 2).collect();
    let colour = [Some(flagged.clone()), None];
    let observations = [(1, false), (2, false)];
    let rows = cells.bits(&surface, stepped(), &observations, &views, &colour);
    // Image 1's view keeps the included texels the test does not flag, for
    // all its cell shift says; image 2's is judged by its cell shift, and
    // loses every bit.
    let kept: Vec<bool> = (0..r * r).map(|i| included[i] && !flagged[i]).collect();
    assert_eq!(rows.bits[0].1, kept);
    assert!(kept.iter().any(|&b| b) && kept != included);
    assert!(rows.bits[1].1.iter().all(|&b| !b));
    // As the stored bitmap's reference, image 1's view keeps every bit the
    // geometry gives it, flagged or not.
    let rows = cells.bits(&surface, stepped(), &[(1, true)], &views, &colour);
    assert_eq!(rows.bits[0].1, included);
    // So does the view the cells are cut from, image 0, which the test flags
    // over the same half.
    let rows = cells.bits(&surface, stepped(), &[(0, false)], &views, &colour);
    assert_eq!(rows.bits[0].1, included);
}
