// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The masked-plane normal's pieces on synthetic readings: the classes of
//! cells on and off the plane and without texture, the mask's connection to
//! the centre and its enclosed unknown cells, a texture that locks one
//! direction, the tilt fit, and the rounds' trust region and convergence
//! with a reader that renders nothing.

use nalgebra::Vector3;

use super::cells::{
    read_views, summarise, Analysis, CellGrid, ColourCrops, ReferenceCells, ViewCells,
};
use super::colour::{self, colour_crop, FlaggedViewPolicy};
use super::fit::fit_tilt;
use super::texture::Sym2;
use super::*;
use crate::features::optical_flow::GrayImage;
use crate::progress::Progress;

/// A read square of 48 samples over six half-extents of 1: 11 cells a side,
/// one photograph pixel a sample.
fn grid() -> CellGrid {
    CellGrid::new(
        48,
        6.0 / 48.0,
        1.0,
        1.0,
        &MaskedPlaneNormalOptions::default(),
    )
}

/// Three views' parallax directions, samples per scene unit: wide enough
/// apart that a height is fixed along two directions.
const PARALLAX: [[f64; 2]; 3] = [[8.0, 0.0], [0.0, 8.0], [-6.0, 6.0]];

/// Strong texture in both directions: a shift known to 0.1 samples.
const TEXTURED: [f64; 3] = [100.0, 0.0, 100.0];

/// Three views reading every cell, each cell at `height(k)` scene units above
/// the plane, with the information `information(k)`.
fn views(
    grid: &CellGrid,
    height: impl Fn(usize) -> f64,
    information: impl Fn(usize) -> [f64; 3],
) -> Vec<ViewCells> {
    PARALLAX
        .iter()
        .map(|&b| {
            let cells = grid.cells();
            ViewCells {
                offset: [0.0; 2],
                ok: vec![true; cells],
                shift: (0..cells)
                    .map(|k| [height(k) * b[0], height(k) * b[1]])
                    .collect(),
                match_at_plane: vec![0.9; cells],
                information: (0..cells).map(&information).collect(),
                parallax: vec![b; cells],
            }
        })
        .collect()
}

fn analyse(grid: &CellGrid, views: &[ViewCells]) -> Analysis {
    summarise(
        &ReferenceCells::covering(vec![1.0; grid.cells()]),
        views,
        grid,
        None,
    )
}

/// The cell at `row`, `col`.
fn at(grid: &CellGrid, row: usize, col: usize) -> usize {
    row * grid.per_side + col
}

/// The cap on the read square's side is twice the patch resolution over it:
/// 144 samples at the defaults, 24 samples a patch width over a square three
/// patch widths a side. It is held within the least and the most samples the
/// step reads and the cells a square may hold, and is always even.
#[test]
fn the_read_cap_is_twice_the_patch_resolution_over_the_read_square() {
    let cap = |resolution, read_half_extents, cell_side| {
        let options = MaskedPlaneNormalOptions {
            resolution,
            read_half_extents,
            cell_side,
            ..MaskedPlaneNormalOptions::default()
        };
        assert_eq!(options.check(), Ok(()));
        options.max_read_samples()
    };
    let d = MaskedPlaneNormalOptions::default();
    assert_eq!(
        (d.resolution, d.read_half_extents, d.cell_side),
        (24, 3.0, 8)
    );
    assert_eq!(cap(24, 3.0, 8), 144);
    assert_eq!(cap(40, 3.0, 8), 240);
    assert_eq!(cap(24, 2.0, 8), 96);
    assert_eq!(cap(24, 1.03, 8), 50, "49.44 samples, made even");
    assert_eq!(cap(2, 1.0, 24), 48, "two of the widest cells");
    assert_eq!(cap(1024, 3.0, 8), 1024);
    assert_eq!(cap(24, 1e300, 8), 1024);
    assert_eq!(cap(1024, 3.0, 2), 256, "128 cells' sides");
}

/// Every setting within its range is taken, and one outside it, or an odd
/// cell, is refused by name.
#[test]
fn the_check_names_the_setting_that_fails() {
    let check = |change: &dyn Fn(&mut MaskedPlaneNormalOptions)| {
        let mut options = MaskedPlaneNormalOptions::default();
        change(&mut options);
        options.check()
    };
    let bad = |name: &str| Err(NormalError::BadMaskedPlaneOption(name.to_owned()));
    for value in [0.99, 0.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            check(&|o| o.read_half_extents = value),
            bad("read_half_extents"),
            "{value}"
        );
    }
    for value in [0, 1, 7, 26, u32::MAX] {
        assert_eq!(check(&|o| o.cell_side = value), bad("cell_side"), "{value}");
    }
    for value in [0, 1, 1025, u32::MAX] {
        assert_eq!(
            check(&|o| o.resolution = value),
            bad("resolution"),
            "{value}"
        );
    }
    assert_eq!(check(&|o| o.cell_side = 24), Ok(()));
    assert_eq!(check(&|o| o.cell_side = 2), Ok(()));
}

/// A patch the finest view sees at more photograph pixels than the cap is
/// read at the cap; a smaller one at one sample per photograph pixel, made
/// even; one smaller still at the floor.
#[test]
fn the_read_square_follows_the_photograph_up_to_the_cap() {
    let options = MaskedPlaneNormalOptions::default();
    // Half-sizes in photograph px; the square is six of them a side.
    assert_eq!(read_side(44.0, &options), 144, "a 4K patch is capped");
    assert_eq!(read_side(24.0, &options), 144, "exactly at the cap");
    assert_eq!(read_side(20.0, &options), 120);
    assert_eq!(read_side(12.25, &options), 74, "73.5 rounds to 74");
    assert_eq!(read_side(12.1, &options), 74, "73 is made even");
    assert_eq!(read_side(5.0, &options), 48, "the floor");
    let wider = MaskedPlaneNormalOptions {
        resolution: 40,
        ..MaskedPlaneNormalOptions::default()
    };
    assert_eq!(read_side(44.0, &wider), 240);
    assert_eq!(read_side(30.0, &wider), 180);
}

#[test]
fn a_cell_on_another_plane_is_classed_off_and_left_out_of_the_mask() {
    let grid = grid();
    // The top-left 3 x 3 corner cells stand 0.3 half-extents above the
    // plane: 2.4 samples of parallax in the first view, far over the noise.
    let corner = |k: usize| k / grid.per_side < 3 && k % grid.per_side < 3;
    let views = views(&grid, |k| if corner(k) { 0.3 } else { 0.0 }, |_| TEXTURED);
    let a = analyse(&grid, &views);
    for k in 0..grid.cells() {
        let want = if corner(k) {
            MaskedPlaneCellClass::Off
        } else {
            MaskedPlaneCellClass::Member
        };
        assert_eq!(a.classes[k], want, "cell {k}");
        assert_eq!(a.mask[k], !corner(k), "cell {k}");
        if corner(k) {
            assert!((a.height[k] - 0.3).abs() < 1e-9, "{}", a.height[k]);
        }
    }
}

#[test]
fn a_height_under_the_parallax_bar_stays_a_member() {
    let grid = grid();
    // 0.05 scene units is 0.4 samples, 0.4 px, of parallax in the widest
    // view: measured well beyond 3 σ, but under the 1 px bar.
    let views = views(
        &grid,
        |k| if k == at(&grid, 5, 5) { 0.05 } else { 0.0 },
        |_| TEXTURED,
    );
    let a = analyse(&grid, &views);
    assert_eq!(a.classes[at(&grid, 5, 5)], MaskedPlaneCellClass::Member);
}

#[test]
fn an_untextured_cell_is_unknown_and_joins_the_mask_only_where_enclosed() {
    let grid = grid();
    // An untextured cell inside the patch, enclosed by members, and an
    // untextured column along the read square's left edge, which touches its
    // border.
    let inside = at(&grid, 4, 5);
    let edge = |k: usize| k.is_multiple_of(grid.per_side);
    let flat = |k: usize| k == inside || edge(k);
    let views = views(
        &grid,
        |_| 0.0,
        |k| if flat(k) { [0.0; 3] } else { TEXTURED },
    );
    let a = analyse(&grid, &views);
    assert_eq!(a.classes[inside], MaskedPlaneCellClass::Unknown);
    assert!(a.mask[inside], "an enclosed unknown cell is in the mask");
    for row in 0..grid.per_side {
        let k = at(&grid, row, 0);
        assert_eq!(a.classes[k], MaskedPlaneCellClass::Unknown);
        assert!(!a.mask[k], "an unknown cell open to the border is not");
    }
}

#[test]
fn the_mask_holds_only_members_connected_to_the_centre() {
    let grid = grid();
    // A ring of cells off the plane two cells in from the border cuts the
    // outer members off from the centre.
    let g = grid.per_side;
    let ring = |k: usize| {
        let (r, c) = (k / g, k % g);
        (r == 2 || r == g - 3 || c == 2 || c == g - 3)
            && (2..=g - 3).contains(&r)
            && (2..=g - 3).contains(&c)
    };
    let views = views(&grid, |k| if ring(k) { 0.3 } else { 0.0 }, |_| TEXTURED);
    let a = analyse(&grid, &views);
    let outer = at(&grid, 0, 0);
    assert_eq!(a.classes[outer], MaskedPlaneCellClass::Member);
    assert!(
        !a.mask[outer],
        "a member cut off from the centre is outside"
    );
    assert!(a.mask[at(&grid, g / 2, g / 2)]);
    assert!(!a.mask[at(&grid, 2, 5)], "the ring itself is off");
}

#[test]
fn a_texture_that_locks_one_direction_informs_only_that_direction() {
    let grid = grid();
    // Stripes across x: the grey changes along x only.
    let side = grid.side + 2 * grid.margin;
    let data: Vec<f32> = (0..side * side)
        .map(|k| {
            let x = (k % side) as f64;
            (0.5 + 0.2 * (std::f64::consts::TAU * x / 6.0).sin()) as f32
        })
        .collect();
    let crop = Crop {
        image: GrayImage::new(side as u32, side as u32, data).unwrap(),
        valid: vec![true; side * side],
        centre: Vector3::new(0.0, 0.0, 4.0),
        angle_deg: 0.0,
        stored: None,
    };
    let reference = ReferenceCells::new(&crop, &grid);
    for t in reference.tensors() {
        assert!(t[0] > 0.0, "the stripes lock x: {t:?}");
        assert_eq!(t[1], 0.0, "{t:?}");
        assert_eq!(t[2], 0.0, "and leave y free: {t:?}");
    }
    // A cell measured along x only: a shift along y says nothing, so a cell
    // whose views move only along y has no height and is unknown, and one
    // moving along x is measured.
    let locked = [100.0, 0.0, 0.0];
    let along_y: Vec<ViewCells> = views(&grid, |_| 0.0, |_| locked)
        .into_iter()
        .map(|mut v| {
            v.parallax = vec![[0.0, 8.0]; grid.cells()];
            v.shift = vec![[0.0, 5.0]; grid.cells()];
            v
        })
        .collect();
    let a = analyse(&grid, &along_y);
    assert!(a
        .classes
        .iter()
        .all(|&c| c == MaskedPlaneCellClass::Unknown));
    let along_x: Vec<ViewCells> = views(&grid, |_| 0.0, |_| locked)
        .into_iter()
        .map(|mut v| {
            v.parallax = vec![[8.0, 0.0]; grid.cells()];
            // A large shift along the free direction is not a misfit.
            v.shift = vec![[0.0, 5.0]; grid.cells()];
            v
        })
        .collect();
    let a = analyse(&grid, &along_x);
    assert!(a.classes.iter().all(|&c| c == MaskedPlaneCellClass::Member));
}

/// The views' residual shifts for a plane tilted by `g` from the plane read.
fn tilted_views(grid: &CellGrid, g: [f64; 2]) -> Vec<ViewCells> {
    views(
        grid,
        |k| {
            let [x, y] = grid.centre(k).map(|c| c * grid.spacing);
            g[0] * x + g[1] * y
        },
        |_| TEXTURED,
    )
}

#[test]
fn the_tilt_fit_recovers_a_tilt_with_offsets_free() {
    let grid = grid();
    let g = [0.08, -0.05];
    let mut views = tilted_views(&grid, g);
    // Each view's own offset is a nuisance the fit takes out.
    for (v, o) in views.iter_mut().zip([[0.7, -0.2], [-1.1, 0.4], [0.3, 0.9]]) {
        for s in v.shift.iter_mut() {
            *s = [s[0] + o[0], s[1] + o[1]];
        }
    }
    // Classes are not what is tested here: fit every cell.
    let a = analyse(&grid, &views);
    let all = vec![true; grid.cells()];
    let fit = fit_tilt(&a, &all, &grid, &Progress::none()).expect("a fit");
    assert!(
        (fit.g[0] - g[0]).abs() < 1e-9 && (fit.g[1] - g[1]).abs() < 1e-9,
        "{:?}",
        fit.g
    );
    assert_eq!(fit.views, 3);
    // Two views make the fit too: one pair is read as any other.
    let two = fit_tilt(
        &Analysis {
            ok: a.ok[..1].to_vec(),
            residual: a.residual[..1].to_vec(),
            information: a.information[..1].to_vec(),
            parallax: a.parallax[..1].to_vec(),
            ..a
        },
        &all,
        &grid,
        &Progress::none(),
    )
    .expect("a fit from one other view");
    assert_eq!(two.views, 1);
    // One view with parallax along x fixes the tilt along both axes: the
    // height varies across the square in both.
    assert!(
        (two.g[0] - g[0]).abs() < 1e-9 && (two.g[1] - g[1]).abs() < 1e-9,
        "{:?}",
        two.g
    );
}

/// What a round's reading closure gives back.
type ReadResult = Result<Option<Reading>, NormalError>;

/// Two unit vectors perpendicular to `n` and each other, a fixed choice.
fn axes(n: Vector3<f64>) -> (Vector3<f64>, Vector3<f64>) {
    let hint = if n.x.abs() < 0.9 {
        Vector3::x()
    } else {
        Vector3::y()
    };
    let x = (hint - n * n.dot(&hint)).normalize();
    (x, n.cross(&x))
}

/// A reader of a plane whose true normal is `target`: every cell a member,
/// shifts as the tilt from the plane read to `target` puts them, and a ZNCC
/// at the plane of `zncc(normal)`.
fn reader<'a>(
    grid: &'a CellGrid,
    target: Vector3<f64>,
    zncc: impl Fn(Vector3<f64>) -> f64 + 'a,
    reads: &'a std::cell::Cell<u32>,
) -> impl FnMut(Vector3<f64>, Option<&[MaskedPlaneCellClass]>, u32) -> ReadResult + 'a {
    move |n, before, _| {
        reads.set(reads.get() + 1);
        let (x, y) = axes(n);
        let along = target.dot(&n);
        let g = [-target.dot(&x) / along, -target.dot(&y) / along];
        let mut views = tilted_views(grid, g);
        for v in views.iter_mut() {
            v.match_at_plane = vec![zncc(n); grid.cells()];
        }
        let analysis = summarise(
            &ReferenceCells::covering(vec![1.0; grid.cells()]),
            &views,
            grid,
            before,
        );
        Ok(Some(Reading {
            analysis,
            normal: n,
            x_axis: x,
            y_axis: y,
            plane: test_plane(n, x, y),
            slots: Vec::new(),
            max_angle_deg: 0.0,
            cell_positions: None,
        }))
    }
}

fn degrees(a: Vector3<f64>, b: Vector3<f64>) -> f64 {
    a.cross(&b).norm().atan2(a.dot(&b)).to_degrees()
}

#[test]
fn the_rounds_converge_on_the_plane_the_cells_describe() {
    let grid = grid();
    let start = Vector3::z();
    let target = Vector3::new(0.15, -0.1, 1.0).normalize();
    let reads = std::cell::Cell::new(0);
    // The read-back rises toward the target.
    let zncc = move |n: Vector3<f64>| 0.9 - 0.001 * degrees(n, target);
    let fitted = rounds(
        start,
        &grid,
        MaskedPlaneWarmStart::NotGiven,
        &MaskedPlaneNormalOptions::default(),
        &Progress::none(),
        reader(&grid, target, zncc, &reads),
    )
    .expect("no reader error");
    assert_eq!(
        fitted.outcome,
        MaskedPlaneOutcome::Converged,
        "{:?}",
        fitted.steps
    );
    assert!(
        degrees(fitted.normal, target) < 0.01,
        "{}",
        degrees(fitted.normal, target)
    );
    // A damped approach: each step shorter than the one before.
    assert!(
        fitted.steps.windows(2).all(|w| w[1] < w[0]),
        "{:?}",
        fitted.steps
    );
    assert!(fitted.steps[0] <= 8.0);
    let state = fitted.state.expect("a fitted round leaves its state");
    assert_eq!(state.classes.len(), grid.cells());
    assert_eq!(state.selected.iter().filter(|&&s| s).count(), grid.cells());
}

#[test]
fn a_step_the_read_back_refuses_is_halved_and_then_the_plane_is_kept() {
    let grid = grid();
    let start = Vector3::z();
    let target = Vector3::new(0.2, 0.0, 1.0).normalize();
    let reads = std::cell::Cell::new(0);
    // Every move away from the start lowers the read-back steeply, though
    // the cells point at the target.
    let zncc = move |n: Vector3<f64>| 0.9 - 0.05 * degrees(n, start);
    let fitted = rounds(
        start,
        &grid,
        MaskedPlaneWarmStart::NotGiven,
        &MaskedPlaneNormalOptions::default(),
        &Progress::none(),
        reader(&grid, target, zncc, &reads),
    )
    .expect("no reader error");
    assert_eq!(fitted.outcome, MaskedPlaneOutcome::ConvergedReadBack);
    assert!(
        degrees(fitted.normal, start) < 1e-12,
        "the plane before the step is kept"
    );
    // One fitted round, then the step and its three halvings read back.
    assert_eq!(fitted.steps.len(), 1);
    assert_eq!(reads.get(), 5);
}

#[test]
fn a_warm_start_continues_from_the_cells_it_carries() {
    let grid = grid();
    let start = Vector3::z();
    let target = Vector3::new(0.1, 0.05, 1.0).normalize();
    let reads = std::cell::Cell::new(0);
    let options = MaskedPlaneNormalOptions::default();
    let first = rounds(
        start,
        &grid,
        MaskedPlaneWarmStart::NotGiven,
        &options,
        &Progress::none(),
        reader(&grid, target, |_| 0.9, &reads),
    )
    .expect("no reader error");
    let mut state = first.state.expect("a state");
    // Carry a mask of the central cells alone: the first round fits them.
    for k in 0..grid.cells() {
        let [x, y] = grid.centre_half_extents(k);
        state.selected[k] = x.abs() <= 1.0 && y.abs() <= 1.0;
    }
    let carried = state.selected.iter().filter(|&&s| s).count();
    let warm = MaskedPlaneNormalOptions {
        warm_start: Some(state),
        ..options
    };
    let again = rounds(
        first.normal,
        &grid,
        MaskedPlaneWarmStart::Used,
        &warm,
        &Progress::none(),
        reader(&grid, target, |_| 0.9, &reads),
    )
    .expect("no reader error");
    assert!(again.outcome.converged());
    assert!(degrees(again.normal, target) < 0.01);
    assert_eq!(
        again.member_cells, carried,
        "the one round fitted the carried cells"
    );
}

/// The state a fit leaves says where each of its cells lies on the read
/// square: the centres the fit's own grid classed and fitted the cells at,
/// half a cell apart, the patch's own square within one half-extent.
#[test]
fn a_state_gives_its_cells_centres_on_the_read_square() {
    let grid = grid();
    let reads = std::cell::Cell::new(0);
    let fitted = rounds(
        Vector3::z(),
        &grid,
        MaskedPlaneWarmStart::NotGiven,
        &MaskedPlaneNormalOptions::default(),
        &Progress::none(),
        reader(&grid, Vector3::z(), |_| 0.9, &reads),
    )
    .expect("no reader error");
    let mut state = fitted.state.expect("a state");
    // 48 samples over six half-extents, cells of 8 samples 4 apart.
    assert_eq!(state.cell_step_half_extents(), Some(0.5));
    assert_eq!(state.cell_centre_half_extents(0), Some([-2.5, -2.5]));
    assert_eq!(state.cell_centre_half_extents(1), Some([-2.0, -2.5]));
    assert_eq!(
        state.cell_centre_half_extents(at(&grid, 5, 5)),
        Some([0.0; 2])
    );
    for k in 0..grid.cells() {
        assert_eq!(
            state.cell_centre_half_extents(k),
            Some(grid.centre_half_extents(k)),
            "cell {k}"
        );
    }
    assert_eq!(state.cell_centre_half_extents(grid.cells()), None);
    state.half_extent = 0.0;
    assert_eq!(state.cell_step_half_extents(), None);
    assert_eq!(state.cell_centre_half_extents(0), None);
}

/// The round limit ends the fit where its last step left it, and every step
/// taken is counted. Each round's cells describe a plane 5° further round
/// than the one it reads, so no round settles and no step turns back.
#[test]
fn the_round_limit_ends_the_fit_where_the_last_step_left_it() {
    let grid = grid();
    let start = Vector3::z();
    let reads = std::cell::Cell::new(0);
    let ahead = |n: Vector3<f64>, before: Option<&[MaskedPlaneCellClass]>, round: u32| {
        let target =
            nalgebra::Rotation3::from_axis_angle(&Vector3::y_axis(), 5f64.to_radians()) * n;
        reader(&grid, target, |_| 0.9, &reads)(n, before, round)
    };
    let fitted = rounds(
        start,
        &grid,
        MaskedPlaneWarmStart::NotGiven,
        &MaskedPlaneNormalOptions::default(),
        &Progress::none(),
        ahead,
    )
    .expect("no reader error");
    assert_eq!(fitted.outcome, MaskedPlaneOutcome::MaxRounds);
    assert_eq!(fitted.steps.len(), 25);
    assert_eq!(reads.get(), 26, "the plane of the last step is read back");
    // Each step is 0.6 of a tilt of 5°, all one way.
    let turned = degrees(start, fitted.normal);
    let stepped: f64 = fitted.steps.iter().sum();
    assert!((turned - stepped).abs() < 1e-6, "{turned} of {stepped}");
    assert!((74.0..76.0).contains(&turned), "{turned}");
}

/// A round whose cells carry no texture has no member to fit, and one whose
/// reference does not see the plane has nothing to read: either way the fit
/// ends where the round started, with no step and no state.
#[test]
fn no_member_cells_or_no_reference_keeps_the_start() {
    let grid = grid();
    let start = Vector3::new(0.05, 0.0, 1.0).normalize();
    let options = MaskedPlaneNormalOptions::default();
    let flat = |n: Vector3<f64>, before: Option<&[MaskedPlaneCellClass]>, _: u32| -> ReadResult {
        let (x, y) = axes(n);
        let views = views(&grid, |_| 0.0, |_| [0.0; 3]);
        let analysis = summarise(
            &ReferenceCells::covering(vec![1.0; grid.cells()]),
            &views,
            &grid,
            before,
        );
        Ok(Some(Reading {
            analysis,
            normal: n,
            x_axis: x,
            y_axis: y,
            plane: test_plane(n, x, y),
            slots: Vec::new(),
            max_angle_deg: 0.0,
            cell_positions: None,
        }))
    };
    let fitted = rounds(
        start,
        &grid,
        MaskedPlaneWarmStart::NotGiven,
        &options,
        &Progress::none(),
        flat,
    )
    .expect("no reader error");
    assert_eq!(fitted.outcome, MaskedPlaneOutcome::TooFewCells);
    assert!(fitted.steps.is_empty() && fitted.last.is_none());
    assert_eq!(fitted.normal, start);

    let unseen =
        |_: Vector3<f64>, _: Option<&[MaskedPlaneCellClass]>, _: u32| -> ReadResult { Ok(None) };
    let fitted = rounds(
        start,
        &grid,
        MaskedPlaneWarmStart::NotGiven,
        &options,
        &Progress::none(),
        unseen,
    )
    .expect("no reader error");
    assert_eq!(fitted.outcome, MaskedPlaneOutcome::NoReference);
    assert_eq!(fitted.normal, start);
    assert!(fitted.state.is_none());
}

/// A cell near a bar keeps the class it had at the reading before: a member
/// 3.5 σ off the plane stays a member until it clears the 3 σ bar by the
/// hysteresis's 1 σ, an off cell 2.5 σ off stays off until it falls that far
/// under it, and the χ² bar of 4 moves by the same factor, 4/3, either way.
/// With no reading before, the plain bars class each cell.
#[test]
fn a_cell_near_a_bar_keeps_the_class_it_had() {
    let grid = grid();
    let cell = at(&grid, 5, 5);
    // Unit information along both axes: a height's σ is 1 / √(Σ |b|²), and
    // a few σ of height moves the widest view well over the 1 px bar.
    let unit = [1.0, 0.0, 1.0];
    let sigma = 1.0
        / PARALLAX
            .iter()
            .map(|b| b[0] * b[0] + b[1] * b[1])
            .sum::<f64>()
            .sqrt();
    let class_of = |views: &[ViewCells], before: Option<MaskedPlaneCellClass>| {
        let earlier = before.map(|c| {
            let mut classes = vec![MaskedPlaneCellClass::Member; grid.cells()];
            classes[cell] = c;
            classes
        });
        summarise(
            &ReferenceCells::covering(vec![1.0; grid.cells()]),
            views,
            &grid,
            earlier.as_deref(),
        )
        .classes[cell]
    };
    let at_height = |z: f64| views(&grid, |k| if k == cell { z * sigma } else { 0.0 }, |_| unit);
    use MaskedPlaneCellClass::{Member, NoHeight, Off};
    let high = at_height(3.5);
    assert_eq!(class_of(&high, None), Off);
    assert_eq!(class_of(&high, Some(Member)), Member);
    assert_eq!(class_of(&high, Some(Off)), Off);
    let low = at_height(2.5);
    assert_eq!(class_of(&low, None), Member);
    assert_eq!(class_of(&low, Some(Off)), Off);
    assert_eq!(class_of(&low, Some(Member)), Member);

    // A shift across the first view's parallax is no height and costs its
    // whole square as χ², over the five degrees of freedom of three views'
    // two directions less the height.
    let misfit = |chi2: f64| {
        let mut v = views(&grid, |_| 0.0, |_| unit);
        v[0].shift[cell] = [0.0, (5.0 * chi2).sqrt()];
        v
    };
    let over = misfit(4.5);
    assert_eq!(class_of(&over, None), NoHeight);
    assert_eq!(class_of(&over, Some(Member)), Member);
    let under = misfit(3.5);
    assert_eq!(class_of(&under, None), Member);
    assert_eq!(class_of(&under, Some(NoHeight)), NoHeight);
}

/// A fit can stop with too few member cells after it has stepped: the first
/// round's cells are textured and fit a tilt, the second's carry no texture.
/// The fit ends `TooFewCells` where its step left the plane, not at its
/// start, and the step is counted.
#[test]
fn too_few_cells_after_a_step_keeps_where_the_step_left_the_plane() {
    let grid = grid();
    let start = Vector3::z();
    let target = Vector3::new(0.15, -0.1, 1.0).normalize();
    let reads = std::cell::Cell::new(0);
    let mut textured = reader(&grid, target, |_| 0.9, &reads);
    let options = MaskedPlaneNormalOptions::default();
    let fading = |n: Vector3<f64>, before: Option<&[MaskedPlaneCellClass]>, round: u32| {
        if round == 0 {
            return textured(n, before, round);
        }
        let (x, y) = axes(n);
        let analysis = summarise(
            &ReferenceCells::covering(vec![1.0; grid.cells()]),
            &views(&grid, |_| 0.0, |_| [0.0; 3]),
            &grid,
            before,
        );
        Ok(Some(Reading {
            analysis,
            normal: n,
            x_axis: x,
            y_axis: y,
            plane: test_plane(n, x, y),
            slots: Vec::new(),
            max_angle_deg: 0.0,
            cell_positions: None,
        }))
    };
    let fitted = rounds(
        start,
        &grid,
        MaskedPlaneWarmStart::NotGiven,
        &options,
        &Progress::none(),
        fading,
    )
    .expect("no reader error");
    assert_eq!(fitted.outcome, MaskedPlaneOutcome::TooFewCells);
    assert_eq!(fitted.steps.len(), 1);
    assert!(
        (degrees(fitted.normal, start) - fitted.steps[0]).abs() < 1e-9,
        "the answer is the stepped plane: {}° from the start, step {}°",
        degrees(fitted.normal, start),
        fitted.steps[0]
    );
}

/// A plane through the origin with the given axes, for a synthetic reading.
fn test_plane(n: Vector3<f64>, x: Vector3<f64>, y: Vector3<f64>) -> CommonPlane {
    CommonPlane {
        point: Vector3::zeros(),
        normal: n,
        x_axis: x,
        y_axis: y,
        spacing: 1.0,
    }
}

/// A grey level in `[0, 1)` that is the same value on every platform: a
/// lattice of hashed integers three samples apart, bilinear between them,
/// computed with operations whose results IEEE 754 fixes.
fn exact_texture(x: f64, y: f64) -> f64 {
    let lattice = |i: f64, j: f64| {
        let (i, j) = (i as i64, j as i64);
        (i * i * 31 + j * j * 17 + i * j * 7 + i * 13 + j * 29).rem_euclid(251) as f64 / 251.0
    };
    let (u, v) = (x / 3.0, y / 3.0);
    let (i, j) = (u.floor(), v.floor());
    let (fx, fy) = (u - i, v - j);
    let top = lattice(i, j) * (1.0 - fx) + lattice(i + 1.0, j) * fx;
    let bottom = lattice(i, j + 1.0) * (1.0 - fx) + lattice(i + 1.0, j + 1.0) * fx;
    top * (1.0 - fy) + bottom * fy
}

/// The cell search's reading of one view, pinned to the last bit: how many
/// cells it measures, each cell's shift and each cell's ZNCC at the plane.
/// Every operation behind them is one whose result IEEE 754 fixes (sums,
/// products, quotients and square roots, and no library function), so the
/// numbers are the same on every platform, and a change to the search that
/// moves any of them, by the order of a sum or otherwise, fails here.
///
/// The view holds the reference's content moved by a shift that differs from
/// cell to cell. The reference is flat over its top-left corner, where a cell
/// has no texture to search for, and the view lacks its bottom-right corner,
/// where a cell's search meets a missing sample.
#[test]
fn the_cell_search_reads_the_same_shifts_and_scores_to_the_last_bit() {
    let grid = grid();
    let side = grid.side + 2 * grid.margin;
    let crop = |grey: &dyn Fn(f64, f64) -> Option<f64>, centre: Vector3<f64>| {
        let read: Vec<Option<f64>> = (0..side * side)
            .map(|k| grey((k % side) as f64, (k / side) as f64))
            .collect();
        Crop {
            image: GrayImage::new(
                side as u32,
                side as u32,
                read.iter().map(|g| g.unwrap_or(0.0) as f32).collect(),
            )
            .unwrap(),
            valid: read.iter().map(Option::is_some).collect(),
            centre,
            angle_deg: 0.0,
            stored: None,
        }
    };
    let reference_crop = crop(
        &|x, y| {
            Some(if x < 16.0 && y < 16.0 {
                0.5
            } else {
                exact_texture(x, y)
            })
        },
        Vector3::new(0.0, 0.0, 4.0),
    );
    let far = side as f64 - 14.0;
    let view_crop = crop(
        &|x, y| {
            (x < far || y < far)
                .then(|| exact_texture(x - 1.25 - 0.03125 * y, y + 0.75 + 0.015625 * x))
        },
        Vector3::new(1.0, 0.0, 4.0),
    );
    let reference = ReferenceCells::new(&reference_crop, &grid);
    let plane = test_plane(Vector3::z(), Vector3::x(), Vector3::y());
    let read = |progress: &Progress<'_>| {
        let views = read_views(
            &reference,
            reference_crop.centre,
            &[&view_crop],
            &plane,
            &grid,
            None,
            progress,
        );
        let v = &views[0];
        let measured = v.ok.iter().filter(|&&ok| ok).count();
        let scored = v.match_at_plane.iter().filter(|z| z.is_finite()).count();
        let bits = v
            .shift
            .iter()
            .flatten()
            .chain(&v.match_at_plane)
            .fold(0xcbf2_9ce4_8422_2325u64, |h, x| {
                (h ^ x.to_bits()).wrapping_mul(0x0000_0100_0000_01b3)
            });
        (
            measured,
            scored,
            v.shift[60].map(f64::to_bits),
            v.match_at_plane[60].to_bits(),
            bits,
        )
    };
    let pinned = read(&Progress::none());
    assert_eq!(grid.cells(), 121);
    // How many cells are measured and how many have a score at the plane,
    // the centre cell's shift and score, then every cell's.
    assert_eq!(
        pinned,
        (
            90,
            114,
            [4_592_694_089_295_004_887, 4_581_406_652_719_123_182],
            4_607_103_620_042_616_831,
            5_796_662_811_033_297_752,
        )
    );
    // A detailed run searches for the offsets and the cells in two passes
    // and reads the same.
    assert_eq!(read(&Progress::none().detailed(true)), pinned);
}

/// The colour test of the demo scene's five-view points, read from its
/// photographs.
fn demo_colour_test() -> std::sync::Arc<ColourTest> {
    use crate::reconstruction::inconsistent_colour::tests::{demo, demo_pixels, Photographs};
    let photographs = Photographs::new(demo(), &demo_pixels());
    let views: Vec<ProjectedImage<'_>> = photographs.views().into_iter().flatten().collect();
    let edited = EditedReconstruction::new(std::sync::Arc::new(demo().clone()));
    let pool = crate::camera::sampler::test_pool();
    match edited.base_colour_test(&views, pool, &Progress::none()) {
        Ok(BaseColourTest::Read(test)) => test,
        _ => panic!("the demo scene gives a colour test"),
    }
}

/// A stored colour that varies in level and in hue: three copies of
/// [`exact_texture`] at places far apart, each within 60 to 180 levels.
fn exact_colour(x: f64, y: f64) -> [u8; 3] {
    let channel = |dx: f64, dy: f64| (60.0 + 120.0 * exact_texture(x + dx, y + dy)).round() as u8;
    [
        channel(0.0, 0.0),
        channel(301.0, 47.0),
        channel(89.0, 613.0),
    ]
}

/// A view's crop over `grid` with its stored samples, every one on its
/// photograph and none clipped: the colour `colour(x, y)` at sample
/// `[x, y]`, at one photograph pixel per sample, from the camera centre
/// `centre`.
fn colour_crop_of(
    grid: &CellGrid,
    colour: &dyn Fn(f64, f64) -> [u8; 3],
    centre: Vector3<f64>,
) -> Crop {
    use super::crops::StoredCrop;
    let side = grid.side + 2 * grid.margin;
    let at = |k: usize| ((k % side) as f64, (k / side) as f64);
    let rgb: Vec<[u8; 3]> = (0..side * side).map(|k| colour(at(k).0, at(k).1)).collect();
    let grey = rgb
        .iter()
        .map(|c| (f32::from(c[0]) + f32::from(c[1]) + f32::from(c[2])) / 765.0)
        .collect();
    Crop {
        image: GrayImage::new(side as u32, side as u32, grey).unwrap(),
        valid: vec![true; side * side],
        centre,
        angle_deg: 0.0,
        stored: Some(StoredCrop {
            rgb,
            // Every crop of these tests at one place in the photograph, so
            // that the colour model's vignetting is the same for each.
            positions: (0..side * side)
                .map(|k| Some([100.0 + at(k).0 as f32, 100.0 + at(k).1 as f32]))
                .collect(),
            clipped: vec![false; side * side],
            scale: 1.0,
        }),
    }
}

/// One view read against a reference over [`grid`], both of image 0 of the
/// demo scene's colour test: by colour where `by_colour`, and by ZNCC
/// otherwise.
fn read_one(test: &ColourTest, reference: &Crop, view: &Crop, by_colour: bool) -> ViewCells {
    let grid = grid();
    let cells = ReferenceCells::new(reference, &grid);
    let plane = test_plane(Vector3::z(), Vector3::x(), Vector3::y());
    let reference_colour = colour_crop(test, 0, reference, true).unwrap();
    let view_colour = colour_crop(test, 0, view, false).unwrap();
    let views = [&view_colour];
    let colour = ColourCrops {
        test,
        policy: FlaggedViewPolicy::STRICT,
        reference: &reference_colour,
        views: &views,
    };
    read_views(
        &cells,
        reference.centre,
        &[view],
        &plane,
        &grid,
        by_colour.then_some(&colour),
        &Progress::none(),
    )
    .swap_remove(0)
}

#[test]
fn the_colour_search_finds_a_known_displacement() {
    let test = demo_colour_test();
    let grid = grid();
    let (reference_centre, view_centre) =
        (Vector3::new(0.0, 0.0, 4.0), Vector3::new(1.0, 0.0, 4.0));
    let reference = colour_crop_of(&grid, &exact_colour, reference_centre);
    // The view shows the reference's content 2 samples to the right and 1
    // up.
    let displaced = |x: f64, y: f64| exact_colour(x - 2.0, y + 1.0);
    let view = colour_crop_of(&grid, &displaced, view_centre);
    // The view's offset takes the displacement, and no cell has a shift
    // left.
    let reference_colour = colour_crop(&test, 0, &reference, true).unwrap();
    let view_colour = colour_crop(&test, 0, &view, false).unwrap();
    let (pair, offset) = colour::offset_of(
        &test,
        &reference_colour,
        &view_colour,
        &grid,
        &Progress::none(),
    );
    assert!((offset[0] - 2.0).abs() < 0.1, "{offset:?}");
    assert!((offset[1] + 1.0).abs() < 0.1, "{offset:?}");
    let read = read_one(&test, &reference, &view, true);
    let measured: Vec<usize> = (0..grid.cells()).filter(|&k| read.ok[k]).collect();
    assert!(measured.len() > 100, "{} cells measured", measured.len());
    for &k in &measured {
        let [x, y] = read.shift[k];
        assert!(
            x.abs() < 0.25 && y.abs() < 0.25,
            "cell {k}: {:?}",
            read.shift[k]
        );
    }
    // Read with no offset taken, every cell's own search finds the
    // displacement.
    let plane = test_plane(Vector3::z(), Vector3::x(), Vector3::y());
    let cells = colour::read_view_at(
        &test,
        FlaggedViewPolicy::STRICT,
        reference_centre,
        &view,
        &pair,
        [0.0; 2],
        &plane,
        &grid,
        &Progress::none(),
    );
    let measured: Vec<usize> = (0..grid.cells()).filter(|&k| cells.ok[k]).collect();
    assert!(measured.len() > 100, "{} cells measured", measured.len());
    for &k in &measured {
        let [x, y] = cells.shift[k];
        assert!(
            (x - 2.0).abs() < 0.25 && (y + 1.0).abs() < 0.25,
            "cell {k}: {:?}",
            cells.shift[k]
        );
    }
}

#[test]
fn a_brighter_view_is_measured_by_zncc_and_not_by_colour() {
    let test = demo_colour_test();
    let grid = grid();
    let (reference_centre, view_centre) =
        (Vector3::new(0.0, 0.0, 4.0), Vector3::new(1.0, 0.0, 4.0));
    let reference = colour_crop_of(&grid, &exact_colour, reference_centre);
    let same = colour_crop_of(&grid, &exact_colour, view_centre);
    // The reference's content, 75 levels brighter in every channel, which
    // is twice the demo scene's bar on `q` at these colours.
    let lit = |x: f64, y: f64| exact_colour(x, y).map(|c| c + 75);
    let brighter = colour_crop_of(&grid, &lit, view_centre);
    let count = |cells: &ViewCells| cells.ok.iter().filter(|&&ok| ok).count();
    let matched = |cells: &ViewCells| {
        let read: Vec<f64> = (cells.match_at_plane.iter().copied())
            .filter(|m| m.is_finite())
            .collect();
        assert!(read.len() > 100, "{} cells read at the plane", read.len());
        read.iter().sum::<f64>() / read.len() as f64
    };

    // By ZNCC, which takes each window's mean out, the brighter view is
    // measured in the cells the same view is, and matches as well at the
    // plane.
    let (zncc_same, zncc_brighter) = (
        read_one(&test, &reference, &same, false),
        read_one(&test, &reference, &brighter, false),
    );
    assert!(count(&zncc_same) > 100);
    assert_eq!(zncc_brighter.ok, zncc_same.ok);
    assert!((matched(&zncc_brighter) - matched(&zncc_same)).abs() < 1e-4);

    // By colour the two views are compared as they are. The same view is
    // measured in those cells and matches at the plane; the brighter one is
    // measured in none, and its match at the plane is lower by far more than
    // the fall the read-back refuses a step at.
    let (colour_same, colour_brighter) = (
        read_one(&test, &reference, &same, true),
        read_one(&test, &reference, &brighter, true),
    );
    assert!(count(&colour_same) > 100);
    assert!(matched(&colour_same) > 0.99, "{}", matched(&colour_same));
    assert_eq!(count(&colour_brighter), 0);
    let drop = READ_BACK_DROP;
    assert!(
        matched(&colour_brighter) < matched(&colour_same) - 10.0 * drop,
        "{} against {}",
        matched(&colour_brighter),
        matched(&colour_same)
    );
}

#[test]
fn the_strict_policy_reads_the_limits_of_clearing_inconsistent_colour() {
    use crate::reconstruction::inconsistent_colour::{
        MAX_FLAGGED_SHARE_FLAT, MAX_FLAGGED_SHARE_SURFACE,
    };
    let policy = FlaggedViewPolicy::STRICT;
    // Of 1,000 places compared, the most a view may be flagged at and stay
    // under each limit, and one more.
    for (limit, measured) in [
        (MAX_FLAGGED_SHARE_SURFACE, true),
        (MAX_FLAGGED_SHARE_FLAT, false),
    ] {
        let most = (limit * 1000.0).floor() as usize;
        assert!((1..1000).contains(&most));
        assert!(!policy.over_limit(most, 1000, measured));
        assert!(policy.over_limit(most + 1, 1000, measured));
    }
    assert!(!policy.over_limit(0, 0, true));
}

#[test]
fn a_cell_of_unbalanced_texture_is_weighted_by_the_shift_a_shared_colour_error_causes() {
    let test = demo_colour_test();
    let grid = grid();
    let (reference_centre, view_centre) =
        (Vector3::new(0.0, 0.0, 4.0), Vector3::new(1.0, 0.0, 4.0));
    let grey = |level: f64| [level.round() as u8; 3];
    // Two textures that change along x alone. A ramp's gradients all point
    // one way, so a colour error common to a cell moves its match along x.
    // A wave of the cell's own width has gradients that sum to nothing over
    // a cell, so the same error moves nothing. The ramp's gradients are the
    // larger, so without the shared error its information would be the
    // greater.
    let ramp = |x: f64, _: f64| grey(60.0 + 2.0 * x);
    let wave = |x: f64, _: f64| grey(120.0 + 4.0 * (std::f64::consts::TAU * x / 8.0).sin());
    let information_along_x = |colour: &dyn Fn(f64, f64) -> [u8; 3]| {
        let reference = colour_crop_of(&grid, colour, reference_centre);
        let view = colour_crop_of(&grid, colour, view_centre);
        let read = read_one(&test, &reference, &view, true);
        let measured: Vec<f64> = (0..grid.cells())
            .filter(|&k| read.ok[k])
            .map(|k| read.information[k][0])
            .collect();
        assert!(measured.len() > 100, "{} cells measured", measured.len());
        let mut sorted = measured;
        crate::numeric::median_in_place(&mut sorted)
    };
    let (ramp, wave) = (information_along_x(&ramp), information_along_x(&wave));
    assert!(ramp > 0.0);
    assert!(wave > 1.5 * ramp, "wave {wave}, ramp {ramp}");
}

#[test]
fn a_shared_colour_error_takes_information_along_the_summed_gradient_alone() {
    let close = |a: Sym2, b: Sym2| (0..3).all(|k| (a[k] - b[k]).abs() < 1e-9 * (1.0 + b[k].abs()));
    let information = [100.0, 0.0, 100.0];
    let whole = [50.0, 0.0, 50.0];
    // No shared error, or gradients that sum to nothing: the information as
    // it was.
    assert!(close(
        colour::with_shared_error(information, whole, [0.0; 3]),
        information
    ));
    // A shared error of variance 0.25 over gradients that sum to 20 along
    // x moves the match by a variance of `0.25 · 20² / 50² = 0.04` along x:
    // the information there is `1 / (1/100 + 0.04) = 20`, and along y as it
    // was.
    let shared = [0.25 * 400.0, 0.0, 0.0];
    assert!(close(
        colour::with_shared_error(information, whole, shared),
        [20.0, 0.0, 100.0]
    ));
    // A texture that informs x alone, with a whole tensor of that
    // direction alone.
    assert!(close(
        colour::with_shared_error([100.0, 0.0, 0.0], [50.0, 0.0, 0.0], shared),
        [20.0, 0.0, 0.0]
    ));
    // The same turned by an angle: the answer turns with it.
    let (c, s) = (0.8_f64, 0.6_f64);
    let turned = |t: Sym2| -> Sym2 {
        [
            c * c * t[0] - 2.0 * c * s * t[1] + s * s * t[2],
            c * s * (t[0] - t[2]) + (c * c - s * s) * t[1],
            s * s * t[0] + 2.0 * c * s * t[1] + c * c * t[2],
        ]
    };
    let unequal = [100.0, 0.0, 25.0];
    assert!(close(
        colour::with_shared_error(turned(unequal), turned(whole), turned(shared)),
        turned(colour::with_shared_error(unequal, whole, shared))
    ));
    // No information to start with gives none.
    assert_eq!(colour::with_shared_error([0.0; 3], whole, shared), [0.0; 3]);
}

#[test]
fn a_clipped_sample_is_searched_and_not_counted_by_the_cells_test() {
    let test = demo_colour_test();
    let grid = grid();
    let (reference_centre, view_centre) =
        (Vector3::new(0.0, 0.0, 4.0), Vector3::new(1.0, 0.0, 4.0));
    let clipped = |mut crop: Crop| {
        let stored = crop.stored.as_mut().unwrap();
        stored.clipped = vec![true; stored.clipped.len()];
        crop
    };
    let count = |cells: &ViewCells| cells.ok.iter().filter(|&&ok| ok).count();
    let reference = colour_crop_of(&grid, &exact_colour, reference_centre);
    // A view whose every sample has a clipped pixel under it, showing the
    // reference's content two samples to the right: its offset is found as
    // an unclipped view's is, and its cells are measured.
    let displaced = |x: f64, y: f64| exact_colour(x - 2.0, y);
    let view = clipped(colour_crop_of(&grid, &displaced, view_centre));
    let reference_colour = colour_crop(&test, 0, &reference, true).unwrap();
    let view_colour = colour_crop(&test, 0, &view, false).unwrap();
    let (_, offset) = colour::offset_of(
        &test,
        &reference_colour,
        &view_colour,
        &grid,
        &Progress::none(),
    );
    assert!(
        (offset[0] - 2.0).abs() < 0.1 && offset[1].abs() < 0.1,
        "{offset:?}"
    );
    assert!(count(&read_one(&test, &reference, &view, true)) > 100);
    // The colour test reads no clipped texel, so the cell's test counts no
    // sample of a view 75 levels brighter that is clipped everywhere, where
    // it refuses every cell of the same view unclipped.
    let lit = |x: f64, y: f64| exact_colour(x, y).map(|c| c + 75);
    let brighter = colour_crop_of(&grid, &lit, view_centre);
    assert_eq!(count(&read_one(&test, &reference, &brighter, true)), 0);
    assert!(count(&read_one(&test, &reference, &clipped(brighter), true)) > 100);
}

/// Rows of cell positions that are straight-line maps of the grid: 11 cells
/// a side, the reference's 4 px a cell step from `[100, 200]` and one other
/// view's sheared, from `[300, 50]`.
fn straight_rows() -> Vec<Vec<[f32; 2]>> {
    let row = |at: fn(f64, f64) -> [f64; 2]| {
        (0..121)
            .map(|k| at((k % 11) as f64, (k / 11) as f64).map(|c| c as f32))
            .collect()
    };
    vec![row(reference_at), row(view_at)]
}

fn reference_at(i: f64, j: f64) -> [f64; 2] {
    [100.0 + 4.0 * i, 200.0 + 4.0 * j]
}

fn view_at(i: f64, j: f64) -> [f64; 2] {
    [300.0 + 3.0 * i + j, 50.0 - 0.5 * i + 3.5 * j]
}

fn positions_of(rows: &[Vec<[f32; 2]>]) -> MaskedPlaneCellPositions<'_> {
    MaskedPlaneCellPositions {
        images: &[7, 3],
        cell_side: 8,
        cells_per_side: 11,
        rows,
    }
}

fn apart(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// A place between cells is read through the row of the view that names it:
/// named by the reference's pixel, the other view's answer is where its own
/// map puts that grid place, and named by the other view's pixel, the
/// reference's is. The naming row's entry is the pixel it was given.
#[test]
fn cell_positions_are_read_at_a_place_between_cells() {
    let rows = straight_rows();
    let cells = positions_of(&rows);
    for (i, j) in [(4.3, 6.7), (1.2, 8.9), (5.0, 5.0)] {
        let by_reference = cells.at_pixel(0, reference_at(i, j)).expect("a place");
        assert_eq!(by_reference[0], Some(reference_at(i, j)));
        let off = apart(by_reference[1].expect("an answer"), view_at(i, j));
        assert!(off < 1e-6, "{off} px at {i}, {j}");
        let by_view = cells.at_pixel(1, view_at(i, j)).expect("a place");
        assert_eq!(by_view[1], Some(view_at(i, j)));
        let off = apart(by_view[0].expect("an answer"), reference_at(i, j));
        assert!(off < 1e-6, "{off} px at {i}, {j}");
    }
}

/// A place has an answer up to where the cells about it lie to one side:
/// 0.3 cell steps past the outer cells' centres it has one, and so has a
/// place 0.4 steps in from a corner of them, while 0.7 steps past them,
/// and far outside the read square, there is none.
#[test]
fn cell_positions_have_no_answer_outside_the_read_square() {
    let rows = straight_rows();
    let cells = positions_of(&rows);
    for (i, j) in [(-0.3, 5.3), (10.3, 3.4), (5.6, 10.3), (0.4, 0.4)] {
        let read = cells.at_pixel(0, reference_at(i, j)).expect("a place");
        let off = apart(read[1].expect("an answer"), view_at(i, j));
        assert!(off < 1e-6, "{off} px at {i}, {j}");
    }
    for (i, j) in [(-0.7, 5.3), (10.7, 3.4), (5.6, -0.7), (-40.0, 5.3)] {
        assert_eq!(cells.at_pixel(0, reference_at(i, j)), None, "at {i}, {j}");
    }
}

/// A view has an answer at a place from eight matched cells about it and
/// none from seven; the reference, which has every cell, still names the
/// place.
#[test]
fn cell_positions_need_eight_matched_cells_about_a_place() {
    let mut rows = straight_rows();
    for (k, cell) in rows[1].iter_mut().enumerate() {
        let (i, j) = (k % 11, k / 11);
        let ring = i.abs_diff(5) <= 1 && j.abs_diff(5) <= 1 && (i, j) != (5, 5);
        if !ring {
            *cell = [f32::NAN; 2];
        }
    }
    let at = reference_at(5.2, 4.9);
    let read = positions_of(&rows).at_pixel(0, at).expect("a place");
    let off = apart(read[1].expect("eight cells answer"), view_at(5.2, 4.9));
    assert!(off < 1e-6, "{off} px");
    rows[1][4 * 11 + 4] = [f32::NAN; 2];
    let read = positions_of(&rows).at_pixel(0, at).expect("a place");
    assert_eq!(read, vec![Some(at), None]);
    // The view cannot name a place its own cells do not cover.
    assert_eq!(positions_of(&rows).at_pixel(1, view_at(5.2, 4.9)), None);
}

/// A cell matched 3 px from its place, and another 2 px from its own, are
/// left out of the fit: the answer at a place beside them is the answer
/// without the wrong matches, where a fit of all 25 cells is 0.27 px from
/// it.
#[test]
fn a_wrongly_matched_cell_is_left_out_of_the_answer() {
    let mut rows = straight_rows();
    rows[1][5 * 11 + 5][0] += 3.0;
    rows[1][6 * 11 + 4][1] -= 2.0;
    let read = positions_of(&rows)
        .at_pixel(0, reference_at(5.2, 5.4))
        .expect("a place");
    let off = apart(read[1].expect("an answer"), view_at(5.2, 5.4));
    assert!(off < 1e-6, "{off} px");
}

/// No input panics: a row past the last, a pixel that is not finite, rows
/// that are not one per view of every cell, and a grid of fewer than two
/// cells a side or more than the rows hold, each have no answer.
#[test]
fn cell_positions_of_no_grid_have_no_answer() {
    let rows = straight_rows();
    let cells = positions_of(&rows);
    let at = reference_at(5.0, 5.0);
    assert!(cells.at_pixel(0, at).is_some());
    assert_eq!(cells.at_pixel(2, at), None);
    assert_eq!(cells.at_pixel(0, [f64::NAN, 0.0]), None);
    assert_eq!(cells.at_pixel(0, [f64::INFINITY, 0.0]), None);
    let none = |cells: MaskedPlaneCellPositions<'_>| assert_eq!(cells.at_pixel(0, at), None);
    none(MaskedPlaneCellPositions {
        rows: &rows[..1],
        ..cells
    });
    none(MaskedPlaneCellPositions {
        images: &[7],
        ..cells
    });
    none(MaskedPlaneCellPositions {
        images: &[],
        rows: &[],
        ..cells
    });
    for cells_per_side in [0, 1, 10, 12, u32::MAX] {
        none(MaskedPlaneCellPositions {
            cells_per_side,
            ..cells
        });
    }
    let one: Vec<Vec<[f32; 2]>> = vec![vec![[1.0, 1.0]]; 2];
    assert_eq!(
        MaskedPlaneCellPositions {
            cells_per_side: 1,
            rows: &one,
            ..cells
        }
        .at_pixel(0, [1.0, 1.0]),
        None
    );
    // A cell of no samples is no reason to fail: the grid's step is not read
    // for an answer.
    let zero = MaskedPlaneCellPositions {
        cell_side: 0,
        ..cells
    };
    assert!(zero.at_pixel(0, at).is_some());
}

/// Leaving cells out takes the three passes it is given. Three cells of the
/// block are matched 300 px, 10 px and half a pixel from their places. The
/// first fit is pulled by the 300 px cell so far that the other two lie
/// within its bar; with that cell out, the 10 px cell hides the half pixel
/// one in the same way; the third pass leaves that one out, and the answer
/// is the answer without the three, within 10⁻⁶ px. Two passes leave it
/// 0.03 px off and one 0.9 px.
#[test]
fn wrongly_matched_cells_of_three_sizes_are_left_out_one_pass_each() {
    let mut rows = straight_rows();
    rows[1][5 * 11 + 5][0] += 300.0;
    rows[1][6 * 11 + 4][0] += 10.0;
    rows[1][4 * 11 + 6][0] += 0.5;
    let read = positions_of(&rows)
        .at_pixel(0, reference_at(5.2, 5.4))
        .expect("a place");
    let off = apart(read[1].expect("an answer"), view_at(5.2, 5.4));
    assert!(off < 1e-6, "{off} px");
}

/// A place is found to a thousandth of a cell step where the naming row is
/// not a straight-line map. The reference's row here bends, 0.3 px times
/// the square of the column, so one step from the nearest cell does not
/// land on the pixel. The pixel that row shows at a grid place is read by
/// naming the place through the other row, which is straight; named back
/// through the bent row at that pixel, the other row's answer is where its
/// map puts the place, within 10⁻⁶ px. Stopped at the first step shorter
/// than a cell, it is 0.06 to 0.09 px off.
#[test]
fn a_place_is_found_on_a_row_that_bends() {
    let mut rows = straight_rows();
    for (k, cell) in rows[0].iter_mut().enumerate() {
        let i = (k % 11) as f32;
        cell[0] += 0.3 * i * i;
    }
    let cells = positions_of(&rows);
    for (i, j) in [(4.4, 6.7), (5.5, 5.5), (6.45, 3.3)] {
        let shown = cells.at_pixel(1, view_at(i, j)).expect("a place")[0].expect("an answer");
        let back = cells.at_pixel(0, shown).expect("a place");
        let off = apart(back[1].expect("an answer"), view_at(i, j));
        assert!(off < 1e-6, "{off} px at {i}, {j}");
    }
}

/// A row whose cells about a place lie on one point of its photograph, or
/// on one line of it, has no answer there, and cannot name a place: such
/// positions say nothing of where the place is. A row is not refused for
/// being small: the other view's map shrunk until a cell step spans 0.017
/// px of its photograph still answers, within a thousandth of a pixel, and
/// shrunk to 0.007 px a step, under `MIN_STEP_PX`, it has no answer.
#[test]
fn cell_positions_that_span_no_area_have_no_answer() {
    let at = reference_at(5.2, 4.9);
    // `view_at` spans the square root of 11, 3.32 px, a cell step.
    let shrunk = |scale: f64| {
        let mut rows = straight_rows();
        for cell in &mut rows[1] {
            *cell = [0, 1].map(|c| (f64::from(cell[c]) * scale) as f32);
        }
        rows
    };
    let rows = shrunk(0.005);
    let read = positions_of(&rows).at_pixel(0, at).expect("a place");
    let wanted = view_at(5.2, 4.9).map(|c| c * 0.005);
    let off = apart(read[1].expect("a small row answers"), wanted);
    assert!(off < 1e-3, "{off} px");
    let rows = shrunk(0.002);
    let read = positions_of(&rows).at_pixel(0, at).expect("a place");
    assert_eq!(read, vec![Some(at), None]);
    let on_a_point = |_: usize| [0.0f32, 0.0];
    let on_a_line = |k: usize| [300.0 + 3.0 * (k % 11) as f32, 50.0 + 1.5 * (k % 11) as f32];
    for (case, flat) in [on_a_point as fn(usize) -> [f32; 2], on_a_line]
        .into_iter()
        .enumerate()
    {
        let mut rows = straight_rows();
        rows[1] = (0..121).map(flat).collect();
        let cells = positions_of(&rows);
        let read = cells.at_pixel(0, at).expect("a place");
        assert_eq!(read, vec![Some(at), None], "case {case}");
        assert_eq!(
            cells.at_pixel(1, flat(60).map(f64::from)),
            None,
            "case {case}"
        );
    }
}
