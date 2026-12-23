// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests of the cell registration kernel through its own interface: a
//! reference given as planes of samples and a working patch given as
//! interleaved samples, with no cluster or render behind them. The piecewise
//! refinement's tests cover the same code as it runs inside that stage.

use super::*;

/// A band-limited texture with fine terms, so every cell carries texture.
fn texture(x: f64, y: f64) -> f64 {
    127.0
        + 40.0 * (0.11 * x + 0.06 * y + 1.3).sin()
        + 28.0 * (0.05 * x - 0.12 * y + 0.7).sin()
        + 20.0 * (0.17 * x + 0.13 * y + 2.9).sin()
        + 10.0 * (0.29 * x - 0.23 * y + 0.4).cos()
        + 15.0 * (0.83 * x + 0.47 * y + 0.2).sin()
        + 12.0 * (-0.52 * x + 0.88 * y + 1.1).sin()
}

const R: u32 = 24;
const BOUND: f32 = 2.0;

fn gates() -> CellGateOptions {
    CellGateOptions {
        min_cell_zncc: 0.8,
        min_cell_curvature: 0.02,
    }
}

/// The reference square: one plane of `R×R` samples of `f`.
fn reference(f: impl Fn(f64, f64) -> f64) -> Vec<f32> {
    let r = R as usize;
    (0..r * r)
        .map(|p| f((p % r) as f64, (p / r) as f64) as f32)
        .collect()
}

/// A one-channel working patch whose content at grid position `g` is the
/// reference's at `g − d`, so every cell's content lies at its placement plus
/// `d`.
fn working_patch(layout: &CellLayout, d: [f64; 2]) -> WorkingPatch {
    let side = layout.patch_side();
    let m = layout.margin as f64;
    let samples: Vec<f32> = (0..side * side)
        .map(|p| {
            let (x, y) = ((p % side) as f64 - m, (p / side) as f64 - m);
            texture(x - d[0], y - d[1]) as f32
        })
        .collect();
    WorkingPatch::new(side, 1, &samples)
}

#[test]
fn a_shifted_render_registers_every_cell_at_the_shift() {
    let layout = CellLayout::new(R, BOUND);
    let templates = CellTemplates::from_planes(&reference(texture), 1, &layout);
    let d = [0.3, -0.4];
    let patch = working_patch(&layout, d);
    let readings = read_cells(
        &templates,
        &[0],
        &patch,
        &layout,
        &gates(),
        &Progress::none(),
    );
    for (row, line) in readings.iter().enumerate() {
        for (col, rd) in line.iter().enumerate() {
            assert_eq!(rd.status, CellStatus::Fitted, "cell ({row}, {col})");
            assert!(rd.zncc > 0.95, "cell ({row}, {col}): {}", rd.zncc);
            let err = (rd.shift[0] - d[0]).hypot(rd.shift[1] - d[1]);
            assert!(err < 0.15, "cell ({row}, {col}): {:?}", rd.shift);
        }
    }
    let pass = fit_pass(readings, &layout).expect("a fit");
    assert_eq!(pass.model, UpdateModel::Affine);
    assert!(pass.weights.iter().flatten().all(|&w| w > 0.0));
    let at_centre = pass.update.moves([0.0, 0.0]);
    assert!((at_centre[0] - d[0]).abs() < 0.1 && (at_centre[1] - d[1]).abs() < 0.1);
}

#[test]
fn the_bars_and_the_bound_refuse_cells() {
    let layout = CellLayout::new(R, BOUND);
    let templates = CellTemplates::from_planes(&reference(texture), 1, &layout);

    // A ZNCC bar no score reaches refuses every cell for ZNCC, with its
    // shift still measured.
    let patch = working_patch(&layout, [0.0, 0.0]);
    let strict = CellGateOptions {
        min_cell_zncc: 1.5,
        ..gates()
    };
    for rd in read_cells(
        &templates,
        &[0],
        &patch,
        &layout,
        &strict,
        &Progress::none(),
    )
    .iter()
    .flatten()
    {
        assert_eq!(rd.status, CellStatus::RefusedZncc);
        assert!(rd.shift.iter().all(|v| v.is_finite()));
    }

    // Content moved by the whole search bound peaks on the bound.
    let patch = working_patch(&layout, [2.0, 0.0]);
    for rd in read_cells(
        &templates,
        &[0],
        &patch,
        &layout,
        &gates(),
        &Progress::none(),
    )
    .iter()
    .flatten()
    {
        assert_eq!(rd.status, CellStatus::RefusedBound);
        assert!(rd.shift.iter().all(|v| v.is_nan()));
    }

    // A flat reference refuses every cell for curvature before any search.
    let flat = CellTemplates::from_planes(&reference(|_, _| 100.0), 1, &layout);
    let patch = working_patch(&layout, [0.0, 0.0]);
    for rd in read_cells(&flat, &[0], &patch, &layout, &gates(), &Progress::none())
        .iter()
        .flatten()
    {
        assert_eq!(rd.status, CellStatus::RefusedCurvature);
    }
    assert!(fit_pass(
        read_cells(&flat, &[0], &patch, &layout, &gates(), &Progress::none()),
        &layout
    )
    .is_none());
}

/// A grey level in `[0, 251)` that is the same value on every platform: a
/// lattice of hashed integers three samples apart, bilinear between them,
/// computed with operations whose results IEEE 754 fixes.
fn exact_texture(x: f64, y: f64, seed: i64) -> f64 {
    let lattice = |i: f64, j: f64| {
        let (i, j) = (i as i64, j as i64);
        (i * i * 31 + j * j * 17 + i * j * 7 + i * 13 + j * 29 + seed * 101).rem_euclid(251) as f64
    };
    let (u, v) = (x / 3.0, y / 3.0);
    let (i, j) = (u.floor(), v.floor());
    let (fx, fy) = (u - i, v - j);
    let top = lattice(i, j) * (1.0 - fx) + lattice(i + 1.0, j) * fx;
    let bottom = lattice(i, j + 1.0) * (1.0 - fx) + lattice(i + 1.0, j + 1.0) * fx;
    top * (1.0 - fy) + bottom * fy
}

/// The bit patterns of `values` folded into one number, in order.
fn fold_bits(values: impl IntoIterator<Item = f64>) -> u64 {
    values.into_iter().fold(0xcbf2_9ce4_8422_2325, |h, v| {
        (h ^ v.to_bits()).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// A search scores every whole shift with the value [`window_zncc_at`] gives
/// that shift's window read on its own, to the last bit, and those values
/// are the ones pinned here: the cross term of each window is summed over the
/// template's samples in row-major order, whichever way it is read. A change
/// to that order, or to how a window's sums are read, moves the pinned
/// numbers.
///
/// Two template channels, the second flat over the left half of the square,
/// so that the three cells on the left have one textured channel and the
/// others two.
#[test]
fn a_search_scores_each_shift_as_its_window_alone_scores_and_the_scores_are_pinned() {
    let layout = CellLayout::new(R, BOUND);
    let r = R as usize;
    let side = layout.patch_side();
    let m = layout.margin as f64;
    let second = |x: f64, y: f64| {
        if x > r as f64 / 2.0 {
            exact_texture(x, y, 2)
        } else {
            90.0
        }
    };
    let square: Vec<f32> = (0..2 * r * r)
        .map(|k| {
            let (c, p) = (k / (r * r), k % (r * r));
            let (x, y) = ((p % r) as f64, (p / r) as f64);
            (if c == 0 {
                exact_texture(x, y, 1)
            } else {
                second(x, y)
            }) as f32
        })
        .collect();
    let templates = CellTemplates::from_planes(&square, 2, &layout);
    // The reference's content moved by a fraction of a sample.
    let samples = |hole: Option<usize>| -> Vec<f32> {
        (0..side * side)
            .flat_map(|p| {
                let (x, y) = ((p % side) as f64 - m - 0.75, (p / side) as f64 - m + 0.5);
                if hole == Some(p) {
                    [f32::NAN; 2]
                } else {
                    [exact_texture(x, y, 1) as f32, second(x, y) as f32]
                }
            })
            .collect()
    };
    let patch = WorkingPatch::new(side, 2, &samples(None));
    let b = layout.bounds;
    let n = layout.reach as i64;
    let mut alone = Vec::new();
    for row in 0..3 {
        for col in 0..3 {
            let tc = &templates.cells[row][col];
            let origin = [b[col] + layout.margin, b[row] + layout.margin];
            let size = [b[col + 1] - b[col], b[row + 1] - b[row]];
            let scores = score_shifts(
                tc,
                &[0, 1],
                &patch,
                origin,
                size,
                layout.reach,
                &Progress::none(),
            )
            .expect("every shift is scored");
            for dy in -n..=n {
                for dx in -n..=n {
                    let at = [
                        (origin[0] as i64 + dx) as usize,
                        (origin[1] as i64 + dy) as usize,
                    ];
                    let z = window_zncc_at(tc, &[0, 1], &patch, at, size).expect("no hole");
                    assert_eq!(
                        scores.at([dx, dy]).to_bits(),
                        z.to_bits(),
                        "cell ({row}, {col}) at ({dx}, {dy}): {} against {z}",
                        scores.at([dx, dy])
                    );
                    alone.push(z);
                }
            }
        }
    }
    // The centre cell at no shift and one sample to the right, then every
    // score of the nine cells.
    let centre = 4 * 25 + 12;
    assert_eq!(alone.len(), 9 * 25);
    assert_eq!(
        [
            alone[centre].to_bits(),
            alone[centre + 1].to_bits(),
            fold_bits(alone),
        ],
        [
            4_605_566_399_897_869_102,
            4_604_581_084_871_163_135,
            10_692_414_764_400_313_595,
        ]
    );

    // A cancel stops a search, which then has no answer.
    let cancel = std::sync::atomic::AtomicBool::new(true);
    assert_eq!(
        score_shifts(
            &templates.cells[0][0],
            &[0, 1],
            &patch,
            [layout.margin; 2],
            [b[1]; 2],
            layout.reach,
            &Progress::none().cancelled_by(&cancel),
        )
        .err(),
        Some(CellStatus::NotAttempted)
    );

    // A missing sample inside a search's span: no shift is scored, as the
    // windows that hold it score nothing on their own.
    let hole = (layout.margin + 2) * side + layout.margin + 2;
    let patch = WorkingPatch::new(side, 2, &samples(Some(hole)));
    let tc = &templates.cells[0][0];
    let origin = [layout.margin, layout.margin];
    let size = [b[1], b[1]];
    assert!(matches!(
        score_shifts(
            tc,
            &[0, 1],
            &patch,
            origin,
            size,
            layout.reach,
            &Progress::none()
        ),
        Err(CellStatus::NotAttempted)
    ));
    assert!(window_zncc_at(tc, &[0, 1], &patch, origin, size).is_none());
}
