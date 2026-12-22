// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Every read through the render entry points equals the whole pyramid's,
//! bit for bit, through copied regions and through photograph tiles of
//! 32 px.

use std::sync::Arc;

use rayon::prelude::*;

use super::*;
use crate::camera::image::Gamma;
use crate::camera::remap::{sample_bilinear_u8, HeldLevel};
use crate::camera::sampler::grid::{affine_regions, grid_cells, grid_regions, sample_grid};
use crate::camera::sampler::test_support::{affine_map, copy, maps, photograph, Lcg, SAMPLERS};
use crate::camera::sampler::{render_tile, render_tile_with_grad_into, TILE_WINDOW_TILES};
use crate::camera::tiled_photograph::TileKey;
use crate::progress::Progress;

const TILE: u32 = 32;

/// The whole pyramid of `image`, and the same photograph cut into tiles of
/// [`TILE`] px.
fn sources(image: &ImageU8) -> (Arc<ImageU8Pyramid>, TiledPhotograph) {
    let levels = ImageU8Pyramid::full_levels(image.width(), image.height());
    let pyramid = Arc::new(ImageU8Pyramid::build(image, levels, Gamma::SRGB).unwrap());
    let source = TiledPhotograph::cut(&pyramid, TILE);
    (pyramid, source)
}

/// A pool every read fits in, and one no read fits in.
fn pools() -> [(RegionPool, bool); 2] {
    [
        (RegionPool::with_capacity(u64::MAX), true),
        (RegionPool::with_capacity(0), false),
    ]
}

fn grad_bits(image: &ImageF32WithGrad) -> Vec<u32> {
    [image.value(), image.grad_x(), image.grad_y()]
        .iter()
        .flat_map(|b| b.iter().map(|v| v.to_bits()))
        .collect()
}

#[test]
fn every_value_and_gradient_render_equals_the_whole_pyramid() {
    let image = photograph(200, 150);
    let (pyramid, source) = sources(&image);
    let mut copied = 0;
    let mut tiled = 0;
    for (m, map) in maps(200, 150).into_iter().enumerate() {
        for sampler in SAMPLERS {
            let mut whole_map = copy(&map);
            let whole = render_tile(&pyramid, &mut whole_map, sampler);
            let mut whole_grad = ImageF32WithGrad::empty();
            render_tile_with_grad_into(&pyramid, &mut whole_map, sampler, &mut whole_grad);
            for (pool, fits) in pools() {
                let mut map = copy(&map);
                let (tile, path) = render_source_tile_path(
                    &mut ViewRegions::new(&source, &pool),
                    &mut map,
                    sampler,
                    &Progress::none(),
                )
                .expect("an in-memory read");
                assert_eq!(tile.data(), whole.data(), "map {m}, {sampler:?}, {path:?}");
                let mut grad = ImageF32WithGrad::empty();
                let grad_path = render_source_tile_with_grad_path(
                    &mut ViewRegions::new(&source, &pool),
                    &mut map,
                    sampler,
                    &mut grad,
                    &Progress::none(),
                )
                .expect("an in-memory read");
                assert_eq!(
                    grad_bits(&grad),
                    grad_bits(&whole_grad),
                    "map {m}, {sampler:?}"
                );
                for path in [path, grad_path] {
                    match path {
                        ReadPath::Copied { .. } => {
                            assert!(fits);
                            copied += 1;
                        }
                        ReadPath::Tiles(stats) => {
                            assert!(!fits);
                            assert!(stats.max_pinned <= TILE_WINDOW_TILES);
                            tiled += 1;
                        }
                        ReadPath::Reused { .. } => panic!("a fresh view keeps no regions"),
                    }
                }
            }
        }
    }
    assert!(copied > 0 && tiled > 0);
}

#[test]
fn the_tile_path_pins_no_more_than_its_window() {
    let image = photograph(256, 256);
    let (_, source) = sources(&image);
    // A Bilinear render over a large footprint reads level 0 across most of
    // the image's 64 tiles.
    let mut map = affine_map(32, [7.5, 0.5, 4.0, 0.3, 7.5, 6.0], 0);
    let pool = RegionPool::with_capacity(0);
    let (_, path) = render_source_tile_path(
        &mut ViewRegions::new(&source, &pool),
        &mut map,
        Sampler::Bilinear,
        &Progress::none(),
    )
    .unwrap();
    let ReadPath::Tiles(stats) = path else {
        panic!("an empty pool takes the tile path");
    };
    assert!(stats.fetched > TILE_WINDOW_TILES as u64, "{stats:?}");
    assert!(stats.max_pinned <= TILE_WINDOW_TILES, "{stats:?}");
}

/// A grid map stretched `stretch` times on a diagonal, from grid indices to
/// level pixels about `(cx, cy)`.
fn grid_map(stretch: f64, cx: f64, cy: f64, size: f64) -> [f64; 6] {
    let (p, q) = (0.5 * (stretch + 1.0), 0.5 * (stretch - 1.0));
    let half = size / 2.0;
    [p, q, cx - (p + q) * half, q, p, cy - (q + p) * half]
}

#[test]
fn the_cluster_grid_samplers_equal_their_whole_level_results() {
    let image = photograph(200, 150);
    let (pyramid, source) = sources(&image);
    let support: Vec<usize> = (0..25 * 25).filter(|p| p % 3 != 1).collect();
    for (level, stretch, cx, cy) in [
        (0, 4.0, 100.0, 75.0),
        (0, 16.0, 30.0, 140.0),
        (1, 8.0, 50.0, 37.0),
        (2, 1.0, 3.0, 3.0),
    ] {
        let a = grid_map(stretch, cx, cy, 25.0);
        let size = source.layout().level_size(level);
        for points in [
            GridPoints::Window {
                first: -3,
                size: 31,
            },
            GridPoints::Pixels {
                pixels: &support,
                resolution: 25,
            },
        ] {
            for edge in [GridEdge::Clamp, GridEdge::Missing, GridEdge::InFrame] {
                let whole = grid_cells(&a, points, edge, size)
                    .map(|cells| sample_grid(&HeldLevel::of(&pyramid, level), &cells));
                for (pool, _) in pools() {
                    let read = sample_source_grid(
                        &mut ViewRegions::new(&source, &pool),
                        &a,
                        level,
                        points,
                        edge,
                        &Progress::none(),
                    )
                    .unwrap();
                    let bits = |v: &Option<Vec<f32>>| {
                        v.as_ref()
                            .map(|v| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
                    };
                    assert_eq!(bits(&read), bits(&whole), "level {level}, {edge:?}");
                }
            }
        }
    }
}

#[test]
fn the_affine_fast_path_equals_its_whole_level_result() {
    let image = photograph(200, 150);
    let (pyramid, source) = sources(&image);
    let pixels: Vec<usize> = (0..24 * 24).filter(|p| p % 5 != 2).collect();
    for (level, sampler, stretch) in [
        (0, Sampler::Bilinear, 3.0),
        (1, Sampler::BilinearMip, 12.0),
        (0, Sampler::Anisotropic, 16.0),
        (0, Sampler::Anisotropic, 1.5),
    ] {
        let scale = f64::from(1u32 << level);
        let a = grid_map(stretch, 100.0 / scale, 75.0 / scale, 24.0)
            .map(|c| c * if level == 0 { 0.3 } else { 1.0 });
        let a = [a[0], a[1], a[2] + 70.0, a[3], a[4], a[5] + 50.0];
        let mut whole = vec![0f32; 3 * pixels.len()];
        if sampler == Sampler::Anisotropic {
            sample_support_affine_aniso(&*pyramid, &a, &pixels, 24, &mut whole);
        } else {
            sample_support_affine(&HeldLevel::of(&pyramid, level), &a, &pixels, 24, &mut whole);
        }
        for (pool, fits) in pools() {
            let mut out = vec![0f32; 3 * pixels.len()];
            let path = render_source_affine_path(
                &mut ViewRegions::new(&source, &pool),
                &a,
                level,
                &pixels,
                24,
                sampler,
                &mut out,
                &Progress::none(),
            )
            .unwrap();
            assert_eq!(matches!(path, ReadPath::Copied { .. }), fits);
            assert_eq!(out, whole, "{sampler:?}, level {level}");
        }
    }
}

/// Positions whose windows straddle tile corners and the image's corners,
/// and some off the image.
fn positions(w: u32, h: u32) -> Vec<[f32; 2]> {
    let mut rng = Lcg(5);
    let (wf, hf) = (w as f32, h as f32);
    let mut positions = vec![
        [0.2, 0.3],
        [wf - 0.1, hf - 0.4],
        [wf - 0.6, 0.1],
        [0.0, hf],
        [-3.0, -2.0],
        [wf + 5.0, hf + 7.0],
        [32.0, 32.0],
        [31.5, 32.5],
        [64.2, 31.9],
        [33.0, 95.6],
    ];
    for _ in 0..40 {
        positions.push([rng.range(-2.0, wf + 2.0), rng.range(-2.0, hf + 2.0)]);
    }
    positions
}

#[test]
fn read_source_samples_gives_the_bilinear_value_of_the_whole_level() {
    let image = photograph(200, 150);
    let (pyramid, source) = sources(&image);
    for level in [0, 1] {
        let img = pyramid.level(level);
        let positions = positions(img.width(), img.height());
        for border in [0, 1] {
            for (pool, fits) in pools() {
                let (samples, path) = read_source_samples_path(
                    &mut ViewRegions::new(&source, &pool),
                    level,
                    &positions,
                    border,
                    &Progress::none(),
                )
                .unwrap();
                assert_eq!(matches!(path, ReadPath::Copied { .. }), fits);
                let side = samples.side();
                let b = border as usize;
                for (k, &[x, y]) in positions.iter().enumerate() {
                    let window = samples.window(k).unwrap();
                    let [fx, fy] = samples.fractions(k).unwrap();
                    for c in 0..3 {
                        let v = |r: usize, q: usize| {
                            f32::from(window[((b + r) * side + b + q) * 3 + c])
                        };
                        let blended = (1.0 - fx) * (1.0 - fy) * v(0, 0)
                            + fx * (1.0 - fy) * v(0, 1)
                            + (1.0 - fx) * fy * v(1, 0)
                            + fx * fy * v(1, 1);
                        assert_eq!(
                            blended.to_bits(),
                            sample_bilinear_u8(img, x, y, c as u32).to_bits(),
                            "level {level}, border {border}, ({x}, {y})"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn read_source_rect_returns_the_rectangles_pixels() {
    let image = photograph(200, 150);
    let (pyramid, source) = sources(&image);
    for (level, rect) in [
        (
            0,
            LevelRect {
                x0: 0,
                y0: 0,
                x1: 200,
                y1: 150,
            },
        ),
        (
            0,
            LevelRect {
                x0: 30,
                y0: 31,
                x1: 97,
                y1: 66,
            },
        ),
        (
            0,
            LevelRect {
                x0: 190,
                y0: 140,
                x1: 200,
                y1: 150,
            },
        ),
        (
            1,
            LevelRect {
                x0: 15,
                y0: 0,
                x1: 80,
                y1: 33,
            },
        ),
    ] {
        let img = pyramid.level(level);
        let mut expected = Vec::new();
        for y in rect.y0..rect.y1 {
            for x in rect.x0..rect.x1 {
                for c in 0..3 {
                    expected.push(img.get_pixel(x, y, c).unwrap());
                }
            }
        }
        for (pool, fits) in pools() {
            let read = read_source_rect(&source, &pool, level, rect, &Progress::none()).unwrap();
            assert_eq!(read.image().data(), &expected[..]);
            assert_eq!(pool.held_bytes() > 0, fits);
            drop(read);
            assert_eq!(pool.held_bytes(), 0);
        }
    }
    let pool = RegionPool::with_capacity(0);
    for (level, rect) in [
        (
            0,
            LevelRect {
                x0: 5,
                y0: 5,
                x1: 5,
                y1: 9,
            },
        ),
        (
            0,
            LevelRect {
                x0: 0,
                y0: 0,
                x1: 201,
                y1: 9,
            },
        ),
        (
            9,
            LevelRect {
                x0: 0,
                y0: 0,
                x1: 1,
                y1: 1,
            },
        ),
    ] {
        assert!(matches!(
            read_source_rect(&source, &pool, level, rect, &Progress::none()),
            Err(PhotographReadError::OutOfRange { .. })
        ));
    }
}

#[test]
fn source_samples_answer_none_for_a_position_past_the_read() {
    let image = photograph(40, 30);
    let (_, source) = sources(&image);
    let pool = RegionPool::with_capacity(u64::MAX);
    let positions = [[3.2, 4.7], [20.0, 11.5]];
    for border in [0, 1] {
        let samples = read_source_samples(
            &mut ViewRegions::new(&source, &pool),
            0,
            &positions,
            border,
            &Progress::none(),
        )
        .unwrap();
        assert_eq!(samples.len(), 2);
        let side = 2 + 2 * border as usize;
        assert_eq!(samples.window(1).map(<[u8]>::len), Some(side * side * 3));
        assert!(samples.fractions(1).is_some());
        for k in [2, usize::MAX] {
            assert_eq!(samples.window(k), None, "border {border}, k {k}");
            assert_eq!(samples.fractions(k), None, "border {border}, k {k}");
        }
    }
}

#[test]
fn sample_source_grid_refuses_points_it_cannot_read_without_panicking() {
    let image = photograph(40, 30);
    let (_, source) = sources(&image);
    let pool = RegionPool::with_capacity(u64::MAX);
    let near = [1.0, 0.0, 0.5, 0.0, 1.0, 0.5];
    let read = |a: &[f64; 6], points: GridPoints<'_>, edge: GridEdge| {
        sample_source_grid(
            &mut ViewRegions::new(&source, &pool),
            a,
            0,
            points,
            edge,
            &Progress::none(),
        )
    };
    for points in [
        GridPoints::Window {
            first: 0,
            size: usize::MAX,
        },
        GridPoints::Pixels {
            pixels: &[0, 1],
            resolution: 0,
        },
    ] {
        assert!(matches!(
            read(&near, points, GridEdge::Clamp),
            Err(PhotographReadError::OutOfRange { .. })
        ));
    }
    // Grid indices from `i64::MAX`, and a map that moves small indices
    // 10^30 px, land far off the photograph: `Missing` marks every sample,
    // `InFrame` refuses the grid, and `Clamp` reads the last pixel.
    let last: Vec<f32> = (0..3)
        .map(|c| f32::from(image.get_pixel(39, 29, c).unwrap()))
        .collect();
    let small = GridPoints::Window { first: 0, size: 2 };
    let from_max = GridPoints::Window {
        first: i64::MAX,
        size: 2,
    };
    let far = [1.0, 0.0, 1e30, 0.0, 1.0, 1e30];
    for (a, points) in [(&near, from_max), (&far, small)] {
        let missing = read(a, points, GridEdge::Missing).unwrap().unwrap();
        assert_eq!(missing.len(), 4 * 3);
        assert!(missing.iter().all(|v| v.is_nan()));
        assert_eq!(read(a, points, GridEdge::InFrame).unwrap(), None);
        let clamped = read(a, points, GridEdge::Clamp).unwrap().unwrap();
        assert_eq!(clamped, last.repeat(4));
    }
}

#[test]
fn a_kernel_calls_renders_never_hold_more_than_its_pool() {
    let image = photograph(200, 150);
    let (pyramid, source) = sources(&image);
    let maps = maps(200, 150);
    let typical = {
        let mut map = copy(&maps[0]);
        required_regions(&mut map, Sampler::Anisotropic, source.layout())
            .grown(REGION_REUSE_MARGIN)
            .byte_len(3)
    };
    // Room for about three renders at once.
    let pool = RegionPool::with_capacity(3 * typical);
    let threads = rayon::ThreadPoolBuilder::new()
        .num_threads(8)
        .build()
        .unwrap();
    let results: Vec<(usize, ReadPath, bool)> = threads.install(|| {
        (0..8)
            .into_par_iter()
            .flat_map(|outer| {
                (0..maps.len())
                    .into_par_iter()
                    .map(|m| {
                        let sampler = SAMPLERS[(outer + m) % 3];
                        let mut map = copy(&maps[m]);
                        let (tile, path) = render_source_tile_path(
                            &mut ViewRegions::new(&source, &pool),
                            &mut map,
                            sampler,
                            &Progress::none(),
                        )
                        .unwrap();
                        let whole = render_tile(&pyramid, &mut map, sampler);
                        let grown = required_regions(&mut map, sampler, source.layout())
                            .grown(REGION_REUSE_MARGIN)
                            .byte_len(3);
                        let equal = tile.data() == whole.data();
                        let path = match path {
                            ReadPath::Copied { bytes } => {
                                assert_eq!(bytes, grown);
                                path
                            }
                            tiles => tiles,
                        };
                        (m, path, equal)
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    });
    assert!(results.iter().all(|&(_, _, equal)| equal));
    let stats = pool.stats();
    assert!(stats.peak_bytes <= pool.capacity(), "{stats:?}");
    // A render whose regions fit the pool alone, as the typical one's do,
    // fails to reserve only while another read holds copied bytes, so some
    // read copies. Whether any read takes the tile path depends on how
    // many renders the scheduler overlaps; a full pool taking the tile path
    // is checked in `kept_regions_are_counted_in_the_pool_and_released_when_dropped`.
    assert!(stats.copied_reads > 0, "{stats:?}");
    assert_eq!(stats.copied_reads + stats.tiled_reads, results.len() as u64);
    assert_eq!(pool.held_bytes(), 0);
}

#[test]
fn the_grid_affine_and_sample_reads_need_no_more_than_their_exact_regions() {
    // The copied path reads regions grown by the margin, which would hide a
    // region one tap short; these reads take exactly the regions computed.
    let image = photograph(200, 150);
    let (pyramid, source) = sources(&image);
    let layout = source.layout();
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();

    // The cluster grids.
    let support: Vec<usize> = (0..25 * 25).collect();
    for (level, stretch, cx, cy) in [(0, 6.0, 100.0, 75.0), (1, 3.0, 40.0, 30.0)] {
        let a = grid_map(stretch, cx, cy, 25.0);
        let points = GridPoints::Pixels {
            pixels: &support,
            resolution: 25,
        };
        let cells = grid_cells(&a, points, GridEdge::Missing, layout.level_size(level)).unwrap();
        let mut regions = LevelRegions::new(layout);
        grid_regions(&mut regions, level, &cells);
        let held = copy_regions(&source, &regions, &Progress::none()).unwrap();
        assert_eq!(
            bits(&sample_grid(&HeldLevel::of(&held, level), &cells)),
            bits(&sample_grid(&HeldLevel::of(&pyramid, level), &cells))
        );
    }

    // The affine fast path, bilinear and anisotropic.
    let pixels: Vec<usize> = (0..24 * 24).collect();
    for (level, aniso, a) in [
        (1, false, [1.7, 0.4, 30.0, -0.3, 1.5, 20.0]),
        (0, true, [6.0, 5.0, 40.0, 5.0, 6.0, 10.0]),
    ] {
        let mut regions = LevelRegions::new(layout);
        affine_regions(&mut regions, &a, level, aniso, &pixels, 24);
        let held = copy_regions(&source, &regions, &Progress::none()).unwrap();
        let mut whole = vec![0f32; 3 * pixels.len()];
        let mut read = vec![0f32; 3 * pixels.len()];
        if aniso {
            sample_support_affine_aniso(&*pyramid, &a, &pixels, 24, &mut whole);
            sample_support_affine_aniso(&held, &a, &pixels, 24, &mut read);
        } else {
            sample_support_affine(&HeldLevel::of(&pyramid, level), &a, &pixels, 24, &mut whole);
            sample_support_affine(&HeldLevel::of(&held, level), &a, &pixels, 24, &mut read);
        }
        assert_eq!(bits(&read), bits(&whole), "aniso {aniso}");
    }

    // The 4 x 4 windows of positions well inside the image, so every region
    // edge is an inner edge.
    let positions: Vec<[f32; 2]> = (0..20)
        .map(|k| [60.0 + 3.7 * k as f32, 50.0 + 1.9 * k as f32])
        .collect();
    let regions = LevelRegions::for_samples(layout, 0, &positions, 1);
    let held = copy_regions(&source, &regions, &Progress::none()).unwrap();
    let (held, whole) = (HeldLevel::of(&held, 0), HeldLevel::of(&pyramid, 0));
    for &[x, y] in &positions {
        let (x0, y0, _, _) = bilinear_cell(x, y);
        for r in -1..3 {
            for q in -1..3 {
                let mut a = Vec::new();
                let mut b = Vec::new();
                held.with_pixel(x0 + q, y0 + r, |p| a.extend_from_slice(p));
                whole.with_pixel(x0 + q, y0 + r, |p| b.extend_from_slice(p));
                assert_eq!(a, b, "({x}, {y}) at {q}, {r}");
            }
        }
    }
}

#[test]
fn a_read_past_the_tiles_a_photograph_holds_is_refused() {
    // Level 0 whole, levels 1 and 2 not held: a read of level 2 is an error
    // on either path, not the black of a level the photograph does not hold.
    let pyramid = ImageU8Pyramid::build(&photograph(64, 64), 3, Gamma::SRGB).unwrap();
    let whole = TiledPhotograph::cut(&pyramid, TILE);
    let (cols, rows) = whole.layout().tiles(0);
    let level_0 =
        (0..rows).flat_map(|row| (0..cols).map(move |col| TileKey { level: 0, col, row }));
    let source = TiledPhotograph::from_tiles(
        whole.layout().clone(),
        level_0.map(|key| whole.tile(key, &Progress::none()).unwrap()),
    )
    .unwrap();
    for (pool, _) in pools() {
        let mut map = affine_map(16, [4.0, 0.0, 0.0, 0.0, 4.0, 0.0], 0);
        assert!(matches!(
            render_source_tile(
                &mut ViewRegions::new(&source, &pool),
                &mut map,
                Sampler::BilinearMip,
                &Progress::none()
            ),
            Err(PhotographReadError::NeedsTiles { .. })
        ));
        let mut map = affine_map(16, [1.0, 0.0, 8.0, 0.0, 1.0, 8.0], 0);
        assert!(render_source_tile(
            &mut ViewRegions::new(&source, &pool),
            &mut map,
            Sampler::BilinearMip,
            &Progress::none()
        )
        .is_ok());
    }
}

/// A photograph that holds its tiles decodes nothing, so a read of it never
/// polls the caller's `Progress`: given a cancelled one, every entry point
/// reads, through copied regions and through the tile path, what it reads
/// given `Progress::none()`.
#[test]
fn a_photograph_that_holds_its_tiles_reads_the_same_under_a_cancelled_progress() {
    use std::sync::atomic::AtomicBool;

    use crate::patch::cluster_refine::{sample_source_member_grid, ClusterRefineParams};
    use crate::patch::reference_view::source_clipped_share;

    let image = photograph(200, 150);
    let (_, source) = sources(&image);
    let flag = AtomicBool::new(true);
    let cancelled = Progress::none().cancelled_by(&flag);
    assert!(cancelled.is_cancelled());
    let pixels: Vec<usize> = (0..24 * 24).filter(|p| p % 5 != 2).collect();
    let grid = grid_map(4.0, 100.0, 75.0, 25.0);
    let affine = grid_map(3.0, 100.0, 75.0, 24.0).map(|c| c * 0.3);
    let positions = positions(200, 150);
    let rect = LevelRect {
        x0: 20,
        y0: 30,
        x1: 150,
        y1: 110,
    };
    let outline = [[40.5, 30.0], [150.0, 52.5], [130.5, 120.0], [35.0, 99.5]];
    let params = ClusterRefineParams::default();
    let mut tiled = 0;
    for (pool, fits) in pools() {
        // Every read through each entry point, as bytes, with how it read.
        let read = |progress: &Progress<'_>| {
            let view = || ViewRegions::new(&source, &pool);
            let mut out: Vec<Vec<u8>> = Vec::new();
            let mut paths = Vec::new();
            for sampler in SAMPLERS {
                let map = affine_map(16, [1.5, 0.2, 78.0, -0.1, 1.5, 58.0], 0);
                let (tile, path) =
                    render_source_tile_path(&mut view(), &mut copy(&map), sampler, progress)
                        .expect("a photograph that holds its tiles");
                out.push(tile.data().to_vec());
                paths.push(path);
                let mut grad = ImageF32WithGrad::empty();
                let path = render_source_tile_with_grad_path(
                    &mut view(),
                    &mut copy(&map),
                    sampler,
                    &mut grad,
                    progress,
                )
                .expect("a photograph that holds its tiles");
                out.push(
                    grad_bits(&grad)
                        .iter()
                        .flat_map(|b| b.to_le_bytes())
                        .collect(),
                );
                paths.push(path);
                let mut values = vec![0f32; 3 * pixels.len()];
                let path = render_source_affine_path(
                    &mut view(),
                    &affine,
                    0,
                    &pixels,
                    24,
                    sampler,
                    &mut values,
                    progress,
                )
                .expect("a photograph that holds its tiles");
                out.push(values.iter().flat_map(|v| v.to_le_bytes()).collect());
                paths.push(path);
            }
            let points = GridPoints::Window {
                first: -3,
                size: 31,
            };
            let (samples, path) =
                sample_source_grid_path(&mut view(), &grid, 0, points, GridEdge::Clamp, progress)
                    .expect("a photograph that holds its tiles")
                    .expect("a grid in frame");
            out.push(samples.iter().flat_map(|v| v.to_le_bytes()).collect());
            paths.push(path);
            let (samples, path) = read_source_samples_path(&mut view(), 0, &positions, 1, progress)
                .expect("a photograph that holds its tiles");
            out.push(
                (0..samples.len())
                    .flat_map(|k| samples.window(k).unwrap().to_vec())
                    .collect(),
            );
            paths.push(path);
            let rect = read_source_rect(&source, &pool, 0, rect, progress)
                .expect("a photograph that holds its tiles");
            out.push(rect.image().data().to_vec());
            let member = sample_source_member_grid(
                &mut view(),
                [100.0, 75.0],
                [[3.0, 0.5], [-0.4, 2.5]],
                &params,
                progress,
            )
            .expect("a photograph that holds its tiles")
            .expect("a member grid");
            out.push(member.iter().flat_map(|v| v.to_le_bytes()).collect());
            let share = source_clipped_share(&source, &outline, progress)
                .expect("a photograph that holds its tiles")
                .expect("an outline of four points");
            out.push(share.to_le_bytes().to_vec());
            (out, paths)
        };
        let (reads, paths) = read(&cancelled);
        let (expected, _) = read(&Progress::none());
        assert_eq!(reads, expected, "a pool that fits: {fits}");
        for path in paths {
            match path {
                ReadPath::Copied { .. } => assert!(fits, "{path:?}"),
                ReadPath::Tiles(_) => {
                    assert!(!fits, "{path:?}");
                    tiled += 1;
                }
                ReadPath::Reused { .. } => panic!("a fresh view keeps no regions"),
            }
        }
    }
    assert!(tiled > 0);
}
