// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Filling surface gaps, on a textured plane seen by four pinholes that look
//! at it from 25 degrees off its normal: which pairs of patches are sites
//! and which are refused and why, the fill-in a site gets and how it agrees
//! with its neighbours, a second run, the thread count, points at infinity,
//! the drops, a fill-in slow to settle (on a bumped, tilted surface of its
//! own, seen by six cameras), the refusals of a whole run, the stages and
//! cancellation.
//!
//! The patches are set by hand on the plane, each with a flat measured
//! surface, so a test of the site rule states its geometry exactly and reads
//! no photograph; only a site's fill-in is measured from the photographs.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

use sfmtool_sfmr_format::{default_visibility_row, PatchSurfaceStatus, PATCH_HEIGHT_EXCLUDED};

use super::scene::{fixture_of, with_unmeasured_surfaces, Scene, WORLD};
use super::textured_scene::{camera, centres, plane, DISTANCE};
use super::*;
use crate::bench::fill_surface_gaps::fill_surface_gaps_in;
use crate::bench::{
    fill_surface_gaps, FillInDrop, FillOutcome, FillSurfaceGapsError, FillSurfaceGapsOptions,
    FillSurfaceGapsReport,
};
use crate::camera::{PhotographReadError, TileKey, TiledPhotograph};
use crate::progress::Event;
use crate::reconstruction::bulk_point_order::tests::assert_the_point_order_changes_nothing;
use crate::reconstruction::bulk_point_order::BulkPointOrder;
use crate::reconstruction::data::TrackObservation;

/// The patches' half-extent: 12.5 px in a view facing the plane.
const HALF: f64 = 0.25;
/// The patch surfaces' resolution.
const R: usize = 24;

/// The plane's normal, toward the cameras.
fn normal() -> Vector3<f64> {
    Vector3::new(0.0, 0.0, -1.0)
}

/// The textured plane through [`WORLD`], seen by four cameras 25 degrees off
/// its normal, 90 degrees apart around it.
fn plane_scene() -> Scene {
    Scene::looking_at(
        &centres(normal(), 25.0, &[0.0, 90.0, 180.0, 270.0], DISTANCE),
        WORLD,
        camera(),
        plane(normal(), 30.0, 2.0),
    )
}

/// One scene for every test, which only read it.
fn scene() -> &'static Scene {
    static SCENE: OnceLock<Scene> = OnceLock::new();
    SCENE.get_or_init(plane_scene)
}

/// A patch set by hand.
#[derive(Clone)]
pub(super) struct Tile {
    /// Its centre, or its unit direction where `w` is 0.
    pub(super) centre: Point3<f64>,
    pub(super) normal: Vector3<f64>,
    pub(super) half: f64,
    pub(super) w: f64,
    /// The images that observe it.
    pub(super) images: Vec<u32>,
    pub(super) measured: bool,
}

/// A measured patch on the plane, `x` along world x from [`WORLD`], seen by
/// every image.
fn tile(x: f64) -> Tile {
    Tile {
        centre: WORLD + Vector3::new(x, 0.0, 0.0),
        normal: normal(),
        half: HALF,
        w: 1.0,
        images: vec![0, 1, 2, 3],
        measured: true,
    }
}

/// An `embedded_patches` value over `scene` holding `tiles`, each observed
/// at its exact projection, with a patch surface at [`R`]: flat and measured
/// for a measured tile, unmeasured otherwise.
pub(super) fn value_of(scene: &Scene, tiles: &[Tile]) -> SfmrReconstruction {
    let patch_of = |tile: &Tile| {
        if tile.w == 0.0 {
            OrientedPatch::from_infinity_direction(
                tile.centre,
                Vector3::new(0.0, 1.0, 0.0),
                [tile.half, tile.half],
            )
        } else {
            OrientedPatch::from_center_normal(
                tile.centre,
                tile.normal,
                Vector3::new(0.0, 1.0, 0.0),
                [tile.half, tile.half],
            )
        }
    };
    let mut recon = fixture_of(
        scene,
        tiles[0].centre,
        tiles[0].w,
        &[0],
        &patch_of(&tiles[0]),
    );
    let set = &mut recon.point_set;
    set.points = tiles
        .iter()
        .map(|tile| Point3D {
            position: tile.centre,
            w: tile.w,
            color: [120, 130, 140],
            rms_reprojection_error: 0.5,
            normal: if tile.w == 0.0 {
                Vector3::zeros()
            } else {
                tile.normal.cast()
            },
        })
        .collect();
    set.tracks = tiles
        .iter()
        .enumerate()
        .flat_map(|(p, tile)| {
            tile.images
                .iter()
                .map(move |&image_index| TrackObservation {
                    image_index,
                    point_index: p as u32,
                })
        })
        .collect();
    set.observation_counts = tiles.iter().map(|t| t.images.len() as u32).collect();
    let mut keypoints = ndarray::Array2::<f32>::zeros((set.tracks.len(), 2));
    let mut row = 0;
    for tile in tiles {
        for &image in &tile.images {
            let px = scene.project_homogeneous(image as usize, tile.centre, tile.w);
            keypoints[[row, 0]] = px[0] as f32;
            keypoints[[row, 1]] = px[1] as f32;
            row += 1;
        }
    }
    set.keypoints_xy = Some(keypoints);
    let n = tiles.len();
    let mut u = ndarray::Array2::<f32>::zeros((n, 3));
    let mut v = ndarray::Array2::<f32>::zeros((n, 3));
    for (p, tile) in tiles.iter().enumerate() {
        let [hu, hv] = patch_of(tile).stored_halfvecs();
        for c in 0..3 {
            u[[p, c]] = hu[c];
            v[[p, c]] = hv[c];
        }
    }
    set.patch_u_halfvec_xyz = Some(u);
    set.patch_v_halfvec_xyz = Some(v);
    recon.rebuild_derived_fields();
    let mut recon = with_unmeasured_surfaces(recon, R);
    let surface = Arc::make_mut(recon.point_set.patch_surface.as_mut().expect("surfaces"));
    for (p, tile) in tiles.iter().enumerate() {
        if tile.measured {
            surface.status[p] = PatchSurfaceStatus::Measured.code();
        }
    }
    recon
        .point_set
        .validate_patch_surface()
        .expect("the surfaces keep the format's rules");
    recon
}

fn run_with(
    scene: &Scene,
    recon: &SfmrReconstruction,
    options: &FillSurfaceGapsOptions,
) -> (SfmrReconstruction, FillSurfaceGapsReport) {
    fill_surface_gaps(
        recon,
        &scene.views(),
        &RegionPool::for_kernel_call(),
        options,
        &Progress::none(),
    )
    .expect("the run fills")
}

fn run(recon: &SfmrReconstruction) -> (SfmrReconstruction, FillSurfaceGapsReport) {
    run_with(scene(), recon, &FillSurfaceGapsOptions::default())
}

/// The run's refusal.
fn refused(
    recon: &SfmrReconstruction,
    views: &[crate::patch::normal_refine::ProjectedImage<'_>],
    options: &FillSurfaceGapsOptions,
) -> FillSurfaceGapsError {
    fill_surface_gaps(
        recon,
        views,
        &RegionPool::for_kernel_call(),
        options,
        &Progress::none(),
    )
    .err()
    .expect("refused")
}

/// Every count of the report against the others.
fn assert_counts_add_up(report: &FillSurfaceGapsReport) {
    assert_eq!(
        report.candidate_pairs,
        report.refusals.total() + report.sites.len(),
        "{report:?}"
    );
    assert_eq!(report.dropped, report.drops.total());
    assert_eq!(report.sites.len(), report.accepted + report.dropped);
    assert_eq!(report.fill_ins().count(), report.accepted);
}

/// Three patches in a row, two half-extents apart: two sites.
fn row_of_three() -> SfmrReconstruction {
    value_of(scene(), &[tile(-2.0 * HALF), tile(0.0), tile(2.0 * HALF)])
}

/// The run over [`row_of_three`] on the default pool, made once for the tests
/// that only read it.
fn filled_row() -> &'static (SfmrReconstruction, FillSurfaceGapsReport) {
    static FILLED: OnceLock<(SfmrReconstruction, FillSurfaceGapsReport)> = OnceLock::new();
    FILLED.get_or_init(|| run(&row_of_three()))
}

/// Each gap between two patches two half-extents apart on one plane gets a
/// fill-in: a new point after the value's own, on the plane, near the
/// midpoint, of the neighbours' size, with a measured surface that agrees
/// with both neighbours' within the noise bar, and the value's own points
/// are as they were.
#[test]
fn a_gap_between_two_patches_on_one_plane_is_filled() {
    let recon = row_of_three();
    let (out, report) = filled_row();
    assert_eq!(report.candidate_pairs, 2, "{report:?}");
    assert_eq!(report.refusals.total(), 0, "{report:?}");
    assert_eq!(report.accepted, 2, "{report:?}");
    assert_counts_add_up(report);
    assert_eq!(out.point_count(), 5);

    // The value's own points keep their places and their columns.
    for p in 0..3 {
        assert_eq!(out.point_set.points[p], recon.point_set.points[p]);
        assert_eq!(
            out.point_set.stored_patch_frame(p),
            recon.point_set.stored_patch_frame(p)
        );
    }
    let surface = out.point_set.patch_surface().expect("surfaces");
    let mut neighbours = Vec::new();
    for (k, (site, fill_in)) in report.fill_ins().enumerate() {
        neighbours.push(site.neighbours);
        // Written in the order of the sites, after the value's points.
        assert_eq!(fill_in.point, 3 + k as u32);
        let p = fill_in.point as usize;
        let midpoint = 0.5
            * (recon.point_set.points[site.neighbours[0] as usize]
                .position
                .coords
                + recon.point_set.points[site.neighbours[1] as usize]
                    .position
                    .coords);
        assert!((Vector3::from(site.centre) - midpoint).norm() < 1e-9);
        assert!((site.half_extent - HALF).abs() < 1e-6);
        let position = out.point_set.points[p].position.coords;
        assert_eq!(out.point_set.points[p].w, 1.0);
        // On the plane, and within a quarter of a half-extent of the
        // midpoint along it.
        assert!(
            (position.z - PLANE_Z).abs() < 0.02 * HALF,
            "{}",
            position.z - PLANE_Z
        );
        assert!((position - midpoint).norm() < 0.25 * HALF);
        let frame = out.point_set.stored_patch_frame(p).expect("a frame");
        let (u, v) = (
            Vector3::from(frame.u.map(f64::from)),
            Vector3::from(frame.v.map(f64::from)),
        );
        let half = u.cross(&v).norm().sqrt();
        assert!((half / HALF - 1.0).abs() < 0.1, "{half}");
        assert!(
            u.cross(&v).normalize().dot(&normal()) > 3f64.to_radians().cos(),
            "{:?}",
            u.cross(&v).normalize()
        );
        assert_eq!(surface.status_of(p), Some(PatchSurfaceStatus::Measured));
        assert_eq!(fill_in.views, 4);
        assert!(fill_in.included_share > 0.9, "{}", fill_in.included_share);
        // A quarter of the fill-in's square lies on each neighbour's.
        for agreement in fill_in.agreement {
            let agreement = agreement.expect("the fill-in overlaps both neighbours");
            assert!(agreement.texels > 100, "{agreement:?}");
            assert!(agreement.parallax_px.abs() < 0.15, "{agreement:?}");
            assert!(agreement.z.abs() < 1.5, "{agreement:?}");
        }
        assert!(fill_in.worst_abs_z().expect("two agreements") < 1.5);
    }
    neighbours.sort_unstable();
    assert_eq!(neighbours, [[0, 1], [1, 2]]);
    assert_eq!(
        (report.agreeing_with_both, report.noise_bar_sigmas),
        (2, 3.0)
    );
    out.point_set
        .validate_patch_surface()
        .expect("the surfaces keep the format's rules");
}

/// A second run over the first run's answer adds nothing: each pair the
/// first run filled is refused as covered, by its own fill-in.
#[test]
fn a_second_run_adds_nothing() {
    let (out, _) = filled_row();
    let (again, report) = run(out);
    assert!(report.sites.is_empty(), "{report:?}");
    assert!(report.refusals.covered >= 2, "{report:?}");
    assert_counts_add_up(&report);
    assert_eq!(again.point_count(), out.point_count());
    assert_eq!(
        again.content_xxh128().expect("hashes").content_xxh128,
        out.content_xxh128().expect("hashes").content_xxh128
    );
}

/// One thread and the default pool give the same value and the same report.
#[test]
fn one_thread_and_the_default_pool_give_the_same_value() {
    let (many, many_report) = filled_row();
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool");
    let (one, one_report) = pool.install(|| run(&row_of_three()));
    assert_eq!(
        one.content_xxh128().expect("hashes").content_xxh128,
        many.content_xxh128().expect("hashes").content_xxh128
    );
    assert_eq!(format!("{one_report:?}"), format!("{many_report:?}"));
}

/// The run measuring its fill-ins in the bulk kernels' point order of each
/// site's lower-index neighbour gives the value and report of a run over the
/// sites in their own order, and reads through the one pool its caller made.
/// The neighbours' references are in images that put the second site first.
#[test]
fn the_run_in_the_point_order_is_the_run_in_site_order() {
    let mut recon = row_of_three();
    recon.point_set.reference_observations = Some(vec![2, 0, 0]);
    // The site search reads no reference, so the sites are the row's.
    let (_, row_report) = filled_row();
    let lower: Vec<u32> = row_report
        .sites
        .iter()
        .map(|site| site.neighbours[0])
        .collect();
    assert_eq!(lower, [0, 1], "{row_report:?}");
    let order = BulkPointOrder::of_points(&recon.point_set, &lower);
    assert_eq!(order.positions(), [1, 0]);
    assert_the_point_order_changes_nothing(&order, |order, pool| {
        let (value, report) = fill_surface_gaps_in(
            &recon,
            &scene().views(),
            pool,
            &FillSurfaceGapsOptions::default(),
            Some(order),
            &Progress::none(),
        )
        .expect("the run fills");
        assert_eq!(report.accepted, 2, "{report:?}");
        format!(
            "{:?} {report:?}",
            value.content_xxh128().expect("hashes").content_xxh128
        )
    });
}

/// The run that finds no site returns the value's points as they were.
fn assert_nothing_filled(recon: &SfmrReconstruction) -> FillSurfaceGapsReport {
    let (out, report) = run(recon);
    assert!(report.sites.is_empty(), "{report:?}");
    assert_counts_add_up(&report);
    assert_eq!(out.point_count(), recon.point_count());
    report
}

/// Two patches whose surfaces are a third of a half-extent apart in depth
/// are a depth edge, at the default keypoint noise: the gap is several
/// pixels of parallax against a bar under half a pixel. With a keypoint noise
/// stated ten times larger the same pair is a site, and its fill-in, measured
/// from the photographs, lands on the plane they show: it agrees with the
/// neighbour that is on that plane and stands off the one set behind it by
/// the gap.
#[test]
fn a_depth_edge_is_refused_at_the_noise_bar() {
    let mut behind = tile(HALF);
    behind.centre.z += HALF / 3.0;
    let recon = value_of(scene(), &[tile(-HALF), behind]);
    let report = assert_nothing_filled(&recon);
    assert_eq!(report.candidate_pairs, 1);
    assert_eq!(report.refusals.depth_edge, 1, "{report:?}");

    let (_, report) = run_with(
        scene(),
        &recon,
        &FillSurfaceGapsOptions {
            keypoint_sigma_px: 1.0,
            ..FillSurfaceGapsOptions::default()
        },
    );
    assert_eq!(report.sites.len(), 1, "{report:?}");
    let gap = report.sites[0].gap_px;
    // Past the default bar of 3 · √2 · 0.1 px, and under the loosened one.
    assert!(gap > 0.43 && gap < 4.2, "{gap}");
    assert_counts_add_up(&report);
    let (_, fill_in) = report.fill_ins().next().expect("the fill-in is written");
    let [on_plane, behind] = fill_in.agreement.map(|a| a.expect("an overlap"));
    assert!(on_plane.parallax_px.abs() < 0.05, "{on_plane:?}");
    // In front of the neighbour behind the plane, on the side its normal
    // points to, by the gap.
    assert!(
        (behind.parallax_px - gap).abs() < 0.3 && behind.z > 1.5,
        "{behind:?} against {gap}"
    );
    assert_eq!(fill_in.worst_abs_z(), Some(behind.z));
    let agreeing_at =
        |bar| FillSurfaceGapsReport::of_sites(report.sites.clone(), bar).agreeing_with_both;
    assert_eq!((agreeing_at(1.5), agreeing_at(3.0)), (0, 1));
}

/// Two flat patches that meet at the midpoint at an angle are a crease, and
/// so are two that face away from each other.
#[test]
fn a_crease_is_refused() {
    // A roof: each half tilted 30 degrees about world y, the ridge at the
    // midpoint, where the two planes meet.
    let roof = |x: f64, degrees: f64| {
        let turn = nalgebra::Rotation3::from_axis_angle(&Vector3::y_axis(), degrees.to_radians());
        let mut t = tile(x);
        t.normal = turn * normal();
        // The plane through the ridge at `WORLD`, at this tile's centre.
        t.centre.z += x.abs() * degrees.abs().to_radians().tan();
        t
    };
    let recon = value_of(scene(), &[roof(-HALF, 30.0), roof(HALF, -30.0)]);
    let report = assert_nothing_filled(&recon);
    assert_eq!(report.refusals.crease, 1, "{report:?}");

    let mut away = tile(HALF);
    away.normal = -normal();
    let recon = value_of(scene(), &[tile(-HALF), away]);
    let report = assert_nothing_filled(&recon);
    assert_eq!(report.refusals.crease, 1, "{report:?}");

    // A roof whose halves are 100 degrees apart, with the slope test given a
    // bend no pair reaches: the two planes meet at the midpoint, so only the
    // rule that two patches more than 90 degrees apart bound no common
    // surface refuses the pair.
    let recon = value_of(scene(), &[roof(-HALF, 50.0), roof(HALF, -50.0)]);
    let (out, report) = run_with(
        scene(),
        &recon,
        &FillSurfaceGapsOptions {
            max_slope_difference: 1e6,
            ..FillSurfaceGapsOptions::default()
        },
    );
    assert!(report.sites.is_empty(), "{report:?}");
    assert_eq!(report.refusals.crease, 1, "{report:?}");
    assert_eq!(out.point_count(), 2);
}

/// A gap that already holds a patch is not filled, the pairs that overlap
/// are too close, and an unmeasured patch covers a gap as a measured one
/// does while being no neighbour of a site.
#[test]
fn a_gap_that_holds_a_patch_is_covered() {
    let recon = value_of(scene(), &[tile(-1.2 * HALF), tile(0.0), tile(1.2 * HALF)]);
    let report = assert_nothing_filled(&recon);
    assert_eq!(report.candidate_pairs, 3);
    assert_eq!(report.refusals.covered, 1, "{report:?}");
    assert_eq!(report.refusals.too_close, 2, "{report:?}");

    let mut unmeasured = tile(0.0);
    unmeasured.measured = false;
    let recon = value_of(scene(), &[tile(-1.2 * HALF), unmeasured, tile(1.2 * HALF)]);
    let report = assert_nothing_filled(&recon);
    assert_eq!(report.unmeasured_points, 1);
    assert_eq!(report.candidate_pairs, 1);
    assert_eq!(report.refusals.covered, 1, "{report:?}");
}

/// The other refusals of a pair: patches of dissimilar size, too few shared
/// images, and a surface with no texels facing the other patch.
#[test]
fn a_pair_is_refused_for_its_size_its_images_and_its_edge() {
    let mut large = tile(1.5 * HALF);
    large.half = 2.0 * HALF;
    let recon = value_of(scene(), &[tile(-1.5 * HALF), large]);
    let report = assert_nothing_filled(&recon);
    assert_eq!(report.refusals.dissimilar_size, 1, "{report:?}");

    // One shared image of two each.
    let (mut left, mut right) = (tile(-HALF), tile(HALF));
    left.images = vec![0, 1];
    right.images = vec![1, 2];
    let recon = value_of(scene(), &[left.clone(), right.clone()]);
    let report = assert_nothing_filled(&recon);
    assert_eq!(report.refusals.too_few_shared_images, 1, "{report:?}");
    // Two shared images of three each are over the default share of a half,
    // and under a share of 0.7.
    left.images = vec![0, 1, 2];
    right.images = vec![1, 2, 3];
    let mut recon = value_of(scene(), &[left, right]);
    let options = FillSurfaceGapsOptions {
        min_shared_share: 0.7,
        ..FillSurfaceGapsOptions::default()
    };
    let (_, report) = run_with(scene(), &recon, &options);
    assert_eq!(report.refusals.too_few_shared_images, 1, "{report:?}");

    // The left patch's surface excludes the columns that face the right
    // patch, which is along world x: the columns of the third of its square
    // on that side, and two more toward the centre.
    let toward_high_columns = recon.point_set.stored_patch_frame(0).expect("a frame").u[0] > 0.0;
    let surface = Arc::make_mut(recon.point_set.patch_surface.as_mut().expect("surfaces"));
    for y in 0..R {
        for x in R / 2 + 2..R {
            let x = if toward_high_columns { x } else { R - 1 - x };
            surface.height_codes_y_x[[0, y, x]] = PATCH_HEIGHT_EXCLUDED;
        }
    }
    let row: Vec<i8> = surface
        .height_codes_y_x
        .index_axis(ndarray::Axis(0), 0)
        .iter()
        .copied()
        .collect();
    let bits = default_visibility_row(&row);
    for k in 0..3 {
        surface
            .visibility_y_x_bits
            .row_mut(k)
            .assign(&ndarray::ArrayView1::from(&bits[..]));
    }
    recon
        .point_set
        .validate_patch_surface()
        .expect("the surfaces keep the format's rules");
    let report = assert_nothing_filled(&recon);
    assert_eq!(report.refusals.too_few_edge_texels, 1, "{report:?}");
}

/// Of two sites at one place, one is filled: four patches at the ends of a
/// plus, whose two opposite pairs both meet at its centre.
#[test]
fn of_two_sites_at_one_place_one_is_filled() {
    // Opposite patches are 2.06 half-extents apart and adjacent ones 1.46,
    // which is too close; each patch is 1.03 half-extents from the centre,
    // so none covers it.
    let arm = 1.03 * HALF;
    let at = |x: f64, y: f64| {
        let mut t = tile(x);
        t.centre.y += y;
        t
    };
    let recon = value_of(
        scene(),
        &[at(-arm, 0.0), at(arm, 0.0), at(0.0, -arm), at(0.0, arm)],
    );
    let (out, report) = run(&recon);
    assert_eq!(report.candidate_pairs, 6);
    assert_eq!(report.refusals.too_close, 4, "{report:?}");
    assert_eq!(report.refusals.next_to_site, 1, "{report:?}");
    assert_eq!(report.sites.len(), 1, "{report:?}");
    assert_counts_add_up(&report);
    assert_eq!(out.point_count(), 4 + report.accepted);
}

/// Points at infinity are skipped and counted: two directions two
/// half-extents apart, measured and seen by every image, are no pair, and a
/// run over them and a finite pair fills only the finite pair's gap.
#[test]
fn points_at_infinity_are_skipped_and_counted() {
    let half = 0.01;
    let direction = |x: f64| Tile {
        centre: Point3::from(Vector3::new(x, 0.0, 1.0).normalize()),
        normal: normal(),
        half,
        w: 0.0,
        images: vec![0, 1, 2, 3],
        measured: true,
    };
    let recon = value_of(scene(), &[direction(-half), direction(half)]);
    let report = assert_nothing_filled(&recon);
    assert_eq!(report.points_at_infinity, 2);
    assert_eq!(report.candidate_pairs, 0, "{report:?}");

    let recon = value_of(
        scene(),
        &[direction(-half), tile(-HALF), tile(HALF), direction(half)],
    );
    let (out, report) = run(&recon);
    assert_eq!(report.points_at_infinity, 2);
    assert_eq!(report.candidate_pairs, 1);
    assert_eq!(report.accepted, 1, "{report:?}");
    assert_eq!(report.sites[0].neighbours, [1, 2]);
    assert_eq!(out.point_set.points[0], recon.point_set.points[0]);
    assert_eq!(out.point_set.points[3], recon.point_set.points[3]);
    assert_eq!(out.point_set.points[4].w, 1.0);
    assert_counts_add_up(&report);
}

/// A fill-in is dropped, with its reason, where its fit has not settled,
/// where too few of its site's images see it, and where its measured surface
/// includes too little of its square.
#[test]
fn a_fill_in_that_fails_acceptance_is_dropped_with_its_reason() {
    let recon = value_of(scene(), &[tile(-HALF), tile(HALF)]);
    let dropped = |scene: &Scene, options: FillSurfaceGapsOptions| {
        let (out, report) = run_with(scene, &recon, &options);
        assert_eq!(out.point_count(), 2, "{report:?}");
        assert_eq!((report.sites.len(), report.dropped), (1, 1));
        assert_counts_add_up(&report);
        match &report.sites[0].outcome {
            FillOutcome::Dropped(drop) => {
                assert!(report.drops.named().contains(&(drop.name(), 1)));
                drop.clone()
            }
            other => panic!("{other:?}"),
        }
    };

    // One fit, held to a movement no fit stays under.
    let drop = dropped(
        scene(),
        FillSurfaceGapsOptions {
            settled_half_extents: 1e-12,
            max_fits: 1,
            ..FillSurfaceGapsOptions::default()
        },
    );
    assert!(
        matches!(drop, FillInDrop::NotConverged { moved_half_extents } if moved_half_extents > 0.0),
        "{drop}"
    );

    // Image 3's pose turned until the site is outside its photograph: three
    // of the four shared images seed the fill-in, and four are needed.
    let mut turned = plane_scene();
    turned.misplace_camera(3, 0.6, 0.0);
    let drop = dropped(
        &turned,
        FillSurfaceGapsOptions {
            min_views: 4,
            ..FillSurfaceGapsOptions::default()
        },
    );
    assert_eq!(
        drop,
        FillInDrop::TooFewViews {
            views: 3,
            needed: 4
        }
    );

    // The views disagree over a quarter of the fill-in's square.
    let n = normal();
    let quarter = Scene::looking_at(
        &centres(n, 25.0, &[0.0, 90.0, 180.0, 270.0], DISTANCE),
        WORLD,
        camera(),
        move |c, d| {
            let (cv, dv) = (Vector3::from(c), Vector3::from(d));
            let hit = super::textured_scene::meet(cv, dv, n)
                .map(|t| cv + dv * t - WORLD.coords)
                .filter(|p| p.x > 0.0 && p.x < HALF && p.y > 0.0 && p.y < HALF);
            match hit {
                Some(p) => {
                    let shift = 0.2 * (c[0] + 2.0 * c[1]);
                    128.0 + super::textured_scene::texture(p.x + shift, p.y - shift, 30.0, 1.0)
                }
                None => plane(n, 30.0, 2.0)(c, d),
            }
        },
    );
    let drop = dropped(
        &quarter,
        FillSurfaceGapsOptions {
            min_included_share: 0.9,
            ..FillSurfaceGapsOptions::default()
        },
    );
    assert!(
        matches!(drop, FillInDrop::MaskTooSmall { included_share } if included_share < 0.9),
        "{drop}"
    );
    // At the default share the same fill-in is written.
    let (_, report) = run_with(&quarter, &recon, &FillSurfaceGapsOptions::default());
    assert_eq!(report.accepted, 1, "{report:?}");
}

/// A fill-in whose centre needs two fits to settle on its measured surface
/// is written at the default `max_fits`, on the surface the photographs
/// show, and one fit drops it as not converged. The surface is a plane
/// tilted 35 degrees from the neighbours' with a low bump at the gap, and at
/// the middle of the gap the neighbours' plane is a fifth of a half-extent
/// behind the tilted plane. The first fit moves the centre by 0.57
/// half-extents and the second by less than the 0.05 that settles it. The
/// normal step reads each view at its keypoint; when it read the views at
/// the centre's projections, this fill-in took four fits.
#[test]
fn a_fill_in_that_settles_in_its_second_fit_is_written() {
    // How far the surface stands in front of the plane `z = PLANE_Z`.
    let height = |x: f64, y: f64| 0.7 * x + 0.05 * (-(x * x + y * y) / (2.0 * HALF * HALF)).exp();
    let azimuths: Vec<f64> = (0..6).map(|k| 60.0 * f64::from(k)).collect();
    let scene = Scene::looking_at(
        &centres(normal(), 30.0, &azimuths, DISTANCE),
        WORLD,
        camera(),
        |c, d| {
            let (cv, dv) = (Vector3::from(c), Vector3::from(d));
            let at = |t: f64| cv + dv * t - WORLD.coords;
            // The ray meets the surface once between these two distances.
            let (mut near, mut far) = (0.5 * DISTANCE, 1.5 * DISTANCE);
            for _ in 0..40 {
                let middle = 0.5 * (near + far);
                let p = at(middle);
                if p.z + height(p.x, p.y) < 0.0 {
                    near = middle;
                } else {
                    far = middle;
                }
            }
            let p = at(far);
            128.0
                + super::textured_scene::texture(p.x, p.y, 30.0, 2.75)
                + super::textured_scene::grain(c, d, 2.0)
        },
    );
    let behind = |x: f64| {
        let mut t = tile(x);
        t.centre.z += 0.2 * HALF;
        t.images = (0..6).collect();
        t
    };
    let recon = value_of(&scene, &[behind(-HALF), behind(HALF)]);

    let (out, report) = run_with(&scene, &recon, &FillSurfaceGapsOptions::default());
    assert_eq!(report.accepted, 1, "{report:?}");
    assert_counts_add_up(&report);
    let p = out.point_set.points[2].position - WORLD;
    let off = (p.z + height(p.x, p.y)) / HALF;
    assert!(off.abs() < 0.1, "{off}");

    let (_, report) = run_with(
        &scene,
        &recon,
        &FillSurfaceGapsOptions {
            max_fits: 1,
            ..FillSurfaceGapsOptions::default()
        },
    );
    assert_eq!(report.drops.not_converged, 1, "{report:?}");
}

/// The run refuses a value it cannot fill, and a setting it does not take.
#[test]
fn the_run_refuses_a_value_it_cannot_fill() {
    let views = scene().views();
    let recon = row_of_three();
    let defaults = FillSurfaceGapsOptions::default();

    let sift = SfmrReconstruction::demo(4);
    assert_eq!(
        refused(&sift, &[], &defaults),
        FillSurfaceGapsError::NoKeypoints
    );

    let mut without_patch_frame = recon.clone();
    without_patch_frame.point_set.patch_u_halfvec_xyz = None;
    without_patch_frame.point_set.patch_v_halfvec_xyz = None;
    assert_eq!(
        refused(&without_patch_frame, &views, &defaults),
        FillSurfaceGapsError::NoPatchFrames
    );

    let mut without_surfaces = recon.clone();
    without_surfaces.point_set.patch_surface = None;
    assert_eq!(
        refused(&without_surfaces, &views, &defaults),
        FillSurfaceGapsError::NoPatchSurfaces
    );

    // A row excluded with its observations' bits left set.
    let mut bad_surface = recon.clone();
    Arc::make_mut(
        bad_surface
            .point_set
            .patch_surface
            .as_mut()
            .expect("surfaces"),
    )
    .height_codes_y_x[[0, 0, 0]] = PATCH_HEIGHT_EXCLUDED;
    assert!(
        matches!(
            refused(&bad_surface, &views, &defaults),
            FillSurfaceGapsError::BadPatchSurface(_)
        ),
        "a patch surface that breaks the format's rules is refused"
    );

    let mut unposed = recon.clone();
    for row in &mut unposed.image_set.images {
        row.quaternion_wxyz = nalgebra::UnitQuaternion::new_unchecked(nalgebra::Quaternion::new(
            f64::NAN,
            0.0,
            0.0,
            0.0,
        ));
        row.translation_xyz = Vector3::new(f64::NAN, f64::NAN, f64::NAN);
    }
    assert_eq!(
        refused(&unposed, &views, &defaults),
        FillSurfaceGapsError::NoPosedImage
    );

    assert_eq!(
        refused(&recon, &views[..2], &defaults),
        FillSurfaceGapsError::ViewsMissing {
            got: 2,
            expected: 4
        }
    );

    let mut past_the_images = recon.clone();
    past_the_images.point_set.tracks[4].image_index = 9;
    assert_eq!(
        refused(&past_the_images, &views, &defaults),
        FillSurfaceGapsError::ImageOutOfRange {
            point: 1,
            image: 9,
            image_count: 4
        }
    );

    let named = |options: FillSurfaceGapsOptions| match refused(&recon, &views, &options) {
        FillSurfaceGapsError::BadOption { name, .. } => name,
        other => panic!("{other}"),
    };
    let d = FillSurfaceGapsOptions::default;
    #[rustfmt::skip]
    let bad = [
        ("keypoint_sigma_px", FillSurfaceGapsOptions { keypoint_sigma_px: 0.0, ..d() }),
        ("keypoint_sigma_px", FillSurfaceGapsOptions { keypoint_sigma_px: f64::NAN, ..d() }),
        ("noise_bar_sigmas", FillSurfaceGapsOptions { noise_bar_sigmas: -1.0, ..d() }),
        ("max_size_ratio", FillSurfaceGapsOptions { max_size_ratio: 0.9, ..d() }),
        ("min_separation", FillSurfaceGapsOptions { min_separation: 0.0, ..d() }),
        ("max_separation", FillSurfaceGapsOptions { max_separation: 1.0, ..d() }),
        ("max_separation", FillSurfaceGapsOptions { max_separation: f64::INFINITY, ..d() }),
        ("min_shared_share", FillSurfaceGapsOptions { min_shared_share: 0.0, ..d() }),
        ("max_slope_difference", FillSurfaceGapsOptions { max_slope_difference: f64::NAN, ..d() }),
        ("min_views", FillSurfaceGapsOptions { min_views: 1, ..d() }),
        ("min_included_share", FillSurfaceGapsOptions { min_included_share: 1.5, ..d() }),
        ("settled_half_extents", FillSurfaceGapsOptions { settled_half_extents: 0.0, ..d() }),
        ("max_fits", FillSurfaceGapsOptions { max_fits: 0, ..d() }),
    ];
    for (name, options) in bad {
        assert_eq!(named(options), name);
    }
    let mut bad_step = d();
    bad_step.masked_plane.cell_side = 7;
    assert_eq!(
        refused(&recon, &views, &bad_step),
        FillSurfaceGapsError::BadMaskedPlaneOption(NormalError::BadMaskedPlaneOption(
            "cell_side".into()
        ))
    );
}

/// A photograph that lacks the pixels a fill-in's steps read fails the run
/// with the read's error, and no site is reported dropped for it.
#[test]
fn a_photograph_that_cannot_be_read_fails_the_run() {
    let scene = scene();
    let whole = TiledPhotograph::cut(scene.pyramid(1), 64);
    let corner = whole
        .tile(
            TileKey {
                level: 0,
                col: 0,
                row: 0,
            },
            &Progress::none(),
        )
        .expect("a tile");
    let broken =
        TiledPhotograph::from_tiles(whole.layout().clone(), [corner]).expect("the layout's tile");
    let mut views = scene.views();
    views[1].source = &broken;
    let error = refused(
        &value_of(scene, &[tile(-HALF), tile(HALF)]),
        &views,
        &FillSurfaceGapsOptions::default(),
    );
    assert!(
        matches!(
            error,
            FillSurfaceGapsError::Photograph(PhotographReadError::NeedsTiles { .. })
        ),
        "{error}"
    );
}

/// The run names its stages and counts its pairs and its sites, and a run
/// cancelled before it starts or while it measures writes nothing.
#[test]
fn the_run_reports_its_stages_and_stops_when_cancelled() {
    let recon = value_of(scene(), &[tile(-HALF), tile(HALF)]);
    let views = scene().views();
    let phases = Mutex::new(Vec::new());
    let counted = Mutex::new(Vec::new());
    let sink = |event: Event<'_>| match event {
        Event::Enter { phase, .. } => phases.lock().unwrap().push(phase.to_string()),
        Event::Count { done, total, unit } => {
            counted
                .lock()
                .unwrap()
                .push((done, total, unit.to_string()));
        }
        _ => {}
    };
    let options = FillSurfaceGapsOptions::default();
    let pool = RegionPool::for_kernel_call();
    fill_surface_gaps(&recon, &views, &pool, &options, &Progress::to(&sink))
        .expect("the run fills");
    assert_eq!(
        *phases.lock().unwrap(),
        ["find sites", "measure fill-ins", "write back"]
    );
    assert_eq!(
        *counted.lock().unwrap(),
        [
            (1, Some(1), "pairs".to_string()),
            (1, Some(1), "sites".to_string())
        ]
    );

    let stop = AtomicBool::new(true);
    let cancelled = fill_surface_gaps(
        &recon,
        &views,
        &pool,
        &options,
        &Progress::none().cancelled_by(&stop),
    )
    .err()
    .expect("cancelled before it started");
    assert_eq!(cancelled, FillSurfaceGapsError::Cancelled);

    // Asked to stop once the pair is counted: the site is not measured.
    let stop = AtomicBool::new(false);
    let sites_counted = AtomicU64::new(0);
    let sink = |event: Event<'_>| {
        if let Event::Count { unit, .. } = event {
            if unit == "sites" {
                sites_counted.fetch_add(1, Ordering::Relaxed);
            }
            stop.store(true, Ordering::Relaxed);
        }
    };
    let cancelled = fill_surface_gaps(
        &recon,
        &views,
        &pool,
        &options,
        &Progress::to(&sink).cancelled_by(&stop),
    )
    .err()
    .expect("cancelled part way");
    assert_eq!(cancelled, FillSurfaceGapsError::Cancelled);
    assert_eq!(sites_counted.load(Ordering::Relaxed), 0);

    // Asked to stop as the measuring stage is entered, after the check that
    // follows the site search: the loop over the sites reads the flag.
    let stop = AtomicBool::new(false);
    let sites_counted = AtomicU64::new(0);
    let sink = |event: Event<'_>| match event {
        Event::Enter {
            phase: "measure fill-ins",
            ..
        } => {
            stop.store(true, Ordering::Relaxed);
        }
        Event::Count { unit: "sites", .. } => {
            sites_counted.fetch_add(1, Ordering::Relaxed);
        }
        _ => {}
    };
    let cancelled = fill_surface_gaps(
        &recon,
        &views,
        &pool,
        &options,
        &Progress::to(&sink).cancelled_by(&stop),
    )
    .err()
    .expect("cancelled while measuring");
    assert_eq!(cancelled, FillSurfaceGapsError::Cancelled);
    assert_eq!(sites_counted.load(Ordering::Relaxed), 0);
}
