// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Tests for cluster-patch refinement: synthetic warp recovery, the vetting
//! gates, determinism, and AVX2-vs-scalar equivalence.

use super::kernels::{eval_zncc_scalar, SupportTables, TileCache};
use super::*;
use crate::camera::image::{Gamma, ImageU8, ImageU8Pyramid};
use crate::progress::Progress;
use ndarray::{Array2, Array3 as NdArray3};

/// Band-limited analytic texture in `[2, 252]` (no u8 clipping).
///
/// The two fine terms (periods of about 6.6 and 6.1 px) are what make a
/// member's own patch pin a position under the member gate: without them the
/// patch is smooth on the template grid and matches itself 3 grid px away,
/// which reads as the largest ZNCC self-similarity radius.
fn texture(x: f64, y: f64) -> f64 {
    127.0
        + 40.0 * (0.11 * x + 0.06 * y + 1.3).sin()
        + 28.0 * (0.05 * x - 0.12 * y + 0.7).sin()
        + 20.0 * (0.17 * x + 0.13 * y + 2.9).sin()
        + 10.0 * (0.29 * x - 0.23 * y + 0.4).cos()
        + 15.0 * (0.83 * x + 0.47 * y + 0.2).sin()
        + 12.0 * (-0.52 * x + 0.88 * y + 1.1).sin()
}

/// [`texture`] without its two fine terms: smooth on the template grid, so a
/// member's own patch reads the largest ZNCC self-similarity radius.
fn smooth_texture(x: f64, y: f64) -> f64 {
    127.0
        + 50.0 * (0.11 * x + 0.06 * y + 1.3).sin()
        + 35.0 * (0.05 * x - 0.12 * y + 0.7).sin()
        + 20.0 * (0.17 * x + 0.13 * y + 2.9).sin()
        + 10.0 * (0.29 * x - 0.23 * y + 0.4).cos()
}

/// Render a 1-channel image whose pixel `(col, row)` holds `f` at the pixel
/// center `(col + 0.5, row + 0.5)` (the shared pixel-center convention).
fn make_image(w: u32, h: u32, f: impl Fn(f64, f64) -> f64) -> ImageU8 {
    let mut data = vec![0u8; (w * h) as usize];
    for row in 0..h {
        for col in 0..w {
            let v = f(col as f64 + 0.5, row as f64 + 0.5);
            data[(row * w + col) as usize] = v.round().clamp(0.0, 255.0) as u8;
        }
    }
    ImageU8::new(w, h, 1, data).unwrap()
}

fn pyramid(img: &ImageU8) -> ImageU8Pyramid {
    ImageU8Pyramid::build(img, 6, Gamma::SRGB).unwrap()
}

/// [`pyramid`] of `img`, read in place as a tiled photograph.
fn photograph(img: &ImageU8) -> TiledPhotograph {
    TiledPhotograph::cut(&pyramid(img), crate::camera::PHOTOGRAPH_TILE_SIZE)
}

/// [`refine_cluster_patches`] over photographs in memory, which always read,
/// through a pool for the call.
fn refine_sources(
    sources: &[TiledPhotograph],
    features: &[FeatureGeometry<'_>],
    cluster_starts: &[u32],
    member_images: &[u32],
    member_features: &[u32],
    params: &ClusterRefineParams,
) -> ClusterRefineResult {
    refine_cluster_patches(
        sources,
        &RegionPool::for_kernel_call(),
        features,
        cluster_starts,
        member_images,
        member_features,
        params,
        &Progress::none(),
    )
    .expect("photographs in memory read")
}

/// [`refine_cluster_patches_with_elongation_limit`] over photographs in
/// memory, which always read, through a pool for the call.
#[allow(clippy::too_many_arguments)]
fn refine_sources_with_elongation_limit(
    sources: &[&TiledPhotograph],
    features: &[FeatureGeometry<'_>],
    cluster_starts: &[u32],
    member_images: &[u32],
    member_features: &[u32],
    params: &ClusterRefineParams,
    max_elongation: f64,
) -> ClusterRefineResult {
    refine_cluster_patches_with_elongation_limit(
        sources,
        &RegionPool::for_kernel_call(),
        features,
        cluster_starts,
        member_images,
        member_features,
        params,
        max_elongation,
        &Progress::none(),
    )
    .expect("photographs in memory read")
}

/// Owned per-image feature arrays (so tests can build borrowed
/// [`FeatureGeometry`] views).
struct ImageFeatures {
    pos: Array2<f32>,
    aff: NdArray3<f32>,
}

impl ImageFeatures {
    fn new(features: &[([f64; 2], Mat2)]) -> ImageFeatures {
        let n = features.len();
        let mut pos = Array2::zeros((n, 2));
        let mut aff = NdArray3::zeros((n, 2, 2));
        for (i, (p, a)) in features.iter().enumerate() {
            pos[[i, 0]] = p[0] as f32;
            pos[[i, 1]] = p[1] as f32;
            for r in 0..2 {
                for c in 0..2 {
                    aff[[i, r, c]] = a[r][c] as f32;
                }
            }
        }
        ImageFeatures { pos, aff }
    }
}

fn geometry(feats: &[ImageFeatures]) -> Vec<FeatureGeometry<'_>> {
    feats
        .iter()
        .map(|f| FeatureGeometry {
            positions_xy: f.pos.view(),
            affine_shapes: f.aff.view(),
        })
        .collect()
}

fn rot2(deg: f64) -> Mat2 {
    let (s, c) = deg.to_radians().sin_cos();
    [[c, -s], [s, c]]
}

fn matvec(a: &Mat2, x: [f64; 2]) -> [f64; 2] {
    [
        a[0][0] * x[0] + a[0][1] * x[1],
        a[1][0] * x[0] + a[1][1] * x[1],
    ]
}

/// Apply a member's reference-relative warp row (`W` | absolute position
/// `p`) to `x`, given the cluster's reference keypoint:
/// `x_member = W·(x − x_ref) + p`. `W` is recovered from the stored absolute
/// shape as `S·S_ref⁻¹`.
fn apply_member_row(m: &[[f64; 3]; 2], x_ref: [f64; 2], x: [f64; 2]) -> [f64; 2] {
    let dx = [x[0] - x_ref[0], x[1] - x_ref[1]];
    [
        m[0][0] * dx[0] + m[0][1] * dx[1] + m[0][2],
        m[1][0] * dx[0] + m[1][1] * dx[1] + m[1][2],
    ]
}

/// Run one synthetic recovery case: image 1 shows [`texture`]; image 2 shows
/// it warped by the known affine `x₂ = A_true·x₁ + t_true`; the member's SIFT
/// seed is perturbed by `(dlog_s, drot_deg, shift_px)`. Asserts the
/// non-reference member is `Kept`, the reference row carries `S_ref | x_ref`,
/// and the warp recovered from the stored absolute shapes maps the
/// reference's support grid within `max_rmse` px of the truth.
fn run_recovery_case(
    scale: f64,
    rot_deg: f64,
    shear: f64,
    dlog_s: f64,
    drot_deg: f64,
    shift_px: [f64; 2],
    max_rmse: f64,
) -> ClusterRefineResult {
    run_recovery_case_with(
        &ClusterRefineParams::default(),
        scale,
        rot_deg,
        shear,
        dlog_s,
        drot_deg,
        shift_px,
        max_rmse,
    )
}

/// [`run_recovery_case`] with the given settings.
#[allow(clippy::too_many_arguments)]
fn run_recovery_case_with(
    params: &ClusterRefineParams,
    scale: f64,
    rot_deg: f64,
    shear: f64,
    dlog_s: f64,
    drot_deg: f64,
    shift_px: [f64; 2],
    max_rmse: f64,
) -> ClusterRefineResult {
    run_recovery_case_limited(
        params,
        MAX_PATCH_ELONGATION,
        scale,
        rot_deg,
        shear,
        dlog_s,
        drot_deg,
        shift_px,
        max_rmse,
    )
}

/// [`run_recovery_case_with`] with the members' elongation limit at
/// `max_elongation`.
#[allow(clippy::too_many_arguments)]
fn run_recovery_case_limited(
    params: &ClusterRefineParams,
    max_elongation: f64,
    scale: f64,
    rot_deg: f64,
    shear: f64,
    dlog_s: f64,
    drot_deg: f64,
    shift_px: [f64; 2],
    max_rmse: f64,
) -> ClusterRefineResult {
    let params = params.clone();
    let a_true = mul2(
        &mul2(&[[scale, 0.0], [0.0, scale]], &rot2(rot_deg)),
        &[[1.0, shear], [0.0, 1.0]],
    );
    let pos_ref = [64.0, 64.0];
    let a_ref = [[2.5, 0.0], [0.0, 2.5]];
    let pos_mem_true = [64.0, 64.0];
    let t_true = [
        pos_mem_true[0] - (a_true[0][0] * pos_ref[0] + a_true[0][1] * pos_ref[1]),
        pos_mem_true[1] - (a_true[1][0] * pos_ref[0] + a_true[1][1] * pos_ref[1]),
    ];
    let img1 = make_image(128, 128, texture);
    let a_true_inv = inv2(&a_true);
    let img2 = make_image(128, 128, |x, y| {
        let p = matvec(&a_true_inv, [x - t_true[0], y - t_true[1]]);
        texture(p[0], p[1])
    });

    // Perturbed member seed: `A_mem = A_true · N · A_ref`,
    // `N = e^{Δlog s} R(Δrot)`, position offset by `shift_px`.
    let n_pert = {
        let s = dlog_s.exp();
        let r = rot2(drot_deg);
        [[s * r[0][0], s * r[0][1]], [s * r[1][0], s * r[1][1]]]
    };
    let a_mem = mul2(&a_true, &mul2(&n_pert, &a_ref));
    let pos_mem = [pos_mem_true[0] + shift_px[0], pos_mem_true[1] + shift_px[1]];

    let feats = [
        ImageFeatures::new(&[(pos_ref, a_ref)]),
        ImageFeatures::new(&[(pos_mem, a_mem)]),
    ];
    let pyramids = [photograph(&img1), photograph(&img2)];
    let result = refine_sources_with_elongation_limit(
        &[&pyramids[0], &pyramids[1]],
        &geometry(&feats),
        &[0, 2],
        &[0, 1],
        &[0, 0],
        &params,
        max_elongation,
    );

    // Reference selection is by scale, so either member can be the
    // reference; evaluate the recovered warp in the matching direction.
    let ref_k = result.reference_members[0];
    assert!(
        ref_k == 0 || ref_k == 1,
        "reference must be a cluster member"
    );
    let other = 1 - ref_k as usize;
    assert_eq!(
        result.member_status[other],
        MemberStatus::Kept,
        "recovered member must vet as Kept (zncc {}, shift {})",
        result.member_zncc[other],
        result.member_shift_px[other],
    );
    // The recovered warp agrees in the middle of the patch as well, and the
    // reference against itself reads 1 there.
    assert!(
        result.member_zncc_middle[other] > 0.9,
        "middle zncc {} (whole {})",
        result.member_zncc_middle[other],
        result.member_zncc[other],
    );
    assert_eq!(result.member_zncc_middle[ref_k as usize], 1.0);
    // And in every cell of the ZNCC grid.
    for &z in result.member_zncc_grid[other].iter().flatten() {
        assert!(z > 0.9, "grid {:?}", result.member_zncc_grid[other]);
    }
    for &z in result.member_zncc_grid[ref_k as usize].iter().flatten() {
        assert!((z - 1.0).abs() < 1e-6, "reference grid {z}");
    }

    // Ground truth in the refined direction (reference → other image).
    let (w_true, t_w) = if ref_k == 0 {
        (a_true, t_true)
    } else {
        let inv = inv2(&a_true);
        let ti = matvec(&inv, t_true);
        (inv, [-ti[0], -ti[1]])
    };
    let (pos_r, a_r) = if ref_k == 0 {
        (pos_ref, a_ref)
    } else {
        (pos_mem, a_mem)
    };

    // Reference row: `S_ref | x_ref` — the reference feature's own detector
    // affine shape and keypoint position, both read by the kernel from the
    // f32 `.sift` arrays, so compare f32-rounded.
    let pos_r_stored = [pos_r[0] as f32 as f64, pos_r[1] as f32 as f64];
    let a_r_stored = [
        [a_r[0][0] as f32 as f64, a_r[0][1] as f32 as f64],
        [a_r[1][0] as f32 as f64, a_r[1][1] as f32 as f64],
    ];
    let ref_row = result
        .member_affine_shapes
        .index_axis(ndarray::Axis(0), ref_k as usize);
    let ref_pos = result
        .member_positions
        .index_axis(ndarray::Axis(0), ref_k as usize);
    assert_eq!(
        [
            ref_row[[0, 0]],
            ref_row[[0, 1]],
            ref_row[[1, 0]],
            ref_row[[1, 1]]
        ],
        [
            a_r_stored[0][0],
            a_r_stored[0][1],
            a_r_stored[1][0],
            a_r_stored[1][1]
        ],
        "reference row must carry the reference feature's own detector shape"
    );
    assert_eq!(
        [ref_pos[0], ref_pos[1]],
        pos_r_stored,
        "the reference's own position must be its keypoint position"
    );

    // The stored shape is the member's ABSOLUTE affine shape `S = W·S_ref`;
    // recover the reference→member warp `W = S·S_ref⁻¹` through the
    // reference's shape, exactly as a consumer does, and evaluate that
    // against the ground-truth warp.
    let rec = result
        .member_affine_shapes
        .index_axis(ndarray::Axis(0), other);
    let rec_p = result.member_positions.index_axis(ndarray::Axis(0), other);
    let s_mem = [[rec[[0, 0]], rec[[0, 1]]], [rec[[1, 0]], rec[[1, 1]]]];
    let w_rec = mul2(&s_mem, &inv2(&a_r_stored));
    let rec_row = [
        [w_rec[0][0], w_rec[0][1], rec_p[0]],
        [w_rec[1][0], w_rec[1][1], rec_p[1]],
    ];
    let res = params.resolution as usize;
    let step = 2.0 * params.radius / res as f64;
    let off = 0.5 * step - params.radius;
    let mut sq_sum = 0.0;
    for row in 0..res {
        for col in 0..res {
            let u = [col as f64 * step + off, row as f64 * step + off];
            let x = [
                pos_r[0] + a_r[0][0] * u[0] + a_r[0][1] * u[1],
                pos_r[1] + a_r[1][0] * u[0] + a_r[1][1] * u[1],
            ];
            let p = apply_member_row(&rec_row, pos_r_stored, x);
            let q = [
                w_true[0][0] * x[0] + w_true[0][1] * x[1] + t_w[0],
                w_true[1][0] * x[0] + w_true[1][1] * x[1] + t_w[1],
            ];
            sq_sum += (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2);
        }
    }
    let rmse = (sq_sum / (res * res) as f64).sqrt();
    assert!(
        rmse <= max_rmse,
        "support-grid RMSE {rmse:.3} px exceeds {max_rmse} \
         (scale {scale}, rot {rot_deg}, shear {shear}, ref {ref_k})"
    );
    result
}

#[test]
fn synthetic_recovery_across_warp_range() {
    // Warp range per the spec: scale 0.8–1.5×, rotation ≤ 20°, shear ≤ 0.15;
    // seed noise at the experiment-observed levels (|Δlog s| 0.07, |Δrot| 4°,
    // 1 px shift); acceptance ~0.3 px support-grid RMSE (the tolerances were
    // tuned at the original resolution=15 default; the 25-sample default
    // shifts the Nelder-Mead trajectory a hair — one case sits at 0.303).
    run_recovery_case(1.0, 0.0, 0.0, 0.07, 4.0, [1.0, 0.0], 0.3);
    run_recovery_case(0.8, -12.0, 0.1, -0.07, -4.0, [0.0, 1.0], 0.3);
    run_recovery_case(1.25, 20.0, 0.0, 0.07, 4.0, [0.7, -0.7], 0.32);
    run_recovery_case(1.5, 8.0, 0.15, -0.05, 3.0, [-0.7, 0.7], 0.3);
    run_recovery_case(0.9, -20.0, -0.15, 0.05, -3.0, [-1.0, 0.0], 0.3);
}

#[test]
fn gate_low_zncc_rejects_flat_member() {
    // The member's image is flat texture: every member channel is windowed-
    // flat, contributes 0 to the score, and the low-ZNCC gate rejects it.
    // (An *unrelated smooth* texture is deliberately not used here: over a
    // ~50-effective-sample Gaussian window the affine optimizer can chase a
    // spurious ZNCC above the permissive 0.85 gate, tripping the shift gate
    // instead — the flat case pins the RejectedLowZncc path
    // deterministically.) The member gate is off: a flat patch
    // is exactly what it excludes (see gate_unlocalizable_member_excluded),
    // and this test pins the downstream ZNCC path.
    let params = ClusterRefineParams {
        max_member_zncc_self_similarity_radius: 0.0,
        ..Default::default()
    };
    let img1 = make_image(128, 128, texture);
    let img2 = make_image(128, 128, |_, _| 127.0);
    let a = [[2.5, 0.0], [0.0, 2.5]];
    let feats = [
        ImageFeatures::new(&[([64.0, 64.0], a)]),
        ImageFeatures::new(&[([64.0, 64.0], a)]),
    ];
    let pyramids = [photograph(&img1), photograph(&img2)];
    let result = refine_sources(
        &pyramids,
        &geometry(&feats),
        &[0, 2],
        &[0, 1],
        &[0, 0],
        &params,
    );
    // Equal scales tie-break to the lowest global member index.
    assert_eq!(result.reference_members[0], 0);
    assert_eq!(result.member_status[0], MemberStatus::Reference);
    assert_eq!(result.member_status[1], MemberStatus::RejectedLowZncc);
    assert_eq!(result.member_zncc[1], 0.0);
}

#[test]
fn gate_unlocalizable_member_excluded() {
    // Default params: the flat member's own patch matches itself at every
    // shift, so it reads the largest ZNCC self-similarity radius and the
    // member gate excludes it before refinement. With one usable member left the
    // cluster is unrefinable.
    let params = ClusterRefineParams::default();
    let img1 = make_image(128, 128, texture);
    let img2 = make_image(128, 128, |_, _| 127.0);
    let a = [[2.5, 0.0], [0.0, 2.5]];
    let feats = [
        ImageFeatures::new(&[([64.0, 64.0], a)]),
        ImageFeatures::new(&[([64.0, 64.0], a)]),
    ];
    let pyramids = [photograph(&img1), photograph(&img2)];
    let result = refine_sources(
        &pyramids,
        &geometry(&feats),
        &[0, 2],
        &[0, 1],
        &[0, 0],
        &params,
    );
    assert_eq!(result.member_status[1], MemberStatus::RejectedUnlocalizable);
    assert!(result.member_zncc[1].is_nan());
    assert!(result.member_shift_px[1].is_nan());
    assert_eq!(result.reference_members[0], REFERENCE_UNREFINABLE);
    assert_eq!(result.member_status[0], MemberStatus::NotEvaluated);
}

#[test]
fn gate_unlocalizable_member_cannot_be_reference() {
    // The flat-image member has the largest SIFT scale and would win
    // reference selection, but the gate runs first: the textured members
    // refine normally among themselves.
    let params = ClusterRefineParams::default();
    let img_flat = make_image(128, 128, |_, _| 127.0);
    let img = make_image(128, 128, texture);
    let a_big = [[3.0, 0.0], [0.0, 3.0]];
    let a = [[2.5, 0.0], [0.0, 2.5]];
    let feats = [
        ImageFeatures::new(&[([64.0, 64.0], a_big)]),
        ImageFeatures::new(&[([64.0, 64.0], a)]),
        ImageFeatures::new(&[([64.0, 64.0], a)]),
    ];
    let pyramids = [photograph(&img_flat), photograph(&img), photograph(&img)];
    let result = refine_sources(
        &pyramids,
        &geometry(&feats),
        &[0, 3],
        &[0, 1, 2],
        &[0, 0, 0],
        &params,
    );
    assert_eq!(result.member_status[0], MemberStatus::RejectedUnlocalizable);
    // Equal scales among the survivors tie-break to the lowest member index.
    assert_eq!(result.reference_members[0], 1);
    assert_eq!(result.member_status[1], MemberStatus::Reference);
    assert_eq!(result.member_status[2], MemberStatus::Kept);
}

#[test]
fn gate_scores_border_member_with_clamped_sampling() {
    // A member whose patch straddles the image border is still read by the gate — the
    // sampler clamps to the nearest valid pixel instead of skipping the
    // gate. On a flat image the clamped patch is flat, so the member is
    // RejectedUnlocalizable (before this behavior it fell through to the
    // seed frame gate as NotEvaluated).
    let params = ClusterRefineParams::default();
    let img1 = make_image(128, 128, texture);
    let img2 = make_image(128, 128, |_, _| 127.0);
    let a = [[2.5, 0.0], [0.0, 2.5]];
    // The member's support (±10 px around x = 3) leaves the frame.
    let feats = [
        ImageFeatures::new(&[([64.0, 64.0], a)]),
        ImageFeatures::new(&[([3.0, 64.0], a)]),
    ];
    let pyramids = [photograph(&img1), photograph(&img2)];
    let result = refine_sources(
        &pyramids,
        &geometry(&feats),
        &[0, 2],
        &[0, 1],
        &[0, 0],
        &params,
    );
    assert_eq!(result.member_status[1], MemberStatus::RejectedUnlocalizable);
    // A textured border member passes the gate and proceeds to the seed
    // frame gate (NotEvaluated), exactly as before.
    let pyramids = [photograph(&img1), photograph(&img1)];
    let result = refine_sources(
        &pyramids,
        &geometry(&feats),
        &[0, 2],
        &[0, 1],
        &[0, 0],
        &params,
    );
    assert_eq!(result.member_status[1], MemberStatus::NotEvaluated);
}

/// A straight vertical edge through `x = 64`, softened over a couple of px:
/// a patch on it slides along the edge and still matches itself.
fn edge(x: f64, _y: f64) -> f64 {
    127.0 + 80.0 * ((x - 64.0) / 2.0).tanh()
}

#[test]
fn the_member_gate_reads_the_zncc_self_similarity_radius() {
    let params = ClusterRefineParams::default();
    let a = [[2.5, 0.0], [0.0, 2.5]];
    let radius = |f: fn(f64, f64) -> f64| {
        member_zncc_self_similarity_radius(
            &pyramid(&make_image(128, 128, f)),
            [64.0, 64.0],
            a,
            &params,
        )
        .expect("an interior member's tile can be sampled")
    };
    // A textured patch pins its position; a flat one, a straight edge and a
    // texture smooth on the template grid match themselves at the largest
    // shift the reading searches.
    let textured = radius(texture);
    assert!(textured < 1.5, "textured: {textured}");
    assert_eq!(radius(|_, _| 127.0), 3.0);
    assert_eq!(radius(edge), 3.0);
    let smooth = radius(smooth_texture);
    assert!(smooth > 2.5, "smooth: {smooth}");

    // The same number the bench reads: the overlap reading of the member grid
    // itself.
    let pyr = pyramid(&make_image(128, 128, texture));
    let grid = sample_member_grid(&pyr, [64.0, 64.0], a, &params).unwrap();
    let r = params.resolution as usize;
    let tile = InterleavedTile::new(&grid, r, r, grid.len() / (r * r), None).unwrap();
    let want = zncc_self_similarity_radius(
        &tile.tile(),
        None,
        [0, 0, r, r],
        &SelfSimilarityParams::default(),
    )
    .unwrap()
    .radius;
    assert_eq!(textured.to_bits(), want.to_bits());
}

/// The gate reads the member's own `R×R` grid and no pixel past it: an edge
/// whose surroundings past the grid's footprint hold the same edge inverted
/// reads the same radius as the edge alone, the largest the reading searches.
/// A reading that took its shifted windows from a ring of `r` samples around
/// the grid would see the inverted edge there and read the edge shorter; the
/// test reads the surrounded image that way too, to show it would.
#[test]
fn the_member_gate_reads_no_pixel_outside_the_member_grid() {
    let params = ClusterRefineParams::default();
    // At `a = 2.5` the grid spans `±radius · 2.5 = ±15` image px around the
    // keypoint, and the bilinear samples read at most a pixel further.
    let a = [[2.5, 0.0], [0.0, 2.5]];
    let clean = make_image(128, 128, edge);
    let surrounded = make_image(128, 128, |x, y| {
        if (x - 64.0).abs() > 17.0 || (y - 64.0).abs() > 17.0 {
            254.0 - edge(x, y)
        } else {
            edge(x, y)
        }
    });
    let read = |img: &ImageU8| {
        member_zncc_self_similarity_radius(&pyramid(img), [64.0, 64.0], a, &params)
            .expect("an interior member's grid can be sampled")
    };
    let (clean_radius, surrounded_radius) = (read(&clean), read(&surrounded));
    assert_eq!(clean_radius, 3.0);
    assert_eq!(clean_radius.to_bits(), surrounded_radius.to_bits());

    // The same grid read with a ring: sampled `r` samples wider at the same
    // step, and read on the `R×R` template in its middle, which is the member
    // grid. The inverted edge in the ring pulls that reading under 3.
    let r = SelfSimilarityParams::default().max_radius as usize;
    let resolution = params.resolution as usize;
    let wide = resolution + 2 * r;
    let wide_params = ClusterRefineParams {
        radius: params.radius * wide as f64 / resolution as f64,
        resolution: wide as u32,
        ..params.clone()
    };
    let grid = sample_member_grid(&pyramid(&surrounded), [64.0, 64.0], a, &wide_params)
        .expect("the wider grid can be sampled");
    let tile = InterleavedTile::new(&grid, wide, wide, grid.len() / (wide * wide), None).unwrap();
    let ringed = zncc_self_similarity_radius(
        &tile.tile(),
        None,
        [r, r, resolution, resolution],
        &SelfSimilarityParams::default(),
    )
    .unwrap()
    .radius;
    assert!(ringed < 3.0, "a ringed reading: {ringed}");
}

#[test]
fn the_member_gate_refuses_flat_and_edge_members_at_the_default() {
    // Three members of one cluster over the same point: one on a textured
    // image, one on an edge, one on a flat image. At the default bar the
    // edge and the flat member are refused before reference selection; the
    // edge member has the largest SIFT scale and would otherwise have been
    // the reference.
    let run = |params: &ClusterRefineParams| {
        let a = [[2.5, 0.0], [0.0, 2.5]];
        let a_big = [[3.0, 0.0], [0.0, 3.0]];
        let feats = [
            ImageFeatures::new(&[([64.0, 64.0], a)]),
            ImageFeatures::new(&[([64.0, 64.0], a)]),
            ImageFeatures::new(&[([64.0, 64.0], a_big)]),
            ImageFeatures::new(&[([64.0, 64.0], a)]),
        ];
        let pyramids = [
            photograph(&make_image(128, 128, texture)),
            photograph(&make_image(128, 128, texture)),
            photograph(&make_image(128, 128, edge)),
            photograph(&make_image(128, 128, |_, _| 127.0)),
        ];
        refine_sources(
            &pyramids,
            &geometry(&feats),
            &[0, 4],
            &[0, 1, 2, 3],
            &[0, 0, 0, 0],
            params,
        )
    };
    let result = run(&ClusterRefineParams::default());
    assert_eq!(result.reference_members[0], 0);
    assert_eq!(result.member_status[0], MemberStatus::Reference);
    assert_eq!(result.member_status[1], MemberStatus::Kept);
    assert_eq!(result.member_status[2], MemberStatus::RejectedUnlocalizable);
    assert_eq!(result.member_status[3], MemberStatus::RejectedUnlocalizable);

    // 0 turns the gate off: nobody is refused by it, and the edge member,
    // the largest, becomes the reference.
    let off = run(&ClusterRefineParams {
        max_member_zncc_self_similarity_radius: 0.0,
        ..Default::default()
    });
    assert!(!off
        .member_status
        .contains(&MemberStatus::RejectedUnlocalizable));
    assert_eq!(off.reference_members[0], 2);

    // A bar at the largest radius the reading reports turns nothing out.
    let open = run(&ClusterRefineParams {
        max_member_zncc_self_similarity_radius: 3.0,
        ..Default::default()
    });
    assert!(!open
        .member_status
        .contains(&MemberStatus::RejectedUnlocalizable));
}

#[test]
fn the_member_gate_passes_at_or_under_the_bar_and_fails_nan() {
    let on = ClusterRefineParams::default();
    assert_eq!(
        on.max_member_zncc_self_similarity_radius,
        crate::patch::keypoint_localize::DEFAULT_MAX_MEMBER_ZNCC_SELF_SIMILARITY_RADIUS
    );
    assert_eq!(on.max_member_zncc_self_similarity_radius, 2.5);
    assert!(on.member_self_similarity_gate_is_on());
    assert!(on.admits_member_zncc_self_similarity_radius(0.4));
    assert!(on.admits_member_zncc_self_similarity_radius(2.5));
    assert!(!on.admits_member_zncc_self_similarity_radius(2.6));
    assert!(!on.admits_member_zncc_self_similarity_radius(3.0));
    assert!(!on.admits_member_zncc_self_similarity_radius(f64::NAN));
    for bar in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let off = ClusterRefineParams {
            max_member_zncc_self_similarity_radius: bar,
            ..Default::default()
        };
        assert!(!off.member_self_similarity_gate_is_on(), "{bar}");
        assert!(off.admits_member_zncc_self_similarity_radius(3.0), "{bar}");
        assert!(
            off.admits_member_zncc_self_similarity_radius(f64::NAN),
            "{bar}"
        );
    }
}

#[test]
fn gate_shift_rejects_drifted_seed() {
    // Identical images, but the member's detection sits 1.5 px off the truth,
    // 0.6 of its scale of 2.5 px, while the gate allows 0.2 scales (0.5 px):
    // the optimizer recovers the offset and the drift gate rejects it.
    let params = ClusterRefineParams {
        max_shift_scales: 0.2,
        ..Default::default()
    };
    let img = make_image(128, 128, texture);
    let a = [[2.5, 0.0], [0.0, 2.5]];
    let feats = [
        ImageFeatures::new(&[([64.0, 64.0], a)]),
        ImageFeatures::new(&[([65.5, 64.0], a)]),
    ];
    let pyramids = [photograph(&img), photograph(&img)];
    let result = refine_sources(
        &pyramids,
        &geometry(&feats),
        &[0, 2],
        &[0, 1],
        &[0, 0],
        &params,
    );
    assert_eq!(result.member_status[1], MemberStatus::RejectedShift);
    assert!(
        result.member_shift_px[1] > 0.5,
        "recovered drift {} should exceed the gate's 0.5 px",
        result.member_shift_px[1]
    );
    assert!(
        result.member_zncc[1] > 0.9,
        "the warp itself should be good"
    );
}

#[test]
fn shift_gate_reads_the_member_s_refined_scale() {
    // The same 1.5 px drift of the detection from the truth, against a bar of
    // 0.4 scales: at a scale of 2.5 px it is 0.6 scales and refused, at a
    // scale of 5 px it is 0.3 scales and kept. The member gates, which read
    // the texture on the template grid at each scale, are off so that only
    // the shift gate decides.
    let params = ClusterRefineParams {
        max_shift_scales: 0.4,
        max_member_zncc_self_similarity_radius: 0.0,
        max_capped_cells: CELL_COUNT,
        ..Default::default()
    };
    let img = make_image(128, 128, texture);
    for (scale, want) in [
        (2.5, MemberStatus::RejectedShift),
        (5.0, MemberStatus::Kept),
    ] {
        let a = [[scale, 0.0], [0.0, scale]];
        let feats = [
            ImageFeatures::new(&[([64.0, 64.0], a)]),
            ImageFeatures::new(&[([65.5, 64.0], a)]),
        ];
        let pyramids = [photograph(&img), photograph(&img)];
        let result = refine_sources(
            &pyramids,
            &geometry(&feats),
            &[0, 2],
            &[0, 1],
            &[0, 0],
            &params,
        );
        assert_eq!(result.member_status[1], want, "scale {scale}");
        let shift = result.member_shift_px[1] as f64;
        assert!((shift - 1.5).abs() < 0.2, "scale {scale}: shift {shift}");
        assert!(result.member_zncc[1] > 0.9, "scale {scale}");
    }
}

#[test]
fn shift_gate_bar_is_in_units_of_the_shape_s_scale() {
    let params = ClusterRefineParams::default();
    assert_eq!(params.max_shift_scales, DEFAULT_MAX_SHIFT_SCALES);
    assert_eq!(DEFAULT_MAX_SHIFT_SCALES, 2.0);
    // A shape of scale 2 (det 4): the bar is 4 px, inclusive.
    let shape = [[2.0, 0.0], [0.0, 2.0]];
    assert!(params.admits_shift(4.0, &shape));
    assert!(!params.admits_shift(4.0 + 1e-9, &shape));
    // The scale is sqrt|det S|: an anisotropic, rotated, reflected or skewed
    // shape with |det S| = 4 has the same bar.
    for skewed in [
        [[4.0, 0.0], [0.0, 1.0]],
        [[0.0, -2.0], [2.0, 0.0]],
        [[-2.0, 0.0], [0.0, 2.0]],
        [[2.0, 1.0], [0.0, 2.0]],
    ] {
        assert!(params.admits_shift(4.0, &skewed), "{skewed:?}");
        assert!(!params.admits_shift(4.01, &skewed), "{skewed:?}");
    }
    // The same pixel shift passes at a large scale and fails at a small one.
    assert!(params.admits_shift(3.0, &[[10.0, 0.0], [0.0, 10.0]]));
    assert!(!params.admits_shift(3.0, &[[1.0, 0.0], [0.0, 1.0]]));
    // A NaN shift and a degenerate or non-finite shape fail.
    assert!(!params.admits_shift(f64::NAN, &shape));
    assert!(!params.admits_shift(0.0, &[[1.0, 1.0], [1.0, 1.0]]));
    assert!(!params.admits_shift(0.0, &[[f64::NAN, 0.0], [0.0, 1.0]]));
    assert!(!params.admits_shift(0.0, &[[f64::INFINITY, 0.0], [0.0, 1.0]]));
}

#[test]
fn gate_out_of_frame_member_not_evaluated() {
    let params = ClusterRefineParams::default();
    let img = make_image(128, 128, texture);
    let a = [[2.5, 0.0], [0.0, 2.5]];
    // The member's seed support (±10 px around x = 3) leaves the frame.
    let feats = [
        ImageFeatures::new(&[([64.0, 64.0], a)]),
        ImageFeatures::new(&[([3.0, 64.0], a)]),
    ];
    let pyramids = [photograph(&img), photograph(&img)];
    let result = refine_sources(
        &pyramids,
        &geometry(&feats),
        &[0, 2],
        &[0, 1],
        &[0, 0],
        &params,
    );
    assert_eq!(result.member_status[1], MemberStatus::NotEvaluated);
    assert!(result.member_zncc[1].is_nan());
    assert!(result.member_shift_px[1].is_nan());
}

#[test]
fn gate_all_references_out_of_frame_is_unrefinable() {
    let params = ClusterRefineParams::default();
    let img = make_image(128, 128, texture);
    let a = [[2.5, 0.0], [0.0, 2.5]];
    let feats = [
        ImageFeatures::new(&[([3.0, 64.0], a)]),
        ImageFeatures::new(&[([64.0, 3.0], a)]),
    ];
    let pyramids = [photograph(&img), photograph(&img)];
    let result = refine_sources(
        &pyramids,
        &geometry(&feats),
        &[0, 2],
        &[0, 1],
        &[0, 0],
        &params,
    );
    assert_eq!(result.reference_members[0], REFERENCE_UNREFINABLE);
    assert_eq!(result.member_status[0], MemberStatus::NotEvaluated);
    assert_eq!(result.member_status[1], MemberStatus::NotEvaluated);
}

#[test]
fn gate_degenerate_cluster_not_evaluated() {
    // One member has a degenerate affine shape -> fewer than 2 usable members.
    let params = ClusterRefineParams::default();
    let img = make_image(128, 128, texture);
    let feats = [
        ImageFeatures::new(&[([64.0, 64.0], [[2.5, 0.0], [0.0, 2.5]])]),
        ImageFeatures::new(&[([64.0, 64.0], [[0.0, 0.0], [0.0, 0.0]])]),
    ];
    let pyramids = [photograph(&img), photograph(&img)];
    let result = refine_sources(
        &pyramids,
        &geometry(&feats),
        &[0, 2],
        &[0, 1],
        &[0, 0],
        &params,
    );
    assert_eq!(result.reference_members[0], REFERENCE_UNREFINABLE);
    assert_eq!(result.member_status[0], MemberStatus::NotEvaluated);
    assert_eq!(result.member_status[1], MemberStatus::NotEvaluated);
}

#[test]
fn one_kept_member_per_image() {
    // Two members in the same image, both refinable: exactly one Kept, the
    // other DuplicateImage. A third member sharing the reference's image is
    // DuplicateImage without evaluation.
    let params = ClusterRefineParams::default();
    let img = make_image(128, 128, texture);
    let a = [[2.5, 0.0], [0.0, 2.5]];
    let a_small = [[2.4, 0.0], [0.0, 2.4]];
    let feats = [
        ImageFeatures::new(&[([64.0, 64.0], a), ([70.0, 70.0], a_small)]),
        ImageFeatures::new(&[([64.0, 64.0], a_small), ([64.5, 64.0], a_small)]),
    ];
    let pyramids = [photograph(&img), photograph(&img)];
    // Members: (img0, f0) = reference (largest scale), (img0, f1) shares the
    // reference's image, (img1, f0) and (img1, f1) compete for image 1.
    let result = refine_sources(
        &pyramids,
        &geometry(&feats),
        &[0, 4],
        &[0, 0, 1, 1],
        &[0, 1, 0, 1],
        &params,
    );
    assert_eq!(result.reference_members[0], 0);
    assert_eq!(result.member_status[0], MemberStatus::Reference);
    assert_eq!(result.member_status[1], MemberStatus::DuplicateImage);
    let statuses = [result.member_status[2], result.member_status[3]];
    let kept = statuses
        .iter()
        .filter(|&&s| s == MemberStatus::Kept)
        .count();
    let dup = statuses
        .iter()
        .filter(|&&s| s == MemberStatus::DuplicateImage)
        .count();
    assert_eq!((kept, dup), (1, 1), "exactly one kept member per image");
}

#[test]
fn determinism_bit_identical_across_runs() {
    let run = || run_recovery_case(1.25, 20.0, 0.1, 0.07, 4.0, [0.7, -0.7], 0.3);
    let a = run();
    let b = run();
    assert_eq!(a.reference_members, b.reference_members);
    assert_eq!(a.member_status, b.member_status);
    assert_eq!(
        a.member_positions.as_slice().unwrap(),
        b.member_positions.as_slice().unwrap()
    );
    assert_eq!(
        a.member_affine_shapes.as_slice().unwrap(),
        b.member_affine_shapes.as_slice().unwrap()
    );
    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(&a.member_zncc), bits(&b.member_zncc));
    assert_eq!(bits(&a.member_shift_px), bits(&b.member_shift_px));
}

#[test]
fn avx2_matches_scalar_scores() {
    #[cfg(not(target_arch = "x86_64"))]
    {
        eprintln!("skipping: not x86_64");
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
            eprintln!("skipping: AVX2+FMA not available");
            return;
        }
        let params = ClusterRefineParams::default();
        let resolution = params.resolution;
        let support = build_support(params.window, resolution);
        let tables = SupportTables::new(&support, resolution);
        let img = make_image(128, 128, texture);
        let source = photograph(&img);
        let pool = RegionPool::for_kernel_call();
        let geo = MemberGeo {
            k_global: 0,
            image: 0,
            pos: [64.0, 64.0],
            a: [[2.5, 0.0], [0.0, 2.5]],
            scale: 2.5,
        };
        let step = 2.0 * params.radius / resolution as f64;
        let off = 0.5 * step - params.radius;
        let mut view = ViewRegions::new(&source, &pool);
        let tmpl = build_template(
            &mut view,
            &geo,
            &support,
            &tables,
            resolution,
            step,
            off,
            &Progress::none(),
        )
        .unwrap()
        .unwrap();

        // Score a spread of perturbed warps through both paths.
        let mut tiles = TileCache::default();
        let cases: [([f64; 2], Mat2); 4] = [
            ([0.0, 0.0], [[0.0, 0.0], [0.0, 0.0]]),
            ([1.5, -0.5], [[0.05, 0.02], [-0.03, 0.04]]),
            ([-2.0, 1.0], [[-0.08, 0.0], [0.0, -0.08]]),
            ([0.3, 0.3], [[0.0, 0.12], [-0.12, 0.0]]),
        ];
        for (t, d) in cases {
            let id = [[1.0 + d[0][0], d[0][1]], [d[1][0], 1.0 + d[1][1]]];
            let b = mul2(&id, &geo.a);
            let map = warp_map(geo.pos, t, &b, step, off);
            let level = level_for_map(&map, source.layout().levels());
            let lmap = map_at_level(&map, level);
            let bbox = super::kernels::grid_bbox(&lmap, resolution);
            let tile = tiles
                .get_or_build(&source, &pool, level, bbox, &Progress::none())
                .unwrap()
                .unwrap();
            let a32 = {
                let a = &lmap.a;
                [
                    a[0] as f32,
                    a[1] as f32,
                    (a[2] - 0.5 - tile.x0 as f64) as f32,
                    a[3] as f32,
                    a[4] as f32,
                    (a[5] - 0.5 - tile.y0 as f64) as f32,
                ]
            };
            let scalar = eval_zncc_scalar(a32, tile, &tables, &tmpl).unwrap();
            // SAFETY: feature availability checked above.
            let avx2 =
                unsafe { super::kernels::eval_zncc_avx2(a32, tile, &tables, &tmpl).unwrap() };
            assert!(
                (scalar - avx2).abs() < 1e-4,
                "scalar {scalar} vs avx2 {avx2} diverge"
            );
        }
    }
}

// ── The gates at the refined shape ──────────────────────────────────────────

/// [`texture`] left of `x = 57` and flat to its right: a member's grid around
/// `(64, 64)` at shape `2.5` spans `x` from 49 to 79, so its left column of
/// cells is textured and the other six cells are flat or hold the step.
fn texture_left_third(x: f64, y: f64) -> f64 {
    if x < 57.0 {
        texture(x, y)
    } else {
        127.0
    }
}

/// [`texture`] with its two fine terms weakened to three tenths: the same surface
/// seen out of focus, so its patch at the true shape slides further over
/// itself than [`texture`]'s does.
fn defocused_texture(x: f64, y: f64) -> f64 {
    127.0
        + 40.0 * (0.11 * x + 0.06 * y + 1.3).sin()
        + 28.0 * (0.05 * x - 0.12 * y + 0.7).sin()
        + 20.0 * (0.17 * x + 0.13 * y + 2.9).sin()
        + 10.0 * (0.29 * x - 0.23 * y + 0.4).cos()
        + 4.5 * (0.83 * x + 0.47 * y + 0.2).sin()
        + 3.6 * (-0.52 * x + 0.88 * y + 1.1).sin()
}

#[test]
fn capped_cells_are_the_cells_at_the_cap_or_with_no_reading() {
    let mut cells = [[0.5; 3]; 3];
    assert_eq!(capped_cell_count(&cells), 0);
    cells[0][0] = 3.0;
    cells[1][2] = f64::NAN;
    cells[2][2] = 2.999;
    assert_eq!(capped_cell_count(&cells), 2);
    assert_eq!(capped_cell_count(&[[3.0; 3]; 3]), 9);
}

#[test]
fn the_refined_shape_verdict_follows_both_bars() {
    let sharp = [[0.5; 3]; 3];
    let mut three_capped = sharp;
    three_capped[0] = [3.0; 3];
    let on = ClusterRefineParams {
        regate_at_refined_shape: true,
        max_capped_cells: 2,
        ..Default::default()
    };
    assert!(on.refined_shape_gate_is_on() && on.capped_cell_gate_is_on());
    assert_eq!(on.refined_shape_verdict(1.0, &sharp), None);
    assert_eq!(on.refined_shape_verdict(2.5, &sharp), None);
    assert_eq!(
        on.refined_shape_verdict(2.6, &sharp),
        Some(MemberStatus::RejectedUnlocalizableRefined)
    );
    assert_eq!(
        on.refined_shape_verdict(f64::NAN, &sharp),
        Some(MemberStatus::RejectedUnlocalizableRefined)
    );
    assert_eq!(
        on.refined_shape_verdict(1.0, &three_capped),
        Some(MemberStatus::RejectedUnlocalizableCells)
    );
    // A member failing both takes the whole grid's status.
    assert_eq!(
        on.refined_shape_verdict(3.0, &three_capped),
        Some(MemberStatus::RejectedUnlocalizableRefined)
    );
    // Three capped cells pass a bar of three.
    let three = ClusterRefineParams {
        max_capped_cells: 3,
        ..on.clone()
    };
    assert_eq!(three.refined_shape_verdict(1.0, &three_capped), None);
    // The whole-grid gate is off without its flag, and with the member gate's
    // bar off; nine turns the cell gate off.
    let off = ClusterRefineParams {
        regate_at_refined_shape: false,
        max_capped_cells: CELL_COUNT,
        ..Default::default()
    };
    assert!(!off.reads_refined_shape());
    assert_eq!(off.refined_shape_verdict(3.0, &[[3.0; 3]; 3]), None);
    let bar_off = ClusterRefineParams {
        max_member_zncc_self_similarity_radius: 0.0,
        ..on.clone()
    };
    assert!(!bar_off.refined_shape_gate_is_on());
    assert_eq!(bar_off.refined_shape_verdict(3.0, &sharp), None);
}

#[test]
fn the_member_reading_counts_flat_cells_as_capped() {
    let params = ClusterRefineParams::default();
    let a = [[2.5, 0.0], [0.0, 2.5]];
    let read = |f: fn(f64, f64) -> f64| {
        let pyr = pyramid(&make_image(128, 128, f));
        let parts = member_zncc_self_similarity_parts(&pyr, [64.0, 64.0], a, &params)
            .expect("an interior member's grid can be sampled");
        // The parts' whole is the up-front gate's template, read with shared
        // sums.
        let whole = member_zncc_self_similarity_radius(&pyr, [64.0, 64.0], a, &params).unwrap();
        assert!(
            (parts.whole.radius - whole).abs() < 1e-4,
            "{} {whole}",
            parts.whole.radius
        );
        let cells = parts
            .grid
            .each_ref()
            .map(|row| row.each_ref().map(|c| c.radius));
        (parts.whole.radius, capped_cell_count(&cells))
    };
    let (radius, capped) = read(texture);
    assert!(radius < 1.5, "textured: {radius}");
    assert_eq!(capped, 0);
    // Texture in the left column of cells pins the whole patch, while the six
    // cells to its right match themselves at every shift.
    let (radius, capped) = read(texture_left_third);
    assert!(radius <= 2.5, "textured third: {radius}");
    assert!(capped >= 6, "textured third: {capped} capped cells");
    let (radius, capped) = read(|_, _| 127.0);
    assert_eq!(radius, 3.0);
    assert_eq!(capped, 9);
}

/// One cluster over the same point in two images showing `f`, both members
/// at shape `2.5`: member 0 is the reference and member 1 is refined against
/// it.
fn run_pair(f: fn(f64, f64) -> f64, params: &ClusterRefineParams) -> ClusterRefineResult {
    let a = [[2.5, 0.0], [0.0, 2.5]];
    let feats = [
        ImageFeatures::new(&[([64.0, 64.0], a)]),
        ImageFeatures::new(&[([64.0, 64.0], a)]),
    ];
    let pyramids = [
        photograph(&make_image(128, 128, f)),
        photograph(&make_image(128, 128, f)),
    ];
    refine_sources(
        &pyramids,
        &geometry(&feats),
        &[0, 2],
        &[0, 1],
        &[0, 0],
        params,
    )
}

#[test]
fn the_capped_cell_gate_refuses_a_member_textured_in_one_third() {
    // The member's whole patch pins a position, so the up-front gate and the
    // whole-grid gate at the refined shape pass it, but six of its nine cells
    // are capped: a bar of five refuses it.
    let five = ClusterRefineParams {
        max_capped_cells: 5,
        ..Default::default()
    };
    let result = run_pair(texture_left_third, &five);
    assert_eq!(result.member_status[0], MemberStatus::Reference);
    assert_eq!(
        result.member_status[1],
        MemberStatus::RejectedUnlocalizableCells
    );
    // A refused member keeps its measurement and its readings.
    assert!(result.member_zncc[1] > 0.99);
    let radius = result.refined_zncc_self_similarity_radius[1];
    assert!(radius <= 2.5, "{radius}");
    let cells = result.refined_zncc_self_similarity_radius_grid[1].map(|r| r.map(f64::from));
    assert_eq!(capped_cell_count(&cells), 6);
    // The reference is not read at the refined shape.
    assert!(result.refined_zncc_self_similarity_radius[0].is_nan());

    // The default bar, eight, keeps it, with the same readings; with both
    // gates off nothing is read.
    let default = run_pair(texture_left_third, &ClusterRefineParams::default());
    assert_eq!(default.member_status[1], MemberStatus::Kept);
    assert_eq!(
        default.refined_zncc_self_similarity_radius[1].to_bits(),
        radius.to_bits()
    );
    let off = run_pair(
        texture_left_third,
        &ClusterRefineParams {
            regate_at_refined_shape: false,
            max_capped_cells: CELL_COUNT,
            ..Default::default()
        },
    );
    assert_eq!(off.member_status[1], MemberStatus::Kept);
    assert!(off.refined_zncc_self_similarity_radius[1].is_nan());
    assert!(off.refined_zncc_self_similarity_radius_grid[1]
        .iter()
        .flatten()
        .all(|r| r.is_nan()));
    // The readings change no other output.
    assert_eq!(
        off.member_zncc[1].to_bits(),
        default.member_zncc[1].to_bits()
    );
    assert_eq!(off.member_affine_shapes, default.member_affine_shapes);
}

#[test]
fn the_gates_at_the_refined_shape_are_on_by_default() {
    let params = ClusterRefineParams::default();
    assert!(params.regate_at_refined_shape);
    assert_eq!(params.max_capped_cells, DEFAULT_MAX_CAPPED_CELLS);
    assert_eq!(DEFAULT_MAX_CAPPED_CELLS, 8);
    assert!(params.refined_shape_gate_is_on() && params.capped_cell_gate_is_on());
}

/// A cluster whose member passes the up-front gate at its SIFT seed and not
/// at its refined shape: the reference shows [`texture`] magnified by 1.4 at
/// shape `3.5`, and the member shows the same surface out of focus
/// ([`defocused_texture`]) at its true shape `2.5`, detected at a shape 1.35
/// times too large. The seed's grid spans more of the defocused surface, so it
/// reads sharper than the grid at the true shape the cascade recovers.
fn run_defocused_member(params: &ClusterRefineParams) -> (ClusterRefineResult, ImageU8Pyramid) {
    let zoom = 1.4;
    let a_ref = [[2.5 * zoom, 0.0], [0.0, 2.5 * zoom]];
    let seed = [[2.5 * 1.35, 0.0], [0.0, 2.5 * 1.35]];
    let reference = photograph(&make_image(128, 128, move |x, y| {
        texture(64.0 + (x - 64.0) / zoom, 64.0 + (y - 64.0) / zoom)
    }));
    let member = photograph(&make_image(128, 128, defocused_texture));
    let member_again = pyramid(&make_image(128, 128, defocused_texture));
    let feats = [
        ImageFeatures::new(&[([64.0, 64.0], a_ref)]),
        ImageFeatures::new(&[([64.0, 64.0], seed)]),
    ];
    let result = refine_sources(
        &[reference, member],
        &geometry(&feats),
        &[0, 2],
        &[0, 1],
        &[0, 0],
        params,
    );
    (result, member_again)
}

#[test]
fn the_whole_grid_gate_reads_the_member_at_its_refined_shape() {
    let params = ClusterRefineParams::default();
    let seed = [[2.5 * 1.35, 0.0], [0.0, 2.5 * 1.35]];
    let (result, member) = run_defocused_member(&params);
    // The up-front gate reads the seed and passes it.
    let at_seed = member_zncc_self_similarity_radius(&member, [64.0, 64.0], seed, &params).unwrap();
    assert!(at_seed < 2.5, "at the seed: {at_seed}");
    assert_eq!(result.member_status[0], MemberStatus::Reference);
    assert_eq!(
        result.member_status[1],
        MemberStatus::RejectedUnlocalizableRefined
    );
    // The cascade found the true shape, and the reading is the up-front
    // gate's own reading of the member's grid there.
    let shape = result.member_affine_shapes.index_axis(ndarray::Axis(0), 1);
    let shape = [
        [shape[[0, 0]], shape[[0, 1]]],
        [shape[[1, 0]], shape[[1, 1]]],
    ];
    assert!(
        (shape[0][0] - 2.5).abs() < 0.15 && (shape[1][1] - 2.5).abs() < 0.15,
        "{shape:?}"
    );
    let position = [
        result.member_positions[[1, 0]],
        result.member_positions[[1, 1]],
    ];
    let at_refined = member_zncc_self_similarity_radius(&member, position, shape, &params).unwrap();
    assert!(at_refined > 2.5, "at the refined shape: {at_refined}");
    assert_eq!(
        result.refined_zncc_self_similarity_radius[1].to_bits(),
        (at_refined as f32).to_bits()
    );
    // The member keeps its measurement.
    assert!(result.member_zncc[1] >= params.min_zncc as f32);

    // Without the gate it is kept, at the same shape.
    let off = ClusterRefineParams {
        regate_at_refined_shape: false,
        ..Default::default()
    };
    let (kept, _) = run_defocused_member(&off);
    assert_eq!(kept.member_status[1], MemberStatus::Kept);
    assert_eq!(kept.member_affine_shapes, result.member_affine_shapes);
    // The cell gate still reads the grid, so the readings are there.
    assert_eq!(
        kept.refined_zncc_self_similarity_radius[1].to_bits(),
        result.refined_zncc_self_similarity_radius[1].to_bits()
    );
}

// ── Rotation starts ─────────────────────────────────────────────────────────

/// A two-member cluster whose member image is the reference image turned by
/// `rot_deg` about the keypoint, with the member's SIFT seed left unturned
/// (the same shape as the reference's), refined with `rotation_starts`
/// starts. Returns the result, the angle in degrees by which the recovered
/// reference-to-member warp `W = S·S_ref⁻¹` differs from the true turn, and
/// its support-grid RMSE against the truth in px. Both members have the same
/// scale, so the first is the reference.
fn run_turned_member(rot_deg: f64, rotation_starts: u32) -> (ClusterRefineResult, f64, f64) {
    run_turned_member_limited(rot_deg, rotation_starts, MAX_PATCH_ELONGATION)
}

/// [`run_turned_member`] with the members' elongation limit at
/// `max_elongation`.
fn run_turned_member_limited(
    rot_deg: f64,
    rotation_starts: u32,
    max_elongation: f64,
) -> (ClusterRefineResult, f64, f64) {
    let params = ClusterRefineParams {
        rotation_starts,
        ..ClusterRefineParams::default()
    };
    let centre = [64.0, 64.0];
    let a_ref = [[2.5, 0.0], [0.0, 2.5]];
    let turn = rot2(rot_deg);
    let turn_inv = rot2(-rot_deg);
    let img1 = make_image(128, 128, texture);
    let img2 = make_image(128, 128, |x, y| {
        let p = matvec(&turn_inv, [x - centre[0], y - centre[1]]);
        texture(p[0] + centre[0], p[1] + centre[1])
    });
    let feats = [
        ImageFeatures::new(&[(centre, a_ref)]),
        ImageFeatures::new(&[(centre, a_ref)]),
    ];
    let pyramids = [photograph(&img1), photograph(&img2)];
    let result = refine_sources_with_elongation_limit(
        &[&pyramids[0], &pyramids[1]],
        &geometry(&feats),
        &[0, 2],
        &[0, 1],
        &[0, 0],
        &params,
        max_elongation,
    );
    assert_eq!(result.reference_members[0], 0);
    let rec = result.member_affine_shapes.index_axis(ndarray::Axis(0), 1);
    let s_mem = [[rec[[0, 0]], rec[[0, 1]]], [rec[[1, 0]], rec[[1, 1]]]];
    let w = mul2(&s_mem, &inv2(&a_ref));
    // The rotation of `W`'s closest similarity, against the true turn.
    let angle = (w[1][0] - w[0][1]).atan2(w[0][0] + w[1][1]).to_degrees();
    let mut err = (angle - rot_deg).rem_euclid(360.0);
    if err > 180.0 {
        err = 360.0 - err;
    }
    let p = [
        result.member_positions[[1, 0]],
        result.member_positions[[1, 1]],
    ];
    let res = params.resolution as usize;
    let step = 2.0 * params.radius / res as f64;
    let off = 0.5 * step - params.radius;
    let mut sq_sum = 0.0;
    for row in 0..res {
        for col in 0..res {
            let u = [col as f64 * step + off, row as f64 * step + off];
            let x = matvec(&a_ref, u);
            let got = matvec(&w, x);
            let want = matvec(&turn, x);
            sq_sum += (p[0] + got[0] - centre[0] - want[0]).powi(2)
                + (p[1] + got[1] - centre[1] - want[1]).powi(2);
        }
    }
    let rmse = (sq_sum / (res * res) as f64).sqrt();
    (result, err, rmse)
}

#[test]
fn rotation_starts_default_is_twelve() {
    assert_eq!(ClusterRefineParams::default().rotation_starts, 12);
    assert_eq!(DEFAULT_ROTATION_STARTS, 12);
}

#[test]
fn rotation_start_warps_turn_the_seed_and_keep_its_singular_values() {
    let m0 = [[1.3, 0.2], [-0.1, 0.8]];
    let fro = |a: &Mat2| a.iter().flatten().map(|v| v * v).sum::<f64>();
    let warps = rotation_start_warps(&m0, 12);
    assert_eq!(warps.len(), 12);
    assert_eq!(warps[0], m0, "the first start is the seed itself");
    for (k, w) in warps.iter().enumerate() {
        // `R·M₀` keeps the determinant and the Frobenius norm of `M₀`.
        assert!((det2(w) - det2(&m0)).abs() < 1e-12, "start {k}");
        assert!((fro(w) - fro(&m0)).abs() < 1e-12, "start {k}");
        let turn = mul2(w, &inv2(&m0));
        let angle = turn[1][0].atan2(turn[0][0]).to_degrees().rem_euclid(360.0);
        let want = 30.0 * k as f64;
        let diff = (angle - want).abs().min(360.0 - (angle - want).abs());
        assert!(diff < 1e-9, "start {k}: {angle}");
    }
    assert_eq!(rotation_start_warps(&m0, 1), vec![m0]);
    assert_eq!(rotation_start_warps(&m0, 0), vec![m0], "0 reads as 1");
}

#[test]
fn rotation_starts_recover_a_member_turned_away_from_its_seed() {
    for rot_deg in [60.0, 150.0, -105.0] {
        let (result, err, rmse) = run_turned_member(rot_deg, DEFAULT_ROTATION_STARTS);
        assert_eq!(
            result.member_status[1],
            MemberStatus::Kept,
            "turn {rot_deg}: zncc {}, shift {}",
            result.member_zncc[1],
            result.member_shift_px[1],
        );
        assert!(
            result.member_zncc[1] as f64 >= ClusterRefineParams::default().min_zncc,
            "turn {rot_deg}: zncc {}",
            result.member_zncc[1]
        );
        assert!(err < 1.0, "turn {rot_deg}: rotation off by {err:.2} deg");
        assert!(rmse < 0.3, "turn {rot_deg}: support-grid RMSE {rmse:.3} px");
    }
}

#[test]
fn one_rotation_start_does_not_recover_a_member_turned_away_from_its_seed() {
    for rot_deg in [60.0, 150.0] {
        let (result, err, _) = run_turned_member(rot_deg, 1);
        let recovered = result.member_status[1] == MemberStatus::Kept && err < 5.0;
        assert!(
            !recovered,
            "turn {rot_deg}: one start recovered it (status {:?}, zncc {}, off by {err:.2} deg)",
            result.member_status[1], result.member_zncc[1],
        );
    }
}

#[test]
fn rotation_starts_are_deterministic() {
    let run = || run_turned_member(150.0, DEFAULT_ROTATION_STARTS).0;
    let (a, b) = (run(), run());
    assert_eq!(result_fingerprint(&a), result_fingerprint(&b));
    assert_eq!(a.member_status, b.member_status);
}

/// A fingerprint of the outputs a refinement returns, over the bits of each
/// value (FNV-1a).
fn result_fingerprint(r: &ClusterRefineResult) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |bits: u64| {
        for byte in bits.to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    r.reference_members.iter().for_each(|&v| eat(v as u64));
    r.member_status.iter().for_each(|&v| eat(v as u64));
    r.member_positions.iter().for_each(|v| eat(v.to_bits()));
    r.member_affine_shapes.iter().for_each(|v| eat(v.to_bits()));
    r.member_zncc.iter().for_each(|v| eat(v.to_bits() as u64));
    r.member_zncc_middle
        .iter()
        .for_each(|v| eat(v.to_bits() as u64));
    r.member_zncc_grid
        .iter()
        .flatten()
        .flatten()
        .for_each(|v| eat(v.to_bits() as u64));
    r.member_shift_px
        .iter()
        .for_each(|v| eat(v.to_bits() as u64));
    h
}

/// One case of [`run_recovery_case_with`]: scale, rotation in degrees, shear,
/// seed log-scale error, seed rotation error in degrees, shift in pixels, and
/// the largest accepted RMSE.
type RecoveryCase = (f64, f64, f64, f64, f64, [f64; 2], f64);

/// The cases of [`synthetic_recovery_across_warp_range`] and one member
/// turned 60° from its seed, with one rotation start, fingerprinted.
fn one_start_fingerprints() -> Vec<u64> {
    let one = ClusterRefineParams {
        rotation_starts: 1,
        ..ClusterRefineParams::default()
    };
    let cases: [RecoveryCase; 5] = [
        (1.0, 0.0, 0.0, 0.07, 4.0, [1.0, 0.0], 0.3),
        (0.8, -12.0, 0.1, -0.07, -4.0, [0.0, 1.0], 0.3),
        (1.25, 20.0, 0.0, 0.07, 4.0, [0.7, -0.7], 0.32),
        (1.5, 8.0, 0.15, -0.05, 3.0, [-0.7, 0.7], 0.3),
        (0.9, -20.0, -0.15, 0.05, -3.0, [-1.0, 0.0], 0.3),
    ];
    cases
        .into_iter()
        .map(|(s, r, sh, ds, dr, t, max)| {
            result_fingerprint(&run_recovery_case_with(&one, s, r, sh, ds, dr, t, max))
        })
        .chain([result_fingerprint(&run_turned_member(60.0, 1).0)])
        .collect()
}

/// What the refinement returned for [`one_start_fingerprints`]' cases before
/// it had rotation starts, recorded from that build on x86-64 with AVX2.
/// Recorded again when the middle and grid readings (`PartZncc`) moved from
/// `f64` to `f32` arithmetic: those readings moved in their last digit, and a
/// hash of every other field of the result was the same before and after.
const SEED_ONLY_FINGERPRINTS: [u64; 6] = [
    0x6737_0b56_7625_f079,
    0x6f22_6904_0889_3156,
    0xb2d8_fec0_aecf_6fbd,
    0xaa78_344e_e5c1_ff76,
    0x24bb_835e_bb3f_7626,
    0x3a9e_f203_c419_bf58,
];

/// One rotation start reproduces, bit for bit, what the refinement returned
/// before it had rotation starts. The fingerprints were recorded on x86-64
/// with AVX2, and the scalar kernel rounds differently, so the comparison
/// runs only there.
#[test]
fn one_rotation_start_reproduces_the_seed_only_refinement() {
    #[cfg(target_arch = "x86_64")]
    {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let got = one_start_fingerprints();
        assert_eq!(got, SEED_ONLY_FINGERPRINTS, "{got:#018x?}");
    }
}

/// Where the SIFT seed scores best among the starts, the cascade runs from it
/// on tiles of its own, so the result is the single-start result bit for bit.
#[test]
fn a_seed_that_scores_best_reproduces_the_single_start_result() {
    let one = ClusterRefineParams {
        rotation_starts: 1,
        ..ClusterRefineParams::default()
    };
    let twelve = ClusterRefineParams::default();
    for (s, r, sh, ds, dr, t) in [
        (1.0, 0.0, 0.0, 0.07, 4.0, [1.0, 0.0]),
        (1.25, 20.0, 0.0, 0.07, 4.0, [0.7, -0.7]),
        (0.9, -20.0, -0.15, 0.05, -3.0, [-1.0, 0.0]),
    ] {
        let a = run_recovery_case_with(&one, s, r, sh, ds, dr, t, 0.32);
        let b = run_recovery_case_with(&twelve, s, r, sh, ds, dr, t, 0.32);
        assert_eq!(
            result_fingerprint(&a),
            result_fingerprint(&b),
            "scale {s}, rotation {r}"
        );
    }
}

/// A member grid read through a tiled photograph equals the grid
/// `sample_member_grid` reads from the whole pyramid, bit for bit, through a
/// region copied from the pool and through 32 px tiles: at an interior
/// position, across a tile corner, off each of the image's edges, at a shape
/// that selects a coarser level, and for a degenerate shape and a non-finite
/// position, which both refuse.
#[test]
fn a_member_grid_read_through_a_tiled_photograph_equals_the_whole_pyramid() {
    use crate::camera::sampler::{RegionPool, ViewRegions};
    use crate::camera::TiledPhotograph;
    let img = make_image(150, 110, texture);
    let pyr = std::sync::Arc::new(pyramid(&img));
    let source = TiledPhotograph::cut(&pyr, 32);
    let params = ClusterRefineParams::default();
    let wide = ClusterRefineParams {
        radius: params.radius * 3.0,
        resolution: params.resolution * 3,
        ..params.clone()
    };
    let similarity = [[1.5, 0.3], [-0.2, 1.4]];
    let coarse = [[5.0, 0.4], [-0.6, 4.5]];
    let cases = [
        ([75.0, 55.0], similarity),
        ([64.2, 31.7], similarity),
        ([-3.0, 50.0], similarity),
        ([152.0, 108.0], similarity),
        ([70.0, -2.5], similarity),
        ([75.0, 55.0], coarse),
        ([75.0, 55.0], [[1.0, 2.0], [0.5, 1.0]]),
        ([f64::NAN, 55.0], similarity),
    ];
    let mut read = 0;
    for (position, shape) in cases {
        for params in [&params, &wide] {
            let want = sample_member_grid(&pyr, position, shape, params);
            for capacity in [u64::MAX, 0] {
                let pool = RegionPool::with_capacity(capacity);
                let got = sample_source_member_grid(
                    &mut ViewRegions::new(&source, &pool),
                    position,
                    shape,
                    params,
                    &Progress::none(),
                )
                .expect("a photograph in memory reads");
                let bits = |g: &Option<Vec<f32>>| {
                    g.as_ref()
                        .map(|g| g.iter().map(|v| v.to_bits()).collect::<Vec<_>>())
                };
                assert_eq!(
                    bits(&got),
                    bits(&want),
                    "{position:?}, {shape:?}, radius {}, pool {capacity}",
                    params.radius
                );
                if got.is_some() {
                    read += 1;
                    let stats = pool.stats();
                    let path = if capacity == 0 {
                        stats.tiled_reads
                    } else {
                        stats.copied_reads
                    };
                    assert_eq!(path, 1, "{stats:?}");
                }
            }
        }
    }
    assert_eq!(read, 24, "a case meant to sample refused");
}

/// [`result_fingerprint`] extended over the readings at the refined shape and
/// the piecewise stage's cells, so it covers every member-parallel output.
fn full_fingerprint(r: &ClusterRefineResult) -> u64 {
    let mut h = result_fingerprint(r);
    let mut eat = |bytes: &[u8]| {
        for &byte in bytes {
            h ^= byte as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    for v in &r.refined_zncc_self_similarity_radius {
        eat(&v.to_bits().to_le_bytes());
    }
    for v in r
        .refined_zncc_self_similarity_radius_grid
        .iter()
        .flatten()
        .flatten()
    {
        eat(&v.to_bits().to_le_bytes());
    }
    // `Debug` prints each float as the shortest string that reads back as
    // the same value, so the text carries every bit of the cells.
    eat(format!("{:?}", r.cells).as_bytes());
    h
}

/// The cases of [`synthetic_recovery_across_warp_range`] at the default
/// settings and with the piecewise stage on, and a member turned 60° from
/// its seed, refined with the members' elongation limit at `max_elongation`:
/// clusters whose every member and every evaluation stays well within
/// [`MAX_PATCH_ELONGATION`].
fn within_limit_results(max_elongation: f64) -> Vec<ClusterRefineResult> {
    let default = ClusterRefineParams::default();
    let piecewise = ClusterRefineParams {
        piecewise: Some(PiecewiseParams::default()),
        ..ClusterRefineParams::default()
    };
    let cases: [RecoveryCase; 5] = [
        (1.0, 0.0, 0.0, 0.07, 4.0, [1.0, 0.0], 0.3),
        (0.8, -12.0, 0.1, -0.07, -4.0, [0.0, 1.0], 0.3),
        (1.25, 20.0, 0.0, 0.07, 4.0, [0.7, -0.7], 0.32),
        (1.5, 8.0, 0.15, -0.05, 3.0, [-0.7, 0.7], 0.3),
        (0.9, -20.0, -0.15, 0.05, -3.0, [-1.0, 0.0], 0.3),
    ];
    let mut results = Vec::new();
    for params in [&default, &piecewise] {
        for (s, r, sh, ds, dr, t, max) in cases {
            results.push(run_recovery_case_limited(
                params,
                max_elongation,
                s,
                r,
                sh,
                ds,
                dr,
                t,
                max,
            ));
        }
    }
    results.push(run_turned_member_limited(60.0, DEFAULT_ROTATION_STARTS, max_elongation).0);
    results
}

/// On clusters whose members and evaluations all stay within the elongation
/// limit, the limit turns nothing away, and every output is, bit for bit,
/// what the refinement returns for the same clusters with the limit switched
/// off.
#[test]
fn a_cluster_within_the_elongation_limit_is_refined_as_without_the_limit() {
    let limited = within_limit_results(MAX_PATCH_ELONGATION);
    let unlimited = within_limit_results(f64::INFINITY);
    for r in &limited {
        assert_eq!(r.elongated_members, 0);
        assert_eq!(r.elongated_evaluations, 0);
    }
    let limited: Vec<u64> = limited.iter().map(full_fingerprint).collect();
    let unlimited: Vec<u64> = unlimited.iter().map(full_fingerprint).collect();
    assert_eq!(limited, unlimited);
}

/// Texture units per keypoint-frame unit in [`shaped_image`].
const SHAPED_TEXTURE_UNITS: f64 = 2.0;

/// An image of [`texture`] that a feature of affine shape `a` at `centre`
/// sees at texture scale [`SHAPED_TEXTURE_UNITS`]: the keypoint frame's `u`
/// shows the texture at `SHAPED_TEXTURE_UNITS · u`. Two such images, each with
/// its own shape, show the same surface, related by the affine map from one
/// shape to the other.
fn shaped_image(w: u32, h: u32, centre: [f64; 2], a: &Mat2) -> ImageU8 {
    let inv = inv2(a);
    make_image(w, h, |x, y| {
        let u = matvec(&inv, [x - centre[0], y - centre[1]]);
        texture(
            SHAPED_TEXTURE_UNITS * u[0] + 7.0,
            SHAPED_TEXTURE_UNITS * u[1] + 3.0,
        )
    })
}

/// Settings for the elongation tests: a template of half-width 8 at 16
/// samples a side, so the grid's step is exactly 1 and a shape's map is the
/// shape itself, with the member gates off so every member that validates
/// reaches the cascade.
fn elongation_params() -> ClusterRefineParams {
    ClusterRefineParams {
        radius: 8.0,
        resolution: 16,
        max_member_zncc_self_similarity_radius: 0.0,
        ..ClusterRefineParams::default()
    }
}

/// The reference shape of the elongation tests: a similarity of scale 16, a
/// power of two, so `M₀ = A_mem · A_ref⁻¹` and `M₀ · A_ref` are exact for the
/// members' shapes and a member's seed map is its detected shape bit for bit.
const ELONGATION_REFERENCE: Mat2 = [[16.0, 0.0], [0.0, 16.0]];

/// Refine one cluster: the reference [`ELONGATION_REFERENCE`] at the middle of
/// a 320 px square image, then one member per entry of `members`, each in an
/// image of its own, 96 x 640 px, showing the surface through the entry's
/// first shape, with the entry's second shape as its SIFT seed.
fn run_elongated_members(members: &[(Mat2, Mat2)]) -> ClusterRefineResult {
    let ref_centre = [160.0, 160.0];
    let mem_centre = [48.0, 320.0];
    let mut images = vec![shaped_image(320, 320, ref_centre, &ELONGATION_REFERENCE)];
    let mut feats = vec![ImageFeatures::new(&[(ref_centre, ELONGATION_REFERENCE)])];
    for (truth, seed) in members {
        images.push(shaped_image(96, 640, mem_centre, truth));
        feats.push(ImageFeatures::new(&[(mem_centre, *seed)]));
    }
    let pyramids: Vec<TiledPhotograph> = images.iter().map(photograph).collect();
    let n = members.len() as u32 + 1;
    refine_sources(
        &pyramids,
        &geometry(&feats),
        &[0, n],
        &(0..n).collect::<Vec<_>>(),
        &vec![0; n as usize],
        &elongation_params(),
    )
}

/// The elongation of member `k`'s stored shape.
fn stored_elongation(r: &ClusterRefineResult, k: usize) -> f64 {
    let s = r.member_affine_shapes.index_axis(ndarray::Axis(0), k);
    elongation(s[[0, 0]], s[[0, 1]], s[[1, 0]], s[[1, 1]])
}

#[test]
fn the_elongation_limit_is_the_anisotropic_sampler_s() {
    assert_eq!(MAX_PATCH_ELONGATION, 16.0);
    assert_eq!(
        MAX_PATCH_ELONGATION,
        crate::camera::sampler::MAX_ANISOTROPY as f64
    );
    // The closed form: a similarity reads 1, a turned stretch its stretch,
    // and a singular map is past every limit.
    assert_eq!(elongation(3.0, 0.0, 0.0, 3.0), 1.0);
    let turned = mul2(&rot2(30.0), &[[2.0, 0.0], [0.0, 10.0]]);
    let e = elongation(turned[0][0], turned[0][1], turned[1][0], turned[1][1]);
    assert!((e - 5.0).abs() < 1e-12, "{e}");
    let limit = ElongationLimit::new(MAX_PATCH_ELONGATION);
    assert!(!limit.admits_shape(&[[1.0, 2.0], [2.0, 4.0]]));
    assert!(!limit.admits_shape(&[[f64::NAN, 0.0], [0.0, 1.0]]));
}

/// A member whose detected shape's elongation is exactly the limit is
/// refined, and one just past it is not evaluated and is counted as
/// elongated.
#[test]
fn a_member_at_the_elongation_limit_is_refined_and_one_past_it_is_not() {
    let at_limit = [[2.0, 0.0], [0.0, 32.0]];
    // The next `f32` above 32, as a `.sift` file would store it.
    let past = [
        [2.0, 0.0],
        [0.0, f32::from_bits(32f32.to_bits() + 1) as f64],
    ];
    let limit = ElongationLimit::new(MAX_PATCH_ELONGATION);
    assert!(limit.admits_shape(&at_limit));
    assert_eq!(elongation(2.0, 0.0, 0.0, 32.0), MAX_PATCH_ELONGATION);
    assert!(!limit.admits_shape(&past));

    let r = run_elongated_members(&[(at_limit, at_limit), (at_limit, past)]);
    assert_eq!(r.reference_members, [0]);
    assert!(
        r.member_status[1].is_measured(),
        "at the limit: {:?}",
        r.member_status[1]
    );
    assert!(r.member_zncc[1] > 0.85, "zncc {}", r.member_zncc[1]);
    assert!(stored_elongation(&r, 1) <= MAX_PATCH_ELONGATION);
    assert_eq!(r.member_status[2], MemberStatus::NotEvaluated);
    assert!(r.member_zncc[2].is_nan());
    assert_eq!(r.elongated_members, 1);
}

/// A member whose surface is stretched 20 times, seeded 15 times, pulls the
/// cascade towards a map past the limit: those evaluations score as out of
/// frame, the simplex retreats, and the shape returned is within the limit,
/// close to it.
#[test]
fn a_cascade_driven_past_the_elongation_limit_retreats_within_it() {
    let truth = [[2.0, 0.0], [0.0, 40.0]];
    let seed = [[2.0, 0.0], [0.0, 30.0]];
    let r = run_elongated_members(&[(truth, seed)]);
    assert_eq!(r.reference_members, [0]);
    assert!(r.member_status[1].is_measured(), "{:?}", r.member_status[1]);
    assert_eq!(r.elongated_members, 0);
    assert!(r.elongated_evaluations > 0);
    let e = stored_elongation(&r, 1);
    assert!(e <= MAX_PATCH_ELONGATION, "returned elongation {e}");
    assert!(e > 15.5, "the cascade did not move towards the limit: {e}");
}

// ── A read that fails inside the cascade ────────────────────────────────────

/// The template grid's map at `shape` reads level 1 above this scale and
/// level 0 below it: the map's singular values are the shape's times the
/// grid step, and level 1 starts where they reach 2.
fn level_one_scale(params: &ClusterRefineParams) -> f64 {
    2.0 / (2.0 * params.radius / params.resolution.max(2) as f64)
}

/// `pyramid` cut into 8 px tiles, holding its level 1 whole and, of every
/// other level, only the tile in the corner of level 0: a read of level 1
/// succeeds and a read near the middle of level 0 asks for tiles it does not
/// hold.
fn level_one_only(pyramid: &ImageU8Pyramid) -> TiledPhotograph {
    let whole = TiledPhotograph::cut(pyramid, 8);
    let (cols, rows) = whole.layout().tiles(1);
    let level_one = (0..rows)
        .flat_map(|row| (0..cols).map(move |col| crate::camera::TileKey { level: 1, col, row }));
    let corner = crate::camera::TileKey {
        level: 0,
        col: 0,
        row: 0,
    };
    let tiles = level_one
        .chain([corner])
        .map(|key| whole.tile(key, &Progress::none()).expect("a tile"));
    TiledPhotograph::from_tiles(whole.layout().clone(), tiles).expect("the layout's tiles")
}

/// A reference and a member of one cluster whose member gate and template
/// read level 1, and whose cascade, from a seed just above the level boundary
/// toward a truth just below it, evaluates maps on level 0. `member` is the
/// member's photograph; the reference's is whole.
fn cascade_across_levels(
    member: impl FnOnce(&ImageU8Pyramid) -> TiledPhotograph,
) -> Result<ClusterRefineResult, PhotographReadError> {
    let params = ClusterRefineParams::default();
    let boundary = level_one_scale(&params);
    let (s_ref, s_true, s_seed) = (1.1 * boundary, 0.94 * boundary, 1.02 * boundary);
    let reference = make_image(128, 128, texture);
    let zoom = s_ref / s_true;
    let member_image = make_image(128, 128, move |x, y| {
        texture(64.0 + (x - 64.0) * zoom, 64.0 + (y - 64.0) * zoom)
    });
    let feats = [
        ImageFeatures::new(&[([64.0, 64.0], [[s_ref, 0.0], [0.0, s_ref]])]),
        ImageFeatures::new(&[([64.0, 64.0], [[s_seed, 0.0], [0.0, s_seed]])]),
    ];
    let sources = [photograph(&reference), member(&pyramid(&member_image))];
    refine_cluster_patches(
        &sources,
        &RegionPool::for_kernel_call(),
        &geometry(&feats),
        &[0, 2],
        &[0, 1],
        &[0, 0],
        &params,
        &Progress::none(),
    )
}

/// A read of a `LevelTile` that fails in the cascade, after the member gate,
/// the template and the cascade's first evaluations have read, is the
/// kernel's error rather than a worst score the simplex retreats from.
#[test]
fn a_tile_read_that_fails_in_the_cascade_fails_the_call() {
    // With the whole photograph the member is refined to a shape whose map
    // reads level 0, so the cascade's evaluations reach it.
    let boundary = level_one_scale(&ClusterRefineParams::default());
    let whole = cascade_across_levels(|p| {
        TiledPhotograph::cut(
            &ImageU8Pyramid::build(p.level(0), 6, Gamma::SRGB).unwrap(),
            crate::camera::PHOTOGRAPH_TILE_SIZE,
        )
    });
    let whole = whole.expect("photographs in memory read");
    assert_eq!(whole.reference_members[0], 0);
    assert_eq!(whole.member_status[1], MemberStatus::Kept);
    let s = whole.member_affine_shapes.index_axis(ndarray::Axis(0), 1);
    let (_, s_min) = singular_values(s[[0, 0]], s[[0, 1]], s[[1, 0]], s[[1, 1]]);
    assert!(s_min < boundary, "the refined shape {s:?} reads level 0");

    let lacking = cascade_across_levels(level_one_only);
    let error = lacking.err().expect("level 0 of the member cannot be read");
    assert!(
        matches!(error, PhotographReadError::NeedsTiles { .. }),
        "{error}"
    );
}

/// The refinement reports a `clusters` count to its `Progress` as clusters
/// finish, in order whichever worker finishes first, ending at the cluster
/// count: a sink that holds an earlier count longer than a later one still
/// records them in order. Eight clusters of two flat members each, which the
/// member gate turns away without registering, on four workers.
#[test]
fn the_counts_of_clusters_arrive_in_order_from_parallel_workers() {
    let img = make_image(64, 64, |_, _| 127.0);
    let a = [[2.5, 0.0], [0.0, 2.5]];
    let rows: Vec<([f64; 2], Mat2)> = (0..8).map(|i| ([12.0 + 5.0 * i as f64, 32.0], a)).collect();
    let feats = [ImageFeatures::new(&rows), ImageFeatures::new(&rows)];
    let pyramids = [photograph(&img), photograph(&img)];
    let starts: Vec<u32> = (0..=8).map(|c| 2 * c).collect();
    let member_images: Vec<u32> = (0..16).map(|k| k % 2).collect();
    let member_features: Vec<u32> = (0..16).map(|k| k / 2).collect();
    let counts = std::sync::Mutex::new(Vec::new());
    let sink = |event: crate::progress::Event<'_>| {
        if let crate::progress::Event::Count { done, total, unit } = event {
            assert_eq!((total, unit), (Some(8), "clusters"));
            std::thread::sleep(std::time::Duration::from_millis(5 * (8 - done)));
            counts.lock().unwrap().push(done);
        }
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    pool.install(|| {
        refine_cluster_patches(
            &pyramids,
            &RegionPool::for_kernel_call(),
            &geometry(&feats),
            &starts,
            &member_images,
            &member_features,
            &ClusterRefineParams::default(),
            &Progress::to(&sink),
        )
    })
    .expect("photographs in memory read");
    let counts = counts.into_inner().unwrap();
    assert!(
        counts.windows(2).all(|w| w[0] < w[1]),
        "counts out of order: {counts:?}"
    );
    assert_eq!(counts.last(), Some(&8));
}

#[test]
fn a_member_grid_under_three_samples_a_side_has_no_parts() {
    let pyr = pyramid(&make_image(128, 128, |x, y| {
        128.0 + 60.0 * (x * 0.7).sin() * (y * 0.5).cos()
    }));
    let a = [[2.5, 0.0], [0.0, 2.5]];
    let at = |resolution: u32| {
        let params = ClusterRefineParams {
            resolution,
            ..ClusterRefineParams::default()
        };
        member_zncc_self_similarity_parts(&pyr, [64.0, 64.0], a, &params)
    };
    assert!(at(3).is_some());
    assert_eq!(at(2), None);
}

#[test]
fn a_two_sample_grid_counts_every_cell_as_capped_and_keeps_the_whole_grid_gate() {
    let at = |max_capped_cells: u8| {
        let params = ClusterRefineParams {
            resolution: 2,
            max_capped_cells,
            ..Default::default()
        };
        run_defocused_member(&params).0
    };
    // The whole grid is read and passes; its nine cells have no reading, so
    // the default capped-cell gate refuses the member.
    let gated = at(DEFAULT_MAX_CAPPED_CELLS);
    assert_eq!(
        gated.member_status[1],
        MemberStatus::RejectedUnlocalizableCells
    );
    let radius = gated.refined_zncc_self_similarity_radius[1];
    assert!(radius.is_finite() && radius < 2.5, "{radius}");
    assert!(gated.refined_zncc_self_similarity_radius_grid[1]
        .iter()
        .flatten()
        .all(|r| r.is_nan()));
    // With the cell gate off, only the whole grid is judged, and it passes.
    let kept = at(9);
    assert_eq!(kept.member_status[1], MemberStatus::Kept);
    assert_eq!(
        kept.refined_zncc_self_similarity_radius[1].to_bits(),
        radius.to_bits()
    );
}
