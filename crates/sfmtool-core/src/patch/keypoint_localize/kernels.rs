// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! Per-shift and per-cell windowed-ZNCC correlation kernels for the translation
//! search, split out of the search orchestration ([`super::search`]).
//!
//! Two shapes of the same algebra, each with a scalar reference and a hand-rolled
//! AVX2 kernel (runtime-dispatched):
//!
//! - [`compute_channel_grids`] / [`accumulate_count`] score the **whole**
//!   `span × span` shift grid at once (a fused SAXPY across each grid row) — the
//!   [`SearchStrategy::Exhaustive`](super::SearchStrategy::Exhaustive) path.
//! - [`score_cell_one_channel`] / [`count_invalid_at_cell`] score **one** shift
//!   cell (a direct loop / `vgatherdps` over support pixels) — the fundamental
//!   primitive for the
//!   [`SearchStrategy::PlusDescent`](super::SearchStrategy::PlusDescent) walk.
//!
//! `I` is always the channel's **centered** planar plane
//! (`I = I_raw − cache_mean`, in `ContextTile::planes`'s `istride`-stride layout).

use crate::patch::normal_refine::{Support, FLAT_NORM_SQ_EPS};

/// Each support pixel's offset from the window's top-left in the cache plane,
/// `r_k · istride + c_k` (`r_k = pixel / resolution`, `c_k = pixel %
/// resolution`), into `out`. The whole-grid kernels read support pixel `k` of
/// grid row `gy` at `(gy + win_oy) · istride + win_ox + out[k]`, the same
/// integer as `(gy + win_oy + r_k) · istride + win_ox + c_k`, so computing the
/// offsets once per search instead of once per `(k, gy)` changes no address.
pub(super) fn support_offsets(
    support: &Support,
    resolution: usize,
    istride: usize,
    out: &mut Vec<usize>,
) {
    out.clear();
    out.extend(
        support
            .pixels
            .iter()
            .map(|&p| (p / resolution) * istride + p % resolution),
    );
}

/// **Compute and overwrite** one channel's per-shift correlation grids over the
/// `span × span` shift window: numerator `g_n[s] = Σ_k kern[k]·I[s+k]` and the
/// centered window moments `g_s1[s] = Σ_k w[k]·I[s+k]`,
/// `g_s2[s] = Σ_k w[k]·I[s+k]²`. `I` is the channel's **centered** planar plane
/// (`I = I_raw − cache_mean`, stored in the `istride`-row-stride
/// `ContextTile::planes`). `(win_oy, win_ox)` is the cache index of the search
/// grid's `(gy, gx) = (0, 0)` cell (the window's top-left, at the view's integer
/// base offset minus `margin`). On return, `g_n / g_s1 / g_s2` hold the per-shift
/// grids — they are overwritten, not accumulated; the caller does **not** need to
/// pre-zero them.
///
/// Runtime-dispatched to one of two hand-rolled AVX2 kernels where available;
/// the scalar form is the reference and the non-x86 / non-AVX2 fallback.
///
/// - `span ≤ 16`: `compute_channel_grids_avx2` holds one 16-lane grid row in
///   registers and accumulates with FMA, so it agrees with the scalar form to
///   within `f32` rounding (one rounding per term where the scalar form takes
///   two), not bit for bit.
/// - `span > 16`: `compute_channel_grids_avx2_wide` walks each grid row in
///   chunks of 16 cells and accumulates with a separate multiply and add in
///   the scalar form's order, so its grids are **bit-identical** to the scalar
///   form's, which is what searches this wide ran before the kernel existed.
///
/// `offsets` is [`support_offsets`] for this `support`, `resolution` and
/// `istride`; the AVX2 kernels address their loads through it.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_channel_grids(
    plane: &[f32],
    support: &Support,
    offsets: &[usize],
    kern: &[f32],
    w: &[f32],
    resolution: usize,
    istride: usize,
    span: usize,
    win_oy: usize,
    win_ox: usize,
    g_n: &mut [f32],
    g_s1: &mut [f32],
    g_s2: &mut [f32],
) {
    #[cfg(target_arch = "x86_64")]
    {
        // Spans up to 16 fit one pair of `__m256` lanes per gy row (the default
        // `span = 13` does); wider spans take the chunked kernel.
        if span <= 16 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: see `compute_channel_grids_avx2`'s SAFETY block — the runtime
            // feature check, `span ≤ 16`, and the cache's `istride` padding plus the
            // `win_o*`/`r_k`/`c_k` invariants ensure every 16-wide load stays in
            // bounds of `plane[..istride * cache_rows]`.
            unsafe {
                return compute_channel_grids_avx2(
                    plane, support, offsets, kern, w, resolution, istride, span, win_oy, win_ox,
                    g_n, g_s1, g_s2,
                );
            }
        }
        if span > 16 && is_x86_feature_detected!("avx2") {
            // SAFETY: see `compute_channel_grids_avx2_wide`'s SAFETY block — the
            // runtime feature check, and the cache's `istride` padding plus the
            // `win_o*`/`r_k`/`c_k` invariants, which put every chunk's first lane
            // inside the tile, ensure every 16- or 8-wide load stays in bounds of
            // `plane[..istride * cache_rows]`.
            unsafe {
                compute_channel_grids_avx2_wide(
                    plane, support, offsets, kern, w, resolution, istride, span, win_oy, win_ox,
                    g_n, g_s1, g_s2,
                );
            }
            return;
        }
    }
    compute_channel_grids_scalar(
        plane, support, kern, w, resolution, istride, span, win_oy, win_ox, g_n, g_s1, g_s2,
    );
}

/// Scalar reference for [`compute_channel_grids`]: the algebra the AVX2 kernels
/// must match (the wide one bit for bit), the non-x86 / non-AVX2 fallback, and
/// the equivalence tests' oracle.
/// Internally uses a k-outer in-memory accumulator over the `(N, S1, S2)` grids;
/// the function owns its outputs (zeroes them before accumulating) so the external
/// contract is "overwrite", matching the AVX2 path.
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_channel_grids_scalar(
    plane: &[f32],
    support: &Support,
    kern: &[f32],
    w: &[f32],
    resolution: usize,
    istride: usize,
    span: usize,
    win_oy: usize,
    win_ox: usize,
    g_n: &mut [f32],
    g_s1: &mut [f32],
    g_s2: &mut [f32],
) {
    let gsz = span * span;
    g_n[..gsz].fill(0.0);
    g_s1[..gsz].fill(0.0);
    g_s2[..gsz].fill(0.0);
    for (k, &p) in support.pixels.iter().enumerate() {
        let r_k = p / resolution;
        let c_k = p % resolution;
        let w_k = w[k];
        let kern_k = kern[k];
        for gy in 0..span {
            let src = &plane[(gy + win_oy + r_k) * istride + (win_ox + c_k)..][..span];
            let gbase = gy * span;
            let on = &mut g_n[gbase..][..span];
            let o1 = &mut g_s1[gbase..][..span];
            let o2 = &mut g_s2[gbase..][..span];
            for gx in 0..span {
                let v = src[gx];
                on[gx] += kern_k * v;
                o1[gx] += w_k * v;
                o2[gx] += w_k * v * v;
            }
        }
    }
}

/// Hand-rolled AVX2 implementation of [`compute_channel_grids`]. Per `gy` row,
/// holds the row's `span ≤ 16` cells of `(N, S1, S2)` in 6 YMM accumulators
/// (two `__m256` each) across the `k`-loop; the centered plane streams through
/// once. Inner loop: **2 loads, 2 mul, 6 FMA, 2 broadcasts** for 16 lanes — the
/// whole plane is in L1, so every load hits L1. Overwrites the output grids
/// (per [`compute_channel_grids`]); the lanes past `span` are spilled to a stack
/// scratch and discarded by the `copy_from_slice` that follows.
///
/// The `span → 16` lane padding wastes `(16 − span) / 16` of the FMA throughput
/// (~19% at `span = 13`), per the spec — acceptable for the gain of holding the
/// row's accumulators in registers. Combine (per-row, after the k-loop) is scalar
/// over `span` cells — small relative to the inner loop (AVX2 `rsqrt` is an open
/// question called out in the spec; skip for stage 1).
///
/// # Safety
///
/// The caller must uphold:
///
/// 1. **CPU features:** `is_x86_feature_detected!("avx2") &&
///    is_x86_feature_detected!("fma")` (the `#[target_feature]` enable is
///    sound only when the runtime has these).
/// 2. **Span fits in 16 lanes:** `span ≤ 16` (one pair of `__m256` per `gy`
///    row); larger spans take `compute_channel_grids_avx2_wide`.
/// 3. **Plane buffer covers every 16-wide load:** for every support pixel `k`
///    with `r_k = pixel/resolution`, `c_k = pixel%resolution`, and every
///    `gy ∈ [0, span)`,
///    `(gy + win_oy + r_k) * istride + (win_ox + c_k) + 16 ≤ plane.len()`.
///    This is what the cache's `istride = align_up(cacheW − 1 + 16, 8)`
///    padding plus the `win_o*`/`r_k`/`c_k` bounds in `search_shift` guarantee.
/// 4. **Output buffers cover the span × span grid:**
///    `g_n.len()`, `g_s1.len()`, `g_s2.len() ≥ span * span`.
/// 5. **`support.pixels` is laid out as `row * resolution + col`** so `r_k <
///    resolution` and `c_k < resolution` — both contribute to invariant 3.
/// 6. **`offsets` is [`support_offsets`] of the same `support`, `resolution`
///    and `istride`**, so `offsets[k] = r_k · istride + c_k` and each load at
///    `(gy + win_oy) · istride + win_ox + offsets[k]` is the address (3)
///    bounds.
///
/// `debug_assert!`s spot-check (2), (4), and the tight per-call worst case of
/// (3); release builds rely on the caller's contract.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn compute_channel_grids_avx2(
    plane: &[f32],
    support: &Support,
    offsets: &[usize],
    kern: &[f32],
    w: &[f32],
    resolution: usize,
    istride: usize,
    span: usize,
    win_oy: usize,
    win_ox: usize,
    g_n: &mut [f32],
    g_s1: &mut [f32],
    g_s2: &mut [f32],
) {
    use std::arch::x86_64::*;
    debug_assert!(span <= 16, "AVX2 kernel handles spans up to 16, got {span}");
    let gsz = span * span;
    debug_assert!(
        g_n.len() >= gsz && g_s1.len() >= gsz && g_s2.len() >= gsz,
        "output grids must cover span * span"
    );
    // Worst-case 16-wide load index: largest `r_k`, `c_k`, and `gy`. The support
    // is `row * resolution + col` with both `< resolution`, so `r_k, c_k ≤
    // resolution − 1`; `gy ≤ span − 1`. (Spot-check the bound at the per-call
    // worst case; the caller is responsible per the SAFETY contract.)
    if let Some(&p_max) = support.pixels.iter().max() {
        let r_max = p_max / resolution;
        let c_max = p_max % resolution;
        let worst_base = (span - 1 + win_oy + r_max) * istride + (win_ox + c_max);
        debug_assert!(
            worst_base + 16 <= plane.len(),
            "AVX2 load would read past the centered plane: \
             worst_base+16={} > plane.len()={} (span={span}, istride={istride}, \
             win_oy={win_oy}, win_ox={win_ox}, r_max={r_max}, c_max={c_max})",
            worst_base + 16,
            plane.len(),
        );
    }
    debug_assert_eq!(offsets.len(), support.pixels.len());
    let plane_ptr = plane.as_ptr();
    let offsets_ptr = offsets.as_ptr();
    let n = support.pixels.len();
    let kern_ptr = kern.as_ptr();
    let w_ptr = w.as_ptr();
    // Per-row temporaries that mirror the YMM accumulators when we store them.
    let mut tmp = [0.0f32; 16];
    for gy in 0..span {
        let row_base = (gy + win_oy) * istride + win_ox;
        let mut n_lo = _mm256_setzero_ps();
        let mut n_hi = _mm256_setzero_ps();
        let mut s1_lo = _mm256_setzero_ps();
        let mut s1_hi = _mm256_setzero_ps();
        let mut s2_lo = _mm256_setzero_ps();
        let mut s2_hi = _mm256_setzero_ps();
        for k in 0..n {
            let base = row_base + *offsets_ptr.add(k);
            let src_lo = _mm256_loadu_ps(plane_ptr.add(base));
            let src_hi = _mm256_loadu_ps(plane_ptr.add(base + 8));
            let kb = _mm256_set1_ps(*kern_ptr.add(k));
            let wb = _mm256_set1_ps(*w_ptr.add(k));
            n_lo = _mm256_fmadd_ps(kb, src_lo, n_lo);
            n_hi = _mm256_fmadd_ps(kb, src_hi, n_hi);
            s1_lo = _mm256_fmadd_ps(wb, src_lo, s1_lo);
            s1_hi = _mm256_fmadd_ps(wb, src_hi, s1_hi);
            let sq_lo = _mm256_mul_ps(src_lo, src_lo);
            let sq_hi = _mm256_mul_ps(src_hi, src_hi);
            s2_lo = _mm256_fmadd_ps(wb, sq_lo, s2_lo);
            s2_hi = _mm256_fmadd_ps(wb, sq_hi, s2_hi);
        }
        // Combine: spill the row's 16-lane accumulators and copy the first `span`
        // lanes into the channel-shared grid maps. The spilled buffer is `[lo|hi]`.
        let gbase = gy * span;
        let mut store_first = |acc_lo: __m256, acc_hi: __m256, dst: &mut [f32]| {
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc_lo);
            _mm256_storeu_ps(tmp.as_mut_ptr().add(8), acc_hi);
            dst[..span].copy_from_slice(&tmp[..span]);
        };
        store_first(n_lo, n_hi, &mut g_n[gbase..][..span]);
        store_first(s1_lo, s1_hi, &mut g_s1[gbase..][..span]);
        store_first(s2_lo, s2_hi, &mut g_s2[gbase..][..span]);
    }
}

/// Hand-rolled AVX2 implementation of [`compute_channel_grids`] for spans over
/// 16. Each `gy` row is cut into chunks of 16 cells, the last one loaded 8 or
/// 16 lanes wide as its remainder needs; a chunk holds its cells of
/// `(N, S1, S2)` in YMM accumulators across the whole `k`-loop, as
/// `compute_channel_grids_avx2` does for its single chunk, so the grids are
/// written once per chunk rather than read and written once per support pixel
/// as the scalar form does.
///
/// **Bit-identical to [`compute_channel_grids_scalar`].** Every lane computes
/// the scalar form's sequence for its cell: starting from `+0.0`, for each `k`
/// in order, `N += kern[k] · v`, `t = w[k] · v`, `S1 += t`, `S2 += t · v`,
/// each product and sum rounded once as `f32`, with no FMA. The scalar loop's
/// `w_k * v * v` is `(w_k · v) · v` by left associativity, the same `t · v`.
/// The lanes past `span` in a last chunk are computed from whatever the load
/// read and are not stored.
///
/// # Safety
///
/// The caller must uphold:
///
/// 1. **CPU feature:** `is_x86_feature_detected!("avx2")` (the
///    `#[target_feature]` enable is sound only when the runtime has it).
/// 2. **The search window lies inside the tile:** for every support pixel `k`
///    with `r_k = pixel/resolution`, `c_k = pixel%resolution`, and every
///    `gy, gx ∈ [0, span)`, the cell read, row `gy + win_oy + r_k` and column
///    `gx + win_ox + c_k`, is a tile pixel: row `< cache_rows` and column
///    `< res`. The scalar form's slices bounds-check the same reads, and the
///    tile sizing in `search_shift` guarantees it.
/// 3. **Plane buffer covers every chunk load:** `plane.len() ≥ istride ·
///    cache_rows` and `istride ≥ res − 1 + 16`, the cache's
///    `istride = align_up(res − 1 + 16, 8)` padding. A chunk starts at a grid
///    column `gx0 < span`, so by (2) its first lane reads a tile column
///    `≤ res − 1`, and its last lane, at most 15 further on, a column
///    `≤ res + 14 < istride`: inside the same padded row, which on the tile's
///    last row ends at `istride · cache_rows`. The padding that admits the
///    `span ≤ 16` kernel's one 16-wide load from any tile column therefore
///    admits every chunk of any span, with no masked load and no wider pad.
/// 4. **Output buffers cover the span × span grid:**
///    `g_n.len()`, `g_s1.len()`, `g_s2.len() ≥ span * span`.
/// 5. **`offsets` is [`support_offsets`] of the same `support`, `resolution`
///    and `istride`**, and `kern.len()`, `w.len() ≥ support.pixels.len()`.
///
/// `debug_assert!`s check (3) at the per-call worst case, (4) and (5); release
/// builds rely on the caller's contract.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn compute_channel_grids_avx2_wide(
    plane: &[f32],
    support: &Support,
    offsets: &[usize],
    kern: &[f32],
    w: &[f32],
    resolution: usize,
    istride: usize,
    span: usize,
    win_oy: usize,
    win_ox: usize,
    g_n: &mut [f32],
    g_s1: &mut [f32],
    g_s2: &mut [f32],
) {
    use std::arch::x86_64::*;
    let gsz = span * span;
    debug_assert!(
        g_n.len() >= gsz && g_s1.len() >= gsz && g_s2.len() >= gsz,
        "output grids must cover span * span"
    );
    let n = support.pixels.len();
    debug_assert_eq!(offsets.len(), n);
    debug_assert!(kern.len() >= n && w.len() >= n);
    // The furthest lane any chunk loads: the last grid row, the largest `r_k`
    // and `c_k`, and the last chunk read to its full width.
    if let (Some(r_max), Some(c_max)) = (
        support.pixels.iter().map(|&p| p / resolution).max(),
        support.pixels.iter().map(|&p| p % resolution).max(),
    ) {
        let last_gx0 = (span - 1) / 16 * 16;
        let last_width = if span - last_gx0 > 8 { 16 } else { 8 };
        let end = (span - 1 + win_oy + r_max) * istride + win_ox + c_max + last_gx0 + last_width;
        debug_assert!(
            end <= plane.len(),
            "AVX2 load would read past the centered plane: end={end} > plane.len()={} \
             (span={span}, istride={istride}, win_oy={win_oy}, win_ox={win_ox}, \
             r_max={r_max}, c_max={c_max})",
            plane.len(),
        );
    }
    let plane_ptr = plane.as_ptr();
    let offsets_ptr = offsets.as_ptr();
    let kern_ptr = kern.as_ptr();
    let w_ptr = w.as_ptr();
    let mut tmp = [0.0f32; 16];
    for gy in 0..span {
        let row_base = (gy + win_oy) * istride + win_ox;
        let gbase = gy * span;
        let mut gx0 = 0;
        while gx0 < span {
            let lanes = (span - gx0).min(16);
            let chunk_base = row_base + gx0;
            let at = gbase + gx0;
            if lanes > 8 {
                let mut n_lo = _mm256_setzero_ps();
                let mut n_hi = _mm256_setzero_ps();
                let mut s1_lo = _mm256_setzero_ps();
                let mut s1_hi = _mm256_setzero_ps();
                let mut s2_lo = _mm256_setzero_ps();
                let mut s2_hi = _mm256_setzero_ps();
                for k in 0..n {
                    let base = chunk_base + *offsets_ptr.add(k);
                    let v_lo = _mm256_loadu_ps(plane_ptr.add(base));
                    let v_hi = _mm256_loadu_ps(plane_ptr.add(base + 8));
                    let kb = _mm256_set1_ps(*kern_ptr.add(k));
                    let wb = _mm256_set1_ps(*w_ptr.add(k));
                    n_lo = _mm256_add_ps(n_lo, _mm256_mul_ps(kb, v_lo));
                    n_hi = _mm256_add_ps(n_hi, _mm256_mul_ps(kb, v_hi));
                    let t_lo = _mm256_mul_ps(wb, v_lo);
                    let t_hi = _mm256_mul_ps(wb, v_hi);
                    s1_lo = _mm256_add_ps(s1_lo, t_lo);
                    s1_hi = _mm256_add_ps(s1_hi, t_hi);
                    s2_lo = _mm256_add_ps(s2_lo, _mm256_mul_ps(t_lo, v_lo));
                    s2_hi = _mm256_add_ps(s2_hi, _mm256_mul_ps(t_hi, v_hi));
                }
                let mut store = |lo: __m256, hi: __m256, dst: &mut [f32]| {
                    _mm256_storeu_ps(tmp.as_mut_ptr(), lo);
                    _mm256_storeu_ps(tmp.as_mut_ptr().add(8), hi);
                    dst[at..][..lanes].copy_from_slice(&tmp[..lanes]);
                };
                store(n_lo, n_hi, g_n);
                store(s1_lo, s1_hi, g_s1);
                store(s2_lo, s2_hi, g_s2);
            } else {
                let mut n_acc = _mm256_setzero_ps();
                let mut s1 = _mm256_setzero_ps();
                let mut s2 = _mm256_setzero_ps();
                for k in 0..n {
                    let v = _mm256_loadu_ps(plane_ptr.add(chunk_base + *offsets_ptr.add(k)));
                    let kb = _mm256_set1_ps(*kern_ptr.add(k));
                    let wb = _mm256_set1_ps(*w_ptr.add(k));
                    n_acc = _mm256_add_ps(n_acc, _mm256_mul_ps(kb, v));
                    let t = _mm256_mul_ps(wb, v);
                    s1 = _mm256_add_ps(s1, t);
                    s2 = _mm256_add_ps(s2, _mm256_mul_ps(t, v));
                }
                let mut store = |acc: __m256, dst: &mut [f32]| {
                    _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
                    dst[at..][..lanes].copy_from_slice(&tmp[..lanes]);
                };
                store(n_acc, g_n);
                store(s1, g_s1);
                store(s2, g_s2);
            }
            gx0 += 16;
        }
    }
}

/// Accumulate the per-shift count of out-of-frame support pixels (`invalid` is
/// `1.0` where the tile pixel is invalid, else `0.0`). A shift is scorable iff its
/// count is `0` (every support pixel in frame), the grid analogue of
/// [`extract_core`](super::extract_core) returning `false` for any invalid support
/// pixel. The invalidity plane lives in the same `istride` row layout as the
/// centered planes; `offsets` is [`support_offsets`] for it.
pub(super) fn accumulate_count(
    invalid: &[f32],
    offsets: &[usize],
    istride: usize,
    span: usize,
    win_oy: usize,
    win_ox: usize,
    g: &mut [f32],
) {
    for &offset in offsets {
        for gy in 0..span {
            let src = &invalid[(gy + win_oy) * istride + win_ox + offset..][..span];
            let gr = &mut g[gy * span..][..span];
            for gx in 0..span {
                gr[gx] += src[gx];
            }
        }
    }
}

/// Per-cell counterpart to [`compute_channel_grids`]: score one (and only one)
/// shift `(win_y, win_x)` in the cache plane, returning the three correlation
/// sums needed to assemble the windowed ZNCC at that single cell:
///
///   `n  = Σ_k kern[k] · I[(win_y + r_k, win_x + c_k)]`
///   `s1 = Σ_k w[k]    · I[(win_y + r_k, win_x + c_k)]`
///   `s2 = Σ_k w[k]    · I[(win_y + r_k, win_x + c_k)]²`
///
/// Algebraically a single shift's slice of the grid form, but evaluated by a
/// direct loop over support pixels (no SAXPY across the grid row) — the
/// fundamental primitive for the "+"-descent search strategy, where each call
/// scores one cell and the descent visits ≲ 10 cells per search instead of
/// 169 = `(2·6+1)²`. Mirrors [`compute_channel_grids_scalar`]'s algebra
/// pixel-for-pixel; the AVX2 form below uses `vgatherdps`.
///
/// Runtime-dispatched to the AVX2 kernel where available; otherwise scalar.
#[allow(clippy::too_many_arguments)]
pub(super) fn score_cell_one_channel(
    plane: &[f32],
    support: &Support,
    kern: &[f32],
    w: &[f32],
    resolution: usize,
    istride: usize,
    win_y: usize,
    win_x: usize,
) -> (f32, f32, f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: the runtime feature check is the `#[target_feature]`
            // pre-condition; the per-pixel cache index is the same expression
            // `compute_channel_grids_avx2` validates, so its in-bounds-load
            // contract carries over for the gather lanes here.
            unsafe {
                return score_cell_one_channel_avx2(
                    plane, support, kern, w, resolution, istride, win_y, win_x,
                );
            }
        }
    }
    score_cell_one_channel_scalar(plane, support, kern, w, resolution, istride, win_y, win_x)
}

/// Scalar reference for [`score_cell_one_channel`]: the algebra the AVX2 kernel
/// must match, and the non-x86 / non-AVX2 fallback.
#[allow(clippy::too_many_arguments)]
pub(super) fn score_cell_one_channel_scalar(
    plane: &[f32],
    support: &Support,
    kern: &[f32],
    w: &[f32],
    resolution: usize,
    istride: usize,
    win_y: usize,
    win_x: usize,
) -> (f32, f32, f32) {
    let mut n = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    for (k, &p) in support.pixels.iter().enumerate() {
        let r_k = p / resolution;
        let c_k = p % resolution;
        let v = plane[(win_y + r_k) * istride + (win_x + c_k)];
        n += kern[k] * v;
        s1 += w[k] * v;
        s2 += w[k] * v * v;
    }
    (n, s1, s2)
}

/// Hand-rolled AVX2 implementation of [`score_cell_one_channel`]: 8 support
/// pixels per iteration via `_mm256_i32gather_ps` against a freshly-built
/// per-batch index vector, three FMAs per iteration into 8-lane accumulators
/// (`n`, `s1`, `s2`), with a horizontal reduce at the end and a scalar tail for
/// the support's remainder.
///
/// The gather is the path's bottleneck (Intel `vgatherdps` is roughly
/// 10-12 cycles per lane on this generation, so 8 lanes ≈ 80 cycles); even so,
/// the per-call total stays well under the SAXPY's per-cell amortized cost
/// because we only visit a handful of cells per descent. The lane-fill of the
/// index vector is done from a stack buffer, so the gather sees a fresh
/// 8-element index array each iteration.
///
/// # Safety
///
/// 1. **CPU features:** `is_x86_feature_detected!("avx2") &&
///    is_x86_feature_detected!("fma")`.
/// 2. **Plane covers every gathered index:** for each support pixel `k` with
///    `r_k = pixel/resolution`, `c_k = pixel%resolution`, the byte offset
///    `(win_y + r_k) * istride + (win_x + c_k)` must lie within
///    `plane[..]` — exactly the contract `compute_channel_grids_avx2` already
///    relies on for one shift cell, and the tile sizing (every shift of the
///    `±margin` window around the base lies inside the tile) guards it.
/// 3. **Kern / weight slices cover the support:** `kern.len() >=
///    support.pixels.len()`, `w.len() >= support.pixels.len()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn score_cell_one_channel_avx2(
    plane: &[f32],
    support: &Support,
    kern: &[f32],
    w: &[f32],
    resolution: usize,
    istride: usize,
    win_y: usize,
    win_x: usize,
) -> (f32, f32, f32) {
    use std::arch::x86_64::*;
    let n = support.pixels.len();
    let pixels = support.pixels.as_ptr();
    let kern_ptr = kern.as_ptr();
    let w_ptr = w.as_ptr();
    let plane_ptr = plane.as_ptr();

    let mut acc_n = _mm256_setzero_ps();
    let mut acc_s1 = _mm256_setzero_ps();
    let mut acc_s2 = _mm256_setzero_ps();

    let chunks = n / 8;
    let mut idx_buf = [0_i32; 8];
    for chunk in 0..chunks {
        let k0 = chunk * 8;
        // Build the 8 cache indices for this batch (per-pixel `(win_y + r_k) *
        // istride + (win_x + c_k)`; the `* 4` byte-scaling lives in the gather's
        // scale argument). `usize` → `i32` is sound here because the cache size
        // is bounded by `cache_res² < i32::MAX` for any realistic patch.
        for (lane, slot) in idx_buf.iter_mut().enumerate() {
            let p = *pixels.add(k0 + lane);
            let r_k = p / resolution;
            let c_k = p % resolution;
            *slot = ((win_y + r_k) * istride + (win_x + c_k)) as i32;
        }
        let indices = _mm256_loadu_si256(idx_buf.as_ptr().cast::<__m256i>());
        // `vgatherdps` with scale = 4 (f32 stride).
        let v8 = _mm256_i32gather_ps::<4>(plane_ptr, indices);
        let kern8 = _mm256_loadu_ps(kern_ptr.add(k0));
        let w8 = _mm256_loadu_ps(w_ptr.add(k0));
        acc_n = _mm256_fmadd_ps(kern8, v8, acc_n);
        acc_s1 = _mm256_fmadd_ps(w8, v8, acc_s1);
        let v_sq = _mm256_mul_ps(v8, v8);
        acc_s2 = _mm256_fmadd_ps(w8, v_sq, acc_s2);
    }

    // Horizontal-reduce the three accumulators into scalar sums.
    let mut tmp = [0.0_f32; 8];
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc_n);
    let mut n_acc = tmp.iter().sum::<f32>();
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc_s1);
    let mut s1_acc = tmp.iter().sum::<f32>();
    _mm256_storeu_ps(tmp.as_mut_ptr(), acc_s2);
    let mut s2_acc = tmp.iter().sum::<f32>();

    // Scalar tail for the trailing support pixels (`n % 8`).
    for k in (chunks * 8)..n {
        let p = *pixels.add(k);
        let r_k = p / resolution;
        let c_k = p % resolution;
        let v = *plane_ptr.add((win_y + r_k) * istride + (win_x + c_k));
        n_acc += *kern_ptr.add(k) * v;
        s1_acc += *w_ptr.add(k) * v;
        s2_acc += *w_ptr.add(k) * v * v;
    }
    (n_acc, s1_acc, s2_acc)
}

/// Per-cell counterpart to [`accumulate_count`]: count out-of-frame support
/// pixels at one shift `(win_y, win_x)`. A shift is scorable iff this returns
/// `0` (every support pixel in frame).
pub(super) fn count_invalid_at_cell(
    invalid: &[f32],
    support: &Support,
    resolution: usize,
    istride: usize,
    win_y: usize,
    win_x: usize,
) -> f32 {
    let mut acc = 0.0_f32;
    for &p in &support.pixels {
        let r_k = p / resolution;
        let c_k = p % resolution;
        acc += invalid[(win_y + r_k) * istride + (win_x + c_k)];
    }
    acc
}

/// The windowed ZNCC of one shift whose window is partly out of frame, read
/// over the support pixels in frame only, and the score the search ranks it
/// by ([`score_cell_masked`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct MaskedScore {
    /// The windowed ZNCC over the support pixels in frame, the template and
    /// the window each z-normalized again over them, averaged over the kept
    /// channels.
    pub(super) plain: f64,
    /// The full-window ZNCC that carries the same evidence:
    /// `tanh(atanh(plain) · √ρ)`, `ρ` the in-frame pixels' effective sample
    /// size over the whole window's, at most `1`. What the search compares
    /// with the scores of shifts wholly in frame.
    pub(super) ranked: f64,
}

/// The effective sample size `(Σ w)² / Σ w²` of a set of window weights: the
/// number of equally weighted samples whose mean is as noisy as the weighted
/// mean of these.
pub(super) fn effective_sample_size(weights: impl Iterator<Item = f64>) -> f64 {
    let (sum, sum_sq) = weights.fold((0.0, 0.0), |(s, q), w| (s + w, q + w * w));
    if sum_sq > 0.0 {
        sum * sum / sum_sq
    } else {
        0.0
    }
}

/// Score the shift `(win_y, win_x)` over the support pixels in frame there,
/// for a window that is partly out of frame: `None` where those pixels hold
/// less than [`MIN_WINDOW_COVERAGE`](super::MIN_WINDOW_COVERAGE) of the
/// window's weight.
///
/// The template `tmpl` (`[kc · n + k]`, `√w` folded in, z-normalized over the
/// whole support) is centred and scaled again over the in-frame pixels `V`,
/// as is the window, so the score is the windowed ZNCC of the two over `V`:
/// with `kern = √w · t`, per kept channel
/// `(Σ_V kern·I − (Σ_V kern / W_V) · Σ_V w·I) /
/// √((Σ_V t² − (Σ_V kern)² / W_V) · (Σ_V w·I² − (Σ_V w·I)² / W_V))`,
/// `W_V = Σ_V w`. A channel flat on either side over `V` contributes `0`, as
/// it does to a shift wholly in frame. The sums are taken in `f64` straight
/// from the centred planes, so the cache's centring needs no correction.
///
/// `kept_channels[kc]` is the tile channel kept channel `kc` reads, and
/// `full_ess` is [`effective_sample_size`] of the whole support's weights.
/// `in_frame` is scratch for the in-frame pixels' positions and plane
/// offsets.
#[allow(clippy::too_many_arguments)]
pub(super) fn score_cell_masked(
    planes: &[Vec<f32>],
    invalid: &[f32],
    support: &Support,
    tmpl: &[f32],
    kept_channels: &[usize],
    resolution: usize,
    istride: usize,
    win_y: usize,
    win_x: usize,
    full_ess: f64,
    in_frame: &mut Vec<(usize, usize)>,
) -> Option<MaskedScore> {
    let n = support.pixels.len();
    in_frame.clear();
    let mut w_in = 0.0f64;
    let mut w_sq_in = 0.0f64;
    for (k, &p) in support.pixels.iter().enumerate() {
        let at = (win_y + p / resolution) * istride + win_x + p % resolution;
        if invalid[at] == 0.0 {
            let w = support.weights[k];
            w_in += w;
            w_sq_in += w * w;
            in_frame.push((k, at));
        }
    }
    if !(w_in >= super::MIN_WINDOW_COVERAGE * support.total_weight) || w_sq_in <= 0.0 {
        return None;
    }
    let mut sum = 0.0f64;
    for (kc, &c) in kept_channels.iter().enumerate() {
        let t = &tmpl[kc * n..][..n];
        let plane = &planes[c];
        let (mut k1, mut k2, mut cross, mut s1, mut s2) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
        for &(k, at) in in_frame.iter() {
            let tk = f64::from(t[k]);
            let kern = f64::from(support.sqrt_weights[k]) * tk;
            let w = support.weights[k];
            let v = f64::from(plane[at]);
            k1 += kern;
            k2 += tk * tk;
            cross += kern * v;
            s1 += w * v;
            s2 += w * v * v;
        }
        let tmpl_norm_sq = k2 - k1 * k1 / w_in;
        let norm_sq = s2 - s1 * s1 / w_in;
        if tmpl_norm_sq >= FLAT_NORM_SQ_EPS && norm_sq >= FLAT_NORM_SQ_EPS {
            sum += (cross - k1 / w_in * s1) / (tmpl_norm_sq * norm_sq).sqrt();
        }
    }
    let plain = sum / kept_channels.len() as f64;
    let rho = ((w_in * w_in / w_sq_in) / full_ess).min(1.0);
    let bound = 1.0 - 1e-12;
    let ranked = (plain.clamp(-bound, bound).atanh() * rho.sqrt()).tanh();
    Some(MaskedScore { plain, ranked })
}
