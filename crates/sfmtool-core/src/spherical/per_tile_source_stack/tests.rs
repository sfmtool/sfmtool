// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::f64::consts::PI;

use nalgebra::Vector3;

use super::*;
use crate::camera::image::ImageU8;
use crate::camera::remap::remap_bilinear;
use crate::camera::WarpMap;
use crate::camera::{CameraIntrinsics, CameraModel};
use crate::geometry::RotQuaternion;
use crate::spherical::photometric_ransac::{refine_photometric_ransac, RansacPhotometricParams};
use crate::spherical::sphere_points::RelaxConfig;
use crate::spherical::tile_rig::{SphericalTileRig, SphericalTileRigParams};

// ── Helpers ─────────────────────────────────────────────────────────────

/// A list of `(camera, source-from-world rotation, image)` build inputs.
type SourceList = Vec<(CameraIntrinsics, RotQuaternion, ImageU8)>;

fn make_pow2_rig(n: usize, w_equiv: u32, target_patch: u32) -> SphericalTileRig {
    let mut rig = SphericalTileRig::new(&SphericalTileRigParams {
        centre: [0.0, 0.0, 0.0],
        n,
        arc_per_pixel: 2.0 * PI / w_equiv as f64,
        overlap_factor: 1.15,
        atlas_cols: None,
        relax: Some(RelaxConfig {
            seed: Some(99),
            ..Default::default()
        }),
    })
    .unwrap();
    rig.set_patch_size(target_patch);
    rig
}

fn pinhole_camera(w: u32, h: u32, fov_deg: f64) -> CameraIntrinsics {
    let half_fov = (fov_deg * 0.5).to_radians();
    let f = (w as f64 / 2.0) / half_fov.tan();
    CameraIntrinsics {
        model: CameraModel::Pinhole {
            focal_length_x: f,
            focal_length_y: f,
            principal_point_x: w as f64 / 2.0,
            principal_point_y: h as f64 / 2.0,
        },
        width: w,
        height: h,
        rolling_shutter: None,
    }
}

/// Render a synthetic source image whose pixel is filled by a smooth
/// direction-only pattern, so we can compare warped patches against an
/// independent ground truth.
fn render_synthetic(intrinsics: &CameraIntrinsics, r_src_from_world: &RotQuaternion) -> ImageU8 {
    let w = intrinsics.width;
    let h = intrinsics.height;
    let mut data = vec![0u8; (w * h * 3) as usize];
    let r_inv = r_src_from_world.inverse().to_rotation_matrix();
    for row in 0..h {
        for col in 0..w {
            let ray = intrinsics
                .pixel_to_ray(col as f64 + 0.5, row as f64 + 0.5)
                .unwrap();
            let world = r_inv * Vector3::new(ray[0], ray[1], ray[2]);
            // Per-channel pattern in [0, 255].
            let r = (0.5 + 0.4 * world.x).clamp(0.0, 1.0);
            let g = (0.5 + 0.4 * world.y).clamp(0.0, 1.0);
            let bl = (0.5 + 0.4 * world.z).clamp(0.0, 1.0);
            let base = ((row * w + col) * 3) as usize;
            data[base] = (r * 255.0).round() as u8;
            data[base + 1] = (g * 255.0).round() as u8;
            data[base + 2] = (bl * 255.0).round() as u8;
        }
    }
    ImageU8::new(w, h, 3, data).unwrap()
}

// ── Validation ──────────────────────────────────────────────────────────

#[test]
fn build_fails_on_non_power_of_two_patch_size() {
    let rig = SphericalTileRig::new(&SphericalTileRigParams {
        n: 80,
        arc_per_pixel: 2.0 * PI / 256.0,
        relax: Some(RelaxConfig {
            seed: Some(7),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    // Constructor's natural patch_size is ~21 (not a power of two).
    assert!(!rig.patch_size().is_power_of_two());
    let raw = rig.patch_size();
    let err = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &[],
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap_err();
    assert_eq!(err, BuildError::PatchSizeNotPowerOfTwo(raw));
}

#[test]
fn build_succeeds_after_set_patch_size() {
    let mut rig = SphericalTileRig::new(&SphericalTileRigParams {
        n: 80,
        arc_per_pixel: 2.0 * PI / 256.0,
        relax: Some(RelaxConfig {
            seed: Some(7),
            ..Default::default()
        }),
        ..Default::default()
    })
    .unwrap();
    rig.set_patch_size(rig.patch_size().next_power_of_two());
    let stack = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &[],
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(stack.n_tiles(), 80);
    assert_eq!(stack.base_patch_size(), rig.patch_size());
    assert_eq!(
        stack.pyramid_levels(),
        rig.patch_size().trailing_zeros() + 1
    );
    assert_eq!(stack.total_contrib_rows(), 0);
    for t in 0..stack.n_tiles() {
        assert_eq!(stack.n_contributors(t), 0);
        assert!(stack.src_indices_for_tile(t).is_empty());
        for li in 0..stack.pyramid_levels() as usize {
            assert!(stack.patches_for_tile(t, li).is_empty());
            assert!(stack.valid_for_tile(t, li).is_empty());
        }
    }
    // Whole-level buffers are sized to total_contrib_rows = 0, so they
    // are empty too.
    for li in 0..stack.pyramid_levels() as usize {
        assert!(stack.level_patches(li).is_empty());
        assert!(stack.level_valid(li).is_empty());
    }
}

#[test]
fn build_rejects_mixed_channels() {
    let rig = make_pow2_rig(20, 256, 32);
    let cam = pinhole_camera(64, 64, 60.0);
    let img_rgb = ImageU8::from_channels(64, 64, 3).unwrap();
    let img_gray = ImageU8::from_channels(64, 64, 1).unwrap();
    let sources = vec![
        (cam.clone(), RotQuaternion::identity(), img_rgb),
        (cam.clone(), RotQuaternion::identity(), img_gray),
    ];
    let err = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap_err();
    assert_eq!(
        err,
        BuildError::MixedSourceChannels {
            first: 3,
            offending: 1,
        }
    );
}

// ── Pyramid sizing ──────────────────────────────────────────────────────

#[test]
fn pyramid_level_count_and_sizes() {
    for &b in &[8u32, 16, 32, 64, 128] {
        let rig = make_pow2_rig(20, 256, b);
        let stack = PerSphericalTileSourceStack::<u8>::build_rotation_only(
            &rig,
            &[],
            &BuildParams::default(),
            &Progress::none(),
        )
        .unwrap();
        assert_eq!(stack.base_patch_size(), b);
        assert_eq!(stack.pyramid_levels(), b.trailing_zeros() + 1);
        for li in 0..stack.pyramid_levels() as usize {
            assert_eq!(stack.level(li).size, b >> li as u32);
        }
        assert_eq!(stack.level(stack.pyramid_levels() as usize - 1).size, 1);
    }
}

#[test]
fn level_buffer_sizing_matches_csr_layout() {
    let rig = make_pow2_rig(40, 256, 16);
    let cam = pinhole_camera(128, 128, 60.0);
    let r1 = RotQuaternion::identity();
    let r2 = RotQuaternion::from_axis_angle(Vector3::new(0.0, 1.0, 0.0), PI / 4.0).unwrap();
    let img1 = render_synthetic(&cam, &r1);
    let img2 = render_synthetic(&cam, &r2);
    let sources = vec![
        (cam.clone(), r1.clone(), img1),
        (cam.clone(), r2.clone(), img2),
    ];

    let stack = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    let total_rows = stack.total_contrib_rows();
    let c = stack.channels() as usize;
    for li in 0..stack.pyramid_levels() as usize {
        let level = stack.level(li);
        let s = level.size as usize;
        assert_eq!(level.patches.len(), total_rows * s * s * c);
        assert_eq!(level.valid.len(), total_rows * s * s);
    }
    // Per-tile slices add up to the whole level.
    for li in 0..stack.pyramid_levels() as usize {
        let s = stack.level(li).size as usize;
        let mut sum_patches = 0usize;
        let mut sum_valid = 0usize;
        for t in 0..stack.n_tiles() {
            let k = stack.n_contributors(t);
            assert_eq!(stack.patches_for_tile(t, li).len(), k * s * s * c);
            assert_eq!(stack.valid_for_tile(t, li).len(), k * s * s);
            sum_patches += stack.patches_for_tile(t, li).len();
            sum_valid += stack.valid_for_tile(t, li).len();
        }
        assert_eq!(sum_patches, stack.level_patches(li).len());
        assert_eq!(sum_valid, stack.level_valid(li).len());
    }
}

// ── CSR invariants ──────────────────────────────────────────────────────

#[test]
fn tile_offsets_are_well_formed() {
    let rig = make_pow2_rig(40, 256, 16);
    let cam = pinhole_camera(128, 128, 60.0);
    let n_sources = 4usize;
    let sources: Vec<_> = (0..n_sources)
        .map(|i| {
            let q = RotQuaternion::from_axis_angle(
                Vector3::new(0.0, 1.0, 0.0),
                (i as f64) * (PI / n_sources as f64),
            )
            .unwrap();
            let img = render_synthetic(&cam, &q);
            (cam.clone(), q, img)
        })
        .collect();
    let stack = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    let offsets = stack.tile_offsets();
    assert_eq!(offsets.len(), stack.n_tiles() + 1);
    assert_eq!(offsets[0], 0);
    assert_eq!(
        offsets[stack.n_tiles()] as usize,
        stack.total_contrib_rows()
    );
    for t in 0..stack.n_tiles() {
        assert!(offsets[t] <= offsets[t + 1], "offsets not monotone at {t}");
        let span = (offsets[t + 1] - offsets[t]) as usize;
        assert_eq!(span, stack.n_contributors(t));
    }
}

#[test]
fn tile_id_and_src_id_consistent_with_offsets() {
    let rig = make_pow2_rig(40, 256, 16);
    let cam = pinhole_camera(128, 128, 60.0);
    let n_sources = 5usize;
    let sources: Vec<_> = (0..n_sources)
        .map(|i| {
            let q = RotQuaternion::from_axis_angle(
                Vector3::new(0.0, 1.0, 0.0),
                (i as f64) * (2.0 * PI / n_sources as f64),
            )
            .unwrap();
            let img = render_synthetic(&cam, &q);
            (cam.clone(), q, img)
        })
        .collect();
    let stack = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    let total = stack.total_contrib_rows();
    assert_eq!(stack.tile_id().len(), total);
    assert_eq!(stack.src_id().len(), total);
    let offsets = stack.tile_offsets();
    for t in 0..stack.n_tiles() {
        let start = offsets[t] as usize;
        let end = offsets[t + 1] as usize;
        // tile_id[r] == t for every r in this tile's range.
        for r in start..end {
            assert_eq!(stack.tile_id()[r], t as u32);
        }
        // src_id slice for tile t is strictly ascending and equals
        // src_indices_for_tile(t).
        let slice = &stack.src_id()[start..end];
        assert_eq!(slice, stack.src_indices_for_tile(t));
        for window in slice.windows(2) {
            assert!(window[0] < window[1]);
        }
        // Every src_id in this tile is a valid source index.
        for &i in slice {
            assert!((i as usize) < n_sources);
        }
    }
}

#[test]
fn valid_mask_is_strictly_zero_or_one() {
    let rig = make_pow2_rig(40, 256, 16);
    let cam = pinhole_camera(128, 128, 60.0);
    let sources: Vec<_> = (0..3)
        .map(|i| {
            let q = RotQuaternion::from_axis_angle(
                Vector3::new(0.0, 1.0, 0.0),
                (i as f64) * (PI / 6.0),
            )
            .unwrap();
            let img = render_synthetic(&cam, &q);
            (cam.clone(), q, img)
        })
        .collect();
    let stack = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    for li in 0..stack.pyramid_levels() as usize {
        for &b in stack.level_valid(li) {
            assert!(b == 0 || b == 1, "valid byte must be 0 or 1, got {b}");
        }
    }
}

// ── Visibility cull ─────────────────────────────────────────────────────

#[test]
fn empty_cull_for_distant_source() {
    // A source looking +Z and a tile looking -Z: the centre direction never
    // projects in front of the source camera. Verify the cull drops it.
    let rig = make_pow2_rig(80, 256, 16);
    let cam = pinhole_camera(64, 64, 60.0);
    // Rotate src by 180° around Y so its +Z optical axis points -Z in world.
    let r_src_from_world = RotQuaternion::from_axis_angle(Vector3::new(0.0, 1.0, 0.0), PI).unwrap();
    let img = render_synthetic(&cam, &r_src_from_world);
    let sources = vec![(cam, r_src_from_world, img)];

    let stack = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();

    // For each tile, recompute centre-direction projection by hand to verify
    // the cull matches the spec's definition exactly.
    let (src_intrinsics, r_sw_q, _) = &sources[0];
    let r_sw = r_sw_q.to_rotation_matrix();
    let sw = src_intrinsics.width as f64;
    let sh = src_intrinsics.height as f64;
    let mut total_kept = 0;
    for t in 0..stack.n_tiles() {
        let d = rig.direction(t);
        let d_src = r_sw * Vector3::new(d[0], d[1], d[2]);
        let in_view = match src_intrinsics.ray_to_pixel([d_src.x, d_src.y, d_src.z]) {
            Some((sx, sy)) => sx >= 0.0 && sy >= 0.0 && sx < sw && sy < sh,
            None => false,
        };
        let listed = stack.src_indices_for_tile(t).contains(&0);
        assert_eq!(listed, in_view, "tile {t}: cull disagrees with spec rule");
        if listed {
            total_kept += 1;
        }
    }
    // The 60° pinhole covers roughly 1/8 of the sphere. We just need a
    // non-trivial mix of kept and dropped tiles to exercise the cull.
    assert!(
        total_kept > 0 && total_kept < stack.n_tiles(),
        "expected partial cull, got {total_kept}/{}",
        stack.n_tiles()
    );
}

#[test]
fn opposite_sources_have_disjoint_tiles() {
    // Two narrow sources looking in opposite directions: no tile centre can
    // be inside both source frustums.
    let rig = make_pow2_rig(80, 256, 16);
    let cam = pinhole_camera(64, 64, 30.0);
    let r_a = RotQuaternion::identity();
    let r_b = RotQuaternion::from_axis_angle(Vector3::new(0.0, 1.0, 0.0), PI).unwrap();
    let img_a = render_synthetic(&cam, &r_a);
    let img_b = render_synthetic(&cam, &r_b);
    let sources = vec![(cam.clone(), r_a, img_a), (cam.clone(), r_b, img_b)];
    let stack = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    for t in 0..stack.n_tiles() {
        let indices = stack.src_indices_for_tile(t);
        let has_a = indices.contains(&0);
        let has_b = indices.contains(&1);
        assert!(
            !(has_a && has_b),
            "tile {t} has both opposite sources in src_indices"
        );
    }
}

// ── Synthetic correctness ───────────────────────────────────────────────

/// For each kept (source, tile), recompute the warp + remap by hand and
/// assert byte equality with the corresponding row of `level 0`'s patches.
#[test]
fn level_zero_byte_equal_to_hand_warp() {
    let rig = make_pow2_rig(40, 256, 16);
    let cam = pinhole_camera(128, 128, 60.0);
    let n_sources = 3usize;
    let sources: Vec<_> = (0..n_sources)
        .map(|i| {
            let q = RotQuaternion::from_axis_angle(
                Vector3::new(0.0, 1.0, 0.0),
                (i as f64) * (PI / n_sources as f64),
            )
            .unwrap();
            let img = render_synthetic(&cam, &q);
            (cam.clone(), q, img)
        })
        .collect();
    let stack = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();

    let tile_camera = rig.tile_camera();
    let b = stack.base_patch_size();
    let b_us = b as usize;
    let c_us = 3;
    let pixel_count = b_us * b_us;

    let mut checked = 0usize;
    for t in 0..stack.n_tiles() {
        // Build R_world_from_tile.
        let cols = rig.tile_rotation(t);
        let r_wt = nalgebra::Matrix3::from_columns(&[
            Vector3::new(cols[0], cols[1], cols[2]),
            Vector3::new(cols[3], cols[4], cols[5]),
            Vector3::new(cols[6], cols[7], cols[8]),
        ]);
        let level0_patches = stack.patches_for_tile(t, 0);
        let level0_valid = stack.valid_for_tile(t, 0);
        for (pos, &i) in stack.src_indices_for_tile(t).iter().enumerate() {
            let (src_intrinsics, r_sw_q, image) = &sources[i as usize];
            let r_sw = r_sw_q.to_rotation_matrix();
            let r_st = r_sw * r_wt;
            let r_st_q = RotQuaternion::from_rotation_matrix(r_st);
            let warp =
                WarpMap::from_cameras_with_rotation(src_intrinsics, &tile_camera, &r_st_q).unwrap();
            let patch = remap_bilinear(image, &warp);
            let p_off = pos * pixel_count * c_us;
            assert_eq!(
                &level0_patches[p_off..p_off + pixel_count * c_us],
                patch.data(),
                "tile {t} src {i}: level-0 patch differs from hand warp"
            );
            // Also check the level-0 valid mask matches the warp's is_valid.
            let v_off = pos * pixel_count;
            for v in 0..b {
                for u in 0..b {
                    let expected = if warp.is_valid(u, v) { 1u8 } else { 0u8 };
                    let stored = level0_valid[v_off + (v as usize) * b_us + u as usize];
                    assert_eq!(
                        stored, expected,
                        "tile {t} src {i}: level-0 valid disagrees at ({u}, {v})"
                    );
                }
            }
            checked += 1;
        }
    }
    assert!(checked > 0, "no kept (source, tile) pairs to check");
}

// ── Pyramid downsample correctness ──────────────────────────────────────

#[test]
fn pyramid_constant_color_propagates() {
    let rig = make_pow2_rig(20, 256, 8);
    let w = 64u32;
    let cam = pinhole_camera(w, w, 90.0);
    // Constant-grey image.
    let img = ImageU8::new(w, w, 3, vec![137u8; (w * w * 3) as usize]).unwrap();
    let sources = vec![(cam, RotQuaternion::identity(), img)];
    let stack = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();

    let mut checked = 0usize;
    for t in 0..stack.n_tiles() {
        let k = stack.n_contributors(t);
        if k == 0 {
            continue;
        }
        for li in 0..stack.pyramid_levels() as usize {
            let s = stack.level(li).size as usize;
            let pixel_count = s * s;
            let patches = stack.patches_for_tile(t, li);
            let valid = stack.valid_for_tile(t, li);
            for pos in 0..k {
                let p_off = pos * pixel_count * 3;
                let v_off = pos * pixel_count;
                for px in 0..pixel_count {
                    if valid[v_off + px] == 1 {
                        let r = patches[p_off + px * 3];
                        let g = patches[p_off + px * 3 + 1];
                        let bl = patches[p_off + px * 3 + 2];
                        // u8 round-trip of mean(137, 137, 137, 137) = 137.
                        assert_eq!(r, 137);
                        assert_eq!(g, 137);
                        assert_eq!(bl, 137);
                    }
                }
            }
            checked += 1;
        }
    }
    assert!(checked > 0, "no levels checked");
}

// ── All-four valid propagation ──────────────────────────────────────────

#[test]
fn all_four_valid_propagates_through_pyramid() {
    // Standalone reference implementation of the all-four AND rule, asserts
    // the documented per-level shrink behaviour: an invalid pixel at
    // `(x, y)` in level L−1 → invalid at `(x/2, y/2)` in level L; the final
    // 1×1 entry is invalid.
    let b: usize = 16;
    let mut prev_valid = vec![1u8; b * b];
    let (x0, y0) = (5usize, 11usize);
    prev_valid[y0 * b + x0] = 0;

    let mut x = x0;
    let mut y = y0;
    let mut s = b;
    while s > 1 {
        let new_s = s / 2;
        let mut new_valid = vec![0u8; new_s * new_s];
        for v in 0..new_s {
            for u in 0..new_s {
                let i00 = (2 * v) * s + (2 * u);
                let i10 = (2 * v) * s + (2 * u + 1);
                let i01 = (2 * v + 1) * s + (2 * u);
                let i11 = (2 * v + 1) * s + (2 * u + 1);
                new_valid[v * new_s + u] =
                    prev_valid[i00] & prev_valid[i10] & prev_valid[i01] & prev_valid[i11];
            }
        }
        let invalid_count = new_valid.iter().filter(|&&v| v == 0).count();
        assert_eq!(invalid_count, 1, "expected exactly one invalid pixel");
        x /= 2;
        y /= 2;
        assert_eq!(
            new_valid[y * new_s + x],
            0,
            "level with size {new_s} should mark ({x}, {y}) invalid"
        );
        prev_valid = new_valid;
        s = new_s;
    }
    // Final 1x1 level must be invalid.
    assert_eq!(prev_valid.len(), 1);
    assert_eq!(prev_valid[0], 0);
}

// ── Visibility = base-warp centre-pixel validity ────────────────────────

#[test]
fn visibility_matches_base_warp_centre_pixel() {
    let rig = make_pow2_rig(40, 256, 16);
    let cam = pinhole_camera(128, 128, 60.0);
    let n_sources = 4usize;
    let sources: Vec<_> = (0..n_sources)
        .map(|i| {
            let q = RotQuaternion::from_axis_angle(
                Vector3::new(0.0, 1.0, 0.0),
                (i as f64) * (PI / 4.0),
            )
            .unwrap();
            let img = render_synthetic(&cam, &q);
            (cam.clone(), q, img)
        })
        .collect();
    let stack = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();

    let tile_camera = rig.tile_camera();
    let b = stack.base_patch_size();
    let centre_u = b / 2;
    let centre_v = b / 2;

    for t in 0..stack.n_tiles() {
        let cols = rig.tile_rotation(t);
        let r_wt = nalgebra::Matrix3::from_columns(&[
            Vector3::new(cols[0], cols[1], cols[2]),
            Vector3::new(cols[3], cols[4], cols[5]),
            Vector3::new(cols[6], cols[7], cols[8]),
        ]);
        for (i, (src_intrinsics, r_sw_q, _)) in sources.iter().enumerate() {
            let r_sw = r_sw_q.to_rotation_matrix();
            let r_st = r_sw * r_wt;
            let r_st_q = RotQuaternion::from_rotation_matrix(r_st);
            let warp =
                WarpMap::from_cameras_with_rotation(src_intrinsics, &tile_camera, &r_st_q).unwrap();
            let in_view = warp.is_valid(centre_u, centre_v);
            let listed = stack.src_indices_for_tile(t).contains(&(i as u32));
            assert_eq!(
                listed, in_view,
                "tile {t} src {i}: cull ({listed}) disagrees with warp centre validity ({in_view})"
            );
        }
    }
}

// ── Determinism ─────────────────────────────────────────────────────────

#[test]
fn determinism_param_does_not_change_output() {
    let rig = make_pow2_rig(40, 256, 16);
    let cam = pinhole_camera(128, 128, 60.0);
    let sources: Vec<_> = (0..4)
        .map(|i| {
            let q = RotQuaternion::from_axis_angle(
                Vector3::new(0.0, 1.0, 0.0),
                (i as f64) * (PI / 6.0),
            )
            .unwrap();
            let img = render_synthetic(&cam, &q);
            (cam.clone(), q, img)
        })
        .collect();
    let stack_a = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams {
            max_in_flight_sources: Some(1),
        },
        &Progress::none(),
    )
    .unwrap();
    let stack_b = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams {
            max_in_flight_sources: None,
        },
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(stack_a.tile_offsets(), stack_b.tile_offsets());
    assert_eq!(stack_a.src_id(), stack_b.src_id());
    assert_eq!(stack_a.tile_id(), stack_b.tile_id());
    for li in 0..stack_a.pyramid_levels() as usize {
        assert_eq!(stack_a.level_patches(li), stack_b.level_patches(li));
        assert_eq!(stack_a.level_valid(li), stack_b.level_valid(li));
    }
}

// ── f32 storage ─────────────────────────────────────────────────────────

#[test]
fn f32_level_zero_byte_equivalent_to_u8() {
    // Range-preserving u8 → f32: at level 0, every f32 value should equal
    // the corresponding u8 value cast to f32. (Levels > 0 diverge because
    // u8 uses rounded means and f32 uses exact arithmetic.)
    let rig = make_pow2_rig(40, 256, 16);
    let cam = pinhole_camera(128, 128, 60.0);
    let sources: Vec<_> = (0..3)
        .map(|i| {
            let q = RotQuaternion::from_axis_angle(
                Vector3::new(0.0, 1.0, 0.0),
                (i as f64) * (PI / 6.0),
            )
            .unwrap();
            let img = render_synthetic(&cam, &q);
            (cam.clone(), q, img)
        })
        .collect();
    let stack_u8 = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    let stack_f32 = PerSphericalTileSourceStack::<f32>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();

    assert_eq!(stack_u8.tile_offsets(), stack_f32.tile_offsets());
    assert_eq!(stack_u8.src_id(), stack_f32.src_id());
    assert_eq!(stack_u8.tile_id(), stack_f32.tile_id());
    assert_eq!(stack_u8.level_valid(0), stack_f32.level_valid(0));

    let level0_u8 = stack_u8.level_patches(0);
    let level0_f32 = stack_f32.level_patches(0);
    assert_eq!(level0_u8.len(), level0_f32.len());
    for i in 0..level0_u8.len() {
        assert_eq!(level0_f32[i], level0_u8[i] as f32);
    }
}

#[test]
fn f32_pyramid_within_quarter_per_level_of_u8() {
    // u8 round-to-nearest box-filter accumulates at most 0.5 of error per
    // level relative to the exact f32 mean (the rounding adds [-0.5, 0.5)
    // at each level; the upstream rounded value is the only input). Bound
    // the absolute deviation by 0.5 · level to give some headroom.
    let rig = make_pow2_rig(40, 256, 16);
    let cam = pinhole_camera(128, 128, 60.0);
    let sources: Vec<_> = (0..3)
        .map(|i| {
            let q = RotQuaternion::from_axis_angle(
                Vector3::new(0.0, 1.0, 0.0),
                (i as f64) * (PI / 6.0),
            )
            .unwrap();
            let img = render_synthetic(&cam, &q);
            (cam.clone(), q, img)
        })
        .collect();
    let stack_u8 = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    let stack_f32 = PerSphericalTileSourceStack::<f32>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();

    for li in 0..stack_u8.pyramid_levels() as usize {
        let bound = 0.5 * (li as f32);
        let a = stack_u8.level_patches(li);
        let b = stack_f32.level_patches(li);
        assert_eq!(a.len(), b.len());
        for i in 0..a.len() {
            let diff = (b[i] - (a[i] as f32)).abs();
            assert!(
                diff <= bound + 1e-4,
                "level {li}: deviation {diff} exceeds bound {bound}"
            );
        }
    }
}

#[test]
fn f32_constant_color_means_are_exact() {
    // f32 box_avg_4 is exact arithmetic, so a constant input pyramid
    // remains exactly constant at every level — no rounding drift.
    let rig = make_pow2_rig(20, 256, 8);
    let w = 64u32;
    let cam = pinhole_camera(w, w, 90.0);
    let img = ImageU8::new(w, w, 3, vec![137u8; (w * w * 3) as usize]).unwrap();
    let sources = vec![(cam, RotQuaternion::identity(), img)];
    let stack = PerSphericalTileSourceStack::<f32>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();

    let mut checked = 0usize;
    for t in 0..stack.n_tiles() {
        let k = stack.n_contributors(t);
        if k == 0 {
            continue;
        }
        for li in 0..stack.pyramid_levels() as usize {
            let s = stack.level(li).size as usize;
            let pixel_count = s * s;
            let patches = stack.patches_for_tile(t, li);
            let valid = stack.valid_for_tile(t, li);
            for pos in 0..k {
                let p_off = pos * pixel_count * 3;
                let v_off = pos * pixel_count;
                for px in 0..pixel_count {
                    if valid[v_off + px] == 1 {
                        assert_eq!(patches[p_off + px * 3], 137.0);
                        assert_eq!(patches[p_off + px * 3 + 1], 137.0);
                        assert_eq!(patches[p_off + px * 3 + 2], 137.0);
                    }
                }
            }
            checked += 1;
        }
    }
    assert!(checked > 0, "no levels checked");
}

// ── f16 storage ─────────────────────────────────────────────────────────

#[test]
fn f16_level_zero_within_one_quantum_of_u8() {
    // f16 can exactly represent every integer in [0, 2048], so storing u8
    // pixel values (0–255) at level 0 should be a lossless round-trip
    // through `f16::from_f32(v as f32).to_f32() == v as f32`.
    let rig = make_pow2_rig(40, 256, 16);
    let cam = pinhole_camera(128, 128, 60.0);
    let sources: Vec<_> = (0..3)
        .map(|i| {
            let q = RotQuaternion::from_axis_angle(
                Vector3::new(0.0, 1.0, 0.0),
                (i as f64) * (PI / 6.0),
            )
            .unwrap();
            let img = render_synthetic(&cam, &q);
            (cam.clone(), q, img)
        })
        .collect();
    let stack_u8 = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    let stack_f16 = PerSphericalTileSourceStack::<half::f16>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();

    assert_eq!(stack_u8.tile_offsets(), stack_f16.tile_offsets());
    assert_eq!(stack_u8.level_valid(0), stack_f16.level_valid(0));

    let level0_u8 = stack_u8.level_patches(0);
    let level0_f16 = stack_f16.level_patches(0);
    assert_eq!(level0_u8.len(), level0_f16.len());
    for i in 0..level0_u8.len() {
        assert_eq!(level0_f16[i].to_f32(), level0_u8[i] as f32);
    }
}

#[test]
fn f16_pyramid_close_to_f32() {
    // Below 2048 f16 has integer precision, but accumulated box-filter
    // averages drift due to a final cast per level. Bound the absolute
    // deviation per level loosely; on u8-range inputs (≤ 255) f16's
    // representational quantum is 0.5, so accumulated drift after a
    // power-of-two box average is bounded by ~0.25 per level.
    let rig = make_pow2_rig(40, 256, 16);
    let cam = pinhole_camera(128, 128, 60.0);
    let sources: Vec<_> = (0..3)
        .map(|i| {
            let q = RotQuaternion::from_axis_angle(
                Vector3::new(0.0, 1.0, 0.0),
                (i as f64) * (PI / 6.0),
            )
            .unwrap();
            let img = render_synthetic(&cam, &q);
            (cam.clone(), q, img)
        })
        .collect();
    let stack_f32 = PerSphericalTileSourceStack::<f32>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    let stack_f16 = PerSphericalTileSourceStack::<half::f16>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();

    for li in 0..stack_f32.pyramid_levels() as usize {
        let bound = 0.25 * (li as f32 + 1.0);
        let a = stack_f32.level_patches(li);
        let b = stack_f16.level_patches(li);
        assert_eq!(a.len(), b.len());
        for i in 0..a.len() {
            let diff = (b[i].to_f32() - a[i]).abs();
            assert!(
                diff <= bound + 1e-3,
                "level {li}: deviation {diff} exceeds bound {bound}"
            );
        }
    }
}

// ── primary_consensus_atlas ─────────────────────────────────────────────

/// Synthetic 3-source set of constant-color RGB images plus a rig sized so
/// the central tile is seen by all three contributors. Returns
/// `(rig, sources, constants)` with `constants[i]` the `[R, G, B]` triple
/// of source `i`. Because every source image is uniform, the value stored
/// at every valid patch pixel — at every pyramid level — equals that
/// source's constant exactly, in *any* storage type (the box filter of a
/// constant is the same constant, with no rounding drift).
fn constant_color_sources() -> (SphericalTileRig, SourceList, [[f32; 3]; 3]) {
    let rig = make_pow2_rig(20, 256, 4);
    let w = 64u32;
    let cam = pinhole_camera(w, w, 90.0);
    let constants: [[u8; 3]; 3] = [[100, 50, 200], [150, 75, 100], [50, 200, 150]];
    let sources: Vec<_> = constants
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let mut buf = Vec::with_capacity((w * w * 3) as usize);
            for _ in 0..(w * w) {
                buf.extend_from_slice(c);
            }
            let img = ImageU8::new(w, w, 3, buf).unwrap();
            // Three slightly-different rotations so all three see the same
            // central tile area but lay out distinctly.
            let q = RotQuaternion::from_axis_angle(Vector3::new(0.0, 1.0, 0.0), (i as f64) * 0.05)
                .unwrap();
            (cam.clone(), q, img)
        })
        .collect();
    let constants_f32: [[f32; 3]; 3] =
        std::array::from_fn(|i| std::array::from_fn(|c| constants[i][c] as f32));
    (rig, sources, constants_f32)
}

/// Build a 3-source `f32` stack of constant-color RGB images so every valid
/// patch pixel equals its source's constant. Returns `(rig, stack,
/// constants)`.
fn build_constant_color_stack() -> (
    SphericalTileRig,
    PerSphericalTileSourceStack<f32>,
    [[f32; 3]; 3],
) {
    let (rig, sources, constants) = constant_color_sources();
    let stack = PerSphericalTileSourceStack::<f32>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    (rig, stack, constants)
}

/// Find a tile with all 3 sources contributing *and* a valid level-0 centre
/// pixel in every contributor's patch, so centre-pixel consensus assertions
/// see all three constants (a contributor whose warp footprint clips the
/// frame edge at the centre would silently drop out of the median).
fn find_full_tile(stack: &PerSphericalTileSourceStack<f32>) -> Option<usize> {
    let b = stack.base_patch_size() as usize;
    let pixel_count = b * b;
    let centre = (b / 2) * b + b / 2;
    (0..stack.n_tiles()).find(|&t| {
        if stack.n_contributors(t) != 3 {
            return false;
        }
        let valid = stack.valid_for_tile(t, 0);
        (0..3).all(|pos| valid[pos * pixel_count + centre] != 0)
    })
}

#[test]
fn primary_consensus_atlas_median_of_constants() {
    let (rig, stack, constants) = build_constant_color_stack();
    let t = find_full_tile(&stack).expect("expected at least one tile with 3 contributors");
    let row_start = stack.tile_offsets()[t] as usize;
    let row_end = stack.tile_offsets()[t + 1] as usize;
    let primary_mask = vec![true; stack.total_contrib_rows()];

    let atlas = stack.primary_consensus_atlas(&rig, &primary_mask).unwrap();

    // Build the expected median per channel from the three constants
    // contributing to tile `t`.
    let src_indices: Vec<usize> = (row_start..row_end)
        .map(|r| stack.src_id()[r] as usize)
        .collect();
    let expected_median: [f32; 3] = std::array::from_fn(|ch| {
        let mut vals: Vec<f32> = src_indices.iter().map(|&i| constants[i][ch]).collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        vals[1] // median of 3
    });

    // Inspect the centre pixel of tile `t`'s atlas slot.
    let (atlas_w, _atlas_h) = rig.atlas_size();
    let (ox, oy) = rig.tile_atlas_origin(t);
    let ps = stack.base_patch_size();
    let cx = ox as usize + ps as usize / 2;
    let cy = oy as usize + ps as usize / 2;
    let off = (cy * atlas_w as usize + cx) * 3;
    for ch in 0..3 {
        let actual = atlas[off + ch];
        // Allow a tiny tolerance for sub-pixel warp interpolation drift; the
        // synthetic image is uniform so the median should be exact.
        assert!(
            (actual - expected_median[ch]).abs() < 1e-3,
            "ch {ch}: median {actual} != expected {} at tile {t}",
            expected_median[ch]
        );
    }
}

#[test]
fn primary_consensus_atlas_empty_primary_yields_nan() {
    let (rig, stack, _) = build_constant_color_stack();
    let t = find_full_tile(&stack).expect("expected a full tile");
    // Build a primary mask that's true everywhere EXCEPT for tile `t`.
    let mut primary_mask = vec![true; stack.total_contrib_rows()];
    let row_start = stack.tile_offsets()[t] as usize;
    let row_end = stack.tile_offsets()[t + 1] as usize;
    primary_mask[row_start..row_end].fill(false);
    let atlas = stack.primary_consensus_atlas(&rig, &primary_mask).unwrap();

    // Tile `t`'s entire atlas slot is NaN; another full-cluster tile is
    // populated.
    let (atlas_w, _atlas_h) = rig.atlas_size();
    let ps = stack.base_patch_size() as usize;
    let (ox, oy) = rig.tile_atlas_origin(t);
    for dy in 0..ps {
        for dx in 0..ps {
            let off = ((oy as usize + dy) * atlas_w as usize + (ox as usize + dx)) * 3;
            for ch in 0..3 {
                assert!(
                    atlas[off + ch].is_nan(),
                    "tile {t} slot pixel ({dx},{dy}) ch {ch} expected NaN"
                );
            }
        }
    }
    let other = (0..stack.n_tiles())
        .find(|&u| u != t && stack.n_contributors(u) > 0)
        .expect("expected another contributing tile");
    let (ox2, oy2) = rig.tile_atlas_origin(other);
    let centre_off = (((oy2 as usize) + ps / 2) * atlas_w as usize + (ox2 as usize) + ps / 2) * 3;
    for ch in 0..3 {
        assert!(atlas[centre_off + ch].is_finite());
    }
}

#[test]
fn primary_consensus_atlas_trailing_slots_are_nan() {
    // Atlas is laid out as a grid of `atlas_cols × atlas_rows` slots; when
    // `n_tiles` doesn't fill the grid, the trailing slots must remain NaN.
    // n=18 → atlas_cols=5, atlas_rows=4 → 2 trailing slots.
    let rig = make_pow2_rig(18, 256, 4);
    let w = 64u32;
    let cam = pinhole_camera(w, w, 90.0);
    let img = ImageU8::new(w, w, 3, vec![137u8; (w * w * 3) as usize]).unwrap();
    let sources = vec![(cam, RotQuaternion::identity(), img)];
    let stack = PerSphericalTileSourceStack::<f32>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    let n = stack.n_tiles();
    let atlas_cells = (rig.atlas_cols() as usize) * (rig.atlas_rows() as usize);
    assert!(
        atlas_cells > n,
        "trailing-slot configuration broken (atlas_cells={atlas_cells}, n_tiles={n})"
    );
    let primary_mask = vec![true; stack.total_contrib_rows()];
    let atlas = stack.primary_consensus_atlas(&rig, &primary_mask).unwrap();

    let (atlas_w, _atlas_h) = rig.atlas_size();
    let ps = stack.base_patch_size() as usize;
    let cols = rig.atlas_cols() as usize;
    for cell in n..atlas_cells {
        let row = cell / cols;
        let col = cell % cols;
        let ox = col * ps;
        let oy = row * ps;
        // Sample the slot's centre — if any cell is non-NaN, the sweep
        // missed a trailing slot.
        let off = ((oy + ps / 2) * atlas_w as usize + ox + ps / 2) * 3;
        for ch in 0..3 {
            assert!(
                atlas[off + ch].is_nan(),
                "trailing slot {cell} centre ch {ch} unexpectedly populated"
            );
        }
    }
}

#[test]
fn primary_consensus_atlas_rejects_mismatched_lengths() {
    let (rig, stack, _) = build_constant_color_stack();
    let r = stack.total_contrib_rows();

    // primary_mask wrong length
    let bad_mask = vec![true; r + 1];
    let err = stack.primary_consensus_atlas(&rig, &bad_mask).unwrap_err();
    assert_eq!(
        err,
        ConsensusAtlasError::PrimaryMaskLength {
            expected: r,
            got: r + 1,
        }
    );

    let mask = vec![true; r];

    // Tile-count mismatch via a different rig
    let other_rig = make_pow2_rig(7, 256, 4);
    let err = stack
        .primary_consensus_atlas(&other_rig, &mask)
        .unwrap_err();
    assert!(
        matches!(err, ConsensusAtlasError::TileCountMismatch { .. }),
        "expected TileCountMismatch, got {err:?}"
    );

    // Patch-size mismatch via a same-tile-count rig with a different patch size
    let mut bumped = make_pow2_rig(stack.n_tiles(), 256, 8);
    bumped.set_patch_size(8);
    let err = stack.primary_consensus_atlas(&bumped, &mask).unwrap_err();
    assert!(
        matches!(err, ConsensusAtlasError::PatchSizeMismatch { .. }),
        "expected PatchSizeMismatch, got {err:?}"
    );
}

// ── f16-backed downstream consumers ─────────────────────────────────────
//
// `primary_consensus_atlas` and `refine_photometric_ransac` were made
// generic over the `PatchPixel` storage type, reading values back through
// `PatchPixel::as_f32`. The key behavioural claim is that an f16-backed
// stack is accepted *and treated identically* wherever an f32-backed one
// is — switching storage width must not change results.
//
// For `primary_consensus_atlas` we use constant-color sources: a box
// average of a constant is that constant with no drift, and integers ≤ 255
// are exact in f16, so every pyramid value matches f32 bit-for-bit and the
// two atlases must be identical.
//
// For `refine_photometric_ransac` the equality is even more robust: the
// default `target_patch_size` (4) equals the rigs' base patch size, so the
// RANSAC level is level 0, whose values come straight from the u8 warp and
// are therefore exact integers in *both* storages. We can thus feed it the
// general smooth-pattern sources (which produce real, non-degenerate
// clustering) and still demand bit-identical output.

#[test]
fn primary_consensus_atlas_f16_matches_f32() {
    let (rig, sources, _) = constant_color_sources();
    let stack_f32 = PerSphericalTileSourceStack::<f32>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    let stack_f16 = PerSphericalTileSourceStack::<half::f16>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(stack_f32.tile_offsets(), stack_f16.tile_offsets());
    let mask = vec![true; stack_f32.total_contrib_rows()];

    let atlas_f32 = stack_f32.primary_consensus_atlas(&rig, &mask).unwrap();
    let atlas_f16 = stack_f16.primary_consensus_atlas(&rig, &mask).unwrap();
    assert_eq!(atlas_f32.len(), atlas_f16.len());
    // The two atlases must agree bit-for-bit, NaN == NaN (empty-cluster /
    // trailing-slot pixels).
    let mut populated = 0usize;
    for (a, b) in atlas_f32.iter().zip(&atlas_f16) {
        if a.is_nan() {
            assert!(b.is_nan(), "f32 NaN but f16 finite ({b})");
        } else {
            assert_eq!(*a, *b, "atlas value diverged: f32 {a} vs f16 {b}");
            populated += 1;
        }
    }
    assert!(populated > 0, "atlas was entirely NaN — test is vacuous");
}

#[test]
fn refine_photometric_ransac_f16_matches_f32() {
    let rig = make_pow2_rig(40, 256, 4);
    let cam = pinhole_camera(128, 128, 60.0);
    let sources: Vec<_> = (0..4)
        .map(|i| {
            let q = RotQuaternion::from_axis_angle(
                Vector3::new(0.0, 1.0, 0.0),
                (i as f64) * (PI / 8.0),
            )
            .unwrap();
            let img = render_synthetic(&cam, &q);
            (cam.clone(), q, img)
        })
        .collect();
    let stack_f32 = PerSphericalTileSourceStack::<f32>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();
    let stack_f16 = PerSphericalTileSourceStack::<half::f16>::build_rotation_only(
        &rig,
        &sources,
        &BuildParams::default(),
        &Progress::none(),
    )
    .unwrap();

    let params = RansacPhotometricParams::default();
    let out_f32 = refine_photometric_ransac(&stack_f32, &params, &Progress::none()).unwrap();
    let out_f16 = refine_photometric_ransac(&stack_f16, &params, &Progress::none()).unwrap();

    // Shape sanity (the stack→flat glue path is otherwise untested at this
    // level — `photometric_ransac/tests.rs` exercises `_flat` directly).
    let r = stack_f32.total_contrib_rows();
    let n = stack_f32.n_tiles();
    assert_eq!(out_f32.primary_mask.len(), r);
    assert_eq!(out_f32.tile_primary_count.len(), n);
    assert_eq!(out_f32.tile_primary_lum_mad.len(), n);
    for i in 0..r {
        assert!(!(out_f32.primary_mask[i] && out_f32.secondary_mask[i]));
    }

    assert_eq!(out_f32.primary_mask, out_f16.primary_mask);
    assert_eq!(out_f32.secondary_mask, out_f16.secondary_mask);
    assert_eq!(out_f32.tile_primary_count, out_f16.tile_primary_count);
    assert_eq!(out_f32.tile_secondary_count, out_f16.tile_secondary_count);
    for (a, b) in out_f32
        .tile_primary_lum_mad
        .iter()
        .zip(&out_f16.tile_primary_lum_mad)
    {
        assert!(
            (a.is_nan() && b.is_nan()) || a == b,
            "primary MAD: {a} vs {b}"
        );
    }
    for (a, b) in out_f32
        .tile_secondary_lum_mad
        .iter()
        .zip(&out_f16.tile_secondary_lum_mad)
    {
        assert!(
            (a.is_nan() && b.is_nan()) || a == b,
            "secondary MAD: {a} vs {b}"
        );
    }
    // Guard against a vacuous comparison: clustering actually happened.
    assert!(
        out_f32.primary_mask.iter().any(|&b| b),
        "no row landed in any primary cluster — test is vacuous"
    );
}

// ── consensus_patches_per_tile ──────────────────────────────────────────

/// Laying the `consensus_patches_per_tile` outputs into a NaN-filled atlas at
/// the rig's `tile_atlas_origin`s must reproduce `primary_consensus_atlas`'s
/// buffer bit-for-bit — the latter is meant to be a thin wrapper over the
/// former.
#[test]
fn consensus_patches_per_tile_reassemble_to_primary_consensus_atlas() {
    let (rig, stack, _) = build_constant_color_stack();
    let r = stack.total_contrib_rows();
    assert!(r > 0, "fixture must have contributor rows");

    // A non-trivial deterministic primary mask (roughly two-thirds true).
    let primary_mask: Vec<bool> = (0..r).map(|i| i % 3 != 0).collect();

    let patches = stack.consensus_patches_per_tile(&primary_mask).unwrap();
    assert_eq!(patches.len(), stack.n_tiles());

    let reference = stack.primary_consensus_atlas(&rig, &primary_mask).unwrap();

    let (atlas_w, atlas_h) = rig.atlas_size();
    let atlas_w = atlas_w as usize;
    let channels = stack.channels() as usize;
    let ps = stack.base_patch_size() as usize;
    let mut atlas = vec![f32::NAN; atlas_w * atlas_h as usize * channels];
    let row_stride = atlas_w * channels;
    for (t, patch) in patches.iter().enumerate() {
        assert_eq!(patch.len(), ps * ps * channels);
        let (ox, oy) = rig.tile_atlas_origin(t);
        for dy in 0..ps {
            let src_off = dy * ps * channels;
            let dst_off = (oy as usize + dy) * row_stride + ox as usize * channels;
            atlas[dst_off..dst_off + ps * channels]
                .copy_from_slice(&patch[src_off..src_off + ps * channels]);
        }
    }

    assert_eq!(atlas.len(), reference.len());
    for (i, (a, b)) in atlas.iter().zip(&reference).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "atlas element {i} differs ({a} vs {b})"
        );
    }
}

/// `consensus_patches_per_tile` rejects a `primary_mask` whose length does not
/// match `total_contrib_rows`.
#[test]
fn consensus_patches_per_tile_rejects_mismatched_mask() {
    let (_rig, stack, _) = build_constant_color_stack();
    let r = stack.total_contrib_rows();
    let err = stack
        .consensus_patches_per_tile(&vec![true; r + 1])
        .unwrap_err();
    assert_eq!(
        err,
        ConsensusAtlasError::PrimaryMaskLength {
            expected: r,
            got: r + 1,
        }
    );
}

// ── Progress ────────────────────────────────────────────────────────────

/// Three sources at a quarter turn from each other about +Y.
fn three_sources() -> SourceList {
    let cam = pinhole_camera(64, 64, 60.0);
    (0..3)
        .map(|i| {
            let r =
                RotQuaternion::from_axis_angle(Vector3::new(0.0, 1.0, 0.0), i as f64 * PI / 2.0)
                    .unwrap();
            let img = render_synthetic(&cam, &r);
            (cam.clone(), r, img)
        })
        .collect()
}

/// A cancelled `Progress` stops the build with its cancel error.
#[test]
fn a_cancelled_progress_stops_the_build() {
    let rig = make_pow2_rig(20, 256, 8);
    let flag = std::sync::atomic::AtomicBool::new(true);
    let sink = |_: crate::progress::Event<'_>| {};
    let progress = Progress::to(&sink).cancelled_by(&flag);
    let err = PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &three_sources(),
        &BuildParams::default(),
        &progress,
    )
    .unwrap_err();
    assert_eq!(err, BuildError::Cancelled);
}

/// The build counts each source after warping it, and reports nothing else.
#[test]
fn the_build_counts_the_sources_warped() {
    use crate::progress::Event;
    let rig = make_pow2_rig(20, 256, 8);
    let seen = std::sync::Mutex::new(Vec::new());
    // Every event but the fractions a count also moves the bar by.
    let sink = |event: Event<'_>| {
        if !matches!(event, Event::Fraction { .. }) {
            seen.lock().unwrap().push(format!("{event:?}"));
        }
    };
    PerSphericalTileSourceStack::<u8>::build_rotation_only(
        &rig,
        &three_sources(),
        &BuildParams::default(),
        &Progress::to(&sink),
    )
    .unwrap();
    let counts: Vec<String> = (1..=3)
        .map(|done| format!("Count {{ done: {done}, total: Some(3), unit: \"sources\" }}"))
        .collect();
    assert_eq!(seen.into_inner().unwrap(), counts);
}
