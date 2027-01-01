// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The optional patch surface (version 18): the height codec, the bit
//! packing, the round trip, the hash slots, the older versions and every
//! refusal of § "Validity".

use std::path::Path;

use ndarray::{Array1, Array2, Array3, Array4};
use sfmtool_archive_io::format_hash;

use super::problem_in;
use super::{
    archive_names, decompressed_entries, make_test_data, no_patch_parents, read_points3d_metadata,
    relabel_version, rewrite_as_version_before_patch_surface, rewrite_entries,
    rewrite_points3d_metadata, rewrite_renaming, section_digest, write_restamped,
};
use crate::*;

// === The codec ===

#[test]
fn every_code_decodes_on_the_curve_and_round_trips_through_the_encoder() {
    assert_eq!(decode_patch_height(PATCH_HEIGHT_EXCLUDED), None);
    for code in -127i8..=127 {
        let h = decode_patch_height(code).unwrap();
        let c = i32::from(code);
        let exact = f64::from(c * (32 + c.abs())) / 20193.0;
        assert!(
            (f64::from(h) - exact).abs() < 1e-7,
            "{code}: {h} vs {exact}"
        );
        assert_eq!(encode_patch_height(f64::from(h)), Ok(code), "{code}");
    }
}

#[test]
fn zero_and_the_ends_of_the_range() {
    assert_eq!(decode_patch_height(0), Some(0.0));
    assert_eq!(decode_patch_height(127), Some(1.0));
    assert_eq!(decode_patch_height(-127), Some(-1.0));
    assert_eq!(encode_patch_height(0.0), Ok(0));
    assert_eq!(encode_patch_height(-0.0), Ok(0));
    assert_eq!(encode_patch_height(1.0), Ok(127));
    assert_eq!(encode_patch_height(-1.0), Ok(-127));
    // h(1) = 33 / 20193; the midpoint between 0 and it is 33 / 40386.
    assert_eq!(encode_patch_height(32.9 / 40386.0), Ok(0));
    assert_eq!(encode_patch_height(33.1 / 40386.0), Ok(1));
    assert_eq!(encode_patch_height(-33.1 / 40386.0), Ok(-1));
}

/// Around every midpoint `(2k² + 66k + 33) / 40386` between `h(k)` and
/// `h(k + 1)`: just below it the code is `k`, just above it `k + 1`, and at
/// it, where `40386 · m` is the midpoint's integer exactly, the tie goes to
/// `k`, the smaller magnitude. The same holds mirrored for negative heights.
#[test]
fn the_encoder_takes_the_nearest_code_and_a_tie_goes_to_the_smaller_magnitude() {
    let mut exact_ties = 0;
    for k in 0i32..127 {
        let numerator = 2 * k * k + 66 * k + 33;
        let m = f64::from(numerator) / 40386.0;
        // The midpoint is midway between the two heights the codes decode to.
        let (lo, hi) = (
            f64::from(k * (32 + k)) / 20193.0,
            f64::from((k + 1) * (33 + k)) / 20193.0,
        );
        assert!((m - (lo + hi) / 2.0).abs() < 1e-15, "{k}");
        for sign in [1.0, -1.0] {
            let expect = |c: i32| Ok((sign as i32 * c) as i8);
            assert_eq!(
                encode_patch_height(sign * m * (1.0 - 1e-9)),
                expect(k),
                "{k}"
            );
            assert_eq!(
                encode_patch_height((sign * m * (1.0 + 1e-9)).clamp(-1.0, 1.0)),
                expect(k + 1),
                "{k}"
            );
            if 40386.0 * m == f64::from(numerator) {
                assert_eq!(encode_patch_height(sign * m), expect(k), "tie at {k}");
                exact_ties += 1;
            }
        }
    }
    // The tie rule was exercised, not only the neighbourhoods.
    assert!(exact_ties > 100, "{exact_ties}");
}

#[test]
fn the_encoder_refuses_a_height_that_is_not_finite_or_out_of_range() {
    for h in [
        f64::NAN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        1.0f64.next_up(),
        (-1.0f64).next_down(),
        1.5,
        -2.0,
    ] {
        let err = encode_patch_height(h).unwrap_err();
        assert!(err.contains("from -1 to 1"), "{h}: {err}");
    }
}

#[test]
fn visibility_bits_pack_in_texel_order_least_significant_bit_first_with_zero_padding() {
    assert_eq!(visibility_row_bytes(1), Some(1));
    assert_eq!(visibility_row_bytes(2), Some(1));
    assert_eq!(visibility_row_bytes(3), Some(2));
    assert_eq!(visibility_row_bytes(12), Some(18));
    assert_eq!(visibility_row_bytes(24), Some(72));
    assert_eq!(visibility_row_bytes(usize::MAX), None);

    // R = 3: nine texels, two bytes, seven padding bits.
    let texel = |y: usize, x: usize| {
        let mut bits = vec![false; 9];
        bits[y * 3 + x] = true;
        pack_visibility_bits(&bits)
    };
    assert_eq!(texel(0, 0), vec![0b0000_0001, 0]);
    assert_eq!(texel(0, 2), vec![0b0000_0100, 0]);
    assert_eq!(texel(1, 0), vec![0b0000_1000, 0]);
    assert_eq!(texel(2, 1), vec![0b1000_0000, 0]);
    assert_eq!(texel(2, 2), vec![0, 0b0000_0001]);
    assert_eq!(pack_visibility_bits(&[true; 9]), vec![0xFF, 0x01]);

    let bits: Vec<bool> = (0..9).map(|i| i % 3 != 1).collect();
    let row = pack_visibility_bits(&bits);
    assert_eq!(unpack_visibility_bits(&row, 9), bits);
    // Padding bits are not read.
    assert_eq!(unpack_visibility_bits(&[0xFF, 0xFF], 9), vec![true; 9]);
}

#[test]
fn the_centre_texels_are_the_four_around_the_centre_or_the_middle_one() {
    assert_eq!(centre_texels(1), vec![(0, 0)]);
    assert_eq!(centre_texels(2), vec![(0, 0), (0, 1), (1, 0), (1, 1)]);
    assert_eq!(centre_texels(3), vec![(1, 1)]);
    assert_eq!(
        centre_texels(24),
        vec![(11, 11), (11, 12), (12, 11), (12, 12)]
    );
}

// === Files ===

/// The resolution of the fixture's bitmaps and patch surface.
const R: usize = 4;

/// `make_test_data` with a patch frame whose every finite point's frame gives
/// a normal, `R × R` bitmaps, references, and a patch surface: points 0, 1
/// and 2 are measured, point 0 with distinct codes and its corner texels
/// excluded, point 1 with every texel excluded and point 2 flat with every
/// texel included; points 3 and 4 are unmeasured, with the default rows. Each
/// observation of a measured point has the default row for its point except
/// that observation `j` hides texel `(0, 1 + j % 3)` where that texel is
/// included, so a row that moved would show it.
pub(super) fn surfaced_test_data() -> SfmrData {
    let mut data = make_test_data();
    data.patch_parent_point_indexes = no_patch_parents(&data);
    data.patch_u_halfvec_xyz = Some(Array2::from_shape_fn((5, 3), |(_, c)| [0.1, 0.0, 0.0][c]));
    data.patch_v_halfvec_xyz = Some(Array2::from_shape_fn((5, 3), |(_, c)| [0.0, 0.1, 0.0][c]));
    data.patch_bitmaps_y_x_rgba = Some(Array4::from_shape_fn((5, R, R, 4), |(p, y, x, c)| {
        (p * 31 + y * 7 + x * 3 + c) as u8
    }));
    data.reference_observations = Some(Array1::from_vec(vec![0, 1, 0, 0, 0]));
    data.patch_surface = Some(surface_for(&data));
    data
}

fn surface_for(data: &SfmrData) -> PatchSurfaceColumns {
    let mut heights = Array3::<i8>::zeros((5, R, R));
    for y in 0..R {
        for x in 0..R {
            heights[[0, y, x]] = (y as i8 * 16 - 20) + x as i8;
        }
    }
    for (y, x) in [(0, 0), (0, R - 1), (R - 1, 0), (R - 1, R - 1)] {
        heights[[0, y, x]] = PATCH_HEIGHT_EXCLUDED;
    }
    heights
        .index_axis_mut(ndarray::Axis(0), 1)
        .fill(PATCH_HEIGHT_EXCLUDED);
    let point_indexes = data.point_indexes.to_vec();
    let row_bytes = visibility_row_bytes(R).unwrap();
    let mut bits = Array2::<u8>::zeros((point_indexes.len(), row_bytes));
    for (j, &p) in point_indexes.iter().enumerate() {
        let mut row: Vec<bool> = heights
            .index_axis(ndarray::Axis(0), p as usize)
            .iter()
            .map(|&c| c != PATCH_HEIGHT_EXCLUDED)
            .collect();
        if p < 3 {
            row[1 + j % 3] = false;
        }
        for (b, byte) in pack_visibility_bits(&row).into_iter().enumerate() {
            bits[[j, b]] = byte;
        }
    }
    PatchSurfaceColumns {
        resolution: R,
        height_codes_y_x: heights,
        visibility_y_x_bits: bits,
        status: Array1::from_vec(vec![MEASURED, MEASURED, MEASURED, UNMEASURED, UNMEASURED]),
    }
}

const MEASURED: u8 = PatchSurfaceStatus::Measured.code();
const UNMEASURED: u8 = PatchSurfaceStatus::Unmeasured.code();

/// `m`, a `points3d/metadata.json`, without the status legend and the
/// height coding, which a file without the patch surface does not carry.
fn without_surface_legend_and_coding(m: &mut serde_json::Value) {
    let object = m.as_object_mut().unwrap();
    object.remove("patch_surface_status_names");
    object.remove("patch_height_coding");
}

fn written(data: &mut SfmrData, dir: &Path, name: &str) -> std::path::PathBuf {
    let path = dir.join(name);
    write_sfmr(&path, data).unwrap();
    path
}

#[test]
fn a_patch_surface_round_trips_and_verifies() {
    let tmp = tempfile::tempdir().unwrap();
    let mut data = surfaced_test_data();
    let expected = data.patch_surface.clone();
    let path = written(&mut data, tmp.path(), "surface.sfmr");

    let meta = read_points3d_metadata(&path);
    assert_eq!(meta["has_patch_surface"], serde_json::json!(true));
    assert_eq!(meta["patch_surface_resolution"], serde_json::json!(R));
    let loaded = read_sfmr(&path).unwrap();
    assert_eq!(loaded.patch_surface, expected);
    let surface = loaded.patch_surface.as_ref().unwrap();
    assert_eq!(
        (0..5).map(|p| surface.status_of(p)).collect::<Vec<_>>(),
        [
            Some(PatchSurfaceStatus::Measured),
            Some(PatchSurfaceStatus::Measured),
            Some(PatchSurfaceStatus::Measured),
            Some(PatchSurfaceStatus::Unmeasured),
            Some(PatchSurfaceStatus::Unmeasured),
        ]
    );
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));

    // Written again as it was read, the file is the same reconstruction.
    let mut again = read_sfmr(&path).unwrap();
    let path2 = written(&mut again, tmp.path(), "again.sfmr");
    assert_eq!(
        read_sfmr_content_hash(&path2).unwrap().content_xxh128,
        loaded.content_hash.content_xxh128
    );
}

#[test]
fn a_file_without_the_pair_writes_both_keys_and_reads_none() {
    let tmp = tempfile::tempdir().unwrap();
    let path = written(&mut make_test_data(), tmp.path(), "plain.sfmr");
    let meta = read_points3d_metadata(&path);
    assert_eq!(meta["has_patch_surface"], serde_json::json!(false));
    assert_eq!(meta["patch_surface_resolution"], serde_json::Value::Null);
    assert!(read_sfmr(&path).unwrap().patch_surface.is_none());
    assert!(!archive_names(&path)
        .iter()
        .any(|n| n.contains("patch_height_codes")
            || n.contains("patch_visibility")
            || n.contains("patch_surface_status")));
}

/// A surface whose every point is unmeasured is the same statement as no
/// surface, and a writer stores it as it is handed it all the same.
#[test]
fn default_rows_are_stored_as_handed() {
    let tmp = tempfile::tempdir().unwrap();
    let mut data = surfaced_test_data();
    let default = super::unmeasured_surface(&data, R).unwrap();
    assert!(default.height_codes_y_x.iter().all(|&c| c == 0));
    assert!(default.visibility_y_x_bits.iter().all(|&b| b == 0xFF));
    assert!(default.status.iter().all(|&s| s == UNMEASURED));
    data.patch_surface = Some(default.clone());
    let path = written(&mut data, tmp.path(), "default.sfmr");
    assert_eq!(read_sfmr(&path).unwrap().patch_surface, Some(default));
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));
    assert_eq!(
        PatchSurfaceColumns::default_rows(0, &[true; 5], &[0; 8]),
        None
    );
}

/// A measured point may hold the default rows, a flat patch that every
/// observation sees whole: it is written, read and verified as measured.
#[test]
fn a_measured_point_with_the_default_rows_round_trips_as_measured() {
    let tmp = tempfile::tempdir().unwrap();
    let mut data = surfaced_test_data();
    let mut surface = super::unmeasured_surface(&data, R).unwrap();
    surface.status[3] = MEASURED;
    data.patch_surface = Some(surface.clone());
    let path = written(&mut data, tmp.path(), "measured_default.sfmr");
    let loaded = read_sfmr(&path).unwrap().patch_surface.unwrap();
    assert_eq!(loaded, surface);
    assert_eq!(loaded.status_of(3), Some(PatchSurfaceStatus::Measured));
    assert_eq!(loaded.status_of(2), Some(PatchSurfaceStatus::Unmeasured));
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));
}

/// The status codes the format defines, and the refusal of every other code.
#[test]
fn a_status_code_converts_to_the_enum_or_is_refused() {
    assert_eq!(
        PatchSurfaceStatus::try_from(0),
        Ok(PatchSurfaceStatus::Unmeasured)
    );
    assert_eq!(
        PatchSurfaceStatus::try_from(1),
        Ok(PatchSurfaceStatus::Measured)
    );
    for code in 2..=u8::MAX {
        assert_eq!(PatchSurfaceStatus::from_code(code), None, "{code}");
        assert!(PatchSurfaceStatus::try_from(code)
            .unwrap_err()
            .contains(&format!("{code} is not")));
    }
    assert_eq!(PatchSurfaceStatus::Measured.code(), 1);
    assert_eq!(PatchSurfaceStatus::Unmeasured.code(), 0);
}

/// Handed unsorted tracks, the writer moves each visibility row with its
/// observation.
#[test]
fn the_sort_moves_each_visibility_row_with_its_observation() {
    let tmp = tempfile::tempdir().unwrap();
    let sorted = surfaced_test_data();
    let mut data = surfaced_test_data();
    let order = [7usize, 2, 0, 5, 1, 4, 6, 3];
    let pick_u32 = |a: &Array1<u32>| Array1::from_iter(order.iter().map(|&j| a[j]));
    data.point_indexes = pick_u32(&sorted.point_indexes);
    data.image_indexes = pick_u32(&sorted.image_indexes);
    data.feature_indexes = Some(pick_u32(sorted.feature_indexes.as_ref().unwrap()));
    data.keypoints_xy = Some(
        sorted
            .keypoints_xy
            .as_ref()
            .unwrap()
            .select(ndarray::Axis(0), &order),
    );
    let surface = data.patch_surface.as_mut().unwrap();
    surface.visibility_y_x_bits = sorted
        .patch_surface
        .as_ref()
        .unwrap()
        .visibility_y_x_bits
        .select(ndarray::Axis(0), &order);
    let path = written(&mut data, tmp.path(), "unsorted.sfmr");
    assert_eq!(
        read_sfmr(&path).unwrap().patch_surface,
        sorted.patch_surface
    );
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));
}

/// The three entries take their lexicographic slots: the stored section hashes
/// are the format's rule over the sorted entries, computed here rather than
/// by the writer, and each entry sorts where the spec says.
#[test]
fn the_entries_take_their_hash_slots() {
    let tmp = tempfile::tempdir().unwrap();
    let mut data = surfaced_test_data();
    data.observation_readings = Some(ObservationReadingColumns::from_rows(
        &vec![ObservationReading::NOT_MEASURED; 8],
        ObservationReadingOptions {
            resolution: R as u32,
            sampler: ReadingSampler::PerView,
            score_window: ReadingWindow::Uniform,
            score_window_sigma: None,
            max_radius: 3,
            flat_floor: 0.5,
            noise: 2.0,
            relative_tolerance: 0.05,
            anisotropic_threshold: None,
        },
    ));
    let path = written(&mut data, tmp.path(), "slots.sfmr");
    let entries = decompressed_entries(&path);
    let stored = read_sfmr_content_hash(&path).unwrap();
    assert_eq!(
        section_digest(&entries, "points3d/").map(format_hash),
        Some(stored.points3d_xxh128)
    );
    assert_eq!(
        section_digest(&entries, "tracks/").map(format_hash),
        Some(stored.tracks_xxh128)
    );
    let mut names = archive_names(&path);
    names.sort();
    let neighbours = |name: &str| {
        let i = names.iter().position(|n| n == name).unwrap();
        (names[i - 1].as_str(), names[i + 1].as_str())
    };
    assert_eq!(
        neighbours("points3d/patch_height_codes_y_x.5.4.4.int8.zst"),
        (
            "points3d/patch_bitmaps_y_x_rgba.5.4.4.4.uint8.zst",
            "points3d/patch_parent_point_indexes.5.uint32.zst"
        )
    );
    assert_eq!(
        neighbours("points3d/patch_surface_status.5.uint8.zst"),
        (
            "points3d/patch_parent_point_indexes.5.uint32.zst",
            "points3d/patch_u_halfvec_xyz.5.3.float32.zst"
        )
    );
    assert_eq!(
        neighbours("tracks/patch_visibility_y_x_bits.8.2.uint8.zst"),
        (
            "tracks/observation_counts.5.uint32.zst",
            "tracks/plain_bitmap_zncc_deficit.8.float16.zst"
        )
    );
}

/// One code, one status or one bit moves its section's hash and the content
/// hash, and leaves the other section's hash where it was.
#[test]
fn a_changed_code_or_bit_changes_the_hash() {
    let options = WriteOptions::default();
    let base = content_hash_of(&mut surfaced_test_data(), &options).unwrap();

    let mut code = surfaced_test_data();
    code.patch_surface.as_mut().unwrap().height_codes_y_x[[2, 1, 1]] = 1;
    let code = content_hash_of(&mut code, &options).unwrap();
    assert_ne!(code.points3d_xxh128, base.points3d_xxh128);
    assert_eq!(code.tracks_xxh128, base.tracks_xxh128);
    assert_ne!(code.content_xxh128, base.content_xxh128);

    // Point 4 measured, its rows the default.
    let mut status = surfaced_test_data();
    status.patch_surface.as_mut().unwrap().status[4] = MEASURED;
    let status = content_hash_of(&mut status, &options).unwrap();
    assert_ne!(status.points3d_xxh128, base.points3d_xxh128);
    assert_eq!(status.tracks_xxh128, base.tracks_xxh128);
    assert_ne!(status.content_xxh128, base.content_xxh128);

    // Observation 5, of measured point 2.
    let mut bit = surfaced_test_data();
    bit.patch_surface.as_mut().unwrap().visibility_y_x_bits[[5, 1]] ^= 0b0100;
    let bit = content_hash_of(&mut bit, &options).unwrap();
    assert_eq!(bit.points3d_xxh128, base.points3d_xxh128);
    assert_ne!(bit.tracks_xxh128, base.tracks_xxh128);
    assert_ne!(bit.content_xxh128, base.content_xxh128);
}

/// A version 16 or 17 file has no patch surface: it reads with none,
/// verifies, and is written back at the current version without one.
#[test]
fn version_16_and_17_files_read_without_the_patch_surface() {
    let tmp = tempfile::tempdir().unwrap();
    let mut data = surfaced_test_data();
    data.patch_surface = None;
    let current = written(&mut data, tmp.path(), "current.sfmr");
    for version in [16, 17] {
        let old = tmp.path().join(format!("v{version}.sfmr"));
        rewrite_as_version_before_patch_surface(&current, &old, version);
        assert!(!read_points3d_metadata(&old)
            .as_object()
            .unwrap()
            .contains_key("has_patch_surface"));
        let mut loaded = read_sfmr(&old).unwrap();
        assert_eq!(loaded.metadata.version, version);
        assert!(loaded.patch_surface.is_none());
        assert_eq!(verify_sfmr(&old).unwrap(), (true, vec![]));
        let out = written(&mut loaded, tmp.path(), &format!("from_v{version}.sfmr"));
        assert_eq!(
            read_sfmr_metadata(&out).unwrap().version,
            SFMR_FORMAT_VERSION
        );
        assert_eq!(
            read_points3d_metadata(&out)["has_patch_surface"],
            serde_json::json!(false)
        );
    }
}

/// Assert that `read_sfmr` refuses `path` with a message holding `expected`,
/// and that `verify_sfmr` reports one that does.
fn assert_refused(path: &Path, expected: &str) {
    match read_sfmr(path).map_err(|e| problem_in(e, path)).err() {
        Some(SfmrError::InvalidFormat(m)) => assert!(m.contains(expected), "{m}"),
        other => panic!("expected InvalidFormat with {expected:?}, got {other:?}"),
    }
    let (valid, errors) = verify_sfmr(path).unwrap();
    assert!(!valid, "{expected}");
    assert!(
        errors.iter().any(|e| e.contains(expected)),
        "expected {expected:?} in {errors:?}"
    );
}

/// A version 16 or 17 file that carries either key, even `false` and
/// `null`, or either entry is refused: no writer of those versions wrote
/// them. Every reader refuses the entries, which their names alone show.
#[test]
fn a_version_16_or_17_file_with_a_patch_surface_key_or_entry_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let mut data = surfaced_test_data();
    let surfaced = written(&mut data, dir, "surfaced.sfmr");
    data.patch_surface = None;
    let plain = written(&mut data, dir, "plain.sfmr");
    for version in [16u32, 17] {
        // The keys, at `false` and `null`.
        let keys = dir.join(format!("keys_v{version}.sfmr"));
        relabel_version(&plain, &keys, version.into());
        assert_refused(
            &keys,
            &format!(
                "version {version} .sfmr file must not carry points3d/metadata.json's \
                 has_patch_surface (introduced in version 18)"
            ),
        );
        // The resolution key alone.
        let resolution_only = dir.join(format!("resolution_v{version}.sfmr"));
        let mut entries =
            super::as_version_before_patch_surface(decompressed_entries(&plain), version);
        for (name, raw) in entries.iter_mut() {
            if name == "points3d/metadata.json.zst" {
                let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
                json["patch_surface_resolution"] = serde_json::Value::Null;
                *raw = serde_json::to_vec(&json).unwrap();
            }
        }
        write_restamped(&entries, &resolution_only);
        assert_refused(
            &resolution_only,
            "patch_surface_resolution (introduced in version 18)",
        );

        // The entries, with the keys left out.
        let with_entries = dir.join(format!("entries_v{version}.sfmr"));
        write_restamped(
            &super::as_version_before_patch_surface(decompressed_entries(&surfaced), version),
            &with_entries,
        );
        let expected = format!(
            "version {version} .sfmr file must not carry points3d/patch_height_codes_y_x.5.4.4.int8.zst \
             (introduced in version 18)"
        );
        assert_refused(&with_entries, &expected);
        for (reader, error) in super::every_reader_error(&with_entries) {
            match error.map(|e| problem_in(e, &with_entries)) {
                Some(SfmrError::InvalidFormat(m)) => {
                    assert!(m.contains(&expected), "{reader}: {m}")
                }
                other => panic!("{reader} gave {other:?}"),
            }
        }

        // The status entry alone, the keys and the other two entries left out.
        let status_only = dir.join(format!("status_v{version}.sfmr"));
        let entries: Vec<(String, Vec<u8>)> =
            super::as_version_before_patch_surface(decompressed_entries(&surfaced), version)
                .into_iter()
                .filter(|(name, _)| {
                    !name.starts_with("points3d/patch_height_codes_y_x.")
                        && !name.starts_with("tracks/patch_visibility_y_x_bits.")
                })
                .collect();
        write_restamped(&entries, &status_only);
        let expected = format!(
            "version {version} .sfmr file must not carry points3d/patch_surface_status.5.uint8.zst \
             (introduced in version 18)"
        );
        assert_refused(&status_only, &expected);
        for (reader, error) in super::every_reader_error(&status_only) {
            match error.map(|e| problem_in(e, &status_only)) {
                Some(SfmrError::InvalidFormat(m)) => {
                    assert!(m.contains(&expected), "{reader}: {m}")
                }
                other => panic!("{reader} gave {other:?}"),
            }
        }
    }
}

// === Validity ===

#[test]
fn the_writer_refuses_what_the_format_refuses() {
    let tmp = tempfile::tempdir().unwrap();
    let refused = |mut data: SfmrData, expected: &str| {
        let path = tmp.path().join("refused.sfmr");
        match write_sfmr(&path, &mut data).err() {
            Some(SfmrError::InvalidFormat(m)) => assert!(m.contains(expected), "{m}"),
            other => panic!("expected InvalidFormat with {expected:?}, got {other:?}"),
        }
        assert!(!path.exists());
    };

    // The patch surface requires the patch frame.
    let mut data = surfaced_test_data();
    data.patch_parent_point_indexes = None;
    data.patch_u_halfvec_xyz = None;
    data.patch_v_halfvec_xyz = None;
    data.patch_bitmaps_y_x_rgba = None;
    data.reference_observations = None;
    refused(
        data,
        "the patch surface (has_patch_surface) requires the patch frame",
    );

    // The shapes.
    let mut data = surfaced_test_data();
    data.patch_surface.as_mut().unwrap().height_codes_y_x = Array3::zeros((4, R, R));
    refused(
        data,
        "points3d/patch_height_codes_y_x has shape [4, 4, 4], not [5, 4, 4]",
    );
    let mut data = surfaced_test_data();
    data.patch_surface.as_mut().unwrap().visibility_y_x_bits = Array2::zeros((8, 3));
    refused(
        data,
        "tracks/patch_visibility_y_x_bits has shape [8, 3], not [8, 2]",
    );
    let mut data = surfaced_test_data();
    data.patch_surface.as_mut().unwrap().status = Array1::zeros(4);
    refused(data, "points3d/patch_surface_status has shape [4], not [5]");
    let mut data = surfaced_test_data();
    data.patch_surface = Some(PatchSurfaceColumns {
        resolution: 0,
        height_codes_y_x: Array3::zeros((5, 0, 0)),
        visibility_y_x_bits: Array2::zeros((8, 0)),
        status: Array1::zeros(5),
    });
    data.patch_bitmaps_y_x_rgba = None;
    refused(data, "resolution is 0, not a positive integer");

    // The resolution is the bitmaps'.
    let mut data = surfaced_test_data();
    data.patch_surface = super::unmeasured_surface(&data, 3);
    refused(
        data,
        "patch_surface_resolution 3 differs from patch_bitmap_resolution 4",
    );

    for (edit, expected) in validity_edits() {
        let mut data = surfaced_test_data();
        edit(
            data.patch_surface.as_mut().unwrap(),
            &mut data.positions_xyzw,
        );
        refused(data, expected);
    }
}

/// An edit to a patch surface, with the message its refusal holds.
type RowEdit = (fn(&mut PatchSurfaceColumns), &'static str);

type ValidityEdit = (fn(&mut PatchSurfaceColumns, &mut Array2<f64>), &'static str);

/// The edits to [`surfaced_test_data`]'s columns that break the rules on the
/// rows, each with the message its refusal holds.
fn validity_edits() -> Vec<ValidityEdit> {
    vec![
        // Observation 0 belongs to point 0, which excludes texel (0, 0).
        (
            |s, _| s.visibility_y_x_bits[[0, 0]] |= 0b0001,
            "row 0 is 1 at texel (0, 0), which point 0 excludes",
        ),
        // Observation 2 belongs to point 1, which excludes every texel.
        (
            |s, _| s.visibility_y_x_bits[[2, 1]] |= 0b1000_0000,
            "row 2 is 1 at texel (3, 3), which point 1 excludes",
        ),
        // Point 2 keeps texels off the centre and none of the four around it.
        (
            |s, _| {
                for (y, x) in centre_texels(R) {
                    s.height_codes_y_x[[2, y, x]] = PATCH_HEIGHT_EXCLUDED;
                }
                for j in [5] {
                    let mut row = unpack_visibility_bits(
                        s.visibility_y_x_bits.row(j).as_slice().unwrap(),
                        R * R,
                    );
                    for (y, x) in centre_texels(R) {
                        row[y * R + x] = false;
                    }
                    for (b, byte) in pack_visibility_bits(&row).into_iter().enumerate() {
                        s.visibility_y_x_bits[[j, b]] = byte;
                    }
                }
            },
            "point 2 has included texels and no included centre texel",
        ),
        // Point 3 at infinity, measured and holding a height.
        (
            |s, positions| {
                positions[[3, 3]] = 0.0;
                s.status[3] = MEASURED;
                s.height_codes_y_x[[3, 0, 2]] = 5;
            },
            "point 3 is at infinity and holds 5 at texel (0, 2)",
        ),
        // A status code the format does not define.
        (
            |s, _| s.status[0] = 2,
            "points3d/patch_surface_status point 0 is 2",
        ),
        // Unmeasured point 3 holding a code other than 0.
        (
            |s, _| s.height_codes_y_x[[3, 1, 1]] = 4,
            "point 3 is unmeasured and holds 4 at texel (1, 1)",
        ),
        // Unmeasured point 4 excluding a texel, its observation's bit there 0.
        (
            |s, _| {
                s.height_codes_y_x[[4, 0, 0]] = PATCH_HEIGHT_EXCLUDED;
                s.visibility_y_x_bits[[7, 0]] &= !0b0001;
            },
            "point 4 is unmeasured and holds -128 at texel (0, 0)",
        ),
        // Observation 6 of unmeasured point 3 with a bit 0.
        (
            |s, _| s.visibility_y_x_bits[[6, 0]] &= !0b0010,
            "row 6 is 0 at texel (0, 1), and point 3 is unmeasured",
        ),
    ]
}

#[test]
fn a_padding_bit_is_refused_by_the_writer_the_reader_and_the_verifier() {
    // R = 3 leaves seven padding bits a row; without bitmaps, which would
    // fix R at their 4.
    let tmp = tempfile::tempdir().unwrap();
    let mut data = surfaced_test_data();
    data.patch_bitmaps_y_x_rgba = None;
    data.patch_surface = super::unmeasured_surface(&data, 3);
    let path = written(&mut data, tmp.path(), "r3.sfmr");
    assert_eq!(read_sfmr(&path).unwrap().patch_surface, data.patch_surface);
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));

    let expected = "row 4 sets padding bit 10, past the 9 texels";
    let mut padded = data.patch_surface.clone().unwrap();
    padded.visibility_y_x_bits[[4, 1]] |= 0b0100;
    let mut refused = surfaced_test_data();
    refused.patch_bitmaps_y_x_rgba = None;
    refused.patch_surface = Some(padded);
    match write_sfmr(&tmp.path().join("refused.sfmr"), &mut refused).err() {
        Some(SfmrError::InvalidFormat(m)) => assert!(m.contains(expected), "{m}"),
        other => panic!("{other:?}"),
    }

    let bad = tmp.path().join("padded.sfmr");
    rewrite_entries(&path, &bad, |name, raw| {
        name.starts_with("tracks/patch_visibility_y_x_bits.")
            .then(|| {
                let mut raw = raw.to_vec();
                raw[4 * 2 + 1] |= 0b0100;
                raw
            })
    });
    assert_refused(&bad, expected);
}

#[test]
fn the_reader_and_the_verifier_refuse_rows_that_break_a_rule() {
    let tmp = tempfile::tempdir().unwrap();
    let path = written(&mut surfaced_test_data(), tmp.path(), "good.sfmr");
    for (k, (edit, expected)) in validity_edits().into_iter().enumerate() {
        let mut data = surfaced_test_data();
        let mut surface = data.patch_surface.clone().unwrap();
        edit(&mut surface, &mut data.positions_xyzw);
        let positions: Vec<u8> = data
            .positions_xyzw
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let heights: Vec<u8> = surface.height_codes_y_x.iter().map(|&c| c as u8).collect();
        let bits: Vec<u8> = surface.visibility_y_x_bits.iter().copied().collect();
        let status = surface.status.to_vec();
        let bad = tmp.path().join(format!("bad{k}.sfmr"));
        rewrite_entries(&path, &bad, |name, _| {
            if name.starts_with("points3d/patch_height_codes_y_x.") {
                Some(heights.clone())
            } else if name.starts_with("points3d/patch_surface_status.") {
                Some(status.clone())
            } else if name.starts_with("tracks/patch_visibility_y_x_bits.") {
                Some(bits.clone())
            } else if name.starts_with("points3d/positions_xyzw.") {
                Some(positions.clone())
            } else {
                None
            }
        });
        assert_refused(&bad, expected);
    }
}

/// The keys and the entries: the flag without the frame, an entry missing or
/// unflagged, a resolution that is not a positive integer or disagrees with
/// an entry's name or with the bitmaps', and a flag that is not a boolean.
#[test]
fn the_reader_and_the_verifier_refuse_keys_and_entries_that_disagree() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    let mut data = surfaced_test_data();
    let path = written(&mut data, dir, "good.sfmr");
    let heights_name = "points3d/patch_height_codes_y_x.5.4.4.int8.zst";
    let status_name = "points3d/patch_surface_status.5.uint8.zst";
    let bits_name = "tracks/patch_visibility_y_x_bits.8.2.uint8.zst";
    let n = std::cell::Cell::new(0);
    let next = || {
        n.set(n.get() + 1);
        dir.join(format!("bad{}.sfmr", n.get()))
    };

    // The flag without the frame (and without the bitmaps, which require the
    // frame too and are reported first).
    let bad = next();
    rewrite_points3d_metadata(&path, &bad, |m| {
        m["has_uv_frames"] = false.into();
        m["has_patch_bitmaps"] = false.into();
        m["patch_bitmap_resolution"] = serde_json::Value::Null;
    });
    assert_refused(
        &bad,
        "the patch surface (has_patch_surface) requires the patch frame",
    );

    // A flag that is not a boolean.
    let bad = next();
    rewrite_points3d_metadata(&path, &bad, |m| m["has_patch_surface"] = "yes".into());
    assert_refused(&bad, "has_patch_surface is \"yes\", not a boolean");

    // Flag `true`, an entry missing: each of the three, so every two of the
    // three are refused.
    for missing in [heights_name, status_name, bits_name] {
        let bad = next();
        rewrite_renaming(&path, &bad, |name, raw| {
            (name == missing).then(|| (format!("unrelated/{name}"), raw.to_vec()))
        });
        assert_refused(
            &bad,
            &format!(
                "points3d/metadata.json sets has_patch_surface, and the file holds no {missing}"
            ),
        );
    }

    // Flag `false` (resolution `null`), an entry present.
    let bad = next();
    rewrite_points3d_metadata(&path, &bad, |m| {
        m["has_patch_surface"] = false.into();
        m["patch_surface_resolution"] = serde_json::Value::Null;
        without_surface_legend_and_coding(m);
    });
    assert_refused(
        &bad,
        &format!(
            "{heights_name} is present, and points3d/metadata.json does not set has_patch_surface"
        ),
    );

    // Flag `false`, a resolution that is not `null`.
    let bad = next();
    rewrite_points3d_metadata(&path, &bad, |m| m["has_patch_surface"] = false.into());
    assert_refused(
        &bad,
        "patch_surface_resolution is 4 without has_patch_surface",
    );

    // Flag `true`, a resolution that is not a positive integer.
    for value in [
        serde_json::json!(0),
        serde_json::json!(-4),
        serde_json::json!(2.5),
        serde_json::json!("4"),
        serde_json::Value::Null,
    ] {
        let bad = next();
        rewrite_points3d_metadata(&path, &bad, |m| {
            m["patch_surface_resolution"] = value.clone()
        });
        assert_refused(
            &bad,
            "sets has_patch_surface, and its patch_surface_resolution is",
        );
    }

    // A resolution that differs from the R of the height entry's name.
    let bad = next();
    rewrite_points3d_metadata(&path, &bad, |m| m["patch_surface_resolution"] = 5.into());
    assert_refused(
        &bad,
        &format!("{heights_name} does not match the 5 points and the patch_surface_resolution 5"),
    );

    // A status entry whose N is not the point count.
    let bad = next();
    rewrite_renaming(&path, &bad, |name, raw| {
        (name == status_name).then(|| {
            (
                "points3d/patch_surface_status.6.uint8.zst".to_string(),
                [raw, &[0u8][..]].concat(),
            )
        })
    });
    assert_refused(
        &bad,
        "points3d/patch_surface_status.6.uint8.zst does not match the 5 points",
    );
    // Reported once, by the patch surface's entry check, and not again by
    // the rule that each defined entry has the name its metadata gives.
    let (_, errors) = verify_sfmr(&bad).unwrap();
    assert_eq!(
        errors
            .iter()
            .filter(|e| e.contains("points3d/patch_surface_status.6.uint8.zst"))
            .count(),
        1,
        "{errors:?}"
    );

    // Flag `false`, only the status entry present.
    let bad = next();
    let staged = next();
    rewrite_renaming(&path, &staged, |name, raw| {
        (name == heights_name || name == bits_name)
            .then(|| (format!("unrelated/{name}"), raw.to_vec()))
    });
    rewrite_points3d_metadata(&staged, &bad, |m| {
        m["has_patch_surface"] = false.into();
        m["patch_surface_resolution"] = serde_json::Value::Null;
        without_surface_legend_and_coding(m);
    });
    assert_refused(
        &bad,
        &format!(
            "{status_name} is present, and points3d/metadata.json does not set has_patch_surface"
        ),
    );

    // A visibility entry whose B is not ⌈R² / 8⌉.
    let bad = next();
    rewrite_renaming(&path, &bad, |name, raw| {
        (name == bits_name).then(|| {
            (
                "tracks/patch_visibility_y_x_bits.8.3.uint8.zst".to_string(),
                [raw, &[0u8; 8][..]].concat(),
            )
        })
    });
    assert_refused(
        &bad,
        "tracks/patch_visibility_y_x_bits.8.3.uint8.zst does not match the 8 observations and the \
         2 bytes a row of 4 × 4 bits takes",
    );

    // With bitmaps, a resolution that differs from patch_bitmap_resolution:
    // the bitmaps restated at R = 2.
    let bad = next();
    let staged = next();
    rewrite_renaming(&path, &staged, |name, _| {
        name.starts_with("points3d/patch_bitmaps_y_x_rgba.")
            .then(|| {
                (
                    "points3d/patch_bitmaps_y_x_rgba.5.2.2.4.uint8.zst".to_string(),
                    vec![7u8; 5 * 2 * 2 * 4],
                )
            })
    });
    rewrite_points3d_metadata(&staged, &bad, |m| m["patch_bitmap_resolution"] = 2.into());
    assert_eq!(read_points3d_metadata(&bad)["patch_surface_resolution"], 4);
    assert_refused(
        &bad,
        "patch_surface_resolution 4 differs from patch_bitmap_resolution 2",
    );
}

/// The default of a point with a patch surface, finite or at infinity, is
/// every texel included at height `0` and every bit `1`; a point with no
/// patch surface, and its observations, get zero rows.
#[test]
fn default_rows_give_zero_rows_to_points_with_no_patch_surface() {
    // Point 1 has no patch surface; point 2 is at infinity with one.
    let default =
        PatchSurfaceColumns::default_rows(3, &[true, false, true], &[0, 1, 1, 2]).unwrap();
    assert_eq!(default.resolution, 3);
    assert!(default.height_codes_y_x.iter().all(|&c| c == 0));
    assert_eq!(default.height_codes_y_x.shape(), [3, 3, 3]);
    let rows: Vec<Vec<u8>> = default
        .visibility_y_x_bits
        .rows()
        .into_iter()
        .map(|r| r.to_vec())
        .collect();
    assert_eq!(
        rows,
        vec![vec![0xFF, 0x01], vec![0, 0], vec![0, 0], vec![0xFF, 0x01]]
    );
    // An observation of a point past the list has no default.
    assert_eq!(PatchSurfaceColumns::default_rows(3, &[true], &[1]), None);

    // In a file: point 1 with no patch surface, point 3 at infinity with one.
    let tmp = tempfile::tempdir().unwrap();
    let mut data = surfaced_test_data();
    data.patch_u_halfvec_xyz
        .as_mut()
        .unwrap()
        .row_mut(1)
        .fill(0.0);
    data.positions_xyzw[[3, 3]] = 0.0;
    let surface = super::unmeasured_surface(&data, R).unwrap();
    // Point 1's observations are 2, 3 and 4.
    for j in 0..8 {
        let expect = if (2..=4).contains(&j) { 0 } else { 0xFF };
        assert!(
            surface
                .visibility_y_x_bits
                .row(j)
                .iter()
                .all(|&b| b == expect),
            "{j}"
        );
    }
    data.patch_surface = Some(surface.clone());
    let path = written(&mut data, tmp.path(), "mixed.sfmr");
    assert_eq!(read_sfmr(&path).unwrap().patch_surface, Some(surface));
    assert_eq!(verify_sfmr(&path).unwrap(), (true, vec![]));
}

/// A size that does not fit a `usize` gives no default rather than a panic.
#[test]
fn default_rows_refuse_sizes_that_overflow() {
    // r² overflows.
    assert_eq!(
        PatchSurfaceColumns::default_rows(1 << 32, &[true], &[]),
        None
    );
    // N · r² overflows: r² = 2⁶², four points.
    assert_eq!(
        PatchSurfaceColumns::default_rows(1 << 31, &[true; 4], &[]),
        None
    );
    // M · ⌈r² / 8⌉ overflows: 2⁵⁹ bytes a row, 32 observations.
    assert_eq!(
        PatchSurfaceColumns::default_rows(1 << 31, &[true], &[0; 32]),
        None
    );
}

/// The frames of point 2 that give it no patch surface, each with what the
/// refusals say of it: no patch at all (a zero `u`), and a stored patch whose
/// frame is degenerate, with `v` zero or parallel to `u`.
const NO_SURFACE_FRAMES: [([f32; 3], [f32; 3]); 3] = [
    ([0.0, 0.0, 0.0], [0.0, 0.1, 0.0]),
    ([0.1, 0.0, 0.0], [0.0, 0.0, 0.0]),
    ([0.1, 0.0, 0.0], [0.3, 0.0, 0.0]),
];

/// The rows of a point with no patch surface, and of its observations, are
/// zero, whether it stores no patch or its patch frame is degenerate: a height
/// code or a bit there is refused by the writer, the reader and the verifier,
/// the same file with zero rows is accepted, and `default_rows` and
/// `points_with_a_patch_surface` give the point no patch surface.
#[test]
fn a_point_with_no_patch_surface_stores_zero_rows() {
    let tmp = tempfile::tempdir().unwrap();
    for (f, (u2, v2)) in NO_SURFACE_FRAMES.into_iter().enumerate() {
        // Point 2's frame is (u2, v2); its one observation is observation 5.
        let make = || {
            let mut data = surfaced_test_data();
            for (frame, value) in [
                (data.patch_u_halfvec_xyz.as_mut().unwrap(), u2),
                (data.patch_v_halfvec_xyz.as_mut().unwrap(), v2),
            ] {
                frame
                    .row_mut(2)
                    .assign(&ndarray::ArrayView1::from(&value[..]));
            }
            let mut surface = surface_for(&data);
            surface
                .height_codes_y_x
                .index_axis_mut(ndarray::Axis(0), 2)
                .fill(0);
            surface.visibility_y_x_bits.row_mut(5).fill(0);
            surface.status[2] = UNMEASURED;
            data.patch_surface = Some(surface);
            data
        };
        let data = make();
        let has_patch = points_with_a_patch_surface(
            data.patch_u_halfvec_xyz
                .as_ref()
                .unwrap()
                .as_slice()
                .unwrap(),
            data.patch_v_halfvec_xyz
                .as_ref()
                .unwrap()
                .as_slice()
                .unwrap(),
        )
        .unwrap();
        assert_eq!(has_patch, vec![true, true, false, true, true], "{f}");
        let default = super::unmeasured_surface(&data, R).unwrap();
        assert!(
            default.visibility_y_x_bits.row(5).iter().all(|&b| b == 0),
            "{f}"
        );
        assert!(
            default
                .visibility_y_x_bits
                .row(6)
                .iter()
                .all(|&b| b == 0xFF),
            "{f}"
        );

        let good = written(&mut make(), tmp.path(), &format!("good{f}.sfmr"));
        assert_eq!(verify_sfmr(&good).unwrap(), (true, vec![]), "{f}");

        let cases: [RowEdit; 3] = [
            (
                |s| s.height_codes_y_x[[2, 1, 1]] = 3,
                "point 2 has no patch surface (a zero u or a degenerate patch frame) and \
                 holds 3 at texel (1, 1)",
            ),
            (
                |s| s.visibility_y_x_bits[[5, 0]] |= 0b0001,
                "row 5 is 1 at texel (0, 0), and point 2 has no patch surface",
            ),
            (
                |s| s.status[2] = MEASURED,
                "point 2 is measured and the point has no patch surface",
            ),
        ];
        for (k, (edit, expected)) in cases.into_iter().enumerate() {
            let mut bad_data = make();
            edit(bad_data.patch_surface.as_mut().unwrap());
            let path = tmp.path().join(format!("refused{f}_{k}.sfmr"));
            match write_sfmr(&path, &mut bad_data).err() {
                Some(SfmrError::InvalidFormat(m)) => assert!(m.contains(expected), "{f}: {m}"),
                other => panic!("{f}: expected InvalidFormat with {expected:?}, got {other:?}"),
            }
            let surface = bad_data.patch_surface.as_ref().unwrap();
            let heights: Vec<u8> = surface.height_codes_y_x.iter().map(|&c| c as u8).collect();
            let bits: Vec<u8> = surface.visibility_y_x_bits.iter().copied().collect();
            let status = surface.status.to_vec();
            let bad = tmp.path().join(format!("bad{f}_{k}.sfmr"));
            rewrite_entries(&good, &bad, |name, _| {
                if name.starts_with("points3d/patch_height_codes_y_x.") {
                    Some(heights.clone())
                } else if name.starts_with("points3d/patch_surface_status.") {
                    Some(status.clone())
                } else if name.starts_with("tracks/patch_visibility_y_x_bits.") {
                    Some(bits.clone())
                } else {
                    None
                }
            });
            assert_refused(&bad, expected);
        }
    }
}

/// With a patch frame entry of the wrong length, the verifier reports the
/// frame's length and does not read the rows as those of points with no patch
/// surface.
#[test]
fn a_frame_of_the_wrong_length_is_not_read_as_points_with_no_patch_surface() {
    let tmp = tempfile::tempdir().unwrap();
    let good = written(&mut surfaced_test_data(), tmp.path(), "good.sfmr");
    let bad = tmp.path().join("short_frame.sfmr");
    rewrite_entries(&good, &bad, |name, raw| {
        name.starts_with("points3d/patch_v_halfvec_xyz.")
            .then(|| raw[..raw.len() - 12].to_vec())
    });
    let (valid, errors) = verify_sfmr(&bad).unwrap();
    assert!(!valid);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("the patch frame does not hold 5 rows of u and v")),
        "{errors:?}"
    );
    assert!(
        !errors.iter().any(|e| e.contains("has no patch surface")),
        "{errors:?}"
    );
}

/// A file with a short patch frame and a patch surface whose resolution
/// differs from the bitmaps' fails verification for both: the normals check
/// reports the frame's length, and the patch surface's check the resolution.
#[test]
fn a_short_frame_and_a_resolution_mismatch_are_both_reported() {
    let tmp = tempfile::tempdir().unwrap();
    let good = written(&mut surfaced_test_data(), tmp.path(), "good.sfmr");
    // The bitmaps restated at R = 2, and v one row short.
    let staged = tmp.path().join("staged.sfmr");
    rewrite_renaming(&good, &staged, |name, raw| {
        if name.starts_with("points3d/patch_bitmaps_y_x_rgba.") {
            Some((
                "points3d/patch_bitmaps_y_x_rgba.5.2.2.4.uint8.zst".to_string(),
                vec![7u8; 5 * 2 * 2 * 4],
            ))
        } else if name.starts_with("points3d/patch_v_halfvec_xyz.") {
            Some((name.to_string(), raw[..raw.len() - 12].to_vec()))
        } else {
            None
        }
    });
    let bad = tmp.path().join("both.sfmr");
    rewrite_points3d_metadata(&staged, &bad, |m| m["patch_bitmap_resolution"] = 2.into());
    let (valid, errors) = verify_sfmr(&bad).unwrap();
    assert!(!valid);
    for expected in [
        "the patch frame or the positions do not hold 5 rows",
        "patch_surface_resolution 4 differs from patch_bitmap_resolution 2",
    ] {
        assert!(
            errors.iter().any(|e| e.contains(expected)),
            "expected {expected:?} in {errors:?}"
        );
    }
    assert!(
        !errors.iter().any(|e| e.contains("has no patch surface")),
        "{errors:?}"
    );
}

// === The status legend and the codings ===

/// Copy `src` to `dst` with `tracks/metadata.json` passed through `edit`.
fn rewrite_tracks_metadata(src: &Path, dst: &Path, edit: impl Fn(&mut serde_json::Value)) {
    rewrite_entries(src, dst, |name, raw| {
        (name == "tracks/metadata.json.zst").then(|| {
            let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
            edit(&mut json);
            serde_json::to_vec(&json).unwrap()
        })
    });
}

/// A written file states the canonical status legend, the height coding and
/// the visibility coding, verbatim; a file without the patch surface states
/// none of them.
#[test]
fn a_written_file_states_the_legend_and_the_codings() {
    let tmp = tempfile::tempdir().unwrap();
    let path = written(&mut surfaced_test_data(), tmp.path(), "surface.sfmr");
    let points3d = read_points3d_metadata(&path);
    assert_eq!(
        points3d["patch_surface_status_names"],
        serde_json::json!(["unmeasured", "measured"])
    );
    assert_eq!(
        points3d["patch_height_coding"],
        serde_json::json!({
            "excluded_code": -128,
            "excluded": "a texel holding excluded_code is not part of the patch and has no height",
            "formula": "height = code * (32 + abs(code)) / 20193 as a real number, \
                        for each code from -127 to 127",
            "unit": "patch half-extents sqrt(|cross(u, v)|), measured from the flat patch \
                     square along the patch normal normalize(cross(u, v)), where u and v are \
                     the point's rows of patch_u_halfvec_xyz and patch_v_halfvec_xyz",
        })
    );
    let tracks = super::read_json_entry_of(&path, "tracks/metadata.json.zst");
    assert_eq!(
        tracks["patch_visibility_coding"],
        serde_json::json!({
            "bit_index": "bit i of an observation's row is texel (y, x) of its point's \
                          patch, i = y * patch_surface_resolution + x",
            "bit_order": "bit i is bit (i mod 8) of byte floor(i / 8) of the row, \
                          bit 0 the least significant",
            "padding": "the bits of the last byte of a row after the last texel are 0",
            "meaning": "1 where the observation's photograph shows the patch's surface at the \
                        texel, 0 elsewhere and at every excluded texel",
        })
    );

    let plain = written(&mut make_test_data(), tmp.path(), "plain.sfmr");
    let points3d = read_points3d_metadata(&plain);
    for key in ["patch_surface_status_names", "patch_height_coding"] {
        assert!(points3d.get(key).is_none(), "{key}");
    }
    let tracks = super::read_json_entry_of(&plain, "tracks/metadata.json.zst");
    assert!(tracks.get("patch_visibility_coding").is_none());
}

/// A file may list the statuses in any order, or only those it uses: every
/// code is resolved through its own legend onto the canonical numbering.
#[test]
fn the_status_codes_are_read_through_the_file_s_legend() {
    let tmp = tempfile::tempdir().unwrap();
    let mut data = surfaced_test_data();
    let expected = data.patch_surface.clone().unwrap();
    let good = written(&mut data, tmp.path(), "good.sfmr");

    // Reordered: every stored code swapped, the legend reversed.
    let with_legend = |src: &Path, dst: &Path, legend: serde_json::Value, swap: bool| {
        let mut entries = decompressed_entries(src);
        for (name, raw) in entries.iter_mut() {
            if swap && name.starts_with("points3d/patch_surface_status.") {
                *raw = raw.iter().map(|&c| 1 - c).collect();
            } else if name == "points3d/metadata.json.zst" {
                let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
                json["patch_surface_status_names"] = legend.clone();
                *raw = serde_json::to_vec(&json).unwrap();
            }
        }
        write_restamped(&entries, dst);
    };
    let reordered = tmp.path().join("reordered.sfmr");
    with_legend(
        &good,
        &reordered,
        serde_json::json!(["measured", "unmeasured"]),
        true,
    );
    assert_eq!(read_sfmr(&reordered).unwrap().patch_surface, Some(expected));
    assert_eq!(verify_sfmr(&reordered).unwrap(), (true, vec![]));

    // A legend of only the status every point has.
    let mut all_unmeasured = surfaced_test_data();
    all_unmeasured.patch_surface = super::unmeasured_surface(&all_unmeasured, R);
    let expected = all_unmeasured.patch_surface.clone();
    let full = written(&mut all_unmeasured, tmp.path(), "unmeasured.sfmr");
    let subset = tmp.path().join("subset.sfmr");
    with_legend(&full, &subset, serde_json::json!(["unmeasured"]), false);
    assert_eq!(read_sfmr(&subset).unwrap().patch_surface, expected);
    assert_eq!(verify_sfmr(&subset).unwrap(), (true, vec![]));
}

/// The legend's refusals: an undefined name, a repeat, an empty list, a
/// value that is not a list of names, a code past the legend's end, and a
/// legend missing beside the patch surface or present without it.
#[test]
fn a_legend_that_cannot_explain_the_codes_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let good = written(&mut surfaced_test_data(), tmp.path(), "good.sfmr");
    let n = std::cell::Cell::new(0);
    let next = || {
        n.set(n.get() + 1);
        tmp.path().join(format!("bad{}.sfmr", n.get()))
    };
    for (legend, expected) in [
        (
            serde_json::json!(["unmeasured", "guessed"]),
            "patch_surface_status_names[1] is \"guessed\", not one of",
        ),
        (
            serde_json::json!(["measured", "measured"]),
            "patch_surface_status_names[1] repeats \"measured\"",
        ),
        (serde_json::json!([]), "patch_surface_status_names is empty"),
        (
            serde_json::json!("unmeasured"),
            "patch_surface_status_names is \"unmeasured\", not a list of names",
        ),
        // Points 0 to 2 store code 1, past a one-name legend.
        (
            serde_json::json!(["unmeasured"]),
            "points3d/patch_surface_status point 0 is 1, past the 1 names its legend gives",
        ),
    ] {
        let bad = next();
        rewrite_points3d_metadata(&good, &bad, |m| {
            m["patch_surface_status_names"] = legend.clone()
        });
        assert_refused(&bad, expected);
    }

    let bad = next();
    rewrite_points3d_metadata(&good, &bad, |m| {
        m.as_object_mut()
            .unwrap()
            .remove("patch_surface_status_names");
    });
    assert_refused(&bad, "carries no patch_surface_status_names");

    // Present in a file without the patch surface.
    let plain = written(&mut make_test_data(), tmp.path(), "plain.sfmr");
    let bad = next();
    rewrite_points3d_metadata(&plain, &bad, |m| {
        m["patch_surface_status_names"] = serde_json::json!(PatchSurfaceStatus::NAMES)
    });
    assert_refused(
        &bad,
        "patch_surface_status_names is present, and points3d/metadata.json does not set \
         has_patch_surface",
    );
}

/// The coding objects are checked documentation: each key of each object
/// changed, missing or joined by an extra key is refused by the reader and
/// the verifier, as is an object missing beside the patch surface or present
/// without it.
#[test]
fn the_codings_must_be_exactly_the_format_s() {
    let tmp = tempfile::tempdir().unwrap();
    let good = written(&mut surfaced_test_data(), tmp.path(), "good.sfmr");
    let plain = written(&mut make_test_data(), tmp.path(), "plain.sfmr");
    let n = std::cell::Cell::new(0);
    let next = || {
        n.set(n.get() + 1);
        tmp.path().join(format!("bad{}.sfmr", n.get()))
    };
    let cases = [
        (
            "points3d/metadata.json",
            "patch_height_coding",
            crate::patch_surface::patch_height_coding(),
        ),
        (
            "tracks/metadata.json",
            "patch_visibility_coding",
            crate::patch_surface::patch_visibility_coding(),
        ),
    ];
    for (section, key, expected) in cases {
        let rewrite = |src: &Path, dst: &Path, edit: &dyn Fn(&mut serde_json::Value)| {
            if section == "tracks/metadata.json" {
                rewrite_tracks_metadata(src, dst, edit)
            } else {
                rewrite_points3d_metadata(src, dst, edit)
            }
        };
        for field in expected.as_object().unwrap().keys() {
            // Changed: a string gets a trailing space, the code another code.
            let bad = next();
            rewrite(&good, &bad, &|m| {
                let value = &mut m[key][field.as_str()];
                *value = match value {
                    serde_json::Value::String(s) => format!("{s} ").into(),
                    _ => (-127).into(),
                };
            });
            assert_refused(&bad, &format!("{section}'s {key}.{field} is"));
            // Missing.
            let bad = next();
            rewrite(&good, &bad, &|m| {
                m[key].as_object_mut().unwrap().remove(field.as_str());
            });
            assert_refused(&bad, &format!("{section}'s {key} has no {field}"));
        }
        // An extra key.
        let bad = next();
        rewrite(&good, &bad, &|m| m[key]["version"] = 2.into());
        assert_refused(
            &bad,
            &format!("{section}'s {key} has the key version, which the format does not define"),
        );
        // Not an object, and missing.
        let bad = next();
        rewrite(&good, &bad, &|m| m[key] = "see the spec".into());
        assert_refused(
            &bad,
            &format!("{section}'s {key} is \"see the spec\", not an object"),
        );
        let bad = next();
        rewrite(&good, &bad, &|m| {
            m.as_object_mut().unwrap().remove(key);
        });
        assert_refused(
            &bad,
            &format!("{section} sets the patch surface and carries no {key}"),
        );
        // Present without the patch surface.
        let bad = next();
        rewrite(&plain, &bad, &|m| m[key] = expected.clone());
        assert_refused(&bad, &format!("{key} is present"));
    }
}

/// A version 16 or 17 file that carries the legend or either coding is
/// refused, as one that carries the other patch surface keys is.
#[test]
fn a_version_16_or_17_file_with_the_legend_or_a_coding_is_refused() {
    let tmp = tempfile::tempdir().unwrap();
    let plain = written(&mut make_test_data(), tmp.path(), "plain.sfmr");
    for version in [16u32, 17] {
        for (entry, key, value) in [
            (
                "points3d/metadata.json.zst",
                "patch_surface_status_names",
                serde_json::json!(PatchSurfaceStatus::NAMES),
            ),
            (
                "points3d/metadata.json.zst",
                "patch_height_coding",
                crate::patch_surface::patch_height_coding(),
            ),
            (
                "tracks/metadata.json.zst",
                "patch_visibility_coding",
                crate::patch_surface::patch_visibility_coding(),
            ),
        ] {
            let mut entries =
                super::as_version_before_patch_surface(decompressed_entries(&plain), version);
            for (name, raw) in entries.iter_mut() {
                if name == entry {
                    let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
                    json[key] = value.clone();
                    *raw = serde_json::to_vec(&json).unwrap();
                }
            }
            let bad = tmp.path().join(format!("{key}_v{version}.sfmr"));
            write_restamped(&entries, &bad);
            assert_refused(
                &bad,
                &format!("version {version} .sfmr file must not carry"),
            );
            assert_refused(&bad, &format!("{key} (introduced in version 18)"));
        }
    }
}

/// A refused legend or coding is reported once, by the verifier as the only
/// error, and the file is still read as one that holds a patch surface: no
/// line says its flag is unset or its entries are unflagged, and its hashes,
/// restamped here, agree.
#[test]
fn a_refused_legend_or_coding_is_the_verifier_s_only_error() {
    let tmp = tempfile::tempdir().unwrap();
    let good = written(&mut surfaced_test_data(), tmp.path(), "good.sfmr");
    type Edit = fn(&mut serde_json::Value);
    let cases: [(&str, Edit, &str); 4] = [
        (
            "points3d/metadata.json.zst",
            |m| {
                m.as_object_mut()
                    .unwrap()
                    .remove("patch_surface_status_names");
            },
            "carries no patch_surface_status_names",
        ),
        (
            "points3d/metadata.json.zst",
            |m| m["patch_surface_status_names"] = serde_json::json!(["unmeasured", "guessed"]),
            "patch_surface_status_names[1] is \"guessed\"",
        ),
        (
            "points3d/metadata.json.zst",
            |m| m["patch_height_coding"]["unit"] = "metres".into(),
            "points3d/metadata.json's patch_height_coding.unit is \"metres\"",
        ),
        (
            "tracks/metadata.json.zst",
            |m| m["patch_visibility_coding"]["bit_order"] = "most significant first".into(),
            "tracks/metadata.json's patch_visibility_coding.bit_order is",
        ),
    ];
    for (k, (entry, edit, expected)) in cases.into_iter().enumerate() {
        let mut entries = decompressed_entries(&good);
        for (name, raw) in entries.iter_mut() {
            if name == entry {
                let mut json: serde_json::Value = serde_json::from_slice(raw).unwrap();
                edit(&mut json);
                *raw = serde_json::to_vec(&json).unwrap();
            }
        }
        let bad = tmp.path().join(format!("bad{k}.sfmr"));
        write_restamped(&entries, &bad);
        let (valid, errors) = verify_sfmr(&bad).unwrap();
        assert!(!valid, "{expected}");
        assert_eq!(errors.len(), 1, "{expected}: {errors:?}");
        assert!(errors[0].contains(expected), "{expected}: {errors:?}");
        assert!(
            !errors[0].contains("does not set has_patch_surface"),
            "{errors:?}"
        );
    }
}
