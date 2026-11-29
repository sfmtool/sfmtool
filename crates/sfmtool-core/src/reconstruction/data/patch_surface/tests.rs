// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use super::test_support::{
    assert_carried_in_place, default_rows, surface_rows, with_test_patch_surface, CarryCounts,
};
use super::*;
use crate::progress::Progress;
use crate::reconstruction::{SfmrReconstruction, TrackObservation};
use crate::Se3Transform;
use sfmtool_sfmr_format::{decode_patch_height, encode_patch_height};

/// A finite patch frame at `z`.
fn frame_at(z: f64) -> StoredPatchFrame {
    StoredPatchFrame {
        position: [0.5, -0.25, z],
        w: 1.0,
        u: [0.1, 0.0, 0.0],
        v: [0.0, 0.1, 0.0],
    }
}

/// A height row of 4 × 4 texels, an excluded one among them, every code set.
const ROW: [i8; 16] = [-128, 3, 5, -7, 9, 0, 1, 11, -2, 2, -1, 4, 6, -128, 8, 10];

/// The resolution of the resampling tests' patches.
const R: usize = 8;

/// A patch of half-extent `1/8` at the origin facing `+z`, so that a texel is
/// `1/32` wide and every texel centre is a dyadic number.
fn square() -> StoredPatchFrame {
    StoredPatchFrame {
        position: [0.0; 3],
        w: 1.0,
        u: [0.125, 0.0, 0.0],
        v: [0.0, 0.125, 0.0],
    }
}

/// `frame` moved along `u` by `texels` texel widths.
fn shifted(frame: StoredPatchFrame, texels: f64) -> StoredPatchFrame {
    let width = 2.0 * f64::from(frame.u[0]) / R as f64;
    StoredPatchFrame {
        position: [
            frame.position[0] + texels * width,
            frame.position[1],
            frame.position[2],
        ],
        ..frame
    }
}

/// The height row of `R × R` texels whose code at `(y, x)` is `code(y, x)`.
fn row_of(code: impl Fn(usize, usize) -> i8) -> Vec<i8> {
    (0..R * R).map(|i| code(i / R, i % R)).collect()
}

/// [`carry_patch_surface_rows`] of `row` from `old` to `new`, by
/// [`PatchFrameEdit::Compared`].
fn carried(
    old: &StoredPatchFrame,
    row: &[i8],
    new: &StoredPatchFrame,
) -> (PatchSurfaceCarry, Vec<i8>) {
    let mut heights = vec![99i8; row.len()];
    let carry = carry_patch_surface_rows(
        Some((old, row)),
        new,
        PatchFrameEdit::Compared,
        &mut heights,
    );
    (carry, heights)
}

/// Whether a height row keeps the format's rules for a finite patch: an
/// included centre texel where any texel is included.
fn storable(heights: &[i8], r: usize) -> bool {
    !heights.iter().any(|&c| c != PATCH_HEIGHT_EXCLUDED)
        || sfmtool_sfmr_format::centre_texels(r)
            .into_iter()
            .any(|(y, x)| heights[y * r + x] != PATCH_HEIGHT_EXCLUDED)
}

/// A field with every code set, one excluded texel away from the centre.
fn varied() -> Vec<i8> {
    row_of(|y, x| {
        if (y, x) == (1, 6) {
            PATCH_HEIGHT_EXCLUDED
        } else {
            ((y * 13 + x * 7) % 50) as i8 - 25
        }
    })
}

#[test]
fn a_patch_keeps_its_rows_where_its_frame_moved_less_than_the_threshold() {
    let old = square();
    let row = varied();
    let keep = |new: &StoredPatchFrame, edit| {
        let mut heights = vec![99i8; row.len()];
        let carry = carry_patch_surface_rows(Some((&old, &row)), new, edit, &mut heights);
        (carry, heights)
    };
    assert_eq!(
        keep(&old, PatchFrameEdit::Compared),
        (PatchSurfaceCarry::Keep, row.clone())
    );
    // A move of a fifth of the threshold keeps the rows bit for bit.
    let nudged = shifted(old, PATCH_SURFACE_KEEP_TEXELS / 5.0);
    assert_eq!(
        keep(&nudged, PatchFrameEdit::Compared),
        (PatchSurfaceCarry::Keep, row.clone())
    );
    // So does a move of the centre along the normal, however long, since the
    // heights are measured from the centre.
    let lifted = StoredPatchFrame {
        position: [0.0, 0.0, 0.05],
        ..old
    };
    assert_eq!(
        keep(&lifted, PatchFrameEdit::Compared),
        (PatchSurfaceCarry::Keep, row.clone())
    );
    // A move of twice the threshold resamples.
    let moved = shifted(old, 2.0 * PATCH_SURFACE_KEEP_TEXELS);
    assert!(matches!(
        keep(&moved, PatchFrameEdit::Compared).0,
        PatchSurfaceCarry::Resample { .. }
    ));
    // A row of zeros is the flat square of any frame, as the default surface
    // is, so even a turned and moved frame keeps it.
    let flat = vec![0i8; R * R];
    let turned = StoredPatchFrame {
        u: [0.1, 0.0, 0.075],
        ..moved
    };
    assert_eq!(
        carried(&old, &flat, &turned),
        (PatchSurfaceCarry::Keep, flat.clone())
    );
    // A similarity of positive scale keeps them wherever it puts the frame,
    // and under a reflection only an unchanged frame keeps them.
    let far = shifted(old, 3.0);
    assert_eq!(
        keep(&far, PatchFrameEdit::PositiveSimilarity),
        (PatchSurfaceCarry::Keep, row.clone())
    );
    assert_eq!(
        keep(&old, PatchFrameEdit::Reflection),
        (PatchSurfaceCarry::Keep, row.clone())
    );
    assert_eq!(
        keep(&nudged, PatchFrameEdit::Reflection),
        (PatchSurfaceCarry::Reset, vec![0; R * R])
    );
}

/// A move of two whole texels along `u` reads each new texel from the old
/// texel two columns over, exactly: the codes, the excluded texel and the
/// bits move with it, and the two columns past the old square's edge are
/// excluded.
#[test]
fn a_shift_by_whole_texels_moves_the_codes_and_the_bits_with_it() {
    let old = square();
    // Zero around the new centre (old columns 5 and 6), so the heights
    // measured from it are the old ones.
    let row = row_of(|y, x| match (y, x) {
        (1, 6) => PATCH_HEIGHT_EXCLUDED,
        (_, 5 | 6) => 0,
        _ => ((y * 13 + x * 7) % 50) as i8 - 25,
    });
    let new = shifted(old, 2.0);
    let (carry, heights) = carried(&old, &row, &new);
    let expected = row_of(|y, x| {
        if x + 2 < R {
            row[y * R + x + 2]
        } else {
            PATCH_HEIGHT_EXCLUDED
        }
    });
    assert_eq!(heights, expected);
    assert_eq!(
        heights[R + 4],
        PATCH_HEIGHT_EXCLUDED,
        "the excluded texel moved"
    );

    let old_bits: Vec<bool> = (0..R * R)
        .map(|i| row[i] != PATCH_HEIGHT_EXCLUDED && i % 3 != 0)
        .collect();
    let old_row = sfmtool_sfmr_format::pack_visibility_bits(&old_bits);
    let mut bits = vec![0xAAu8; old_row.len()];
    carry_visibility_row(&carry, &new, &heights, Some(&old_row), &mut bits);
    let expected_bits: Vec<bool> = (0..R * R)
        .map(|i| i % R + 2 < R && old_bits[i + 2])
        .collect();
    assert_eq!(
        bits,
        sfmtool_sfmr_format::pack_visibility_bits(&expected_bits)
    );
    // A new observation of the resampled patch gets the default row.
    carry_visibility_row(&carry, &new, &heights, None, &mut bits);
    assert_eq!(bits, sfmtool_sfmr_format::default_visibility_row(&heights));

    // Lifted off the surface along its normal as well, by a third of a
    // half-extent: the heights are measured from the new centre, so the
    // surface moves with the point and the codes are the same.
    let lifted = StoredPatchFrame {
        position: [new.position[0], new.position[1], 0.125 / 3.0],
        ..new
    };
    assert_eq!(carried(&old, &row, &lifted).1, expected);
}

/// A plane tilted by `φ` in the old frame, read from a frame turned by `θ`
/// toward it, has the heights `tan(φ − θ) · s` of the new frame, to within
/// one code step.
#[test]
fn a_turned_frame_reads_a_tilted_plane_at_its_new_slope() {
    let old = square();
    let slope = 0.4f64;
    let row = row_of(|_, x| {
        let s = (2 * x + 1) as f64 / R as f64 - 1.0;
        encode_patch_height(slope * s).unwrap()
    });
    let theta = slope.atan() / 2.0;
    let new = StoredPatchFrame {
        u: [
            (0.125 * theta.cos()) as f32,
            0.0,
            (0.125 * theta.sin()) as f32,
        ],
        ..old
    };
    let (carry, heights) = carried(&old, &row, &new);
    assert!(
        matches!(carry, PatchSurfaceCarry::Resample { .. }),
        "{carry:?}"
    );
    let residual = (slope.atan() - theta).tan();
    for (i, &code) in heights.iter().enumerate() {
        let s = (2 * (i % R) + 1) as f64 / R as f64 - 1.0;
        let expected = encode_patch_height(residual * s).unwrap();
        assert!(
            (i32::from(code) - i32::from(expected)).abs() <= 1,
            "texel {i}: {code} against {expected}"
        );
    }
}

/// A plane read from a frame 1.25 times as large: the heights scale with the
/// half-extent, so the new codes are the old plane's at the new `s`, and the
/// ring of texels past the old square's edge is excluded.
#[test]
fn a_resized_frame_excludes_the_texels_outside_the_old_square() {
    let old = square();
    let slope = 0.4f64;
    let plane =
        |x: usize| encode_patch_height(slope * ((2 * x + 1) as f64 / R as f64 - 1.0)).unwrap();
    let row = row_of(|_, x| plane(x));
    let grown = |k: f32| StoredPatchFrame {
        u: [0.125 * k, 0.0, 0.0],
        v: [0.0, 0.125 * k, 0.0],
        ..old
    };
    let (carry, heights) = carried(&old, &row, &grown(1.25));
    assert!(
        matches!(carry, PatchSurfaceCarry::Resample { .. }),
        "{carry:?}"
    );
    for (i, &code) in heights.iter().enumerate() {
        let (y, x) = (i / R, i % R);
        if [0, R - 1].contains(&y) || [0, R - 1].contains(&x) {
            assert_eq!(
                code, PATCH_HEIGHT_EXCLUDED,
                "texel {i} is outside the old square"
            );
        } else {
            assert!(
                (i32::from(code) - i32::from(plane(x))).abs() <= 1,
                "texel {i}: {code}"
            );
        }
    }
    // At twice the size only 16 of the 64 texels lie on the old square: the
    // patch lost more than half its surface, so it is reset.
    assert_eq!(
        carried(&old, &row, &grown(2.0)),
        (PatchSurfaceCarry::Reset, vec![0; R * R])
    );
}

/// The loss rule counts against the old included texels: a patch whose 40
/// included texels come out as 12 is reset, although the share of the whole
/// square fell only from 62.5% to 18.75%.
#[test]
fn a_resample_that_keeps_less_than_half_the_old_included_texels_is_reset() {
    let old = square();
    let row = row_of(|_, x| if x <= 4 { 0 } else { PATCH_HEIGHT_EXCLUDED });
    let grown = |k: f32| StoredPatchFrame {
        u: [0.125 * k, 0.0, 0.0],
        v: [0.0, 0.125 * k, 0.0],
        ..old
    };
    // The texels of a frame `k` times as large whose place lies on the old
    // square nearest an included old texel.
    let on_old = |k: f64| {
        (0..R * R)
            .filter(|&i| {
                let (y, x) = (i / R, i % R);
                let s = k * ((2 * x + 1) as f64 / R as f64 - 1.0);
                let t = k * (1.0 - (2 * y + 1) as f64 / R as f64);
                s.abs() <= 1.0 && t.abs() <= 1.0 && ((s + 1.0) * 4.0).floor() as usize <= 4
            })
            .count()
    };
    // At 1.75 times the size 12 remain, under half of 40: reset.
    assert_eq!(on_old(1.75), 12);
    assert_eq!(
        carried(&old, &row, &grown(1.75)),
        (PatchSurfaceCarry::Reset, vec![0; R * R])
    );
    // At 1.2 times the size 24 remain, over half: resampled.
    assert_eq!(on_old(1.2), 24);
    let (carry, heights) = carried(&old, &row, &grown(1.2));
    assert!(
        matches!(carry, PatchSurfaceCarry::Resample { .. }),
        "{carry:?}"
    );
    let included = heights
        .iter()
        .filter(|&&c| c != PATCH_HEIGHT_EXCLUDED)
        .count();
    assert_eq!(included, 24);
}

/// A move that puts the new centre on excluded old texels leaves a patch the
/// format cannot store, so it is reset, although most texels survive.
#[test]
fn a_resample_that_loses_the_centre_is_reset() {
    let old = square();
    let row = row_of(|y, x| match (y, x) {
        (3 | 4, 5 | 6) => PATCH_HEIGHT_EXCLUDED,
        _ => 0,
    });
    assert_eq!(
        carried(&old, &row, &shifted(old, 2.0)),
        (PatchSurfaceCarry::Reset, vec![0; R * R])
    );
    // Moved the other way the centre lands on included texels.
    assert!(matches!(
        carried(&old, &row, &shifted(old, -2.0)).0,
        PatchSurfaceCarry::Resample { .. }
    ));
}

/// A point at infinity keeps its rows for a small turn, and for a larger one
/// its inclusion is read along each new direction from the old patch's
/// tangent plane: every code stays `0` or excluded, and the excluded texel
/// moves with the turn.
#[test]
fn a_point_at_infinity_resamples_its_inclusion() {
    let old = StoredPatchFrame {
        position: [0.0, 0.0, 1.0],
        w: 0.0,
        u: [0.01, 0.0, 0.0],
        v: [0.0, 0.01, 0.0],
    };
    let row = row_of(|y, x| {
        if (y, x) == (2, 2) {
            PATCH_HEIGHT_EXCLUDED
        } else {
            0
        }
    });
    // Turned about v by `texels` texel widths (2 · 0.01 / R radians each).
    let turned = |texels: f64| {
        let a = texels * 2.0 * 0.01 / R as f64;
        StoredPatchFrame {
            position: [a.sin(), 0.0, a.cos()],
            u: [(0.01 * a.cos()) as f32, 0.0, (-0.01 * a.sin()) as f32],
            ..old
        }
    };
    assert_eq!(
        carried(&old, &row, &turned(0.01)),
        (PatchSurfaceCarry::Keep, row.clone())
    );
    let (carry, heights) = carried(&old, &row, &turned(2.0));
    assert!(
        matches!(carry, PatchSurfaceCarry::Resample { .. }),
        "{carry:?}"
    );
    let expected = row_of(|y, x| {
        if x + 2 >= R || (y, x) == (2, 0) {
            PATCH_HEIGHT_EXCLUDED
        } else {
            0
        }
    });
    assert_eq!(heights, expected);
}

/// No frame, however degenerate, makes the rule panic, and what it writes is
/// always a row the format stores: a frame with a number that is not finite
/// is reset, as is a turn so steep that the new normal's lines graze the old
/// surface.
#[test]
fn the_rule_never_panics_and_always_writes_a_storable_row() {
    let old = square();
    let row = varied();
    let quarter_turn = StoredPatchFrame {
        u: [0.0, 0.0, 0.125],
        ..old
    };
    let resets = [
        StoredPatchFrame {
            position: [f64::NAN, 0.0, 0.0],
            ..old
        },
        StoredPatchFrame {
            position: [f64::INFINITY, 0.0, 0.0],
            ..old
        },
        StoredPatchFrame {
            u: [f32::INFINITY, 0.0, 0.0],
            ..old
        },
        StoredPatchFrame {
            v: [0.125, 0.0, 0.0],
            ..old
        },
        StoredPatchFrame {
            u: [1e-30, 0.0, 0.0],
            v: [0.0, 1e-30, 0.0],
            ..old
        },
        StoredPatchFrame {
            position: [1e300, 0.0, 0.0],
            ..old
        },
        quarter_turn,
    ];
    for new in resets {
        assert_eq!(
            carried(&old, &row, &new),
            (PatchSurfaceCarry::Reset, vec![0; R * R]),
            "{new:?}"
        );
        let mut heights = vec![99i8; R * R];
        let carry = carry_patch_surface_rows(
            Some((&new, &row)),
            &old,
            PatchFrameEdit::Compared,
            &mut heights,
        );
        assert_eq!(carry, PatchSurfaceCarry::Reset, "from {new:?}");
    }
    // Frames of every size and turn in between write a storable row.
    for k in [1e-6f32, 0.5, 0.9, 1.1, 3.0, 1e6] {
        for turn in [0.0f32, 0.3, 1.0, 1.4] {
            let new = StoredPatchFrame {
                position: [0.01, -0.02, 0.003],
                w: 1.0,
                u: [0.125 * k * turn.cos(), 0.0, 0.125 * k * turn.sin()],
                v: [0.0, 0.125 * k, 0.0],
            };
            let (_, heights) = carried(&old, &row, &new);
            assert!(storable(&heights, R), "{new:?}: {heights:?}");
            assert!(heights
                .iter()
                .all(|&c| c == PATCH_HEIGHT_EXCLUDED || decode_patch_height(c).is_some()));
        }
    }
}

#[test]
fn a_patch_that_loses_its_surface_or_crosses_to_infinity_is_reset() {
    let old = frame_at(5.0);
    let no_patch = StoredPatchFrame {
        u: [0.0; 3],
        v: [0.0; 3],
        ..old
    };
    let degenerate = StoredPatchFrame {
        v: [0.2, 0.0, 0.0],
        ..old
    };
    let at_infinity = StoredPatchFrame { w: 0.0, ..old };
    for new in [no_patch, degenerate, at_infinity] {
        let mut heights = [99i8; 16];
        // Even under a similarity, which never changes what kind of point it is.
        assert_eq!(
            carry_patch_surface_rows(
                Some((&old, &ROW)),
                &new,
                PatchFrameEdit::PositiveSimilarity,
                &mut heights
            ),
            PatchSurfaceCarry::Reset
        );
        assert_eq!(heights, [0; 16]);
    }
    // A new point, or a row of another resolution, has no old rows to keep.
    let mut heights = [99i8; 16];
    assert_eq!(
        carry_patch_surface_rows(None, &old, PatchFrameEdit::Compared, &mut heights),
        PatchSurfaceCarry::Reset
    );
    assert_eq!(heights, [0; 16]);
    let mut nine = [99i8; 9];
    assert_eq!(
        carry_patch_surface_rows(
            Some((&old, &ROW)),
            &old,
            PatchFrameEdit::Compared,
            &mut nine
        ),
        PatchSurfaceCarry::Reset
    );
}

#[test]
fn an_observation_keeps_its_bits_only_with_its_kept_patch() {
    let frame = frame_at(5.0);
    let old_row = [0b1010_0110u8, 0b0001_0011];
    let mut row = [0xAAu8; 2];
    carry_visibility_row(
        &PatchSurfaceCarry::Keep,
        &frame,
        &ROW,
        Some(&old_row),
        &mut row,
    );
    assert_eq!(row, old_row);

    // A new observation of a kept patch, and any observation of a reset one,
    // get the default row: 1 at every included texel, 0 at the excluded ones
    // (texels 0 and 13 of `ROW`).
    let default = [0b1111_1110u8, 0b1101_1111];
    for (carry, old) in [
        (PatchSurfaceCarry::Keep, None),
        (PatchSurfaceCarry::Reset, Some(&old_row[..])),
    ] {
        row = [0xAA; 2];
        carry_visibility_row(&carry, &frame, &ROW, old, &mut row);
        assert_eq!(row, default, "{carry:?}");
    }
    let reset = [0i8; 16];
    carry_visibility_row(&PatchSurfaceCarry::Reset, &frame, &reset, None, &mut row);
    assert_eq!(row, [0xFF, 0xFF]);

    // An observation of a point with no patch surface stores the zero row.
    let no_patch = StoredPatchFrame {
        u: [0.0; 3],
        ..frame
    };
    carry_visibility_row(&PatchSurfaceCarry::Reset, &no_patch, &reset, None, &mut row);
    assert_eq!(row, [0, 0]);
}

/// The demo with patch frames and the test surface at `R = 4`.
fn surfaced(points: usize) -> SfmrReconstruction {
    let mut recon = SfmrReconstruction::demo(points);
    with_test_patch_surface(&mut recon, 4);
    recon
}

#[test]
fn rows_follow_their_points_and_observations_through_a_selection() {
    let recon = surfaced(12);
    let old = &recon.point_set;
    let mut new = old.clone();
    // New point 0 is old point 7, 1 is old 3 and 2 is a point the edit made;
    // each takes the observations of its source, the first of point 3's
    // dropped and a new one added after it.
    let sources = [Some(7usize), Some(3), None];
    let mut tracks = Vec::new();
    let mut rows = Vec::new();
    for (q, &source) in sources.iter().enumerate() {
        let run = source.map_or(0..0, |p| {
            old.observation_offsets[p]..old.observation_offsets[p + 1]
        });
        let skip = usize::from(q == 1);
        for k in run.skip(skip) {
            tracks.push(TrackObservation {
                image_index: old.tracks[k].image_index,
                point_index: q as u32,
            });
            rows.push(Some(k));
        }
        tracks.push(TrackObservation {
            image_index: 0,
            point_index: q as u32,
        });
        rows.push(None);
    }
    new.points = sources
        .iter()
        .map(|s| old.points[s.unwrap_or(0)].clone())
        .collect();
    let select = |a: &Option<Array2<f32>>| {
        a.as_ref()
            .map(|a| a.select(ndarray::Axis(0), &sources.map(|s| s.unwrap_or(0))))
    };
    new.patch_u_halfvec_xyz = select(&old.patch_u_halfvec_xyz);
    new.patch_v_halfvec_xyz = select(&old.patch_v_halfvec_xyz);
    new.observation_counts = (0..3)
        .map(|q| tracks.iter().filter(|t| t.point_index == q).count() as u32)
        .collect();
    new.tracks = tracks;
    new.observation_offsets =
        crate::reconstruction::data::compute_observation_offsets(&new.observation_counts);
    // The made point is old point 0's geometry, so only the missing source
    // resets it.
    new.carry_patch_surface(
        old,
        &sources,
        &rows,
        PatchFrameEdit::Compared,
        &Progress::none(),
    )
    .unwrap();
    new.validate_patch_surface().unwrap();

    let (h7, b7) = surface_rows(old, 7);
    let (h3, b3) = surface_rows(old, 3);
    let (h, b) = surface_rows(&new, 0);
    assert_eq!(h, h7);
    assert_eq!(b[..b7.len()], b7[..]);
    assert_eq!(
        b[b7.len()],
        sfmtool_sfmr_format::default_visibility_row(&h7),
        "a new observation of a kept patch has 1 at every included texel"
    );
    assert_ne!(b[b7.len()], [0xFF, 0xFF], "and 0 at the excluded ones");
    let (h, b) = surface_rows(&new, 1);
    assert_eq!(h, h3);
    assert_eq!(b[..b3.len() - 1], b3[1..]);
    assert_eq!(surface_rows(&new, 2), default_rows(&new, 2));
}

#[test]
fn an_edit_that_keeps_every_row_in_place_shares_the_columns() {
    let recon = surfaced(12);
    let mut same = recon.point_set.clone();
    same.patch_surface = None;
    same.carry_patch_surface_in_place(
        &recon.point_set,
        PatchFrameEdit::Compared,
        &Progress::none(),
    )
    .unwrap();
    assert!(Arc::ptr_eq(
        same.patch_surface.as_ref().unwrap(),
        recon.point_set.patch_surface.as_ref().unwrap()
    ));
}

#[test]
fn a_value_without_a_surface_or_a_patch_frame_carries_none() {
    let plain = SfmrReconstruction::demo(12);
    let mut out = plain.point_set.clone();
    out.carry_patch_surface_in_place(
        &plain.point_set,
        PatchFrameEdit::Compared,
        &Progress::none(),
    )
    .unwrap();
    assert!(out.patch_surface.is_none(), "an edit never gives a surface");

    let recon = surfaced(12);
    let mut framed_off = recon.point_set.clone();
    framed_off.patch_u_halfvec_xyz = None;
    framed_off.patch_v_halfvec_xyz = None;
    framed_off
        .carry_patch_surface_in_place(
            &recon.point_set,
            PatchFrameEdit::Compared,
            &Progress::none(),
        )
        .unwrap();
    assert!(framed_off.patch_surface.is_none());
}

#[test]
fn bitmaps_at_another_resolution_reset_the_surface_at_theirs() {
    let recon = surfaced(12);
    let n = recon.point_count();
    let mut out = recon.point_set.clone();
    out.patch_bitmaps_y_x_rgba = Some(Arc::new(ndarray::Array4::zeros((n, 3, 3, 4))));
    // Bitmaps rendered for display are not saved, so they constrain nothing.
    out.patch_bitmaps_for_display = true;
    out.carry_patch_surface_in_place(
        &recon.point_set,
        PatchFrameEdit::Compared,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(out.patch_surface().unwrap().resolution, 4);
    out.patch_bitmaps_for_display = false;
    out.validate_patch_columns().unwrap_err();
    out.reset_patch_surface_to_bitmap_resolution();
    let surface = out.patch_surface().unwrap();
    assert_eq!(surface.resolution, 3);
    for p in 0..n {
        assert_eq!(surface_rows(&out, p), default_rows(&out, p), "point {p}");
    }
    out.validate_patch_columns().unwrap();
    out.validate_patch_surface().unwrap();

    out.carry_patch_surface_in_place(
        &recon.point_set,
        PatchFrameEdit::Compared,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(out.patch_surface().unwrap().resolution, 3);
}

#[test]
fn a_load_and_a_save_keep_the_surface() {
    let recon = surfaced(12);
    let data = recon.to_sfmr_data();
    assert_eq!(data.patch_surface.as_ref(), recon.point_set.patch_surface());
    let back = SfmrReconstruction::from_sfmr_data(data).unwrap();
    assert_eq!(
        back.point_set.patch_surface(),
        recon.point_set.patch_surface()
    );

    // A value the format refuses is refused at the load, saying why.
    let mut data = recon.to_sfmr_data();
    let surface = data.patch_surface.as_mut().unwrap();
    surface.heights_y_x[[2, 0, 0]] = 5;
    let message = match SfmrReconstruction::from_sfmr_data(data) {
        Err(sfmtool_sfmr_format::SfmrError::InvalidFormat(m)) => m,
        Err(e) => panic!("expected InvalidFormat, got {e}"),
        Ok(_) => panic!("expected InvalidFormat, and the value loaded"),
    };
    assert!(
        message.contains("point 2 has no patch surface"),
        "{message}"
    );
}

#[test]
fn a_point_mask_and_an_image_subset_move_the_rows_with_their_points() {
    let recon = surfaced(12);
    let mask: Vec<bool> = (0..12).map(|p| p % 3 != 1).collect();
    let kept: Vec<usize> = (0..12).filter(|&p| mask[p]).collect();
    let filtered = recon.filter_points_by_mask(&mask);
    filtered.point_set.validate_patch_surface().unwrap();
    for (q, &p) in kept.iter().enumerate() {
        assert_eq!(
            surface_rows(&filtered.point_set, q),
            surface_rows(&recon.point_set, p),
            "point {q}"
        );
    }

    // Images reordered and one dropped, orphaned points dropped: each kept
    // observation keeps its bits, found by its point and image name.
    let order = [5u32, 3, 1, 0, 2, 4, 6];
    let subset = recon.subset_by_image_indices(&order, true).unwrap();
    subset.point_set.validate_patch_surface().unwrap();
    let old = &recon.point_set;
    let new = &subset.point_set;
    let mut checked = 0;
    for q in 0..new.points.len() {
        let p = (0..12)
            .find(|&p| old.points[p].position == new.points[q].position)
            .unwrap();
        assert_eq!(surface_rows(new, q).0, surface_rows(old, p).0, "point {q}");
        for k in new.observation_offsets[q]..new.observation_offsets[q + 1] {
            let image = order[new.tracks[k].image_index as usize];
            let j = (old.observation_offsets[p]..old.observation_offsets[p + 1])
                .find(|&j| old.tracks[j].image_index == image)
                .unwrap();
            let s = |set: &PointSet, row: usize| {
                set.patch_surface()
                    .unwrap()
                    .visibility_y_x_bits
                    .row(row)
                    .to_vec()
            };
            assert_eq!(s(new, k), s(old, j), "observation {k}");
            checked += 1;
        }
    }
    assert!(checked > 0 && new.tracks.len() < old.tracks.len());
}

#[test]
fn a_similarity_keeps_every_patch_and_a_reflection_resets_them() {
    let recon = surfaced(12);
    let transform = Se3Transform {
        rotation: crate::RotQuaternion::from_axis_angle(
            nalgebra::Vector3::new(0.3, -0.2, 0.9),
            1.1,
        )
        .unwrap(),
        translation: nalgebra::Vector3::new(1.0, 2.0, -3.0),
        scale: 2.5,
    };
    let moved = recon.apply_se3_transform(&transform);
    let counts = assert_carried_in_place(
        &recon.point_set,
        &moved.point_set,
        PatchFrameEdit::PositiveSimilarity,
    );
    assert_eq!(counts.unchanged, 11);

    let reflected = recon.apply_se3_transform(&Se3Transform {
        scale: -1.0,
        ..transform.clone()
    });
    // The reflected frames are not in the old frames' space, so none is
    // resampled.
    let counts = assert_carried_in_place(
        &recon.point_set,
        &reflected.point_set,
        PatchFrameEdit::Reflection,
    );
    assert_eq!(
        counts,
        CarryCounts {
            reset: 11,
            ..CarryCounts::default()
        }
    );
}

#[test]
fn taking_rows_out_moves_the_surface_rows_with_their_points_and_observations() {
    let recon = surfaced(12);
    let old = &recon.point_set;
    let keep_point: Vec<bool> = (0..12).map(|p| p != 4 && p != 9).collect();
    let keep_row: Vec<bool> = (0..old.tracks.len()).map(|k| k % 5 != 2).collect();
    let (out, _) = recon.select_rows(&keep_row, &keep_point);
    let new = &out.point_set;
    new.validate_patch_surface().unwrap();
    let points: Vec<usize> = (0..12).filter(|&p| keep_point[p]).collect();
    let rows: Vec<usize> = (0..old.tracks.len())
        .filter(|&k| keep_row[k] && keep_point[old.tracks[k].point_index as usize])
        .collect();
    let s = |set: &PointSet| set.patch_surface().unwrap().clone();
    let (o, n) = (s(old), s(new));
    for (q, &p) in points.iter().enumerate() {
        assert_eq!(
            n.heights_y_x.index_axis(ndarray::Axis(0), q),
            o.heights_y_x.index_axis(ndarray::Axis(0), p),
            "point {q}"
        );
    }
    for (k, &j) in rows.iter().enumerate() {
        assert_eq!(
            n.visibility_y_x_bits.row(k),
            o.visibility_y_x_bits.row(j),
            "observation {k}"
        );
    }
    assert!(rows.len() < old.tracks.len() - 4);
}

/// As the discovery of points at infinity appends its bearings: every point
/// and observation already there keeps its rows, and an appended one gets the
/// default.
#[test]
fn appended_points_and_observations_get_the_default_in_place() {
    let recon = surfaced(12);
    let old = &recon.point_set;
    let mut new = old.clone();
    let mut bearing = old.points[0].clone();
    bearing.w = 0.0;
    new.points.push(bearing);
    for image in [1, 2] {
        new.tracks.push(TrackObservation {
            image_index: image,
            point_index: 12,
        });
    }
    new.observation_counts.push(2);
    new.observation_offsets =
        crate::reconstruction::data::compute_observation_offsets(&new.observation_counts);
    let row = |a: &Option<Array2<f32>>, v: [f32; 3]| {
        a.as_ref().map(|a| {
            let mut a = a.clone();
            a.push_row(ndarray::ArrayView1::from(&v)).unwrap();
            a
        })
    };
    new.patch_u_halfvec_xyz = row(&old.patch_u_halfvec_xyz, [0.01, 0.0, 0.0]);
    new.patch_v_halfvec_xyz = row(&old.patch_v_halfvec_xyz, [0.0, 0.01, 0.0]);
    new.carry_patch_surface_in_place(old, PatchFrameEdit::Compared, &Progress::none())
        .unwrap();
    new.validate_patch_surface().unwrap();
    for p in 0..12 {
        assert_eq!(surface_rows(&new, p), surface_rows(old, p), "point {p}");
    }
    assert_eq!(surface_rows(&new, 12), default_rows(&new, 12));
}

/// A cancelled progress stops the pass, which says so and leaves the set
/// with no surface.
#[test]
fn a_cancelled_pass_leaves_no_surface() {
    let recon = surfaced(12);
    let mut out = recon.point_set.clone();
    let stop = std::sync::atomic::AtomicBool::new(true);
    let sink = |_: crate::progress::Event<'_>| {};
    let progress = Progress::to(&sink).cancelled_by(&stop);
    assert_eq!(
        out.carry_patch_surface_in_place(&recon.point_set, PatchFrameEdit::Compared, &progress),
        Err(crate::progress::Cancelled)
    );
    assert!(out.patch_surface.is_none());
}
