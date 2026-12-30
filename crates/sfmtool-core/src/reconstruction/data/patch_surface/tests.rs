// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use super::test_support::{
    assert_carried_in_place, default_rows, surface_rows, surface_status, with_test_patch_surface,
    CarryCounts,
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
        Some(rows(old, row)),
        new,
        PatchFrameEdit::Compared,
        &mut heights,
    );
    (carry, heights)
}

/// The rows of a measured patch.
fn rows<'a>(frame: &'a StoredPatchFrame, heights: &'a [i8]) -> OldPatchRows<'a> {
    OldPatchRows {
        frame,
        heights,
        status: PatchSurfaceStatus::Measured,
    }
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
        let carry = carry_patch_surface_rows(Some(rows(&old, &row)), new, edit, &mut heights);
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
    // A similarity of positive scale keeps them wherever it puts the frame,
    // and a reflection negates every included code wherever it puts it.
    let far = shifted(old, 3.0);
    assert_eq!(
        keep(&far, PatchFrameEdit::PositiveSimilarity),
        (PatchSurfaceCarry::Keep, row.clone())
    );
    let negated: Vec<i8> = row
        .iter()
        .map(|&c| if c == PATCH_HEIGHT_EXCLUDED { c } else { -c })
        .collect();
    for frame in [old, far] {
        assert_eq!(
            keep(&frame, PatchFrameEdit::Reflection),
            (PatchSurfaceCarry::Reflected, negated.clone())
        );
    }
}

/// The status, not the rows, decides: an unmeasured patch stays unmeasured,
/// with the default rows, under a large tilt, shift and resize, while a
/// measured patch whose rows are the same default rows, a flat plane that
/// every observation sees whole, is resampled under the same move, and turned
/// becomes the tilted plane its rows describe.
#[test]
fn an_unmeasured_patch_stays_unmeasured_and_a_measured_flat_one_is_resampled() {
    let r = 24;
    let flat = vec![0i8; r * r];
    let a = 20f32.to_radians();
    let moved = StoredPatchFrame {
        position: [3.0 * 2.0 / r as f64, 0.0, 0.0],
        u: [1.25, 0.0, 0.0],
        v: [0.0, 1.25 * a.cos(), 1.25 * a.sin()],
        ..unit()
    };
    let carry_with = |status| {
        let mut heights = vec![99i8; r * r];
        let carry = carry_patch_surface_rows(
            Some(OldPatchRows {
                frame: &unit(),
                heights: &flat,
                status,
            }),
            &moved,
            PatchFrameEdit::Compared,
            &mut heights,
        );
        (carry, heights)
    };
    let (carry, heights) = carry_with(PatchSurfaceStatus::Unmeasured);
    assert_eq!((&carry, &heights), (&PatchSurfaceCarry::Unmeasured, &flat));
    assert_eq!(carry.status(), PatchSurfaceStatus::Unmeasured);
    let full = sfmtool_sfmr_format::default_visibility_row(&flat);
    let mut row = vec![0u8; full.len()];
    carry_visibility_row(&carry, &moved, &heights, Some(&full), &mut row);
    assert_eq!(
        row, full,
        "an unmeasured patch's observations keep the default row"
    );
    // An unmeasured patch whose frame did not change stays unmeasured too.
    let mut same = vec![99i8; r * r];
    let carry = carry_patch_surface_rows(
        Some(OldPatchRows {
            frame: &unit(),
            heights: &flat,
            status: PatchSurfaceStatus::Unmeasured,
        }),
        &unit(),
        PatchFrameEdit::PositiveSimilarity,
        &mut same,
    );
    assert_eq!((carry, same), (PatchSurfaceCarry::Unmeasured, flat.clone()));

    let (carry, heights) = carry_with(PatchSurfaceStatus::Measured);
    assert!(
        matches!(carry, PatchSurfaceCarry::Resample { .. }),
        "{carry:?}"
    );
    assert_eq!(carry.status(), PatchSurfaceStatus::Measured);
    assert!(
        heights
            .iter()
            .any(|&c| c != 0 && c != PATCH_HEIGHT_EXCLUDED),
        "the turned measured plane reads the old plane's slope: {heights:?}"
    );
    assert!(
        heights.contains(&PATCH_HEIGHT_EXCLUDED),
        "the grown frame excludes its rim"
    );
    // Its observations' bits are carried from the old texels, so a texel the
    // old row hid stays hidden; an excluded texel's bit is 0.
    carry_visibility_row(&carry, &moved, &heights, Some(&full), &mut row);
    assert_eq!(row, sfmtool_sfmr_format::default_visibility_row(&heights));
}

/// A measured flat patch is carried like any other: it is not kept under a
/// large move, and its result changes continuously with its codes. Under a
/// 20° tilt, a 3-texel shift and a resize, a flat patch with one excluded
/// texel and the same patch with one more texel at code 1 come out with the
/// same excluded set and heights within two code steps, away from the texels
/// the changed one is read into.
#[test]
fn a_flat_patch_is_carried_like_any_other() {
    let r = 24;
    let mut flat = vec![0i8; r * r];
    flat[r - 1] = PATCH_HEIGHT_EXCLUDED;
    let changed = 16 * r + 16;
    let mut bumped = flat.clone();
    bumped[changed] = 1;
    let a = 20f32.to_radians();
    let moves = [
        (
            "tilt",
            StoredPatchFrame {
                v: [0.0, a.cos(), a.sin()],
                ..unit()
            },
        ),
        (
            "shift",
            StoredPatchFrame {
                position: [3.0 * 2.0 / r as f64, 0.0, 0.0],
                ..unit()
            },
        ),
        (
            "resize",
            StoredPatchFrame {
                u: [1.25, 0.0, 0.0],
                v: [0.0, 1.25, 0.0],
                ..unit()
            },
        ),
    ];
    let near = |j: u32| {
        let j = j as usize;
        (j % r).abs_diff(changed % r) <= 1 && (j / r).abs_diff(changed / r) <= 1
    };
    for (name, new) in moves {
        let (flat_carry, flat_heights) = carried(&unit(), &flat, &new);
        let (bumped_carry, bumped_heights) = carried(&unit(), &bumped, &new);
        let (PatchSurfaceCarry::Resample { sources }, PatchSurfaceCarry::Resample { .. }) =
            (&flat_carry, &bumped_carry)
        else {
            panic!("{name}: {flat_carry:?}, {bumped_carry:?}");
        };
        let mut compared = 0;
        for (i, ((&f, &b), source)) in flat_heights
            .iter()
            .zip(&bumped_heights)
            .zip(sources)
            .enumerate()
        {
            if source.is_some_and(near) {
                continue;
            }
            assert_eq!(
                f == PATCH_HEIGHT_EXCLUDED,
                b == PATCH_HEIGHT_EXCLUDED,
                "{name} texel {i}: {f} against {b}"
            );
            if f != PATCH_HEIGHT_EXCLUDED {
                assert!(
                    (i32::from(f) - i32::from(b)).abs() <= 2,
                    "{name} texel {i}: {f} against {b}"
                );
                compared += 1;
            }
        }
        assert!(compared > r * r / 2, "{name}: {compared}");
        if name == "tilt" {
            // Turned, the measured plane becomes a tilted one.
            assert!(
                flat_heights
                    .iter()
                    .any(|&c| c != 0 && c != PATCH_HEIGHT_EXCLUDED),
                "the tilted flat patch reads the old plane's slope"
            );
        }
    }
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

/// A surface of two pieces, the centre texels as an island in a hole of the
/// other, is carried as any other: each texel moves with its own old one and
/// nothing between the pieces is included.
#[test]
fn a_shift_carries_the_centre_island_and_the_piece_around_it() {
    let old = square();
    let row = row_of(|y, x| {
        let ring = y.min(x) < 2 || y.max(x) >= 6;
        let island = (3..5).contains(&y) && (3..5).contains(&x);
        if island {
            0
        } else if ring {
            (y * 3 + x) as i8
        } else {
            PATCH_HEIGHT_EXCLUDED
        }
    });
    let (carry, heights) = carried(&old, &row, &shifted(old, 1.0));
    assert!(matches!(carry, PatchSurfaceCarry::Resample { .. }));
    let expected = row_of(|y, x| {
        if x + 1 < R {
            row[y * R + x + 1]
        } else {
            PATCH_HEIGHT_EXCLUDED
        }
    });
    assert_eq!(heights, expected);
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
    // patch lost more than half its surface, so it becomes unmeasured.
    assert_eq!(
        carried(&old, &row, &grown(2.0)),
        (PatchSurfaceCarry::Unmeasured, vec![0; R * R])
    );
}

/// The loss rule counts against the old included texels: a measured patch
/// whose 40 included texels come out as 12 becomes unmeasured, although the
/// share of the whole square fell only from 62.5% to 18.75%.
#[test]
fn a_resample_that_keeps_less_than_half_the_old_included_texels_becomes_unmeasured() {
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
    // At 1.75 times the size 12 remain, under half of 40: unmeasured.
    assert_eq!(on_old(1.75), 12);
    assert_eq!(
        carried(&old, &row, &grown(1.75)),
        (PatchSurfaceCarry::Unmeasured, vec![0; R * R])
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
/// format cannot store, so it becomes unmeasured, although most texels
/// survive.
#[test]
fn a_resample_that_loses_the_centre_becomes_unmeasured() {
    let old = square();
    let row = row_of(|y, x| match (y, x) {
        (3 | 4, 5 | 6) => PATCH_HEIGHT_EXCLUDED,
        _ => 0,
    });
    assert_eq!(
        carried(&old, &row, &shifted(old, 2.0)),
        (PatchSurfaceCarry::Unmeasured, vec![0; R * R])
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
/// always a row the format stores: a measured patch with a frame with a
/// number that is not finite becomes unmeasured, as does one under a turn so
/// steep that the new normal's lines graze the old surface.
#[test]
fn the_rule_never_panics_and_always_writes_a_storable_row() {
    let old = square();
    let row = varied();
    let quarter_turn = StoredPatchFrame {
        u: [0.0, 0.0, 0.125],
        ..old
    };
    let lost = [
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
    for new in lost {
        assert_eq!(
            carried(&old, &row, &new),
            (PatchSurfaceCarry::Unmeasured, vec![0; R * R]),
            "{new:?}"
        );
        let mut heights = vec![99i8; R * R];
        let carry = carry_patch_surface_rows(
            Some(rows(&new, &row)),
            &old,
            PatchFrameEdit::Compared,
            &mut heights,
        );
        assert_eq!(carry, PatchSurfaceCarry::Unmeasured, "from {new:?}");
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
fn a_patch_that_loses_its_surface_or_crosses_to_infinity_becomes_unmeasured() {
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
                Some(rows(&old, &ROW)),
                &new,
                PatchFrameEdit::PositiveSimilarity,
                &mut heights
            ),
            PatchSurfaceCarry::Unmeasured
        );
        assert_eq!(heights, [0; 16]);
    }
    // A new point, or a row of another resolution, has no old rows to keep.
    let mut heights = [99i8; 16];
    assert_eq!(
        carry_patch_surface_rows(None, &old, PatchFrameEdit::Compared, &mut heights),
        PatchSurfaceCarry::Unmeasured
    );
    assert_eq!(heights, [0; 16]);
    let mut nine = [99i8; 9];
    assert_eq!(
        carry_patch_surface_rows(
            Some(rows(&old, &ROW)),
            &old,
            PatchFrameEdit::Compared,
            &mut nine
        ),
        PatchSurfaceCarry::Unmeasured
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

    // A new observation of a kept patch, and any observation of an
    // unmeasured one, get the default row: 1 at every included texel, 0 at
    // the excluded ones (texels 0 and 13 of `ROW`).
    let default = [0b1111_1110u8, 0b1101_1111];
    for (carry, old) in [
        (PatchSurfaceCarry::Keep, None),
        (PatchSurfaceCarry::Unmeasured, Some(&old_row[..])),
    ] {
        row = [0xAA; 2];
        carry_visibility_row(&carry, &frame, &ROW, old, &mut row);
        assert_eq!(row, default, "{carry:?}");
    }
    let unmeasured = [0i8; 16];
    carry_visibility_row(
        &PatchSurfaceCarry::Unmeasured,
        &frame,
        &unmeasured,
        None,
        &mut row,
    );
    assert_eq!(row, [0xFF, 0xFF]);

    // An observation of a point with no patch surface stores the zero row.
    let no_patch = StoredPatchFrame {
        u: [0.0; 3],
        ..frame
    };
    carry_visibility_row(
        &PatchSurfaceCarry::Unmeasured,
        &no_patch,
        &unmeasured,
        None,
        &mut row,
    );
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
    // leaves it unmeasured.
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
    assert_eq!(surface_status(old, 0), PatchSurfaceStatus::Measured);
    for (q, status) in [
        PatchSurfaceStatus::Measured,
        PatchSurfaceStatus::Measured,
        PatchSurfaceStatus::Unmeasured,
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(surface_status(&new, q), status, "point {q}");
    }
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
fn bitmaps_at_another_resolution_leave_every_patch_unmeasured_at_theirs() {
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
    out.make_patch_surface_unmeasured_at_bitmap_resolution();
    let surface = out.patch_surface().unwrap();
    assert_eq!(surface.resolution, 3);
    for p in 0..n {
        assert_eq!(surface_rows(&out, p), default_rows(&out, p), "point {p}");
        assert_eq!(surface_status(&out, p), PatchSurfaceStatus::Unmeasured);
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
    surface.height_codes_y_x[[2, 0, 0]] = 5;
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
        assert_eq!(
            surface_status(&filtered.point_set, q),
            surface_status(&recon.point_set, p),
            "point {q}"
        );
    }
    // The unmeasured last point survives the mask, at its new place.
    assert_eq!(
        surface_status(&filtered.point_set, kept.len() - 1),
        PatchSurfaceStatus::Unmeasured
    );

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
        assert_eq!(surface_status(new, q), surface_status(old, p), "point {q}");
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
fn a_similarity_keeps_every_patch_and_a_reflection_reflects_every_measured_one() {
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
    let counts = assert_carried_in_place(
        &recon.point_set,
        &reflected.point_set,
        PatchFrameEdit::Reflection,
    );
    // The last point is unmeasured and stays so.
    let measured = |p: usize| surface_status(&recon.point_set, p) == PatchSurfaceStatus::Measured;
    let finite = (0..12)
        .filter(|&p| {
            let f = recon.point_set.stored_patch_frame(p).unwrap();
            f.has_patch_surface() && f.w != 0.0 && measured(p)
        })
        .count();
    let unmeasured = (0..12)
        .filter(|&p| {
            recon
                .point_set
                .stored_patch_frame(p)
                .unwrap()
                .has_patch_surface()
                && !measured(p)
        })
        .count();
    assert_eq!(unmeasured, 1);
    assert_eq!(
        counts,
        CarryCounts {
            reflected: finite,
            kept: 11 - finite - unmeasured,
            stayed_unmeasured: unmeasured,
            ..CarryCounts::default()
        }
    );
    for p in 0..12 {
        assert_eq!(
            surface_status(&reflected.point_set, p),
            surface_status(&recon.point_set, p),
            "point {p}"
        );
    }
}

/// The place in space of every included texel of point `p` of `set`.
fn texel_places(set: &PointSet, p: usize) -> Vec<Option<nalgebra::Vector3<f64>>> {
    let f = set.stored_patch_frame(p).unwrap();
    let (heights, _) = surface_rows(set, p);
    let r = (heights.len() as f64).sqrt() as usize;
    let v3 =
        |a: [f32; 3]| nalgebra::Vector3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
    let (u, v) = (v3(f.u), v3(f.v));
    let n = u.cross(&v);
    let e = n.norm().sqrt();
    let n = n.normalize();
    let c = nalgebra::Vector3::from(f.position);
    heights
        .iter()
        .enumerate()
        .map(|(i, &code)| {
            let h = f64::from(sfmtool_sfmr_format::decode_patch_height(code)?);
            let s = (2 * (i % r) + 1) as f64 / r as f64 - 1.0;
            let t = 1.0 - (2 * (i / r) + 1) as f64 / r as f64;
            Some(c + u * s + v * t + n * (h * e))
        })
        .collect()
}

/// A reflection carries each patch exactly: every included texel of the
/// reflected patch lies where the transform puts the old texel, for a point
/// near the origin and one far from it, and every bit is kept.
#[test]
fn a_reflection_carries_every_texel_to_its_image() {
    let mut recon = surfaced(12);
    recon.point_set.points[0].position = nalgebra::Point3::new(0.01, -0.02, 0.005);
    recon.point_set.points[1].position = nalgebra::Point3::new(40.0, -25.0, 90.0);
    let transform = Se3Transform {
        rotation: crate::RotQuaternion::from_axis_angle(
            nalgebra::Vector3::new(0.3, -0.2, 0.9),
            1.1,
        )
        .unwrap(),
        translation: nalgebra::Vector3::new(1.0, 2.0, -3.0),
        scale: -1.7,
    };
    let reflected = recon.apply_se3_transform(&transform);
    for p in [0, 1] {
        let before = texel_places(&recon.point_set, p);
        let after = texel_places(&reflected.point_set, p);
        let reach = before
            .iter()
            .flatten()
            .map(|x| x.norm())
            .fold(1.0, f64::max);
        for (i, (b, a)) in before.iter().zip(&after).enumerate() {
            match (b, a) {
                (Some(b), Some(a)) => {
                    let image = transform.apply_to_point(&nalgebra::Point3::from(*b)).coords;
                    assert!(
                        (image - a).norm() <= 1e-5 * reach * 1.7,
                        "point {p} texel {i}: {image} against {a}"
                    );
                }
                (None, None) => {}
                _ => panic!("point {p} texel {i} changed inclusion"),
            }
        }
        assert_eq!(
            surface_rows(&reflected.point_set, p).1,
            surface_rows(&recon.point_set, p).1
        );
    }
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
            n.height_codes_y_x.index_axis(ndarray::Axis(0), q),
            o.height_codes_y_x.index_axis(ndarray::Axis(0), p),
            "point {q}"
        );
        assert_eq!(n.status[q], o.status[p], "point {q}");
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
/// and observation already there keeps its rows and status, and an appended
/// point is unmeasured, with the default rows.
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
        assert_eq!(surface_status(&new, p), surface_status(old, p), "point {p}");
    }
    assert_eq!(surface_rows(&new, 12), default_rows(&new, 12));
    assert_eq!(surface_status(&new, 12), PatchSurfaceStatus::Unmeasured);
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

/// A dense reference for where the line through new texel `i` of `new` along
/// its normal meets the old surface of `heights` over the unit frame at the
/// origin (`u = (1,0,0)`, `v = (0,1,0)`): the line sampled every `1e-4` of a
/// half-extent over `±3`, the old surface bilinear between included texel
/// centres, clamped at the border, nearest texel included. Returns the `λ`
/// of every crossing found, highest along the old normal first.
fn dense_crossings(heights: &[i8], r: usize, new: &StoredPatchFrame, i: usize) -> Vec<f64> {
    let h: Vec<f64> = heights
        .iter()
        .map(|&c| decode_patch_height(c).map_or(f64::NAN, f64::from))
        .collect();
    let at = |s: f64, t: f64| -> Option<f64> {
        if s.abs() > 1.0 || t.abs() > 1.0 {
            return None;
        }
        let half = r as f64 / 2.0;
        let (nx, ny) = (
            (((s + 1.0) * half).floor() as usize).min(r - 1),
            (((1.0 - t) * half).floor() as usize).min(r - 1),
        );
        if h[ny * r + nx].is_nan() {
            return None;
        }
        let top = (r - 1) as f64;
        let fx = ((s + 1.0) * half - 0.5).clamp(0.0, top);
        let fy = ((1.0 - t) * half - 0.5).clamp(0.0, top);
        let (x0, y0) = ((fx as usize).min(r - 2), (fy as usize).min(r - 2));
        let (wx, wy) = (fx - x0 as f64, fy - y0 as f64);
        let (mut sum, mut w) = (0.0, 0.0);
        for (dy, ky) in [(0, 1.0 - wy), (1, wy)] {
            for (dx, kx) in [(0, 1.0 - wx), (1, wx)] {
                let v = h[(y0 + dy) * r + x0 + dx];
                if !v.is_nan() {
                    sum += kx * ky * v;
                    w += kx * ky;
                }
            }
        }
        Some(sum / w)
    };
    let v3 =
        |a: [f32; 3]| nalgebra::Vector3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
    let (u, v) = (v3(new.u), v3(new.v));
    let n = u.cross(&v);
    let e = n.norm().sqrt();
    let step = n.normalize() * e;
    let s1 = (2 * (i % r) + 1) as f64 / r as f64 - 1.0;
    let t1 = 1.0 - (2 * (i / r) + 1) as f64 / r as f64;
    let start = nalgebra::Vector3::from(new.position) + u * s1 + v * t1;
    let f = |l: f64| {
        let p = start + step * l;
        at(p.x, p.y).map(|hh| p.z - hh)
    };
    let mut roots = Vec::new();
    let mut prev: Option<(f64, f64)> = None;
    for k in 0..=60_000 {
        let l = -3.0 + k as f64 * 1e-4;
        match f(l) {
            Some(fl) => {
                if let Some((lp, fp)) = prev {
                    if fp.signum() != fl.signum() || fl == 0.0 {
                        roots.push(lp - fp * (l - lp) / (fl - fp));
                    }
                }
                prev = Some((l, fl));
            }
            None => prev = None,
        }
    }
    roots.sort_by(|a, b| (b * step.z).partial_cmp(&(a * step.z)).unwrap());
    roots
}

/// The unit frame at the origin, at resolution `R = 24` for the dense tests.
fn unit() -> StoredPatchFrame {
    StoredPatchFrame {
        position: [0.0; 3],
        w: 1.0,
        u: [1.0, 0.0, 0.0],
        v: [0.0, 1.0, 0.0],
    }
}

/// A fully included tilted plane read from a frame tilted by 20° about `u`:
/// the texels the resample includes are exactly those whose line meets the
/// old surface in a dense search, and their heights match its crossing to a
/// code step. The search does not start from where the line crosses the flat
/// square, so the rows at the top and bottom edge, whose flat crossing lies
/// off the square, are not lost.
#[test]
fn a_tilted_plane_resamples_to_the_dense_reference() {
    let r = 24;
    let row: Vec<i8> = (0..r * r)
        .map(|i| {
            let s = (2 * (i % r) + 1) as f64 / r as f64 - 1.0;
            let t = 1.0 - (2 * (i / r) + 1) as f64 / r as f64;
            encode_patch_height(0.3 * s + 0.1 * t).unwrap()
        })
        .collect();
    let a = 20f32.to_radians();
    let new = StoredPatchFrame {
        v: [0.0, a.cos(), a.sin()],
        ..unit()
    };
    let old = unit();
    let (carry, heights) = carried(&old, &row, &new);
    assert!(
        matches!(carry, PatchSurfaceCarry::Resample { .. }),
        "{carry:?}"
    );
    let reference: Vec<Option<f64>> = (0..r * r)
        .map(|i| dense_crossings(&row, r, &new, i).first().copied())
        .collect();
    let gauge = {
        let c: Vec<f64> = sfmtool_sfmr_format::centre_texels(r)
            .into_iter()
            .filter_map(|(y, x)| reference[y * r + x])
            .collect();
        c.iter().sum::<f64>() / c.len() as f64
    };
    let mut included = 0;
    for (i, (&code, want)) in heights.iter().zip(&reference).enumerate() {
        let want = want.and_then(|l| encode_patch_height(l - gauge).ok());
        assert_eq!(
            code == PATCH_HEIGHT_EXCLUDED,
            want.is_none(),
            "texel {i}: {code} against {want:?}"
        );
        if let Some(w) = want {
            assert!((i32::from(code) - i32::from(w)).abs() <= 1, "texel {i}");
            included += 1;
        }
    }
    // The edge rows the flat-crossing start lost are among them.
    assert!(included > r * r - 2 * r, "{included}");
}

/// A hole under the point where a texel's line crosses the old flat square
/// does not exclude the texel where the line meets included surface
/// elsewhere.
#[test]
fn a_hole_under_the_flat_crossing_does_not_hide_the_surface() {
    let r = 24;
    let plane = |i: usize| 0.5 * ((2 * (i % r) + 1) as f64 / r as f64 - 1.0);
    let mut row: Vec<i8> = (0..r * r)
        .map(|i| encode_patch_height(plane(i)).unwrap())
        .collect();
    let a = 25f32.to_radians();
    let new = StoredPatchFrame {
        u: [a.cos(), 0.0, -a.sin()],
        ..unit()
    };
    // New texel (6, 18): its line crosses the flat square over an old
    // texel other than the one it meets the plane over; that one is made a
    // hole.
    let i = 6 * r + 18;
    let v3 =
        |a: [f32; 3]| nalgebra::Vector3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
    let (u, v) = (v3(new.u), v3(new.v));
    let n = u.cross(&v).normalize();
    let start =
        u * ((2 * 18 + 1) as f64 / r as f64 - 1.0) + v * (1.0 - (2 * 6 + 1) as f64 / r as f64);
    let flat = start + n * (-start.z / n.z);
    let texel_of = |p: nalgebra::Vector3<f64>| {
        let half = r as f64 / 2.0;
        (((1.0 - p.y) * half).floor() as usize) * r + ((p.x + 1.0) * half).floor() as usize
    };
    let hole = texel_of(flat);
    let crossing = dense_crossings(&row, r, &new, i)[0];
    let meet = texel_of(start + n * crossing);
    assert_ne!(hole, meet, "the fixture separates the two");
    row[hole] = PATCH_HEIGHT_EXCLUDED;
    let (carry, heights) = carried(&unit(), &row, &new);
    assert!(
        matches!(carry, PatchSurfaceCarry::Resample { .. }),
        "{carry:?}"
    );
    assert_ne!(
        heights[i], PATCH_HEIGHT_EXCLUDED,
        "texel {i} meets included surface"
    );
}

/// The search goes on past a stretch of the line with no surface under it:
/// where the part of a texel's line that is searched first, highest along
/// the old normal, lies over an excluded texel, the meeting below it is still
/// found, at the code a dense search gives. (The stretch searched is clipped
/// to the old square, so no part of it lies off the square.)
#[test]
fn the_search_goes_on_past_a_stretch_over_an_excluded_texel() {
    let r = 24;
    let plane = |i: usize| 0.5 * ((2 * (i % r) + 1) as f64 / r as f64 - 1.0);
    let mut row: Vec<i8> = (0..r * r)
        .map(|i| encode_patch_height(plane(i)).unwrap())
        .collect();
    let a = 25f32.to_radians();
    let new = StoredPatchFrame {
        u: [a.cos(), 0.0, -a.sin()],
        ..unit()
    };
    let v3 =
        |a: [f32; 3]| nalgebra::Vector3::new(f64::from(a[0]), f64::from(a[1]), f64::from(a[2]));
    let (u, v) = (v3(new.u), v3(new.v));
    let step = u.cross(&v).normalize();
    let texel_of = |p: nalgebra::Vector3<f64>| {
        let half = r as f64 / 2.0;
        (((1.0 - p.y) * half).floor() as usize) * r + ((p.x + 1.0) * half).floor() as usize
    };
    let i = 6 * r + 10;
    let start =
        u * ((2 * 10 + 1) as f64 / r as f64 - 1.0) + v * (1.0 - (2 * 6 + 1) as f64 / r as f64);
    let meeting = dense_crossings(&row, r, &new, i)[0];
    let meet = texel_of(start + step * meeting);
    // The first old texel the line passes over above the meeting, still
    // within the heights the old field holds and two texels from the meeting's
    // (so the bilinear cell the meeting lies in keeps every corner), is made a
    // hole.
    let high = row
        .iter()
        .filter_map(|&c| decode_patch_height(c))
        .fold(f32::MIN, f32::max);
    let apart = |a: usize, b: usize| (a % r).abs_diff(b % r).max((a / r).abs_diff(b / r)) >= 2;
    let hole = (1..4000)
        .map(|k| start + step * (meeting + k as f64 * 1e-3))
        .take_while(|p| p.z <= f64::from(high))
        .map(texel_of)
        .find(|&t| apart(t, meet))
        .expect("the line crosses another texel above the meeting");
    assert!(
        !sfmtool_sfmr_format::centre_texels(r)
            .into_iter()
            .any(|(y, x)| y * r + x == hole),
        "the hole is not a centre texel"
    );
    row[hole] = PATCH_HEIGHT_EXCLUDED;
    let crossings = dense_crossings(&row, r, &new, i);
    assert!(
        (crossings[0] - meeting).abs() < 1e-3,
        "the hole lies above the meeting, not on it"
    );
    let (carry, heights) = carried(&unit(), &row, &new);
    let PatchSurfaceCarry::Resample { .. } = carry else {
        panic!("{carry:?}");
    };
    let gauge = {
        let c: Vec<f64> = sfmtool_sfmr_format::centre_texels(r)
            .into_iter()
            .filter_map(|(y, x)| dense_crossings(&row, r, &new, y * r + x).first().copied())
            .collect();
        c.iter().sum::<f64>() / c.len() as f64
    };
    let want = encode_patch_height(meeting - gauge).unwrap();
    assert_ne!(
        heights[i], PATCH_HEIGHT_EXCLUDED,
        "texel {i} meets included surface"
    );
    assert!(
        (i32::from(heights[i]) - i32::from(want)).abs() <= 1,
        "texel {i}: {} against {want}",
        heights[i]
    );
}

/// Where a line meets the old surface more than once, the reading is the
/// meeting farthest along the old normal: the first surface met coming from
/// the side the surface faces.
#[test]
fn an_overhang_reads_the_surface_facing_the_observers() {
    let r = 24;
    // A step from +0.5 to -0.5 across the middle column, read along a line
    // that falls steeply across it.
    let row: Vec<i8> = (0..r * r)
        .map(|i| encode_patch_height(if i % r < r / 2 { 0.5 } else { -0.5 }).unwrap())
        .collect();
    let a = 70f32.to_radians();
    let new = StoredPatchFrame {
        position: [0.0, 0.0, 0.3],
        u: [a.cos(), 0.0, a.sin()],
        ..unit()
    };
    let old = resample::Frame::new(&unit()).unwrap();
    let frame = resample::Frame::new(&new).unwrap();
    let mut readings = vec![None; r * r];
    resample::resample_finite(&old, &row, &frame, r, &mut readings);
    let mut checked = 0;
    for (i, reading) in readings.iter().enumerate() {
        let roots = dense_crossings(&row, r, &new, i);
        if roots.len() < 2 {
            continue;
        }
        let (lambda, _) = reading.expect("a line that meets the surface has a reading");
        assert!(
            (lambda - roots[0]).abs() < 1e-3,
            "texel {i}: {lambda} against {roots:?}"
        );
        checked += 1;
    }
    assert!(
        checked > 0,
        "the fixture has lines that meet the surface twice"
    );
}

/// The heights are measured from the mean of the included centre texels:
/// where one centre reading falls outside `±1` once centred, it is excluded
/// and the mean taken again over the rest, so the stored centre is `0`; where
/// all of them do, nothing can be stored.
#[test]
fn the_centre_is_measured_again_when_a_centre_texel_falls_out_of_range() {
    let r = 4;
    let centre: Vec<usize> = sfmtool_sfmr_format::centre_texels(r)
        .into_iter()
        .map(|(y, x)| y * r + x)
        .collect();
    let mut readings: Vec<resample::Reading> = (0..r * r).map(|i| Some((0.2, i))).collect();
    // Centred on their mean 0.5, the last reading would be 1.5: out.
    readings[centre[3]] = Some((2.0, centre[3]));
    let mut heights = vec![0i8; r * r];
    let mut sources = vec![None; r * r];
    assert!(resample::encode_readings(
        &readings,
        r,
        &mut heights,
        &mut sources
    ));
    assert_eq!(heights[centre[3]], PATCH_HEIGHT_EXCLUDED);
    assert_eq!(sources[centre[3]], None);
    for &c in &centre[..3] {
        assert_eq!(heights[c], 0, "centre texel {c} measured from the rest");
    }
    // Centred on their mean 1.225 only 2.2 stays in range; centred on 2.2,
    // 2.9 and 2.7 would be in range again, but a centre texel once dropped
    // stays out, so the stored centre is the one texel left at `0`.
    for (k, &h) in [-2.9, 2.2, 2.9, 2.7].iter().enumerate() {
        readings[centre[k]] = Some((h, centre[k]));
    }
    assert!(resample::encode_readings(
        &readings,
        r,
        &mut heights,
        &mut sources
    ));
    let codes: Vec<i8> = centre.iter().map(|&c| heights[c]).collect();
    assert_eq!(
        codes,
        [
            PATCH_HEIGHT_EXCLUDED,
            0,
            PATCH_HEIGHT_EXCLUDED,
            PATCH_HEIGHT_EXCLUDED
        ]
    );
    // Every centre reading out of range once centred: nothing to store.
    for (k, &c) in centre.iter().enumerate() {
        readings[c] = Some((if k % 2 == 0 { 1.5 } else { -1.5 }, c));
    }
    assert!(!resample::encode_readings(
        &readings,
        r,
        &mut heights,
        &mut sources
    ));
}

/// `slope_at` is the derivative of `height_at`: a central difference of the
/// reading agrees with it inside each cell, including cells with an excluded
/// corner, and in the half texel past the outermost centres, where the
/// reading is clamped, the slope across the edge is `0`.
#[test]
fn slope_at_is_the_derivative_of_height_at() {
    const R: usize = 6;
    let codes: Vec<i8> = (0..R * R)
        .map(|i| {
            if i == 14 || i == 21 {
                PATCH_HEIGHT_EXCLUDED
            } else {
                ((i * 37) % 61) as i8 - 30
            }
        })
        .collect();
    let heights = PatchSurfaceHeights::from_codes(&codes, R).unwrap();
    let step = 1e-6;
    let mut checked = 0;
    let mut with_hole = 0;
    for a in 0..40 {
        for b in 0..40 {
            let (s, t) = (-0.99 + a as f64 * 0.0505, -0.99 + b as f64 * 0.0505);
            let Some([ds, dt]) = heights.slope_at(s, t) else {
                assert!(heights.height_at(s, t).is_none());
                continue;
            };
            let at = |s: f64, t: f64| heights.height_at(s, t).map(|(h, _)| h);
            let (Some(e), Some(w), Some(n), Some(so)) = (
                at(s + step, t),
                at(s - step, t),
                at(s, t + step),
                at(s, t - step),
            ) else {
                continue;
            };
            assert!(
                ((e - w) / (2.0 * step) - ds).abs() < 1e-5,
                "∂h/∂s at ({s}, {t})"
            );
            assert!(
                ((n - so) / (2.0 * step) - dt).abs() < 1e-5,
                "∂h/∂t at ({s}, {t})"
            );
            // The reading is clamped past the outermost centres.
            if s.abs() > 1.0 - 1.0 / R as f64 {
                assert_eq!(ds, 0.0);
            }
            if t.abs() > 1.0 - 1.0 / R as f64 {
                assert_eq!(dt, 0.0);
            }
            checked += 1;
            let gx = (s + 1.0) * R as f64 / 2.0 - 0.5;
            let gy = (1.0 - t) * R as f64 / 2.0 - 0.5;
            let corners = [(0, 0), (1, 0), (0, 1), (1, 1)].map(|(dx, dy)| {
                let x = (gx.floor() as i64 + dx).clamp(0, R as i64 - 1) as usize;
                let y = (gy.floor() as i64 + dy).clamp(0, R as i64 - 1) as usize;
                y * R + x
            });
            if corners.iter().any(|&k| codes[k] == PATCH_HEIGHT_EXCLUDED) {
                with_hole += 1;
            }
        }
    }
    assert!(
        checked > 1200 && with_hole > 60,
        "{checked} points, {with_hole} beside a hole"
    );
    // Off the surface there is no slope.
    assert_eq!(heights.slope_at(1.2, 0.0), None);
}

/// On the outermost texel centres, where the clamped reading meets the
/// interpolated one, `slope_at` takes the side of the higher `s` and of the
/// lower `t`: inside the centres on the left and top edges, outside them
/// (flat) on the right and bottom edges.
#[test]
fn slope_at_takes_the_higher_s_and_lower_t_side_on_the_outermost_centres() {
    const R: usize = 4;
    // h = 0.1 x + 0.2 y at texel (y, x): rising along s and falling along t.
    let codes: Vec<i8> = (0..R * R)
        .map(|i| encode_patch_height(0.1 * (i % R) as f64 + 0.2 * (i / R) as f64).unwrap())
        .collect();
    let heights = PatchSurfaceHeights::from_codes(&codes, R).unwrap();
    let edge = 1.0 - 1.0 / R as f64;
    let [ds, dt] = heights.slope_at(-edge, edge).unwrap();
    assert!(
        ds > 0.1 && dt < -0.2,
        "{ds}, {dt} on the left and top centres"
    );
    let [ds, dt] = heights.slope_at(edge, -edge).unwrap();
    assert_eq!([ds, dt], [0.0, 0.0], "on the right and bottom centres");
}
