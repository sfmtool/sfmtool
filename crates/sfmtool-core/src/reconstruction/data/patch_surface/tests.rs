// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

use std::sync::Arc;

use super::test_support::{
    assert_kept_or_reset_in_place, default_rows, surface_rows, with_test_patch_surface,
};
use super::*;
use crate::reconstruction::{SfmrReconstruction, TrackObservation};
use crate::Se3Transform;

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

#[test]
fn a_patch_keeps_its_rows_only_where_its_frame_is_unchanged() {
    let old = frame_at(5.0);
    let mut heights = [99i8; 16];
    let carry = |new: &StoredPatchFrame, edit, heights: &mut [i8]| {
        carry_patch_surface_rows(Some((&old, &ROW)), new, edit, heights)
    };
    assert_eq!(
        carry(&old, PatchFrameEdit::Compared, &mut heights),
        PatchSurfaceCarry::Keep
    );
    assert_eq!(heights, ROW);

    // A moved centre, a resized u and a turned v each make another patch.
    let moved = frame_at(5.5);
    let resized = StoredPatchFrame {
        u: [0.2, 0.0, 0.0],
        ..old
    };
    let turned = StoredPatchFrame {
        v: [0.0, 0.1, 0.01],
        ..old
    };
    for new in [moved, resized, turned] {
        heights = [99; 16];
        assert_eq!(
            carry(&new, PatchFrameEdit::Compared, &mut heights),
            PatchSurfaceCarry::Reset
        );
        assert_eq!(heights, [0; 16], "the default: every texel at height 0");
    }

    // A similarity of positive scale keeps them, wherever it puts the frame.
    heights = [99; 16];
    assert_eq!(
        carry(&moved, PatchFrameEdit::PositiveSimilarity, &mut heights),
        PatchSurfaceCarry::Keep
    );
    assert_eq!(heights, ROW);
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
        PatchSurfaceCarry::Keep,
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
        carry_visibility_row(carry, &frame, &ROW, old, &mut row);
        assert_eq!(row, default, "{carry:?}");
    }
    let reset = [0i8; 16];
    carry_visibility_row(PatchSurfaceCarry::Reset, &frame, &reset, None, &mut row);
    assert_eq!(row, [0xFF, 0xFF]);

    // An observation of a point with no patch surface stores the zero row.
    let no_patch = StoredPatchFrame {
        u: [0.0; 3],
        ..frame
    };
    carry_visibility_row(PatchSurfaceCarry::Reset, &no_patch, &reset, None, &mut row);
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
    new.carry_patch_surface(old, &sources, &rows, PatchFrameEdit::Compared);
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
    same.carry_patch_surface_in_place(&recon.point_set, PatchFrameEdit::Compared);
    assert!(Arc::ptr_eq(
        same.patch_surface.as_ref().unwrap(),
        recon.point_set.patch_surface.as_ref().unwrap()
    ));
}

#[test]
fn a_value_without_a_surface_or_a_patch_frame_carries_none() {
    let plain = SfmrReconstruction::demo(12);
    let mut out = plain.point_set.clone();
    out.carry_patch_surface_in_place(&plain.point_set, PatchFrameEdit::Compared);
    assert!(out.patch_surface.is_none(), "an edit never gives a surface");

    let recon = surfaced(12);
    let mut framed_off = recon.point_set.clone();
    framed_off.patch_u_halfvec_xyz = None;
    framed_off.patch_v_halfvec_xyz = None;
    framed_off.carry_patch_surface_in_place(&recon.point_set, PatchFrameEdit::Compared);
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
    out.carry_patch_surface_in_place(&recon.point_set, PatchFrameEdit::Compared);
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

    out.carry_patch_surface_in_place(&recon.point_set, PatchFrameEdit::Compared);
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
    let (kept, reset) = assert_kept_or_reset_in_place(
        &recon.point_set,
        &moved.point_set,
        PatchFrameEdit::PositiveSimilarity,
    );
    assert_eq!((kept, reset), (11, 0));

    let reflected = recon.apply_se3_transform(&Se3Transform {
        scale: -1.0,
        ..transform.clone()
    });
    let (kept, reset) = assert_kept_or_reset_in_place(
        &recon.point_set,
        &reflected.point_set,
        PatchFrameEdit::Compared,
    );
    assert_eq!((kept, reset), (0, 11));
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
    new.carry_patch_surface_in_place(old, PatchFrameEdit::Compared);
    new.validate_patch_surface().unwrap();
    for p in 0..12 {
        assert_eq!(surface_rows(&new, p), surface_rows(old, p), "point {p}");
    }
    assert_eq!(surface_rows(&new, 12), default_rows(&new, 12));
}
