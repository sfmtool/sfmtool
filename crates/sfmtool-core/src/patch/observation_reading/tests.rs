// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The observation readings of a reconstruction that holds a patch surface,
//! on `seoul_bull_sculpture`'s photographs: unmeasured patches read as they
//! do without a surface, byte for byte, and a measured patch is read through
//! its surface by every writer of the column.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use sfmtool_sfmr_format::{
    encode_patch_height, PatchSurfaceColumns, PatchSurfaceStatus, PATCH_HEIGHT_EXCLUDED,
};

use super::*;
use crate::camera::sampler::test_pool;
use crate::camera::{PhotographCache, PhotographCacheOptions, TiledPhotograph};
use crate::geometry::RigidTransform;
use crate::patch::display_bitmaps::render_patch_bitmap_column;
use crate::patch::normal_refine::PatchWindow;
use crate::patch::stored_bitmap::{render_observation_tile, BitmapSurface};

const R: usize = 24;

/// The ground truth with the bitmaps and references the display render gives
/// it, so the readings have a stored bitmap to score against.
fn seoul_bull() -> SfmrReconstruction {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v01.sfmr",
    );
    let mut recon =
        SfmrReconstruction::load(&path, &Progress::none()).expect("the ground truth loads");
    let cache = PhotographCache::new(PhotographCacheOptions {
        budget_bytes: 1 << 30,
        ..Default::default()
    });
    let column = render_patch_bitmap_column(&recon, &cache, test_pool(), &Progress::none())
        .unwrap()
        .unwrap();
    recon.point_set.patch_bitmaps_y_x_rgba = Some(Arc::new(column.bitmaps));
    recon.point_set.reference_observations = Some(column.reference_observations);
    recon
}

/// The photographs of `recon`'s images and what projects into them.
struct Photographs {
    cameras: Vec<crate::camera::CameraIntrinsics>,
    poses: Vec<RigidTransform>,
    sources: Vec<Arc<TiledPhotograph>>,
}

impl Photographs {
    fn of(recon: &SfmrReconstruction) -> Self {
        let images = &recon.image_set.images;
        let paths: Vec<PathBuf> = images
            .iter()
            .map(|i| recon.workspace_dir.join(&i.name))
            .collect();
        let refs: Vec<&Path> = paths.iter().map(PathBuf::as_path).collect();
        let cache = PhotographCache::new(PhotographCacheOptions {
            budget_bytes: 1 << 30,
            ..Default::default()
        });
        let (found, _) = cache.get_many(&refs, &Progress::none()).unwrap();
        Self {
            cameras: recon
                .image_set
                .all_image_intrinsics()
                .into_iter()
                .map(std::borrow::Cow::into_owned)
                .collect(),
            poses: images
                .iter()
                .map(|image| {
                    let q = image.quaternion_wxyz;
                    let t = image.translation_xyz;
                    RigidTransform::from_wxyz_translation([q.w, q.i, q.j, q.k], [t.x, t.y, t.z])
                })
                .collect(),
            sources: found.into_iter().map(Option::unwrap).collect(),
        }
    }

    fn views(&self) -> Vec<ProjectedImage<'_>> {
        (0..self.cameras.len())
            .map(|i| ProjectedImage {
                camera: &self.cameras[i],
                cam_from_world: &self.poses[i],
                source: &self.sources[i],
            })
            .collect()
    }
}

/// `recon` with a patch surface whose every patch is unmeasured.
fn with_unmeasured_surface(mut recon: SfmrReconstruction) -> SfmrReconstruction {
    let set = &mut recon.point_set;
    let has: Vec<bool> = (0..set.points.len())
        .map(|p| {
            set.stored_patch_frame(p)
                .is_some_and(|f| f.has_patch_surface())
        })
        .collect();
    let points: Vec<u32> = set.tracks.iter().map(|t| t.point_index).collect();
    set.patch_surface = Some(Arc::new(
        PatchSurfaceColumns::default_rows(R, &has, &points).unwrap(),
    ));
    set.validate_patch_surface().unwrap();
    recon
}

/// `recon`'s surface with `edit` applied to its columns.
fn edit_surface(
    mut recon: SfmrReconstruction,
    edit: impl FnOnce(&mut PatchSurfaceColumns, &PointSet),
) -> SfmrReconstruction {
    let mut columns = (**recon.point_set.patch_surface.as_ref().unwrap()).clone();
    edit(&mut columns, &recon.point_set);
    recon.point_set.patch_surface = Some(Arc::new(columns));
    recon.point_set.validate_patch_surface().unwrap();
    recon
}

use crate::reconstruction::PointSet;

/// The texel a hole leaves out.
const HOLE: (usize, usize) = (4, 18);

/// Point `p` measured on the tilted plane `h = 0.3·s` with the texel [`HOLE`]
/// excluded, and its observation at `half_unseen` seeing only the left half
/// of the patch.
fn measure(columns: &mut PatchSurfaceColumns, set: &PointSet, p: usize, half_unseen: usize) {
    columns.status[p] = PatchSurfaceStatus::Measured.code();
    for y in 0..R {
        for x in 0..R {
            let s = (2 * x + 1) as f64 / R as f64 - 1.0;
            columns.height_codes_y_x[[p, y, x]] = if (y, x) == HOLE {
                PATCH_HEIGHT_EXCLUDED
            } else {
                encode_patch_height(0.3 * s).unwrap()
            };
        }
    }
    let clear = |columns: &mut PatchSurfaceColumns, j: usize, i: usize| {
        columns.visibility_y_x_bits[[j, i / 8]] &= !(1 << (i % 8));
    };
    for j in set.observation_offsets[p]..set.observation_offsets[p + 1] {
        clear(columns, j, HOLE.0 * R + HOLE.1);
    }
    for i in 0..R * R {
        if i % R >= R / 2 {
            clear(columns, set.observation_offsets[p] + half_unseen, i);
        }
    }
}

fn read(recon: &SfmrReconstruction, photographs: &Photographs) -> ObservationReadings {
    let views: Vec<Option<ProjectedImage<'_>>> =
        photographs.views().into_iter().map(Some).collect();
    read_cloud_observations(
        &PatchCloud::from_stored_patch_frames(recon)
            .unwrap()
            .unwrap(),
        recon,
        &views,
        test_pool(),
        R,
        SamplerChoice::per_view(),
        &Progress::none(),
    )
    .unwrap()
}

/// The rows' bytes, so `NaN`s compare equal to themselves.
fn bits(rows: &[ObservationReading]) -> Vec<[u32; 11]> {
    rows.iter()
        .map(|r| {
            [
                r.ellipse_axes[0].to_bits(),
                r.ellipse_axes[1].to_bits(),
                u32::from(r.ellipse_axes_is_at_least[0])
                    | u32::from(r.ellipse_axes_is_at_least[1]) << 1,
                r.ellipse_major_angle.to_bits(),
                r.cos_view_angle.to_bits(),
                r.tilt_angle.to_bits(),
                r.zoom[0].to_bits(),
                r.zoom[1].to_bits(),
                r.plain_bitmap_zncc.to_bits(),
                r.blur_matched_bitmap_zncc.to_bits(),
                0,
            ]
        })
        .collect()
}

/// A point other than the first with at least four observations, a stored
/// reference and a bitmap wholly on its photograph.
fn a_point(recon: &SfmrReconstruction) -> usize {
    let set = &recon.point_set;
    let bitmaps = set.patch_bitmaps_y_x_rgba.as_ref().unwrap();
    (1..recon.point_count())
        .find(|&p| {
            set.observation_offsets[p + 1] - set.observation_offsets[p] >= 4
                && set.reference_observations.as_ref().unwrap()[p] >= 0
                && bitmaps
                    .slice(ndarray::s![p, .., .., 3])
                    .iter()
                    .all(|&a| a == 255)
        })
        .unwrap()
}

/// An observation of `p` other than its reference.
fn not_the_reference(recon: &SfmrReconstruction, p: usize) -> usize {
    let reference = recon.point_set.reference_observations.as_ref().unwrap()[p];
    if reference == 0 {
        1
    } else {
        0
    }
}

/// Unmeasured patches read every observation byte for byte as a
/// reconstruction with no patch surface does. Measured ones with the default
/// rows render the same tiles, so every reading of the tile is the same, but
/// their scores weigh every sample that carries data equally, the corners of
/// the square included, where the flat square's weigh them by the round
/// window.
#[test]
fn unmeasured_and_default_measured_patches_read_as_without_a_surface() {
    let plain = seoul_bull();
    let photographs = Photographs::of(&plain);
    let want = read(&plain, &photographs);
    let unmeasured = with_unmeasured_surface(plain.clone());
    let got = read(&unmeasured, &photographs);
    assert_eq!(got.options, want.options);
    assert_eq!(bits(&got.rows), bits(&want.rows));
    let measured = edit_surface(unmeasured, |columns, set| {
        for p in 0..set.points.len() {
            if set
                .stored_patch_frame(p)
                .is_some_and(|f| f.has_patch_surface())
            {
                columns.status[p] = PatchSurfaceStatus::Measured.code();
            }
        }
    });
    // A measured point keeps its surface where its field is flat and seen
    // whole, so every operation reads it as measured.
    let set = &measured.point_set;
    let mut flat_measured = 0;
    for p in 0..set.points.len() {
        if !set.patch_surface_is_measured(p) {
            continue;
        }
        flat_measured += 1;
        assert!(
            BitmapSurface::of_new_observation(set, p).is_some(),
            "point {p}"
        );
        for j in set.observation_offsets[p]..set.observation_offsets[p + 1] {
            let surface = BitmapSurface::of_observation(set, p, j).expect("a surface");
            assert!(surface.heights.is_flat() && surface.visible.iter().all(|&v| v));
        }
    }
    assert!(flat_measured > 100, "{flat_measured}");
    let got = read(&measured, &photographs);
    let (got_bits, want_bits) = (bits(&got.rows), bits(&want.rows));
    for (j, (g, w)) in got_bits.iter().zip(&want_bits).enumerate() {
        assert_eq!(g[..8], w[..8], "observation {j}");
    }
    let scored: Vec<usize> = (0..want.rows.len())
        .filter(|&j| {
            let z = want.rows[j].plain_bitmap_zncc;
            z.is_finite() && z < 1.0
        })
        .collect();
    let changed = scored
        .iter()
        .filter(|&&j| got_bits[j][8] != want_bits[j][8])
        .count();
    assert!(scored.len() > 900, "{} scored", scored.len());
    assert!(
        changed * 10 > scored.len() * 9,
        "{changed} of {} scores changed",
        scored.len()
    );
    assert!(want.rows.iter().filter(|r| r.is_measured()).count() > 1000);
}

/// A measured point's observations are read on their tiles through its
/// surface, over the texels each sees, and no other point's rows change. The
/// point of an edited reconstruction gives each observation the same surface
/// (`BitmapSurface::of_point_view`).
#[test]
fn a_measured_point_is_read_through_its_surface_and_no_other_row_changes() {
    let plain = seoul_bull();
    let photographs = Photographs::of(&plain);
    let p = a_point(&plain);
    let half = not_the_reference(&plain, p);
    let unmeasured = with_unmeasured_surface(plain);
    let want = read(&unmeasured, &photographs);
    let recon = edit_surface(unmeasured, |columns, set| measure(columns, set, p, half));
    let got = read(&recon, &photographs);
    let set = &recon.point_set;
    let (start, end) = (set.observation_offsets[p], set.observation_offsets[p + 1]);
    let (got_bits, want_bits) = (bits(&got.rows), bits(&want.rows));
    for j in 0..set.tracks.len() {
        if !(start..end).contains(&j) {
            assert_eq!(got_bits[j], want_bits[j], "observation {j}");
        }
    }
    let reference = set.reference_observations.as_ref().unwrap()[p] as usize;
    let keypoints = recon.keypoints_xy().unwrap();
    let cloud = PatchCloud::from_stored_patch_frames(&recon)
        .unwrap()
        .unwrap();
    let views = photographs.views();
    for (k, j) in (start..end).enumerate() {
        if k == reference {
            continue;
        }
        assert_ne!(got_bits[j], want_bits[j], "observation {j}");
        // The row is the reading of the observation's tile through the
        // surface, whose zoom is the displaced mapping's.
        let view = &views[set.tracks[j].image_index as usize];
        let surface = BitmapSurface::of_observation(set, p, j).unwrap();
        assert_eq!(
            surface.visible.iter().filter(|&&v| !v).count(),
            if k == half { R * R / 2 } else { 1 }
        );
        let keypoint = [f64::from(keypoints[[j, 0]]), f64::from(keypoints[[j, 1]])];
        let tile = render_observation_tile(
            cloud.patch(p),
            Some(&surface),
            view,
            &mut ViewRegions::new(view.source, test_pool()),
            Some(keypoint),
            R,
            SamplerChoice::per_view(),
            &Progress::none(),
        )
        .unwrap();
        assert_eq!(
            tile.valid.iter().filter(|&&v| v).count(),
            if k == half { R * R / 2 } else { R * R - 1 }
        );
        let zoom = zoom_of_jacobian(tile.jacobian.unwrap()).map(|z| z as f32);
        assert_eq!(got.rows[j].zoom, zoom, "observation {j}");
        assert!(got.rows[j].blur_matched_bitmap_zncc.is_finite());
        // Its scores weigh every sample that carries data equally, not by
        // the round window.
        let bitmaps = set.patch_bitmaps_y_x_rgba.as_ref().unwrap();
        let planes = stored_bitmap_planes(bitmaps.index_axis(ndarray::Axis(0), p)).unwrap();
        let read_with = |window: PatchWindow| {
            read_view_tile(&tile, Some(&mut BitmapScorer::new(&planes, window)), false).unwrap()
        };
        let uniform = read_with(PatchWindow::Uniform);
        assert_eq!(bits(&got.rows[j..=j]), bits(&[uniform]), "observation {j}");
        let disc = read_with(MemberCoherenceParams::default().window);
        assert_ne!(
            got.rows[j].plain_bitmap_zncc, disc.plain_bitmap_zncc,
            "observation {j}"
        );
    }
    // The same surfaces read through the point of an edited reconstruction,
    // by the index into its own track; none past the track or at another
    // resolution than the surface's.
    let edited = crate::EditedReconstruction::new(Arc::new(recon.clone()));
    let view = edited.point(p as u32).expect("a live point");
    // An excluded texel's height is NaN, so the surfaces compare by their
    // printed form.
    for (k, j) in (start..end).enumerate() {
        let got = BitmapSurface::of_point_view(&view, k, R).expect("a surface");
        let want = BitmapSurface::of_observation(set, p, j).expect("a surface");
        assert_eq!(format!("{got:?}"), format!("{want:?}"), "observation {k}");
        assert_eq!(BitmapSurface::of_point_view(&view, k, R + 1), None);
    }
    assert_eq!(BitmapSurface::of_point_view(&view, end - start, R), None);
    assert_eq!(BitmapSurface::of_point_view(&view, usize::MAX, R), None);
}

/// `--refine-normals`' run with the grown plane, which measures no surface,
/// stores a measured point it turns unmeasured, with the bitmap and readings
/// of its flat square in its new frame: the bitmap a flat render of the value
/// it returns gives, the one the run without a surface stores, with colour at
/// the texel the surface excluded, and the readings a reader of the column
/// takes. An unmeasured point, and every point of the run on an
/// unmeasured surface, stores what the run without a surface stores.
#[test]
fn refine_normals_stores_a_measured_point_it_turns_as_its_flat_square() {
    use crate::bench::{
        refine_normals, GrownPlaneNormalOptions, RefineNormalsOptions, RefineNormalsStep,
    };
    use crate::patch::keypoint_subpixel::KeypointSubpixelParams;
    use crate::patch::stored_bitmap::{render_patch_cloud_bitmaps, UnreferencedPoints};

    let plain = seoul_bull();
    let photographs = Photographs::of(&plain);
    let views = photographs.views();
    let p = a_point(&plain);
    let q = (p + 1..plain.point_count())
        .find(|&q| a_point_ok(&plain, q))
        .unwrap();
    let half = not_the_reference(&plain, p);
    let mut plain = plain;
    plain.point_set.observation_readings = Some(read(&plain, &photographs));
    let options = RefineNormalsOptions {
        point_indexes: Some(vec![p as u32, q as u32]),
        step: RefineNormalsStep::GrownPlane(GrownPlaneNormalOptions::default()),
    };
    let run = |recon: &SfmrReconstruction| {
        refine_normals(recon, &views, test_pool(), &options, &Progress::none()).unwrap()
    };
    let (flat, _) = run(&plain);
    let unmeasured = with_unmeasured_surface(plain.clone());
    let recon = edit_surface(unmeasured.clone(), |columns, set| {
        measure(columns, set, p, half)
    });
    let (out, report) = run(&recon);
    let (unmeasured_out, _) = run(&unmeasured);
    assert_eq!(report.discarded_surfaces, 1, "{report:?}");
    assert!(report.point(p as u32).unwrap().surface_discarded);
    let set = &out.point_set;
    let surface = set.patch_surface().unwrap();
    assert_eq!(surface.status_of(p), Some(PatchSurfaceStatus::Unmeasured));
    assert!(surface
        .height_codes_y_x
        .index_axis(ndarray::Axis(0), p)
        .iter()
        .all(|&c| c == 0));
    assert_ne!(
        set.patch_u_halfvec_xyz.as_ref().unwrap().row(p),
        recon.point_set.patch_u_halfvec_xyz.as_ref().unwrap().row(p),
        "the run turned the point"
    );
    let bitmap = |recon: &SfmrReconstruction, p: usize| {
        recon
            .point_set
            .patch_bitmaps_y_x_rgba
            .as_ref()
            .unwrap()
            .index_axis(ndarray::Axis(0), p)
            .to_owned()
    };
    // The bitmap is the flat render of the point's reference in its new
    // frame, the one the run without a surface stores.
    let views_opt: Vec<Option<ProjectedImage<'_>>> = views.iter().copied().map(Some).collect();
    let cloud = PatchCloud::from_stored_patch_frames(&out).unwrap().unwrap();
    let rendered = render_patch_cloud_bitmaps(
        &cloud,
        &out,
        &views_opt,
        test_pool(),
        &KeypointSubpixelParams {
            resolution: R as u32,
            ..Default::default()
        },
        UnreferencedPoints::Skip,
        &Progress::none(),
    )
    .unwrap();
    assert_eq!(
        bitmap(&out, p),
        rendered.bitmaps.index_axis(ndarray::Axis(0), p)
    );
    assert_eq!(bitmap(&out, p), bitmap(&flat, p));
    assert!(bitmap(&out, p)[[HOLE.0, HOLE.1, 3]] > 0);
    // Its readings are those a reader of the column takes of `out`: the run
    // reads the point again on its flat square, where the step's evaluation,
    // whose rows the run without a surface stores, sums the ellipse from its
    // nine cells and rounds otherwise.
    let reread = read(&out, &photographs);
    let range = set.observation_offsets[p]..set.observation_offsets[p + 1];
    let readings = set.observation_readings.as_ref().unwrap();
    assert_eq!(
        bits(&readings.rows[range.clone()]),
        bits(&reread.rows[range])
    );
    let flat_rows = &flat.point_set.observation_readings.as_ref().unwrap().rows;
    // The unmeasured point, and every point of the run on an unmeasured
    // surface, stores what the run without a surface stores.
    assert_eq!(bitmap(&out, q), bitmap(&flat, q));
    let r = q;
    let range = set.observation_offsets[r]..set.observation_offsets[r + 1];
    assert_eq!(bits(&readings.rows[range.clone()]), bits(&flat_rows[range]));
    assert_eq!(
        unmeasured_out.point_set.patch_bitmaps_y_x_rgba,
        flat.point_set.patch_bitmaps_y_x_rgba
    );
    assert_eq!(
        bits(
            &unmeasured_out
                .point_set
                .observation_readings
                .as_ref()
                .unwrap()
                .rows
        ),
        bits(flat_rows)
    );
}

fn a_point_ok(recon: &SfmrReconstruction, q: usize) -> bool {
    let set = &recon.point_set;
    set.observation_offsets[q + 1] - set.observation_offsets[q] >= 3
        && set.reference_observations.as_ref().unwrap()[q] >= 0
}

/// `refit_points` stores, for a point it moved whose patch the carry left
/// measured, the bitmap and readings a render of the value it returns gives
/// through the surface; with every patch unmeasured it stores what it stores
/// without a surface.
#[test]
fn refit_points_stores_a_measured_points_bitmap_and_readings_through_its_surface() {
    use crate::bench::{refit_points, RefitPointsOptions};

    let mut plain = seoul_bull();
    let photographs = Photographs::of(&plain);
    let views = photographs.views();
    plain.point_set.observation_readings = Some(read(&plain, &photographs));
    let p = a_point(&plain);
    let half = not_the_reference(&plain, p);
    let run = |recon: &SfmrReconstruction| {
        refit_points(
            recon,
            &views,
            test_pool(),
            &RefitPointsOptions::default(),
            &Progress::none(),
        )
        .unwrap()
        .0
    };
    let flat = run(&plain);
    let unmeasured = with_unmeasured_surface(plain);
    let unmeasured_out = run(&unmeasured);
    assert_eq!(
        unmeasured_out.point_set.patch_bitmaps_y_x_rgba,
        flat.point_set.patch_bitmaps_y_x_rgba
    );
    let flat_rows = &flat.point_set.observation_readings.as_ref().unwrap().rows;
    assert_eq!(
        bits(
            &unmeasured_out
                .point_set
                .observation_readings
                .as_ref()
                .unwrap()
                .rows
        ),
        bits(flat_rows)
    );
    let recon = edit_surface(unmeasured, |columns, set| measure(columns, set, p, half));
    let out = run(&recon);
    let set = &out.point_set;
    assert_eq!(
        set.patch_surface().unwrap().status_of(p),
        Some(PatchSurfaceStatus::Measured)
    );
    let range = set.observation_offsets[p]..set.observation_offsets[p + 1];
    let readings = &set.observation_readings.as_ref().unwrap().rows;
    assert_eq!(
        bits(&readings[range.clone()]),
        bits(&read(&out, &photographs).rows[range.clone()])
    );
    assert_ne!(bits(&readings[range.clone()]), bits(&flat_rows[range]));
    let bitmaps = set.patch_bitmaps_y_x_rgba.as_ref().unwrap();
    assert_eq!(bitmaps[[p, HOLE.0, HOLE.1, 3]], 0);
    // Every other point stores what the run without a surface stores.
    let flat_bitmaps = flat.point_set.patch_bitmaps_y_x_rgba.as_ref().unwrap();
    for other in (0..out.point_count()).filter(|&o| o != p) {
        assert_eq!(
            bitmaps.index_axis(ndarray::Axis(0), other),
            flat_bitmaps.index_axis(ndarray::Axis(0), other),
            "point {other}"
        );
    }
}

/// A measured point whose reference observation does not see the centre
/// texels has no colour there in its bitmap, so the refit's record, whose
/// bitmap the evaluation rendered through the surface, keeps the colour the
/// point had, and the run that renders it again through its surface keeps
/// that colour rather than storing black. A run without the surface stores
/// the flat bitmap's centre.
#[test]
fn a_measured_point_whose_reference_does_not_see_its_centre_keeps_its_colour() {
    use crate::bench::{refit_points, RefitPointsOptions};

    let mut plain = seoul_bull();
    let photographs = Photographs::of(&plain);
    let views = photographs.views();
    plain.point_set.observation_readings = Some(read(&plain, &photographs));
    let p = a_point(&plain);
    let half = not_the_reference(&plain, p);
    let reference = plain.point_set.reference_observations.as_ref().unwrap()[p] as usize;
    let run = |recon: &SfmrReconstruction| {
        refit_points(
            recon,
            &views,
            test_pool(),
            &RefitPointsOptions::default(),
            &Progress::none(),
        )
        .unwrap()
        .0
    };
    let colour = run(&plain).point_set.points[p].color;
    assert_ne!(colour, [0, 0, 0]);
    let recon = edit_surface(with_unmeasured_surface(plain), |columns, set| {
        measure(columns, set, p, half);
        let j = set.observation_offsets[p] + reference;
        for (y, x) in [(11, 11), (11, 12), (12, 11), (12, 12)] {
            let i = y * R + x;
            columns.visibility_y_x_bits[[j, i / 8]] &= !(1 << (i % 8));
        }
    });
    let had = recon.point_set.points[p].color;
    assert_ne!(had, [0, 0, 0]);
    let out = run(&recon);
    let set = &out.point_set;
    assert_eq!(
        set.patch_surface().unwrap().status_of(p),
        Some(PatchSurfaceStatus::Measured)
    );
    let bitmaps = set.patch_bitmaps_y_x_rgba.as_ref().unwrap();
    assert_eq!(
        bitmaps[[p, R / 2, R / 2, 3]],
        0,
        "the centre carries no colour"
    );
    assert_ne!(
        bitmaps.index_axis(ndarray::Axis(0), p),
        recon
            .point_set
            .patch_bitmaps_y_x_rgba
            .as_ref()
            .unwrap()
            .index_axis(ndarray::Axis(0), p),
        "the bitmap was rendered again"
    );
    assert_eq!(set.points[p].color, had);
}

/// The `patches` counts arrive in order whichever worker finishes a patch
/// first: a sink that holds an earlier count longer than a later one, as a
/// slow sink on a busy machine might, still records them in order, since the
/// read and the render of the stored bitmaps report through `PatchCounter`,
/// which reports under its lock. Eight patches of the ground truth, read
/// without bitmaps and then rendered, on four workers.
#[test]
fn the_counts_of_patches_arrive_in_order_from_parallel_workers() {
    use crate::patch::keypoint_subpixel::KeypointSubpixelParams;
    use crate::patch::stored_bitmap::{render_patch_cloud_bitmaps, UnreferencedPoints};

    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(
        "../../test-data/images/seoul_bull_sculpture/seoul_bull_sculpture_ground_truth_v01.sfmr",
    );
    let recon = SfmrReconstruction::load(&path, &Progress::none()).unwrap();
    let photographs = Photographs::of(&recon);
    let views: Vec<Option<ProjectedImage<'_>>> =
        photographs.views().into_iter().map(Some).collect();
    let whole = PatchCloud::from_stored_patch_frames(&recon)
        .unwrap()
        .unwrap();
    let cloud = PatchCloud {
        patches: whole.patches[..8].to_vec(),
        point_indexes: whole.point_indexes[..8].to_vec(),
    };
    let counts = std::sync::Mutex::new(Vec::new());
    let sink = |event: crate::progress::Event<'_>| {
        if let crate::progress::Event::Count { done, .. } = event {
            // The first counts wait longest before they are recorded, so a
            // count reported beside one of them without the lock would be
            // recorded first.
            std::thread::sleep(std::time::Duration::from_millis(5 * (8 - done)));
            counts.lock().unwrap().push(done);
        }
    };
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let check = |what: &str| {
        let counts = std::mem::take(&mut *counts.lock().unwrap());
        assert!(
            counts.windows(2).all(|w| w[0] < w[1]),
            "{what}: counts out of order: {counts:?}"
        );
        assert_eq!(counts.last(), Some(&8), "{what}");
    };
    pool.install(|| {
        read_cloud_observations(
            &cloud,
            &recon,
            &views,
            test_pool(),
            R,
            SamplerChoice::per_view(),
            &Progress::to(&sink),
        )
    })
    .unwrap();
    check("the read");
    pool.install(|| {
        render_patch_cloud_bitmaps(
            &cloud,
            &recon,
            &views,
            test_pool(),
            &KeypointSubpixelParams {
                resolution: R as u32,
                ..KeypointSubpixelParams::default()
            },
            UnreferencedPoints::Pick,
            &Progress::to(&sink),
        )
    })
    .unwrap();
    check("the render");
}
