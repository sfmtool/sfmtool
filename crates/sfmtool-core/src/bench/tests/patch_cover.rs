// Copyright The SfM Tool Authors
// SPDX-License-Identifier: Apache-2.0

//! The patch cover, on a textured plane seen by six pinholes that look at it
//! from 25 degrees off its normal, with a grid of small patches on it to
//! start from: where the cover's patches lie, how large they are and what
//! they record, their colours, where they stop, the move at the end, the
//! thread count, what each start can end as, when the run stops, the
//! photographs a size is measured from, a point that hides a patch, what is
//! kept of the input, the points that are no start, the refusals of a whole
//! run, the stages and cancellation.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

use ndarray::Array1;
use sfmtool_sfmr_format::{
    FramesMetadata, PatchSurfaceStatus, RigDefinition, RigFrameData, RigsMetadata,
    PATCH_HEIGHT_EXCLUDED,
};

use super::fill_surface_gaps::{value_of, Tile};
use super::scene::{Scene, WORLD};
use super::textured_scene::{camera, centres, grain, plane, DISTANCE};
use super::*;
use crate::bench::{
    build_patch_cover, build_patch_cover_preconditions, CoverStart, PatchCoverError,
    PatchCoverOptions, PatchCoverReport, PatchCoverStop, SizeOutcome, StartOutcome,
};
use crate::camera::image::Gamma;
use crate::camera::remap::{ImageU8, ImageU8Pyramid};
use crate::camera::sampler::SamplerChoice;
use crate::camera::{
    CameraModel, PhotographReadError, RollingShutterScanlines, TileKey, TiledPhotograph,
};
use crate::patch::member_coherence::MemberCoherenceParams;
use crate::patch::normal_refine::ProjectedImage;
use crate::progress::Event;
use crate::reconstruction::data::{
    observation_reading_options, ImageSet, ObservationReadings, PerImageAdjustments,
    PointConstraintColumns,
};

/// The starts' half-extent: 5 px, far under the smallest cover patch.
const HALF: f64 = 0.1;
/// Texels a side of a cover patch.
const R: usize = 24;

/// The plane's normal, toward the cameras.
fn normal() -> Vector3<f64> {
    Vector3::new(0.0, 0.0, -1.0)
}

fn scene_of(surface: impl Fn([f64; 3], [f64; 3]) -> f64) -> Scene {
    let azimuths = [0.0, 60.0, 120.0, 180.0, 240.0, 300.0];
    let centres = centres(normal(), 25.0, &azimuths, DISTANCE);
    Scene::looking_at(&centres, WORLD, camera(), surface)
}

/// The plane's scene, which every test only reads.
fn scene() -> &'static Scene {
    static SCENE: OnceLock<Scene> = OnceLock::new();
    SCENE.get_or_init(|| scene_of(plane(normal(), 30.0, 2.0)))
}

/// A small patch on the plane, `(x, y)` from [`WORLD`], seen by every image.
fn tile(x: f64, y: f64) -> Tile {
    Tile {
        centre: WORLD + Vector3::new(x, y, 0.0),
        normal: normal(),
        half: HALF,
        w: 1.0,
        images: vec![0, 1, 2, 3, 4, 5],
        measured: false,
    }
}

/// Patches 0.3 apart over the middle of the plane, `2 reach + 1` a side.
fn grid(reach: i32) -> Vec<Tile> {
    (-reach..=reach)
        .flat_map(|i| (-reach..=reach).map(move |j| (i, j)))
        .map(|(i, j)| tile(0.3 * f64::from(i), 0.3 * f64::from(j)))
        .collect()
}

fn run_on(
    recon: &SfmrReconstruction,
    views: &[ProjectedImage<'_>],
    options: &PatchCoverOptions,
) -> Result<(SfmrReconstruction, PatchCoverReport), PatchCoverError> {
    let pool = RegionPool::for_kernel_call();
    build_patch_cover(recon, views, &pool, options, &Progress::none())
}

/// Point `p`'s patch.
fn patch_of(recon: &SfmrReconstruction, p: usize) -> OrientedPatch {
    let frame = recon.point_set.stored_patch_frame(p).expect("a patch");
    let (u, v) = (
        Vector3::from(frame.u.map(f64::from)),
        Vector3::from(frame.v.map(f64::from)),
    );
    let centre = recon.point_set.points[p].position;
    OrientedPatch::new(centre, u.normalize(), v.normalize(), [u.norm(), v.norm()])
}

/// Three starts close together: measured in one batch, the later ones cover
/// little that is new, and one at a time they would not be measured.
fn three_close() -> [Tile; 3] {
    [tile(-0.3, 0.0), tile(0.0, 0.0), tile(0.3, 0.0)]
}

/// The report of a run on `tiles` over [`scene`].
fn report_of(tiles: &[Tile], options: PatchCoverOptions) -> PatchCoverReport {
    let recon = value_of(scene(), tiles);
    let (out, report) = run_on(&recon, &scene().views(), &options).expect("a cover");
    assert_eq!(report.kept().count(), out.point_count());
    report
}

/// The images and poses of `a` are those of `b`.
fn assert_same_images(a: &SfmrReconstruction, b: &SfmrReconstruction) {
    let of = |r: &SfmrReconstruction| -> Vec<_> {
        let images = r.image_set.images.iter();
        images
            .map(|i| (i.name.clone(), i.quaternion_wxyz, i.translation_xyz))
            .collect()
    };
    assert_eq!(of(a), of(b));
    assert_eq!(a.image_set.cameras, b.image_set.cameras);
}

/// Each kept texel of point `p`, as `(s, t, height)`.
fn kept_texels(recon: &SfmrReconstruction, p: usize) -> Vec<(f64, f64, f64)> {
    let surface = recon.point_set.patch_surface.as_ref().expect("surfaces");
    let at = |k: usize| (k as f64 + 0.5) / (R as f64 / 2.0) - 1.0;
    surface
        .height_codes_y_x
        .index_axis(ndarray::Axis(0), p)
        .iter()
        .enumerate()
        .filter(|(_, &code)| code != PATCH_HEIGHT_EXCLUDED)
        .map(|(k, &code)| {
            let height = sfmtool_sfmr_format::decode_patch_height(code).expect("a height");
            (at(k % R), -at(k / R), f64::from(height))
        })
        .collect()
}

/// A few patches, each much larger than what it started from, lie on the
/// plane, are observed where they project, and cover what the grid's 49 small
/// ones are on.
#[test]
fn a_plane_is_covered_by_a_few_large_patches_on_it() {
    let input = value_of(scene(), &grid(3));
    let (out, report) =
        run_on(&input, &scene().views(), &PatchCoverOptions::default()).expect("a cover");
    assert_same_images(&out, &input);
    assert!((1..=6).contains(&out.point_count()), "{report:?}");
    assert_eq!(report.kept().count(), out.point_count());
    assert_eq!(report.stop, PatchCoverStop::NoStartLeft);
    assert!(report.cover_share > 0.5, "{}", report.cover_share);
    let added: f64 = report.starts.iter().map(|s| s.new_cover_share).sum();
    assert!((added - report.cover_share).abs() < 1e-9);

    let set = &out.point_set;
    set.validate_patch_surface().expect("valid surfaces");
    let surface = set.patch_surface.as_ref().expect("surfaces");
    let keypoints = set.keypoints_xy.as_ref().expect("keypoints");
    for (p, start) in report.kept().enumerate() {
        assert_eq!(start.outcome, StartOutcome::Kept { point: p as u32 });
        let frame = patch_of(&out, p);
        let half = frame.half_extent[0];
        // 36 px at 1.5 px a texel, where a start has 10.
        assert!(half >= 0.36, "patch {p}: half-extent {half}");
        let last = start
            .sizes
            .iter()
            .rfind(|s| s.outcome == SizeOutcome::Passed);
        assert!((last.expect("a size").half_extent - half).abs() < 1e-6 * half);
        assert_eq!(surface.status[p], PatchSurfaceStatus::Measured.code());

        let texels = kept_texels(&out, p);
        let share = texels.len() as f64 / (R * R) as f64;
        assert!((share - start.kept_share.expect("kept")).abs() < 1e-9);
        // The median kept texel is within a fifth of a pixel of parallax of
        // the plane: a hundredth of the distance to the cameras.
        let off: Vec<f64> = texels
            .iter()
            .map(|&(s, t, h)| {
                let at = frame.center.coords
                    + half * (frame.u_axis * s + frame.v_axis * t + frame.normal() * h);
                (at - WORLD.coords).dot(&normal()).abs()
            })
            .collect();
        assert!(crate::numeric::median(&off) < 0.01 * DISTANCE, "patch {p}");

        let mut seen = 0;
        for o in set.observation_offsets[p]..set.observation_offsets[p + 1] {
            let image = set.tracks[o].image_index as usize;
            let [x, y] = scene().project(image, frame.center);
            let off = (f64::from(keypoints[[o, 0]]) - x).hypot(f64::from(keypoints[[o, 1]]) - y);
            assert!(off < 1.0, "patch {p} in image {image}: {off} px");
            seen += 1;
        }
        assert!(seen >= 3);
    }
}

/// A grey scene's photographs tinted: each of red, green and blue a different
/// share of the grey.
fn tinted(scene: &Scene) -> Vec<TiledPhotograph> {
    (0..scene.len())
        .map(|i| {
            let grey = scene.pyramid(i).level(0);
            let data = grey
                .data()
                .iter()
                .flat_map(|&v| [v, v / 2, v / 4])
                .collect();
            let image = ImageU8::new(grey.width(), grey.height(), 3, data).expect("an image");
            let pyramid = ImageU8Pyramid::build(&image, 4, Gamma::SRGB).expect("a pyramid");
            TiledPhotograph::cut(&pyramid, 64)
        })
        .collect()
}

/// The bitmaps and the points' colours hold red, green and blue in that
/// order.
#[test]
fn the_bitmaps_and_colours_are_in_rgb_order() {
    let photographs = tinted(scene());
    let mut views = scene().views();
    for (view, source) in views.iter_mut().zip(&photographs) {
        view.source = source;
    }
    let (out, _) = run_on(
        &value_of(scene(), &grid(1)),
        &views,
        &PatchCoverOptions::default(),
    )
    .expect("a cover");
    assert!(out.point_count() > 0);
    let tint = |[r, g, b]: [f64; 3]| (g / r - 0.5).abs() < 0.03 && (b / r - 0.25).abs() < 0.03;
    for point in &out.point_set.points {
        assert!(tint(point.color.map(f64::from)), "{:?}", point.color);
    }
    let bitmaps = out
        .point_set
        .patch_bitmaps_y_x_rgba
        .as_ref()
        .expect("bitmaps");
    assert_eq!(bitmaps.shape(), [out.point_count(), R, R, 4]);
    let mean = |c: usize| {
        let channel = bitmaps.index_axis(ndarray::Axis(3), c);
        channel.iter().map(|&v| f64::from(v)).sum::<f64>()
    };
    assert!(tint([mean(0), mean(1), mean(2)]));
}

/// A square stops growing at a part that half of the photographs show
/// something else at, each its own, though the others agree on a surface
/// there; on the plane alone the same start grows further.
#[test]
fn a_patch_stops_growing_where_the_photographs_disagree() {
    let on_plane = plane(normal(), 30.0, 2.0);
    let scene = scene_of(|c, d| {
        let x = c[0] + (WORLD.z - c[2]) / d[2] * d[0];
        if x < 0.3 || c[1] > 0.0 {
            on_plane(c, d)
        } else {
            128.0 + grain(c, d, 40.0)
        }
    });
    let options = PatchCoverOptions::default();
    let sizes = |scene: &Scene| {
        let recon = value_of(scene, &[tile(0.0, 0.0)]);
        let (out, report) = run_on(&recon, &scene.views(), &options).expect("a cover");
        assert_eq!(out.point_count(), 1);
        let sizes: Vec<SizeOutcome> = report.starts[0].sizes.iter().map(|s| s.outcome).collect();
        (patch_of(&out, 0).half_extent[0], sizes)
    };
    // The start is enlarged to 0.4, and then doubled.
    let (half, outcomes) = sizes(&scene);
    assert_eq!(
        outcomes[..2],
        [SizeOutcome::Passed, SizeOutcome::PhotographsDisagree]
    );
    assert!(half < 0.6, "{half}");
    let (half, outcomes) = sizes(self::scene());
    assert_eq!(outcomes[..2], [SizeOutcome::Passed; 2]);
    assert!(half > 0.79, "{half}");
}

/// The move at the end puts a patch where its keypoints triangulate: they are
/// nearer to where it projects than without it, and its texels nearer to the
/// plane. The start lies behind the plane, where the first triangulation has
/// only the start's own size to place it with.
#[test]
fn the_move_at_the_end_puts_a_patch_where_its_keypoints_meet() {
    let recon = value_of(scene(), &[tile(0.0, 0.0), tile(0.3, 0.1)]);
    let with = |recentre| {
        let options = PatchCoverOptions {
            recentre,
            ..PatchCoverOptions::default()
        };
        run_on(&recon, &scene().views(), &options)
            .expect("a cover")
            .0
    };
    let (moved, kept) = (with(true), with(false));
    assert_eq!(moved.point_count(), kept.point_count());
    assert!(moved.point_count() > 0);
    for (a, b) in moved.point_set.points.iter().zip(&kept.point_set.points) {
        assert_ne!(a.position, b.position);
        assert!(a.rms_reprojection_error < b.rms_reprojection_error);
    }
}

/// One thread and several give the same value and the same report.
#[test]
fn the_cover_is_the_same_for_any_thread_count() {
    let recon = value_of(scene(), &three_close());
    let run = || run_on(&recon, &scene().views(), &PatchCoverOptions::default());
    let (many, many_report) = run().expect("a cover");
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a pool");
    let (one, one_report) = pool.install(run).expect("a cover");
    assert_eq!(
        one.content_xxh128().expect("hashes").content_xxh128,
        many.content_xxh128().expect("hashes").content_xxh128
    );
    assert_eq!(one_report, many_report);
    // All three are measured, and the patch of the first leaves the others
    // little that is new.
    assert_eq!(many_report.measured_starts, 3);
    assert_eq!(many_report.stop, PatchCoverStop::NoStartLeft);
    let ends: Vec<StartOutcome> = many_report.starts.iter().map(|s| s.outcome).collect();
    assert_eq!(
        ends,
        [
            StartOutcome::Kept { point: 0 },
            StartOutcome::LittleNew,
            StartOutcome::LittleNew
        ]
    );
}

/// The run stops after `stop_starts` measured starts that together add less
/// than `stop_share`, and not before: of three that are measured together at
/// the defaults, two are taken.
#[test]
fn the_run_stops_once_the_last_starts_add_little() {
    let report = report_of(
        &three_close(),
        PatchCoverOptions {
            stop_share: 1.0,
            stop_starts: 2,
            ..PatchCoverOptions::default()
        },
    );
    assert_eq!(report.stop, PatchCoverStop::LittleAdded);
    assert_eq!((report.candidates, report.measured_starts), (3, 2));
}

/// A start whose square an earlier batch covered is not measured, and one that
/// too few photographs show is no patch.
#[test]
fn a_start_can_be_covered_or_seen_by_too_few() {
    // The second waits for the first, which would take most of its square.
    let report = report_of(
        &[tile(0.0, 0.0), tile(0.02, 0.0)],
        PatchCoverOptions::default(),
    );
    assert_eq!(report.starts[0].outcome, StartOutcome::Kept { point: 0 });
    assert_eq!(report.starts[1].outcome, StartOutcome::Covered);
    assert!(report.starts[1].sizes.is_empty());
    assert_eq!((report.starts.len(), report.measured_starts), (2, 1));

    let report = report_of(
        &[tile(0.0, 0.0)],
        PatchCoverOptions {
            min_observations: 7,
            ..PatchCoverOptions::default()
        },
    );
    assert_eq!(
        report.starts[0].outcome,
        StartOutcome::FewObservations { observations: 6 }
    );
}

/// A start that keeps less of its square than asked for is no patch, and one
/// whose photographs agree at no size was not measured.
#[test]
fn a_start_can_keep_little_or_measure_nothing() {
    let outcome = |options| report_of(&[tile(0.0, 0.0)], options).starts[0].outcome;
    let d = PatchCoverOptions::default();
    let strict = PatchCoverOptions {
        min_kept_share: 1.0,
        ..d.clone()
    };
    assert_eq!(outcome(strict), StartOutcome::LittleKept);
    let strict = PatchCoverOptions {
        min_zncc: 0.9999,
        ..d
    };
    assert_eq!(outcome(strict), StartOutcome::NothingMeasured);
}

/// A report counts its starts by how they ended, under the names of the
/// outcomes.
#[test]
fn a_report_counts_the_starts_by_outcome() {
    let ends = [
        StartOutcome::Kept { point: 0 },
        StartOutcome::Covered,
        StartOutcome::NothingMeasured,
        StartOutcome::LittleKept,
        StartOutcome::FewObservations { observations: 1 },
        StartOutcome::LittleNew,
    ];
    // One start of the first outcome, two of the second, and so on.
    let starts = ends.iter().enumerate().flat_map(|(i, &outcome)| {
        std::iter::repeat_n(outcome, i + 1).map(|outcome| CoverStart {
            source_point: 0,
            sizes: Vec::new(),
            kept_share: None,
            new_cover_share: 0.0,
            outcome,
        })
    });
    let report = PatchCoverReport::of_starts(starts.collect(), 0.5, PatchCoverStop::NoStartLeft);
    let expected: Vec<_> = (1..).zip(ends).map(|(n, end)| (end.name(), n)).collect();
    assert_eq!(report.outcomes.named().to_vec(), expected);
    assert_eq!((report.patches, report.measured_starts), (1, 0));
}

/// A size is measured from at most `max_measuring_views` photographs. Of the
/// six, two are kept back, so a limit of four changes nothing and one of two
/// gives another surface.
#[test]
fn a_size_is_measured_from_at_most_the_photographs_asked_for() {
    let recon = value_of(scene(), &[tile(0.0, 0.0)]);
    let hash = |max_measuring_views| {
        let options = PatchCoverOptions {
            max_measuring_views,
            ..PatchCoverOptions::default()
        };
        let (out, _) = run_on(&recon, &scene().views(), &options).expect("a cover");
        assert_eq!(out.point_count(), 1);
        out.content_xxh128().expect("hashes").content_xxh128
    };
    let four = hash(4);
    assert_eq!(four, hash(12));
    assert_ne!(four, hash(2));
}

/// A photograph's visibility bits leave out the texel a point of the input
/// lies in front of in it, and the ones beside it, and no other
/// photograph's do.
#[test]
fn a_point_in_front_of_a_patch_hides_it_in_the_photograph_that_shows_both() {
    const IMAGE: u32 = 4;
    let place = WORLD + Vector3::new(0.1, -0.15, 0.0);
    let eye = scene().views()[IMAGE as usize]
        .cam_from_world
        .inverse_translation_origin();
    // A quarter of the way to the camera, and seen by it alone, so it is no
    // start.
    let front = Tile {
        centre: place + 0.25 * (eye - place),
        images: vec![IMAGE],
        ..tile(0.0, 0.0)
    };
    let recon = value_of(scene(), &[tile(0.0, 0.0), front]);
    let (out, report) =
        run_on(&recon, &scene().views(), &PatchCoverOptions::default()).expect("a cover");
    assert_eq!((report.unusable_points, out.point_count()), (1, 1));
    let frame = patch_of(&out, 0);
    let d = (place - frame.center) / frame.half_extent[0];
    let (s, t) = (d.dot(&frame.u_axis), d.dot(&frame.v_axis));
    let index = |x: f64| (x * R as f64 / 2.0) as usize;
    let (row, col) = (index(1.0 - t), index(1.0 + s));
    let set = &out.point_set;
    let surface = set.patch_surface.as_ref().expect("surfaces");
    let mut read = 0;
    for (o, seen) in set.tracks.iter().enumerate() {
        let bits = surface.visibility_y_x_bits.row(o).to_vec();
        let bits = sfmtool_sfmr_format::unpack_visibility_bits(&bits, R * R);
        for texel in [row * R + col, (row - 1) * R + col, row * R + col + 1] {
            assert_eq!(
                bits[texel],
                seen.image_index != IMAGE,
                "image {}",
                seen.image_index
            );
        }
        read += usize::from(seen.image_index == IMAGE);
    }
    assert_eq!(read, 1);
}

/// The cover keeps the input's image set whole, with its per-image
/// adjustments, rolling shutter and rig. It reads its own observations where
/// the input has readings, says its normals are measured where the input says
/// how far its are, and drops the columns that say nothing of a cover patch.
#[test]
fn a_cover_keeps_the_images_and_has_columns_of_its_own() {
    let mut recon = value_of(scene(), &[tile(0.0, 0.0)]);
    let images = &mut recon.image_set;
    // The same lens as the scene's, as the one model that takes a rolling
    // shutter.
    images.cameras[0].model = CameraModel::SfmtoolPinhole {
        focal_length: 200.0,
        principal_point_x: 80.0,
        principal_point_y: 80.0,
        bspline_rho_max: 1.0,
        bspline: vec![0.0; 4],
    };
    images.per_image_adjustments = vec![PerImageAdjustments {
        focal: true,
        rolling_shutter: true,
        rolling_shutter_scanlines: Some(RollingShutterScanlines::Rows),
        ..Default::default()
    }];
    for (i, image) in images.images.iter_mut().enumerate() {
        image.intrinsic_adjustment.focal = 1e-4 * i as f64;
        image.intrinsic_adjustment.rolling_shutter = [0.0, 1e-4 * i as f64, 0.0];
    }
    let n = images.images.len();
    images.rig_frame_data = Some(RigFrameData {
        rigs_metadata: RigsMetadata {
            rig_count: 1,
            sensor_count: 1,
            rigs: vec![RigDefinition {
                name: "rig".to_string(),
                sensor_count: 1,
                sensor_offset: 0,
                ref_sensor_name: "sensor".to_string(),
                sensor_names: vec!["sensor".to_string()],
            }],
        },
        sensor_camera_indexes: Array1::zeros(1),
        sensor_quaternions_wxyz: ndarray::array![[1.0, 0.0, 0.0, 0.0]],
        sensor_translations_xyz: ndarray::array![[0.0, 0.0, 0.0]],
        frames_metadata: FramesMetadata {
            frame_count: n as u32,
        },
        rig_indexes: Array1::zeros(n),
        image_sensor_indexes: Array1::zeros(n),
        image_frame_indexes: (0..n as u32).collect(),
    });
    let set = &mut recon.point_set;
    let window = MemberCoherenceParams::default().window;
    let options = observation_reading_options(SamplerChoice::per_view(), R, window);
    set.observation_readings = Some(ObservationReadings::not_measured(6, options));
    set.normal_confidence = Some(vec![9]);
    set.observation_confidence = Some(vec![7; 6]);
    set.point_constraints = Some(PointConstraintColumns::all_free(1));
    recon.validate_observation_columns().expect("valid columns");
    recon.validate_point_columns().expect("valid columns");

    let (out, _) =
        run_on(&recon, &scene().views(), &PatchCoverOptions::default()).expect("a cover");
    assert_eq!(out.point_count(), 1);
    assert_same_images(&out, &recon);
    let (a, b) = (&out.image_set, &recon.image_set);
    assert_eq!(a.per_image_adjustments, b.per_image_adjustments);
    for (a, b) in a.images.iter().zip(&b.images) {
        assert_eq!(a.intrinsic_adjustment, b.intrinsic_adjustment);
    }
    let rig = |set: &ImageSet| format!("{:?}", set.rig_frame_data.as_ref().expect("a rig"));
    assert_eq!(rig(a), rig(b));

    let set = &out.point_set;
    let readings = set.observation_readings.as_ref().expect("readings");
    assert_eq!(readings.options, options);
    assert_eq!(readings.rows.len(), set.tracks.len());
    // Each photograph sees the patch 25 degrees off its normal, and the
    // reference's render is the bitmap itself. The others' scores say little
    // here, where a texel is wider than the texture's waves.
    let reference = set.reference_observations.as_ref().expect("references")[0];
    for (o, row) in readings.rows.iter().enumerate() {
        let angle = f64::from(row.cos_view_angle).acos().to_degrees();
        assert!((angle - 25.0).abs() < 2.0, "{row:?}");
        assert!(row.plain_bitmap_zncc.is_finite() && row.ellipse_axes[0] > 0.0);
        assert!(o as i32 != reference || row.plain_bitmap_zncc > 0.99);
    }
    assert_eq!(set.normal_confidence, Some(vec![u8::MAX]));
    assert!(set.observation_confidence.is_none() && set.point_constraints.is_none());
    out.validate_observation_columns().expect("valid columns");
    out.validate_point_columns().expect("valid columns");
}

/// A point at infinity and one that a single image observes start nothing and
/// are counted; with no other point the cover is an empty reconstruction that
/// keeps the format's rules.
#[test]
fn a_reconstruction_with_no_usable_point_gives_an_empty_cover() {
    let far = Tile {
        centre: Point3::new(0.0, 0.0, 1.0),
        w: 0.0,
        ..tile(0.0, 0.0)
    };
    let once = Tile {
        images: vec![1],
        ..tile(0.0, 0.0)
    };
    let recon = value_of(scene(), &[once.clone(), far.clone()]);
    let options = PatchCoverOptions::default();
    let (out, report) = run_on(&recon, &scene().views(), &options).expect("a cover");
    assert_eq!((report.points_at_infinity, report.unusable_points), (1, 1));
    assert_eq!((report.candidates, report.starts.len()), (0, 0));
    assert_eq!(report.cover_share, 0.0);
    assert_eq!(out.point_count(), 0);
    assert_same_images(&out, &recon);
    assert!(out.point_set.tracks.is_empty());

    // Beside a point that is a start they stay out of the result.
    let recon = value_of(scene(), &[far, tile(0.0, 0.0), once]);
    let (out, report) = run_on(&recon, &scene().views(), &options).expect("a cover");
    assert_eq!((report.points_at_infinity, report.unusable_points), (1, 1));
    assert_eq!(out.point_count(), 1);
    assert_eq!(out.point_set.points[0].w, 1.0);
    assert_eq!(report.starts[0].source_point, 1);

    // A value whose points were all removed.
    let none = recon.filter_points_by_mask(&[false; 3]);
    let (out, _) = run_on(&none, &scene().views(), &options).expect("a cover");
    assert_eq!(out.point_count(), 0);
}

/// A start whose own patch is a thousandth of a pixel wide is measured at the
/// smallest size a cover patch has, and covers as much as any other.
#[test]
fn a_start_with_a_tiny_patch_is_measured_at_the_smallest_size() {
    let tiny = Tile {
        half: 1e-5,
        ..tile(0.0, 0.0)
    };
    let recon = value_of(scene(), &[tiny]);
    let (out, report) =
        run_on(&recon, &scene().views(), &PatchCoverOptions::default()).expect("a cover");
    assert_eq!(out.point_count(), 1, "{report:?}");
    let first = report.starts[0].sizes[0].side_px;
    assert!((36.0..72.0 * 1.2).contains(&first), "{first} px");
}

/// Each precondition of a whole run that does not hold is refused by name.
#[test]
fn a_run_that_cannot_start_says_why() {
    let recon = value_of(scene(), &[tile(0.0, 0.0)]);
    let views = scene().views();
    let refused =
        |recon: &SfmrReconstruction, views: &[ProjectedImage<'_>], options: &PatchCoverOptions| {
            run_on(recon, views, options).err().expect("refused")
        };
    let defaults = PatchCoverOptions::default();

    let mut flat = recon.clone();
    flat.point_set.patch_surface = None;
    flat.point_set.patch_u_halfvec_xyz = None;
    flat.point_set.patch_v_halfvec_xyz = None;
    assert_eq!(
        refused(&flat, &views, &defaults),
        PatchCoverError::NoPatchFrames
    );
    assert_eq!(
        refused(&recon, &views[..4], &defaults),
        PatchCoverError::ViewsMissing {
            got: 4,
            expected: 6
        }
    );
    let sift = SfmrReconstruction::demo(3);
    assert_eq!(
        refused(&sift, &views, &defaults),
        PatchCoverError::NoKeypoints
    );
    // Asked before a photograph is read, the value gets the same answers.
    let asked = |value: &SfmrReconstruction| {
        build_patch_cover_preconditions(&EditedReconstruction::new(Arc::new(value.clone())))
    };
    assert_eq!(asked(&recon), Ok(()));
    assert_eq!(asked(&flat), Err(PatchCoverError::NoPatchFrames));
    assert_eq!(asked(&sift), Err(PatchCoverError::NoKeypoints));
    let mut beyond = recon.clone();
    beyond.point_set.tracks[2].image_index = 9;
    assert!(matches!(
        refused(&beyond, &views, &defaults),
        PatchCoverError::ImageOutOfRange { image: 9, .. }
    ));

    let mut short = recon.clone();
    let keypoints = short.point_set.keypoints_xy.take().expect("keypoints");
    short.point_set.keypoints_xy = Some(keypoints.slice(ndarray::s![..3, ..]).to_owned());
    let mut few_frames = value_of(scene(), &[tile(0.0, 0.0), tile(0.3, 0.0)]);
    let u = few_frames.point_set.patch_u_halfvec_xyz.take();
    few_frames.point_set.patch_u_halfvec_xyz = u.map(|u| u.slice(ndarray::s![..1, ..]).to_owned());
    for (column, value) in [
        ("keypoints_xy", &short),
        ("patch_u_halfvec_xyz", &few_frames),
    ] {
        match refused(value, &views, &defaults) {
            PatchCoverError::BadColumns(rule) => assert!(rule.starts_with(column), "{rule}"),
            other => panic!("{column}: {other}"),
        }
    }

    let d = || PatchCoverOptions::default();
    #[rustfmt::skip]
    let bad = [
        ("min_texel_px", PatchCoverOptions { min_texel_px: 0.0, ..d() }),
        ("min_texel_px", PatchCoverOptions { min_texel_px: f64::INFINITY, ..d() }),
        ("max_measuring_views", PatchCoverOptions { max_measuring_views: 1, ..d() }),
        ("min_zncc", PatchCoverOptions { min_zncc: 1.0, ..d() }),
        ("min_kept_share", PatchCoverOptions { min_kept_share: -0.1, ..d() }),
        ("min_observations", PatchCoverOptions { min_observations: 1, ..d() }),
        ("min_new_share", PatchCoverOptions { min_new_share: f64::NAN, ..d() }),
        ("stop_share", PatchCoverOptions { stop_share: 1.5, ..d() }),
        ("stop_starts", PatchCoverOptions { stop_starts: 0, ..d() }),
    ];
    for (field, options) in bad {
        let error = refused(&recon, &views, &options);
        assert!(error.to_string().starts_with(field), "{field}: {error}");
    }
}

/// A photograph that lacks the pixels a start reads fails the run with the
/// read's error.
#[test]
fn a_photograph_that_cannot_be_read_fails_the_run() {
    let whole = TiledPhotograph::cut(scene().pyramid(1), 64);
    let corner = TileKey {
        level: 0,
        col: 0,
        row: 0,
    };
    let corner = whole.tile(corner, &Progress::none()).expect("a tile");
    let broken =
        TiledPhotograph::from_tiles(whole.layout().clone(), [corner]).expect("the layout's tile");
    let mut views = scene().views();
    views[1].source = &broken;
    let recon = value_of(scene(), &[tile(0.0, 0.0)]);
    let error = run_on(&recon, &views, &PatchCoverOptions::default()).err();
    assert!(
        matches!(
            error,
            Some(PatchCoverError::Photograph(
                PhotographReadError::NeedsTiles { .. }
            ))
        ),
        "{error:?}"
    );
}

/// The run names its stages, counts the candidates it decides, and writes
/// nothing once it is cancelled, before it starts or while it measures.
#[test]
fn the_run_reports_its_stages_and_stops_when_cancelled() {
    let recon = value_of(scene(), &[tile(0.0, 0.0), tile(0.3, 0.0)]);
    let views = scene().views();
    let (pool, options) = (RegionPool::for_kernel_call(), PatchCoverOptions::default());
    let seen = Mutex::new((Vec::new(), 0));
    let stop = AtomicBool::new(false);
    let stop_when_measuring = AtomicBool::new(false);
    let sink = |event: Event<'_>| {
        let mut seen = seen.lock().expect("no panic");
        match event {
            Event::Enter { phase, .. } => seen.0.push(phase.to_string()),
            // The render counts its patches too.
            Event::Count {
                done,
                unit: "points",
                ..
            } => {
                seen.1 = done;
                if stop_when_measuring.load(Ordering::Relaxed) {
                    stop.store(true, Ordering::Relaxed);
                }
            }
            _ => {}
        }
    };
    build_patch_cover(&recon, &views, &pool, &options, &Progress::to(&sink)).expect("a cover");
    let (stages, decided) = std::mem::take(&mut *seen.lock().expect("no panic"));
    assert_eq!(stages, ["read starts", "measure patches", "render patches"]);
    assert_eq!(decided, 2);

    for measuring in [true, false] {
        stop_when_measuring.store(measuring, Ordering::Relaxed);
        stop.store(!measuring, Ordering::Relaxed);
        let progress = Progress::to(&sink);
        let progress = progress.cancelled_by(&stop);
        let error = build_patch_cover(&recon, &views, &pool, &options, &progress)
            .err()
            .expect("cancelled");
        assert_eq!(error, PatchCoverError::Cancelled);
    }
}
